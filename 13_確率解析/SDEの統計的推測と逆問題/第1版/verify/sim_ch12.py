"""第12章の数値実験 E11（FP方程式を順問題とする逆問題）。

以下の設定と合否の基準は、結果を見る前に書いて固定した。

モデル: [-2,2] の両端で反射する dX = b(X) dt + sqrt(2D) dW、D = 0.5、真の b(x) = 2x - 2x^3。
初期分布は N(-1, 0.2^2) を区間で正規化したもの（既知）。観測時刻 t = 0.25, 0.5, 1, 2。
各時刻で独立な n = 500 個体の位置（同じ個体を追わない）。
データ生成は細かい格子（セル800個、時間刻み0.001）、逆解析は粗い格子（セル80個、時間刻み0.01）。
差分はシャーフェッター・グンメル型の流束と陰的オイラー法。勾配は離散化した式の随伴で計算する。
乱数は numpy の default_rng。シードは 20261226 を SeedSequence で実験と反復に分ける。

合否の基準:
 S1 総確率: すべての時刻で |h*sum(p) - 1| < 1e-10、min p >= -1e-12。外れたら差分を不採用（非0終了）。
 S2 勾配: 随伴の勾配と中心差分の相対誤差 < 1e-5。
 S3 母数推定 (theta1, theta2), 真値 (2,2), 反復100: 各成分で |平均 - 2| <= 3*SE + 0.1。
 S4 雑音のないデータ（セル確率）: 同じ格子で作ったデータの誤差 < 1e-4、
    細かい格子で作ったデータの誤差はその10倍を超える。
 S5 ドリフトを17節点の折れ線にした推定、反復20。正則化 alpha*sum((2階差分/H^2)^2)*H、
    alpha は {0, 1e-4, 1e-3, 1e-2, 1e-1, 1} から、同じ大きさの独立な検証データの対数尤度が最大のもの
    （0 を除く）を選ぶ。[-1.5,1.5] の RMSE の中央値で、alpha=0 が選ばれた alpha の2倍以上なら合格。
 S6 定常分布の見本 n=2000 の核密度推定から b = D p'/p（反復100）: [-1.5,1.5] の RMSE の中央値が、
    帯域幅 h=0.03 で、h in {0.03,0.1,0.2,0.3} の最小の3倍以上。
失敗条件: S1 が外れる差分は使わない。基準を外したものは不合格としてそのまま報告する。
"""
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.optimize import minimize

D = 0.5
LO, HI = -2.0, 2.0
TIMES = (0.25, 0.5, 1.0, 2.0)
NOBS = 500
SEED = 20261226
NODES = np.linspace(LO, HI, 17)
ALPHAS = (0.0, 1e-4, 1e-3, 1e-2, 1e-1, 1.0)


def true_b(x):
    return 2 * x - 2 * x ** 3


class Grid:
    def __init__(self, ncell, dt):
        self.n, self.dt = ncell, dt
        self.h = (HI - LO) / ncell
        self.x = LO + self.h * (np.arange(ncell) + 0.5)
        self.xf = LO + self.h * np.arange(1, ncell)  # 内部の界面
        p0 = np.exp(-0.5 * ((self.x + 1) / 0.2) ** 2)
        self.p0 = p0 / (p0.sum() * self.h)
        self.steps = [int(round(t / dt)) for t in TIMES]


def bern(w):
    """B(w) = w/(e^w - 1) と導関数。"""
    w = np.asarray(w, dtype=float)
    small = np.abs(w) < 1e-4
    ws = np.where(small, 1.0, w)
    em = np.expm1(ws)
    B = np.where(small, 1 - w / 2 + w ** 2 / 12, ws / em)
    dB = np.where(small, -0.5 + w / 6, (em - ws * np.exp(ws)) / em ** 2)
    return B, dB


def matrix(g, bf):
    """dp/dt = M p。流束 J = D/h (B(-w) p_i - B(w) p_{i+1})、w = b h / D。両端の流束は0。"""
    w = bf * g.h / D
    Bm, _ = bern(-w)
    Bp, _ = bern(w)
    c = D / g.h ** 2
    M = np.zeros((g.n, g.n))
    i = np.arange(g.n - 1)
    M[i, i] -= c * Bm
    M[i + 1, i] += c * Bm
    M[i, i + 1] += c * Bp
    M[i + 1, i + 1] -= c * Bp
    return M


def forward(g, bf):
    S = np.linalg.inv(np.eye(g.n) - g.dt * matrix(g, bf))
    P = np.empty((g.steps[-1] + 1, g.n))
    P[0] = g.p0
    for k in range(g.steps[-1]):
        P[k + 1] = S @ P[k]
    return S, P


def nll_grad(g, bf, dbf, counts):
    """counts[m] は時刻 m の各セルの度数。目的関数 -sum counts log p と、dbf（界面×母数）での勾配。"""
    S, P = forward(g, bf)
    F = 0.0
    r = {}
    for m, k in enumerate(g.steps):
        p = np.maximum(P[k], 1e-300)
        F -= float(np.dot(counts[m], np.log(p)))
        r[k] = -counts[m] / p
    lam = np.zeros(g.n)
    w = bf * g.h / D
    _, dBm = bern(-w)
    _, dBp = bern(w)
    acc = np.zeros(g.n - 1)  # 界面ごとの dF/dbf
    ST = S.T
    for k in range(g.steps[-1], 0, -1):
        if k in r:
            lam = lam + r[k]
        mu = ST @ lam
        p = P[k]
        # mu^T (dM/dw_i) p = (mu_{i+1}-mu_i) * c * (-dBm p_i - dBp p_{i+1})
        acc += (mu[1:] - mu[:-1]) * (-dBm * p[:-1] - dBp * p[1:])
        lam = mu
    acc *= g.dt * (D / g.h ** 2) * (g.h / D)
    return F, acc @ dbf


def basis_param(g):
    return np.stack([g.xf, -g.xf ** 3], axis=1)


def basis_nodes(g):
    B = np.zeros((g.xf.size, NODES.size))
    for j in range(NODES.size):
        e = np.zeros(NODES.size)
        e[j] = 1
        B[:, j] = np.interp(g.xf, NODES, e)
    return B


def cell_probs(g, theta):
    _, P = forward(g, basis_param(g) @ theta)
    return [np.maximum(P[k] * g.h, 0) for k in g.steps]


def coarse_counts(rng, fine_probs, gf, gc, n=NOBS):
    out = []
    for q in fine_probs:
        c = rng.multinomial(n, q / q.sum())
        y = np.repeat(gf.x, c) + gf.h * (rng.random(n) - 0.5)
        out.append(np.histogram(y, bins=gc.n, range=(LO, HI))[0].astype(float))
    return out


def fit_param(g, counts):
    Bm = basis_param(g)
    scale = sum(c.sum() for c in counts)

    def f(t):
        F, G = nll_grad(g, Bm @ t, Bm, counts)
        return F / scale, G / scale

    res = minimize(f, np.array([1.0, 1.0]), jac=True, method="BFGS", options={"gtol": 1e-9, "maxiter": 200})
    return res.x


def fit_nodes(g, counts, alpha, B):
    H = NODES[1] - NODES[0]
    D2 = np.diff(np.eye(NODES.size), 2, axis=0) / H ** 2
    R = H * D2.T @ D2
    scale = sum(c.sum() for c in counts)

    def f(t):
        F, G = nll_grad(g, B @ t, B, counts)
        return F / scale + alpha * t @ R @ t, G / scale + 2 * alpha * R @ t

    res = minimize(f, np.zeros(NODES.size), jac=True, method="L-BFGS-B",
                   bounds=[(-60, 60)] * NODES.size, options={"maxiter": 600, "ftol": 1e-12, "gtol": 1e-8})
    return res.x


def nll_only(g, bf, counts):
    _, P = forward(g, bf)
    return -sum(float(np.dot(counts[m], np.log(np.maximum(P[k], 1e-300)))) for m, k in enumerate(g.steps))


def rmse_nodes(t):
    x = np.linspace(-1.5, 1.5, 601)
    return float(np.sqrt(np.mean((np.interp(x, NODES, t) - true_b(x)) ** 2)))


def rep_param(args):
    ss, fine = args
    gf, gc = Grid(800, 0.001), Grid(80, 0.01)
    rng = np.random.default_rng(ss)
    return fit_param(gc, coarse_counts(rng, fine, gf, gc))


def rep_nodes(args):
    ss, fine = args
    gf, gc = Grid(800, 0.001), Grid(80, 0.01)
    rng = np.random.default_rng(ss)
    train = coarse_counts(rng, fine, gf, gc)
    valid = coarse_counts(rng, fine, gf, gc)
    B = basis_nodes(gc)
    errs, vals, fits = [], [], []
    for a in ALPHAS:
        t = fit_nodes(gc, train, a, B)
        errs.append(rmse_nodes(t))
        vals.append(nll_only(gc, B @ t, valid))
        fits.append(t)
    best = 1 + int(np.argmin(vals[1:]))
    return errs, best, fits[0], fits[best]


def kde_rep(ss):
    rng = np.random.default_rng(ss)
    xs = np.linspace(LO, HI, 4001)
    p = np.exp(-(xs ** 2 - 1) ** 2 / 2 / D)  # U = (x^2-1)^2/2, b = -U' = 2x - 2x^3
    cdf = np.cumsum(p)
    cdf /= cdf[-1]
    y = np.interp(rng.random(2000), cdf, xs)
    x = np.linspace(-1.5, 1.5, 121)
    out, curves = [], []
    for h in (0.03, 0.1, 0.2, 0.3):
        z = (x[:, None] - y[None, :]) / h
        k = np.exp(-0.5 * z ** 2)
        dens = k.sum(1)
        ddens = (-z / h * k).sum(1)
        bhat = D * ddens / np.maximum(dens, 1e-300)
        out.append(float(np.sqrt(np.mean((bhat - true_b(x)) ** 2))))
        curves.append(bhat)
    return out, x, curves


def main():
    ok = True
    gf, gc = Grid(800, 0.001), Grid(80, 0.01)
    theta = np.array([2.0, 2.0])
    # S1
    for g in (gf, gc):
        _, P = forward(g, basis_param(g) @ theta)
        mass = np.max(np.abs(P.sum(1) * g.h - 1))
        print(f"S1 cells={g.n}: max|mass-1|={mass:.2e} min p={P.min():.2e}")
        if not (mass < 1e-10 and P.min() >= -1e-12):
            raise SystemExit("S1 failed")
    fine = cell_probs(gf, theta)
    root = np.random.SeedSequence(SEED)
    s_par, s_nod, s_kde, s_grad = root.spawn(4)
    # S2
    counts = coarse_counts(np.random.default_rng(s_grad), fine, gf, gc)
    Bm = basis_param(gc)
    t0 = np.array([1.3, 1.7])
    _, G = nll_grad(gc, Bm @ t0, Bm, counts)
    fd = np.array([(nll_only(gc, Bm @ (t0 + e), counts) - nll_only(gc, Bm @ (t0 - e), counts)) / 2e-5
                   for e in 1e-5 * np.eye(2)])
    rel = np.linalg.norm(G - fd) / np.linalg.norm(fd)
    print(f"S2 adjoint={G} fd={fd} rel={rel:.2e} -> {'OK' if rel < 1e-5 else 'NG'}")
    ok &= rel < 1e-5
    # S4
    errs = {}
    for name, probs in (("same", cell_probs(gc, theta)),
                        ("fine", [q.reshape(80, 10).sum(1) for q in fine])):
        th = fit_param(gc, [q * NOBS for q in probs])
        errs[name] = float(np.linalg.norm(th - theta))
        print(f"S4 data={name}: theta={th} err={errs[name]:.2e}")
    s4 = errs["same"] < 1e-4 and errs["fine"] > 10 * errs["same"]
    print("S4", "OK" if s4 else "NG")
    ok &= s4
    with ProcessPoolExecutor() as ex:
        est = np.array(list(ex.map(rep_param, [(s, fine) for s in s_par.spawn(100)])))
        nodes = list(ex.map(rep_nodes, [(s, fine) for s in s_nod.spawn(20)]))
        kde = list(ex.map(kde_rep, s_kde.spawn(100)))
    mean, se = est.mean(0), est.std(0, ddof=1) / np.sqrt(len(est))
    s3 = bool(np.all(np.abs(mean - 2) <= 3 * se + 0.1))
    print(f"S3 mean={mean} SE={se} sd={est.std(0, ddof=1)} -> {'OK' if s3 else 'NG'}")
    ok &= s3
    E = np.array([n[0] for n in nodes])
    med = np.median(E, 0)
    chosen = np.array([n[1] for n in nodes])
    med_sel = float(np.median([n[0][n[1]] for n in nodes]))
    print("S5 median RMSE by alpha", dict(zip(ALPHAS, np.round(med, 3))))
    print("S5 chosen counts", np.bincount(chosen, minlength=len(ALPHAS)), "median selected", round(med_sel, 3))
    s5 = med[0] >= 2 * med_sel
    print("S5", "OK" if s5 else "NG")
    ok &= bool(s5)
    K = np.array([k[0] for k in kde])
    kmed = np.median(K, 0)
    s6 = kmed[0] >= 3 * kmed.min()
    # 表に添える中央値の標準誤差（ブートストラップ、乱数は判定と別）
    brng = np.random.default_rng(SEED + 1)

    def med_se(v):
        v = np.asarray(v)
        return float(np.median(v[brng.integers(0, v.size, (4000, v.size))], axis=1).std(ddof=1))

    sel = [n[0][n[1]] for n in nodes]
    print(f"S5 median none={med[0]:.3f} SE={med_se(E[:, 0]):.3f} selected={med_sel:.3f} SE={med_se(sel):.3f}")
    print(f"S6 median h=0.03 {kmed[0]:.3f} SE={med_se(K[:, 0]):.3f} best {kmed.min():.3f} "
          f"SE={med_se(K[:, int(np.argmin(kmed))]):.3f}")
    print("S6 median RMSE h=(0.03,0.1,0.2,0.3)", np.round(kmed, 3), "OK" if s6 else "NG")
    ok &= bool(s6)
    plot(nodes[0], kde[0])
    print("ALL OK" if ok else "SOME FAILED")
    sys.exit(0 if ok else 1)


def plot(node0, kde0):
    import pathlib
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figs = pathlib.Path(__file__).resolve().parent.parent / "figs"
    plt.rcParams.update({"font.size": 9})
    fig, ax = plt.subplots(1, 2, figsize=(8.4, 3.0))
    x = np.linspace(-1.6, 1.6, 321)
    _, best, t0, tb = node0
    ax[0].plot(x, true_b(x), "k", label="true drift")
    ax[0].plot(x, np.interp(x, NODES, t0), color="#A12A2A", ls="--", label="no penalty")
    ax[0].plot(x, np.interp(x, NODES, tb), color="#1F4E79", label=rf"$\alpha$={ALPHAS[best]:g}")
    ax[0].set_ylim(-8, 8)
    ax[0].set_xlabel("x")
    ax[0].set_title("fit from FP likelihood")
    ax[0].legend(fontsize=7)
    _, xk, curves = kde0
    ax[1].plot(xk, true_b(xk), "k", label="true drift")
    ax[1].plot(xk, curves[0], color="#A12A2A", lw=0.8, label="h=0.03")
    ax[1].plot(xk, curves[2], color="#1F4E79", label="h=0.2")
    ax[1].set_ylim(-8, 8)
    ax[1].set_xlabel("x")
    ax[1].set_title("derivative of a density estimate")
    ax[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(figs / "ch12_fp.pdf")


if __name__ == "__main__":
    main()
