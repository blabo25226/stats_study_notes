"""第2章の数値実験（リッジの偏り・分散・予測の誤差）。

目的：ch02 の理論式（係数の平均2乗誤差 M(λ)、標本内の予測誤差 P(λ)、有効自由度 df(λ)、偏りの2乗）を
      モンテカルロと比べる。λ をデータから選ぶ規則の誤差を記録する。誤差の無相関を外すと結論が壊れることを見る。
シード：20261226, 20261227, 20261228（計画行列は別のシード 7 で1回だけ作り、固定する）。
      各シードから SeedSequence(seed).spawn で、実験ごとに独立な乱数列を分ける。
反復数：経路の実験は1シードあたり N=200000、λを選ぶ実験は N=50000、1次元の規則は N=10^6。
合格の基準（実行の前に固定）：
  (a) M, P, df：|推定 - 理論| <= z*SE かつ SE <= 0.02*|理論|。
  (b) 偏りの2乗：|推定 - 理論| <= z*SE かつ SE <= 0.02*M(λ)（SE は100個のバッチから）。
  (c) 相関した誤差：組み合わせ a の2乗誤差の差（リッジ-OLS）が理論値と z*SE 以内で、差が正。
  (d) 1次元の規則：リスクが数値積分の値と z*SE 以内（SE <= 0.02*理論）。
  z は両側確率 0.005/k に対応（k はこのスクリプトで判定する量の個数）。
  λをデータから選ぶ実験は記録だけで、合否は付けない。
失敗条件：(a)〜(d) のどれかが基準を満たさなければ非0で終わる。
乱数の版などは実行時に表示する。
"""
import pathlib
import platform
import sys

import numpy as np
import scipy
from scipy import integrate, stats

SEEDS = [20261226, 20261227, 20261228]
SIGMA = 1.0
LAMS = [0.0, 0.1, 0.5, 1.0, 4.0, 16.0, 64.0]
BETA = np.array([1.0, -0.5, 0.5, 0.5])
N_PATH, N_SEL, N_ONE, NB = 200_000, 50_000, 1_000_000, 100


def design():
    r = np.random.default_rng(7)
    z = r.standard_normal((40, 4))
    X = z.copy()
    X[:, 1] = 0.95 * z[:, 0] + np.sqrt(1 - 0.95**2) * z[:, 1]
    X[:, 3] = 0.8 * z[:, 2] + 0.6 * z[:, 3]
    return X


def theory(X, lam):
    n, p = X.shape
    U, d, Vt = np.linalg.svd(X, full_matrices=False)
    al = Vt @ BETA
    bias2 = np.sum((lam * al / (d**2 + lam)) ** 2)
    var = SIGMA**2 * np.sum(d**2 / (d**2 + lam) ** 2)
    P = np.sum(d**2 * ((lam * al) ** 2 + SIGMA**2 * d**2) / (d**2 + lam) ** 2) / n
    df = np.sum(d**2 / (d**2 + lam))
    return dict(M=bias2 + var, P=P, df=df, bias2=bias2, var=var)


def se(v):
    return v.std(ddof=1) / np.sqrt(len(v))


def path(X, stream):
    n, p = X.shape
    G = X.T @ X
    rng = np.random.default_rng(stream)
    mu = X @ BETA
    E = SIGMA * rng.standard_normal((N_PATH, n))
    Y = mu + E
    out = []
    for lam in LAMS:
        H = np.linalg.solve(G + lam * np.eye(p), X.T)
        B = Y @ H.T
        D = B - BETA
        fit = B @ X.T
        coef = np.sum(D**2, axis=1)
        pred = np.sum((D @ X.T) ** 2, axis=1) / n
        dfv = np.sum(E * fit, axis=1) / SIGMA**2
        bs = []
        for Bb in np.split(B, NB):
            bs.append(np.sum((Bb.mean(0) - BETA) ** 2) - np.sum(Bb.var(0, ddof=1)) / len(Bb))
        bs = np.array(bs)
        out.append(dict(M=(coef.mean(), se(coef)), P=(pred.mean(), se(pred)),
                        df=(dfv.mean(), se(dfv)), bias2=(bs.mean(), se(bs))))
    return out


def selected(X, stream):
    """Cp 型の基準 T(λ)+2σ^2 df(λ)/n を最小にする λ を、標本ごとに格子から選ぶ。"""
    n, p = X.shape
    U, d, Vt = np.linalg.svd(X, full_matrices=False)
    rng = np.random.default_rng(stream)
    Y = X @ BETA + SIGMA * rng.standard_normal((N_SEL, n))
    grid = np.concatenate([[0.0], np.logspace(-3, 3, 61)])
    z = Y @ U  # u_j^T y
    out_of = np.sum(Y**2, axis=1) - np.sum(z**2, axis=1)
    crit, coef, pred = [], [], []
    al = Vt @ BETA
    for lam in grid:
        s = d**2 / (d**2 + lam)
        T = (out_of + np.sum(((1 - s) * z) ** 2, axis=1)) / n
        crit.append(T + 2 * SIGMA**2 * s.sum() / n)
        a = d / (d**2 + lam) * z - al
        coef.append(np.sum(a**2, axis=1))
        pred.append(np.sum((d * a) ** 2, axis=1) / n)
    crit, coef, pred = map(np.array, (crit, coef, pred))
    k = np.argmin(crit, axis=0)
    idx = np.arange(N_SEL)
    dc = coef[k, idx] - coef[0]
    dp = pred[k, idx] - pred[0]
    return (dc.mean(), se(dc), dp.mean(), se(dp), float(np.mean(dc > 0)))


def corr_errors(stream):
    """n=p=2, X=diag(1,0.1), β=0, 誤差の相関 0.5。組み合わせ a=(30,-1)。"""
    X = np.diag([1.0, 0.1])
    lam, a = 0.01, np.array([30.0, -1.0])
    V = np.array([[1.0, 0.5], [0.5, 1.0]])
    A = np.linalg.inv(X.T @ X + lam * np.eye(2))
    M0 = np.linalg.inv(X) @ V @ np.linalg.inv(X).T
    Ml = A @ X.T @ V @ X @ A
    th = a @ (Ml - M0) @ a
    rng = np.random.default_rng(stream)
    E = rng.multivariate_normal(np.zeros(2), V, size=N_PATH)
    e0 = E @ np.linalg.inv(X).T @ a
    el = E @ (A @ X.T).T @ a
    diff = el**2 - e0**2
    return diff.mean(), se(diff), th


def one_dim(stream, b):
    rng = np.random.default_rng(stream)
    y = b + rng.standard_normal(N_ONE)
    loss = (y**3 / (1 + y**2) - b) ** 2
    th = integrate.quad(lambda t: (t**3 / (1 + t**2) - b) ** 2 * stats.norm.pdf(t - b),
                        b - 12, b + 12, limit=200)[0]
    return loss.mean(), se(loss), th


def figure(X, emp):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "Yu Gothic", "pdf.fonttype": 42, "font.size": 9})
    lg = np.logspace(-2, 2, 200)
    th = [theory(X, l) for l in lg]
    t0 = theory(X, 0.0)
    fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.6))
    ax[0].plot(lg, [t["bias2"] for t in th], "--", color="#B35C00", label="偏りの2乗")
    ax[0].plot(lg, [t["var"] for t in th], ":", color="#2E6B30", label="分散")
    ax[0].plot(lg, [t["M"] for t in th], color="#1F4E79", label="和 M(λ)")
    ax[0].axhline(t0["M"], color="#555555", lw=0.8)
    ax[0].plot(LAMS[1:], [e["M"][0] for e in emp[1:]], "o", color="#1F4E79", ms=4)
    ax[0].plot(LAMS[1:], [e["bias2"][0] for e in emp[1:]], "s", color="#B35C00", ms=3)
    ax[0].set_title("係数の誤差")
    ax[0].legend(frameon=False)
    ax[1].plot(lg, [t["P"] for t in th], color="#1F4E79", label="P(λ)")
    ax[1].axhline(t0["P"], color="#555555", lw=0.8, label="最小二乗")
    ax[1].plot(LAMS[1:], [e["P"][0] for e in emp[1:]], "o", color="#1F4E79", ms=4)
    ax[1].set_title("標本内の予測の誤差")
    ax[1].legend(frameon=False)
    for a in ax:
        a.set_xscale("log")
        a.set_xlabel("λ")
        a.set_yscale("log")
    ax[0].set_ylim(1e-3, 10)
    fig.tight_layout()
    out = pathlib.Path(__file__).resolve().parent.parent / "figs"
    out.mkdir(exist_ok=True)
    fig.savefig(out / "ch02_path.pdf", metadata={"CreationDate": None})


def main():
    print(platform.python_version(), np.__version__, scipy.__version__)
    X = design()
    d2 = np.linalg.svd(X, compute_uv=False) ** 2
    print("d^2 =", np.round(d2, 3), "2sigma^2/|beta|^2 =", round(2 / (BETA @ BETA), 3))
    k = len(SEEDS) * (len(LAMS) * 4 + 1 + 2)
    z = stats.norm.isf(0.0025 / k)
    print(f"k={k} z={z:.2f}")
    bad = []
    first = None
    for seed in SEEDS:
        s_path, s_sel, s_corr, s_one0, s_one5 = np.random.SeedSequence(seed).spawn(5)
        emp = path(X, s_path)
        first = first or emp
        for lam, e in zip(LAMS, emp):
            t = theory(X, lam)
            zs = []
            for key in ("M", "P", "df", "bias2"):
                m, s = e[key]
                scale = t["M"] if key == "bias2" else abs(t[key])
                if not (abs(m - t[key]) <= z * s and s <= 0.02 * scale):
                    bad.append((seed, lam, key, m, t[key], s))
                zs.append((m - t[key]) / s)
            print(f"seed {seed} lam {lam:>5}: M {e['M'][0]:.4f}/{t['M']:.4f}({e['M'][1]:.4f}) "
                  f"P {e['P'][0]:.4f}/{t['P']:.4f} df {e['df'][0]:.3f}/{t['df']:.3f}({e['df'][1]:.3f}) "
                  f"bias2 {e['bias2'][0]:.4f}/{t['bias2']:.4f} maxz {max(map(abs, zs)):.1f}")
        m, s, th = corr_errors(s_corr)
        print(f"  corr: diff {m:.2f} theory {th:.2f} se {s:.2f}")
        if not (abs(m - th) <= z * s and m > 0):
            bad.append((seed, "corr", m, th, s))
        for b, stream in ((0.0, s_one0), (5.0, s_one5)):
            m, s, th = one_dim(stream, b)
            print(f"  one-dim beta={b}: risk {m:.4f} quad {th:.4f} se {s:.4f}")
            if not (abs(m - th) <= z * s and s <= 0.02 * th):
                bad.append((seed, "one", b, m, th, s))
        dc, sc, dp, sp, frac = selected(X, s_sel)
        print(f"  selected-OLS: coef {dc:.4f}({sc:.4f}) pred {dp:.5f}({sp:.5f}) P(worse)={frac:.3f}")
    figure(X, first)
    print("failures:", bad)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
