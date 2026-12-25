"""SV1 第9章の数値実験（少数イベントの偏り、非比例ハザードの下の極限）。

以下の設定と合否の基準は、結果を見る前に書いて固定した。

実験A（少数イベント）
  モデル: 共変量5個は独立な Be(0.3)、beta=(1,0.5,0,0,0)、基準ハザード1（指数分布）。
  標本の大きさ n=2d、d 番目のイベントで全員を打ち切る（Type II 打ち切り）。d=10,25,50,100。
  反復 R=5000。推定は部分尤度の最尤推定(MLE)とファース補正(Firth)。
  収束の定義: スコア（Firth は修正スコア）の最大絶対値 < 1e-7 かつ max|beta_k| <= 10。
  MLE が収束しない反復は「単調尤度などで有限の推定値なし」と数え、MLE の偏りからは除く（除くことを表に書く）。
  共変量の列がどのリスク集合でも一定の反復は、どちらの方法でも推定できないので別に数える。
  対象は beta_1（真値1）。被覆確率は名目95%のワルド区間（分散は情報行列の逆）。
  判定:
    A1 d=10,25 で、MLE の beta_1 の偏り > 3 MCSE（真値より大きい側）。
    A2 MLE の偏りは d=10 が d=100 より 3 MCSE（合成）以上大きい。
    A3 収束しない割合は d について非増加。
    A4 d=10,25 で |Firth の偏り| < |MLE の偏り|。
    A5 推定できる反復では、Firth はすべて収束する。

実験B（非比例ハザード）
  2群 Z~Be(0.5)。群0のハザードは1。群1は t<=1 で0.5、t>1 で2。
  打ち切り: (i) 全員 t=1 (ii) 全員 t=4 (iii) 指数分布（率1）。
  n=2000、R=400。
  判定:
    B1 3設定とも |平均(beta_hat) - beta*| <= 3 MCSE（beta* は極限の方程式を数値積分で解いた値）。
    B2 MCSE <= (beta* の設定間の差の最小値)/10。
    B3 対照（群1のハザードが常に0.5）では、3設定とも |平均 - log 0.5| <= 3 MCSE（失敗条件の点検）。
    B4 6設定とも、サンドイッチ標準誤差の平均 / beta_hat の標準偏差 が [0.9,1.1]。
  モデル標準誤差との比は報告だけ（判定しない）。
"""
import json
import os
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import scipy

HERE = pathlib.Path(__file__).resolve().parent
SEED = 20261225
RA, RB, NB = 5000, 400, 2000
BETA_A = np.array([1.0, 0.5, 0.0, 0.0, 0.0])


def risk_sums(Z, beta, order3):
    """Z: (B,n,p)。時刻の昇順に並んでいる。各行 i のリスク集合は i 以降。"""
    r = np.exp(np.einsum("bnp,bp->bn", Z, beta))

    def rc(a):
        return np.flip(np.cumsum(np.flip(a, 1), 1), 1)

    S0 = rc(r)
    a1 = r[..., None] * Z
    S1 = rc(a1)
    a2 = a1[..., :, None] * Z[..., None, :]
    S2 = rc(a2)
    S3 = rc(a2[..., None] * Z[..., None, None, :]) if order3 else None
    return S0, S1, S2, S3


def quantities(Z, beta, ev, firth):
    """ev: (B,n) のイベント指示。U, I, （Firth なら）修正項を返す。"""
    m = int(ev.sum(1).max())
    idx = np.argsort(-ev, axis=1, kind="stable")[:, :m]  # 事象の行
    mask = np.take_along_axis(ev, idx, 1).astype(float)
    S0, S1, S2, S3 = risk_sums(Z, beta, firth)
    s0 = np.take_along_axis(S0, idx, 1)
    E = np.take_along_axis(S1, idx[..., None], 1) / s0[..., None]
    M2 = np.take_along_axis(S2, idx[..., None, None], 1) / s0[..., None, None]
    V = M2 - E[..., :, None] * E[..., None, :]
    Ze = np.take_along_axis(Z, idx[..., None], 1)
    U = np.einsum("bj,bjk->bk", mask, Ze - E)
    Info = np.einsum("bj,bjkl->bkl", mask, V)
    adj = None
    if firth:
        M3 = np.take_along_axis(S3, idx[..., None, None, None], 1) / s0[..., None, None, None]
        EM2 = E[..., :, None, None] * M2[..., None, :, :]
        T = (M3 - EM2 - EM2.transpose(0, 1, 3, 2, 4) - EM2.transpose(0, 1, 3, 4, 2)
             + 2 * E[..., :, None, None] * E[..., None, :, None] * E[..., None, None, :])
        dI = np.einsum("bj,bjklm->bklm", mask, T)
        Inv = np.linalg.pinv(Info)
        adj = 0.5 * np.einsum("bkl,blkm->bm", Inv, dI)
    return U, Info, adj


def fit(Z, ev, firth, iters):
    B, _, p = Z.shape
    beta = np.zeros((B, p))
    done = np.zeros(B, bool)
    Inf_out = np.tile(np.eye(p), (B, 1, 1))
    for _ in range(iters):
        act = np.where(~done)[0]
        if act.size == 0:
            break
        U, Info, adj = quantities(Z[act], beta[act], ev[act], firth)
        if firth:
            U = U + adj
        Inf_out[act] = Info
        conv = np.abs(U).max(1) < 1e-7
        done[act[conv]] = True
        step = np.einsum("bkl,bl->bk", np.linalg.pinv(Info + 1e-10 * np.eye(p)), U)
        nrm = np.abs(step).max(1, keepdims=True)
        step *= np.minimum(1.0, 1.0 / np.maximum(nrm, 1e-300))
        new = np.clip(beta[act] + step, -25, 25)
        beta[act[~conv]] = new[~conv]
    ok = done & (np.abs(beta).max(1) <= 10)
    return beta, ok, Inf_out


def fit_chunk(job):
    z, e = job
    _, I0, _ = quantities(z, np.zeros((len(z), 5)), e, False)
    est = np.linalg.eigvalsh(I0)[:, 0] > 1e-9
    b, ok, I = fit(z, e, False, 60)
    bf, okf, If = fit(z, e, True, 300)
    return est, b, ok, I, bf, okf, If


def exp_a(ss, pool):
    out = {}
    for d, child in zip((10, 25, 50, 100), ss.spawn(4)):
        rng = np.random.default_rng(child)
        n = 2 * d
        Z = (rng.random((RA, n, 5)) < 0.3).astype(float)
        T = rng.exponential(size=(RA, n)) * np.exp(-Z @ BETA_A)
        order = np.argsort(T, axis=1)
        Z = np.take_along_axis(Z, order[..., None], 1)
        ev = np.zeros((RA, n), dtype=np.int8)
        ev[:, :d] = 1
        # 推定できるか: beta=0 の情報行列が正則（正則性は beta に依らない）
        chunk = max(1, 40000 // n)
        jobs = [(Z[s:s + chunk], ev[s:s + chunk]) for s in range(0, RA, chunk)]
        res = {k: [] for k in ("est", "mle", "mok", "mI", "fir", "fok", "fI")}
        for part in pool.map(fit_chunk, jobs):
            for k, v in zip(res, part):
                res[k].append(v)
        res = {k: np.concatenate(v) for k, v in res.items()}
        est = res["est"]
        row = {"d": d, "n": n, "R": RA, "not_estimable": int((~est).sum())}
        for name, b, ok, I in (("mle", res["mle"], res["mok"], res["mI"]),
                               ("firth", res["fir"], res["fok"], res["fI"])):
            use = est & ok
            x = b[use, 0]
            se = np.sqrt(np.linalg.inv(I[use])[:, 0, 0])
            cov = np.abs(x - 1.0) <= 1.959964 * se
            row[name] = {
                "nonconv": int((est & ~ok).sum()),
                "nonconv_rate": float((est & ~ok).sum() / est.sum()),
                "bias": float(x.mean() - 1.0),
                "mcse": float(x.std(ddof=1) / np.sqrt(len(x))),
                "median_bias": float(np.median(x) - 1.0),
                "coverage": float(cov.mean()),
                "coverage_mcse": float(np.sqrt(cov.mean() * (1 - cov.mean()) / len(x))),
            }
        out[str(d)] = row
    return out


# ---------------- 実験B ----------------
def gl(a, b, n=400):
    x, w = np.polynomial.legendre.leggauss(n)
    return (b - a) / 2 * x + (a + b) / 2, (b - a) / 2 * w


def beta_star(kind, late=2.0, tau=None):
    """極限の方程式 h(beta)=0 を解く。kind: 'adm'（tau で打ち切り）か 'exp'。"""
    end = tau if kind == "adm" else 40.0
    pieces = [(0.0, min(1.0, end))] + ([(1.0, end)] if end > 1 else [])
    ts, ws, late_flag = [], [], []
    for k, (a, b) in enumerate(pieces):
        t, w = gl(a, b)
        ts.append(t)
        ws.append(w)
        late_flag.append(np.full(t.size, k == 1))
    t, w, lf = map(np.concatenate, (ts, ws, late_flag))
    G = np.exp(-t) if kind == "exp" else 1.0
    S0 = np.exp(-t)
    lam1 = np.where(lf, late, 0.5)
    S1 = np.where(lf, np.exp(-0.5 - late * (t - 1)), np.exp(-0.5 * t))
    dens = 0.5 * (lam1 * S1 + S0) * G
    etrue = lam1 * S1 / (lam1 * S1 + S0)
    lo, hi = -10.0, 10.0
    for _ in range(80):
        mid = (lo + hi) / 2
        th = np.exp(mid)
        h = np.sum(w * (etrue - th * S1 / (th * S1 + S0)) * dens)
        lo, hi = (mid, hi) if h > 0 else (lo, mid)
    return (lo + hi) / 2


def gen_b(rng, R, n, late, kind, tau):
    z = (rng.random((R, n)) < 0.5).astype(float)
    A = rng.exponential(size=(R, n))  # 累積ハザードの値
    T1 = np.where(A <= 0.5, A / 0.5, 1 + (A - 0.5) / late)
    T = np.where(z == 1, T1, A)
    C = np.full((R, n), tau) if kind == "adm" else rng.exponential(size=(R, n))
    X = np.minimum(T, C)
    d = (T <= C).astype(float)
    o = np.argsort(X, axis=1)
    return (np.take_along_axis(z, o, 1), np.take_along_axis(d, o, 1))


def fit_binary(z, d):
    """1共変量（0/1）、同時刻なし。beta, サンドイッチSE, モデルSE を返す。"""
    n1 = np.flip(np.cumsum(np.flip(z, 1), 1), 1)
    n = z.shape[1]
    n0 = np.arange(n, 0, -1)[None, :] - n1
    b = np.zeros(len(z))
    for _ in range(30):
        th = np.exp(b)[:, None]
        p = n1 * th / (n1 * th + n0)
        U = np.sum(d * (z - p), 1)
        I = np.sum(d * p * (1 - p), 1)
        b += np.clip(U / I, -1, 1)
    th = np.exp(b)[:, None]
    W = n1 * th + n0
    p = n1 * th / W
    U = np.sum(d * (z - p), 1)
    assert np.abs(U).max() < 1e-8
    I = np.sum(d * p * (1 - p), 1)
    r = np.where(z == 1, th, 1.0)
    H = np.cumsum(d / W, 1)          # ブレスロー
    HE = np.cumsum(d * p / W, 1)
    res = d * (z - p) - r * (z * H - HE)  # スコア残差
    assert np.abs(res.sum(1)).max() < 1e-7
    return b, np.sqrt(np.sum(res ** 2, 1)) / I, 1 / np.sqrt(I)


def exp_b(ss):
    out = []
    settings = [("adm", 1.0), ("adm", 4.0), ("exp", None)]
    children = ss.spawn(6)
    i = 0
    for late in (2.0, 0.5):
        for kind, tau in settings:
            rng = np.random.default_rng(children[i])
            i += 1
            z, d = gen_b(rng, RB, NB, late, kind, tau)
            b, rse, mse = fit_binary(z, d)
            bs = beta_star(kind, late, tau)
            sd = b.std(ddof=1)
            out.append({"late": late, "kind": kind, "tau": tau, "beta_star": bs,
                        "mean": float(b.mean()), "mcse": float(sd / np.sqrt(RB)),
                        "sd": float(sd), "robust_ratio": float(rse.mean() / sd),
                        "model_ratio": float(mse.mean() / sd),
                        "events": float(d.sum(1).mean())})
    return out


def figure(b_rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": ["Yu Gothic", "Meiryo", "MS Gothic"], "pdf.fonttype": 42})
    taus = np.linspace(0.2, 6, 120)
    fig, ax = plt.subplots(figsize=(6.0, 2.7))
    ax.plot(taus, [beta_star("adm", 2.0, t) for t in taus], color="#1F4E79", lw=2,
            label=r"極限 $\beta^*(\tau)$（全員を $\tau$ で打ち切る）")
    ax.axhline(np.log(0.5), color="gray", ls=":", label=r"$\log 0.5$")
    ax.axhline(beta_star("exp", 2.0), color="#A12A2A", ls="--",
               label="極限（打ち切りは率1の指数分布）")
    pts = [r for r in b_rows if r["late"] == 2.0 and r["kind"] == "adm"]
    ax.errorbar([r["tau"] for r in pts], [r["mean"] for r in pts],
                yerr=[3 * r["mcse"] for r in pts], fmt="o", color="black", ms=4,
                label="実験の平均（±3倍の標準誤差）")
    ax.set_xlabel(r"$\tau$")
    ax.set_ylabel(r"$\beta$")
    ax.legend(frameon=False, fontsize=8, loc="center right", bbox_to_anchor=(1.0, 0.27))
    fig.tight_layout()
    fig.savefig(HERE.parent / "figs" / "ch09_limit.pdf", metadata={"CreationDate": None})


def main():
    print("python", sys.version.split()[0], "numpy", np.__version__, "scipy", scipy.__version__)
    sa, sb = np.random.SeedSequence(SEED).spawn(2)
    B = exp_b(sb)
    with ProcessPoolExecutor(max_workers=min(8, os.cpu_count() or 1)) as pool:
        A = exp_a(sa, pool)
    for r in B:
        print("B", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    for k, r in A.items():
        print("A", k, "not_estimable", r["not_estimable"])
        for m in ("mle", "firth"):
            print("   ", m, {a: (round(v, 4) if isinstance(v, float) else v) for a, v in r[m].items()})
    j = {}
    j["A1"] = all(A[d]["mle"]["bias"] > 3 * A[d]["mle"]["mcse"] for d in ("10", "25"))
    a, c = A["10"]["mle"], A["100"]["mle"]
    j["A2"] = a["bias"] - c["bias"] > 3 * np.hypot(a["mcse"], c["mcse"])
    rates = [A[d]["mle"]["nonconv_rate"] for d in ("10", "25", "50", "100")]
    j["A3"] = all(x >= y for x, y in zip(rates, rates[1:]))
    j["A4"] = all(abs(A[d]["firth"]["bias"]) < abs(A[d]["mle"]["bias"]) for d in ("10", "25"))
    j["A5"] = all(A[d]["firth"]["nonconv"] == 0 for d in A)
    nph, ph = B[:3], B[3:]
    j["B1"] = all(abs(r["mean"] - r["beta_star"]) <= 3 * r["mcse"] for r in nph)
    bs = [r["beta_star"] for r in nph]
    gap = min(abs(bs[0] - bs[1]), abs(bs[0] - bs[2]), abs(bs[1] - bs[2]))
    j["B2"] = all(r["mcse"] <= gap / 10 for r in nph)
    j["B3"] = all(abs(r["mean"] - np.log(0.5)) <= 3 * r["mcse"] for r in ph)
    j["B4"] = all(0.9 <= r["robust_ratio"] <= 1.1 for r in B)
    j = {k: bool(v) for k, v in j.items()}
    print("judge", j)
    (HERE / "sim_ch09_result.json").write_text(
        json.dumps({"seed": SEED, "A": A, "B": B, "judge": j}, indent=1), encoding="utf-8")
    figure(B)
    if not all(j.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
