"""第10章の数値実験。

目的: (A) 幅を固定した核型ドリフト推定量の漸近分散（定理の式 V_h）。
      (B) 二重井戸の障壁(x=0)と井戸の底(x=1)での、雑音の項 N_T の分散と滞在時間の関係。
      (C) 母数を推定してから一様性を調べる KS 検定の棄却の割合（普通の表と、パラメトリック・ブートストラップ）。
      (D) 入れ子のモデルで、余分な母数を罰則 2k と k log T が選ぶ割合。
理論値は数値積分で出し、乱数を使う前に下の基準を固定した。

シード: numpy.random.SeedSequence(20261231) から spawn した独立な流れ（A, B, C, D, 図）。
合否の基準（実行の前に固定）:
  A: 平均: |mean(bhat) - b*_h| <= 3.3 SE + 0.01（0.01 は刻み Δ=0.01 の離散化の幅）。
     分散: |T Var / V_h - 1| <= 3.3 SE_rel + 0.03（0.03 は有限の T と刻みの幅）。SE_rel = sqrt(2/(R-1))。
  B: T Var(N_T) と π(K_h^2 σ^2)/κ_h^2 の比: |比-1| <= 3.3 SE_rel + 0.08
     （0.08 は有限の T とオイラー法 δ=0.005 の幅。分母が確率変数なので大きめにとる）。
  C: 真の母数: |p - 0.05| <= 3.3 SE。推定した母数で普通の表: p < 0.01。
     ブートストラップ（B=100000 本の帰無分布の分位点）: |p - 0.05| <= 3.3 SE + 0.002。
  D: |p - P(χ²_1 > 罰則)| <= 3.3 SE + 0.01（0.01 は有限の T の幅）。
  共通: SE が基準の尺度に対して大きすぎないこと（A,B の SE_rel <= 0.035）。
失敗条件: どれか1つでも基準を破る。破れたらシードを変えて通すことはしない。
"""
import pathlib
import platform
import sys

import numpy as np
import scipy
from scipy import integrate, stats

ROOT = pathlib.Path(__file__).resolve().parents[1]
FIG = ROOT / "figs" / "ch10_path.pdf"
SEQ = np.random.SeedSequence(20261231).spawn(5)  # A, B, C, 予備, 図
FAILS = []


def check(name, ok):
    print(("OK   " if ok else "FAIL ") + name)
    if not ok:
        FAILS.append(name)


def epan(v):
    return 0.75 * np.clip(1.0 - v * v, 0.0, None)


def theory(b, mu, x, h, sigma=1.0):
    """b*_h, V_h（全体）, V_h^N（雑音の項だけ）, κ_h を数値積分で求める。mu は正規化していない密度。"""
    lo, hi = -8.0, 8.0
    Z = integrate.quad(mu, lo, hi, limit=400)[0]
    m = lambda u: mu(u) / Z
    K = lambda u: epan((u - x) / h) / h
    a, c = x - h, x + h
    kap = integrate.quad(lambda u: K(u) * m(u), a, c)[0]
    bstar = integrate.quad(lambda u: K(u) * b(u) * m(u), a, c)[0] / kap
    u = np.linspace(a, c, 4001)
    f = K(u) * (b(u) - bstar) * m(u)
    F = integrate.cumulative_trapezoid(f, u, initial=0.0)
    dphi = -2.0 * F / (sigma**2 * m(u))
    V = integrate.trapezoid(sigma**2 * (K(u) + dphi) ** 2 * m(u), u) / kap**2
    VN = integrate.trapezoid(sigma**2 * K(u) ** 2 * m(u), u) / kap**2
    return bstar, V, VN, kap


def exp_A(rng):
    theta, dt, T, R, h = 1.0, 0.01, 400.0, 6000, 0.5
    n = int(round(T / dt))
    r = np.exp(-theta * dt)
    s = np.sqrt((1 - r * r) / (2 * theta))
    X = rng.normal(0.0, np.sqrt(0.5), R)
    pts = [0.0, 1.0]
    num = np.zeros((2, R))
    den = np.zeros((2, R))
    G11 = np.zeros(R)
    G12 = np.zeros(R)
    c1 = np.zeros(R)
    X0 = X.copy()
    for _ in range(n):
        Y = r * X + s * rng.standard_normal(R)
        dX = Y - X
        for j, x in enumerate(pts):
            w = epan((X - x) / h) / h
            num[j] += w * dX
            den[j] += w * dt
        G11 += X * X * dt
        G12 -= X * dt
        c1 -= X * dX
        X = Y
    b = lambda u: -theta * u
    mu = lambda u: np.exp(-theta * u * u)
    out = []
    for j, x in enumerate(pts):
        bstar, V, VN, _ = theory(b, mu, x, h)
        bh = num[j] / den[j]
        mean, se = bh.mean(), bh.std(ddof=1) / np.sqrt(R)
        tv = T * bh.var(ddof=1)
        serel = np.sqrt(2.0 / (R - 1))
        print(f"A x={x}: b*={bstar:.4f} mean={mean:.4f} (SE {se:.4f}); V_h={V:.4f} TVar={tv:.4f} (SE {tv*serel:.4f}); V_N={VN:.4f}")
        check(f"A mean x={x}", abs(mean - bstar) <= 3.3 * se + 0.01)
        check(f"A var x={x}", abs(tv / V - 1) <= 3.3 * serel + 0.03 and serel <= 0.035)
        out.append((x, bstar, mean, se, V, tv, tv * serel))
    # D: 入れ子のモデル。b = θ1(-x) + θ2（真は θ2 = 0）
    G22 = T
    c2 = X - X0
    lam = (c2 - G12 * c1 / G11) ** 2 / (G22 - G12**2 / G11)
    for name, pen in (("2", 2.0), ("logT", np.log(T))):
        p = np.mean(lam > pen)
        p0 = stats.chi2.sf(pen, 1)
        se = np.sqrt(p * (1 - p) / R)
        print(f"D penalty {name}={pen:.3f}: p={p:.4f} (SE {se:.4f}) theory={p0:.4f}")
        check(f"D {name}", abs(p - p0) <= 3.3 * se + 0.01)


def dw_drift(x):
    return -4.0 * x * (x * x - 1.0)


def dw_mu(x):
    return np.exp(-2.0 * (x * x - 1.0) ** 2)


def stationary_sample(rng, R):
    g = np.linspace(-3, 3, 20001)
    cdf = integrate.cumulative_trapezoid(dw_mu(g), g, initial=0.0)
    cdf /= cdf[-1]
    return np.interp(rng.random(R), cdf, g)


def exp_B(rng):
    dt, T, R, h = 0.005, 400.0, 3000, 0.25
    n = int(round(T / dt))
    X = stationary_sample(rng, R)
    pts = [0.0, 1.0]
    M = np.zeros((2, R))
    D = np.zeros((2, R))
    sq = np.sqrt(dt)
    for _ in range(n):
        dW = sq * rng.standard_normal(R)
        for j, x in enumerate(pts):
            v = (X - x) / h
            near = np.abs(v) < 1
            w = np.where(near, 0.75 * (1 - v * v) / h, 0.0)
            M[j] += w * dW
            D[j] += w * dt
        X = X + dw_drift(X) * dt + dW
    res = []
    for j, x in enumerate(pts):
        bstar, V, VN, kap = theory(dw_drift, dw_mu, x, h)
        N = M[j] / D[j]
        tv = T * N.var(ddof=1)
        serel = np.sqrt(2.0 / (R - 1))
        occ = D[j].mean() / T
        occ_se = D[j].std(ddof=1) / T / np.sqrt(R)
        print(f"B x={x}: kappa={kap:.4f} meanD/T={occ:.4f} (SE {occ_se:.5f}); V_N={VN:.4f} TVar(N)={tv:.4f} (SE {tv*serel:.4f}); V_full={V:.4f}")
        check(f"B var x={x}", abs(tv / VN - 1) <= 3.3 * serel + 0.08 and serel <= 0.035)
        res.append((x, kap, occ, VN, tv, tv * serel, V))
    print(f"B ratio var(0)/var(1)={res[0][4]/res[1][4]:.3f} theory={res[0][3]/res[1][3]:.3f}; occ(1)/occ(0)={res[1][2]/res[0][2]:.3f}")


def ks_stat(U):
    U = np.sort(U, axis=1)
    n = U.shape[1]
    i = np.arange(1, n + 1)
    return np.maximum((i / n - U).max(axis=1), (U - (i - 1) / n).max(axis=1))


def exp_C(rng):
    n, R, B = 200, 20000, 100000
    crit = stats.kstwo.isf(0.05, n)
    Z = rng.standard_normal((R, n))  # 真の μ で標準化した残差
    Zh = Z - Z.mean(axis=1, keepdims=True)  # 推定した μ での残差
    Dt = ks_stat(stats.norm.cdf(Z))
    De = ks_stat(stats.norm.cdf(Zh))
    boot = []
    for _ in range(10):
        Y = rng.standard_normal((B // 10, n))
        boot.append(ks_stat(stats.norm.cdf(Y - Y.mean(axis=1, keepdims=True))))
    bq = np.quantile(np.concatenate(boot), 0.95)
    for name, p, ok in (("true mu, table", np.mean(Dt > crit), "a"),
                        ("estimated, table", np.mean(De > crit), "b"),
                        ("estimated, bootstrap", np.mean(De > bq), "c")):
        se = np.sqrt(max(p * (1 - p), 1.0 / R) / R)
        print(f"C {name}: p={p:.4f} (SE {se:.4f})")
        if ok == "a":
            check("C true", abs(p - 0.05) <= 3.3 * se)
        elif ok == "b":
            check("C estimated table", p < 0.01)
        else:
            check("C bootstrap", abs(p - 0.05) <= 3.3 * se + 0.002)
    print(f"C critical values: table={crit:.4f} bootstrap={bq:.4f}")


def figure(rng):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dt, T, h = 0.005, 100.0, 0.2
    n = int(round(T / dt))
    X = np.empty(n + 1)
    X[0] = 1.0
    e = np.sqrt(dt) * rng.standard_normal(n)
    for k in range(n):
        X[k + 1] = X[k] + dw_drift(X[k]) * dt + e[k]
    dX = np.diff(X)
    grid = np.linspace(-1.8, 1.8, 181)
    W = epan((X[:-1][None, :] - grid[:, None]) / h) / h
    D = W.sum(axis=1) * dt
    with np.errstate(invalid="ignore", divide="ignore"):
        bhat = np.where(D > 0, (W @ dX) / D, np.nan)
    se = np.sqrt((W**2).sum(axis=1) * dt) / np.where(D > 0, D, np.nan)
    plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42})
    fig = plt.figure(figsize=(6.4, 3.2))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.15, 1], height_ratios=[2.3, 1], hspace=0.12, wspace=0.3)
    a = fig.add_subplot(gs[:, 0])
    a.plot(np.arange(0, n + 1, 10) * dt, X[::10], lw=0.4, color="#1f4e99")
    a.set_xlabel("$t$")
    a.set_ylabel("$X_t$")
    b = fig.add_subplot(gs[0, 1])
    b.fill_between(grid, bhat - 2 * se, bhat + 2 * se, color="#1f4e99", alpha=0.18, lw=0)
    b.plot(grid, bhat, color="#1f4e99", lw=1.0, label=r"$\hat b_h$")
    b.plot(grid, dw_drift(grid), "--", color="#b03030", lw=1.0, label="$b$")
    b.set_ylim(-12, 12)
    b.set_xlim(-1.8, 1.8)
    b.legend(frameon=False, loc="upper right")
    b.tick_params(labelbottom=False)
    c = fig.add_subplot(gs[1, 1])
    c.fill_between(grid, D, color="#777777", lw=0)
    c.set_xlim(-1.8, 1.8)
    c.set_xlabel("$x$")
    c.set_ylabel("$D_T(x)$")
    fig.savefig(FIG, bbox_inches="tight", metadata={"CreationDate": None})
    i0 = np.argmin(np.abs(grid))
    i1 = np.argmin(np.abs(grid - 1))
    print(f"fig: D(0)={D[i0]:.2f} D(1)={D[i1]:.2f} D(-1)={D[np.argmin(np.abs(grid+1))]:.2f} se(0)={se[i0]:.3f} se(1)={se[i1]:.3f} range=({X.min():.2f},{X.max():.2f}) crossings={int(np.sum(np.diff(np.sign(X[np.abs(X)>0.7]))!=0))}")


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor

    print("python", platform.python_version(), "numpy", np.__version__, "scipy", scipy.__version__)
    parts = {"A": (exp_A, 0), "B": (exp_B, 1), "C": (exp_C, 2)}
    if len(sys.argv) > 1:
        key = sys.argv[1]
        fn, i = parts[key]
        fn(np.random.default_rng(SEQ[i]))
    else:
        import subprocess
        procs = {k: subprocess.Popen([sys.executable, __file__, k], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                     text=True, encoding="utf-8") for k in parts}
        figure(np.random.default_rng(SEQ[4]))
        for k, p in procs.items():
            out = p.communicate()[0]
            print(out, end="")
            if p.returncode != 0 or "FAIL" in out:
                FAILS.append(k)
    if FAILS:
        print("failed:", FAILS)
        sys.exit(1)
