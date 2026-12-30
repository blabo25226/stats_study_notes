"""第12章の数値実験。ローレンツ系のリヤプノフ指数と、写像 4x(1-x) の時間平均。

実行: python sim_ch12.py          （判定。不合格があれば非0で終了）
      python sim_ch12.py figure   （図 figs/ch12_lorenz.pdf も作る）

=== 実行の前に書いて固定した設定と合否の基準 ===
ローレンツ系 sigma=10, rho=28, beta=8/3。RK4、刻み h=0.01, 0.005, 0.0025。
初期値16組（[-10,10]^2 x [15,35] の一様乱数、seed=12）。過渡30を捨て、T=200。
指数は、変分方程式の解を時間0.1ごとに QR 分解し直して log|R_ii| を足して求める。
  S1 全部の h と初期値で |指数の和 + 41/3| < 0.01（理論値 -(sigma+1+beta)）。
  S2 初期値で平均した |和の誤差| の、h に対する両対数の傾きが 3.5 以上 4.5 以下（RK4 は4次）。
  S3 各 h で |2番目の指数の平均| < 0.01（理論値 0）。
  S4 各 h の組で、1番目の指数の平均と z の時間平均の差が、合成標準誤差の3倍未満。
  S5 各 h で |1番目の指数の平均 - 0.9056| < 3SE + 0.01（0.9056 は Sprott の公開値）。
  S6 各 h で |<x^2> - <xy>| < 0.2、|<xy> - beta<z>| < 0.2（有界な解なら T->infty で 0）。
軌道の点ごとの一致は合否にしない（刻みの違う解の差は表示するだけ）。
写像 x -> 4x(1-x): 初期値2000個を不変密度から作る（x=sin^2(pi U/2)、seed=34）、長さ2000。
  M1 |(1/n)sum log|4-8x| の平均 - log 2| < 3SE + 0.001。
  M2 ずれ k=1,2,3 の標本自己相関の絶対値が 5/sqrt(組の総数) 未満（理論値 0）。
"""
import pathlib
import sys

import numpy as np

SIGMA, RHO, BETA = 10.0, 28.0, 8.0 / 3.0
M, TRANS, T, TAU = 16, 30.0, 200.0, 0.1


def rhs(s):
    x, y, z = s
    return np.array([SIGMA * (y - x), x * (RHO - z) - y, x * y - BETA * z])


def rhs_var(s, Y):
    """s: (3, M)、Y: (3, 3, M)"""
    x, y, z = s
    dY = np.empty_like(Y)
    dY[0] = SIGMA * (Y[1] - Y[0])
    dY[1] = (RHO - z) * Y[0] - Y[1] - x * Y[2]
    dY[2] = y * Y[0] + x * Y[1] - BETA * Y[2]
    return dY


def rk4_state(s, h):
    k1 = rhs(s)
    k2 = rhs(s + h / 2 * k1)
    k3 = rhs(s + h / 2 * k2)
    k4 = rhs(s + h * k3)
    return s + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


def rk4_both(s, Y, h):
    k1, K1 = rhs(s), rhs_var(s, Y)
    s2 = s + h / 2 * k1
    k2, K2 = rhs(s2), rhs_var(s2, Y + h / 2 * K1)
    s3 = s + h / 2 * k2
    k3, K3 = rhs(s3), rhs_var(s3, Y + h / 2 * K2)
    s4 = s + h * k3
    k4, K4 = rhs(s4), rhs_var(s4, Y + h * K3)
    return (s + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4),
            Y + h / 6 * (K1 + 2 * K2 + 2 * K3 + K4))


def run(h):
    rng = np.random.default_rng(12)
    s = np.array([rng.uniform(-10, 10, M), rng.uniform(-10, 10, M), rng.uniform(15, 35, M)])
    for _ in range(round(TRANS / h)):
        s = rk4_state(s, h)
    Y = np.repeat(np.eye(3)[:, :, None], M, axis=2)
    logs = np.zeros((M, 3))
    stats = np.zeros((4, M))  # z, x^2, xy, 予備
    nsub, nqr = round(TAU / h), round(T / TAU)
    for _ in range(nqr):
        for _ in range(nsub):
            a = s
            s, Y = rk4_both(s, Y, h)
            # 台形公式で時間平均
            stats[0] += h / 2 * (a[2] + s[2])
            stats[1] += h / 2 * (a[0] ** 2 + s[0] ** 2)
            stats[2] += h / 2 * (a[0] * a[1] + s[0] * s[1])
        Q, R = np.linalg.qr(np.moveaxis(Y, 2, 0))
        logs += np.log(np.abs(np.diagonal(R, axis1=1, axis2=2)))
        Y = np.moveaxis(Q, 0, 2)
    return logs / T, stats / T


def se(a):
    return a.std(ddof=1) / np.sqrt(len(a))


def lorenz_experiment():
    ok = True

    def check(name, cond):
        nonlocal ok
        print(f"  {name}: {'PASS' if cond else 'FAIL'}")
        ok = ok and bool(cond)

    hs = [0.01, 0.005, 0.0025]
    res, errs = {}, []
    for h in hs:
        lam, st = run(h)
        res[h] = (lam, st)
        sumerr = lam.sum(axis=1) + (SIGMA + 1 + BETA)
        errs.append(np.abs(sumerr).mean())
        z, x2, xy = st[0], st[1], st[2]
        print(f"h={h}: lam mean={lam.mean(axis=0).round(5)} SE1={se(lam[:,0]):.4f} "
              f"sum err max={np.abs(sumerr).max():.3e} mean={errs[-1]:.3e} "
              f"<z>={z.mean():.4f}+-{se(z):.4f} |x2-xy|max={np.abs(x2-xy).max():.3f} "
              f"|xy-bz|max={np.abs(xy-BETA*z).max():.3f}")
        check("S1", np.abs(sumerr).max() < 0.01)
        check("S3", abs(lam[:, 1].mean()) < 0.01)
        check("S5", abs(lam[:, 0].mean() - 0.9056) < 3 * se(lam[:, 0]) + 0.01)
        check("S6", np.abs(x2 - xy).max() < 0.2 and np.abs(xy - BETA * z).max() < 0.2)
    slope = np.polyfit(np.log(hs), np.log(errs), 1)[0]
    print(f"slope of sum error: {slope:.3f}")
    check("S2", 3.5 <= slope <= 4.5)
    for i, a in enumerate(hs):
        for b in hs[i + 1:]:
            for name, f in (("lam1", lambda r: r[0][:, 0]), ("z", lambda r: r[1][0])):
                u, v = f(res[a]), f(res[b])
                d = abs(u.mean() - v.mean())
                lim = 3 * np.hypot(se(u), se(v))
                print(f"  S4 {name} h={a},{b}: diff={d:.4f} limit={lim:.4f}")
                check("S4", d < lim)
    return ok


def logistic_experiment():
    rng = np.random.default_rng(34)
    x = np.sin(np.pi * rng.uniform(size=2000) / 2) ** 2
    n = 2000
    X = np.empty((n, x.size))
    for k in range(n):
        X[k] = x
        x = 4 * x * (1 - x)
    avg = np.log(np.abs(4 - 8 * X)).mean(axis=0)
    ok1 = abs(avg.mean() - np.log(2)) < 3 * se(avg) + 0.001
    print(f"logistic exponent {avg.mean():.5f}+-{se(avg):.5f} (log2={np.log(2):.5f}) M1 {'PASS' if ok1 else 'FAIL'}")
    Z = X - 0.5
    var = (Z ** 2).mean()
    r = [(Z[k:] * Z[:-k]).mean() / var for k in (1, 2, 3)]
    lim = 5 / np.sqrt((n - 3) * x.size)
    ok2 = max(map(abs, r)) < lim
    print(f"autocorr {np.round(r, 5)} limit={lim:.5f} var={var:.5f} M2 {'PASS' if ok2 else 'FAIL'}")
    return ok1 and ok2


def figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["pdf.fonttype"] = 42

    h = 0.005
    a = np.array([1.0, 1.0, 20.0])
    for _ in range(round(TRANS / h)):
        a = rk4_state(a, h)
    b = a + np.array([1e-8, 0.0, 0.0])
    n = round(40 / h)
    ts = np.arange(n + 1) * h
    A, B = np.empty((n + 1, 3)), np.empty((n + 1, 3))
    A[0], B[0] = a, b
    for k in range(n):
        a, b = rk4_state(a, h), rk4_state(b, h)
        A[k + 1], B[k + 1] = a, b
    fig, ax = plt.subplots(2, 1, figsize=(6.4, 4.2), sharex=True)
    ax[0].plot(ts, A[:, 0], lw=0.9, color="#1F4E79")
    ax[0].plot(ts, B[:, 0], lw=0.9, ls="--", color="#A12A2A")
    ax[0].set_ylabel(r"$x(t)$")
    ax[1].semilogy(ts, np.linalg.norm(A - B, axis=1), lw=0.9, color="#1F4E79")
    ax[1].semilogy(ts[ts <= 25], 1e-8 * np.exp(0.9056 * ts[ts <= 25]), ls=":", color="black")
    ax[1].set_ylabel("距離", fontfamily="Yu Gothic")
    ax[1].set_xlabel(r"$t$")
    fig.tight_layout()
    out = pathlib.Path(__file__).resolve().parent.parent / "figs" / "ch12_lorenz.pdf"
    fig.savefig(out)
    d = np.linalg.norm(A - B, axis=1)
    first = ts[np.argmax(d > 1)]
    print(f"figure written; first time distance>1: {first:.2f}; max distance {d.max():.1f}")


def pointwise_report():
    """刻みの違う解の差（合否にしない）。"""
    out = []
    for h in (0.01, 0.0025):
        s = np.array([1.0, 1.0, 20.0])
        snap = {}
        for k in range(1, round(40 / h) + 1):
            s = rk4_state(s, h)
            if k % round(10 / h) == 0:
                snap[round(k * h)] = s.copy()
        out.append(snap)
    print("pointwise |h=0.01 - h=0.0025|:",
          {t: f"{np.linalg.norm(out[0][t]-out[1][t]):.2e}" for t in out[0]})


if __name__ == "__main__":
    if "figure" in sys.argv:
        figure()
    pointwise_report()
    ok = lorenz_experiment()
    ok = logistic_experiment() and ok
    sys.exit(0 if ok else 1)
