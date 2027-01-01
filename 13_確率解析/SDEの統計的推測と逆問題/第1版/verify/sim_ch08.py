"""E9: プロファイル尤度による識別可能性の診断（第8章）。

モデル: dX = -theta X dt + sigma dW（定常）, Y_i = kappa X_{i*Delta} + eps_i,
eps_i ~ N(0, omega^2)。尤度はカルマンフィルタ。

合否の基準（実行前に固定。結果を見て変えない）
  C1: sigma も未知のとき、kappa in [0.5, 8] で尤離度 d の max-min < 1e-4。
  C2: sigma = 1 既知のとき、d(2) < 10.83 かつ d(0.5) > 3.841 かつ d(8) > 3.841。
  C3: 短く弱い記録（20 個, omega=1.5）の theta のプロファイルが、theta=200 で
      独立同一分布の正規モデル（平均 0）の最大対数尤度と 1e-6 以内で一致する。
  C4: 200 組の繰り返しで、sigma 未知の当てはめの kappa_hat*sigma_hat の中央値が
      真値 2 の 0.8 倍から 1.2 倍の範囲にある。
シード 20261232。失敗したら非 0 で終わる。
実行後の変更: 繰り返しの当てはめは初め「sigma=1 既知の kappa」と「sigma 未知の
kappa*sigma」の 2 通りを書いていたが、同じ最適化で値が一致するため 1 つにした
（基準 C4 は変えていない）。
"""
import math
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize

SEED = 20261232
THETA, SIGMA, KAPPA, OMEGA, DT, N = 1.0, 1.0, 2.0, 0.5, 0.5, 201
REPS = 200


def simulate(rng, n, omega):
    phi = math.exp(-THETA * DT)
    v = SIGMA**2 / (2 * THETA)
    x = np.empty(n)
    x[0] = rng.normal(0, math.sqrt(v))
    z = rng.normal(0, math.sqrt(v * (1 - phi**2)), n)
    for i in range(1, n):
        x[i] = phi * x[i - 1] + z[i]
    return KAPPA * x + rng.normal(0, omega, n)


def loglik(y, theta, s2, w2):
    """s2 = kappa^2 sigma^2/(2 theta), w2 = omega^2。状態は kappa X。"""
    phi = math.exp(-theta * DT)
    q = s2 * (1 - phi * phi)
    m, p, ll = 0.0, s2, 0.0
    for i, yi in enumerate(y.tolist()):
        if i:
            m, p = phi * m, phi * phi * p + q
        f = p + w2
        e = yi - m
        ll -= 0.5 * (math.log(2 * math.pi * f) + e * e / f)
        k = p / f
        m, p = m + k * e, (1 - k) * p
    return ll


def _min(fun, starts):
    best = None
    for s in starts:
        r = minimize(fun, s, method="Nelder-Mead",
                     options={"xatol": 1e-9, "fatol": 1e-11, "maxiter": 6000, "maxfev": 6000})
        if best is None or r.fun < best.fun:
            best = r
    return best


def clip(u):
    return math.exp(min(max(u, -12.0), 12.0))


def prof_kappa_free(y, kappa):
    """sigma も未知: (log theta, log sigma, log omega) を最大化。"""
    def f(u):
        th, sg, om = clip(u[0]), clip(u[1]), clip(u[2])
        return -loglik(y, th, (kappa * sg) ** 2 / (2 * th), om**2)
    s0 = [0.0, math.log(2 / kappa), math.log(0.5)]
    return -_min(f, [s0]).fun


def prof_kappa_known(y, kappa):
    """sigma = 1 既知: (log theta, log omega) を最大化。"""
    def f(u):
        th, om = clip(u[0]), clip(u[1])
        return -loglik(y, th, kappa**2 / (2 * th), om**2)
    return -_min(f, [[0.0, math.log(0.5)], [-1.5, 0.0]]).fun


def prof_theta(y, theta):
    def f(u):
        return -loglik(y, theta, clip(u[0]), clip(u[1]))
    return -_min(f, [[0.0, 0.0], [1.0, -3.0], [-3.0, 1.0]]).fun


def one_rep(seed):
    """識別できる量 (theta, q = kappa*sigma, omega) の最尤推定。"""
    rng = np.random.default_rng(seed)
    y = simulate(rng, N, OMEGA)

    def f(u):
        th, q, om = clip(u[0]), clip(u[1]), clip(u[2])
        return -loglik(y, th, q**2 / (2 * th), om**2)
    r = _min(f, [[0.0, math.log(2), math.log(0.5)]])
    return [math.exp(v) for v in r.x]


def main():
    ss = np.random.SeedSequence(SEED)
    s_main, s_short, *s_reps = ss.spawn(2 + REPS)
    y = simulate(np.random.default_rng(s_main), N, OMEGA)
    ys = simulate(np.random.default_rng(s_short), 20, 1.5)
    kgrid = np.exp(np.linspace(math.log(0.5), math.log(8), 25))
    tgrid = np.exp(np.linspace(math.log(0.02), math.log(200), 45))
    with ProcessPoolExecutor() as ex:
        free = np.array(list(ex.map(prof_kappa_free, [y] * 25, kgrid)))
        known = np.array(list(ex.map(prof_kappa_known, [y] * 25, kgrid)))
        k2 = prof_kappa_known(y, 2.0)
        th = np.array(list(ex.map(prof_theta, [ys] * 45, tgrid)))
        reps = np.array(list(ex.map(one_rep, s_reps, chunksize=4)))

    d_free = 2 * (free.max() - free)
    hat = max(known.max(), k2)
    # 格子の最大を連続最適化で磨く
    r = minimize(lambda u: -prof_kappa_known(y, math.exp(u[0])),
                 [math.log(kgrid[known.argmax()])], method="Nelder-Mead",
                 options={"xatol": 1e-6, "fatol": 1e-9})
    hat = max(hat, -r.fun)
    d_known = 2 * (hat - known)
    d2 = 2 * (hat - k2)
    th_hat = th.max()
    d_th = 2 * (th_hat - th)
    s2_iid = np.mean(ys**2)
    ll_iid = -0.5 * len(ys) * (math.log(2 * math.pi * s2_iid) + 1)

    c1 = d_free.max() - d_free.min()
    c3 = abs(th[-1] - ll_iid)
    qq = reps[:, 1]
    results = {
        "C1": c1 < 1e-4,
        "C2": d2 < 10.83 and d_known[0] > 3.841 and d_known[-1] > 3.841,
        "C3": c3 < 1e-6,
        "C4": 1.6 <= np.median(qq) <= 2.4,
    }
    print(f"C1 spread={c1:.3e}")
    print(f"C2 d(2)={d2:.3f} d(0.5)={d_known[0]:.2f} d(8)={d_known[-1]:.2f} kappa_hat={math.exp(r.x[0]):.3f}")
    print(f"C3 diff={c3:.3e} d_theta(200)={d_th[-1]:.3f} argmax_theta={tgrid[th.argmax()]:.3f} d_theta(0.02)={d_th[0]:.3f}")
    print(f"C4 median q={np.median(qq):.3f}")
    for name, v in zip(("theta", "kappa*sigma", "omega"), reps.T):
        print(f"{name}: mean={v.mean():.3f} SE={v.std(ddof=1)/math.sqrt(len(v)):.3f} median={np.median(v):.3f}")
    print(results)

    plt.rcParams.update({"font.size": 9, "font.family": "Yu Gothic", "axes.unicode_minus": False,
                         "pdf.fonttype": 42})
    fig, ax = plt.subplots(1, 3, figsize=(8.4, 2.6))
    ax[0].plot(kgrid, d_free)
    ax[0].set_title(r"$\sigma$ 未知: $\kappa$")
    ax[1].plot(kgrid, d_known)
    ax[1].set_title(r"$\sigma=1$ 既知: $\kappa$")
    ax[2].plot(tgrid, d_th)
    ax[2].set_title(r"短い記録: $\theta$")
    for a, x in zip(ax, (r"$\kappa$", r"$\kappa$", r"$\theta$")):
        a.set_xscale("log")
        a.axhline(3.841, ls="--", color="gray")
        a.set_ylim(-0.3, 12)
        a.set_xlabel(x)
    for a in ax[:2]:
        a.set_xticks([0.5, 1, 2, 4, 8], ["0.5", "1", "2", "4", "8"])
        a.minorticks_off()
    ax[0].set_ylabel("尤離度 d")
    fig.tight_layout()
    out = pathlib.Path(__file__).resolve().parent.parent / "figs" / "ch08_profile.pdf"
    fig.savefig(out)
    if not all(results.values()):
        sys.exit(1)


if __name__ == "__main__":
    main()
