"""第5章の数値実験と図。

実行の前に決めた合否の基準（結果を見て変えない）
  対象: 例題の区分的決定論的マルコフ過程（F_g=g-y, c=1/2, s=4）。出発は (x_A, 状態0)、
        目標は Y>=x_B。kappa = 5, 10, 20。
  方法: 切り替え時刻を間引き法で作る厳密な模擬（状態の間の流れは解の式を使うので時間の刻みはない）。
  反復: シード 11, 22, 33 の独立な3本。1本あたりの道の数は kappa=5 で 4000, 10 で 2000, 20 で 1000。
  合格: すべての kappa で、3本をまとめた平均と定理の積分の値の差が、まとめた標準誤差の3倍以内で、
        かつ各シードの平均の差が、そのシードの標準誤差の4倍以内。
  失敗: 上のどれか1つでも破れたら失敗として非0で終わる。
  積分の格子は 20万点と40万点の2通りで比べ、相対差 1e-5 以内を求める。
  行きと帰りの道の図は、4次のルンゲ・クッタ法の刻み 0.01 と 0.005 を比べ、
  同じ時刻の点の差が 1e-6 以内で、終点が井戸の底から 0.02 以内であることを求める。
"""
import pathlib
from concurrent.futures import ProcessPoolExecutor

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.family"] = ["Yu Gothic", "MS Gothic", "DejaVu Sans"]
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["axes.unicode_minus"] = False

FIGS = pathlib.Path(__file__).resolve().parent.parent / "figs"
C, S = 0.5, 4.0
XA = (1 - np.sqrt(0.5)) / 2
XB = 1 - XA
SEEDS = (11, 22, 33)
NPATH = {5: 4000, 10: 2000, 20: 1000}


def V(y):
    return -C * np.log(y * (1 - y)) + S * y * (1 - y)


def l0(y):
    return C + S * y * y


def l1(y):
    return C + S * (1 - y) ** 2


def T_theory(k, n=400000):
    """定理の式 T_0(x_A)=T_1(x_A)+W(x_A)。W は対数で積算して桁あふれを避ける。"""
    y = np.linspace(0, XB, n + 1)[1:]
    logq = -np.log(y * (1 - y)) - k * (V(y) - V(XA))  # log{g0 e^{-kV}}
    inc = np.logaddexp(logq[1:], logq[:-1]) + np.log((y[1] - y[0]) / 2)
    # 最初の格子点より左は W -> 1/(k c) の漸近で始める
    first = -np.log(k * C) - k * (V(y[0]) - V(XA))
    logI = np.logaddexp.accumulate(np.concatenate([[first], inc]))
    W = np.exp(k * (V(y) - V(XA)) + logI)
    f = (1 + k * l1(y) * W) / (1 - y)
    ya = np.concatenate([[XA], y[y > XA]])
    fa = np.interp(ya, y, f)
    T1 = np.sum((fa[1:] + fa[:-1]) * np.diff(ya)) / 2
    return T1 + np.interp(XA, y, W), T1


def simulate(args):
    k, seed, n = args
    rng = np.random.default_rng([seed, k])
    lam_bar = k * (C + S)
    y = np.full(n, XA)
    g = np.zeros(n, dtype=bool)
    t = np.zeros(n)
    out = []
    while y.size:
        dt = rng.exponential(1 / lam_bar, y.size)
        target = g.astype(float)
        ynew = target + (y - target) * np.exp(-dt)
        hit = g & (ynew >= XB)
        if hit.any():
            out.append(t[hit] + np.log((1 - y[hit]) / (1 - XB)))
            keep = ~hit
            ynew, g, t, dt = ynew[keep], g[keep], t[keep], dt[keep]
        t = t + dt
        y = ynew
        rate = np.where(g, l1(y), l0(y)) * k
        g = g ^ (rng.random(y.size) * lam_bar < rate)
    tau = np.concatenate(out)
    return k, seed, tau.mean(), tau.std(ddof=1) / np.sqrt(n), tau.std(ddof=1) / tau.mean()


def rk4(f, z0, h, T):
    n = int(round(T / h))
    z = np.empty((n + 1, 2))
    z[0] = z0
    for i in range(n):
        a = f(z[i])
        b = f(z[i] + h / 2 * a)
        c = f(z[i] + h / 2 * b)
        d = f(z[i] + h * c)
        z[i + 1] = z[i] + h / 6 * (a + 2 * b + 2 * c + d)
    return z


def paths_figure():
    c = 0.5
    G = np.array([[0.0, -1], [1, 0]])
    grad = lambda z: np.array([2 * (z[0] ** 3 - z[0]), 2 * z[1]])
    b = lambda z: -0.5 * grad(z) + c * (G @ grad(z))
    up_back = lambda z: -(b(z) + grad(z))  # 最小の道を時間を逆にたどる
    d = 1e-4
    v_in = np.array([1.0, np.sqrt(2) - 1])
    v_in /= np.linalg.norm(v_in)
    v_out = np.array([1.0, 1 - np.sqrt(2)])
    v_out /= np.linalg.norm(v_out)
    res = {}
    for h in (0.01, 0.005):
        up = rk4(up_back, -d * v_in, h, 14.0)
        down = rk4(b, d * v_out, h, 14.0)
        res[h] = (up, down)
    diff = max(np.abs(res[0.01][i] - res[0.005][i][::2]).max() for i in (0, 1))
    up, down = res[0.005]
    end_a = np.linalg.norm(up[-1] - [-1, 0])
    end_b = np.linalg.norm(down[-1] - [1, 0])
    print(f"paths: step diff {diff:.2e}, end distance A {end_a:.2e}, B {end_b:.2e}")
    assert diff <= 1e-6 and end_a <= 0.02 and end_b <= 0.02
    AB = np.vstack([up[::-1], down])
    assert np.all(AB[1:-1, 1][np.abs(AB[1:-1, 0]) < 0.9] < 0), "A->B path should stay below the axis"

    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    X, Y = np.meshgrid(np.linspace(-1.6, 1.6, 301), np.linspace(-0.9, 0.9, 201))
    Phi = X ** 4 / 2 - X ** 2 + Y ** 2
    ax.contour(X, Y, Phi, levels=[-0.45, -0.3, -0.15, 0.0, 0.2, 0.45, 0.75], colors="0.7", linewidths=0.7)
    for P, color, ls, label in ((AB, "C3", "-", "AからB"), (-AB, "C0", "--", "BからA")):
        ax.plot(P[:, 0], P[:, 1], color=color, ls=ls, lw=1.8, label=label)
        for frac in (0.3, 0.7):
            s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
            i = np.searchsorted(s, frac * s[-1])
            ax.annotate("", xy=P[i + 5], xytext=P[i], arrowprops=dict(arrowstyle="->", color=color, lw=1.8))
    ax.plot([-1, 0, 1], [0, 0, 0], "ko", ms=4)
    for x, name in ((-1, "A"), (0, "S"), (1, "B")):
        ax.text(x, 0.07, name, ha="center")
    ax.set_xlabel("$x$")
    ax.set_ylabel("$y$")
    ax.set_aspect("equal")
    ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(FIGS / "ch05_paths.pdf")


def pdmp_figure(results):
    fig, ax = plt.subplots(1, 2, figsize=(9.0, 3.3))
    y = np.linspace(0.04, 0.9, 800)
    dvd = lambda z: -(l0(z) / (l0(z) + l1(z)) - z) * (l0(z) + l1(z)) ** 3 / (l0(z) * l1(z))
    z = np.concatenate([[XA], y])
    order = np.argsort(z)
    zs = z[order]
    cum = np.concatenate([[0], np.cumsum((dvd(zs[1:]) + dvd(zs[:-1])) / 2 * np.diff(zs))])
    VD = cum - np.interp(XA, zs, cum)
    ax[0].plot(y, V(y) - V(XA), "k", label="$V-V(x_A)$")
    ax[0].plot(zs, VD, "C3--", label="$V_D-V_D(x_A)$")
    ax[0].set_ylim(-0.03, 0.35)
    ax[0].set_xlabel("$y$")
    ax[0].legend(fontsize=8)
    dV = V(0.5) - V(XA)
    dVD = np.interp(0.5, zs, VD)
    ks = np.linspace(3, 40, 75)
    ax[1].semilogy(ks, [T_theory(k, 100000)[0] for k in ks], "k", label="積分の式")
    ax[1].semilogy(ks, 6 * np.pi * np.exp(ks * dV), "k:", label=r"$6\pi e^{\kappa\Delta V}$")
    ax[1].semilogy(ks, 6 * np.pi * np.exp(ks * dVD), "C3--", label=r"$6\pi e^{\kappa\Delta V_D}$")
    for k in NPATH:
        m, se = results[k]
        ax[1].errorbar(k, m, yerr=3 * se, fmt="o", color="C0", ms=4, label="模擬" if k == 5 else None)
    ax[1].set_xlabel(r"$\kappa$")
    ax[1].set_ylabel("平均時間")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGS / "ch05_pdmp.pdf")


def main():
    FIGS.mkdir(exist_ok=True)
    paths_figure()
    jobs = [(k, s, n) for k, n in NPATH.items() for s in SEEDS]
    with ProcessPoolExecutor(max_workers=6) as ex:
        out = list(ex.map(simulate, jobs))
    ok = True
    results = {}
    for k in NPATH:
        th, T1 = T_theory(k)
        th2 = T_theory(k, 200000)[0]
        assert abs(th2 / th - 1) <= 1e-5, ("grid", k, th, th2)
        rows = [r for r in out if r[0] == k]
        means = np.array([r[2] for r in rows])
        ses = np.array([r[3] for r in rows])
        m = means.mean()
        se = np.sqrt(np.sum(ses ** 2)) / len(rows)
        results[k] = (m, se)
        z_seed = (means - th) / ses
        passed = abs(m - th) <= 3 * se and np.all(np.abs(z_seed) <= 4)
        ok &= bool(passed)
        asym = 6 * np.pi * np.exp(k * (V(0.5) - V(XA)))
        print(f"kappa={k}: theory T0={th:.3f} (grid diff {abs(th2 / th - 1):.1e}), T1={T1:.3f}, "
              f"sim={m:.3f} SE={se:.3f} z={(m - th) / se:.2f} seeds={np.round(means, 2).tolist()} "
              f"seed z={np.round(z_seed, 2).tolist()} CV={np.mean([r[4] for r in rows]):.3f} "
              f"T0/asym={th / asym:.3f} {'PASS' if passed else 'FAIL'}")
    pdmp_figure(results)
    if not ok:
        raise SystemExit("sim_ch05: criterion failed")
    print("sim_ch05: passed")


if __name__ == "__main__":
    main()
