"""第5章「中心力とケプラー問題」の数値実験と図。

使い方: python verify/sim_ch05.py   （合否の基準を外れると非0で終了）

乱数は使わない（決定論的な計算なので、シード、反復数、標準誤差はない）。

実験E2（ケプラー軌道の数値積分）
  m = kappa = 1（F = -r/|r|^3）。初期値 r=(0.4,0), v=(0,2)（離心率0.6、周期2*pi）。
  刻み h = 2*pi/200 と h/2 で100周。解法はシンプレクティック・オイラー法(SE)、速度ベレ法(VV)、
  4次のルンゲ・クッタ法(RK4)。
  次の合否の基準は、計算を実行する前に決めて固定した。
   (1) SE と VV の角運動量の相対誤差の最大値は 1e-10 未満。
   (2) エネルギー誤差の最大値から推定した収束次数は、SE が 1±0.2、VV が 2±0.2。
   (3) VV の近点の向き（ラプラス・ルンゲ・レンツベクトルの角度）の100周後のずれから推定した
       収束次数は 2±0.2。
  SE の近点のずれは、値を記録するだけで基準を置かない。
  失敗条件の再現: 刻みを 2*pi/40 にしたときのエネルギー誤差と近点のずれを記録する。

図2（円軌道の安定性と軌道の閉じ方）
  F = -r^n, m = 1, 円軌道 r0 = 1, L = 1 から、動径方向の初速を加えて解く。
"""
import math
import pathlib
import platform
import sys

import numpy as np
import scipy
from scipy.integrate import solve_ivp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

FIGS = pathlib.Path(__file__).resolve().parent.parent / "figs"
plt.rcParams.update({"font.family": ["MS Gothic", "DejaVu Sans"],
                     "font.size": 9, "pdf.fonttype": 42, "axes.unicode_minus": False})

PI = math.pi


def acc(x, y):
    r3 = (x * x + y * y) ** 1.5
    return -x / r3, -y / r3


def step_se(s, h):
    x, y, u, v = s
    ax, ay = acc(x, y)
    u += h * ax
    v += h * ay
    return x + h * u, y + h * v, u, v


def step_vv(s, h):
    x, y, u, v = s
    ax, ay = acc(x, y)
    u += 0.5 * h * ax
    v += 0.5 * h * ay
    x += h * u
    y += h * v
    ax, ay = acc(x, y)
    return x, y, u + 0.5 * h * ax, v + 0.5 * h * ay


def step_rk4(s, h):
    def f(z):
        ax, ay = acc(z[0], z[1])
        return (z[2], z[3], ax, ay)

    k1 = f(s)
    k2 = f(tuple(a + 0.5 * h * b for a, b in zip(s, k1)))
    k3 = f(tuple(a + 0.5 * h * b for a, b in zip(s, k2)))
    k4 = f(tuple(a + h * b for a, b in zip(s, k3)))
    return tuple(a + h / 6 * (b + 2 * c + 2 * d + e) for a, b, c, d, e in zip(s, k1, k2, k3, k4))


def invariants(s):
    x, y, u, v = s
    r = math.hypot(x, y)
    L = x * v - y * u
    E = 0.5 * (u * u + v * v) - 1.0 / r
    Ax = v * L - x / r
    Ay = -u * L - y / r
    return L, E, math.atan2(Ay, Ax)


def run(step, n_per, periods=100):
    h = 2 * PI / n_per
    s = (0.4, 0.0, 0.0, 2.0)
    L0, E0, _ = invariants(s)
    N = n_per * periods
    t = np.empty(N // n_per + 1)
    dL = np.zeros_like(t)
    dE = np.zeros_like(t)
    ang = np.zeros_like(t)
    maxL = maxE = 0.0
    j = 0
    for i in range(1, N + 1):
        s = step(s, h)
        L, E, a = invariants(s)
        maxL = max(maxL, abs(L / L0 - 1))
        maxE = max(maxE, abs(E / E0 - 1))
        if i % n_per == 0:
            j += 1
            t[j] = i / n_per
            dL[j] = abs(L / L0 - 1)
            dE[j] = maxE
            ang[j] = a
    t[0] = 0
    return {"t": t, "dL": dL, "dE": dE, "ang": ang, "maxL": maxL, "maxE": maxE, "end": a}


def experiment():
    res = {}
    for name, step in (("SE", step_se), ("VV", step_vv), ("RK4", step_rk4)):
        for n in (200, 400):
            res[name, n] = run(step, n)
            r = res[name, n]
            print(f"{name} n={n}: maxL={r['maxL']:.3e} maxE={r['maxE']:.3e} "
                  f"angle100={math.degrees(r['end']):.4f} deg")
    fails = []
    for name in ("SE", "VV"):
        for n in (200, 400):
            if not res[name, n]["maxL"] < 1e-10:
                fails.append(f"L {name} {n}")
    for name, target in (("SE", 1.0), ("VV", 2.0)):
        order = math.log2(res[name, 200]["maxE"] / res[name, 400]["maxE"])
        print(f"energy order {name}: {order:.3f}")
        if abs(order - target) > 0.2:
            fails.append(f"energy order {name}")
    order = math.log2(abs(res["VV", 200]["end"] / res["VV", 400]["end"]))
    print(f"apsidal drift order VV: {order:.3f}")
    if abs(order - 2.0) > 0.2:
        fails.append("apsidal order VV")
    order_se = math.log2(abs(res["SE", 200]["end"] / res["SE", 400]["end"]))
    print(f"apsidal drift order SE (record only): {order_se:.3f}")
    for name, step in (("SE", step_se), ("VV", step_vv), ("RK4", step_rk4)):
        r = run(step, 40, periods=20)
        print(f"coarse {name} n=40, 20 periods: maxL={r['maxL']:.3e} maxE={r['maxE']:.3e} "
              f"angle={math.degrees(r['end']):.2f} deg")

    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.4))
    style = {"SE": ("C1", "シンプレクティック・オイラー"), "VV": ("C0", "速度ベレ"), "RK4": ("C3", "ルンゲ・クッタ4次")}
    for name, (c, lab) in style.items():
        r = res[name, 200]
        ax[0].semilogy(r["t"][1:], np.maximum(r["dL"][1:], 1e-17), color=c, label=lab, lw=1)
        ax[1].semilogy(r["t"][1:], r["dE"][1:], color=c, lw=1)
        ax[2].plot(r["t"], np.degrees(r["ang"]), color=c, lw=1)
    ax[0].set_title("角運動量の相対誤差", fontsize=9)
    ax[1].set_title("エネルギー誤差（それまでの最大）", fontsize=9)
    ax[2].set_title("近点の向き（度）", fontsize=9)
    for a in ax:
        a.set_xlabel("周回数")
    fig.legend(*ax[0].get_legend_handles_labels(), loc="upper center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(FIGS / "ch05_numerics.pdf", metadata={"CreationDate": None})
    plt.close(fig)
    # 後から加えた確認（合否の基準ではない）: エネルギー誤差の最大値は10周目以降ほとんど広がらない
    for name in ("SE", "VV"):
        g = res[name, 200]["dE"][100] / res[name, 200]["dE"][10]
        print(f"post-hoc {name}: maxE(100 periods)/maxE(10 periods) = {g:.4f}")
    return fails


def orbit(n, vr, t1, r_stop=(0.3, 3.0)):
    """F=-r^n, m=1, L=1。状態 (r, rdot, phi)。"""
    def f(t, z):
        r, w, _ = z
        return [w, -r ** n + 1 / r ** 3, 1 / r ** 2]

    def low(t, z):
        return z[0] - r_stop[0]

    def high(t, z):
        return z[0] - r_stop[1]

    low.terminal = high.terminal = True
    s = solve_ivp(f, (0, t1), [1.0, vr, 0.0], rtol=1e-11, atol=1e-13, events=(low, high), dense_output=True)
    t = np.linspace(0, s.t[-1], 3000)
    r, w, phi = s.sol(t)
    return t, r, phi


def figure_stability():
    fig, ax = plt.subplots(2, 3, figsize=(7.0, 4.6))
    for a, n in zip(ax[0], (-2.0, -3.0, -3.5)):
        for vr, c in ((0.02, "C0"), (-0.02, "C3")):
            t, r, _ = orbit(n, vr, 60)
            a.plot(t, r, color=c, lw=1)
        a.set_title(f"$n={n:g}$", fontsize=9)
        a.set_ylim(0.2, 2.2)
        a.set_xlabel("$t$")
    ax[0][0].set_ylabel("$r/r_0$")
    for a, (n, t1) in zip(ax[1], ((-2.0, 80), (-1.0, 80), (1.0, 40))):
        _, r, phi = orbit(n, 0.35, t1)
        a.plot(r * np.cos(phi), r * np.sin(phi), color="C0", lw=0.8)
        a.plot([0], [0], "ko", ms=3)
        a.set_aspect("equal")
        a.set_title(f"軌道 $n={n:g}$", fontsize=9)
        a.set_xlabel("$x/r_0$")
        a.set_ylabel("$y/r_0$")
    fig.tight_layout()
    fig.savefig(FIGS / "ch05_stability.pdf", metadata={"CreationDate": None})
    plt.close(fig)
    # 図の説明で使う事実の確認
    for n in (-3.0, -3.5):
        t, r, _ = orbit(n, 0.02, 200)
        assert r[-1] > 2.5, (n, r[-1])
        t, r, _ = orbit(n, -0.02, 200)
        assert r[-1] < 0.35, (n, r[-1])
    for vr in (0.02, -0.02):
        _, r, _ = orbit(-2.0, vr, 60)
        assert 0.97 < r.min() and r.max() < 1.03


if __name__ == "__main__":
    print("Python", platform.python_version(), "NumPy", np.__version__, "SciPy", scipy.__version__)
    figure_stability()
    fails = experiment()
    if fails:
        print("FAIL:", fails)
        sys.exit(1)
    print("OK")
