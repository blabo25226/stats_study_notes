"""第3章の数値実験（乱数は使わない）：ビリアル定理の時間平均の収束。本文の図 figs/ch03_virial.pdf を作る。

使い方: python verify/sim_ch03.py   （合否の基準を外れたら AssertionError で非0終了）

方程式: r'' = -r/|r|^3（平面、GM=m=1）。速度ベレ法、刻み幅 h=2*pi/20000、t=100 まで。
  軌道A（有界）: 長半径1、離心率0.6。近点 r=(0.4,0)、v=(0,2) から出発。E=-0.5
  軌道B（飛び去る）: r=(1,0)、v=(0,1.6)。E=0.28
量: A(t) = (1/t) int_0^t (2K+U) dt'（台形則）

合否の基準（結果を見る前に固定）:
  C1 軌道A: すべての t>=1 で |A(t)| <= 0.6/t + 1e-5（|r.v| の最大値は離心率 0.6）
  C2 軌道A: A(100) と (Q(100)-Q(0))/100 の差が 1e-5 以下（Q=r.v）
  C3 軌道B: t=100 の A が、運動方程式の別の解法（scipy の DOP853、許容誤差 1e-12）で求めた Q(100)/100 と 1e-5 以内で一致し、
     E=0.28 から決まる極限 0.56 との差が 0.1 以下で、差が t とともに減っている。有効数字2桁で 0.61（本文の値）
  C4 刻みを半分にしたとき、軌道A の max|E(t)-E(0)| の比から求めた次数と 2 との差が 0.2 以内
失敗条件: 有界でない軌道Bでは A(t) は 0 に近づかない（C3 で確かめる）。
"""
import math
import pathlib
import platform

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy
from scipy.integrate import solve_ivp

FIGS = pathlib.Path(__file__).resolve().parent.parent / "figs"
H = 2 * math.pi / 20000
T_END = 100.0


def verlet(x, y, u, v, h):
    n = round(T_END / h)
    out = np.empty((n + 1, 4))
    out[0] = x, y, u, v
    c = -1.0 / (x * x + y * y) ** 1.5
    ax, ay = c * x, c * y
    for i in range(1, n + 1):
        u += 0.5 * h * ax
        v += 0.5 * h * ay
        x += h * u
        y += h * v
        c = -1.0 / (x * x + y * y) ** 1.5
        ax, ay = c * x, c * y
        u += 0.5 * h * ax
        v += 0.5 * h * ay
        out[i] = x, y, u, v
    x, y, u, v = out.T
    t = np.arange(n + 1) * h
    K, U, Q = 0.5 * (u * u + v * v), -1 / np.hypot(x, y), x * u + y * v
    g = 2 * K + U
    A = np.empty(n + 1)
    A[0] = g[0]
    A[1:] = np.cumsum(0.5 * (g[1:] + g[:-1])) * h / t[1:]
    return t, K + U, Q, A


def main():
    print(f"Python {platform.python_version()}, NumPy {np.__version__}, SciPy {scipy.__version__}, "
          f"Matplotlib {matplotlib.__version__}")
    start_a, start_b = (0.4, 0.0, 0.0, 2.0), (1.0, 0.0, 0.0, 1.6)
    t, Ea, Qa, Aa = verlet(*start_a, H)
    _, Ea2, _, _ = verlet(*start_a, H / 2)
    tb, Eb, Qb, Ab = verlet(*start_b, H)
    assert abs(Ea[0] + 0.5) < 1e-12 and abs(Eb[0] - 0.28) < 1e-12

    m = t >= 1
    c1 = np.max(np.abs(Aa[m]) - 0.6 / t[m])
    c2 = abs(Aa[-1] - (Qa[-1] - Qa[0]) / t[-1])
    d1, d2 = np.max(np.abs(Ea - Ea[0])), np.max(np.abs(Ea2 - Ea2[0]))
    order = math.log2(d1 / d2)
    ref = solve_ivp(lambda s, z: [z[2], z[3], -z[0] / math.hypot(z[0], z[1]) ** 3, -z[1] / math.hypot(z[0], z[1]) ** 3],
                    (0, tb[-1]), start_b, method="DOP853", rtol=1e-12, atol=1e-12).y[:, -1]
    qref = ref[0] * ref[2] + ref[1] * ref[3]
    c3 = abs(Ab[-1] - qref / tb[-1])
    k25, k50 = np.searchsorted(tb, 25), np.searchsorted(tb, 50)
    gaps = [abs(Ab[k] - 0.56) for k in (k25, k50, -1)]
    print(f"C1 max(|A|-0.6/t)={c1:.2e}  max|Q|={np.max(np.abs(Qa)):.6f}")
    print(f"C2 A(100)={Aa[-1]:.6f}  diff={c2:.2e}")
    print(f"C3 A_B(100)={Ab[-1]:.5f}  diff={c3:.2e}  |A-0.56| at 25,50,100: {[round(float(x), 4) for x in gaps]}")
    print(f"C4 max|dE|: {d1:.3e}, {d2:.3e}  order={order:.4f}")
    assert c1 <= 1e-5 and c2 <= 1e-5
    assert c3 <= 1e-5 and gaps[0] > gaps[1] > gaps[2] and gaps[2] <= 0.1
    assert f"{Ab[-1]:.2f}" == "0.61"                  # 本文の値
    assert abs(order - 2) <= 0.2
    assert 3.4 < d1 / d2 < 4.6                       # 本文「約4分の1」
    assert abs(np.max(np.abs(Qa)) - 0.6) < 1e-4

    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "mathtext.fontset": "cm", "pdf.fonttype": 42})
    fig, ax = plt.subplots(1, 2, figsize=(6.3, 2.4), sharey=False)
    s = slice(1, None, 40)
    ts = t[s]
    ax[0].fill_between(ts, -0.6 / ts, 0.6 / ts, color="#555555", alpha=0.22, lw=0)
    ax[0].plot(ts, Aa[s], color="#1F4E79", lw=1.2)
    ax[0].axhline(0, color="black", lw=0.6)
    ax[0].set_ylim(-0.35, 0.35)
    ax[1].plot(tb[s], Ab[s], color="#B35C00", lw=1.4)
    ax[1].axhline(0.56, color="black", lw=0.9, ls=":")
    ax[1].axhline(0, color="black", lw=0.6)
    ax[1].text(98, 0.50, r"$2E=0.56$", ha="right", va="top")
    ax[1].set_ylim(-0.08, 1.0)
    for a in ax:
        a.set_xlabel(r"$t$")
        a.set_xlim(0, 100)
        a.set_ylabel(r"$\overline{2K+U}^{\,t}$", fontsize=12)
    fig.tight_layout()
    fig.savefig(FIGS / "ch03_virial.pdf", metadata={"CreationDate": None})
    plt.close(fig)
    print("sim_ch03: OK")


if __name__ == "__main__":
    main()
