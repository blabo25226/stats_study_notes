"""第8章の数値実験。
(I) E7（乱数は使わない）：慣性のある方程式と、慣性を落とした1階の方程式の差。本文の図 figs/ch08_layer.pdf を作る。
(II) 演習 D1 の解答の例（乱数を使う）：独立な打撃の列を受ける振動子の分散。

使い方: python verify/sim_ch08.py   （合否の基準を外れたら AssertionError で非0終了）

(I) の方程式（時間は gamma/k、位置は x0、力は k*x0 で割って無次元にした。eps = m k / gamma^2）:
  2階  eps y'' + y' + y = sin(2 tau),  y(0)=1, y'(0)=beta=1
  1階  Y' + Y = sin(2 tau),            Y(0)=1        （Y'(0) = -1 なので、速度は初めに 2 だけ食い違う）
区間 0 <= tau <= 6、eps = 0.1, 0.05, 0.025, 0.0125, 0.00625（gamma、k、f を固定して m を小さくすることにあたる）

(I) の方法: 4次ルンゲ・クッタ法、刻み幅 eps/20。1階の方程式と、比較のための2階の方程式の厳密解は、閉じた式を使う。

(I) の合否の基準（結果を見る前に決めた）:
  K1 eps=0.05、刻み幅 0.01、0.005、0.0025 の y(6) の誤差（厳密解との差）から求めた次数と 4 の差が 0.2 以内
  K2 0<=tau<=6 での |y-Y| の最大値が、本文の定理の上界 eps*(4+10)+2*eps*beta = 16 eps 以下（すべての eps）
  K3 0<=tau<=6 と、初期層の外 1<=tau<=6 での |y-Y| の最大値の次数が、最後の2点（eps=0.0125 と 0.00625）で 1 と 0.2 以内
  K4 1<=tau<=6 での |y'-Y'| の最大値の次数が、最後の2点で 1 と 0.2 以内
  K5 0<=tau<=6 での |y'-Y'| の最大値は、どの eps でも 1.9 以上 2.1 以下（小さくならない）

(II) の設定（結果を見る前に決めた）: m=1、sigma=1、打撃の間隔 dt=0.02、4000本、シード 20261224、時刻 t=20 と 40
  (gamma,k) = (0.5,1)、(0,1)、(0.5,0)。打撃の間は厳密解で進めるので、時間の刻みによる誤差はない
(II) の合否の基準（結果を見る前に決めた）:
  S1 x と v の標本分散と、有限の dt での理論値（G の2乗の和）の差が、どれも標準誤差の4倍以内
     （正規分布に従うので、標本分散の標準誤差は 理論値*sqrt(2/(本数-1))）
  S2 有限の dt での理論値と、dt→0 の積分の式の差が、どれも 2% 以内
"""
import math
import pathlib
import platform

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

FIGS = pathlib.Path(__file__).resolve().parent.parent / "figs"
BLUE, ORANGE, GREEN, RED, GRAY, PURPLE = "#1F4E79", "#B35C00", "#2E6B30", "#A12A2A", "#555555", "#5B3A8C"
EPS = (0.1, 0.05, 0.025, 0.0125, 0.00625)
OM, BETA, T1 = 2.0, 1.0, 6.0


def exact2(eps, t):
    """2階の方程式の厳密解 (y, y')。"""
    c = 1 / (1 - eps * OM**2 - 1j * OM)                # 感受率。sin(OM t) = Re(i e^{-i OM t})
    R = math.sqrt(1 - 4 * eps)
    ls, lf = -2 / (1 + R), -(1 + R) / (2 * eps)
    p0, q0 = (1j * c).real, (1j * c * (-1j * OM)).real
    a, b = 1 - p0, BETA - q0                            # a = A+B, b = ls A + lf B
    B = (b - ls * a) / (lf - ls)
    A = a - B
    w = 1j * c * np.exp(-1j * OM * t)
    return A * np.exp(ls * t) + B * np.exp(lf * t) + w.real, A * ls * np.exp(ls * t) + B * lf * np.exp(lf * t) + (-1j * OM * w).real


def exact1(t):
    """1階の方程式の厳密解 (Y, Y')。"""
    c = 1 / (1 - 1j * OM)
    w = 1j * c * np.exp(-1j * OM * t)
    A = 1 - (1j * c).real
    Y = A * np.exp(-t) + w.real
    return Y, np.sin(OM * t) - Y


def rk4(eps, h):
    n = round(T1 / h)
    out = np.empty((n + 1, 2))
    y, v = 1.0, BETA
    out[0] = y, v
    f = lambda t, y, v: (math.sin(OM * t) - v - y) / eps
    for i in range(n):
        t = i * h
        k1, l1 = v, f(t, y, v)
        k2, l2 = v + h / 2 * l1, f(t + h / 2, y + h / 2 * k1, v + h / 2 * l1)
        k3, l3 = v + h / 2 * l2, f(t + h / 2, y + h / 2 * k2, v + h / 2 * l2)
        k4, l4 = v + h * l3, f(t + h, y + h * k3, v + h * l3)
        y += h * (k1 + 2 * k2 + 2 * k3 + k4) / 6
        v += h * (l1 + 2 * l2 + 2 * l3 + l4) / 6
        out[i + 1] = y, v
    return np.arange(n + 1) * h, out[:, 0], out[:, 1]


def kicks():
    """(II) 打撃の列を受ける振動子の分散。"""
    dt, paths, rng = 0.02, 4000, np.random.default_rng(20261224)
    for g, k in ((0.5, 1.0), (0.0, 1.0), (0.5, 0.0)):
        w = np.sqrt(complex(k - g * g / 4))                      # G = e^{-gt/2} sin(wt)/w（k=0 では w は純虚数）
        G = lambda t: (np.exp(-g * t / 2) * np.sin(w * t) / w).real
        dG = lambda t: (np.exp(-g * t / 2) * (np.cos(w * t) - g / 2 * np.sin(w * t) / w)).real
        ddG0 = lambda t: -g * dG(t) - k * G(t)
        a, b, c, d = dG(dt) + g * G(dt), G(dt), ddG0(dt) + g * dG(dt), dG(dt)
        x, v = np.zeros(paths), np.zeros(paths)
        for n in range(1, 2001):
            v = v + math.sqrt(dt) * rng.standard_normal(paths)
            x, v = a * x + b * v, c * x + d * v
            if n in (1000, 2000):
                u = dt * np.arange(1, n + 1)
                fine = np.linspace(0, n * dt, 400001)
                for name, z, K in (("x", x, G), ("v", v, dG)):
                    th = float(np.sum(K(u) ** 2) * dt)
                    y = K(fine) ** 2
                    lim = float((y.sum() - (y[0] + y[-1]) / 2) * (fine[1] - fine[0]))
                    est, se = float(np.var(z, ddof=1)), th * math.sqrt(2 / (paths - 1))
                    print(f"g={g} k={k} t={n*dt:.0f} Var {name}: est {est:.4f}  theory(dt) {th:.4f}  se {se:.4f}  limit {lim:.4f}  z {(est-th)/se:+.2f}")
                    assert abs(est - th) <= 4 * se                              # S1
                    assert abs(th / lim - 1) <= 0.02                            # S2


def main():
    print(f"Python {platform.python_version()}, NumPy {np.__version__}, Matplotlib {matplotlib.__version__}")
    er = []
    for h in (0.01, 0.005, 0.0025):
        t, y, v = rk4(0.05, h)
        er.append(abs(y[-1] - exact2(0.05, t[-1])[0]))
    o = [math.log2(er[i] / er[i + 1]) for i in range(2)]
    print("K1 err", ["%.2e" % e for e in er], "order", ["%.3f" % x for x in o])
    assert all(abs(x - 4) <= 0.2 for x in o)

    rows, sols = [], {}
    for eps in EPS:
        t, y, v = rk4(eps, eps / 20)
        ye, ve = exact2(eps, t)
        assert np.max(np.abs(y - ye)) < 1e-5 and np.max(np.abs(v - ve)) < 1e-4
        Y, V = exact1(t)
        out = t >= 1 - 1e-12
        dx, dv = np.abs(y - Y), np.abs(v - V)
        rows.append((eps, dx.max(), dx[out].max(), dv.max(), dv[out].max()))
        sols[eps] = (t, y, v)
        assert dx.max() <= 16 * eps                                             # K2
        assert 1.9 <= dv.max() <= 2.1                                           # K5
    order = lambda j: [math.log2(rows[i][j] / rows[i + 1][j]) for i in range(len(rows) - 1)]
    names = ("|x| all", "|x| tau>=1", "|v| all", "|v| tau>=1")
    print("eps      " + "  ".join(f"{n:>11}" for n in names))
    for r in rows:
        print(f"{r[0]:<8} " + "  ".join(f"{x:11.5f}" for x in r[1:]))
    for j, n in enumerate(names, 1):
        print("order", n, ["%.2f" % x for x in order(j)])
    assert abs(order(1)[-1] - 1) <= 0.2 and abs(order(2)[-1] - 1) <= 0.2        # K3
    assert abs(order(4)[-1] - 1) <= 0.2                                         # K4

    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "mathtext.fontset": "cm", "pdf.fonttype": 42})
    fig, ax = plt.subplots(1, 3, figsize=(6.8, 2.55), gridspec_kw={"width_ratios": [1.05, 1.05, 1]})
    ts = np.linspace(0, T1, 2000)
    for a, j in ((ax[0], 0), (ax[1], 1)):
        a.plot(ts, exact1(ts)[j], color="black", lw=1.6, ls=(0, (4, 2)))
        for eps, c in ((0.1, ORANGE), (0.025, BLUE)):
            t = sols[eps][0]
            a.plot(t, sols[eps][1 + j], color=c, lw=1.3)
        a.set_xlabel(r"$\tau=kt/\gamma$")
    ax[0].set_xlim(0, 6); ax[0].set_ylabel(r"$x/x_0$")
    ax[1].set_xlim(0, 1.5); ax[1].set_ylabel(r"$(\gamma/kx_0)\,\dot{x}$")
    ax[1].text(0.20, 0.72, r"$\varepsilon=0.1$", color=ORANGE); ax[1].text(0.09, 0.18, r"$0.025$", color=BLUE)
    ax[1].text(0.10, -1.06, r"$\varepsilon=0$", color="black")
    e = np.array([r[0] for r in rows])
    ax[2].loglog(e, [r[1] for r in rows], "o-", color=BLUE, ms=4, lw=1.2)
    ax[2].loglog(e, [r[4] for r in rows], "s-", color=GREEN, ms=4, lw=1.2)
    ax[2].loglog(e, [r[3] for r in rows], "^-", color=RED, ms=4, lw=1.2)
    ax[2].loglog(e, 5.2 * e, color=GRAY, lw=0.8, ls=":")
    ax[2].text(0.0068, 2.35, "velocity, all", color=RED, fontsize=8)
    ax[2].text(0.0062, 0.0062, r"velocity, $\tau\geq1$", color=GREEN, fontsize=8)
    ax[2].text(0.0066, 0.10, "position", color=BLUE, fontsize=8)
    ax[2].set_xlabel(r"$\varepsilon$"); ax[2].set_ylabel("max difference"); ax[2].set_ylim(4e-3, 5)
    ax[2].set_xticks([0.01, 0.1]); ax[2].set_xticklabels(["0.01", "0.1"]); ax[2].minorticks_off()
    fig.tight_layout(w_pad=0.8)
    fig.savefig(FIGS / "ch08_layer.pdf", metadata={"CreationDate": None})
    plt.close(fig)
    kicks()
    print("sim_ch08: OK")


if __name__ == "__main__":
    main()
