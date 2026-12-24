"""第1章の数値実験（図 figs/ch01_hessian.pdf）と、演習 D1 の解答の例。乱数は使わない。

使い方: python verify/sim_ch01.py   （合否の基準を外れたら AssertionError で非0終了）

目的: 離散化した作用のヘッセ行列の固有値を、命題「離散化した第二変分」と定理「調和振動子の第二変分」の値と比べる。
単位は m = omega = 1（時間は 1/omega、固有値は m omega^2 で測る）。

(I) 調和振動子。N = 4, 8, 16, 32, 64, 128
    理論: mu_k^(N) = (2N/T sin(k pi/2N))^2 - 1、境目 T_N = 2N sin(pi/2N)、連続では mu_k = (k pi/T)^2 - 1、境目 pi
    合否の基準（結果を見る前に決めた）:
      A1 固有値を数値で求めて二分法で探した境目と T_N の相対差が 1e-9 以下
      A2 pi からのずれの、N を2倍にしたときの次数と 2 の差が 0.05 以下
      A3 N = 128, T = 3.5 pi で、負の固有値がちょうど 3 個
      A4 T = 0.8 pi, N = 128 で、小さいほうから3個の固有値と mu_k の相対差が 1e-3 以下
    失敗条件: N が小さいと境目が pi より手前に出る。N = 2 で約 10%、N = 4 で約 2.6% ずれるはずである
      A5 N = 2 のずれが 5% 以上、N = 4 のずれが 1% 以上ある
(II) 演習 D1。x(0) = 0 から打ち出した、離散化した運動方程式の解の上でのヘッセ行列
    U = x^4/4（振れ幅 1）と、振り子 U = 1 - cos(theta)（振れ幅 30, 60, 90, 120 度）
    共役点の時刻 t_* は、連続の方程式 x''=-U'(x), eta''=-U''(x) eta, eta(0)=0, eta'(0)=1 を高精度で解いて求める
    合否の基準（結果を見る前に決めた。t_* の値は、式の見当をつけるために先に計算していた）:
      B1 刻み 0.01 で、T を 0.98 t_* と 1.02 t_* にすると、負の固有値の個数が、その T までの共役点の個数に等しい（最初の3つの共役点）
      B2 U = x^4/4 では t_* が半周期より早く、振り子ではどの振れ幅でも遅い
      B3 固有値の符号が変わる T と t_* の差は、刻みを半分にすると約 1/4 になる（次数と 2 の差が 0.1 以下）
    失敗条件: 刻みが粗いと、境目がずれる（B3 の表で見る）
"""
import pathlib
import platform

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy
from scipy.integrate import solve_ivp
from scipy.linalg import eigvalsh_tridiagonal
from scipy.optimize import brentq

FIGS = pathlib.Path(__file__).resolve().parent.parent / "figs"
BLUE, ORANGE, GREEN, RED, GRAY = "#1F4E79", "#B35C00", "#2E6B30", "#A12A2A", "#555555"


def hess_eigs(upp, dt):
    """内部の点での U'' の値 upp から、ヘッセ行列 / dt の固有値（小さい順、m = 1）"""
    d = 2 / dt**2 - np.asarray(upp)
    return eigvalsh_tridiagonal(d, np.full(len(d) - 1, -1 / dt**2))


def osc(N, T):
    return hess_eigs(np.ones(N - 1), T / N)


def part1():
    out = {}
    for N in (2, 4, 8, 16, 32, 64, 128):
        lo, hi = 2.0, 4.0
        assert osc(N, lo)[0] > 0 > osc(N, hi)[0]
        out[N] = brentq(lambda T: osc(N, T)[0], lo, hi, xtol=1e-13)
        th = 2 * N * np.sin(np.pi / (2 * N))
        assert abs(out[N] / th - 1) <= 1e-9, "A1"
        print(f"  N={N:4d}  境目 omega T/pi = {out[N]/np.pi:.6f}  理論 {th/np.pi:.6f}  ずれ {1-out[N]/np.pi:.2e}")
    Ns = [4, 8, 16, 32, 64, 128]
    err = np.array([1 - out[N] / np.pi for N in Ns])
    order = np.log2(err[:-1] / err[1:])
    print("  次数", np.round(order, 4))
    assert np.all(abs(order - 2) <= 0.05), "A2"
    neg = int((osc(128, 3.5 * np.pi) < 0).sum())
    print("  T=3.5 pi の負の固有値の個数", neg)
    assert neg == 3, "A3"
    T = 0.8 * np.pi
    mu = (np.arange(1, 4) * np.pi / T) ** 2 - 1
    e = osc(128, T)[:3]
    print("  T=0.8 pi の固有値", e, "連続", mu)
    assert np.all(abs(e / mu - 1) <= 1e-3), "A4"
    assert 1 - out[2] / np.pi >= 0.05 and 1 - out[4] / np.pi >= 0.01, "A5"
    return Ns, err


def figure(Ns, err):
    plt.rcParams.update({"font.family": "Yu Gothic", "mathtext.fontset": "cm", "font.size": 9})
    fig, ax = plt.subplots(1, 2, figsize=(7.6, 2.25))
    T = np.linspace(0.62, 2.0, 200) * np.pi
    ax[0].axhline(0, color=GRAY, lw=0.8)
    ax[0].plot(T / np.pi, (np.pi / T) ** 2 - 1, color=BLUE, lw=1.8, label="連続")
    for N, c, mk in ((3, RED, "s"), (6, ORANGE, "o")):
        ax[0].plot(T / np.pi, (2 * N / T * np.sin(np.pi / (2 * N))) ** 2 - 1, color=c, ls="--", lw=1)
        Td = np.linspace(0.65, 1.95, 14) * np.pi
        ax[0].plot(Td / np.pi, [osc(N, t)[0] for t in Td], mk, color=c, ms=3.6, label=f"$N={N}$")
    ax[0].set_xlabel(r"$\omega T/\pi$")
    ax[0].set_ylabel(r"最小の固有値 $/(m\omega^2)$")
    ax[0].legend(frameon=False)
    ax[0].text(1.12, 0.18, "正：最小", color=GRAY)
    ax[0].text(0.66, -0.6, "負：鞍点", color=GRAY)
    ax[1].loglog(Ns, err, "o", color=BLUE, ms=4.5, label="計算")
    n = np.array([3.4, 150])
    ax[1].loglog(n, np.pi**2 / (24 * n**2), color=GRAY, lw=1, label=r"$\pi^2/(24N^2)$")
    ax[1].set_xlabel("$N$")
    ax[1].set_ylabel(r"$1-\omega T_N/\pi$")
    ax[1].legend(frameon=False)
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(w_pad=2.5)
    FIGS.mkdir(exist_ok=True)
    fig.savefig(FIGS / "ch01_hessian.pdf")
    plt.close(fig)


def continuous(dU, ddU, v0, tmax):
    """最初の半周期と、共役点の時刻"""
    f = lambda t, y: [y[1], -dU(y[0]), y[3], -ddU(y[0]) * y[2]]
    e1 = lambda t, y: y[2] if t > 1e-6 else 1.0
    e2 = lambda t, y: y[0] if t > 1e-6 else 1.0
    s = solve_ivp(f, (0, tmax), [0, v0, 0, 1], rtol=1e-11, atol=1e-13, events=[e1, e2], max_step=0.05)
    return s.t_events[1][0], s.t_events[0]


def path(dU, v0, dt, n):
    """離散化した運動方程式の解。x_1 は速度ベレ法の1歩（x_0 = 0 での力は 0）"""
    x = np.empty(n + 1)
    x[0], x[1] = 0.0, v0 * dt - 0.5 * dt**2 * dU(0.0)
    for j in range(1, n):
        x[j + 1] = 2 * x[j] - x[j - 1] - dt**2 * dU(x[j])
    return x


def first_sign_change(dU, ddU, v0, tstar, n):
    """点の数 n を固定し、刻み T/n を動かして、最小の固有値が 0 になる T を探す"""
    def g(T):
        dt = T / n
        return hess_eigs(ddU(path(dU, v0, dt, n)[1:-1]), dt)[0]
    return brentq(g, 0.85 * tstar, 1.15 * tstar, xtol=1e-11)


def part2():
    cases = [("x^4/4", lambda x: x**3, lambda x: 3 * x**2, 1 / np.sqrt(2))]
    for deg in (30, 60, 90, 120):
        cases.append((f"振り子 {deg} 度", np.sin, np.cos, 2 * np.sin(np.radians(deg) / 2)))
    for name, dU, ddU, v0 in cases:
        half, conj = continuous(dU, ddU, v0, 26.0)
        print(f"  {name}: 半周期 {half:.4f}  共役点 {np.round(conj[:3], 4)}  半周期との比 {np.round(conj[:3]/half, 4)}")
        dt = 0.01
        for i, t in enumerate(conj[:3]):
            for fac, want in ((0.98, i), (1.02, i + 1)):
                n = int(round(fac * t / dt))
                neg = int((hess_eigs(ddU(path(dU, v0, dt, n)[1:-1]), dt) < 0).sum())
                assert neg == want, ("B1", name, i, fac, neg)
        assert (conj[0] < half) if name == "x^4/4" else (conj[0] > half), "B2"
        e = np.array([first_sign_change(dU, ddU, v0, conj[0], n) - conj[0] for n in (50, 100, 200)])
        order = np.log2(e[:-1] / e[1:])
        print("    点の数 50, 100, 200 での境目のずれ", e, "次数", np.round(order, 3))
        assert np.all(abs(order - 2) <= 0.1), "B3"


if __name__ == "__main__":
    print("Python", platform.python_version(), "NumPy", np.__version__, "SciPy", scipy.__version__)
    print("(I) 調和振動子")
    Ns, err = part1()
    figure(Ns, err)
    print("(II) 演習 D1")
    part2()
    print("すべての基準をみたした")
