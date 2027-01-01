"""第0章の検算。不一致なら非0で終わる。`--fig` で図 figs/ch00_intro.pdf も作る。

乱数の検算は種を固定し、合否の幅を先に決めてある（平均の差は 5 標準誤差以内）。
"""
import pathlib
import sys

import numpy as np
from scipy import integrate

PI = np.pi
K = 2000
SEED = 20270102
x0 = lambda x: x * (PI - x)  # 定理(c)の確認に使う初期値


def e(k, x):
    return np.sqrt(2 / PI) * np.sin(k * x)


def v(k, t):
    return -np.expm1(-2.0 * k**2 * t) / (2.0 * k**2)


def variance_curve(t, x, K=K):
    k = np.arange(1, K + 1, dtype=float)[:, None]
    return (v(k, t) * e(k, x[None, :]) ** 2).sum(0)


def check_variance():
    x = np.array([0.3, PI / 2, 2.5])
    lim = x * (PI - x) / (2 * PI)  # 第4章の不変測度の分散 G(x,x)/2
    got = variance_curve(50.0, x, K=200000)
    assert np.max(np.abs(got - lim)) < 2e-6, got - lim
    assert abs(lim[1] - PI / 8) < 1e-12
    # t=1 の打ち切り誤差は 1/(pi K) 以下
    assert np.max(np.abs(variance_curve(1.0, x) - variance_curve(1.0, x, 20000))) <= 1 / (PI * K)
    # v_k は v' = 1 - 2k^2 v をみたす（ODE を数値積分して比べる）
    for j, kk in [(1, 1), (2, 2), (1, 3)]:
        d = float(j == kk)
        sol = integrate.solve_ivp(lambda s, c: -(j**2 + kk**2) * c + d, (0, 0.7), [0.0], rtol=1e-11, atol=1e-13)
        want = v(kk, 0.7) if d else 0.0
        assert abs(sol.y[0, -1] - want) < 1e-8


def check_fokker_planck():
    """定理(b)：正規密度が FP 方程式をみたすことを差分で確かめる。"""
    for k, c in [(1, 0.8), (3, -0.5)]:
        def p(t, y):
            m = c * np.exp(-k**2 * t)
            s = v(k, t)
            return np.exp(-(y - m) ** 2 / (2 * s)) / np.sqrt(2 * PI * s)

        t, h = 0.4, 1e-4
        y = np.linspace(-1, 1, 11)
        lhs = (p(t + h, y) - p(t - h, y)) / (2 * h)
        drift = (k**2 * (y + h) * p(t, y + h) - k**2 * (y - h) * p(t, y - h)) / (2 * h)
        diff = (p(t, y + h) - 2 * p(t, y) + p(t, y - h)) / h**2
        assert np.max(np.abs(lhs - drift - 0.5 * diff)) < 1e-4 * max(1, np.max(np.abs(lhs)))


def check_mean():
    """定理(c)：平均 S(t)x0 を、熱方程式の差分解（クランク・ニコルソン）と比べる。"""
    n = 400
    x = np.linspace(0, PI, n + 1)
    dx = x[1] - x[0]
    T, steps = 0.3, 600
    dt = T / steps
    A = (np.diag(-2 * np.ones(n - 1)) + np.diag(np.ones(n - 2), 1) + np.diag(np.ones(n - 2), -1)) / dx**2
    I = np.eye(n - 1)
    M = np.linalg.solve(I - dt / 2 * A, I + dt / 2 * A)
    u = x0(x[1:-1])
    for _ in range(steps):
        u = M @ u
    k = np.arange(1, 60)
    c = np.array([integrate.quad(lambda s: x0(s) * e(j, s), 0, PI, limit=200)[0] for j in k])
    series = (np.exp(-k**2 * T) * c) @ e(k[:, None], x[1:-1])
    assert np.max(np.abs(u - series)) < 1e-4


def check_particles():
    rng = np.random.default_rng(SEED)
    for t in (0.3, 1.5):
        # cos B_t の平均と分散を数値積分で
        pdf = lambda z: np.exp(-z**2 / (2 * t)) / np.sqrt(2 * PI * t)
        m = integrate.quad(lambda z: np.cos(z) * pdf(z), -40, 40, limit=400)[0]
        var = integrate.quad(lambda z: np.cos(z) ** 2 * pdf(z), -40, 40, limit=400)[0] - m**2
        assert abs(m - np.exp(-t / 2)) < 1e-9
        assert abs(var - (1 - np.exp(-t)) ** 2 / 2) < 1e-9
        # [M]_t の期待値と分散の整合：N Var<mu,cos> = int e^{-(t-s)} E sin^2 ds
        val = integrate.quad(lambda s: np.exp(-(t - s)) * (1 - np.exp(-2 * s)) / 2, 0, t)[0]
        assert abs(val - var) < 1e-9
        # 有限 N の実験（厳密な標本。差は 5 標準誤差以内）
        N, R = 20, 200000
        a = np.cos(np.sqrt(t) * rng.standard_normal((R, N))).mean(1)
        sq = (a - np.exp(-t / 2)) ** 2
        se = sq.std(ddof=1) / np.sqrt(R)
        assert abs(sq.mean() - var / N) < 5 * se


def check_conditional():
    """命題（共通ノイズ）の式を差分で確かめる：df = p_xx dt - p_x dB の係数。"""
    g = lambda t, z: np.exp(-z**2 / (2 * t)) / np.sqrt(2 * PI * t)
    t, h = 0.7, 1e-4
    z = np.linspace(-1.5, 1.5, 7)
    f_t = (g(t + h, z) - g(t - h, z)) / (2 * h)
    f_bb = (g(t, z + h) - 2 * g(t, z) + g(t, z - h)) / h**2
    assert np.max(np.abs(f_t + f_bb / 2 - f_bb)) < 1e-5
    # E g_t(x - B_t) = g_{2t}(x)
    for x in (0.0, 1.1):
        val = integrate.quad(lambda b: g(t, x - b) * g(t, b), -30, 30, limit=300)[0]
        assert abs(val - g(2 * t, x)) < 1e-10


def check_meanfield():
    g = lambda m, s, x: np.exp(-(x - m) ** 2 / (2 * s)) / np.sqrt(2 * PI * s)
    x = np.linspace(-6, 6, 6001)
    d = lambda f: np.gradient(f, x)
    mean = lambda p: np.trapz(x * p, x)
    F = lambda p: d((x - mean(p)) * p)
    p1, p2 = g(-1, 0.4, x), g(1.5, 0.7, x)
    lhs = F((p1 + p2) / 2) - (F(p1) + F(p2)) / 2
    rhs = (mean(p1) - mean(p2)) / 4 * d(p1 - p2)
    assert np.max(np.abs(lhs - rhs)) < 1e-10 and np.max(np.abs(rhs)) > 0.1
    # OU 密度が平均場の方程式をみたす
    a, t, h = 0.6, 0.5, 1e-5
    s = lambda t: (1 - np.exp(-2 * t)) / 2
    p = lambda t: g(a, s(t), x)
    res = (p(t + h) - p(t - h)) / (2 * h) - F(p(t)) - 0.5 * d(d(p(t)))
    assert np.max(np.abs(res)) < 2e-4


def gauss_expect(fun, mean, var):
    z, w = np.polynomial.hermite_e.hermegauss(60)
    return (w * fun(mean + np.sqrt(var) * z)).sum() / np.sqrt(2 * PI)


def check_nonlinear_mean():
    for h, a in [(0.1, 1.3), (0.5, -0.7)]:
        y1 = a - h * a**3
        y2 = y1 - h * y1**3
        EY2 = gauss_expect(lambda y: y - h * y**3, y1, h)
        assert abs(EY2 - y2 + 3 * h**2 * y1) < 1e-10 and abs(3 * h**2 * y1) > 1e-3
        y1 = a - h * a**2
        EY2 = gauss_expect(lambda y: y - h * y**2, y1, h)
        assert abs(EY2 - (y1 - h * y1**2) + h**2) < 1e-10


def check_path_example():
    for n in (10, 1000, 100000):
        i = np.arange(n)
        s = ((np.sqrt((i + 1) / n) - np.sqrt(i / n)) ** 2).sum()
        assert s <= (1 + np.log(n)) / n


def check_exercise_B1():
    """2モードの平均と分散を、行列指数とリアプノフの式で独立に確かめる。"""
    from scipy.linalg import expm
    A = np.diag([-1.0, -4.0])
    t = 0.6
    m = expm(A * t) @ np.array([1.0, -1.0])
    assert np.allclose(m, [np.exp(-t), -np.exp(-4 * t)])
    sol = integrate.solve_ivp(lambda s, c: (A @ c.reshape(2, 2) + c.reshape(2, 2) @ A.T + np.eye(2)).ravel(),
                              (0, t), np.zeros(4), rtol=1e-11, atol=1e-13)
    P = sol.y[:, -1].reshape(2, 2)
    assert np.allclose(P, np.diag([(1 - np.exp(-2 * t)) / 2, (1 - np.exp(-8 * t)) / 8]), atol=1e-8)
    x = 0.9
    V = e(1, x) ** 2 * P[0, 0] + e(2, x) ** 2 * P[1, 1]
    assert abs(V - 2 / PI * ((1 - np.exp(-2 * t)) / 2 * np.sin(x) ** 2 + (1 - np.exp(-8 * t)) / 8 * np.sin(2 * x) ** 2)) < 1e-8
    lim = (np.sin(x) ** 2 + np.sin(2 * x) ** 2 / 4) / PI
    assert abs(2 / PI * (np.sin(x) ** 2 / 2 + np.sin(2 * x) ** 2 / 8) - lim) < 1e-14


def make_figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    names = {f.name for f in font_manager.fontManager.ttflist}
    font = next(f for f in ("Yu Gothic", "Meiryo", "MS Gothic") if f in names)
    plt.rcParams.update({"font.family": font, "pdf.fonttype": 42, "font.size": 10,
                         "axes.unicode_minus": False})
    rng = np.random.default_rng(SEED)
    x = np.linspace(0, PI, 1501)
    k = np.arange(1, K + 1, dtype=float)
    S = e(k[:, None], x[None, :])
    fig, ax = plt.subplots(1, 2, figsize=(8.6, 2.9), constrained_layout=True)
    for i, col in enumerate(("#1F4E79", "#B35C00")):
        u = (np.sqrt(v(k, 1.0)) * rng.standard_normal(K)) @ S
        ax[0].plot(x, u, lw=0.6, color=col, label=f"標本 {i + 1}")
    ax[0].set_title("温度の道（時刻 1）")
    ax[0].set_xlabel("位置 x")
    ax[0].legend(loc="upper left", fontsize=8, frameon=False, ncol=2)
    lo, hi = ax[0].get_ylim()
    ax[0].set_ylim(lo, hi + 0.25 * (hi - lo))
    for t, ls, col in [(0.01, ":", "#555555"), (0.1, "-.", "#2E6B30"), (1.0, "-", "#1F4E79")]:
        ax[1].plot(x, variance_curve(t, x), ls=ls, color=col, lw=1.4, label=f"t = {t:g}")
    ax[1].plot(x, x * (PI - x) / (2 * PI), "--", color="#A12A2A", lw=1.4, label="極限")
    ax[1].set_title("各点の分散")
    ax[1].set_xlabel("位置 x")
    ax[1].set_ylim(0, 0.62)
    ax[1].legend(loc="upper center", fontsize=8, frameon=False, ncol=4)
    out = pathlib.Path(__file__).resolve().parents[1] / "figs" / "ch00_intro.pdf"
    fig.savefig(out)
    print("wrote", out.name)


if __name__ == "__main__":
    for fn in [check_variance, check_fokker_planck, check_mean, check_particles, check_conditional,
               check_meanfield, check_nonlinear_mean, check_path_example, check_exercise_B1]:
        fn()
        print("OK", fn.__name__)
    if "--fig" in sys.argv:
        make_figure()
    print("all checks passed")
