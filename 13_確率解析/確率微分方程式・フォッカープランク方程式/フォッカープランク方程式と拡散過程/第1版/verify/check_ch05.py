"""第5章の本文・解答の数値と恒等式を assert で確かめる。図 figs/ch05_wash.pdf も作る。"""
import pathlib

import numpy as np
import sympy as sp
from scipy import integrate, linalg, stats

HERE = pathlib.Path(__file__).resolve().parent
x = sp.symbols("x", real=True)
INF = np.inf


def quad(f, a, b):
    return integrate.quad(f, a, b, epsabs=1e-13, epsrel=1e-13, limit=300)[0]


def flux(b, a, p):
    return sp.simplify(b * p - sp.diff(a * p, x) / 2)


def check_general():
    C, J = sp.symbols("C J", real=True)
    p = (C - 2 * J * sp.atan(x)) / (1 + x**2)
    assert sp.simplify(flux(x * (1 + x**2), (1 + x**2) ** 2, p) - J) == 0
    assert abs(quad(lambda t: (1 / np.pi - 2 * np.arctan(t) / np.pi**2) / (1 + t * t), -INF, INF) - 1) < 1e-9
    # arctan X はブラウン運動
    f = sp.atan(x)
    assert sp.simplify(sp.diff(f, x) * x * (1 + x**2) + sp.diff(f, x, 2) * (1 + x**2) ** 2 / 2) == 0
    assert sp.simplify(sp.diff(f, x) * (1 + x**2) - 1) == 0
    # ドリフトのあるブラウン運動
    mu = sp.symbols("mu", positive=True)
    s = (1 - sp.exp(-2 * mu * x)) / (2 * mu)
    assert sp.simplify((1 - 2 * mu * s) * sp.exp(2 * mu * x) - 1) == 0


def circle(b, a, ell, n=4000):
    """周期境界の公式 (p, J) を格子で計算する。"""
    g = np.linspace(0, 2 * ell, 2 * n + 1)
    I = integrate.cumulative_simpson(2 * b(g) / a(g), x=g, initial=0)
    spr = np.exp(-I)
    S = integrate.cumulative_simpson(spr, x=g, initial=0)
    q = (S[n:] - S[:n + 1]) / (a(g[:n + 1]) * spr[:n + 1])
    Z = integrate.simpson(q, x=g[:n + 1])
    return g[: n + 1], q / Z, (1 - np.exp(-I[n])) / (2 * Z), I[n]


def check_circle():
    ell = 2 * np.pi
    for F in (-0.7, 0.0, 0.5, 1.5):
        g, p, J, Lam = circle(lambda t: F + np.sin(t), lambda t: np.ones_like(t), ell)
        assert abs(Lam - 2 * F * ell) < 1e-9 and np.all(p > 0)
        assert abs(integrate.simpson(p, x=g) - 1) < 1e-10
        assert abs(p[0] - p[-1]) < 2e-6
        flux_num = (F + np.sin(g)) * p - 0.5 * np.gradient(p, g, edge_order=2)
        assert np.max(np.abs(flux_num - J)) < 1e-5
        assert abs(J) < 1e-12 if F == 0 else np.sign(J) == np.sign(F)
        assert abs(integrate.simpson((F + np.sin(g)) * p, x=g) - ell * J) < 1e-6
    # 定数のドリフト
    g, p, J, _ = circle(lambda t: 0.8 + 0 * t, lambda t: 0.6 + 0 * t, 3.0)
    assert np.allclose(p, 1 / 3) and abs(J - 0.8 / 3) < 1e-10
    # 演習 B3
    a = lambda t: 2 + np.cos(t)
    da = lambda t: -np.sin(t)
    g, p, J, _ = circle(lambda t: da(t) / 4, a, ell)
    w = a(g) ** -0.5
    assert np.allclose(p, w / integrate.simpson(w, x=g)) and abs(J) < 1e-10
    F = 0.4
    g, p, J, _ = circle(lambda t: F * a(t), a, ell)
    Mm = integrate.simpson(1 / a(g), x=g)
    assert np.allclose(p, 1 / (Mm * a(g))) and abs(J - F / Mm) < 1e-9
    # 演習 C1: ∫gp = 0 のとき周期解がある（差分で解く）
    n = 800
    h = ell / n
    t = h * np.arange(n)
    b, av = 0.3 + np.sin(t), 2 + np.cos(t)
    Lm = np.zeros((n, n))
    for i in range(n):
        Lm[i, i] = -av[i] / h**2
        Lm[i, (i + 1) % n] = av[i] / (2 * h**2) + b[i] / (2 * h)
        Lm[i, (i - 1) % n] = av[i] / (2 * h**2) - b[i] / (2 * h)
    g, p, _, _ = circle(lambda s: 0.3 + np.sin(s), lambda s: 2 + np.cos(s), ell, n=n)
    left = linalg.null_space(Lm.T)
    assert left.shape[1] == 1
    w = left[:, 0] / left[:, 0].sum() / h
    assert np.max(np.abs(w - p[:-1])) < 1e-3


def check_multi():
    x1, x2, k = sp.symbols("x1 x2 k", real=True)
    r2 = x1**2 + x2**2
    h = sp.Matrix([-k * x2 / r2, k * x1 / r2])
    assert sp.simplify(sp.diff(h[1], x1) - sp.diff(h[0], x2)) == 0
    assert sp.simplify(sp.diff(h[1], x1) - k * (x2**2 - x1**2) / r2**2) == 0
    b = h / 2
    assert sp.simplify(sp.diff(b[0], x1) + sp.diff(b[1], x2)) == 0
    assert abs(1 / (np.pi * (4 - 1)) - 1 / (3 * np.pi)) < 1e-15
    A = np.array([[-1.0, -1.0], [1.0, -3.0]])
    S = np.array([[7.0, 1.0], [1.0, 3.0]]) / 16
    assert np.allclose(A @ S + S @ A.T + np.eye(2), 0)
    assert np.allclose(linalg.solve_continuous_lyapunov(A, -np.eye(2)), S)
    assert abs(np.linalg.det(S) - 5 / 64) < 1e-15
    assert np.allclose(np.linalg.inv(S), 0.8 * np.array([[3, -1], [-1, 7]]))
    assert np.allclose(np.linalg.eigvals(A), -2, atol=1e-6)
    # 演習 A3
    al = 0.6
    M = np.array([[1, -al], [-al, 1]])
    A = np.array([[-1, al], [al, -1]])
    Sg = np.linalg.inv(M) / 2
    assert np.allclose(A @ Sg + Sg @ A.T + np.eye(2), 0)
    Z = integrate.dblquad(lambda v, u: np.exp(-u * u - v * v + 2 * al * u * v), -8, 8, -8, 8)[0]
    assert abs(Z - np.pi / np.sqrt(1 - al**2)) < 1e-7


def dens_bim(beta):
    return lambda t: (1 + t * t) * (1 + beta + t * t) ** (beta - 1) * np.exp(-t * t)


def check_mode():
    beta = sp.symbols("beta", positive=True)
    a = 1 + beta / (1 + x**2)
    p = (1 + x**2) * (1 + beta + x**2) ** (beta - 1) * sp.exp(-(x**2))
    r = sp.simplify(sp.diff(p, x) / p - (2 * (-x) - sp.diff(a, x)) / a)
    assert r == 0
    for al in (0, 0.5):
        for b in (0.8, 1.8, 2.5, 4.0):
            g = np.linspace(0, 4, 400001)
            # 解釈 alpha の定常密度: p ∝ exp(∫(2b_ito - a')/a)
            av = 1 + b / (1 + g**2)
            da = -2 * b * g / (1 + g**2) ** 2
            logp = integrate.cumulative_trapezoid((-2 * g - (1 - al) * da) / av, g, initial=0)
            top = g[np.argmax(logp)]
            want = np.sqrt(np.sqrt((1 - al) * b) - 1) if (1 - al) * b > 1 else 0.0
            assert abs(top - want) < 1e-3, (al, b, top, want)
    f = dens_bim(4)
    ratio = f(1) / f(0)
    assert abs(ratio - 432 / 125 * np.exp(-1)) < 1e-12 and round(3.456 * 0.3679, 3) == 1.271
    assert 0.20 < 1 - 1 / ratio < 0.22
    # 演習 A4
    for al, top in ((0, 0.5), (0.5, 2 / 3)):
        assert abs(2 * (1 - top) - (1 - al) * 2 * top) < 1e-12
    # 演習 B1, B2
    assert abs(np.exp(2 - 1) - 2.718) < 1e-3
    mu, sg = 2.0, 1.0
    f = lambda t: t ** (2 * mu / sg**2 - 2) * np.exp(-(t**2) / sg**2)
    g = np.linspace(0.01, 4, 399001)
    assert abs(g[np.argmax(f(g))] - np.sqrt(mu - sg**2)) < 1e-4
    assert sp.simplify(flux(2 * x - x**3, x**2, x**2 * sp.exp(-(x**2)))) == 0


def check_cle():
    for rho in (0.125, 0.25, 3.0):
        d = stats.gamma(a=4 * rho, scale=0.5)
        m, v, sk, ku = d.stats(moments="mvsk")
        k3, k4 = sk * v**1.5, ku * v**2
        assert np.allclose([m - rho, v, k3, k4], [rho, rho, rho, 1.5 * rho])
        pm, pv, psk, pku = stats.poisson(rho).stats(moments="mvsk")
        assert np.allclose([pm, pv, psk * pv**1.5, pku * pv**2], [rho] * 4)
        raw = [d.moment(n) for n in range(1, 5)]
        ex = [raw[0] - rho]
        for n in range(2, 5):
            ex.append(sum(sp.binomial(n, j) * (raw[j - 1] if j else 1) * (-rho) ** (n - j) for j in range(n + 1)))
        want = [rho, rho**2 + rho, rho**3 + 3 * rho**2 + rho, rho**4 + 6 * rho**3 + 7 * rho**2 + 1.5 * rho]
        assert np.allclose([float(e) for e in ex], want)
    k, dl = sp.symbols("kappa delta", positive=True)
    p = (k + dl * x) ** (4 * k / dl - 1) * sp.exp(-2 * x)
    assert sp.simplify(flux(k - dl * x, k + dl * x, p) / p) == 0
    pr = stats.gamma(a=0.5, scale=0.5).cdf(0.125)
    assert abs(pr - (2 * stats.norm.cdf(np.sqrt(0.5)) - 1)) < 1e-12
    assert abs(pr - 0.52) < 0.005 and abs(stats.norm.cdf(0.71) - 0.7611) < 5e-5


def check_exercises():
    a1, a2 = sp.symbols("a1 a2", positive=True)
    p = x ** (2 * a1 - 1) * (1 - x) ** (2 * a2 - 1)
    assert sp.simplify(flux(a1 - (a1 + a2) * x, x * (1 - x), p) / p) == 0
    k = sp.symbols("k", positive=True)
    p = sp.cosh(x) ** (-2 * k)
    assert sp.simplify(flux(-k * sp.tanh(x), 1, p) / p) == 0
    th = sp.symbols("theta", real=True)
    p = (1 + x**2) ** (th - 2)
    assert sp.simplify(flux(th * x * (1 + x**2), (1 + x**2) ** 2, p) / p) == 0


def check_added():
    # 入れ直しのある定常状態 b=1, a=1
    J = 1 / quad(lambda t: 1 - np.exp(2 * t - 2), 0, 1)
    assert abs(J - 2 / (1 + np.exp(-2))) < 1e-12 and abs(2 / 1.1353 - 1.762) < 5e-4
    p = J * (1 - sp.exp(2 * x - 2))
    assert abs(float(flux(1, 1, p).subs(x, 0.3)) - J) < 1e-12
    assert abs(2 * stats.norm.sf(1.96) - 0.05) < 1e-4
    # 弱い傾きの流れ
    ell, D, h = 2 * np.pi, 0.5, 1e-4
    one = lambda t: np.ones_like(t)
    jp = circle(lambda t: h + np.sin(t), one, ell)[2]
    jm = circle(lambda t: -h + np.sin(t), one, ell)[2]
    want = ell / (quad(lambda t: np.exp(-np.cos(t) / D), 0, ell) * quad(lambda t: np.exp(np.cos(t) / D), 0, ell))
    assert abs((jp - jm) / (2 * h) - want) < 1e-6 and want < 1 / ell
    # 雑音が別の座標に依存
    x1, x2 = sp.symbols("x1 x2", real=True)
    h1, h2 = -2 * x1 / (1 + x2**2), -4 * x2 / (1 + x2**2)
    assert sp.simplify(sp.diff(h1, x2) - 4 * x1 * x2 / (1 + x2**2) ** 2) == 0 and sp.diff(h2, x1) == 0
    assert sp.simplify(flux(-x, 1 + x**2, (1 + x**2) ** -2)) == 0
    # 一定雑音の変数での山の数
    for beta in (0.3, 1.5, 1.9, 2.1, 4.0):
        g = np.linspace(0, 4, 400001)
        lq = 0.5 * np.log1p(g * g) + (beta - 0.5) * np.log(1 + beta + g * g) - g * g
        assert (g[np.argmax(lq)] > 1e-2) == (beta > 2), beta


def check_added2():
    assert abs(quad(lambda t: np.sin(t) * (2 + np.sin(t)), 0, 2 * np.pi) - np.pi) < 1e-10
    J = circle(lambda t: np.sin(t), lambda t: 2 / (2 + np.sin(t)), 2 * np.pi)[2]
    assert J > 0
    exact = stats.poisson(1).sf(3)
    assert abs(exact - (1 - 8 / 3 * 0.367879)) < 1e-5 and abs(exact - 0.0190) < 5e-5
    approx = stats.gamma(a=4, scale=0.5).sf(4.5)
    assert abs(approx - 172 * np.exp(-9)) < 1e-12 and abs(172 * 0.000123 - 0.0212) < 5e-5
    assert 1.09 < approx / exact < 1.13


def check_added3():
    ser = sum(8 / (np.pi * k) ** 2 * np.exp(-k * k / 2) for k in range(1, 60, 2))
    assert abs(sum(8 / (np.pi * k) ** 2 for k in range(1, 200001, 2)) - 1) < 1e-5
    assert abs(8 / np.pi**2 * 0.6065 - 0.49) < 5e-3 and abs(ser - 0.49) < 5e-3 and ser - 8 / np.pi**2 * np.exp(-0.5) < 1.5e-3
    # 3つの型の割合（ディリクレ）
    y1, y2 = sp.symbols("y1 y2", positive=True)
    a1, a2, a3 = sp.symbols("a1 a2 a3", positive=True)
    y3, A = 1 - y1 - y2, a1 + a2 + a3
    X = [y1, y2]
    am = sp.Matrix([[y1 * (1 - y1), -y1 * y2], [-y1 * y2, y2 * (1 - y2)]])
    bm = [a1 - A * y1, a2 - A * y2]
    p = y1 ** (2 * a1 - 1) * y2 ** (2 * a2 - 1) * y3 ** (2 * a3 - 1)
    for i in range(2):
        J = bm[i] * p - sum(sp.diff(am[i, j] * p, X[j]) for j in range(2)) / 2
        assert sp.simplify(J / p) == 0


def check_review():
    # b = x, a = 1: 両端で s は有限だが m は非可積分。C = J√π でも右側は J/x の大きさ
    from scipy import special
    J = 1.0
    for t in (4.0, 8.0):
        p = J * np.sqrt(np.pi) * np.exp(t * t) * special.erfc(t)  # e^{x^2}(C - 2J s)
        assert abs(p * t / J - 1) < 1 / t**2
    # a = (1+|x|^2) I, b = -x: h = -4x/(1+|x|^2) は勾配で p は可積分
    y, z = sp.symbols("y z", real=True)
    a = 1 + y**2 + z**2
    p = a**-2
    for v in (y, z):
        assert sp.simplify(-v * p - sp.diff(a * p, v) / 2) == 0
    assert abs(quad(lambda r: 2 * np.pi * r * (1 + r * r) ** -2, 0, INF) - np.pi) < 1e-9


def make_figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ell = 2 * np.pi
    one = lambda t: np.ones_like(t)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 2.9))
    for F, st in ((0.0, "k-"), (0.5, "C0--"), (1.5, "C3:")):
        g, p, _, _ = circle(lambda t: F + np.sin(t), one, ell)
        ax1.plot(g, p, st, label=f"$F={F}$")
    ax1.set_xlabel("$x$")
    ax1.set_ylabel(r"$p_{\mathrm{ss}}(x)$")
    ax1.set_ylim(0, None)
    ax1.legend(frameon=False, fontsize=9)
    Fs = np.linspace(-1.5, 1.5, 61)
    Js = [circle(lambda t, F=F: F + np.sin(t), one, ell, n=1000)[2] for F in Fs]
    ax2.plot(Fs, Js, "k-", label="$J$")
    ax2.plot(Fs, Fs / ell, color="gray", ls=":", label=r"$F/(2\pi)$")
    ax2.set_xlabel("$F$")
    ax2.set_ylabel("$J$")
    ax2.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(HERE.parent / "figs" / "ch05_wash.pdf", metadata={"CreationDate": None})


if __name__ == "__main__":
    for f in (check_general, check_circle, check_multi, check_mode, check_cle, check_exercises, check_added, check_added2, check_added3, check_review, make_figure):
        f()
        print("ok", f.__name__)
