"""第5章の本文・解答の恒等式、有限の反例、数値を確かめる（乱数を使わない）。

不一致なら AssertionError で非0終了する。
"""
import math
import platform
from fractions import Fraction

import numpy as np
import scipy
import sympy as sp
from scipy.integrate import quad, solve_ivp


def zero(e):
    assert sp.simplify(e) == 0, sp.simplify(e)


def corr(sig, xs):
    """c_i = 1/2 sum_{j,k} sigma_jk d_j sigma_ik"""
    d, m = sig.shape
    return [sum(sig[j, k] * sp.diff(sig[i, k], xs[j]) for j in range(d) for k in range(m)) / 2 for i in range(d)]


def half_div_a(sig, xs):
    a = sig * sig.T
    return [sum(sp.diff(a[i, j], xs[j]) for j in range(len(xs))) / 2 for i in range(len(xs))]


def check_conversion():
    x1, x2, x3 = xs = sp.symbols("x1 x2 x3")
    sig = sp.Matrix([[x1 * x2, sp.sin(x3)], [x3**2, x1], [sp.exp(x2), x2 * x3]])
    b = sp.Matrix([x2, x1 * x3, 1 + x1**2])
    f = sp.Function("f")(*xs)
    c = corr(sig, xs)

    def V(k, g):
        return sum(sig[i, k] * sp.diff(g, xs[i]) for i in range(3))

    lhs = sum(b[i] * sp.diff(f, xs[i]) for i in range(3)) + sum(V(k, V(k, f)) for k in range(2)) / 2
    a = sig * sig.T
    rhs = sum((b[i] + c[i]) * sp.diff(f, xs[i]) for i in range(3)) + sum(
        a[i, j] * sp.diff(f, xs[i], xs[j]) for i in range(3) for j in range(3)) / 2
    zero(sp.expand(lhs - rhs))
    # 1/2 div a = c + 1/2 sum sigma_k div sigma_k
    hd = half_div_a(sig, xs)
    for i in range(3):
        extra = sum(sig[i, k] * sum(sp.diff(sig[j, k], xs[j]) for j in range(3)) for k in range(2)) / 2
        zero(hd[i] - c[i] - extra)

    y = [x1, x2]
    radial = sp.Matrix([[x1], [x2]])
    for u, v in zip(corr(radial, y), y):
        zero(u - v / 2)
    for u, v in zip(half_div_a(radial, y), y):
        zero(u - 3 * v / 2)
    # 例題: dX1 = X2 dW1, dX2 = X1 dW2
    s2 = sp.Matrix([[x2, 0], [0, x1]])
    assert corr(s2, y) == [0, 0]
    wrong = [sum(s2[j, k] * sp.diff(s2[j, k], y[i]) for j in range(2) for k in range(2)) / 2 for i in range(2)]
    assert wrong == [x1 / 2, x2 / 2], wrong
    # 演習 A3 と B2
    rot = sp.Matrix([[-x2], [x1]])
    assert corr(rot, y) == [-x1 / 2, -x2 / 2]
    R = sp.Matrix([[sp.cos(x1), -sp.sin(x1)], [sp.sin(x1), sp.cos(x1)]])
    zero((R * R.T - sp.eye(2)).norm())
    for u, v in zip(corr(R, y), [0, sp.Rational(1, 2)]):
        zero(u - v)
    for u in half_div_a(sp.Matrix(R), y):
        zero(u)


def check_1d():
    t, w, I, r, s, x0 = sp.symbols("t w I r s x0")
    # 例題: tanh(W + C)
    X = sp.tanh(w + x0)
    zero((sp.diff(X, w, 2) / 2 + X * (1 - X**2)).rewrite(sp.exp))
    zero((sp.diff(X, w) - (1 - X**2)).rewrite(sp.exp))
    # sinh W（演習 A2）：伊藤のドリフトは X/2
    zero(sp.diff(sp.sinh(w), w, 2) / 2 - sp.sinh(w) / 2)
    # W^2/4（反例）：ドリフト 1/4、拡散 W/2
    assert sp.diff(w**2 / 4, w, 2) / 2 == sp.Rational(1, 4) and sp.diff(w**2 / 4, w) == w / 2
    # 演習 B1：伊藤の公式で drift と diffusion を直接比べる（dI = E dt）
    E = sp.exp(r * t + s * w)
    X = E / (1 / x0 + I)
    drift = sp.diff(X, t) + sp.diff(X, I) * E + sp.diff(X, w, 2) / 2
    zero(drift - (X * (r - X) + s**2 * X / 2))
    zero(sp.diff(X, w) - s * X)
    # 演習 A1：W^3/3 の分解と分散
    zero(sp.diff(w**3 / 3, w) - w**2)
    zero(sp.diff(w**3 / 3, w, 2) / 2 - w)

    def moment(f, v):
        return quad(lambda z: f(math.sqrt(v) * z) * math.exp(-z * z / 2) / math.sqrt(2 * math.pi), -12, 12)[0]

    for v in (0.3, 1.0, 2.0):
        assert abs(moment(lambda x: x**6 / 9, v) - 5 * v**3 / 3) < 1e-8 * (1 + v**3)
        assert abs(moment(lambda x: math.sinh(x) ** 2, v) - (math.exp(2 * v) - 1) / 2) < 1e-8 * math.exp(2 * v)
        assert abs(moment(math.cos, v) - math.exp(-v / 2)) < 1e-9
        assert abs(moment(lambda x: x**4 / 4, v) - 3 * v**2 / 4) < 1e-8


def check_wz_example():
    """例題「仮定をみたす係数」：F'=1/sigma、上下の限界、伊藤型のドリフト、滑らかな駆動での解。"""
    x = sp.symbols("x", real=True)
    sig = (2 + x**2) / (1 + x**2)
    F = x - sp.atan(x / sp.sqrt(2)) / sp.sqrt(2)
    zero(sp.diff(F, x) - 1 / sig)
    zero(sig * sp.diff(sig, x) / 2 + x * (2 + x**2) / (1 + x**2) ** 3)
    for y in np.linspace(-20, 20, 4001):
        assert 1 <= (2 + y**2) / (1 + y**2) <= 2 and abs(2 * y / (1 + y**2) ** 2) <= 1
    s = lambda y: (2 + y**2) / (1 + y**2)
    Fn = lambda y: y - math.atan(y / math.sqrt(2)) / math.sqrt(2)
    w = lambda t: math.sin(3 * t)
    dw = lambda t: 3 * math.cos(3 * t)
    sol = solve_ivp(lambda t, y: [s(y[0]) * dw(t)], (0, 2), [0.4], rtol=1e-11, atol=1e-12, dense_output=True)
    for t in np.linspace(0, 2, 21):
        assert abs(Fn(sol.sol(t)[0]) - Fn(0.4) - w(t)) < 1e-7


def check_trapezoid():
    u, a, v = sp.symbols("u a v")
    for f in (a**3, a**5 - 2 * a**2, sp.exp(a), sp.sin(a)):
        lhs = f.subs(a, a + v) - f - (sp.diff(f, a) + sp.diff(f, a).subs(a, a + v)) * v / 2
        integrand = (sp.Rational(1, 2) - u) * sp.diff(f, a, 2).subs(a, a + u * v) * v**2
        for av, vv in ((0.3, 0.7), (-1.1, 0.4), (0.5, -1.3)):
            left = float(lhs.subs({a: av, v: vv}))
            g = sp.lambdify(u, integrand.subs({a: av, v: vv}), "math")
            assert abs(left - quad(g, 0, 1)[0]) < 1e-9


def cantor(x):
    """有限3進小数 x のカントール関数の値（Fraction）。"""
    x = Fraction(x)
    if x >= 1:
        return Fraction(1)
    val, p = Fraction(0), Fraction(1, 2)
    for _ in range(200):
        x *= 3
        d = int(x)
        x -= d
        if d == 1:
            return val + p
        val += p * (d // 2)
        p /= 2
        if x == 0:
            break
    return val


def check_cantor():
    for n in range(1, 9):
        h = Fraction(1, 3**n)
        a = [Fraction(0)]
        for level in range(1, n + 1):
            step = Fraction(2, 3**level)
            a = [y for x in a for y in (x, x + step)]
        a.sort()
        assert len(a) == 2**n
        for x, y in zip(a, a[1:]):
            assert y - (x + h) >= h
        for x in a:
            assert cantor(x + h) - cantor(x) == Fraction(1, 2**n)
        prev_right = h
        for x in a[1:]:
            assert x - h >= prev_right and x + h <= 1
            assert cantor(x) == cantor(x - h)
            prev_right = x + h
        # B_n - L_n = M_{h/2} M_h、E|.| <= sqrt(psi(h/2) psi(h)) <= 2^-n
        assert cantor(h) == Fraction(1, 2**n)
        assert float(cantor(Fraction(int(3**6 / 2), 3 ** (n + 6)))) <= 2.0**-n


def check_midpoint_weights():
    q = lambda s: s ** (-0.5) if s > 0 else 0.0  # 非有界な L^1 関数
    total = 2.0
    for lam in (0.25, 0.5, 1.0):
        errs = []
        for n in (10, 100, 1000):
            t = np.linspace(0, 1, n + 1) ** 1.3
            s = t[:-1] + lam * np.diff(t)
            val = float(np.sum(2 * (np.sqrt(s) - np.sqrt(t[:-1]))))
            errs.append(abs(val - lam * total))
        assert errs[0] >= errs[1] >= errs[2] and errs[2] < 0.05, (lam, errs)


def check_wz_1d():
    sig = lambda x: 2 + math.sin(x)
    b = math.cos
    T = 1.0
    w = lambda t: math.sin(5 * t) / 2 + abs(math.sin(17 * t)) ** 0.6 / 3
    x0 = 0.4
    # h = F^{-1} は h' = sigma(h) の解
    h_sol = solve_ivp(lambda y, x: [sig(x[0])], (0, -6), [0.0], dense_output=True, rtol=1e-11, atol=1e-12)
    h_pos = solve_ivp(lambda y, x: [sig(x[0])], (0, 6), [0.0], dense_output=True, rtol=1e-11, atol=1e-12)
    h = lambda y: float((h_pos if y >= 0 else h_sol).sol(y)[0])
    F0 = quad(lambda y: 1 / sig(y), 0, x0)[0]
    errs = []
    for n in (32, 128, 512):
        knots = np.linspace(0, T, n + 1)
        vals = np.array([w(t) for t in knots])
        x, z = [x0], [F0]
        xc, zc = x0, F0
        for i in range(n):
            a, c = knots[i], knots[i + 1]
            slope = (vals[i + 1] - vals[i]) / (c - a)
            wl = lambda t: vals[i] + slope * (t - a)
            xc = solve_ivp(lambda t, y: [b(y[0]) + sig(y[0]) * slope], (a, c), [xc], rtol=1e-10, atol=1e-12).y[0, -1]
            zc = solve_ivp(lambda t, y: [b(h(y[0] + wl(t))) / sig(h(y[0] + wl(t)))], (a, c), [zc],
                           rtol=1e-10, atol=1e-12).y[0, -1]
            # 同じ駆動の道なら x^n = h(z^n + w^n)
            assert abs(xc - h(zc + wl(c))) < 1e-6
            x.append(xc)
            z.append(zc)
        errs.append((n, np.array(x)))
    fine = errs[-1][1]
    d32 = np.max(np.abs(errs[0][1] - fine[::16]))
    d128 = np.max(np.abs(errs[1][1] - fine[::4]))
    assert d128 < d32, (d32, d128)


def check_area():
    w1 = lambda t: t * (1 - t) + math.sin(t)
    w2 = lambda t: t**2
    dw2 = lambda t: 2 * t
    T = 1.3
    target = quad(lambda t: w1(t) * dw2(t), 0, T)[0] + T / 2
    errs = []
    for n in (5, 10, 40):
        N = n * n
        f = lambda t: (w1(t) + (math.cos(N * t) - 1) / n) * (dw2(t) + n * math.cos(N * t))
        grid = np.linspace(0, T, int(N * T) + 2)
        val = sum(quad(f, a, c)[0] for a, c in zip(grid[:-1], grid[1:]))
        errs.append(abs(val - target))
    assert errs[-1] < 0.06 and errs[-1] < errs[0], errs


def check_heun():
    for k in range(4, 9):
        h = 2.0**-k
        z, gw = np.polynomial.hermite_e.hermegauss(20)
        gw = gw / gw.sum()
        step = 1 + math.sqrt(h) * z + h * z**2 / 2
        assert abs(float(gw @ step) - (1 + h / 2)) < 1e-12


if __name__ == "__main__":
    print("python", platform.python_version(), "numpy", np.__version__, "scipy", scipy.__version__, "sympy", sp.__version__)
    for fn in (check_conversion, check_1d, check_trapezoid, check_cantor, check_midpoint_weights,
               check_wz_1d, check_wz_example, check_area, check_heun):
        fn()
        print("ok", fn.__name__)
    print("ALL PASS")
