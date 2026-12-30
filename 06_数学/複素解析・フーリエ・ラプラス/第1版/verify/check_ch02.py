"""M3 第2章の決定論的な検算。python verify/check_ch02.py で実行する。"""

import cmath
import math

import sympy as sp


CIRCLE_SIZES = (8, 16, 32)
CIRCLE_TOL = 1e-11
GAUSS_TOL = 1e-11
RECTANGLE_TOL = 1e-7


def circle_average(function, radius, count, center=0):
    """正向き円周の周期台形公式。値だけを平均する。"""
    return sum(
        function(center + radius * cmath.exp(2j * math.pi * j / count))
        for j in range(count)
    ) / count


def cauchy_trapezoid(function, w, order, radius, count, center=0):
    """被積分関数と円周の接ベクトルを同時に評価する。"""

    def kernel(z):
        return (z - center) * function(z) / (z - w) ** (order + 1)

    return math.factorial(order) * circle_average(kernel, radius, count, center)


def trapezoid(function, start, end, count):
    step = (end - start) / count
    total = (function(start) + function(end)) / 2
    total += sum(function(start + j * step) for j in range(1, count))
    return total * step


def check_circle():
    for count in CIRCLE_SIZES:
        result = cauchy_trapezoid(lambda z: 1, 0.5, 0, 1, count)
        predicted = 1 / (1 - 2.0 ** (-count))
        assert abs(result - predicted) < CIRCLE_TOL
        assert abs(cauchy_trapezoid(lambda z: 1, 2, 0, 1, count)) < (
            2.0 ** (-count) / (1 - 2.0 ** (-count)) + CIRCLE_TOL
        )

    function = lambda z: 1 + z + z * z
    for order, exact in enumerate((1.75, 2, 2)):
        for count in (64, 128, 256):
            assert abs(
                cauchy_trapezoid(function, 0.5, order, 1, count) - exact
            ) < CIRCLE_TOL
    assert abs(
        cauchy_trapezoid(lambda z: z**3, 1, 2, 1, 64, center=1) - 6
    ) < CIRCLE_TOL
    assert abs(
        cauchy_trapezoid(lambda z: z.conjugate(), 0.5, 0, 1, 64)
    ) < CIRCLE_TOL

    for count in (8, 16, 32):
        assert abs(circle_average(lambda z: 1 - 2 * z, 2, count) - 1) < CIRCLE_TOL
        for radius in (0.5, 1, 1.5, 2):
            values = [
                abs(1 - 2 * radius * cmath.exp(2j * math.pi * j / count))
                for j in range(count)
            ]
            assert abs(max(values) - (1 + 2 * radius)) < CIRCLE_TOL
        assert abs(circle_average(lambda z: abs(z)**2, 2, count) - 4) < CIRCLE_TOL
    for radius in (0.5, 2):
        normalized = circle_average(lambda z: z / (z - 1), radius, 64)
        assert abs(normalized - (radius > 1)) < CIRCLE_TOL


def check_symbolic():
    t, x, y = sp.symbols("t x y", real=True)
    z = sp.symbols("z")
    a = sp.symbols("a", real=True)
    for n in range(-5, 6):
        integral = sp.integrate(sp.I * sp.exp(sp.I * (n + 1) * t), (t, 0, 2 * sp.pi))
        assert sp.simplify(integral - (2 * sp.pi * sp.I if n == -1 else 0)) == 0

    vertices = (0, 1, sp.I, 0)
    edge_sum = 0
    for start, end in zip(vertices, vertices[1:]):
        path = start + t * (end - start)
        edge_sum += sp.integrate(sp.conjugate(path) * sp.diff(path, t), (t, 0, 1))
    assert sp.simplify(edge_sum) == sp.I
    assert sp.limit(sp.log(t), t, 0, dir="+") == -sp.oo
    assert sp.simplify(sp.log(sp.I * sp.exp(a)) - a - sp.I * sp.pi / 2) == 0
    # 単位円の被積分関数は t=0 の片側で -1/t 型になる。
    boundary_kernel = sp.I * sp.exp(sp.I * t) / (1 - sp.exp(sp.I * t))
    assert sp.limit(t * boundary_kernel, t, 0, dir="+") == -1

    p = 1 + z + z**2
    assert p.subs(z, sp.Rational(1, 2)) == sp.Rational(7, 4)
    assert sp.expand(((1 + z)**3)).coeff(z, 2) == 3
    assert sp.diff(3 * z**3, z, 3).subs(z, 0) == 18
    assert sp.diff(1 / (1 - z), z).subs(z, 0) == 1
    assert sp.diff(sp.sin(7**2 * x) / 7, x).subs(x, 0) == 7
    assert sp.Poly(sp.expand((1 + z) * (z - sp.I)), z).eval(sp.I) == 0
    assert sp.simplify(sp.exp(z) * sp.exp(-z)) == 1
    assert sp.re(sp.I * x) == 0 and sp.diff(sp.I * x, x) == sp.I
    assert sp.simplify(sp.Abs(sp.exp(-sp.I * (x + sp.I * y))) - sp.exp(y)) == 0
    assert sp.simplify(sp.Abs(sp.exp(-(x + sp.I * y)**2)) - sp.exp(-x**2 + y**2)) == 0
    assert sp.expand(-(x + sp.I*y/2)**2 - y**2/4) == -x**2 - sp.I*x*y
    for k in range(5):
        assert sp.limit(sp.exp(-1/x**2) / x**k, x, 0, dir="+") == 0
    for m in range(1, 5):
        h = z**m * (1 + z)
        assert sp.cancel(sp.diff(h, z) / h - m / z - 1 / (1 + z)) == 0
        assert sp.diff(h, z, m).subs(z, 0) == sp.factorial(m)
    nilpotent = sp.Matrix([[0, 1], [0, 0]])
    identity = sp.eye(2)
    resolvent = (z * identity - nilpotent).inv()
    assert sp.simplify(resolvent - identity/z - nilpotent/z**2) == sp.zeros(2)
    assert (t * nilpotent).exp() == identity + t * nilpotent


def check_gaussian():
    # 固定した比較値、区間と許容誤差で、符号が異なる周波数も検査する。
    radius = 6
    for xi in (-3, -1, 0, 1, 3):
        target = math.sqrt(math.pi) * math.exp(-xi**2 / 4)
        height = xi / 2
        for count in (256, 512, 1024):
            direct = trapezoid(
                lambda x: cmath.exp(-x*x - 1j*xi*x), -radius, radius, count
            )
            translated = trapezoid(
                lambda z: cmath.exp(-z*z),
                -radius + 1j*height,
                radius + 1j*height,
                count,
            )
            scaled_real = trapezoid(
                lambda x: math.exp(-x*x), -radius, radius, count
            ) * math.exp(-xi**2 / 4)
            assert abs(direct - target) < GAUSS_TOL
            assert abs(translated * math.exp(-xi**2 / 4) - direct) < GAUSS_TOL
            assert abs(scaled_real - target) < GAUSS_TOL

        for radius_test in (2, 4, 6):
            if xi == 0:
                continue
            vertices = (
                -radius_test,
                radius_test,
                radius_test + 1j*height,
                -radius_test + 1j*height,
                -radius_test,
            )
            integrals = [
                trapezoid(lambda z: cmath.exp(-z*z), start, end, 8192)
                for start, end in zip(vertices, vertices[1:])
            ]
            assert abs(sum(integrals)) < RECTANGLE_TOL
            bound = 2 * abs(height) * math.exp(-radius_test**2 + height**2)
            assert abs(integrals[1]) + abs(integrals[3]) <= bound * (1 + 1e-12)


def contour(function, radius, count=512):
    """原点中心の円周を正向きに回る線積分（周期台形公式）。"""
    return 2j * math.pi * circle_average(lambda z: z * function(z), radius, count)


def check_review_items():
    # 演習2.1: |z-2|=3 の周回積分は -4πi
    a1 = 2j * math.pi * circle_average(
        lambda z: (z - 2) * ((z - 2) ** 2 - 2 / (z - 2)), 3, 64, center=2
    )
    assert abs(a1 + 4j * math.pi) < CIRCLE_TOL
    # ガウス積分の両側の尾 sqrt(pi) erfc(R) は e^{-R^2}/R 以下
    for radius in (0.5, 1, 2, 4, 6):
        assert math.sqrt(math.pi) * math.erfc(radius) <= math.exp(-radius**2) / radius
    # (H1) を外した例: 単位円上の conj(z) の積分は 2πi
    assert abs(contour(lambda z: z.conjugate(), 1) - 2j * math.pi) < CIRCLE_TOL
    # (H2) の閉円板の包含を外した例: f=1/(2-z), r=3 で c_0=0
    assert abs(contour(lambda z: 1 / ((2 - z) * z), 3)) < CIRCLE_TOL
    # 行列指数関数の周回積分そのものを成分ごとに確かめる（対角化できない行列）
    matrix = sp.Matrix([[1, 1], [0, 1]])
    time = sp.Rational(7, 10)
    exact = (time * matrix).exp()
    z = sp.symbols("z")
    resolvent = (z * sp.eye(2) - matrix).inv()
    for i in range(2):
        for j in range(2):
            entry = sp.lambdify(z, resolvent[i, j], "cmath")
            value = contour(
                lambda w: cmath.exp(float(time) * w) * entry(w), 3
            ) / (2j * math.pi)
            assert abs(value - complex(exact[i, j].evalf())) < 1e-10
    # 定理2.9 の差商の一様評価
    r, s = 1.0, 0.4
    rho = (r - s) / 2
    for m in range(1, 6):
        for k in range(64):
            zz = r * cmath.exp(2j * math.pi * k / 64)
            for w in (s, -s, 1j * s):
                for h in (0.9 * rho, 0.1j * rho, -0.5 * rho):
                    u, v = 1 / (zz - w - h), 1 / (zz - w)
                    error = abs((u**m - v**m) / h - m * v ** (m + 1))
                    assert error <= m * (m + 1) / 2 * abs(h) * rho ** (-m - 2)
    # 滑らかだが解析的でない例の微分の式
    x = sp.symbols("x", positive=True)
    y = sp.symbols("y")
    q = 3 * y**4 - 2 * y + 1
    left = sp.diff(sp.exp(-1 / x**2) * q.subs(y, 1 / x), x)
    right = sp.exp(-1 / x**2) * (
        2 * x**-3 * q.subs(y, 1 / x) - x**-2 * sp.diff(q, y).subs(y, 1 / x)
    )
    assert sp.simplify(left - right) == 0


if __name__ == "__main__":
    check_circle()
    check_review_items()
    check_symbolic()
    check_gaussian()
    print("円周の台形公式・最大値、反例と演習の記号計算、ガウス積分の移動を確認")
