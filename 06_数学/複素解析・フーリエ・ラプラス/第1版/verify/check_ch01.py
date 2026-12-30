"""M3 第1章の恒等式・反例・演習の決定論的検算。"""
import cmath
import math

import sympy as sp


def equal(left, right):
    assert sp.simplify(left - right) == 0, (left, right)


def close(left, right, tolerance=1e-10):
    assert abs(left - right) <= tolerance, (left, right)


def check_differentiation():
    x, y, p, q = sp.symbols("x y p q", real=True)
    t = sp.symbols("t", real=True, nonzero=True)
    z = x + sp.I * y

    # 冒頭と反例。両軸で同じ減衰、対角線で符号が反転。
    equal((sp.I * t)**4, t**4)
    equal(((1 + sp.I) * t / sp.sqrt(2))**4, -t**4)
    equal(sp.limit(sp.exp(-1 / t**4) / t, t, 0), 0)
    assert sp.limit(sp.exp(1 / t**4), t, 0) == sp.oo

    u, v = sp.exp(x) * sp.cos(y), sp.exp(x) * sp.sin(y)
    equal(sp.diff(u, x), sp.diff(v, y))
    equal(sp.diff(u, y), -sp.diff(v, x))
    a, b = sp.symbols("a b", real=True)
    linear = sp.Matrix([[a, -b], [b, a]])
    assert sp.simplify(linear.T * linear - (a*a+b*b) * sp.eye(2)) == sp.zeros(2)
    equal(linear.det(), a*a + b*b)
    assert sp.Matrix([x, -y]).jacobian([x, y]) == sp.diag(1, -1)

    # 各直線上の差商と、原点に近づく放物線上の値。
    g = x*x*y / (x**4 + y*y)
    equal(g.subs({x: t*p, y: t*q}, simultaneous=True) / t, p*p*q / (t*t*p**4 + q*q))
    equal(g.subs(y, 0), 0)
    equal(g.subs(y, x*x), sp.Rational(1, 2))

    u, v = x*x - y*y, 2*x*y
    equal(sp.diff(u, x), sp.diff(v, y))
    equal(sp.diff(u, y), -sp.diff(v, x))
    equal(sp.diff(z*z, x).subs({x: 0, y: 0}), 0)
    equal(sp.diff(z*z, y).subs({x: 0, y: 0}), 0)
    equal((sp.I*t)**2, -t*t)
    equal(sp.Abs(1 + sp.I), sp.sqrt(2))
    equal(sp.arg(1 + sp.I), sp.pi/4)
    equal(sp.Matrix([[u, v], [-v, u]]).det(), u*u + v*v)
    assert abs(1 - (-1)) > 0 and abs(1) == abs(-1) and (1j).real == (-1j).real
    equal(sp.diff(sp.I*y, x), 0)
    equal(sp.diff(sp.I*y, y), sp.I)

    # 演習 A1、A4、B2。
    u, v = x*x, x*y
    assert sp.solve([sp.diff(u, x)-sp.diff(v, y), sp.diff(u, y)+sp.diff(v, x)], [x, y]) == {x: 0, y: 0}
    equal((sp.diff(u, x)+sp.I*sp.diff(v, x)).subs({x: 0, y: 0}), 0)
    u, v = x*x-y*y+x, (2*x+1)*y
    equal(sp.diff(u, x), sp.diff(v, y))
    equal(sp.diff(u, y), -sp.diff(v, x))
    equal(v.subs({x: 0, y: 0}), 0)
    direction = z**3 / (x*x+y*y)
    equal(direction.subs({x: 1, y: 0}), 1)
    equal(direction.subs({x: 0, y: 1}), -sp.I)
    equal(direction.subs({x: 1, y: 1}), -1+sp.I)
    equal(sp.expand_complex(direction * sp.conjugate(direction)), x*x+y*y)


def check_series_and_exp():
    w, h, z = sp.symbols("w h z")
    n = sp.symbols("n", integer=True, positive=True)
    for degree in range(1, 8):
        equal((w+h)**degree-w**degree, h*sum((w+h)**j*w**(degree-1-j) for j in range(degree)))
        equal(sp.diff(z**degree/sp.factorial(degree), z), z**(degree-1)/sp.factorial(degree-1))
        equal(sum(z**k*w**(degree-k)/(sp.factorial(k)*sp.factorial(degree-k))
                  for k in range(degree+1)), (z+w)**degree/sp.factorial(degree))
        equal((1-z)*sum(z**j for j in range(degree+1)), 1-z**(degree+1))
    equal(sp.diff(1/(1-z), z), 1/(1-z)**2)
    equal(sp.limit(n**(1/n), n, sp.oo), 1)
    equal(sp.limit((1/n**2)**(1/n), n, sp.oo), 1)
    equal(sp.diff((z-1)**n/(n*2**n), z), ((z-1)/2)**(n-1)/2)
    equal((1-(z-1)/2)/(3-z), sp.Rational(1, 2))
    equal(((z-1)**n/(n*2**n)).subs(z, 3), 1/n)
    for k in range(1, 8):
        assert sum(sp.Rational(1, j) for j in range(2**k, 2**(k+1))) > sp.Rational(1, 2)
    for k in range(-3, 4):
        close(cmath.exp(2*(math.log(2)+1j*(2*k+1)*math.pi/2)), -4)
    for z0, z1 in [(1+2j, -2+3j), (0j, complex(0, math.pi))]:
        close(cmath.exp(z0+z1), cmath.exp(z0)*cmath.exp(z1))
        close(cmath.exp(z0+2j*math.pi), cmath.exp(z0))
    close(cmath.exp(1j*math.pi), -1)


def check_branches():
    for z in [1+0j, -1+1j, 2-3j]:
        theta = 2*math.atan(z.imag/(abs(z)+z.real))
        close(cmath.exp(1j*theta), z/abs(z))
        close(cmath.exp(cmath.log(z)), z)
        increment = 1e-6*(1+1j)
        close((cmath.log(z+increment)-cmath.log(z))/increment, 1/z, 2e-6)

    # 切断の各側での片側極限を決定論的に比較。
    for r in [0.5, 1.0, 2.0]:
        epsilon = 1e-8
        upper = cmath.log(complex(-r, epsilon))
        lower = cmath.log(complex(-r, -epsilon))
        close(upper, math.log(r)+1j*math.pi, 3e-8)
        close(lower, math.log(r)-1j*math.pi, 3e-8)
        close(cmath.exp(upper/2), 1j*math.sqrt(r), 3e-8)
        close(cmath.exp(lower/2), -1j*math.sqrt(r), 3e-8)
        for alpha in [0.5, 2, 1j, 0.3+0.2j]:
            factor = cmath.exp(2j*math.pi*alpha)
            # 比の大きさによって丸めと境界までの誤差が変わる。
            close(cmath.exp(alpha*(upper-lower))/factor, 1, 1e-7)
        positive_upper = cmath.log(complex(r, epsilon))
        positive_lower = cmath.log(complex(r, -epsilon)) + 2j*math.pi
        close(positive_upper, math.log(r), 3e-8)
        close(positive_lower, math.log(r)+2j*math.pi, 3e-8)
        close(cmath.exp(positive_lower/3)/cmath.exp(positive_upper/3), (-1+1j*math.sqrt(3))/2, 3e-8)
    close(cmath.exp(-2*math.pi), cmath.exp(2j*math.pi*1j))

    for angle in [3*math.pi/4, 11*math.pi/4]:
        close(cmath.exp(math.log(math.sqrt(2))+1j*angle), -1+1j)
    z = complex(-1, 1)/math.sqrt(2)
    close(z*z, -1j)
    close(cmath.log(z*z), -0.5j*math.pi)
    close(2*cmath.log(z)-cmath.log(z*z), 2j*math.pi)
    close(cmath.sqrt(z*z), -z)
    close(cmath.sqrt(z*z)/z, cmath.exp(-1j*math.pi))
    close((1j*math.pi/2 + 2j*math.pi) - 1j*math.pi/2, 2j*math.pi)
    close(cmath.exp(1j*math.pi/2 + 2j*math.pi), 1j)

    p, q, t = sp.symbols("p q t", real=True)
    curve = sp.exp((2+t*(p-sp.I*q))*sp.log(2+t*(p+sp.I*q)))
    equal(sp.diff(curve, t).subs(t, 0), 4*(p+sp.I*q+(p-sp.I*q)*sp.log(2)))
    close(cmath.sqrt(2*complex(3, 4)), cmath.exp(0.5*cmath.log(2*complex(3, 4))))
    assert cmath.sqrt(2*complex(3, 4)).real > 0


def check_harmonic_and_mobius():
    x, y, t = sp.symbols("x y t", real=True)
    z, w = sp.symbols("z w")
    u = sp.log(x*x+y*y)/2
    equal(sp.diff(u, x, 2), (y*y-x*x)/(x*x+y*y)**2)
    equal(sp.diff(u, y, 2), (x*x-y*y)/(x*x+y*y)**2)
    equal(sp.diff(u, x, 2)+sp.diff(u, y, 2), 0)
    equal(sp.sin(t)**2+sp.cos(t)**2, 1)
    equal(sp.diff(x*x, x, 2), 2)
    a, b, c, d = sp.symbols("a b c d")
    forward = (a*z+b)/(c*z+d)
    inverse = (d*w-b)/(-c*w+a)
    equal(inverse.subs(w, forward), z)
    equal(forward.subs(z, inverse), w)
    equal(forward, a/c+(b*c-a*d)/(c*c*(z+d/c)))
    def original(point):
        point = sp.sympify(point)
        return (point-1)/(point+1)
    equal(original(1), 0)
    equal(original(0), -1)
    equal(original((1+w)/(1-w)), w)
    equal(original(z)+original(sp.conjugate(z)), 2*(z*sp.conjugate(z)-1)/((z+1)*(sp.conjugate(z)+1)))
    cross_ratio = lambda x1, x2, x3, x4: (x4-x1)*(x2-x3)/((x4-x3)*(x2-x1))
    points = [sp.Integer(value) for value in (0, 1, 2, 4)]
    equal(cross_ratio(*points), -2)
    mapped_points = [original(value) for value in points]
    assert mapped_points == [-1, 0, sp.Rational(1, 3), sp.Rational(3, 5)]
    equal(cross_ratio(*mapped_points), -2)
    A, C = sp.symbols("A C", real=True)
    B = sp.symbols("B", complex=True)
    circle = A*z*sp.conjugate(z)+B*z+sp.conjugate(B*z)+C
    equal(circle.subs(z, 1/w)*w*sp.conjugate(w),
          C*w*sp.conjugate(w)+sp.conjugate(B)*w+B*sp.conjugate(w)+A)

    # 演習 B3 と C1。
    cayley = (z-sp.I)/(z+sp.I)
    inverse = sp.I*(1+w)/(1-w)
    equal(cayley.subs(z, inverse), w)
    equal(inverse.subs(w, cayley), z)
    equal(((y+1)**2+x*x)-((y-1)**2+x*x), 4*y)
    equal(sp.im(inverse.subs(w, x+sp.I*y)), (1-x*x-y*y)/((1-x)**2+y*y))
    H = (1+z)/(1-z)
    equal(H.subs(z, (w-1)/(w+1)), w)
    equal(sp.re(H.subs(z, x+sp.I*y)), (1-x*x-y*y)/((1-x)**2+y*y))
    equal(sp.Abs(x+1+sp.I*y)**2-sp.Abs(x-1+sp.I*y)**2, 4*x)
    for theta in [math.pi/3, math.pi, 5*math.pi/3]:
        point = cmath.exp(1j*theta)
        # theta=pi では cot(theta/2)=0。丸め誤差を避けて 0 を与える。
        boundary = 0j if theta == math.pi else 1j/math.tan(theta/2)
        close((1+point)/(1-point), boundary)
        inside = point*(1-1e-8)
        root = cmath.sqrt((1+inside)/(1-inside))
        close(root, cmath.sqrt(boundary), 1e-4)
    equal(H.subs(z, -1), 0)
    close(cmath.sqrt(1), 1)

    # 演習 C2。異なる符号の整数指数と、整除できない場合。
    for m, n in [(6, 3), (-6, 3), (0, 4), (1, 1), (5, 3), (-2, 3)]:
        factor = cmath.exp(2j*math.pi*m/n)
        assert (abs(factor-1) < 1e-10) == (m % n == 0)
        if m % n == 0:
            for j in range(n):
                point = complex(1.2, 0.5)
                answer = cmath.exp(2j*math.pi*j/n)*point**(m//n)
                close(answer**n, point**m)


def check_remaining_claims():
    z, w = sp.symbols("z w")
    n = sp.symbols("n", integer=True, positive=True)

    # 定理の境界の例: 差商の恒等式と、有限部分和が r→1 で調和和に近づくこと。
    r = sp.symbols("r", positive=True)
    for degree in range(1, 7):
        quotient = sum((1-r**k)/sp.Integer(k*k) for k in range(1, degree+1))/(1-r)
        series = sum(sum(r**j for j in range(k))/sp.Integer(k*k) for k in range(1, degree+1))
        equal(sp.cancel(quotient-series), 0)
        equal(series.subs(r, 1), sum(sp.Rational(1, k) for k in range(1, degree+1)))

    # 例題 1.1: 解がそれぞれの帯に入る。
    for k, low in [(0, 0.0), (1, 2*math.pi)]:
        angle = 3*math.pi/4 + 2*math.pi*k
        assert low < angle < low + 2*math.pi

    # 演習 A2: |a_n|^{1/n} → 1/2。
    equal(sp.limit((1/(n*2**n))**(1/n), n, sp.oo), sp.Rational(1, 2))

    # 演習 B3(1): 係数の行列式、極と無限遠点の行き先。
    cayley = (z-sp.I)/(z+sp.I)
    inverse = sp.I*(1+w)/(1-w)
    equal(sp.Matrix([[1, -sp.I], [1, sp.I]]).det(), 2*sp.I)
    assert sp.limit(sp.Abs(cayley.subs(z, -sp.I + r)), r, 0) == sp.oo
    equal(sp.limit(cayley.subs(z, r), r, sp.oo), 1)
    assert sp.limit(sp.Abs(inverse.subs(w, 1 - r)), r, 0) == sp.oo
    equal(sp.limit(inverse.subs(w, r), r, sp.oo), -sp.I)

    # 一次分数変換の正規化: z1, z2, z3 の一つが無限遠点の 3 式。
    a, b, c = sp.Integer(2), sp.Integer(5), sp.Integer(-3)
    for formula, points in [
        (lambda t: (b-c)/(t-c), (None, b, c)),
        (lambda t: (t-a)/(t-c), (a, None, c)),
        (lambda t: (t-a)/(b-a), (a, b, None)),
    ]:
        for point, target in zip(points, (0, 1, sp.oo)):
            if point is None:
                value = sp.limit(formula(r), r, sp.oo)
            elif target == sp.oo:
                value = sp.oo if sp.limit(sp.Abs(formula(point + r)), r, 0) == sp.oo else None
            else:
                value = formula(point)
            assert value == target, (point, value, target)


if __name__ == "__main__":
    check_differentiation()
    check_series_and_exp()
    check_branches()
    check_harmonic_and_mobius()
    check_remaining_claims()
    print("M3-1: 本文の恒等式・反例・例題と、演習 A1〜A4・B1〜B3・C1・C2 の一部の計算の検算に合格")
