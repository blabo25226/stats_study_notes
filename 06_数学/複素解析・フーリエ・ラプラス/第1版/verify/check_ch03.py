"""第3章の係数、反例、実積分、演習を記号計算と数値積分で検算する。"""
import mpmath as mp
import sympy as sp

mp.mp.dps = 30
z, x = sp.symbols("z x")
i, pi = sp.I, sp.pi


def exact(actual, expected):
    assert sp.simplify(actual - expected) == 0, (actual, expected)


def close(actual, expected, tol="1e-21"):
    assert abs(actual - expected) < mp.mpf(tol), (actual, expected, tol)


def arc(f, r, start, end, center=0):
    def integrand(theta):
        w = r * mp.exp(mp.j * theta)
        return f(center + w) * mp.j * w

    return mp.quad(integrand, [start, end])


# ローラン係数、分母を外したときの極、円周積分。
for pole in (1, 2):
    exact(sp.residue(1 / (z - pole), z, 0), 0)
    a = sp.symbols("a")
    exact(sp.residue((1 / a**2) / (1 / a - pole), a, 0), 1)
exact(sp.residue(1 / (z * (z - 1)), z, 0), -1)
exact(sp.residue(1 / (z * (z - 1)), z, 1), 1)
exact(sp.residue((sp.exp(z) - 1) / z, z, 0), 0)
exact(sp.residue(sp.cos(z) / z**3, z, 0), -sp.Rational(1, 2))
exact(sp.series(sp.exp(x), x, 0, 5).removeO().coeff(x, 1), 1)
close(arc(lambda w: mp.exp(1/w) + 2/(w-2), 1, 0, 2*mp.pi),
      2*mp.pi*mp.j)
close(arc(lambda w: mp.exp(1/w) + 2/(w-2), 1, 0, 4*mp.pi)
      + arc(lambda w: mp.exp(1/w) + 2/(w-2), mp.mpf("0.5"), 0, -2*mp.pi, 2), 0)
exact(sp.residue(sp.exp(1 / z) + 2 / (z - 2), z, 2), 2)
exact(sp.residue((1 + z) / z**2, z, 0), 1)
exact(sp.residue(z**-2, z, 0), 0)
for rho in (mp.mpf("1.25"), mp.mpf("1.75")):
    close(arc(mp.conj, rho, 0, 2 * mp.pi) / (2 * mp.pi * mp.j), rho**2)
close(arc(lambda w: 1 / w, 1, 0, 2 * mp.pi), 2j * mp.pi)
close(arc(lambda w: (1 + w) / w**2, 2, 0, -4 * mp.pi), -4j * mp.pi)
close(arc(lambda w: 1 / w**2, mp.mpf("0.1"), mp.pi, 0), -20)
close(arc(lambda w: 1 / w, mp.mpf("0.1"), mp.pi, 0), -mp.j * mp.pi)
close(arc(lambda w: mp.exp(-mp.j*w) * mp.exp(mp.j*w)/w, 3, 0, mp.pi), mp.j*mp.pi)
close(arc(lambda w: mp.exp(mp.j*w)*mp.exp(-mp.j*w), 3, 0, mp.pi), -6)
for n in (1, 3, 10):
    w = 1 / (mp.log(2) + 2 * n * mp.pi * mp.j)
    close(mp.exp(1 / w), 2)
    assert mp.exp(-n) > 0
exact(sp.limit(sp.log(x)/(x**2-1), x, 1), sp.Rational(1, 2))
exact(sp.limit(sp.sin(z)/z, z, 0), 1)
assert sp.limit((1 + x) / x, x, 0, dir="+") == sp.oo
eps = sp.symbols("eps", positive=True)
exact((1 - eps) + (1 - eps) + sp.log(eps) - sp.log(eps), 2 - 2 * eps)
assert sp.limit(sp.log(x), x, 0, dir="+") == -sp.oo
assert sp.limit(sp.Rational(1, 2) * sp.log(1+x**2), x, sp.oo) == sp.oo
exact(sp.log(eps) - sp.log(2*eps), -sp.log(2))

# 有理型、単位円型、コーシー分布。
for power, expected in ((1, mp.pi), (2, mp.pi / 2)):
    close(mp.quad(lambda u: (1 + u**2) ** -power, [-mp.inf, 0, mp.inf]), expected)
exact(sp.residue(1 / (1 + z**2), z, i), 1/(2*i))
exact(sp.residue(1 / (1 + z**2)**2, z, i), 1/(4*i))
for b in (mp.mpf("1.25"), 2, 3):
    assert 0 < b - mp.sqrt(b*b-1) < 1
    close(mp.quad(lambda th: 1 / (b + mp.cos(th)), [0, mp.pi, 2*mp.pi]),
          2 * mp.pi / mp.sqrt(b*b-1))
for xi in (mp.mpf("-2"), mp.mpf("0.5")):
    q = mp.quadosc(lambda u: mp.cos(xi*u)/(1+u*u), [0, mp.inf], omega=abs(xi))
    close(2*q/mp.pi, mp.exp(-abs(xi)))
    close(2 * mp.quadosc(lambda u: mp.sin(xi*u)/u, [0, mp.inf], omega=abs(xi)),
          mp.pi * mp.sign(xi))
left_bound = mp.pi * mp.exp(2) / (12 - 3)
assert abs(arc(lambda w: mp.exp(w)/(w+1), 12, mp.pi/2, 3*mp.pi/2, 2)) <= left_bound

# 鍵穴型は端点の数値誤差を避けるため x=e^t で積分する。
for alpha in map(mp.mpf, ("0.25", "0.5", "0.75")):
    beta = mp.pi * alpha
    for order in (1, 2):
        integral = mp.quad(lambda t: mp.exp(alpha*t)/(1+mp.exp(t))**order,
                           [-mp.inf, 0, mp.inf])
        expected = mp.pi/mp.sin(beta) * (1 if order == 1 else 1-alpha)
        close(integral, expected)
    close(2*mp.pi*mp.j*mp.exp(mp.j*(beta-mp.pi))/(1-mp.exp(2j*beta)),
          mp.pi/mp.sin(beta))
assert sp.limit(1 / (1+x), x, 0, dir="+") == 1
assert sp.limit(x / (1+x), x, sp.oo) == 1
close(arc(lambda w: 1/(w*(1+w)), mp.mpf("0.1"), 2*mp.pi, 0), -2*mp.pi*mp.j)
close(arc(lambda w: 1/(1+w), 10, 0, 2*mp.pi), 2*mp.pi*mp.j)
for k in (1, 2):
    exact(sp.integrate((-sp.log(x)) * x**(2*k), (x, 0, 1)), sp.Rational(1, (2*k+1)**2))
    exact(sp.integrate(sp.log(x) * x**(-2*k-2), (x, 1, sp.oo)), sp.Rational(1, (2*k+1)**2))
    exact(sp.integrate(sp.log(x) * x**(2*k), (x, 0, 1)), -sp.Rational(1, (2*k+1)**2))
close(mp.quad(lambda t: t/(2*mp.sinh(t)) if t else mp.mpf("0.5"),
              [-mp.inf, 0, mp.inf]), mp.pi**2/4)
exact(2 * (sp.zeta(2) - sp.zeta(2) / 4), pi**2/4)
exact((-i*pi)*(-i*pi/2), -pi**2/2)
close(mp.quad(lambda t: t/(2*mp.cosh(t)), [-mp.inf, 0, mp.inf]), 0)
close(mp.quad(lambda t: t/(2*mp.cosh(t)), [0, mp.inf]), mp.catalan)
exact((i*pi/2)/(2*i), pi/4)
exact(sp.diff(sp.log((x-1)/(x+1))/2, x), 1/(x**2-1))

# クラマース・クローニッヒの二式、正負規約、因果性と減衰の反例。
for order in (1, 2):
    for omega in map(mp.mpf, ("0", "0.5", "1.25")):
        def chi(v):
            return 1/(1-mp.j*v)**order

        def paired(s):
            return (chi(omega+s)-chi(omega-s))/s

        close(mp.quad(paired, [mp.mpf("1e-25"), 1, mp.inf]), mp.j*mp.pi*chi(omega))
        close(mp.quad(lambda t: t**(order-1)*mp.exp((-1+mp.j*omega)*t),
                      [0, mp.inf]), chi(omega))
        close(chi(-omega), mp.conj(chi(omega)))

exact(sp.simplify((1 / (1 - i*x) + 1 / (1 + i*x)) / 2), 1/(1+x*x))
exact(sp.integrate(2/(1+x*x)**2, (x, -sp.oo, sp.oo)), pi)
close(mp.quad(lambda u: 1/(1+u*u), [-mp.inf, 0, mp.inf])/mp.pi, 1)
shifted_response_at_zero = 1 + (1/(1-mp.j*0)).real
dispersion_rhs_at_zero = mp.quad(lambda u: 1/(1+u*u), [-mp.inf, 0, mp.inf])/mp.pi
close(shifted_response_at_zero - dispersion_rhs_at_zero, 1)

for v in (1, 2, 4):
    close(mp.exp(-1/mp.mpf(v)**2), mp.exp(1/(mp.j*v)**2))
    assert mp.exp(1/(mp.mpf(1)/v)**2) > 1 > mp.exp(-v*v)
for radius, coefficient in ((mp.mpf("0.5"), -1), (2, 0)):
    close(arc(lambda w: 1/(w*(w-1)), radius, 0, 2*mp.pi),
          2*mp.pi*mp.j*coefficient)
close(arc(lambda w: 1/w + 1/w**2, 1, 0, 2*mp.pi)
      + arc(lambda w: 1/w + 1/w**2, 1, 2*mp.pi, 0), 0)
close(arc(lambda w: 1/w, mp.mpf("0.5"), 0, 2*mp.pi, 2), 0)
close(arc(lambda w: 1/mp.sin(mp.pi*w), mp.mpf("0.5"), 0, 2*mp.pi), 2j)
close(arc(lambda w: mp.exp(-w*w), 2, 0, mp.pi),
      -mp.quad(lambda u: mp.exp(-u*u), [-2, 2]))
for a in (mp.mpf("0.5"), 2):
    k = mp.quadosc(lambda u: mp.sin(a*u)*u/(1+u*u), [0, mp.inf], omega=a)
    close(2*k, mp.pi*mp.exp(-a))
assert sp.limit((x**(-sp.Rational(1, 2))-1)/(1-x), x, 1) == sp.Rational(1, 2)


exact(sp.residue(sp.exp(z)/(z+1), z, -1), sp.exp(-1))
for t_rate in (mp.mpf("0.5"), 1):
    close(mp.quad(lambda u: mp.exp(-3*u)*mp.exp(-mp.j*t_rate*u), [0, mp.inf]),
          1/(3+mp.j*t_rate))
    integrand = lambda u: 2*mp.re(mp.exp(mp.j*t_rate*u)/(3+mp.j*u))
    close(mp.exp(2*t_rate)*mp.quadosc(integrand, [0, mp.inf], omega=t_rate)/(2*mp.pi),
          mp.exp(-t_rate))

# 複素三角関数の定義と 1/sin(pi z) の留数。
exact(sp.series((sp.exp(i*z)-sp.exp(-i*z))/(2*i), z, 0, 8).removeO(), z - z**3/6 + z**5/120 - z**7/5040)
exact(sp.residue(1/sp.sin(sp.pi*z), z, 0), 1/pi)

# 下に閉じる場合: K(-a) = -K(a)。
exact(sp.residue(sp.exp(-2*i*z)*z/(1+z**2), z, -i), sp.exp(-2)/2)

# パーセバル: g=±1 の複素フーリエ係数。
for k in (-3, -1, 1, 2, 5):
    ck = (mp.quad(lambda u: mp.exp(-mp.j*k*u), [0, mp.pi])
          - mp.quad(lambda u: mp.exp(-mp.j*k*u), [-mp.pi, 0])) / (2*mp.pi)
    close(ck, (1-(-1)**k)/(mp.pi*mp.j*k))

# 演習3.5: 中心1の二つの円環。
for radius, coefficient in ((1, mp.mpf("-0.5")), (3, 0)):
    close(arc(lambda w: 1/((w-1)*(w-3)), radius, 0, 2*mp.pi, 1),
          2*mp.pi*mp.j*coefficient)
for w, series in ((mp.mpf("0.5"), lambda w: -mp.nsum(lambda n: w**(n-1)/mp.mpf(2)**(n+1), [0, mp.inf])),
                  (mp.mpf(5), lambda w: mp.nsum(lambda n: mp.mpf(2)**n/w**(n+2), [0, mp.inf]))):
    close(series(w), 1/(w*(w-2)))

# 演習3.10: 左半円の上界と、留数の和 cos t。
def f310(s, t):
    return mp.exp(s*t)*s/(s*s+1)

c_shift = mp.mpf("0.7")
for t_value in (mp.mpf("0.5"), 2):
    for radius in (8, 20):
        left = arc(lambda s: f310(s, t_value), radius, mp.pi/2, 3*mp.pi/2, c_shift)
        m_r = (radius+c_shift)/((radius-c_shift)**2-1)
        assert abs(left) <= mp.pi*mp.exp(c_shift*t_value)*m_r/t_value
        segment = mp.quad(lambda y: f310(c_shift+mp.j*y, t_value)*mp.j,
                          mp.linspace(-radius, radius, 17))
        close((segment+left)/(2*mp.pi*mp.j), mp.cos(t_value))

print("PASS: Laurent coefficients, counterexamples, contour identities, real integrals, exercises, KK")

