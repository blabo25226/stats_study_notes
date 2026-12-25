"""第10章の本文と解答の数値・恒等式・有限の反例の検算。不一致なら非0で終了する。"""
import cmath
import math
from fractions import Fraction as F

import numpy as np
from scipy.integrate import quad
from scipy.special import gamma

pi = math.pi
N_CHECK = 0


def close(a, b, tol=1e-8, msg=""):
    global N_CHECK
    N_CHECK += 1
    assert abs(a - b) <= tol, f"{msg}: {a} vs {b}"


def cquad(f, a, b, **kw):
    kw.setdefault("limit", 400)
    return quad(lambda x: f(x).real, a, b, **kw)[0] + 1j * quad(lambda x: f(x).imag, a, b, **kw)[0]


def ell(z, K=4000):
    s, p = 0, 1
    for k in range(1, K):
        p *= z
        s += p / k
    return s


# 補題: e^{l(z)} = 1/(1-z)、二項級数
for z in [0.5, -0.7, 0.6j, 0.4 - 0.5j]:
    close(cmath.exp(ell(z)), 1 / (1 - z), msg="ell")
    for r in [0.5, 2.0, 3.7]:
        c, s, p = 1.0, 0, 1
        for k in range(600):
            s += c * p
            c *= (r + k) / (k + 1)
            p *= z
        close(s, cmath.exp(r * ell(z)), msg="binom")

# 連続な対数（Po(5)）: 位相を連続につなぐと 5(e^{iu}-1)
u = np.linspace(0, 2 * pi, 20001)
phi = np.exp(5 * (np.exp(1j * u) - 1))
cont = np.log(np.abs(phi)) + 1j * np.unwrap(np.angle(phi))
close(np.max(np.abs(cont - 5 * (np.exp(1j * u) - 1))), 0, 1e-8, "log")
assert np.max(np.abs(np.angle(phi) - cont.imag)) > 6  # 主値は跳ぶ

# 三角波の反例
k = np.arange(-200000, 200000, dtype=np.int64)
m = 2 * k + 1
wa = 4 / (pi ** 2 * m ** 2)
wb = 2 / (pi ** 2 * m ** 2)
close(wa.sum(), 1, 1e-5, "massA")
close(0.5 + wb.sum(), 1, 1e-5, "massB")
for t in [0.0, 0.3, 1.0, 1.5, 2.0, 2.7, 3.5]:
    a = np.sum(wa * np.cos(m * pi * t / 2))
    b = 0.5 + np.sum(wb * np.cos(m * pi * t))
    close(abs(a), b, 1e-5, "|phiA|=phiB")
    if t <= 2:
        close(a, 1 - t, 1e-5, "phiA")

# ガンマ分布の特性関数
for a, beta, t in [(0.5, 1.0, 2.0), (3.5, 2.0, 7.0), (1.0, 2.0, -3.0)]:
    f = lambda x: beta ** a * x ** (a - 1) * math.exp(-beta * x) / math.gamma(a) * cmath.exp(1j * t * x)
    val = cquad(f, 0, 1) + cquad(f, 1, 60)
    L = -0.5 * math.log(1 + t * t / beta ** 2) + 1j * math.atan(t / beta)
    close(val, cmath.exp(a * L), 1e-6, "gamma cf")

# 負の二項 = 対数分布の複合ポアソン（漸化式）、例題10.1
def recursion(lam_f, p0, K):
    p = [p0]
    for k_ in range(1, K + 1):
        p.append(sum(j * lam_f(j) * p[k_ - j] for j in range(1, k_ + 1)) / k_)
    return p


r, p = 2, 1 / 3
q = 1 - p
rec = recursion(lambda j: r * q ** j / j, p ** r, 12)
for n in range(13):
    close(rec[n], math.comb(n + r - 1, n) * p ** r * q ** n, 1e-12, "NB")
lam = -r * math.log(p)
close(lam, 2.1972, 1e-4)
close(q / math.log(3), 0.6068, 1e-4)
close(q / (p * math.log(3)), 1.8205, 1e-4)
close(lam * q / (p * math.log(3)), 4, 1e-12)
close(math.exp(-lam), 1 / 9, 1e-12)

# 幾何バーストとは一致しない（比 P(Y=2)/P(Y=1) と P(Y=3)/P(Y=2)）
# 対数分布 q^k/(k l(q)) の比は q/2, 2q/3（l(q) は約分で消える）。幾何分布なら2つの比は等しい
q_ = F(2, 3)
logw = {k_: q_ ** k_ / k_ for k_ in (1, 2, 3)}
r21, r32 = logw[2] / logw[1], logw[3] / logw[2]
assert r21 == q_ / 2 and r32 == 2 * q_ / 3 and r21 != r32
for th, s in [(0.3, 0.4), (0.7, -0.2)]:
    close((1 - th) / (1 - th * s) - 1, th * ((1 - th) * s / (1 - th * s) - 1), 1e-12, "geom0")

# レヴィ測度：ガンマ、コーシー、ポアソン、負の二項
for a, beta, t in [(2.0, 1.5, 4.0), (0.3, 1.0, -2.0)]:
    g = cquad(lambda x: (cmath.exp(1j * t * x) - 1) * a * math.exp(-beta * x) / x, 1e-12, 60)
    close(g, a * (-0.5 * math.log(1 + t * t / beta ** 2) + 1j * math.atan(t / beta)), 1e-6, "gamma levy")
    close(quad(lambda x: a * math.exp(-beta * x), 0, 1)[0], a * (1 - math.exp(-beta)) / beta)
for t in [0.5, 2.0]:
    near = quad(lambda x: (1 - math.cos(t * x)) / x ** 2, 1e-9, 1)[0]
    tail = 1.0 - quad(lambda x: x ** -2, 1, np.inf, weight=None)[0] * 0  # int_1^inf x^-2 = 1
    osc = quad(lambda x: x ** -2, 1, np.inf, weight="cos", wvar=t)[0]
    close(-2 / pi * (near + tail - osc), -t, 1e-6, "cauchy")

# K_alpha
for al in [0.5, 0.8, 1.0, 1.5, 1.9]:
    near = quad(lambda y: 2 * math.sin(y / 2) ** 2 * y ** (-1 - al), 0, 1)[0]
    far = 1 / al - quad(lambda y: y ** (-1 - al), 1, np.inf, weight="cos", wvar=1.0)[0]
    closed = pi / (2 * math.gamma(1 + al) * math.sin(pi * al / 2))
    close(near + far, closed, 1e-6, "K")
    close(gamma(al / 2) * gamma(1 - al / 2) / (2 * gamma(1 + al)), closed)
close(pi / (2 * gamma(1.5) * math.sin(pi / 4)), math.sqrt(2 * pi))
close(pi / (2 * gamma(2.5) * math.sin(3 * pi / 4)), 2 * math.sqrt(2 * pi) / 3)
close(1.5 * pi / (2 * gamma(2.5) * math.sin(3 * pi / 4)), math.sqrt(2 * pi))

# 安定分布の密度 p(0)
for al, c in [(0.8, 1.0), (1.5, 2.0), (2.0, 0.5)]:
    v = quad(lambda t: math.exp(-c * t ** al), 0, np.inf)[0] / pi
    close(v, math.gamma(1 + 1 / al) / (pi * c ** (1 / al)), 1e-8, "p0")

# 対称パレート: (1-phi(u))/u^alpha -> alpha K_alpha
for al in [1.0, 1.5]:
    K = pi / (2 * math.gamma(1 + al) * math.sin(pi * al / 2))
    s = 1e-6
    head = quad(lambda y: 2 * math.sin(y / 2) ** 2 * y ** (-1 - al), 0, s)[0]
    close(al * (K - head) / (al * K), 1, 2e-3 if al == 1.5 else 1e-5, "pareto")

# 切り落とし、演習 A2
jumps = {1: F(1, 2), -1: F(1, 4), 2: F(1, 4)}
nu = {x: 3 * w for x, w in jumps.items()}
b = sum(x * w for x, w in nu.items() if abs(x) <= 1)
bh = sum(F(x, 1 + x * x) * w for x, w in nu.items())
assert b == F(3, 4) and bh == F(27, 40)
assert sum(x * w for x, w in nu.items()) == F(9, 4)
assert sum(x * x * w for x, w in nu.items()) == F(21, 4)

# 演習 A3
for al, n in [(2, 100), (1.5, 1000), (4 / 3, 10000)]:
    assert n ** (1 / al - 1) <= 0.1 + 1e-12 < (n - 1) ** (1 / al - 1)
close(2 * 16 ** 0.5, 8)

# 例題10.1(1) の丸めた値の割り算、(2) 4乗根 NB(1/2, 1/3) の母関数の4乗
close(round(2 / (3 * 1.0986), 4), 0.6068, 1e-12)
for s in [0.0, 0.4, 0.9]:
    g4 = (F(1, 3) / (1 - F(2, 3) * F(int(10 * s), 10))) ** F(1, 2)
    close(math.exp(2 * math.log(3) / 4 * (math.log(1 - 2 / 3 * s) / math.log(1 / 3) - 1)), float(g4), 1e-12, "NB burst/4")

# 例題10.2(2): 尺度 pi/2 のコーシーで P(|X|>pi/2)=1/2。(3): 8倍で n^{-1/3} は半分、有限分散は4倍
close(1 - 2 / pi * math.atan((pi / 2) / (pi / 2)), 0.5)
close(8 ** (-1 / 3), 0.5)
close(4 ** (-1 / 2), 0.5)

# 演習10.7(B4) の極限（指数の値を大きい lambda で）
lam_big = 1e8
for t in [0.5, -2.0]:
    close(lam_big * (math.exp(-abs(t) / lam_big) - 1), -abs(t), 1e-6, "B4(2)")
    v = t / math.sqrt(lam_big)
    # 例: Y は平均1の指数分布（m=1, E[Y^2]=2）
    val = lam_big * (1j * v / (1 - 1j * v)) - 1j * t * math.sqrt(lam_big)
    close(val, -(2 / 2) * t * t, 1e-2, "B4(1)")

# 命題10.23 の積分表示（正規 alpha=2,c=1/2 と コーシー alpha=1,c=1 の既知のモーメントと比較）
for al, c, rr, exact in [
    (2.0, 0.5, 0.5, 2 ** 0.25 * math.gamma(0.75) / math.sqrt(pi)),
    (2.0, 0.5, 1.5, 2 ** 0.75 * math.gamma(1.25) / math.sqrt(pi)),
    (1.0, 1.0, 0.5, 1 / math.cos(pi / 4)),
]:
    Kr = pi / (2 * math.gamma(1 + rr) * math.sin(pi * rr / 2))
    f = lambda t: -math.expm1(-c * t ** al) / t ** (1 + rr)
    integral = quad(f, 0, 1)[0] + quad(f, 1, np.inf)[0]
    close(2 * integral / (2 * Kr), exact, 1e-6, "moment rep")

# 反例: 片側パレート x^{-3/2} の平均は 3
close(quad(lambda x: 1.5 * x ** -1.5, 1, np.inf)[0], 3, 1e-6)

# 演習 B1: 混合ポアソン = NB
r_, beta = 2.5, 1.5
p_ = beta / (beta + 1)
for s in [0.0, 0.4, 0.9]:
    v = quad(lambda x: beta ** r_ * x ** (r_ - 1) * math.exp(-(beta + 1 - s) * x) / math.gamma(r_), 0, np.inf)[0]
    close(v, (p_ / (1 - (1 - p_) * s)) ** r_, 1e-8, "mix")
close(r_ * (1 - p_) / p_, r_ / beta)
close(r_ * (1 - p_) / p_ ** 2, r_ / beta + r_ / beta ** 2)

# 演習 B3: ガンマの平均・分散
a, beta = 1.7, 0.8
close(a * (1 - math.exp(-beta)) / beta + quad(lambda x: a * math.exp(-beta * x), 1, np.inf)[0], a / beta)
close(quad(lambda x: a * x * math.exp(-beta * x), 0, np.inf)[0], a / beta ** 2)

# 演習 C1(2)
assert F(4, 10) ** 2 / (2 * F(4, 10)) == F(2, 10) > F(1, 10)

# 演習 C3
th, lam = F(1, 3), 2
fj = lambda j: (1 - th) * th ** (j - 1)
cp = [F(1)]  # p_k * e^lambda
for n in range(1, 4):
    cp.append(F(lam, n) * sum(j * fj(j) * cp[n - j] for j in range(1, n + 1)))
assert cp[1] == F(4, 3) and cp[2] == F(4, 3)
close(math.exp(-2), 0.1353, 5e-5)
close(float(cp[1]) * 0.1353, 0.1804, 5e-5)
EY = sum(j * fj(j) for j in range(1, 80))
EY2 = sum(j * j * fj(j) for j in range(1, 80))
close(float(lam * EY), 3, 1e-12)
close(float(lam * EY2), 6, 1e-12)
assert [F(math.comb(n + 2, n), 8 * 2 ** n) for n in range(3)] == [F(1, 8), F(3, 16), F(3, 16)]

# 演習 C2 の不等式
rng = np.random.default_rng(1)
x = rng.uniform(-50, 50, 100000)
assert np.all(1 - np.cos(2 * x) <= 4 * (1 - np.cos(x)) + 1e-12)

print(f"check_ch10: OK ({N_CHECK} close() checks + exact asserts)")
