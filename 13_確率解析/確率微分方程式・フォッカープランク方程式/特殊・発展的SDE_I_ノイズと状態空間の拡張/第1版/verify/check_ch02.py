"""第2章の数値・恒等式・有限の反例の検算。不一致なら AssertionError で非0終了する。乱数は使わない（道の例は固定値）。"""
import cmath
import math

import numpy as np
from scipy.integrate import quad
from scipy.special import digamma, gamma, gammainc
from scipy.stats import poisson

# ---- 定理2.2: 有限回の跳びの伊藤の公式（Y=有界変動の滑らかな道、f=x^3、跳びは固定値） ----
taus, xis = [0.3, 0.7, 1.1], [1.5, -2.0, 0.4]
Y, dY = lambda s: math.sin(2 * s), lambda s: 2 * math.cos(2 * s)
J = lambda s: sum(x for t, x in zip(taus, xis) if t <= s)
X = lambda s: Y(s) + J(s)
f, df = lambda x: x ** 3, lambda x: 3 * x ** 2
T = 1.5
edges = [0.0] + taus + [T]
cont = sum(quad(lambda s, c=J(a): df(Y(s) + c) * dY(s), a, b)[0] for a, b in zip(edges[:-1], edges[1:]))
jumps = sum(f(X(t)) - f(X(t) - x) for t, x in zip(taus, xis))
assert abs(f(X(T)) - f(X(0)) - cont - jumps) < 1e-9

# ---- 定理2.3 の形と、[X]^c を [X] に替えた誤り ----
for n in range(1, 6):
    good = math.exp(n) * (2 * math.exp(-1)) ** n
    assert abs(good - 2 ** n) < 1e-9
    bad = math.exp(n - n / 2) * (2 * math.exp(-1)) ** n
    assert abs(bad - math.exp(-n / 2) * 2 ** n) < 1e-9 and abs(bad - 2 ** n) > 0.1

# ---- 例2.2 の2次モーメント: X=sigma W + 複合ポアソン（B=2 or -1） ----
lam, t, sig = 1.7, 2.3, 0.8
EB, EB2 = 0.5 * 2 + 0.5 * (-1), 0.5 * 4 + 0.5
m2 = 0.0
for n in range(60):
    pn = poisson.pmf(n, lam * t)
    m2 += pn * (n * (EB2 - EB ** 2) + (n * EB) ** 2)
assert abs(m2 + sig ** 2 * t - (sig ** 2 * t + lam * t * EB2 + (lam * EB * t) ** 2)) < 1e-9

# ---- ガンマ過程の指数と PR2 補題10.6 ----
kappa, beta, u = 1.3, 0.7, 2.1
re = quad(lambda z: (math.cos(u * z) - 1) / z * math.exp(-beta * z), 0, 80, limit=500)[0]
im = quad(lambda z: math.sin(u * z) / z * math.exp(-beta * z), 0, 80, limit=500)[0]
assert abs(kappa * re - kappa * (-0.5 * math.log(1 + u ** 2 / beta ** 2))) < 1e-7
assert abs(kappa * im - kappa * math.atan(u / beta)) < 1e-7

# ---- alpha=1: c_1=1/pi ----
val = quad(lambda y: (1 - math.cos(y)) / y ** 2, 0, 50, limit=500)[0] + 1 / 50
tail_cos = quad(lambda y: 1 / y ** 2, 50, np.inf, weight="cos", wvar=1.0)[0]
assert abs((val - tail_cos) - math.pi / 2) < 1e-6
assert abs(2 * (1 / math.pi) * (math.pi / 2) - 1) < 1e-15

# ---- 命題2.14（ハザード）: 級数表示、漸近、図の値 ----
x = 5.0
for s in [0.5, 3.0, 12.0]:
    R, term = 1.0, 1.0
    for k in range(1, 200):
        term *= x / (s + k)
        R += term
    assert abs(x ** s * math.exp(-x) / gamma(s + 1) * R - gammainc(s, x)) < 1e-12


def haz(tt, d=1e-5):
    return -(math.log(gammainc(tt + d, x)) - math.log(gammainc(tt - d, x))) / (2 * d)


diff = [abs(haz(tt) - (digamma(tt + 1) - math.log(x))) for tt in [10, 20, 40, 80]]
assert all(a > b for a, b in zip(diff, diff[1:])) and diff[-1] < 0.002
for tt, v in [(0.5, 0.0059), (10, 0.8028), (30, 1.8144)]:
    assert abs(haz(tt) - v) < 5e-4
for tt, v in [(4, -0.1033), (30, 1.8083)]:
    assert abs(digamma(tt + 1) - math.log(x) - v) < 5e-5

# ---- 演習A2 ----
e2 = 0.1353
assert abs(math.exp(-2) - e2) < 5e-5
assert round(1 - e2, 4) == 0.8647 and round(1 - 3 * e2, 4) == 0.5941 and round(0.5941 / 0.8647, 3) == 0.687
assert abs((1 - 3 * math.exp(-2)) - gammainc(2, 2)) < 1e-12

# ---- 演習A1, A3 ----
assert 3 * (2 / 3 - 2 / 3) == 0 and abs(3 * (4 / 3 + 2 / 3) - 6) < 1e-12
lam, t, mu = 2.0, 1.4, 0.3
EZ = sum(poisson.pmf(n, lam * t) * (0.75 ** n) for n in range(80)) * math.exp(mu * t)
assert abs(EZ - math.exp((mu - lam / 4) * t)) < 1e-12
P0 = 1 - sum(poisson.pmf(n, lam * t) * 0.5 ** n for n in range(80))
assert abs(P0 - (1 - math.exp(-lam * t / 2))) < 1e-12

# ---- 反例2.12 と演習B1: int N_- dM, int N dM のモーメント ----
lam, t = 2.0, 3.0
EI = EI2 = EIM = 0.0
for n in range(80):
    pn = poisson.pmf(n, lam * t)
    # S=sum(t-T_i): T_i は一様。S の平均 n t/2、分散 n t^2/12
    ES, ES2 = n * t / 2, n * t ** 2 / 12 + (n * t / 2) ** 2
    a = n * (n - 1) / 2
    EI += pn * (a - lam * ES)
    EI2 += pn * (a * a - 2 * a * lam * ES + lam ** 2 * ES2)
    EIM += pn * (a - lam * ES) * (n - lam * t)
assert abs(EI) < 1e-9
assert abs(EI2 - (lam ** 2 * t ** 2 / 2 + lam ** 3 * t ** 3 / 3)) < 1e-8
assert abs(EIM - lam ** 2 * t ** 2 / 2) < 1e-8
assert abs(EI + lam * t - 6) < 1e-9

# ---- 率の取り替え: 積率の評価と反例 ----
lam, T, c = 1.5, 2.0, 3.0
assert abs(sum(poisson.pmf(n, lam * T) * c ** n for n in range(100)) - math.exp((c - 1) * lam * T)) < 1e-6
EL_nonpred = sum(poisson.pmf(n, lam * T) * (2 if n >= 1 else 1) for n in range(60))
assert abs(EL_nonpred - (2 - math.exp(-lam * T))) < 1e-12
# r=0
assert abs(math.exp(lam * T) * poisson.pmf(0, lam * T) - 1) < 1e-12

# ---- 演習C1 ----
T = 1.7
for rho in [0.4, 1.0, 2.5]:
    def inner(s, k, rho=rho):
        return math.exp(-s) * poisson.pmf(k, T - s) * rho ** k * math.exp(-(rho - 1) * (T - s))
    total = math.exp(-T) + sum(quad(inner, 0, T, args=(k,))[0] for k in range(60))
    assert abs(total - 1) < 1e-9
    q1 = quad(inner, 0, T, args=(0,))[0]
    exact = T * math.exp(-T) if rho == 1 else (math.exp(-T) - math.exp(-rho * T)) / (rho - 1)
    assert abs(q1 - exact) < 1e-10

# ---- 命題2.18 の特異性: theta*q が整数でない有理数がある ----
for theta in [0.37, -5.0, 7.0]:
    q = 1 / (2 * abs(theta))
    assert 0 < abs(theta * q) < 1

# ---- 小さい跳び: ガンマ過程の比と歪度の極限、虚部の符号 ----
kappa, beta, t = 1.0, 1.0, 1.0
for eps in [1e-2, 1e-4]:
    k2 = t * kappa * quad(lambda z: z * math.exp(-beta * z), 0, eps)[0]
    k3 = t * kappa * quad(lambda z: z * z * math.exp(-beta * z), 0, eps)[0]
    assert abs(math.sqrt(k2 / t) / eps - math.sqrt(kappa / 2)) < eps
    assert abs(k3 / k2 ** 1.5 - 2 ** 1.5 / (3 * math.sqrt(t * kappa))) < eps
c0 = math.sqrt(0.5)
for u in [0.5, 2.0, 7.0]:
    assert quad(lambda w: (math.sin(u * w / c0) - u * w / c0) / w, 0, 1, limit=300)[0] < 0

# ---- 原子の例: 比がちょうど1になること、sigma/eps -> 0 ----
xn = lambda n: math.exp(-n * n)
sig2 = lambda e: sum(n * xn(n) ** 2 for n in range(1, 30) if xn(n) <= e)
for n in [4, 6, 8]:
    eps_hi = xn(n - 1) * (1 - 1e-9)
    assert math.sqrt(sig2(eps_hi)) / eps_hi < 2 * math.sqrt(n) * xn(n) / xn(n - 1)
    for h in [0.5, 2.0]:
        for eps in [xn(n), (xn(n) + xn(n - 1)) / 2, eps_hi]:
            if h * math.sqrt(n) >= 1:
                assert sig2(min(h * math.sqrt(sig2(eps)), eps)) == sig2(eps)

# ---- 例: 指数分布の大きさのバースト、分解つきのモーメント ----
k, b, tt, u, dlt = 1.3, 0.8, 2.0, 1.7, 0.6
lt = sum(poisson.pmf(n, k * tt) * (1 / (1 + b * u)) ** n for n in range(80))
assert abs(lt - math.exp(-k * tt * b * u / (1 + b * u))) < 1e-12
assert abs(sum(poisson.pmf(n, k * tt) * (n * 2 * b ** 2 - n * b ** 2 + (n * b) ** 2) for n in range(80))
           - (k * tt * b) ** 2 - 2 * k * b ** 2 * tt) < 1e-9
from scipy.integrate import solve_ivp
sol = solve_ivp(lambda s, y: [-dlt * y[0] + k * b, -2 * dlt * y[1] + 2 * k * b * y[0] + 2 * k * b ** 2], (0, 60), [3.0, 9.0], rtol=1e-10, atol=1e-12)
m1, m2 = sol.y[:, -1]
assert abs(m1 - k * b / dlt) < 1e-7 and abs(m2 - m1 ** 2 - k * b ** 2 / dlt) < 1e-6

# ---- 例: 対称安定型の小さい跳び（絶対値の和と分散） ----
al, cc, eps = 1.5, 0.7, 1e-3
a1 = 2 * cc * quad(lambda z: z ** (-al), eps, 1)[0]
a2 = 2 * cc * quad(lambda z: z ** (1 - al), eps, 1)[0]
assert abs(a1 - 2 * cc / (al - 1) * (eps ** (1 - al) - 1)) < 1e-6
assert abs(a2 - 2 * cc / (2 - al) * (1 - eps ** (2 - al))) < 1e-8

# ---- 指数型の過程: 跳び1回で e^L = E(X) の因子が合う ----
for dL in [-2.0, 0.5]:
    dX = math.exp(dL) - 1
    assert abs((1 + dX) - math.exp(dL)) < 1e-15 and dX > -1

# ---- カルバック・ライブラー: r log r - r + 1 >= 0 ----
rs = np.linspace(0.01, 8, 1000)
assert (rs * np.log(rs) - rs + 1 >= -1e-15).all()

# ---- 例題2: 二次変分と尤度比 ----
assert 2 ** 2 + 1 + 1 == 6
assert 4 * 0.5 * (4 + 4 + 1 + 1) / 4 == 5 and 4 * 1 * 1 == 4
assert abs(math.exp(-3) - 0.0498) < 5e-5 and round(32 * 0.0498, 2) == 1.59
lam, r, T = 1.3, 2.2, 1.5
el2 = sum(poisson.pmf(n, lam * T) * r ** (2 * n) for n in range(120)) * math.exp(-2 * (r - 1) * lam * T)
assert abs(el2 - math.exp(lam * T * (r - 1) ** 2)) / el2 < 1e-9

# ---- ガンマ過程の切り捨てた分散 ----
v = quad(lambda z: z * math.exp(-z), 0, 0.01)[0]
assert abs(v - 5e-5) < 1e-6

# ---- 指数マルチンゲールの kappa と、有限回の跳びのハザード ----
th, b, k, tt = 0.7, 0.8, 1.3, 2.0
val = sum(poisson.pmf(n, k * tt) * (1 / (1 - b * th)) ** n for n in range(150))
assert abs(val - math.exp(tt * k * b * th / (1 - b * th))) / val < 1e-9
a_, kk = 3.0, 1.4
from scipy.stats import gamma as gdist
Q = [float(poisson.sf(j - 1, a_)) for j in range(400)]
assert all(Q[j + 1] <= a_ / (j + 1) * Q[j] * (1 + 1e-9) for j in range(30))


def g(y, shift=0):
    term, tot = 1.0, 0.0
    for j in range(300):
        tot += Q[j + shift] * term
        term *= y / (j + 1)
    return tot


for t0 in [0.5, 3.0]:
    S_direct = sum(poisson.pmf(m, a_) * gdist.sf(t0, m + 1, scale=1 / kk) for m in range(80))
    assert abs(math.exp(-kk * t0) * g(kk * t0) - S_direct) < 1e-12
hz = [kk - kk * g(kk * t0, 1) / g(kk * t0) for t0 in [5, 20, 80]]
assert hz[0] < hz[1] < hz[2] < kk and kk - hz[2] < 0.25

# stationary example: integral identity for log characteristic function of the burst model
from scipy.integrate import quad
kk_, be, de = 2.0, 0.7, 1.3
for u_, t_ in [(0.5, 1.0), (-2.0, 3.0), (4.0, 0.4)]:
    f = lambda r: kk_ * (1 / (1 - 1j * be * u_ * math.exp(-de * r)) - 1)
    num = quad(lambda r: f(r).real, 0, t_)[0] + 1j * quad(lambda r: f(r).imag, 0, t_)[0]
    closed = kk_ / de * (cmath.log(1 - 1j * be * u_ * math.exp(-de * t_)) - cmath.log(1 - 1j * be * u_))
    assert abs(num - closed) < 1e-10

# moment equations of the burst model: variance integral and the numerical example
for t_ in [0.3, 2.0]:
    num = quad(lambda s_: math.exp(-2 * de * (t_ - s_)), 0, t_)[0] * kk_ * 2 * be ** 2
    assert abs(num - kk_ * be ** 2 / de * (1 - math.exp(-2 * de * t_))) < 1e-10
d_, b_ = math.log(2), 12 / 6
k_ = d_ * 6 / b_
assert abs(k_ * b_ / d_ - 6) < 1e-12 and abs(k_ * b_ ** 2 / d_ - 12) < 1e-12 and round(k_, 2) == 2.08

# ---- 演習A5: int s dM の2乗平均と E[I]_1（率2） ----
assert abs(quad(lambda s: s ** 2 * 2, 0, 1)[0] - 2 / 3) < 1e-12
# ---- 演習B5: B の裾 x^{-alpha}（x>=1）の p 次モーメント = alpha/(alpha-p) ----
al, pp = 1.4, 0.9
assert abs(1 + pp * quad(lambda x: x ** (pp - 1 - al), 1, np.inf)[0] - al / (al - pp)) < 1e-8
# ---- 演習C3: ガンマ過程の sigma(eps)^2、比の極限、sigma(1) ----
kc, bc = 1.0, 1.0
sig2 = lambda e: kc / bc ** 2 * (-math.expm1(-bc * e) - bc * e * math.exp(-bc * e))
assert abs(sig2(1.0) - quad(lambda z: kc * z * math.exp(-bc * z), 0, 1)[0]) < 1e-12
assert abs(math.sqrt(sig2(1.0)) - 0.514) < 5e-4
c0 = math.sqrt(kc / 2)
for h in [0.5, 3.0]:
    e = 1e-4
    ratio = math.sqrt(sig2(min(h * math.sqrt(sig2(e)), e)) / sig2(e))
    assert abs(ratio - min(h * c0, 1)) < 1e-3
# ---- 演習D1: 増分 D の E D^2/Delta と Var(D^2)/Delta（正規の跳び N(m,s2)） ----
sg, lm, mb, s2, dl = 1.0, 2.0, 1.0, 0.5, 0.1
EB2_, EB4_ = mb ** 2 + s2, mb ** 4 + 6 * mb ** 2 * s2 + 3 * s2 ** 2
m2_ = m4_ = 0.0
for n in range(40):
    pn = poisson.pmf(n, lm * dl)
    mu_, v_ = n * mb, sg ** 2 * dl + n * s2
    m2_ += pn * (mu_ ** 2 + v_)
    m4_ += pn * (mu_ ** 4 + 6 * mu_ ** 2 * v_ + 3 * v_ ** 2)
V_ = sg ** 2 + lm * EB2_
assert abs(m2_ / dl - (V_ + lm ** 2 * mb ** 2 * dl)) < 1e-9
EB3_, m_ = mb ** 3 + 3 * mb * s2, lm * mb
exact = lm * EB4_ + (4 * lm * EB3_ * m_ + 2 * V_ ** 2) * dl + 4 * V_ * m_ ** 2 * dl ** 2
assert abs((m4_ - m2_ ** 2) / dl - exact) < 1e-8
# B~N(0,1), sigma=lambda=1: Var(RV/T) T = 3 + 8 Delta
d0 = 0.1
e2 = e4 = 0.0
for n in range(40):
    pn = poisson.pmf(n, d0)
    e2 += pn * (d0 + n)
    e4 += pn * 3 * (d0 + n) ** 2
assert abs((e4 - e2 ** 2) / d0 - (3 + 8 * d0)) < 1e-9
# ---- 反例: r_s = 1 + 1{s=T_1<=T} では E L_T = 2 - exp(-lambda T) ----
lm, TT = 1.3, 0.9
assert abs(math.exp(-lm * TT) + 2 * (1 - math.exp(-lm * TT)) - (2 - math.exp(-lm * TT))) < 1e-12

print("check_ch02: all assertions passed")
