"""既存教材監査 A11（医薬生物学模試 第1回・第2回）の独立検算。
作問者の verify_math.py は使わず、問題文のデータから計算し直す。
"""
import math
from fractions import Fraction as F
from itertools import product

import numpy as np
import sympy as sp
from scipy import stats
from scipy.optimize import minimize_scalar, minimize
from scipy.special import comb

Z = 1.96


def head(s):
    print("\n== " + s)


# ---------------------------------------------------------------- 第1回
head("1-1 遅延登録のKM・Cox・ログランク")
D = [(0, 0, 1, 1), (0, 0, 3, 0), (0, 2.5, 5, 1), (0, 0, 6, 0),
     (1, 0, 2, 1), (1, 0, 4, 1), (1, 3.5, 6, 0), (1, 0, 6, 0)]
times = sorted({y for _, _, y, d in D if d})


def risk(t, g=None, use_a=True):
    return [r for r in D if (r[1] <= t or not use_a) and t <= r[2] and (g is None or r[0] == g)]


def km(t, g=None, use_a=True):
    s = F(1)
    for u in times:
        if u <= t:
            n = len(risk(u, g, use_a))
            d = sum(1 for r in D if r[3] and r[2] == u and (g is None or r[0] == g))
            if d:
                s *= 1 - F(d, n)
    return s


print("risk", [(t, len(risk(t, 0)), len(risk(t, 1))) for t in times])
print("KM0,KM1", km(5, 0), km(5, 1), " pooled", km(5), " naive", km(5, None, False),
      [len(risk(t, None, False)) for t in times])


def pll(b):
    return sum(r[0] * b - math.log(sum(math.exp(q[0] * b) for q in risk(r[2]))) for r in D if r[3])


opt = minimize_scalar(lambda b: -pll(b), bounds=(-5, 5), method="bounded", options={"xatol": 1e-10})
h = 1e-4
print("theta", math.exp(opt.x), math.sqrt(2 / 3), "U0", (pll(h) - pll(-h)) / (2 * h),
      "I0", -(pll(h) - 2 * pll(0) + pll(-h)) / h**2, "stat", 0.04 / 0.98)

head("1-2 SMR")
r = [0.01, 0.04]
for nm, Y, O in (("A", [5000, 1250], [40, 60]), ("B", [1250, 5000], [10, 240])):
    E = [a * b for a, b in zip(Y, r)]
    print(nm, "crude", sum(O) / sum(Y), "E", E, "SMR", sum(O) / sum(E),
          "direct", sum(o / y for o, y in zip(O, Y)) / 2, "w", [e / sum(E) for e in E])
print("CI", math.exp(-.196), math.exp(.196), "丸め0.20", math.exp(-.2), math.exp(.2), "X2", 100 / 50 * 2)

head("1-3 部分検証")
print("naive", 80 / 85, 95 / 215, "corr", 80 / 120, 760 / 880)
v = .04 * .24 / 200 + .64 * .0475 / 100
print("var", v, "se", v**.5, "CI", .12 - Z * v**.5, .12 + Z * v**.5)
print("16/17 check", (2 / 3) / (2 / 3 + (1 / 8) / 3), 16 / 17)

head("1-4 クラスター")
v = 2 / 12 * (4 + 3.6)
print("se", v**.5, "z", 3 / v**.5, "CI", 3 - Z * v**.5, 3 + Z * v**.5, "ratio", v / (2 * 40 / 120))
for z20 in (.84, stats.norm.isf(.2)):
    print("K>=", 15.2 * (1.96 + z20)**2 / 4)
print("power K=29,30", [stats.norm.cdf(2 / math.sqrt(15.2 / K) - Z) for K in (29, 30)])
best = min(((2 / K * (4 + 36 / m), m, K) for m in range(1, 400) for K in range(1, 60) if K * (100 + m) <= 5200))
print("整数の全探索(予算<=5200)", best)

head("1-5 最大値・多重性")
x = np.linspace(-9, 9, 200001)
f = 2 * stats.norm.pdf(x) * stats.norm.cdf(x)
m1 = ((x * f).sum() * (x[1] - x[0]))
print("E", m1, 1 / math.sqrt(math.pi), "Var", ((x * x * f).sum() * (x[1] - x[0])) - m1**2, 1 - 1 / math.pi)
print("FWER", 1 - .95**4, "z(.0125)", stats.norm.isf(.0125), "4Q(2.24)", 4 * stats.norm.sf(2.24),
      "4Q(2.25)", 4 * stats.norm.sf(2.25))
print("p", [stats.norm.sf(z) for z in (2.58, 2.10, 1.96, .20)], .05 / 3)

# ---------------------------------------------------------------- 第2回
head("2-1 KM・Greenwood")
T = [(2, 1), (3, 1), (4, 0), (5, 0), (6, 0), (7, 1), (9, 1), (10, 0), (12, 1), (15, 0)]
S, G = 1., 0.
for t, d in T:
    n = sum(1 for u, _ in T if u >= t)
    if d:
        S *= 1 - 1 / n
        G += 1 / (n * (n - 1))
        se = S * G**.5
        print(t, n, round(S, 5), round(G, 5), "se", round(se, 5), "CI", round(S - Z * se, 4), round(S + Z * se, 4))
sh = math.sqrt(.025) / abs(math.log(.8))
print("loglog", sh, Z * sh, math.exp(Z * sh), .8**math.exp(Z * sh), .8**math.exp(-Z * sh))

head("2-2 2x3表")
n = np.array([[50, 30, 20], [30, 30, 40]])
e = np.outer(n.sum(1), n.sum(0)) / n.sum()
print("X2", ((n - e)**2 / e).sum(), "G2", 2 * (n * np.log(n / e)).sum(),
      "r", (n - e)[0] / np.sqrt(e[0] * .5 * (1 - n.sum(0) / 200)))


def nll(p):
    mu = np.exp(np.array([[p[0], p[0] + p[2], p[0] + p[3]], [p[0] + p[1], p[0] + p[1] + p[2], p[0] + p[1] + p[3]]]))
    return (mu - n * np.log(mu)).sum()


w = minimize(nll, [3, 0, 0, 0])
print("Poisson MLE の第1セル, 係数", math.exp(w.x[0]), w.x)

head("2-3 欠測")
p1, p0, m1_, m0_, q1, q0 = .4, .6, 63 / 72, 18 / 60, .9, .5
print("CC", 81 / 132, "LOCF", 89 / 200, "S", p1 * m1_ + p0 * m0_, "IPW", (63 / q1 + 18 / q0) / 200)
print("恒等式CC", 81 / 132 - .53, p1 * p0 * (q1 - q0) * (m1_ - m0_) / (p1 * q1 + p0 * q0),
      "LOCF", .445 - .53, p1 * (1 - q1) * (1 - m1_) - p0 * (1 - q0) * m0_)
k = sp.symbols("k")
print("theta(k)", sp.expand(sp.Rational(81, 200) + k * (sp.Rational(8, 200) * sp.Rational(7, 8) + sp.Rational(60, 200) * sp.Rational(3, 10))))

head("2-4 NNT")
se = math.sqrt(.24 / 100 + .1875 / 100)
lo, hi = .15 - Z * se, .15 + Z * se
print("se", se, "RD", lo, hi, "NNT", 1 / hi, 1 / lo)
s = math.sqrt(.045)
lo, hi = math.log(.625) - Z * s, math.log(.625) + Z * s
print("logRR", lo, hi, "RR", math.exp(lo), math.exp(hi), "逆比", math.exp(-hi), math.exp(-lo))
nnt = lambda p: (2 - p) / (p * (1 - p))
o = minimize_scalar(nnt, bounds=(.01, .99), method="bounded")
print("NNT", nnt(.4), nnt(.05), "min", o.x, o.fun, 2 - 2**.5, 3 + 2 * 2**.5)

head("2-5 プール検査")
hk = lambda k, q: 1 + 1 / k - q**k
print("h(10)", hk(10, .99), "整数の最小", min((hk(k, .99), k) for k in range(2, 60)))
ph = 1 - .9**.1
qh = 1 - ph
se = math.sqrt((1 - qh**10) * qh**-8 / (100 * 50))
print("phat", ph, "se", se, "CI", ph - Z * se, ph + Z * se)
for (k_, n_, p) in ((2, 10, .1), (10, 50, .01), (10, 50, .0105), (10, 200, .02), (100, 50, .05)):
    th = 1 - (1 - p)**k_
    xs = np.arange(n_ + 1)
    pm = stats.binom.pmf(xs, n_, th)
    est = 1 - (1 - xs / n_)**(1 / k_)
    mean = (pm * est).sum()
    var = (pm * est**2).sum() - mean**2
    q = 1 - p
    print((k_, n_, p), "bias", mean - p, "近似", (k_ - 1) * (1 - q**k_) * q**(1 - k_) / (2 * k_**2 * n_),
          "var", var, "近似", (1 - q**k_) * q**(2 - k_) / (k_**2 * n_), "P(X=n)", th**n_)

# ---------------------------------------------------------------- 付表だけでの計算
head("付表5・電卓だけで要求桁が出るか")
E5 = lambda u: round(math.exp(u), 4)
# G2 = 20 log(3125/1728)。付表5の逆補間
r_ = 3125 / 1728
print("比", r_, "e^.59,e^.60 =", E5(.59), E5(.60))
lg = .59 + .01 * (r_ - E5(.59)) / (E5(.60) - E5(.59))
print("逆補間 log=", lg, " G2=", 20 * lg, " 真値", 20 * math.log(r_))
# 0.9^(1/10) を電卓の掛け算とニュートン補正1回で
x0 = .9895
y = x0**10
x1 = x0 + (.9 - y) / (10 * .9) * x0
print("0.9895^10 =", y, "補正後", x1, "phat", 1 - x1, "真値", ph)
se1 = x1 / .9 / 10 * math.sqrt(.0018)
print("se", se1, "CI", 1 - x1 - Z * se1, 1 - x1 + Z * se1)
