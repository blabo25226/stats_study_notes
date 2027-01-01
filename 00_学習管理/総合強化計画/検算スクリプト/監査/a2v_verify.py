# A2 (推定) 独立検証。監査担当の a2_check.py とは別に作成
from fractions import Fraction as F
from itertools import combinations, product
import math, random
import numpy as np
import sympy as sp
from scipy import integrate, stats


def mean(v):
    return F(sum(v)) / len(v)


def s2(v):
    m = mean(v)
    return sum((x - m) ** 2 for x in v) / F(len(v) - 1)


print("== A2-1 二段抽出: 全標本の厳密列挙 ==")


def twostage(pop, m, k):
    Nc, M = len(pop), len(pop[0])
    f1, f2 = F(m, Nc), F(k, M)
    S1 = s2([mean(c) for c in pop])
    S2 = mean([s2(c) for c in pop])
    ys, vs = [], []
    subs = [list(combinations(c, k)) for c in pop]
    for cl in combinations(range(Nc), m):
        for ch in product(*[subs[c] for c in cl]):
            ms = [mean(x) for x in ch]
            ys.append(mean(ms))
            vs.append((1 - f1) * s2(ms) / m + f1 * (1 - f2) * mean([s2(x) for x in ch]) / (m * k))
    ybar = mean(ys)
    var = mean([(y - ybar) ** 2 for y in ys])
    good = (1 - f1) * S1 / m + (1 - f2) * S2 / (m * k)
    note = (1 - f1) * S1 / m + f1 * (1 - f2) * S2 / (m * k)
    pm = mean([mean(c) for c in pop])
    return ybar == pm, var, good, note, mean(vs)


random.seed(11)
for (Nc, M, m, k) in [(3, 3, 2, 2), (4, 3, 2, 2), (5, 4, 2, 3)]:
    pop = [[random.randint(0, 12) for _ in range(M)] for _ in range(Nc)]
    unb, var, good, note, ev = twostage(pop, m, k)
    print((Nc, M, m, k), "unbiased", unb, "var", float(var), "good==var", good == var,
          "note", float(note), "E[v]==var", ev == var)

print("== A2-2 正則モデルでの n Var(MLE) ==")
# (i) Po(lam) の eta=log(lam) の MLE は log(Xbar): P(Xbar=0)=e^{-n lam}>0 で -inf
for n in (5, 50):
    print("Poisson log: P(MLE=-inf) n=%d lam=1:" % n, math.exp(-n))
# (ii) psi(mu)=int exp(t^4): X~N(mu,1). 二乗の期待値を打ち切り区間で見る（対数）
for n in (10, 100):
    vals = []
    for A in (3, 6, 9, 12):
        # 下からの評価: psi(x) >= (x-(x-d)) * exp((x-d)^4), d=0.01
        f = lambda x: 2 * (math.log(0.01) + (x - 0.01) ** 4) - n * x * x / 2
        vals.append(round(f(A), 1))
    print("n", n, "log{psi^2 * density} lower bound at x=3,6,9,12:", vals)

print("== A2-3 Hodges ==")
rng = np.random.default_rng(3)
for th in (0.0, 0.5):
    for n in (10**2, 10**4, 10**6):
        xb = th + rng.standard_normal(400000) / math.sqrt(n)
        t = np.where(np.abs(xb) > n ** -0.25, xb, xb / 2)
        print("theta", th, "n", n, "nVar", round(n * t.var(), 4), "nMSE", round(n * np.mean((t - th) ** 2), 4))

print("== A2-4 ==")
for n in (10, 100, 1000):
    vareps = F(1, n * n)
    print(n, "n Var(T)=", F(1) + n * n * n * vareps, " P(T!=Xbar)=", 1 / n**2)

print("== A2-5 MLE の非一意: 同じ (X1,X3) で別の値の MLE ==")
x1, x3 = 0.2, 0.7
for x2 in (0.3, 0.6):
    R = x3 - x1
    t = x3 - .5 + (x2 - x1) / R * (1 - R)
    print("x2", x2, "MLE", t, "in", (x3 - .5, x1 + .5), x3 - .5 <= t <= x1 + .5)

print("== A2-6 AIC バイアス ==")
s, n = sp.symbols('s n', positive=True)
El = -s / 2 * (1 - 1 / n)        # E[ell(hat)/n] + log(2pi)/2
Eo = -s / 2 * (1 + 1 / n)        # E[E_g log f_hat(X*)] + log(2pi)/2
print("bias of ell/n for +E_g log f:", sp.simplify(El - Eo), " (s=sigma^2, k=1)")
# 別例: 指数モデル（率）に真が Gamma(shape a, rate a) : tr(J^-1 I)=1/a
a = 3.0
N = 60
xb = rng.gamma(a * N, 1 / (a * N), size=2_000_000)  # 平均の分布
# ell/n = -log xb - 1 ; E_g log f = -log xb - 1/xb (E X*=1)
print("exp model, Gamma(3,3) truth: n*bias =", N * np.mean(-1 + 1 / xb), " tr(J^-1 I)=", 1 / a)

print("== A2-7 Lehmann の例 ==")
p, kk = sp.symbols('p k', positive=True)
for pv in (sp.Rational(1, 10), sp.Rational(1, 2), sp.Rational(9, 10)):
    tot = pv + (1 - pv) ** 2 / (1 - pv)
    EX = -pv + (1 - pv) ** 2 * pv / (1 - pv) ** 2
    print(pv, "sum", sp.simplify(tot), "E[X]", sp.simplify(EX))
ser = sp.series(p / (1 - p) ** 2, p, 0, 7)
print("p/(1-p)^2 =", ser, "-> g(k) = -k g(-1)")

print("== A2-8 情報量の比 ==")


def ratio(pi, h1, h2):
    lam = h2 + (1 - h1 - h2) * pi
    c2 = (1 - h1 - h2) ** 2
    return c2 * pi * (1 - pi) / (lam * (1 - lam)), c2


for a3 in ((.2, .05, .15), (.5, .4, 0.), (.05, .05, .05), (.9, .05, .0)):
    r, c2 = ratio(*a3)
    print("pi,h1,h2", a3, "ratio", round(r, 4), "(1-h1-h2)^2", round(c2, 4))

print("== A2-9 / A2-12 U(0,theta) ==")
for nn in (1, 2, 3, 4, 10, 1000):
    b = F(1, nn + 1)
    v = F(nn, (nn + 1) ** 2 * (nn + 2))
    mm, m2 = v + b * b, F(1, 3 * nn)
    print("n", nn, "|bias|/sd", round(float(b) / math.sqrt(v), 4), "MSE max", mm, "MSE 2Xbar", m2,
          "max smaller:", mm < m2, "equal:", mm == m2)

print("== A2-11 ==")
for x in ((1, 2, 4), (-1, 1, 1), (-2, 4, 3), (2, 2, 2)):
    x = [F(t) for t in x]
    nn = len(x)
    print([str(t) for t in x], "b0", sum(1 / t**2 for t in x) / nn**2, "b1", F(nn) / sum(x) ** 2,
          "b2", 1 / sum(t * t for t in x))
