"""第三者検証：設計書R9 §6.9・§7.5 と監査一覧の数値。r9_replacement_check.py とは別に書いた。

値を表示するだけで、合否は判定しない。種は固定、数秒で終わる。
実行: python r9_replacement_verify.py
"""
import itertools, math
from collections import Counter
from fractions import Fraction as Fr
import numpy as np
from scipy import integrate, optimize, stats

rng = np.random.default_rng(7)
P = print

P("== SM-E02：Gauss-Hermite求積")
t, w = np.polynomial.hermite_e.hermegauss(40); w = w / w.sum()
A, B = np.meshgrid(t, t); W = np.outer(w, w)
for r in (0.0, 0.6, -0.8):
    X, Y = A, r * A + math.sqrt(1 - r * r) * B
    s = r / (1 - r * r) + X * Y / (1 - r * r) - r * (X**2 + Y**2 - 2 * r * X * Y) / (1 - r * r) ** 2
    I = (W * s * s).sum(); v = (W * (X * Y) ** 2).sum() - r * r
    P(r, "E[score]", round((W * s).sum(), 12), "I", I, (1 + r * r) / (1 - r * r) ** 2, "Var(XY)", v, 1 + r * r,
      "eff", 1 / (I * v), (1 / I) / (1 - r * r) ** 2)

P("== SM-E08：順列の直接列挙")
def H(sz):
    N = sum(sz); lab = sum(([j] * n for j, n in enumerate(sz)), [])
    c = Counter()
    for a in set(itertools.permutations(lab)) if N <= 6 else ():
        h = Fr(0)
        for j, n in enumerate(sz):
            m = Fr(sum(i + 1 for i in range(N) if a[i] == j), n)
            h += n * (m - Fr(N + 1, 2)) ** 2
        c[h * Fr(12, N * (N + 1))] += 1
    return c
c = H((2, 2, 2)); T = sum(c.values())
P(T, "max", max(c), Fr(c[max(c)], T), "min atom", min(Fr(v, T) for v in c.values()), "E", sum(h * v for h, v in c.items()) / T, math.exp(-16 / 7))
P("(3,3,3) max", Fr(12, 90) * 3 * 18, Fr(6, math.factorial(9) // 6**3), math.exp(-3.6))

P("== SM-E16")
P(2.5 / stats.f.ppf(.975, 10, 15), 2.5 / stats.f.ppf(.025, 10, 15))
for k in (9, 1.8): P(k, math.erf(1.959964 * math.sqrt(2 / (k - 1)) / math.sqrt(2)))
n = 1200; q = stats.f.ppf(.975, n - 1, n - 1)
for nm in ("exponential", "random"):
    a = np.concatenate([getattr(rng, nm)(size=(500, 2, n)).var(2, ddof=1) for _ in range(12)])
    R = a[:, 0] / a[:, 1]; P(nm, ((R < q) & (R > 1 / q)).mean())

P("== SM-E17：度数の再帰で厳密に")
def correct(p, n):
    lg = [math.lgamma(i + 1) for i in range(n + 1)]
    s = 0.0
    for a in range(n + 1):
        for b in range(max(0, n - 2 * a + 1), min(a - 1, n - a) + 1):
            d = n - a - b
            if d < a: s += math.exp(lg[n] - lg[a] - lg[b] - lg[d] + a * math.log(p[0]) + b * math.log(p[1]) + d * math.log(p[2]))
    return s
def nreq(p, z=1.959964): return max(z * z * (p[0] + x - (p[0] - x) ** 2) / (p[0] - x) ** 2 for x in p[1:])
P(nreq((.4, .3, .3)), nreq((.4, .3, .3), 1.96), correct((.4, .3, .3), 266), correct((.4, .3, .3), 173))
rho = .39 / .69; m = .1 * math.sqrt(266 / .69)
g = lambda x: stats.norm.pdf(x) * stats.norm.cdf((m - rho * x) / math.sqrt(1 - rho**2))
P("2変量正規近似", integrate.quad(g, -8, m)[0])
for p in ((.6, .2, .2), (.5, .3, .2), (.45, .35, .2), (.7, .2, .1), (.5, .4, .1), (.52, .42, .06)):
    k = math.ceil(nreq(p)); P(p, k, round(correct(p, k), 4))

P("== SM-E18：漸化式")
d = [Fr(1)]
for i in range(1, 7):
    e = [Fr(0)] * (i + 1)
    for j, v in enumerate(d): e[j] += v * Fr(i - 1, i); e[j + 1] += v * Fr(1, i)
    d = e
mu = sum(j * v for j, v in enumerate(d)); P(float(mu), float(sum(j * j * v for j, v in enumerate(d)) - mu**2), d[5] + d[6])

P("== SM-E20：区間を根として求める")
f = lambda D: 14 * (2.25 - D) ** 2 / (4 * D * 2.25 * .36) - stats.t.ppf(.975, 14) ** 2
P(math.sqrt(14 * 1.25**2 / (4 * 2.25 * .36)), optimize.brentq(f, .5, 2.2), optimize.brentq(f, 2.3, 9), stats.f.ppf(.975, 15, 15))
z = rng.standard_normal((60000, 2, 16)); X = z[:, 0]; Y = .8 * z[:, 0] + .6 * z[:, 1]
R = X.var(1, ddof=1) / Y.var(1, ddof=1); q = stats.f.ppf(.975, 15, 15)
P("rho=0.8でF検定の実際の水準", ((R > q) | (R < 1 / q)).mean())

P("== SM-E21")
x = np.repeat(range(8), [11, 12, 11, 6, 5, 3, 1, 1]); P(len(x), x.mean(), ((x - 2.) ** 2).sum() / 2, stats.norm.sf(2.5))
def ll(ph):  # 平均は標本平均が最尤
    r_ = 1 / ph
    return sum(math.lgamma(k + r_) - math.lgamma(r_) - math.lgamma(k + 1) + r_ * math.log(r_ / (r_ + 2)) + k * math.log(2 / (r_ + 2)) for k in x)
o = optimize.minimize_scalar(lambda s: -ll(s), bounds=(.01, 3), method="bounded")
P("LR", 2 * (-o.fun - sum(k * math.log(2) - 2 - math.lgamma(k + 1) for k in x)), "phi", o.x, stats.chi2.ppf(.90, 1))
s = rng.poisson(2., (60000, 200)); D = 200 * s.var(1) / s.mean(1); P("size", ((D - 200) / 20 > 1.644854).mean())

P("== SA-E13：FWL")
a = np.r_[np.ones(50), np.zeros(50), np.ones(10), np.zeros(90)]; y = np.r_[2 * a[:100] + 3, 10 * a[100:] - 5]
ar = a - np.r_[np.full(100, .5), np.full(100, .1)]; P(ar @ y / (ar @ ar), 70 / 17, 1 / (ar @ ar), .25 * (1 / 25 + 1 / 9))

P("== SA-E19")
Wh, S2, M = (.5, .3, .2), (4, 9, 16), (10, 15, 25)
mu = sum(a * b for a, b in zip(Wh, M)); wi = sum(a * b for a, b in zip(Wh, S2))
P((wi + sum(a * (b - mu) ** 2 for a, b in zip(Wh, M))) / 100, wi / 100, wi / 100 + sum((1 - a) * b for a, b in zip(Wh, S2)) / 1e4,
  sum(a * a * b / k for a, b, k in zip(Wh, S2, (60, 25, 15))))
ex = 0
for a, b in zip(Wh, S2):
    pm = [math.comb(100, k) * a**k * (1 - a) ** (100 - k) for k in range(101)]
    ex += a * a * b * sum(pm[k] / k for k in range(1, 101)) / (1 - pm[0])
P("厳密", ex)

P("== SA-E20：別の母集団(大きさ3,3,5, m=2, k=3)で全列挙")
pop = [[1, 2, 9], [0, 4, 4], [3, 5, 5, 8, 11]]; Mt = 11
Yb = Fr(sum(map(sum, pop)), Mt)
one = [(Fr(sum(c), 3), Fr(len(cl), Mt) / math.comb(len(cl), 3)) for cl in pop for c in itertools.combinations(cl, 3)]
E = sum(v * p for v, p in one); V1 = sum((v - Yb) ** 2 * p for v, p in one)
fm = sum(Fr(len(c), Mt) * ((Fr(sum(c), len(c)) - Yb) ** 2 + (1 - Fr(3, len(c))) * sum((v - Fr(sum(c), len(c))) ** 2 for v in c) / (len(c) - 1) / 3) for c in pop)
P(E == Yb, V1 == fm); v = np.array([52, 38, 61, 47, 55.]); se = math.sqrt(v.var(ddof=1) / 5); P(v.mean(), se, v.mean() - 2.776 * se, v.mean() + 2.776 * se)

P("== SA-E21")
la = [Fr(9, 10), Fr(7, 10), Fr(1, 2)]; ps = [1 - a * a for a in la]; J = sum(a * a / b for a, b in zip(la, ps))
P("J", float(J), "J/(1+J)", float(J / (1 + J)), "合計点", float(sum(la) ** 2 / (sum(la) ** 2 + sum(ps))), "得点", float((la[0] / ps[0] - la[2] / ps[2]) / (1 + J)))

P("== SA-E22：分数")
D2 = Fr(3 * 25 - 2, 32); g = 5 * D2 / 18; P(float(D2), float(g / (1 + g)), float(Fr(17, 2) * g), 3.682 - .4 * (3.682 - 3.493), stats.f.ppf(.95, 2, 17))

P("== 7.5")
def iv(d0, n0, d1, n1):
    p, r = d0 / n0, d1 / n1; th = math.log(1 - r) / math.log(1 - p)
    v = p / (n0 * (1 - p) * math.log(1 - p) ** 2) + r / (n1 * (1 - r) * math.log(1 - r) ** 2)
    return th, v, [th * math.exp(s * 1.959964 * math.sqrt(v)) for s in (-1, 1)], r / p, r * (1 - p) / p / (1 - r)
a, b = iv(40, 200, 20, 200), iv(48, 160, 36, 180); P(a); P(b)
la_, lb = math.log(a[0]), math.log(b[0]); P("z", (lb - la_) / math.sqrt(a[1] + b[1]))
c = (la_ / a[1] + lb / b[1]) / (1 / a[1] + 1 / b[1]); s = 1 / math.sqrt(1 / a[1] + 1 / b[1]); P([math.exp(c + k * 1.96 * s) for k in (0, -1, 1)])
P("全期間", iv(88, 200, 56, 200))
P("付表5の常用対数だけ", .0458 / .0969, .0969 / .1549)
for p0, th in ((.2, .5), (.2, a[0])):
    p1 = 1 - (1 - p0) ** th
    u0, u1 = rng.binomial(200, p0, 300000) / 200, rng.binomial(200, p1, 300000) / 200
    ok = (u1 > 0) & (u0 > 0); L = np.log(np.log(1 - u1[ok]) / np.log(1 - u0[ok]))
    P(p0, round(th, 3), "MC", L.var(), "近似", p0 / (200 * (1 - p0) * math.log(1 - p0) ** 2) + p1 / (200 * (1 - p1) * math.log(1 - p1) ** 2))

P("== 監査一覧の数値")
L = 4.04; P("A10-1", math.exp(.5 * (L - math.log(100) + math.log(2 * math.pi * .24))), "A10-4", .49 - .51, "A10-5", 1.0101 + .7 * .0101, 7.3892 * 1.0172)
P("A11-1", 2 * (50 * math.log(5) - 60 * math.log(2) - 30 * math.log(3)), "A11-3", 1.96 * math.sqrt(.21 * .02))
q = .9 ** .1; se = math.sqrt((1 - .9) * q ** (2 - 10) / (100 * 50)); P("A11-2 p", 1 - q)
P("A12-M2", 2 * (26 * math.log(26 / 21) + 16 * math.log(16 / 21)), 2 * (34 * math.log(34 / 26) + 18 * math.log(18 / 26)))
