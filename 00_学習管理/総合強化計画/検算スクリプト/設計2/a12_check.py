"""既存教材監査 A12（公式集・証明索引・医療統計学参考書ミニ版）の独立検算。
作問者の検算スクリプトは使わず、本文のデータと定義から計算し直す。乱数は使わない（全列挙と数値積分）。
"""
import math
from fractions import Fraction as F
from itertools import combinations, permutations, product

import numpy as np
from scipy import stats
from scipy.optimize import brentq

N01 = stats.norm


def head(s):
    print("\n== " + s)


def bvn(a, b, r):
    return stats.multivariate_normal.cdf([a, b], mean=[0, 0], cov=[[1, r], [r, 1]], abseps=1e-10, releps=1e-10)


# ------------------------------------------------------------------ 公式集
head("公式集 7: Cochran の分散と chi2 近似。マッチドペア（N_k=2）")
n1, n2, p = 4, 3, F(2, 5)
m = v = 0
for a in range(n1 + 1):
    for c in range(n2 + 1):
        w = math.comb(n1, a) * p**a * (1 - p)**(n1 - a) * math.comb(n2, c) * p**c * (1 - p)**(n2 - c)
        d = a - F(n1 * (a + c), n1 + n2)
        m += w * d
        v += w * d * d
print("E, V =", m, v, " 公式", F(n1 * n2, n1 + n2) * p * (1 - p))
for b, c in [(34, 18), (26, 16)]:
    num = (F(b - c, 2))**2
    print("不一致", b, c, " Cochran", float(num / F(b + c, 8)), " CMH=McNemar", float(num / F(b + c, 4)))
print("ペア層で H0 下に X_C>3.841 となる極限確率", 2 * N01.sf(math.sqrt(3.841 / 2)))

head("公式集 8, 9: 超幾何の平均・分散・共分散")
Np, K, n = 9, 4, 5
rv = stats.hypergeom(Np, K, n)
q = K / Np
print(rv.mean(), n * q, rv.var(), n * q * (1 - q) * (Np - n) / (Np - 1))
z = [1] * K + [0] * (Np - K)
pairs = list(permutations(range(Np), 2))
cov = F(sum(z[i] * z[j] for i, j in pairs), len(pairs)) - F(K, Np)**2
print("Cov", cov, -F(K, Np) * (1 - F(K, Np)) / (Np - 1))

head("公式集 15-17: 順位統計量（全列挙）")
n = 7
W = [sum(j + 1 for j in range(n) if s[j]) for s in product([0, 1], repeat=n)]
print("W+", np.mean(W), n * (n + 1) / 4, np.var(W), n * (n + 1) * (2 * n + 1) / 24)
m_, n_ = 3, 5
R = [sum(c) for c in combinations(range(1, m_ + n_ + 1), m_)]
print("R_X", np.mean(R), m_ * (m_ + n_ + 1) / 2, np.var(R), m_ * n_ * (m_ + n_ + 1) / 12)

head("公式集 4: 同点があると P(X>Y) は ROC の台形面積と一致しない")
px = {0: F(1, 10), 1: F(3, 10), 2: F(6, 10)}
py = {0: F(5, 10), 1: F(3, 10), 2: F(2, 10)}
gt = sum(px[i] * py[j] for i in px for j in py if i > j)
eq = sum(px[i] * py[i] for i in px)
pts = [(F(0), F(0))]
for cut in (2, 1, 0):
    pts.append((sum(py[j] for j in py if j >= cut), sum(px[i] for i in px if i >= cut)))
area = sum((x2 - x1) * (y1 + y2) / 2 for (x1, y1), (x2, y2) in zip(pts, pts[1:]))
print("P(X>Y)", gt, " +1/2 P(X=Y)", gt + eq / 2, " 台形面積", area)

head("公式集 19, 20, 24")
pi, pj, nn = F(1, 5), F(3, 10), 6
var = 0
mean = 0
for a in range(nn + 1):
    for b in range(nn + 1 - a):
        w = F(math.factorial(nn), math.factorial(a) * math.factorial(b) * math.factorial(nn - a - b))
        w *= pi**a * pj**b * (1 - pi - pj)**(nn - a - b)
        mean += w * (a - b)
        var += w * (a - b)**2
var -= mean**2
print("V(Ni-Nj)", var, nn * (pi + pj - (pi - pj)**2))
mu, sg = 0.3, 0.7
ln = stats.lognorm(s=sg, scale=math.exp(mu))
print(ln.median() - math.exp(mu), ln.mean() - math.exp(mu + sg**2 / 2),
      ln.var() - (math.exp(sg**2) - 1) * math.exp(2 * mu + sg**2))
x = np.array([1., 4., 6., 9.])
bm = [np.mean(t) for t in product(x, repeat=4)]
print("bootstrap", np.mean(bm), x.mean(), np.var(bm), ((x - x.mean())**2).sum() / 16)

head("公式集 6: t_{1-alpha,nu}（下側点）と付表の上側点")
for nu in (15, 19):
    print(nu, "下側95%点", stats.t.ppf(.95, nu), " 上側95%点と読むと", stats.t.isf(.95, nu))

# ------------------------------------------------------------------ 索引
head("索引: 調整済み標準化残差の2乗和はカイ二乗ではない（2x2 では 4X^2、3x3 の例）")
for O in (np.array([[20., 10.], [15., 25.]]), np.array([[20., 10., 15.], [12., 18., 9.], [8., 14., 22.]])):
    N = O.sum()
    r, c = O.sum(1), O.sum(0)
    E = np.outer(r, c) / N
    X2 = ((O - E)**2 / E).sum()
    d2 = ((O - E)**2 / (E * np.outer(1 - r / N, 1 - c / N))).sum()
    print("X2", X2, " sum d^2", d2, " 比", d2 / X2, " d11^2", (O[0, 0] - E[0, 0])**2 / (E[0, 0] * (1 - r[0] / N) * (1 - c[0] / N)))

# ------------------------------------------------------------------ ミニ版
head("ミニ版 第1章")
print("r", 2 * (1.96 + .84)**2 / .3567**2, " z0.20=0.8416 なら", 2 * (N01.isf(.025) + N01.isf(.2))**2 / math.log(.7)**2)
print("CI", math.exp(-.98) / 15, math.exp(.98) / 15, " median", 15 * math.log(2))
lh, se = math.log(5 / 9), math.sqrt(1 / 30 + 1 / 45)
print("Z", lh / se, 2 * N01.sf(-lh / se), math.exp(lh - 1.96 * se), math.exp(lh + 1.96 * se))


def logrank(t, e, g):
    U = V = 0
    for s in sorted({a for a, b in zip(t, e) if b}):
        n = sum(a >= s for a in t)
        n1 = sum(a >= s and k == 1 for a, k in zip(t, g))
        d = sum(a == s and b for a, b in zip(t, e))
        d1 = sum(a == s and b and k == 1 for a, b, k in zip(t, e, g))
        U += d1 - F(d * n1, n)
        V += F(d * n1 * (n - n1) * (n - d), n * n * (n - 1)) if n > 1 else 0
    return U, V


head("ミニ版 第2章・第3章（例題と2016年）")
for nm, t, cns in (("例題", [3, 6, 8, 10, 12, 1, 2, 4, 5, 7], [1, 0, 1, 0, 0, 0, 0, 0, 1, 0]),
                   ("2016", [3, 5, 7, 9, 10, 1, 2, 4, 6, 8], [1, 1, 1, 0, 0, 0, 0, 1, 0, 0])):
    U, V = logrank(t, [1 - c for c in cns], [1] * 5 + [2] * 5)
    ch = float(U * U / V)
    print(nm, float(U), float(V), ch, 2 * N01.sf(math.sqrt(ch)))
print(math.exp(-.35), math.exp(-.644), math.exp(-.056), math.exp(.06), math.exp(.06 - .3528), math.exp(.06 + .3528))


def aj(t, j):
    S, Fj, S1 = F(1), {1: F(0), 2: F(0)}, F(1)
    out = []
    for s in sorted(set(t)):
        n = sum(a >= s for a in t)
        d = {k: sum(a == s and b == k for a, b in zip(t, j)) for k in (1, 2)}
        for k in (1, 2):
            Fj[k] += S * F(d[k], n)
        S *= 1 - F(d[1] + d[2], n)
        S1 *= 1 - F(d[1], n)
        if d[1] + d[2]:
            out.append((s, n, float(S), float(Fj[1]), float(Fj[2]), float(1 - S1)))
    return out


head("ミニ版 第4章・第5章")
S = F(1)
H = F(0)
g = F(0)
for t_, n, d in ((8, 6, 1), (11, 5, 2), (17, 2, 1)):
    S *= 1 - F(d, n)
    H += F(d, n)
    g += F(d, n * (n - d))
    print(t_, float(S), float(H), math.exp(-H), " SE", math.sqrt(S * S * g))
print("例題5.1", *aj([9, 3, 14, 5, 16, 10, 7, 12], [1, 2, 0, 1, 1, 2, 0, 1]), sep="\n  ")
print("2021", *aj([6, 14, 16, 12, 8, 4, 10, 18], [2, 1, 0, 1, 0, 2, 1, 1]), sep="\n  ")
print(.3 * (1 - math.exp(-1)), 1 - math.exp(-.3), .15 * (1 - math.exp(-2)))

head("ミニ版 第6章")
G2 = 2 * (34 * math.log(34 / 26) + 18 * math.log(18 / 26))
v = 52 / 250**2 - 16**2 / 250**3
print("W", 256 / 52, " G2", G2, " SE", math.sqrt(v), .064 - 1.96 * math.sqrt(v), .064 + 1.96 * math.sqrt(v))

head("ミニ版 第7章（例題・2017・2021・2022）")


def strat(tabs, cochran):
    Y = V = 0
    for a, b, c, d in tabs:
        n1, n0, m1, m0 = a + b, c + d, a + c, b + d
        N = n1 + n0
        Y += a - F(n1 * m1, N)
        V += F(n1 * n0 * m1 * m0, N**3 if cochran else N * N * (N - 1))
    return Y, V


def orci(a, b, c, d):
    l, s = math.log(a * d / b / c), math.sqrt(1 / a + 1 / b + 1 / c + 1 / d)
    return round(math.exp(l), 3), round(math.exp(l - 1.96 * s), 3), round(math.exp(l + 1.96 * s), 3)


for nm, cr, st in (("例題", (60, 70, 66, 64), [(24, 6, 60, 40), (36, 64, 6, 24)]),
                   ("2021", (59, 71, 60, 65), [(25, 5, 55, 45), (34, 66, 5, 20)])):
    Y, V = strat([cr], True)
    Yk, Vk = strat(st, True)
    Yc, Vc = strat(st, False)
    print(nm, orci(*cr), "X", float(Y * Y / V), "X_C", float(Yk**2 / Vk), "CMH", float(Yc**2 / Vc))


def nch(a, b, c, d, psi):
    n1, n0, m1 = a + b, c + d, a + c
    u = range(max(0, m1 - n0), min(n1, m1) + 1)
    w = np.array([math.log(math.comb(n1, k)) + math.log(math.comb(n0, m1 - k)) + k * math.log(psi) for k in u])
    w = np.exp(w - w.max())
    w /= w.sum()
    k = np.array(list(u))
    return (w * k).sum(), (w * k * k).sum() - (w * k).sum()**2


for nm, st in (("例題", [(6, 4, 30, 160), (40, 50, 60, 250), (20, 30, 15, 85)]),
               ("2017", [(5, 5, 35, 270), (67, 55, 56, 277), (24, 44, 18, 119)])):
    for tb in st:
        Y, V = strat([tb], False)
        print(nm, "OR", round(tb[0] * tb[3] / tb[1] / tb[2], 3), "V", round(float(V), 4), "Peto", round(math.exp(Y / V), 3))
    Y, V = strat(st, False)
    be, s = float(Y / V), 1 / math.sqrt(V)
    mh = sum(F(a * d, a + b + c + d) for a, b, c, d in st) / sum(F(b * c, a + b + c + d) for a, b, c, d in st)
    f = lambda l: sum(tb[0] - nch(*tb, math.exp(l))[0] for tb in st)
    lc = brentq(f, -1, 5)
    Ic = sum(nch(*tb, math.exp(lc))[1] for tb in st)
    print(nm, "beta", be, math.exp(be), math.exp(be - 1.96 * s), math.exp(be + 1.96 * s), "1/V", 1 / float(V),
          "MH", float(mh), " 条件付きMLE", math.exp(lc), "そのときの sumV", Ic, "分散", 1 / Ic)
print("例題7.3", 2100 / 800, 2100 * 999200 / (800 * 997900), 1800 / 500, 12200 / 12000, 2.625 / 1.017)
Nq = 1481135
print("2022", 1104 / Nq, 3074 / Nq, 3074 / 1104, 3074 * (Nq - 1104) / (1104 * (Nq - 3074)), 2632 / 662,
      (5596 + 11825) / (5596 + 11721))
print("RR が層間で不均一でも粗RR=RR_MH（1対1）:", "sum a / sum c は恒等式")

head("ミニ版 第8章・第9章・第10章")
print(1 - .95**3, 1 - (59 / 60)**3, 1 - math.sqrt(.95), 1 - .975**4, 1 - .975**3, 12 / math.sqrt(240))
r = math.sqrt(.5)
print("2回とも1.96", 1 - bvn(1.96, 1.96, r))
z1 = N01.isf(.00625)
for nm, z, inc, rr in (("例題", z1, .01875, r), ("2017", N01.isf(.008), .042, math.sqrt(.4))):
    z2 = brentq(lambda y: N01.cdf(z) - bvn(z, y, rr) - inc, 1, 4)
    print(nm, "z1", z, "z2", z2)
print("P(Z(1)>z2) だけで決める誤り", N01.isf(.01875))
print("t", stats.t.isf(.05, 15), stats.t.isf(.05, 11), stats.t.isf(.05, 9), stats.t.isf(.05, 19))
D = math.log(1.25)
print((.08 + D) / .05, (.08 - D) / .05, math.exp(.08 - 1.753 * .05), math.exp(.08 + 1.753 * .05))
h = 1.796 * .3 / math.sqrt(12)
print(-.12 - h, -.12 + h, math.exp(-.12 - h), math.exp(-.12 + h))
h = 1.833 * .5 / math.sqrt(10)
print("2016", .1 - h, .1 + h, math.exp(.1 - h), math.exp(.1 + h))
h = 1.729 * .26 / math.sqrt(20)
print("2021", -.1 - h, -.1 + h)

head("中間結果を見て解析時期を決めると、消費関数でも水準が保たれない例")
# 1回目の解析 t1 で棄却されなかったとき、Z(t1)=x を見て次の2案の一方を選ぶ。
#   A: 次は t=1 だけ   B: 次に t2 で解析し、そのあと t=1
# 境界はどちらも「実際に行った解析時点」の消費量から決める。ガウス・ルジャンドル求積で計算する。
GX, GW = np.polynomial.legendre.leggauss(160)


def nodes(lo, hi):
    return (hi - lo) / 2 * GX + (hi + lo) / 2, (hi - lo) / 2 * GW


def adaptive(al, t1, t2):
    s1 = math.sqrt(t1)
    c1 = N01.isf(al(t1))
    x, w = nodes(-8., c1)
    f = w * N01.pdf(x)                       # 1回目で棄却されない部分（B(t1)=x*s1）
    up = lambda b, mean, var: N01.sf((b - mean) / math.sqrt(var))
    bA = brentq(lambda b: (f * up(b, x * s1, 1 - t1)).sum() - (al(1) - al(t1)), -2, 8)
    ra = up(bA, x * s1, 1 - t1)
    b2 = brentq(lambda b: (f * up(b, x * s1, t2 - t1)).sum() - (al(t2) - al(t1)), -2, 8)
    y, wy = nodes(-8 * math.sqrt(t2), b2)
    K = N01.pdf(y[None, :], loc=x[:, None] * s1, scale=math.sqrt(t2 - t1)) * wy[None, :]
    bB = brentq(lambda b: (f @ K @ up(b, y, 1 - t2)) - (al(1) - al(t2)), -2, 8)
    rb = up(b2, x * s1, t2 - t1) + K @ up(bB, y, 1 - t2)
    a0 = al(t1)
    d = rb - ra
    sw = x[1:][np.diff(np.sign(d)) != 0]
    return a0 + (f * ra).sum(), a0 + (f * rb).sum(), a0 + (f * np.maximum(ra, rb)).sum(), sw


for nm, al in (("0.025t", lambda t: .025 * t), ("0.025t^2", lambda t: .025 * t * t)):
    for t1, t2 in ((.5, .6), (.5, .75), (.3, .4)):
        print(nm, t1, t2, "固定A, 固定B, 適応, 案の切替点", *adaptive(al, t1, t2))

# ------------------------------------------------------------------ 付表5で再現できるか
head("付表5（e^x は x=0.01..1.00、常用対数は1桁小数刻み）の線形補間で出る値と本文の値")
E = {i: round(math.exp(i / 100), 4) for i in range(1, 101)}
E[0] = 1.0
LG = lambda v: round(math.log10(v), 4)


def ex(x):
    a = abs(x)
    k = 0
    while a > 1:
        a -= 1
        k += 1
    i = min(int(a * 100 + 1e-9), 99)
    y = E[i] + (a * 100 - i) * (E[i + 1] - E[i])
    y *= 2.7183**k
    return y if x >= 0 else 1 / y


def lg(v):
    lo = math.floor(v * 10 + 1e-9) / 10
    hi = round(lo + .1, 1)
    y = LG(lo) + (v - lo) / .1 * (LG(hi) - LG(lo))
    return 2.3026 * y


for x, bk in ((-.98, .3753), (-1.05, .350), (-.126, .882), (-.35, .705), (-.644, .525), (-.056, .946), (-.1667, .8465),
              (-.5667, .5674), (-1.0667, .3442), (-.672, .511), (.302, 1.353), (2.98, 19.69), (1.335, 3.80), (1.388, 4.01),
              (1.463, 4.32), (1.031, 2.80), (1.896, 6.66), (-.0077, .992), (.1677, 1.183), (-.276, .759), (.036, 1.037)):
    print("e^%s" % x, round(ex(x), 4), bk, round(math.exp(x), 4))
for v, bk in ((.7, -.3567), (2, .6931), (5, 1.6094), (9, 2.1972), (1.3077, .2683), (.6923, -.3677), (.831, -.1849), (1.25, .2231)):
    print("log", v, round(lg(v), 4), bk, round(math.log(v), 4))
g = 2 * (34 * (lg(3.4) - lg(2.6)) + 18 * (lg(1.8) - lg(2.6)))
print("G2 を付表5（log 34, 18, 26）で", g)
print("付表の値だけの積和: log(34/26)", 2.3026 * (LG(3.4) - LG(2.6)), " log(18/26)", 2.3026 * (LG(1.8) - LG(2.6)),
      " log(60*64/(70*66))", 2.3026 * (LG(6) + LG(6.4) - LG(7) - LG(6.6)), " log(5/4)", 2.3026 * (LG(5) - LG(4)))
print("G2 で対数を4桁に丸めてから掛けると", 2 * (34 * .2683 - 18 * .3677))
