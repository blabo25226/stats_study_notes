"""既存教材監査 A12 の第三者検証。a12_check.py とは別に、分数・全列挙・別の表現式で計算し直す。
乱数は恒等式に入れるデータを選ぶためだけに使う（種は固定）。
"""
import math
import random
import re
from fractions import Fraction as F
from itertools import combinations, permutations, product
from pathlib import Path

import numpy as np
from scipy import integrate, optimize, stats

ROOT = Path(__file__).resolve().parents[4]
random.seed(20261224)
Q = stats.norm.sf
phi = stats.norm.pdf
C = math.comb


def head(s):
    print("\n== " + s)


# ============================================================ 1. 指摘の反証
head("F1/I3: E[p^(1-p^)] の比、ペア層での棄却確率（二項の全列挙）")
for n1, n2, p in ((1, 1, F(1, 3)), (3, 5, F(2, 7)), (2, 6, F(1, 2))):
    N = n1 + n2
    e = sum(C(N, x) * p**x * (1 - p)**(N - x) * F(x * (N - x), N * N) for x in range(N + 1))
    print(n1, n2, p, e / (p * (1 - p)), F(N - 1, N))
for s in (42, 400, 4000):
    B = stats.binom(s, .5)
    b = np.arange(s + 1)
    x = (2 * b - s)**2 / s
    print("不一致", s, " P(McNemar=CMH>3.841)", B.pmf(b)[x > 3.841].sum(), " P(Cochran>3.841)", B.pmf(b)[2 * x > 3.841].sum())
print("極限", 2 * Q(math.sqrt(3.841 / 2)))

head("F2: 2024年 医薬 問1〔1-2〕の感度・特異度から。台形の面積と P(X>Y)")
se = [F(1), F(9, 10), F(3, 5), F(0)]
fp = [F(1), F(3, 5), F(3, 20), F(0)]
px = [se[i] - se[i + 1] for i in range(3)]
py = [fp[i] - fp[i + 1] for i in range(3)]
area = sum((fp[i] - fp[i + 1]) * (se[i] + se[i + 1]) / 2 for i in range(3))
gt = sum(px[i] * py[j] for i in range(3) for j in range(i))
eq = sum(a * b for a, b in zip(px, py))
print("面積", float(area), " P(X>Y)", float(gt), " P(X=Y)", float(eq), " 和", float(gt + eq / 2))

head("F5: 完備十分統計量の関数が分散無限大でも、不偏推定量の2次モーメントの下限になるか（イェンセン）")
print("E[d^2] >= E[E[d|T]^2] は [0,inf] で成り立つので、分散の有限性は不等式には要らない（計算なし）")

head("I1: 残差の2乗和。重み (1-r/N)(1-c/N) をつけると X^2 に戻る")
for O in ([[20, 10], [15, 25]], [[20, 10, 15], [12, 18, 9], [8, 14, 22]]):
    N = sum(map(sum, O))
    r = [sum(a) for a in O]
    c = [sum(a) for a in zip(*O)]
    X2 = D2 = Wt = F(0)
    for i in range(len(r)):
        for j in range(len(c)):
            E = F(r[i] * c[j], N)
            w = (1 - F(r[i], N)) * (1 - F(c[j], N))
            d2 = (O[i][j] - E)**2 / (E * w)
            X2 += (O[i][j] - E)**2 / E
            D2 += d2
            Wt += w * d2
    print("X2", float(X2), "Σd^2", float(D2), "Σw d^2 = X2", Wt == X2)

head("M2: G^2")
print("真値", 2 * (34 * math.log(34 / 26) + 18 * math.log(18 / 26)))

head("M3: A→M→Y だけの無作為化試験。併合表は総合効果、M で層別すると効果0")
pm = {0: F(3, 5), 1: F(1, 5)}
pyM = {0: F(1, 10), 1: F(1, 2)}
for a in (0, 1):
    print("A =", a, " P(Y=1)", pm[a] * pyM[1] + (1 - pm[a]) * pyM[0], " P(Y=1|M=0,1)", pyM[0], pyM[1])

head("M4: 中間結果を見て追加解析を決めるときの第1種の過誤（scipy の適応積分）")
al = lambda t: .025 * t * t
t1, t2 = .5, .75
c1 = stats.norm.isf(al(t1))
r1, r2, r12 = math.sqrt(t1), math.sqrt(t1 / t2), math.sqrt(t2)
q = lambda f, a, b: integrate.quad(f, a, b, epsabs=1e-9, limit=100)[0]
g = lambda c, r: q(lambda x: phi(x) * Q((c - r * x) / math.sqrt(1 - r * r)), -8, c1)
cA = optimize.brentq(lambda c: g(c, r1) - (al(1) - al(t1)), 0, 6)
c2 = optimize.brentq(lambda c: g(c, r2) - (al(t2) - al(t1)), 0, 6)
XG, WG = np.polynomial.legendre.leggauss(80)


def rejB(x, c3):
    """Z(t1)=x のとき、t2 で棄却、または t2 で棄却されず t=1 で棄却する条件付き確率"""
    sd = math.sqrt(1 - r2 * r2)
    lo, hi = r2 * x - 9 * sd, c2
    p2 = Q((c2 - r2 * x) / sd)
    if hi <= lo:
        return p2
    y = (hi - lo) / 2 * XG + (hi + lo) / 2
    w = (hi - lo) / 2 * WG
    return p2 + (w * phi((y - r2 * x) / sd) / sd * Q((c3 - r12 * y) / math.sqrt(1 - t2))).sum()


rejA = lambda x: Q((cA - r1 * x) / math.sqrt(1 - t1))
c3 = optimize.brentq(lambda c: q(lambda x: phi(x) * rejB(x, c), -8, c1) - (al(1) - al(t1)), 0, 6)
sw = optimize.brentq(lambda x: rejB(x, c3) - rejA(x), 0, c1 - .05)
A = al(t1) + q(lambda x: phi(x) * rejA(x), -8, c1)
Bt = al(t1) + q(lambda x: phi(x) * rejB(x, c3), -8, c1)
ad = al(t1) + q(lambda x: phi(x) * rejA(x), -8, sw) + q(lambda x: phi(x) * rejB(x, c3), sw, c1)
print("c1, cA, c2, c3", c1, cA, c2, c3, "\n切替点", sw, " 固定A", A, " 固定B", Bt, " 適応", ad)

head("M5: 例題7.2 の条件付き最尤推定（非心超幾何の全列挙）")
tabs = [(6, 4, 30, 160), (40, 50, 60, 250), (20, 30, 15, 85)]


def mom(tb, b):
    a_, b_, c_, d_ = tb
    n1, n0, m = a_ + b_, c_ + d_, a_ + c_
    ks = range(max(0, m - n0), min(n1, m) + 1)
    lw = [math.log(C(n1, k)) + math.log(C(n0, m - k)) + k * b for k in ks]
    mx = max(lw)
    w = [math.exp(v - mx) for v in lw]
    s = sum(w)
    mu = sum(k * v for k, v in zip(ks, w)) / s
    return mu, sum((k - mu)**2 * v for k, v in zip(ks, w)) / s


bh = optimize.brentq(lambda b: sum(t[0] - mom(t, b)[0] for t in tabs), 0, 4)
print("psi", math.exp(bh), "情報量", sum(mom(t, bh)[1] for t in tabs), "分散", 1 / sum(mom(t, bh)[1] for t in tabs))
print("beta=0 の ΣV", sum(mom(t, 0)[1] for t in tabs), "Peto", math.exp(sum(t[0] - mom(t, 0)[0] for t in tabs) / sum(mom(t, 0)[1] for t in tabs)))

head("M6: 1対1のペアで粗RR=MH RR が恒等式か（層ごとのRRが不均一な無作為データ200組）")
ok = 0
for _ in range(200):
    pr = [(random.random() < random.random(), random.random() < random.random()) for _ in range(30)]
    sa, sc = sum(x for x, _ in pr), sum(y for _, y in pr)
    if sc:
        ok += (sum(F(int(x), 2) for x, _ in pr) / sum(F(int(y), 2) for _, y in pr) == F(sa, sc))
    else:
        ok += 1
print("成立", ok, "/ 200")

head("M1: 付表5の実際の数値だけで、本文が「付表より」とした値を再現する")
txt = (ROOT / "統計検定1級出題表" / "統計検定1級_付表数値表.md").read_text(encoding="utf-8")
t5 = txt[txt.index("## 付表5"):]
ex_s, lg_s = t5.split("### 常用対数")
cells = lambda s: [float(v) for ln in s.splitlines() if re.match(r"\|\s*\d", ln) for v in ln.strip().strip("|").split("|")]
EX = {0.0: 1.0}
v = cells(ex_s)
EX.update({v[i]: v[i + 1] for i in range(0, len(v), 2)})
LG = {}
v = cells(lg_s)
LG.update({v[i]: v[i + 1] for i in range(0, len(v), 2)})
print("付表5の個数", len(EX) - 1, len(LG), " x<0 または x>1 の行:", [k for k in EX if k < 0 or k > 1])


def etab(x):
    a, k = abs(x), 0
    while a > 1 + 1e-12:
        a, k = a - 1, k + 1
    lo = math.floor(a * 100 + 1e-9) / 100
    hi = min(round(lo + .01, 2), 1.0)
    y = EX[round(lo, 2)] + (a - lo) / .01 * (EX[hi] - EX[round(lo, 2)])
    y *= EX[1.0]**k
    return y if x >= 0 else 1 / y


for x, bk in ((-.98, "0.3753"), (.98, "2.6645"), (-1.05, "0.350"), (-.126, "0.882"), (-.35, "0.705"), (-.644, "0.525"), (-.056, "0.946"),
              (-.1667, "0.8465"), (-.5667, "0.5674"), (-1.0667, "0.3442"), (-1, "0.3679"), (-.3, "0.7408"), (-2, "0.1353"),
              (-.672, "0.511"), (.302, "1.353"), (2.98, "19.69"), (1.335, "3.80"), (1.388, "4.01"), (1.463, "4.32"),
              (1.031, "2.80"), (1.896, "6.66"), (-.0077, "0.992"), (.1677, "1.183"), (-.276, "0.759"), (.036, "1.037")):
    y = f"{etab(x):.{len(bk.split('.')[1])}f}"
    direct = x > 0 and abs(x * 100 - round(x * 100)) < 1e-9 and x <= 1
    print(f"e^{x}: 付表で {y}  本文 {bk}  {'直接載っている' if direct else '換算が必要'}{'' if y == bk else '  ←末位が違う'}")
L = lambda a: LG[a] * 2.3026
for nm, y, bk in (("log0.7", L(.7), "-0.3567"), ("log2", L(2.), "0.6931"), ("log5", L(5.), "1.6094"), ("log9", L(9.), "2.1972"),
                  ("log(34/26)", L(3.4) - L(2.6), "0.2683"), ("log(18/26)", L(1.8) - L(2.6), "-0.3677"),
                  ("log0.831", L(6.) + L(6.4) - L(7.) - L(6.6), "-0.1849"), ("log1.25", L(5.) - L(4.), "0.2231")):
    print(nm, f"付表で {y:.4f}  本文 {bk}")
print("log0.831 を 0.8 と 0.9 で補間", 2.3026 * (LG[.8] + .31 * (LG[.9] - LG[.8])))
for l in (-.1866, -.1847, -.1849):
    print("  その値での OR の区間", math.exp(l - .487), math.exp(l + .487))
print("G^2 を付表5で", 2 * 2.3026 * (34 * (LG[3.4] - LG[2.6]) + 18 * (LG[1.8] - LG[2.6])))

# ============================================================ 2. 「一致」とされた公式集の解き直し
head("公式集 9,16,17,19,24: 監査担当と違う大きさで全列挙（分数）")
N, K, n = 11, 7, 4
pm = {x: F(C(K, x) * C(N - K, n - x), C(N, n)) for x in range(max(0, n - N + K), min(n, K) + 1)}
mu = sum(x * w for x, w in pm.items())
va = sum(x * x * w for x, w in pm.items()) - mu**2
p = F(K, N)
print("超幾何", mu == n * p, va == n * p * (1 - p) * F(N - n, N - 1))
n = 10
W = [sum(j + 1 for j in range(n) if m >> j & 1) for m in range(2**n)]
print("W+", F(sum(W), len(W)) == F(n * (n + 1), 4), F(sum(w * w for w in W), len(W)) - F(sum(W), len(W))**2 == F(n * (n + 1) * (2 * n + 1), 24))
m, n = 4, 6
R = [sum(c) for c in combinations(range(1, m + n + 1), m)]
E = F(sum(R), len(R))
print("R_X", E == F(m * (m + n + 1), 2), F(sum(r * r for r in R), len(R)) - E**2 == F(m * n * (m + n + 1), 12))
okU = all(sum(c) - m * (m + 1) // 2 == sum(x > y for x in c for y in set(range(1, m + n + 1)) - set(c)) for c in combinations(range(1, m + n + 1), m))
print("U=R_X-m(m+1)/2 = #{X>Y}", okU)
n, pi, pj = 5, F(1, 4), F(1, 3)
s1 = s2 = cv = F(0)
for a in range(n + 1):
    for b in range(n + 1 - a):
        w = F(math.factorial(n), math.factorial(a) * math.factorial(b) * math.factorial(n - a - b)) * pi**a * pj**b * (1 - pi - pj)**(n - a - b)
        s1, s2, cv = s1 + a * w, s2 + b * w, cv + a * b * w
print("多項の共分散", cv - s1 * s2 == -n * pi * pj)
x = [F(2), F(3), F(7), F(11), F(12)]
b = [sum(t) / 5 for t in product(x, repeat=5)]
mb = sum(b) / len(b)
xb = sum(x) / 5
print("ブートストラップ", mb == xb, sum(t * t for t in b) / len(b) - mb**2 == sum((t - xb)**2 for t in x) / 25)

head("公式集 14: 射影の分数計算（tr(I-H)=n-p, HX=X）と、Cov(beta^, 残差)=0")
import sympy as sp
X = sp.Matrix([[1, 0, 2], [1, 1, 0], [1, 2, 5], [1, 4, 1], [1, 7, 3], [1, 9, 9]])
G = (X.T * X).inv()
H = X * G * X.T
print((sp.eye(6) - H).trace(), H * X == X, G * X.T * (sp.eye(6) - H) == sp.zeros(3, 6))

head("公式集 4: 対数正規の AUC（正確に正規なら等号）、20: E[X^r]")
mx, my, sx, sy = .8, .2, .5, .9
val = integrate.quad(lambda u: stats.norm.pdf(u, mx, sx) * stats.norm.cdf(u, my, sy), -8, 8)[0]
roc = integrate.quad(lambda u: Q((my + sy * stats.norm.isf(u) - mx) / sx), 0, 1)[0]
print(val, roc, stats.norm.cdf((mx - my) / math.hypot(sx, sy)))
for r in (1, 2, 2.5):
    print(r, integrate.quad(lambda u: math.exp(r * u) * stats.norm.pdf(u, .3, .7), -10, 12)[0], math.exp(r * .3 + r * r * .49 / 2))

head("公式集 6: TOST と信頼区間の判定が一致するか（1万組）。境界 delta=Delta での水準")
tc = stats.t.ppf(.95, 15)
bad = 0
for _ in range(10000):
    d, s = random.uniform(-.4, .4), random.uniform(.01, .3)
    bad += ((d + .2231) / s > tc and (d - .2231) / s < -tc) != (d - tc * s > -.2231 and d + tc * s < .2231)
print("不一致", bad)

# ============================================================ 3. 「一致」とされたミニ版の解き直し
head("第2・3章: 例題のスコア・情報量（分数）、部分尤度の数値微分")
g1 = [(3, 0), (6, 1), (8, 0), (10, 1), (12, 1)]
g2 = [(1, 1), (2, 1), (4, 1), (5, 0), (7, 1)]
al2 = [(t, e, 0) for t, e in g1] + [(t, e, 1) for t, e in g2]


def lpl(b, data):
    return sum(b * z - math.log(sum(math.exp(b * zz) for tt, _, zz in data if tt >= t)) for t, e, z in data if e)


U = V = F(0)
for t, e, z in al2:
    if e:
        rs = [zz for tt, _, zz in al2 if tt >= t]
        q_ = F(sum(rs), len(rs))
        U, V = U + z - q_, V + q_ * (1 - q_)
h = 1e-4
print("U", U, float(U), "I", V, float(V), "U^2/I", float(U * U / V), " 数値微分", (lpl(h, al2) - lpl(-h, al2)) / 2 / h,
      -(lpl(h, al2) - 2 * lpl(0, al2) + lpl(-h, al2)) / h**2)

head("第4章: KM を自己整合（打ち切りの重みを右へ配り直す方法）で計算。2019年の RMST")


def redistribute(data):
    d = sorted(data, key=lambda z: (z[0], -z[1]))
    w = [F(1, len(d))] * len(d)
    for i, (t, e) in enumerate(d):
        if not e and i + 1 < len(d):
            for j in range(i + 1, len(d)):
                w[j] += w[i] / (len(d) - i - 1)
            w[i] = F(0)
    return lambda t: 1 - sum(wi for wi, (tt, e) in zip(w, d) if e and tt <= t)


S = redistribute([(11, 1), (22, 0), (8, 1), (11, 0), (17, 1), (11, 1)])
print("S(8,11,17)", S(8), S(11), S(17))
S = redistribute([(10, 1), (13, 1), (18, 0), (19, 1), (23, 0)])
print("2019", S(10), S(13), S(19), "RMST(20)", float(10 + 3 * S(10) + 6 * S(13) + S(19)), "3/83", 3 / 83)

head("第5章: CIF を打ち切り確率の逆数重み（IPCW）で計算。定数ハザードの F1 は積分")


def ipcw(data):
    n = len(data)
    G = lambda t: math.prod([1 - F(sum(tt == s and j == 0 for tt, j in data), sum(tt >= s for tt, _ in data)) for s in sorted({a for a, j in data if j == 0}) if s < t] or [F(1)])
    return lambda t, k: sum(1 / G(tt) for tt, j in data if j == k and tt <= t) / n


for nm, dt, ts in (("例題", [(9, 1), (3, 2), (14, 0), (5, 1), (16, 1), (10, 2), (7, 0), (12, 1)], (5, 9, 10, 12, 16)),
                   ("2021", [(6, 2), (14, 1), (16, 0), (12, 1), (8, 0), (4, 2), (10, 1), (18, 1)], (4, 6, 10, 12, 14, 18))):
    f = ipcw(dt)
    print(nm, [(t, float(f(t, 1)), float(f(t, 2))) for t in ts])
for l1, l2 in ((.03, .07), (.03, .17)):
    print(integrate.quad(lambda u: l1 * math.exp(-(l1 + l2) * u), 0, 10)[0])

head("第7章: 粗表・層別の X, X_C, CMH を行列式の形で。2017年・2021年・2022年")
f = lambda a, b, c, d: (F(a * d - b * c, a + b + c + d), F((a + b) * (c + d) * (a + c) * (b + d), (a + b + c + d)**3))


def XC(ts):
    y = [f(*t) for t in ts]
    s = sum(u for u, _ in y)
    vc = sum(v * F(sum(t), sum(t) - 1) for (_, v), t in zip(y, ts))
    return float(s * s / sum(v for _, v in y)), float(s * s / vc), float(s / vc), float(vc)


print("例題 粗", XC([(60, 70, 66, 64)])[0], "層別", XC([(24, 6, 60, 40), (36, 64, 6, 24)])[:2])
print("2021 粗", XC([(59, 71, 60, 65)])[0], "層別", XC([(25, 5, 55, 45), (34, 66, 5, 20)])[:2])
b17, v17 = XC([(5, 5, 35, 270), (67, 55, 56, 277), (24, 44, 18, 119)])[2:]
print("2017", b17, v17, [math.exp(b17 + k * 1.96 / math.sqrt(v17)) for k in (0, -1, 1)])
print("例題7.3", 2100 / 800, F(2100 * 997900 // 997900 * (10**6 - 800), 800 * (10**6 - 2100)).__float__(), 1800 / 500, (2100 / 800) / (12200 / 12000))

head("第8章: 分散分析ゲートで真の帰無仮説が2つ残るときの FWER、Simes、対比の相関")
biv = q(lambda x: phi(x) * (stats.norm.cdf((1.96 - .5 * x) / math.sqrt(.75)) - stats.norm.cdf((-1.96 - .5 * x) / math.sqrt(.75))), -1.96, 1.96)
print("mu0=mu1=mu2, mu3 が遠い（同数）: FWER ->", 1 - biv)
a = F(1, 20)
print("Simes の棄却確率", 1 - (1 - a / 2)**2 + (a / 2)**2)
u, w = np.array([-3, -1, 1, 3]), np.array([-3, 1, 1, 1])
print("対比の相関", u @ w / math.sqrt((u @ u) * (w @ w)), 3 / math.sqrt(15))
Sg = np.diag([1 / 20] * 4) + 1 / 40
print("Corr(Zj,Zk)", Sg[0, 1] / Sg[0, 0])

head("第9章: z2 を1次元積分で。2回とも1.96のときの過誤確率。2017年の z1")
g2 = lambda c, z, r: q(lambda x: phi(x) * Q((c - r * x) / math.sqrt(1 - r * r)), -9, z)
z1 = stats.norm.isf(.00625)
print("z1", z1, "z2", optimize.brentq(lambda c: g2(c, z1, math.sqrt(.5)) - .01875, 1, 4), "1.96を2回", Q(1.96) + g2(1.96, 1.96, math.sqrt(.5)), "2017", stats.norm.isf(.008))

head("第10章: 区間の端点と t の値")
for d, s, n, tt in ((.08, .2, 16, 1.753), (-.12, .3, 12, 1.796), (.1, .5, 10, 1.833), (-.1, .26, 20, 1.729)):
    h = tt * s / math.sqrt(n)
    print(n, round(stats.t.isf(.05, n - 1), 3), (d - h, d + h), (math.exp(d - h), math.exp(d + h)))

# ============================================================ 4. 索引のリンク先（監査担当が一部未確認とした例題）
head("順位相関係数: n=5 の全列挙、n=6 の分散")
P5 = list(permutations(range(1, 6)))
D2 = [sum((i + 1 - s)**2 for i, s in enumerate(p)) for p in P5]
inv = lambda p: sum(p[i] > p[j] for i in range(len(p)) for j in range(i + 1, len(p)))
print("P(rs>=.8)", F(sum(d <= 4 for d in D2), 120), " P(tau>=.6)", F(sum(inv(p) <= 2 for p in P5), 120))
P6 = list(permutations(range(1, 7)))
r6 = [1 - F(6 * sum((i + 1 - s)**2 for i, s in enumerate(p)), 210) for p in P6]
t6 = [1 - F(2 * inv(p), 15) for p in P6]
print("Var(rs)", sum(r * r for r in r6) / 720, F(1, 5), " Var(tau)", sum(r * r for r in t6) / 720, F(2 * 17, 9 * 6 * 5))

head("KS 検定: D5=0.58 の P 値、5%点、D_{3,3} の分布")
u5 = [.05, .12, .30, .38, .42]
D5 = max(max((i + 1) / 5 - u, u - i / 5) for i, u in enumerate(u5))
print(D5, "P", stats.kstwo.sf(D5, 5), "5%点", stats.kstwo.isf(.05, 5), "漸近の5%点", stats.kstwobign.isf(.05))
cnt = {}
for c in combinations(range(6), 3):
    s = np.cumsum([1 if i in c else -1 for i in range(6)])
    cnt[int(abs(s).max())] = cnt.get(int(abs(s).max()), 0) + 1
print("max|S| の度数", cnt)

head("分割表の残差と連続修正: 2つの例題")
N = 100
X2 = F(N * 400**2, 50 * 50 * 16 * 84)
XY = F(N * 350**2, 50 * 50 * 16 * 84)
print(float(X2), float(XY), 2 * Q(math.sqrt(X2)), 2 * Q(math.sqrt(XY)), "Fisher", stats.fisher_exact([[12, 38], [4, 46]])[1])
print(4 / math.sqrt(8), 4 / math.sqrt(8 * .5 * .84), " 二項(22) 両側P", 2 * stats.binom.cdf(6, 22, .5), (6 - 11) / math.sqrt(5.5), 4.5 / math.sqrt(5.5))
print("Bin(20,1/2) P(X<=7)", stats.binom.cdf(7, 20, .5))

head("マンテル・ヘンツェル法: 問題1・2 とリスク差の併合")
ts = [(10, 20, 5, 25), (6, 14, 3, 17)]
c_, cm, bt, vv = XC(ts)
print("CMH", cm, "Cochran", c_, "Peto", math.exp(bt), math.exp(bt - 1.96 / math.sqrt(vv)), math.exp(bt + 1.96 / math.sqrt(vv)),
      "MH", float(sum(F(a * d, a + b + c + d) for a, b, c, d in ts) / sum(F(b * c, a + b + c + d) for a, b, c, d in ts)))
print("ペア", 225 / 35, 450 / 35, 37 / 22)
v1, v2 = F(24, 5000) + F(16, 5000), F(21, 10000) + F(16, 12000)
w1, w2 = 1 / v1, 1 / v2
th = (w1 * F(1, 5) + w2 * F(1, 10)) / (w1 + w2)
tot = w1 * F(1, 25) + w2 * F(1, 100)
print("RD", float(th), 1 / math.sqrt(w1 + w2), "全体", float(tot), "共通", float(th**2 * (w1 + w2)), "Q", float(tot - th**2 * (w1 + w2)), "Var logRR", F(1, 20) - F(1, 50) + F(1, 10) - F(1, 50))

head("尤度比検定・スコア検定・ワルド検定の例題")
print(2 * (16 * math.log(1.6) + 4 * math.log(.4)), 7.5**2 / (50 * .375 * .625), 3 / math.sqrt(1.5), math.exp(-.694), math.exp(-.106), math.exp(-.4))
