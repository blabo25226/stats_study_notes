"""SV3 第9章の数値・有限の反例・恒等式の検算。失敗すれば非0で終わる。"""
import math
from fractions import Fraction as Q
from itertools import product

import numpy as np

exp, log, sqrt = math.exp, math.log, math.sqrt


def near(x, y, tol):
    assert abs(x - y) <= tol, (x, y)


# ---- 冒頭の表と命題（2種類の患者） ----
def share(t, a):
    r = 0.5 ** a
    lo, hi = exp(-0.1 * r * t), exp(-1.9 * r * t)
    return hi / (lo + hi)


def m2(s):
    lo, hi = exp(-0.1 * s), exp(-1.9 * s)
    return (0.1 * lo + 1.9 * hi) / (lo + hi)


def rho(t):
    return 0.5 * m2(0.5 * t) / m2(t)


for t, c, d, r in [(0, .5, .5, .5), (1, .142, .289, .87), (2, .027, .142, 1.20)]:
    near(share(t, 0), c, 5e-4)
    near(share(t, 1), d, 5e-4)
    near(rho(t), r, 5e-3)


def f(x):
    return 1.9 * x**3 + 3.7 * x**2 - 1.7 * x + 0.1


for t in np.linspace(0.001, 8, 4000):
    assert (rho(t) > 1) == (f(exp(-0.9 * t)) < 0)
assert f(0) > 0 and f(1) > 0 and f(0.2) < 0
near(f(0.2), -0.0768, 5e-5)
near(f(0.1653), -0.071, 5e-4)


def root(lo, hi):
    for _ in range(80):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if (f(mid) > 0) == (f(lo) > 0) else (lo, mid)
    return lo


x2, x1 = root(0, 0.2), root(0.2, 1)
near(-log(x1) / 0.9, 1.26, 5e-3)
near(-log(x2) / 0.9, 2.96, 5e-3)
for t in np.linspace(0, 30, 601):
    assert 0.5 * (exp(-0.05 * t) + exp(-0.95 * t)) >= 0.5 * (exp(-0.1 * t) + exp(-1.9 * t)) - 1e-15

# ---- 4人の例、標準化の例題 ----
T0, T1 = [1, 2, 3, 4], [3, 2, 4, 4]
assert Q(sum(t > 2 for t in T1) - sum(t > 2 for t in T0), 4) == Q(1, 4)
assert Q(sum(min(t, 3) for t in T0), 4) == Q(9, 4) and Q(sum(min(t, 3) for t in T1), 4) == Q(11, 4)
e = [Q(1, 5), Q(4, 5)]
S = {0: [Q(8, 10), Q(3, 10)], 1: [Q(9, 10), Q(5, 10)]}
std = {a: (S[a][0] + S[a][1]) / 2 for a in (0, 1)}
assert std[1] == Q(7, 10) and std[0] == Q(55, 100)
crude = {}
for a in (0, 1):
    w = [(e[x] if a else 1 - e[x]) / 2 for x in (0, 1)]
    crude[a] = sum(w[x] * S[a][x] for x in (0, 1)) / sum(w)
assert crude[1] == Q(58, 100) and crude[0] == Q(70, 100)


# ---- 離散の打ち切り（例題と演習B1） ----
def km(rows, weight):
    """rows: (x, time, event, count)。同時刻はイベントが打ち切りより先。"""
    s = Q(1)
    for u in (1, 2):
        risk = sum(n * weight(x, u) for x, t, d, n in rows if t >= u)
        ev = sum(n * weight(x, u) for x, t, d, n in rows if t == u and d)
        s *= 1 - Q(ev) / Q(risk)
    return s


# 例題: x=0: S(1)=.9,S(2)=.8、x=1: .6,.3。x=1 の半分は時刻1の直後に打ち切り（各1000人）
rows = [(0, 1, 1, 100), (0, 2, 1, 100), (0, 3, 0, 800),
        (1, 1, 1, 400), (1, 1, 0, 300), (1, 2, 1, 150), (1, 3, 0, 150)]
near(float(km(rows, lambda x, u: 1)), 0.594, 5e-4)
assert km(rows, lambda x, u: 1) == Q(3, 4) * Q(19, 24)
assert km(rows, lambda x, u: 2 if (x == 1 and u == 2) else 1) == Q(55, 100)

B1 = [(0, 1, 1, 20), (0, 2, 1, 20), (0, 3, 0, 160),
      (1, 1, 1, 40), (1, 1, 0, 30), (1, 2, 1, 10), (1, 3, 0, 20)]
assert km(B1, lambda x, u: 1) == Q(4, 5) * Q(6, 7)
assert km(B1, lambda x, u: [2, 4][x]) == Q(5, 8)
assert km(B1, lambda x, u: [2, 4][x] * (2 if x == 1 and u == 2 else 1)) == Q(3, 5)

# ---- 反例（G(t-)>0 だけを外す） ----
w1, w2 = {1: .5, 2: .5}, {1: .5, 3: .5}


def observed(w, c=1.5):
    out = {}
    for t, p in w.items():
        k = (min(t, c), t <= c)
        out[k] = out.get(k, 0) + p
    return out


assert observed(w1) == observed(w2)
assert sum(p for t, p in w1.items() if t > 2) == 0 and sum(p for t, p in w2.items() if t > 2) == .5


# ---- 離散時間で標準化・重み・AIPW（打ち切りあり）の恒等式 ----
def simulate_identities(seed):
    rng = np.random.default_rng(seed)
    K, t = 4, 3
    px = rng.dirichlet([3, 3])
    pi = rng.uniform(.2, .8, 2)                     # P(A=1|x)
    haz = rng.uniform(.05, .5, (2, 2, K))           # (a, x, u)
    cz = rng.uniform(.05, .4, (2, 2, K))            # 打ち切り（u の直後に起こる）
    cz[:, :, -1] = 1
    hb = rng.uniform(.05, .5, (2, 2, K))            # 誤った結果モデル
    a = 1
    S = lambda h, x, u: float(np.prod(1 - h[a, x, :u]))
    G = lambda c, x, u: float(np.prod(1 - c[a, x, :u - 1]))   # P(C>=u)
    truth = sum(px[x] * S(haz, x, t) for x in range(2))
    pa = [pi[x] for x in range(2)]

    def expect(fun):
        tot = 0.0
        for x in range(2):
            pT = [S(haz, x, u - 1) - S(haz, x, u) for u in range(1, K + 1)] + [S(haz, x, K)]
            pC = [G(cz, x, u) - G(cz, x, u + 1) for u in range(1, K + 1)]
            for (i, p), (j, q) in product(enumerate(pT), enumerate(pC)):
                T, C = i + 1, j + 1
                tot += px[x] * pa[x] * p * q * fun(x, min(T, C), T <= C)
        return tot

    # 定理(b) と (c)
    near(expect(lambda x, y, d: (d and y <= t) / (pa[x] * G(cz, x, y))), 1 - truth, 1e-12)
    near(expect(lambda x, y, d: (y > t) / (pa[x] * G(cz, x, t + 1))), truth, 1e-12)
    # 定理(a) 重みつきハザード
    for u in range(1, t + 1):
        num = expect(lambda x, y, d: (d and y == u) / (pa[x] * G(cz, x, u)))
        den = expect(lambda x, y, d: (y >= u) / (pa[x] * G(cz, x, u)))
        lam = lambda v: sum(px[x] * S(haz, x, v) for x in range(2))
        near(num / den, 1 - lam(u) / lam(u - 1), 1e-12)

    def aipw(hm, pm, cm):
        tot = 0.0
        for x in range(2):
            def phi(xx, y, d):
                s = 0.0
                for u in range(1, t + 1):
                    dM = (d and y == u) - (y >= u) * hm[a, xx, u - 1]
                    s += dM / (S(hm, xx, u) * G(cm, xx, u))
                return -S(hm, xx, t) * s / pm[xx]
            tot += expect(lambda xx, y, d: phi(xx, y, d) if xx == x else 0.0)
            tot += px[x] * S(hm, x, t)
        return tot

    cb = rng.uniform(.05, .4, (2, 2, K))
    pb = rng.uniform(.2, .8, 2)
    near(aipw(haz, pb, cb), truth, 1e-12)      # 結果モデルが正しい
    near(aipw(hb, pa, cz), truth, 1e-12)       # pi と G が正しい
    assert abs(aipw(hb, pb, cb) - truth) > 1e-4
    # 打ち切りなしへの還元（命題）
    for T in range(1, K + 2):
        val = -S(haz, 0, t) * sum(((T == u) - (T >= u) * haz[a, 0, u - 1]) / S(haz, 0, u) for u in range(1, t + 1))
        near(val, (T > t) - S(haz, 0, t), 1e-12)


for seed in range(5):
    simulate_identities(seed)

# ---- 併合できないこと・加法ハザード ----
V, beta = np.array([0.3, 2.0]), -0.7


def m(s, v=V):
    w = np.exp(-s * v)
    return float((v * w).sum() / w.sum())


for s in np.linspace(.01, 20, 400):
    ratio = exp(beta) * m(exp(beta) * s) / m(s)
    assert ratio > exp(beta)
    assert exp(-beta) * m(exp(-beta) * s) / m(s) < exp(-beta)
    L = lambda u: float(np.mean(np.exp(-u * V)))
    assert exp(beta) < log(L(exp(beta) * s)) / log(L(s)) < 1
near(exp(beta) * m(exp(beta) * 1e-9) / m(1e-9), exp(beta), 1e-8)
for t in [0, .5, 1, 3]:
    S1 = (exp(-t) + exp(-3 * t)) / 2
    d1 = (exp(-t) + 3 * exp(-3 * t)) / 2 / S1
    near(d1 - 1, 2 / (1 + exp(2 * t)), 1e-12)
near(2 / (1 + 7.389), 0.238, 5e-4)

# ---- 橋：2状態モデル ----
def haz2(t, q, k=1.0):
    pg = exp(-q * t)
    pb = q * (exp(-q * t) - exp(-k * t)) / (k - q)
    return k * pb / (pg + pb)


for q in (2.0, 0.5):
    near(haz2(1e-6, q) / 1e-6, q, 1e-4)
    near(haz2(60, q), min(q, 1.0), 1e-6)
    # 前向き方程式
    h, pg, pb = 1e-5, lambda t: exp(-q * t), lambda t: q * (exp(-q * t) - exp(-t)) / (1 - q)
    near((pb(1 + h) - pb(1 - h)) / (2 * h), q * pg(1) - pb(1), 1e-8)
near(haz2(1e-6, .5) / haz2(1e-6, 2), .25, 1e-4)
near(haz2(60, .5) / haz2(60, 2), .5, 1e-6)

# ---- 演習 ----
assert Q(6, 10) * Q(9, 10) + Q(4, 10) * Q(7, 10) == Q(82, 100)
assert Q(6, 10) * Q(8, 10) + Q(4, 10) * Q(5, 10) == Q(68, 100)
near((exp(-1) + exp(-1.5)) / 2, .2955, 5e-5)
near(exp(.2) * (exp(-1) + exp(-1.5)) / 2, .3609, 5e-5)
rg = lambda s: .5 * (1 + 2 * s) / (1 + s)
near(rg(1), .75, 1e-12); near(rg(4), .9, 1e-12); near(rg(1.5), .8, 1e-12)
p0, p1 = 1 / (1 + exp(3)), 1 / (1 + exp(1.5))
near(p0, .0474, 5e-5); near(p1, .1824, 5e-5)
near(.5 * (1 + 3 * p1) / (1 + 3 * p0), .677, 5e-4)   # 例題（Z=1,4）
# 演習9.6（Z=1,3）
q0, q1 = 1 / (1 + exp(2)), 1 / (1 + exp(1))
near(q0, .1192, 5e-5); near(q1, .2689, 5e-5)
near(1 + 2 * q0, 1.238, 5e-4); near(1 + 2 * q1, 1.538, 5e-4)
near(.5 * (1 + 2 * q1) / (1 + 2 * q0), .621, 5e-4)
# 左極限の例（S(1)=.6、半数が時刻1の直後に打ち切り）
S_1, G_minus, G_at = Q(6, 10), Q(1), Q(1, 2)
assert (1 - S_1) / G_minus == Q(4, 10) and (1 - S_1) / G_at == Q(8, 10)
assert S_1 * G_at == Q(3, 10) and S_1 * G_at / G_at == Q(6, 10)
# 観測の割合の例題（100人）：G(2-)=.5、H(2)=.4
G2m = (100 - Q(40) * 100 / 80) / 100
assert G2m == Q(1, 2) and Q(8, 10) * G2m == Q(4, 10)
# 演習9.2
mu1, mu0 = 1 + Q(8, 10) + Q(6, 10), 1 + Q(7, 10) + Q(4, 10)
assert mu1 - mu0 == Q(3, 10) and Q(6, 10) - Q(4, 10) == Q(2, 10)
# 演習9.5 の生存者の Z の平均（分散2のガンマ）
mg = lambda s: 1 / (1 + 2 * s)
assert mg(Q(3, 2)) == Q(1, 4) and mg(Q(3, 4)) == Q(2, 5) and Q(1, 2) * mg(Q(3, 4)) / mg(Q(3, 2)) == Q(4, 5)
# 単調な関数の補題の反例（右連続でない Q）
for n in (10, 1000):
    Qf, Qn = (lambda s: float(s > .5)), (lambda s, n=n: float(s > .5 + 1 / n))
    assert Qf(.5 + .5 / n) - Qn(.5 + .5 / n) == 1
for joint, harm in [({(1, 1): 3, (1, 2): 1, (2, 2): 2, (2, 3): 1, (3, 3): 3}, 0),
                    ({(1, 3): 4, (2, 1): 3, (3, 2): 3}, 6)]:
    for t, (q0, q1) in zip((1, 2, 3), ((4, 3), (3, 3), (3, 4))):
        assert sum(n for k, n in joint.items() if k[0] == t) == q0
        assert sum(n for k, n in joint.items() if k[1] == t) == q1
    assert sum(n for (u, v), n in joint.items() if v < u) == harm
# B5
tot = [0, 0, 0]
for x, A, Y in product((0, 1), repeat=3):
    pA = e[x] if A else 1 - e[x]
    s = S[A][x]
    p = Q(1, 2) * pA * (s if Y else 1 - s)
    tot[0] += p * (A * (Y - Q(1, 2)) / e[x] + Q(1, 2))
    tot[1] += p * (A * (Y - S[1][x]) / Q(1, 2) + S[1][x])
    tot[2] += p * A * Y / Q(1, 2)
assert tot == [Q(7, 10), Q(7, 10), Q(58, 100)], tot

# ---- 追加の例題 ----
assert Q(1) + Q(6,10) + Q(4,10) + Q(3,10) == Q(23,10) and 1 + Q(9,10) + Q(6,10) + Q(3,10) == Q(28,10)
assert (1 - Q(20,100)) * (1 - Q(10,40)) == Q(6,10)
assert Q(90+200,500) == Q(58,100) and Q(450+250,500+500) == Q(70,100)
# 打ち切りがある場合の二重ロバスト性（手計算の例）
F, Sx = [(Q(1,10), Q(1,10)), (Q(4,10), Q(3,10))], [(1, Q(9,10)), (1, Q(6,10))]
Sb = (Q(8,10), Q(64,100))
def dr(Gbar):
    vals = []
    for x in (0, 1):
        G = (1, Q(1,2) if x else 1)
        tot = sum(Q(G[u]) / Gbar[x][u] * (F[x][u] - Q(2,10) * Sx[x][u]) / Sb[u] for u in (0, 1))
        vals.append(-Sb[1] * tot + Sb[1])
    return vals
assert dr([(1, 1), (1, Q(1,2))]) == [Q(8,10), Q(3,10)]
bad = dr([(1, 1), (1, 1)])
assert bad[0] == Q(8,10) and bad[1] == Q(39,100) and sum(bad)/2 == Q(595,1000)
# 毎年のリスク
ratios = []
for k in range(1, 6):
    r = []
    for a in (0, 1):
        q = (0.05 * 0.5 ** a, 0.5 * 0.5 ** a)
        n = [500 * (1 - v) ** (k - 1) for v in q]
        r.append((n[0] * q[0] + n[1] * q[1]) / sum(n))
    ratios.append(r[1] / r[0])
for v, w in zip(ratios, (.50, .60, .74, .89, 1.02)):
    near(v, w, 5e-3)
# 同じ試験の3つの指標
c = lambda v, t=1.0: exp(-v * t)
near((c(.5) + c(2)) / 2 - (c(1) + c(4)) / 2, .178, 5e-4)
h0 = (c(1) + 4 * c(4)) / (c(1) + c(4)); h1 = .5 * (c(.5) + 4 * c(2)) / (c(.5) + c(2))
near(h0, 1.142, 5e-4); near(h1, .774, 5e-4); near(h1 / h0, .677, 5e-4)

# 標準化した RMST、要約の表
assert (Q(95,100)+Q(7,10))/2 == Q(825,1000) and (Q(9,10)+Q(6,10))/2 == Q(75,100)
assert Q(2,10)*Q(95,100)+Q(8,10)*Q(7,10) == Q(75,100) and Q(8,10)*Q(9,10)+Q(2,10)*Q(6,10) == Q(84,100)
Sm = lambda a, t: (exp(-0.1 * 0.5**a * t) + exp(-1.9 * 0.5**a * t)) / 2
for t, s0, s1, d, rr in [(1, .527, .669, .142, .87), (2, .421, .527, .107, 1.20), (3, .372, .459, .087, .99), (4, .335, .421, .085, .73)]:
    near(Sm(0, t), s0, 5e-4); near(Sm(1, t), s1, 5e-4); near(Sm(1, t) - Sm(0, t), d, 5e-4); near(rho(t), rr, 5e-3)
Rm = lambda r: ((1 - exp(-0.4 * r)) / (0.1 * r) + (1 - exp(-7.6 * r)) / (1.9 * r)) / 2
near(Rm(1), 1.91, 5e-3); near(Rm(.5), 2.33, 5e-3); near(Rm(.5) - Rm(1), .42, 5e-3)

# 重みによる RMST（離散の打ち切りの例、tau=2）: mu = 1 + S(1)
tot = Q(0)
for x, t, d, n in rows:
    xi = d or t >= 2
    if xi:
        R = min(t, 2)
        G = Q(1, 2) if (x == 1 and R == 2) else 1
        tot += Q(n * R) / G
assert tot / 2000 == 1 + Q(1, 2) * (Q(9, 10) + Q(6, 10))

for a, sh in ((0, (.5, .345, .217, .127, .071)), (1, (.5, .435, .372, .313, .259))):
    for k, v in enumerate(sh, 1):
        lo, hi = 500 * (1 - .05 * .5**a) ** (k - 1), 500 * (1 - .5 * .5**a) ** (k - 1)
        near(hi / (lo + hi), v, 5e-4)

# ---- 実験の理論値（本文の表） ----
import importlib.util, pathlib
spec = importlib.util.spec_from_file_location("sim", pathlib.Path(__file__).with_name("sim_ch09.py"))
sim = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sim)
th1 = sim.theory1()
th2, true = sim.theory2()
for k, v in zip(th1, (.604, 1.048, 1.130, .851, .739, .500, .085)):
    near(th1[k], v, 6e-4)
near(th2["naive"], .415, 6e-4); near(th2["iptw"], .530, 6e-4); near(true, .470, 6e-4)
print("check_ch09: すべて通過")
