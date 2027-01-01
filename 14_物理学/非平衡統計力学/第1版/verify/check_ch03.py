"""第3章の本文と解答の数値・恒等式・有限の反例を確かめる。不一致なら非0で終わる。
乱数は固定シードの総当たりの検査にだけ使う。"""
import itertools
import math
import sys

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import eigvalsh, expm, null_space

FAIL = []
N = 0


def ok(name, cond):
    global N
    N += 1
    if not cond:
        FAIL.append(name)
        print("NG", name)


def near(name, a, b, tol=1e-8):
    ok(f"{name}: {a} vs {b}", np.max(np.abs(np.asarray(a) - np.asarray(b))) <= tol)


def Qm(n, rates):
    Q = np.zeros((n, n))
    for (i, j), w in rates.items():
        Q[i, j] = w
    np.fill_diagonal(Q, -Q.sum(axis=1))
    return Q


def stat(Q):
    v = null_space(Q.T)
    assert v.shape[1] == 1
    return v[:, 0] / v[:, 0].sum()


def is_db(Q, p, tol=1e-9):
    F = p[:, None] * Q
    return np.max(np.abs(F - F.T)) < tol


rng = np.random.default_rng(1)


def cycle_cond(Q):
    """両向き、かつすべての単純閉路で正逆の積が一致。"""
    n = len(Q)
    A = (Q > 0)
    np.fill_diagonal(A, False)
    if not np.array_equal(A, A.T):
        return False
    for k in range(3, n + 1):
        for c in itertools.permutations(range(n), k):
            if c[0] != min(c) or not all(A[c[i], c[(i + 1) % k]] for i in range(k)):
                continue
            f = math.prod(Q[c[i], c[(i + 1) % k]] for i in range(k))
            b = math.prod(Q[c[(i + 1) % k], c[i]] for i in range(k))
            if abs(f - b) > 1e-9 * max(f, b):
                return False
    return True


# コルモゴロフの定理の総当たり（DB で作った率、壊した率、一方通行）
n_true = n_false = 0
for trial in range(300):
    n = int(rng.integers(3, 6))
    pi = rng.random(n) + 0.2
    S = rng.random((n, n)) * (rng.random((n, n)) < 0.7)
    S = np.triu(S, 1)
    for i in range(n - 1):
        S[i, i + 1] += 0.3
    S = S + S.T
    W = S / pi[:, None]
    kind = trial % 3
    if kind == 1:
        i, j = rng.integers(0, n, 2)
        if i != j and W[i, j] > 0:
            W[i, j] *= 2.5
    if kind == 2:
        W[n - 1, 0], W[0, n - 1] = 1.0, 0.0
    Q = W.copy()
    np.fill_diagonal(Q, 0)
    np.fill_diagonal(Q, -Q.sum(1))
    p = stat(Q)
    d, c = is_db(Q, p), cycle_cond(Q)
    ok(f"kolmogorov {trial}", d == c)
    n_true += d
    n_false += not d
    # 逆向きの過程: Q*, 3時刻の同時分布
    Qs = Q.T * p[None, :] / p[:, None]
    near("Q* exit", np.diag(Qs), np.diag(Q))
    near("Q* rows", Qs.sum(1), 0)
    near("Q* stat", p @ Qs, 0)
    if trial % 10 == 0:
        s, t = 0.37, 0.81
        P1, P2, R1, R2 = expm(Q * s), expm(Q * t), expm(Qs * s), expm(Qs * t)
        fwd = p[:, None, None] * P1[:, :, None] * P2[None, :, :]
        # (X_{T-t1},X_{T-t2},X_{T-t3}) = 逆順
        rev_of_X = np.transpose(p[:, None, None] * P2[:, :, None] * P1[None, :, :], (2, 1, 0))
        star = p[:, None, None] * R1[:, :, None] * R2[None, :, :]
        near("reversal 3 times", rev_of_X, star)
        ok("reversible iff DB", (np.max(np.abs(fwd - rev_of_X)) < 1e-10) == d)
print("kolmogorov cases", n_true, "db,", n_false, "not db")

# 反例
Q = Qm(3, {(0, 1): 1, (1, 0): 1, (1, 2): 1, (2, 1): 1, (2, 0): 1})
p = stat(Q)
near("oneway pi", p, [1 / 2, 1 / 3, 1 / 6])
near("oneway J31", p[2] * Q[2, 0] - p[0] * Q[0, 2], 1 / 6)

# 開きの2つの系
Qa = Qm(3, {(0, 1): 2.5, (1, 2): 2.5, (2, 0): 2.5, (1, 0): .5, (2, 1): .5, (0, 2): .5})
near("J cycle", (1 / 3) * (2.5 - .5), 2 / 3)
ev = np.linalg.eigvals(Qa)
near("ev cycle", sorted(ev.imag), [-math.sqrt(3), 0, math.sqrt(3)])
near("ev re", sorted(ev.real), [-4.5, -4.5, 0])
for a, b, t in [(2.5, .5, .5), (1.5, 1.5, .7), (3, 1, .2)]:
    Q = Qm(3, {(0, 1): a, (1, 2): a, (2, 0): a, (1, 0): b, (2, 1): b, (0, 2): b})
    P = expm(Q * t)
    near("asym", (P[0, 1] - P[1, 0]) / 3,
         2 / (3 * math.sqrt(3)) * math.exp(-1.5 * (a + b) * t) * math.sin(math.sqrt(3) / 2 * (a - b) * t))

# 時間相関の展開とディリクレ形式（ランダムな可逆な率）
for trial in range(30):
    n = 5
    pi = rng.random(n) + .2
    pi /= pi.sum()
    S = rng.random((n, n))
    S = S + S.T
    W = S / pi[:, None]
    np.fill_diagonal(W, 0)
    Q = W - np.diag(W.sum(1))
    D = np.diag(np.sqrt(pi))
    Di = np.diag(1 / np.sqrt(pi))
    kap, v = np.linalg.eigh(-D @ Q @ Di)
    phi = Di @ v
    f, g = rng.standard_normal(n), rng.standard_normal(n)
    near("dirichlet", (pi * f) @ (-Q @ f), 0.5 * np.sum(pi[:, None] * W * (f[None, :] - f[:, None]) ** 2))
    for t in (0.0, 0.3, 1.1):
        direct = (pi * f) @ expm(Q * t) @ g - (pi @ f) * (pi @ g)
        spec = sum(math.exp(-kap[k] * t) * ((pi * f) @ phi[:, k]) * ((pi * g) @ phi[:, k]) for k in range(1, n))
        near("corr spec", direct, spec)

# 固有値が実数でも平衡でない
for eps in (0.0, 0.1):
    Q = Qm(3, {(0, 1): 1, (1, 2): 1, (2, 0): 9, (1, 0): eps, (2, 1): eps, (0, 2): eps})
    ev = np.linalg.eigvals(Q)
    ok("real ev", np.max(np.abs(ev.imag)) < 1e-12)
    p = stat(Q)
    ok("not db", not is_db(Q, p))
    f = np.array([0, 0, 1.])
    C = [(p * f) @ expm(Q * t) @ f - (p @ f) ** 2 for t in np.linspace(0, 4, 401)]
    ok("C negative", min(C) < -1e-4)
    if eps == 0:
        near("ev", sorted(ev.real), [(-11 - 45 ** .5) / 2, (-11 + 45 ** .5) / 2, 0])
        near("pi", p, np.array([9, 9, 1]) / 19)
        l1, l2 = (-11 + 45 ** .5) / 2, (-11 - 45 ** .5) / 2
        a = (-9 - l2 * 18 / 19) / (l1 - l2)
        b = 18 / 19 - a
        near("a,b", [a, b], [-0.091, 1.039], 5e-4)
        for t in (.3, 1.0):
            near("P33", expm(Q * t)[2, 2] - 1 / 19, a * math.exp(l1 * t) + b * math.exp(l2 * t))

# 微視的可逆性の反例: 振動子（角度の一様性）と流れる気体
th = (np.arange(200000) + .5) / 200000 * 2 * math.pi
q, pm = np.cos(th), np.sin(th)
qq, pp = q * math.cos(math.pi / 2) + pm * math.sin(math.pi / 2), -q * math.sin(math.pi / 2) + pm * math.cos(math.pi / 2)
near("R1->R4", np.mean((q > 0) & (pm > 0) & (qq > 0) & (pp < 0)), .25, 1e-4)
near("R4->R1", np.mean((q > 0) & (pm < 0) & (qq > 0) & (pp > 0)), 0, 1e-4)
x = rng.random(200000)
v = 1 + rng.random(200000)
y = (x + .1 * v) % 1
r, s = (3 * x).astype(int), (3 * y).astype(int)
ok("drift", np.mean((r == 0) & (s == 1)) > 0 and np.mean((r == 1) & (s == 0)) == 0)

# 2つの熱浴
kB = 1.380649e-23
eps = 2 * kB * 300
a, b = math.exp(-eps / (kB * 330)), math.exp(-eps / (kB * 300))
near("a,b", [a, b], [0.1623, 0.1353], 5e-5)
kk = 1000
Q = Qm(2, {(0, 1): kk * a + kk * b, (1, 0): 2 * kk})
p = stat(Q)
J = p[0] * kk * a - p[1] * kk
near("J", J, 11.74, 0.01)
near("J formula", J, p[0] * kk * kk / (2 * kk) * (a - b))
near("heat", eps * J, 9.7e-20, 5e-22)
near("Sig", eps * J * (1 / 300 - 1 / 330), 2.9e-23, 5e-25)
# B2: 小さい温度差（数値微分と比べる）と高温の極限
e = 1.7
T = 1.0


def JT(Th, Tc=T, k=1.0):
    a, b = math.exp(-e / Th), math.exp(-e / Tc)
    p = stat(Qm(2, {(0, 1): k * a + k * b, (1, 0): 2 * k}))
    return p[0] * k * a - p[1] * k


b = math.exp(-e)
h = 1e-4
near("B2(1)", e * JT(T + h) / h, e * e * b / (2 * (1 + b)), 1e-3)
near("B2(2)", JT(1e9), (1 - b) / (3 + b))
h = 1e-3
near("B2(3)", e * JT(T + h) * (1 / T - 1 / (T + h)) / h ** 2, e * e * b / (2 * (1 + b)), 3e-3)

# 3状態の輪の流れの式
for _ in range(50):
    w = rng.random(6) * 5 + .01
    R = {(0, 1): w[0], (1, 2): w[1], (2, 0): w[2], (1, 0): w[3], (2, 1): w[4], (0, 2): w[5]}
    Q = Qm(3, R)
    p = stat(Q)
    W = lambda i, j: R[(i % 3, j % 3)]
    u = np.array([W(x + 1, x) * W(x + 2, x) + W(x + 1, x + 2) * W(x + 2, x) + W(x + 2, x + 1) * W(x + 1, x)
                  for x in range(3)])
    near("tree pi", u / u.sum(), p)
    J = (w[0] * w[1] * w[2] - w[3] * w[4] * w[5]) / u.sum()
    near("J ring", p[0] * w[0] - p[1] * w[3], J)
r = 100 * math.exp(-20 / 3)
near("motor J", (100 - r) / 3, 33.3, 0.05)
near("motor rev", r, 0.127, 5e-4)
near("e20", math.exp(20), 4.85e8, 1e7)
near("nm/s", (100 - r) / 3 * 8, 270, 5)
near("AJ", 20 * kB * 298.15 * (100 - r) / 3, 2.7e-18, 5e-20)
near("stall", 20 * kB * 298.15 / 8e-9 / 1e-12, 10, 0.5)
near("A J", 20 * kB * 298.15, 8.2e-20, 5e-22)

# メトロポリス・グラウバー・障壁
M = lambda u: min(1.0, math.exp(-u))
G = lambda u: 1 / (1 + math.exp(u))
for u in np.linspace(-8, 8, 161):
    ok("chi", abs(M(u) - math.exp(-u) * M(-u)) < 1e-9 and abs(G(u) - math.exp(-u) * G(-u)) < 1e-9)
    ok("bound", 0.5 * M(u) - 1e-15 <= G(u) <= M(u) + 1e-15)
for _ in range(100):
    n = 6
    E = rng.random(n) * 4
    k = rng.random((n, n))
    k = np.triu(k, 1)
    k = k + k.T
    pi = np.exp(-E)
    pi /= pi.sum()
    gap = []
    for chi in (M, G):
        W = np.array([[k[i, j] * chi(E[j] - E[i]) if i != j else 0 for j in range(n)] for i in range(n)])
        Q = W - np.diag(W.sum(1))
        ok("db mc", is_db(Q, pi))
        D, Di = np.diag(np.sqrt(pi)), np.diag(1 / np.sqrt(pi))
        gap.append(eigvalsh(-D @ Q @ Di)[1])
    ok("gap compare", 0.5 * gap[0] - 1e-12 <= gap[1] <= gap[0] + 1e-12)
c = math.exp(-5)
Qb = Qm(3, {(0, 1): 1, (1, 0): 1, (1, 2): c, (2, 1): c})
near("barrier gap", sorted(-np.linalg.eigvals(Qb).real)[1], 0.0100, 2e-4)
near("e-5", c, 0.0067, 5e-5)
near("M chain gap", sorted(-np.linalg.eigvals(Qm(3, {(0, 1): 1, (1, 0): 1, (1, 2): 1, (2, 1): 1})).real)[1], 1)

# 演習
Q = Qm(4, {(0, 1): 2, (1, 0): 1, (1, 2): 3, (2, 1): 1, (2, 3): 1, (3, 2): 2, (3, 0): 1, (0, 3): 3})
p = stat(Q)
near("A1", p, np.array([1, 2, 6, 3]) / 12)
ok("A1 db", is_db(Q, p))
Q2 = Q.copy()
Q2[0, 2], Q2[2, 0] = 6, 1
np.fill_diagonal(Q2, 0)
np.fill_diagonal(Q2, -Q2.sum(1))
ok("B1", is_db(Q2, stat(Q2)) and cycle_cond(Q2))
Q = Qm(3, {(0, 1): 200, (1, 2): 100, (2, 0): 50, (1, 0): 10, (2, 1): 10, (0, 2): 10})
p = stat(Q)
near("A2 pi", p, np.array([5600, 12100, 21100]) / 38800)
near("A2 J", p[0] * 200 - p[1] * 10, 999000 / 38800)
near("A2 J val", p[0] * 200 - p[1] * 10, 25.7, 0.05)
p = stat(Qm(2, {(0, 1): 400, (1, 0): 1000}))
near("A3", [p[0] * 100 - p[1] * 400, p[0] * 300 - p[1] * 600], [-300 / 7, 300 / 7])
for chi, up, dn in ((M, .5, 1), (G, 1 / 3, 2 / 3)):
    near("A4", [chi(math.log(2)), chi(-math.log(2))], [up, dn])
    p = stat(Qm(3, {(0, 1): up, (1, 0): dn, (1, 2): up, (2, 1): dn}))
    near("A4 pi", p, np.array([4, 2, 1]) / 7)
Q = Qm(3, {(0, 1): 1.3, (1, 2): 1.3, (2, 0): 1.3})
for t in (.5, 2.5):
    near("B3", (expm(Q * t)[0, 0] - 1 / 3) / 3, 2 / 9 * math.exp(-1.95 * t) * math.cos(math.sqrt(3) / 2 * 1.3 * t))
for cc in (1, 3.9, 4.1, 9):
    ev = np.linalg.eigvals(Qm(3, {(0, 1): 1, (1, 2): 1, (2, 0): cc}))
    ok("B4 range", (np.max(np.abs(ev.imag)) < 1e-9) == (cc >= 4))
Q = Qm(3, {(0, 1): 1, (1, 2): 1, (2, 0): 4})
for t in (.2, 1.0, 3):
    sol = solve_ivp(lambda s, p: p @ Q, (0, t), [1, 0, 0], rtol=1e-11, atol=1e-13).y[0, -1]
    near("B4 P11", sol, 4 / 9 + math.exp(-3 * t) * (5 / 9 + 2 * t / 3), 1e-7)
kT = 4.1e-21
near("B5 F", 20 * kT / 8e-9, 1.0e-11, 3e-13)
near("B5 ratio", math.exp(20 - 7e-12 * 8e-9 / kT), 570, 10)
# C2: 2スピン
for T1, T2 in ((2.0, 1.0), (1.0, 1.0), (0.5, 3.0)):
    Jc, k = 0.8, 1.3
    st = [(1, 1), (-1, 1), (-1, -1), (1, -1)]
    rates = {}
    for i, s in enumerate(st):
        for m, T_ in ((0, T1), (1, T2)):
            t = list(s)
            t[m] *= -1
            j = st.index(tuple(t))
            dE = -Jc * (t[0] * t[1] - s[0] * s[1])
            rates[(i, j)] = k / (1 + math.exp(dE / T_))
    Q = Qm(4, rates)
    p = stat(Q)
    g1, g2 = (1 / (1 + math.exp(2 * Jc / T_)) for T_ in (T1, T2))
    m = (g1 + g2) / 2
    near("C2 pi", p, [(1 - m) / 2, m / 2, (1 - m) / 2, m / 2])
    ratio = (rates[0, 1] * rates[1, 2] * rates[2, 3] * rates[3, 0]) / (
        rates[0, 3] * rates[3, 2] * rates[2, 1] * rates[1, 0])
    near("C2 ratio", ratio, math.exp(4 * Jc * (1 / T2 - 1 / T1)))
    heat = 0.0
    for i, s in enumerate(st):
        t = (-s[0], s[1])
        heat += p[i] * rates[i, st.index(t)] * (-Jc * (t[0] * t[1] - s[0] * s[1]))
    near("C2 heat", heat, k * Jc * (g1 - g2))
# C3
Q = Qm(3, {(0, 1): 2, (1, 2): 2, (2, 0): 2, (1, 0): 1, (2, 1): 1, (0, 2): 1})
p = stat(Q)
P = expm(Q * .4)
J = p[:, None] * P
near("C3 binary", J[0, 1:].sum(), J[1:, 0].sum())
t = 1e-5
P = expm(Q * t)
near("C3 small t", (p[0] * P[0, 1] - p[1] * P[1, 0]) / t, p[0] * Q[0, 1] - p[1] * Q[1, 0], 1e-4)

# 障壁の率は chi(u)=exp(-u/2) の形
E, B = rng.random(2), 2.0
k12 = math.exp(-(B - E.sum() / 2))
near("barrier chi", k12 * math.exp(-(E[1] - E[0]) / 2), math.exp(-(B - E[0])))
near("barrier approx", 1.5 * math.exp(-5), 0.0101, 5e-5)
# D1: まとめた観測の例 ({1,2} と {3,4})
Q = Qm(4, {(0, 1): 1, (0, 2): 1, (1, 3): 1, (2, 0): 1, (3, 0): 2})
p = stat(Q)
D = [np.diag([1.0, 1, 0, 0]), np.diag([0, 0, 1.0, 1])]


def three(Q, p, x, y, z, s, t):
    return (p @ D[x]) @ expm(Q * s) @ D[y] @ expm(Q * t) @ D[z] @ np.ones(4)


gap = max(abs(three(Q, p, x, y, z, .5, 1.5) - three(Q, p, z, y, x, 1.5, .5))
          for x, y, z in itertools.product(range(2), repeat=3))
near("D1 gap", gap, 0.002, 2e-4)
ES, ES2, ESS = .5 * (.5 + 1.5), .5 * (1 + .5), .5 * (.5 * 1 + 1.5 * .5)
near("D1 cov", ESS - ES * ES2, -1 / 8)
ring = Qm(4, {(0, 1): 1, (1, 2): 2, (2, 3): 3, (3, 0): .5})
pr = stat(ring)
for x, y, z in itertools.product(range(2), repeat=3):
    near("D1 ring sym", three(ring, pr, x, y, z, .5, 1.5), three(ring, pr, z, y, x, 1.5, .5))

print(f"{N} checks, {len(FAIL)} failed")
sys.exit(1 if FAIL else 0)
