"""第12章の本文・解答の数値と恒等式の確認。潜在変数を全列挙し、公式とは別の道で値を出す。"""
import itertools
import math
import sys
from fractions import Fraction as F

import numpy as np

fails = []


def chk(name, cond):
    if not cond:
        fails.append(name)
        print("NG", name)


def close(a, b, tol=1e-9):
    return abs(float(a) - float(b)) <= tol


# ---- 例題12.1 と演習A1 ----
def med(p0, p1, mu):
    p = {0: [1 - p0, p0], 1: [1 - p1, p1]}
    return {(a, b): sum(mu[a][m] * p[b][m] for m in (0, 1)) for a in (0, 1) for b in (0, 1)}


E = med(F(1, 5), F(3, 5), [[F(1, 10), F(3, 10)], [F(1, 5), F(4, 5)]])
chk("ex121 E", [E[0, 0], E[1, 1], E[1, 0], E[0, 1]] == [F(14, 100), F(56, 100), F(32, 100), F(22, 100)])
chk("ex121 nde", (E[1, 0] - E[0, 0], E[1, 1] - E[1, 0], E[1, 1] - E[0, 1], E[0, 1] - E[0, 0])
    == (F(18, 100), F(24, 100), F(34, 100), F(8, 100)))
# 2通りの分解の差 = 交互作用 x P(M=1) の変化。処置が M の分布を変えなければ 0
Es = med(F(1, 5), F(1, 5), [[F(1, 10), F(3, 10)], [F(1, 5), F(4, 5)]])
chk("no shift in M", Es[1, 1] - Es[0, 1] == Es[1, 0] - Es[0, 0])


def lsq(cols, y):
    return np.linalg.lstsq(np.column_stack(cols), np.array(y, float), rcond=None)[0]


# ---- 演習A3: X を M の回帰からだけ落とした差 = -theta2 * b_X * d。X'A=0 では足りない ----
for A_, X_, M_, Y_ in (
        ([0, 0, 1, 1], [1, 1, 1, -1], [1.3, 0.7, 2.2, -0.2], [2.7, 2.8, 6.2, 0.1]),
        ([0, 0, 0, 1, 1, 1], [1, 2, 0, 1, -1, 0], [0, 3, 1, 2, 2, 5], [1, 4, 0, 5, 3, 9])):
    one = [1] * len(A_)
    tau = lsq([one, A_, X_], Y_)[1]
    long_ = lsq([one, A_, X_, M_], Y_)
    bt = lsq([one, A_], M_)[1]
    bX = lsq([one, A_, X_], M_)[2]
    d = lsq([one, A_], X_)[1]
    gap = tau - (long_[1] + bt * long_[3])
    chk("A3 gap formula", close(gap, -long_[3] * bX * d))
    chk("A3 X'A=0 is not enough", close(np.dot(A_, X_), 0) and abs(gap) > 0.1)

chk("interaction term", (F(4, 5) - F(3, 10) - (F(1, 5) - F(1, 10))) * (F(3, 5) - F(1, 5)) == F(16, 100))
E = med(F(3, 10), F(1, 2), [[F(1, 5), F(2, 5)], [F(3, 10), F(7, 10)]])
chk("A1", (E[0, 0], E[1, 1], E[1, 0], E[0, 1]) == (F(26, 100), F(1, 2), F(42, 100), F(3, 10)))

# ---- 補題12.x: 2模型の全列挙 ----
def two_models(model):
    """(prob, A, M0, M1, Y1[0], Y1[1]) の列挙"""
    out = []
    for a, m0, m1, b in itertools.product((0, 1), repeat=4):
        y1 = (b, b) if model == 1 else (int(m0 == 0), int(m0 == 1))
        out.append((F(1, 16), a, m0, m1, y1))
    return out


obs = {}
for k in (1, 2):
    rows = two_models(k)
    d = {}
    for pr, a, m0, m1, y1 in rows:
        m = m1 if a else m0
        y = y1[m] if a else 0
        d[(a, m, y)] = d.get((a, m, y), 0) + pr
    obs[k] = d
    for m in (0, 1):
        chk("EY1m", sum(pr * y1[m] for pr, *_, y1 in rows) == F(1, 2))
    E11 = sum(pr * y1[m1] for pr, a, m0, m1, y1 in rows)
    E10 = sum(pr * y1[m0] for pr, a, m0, m1, y1 in rows)
    chk(f"model{k} NIE", E11 - E10 == (0 if k == 1 else -F(1, 2)))
chk("same obs", obs[1] == obs[2])
# (H5) の (1,0) だけが破れる
rows = two_models(2)
for m, a_w, b_w in itertools.product((0, 1), repeat=3):
    py = sum(pr * (y1[m] if a_w else 0) for pr, a, m0, m1, y1 in rows)
    pm = sum(pr for pr, a, m0, m1, y1 in rows if (m1 if b_w else m0) == m)
    joint = sum(pr * (y1[m] if a_w else 0) for pr, a, m0, m1, y1 in rows if (m1 if b_w else m0) == m)
    chk(f"H5 {a_w}{b_w}", (joint == py * pm) == (not (a_w == 1 and b_w == 0)))

# ---- 命題12.L: L のある2模型 ----
def L_models(p1, model, grid=16):
    q = lambda l: F(1, 4) + F(l, 2)
    rows = []
    for i, j in itertools.product(range(grid), range(4)):
        v = F(2 * i + 1, 2 * grid)
        w = F(2 * j + 1, 8)  # q は 1/4 か 3/4 なので4等分でよい
        L0 = int(v <= F(1, 4))
        L1 = int(v <= p1) if model == 1 else int(v > 1 - p1)
        rows.append((F(1, grid * 4), (L0, L1), tuple(int(w <= q(l)) for l in (0, 1))))
    return rows


def L_quant(p1, model):
    rows = L_models(p1, model)
    E = {(a, b): sum(pr * L[a] * Mw[L[b]] for pr, L, Mw in rows) for a in (0, 1) for b in (0, 1)}
    pM = {a: sum(pr * Mw[L[a]] for pr, L, Mw in rows) for a in (0, 1)}
    pL = {a: sum(pr * L[a] for pr, L, Mw in rows) for a in (0, 1)}
    psiI = {(a, b): pL[a] * pM[b] for a in (0, 1) for b in (0, 1)}
    obsd = {}
    for pr, L, Mw in rows:
        for a in (0, 1):
            key = (a, L[a], Mw[L[a]], L[a] * Mw[L[a]])
            obsd[key] = obsd.get(key, 0) + pr / 2
    return E, psiI, obsd, pL, pM


E1, I1, o1, *_ = L_quant(F(1, 2), 1)
E2, I2, o2, *_ = L_quant(F(1, 2), 2)
chk("L same obs", o1 == o2)
chk("L E", (E1[1, 1], E1[0, 0], E1[1, 0], E2[1, 0]) == (F(3, 8), F(3, 16), F(1, 4), F(1, 8)))
chk("L NDE", (E1[1, 0] - E1[0, 0], E2[1, 0] - E2[0, 0]) == (F(1, 16), -F(1, 16)))
chk("L NIE", (E1[1, 1] - E1[1, 0], E2[1, 1] - E2[1, 0]) == (F(1, 8), F(1, 4)))
chk("psiI", I1 == I2 and (I1[1, 1], I1[1, 0], I1[0, 0]) == (F(1, 4), F(3, 16), F(3, 32)))
chk("psiI sum", I1[1, 1] - I1[0, 0] == F(5, 32))
# 識別の式 (eq:12-ident-I) を観測分布だけから
o = o1
P = lambda **kw: sum(v for (a, l, m, y), v in o.items() if all(dict(a=a, l=l, m=m, y=y)[k] == u for k, u in kw.items()))
for a, b in itertools.product((0, 1), repeat=2):
    val = sum(P(a=a, l=l, m=m, y=1) / P(a=a, l=l, m=m) * P(a=a, l=l) / P(a=a) * P(a=b, m=m) / P(a=b)
              for l in (0, 1) for m in (0, 1))
    chk("ident I", val == I1[a, b])
# 演習B2
E1, I1, o1, *_ = L_quant(F(3, 4), 1)
E2, I2, o2, *_ = L_quant(F(3, 4), 2)
chk("B2", o1 == o2 and (I1[1, 1], I1[1, 0], I1[0, 0]) == (F(15, 32), F(9, 32), F(3, 32)))
chk("B2 TE", E1[1, 1] - E1[0, 0] == F(3, 8))
chk("B2 NIE", (E1[1, 1] - E1[1, 0], E2[1, 1] - E2[1, 0]) == (F(1, 4), F(3, 8)))
# 演習C1: (L,M) をまとめる
o = L_quant(F(1, 2), 1)[2]
val = sum(l * m * v for (a, l, m, y), v in o.items() if a == 0) * 2
chk("C1", val == F(3, 16))

# ---- 演習B1 ----
q = {1: (F(1, 2), F(1)), 0: (F(0), F(1, 2))}
p = {a: (q[a][0] + q[a][1]) / 2 for a in (0, 1)}
mu11 = F(1, 2) * q[1][1] / p[1]
mu10 = F(1, 2) * (1 - q[1][1]) / (1 - p[1])
chk("B1", mu11 * (p[1] - p[0]) + mu10 * ((1 - p[1]) - (1 - p[0])) == F(1, 3))

# ---- 恒等式 (命題12.ols) と4人の例 ----
def coef(cols, y):
    X = np.column_stack(cols)
    return np.linalg.lstsq(X, y, rcond=None)[0]


A = np.array([0, 0, 1, 1.0])
M = np.array([0, 2, 2, 4.0])
Y = np.array([1, 4, 5, 8.0])
one = np.ones(4)
b1 = coef([one, A], M)[1]
th = coef([one, A, M], Y)
tau = coef([one, A], Y)[1]
chk("4person", close(b1, 2) and close(th[2], 1.5) and close(th[1], 1) and close(tau, 4))
rng = np.random.default_rng(1)
for _ in range(50):
    n = 30
    X = rng.standard_normal((n, 2))
    A = rng.integers(0, 2, n).astype(float)
    M = rng.standard_normal(n) + A + X[:, 0]
    Y = rng.standard_normal(n) + A * M + X[:, 1]
    W = [np.ones(n), A, X[:, 0], X[:, 1]]
    chk("identity", close(coef(W, Y)[1], coef(W + [M], Y)[1] + coef(W, M)[1] * coef(W + [M], Y)[4], 1e-8))

# ---- 交互作用の式 ----
th0, th1, th2, th3 = 0.1, 0.1, 0.2, 0.4
b0, b1 = 0.2, 0.4
chk("inter", close(th1 + th3 * b0, 0.18) and close((th2 + th3) * b1, 0.24))

# ---- ロジスティックの例 ----
ex = lambda t: 1 / (1 + math.exp(-t))
vals = [ex(-1.5), ex(1.5), ex(0), ex(3)]
chk("logit p", all(abs(v - w) < 6e-5 for v, w in zip(vals, [0.1824, 0.8176, 0.5, 0.9526])))
p1, p0 = (vals[2] + vals[3]) / 2, (vals[0] + vals[1]) / 2
lor = math.log(p1 / (1 - p1) / (p0 / (1 - p0)))
chk("logit marg", abs(p1 - 0.7263) < 5e-5 and close(p0, 0.5) and abs(lor - 0.976) < 6e-4 and abs(lor - 1.5 + 0.524) < 6e-4)
chk("risk diff", abs((p1 - p0) - 0.226) < 5e-4)

# ---- ソベル: P(|Z|>3.92), g(Z1,Z2) の分散（数値積分） ----
tail = math.erfc(3.92 / math.sqrt(2))
chk("tail", abs(tail - 0.00009) < 5e-6)
h = 0.01
x = np.arange(-8, 8, h) + h / 2
Z1, Z2 = np.meshgrid(x, x)
dens = np.exp(-(Z1 ** 2 + Z2 ** 2) / 2) / (2 * math.pi) * h * h
G = Z1 * Z2 / np.sqrt(Z1 ** 2 + Z2 ** 2)
chk("var g", abs((dens * G ** 2).sum() - 0.25) < 1e-5)
chk("m4 g", abs((dens * G ** 4).sum() - 3 / 16) < 1e-5)

# ---- 偏り因子 ----
H = lambda a, b: a * b / (a + b - 1)
rng = np.random.default_rng(2)
worst = 0.0
for _ in range(20000):
    K = int(rng.integers(2, 5))
    q0 = rng.dirichlet(np.ones(K) * 0.5) + 1e-9
    q1 = rng.dirichlet(np.ones(K) * 0.5) + 1e-9
    q0 /= q0.sum()
    q1 /= q1.sum()
    p1v = rng.random(K) * 0.9 + 0.05
    p0v = rng.random(K) * 0.9 + 0.05
    pi = rng.random() * 0.98 + 0.01
    w = pi * q1 + (1 - pi) * q0
    obsrr = (p1v @ q1) / (p0v @ q0)
    truerr = (p1v @ w) / (p0v @ w)
    aU = (q1 / q0).max()
    bU = max(p1v.max() / p1v.min(), p0v.max() / p0v.min())
    worst = max(worst, obsrr / truerr / H(aU, bU))
chk("bound random", worst <= 1 + 1e-12)
# 本文の a_U=29/12, b_U=7 の例
q0 = [F(3, 5), F(2, 5)]
q1 = [F(1, 30), F(29, 30)]
pv = [F(1, 10), F(7, 10)]
obsrr = sum(a * b for a, b in zip(pv, q1)) / sum(a * b for a, b in zip(pv, q0))
chk("example RR2", obsrr == 2 and max(a / b for a, b in zip(q1, q0)) == F(29, 12) and H(F(29, 12), 7) > 2)
chk("H(2.5,6)=2", close(H(2.5, 6), 2))
# 上限に近づく列
for aU, bU in [(1.5, 3.0), (4.0, 2.0)]:
    k = 1 / bU
    for d in (1e-6,):
        q0 = np.array([1 - 1 / aU, 1 / aU])
        q1 = np.array([d, 1 - d])
        pv = k * np.array([1, bU])
        chk("sharp", abs((pv @ q1) / (pv @ q0) - H(aU, bU)) < 1e-4 and (pv @ q1) / (pv @ q0) < H(aU, bU))
# E値
E_ = lambda r: r + math.sqrt(r * (r - 1))
chk("E values", abs(E_(2) - 3.414) < 1e-3 and abs(E_(1.5) - 2.366) < 1e-3 and abs(E_(3) - 5.449) < 1e-3 and close(E_(1.8), 3.0))
for r in (1.2, 2.0, 5.0):
    e = E_(r)
    chk("H(E,E)=R", close(H(e, e), r))
    g = np.linspace(1, 40, 800)
    AA, BB = np.meshgrid(g, g)
    m = H(AA, BB) >= r
    chk("min max", np.maximum(AA, BB)[m].min() >= e - 1e-9 and np.maximum(AA, BB)[m].min() < e + 0.06)
    chk("both >= R", AA[m].min() >= r - 1e-9 and BB[m].min() >= r - 1e-9)

# ---- 層をまとめた比の反例 ----
q0 = np.array([0.5, 0.5])
q1 = np.array([0.1, 0.9])
strata = [(0.1, np.array([0.2, 0.4]), np.array([0.01, 0.02])), (0.9, np.array([0.01, 0.02]), np.array([0.2, 0.4]))]
mu1 = mu0 = t1 = t0 = 0
for pi, a1, a0 in strata:
    w = pi * q1 + (1 - pi) * q0
    r = (a1 @ q1) / (a0 @ q0) / ((a1 @ w) / (a0 @ w))
    chk("stratum ratio", abs(r - 1.267) < 6e-4)
    mu1 += 0.5 * (a1 @ q1)
    mu0 += 0.5 * (a0 @ q0)
    t1 += 0.5 * (a1 @ w)
    t0 += 0.5 * (a0 @ w)
chk("marg", abs(mu1 / mu0 - 1.267) < 5e-4 and abs(t1 / t0 - 0.843) < 5e-4 and abs(mu1 / mu0 / (t1 / t0) - 1.50) < 5e-3)
chk("marg num", abs(mu1 - 0.1995) < 1e-9 and abs(mu0 - 0.1575) < 1e-9)
chk("marg H", abs(H(1.8, 2) - 1.286) < 5e-4)

# ---- OR/RR と √OR ----
orr = lambda p1, p0: p1 / (1 - p1) / (p0 / (1 - p0))
chk("OR", close(orr(0.9, 0.5), 9, 1e-9) and close(math.sqrt(orr(0.8, 0.2)), 4))
# ---- 線形の書き落とし、指数傾斜（B4） ----
chk("B4", close(10 + 0.4 * 16 * (-0.3125), 8) and close(-0.3125 * 16, -5))
# 数値積分で指数傾斜の平均を確認
y = np.linspace(-30, 50, 200001)
f1 = np.exp(-(y - 10) ** 2 / 32)
g = -0.3125
f0 = np.exp(g * y) * f1
m0 = (y * f0).sum() / f0.sum()
chk("tilt", abs(m0 - 5) < 1e-6 and abs(0.6 * 10 + 0.4 * m0 - 8) < 1e-6)

# ---- 数値実験(A)の真値を潜在結果の全列挙で ----
def pM(a, x):
    return 0.2 + 0.4 * a + 0.2 * x


def mu(a, m, x):
    return 0.1 + 0.1 * a + 0.2 * m + 0.4 * a * m + 0.1 * x


def nat(a, b):
    return sum(0.5 * mu(a, m, x) * (pM(b, x) if m else 1 - pM(b, x)) for x in (0, 1) for m in (0, 1))


chk("simA truth", close(nat(1, 0) - nat(0, 0), 0.22) and close(nat(1, 1) - nat(1, 0), 0.24))

print("fails:", len(fails))
sys.exit(1 if fails else 0)
