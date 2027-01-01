"""第4章の本文と解答の数値・恒等式・反例の確認。不一致なら非0で終わる。"""
import itertools
import numpy as np
from scipy.linalg import expm
from scipy.integrate import quad

L = np.log
rng = np.random.default_rng(4)


def close(x, y, tol=1e-9):
    assert abs(x - y) <= tol * max(1, abs(y)), (x, y)


# 辺は (x, y, w+, w-)
def Q(n, E):
    q = np.zeros((n, n))
    for x, y, f, b in E:
        q[x, y] += f
        q[y, x] += b
    np.fill_diagonal(q, -q.sum(1))
    return q


def stat(q):
    A = np.vstack([q.T, np.ones(len(q))])
    r = np.zeros(len(q) + 1)
    r[-1] = 1
    return np.linalg.lstsq(A, r, rcond=None)[0]


def ep(p, E):  # Sigma/kB
    return sum((p[x] * f - p[y] * b) * L(p[x] * f / (p[y] * b)) for x, y, f, b in E)


def hk_ex(p, pi, E):
    hk = sum((p[x] * f - p[y] * b) * L(pi[x] * f / (pi[y] * b)) for x, y, f, b in E)
    ex = sum((p[x] * f - p[y] * b) * L(p[x] * pi[y] / (pi[x] * p[y])) for x, y, f, b in E)
    return hk, ex


def ring(a, b):
    return [(0, 1, a, b), (1, 2, a, b), (2, 0, a, b)]


# 抵抗器と回る系
close(1 / 300 / 1.380649e-23, 2.41e20, 2e-3)
kT = 1.380649e-23 * 300
e3 = ep(np.ones(3) / 3, ring(2.5, 0.5))
close(e3, 2 * L(5))
close(e3 * kT, 1.333e-20, 1e-3)

# 緩和の例: pi=(0.8,0.2), p0=(0.5,0.5), 状態1が eps=kT log4
pi = np.array([0.8, 0.2])
E2 = [(0, 1, 1.0, 4.0)]
p0 = np.array([0.5, 0.5])
S = lambda p: -sum(p * L(p))
D = lambda p, r: sum(p * L(p / r))
q = Q(2, E2)
total = quad(lambda t: ep(p0 @ expm(q * t), E2), 0, 20, limit=200)[0]  # 数値積分と D を照合
close(total, D(p0, pi), 1e-6)
close(D(p0, pi), 0.2231, 1e-3)
close(S(pi) - S(p0), -0.193, 2e-3)
close(0.3 * L(4), 0.4159, 1e-3)
close(S(pi) - S(p0) + 0.3 * L(4), D(p0, pi))

# 収支の恒等式 dS/dt + dS_env = Sigma（ランダムな率と内部エントロピー、数値微分）
E = [(0, 1, *rng.uniform(.5, 2, 2)), (1, 2, *rng.uniform(.5, 2, 2)), (2, 3, *rng.uniform(.5, 2, 2)),
     (3, 0, *rng.uniform(.5, 2, 2)), (0, 2, *rng.uniform(.5, 2, 2)), (0, 2, *rng.uniform(.5, 2, 2))]
s = rng.normal(size=4)
p = rng.dirichlet(np.ones(4)) * .8 + .05
q = Q(4, E)
Sf = lambda pp: sum(pp * (s - L(pp)))
h = 1e-5
dS = (Sf(p @ expm(q * h)) - Sf(p @ expm(-q * h))) / (2 * h)
env = sum((p[x] * f - p[y] * b) * (L(f / b) - (s[y] - s[x])) for x, y, f, b in E)
close(dS + env, ep(p, E), 1e-7)

# 非負性と hk/ex（ランダム試行）
for _ in range(500):
    E = [(x, y, *rng.uniform(.01, 5, 2)) for x, y in [(0, 1), (1, 2), (2, 3), (3, 0), (0, 2), (0, 2)]]
    p = rng.dirichlet(np.ones(4))
    pi = stat(Q(4, E))
    hk, ex = hk_ex(p, pi, E)
    assert hk > -1e-9 and ex > -1e-9
    close(hk + ex, ep(p, E), 1e-7)

# 定常でない基準の反例
p, r = np.array([.6, .4]), np.array([.5, .5])
pdot = p @ Q(2, [(0, 1, 1.0, 4.0)])
close(-sum(pdot * L(p / r)), -pdot[0] * L(1.5))
assert pdot[0] > 0

# 4状態の例題
ET = [(0, 1, 1, 1), (1, 2, 2, 1), (2, 3, 1, 1), (3, 0, 1, 1), (0, 2, 1, 4)]
pi = stat(Q(4, ET))
assert np.allclose(pi, np.array([29, 14, 13, 21]) / 77)
J = np.array([pi[x] * f - pi[y] * b for x, y, f, b in ET]) * 77
assert np.allclose(J, [15, 15, -8, -8, -23])
close(ep(pi, ET), 61 / 77 * L(2))
close((-8 * L(2) + 23 * L(8)) / 77, 61 / 77 * L(2))
close((15 * L(8) + 8 * L(4)) / 77, 61 / 77 * L(2))
close(ep(pi, ET), 0.549, 1e-3)

# 粗視化（3,4をまとめる）: 定義から直接
blocks = [[0], [1], [2, 3]]
P = [pi[b].sum() for b in blocks]
W = np.zeros((3, 3))
q = Q(4, ET)
for i, j in itertools.permutations(range(3), 2):
    W[i, j] = sum(pi[x] * q[x, y] for x in blocks[i] for y in blocks[j]) / P[i]
app = sum((P[i] * W[i, j] - P[j] * W[j, i]) * L(P[i] * W[i, j] / (P[j] * W[j, i])) for i, j in [(0, 1), (1, 2), (0, 2)])
close(app, 15 / 77 * L(29 * 28 * 73 / (14 * 13 * 58)))
close(app, 0.336, 2e-3)
# 総当たりで粗視化の不等式
for _ in range(500):
    E = [(x, y, *rng.uniform(.01, 5, 2)) for x, y in [(0, 1), (1, 2), (2, 3), (3, 0), (0, 2), (1, 3)]]
    p = rng.dirichlet(np.ones(4))
    q = Q(4, E)
    part = [[0, 1], [2], [3]]
    P = [p[b].sum() for b in part]
    a = lambda i, j: sum(p[x] * q[x, y] for x in part[i] for y in part[j])
    app = sum((a(i, j) - a(j, i)) * L(a(i, j) / a(j, i)) for i, j in [(0, 1), (1, 2), (0, 2)])
    inner = ep(p, [E[0]])
    assert ep(p, E) >= app + inner - 1e-9 >= app - 2e-9 >= -1e-9

# 重みなし平均の反例
ET3 = [(0, 1, 1, 2), (0, 2, 2, 4), (1, 2, 1, 1)]
pi3 = stat(Q(3, ET3))
assert np.allclose(pi3, [.5, .25, .25])
close(ep(pi3, ET3) + 1, 1)
close(.75 * (2 * 2 + 1) / 3, .25 * 5)
a, b = .75 * 1.5, .25 * 5
close((a - b) * L(a / b), 0.013, 3e-2)


# 遺伝子の模型: 打ち切った状態空間の定常分布から直接
def gene(k, d, eta, N=80):
    E = [(n, n + 1, k, eta * (n + 1)) for n in range(N)] + [(n, n + 1, eta, d * (n + 1)) for n in range(N)]
    lam = (k + eta) / (d + eta)
    logw = np.concatenate([[0], np.cumsum(L(lam / np.arange(1, N + 1)))])
    pi = np.exp(logw - logw.max())
    pi /= pi.sum()
    assert np.abs(pi @ Q(N + 1, E)).max() < 1e-9
    return ep(pi, E), lam


for eta in (1e-1, 1e-3):
    v, _ = gene(10, 1, eta)
    close(v, (10 - eta**2) / (1 + eta) * L(10 / eta**2), 1e-8)
v, lam = gene(20, 2, 1e-3)
close(v, 350, 2e-3)
close(lam, 9.9955, 1e-4)
f = lambda e: (10 - e * e) / (1 + e) * L(10 / e**2)
close(f(1e-8) - f(1e-6), 92.1, 1e-3)

# F1
rate = 3 * 1.36
close(rate * 75e-21, 3e-19, 3e-2)
close(75 / 4.14, 18, 1e-2)

# 偏りの命題: 2辺のポアソン回数で E[phi] >= phi(平均)
for m1, m2 in [(8.3, 1.7), (5, 5)]:
    n = np.arange(60)
    from scipy.stats import poisson
    pr = np.outer(poisson.pmf(n, m1), poisson.pmf(n, m2))
    A, B = np.meshgrid(n + .5, n + .5, indexing="ij")
    assert (pr * (A - B) * L(A / B)).sum() >= (m1 - m2) * L((m1 + .5) / (m2 + .5))

# 演習
EA1 = [(0, 1, 4, 1), (1, 2, 3, 1), (2, 0, 2, 1)]
pi = stat(Q(3, EA1))
assert np.allclose(pi, np.array([9, 13, 16]) / 38)
close(ep(pi, EA1), 23 / 38 * L(24))
close(ep(pi, EA1) * kT, 8.0e-21, 5e-3)
pi = np.array([.75, .25])
p0 = np.array([1, 1e-300])
close(-sum(pi * L(pi)), 0.562, 2e-3)
close(-sum(pi * L(pi)) - 0.25 * L(3), L(4 / 3))
EA3 = [(0, 1, 2, 1), (1, 2, 1, 1), (2, 3, 1, 1), (3, 4, 1, 1), (4, 0, 1, 1), (0, 2, 1, 1), (1, 3, 3, 1)]
EA4 = [(0, 1, 3, 1), (0, 1, 1, 3)]
pi = stat(Q(2, EA4))
close(ep(pi, EA4), 2 * L(3))
p = np.array([.8, .2])
close(ep(p, EA4), 5.524, 1e-3)
hk, ex = hk_ex(p, pi, EA4)
close(hk, 2 * L(3))
close(ex, 3.327, 1e-3)
E6 = [(i, (i + 1) % 6, 3.0, 1.0) for i in range(6)]
pi = stat(Q(6, E6))
close(ep(pi, E6), 2 * L(3))
close(3 * ((3 - 1) / 6) * L(3), ep(pi, E6) / 2)
b0 = 100 * np.exp(-20 / 3)
for wf, wb, Jv in [(100 * np.exp(-10), b0, 4.5e-3), (100, b0 * np.exp(10), 3.21)]:
    E = [(0, 1, 100, b0), (1, 2, 100, b0), (2, 0, wf, wb)]
    pi = stat(Q(3, E))
    J = pi[0] * 100 - pi[1] * b0
    close(J, Jv, 1e-2)
    close(ep(pi, E), 10 * J, 1e-6)
# C2 の不等式
a, b = rng.uniform(.01, 100, (2, 10000))
assert np.all((a - b) * L(a / b) >= 2 * (a - b)**2 / (a + b) - 1e-9)
# 3.3節の2熱浴
a_, b_ = np.exp(-20 / 11), np.exp(-2)
E = [(0, 1, 1000 * a_, 1000), (0, 1, 1000 * b_, 1000)]
pi = stat(Q(2, E))
close(ep(pi, E) * 1.380649e-23, 2.9e-23, 2e-2)
# モーター
close(20 * 33.3 * 4.11e-21, 2.7e-18, 2e-2)
# 演習4.3: 各基本閉路の流れの向きを率から作り、親和力を定義どおり計算する
W3 = {}
for x, y, f, b in EA3:
    W3[x, y], W3[y, x] = f, b


def affinity(cyc):  # cyc: 頂点の列
    return sum(L(W3[u, v] / W3[v, u]) for u, v in zip(cyc, cyc[1:] + cyc[:1]))


close(affinity([4, 0, 1, 2, 3]), L(2))
close(affinity([0, 2, 1]), -L(2))
close(affinity([1, 3, 2]), L(3))
# 演習4.2: 熱浴のエントロピー
close(-0.25 * L(3), -0.275, 2e-3)
# 演習4.5（B1）: 3組にまとめた見かけの率を定義から
q6 = Q(6, E6)
pi6 = stat(q6)
bl = [[0, 1], [2, 3], [4, 5]]
P6 = [pi6[b].sum() for b in bl]
fl = np.array([[sum(pi6[x] * q6[x, y] for x in bl[i] for y in bl[j]) if i != j else 0 for j in range(3)] for i in range(3)])
close(fl[0, 1] / P6[0], 3.0 / 2)
close(fl[1, 0] / P6[1], 1.0 / 2)
app6 = sum((fl[i, j] - fl[j, i]) * L(fl[i, j] / fl[j, i]) for i, j in [(0, 1), (1, 2), (2, 0)])
close(app6, ep(pi6, E6) / 2)
# 演習4.6（B2）の N
for wf, wb, Nv in [(100 * np.exp(-10), 100 * np.exp(-20 / 3), 1.003e4), (100, 100 * np.exp(-20 / 3) * np.exp(10), 3.11e5)]:
    w12 = w23 = 100.0
    w21 = w32 = 100 * np.exp(-20 / 3)
    w31, w13 = wf, wb
    N = (w21 * w31 + w23 * w31 + w32 * w21) + (w32 * w12 + w31 * w12 + w13 * w32) + (w13 * w23 + w12 * w23 + w21 * w13)
    close(N, Nv, 5e-3)
# 演習4.8（B4）の J と対数
close((40 - 1e-6) / 2.001, 19.99, 1e-4)
close(L(4e7), 17.50, 3e-4)
# 演習4.9（B5）: 収支
EB = [(0, 1, 3, 1), (0, 1, 1, 3)]
sB = np.array([0.0, L(2)])
p = np.array([.8, .2])
denv = np.array([L(f / b) - (sB[1] - sB[0]) for _, _, f, b in EB])
close(denv[0], 0.405, 2e-3)
close(denv[1], -1.792, 1e-3)
Jb = np.array([p[0] * f - p[1] * b for _, _, f, b in EB])
g = sB - L(p)
dSb = Jb.sum() * (g[1] - g[0])
close(dSb, 4.991, 1e-3)
close(Jb @ denv, 0.534, 2e-3)
close(dSb + Jb @ denv, ep(p, EB))
close(np.array([1, -1]) @ denv, 2 * L(3))
# 反例4.3(a)
p = np.array([.8, .2])
J1 = p[0] - p[1]
close(J1, 0.6)
close(ep(p, [(0, 1, 1, 1)]), 0.6 * L(4))
close(ep(p, [(0, 1, 1, 1)]) - J1 * 1.0, J1 * (-L(p[1]) + L(p[0])) - 0.6)
# 4.3節の具体例 hk
pc = np.array([.98, .01, .01])
close(hk_ex(pc, np.ones(3) / 3, ring(2.5, 0.5))[0], 2 * L(5))
close(2 * L(5), 3.22, 1e-3)
print("check_ch04: all passed")
