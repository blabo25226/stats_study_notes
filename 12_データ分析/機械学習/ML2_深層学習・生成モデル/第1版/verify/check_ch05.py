"""ML2 第5章の本文と解答の値・反例・恒等式を確かめる。不一致なら非0で終わる。

本文の式を写すだけにせず、行列の直接計算、総当たり、数値微分で確かめる。
"""
import itertools
from fractions import Fraction as Fr

import numpy as np

rng = np.random.default_rng(5)
checks = 0


def ok(cond, name):
    global checks
    if not cond:
        raise AssertionError(name)
    checks += 1


def shift(n):
    return np.roll(np.eye(n), 1, axis=0)          # (Sx)_i = x_{i-1}


def conv(a, x):
    n = len(x)
    return np.array([sum(a[k] * x[(i - k) % n] for k in range(n)) for i in range(n)])


def circ(a):
    n = len(a)
    return np.column_stack([conv(a, e) for e in np.eye(n)])


# 定理5.2：可換な行列の空間の次元を核の方程式から直接求める
for n in (2, 3, 5, 8):
    S = shift(n)
    ok(np.allclose(S @ np.arange(n), np.roll(np.arange(n), 1)), "shift")
    K = np.kron(S.T, np.eye(n)) - np.kron(np.eye(n), S)     # vec(AS - SA)
    dim = n * n - np.linalg.matrix_rank(K)
    ok(dim == n, "commutant dim")
    a = rng.normal(size=n)
    C = circ(a)
    ok(np.allclose(C @ S, S @ C) and np.allclose(C[:, 0], a), "circ commutes")
    B = rng.normal(size=(n, n))
    ok(not np.allclose(B @ S, S @ B), "random does not commute")
# 2チャネル・2次元
n, m = 3, 4
S1, S2 = np.kron(shift(n), np.eye(m)), np.kron(np.eye(n), shift(m))
N = n * m
K = np.vstack([np.kron(Sx.T, np.eye(N)) - np.kron(np.eye(N), Sx) for Sx in (S1, S2)])
ok(N * N - np.linalg.matrix_rank(K) == N, "2d commutant")
S = shift(4)
BS = np.kron(np.eye(3), S)
BT = np.kron(np.eye(2), S)
K = np.kron(BT.T, np.eye(12)) - np.kron(np.eye(8), BS)
ok(8 * 12 - np.linalg.matrix_rank(K) == 2 * 3 * 4, "channels commutant")
ok(np.allclose(conv([2, 1, 0, 0], [1, 0, 0, 3]), [5, 1, 0, 6]), "ex equiv")
ok(np.allclose(conv([2, 1, 0, 0], [3, 1, 0, 0]), [6, 5, 1, 0]), "ex equiv shifted")
D = np.diag([1.0, 2, 3, 4])
e = np.eye(4)
ok(np.allclose(D @ S @ e[0], 2 * e[1]) and np.allclose(S @ D @ e[0], e[1]), "diag counterexample")
x = rng.normal(size=4)
ok(np.allclose((S @ x) ** 2, S @ x ** 2), "square commutes")
ok(not np.allclose((2 * x) ** 2, 2 * x ** 2), "square nonlinear")
ok(32 * 32 * 3 * 32 * 32 * 16 == 50331648 and 5 * 5 * 3 * 16 == 1200, "param count")

# 定理5.5・系5.6
for n in (3, 4, 7):
    a = rng.normal(size=n)
    w = np.exp(2j * np.pi / n)
    C = circ(a)
    hat = np.array([sum(a[k] * w ** (-j * k) for k in range(n)) for j in range(n)])
    for j in range(n):
        f = w ** (j * np.arange(n))
        ok(np.allclose(C @ f, hat[j] * f), "eigen")
    ok(np.isclose(np.linalg.norm(C, 2), np.abs(hat).max()), "norm")
    b = rng.normal(size=n)
    ok(np.allclose(circ(a) @ circ(b), circ(conv(a, b))), "composition")
a = [2, 1, 0, 0]
hat = [sum(a[k] * (1j) ** (-j * k) for k in range(4)) for j in range(4)]
ok(np.allclose(hat, [3, 2 - 1j, 1, 2 + 1j]), "ex eigen")
ok(np.isclose(np.linalg.norm(circ(a), 2), 3), "ex norm")
A = np.array([[0.0, 1], [0, 0]])
ok(np.allclose(np.linalg.eigvals(A), 0) and np.isclose(np.linalg.norm(A, 2), 1), "nilpotent")
n = 16
j = np.arange(n)
avg = np.r_[0.5, 0.5, np.zeros(n - 2)]
dif = np.r_[1.0, -1, np.zeros(n - 2)]
ft = lambda v: np.fft.fft(v)
ok(np.allclose(np.abs(ft(avg)), np.abs(np.cos(np.pi * j / n))), "avg response")
ok(np.allclose(np.abs(ft(dif)), 2 * np.abs(np.sin(np.pi * j / n))), "diff response")
ab = conv(avg, dif)
ok(np.allclose(ab, np.r_[0.5, 0, -0.5, np.zeros(n - 3)]), "a*b")
ok(np.isclose(np.linalg.norm(circ(ab), 2), 1) and np.isclose(np.linalg.norm(circ(avg), 2) * np.linalg.norm(circ(dif), 2), 2), "norm product")

# 命題5.8・5.9と反例
n = 12
a, x = rng.normal(size=n), rng.normal(size=n)
S = shift(n)
for s in (2, 3, 4):
    P = lambda y: y[::s]
    ok(np.allclose(P(conv(a, np.linalg.matrix_power(S, s) @ x)), shift(n // s) @ P(conv(a, x))), "stride")
ok(np.isclose(np.tanh(conv(a, S @ x) + 0.3).mean(), np.tanh(conv(a, x) + 0.3).mean()), "global mean")
ok(np.isclose((S @ x).max(), x.max()), "global max")
# n=2, s=2
ok((np.array([0, 0])[::2] == np.array([0, 1])[::2]).all() and (shift(2) @ [0, 0])[0] != (shift(2) @ [0, 1])[0], "stride cex")
# n=3, s=2
S3 = shift(3)
y0, y1 = S3 @ S3 @ np.zeros(3), S3 @ S3 @ np.eye(3)[1]
ok((np.eye(3)[1][[0, 2]] == 0).all() and np.allclose(y0[[0, 2]], [0, 0]) and np.allclose(y1[[0, 2]], [1, 0]), "divisor cex")
# ゼロ詰め
A = np.array([[0.0, 1], [0, 0]])
S0 = np.array([[0.0, 0], [1, 0]])
v = np.array([1.0, 0])
ok(np.allclose(A @ S0 @ v, [1, 0]) and np.allclose(S0 @ A @ v, 0), "zero pad S0")
ok(np.allclose(A @ shift(2) @ v, [1, 0]) and np.allclose(shift(2) @ A @ v, 0), "zero pad S")
S0 = np.eye(6, k=-1)
C = sum(c * np.linalg.matrix_power(S0, k) for k, c in enumerate(rng.normal(size=3)))
ok(np.allclose(C @ S0, S0 @ C), "causal commutes S0")
Ac = np.array([[1.0, 0], [1, 1]])
ok(np.allclose(Ac @ shift(2) @ [1, 0], [0, 1]) and np.allclose(shift(2) @ Ac @ [1, 0], [1, 1]), "causal vs cyclic")
# 最大値プーリング
M2 = lambda y: (max(y[0], y[1]), max(y[2], y[3]))
x1, x2 = np.array([1, 0, 0, 0]), np.array([0, 1, 0, 0])
S = shift(4)
ok(M2(x1) == M2(x2) == (1, 0) and M2(S @ x1) == (1, 0) and M2(S @ x2) == (0, 1), "maxpool")

# 命題5.12・例5.13：総当たり
n = 6
vpat = np.array([2.0, 1, 0, 0, 0, 0])
S = shift(n)
data = [(np.linalg.matrix_power(S, p) @ vpat, int(p < n / 2)) for p in range(n)]
for _ in range(20):
    a = rng.normal(size=n)
    thr = rng.normal()
    F = lambda x: int(np.maximum(conv(a, x), 0).sum() > thr)
    ok(sum(F(x) == y for x, y in data) * 2 == n, "blind accuracy")
ok(all(int(np.argmax(np.linalg.matrix_power(S, p) @ np.eye(n)[0]) < n / 2) == int(p < n / 2) for p in range(n)), "argmax")


# 定理5.14：依存する入力を摂動で数える（添字は Z）
def receptive(ks, ss, weights):
    L = len(ks)

    def h(l, i, x):
        if l == 0:
            return x.get(i, 0.0)
        return sum(weights[l - 1][k] * h(l - 1, ss[l - 1] * i - k, x) for k in range(ks[l - 1]))

    i = 3
    J = int(np.prod(ss))
    return sorted(j for j in range(J * i - 60, J * i + 20) if abs(h(L, i, {j: 1.0})) > 1e-12), J * i


def R(ks, ss):
    return 1 + sum((k - 1) * int(np.prod(ss[:l])) for l, k in enumerate(ks))


for ks, ss in [((3, 3, 3), (2, 2, 1)), ((3, 3, 3), (2, 1, 2)), ((2, 4, 3), (1, 3, 2)), ((2, 2), (3, 1))]:
    dep, right = receptive(ks, ss, [rng.uniform(1, 2, k) for k in ks])
    ok(dep[-1] == right and right - dep[0] + 1 == R(ks, ss), "receptive")
ok(R((3, 3, 3), (2, 2, 1)) == 15 and R((3, 3, 3), (2, 1, 2)) == 11, "receptive values")
ok(2 * 16 + 1 >= 33 > 2 * 15 + 1 and 2 * 16 + 1 >= 32 > 2 * 15 + 1, "layers")
dep, right = receptive((2, 2), (1, 1), [[1, 1], [1, -1]])
ok(dep == [right - 2, right], "cancellation")


# 定理5.17：数値微分との比較と上界
def run(W, U, b, h, xs, phi):
    hs = [h]
    for x in xs:
        h = phi(W @ h + U @ x + b)
        hs.append(h)
    return hs


d, T, t = 3, 6, 2
W, U, b = rng.normal(size=(d, d)), rng.normal(size=(d, 2)), rng.normal(size=d)
xs = rng.normal(size=(T, 2))
hs = run(W, U, b, np.zeros(d), xs, np.tanh)
J = np.eye(d)
for s in range(t + 1, T + 1):
    J = np.diag(1 - hs[s] ** 2) @ W @ J
eps = 1e-6
num = np.column_stack([(run(W, U, b, hs[t] + eps * e, xs[t:], np.tanh)[-1]
                        - run(W, U, b, hs[t] - eps * e, xs[t:], np.tanh)[-1]) / (2 * eps) for e in np.eye(d)])
ok(np.allclose(J, num, atol=1e-7), "jacobian")
ok(np.linalg.norm(J, 2) <= np.linalg.norm(W, 2) ** (T - t) * (1 + 1e-12), "bound")
ok(abs(0.8 ** 10 - 0.1073741824) < 1e-15, "0.8^10")
h1, h2 = (0.5 * 8) ** 2, (0.5 * 16) ** 2
ok((h1, h2) == (16, 64) and (2 * 4 * 0.5) * (2 * 8 * 0.5) == 32, "cex z^2")

# 定理5.20：数値微分との比較
Y = rng.normal(size=(T, d))
loss = lambda W, U, b: sum(0.5 * np.sum((h - y) ** 2) for h, y in zip(run(W, U, b, np.ones(d), xs, np.tanh)[1:], Y))
hs = run(W, U, b, np.ones(d), xs, np.tanh)
g = np.zeros(d)
dW, dU, db = 0 * W, 0 * U, 0 * b
delta_next = np.zeros(d)
for s in range(T, 0, -1):
    g = (hs[s] - Y[s - 1]) + W.T @ delta_next
    delta = (1 - hs[s] ** 2) * g
    dW += np.outer(delta, hs[s - 1])
    dU += np.outer(delta, xs[s - 1])
    db += delta
    delta_next = delta
for M, G, which in ((W, dW, 0), (U, dU, 1), (b, db, 2)):
    num = np.zeros_like(M)
    for idx in np.ndindex(M.shape):
        args = [W, U, b]
        E = np.zeros_like(M)
        E[idx] = eps
        args[which] = M + E
        hi = loss(*args)
        args[which] = M - E
        num[idx] = (hi - loss(*args)) / (2 * eps)
    ok(np.allclose(G, num, atol=1e-5), "bptt")

# 命題5.21・例5.22
Q, _ = np.linalg.qr(rng.normal(size=(5, 5)))
ok(np.isclose(np.linalg.norm(np.linalg.matrix_power(Q, 30), 2), 1), "orth")
W = [[Fr(1, 2), Fr(4)], [Fr(0), Fr(1, 2)]]
mul = lambda A, B: [[sum(A[i][k] * B[k][j] for k in range(2)) for j in range(2)] for i in range(2)]
P = W
vals = []
for k in range(1, 9):
    ok(P[0][1] == Fr(8 * k, 2 ** k) and P[0][0] == Fr(1, 2 ** k), "power formula")
    vals.append(P[0][1])
    P = mul(P, W)
ok([vals[k - 1] for k in (1, 2, 3, 4, 5, 8)] == [4, 4, 3, 2, Fr(5, 4), Fr(1, 4)], "values")
J1 = np.array([[1.0, 1], [0, 1]])
ok(np.allclose(np.linalg.matrix_power(J1, 7), [[1, 7], [0, 1]]), "jordan")
A = np.array([[1.0, -1], [1, 1]])               # 複素固有値 1±i
lam, vec = np.linalg.eig(A.T)
wv = vec[:, 0]
v = rng.normal(size=2)
for k in (1, 5, 20):
    ok(np.linalg.norm(np.linalg.matrix_power(A, k) @ v) >= abs(lam[0]) ** k * abs(wv @ v) / np.linalg.norm(wv) * (1 - 1e-10), "left eigen bound")

# 定理5.23
for w in (1.2, 2.0, 5.0):
    lo, hi = 1e-6, 1.0
    for _ in range(100):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if np.tanh(w * mid) > mid else (lo, mid)
    hstar = lo
    lam = w * (1 - hstar ** 2)
    ok(0 < lam < 1, "lambda*")
    grid = np.linspace(1e-3, 3, 30000)
    sign = np.sign(np.tanh(w * grid) - grid)
    ok(np.count_nonzero(np.diff(sign)) == 1, "unique root")
    for h0 in (0.01, -0.3, 3.0):
        h = h0
        for _ in range(3000):
            h = np.tanh(w * h)
        ok(abs(abs(h) - hstar) < 1e-8 and np.sign(h) == np.sign(h0), "converge")
    if w == 2.0:
        ok(abs(hstar - 0.9575) < 5e-5 and abs(lam - 0.1664) < 5e-5, "values w=2")
h, p, table = 0.1, 1.0, []
for s in range(7):
    h = np.tanh(2 * h)
    l = 2 * (1 - h * h)
    p *= l
    table.append((round(h, 4), round(l, 4), round(p, 4)))
ok(table == [(0.1974, 1.9221, 1.9221), (0.3754, 1.7181, 3.3023), (0.6357, 1.1918, 3.9357),
             (0.8542, 0.5408, 2.1284), (0.9364, 0.2461, 0.5239), (0.9539, 0.1803, 0.0945),
             (0.9569, 0.1687, 0.0159)], "table")
ok(0.99 ** 100 > 0.3, "0.99^100")

# 5.8：定常ゲインと式(5.4)
for q, r, p_star in ((1, 2, 2.0), (1, 6, 3.0)):
    p = 10.0
    for _ in range(200):
        p = p * r / (p + r) + q
    ok(np.isclose(p, p_star), "steady p")
# 共分散から条件付き期待値を直接作り、定常ゲインの再帰と比べる
T, P0, q, r = 6, 1.0, 1.0, 2.0
var_s = [P0 + q * t for t in range(T + 1)]
Cyy = np.array([[var_s[min(i, j)] + (r if i == j else 0) for j in range(1, T + 1)] for i in range(1, T + 1)])
csy = np.array([var_s[j] for j in range(1, T + 1)])          # Cov(s_T, y_j)
coef = np.linalg.solve(Cyy, csy)
ok(np.allclose(coef, [0.5 * 0.5 ** (T - j) for j in range(1, T + 1)]), "kalman = regression")
# HMM の前向き再帰を総当たりと比べる
P = np.array([[0.8, 0.2], [0.4, 0.6]])
B = np.array([[0.9, 0.1], [0.3, 0.7]])
p0 = np.array([0.5, 0.5])
ys = [0, 1, 1]
pi = p0.copy()
for y in ys:
    pi = B[:, y] * (P.T @ pi)
    pi /= pi.sum()
tot = np.zeros(2)
for path in itertools.product(range(2), repeat=4):
    pr = p0[path[0]]
    for t, y in enumerate(ys):
        pr *= P[path[t], path[t + 1]] * B[path[t + 1], y]
    tot[path[-1]] += pr
ok(np.allclose(pi, tot / tot.sum()), "hmm")
g = rng.normal(size=5)
c = 0.5
gc = g * min(1, c / np.linalg.norm(g))
ok(np.isclose(np.linalg.norm(gc), min(np.linalg.norm(g), c)) and np.allclose(gc / np.linalg.norm(gc), g / np.linalg.norm(g)), "clip")

# 演習
A1 = np.array([[3, 0, 0, -1], [-1, 3, 0, 0], [0, -1, 3, 0], [0, 0, -1, 3]], float)
ok(np.allclose(A1, circ([3, -1, 0, 0])) and np.allclose(A1 @ shift(4), shift(4) @ A1), "A1")
ok(np.allclose(np.sort_complex(np.linalg.eigvals(A1)), np.sort_complex(np.array([2, 3 + 1j, 4, 3 - 1j]))), "A1 eig")
ok(np.isclose(np.linalg.norm(A1, 2), 4) and np.allclose(A1 @ [1, -1, 1, -1], [4, -4, 4, -4]), "A1 norm")
W = np.array([[0.0, 2], [2, 0]])
ok(np.isclose(np.linalg.norm(W, 2), 2) and np.allclose(W.T @ W, 4 * np.eye(2)), "A3")
hs_ = 0.9
for _ in range(100):
    hs_ = np.tanh(2 * hs_)
lam = 2 * (1 - hs_ ** 2)
for T in (5, 10):
    ok(np.isclose(np.linalg.norm(np.linalg.matrix_power(W, T), 2), 2 ** T), "A3 zero")
    J = np.linalg.matrix_power((1 - hs_ ** 2) * W, T)
    ok(np.isclose(np.linalg.norm(J, 2), lam ** T), "A3 fixed")
    ok(np.allclose(np.tanh(W @ [hs_, hs_]), [hs_, hs_]), "A3 state")
# B1
for n in (4, 6, 8):
    F = lambda a, x: 2 / n * conv(a, x)[::2].sum()
    S = shift(n)
    M = np.array([[F(ea, S @ ex) - F(ea, ex) for ex in np.eye(n)] for ea in np.eye(n)])
    # 差は a について線形。零空間が {sum (-1)^k a_k = 0} であること
    alt = (-1.0) ** np.arange(n)
    ok(np.linalg.matrix_rank(M) == 1 and np.allclose(M, np.outer(alt, M[0])), "B1")
    a, x = rng.normal(size=n), rng.normal(size=n)
    ok(np.isclose(F(a, S @ S @ x), F(a, x)), "B1 two-shift")
ok(2 / 4 * conv([2, 1, 0, 0], np.eye(4)[0])[::2].sum() == 1 and 2 / 4 * conv([2, 1, 0, 0], np.eye(4)[1])[::2].sum() == 0.5, "B1 example")
sign = (-1.0) ** np.arange(4)
ok(not np.isclose(sign @ np.array([2, 1, 0, 0]), 0) and np.isclose(sign @ np.array([0.5, 0.5, 0, 0]), 0), "B1 alternating sums")
# B2（厳密な有理数）
w, u = Fr(1, 2), Fr(1)
xs_, ys_ = [1, 0, 0], [0, 0, 1]


def J_of(w):
    h, tot = Fr(0), Fr(0)
    for x, y in zip(xs_, ys_):
        h = w * h + u * x
        tot += (h - y) ** 2 / 2
    return tot


eps = Fr(1, 10 ** 8)
ok(abs((J_of(w + eps) - J_of(w - eps)) / (2 * eps) + Fr(1, 4)) < Fr(1, 10 ** 12), "B2")
g3 = w * w - 1
g2 = w + w * g3
ok((g3, g2, 1 + w * g2, g3 * w) == (Fr(-3, 4), Fr(1, 8), Fr(17, 16), Fr(-3, 8)), "B2 values")
# B3
W = np.array([[2, 1], [0, 0.5]])
ok(np.allclose(np.array([3, 2]) @ W, [6, 4]) and np.allclose(W @ [2, -3], [1, -1.5]), "B3")
# B4
m0, ys_ = 0.7, rng.normal(size=8)
m = m0
for y in ys_:
    m = Fr(2, 3).__float__() * m + y / 3
ok(np.isclose(m, (2 / 3) ** 8 * m0 + sum((2 / 3) ** j * ys_[7 - j] for j in range(8)) / 3), "B4 sum")
ok(Fr(2, 3) ** 5 > Fr(1, 10) > Fr(2, 3) ** 6, "B4 k")
ok(Fr(3 * 6, 9) + 1 == 3 and Fr(3, 9) == Fr(1, 3), "B4 p")
# C1
n = 6
S = shift(n)
a, wv, x, b = rng.normal(size=n), rng.normal(size=n), rng.normal(size=n), 0.4
f = lambda x, a, b: wv @ np.tanh(conv(a, x) + b)
fbar = lambda x, a, b: np.mean([f(np.linalg.matrix_power(S, m) @ x, a, b) for m in range(n)])
ok(np.isclose(fbar(x, a, b), wv.mean() * np.tanh(conv(a, x) + b).sum()), "C1 formula")
for e_ in np.eye(n):
    g1 = (fbar(x, a + 1e-6 * e_, b) - fbar(x, a - 1e-6 * e_, b)) / 2e-6
    g2_ = (fbar(S @ x, a + 1e-6 * e_, b) - fbar(S @ x, a - 1e-6 * e_, b)) / 2e-6
    ok(np.isclose(g1, g2_, atol=1e-6), "C1 grad")
wv4 = np.array([1.0, 1, 0, 0])
ok(all((wv4 @ np.eye(4)[p] > 0.5) == (p < 2) for p in range(4)) and wv4.mean() == 0.5, "C1 example")

# 5.2節の重ね合わせの例：n は4以上の偶数。n=3 では積が sqrt(3)
for n in (4, 6, 8, 10):
    avg = np.r_[0.5, 0.5, np.zeros(n - 2)]
    dif = np.r_[1.0, -1, np.zeros(n - 2)]
    ok(np.allclose(conv(avg, dif), np.r_[0.5, 0, -0.5, np.zeros(n - 3)]), "a*b even n")
    ok(np.isclose(np.linalg.norm(circ(avg), 2) * np.linalg.norm(circ(dif), 2), 2)
       and np.linalg.norm(circ(conv(avg, dif)), 2) <= 1 + 1e-12, "norm product even n")
ok(np.isclose(np.linalg.norm(circ([0.5, 0.5, 0]), 2) * np.linalg.norm(circ([1, -1, 0]), 2), np.sqrt(3)), "n=3 product")

# 共有した核の勾配：J = sum sin(y_i)*c_i を数値微分と比べる
n = 7
a, x, c = rng.normal(size=n), rng.normal(size=n), rng.normal(size=n)
Jk = lambda a: c @ np.sin(conv(a, x))
delta = c * np.cos(conv(a, x))
formula = np.array([sum(delta[i] * x[(i - k) % n] for i in range(n)) for k in range(n)])
numeric = np.array([(Jk(a + 1e-6 * e_) - Jk(a - 1e-6 * e_)) / 2e-6 for e_ in np.eye(n)])
ok(np.allclose(formula, numeric, atol=1e-7), "shared kernel gradient")


# 定理5.14の周期版：J_L が n を割り切るとき、Z に延長した値と一致する
def periodic_net(x, ws, ss, Z):
    n = len(x)
    if Z:
        def h(l, i):
            if l == 0:
                return x[i % n]
            return np.tanh(sum(ws[l - 1][k] * h(l - 1, ss[l - 1] * i - k) for k in range(len(ws[l - 1]))))
        J = int(np.prod(ss))
        return np.array([h(len(ws), i) for i in range(n // J)])
    v = x
    for w_, s in zip(ws, ss):
        m = len(v)
        v = np.array([np.tanh(sum(w_[k] * v[(s * i - k) % m] for k in range(len(w_)))) for i in range(m // s)])
    return v


x = rng.normal(size=12)
ws = [rng.normal(size=3) for _ in range(3)]
for ss in ((2, 3, 1), (2, 1, 2), (3, 2, 2)):
    ok(np.allclose(periodic_net(x, ws, ss, True), periodic_net(x, ws, ss, False)), "periodic stride")

# 歩幅 (5,1)、幅 (2,2)：区間の中に使われない入力が残る
dep, right = receptive((2, 2), (5, 1), [[1.0, 1.3], [1.1, 1.7]])
ok(dep == [right - 6, right - 5, right - 1, right] and R((2, 2), (5, 1)) == 7, "gap example")

print(f"all {checks} checks passed")
