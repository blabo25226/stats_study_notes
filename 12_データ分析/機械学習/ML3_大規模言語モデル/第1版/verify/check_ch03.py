"""ML3 第3章の本文と解答の数値・恒等式・反例の検算。不一致なら AssertionError で非0終了。

本文の式を写すだけにせず、総当たり、数値微分、素朴な反復で別に計算して突き合わせる。
"""
import itertools
import math

import numpy as np

rng = np.random.default_rng(20270110)
L2, L3 = math.log(2), math.log(3)


def close(a, b, tol=1e-9):
    a, b = np.asarray(a, float), np.asarray(b, float)
    assert a.shape == b.shape or a.size == 1 or b.size == 1, (a.shape, b.shape)
    assert np.max(np.abs(a - b)) < tol, (a, b)


def softmax(z):
    e = np.exp(np.asarray(z, float) - np.max(z))
    return e / e.sum()


def causal_att(q, k, v, mask=True):
    """定義の素朴な二重ループ。q,k: T×dk、v: T×dv。"""
    T, dk = q.shape
    A = np.zeros((T, T))
    for t in range(T):
        S = range(t + 1) if mask else range(T)
        A[t, list(S)] = softmax([q[t] @ k[j] / math.sqrt(dk) for j in S])
    return A, A @ v


def jac(p):
    return np.diag(p) - np.outer(p, p)


def opnorm(M):
    return np.linalg.norm(M, 2)


def numjac(f, x, h=1e-6):
    return np.column_stack([(f(x + h * e) - f(x - h * e)) / (2 * h) for e in np.eye(len(x))])


def C(d):
    return np.eye(d) - np.ones((d, d)) / d


def RMS(x, eps=0.0):
    return x / math.sqrt(x @ x / len(x) + eps)


def LN(x, eps=0.0):
    return RMS(x - x.mean(), eps)


# ---- 定義と通しの例 ----
A, _ = causal_att(np.ones((3, 1)), np.array([[0], [L2], [L3]]), np.ones((3, 1)))
close(A, [[1, 0, 0], [1 / 3, 2 / 3, 0], [1 / 6, 1 / 3, 1 / 2]])

X0 = np.array([[2.0, 0], [0, 4.0]])
Y = np.array([LN(r) for r in X0])
close(Y, [[1, -1], [-1, 1]])
Q = Y @ (L2 / math.sqrt(2) * np.eye(2))
A, O = causal_att(Q, Y, Y)
close(A, [[1, 0], [0.2, 0.8]])
X1 = X0 + O
close(X1, [[3, -1], [-0.6, 4.6]])
Z = np.array([LN(r) for r in X1])
close(Z, [[1, -1], [-1, 1]])
ua = L2 / 2 * np.array([1, -1])
U = np.column_stack([ua, -ua, [0, 0]])
close(softmax(Z[0] @ U), [4 / 7, 1 / 7, 2 / 7])
close(softmax(Z[1] @ U), [1 / 7, 4 / 7, 2 / 7])
assert abs(softmax(Z[0] @ U)[1] * softmax(Z[1] @ U)[2] - 2 / 49) < 1e-12

# 保存した鍵と値で1行を足す例（3行を最初から計算して突き合わせる）
X3 = np.array([[2.0, 0], [0, 4.0], [2.0, 0]])
Y3 = np.array([LN(r) for r in X3])
A3, O3 = causal_att(Y3 @ (L2 / math.sqrt(2) * np.eye(2)), Y3, Y3)
close(A3[:2, :2], A)
close(A3[2], [4 / 9, 1 / 9, 4 / 9])
close(O3[2], [7 / 9, -7 / 9])
close(X3[2] + O3[2], [25 / 9, -7 / 9])
close(softmax(LN(X3[2] + O3[2]) @ U), [4 / 7, 1 / 7, 2 / 7])

# 定理の(H2)を外した例
for inp, first in (([0.0], 0.0), ([0.0, 2.0], 1.0)):
    v = np.array(inp)[:, None]
    _, o = causal_att(0 * v, 0 * v, v, mask=False)
    close(o[0, 0], first)

# 長さによらないこと（d=6, 2頭, 2層、素朴な実装）と終端の下限
d, h, K, T = 6, 2, 5, 7
W = [[rng.normal(size=(d, d)) for _ in range(6)] for _ in range(2)]
Em, Um = rng.normal(size=(d, K)), rng.normal(size=(d, K))
gf, bf = rng.normal(size=d), rng.normal(size=d)


def net(w, eps=1e-5):
    X = Em[:, w].T
    for WQ, WK, WV, WO, W1, W2 in W:
        Y = np.array([LN(r, eps) for r in X])
        dk = d // h
        heads = [causal_att(Y @ WQ[:, s], Y @ WK[:, s], Y @ WV[:, s])[1]
                 for s in (slice(0, dk), slice(dk, d))]
        X = X + np.concatenate(heads, 1) @ WO
        X = X + np.tanh(np.array([LN(r, eps) for r in X]) @ W1) @ W2
    return np.array([gf * LN(r, eps) + bf for r in X])


w = rng.integers(0, K, T)
full = net(w)
for t in range(1, T + 1):
    close(net(w[:t]), full[:t], 1e-10)
M = (np.abs(gf).max() * math.sqrt(d) + np.linalg.norm(bf)) * np.linalg.norm(Um, axis=0).max()
assert min(softmax(z @ Um)[-1] for z in full) >= math.exp(-2 * M) / K

# 多頭注意を頭ごとの和で書く式
dh, hh = 6, 3
Yr = rng.normal(size=(4, dh))
WQs, WKs, WVs = (rng.normal(size=(hh, dh, dh // hh)) for _ in range(3))
WOm = rng.normal(size=(dh, dh))
atts = [causal_att(Yr @ WQs[r], Yr @ WKs[r], Yr @ WVs[r]) for r in range(hh)]
close(np.concatenate([o for _, o in atts], 1) @ WOm,
      sum(atts[r][0] @ Yr @ (WVs[r] @ WOm[2 * r:2 * r + 2]) for r in range(hh)))
assert 2 * 1000 * 512 == 1024000 and 2 * (6 * 512) * 512 == 12 * 512 ** 2

# ---- 内積の分散（±1 の総当たり） ----
signs = lambda n: [np.array(s, float) for s in itertools.product([-1, 1], repeat=n)]
S = signs(4)
vals = np.array([q @ k for q in S for k in S])
close(vals.mean(), 0)
close(vals.var(), 4)
close(np.var([q @ q for q in S]), 0)                       # (H1)を外す
assert np.mean([q @ q for q in S]) == 4
one = np.ones(4)
vals = np.array([(a * one) @ (b * one) for a in (-1, 1) for b in (-1, 1)])
close([vals.mean(), vals.var()], [0, 16])                  # (H3)を外す
assert one @ one == 4                                      # (H2)の平均0を外す

# 一般式 E(q'k)^2 = tr(Mq Mk)
Aq, Ak = rng.normal(size=(3, 3)), rng.normal(size=(3, 3))
S3 = signs(3)
lhs = np.mean([((Aq @ a) @ (Ak @ b)) ** 2 for a in S3 for b in S3])
close(lhs, np.trace(Aq @ Aq.T @ Ak @ Ak.T), 1e-8)

# 条件付き分散と2乗の共分散（q の長さが変わる離散分布で総当たり）
qs = [c * q for c in (1, 2) for q in signs(2)]
ks = signs(2)
trip = np.array([[q @ a, q @ b] for q in qs for a in ks for b in ks])
close(np.cov(trip.T, bias=True)[0, 1], 0)
sq = trip ** 2
close(np.cov(sq.T, bias=True)[0, 1], np.var([q @ q for q in qs]))

# 初期化の直後：W の成分 ±1/sqrt(d) の総当たり
d0, dk0 = 2, 2
y, yp = np.array([1.0, -1.0]), np.array([-1.0, 1.0])
Ws = [s.reshape(d0, dk0) / math.sqrt(d0) for s in signs(d0 * dk0)]
vals = np.array([(a.T @ y) @ (b.T @ yp) for a in Ws for b in Ws])
close([vals.mean(), vals.var()], [0, dk0])
# 行列を共有した場合の平均 sqrt(dk) y'y_j/d（割った後）
for other in (y, yp):
    m = np.mean([(a.T @ y) @ (a.T @ other) for a in Ws]) / math.sqrt(dk0)
    close(m, math.sqrt(dk0) * (y @ other) / d0)

# ---- ヤコビ行列の上下界 ----
for _ in range(3000):
    n = int(rng.integers(2, 8))
    p = softmax(rng.normal(size=n) * rng.choice([0.1, 1, 5]))
    nJ, m = opnorm(jac(p)), p.max()
    low = (p * (1 - p)).max()
    assert low - 1e-12 <= nJ <= 2 * low + 1e-12 and 2 * low <= 2 * (1 - m) + 1e-12
    if n == 2:
        close(nJ, 2 * p[0] * p[1])
close(numjac(softmax, np.array([0.3, -1.0, 0.7])), jac(softmax([0.3, -1.0, 0.7])), 1e-8)
for kap in (1, 6):
    p = softmax(kap * L2 * np.array([1.0, 0, 0]))
    close(p, np.array([2 ** kap, 1, 1]) / (2 ** kap + 2))
close(opnorm(jac(np.array([0.5, 0.25, 0.25]))), 3 / 8)
assert opnorm(jac(np.array([64, 1, 1]) / 66)) <= 2 / 33 and abs(2 / 33 - 0.061) < 5e-4
for g, r in (([1.0, 1, 0], 2), ([2.0, 2, 2, -1], 3)):
    close(opnorm(jac(softmax(60 * np.array(g)))), 1 / r)
for _ in range(500):
    g = rng.normal(size=5)
    top = np.sort(g)[::-1]
    c, Dl = rng.uniform(0.5, 10), top[0] - top[1]
    p = softmax(c * g)
    assert 1 - p.max() <= 4 * math.exp(-c * Dl) + 1e-12
    assert opnorm(jac(p)) <= 8 * math.exp(-c * Dl) + 1e-12

# ---- 正規化 ----
x = np.array([1.0, -1.0])
close(RMS(x), x)
close(RMS(x + 1), [math.sqrt(2), 0])
close(LN(x + 1), x)
close(LN(-x), -x)
assert abs(1 / math.sqrt(1.01) - 0.995) < 5e-4 and abs(0.01 / math.sqrt(0.0101) - 0.100) < 1e-3
for eps in (0.0, 0.3):
    for _ in range(20):
        v = rng.normal(size=4)
        rho = math.sqrt(v @ v / 4 + eps)
        D = (np.eye(4) - np.outer(v, v) / (4 * rho ** 2)) / rho
        close(numjac(lambda z: RMS(z, eps), v), D, 1e-6)
        close(np.sort(np.linalg.eigvalsh(D)), np.sort([eps / rho ** 3] + [1 / rho] * 3))
        g = rng.normal(size=4)
        close(numjac(lambda z: g * LN(z, eps) + 1, v), np.diag(g) @ (
            (np.eye(4) - np.outer(C(4) @ v, C(4) @ v) / (4 * (np.var(v) + eps))) / math.sqrt(np.var(v) + eps)) @ C(4), 1e-6)
assert abs(1 / math.sqrt(1e-5) - 316) < 1

# ---- 残差と正規化の位置 ----
x = np.array([math.sqrt(2), 0])
a, b = 0.7, -0.4
Mm = np.diag([a, b])
close(numjac(lambda z: z + Mm @ RMS(z), x), np.diag([1, 1 + b]), 1e-7)
close(numjac(lambda z: RMS(z + Mm @ z), x), np.diag([0, (1 + b) / (1 + a)]), 1e-7)
v = rng.normal(size=3)
D = numjac(lambda z: RMS(z, 0.2), v)
Mz = -np.linalg.inv(D)
close(numjac(lambda z: z + Mz @ RMS(z, 0.2), v), np.zeros((3, 3)), 1e-4)
J = numjac(lambda z: RMS(z + np.tanh(z)), v)
assert np.linalg.matrix_rank(J, tol=1e-6) <= 2

# 残差の枝の分散（総当たり：y は ±(1,-1)、W の成分 ±s/sqrt(2)）
sig, Lb = 0.8, 3
Ws = [s.reshape(2, 2) * sig / math.sqrt(2) for s in signs(4)]
tot = []
for seq in itertools.product(range(16), repeat=Lb):
    xv = np.array([5.0, -3.0])
    for i in seq:
        xv = xv + Ws[i] @ LN(xv)
    tot.append(xv[0] ** 2)
close(np.mean(tot), 25 + Lb * sig ** 2, 1e-8)
vals = [(x0 + 3 * r) ** 2 for x0 in (-1, 1) for r in (-1, 1)]
close(np.mean(vals), 1 + 9)

# ---- 回転位置符号 ----
R = lambda th: np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])


def Rm(m, th):
    n = 2 * len(th)
    Mx = np.zeros((n, n))
    for j, a in enumerate(th):
        Mx[2 * j:2 * j + 2, 2 * j:2 * j + 2] = R(m * a)
    return Mx


th = [1.0, 0.31, 0.05]
for _ in range(50):
    q, k = rng.normal(size=6), rng.normal(size=6)
    m, n, s = (int(i) for i in rng.integers(-20, 20, 3))
    close((Rm(m, th) @ q) @ (Rm(n, th) @ k), q @ Rm(n - m, th) @ k)
    close((Rm(m + s, th) @ q) @ (Rm(n + s, th) @ k), (Rm(m, th) @ q) @ (Rm(n, th) @ k))
th = [math.pi / 2, math.pi / 3]
assert [D for D in range(1, 40) if np.allclose(Rm(D, th), np.eye(4))] == [12, 24, 36]
assert not any(np.allclose(Rm(D, [1.0]), np.eye(2), atol=1e-3) for D in range(1, 44))
T = 3
qq = np.array([R(t * math.pi / 2) @ [math.sqrt(2) * L2, 0] for t in range(1, T + 1)])
kk = np.array([R(j * math.pi / 2) @ [1, 0] for j in range(1, T + 1)])
_, o = causal_att(qq, kk, np.array([[1.0], [0], [0]]))
close(o[:, 0], [1, 1 / 3, 1 / 7])
assert not np.allclose(R(1 * math.pi / 2) @ [1, 0], R(2 * math.pi / 2) @ [1, 0])  # 値を回すと s で変わる
# 演習 A4
close((R(2 * math.pi / 3) @ [1, 0]) @ (R(5 * math.pi / 3) @ [1, 0]), -1)
close([math.cos(i * math.pi / 3) for i in range(4)], [1, 0.5, -0.5, -1])

# ---- 母数と掛け算の回数（配列を作って数える） ----


def count_params(d, h, L, K, dk=None):
    dk = dk or d // h
    arrs = []
    for _ in range(L):
        arrs += [np.empty((d, dk)) for _ in range(3 * h)] + [np.empty((h * dk, d))]
        arrs += [np.empty((d, 4 * d)), np.empty((4 * d, d)), np.empty(4 * d), np.empty(d)]
        arrs += [np.empty(d) for _ in range(4)]
    arrs += [np.empty(d), np.empty(d), np.empty((d, K)), np.empty((d, K))]
    return sum(a.size for a in arrs)


assert count_params(64, 4, 2, 1000) == 227584 == count_params(64, 8, 2, 1000)
assert count_params(64, 4, 2, 1000) == 2 * (12 * 64 ** 2 + 9 * 64) + 128 + 128000
assert 12 * 64 ** 2 + 9 * 64 == 49728
assert 3 * 8 * 64 * 16 == 24576 and 8 * 16 * 64 == 8192
assert 4 * 512 ** 2 == 1048576 and 8 * 512 ** 2 == 2097152 and 9 * 512 == 4608
assert 4608 / (12 * 512 ** 2) < 0.002
flop_full = lambda t, d: 12 * t * d * d + sum(2 * (i + 1) * d for i in range(t))
for t, d in ((1, 4), (7, 8), (100, 64)):
    assert flop_full(t, d) == 12 * t * d * d + t * (t + 1) * d
cache = sum(12 * 64 ** 2 + 2 * t * 64 for t in range(1, 101))
rec = sum(flop_full(t, 64) for t in range(1, 101))
assert cache == 5561600 == flop_full(100, 64) and rec == 270195200
assert rec == 6 * 100 * 101 * 64 ** 2 + 100 * 101 * 102 * 64 // 3 and abs(rec / cache - 48.6) < 0.05
assert min(t for t in range(1, 2000) if t * (t + 1) * 64 > 12 * t * 64 ** 2) == 768
assert 12 * (6 * 9) * 9 ** 2 == 2 * (6 * 9) ** 2 * 9

# ---- 誤りの例(d)：マスクなしは答えを見る ----
c = lam = 40.0
for xv in (1.0, -1.0):
    w2 = softmax([0.0, c])          # 位置1が (bos, x1) を読む重み
    o1 = w2 @ [1.0, xv]
    p = softmax([lam * o1, 0.0])
    assert p[0 if xv > 0 else 1] > 1 - 1e-9
assert softmax([lam * 1.0, 0.0])[1] < 1e-9

# ---- 演習の解答 ----
A, o = causal_att(np.ones((3, 1)), np.array([[0], [L2], [L3]]), np.array([[6.0], [0], [6]]))
close(o[:, 0], [6, 2, 4])
close(causal_att(np.ones((3, 1)), np.array([[0], [L2], [L3]]), np.array([[6.0], [0], [6]]), mask=False)[1][0, 0], 4)
# B1
mu, dk = 0.5, 3
vals = np.array([q @ (mu + k) for q in signs(dk) for k in signs(dk)])
close([vals.mean(), vals.var()], [0, dk * (1 + mu ** 2)])
atoms, pr = [-2.0, 0.0, 2.0], [1 / 8, 3 / 4, 1 / 8]  # 平均0、分散1、4次モーメント4
vals, wts = [], []
for idx in itertools.product(range(3), repeat=dk):
    q = np.array([atoms[i] for i in idx])
    vals.append(q @ q)
    wts.append(np.prod([pr[i] for i in idx]))
mean = np.dot(wts, vals)
close([mean, np.dot(wts, (np.array(vals) - mean) ** 2)], [dk, dk * 3])
# B2
x = np.array([3.0, -1.0])
for z in (x, 5 * x, x + 1):
    close(LN(z), [1, -1])
close(RMS(x), x / math.sqrt(5))
close(RMS(5 * x), x / math.sqrt(5))
close(RMS(x + 1), [math.sqrt(2), 0])
close(LN(x, 1), np.array([2, -2]) / math.sqrt(5))
close(LN(5 * x, 1), np.array([10, -10]) / math.sqrt(101))
assert abs(2 / math.sqrt(5) - 0.894) < 5e-4 and abs(10 / math.sqrt(101) - 0.995) < 5e-4
close(numjac(RMS, x), np.array([[1, 3], [3, 9]]) / (10 * math.sqrt(5)), 1e-7)
# B4
for cc, indep, same in ((1.0, 49, 2305), (1 / math.sqrt(48), 2, 49)):
    close(1 + 48 * cc ** 2, indep)
    close(1 + (48 * cc) ** 2, same)
# C1
for _ in range(300):
    n = 4
    s = rng.normal(size=n) * 3
    V = rng.normal(size=(3, n))
    p = softmax(s)
    Do = numjac(lambda z: V @ softmax(z), s)
    close(Do, V @ jac(p), 1e-6)
    i = int(np.argmax(s))
    Dl = np.sort(s)[-1] - np.sort(s)[-2]
    Mc = V - V[:, [i]]
    assert opnorm(V @ jac(p)) <= opnorm(Mc) * opnorm(jac(p)) + 1e-9
    assert opnorm(V @ jac(p)) <= 2 * (n - 1) ** 1.5 * np.linalg.norm(Mc, axis=0).max() * math.exp(-Dl) + 1e-9
# C2
B, _ = np.linalg.qr(rng.normal(size=(3, 3)))
P = lambda m: np.linalg.matrix_power(B, m)
q, k = rng.normal(size=3), rng.normal(size=3)
for m, n, s in ((2, 5, 3), (-3, 4, -7)):
    close((P(m) @ q) @ (P(n) @ k), q @ P(n - m) @ k)
    close((P(m + s) @ q) @ (P(n + s) @ k), (P(m) @ q) @ (P(n) @ k))
# C3


def two_layers(x, mask):
    out = []
    v = np.array(x, float)[:, None]
    for _ in range(2):
        _, v = causal_att(0 * v, 0 * v, v, mask)
        out.append(v[:, 0])
    return out


for got, want in zip(two_layers([6, 0], True) + two_layers([6, 0, 12], True),
                     [[6, 3], [6, 4.5], [6, 3, 6], [6, 4.5, 5]]):
    close(got, want)
for got, want in zip(two_layers([6, 0], False) + two_layers([6, 0, 12], False),
                     [[3, 3], [3, 3], [6, 6, 6], [6, 6, 6]]):
    close(got, want)
# A1
assert sum(1 for t in range(1, 6) for j in range(1, t + 1)) == 15

# ---- 最初の図の値（乱数の種7） ----
g = np.random.default_rng(7)
q, k = g.standard_normal(1024), g.standard_normal((8, 1024))
fig = {4: ([.0999, .0716, .1546, .1017, .0885, .1661, .1281, .1895], [.0729, .0374, .1744, .0754, .0571, .2013, .1197, .2618]),
       64: ([.0586, .1816, .2436, .0224, .1478, .0843, .1241, .1378], [0, .0844, .8859, 0, .0162, .0002, .004, .0093]),
       1024: ([.1618, .087, .0999, .026, .3926, .0821, .0713, .0793], [0, 0, 0, 0, 1, 0, 0, 0])}
for dk, (div, raw) in fig.items():
    s = k[:, :dk] @ q[:dk]
    close(softmax(s / math.sqrt(dk)), div, 5.1e-5)
    close(softmax(s), raw, 5.1e-5)

print("check_ch03: all assertions passed")
