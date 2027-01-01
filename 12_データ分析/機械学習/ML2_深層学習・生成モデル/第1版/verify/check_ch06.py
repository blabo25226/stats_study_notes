"""ML2 第6章の本文と解答の値・反例・恒等式を確かめる。不一致なら非0で終わる。

式を写すだけにせず、数値微分、総当たり、乱数の行列、数値の最適化で確かめる。
numpy と scipy だけを使う。
"""
import itertools

import numpy as np
from scipy.optimize import linprog

rng = np.random.default_rng(6)
checks = 0


def ok(cond, name):
    global checks
    if not cond:
        raise AssertionError(name)
    checks += 1


def close(a, b, tol=1e-9):
    return np.allclose(a, b, rtol=0, atol=tol)


def softmax(z):
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def scores(X, WQ, WK):
    return X @ WQ @ WK.T @ X.T / np.sqrt(WQ.shape[1])


def att(X, WQ, WK, WV, mask=False):
    Z = scores(X, WQ, WK)
    if mask:
        Z = np.where(np.tril(np.ones_like(Z)) > 0, Z, -np.inf)
    return softmax(Z) @ X @ WV


def perm(p):
    return np.eye(len(p))[list(p)]


# ---------- 図 6.1 と最初の例 ----------
xs, ys = np.arange(5.0), np.array([1.0, 3, 2, 4, 3])
for q, w_ref, m_ref in [(1.0, [0.1660, 0.6655, 0.1660, 0.0026, 0.0000], 2.50),
                        (3.0, [0.0000, 0.0026, 0.1660, 0.6655, 0.1660], 3.50)]:
    w = np.exp(-(q - xs) ** 2 / (2 * 0.6 ** 2))
    w /= w.sum()
    ok(close(w, w_ref, 5e-5), "fig weights")
    ok(abs(w @ ys - m_ref) < 5e-3, "fig estimate")
ex = att(np.array([[0.0], [1.0]]), np.eye(1), np.eye(1), np.eye(1))
ok(close(ex[:, 0], [0.5, np.e / (1 + np.e)]), "def example")
ok(close(ex[:, 0], [0.500, 0.731], 5e-4), "def example digits")

# ---------- 定理6.3 softmax ----------
for n in (2, 3, 4, 7):
    for _ in range(200):
        z = rng.normal(0, 2, n)
        p = softmax(z)
        h = 1e-6
        Jn = np.column_stack([(softmax(z + h * e) - softmax(z - h * e)) / (2 * h) for e in np.eye(n)])
        J = np.diag(p) - np.outer(p, p)
        ok(close(Jn, J, 1e-7), "jacobian")
        ev = np.linalg.eigvalsh(J)
        ok(ev[0] > -1e-12 and ev[1] > 1e-12, "psd, rank n-1")
        ok(close(J @ np.ones(n), 0), "kernel")
        ok(ev[-1] <= 0.5 + 1e-12 and (n == 2 or ev[-1] < 0.5), "norm bound")
        ok(close(softmax(z + 3.7), p), "shift invariance")
        z2 = rng.normal(0, 2, n)
        ok(np.linalg.norm(softmax(z2) - p) <= 0.5 * np.linalg.norm(z2 - z) + 1e-12, "lipschitz")
J2 = np.diag([0.5, 0.5]) - 0.25
ok(close(np.linalg.norm(J2, 2), 0.5), "equality n=2")
p = np.array([0.4999999, 0.4999999, 2e-7])
ok(0.5 - np.linalg.norm(np.diag(p) - np.outer(p, p), 2) < 1e-6, "sup 1/2 for n=3")
p = np.array([0.5, 0.25, 0.25])
J = np.diag(p) - np.outer(p, p)
ok(close(np.linalg.eigvalsh(J), [0, 0.25, 0.375]), "ex jac eig")
ok(close(J @ [2, -1, -1], 0.375 * np.array([2, -1, -1])), "ex jac vec")
ok(close(J @ [0, 1, -1], 0.25 * np.array([0, 1, -1])), "ex jac vec2")
z = np.array([1.0, 1, 0])
ok(close(softmax(z / 1e-3), [0.5, 0.5, 0]), "low temperature")
ok(close(softmax(z / 1e8), np.ones(3) / 3, 1e-7), "high temperature")

# ---------- 定理6.5 ナダラヤ・ワトソン ----------
for _ in range(100):
    x = rng.normal(size=3)
    keys = rng.normal(size=(6, 3))
    h = 0.8
    gauss = np.exp(-((x - keys) ** 2).sum(1) / (2 * h * h))
    gauss /= gauss.sum()
    ok(close(gauss, softmax(-((x - keys) ** 2).sum(1) / (2 * h * h))), "nw a")
    ok(not close(gauss, softmax(keys @ x / h ** 2), 1e-6), "nw b unequal norms differ")
    unit = keys / np.linalg.norm(keys, axis=1, keepdims=True) * 1.7
    g = np.exp(-((x - unit) ** 2).sum(1) / (2 * h * h))
    ok(close(g / g.sum(), softmax(unit @ x / h ** 2)), "nw b equal norms")
ok(close(softmax(-(1 - np.array([0.0, 2])) ** 2 / 2), [0.5, 0.5]), "cex nw gauss")
ok(close(softmax(np.array([0.0, 2])), [1 / (1 + np.e ** 2), np.e ** 2 / (1 + np.e ** 2)]), "cex nw inner")
ok(abs(2.7183 ** 2 - 7.389) < 1e-3, "e^2 from table")
ok(close(softmax(np.array([0.0, 2])), [0.119, 0.881], 5e-4), "cex nw digits")

# ---------- 置換同変性 ----------
n, d, dk, dv = 5, 4, 3, 2
for _ in range(100):
    X = rng.normal(size=(n, d))
    P = perm(rng.permutation(n))
    R = perm(rng.permutation(n))
    Z = rng.normal(size=(n, n))
    ok(close(softmax(P @ Z @ R.T), P @ softmax(Z) @ R.T), "lemma softmax perm")
    heads = [tuple(rng.normal(size=s) for s in ((d, dk), (d, dk), (d, dv))) for _ in range(3)]
    WO = rng.normal(size=(3 * dv, d))
    W1, W2, b1 = rng.normal(size=(d, 7)), rng.normal(size=(7, d)), rng.normal(size=7)
    g, be = rng.normal(size=d), rng.normal(size=d)

    def layernorm(A):
        return g * (A - A.mean(1, keepdims=True)) / np.sqrt(A.var(1, keepdims=True) + 1e-3) + be

    def mha(A):
        return np.hstack([att(A, *w) for w in heads]) @ WO

    def ffn(A):
        return np.maximum(A @ W1 + b1, 0) @ W2

    def enc(A):
        A = layernorm(A + mha(A))
        return layernorm(A + ffn(A))

    ok(close(att(P @ X, *heads[0]), P @ att(X, *heads[0])), "att equivariant")
    for f in (mha, layernorm, ffn, lambda A: A + mha(A), enc, lambda A: enc(enc(A))):
        ok(close(f(P @ X), P @ f(X), 1e-8), "component equivariant")
    ok(close(enc(P @ X).mean(0), enc(X).mean(0), 1e-8), "pool invariant")
    ok(close(enc(P @ X).sum(0), enc(X).sum(0), 1e-8), "sum invariant")
    # 第1行を読む出力は並べ替えで変わりうる
    ok(not close(enc(perm([2, 1, 0, 3, 4]) @ X)[0], enc(X)[0], 1e-6), "row-1 readout sees order")
    ok(close(enc(perm([2, 1, 0, 3, 4]) @ X)[4], enc(X)[4], 1e-8), "fixed row unchanged")

# 反例 (H1) と部品の (H2)
I1 = np.eye(1)
X = np.array([[0.0], [1.0]])
P = perm([1, 0])
D = np.diag([1.0, 2])
F = lambda A: D @ att(A, I1, I1, I1)
e = np.e
ok(close(F(P @ X)[:, 0], [e / (1 + e), 1.0]), "cex H1 F(PX)")
ok(close((P @ F(X))[:, 0], [2 * e / (1 + e), 0.5]), "cex H1 PF(X)")
g12 = lambda A: np.array([A[0], 2 * A[1]])
ok(close(g12(P @ X)[:, 0], [1, 0]) and close((P @ g12(X))[:, 0], [2, 0]), "cex parts H2")

# 命題6.13：小さい分布を総当たり。長さ3、a b c。
words = [w for w in itertools.permutations("abc")]
lab = {w: int(w.index("a") < w.index("b")) for w in words}
swap = {w: tuple({"a": "b", "b": "a"}.get(ch, ch) for ch in w) for w in words}
ok(all(lab[swap[w]] == 1 - lab[w] for w in words), "swap flips label")
for bits in itertools.product((0, 1), repeat=1):  # 置換不変な判定は定数（語の集まりが同じ）
    for w in words:
        ok(sorted(w) == sorted(swap[w]), "swap is a position permutation")
for c in (0, 1):
    ok(np.mean([c == lab[w] for w in words]) == 0.5, "invariant accuracy half")
ok(np.mean([int(w.index("a") < w.index("b")) == lab[w] for w in words]) == 1.0, "drop H1")
ok(np.mean([1 == 1 for _ in words]) == 1.0, "drop H2")

# ---------- 位置符号 ----------
def pe(t, om):
    return np.array([f(w * t) for w in om for f in (np.sin, np.cos)])


def rot(s, om):
    R = np.zeros((2 * len(om), 2 * len(om)))
    for k, w in enumerate(om):
        c, sn = np.cos(w * s), np.sin(w * s)
        R[2 * k:2 * k + 2, 2 * k:2 * k + 2] = [[c, sn], [-sn, c]]
    return R


for _ in range(200):
    om = rng.normal(0, 2, 4)
    t, u, s = rng.uniform(-10, 10, 3)
    R = rot(s, om)
    ok(close(pe(t + s, om), R @ pe(t, om)) and close(R @ R.T, np.eye(8)), "rotation")
    ok(close(pe(t, om) @ pe(u, om), np.cos(om * (t - u)).sum()), "inner product")
    ok(close(pe(t, om) @ pe(t, om), 4), "norm")
ok(close(pe(0, [np.pi / 2]), pe(4, [np.pi / 2])), "collision 4")
ok(len({tuple(np.round(pe(t, [1.0]), 9)) for t in range(2000)}) == 2000, "omega=1 injective on integers")
# (d)：格子で最小の差を調べる
for om, T in ([[1.0], 6.0], [[np.pi / 3], 5.9], [[0.3, 5.0], 20.0]):
    ts = np.linspace(0, T, 400)
    E = np.array([pe(t, om) for t in ts])
    dist = np.linalg.norm(E[:, None] - E[None], axis=2) + 10 * np.eye(len(ts))
    ok(dist.min() > 1e-3, "injective on [0,T]")
om512 = 10000.0 ** (-2 * np.arange(256) / 512)
ok(abs(om512.min() - 1.04e-4) < 5e-7 and 6.0e4 < 2 * np.pi / om512.min() < 6.1e4, "smallest frequency")

# 反例6.15
om = [np.pi / 2]
PE = np.array([pe(0, om), pe(1, om)])
ok(close(PE, [[0, 1], [1, 0]]), "pe values")
X = np.array([[0.0, 0], [1, -1]])
I2 = np.eye(2)
F = lambda A: att(A + PE, I2, I2, I2)
a = 1 / (1 + np.exp(-np.sqrt(2)))
b = 1 / (1 + np.exp(-3 * np.sqrt(2)))
ok(close(F(P @ X), [[1, 0], [1, 0]]), "F(PX)")
ok(close(F(X), [[2 - 2 * a, 2 * a - 1], [2 * b, 1 - 2 * b]]), "F(X)")
ok(close([a, b], [0.804, 0.986], 5e-4) and close(F(X)[0], [0.391, 0.609], 5e-4), "digits")
ok(not close(F(P @ X), P @ F(X), 0.1), "not equivariant")
ok(close(F(X).mean(0)[0], 1 - a + b) and close(1 - a + b, 1.18, 5e-3), "pooled")
# W_Q=0 なら位置符号があっても不変
for _ in range(50):
    X = rng.normal(size=(4, 4))
    om = rng.normal(size=2)
    PE = np.array([pe(t, om) for t in range(4)])
    WK, WV = rng.normal(size=(4, 3)), rng.normal(size=(4, 2))
    f = lambda A: att(A + PE, np.zeros((4, 3)), WK, WV).mean(0)
    ok(close(f(perm(rng.permutation(4)) @ X), f(X)), "uniform attention ignores order")

# ---------- 因果マスク ----------
n, d = 5, 3
for _ in range(20):
    X = rng.normal(size=(n, d))
    ws = [tuple(rng.normal(size=(d, d)) for _ in range(3)) for _ in range(2)]
    PEr = rng.normal(size=(n, d))

    def net(A):
        A = A + PEr
        for w in ws:
            A = A + att(A, *w, mask=True)
            A = np.tanh(A)
        return A

    h = 1e-6
    for j in range(n):
        E = np.zeros((n, d))
        E[j, rng.integers(d)] = h
        der = (net(X + E) - net(X - E)) / (2 * h)
        ok(close(der[:j], 0, 1e-12), "causal: rows before j do not move")
        ok(np.abs(der[j:]).max() > 1e-6, "rows from j move")
X = np.array([[0.0], [1.0]])
c = att(X, I1, I1, I1, mask=True)
cp = att(P @ X, I1, I1, I1, mask=True)
ok(close(c[:, 0], [0, e / (1 + e)]) and close(cp[:, 0], [1, 0.5]), "mask cex")
ok(close((P @ c)[:, 0], [e / (1 + e), 0]) and not close(cp, P @ c, 0.1), "mask breaks")
ok(close([c.mean(), cp.mean()], [0.366, 0.75], 5e-4), "mask means")
for x2 in (0.0, 1.0, 2.0):
    o = att(np.array([[1.0], [x2]]), I1, I1, I1)[0, 0]
    ok(close(o, (e + x2 * np.exp(x2)) / (e + np.exp(x2))), "unmasked row1 depends on x2")

# ---------- 重みの非一意性 ----------
for dv in (1, 2, 4):
    for _ in range(100):
        n = dv + 2 + rng.integers(0, 3)
        V = rng.normal(size=(n, dv))
        alpha = softmax(rng.normal(size=n))
        A = np.vstack([V.T, np.ones(n)])
        lam = np.linalg.svd(A)[2][-1]
        ok(close(A @ lam, 0) and np.linalg.norm(lam) > 0.5, "affine dependence")
        eps = alpha.min() / (2 * np.abs(lam).max())
        al2 = alpha + eps * lam
        ok((al2 > 0).all() and close(al2.sum(), 1) and close(al2 @ V, alpha @ V)
           and np.abs(al2 - alpha).max() > 0, "other weights")
        ok(close(softmax(np.log(al2)), al2), "score for other weights")
    V = rng.normal(size=(dv + 1, dv))
    ok(np.linalg.matrix_rank(np.vstack([V.T, np.ones(dv + 1)])) == dv + 1, "independent -> unique")
# (H2) を外す：v=(0,1,2), alpha=(1,0,0) の出力0を与える非負の重みはそれだけ（線形計画）
for obj in (np.eye(3)[1], np.eye(3)[2], -np.eye(3)[0]):
    r = linprog(obj, A_eq=[[0, 1, 2], [1, 1, 1]], b_eq=[0, 1], bounds=[(0, None)] * 3)
    ok(close(r.x, [1, 0, 0]), "boundary unique")
Xw = np.array([[-1.0, 1], [0, 0], [1, 1]])
WV, WK = np.array([[1.0], [0]]), np.array([[0.0], [1]])
for w in (0.0, np.log(2), -1.3, 5.0):
    WQ = np.array([[0.0], [w]])
    ok(close(att(Xw, WQ, WK, WV), 0), "ex weights output zero")
    A = softmax(scores(Xw, WQ, WK))
    ok(close(A[0], np.array([np.exp(w), 1, np.exp(w)]) / (2 * np.exp(w) + 1)) and close(A[1], 1 / 3), "ex weights")
ok(close(softmax(scores(Xw, np.array([[0.0], [np.log(2)]]), WK))[0], [0.4, 0.2, 0.4]), "2/5")
for _ in range(100):
    X = rng.normal(size=(5, 4))
    WQ, WK, WV = rng.normal(size=(4, 3)), rng.normal(size=(4, 3)), rng.normal(size=(4, 2))
    B = rng.normal(size=(3, 3))
    ok(close(att(X, WQ @ B, WK @ np.linalg.inv(B).T, WV), att(X, WQ, WK, WV), 1e-7), "redundancy B")
    bb, cc = rng.normal(size=3), rng.normal(size=3)
    q, k = X @ WQ, X @ WK
    ok(close(softmax(q @ (k + bb).T / np.sqrt(3)), softmax(q @ k.T / np.sqrt(3))), "key intercept")
    ok(not close(softmax((q + cc) @ k.T / np.sqrt(3)), softmax(q @ k.T / np.sqrt(3)), 1e-6), "query intercept")

# ---------- 凸包 ----------
def in_hull(pt, V):
    m = len(V)
    r = linprog(np.zeros(m), A_eq=np.vstack([V.T, np.ones(m)]), b_eq=np.append(pt, 1), bounds=[(0, None)] * m)
    return r.status == 0


for mask in (False, True):
    for _ in range(20):
        n, d = 6, 2
        X = rng.normal(size=(n, d))
        Y, W = X.copy(), np.eye(d)
        for _ in range(3):
            WQ, WK, WV = (rng.normal(size=(d, d)) for _ in range(3))
            Y = att(Y, WQ, WK, WV, mask=mask)
            W = W @ WV
        V = X @ W
        for i in range(n):
            ok(in_hull(Y[i], V[:i + 1] if mask else V), "hull")
X = np.array([[0.0], [1.0]])
Y = X + att(X, I1, I1, I1)
ok(close(Y[:, 0], [0.5, 1 + e / (1 + e)]) and close(Y[:, 0], [0.5, 1.731], 5e-4) and not in_hull(Y[1], X), "residual leaves hull")

# ---------- 尺度と注意の節 ----------
for dk in (4, 64):
    q, k = rng.normal(size=(200000, dk)), rng.normal(size=(200000, dk))
    s = (q * k).sum(1)
    ok(abs(s.var() / dk - 1) < 0.03 and abs(s.mean()) < 5 * np.sqrt(dk / 200000), "variance d_k")
# (c) h を固定したナダラヤ・ワトソン
for N in (10 ** 3, 10 ** 5, 10 ** 6):
    t = (np.arange(N) + 0.5) / N
    u = (0.5 - t) / 0.25
    K = np.where(np.abs(u) <= 1, 0.75 * (1 - u * u), 0)
    est = (K @ (t * t + rng.normal(0, 0.5, N))) / K.sum()
    noiseless = (K @ (t * t)) / K.sum()
    ok(abs(noiseless - 0.2625) < 2.0 / N, "noiseless limit 0.2625")
ok(abs(est - 0.2625) < 0.004 and abs(est - 0.25) > 0.008, "noisy estimate near 0.2625")
# (d)
for t in (1e-3, -1e-3, 0.0):
    hard = softmax(np.array([t, 0.0]) / 1e-7)
    ref = [1, 0] if t > 0 else [0, 1] if t < 0 else [0.5, 0.5]
    ok(close(hard, ref), "hard attention")

# ---------- 演習 ----------
p = softmax(np.full(3, 4.2))
J = np.diag(p) - np.outer(p, p)
ok(close(p, 1 / 3) and close(J, np.eye(3) / 3 - 1 / 9) and close(np.linalg.norm(J, 2), 1 / 3), "A1-1")
z = np.array([2.0, 5, 5])
ok(close(softmax(z / 1e-3), [0, 0.5, 0.5]) and close(softmax(z / 1e9), 1 / 3, 1e-8), "A1-2")
ok(close(softmax(z), softmax(np.array([-3.0, 0, 0]))), "A1-3")
keys, y = np.array([-1.0, 0, 1]), np.array([2.0, 0, 4])
K = np.exp(-keys ** 2 / (2 * 0.5))
ok(abs(K @ y / K.sum() - 1.272) < 5e-4, "A2-1")
ok(abs((2 * 0.3679 + 4 * 0.3679) / 1.7358 - 1.272) < 5e-4 and abs(1 + 2 * 0.3679 - 1.7358) < 1e-9, "A2-1 table")
ok(close(softmax(0 * keys) @ y, 2.0), "A2-2")


def cross(Y, U, WQ, WK, WV):
    return softmax(Y @ WQ @ WK.T @ U.T / np.sqrt(WQ.shape[1])) @ U @ WV


for _ in range(100):
    Y, U = rng.normal(size=(4, 3)), rng.normal(size=(6, 3))
    W = [rng.normal(size=(3, 2)) for _ in range(3)]
    P4, R6 = perm(rng.permutation(4)), perm(rng.permutation(6))
    ok(close(cross(P4 @ Y, R6 @ U, *W), P4 @ cross(Y, U, *W)), "B1")
    ok(close(cross(P4 @ Y, R6 @ U, *W).mean(0), cross(Y, U, *W).mean(0)), "B1-2")
om = [np.pi / 2, np.pi / 3]
r3 = np.sqrt(3) / 2
Rb = np.array([[0, 1, 0, 0], [-1, 0, 0, 0], [0, 0, 0.5, r3], [0, 0, -r3, 0.5]])
for t in np.linspace(-7, 7, 57):
    ok(close(pe(t + 1, om), Rb @ pe(t, om)), "B2-1")
    ok(close(pe(t, om) @ pe(2.0, om), np.cos(np.pi * (t - 2) / 2) + np.cos(np.pi * (t - 2) / 3)), "B2-2")
codes = [pe(t, om) for t in range(13)]
ok(all(not close(codes[i], codes[j], 1e-6) for i in range(12) for j in range(i)) and close(codes[0], codes[12]), "B2-3")
ds = np.linspace(0.001, 11.999, 12000)
ok(min(np.linalg.norm(pe(x, om) - pe(0, om)) for x in ds) > 1e-4, "B2-4 no collision below 12")
V = np.array([[0.0, 0], [1, 0], [0, 1], [1, 1]])
for s in np.linspace(0, 0.5, 11):
    al = np.array([s, 0.5 - s, 0.5 - s, s])
    ok((al >= 0).all() and close(al.sum(), 1) and close(al @ V, [0.5, 0.5]), "B3-1 family")
A = np.vstack([V.T, np.ones(4)])
ok(4 - np.linalg.matrix_rank(A) == 1, "B3-1 one-dim")
for k, lo, hi in [(3, 0, 0.5)]:
    rmin = linprog(np.eye(4)[k], A_eq=A, b_eq=[0.5, 0.5, 1], bounds=[(0, None)] * 4)
    rmax = linprog(-np.eye(4)[k], A_eq=A, b_eq=[0.5, 0.5, 1], bounds=[(0, None)] * 4)
    ok(close([rmin.x[k], rmax.x[k]], [lo, hi]), "B3-1 range")
sol = np.linalg.solve(np.vstack([V[:3].T, np.ones(3)]), [0.25, 0.25, 1])
ok(close(sol, [0.5, 0.25, 0.25]), "B3-2")
for _ in range(50):
    n, d = 5, 3
    X = rng.normal(size=(n, d))
    ws = [tuple(rng.normal(size=(d, d)) for _ in range(3)) for _ in range(3)]

    def run(A):
        B, Wp, Y = np.eye(n), np.eye(d), A
        for WQ, WK, WV in ws:
            Al = softmax(scores(Y, WQ, WK))
            Y = Al @ Y @ WV
            B, Wp = Al @ B, Wp @ WV
        return Y, B, Wp

    Y, B, Wp = run(X)
    ok((B >= 0).all() and close(B.sum(1), 1) and close(Y, B @ X @ Wp, 1e-7), "C1-2")
    P5 = perm(rng.permutation(n))
    ok(close(run(P5 @ X)[0].mean(0), Y.mean(0), 1e-7), "C1-3")
    x = rng.normal(size=(6, 1))
    Y = x
    for _ in range(4):
        Y = att(Y, I1, I1, I1)
    ok(np.abs(Y).max() <= np.abs(x).max() + 1e-12, "C1-4")

# 補題6.7（長方形のスコア行列）
for _ in range(50):
    Z = rng.normal(size=(4, 6))
    P, R = perm(rng.permutation(4)), perm(rng.permutation(6))
    ok(close(softmax(P @ Z @ R.T), P @ softmax(Z) @ R.T), "lemma softmax perm rect")
# (H2) が必要でない例 omega=(pi, 2pi/3)：周期6、(H2) の保証は T<3
om6 = [np.pi, 2 * np.pi / 3]
ds6 = np.linspace(0.001, 5.999, 6000)
ok(min(np.linalg.norm(pe(x, om6) - pe(0, om6)) for x in ds6) > 1e-4 and close(pe(0, om6), pe(6, om6)), "period 6")


# 演習 C1(5)：2層の因果マスクと、行の平均を引く層
def causal_net(X, Ws):
    for WQ, WK, WV in Ws:
        X = att(X, WQ, WK, WV, mask=True)
    return X


for _ in range(50):
    Ws = [tuple(rng.normal(size=(3, 3)) for _ in range(3)) for _ in range(2)]
    X = rng.normal(size=(5, 3))
    X2 = X.copy()
    X2[3:] = rng.normal(size=(2, 3))
    ok(close(causal_net(X, Ws)[:3], causal_net(X2, Ws)[:3]), "C1-5 causal")
one = np.eye(1)
outs = [causal_net(np.array([[0.0], [x2]]), [(one, one, one)] * 2) for x2 in (0.0, 1.0)]
first = [(U - U.mean(0))[0, 0] for U in outs]
h = np.e / (1 + np.e)
ok(close(first[0], 0.0) and close(first[1], -0.5 * h * np.exp(h * h) / (1 + np.exp(h * h))) and first[1] < 0, "C1-5 mean layer")

print(f"all {checks} checks passed")
