"""第8章（内積空間・正規行列・二次形式）の反例・例・演習解答の検算。

使い方:  PYTHONIOENCODING=utf-8 python check_ch08.py
有限の例は sympy で厳密に確かめる。定理の乱数確認はシード 20261226、許容誤差 1e-8 を実行前に固定した。
不一致があれば assert で非0終了する。
"""
import sys

import numpy as np
import sympy as sp

sys.stdout.reconfigure(encoding="utf-8")
M = sp.Matrix
R = sp.Rational
count = 0


def check(name, cond):
    global count
    assert bool(cond), name
    count += 1


def zero(X):
    return all(sp.simplify(v) == 0 for v in X)


def psd(X):
    return X == X.H and all(sp.N(v) >= -1e-12 for v, k in X.eigenvals().items())


# --- 本文の反例と例 ---
B = lambda G, x, y: (x.T * G * y)[0]
G = sp.diag(1, 0); x, y = M([1, 0]), M([1, 1])
check("CS 半内積で等号かつ一次独立", B(G, x, y) ** 2 == B(G, x, x) * B(G, y, y) and M.hstack(x, y).det() != 0)
G = sp.diag(1, -1); x, y = M([1, 1]), M([1, 0])
check("CS 不定形式で破れる", B(G, x, y) ** 2 > B(G, x, x) * B(G, y, y))
P = M([[1, 1], [0, 0]]); x = M([0, 1])
check("斜交射影", P * P == P and P.T != P and (x - P * x).norm() == sp.sqrt(2) and x.norm() == 1)

E = M([[2, 1], [1, 2]])
check("楕円の固有値", E.eigenvals() == {3: 1, 1: 1})
for t in [0, 1]:
    v = [M([1, 1]) / sp.sqrt(6), M([1, -1]) / sp.sqrt(2)][t]
    check("楕円の半径", sp.simplify((v.T * E * v)[0]) == 1)
N = M([[0, 1], [0, 0]]); u = M([1, 1]) / sp.sqrt(2)
check("非対称の最大点は固有ベクトルでない", sp.simplify((u.T * N * u)[0]) == R(1, 2) and M.hstack(u, N * u).det() != 0)
C = M([[1, sp.I], [sp.I, -1]])
check("複素対称で非対角化", C.T == C and zero(C * C) and C != sp.zeros(2))
th = sp.symbols("theta", real=True)
Rm = M([[sp.cos(th), -sp.sin(th)], [sp.sin(th), sp.cos(th)]])
for s in [1, -1]:
    up = M([1, -s * sp.I]) / sp.sqrt(2)
    check("回転の固有ベクトル", zero((Rm * up - sp.exp(s * sp.I * th) * up).applyfunc(lambda e: e.rewrite(sp.cos))))
A = M([[1, 1], [0, 2]])
check("非正規", A.T * A != A * A.T and M([1, 0]).dot(M([1, 1])) != 0 and A * M([1, 1]) == 2 * M([1, 1]))
e = sp.symbols("e", positive=True)
S = M([[0, 1], [e, 0]])
check("ワイル非エルミート", set(S.eigenvals()) == {sp.sqrt(e), -sp.sqrt(e)})
A = M([[1, 1], [-1, -1]])
check("交錯の反例", A.eigenvals() == {0: 2} and A[0, 0] == 1)
check("慣性 S特異", (sp.diag(1, 0).T * sp.eye(2) * sp.diag(1, 0)) == sp.diag(1, 0))
A = M([[0, 0], [0, -1]])
check("首座小行列式", A[:1, :1].det() == 0 and A.det() == 0 and A[1, 1] < 0)
S = M([[sp.cos(th), sp.sin(th)], [sp.sin(th), -sp.cos(th)]])
check("Iの平方根は無数", zero(sp.simplify(S * S - sp.eye(2))))
A = M([[2, 1], [1, 1]]); Bm = sp.diag(1, 2)
check("積の固有値", A * Bm == M([[2, 2], [1, 2]]) and set((A * Bm).eigenvals()) == {2 - sp.sqrt(2), 2 + sp.sqrt(2)})

# シューア補行列・逆行列（記号、ブロックは1x1と非可換の確認に 2+1 次）
a, b, c, d, f, g, h, i, j = sp.symbols("a b c d f g h i j")
Mm = M([[a, b, c], [d, f, g], [h, i, j]])
Ab, Bb, Cb, Db = Mm[:2, :2], Mm[:2, 2:], Mm[2:, :2], Mm[2:, 2:]
H = Db - Cb * Ab.inv() * Bb
inv = M.vstack(M.hstack(Ab.inv() + Ab.inv() * Bb * H.inv() * Cb * Ab.inv(), -Ab.inv() * Bb * H.inv()),
               M.hstack(-H.inv() * Cb * Ab.inv(), H.inv()))
check("ブロック逆行列", (Mm * inv - sp.eye(3)).applyfunc(sp.cancel) == sp.zeros(3))
check("det M = det A det H", sp.cancel(Mm.det() - Ab.det() * H.det()) == 0)
s = sp.symbols("s", nonnegative=True)
G = M([[0, 0], [sp.sqrt(1 - s**2), s]])
check("半正定値のコレスキーは非一意", zero(sp.simplify(G * G.T - sp.diag(0, 1))))
L = M([[0, 1], [1, 0]])
check("LU反例", L.det() != 0 and L[0, 0] == 0)

# --- 演習 ---
v1, v2, bb = M([1, 1, 0]), M([1, 0, 1]), M([1, 2, 3])
W = M.hstack(v1, v2); PW = W * (W.T * W).inv() * W.T
check("A1 射影", PW * bb == M([R(7, 3), R(2, 3), R(5, 3)]))
check("A1 距離", sp.simplify((bb - PW * bb).norm() - 4 / sp.sqrt(3)) == 0)
e2 = M([1, -1, 2]) / sp.sqrt(6); e1 = v1 / sp.sqrt(2)
check("A1 基底", zero(PW - (e1 * e1.T + e2 * e2.T)))
J = sp.ones(3); A = sp.eye(3) + J; Rt = sp.eye(3) + J / 3
V = M.hstack(M([1, 1, 1]) / sp.sqrt(3), M([1, -1, 0]) / sp.sqrt(2), M([1, 1, -2]) / sp.sqrt(6))
check("A2 対角化", zero(sp.simplify(V.T * A * V - sp.diag(4, 1, 1))) and zero(V.T * V - sp.eye(3)))
check("A2 平方根", Rt * Rt == A and psd(Rt))
G = M([[2, 0], [1, sp.sqrt(2)]])
check("A3", G * G.T == M([[4, 2], [2, 3]]) and 3 - R(2 * 2, 4) == 2)
A = M([[0, -1], [1, -1]])
check("B2", A * A + A + sp.eye(2) == sp.zeros(2))
A = M([[2, 1], [1, 1]]); Bm = sp.diag(1, 0)
check("C3 例", psd(A) and psd(Bm) and psd(A - Bm) and (A * A - Bm * Bm) == M([[4, 3], [3, 2]]) and (A * A - Bm * Bm).det() == -1)
for n in range(1, 6):
    ws = [sp.eye(n + 1)[:, k] - sp.ones(n + 1, 1) / (n + 1) for k in range(n + 1)]
    check("C1 構成", all(ws[p].dot(ws[q]) == R(-1, n + 1) for p in range(n + 1) for q in range(p)) and M.hstack(*ws).rank() == n)

# --- 乱数による定理の確認 ---
rng = np.random.default_rng(20261226)
TOL = 1e-8
ev = lambda X: np.linalg.eigvalsh(X)[::-1]


def herm(n):
    X = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    return (X + X.conj().T) / 2


def pd(n):
    X = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    return X @ X.conj().T + 0.1 * np.eye(n)


for trial in range(300):
    n = int(rng.integers(2, 7))
    A, Bm = herm(n), herm(n)
    la, lb, ls = ev(A), ev(Bm), ev(A + Bm)
    for p in range(n):
        for q in range(n - p):
            check("ワイル", ls[p + q] <= la[p] + lb[q] + TOL)
    check("ワイル下側", np.all(la + lb[-1] <= ls + TOL))
    Q = np.linalg.qr(rng.normal(size=(n, n - 1)))[0]
    mu = ev(Q.conj().T @ A @ Q)
    check("交錯", np.all(la[:-1] >= mu - TOL) and np.all(mu >= la[1:] - TOL))
    S = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    check("慣性", np.sum(ev(S.conj().T @ A @ S) > 0) == np.sum(la > 0))
    P1, P2 = pd(n), pd(n)
    G = np.linalg.cholesky(P1)
    check("コレスキー", np.allclose(G @ G.conj().T, P1) and np.all(np.diag(G).real > 0))
    check("アダマール", np.linalg.det(P1).real <= np.prod(np.diag(P1).real) * (1 + TOL))
    w, Vv = np.linalg.eigh(P1)
    h = Vv @ np.diag(np.sqrt(w)) @ Vv.conj().T
    hi = np.linalg.inv(h)
    w2, V2 = np.linalg.eigh(h @ P2 @ h)
    X = hi @ V2 @ np.diag(np.sqrt(w2)) @ V2.conj().T @ hi
    check("B4", np.allclose(X @ P1 @ X, P2, rtol=1e-6))
    k = int(rng.integers(1, n + 1))
    Qk = np.linalg.qr(rng.normal(size=(n, k)) + 1j * rng.normal(size=(n, k)))[0]
    check("C2", np.trace(Qk.conj().T @ A @ Qk).real <= la[:k].sum() + TOL)
    # 条件付き分布の平方完成（実の場合）
    X0 = rng.normal(size=(n, n)); Sg = X0 @ X0.T + 0.1 * np.eye(n)
    p = int(rng.integers(1, n))
    Sxx, Sxy, Syy = Sg[:p, :p], Sg[:p, p:], Sg[p:, p:]
    Hh = Syy - Sxy.T @ np.linalg.solve(Sxx, Sxy)
    z = rng.normal(size=n); za, zb = z[:p], z[p:]
    r = zb - Sxy.T @ np.linalg.solve(Sxx, za)
    lhs = z @ np.linalg.solve(Sg, z)
    check("平方完成", np.isclose(lhs, za @ np.linalg.solve(Sxx, za) + r @ np.linalg.solve(Hh, r), rtol=1e-6))

print(f"check_ch08: {count} 項目すべて合格")
