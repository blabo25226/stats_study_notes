"""M1 第9章の本文と解答の数値・反例・恒等式の確認。不一致なら非0で終了する。"""
import numpy as np
from numpy.linalg import norm, pinv, svd, matrix_rank

r2, r5 = np.sqrt(2), np.sqrt(5)


def close(a, b, tol=1e-9):
    assert np.allclose(a, b, rtol=tol, atol=tol), (a, b)


# 9.1 の例
A = np.array([[2, 2], [-1, 1.]])
close(A @ [1 / r2, 1 / r2], [2 * r2, 0]); close(A @ [1 / r2, -1 / r2], [0, -r2])
close(svd(A)[1], [2 * r2, r2])
# 例題9（階数落ち）と最小二乗
A = np.array([[1, 1], [1, 1], [0, 0.]])
u1 = np.array([1, 1, 0]) / r2; v1 = np.array([1, 1]) / r2
close(A, 2 * np.outer(u1, v1))
Ap = np.array([[1, 1, 0], [1, 1, 0]]) / 4
close(pinv(A), Ap)
b = np.array([1, 3, 2.])
close(Ap @ b, [1, 1]); close(b - A @ Ap @ b, [-1, 1, 2]); close(norm(b - A @ Ap @ b), np.sqrt(6))
# 反例：(AB)^+
A = np.array([[1, 0], [0, 0.]]); B = np.array([[1, 1], [0, 1.]])
close(pinv(A), A); close(pinv(B), [[1, -1], [0, 1]])
M = A @ B
close(pinv(M), [[.5, 0], [.5, 0]])
G = pinv(B) @ pinv(A)
close(G, [[1, 0], [0, 0]]); close(M @ G, np.diag([1, 0])); close(G @ M, [[1, 1], [0, 0]])
assert not np.allclose(G @ M, (G @ M).T)
# 4条件の (4) だけを外した例
A = np.array([[1, 0], [0, 0.]]); G = np.array([[1, 0], [1, 0.]])
close(A @ G @ A, A); close(G @ A @ G, G); close(A @ G, (A @ G).T)
assert not np.allclose(G @ A, (G @ A).T)
# ノルムの反例
D = np.diag([2, 1.]); A1 = np.diag([2, 0.]); B = np.array([[4, 2], [2, 1]]) / 3
close(svd(D)[1], [2, 1]); close(matrix_rank(B), 1)
close(np.abs(D - A1).max(), 1); close(np.abs(D - B).max(), 2 / 3)
for c in np.linspace(1, 3, 21):
    close(norm(np.diag([2, 1]) - np.diag([c, 0]), 2), 1)
# 条件数の例題
A = np.array([[1, 1], [1, 1.01]])
s = svd(A)[1]
close(s, [(2.01 + np.sqrt(4.0001)) / 2, (2.01 - np.sqrt(4.0001)) / 2])
close(s, [2.0050125, 0.0049875], 1e-6)
assert abs(s[0] / s[1] - 402.0) < 0.05
close(np.linalg.solve(A, [2, 2.01]), [1, 1]); close(np.linalg.solve(A, [2, 2.02]), [0, 2])
rel_b = 0.01 / np.sqrt(4 + 2.01**2)
assert abs(rel_b - 0.00353) < 5e-6 and abs(1 / rel_b - 283.6) < 0.05
# 長方形では b のままでは成り立たない
eps = 1e-3
A = np.array([[1.], [0]])
x = pinv(A) @ [eps, 1]; dx = pinv(A) @ [eps, 0]
close(dx[0] / x[0], 1); assert eps / norm([eps, 1]) < 1.01 * eps
# ロイヒリの行列
for e in [0.5, 0.01]:
    A = np.array([[1, 1], [e, 0], [0, e]])
    close(np.linalg.eigvalsh(A.T @ A), [e**2, 2 + e**2], 1e-8)
    close(np.divide(*svd(A)[1]), np.sqrt(2 + e**2) / e, 1e-8)
assert 1 + 1e-8**2 == 1.0 and abs(np.sqrt(2) / 1e-8 / 1.4e8 - 1) < 0.02

# 一般の恒等式（乱数の行列。シード固定）
rng = np.random.default_rng(9)


def rand(m, n, r):
    return rng.normal(size=(m, r)) @ rng.normal(size=(r, n))


def sv(X, i):  # 1始まり、超えたら 0
    s = svd(X, compute_uv=False)
    return s[i - 1] if i <= len(s) else 0.0


for _ in range(200):
    m, n = rng.integers(2, 7, size=2)
    ra, rb = rng.integers(1, min(m, n) + 1, size=2)
    A, B = rand(m, n, ra), rand(m, n, rb)
    Ap, Bp = pinv(A, rcond=1e-10), pinv(B, rcond=1e-10)
    I_m, I_n = np.eye(m), np.eye(n)
    D = B - A
    rhs = -Bp @ D @ Ap + Bp @ Bp.T @ D.T @ (I_m - A @ Ap) + (I_n - Bp @ B) @ D.T @ Ap.T @ Ap
    assert norm(rhs - (Bp - Ap)) <= 1e-7 * (1 + norm(Ap) ** 2 + norm(Bp) ** 2) * (1 + norm(D))
    i, j = rng.integers(1, 5, size=2)
    assert sv(A + B, i + j - 1) <= sv(A, i) + sv(B, j) + 1e-9
    # エッカート・ヤング（下界）
    k = int(rng.integers(0, min(m, n)))
    C = rand(m, n, k) if k else np.zeros((m, n))
    s = svd(A, compute_uv=False)
    assert norm(A - C, 2) >= sv(A, k + 1) - 1e-9
    assert norm(A - C) ** 2 >= np.sum(s[k:] ** 2) - 1e-9
    # チホノフ
    lam = 10 ** rng.uniform(-3, 1)
    U, s, Vt = svd(A, full_matrices=False)
    s, U, Vt = s[:ra], U[:, :ra], Vt[:ra]
    T = np.linalg.solve(A.T @ A + lam * I_n, A.T)
    close(T, (Vt.T * (s / (s**2 + lam))) @ U.T, 1e-6)
    close(norm(T - Ap, 2), lam / (s[-1] * (s[-1] ** 2 + lam)), 1e-5)
    At = np.vstack([A, np.sqrt(lam) * I_n])
    s_all = np.concatenate([s, np.zeros(n - ra)])
    close(np.sort(svd(At, compute_uv=False)), np.sort(np.sqrt(s_all**2 + lam)), 1e-7)
    # 偏り＋雑音の分解
    xs, e = rng.normal(size=n), rng.normal(size=m)
    V = svd(A)[2].T
    beta = -sum(lam / (s[i] ** 2 + lam) * (V[:, i] @ xs) * V[:, i] for i in range(ra))
    beta = beta - sum((V[:, i] @ xs) * V[:, i] for i in range(ra, n))
    eta = (Vt.T * (s / (s**2 + lam))) @ (U.T @ e)
    close(T @ (A @ xs + e) - xs, beta + eta, 1e-6)
    assert norm(eta) <= norm(e) / (2 * np.sqrt(lam)) + 1e-12

# (H3) つきの一意性：射影の第3対角成分 P33 が正（打ち切りと違う）なら、誤差の2乗は 1+3*P33 以上で 1 より大きい
A = np.diag([3, 2, 1.])
for _ in range(2000):
    q = rng.normal(size=(3, 2)); Q = np.linalg.qr(q)[0]
    assert norm(A - Q @ Q.T @ A) ** 2 >= 1 + 3 * (Q @ Q.T)[2, 2] - 1e-12

# 演習
A = np.array([[1, 2], [2, 4.]])
close(pinv(A), A / 25); close(pinv(A) @ [1, 1], [3 / 25, 6 / 25])
close(norm(A @ pinv(A) @ [1, 1] - 1), 1 / r5)
A = np.array([[3, 1], [1, 3.]])
close(svd(A)[1], [4, 2])
t = 0.1
x = np.linalg.solve(A, [1, 1]); dx = np.linalg.solve(A, [t, -t])
close(norm(dx) / norm(x), 2 * norm([t, -t]) / norm([1, 1]))
A = np.array([[2, 2], [-1, 1.]]); A1 = np.array([[2, 2], [0, 0.]])
close(norm(A - A1), r2); close(norm(A - A1, 2), r2)
for _ in range(100):
    P, Q = rand(5, 3, 3), rand(3, 4, 3)
    close(pinv(P @ Q), pinv(Q) @ pinv(P), 1e-6)
    A = rand(4, 4, int(rng.integers(1, 5)))
    U, s, Vt = svd(A)
    best = np.sum((s - 1) ** 2)
    close(norm(A - U @ Vt) ** 2, best, 1e-8)
    O = np.linalg.qr(rng.normal(size=(4, 4)))[0]
    assert norm(A - O) ** 2 >= best - 1e-9
    E = -s[-1] * np.outer(U[:, -1], Vt[-1])
    assert matrix_rank(A + E, tol=1e-9) <= 3
for Q in [np.eye(2), np.diag([1, -1.])]:
    close(norm(np.diag([1, 0]) - Q) ** 2, 1)
# C2
for n in [1, 2, 7, 30]:
    h = 1 / n
    A = h * np.tril(np.ones((n, n)))
    D = h * np.linalg.inv(A)
    close(D, np.eye(n) - np.eye(n, k=-1))
    j = np.arange(1, n + 1)
    th = (2 * j - 1) * np.pi / (2 * (2 * n + 1))
    for t in th:
        w = np.cos((2 * np.arange(1, n + 1) - 1) * t)
        close(D @ D.T @ w, 4 * np.sin(t) ** 2 * w)
    close(svd(A)[1], h / (2 * np.sin(th)))
print("ch09: all checks passed")
