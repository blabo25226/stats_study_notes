"""第7章の本文と解答の数値・恒等式・反例を確かめる。不一致なら assert で非0終了。"""
import numpy as np
from math import exp, sin, cos, sqrt, pi, log, atan
from numpy import array, eye, allclose, trace
from numpy.linalg import inv, eigvals, det

G = array([[0.0, -1], [1, 0]])
rng = np.random.default_rng(1)


def lyap(A, a):
    d = len(A)
    K = np.kron(A, eye(d)) + np.kron(eye(d), A)
    return np.linalg.solve(K, -a.reshape(-1)).reshape(d, d)


def stable(A):
    return max(eigvals(A).real) < 0


def ep(A, a):
    S = lyap(A, a)
    Q = A @ S + a / 2
    assert allclose(Q, -Q.T)
    return 2 * trace(Q.T @ inv(a) @ Q @ inv(S)), S, Q


def expm(M, terms=60):
    R = eye(len(M))
    T = eye(len(M))
    k = int(np.ceil(np.abs(M).sum())) + 1
    N = M / 2 ** k
    for i in range(1, terms):
        T = T @ N / i
        R = R + T
    for _ in range(k):
        R = R @ R
    return R


# 可逆条件の例題
a = array([[2.0, 1], [1, 1]])
A = array([[-1.0, 1], [2, -4]])
assert stable(A) and allclose(A @ a, np.diag([-1, -2]))
S = lyap(A, a)
assert allclose(S, array([[9, 5], [5, 3]]) / 4) and allclose(A @ S, -a / 2)
A2, a2 = array([[-2.0, 1], [1, -2]]), np.diag([1.0, 4])
assert allclose(A2 @ a2, [[-2, 4], [1, -8]]) and sorted(eigvals(A2).real.round(8)) == [-3, -1]
assert not allclose(lyap(A2, a2) @ A2.T, A2 @ lyap(A2, a2))

# ランダムな行列で可逆条件の同値と恒等式
for _ in range(200):
    B = rng.standard_normal((3, 3))
    a3 = B @ B.T + 0.2 * eye(3)
    A3 = rng.standard_normal((3, 3))
    A3 -= (max(eigvals(A3).real) + 0.5) * eye(3)
    e, S3, Q = ep(A3, a3)
    Si = inv(S3)
    assert abs(trace(Q @ Si)) < 1e-6
    assert abs(trace(a3 @ Si) + 2 * trace(A3)) < 1e-6 * (1 + abs(trace(A3)))
    lhs = trace(A3.T @ inv(a3) @ A3 @ S3)
    assert abs(lhs - (-trace(A3) / 2 + e / 2)) < 1e-6 * (1 + abs(lhs))
    # 準ポテンシャルの M
    M = A3 + a3 @ Si
    assert allclose(M, -S3 @ A3.T @ Si, atol=1e-6) and min(eigvals(M).real) > 0
    # 両側の増分の行列の極限
    h = 1e-6
    Mh = (expm(A3 * h) - S3 @ expm(A3.T * h) @ Si) / (2 * h)
    assert allclose(Mh, Q @ Si, atol=1e-3)

# 退化した a でも Aa=aA^T と AΣ の対称性が同じ
A4, a4 = array([[0.0, 1], [-1, -1]]), np.diag([0.0, 2])
assert stable(A4) and not allclose(A4 @ a4, a4 @ A4.T) and not allclose(A4 @ lyap(A4, a4), lyap(A4, a4) @ A4.T)
# (H1) を外す反例
assert allclose(G @ np.zeros((2, 2)), 0) and not allclose(expm(G), expm(G).T)

# 回転するOU過程
for w in [0.0, 0.7, -2.0]:
    A = -eye(2) + w * G
    e, S, Q = ep(A, 2 * eye(2))
    assert allclose(S, eye(2)) and allclose(Q, w * G) and abs(e - 2 * w * w) < 1e-9
    t = 0.8
    assert allclose(expm(A * t), exp(-t) * expm(G * w * t))
    for h in [0.02, 0.1, 0.5]:
        Mh = (expm(A * h) - expm(A.T * h)) / (2 * h)
        kap = exp(-h) * (sin(w * h) / (w * h) if w else 1)
        assert allclose(Mh, kap * w * G)
    f = array([1, 1j])
    x = rng.standard_normal(2)
    assert abs((A @ x) @ f - (-1 + 1j * w) * (x @ f)) < 1e-12

# Qhat の対角成分（h の偏りだけ）
val = 1 + (exp(-0.1) * cos(0.2) - 1) / 0.1
assert abs(val + 0.132) < 1e-3
Ah = (expm((-eye(2) + 2 * G) * 0.1) - eye(2)) / 0.1
assert allclose(np.diag(Ah + eye(2)), [val, val])

# U と V の違う例
A = array([[-1.0, -1], [1, -3]])
S = lyap(A, eye(2))
assert allclose(S, array([[7, 1], [1, 3]]) / 16) and abs(det(S) - 5 / 64) < 1e-12
Si = inv(S)
assert allclose(Si, 0.8 * array([[3, -1], [-1, 7]]))
assert allclose(Si / 4, [[0.6, -0.2], [-0.2, 1.4]])
x = array([0.3, -1.1])
assert abs(x @ array([x[0], 3 * x[1]]) * 0 + (array([-x[1], x[0]]) @ array([x[0], 3 * x[1]])) - 2 * x[0] * x[1]) < 1e-12
l = A + Si / 2
assert allclose(l.T @ Si + Si @ l, 0, atol=1e-10)
# 図の道と楕円
ev, evec = np.linalg.eigh(Si / 4)
assert allclose(ev, [0.5528, 1.4472], atol=1e-4)
assert abs(np.degrees(np.arctan(evec[1, 0] / evec[0, 0])) - 13.28) < 0.01
xs = array([0.5, 1.0])
M = A + Si
for t in [0.3, 1.0]:
    assert allclose(expm(A * t) @ xs, exp(-2 * t) * array([0.5 - 0.5 * t, 1 - 0.5 * t]))
    assert allclose(expm(-M * t) @ xs, exp(-2 * t) * array([0.5 + 2.1 * t, 1 - 0.7 * t]))

# 3つがすべて違う例（定常方程式の流れ0と、下界の恒等式）
for eps in [0.3, 1.0]:
    p = lambda z: (1 + z * z) ** (-1 - 1 / eps)
    for z in [0.4, 1.7]:
        d = 1e-5
        J = -z * p(z) - 0.5 * eps * ((1 + (z + d) ** 2) * p(z + d) - (1 + (z - d) ** 2) * p(z - d)) / (2 * d)
        assert abs(J) < 1e-6
for f_, fd in [(0.7, -0.3), (-1.2, 2.0)]:
    assert abs((fd + f_) ** 2 / (2 * (1 + f_ ** 2)) - (fd - f_) ** 2 / (2 * (1 + f_ ** 2)) - 2 * f_ * fd / (1 + f_ ** 2)) < 1e-12

# (H3) を外す反例（b=1, a=1, 標準正規）：J'(0)=p(0)/2>0
phi = lambda z: exp(-z * z / 2) / sqrt(2 * pi)
J = lambda z: (1 + z / 2) * phi(z)
assert abs((J(1e-5) - J(-1e-5)) / 2e-5 - phi(0) / 2) < 1e-8
# 定理の (H2) を外す例（b=1, a=1, p 標準正規）
# J = b p - (a p)'/2 を数値微分で作り、u = J/p と J' を確かめる
Jn = lambda z: 1.0 * phi(z) - 0.5 * (phi(z + 1e-5) - phi(z - 1e-5)) / 2e-5
for z in [0.0, 0.5, 2.0]:
    assert abs(Jn(z) / phi(z) - (1 + z / 2)) < 1e-8
    dJ = (Jn(z + 1e-4) - Jn(z - 1e-4)) / 2e-4
    assert abs(dJ - (phi(z) / 2 - z * (1 + z / 2) * phi(z))) < 1e-6
assert abs((Jn(1e-4) - Jn(-1e-4)) / 2e-4) > 0.1

# 退化した a では、可逆でも A の固有値が実数とは限らない
A6 = array([[-1.0, 0, 0], [0, -1, -1], [0, 1, -1]])
a6 = np.diag([1.0, 0, 0])
S6 = lyap(A6, a6)
assert allclose(S6, np.diag([0.5, 0, 0])) and allclose(A6 @ S6, (A6 @ S6).T)
assert allclose(A6 @ a6, a6 @ A6.T) and max(abs(eigvals(A6).imag)) > 0.9

# 遠方の条件の反例
kap = 0.7
R = 1e6
z = np.linspace(R, 2 * R, 100001)
q = 2 * np.trapz(np.abs(np.arctan(z)) * kap, z) / R
assert abs(q - pi * kap) < 1e-3
for z_ in [0.3, 2.0]:
    p = lambda y: 1 / (pi * (1 + y * y))
    b = kap * pi * (1 + z_ ** 2) - z_ / (1 + z_ ** 2)
    assert abs(b * p(z_) - 0.5 * (p(z_ + 1e-5) - p(z_ - 1e-5)) / 2e-5 - kap) < 1e-8

# 区画の幅の偏り（小さい幅）
Phi = lambda y: 0.5 * (1 + __import__("math").erf(y / sqrt(2)))
c, w = 1.0, 0.1
m = (phi(c - w / 2) - phi(c + w / 2)) / (Phi(c + w / 2) - Phi(c - w / 2))
assert abs((m - c) + c * w * w / 12) < 1e-5

# 演習 A2, A3, B2, B3
A = array([[-1.0, 0.25], [1, -2]])
a = np.diag([1.0, 4])
assert allclose(lyap(A, a), 2 / 7 * array([[2, 1], [1, 4]])) and allclose(A @ lyap(A, a), -a / 2)
e, S, Q = ep(array([[-2.0, 1], [0, -1]]), eye(2))
assert allclose(S, [[1 / 3, 1 / 6], [1 / 6, 1 / 2]]) and abs(e - 1 / 3) < 1e-12
assert allclose(Q @ inv(S), array([[-1, 2], [-3, 1]]) / 5) and allclose(inv(S), 6 / 5 * array([[3, -1], [-1, 2]]))
A = array([[-1.0, 2], [0, -1]])
S = lyap(A, eye(2))
assert allclose(S, [[1.5, 0.5], [0.5, 0.5]]) and allclose(inv(S), [[1, -1], [-1, 3]])
assert allclose(A.T @ inv(S) + inv(S) @ A + inv(S) @ inv(S), 0)
for T1, T2 in [(1.0, 1.0), (1.0, 3.0), (0.5, 7.0)]:
    A = array([[-2.0, 1], [1, -2]])
    e, S, Q = ep(A, np.diag([2 * T1, 2 * T2]))
    assert allclose(S, array([[7 * T1 + T2, 2 * (T1 + T2)], [2 * (T1 + T2), T1 + 7 * T2]]) / 12)
    assert abs(Q[0, 1] - (T2 - T1) / 4) < 1e-12
    assert abs(det(S) - (T1 * T1 + 14 * T1 * T2 + T2 * T2) / 48) < 1e-10
    assert abs(e - (T1 - T2) ** 2 / (4 * T1 * T2)) < 1e-10

# 演習 B1：求積で確認（Gauss-Hermite）
nodes, wts = np.polynomial.hermite_e.hermegauss(20)
wts = wts / wts.sum()
X, Y = np.meshgrid(nodes, nodes, indexing="ij")
W = np.outer(wts, wts)
g = (X ** 2 + Y ** 2) / 2
c1, c2 = (g - 1) * Y, -(g - 1) * X
assert abs((W * (c1 ** 2 + c2 ** 2)).sum() - 6) < 1e-10
assert abs((W * (X * c2 - Y * c1)).sum() + 2) < 1e-10
for x in rng.standard_normal((5, 2)):
    p = lambda v: exp(-v @ v / 2)
    R12 = lambda v: -(v @ v) / 2
    h = 1e-5
    e1, e2 = array([h, 0]), array([0, h])
    d1 = (R12(x + e2) * p(x + e2) - R12(x - e2) * p(x - e2)) / (2 * h) / p(x)
    d2 = -(R12(x + e1) * p(x + e1) - R12(x - e1) * p(x - e1)) / (2 * h) / p(x)
    gg = x @ x / 2
    assert abs(d1 - (gg - 1) * x[1]) < 1e-6 and abs(d2 + (gg - 1) * x[0]) < 1e-6

# 演習 C2 の平方完成（U=(|x|^2-1)^2/4, c=wGx）
for _ in range(20):
    x, v = rng.standard_normal(2), rng.standard_normal(2)
    gU = (x @ x - 1) * x
    c = 1.3 * G @ x
    assert abs(c @ gU) < 1e-10
    lhs = 0.5 * np.sum((v + gU - c) ** 2)
    rhs = 0.5 * np.sum((v - gU - c) ** 2) + 2 * gU @ v
    assert abs(lhs - rhs) < 1e-9
print("check_ch07: PASS")

# 例題「3通りに分けて見る」
A = array([[-1.0, -1], [1, -3]])
e, S, Q = ep(A, eye(2))
assert allclose(Q, array([[0, -1], [1, 0]]) / 4) and abs(e - 1) < 1e-12
assert allclose(Q @ inv(S), array([[1, -7], [3, -1]]) / 5)
assert allclose(Q @ inv(S) - inv(S) / 2, A)
print("check_ch07 (splits): PASS")

# Q の方程式と2次元の公式
for d in [2, 3]:
    for _ in range(50):
        B = rng.standard_normal((d, d))
        a5 = B @ B.T + 0.2 * eye(d)
        A5 = rng.standard_normal((d, d))
        A5 -= (max(eigvals(A5).real) + 0.5) * eye(d)
        Q = A5 @ lyap(A5, a5) + a5 / 2
        assert allclose(A5 @ Q + Q @ A5.T, (a5 @ A5.T - A5 @ a5) / 2, atol=1e-6)
        if d == 2:
            assert allclose(Q, (a5 @ A5.T - A5 @ a5) / (2 * trace(A5)), atol=1e-6)
# 回転OUでの直交分解
for w in [0.5, 3.0]:
    c_b = -eye(2) + w * G
    assert abs(trace(c_b.T @ c_b) / 2 - (1 + w * w)) < 1e-12
print("check_ch07 (Q, orth): PASS")
