"""第9章の本文と解答の数値・恒等式の検査。不一致があれば非0で終了する。

本文の式を写すだけにならないように、別の方法（直交多項式による積分、数値積分、
流れの数値解、離散の道の直接の摂動）で同じ値が出ることを確かめる。乱数は固定した
シードの1本の道だけに使う（確率的な実験は sim_ch09.py）。
"""
import math

import numpy as np
import sympy as sp
from scipy import integrate, linalg
from scipy.integrate import quad, solve_ivp
from scipy.stats import norm

z, w = np.polynomial.hermite_e.hermegauss(60)
w = w / math.sqrt(2 * math.pi)          # E f(Z) = sum w f(z)
Z1, Z2 = np.meshgrid(z, z, indexing="ij")
W2 = np.outer(w, w)


def E(f):
    return float(np.sum(w * f(z)))


def E2(v):
    return float(np.sum(W2 * v))


def close(a, b, tol=1e-8, name=""):
    assert abs(a - b) <= tol * max(1.0, abs(b)), (name, a, b)


# 1. ガウス測度の部分積分（2次元）
phi = Z1 ** 3 * Z2 + np.sin(Z2)
d1phi = 3 * Z1 ** 2 * Z2
psi = np.cos(Z1) + Z1 * Z2 ** 2
d1psi = -np.sin(Z1) + Z2 ** 2
close(E2(psi * d1phi), E2(phi * (Z1 * psi - d1psi)), name="ibp")

# 2. delta の2乗の期待値（命題の式を別の例で）
u1, u2 = Z2 ** 2, Z1 * Z2
du = Z1 * u1 - 0.0 + Z2 * u2 - Z1          # d1u1 = 0, d2u2 = z1
trace = 0 * Z1 + (2 * Z2) * Z2 * 2 + Z1 * Z1   # d1u1^2 + 2 d2u1 d1u2 + (d2u2)^2
close(E2(du ** 2), E2(u1 ** 2 + u2 ** 2 + trace), name="var-delta")
# 演習 A1（T=1）
close(E(lambda x: (x ** 3 - 2 * x) ** 2), 7.0, name="A1")
close(E(lambda x: x ** 4) + E(lambda x: (2 * x) ** 2), 7.0, name="A1-b")
# 本文の u = W_T 1（T=1.7）
T = 1.7
close(E(lambda x: (T * x * x - T) ** 2), 2 * T * T, name="WT")


# 3. クラーク・オコネ：分散 = 被積分過程の2乗の積分
def energy(h2, t_end):
    return quad(h2, 0, t_end, limit=200, epsabs=1e-12, epsrel=1e-11)[0]


close(energy(lambda t: E(lambda x: (3 * (t * x * x + T - t)) ** 2), T), 15 * T ** 3, name="W^3")
K = 0.4
call = lambda x: np.maximum(math.sqrt(T) * x - K, 0)
m1 = quad(lambda x: max(math.sqrt(T) * x - K, 0) * norm.pdf(x), K / math.sqrt(T), 12)[0]
m2 = quad(lambda x: (math.sqrt(T) * x - K) ** 2 * norm.pdf(x), K / math.sqrt(T), 12)[0]
h2 = lambda t: quad(lambda x: norm.sf((K - math.sqrt(t) * x) / math.sqrt(T - t)) ** 2 * norm.pdf(x), -10, 10)[0]
close(energy(h2, T), m2 - m1 ** 2, 1e-6, name="call")
hM = lambda t: quad(lambda x: (2 * norm.sf(math.sqrt(t) * abs(x) / math.sqrt(T - t))) ** 2 * norm.pdf(x), -10, 10,
                    points=[0])[0]
close(energy(hM, T), T * (1 - 2 / math.pi), 1e-6, name="max")

# 4. 密度の公式：E[1{W>w} delta u] を数値積分して変数変換の密度と比べる
for x0 in (-1.3, 0.0, 0.8, 2.0):
    du_ = lambda s: s / (T * (1 + s * s)) + 2 * s / (1 + s * s) ** 2
    lhs = quad(lambda s: du_(s) * norm.pdf(s, scale=math.sqrt(T)), x0, np.inf)[0]
    close(lhs, norm.pdf(x0, scale=math.sqrt(T)) / (1 + x0 * x0), name="cubic")
    lhs = quad(lambda s: math.exp(-s) * (s + T) / T * norm.pdf(s, scale=math.sqrt(T)), x0, np.inf)[0]
    close(lhs, math.exp(-x0) * norm.pdf(x0, scale=math.sqrt(T)), name="lognormal")

# 5. 線形の系：グラミアンをリヤプノフの微分方程式で別に解く
def gram_ode(A, B, t):
    d = A.shape[0]
    f = lambda s, c: (A @ c.reshape(d, d) + c.reshape(d, d) @ A.T + B @ B.T).ravel()
    return solve_ivp(f, (0, t), np.zeros(d * d), rtol=1e-12, atol=1e-14).y[:, -1].reshape(d, d)


t = 1.3
A2 = np.array([[0.0, 1], [0, 0]])
B2 = np.array([[0.0], [1]])
C = gram_ode(A2, B2, t)
assert np.allclose(C, [[t ** 3 / 3, t ** 2 / 2], [t ** 2 / 2, t]], rtol=1e-9)
close(np.linalg.det(C), t ** 4 / 12, name="det2")
A3 = np.array([[0.0, 1, 0], [0, 0, 1], [0, 0, 0]])
B3 = np.array([[0.0], [0], [1]])
C3 = gram_ode(A3, B3, t)
assert np.allclose(C3, [[t ** 5 / 20, t ** 4 / 8, t ** 3 / 6], [t ** 4 / 8, t ** 3 / 3, t ** 2 / 2],
                        [t ** 3 / 6, t ** 2 / 2, t]], rtol=1e-8)
close(np.linalg.det(C3), t ** 9 / 8640, 1e-6, name="det3")
# 最小の費用：離散化した最小ノルム解
n = 4000
s = (np.arange(n) + 0.5) / n
M = np.vstack([(1 - s), np.ones(n)]) / n
uu = np.linalg.lstsq(M, np.array([1.0, 0]), rcond=None)[0]
close(float(np.sum(uu ** 2) / n), 12.0, 1e-5, name="energy")
# 演習 C2 の E N^2
for v, val in (((1, 0), 12 / t ** 3), ((0, 1), 4 / t)):
    eta = linalg.expm(t * A2) @ np.array(v, float)
    close(float(eta @ np.linalg.solve(C, eta)), val, name="EN2")
# 例と反例の階数
assert np.linalg.matrix_rank(np.array([[0, 1], [1, 0]])) == 2
assert np.linalg.matrix_rank(np.array([[1, 1], [1, 1]])) == 1


# 6. 括弧積：4つの流れを数値で順に流して epsilon^2 [X,Y] と比べる
def flow(V, x, tau):
    sign = 1 if tau >= 0 else -1
    return solve_ivp(lambda s_, y: sign * V(y), (0, abs(tau)), x, rtol=1e-13, atol=1e-15).y[:, -1]


def commutator(X, Y, x, eps):
    y = flow(X, x, eps)
    y = flow(Y, y, eps)
    y = flow(X, y, -eps)
    y = flow(Y, y, -eps)
    return (y - x) / eps ** 2


V1 = lambda p: np.array([1.0, 0.0, -p[1] / 2])
V2 = lambda p: np.array([0.0, 1.0, p[0] / 2])
p0 = np.array([0.3, -0.7, 0.2])
assert np.allclose(commutator(V1, V2, p0, 1e-2), [0, 0, 1], atol=1e-6)
gam, kap, q0 = 0.8, 1.5, np.array([0.4, -0.2])
L0 = lambda p: np.array([p[1], -math.sin(p[0]) - gam * p[1]])
L1 = lambda p: np.array([0.0, kap])
assert np.allclose(commutator(L1, L0, q0, 1e-3), [kap, -gam * kap], atol=1e-2)
X_ = lambda p: np.array([math.sin(p[1]), p[0] ** 2 / (1 + p[0] ** 2)])
Y_ = lambda p: np.array([math.cos(p[0]), p[1] / 2])


def jac(V, p, h=1e-6):
    return np.column_stack([(V(p + h * e) - V(p - h * e)) / (2 * h) for e in np.eye(len(p))])


br = jac(Y_, q0) @ X_(q0) - jac(X_, q0) @ Y_(q0)
assert np.allclose(commutator(X_, Y_, q0, 1e-3), br, atol=1e-2)

# 7. 本文と演習の括弧積を記号計算でも確かめる
x1, x2, x3 = sp.symbols("x1 x2 x3", real=True)


def bracket(U, V, xs):
    return sp.simplify(V.jacobian(xs) * U - U.jacobian(xs) * V)


xs = sp.Matrix([x1, x2])
S = sp.Matrix([1, sp.sin(x1)])
corr = S.jacobian(xs) * S / 2
b = sp.Matrix([0, sp.cos(x1) / 2])
assert sp.simplify(b - corr) == sp.zeros(2, 1)                 # V0 = 0（誤った判定の例）
W1 = bracket(S, b, xs)
assert W1 == sp.Matrix([0, -sp.sin(x1) / 2])
assert bracket(W1, S, xs) == sp.Matrix([0, sp.cos(x1) / 2])
V0 = -corr                                                      # 演習 B3
W3 = bracket(S, V0, xs)
assert W3 == sp.Matrix([0, sp.sin(x1) / 2])
assert bracket(W3, S, xs) == sp.Matrix([0, -sp.cos(x1) / 2])
# X^2 = x2 + cos x1 - cos X^1 を伊藤の公式で
f = x2 - sp.cos(x1)
assert sp.diff(f, x1) == sp.sin(x1) and sp.diff(f, x1, 2) / 2 == sp.cos(x1) / 2
# 滑らかな密度をもつが既約でない例
N1 = sp.Matrix([1, 0])
N0 = sp.Matrix([0, sp.sin(x1) ** 2])
Wn = bracket(N1, N0, xs)
assert sp.simplify(Wn - sp.Matrix([0, sp.sin(2 * x1)])) == sp.zeros(2, 1)
assert sp.simplify(bracket(Wn, N1, xs) - sp.Matrix([0, -2 * sp.cos(2 * x1)])) == sp.zeros(2, 1)
# 演習 B1
ys = sp.Matrix([x1, x2, x3])
U1 = sp.Matrix([0, 0, 1])
U0 = sp.Matrix([sp.cos(x3), sp.sin(x3), 0])
a1 = bracket(U1, U0, ys)
a2 = bracket(a1, U1, ys)
assert sp.simplify(sp.Matrix.hstack(U1, a1, a2).det() ** 2) == 1

# 8. D_s X_t = J_t J_s^{-1} sigma(X_s)：離散の道の増分1つを直接ずらす
bf, db = math.sin, math.cos
sg = lambda y: 1 + 0.3 * math.cos(y)
dsg = lambda y: -0.3 * math.sin(y)
rng = np.random.default_rng(9)
N, h = 20000, 1.0 / 20000
dW = math.sqrt(h) * rng.standard_normal(N)


def path(d):
    x, J = 0.5, 1.0
    xs_, js = [x], [J]
    for k in range(N):
        J = J * (1 + db(x) * h + dsg(x) * d[k])
        x = x + bf(x) * h + sg(x) * d[k]
        xs_.append(x)
        js.append(J)
    return xs_, js


Xs, Js = path(dW)
for j in (2000, 10000, 17000):
    eps = 1e-6
    d2 = dW.copy()
    d2[j] += eps
    fd = (path(d2)[0][-1] - Xs[-1]) / eps
    formula = Js[-1] / Js[j] * sg(Xs[j])
    close(fd, formula, 2e-2, name="DsX")

# 9. エルミート多項式の直交性（相関 r の2変数）とカオス分解
He = lambda k, x: np.polynomial.hermite_e.hermeval(x, [0] * k + [1])
r = 0.6
for k in range(5):
    for l in range(5):
        val = E2(He(k, Z1) * He(l, r * Z1 + math.sqrt(1 - r * r) * Z2))
        close(val, math.factorial(k) * r ** k if k == l else 0.0, name="He")
close(E(lambda x: (x ** 3 - He(3, x) - 3 * x) ** 2), 0.0, name="x^3")
close(1 * 9 + 3 * 6, E(lambda x: 9 * x ** 4), name="chaos-D")

# 10. 重みの公式（OU、指示関数）：直接の差分と比べる
x0, K, t = 0.3, 0.5, 0.9
st = math.sqrt((1 - math.exp(-2 * t)) / 2)
P = lambda x: norm.sf((K - x * math.exp(-t)) / st)
fd = (P(x0 + 1e-5) - P(x0 - 1e-5)) / 2e-5
cov = integrate.quad(lambda s_: math.exp(-(t - s_)) * math.exp(-s_) / t, 0, t)[0]
m = K - x0 * math.exp(-t)
ew = quad(lambda g: cov / st ** 2 * g * norm.pdf(g, scale=st), m, np.inf)[0]
close(ew, fd, 1e-6, name="BEL")
close(quad(lambda s_: math.exp(-2 * (t - s_)), 0, t)[0], (1 - math.exp(-2 * t)) / 2, name="poincare-OU")

print("check_ch09: all passed")
