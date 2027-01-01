"""第7章の本文・解答の数値、恒等式、有限の反例を、本文の式とは別の方法で確かめる。

合格の基準：各 assert の許容誤差以内。1つでも外れれば非0で終わる。乱数は使わない。
別の方法とは、数値積分、行列を作って固有値や指数行列を計算する、境界値問題を別の解法
（scipy の solve_bvp）で解く、記号計算で方程式に代入する、総当たり、を指す。
"""
import platform

import numpy as np
import scipy
import sympy as sp
from scipy.integrate import quad, solve_bvp
from scipy.linalg import eigh, expm

print(f"Python {platform.python_version()}, numpy {np.__version__}, scipy {scipy.__version__}, sympy {sp.__version__}")
pi = np.pi
count = 0


def ok(cond, msg):
    global count
    assert cond, msg
    count += 1


def coef(f, k, a=0.0, b=2 * pi, pts=None):
    kw = dict(limit=400, points=pts, epsabs=1e-13, epsrel=1e-13)
    re = quad(lambda x: f(x) * np.cos(k * x), a, b, **kw)[0]
    im = quad(lambda x: -f(x) * np.sin(k * x), a, b, **kw)[0]
    return (re + 1j * im) / (2 * pi)


# ---------- 係数の減り方 ----------
poi = lambda x: 1 / (5 - 4 * np.cos(x))
for k in range(-6, 7):
    ok(abs(coef(poi, k) - 2.0 ** -abs(k) / 3) < 1e-11, "poisson coef")
rho = np.log(1.5)
M = 1 / (5 - 4 * np.cosh(rho))
ok(abs(M - 1.5) < 1e-12, "M")
xs = np.linspace(0, 2 * pi, 4001)
for y in np.linspace(-rho, rho, 41):
    ok(np.max(np.abs(1 / (5 - 4 * np.cos(xs + 1j * y)))) <= M + 1e-9, "strip bound")
for K in (3, 8, 15):
    S = sum(2.0 ** -abs(k) / 3 * np.exp(1j * k * xs) for k in range(-K, K + 1))
    ok(abs(np.max(np.abs(poi(xs) - S)) - 2 / 3 * 2.0 ** -K) < 1e-12, "poisson truncation")

tri = lambda x: x if x <= pi else 2 * pi - x
ok(abs(coef(tri, 0, pts=[pi]) - pi / 2) < 1e-11, "triangle c0")
for k in range(1, 8):
    ok(abs(coef(tri, k, pts=[pi]) - (-2 / (pi * k ** 2) if k % 2 else 0)) < 1e-10, "triangle coef")
    ok(abs(coef(lambda x: x, k) - 1j / k) < 1e-10, "sawtooth coef")
for K in (51, 201):
    tail = 4 / pi * np.sum(1.0 / np.arange(K + 2, 4000001, 2, dtype=float) ** 2)
    ok(abs(tail * pi * K / 2 - 1) < 0.03, "triangle tail ~ 2/(pi K)")

# ---------- エイリアシング、補間、台形則 ----------
x16 = 2 * pi * np.arange(16) / 16
ok(np.max(np.abs(np.cos(3 * x16) - np.cos(13 * x16))) < 1e-13, "alias points")
fine = np.linspace(0, 2 * pi, 200001)
d = np.max(np.abs(np.cos(3 * fine) - np.cos(13 * fine)))
ok(1.965 < d < 1.975, f"max diff {d}")
for N in (8, 12):
    x = 2 * pi * np.arange(N) / N
    ut = np.fft.fft(poi(x)) / N
    for k in range(N):
        s = sum(2.0 ** -abs(k + l * N) / 3 for l in range(-20, 21))
        ok(abs(ut[k] - s) < 1e-12, "alias sum")
    I = sum(ut[k % N] * np.exp(1j * k * xs) for k in range(-N // 2 + 1, N // 2)) + ut[N // 2] * np.cos(N / 2 * xs)
    dI = (sum(1j * k * ut[k % N] * np.exp(1j * k * xs) for k in range(-N // 2 + 1, N // 2))
          - N / 2 * ut[N // 2] * np.sin(N / 2 * xs))
    du = -4 * np.sin(xs) / (5 - 4 * np.cos(xs)) ** 2
    tail = sum(2 * 2.0 ** -m / 3 for m in range(N // 2, 80))
    dtail = sum(2 * m * 2.0 ** -m / 3 for m in range(N // 2, 80))
    ok(np.max(np.abs(poi(xs) - I)) <= 2 * tail, "interp bound")
    ok(np.max(np.abs(du - dI)) <= 2 * dtail, "interp derivative bound")
exact = quad(poi, 0, 2 * pi, epsabs=1e-14)[0]
for N in (4, 10, 13, 30):
    TN = 2 * pi / N * np.sum(poi(2 * pi * np.arange(N) / N))
    err = TN - exact
    ok(abs(err - 4 * pi / 3 / (2.0 ** N - 1)) < 1e-13, "trap exact error")
    ok(abs(err) <= 6 * pi / (1.5 ** N - 1), "trap bound")
err12, err13 = (4 * pi / 3 / (2 ** N - 1) for N in (12, 13))
ok(err13 < 1e-3 <= err12, "smallest N = 13")
ok(3.9e-3 < 4 * pi / 3 / 1023 < 4.2e-3 and 3.5e-9 < 4 * pi / 3 / (2 ** 30 - 1) < 4.2e-9, "N=10,30 values")


# ---------- 2/3 の規則（総当たり） ----------
def clean(N, K, deg):
    x = 2 * pi * np.arange(N) / N
    for a in range(-K, K + 1):
        u = np.exp(1j * a * x) + np.exp(1j * K * x) + np.exp(-1j * K * x)
        vt = np.fft.fft(u ** deg) / N
        freqs = [a, K, -K]
        true = {}
        idx = np.indices((3,) * deg).reshape(deg, -1).T
        for c in idx:
            m = sum(freqs[i] for i in c)
            true[m] = true.get(m, 0) + 1
        for k in range(-K, K + 1):
            if abs(vt[k % N] - true.get(k, 0)) > 1e-9:
                return False
    return True


for K in (2, 5, 6):
    ok(clean(3 * K + 1, K, 2) and not clean(3 * K, K, 2), "N>3K")
    ok(clean(4 * K + 1, K, 3) and not clean(4 * K, K, 3), "N>4K")
ok(min(N for N in range(21, 60) if clean(N, 10, 3)) == 41, "B2 N=41")
x = 2 * pi * np.arange(40) / 40
ok(abs((np.fft.fft(np.cos(10 * x) ** 3) / 40)[10] - 0.5) < 1e-12, "B2 coefficient 1/2")


# ---------- 時間の刻み（行列を作って固有値） ----------
def dmat(N, order):
    k = np.fft.fftfreq(N, 1 / N)
    if order == 1:
        k[N // 2] = 0
    return np.real_if_close(np.fft.ifft((1j * k[:, None]) ** order * np.fft.fft(np.eye(N), axis=0), axis=0))


for N in (16, 32):
    D2 = dmat(N, 2)
    for fac, stable in ((0.999, True), (1.01, False)):
        dt = fac * 8 / N ** 2
        r = np.max(np.abs(np.linalg.eigvals(np.eye(N) + dt * D2)))
        ok((r <= 1 + 1e-10) == stable, "heat Euler limit")
    D1 = dmat(N, 1)
    for fac, stable in ((0.999, True), (1.01, False)):
        Z = -fac * 2 * np.sqrt(2) / (N / 2 - 1) * D1
        R = sum(np.linalg.matrix_power(Z, j) / f for j, f in enumerate((1, 1, 2, 6, 24)))
        ok((np.max(np.abs(np.linalg.eigvals(R))) <= 1 + 1e-10) == stable, "RK4 limit")
    ok(np.max(np.abs(np.linalg.eigvals(np.eye(N) - 1e-3 * D1))) > 1, "Euler advection")
ok(abs(4 / pi ** 2 - 0.405) < 0.005 and abs(8 / 32 ** 2 - 2 * (2 * pi / 32) ** 2 / pi ** 2) < 1e-15, "ratio")

# ---------- ギブス ----------
G = 2 / pi * quad(lambda t: np.sinc(t / pi), 0, pi)[0]
ok(abs(G - 1.17898) < 5e-6, "G")
for m in (4, 16, 128):
    j = 2 * np.arange(1, m + 1) - 1
    S = lambda x: 4 / pi * np.sum(np.sin(np.outer(x, j)) / j, axis=1)
    xx = np.linspace(1e-6, pi - 1e-6, 20001)
    ok(S(xx).max() <= S(np.array([pi / (2 * m)]))[0] + 1e-9, "first peak is max")
    err2 = quad(lambda x: (1 - S(np.array([x]))[0]) ** 2, 0, pi, limit=2000)[0] * 2
    ok(8 / (pi * (2 * m + 1)) <= err2 <= 4 / (pi * m), f"L2 bounds m={m}")
# 周期でない u=x を 32 点から微分
N = 32
xh = (np.arange(N) + 0.5) * 2 * pi / N
dx_ = dmat(N, 1) @ xh
ok(np.max(np.abs(dx_ - 1)) > 10, f"nonperiodic derivative {np.max(np.abs(dx_ - 1))}")
for K in (10, 100, 2000):
    k = np.arange(1, K + 1)
    h = pi / (K + 1)
    val = pi - 2 * np.sum(np.sin(k * h) / k)
    tail = np.sum(1.0 / np.arange(K + 1, 4000000, dtype=float) ** 2)
    ok(4 * pi / (K + 1) <= 4 * pi * (tail + 1 / 4e6) <= 4 * pi / K, "C3 L2")
ok(abs(val - (pi - 2 * quad(lambda t: np.sinc(t / pi), 0, pi)[0])) < 2e-3 and val < -0.5, "C3 overshoot")

# ---------- シュレーディンガー ----------
hbar, me, ell, eV = 1.054571817e-34, 9.1093837e-31, 1e-9, 1.602176634e-19
ok(8.5e-15 < me * ell ** 2 / hbar < 8.7e-15, "time unit")
ok(0.0755 < hbar ** 2 / (me * ell ** 2) / eV < 0.0765, "energy unit")
X, t, s0, k0, x0 = sp.symbols("x t s0 k0 x0", real=True)
z = s0 ** 2 + sp.I * t / 2
free = (s0 ** 2 / (2 * sp.pi)) ** sp.Rational(1, 4) / sp.sqrt(z) * sp.exp(
    sp.I * k0 * (X - k0 * t / 2) - (X - k0 * t) ** 2 / (4 * z))
res = sp.simplify((sp.I * sp.diff(free, t) + sp.diff(free, X, 2) / 2) / free)
ok(res == 0, f"free exact {res}")
xc, pc = x0 * sp.cos(t), -x0 * sp.sin(t)
coh = sp.pi ** sp.Rational(-1, 4) * sp.exp(-(X - xc) ** 2 / 2 + sp.I * pc * X - sp.I * xc * pc / 2 - sp.I * t / 2)
res = sp.simplify((sp.I * sp.diff(coh, t) + sp.diff(coh, X, 2) / 2 - X ** 2 / 2 * coh) / coh)
ok(res == 0, f"coherent {res}")

T = np.array([[0, 1], [1, 0]], complex)
V = np.diag([1, -1]).astype(complex)
u = np.array([1, 0], complex)
for h in (0.1, 0.7, pi / 2):
    S = expm(-0.5j * h * V) @ expm(-1j * h * T) @ expm(-0.5j * h * V)
    v = S @ u
    E = np.vdot(v, (T + V) @ v).real
    ok(abs(E - (np.cos(2 * h) + np.sin(h) * np.sin(2 * h))) < 1e-12, "energy formula")
    ex = expm(-1j * h * (T + V)) @ u
    ok(abs(np.vdot(ex, (T + V) @ ex).real - 1) < 1e-12, "exact energy")
ok(abs(E + 1) < 1e-12, "E=-1")
glob = []
for n in (10, 20, 40):
    h = 1.0 / n
    S = expm(-0.5j * h * V) @ expm(-1j * h * T) @ expm(-0.5j * h * V)
    glob.append(np.linalg.norm(np.linalg.matrix_power(S, n) - expm(-1j * (T + V)), 2))
ok(all(3.8 < glob[i] / glob[i + 1] < 4.2 for i in range(2)), "global order 2")
g, h = 0.3, 0.2
ok(abs(np.linalg.norm(expm(-0.5j * h * (-1j * g) * np.eye(2)) @ expm(-1j * h * T)
                      @ expm(-0.5j * h * (-1j * g) * np.eye(2)) @ u) - np.exp(-g * h)) < 1e-12, "absorbing")
# 演習 B3：行列の指数で1歩
F = np.array([[1, 1], [1, -1]], complex)
kin = np.linalg.inv(F) @ np.diag([1, np.exp(-1j * pi / 2)]) @ F
half = np.diag(np.exp(-1j * np.array([1, 0]) * pi / 2))
v = half @ kin @ half @ np.array([1, 0])
ok(np.allclose(v, [(-1 + 1j) / 2, (1 - 1j) / 2]), "B3")


# ---------- 有限要素 ----------
def assemble(nodes, p, q, f):
    n = len(nodes) - 1
    K, Mm, F_ = np.zeros((n + 1, n + 1)), np.zeros((n + 1, n + 1)), np.zeros(n + 1)
    s, w = np.polynomial.legendre.leggauss(8)
    s, w = (s + 1) / 2, w / 2
    for e in range(n):
        a, b = nodes[e], nodes[e + 1]
        h = b - a
        xx = a + h * s
        sh = np.array([1 - s, s])
        ds = np.array([-1, 1]) / h
        for i in range(2):
            F_[e + i] += h * np.sum(w * f(xx) * sh[i])
            for j in range(2):
                K[e + i, e + j] += h * np.sum(w * (p(xx) * ds[i] * ds[j] + q(xx) * sh[i] * sh[j]))
                Mm[e + i, e + j] += h * np.sum(w * sh[i] * sh[j])
    return K[1:-1, 1:-1], Mm[1:-1, 1:-1], F_[1:-1]


one = lambda x: np.ones_like(x)
zero = lambda x: np.zeros_like(x)
const = lambda c: (lambda x: c * np.ones_like(x))


def bvp(rhs, guess=0.0):
    xg = np.linspace(0, 1, 41)
    sol = solve_bvp(lambda x, y: np.vstack([y[1], rhs(x, y)]), lambda a, b: np.array([a[0], b[0]]),
                    xg, np.full((2, xg.size), guess), tol=1e-9, max_nodes=100000)
    assert sol.success
    return sol


# q=12, n=2
K, _, Fv = assemble(np.linspace(0, 1, 3), one, const(12), one)
uh = np.linalg.solve(K, Fv)[0]
ue = bvp(lambda x, y: 12 * y[0] - 1).sol(0.5)[0]
ok(abs(uh - 0.0625) < 1e-13 and abs(ue - 0.0547) < 5e-5, f"q=12 {uh} {ue}")
# lambda=12
K, _, Fv = assemble(np.linspace(0, 1, 3), one, const(-12), one)
ok(abs(K[0, 0]) < 1e-12 and abs(Fv[0] - 0.5) < 1e-13, "lambda=12 singular")
sol = bvp(lambda x, y: -12 * y[0] - 1)
ok(np.max(np.abs(sol.sol(np.linspace(0, 1, 11))[0]
                 - (np.cos(np.sqrt(3) * (2 * np.linspace(0, 1, 11) - 1)) / np.cos(np.sqrt(3)) - 1) / 12)) < 1e-6,
   "lambda=12 continuous solvable")
# q=-pi^2 は解がない：離散の行列の最小固有値が 0 へ、右辺の射影は 0 でない
for n in (64, 128):
    K, Mm, Fv = assemble(np.linspace(0, 1, n + 1), one, zero, one)
    w, Z = eigh(K, Mm, subset_by_index=[0, 0])
    ok(abs(w[0] - pi ** 2) < 20 / n ** 2 and abs(Z[:, 0] @ Fv) > 0.5, "resonance")
# 残差の例
for dlt in (0.1, 0.01):
    lam = pi ** 2 - dlt
    K, Mm, Fv = assemble(np.linspace(0, 1, 401), one, const(-lam), lambda x: dlt * np.sin(pi * x))
    U = np.linalg.solve(K, Fv)
    ok(abs(np.max(np.abs(U)) - 1) < 0.01 / dlt * 0.06 + 0.01, f"residual example {np.max(U)}")
    res_n = np.sqrt(quad(lambda x: (dlt * np.sin(pi * x)) ** 2, 0, 1)[0])
    ok(abs(res_n - dlt / np.sqrt(2)) < 1e-12, "residual norm")
# 荷重を1点で近似：3点差分の厳密な離散解
for n in (4, 9):
    h = 1 / n
    xn = np.linspace(0, 1, n + 1)[1:-1]
    K, _, _ = assemble(np.linspace(0, 1, n + 1), one, zero, one)
    U = np.linalg.solve(K, h * pi ** 2 * np.sin(pi * xn))
    ok(np.allclose(U, pi ** 2 * h ** 2 / (2 - 2 * np.cos(pi * h)) * np.sin(pi * xn), atol=1e-12), "lumped")
# 節点が厳密（不ぞろいの格子、別解法と比較）
nodes = np.array([0, 0.07, 0.3, 0.41, 0.8, 1.0])
frc = lambda x: np.exp(x) * (1 + x)
K, _, Fv = assemble(nodes, one, zero, frc)
sol = bvp(lambda x, y: -frc(x))
ok(np.max(np.abs(np.linalg.solve(K, Fv) - sol.sol(nodes[1:-1])[0])) < 1e-8, "nodal exact")
# 定理の上界（p=1+x, q=1）
P, Q, p0 = 2.0, 1.0, 1.0
Ma = P + Q / 2
CR = (1 + Q / (2 * p0) + 1.0 / (np.sqrt(2) * p0)) / p0
frc = lambda x: 1 + 5 * x
ref = bvp(lambda x, y: (y[0] - y[1] - frc(x)) / (1 + x))
xf = np.linspace(0, 1, 200001)
uv, du = ref.sol(xf)
d2 = (uv - du - frc(xf)) / (1 + xf)
L2 = lambda g: np.sqrt(np.trapz(g ** 2, xf))
ok(L2(d2) <= CR * L2(frc(xf)), "regularity bound")
for n in (4, 16):
    nd = np.linspace(0, 1, n + 1)
    K, _, Fv = assemble(nd, lambda x: 1 + x, one, frc)
    U = np.concatenate([[0], np.linalg.solve(K, Fv), [0]])
    e1 = L2(du - np.diff(U)[np.minimum((xf * n).astype(int), n - 1)] * n)
    e0 = L2(uv - np.interp(xf, nd, U))
    h = 1 / n
    ok(e1 <= np.sqrt(Ma / p0) * h / np.sqrt(2) * L2(d2), "H1 bound")
    ok(e0 <= Ma * CR * np.sqrt(Ma / p0) * h ** 2 / 2 * L2(d2), "L2 bound")
# 境目が要素の中にある場合（最良近似を直接計算する）
C = sp.symbols("C")
sol_c = sp.solve(sp.integrate(C - X, (X, 0, sp.Rational(1, 3))) + sp.integrate((C - X) / 2, (X, sp.Rational(1, 3), 1)), C)[0]
ok(sol_c == sp.Rational(5, 12), "C")
dj = lambda x: np.where(x < 1 / 3, 5 / 12 - x, (5 / 12 - x) / 2)
for r in range(4, 11):
    n = 2 ** r
    h = 1 / n
    j = int(n / 3)
    a, b, s = j * h, (j + 1) * h, 1 / 3
    I1 = quad(dj, a, s)[0] + quad(dj, s, b)[0]
    I2 = quad(lambda x: dj(x) ** 2, a, s)[0] + quad(lambda x: dj(x) ** 2, s, b)[0]
    best = np.sqrt(I2 - I1 ** 2 / h)
    ratio = best / (np.sqrt(2 * h / 9) / 24)
    ok(abs(ratio - 1) < 3 / np.sqrt(n), f"interface {ratio}")
# 陽的オイラー（質量行列あり）の固有値
for n in (16, 64):
    K, Mm, _ = assemble(np.linspace(0, 1, n + 1), one, zero, one)
    lmax = eigh(K, Mm, eigvals_only=True)[-1]
    ok(12 - 100 / n ** 2 < lmax * (1 / n) ** 2 < 12, "mass eigen below 12/h^2")
# 演習 A3
K, _, Fv = assemble(np.linspace(0, 1, 4), one, const(18), one)
ok(np.allclose(K, [[10, -2], [-2, 10]]) and np.allclose(Fv, 1 / 3) and np.allclose(np.linalg.solve(K, Fv), 1 / 24), "A3")
# 演習 B4：弱形式の解を有限要素で作り、元の境界条件を満たす別解法と比べる
frc = lambda x: np.cos(3 * x)
n = 400
Kf = np.zeros((n + 1, n + 1))
Fv = np.zeros(n + 1)
h = 1 / n
for e in range(n):
    xm = (e + 0.5) * h
    Kf[e:e + 2, e:e + 2] += (1 + xm) / h * np.array([[1, -1], [-1, 1]]) + 2 * h / 6 * np.array([[2, 1], [1, 2]])
    Fv[e:e + 2] += h / 2 * frc(np.array([e * h, (e + 1) * h]))
Kf[-1, -1] += 2
U = np.linalg.solve(Kf[1:, 1:], Fv[1:])
xg = np.linspace(0, 1, 41)
rob = solve_bvp(lambda x, y: np.vstack([y[1], (2 * y[0] - y[1] - frc(x)) / (1 + x)]),
                lambda a, b: np.array([a[0], b[1] + b[0]]), xg, np.zeros((2, 41)), tol=1e-9)
ok(rob.success and np.max(np.abs(U - rob.sol(np.linspace(0, 1, n + 1)[1:])[0])) < 1e-5, "B4")
# 演習 C2：数値積分で係数を作り、誤差と上界を確かめる
f = lambda x: x ** 2 * (1 - x) + (x > 0.4)
norm_f = np.sqrt(quad(lambda x: f(x) ** 2, 0, 1, points=[0.4])[0])
fk = np.array([2 * quad(lambda x: f(x) * np.sin(k * pi * x), 0, 1, points=[0.4], limit=800)[0] for k in range(1, 401)])
kk = np.arange(1, 401)
for n in (3, 10, 30):
    err = np.sqrt(np.sum(((kk * pi) ** 2 * fk ** 2 / (2 * ((kk * pi) ** 2 + 1) ** 2))[n:]))
    ok(err <= norm_f / ((n + 1) * pi), "C2 bound")
n = 2000
ratio = ((n + 1) * pi / ((n + 1) ** 2 * pi ** 2 + 1)) * (n + 1) * pi
ok(abs(ratio - 1) < 1e-6, "C2 sharp")

# ---------- チェビシェフ ----------
vals = []
for N in (16, 32, 64):
    x = np.cos(pi * np.arange(N + 1) / N)
    c = np.r_[2, np.ones(N - 1), 2] * (-1) ** np.arange(N + 1)
    dX = x[:, None] - x[None, :]
    D = np.outer(c, 1 / c) / (dX + np.eye(N + 1))
    D -= np.diag(D.sum(axis=1))
    ok(np.max(np.abs(D @ x ** 3 - 3 * x ** 2)) < 1e-8, "cheb D")
    vals.append(np.max(np.abs(np.linalg.eigvals((D @ D)[1:-1, 1:-1]))))
    ok(abs((1 - np.cos(pi / N)) / (pi ** 2 / (2 * N ** 2)) - 1) < 0.02, "end spacing")
print("cheb", vals)
for v, ref_ in zip(vals, (3.2e3, 5.0e4, 8.0e5)):
    ok(abs(v / ref_ - 1) < 0.02, f"cheb eig {v}")

# ---------- 演習 A1, A2, B1 ----------
vals4 = np.array([3, 1, -1, 1])
ok(np.allclose(np.fft.fft(vals4) / 4, [1, 1, 0, 1]), "A1")
x4 = pi * np.arange(4) / 2
ok(np.allclose(1 + 2 * np.cos(x4) + np.sin(4 * x4), vals4), "A1 (3)")
same = lambda g, f0: np.max(np.abs(g - f0)) < 1e-10
ok([k for k in range(-24, 25) if k != 3 and same(np.exp(1j * k * x16), np.exp(3j * x16))] == [-13, 19], "A2-1")
ok([m for m in range(25) if m != 3 and same(np.cos(m * x16), np.cos(3 * x16))] == [13, 19], "A2-2")
ok([m for m in range(25) if m != 3 and same(np.sin(m * x16), np.sin(3 * x16))] == [19], "A2-3")
odd = lambda x: x * (pi - abs(x))
for k in (1, 2, 3, 5):
    want = 4 / (1j * pi * k ** 3) if k % 2 else 0
    ok(abs(coef(odd, k, -pi, pi, pts=[0]) - want) < 1e-10, "B1 coef")
xx = np.linspace(0, pi, 20001)
for K in (5, 11, 41, 161):
    ks = np.arange(K + 2, 20000, 2, dtype=float)
    big = np.linspace(0, pi, 3001)
    r = np.zeros_like(big)
    for chunk in np.array_split(ks, 20):
        r += np.sum(8 / pi / chunk ** 3 * np.sin(np.outer(big, chunk)), axis=1)
    sup = np.max(np.abs(r))
    low = (K / pi) * (K // 4) * 8 / (pi * (1.5 * K) ** 4)
    ok(low <= sup <= 4 / K and 0.2 < sup * K ** 2 < 5, f"B1 order K={K} {sup * K ** 2}")

print(f"all {count} checks passed")
