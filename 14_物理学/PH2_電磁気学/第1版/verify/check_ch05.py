"""PH2 第5章の数値と有限の反例の検算（乱数は固定シードの摂動だけ）。不一致なら非0で終わる。"""
import itertools

import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve

EPS0, ME, E, KB = 8.8541878128e-12, 9.1093837015e-31, 1.602176634e-19, 1.380649e-23


def close(a, b, rel=1e-2, abs_=0.0):
    assert abs(a - b) <= max(rel * abs(b), abs_), (a, b)


# ---- 銅の数値 ----
n = 8.96e3 / 63.55e-3 * 6.02214076e23
close(n, 8.5e28, 2e-3)
close(1e6 / (n * E), 7e-5, 6e-2)
close(1e6 / (n * E) / (2 * np.pi * 50), 2e-7, 0.2)
sig = 1 / 1.678e-8
close(sig, 5.96e7, 2e-3)
tau = ME * sig / (n * E**2)
close(tau, 2.5e-14, 2e-2)
wp = np.sqrt(n * E**2 / (EPS0 * ME))
close(wp, 1.6e16, 3e-2)
close(wp * tau, 4e2, 5e-2)
close(EPS0 / sig, 1.5e-19, 2e-2)
close(78 * EPS0 / 1.9, 4e-10, 0.1)

# プラズマ振動の式：ドルーデの運動方程式と電荷の保存を1つのモードで数値積分して比べる
t_end = 4 * tau
w0, g = wp, 1 / tau


def rhs(t, y):  # y = (rho, j)。 d rho/dt = -j,  dj/dt = wp^2 rho - j/tau（j は電流の発散）
    return [-y[1], w0**2 * y[0] - g * y[1]]


s = solve_ivp(rhs, (0, t_end), [1.0, 0.0], rtol=1e-10, atol=[1e-12, 1e4], dense_output=True)
Om = np.sqrt(w0**2 - g**2 / 4)
for t in np.linspace(0, t_end, 7):
    exact = np.exp(-g * t / 2) * (np.cos(Om * t) + g / (2 * Om) * np.sin(Om * t))
    close(s.sol(t)[0], exact, 1e-4, 1e-4)
# 強い摩擦の根
for tt in (1e-3 / wp,):
    roots = np.roots([1, 1 / tt, wp**2])
    close(max(roots.real), -wp**2 * tt, 1e-4)

# ---- ドルーデ：間隔の分布ごとの E[T^2]/(2E[T])（数値積分） ----
for pdf, hi, val in ((lambda t: np.exp(-t), 60, 1.0),
                     (lambda t: 0.5, 2, 2 / 3),
                     (lambda t: 4 * t * np.exp(-2 * t), 40, 0.75)):
    m1 = quad(lambda t: t * pdf(t), 0, hi)[0]
    m2 = quad(lambda t: t * t * pdf(t), 0, hi)[0]
    close(m2 / (2 * m1), val, 1e-8)
T = np.array([0.6, 1.8, 0.3, 1.1, 0.9, 1.6])
close((T**2).sum() / (2 * T.sum()), 0.66, 1e-2)
# 経過時間の平均 tau(1-e^{-t}) と (eq:05-friction) の解
s = solve_ivp(lambda t, u: [1 - u[0]], (0, 3), [0.0], rtol=1e-10, atol=1e-12)
close(s.y[0, -1], quad(lambda a: np.exp(-a), 0, 3)[0], 1e-8)

# ---- 同軸の表面電荷：(r,z) の差分でラプラス方程式を解き、式と比べる ----
a, b, L, E0 = 1.0, 10.0, 4.0, 1.0
errs = []
for nr, nz in ((90, 8), (180, 8)):
    r = np.linspace(a, b, nr + 1)
    z = np.linspace(-L, L, nz + 1)
    dr, dz = r[1] - r[0], z[1] - z[0]
    idx = lambda i, k: i * (nz + 1) + k
    N = (nr + 1) * (nz + 1)
    A = lil_matrix((N, N))
    rhs_v = np.zeros(N)
    ex = lambda rr, zz: -E0 * zz * np.log(b / rr) / np.log(b / a)
    for i in range(nr + 1):
        for k in range(nz + 1):
            p = idx(i, k)
            if i == 0:
                A[p, p] = 1
                rhs_v[p] = -E0 * z[k]
            elif i == nr:
                A[p, p] = 1
            elif k in (0, nz):
                A[p, p] = 1
                rhs_v[p] = ex(r[i], z[k])
            else:
                rp, rm = r[i] + dr / 2, r[i] - dr / 2
                A[p, idx(i + 1, k)] = rp / (r[i] * dr**2)
                A[p, idx(i - 1, k)] = rm / (r[i] * dr**2)
                A[p, idx(i, k + 1)] = A[p, idx(i, k - 1)] = 1 / dz**2
                A[p, p] = -(rp + rm) / (r[i] * dr**2) - 2 / dz**2
    V = spsolve(A.tocsr(), rhs_v).reshape(nr + 1, nz + 1)
    k = nz // 4  # z = -L/2
    dV = (-3 * V[0, k] + 4 * V[1, k] - V[2, k]) / (2 * dr)
    errs.append(abs(-dV - (-E0 * z[k] / (a * np.log(b / a)))) / abs(E0 * z[k] / (a * np.log(b / a))))
assert errs[1] < errs[0] / 2.5 and errs[1] < 5e-3, errs

aw = 0.5e-3
J = 1 / (np.pi * aw**2)
close(J, 1.3e6, 3e-2)
Ew = J / sig
close(Ew, 2.1e-2, 3e-2)
sq = EPS0 * Ew * 1.0 / (aw * np.log(10))
close(sq, 1.6e-10, 3e-2)
close(sq * 2 * np.pi * aw / E, 3e6, 0.1)
close(n * np.pi * aw**2, 7e22, 6e-2)
close(3 / 3e8, 1e-8, 1e-6)
close(3 / (1e6 / (n * E)), 4e4, 5e-2)

# ---- 同心球の R：数値積分、直列2層の反例 ----
sg, eps, a, b = 1.3, 2.7, 0.4, 1.9
R = quad(lambda r: 1 / (sg * 4 * np.pi * r**2), a, b)[0]
C = 4 * np.pi * eps * a * b / (b - a)
close(R * C, eps / sg, 1e-9)
R2 = 1 / 1.0 + 1 / 2.0
C2 = 1 / 2.0
close(R2 * C2, 0.75, 1e-12)

# ---- 接地の抵抗 ----
close(quad(lambda r: 1 / (0.01 * 2 * np.pi * r**2), 0.5, np.inf)[0], 32, 1e-2)
close(100 / (2 * np.pi * 0.01) * (1 - 1 / 1.7), 6.6e2, 1e-2)


# 2つの半球（B2）：全空間の2球を影像の級数で解き、抵抗を比べる
def two_sphere_R(a, d, nmax=200):
    """半空間の抵抗（σ=1）。全空間の2球に電位 +1, -1 を与え、影像で全電荷（4πε0=1）を求める。"""
    q, x, Q = a, 0.0, 0.0
    for _ in range(nmax):
        Q += q
        # 相手の球（中心 d, 半径 a、電位 -1）への影像は符号反転、鏡映して自分側へ戻す反対称
        dist = d - x
        q, x = q * a / dist, a * a / dist
    I = 4 * np.pi * Q / 2  # 半空間は全空間の半分の電流
    return 2.0 / I


for a, d in ((1.0, 20.0), (1.0, 40.0)):
    exact = two_sphere_R(a, d)
    approx = (1 / a - 1 / d) / np.pi
    assert abs(exact / approx - 1) < 1.5 * (a / d) ** 2, (exact, approx)

# ---- 電池 ----
P = lambda R: 1.5**2 * R / (R + 0.5) ** 2
close(P(0.5), 1.125, 1e-12)
close(P(4.5), 0.405, 1e-12)
assert P(np.linspace(0, 20, 20001)).max() <= 1.5**2 / 2 + 1e-12

# ---- トムソン：反例の比（保存を守る摂動で熱が増えることは回路網の節の後で確かめる） ----
ratio = quad(lambda x: (1 - 0.5 * np.sin(np.pi * x)) ** 2, 0, 1)[0]
close(ratio, 0.49, 1e-2)
close(ratio, 1 - 2 / np.pi + 1 / 8, 1e-10)


# ---- 回路網 ----
def lap(n, edges):
    L = np.zeros((n, n))
    for i, j, g in edges:
        L[i, i] += g
        L[j, j] += g
        L[i, j] -= g
        L[j, i] -= g
    return L


def reff(n, edges, a, z):
    L = lap(n, edges)
    keep = [i for i in range(n) if i != z]
    cur = np.zeros(n)
    cur[a] = 1
    V = np.zeros(n)
    V[keep] = np.linalg.solve(L[np.ix_(keep, keep)], cur[keep])
    return V[a], V


cube = [(i, i ^ (1 << k), 1.0) for i, k in itertools.product(range(8), range(3)) if i < i ^ (1 << k)]
close(reff(8, cube, 0, 7)[0], 5 / 6, 1e-12)
close(reff(8, cube, 0, 1)[0], 7 / 12, 1e-12)
# 立方体の歩行：戻る前に対角へ着く確率を確率の漸化で総当たり
P8 = lap(8, cube)
P8 = (np.diag(np.diag(P8)) - P8) / 3
dist = P8[0].copy()
hit = 0.0
for _ in range(2000):
    hit += dist[7]
    dist[7] = dist[0] = 0
    dist = dist @ P8
close(hit, 0.4, 1e-9)

# 例の回路網 (a=0,b=1,c=2,z=3)
ex = [(0, 1, 2), (0, 2, 1), (1, 2, 1), (1, 3, 1), (2, 3, 2)]
R, V = reff(4, ex, 0, 3)
close(1 / R, 7 / 5, 1e-12)
close(V[1] / V[0], 3 / 5, 1e-12)
close(V[2] / V[0], 2 / 5, 1e-12)
# トムソンの離散版：立方体で、各節点の出入りを変えない循環電流を足すと熱が増える
Vc = reff(8, cube, 0, 7)[1]
g_c = np.array([g for _, _, g in cube])
I_c = np.array([g * (Vc[i] - Vc[j]) for i, j, g in cube])
Inc = np.zeros((8, len(cube)))
for m, (i, j, _) in enumerate(cube):
    Inc[i, m], Inc[j, m] = 1, -1
_, sv, Vt = np.linalg.svd(Inc)
cyc = Vt[int((sv > 1e-10).sum()):]
assert cyc.shape[0] == 12 - 8 + 1
rng_t = np.random.default_rng(11)
for _ in range(200):
    K = rng_t.normal(size=cyc.shape[0]) @ cyc
    assert np.abs(Inc @ K).max() < 1e-12
    assert ((I_c + K) ** 2 / g_c).sum() > (I_c**2 / g_c).sum()

# ドルーデの反例（U = c(T - tau)、tau = c = 1）：E[UT] = 1
close(quad(lambda t: t * (t - 1) * np.exp(-t), 0, 60)[0], 1.0, 1e-8)
# 接地の抵抗の半分は中心から 2a まで
close(quad(lambda r: 1 / r**2, 0.5, 1.0)[0], 0.5 * quad(lambda r: 1 / r**2, 0.5, np.inf)[0], 1e-8)

# 単調性
rng = np.random.default_rng(5)
for _ in range(200):
    e2 = [(i, j, g) for i, j, g in ex]
    k = rng.integers(len(e2))
    i, j, g = e2[k]
    e2[k] = (i, j, g + rng.random() * 3)
    assert 1 / reff(4, e2, 0, 3)[0] >= 1.4 - 1e-12
# 負のコンダクタンスの反例：i の式の係数が0で右辺が0でない
Lneg = lap(3, [(0, 1, 1), (0, 2, 1), (1, 2, -1)])
assert Lneg[1, 1] == 0 and Lneg[1, 0] * 1 != 0
# 往復時間 = c R（一般のグラフで到達時間を連立方程式で解く）
for n_, edges, a_, z_ in ((4, ex, 0, 3), (8, cube, 0, 1), (3, [(0, 1, 1), (1, 2, 1)], 0, 2)):
    L = lap(n_, edges)
    d = np.diag(L).copy()
    Pm = (np.diag(d) - L) / d[:, None]

    def hit_time(s, t):
        keep = [i for i in range(n_) if i != t]
        k = np.linalg.solve(np.eye(n_ - 1) - Pm[np.ix_(keep, keep)], np.ones(n_ - 1))
        return k[keep.index(s)]

    close(hit_time(a_, z_) + hit_time(z_, a_), d.sum() * reff(n_, edges, a_, z_)[0], 1e-10)
close(4 + 4, 2 * 2**2, 1e-12)
# B4: g_k = 2^k
N = 7
path = [(k - 1, k, 2.0**k) for k in range(1, N + 1)]
L = lap(N + 1, path)
free = list(range(1, N))
h = np.linalg.solve(L[np.ix_(free, free)], -L[np.ix_(free, [N])].ravel())
for k, v in zip(free, h):
    close(v, (1 - 2.0**-k) / (1 - 2.0**-N), 1e-12)

# ---- 電解質 ----
Dp, Dm = 1.33e-9, 2.03e-9
grad = 0.1 * 1e3 * 6.02214076e23 / 1e-3
close(-E * (Dp - Dm) * grad, 6.7, 1e-2)
close(E**2 * 0.15 * 6.02214076e26 * (Dp + Dm) / (KB * 298.15), 1.9, 2e-2)

# ---- 演習 A1, A2 ----
close(1.5 / (8.5e28 * 1.6e-19 * 2e-6), 5.5e-5, 1e-2)
close(3 * 8.85e-12 / 1e-14, 2.7e3, 2e-2)

# ---- C1: 2層の過渡を数値積分と比べる ----
e1, e2_, s1, s2, d1, d2, V0 = 2.0, 5.0, 3.0, 0.7, 0.4, 1.1, 1.0
Delta = e1 * d2 + e2_ * d1
Tc = Delta / (s1 * d2 + s2 * d1)
s_inf = (s1 * e2_ - s2 * e1) * V0 / (s1 * d2 + s2 * d1)


def f(t, y):
    E1 = (e2_ * V0 - d2 * y[0]) / Delta
    E2 = (e1 * V0 + d1 * y[0]) / Delta
    return [s1 * E1 - s2 * E2]


sol = solve_ivp(f, (0, 5 * Tc), [0.0], rtol=1e-10, atol=1e-12)
close(sol.y[0, -1], s_inf * (1 - np.exp(-5)), 1e-8)
J = V0 / (d1 / s1 + d2 / s2)
close(s_inf, J * (e2_ / s2 - e1 / s1), 1e-12)

# ---- D1: 非単調な素子の3つの解 ----
for u in (2, 2 - np.sqrt(2), 2 + np.sqrt(2)):
    close(u * (u - 3) ** 2, 4 - u, 1e-12, 1e-12)

print("check_ch05: all assertions passed")
