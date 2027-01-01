"""第3章の数値・恒等式・有限の反例を、本文の式を写すのとは別の計算で確かめる。不一致は非0で終了。"""
import pathlib
import re

import numpy as np
import sympy as sp
from scipy.integrate import quad, solve_ivp
from scipy.spatial.transform import Rotation
from scipy.special import erfc
from scipy.stats import norm

rng = np.random.default_rng(3)
n_checks = 0


def close(a, b, tol=1e-9, rel=True):
    global n_checks
    n_checks += 1
    a, b = np.asarray(a, float), np.asarray(b, float)
    scale = max(1.0, np.abs(b).max()) if rel else 1.0
    assert np.abs(a - b).max() <= tol * scale, (a, b)


def true(c):
    global n_checks
    n_checks += 1
    assert c


# ---- (1) 四面体の面積（三角形の外積で直接）と反例 ----
for _ in range(50):
    n = rng.normal(size=3)
    n /= np.linalg.norm(n)
    ell = 0.3
    V = [np.eye(3)[j] * ell / n[j] for j in range(3)]  # 頂点（x=0）
    area = lambda a, b, c: 0.5 * np.linalg.norm(np.cross(b - a, c - a))
    A = area(*V)
    for j in range(3):
        k, m = [i for i in range(3) if i != j]
        close(area(np.zeros(3), V[k], V[m]), abs(n[j]) * A)
n = np.ones(3) / np.sqrt(3)
total = n[0] ** 3 - sum(abs(n[j]) * np.sign(n[j]) ** 3 * (j == 0) for j in range(3))  # 面の力/A の e1 成分
close(total, n[0] ** 3 - n[0])
true(abs(total) > 0.1)
# 円柱（軸は任意）の側面の積分が 0
phi = np.linspace(0, 2 * np.pi, 400, endpoint=False)
for _ in range(10):
    R = Rotation.random(random_state=rng).as_matrix()
    nus = np.outer(np.cos(phi), R[:, 0]) + np.outer(np.sin(phi), R[:, 1])
    close((nus[:, 0] ** 3).mean(), 0.0, 1e-12)


# ---- (4) 不変テンソルの空間の次元（無限小回転の零空間） ----
def generator(k):
    J = np.zeros((3, 3))
    i, j = [a for a in range(3) if a != k]
    J[i, j], J[j, i] = -1, 1
    return J


def lie_matrix(rank):
    M = []
    for k in range(3):
        J = generator(k)
        L = np.zeros((3 ** rank, 3 ** rank))
        for pos in range(rank):
            op = np.eye(1)
            for q in range(rank):
                op = np.kron(op, J if q == pos else np.eye(3))
            L += op
        M.append(L)
    return np.vstack(M)


def nullity(M):
    return M.shape[1] - np.linalg.matrix_rank(M, 1e-8)


true(nullity(lie_matrix(2)) == 1)
true(nullity(lie_matrix(4)) == 3)
d = np.eye(3)
basis = [np.einsum("ij,kl->ijkl", d, d), np.einsum("ik,jl->ijkl", d, d), np.einsum("il,jk->ijkl", d, d)]
for B in basis:
    close(lie_matrix(4) @ B.ravel(), 0, 1e-12)
# 立方体の回転だけなら4次元
cubic = [Rotation.from_euler(a, 90, degrees=True).as_matrix().round() for a in "xyz"]
blocks = [np.kron(np.kron(Q, Q), np.kron(Q, Q)) - np.eye(81) for Q in cubic]
true(nullity(np.vstack(blocks)) == 4)
# 45度回転で delta_ijkl が壊れる（1111 成分が 1/2）
Q45 = Rotation.from_euler("z", 45, degrees=True).as_matrix()
close((Q45[0] ** 4).sum(), 0.5)
# 2次元では2次元分
J2 = np.array([[0.0, -1], [1, 0]])
true(nullity(np.kron(J2, np.eye(2)) + np.kron(np.eye(2), J2)) == 2)


# ---- (5) 散逸：対称な G の2次形式の固有値 ----
def tau_of(e, mu, lam):
    return 2 * mu * e + lam * np.trace(e) * np.eye(3)


sym_basis = []
for i in range(3):
    for j in range(i, 3):
        E = np.zeros((3, 3))
        E[i, j] = E[j, i] = 1
        sym_basis.append(E / np.linalg.norm(E))
mu, lam = 0.8, -0.3
zeta = lam + 2 * mu / 3
M = np.array([[np.sum(tau_of(a, mu, lam) * b) for b in sym_basis] for a in sym_basis])
close(np.sort(np.linalg.eigvalsh(M)), np.sort([2 * mu] * 5 + [3 * zeta]))
for _ in range(100):
    G = rng.normal(size=(3, 3))
    e = (G + G.T) / 2
    th = np.trace(e)
    ep = e - th / 3 * np.eye(3)
    tau = tau_of(e, mu, lam)
    close(np.sum(tau * e), 2 * mu * np.sum(ep * ep) + zeta * th ** 2)
    close(np.trace(tau), 3 * zeta * th)
    # beta != gamma なら剛体回転で tau != 0、対称でない
    W = (G - G.T) / 2
    t2 = 1.0 * W + 0.3 * W.T
    true(np.abs(t2).max() > 0 and np.abs(t2 - t2.T).max() > 0)
    # 非線形 tau = e^2 は回転と両立し、線形でない
    Q = Rotation.random(random_state=rng).as_matrix()
    close((Q @ e @ Q.T) @ (Q @ e @ Q.T), Q @ e @ e @ Q.T)
    close((2 * e) @ (2 * e), 4 * e @ e)


def grad(u, x, h=1e-5):
    return np.array([(u(x + h * v) - u(x - h * v)) / (2 * h) for v in np.eye(3)]).T


# ---- (6) ずり・膨張・回転（速度場の数値微分から） ----
x0 = np.array([0.3, -0.2, 0.5])
for u, expect in [(lambda x: np.array([2.0 * x[1], 0, 0]), None), (lambda x: 0.6 / 3 * x, "exp"),
                  (lambda x: np.cross([1.0, -2.0, 0.5], x), "rot")]:
    G = grad(u, x0)
    e = (G + G.T) / 2
    tau = tau_of(e, mu, lam)
    if expect is None:
        close(tau, [[0, 2 * mu, 0], [2 * mu, 0, 0], [0, 0, 0]], 1e-8)
        close(np.sum(tau * e), mu * 4.0, 1e-8)
    elif expect == "exp":
        close(tau, zeta * 0.6 * np.eye(3), 1e-8)
    else:
        close(tau, 0, 1e-8)

# 膜：境界値問題を差分で解く
rho, mu_w, mu_h, rho_h, g, al, h = 1000.0, 1.0e-3, 10.0, 1400.0, 9.8, np.pi / 6, 1.0e-4


def film(rho, mu, N=2000):
    dy = h / N
    A = np.zeros((N + 1, N + 1))
    b = np.full(N + 1, -rho * g * np.sin(al) / mu * dy ** 2)
    A[0, 0], b[0] = 1, 0
    for i in range(1, N):
        A[i, i - 1:i + 2] = 1, -2, 1
    A[N, N - 1], A[N, N] = 2, -2  # u'(h)=0 の鏡像点
    return np.linspace(0, h, N + 1), np.linalg.solve(A, b)


y, uw = film(rho, mu_w)
_, uh = film(rho_h, mu_h)
close(uw, rho * g * np.sin(al) / mu_w * (h * y - y ** 2 / 2), 1e-8, rel=False)
close(uw[-1], 2.45e-2, 1e-6)
close(uh[-1], 3.43e-6, 2e-3 * 3.43e-6, rel=False)
true(7100 < uw[-1] / uh[-1] < 7200)
close(uh[-1] * 3600, 0.012, 5e-4, rel=False)
q = np.trapz(uw, y)
close(q / (rho * g * np.sin(al) * h ** 3 / (3 * mu_w)), 1, 1e-6)
close(rho * g * np.sin(al) * h / mu_w, 490)
close(mu_w * 490, 0.49)
true(abs(uw[-1] * h / (mu_w / rho) - 2.45) < 1e-3)

# ---- (7) 次元の値と拡散方程式 ----
close(889.7351e-6 / 998, 8.915e-7, 2e-10, rel=False)
nu, U = 1.0e-6, 1.0
N, L = 600, 12.0
z = np.linspace(0, L, N + 1)
dz = L / N


def rhs(t, w):
    full = np.concatenate([[1.0], w, [0.0]])
    return (full[2:] - 2 * full[1:-1] + full[:-2]) / dz ** 2


sol = solve_ivp(rhs, (0, 1.0), np.zeros(N - 1), method="BDF", rtol=1e-9, atol=1e-11)
close(sol.y[:, -1], 2 * (1 - norm.cdf(z[1:-1] / np.sqrt(2.0))), 2e-4, rel=False)
close(erfc(z / 2), 2 * (1 - norm.cdf(z / np.sqrt(2))), 1e-12)
# 図の点（y は mm、nu=1e-6）。本文の座標を読み取って厳密値と比べる
tex = (pathlib.Path(__file__).resolve().parent.parent / "parts" / "ch03.tex").read_text(encoding="utf-8")
curves = re.findall(r"\\addplot\[[^\]]*\] coordinates \{([^}]*)\}", tex)
true(len(curves) == 3)
for body, t in zip(curves, (1, 10, 100)):
    for uu, ymm in re.findall(r"\(([\d.]+),([\d.]+)\)", body):
        close(erfc(float(ymm) * 1e-3 / (2 * np.sqrt(nu * t))), float(uu), 1e-3, rel=False)

# 局所エントロピー生成の式（記号計算）。密度は連続の式をみたすように時間微分を置き換える
X = sp.symbols("x y z")
tm = sp.symbols("t")
rho_, T_ = [sp.Function(n)(*X, tm) for n in ("rho", "T")]
u_ = [sp.Function(f"u{i}")(*X, tm) for i in range(3)]
q_ = [sp.Function(f"q{i}")(*X, tm) for i in range(3)]
th_ = sum(u_[i].diff(X[i]) for i in range(3))
D = lambda f: f.diff(tm) + sum(u_[i] * f.diff(X[i]) for i in range(3))
cont = {rho_.diff(tm): -sum((rho_ * u_[i]).diff(X[i]) for i in range(3))}
true(sp.simplify(D(1 / rho_).subs(cont).doit() - th_ / rho_) == 0)
phi_ = sp.Symbol("phi")  # tau:e
lhs = (phi_ - sum(q_[i].diff(X[i]) for i in range(3))) / T_
rhs_ = (-sum((q_[i] / T_).diff(X[i]) for i in range(3)) + phi_ / T_
        - sum(q_[i] * T_.diff(X[i]) for i in range(3)) / T_ ** 2)
true(sp.simplify(lhs - rhs_) == 0)

# 水の粘性率の表の値（IAPWS 2008、臨界点近くの補正を除く式）
# 係数 H0・H1 は IAPWS R12-08 の表1・表2、2つの値は表4。iapws.org の原文で照合（2027-01-01）
H0 = [1.67752, 2.20462, 0.6366564, -0.241605]
H1 = {(0, 0): 0.520094, (1, 0): 0.0850895, (2, 0): -1.08374, (3, 0): -0.289555, (0, 1): 0.222531,
      (1, 1): 0.999115, (2, 1): 1.88797, (3, 1): 1.26613, (5, 1): 0.120573, (0, 2): -0.281378,
      (1, 2): -0.906851, (2, 2): -0.772479, (3, 2): -0.489837, (4, 2): -0.257040, (0, 3): 0.161913,
      (1, 3): 0.257399, (0, 4): -0.0325372, (3, 4): 0.0698452, (4, 5): 0.00872102, (3, 6): -0.00435673,
      (5, 6): -0.000593264}
for Tk, rw, val in [(298.15, 998.0, 889.7351), (373.15, 1000.0, 307.883622)]:
    tr_, d_ = Tk / 647.096, rw / 322.0
    m0 = 100 * tr_ ** 0.5 / sum(h_ / tr_ ** i for i, h_ in enumerate(H0))
    m1 = np.exp(d_ * sum(v * (1 / tr_ - 1) ** i * (d_ - 1) ** j for (i, j), v in H1.items()))
    close(m0 * m1, val, 1e-6)

# ---- 演習 ----
gd = 0.50 / 2.0e-3  # A1
close([0.10 * gd * 0.20, 0.10 * gd * 0.20 * 0.50, 0.10 * gd ** 2, 0.10 * gd ** 2 * 0.20 * 2.0e-3], [5, 2.5, 6250, 2.5])
G = grad(lambda x: np.array([4 * x[0] + 6 * x[1], -2 * x[1], 0.0]), x0)  # A2
e = (G + G.T) / 2
tau = tau_of(e, 3e-3, 2e-3)
close(tau, [[0.028, 0.018, 0], [0.018, -0.008, 0], [0, 0, 0.004]], 1e-9, rel=False)
close(np.sum(tau * e), 0.236, 1e-9, rel=False)
close(1.0e5 - np.trace(tau) / 3, 99999.992, 1e-7, rel=False)
z75 = norm.ppf(0.75)  # A3
close(z75, 0.6745, 5e-5, rel=False)
up67, up68 = round(norm.sf(0.67), 4), round(norm.sf(0.68), 4)  # 付表の4桁の値と直線補間
close([up67, up68], [0.2514, 0.2483], 1e-12, rel=False)
close(0.67 + 0.01 * (up67 - 0.25) / (up67 - up68), 0.6745, 5e-5, rel=False)
close(0.005 ** 2 / (2 * 1e-6 * z75 ** 2), 27.48, 0.02, rel=False)
close(0.005 ** 2 / (2 * 7e-3 * z75 ** 2), 3.93e-3, 1e-5, rel=False)
# B1（2層：界面条件を連立）
h1 = h2 = 1e-3
slope1, slope2 = 0.30 / h1, 0.10 / h2
mu2 = 0.10 * slope1 / slope2
close(mu2, 0.30)
close(0.10 * slope1 * 0.40, 12.0)
close(0.10 * slope1 ** 2 * h1 + mu2 * slope2 ** 2 * h2, 12.0)
# B2（べき乗則：運動量の釣り合いを数値積分）
for m in (0.5, 1.0, 2.0):
    K, F, H = 1.7, 3.0, 0.8
    s = solve_ivp(lambda y, u: [(F * max(H - y, 0) / K) ** (1 / m)], (0, H), [0.0], rtol=1e-11, atol=1e-13)
    close(s.y[0, -1], (F / K) ** (1 / m) * m / (m + 1) * H ** ((m + 1) / m), 1e-6)


# C1（泡：速度の数値微分から）
R, Rd, muc = 1.3, 0.4, 0.9
a = R ** 2 * Rd
u = lambda x: a * x / np.linalg.norm(x) ** 3
e_of = lambda x: (grad(u, x) + grad(u, x).T) / 2
for _ in range(5):
    v = rng.normal(size=3)
    x = v / np.linalg.norm(v) * 2.0
    ee = e_of(x)
    close(np.trace(ee), 0, 1e-8, rel=False)
    close(np.sum(ee * ee), 6 * a ** 2 / 2.0 ** 6, 1e-7, rel=False)
    div = sum((2 * muc * (e_of(x + 1e-3 * v_) - e_of(x - 1e-3 * v_)) / 2e-3)[:, j] for j, v_ in enumerate(np.eye(3)))
    close(div, 0, 1e-4, rel=False)
    nn = x / 2.0
    close(nn @ e_of(x) @ nn, -2 * a / 2.0 ** 3, 1e-8, rel=False)
diss = quad(lambda r: 2 * muc * 6 * a ** 2 / r ** 6 * 4 * np.pi * r ** 2, R, np.inf)[0]
close(diss, 16 * np.pi * muc * R * Rd ** 2)
close(4 * np.pi * R ** 2 * Rd * 4 * muc * Rd / R, diss)

# D1
for _ in range(20):
    a1, a2, s_ = rng.normal(size=3)
    e = np.diag([s_, s_, -2 * s_])
    close(np.sum((a1 * e + a2 * e @ e) * e), 6 * s_ ** 2 * (a1 - a2 * s_))
e = np.array([[0, 0.5, 0], [0.5, 0, 0], [0, 0, 0]]) * 2.0
t = 0.7 * e + 0.9 * e @ e
close([t[0, 0] - t[1, 1], t[1, 1] - t[2, 2]], [0, 0.9 * 4 / 4])

print(f"check_ch03: {n_checks} 件すべて一致")
