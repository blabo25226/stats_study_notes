"""第2章の本文と解答の数値・恒等式・有限の反例の確認。不一致なら非0で終わる。"""
import sys

import numpy as np
import sympy as sp
from scipy.integrate import quad, solve_ivp
from scipy.linalg import expm, solve_continuous_lyapunov

FAIL = []


def check(name, cond):
    if not cond:
        FAIL.append(name)


def close(a, b, rel=1e-8, abs_=1e-12):
    return bool(np.all(np.abs(np.asarray(a) - np.asarray(b)) <= rel * np.abs(np.asarray(b)) + abs_))


# ---- 熱浴の模型: N=3 の力学を解き、記憶つき方程式と一致するか ----
m, mj, w, c = 1.3, np.array([0.7, 1.1, 0.5]), np.array([1.0, 2.3, 3.7]), np.array([0.6, 1.5, 2.0])
q0, pj0, x0, v0 = np.array([0.4, -0.2, 0.1]), np.array([0.3, 0.5, -0.4]), 0.8, -0.3


def rhs(t, y):
    x, v = y[0], y[1]
    q, p = y[2:5], y[5:8]
    z = q - c * x / (mj * w**2)
    return np.concatenate([[v, (-x**3 + np.sum(c * z)) / m], p / mj, -mj * w**2 * z])


ts = np.linspace(0, 4, 40001)
sol = solve_ivp(rhs, (0, 4), np.concatenate([[x0, v0], q0, pj0]), t_eval=ts, rtol=1e-11, atol=1e-12)
x, v = sol.y[0], sol.y[1]
for k in [5000, 20000, 40000]:
    t = ts[k]
    gam = np.sum((c**2 / (mj * w**2))[:, None] * np.cos(w[:, None] * (t - ts[:k + 1])), axis=0)
    mem = np.trapz(gam * v[:k + 1], ts[:k + 1])
    xi = np.sum(c * ((q0 - c * x0 / (mj * w**2)) * np.cos(w * t) + pj0 / (mj * w) * np.sin(w * t)))
    lhs = rhs(t, sol.y[:, k])[1] * m
    check(f"GLE t={t}", abs(lhs - (-x[k]**3 - mem + xi)) < 1e-5)

# ---- L* pi_T の恒等式 ----
X, V = sp.symbols("x v", real=True)
M, G, B, S = sp.symbols("m gamma beta sigma", positive=True)
U = sp.Function("U")(X)
p = sp.exp(-B * (M * V**2 / 2 + U))
Lstar = -sp.diff(V * p, X) + sp.diff((G * V + sp.diff(U, X)) / M * p, V) + S**2 / (2 * M**2) * sp.diff(p, V, 2)
target = (B * S**2 - 2 * G) / (2 * M) * (B * M * V**2 - 1) * p
check("Lstar", sp.simplify((Lstar - target) / p) == 0)

# ---- 速度の相関・平均二乗変位（線形系の共分散と照合） ----
tau, kTm, D = 1.0, 1.0, 1.0
for s0 in [0.0, 1.0, 2.5]:
    # 状態 (X, V), X0 = 0
    A = np.array([[0, 1], [0, -1.0]])
    Q = np.array([[0, 0], [0, 2.0]])

    def f(t, y):
        S_ = y.reshape(2, 2)
        return (A @ S_ + S_ @ A.T + Q).ravel()

    for t in [0.1, 1.0, 10.0]:
        S_ = solve_ivp(f, (0, t), np.array([0, 0, 0, s0]), rtol=1e-11, atol=1e-13).y[:, -1].reshape(2, 2)
        u = t
        msd = s0 * (1 - np.exp(-u))**2 + 2 * (u - 2 * (1 - np.exp(-u)) + 0.5 * (1 - np.exp(-2 * u)))
        check(f"msdgen s0={s0} t={t}", close(S_[0, 0], msd, 1e-7))
        check(f"varV s0={s0} t={t}", close(S_[1, 1], s0 * np.exp(-2 * u) + 1 - np.exp(-2 * u), 1e-7))
# 例の値
h = lambda u: u - 1 + np.exp(-u)
check("h values", [f"{h(0.1):.5f}", f"{h(1):.3f}", f"{h(10):.2f}"] == ["0.00484", "0.368", "9.00"])
check("short diff 3%", 0.025 < 0.005 / h(0.1) - 1 < 0.04)
check("long diff 10%", abs(1 - h(10) / 10 - 0.10) < 0.002)
# B1 の定数
for r in [0, 0.5, 1, 3]:
    u = 40.0
    msd = r * (1 - np.exp(-u))**2 + 2 * (u - 2 * (1 - np.exp(-u)) + 0.5 * (1 - np.exp(-2 * u)))
    check("B1", close(msd, 2 * u - (3 - r), 1e-10))

# ---- 反例: 先の揺れを知って初速を選ぶ (cex:02-future)。tau_p = k_BT/m = 1、sigma/m = sqrt 2 ----
for t1 in [0.3, 1.0, 2.0]:
    s0 = 2 * quad(lambda r: np.exp(2 * r), 0, t1)[0]
    check("future s0", close(s0, np.exp(2 * t1) - 1))
    check("future rhs", close(s0 * np.exp(-2 * t1) + 1 - np.exp(-2 * t1), 2 * (1 - np.exp(-2 * t1))))

# ---- 反例: 大きい初速 (cex:02-kick)。gamma=kappa=1、m=eps。平均の差が b e^{-t} へ向かう ----
b = 0.7
for t in [0.3, 1.0, 3.0]:
    err = []
    for eps in [1e-2, 1e-3, 1e-4]:
        x_mean = expm(np.array([[0, 1], [-1 / eps, -1 / eps]]) * t) @ np.array([0, b / eps])
        err.append(abs(x_mean[0] - b * np.exp(-t)))
    check("kick limit", err[0] > err[1] > err[2] and err[2] < 1e-3)

# ---- 反例: gamma=0 の雑音の共分散 (cex:02-gamma0) ----
for t in [10.0, 100.0, 1000.0]:
    Ct = np.array([[quad(lambda r: np.sin(r)**2, 0, t, limit=2000)[0], quad(lambda r: np.sin(r) * np.cos(r), 0, t, limit=2000)[0]],
                   [0, quad(lambda r: np.cos(r)**2, 0, t, limit=2000)[0]]])
    Ct[1, 0] = Ct[0, 1]
    check("gamma0 eig", np.linalg.eigvalsh(Ct)[0] >= t / 2 - 0.6)

# ---- 解答 B4(2): 実根・重根の相関は正で減る ----
ts_ = np.linspace(0, 40, 4001)
for l1, l2 in [(-0.2, -3.0), (-1.0, -1.1)]:
    cc = (l1 * np.exp(l2 * ts_) - l2 * np.exp(l1 * ts_)) / (l1 - l2)
    check("B4 positive", bool(np.all(cc > 0) and np.all(np.diff(cc) <= 1e-15) and abs(cc[0] - 1) < 1e-12))

# ---- 解答 C2(3): a < e^{-q} ----
qs = np.linspace(0.01, 20, 2000)
check("C2 a<exp", bool(np.all((1 - qs / 2) / (1 + qs / 2) < np.exp(-qs))))

# ---- 過減衰の誤差（ばね、定常）: 厳密な共分散で 16 eps kT/kappa 以下 ----
ratios = []
for eps in [1e-3, 1e-2, 0.1, 1.0, 10.0]:
    # 無次元: gamma=kappa=kT=1, m=eps。状態 (X, V, Y)
    A = np.array([[0, 1, 0], [-1 / eps, -1 / eps, 0], [0, 0, -1.0]])
    b = np.array([0, np.sqrt(2) / eps, np.sqrt(2)])
    Q = np.outer(b, b)
    S0 = np.array([[1, 0, 1], [0, 1 / eps, 0], [1, 0, 1.0]])
    Sinf = solve_continuous_lyapunov(A, -Q)
    d = np.array([1, 0, -1.0])
    worst = 0
    for t in np.concatenate([np.linspace(0, 20 * eps, 100), np.linspace(0, 30, 600)]):
        E = expm(A * t)
        err = d @ (Sinf + E @ (S0 - Sinf) @ E.T) @ d
        worst = max(worst, err)
    check(f"od bound eps={eps}", worst <= 16 * eps)
    ratios.append(worst / eps)
print("max E(X-Y)^2/(eps kT/kappa):", [round(float(r), 3) for r in ratios])
check("od error about eps", max(ratios) < 2.5)

# ---- ばねの相関 phi と3つの型、定常共分散 ----
for zeta in [0.2, 1.0, 3.0]:
    A = np.array([[0, 1], [-1, -2 * zeta]])
    for t in [0.3, 2.0, 7.0]:
        E = expm(A * t)
        if zeta < 1:
            wd = np.sqrt(1 - zeta**2)
            phi = np.exp(-zeta * t) * (np.cos(wd * t) + zeta / wd * np.sin(wd * t))
        elif zeta == 1:
            phi = (1 + t) * np.exp(-t)
        else:
            lf, ls = zeta + np.sqrt(zeta**2 - 1), zeta - np.sqrt(zeta**2 - 1)
            phi = (lf * np.exp(-ls * t) - ls * np.exp(-lf * t)) / (lf - ls)
        check("phi", close(E[0, 0], phi, 1e-8))
        check("phi cross", close(E[0, 1], -E[1, 0], 1e-8))
    Sig = solve_continuous_lyapunov(A, -np.diag([0, 4 * zeta]))
    check("Sigma", close(Sig, np.eye(2), 1e-10, 1e-10))
check("fig coefficients", close([3 + np.sqrt(8), 3 - np.sqrt(8)], [5.8284, 0.17157], 1e-4)
      and close((3 + np.sqrt(8)) / (2 * np.sqrt(8)), 1.0303, 1e-4))
check("fig zeta=.2", close(np.sqrt(1 - 0.04), 0.9798, 1e-4) and close(0.2 / np.sqrt(0.96), 0.2041, 1e-3))

# ---- 水中の球の数値 ----
kB, T = 1.381e-23, 300.0
kT = kB * T
gam, mass = 9.42e-9, 5.24e-16
tp = mass / gam
check("noise power", close(kT / tp, 7.4e-14, 0.01))
eps = mass * 1e-5 / gam**2
check("eps trap", close(eps, 5.9e-5, 0.01) and close(4 * np.sqrt(eps), 0.031, 0.02))
check("zeta trap", close(gam / (2 * np.sqrt(mass * 1e-5)), 65, 0.01))
check("width", close(np.sqrt(kT / 1e-5), 20e-9, 0.03) and close(gam / 1e-5, 0.94e-3, 0.01))
check("air zeta", close(1 / (2 * 2.0e4 * 48.5e-6), 0.52, 0.01))

# ---- EM の定常分散 ----
for q in [0.1, 0.5, 1.5, 1.99]:
    a = 1 - q
    check("em var", close(2 * q / (1 - a * a), 1 / (1 - q / 2)))
check("em 5.3%", close(1 / (1 - 0.05) - 1, 0.053, 0.01))
for q in [0.3, 1.0, 1.5]:
    for al in [0, 0.3, 0.5, 1.0]:
        a, b2 = (1 - (1 - al) * q) / (1 + al * q), 2 * q / (1 + al * q)**2
        if abs(a) < 1:
            check("theta scheme", close(b2 / (1 - a * a), 1 / (1 - q * (1 - 2 * al) / 2)))

# ---- 記憶 ----
gm, tc, mm, kt = 1.0, 0.8, 1.2, 1.0
A = np.array([[0, 1 / mm], [-gm / tc, -1 / tc]])
Sig = np.diag([kt / mm, gm * kt / tc])
Q = np.diag([0, 2 * gm * kt / tc**2])
check("memory Lyapunov", close(A @ Sig + Sig @ A.T + Q, np.zeros((2, 2)), abs_=1e-12))
check("memory integral", close(quad(lambda t: (expm(A * t) @ Sig)[0, 0], 0, 80, limit=400)[0], kt / gm, 1e-6))
tp = mm / gm
A2 = np.array([[-1 / tp, 1 / mm], [0, -1 / tc]])
S2 = solve_continuous_lyapunov(A2, -Q)
check("no memory friction", close(S2[0, 0], kt / mm * tp / (tp + tc)))
for t in [0.5, 2.0]:
    g = 2 * gm / np.pi * quad(lambda om: 1 / (1 + om**2 * tc**2), 0, np.inf, weight="cos", wvar=t)[0]
    check("Lorentz", close(g, gm / tc * np.exp(-t / tc), 1e-6))

# ---- d 次元の条件（反対称な摩擦を含む） ----
G_ = np.array([[1.0, 0.7], [-0.7, 2.0]])
m_, kt_ = 1.5, 0.9
a_ = kt_ * (G_ + G_.T)
S_ = solve_continuous_lyapunov(-G_ / m_, -a_ / m_**2)
check("C1", close(S_, kt_ / m_ * np.eye(2), 1e-10, 1e-12))

# ---- 解答の数値 ----
kT = 1.381e-23 * 300
s2 = 2 * 9.42e-9 * kT
check("A1 sigma", close(np.sqrt(s2), 8.84e-15, 2e-3))
check("A1 impulse", close(np.sqrt(s2 * 1e-3), 2.79e-16, 2e-3))
check("A1 ratio", close(np.sqrt(s2 * 1e-3) / np.sqrt(5.24e-16 * kT), 190, 0.01))
check("A2", close(48.5 * 0.693, 33.6, 2e-3) and close((4.22e-4)**2 * 4.85e-5, 8.64e-12, 2e-3))
check("A3", close(0.02 / 1.01, 0.0198, 2e-3) and close(0.0198 / 1.06e3, 1.87e-5, 3e-3))
check("A4", close(kT / 4e-16, 1.04e-5, 0.01) and close(9.42e-9 / 1.04e-5, 9.1e-4, 0.01))
w0t = 4 * np.pi / (3 * np.sqrt(3))
check("B3 zero", close(w0t, 2.42, 2e-3) and close(np.exp(-np.pi / np.sqrt(3)), 0.163, 3e-3))
check("B5", close(np.sqrt(1 - np.exp(-1)), 0.80, 0.01) and close(np.sqrt(5.6e-8), 2.4e-4, 0.02))
for q in [1e-2]:
    check("C2 corr q^3", abs((1 - q / 2) / (1 + q / 2) - np.exp(-q)) < q**3)

if FAIL:
    print("NG:", FAIL)
    sys.exit(1)
print("all checks passed")
