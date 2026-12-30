"""第12章の決定的な検算。不一致なら非0で終了する。"""
import math

import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.linalg import expm, null_space
from scipy.optimize import minimize

fails = []


def check(name, cond, info=""):
    print(("ok  " if cond else "NG  ") + name, info)
    if not cond:
        fails.append(name)


def close(a, b, tol):
    return abs(a - b) <= tol


# 本文の指数の値
check("exp(-1)", close(math.exp(-1), 0.3679, 1e-4))
check("exp(-10)", close(math.exp(-10), 4.540e-5, 1e-8))
check("exp(-5)", close(math.exp(-5), 6.74e-3, 1e-5))
check("exp(2)", close(math.exp(2), 7.39, 1e-2))


# --- 雑音の強さが場所で変わる場合 ---
D0 = 0.25


def b(x):
    return x - x**3


def logp_unnorm(x, q):
    if q == 0:
        return (x**2 / 2 - x**4 / 4) / D0
    return ((1 + q) / (2 * D0 * q**2) - 1) * np.log1p(q * x**2) - x**2 / (2 * D0 * q)


const = {0: 0.1864, 1: 0.3133, 3: 0.5054}
for q, c in const.items():
    Z = quad(lambda x: math.exp(logp_unnorm(x, q)), -np.inf, np.inf)[0]
    check(f"図の規格化定数 q={q}", close(1 / Z, c, 6e-4), 1 / Z)
    # 流れ J = b p - (D p)' が0（差分で確認）
    x = np.linspace(-2.5, 2.5, 2001)
    h = 1e-5
    Dp = lambda y: D0 * (1 + q * y**2) * np.exp(logp_unnorm(y, q))
    J = b(x) * np.exp(logp_unnorm(x, q)) - (Dp(x + h) - Dp(x - h)) / (2 * h)
    check(f"流れ0 q={q}", np.max(np.abs(J)) < 1e-6, np.max(np.abs(J)))
for q in [0.3, 1.0, 1.9, 2.0, 2.5, 3.0]:
    x = np.linspace(-2.5, 2.5, 500001)
    lp = logp_unnorm(x, q)
    idx = np.where((lp[1:-1] > lp[:-2]) & (lp[1:-1] > lp[2:]))[0] + 1
    peaks = x[idx]
    if 2 * D0 * q < 1:
        r = math.sqrt(1 - 2 * D0 * q)
        ok = len(peaks) == 2 and np.allclose(np.sort(peaks), [-r, r], atol=2e-4)
    else:
        ok = len(peaks) == 1 and abs(peaks[0]) < 2e-2
    check(f"峰の位置 q={q}", ok, peaks)
# q->0 の極限
x = np.linspace(-2, 2, 9)
diff = logp_unnorm(x, 1e-4) - logp_unnorm(x, 0)
check("q->0の極限", np.ptp(diff) < 5e-2, np.ptp(diff))
# alpha=1: ドリフト b+D' の峰は b=0
q = 3.0
x = np.linspace(-2.5, 2.5, 100001)
lp = np.concatenate([[0], np.cumsum((b(x[1:]) + b(x[:-1])) / 2 / (D0 * (1 + q * ((x[1:] + x[:-1]) / 2) ** 2)) * np.diff(x))])
idx = np.where((lp[1:-1] > lp[:-2]) & (lp[1:-1] > lp[2:]))[0] + 1
check("alpha=1の峰は±1", np.allclose(x[idx], [-1, 1], atol=1e-3), x[idx])
# 合成と分解の拡散近似の峰
ks, dm = 40.0, 2.0
x = np.linspace(1, 60, 590001)
D = (ks + dm * x) / 2
bb = ks - dm * x
lp = np.concatenate([[0], np.cumsum((bb[1:] / D[1:] + bb[:-1] / D[:-1]) / 2 * np.diff(x))]) - np.log(D)
check("拡散近似の峰 k/δ-1/2", close(x[np.argmax(lp)], ks / dm - 0.5, 1e-3), x[np.argmax(lp)])


# --- クラマース率（例題） ---
def U(x):
    return 10 * (x**2 - 1) ** 2


def inner(y):
    return quad(lambda z: math.exp(-(U(z) - 0)), -3, y, points=[-1] if y > -1 else None, limit=200)[0]


tau = quad(lambda y: math.exp(U(y)) * inner(y), -1, 1, limit=200)[0]
k_formula = 2 * math.sqrt(2) / math.pi * 10 * math.exp(-10)
print("  MFPT(-w→w) =", tau, " 1/k =", 1 / k_formula, " 比", tau * k_formula)
check("k=4.1e-4/h", close(k_formula, 4.1e-4, 5e-6), k_formula)
check("待ち時間約2400h", 2350 < 1 / k_formula < 2500, 1 / k_formula)
check("厳密な到達時間との比は1.1程度", 0.95 < tau * k_formula < 1.2, tau * k_formula)
U2 = lambda x: (U(x + 1e-4) - 2 * U(x) + U(x - 1e-4)) / 1e-8
check("U''(±w)=80, |U''(0)|=40", close(U2(1), 80, 1e-3) and close(U2(0), -40, 1e-3))


# --- 準ポテンシャル：作用を直接最小化 ---
def V_num(y, T=16.0, N=160):
    dt = T / N
    best = np.inf
    for k in range(3):
        s = np.linspace(0, 1, N + 1)[1:-1]
        x0 = -1 + (y + 1) * s ** (1 + 2 * k)

        def act(z):
            path = np.concatenate([[-1], z, [y]])
            mid = (path[1:] + path[:-1]) / 2
            r = np.diff(path) / dt - b(mid)
            g = np.zeros(N + 1)
            dr_dm = -(1 - 3 * mid**2)
            g[1:] += r * dt * (1 / dt + dr_dm / 2)
            g[:-1] += r * dt * (-1 / dt + dr_dm / 2)
            return 0.5 * np.sum(r**2) * dt, g[1:-1]

        res = minimize(act, x0, jac=True, method="L-BFGS-B", options={"maxiter": 20000, "ftol": 1e-12, "gtol": 1e-8})
        best = min(best, res.fun)
    return best


Uq = lambda x: x**4 / 4 - x**2 / 2
for y, th in [(-0.5, 2 * (Uq(-0.5) - Uq(-1))), (0.5, 0.5), (1.0, 0.5), (1.4, 0.5 + 2 * (Uq(1.4) - Uq(1)))]:
    v = V_num(y)
    check(f"準ポテンシャル V(-1,{y})", close(v, th, 0.02), (v, th))

# --- 回る流れ ---
theta, om, D = 0.7, 2.0, 0.3
R = np.array([[0, -1], [1, 0]])
A = -theta * (np.eye(2) - om * R)
S = D / theta * np.eye(2)
check("リャプノフ方程式", np.allclose(A @ S + S @ A.T + 2 * D * np.eye(2), 0))
s = 0.9
rot = np.array([[math.cos(om * theta * s), -math.sin(om * theta * s)], [math.sin(om * theta * s), math.cos(om * theta * s)]])
check("時間相関の式", np.allclose(expm(A * s) @ S, D / theta * math.exp(-theta * s) * rot))
rng = np.random.default_rng(1)
x = rng.normal(size=(5, 2))
p = lambda z: np.exp(-theta * np.sum(z**2, -1) / (2 * D))
J = lambda z: (z @ A.T) * p(z)[..., None] - D * np.stack([(p(z + e) - p(z - e)) / 2e-5 for e in np.eye(2) * 1e-5], -1)
check("J=ωθ(Rx)p", np.allclose(J(x), om * theta * (x @ R.T) * p(x)[:, None], atol=1e-8))
# V=θ|x|^2 の直交分解
grad = 2 * theta * x
ell = x @ A.T + 0.5 * grad
check("直交分解 l=ωθRx, l・∇V=0", np.allclose(ell, om * theta * x @ R.T) and np.allclose(np.sum(ell * grad, 1), 0))

# 演習B2
th = math.log(2) / 2
om2 = (math.pi / 4) / th
check("B2 θ, ω", close(th, 0.3466, 1e-4) and close(om2, 2.27, 5e-3), (th, om2))
Ab = -th * (np.eye(2) - om2 * R)
M = expm(Ab * 2)
check("B2 相関の条件", close(M[0, 0], 0, 1e-12) and close(M[1, 0], 0.5, 1e-12), M)

# --- 輪の模型 ---
for kp, km in [(3.0, 1.0), (1.0, 1.0), (0.5, 4.0)]:
    Q = np.zeros((3, 3))
    for i in range(3):
        Q[i, (i + 1) % 3] += kp
        Q[i, (i - 1) % 3] += km
    np.fill_diagonal(Q, -Q.sum(1))
    pi = null_space(Q.T)[:, 0]
    pi /= pi.sum()
    ep = 0.5 * sum((pi[i] * Q[i, j] - pi[j] * Q[j, i]) * math.log(pi[i] * Q[i, j] / (pi[j] * Q[j, i]))
                   for i in range(3) for j in range(3) if i != j)
    check(f"輪 {kp},{km}", np.allclose(pi, 1 / 3) and close(ep, (kp - km) * math.log(kp / km), 1e-12), ep)


# --- 増える細胞 ---
def frac(kab, kba, ga, gb):
    Mx = np.array([[ga - kab, kba], [kab, gb - kba]])
    w, v = np.linalg.eig(Mx)
    i = np.argmax(w.real)
    u = v[:, i].real
    return u[0] / u.sum(), w[i].real


f, lam = frac(1, 1, 1.5, 0.5)
check("例題 f=(√5-1)/2", close(f, (5**0.5 - 1) / 2, 1e-12), f)
check("推定される比1.62", close(f / (1 - f), 1.62, 5e-3))
for f0 in [0.01, 0.99]:
    sol = solve_ivp(lambda t, y: 1 * (1 - y) - 1 * y + 1.0 * y * (1 - y), (0, 30), [f0], rtol=1e-10)
    check(f"初期値{f0}からの収束", close(sol.y[0, -1], f, 1e-5))
check("g_A=g_Bなら定常分布", close(frac(0.3, 0.7, 2, 2)[0], 0.7, 1e-12))
f, lam = frac(0.5, 0.5, 1.2, 0.2)
check("B1", close(f, 1 / 2**0.5, 1e-12) and close(lam, 0.907, 5e-4) and close(f / (1 - f), 2.41, 5e-3), (f, lam))

# 余分の揺れ（演習A1）: 定常密度 exp(-U/(k(T+Tx)))
check("A1(2)", close(math.exp(-10 / 2), 6.74e-3, 1e-5))

# 演習A2: 輪 k+=3, k-=1
check("A2 Sigma/kB", close(2 * math.log(3), 2.197, 5e-4) and close(3 * math.log(3), 3.296, 5e-4))
check("A2 周回数×熱", close((3 - 1) / 3 * 3 * math.log(3), 2 * math.log(3), 1e-12))
# 演習A3: 準ポテンシャル
for y, th in [(-1.5, 25 / 32), (-0.5, 9 / 32), (0.5, 0.5), (2.0, 5.0)]:
    closed = 2 * (Uq(y) - Uq(-1)) if y <= 0 else (0.5 if y <= 1 else 0.5 + 2 * (Uq(y) - Uq(1)))
    check(f"A3 V({y})", close(closed, th, 1e-12), closed)
check("A3 x<0 の作用最小化", close(V_num(-1.5), 25 / 32, 0.02))
# 演習C1(3): 停留点の集合が {0,±1} になるのは alpha=1 だけ
for alpha in [-3.0, -1.5, 0.0, 1.0, 2.0]:
    s2 = 1 + 2 * 0.25 * 1.0 * (alpha - 1)
    pts = [0.0] if s2 <= 0 else [-math.sqrt(s2), 0.0, math.sqrt(s2)]
    check(f"C1(3) alpha={alpha}", (len(pts) == 3 and close(pts[2], 1, 1e-12)) == (alpha == 1.0), pts)
# 演習D1(1): 非定常な出発では流れがなくても反対称成分が0でない
Ag = np.diag([1.0, 2.0])
C0 = np.array([[1.0, 0.5], [0.5, 1.0]])
M = expm(-0.7 * Ag) @ C0
check("D1 反対称成分", close(M[1, 0] - M[0, 1], (math.exp(-1.4) - math.exp(-0.7)) / 2, 1e-12) and M[1, 0] - M[0, 1] < -0.12, M[1, 0] - M[0, 1])
# 反例12.1: omega と omega+2π/(θs) は同じ相関
Rm = np.array([[0.0, -1.0], [1.0, 0.0]])
corr = lambda om: expm(-(np.eye(2) - om * Rm) * 1.0)
check("相関の周期性", np.allclose(corr(1.0), corr(1.0 - 2 * math.pi)))

if fails:
    raise SystemExit(f"NG: {fails}")
print("すべて一致")
