"""第1章の本文と解答の数値・有限の反例・恒等式の確かめ。不一致なら非0で終了する。
式を写すだけにしないため、環の模型は全列挙と逐次の時間発展、ブラウン運動は共分散の行列、
力学は数値積分、跳躍は行列指数関数で別に計算する。"""
import itertools
import math
import sys

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import expm

fails = []


def check(name, cond):
    print(("ok  " if cond else "NG  ") + name)
    if not cond:
        fails.append(name)


def near(a, b, rel=1e-2):
    return abs(a - b) <= rel * abs(b)


# ---------- 数値 ----------
kB, T, mu_w, rho = 1.381e-23, 300.0, 1.0e-3, 1.0e3
for r, tau, rr in [(0.5e-6, 5.6e-8, 0.57), (5.0e-6, 5.6e-6, 5.7e2)]:
    gam = 6 * math.pi * mu_w * r
    m = 4 / 3 * math.pi * r**3 * rho
    D = kB * T / gam
    check(f"tau_p r={r}", near(m / gam, tau) and near(r**2 / D, rr))
check("D 0.5um", near(kB * T / (6 * math.pi * mu_w * 0.5e-6), 4.4e-13))
check("ink 1um,1cm", near((1e-6) ** 2 / (2 * 5e-10), 1e-3) and near(1e-4 / 1e-9, 1e5) and near(1e5 / 3600, 28))
d, mN, p = 3.7e-10, 4.65e-26, 1.0e5
n = p / (kB * T)
vbar = math.sqrt(8 * kB * T / (math.pi * mN))
nu = math.sqrt(2) * math.pi * d * d * n * vbar
check("collision n, vbar, nu", near(n, 2.41e25) and near(vbar, 476) and near(nu, 7.0e9))
check("mean free path", near(vbar / nu, 6.8e-8) and near(vbar / nu / d, 184, 0.02))
check("durations", near(d / vbar, 7.8e-13, 0.02) and near(1 / nu, 1.43e-10))
# 相対速度の平均が sqrt2 倍：ガウス求積で |v| の平均を分散1と2で比べる
x, w = np.polynomial.hermite_e.hermegauss(60)
w = w / w.sum()


def mean_speed(var):
    s = math.sqrt(var)
    r = np.linspace(0, 12 * s, 20001)
    f = 4 * math.pi * r**2 * np.exp(-r**2 / (2 * var)) / (2 * math.pi * var) ** 1.5
    return np.trapz(r * f, r)


check("sqrt2 relative speed", near(mean_speed(2) / mean_speed(1), math.sqrt(2), 1e-6))
nu4 = 1.414 * 3.14 * (2.0e-10) ** 2 * 2.4e25 * 1.25e3
check("A4", near(nu4, 5.3e9) and near(1.25e3 / nu4, 2.3e-7, 0.03))

# ---------- ブラウン運動の逆回し：共分散の行列を作って確かめる ----------
K, T_, Dv, v0 = 6, 3.0, 0.7, 1.3
dt = T_ / K
# 独立な (X0, dW_1..dW_K) の線形結合
var = np.diag([v0] + [dt] * K)
X = [np.r_[1.0, np.zeros(K)]]
for k in range(K):
    e = X[-1].copy()
    e[k + 1] += math.sqrt(2 * Dv)
    X.append(e)
fwd = np.array([X[s] - X[0] for s in range(K + 1)])
bwd = np.array([X[K - s] - X[K] for s in range(K + 1)])
check("reversed increments same covariance", np.allclose(fwd @ var @ fwd.T, bwd @ var @ bwd.T))
ok = True
for s in range(1, K + 1):
    c = X[K] @ var @ bwd[s]
    corr = c / math.sqrt((X[K] @ var @ X[K]) * (bwd[s] @ var @ bwd[s]))
    ok &= near(c, -2 * Dv * s * dt, 1e-9) and near(corr, -math.sqrt(2 * Dv * s * dt / (v0 + 2 * Dv * T_)), 1e-9)
    ok &= abs(X[0] @ var @ fwd[s]) < 1e-12
check("covariance with start state", ok)
check("example corr", near(-math.sqrt(1e-5 / 1.1e-5), -0.95) and near(-math.sqrt(1e-5 / 1.01e-3), -0.10))
# 反例：X0=-sqrt(2D)W_T
X2 = [np.r_[0.0, -math.sqrt(2 * Dv) * np.ones(K)]]
for k in range(K):
    e = X2[-1].copy()
    e[k + 1] += math.sqrt(2 * Dv)
    X2.append(e)
check("cex conditioned: X_T const", np.allclose(X2[K], 0))
check("cex conditioned: forward cov", all(near(X2[0] @ var @ (X2[s] - X2[0]), -2 * Dv * s * dt, 1e-9) for s in range(1, K + 1)))

# ---------- 時間反転：非調和な H を数値積分 ----------


def flow(z, t, rhs):
    sol = solve_ivp(rhs, (0, t), z, rtol=1e-11, atol=1e-12)
    return sol.y[:, -1]


rhs = lambda t, z: [z[1], -z[0] - z[0] ** 3]
th = lambda z: np.array([z[0], -z[1]])
z = np.array([0.8, 0.3])
check("time reversal anharmonic", np.allclose(th(flow(th(z), 2.7, rhs)), flow(z, -2.7, rhs), atol=1e-8))
a, m_ = 0.9, 2.0
rhs_a = lambda t, z: [(z[1] - a) / m_, 0.0]
diff = th(flow(th(z), 2.0, rhs_a)) - flow(z, -2.0, rhs_a)
check("cex (H2) offset 2at/m", near(abs(diff[0]), 2 * a * 2.0 / m_, 1e-8) and abs(diff[1]) < 1e-12)
# A3 摩擦
gm = 0.5
rhs_f = lambda t, z: [z[1], -gm * z[1]]
check("A3 friction breaks", not np.allclose(th(flow(th(z), 1.0, rhs_f)), flow(z, -1.0, rhs_f), atol=1e-3))
g_a = 9.8
rhs_g = lambda t, z: [z[1], -g_a]
check("A3 gravity reversible", np.allclose(th(flow(th(z), 1.3, rhs_g)), flow(z, -1.3, rhs_g), atol=1e-8))

# ---------- ロシュミットの反例：偏角（格子で面積比） ----------
M = 200000
theta = (np.arange(M) + 0.5) * 2 * math.pi / M
for t in (math.pi / 2, 1.0):
    after = np.mod(theta - t, 2 * math.pi)
    ratio = np.sum(after < theta) / np.sum(after > theta)
    check(f"cex odd ratio t={t:.2f}", near(ratio, (2 * math.pi - t) / t, 1e-3))
# 偶な G=q^2 では半々
pts = np.random.default_rng(1).uniform(-1, 1, (400000, 2))
pts = pts[(pts**2).sum(1) <= 1]
for t in (0.7, 2.1):
    q2 = pts[:, 0] * math.cos(t) + pts[:, 1] * math.sin(t)
    frac = np.mean(q2**2 < pts[:, 0] ** 2)
    check(f"even G half t={t}", abs(frac - 0.5) < 0.005)

# ---------- 環の模型：全列挙 ----------


def step(eta, eps):
    N = len(eta)
    return tuple(eps[(i - 1) % N] * eta[(i - 1) % N] for i in range(N))


def traj(eta0, eps, tmax):
    out = [eta0]
    for _ in range(tmax):
        out.append(step(out[-1], eps))
    return out


ok1 = ok2 = ok3 = ok4 = ok5 = True
for N in range(1, 8):
    for eps in itertools.product([1, -1], repeat=N):
        nm = eps.count(-1)
        g_hat = 1 - 2 * nm / N
        for eta0 in itertools.product([1, -1], repeat=N):
            tr = traj(eta0, eps, 2 * N + 1)
            ms = [sum(e) / N for e in tr]
            ok1 &= tr[N] == tuple((-1) ** nm * e for e in eta0) and tr[2 * N] == eta0
            for t in range(2 * N):
                e = tr[t]
                C = sum((eps[i] - g_hat) * e[i] for i in range(N)) / N
                ok2 &= abs(ms[t + 1] - (g_hat * ms[t] + C)) < 1e-12
                W = sum(1 for i in range(N) if e[i] == 1 and eps[i] == -1)
                B = sum(1 for i in range(N) if e[i] == -1 and eps[i] == -1)
                mu_ = nm / N
                Nw = e.count(1)
                ok3 &= (abs(W - mu_ * Nw) < 1e-9) == (abs(C) < 1e-12)
                ok3 &= (abs(C) >= 1e-12) or abs(B - mu_ * (N - Nw)) < 1e-9
                if t >= 1:
                    back = sum(eps[(i - 1) % N] * e[i] for i in range(N)) / N
                    ok4 &= abs(back - ms[t - 1]) < 1e-12
            if len(set(eta0)) == 1:
                ok5 &= all(abs(ms[N - t] - (-1) ** nm * ms[t]) < 1e-12 for t in range(N + 1))
            if 0 < nm < N and abs(ms[0]) > 1e-12:
                ok2 &= any(abs(ms[t + 1] - g_hat * ms[t]) > 1e-12 for t in range(N))
check("ring: N and 2N", ok1)
check("ring: identity and breaking", ok2)
check("ring: assumption iff C=0", ok3)
check("ring: past identity", ok4)
check("ring: symmetry m(N-t)", ok5)
# 本文の例
tr = traj((1,) * 4, (-1, 1, 1, 1), 8)
check("example N=4", [sum(e) / 4 for e in tr] == [1, .5, 0, -.5, -1, -.5, 0, .5, 1])
eps4 = (-1, 1, 1, 1)
C = [sum((eps4[i] - 0.5) * tr[t][i] for i in range(4)) / 4 for t in (0, 1)]
check("C(0)=0, C(1)=-1/4", abs(C[0]) < 1e-12 and abs(C[1] + 0.25) < 1e-12)
tr = traj((1,) * 5, (-1, 1, -1, 1, 1), 5)
check("A2", np.allclose([sum(e) / 5 for e in tr], [1, .2, -.6, -.6, .2, 1]))
tr = traj((-1, -1, -1, 1, -1), (-1, 1, -1, 1, 1), 2)
check("B2 (1)", tr[2] == (1,) * 5 and near(sum(tr[0]) / 5, -0.6, 1e-9))
# (H1)を外す：印が時刻で変わる N=1
e = 1
for eps_t in (-1, 1):
    e = eps_t * e
check("cex time dependent marks", e == -1)

# ---------- 平均と分散：印の全配置に重みを付けて厳密に ----------
ok_mean = ok_var = ok_bound = ok_white = True
rng = np.random.default_rng(7)
for N in (4, 7, 10):
    for mu_ in (0.1, 0.25, 0.5, 0.8):
        g = 1 - 2 * mu_
        for eta0 in [(1,) * N, tuple(int(v) for v in rng.choice([1, -1], N))]:
            m0 = sum(eta0) / N
            E1 = np.zeros(2 * N + 1)
            E2 = np.zeros(2 * N + 1)
            for eps in itertools.product([1, -1], repeat=N):
                k = eps.count(-1)
                wgt = mu_**k * (1 - mu_) ** (N - k)
                ms = np.array([sum(e) / N for e in traj(eta0, eps, 2 * N)])
                E1 += wgt * ms
                E2 += wgt * ms**2
            V = E2 - E1**2
            for t in range(2 * N + 1):
                ok_mean &= abs(E1[t] - g ** (t if t <= N else 2 * N - t) * m0) < 1e-10
            for t in range(1, N // 2 + 1):
                mid = sum(g ** (2 * abs(dd)) - g ** (2 * t) for dd in range(-t + 1, t)) / N
                ok_var &= V[t] <= mid + 1e-10
                lim = 2 * t - 1 if abs(g) >= 1 else min(2 * t - 1, (1 + g * g) / (1 - g * g))
                ok_bound &= mid <= lim / N + 1e-10
                if len(set(eta0)) == 1:
                    ok_white &= abs(V[t] - mid) < 1e-10
            ok_var &= abs(V[N] - m0**2 * (1 - g ** (2 * N))) < 1e-10
check("mean g^t and g^(2N-t)", ok_mean)
check("variance bound, var at t=N", ok_var)
check("variance bound min", ok_bound)
check("variance equality same colour", ok_white)
# 反例：全部か無しか
both = [traj((1,) * 4, (mark,) * 4, 2) for mark in (1, -1)]  # 印なし／全部に印（確率1/2ずつ）
m1 = np.array([sum(tr_[1]) / 4 for tr_ in both])
m2 = np.array([sum(tr_[2]) / 4 for tr_ in both])
check("cex all-or-none", near(m2.mean(), 1) and near(((m1 - m1.mean()) ** 2).mean(), 1))

# ---------- 色の並びの典型性：印を固定し、白の数が決まった並びを全列挙 ----------
ok_micro = True
for N in range(2, 8):
    for eps in itertools.product([1, -1], repeat=N):
        A = [sum(e) / N for e in traj((1,) * N, eps, 2 * N)]
        for nw in range(N + 1):
            m0 = (2 * nw - N) / N
            ms = np.array([
                [sum(e) / N for e in traj(tuple(1 if i in white else -1 for i in range(N)), eps, 2 * N)]
                for white in itertools.combinations(range(N), nw)
            ])
            At = np.array(A)
            ok_micro &= np.allclose(ms.mean(0), m0 * At) and np.allclose(ms.var(0), (1 - m0**2) * (1 - At**2) / (N - 1))
check("typical colouring: mean m0*A_t, variance", ok_micro)
# 反例：ロシュミット型の色
g, TT = 0.8, 10
check("loschmidt colouring E m0", near(g**TT, 0.11, 0.05))
rng = np.random.default_rng(3)
N = 50
for _ in range(20):
    eps = tuple(int(v) for v in np.where(rng.random(N) < 0.1, -1, 1))
    eta0 = tuple(int(np.prod([eps[(j + TT - k) % N] for k in range(1, TT + 1)])) for j in range(N))
    assert traj(eta0, eps, TT)[TT] == (1,) * N
check("loschmidt colouring reaches all white", True)
bound = 20 * (1 + 0.64) / (1 - 0.64) / (1e8 * 1e-4)
check("example typicality", near(bound, 0.0091, 0.01) and near(0.8**20, 0.012, 0.05))
e23 = 20 * (1.64 / 0.36) / (1e23 * 1e-4)
check("N=1e23 order", 1e-18 < e23 < 1e-16)
check("B3", near((15 / 16 + 6 / 16) / 1000, 21 / 16000, 1e-12) and near(21 / 16 / 1000 / 0.01, 0.13125, 1e-12))

# ---------- 跳躍：行列指数関数で平均の式、分散 ----------
M, wp, wm, a, t = 201, 3.0, 1.0, 1.0, 4.0
Q = np.zeros((M, M))
for j in range(M):
    Q[j, (j + 1) % M] += wp
    Q[j, (j - 1) % M] += wm
    Q[j, j] -= wp + wm
p = expm(Q * t)[M // 2]
pos = (np.arange(M) - M // 2) * a
mean = p @ pos
check("B1 mean, variance", near(mean, (wp - wm) * t, 1e-6) and near(p @ (pos - mean) ** 2, (wp + wm) * t, 1e-6))
n0 = np.random.default_rng(5).random(M)
lhs = n0 @ Q
rhs_ = wp * np.roll(n0, 1) + wm * np.roll(n0, -1) - (wp + wm) * n0
check("forward eq via row vector", np.allclose(lhs, rhs_))
u = np.full(M, 1 / M)
check("B1 uniform stationary, flux", np.allclose(u @ Q, 0) and near(wp / M - wm / M, (wp - wm) / M, 1e-12))

# ---------- B4：OU の逆回し ----------
th_, Dv, TT = 1.3, 0.6, 2.0


def cov(v0, s, uu):
    V = lambda q: v0 * math.exp(-2 * th_ * q) + Dv / th_ * (1 - math.exp(-2 * th_ * q))
    return math.exp(-th_ * abs(uu - s)) * V(min(s, uu))


def same(v0):
    grid = np.linspace(0, TT, 9)
    return all(abs(cov(v0, s, q) - cov(v0, TT - s, TT - q)) < 1e-12 for s in grid for q in grid)


check("B4 stationary only", same(Dv / th_) and not same(0.0) and not same(2 * Dv / th_))

# PH4 の再帰の間隔の見積もり
check("return time N=100", near(2**100 * 0.10 / (100 * 500), 2.5e24, 0.02))

print("fails:", len(fails))
sys.exit(1 if fails else 0)
