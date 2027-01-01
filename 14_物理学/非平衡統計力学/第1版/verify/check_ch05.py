"""第5章の本文と解答の数値、恒等式、反例の確認。本文の式の写しではなく、別の方法
（行列指数関数、状態列の総当たり、数値積分、乱数で作った率）で同じ値が出ることを確かめる。"""
import itertools
import math

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import expm, null_space
from scipy.stats import poisson, skellam

rng = np.random.default_rng(505)
log = math.log


def gen(W):
    Q = np.array(W, float)
    np.fill_diagonal(Q, 0)
    np.fill_diagonal(Q, -Q.sum(1))
    return Q


def stat(Q):
    v = null_space(Q.T)[:, 0]
    return v / v.sum()


def close(a, b, tol=1e-8):
    assert np.allclose(a, b, atol=tol, rtol=tol), (a, b)


# ---- 5.1 節の数値 ----
for tau, val in ((1, 0.055), (3, 0.0098), (10, 3.0e-5)):
    d = skellam(2.5 * tau, 0.5 * tau)
    assert abs(d.cdf(-1) - val) < 0.03 * val
    n = np.arange(0, 200)
    for m in (1, 2, 3):
        p_plus = np.sum(poisson.pmf(n + m, 2.5 * tau) * poisson.pmf(n, 0.5 * tau))
        p_minus = np.sum(poisson.pmf(n, 2.5 * tau) * poisson.pmf(n + m, 0.5 * tau))
        close(p_minus / p_plus, 5.0**-m)

# ---- 道の密度、比の期待値（時間に依存する率、道を数値積分で総当たり） ----
# 区分的に一定の率を持つ2状態系を、細かい刻みの漸化式（道を「最後の跳び」で分ける）で積分する。
def path_sum(rate, p0, q, tau, N=4000):
    """E_F[e^{-R}] = sum_x ∫(順の率が正の道の) p_R(逆の道)。逆の道の重みを順の時刻の順に積む。"""
    h = tau / N
    u = np.array([p0 > 0 for p0 in p0], float)  # 始点の q_x_0 は後で終点に掛ける
    for i in range(N):
        t = (i + 0.5) * h
        W = rate(t)
        M = np.where(W > 0, W.T, 0.0)  # x->y の順の跳びに、逆向きの率 w_yx を重みにする
        np.fill_diagonal(M, 0)
        np.fill_diagonal(M, -W.sum(1))
        u = u @ expm(M * h)
    return float(u @ q)


def rate_t(t):
    a, b, c = 1 + math.sin(3 * t) ** 2, 0.5 + t, 2.0
    return np.array([[0, a, 0.3], [b, 0, c], [1.0, 0.7 + math.cos(t) ** 2, 0]])


close(path_sum(rate_t, np.array([0.2, 0.3, 0.5]), np.array([0.6, 0.1, 0.3]), 1.0, 400), 1.0, 1e-6)
# (H3) を外す反例
one = lambda t: np.array([[0.0, 1.0], [0.0, 0.0]])
close(path_sum(one, np.array([0.5, 0.5]), np.array([0.5, 0.5]), 1.0, 10), 0.5 * (math.exp(-1) + 1))
assert abs(0.5 * (math.exp(-1) + 1) - 0.684) < 5e-4
# (H4) を外す反例
two = lambda t: np.array([[0.0, 1.0], [1.0, 0.0]])
close(path_sum(two, np.array([1.0, 0.0]), np.array([0.5, 0.5]), 1.0, 10), 0.5)


# ---- 平均のエントロピー生成 = ∫Σ dt（E[log 比] を別に積分）----
def ep_check():
    Qt = lambda t: gen(rate_t(t))

    def f(t, y):
        p = y[:3]
        W = rate_t(t)
        flux = p[:, None] * W
        np.fill_diagonal(flux, 0)
        sig = 0.5 * np.sum((flux - flux.T) * np.log(np.where(flux > 0, flux, 1) / np.where(flux.T > 0, flux.T, 1)))
        env = np.sum(flux * np.log(np.where(W > 0, W, 1) / np.where(W.T > 0, W.T, 1)))
        return np.concatenate([p @ Qt(t), [sig, env]])

    p0 = np.array([0.2, 0.3, 0.5])
    y = solve_ivp(f, (0, 1.5), np.concatenate([p0, [0, 0]]), rtol=1e-11, atol=1e-13).y[:, -1]
    p = y[:3]
    dH = -(p @ np.log(p)) + p0 @ np.log(p0)
    close(dH + y[4], y[3], 1e-7)
    assert y[3] >= 0


ep_check()


# ---- クルックス、ジャルジンスキー（区分的に一定の操作、状態列の総当たり） ----
def work_dist(Es, rates, dts, p0):
    """Es[0] で平衡 -> Es[1] へ切り替え、dts[0] 待つ -> ... -> Es[-1] へ切り替え。切り替え時の状態列で仕事が決まる。"""
    n = len(Es[0])
    Ps = [expm(gen(rates[i]) * dts[i]) for i in range(len(dts))]
    out = {}
    for xs in itertools.product(range(n), repeat=len(Es) - 1):
        pr, w = p0[xs[0]], 0.0
        for k, x in enumerate(xs):
            w += Es[k + 1][x] - Es[k][x]
            if k + 1 < len(xs):
                pr *= Ps[k][x, xs[k + 1]]
        key = round(w, 9)
        out[key] = out.get(key, 0) + pr
    return out


def db_rates(E):
    n = len(E)
    S = rng.uniform(0.2, 2, (n, n))
    S = (S + S.T) / 2
    return np.array([[0 if x == y else S[x, y] * math.exp(-(E[y] - E[x]) / 2) for y in range(n)] for x in range(n)])


can = lambda E: np.exp(-np.array(E)) / np.exp(-np.array(E)).sum()
for _ in range(5):
    Es = [rng.uniform(-1, 2, 3) for _ in range(4)]
    rates = [db_rates(Es[1]), db_rates(Es[2])]
    dts = rng.uniform(0.1, 1, 2)
    F = work_dist(Es, rates, dts, can(Es[0]))
    R = work_dist(Es[::-1], rates[::-1], dts[::-1], can(Es[-1]))
    dF = -log(np.exp(-Es[-1]).sum() / np.exp(-Es[0]).sum())
    close(sum(p * math.exp(-w) for w, p in F.items()), math.exp(-dF))
    for w, p in F.items():
        close(p / R[round(-w, 9)], math.exp(w - dF), 1e-6)

# 例 5（急な切り替え）と3つの反例
close(0.5 + 0.5 / 4, 5 / 8)
assert abs(-log(5 / 8) - 0.470) < 5e-4 and abs(0.5 * log(4) - 0.693) < 5e-4
assert abs(-log(0.85) - 0.163) < 5e-4
close(0.5 / 0.2, 4 * 5 / 8)
for tau1 in (0.0, 0.3, 2.0):
    k = 1.3
    d = work_dist([np.zeros(2), np.array([0, log(4)]), np.zeros(2)], [np.array([[0, k], [k, 0]])], [tau1], np.array([0.5, 0.5]))
    close(sum(p * math.exp(-w) for w, p in d.items()), (25 - 9 * math.exp(-2 * k * tau1)) / 16)

# ---- 推定量の偏り：2値の仕事の分布で総当たり（n本）----
def bias_exact(n, p, w1, w2):
    dF = -log(p * math.exp(-w1) + (1 - p) * math.exp(-w2))
    return sum(math.comb(n, k) * p**k * (1 - p) ** (n - k) * -log((k * math.exp(-w1) + (n - k) * math.exp(-w2)) / n) for k in range(n + 1)) - dF


b = [bias_exact(n, 0.5, 0.0, log(4)) for n in range(1, 60)]
assert all(x > 0 for x in b) and all(b[i] >= b[i + 1] for i in range(len(b) - 1))
close(b[0], 0.5 * log(4) + log(5 / 8))
Y = np.array([1, 0.25]) / 0.625
c2 = np.mean((Y - 1) ** 2) / 2
assert abs(bias_exact(1000, 0.5, 0.0, log(4)) * 1000 - c2) < 0.01 * c2
assert abs(math.exp(4) - 1 - 53.6) < 0.01 and abs(math.exp(25) - 1 - 7.2e10) < 1e8
assert 265 < 53.6 / 0.2 < 275 and 3.5e11 < 7.2e10 / 0.2 < 3.7e11
# 正規分布の仕事：数値積分で dF = m - v/2
z, wz = np.polynomial.hermite_e.hermegauss(80)
m, v = 4.0, 4.0
close(-log(np.sum(wz * np.exp(-(m + math.sqrt(v) * z))) / wz.sum()), m - v / 2)

# ---- 傾けた行列の対称性、有限時間の非対称 ----
def tilted(W, u):
    W = np.array(W, float)
    M = np.where(W > 0, W * np.where(W > 0, W.T / np.where(W > 0, W, 1), 1) ** u, 0)
    np.fill_diagonal(M, 0)
    np.fill_diagonal(M, -W.sum(1))
    return M


top = lambda A: max(np.linalg.eigvals(A).real)
W = [[0, 3, 1], [1, 0, 2], [1, 1, 0]]
Q = gen(W)
pi = stat(Q)
close(pi @ expm(tilted(W, 0)) @ np.ones(3), 1)
assert abs(pi @ expm(tilted(W, 1)) @ np.ones(3) - 1.093) < 5e-4
for u in (-0.3, 0.2, 0.7):
    close(top(tilted(W, u)), top(tilted(W, 1 - u)))
    # R を含む有限時間の対称性（定常）
    f = lambda u: sum(pi[x] * expm(tilted(W, u) * 0.8)[x, y] * (pi[x] / pi[y]) ** (-u) for x in range(3) for y in range(3))
    close(f(u), f(1 - u))

# ---- 線形応答：2状態3本の道 ----
def motor(X1, X2, z1=0.0, z2=0.0, k=1.0):
    # (行き先の向き, 率, d1, d2)
    ch = [(0, 1, k * math.exp(X1 / 2), 1, 0), (1, 0, k * math.exp(-X1 / 2), -1, 0),
          (1, 0, k * math.exp(X2 / 2), 0, 1), (0, 1, k * math.exp(-X2 / 2), 0, -1),
          (0, 1, k, 0, 0), (1, 0, k, 0, 0)]
    N = np.zeros((2, 2))
    for x, y, w, d1, d2 in ch:
        N[x, y] += w * math.exp(z1 * d1 + z2 * d2)
        N[x, x] -= w
    return N


h = 1e-3


def J(X1, X2):
    return np.array([(top(motor(X1, X2, h, 0)) - top(motor(X1, X2, -h, 0))) / (2 * h),
                     (top(motor(X1, X2, 0, h)) - top(motor(X1, X2, 0, -h))) / (2 * h)])


L = np.column_stack([(J(h, 0) - J(-h, 0)) / (2 * h), (J(0, h) - J(0, -h)) / (2 * h)])
close(L, np.array([[1 / 3, 1 / 6], [1 / 6, 1 / 3]]), 1e-5)
p0f = lambda z1, z2: top(motor(0, 0, z1, z2))
h2 = 1e-3
D = np.array([[(p0f(h2, 0) - 2 * p0f(0, 0) + p0f(-h2, 0)) / h2**2, (p0f(h2, h2) - p0f(h2, -h2) - p0f(-h2, h2) + p0f(-h2, -h2)) / (4 * h2**2)],
              [0, (p0f(0, h2) - 2 * p0f(0, 0) + p0f(0, -h2)) / h2**2]])
D[1, 0] = D[0, 1]
close(D / 2, L, 1e-4)
close(top(motor(0.7, -0.4, 0.3, 0.2)), top(motor(0.7, -0.4, -0.7 - 0.3, 0.4 - 0.2)))
# 演習 B4
for X in (0.0, 0.5):
    psi = lambda z, X=X: math.exp(X / 6) * (math.exp(z / 3) - 1) + math.exp(-X / 6) * (math.exp(-z / 3) - 1)
    N = lambda z: np.array([[0 if i == j else (math.exp(X / 6 + z / 3) if j == (i + 1) % 3 else math.exp(-X / 6 - z / 3)) for j in range(3)] for i in range(3)]) - (math.exp(X / 6) + math.exp(-X / 6)) * np.eye(3)
    close(top(N(0.4)), psi(0.4))
close((math.exp(h / 3) + math.exp(-h / 3) - 2) / h**2, 1 / 9, 1e-5)

# ---- 熱力学的不確定性関係：乱数の模型で、有限時間の分散を行列指数関数（ブロック行列）で出す ----
def moments(W, d, p0, tau):
    n = len(p0)
    W = np.array(W, float)
    np.fill_diagonal(W, 0)
    Q = gen(W)
    Z = np.zeros((n, n))
    B = np.block([[Q, W * d, W * d**2], [Z, Q, 2 * W * d], [Z, Z, Q]])
    E = expm(B * tau)
    one = np.ones(n)
    m1 = p0 @ E[:n, n:2 * n] @ one
    m2 = p0 @ E[:n, 2 * n:] @ one
    return m1, m2 - m1**2


def sigma(W, p):
    f = p[:, None] * W
    np.fill_diagonal(f, 0)
    return 0.5 * np.sum((f - f.T) * np.log(np.where(f > 0, f, 1) / np.where(f.T > 0, f.T, 1)))


minratio = 1e9
for trial in range(400):
    n = int(rng.integers(2, 6))
    W = rng.lognormal(0, 1.5, (n, n))
    np.fill_diagonal(W, 0)
    d = rng.normal(size=(n, n))
    d = d - d.T
    Q = gen(W)
    pi = stat(Q)
    tau = float(10 ** rng.uniform(-2, 1))
    m1, var = moments(W, d, pi, tau)
    S = tau * sigma(W, pi)
    assert var * S >= 2 * m1**2 * (1 - 1e-7) - 1e-20, (var * S, 2 * m1**2)
    flux = pi[:, None] * W
    Zm = (flux - flux.T) / (flux + flux.T + np.eye(n))
    pert = W * (1 + 0.3 * Zm)
    close(stat(gen(pert)), pi, 1e-7)
    info = tau * np.sum(flux * Zm**2)
    assert m1**2 <= var * info * (1 + 1e-7) + 1e-20 and info <= S / 2 * (1 + 1e-9) + 1e-20
for u in (1e-3, 0.2, 1.0, 5.0, 1e3):
    assert (u - 1) * log(u) >= 2 * (u - 1) ** 2 / (u + 1) - 1e-12
# 本文の輪の値
close(3.0 * log(5) / 2, 2.414, 2e-4)
# 離散時間の反例：n ステップの全列挙
p, q = 0.9, 0.1
for n in (1, 4, 10):
    vals = [(sum(s), math.prod(p if x == 1 else q for x in s)) for s in itertools.product((1, -1), repeat=n)]
    mean = sum(v * w for v, w in vals)
    var = sum(v * v * w for v, w in vals) - mean**2
    ent = sum(w * sum(log(p / q) * x for x in s) for s, w in ((s, math.prod(p if x == 1 else q for x in s)) for s in itertools.product((1, -1), repeat=n)))
    assert abs(var * ent / mean**2 - 0.989) < 1e-3
assert abs(log(9) / 0.8 - 2.75) < 5e-3
# 定常でない出発の反例
for tau in (1.0, 20.0):
    Wm = np.array([[0.0, 1], [1, 0]])
    m1, var = moments(Wm, np.array([[0.0, 1], [-1, 0]]), np.array([1.0, 0]), tau)
    ptau = (1 - math.exp(-2 * tau)) / 2
    close([m1, var], [ptau, ptau * (1 - ptau)])
    pt = np.array([1 - ptau, ptau])
    S = -np.sum(pt * np.log(pt))  # D(p0||pi) - D(p_tau||pi)
    if tau == 20:
        assert abs(var / m1**2 * S - log(2)) < 1e-6

# ---- 数値実験の理論値 ----
eps = lambda t: 3 * (1 - math.cos(math.pi * t / 2))
assert abs(eps(3 * 0 + 6) - 6) < 1e-12
assert abs(-log((1 + math.exp(-6)) / 2) - 0.691) < 5e-4

# ---- 演習 ----
close(0.5 * 2 * math.exp(-2 * 0.5 - 1.5) / (0.5 * 1 * math.exp(-2.5)), 2)  # A1
assert abs(0.5 * log(3) - 0.549) < 5e-4 and abs(-log(2 / 3) - 0.405) < 5e-4  # A2
assert abs(math.exp(-3) * 0.04 - 2.0e-3) < 2e-5  # A3
assert abs(25 * 1.38e-23 * 300 - 1.0e-19) < 5e-21  # A4
assert abs(math.exp(4) - 1) / 0.1 <= 536 < abs(math.exp(4) - 1) / 0.1 + 1  # B2
for u in (0.0, 0.3, 1.2):  # B3
    f = 3 * (1 / 3) ** u + 3**u
    close(top(np.array([[-4, f], [f, -4]])), -4 + 3 ** (1 - u) + 3**u)
close(3 ** (1 - 0.3) + 3**0.3, 3 ** (1 - 0.7) + 3**0.7)
for e in (-1.5, 0.8):  # B5
    a = math.exp(-e)
    g = a / (1 + a)
    close(0.5 + (1 - g) * a / 2 + g / a / 2, 1)
    assert e * (0.5 - g) > 0
a_, b_ = 2.0, 0.7  # C2
Lm = lambda z: a_ * (math.exp(z / 3) - 1) + b_ * (math.exp(-z / 3) - 1)
kap = 3 * log(a_ / b_)
close(Lm(0.9), Lm(-kap - 0.9))
ring = gen([[0, a_, b_], [b_, 0, a_], [a_, b_, 0]])
close(top(tilted([[0, a_, b_], [b_, 0, a_], [a_, b_, 0]], -0.9 / kap)), Lm(0.9))
# ---- 追加：反例（展開の中心を平衡から離す）、散逸仕事の式、正規分布の仕事の偏り ----
def motor_J(X1, X2):
    a, b = math.exp(X1 / 2), math.exp(X2 / 2)
    o1, o2 = a + 1 / b + 1, 1 / a + b + 1
    p1, p2 = o2 / (o1 + o2), o1 / (o1 + o2)
    J = np.array([p1 * a - p2 / a, p2 * b - p1 / b])
    S = a + 1 / a + b + 1 / b + 2
    close(J, [(a * b - 1 / (a * b) + a - 1 / a) / S, (a * b - 1 / (a * b) + b - 1 / b) / S])
    return J


h = 1e-5
for X1, v12, v21 in ((2.0, 0.218, 0.163), (0.0, 1 / 6, 1 / 6)):
    d12 = (motor_J(X1, h) - motor_J(X1, -h))[0] / (2 * h)
    d21 = (motor_J(X1 + h, 0) - motor_J(X1 - h, 0))[1] / (2 * h)
    c = 2 * math.cosh(X1 / 2)
    close([d12, d21], [c / (2 * (c + 4)), 2 * (c + 1) / (c + 4) ** 2], 1e-7)
    assert abs(d12 - v12) < 5e-4 and abs(d21 - v21) < 5e-4


def dissip_check():
    E = lambda t: np.array([0.0, 2 * math.sin(t)])

    def f(t, y):
        p = y[:2]
        Ei = E(t)
        w01 = 1.3 * math.exp((Ei[0] - Ei[1]) / 2)
        w10 = 1.3 * math.exp((Ei[1] - Ei[0]) / 2)
        j = p[0] * w01 - p[1] * w10
        return [-j, j, p[1] * 2 * math.cos(t), j * log(p[0] * w01 / (p[1] * w10))]

    p0 = np.exp(-E(0)) / np.exp(-E(0)).sum()
    y = solve_ivp(f, (0, 2.0), [p0[0], p0[1], 0, 0], rtol=1e-11, atol=1e-13).y[:, -1]
    Z = lambda t: np.exp(-E(t)).sum()
    pi = np.exp(-E(2.0)) / Z(2.0)
    dF = -log(Z(2.0) / Z(0))
    close(y[2] - dF, y[3] + np.sum(y[:2] * np.log(y[:2] / pi)), 1e-7)


dissip_check()
rng_ = np.random.default_rng(5)
n_, M_ = 200, 200000
Ybar = np.concatenate([np.exp(-rng_.normal(0.5, 1.0, (M_ // 100, n_))).mean(axis=1) for _ in range(100)])
est = np.mean(-np.log(Ybar) + (Ybar - 1))  # E[Ybar - 1] = 0 を引いて分散を下げる
assert abs(est - (math.e - 1) / (2 * n_)) < 3e-4, est
print("check_ch05: all assertions passed")
