"""第3章の本文・例題・解答の式と数値を、本文の式を写すのとは別の方法で確かめる。

別の方法：後退方程式の境界値問題を差分で解く、格子の鎖の定常分布や到達時間を
線形方程式で解く、数値積分、記号計算で方程式に代入する、時間発展の差分解。
乱数の実験は sim_ch03.py に分けた。不一致があれば assert で非0終了する。
"""
import math

import numpy as np
import sympy as sp
from scipy import integrate, linalg, optimize, sparse
from scipy.sparse.linalg import splu, spsolve


def close(a, b, tol=1e-9):
    assert abs(a - b) <= tol, (a, b, abs(a - b))


def g(t, y):
    return math.exp(-y * y / (2 * t)) / math.sqrt(2 * math.pi * t)


# ---- 定常密度 ----
D, r, xr = 0.7, 1.9, 0.4
alpha_r = math.sqrt(r / D)
for y in (0.4, 1.3, -0.8):
    num = integrate.quad(lambda s: r * math.exp(-r * s) * g(2 * D * s, y - xr) if s > 0 else 0.0, 0, np.inf, limit=400)[0]
    close(num, alpha_r / 2 * math.exp(-alpha_r * abs(y - xr)), 1e-7)
# 定常の前進方程式：x_r の外で D p''-r p=0、x_r で D[p']=-r
y, a_, D_, r_ = sp.symbols("y a D r", positive=True)
al = sp.sqrt(r_ / D_)
right = al / 2 * sp.exp(-al * (y - a_))
left = al / 2 * sp.exp(al * (y - a_))
assert sp.simplify(D_ * sp.diff(right, y, 2) - r_ * right) == 0
assert sp.simplify(D_ * sp.diff(left, y, 2) - r_ * left) == 0
assert sp.simplify((D_ * (sp.diff(right, y) - sp.diff(left, y))).subs(y, a_) + r_) == 0
assert sp.simplify((-D_ * sp.diff(right, y) - r_ / 2 * sp.exp(-al * (y - a_)))) == 0


# ---- 平均到達時間を後退方程式の境界値問題で ----
def mean_time_bvp(r, D, points, weights, start, L=30.0, n=120001):
    """D u'' - r u + r sum_j w_j u(x_j) = -1, u(0)=0, u'(L)=0 を差分で解く。"""
    x = np.linspace(0, L, n)
    h = x[1] - x[0]
    main = np.full(n - 1, -2 * D / h**2 - r)
    up = np.full(n - 2, D / h**2)
    low = np.full(n - 2, D / h**2)
    low[-1] = 2 * D / h**2
    A = sparse.diags([low, main, up], [-1, 0, 1], format="csc")
    lu = splu(A)
    v = lu.solve(-np.ones(n - 1))        # 定数項
    w = lu.solve(-r * np.ones(n - 1))    # r*c の分の応答
    val = lambda z, arr: np.interp(z, x, np.concatenate([[0.0], arr]))
    c = sum(wj * val(xj, v) for xj, wj in zip(points, weights)) / (1 - sum(wj * val(xj, w) for xj, wj in zip(points, weights)))
    return val(start, v) + c * val(start, w)


for rr in (0.25, 1.0, 2.5396, 6.0):
    close(mean_time_bvp(rr, 1.0, [1.0], [1.0], 1.0), (math.exp(math.sqrt(rr)) - 1) / rr, 2e-5)

# ---- 最適な率 ----
res = optimize.minimize_scalar(lambda r: (math.exp(math.sqrt(r)) - 1) / r, bounds=(0.1, 20), method="bounded", options={"xatol": 1e-10})
z = math.sqrt(res.x)
close(z, 1.5936, 5e-5)
close(res.x, 2.5396, 1e-4)
close(res.fun, 1.5441, 5e-5)
close(res.fun, 1 / (z * (2 - z)), 1e-6)
close(z / 2, 1 - math.exp(-z), 1e-6)
assert math.log(2) < z < 2


# ---- 小さい率、CV=1 の例、CV<1 で大きな率 ----
def mean_by_trials(values, probs, r, kmax=4000):
    """試みを1回ずつ数え上げる（成功確率と1回の長さの平均）。"""
    p = sum(w * math.exp(-r * v) for v, w in zip(values, probs))
    emin = sum(w * (1 - math.exp(-r * v)) / r for v, w in zip(values, probs))
    return sum((1 - p) ** k for k in range(kmax)) * emin


for rr in (0.1, 1.0, 5.0):
    t = mean_by_trials([0, 2], [0.5, 0.5], rr)
    close(t, math.tanh(rr) / rr, 1e-10)
    assert t < 1
assert mean_by_trials([0, 1], [0.1, 0.9], 1000.0, 200) < 0.01
# ガンマ分布（形状2）と指数分布は、密度の数値積分でラプラス変換を作る
for lam, rr in ((1.3, 0.7), (0.5, 2.0)):
    phi = integrate.quad(lambda t: lam**2 * t * math.exp(-(lam + rr) * t), 0, np.inf)[0]
    close((1 - phi) / (rr * phi), (2 * lam + rr) / lam**2, 1e-9)
    assert (2 * lam + rr) / lam**2 > 2 / lam
    pe = integrate.quad(lambda t: lam * math.exp(-(lam + rr) * t), 0, np.inf)[0]
    close((1 - pe) / (rr * pe), 1 / lam, 1e-9)
close(math.sqrt(2) / 2, 1 / math.sqrt(2), 1e-12)  # ガンマ（形状2）の CV = sqrt(2/l^2)/(2/l)


# ---- B1：ドリフトのある到達時刻 ----
def ig_density(t, x, c):
    return x / math.sqrt(2 * math.pi * t**3) * math.exp(-(x - c * t) ** 2 / (2 * t))


for x, c in ((1.0, 0.5), (0.5, 3.0)):
    for rr in (0.3, 2.0):
        phi = integrate.quad(lambda t: math.exp(-rr * t) * ig_density(t, x, c), 0, np.inf, limit=300)[0]
        close(phi, math.exp(x * (c - math.sqrt(c * c + 2 * rr))), 1e-8)
    m1 = integrate.quad(lambda t: t * ig_density(t, x, c), 0, np.inf, limit=300)[0]
    m2 = integrate.quad(lambda t: t * t * ig_density(t, x, c), 0, np.inf, limit=300)[0]
    close(m1, x / c, 1e-7)
    close(m2 - m1**2, x / c**3, 1e-6)
    T = lambda r: (math.exp(x * (math.sqrt(c * c + 2 * r) - c)) - 1) / r
    slope = (T(2e-4) - T(1e-4)) / 1e-4
    close(slope, m1**2 - m2 / 2, 5e-3)
    assert (slope < 0) == (c * x < 1)


# ---- ハザード：時間発展の差分解（後退方程式）と kappa の比較 ----
def kappa_of(r, a=1.0):
    v = optimize.brentq(lambda v: r * (1 - math.exp(-a * math.sqrt(v))) - v, 1e-9, r)
    return r - v


def hazard_pde(r, T=14.0, L=25.0, h=0.01, dt=0.005):
    """u_t = u_xx - r u + r u(1), u(t,0)=0, u(0,x)=1（D=x_r=1）を クランク・ニコルソン法で解く。"""
    n = int(round(L / h))
    i1 = int(round(1.0 / h)) - 1  # 節点 x=(i+1)h
    main = np.full(n, -2 / h**2 - r)
    up = np.full(n - 1, 1 / h**2)
    low = np.full(n - 1, 1 / h**2)
    low[-1] = 2 / h**2
    A = sparse.diags([low, main, up], [-1, 0, 1], format="lil")
    A[:, i1] = A[:, i1].toarray() + r
    A = A.tocsc()
    I = sparse.identity(n, format="csc")
    lu = splu((I - dt / 2 * A).tocsc())
    B = (I + dt / 2 * A).tocsr()
    u = np.ones(n)
    hist = []
    for k in range(int(round(T / dt))):
        u = lu.solve(B @ u)
        hist.append(u[i1])
    return -(math.log(hist[-1]) - math.log(hist[-201])) / (200 * dt)


for rr, shown in ((1.0, 0.49), (2.5396, 0.64)):
    k = kappa_of(rr)
    print(f"r={rr}: kappa={k:.5f}")
    close(k, shown, 0.006)
    assert 0 < k < rr
    close(hazard_pde(rr), k, 2e-3)
    # 定数 C = 1/(r m_F) と lambda の分子の極限
    v = rr - k
    Q0 = lambda t: math.erf(1 / (2 * math.sqrt(t))) if t > 0 else 1.0
    f = lambda t: rr * math.exp(-v * t) * Q0(t)
    close(integrate.quad(f, 0, np.inf, limit=300)[0], 1.0, 1e-7)
    f0 = lambda t: math.exp(-1 / (4 * t)) / (2 * math.sqrt(math.pi * t**3)) if t > 0 else 0.0
    close(integrate.quad(lambda t: math.exp(-v * t) * f0(t), 0, np.inf, limit=300)[0], k / rr, 1e-7)


# ---- 粘着：格子の鎖を線形方程式で ----
def sticky_generator(mu, N, l=1.0):
    h = l / N
    Q = np.zeros((N + 1, N + 1))
    for i in range(1, N):
        Q[i, i - 1] = Q[i, i + 1] = 0.5 / h**2
    Q[N, N - 1] = 1 / h**2
    Q[0, 1] = mu / h
    for i in range(N + 1):
        Q[i, i] = -Q[i].sum()
    return Q


for mu, l in ((1.0, 1.0), (0.3, 2.0), (4.0, 0.5)):
    errs = []
    for N in (100, 200, 400):
        Q = sticky_generator(mu, N, l)
        A = Q.T.copy()
        A[-1] = 1
        b = np.zeros(N + 1)
        b[-1] = 1
        pi = np.linalg.solve(A, b)
        h = l / N
        close(pi[0], 1 / (1 + 2 * mu * l - mu * h), 1e-9)
        errs.append(abs(pi[0] - 1 / (1 + 2 * mu * l)))
    assert errs[2] < errs[1] < errs[0]
    # B2：密度 2mu/(1+2 mu l)
    close(pi[N // 2] / h, 2 * mu / (1 + 2 * mu * l - mu * h), 1e-6)
# 平均 mu/(1+2mu)（l=1）
for mu in (1.0, 0.4):
    mean = integrate.quad(lambda y: 2 * mu / (1 + 2 * mu) * y, 0, 1)[0]
    close(mean, mu / (1 + 2 * mu), 1e-12)


# B4：レゾルベント（半直線を長さ 12 で切る）
def resolvent0(mu, lam, N=4800, L=12.0):
    Q = sticky_generator(mu, N, L)
    rhs = np.zeros(N + 1)
    rhs[0] = 1
    A = sparse.csc_matrix(lam * np.eye(N + 1) - Q) if N < 100 else None
    main = lam - np.diag(Q)
    A = sparse.diags([-np.diag(Q, -1), main, -np.diag(Q, 1)], [-1, 0, 1], format="csc")
    return spsolve(A, rhs)[0]


for mu, lam in ((1.0, 1.0), (0.2, 3.0), (5.0, 0.8)):
    close(resolvent0(mu, lam), 1 / (lam + mu * math.sqrt(2 * lam)), 4e-3 / (lam + mu * math.sqrt(2 * lam)))

# C2：1 に着くまでの時間
for mu in (0.2, 1.0, 7.0):
    N = 800
    Q = sticky_generator(mu, N)
    A = -Q[:N, :N]
    ET = np.linalg.solve(A, np.ones(N))[0]
    close(ET, 1 + 1 / mu, 5e-3)
    for lam in (0.5, 3.0):
        rhs = Q[:N, N].copy()
        u0 = np.linalg.solve(lam * np.eye(N) - Q[:N, :N], rhs)[0]
        k = math.sqrt(2 * lam)
        close(u0, 1 / (math.cosh(k) + k / (2 * mu) * math.sinh(k)), 3e-3)


# ---- 歪：遷移密度 ----
def p_skew(al, t, x, y):
    return g(t, y - x) + (2 * al - 1) * math.copysign(1, y) * g(t, abs(x) + abs(y))


def split_int(f, lim=14.0, brk=()):
    pts = sorted({-lim, 0.0, lim, *brk})
    return sum(integrate.quad(f, a, b, limit=200)[0] for a, b in zip(pts, pts[1:]))


for al in (0.0, 0.2, 0.8, 1.0):
    for x in (-0.7, 0.0, 1.1):
        close(split_int(lambda y: p_skew(al, 0.6, x, y or 1e-300)), 1.0, 1e-9)
        for y in (-0.9, 0.5):
            ck = split_int(lambda zz: p_skew(al, 0.4, x, zz or 1e-300) * p_skew(al, 0.9, zz or 1e-300, y), brk=(x, y))
            close(ck, p_skew(al, 1.3, x, y), 1e-9)
            assert p_skew(al, 1.3, x, y) >= 0
    t = 1.7
    close(split_int(lambda y: y * p_skew(al, t, 0.0, y or 1e-300)), (2 * al - 1) * math.sqrt(2 * t / math.pi), 1e-9)
    close(integrate.quad(lambda y: p_skew(al, t, 0.0, y), 1e-300, 20)[0], al, 1e-9)

# 接合条件の恒等式（条件を満たさない関数で両辺を比べる）
al = 0.3
f = lambda y: math.cos(y) + (2.0 * y if y >= 0 else -0.5 * y) + (y * y if y < 0 else 0)
f2 = lambda y: -math.cos(y) + (0 if y >= 0 else 2.0)
jump = al * 2.0 - (1 - al) * (-0.5)
for x in (0.0, 0.8, -1.2):
    t = 0.9
    lhs = split_int(lambda y: p_skew(al, t, x, y or 1e-300) * f(y), brk=(x,)) - f(x)
    inner = lambda s: split_int(lambda y: p_skew(al, s, x, y or 1e-300) * 0.5 * f2(y), brk=(x,))
    # s=v^2 と置いて端の特異性を消す
    lhs -= integrate.quad(lambda v: 2 * v * inner(v * v), 1e-4, math.sqrt(t), limit=100)[0]
    rhs = jump * integrate.quad(lambda v: 2 * v * g(v * v, x), 1e-12, math.sqrt(t))[0]
    close(lhs, rhs, 3e-4)


# 到達確率（歩きの線形方程式）と s(S_n)、S_n - beta*(0にいた回数) の期待値
def hit_prob(al, a, b):
    n = a + b
    A = np.eye(n + 1)
    rhs = np.zeros(n + 1)
    rhs[n] = 1
    for i in range(1, n):
        up = al if i == b else 0.5
        A[i, i + 1] -= up
        A[i, i - 1] -= 1 - up
    return np.linalg.solve(A, rhs)[b]


for al, a, b in ((0.3, 7, 4), (0.75, 5, 9)):
    close(hit_prob(al, a, b), al * b / (al * b + (1 - al) * a), 1e-10)

al = 0.7
dist = {(0, 0): 1.0}
for n in range(12):
    new = {}
    for (s, loc), w in dist.items():
        up = al if s == 0 else 0.5
        for ds, pr in ((1, up), (-1, 1 - up)):
            key = (s + ds, loc + (s == 0))
            new[key] = new.get(key, 0) + w * pr
    dist = new
    close(sum(w * (s / al if s >= 0 else s / (1 - al)) for (s, _), w in dist.items()), 0.0, 1e-12)
    close(sum(w * (s - (2 * al - 1) * loc) for (s, loc), w in dist.items()), 0.0, 1e-12)

# ---- C1：2点へ戻る ----
for a, b, q, rr in ((0.5, 1.5, 0.3, 1.2), (1.0, 2.0, 0.8, 0.4)):
    phi = q * math.exp(-a * math.sqrt(rr)) + (1 - q) * math.exp(-b * math.sqrt(rr))
    formula = (1 - math.exp(-a * math.sqrt(rr))) / (rr * phi)
    close(mean_time_bvp(rr, 1.0, [a, b], [q, 1 - q], a), formula, 3e-5)
    qs = np.linspace(0, 1, 11)
    vals = [mean_time_bvp(rr, 1.0, [a, b], [s, 1 - s], a, n=20001) for s in qs]
    assert all(v1 > v2 for v1, v2 in zip(vals, vals[1:]))

# ---- 第1節：一定間隔のリセットは収束しない（u=0.2 と 0.8 で分布が違う） ----
assert abs(math.erf(1 / math.sqrt(2 * 0.2)) - math.erf(1 / math.sqrt(2 * 0.8))) > 0.2

print("check_ch03: all assertions passed")

# ---- 例題（鍵の場所、3地点の歩き、|X_t|） ----
for d in (1.0, 3.0):
    close(mean_time_bvp(1.0, 1.0, [d], [1.0], d), math.exp(d) - 1, 2e-3)
fixed = 0.5 * (mean_time_bvp(1.0, 1.0, [1.0], [1.0], 1.0) + mean_time_bvp(1.0, 1.0, [3.0], [1.0], 3.0))
close(fixed, 10.40, 0.01)
phi_mix = (math.exp(-1) + math.exp(-3)) / 2
close((1 - phi_mix) / phi_mix, 3.79, 0.005)
close(mean_time_bvp(1.0, 1.0, [1.0, 3.0], [0.5, 0.5], 1.0) * 0.5 + mean_time_bvp(1.0, 1.0, [1.0, 3.0], [0.5, 0.5], 3.0) * 0.5, 3.79, 0.006)
P3 = np.array([[0.5, 0.5, 0.0], [0.5, 0.0, 0.5], [0.0, 1.0, 0.0]])
close(np.linalg.matrix_power(P3, 400)[0, 0], 0.4, 1e-9)
for al in (0.2, 0.9):
    close(split_int(lambda y: abs(y) * p_skew(al, 1.4, 0.0, y or 1e-300)), math.sqrt(2 * 1.4 / math.pi), 1e-9)
print("check_ch03 (examples): passed")

# ---- kappa の率への依存 ----
top = optimize.minimize_scalar(lambda r: -kappa_of(r), bounds=(0.5, 30), method="bounded")
close(top.x, 3.19, 0.01)
close(-top.fun, 0.648, 5e-4)
close(hazard_pde(3.19), 0.648, 2e-3)
for rr in (0.05, 3.0, 40.0):
    k = kappa_of(rr)
    close(k, rr * math.exp(-math.sqrt(rr - k)), 1e-7)
    assert k <= rr
print("check_ch03 (kappa): passed")

# ---- B1 の境界 c x_r = 1：すべての r で x_r/c より長い ----
for c in (0.5, 1.0, 3.0):
    xr_ = 1 / c
    for rr in np.logspace(-3, 2, 60):
        assert (math.exp(xr_ * (math.sqrt(c * c + 2 * rr) - c)) - 1) / rr > xr_ / c

# ---- B5：到達しない確率がある tau_0 で、更新の式 T = E min + (1-phi) T を反復して解く ----
for rr in (0.3, 2.0):
    phi = 0.6 * math.exp(-rr)          # tau_0 = 1（確率0.6）か無限大（確率0.4）
    emin = 0.6 * (1 - math.exp(-rr)) / rr + 0.4 / rr
    T = 0.0
    for _ in range(5000):
        T = emin + (1 - phi) * T
    close(T, (1 - phi) / (rr * phi), 1e-9)
    assert T <= 1 / (rr * phi)
print("check_ch03 (B1 boundary, B5): passed")
