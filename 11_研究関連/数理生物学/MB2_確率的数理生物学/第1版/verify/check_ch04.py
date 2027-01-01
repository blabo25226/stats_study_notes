"""MB2 第4章の数値・恒等式・有限の反例の確認。不一致があれば非0で終了する（assert）。乱数は使わない（sim_ch04.py を参照）。"""
import itertools
import math
from fractions import Fraction as F

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import expm
from scipy.sparse import csr_matrix

n_checks = 0


def ok(cond, msg):
    global n_checks
    n_checks += 1
    assert cond, msg


def close(a, b, tol, msg):
    ok(abs(a - b) <= tol, f"{msg}: {a} vs {b}")


def generator(states, reactions):
    """reactions: [(nu, propensity)]. 状態の外へ出る移動は捨てる（打ち切り。対角には含める）。"""
    idx = {s: i for i, s in enumerate(states)}
    Q = np.zeros((len(states), len(states)))
    for s in states:
        for nu, a in reactions:
            r = a(s)
            if r == 0:
                continue
            t = tuple(x + d for x, d in zip(s, nu))
            ok(min(t) >= 0, "傾向関数が負の状態へ移る")
            Q[idx[s], idx[s]] -= r
            if t in idx:
                Q[idx[s], idx[t]] += r
    return Q


# --- 速度定数の換算: a(x) ~ Omega v(x/Omega) ---
Om, k, u, w = 1e7, 0.7, 1.3, 0.4
close((k / Om) * (Om * u) * (Om * w) / Om, k * u * w, 1e-6, "A+B")
close((k / Om) * (Om * u) * (Om * u - 1) / Om, k * u * u, 1e-6, "2A")
c = 2 * k / Om
close(c / 2 * 100 * 99, (k / Om) * 100 * 99, 1e-12, "c=2k/Omega")

# --- 例題: 0<->A, k=10, delta=2 ---
states = [(i,) for i in range(60)]
bd = lambda kk, d: [((1,), lambda s: kk), ((-1,), lambda s: d * s[0])]
P = expm(generator(states, bd(10, 2)) * 1.0)[0]
x = np.arange(60)
m = P @ x
v = P @ x**2 - m**2
close(m, 5 * (1 - math.exp(-2)), 1e-9, "bd mean")
close(v, m, 1e-9, "bd var")
close(5 * (1 - 0.13534), 4.323, 5e-4, "bd table")

# --- A2 ---
P = expm(generator(states, bd(6, 0.5)) * 1.7)[2]
m = P @ x
v = P @ x**2 - m**2
close(m, 12 - 10 * math.exp(-0.85), 1e-8, "A2 mean")
close(v, 12 - 10 * math.exp(-0.85) - 2 * math.exp(-1.7), 1e-8, "A2 var")
close(2 * 0.6931, 1.386, 5e-4, "A2 half")

# --- A3 不足数 ---
def deficiency(reactions):
    comps = sorted({c for r in reactions for c in r})
    par = {c: c for c in comps}

    def find(c):
        while par[c] != c:
            c = par[c]
        return c

    for a, b in reactions:
        par[find(a)] = find(b)
    ell = len({find(c) for c in comps})
    rank = np.linalg.matrix_rank(np.array([np.subtract(b, a) for a, b in reactions]))

    def reach(a):
        seen, st = {a}, [a]
        while st:
            y = st.pop()
            for p, q in reactions:
                if p == y and q not in seen:
                    seen.add(q)
                    st.append(q)
        return seen

    wr = all(a in reach(b) for a, b in reactions)
    return len(comps), ell, int(rank), len(comps) - ell - int(rank), wr


def rev(a, b):
    return [(a, b), (b, a)]


A, B, C3 = (1, 0, 0), (0, 1, 0), (0, 0, 1)
ok(deficiency(rev(A, B) + rev(B, C3)) == (3, 1, 2, 0, True), "A3(1)")
ok(deficiency([(A, B), (B, C3), (C3, A)]) == (3, 1, 2, 0, True), "A3(2)")
ok(deficiency(rev((1, 1, 0), C3)) == (2, 1, 1, 0, True), "A3(3)")
ok(deficiency([((0,), (1,)), ((2,), (0,))]) == (3, 1, 1, 1, False), "A3(4)")
ok(deficiency(rev((0,), (1,)) + rev((2,), (3,))) == (4, 2, 1, 1, True), "Schloegl")
ok(deficiency(rev((2, 0), (0, 1))) == (2, 1, 1, 0, True), "2A<->B")

# --- A4 到達できる状態 ---
nus = [(-1, -1, 1, 0), (1, 1, -1, 0), (1, 0, -1, 1)]
need = [(1, 1, 0, 0), (0, 0, 1, 0), (0, 0, 1, 0)]
seen, stack = {(2, 3, 0, 0)}, [(2, 3, 0, 0)]
while stack:
    s = stack.pop()
    for nu, y in zip(nus, need):
        if all(a >= b for a, b in zip(s, y)):
            t = tuple(a + b for a, b in zip(s, nu))
            if t not in seen:
                seen.add(t)
                stack.append(t)
ok(len(seen) == 9, f"A4 {len(seen)}")

# --- 2A->0, x0=4: 厳密な平均、閉包の表、B1 ---
dim = lambda cc: [((-2,), lambda s: cc / 2 * s[0] * (s[0] - 1))]
for ct in (0.3, 1.0, 3.0):
    P = expm(generator([(i,) for i in range(5)], dim(1.0)) * ct)[4]
    close(P @ np.arange(5), 2.4 * math.exp(-ct) + 1.6 * math.exp(-6 * ct), 1e-10, "dimer mean")
for ct, ex, pc, det in ((1, 0.887, 0.800, 1.381), (3, 0.119, 0.308, 1.039)):
    e1 = {1: 0.36788, 3: 0.04979}[ct]
    close(2.4 * e1 + 1.6 * (0.00248 if ct == 1 else 0), ex, 5e-4, "table exact")
    close(4 / (1 + 4 * ct), pc, 6e-4, "table poisson")
    close(1 / (1 - 0.75 * e1), det, 6e-4, "table det")
for x0 in (2, 5, 12):
    Q = generator([(i,) for i in range(x0 + 1)], dim(0.8))
    for t in (0.05, 0.3, 1, 4, 20):
        mt = expm(Q * t)[x0] @ np.arange(x0 + 1)
        ok(mt <= 1 / (1 - (1 - 1 / x0) * math.exp(-0.8 * t)) + 1e-10, "B1 bound")
# 同じ平均で導関数が違う
ex1 = lambda dist: -sum(p * s * (s - 1) for s, p in dist)
ok(ex1([(2, 1.0)]) == -2 and ex1([(0, 0.5), (4, 0.5)]) == -6, "非閉包の例")

# --- 閉じる2次の例 ---
for y in range(0, 200):
    a = y * (y - 1) / 2
    LU = a * ((y + 1) ** 4 + (y - 1) ** 4 - 2 * y**4)
    ok(LU == y * (y - 1) * (6 * y * y + 1) and LU <= 7 * (1 + y**4), "LU symmetric")
res = []
for N in (600, 900):  # 打ち切りを2通りにして、打ち切りの影響がないことも見る
    sym = [((1,), lambda s: s[0] * (s[0] - 1) / 2 if s[0] < N - 1 else 0.0),
           ((-1,), lambda s: s[0] * (s[0] - 1) / 2 if s[0] < N - 1 else 0.0)]
    p = expm(generator([(i,) for i in range(N)], sym) * 1.0)[2]
    y = np.arange(N)
    res.append((p.sum(), p @ y, p @ y**2))
p_sum, p_mean, p_sec = res[-1]
close(res[0][2], res[1][2], 1e-5, "truncation")
close(p_sum, 1, 1e-8, "sym mass")
close(p_mean, 2, 1e-6, "sym mean")
close(p_sec, 2 + 2 * math.e, 1e-5, "sym second")

# --- 積の形: 流入 = pi(x) a0(x) を厳密な有理数で ---
def ff(x, y):
    r = 1
    for a, b in zip(x, y):
        for i in range(b):
            r *= a - i
    return r


def check_product(reactions, xbar, box):
    """reactions: [(y, y', kappa)] で xbar が複体釣り合い。"""
    comps = {r[0] for r in reactions} | {r[1] for r in reactions}
    mono = lambda z: math.prod(F(v) ** e for v, e in zip(xbar, z))
    for z in comps:
        ok(sum(k_ for y_, _, k_ in reactions if y_ == z) * mono(z)
           == sum(k_ * mono(y_) for y_, y2, k_ in reactions if y2 == z), "複体釣り合い")
    pi = lambda x: math.prod(F(v) ** n / math.factorial(n) for v, n in zip(xbar, x))
    for x in itertools.product(range(box), repeat=len(xbar)):
        inflow = F(0)
        for y_, y2, k_ in reactions:
            prev = tuple(a - (q - p_) for a, p_, q in zip(x, y_, y2))
            if min(prev) >= 0:
                inflow += pi(prev) * k_ * ff(prev, y_)
        out = pi(x) * sum(k_ * ff(x, y_) for y_, _, k_ in reactions)
        ok(inflow == out, f"piQ at {x}")


check_product([((0,), (1,), 3), ((1,), (0,), 2)], [F(3, 2)], 12)
check_product([((1, 0), (0, 1), 3), ((0, 1), (1, 0), 2)], [2, 3], 7)
check_product([((2, 0), (0, 1), 1), ((0, 1), (2, 0), 1)], [1, 1], 7)
check_product([((1, 1, 0), (0, 0, 1), 1), ((0, 0, 1), (1, 1, 0), 6)], [2, 3, 1], 5)
# 巡回（詳細釣り合いはないが複体釣り合い）
check_product([((1, 0, 0), (0, 1, 0), 6), ((0, 1, 0), (0, 0, 1), 3), ((0, 0, 1), (1, 0, 0), 2)], [1, 2, 3], 5)

# --- B4 ---
S = [(4, 0), (2, 1), (0, 2)]
w_ = [F(1, math.factorial(a) * math.factorial(b)) for a, b in S]
pi = [q / sum(w_) for q in w_]
ok(pi == [F(1, 25), F(12, 25), F(12, 25)], f"B4 {pi}")
ok(sum(q * s[0] for q, s in zip(pi, S)) == F(28, 25), "B4 mean")
close((-1 + math.sqrt(33)) / 4, 1.186, 5e-4, "B4 det")

# --- シュレーグル型: ポアソンになる条件 ---
def schl(k1, k2, k3, k4, nmax=8):
    return [F(k1 + k3 * (n - 1) * (n - 2), n * (k2 + k4 * (n - 1) * (n - 2))) for n in range(1, nmax)]


ok(schl(6, 2, 3, 1) == [F(3, n) for n in range(1, 8)], "条件が成り立てば Po(3)")
r = schl(6, 2, 1, 1)
ok(r[0] == 3 and r[1] == F(3, 2) and r[2] != 1, "条件が崩れるとポアソンでない")

# --- 爆発する例と C2 ---
close(sum(2 / (n * (n - 1)) for n in range(2, 200000)), 2, 2e-5, "E zeta")
cc = 1.3
sol = solve_ivp(lambda t, p: [-cc * p[0], cc * p[0] - 3 * cc * p[1]], (0, 2), [1, 0], rtol=1e-11, atol=1e-13)
close(sol.y[0, -1], math.exp(-2 * cc), 1e-8, "p2")
close(sol.y[1, -1], 0.5 * (math.exp(-2 * cc) - math.exp(-6 * cc)), 1e-8, "p3")

# --- B2: LU が上に有界 ---
for p_ in range(1, 6):
    U = lambda n: (1 + n) ** p_
    LU = [(5 + 4 * n * (n - 1)) * (U(n + 1) - U(n)) - 0.1 * n * (n - 1) * (n - 2) * (U(n) - U(max(n - 1, 0)))
          for n in range(0, 2000)]
    ok(max(LU) == max(LU[:500]) and LU[-1] < 0, "B2 bounded above")

# --- B3: 定常の平均とファノ因子（共分散のリアプノフ方程式と、打ち切ったCME） ---
from scipy.linalg import solve_continuous_lyapunov
from scipy.sparse.linalg import spsolve
k, beta, d, dp = 2.0, 3.0, 1.0, 0.5
Am = np.array([[-d, 0], [beta, -dp]])
mean = -np.linalg.solve(Am, [k, 0])
D = np.diag([k + d * mean[0], beta * mean[0] + dp * mean[1]])
Sig = solve_continuous_lyapunov(Am, -D)
close(Sig[1, 1] / mean[1], 1 + beta / (d + dp), 1e-10, "Fano")
NM, NP = 16, 90
k, beta, d, dp = 1.0, 2.0, 1.0, 0.5
states = [(i, j) for i in range(NM) for j in range(NP)]
rx = [((1, 0), lambda s: k if s[0] < NM - 1 else 0), ((0, 1), lambda s: beta * s[0] if s[1] < NP - 1 else 0),
      ((-1, 0), lambda s: d * s[0]), ((0, -1), lambda s: dp * s[1])]
Q = csr_matrix(generator(states, rx)).T.tolil()
Q[0, :] = 1
rhs = np.zeros(len(states))
rhs[0] = 1
p = spsolve(Q.tocsr(), rhs)
pv = np.array([s[1] for s in states])
mp = p @ pv
close(mp, beta * k / d / dp, 1e-6, "B3 mean")
close((p @ pv**2 - mp**2) / mp, 1 + beta / (d + dp), 1e-4, "B3 fano CME")

# --- B5: 時間変更の解は二項分布 ---
n0, d, t = 5, 0.7, 1.1
P = expm(generator([(i,) for i in range(n0 + 1)], [((-1,), lambda s: d * s[0])]) * t)[n0]
q = math.exp(-d * t)
for i in range(n0 + 1):
    close(P[i], math.comb(n0, i) * q**i * (1 - q) ** (n0 - i), 1e-12, "B5")

# --- D1: h(u) の表示と単調性、C(t)、Var Z の式 ---
from scipy.integrate import quad
h = lambda u: 2 * (u - 1 + math.exp(-u)) / u**2
prev = 1.0
for u_ in (0.01, 0.1, 1, 3, 10, 100):
    close(h(u_), 2 * quad(lambda s: (1 - s) * math.exp(-u_ * s), 0, 1)[0], 1e-9, "h integral")
    ok(h(u_) < prev, "h decreasing")
    prev = h(u_)
# (X, E[Z|X]) のモーメント系で C'=-dC+v を確認: x0=3, k=2, d=1, 打ち切った CME を長時間刻みで積分
N = 40
Q = generator([(i,) for i in range(N)], bd(2.0, 1.0))
y = np.arange(N)


def rhs(t, z):
    p, a, b = z[:N], z[N:2 * N], z[2 * N:]
    # a(x)=E[Z 1{X=x}], b(x)=E[Z^2 1{X=x}]
    return np.concatenate([Q.T @ p, Q.T @ a + y * p, Q.T @ b + 2 * y * a])


z0 = np.zeros(3 * N)
z0[3] = 1
T = 1.5
s = solve_ivp(rhs, (0, T), z0, rtol=1e-10, atol=1e-12)
p, a, b = s.y[:N, -1], s.y[N:2 * N, -1], s.y[2 * N:, -1]
mfun = lambda u: 2 + (3 - 2) * math.exp(-u)
vfun = lambda u: mfun(u) - 3 * math.exp(-2 * u)
Cfun = lambda u: quad(lambda r: math.exp(-(u - r)) * vfun(r), 0, u)[0]
close(y @ a - (y @ p) * a.sum(), Cfun(T), 1e-7, "Cov(X,Z)")
close(b.sum() - a.sum() ** 2, 2 * quad(Cfun, 0, T)[0], 1e-7, "Var Z")

# --- 例題: 道を手で作る ---
E = {1: [0.8, 1.0, 0.6, 9.0], 2: [0.9, 1.2]}
x, t, c_, R = 0, 0.0, {1: 0, 2: 0}, {1: E[1][0], 2: E[2][0]}
hist = []
for _ in range(4):
    a_ = {1: 2.0, 2: float(x)}
    j = min((i for i in a_ if a_[i] > 0), key=lambda i: R[i] / a_[i])
    dt = R[j] / a_[j]
    for i in R:
        R[i] -= a_[i] * dt
    t += dt
    x += 1 if j == 1 else -1
    c_[j] += 1
    R[j] = E[j][c_[j]]
    hist.append((round(t, 9), j, x))
ok(hist == [(0.4, 1, 1), (0.9, 1, 2), (1.1, 2, 1), (1.2, 1, 2)], f"trace {hist}")
# --- 例題: 2個の分子 ---
k1, k2, T = 1.3, 0.6, 0.9
P = expm(generator([(0,), (1,), (2,)], [((-1,), lambda s: k1 * s[0]), ((1,), lambda s: k2 * (2 - s[0]))]) * T)[2]
q = k2 / (k1 + k2) + k1 / (k1 + k2) * math.exp(-(k1 + k2) * T)
for i, v_ in enumerate(((1 - q) ** 2, 2 * q * (1 - q), q * q)):
    close(P[i], v_, 1e-12, "two molecules")
# --- 例題: 変換の鎖の共分散 ---
k, al, be = 2.0, 0.7, 1.9
Am = np.array([[-al, 0], [al, -be]])
Sig = solve_continuous_lyapunov(Am, -k * np.array([[2.0, -1], [-1, 2]]))
ok(np.allclose(Sig, np.diag([k / al, k / be])), "chain covariance")
# --- 階層の式: Lf = a(x)(6-4x) ---
for y in range(0, 50):
    a_ = y * (y - 1) / 2
    ok(a_ * (6 - 4 * y) == -2 * y * (y - 1) * (y - 2) - y * (y - 1), "factorial hierarchy")
# --- 巡回と酵素の定常分布 ---
check_product([((1, 0, 0), (0, 1, 0), 2), ((0, 1, 0), (0, 0, 1), 5), ((0, 0, 1), (1, 0, 0), 3)],
              [F(1, 2), F(1, 5), F(1, 3)], 5)
k1_, k2_, k3_, k4_ = 2, 3, 5, 7
check_product([((1, 1, 0, 0), (0, 0, 1, 0), k1_), ((0, 0, 1, 0), (1, 1, 0, 0), k2_),
               ((0, 0, 1, 0), (1, 0, 0, 1), k3_), ((1, 0, 0, 1), (0, 0, 1, 0), k4_)],
              [1, F(k2_, k1_), 1, F(k3_, k4_)], 4)
ok(deficiency(rev((1, 1, 0, 0), (0, 0, 1, 0)) + rev((0, 0, 1, 0), (1, 0, 0, 1))) == (3, 1, 2, 0, True), "enzyme")

# --- 例題: ポアソン分布は保たれるか ---
lam, k, d, T = 2.5, 3.0, 0.8, 1.1
st = [(i,) for i in range(80)]
pois = lambda m: np.array([math.exp(-m + i * math.log(m) - math.lgamma(i + 1)) for i in range(80)])
pt = pois(lam) @ expm(generator(st, bd(k, d)) * T)
ok(np.allclose(pt, pois(k / d + (lam - k / d) * math.exp(-d * T)), atol=1e-10), "Poisson preserved")
lam, cc, h_ = 2.0, 1.0, 1e-4
st = [(i,) for i in range(40)]
pt = pois(lam)[:40] @ expm(generator(st, dim(cc)) * h_)
y = np.arange(40)
F1, F2 = pt @ y, pt @ (y * (y - 1))
close((F2 - F1**2) / h_, -cc * lam**2, 5e-3, "sub-Poisson derivative")
# --- 不足数 = dim(Im I ∩ Ker B) ---
for rx in (rev((1, 1, 0), (0, 0, 1)), [((0,), (1,)), ((2,), (0,))], rev((0,), (1,)) + rev((2,), (3,))):
    comps = sorted({c_ for r_ in rx for c_ in r_})
    B = np.array(comps).T
    I = np.zeros((len(comps), len(rx)))
    for j, (a_, b_) in enumerate(rx):
        I[comps.index(b_), j] += 1
        I[comps.index(a_), j] -= 1
    ok(np.linalg.matrix_rank(I) - np.linalg.matrix_rank(B @ I) == deficiency(rx)[3], "deficiency formula")

# --- 例題: テレグラフモデルのファノ因子（打ち切った CME の定常解） ---
kon, koff, k, d = 0.7, 1.1, 4.0, 1.0
NM = 40
st = [(g, n) for g in (0, 1) for n in range(NM)]
rx = [((1, 0), lambda s: kon * (1 - s[0])), ((-1, 0), lambda s: koff * s[0]),
      ((0, 1), lambda s: k * s[0] if s[1] < NM - 1 else 0), ((0, -1), lambda s: d * s[1])]
Q = generator(st, rx).T.copy()
Q[0, :] = 1
rhs_ = np.zeros(len(st))
rhs_[0] = 1
p = np.linalg.solve(Q, rhs_)
y = np.array([s_[1] for s_ in st])
mn = p @ y
close(mn, k * kon / (kon + koff) / d, 1e-9, "telegraph mean")
close((p @ y**2 - mn**2) / mn, 1 + k * koff / ((kon + koff) * (kon + koff + d)), 1e-8, "telegraph fano")
# --- 例題: 結合と解離 ---
S = [(2, 2, 0), (1, 1, 1), (0, 0, 2)]
for xb in ((1, 2, 1), (2, 1, 1)):
    w_ = [F(xb[0] ** a * xb[1] ** b * xb[2] ** c_, math.factorial(a) * math.factorial(b) * math.factorial(c_))
          for a, b, c_ in S]
    ok([q_ / sum(w_) for q_ in w_] == [F(2, 7), F(4, 7), F(1, 7)], "binding")
    check_product([((1, 1, 0), (0, 0, 1), 1), ((0, 0, 1), (1, 1, 0), 2)], list(xb), 5)

# --- 定理(積の形) の (H1) を外す例: 分解の率が分子数によらないと幾何分布 ---
kg, dg = F(2), F(5)
pg = lambda x: (1 - kg / dg) * (kg / dg) ** x if x >= 0 else F(0)
for x in range(20):
    inflow = (kg * pg(x - 1) if x >= 1 else F(0)) + dg * pg(x + 1)
    outflow = (kg + (dg if x >= 1 else 0)) * pg(x)
    ok(inflow == outflow, "geometric stationary")

# --- 追加: 反応の回数の平均、変換の鎖の全時刻の分布、補題の (H3)、不足数の (H2) ---
kk, dd, tt = 3.0, 0.7, 1.9
ss = np.linspace(0, tt, 20001)
vals = dd * (kk / dd) * (1 - np.exp(-dd * ss))
close(np.sum((vals[1:] + vals[:-1]) / 2) * (ss[1] - ss[0]), kk * tt - kk / dd * (1 - math.exp(-dd * tt)), 1e-7, "E N2")
def chain_u(a, b, mA, mB):
    if a < 0 or b < 0:
        return 0.0
    return math.exp(-mA - mB) * mA**a / math.factorial(a) * mB**b / math.factorial(b)
kk, al, be, mA, mB = 2.0, 1.3, 0.8, 0.9, 0.4
for a in range(6):
    for b in range(6):
        u = lambda da, db: chain_u(a + da, b + db, mA, mB)
        lhs = (kk - al * mA) * (u(-1, 0) - u(0, 0)) + (al * mA - be * mB) * (u(0, -1) - u(0, 0))
        r_ = kk * (u(-1, 0) - u(0, 0)) + al * ((a + 1) * u(1, -1) - a * u(0, 0)) + be * ((b + 1) * u(0, 1) - b * u(0, 0))
        close(lhs, r_, 1e-12, "chain CME")
for x in range(1, 25):
    ok(F(1, 2**x) * 2 * 4**(x - 1) == F(1, 2**(x + 1)) * 4**x == 2**(x - 1), "explosive detailed balance")
ok(F(2, 2) + sum(F(3, 3 * 4**x) for x in range(1, 60)) < F(4, 3), "explosion time bound")
for u_ in (1, 2, 3):
    ok(6 - 11 * u_ + 6 * u_**2 - u_**3 == 0, "three equilibria")
    ok(F(u_) != F(6, 11), "not complex balanced")

print(f"OK: {n_checks} checks passed")
