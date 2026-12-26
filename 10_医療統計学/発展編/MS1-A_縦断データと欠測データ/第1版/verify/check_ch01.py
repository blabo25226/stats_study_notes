"""MS1-A 第1章の本文と解答の数値・反例・恒等式を確かめる。

本文の式を写すだけにせず、有限の分布の全列挙（期待値を厳密な和で計算）と、
差分による微分、積み上げ推定方程式の A^-1 B A^-T の直接計算で、同じ値が出ることを確かめる。
"""
import itertools
import sys

import numpy as np

TOL = 1e-8
count = 0


def close(a, b, tol=TOL, msg=""):
    global count
    count += 1
    assert np.allclose(a, b, atol=tol, rtol=tol), f"{msg}: {a} != {b}"


def expit(t):
    return 1.0 / (1.0 + np.exp(-t))


def enum_moments(values_probs, ndraw):
    """独立な ndraw 個の (値, 確率) の全組を返す。"""
    for combo in itertools.product(values_probs, repeat=ndraw):
        yield [v for v, _ in combo], float(np.prod([p for _, p in combo]))


def var_of(f, dist, ndraw):
    m1 = m2 = 0.0
    for v, p in enum_moments(dist, ndraw):
        x = f(v)
        m1 += p * x
        m2 += p * x * x
    return m2 - m1 * m1, m1


def sandwich(psi, z0, atoms, h=1e-6):
    """atoms: [(obs, prob)]、psi(obs, z) はベクトル。A は差分で作る。"""
    d = len(z0)
    E = lambda z: sum(p * psi(o, z) for o, p in atoms)
    close(E(z0), np.zeros(d), 1e-9, "root")
    A = np.zeros((d, d))
    for k in range(d):
        e = np.zeros(d)
        e[k] = h
        A[:, k] = -(E(z0 + e) - E(z0 - e)) / (2 * h)
    B = sum(p * np.outer(psi(o, z0), psi(o, z0)) for o, p in atoms)
    Ai = np.linalg.inv(A)
    return Ai @ B @ Ai.T, A, B


# ---- 命題1.2 の分散の分解（K=2, n=2 の全列挙。b は2点、eps は2点） ----
sb, se = 1.0, 3.0
bd, ed = [(-sb, 0.5), (sb, 0.5)], [(-se, 0.5), (se, 0.5)]
K, n = 2, 2
m1 = m2 = 0.0
for b, pb in enum_moments(bd, K):
    for e, pe in enum_moments(ed, K * n):
        y = np.mean([b[i] + e[i * n + j] for i in range(K) for j in range(n)])
        m1 += pb * pe * y
        m2 += pb * pe * y * y
rho = sb**2 / (sb**2 + se**2)
close(m2 - m1**2, sb**2 / K + se**2 / (K * n))
close(m2 - m1**2, (sb**2 + se**2) / (K * n) * (1 + (n - 1) * rho))
# 独立性だけを外す反例: b_i = クラスタ内の eps の平均
m1 = m2 = 0.0
for e, pe in enum_moments(ed, K * n):
    b = [np.mean(e[i * n:(i + 1) * n]) for i in range(K)]
    y = np.mean([b[i] + e[i * n + j] for i in range(K) for j in range(n)])
    m1 += pe * y
    m2 += pe * y * y
close(m2 - m1**2, 4 * se**2 / (K * n))
close(se**2 / n / K + se**2 / (K * n), 2 * se**2 / (K * n))

# ---- 例題1.1 ----
v_mu, v_fix, v_iid = 1 / 4 + 9 / 40000, 9 / 40000, 10 / 40000
close(v_mu, 0.250225)
close(v_mu / v_iid, 1000.9)
close(1 + 9999 * 0.1, 1000.9)
close(40000 / 1000.9, 39.964, 1e-4)
close([np.sqrt(v_mu), np.sqrt(v_fix), np.sqrt(v_iid)], [0.5002, 0.015, 0.01581], 1e-4)
close(np.sqrt(2 / 3), 0.8165, 1e-4)
close(0.75 * np.sqrt(2 / 3), 0.612, 1e-3)

# ---- 系1.9: 2点分布の全列挙 ----
K = 4
dist = [(-1.0, 0.5), (1.0, 0.5)]
ev = sum(p * np.sum((np.array(v) - np.mean(v)) ** 2) / K**2 for v, p in enum_moments(dist, K))
close(ev, (K - 1) / K * 1.0 / K)

# ---- 例1.7 と 例1.14 ----
atoms = [((1, np.array([1.0])), 0.5), ((3, np.array([0.0, 0.0, 0.0])), 0.5)]


def theta_eta(eta):
    w = lambda N: N / (1 + (N - 1) * eta)
    num = sum(p * w(o[0]) * o[1].mean() for o, p in atoms)
    den = sum(p * w(o[0]) for o, p in atoms)
    return num / den


close(theta_eta(0.0), 0.25)
close(theta_eta(1.0), 0.5)
for eta in (0.0, 0.3, 0.9):
    close(theta_eta(eta), (1 + 2 * eta) / (4 + 2 * eta))
h = 1e-6
close((theta_eta(h) - theta_eta(-h)) / (2 * h), 3 / 8, 1e-6)
_, A, _ = sandwich(lambda o, z: np.array([o[0] / (1 + (o[0] - 1) * z[1]) * (o[1].mean() - z[0]), z[1]]),
                   np.array([0.25, 0.0]), atoms)
close([A[0, 0], A[0, 1]], [2.0, -0.75], 1e-5)

# ---- 直交性が必要条件でない例（Y=W-Z/2） ----
atoms = [((w - z / 2, z), 0.25) for w in (-1.0, 3.0) for z in (-1.0, 5.0)]
EY = sum(p * o[0] for o, p in atoms)
EZ = sum(p * o[1] for o, p in atoms)
V, A, _ = sandwich(lambda o, z: np.array([o[0] + z[1] - z[0], o[1] - z[1]]), np.array([EY + EZ, EZ]), atoms)
close(A[0, 1], -1.0, 1e-5)
close(V[0, 0], sum(p * (o[0] - EY) ** 2 for o, p in atoms), 1e-5)

# ---- 定理1.15: 一般の有限分布で、A^-1 B A^-T の直接計算と公式を比べる ----
rng = np.random.default_rng(1)
xs = [np.array(v, float) for v in ((1, -1), (1, 0), (1, 1), (1, 2))]
for trial in range(20):
    px = rng.dirichlet(np.ones(4))
    eta0 = rng.normal(0, 0.7, 2)
    ys = [(rng.normal(size=2), rng.uniform(0.2, 0.8)) for _ in xs]
    atoms = []
    for x, p, (vals, q) in zip(xs, px, ys):
        pi = expit(x @ eta0)
        for y, qy in ((vals[0], q), (vals[1], 1 - q)):
            atoms.append(((x, 1, y), p * pi * qy))
            atoms.append(((x, 0, 0.0), p * (1 - pi) * qy))
    theta = sum(p * q_ * v for p, (vals, q) in zip(px, ys) for v, q_ in ((vals[0], q), (vals[1], 1 - q)))

    def psi(o, z):
        x, r, y = o
        pi = expit(x @ z[1:])
        return np.concatenate([[r * y / pi - z[0]], x * (r - pi)])

    V, _, _ = sandwich(psi, np.concatenate([[theta], eta0]), atoms)
    pis = [expit(x @ eta0) for x in xs]
    m = [q * v[0] + (1 - q) * v[1] for v, q in ys]
    EY2 = [q * v[0] ** 2 + (1 - q) * v[1] ** 2 for v, q in ys]
    Vk = sum(p * e / pi for p, e, pi in zip(px, EY2, pis)) - theta**2
    C = sum(p * (1 - pi) * mm * x for p, pi, mm, x in zip(px, pis, m, xs))
    I = sum(p * pi * (1 - pi) * np.outer(x, x) for p, pi, x in zip(px, pis, xs))
    close(V[0, 0], Vk - C @ np.linalg.solve(I, C), 1e-5, "thm ipw")
    assert V[0, 0] <= Vk + 1e-8
    # 演習 C2: 第1成分だけの小さいモデル（真の第2成分が0のとき）
    eta0s = np.array([eta0[0], 0.0])
    pis = [expit(x @ eta0s) for x in xs]
    Vk = sum(p * e / pi for p, e, pi in zip(px, EY2, pis)) - theta**2
    C = sum(p * (1 - pi) * mm * x for p, pi, mm, x in zip(px, pis, m, xs))
    I = sum(p * pi * (1 - pi) * np.outer(x, x) for p, pi, x in zip(px, pis, xs))
    V2 = Vk - C @ np.linalg.solve(I, C)
    V1 = Vk - C[0] ** 2 / I[0, 0]
    assert V2 <= V1 + 1e-10 <= Vk + 2e-10
    count += 1

# ---- 反例1.16 ----
atoms = []
for x, m in ((1.0, -1.0), (2.0, 1.0)):
    atoms += [((x, 1, m), 0.25), ((x, 0, 0.0), 0.25)]


def psi_of(weight):
    def psi(o, z):
        x, r, y = o
        pi = expit(x * z[1])
        return np.array([r * y / pi - z[0], weight(x) * (r - pi)])
    return psi


V_other = sandwich(psi_of(lambda x: 1.0), np.zeros(2), atoms)[0][0, 0]
V_mle = sandwich(psi_of(lambda x: x), np.zeros(2), atoms)[0][0, 0]
V_known = sum(p * (r * y / 0.5) ** 2 for (x, r, y), p in atoms)
close([V_known, V_mle, V_other], [2.0, 1.9, 19 / 9], 1e-5)

# ---- 演習 A1: 2点の積の分布で、平均 2, 6、分散 1, 9、共分散 1.5 ----
r = 1.5 / 3.0
atoms = [((2 + u, 6 + 3 * (r * u + np.sqrt(1 - r * r) * w)), 0.25) for u in (-1, 1) for w in (-1, 1)]
V, _, _ = sandwich(lambda o, z: np.array([o[1] - z[0] * o[0]]), np.array([3.0]), atoms)
close(V[0, 0], 9 / 4, 1e-5)
# 演習 A2
close(2 / 25 + 18 / 400, 0.125)
close(20 / 0.125, 160)
close(20 / 400 * (1 + 15 * 0.1), 0.125)
# 演習 A3
close((2 * 3 + 6) / 3, 4)
close((2 / 3 * 2 * 3 + 1 / 3 * 8 * 6) / (2 / 3 * 2 + 1 / 3 * 8), 5)

# ---- 演習 B1 ----
atoms = []
for x, e, m in ((0, 0.25, 2.0), (1, 0.5, 4.0)):
    for y in (m - 1, m + 1):
        atoms += [((x, 1, y), 0.5 * e * 0.5), ((x, 0, 0.0), 0.5 * (1 - e) * 0.5)]


def psi(o, z):
    x, a, y = o
    e = z[1 + x]
    u = np.zeros(3)
    u[0] = a * y / e - z[0]
    u[1 + x] = a - e
    return u


V, _, _ = sandwich(psi, np.array([3.0, 0.25, 0.5]), atoms)
close(V[0, 0], 4.0, 1e-5)
Vk = sum(p * (a * y / (0.25 if x == 0 else 0.5) - 3) ** 2 for (x, a, y), p in atoms)
close(Vk, 18.0)

# ---- 演習 B2（3点分布） ----
vals, pr = np.array([-1.0, 0.0, 3.0]), np.array([0.5, 0.3, 0.2])
mu = pr @ vals
mk = {k: pr @ (vals - mu) ** k for k in (2, 3, 4, 6)}
atoms = list(zip(vals, pr))
V, A, _ = sandwich(lambda y, z: np.array([(y - z[1]) ** 2 - z[0], y - z[1]]), np.array([mk[2], mu]), atoms)
close(A[0, 1], 0.0, 1e-5)
close(V[0, 0], mk[4] - mk[2] ** 2, 1e-4)
V, A, _ = sandwich(lambda y, z: np.array([(y - z[1]) ** 3 - z[0], y - z[1]]), np.array([mk[3], mu]), atoms)
close(A[0, 1], 3 * mk[2], 1e-4)
close(V[0, 0], mk[6] - mk[3] ** 2 - 6 * mk[2] * mk[4] + 9 * mk[2] ** 3, 1e-3)

# ---- 演習 B2(b) の例外: {-1,0,1} の一様分布では mu を推定しても分散が同じ ----
vals3 = np.array([-1.0, 0.0, 1.0])
m2_, m4_, m6_ = (np.mean(vals3**k) for k in (2, 4, 6))
close(m4_, 1.5 * m2_**2)
atoms = [(y, 1 / 3) for y in vals3]
V, A, _ = sandwich(lambda y, z: np.array([(y - z[1]) ** 3 - z[0], y - z[1]]), np.array([0.0, 0.0]), atoms)
close(A[0, 1], 3 * m2_, 1e-4)
close([V[0, 0], m6_], [2 / 3, 2 / 3], 1e-4)

# ---- 反例1.11: U_eta が theta を含むと式(影響関数)の分散が合わない ----
atoms = [((y, z), 0.25) for y in (-1.0, 3.0) for z in (0.0, 4.0)]
EY, EZ, vy, vz = 1.0, 2.0, 4.0, 4.0
V, A, B = sandwich(lambda o, t: np.array([o[0] + t[1] - t[0], o[1] + t[0] / 2 - t[1]]),
                   np.array([2 * (EY + EZ), EY + 2 * EZ]), atoms)
close(A, [[1, -1], [-0.5, 1]], 1e-5)
close(V[0, 0], 4 * (vy + vz), 1e-5)
Gam = A[0, 1] / A[1, 1]
close((B[0, 0] - 2 * Gam * B[0, 1] + Gam**2 * B[1, 1]) / A[0, 0] ** 2, vy + vz, 1e-5)

# ---- 演習 B3 ----
ev = np.array([10, 20, 30, 40.0])
p = ev.sum() / 400
S = ev - 100 * p
vs = (S**2).sum() / 400**2
vn = p * (1 - p) / 400
close([p, vs, vn, vs / vn], [0.25, 0.003125, 0.00046875, 20 / 3])
close(np.sqrt([vs, vn, vs * 4 / 3]), [0.0559, 0.02165, 0.06455], 1e-3)
close(3.182 * np.sqrt(vs * 4 / 3), 0.2054, 1e-3)

# ---- 演習 B4 ----
def th(eta):
    w = lambda N: N / (1 + (N - 1) * eta)
    return (w(2) * 1 + w(4) * 3) / (w(2) + w(4))


close([th(0), th(0.5), th(1)], [7 / 3, 23 / 11, 2])
for eta in (0.0, 0.4, 0.8):
    close((th(eta + 1e-6) - th(eta - 1e-6)) / 2e-6, -8 / (3 + 5 * eta) ** 2, 1e-6)
atoms = [((2, 1.0), 0.5), ((4, 3.0), 0.5)]
_, A, _ = sandwich(lambda o, z: np.array([o[0] / (1 + (o[0] - 1) * z[1]) * (o[1] - z[0]), z[1]]),
                   np.array([7 / 3, 0.0]), atoms)
close([A[0, 0], A[0, 1], -A[0, 1] / A[0, 0]], [3.0, 8 / 3, -8 / 9], 1e-4)

# ---- 演習 C1 ----
g = lambda z: z / np.sqrt(1 + z * z)
atoms = [(-0.75, 4 / 7), (4 / 3, 3 / 7)]
psi = lambda y, z: np.array([g((y - z[0]) / z[1]), z[1] - 1.0])
_, A, _ = sandwich(psi, np.array([0.0, 1.0]), atoms)
close(A[0, 0], 337 / 875, 1e-5)
close(A[0, 1], -12 / 125, 1e-5)
close(-A[0, 1] / A[0, 0], 84 / 337, 1e-4)


def root(eta):
    lo, hi = -0.5, 0.5
    for _ in range(100):
        mid = (lo + hi) / 2
        if sum(p * g((y - mid) / eta) for y, p in atoms) > 0:
            lo = mid
        else:
            hi = mid
    return lo


close((root(1 + 1e-5) - root(1 - 1e-5)) / 2e-5, 84 / 337, 1e-5)
atoms = [(-2.0, 0.2), (0.0, 0.6), (2.0, 0.2)]
_, A, _ = sandwich(psi, np.array([0.0, 1.0]), atoms)
close(A[0, 1], 0.0, 1e-6)
assert A[0, 0] > 0

# ---- 演習 C3 ----
sb2, s2 = 1.0, 9.0
Ns = np.array([1, 9])
tau = sb2 + s2 / Ns


def V(w):
    return 0.5 * np.sum(w**2 * tau) / (0.5 * np.sum(w)) ** 2


close(V(np.array([1.0, 1.0])), 6.0)
close(V(Ns.astype(float)), 86 / 25)
opt = Ns / (s2 + Ns * sb2)
close(V(opt), 10 / 3)
for w in rng.uniform(0.01, 1, (500, 2)):
    assert V(w) >= 10 / 3 - 1e-12
# 全列挙でも確かめる（b と eps を2点分布にすると Ybar の分散は tau と同じ）
for N in (1, 9):
    v = sum(pb * pe * (b[0] + np.mean(e)) ** 2
            for b, pb in enum_moments([(-1.0, 0.5), (1.0, 0.5)], 1)
            for e, pe in enum_moments([(-3.0, 0.5), (3.0, 0.5)], N))
    close(v, sb2 + s2 / N)

# ---- 反例1.8 の分散の条件: E N は有限、E N^2 は発散（部分和） ----
k = np.arange(1, 10**6 + 1, dtype=float)
assert np.sum(k**-2) < 1.645 and np.sum(1 / k) > 14
count += 1
# ---- 例題1.2 ----
ni, si = np.array([2, 4, 4.0]), np.array([6, 16, 28.0])
th_ = si.sum() / ni.sum()
U = si - ni * th_
close(U, [-4, -4, 8])
close((U**2).mean() / (ni.mean() ** 2 * 3), 0.96)
close((U**2).sum() / ni.sum() ** 2, 0.96)
ybar = si / ni
close(ybar.mean(), 14 / 3)
close(((ybar - ybar.mean()) ** 2).sum() / 9, 78 / 81)

# ---- 反例1.17（仮定を1つずつ外す）: 母集団の量を和で計算 ----
# (a) MAR を外す: pi_hat -> P(R=1)=1/2
ERY = sum(0.5 * q * y for y, q in ((1, 0.75), (0, 0.25)))
close(0.5 * 0.75 + 0.5 * 0.25, 0.5)
close(ERY / 0.5, 0.75)
# (b) モデルを外す: 母集団のスコアの根を二分法で
score = lambda e: 0.5 * (1 * (0.75 - expit(e)) + 2 * (0.375 - expit(2 * e)))
lo, hi = -3.0, 3.0
for _ in range(100):
    mid = (lo + hi) / 2
    lo, hi = (mid, hi) if score(mid) > 0 else (lo, mid)
close(lo, 0.0, 1e-9)
close(0.5 * 0.75 * 1 / expit(lo * 1) + 0.5 * 0.375 * 0 / expit(lo * 2), 0.75)
# (c) 有界性を外す: E[1+e^{2X}] の打ち切った積分が限りなく大きくなる
trunc = [1 - np.exp(-L) + (np.exp(L) - 1) for L in (5, 10, 20)]
assert trunc[0] < trunc[1] < trunc[2] and trunc[2] > 1e8
count += 1

# ---- 演習1.D1: オイラー法の中心の偏りは Δ の程度 ----
theta, s2 = 1.7, 0.8
for D in (1e-2, 1e-3):
    bias_th = -np.expm1(-theta * D) / D - theta
    bias_s = s2 * (-np.expm1(-2 * theta * D)) / (2 * theta * D) - s2
    close(bias_th / D, -theta**2 / 2, 2 * theta**3 * D / 6)
    close(bias_s / D, -s2 * theta, 2 * s2 * theta**2 * D)
print(f"OK: {count} checks")
sys.exit(0)
