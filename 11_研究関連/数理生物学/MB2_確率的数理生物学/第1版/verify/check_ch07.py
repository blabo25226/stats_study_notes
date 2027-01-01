"""MB2 第7章（有限状態射影）の本文と解答の数値・恒等式・反例を確かめる。不一致なら非0で終わる。

方法は本文の式の写し直しを避け、次を使う。行列指数関数（scipy）、大きな箱の常微分方程式の数値解、
ポアソン分布などの厳密な分布、定常方程式の連立一次方程式。
"""
import math

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve
from scipy.integrate import solve_ivp
from scipy.linalg import expm
from scipy.stats import poisson

rng = np.random.default_rng(7)


def close(a, b, tol=1e-9):
    assert np.all(np.abs(np.asarray(a) - np.asarray(b)) <= tol), (a, b)


def matrix(states, reactions, keep_outflow=True):
    """states 上の A（列が出発点）。reactions は (nu, a)。keep_outflow=False は反射。"""
    idx = {s: i for i, s in enumerate(states)}
    A = np.zeros((len(states), len(states)))
    out = np.zeros(len(states))
    for s, i in idx.items():
        for nu, a in reactions:
            r = a(s)
            if r == 0:
                continue
            t = s + nu
            if t in idx:
                A[idx[t], i] += r
                A[i, i] -= r
            else:
                out[i] += r
                if keep_outflow:
                    A[i, i] -= r
    return A, out


def stationary(A):
    M = np.vstack([A, np.ones(len(A))])
    rhs = np.zeros(len(A) + 1)
    rhs[-1] = 1
    return np.linalg.lstsq(M, rhs, rcond=None)[0]


# 2状態（例題7.1、仮定(H3)の反例）
al = be = 1.0
pJ = math.exp(-1)
p0 = 0.5 * (1 + math.exp(-2))
P = expm(np.array([[-al, be], [al, -be]]))
close(P[:, 0], [p0, 1 - p0])
w = 1 - pJ
D = p0 - pJ
close(round(pJ, 4), 0.3679)
close(round(w, 4), 0.6321)
close(round(p0, 4), 0.5677)
close(round(D, 4), 0.1998, 1e-4)
close(abs(p0 - pJ) + abs(1 - p0), w)
close(abs(p0 - pJ) + abs((1 - p0) - w), 2 * D)
assert p0 < 1.0  # 反射した解は 1 で、下界でない

# 下界と足りない分の等式（非爆発の4つの系、真の値は大きな箱の数値解）
models = {
    "birth-death": [(1, lambda x: 10.0), (-1, lambda x: 1.0 * x)],
    "dimer": [(1, lambda x: 6.0), (-2, lambda x: 0.3 * x * (x - 1))],
    "feedback": [(1, lambda x: 1 + 9 * x**2 / (100 + x**2)), (-1, lambda x: 1.0 * x)],
    "sis": [(1, lambda x: 0.15 * x * max(30 - x, 0)), (-1, lambda x: 1.0 * x)],
}
for name, reac in models.items():
    big = list(range(0, 90))
    Ab, _ = matrix(big, reac)
    for J in (list(range(0, 12)), list(range(3, 17)), list(range(0, 25))):
        AJ, b = matrix(J, reac)
        mu = np.zeros(90)
        mu[5] = 0.7
        mu[20] = 0.3  # 箱の外にも重み
        muJ = mu[J]
        prev_w = None
        for t in (0.0, 0.4, 1.5, 4.0):
            truth = expm(Ab * t) @ mu
            close(truth.sum(), 1.0, 1e-9)
            pj = expm(AJ * t) @ muJ
            wJ = 1 - pj.sum()
            assert pj.min() > -1e-12 and np.all(pj <= truth[J] + 1e-10), name
            full = np.zeros(90)
            full[J] = pj
            close(np.abs(truth - full).sum(), wJ, 1e-8)
            D = (truth[J] - pj).sum()
            exit_truth = 1 - truth[J].sum()
            close(np.abs(truth[J] - pj).sum() + abs(exit_truth - wJ), 2 * D, 1e-8)
            assert D <= wJ + 1e-12
            # 不足量の微分は端からの流出
            h = 1e-5
            dw = (-(expm(AJ * (t + h)) @ muJ).sum() + (expm(AJ * (t - h)) @ muJ).sum()) / (2 * h)
            close(dw, b @ pj, 1e-4)
            assert prev_w is None or wJ >= prev_w - 1e-12
            prev_w = wJ
            # 観測量（定理7.obs）
            for f in (lambda x: (x >= 10).astype(float), lambda x: np.cos(x)):
                fx = f(np.array(big, float))
                Ef = fx @ truth
                s = fx[J] @ pj
                assert s + fx.min() * wJ - 1e-9 <= Ef <= s + fx.max() * wJ + 1e-9
    # 箱を広げると単調に増える
    pa = expm(matrix(list(range(12)), reac)[0] * 1.5)[:, 3]
    pb = expm(matrix(list(range(25)), reac)[0] * 1.5)[:, 3]
    assert np.all(pb[:12] >= pa - 1e-12)

# 一方向の鎖: 箱の中の不足は増えて減る
chain = [(1, lambda x: 1.0 if x < 3 else 0.0)]
full = [0, 1, 2, 3]
Af, _ = matrix(full, chain)
AJ, _ = matrix([0, 2], chain)
Ds = [(expm(Af * t)[[0, 2], 0] - expm(AJ * t)[:, 0]).sum() for t in (0.5, 2.0, 12.0)]
assert Ds[1] > Ds[0] and Ds[2] < 0.01

# 純出生: w = P(Po(kt)>N)
AJ, _ = matrix(list(range(5)), [(1, lambda x: 2.0)])
close(1 - expm(AJ)[:, 0].sum(), poisson.sf(4, 2))
close(expm(AJ)[:, 0], poisson.pmf(np.arange(5), 2))
assert poisson.sf(3, 2) > 0.1 >= poisson.sf(4, 2)
close(round(poisson.sf(3, 2), 4), 0.1429)
close(round(poisson.sf(4, 2), 4), 0.0527)

# 爆発（反例7.explode）: w は爆発確率に近づき、0 にならない
boom = [(1, lambda x: 0.5 * x * (x - 1))]  # c=1
ws = []
for n in (20, 80, 320):
    AJ, _ = matrix(list(range(2, n + 1)), boom)
    ws.append(1 - expm(AJ * 2.0)[:, 0].sum())
assert ws[0] > ws[1] > ws[2] > 0.3 and ws[1] - ws[2] < 0.03

# 一様化（例題7.unif）
AJ, _ = matrix([0, 1], [(1, lambda x: 1.0), (-1, lambda x: 1.0 * x)])
close(AJ, [[-1, 1], [1, -2]])
Lam = 2.0
R = np.eye(2) + AJ / Lam
close(R, [[0.5, 0.5], [0.5, 0]])
t = 0.5
v = np.array([1.0, 0])
s = sum(poisson.pmf(k, Lam * t) * np.linalg.matrix_power(R, k) @ v for k in range(4))
close(np.round(s, 4), [0.6668, 0.2453], 1.01e-4)
close(round(1 - s.sum(), 4), 0.0879, 1e-4)
close(round(poisson.sf(3, 1), 4), 0.0190)
ex = expm(AJ * t) @ v
assert np.all(s <= ex) and np.abs(ex - s).sum() <= poisson.sf(3, 1)
# ランダムな箱と分割でも下界と誤差の上界が成り立つ
for _ in range(30):
    k, d, t = rng.uniform(1, 8), rng.uniform(0.2, 2), rng.uniform(0.1, 3)
    n = int(rng.integers(3, 15))
    AJ, _ = matrix(list(range(n)), [(1, lambda x: k), (-1, lambda x: d * x)])
    Lam = -AJ.diagonal().min() * rng.uniform(1, 1.5)
    R = np.eye(n) + AJ / Lam
    assert R.min() >= -1e-12
    K, M = int(rng.integers(1, 10)), int(rng.integers(1, 5))
    S = sum(poisson.pmf(i, Lam * t / M) * np.linalg.matrix_power(R, i) for i in range(K + 1))
    v = rng.random(n)
    approx = np.linalg.matrix_power(S, M) @ v
    ex = expm(AJ * t) @ v
    assert np.all(approx >= -1e-12) and np.all(approx <= ex + 1e-10)
    assert np.abs(ex - approx).sum() <= M * poisson.sf(K, Lam * t / M) * v.sum() + 1e-9
assert math.exp(-1.5) * (1 - 1.5) < 0  # Λ が小さすぎる例

# 例題: 事前の上界
reac = models["feedback"]
AJ, _ = matrix(list(range(40)), reac)
w10 = 1 - expm(AJ * 10)[:, 0].sum()
bound = (1 + 10 * 2**18) / 2**40
assert w10 <= bound < 2**-18 < 4e-6 and w10 > -1e-12
x = np.arange(200)
h = 2.0**x[:60] * (10 - x[:60] / 2)
assert h.max() == 2**18 and set(np.flatnonzero(h == h.max())) == {18, 19}
h2 = 2.0**x[:60] * (11 - x[:60] / 2)
assert h2.max() == 2**20 and set(np.flatnonzero(h2 == h2.max())) == {20, 21}
# 定常分布と裾
lam = 1 + 9 * x**2 / (100 + x**2)
logw = np.concatenate([[0], np.cumsum(np.log(lam[:-1]) - np.log(x[1:]))])
pi = np.exp(logw - logw.max())
pi /= pi.sum()
assert pi @ np.minimum(2.0**x, 1e300) <= 2**20 and pi[40:].sum() <= 2**-20 < 1e-6
piN = pi[:40] / pi[:40].sum()
AR, _ = matrix(list(range(40)), reac, keep_outflow=False)
close(stationary(AR), piN, 1e-10)
assert piN[39] < 1e-11 and pi[40:].sum() <= piN[39] / 3
close(np.abs(pi - np.concatenate([piN, np.zeros(160)])).sum(), 2 * pi[40:].sum(), 1e-14)

# リヤプノフの反例: LV<=1/4 だが平均が発散
n = np.arange(1, 2000)
lamc = ((np.arange(2000) + 1) / (np.arange(2000) + 2)) ** 2
pic = 1.0 / (np.arange(2000) + 1) ** 2
close(pic[:-1] * lamc[:-1], pic[1:] * 1.0, 1e-15)
assert lamc[0] == 0.25 and np.all(lamc[1:] - 1 <= 0)
partial = [np.sum(np.arange(m, dtype=float) * (1.0 / (np.arange(m, dtype=float) + 1) ** 2)) for m in (10**3, 10**5)]
assert partial[1] - partial[0] > 4

# 偶数だけ戻る鎖
def parity(N, redirect=None):
    A = np.zeros((N + 1, N + 1))
    for i in range(N + 1):
        if i < N:
            A[i + 1, i] += 1
            A[i, i] -= 1
        elif redirect is not None:
            A[redirect, i] += 1
            A[i, i] -= 1
        if i >= 2 and i % 2 == 0:
            A[0, i] += 1
            A[i, i] -= 1
    return A


def pi_par(m):
    return 0.25 * 0.5 ** (np.arange(m) // 2)


close(pi_par(200).sum(), 1.0, 1e-12)
close(stationary(parity(60, redirect=0))[:20], pi_par(20), 1e-6)
for N in (5, 11, 31):
    pN = stationary(parity(N))
    close(pN, np.eye(N + 1)[N], 1e-7)
    d = np.abs(pi_par(N + 1) - np.eye(N + 1)[N]).sum() + pi_par(400)[N + 1:].sum()
    close(d, 2 * (1 - pi_par(N + 1)[N]), 1e-12)
for N in (5, 31):
    close(stationary(parity(N, redirect=0)), pi_par(N + 1) / pi_par(N + 1).sum(), 1e-7)
close(parity(5), parity(5, redirect=5))  # N に戻すのは反射と同じ

# 消失（定理7.vanish）と (H3) の反例
AJ, _ = matrix(list(range(8)), models["birth-death"])
assert np.abs(expm(AJ * 5000)).max() < 1e-8
AJ, _ = matrix(list(range(8)), [(1, lambda x: 1.0 * x), (-1, lambda x: 1.0 * x)])
lim = expm(AJ * 2000)[0, 3]
close(lim, 1 - 3 / 8, 1e-6)  # 対称な単純ウォークの破産確率（上端8）

# 演習
AJ, b = matrix([0, 1, 2], [(1, lambda x: 3.0), (-2, lambda x: x * (x - 1.0))])
close(AJ, [[-3, 0, 2], [3, -3, 0], [0, 3, -5]])
close(b, [0, 0, 3])
pA = expm(np.array([[-2.0, 1.0], [2.0, -1.0]]) * 0.5)[0, 0]
close(pA, 1 / 3 + 2 / 3 * math.exp(-1.5))
close(round(pA, 4), 0.4821)
close(round(pA - math.exp(-1), 4), 0.1142)
AR, _ = matrix([0, 1, 2, 3], [(1, lambda x: 2.0), (-1, lambda x: 1.0 * x)], keep_outflow=False)
close(stationary(AR), np.array([3, 6, 6, 4]) / 19)
assert poisson.sf(3, 2) <= 4 / 19
# B1, B2
AJ, _ = matrix(list(range(10)), models["dimer"])
Ab, _ = matrix(list(range(90)), models["dimer"])
for t in (0.5, 1.0, 3.0):
    pj = expm(AJ * t)[:, 2]
    tr = expm(Ab * t)[:, 2]
    wJ = 1 - pj.sum()
    tl = np.zeros(90)
    tl[:10] = pj / (1 - wJ)
    assert np.abs(tr - tl).sum() <= 2 * wJ + 1e-10
    assert wJ <= poisson.sf(9 - 2, 6 * t) + 1e-12 <= (2 + 6 * t) / 10 + 1e-12
assert 0.20 * 0.10 > (0.05 + 0.01) * (0.03 + 0.01)
# C1
c = 1 / 20
m, p = 2.0, 100.0
assert math.isclose(m + c * p, 7.0) and min(999 + 1, c * (19999 + 1)) == 1000
# C2
lam_, de = 1.3, 0.7
q = lam_ / (lam_ + de)
for N in (1, 4, 9):
    A = np.zeros((N + 1, N + 1))
    for i in range(N + 1):
        if i < N:
            A[i + 1, i] += lam_
            A[i, i] -= lam_
        if i >= 1:
            A[0, i] += de
            A[i, i] -= de
    pn = stationary(A)
    close(pn[:N], (1 - q) * q ** np.arange(N))
    close(pn[N], q**N)
    close(np.abs(pn - (1 - q) * q ** np.arange(N + 1)).sum() + q ** (N + 1), 2 * q ** (N + 1))

# 準定常分布と、定常分布の制限の違い（7.7.1節）
AJ, _ = matrix([0, 1], [(1, lambda x: 1.0), (-1, lambda x: 1.0 * x)])
v = expm(AJ * 40) @ np.array([1.0, 0])
close(v / v.sum(), [(5**0.5 - 1) / 2, (3 - 5**0.5) / 2], 1e-9)
close(poisson.pmf([0, 1], 1) / poisson.cdf(1, 1), [0.5, 0.5])

# D1: 指数型 V=2^(x1+x2) の定数 C と、2つの切り方の差
C = 2**40 + 2**36
h_max = max(2.0 ** (i + j) * (20 / (1 + j * j) + 20 / (1 + i * i) + 1 - (i + j) / 2)
            for i in range(200) for j in range(200))
assert 0 < h_max <= C
assert abs(C / 2**41 - 0.53) < 0.005 and abs(C / 2**51 - 5.2e-4) < 1e-5 and abs(C / 2**61 - 5.1e-7) < 1e-8


def toggle(N, redirect):
    n = N + 1
    r, c, val = [], [], []
    for i in range(n):
        for j in range(n):
            y = i * n + j
            for k, l, rate in ((i + 1, j, 20 / (1 + j * j)), (i, j + 1, 20 / (1 + i * i)),
                               (i - 1, j, i), (i, j - 1, j)):
                if rate == 0:
                    continue
                if k > N or l > N:
                    if not redirect:
                        continue
                    k, l = 0, 0
                x = k * n + l
                if x != y:
                    r += [x, y]
                    c += [y, y]
                    val += [rate, -rate]
    A = sp.csr_matrix((val, (r, c)), shape=(n * n, n * n)).tolil()
    A[0, :] = np.ones(n * n)
    rhs = np.zeros(n * n)
    rhs[0] = 1
    out = np.zeros((91, 91))
    out[:n, :n] = spsolve(A.tocsc(), rhs).reshape(n, n)
    return out


ref = toggle(90, False)
res = {N: (toggle(N, False), toggle(N, True)) for N in (15, 30, 40, 50, 60)}
diff = {N: np.abs(a - b).sum() for N, (a, b) in res.items()}
close(diff[15], 1.25, 5e-3)
close(diff[30], 0.197, 5e-4)
close(diff[40], 1.3e-3, 5e-5)
close(diff[50], 4.6e-7, 5e-9)
assert diff[60] < 1e-6
close(np.abs(res[15][0] - ref).sum(), 1.58, 5e-3)
close(np.abs(res[30][1] - ref).sum(), 0.204, 5e-4)

print("check_ch07: all passed")
