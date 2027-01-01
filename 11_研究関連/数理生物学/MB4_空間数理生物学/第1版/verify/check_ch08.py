"""第8章の本文・解答の数値と恒等式を、本文の式を写すのとは別の方法で確かめる。

(2) は小さい系の生成行列、(3) は連立一次方程式の直接解、(5) はクロネッカー積で解いた
リヤプノフの方程式と空間全体の共分散、(7) は切り捨てを入れた数値の根、を使う。
不一致があれば非0で終わる。
"""
import json
import math
from itertools import product
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.linalg import expm, solve_continuous_lyapunov
from scipy.special import i0e

HERE = Path(__file__).resolve().parent


def close(a, b, tol=1e-9, msg=""):
    assert abs(a - b) <= tol * max(1.0, abs(b)), (msg, a, b)


def Qmat(d, M, h, D, factor=2.0):
    """差の過程の生成行列（方向ごとの速さ factor*D/h^2）を総当たりで作る。"""
    sites = list(product(range(M), repeat=d))
    ix = {s: i for i, s in enumerate(sites)}
    Q = np.zeros((len(sites), len(sites)))
    for s in sites:
        for a in range(d):
            for sg in (1, -1):
                t = list(s)
                t[a] = (t[a] + sg) % M
                Q[ix[s], ix[tuple(t)]] += factor * D / h**2
                Q[ix[s], ix[s]] -= factor * D / h**2
    return Q


def direct(d, M, L=1.0, D=1.0, k=1.0):
    h = L / M
    Q = Qmat(d, M, h, D)
    A = -Q.copy()
    A[0, 0] += k / h**d
    T = np.linalg.solve(A, np.ones(len(Q)))
    return T, T.mean(), T[0]


def H(d, M, L=1.0, D=1.0):
    """固有値の和（本文の式）。"""
    h = L / M
    s = np.sin(np.pi * np.arange(M) / M) ** 2
    t = s
    for _ in range(d - 1):
        t = np.add.outer(t, s)
    return float(np.sum(h**2 / (8 * D * t.ravel()[1:])))


# ---- 定理8.8（平均時間）と系
for d, Ms in ((1, (2, 3, 4, 7, 16)), (2, (2, 3, 5, 8)), (3, (2, 3, 4, 6))):
    for M in Ms:
        for L, D, k in ((1.0, 1.0, 1.0), (2.0, 0.7, 0.3)):
            T, mean, T0 = direct(d, M, L, D, k)
            close(mean, L**d / k + H(d, M, L, D), 1e-8, "T_h")
            close(T0, L**d / k, 1e-8, "T(0)")
# 2個の粒子の全系（位置の組＋吸収）を直接解いて、差の過程への集約を確かめる
for d, M in ((1, 5), (2, 3)):
    h, D, k = 1.0 / M, 1.0, 1.0
    single = Qmat(d, M, h, D, factor=1.0)
    n = len(single)
    full = np.kron(single, np.eye(n)) + np.kron(np.eye(n), single)
    A = -full
    for i in range(n):
        A[i * n + i, i * n + i] += k / h**d
    close(np.linalg.solve(A, np.ones(n * n)).mean(), 1.0 / k + H(d, M), 1e-8, "full")
# 例
for M in (4,):
    h = 1.0 / M
    close(H(1, M), 5 * h**2 / 8, msg="ex M=4")
    Q = Qmat(1, 4, h, 1.0)
    g = np.linalg.solve(Q[1:, 1:], -np.ones(3))
    for a, b in zip(g, (3 * h**2 / 4, h**2, 3 * h**2 / 4)):
        close(a, b, msg="g")
close(H(1, 2), 0.25 / 8, msg="M=2")
for M in (2, 3, 10, 50):
    close(H(1, M), (1 - (1 / M) ** 2) / 24, msg="d=1")
# 表8.2
table = {1: (0.0391, 0.0410, 0.0415, 0.0416, 0.0417), 2: (0.134, 0.190, 0.245, 0.300, 0.355),
         3: (0.395, 0.898, 1.91, 3.93, 7.97)}
for d, vals in table.items():
    for M, v in zip((4, 8, 16, 32, 64), vals):
        assert abs(H(d, M) - v) <= 0.5 * 10 ** (-(4 if d == 1 else (3 if d == 2 or M < 16 else 2))) + 1e-12, (d, M, H(d, M), v)
close(math.log(2) / (4 * math.pi), 0.055, 5e-3)
# d=2 の定数と有界性
r = [H(2, M) - math.log(M) / (4 * math.pi) for M in (16, 64, 256, 512)]
assert max(r) - min(r) < 2e-4 and abs(r[-1] - 0.024) < 5e-4, r
# d=3 の定数：ベッセル関数の積分（別の方法）と、格子の和の外挿
G = quad(lambda t: i0e(t / 3) ** 3, 0, np.inf, limit=500)[0]
c3 = (2 / 3) * G / 8
close(c3, 0.1264, 5e-4, "c3")
a128, a64 = H(3, 128) / 128, H(3, 64) / 64
close(2 * a128 - a64, c3, 2e-4, "c3 extrap")
# 単調性（本文の「M<40 で単調」）
for d, top in ((2, 40), (3, 40)):
    v = [H(d, M) for M in range(2, top)]
    assert np.all(np.diff(v) > 0), d
# 不反応の上界 P(tau<=t) <= (t+1)/sum c_j を直接の指数行列で
for d, M in ((2, 6), (3, 4)):
    h = 1.0 / M
    Q = Qmat(d, M, h, 1.0)
    K = len(Q)
    A = Q.copy()
    A[0, 0] -= 1.0 / h**d
    surv = (expm(0.5 * A) @ np.ones(K)).mean()
    mu = np.sort(-np.linalg.eigvalsh(Q))
    mu[0] = 0
    c = np.concatenate([[1.0], -np.expm1(-mu[1:]) / mu[1:]])
    assert 1 - surv <= 1.5 / c.sum() + 1e-12
    # 短い時間の傾き kappa/K = k/L^d
    eps = 1e-7
    close((1 - (expm(eps * A) @ np.ones(K)).mean()) / eps, 1.0, 1e-3, "slope")
# 例題8.1
Hs = [H(3, M, 2.0, 1.0) for M in (4, 20, 100, 200)]
for a, b in zip(Hs, (1.58, 9.66, 50.1, 100.6)):
    assert abs(a - b) < 0.5 * 10 ** (-(2 if b < 10 else 1)) + 1e-9, (a, b)
for x, b in zip(Hs, (81.6, 89.7, 130.1, 180.6)):
    assert abs(80 + x - b) < 0.05
for x, b in zip(Hs[:3], (0.0813, 0.0886, 0.160)):
    assert abs(8 / (100 - x) - b) < 5e-4
assert Hs[3] > 100 and 130.1 / 80 > 1.6
close(0.1 / (4 * math.pi * 2 * 1.0), 0.004, 2e-2)

# ---- 反例8.4、解答B2
close(math.exp(-1), 0.3679, 1e-4)
Qm = np.array([[-2.0, 2.0], [0.0, 0.0]])          # A 2個（kappa=1）
close(2 * expm(Qm)[0, 0], 0.271, 2e-3)
close(2 / (1 + 4), 0.4)

# ---- 定理8.5（生成行列を打ち切って直接）
def stationary_check(M, lam_a, delta, D, h, N):
    states = list(product(range(N + 1), repeat=M))
    pi = {s: math.prod(math.exp(-lam_a / delta) * (lam_a / delta) ** n / math.factorial(n) for n in s)
          for s in states}
    flow = dict.fromkeys(states, 0.0)
    for s in states:
        moves = []
        for i in range(M):
            moves.append((i, None, lam_a))
            if s[i]:
                moves.append((None, i, delta * s[i]))
                for sg in (1, -1):
                    moves.append(((i + sg) % M, i, D / h**2 * s[i]))
        for inc, dec, rate in moves:
            t = list(s)
            if inc is not None:
                t[inc] += 1
            if dec is not None:
                t[dec] -= 1
            t = tuple(t)
            flow[s] -= pi[s] * rate
            if t in flow:
                flow[t] += pi[s] * rate
    # 打ち切りの縁を除く状態で πQ=0
    return max(abs(v) for s, v in flow.items() if sum(s) < N - 1)


assert stationary_check(3, 0.7, 1.3, 0.5, 0.4, 9) < 1e-12
close(1 / math.sqrt(100 * 0.008), 1.12, 5e-3)
close(100 ** -0.5, 0.1)
# 反例8.7：まとめて2個の合成。打ち切った生成行列の定常分布
N = 80
a1, dlt = 1.0, 1.0
Q = np.zeros((N + 1, N + 1))
for n in range(N + 1):
    if n + 2 <= N:
        Q[n, n + 2] += a1
    if n:
        Q[n, n - 1] += dlt * n
    Q[n, n] = -Q[n].sum()
p = np.linalg.lstsq(np.vstack([Q.T, np.ones(N + 1)]), np.r_[np.zeros(N + 1), 1.0], rcond=None)[0]
m = p @ np.arange(N + 1)
close((p @ np.arange(N + 1) ** 2 - m**2) / m, 1.5, 1e-8)
close(20 * 0.125, 2.5)
close(1 / math.sqrt(2.5), 0.632, 1e-3)
# 解答A3
close((60 - 10) / 50, 1.0)
# 解答B1：B が動かないとき
for d, M in ((1, 5), (2, 4)):
    h = 1 / M
    A = -Qmat(d, M, h, 1.0, factor=1.0)
    A[0, 0] += 1 / h**d
    close(np.linalg.solve(A, np.ones(M**d)).mean(), 1 + 2 * H(d, M), 1e-9, "B1")
# 解答C1
for d, M, dlt in ((1, 6, 0.3), (2, 4, 5.0), (3, 3, 2.0)):
    h = 1 / M
    Q = Qmat(d, M, h, 1.0)
    K = len(Q)
    kap = 1 / h**d
    A = dlt * np.eye(K) - Q
    A[0, 0] += kap
    rhs = np.zeros(K)
    rhs[0] = kap
    u = np.linalg.solve(A, rhs)
    mu = np.sort(-np.linalg.eigvalsh(Q))[1:]
    close(u.mean(), 1 / (1 + dlt * (1 + np.sum(1 / (dlt + mu)))), 1e-9, "C1")

# ---- 定理8.16・8.18、例題8.2、反例8.19
J = np.array([[0.8, 1.0], [-1.8, -1.0]])
Br = np.zeros((2, 2))
for nu, w in (((1, 0), 0.1), ((-1, 0), 1.0), ((1, -1), 0.9), ((0, 1), 0.9)):
    Br += w * np.outer(nu, nu)
close(Br[0, 1], -0.9)
assert np.allclose(Br, [[2, -0.9], [-0.9, 1.8]])


def kron_lyap(A, B):
    n = len(A)
    M_ = np.kron(A, np.eye(n)) + np.kron(np.eye(n), A)
    return np.linalg.solve(M_, -B.ravel()).reshape(n, n)


# 空間全体（M 箱）の共分散を、跳びと反応を1本ずつ足して作り、モードごとの解と比べる
def full_cov(M, h, Dv):
    Dm = (1.0, Dv)
    ustar = (1.0, 0.9)
    A = np.zeros((2 * M, 2 * M))
    B = np.zeros((2 * M, 2 * M))
    for i in range(M):
        A[2 * i:2 * i + 2, 2 * i:2 * i + 2] += J
        B[2 * i:2 * i + 2, 2 * i:2 * i + 2] += Br
        for s in (0, 1):
            for sg in (1, -1):
                j = (i + sg) % M
                nu = np.zeros(2 * M)
                nu[2 * j + s] += 1
                nu[2 * i + s] -= 1
                A[2 * j + s, 2 * i + s] += Dm[s] / h**2
                A[2 * i + s, 2 * i + s] -= Dm[s] / h**2
                B += np.outer(nu, nu) * Dm[s] / h**2 * ustar[s]
    return kron_lyap(A, B)


M, h, Dv = 12, 0.9, 8.0
V = full_cov(M, h, Dv)
for j in range(M):
    ph = np.exp(-2j * np.pi * j * np.arange(M) / M) / math.sqrt(M)
    F = np.zeros((2, 2 * M), complex)
    F[0, 0::2] = ph
    F[1, 1::2] = ph
    S = F @ V @ F.conj().T
    k2 = 4 / h**2 * math.sin(math.pi * j / M) ** 2
    Aj = J - k2 * np.diag([1.0, Dv])
    Bj = Br + 2 * k2 * np.diag([1.0, Dv * 0.9])
    assert np.allclose(S, solve_continuous_lyapunov(Aj, -Bj), atol=1e-8), j


def S11(k2, Dv):
    A = J - k2 * np.diag([1.0, Dv])
    B = Br + 2 * k2 * np.diag([1.0, Dv * 0.9])
    return kron_lyap(A, B)[0, 0], A, B


v, A, B = S11(0.3481, 8)
close(A[0, 0], 0.4519, 1e-4)
close(A[1, 1], -3.785, 1e-3)
close(np.trace(A), -3.333, 1e-3)
close(np.linalg.det(A), 0.0896, 2e-3)
close(B[1, 1], 6.813, 1e-3)
assert abs(v - 65) < 1
ks = np.linspace(0.3, 1.0, 1401)
peaks = {d: max(S11(k * k, d)[0] for k in ks) for d in (7, 8, 8.4)}
for d, want in ((7, 22), (8, 65), (8.4, 225)):
    assert abs(peaks[d] - want) < 0.02 * want, (d, peaks[d])
assert abs(ks[np.argmax([S11(k * k, 8)[0] for k in ks])] - 0.59) < 0.006
v10, A10, _ = S11(0.35, 10)
close(np.linalg.det(A10), -0.225, 1e-6)
close(v10, -29.7, 3e-3)
# D_v=4 には k>0 の山がない
vals = [S11(k * k, 4)[0] for k in np.linspace(0.01, 2, 400)]
assert max(vals) <= vals[0] + 1e-9
# 臨界拡散比（第3章の値）
dc = (np.sqrt(-J[0, 1] * J[1, 0]) + np.sqrt(np.linalg.det(J))) ** 2 / J[0, 0] ** 2
close(dc, 8.568, 1e-4)
# 1成分：平らなスペクトル
for k2 in (0.0, 1.0, 7.0):
    close(float(kron_lyap(np.array([[-2 - 0.5 * k2]]), np.array([[2 * 2 * 3 + 2 * 0.5 * k2 * 3]]))[0, 0]), 3.0)

# ---- 反例8.20：雑音の係数と1点の分散
def pointvar(M, power, L=1.0, D=1.0, dlt=1.0):
    h = L / M
    A = Qmat(1, M, h, D, factor=1.0) - dlt * np.eye(M)
    sh2 = h ** (-power)
    return solve_continuous_lyapunov(A, -sh2 * np.eye(M))[0, 0]


assert abs(pointvar(128, 1) - pointvar(64, 1)) / pointvar(64, 1) < 0.02
close(pointvar(128, 0) / pointvar(64, 0), 0.5, 0.02)
close(pointvar(128, 2) / pointvar(64, 2), 2.0, 0.02)

# ---- (7) 切り捨ての式と数値
cN = lambda N: 1 - math.pi**2 / (2 * math.log(N) ** 2)
for N, want in ((1e3, 0.897), (1e6, 0.974), (1e9, 0.989)):
    close(cN(N), want, 1e-3)
for e, want in ((3, 6.908), (6, 13.816), (9, 20.723)):
    close(e * 2.3026, want, 2e-4)
close(4 * 2.3026, 9.210, 1e-4)
close((4 * 2.3026) ** 2, 84.83, 1e-3)
close(cN(1e4), 0.942, 5e-4)
for N, want in ((100, 0.767), (1000, 0.897), (1e4, 0.942), (1e5, 0.963)):
    close(cN(N), want, 7e-4)
# 近似 c=c* - ... を、sin の長さと指数の条件を数値で解いて確かめる（r=D=1）
from scipy.optimize import brentq

for logN in (50.0, 200.0):
    f = lambda c: math.pi / (math.sqrt(4 - c * c) / 2) - 2 * logN / c
    c = brentq(f, 1.0, 1.9999999)
    assert abs((2 - c) / (math.pi**2 / logN**2) - 1) < 0.01, (logN, c)
# 格子の決定論の速さ 0.998
lam = np.linspace(0.2, 1.2, 100001)
clat = np.min(np.log((0.8 + 0.2 * np.cosh(lam)) * 1.025) / (lam * 0.1))
close(clat, 0.998, 5e-4)

# ---- 数値実験の記録と本文の値
s = json.loads((HERE / "ch08_sim_summary.json").read_text(encoding="utf-8"))
assert s["pass_i"] and s["pass_ii"] and s["pass_iii"]
assert max(abs(x["z"]) for x in s["i"]) < 2.45
x = [x for x in s["i"] if x["d"] == 3 and x["M"] == 16][0]
assert f"{x['mean']:.3f}" == "2.890" and f"{x['se']:.3f}" == "0.026" and f"{x['formula']:.3f}" == "2.909"
assert f"{s['ii_a']['diff']:.2f}" == "1.52" and f"{s['ii_a']['se']:.2f}" == "0.03"
assert [f"{x['mean']:.2f}" for x in s["ii_b"]] == ["2.48", "2.49", "2.52"]
assert all(f"{x['se']:.2f}" == "0.02" for x in s["ii_b"])
assert f"{s['ii_c']['H']:.2f}" == "3.93" and f"{s['ii_c']['mean']:.2f}" == "4.05" and f"{s['ii_c']['se']:.2f}" == "0.12"
assert [f"{x['speed']:.3f}" for x in s["iii"]] == ["0.885", "0.943", "0.963", "0.973"]
assert [f"{x['se']:.3f}" for x in s["iii"]] == ["0.004", "0.002", "0.002", "0.001"]
assert [f"{x['speed'] - x['cN_formula']:.3f}" for x in s["iii"]] == ["0.118", "0.046", "0.021", "0.010"]
assert f"{s['iii_dt005_N1000']['speed']:.3f}" == "0.946"
run1 = (HERE / "ch08_sim_log_run1.txt").read_text(encoding="utf-8")
first = json.loads(run1)
assert not first["pass_iii"]
assert [f"{x['speed']:.3f}" for x in first["iii"]] == ["1.044", "0.989", "0.980", "0.976"]

print("check_ch08: all assertions passed")
