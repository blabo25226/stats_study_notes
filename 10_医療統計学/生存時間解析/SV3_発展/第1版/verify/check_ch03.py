"""SV3 第3章の本文・解答の数値と恒等式を確かめる。不一致なら非0で終わる。"""
import math
from fractions import Fraction as Fr

import numpy as np
from scipy.linalg import expm

exp = math.exp


def close(a, b, tol=5e-4):
    assert abs(float(a) - float(b)) <= tol, (float(a), float(b), tol)


def aj_from_zero(events, n, tmax):
    """events: list of (time, h, j) transitions, no censoring, all start in 0.
    Returns hat P(0,t) after processing events with time <= tmax.
    """
    P = np.eye(3)
    state = [0] * n
    times = sorted({t for t, _, _ in events if t <= tmax})
    for t in times:
        Y = [0, 0, 0]
        dN = np.zeros((3, 3))
        for i, s in enumerate(state):
            Y[s] += 1
        for tt, h, j in events:
            if tt == t:
                dN[h, j] += 1
        dL = np.zeros((3, 3))
        for h in range(3):
            if Y[h] > 0:
                for j in range(3):
                    if j != h:
                        dL[h, j] = dN[h, j] / Y[h]
                dL[h, h] = -sum(dL[h, k] for k in range(3) if k != h)
        P = P @ (np.eye(3) + dL)
        for tt, h, j in events:
            if tt == t:
                for i in range(n):
                    if state[i] == h:
                        # apply in order of listing; unique person assumed
                        pass
        # update states uniquely by matching unused people
        used = set()
        for tt, h, j in events:
            if tt == t:
                for i in range(n):
                    if i not in used and state[i] == h:
                        state[i] = j
                        used.add(i)
                        break
    occ = [state.count(j) / n for j in range(3)]
    return P, occ, state


# --- 6人（打ち切りあり）本文の値 ---
# 手計算の分数
assert Fr(5, 6) * Fr(4, 5) == Fr(2, 3)
assert Fr(1, 6) + Fr(5, 6) * Fr(1, 5) == Fr(1, 3)
assert Fr(2, 3) * Fr(2, 3) == Fr(4, 9)
assert Fr(2, 3) * Fr(1, 3) == Fr(2, 9)
assert Fr(4, 9) + Fr(1, 3) + Fr(2, 9) == 1

# 6人の記録から、状態ごとのリスク集合と推定値を計算する
# (開始からの遷移 (時刻, 移った先) の列, 観察の終わり)
SIX = [
    ([(1.0, 1), (3.0, 2)], 4.0),
    ([(2.0, 2)], 4.0),
    ([(0.5, 1), (2.5, 2)], 4.0),
    ([], 1.5),
    ([], 4.0),
    ([(3.0, 1)], 4.0),
]


def state_before(path, t):
    s = 0
    for u, j in path:
        if u < t:
            s = j
    return s


def risk(t, people):
    """時刻 t の直前に状態 h で観察中の人数。打ち切りは同時刻の遷移より後。"""
    Y = [0, 0, 0]
    for path, c in people:
        if c >= t:
            Y[state_before(path, t)] += 1
    return Y


def aj_censored(s, t, people):
    P = [[Fr(int(a == b)) for b in range(3)] for a in range(3)]
    times = sorted({u for path, c in people for u, _ in path if s < u <= t and u <= c})
    for u in times:
        Y = risk(u, people)
        M = [[Fr(int(a == b)) for b in range(3)] for a in range(3)]
        for path, c in people:
            for tt, j in path:
                if tt == u and u <= c:
                    h = state_before(path, u)
                    M[h][j] += Fr(1, Y[h])
                    M[h][h] -= Fr(1, Y[h])
        P = [[sum(P[a][k] * M[k][b] for k in range(3)) for b in range(3)] for a in range(3)]
    return P


P02 = aj_censored(0, 2, SIX)
assert P02[0] == [Fr(4, 9), Fr(1, 3), Fr(2, 9)]
assert risk(2.0, SIX)[:2] == [3, 2]
assert risk(2.5, SIX)[1] == 2 and risk(3.0, SIX)[1] == 1
assert aj_censored(2, 2.5, SIX)[1][1] == Fr(1, 2)
assert aj_censored(2, 3, SIX)[1][1] == 0          # 例題3.1: P11(2,3)=0
assert aj_censored(2, 3, SIX)[0][1] == Fr(1, 2)   # 全標本の P01(2,3)
assert aj_censored(0, 3, SIX)[0][1] == Fr(2, 9)   # 全標本の P01(0,3)
landmark = [(p, c) for p, c in SIX if c >= 2 and state_before(p, 2.0 + 1e-9) == 0]
assert len(landmark) == 2 and aj_censored(2, 3, landmark)[0][1] == Fr(1, 2)

# --- 定数強度 ---
p00 = exp(-0.6)
close(p00, 0.548811636, 1e-8)
p01 = 0.4 * p00
close(p01, 0.219524654, 1e-8)

# --- 交換しない行列 ---
Q1 = np.array([[-0.5, 0.3, 0.2], [0.0, -0.4, 0.4], [0.0, 0.0, 0.0]])
Q2 = np.array([[-0.3, 0.1, 0.2], [0.0, -0.8, 0.8], [0.0, 0.0, 0.0]])
C = Q1 @ Q2 - Q2 @ Q1
close(C[0, 1], -0.16, 1e-12)
P_true = expm(Q1) @ expm(Q2)
P_wrong = expm(Q1 + Q2)
close(P_true[0, 1], 0.12134669, 5e-6)
close(P_wrong[0, 1], 0.14813475, 5e-6)
close((expm(Q2) @ expm(Q1))[0, 1], 0.180847, 5e-6)
assert abs(P_true[0, 1] - P_wrong[0, 1]) > 0.02

# B1 の成分
close((Q1 @ Q2)[0, 1], -0.29, 1e-12)
close((Q2 @ Q1)[0, 1], -0.13, 1e-12)

# --- 打ち切りなし4人 ---
events = [(1, 0, 1), (2, 0, 2), (3, 1, 2)]
P, occ, state = aj_from_zero(events, 4, 3)
close(P[0, 0], 0.5, 1e-12)
close(P[0, 1], 0.0, 1e-12)
close(P[0, 2], 0.5, 1e-12)
assert occ == [0.5, 0.0, 0.5]
assert np.allclose(P, [[0.5, 0, 0.5], [0, 0, 1], [0, 0, 1]])  # 行列の全体

# --- 2状態 ---
alpha, beta, g = 0.5, 0.3, 0.8
p00_2 = (beta + alpha * exp(-g)) / g
p11_2 = (alpha + beta * exp(-g)) / g
close(p00_2, 0.6558306, 5e-6)
close(p11_2, 0.7934984, 5e-6)

# --- 行列式 ---
assert abs(0.1 * 0.1 - 0.9 * 0.9 + 0.8) < 1e-12

# --- セミマルコフ真値（本文） ---
a, b = 0.4, 0.1


def S_ill(d):
    d = np.asarray(d, dtype=float)
    out = np.ones_like(d)
    m1 = (d > 0) & (d <= 1)
    m2 = d > 1
    out[m1] = np.exp(-0.1 * d[m1])
    out[m2] = np.exp(-0.1) * np.exp(-0.8 * (d[m2] - 1))
    return out if out.shape else float(out)


def dens(u):
    u = np.asarray(u, dtype=float)
    return a * np.exp(-(a + b) * u)


def trap(f, lo, hi, n=4000):
    xs = np.linspace(lo, hi, n + 1)
    ys = f(xs)
    return float(np.trapz(ys, xs))


def p1(t):
    return trap(lambda u: dens(u) * S_ill(t - u), 0, t)


def p11(s, t):
    num = trap(lambda u: dens(u) * S_ill(t - u), 0, s)
    return num / p1(s)


close(p11(1, 3), 0.2857, 2e-3)
close(p1(3), 0.3100, 2e-3)
close(p1(1), 0.2983, 2e-3)

# AJ 極限（部分条件つき率）
def mu(d):
    d = np.asarray(d, dtype=float)
    return np.where(d < 1, 0.1, 0.8)


def lam_pc(v):
    num = trap(lambda u: dens(u) * S_ill(v - u) * mu(v - u), 1e-12, v)
    return num / p1(v)


close(lam_pc(1.5), 0.352, 5e-3)
close(lam_pc(2.0), 0.458, 5e-3)


def aj_p11(s, t, n=400):
    ts = np.linspace(s, t, n + 1)
    vs = 0.5 * (ts[:-1] + ts[1:])
    acc = float(np.sum([lam_pc(u) for u in vs]) * (t - s) / n)
    return exp(-acc)


aj = aj_p11(1, 3)
close(aj, 0.431, 5e-3)
assert aj - p11(1, 3) > 0.10

# --- 隠れた状態：同じ時刻でも入った時刻 U でハザードが違う ---
def hazard_ill(t, u, h=1e-6):
    # 健康から A1 に入った時刻 u。A1→A2→B の率はともに 1
    S = lambda d: exp(-d) * (1 + d)
    return -(math.log(S(t - u + h)) - math.log(S(t - u - h))) / (2 * h)


close(hazard_ill(2.0, 0.5), 1.5 / 2.5, 1e-6)
close(hazard_ill(2.0, 1.5), 0.5 / 1.5, 1e-6)

# --- 回復を許す反例（0<->1 の率1、死亡0） ---
back = expm(np.array([[-1.0, 1.0], [1.0, -1.0]]))[0, 0]
close(back, (1 + exp(-2)) / 2, 1e-12)
close(back - exp(-1), (1 - exp(-1)) ** 2 / 2, 1e-12)

# --- 生成行列の形の式：p1(t) の閉じた式と AJ の極限 ---
def p1_closed(t):
    return (7 / 3) * np.exp(0.4 - 0.5 * t) - (4 / 3) * np.exp(0.7 - 0.8 * t) - np.exp(-0.5 * t)


vs_ = np.linspace(1, 3, 200001)
lim = exp(-(np.trapz(0.4 * np.exp(-0.5 * vs_) / p1_closed(vs_), vs_) - math.log(p1_closed(3) / p1_closed(1))))
close(lim, 0.4308, 5e-5)
close(p1_closed(1), 0.2983, 5e-5)
close(p1_closed(3), 0.3100, 5e-5)

# --- 4人の部分尤度（z=1 の係数） ---
U = lambda b: 1 - 2 * exp(b) / (1 + exp(b))
close(U(0.0), 0.0, 1e-12)
assert U(0.5) < 0 < U(-0.5)

# --- パネル ---
assert Fr(8, 12) == Fr(2, 3)
assert Fr(6, 8) == Fr(3, 4)
assert Fr(2, 3) + Fr(3, 4) - 1 == Fr(5, 12)
# 付表の値で率が戻ること（解答）
ln = 2.3026 * 0.3802
close(ln, 0.8754, 5e-4)
alpha_hat = ((1 / 3) * 0.875) / (7 / 12)
beta_hat = ((1 / 4) * 0.875) / (7 / 12)
close(alpha_hat, 0.500, 5e-4)
close(beta_hat, 0.375, 5e-4)

# --- C3 / 本文の跳びの例 ---
close(0.2 * exp(-0.3), 0.14816, 5e-5)
close(0.8 * 0.2 * exp(-0.3), 0.11853, 5e-5)
close(1 - 0.5488 - 0.2195, 0.2317, 5e-5)

# --- 隠れ状態 ---
close(exp(-1) * 2, 0.73575888, 1e-8)
assert abs(exp(-1) * 2 - exp(-0.5)) > 0.1

# 手で追う計算
assert abs((3 / 4) * (2 / 3) * (1 / 2) - 0.25) < 1e-12
close(0.2 * exp(-0.3), 0.14816, 5e-5)
close(0.4 * exp(-0.6), 0.21952, 5e-5)

# 部分尤度の小さいデータ：beta=0 でスコア0
# U(0) = -2/4 + 1 - 1/2 = 0
assert abs(-0.5 + 1 - 0.5) < 1e-12
assert abs((1 / 4) * (1 / 2) - 1 / 8) < 1e-12

# 離散の病気・死亡
import numpy as np
A1 = np.array([[0.7, 0.2, 0.1], [0, 1, 0], [0, 0, 1.0]])
A2 = np.array([[1, 0, 0], [0, 0.7, 0.3], [0, 0, 1.0]])
P = A1 @ A2
close(P[0, 0], 0.7, 1e-12)
close(P[0, 1], 0.14, 1e-12)
close(P[0, 2], 0.16, 1e-12)
close(0.7 * 0.2 * 0.7, 0.098, 1e-12)

# 定数強度の分割近似
for n, val in ((1, 0.5), (2, 0.5625), (5, 0.59049)):
    close((1 - 0.5 / n) ** n, val, 5e-5)
close(exp(-0.5), 0.60653, 5e-5)

# 3人の離散 AJ
# day1: P = (1/3,1/3,1/3); day2: (1/3,0,2/3)
close(1 / 3, 0.333333, 1e-5)

# KM と AJ の2状態
S = 1.0
for d, n in ((1, 4), (1, 3), (1, 2), (1, 1)):
    S *= 1 - d / n
close(S, 0.0, 1e-12)
close((3 / 4) * (1 / 2), 3 / 8, 1e-12)

close(0.310 / 0.298, 1.040, 5e-3)

# A2: 病気1年で打ち切り。観察率から作った占有
obs = exp(-0.3) * (1 - exp(-1.2))
close(obs, 0.5177, 5e-4)
close(0.7408 * (1 - 0.3012), 0.5177, 5e-4)
assert obs > 0.310

# A3: 集団の平均率と、時刻1に状態1だった人の平均率
def S_ill_a3(d):
    d = np.asarray(d, dtype=float)
    out = np.ones_like(d)
    m1 = (d > 0) & (d <= 1)
    m2 = d > 1
    out[m1] = np.exp(-0.1 * d[m1])
    out[m2] = np.exp(-0.1) * np.exp(-0.8 * (d[m2] - 1))
    return out


def dens_a3(u):
    return 0.4 * np.exp(-0.5 * np.asarray(u, dtype=float))


def mu_a3(d):
    return np.where(np.asarray(d) < 1, 0.1, 0.8)


def trap_a3(f, lo, hi, n=6000):
    xs = np.linspace(lo, hi, n + 1)
    return float(np.trapz(f(xs), xs))


def lam_pop_a3(v):
    num = trap_a3(lambda u: dens_a3(u) * S_ill_a3(v - u) * mu_a3(v - u), 1e-12, v)
    den = trap_a3(lambda u: dens_a3(u) * S_ill_a3(v - u), 1e-12, v)
    return num / den


def lam_lm_a3(v):
    num = trap_a3(lambda u: dens_a3(u) * S_ill_a3(v - u) * mu_a3(v - u), 1e-12, 1.0)
    den = trap_a3(lambda u: dens_a3(u) * S_ill_a3(v - u), 1e-12, 1.0)
    return num / den


close(lam_pop_a3(1.5), 0.352, 5e-3)
close(lam_lm_a3(1.5), 0.454, 5e-3)
close(lam_pop_a3(2.0), 0.458, 5e-3)
close(lam_lm_a3(2.0), 0.8, 5e-3)
close(lam_pop_a3(2.5), 0.516, 5e-3)
close(lam_lm_a3(2.5), 0.8, 5e-3)
assert lam_pop_a3(1.5) < lam_lm_a3(1.5)

print("check_ch03: ok")
