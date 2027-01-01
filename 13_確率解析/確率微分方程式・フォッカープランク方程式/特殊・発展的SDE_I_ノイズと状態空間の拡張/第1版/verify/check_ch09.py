"""第9章の本文・例題・解答の式と数値を、本文の式の写しとは別の方法で確かめる。

定常な量は、スペクトル積分 K(s) = (sigma^2/pi) int_0^inf cos(ws)/|iw + a + b e^{-iw tau}|^2 dw
と比べる。根の位置は、遅延方程式の生成作用素のチェビシェフ離散化の固有値で調べる。
不一致があれば非0で終わる。乱数は使わない。
"""
import re
import sys
from pathlib import Path

import numpy as np
import sympy as sp
from scipy.integrate import quad, solve_ivp, trapezoid
from scipy.linalg import solve_continuous_lyapunov

FAIL = []


def check(name, cond):
    print(("ok   " if cond else "NG   ") + name)
    if not cond:
        FAIL.append(name)


W = np.linspace(0, 3000, 1_200_001)


def K(a, b, tau, s, sig=1.0):
    """安定な場合の定常自己共分散（スペクトル積分。1/(w^2+1) を解析的に引く）。"""
    h2 = np.abs(1j * W + a + b * np.exp(-1j * W * tau)) ** 2
    rem = np.cos(W * s) * (1 / h2 - 1 / (W**2 + 1))
    return sig**2 / np.pi * (trapezoid(rem, W) + np.pi / 2 * np.exp(-abs(s)))


def rightmost(a, b, tau, M=40):
    """x' = -a x - b x(t-tau) の特性根の実部の最大値。"""
    k = np.arange(M + 1)
    x = np.cos(np.pi * k / M)
    c = np.r_[2, np.ones(M - 1), 2] * (-1.0) ** k
    dX = x[:, None] - x[None, :]
    D = np.outer(c, 1 / c) / (dX + np.eye(M + 1))
    D -= np.diag(D.sum(axis=1))
    A = D * 2 / tau
    A[0] = 0
    A[0, 0] = -a
    A[0, M] = -b
    ev = np.linalg.eigvals(A)
    return ev.real.max()


def critical(a, b, lo=1e-3, hi=50.0):
    for _ in range(60):
        mid = (lo + hi) / 2
        if rightmost(a, b, mid) < 0:
            lo = mid
        else:
            hi = mid
    return lo


# --- 定常分散と自己共分散（定理9.8、式(K2)、表） ---
for b, tau, sig in [(1, 0.5, 1), (1, 1.0, 1), (1, 1.2, 1), (2, 0.6, 1.5)]:
    c = b * tau
    K0 = K(0, b, tau, 0, sig)
    check(f"Var b={b} tau={tau}", abs(K0 - sig**2 / (2 * b) * (1 + np.sin(c)) / np.cos(c)) < 1e-4 * K0)
    check(f"K(tau) b={b} tau={tau}", abs(K(0, b, tau, tau, sig) - sig**2 / (2 * b)) < 1e-4)
    for s in [0.3 * tau, 0.7 * tau]:
        pred = K0 * np.cos(b * s) - sig**2 / (2 * b) * np.sin(b * s)
        check(f"K(s) s={s:.2f}", abs(K(0, b, tau, s, sig) - pred) < 1e-4)
        pred2 = sig**2 / b - K0 * np.sin(b * s) - sig**2 / (2 * b) * np.cos(b * s)
        check(f"K(tau+v) v={s:.2f}", abs(K(0, b, tau, tau + s, sig) - pred2) < 1e-4)
table = {0.1: (0.553, 0.905, 0.556), 0.5: (0.843, 0.593, 1.000), 1.0: (1.704, 0.293, None),
         1.2: (2.666, 0.188, None), 1.5: (14.12, 0.035, None)}
for c, (v, rho, ap) in table.items():
    K0 = K(0, 1, c, 0)
    check(f"表 c={c}", abs(K0 - v) < 6e-3 * max(1, v / 5) and abs(K(0, 1, c, c) / K0 - rho) < 6e-4
          and (ap is None or abs(1 / (2 * (1 - c)) - ap) < 6e-4))

# --- a != 0 の分散（演習C1） ---
for a, b, tau in [(0.5, 1.0, 1.0), (-0.4, 0.8, 0.9), (0.9, 1.0, 2.0)]:
    om = np.sqrt(b * b - a * a)
    pred = (om + b * np.sin(om * tau)) / (2 * om * (a + b * np.cos(om * tau)))
    check(f"C1 a={a} b={b} tau={tau}", rightmost(a, b, tau) < 0 and abs(K(a, b, tau, 0) - pred) < 2e-4 * pred)

# --- 範囲の命題と臨界の遅れ ---
for a, b in [(2, 1), (1, 1), (0.5, -0.4)]:
    check(f"常に安定 {a},{b}", all(rightmost(a, b, t) < 0 for t in [0.1, 1, 5]))
for a, b in [(1, -2), (-1, 0.5), (0.5, -0.5)]:
    check(f"常に不安定(実根>=0) {a},{b}", all(rightmost(a, b, t) > -1e-6 for t in [0.1, 1, 5]))
for a, b in [(0, 1), (0.5, 1), (-0.5, 1), (-0.9, 1)]:
    tc = np.arccos(-a / b) / np.sqrt(b * b - a * a)
    check(f"tau_c {a},{b}", abs(critical(a, b) - tc) < 1e-4 * tc)
    check(f"tau_c の先は不安定 {a},{b}", all(rightmost(a, b, tc * f, 60) > 0 for f in [1.1, 2.0, 4.0]))
ex = {(2, 1, 5): True, (1, -2, 1): False, (0, 1, 2): False, (-1, 2, 1): False, (-1, 2, 0.5): True}
for (a, b, t), v in ex.items():
    check(f"A3 {a},{b},{t}", (rightmost(a, b, t) < 0) == v)

# --- 遅延振動子、遺伝子 ---
for alpha, tc_txt, per_txt in [(0.75, 1.741, 8.89), (0.8, 1.511, 9.07)]:
    Ts2 = 1 - alpha
    a, b = -(1 - 3 * Ts2), alpha
    tc = critical(a, b)
    check(f"ENSO alpha={alpha}", abs(a - (2 - 3 * alpha)) < 1e-12 and abs(tc - tc_txt) < 1e-3
          and abs(2 * np.pi / np.sqrt(b * b - a * a) - per_txt) < 6e-3)
check("ENSO alpha=0.8 の厳密な値", abs(critical(-0.4, 0.8) - 5 * np.pi / (6 * np.sqrt(3))) < 1e-4)
check("ENSO alpha<=1/2 は安定", all(rightmost(2 - 3 * al, al, t) < 0 for al in [0.2, 0.5] for t in [0.5, 5, 20]))
check("遺伝子 tau_c", abs(critical(0.1, 0.2) - 12.1) < 0.05)
for tau, v in [(0, 1.7), (6, 5.0), (10, 16)]:
    val = K(0.1, 0.2, tau, 0)
    check(f"遺伝子 分散 tau={tau}", abs(val - v) < (0.5 if v > 10 else 0.05))

# --- 解の公式（雑音の代わりに滑らかな強制項で、数値解と比べる） ---
a, b, tau = 0.4, 1.3, 1.0
f = lambda t: np.cos(2 * t) + 0.5
phi = lambda s: 1 + np.sin(3 * s)


def dde(x0, hist, force, T, h=1e-4):
    N = int(round(tau / h))
    n = int(round(T / h))
    x = np.zeros(n + 1)
    x[0] = x0

    def past(k):
        return x[k] if k >= 0 else hist(k * h)

    for k in range(n):
        d1 = -a * x[k] - b * past(k - N) + force(k * h)
        y = x[k] + h * d1
        d2 = -a * y - b * past(k + 1 - N) + force((k + 1) * h)
        x[k + 1] = x[k] + h * (d1 + d2) / 2
    return x


h = 1e-4
T = 2.5
r = dde(1.0, lambda s: 0.0, lambda t: 0.0, T)
# t=tau で r(t-tau) の跳びをまたぐ1歩の誤差は O(h)
n, N = int(round(T / h)), int(round(tau / h))
rr = lambda i: np.where(i >= 0, r[np.clip(i, 0, None)], 0.0)
v = np.linspace(-tau, 0, N + 1)
j = np.arange(0, n + 1)
formula = (r[n] * phi(0) - b * trapezoid(rr(n - N - np.arange(-N, 1)) * phi(v), v)
           + trapezoid(r[n - j] * f(j * h), j * h))
direct = dde(phi(0), phi, f, T)[n]
check("解の公式", abs(formula - direct) < 2e-3)

# a=0 の基本解の区間ごとの多項式と、例の分散 4/3
a = 0.0
b = 0.8
r = dde(1.0, lambda s: 0.0, lambda t: 0.0, 3.0)
t3 = 2.6
poly = 1 - b * (t3 - 1) + b**2 * (t3 - 2) ** 2 / 2
check("r の多項式", abs(r[int(round(t3 / h))] - poly) < 2e-3)
b = 1.0
r = dde(1.0, lambda s: 0.0, lambda t: 0.0, 2.0)
check("例: Var X_2 = 4/3", abs(trapezoid(r**2, dx=h) - 4 / 3) < 2e-3)

# 手計算の例 x(2) = -1/2
sol = dde(1.0, lambda s: 1.0, lambda t: 0.0, 2.0)
a = 0.0
sol = dde(1.0, lambda s: 1.0, lambda t: 0.0, 2.0)
check("x(2)=-1/2", abs(sol[-1] + 0.5) < 2e-3)

# --- アーラン分布の遅れ ---


def erl_matrix(m, b, tau):
    kap = m / tau
    A = np.zeros((m + 1, m + 1))
    A[0, m] = -b
    for j in range(1, m + 1):
        A[j, j - 1] = kap
        A[j, j] = -kap
    return A


for m, cm in [(2, 4.0), (3, 8 / 3), (4, 2.274), (10, 1.793)]:
    lo, hi = 0.1, 20
    for _ in range(60):
        mid = (lo + hi) / 2
        if np.linalg.eigvals(erl_matrix(m, 1.0, mid)).real.max() < 0:
            lo = mid
        else:
            hi = mid
    check(f"c_{m}", abs(lo - cm) < 6e-4)
for b, tau in [(1.0, 0.7), (2.0, 1.5)]:
    for m, pred in [(1, (1 + b * tau) / (2 * b)), (2, (4 + 3 * b * tau) / (2 * b * (4 - b * tau)))]:
        Q = np.zeros((m + 1, m + 1))
        Q[0, 0] = 1
        S = solve_continuous_lyapunov(erl_matrix(m, b, tau), -Q)
        check(f"Erlang m={m} var b={b} tau={tau}", abs(S[0, 0] - pred) < 1e-8)
A = erl_matrix(3, 1.0, 1.0)
C = np.column_stack([np.linalg.matrix_power(A, k)[:, 0] for k in range(4)])
check("可制御", np.linalg.matrix_rank(C) == 4)
check("指数分布の遅れは bτ=2 でも安定、固定は不安定",
      np.linalg.eigvals(erl_matrix(1, 1, 2)).real.max() < 0 and rightmost(0, 1, 2) > 0)

# --- 小さい遅れの展開 ---
c = sp.symbols("c")
check("sec+tan", sp.series(1 / sp.cos(c) + sp.tan(c), c, 0, 3).removeO() == 1 + c + c**2 / 2)
check("比の展開", sp.series(sp.cos(c) / ((1 - c) * (1 + sp.sin(c))), c, 0, 3).removeO() == 1 + c**2 / 2)
check("(4+3c)/(4-c)", sp.series((4 + 3 * c) / (4 - c), c, 0, 3).removeO() == 1 + c + c**2 / 4)

# --- 密度が閉じない反例: E X_t^2 を区間の上で解いて微分 ---
s, t = sp.symbols("s t")
vals = []
for phi2 in [sp.Integer(1), 1 + 2 * s]:
    coef = 1 - sp.integrate(phi2.subs(s, t - 1), (t, 0, t))  # X_t = Z*coef + W_t
    vals.append(sp.diff(coef**2 + t, t).subs(t, 0))
check("反例の微分 -1, 3", vals == [-1, 3])

# --- 例題と演習の数値 ---
theta = np.cos(0.5) / (1 + np.sin(0.5))
check("例題 theta, OUの自己共分散", abs(theta - 0.593) < 1e-3 and abs(K(0, 1, 0.5, 0) * np.exp(-theta * 0.5) - 0.63) < 5e-3
      and abs(1 / (2 * theta) - K(0, 1, 0.5, 0)) < 1e-4)
check("A1", abs(K(0, 1, 1, 0) - 1.704) < 5e-4 and abs(0.5 / K(0, 1, 1, 0) - 0.293) < 5e-4)
check("A2", abs(K(0, 2, np.pi / 8, 0) - (np.sqrt(2) + 1) / 4) < 1e-4 and abs(np.exp(-1) / 2 - 0.184) < 5e-4)
u = (np.arange(2000) + 0.5) / 2000
cov = np.minimum.outer(u, u)
vI, cIW = cov.mean(), u.mean()
check("B3: Var(I|W1)=1/12", abs(vI - cIW**2 - 1 / 12) < 1e-6)
K0, Kh = K(0, 1, 1, 0), K(0, 1, 1, 0.5)
check("C3", abs(Kh - 1.25578) < 2e-4 and abs(K0 - Kh**2 / K0 - 0.779) < 5e-4)
check("ENSO 爆発しない評価", all(y * ((y + w) - (y + w) ** 3 - z) < 0
                            for M1 in [0.5, 3] for B in [0.5, 4] for w in [-M1, 0, M1] for z in [-B, B]
                            for y in [M1 + B + 2.001, -(M1 + B + 2.001), 40.0, -40.0]))

# --- 図9.4 の座標と c_m の表（本文の原稿を読み、公式と照合する） ---
tex = (Path(__file__).resolve().parent.parent / "parts" / "ch09.tex").read_text(encoding="utf-8")


def c_formula(m):
    return m * np.tan(np.pi / (2 * m)) / np.cos(np.pi / (2 * m)) ** m


pts = re.search(r"only marks[^;]*?coordinates\{((?:\([\d.]+,[\d.]+\))+)\}", tex).group(1)
pts = [(int(m), float(v)) for m, v in re.findall(r"\(([\d.]+),([\d.]+)\)", pts)]
check("図の座標は公式の値", len(pts) == 7 and all(abs(v - c_formula(m)) < 6e-5 for m, v in pts))
row = re.search(r"\$c_m\$ & \$\\infty\$ & (.*?) & \$\\pi/2", tex).group(1)
vals_cm = [float(x) for x in row.split("&")]
check("c_m の表", all(abs(v - c_formula(m)) < 6e-4 for m, v in zip([2, 3, 4, 5, 10, 100], vals_cm)) and len(vals_cm) == 6)


# --- 数値実験の節の決定論的な値（乱数は使わない） ---
def disc_cov(N, h=0.01):
    M = np.zeros((N + 1, N + 1))
    rhs = np.zeros(N + 1)
    for k in range(1, N + 1):
        M[k - 1, k] += 1.0
        M[k - 1, k - 1] -= 1.0
        M[k - 1, N - k + 1] += h
    M[N, N] += 2.0
    M[N, 0] -= h
    rhs[N] = 1.0
    return np.linalg.solve(M, rhs)


for tau, c0, cN in [(0.5, 0.84773, 0.504), (1.0, 1.72005, 0.509), (1.2, 2.70328, 0.514)]:
    cc = disc_cov(int(round(tau / 0.01)))
    check(f"離散の厳密値 tau={tau}", abs(cc[0] - c0) < 6e-6 and abs(cc[-1] - cN) < 6e-4)
rd_ = np.zeros(6000)
rd_[0] = 1.0
for j in range(5999):
    rd_[j + 1] = rd_[j] - (0.01 * rd_[j - 170] if j >= 170 else 0.0)
m2 = 0.01 * np.cumsum(rd_**2)
check("tau=1.7 の離散の厳密値", abs(m2[1999] - 22.5) < 0.06 and abs(m2[3999] - 111) < 0.6 and abs(m2[5999] - 458) < 0.6)
check("遺伝子の分散の比 約9.5", abs(K(0.1, 0.2, 10, 0) / K(0.1, 0.2, 0, 0) - 9.5) < 0.1)

# --- 演習D1の数値（指数分布と2段のアーラン分布、b=sigma=tau=1） ---
for m, pred in [(1, 1.0), (2, 7 / 6)]:
    Q = np.zeros((m + 1, m + 1))
    Q[0, 0] = 1
    check(f"D1 m={m}", abs(solve_continuous_lyapunov(erl_matrix(m, 1.0, 1.0), -Q)[0, 0] - pred) < 1e-8)

print("failures:", len(FAIL), FAIL)
sys.exit(1 if FAIL else 0)
