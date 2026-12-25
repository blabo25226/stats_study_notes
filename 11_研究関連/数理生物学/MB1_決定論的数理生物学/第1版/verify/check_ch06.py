"""MB1 第6章の本文と解答の数値・恒等式・有限の反例の検算。不一致なら非0で終わる。"""
import sys

import numpy as np
from scipy.integrate import quad, solve_ivp

FAIL = []


def check(name, cond):
    if not cond:
        FAIL.append(name)


def close(a, b, tol=1e-9):
    return abs(a - b) <= tol * max(1.0, abs(b))


def ivp(f, t1, y0, t_eval=None):
    s = solve_ivp(f, (0, t1), y0, rtol=1e-10, atol=1e-12, t_eval=t_eval)
    return s


# 6.1 mRNA の誤差の不等式（g=t/(1+t), l=1）と跳びの例
for dm in (2.0, 20.0):
    t = np.linspace(0, 10, 501)
    s = ivp(lambda x, m: [3 * x / (1 + x) - dm * m[0]], 10, [1.0], t)
    g = t / (1 + t)
    bound = np.abs(1.0 - 0) * np.exp(-dm * t) + 3 / dm * 1 / dm
    check(f"mrna bound dm={dm}", np.all(np.abs(s.y[0] - 3 / dm * g) <= bound + 1e-9))

# 6.2 ヒル関数
hill = lambda L, n, K=1.0: L**n / (K**n + L**n)
check("hill 1/3", close(hill(1 / 3, 2), 0.1) and close(hill(3, 2), 0.9))
C = 6 - np.sqrt(26)
check("depletion root", close((10 - C) * (1 - C), C) and 0 <= C <= 1 and close(C, 0.901, 1e-3) and close(C / 10, 0.090, 1e-2))
for t_ in (0.3, 2.0):
    s = ivp(lambda x, c: [2.0 * 1.0**3 * (1 - c[0]) - 2.0 * c[0]], t_, [0.0])
    check("step", close(s.y[0, -1], 0.5 * (1 - np.exp(-4 * t_)), 1e-7))


# アデア
def moments(b, L):
    w = np.array([bk * L**k for k, bk in enumerate(b)])
    p = w / w.sum()
    k = np.arange(len(b))
    E = (k * p).sum()
    return E, (k * k * p).sum() - E * E


def nH(b, L):
    n = len(b) - 1
    E, V = moments(b, L)
    return n * V / (E * (n - E))


def nH_num(b, L, h=1e-5):
    n = len(b) - 1
    f = lambda t: np.log(moments(b, np.exp(t))[0] / (n - moments(b, np.exp(t))[0]))
    return (f(np.log(L) + h) - f(np.log(L) - h)) / (2 * h)


rng = np.random.default_rng(1)
for _ in range(2000):
    n = int(rng.integers(1, 7))
    b = np.concatenate([[1.0], rng.exponential(1, n) * (rng.random(n) < 0.6)])
    b[-1] = rng.exponential(1) + 1e-3
    L = float(np.exp(rng.uniform(-2, 2)))
    v = nH(b, L)
    check("adair bound", 0 < v <= n + 1e-9)
    check("adair deriv", close(v, nH_num(b, L), 1e-5))
check("reidai", close(nH([1, 0.5, 16], 0.25), 32 / 17) and close(moments([1, 0.5, 16], 0.25)[0], 1.0))
check("A2", close(nH([1, 4, 1], 1.0), 2 / 3))
# 独立な部位は nH<=1
for _ in range(500):
    Ks = np.exp(rng.uniform(-2, 2, 4))
    b = np.array([1.0])
    for K in Ks:
        b = np.convolve(b, [1, 1 / K])
    check("indep", nH(b, float(np.exp(rng.uniform(-2, 2)))) <= 1 + 1e-9)
# theta^2 の例の傾き
for L in (1e-4, 0.5):
    f = lambda t: np.log((np.exp(t) / (1 + np.exp(t))) ** 2 / (1 - (np.exp(t) / (1 + np.exp(t))) ** 2))
    d = (f(np.log(L) + 1e-5) - f(np.log(L) - 1e-5)) / 2e-5
    check("square slope", close(d, 2 - 2 * L / (1 + 2 * L), 1e-6))

# 6.3 自己制御
for h in (lambda y: 5 / (1 + 4 * y), lambda y: 2 / (1 + y)):
    t = np.linspace(0, 8, 200)
    s = ivp(lambda x, y: [h(y[0]) - y[0]], 8, [0.0], t)
    check("speed", np.all(s.y[0][1:] > 1 - np.exp(-t[1:])) and np.all(s.y[0] < 1 + 1e-9))
s = ivp(lambda x, y: [(1 + y[0]) / 2 - y[0]], 3, [0.0])
check("cex pos", close(s.y[0, -1], 1 - np.exp(-1.5), 1e-7))
th = quad(lambda x: (1 + x) / ((x + 2) * (1 - x)), 0, 0.5)[0]
check("B1", close(th, 2 / 3 * np.log(2) - np.log(5 / 4) / 3) and close(th, 0.388, 2e-3))
check("B1 ratio", abs(th / np.log(2) - 0.56) < 0.005)


# 6.4 トグル
def toggle_eq(a, n):
    F = lambda v: a / (1 + v**n)
    u = np.linspace(0, a * 1.0001, 400001)
    G = F(F(u)) - u
    idx = np.nonzero(np.sign(G[1:]) != np.sign(G[:-1]))[0]
    return [u[i] - G[i] * (u[i + 1] - u[i]) / (G[i + 1] - G[i]) for i in idx]


for n in (1.5, 2, 3, 6):
    uc = (n - 1) ** (-1 / n)
    ac = uc * (1 + uc**n)
    check("alpha_c", close(ac, n / (n - 1) * uc))
    check("count below", len(toggle_eq(0.9 * ac, n)) == 1)
    z = toggle_eq(1.1 * ac, n)
    check("count above", len(z) == 3)
    F = lambda v: 1.1 * ac / (1 + v**n)
    dF = lambda v: -1.1 * ac * n * v ** (n - 1) / (1 + v**n) ** 2
    check("stable pair", dF(z[0]) * dF(z[2]) < 1 and dF(z[1]) ** 2 > 1 and close(F(z[0]), z[2], 1e-5))
    # 分岐点の近くの漸近形
    for d in (1e-3,):
        z = toggle_eq(ac + d, n)
        pred = np.sqrt(6 * (n - 1) * uc * d / (n * (n + 1)))
        check(f"pf amp n={n}", abs((z[2] - z[1]) / pred - 1) < 0.05 and abs((z[1] - z[0]) / pred - 1) < 0.05)
check("alpha_c n=3", close(1.5 * 2 ** (-1 / 3), 1.1906, 1e-4))
check("A3", close(2.5 / (1 + 0.25), 2) and close(2.5 / 5, 0.5))
dF = lambda v: -5 * v / (1 + v * v) ** 2
check("A3 eig", close(dF(2) * dF(0.5), 0.64))
# 非対称の反例（a=5, 2.5）：零点は1つ
p = np.polymul(np.polymul([1, 0, 1], [1, 0, 1]), [1, -5]) + np.array([0, 0, 0, 0, 25 / 4, 0])
r = [x for x in np.roots(p) if abs(x.imag) < 1e-9]
check("asym one", len(r) == 1 and r[0].real > 4)
check("asym est", (1 + 2.9**2) ** 2 > 85 and np.polyval(np.polyder(p), 4) > 0 and np.polyval(np.polyder(p, 2), 4) > 0)
# n=2 の例（M5 と一致）
check("pf n=2", close(6 * 1 * 1 / (2 * 3), 1.0))

# 6.5 リプレッシレーター
S = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]])
for q in (1.0, 1.9, 2.1, 3.0):
    ev = np.linalg.eigvals(-np.eye(3) - q * S)
    check("rep eig", close(max(ev.real), max(q / 2 - 1, -1 - q)))
check("alphaH", close(3 * 2 ** (1 / 3), 3.780, 1e-3) and close(4 / 2 * 1, 2))


def qc(r):
    return max(np.roots([3 * r, 2 * (1 + r) ** 2, -4 * (1 + r) ** 2]).real)


check("qc1", close(qc(1), 4 / 3))
check("qc01", abs(qc(0.1) - 1.66) < 0.005)
check("qc limits", abs(qc(1e-6) - 2) < 1e-4 and abs(qc(1e6) - 2) < 1e-4)
for r in (0.05, 0.3, 1, 3, 20):
    check("qc range", 4 / 3 - 1e-12 <= qc(r) < 2)
    for q, sign in ((0.99 * qc(r), -1), (1.01 * qc(r), 1)):
        J = np.zeros((6, 6))
        J[:3, :3] = -np.eye(3)
        J[:3, 3:] = -q * S
        J[3:, :3] = r * np.eye(3)
        J[3:, 3:] = -r * np.eye(3)
        check("6var", np.sign(max(np.linalg.eigvals(J).real)) == sign)
u = np.sqrt(2)
check("n=2 r=1", close(2 * u * u / (1 + u * u), 4 / 3) and close(u * (1 + u * u), 3 * np.sqrt(2)) and close(3 * np.sqrt(2), 4.243, 1e-3))

# B2
f = lambda x: 1 + 5.5 * x / (1 + x) - 2.8 * x / (0.1 + x) - x
for x in np.linspace(0, 5, 101):
    check("B2 factor", close(f(x), -(x - 0.1) * (x - 0.5) * (x - 2) / ((1 + x) * (0.1 + x))))

# B3 と反復パルス
ea = 3 / 5
y = 0.0
for _ in range(60):
    y = 1 - (1 - y * ea) * ea
check("pulses", close(y, 5 / 8) and -np.log(ea) < np.log(2))

# FFL
kap, beta, bp = 0.5, 1.0, 0.15
Ton = np.log(1 / (1 - kap))


def zfun(t):
    return np.where(t <= Ton, beta * (1 - np.exp(-t)), bp + (beta * kap - bp) * np.exp(-(t - Ton)))


s = ivp(lambda t, z: [(beta if 1 - np.exp(-t) < kap else bp) - z[0]], 4, [0.0], np.linspace(0, 4, 81))
check("incoh", np.max(np.abs(s.y[0] - zfun(s.t))) < 1e-4)
th = np.log(1 / (1 - bp / (2 * beta)))
check("half time", close(float(zfun(np.array(th))), bp / 2) and th < np.log(2))

# C1, C2
check("C1 sec", close(1 / np.cos(np.pi / 5), np.sqrt(5) - 1))
for N in (3, 5, 7):
    Sn = np.roll(np.eye(N), 1, axis=0)
    for q in (0.9, 1.3, 2.5):
        check("C1 eig", close(max(np.linalg.eigvals(-np.eye(N) - q * Sn).real), -1 + q * np.cos(np.pi / N)))
for a, c in ((0.5, 3), (7, 2)):
    u = max(np.roots([1, 1 + c - a, -a]).real)
    v = c / (1 + u)
    check("C2", close(u * (1 + v), a) and close(a * c / ((1 + v) ** 2 * (1 + u) ** 2), u * v / ((1 + u) * (1 + v))))

# 追加分：段階入力の解、n=2 の nH(L)、非対称トグル
dm, dp = 3.0, 0.7
t = np.linspace(0, 6, 61)
s = ivp(lambda x, y: [2 - dm * y[0], 1.5 * y[0] - dp * y[1]], 6, [0.0, 0.0], t)
pex = 1.5 * 2 / (dm * dp) * (1 - (dm * np.exp(-dp * t) - dp * np.exp(-dm * t)) / (dm - dp))
check("step p", np.max(np.abs(s.y[1] - pex)) < 1e-7)
for b1, b2, L in ((0.5, 16, 0.3), (4, 1, 2.0), (1, 3, 0.01)):
    x, y = b1 * L, b2 * L * L
    check("nH2", close(nH([1, b1, b2], L), 2 * (x + 4 * y + x * y) / ((x + 2 * y) * (2 + x))))
for u_ in (0.7, 1.0, 2.0, 5.0):
    v_ = np.sqrt((1 + u_**2) / (3 * u_**2 - 1))
    a1, a2 = u_ * (1 + v_**2), v_ * (1 + u_**2)
    d1 = -2 * a1 * v_ / (1 + v_**2) ** 2
    d2 = -2 * a2 * u_ / (1 + u_**2) ** 2
    check("fold", close(d1 * d2, 1.0))
check("toggle2", close(3 * (1 + 1 / 9), 10 / 3) and close(4 / (10 / 3) ** 2, 0.36))
check("positive", close(2.5 * 4 / 5, 2) and close(2.5 * 0.25 / 1.25, 0.5))
for r_, a_ in ((0.1, 2.40), (1.0, 1.67)):
    u_ = (qc(r_) / (3 - qc(r_))) ** (1 / 3)
    check("table", abs(u_ * (1 + u_**3) - a_) < 0.006)
# OR 型の生産終了時刻
T_, kap_ = 2.0, 0.5
tend = T_ + np.log((1 - np.exp(-T_)) / kap_)
check("or", close((1 - np.exp(-T_)) * np.exp(-(tend - T_)), kap_))

# 半分に達する時間の上下の評価と nH-1 の式
for c in (1.5, 2.0, 10.0, 100.0):
    h = lambda y: c / (1 + (c - 1) * y)
    th_ = quad(lambda y: 1 / (h(y) - y), 0, 0.5)[0]
    check("half bounds", np.log(c / (c - 0.5)) <= th_ <= np.log(4 * c / (3 * c - 1)) <= np.log(2) + 1e-12)
for b1, b2, L in ((0.5, 16, 0.3), (4, 1, 2.0), (2, 1, 5.0)):
    x, y = b1 * L, b2 * L * L
    check("nH-1", close(nH([1, b1, b2], L) - 1, (4 * b2 - b1**2) * L**2 / ((x + 2 * y) * (2 + x))))

# パルスと切れ目の繰り返し: 極限の下界 a/(a+b) と反例の値
for a_, b_ in ((0.01, 0.1), (1.0, 0.2), (3.0, 5.0)):
    Ys = (1 - np.exp(-a_)) / (1 - np.exp(-(a_ + b_)))
    check("pulse lower bound", Ys >= a_ / (a_ + b_))
check("pulse cex", abs((1 - np.exp(-0.01)) / (1 - np.exp(-0.11)) - 1 / 11) < 0.01)
# 当てはめた指数が部位の数 1 を超える例
nfit = np.log(49 / 9) / np.log(4)
check("fit exponent", 1.2 < nfit < 1.25 and close(0.5**nfit / (1 + 0.5**nfit), 0.3) and close(2**nfit / (1 + 2**nfit), 0.7))


# 漏れのある 6 変数系 (n=10, r=1, alpha=0.95)
def leak(al, a0, n=10, r=1.0):
    lo, hi = 0.0, al + a0 + 1.0
    for _ in range(200):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if mid - al / (1 + mid**n) - a0 < 0 else (lo, mid)
    q = al * n * lo ** (n - 1) / (1 + lo**n) ** 2
    J = np.zeros((6, 6))
    for i in range(3):
        J[i, i], J[i, 3 + (i - 1) % 3] = -1, -q
        J[3 + i, i], J[3 + i, 3 + i] = r, -r
    return q, max(np.linalg.eigvals(J).real)


q0, e0 = leak(0.95, 0.0)
q1, e1 = leak(0.95, 0.02)
check("leak stable", q0 < 4 / 3 and e0 < 0 and abs(q0 - 1.30) < 0.005)
check("leak unstable", q1 > 4 / 3 and e1 > 0 and abs(q1 - 1.38) < 0.005)
# n<=11/3 では漏れで新しく不安定にならない（格子で確認）
for al in np.linspace(0.2, 6, 30):
    base = leak(al, 0.0, n=3.6)[0]
    for a0 in np.linspace(0.02, 2, 25):
        q_ = leak(al, a0, n=3.6)[0]
        check("leak small n", q_ <= max(base, 4 / 3) + 1e-9)

if FAIL:
    print("FAIL", sorted(set(FAIL)), len(FAIL))
    sys.exit(1)
print("all checks passed")
