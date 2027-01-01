"""第10章の本文と解答の数値・反例・恒等式の検算。不一致なら非0で終わる。

本文の式を写すのではなく、できるだけ別の方法（行列の固有値、反復、畳み込みの差分、
総当たり、求根）で同じ値になることを確かめる。
"""
import math
import sys
from itertools import product

import numpy as np

FAIL = []


def check(name, cond):
    if not cond:
        FAIL.append(name)


def trap(y, h):
    return h * (y.sum() - 0.5 * (y[0] + y[-1]))


def volterra(kv, gv, h):
    """B=g+k*B を台形の公式で解く（kv, gv は格子点の値）。"""
    n = len(gv)
    B = np.zeros(n)
    B[0] = gv[0]
    for i in range(1, n):
        s = np.dot(kv[i:0:-1], B[:i]) - 0.5 * kv[i] * B[0]
        B[i] = (gv[i] + h * s) / (1 - 0.5 * h * kv[0])
    return B


def root(f, lo, hi):
    flo = f(lo)
    for _ in range(100):
        m = 0.5 * (lo + hi)
        if (f(m) > 0) == (flo > 0):
            lo, flo = m, f(m)
        else:
            hi = m
    return 0.5 * (lo + hi)


# ---- 10.1 レスリー行列 ----
L = np.array([[0, 4, 1.5], [0.5, 0, 0], [0, 0.5, 0]])
for start, totals in ((np.array([100.0, 0, 0]), [100, 50, 225, 137.5, 468.75]),
                      (np.array([0, 100.0, 0]), [100, 450, 275, 937.5, 718.75])):
    n = start.copy()
    for t, val in enumerate(totals):
        check("leslie table", abs(n.sum() - val) < 0.6 and abs(np.array([1, 3, 1]) @ n - 1.5**t * np.array([1, 3, 1]) @ start) < 1e-9)
        n = L @ n
ev = np.linalg.eigvals(L)
check("leslie ev", np.allclose(sorted(ev.real), [(-3 - 5**0.5) / 4, (-3 + 5**0.5) / 4, 1.5]))
check("leslie vec", np.allclose(L @ [9, 3, 1], 1.5 * np.array([9, 3, 1])) and np.allclose(np.array([1, 3, 1]) @ L, 1.5 * np.array([1, 3, 1])))
check("primitive", any((np.linalg.matrix_power(L, p) > 0).all() for p in range(1, 10)))
n = np.linalg.matrix_power(L, 200) @ [100.0, 0, 0] / 1.5**200
check("leslie limit", np.allclose(n, 100 / 19 * np.array([9, 3, 1])))
# w^T x=1 の正規化で (w^T n0) x = 100*(9,3,1)/19
F = np.zeros((3, 3)); F[0] = L[0]; Q = L - F
R0 = max(abs(np.linalg.eigvals(F @ np.linalg.inv(np.eye(3) - Q))))
check("NGM", abs(R0 - 2.375) < 1e-12)
Lp = np.array([[0, 0, 8], [0.5, 0, 0], [0, 0.5, 0]])
check("period", np.allclose(np.linalg.matrix_power(Lp, 3), 2 * np.eye(3)))

# ---- 解の表示と再生方程式：指数解 n0=e^{-ra}ℓ で B=e^{rt} ----
c = 2.0
r = root(lambda x: 2 * (1 - math.exp(-x)) / x - 1, 0.5, 3)
check("reidai r", abs(r - 1.5936) < 5e-4 and abs(2 * (1 - math.exp(-1.5)) - 1.5 - 0.054) < 1e-3
      and abs(2 * (1 - math.exp(-1.6)) - 1.6 + 0.004) < 1e-3)
h = 0.001
t = np.arange(0, 6 + h / 2, h)
kv = np.where(t <= 1 + 1e-9, 2.0, 0.0)
kv[int(round(1 / h))] = 1.0  # 跳びの点は平均
# n0 = e^{-ra} (0<a<inf), G(t)=∫β(a+t) n0(a) da = 2∫_0^{1-t} e^{-ra} da
G = np.where(t < 1, 2 * (1 - np.exp(-r * np.clip(1 - t, 0, None))) / r, 0.0)
B = volterra(kv, G, h)
check("exp solution", np.max(np.abs(B * np.exp(-r * t) - 1)) < 2e-4)

# 例題10.2：n0=1_[0,1] の極限 c=1/(r-1) と総数の極限 c/r
Gu = np.array([2.0 * max(0.0, 1 - tt) for tt in t])
Bu = volterra(kv, Gu, h)
check("reidai limit", abs(Bu[-1] * math.exp(-r * t[-1]) * (r - 1) - 1) < 2e-3)
Nu = 1 + trap(Bu, h)  # 死亡がないので N(t)=N(0)+∫B
check("reidai total", abs(Nu * math.exp(-r * t[-1]) - 1 / ((r - 1) * r)) < 3e-3)

r1 = root(lambda x: 2 * math.exp(-x) * (1 - math.exp(-x)) / x - 1, 0.1, 2)
h1 = lambda x: 2 * math.exp(-x) * (1 - math.exp(-x)) - x
check("delay", abs(r1 - 0.47) < 5e-3 and r1 < r and abs(h1(0.45) - 0.012) < 1e-3 and abs(h1(0.48) + 0.008) < 1e-3
      and abs(math.exp(-0.45) - 0.6376) < 5e-5 and abs(math.exp(-0.48) - 0.6188) < 5e-5)

# 級数 sum h_n と Volterra の解が一致
g = np.ones_like(t)
term, total = g.copy(), g.copy()
for _ in range(60):
    conv = np.convolve(kv, term)[: len(t)] * h - 0.5 * h * (kv * term[0] + kv[0] * term)
    term = conv
    term[0] = 0
    total += term
B1 = volterra(kv, g, h)
check("series", np.max(np.abs(total - B1) / B1) < 1e-4)

# ---- 繁殖価の総量と収束（一般の n0）----
n0f = lambda a: np.where((a >= 0) & (a <= 1), 6 * a * (1 - a), 0.0)
a = np.arange(0, 1 + h / 2, h)
G = np.array([trap(2 * n0f(a) * (a + tt <= 1 + 1e-12), h) for tt in t])
B = volterra(kv, G, h)
v = lambda x: 2 * (1 - np.exp(-r * np.clip(1 - x, 0, None))) / r
V0 = trap(v(a) * n0f(a), h)
for tt in (0.5, 1.0, 3.0, 6.0):
    i = int(round(tt / h))
    ages = np.arange(0, min(tt, 1) + h / 2, h)
    V = trap(v(ages) * B[i - np.arange(len(ages))], h)
    if tt < 1:
        aa = np.arange(0, 1 - tt + h / 2, h)
        V += trap(v(aa + tt) * n0f(aa), h)
    check(f"V conservation t={tt}", abs(math.exp(-r * tt) * V / V0 - 1) < 2e-3)
Tr = trap(a * np.exp(-r * a) * 2, h)
check("limit B", abs(B[-1] * math.exp(-r * t[-1]) / (V0 / Tr) - 1) < 2e-3)

# ---- 複素根の実部 < r（核 2·1_[0,1] と三角形の核）----
def Lc(z, nodes, w, k):
    return np.sum(w * k * np.exp(-z * nodes))


xg, wg = np.polynomial.legendre.leggauss(200)
for lo, hi, kf, rr in ((0, 1, lambda s: 2 + 0 * s, r),
                       (1, 3, lambda s: (s - 1) * (3 - s), None)):
    s = 0.5 * (hi - lo) * xg + 0.5 * (hi + lo)
    w = 0.5 * (hi - lo) * wg
    k = kf(s)
    if rr is None:
        rr = root(lambda x: Lc(x, s, w, k).real - 1, -3, 3)
    found = []
    for re0, im0 in product(np.linspace(-6, 1, 8), np.linspace(0, 40, 41)):
        z = re0 + 1j * im0
        for _ in range(40):
            val = Lc(z, s, w, k) - 1
            der = -np.sum(w * k * s * np.exp(-z * s))
            z = z - val / der
            if not np.isfinite(z) or abs(z) > 80:
                break
        if np.isfinite(z) and abs(z) < 60 and abs(Lc(z, s, w, k) - 1) < 1e-8:
            found.append(z)
    others = [z for z in found if abs(z - rr) > 1e-6]
    check("complex roots", len(others) > 3 and all(z.real < rr - 1e-3 for z in others))

# 反例：裾の重い核 L(x)<=1/2 (x>=0)
s = np.linspace(0, 2000, 2_000_001)
for x in (0.0, 0.01, 0.5):
    check("heavy tail", trap(0.5 * np.exp(-x * s) / (1 + s) ** 2, 0.001) < 0.5)
# 反例：1点の核の根
R, T = 3.0, 2.0
for m in range(-2, 3):
    z = (math.log(R) + 2j * math.pi * m) / T
    check("point roots", abs(R * np.exp(-z * T) - 1) < 1e-12)

# ---- 細胞 ----
rX = root(lambda x: 0.5 * math.exp(-x / 2) + 0.5 * math.exp(-1.5 * x) - 0.5, 0, 3)
y = root(lambda y: y + y**3 - 1, 0, 1)
check("rX", abs(rX + 2 * math.log(y)) < 1e-12 and abs(rX - 0.764) < 5e-4)
rY = root(lambda x: 0.99 * math.exp(-31 * x / 33) + 0.01 * math.exp(-7 * x) - 0.5, 0, 3)
check("rY", abs(rY - 0.727) < 5e-4 and rY < rX)
check("moments", abs(0.99 * 31 / 33 + 0.01 * 7 - 1) < 1e-12 and abs(0.99 * (31 / 33) ** 2 + 0.01 * 49 - 1 - 4 / 11) < 1e-12)
# 独立な X を総当たり（半整数の格子で出生数を数える）：成長率が rX
birth = np.zeros(120)
birth[0] = 1  # 時刻0の誕生1個（単位 0.5）
for i in range(120):
    for d in (1, 3):
        if i + d < 120:
            birth[i + d] += 2 * 0.5 * birth[i]
check("lattice growth", abs(2 * math.log(birth[-1] / birth[-2]) - rX) < 1e-8)
# 受け継ぐ場合
EN = lambda tt: 0.5 * 2 ** math.floor(2 * tt) + 0.5 * 2 ** math.floor(2 * tt / 3)
check("inherit", abs(math.log(EN(300)) / 300 - 2 * math.log(2)) < 0.01)
# 齢の密度：一様分布の分裂時間の再生方程式を解いて、齢の分布が 2r e^{-ra}S に近づく
h = 0.002
t = np.arange(0, 14 + h / 2, h)
f = np.where((t > 0.5) & (t < 1.5), 1.0, 0.0)
f[int(round(0.5 / h))] = f[int(round(1.5 / h))] = 0.5
B = volterra(2 * f, 2 * f, h)
ru = root(lambda x: 2 * (math.exp(-0.5 * x) - math.exp(-1.5 * x)) / x - 1, 0.01, 3)
ages = np.arange(0, 1.5 + h / 2, h)
S = np.clip(1.5 - ages, 0, 1)
dens = B[len(t) - 1 - np.arange(len(ages))] * S
dens /= trap(dens, h)
check("cell age", np.max(np.abs(dens - 2 * ru * np.exp(-ru * ages) * S)) < 2e-3)
check("jensen", ru >= math.log(2) / 1.0)
for kap in (1, 2, 4):
    rg = root(lambda x: 2 * (kap / (kap + x)) ** kap - 1, 0, 3)
    check("gamma", abs(rg - kap * (2 ** (1 / kap) - 1)) < 1e-10)

# ---- 偏りの命題（指数分布・数値積分）----
s = np.linspace(0, 1000, 1_000_001)
dens = np.exp(-0.03 * s) * 0.02 * np.exp(-0.02 * s)
check("B3", abs(trap(s * dens, 0.001) / trap(dens, 0.001) - 20) < 1e-3)

# ---- 演習 ----
L2 = np.array([[1, 4], [0.5, 0]])
check("A1", np.allclose(sorted(np.linalg.eigvals(L2)), [-1, 2]) and np.allclose(L2 @ [4, 1], [8, 2])
      and np.allclose(np.array([1, 2]) @ L2, [2, 4]))
# A2: 差分で B と n を出す
mu, c, h = 0.3, 1.7, 0.0005
a = h * np.arange(int(4 / h) + 1)
n = np.where(a <= 1 + 1e-9, 1.0, 0.0)
n[int(round(1 / h))] = 0.5
beta = np.where((a > 1 - 1e-9) & (a < 2 + 1e-9), c, 0.0)
beta[int(round(1 / h))] = beta[int(round(2 / h))] = c / 2
B = {}
for i in range(1, int(1.5 / h) + 1):
    n[1:] = n[:-1] * math.exp(-mu * h)
    n[0] = 0
    n[0] = h * np.dot(beta, n)
    B[i] = n[0]
for tt in (0.5, 1.5):
    exact = c * tt * math.exp(-mu * tt) if tt <= 1 else math.exp(-mu * tt) * (c * (2 - tt) + c**2 / 2 * (tt - 1) ** 2)
    check(f"A2 B({tt})", abs(B[int(round(tt / h))] / exact - 1) < 3e-3)
check("A2 n", abs(n[int(0.5 / h)] / (c * math.exp(-1.5 * mu)) - 1) < 3e-3 and abs(n[int(1.75 / h)] / math.exp(-1.5 * mu) - 1) < 1e-3)
# A3
cc = 0.2 / (0.8187 - 0.6703)
s = np.linspace(1, 2, 100001)
check("A3", abs(cc - 1.348) < 1e-3 and abs(cc * trap(np.exp(-0.2 * s), 1e-5) - 1) < 1e-3
      and abs(cc * trap(np.exp(-0.1 * s), 1e-5) - 1.160) < 1e-3
      and abs(2 / (0.9048 * 1.9048) - 1.160) < 5e-4)
# A4
check("A4", abs(trap(math.log(2) / 10 * 2 ** (-np.linspace(0, 10, 100001) / 20), 1e-4) - (2 - 2**0.5)) < 1e-8)
# B1
s = np.linspace(2, 8, 600001)
e = np.exp(-0.2 * s)
check("B1", abs(1 / (trap(e, 1e-5) / 6) - 2.56) < 5e-3 and abs(trap(s * e, 1e-5) / trap(e, 1e-5) - 4.41) < 5e-3
      and abs(math.e - 2.72) < 2e-3)
# B2
mu, c = 0.2, 3.0
s_ = root(lambda s: c * (math.exp(-s) - math.exp(-2 * s)) / s - 1, 0.01, 5)


def vv(x):
    lo = max(x, 1)
    if x >= 2:
        return 0.0
    u = np.linspace(lo, 2, 200001)
    return c * trap(np.exp(-s_ * (u - x)), (2 - lo) / 200000)


check("B2 v0", abs(vv(0) - 1) < 1e-8)
for x in (0.3, 1.4):
    d = (vv(x + 1e-4) - vv(x - 1e-4)) / 2e-4
    check("B2 ode", abs(d - (s_ * vv(x) - (c if x > 1 else 0) * vv(0))) < 1e-4)
check("B2 max", vv(1) > vv(0.99) and vv(1) > vv(1.01))
# B4: 死亡つきの根
rd = root(lambda x: 2 * math.exp(-(x + 0.3)) - 1, -2, 2)
check("B4", abs(rd - (math.log(2) - 0.3)) < 1e-10)
# C1: 遅れの式と再生方程式を別々に解いて比べる
mu, c, T, h = 0.5, 2.0, 1.0, 0.001
t = np.arange(0, 5 + h / 2, h)
a = np.arange(0, 3 + h / 2, h)
n0 = np.where(a <= 3, a * (3 - a), 0.0)
kv = np.where(t >= T - 1e-9, c * np.exp(-mu * t), 0.0)
kv[int(round(T / h))] *= 0.5
G = np.array([c * math.exp(-mu * tt) * trap(n0[max(int(round((T - tt) / h)), 0):], h) for tt in t])
B = volterra(kv, G, h)
P = B / c
i0, i1 = int(round(2 / h)), int(round(4 / h))
for i in (i0, int(3 / h), i1):
    d = (P[i + 1] - P[i - 1]) / (2 * h)
    check("C1", abs(d - (c * math.exp(-mu * T) * P[i - int(round(T / h))] - mu * P[i])) < 2e-2 * abs(P[i]))
rr = root(lambda z: z + mu - c * math.exp(-(mu + z) * T), -mu, 5)
check("C1 sign", (rr > 0) == (c * math.exp(-mu * T) / mu > 1))
# C2: r'(0) を差分で
xg, wg = np.polynomial.legendre.leggauss(100)
s = xg + 2.0
w = wg
k = (s - 1) * (3 - s) * 2.0
eta = lambda x: np.where(x < 2, 1.0, 0.0)
cum = np.minimum(s, 2.0)  # ∫_0^a eta
rr = lambda eps: root(lambda x: np.sum(w * k * np.exp(-x * s - eps * cum)) - 1, -3, 5)
r0 = rr(0)
Tr = np.sum(w * s * k * np.exp(-r0 * s))
u = np.linspace(0, 2, 2001)


def W(x):
    lo = max(x, 1)
    q = 0.5 * (3 - lo) * xg + 0.5 * (3 + lo)
    return 0.5 * (3 - lo) * np.sum(wg * (q - 1) * (3 - q) * 2 * np.exp(-r0 * q))


check("C2", abs((rr(1e-5) - rr(-1e-5)) / 2e-5 + trap(np.array([W(x) for x in u]), 0.001) / Tr) < 1e-4)

# 図10.2：beta=1/2 の交点が描画範囲 [-1.6, 2.6] に入る
rh = root(lambda x: 0.5 * (1 - math.exp(-x)) / x - 1, -3, -0.01)
check("fig L", -1.6 < rh < -1.2)
# B5：mu=0, beta=4 log2 1_[1,2]。B を差分で解いて極限と比べる
r5, c5, h = math.log(2), 4 * math.log(2), 0.001
t = np.arange(0, 14 + h / 2, h)
kv = np.where((t > 1 - 1e-9) & (t < 2 + 1e-9), c5, 0.0)
kv[int(round(1 / h))] = kv[int(round(2 / h))] = c5 / 2
for lo, lim_b, lim_n in ((0, 100.0, 100 / r5), (1, 100 * (4 * r5 - 2), 100 * (4 - 2 / r5))):
    ages = lo + np.arange(0, 1 + h / 2, h)
    G = np.array([100 * trap(np.where((ages + tt > 1 - 1e-9) & (ages + tt < 2 + 1e-9), c5, 0.0), h) if tt <= 2 else 0.0 for tt in t])
    B = volterra(kv, G, h)
    check("B5 B", abs(B[-1] * math.exp(-r5 * t[-1]) / lim_b - 1) < 5e-3)
    check("B5 N", abs((100 + trap(B, h)) * math.exp(-r5 * t[-1]) / lim_n - 1) < 5e-3)
check("B5 numbers", abs(100 / 0.6931 - 144) < 0.5 and abs(100 * (4 * r5 - 2) - 77) < 0.5 and abs(100 * (4 - 2 / r5) - 111) < 0.5)
# D1：線形化の特性方程式。beta=100 1_[1,1.1], mu=20 1_(1.75,inf)
xg, wg = np.polynomial.legendre.leggauss(100)
s = 1.05 + 0.05 * xg
A, M = 1.75, 20.0


def F(z):
    lhat = (1 - np.exp(-z * A)) / z + np.exp(-z * A) / (z + M)
    return np.sum(0.5 * wg * np.exp(-z * s)) - math.log(10) / (A + 1 / M) * lhat - 1


z = 0.1 + 6.2j
for _ in range(30):
    z -= F(z) * 2e-6 / (F(z + 1e-6) - F(z - 1e-6))
check("D1 unstable", abs(F(z)) < 1e-9 and abs(z.real - 0.12) < 5e-3 and abs(z.imag - 6.19) < 5e-3)

print("FAIL:", FAIL)
sys.exit(1 if FAIL else 0)
