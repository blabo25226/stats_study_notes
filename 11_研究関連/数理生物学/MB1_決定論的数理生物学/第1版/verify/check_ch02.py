"""MB1 第2章の本文と解答の数値・恒等式・有限の反例を確かめる。

本文の式を写すだけでなく、RK4 の数値解、多項式の根の総当たり、差分で別に確かめる。
乱数は使わない。不一致があれば非 0 で終わる。
"""
import math
import sys

import numpy as np

FAIL = []


def check(name, cond):
    if not cond:
        FAIL.append(name)
        print("FAIL:", name)


def rk4(f, x, t_end, dt):
    n = int(round(t_end / dt))
    t = 0.0
    for _ in range(n):
        k1 = f(t, x)
        k2 = f(t + dt / 2, x + dt * k1 / 2)
        k3 = f(t + dt / 2, x + dt * k2 / 2)
        k4 = f(t + dt, x + dt * k3)
        x += dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6
        t += dt
    return x


def hit_zero(f, x, dt=1e-4, level=0.0, tmax=200.0):
    """x が level を下回る時刻（RK4、最後の刻みは線形補間）。"""
    t = 0.0
    while t < tmax:
        y = rk4(lambda s, z: f(z), x, dt, dt)
        if y <= level:
            return t + dt * (x - level) / (x - y)
        x, t = y, t + dt
    return math.inf


# ---- 密度効果 ----
for name, g in [("logistic", lambda N: 1 - N / 5), ("gompertz", lambda N: math.log(5 / N))]:
    for N0 in [0.3, 4.0, 12.0]:
        val = rk4(lambda t, N: N * g(N), N0, 40.0, 0.01)
        check(f"thm density {name} {N0}", abs(val - 5) < 1e-6)
# ロジスティックの解の式
val = rk4(lambda t, N: 0.7 * N * (1 - N / 100), 5.0, 6.0, 0.001)
check("logistic formula", abs(val - 100 * 5 / (5 + 95 * math.exp(-4.2))) < 1e-8)
# (H3) を外した例と (H1) を外した例
check("cex H3 grows", rk4(lambda t, N: N / (1 + N), 1.0, 200.0, 0.05) > 150)
N, t, dt = 0.5, 0.0, 1e-4
while N < 1 - 1e-6 and t < 50:
    N = min(1.0, rk4(lambda s, z: z * np.cbrt(1 - z), N, dt, dt))
    t += dt
check("cex H1 finite time", t <= 3 * 0.5 ** (2 / 3) / (2 * 0.5) + 1e-3)

# ---- アリー効果 ----
r, A, K = 1.0, 0.3, 1.0
fa = lambda t, N: r * N * (N / A - 1) * (1 - N / K)
for N0, lim in [(0.29, 0.0), (0.31, 1.0), (1.8, 1.0)]:
    check(f"allee {N0}", abs(rk4(fa, N0, 80.0, 0.01) - lim) < 1e-6)
d = lambda x0, e=1e-6: (fa(0, x0 + e) - fa(0, x0 - e)) / (2 * e)
check("allee derivatives", abs(d(0) + 1) < 1e-6 and abs(d(A) - (1 - A)) < 1e-6 and abs(d(K) + (K / A - 1)) < 1e-6)
for a in [-0.4, 0.0, -2.0]:  # 弱いアリー効果・境界・A<=-K
    for N0 in [0.05, 2.0]:
        check(f"weak allee A={a} {N0}", abs(rk4(lambda t, N: 2 * N * (N - a) * (1 - N), N0, 400.0, 0.01) - 1) < 2e-3)
xs = np.linspace(0, 2, 200001)
for a in [-0.4, 0.3]:
    gv = (xs - a) * (1 - xs)
    check("per capita max", abs(xs[gv.argmax()] - (a + 1) / 2) < 1e-4 and abs(gv.max() - (1 - a) ** 2 / 4) < 1e-8)

# ---- 一定量の収穫 ----
def harvest(eta):
    return lambda x: x * (1 - x) - eta


for eta, x0 in [(3 / 16, 1 / 8), (0.21, 0.25), (0.25, 0.3), (0.27, 1.0), (0.5, 1.0), (1.0, 0.4), (0.27, 0.7)]:
    if eta < 0.25:
        D = math.sqrt(1 - 4 * eta)
        xm, xp = (1 - D) / 2, (1 + D) / 2
        exact = math.log(xm * (xp - x0) / (xp * (xm - x0))) / D
    elif eta == 0.25:
        exact = 4 * x0 / (1 - 2 * x0)
    else:
        w = math.sqrt(eta - 0.25)
        exact = (math.atan((2 * x0 - 1) / (2 * w)) + math.atan(1 / (2 * w))) / w
        check("tau bound", exact <= min(math.pi / w, x0 / w**2) + 1e-12)
    num = hit_zero(harvest(eta), x0)
    check(f"tau0 eta={eta} x0={x0}: {exact} {num}", abs(exact - num) < 1e-5)
check("reidai (1)", abs(2 * math.log(5 / 3) - 1.02) < 0.005)
check("reidai (2)", abs(hit_zero(harvest(0.5), 1.0) - math.pi) < 1e-5)
w = math.sqrt(0.02)
T_cross = hit_zero(harvest(0.27), 0.7, level=0.3)
check("fig2.1b crossing", abs(T_cross - 2 / w * math.atan(0.2 / w)) < 1e-4 and abs(T_cross - 13.5) < 0.05)
for back, rec in [(17.0, True), (19.0, False)]:
    x, t, dt = 0.7, 0.0, 0.005
    while t < 150 and x > 0:
        eta = 0.27 if 5 <= t + dt / 2 < back else 0.21
        x = rk4(lambda s, z: z * (1 - z) - eta, x, dt, dt)
        t += dt
    check(f"restore at {back}", (abs(x - 0.7) < 1e-3) == rec and (x <= 0) == (not rec))
# 最大持続収穫量と緩和の率
for eta in [0.21, 0.2475]:
    xp = (1 + math.sqrt(1 - 4 * eta)) / 2
    lam = -(harvest(eta)(xp + 1e-6) - harvest(eta)(xp - 1e-6)) / 2e-6
    check("relax", abs(lam - math.sqrt(1 - 4 * eta)) < 1e-6)

# ---- 比例収穫 ----
for beta, x0 in [(0.5, 0.01), (0.9, 2.0)]:
    check("effort", abs(rk4(lambda t, x: x * (1 - x - beta), x0, 300.0, 0.02) - (1 - beta)) < 1e-6)
check("effort extinct", 0 < rk4(lambda t, x: x * (1 - x - 1.5), 1.0, 50.0, 0.01) < 1e-9)
b = np.linspace(0, 1, 100001)
check("MSY", abs(b[(b * (1 - b)).argmax()] - 0.5) < 1e-4)

# ---- 捕食 ----
def pos_roots(rho, kap):
    # rho (kap - x)(1 + x^2) = kap x
    rt = np.roots([-rho, rho * kap, -(rho + kap), rho * kap])
    return sorted(z.real for z in rt if abs(z.imag) < 1e-7 and z.real > 0)


def folds(kap):
    return sorted(z.real for z in np.roots([2, -kap, 0, kap]) if abs(z.imag) < 1e-9 and z.real > 0)


q = lambda x, kap: kap * x / ((kap - x) * (1 + x * x))
n_checked = 0
for kap in [1.0, 3.0, 5.0, 5.19, 5.3, 6.75, 10.0, 20.0]:
    for rho in np.linspace(0.05, 1.5, 291):
        n = len(pos_roots(rho, kap))
        if kap <= 3 * math.sqrt(3):
            exp = 1
        else:
            x1, x2 = folds(kap)
            lo, hi = q(x2, kap), q(x1, kap)
            if min(abs(rho - lo), abs(rho - hi)) < 1e-4:
                continue
            check("fold ranges", 1 < x1 < math.sqrt(3) < x2 < kap and lo < hi)
            exp = 3 if lo < rho < hi else 1
        check(f"count kap={kap} rho={rho:.3f}", n == exp)
        n_checked += 1
print("count grid points:", n_checked)
xr = pos_roots(0.5, 10)
check("reidai three", np.allclose(xr, [4 - math.sqrt(11), 2, 4 + math.sqrt(11)]))
f10 = lambda t, x: 0.5 * x * (1 - x / 10) - x * x / (1 + x * x)
check("basin low", abs(rk4(f10, 1.99, 200, 0.01) - xr[0]) < 1e-6)
check("basin high", abs(rk4(f10, 2.01, 200, 0.01) - xr[2]) < 1e-6)
x1, x2 = folds(10)
check("folds 10", abs(q(x1, 10) - 0.560) < 5e-4 and abs(q(x2, 10) - 0.384) < 5e-4)
s3 = math.sqrt(3)
check("cusp", abs(2 * s3**3 / (s3**2 - 1) - 3 * s3) < 1e-12 and abs(2 * s3**3 / (1 + s3**2) ** 2 - 3 * s3 / 8) < 1e-12)
for x in [1.2, 1.5, 2.0, 4.0]:  # 曲線の式：f=0 かつ f'=0（差分）
    kap, rho = 2 * x**3 / (x * x - 1), 2 * x**3 / (1 + x * x) ** 2
    f = lambda z: rho * z * (1 - z / kap) - z * z / (1 + z * z)
    check("curve", abs(f(x)) < 1e-12 and abs((f(x + 1e-6) - f(x - 1e-6)) / 2e-6) < 1e-7)
# 準静的な往復
def settle(rho, x0):
    return rk4(lambda t, x: rho * x * (1 - x / 10) - x * x / (1 + x * x), x0, 1500, 0.05)


x = settle(0.3, 0.1)
path = []
for rho in [0.45, 0.65, 0.45, 0.3]:
    x = settle(rho, x)
    path.append(x)
check("hysteresis", path[0] < 1.2 < 4.8 < path[2] and path[3] < 1.2)
# 演習 B3
x1, x2 = folds(27 / 4)
check("B3", abs(x1 - (3 + math.sqrt(297)) / 16) < 1e-9 and abs(x2 - 3) < 1e-9
      and abs(q(x1, 6.75) - 0.599) < 5e-4 and abs(q(x2, 6.75) - 0.54) < 1e-12)

# ---- 離散の時間 ----
for rho in [0.3, 1.0]:
    n = 0.01
    seq = [n]
    for _ in range(2000):
        n = n + rho * n * (1 - n)
        seq.append(n)
    check("euler monotone", all(b >= a - 1e-15 for a, b in zip(seq, seq[1:])) and max(seq) <= 1 + 1e-12 and abs(n - 1) < 1e-6)
for rho in [2.1, 2.3, 2.44, 2.5, 3.0]:
    P = np.polynomial.Polynomial([0, 1 + rho, -rho])
    FF = P(P) - np.polynomial.Polynomial([0, 1])
    roots = [z.real for z in FF.roots() if abs(z.imag) < 1e-9 and abs(z.real) > 1e-8 and abs(z.real - 1) > 1e-8]
    formula = sorted((rho + 2 + s * math.sqrt(rho * rho - 4)) / (2 * rho) for s in (-1, 1))
    check(f"2-cycle roots {rho}", np.allclose(sorted(roots), formula))
    p = formula[0]
    num = (P(P)(p + 1e-6) - P(P)(p - 1e-6)) / 2e-6
    check(f"2-cycle multiplier {rho}", abs(num - (5 - rho**2)) < 1e-4)
for rho in [1.2, 1.9]:
    P = np.polynomial.Polynomial([0, 1 + rho, -rho])
    FF = P(P) - np.polynomial.Polynomial([0, 1])
    check("no 2-cycle", all(abs(z.imag) > 1e-6 or min(abs(z.real), abs(z.real - 1)) < 1e-6 for z in FF.roots()))
for n in [0.1, 0.7, 1.3]:
    F = lambda z: z + 3 * z * (1 - z)
    w = 3 * n / 4
    check("conjugacy", abs(3 * F(n) / 4 - 4 * w * (1 - w)) < 1e-12)
    check("dk identity", abs((F(n) - 1) - (1 - 3 * n) * (n - 1)) < 1e-12)
for rho in [0.5, 2.5, 6.0]:
    n0 = 0.05
    exact = math.exp(rho) * n0 / (1 + (math.exp(rho) - 1) * n0)
    check("Beverton-Holt", abs(rk4(lambda t, x: x * (1 - x), n0, rho, rho / 20000) - exact) < 1e-9)
# 演習 A3
F = lambda z: z + 2.5 * z * (1 - z)
check("A3", np.allclose([F(0.8), F(F(0.8)), F(F(F(0.8)))], [1.2, 0.6, 1.2]))

# ---- 感度と情報量 ----
def logN(t, K, r=1.0, N0=10.0):
    return math.log(K * N0 * math.exp(r * t) / (K + N0 * (math.exp(r * t) - 1)))


for t in [0.5, 2.0, 6.0]:
    u = math.exp(logN(t, 1000)) / 1000
    dK = (logN(t, 1000 * math.exp(1e-6)) - logN(t, 1000 * math.exp(-1e-6))) / 2e-6
    dr = (logN(t, 1000, math.exp(1e-6)) - logN(t, 1000, math.exp(-1e-6))) / 2e-6
    check("sens K", abs(dK - u * (1 - math.exp(-t))) < 1e-6)
    check("sens r", abs(dr - t * (1 - u)) < 1e-6)
    diff = logN(t, 2000) - logN(t, 1000)
    check("sens bound", 0 <= diff <= u * (1 - math.exp(-t)) * math.log(2))
check("K=1000/2000 at t=2", abs(math.exp(logN(2, 1000)) - 69.5) < 0.05 and abs(math.exp(logN(2, 2000)) - 71.6) < 0.05)
ss = []
for E in [2, 4, 8, 200]:
    t = math.log(E)
    s = (logN(t, 1000 * math.exp(1e-6)) - logN(t, 1000 * math.exp(-1e-6))) / 2e-6  # K/N0=100
    ss.append(s)
check("B4 s", np.allclose(ss[:3], [1 / 101, 3 / 103, 7 / 107], atol=1e-6))
sd3 = 0.1 / math.sqrt(sum(s * s for s in ss[:3]))
sd4 = 0.1 / math.sqrt(sum(s * s for s in ss))
check("B4 sd", abs(sd3 - 1.38) < 0.005 and abs(sd4 - 0.149) < 0.0005)

# ---- 演習 ----
r = 0.8
check("A1", abs(math.exp(math.log(0.25) * math.exp(-math.log(2))) - 0.5) < 1e-12)
t = hit_zero(lambda N: 0.8 * N * (1 - N / 1000) - 150, 200.0, dt=1e-3)
check(f"A2 {t}", abs(t - 2 * math.log(11 / 3) / 0.8) < 1e-4 and abs(t - 3.25) < 0.005)
a = 0.3
ec = (1 - a) ** 2 / (4 * a)
g = lambda x, e: (x / a - 1) * (1 - x) - e
for x0, lim in [(0.45, None), (0.9, None)]:
    e = 0.5 * ec
    rts = sorted(np.roots([1, -(1 + a), a * (1 + e)]).real)
    val = rk4(lambda t, x: x * g(x, e), x0, 400, 0.02)
    check("B1", abs(val - (rts[1] if x0 > rts[0] else 0)) < 1e-6 and a < rts[0] < rts[1] < 1)
m = (1 + a) / 2
h = 1e-4
check("B1 sn", abs(g(m, ec)) < 1e-12 and abs(((m + h) * g(m + h, ec) - 2 * m * g(m, ec) + (m - h) * g(m - h, ec)) / h**2 + 2 * m / a) < 1e-4)
for T, rec in [(2 * math.pi - 0.05, True), (2 * math.pi + 0.05, False)]:
    x = rk4(lambda t, z: z * (1 - z) - 5 / 16, 0.75, T, T / 20000)
    check("B2 formula", abs(x - (0.5 + 0.25 * math.tan(math.pi / 4 - T / 4))) < 1e-9)
    check("B2 recover", (x > 0.25) == rec)
check("B2 zero", abs(hit_zero(harvest(5 / 16), 0.75) - (math.pi + 4 * math.atan(2))) < 1e-5)
# C1：凹な F の例 F = x(1-x)(1+x/2) で上界
F = lambda x: x * (1 - x) * (2 + x)  # F'' = -2-6x < 0 (x>=0)
M = max(F(z) for z in np.linspace(0, 1, 200001))
for x0 in [0.2, 1.0, 1.7]:
    check("C1 bound", hit_zero(lambda x: F(x) - (M + 0.1), x0, dt=1e-3) <= x0 / 0.1 + 1e-9)
# C2：リッカー
for rho in [2.05, 2.5, 3.5]:
    R = lambda n: n * math.exp(rho * (1 - n))
    G = lambda n: R(R(n)) - n
    lo, hi = 1e-6, 1 - 1e-3
    check("C2 signs", G(lo) > 0 and G(hi) < 0)
    for _ in range(200):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if G(mid) > 0 else (lo, mid)
    check("C2 2-cycle", abs(R(lo) - lo) > 0.01 and abs(R(R(lo)) - lo) < 1e-9)
# D1：上下の境界
for alpha, T in [(0.5, 1.0), (0.5, 20.0)]:
    f = lambda eta: (lambda t, x: (1 + alpha * math.sin(2 * math.pi * t / T)) * x * (1 - x) - eta)
    eta = (1 - alpha) / 4
    xs_ = (1 - math.sqrt(1 - 4 * eta / (1 - alpha))) / 2
    x = xs_
    lowest = x
    t, dt = 0.0, 0.005
    for _ in range(20000):
        k = f(eta)
        k1 = k(t, x); k2 = k(t + dt / 2, x + dt * k1 / 2); k3 = k(t + dt / 2, x + dt * k2 / 2); k4 = k(t + dt, x + dt * k3)
        x += dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6
        t += dt
        lowest = min(lowest, x)
    check("D1 lower", lowest >= xs_ - 1e-9)

# ---- 例題2.1：しきい値の下で減る時間 ----
a = 0.2
x0, x1 = 0.1, 0.05
closed = math.log(x0 / x1) + math.log((a - x1) / (a - x0)) / (1 - a) + a / (1 - a) * math.log((1 - x0) / (1 - x1))
num = hit_zero(lambda x: x * (x / a - 1) * (1 - x), x0, level=x1)
check(f"reidai allee {closed} {num}", abs(closed - num) < 1e-5 and abs(closed - 1.1865) < 5e-4 and abs(closed - 1.19) < 5e-3)
for x in [0.01, 0.07, 0.15]:  # 部分分数
    lhs = a / (x * (a - x) * (1 - x))
    rhs = 1 / x + 1 / ((1 - a) * (a - x)) - a / ((1 - a) * (1 - x))
    check("partial fractions", abs(lhs - rhs) < 1e-9)

# ---- 演習 A4 ----
fa4 = lambda t, N: 0.5 * N * (N / 20 - 1) * (1 - N / 100)
for N0, lim in [(10, 0.0), (30, 100.0), (150, 100.0)]:
    check(f"A4 {N0}", abs(rk4(fa4, N0, 80.0, 0.01) - lim) < 1e-6)
for N, val in [(0, -0.5), (20, 0.4), (100, -2.0)]:
    check(f"A4 derivative {N}", abs((fa4(0, N + 1e-5) - fa4(0, N - 1e-5)) / 2e-5 - val) < 1e-6)

# ---- 定理2.10(b)：平衡点が1つの場合の行き先 ----
for rho in [0.3, 0.65]:
    root = pos_roots(rho, 10)
    check("single root", len(root) == 1)
    for x0 in [0.05, 2.0, 12.0]:
        v = rk4(lambda t, x: rho * x * (1 - x / 10) - x * x / (1 + x * x), x0, 600, 0.02)
        check(f"single attractor rho={rho} x0={x0}", abs(v - root[0]) < 1e-6)

# ---- 演習 B4：局所的に不偏な線形推定量 ----
sv = np.array(ss[:3])
m = lambda th: np.array([logN(math.log(E), math.exp(th)) for E in [2, 4, 8]])
th0 = math.log(1000)
Ed = lambda th: th0 + float(sv @ (m(th) - m(th0))) / float(sv @ sv)
check("B4 local unbiased", abs(Ed(th0) - th0) < 1e-12 and abs((Ed(th0 + 1e-5) - Ed(th0 - 1e-5)) / 2e-5 - 1) < 1e-5)

# ---- 演習 D1：eta_c は (1-alpha)/4 と 1/4 の間 ----
def survives(eta, alpha, T, steps=400):
    """1周期写像 Phi に Phi(x) >= x となる x があるか（周期解の有無）。"""
    h = T / steps
    x = np.linspace(0.05, 1.5, 2901)
    alive = np.ones_like(x, dtype=bool)
    x0 = x.copy()
    f = lambda t, x: (1 + alpha * math.sin(2 * math.pi * t / T)) * x * (1 - x) - eta
    t = 0.0
    for _ in range(steps):
        k1 = f(t, x); k2 = f(t + h / 2, x + h * k1 / 2); k3 = f(t + h / 2, x + h * k2 / 2); k4 = f(t + h, x + h * k3)
        x = x + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6
        t += h
        alive &= x > 0
        x = np.maximum(x, -1.0)
    return bool(np.any(alive & (x >= x0)))


for alpha, T in [(0.5, 1.0), (0.8, 10.0)]:
    lo, hi = (1 - alpha) / 4, 0.3
    check("D1 ends", survives(lo, alpha, T) and not survives(hi, alpha, T))
    for _ in range(12):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if survives(mid, alpha, T) else (lo, mid)
    check(f"D1 upper alpha={alpha} T={T}: {lo}", (1 - alpha) / 4 < lo < 0.25)

print("RESULT:", "PASS" if not FAIL else f"FAIL {len(FAIL)}")
sys.exit(1 if FAIL else 0)
