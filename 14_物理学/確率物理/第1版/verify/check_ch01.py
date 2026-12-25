"""第1章（ブラウン運動の物理）の本文と解答の数値・恒等式を assert で確かめる。不一致なら非0で終わる。"""
import itertools
import math

import numpy as np

kB, NA = 1.380649e-23, 6.02214076e23
checks = 0


def close(got, want, rel=0.01, name=""):
    global checks
    checks += 1
    assert abs(got - want) <= rel * abs(want), f"{name}: got {got!r}, want {want!r}"


def true(cond, name=""):
    global checks
    checks += 1
    assert cond, name


# ---- 例題 reidai:01-se と 3つの時間 ----
T, mu, r0 = 300.0, 1.0e-3, 0.5e-6
g = 6 * math.pi * mu * r0
D = kB * T / g
m = 4 / 3 * math.pi * r0**3 * 1000
tp = m / g
close(g, 9.42e-9, 0.002, "gamma")
close(kB * T, 4.14e-21, 0.002, "kT")
close(D, 0.44e-12, 0.005, "D")
close(math.sqrt(2 * D), 0.94e-6, 0.01, "rms 1s")
close(math.sqrt(120 * D), 7.3e-6, 0.01, "rms 60s")
close(m, 5.24e-16, 0.002, "mass")
close(tp, 56e-9, 0.01, "tau_p")
close(math.sqrt(kB * T / m), 2.8e-3, 0.01, "v thermal")
close(0.018 / NA, 3.0e-26, 0.01, "water molecule mass")
close(m / (0.018 / NA), 2e10, 0.15, "mass ratio")
close(1000 * r0**2 / mu, 2.5e-7, 0.001, "fluid time")
for dt, v in [(1.0, 0.94e-6), (1e-3, 30e-6), (1e-5, 0.30e-3)]:
    close(math.sqrt(2 * D * dt) / dt, v, 0.015, f"apparent speed {dt}")
mb = 4 / 3 * math.pi * r0**3 * 200
f = mb * 9.8
close(mb, 1.05e-16, 0.005, "buoyant mass")
close(f, 1.03e-15, 0.005, "force")
close(kB * T / f, 4.0e-6, 0.01, "height")
close(f / g, 0.11e-6, 0.02, "settling speed")

# Einstein 1905 の見積もり（17 C, mu=1.35e-3, 直径 1 um, N=6e23, R=8.31）
D0 = 8.31 * 290 / 6e23 / (6 * math.pi * 1.35e-3 * 0.5e-6)
close(math.sqrt(2 * D0), 0.8e-6, 0.02, "Einstein 1s")
close(math.sqrt(120 * D0), 6e-6, 0.05, "Einstein 1min")

# 例題 reidai:01-perrin
vol = math.pi / 6 * 0.75e-6**3
fp = vol * 200 * 9.8
kTp = fp * 6.0e-6 / 0.693
close(vol, 2.21e-19, 0.003, "volume")
close(fp, 4.33e-16, 0.003, "force perrin")
close(kTp, 3.75e-21, 0.003, "kT perrin")
close(8.31 * 293 / kTp, 6.5e23, 0.005, "N perrin")

# ---- 恒等式：ランジュバンの MSD ----
def h(u):
    return u - 1 + math.exp(-u) if u > 1e-2 else u**2 / 2 - u**3 / 6 + u**4 / 24 - u**5 / 120


for u in [1e-4, 0.03, 0.5, 1, 2, 7, 100]:
    true(u**2 / 2 * (1 - u / 3) - 1e-15 <= h(u) <= u**2 / 2 + 1e-15, f"h bounds {u}")
    true(u - 1 - 1e-12 <= h(u) <= u + 1e-12, f"h linear bounds {u}")
    # eq:01-xsol の分散の和
    e = math.exp(-u)
    s = (1 - e) ** 2 + 2 * (u - 2 * (1 - e) + 0.5 * (1 - e * e))
    if u > 0.02:
        close(s, 2 * (u - 1 + e), 1e-9, f"variance sum {u}")
    # 静止から放す場合：数値積分と閉じた式
    z = np.linspace(0, u, 20001)
    y = (1 - np.exp(-z)) ** 2
    integral = float(((y[1:] + y[:-1]) / 2 * np.diff(z)).sum())
    if u > 0.02:
        close(integral, u - 2 * (1 - e) + 0.5 * (1 - e * e), 1e-4, f"rest start {u}")
# 微分方程式 tau s' + s = 2D を差分で確認（D=tau=1）
for t in [0.1, 1.0, 5.0]:
    d = 1e-5
    s = lambda x: (2 * h(x + d) - 2 * h(x - d)) / (2 * d)
    close((s(t + 1e-3) - s(t - 1e-3)) / 2e-3 + s(t), 2.0, 1e-4, "ODE")

# ---- 定理 thm:01-overlap：総当たりと比較 ----
def var_brute(N, k, D=1.0, dt=1.0):
    n = N - k + 1
    A = np.zeros((n, N))
    for i in range(n):
        A[i, i:i + k] = 1
    C = 2 * D * dt * A @ A.T
    return 2 * float((C**2).sum()) / n**2


def var_formula(N, k, D=1.0, dt=1.0):
    n = N - k + 1
    s = n * k**2 + 2 * sum((n - j) * (k - j) ** 2 for j in range(1, min(k, n)))
    return 8 * D**2 * dt**2 * s / n**2


for N in [1, 2, 5, 9, 20, 31]:
    for k in range(1, N + 1):
        close(var_formula(N, k), var_brute(N, k), 1e-12, f"var N={N} k={k}")
        n = N - k + 1
        if n >= k:
            s = n * k * (2 * k * k + 1) / 3 - k * k * (k * k - 1) / 6
            close(8 * s / n**2, var_brute(N, k), 1e-12, f"closed N={N} k={k}")


def cov_M(N, k, l, D=1.0, dt=1.0):
    def mat(j):
        n = N - j + 1
        c = np.zeros((n, N + 1))
        idx = np.arange(n)
        c[idx, idx + j] = 1
        c[idx, idx] -= 1
        return c

    pos = 2 * D * dt * np.minimum.outer(np.arange(N + 1), np.arange(N + 1))
    C = mat(k) @ pos @ mat(l).T
    return 2 * float((C**2).sum()) / ((N - k + 1) * (N - l + 1))


def cov_M_fast(N, k, l, D=1.0, dt=1.0):
    """区間の重なりの長さから共分散を数える。"""
    nk, nl = N - k + 1, N - l + 1
    total = 0.0
    for h_ in range(-l + 1, k):
        overlap = min(k, h_ + l) - max(0, h_)
        pairs = min(nk, nl - h_) - max(0, -h_)
        if overlap > 0 and pairs > 0:
            total += pairs * (2 * D * dt * overlap) ** 2
    return 2 * total / (nk * nl)


for N in [7, 23]:
    for k in [1, 2, 5]:
        for l in [1, 3, 6]:
            close(cov_M_fast(N, k, l), cov_M(N, k, l), 1e-12, f"fast cov {N} {k} {l}")


def sd_fit(N, K, D=1.0, dt=1.0):
    ks = range(1, K + 1)
    norm = 2 * dt * sum(k * k for k in ks)
    V = sum(k * l * cov_M_fast(N, k, l) for k in ks for l in ks) / norm**2
    return math.sqrt(V) / D


table = {1: 0.0447, 2: 0.0514, 5: 0.0729, 10: 0.100, 50: 0.221}
got = {K: sd_fit(1000, K) for K in table}
print("SD(D_K)/D:", {K: round(v, 4) for K, v in got.items()})
for K, v in table.items():
    close(got[K], v, 0.006, f"fit SD K={K}")
close(math.sqrt(2 / 200), 0.10, 1e-9, "rel sd")

# C1
for N in [6, 10, 57]:
    close(var_formula(N, 2), 8 * (4 * (N - 1) + 2 * (N - 2)) / (N - 1) ** 2, 1e-12, "k=2")
    close(cov_M(N, 1, 2), 16 / N, 1e-12, "cov M1 M2")
    close(cov_M(N, 1, 1), 8 / N, 1e-12, "var M1")
    close(cov_M(N, 1, 2) / 8, cov_M(N, 1, 1) / 4, 1e-12, "C1(3)")

# ---- thm:01-rw の図の 10歩 ----
for x, p in zip([0, 2, 4, 6, 8, 10], [0.2461, 0.2051, 0.1172, 0.0439, 0.0098, 0.0010]):
    close(math.comb(10, (10 + x) // 2) / 1024, p, 0.03, f"binomial {x}")

# ---- 演習 ----
# A1
g1 = 6 * math.pi * mu * 2.5e-9
D1 = 1.381e-23 * 300 / g1
close(g1, 4.71e-11, 0.002, "A1 gamma")
close(D1, 8.79e-11, 0.002, "A1 D")
close((10e-6) ** 2 / (2 * D1), 0.569, 0.002, "A1 t1")
close((100e-6) ** 2 / (2 * D1), 56.9, 0.002, "A1 t2")
# A2
mm = 4 / 3 * math.pi * 1.4e-6**3 * 2000
ga = 6 * math.pi * 1.8e-5 * 1.4e-6
close(mm, 2.30e-14, 0.003, "A2 m")
close(ga, 4.75e-10, 0.002, "A2 gamma")
close(mm / ga, 48.4e-6, 0.002, "A2 tau")
close(math.sqrt(kB * 297 / mm), 0.422e-3, 0.003, "A2 v")
# A3
D3 = 0.10**2 / (2 * 0.010)
close(D3, 0.50, 1e-12, "A3 D")
close(math.sqrt(2 * D3 * 4.0), 2.0, 1e-12, "A3 sd")
close(math.erfc(1.96 / math.sqrt(2)), 0.050, 0.001, "A3 p")
exact = sum(math.comb(400, j) for j in range(401) if abs(2 * j - 400) * 0.10 > 3.92) / 2**400
close(exact, 0.051, 0.02, "A3 exact")
close(math.erfc(39.0 / 20.0 / math.sqrt(2)), 0.0512, 0.002, "A3 corrected")
# A4
m4 = 4 / 3 * math.pi * 0.2e-6**3 * 200
F4 = m4 * 9.8
H = 1.381e-23 * 300 / F4
close(m4, 6.70e-18, 0.002, "A4 m")
close(H, 63.1e-6, 0.003, "A4 H")
close(math.exp(-100e-6 / H), 0.205, 0.01, "A4 ratio")
close(1 / (2.7183 * 1.795), 0.205, 0.002, "A4 table")
close(math.exp(0.58), 1.786, 0.001, "A4 e^0.58")
close(math.exp(0.59), 1.804, 0.001, "A4 e^0.59")
close(math.exp(0.585), 1.795, 0.001, "A4 e^0.585")
# B1
u = 100.0
true(1 - h(u) / u <= 0.01 + 1e-12, "B1(1)")
true(100 * 56e-9 <= 5.6e-6 + 1e-12, "B1 time")
u = 0.03
true(1 - h(u) / (u * u / 2) <= 0.01, "B1(2)")
true(1.6e-9 / 56e-9 <= u, "B1(2) time")
# 反例 cex:01-ring：粒の生成 cn で定常になる（F=kT=1, gamma=1, D=2）
F_, D_ = 1.0, 2.0
c_ = F_**2 * (1 - D_)
n_ = lambda z: math.exp(F_ * z)
J_ = lambda z: F_ * n_(z) - D_ * (n_(z + 1e-5) - n_(z - 1e-5)) / 2e-5
close((J_(0.3 + 1e-4) - J_(0.3 - 1e-4)) / 2e-4, c_ * n_(0.3), 1e-5, "source counterexample")
# B3
for rho in [-0.5, 0.3, 0.8]:
    for n in [1, 2, 5, 8]:
        tot = 0.0
        for path in itertools.product([1, -1], repeat=n):
            p = 0.5
            for a, b in zip(path, path[1:]):
                p *= (1 + rho) / 2 if a == b else (1 - rho) / 2
            tot += p * sum(path) ** 2
        formula = n * (1 + rho) / (1 - rho) - 2 * rho * (1 - rho**n) / (1 - rho) ** 2
        close(tot, formula, 1e-10, f"B3 {rho} {n}")
close((1 + 0.8) / (1 - 0.8), 9.0, 1e-12, "B3 ratio")
# B4
Dh = 176 / (2 * 200 * 1.0)
close(Dh, 0.44, 1e-12, "B4 D")
close(Dh * math.sqrt(2 / 200), 0.044, 1e-9, "B4 sd")
g4 = 6 * math.pi * 1e-3 * 0.5e-6
close(g4 * Dh * 1e-12, 4.147e-21, 0.001, "B4 kT")
close(8.31 * 300 / (g4 * Dh * 1e-12), 6.01e23, 0.002, "B4 N")
close(math.hypot(0.1, 0.02), 0.102, 0.001, "B4 rel")
# C2
kap = 1.0e-6
gc = 9.42e-9
close(math.sqrt(kB * 300 / kap), 6.44e-8, 0.002, "C2 sd")
close(gc / kap, 9.42e-3, 1e-9, "C2 time")
x = 1.0e-3 / (gc / kap)
close((1 - math.exp(-x)) / x, 0.949, 0.002, "C2 ratio")
# C3: 電信過程。格子で正確に計算して比べる
v, lam, t = 1.0, 2.0, 1.3
msd = v**2 / lam * (t - (1 - math.exp(-2 * lam * t)) / (2 * lam))
s = np.linspace(0, t, 2001)
w = np.full(s.size, s[1] - s[0])
w[[0, -1]] /= 2
C = v**2 * np.exp(-2 * lam * np.abs(np.subtract.outer(s, s)))
close(float(w @ C @ w), msd, 1e-4, "C3 msd")
tpc, Dc = 1 / (2 * lam), v**2 / (2 * lam)
close(2 * Dc * (t - tpc * (1 - math.exp(-t / tpc))), msd, 1e-12, "C3 match")
true(math.erf(1 / math.sqrt(2)) < 1, "C3 gaussian leaks")

# 1.5節：非圧縮の水の中の球（直径1um、水と同じ密度）。時間は tau_f = rho a^2/mu を単位とする。
# 速度相関のラプラス変換は (k_B T/m*) / (s + 3 sqrt(s) + 3)
from mpmath import mp, mpc, mpf, sqrt, exp, erfc, quad, invertlaplace

mp.dps = 30
tau_f = 1000 * 0.5e-6**2 / 1e-3
close(tau_f, 2.5e-7, 1e-9, "tau_f")
za = mpc(-1.5, sqrt(3) / 2)
zb = za.conjugate()


def vacf(t):
    fa, fb = (z * exp(z * z * t) * erfc(-z * sqrt(t)) for z in (za, zb))
    return ((fa - fb) / (za - zb)).real


def msd_ratio(t):  # MSD(t)/t^2 を k_B T/m* で割った値（u = v^2 と置換）
    return 2 / t**2 * quad(lambda v: (t - v * v) * vacf(v * v) * 2 * v, [0, sqrt(t)])


close(float(vacf(mpf(1) / 250)), float(invertlaplace(lambda s: 1 / (s + 3 * sqrt(s) + 3), mpf(1) / 250)), 1e-6, "vacf inverse Laplace")
close(float(msd_ratio(mpf(10) / 250)), 0.7, 0.02, "MSD/t^2 at 10 ns")
close(float(msd_ratio(mpf(1) / 250)), 0.9, 0.02, "MSD/t^2 at 1 ns")



def msd_over_2Dt(t):  # D = k_B T tau_f / (3 m*) なので MSD/(2Dt) = 3 L^{-1}[C(s)/s^2](t)/t
    return 3 * invertlaplace(lambda s: 1 / ((s + 3 * sqrt(s) + 3) * s**2), t, method="talbot") / t


tau_p_f = mpf(2) / 9  # tau_p / tau_f（水と同じ密度の球）
close(float(msd_over_2Dt(mpf(10) / 250)), float(1.5 * msd_ratio(mpf(10) / 250) * mpf(10) / 250), 1e-6, "MSD/2Dt two ways")
close(float(msd_over_2Dt(100 * tau_p_f)), 0.79, 0.01, "MSD/2Dt at 100 tau_p")
close(float(msd_over_2Dt(mpf(40))), 0.84, 0.01, "MSD/2Dt at 10 us")
close(float(msd_over_2Dt(mpf(4000))), 0.98, 0.01, "MSD/2Dt at 1 ms")

print(f"OK: {checks} checks passed")
