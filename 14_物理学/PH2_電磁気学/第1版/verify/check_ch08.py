"""PH2 第8章の検算。本文と解答の数値・恒等式・反例を、別の方法（節点法の数値解、時間積分、
数値積分、梯子回路、総当たりの探索）で確かめる。乱数はシード固定。不一致があれば非0で終わる。
"""
import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.optimize import minimize_scalar

rng = np.random.default_rng(20261228)
n_checks = 0


def close(a, b, tol=1e-8, label=""):
    global n_checks
    n_checks += 1
    assert abs(a - b) <= tol * max(abs(b), 1e-30), (label, a, b)


def true(c, label=""):
    global n_checks
    n_checks += 1
    assert c, label


# ---- 部品の数値 ----
mu0 = 4e-7 * np.pi
close(mu0 * 100**2 * np.pi * 0.01**2 / 0.1, 3.95e-5, 2e-3, "solenoid")
c0 = 3.00e8
for f, v in [(1e3, 2.09e-6), (80e6, 0.168), (2.4e9, 5.03)]:
    close(2 * np.pi * f * 0.1 / c0, v, 5e-3, "lumped")

# 反例：2つの電圧計
I = 1.0 / 1000
close(I * 100, 0.10)
close(-I * 900, -0.90)
close(I * 100 - (-I * 900), 1.0)

# RC の段差：熱 = CV^2/2（R を変えて数値積分）
for R, C, V0 in [(1.0, 1.0, 1.0), (1e4, 1e-4, 5.0), (7.0, 0.3, 2.0)]:
    tau = R * C
    heat = quad(lambda t: R * (V0 / R * np.exp(-t / tau)) ** 2, 0, 60 * tau, epsabs=0, epsrel=1e-12)[0]
    close(heat, C * V0**2 / 2, 1e-8, "heat")
close(1.0 * np.log(10), 2.3026, 1e-4)


# ---- 回路網：節点法で解く ----
def solve_net(branches, n_nodes, w, inj=None, src=None):
    """branches: (a, b, kind, value)。節点0を接地、節点1が端子。inj: 端子へ流し込む電流。
    src: (枝番号, e) 枝の直列電圧源 V_ab = z I + e。戻り値 (電位, 枝電流)。"""
    z = [v if k == "R" else (1j * w * v if k == "L" else 1 / (1j * w * v)) for _, _, k, v in branches]
    Y = np.zeros((n_nodes, n_nodes), complex)
    rhs = np.zeros(n_nodes, complex)
    for j, (a, b, _, _) in enumerate(branches):
        y = 1 / z[j]
        Y[a, a] += y
        Y[b, b] += y
        Y[a, b] -= y
        Y[b, a] -= y
        if src is not None and src[0] == j:
            rhs[a] += y * src[1]
            rhs[b] -= y * src[1]
    if inj is not None:
        rhs[1] += inj
    phi = np.zeros(n_nodes, complex)
    phi[1:] = np.linalg.solve(Y[1:, 1:], rhs[1:])
    cur = np.array([(phi[a] - phi[b] - (src[1] if src is not None and src[0] == j else 0)) / z[j]
                    for j, (a, b, _, _) in enumerate(branches)])
    return phi, cur


for trial in range(200):
    n = int(rng.integers(3, 7))
    br = [(i, i - 1, "R", float(rng.uniform(0.1, 3))) for i in range(1, n)]  # 全体をつなぐ抵抗の木
    for _ in range(6):
        a, b = rng.choice(n, 2, replace=False)
        br.append((int(a), int(b), str(rng.choice(["R", "L", "C"])), float(rng.uniform(0.1, 3))))
    w = float(rng.uniform(0.1, 5))
    phi, cur = solve_net(br, n, w, inj=1.0)
    Z = phi[1]
    ReZ = sum(v * abs(cur[j]) ** 2 for j, (_, _, k, v) in enumerate(br) if k == "R")
    close(Z.real, ReZ, 1e-7, "passivity")
    true(Z.real >= -1e-12, "ReZ>=0")
    full = sum(v * abs(cur[j]) ** 2 if k == "R" else
               (1j * w * v * abs(cur[j]) ** 2 if k == "L" else -1j * w * v * abs(phi[a] - phi[b]) ** 2)
               for j, (a, b, k, v) in enumerate(br))
    close(Z, full, 1e-7, "tellegen")
    # 雑音：各抵抗の電圧源から端子への伝達を直接解き、和が ReZ になるか
    S = 0.0
    for j, (_, _, k, v) in enumerate(br):
        if k == "R":
            phiB, _ = solve_net(br, n, w, src=(j, 1.0))
            true(abs(abs(phiB[1]) - abs(cur[j])) < 1e-9, "reciprocity")  # 伝達が0の枝があるので絶対誤差
            S += abs(phiB[1]) ** 2 * v
    close(S, ReZ, 1e-7, "noise sum")


# ---- 直列回路：Q の3つの意味 ----
def vc(w, Q):
    return 1 / abs(1 - w**2 + 1j * w / Q)


for Q in [0.8, 2.0, 5.0, 30.0]:
    P = lambda w: (1 / Q) / abs(1 / Q + 1j * (w - 1 / w)) ** 2
    from scipy.optimize import brentq
    w1 = brentq(lambda w: P(w) - P(1) / 2, 1e-4, 1)
    w2 = brentq(lambda w: P(w) - P(1) / 2, 1, 1e4)
    close(w2 - w1, 1 / Q, 1e-9, "bandwidth")
    close(vc(1, Q), Q)
    r = minimize_scalar(lambda w: -vc(w, Q), bounds=(1e-3, 3), method="bounded", options={"xatol": 1e-10})
    close(r.x, np.sqrt(1 - 1 / (2 * Q**2)), 1e-6, "peak position")
    close(-r.fun, Q / np.sqrt(1 - 1 / (4 * Q**2)), 1e-9, "peak value")
    # 自由減衰：1周期の蓄えの比
    wd = np.sqrt(1 - 1 / (4 * Q**2))
    T = 2 * np.pi / wd
    sol = solve_ivp(lambda t, y: [y[1], -y[1] / Q - y[0]], (0, T), [1.0, 0.3], rtol=1e-11, atol=1e-13)
    E = lambda y: (y[0] ** 2 + y[1] ** 2) / 2
    ratio = E(sol.y[:, -1]) / E(sol.y[:, 0])
    close(ratio, np.exp(-2 * np.pi / (Q * wd)), 1e-7, "decay")
    close(2 * np.pi / (1 - ratio), 2 * np.pi / (1 - np.exp(-2 * np.pi / np.sqrt(Q**2 - 0.25))), 1e-6)
close(2 * np.pi / (1 - np.exp(-2 * np.pi / np.sqrt(24.75))), 8.76, 1e-3)
big = 1000.0
close(2 * np.pi / (1 - np.exp(-2 * np.pi / np.sqrt(big**2 - 0.25))) - big, np.pi, 2e-3, "Q+pi")

# 並列の反例 r=0.5, L=C=1
Zp = lambda w: (0.5 + 1j * w) / (1 - w**2 + 1j * w * 0.5)
close(brentq(lambda w: Zp(w).imag, 0.2, 2), 0.866, 1e-3)
r = minimize_scalar(lambda w: -abs(Zp(w)), bounds=(0.2, 2), method="bounded")
close(r.x, 0.987, 1e-3)

# ラジオ
L, Rr, f0 = 200e-6, 10.0, 954e3
w0 = 2 * np.pi * f0
C = 1 / (w0**2 * L)
close(C, 139e-12, 3e-3)
Q = w0 * L / Rr
close(Q, 120, 2e-3)
close(f0 / Q, 7.96e3, 2e-3)
ratio = lambda f: (abs(Rr + 1j * (2 * np.pi * f * L - 1 / (2 * np.pi * f * C))) / Rr) ** -2
x = Q * (963 / 954 - 954 / 963)
close(x, 2.25, 3e-3)
close(ratio(963e3), 0.165, 2e-2)
true(ratio(1054e3) < 0.002 and ratio(854e3) < 0.002, "100 kHz off")
# 演習 B3
close(1 / ((2 * np.pi * 530e3) ** 2 * L), 451e-12, 2e-3)
close(1 / ((2 * np.pi * 1600e3) ** 2 * L), 49.5e-12, 1e-2)
xs = 963 / 954 - 954 / 963
close(xs, 0.018780, 1e-4)
Qn = np.sqrt(99) / xs
close(Qn, 530, 2e-3)
close(w0 * L / Qn, 2.26, 5e-3)
gain = lambda R: 1 / (1 + (w0 * L / R * xs) ** 2)
true(gain(2.26) <= 0.01 and gain(2.2) <= 0.01 and gain(2.3) > 0.01, "R upper bound")
close(f0 / Qn, 1.80e3, 5e-3)


# ---- 安定性の反例 ----
sol = solve_ivp(lambda t, y: [y[1], np.cos(t) - y[0]], (0, 100), [0, 0], rtol=1e-11, atol=1e-13, t_eval=[31.3, 100])
for t, y in zip(sol.t, sol.y[0]):
    close(y, t * np.sin(t) / 2, 1e-6, "LC resonance")
# 約分で隠れた不安定（tau=1）: z' = -z + u, w = u - 2z, y' = y + w
f = lambda t, s: [-s[0] + np.sin(t), s[1] + np.sin(t) - 2 * s[0]]
sol = solve_ivp(f, (0, 8), [0, 0], rtol=1e-12, atol=1e-14)
lp = solve_ivp(lambda t, s: [-s[0] + np.sin(t)], (0, 8), [0], rtol=1e-12, atol=1e-14)
close(sol.y[1, -1], lp.y[0, -1], 1e-5, "cancellation, zero state")
sol2 = solve_ivp(f, (0, 8), [0, 1e-3], rtol=1e-12, atol=1e-14)
close(sol2.y[1, -1] - sol.y[1, -1], 1e-3 * np.exp(8), 1e-5, "perturbation grows")
# 演習 C2：LC 並列に電流 cos t（L=C=1）  v'' + v = di/dt
sol = solve_ivp(lambda t, s: [np.cos(t) - s[1], s[0]], (0, 50), [0, 0], rtol=1e-11, atol=1e-13)  # v' = i - iL, iL' = v
close(sol.y[0, -1], (50 * np.cos(50) + np.sin(50)) / 2, 1e-6, "parallel LC")

# ---- 線路 ----
# 開放端の入口インピーダンス：多数の集中定数の区間を端から積み上げる
Lp, Cp = 250e-9, 100e-12
Z0 = np.sqrt(Lp / Cp)
v = 1 / np.sqrt(Lp * Cp)
close(Z0, 50)
close(v, 2.0e8)
close(v / 100e6 / 4, 0.5)


def ladder(w, ell, N, load=None):
    dx = ell / N
    Y = 0.0 if load is None else 1 / load
    for _ in range(N):
        Y = Y + 1j * w * Cp * dx / 2
        Z = 1 / Y + 1j * w * Lp * dx if Y != 0 else np.inf
        Y = 1 / Z + 1j * w * Cp * dx / 2
    return 1 / Y


w = 2 * np.pi * 70e6
ell = 0.4
k = w / v
close(ladder(w, ell, 4000), -1j * Z0 / np.tan(k * ell), 1e-5, "open line")
kl = 0.05
close(-1j / np.tan(kl), 1 / (1j * kl) * (1 - kl**2 / 3), 1e-6, "cot expansion")
RL = 200.0
close(ladder(w, ell, 4000, RL), Z0 * (RL + 1j * Z0 * np.tan(k * ell)) / (Z0 + 1j * RL * np.tan(k * ell)), 1e-5)
Z1 = 100.0
close(Z1**2 / 200, 50)
# 歪みなし：差分法で電信方程式を解き、e^{-alpha t} F(x - v t) と比べる（v=1, alpha=0.3）
al = 0.3
F = lambda x: np.exp(-40 * (x - 1) ** 2)
h = 0.002
x = np.arange(0, 6 + h / 2, h)
dt = h  # クーラン数1
V_exact = lambda t: np.exp(-al * t) * F(x - t)
a, b = V_exact(0), V_exact(dt)
for n in range(1, int(round(2 / dt))):
    new = np.zeros_like(a)
    lap = (b[2:] - 2 * b[1:-1] + b[:-2]) / h**2
    new[1:-1] = (lap - al**2 * b[1:-1] + 2 * b[1:-1] / dt**2 - a[1:-1] * (1 / dt**2 - al / dt)) / (1 / dt**2 + al / dt)
    a, b = b, new
true(np.max(np.abs(b - V_exact(2.0))) < 1e-4, "distortionless")

# ---- 雑音と和の規則 ----
kB, T = 1.38e-23, 300.0
R, C = 1e6, 1e-12
val = quad(lambda u: 4 * kB * T * R / (1 + u**2), 0, np.inf)[0] / (2 * np.pi * R * C)
close(val, kB * T / C, 1e-8, "kT/C")
close(kB * T / C, 4.14e-9, 1e-6)
close(np.sqrt(kB * T / C), 64.3e-6, 2e-3)
close(1 / (2 * np.pi * R * C), 1.59e5, 2e-3)
for _ in range(8):
    R1, R2, C1, C2 = rng.uniform(0.2, 4, 4)
    Z = lambda s: 1 / (s * C1 + 1 / R1 + s * C2 / (1 + s * R2 * C2))
    val = quad(lambda f: Z(2j * np.pi * f).real, 0, np.inf, limit=500, epsabs=1e-12)[0]
    close(val, 1 / (4 * C1), 1e-6, "sum rule")

# ---- 演習の数値 ----
a = 10e-6
A = 4 * np.pi * a**2
close(1.0e-2 * A, 1.26e-11, 3e-3)
close(1.0 / A, 7.96e8, 2e-3)
close((1.0 / A) * (1.0e-2 * A), 0.01)
Z = 30 + 40j
close(100 / abs(Z), 2.0)
close(0.5 * (100 * np.conj(100 / Z)).real, 60)
close(2 * np.pi * 50 * 1e6 / 3e8, 1.05, 3e-3)
close(2 * np.pi * 1e9 * 0.1 * 2 / 3e8, 4.19, 3e-3)
close(1 / np.sqrt(1e-2 * 1e-6), 1e4)
close(np.sqrt(1e-2 / 1e-6) / 20, 5)
close(5 / np.sqrt(0.99), 5.025, 1e-3)
close(0.5 / 500 * 200, 0.20)
close(-0.5 / 500 * 300, -0.30)
# 演習 D1 の時定数 4RC/pi^2：梯子の最も遅い固有値
N = 400
M = 2 * np.eye(N) - np.eye(N, k=1) - np.eye(N, k=-1)
M[-1, -1] = 1
lam = np.linalg.eigvalsh(M)[0] * N**2  # R=C=1
close(1 / lam, 4 / np.pi**2, 5e-3, "ladder slowest")

# 8.8節：温度の違う R1 と (R2 直列 C2) の並列。枝ごとの寄与の和と T_eff の式
for w, teff in [(1e-4, 300.0), (1.0, 1000 / 3), (1e4, 350.0)]:
    R1 = R2 = C2 = 1.0
    T1, T2 = 300.0, 400.0
    Z2 = R2 + 1 / (1j * w * C2)
    Zt = 1 / (1 / R1 + 1 / Z2)
    S = abs(Zt / R1) ** 2 * T1 * R1 + abs(Zt / Z2) ** 2 * T2 * R2  # 4k_B を除く
    close(S / Zt.real, teff, 1e-6, "two temperatures")

# 演習 D1：梯子の t_half と拡散の級数解。差は約 1/N、N=40,80 の外挿で 1e-3 以内
def t_half_ladder(n):
    A = 2 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)
    A[-1, -1] = 1
    lam, U = np.linalg.eigh(A * n**2)
    cf = U.T @ np.ones(n)
    return brentq(lambda t: 0.5 - U[-1] @ (np.exp(-lam * t) * cf), 1e-3, 3, xtol=1e-12)


m = np.arange(200)
t_lim = brentq(lambda t: 0.5 - np.sum(4 / ((2 * m + 1) * np.pi) * (-1.0) ** m * np.exp(-((2 * m + 1) ** 2) * np.pi**2 * t / 4)), 0.05, 3, xtol=1e-12)
d40, d80 = t_half_ladder(40) - t_lim, t_half_ladder(80) - t_lim
close(d40 / d80, 2.0, 5e-3, "1/N")
true(d80 > 1e-3 and abs(2 * d80 - d40) < 1e-3, "extrapolation")

print(f"check_ch08: {n_checks} checks passed")
