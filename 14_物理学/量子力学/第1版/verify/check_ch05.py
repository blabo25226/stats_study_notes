"""第5章の本文・例題・解答の式と数値の検算。本文の式を写して代入するのではなく、
方程式の数値積分、差分法の固有値、境界条件の連立1次方程式などの別の方法と比べる。不一致なら非0で終わる。"""
import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.linalg import eigh_tridiagonal
from scipy.optimize import brentq

HBAR, ME, EV = 1.0546e-34, 9.109e-31, 1.602e-19
fails = []


def check(name, ok, info=""):
    print(f"[{'OK' if ok else 'NG'}] {name} {info}")
    if not ok:
        fails.append(name)


def integrate(Vfun, E, x_from, x_to, y0, breaks=()):
    """hbar=m=1 で psi'' = 2(V-E) psi を区切りごとに数値積分する。"""
    pts = sorted([p for p in breaks if min(x_from, x_to) < p < max(x_from, x_to)], reverse=x_to < x_from)
    y = np.array(y0, dtype=complex)
    a = x_from
    for b in pts + [x_to]:
        mid = (a + b) / 2
        V = Vfun(mid)  # 区間ごとに一定の V
        y = solve_ivp(lambda x, z: [z[1], 2 * (V - E) * z[0]], (a, b), y, rtol=1e-11, atol=1e-13,
                      method="DOP853").y[:, -1]
        a = b
    return y


def scatter(Vfun, E, x1, x2, breaks, VR=0.0):
    """右に透過波だけを置いて左へ数値積分し、(R, T) を返す。"""
    k, kp = np.sqrt(2 * E), np.sqrt(2 * (E - VR) + 0j)
    y = [np.exp(1j * kp * x2), 1j * kp * np.exp(1j * kp * x2)]
    psi, dpsi = integrate(Vfun, E, x2, x1, y, breaks)
    A = (psi + dpsi / (1j * k)) / 2 * np.exp(-1j * k * x1)
    B = (psi - dpsi / (1j * k)) / 2 * np.exp(1j * k * x1)
    T = kp.real / k / abs(A) ** 2 if E > VR else 0.0
    return abs(B / A) ** 2, T


# ---------- 有限の井戸：左で減る解を数値積分し、右で増える成分 D=0 の E を探す ----------
def grow(E, V0, a=1.0, half=False):
    kap = np.sqrt(-2 * E)
    y0 = [0.0, 1.0] if half else [1.0, kap]
    x0 = 0.0 if half else -a
    psi, d = integrate(lambda x: -V0, E, x0, a, y0)
    return (d.real + kap * psi.real) / (abs(psi) + abs(d))


def bound(V0, half=False):
    Es = -V0 + V0 * np.linspace(1e-6, 1 - 1e-4, 300)
    g = [grow(E, V0, half=half) for E in Es]
    return [brentq(grow, Es[i], Es[i + 1], args=(V0, 1.0, half)) for i in range(len(Es) - 1) if g[i] * g[i + 1] < 0]


for xi0 in (0.7, 2.0, 2.5613, 4.0, 5.0):
    V0 = xi0 ** 2 / 2
    E = bound(V0)
    check(f"well count xi0={xi0}", len(E) == int(np.ceil(2 * xi0 / np.pi)), len(E))
    xi = np.sqrt(2 * (np.array(E) + V0))
    ok = all(j * np.pi / 2 < z < (j + 1) * np.pi / 2 for j, z in enumerate(xi))
    res = [(z * np.tan(z) if j % 2 == 0 else -z / np.tan(z)) - np.sqrt(xi0 ** 2 - z ** 2) for j, z in enumerate(xi)]
    check(f"well transcendental xi0={xi0}", ok and max(map(abs, res)) < 1e-6, max(map(abs, res)))
    Eh = bound(V0, half=True)
    check(f"half well count xi0={xi0}", len(Eh) == int(np.ceil(xi0 / np.pi - 0.5)), len(Eh))

# 例題5.1
a, V0 = 0.5e-9, 1.0 * EV
xi0 = a * np.sqrt(2 * ME * V0) / HBAR
E = bound(xi0 ** 2 / 2)
EeV = [e / (xi0 ** 2 / 2) * 1.0 for e in E]
check("ex5.1 xi0", abs(xi0 - 2.561) < 1e-3)
check("ex5.1 E", abs(EeV[0] + 0.809) < 1e-3 and abs(EeV[1] + 0.297) < 1e-3, EeV)
check("ex5.1 roots", abs(np.sqrt(2 * (E[0] + xi0 ** 2 / 2)) - 1.119) < 1e-3 and abs(np.sqrt(2 * (E[1] + xi0 ** 2 / 2)) - 2.147) < 1e-3)
for j, pct in ((0, 0.06), (1, 0.29)):
    k, q = np.sqrt(2 * (E[j] + xi0 ** 2 / 2)), np.sqrt(-2 * E[j])
    f = np.cos if j == 0 else np.sin
    inside = quad(lambda x: f(k * x) ** 2, -1, 1)[0]
    outside = 2 * f(k) ** 2 * quad(lambda x: np.exp(-2 * q * (x - 1)), 1, np.inf)[0]
    check(f"ex5.1 outside prob {j}", abs(outside / (inside + outside) - pct) < 0.006, outside / (inside + outside))
thr = HBAR ** 2 * (np.pi / 2) ** 2 / (2 * ME * a ** 2) / EV
check("ex5.1 threshold", abs(thr - 0.376) < 1e-3, thr)
box = [HBAR ** 2 * (n * np.pi / (2 * a)) ** 2 / (2 * ME) / EV for n in (1, 2)]
check("ex5.1 box", abs(box[0] - 0.376) < 1e-3 and abs(box[1] - 1.50) < 0.01, box)

# 狭く深い井戸 → デルタ関数（g=2, E=-1/2）
for w, tol in ((0.01, 0.02), (0.001, 0.002)):
    V0 = 1 / (2 * w)
    f = lambda E: grow(E, V0, a=w)
    Ew = brentq(f, -2.0, -0.05)
    check(f"delta limit a={w}", abs(Ew + 0.5) < tol, Ew)

# ---------- 散乱 ----------
V0, L = 2.0, 1.3
Vb = lambda x: V0 if 0 < x < L else 0.0
for E in (0.5, 1.7, 2.0, 3.1, 2.0 + (np.pi / L) ** 2 / 2):
    R, T = scatter(Vb, E, 0.0, L, [])
    if E < V0:
        q = np.sqrt(2 * (V0 - E))
        F = 1 / (1 + V0 ** 2 * np.sinh(q * L) ** 2 / (4 * E * (V0 - E)))
    elif E > V0:
        q = np.sqrt(2 * (E - V0))
        F = 1 / (1 + V0 ** 2 * np.sin(q * L) ** 2 / (4 * E * (E - V0)))
    else:
        F = 1 / (1 + V0 * L ** 2 / 2)
    check(f"barrier E={E:.3f}", abs(T - F) < 1e-8 and abs(R + T - 1) < 1e-8, (T, F))
for E in (2.5, 8 / 3, 6.0):
    R, T = scatter(lambda x: V0 if x > 0 else 0.0, E, -1.0, 1.0, [0.0], VR=V0)
    k, kp = np.sqrt(2 * E), np.sqrt(2 * (E - V0))
    check(f"step E={E:.3f}", abs(R - ((k - kp) / (k + kp)) ** 2) < 1e-8 and abs(R + T - 1) < 1e-8)
R, T = scatter(lambda x: V0 if x > 0 else 0.0, 4 * V0 / 3, -1.0, 1.0, [0.0], VR=V0)
check("step example 1/9 8/9", abs(R - 1 / 9) < 1e-8 and abs(T - 8 / 9) < 1e-8)
# 不規則な区分的に一定の V で R+T=1
Vr = lambda x: {0: 1.5, 1: -0.7, 2: 3.0}.get(int(np.floor(x)), 0.0 if x < 0 else 0.4)
R, T = scatter(Vr, 1.1, 0.0, 3.0, [1.0, 2.0], VR=0.4)
check("unitarity irregular", abs(R + T - 1) < 1e-8, (R, T))
# 厚い壁の誤差の上限
for s in (0.01, 0.5, 0.99):
    for kl in (0.5, 2.0, 5.0):
        E = s * V0
        q = np.sqrt(2 * (V0 - E))
        T = scatter(Vb if False else (lambda x, w=kl / q: V0 if 0 < x < w else 0.0), E, 0.0, kl / q, [])[1]
        e2 = np.exp(-2 * kl)
        check(f"thick bound s={s} kL={kl}", abs(16 * s * (1 - s) * e2 / T - 1) <= 2 * e2 + e2 ** 2 + 1e-6)


# デルタ関数：境目の跳びを含む連立1次方程式を直接解く
def delta_T(k, walls):
    """walls=[(位置, 強さ lambda)]。区間ごとの係数を未知数にして境界条件を連立で解く。"""
    n = len(walls)
    M = np.zeros((2 * n, 2 * n), complex)
    rhs = np.zeros(2 * n, complex)
    # 未知数：r, (A1,B1),...,(A_{n-1},B_{n-1}), t
    def cols(j):
        if j == 0:
            return [(None, 1), (0, -1)]
        if j == n:
            return [(2 * n - 1, 1)]
        return [(2 * j - 1, 1), (2 * j, -1)]
    for i, (x, lam) in enumerate(walls):
        for side, j in ((-1, i), (1, i + 1)):
            for col, sgn in cols(j):
                val = np.exp(1j * k * sgn * x)
                der = 1j * k * sgn * val
                v0 = side * val
                v1 = side * der - (2 * lam * val if side == 1 else 0)
                for row, v in ((2 * i, v0), (2 * i + 1, v1)):
                    if col is None:
                        rhs[row] -= v
                    else:
                        M[row, col] += v
    sol = np.linalg.solve(M, rhs)
    return abs(sol[-1]) ** 2


for lam in (1.3, -1.3):
    for k in (0.4, 2.0):
        check(f"delta T lam={lam} k={k}", abs(delta_T(k, [(0.0, lam)]) - 1 / (1 + lam ** 2 / k ** 2)) < 1e-10)
# 例題5.2
g, d = 10.0, 1.0
x = brentq(lambda z: np.tan(z) + z / g, np.pi / 2 + 1e-6, np.pi)
walls = [(0.0, g / d), (d, g / d)]
T1 = delta_T(x, walls[:1])
check("ex5.2 root", abs(x - 2.863) < 1e-3 and abs(g / x - 3.49) < 5e-3, x)
check("ex5.2 T1", abs(T1 - 0.076) < 5e-4, T1)
check("ex5.2 T2=1", abs(delta_T(x, walls) - 1) < 1e-8)
xs = np.linspace(2.0, 8.0, 6001)
for xx in (1.7, 3.9, 7.2):
    b = g / xx
    F = 1 / (1 + 4 * (1 + b * b) * b * b * np.cos(xx - np.arctan(b)) ** 2)
    check(f"double formula x={xx}", abs(delta_T(xx, walls) - F) < 1e-9)
# 最小値：k を固定して間隔を動かす
k = 3.0
T1 = delta_T(k, [(0.0, 10.0)])
vals = [delta_T(k, [(0.0, 10.0), (dd, 10.0)]) for dd in np.linspace(0.5, 0.5 + np.pi / k, 4001)]
check("double min", abs(min(vals) / (T1 / (2 - T1)) ** 2 - 1) < 1e-4 and max(vals) > 0.999)
# 演習C2
l1, l2, k = 2.0, 5.0, 1.5
b1, b2 = l1 / k, l2 / k
vals = [delta_T(k, [(0.0, l1), (dd, l2)]) for dd in np.linspace(0.5, 0.5 + np.pi / k, 20001)]
F = (np.sqrt((1 + b1 ** 2) * (1 + b2 ** 2)) - b1 * b2) ** -2
check("C2 max", abs(max(vals) - F) < 1e-6 and F < 1, (max(vals), F))
b1 = 300.0
rho = 2.5
F = (np.sqrt((1 + b1 ** 2) * (1 + (rho * b1) ** 2)) - rho * b1 ** 2) ** -2
check("C2 strong limit", abs(F - 4 * rho ** 2 / (1 + rho ** 2) ** 2) < 1e-4, F)

# 演習D1 の帯の式
gam, x, N = 1.0, 2.0, 5
h = np.cos(x) + gam / x * np.sin(x)
assert abs(h) < 1
mu = np.arccos(h)
T = delta_T(x, [(float(n), gam) for n in range(N)])
F = 1 / (1 + (gam / x) ** 2 * (np.sin(N * mu) / np.sin(mu)) ** 2)
check("D1 band formula", abs(T - F) < 1e-9, (T, F))

# 演習B3：井戸の散乱
V0 = 3.0
Vw = lambda x: -V0 if -1 < x < 1 else 0.0
for E in (0.2, 1.4, 5.0):
    T = scatter(Vw, E, -1.0, 1.0, [])[1]
    F = 1 / (1 + V0 ** 2 * np.sin(2 * np.sqrt(2 * (E + V0))) ** 2 / (4 * E * (E + V0)))
    check(f"B3 T E={E}", abs(T - F) < 1e-8)
n = int(np.floor(2 * np.sqrt(2 * V0) / np.pi)) + 1
check("B3 resonance", abs(scatter(Vw, np.pi ** 2 * n ** 2 / 8 - V0, -1.0, 1.0, [])[1] - 1) < 1e-8)
for xi, lim in ((np.pi, 1.0), (2.0, 0.0)):
    V0 = xi ** 2 / 2
    T = scatter(lambda x: -V0 if -1 < x < 1 else 0.0, 1e-6, -1.0, 1.0, [])[1]
    check(f"B3 low energy xi0={xi:.2f}", abs(T - lim) < 1e-3, T)

# 演習C1：境目の近くの束縛エネルギー（差分でなく数値積分の根）
for j, delta in ((0, 0.05), (1, 0.01), (2, 0.01)):
    xi0 = j * np.pi / 2 + delta
    V0 = xi0 ** 2 / 2
    f = (lambda z: z * np.tan(z) - np.sqrt(xi0 ** 2 - z ** 2)) if j % 2 == 0 else \
        (lambda z: -z / np.tan(z) - np.sqrt(xi0 ** 2 - z ** 2))
    z = brentq(f, max(j * np.pi / 2, 1e-9), xi0)
    Eb = (xi0 ** 2 - z ** 2) / 2
    F = delta ** 4 / 2 if j == 0 else (j * np.pi / 2 * delta) ** 2 / 2
    check(f"C1 asymptotic j={j}", abs(Eb / F - 1) < 0.05, Eb / F)

# ---------- 本文と解答の物理の数値 ----------
kap = np.sqrt(2 * ME * 4 * EV) / HBAR
check("STM kappa", abs(kap / 1.02e10 - 1) < 0.01 and abs(np.exp(2 * kap * 1e-10) - 7.77) < 0.02)
k = np.sqrt(2 * ME * 1 * EV) / HBAR
check("A1 distance", abs(1 / (2 * k) / 9.8e-11 - 1) < 0.01 and abs(k / 5.12e9 - 1) < 0.002)
u = 1e-3
r = ((1 - np.sqrt(1 - u)) / (1 + np.sqrt(1 - u))) ** 2
check("A1 asymptotic", abs(r / (u ** 2 / 16) - 1) < 0.01)
al = 0.5 * EV * 1e-9
kp = ME * al / HBAR ** 2
check("A2", abs(kp / 6.56e9 - 1) < 0.002 and abs(-al * kp / 2 / EV + 1.64) < 0.005)
check("A2 prob", abs(quad(lambda t: np.exp(-2 * abs(t)), -1, 1)[0] - 0.86) < 0.006)
xi0 = 1e-9 * np.sqrt(2 * ME * 0.5 * EV) / HBAR
check("A3", abs(xi0 - 3.62) < 0.005 and len(bound(xi0 ** 2 / 2)) == 3)
check("A3 threshold", abs((HBAR * np.pi / 2e-9) ** 2 / (2 * ME) / EV - 0.094) < 5e-4)
# B2：SI の値を無次元にして数値積分（長さ 1 nm を単位にする）
s = HBAR ** 2 / (ME * 1e-18) / EV  # エネルギーの単位（eV）
T = scatter(lambda x: 2.0 / s if 0 < x < 1 else 0.0, 1.0 / s, 0.0, 1.0, [])[1]
check("B2 T", abs(T / 1.42e-4 - 1) < 0.01, T)
check("B2 ratio", abs(np.exp(2 * k * 1e-10) - 2.8) < 0.05)
# PH5 の箱の数え上げ：差分の行列の固有値の個数と面積/h
N, L, E = 4000, 1.0, 500.0
h = L / N
ev = eigh_tridiagonal(np.full(N - 1, 1 / h ** 2), np.full(N - 2, -0.5 / h ** 2), select="v", select_range=(0, E))[0]
area = 2 * L * np.sqrt(2 * E) / (2 * np.pi)
check("box count vs area/h", len(ev) == int(np.floor(L * np.sqrt(2 * E) / np.pi)) and 0 <= area - len(ev) < 1, (len(ev), area))

# 図5.2下の定数：左で減る解を数値積分して右の外側の係数を出す
x0 = 2.5613
for xi, C, D in ((1.0, 1.2649, 0.4631), (1.1188, 1.0, 0.0), (1.24, 0.7252, -0.4038)):
    V0 = x0 ** 2 / 2
    E = xi ** 2 / 2 - V0
    q = np.sqrt(-2 * E)
    psi, dp = integrate(lambda x: -V0, E, -1.0, 1.0, [1.0, q])
    check(f"fig shooting xi={xi}", abs((psi - dp / q).real / 2 - C) < 2e-3 and abs((psi + dp / q).real / 2 - D) < 2e-3)


# 定理5.4の反例（局所有界を外す）：u=x^2 e^{-x} が E=0 の式をみたし、V/C は下に有界
x = np.linspace(0.05, 12, 400)
hh = 1e-4
u = lambda t: t ** 2 * np.exp(-t)
upp = (u(x + hh) - 2 * u(x) + u(x - hh)) / hh ** 2
VC = 2 / x ** 2 - 4 / x + 1
check("nondeg cex local", np.max(np.abs(-upp + VC * u(x))) < 1e-5)
xx = np.linspace(0.01, 100, 100000)
check("nondeg cex lower bound", np.min(2 / xx ** 2 - 4 / xx + 1) >= -1 - 1e-12)
# 定理5.4の反例（下に有界を外す）：u''=-x^4 u の2つの解はどちらも |x u| が有界
for y0 in ([1.0, 0.0], [0.0, 1.0]):
    sol = solve_ivp(lambda t, z: [z[1], -t ** 4 * z[0]], (0, 12), y0, rtol=1e-10, atol=1e-12,
                    method="DOP853", dense_output=True)
    F = lambda t: (t * sol.sol(t)[0]) ** 2 + ((sol.sol(t)[0] + t * sol.sol(t)[1]) / t ** 2) ** 2
    t = np.linspace(1, 12, 5000)
    bound_F = F(1.0) * np.exp(2 / 9 * (3 - 3 / t ** 3))
    check(f"nondeg cex -x^4 {y0}", np.all(F(t) <= bound_F * (1 + 1e-6)))
# 例題5.1の外側の確率の式
for z, odd, val in ((1.119, False, 0.0577), (2.147, True, 0.2933)):
    eta = np.sqrt(2.5613 ** 2 - z ** 2)
    s = -1 if odd else 1
    o = (np.sin(z) if odd else np.cos(z)) ** 2 / eta
    P = o / (1 + s * np.sin(2 * z) / (2 * z) + o)
    check(f"ex5.1 formula odd={odd}", abs(P - val) < 2e-3, P)
# 図5.1の説明文：k>2 の成分の割合と、そこから来る透過確率
k = np.linspace(1e-4, 8, 40001)
w = np.exp(-(k - 1.5) ** 2 / (2 * 0.4 ** 2))
w /= np.sum(w)
kap = np.sqrt(4 - k ** 2 + 0j)
Tk = 1 / (1 + np.real(4 * np.sinh(kap) ** 2 / (2 * k ** 2 * (2 - k ** 2 / 2) + 1e-300)))
check("packet above barrier", abs(np.sum(w[k > 2]) - 0.106) < 1e-3 and abs(np.sum((w * Tk)[k > 2]) - 0.064) < 2e-3,
      (np.sum(w[k > 2]), np.sum((w * Tk)[k > 2]), np.sum(w * Tk)))
# 図5.4左：共鳴のときの |psi|（右に振幅1の波を置いて左へ解く）
xr, b = 2.863, 10 / 2.863
k = xr  # d=1
for xp in (0.0, 0.4, 1.0, 1.9, 2.5, xr):
    # 右の壁を通った直後の値から、跳びを戻して左へ自由に進める
    psi_d = np.exp(1j * k)
    dpsi_left = 1j * k * psi_d - 2 * k * b * psi_d
    s = xp / k - 1
    psi = psi_d * np.cos(k * s) + dpsi_left * np.sin(k * s) / k
    F = np.sqrt(1 + 2 * b * b - 2 * b * b * np.cos(2 * xp) + 2 * b * np.sin(2 * xp))
    check(f"fig resonance kx={xp}", abs(abs(psi) - F) < 2e-3, (abs(psi), F))
check("fig resonance max", abs(np.sqrt(1 + b * b) + b - 7.1) < 0.05)
# 演習C1：1本の式の根の個数
for xi0 in (0.3, 1.0, 2.0, 4.0, 5.0, 10.0):
    f = lambda z: z - np.arccos(min(z / xi0, 1.0))
    roots = [brentq(lambda z: f(z) - j * np.pi / 2, 0.0, xi0) for j in range(int(2 * xi0 / np.pi) + 2)
             if j * np.pi / 2 < xi0]
    res = [(z * np.tan(z) if j % 2 == 0 else -z / np.tan(z)) - np.sqrt(xi0 ** 2 - z ** 2) for j, z in enumerate(roots)]
    check(f"C1 one equation xi0={xi0}", len(roots) == int(np.ceil(2 * xi0 / np.pi)) and max(map(abs, res)) < 1e-6)
# 演習C2：1/t を beta と kd だけで書いた式
for l1, l2, k, d in ((2.0, 5.0, 1.5, 0.7), (0.4, 0.9, 3.0, 2.2)):
    b1, b2 = l1 / k, l2 / k
    inv = (1 + 1j * b1) * (1 + 1j * b2) + b1 * b2 * np.exp(2j * k * d)
    check(f"C2 1/t k={k}", abs(delta_T(k, [(0.0, l1), (d, l2)]) - 1 / abs(inv) ** 2) < 1e-10)
# 演習D1：帯の端 |h|=1 と、行列の大きさによる T の式
gam, N = 2.0, 5
for z in (np.pi, brentq(lambda z: np.cos(z) + gam / z * np.sin(z) + 1, 3.5, 4.5)):
    T = delta_T(z, [(float(n), gam) for n in range(N)])
    check(f"D1 band edge x={z:.3f}", abs(T - 1 / (1 + gam ** 2 * N ** 2 / z ** 2)) < 1e-8, T)
z, eps = 2.0, 0.1
pos = [0.0]
for un in (0.3, -0.8, 0.5, 0.9):
    pos.append(pos[-1] + 1 + eps * un)
D = np.array([[1, 0], [2 * gam / z, 1]])
M = D.copy()
for a1, a2 in zip(pos[:-1], pos[1:]):
    th = z * (a2 - a1)
    M = D @ np.array([[np.cos(th), np.sin(th)], [-np.sin(th), np.cos(th)]]) @ M
check("D1 norm identity", abs(delta_T(z, [(p, gam) for p in pos]) - 4 / (np.sum(M ** 2) + 2)) < 1e-10)

if fails:
    raise SystemExit(f"NG: {fails}")
print("ALL OK")
