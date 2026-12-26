"""第2章の数値・恒等式の確認（決定的）。本文の式を写すだけでなく、差分法・数値積分・別の計算でも確かめる。

使い方: python check_ch02.py  （不一致なら AssertionError で非0終了）
"""
import numpy as np
from scipy import integrate, linalg, optimize, special

NA = 6.02214076e23
PI = np.pi


def close(a, b, rel=1e-3):
    assert abs(a - b) <= rel * abs(b) + 1e-300, (a, b)


# ---- 単位の換算と例題2.1 ----
k = 4 * PI * 1e-10 * 1e-9
close(k, 1.26e-18, 3e-3)
close(k * NA * 1e3, 7.6e8, 5e-3)


# ---- 定常の解: 3次元の差分法（r0<r<R で c(R)=c∞）と k ----
def fd_flux(kappa, R=200.0, N=20000):
    """D=r0=c∞=1。u=r c は u''=0 でなく、球座標の保存形の差分で解く。"""
    r = 1 + (R - 1) * np.linspace(0, 1, N + 1) ** 2
    rh = 0.5 * (r[1:] + r[:-1])
    g = rh**2 / np.diff(r)          # 面の伝導
    ab = np.zeros((3, N + 1))
    b = np.zeros(N + 1)
    for i in range(1, N):
        ab[0, i + 1] = g[i]
        ab[1, i] = -(g[i] + g[i - 1])
        ab[2, i - 1] = g[i - 1]
    ab[1, N] = 1.0
    b[N] = 1 - (0 if kappa is None else kappa / (1 + kappa)) / R  # 外側は厳密な解の値
    if kappa is None:
        b[N] = 1 - 1 / R
        ab[1, 0] = 1.0
    else:  # 表面: D c' = kappa c （流束の収支）
        ab[1, 0] = -(g[0] + kappa * 1.0)
        ab[0, 1] = g[0]
    c = linalg.solve_banded((1, 1), ab, b)
    return 4 * PI * g[0] * (c[1] - c[0]), c


flux, _ = fd_flux(None)
close(flux, 4 * PI, 1e-3)
for Da in (0.1, 1.0, 2.0, 10.0):
    flux, c = fd_flux(Da)
    close(flux, 4 * PI * Da / (1 + Da), 1e-3)
    close(c[0], 1 / (1 + Da), 1e-3)
    close(1 / (4 * PI * Da / (1 + Da)), 1 / (4 * PI) + 1 / (4 * PI * Da))

# ---- 低い次元 ----
for R in (10.0, 1e3, 1e6):
    assert 2 * PI / np.log(R) < 2 * PI / np.log(R / 2)
close(4 * PI / (1 - 1 / 1e6), 4 * PI, 1e-5)


# ---- 時間依存: Crank–Nicolson（u=rc）と erfc の解 ----
def cn_time(t_end, L=60.0, h=0.01, dt=0.001):
    s = np.arange(0, L + h / 2, h)
    n = len(s)
    u = 1.0 + s  # r c∞
    u[0] = 0.0
    a = dt / (2 * h * h)
    ab = np.zeros((3, n))
    ab[1] = 1 + 2 * a
    ab[0, 1:] = -a
    ab[2, :-1] = -a
    ab[1, 0] = ab[1, -1] = 1
    ab[0, 1] = 0
    ab[2, -2] = 0
    steps = int(round(t_end / dt))
    for m in range(steps):
        rhs = u.copy()
        rhs[1:-1] = (1 - 2 * a) * u[1:-1] + a * (u[2:] + u[:-2])
        rhs[0] = 0
        rhs[-1] = 1 + L
        if m < 4:  # 初めの不連続は後退オイラーを細分して滑らかにする
            ab_be = np.zeros((3, n))
            ab_be[1] = 1 + 2 * a
            ab_be[0, 2:] = -a
            ab_be[2, :-2] = -a
            ab_be[1, 0] = ab_be[1, -1] = 1
            r2 = u.copy()
            r2[0], r2[-1] = 0, 1 + L
            u = linalg.solve_banded((1, 1), ab_be, r2)
            u = linalg.solve_banded((1, 1), ab_be, np.r_[0, u[1:-1], 1 + L])
        else:
            u = linalg.solve_banded((1, 1), ab, rhs)
    return s, u


for t in (0.3, 1.0, 5.0):
    s, u = cn_time(t)
    r = 1 + s
    exact = r - special.erfc(s / np.sqrt(4 * t))
    assert np.max(np.abs(u - exact)) < 2e-3, np.max(np.abs(u - exact))
    dc = (-3 * u[0] + 4 * u[1] - u[2]) / (2 * 0.01)  # du/ds at 0 ( r0=1, c=u/r, u(0)=0 )
    close(4 * PI * dc, 4 * PI * (1 + 1 / np.sqrt(PI * t)), 5e-3)

# erfc の2つの積分
close(integrate.quad(lambda x: x * special.erfc(x / 2), 0, 40)[0], 1.0, 1e-8)   # D t=1
close(integrate.quad(lambda x: special.erfc(x / 2), 0, 40)[0], 2 / np.sqrt(PI), 1e-8)
# 平均の吸収数（t1,t1+Tm）
t1, Tm = 2.0, 3.0
N_of = lambda t: 4 * PI * integrate.quad(lambda s: (s + 1) * special.erfc(s / np.sqrt(4 * t)), 0, 80)[0]
close(N_of(t1 + Tm) - N_of(t1), 4 * PI * Tm * (1 + 2 / (np.sqrt(PI) * (np.sqrt(t1) + np.sqrt(t1 + Tm)))), 1e-7)

# 定常になる時刻（本文と演習）
close(1e-18 / (PI * 1e-10 * 1e-4), 3.2e-5, 1e-2)
close((1e-6) ** 2 / (PI * 1e-9 * 1e-4), 3.18, 1e-2)


# ---- 数えるだけの球: 球内に滞在する確率 q(t) ----
def q_of(t):
    """D=1, 半径1。一様な始点から時刻 t に球の中にいる確率を、中心間距離の分布と熱核で積分。"""
    # 球内の2点の距離 rho の密度 (0..2)
    f = lambda rho: 3 * rho**2 * (1 - 0.75 * rho + rho**3 / 16)
    close_norm = integrate.quad(f, 0, 2)[0]
    assert abs(close_norm - 1) < 1e-9
    V = 4 * PI / 3
    g = lambda rho: f(rho) * np.exp(-rho**2 / (4 * t)) * (4 * PI * t) ** -1.5 * V / 1.0
    pts = [min(2.0, 6 * np.sqrt(t))]
    return integrate.quad(g, 0, 2, points=pts if pts[0] < 2 else None, limit=200)[0]


# int_0^inf q ds = 2/5
I_head = integrate.quad(q_of, 1e-8, 1.0, limit=200)[0] + integrate.quad(q_of, 1.0, 200.0, limit=200)[0]
V = 4 * PI / 3
tail = V * (4 * PI) ** -1.5 * 2 / np.sqrt(200.0)
close(I_head + tail, 0.4, 2e-3)
# 球内の 1/|x-y| の二重積分 = V^2 * 6/(5 r0)
Einv = integrate.quad(lambda rho: 3 * rho * (1 - 0.75 * rho + rho**3 / 16), 0, 2)[0]
close(Einv, 6 / 5, 1e-9)


def ratio(T):
    """有限の測定時間の分散 / 上界。"""
    val = integrate.quad(lambda s: (1 - s / T) * q_of(s), 1e-8, min(T, 1.0), limit=200)[0]
    if T > 1:
        val += integrate.quad(lambda s: (1 - s / T) * q_of(s), 1.0, T, limit=400)[0]
    return val / 0.4


r = {T: ratio(T) for T in (10.0, 100.0, 1000.0)}
assert all(v < 1 for v in r.values())
assert r[10.0] < r[100.0] < r[1000.0]
dev = {T: 1 - v for T, v in r.items()}
close(dev[100.0] / dev[1000.0], np.sqrt(10), 0.05)   # ずれは 1/sqrt(T)
close((3 / (5 * PI)) / (1 / (4 * PI)), 12 / 5)

# ---- 例題2.2 ----
c1uM = 1e-6 * 1e3 * NA
x = 1e-9 * 1e-6 * c1uM
close(x, 6.0e5, 5e-3)
close(1 / np.sqrt(4 * PI * x), 3.6e-4, 2e-2)
close(np.sqrt(3 / (5 * PI * x)), 5.6e-4, 2e-2)
close(1 / np.sqrt(4 * PI * x / 1000), 0.0115, 3e-2)
close(np.sqrt(3 / (5 * PI * x / 1000)), 0.0178, 3e-2)


# ---- 受容体: 有限時間の分散を行列指数の数値積分で ----
def var_phat(a, b, T):
    p = a / (a + b)
    Q = np.array([[-a, a], [b, -b]])

    def cov(t):
        return p * (linalg.expm(Q * t)[1, 1] - p)

    return 2 / T**2 * integrate.quad(lambda t: (T - t) * cov(t), 0, T)[0]


for a, b in ((1.0, 1.0), (3.0, 0.5)):
    p, g = a / (a + b), a + b
    T = 10 / g
    exact = 2 * p * (1 - p) / (g * T) * (1 - (1 - np.exp(-g * T)) / (g * T))
    close(var_phat(a, b, T), exact, 1e-6)
    close(1 - (1 - np.exp(-10)) / 10, 0.9, 1e-4)
    # デルタ法と ML の比
    c, kp = 1.0, a
    close((2 * p * (1 - p) / g / (p * (1 - p)) ** 2), 2 / (kp * c * (1 - p)), 1e-9)

# n回の空き時間からの不偏推定量 (n-1)/(k+ S), S~Gamma(n, k+c)
for n in (5, 30):
    lam = 2.0
    dens = lambda s: lam**n * s ** (n - 1) * np.exp(-lam * s) / special.gamma(n)
    m1 = integrate.quad(lambda s: (n - 1) / s * dens(s), 0, np.inf)[0]
    m2 = integrate.quad(lambda s: ((n - 1) / s) ** 2 * dens(s), 0, np.inf)[0]
    close(m1, lam, 1e-7)
    close((m2 - m1**2) / lam**2, 1 / (n - 2), 1e-6)

# ---- バーグ・パーセルの N 個の受容体 ----
r0, s_ = 1e-6, 1e-9
N = PI * r0 / s_
close(N, 3100, 2e-2)
close(N * s_**2 / (4 * r0**2), 8e-4, 3e-2)
D, c = 1e-9, 1e21
for N_ in (10, 3000, 1e5):
    J = 4 * PI * D * r0 * c * N_ * s_ / (N_ * s_ + PI * r0)
    kap = D * N_ * s_ / (PI * r0**2)
    Da = kap * r0 / D
    close(J, 4 * PI * D * r0 * c * Da / (1 + Da), 1e-10)


# ---- DNA の探索: 境界値問題を差分で解いて η と平均時間 ----
def eta_fd(L, lam, N=4000):
    h = L / N
    n = N - 1
    ab = np.zeros((3, n))
    ab[1] = -2 / h**2 - 1 / lam**2
    ab[0, 1:] = 1 / h**2
    ab[2, :-1] = 1 / h**2
    b = np.zeros(n)
    b[0] = b[-1] = -1 / h**2
    u = linalg.solve_banded((1, 1), ab, b)
    return (u.sum() + 1) * h / L  # 台形則（端は1）


for L, lam in ((1.0, 0.1), (1.0, 1.0), (10.0, 0.3)):
    close(eta_fd(L, lam), 2 * lam / L * np.tanh(L / (2 * lam)), 1e-4)


def T_search(t1, t3, L, D1):
    lam = np.sqrt(D1 * t1)
    e = 2 * lam / L * np.tanh(L / (2 * lam))
    return (1 - e) * (t1 + t3) / e


L, D1, t3 = 1000.0, 1.0, 1.0
res = optimize.minimize_scalar(lambda x: T_search(np.exp(x), t3, L, D1), bounds=(-8, 8), method="bounded")
close(np.exp(res.x), t3, 0.02)
close(res.fun, L * np.sqrt(t3 / D1), 0.01)
close(T_search(1e12, t3, L, D1), L**2 / (12 * D1), 1e-3)
# 反例: tau3 = L^2/(12 D1) では単調減少
L = 1.0
t3 = L**2 / 12
grid = (np.logspace(-2, 2, 400) * L) ** 2
vals = np.array([T_search(t, t3, L, 1.0) for t in grid])
assert np.all(np.diff(vals) < 0)

# 数値例
lam = np.sqrt(0.046 * 0.005)          # um
close(lam / 0.34e-3, 45, 0.02)         # 塩基対
t1, t3 = 5e-3, 5e-3 * 0.13 / 0.87
close(t3, 0.75e-3, 0.01)
close(4.6e6 * 5.75e-3 / 90, 3e2, 0.03)
close(1 / (2 * np.sqrt(0.87 * 0.13)), 1.5, 0.01)
close(1e-18 / (4 * PI * 3e-12 * 1e-9), 27, 0.02)
close(4.6e6 * 0.34e-9, 1.6e-3, 0.03)

# ---- 演習 ----
k = 4 * 3.142 * 80e-12 * 0.5e-9
close(k, 5.03e-19, 2e-3)
close(k * NA * 1e3, 3.03e8, 2e-3)
k = 4 * 3.142 * 40e-12 * 4e-9
close(k, 2.01e-18, 2e-3)
close(k * NA * 1e3, 1.21e9, 3e-3)
close(40 / 10, 4)
close(4e-18 / (3.142 * 5e-10 * 1e-4), 2.55e-5, 3e-3)
Da = 0.5 * 2e-9 / 5e-10
assert abs(Da - 2) < 1e-12
x = 4 * 3.142 * 1e-9 * 0.5e-6 * (10e-9 * 1e3 * NA) * 0.5
close(x, 1.89e4, 3e-3)
close(1 / np.sqrt(x), 7.3e-3, 5e-3)
close(np.sqrt(12 / 5) / np.sqrt(x), 1.13e-2, 5e-3)
N = 9 * 3.142 * 1e-6 / 2e-9
close(N, 1.414e4, 2e-3)
close(N * (2e-9) ** 2 / (4 * 1e-12), 1.41e-2, 5e-3)
# 演習 B1: 1次元
h = 1e-4
flux = special.erf(h / np.sqrt(4 * 2.0)) / h
close(flux, 1 / np.sqrt(PI * 2.0), 1e-6)
close(integrate.quad(lambda t: 1 / np.sqrt(PI * t), 0, 3.0)[0], 2 * np.sqrt(3 / PI), 1e-6)

# 演習 C3: 水中から始める場合の最適化（λ≪L では同じ最適点）
L, D1, t3 = 1000.0, 1.0, 1.0
res = optimize.minimize_scalar(lambda x: t3 + T_search(np.exp(x), t3, L, D1), bounds=(-8, 8), method="bounded")
close(np.exp(res.x), t3, 0.02)

# 演習 B5 と本文: 時間の比 1/(2 sqrt(f(1-f)))
for f_ in (0.87, 0.99):
    t1, t3 = f_, 1 - f_
    close((t1 + t3) / np.sqrt(t1) / (2 * np.sqrt(t3)), 1 / (2 * np.sqrt(f_ * (1 - f_))), 1e-12)
close(1 / (2 * np.sqrt(0.87 * 0.13)), 1.49, 3e-3)
close(1 / (2 * np.sqrt(0.99 * 0.01)), 5.03, 3e-3)
for f_ in ((2 - np.sqrt(3)) / 4, (2 + np.sqrt(3)) / 4):
    close(1 / (2 * np.sqrt(f_ * (1 - f_))), 2.0, 1e-12)

# 定理(受容体)(i): 更新報酬の中心極限定理の分散とデルタ法
for a, b in ((1.0, 1.0), (3.0, 0.5), (0.2, 4.0)):
    p = a / (a + b)
    v = ((1 - p) ** 2 / b**2 + p**2 / a**2) / (1 / a + 1 / b)
    close(v, 2 * p * (1 - p) / (a + b), 1e-12)
    close(v / (p * (1 - p)) ** 2, 2 / (a * (1 - p)), 1e-12)

print("check_ch02: all assertions passed")
print("monitor ratio", {k: round(v, 4) for k, v in r.items()})
