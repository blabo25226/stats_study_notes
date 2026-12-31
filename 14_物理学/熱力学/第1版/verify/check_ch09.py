"""PH3 第9章の数値・恒等式・有限の反例を確かめる。不一致なら非0で終わる。

使い方:  python check_ch09.py          # 検算
         python check_ch09.py fig      # figs/ch09_balance.pdf も作り直す
乱数は使わない。
"""
import math
import pathlib
import sys

import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.linalg import solve_banded
from scipy.optimize import minimize, minimize_scalar

FIGS = pathlib.Path(__file__).resolve().parent.parent / "figs"


def close(a, b, tol=1e-6, rel=True):
    scale = max(abs(b), 1e-300) if rel else 1.0
    assert abs(a - b) <= tol * scale, (a, b)


# ---------- 9.1, 9.2 定常な棒 ----------
kap, A, L, T1, T2, cv = 80.0, 1e-3, 0.5, 400.0, 300.0, 3.5e6
Qd = kap * A * (T1 - T2) / L
close(Qd, 16.0)
sig_total = Qd * (1 / T2 - 1 / T1)
close(sig_total, 1.3333333e-2, 1e-6)
Dh = kap / cv
assert 2.2e-5 < Dh < 2.4e-5
assert 1.0e4 < L**2 / Dh < 1.2e4 and 1.0e3 < L**2 / Dh / math.pi**2 < 1.2e3
close(cv * A * L, 1750)
prod = lambda x: A * kap * ((T1 - T2) / (L * (T1 - (T1 - T2) * x / L)))**2
close(prod(0), 0.020, 1e-9)
close(prod(L), 0.03556, 1e-3)
close(quad(prod, 0, L)[0], sig_total)

# ---------- 棒の非定常の数値解（クランク・ニコルソン、有限体積） ----------


def simulate(N, dt, tend, record):
    dx = L / N
    x = (np.arange(N) + 0.5) * dx
    T = np.full(N, T2)
    g = kap / dx
    w = np.r_[2 * g, np.full(N - 1, g), 2 * g]  # 面の伝導（端は半分の距離）

    def flux(T):
        Tl = np.r_[T1, T]
        Tr = np.r_[T, T2]
        return w * (Tl - Tr)  # 右向きの熱の流れ W/m^2

    C = cv * dx
    ab = np.zeros((3, N))
    ab[0, 1:] = -0.5 * w[1:N]
    ab[1] = C / dt + 0.5 * (w[:N] + w[1:])
    ab[2, :-1] = -0.5 * w[1:N]
    out, t = [], 0.0
    cumQ1 = cumQ2 = 0.0
    S0 = np.sum(cv * np.log(T) * dx) * A
    cumprod = 0.0
    while t < tend - 1e-9:
        F = flux(T)
        rhs = C / dt * T + 0.5 * (F[:-1] - F[1:])
        rhs[0] += 0.5 * w[0] * T1
        rhs[-1] += 0.5 * w[-1] * T2
        rhs[0] += 0.5 * w[0] * (T1) * 0
        # 境界の値は陰の側に w*T_end として入る
        rhs[0] += 0.0
        Tn = solve_banded((1, 1), ab, rhs)
        Fm = 0.5 * (F + flux(Tn))
        Tm = 0.5 * (T + Tn)
        cumQ1 += A * Fm[0] * dt
        cumQ2 += A * Fm[-1] * dt
        # 生成を連続の式 κ(∂T/T)^2 で別に計算（面の中点、端は半区間）
        Tf = np.r_[T1, Tm, T2]
        h = np.r_[dx / 2, np.full(N - 1, dx), dx / 2]
        grad = np.diff(Tf) / h
        Tmid = 0.5 * (Tf[1:] + Tf[:-1])
        pr = A * np.sum(kap * grad**2 / Tmid**2 * h)
        cumprod += pr * dt
        S_old = np.sum(cv * np.log(T) * dx) * A
        T = Tn
        t += dt
        S_new = np.sum(cv * np.log(T) * dx) * A
        if record(t):
            out.append((t, (S_new - S_old) / dt, A * Fm[-1] / T2 - A * Fm[0] / T1, pr,
                        S_new - S0, -cumQ1 / T1 + cumQ2 / T2, cumprod))
    return x, T, out


x, Tend, rec = simulate(200, 0.5, 100.0, lambda t: abs(t - 100.0) < 0.25)
t, dSdt, fl, pr, dSrod, dSres, cum = rec[-1]
print("t=100: reservoirs %.2f, rod %.2f, total %.2f J/K" % (dSres, dSrod, dSres + dSrod))
assert dSres < 0 < dSrod and dSres + dSrod > 0
close(dSres, -47.2, 0.01)
close(dSrod, 57.6, 0.01)
close(dSres + dSrod, 10.4, 0.01)
close(dSrod + dSres, cum, 0.01)  # 累積の収支

errs = []
for N in (50, 100, 200):
    _, _, r = simulate(N, 0.5, 600.0, lambda t: abs(t - 600.0) < 0.25)
    t, dSdt, fl, pr, *_ = r[-1]
    errs.append(abs(dSdt + fl - pr) / pr)
print("balance relative error", errs)
assert errs[-1] < 2e-3 and errs[-1] <= errs[0]
_, T_inf, r = simulate(100, 5.0, 2.0e4, lambda t: t > 2.0e4 - 2.5)
t, dSdt, fl, pr, *_ = r[-1]
close(pr, sig_total, 2e-3)
close(fl, sig_total, 2e-3)
assert abs(dSdt) < 1e-4 * sig_total

if len(sys.argv) > 1 and sys.argv[1] == "fig":
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["Yu Gothic", "MS Gothic"]
    plt.rcParams["pdf.fonttype"] = 42
    _, _, r = simulate(100, 1.0, 6000.0, lambda t: int(round(t)) % 20 == 0 and t >= 100)
    r = np.array(r)
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    ax.plot(r[:, 0], r[:, 3] * 1e3, "-", color="#1F4E79", label="棒の中の生成")
    ax.plot(r[:, 0], r[:, 1] * 1e3, "--", color="#A12A2A", label="棒のSの増える速さ")
    ax.plot(r[:, 0], r[:, 2] * 1e3, ":", color="#2E6B30", lw=2, label="熱源への流れ出し")
    ax.axhline(sig_total * 1e3, color="0.6", lw=0.8)
    ax.set_xlabel("時刻 t (s)")
    ax.set_ylabel("速さ (mW/K)")
    ax.set_ylim(-60, 120)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    FIGS.mkdir(exist_ok=True)
    fig.savefig(FIGS / "ch09_balance.pdf")

# ---------- カッターネオ：生成が負になる時間、拡張した s では非負 ----------
tau, k_, kk, c_ = 1.0, 1.0, 1.0, 1.0
assert 4 * tau * kk * k_**2 / c_ > 1
sol = solve_ivp(lambda t, y: [-k_ * y[1] / c_, (kk * k_ * y[0] - y[1]) / tau], (0, 10), [1.0, 0.0],
                max_step=0.01, rtol=1e-9, atol=1e-12)
th, p = sol.y
local = p * th * k_
assert local.min() < -1e-3
i0 = np.argmax(th < 0)
assert p[i0] > 0
# s - tau q^2/(2 kappa T^2) の時間微分 = -div(q/T) + q^2/(kappa T^2)：差分で確認（T0=1, 小振幅）
eps, k1 = 1e-4, k_
xs = np.linspace(0, 2 * math.pi, 9)[1:-1]


def fields(t_, th_, p_, x_):
    T = 1 + eps * th_ * np.cos(k1 * x_)
    q = eps * p_ * np.sin(k1 * x_)
    return T, q


def s_ext(T, q):
    return c_ * np.log(T) - tau * q**2 / (2 * kk * T**2)


for a, b_ in ((0.7, 0.3), (-0.2, 0.5)):
    dth, dp = -k1 * b_ / c_, (kk * k1 * a - b_) / tau
    h = 1e-5
    ds = (s_ext(*fields(0, a + h * dth, b_ + h * dp, xs)) - s_ext(*fields(0, a - h * dth, b_ - h * dp, xs))) / (2 * h)
    fx = lambda y: fields(0, a, b_, y)[1] / fields(0, a, b_, y)[0]
    div = (fx(xs + h) - fx(xs - h)) / (2 * h)
    T, q = fields(0, a, b_, xs)
    assert np.max(np.abs(ds + div - q**2 / (kk * T**2))) < 1e-3 * eps**2 * 10

# ---------- 流れと力の係数 ----------
M = {"a": [[2, 1], [1, 1]], "b": [[1, 3], [1, 1]], "c": [[1, 2], [-2, 1]], "d": [[0, 1], [-1, 0]]}
th_ = np.linspace(0, 2 * math.pi, 3601)
ok = {}
for key, m in M.items():
    m = np.array(m, float)
    X = np.stack([np.cos(th_), np.sin(th_)])
    val = np.einsum("in,ij,jn->n", X, m, X)  # 総当たり
    ok[key] = val.min() > -1e-9
    assert ok[key] == (np.linalg.eigvalsh((m + m.T) / 2).min() > -1e-9)
assert [ok[k] for k in "abcd"] == [True, False, True, True]
assert np.array([1, -1]) @ np.array(M["b"]) @ np.array([1, -1]) == -2

# ---------- 熱電：第二法則の条件 κT >= σ(Π - T S)^2/4 ----------
se, kt, T_, S_ = 2e6, 23.0, 300.0, 40e-6
close(kt * T_, 6900)
close(se * (0 - T_ * S_)**2 / 4, 72)
rng_vals = [(Pi_, kv) for Pi_ in (-0.2, 0.0, 0.012, 0.05, 0.2) for kv in (0.001, 0.1, 23.0)]
for Pi_, kv in rng_vals:
    Lm = np.array([[se * T_, se * S_ * T_**2], [se * Pi_ * T_, kv * T_**2 + se * Pi_ * S_ * T_**2]])
    psd = np.linalg.eigvalsh((Lm + Lm.T) / 2).min() > -1e-12 * np.abs(Lm).max()
    cond = kv * T_ >= se / 4 * (Pi_ - T_ * S_)**2
    assert psd == cond, (Pi_, kv)

# ---------- 最小の原理 ----------
for Lm, x1 in ((np.array([[2.0, 0.7], [0.7, 1.5]]), 1.3), (np.array([[1.0, -1.0], [-1.0, 1.0]]), 0.5)):
    r = minimize_scalar(lambda y: np.array([x1, y]) @ Lm @ np.array([x1, y]))
    close(r.x, -Lm[1, 0] * x1 / Lm[1, 1], 1e-5, rel=False)
Lm = np.array([[1.0, 1.0], [-1.0, 1.0]])
x1 = 1.0
r = minimize_scalar(lambda y: np.array([x1, y]) @ Lm @ np.array([x1, y]))
close(r.x, 0.0, 1e-5, rel=False)
close(np.array([x1, x1]) @ Lm @ np.array([x1, x1]), 2.0)

# ---------- 熱伝導の最小（離散化して直接最小化、出発点を2通り） ----------


def rod_min(kfun, Ta, Tb, start, N=40):
    def f(v):
        T = np.r_[Ta, np.exp(v), Tb]
        Tm = 0.5 * (T[1:] + T[:-1])
        return np.sum(kfun(Tm) * (np.diff(T) * N / Tm)**2) / N

    r = minimize(f, np.log(start), method="L-BFGS-B", options={"maxiter": 20000, "ftol": 1e-15, "gtol": 1e-10})
    return r.fun, np.r_[Ta, np.exp(r.x), Tb]


def rod_formula(kfun, Ta, Tb):
    u = quad(lambda T: math.sqrt(kfun(T)) / T, Tb, Ta)[0]
    st = quad(kfun, Tb, Ta)[0] * (1 / Tb - 1 / Ta)
    return u**2, st


for m in (0.0, 1.0, -2.0, -0.5):
    kf = lambda T, m=m: (T / 300.0)**m
    mf, st = rod_formula(kf, 400.0, 100.0)
    for start in (np.linspace(400, 100, 41)[1:-1], np.full(39, 250.0)):
        val, prof = rod_min(kf, 400.0, 100.0, start)
        close(val, mf, 3e-3)
    assert mf <= st * (1 + 1e-12)
    if m == -2.0:
        close(mf, st, 1e-9)
    else:
        assert st > mf * 1.001
_, prof = rod_min(lambda T: np.ones_like(T), 400.0, 100.0, np.linspace(400, 100, 41)[1:-1])
close(prof[20], math.sqrt(400 * 100), 2e-3)
for r_, ratio in ((0.75, 1.0069), (0.01, 4.62)):
    close((r_ - 1)**2 / (r_ * math.log(r_)**2), ratio, 2e-3)
close(math.sqrt(400 * 300), 346.41, 1e-4)
close(1 / ((1 / 400 + 1 / 300) / 2), 342.857, 1e-4)

# 時間発展で生成が単調に減る（κT^2 一定、c_v 一定）
N = 60
dx = 1.0 / N
T = np.linspace(400, 300, N + 1)
T[1:-1] += 30 * np.sin(np.linspace(0, 3 * math.pi, N - 1))
Ls, c0 = 1e5, 1.0
prev = None
dt = 0.2 * dx**2 * c0 * 300**2 / Ls
for step in range(4000):
    w = 1 / T
    q = Ls * np.diff(w) / dx
    s = Ls * np.sum((np.diff(w) / dx)**2) * dx
    if prev is not None:
        assert s <= prev * (1 + 1e-12)
    prev = s
    T[1:-1] -= dt / c0 * np.diff(q) / dx

# ---------- 熱機関 ----------


def ca(Th, Tc, gh, gc):
    def neg(v):
        Thp, = v
        Qh = gh * (Th - Thp)
        # 内側の可逆性 Qh/Thp = gc (Tcp - Tc)/Tcp を Tcp について解く
        k = Qh / Thp
        if k >= gc:
            return 1e9
        Tcp = gc * Tc / (gc - k)
        return -(Qh - gc * (Tcp - Tc))

    r = minimize_scalar(lambda t: neg([t]), bounds=(math.sqrt(Th * Tc) * 0.5, Th), method="bounded",
                        options={"xatol": 1e-9})
    Thp = r.x
    Qh = gh * (Th - Thp)
    return -r.fun, -r.fun / Qh, Qh


for gh, gc in ((100, 100), (30, 200)):
    P, eta, Qh = ca(800.0, 300.0, gh, gc)
    g = gh * gc / (gh + gc)
    close(P, g * (math.sqrt(800) - math.sqrt(300))**2, 1e-6)
    close(eta, 1 - math.sqrt(3 / 8), 1e-5)
P, eta, Qh = ca(800.0, 300.0, 100, 100)
close(P, 6010, 1e-3)
close(Qh, 1.55e4, 3e-3)
close(eta, 0.388, 1e-3)
Qc = Qh - P
Sig = Qc / 300 - Qh / 800
close(P, 0.625 * Qh - 300 * Sig, 1e-9)
close(Sig, 12.3, 3e-3)
close(300 * Sig, 3.68e3, 3e-3)
eta400 = ca(400.0, 300.0, 100, 100)[1]
close(eta400, 0.134, 2e-3)


def other(al, be, Th=400.0, Tc=300.0):
    bh, bc = 1 / Th, 1 / Tc

    def neg(r):
        return -(1 - r) * al * be * (r * bc - bh) / (al * r * r + be)

    res = minimize_scalar(neg, bounds=(Tc / Th, 1), method="bounded", options={"xatol": 1e-12})
    # 直接：T'h, T'c から計算して一致を確かめる
    r = res.x
    b = (be * bc + al * r * bh) / (al * r * r + be)
    a = r * b
    Qh, Qc = al * (a - bh), be * (bc - b)
    close(Qh * a, Qc * b, 1e-6)
    close(Qh - Qc, -res.fun, 1e-6)
    return 1 - r


eC = 0.25
close(other(1, 1e7), eC / 2, 1e-4)
close(other(1e7, 1), eC / (2 - eC), 1e-4)
close(eC / 2, 0.125)
close(eC / (2 - eC), 0.143, 2e-3)

# ---------- 第三法則の反例 ----------
s = sum(4.0**-m / (2.0**-m - 4.0**-m) for m in range(6, 60))  # 幅4^-m の三角の山の ∫C/T の上界
assert s < 0.1
chi = lambda u: np.where(np.abs(u) < 1, (1 - np.minimum(u * u, 1))**2, 0.0)  # |chi'| <= 1.54 <= 2.5
u = np.linspace(-1, 1, 20001)
assert np.max(np.abs(np.gradient(chi(u), u))) <= 2.5 and chi(0.0) == 1
for m in (6, 8, 10):
    w_m = 10 * 4.0**-m
    assert w_m < 2.0**-m / 4
    assert 1 - 4.0**-m * 2.5 / w_m > 0

# ---------- 共存の傾き（昇華の近似） ----------
L0, R = 51e3, 8.314
for T_ in (20.0, 10.0):
    p = math.exp(-L0 / (R * T_))
    assert p * L0 / (R * T_**2) < 1e-100

# ---------- 氷 ----------
close(8.314 * math.log(1.5), 3.37, 2e-3)
close(0.82 * 4.184, 3.4, 1e-2)

# 氷：ポーリングの数え方 2^{2N}(6/16)^N = (3/2)^N、酸素の周りで水素が2個の配置は16通り中6通り
assert sum(1 for b in range(16) if bin(b).count("1") == 2) == 6
assert 4 * 6 / 16 == 1.5

# ---------- 演習 ----------
Q = 400 * 2e-4 * 100 / 0.40
close(Q, 20)
sg = Q * (1 / 273 - 1 / 373)
close(sg, 0.01964, 1e-3)
close(sg * 3600, 70.7, 2e-3)
S10 = 0.70 * 10 + 0.048 * 10**3 / 3
close(S10, 23.0)
close(quad(lambda T: 0.70 + 0.048 * T**2, 0, 10)[0], S10)
# B1：断熱した物体の生成（数値）
N = 100
dx = 1.0 / N
x = (np.arange(N) + 0.5) * dx
T = 300 + 80 * np.cos(math.pi * x) + 20 * np.cos(3 * math.pi * x)
kf = lambda T: 1 + (T / 300)**2
cvv = 1.0
dt = 0.2 * dx**2 / 4
T0mean = T.mean()
prevS = np.sum(cvv * np.log(T)) * dx
for i in range(20000):
    Fm = -kf(0.5 * (T[1:] + T[:-1])) * np.diff(T) / dx
    F = np.r_[0, Fm, 0]
    T = T - dt / cvv * np.diff(F) / dx
    S = np.sum(cvv * np.log(T)) * dx
    assert S >= prevS - 1e-14
    prevS = S
close(T.mean(), T0mean, 1e-12)
# B2
g = 1.0
f = lambda Tj: g * (400 - Tj)**2 / (400 * Tj) + g * (Tj - 100)**2 / (Tj * 100)
close(minimize_scalar(f, bounds=(101, 399), method="bounded").x, 200, 1e-4)
close(f(250) / f(200), 1.125)
# C1
for m in (0.5, 2.0, -3.0):
    kf = lambda T: 2.0 * (T / 300.0)**m
    mf, st = rod_formula(kf, 400.0, 200.0)
    close(st, 2.0 / 300**m * (400**(m + 1) - 200**(m + 1)) / (m + 1) * (1 / 200 - 1 / 400), 1e-9)
    close(mf, 2.0 / 300**m * (400**(m / 2) - 200**(m / 2))**2 * 4 / m**2, 1e-9)
mf, st = rod_formula(lambda T: 1.0, 2.0, 1.0)
close(st / mf, 1 / (2 * math.log(2)**2), 1e-9)
close(st / mf, 1.041, 1e-3)
mf1, st1 = rod_formula(lambda T: 1 / T, 2.0, 1.0)  # m=-1
close(st1, math.log(2) * 0.5, 1e-9)
# C2
lam = (1 / 8)**(1 / 3)
close(lam, 0.5)
n = 0
T = 1.0
while not T < 1e-3:
    T *= lam
    n += 1
assert n == 10
print("check_ch09: all passed")
