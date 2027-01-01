"""第7章の本文と解答の数値、図の座標の決定的な検算。不一致なら AssertionError で非0終了。

本文の式をもう一度書くだけでなく、別の方法（自作の4次ルンゲ・クッタ法、solve_ivp の Radau、
線の方法、総当たり、行列指数）で同じ値を確かめる。図の座標は parts/ch07.tex から読み取って照合する。
"""
import itertools
import pathlib
import re

import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.linalg import expm, solve_banded
from scipy.optimize import brentq, minimize_scalar
from scipy.sparse import diags

ROOT = pathlib.Path(__file__).resolve().parent.parent
TEX = (ROOT / "parts" / "ch07.tex").read_text(encoding="utf-8")
ANS = (ROOT / "parts" / "ch07_ans.tex").read_text(encoding="utf-8")


def close(a, b, tol):
    assert abs(a - b) <= tol, (a, b, tol)


def in_text(*words):
    for w in words:
        assert w in TEX or w in ANS, w


# ---- HH の式。原論文の形（静止からのずれ、内側が正になる向きが負）から直接作る ----
def rates_orig(u):
    q = lambda z: 1.0 if abs(z) < 1e-9 else z / np.expm1(z)
    an = 0.1 * q((u + 10) / 10)
    am = 1.0 * q((u + 25) / 10)
    return (am, 4 * np.exp(u / 18), 0.07 * np.exp(u / 20), 1 / (np.exp((u + 30) / 10) + 1),
            an, 0.125 * np.exp(u / 80))


def rates(V):
    return rates_orig(-65.0 - V)


def rates_modern(V):
    f = lambda u: u / -np.expm1(-u)
    return (f((V + 40) / 10), 4 * np.exp(-(V + 65) / 18), 0.07 * np.exp(-(V + 65) / 20),
            1 / (1 + np.exp(-(V + 35) / 10)), 0.1 * f((V + 55) / 10), 0.125 * np.exp(-(V + 65) / 80))


for V in (-90.3, -63.0, -20.5, 0.0, 33.0):
    np.testing.assert_allclose(rates(V), rates_modern(V), rtol=1e-12)
GNA, GK, GL = 120.0, 36.0, 0.3
ENA, EK, EL = -65 + 115, -65 - 12, -65 + 10.613
assert (ENA, EK) == (50, -77)
close(EL, -54.387, 1e-9)


def ionic(V, m, h, n):
    return GNA * m**3 * h * (V - ENA) + GK * n**4 * (V - EK) + GL * (V - EL)


def steady(V):
    am, bm, ah, bh, an, bn = rates(V)
    return am / (am + bm), ah / (ah + bh), an / (an + bn)


iss = lambda V: ionic(V, *steady(V))
VR = brentq(iss, -80, -50)
M0, H0, N0 = steady(VR)
REST = np.array([VR, M0, H0, N0])
close(VR, -64.996, 5e-4), close(M0, 0.053, 5e-4), close(H0, 0.596, 5e-4), close(N0, 0.318, 5e-4)
am, bm, ah, bh, an, bn = rates(VR)
close(1 / (am + bm), 0.24, 5e-3), close(1 / (ah + bh), 8.5, 0.05), close(1 / (an + bn), 5.5, 0.05)
grest = GNA * M0**3 * H0 + GK * N0**4 + GL
close(grest * 10, 6.78, 5e-3)


def rhs(t, y, I):
    V, m, h, n = y
    am, bm, ah, bh, an, bn = rates(V)
    return np.array([I(t) - ionic(V, m, h, n), am * (1 - m) - bm * m, ah * (1 - h) - bh * h, an * (1 - n) - bn * n])


ZERO = lambda t: 0.0


def radau(y0, T, I=ZERO, **kw):
    s = solve_ivp(rhs, (0, T), y0, args=(I,), method="Radau", rtol=1e-9, atol=1e-11, dense_output=True,
                  max_step=kw.get("max_step", 0.2))
    assert s.success
    return s.sol


def lsoda(y0, T, I=ZERO, max_step=0.05):
    s = solve_ivp(rhs, (0, T), y0, args=(I,), method="LSODA", rtol=1e-9, atol=1e-11, dense_output=True,
                  max_step=max_step)
    assert s.success
    return s.sol


def rk4(y0, T, dt, I=ZERO):
    y = np.array(y0, float)
    n = int(round(T / dt))
    out = np.empty((n + 1, 4))
    out[0] = y
    for k in range(n):
        t = k * dt
        k1 = rhs(t, y, I)
        k2 = rhs(t + dt / 2, y + dt / 2 * k1, I)
        k3 = rhs(t + dt / 2, y + dt / 2 * k2, I)
        k4 = rhs(t + dt, y + dt * k3, I)
        y = y + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        out[k + 1] = y
    return out


# ---- 受け身のケーブル ----
Rm = 1 / (grest * 10)
lam = np.sqrt(238e-6 * Rm / (2 * 0.354))
close(Rm, 0.148, 5e-4), close(lam * 1e3, 7.0, 0.05), close(Rm * 0.01 * 1e3, 1.48, 5e-3), close(1 / lam, 142, 0.6)
close(np.log10(np.exp(-1 / lam)), -62, 0.5)
close(np.sqrt(1e-6 * Rm / (2 * 0.354)) * 1e3, 0.46, 5e-3)
Q, c, tau, lm = 1.3, 0.7, 3.2, 0.8
D = lm**2 / tau
Vp = lambda x, t: Q / c * np.exp(-x * x / (4 * D * t) - t / tau) / np.sqrt(4 * np.pi * D * t)
for x in (0.8, 1.6, 2.4):
    X = x / lm
    close(quad(lambda t: Vp(x, t), 0, np.inf)[0], Q * tau / (2 * c * lm) * np.exp(-X), 1e-8)
    r = minimize_scalar(lambda t: -Vp(x, t), bounds=(1e-6, 60), method="bounded", options={"xatol": 1e-9})
    close(r.x, tau / 4 * (np.sqrt(1 + 4 * X * X) - 1), 1e-5)
peak = lambda X: -minimize_scalar(lambda t: -Vp(X * lm, t), bounds=(1e-6, 60), method="bounded").fun
close(peak(3) / peak(1), 0.072, 5e-4)
close(tau * (np.sqrt(17) - 1) / 4, 2.50, 5e-3), close(np.sqrt(17), 4.123, 5e-4)
close(4e-6 * 0.32 / 2.0, 6.4e-7, 1e-12), close(np.exp(-3), 0.0498, 5e-5), close(np.exp(-2), 0.135, 5e-4)

# ---- 4つのゲート：16状態の前進方程式を総当たりで解く ----
al = lambda t: 0.3 + 0.25 * np.sin(t)
be = lambda t: 0.1 + 0.05 * t
states = list(itertools.product((0, 1), repeat=4))


def master(t, p):
    d = np.zeros(16)
    for i, s in enumerate(states):
        for k in range(4):
            rate = be(t) if s[k] else al(t)
            j = states.index(tuple(1 - v if q == k else v for q, v in enumerate(s)))
            d[i] -= rate * p[i]
            d[j] += rate * p[i]
    return d


n0 = 0.35
indep = np.array([np.prod([n0 if v else 1 - n0 for v in s]) for s in states])
corr = np.zeros(16)
corr[states.index((1, 1, 1, 1))] = n0
corr[states.index((0, 0, 0, 0))] = 1 - n0
for init, independent in ((indep, True), (corr, False)):
    T = 6.0
    p = solve_ivp(master, (0, T), init, rtol=1e-10, atol=1e-12).y[:, -1]
    n, A = solve_ivp(lambda t, y: [al(t) * (1 - y[0]) - be(t) * y[0], al(t) + be(t)], (0, T), [n0, 0],
                     rtol=1e-11, atol=1e-13).y[:, -1]
    p4 = p[states.index((1, 1, 1, 1))]
    if independent:
        count = np.array([sum(p[i] for i, s in enumerate(states) if sum(s) == k) for k in range(5)])
        binom = np.array([1, 4, 6, 4, 1]) * n**np.arange(5) * (1 - n)**(4 - np.arange(5))
        np.testing.assert_allclose(count, binom, atol=1e-8)
    else:
        assert 1e-6 < abs(p4 - n**4) <= 4 * np.exp(-A)
assert 0.5 != 0.5**4 == 1 / 16
# 演習 A2, B2, B3
close(0.8 * (1 - np.exp(-1)), 0.5057, 5e-5), close((0.8 * (1 - np.exp(-1)))**4, 0.0654, 5e-5)
a_, b_, t_ = 0.4, 0.7, 1.3
Q2 = np.array([[-a_, a_], [b_, -b_]])
P = expm(Q2 * t_)
both = 0.3 * P[1, 1]**2 + 0.7 * P[0, 1]**2
one = 0.3 * P[1, 1] + 0.7 * P[0, 1]
close(both - one**2, 0.3 * 0.7 * np.exp(-2 * (a_ + b_) * t_), 1e-12)
for n, g in ((0.3, 0.2916), (0.6, 4.6656), (0.9, 23.6196)):
    close(36 * n**4, g, 1e-9)
tn = 2 / 0.6931
close(tn, 2.886, 5e-4), close(0.9 / tn, 0.312, 5e-4), close(0.1 / tn, 0.0347, 5e-5)

# ---- 存在と範囲：刺激を変えて解き、箱から出ないことを見る ----
lo, hi = EK - 2 / GL, ENA + 10 / GL
close(lo, -83.7, 0.05), close(hi, 83.3, 0.05)
close(EK - 2 / 0.15, -90.3, 0.05), close(ENA + 10 / 0.15, 116.7, 0.05)
rng = np.random.default_rng(7)
for k in range(4):
    levels = rng.uniform(-2, 10, 8)
    y0 = [rng.uniform(lo, hi), *rng.uniform(0, 1, 3)]
    sol = radau(y0, 40, I=lambda t: levels[min(int(t // 5), 7)])
    y = sol(np.linspace(0, 40, 4001))
    assert lo - 1e-6 <= y[0].min() and y[0].max() <= hi + 1e-6 and y[1:].min() >= -1e-9 and y[1:].max() <= 1 + 1e-9

# V=50 と V=-77 では、ゲートがどの値でも内向き（演習B4、具体例、演習D1）
for g_l in (0.3, 0.15):
    for m, h, n in itertools.product((0.0, 1.0), repeat=3):
        for V, I, sign in ((50, 10, -1), (-77, -2, 1)):
            f = I - (GNA * m**3 * h * (V - ENA) + GK * n**4 * (V - EK) + g_l * (V + 54.4))
            assert sign * f > 0, (g_l, V, m, h, n)

# 速さの図、時定数の上限、C_m/G の記述
for V_ in np.linspace(-90, 40, 1301):
    am, bm, ah, bh, an, bn = rates(V_)
    assert 1 / (am + bm) < 0.51 and 1 / (am + bm) < min(1 / (ah + bh), 1 / (an + bn))
up_ = lsoda(REST + np.array([15, 0, 0, 0]), 2, max_step=0.005)(np.linspace(0, 2, 2001))
Gt = GNA * up_[1]**3 * up_[2] + GK * up_[3]**4 + GL
close(1 / Gt.max(), 0.03, 5e-3), close(1 / grest, 1.5, 0.05)
# 当てはめた N が本数より大きくなる例（比が時刻で変わる場合）
m2, v2 = 600, 500 * (0.9 * 0.1 + 0.3 * 0.7)
# 点 (1000, 0) と (m2, v2) に v = i x - x^2/N を合わせる（y = 1/N）
i_, y_ = np.linalg.solve([[1000, -1000**2], [m2, -m2**2]], [0, v2])
close(i_, 0.625, 1e-12), close(1 / y_, 1600, 1e-9)

# ---- 山、しきい値 ----
kick = lambda dv: REST + np.array([dv, 0, 0, 0])
for dt, val in ((0.02, 40.4087), (0.01, 40.4102), (0.005, 40.4102)):
    close(rk4(kick(15), 3, dt)[:, 0].max(), val, 6e-5)
for solver in (radau, lsoda):
    close(solver(kick(15), 3, max_step=0.005)(np.linspace(0, 3, 30001))[0].max(), 40.4103, 6e-5)
tt = np.linspace(0, 30, 6001)
peak30 = lambda dv: lsoda(kick(dv), 30)(tt)[0].max()
assert peak30(6) <= VR + 6 + 1e-9 and peak30(7) > 30
a, b = 6.0, 7.0
while b - a > 1e-9:
    m = (a + b) / 2
    a, b = (m, b) if peak30(m) < 0 else (a, m)
close(a, 6.505, 5e-4), close(VR + a, -58.49, 5e-3)
close(peak30(a - 1e-6), -52, 1.0), close(peak30(a + 1e-6), 20, 1.0)

# 不応期の表（本文から読み取り、自作のルンゲ・クッタ法で確かめる）
ts = [int(v) for v in re.search(r"\$t\$（ms） & (.*?) \\\\", TEX).group(1).replace("$", "").split("&")]
need = [float(v) for v in re.search(r"要る上げ幅（mV） & (.*?) \\\\", TEX).group(1).replace("$", "").split("&")]
after = [float(v) for v in re.search(r"上げた直後の\$V\$（mV） & (.*?) \\\\", TEX).group(1).replace("$", "").split("&")]
assert ts == [7, 8, 10, 12, 15, 20]
first = lsoda(kick(15), 30, max_step=0.02)


def fires(y, k):
    z = y + np.array([k, 0, 0, 0])
    v = lsoda(z, 15)(np.linspace(0, 15, 3001))[0]
    return v.max() > 0 and v.max() - z[0] > 20


for t, k, va in zip(ts, need, after):
    y = first(t)
    close(y[0] + k, va, 0.051)
    assert fires(y, k) and not fires(y, k - 0.5), (t, k)
    for smaller in np.arange(1.0, k - 0.5, 3.0):
        assert not fires(y, smaller), (t, smaller)
    z = y + np.array([k, 0, 0, 0])
    assert rk4(z, 15, 0.02)[:, 0].max() > 0
y8 = first(8)
assert abs(y8[0] + 30 - (-43.4)) < 0.1
assert lsoda(y8 + np.array([30, 0, 0, 0]), 15)(np.linspace(0, 15, 3001))[0].max() <= y8[0] + 30 + 1e-6

# 抑える刺激をやめる
sol = lsoda(REST, 50, I=lambda t: -3.0 if t < 20 else 0.0)
close(sol(20)[0], -68.3, 0.05)
t = np.linspace(20, 50, 6001)
v = sol(t)[0]
close(t[np.argmax(v > 0)] - 20, 7, 0.5)

# ゆっくり上げる／急に入れる／静止点に置く
ramp = lsoda(REST, 180, I=lambda t: min(0.1 * t, 8.0), max_step=0.2)
v = ramp(np.linspace(0, 180, 18001))[0]
assert v.max() < -60
close(v[-1], -60.35, 0.01)
V8 = brentq(lambda V: iss(V) - 8, -80, 0)
v = radau(np.array([V8, *steady(V8)]), 100, I=lambda t: 8.0)(np.linspace(0, 100, 1001))[0]
assert np.ptp(v) < 1e-3
tl = np.linspace(300, 500, 40001)
for I, hz in ((5, 0), (6, 0), (6.2, 0), (6.5, 55), (8, None), (10, 68), (20, 87), (50, 117), (180, 0)):
    v = lsoda(REST, 500, I=lambda t: I, max_step=0.1)(tl)[0]
    if hz == 0:
        assert np.ptp(v) < 1.0, (I, np.ptp(v))
    else:
        up = tl[1:][(v[:-1] < -20) & (v[1:] >= -20)]
        assert len(up) > 5
        if hz:
            close(1000 / np.diff(up).mean(), hz, 0.6)


def maxre(I):
    V = brentq(lambda V: iss(V) - I, -90, 40)
    y = np.array([V, *steady(V)])
    J = np.column_stack([(rhs(0, y + e, ZERO) - rhs(0, y - e, ZERO)) / 2e-6 for e in np.eye(4) * 1e-6])
    return np.linalg.eigvals(J).real.max()


close(brentq(maxre, 8, 12), 9.78, 5e-3)

# ---- 進む波 ----
PHI = 3 ** ((18.5 - 6.3) / 10)
DW = 0.0238 / (2 * 35.4 * 1e-6) / 1000  # cm^2/ms


def rates_vec(V):
    f = lambda u: np.where(np.abs(u) < 1e-9, 1.0, u / -np.expm1(-np.where(np.abs(u) < 1e-9, 1.0, u)))
    return (f((V + 40) / 10), 4 * np.exp(-(V + 65) / 18), 0.07 * np.exp(-(V + 65) / 20),
            1 / (1 + np.exp(-(V + 35) / 10)), 0.1 * f((V + 55) / 10), 0.125 * np.exp(-(V + 65) / 80))


def pde_speed(dx, dt):
    N = int(round(8 / dx)) + 1
    V = np.full(N, VR)
    V[: int(round(0.3 / dx))] += 40
    g = [np.full(N, v) for v in (M0, H0, N0)]
    r = dt * DW / dx**2
    ab = np.zeros((3, N))
    ab[0, 1:] = ab[2, :-1] = -r
    idx = [int(round(x / dx)) for x in (3, 5)]
    tc = [None, None]
    for s in range(int(round(4 / dt))):
        q = [PHI * z for z in rates_vec(V)]
        for k in range(3):
            tot = q[2 * k] + q[2 * k + 1]
            g[k] = q[2 * k] / tot + (g[k] - q[2 * k] / tot) * np.exp(-tot * dt)
        gn, gk = GNA * g[0]**3 * g[1], GK * g[2]**4
        diag = 1 + 2 * r + dt * (gn + gk + GL)
        diag[0] -= r
        diag[-1] -= r
        ab[1] = diag
        prev = V[idx]
        V = solve_banded((1, 1), ab, V + dt * (gn * ENA + gk * EK + GL * EL))
        for k in range(2):
            if tc[k] is None and prev[k] < -20 <= V[idx[k]]:
                tc[k] = (s + (-20 - prev[k]) / (V[idx[k]] - prev[k])) * dt
    return 2.0 / (tc[1] - tc[0]) * 10


for (dx, dt), val in zip(((0.04, 0.01), (0.02, 0.005), (0.01, 0.0025), (0.005, 0.00125)), (18.56, 18.65, 18.70, 18.71)):
    close(pde_speed(dx, dt), val, 6e-3)


def odew(xi, y, nu):
    V, W = y[0], y[1]
    m, h, n = y[2:]
    am, bm, ah, bh, an, bn = [PHI * z for z in rates(V)]
    return [W, nu * (W + ionic(V, m, h, n)), am * (1 - m) - bm * m, ah * (1 - h) - bh * h, an * (1 - n) - bn * n]


def shoot(nu):
    y0 = np.array([VR, 0, M0, H0, N0])
    J = np.column_stack([(np.array(odew(0, y0 + e, nu)) - np.array(odew(0, y0 - e, nu))) / 2e-6
                         for e in np.eye(5) * 1e-6])
    w, vec = np.linalg.eig(J)
    pos = [j for j in range(5) if w[j].real > 0]
    assert len(pos) == 1
    d = vec[:, pos[0]].real
    d /= d[0]
    up = lambda t, y, nu: y[0] - 120
    dn = lambda t, y, nu: y[0] + 150
    up.terminal = dn.terminal = True
    s = solve_ivp(odew, (0, 40), y0 + 1e-3 * d, args=(nu,), method="LSODA", rtol=1e-10, atol=1e-12, events=[up, dn])
    assert len(s.t_events[0]) + len(s.t_events[1]) == 1
    return len(s.t_events[0]) == 1


a, b = 10.0, 11.0
assert not shoot(a) and shoot(b)
for _ in range(25):
    m = (a + b) / 2
    a, b = (a, m) if shoot(m) else (m, b)
close(np.sqrt(a * 1000 * 0.0238 / (2 * 35.4e-6)) / 100, 18.73, 6e-3)
close(np.sqrt(10470 * 0.0238 / (2 * 35.4e-6)) / 100, 18.8, 0.05)  # 原論文の定数
close(2 * 0.01 * 0.1 / (96485 * 50 * 238e-6), 1.7e-6, 5e-8)


# ---- 図の座標を原稿から読み取る ----
def figure(name):
    block = re.search(rf"%<{name}>\n(.*?)%</{name}>", TEX, re.S).group(1)
    return [np.array([(float(x), float(y)) for x, y in re.findall(r"\((-?[\d.]+),(-?[\d.]+)\)", line)])
            for line in block.splitlines() if "coordinates" in line]


curves = {dv: radau(kick(dv), 20, max_step=0.05) for dv in (6, 7, 15)}
for data, dv in zip(figure("spikeV"), (6, 7, 15)):
    assert len(data) == 101 and np.allclose(np.diff(data[:, 0]), 0.2)
    assert np.abs(curves[dv](data[:, 0])[0] - data[:, 1]).max() < 0.05
for data, k in zip(figure("gates"), (1, 2, 3)):
    assert len(data) == 101
    assert np.abs(curves[15](data[:, 0])[k] - data[:, 1]).max() < 2e-3

# 波の図：線の方法（BDF、別の時間の解法）で波の位置と高さを照合する
dx = 0.02
N = 401
x = np.arange(N) * dx
y0 = np.concatenate([np.where(np.arange(N) < 15, VR + 40, VR), np.full(N, M0), np.full(N, H0), np.full(N, N0)])
r = DW / dx**2
main = np.full(N, -2 * r)
main[0] = main[-1] = -r
L = diags([np.full(N - 1, r), main, np.full(N - 1, r)], [-1, 0, 1]).tocsr()


def mol(t, y):
    V, m, h, n = y.reshape(4, N)
    q = [PHI * z for z in rates_vec(V)]
    return np.concatenate([L @ V - ionic(V, m, h, n), q[0] * (1 - m) - q[1] * m,
                           q[2] * (1 - h) - q[3] * h, q[4] * (1 - n) - q[5] * n])


I4 = diags([np.ones(N)], [0])
T3 = diags([np.ones(N - 1), np.ones(N), np.ones(N - 1)], [-1, 0, 1])
from scipy.sparse import bmat
spars = bmat([[T3, I4, I4, I4], [I4, I4, None, None], [I4, None, I4, None], [I4, None, None, I4]])
s = solve_ivp(mol, (0, 3), y0, method="BDF", t_eval=[2.0, 3.0], rtol=1e-6, atol=1e-8, jac_sparsity=spars)
assert s.success


def front(xx, v):
    j = np.where(v > -20)[0].max()
    return xx[j] + (v[j] + 20) / (v[j] - v[j + 1]) * (xx[j + 1] - xx[j])


for k, data in enumerate(figure("wave")):
    assert len(data) == 81 and np.allclose(np.diff(data[:, 0]), 0.1)
    ref = s.y[:N, k]
    close(front(data[:, 0], data[:, 1]), front(x, ref), 0.08)
    close(data[:, 1].max(), ref.max(), 3.0)

# フィッツヒュー・南雲
FA, FB, FE = 0.7, 0.8, 0.08
Ff = lambda v, I=0: v - v**3 / 3 + I - (v + FA) / FB
grid = np.linspace(-4, 4, 8001)
assert np.sum(np.diff(np.sign(Ff(grid))) != 0) == 1
FV = brentq(Ff, -3, 3)


def fhn_rk4(dv, dt=0.05, T=60):
    y = np.array([FV + dv, (FV + FA) / FB])
    g = lambda y: np.array([y[0] - y[0]**3 / 3 - y[1], FE * (y[0] + FA - FB * y[1])])
    out = [y]
    for _ in range(int(round(T / dt))):
        k1 = g(y)
        k2 = g(y + dt / 2 * k1)
        k3 = g(y + dt / 2 * k2)
        k4 = g(y + dt * k3)
        y = y + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        out.append(y)
    return np.array(out)


f1, f2, f3, f4 = figure("fhn")
np.testing.assert_allclose(f1[:, 1], f1[:, 0] - f1[:, 0]**3 / 3, atol=2e-3)
np.testing.assert_allclose(f2[:, 1], (f2[:, 0] + FA) / FB, atol=2e-3)
for data, dv in ((f3, 0.5), (f4, 0.6)):
    ref = fhn_rk4(dv)[::5]
    assert len(data) == len(ref) == 241
    assert np.abs(ref - data).max() < 2e-3
assert f3[:, 0].max() < -0.6 and f4[:, 0].max() > 1.6

# 速さの図の座標（本文の形の式ではなく原論文の形の式で照合）
for name, fun in (("xinf", lambda a, b_: a / (a + b_)), ("taux", lambda a, b_: 1 / (a + b_))):
    for k, data in enumerate(figure(name)):
        assert len(data) == 53
        for u_, val in data:
            q = rates(u_)
            close(fun(q[2 * k], q[2 * k + 1]), val, 1e-3)

# ---- ゆらぎ：総当たり ----
for ps in ([0.3] * 8, [0.5, 0.1, 0.9, 0.4, 0.2, 0.7]):
    i = 1.7
    mean = var2 = 0.0
    for s_ in itertools.product((0, 1), repeat=len(ps)):
        pr = np.prod([p if v else 1 - p for p, v in zip(ps, s_)])
        mean += pr * i * sum(s_)
        var2 += pr * (i * sum(s_))**2
    var = var2 - mean**2
    pbar = np.mean(ps)
    close(var, i * mean - mean**2 / len(ps) - i**2 * sum((p - pbar)**2 for p in ps), 1e-9)
close(1.0 * 300 - 300**2 / 1000, 210, 1e-9)
for m, v in ((40, 32), (90, 27)):
    close(1.2 * m - m**2 / 100, v, 1e-9)
assert (750**2 / 625) == 900
for p in (0.2, 0.7):
    m = p * 750
    close(sum([p * (1 - p)] * 500) + sum([p / 2 * (1 - p / 2)] * 500), m - m**2 / 900, 1e-9)

# ---- 滞在時間と見落とし：行列指数と数値積分 ----
for a, b, c_, nums in ((0.1, 1, 2, (0.066, 3.03, 0.35, 0.65, 5.5)), (2, 3, 4, (1, 8, 4 / 7, 3 / 7, 5 / 8))):
    Qm = np.array([[-a, a], [b, -(b + c_)]])
    l1, l2 = np.sort(np.roots([1, -(a + b + c_), a * c_]).real)
    w1, w2 = (l2 - c_) / (l2 - l1), (c_ - l1) / (l2 - l1)
    for t in (0.1, 1.0, 4.0):
        close(expm(Qm * t)[1].sum(), w1 * np.exp(-l1 * t) + w2 * np.exp(-l2 * t), 1e-12)
    for got, want in zip((l1, l2, w1, w2, (a + b) / (a * c_)), nums):
        close(got, want, 5e-3 if a == 0.1 else 1e-12)
    close(np.linalg.solve(-Qm, np.ones(2))[1], (a + b) / (a * c_), 1e-12)


def apparent(al_, be_, td):
    short = quad(lambda t: t * al_ * np.exp(-al_ * t), 0, td)[0]
    q = 1 - np.exp(-al_ * td)
    return (1 / be_ + short) / (1 - q)


formula = lambda al_, be_, td: np.exp(al_ * td) / be_ + np.expm1(al_ * td) / al_ - td
for args in ((10, 1, 0.2), (5, 0.5, 0.1), (1, 1, 0.3)):
    close(apparent(*args), formula(*args), 1e-9)
close(formula(10, 1, 0.2), 7.8, 0.05), close(formula(5, 0.5, 0.1), 3.33, 5e-3), close((1 + 0.5) / 0.5, 3.0, 1e-12)

# ---- 単位と演習 A4、C3 ----
close(120 * 0.5**3 * 0.4 * (-20 - 50), -420, 1e-9)
q = 0.3
times = []
for d in (1e-3, 1e-5, 1e-7):
    T = quad(lambda v: 1 / (v * (v - q) * (1 - v)), q + d, (1 + q) / 2, limit=500,
             points=[q + 10 * d, q + 100 * d])[0]
    times.append(T - np.log(1 / d) / (q * (1 - q)))
assert abs(times[2] - times[1]) < 1e-3 and abs(times[1] - times[0]) < 0.05

in_text("6.505", "-58.49", "18.73", "9.78", "7.0\\,\\mathrm{mm}", "N_{\\mathrm{eff}}=900", "3.33\\,\\mathrm{ms}")
print("check_ch07: all assertions passed")
