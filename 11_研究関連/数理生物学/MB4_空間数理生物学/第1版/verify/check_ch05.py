"""第5章の本文と解答の恒等式・数値を、本文の式を写すのとは別の方法で確かめる。

2次元の格子（零詰めの畳み込みで c を作る）、面の質量 m(r,t) の方程式、行列の固有値、
1次元の差分の時間発展を使う。失敗すれば AssertionError で終了する。
"""
import numpy as np
from numpy import pi, sqrt
from scipy.integrate import quad, solve_ivp
from scipy.linalg import eigvals, solve_banded
from scipy.signal import fftconvolve
from scipy.sparse import diags

import sim_ch05 as sim

CHI = 1.3
N, H = 241, 0.1
X = (np.arange(N) - N // 2) * H
X1, X2 = np.meshgrid(X, X, indexing="ij")
R2 = X1 ** 2 + X2 ** 2
Z = (np.arange(2 * N - 1) - (N - 1)) * H
Z1, Z2 = np.meshgrid(Z, Z, indexing="ij")
ZR2 = Z1 ** 2 + Z2 ** 2
ZR2[N - 1, N - 1] = 1.0
K1 = -Z1 / (2 * pi * ZR2)          # grad E_2
K2 = -Z2 / (2 * pi * ZR2)
K1[N - 1, N - 1] = K2[N - 1, N - 1] = 0.0
LOG = 0.5 * np.log(ZR2)
# 原点のセルは log|z| のセル平均を使う
cell = quad(lambda a: quad(lambda b: 0.5 * np.log(a * a + b * b), 0, H / 2)[0], 0, H / 2)[0] * 4 / H ** 2
LOG[N - 1, N - 1] = cell


def conv(k, f):
    return fftconvolve(k, f, mode="valid") * H * H


def integ(f):
    return f.sum() * H * H


kx = 2 * pi * np.fft.fftfreq(N, H)
KX, KY = np.meshgrid(kx, kx, indexing="ij")


def ddx(f, K):
    return np.real(np.fft.ifft2(1j * K * np.fft.fft2(f)))


def lap(f):
    return np.real(np.fft.ifft2(-(KX ** 2 + KY ** 2) * np.fft.fft2(f)))


def mixture(parts, mu=1.0):
    """(質量, 中心x, 中心y, sx, sy) の正規の和を mu 倍に縮めたもの。密度と grad log rho。"""
    logs, g1, g2 = [], [], []
    for m, a, b, s1, s2 in parts:
        y1, y2 = mu * X1, mu * X2
        logs.append(np.log(m * mu ** 2 / (2 * pi * s1 * s2)) - (y1 - a) ** 2 / (2 * s1 ** 2) - (y2 - b) ** 2 / (2 * s2 ** 2))
        g1.append(-mu * (y1 - a) / s1 ** 2)
        g2.append(-mu * (y2 - b) / s2 ** 2)
    logs = np.array(logs)
    logr = np.logaddexp.reduce(logs, axis=0)
    w = np.exp(logs - logr)
    return np.exp(logr), logr, (w * np.array(g1)).sum(0), (w * np.array(g2)).sum(0)


# ---- (3) 2次モーメントの恒等式（球対称でない密度） ----
parts = [(9.0, 1.2, 0.3, 0.9, 1.1), (6.0, -1.0, -0.8, 1.2, 0.8)]
rho, logr, gl1, gl2 = mixture(parts)
M = integ(rho)
assert abs(M - 15) < 1e-8
c1, c2 = conv(K1, rho), conv(K2, rho)
rho_t = lap(rho) - CHI * (ddx(rho * c1, KX) + ddx(rho * c2, KY))
lhs = integ(R2 * rho_t)
rhs = 4 * M * (1 - CHI * M / (8 * pi))
assert abs(lhs - rhs) < 2e-3 * abs(rhs), (lhs, rhs)
cross = integ(rho * (X1 * c1 + X2 * c2))
assert abs(cross + M ** 2 / (4 * pi)) < 2e-3 * M ** 2 / (4 * pi), cross
assert abs(integ(X1 * rho_t)) < 1e-6 and abs(integ(X2 * rho_t)) < 1e-6   # 重心は動かない（演習B1）
assert abs(integ(rho_t)) < 1e-8
# 調和関数 h を足したときの余分な項（反例）
b, s1, s2, m0 = 0.7, 1.3, 0.8, 5.0
r0 = mixture([(m0, 0, 0, s1, s2)])[0]
extra = 2 * CHI * integ(r0 * (X1 * b * X1 + X2 * (-b) * X2))
assert abs(extra - 2 * CHI * b * m0 * (s1 ** 2 - s2 ** 2)) < 1e-8

# ---- (5) 自由エネルギーの散逸と尺度変換 ----
def F(r):
    c = -conv(LOG, r) / (2 * pi)
    return integ(np.where(r > 0, r * np.log(np.where(r > 0, r, 1.0)), 0.0)) - CHI / 2 * integ(r * c)


eps = 1e-5
mask = rho > 1e-12
v = np.where(mask, rho_t, 0.0)
dF = (F(rho + eps * v) - F(rho - eps * v)) / (2 * eps)
diss = -integ(rho * ((gl1 - CHI * c1) ** 2 + (gl2 - CHI * c2) ** 2))
assert diss < 0 and abs(dF - diss) < 0.01 * abs(diss), (dF, diss)
for mu in (1.25, 0.8):
    rm = mixture(parts, mu)[0]
    want = 2 * M * (1 - CHI * M / (8 * pi)) * np.log(mu)
    got = F(rm) - F(rho)
    assert abs(got - want) < 0.01 * abs(want), (mu, got, want)

# ---- 定常解（反例 m2 = 無限大、演習C1） ----
chi, ell = 2.0, 0.7
rs = lambda r: 8 * ell ** 2 / (chi * (ell ** 2 + r ** 2) ** 2)
assert abs(quad(lambda r: rs(r) * 2 * pi * r, 0, np.inf)[0] - 8 * pi / chi) < 1e-8
h = 1e-4
for r in (0.3, 1.0, 2.5):
    L = lambda a: np.log(rs(a))
    lap_log = (L(r + h) - 2 * L(r) + L(r - h)) / h ** 2 + (L(r + h) - L(r - h)) / (2 * h * r)
    assert abs(lap_log + chi * rs(r)) < 1e-4 * chi * rs(r) + 1e-6
    mass_in = quad(lambda a: rs(a) * 2 * pi * a, 0, r)[0]
    assert abs(mass_in - 8 * pi / chi * r ** 2 / (ell ** 2 + r ** 2)) < 1e-8
m2R = [quad(lambda r: rs(r) * 2 * pi * r ** 3, 0, R, limit=200)[0] for R in (1e2, 1e3, 1e4)]
step = 16 * pi * ell ** 2 / chi * np.log(10)   # 半径を10倍にするごとに同じ量ずつ増える
assert abs((m2R[2] - m2R[1]) - step) < 1e-3 * step and abs((m2R[1] - m2R[0]) - step) < 1e-2 * step


# ---- 球対称の式（m の方程式）と尺度変換を、s 格子の線の方法で解く ----
def msolve(M, sig, T, R, n, chi=1.0):
    r = np.linspace(0, R, n + 1)
    s = r ** 2
    m0 = M * (1 - np.exp(-s / (2 * sig ** 2)))
    hm, hp = np.diff(s)[:-1], np.diff(s)[1:]
    inner = s[1:-1]

    def f(t, u):
        full = np.concatenate(([0.0], u, [m0[-1]]))
        d2 = 2 * ((full[2:] - u) / hp - (u - full[:-2]) / hm) / (hp + hm)
        d1 = (hm ** 2 * full[2:] - hp ** 2 * full[:-2] + (hp ** 2 - hm ** 2) * u) / (hm * hp * (hm + hp))
        return 4 * inner * d2 + chi / pi * u * d1

    sp = diags([1, 1, 1], [-1, 0, 1], shape=(n - 1, n - 1))
    sol = solve_ivp(f, (0, T), m0[1:-1], method="BDF", rtol=1e-8, atol=1e-10, jac_sparsity=sp)
    assert sol.success
    return r, np.concatenate(([0.0], sol.y[:, -1], [m0[-1]]))


M_sup = 16 * pi
r_a, m_a = msolve(M_sup, 1.0, 0.05, 8.0, 400)
fv = sim.run(M_sup, 0.05, snaps=(0.05,))
rc, rfv = fv["snaps"][0.05]
faces = np.linspace(0, 8, 401)
m_fv = np.concatenate(([0.0], np.cumsum(rfv * pi * np.diff(faces ** 2))))
assert np.max(np.abs(m_fv - m_a)) < 0.002 * M_sup, np.max(np.abs(m_fv - m_a))
r_b, m_b = msolve(M_sup, 0.5, 0.05 / 4, 4.0, 400)      # mu = 2 に縮めた初期値
assert np.max(np.abs(m_b - m_a)) < 1e-4 * M_sup
# 境界項つきの円板の恒等式（演習C2）
r_c, m_c = msolve(4 * pi, 1.0, 0.3, 2.5, 200)
s = r_c ** 2
r_d, m_d = msolve(4 * pi, 1.0, 0.301, 2.5, 200)
r_e, m_e = msolve(4 * pi, 1.0, 0.299, 2.5, 200)
m2 = lambda m: s[-1] * m[-1] - np.trapezoid(m, s) if hasattr(np, "trapezoid") else s[-1] * m[-1] - np.trapz(m, s)
dm2 = (m2(m_d) - m2(m_e)) / 0.002
rhoR = (3 * m_c[-1] - 4 * m_c[-2] + m_c[-3]) / (s[-1] - s[-2]) / 2 / pi
want = 4 * 4 * pi * (1 - 4 * pi / (8 * pi)) - 4 * pi * 2.5 ** 2 * rhoR
assert abs(dm2 - want) < 0.02 * abs(want), (dm2, want)

# ---- 数値実験の表の値 ----
sub = sim.run(4 * pi, 0.5)
sup = sim.run(16 * pi, 0.1)
fsub = sim.run(4 * pi, 0.5, N=800, dt=5e-5)
fsup = sim.run(16 * pi, 0.1, N=800, dt=5e-5)
for val, txt, d in [(sub["theory"], 25.133, 3), (sub["slope"], 25.129, 3), (fsub["slope"], 25.132, 3),
                    (sup["theory"], -201.062, 3), (sup["slope"], -200.967, 3), (fsup["slope"], -201.038, 3),
                    (sub["center"][-1] / sub["center"][0], 0.816, 3), (sup["center"][-1] / sup["center"][0], 2.03, 2)]:
    assert round(float(val), d) == txt, (val, txt)
assert round(abs(sub["slope"] / sub["theory"] - 1) * 1e4, 1) == 1.5
assert round(abs(sup["slope"] / sup["theory"] - 1) * 1e4, 1) == 4.7
bad = sim.run(4 * pi, 0.5, R=2.5, N=125)
bm = (bad["bterm"][:-1] + bad["bterm"][1:]).sum() / 2 / (len(bad["bterm"]) - 1)
assert round(float(bad["slope"]), 2) == 9.86 and round(float(bm), 2) == 14.95
assert round(float(bad["slope"] + bm), 2) == 24.81
assert round(float(abs((bad["slope"] + bm) / bad["theory"] - 1) * 100), 1) == 1.3
a3 = sim.run(12 * pi, 0.1)                                   # 演習A3の値（M = 12 pi の数値解）
assert round(float(a3["m2"][0]), 1) == 75.4 and round(float(a3["m2"][-1]), 1) == 67.9
assert abs(4 * 12 * pi * (1 - 12 * pi / (8 * pi)) + 24 * pi) < 1e-9

# ---- T*、例、演習の数値 ----
Tstar = lambda m2, M, chi: 2 * pi * m2 / (M * (chi * M - 8 * pi))
assert abs(Tstar(2 * 16 * pi, 16 * pi, 1) - 0.5) < 1e-12
assert abs(Tstar(8, 8 * pi, 2) - 1 / (4 * pi)) < 1e-12
assert abs(4 * 8 * pi * (1 - 2 * 8 * pi / (8 * pi)) + 32 * pi) < 1e-9
root = 4 * pi + sqrt(16 * pi ** 2 + 150 * pi)
assert round(root, 2) == 37.65 and abs(4 * root - root ** 2 / (2 * pi) + 75) < 1e-9
assert round(root / (8 * pi), 1) == 1.5 and round((67.9 - 75.4) / 0.1, 6) == -75

# ---- 演習C1(2)：円周平均の式から作った c ----
cbar = lambda r: -(8 * pi / chi * r ** 2 / (ell ** 2 + r ** 2)) * np.log(r) / (2 * pi) - quad(lambda a: a * rs(a) * np.log(a), r, np.inf)[0]
for r in (0.3, 1.0, 2.5):
    assert abs((cbar(r + 1e-4) - cbar(r - 1e-4)) / 2e-4 + 4 * r / (chi * (ell ** 2 + r ** 2))) < 1e-5
    direct = -quad(lambda a: rs(a) * a * quad(lambda th: 0.5 * np.log(r * r + a * a - 2 * r * a * np.cos(th)), 0, pi)[0] * 2, 0, np.inf, limit=200)[0] / (2 * pi)
    assert abs(direct - cbar(r)) < 1e-4, (direct, cbar(r))


# ---- (7) 成長率：差分の行列の固有値と照合 ----
def neumann(n, h):
    D = (np.diag(-2 * np.ones(n)) + np.diag(np.ones(n - 1), 1) + np.diag(np.ones(n - 1), -1)) / h ** 2
    D[0, 0] = D[-1, -1] = -1 / h ** 2
    return D


lam = lambda k, cr: k * k * (cr / (1 + k * k) - 1)
for cr, L in ((5.0, 5.0), (1.5, 10.0)):
    n = 400
    D = neumann(n, L / n)
    A = D - cr * D @ np.linalg.solve(np.eye(n) - D, np.eye(n))
    ev = np.sort(eigvals(A).real)[::-1]
    want = np.sort([lam(m * pi / L, cr) for m in range(n)])[::-1]
    assert np.max(np.abs(ev[:6] - want[:6])) < 2e-3 * max(1, abs(want[0]))
for m, (kk, eff, g) in enumerate([(0.628, 3.58, 1.020), (1.257, 1.94, 1.482), (1.885, 1.10, 0.349), (2.513, 0.68, -2.000)], 1):
    k = m * pi / 5
    assert round(k, 3) == kk and round(5 / (1 + k * k), 2) == eff and round(lam(k, 5), 3) == g, (k, 5 / (1 + k * k), lam(k, 5))
assert round(sqrt(5) - 1, 3) == 1.236 and round(sqrt(sqrt(5) - 1), 2) == 1.11
ks = np.linspace(0.01, 3, 300001)
assert abs(ks[np.argmax(lam(ks, 5))] ** 2 - (sqrt(5) - 1)) < 1e-4
assert abs(lam(ks, 5).max() - (sqrt(5) - 1) ** 2) < 1e-8
# 演習A2
assert [m for m in range(1, 20) if lam(m * pi / 10, 1.5) > 0] == [1, 2]
assert round(lam(pi / 10, 1.5), 4) == 0.0360 and round(lam(2 * pi / 10, 1.5), 4) == 0.0298
assert round(10 * sqrt(0.5) / pi, 2) == 2.25 and round(sqrt(1.5) - 1, 3) == 0.225
# 放物・放物型（拡散係数が等しい）
for cr in (0.9, 1.5, 3.0, 6.0):
    for k in (0.3, 1.0, 2.0):
        ev = eigvals(np.array([[-k * k, cr * k * k], [1, -k * k - 1]])).real
        assert (ev.max() > 0) == (cr > 1 + k * k)
# 演習B3：10 r(1-r) > 2
lo, hi = (1 - sqrt(0.2)) / 2, (1 + sqrt(0.2)) / 2
assert round(lo, 3) == 0.276 and round(hi, 3) == 0.724
for r, unstable in ((0.25, False), (0.3, True), (0.7, True), (0.75, False)):
    n = 300
    D = neumann(n, pi / n)
    A = D - 10 * r * (1 - r) * D @ np.linalg.solve(np.eye(n) - D, np.eye(n))
    assert (eigvals(A).real.max() > 1e-6) == unstable
# 演習D1
kstar = sqrt(sqrt(2.5) - 1)
assert round(sqrt(2.5) - 1, 3) == 0.581 and round(kstar, 2) == 0.76 and round(kstar * 20 / pi) == 5


# ---- (6) d >= 3：イェンセンの不等式としきい値、尺度 ----
rng = np.random.default_rng(5)
for d in (3, 4, 5):
    pts = rng.standard_normal((1500, d)) * rng.uniform(0.3, 2) + rng.uniform(-1, 1, d)
    diff = ((pts[:, None, :] - pts[None, :, :]) ** 2).sum(-1)
    off = diff[~np.eye(len(pts), dtype=bool)]
    m2_over_M = (pts ** 2).sum(1).mean()
    assert (off ** (-(d - 2) / 2)).mean() >= (1 / (2 * m2_over_M)) ** ((d - 2) / 2)
    area = 2 * pi ** (d / 2) / __import__("math").gamma(d / 2)
    chi, M = 1.7, 0.4
    g = lambda s: 2 * d * M - chi * M ** 2 / area * (M / (2 * s)) ** ((d - 2) / 2)
    s0 = M / 2 * (chi * M / (2 * d * area)) ** (2 / (d - 2))
    assert abs(g(s0)) < 1e-9 and g(0.9 * s0) < 0 < g(1.1 * s0)
    mu = 2.3
    dens = lambda r, mu: M * mu ** d * (2 * pi) ** (-d / 2) * np.exp(-(mu * r) ** 2 / 2)
    mass = quad(lambda r: dens(r, mu) * area * r ** (d - 1), 0, np.inf)[0]
    second = quad(lambda r: dens(r, mu) * area * r ** (d + 1), 0, np.inf)[0]
    assert abs(mass - M) < 1e-7 and abs(second - M * d / mu ** 2) < 1e-7
    rho_mu = lambda r: mu ** 2 * dens(mu * r, 1.0)
    assert abs(quad(lambda r: rho_mu(r) * area * r ** (d - 1), 0, np.inf)[0] - mu ** (2 - d) * M) < 1e-7
    norm = lambda f: quad(lambda r: f(r) ** (d / 2) * area * r ** (d - 1), 0, np.inf)[0]
    assert abs(norm(rho_mu) / norm(lambda r: dens(r, 1.0)) - 1) < 1e-6


# ---- 1次元：c_x の上界、L2 の上界、体積排除の上下 ----
def run1d(rho0, chi, L, T, dt, vol=False):
    n = len(rho0)
    h = L / n
    rho = rho0.copy()
    ab = np.zeros((3, n))
    ab[1] = 1 + 2 / h ** 2
    ab[1, 0] = ab[1, -1] = 1 + 1 / h ** 2
    ab[0, 1:] = ab[2, :-1] = -1 / h ** 2
    maxcx = 0.0
    y = [np.sum(rho ** 2) * h]
    lo, hi = rho.min(), rho.max()
    for _ in range(int(T / dt)):
        c = solve_banded((1, 1), ab, rho)
        cx = np.diff(c) / h
        maxcx = max(maxcx, np.abs(cx).max())
        a = np.maximum(cx, 0)
        bb = np.minimum(cx, 0)
        if vol:
            flux = chi * (a * rho[:-1] * (1 - rho[1:]) + bb * rho[1:] * (1 - rho[:-1]))
        else:
            flux = chi * (a * rho[:-1] + bb * rho[1:])
        flux -= np.diff(rho) / h
        J = np.concatenate(([0.0], flux, [0.0]))
        rho = rho - dt / h * np.diff(J)
        y.append(np.sum(rho ** 2) * h)
        lo, hi = min(lo, rho.min()), max(hi, rho.max())
    return rho, maxcx, np.array(y), lo, hi


L, n = 2.0, 80
x = (np.arange(n) + 0.5) * L / n
r0 = np.exp(-((x - 0.7) / 0.1) ** 2)
r0 *= 6.0 / (r0.sum() * L / n)
_, maxcx, y, lo, _ = run1d(r0, 2.0, L, 0.5, 5e-5)
M1, chi1 = 6.0, 2.0
a, bq = M1 ** 2 / L, chi1 ** 2 * M1 ** 4 * L
ystar = a + bq / 2 + sqrt(a * bq + bq ** 2 / 4)
assert abs((ystar - a) ** 2 - bq * ystar) < 1e-6 * bq * ystar
assert maxcx <= M1 and y.max() <= max(y[0], ystar) and lo >= -1e-12
spiky = np.zeros(n)
spiky[[0, n // 3]] = (5.0, 7.0)
spiky *= n / L
_, mc, _, _, _ = run1d(spiky, 1.0, L, 1e-5, 1e-5)
assert mc <= spiky.sum() * L / n
rv = np.clip(0.5 + 0.49 * np.cos(3 * pi * x / L), 0, 1)
_, _, _, lo, hi = run1d(rv, 10.0, L, 0.3, 5e-5, vol=True)
assert lo >= -1e-12 and hi <= 1 + 1e-12

# ---- 本文の数値例（d = 3 と 1 次元の上界） ----
g3 = lambda s: 6 * 24 * pi - (24 * pi) ** 2 / (4 * pi) * sqrt(24 * pi / (2 * s))
assert abs(g3(12 * pi)) < 1e-9 and abs(g3(6 * pi) - 144 * pi * (1 - sqrt(2))) < 1e-9
assert abs(6 * pi / abs(g3(6 * pi)) - (sqrt(2) + 1) / 24) < 1e-12 and round((sqrt(2) + 1) / 24, 3) == 0.101
assert 3 * 24 * pi / 4 > 12 * pi and abs(3 * 24 * pi / 4 - 18 * pi) < 1e-9
assert a == 18 and bq == 10368 and round(float(ystar)) == 10404
# 説明用の値：chi * alpha / (D Dc) = 0.05
assert round(160 * pi) == 503 and abs(0.5 * 1 / (1 * 10) * 160 * pi - 8 * pi) < 1e-9
print("check_ch05: all assertions passed")
