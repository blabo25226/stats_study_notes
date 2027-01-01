"""第5章の本文・例題・解答の式と数値を、別の方法で確かめる。不一致なら非0で終了。"""
import numpy as np
import sympy as sp
from scipy.integrate import quad, solve_ivp
from scipy.optimize import brentq

n_checked = 0


def ok(name, cond):
    global n_checked
    assert cond, name
    n_checked += 1


def ode(f, y0, t1, **kw):
    return solve_ivp(f, (0, t1), y0, method="DOP853", rtol=1e-12, atol=1e-13, **kw)


# --- 二体問題：元の4自由度の運動を解き、相対運動の角運動量と分解を確かめる ---
m1, m2, k = 2.0, 0.7, 1.3
mu, M = m1 * m2 / (m1 + m2), m1 + m2
U = lambda r: k * r**4


def two(t, y):
    r1, r2, v1, v2 = y[:2], y[2:4], y[4:6], y[6:8]
    d = r1 - r2
    r = np.linalg.norm(d)
    F = -4 * k * r**2 * d
    return np.concatenate([v1, v2, F / m1, -F / m2])


y0 = np.array([1.0, 0.2, -0.3, 0.1, 0.1, 0.9, 0.4, -0.2])
s = ode(two, y0, 6.0)
Y = s.y
rel, vrel = Y[:2] - Y[2:4], Y[4:6] - Y[6:8]
ell = mu * (rel[0] * vrel[1] - rel[1] * vrel[0])
ok("ell const", np.ptp(ell) < 1e-9)
ok("P const", np.ptp(m1 * Y[4:6] + m2 * Y[6:8], axis=1).max() < 1e-9)
K = 0.5 * m1 * (Y[4:6] ** 2).sum(0) + 0.5 * m2 * (Y[6:8] ** 2).sum(0)
V = (m1 * Y[4:6] + m2 * Y[6:8]) / M
ok("K split", np.allclose(K, 0.5 * M * (V**2).sum(0) + 0.5 * mu * (vrel**2).sum(0)))

# 正しい動径の式は実際の r(t) に合い、L に代入した式は合わない
r0 = np.hypot(*rel[:, 0])
rd0 = rel[:, 0] @ vrel[:, 0] / r0
for sign, good in ((1, True), (-1, False)):
    s2 = ode(lambda t, z: [z[1], -4 * k * z[0] ** 3 / mu + sign * ell[0] ** 2 / (mu**2 * z[0] ** 3)],
             [r0, rd0], 1.0, dense_output=True)
    sref = ode(two, y0, 1.0, dense_output=True)
    t = np.linspace(0, min(1.0, s2.t[-1]), 50)
    yy = sref.sol(t)
    err = np.max(np.abs(s2.sol(t)[0] - np.hypot(yy[0] - yy[2], yy[1] - yy[3])))
    ok(f"radial sign {sign}", (err < 1e-8) if good else (err > 1e-2))


# --- 近点の角を、直交座標の運動方程式の解から測る（mu=1） ---
def apsidal(force_over_r, y0, ell):
    """y0 は遠点または近点。極座標の角を同時に積分し、次の同じ種類の点まで。"""
    def f(t, y):
        x, z, vx, vz, ph = y
        r = np.hypot(x, z)
        a = force_over_r(r)
        return [vx, vz, a * x, a * z, ell / r**2]
    ev = lambda t, y: y[0] * y[2] + y[1] * y[3]
    ev.direction = 1
    s = ode(f, y0, 200.0, events=ev)
    for t, y in zip(s.t_events[0], s.y_events[0]):
        if t > 1e-3:
            return y[4]
    raise AssertionError("no apse")


# 反例・演習C1：U=-κ/r+β/r^2
for kap, beta, ell_ in ((1.0, 0.5, 1.0), (1.0, 0.01, 1.0), (1.0, 1.5, 1.0), (1.0, -0.2, 1.0)):
    rp = 0.7 * (ell_**2 + 2 * beta) / kap  # 近点の候補（静かに出発）
    got = apsidal(lambda r: -kap / r**3 + 2 * beta / r**4, [rp, 0, 0, ell_ / rp, 0], ell_)
    ok(f"precession beta={beta}", abs(got - 2 * np.pi / np.sqrt(1 + 2 * beta / ell_**2)) < 1e-8)
x = 0.01
exact = 2 * np.pi * (1 / np.sqrt(1 + 2 * x) - 1)
ok("C1 numbers", abs(exact + 0.06190) < 5e-6 and abs(2 * np.pi * x - 0.06283) < 5e-6)
ok("C1 diff", abs(abs(exact + 2 * np.pi * x) - 9.3e-4) < 2e-5)
xs = np.linspace(-0.1, 0.1, 2001)
xs = xs[np.abs(xs) > 1e-4]
ok("C1 bound", np.max(np.abs(2 * np.pi * (1 / np.sqrt(1 + 2 * xs) - 1 + xs)) / xs**2) < 16.5)
ok("C1 4pi/3", abs(2 * np.pi / np.sqrt(1 + 2 * 5 / 8) - 4 * np.pi / 3) < 1e-14)

# 円の近くの角：直交座標の解で（冪の力と対数、A1, B1）
for force, lim, ell_ in ((lambda r: -4 * r**2, 2 * np.pi / np.sqrt(6), 2.0),
                         (lambda r: -1 / r**2, 2 * np.pi / np.sqrt(2), 1.0),
                         (lambda r: -0.5 * r ** -2.5, 2 * np.pi / np.sqrt(1.5), 1.0)):
    rc = brentq(lambda r: -force(r) * r * r**3 - ell_**2, 1e-3, 50)
    got = apsidal(force, [rc * 0.9995, 0, 0, ell_ / (rc * 0.9995), 0], ell_)
    ok("near circle", abs(got - lim) < 2e-3)
mu_, kap, ell_ = 1.7, 2.3, 0.9
r0 = (ell_**2 / (4 * mu_ * kap)) ** (1 / 6)
ok("A1 r0", abs(4 * kap * r0**3 - ell_**2 / (mu_ * r0**3)) < 1e-12)

# 落下（a>2）：有限時間で r が小さくなる
a = 3.0
Ue = lambda r: 0.5 / r**2 - 1 / r**a
top = max(Ue(r) for r in np.linspace(0.5, 10, 100000))
ev = lambda t, y: y[0] - 0.05
ev.terminal = True
s = ode(lambda t, y: [y[1], 1 / y[0] ** 3 - a / y[0] ** (a + 1)],
        [3.0, -np.sqrt(2 * (top + 0.1 - Ue(3.0)))], 100.0, events=ev)
ok("fall", len(s.t_events[0]) == 1)

# 大エネルギーの弦の不等式
for al in (0.3, 1.0, 4.0):
    lam = 1e-4
    g = lambda y: (1 - y * y) - lam * (y ** -al - 1)
    y1 = brentq(g, 1e-40, 0.5)
    yy = np.linspace(y1, 0.5, 5000)[1:]
    ok("chord low", np.all(g(yy) >= yy - y1))
    yy = np.linspace(0.5, 1, 5000)
    ok("chord high", np.all(g(yy) >= 1 - yy - 1e-15))

# a の場合の端の評価と極限の積分
for a in (0.4, 1.0, 1.6):
    val = 2 * quad(lambda t: 2 / (2 - a) / np.sqrt(1 - t * t) * 1.0, 0, 1)[0]
    ust = (2 / a) ** (1 / (2 - a))
    # u = ust*sin(s)^(2/(2-a)) で特異点を消して、元の u の積分を別に数値で出す
    q = 2 / (2 - a)
    f = lambda s: ust * q * np.sin(s) ** (q - 1) * np.cos(s) / np.sqrt(
        2 * ((ust * np.sin(s) ** q) ** a / a - (ust * np.sin(s) ** q) ** 2 / 2))
    num = 2 * quad(f, 1e-12, np.pi / 2 - 1e-9, limit=200)[0]
    ok(f"limit integral a={a}", abs(num - 2 * np.pi / (2 - a)) < 1e-5 and abs(val - 2 * np.pi / (2 - a)) < 1e-9)


# --- 散乱：直交座標で解いた曲がる角と比べる ---
def deflect_xy(force, b, v=1.0, L=400.0):
    """mu=1。x=-L から出て、原点からの距離が L になるまで。force(r) は外向きの力。"""
    def f(t, y):
        x, z, vx, vz = y
        r = np.hypot(x, z)
        F = force(r) / r
        return [vx, vz, F * x, F * z]
    ev = lambda t, y: np.hypot(y[0], y[1]) - L
    ev.terminal = True
    ev.direction = 1
    s = ode(f, [-L, b, v, 0], 10 * L / v, events=ev)
    vx, vz = s.y_events[0][0][2:]
    return np.arctan2(vz, vx)


def theta_formula(U, b, E):
    """φ∞ = ∫0^{sm} ds/√(1-s²-w(s)) を σ の形で積分。"""
    w = lambda s: U(b / s) / E if s > 0 else 0.0
    sm = brentq(lambda s: 1 - s * s - w(s), 1e-9, 3)
    f = lambda t: sm * np.cos(t) / np.sqrt(1 - (sm * np.sin(t)) ** 2 - w(sm * np.sin(t)))
    return np.pi - 2 * quad(f, 0, np.pi / 2 - 1e-7, limit=400)[0] - 0.0


# 定理の1次式：ガウス型と遮蔽型。誤差が ε の2乗で減る
b, E = 1.2, 0.5
for U, dU in ((lambda r: np.exp(-r * r), lambda r: -2 * r * np.exp(-r * r)),
              (lambda r: np.exp(-r) / r, lambda r: -np.exp(-r) * (1 / r + 1 / r**2))):
    th1 = -b / E * quad(lambda t: dU(b * np.cosh(t)), 0, 30)[0]
    errs = []
    for eps in (0.04, 0.02, 0.01):
        got = deflect_xy(lambda r: -eps * dU(r), b, L=60.0)
        errs.append(abs(got - eps * th1))
        ok("theta positive", got > 0)
    ok("second order", 3.3 < errs[0] / errs[1] < 4.7 and 3.5 < errs[1] / errs[2] < 4.5)
    # 全断面積の命題(2)：遠い b でも θ>0
    ok("yukawa far", theta_formula(lambda r: 0.1 * U(r), 8.0, E) > 0)

# 系：C_n
for n, Cn in ((1, 1.0), (2, np.pi / 2), (3, 2.0)):
    I = quad(lambda t: np.sin(t) ** n, 0, np.pi / 2)[0]
    ok("C_n", abs(n * I - Cn) < 1e-10)
    lam = 0.01
    got = deflect_xy(lambda r: n * lam / r ** (n + 1), 1.0, v=np.sqrt(2.0), L=3000.0)  # E=1, b=1
    ok("Cn orbit", abs(got / (Cn * lam) - 1) < 0.02)
# A2：κ/r^2 の正確な角
for lam in (0.3, 2.0):
    got = deflect_xy(lambda r: 2 * lam / r**3, 1.0, v=np.sqrt(2.0), L=4000.0)
    ok("A2", abs(got - np.pi * (1 - 1 / np.sqrt(1 + lam))) < 1e-3)
# 前方の式：F の逆関数を数値微分して dσ/dΩ
for n, Cn in ((2, np.pi / 2), (3, 2.0)):
    th_of_b = lambda bb: theta_formula(lambda r: 1 / r**n, bb, 1.0)
    th = 0.01
    bth = brentq(lambda bb: th_of_b(bb) - th, 2, 200)
    h = 1e-3 * bth
    slope = (th_of_b(bth + h) - th_of_b(bth - h)) / (2 * h)
    ds = bth / np.sin(th) / abs(slope)
    ok("forward", abs(ds / (Cn ** (2 / n) / n * th ** (-2 - 2 / n)) - 1) < 0.03)

# 剛体球と運動量輸送
R0 = 1.4
ok("sphere total", abs(quad(lambda t: 2 * np.pi * np.sin(t) * R0**2 / 4, 0, np.pi)[0] - np.pi * R0**2) < 1e-10)
kap, E, bm = 1.0, 0.8, 7.0
num = 2 * np.pi * quad(lambda b: (1 - np.cos(deflect_xy(lambda r: kap / r**2, b, v=np.sqrt(2 * E), L=20000.0))) * b,
                       0.05, bm, epsabs=1e-6, limit=30)[0]
c = kap / (2 * E)
head = 2 * np.pi * c * c * np.log(1 + 0.05**2 / c**2)
closed = 2 * np.pi * c * c * np.log(1 + (bm / c) ** 2)
ok("transport", abs(num + head - closed) < 5e-3 * closed)

# --- 実験室系：2体の衝突を運動方程式で解く ---
for m1_, m2_ in ((4.0, 1.0), (1.0, 1.0), (1.0, 3.0)):
    def col(t, y):
        d = y[:2] - y[2:4]
        F = 0.3 * d * np.exp(-d @ d) * 2
        return np.concatenate([y[4:6], y[6:8], F / m1_, -F / m2_])
    for bb in (0.2, 0.7, 1.5):
        s = ode(col, np.array([-40, bb, 0, 0, 1, 0, 0, 0.0]), 70.0)
        v1, v2 = s.y[4:6, -1], s.y[6:8, -1]
        vcm = np.array([m1_ / (m1_ + m2_), 0])
        th = np.arctan2(*(v1 - vcm)[::-1])
        lab = np.arctan2(v1[1], v1[0])
        ok("lab formula", abs(lab - np.arctan2(np.sin(th), np.cos(th) + m1_ / m2_)) < 1e-8)
        if m1_ > m2_:
            ok("lab max", np.sin(abs(lab)) <= m2_ / m1_ + 1e-12)
        if m1_ == m2_:
            ok("half", abs(lab - th / 2) < 1e-8)

# --- 実験の節と演習B2の数値（SI の定数から作り直す） ---
qe, eps0 = 1.602176634e-19, 8.8541878128e-12
unit = qe**2 / (4 * np.pi * eps0)
ok("coulomb unit", abs(unit / 2.31e-28 - 1) < 3e-3)
MeV = qe * 1e6
kap = 2 * 79 * unit
ok("kappa", abs(kap / 3.65e-26 - 1) < 3e-3)
ok("closest 5MeV", abs(kap / (5 * MeV) / 4.6e-14 - 1) < 0.012)
ok("23MeV", abs(kap / 1e-14 / MeV - 23) < 0.5)
b90 = 3.65e-26 / (2 * 8.0e-13)
frac = 5.9e28 * 4.0e-7 * np.pi * b90**2
ok("B2", abs(b90 / 2.28e-14 - 1) < 3e-3 and abs(frac / 3.9e-5 - 1) < 0.012 and abs(1 / frac / 2.6e4 - 1) < 0.03)
ok("A3", abs(np.degrees(np.arcsin(0.25)) - 14.48) < 0.01)

# --- 追加の演習と、直した箇所 ---
u = (np.array([1 - np.sqrt(0.5), 1 + np.sqrt(0.5)]))
ok("fig turning", np.allclose(2.4 * (u**2 / 2 - u), -0.6) and np.allclose(1 / u[::-1], [0.586, 3.414], atol=1e-3))
ok("A4", abs(quad(lambda t: (1 - np.cos(t)) * R0**2 / 4 * 2 * np.pi * np.sin(t), 0, np.pi)[0] - np.pi * R0**2) < 1e-10)
ok("B3", 2 * np.pi / np.sqrt(6) < 5 * np.pi / 6 < np.pi)


def Phi_of(Wf, e):
    u1 = brentq(lambda v: Wf(v) - e, 1e-3, 1.0, xtol=1e-15, rtol=1e-15)
    u2 = brentq(lambda v: Wf(v) - e, 1.0, 1e3, xtol=1e-15, rtol=1e-15)
    m, h = (u1 + u2) / 2, (u2 - u1) / 2
    return quad(lambda t: 2 * h * np.sin(t) / np.sqrt(2 * (e - Wf(m - h * np.cos(t)))), 0, np.pi,
                limit=200, epsabs=1e-12)[0]


e53 = brentq(lambda e: Phi_of(lambda v: v**-4 / 4 + v**2 / 2, e) - 5 * np.pi / 6, 0.76, 50)
ok("B3 energy", e53 > 0.75)
kap_, E_ = 1.7, 0.6
bc = (4 * kap_ / E_) ** 0.25
for fac, falls in ((0.98, True), (1.02, False)):
    top = (E_ * (fac * bc) ** 2) ** 2 / (4 * kap_)
    ok("B4", (E_ > top) == falls)
ok("B4 sigma", abs(np.pi * bc**2 - 2 * np.pi * np.sqrt(kap_ / E_)) < 1e-12)
ok("B5", abs(quad(lambda t: R0**2 * np.cos(t) * 2 * np.pi * np.sin(t), 0, np.pi / 2)[0] - np.pi * R0**2) < 1e-10)
for x_ in (0.05, 0.5, 1.2):  # C2：lambda0=1
    ell2 = x_ * (1 + x_) * np.exp(-x_)
    beta_ = np.sqrt((1 + x_ - x_**2) / (1 + x_))
    rp = x_ * 0.9995
    got = apsidal(lambda r: -np.exp(-r) * (1 + r) / r**3, [rp, 0, 0, np.sqrt(ell2) / rp, 0], np.sqrt(ell2))
    ok(f"C2 near circle {x_}", abs(got - 2 * np.pi / beta_) < 3e-3)
x_ = 0.02
ok("C2 small x", abs((2 * np.pi / np.sqrt(1 - x_**2 / (1 + x_)) - 2 * np.pi) / (np.pi * x_**2) - 1) < 0.03)
for al in (1.0, 4.0, -0.5, -1.5):  # D1：負は a=-al
    if al > 0:
        Wf = lambda v, al=al: v**-al / al + v**2 / 2
        W2, num_ = al + 2, 2 * (al + 1) * (al + 2) ** 2 * (al - 2)
    else:
        a_ = -al
        Wf = lambda v, a_=a_: -(v**a_) / a_ + v**2 / 2
        W2, num_ = 2 - a_, 2 * (a_ - 1) * (a_ + 2) * (2 - a_) ** 2
    de = 2e-3 * W2
    got = (Phi_of(Wf, Wf(1.0) + de) * np.sqrt(W2) / (2 * np.pi) - 1) / de
    ok(f"D1 slope {al}", abs(got / (num_ / (24 * W2**3)) - 1) < 0.03)
# 系：c と lambda の対応と、F の単調性
for n in (0.5, 1.0, 3.0, 6.0):
    cs = np.linspace(0, 50, 400)
    ok("lambda monotone", np.all(np.diff(cs * (1 + cs) ** (n / 2 - 1)) > 0))
    sig = np.linspace(0, 0.999, 500)
    ok("sigma bound", np.all(1 - sig**n <= max(1, n / 2) * (1 - sig**2) + 1e-15))
print(f"OK: {n_checked} checks")
