"""第6章の本文・例題・解答の式と数値を、本文の式を写すのとは別の方法で確かめる。

方法：弱い形を数値積分する、面の流束をホップ・ラックスの公式（最小化）から計算する、
小さい格子の値の組をすべて調べる（総当たり）、スキームを実際に動かす、有理数で計算する。
許容誤差は各行に書く。不一致なら非0で終わる。乱数は使わない。
"""
import itertools
import math
import platform
import sys
from fractions import Fraction as Fr

import numpy as np
import scipy

bad = []


def ok(name, cond, detail=""):
    if not cond:
        bad.append(name)
    print(("ok  " if cond else "NG  ") + name, detail)


def f(u):
    return 0.5 * u * u


def god(a, b, f=f):
    # 区間の上の最小・最大を細かい点の総当たりで求める（公式の場合分けを使わない）
    s = np.linspace(0, 1, 2001)
    v = f(np.asarray(a)[..., None] + (np.asarray(b) - np.asarray(a))[..., None] * s)
    return np.where(np.asarray(a) <= np.asarray(b), v.min(-1), v.max(-1))


def godB(a, b):  # バーガースの公式（速いもの）
    mn = np.where(a >= 0, f(a), np.where(b <= 0, f(b), 0.0))
    return np.where(a <= b, mn, np.maximum(f(a), f(b)))


def murman(a, b):
    return 0.5 * (f(a) + f(b)) - 0.5 * np.abs((a + b) / 2) * (b - a)


# 1. ゴドゥノフ流束：ホップ・ラックスの公式 w(0,t)=min_y{w0(y)+y^2/2t} の -w_t と一致するか
def w(t, a, b):
    y = np.linspace(-4, 4, 400001)
    w0 = np.where(y < 0, a * y, b * y)
    return np.min(w0 + y * y / (2 * t))


vals = [-1.5, -0.7, -0.2, 0.0, 0.4, 1.0, 1.3]
worst = 0.0
for a, b in itertools.product(vals, vals):
    flux = -(w(1.001, a, b) - w(0.999, a, b)) / 0.002
    worst = max(worst, abs(flux - float(godB(np.float64(a), np.float64(b)))), abs(flux - float(god(a, b))))
ok("godunov flux = Hopf-Lax", worst < 2e-3, f"max diff={worst:.1e}")


# 2. 弱い形の数値積分（左0右1の扇形と段差、左1右0の動かない段差）
def bump(z):
    return np.where(np.abs(z) < 1, (1 - np.minimum(z * z, 1)) ** 3, 0.0)


def weak(u, u0, n=1500):
    x = -2 + 4 * (np.arange(n) + 0.5) / n
    t = 2 * (np.arange(n) + 0.5) / n
    X, T = np.meshgrid(x, t)
    h = 1e-5
    psi = lambda X, T: bump((X - 0.2) / 1.5) * bump((T - 0.3) / 1.4)
    U = u(X, T)
    I = np.sum(U * (psi(X, T + h) - psi(X, T - h)) / (2 * h) + f(U) * (psi(X + h, T) - psi(X - h, T)) / (2 * h))
    return I * (4 / n) * (2 / n) + np.sum(u0(x) * psi(x, 0 * x)) * 4 / n


u01 = lambda x: np.where(x < 0, 0.0, 1.0)
fan = lambda X, T: np.clip(X / T, 0, 1)
shock = lambda X, T: np.where(X < T / 2, 0.0, 1.0)
still = lambda X, T: np.where(X < 0, 1.0, 0.0)
moving = lambda X, T: np.where(X < T / 2, 1.0, 0.0)
u10 = lambda x: np.where(x < 0, 1.0, 0.0)
for name, sol, ini, zero in (("fan", fan, u01, True), ("nonentropy shock", shock, u01, True),
                             ("speed 1/2", moving, u10, True), ("stationary step", still, u10, False)):
    r = weak(sol, ini)
    ok(f"weak form {name}", (abs(r) < 2e-3) == zero, f"residual={r:.2e}")

# 3. 交通：左 0.2、右 1 の跳びの速さと、非保存形で端が動かないこと
Q = lambda p: p * (1 - p)
s = (Q(1.0) - Q(0.2)) / 0.8
ok("traffic speed -0.2", abs(s + 0.2) < 1e-12 and abs(60 * s + 12) < 1e-9)


def traffic_noncons(rl, rr, n=200, steps=300, lam=0.5):
    p = np.where(np.arange(n) < n // 2, rl, rr).astype(float)
    p0 = p.copy()
    for _ in range(steps):
        speed = 1 - 2 * p
        left = np.r_[p[0], p[:-1]]
        right = np.r_[p[1:], p[-1]]
        p = p - lam * np.where(speed > 0, speed * (p - left), speed * (right - p))
    return np.abs(p - p0).max()


ok("traffic noncons stationary", traffic_noncons(0.2, 1.0) == 0.0)
ok("A2 noncons stationary", traffic_noncons(30 / 150, 1.0) == 0.0)

# 4. 単調性の総当たり（3つの凸な流束の関数）
flux_funcs = {"burgers": (f, lambda u: u), "quartic": (lambda u: u**4 / 4 + u * u, lambda u: u**3 + 2 * u),
              "exp": (np.exp, np.exp)}
g = np.linspace(-1, 1, 41)
A, B, C = np.meshgrid(g, g, g, indexing="ij")


def H(F, lam, a, b, c):
    return b - lam * (F(b, c) - F(a, b))


def min_diff(h):
    return min(np.diff(h, axis=k).min() for k in range(3))


for name, (ff, df) in flux_funcs.items():
    Lam = np.abs(df(g)).max()
    gmin = g[np.argmin(ff(g))] if name != "quartic" else 0.0
    if name == "quartic":
        gmin = 0.0
    if name == "exp":
        gmin = -1.0

    def G(a, b, ff=ff, gmin=gmin):
        mn = ff(np.clip(gmin, a, np.maximum(a, b)))
        return np.where(a <= b, mn, np.maximum(ff(a), ff(b)))

    for lam, mono in ((1.0 / Lam, True), (1.15 / Lam, False)):
        LF = lambda a, b, ff=ff, lam=lam: 0.5 * (ff(a) + ff(b)) - (b - a) / (2 * lam)
        for sch, F in (("LF", LF), ("Godunov", G)):
            d = min_diff(H(F, lam, A, B, C))
            ok(f"monotone {sch} {name} lam*Lambda={lam*Lam:.2f}", (d >= -1e-12) == mono, f"min diff={d:.2e}")
ok("Murman not monotone", min_diff(H(murman, 0.5, A, B, C)) < -1e-4)
ok("Murman decreases in a", murman(-0.5, 0.5) > murman(-0.2, 0.5) > murman(0.0, 0.5) - 1e-15)


# 5. 定理（単調）の (a)-(d)：周期5点、値 {-1,-0.4,0,0.5,1} の全ての組
def step(F, lam, u):
    r = np.roll(u, -1, axis=-1)
    Fp = F(u, r)
    return u - lam * (Fp - np.roll(Fp, 1, axis=-1))


U = np.array(list(itertools.product([-1, -0.4, 0, 0.5, 1], repeat=5)), float)
LF1 = lambda a, b: 0.5 * (f(a) + f(b)) - (b - a) / 2
for sch, F in (("LF", LF1), ("Godunov", godB)):
    V = step(F, 1.0, U)
    nb = np.stack([np.roll(U, 1, -1), U, np.roll(U, -1, -1)])
    ok(f"(a) {sch}", np.all(V <= nb.max(0) + 1e-12) and np.all(V >= nb.min(0) - 1e-12))
    idx = np.arange(0, len(U), 7)
    l1 = max(np.max(np.abs(V - V[i]).sum(1) - np.abs(U - U[i]).sum(1)) for i in idx)
    ok(f"(b) L1 contraction {sch}", l1 < 1e-12, f"max excess={l1:.1e}")
    tv = lambda W: np.abs(np.roll(W, -1, -1) - W).sum(-1)
    ok(f"(c) TVD {sch}", np.all(tv(V) <= tv(U) + 1e-12))
    worst = -1.0
    for k in [-1.5, -1, -0.7, -0.2, 0, 0.3, 0.8, 1, 1.4]:
        a, b = U, np.roll(U, -1, -1)
        Qk = F(np.maximum(a, k), np.maximum(b, k)) - F(np.minimum(a, k), np.minimum(b, k))
        worst = max(worst, np.max(np.abs(V - k) - np.abs(U - k) + 1.0 * (Qk - np.roll(Qk, 1, -1))))
    ok(f"(d) discrete entropy {sch}", worst < 1e-12, f"max excess={worst:.1e}")


# 6. ゴドゥノフの定理の周り：1歩の分布の分散と数値拡散
def var(gam):
    m = sum(k * p for k, p in gam.items())
    return sum(k * k * p for k, p in gam.items()) - m * m, m


c = Fr(3, 10)
for name, gam, v in (("upwind", {-1: c, 0: 1 - c}, c * (1 - c)),
                     ("LF", {-1: (1 + c) / 2, 1: (1 - c) / 2}, 1 - c * c),
                     ("LW", {-1: c * (c + 1) / 2, 0: 1 - c * c, 1: c * (c - 1) / 2}, 0)):
    vv, m = var(gam)
    ok(f"variance {name}", vv == v and m == -c, f"var={vv} mean={m}")
ok("LW has a negative weight", min({-1: c * (c + 1) / 2, 1: c * (c - 1) / 2}.values()) < 0)
# 実際に風上を動かして、広がりの分散が n*sigma^2 になる
N, n, cc = 401, 100, 0.3
u = np.zeros(N)
u[100] = 1
for _ in range(n):
    u = (1 - cc) * u + cc * np.roll(u, 1)
x = np.arange(N)
mean = (x * u).sum()
ok("random walk mean/var", abs(mean - 100 - n * cc) < 1e-9 and abs(((x - mean) ** 2 * u).sum() - n * cc * (1 - cc)) < 1e-8)

# 7. 流束制限
phis = {"minmod": lambda r: np.maximum(0, np.minimum(1, r)),
        "vl": lambda r: (r + np.abs(r)) / (1 + np.abs(r)),
        "sb": lambda r: np.maximum.reduce([0 * r, np.minimum(2 * r, 1), np.minimum(r, 2)])}
for beta in (1.25, 1.5, 1.75):
    phis[f"beta{beta}"] = lambda r, b=beta: np.maximum.reduce([0 * r, np.minimum(b * r, 1), np.minimum(r, b)])
vanalbada = lambda r: np.where(r > 0, (r * r + r) / (1 + r * r), 0.0)
phis["van Albada+"] = vanalbada
r = np.linspace(-6, 30, 36001)
for name, p in phis.items():
    v = p(r)
    ok(f"limiter region {name}", np.all(v >= -1e-14) and np.all(v <= np.maximum(0, np.minimum(2, 2 * r)) + 1e-12)
       and abs(float(p(np.array(1.0))) - 1) < 1e-14)
rr = (r * r + r) / (1 + r * r)
ok("B2 raw van Albada violates", rr[(r > -1) & (r < 0)].min() < 0 and rr[r < -1].max() > 0)
rp = r[r > 0.01]
for name in ("minmod", "vl", "sb"):
    ok(f"symmetry {name}", np.allclose(phis[name](rp) / rp, phis[name](1 / rp)))
ok("ordering", np.all(phis["minmod"](r) <= phis["vl"](r) + 1e-12) and np.all(phis["vl"](r) <= phis["sb"](r) + 1e-12))


def lim(u, c, phi):
    d = np.roll(u, -1, -1) - u
    dm = np.roll(d, 1, -1)
    rat = np.where(d == 0, 0.0, dm / np.where(d == 0, 1.0, d))
    F = u + 0.5 * (1 - c) * phi(rat) * d
    return u - c * (F - np.roll(F, 1, -1))


W = np.array(list(itertools.product([0, 0.2, 0.9, 1.0, 2.5], repeat=6)), float)
tv = lambda W: np.abs(np.roll(W, -1, -1) - W).sum(-1)
for name, p in phis.items():
    for c in (0.0, 0.1, 0.5, 0.9, 1.0):
        V = lim(W, c, p)
        lo, hi = np.minimum(W, np.roll(W, 1, -1)), np.maximum(W, np.roll(W, 1, -1))
        ok(f"between {name} c={c}", np.all(V >= lo - 1e-12) and np.all(V <= hi + 1e-12) and np.all(tv(V) <= tv(W) + 1e-12))


# 次数：厳密な解 sin(2 pi (x-at)) の点の値に1歩を当てる
def tau(J, c, phi, j_of, shift):
    dx = 1 / J
    x = shift + np.arange(J) * dx
    u = np.sin(2 * np.pi * x)
    new = lim(u, c, phi)
    return (np.sin(2 * np.pi * (x - c * dx)) - new)[j_of(J)] / (c * dx)


for name in ("minmod", "vl", "sb"):
    p = phis[name]
    c = 0.4
    smooth = [abs(tau(J, c, p, lambda J: J // 10, 0.0)) * J * J for J in (200, 400, 800, 1600)]
    ext = []
    for J in (200, 400, 800, 1600):
        dx = 1 / J
        j = J // 4
        shift = 0.25 + c * dx - j * dx  # x_j = x* + c dx, x* = 0.25 は極大
        ext.append(abs(tau(J, c, p, lambda J: j, shift)) * J)
    bound = (2 * np.pi) ** 2 * min(c, 1 - c) ** 2 / (2 * c)
    ok(f"order smooth {name}", max(smooth) < 40, "tau*J^2=" + " ".join(f"{v:.2f}" for v in smooth))
    ok(f"order extremum {name}", min(ext) >= 0.99 * bound, f"tau*J min={min(ext):.2f} bound={bound:.2f}")

# 8. 移流拡散
J = 12


def adm(r, c, kind):
    cm, cp = (r + c / 2, r - c / 2) if kind == "central" else (r + max(c, 0), r + max(-c, 0))
    cz = 1 - 2 * r - (0 if kind == "central" else abs(c))
    M = np.zeros((J, J))
    for j in range(J):
        M[j, (j - 1) % J], M[j, j], M[j, (j + 1) % J] = cm, cz, cp
    return M


for r in (0.04, 0.1, 0.3, 0.5, 0.52):
    for c in (-0.8, -0.2, 0.0, 0.2, 0.6, 0.8):
        cond = {"central": abs(c) / 2 <= r + 1e-12 and r <= 0.5, "upwind": 2 * r + abs(c) <= 1 + 1e-12}
        for kind in cond:
            ok(f"nonneg {kind} r={r} c={c}", bool(adm(r, c, kind).min() >= -1e-12) == cond[kind])
d = [Fr(0)] * 3
r, c = Fr(1, 25), Fr(1, 5)
vals = [r - c / 2, 1 - 2 * r, r + c / 2]
ok("negative example", vals == [Fr(-3, 50), Fr(23, 25), Fr(7, 50)] and sum(vals) == 1)
clip = [max(v, 0) for v in vals]
clip = [v / sum(clip) for v in clip]
cent = -clip[0] + clip[2]
ok("clipping", abs(float(clip[1]) - 0.868) < 5e-4 and abs(float(clip[2]) - 0.132) < 5e-4 and abs(float(cent) - 0.132) < 5e-4
   and -vals[0] + vals[2] == c)

# 9. 演習の数値
cv = [Fr(4), Fr(4), Fr(1), Fr(0)]
lv = Fr(1, 5) * Fr(1, 4) / Fr(1, 10)
left = [Fr(4)] + cv[:-1]
new = [u - lv * (u - l) for u, l in zip(cv, left)]
change = Fr(1, 10) * (sum(new) - sum(cv))
ok("A1", new == [4, 4, Fr(5, 2), Fr(1, 2)] and change == Fr(1, 5) == (Fr(1, 5) * 4 - Fr(1, 5) * cv[-1]) * Fr(1, 4))
Qt = lambda p: 60 * p * (1 - Fr(p, 150))
ok("A2", (Qt(150) - Qt(30)) / 120 == -12 and 60 * (1 - Fr(60, 150)) == 36 and 60 * (1 - Fr(300, 150)) == -60)
for trip, rv, expect in (((1.0, 1.2, 2.0), 0.25, (0.25, 0.4, 0.5)), ((1.0, 1.8, 2.0), 4.0, (1, 1.6, 2)),
                         ((1.0, 2.0, 1.5), -2.0, (0, 0, 0))):
    q = (trip[1] - trip[0]) / (trip[2] - trip[1])
    got = [float(phis[k](np.array(q))) for k in ("minmod", "vl", "sb")]
    ok(f"A3 {trip}", abs(q - rv) < 1e-12 and np.allclose(got, expect), str(got))
LFh = lambda a, b: 0.5 * (f(a) + f(b)) - (b - a) / (2 * 0.5)
for (a, b), exp in (((-0.5, 1.0), (0.0, -1.1875, 0.125)), ((1.0, -0.5), (0.5, 1.8125, 0.5))):
    got = (float(god(a, b)), LFh(a, b), float(murman(a, b)))
    ok(f"B1 {(a, b)}", np.allclose(got, exp, atol=1e-6), str(got))
# B3：係数の総当たりで境目を探す
dts = np.linspace(0.001, 1.0, 1000)
up = [t for t in dts if adm(0.4 * t, 2 * t, "upwind").min() >= -1e-12]
ok("B3 upwind bound", abs(max(up) - 0.357) < 1.1e-3, f"{max(up):.3f}")
ok("B3 central none", all(adm(0.4 * t, 2 * t, "central").min() < 0 for t in dts))
cen = [t for t in dts if adm(2.5 * t, 5 * t, "central").min() >= -1e-12]
ok("B3 central dx=0.02", abs(max(cen) - 0.2) < 1.1e-3, f"{max(cen):.3f}")
EO = lambda a, b: 0.5 * np.maximum(a, 0) ** 2 + 0.5 * np.minimum(b, 0) ** 2
ok("B4 monotone", min_diff(H(EO, 1.0, A, B, C)) >= -1e-12)
G2 = godB(A[:, :, 0], B[:, :, 0])
diff = EO(A[:, :, 0], B[:, :, 0]) - G2
ok("B4 differs only a>0>b", np.all((np.abs(diff) > 1e-12) == ((A[:, :, 0] > 0) & (B[:, :, 0] < 0))) and diff.min() >= -1e-12)
# C1：実際に動かして時間方向の評価
x = (np.arange(400) + 0.5) / 400
u = np.where(x < 0.3, 1.0, np.where(x < 0.6, -0.5, np.sin(6 * x)))
hist = [u]
for _ in range(100):
    hist.append(step(godB, 0.8, hist[-1]))
TV0 = np.abs(np.roll(u, -1) - u).sum()
dx, dt = 1 / 400, 0.8 / 400
worst = max(dx * np.abs(hist[n] - hist[m]).sum() - 2 * 1.0 * TV0 * (n - m) * dt for n in range(0, 101, 5) for m in range(0, n, 5))
ok("C1 time estimate", worst <= 1e-12, f"max excess={worst:.2e}")
# C2(2)
for c in (0.1, 0.5, 0.9):
    u = np.r_[np.ones(20), np.zeros(20)]
    p, m = np.r_[u[1:], u[-1]], np.r_[u[0], u[:-1]]
    v = u - c / 2 * (p - m) + c * c / 2 * (p - 2 * u + m)
    ok(f"C2 LW TV c={c}", abs(np.abs(np.diff(v)).sum() - (1 + c * (1 - c))) < 1e-12)
# C3
Q0 = lambda a, b: murman(max(a, 0), max(b, 0)) - murman(min(a, 0), min(b, 0))
ok("C3 Q", Q0(-1, 1) == 0 and Q0(-1, -1) == -0.5 and Q0(1, 1) == 0.5)
u = np.r_[-np.ones(5), np.ones(5)]
Fm = godB(u[:-1], u[1:])
v = u[1:-1] - 0.8 * (Fm[1:] - Fm[:-1])
ok("C3 Godunov step", abs(v[3] - (-1 + 0.4)) < 1e-12 and abs(v[4] - (1 - 0.4)) < 1e-12)

# 演習 A4：3つの3点スキームの係数の符号とモーメント、LW の1歩
c = Fr(1, 2)
for name, gam, mono, second in (("upwind", (c, 1 - c, Fr(0)), True, False),
                                ("LF", ((1 + c) / 2, Fr(0), (1 - c) / 2), True, False),
                                ("LW", (c * (1 + c) / 2, 1 - c * c, c * (c - 1) / 2), False, True)):
    mom = [sum(k**p * g for k, g in zip((-1, 0, 1), gam)) for p in (0, 1, 2)]
    ok(f"A4 {name}", (min(gam) >= 0) == mono and (mom == [1, -c, c * c]) == second, str(mom))
s0 = [Fr(0)] * 4 + [Fr(1)] * 4
g = (c * (1 + c) / 2, 1 - c * c, c * (c - 1) / 2)
s1 = [g[0] * s0[i - 1] + g[1] * s0[i] + g[2] * s0[i + 1] for i in range(1, 7)]
ok("A4 step", s1 == [0, 0, Fr(-1, 8), Fr(5, 8), 1, 1], str(s1))

# 演習 B1(2)：lambda>1 ではゴドゥノフ流束も単調でない
for lam in (1.05, 1.5, 3.0):
    hv_ = [u - lam * (float(god(u, 1.0)) - float(god(0.0, u))) for u in (1 / lam, 1.0)]
    ok(f"B1 Godunov not monotone lam={lam}", hv_[1] < hv_[0], str(hv_))

# 演習 B5：LF で段差の位置を実際に測る
dx, lam = 1 / 400, 0.5
x = -1 + (np.arange(1200) + 0.5) * dx
u = np.where(x < 0, 1.5, -0.5)
for _ in range(800):
    w_ = np.r_[1.5, u, -0.5]
    F = LFh(w_[:-1], w_[1:])
    u = u - lam * (F[1:] - F[:-1])
i = int(np.argmax(u <= 0.5))
X = x[i - 1] + (u[i - 1] - 0.5) / (u[i - 1] - u[i]) * dx
ok("B5 speed", abs(X - 0.5) < 2 * dx and u.max() <= 1.5 + 1e-12 and u.min() >= -0.5 - 1e-12, f"X={X:.5f}")

# 6.7節：直線の再構成の流束（傾き Delta/dx）の差は LW の式と一致
rng_u = [Fr(v) for v in (3, 1, 4, 1, 5, 9, 2, 6)]
cc = Fr(2, 7)
n_ = len(rng_u)
F = [rng_u[j] + (1 - cc) / 2 * (rng_u[(j + 1) % n_] - rng_u[j]) for j in range(n_)]
a1 = [rng_u[j] - cc * (F[j] - F[j - 1]) for j in range(n_)]
a2 = [rng_u[j] - cc / 2 * (rng_u[(j + 1) % n_] - rng_u[j - 1])
      + cc * cc / 2 * (rng_u[(j + 1) % n_] - 2 * rng_u[j] + rng_u[j - 1]) for j in range(n_)]
ok("reconstruction = LW", a1 == a2)

# 演習 D1：厳密解の中間の状態（扇形と衝撃波）を二分法で解く
gr = 9.8
gap = lambda h: 2 * (math.sqrt(2 * gr) - math.sqrt(gr * h)) - (h - 1) * math.sqrt(gr * (h + 1) / (2 * h))
lo, hi = 1.0, 2.0
for _ in range(80):
    mid = (lo + hi) / 2
    lo, hi = (mid, hi) if gap(mid) > 0 else (lo, mid)
hm = lo
vm = 2 * (math.sqrt(2 * gr) - math.sqrt(gr * hm))
ss = hm * vm / (hm - 1)
ok("D1 middle state", abs(hm - 1.4538) < 1e-4 and abs(hm * vm - 1.8975) < 1e-4 and abs(2 * hm * vm - 3.80) < 6e-3
   and abs(ss * (1 - hm) - (0 - hm * vm)) < 1e-12 and abs(ss * (0 - hm * vm) - (0.5 * gr - hm * vm**2 - 0.5 * gr * hm**2)) < 1e-9
   and vm < math.sqrt(gr * hm) and max(ss, math.sqrt(2 * gr)) < 10, f"h={hm:.4f} hv={hm*vm:.4f} s={ss:.4f}")

print("python", platform.python_version(), "numpy", np.__version__, "scipy", scipy.__version__)
print("NG:", bad if bad else "なし")
sys.exit(1 if bad else 0)
