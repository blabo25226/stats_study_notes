"""第10章の数値・恒等式・反例の決定的な検算。不一致があれば非0で終了する。

本文の式をそのまま計算し直すだけでなく、差分法、数値積分、総当たり、固有値の直接計算で同じ値が出ることを確かめる。
図の座標（共通の接線と f''=0 の点）は原稿から読み取って照合する。
"""
import math
import pathlib
import re
import sys

import numpy as np
from scipy.integrate import quad
from scipy.linalg import solve_banded
from scipy.optimize import brentq, minimize, minimize_scalar
from scipy.special import erf, gammaln

PARTS = pathlib.Path(__file__).resolve().parent.parent / "parts"
TEX = (PARTS / "ch10.tex").read_text(encoding="utf-8")
ok = True
n_checks = 0


def check(name, cond):
    global ok, n_checks
    n_checks += 1
    if not cond:
        ok = False
        print("FAIL", name)


def close(name, a, b, rtol=1e-3, atol=0.0):
    check(f"{name}: {a} vs {b}", abs(a - b) <= max(rtol * abs(b), atol))


# ---- 定常の勾配（差分法で境界値問題を解いて公式と比べる） ----
D, dp, j = 4.0, 4e-4, 2.0
lam = math.sqrt(D / dp)
for L, right in ((500.0, "noflux"), (150.0, "noflux"), (300.0, "absorb")):
    n = 4000
    h = L / n
    x = np.linspace(0, L, n + 1)
    main = np.full(n + 1, -2 * D / h**2 - dp)
    up = np.full(n + 1, D / h**2)
    lo = np.full(n + 1, D / h**2)
    rhs = np.zeros(n + 1)
    # 左端: -D c'(0)=j を鏡像点で離散化
    up[1] = 2 * D / h**2
    rhs[0] = -2 * j / h
    if right == "noflux":
        lo[n - 1] = 2 * D / h**2
    else:
        main[n] = 1.0
        lo[n - 1] = 0.0
    ab = np.zeros((3, n + 1))
    ab[0, 1:] = up[1:]
    ab[1] = main
    ab[2, :-1] = lo[:-1]
    c = solve_banded((1, 1), ab, rhs)
    c0 = j * lam / D
    exact = c0 * (np.cosh((L - x) / lam) / math.sinh(L / lam) if right == "noflux" else np.sinh((L - x) / lam) / math.cosh(L / lam))
    check(f"steady {right} L={L}", np.max(np.abs(c - exact)) < 1e-3 * c0)
close("c0", j / math.sqrt(D * dp), 50.0)
close("A1 value", 50 * math.exp(-2.5), 4.1, 0.01)
r = (math.cosh((5 - 2.5)) / math.sinh(5)) / math.exp(-2.5)
close("ratio formula", r, (1 + math.exp(-5)) / (1 - math.exp(-10)))
close("ratio mid L=5", r, 1.007, 1e-3)


# ---- 死ぬ場所の分布と立ち上がりの時間（数値積分） ----
def K2(x, s):
    return math.exp(-x * x / (4 * D * s)) / math.sqrt(math.pi * D * s)


def moment(x, k, upper=None):
    # s=u^2 と置き換えて原点の特異性をなくす
    def g(u):
        s = u * u
        if s == 0.0:
            return 2.0 / math.sqrt(math.pi * D) if (x == 0 and k == 0) else 0.0
        return 2 * u * s**k * math.exp(-dp * s) * K2(x, s)

    top = math.sqrt(60.0 / dp) if upper is None else math.sqrt(upper)
    return quad(g, 0, top, limit=400, epsabs=0, epsrel=1e-11)[0]


for x in (0.0, 50.0, 200.0, 400.0):
    I0 = moment(x, 0)
    close(f"I({x})", I0, math.exp(-x / lam) / math.sqrt(D * dp), 1e-6)
    m1 = moment(x, 1) / I0
    m2 = moment(x, 2) / I0
    close(f"age mean {x}", m1, (1 + x / lam) / (2 * dp), 1e-5)
    close(f"age var {x}", m2 - m1 * m1, (2 + x / lam) / (4 * dp * dp), 1e-5)
for t in (500.0, 3000.0):
    F0 = quad(lambda u: 2 * u * math.exp(-dp * u * u) / math.sqrt(math.pi * D * u * u), 0, math.sqrt(t))[0] * math.sqrt(D * dp)
    close("F(0,t)=erf", F0, erf(math.sqrt(dp * t)), 1e-8)
    Fs = [quad(lambda s: math.exp(-dp * s) * K2(x, s) if s > 0 else 0.0, 0, t, limit=400)[0] / (math.exp(-x / lam) / math.sqrt(D * dp))
          for x in (0.0, 50.0, 100.0, 300.0)]
    check("F decreasing in x", all(a >= b for a, b in zip(Fs, Fs[1:])))
# 時間依存の解を Crank-Nicolson で解いて比べる
L, n, dt = 1500.0, 1500, 5.0
h = L / n
u = np.zeros(n + 1)
A = np.zeros((3, n + 1))
al = D * dt / (2 * h * h)
A[1] = 1 + 2 * al + dp * dt / 2
A[0, 1:] = -al
A[2, :-1] = -al
A[0, 1] = -2 * al
A[2, n - 1] = -2 * al
for step in range(600):
    lap = np.empty_like(u)
    lap[1:-1] = u[2:] - 2 * u[1:-1] + u[:-2]
    lap[0] = 2 * (u[1] - u[0])
    lap[-1] = 2 * (u[-2] - u[-1])
    rhs = u + al * lap - dp * dt / 2 * u
    rhs[0] += 2 * j * dt / h
    u = solve_banded((1, 1), A, rhs)
t = 600 * dt
for x in (100, 200):
    exact = j * quad(lambda s: math.exp(-dp * s) * K2(x, s) if s > 0 else 0.0, 0, t, limit=400)[0]
    close(f"CN vs integral {x}", u[int(x / h)], exact, 2e-3)
# 例題10.1
for Dv, want_s in ((0.3, 50000.0), (7.0, 2142.9)):
    d_p = Dv / 100.0**2
    close("reidai time", (1 + 2) / (2 * d_p), want_s, 1e-3)
close("A2 mean", (1 + 3) / (2 * 5e-4), 4000)
close("A2 sd", math.sqrt(5) / (2 * 5e-4), 2236, 1e-3)

# ---- 位置の精度 ----
nu0 = 800.0
for x, want in ((100, 5.83), (300, 15.8)):
    close("B2 sigma", 100 / math.sqrt(nu0 * math.exp(-x / 100)), want, 3e-3)
# ポアソンの推定量の分散を総和で計算し lambda^2/nu に近いことを確かめる
for nu in (200.0, 2000.0):
    k = np.arange(1, int(nu + 40 * math.sqrt(nu)))
    p = np.exp(k * math.log(nu) - nu - gammaln(k + 1))
    y = 100 * np.log(nu / k)
    var = np.sum(p * y**2) - np.sum(p * y) ** 2
    close(f"poisson var nu={nu}", var, 100**2 / nu, 1.2 / nu * 2)
for m in (0, -1, 1):
    x = 3.0
    res = minimize_scalar(lambda l: (2 + m) * math.log(l) + x / l, bounds=(0.01, 100), method="bounded", options={"xatol": 1e-9})
    close(f"lambda opt m={m}", res.x, x / (2 + m), 1e-5)
close("nucleus spacing count", 500 / 8, 62.5)
close("info bits", math.log2(500 / (math.sqrt(2 * math.pi * math.e) * 8)), 3.9, 0.01)
close("nucleus molecules", 4.8 * 4 * math.pi / 3 * 3.25**3, 690, 2e-3)
close("nucleus snapshot error", 1 / math.sqrt(4.8 * 4 * math.pi / 3 * 3.25**3), 0.038, 0.01)
close("T Gregor (coef 1)", 1 / (1 * 0.003 * 4.8 * 0.01), 7000, 0.01)
close("site r0^2/(DT)", 0.003**2 / 1300, 7e-9, 0.02)
# 2重井戸：N=1 の f を phi=1/2+m*u で展開すると (3/16)(chi-2)^2 (u^2-1)^2 + 定数
_c = 2.001
_m = math.sqrt(3 * (_c - 2) / 8)
_f = lambda p: p * math.log(p) + (1 - p) * math.log(1 - p) + _c * p * (1 - p)
close("double well height", _f(0.5) - _f(0.5 + _m), 3 / 16 * (_c - 2) ** 2, 5e-3)
close("B3 x0 by table", math.exp(2) * 1.060, 7.83, 2e-3)
close("T site", 3 / (5 * math.pi * 1 * 0.003 * 4.8 * 0.01), 1300, 0.03)
close("8nM in um^-3", 8e-9 * 6.022e23 * 1e-15, 4.8, 0.01)

# ---- 頑健さ ----
close("shift exp f=2", 100 * math.log(2), 69, 0.01)
Dq, k2, jq = 4.0, 0.2, 2.0
x0 = (12 * Dq**2 / (k2 * jq)) ** (1 / 3)
close("B3 x0", x0, 7.83, 1e-3)
close("B3 shift", x0 * (1 - 2 ** (-1 / 3)), 1.6, 0.02)
close("0.21x0", 1 - 2 ** (-1 / 3), 0.21, 0.03)
# 2乗の分解：同じ方程式を差分で解き（ニュートン法）、解の公式と比べる。右端は c'=-sqrt(2k2/(3D))c^{3/2}
L, n = 40.0, 4000
h = L / n
a = math.sqrt(2 * k2 / (3 * Dq))
xx = np.linspace(0, L, n + 1)
u = 30 / (4 + xx) ** 2
for it in range(60):
    res = np.empty(n + 1)
    res[1:-1] = Dq * (u[2:] - 2 * u[1:-1] + u[:-2]) / h**2 - k2 * u[1:-1] ** 2
    res[0] = 2 * Dq * (u[1] - u[0]) / h**2 + 2 * jq / h - k2 * u[0] ** 2
    res[n] = 2 * Dq * (u[n - 1] - u[n]) / h**2 - 2 * Dq * a * abs(u[n]) ** 1.5 / h - k2 * u[n] ** 2
    ab = np.zeros((3, n + 1))
    ab[1] = -2 * Dq / h**2 - 2 * k2 * u
    ab[1, n] -= 3 * Dq * a * math.sqrt(abs(u[n])) / h
    ab[0, 1:] = Dq / h**2
    ab[2, :-1] = Dq / h**2
    ab[0, 1] = 2 * Dq / h**2
    ab[2, n - 1] = 2 * Dq / h**2
    du = solve_banded((1, 1), ab, -res)
    u = u + du
    if np.max(np.abs(du)) < 1e-11:
        break
idx = [0, 500, 2000, 4000]
check("quad gradient", np.max(np.abs(u[idx] / ((6 * Dq / k2) / (xx[idx] + x0) ** 2) - 1)) < 2e-4)
check("1-f^{-1/3} <= log f/3", all(1 - f ** (-1 / 3) <= math.log(f) / 3 for f in (1.01, 2, 10, 1000)))

# ---- チューリング ----
J = np.array([[1, -2], [2, -3]]) * 1e-3


def growth(k2_, Du, Dv, Jm):
    return max(np.linalg.eigvals(Jm - k2_ * np.diag([Du, Dv])).real)


ks = np.linspace(1e-6, 2e-3, 20001)
g9 = [growth(k, 1, 9, J) for k in ks]
close("onset kc2", ks[int(np.argmax(g9))], 1e-3 / 3, 2e-3)
check("onset max zero", abs(max(g9)) < 1e-9)
close("Lambda_c", 2 * math.pi / math.sqrt(1e-3 / 3), 344, 2e-3)
g16 = [growth(k, 1, 16, J) for k in ks]
kmax = ks[int(np.argmax(g16))]
close("s* at d=16", kmax, 0.30e-3, 3e-3)
close("Lambda d=16", 2 * math.pi / math.sqrt(kmax), 363, 3e-3)
pos = ks[np.array(g16) > 0]
close("s-", pos[0], (13 - math.sqrt(105)) / 32 * 1e-3, 3e-3)
close("s+", pos[-1], (13 + math.sqrt(105)) / 32 * 1e-3, 3e-3)
for ell, lo_, hi_ in ((1000, 3, 8), (2000, 6, 17)):
    modes = [m for m in range(1, 60) if growth((m * math.pi / ell) ** 2, 1, 16, J) > 0]
    check(f"modes {ell}: {modes[0]}..{modes[-1]}", (modes[0], modes[-1]) == (lo_, hi_))
J4 = np.array([[2, -3], [3, -4]]) * 1e-3
check("A4 trace/det", np.trace(J4) < 0 and np.linalg.det(J4) > 0)
for d, unstable in ((3.9, False), (4.1, True)):
    check(f"A4 d={d}", (max(growth(k, 2, 2 * d, J4) for k in np.linspace(0, 2e-3, 4001)) > 1e-12) == unstable)
close("A4 Lambda", 2 * math.pi / math.sqrt(math.sqrt(1e-6 / 16)), 397, 2e-3)

# 反例10（読み出しだけの縞）：周期 2*lam*log(1/r)
lam_, c0, r_ = 100.0, 1.0, 0.7
xg = np.linspace(0, 700, 700001)
c = c0 * np.exp(-xg / lam_)
on = np.zeros_like(xg, bool)
for n in range(0, 20):
    on |= (c > c0 * r_ ** (2 * n + 1)) & (c <= c0 * r_ ** (2 * n))
edges = xg[1:][on[1:] != on[:-1]]
check("stripe spacing", np.allclose(np.diff(edges), lam_ * math.log(1 / r_), atol=2e-3))

# ---- フローリー・ハギンズ ----
# N=1 の格子の数え上げ（2項係数）と混合エントロピー
M = 200000
for phi in (0.2, 0.5, 0.7):
    k = int(phi * M)
    exact = (gammaln(M + 1) - gammaln(k + 1) - gammaln(M - k + 1)) / M
    close("binomial entropy", exact, -(phi * math.log(phi) + (1 - phi) * math.log(1 - phi)), 1e-4)


# N>1 の平均場の数え上げ式（本文の Omega）と近似式の一致
def logOmega_prod(Ms, N, nc, z):
    s = -gammaln(nc + 1)
    for i in range(nc):
        s += math.log(Ms - i * N) + (N - 1) * math.log((z - 1) * (Ms - i * N) / Ms)
    return s


Ms, N, z = 400000, 20, 6
for nc in (2000, 10000):
    phi = nc * N / Ms
    approx = -nc * math.log(phi / N) - Ms * (1 - phi) * math.log(1 - phi) - nc * (N - 1) * (1 - math.log(z - 1))
    close("flory counting", logOmega_prod(Ms, N, nc, z), approx, 3e-4)


def f(p, chi, N=1):
    return p / N * np.log(p) + (1 - p) * np.log(1 - p) + chi * p * (1 - p)


def fpp(p, chi, N=1):
    return 1 / (N * p) + 1 / (1 - p) - 2 * chi


for N in (1, 4, 100, 400):
    res = minimize_scalar(lambda p: 1 / (N * p) + 1 / (1 - p), bounds=(1e-6, 1 - 1e-6), method="bounded", options={"xatol": 1e-12})
    close(f"phi_c N={N}", res.x, 1 / (1 + math.sqrt(N)), 1e-5)
    close(f"chi_c N={N}", res.fun / 2, 0.5 * (1 + 1 / math.sqrt(N)) ** 2, 1e-8)
close("N=100", 0.5 * 1.1**2, 0.605)
close("A3", 0.5 * (21 / 20) ** 2, 0.551, 1e-3)
b = brentq(lambda p: math.log(p / (1 - p)) - 2.5 * (2 * p - 1), 1e-6, 0.4)
close("binodal", b, 0.1448, 1e-3)
spin = brentq(lambda p: fpp(p, 2.5), 1e-4, 0.49)
close("spinodal", spin, 0.2764, 1e-3)
fig = TEX[TEX.index("label={fig:10-fh}") if "label={fig:10-fh}" in TEX else TEX.index("{0.1448,-0.10392}") if False else 0:]
pts = re.findall(r"\((0\.\d{3,4}),(-0\.\d{4,5})\)", TEX)
check("figure points found", len(pts) == 4)
for px, py in pts:
    close(f"figure point y {px}", float(py), float(f(float(px), 2.5)), 1e-3)
close("figure binodal x", float(pts[0][0]), b, 1e-3)
close("figure spinodal x", float(pts[2][0]), spin, 1e-3)
# 共通の接線が最小を与えることの総当たり（N=1,100）
for chi, N, pbar in ((2.5, 1, 0.4), (0.8, 100, 0.2)):
    g = np.linspace(1e-6, 1 - 1e-6, 2001)
    fv = f(g, chi, N)
    lo_, hi_ = g[g < pbar], g[g >= pbar]
    best = f(pbar, chi, N)
    flo, fhi = fv[g < pbar], fv[g >= pbar]
    al = (hi_[None, :] - pbar) / (hi_[None, :] - lo_[:, None])
    tot = al * flo[:, None] + (1 - al) * fhi[None, :]
    i, k = np.unravel_index(np.argmin(tot), tot.shape)
    p1, p2 = lo_[i], hi_[k]
    slope = (f(p2, chi, N) - f(p1, chi, N)) / (p2 - p1)
    deriv = lambda p: (math.log(p) + 1) / N - math.log(1 - p) - 1 + chi * (1 - 2 * p)
    check(f"common tangent N={N}", tot[i, k] < best and abs(deriv(p1) - slope) < 0.05 and abs(deriv(p2) - slope) < 0.05)
    check("tangent below f", np.min(fv - (f(p1, chi, N) + slope * (g - p1))) > -1e-4)
# C1 の展開
for chi in (2.01, 2.001):
    m = brentq(lambda m: math.log((0.5 + m) / (0.5 - m)) - 2 * chi * m, 1e-6, 0.4999)
    close(f"C1 m chi={chi}", m, math.sqrt(3 * (chi - 2) / 8), 2.0 * (chi - 2))


# ---- カーン・ヒリアード ----
def V(u, W=1.0):
    return W / 4 * (u * u - 1) ** 2


for W, kap in ((1.0, 1.0), (3.0, 0.5)):
    xi = math.sqrt(2 * kap / W)
    s = quad(lambda x: V(math.tanh(x / xi), W) + kap / 2 / (xi * math.cosh(x / xi) ** 2) ** 2, -40 * xi, 40 * xi)[0]
    close("sigma", s, 2 * math.sqrt(2) / 3 * math.sqrt(kap * W), 1e-8)
    # 別の形の界面は大きい
    for a in (0.7, 1.4):
        s2 = quad(lambda x: V(math.tanh(x / xi / a), W) + kap / 2 / (a * xi * math.cosh(x / xi / a) ** 2) ** 2, -60 * xi, 60 * xi)[0]
        check("sigma minimal", s2 > s)
close("sigma_s order", 4e-21 / 1e-16, 4e-5)
# 線形化の固有値（差分の行列）
n, L = 400, 40.0
h = L / n
Lap = -2 * np.eye(n) + np.eye(n, k=1) + np.eye(n, k=-1)
Lap[0, 0] = Lap[-1, -1] = -1
Lap /= h * h
for ub in (0.0, 0.3, 0.6):
    W = kap = 1.0
    A = Lap @ (W * (3 * ub * ub - 1) * np.eye(n) - kap * Lap)
    ev = np.linalg.eigvals(A).real
    vpp = 3 * ub * ub - 1
    want = max(0.0, max(-(m * math.pi / L) ** 2 * (vpp + (m * math.pi / L) ** 2) for m in range(1, 60)))
    close(f"CH max growth ub={ub}", ev.max(), want, 2e-3, 1e-7)
close("B5 q*", math.sqrt(0.73 / 2), 0.604, 1e-3)
close("B5 wavelength", 2 * math.pi / math.sqrt(0.73 / 2), 10.4, 2e-3)
close("B5 omega", 0.73**2 / 4, 0.133, 3e-3)
check("1/sqrt3", abs(1 / math.sqrt(3) - 0.577) < 1e-3)
# 陽的オイラーの限界
q2max = 4 / 0.25**2
close("explicit dt limit", 2 / (q2max * (q2max - 1)), 5e-4, 0.02)
# C2：一様状態の最小性。L < pi sqrt(kappa/W) で数値最小化（出発点を変える）
L = 3.0
n = 30
h = L / n
for ub in (0.0, 0.5):
    def F(w):
        w = w - w.mean()
        u = ub + w
        return h * np.sum(V(u)) + 0.5 / h * np.sum(np.diff(u) ** 2)

    F0 = F(np.zeros(n))
    rng = np.random.default_rng(5)
    for trial in range(4):
        res = minimize(F, rng.uniform(-1.5, 1.5, n), method="L-BFGS-B")
        check(f"C2 minimum ub={ub}", res.fun > F0 - 1e-8 and res.fun < F0 + 1e-4)
w_ = np.linspace(-3, 3, 601)
for ub in (-0.9, 0.0, 0.4):
    lhs = V(ub + w_) - V(ub) - (ub**3 - ub) * w_
    check("C2 expansion", np.allclose(lhs, w_**2 / 4 * ((w_ + 2 * ub) ** 2 + 2 * ub**2 - 2)))

# ---- FRAP ----
close("B4 D", (0.10 - 0.02) / (0.3**2 - 0.1**2), 1.0)
close("B4 dp", 0.02 - 1 * 0.01, 0.01)
close("fusion time", 1.0 * 1e-6 / 1e-6, 1.0)

# ---- C3 ----
t = brentq(lambda t: t - 3 * (1 - math.exp(-t)), 1, 5)
close("C3 t", t, 2.82, 2e-3)
res = minimize_scalar(lambda l: quad(lambda x: l * l * math.exp(x / l), 0, 1)[0], bounds=(0.05, 3), method="bounded", options={"xatol": 1e-9})
close("C3 mean optimum", res.x, 1 / t, 1e-4)
res = minimize_scalar(lambda l: 2 * math.log(l) + 1 / l, bounds=(0.05, 3), method="bounded", options={"xatol": 1e-9})
close("C3 max optimum", res.x, 0.5, 1e-5)
close("B1 a", math.log(100), 4.61, 2e-3)
a = math.log(100)
check("B1 approx", abs((1 - math.exp(-a)) / (1 + math.exp(-2 * a)) - 1) <= 0.0102)

print(f"{n_checks} checks,", "all passed" if ok else "FAILED")
sys.exit(0 if ok else 1)
