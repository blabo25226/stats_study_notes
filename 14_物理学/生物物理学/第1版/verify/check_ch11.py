"""第11章の決定的な検算。不一致なら非0で終わる。乱数の実験は sim_ch11.py。

本文の式は、別の方法（常微分方程式の数値解、数値積分、FFT、固有値、差分法）でも確かめる。
図の座標と本文の数値の一部は、原稿 ch11.tex から読み取って照合する。
"""
import pathlib
import re
import sys

import numpy as np
from scipy.integrate import dblquad, quad, solve_ivp
from scipy.optimize import brentq, minimize_scalar
from scipy.special import beta as Bfun, gamma as G, i0e, i1e

PARTS = pathlib.Path(__file__).resolve().parent.parent / "parts"
TEX = (PARTS / "ch11.tex").read_text(encoding="utf-8")
fails = []
count = 0


def ok(name, cond):
    global count
    count += 1
    if not cond:
        fails.append(name)


def close(name, a, b, tol=1e-8):
    ok(f"{name}: {a} vs {b}", abs(a - b) <= tol * max(1.0, abs(b)))


def pmf(m, phi, nmax):
    p = np.zeros(nmax + 1)
    p[0] = np.exp(-m)
    k = np.arange(1, nmax + 1)
    kc = m * phi ** (k - 1) * (1.0 - phi * k / (k + 1.0))
    for n in range(1, nmax + 1):
        p[n] = np.dot(kc[:n], p[n - 1::-1]) / n
    return p


# ---- ユール過程：前進方程式の数値解
beta, w, N = 1.0, 1.7, 80


def yule_rhs(t, P):
    n = np.arange(1, N + 1)
    d = -beta * n * P
    d[1:] += beta * n[:-1] * P[:-1]
    return d


P = solve_ivp(yule_rhs, (0, w), np.eye(N)[0], rtol=1e-11, atol=1e-14).y[:, -1]
q = np.exp(-beta * w)
ok("yule pmf", np.allclose(P[:30], q * (1 - q) ** np.arange(30), atol=1e-8))

# ---- 母関数・平均・分散：数値積分、FFT、漸化式
m, R = 1.3, 40.0
phi = 1 - 1 / R
muNf = m / phi
tf = np.log(R)
nu = lambda t: muNf * np.exp(t - tf)          # nu(t)=mu*beta*N(t), beta=1
EY = lambda a: np.exp(a)
EY2 = lambda a: 2 * np.exp(2 * a) - np.exp(a)
close("mean quad", quad(lambda t: nu(t) * EY(tf - t), 0, tf)[0], muNf * np.log(R))
close("var quad yule", quad(lambda t: nu(t) * EY2(tf - t), 0, tf)[0], muNf * (2 * (R - 1) - np.log(R)))
close("var quad det", quad(lambda t: nu(t) * np.exp(2 * (tf - t)), 0, tf)[0], muNf * (R - 1))
close("m", quad(nu, 0, tf)[0], m)
for z in (0.3, 0.8, 1.0):
    lg = quad(lambda t: nu(t) * (z * np.exp(t - tf) / (1 - (1 - np.exp(t - tf)) * z) - 1), 0, tf)[0]
    close(f"pgf z={z}", np.exp(lg), (1 - phi * z) ** (muNf * (1 - z) / z), 1e-8)
L = 2 ** 14
zz = np.exp(2j * np.pi * np.arange(L) / L)
Gz = np.exp(muNf * (1 - zz) / zz * np.log(1 - phi * zz))
pf = np.fft.fft(Gz).real / L
pr = pmf(m, phi, 2000)
ok("fft vs recursion", np.allclose(pf[:500], pr[:500], atol=1e-10))
close("sum", pr.sum(), 1.0, 1e-9)
n = np.arange(pr.size)
close("mean pmf", (n * pr).sum(), muNf * np.log(R), 1e-6)
close("var pmf", (n**2 * pr).sum() - (n * pr).sum() ** 2, muNf * (2 * (R - 1) - np.log(R)), 1e-5)

# ---- 裾と表の値
p1 = pmf(1.0, 1.0, 4000)
ok("n^2 p_n -> m", abs(4000**2 * p1[4000] - 1) < 0.01)
ok("tail sum", abs(1000 * (1 - p1[:1000].sum()) - 1) < 0.03)
tree = dict(re.findall(r"\((\d+),([0-9.e\-]+)\)", TEX.split("{(B) $m=1$")[0].split("\\begin{loglogaxis}")[1]))
for k, v in tree.items():
    ok(f"fig tail {k}", abs(p1[int(k)] - float(v)) <= 6e-4 * float(v) + 1e-12)
ok("fig tail points", len(tree) == 12)
pois = TEX.split("\\addlegendentry{(B) $m=1$")[1].split("\\addlegendentry{(A)")[0]
from math import factorial
pts = re.findall(r"\((\d+),([0-9.e\-]+)\)", pois)
ok("poisson points", len(pts) == 7)
for k, v in pts:
    ok(f"fig pois {k}", abs(np.exp(-1) / factorial(int(k)) - float(v)) <= 6e-4 * float(v))
close("q1", 0.5, 1 / (1 * 2))
ok("P(clone>100) ~1%", abs(1 / 101 - 0.01) < 0.001)

# ---- 例題11.1、比
close("reidai mean", 1 / 0.999 * np.log(1000), 6.915, 1e-3)
ok("reidai var", abs(1 / 0.999 * (2 * 999 - np.log(1000)) - 1993) < 1)
ok("var ratio 290", abs(1993 / 6.91 - 290) < 5)
ok("det ratio", abs((1e5 - 1) / np.log(1e5) - 8.7e3) < 50)
# 死亡：クローンが残らない確率が1未満なら P(M=0) は e^-m を超える（出生1、死亡0.3の線形出生死滅）
surv = lambda a: (1 - 0.3) / (1 - 0.3 * np.exp(-0.7 * a))
ok("death", np.exp(-quad(lambda t: nu(t) * surv(tf - t), 0, tf)[0]) > np.exp(-m))

# ---- p0法
ms = brentq(lambda x: x - 2 * (1 - np.exp(-x)), 1, 3)
close("mstar", ms, 1.59, 3e-3)
ok("min of h", abs(minimize_scalar(lambda x: (np.exp(x) - 1) / x**2, bounds=(0.2, 5), method="bounded").x - ms) < 1e-4)
ok("p0* 0.20", abs(np.exp(-ms) - 0.20) < 0.005)
close("reidai p0 m", -np.log(0.36), 1.02, 2e-3)
ok("reidai p0 se", abs(np.sqrt((np.exp(1.02) - 1) / 50) - 0.19) < 0.005)
ok("sd mean est", abs(np.sqrt(1993 / 40) / 6.91 - 1.0) < 0.05)
# 最尤の漸近効率（フィッシャー情報量を数値微分で）
def info(mm, nmax=4000):
    h = 1e-5
    a, b, c = pmf(mm - h, 0.999, nmax), pmf(mm, 0.999, nmax), pmf(mm + h, 0.999, nmax)
    s = b > 1e-300
    return (((c - a)[s] / (2 * h)) ** 2 / b[s]).sum()
ratio = np.sqrt(1 / info(1.0)) / np.sqrt(np.e - 1)
ok(f"ML/p0 sd ratio {ratio:.3f} ~0.9", 0.85 < ratio < 0.95)

# ---- まき残し
for f in (0.1, 0.5):
    close("plate", -np.log((pr * (1 - f) ** n).sum()), m / phi * f / (1 - f) * (-np.log(1 - phi * (1 - f))), 1e-8)
c = -0.1 * np.log(0.1) / 0.9
close("plate c", c, 0.256, 2e-3)
ok("plate over", abs(c / 0.1 - 2.6) < 0.05)

# ---- 大きさ：定常分散、相関、傾き、誤差（線形の共分散で）
for a, sig, eta in ((0.0, 0.2, 0.1), (1.0, 0.2, 0.1), (1.6, 0.3, 0.05)):
    v = 0.0
    for _ in range(3000):
        v = (a / 2) ** 2 * v + sig**2 / 4
    close("AR var", v, sig**2 / (4 - a * a))
    cov = np.diag([v, sig**2, eta**2, eta**2])            # (V, eps, e, e')
    X = np.array([1, 0, 1, 0.0])
    Xd = np.array([a, 1, 0, 1.0])
    rho = v / (v + eta**2)
    close("slope Xd", Xd @ cov @ X / (X @ cov @ X), a * rho)
    close("slope diff", (Xd - X) @ cov @ X / (X @ cov @ X), a * rho - 1)
v = 0.2**2 / 3
rho = v / (v + 0.01)
close("reidai rho", rho, 0.571, 2e-3)
ok("reidai slope", abs(rho - 1 + 0.43) < 0.005)

# ---- 分裂時間
for k in (2, 4):
    f = lambda t: k**k * t ** (k - 1) * np.exp(-k * t) / G(k)
    lam = brentq(lambda l: 2 * quad(lambda t: np.exp(-l * t) * f(t), 0, np.inf)[0] - 1, 0.01, 3)
    close("lambda gamma", lam, k * (2 ** (1 / k) - 1))
    Et = quad(lambda t: t * 2 * np.exp(-lam * t) * f(t), 0, np.inf)[0]
    close("tilted mean", Et, k / (k + lam))
    ok("bounds", np.log(2) < lam < np.log(2) / Et)
lam = 4 * (2**0.25 - 1)
close("lam4", lam, 0.757, 1e-3)
close("log2/Et", np.log(2) / (4 / (4 + lam)), 0.824, 1e-3)
ok("8% 9%", abs(1 - np.log(2) / lam - 0.084) < 0.002 and abs(np.log(2) / (4 / (4 + lam)) / lam - 1.09) < 0.005)
close("inherit x", (np.sqrt(5) - 1) / 2, 0.618, 1e-3)
close("inherit lam", -np.log(0.618), 0.481, 1e-3)
ks = [2.0 ** t + 2.0 ** (t / 2) for t in (40, 42)]
close("inherit growth", np.log(ks[1] / ks[0]) / 2, np.log(2), 1e-4)

# ---- 持続的な酔歩の共分散（2重積分）
D, tau, h = 0.5, 10.0, 5.0
c = lambda s: D / tau * np.exp(-abs(s) / tau)
K = D * tau * (1 - np.exp(-h / tau)) ** 2
for j in (1, 2, 3):
    val = dblquad(lambda t, s: c(t - s), 0, h, j * h, (j + 1) * h)[0]
    close(f"cov j={j}", val, K * np.exp(-(j - 1) * h / tau), 1e-8)
val = dblquad(lambda t, s: c(t - s), 0, h, 0, lambda s: s)[0] * 2
close("var disp", val, 2 * D * tau * (h / tau - 1 + np.exp(-h / tau)), 1e-7)
ok("short time", abs((2 * D * tau * (0.01 - 1 + np.exp(-0.01))) / (D / tau * 0.1**2) - 1 + 0.01 / 3) < 1e-4)

# ---- 速さ：分散関係を固有値で
for v_, lam_, r_ in ((1.0, 1.0, 0.1), (2.0, 1.0, 1.0), (1.0, 1.0, 1.9), (1.0, 1.0, 3.0)):
    def cof(k, v_=v_, lam_=lam_, r_=r_):
        M = np.array([[-lam_ + r_ / 2 + k * v_, lam_ + r_ / 2], [lam_ + r_ / 2, -lam_ + r_ / 2 - k * v_]])
        return np.linalg.eigvalsh(M).max() / k
    res = minimize_scalar(lambda u: cof(np.exp(u)), bounds=(-6, 8), method="bounded")
    th = 2 * v_ * np.sqrt(2 * lam_ * r_) / (2 * lam_ + r_) if r_ < 2 * lam_ else v_
    close(f"speed r={r_}", res.fun, th, 2e-3)
    ok("c<=v", th <= v_ + 1e-12)
    if r_ < 2 * lam_:
        D_ = v_**2 / (2 * lam_)
        close("speed D", th, 2 * np.sqrt(r_ * D_) / (1 + r_ / (2 * lam_)))

# ---- 有限の細胞数の遅れ
for N_, val in ((1e3, 0.10), (1e5, 0.04)):
    ok("cutoff", abs(np.pi**2 / (2 * np.log(N_) ** 2) - val) < 0.005)

# ---- KPP の最小の速さの波の幅
lamu = -1 + np.sqrt(2)


def ev(z, y):
    return y[0] - 1e-4


ev.terminal = True
s = solve_ivp(lambda z, y: [y[1], -2 * y[1] - y[0] * (1 - y[0])], [0, 100], [1 - 1e-7, -1e-7 * lamu],
              events=ev, rtol=1e-11, atol=1e-13, max_step=0.02)
kw = 1 / max(-s.y[1])
close("kappa_w", kw, 8.1, 2e-3)
# 別の方法：差分法で反応拡散方程式を解き、前線の傾きと速さを測る
dx, dt = 0.25, 0.02
x = np.arange(0, 150, dx)
u = (x < 5).astype(float)
pos = []
for it in range(int(60 / dt) + 1):
    if it in (int(40 / dt), int(60 / dt)):
        pos.append(np.interp(0.5, u[::-1], x[::-1]))
        slope = np.max(-np.diff(u) / dx)
    lap = np.empty_like(u)
    lap[1:-1] = u[2:] - 2 * u[1:-1] + u[:-2]
    lap[0], lap[-1] = 2 * (u[1] - u[0]), 2 * (u[-2] - u[-1])
    u = u + dt * (lap / dx**2 + u * (1 - u))
ok(f"pde speed {(pos[1]-pos[0])/20:.3f}", abs((pos[1] - pos[0]) / 20 - 2) < 0.08)
ok(f"pde width {1/slope:.2f}", abs(1 / slope - kw) / kw < 0.06)
cw, w_ = 8.0, 160.0
ok("fit D r", abs(cw * w_ / (2 * 8.1) - 79) < 0.5 and abs(cw * 8.1 / (2 * w_) - 0.20) < 0.005)

# ---- ケラー・シーゲル：固有値
Dk, Dc, dc, al, chi, rb = 1.0, 3.0, 0.5, 2.0, 1.5, 0.8
kc2 = (al * chi * rb - Dk * dc) / (Dk * Dc)
ok("ks threshold", kc2 > 0)
for k2 in (0.5 * kc2, 1.5 * kc2):
    ev_ = np.linalg.eigvals(np.array([[-Dk * k2, chi * rb * k2], [al, -Dc * k2 - dc]])).real.max()
    ok("ks sign", (ev_ > 0) == (k2 < kc2))

# ---- そろい：円周上の差分のフォッカー・プランク
def selfc(J, Dr):
    f = lambda r: quad(lambda t: np.cos(t) * np.exp(J * r / Dr * (np.cos(t) - 1)), 0, 2 * np.pi)[0] / quad(
        lambda t: np.exp(J * r / Dr * (np.cos(t) - 1)), 0, 2 * np.pi)[0] - r
    return brentq(f, 1e-4, 1.0)


fig = TEX.split("式(eq:11-self)の解")[1].split("\\end{axis}")[0]
pts = re.findall(r"\(([0-9.]+),([0-9.]+)\)", fig.split("addplot")[1])
ok("align points", len(pts) == 11)
for a, b in pts:
    J = float(a)
    if J > 2:
        ok(f"fig align {a}", abs(selfc(J, 1.0) - float(b)) < 6e-5)
    else:
        ok("zero", float(b) == 0.0)
ok("near thr", abs(np.sqrt(2 * (2.01 - 2) / 2.01) / selfc(2.01, 1.0) - 1) < 0.02)
nth = 128
th = 2 * np.pi * np.arange(nth) / nth
dth = th[1] - th[0]
for J in (1.0, 3.0):
    D2 = (np.roll(np.eye(nth), 1, 0) + np.roll(np.eye(nth), -1, 0) - 2 * np.eye(nth)) / dth**2
    A = 1.0 * D2 + J / (2 * np.pi) * dth * (np.outer(np.cos(th), np.cos(th)) + np.outer(np.sin(th), np.sin(th)))
    v0 = np.cos(th)
    close("growth J/2-D", (A @ v0) @ v0 / (v0 @ v0), J / 2 - 1.0, 1e-3)

# ---- 演習
close("A1 m", np.log(10) - np.log(3), 1.204, 1e-3)
ok("A1 se", abs(np.sqrt((1 / 0.3 - 1) / 40) - 0.24) < 0.005 and abs(1.204 / 2e8 - 6.0e-9) < 5e-11)
ok("A2", abs(np.sqrt(0.15**2 / 3) - 0.087) < 5e-4)
close("A3", np.log(2) / (2 / (2 + 2 * (2**0.5 - 1))), 0.980, 1e-3)
ok("A4", abs(250 / (2 * np.sqrt(0.04 * 400)) - 31) < 0.3)
muNf = 0.5 / 0.999
ok("B1", abs(muNf * np.log(1000) - 3.46) < 0.005 and abs(muNf * (2 * 999 - np.log(1000)) - 997) < 0.6)
pb = pmf(0.5, 1.0, 3)
ok("B1 p", np.allclose(pb[:3], [0.607, 0.152, 0.0695], atol=6e-4))
ok("B1 sd", abs(np.sqrt(997) - 31.6) < 0.05)
ok("B2", abs(-np.log(0.6) / 0.2558 - 2.0) < 0.01)
ok("B3", abs(0.70 / (0.0156 / 0.030) - 1.35) < 0.005)
ok("B4", abs(-10 * np.log(1 - 1 / np.sqrt(5)) - 5.9) < 0.05)
ok("B5", abs(np.sqrt(0.01 * 200 / (200 * 500)) - 4.47e-3) < 1e-5 and abs(np.pi / 4.47e-3 - 703) < 1.5)
for rho_ in (0.6, 1.0, 2.5):
    b_ = 1.0 / rho_
    for k in (1, 3, 10):
        val = quad(lambda t: np.exp(-t) * np.exp(-b_ * t) * (1 - np.exp(-b_ * t)) ** (k - 1), 0, np.inf)[0]
        close("C1 qk", val, rho_ * Bfun(rho_ + 1, k), 1e-7)
ok("C1 tail", abs(2.5 * Bfun(3.5, 2000) / (2.5 * G(3.5) * 2000**-3.5) - 1) < 0.01)
for q_, lam_th in ((0.5, 0.481), (1.0, 0.693), (0.75, 0.52)):
    M_ = lambda x: np.array([[2 * q_ * x, 2 * (1 - q_) * x**2], [2 * (1 - q_) * x, 2 * q_ * x**2]])
    x_ = brentq(lambda x: max(abs(np.linalg.eigvals(M_(x)))) - 1, 0.01, 0.99)
    ok(f"C3 q={q_}", abs(-np.log(x_) - lam_th) < 0.005)
    ok("C3 poly", abs(1 - 2 * q_ * x_ - 2 * q_ * x_**2 + 4 * (2 * q_ - 1) * x_**3) < 1e-9)

print(f"checks: {count}, fail: {len(fails)}")
for f_ in fails:
    print("  FAIL", f_)
sys.exit(1 if fails else 0)
