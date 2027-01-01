"""第3章の本文と解答の数値・恒等式・有限の反例を確かめる（乱数を使わない）。不一致なら非0で終わる。"""
import math

import numpy as np
from scipy.integrate import quad
from scipy.stats import norm, gamma as gam

from chain_ch03 import discrete_values, boltzmann_values, limit_values

exp, log, sqrt, pi = math.exp, math.log, math.sqrt, math.pi
n_checks = 0


def ok(cond, label):
    global n_checks
    n_checks += 1
    assert cond, label


def close(a, b, tol=1e-9, label=""):
    ok(abs(a - b) <= tol * max(1, abs(b)), f"{label}: {a} != {b}")


# 最初の問い
close(7 * exp(-6), gam(2).sf(6), label="gamma tail")
ok(round(7 * exp(-6), 4) == 0.0174, "0.0174")
ok(round(1 - norm.cdf(2.83), 4) == 0.0023, "0.0023")
close(gam(2.0, scale=1.0).stats("s").item(), 2 * sqrt(1 / 2.0), label="skew")

# ガンマ分布の定常性: int Lf dpi = 0（f = e^{-sx}）
kb, delta, m = 1.7, 0.8, 1.3
for s in (0.2, 1.0, 3.0):
    pdf = gam(kb / delta, scale=m).pdf
    val = quad(lambda x: (delta * x * s * exp(-s * x) + kb * exp(-s * x) * (1 / (1 + s * m) - 1)) * pdf(x),
               0, np.inf)[0]
    ok(abs(val) < 1e-7, f"stationary gamma s={s}: {val}")

# コーシーノイズ
p = lambda x: 1 / (pi * (1 - x * x + x ** 4))
close(2 * quad(p, 0, np.inf)[0], 1, 1e-8, "mass")
close(2 * quad(lambda x: x * x * p(x), 0, np.inf)[0], 1, 1e-7, "second moment")
close(p(1 / sqrt(2)), 4 / (3 * pi), label="peak")
close(p(0), 1 / pi, label="center")
w = complex(-0.5, sqrt(3) / 2)
c = complex(0.5, -1 / (2 * sqrt(3)))
phi = lambda u: exp(-u / 2) * (math.cos(sqrt(3) / 2 * u) + math.sin(sqrt(3) / 2 * u) / sqrt(3))
for u in (0.3, 1.0, 2.5):
    close(2 * (c * np.exp(w * u)).real, phi(u), label="phi form")
    ft = 2 * quad(p, 0, np.inf, weight="cos", wvar=u)[0]
    close(ft, phi(u), 1e-7, "fourier")
    h = 1e-2
    d3 = (phi(u + 2 * h) - 2 * phi(u + h) + 2 * phi(u - h) - phi(u - 2 * h)) / (2 * h ** 3)
    close(d3, phi(u), 1e-3, "phi'''=phi")
close(-c * w, complex(0, -1 / sqrt(3)), label="-cw")
close(2 * (c * w * w).real, -1, label="phi''(0)")
close(2 * (c * w).real, 0, label="phi'(0)")
ell = lambda x: math.log1p(x * x)
for x in (0.0, 0.7, 2.0):
    # A ell(x) = int (ell(x+z)+ell(x-z)-2 ell(x)) / (2 pi z^2) dz を z>0 の積分で
    g = lambda z: (ell(x + z) + ell(x - z) - 2 * ell(x)) / (pi * z * z)
    val = quad(g, 1e-3, 1)[0] + quad(g, 1, np.inf, limit=500)[0]
    d2 = 2 * (1 - x * x) / (1 + x * x) ** 2
    val += d2 * 1e-3 / pi
    close(val, 2 / (1 + x * x), 1e-6, "A ell")
    close(-x ** 3 * 2 * x / (1 + x * x) + 2 / (1 + x * x), 2 * (1 - x * x), label="L ell")
for x, y in ((1.0, -3.0), (10.0, 2.0)):
    ok(x * x + x * y + y * y >= (x - y) ** 2 / 4 - 1e-12, "contraction ineq")
lim = limit_values()
disc = discrete_values()
bol = boltzmann_values()
for got, want in zip(lim, (0.06387, 0.08469, 0.65970)):
    ok(abs(got - want) < 1e-5, "limit table")
for got, want in zip(disc, (0.06386, 0.08345, 0.65284)):
    ok(abs(got - want) < 1e-5, "discrete table")
for got, want, t in zip(bol, (0.07801, 0.07325, 0.701), (1e-5, 1e-5, 5e-4)):
    ok(abs(got - want) < t, "boltzmann table")

# 大偏差
close(4 * log(2) - 2, 0.7726, 1e-4, "0.7726")
for V in (200, 2000):
    logp0 = 4 * V * log(2 * V) - math.lgamma(4 * V) - 2 * V
    ok(abs(-logp0 / V - (4 * log(2) - 2)) < 10 * log(V) / V, "CLE exponent")
for x in (-0.5, 0.3, 2.0):
    V, h = 3.0, 1e-5
    q = lambda x: (1 + x) ** (4 * V - 1) * exp(-2 * V * (1 + x))
    flux = (1 - x) * q(x) - ((1 + x + h) * q(x + h) - (1 + x - h) * q(x - h)) / (2 * h) / (2 * V)
    ok(abs(flux) < 1e-6 * q(x), "zero flux")
PhiJ = lambda x: x * log(x) - x + 1
PhiC = lambda x: 2 * x - 4 * log(1 + x) - 2 + 4 * log(2)
for y in (0.05, -0.05):
    base = y ** 2 / 2 - y ** 3 / 6
    close((PhiJ(1 + y) - base) / y ** 4, 1 / 12, 0.05, "J 4th")
    ok(abs((PhiC(1 + y) - base) / y ** 4 - 1 / 16) < 0.01, "C 4th")

# パウラ: 符号付きの反例の積率
for h in (0.1, 0.01):
    pts = [(2 * h, 1), (h, -2), (-h, 2), (-2 * h, -1)]
    mom = [sum(wt * y ** k for y, wt in pts) / (2 * h ** 3) for k in range(8)]
    for k, want in zip(range(4), (0, 0, 0, 6)):
        ok(abs(mom[k] - want) < 1e-8, "third difference")
    ok(abs(mom[4]) < 1e-8 and abs(mom[5] - 30 * h * h) < 1e-8, "higher")
# 3次打ち切りの解は負の値をとる
lam, t = 1.0, 0.2
k = np.linspace(-40, 40, 16001)
phik = np.exp(lam * t * ((1j * k) ** 2 / 2 + (1j * k) ** 3 / 6))
xs = np.linspace(-4, 4, 801)
dens = np.array([(np.exp(-1j * k * x) * phik).sum().real for x in xs]) * (k[1] - k[0]) / (2 * pi)
ok(dens.min() < -1e-3, "negativity")
ok((lam * t) ** 2 > lam * t * 3 * (lam * t) ** 2, "C-S violated")

# 破産
rho, m, u = 0.2, 1.0, 20.0
psi = lambda u, rho, m: exp(-rho * u / ((1 + rho) * m)) / (1 + rho)
ok(round(psi(20, 0.2, 1), 4) == 0.0297, "0.0297")
ok(round(exp(-4), 4) == 0.0183, "0.0183")
ustar = 1.2 * log(1.2) / 0.04
ok(abs(ustar - 5.47) < 0.005, "crossover")
close(psi(ustar, 0.2, 1), exp(-0.2 * ustar), label="cross eq")
lamc, m, rho = 1.4, 0.8, 0.35
cc = (1 + rho) * lamc * m
for u in (0.0, 0.5, 3.0):
    integ = quad(lambda z: psi(u - z, rho, m) * exp(-z / m) / m, 0, u)[0]
    lhs = cc * (-rho / ((1 + rho) * m)) * psi(u, rho, m)
    close(lhs, lamc * psi(u, rho, m) - lamc * integ - lamc * exp(-u / m), 1e-9, "IDE")


def r_q(q, lamc, m, c):
    B = lamc * m - c + q * m
    return (-B + sqrt(B * B + 4 * c * m * q)) / (2 * c * m)


for q in (0.01, 0.5, 4.0):
    r = r_q(q, lamc, m, cc)
    ok(0 < r < 1 / m, "root range")
    close(lamc * (1 / (1 - r * m) - 1) - cc * r, q, label="kappa")
for u in (0.0, 2.0):
    lap = lambda q: (1 - r_q(q, lamc, m, cc) * m) * exp(-r_q(q, lamc, m, cc) * u)
    h = 1e-6
    close(lap(0.0), psi(u, rho, m), label="q=0")
    deriv = -(-3 * lap(0) + 4 * lap(h) - lap(2 * h)) / (2 * h)
    close(deriv / psi(u, rho, m), (u + (1 + rho) * m) / (rho * cc), 1e-4, "E tau")
# 演習 A3, B1
ok(abs(psi(20, 0.2, 2) - 0.157) < 5e-4 and abs(exp(-2) - 0.135) < 5e-4, "A3")
close(12 / 10 - 1, 0.2, label="rho")
ok(abs(1.2 * 2 * log(1.2) / 0.04 - 10.9) < 0.05, "A3 cross")
for rho in (0.05, 0.3, 1.0):
    eps = 0.9 / (1 + 2 * rho)
    for e in (eps, eps / 100):
        ur = lambda r: (1 + r) / r * log(1 / ((1 + r) * e))
        ok(ur(2 * rho) > 0 and ur(2 * rho) < ur(rho), "monotone")

# B3: 生存関数のハザード
k_, d_, m_ = 2.0, 1.5, 0.7
a = lambda r: (1 - exp(-d_ * r)) / d_
haz = lambda t: k_ * m_ * a(t) / (1 + m_ * a(t))
close(haz(40), k_ * m_ / (d_ + m_), 1e-9, "B3")


# マートン
def bs(S, K, r, s, T):
    d1 = (log(S / K) + (r + s * s / 2) * T) / (s * sqrt(T))
    return S * norm.cdf(d1) - K * exp(-r * T) * norm.cdf(d1 - s * sqrt(T))


def merton(lmb, S=100, K=100, r=0.02, s=0.2, T=1.0, mu=-0.1, dj=0.15, N=80):
    kj = exp(mu + dj * dj / 2) - 1
    lp = lmb * (1 + kj)
    tot = 0.0
    for n in range(N):
        w = exp(-lp * T + n * log(lp * T) - math.lgamma(n + 1))
        tot += w * bs(S, K, r - lmb * kj + n * (mu + dj * dj / 2) / T, sqrt(s * s + n * dj * dj / T), T)
    return tot


def merton_direct(lmb, S=100, K=100, r=0.02, s=0.2, T=1.0, mu=-0.1, dj=0.15, N=60):
    kj = exp(mu + dj * dj / 2) - 1
    tot = 0.0
    for n in range(N):
        w = exp(-lmb * T + n * log(lmb * T) - math.lgamma(n + 1))
        mean = log(S) + (r - lmb * kj - s * s / 2) * T + n * mu
        sd = sqrt(s * s * T + n * dj * dj)
        val = quad(lambda z: max(exp(mean + sd * z) - K, 0) * norm.pdf(z), (log(K) - mean) / sd, 12)[0]
        tot += w * exp(-r * T) * val
    return tot


close(merton(1.0), merton_direct(1.0), 1e-6, "merton mixture")
prices = [merton(l) for l in (0.2, 0.5, 1, 2, 4)]
ok(all(x < y for x, y in zip(prices, prices[1:])), "monotone in intensity")


# C2: E S^2
def second(lmb, r0=0.03, s=0.2, T=1.5):
    vals, probs = (0.3, -0.5), (0.4, 0.6)
    ez = sum(p * exp(z) for z, p in zip(vals, probs))
    e2 = sum(p * exp(2 * z) for z, p in zip(vals, probs))
    alpha = r0 - lmb * (ez - 1)
    series = sum(exp(-lmb * T + n * log(lmb * T) - math.lgamma(n + 1)) * e2 ** n for n in range(80))
    lhs = exp(-r0 * T) * exp((2 * alpha - s * s) * T + 2 * s * s * T) * series
    rhs = exp((r0 + s * s) * T + lmb * T * sum(p * (exp(z) - 1) ** 2 for z, p in zip(vals, probs)))
    close(lhs, rhs, 1e-9, "C2")


second(0.7)
second(2.0)

# リプシッツだけを外した反例 x' = 2 sqrt(x)
for t in (0.5, 2.0):
    close(2 * t, 2 * sqrt(t * t), label="x=t^2")

# 本文に足した数値
from scipy.optimize import brentq

xR = brentq(lambda x: exp(x) - 1 - 1.2 * x, 0.01, 2)
ok(abs(xR - 0.354) < 5e-4 and abs(0.2 / 1.2 - 0.167) < 5e-4, "constant claim")
close((20 + 1.2) / (0.2 * 1.2), 88.3333333333, 1e-9, "E tau 88")
sbs = sqrt(0.2 ** 2 + 1.0 * (0.1 ** 2 + 0.15 ** 2))
ok(abs(sbs - 0.269) < 5e-4, "sigma BS")
for K_, vm, vb in ((80, 20.87, 20.62), (100, 5.20, 5.61), (120, 0.39, 0.64)):
    ok(abs(merton(1.0, K=K_, T=0.25) - vm) < 5e-3, "merton table")
    ok(abs(bs(100, K_, 0.02, sbs, 0.25) - vb) < 5e-3, "bs table")
# バーストの定常密度が前進方程式をみたす
a_ = kb / delta
dens = gam(a_, scale=m if False else 1.3).pdf
for x in (0.4, 1.0, 3.0):
    conv = quad(lambda y: dens(x - y) * exp(-y / 1.3) / 1.3, 0, x)[0]
    close(conv, x / (a_ * 1.3) * dens(x), 1e-7, "convolution")

for x in (1.5, 4.0):
    val = quad(lambda y: 2 / (pi * y * y) * (1 / (2 * x * x) - 1 / (2 * y * y)), x, np.inf)[0]
    close(val, 2 / (3 * pi * x ** 3), 1e-8, "tail heuristic")
d_ = 0.1 / (2 * math.e)
ok(abs(32 / d_ ** 2 - 9.5e4) < 1e3, "fluid bound")

# 流体極限の独立性: 同じ時計を2本使うと x=1/V から -1/V へ出る
ok(1 / 10 - 2 * (1 / 10) < 0, "simultaneous jumps leave D")
# 調整係数: 密度 C e^{-z}(1+z)^{-3} は E e^{Z}<inf, theta>1 で発散。R=1
C3 = 1 / quad(lambda z: exp(-z) * (1 + z) ** -3, 0, np.inf)[0]
EZ = C3 * quad(lambda z: z * exp(-z) * (1 + z) ** -3, 0, np.inf)[0]
EeZ = C3 * quad(lambda z: (1 + z) ** -3, 0, np.inf)[0]
ok(EeZ - 1 > EZ, "R=1 with c=E e^Z-1 > m")
# B1(3) の比の2つの極限
ur = lambda r, e: (1 + r) / r * log(1 / ((1 + r) * e))
close(ur(0.4, 1e-300) / ur(0.2, 1e-300), 1.4 / 2.4, 2e-3, "eps->0")
ok(ur(0.4, 1 / 1.4 - 1e-9) / ur(0.2, 1 / 1.4 - 1e-9) < 1e-6, "eps->max")
# B3 の閉じた形
k_, d_, m_, t_ = 2.0, 1.5, 0.7, 3.0
integ = quad(lambda r: m_ * (1 - exp(-d_ * r)) / d_ / (1 + m_ * (1 - exp(-d_ * r)) / d_), 0, t_)[0]
closed = exp(-k_ * m_ * t_ / (d_ + m_)) * (1 + m_ / d_ * (1 - exp(-d_ * t_))) ** (k_ / (d_ + m_))
close(exp(-k_ * integ), closed, 1e-9, "B3 closed")
# C4 の数値
s2 = 0.04 + 0.01 + 0.0225
k3 = 0.25 * ((-0.1) ** 3 + 3 * (-0.1) * 0.15 ** 2)
ok(abs(sqrt(s2) - 0.269) < 5e-4 and abs(k3 / (0.25 * s2) ** 1.5 + 0.79) < 5e-3, "C4")
# D1: (e^{2x}-1)/x^2 の最小点
from scipy.optimize import minimize_scalar
xm = minimize_scalar(lambda x: (exp(2 * x) - 1) / x ** 2, bounds=(0.1, 3), method="bounded").x
ok(abs(xm - 0.797) < 2e-3, "D1 minimizer")

print(f"all {n_checks} checks passed")
