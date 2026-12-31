"""第15章の本文と解答の数値・有限の例・恒等式の検算。不一致なら非0で終わる。乱数は使わない
（数値実験は sim_ch15.py）。"""
import math
import sys

import numpy as np
from scipy import integrate, special, stats

FAIL = []


def check(name, ok):
    if not ok:
        FAIL.append(name)
        print("NG", name)


def close(name, a, b, tol):
    check(f"{name}: {a} vs {b}", abs(a - b) <= tol)


# 図15.1 の事後密度の正規化定数（対数ベータ関数）
for a, b, c in [(2, 8, 4.276666), (5, 15, 10.970609), (11, 9, 13.630869), (32, 78, 66.965132), (38, 72, 71.589960)]:
    close(f"lnB({a},{b})", -special.betaln(a, b), c, 1e-5)
close("lnB(8,2)", -special.betaln(8, 2), 4.276666, 1e-5)
# 図の指数は (a-1, b-1)
for (a, b), (p, q) in {(2, 8): (1, 7), (8, 2): (7, 1), (5, 15): (4, 14), (11, 9): (10, 8), (32, 78): (31, 77), (38, 72): (37, 71)}.items():
    check("exponent", (a - 1, b - 1) == (p, q))

# ベイズの公式の数値積分と、ベータ事後分布 Be(a+s, b+n-s)（15.1節、演習A1）の照合
for a, b, nn, s in [(2, 8, 10, 3), (8, 2, 100, 30), (2, 2, 100, 40)]:
    kern = lambda t: t ** s * (1 - t) ** (nn - s) * stats.beta.pdf(t, a, b)
    mode = (a + s - 1) / (a + b + nn - 2)
    mn = integrate.quad(kern, 0, 1, points=[mode], epsabs=0)[0]
    for t in (0.2, 0.35, 0.5):
        num = integrate.quad(kern, 0, t, epsabs=0, limit=200)[0] / mn
        close("bayes", num, stats.beta.cdf(t, a + s, b + nn - s), 1e-7)

# 非正則な事前分布 e^{theta^2}：指数部の theta^2 の係数
for m in (1, 2, 3):
    coef = 1 - m / 2
    check("improper", (coef < 0) == (m >= 3))

# 例15.4：事後のオッズ 3^{2S-n}
for m in range(1, 8):
    for s in range(m + 1):
        r = (0.75 ** s * 0.25 ** (m - s)) / (0.25 ** s * 0.75 ** (m - s))
        close("odds", r, 3.0 ** (2 * s - m), 1e-8 * r)

# 反例15.5：g(0)=5 のとき事後分布は 1 の近くに集まる
for nn in (50, 100, 200):
    xbar = 5.0
    f = lambda t: math.exp(-nn * ((xbar - t) ** 2 - (xbar - 1) ** 2) / 2)
    low = integrate.quad(f, 0, 0.9, limit=200)[0]
    high = integrate.quad(f, 0.95, 1, limit=200)[0]
    check("jump bound", low <= math.exp(-nn * ((xbar - 0.9) ** 2 - (xbar - 1) ** 2) / 2))
    check("jump ratio", low / high < math.exp(-nn * 0.1 / 4 * (2 * (xbar - 1) + 0.15)) / 0.05 * 1.001)

# 反例15.9：遠くの積分の下界と近くの上界
rng_z = [(-1.5, 0.3), (0.0, 0.0), (0.7, -2.0)]
for nn in (10 ** 2, 10 ** 4, 10 ** 6):
    for z1, z2 in rng_z:
        nz = math.hypot(z1, z2)
        far = integrate.quad(lambda th: math.exp(-((z1) ** 2 + (z2 - math.sqrt(nn) / th) ** 2) / 2) * th ** -1.5 / 4,
                             math.sqrt(nn), np.inf)[0]
        check("far lower", far >= 0.5 * nn ** -0.25 * math.exp(-(nz + 1) ** 2 / 2) * (1 - 1e-8))
        near = 0.25 * math.sqrt(2 * math.pi / nn) * (stats.norm.cdf(math.sqrt(nn) - z1) - stats.norm.cdf(-math.sqrt(nn) - z1)) \
            * math.exp(-z2 ** 2 / 2)
        check("near upper", near <= 0.25 * math.sqrt(2 * math.pi / nn) * math.exp(-z2 ** 2 / 2) * (1 + 1e-12))
# 事前密度の全体の積分
close("prior mass", 0.25 * 2 + integrate.quad(lambda t: t ** -1.5 / 4, 1, np.inf)[0], 1.0, 1e-8)

# 反例15.14：theta*L*pi の積分は上端とともに発散（尤度は正の定数に近づく）
xbar, nn = 0.1, 20
I = lambda U: integrate.quad(lambda t: t * math.exp(-nn * (xbar - 2 - 1 / t) ** 2 / 2) * t ** -1.5 / 4, 1, U, limit=500)[0]
lim = math.exp(-nn * (xbar - 2) ** 2 / 2) / 4
ratio = (I(4e6) - I(1e6)) / (lim * 2 * (math.sqrt(4e6) - math.sqrt(1e6)))
close("mean divergence", ratio, 1, 0.02)

# 命題15.15：一様分布、平坦でない事前密度でも指数分布に近づく
th0 = 2.0
pi = lambda t: np.exp(-t) * t  # Ga(2,1)
tvs = []
for nn in (20, 200, 2000):
    M = th0 * nn / (nn + 1)
    u = np.linspace(0, 200, 400001)
    d = np.exp(-nn * np.log1p(u / (nn * M))) * pi(M + u / nn)
    d /= np.trapz(d, u)
    e = np.exp(-u / th0) / th0
    tvs.append(0.5 * np.trapz(np.abs(d - e), u))
check("uniform TV", tvs[0] > tvs[1] > tvs[2] and tvs[2] < 0.01)
# 一様分布の区間 [M+aM/n, M+bM/n] の被覆確率（有限の n の厳密な式）と極限 e^{-a}-e^{-b}
a_, b_ = -math.log(0.975), -math.log(0.025)
errs = [abs((nn / (nn + a_)) ** nn - (nn / (nn + b_)) ** nn - 0.95) for nn in (10 ** 2, 10 ** 4, 10 ** 6)]
check("uniform coverage", errs[0] > errs[1] > errs[2] and errs[2] < 1e-5)
# 系15.12(a)：正規分布 N(c, 1/I) の下側 alpha 分位点は c - z_alpha/sqrt(I)（z_alpha は上側の点）
for al in (0.025, 0.5, 0.9):
    close("quantile sign", stats.norm.ppf(al, 0.7, 0.5), 0.7 - stats.norm.isf(al) * 0.5, 1e-12)
# 演習A2の検定：Y=1{X>1/l0} の確率は e^{-l/l0} で、単調に減る
l0 = 1.7
for lam in (0.5, 1.7, 4.0):
    close("A2 test", stats.expon.sf(1 / l0, scale=1 / lam), math.exp(-lam / l0), 1e-12)
# 演習B2(3)：(1+s/(n x_max))^{-n} -> e^{-s/theta0}
close("B2 limit", (1 + 3.0 / (10 ** 7 * 2.0)) ** -(10 ** 7), math.exp(-3.0 / 2.0), 1e-6)

# BvM の中心と分散：正規の平均、事前 N(0,tau^2) の全変動は減る
prev = 1
for nn in (10, 100, 1000):
    xbar, th0, tau = 1.0, 1.0, 1.0
    mu = math.sqrt(nn) * (nn * xbar / (nn + tau ** -2) - th0)
    sd = math.sqrt(nn / (nn + tau ** -2))
    g = np.linspace(-12, 12, 200001)
    tv = 0.5 * np.trapz(np.abs(stats.norm.pdf(g, mu, sd) - stats.norm.pdf(g, math.sqrt(nn) * (xbar - th0), 1)), g)
    check("normal tv", tv < prev)
    prev = tv

# 例題15.1
close("Phi(.98)", stats.norm.sf(0.98), 0.1635, 5e-5)
close("coverage .673", 2 * stats.norm.cdf(0.98) - 1, 0.673, 5e-4)

# 命題15.16 と本文のベイズ因子


def bf(nn, z, tau=1.0):
    m0 = stats.norm.pdf(z / math.sqrt(nn), 0, 1 / math.sqrt(nn))
    m1 = stats.norm.pdf(z / math.sqrt(nn), 0, math.sqrt(tau ** 2 + 1 / nn))
    return m0 / m1


for nn in (100, 10000, 400):
    z = 1.96
    close("bf formula", bf(nn, z), math.sqrt(1 + nn) * math.exp(-z * z / 2 * nn / (1 + nn)), 1e-9 * bf(nn, z))
close("bf100", bf(100, 1.96), 1.50, 0.005)
close("bf10000", bf(10000, 1.96), 14.7, 0.05)
close("bf asym", bf(10 ** 8, 1.96) / (math.sqrt(10 ** 8) * stats.norm.pdf(1.96) / stats.norm.pdf(0)), 1, 1e-4)

# 演習 A1
close("A1 mean", 42 / 104, 0.404, 5e-4)
close("A1 sd", math.sqrt(0.4 * 0.6 / 100), 0.0490, 5e-5)
close("A1 lo", 0.4 - 1.96 * 0.0490, 0.304, 5e-4)
close("A1 hi", 0.4 + 1.96 * 0.0490, 0.496, 5e-4)
# A2
close("A2 mean", 65 / 33, 1.97, 5e-3)
close("A2 lo", 2 - 1.96 * 0.25, 1.51, 1e-9)
close("A2 hi", 2 + 1.96 * 0.25, 2.49, 1e-9)
# A3
close("A3 p", 2 * stats.norm.sf(2), 0.046, 5e-4)
close("A3 bf", bf(400, 2.0), 2.72, 0.005)
close("A3 post", bf(400, 2.0) / (1 + bf(400, 2.0)), 0.73, 0.005)
# B1
K = lambda t: 0.6 * math.log(0.6 / t) + 0.4 * math.log(0.4 / (1 - t))
close("B1 K34", K(0.75), 0.054, 5e-4)
close("B1 K14", K(0.25), 0.274, 5e-4)
# B2
close("B2 exact", 2 * 20 ** (1 / 50), 2.123, 5e-4)
close("B2 approx", 2 * (1 + math.log(20) / 50), 2.120, 5e-4)
close("B2 coverage", 1 - (20 ** (-1 / 7)) ** 7, 0.95, 1e-12)
# B3
dens = lambda x: 4 * x * math.exp(-2 * x)
close("B3 mean", integrate.quad(lambda x: x * dens(x), 0, np.inf)[0], 1, 1e-8)
close("B3 var", integrate.quad(lambda x: (x - 1) ** 2 * dens(x), 0, np.inf)[0], 0.5, 1e-8)
close("B3 cover", 2 * stats.norm.cdf(1.96 * math.sqrt(2)) - 1, 0.994, 5e-4)
# B4：第2種の誤りの上界
th0, eps, n_ = 2.0, 0.5, 200
bound = 4 * (th0 + eps) / (n_ * eps ** 2)
for th in [2.5, 3, 5, 20]:
    check("B4 upper", stats.poisson.cdf(math.floor(n_ * (th0 + eps / 2)), n_ * th) <= bound)
for th in [0.2, 1.0, 1.5]:
    check("B4 lower", stats.poisson.sf(math.ceil(n_ * (th0 - eps / 2)) - 1, n_ * th) <= bound)
# B5
close("B5", stats.norm.cdf(0.96) - stats.norm.cdf(-2.96), 0.830, 5e-4)
# C1：ベルヌーイとベータ事前分布で n Var(theta|X) -> theta0(1-theta0) = 1/I
errs = []
for nn in (10 ** 2, 10 ** 4, 10 ** 6):
    s = round(0.3 * nn)
    errs.append(abs(nn * stats.beta.var(2 + s, 8 + nn - s) - 0.21))
check("C1", errs[0] > errs[1] > errs[2] and errs[2] < 1e-5)
# C3：ずれた指数分布、事前 N(0,1)
th0 = 0.3
prev = 1
for nn in (10, 100, 1000):
    m = th0 + 1 / nn
    u = np.linspace(0, 60, 600001)
    d = np.exp(-u) * stats.norm.pdf(m - u / nn)
    d /= np.trapz(d, u)
    tv = 0.5 * np.trapz(np.abs(d - np.exp(-u)), u)
    check("C3 tv", tv < prev)
    prev = tv
# C4：有限母数の指数の速さ（P0 が Ber(0.6)、候補 0.25, 0.75）
p0 = 0.6
Kf = lambda t: p0 * math.log(p0 / t) + (1 - p0) * math.log((1 - p0) / (1 - t))
m = 10 ** 6
lr = (p0 * m * math.log(0.25 / 0.75) + (1 - p0) * m * math.log(0.75 / 0.25)) / m
close("C4", lr, -(Kf(0.25) - Kf(0.75)), 1e-9)

# 表15.3 の n=25, Be(1,1) を全標本の和で厳密に再計算し、実験の値と照合
T0, nn = 0.3, 25
g = np.linspace(0, 1, 40001)[1:-1]
sd = math.sqrt(T0 * (1 - T0) / nn)
tot = 0.0
for s in range(nn + 1):
    nor = stats.norm.pdf(g, s / nn, sd)
    out = stats.norm.cdf(0, s / nn, sd) + stats.norm.sf(1, s / nn, sd)
    tv = 0.5 * (np.trapz(np.abs(stats.beta.pdf(g, 1 + s, 1 + nn - s) - nor), g) + out)
    tot += stats.binom.pmf(s, nn, T0) * tv
close("table n=25 flat (exact vs sim)", tot, 0.0664, 0.004)
print("exact mean TV n=25 flat:", round(tot, 4))

# 例題15.2
close("pois sd", math.sqrt(0.03), 0.1732, 5e-5)
close("pois lo", 3 - 1.96 * 0.1732, 2.66, 5e-3)
close("pois hi", 3 + 1.96 * 0.1732, 3.34, 5e-3)
close("pois mean", 301 / 101, 2.980, 5e-4)
# 境界の反例：TV は Phi(-Delta) 以上
for d in (-1.0, 0.0, 1.0):
    g = np.linspace(-12, 12, 240001)
    q = stats.norm.pdf(g, d - 0.01, 1) * (g >= 0)
    q /= np.trapz(q, g)
    check("boundary tv", 0.5 * np.trapz(np.abs(q - stats.norm.pdf(g, d, 1)), g) >= stats.norm.cdf(-d) - 2e-3)
# pi(theta0)=0 の反例：全変動は |Delta|<=1 で 0 から離れる
for d in (-1.0, 0.0, 0.5, 1.0):
    g = np.linspace(-14, 14, 280001)
    q = np.abs(g) * stats.norm.pdf(g, d, 1)
    q /= np.trapz(q, g)
    check("pi zero tv", 0.5 * np.trapz(np.abs(q - stats.norm.pdf(g, d, 1)), g) > 0.1)

# §15.9 の n=10000 のベイズ因子（途中の丸め 6.825）
check("BF n=10000", abs(math.sqrt(10001) / math.exp(1.96 ** 2 / 2 * 10000 / 10001) - 14.65) < 0.01)
check("e^1.9206", abs(math.exp(1.96 ** 2 / 2 * 10000 / 10001) - 6.825) < 0.001)
# 命題15.13 の後：一様分布の (H4) の検定「c < X_(n) <= t0 でなければ棄却」の誤り
for t0, eps in ((1.0, 0.2), (2.0, 3.0)):
    c = t0 - min(eps, t0) / 2
    for n in (10, 100):
        acc = lambda th: max(0.0, min(t0, th) / th) ** n - max(0.0, min(c, th) / th) ** n
        check("unif type1", abs((1 - acc(t0)) - (c / t0) ** n) < 1e-12)
        check("unif type2 up", all(acc(t0 + eps + d) <= (t0 / (t0 + eps)) ** n for d in (0.0, 0.5, 5.0)))
        check("unif type2 down", all(acc(th) == 0 for th in np.linspace(1e-3, max(t0 - eps, 0), 20) if 0 < th <= t0 - eps))
print("failures:", len(FAIL))
sys.exit(1 if FAIL else 0)
