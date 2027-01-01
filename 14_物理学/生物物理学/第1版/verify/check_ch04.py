"""第4章（高分子とエントロピー弾性）の数値・反例・恒等式の検算。不一致なら非0で終わる。

本文の閉じた式は、総当たり、数値積分、差分法、行列指数関数、固有値の数値計算など
別の方法でも同じ値になることを確かめる。図の座標は原稿 parts/ch04.tex から読み取って照合する。
"""
import itertools
import math
import pathlib
import re

import numpy as np
from scipy.integrate import dblquad, quad, simpson
from scipy.linalg import eigh_tridiagonal, expm
from scipy.optimize import brentq, minimize_scalar
from scipy.special import i0e

TEX = (pathlib.Path(__file__).resolve().parent.parent / "parts" / "ch04.tex").read_text(encoding="utf-8")


def close(a, b, tol=1e-6, rel=True):
    scale = max(abs(b), 1e-300) if rel else 1.0
    assert abs(a - b) <= tol * scale, (a, b)


def coords(label):
    """図 label の直前の axis にある coordinates の組を読む。"""
    block = TEX[: TEX.index("\\label{" + label + "}")]
    block = block[block.rindex("\\begin{axis}"):]
    return [[(float(a), float(b)) for a, b in re.findall(r"\(([-\d.e+]+),([-\d.e+]+)\)", line)]
            for line in block.splitlines() if "coordinates {" in line]


def L(x):
    return 1 / math.tanh(x) - 1 / x


# ---- 自由連結鎖と相関のある鎖：6方向の総当たり ----
DIRS = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], float)


def r2_enum(N, trans):
    """初期一様、推移行列 trans の6方向の鎖の E|R|^2（総当たり）。"""
    tot = 0.0
    for seq in itertools.product(range(6), repeat=N):
        p = 1 / 6
        for i, j in zip(seq, seq[1:]):
            p *= trans[i, j]
        v = DIRS[list(seq)].sum(0)
        tot += p * v @ v
    return tot


def corr_formula(N, a):
    return N * (1 + a) / (1 - a) - 2 * a * (1 - a**N) / (1 - a) ** 2


indep = np.full((6, 6), 1 / 6)
for N in (1, 2, 5):
    close(r2_enum(N, indep), N)
for a in (0.3, 1 / 3, 0.8, -0.2):
    # E[t_{i+1}|過去]=a t_i：同じ向きを保つ重み a（a<0 は逆向き）と、一様な選び直し
    M = (1 - abs(a)) * indep + (a * np.eye(6) if a >= 0 else -a * np.eye(6)[[1, 0, 3, 2, 5, 4]])
    for i in range(6):
        close(np.linalg.norm(M[i] @ DIRS - a * DIRS[i]), 0, 1e-12, rel=False)
    for N in (2, 4, 6):
        close(r2_enum(N, M), corr_formula(N, a))
        close(sum(a ** abs(i - j) for i in range(N) for j in range(N)), corr_formula(N, a))
close(corr_formula(4, 1 / 3), 176 / 27)
close(corr_formula(1, 0.7), 1)
close(corr_formula(5, 1 - 1e-4), 25, 1e-3)
# 反例：独立を外す、平均0を外す
for N in (3, 7):
    close(np.mean([np.sum((N * d) ** 2) for d in DIRS]), N**2)
# 反例：決まったジグザグ
th = math.radians(40)
t = [np.array([1, 0]) if i % 2 == 0 else np.array([math.cos(th), math.sin(th)]) for i in range(200)]
close(t[3] @ t[4], math.cos(th))
close(t[2] @ t[4], 1)
assert np.linalg.norm(sum(t)) ** 2 / 200**2 > 0.8

# ---- ガウス鎖と厳密な密度（フーリエの反転の数値積分） ----
def p_fourier(R, N):
    f = lambda k: k * math.sin(k * R) * (math.sin(k) / k) ** N if k > 0 else 0.0
    val = sum(quad(f, k0, k0 + math.pi, epsabs=1e-14, epsrel=1e-10, limit=200)[0]
              for k0 in math.pi * np.arange(0, 60))
    return val / (2 * math.pi**2 * R)


def pG(R, N):
    return (3 / (2 * math.pi * N)) ** 1.5 * math.exp(-1.5 * R * R / N)


ratio = {s: pG(s * 20, 20) / p_fourier(s * 20, 20) for s in (0.2, 0.5, 0.8)}
close(ratio[0.2], 0.99, 0.01)
close(ratio[0.5], 1.3, 0.02)
close(ratio[0.8], 170, 0.05)
exact, gauss = coords("fig:04-gauss")
for s, v in exact:
    if 0.05 <= s <= 0.6:
        close(v, p_fourier(s * 20, 20), 2e-3)
for s, v in gauss:
    close(v, pG(s * 20, 20), 2e-3)
# N=20 の 0.9 は桁落ちするので、有理数の有限和（トレロアの式）で別に確かめる
from fractions import Fraction


def p_sum(r, N=20):
    tot = sum((-1) ** k * math.comb(N, k) * (N - 2 * k - r) ** (N - 2) for k in range(int((N - r) // 2) + 1))
    return float(tot / (2 ** (N + 1) * r * math.factorial(N - 2))) / math.pi


close(p_sum(Fraction(10)), p_fourier(10, 20), 1e-6)
close(pG(18, 20) / p_sum(Fraction(18)), 3e5, 0.01)
rs20 = [Fraction(i, 20) for i in range(1, 400)]
h20 = np.array([0.0] + [4 * math.pi * float(r) ** 2 * p_sum(r) for r in rs20] + [0.0])
tail = simpson(h20[200:], dx=0.05)
assert tail < 0.002, tail
close(simpson(h20, dx=0.05), 1, 1e-4)  # 密度の規格化

# ---- ラムダファージDNA ----
close(16400 / 106, 155, 0.01)
close(math.sqrt(16.4 * 0.106), 1.32, 0.01)
close(1.32 / 16.4, 0.08, 0.02)
close(3 * 4.14 / 1.74e6, 7.1e-6, 0.01)
close(3 * 4.14 / 1.74e6 * 1000, 0.0071, 0.01)
close(53 * 4.14, 219, 0.01)
close(4.14 / 53, 0.078, 0.01)
close(65 * 53 / 4.14, 800, 0.05)
close(math.sqrt(2 * 53 * 16400 - 2 * 53**2), 1316, 1e-3)
close(math.sqrt(2 / math.e), 0.858, 1e-3)
close(150 * 0.338, 50.7, 1e-3)
# 繊維の曲げ剛性と持続長の対応（要旨の2つの値が合う桁か。室温298 K）
kT298 = 1.380649e-23 * 298
close(2.2e-23 / kT298, 5200e-6, 0.05)
close(7.3e-26 / kT298, 17.7e-6, 0.01)

# ---- ゴム：アフィン変形の自由エネルギーを乱数なしの求積で ----
def dF(lam, stretch):
    # 各成分の分散 1/3（b^2 N=1）。ガウスの2次モーメントは厳密に 1/3
    return 1.5 * sum((s(lam) ** 2 - 1) / 3 for s in stretch)


uni = (lambda l: l, lambda l: l**-0.5, lambda l: l**-0.5)
bi = (lambda l: l, lambda l: l, lambda l: l**-2)
for lam in (0.7, 1.5, 3.0):
    h = 1e-5
    close((dF(lam + h, uni) - dF(lam - h, uni)) / (2 * h), lam - lam**-2, 1e-6)
    close((dF(lam + h, bi) - dF(lam - h, bi)) / (2 * h) / 2, lam - lam**-5, 1e-6)

# ---- 2つの集団：z の密度を数値の畳み込みで ----
def fz_half(N, m=4000):
    # u_i=(cos+1)/2 の和。格子幅 1/m の畳み込み（矩形の台形則）
    base = np.ones(m + 1)
    base[0] = base[-1] = 0.5
    base /= m
    d = base.copy()
    for _ in range(N - 1):
        n = len(d) + m
        nfft = 1 << int(math.ceil(math.log2(n)))
        d = np.fft.irfft(np.fft.rfft(d, nfft) * np.fft.rfft(base, nfft), nfft)[:n]
    i = int(round(0.75 * N * m))  # z/(Nb)=1/2
    dlog = (math.log(d[i + 1]) - math.log(d[i - 1])) / (2 / m)
    return -dlog / 2  # u=(z/b+N)/2 なので d/dz=(1/2b) d/du


for N, val in ((5, 1.55), (10, 1.67), (20, 1.73), (40, 1.76)):
    close(fz_half(N), val, 0.005)
close(1 / (2 - 1.0), 1.00)
xh = brentq(lambda x: L(x) - 0.5, 0.1, 10)
x9 = brentq(lambda x: L(x) - 0.9, 0.1, 100)
close(xh, 1.80, 0.003)
close(x9, 10.0, 1e-3)
close(x9 / xh, 5.6, 0.01)
e_force, e_n2, e_n10 = coords("fig:04-ens")
for s, x in e_force[1:]:
    close(L(x), s, 2e-3)
for s, x in e_n2:
    close(x, 1 / (2 - 2 * s), 2e-3)
for s, x in e_n10[1:]:
    u = 5 + 5 * Fraction(s).limit_denominator(1000)
    h = Fraction(1, 10**8)
    dens = lambda u: sum((-1) ** k * math.comb(10, k) * (u - k) ** 9 for k in range(11) if u > k)
    close(x, -float((dens(u + h) - dens(u - h)) / (2 * h) / dens(u)) / 2, 2e-3)

# ---- 自由連結鎖の力と伸び：球面の求積 ----
for x in (0.05, 1.0, 3.0, 12.0):
    Z = quad(lambda u: 0.5 * math.exp(x * u), -1, 1)[0]
    m1 = quad(lambda u: 0.5 * u * math.exp(x * u), -1, 1)[0] / Z
    m2 = quad(lambda u: 0.5 * u * u * math.exp(x * u), -1, 1)[0] / Z
    close(Z, math.sinh(x) / x)
    close(m1, L(x))
    close(m2 - m1**2, 1 / x**2 - 1 / math.sinh(x) ** 2, 1e-5)
    close((L(x + 1e-5) - L(x - 1e-5)) / 2e-5, m2 - m1**2, 1e-4)
close(L(1e-3), 1e-3 / 3 - 1e-9 / 45, 1e-8)
close(L(1), 0.313, 0.002)
close(L(3), 0.672, 0.002)
close(math.sqrt(4.14 * 8000 / 1.0), 182, 0.002)

# ---- 曲げの鎖 ----
for K in (0.5, 5.0, 100.0):
    w = lambda u: math.exp(K * (u - 1))
    pts = [1 - 40 / K] if K > 20 else None
    a = quad(lambda u: u * w(u), -1, 1, points=pts)[0] / quad(w, -1, 1, points=pts)[0]
    close(a, L(K))
close(L(100), 0.99, 1e-9)
close(-1 / math.log(0.99), 99.50, 1e-4)
close((1 + 0.99) / (1 - 0.99), 199)
Lp, s = 1.0, 1.7
errs = [abs(L(Lp / ds) ** int(round(s / ds)) - math.exp(-s / Lp)) for ds in (0.1, 0.01, 0.001)]
assert errs[0] > errs[1] > errs[2] and errs[2] < 3e-4, errs
# 3次元で3本の曲げの鎖：直接の2重積分で E[t1.t3]=L(K)^2
K = 2.0
num = quad(lambda u: u * math.exp(K * u), -1, 1)[0] / quad(lambda u: math.exp(K * u), -1, 1)[0]


def wlc(Lc, Lp=1.0):
    return 2 * Lp * Lc - 2 * Lp**2 * (1 - math.exp(-Lc / Lp))


for Lc in (0.05, 1.0, 20.0):
    val = dblquad(lambda s2, s1: math.exp(-abs(s1 - s2)), 0, Lc, 0, lambda s1: s1)[0] * 2
    close(val, wlc(Lc), 1e-8)
    ds = Lc / 200000
    a = L(1 / ds) if ds < 0.02 else None
    close(ds**2 * corr_formula(200000, a), wlc(Lc), 2e-3)
close(wlc(0.01) / 0.01**2, 1 - 0.01 / 3, 1e-4)
close(wlc(1000) / (2 * 1000), 1, 2e-3)
# 円弧の反例
rc, Lc = 1.0, 5.0
v = np.array([quad(lambda s: math.cos(s / rc), 0, Lc)[0], quad(lambda s: math.sin(s / rc), 0, Lc)[0]])
close(v @ v, 4 * rc**2 * math.sin(Lc / (2 * rc)) ** 2)
assert 4 * math.sin(math.pi / 2) ** 2 > 4 * math.sin(Lc / 2) ** 2

# ---- みみず鎖の力と伸び ----
def g_leg(F, n=200):
    l = np.arange(n)
    d = -l * (l + 1) / 2.0
    e = F * (l[:-1] + 1) / np.sqrt((2 * l[:-1] + 1) * (2 * l[:-1] + 3))
    return eigh_tridiagonal(d, e, select="i", select_range=(n - 1, n - 1))[0][0]


def ext_leg(F):
    h = 1e-5 * max(F, 1)
    return (g_leg(F + h) - g_leg(F - h)) / (2 * h)


def ext_disc(F, K, n=300):
    """離散の曲げの鎖の転送作用素（ガウス・ルジャンドル求積）。F=f Lp/kT、Δs=Lp/K。"""
    u, w = np.polynomial.legendre.leggauss(n)
    s = np.sqrt(1 - u * u)
    A = K * np.outer(s, s)
    base = np.exp(K * np.outer(u, u) + A - K) * i0e(A) * np.sqrt(np.outer(w, w))

    def loglam(F):
        d = np.exp(F / K * u / 2)
        return math.log(np.linalg.eigvalsh(base * np.outer(d, d))[-1])

    h = 1e-4
    return K * (loglam(F + h) - loglam(F - h)) / (2 * h)


ms = lambda s: 0.25 / (1 - s) ** 2 - 0.25 + s
rat = []
for s in np.linspace(0.05, 0.95, 91):
    F = brentq(lambda F: ext_leg(F) - s, 1e-6, 1000)
    rat.append((ms(s) / F, s))
rmax, smax = max(rat)
close(rmax, 1.17, 0.01)
close(smax, 0.56, 0.02)
for F in (0.3, 1.0, 5.0):
    z40, z80 = ext_disc(F, 40), ext_disc(F, 80)
    close(2 * z80 - z40, ext_leg(F), 2e-3)  # Δs→0 への外挿
fg, ffjc, fnum = coords("fig:04-fe")
for s, y in fg:
    close(y, 1.5 * s, 1e-3)
for s, y in ffjc:
    close(L(2 * y), s, 2e-3)
for s, y in fnum:
    close(ext_leg(y), s, 2e-3)
assert "0.25/(1-x)^2-0.25+x" in TEX
# 大きい力の漸近
for F in (100.0, 400.0):
    close(1 - ext_leg(F), 0.5 / math.sqrt(F), 0.05)
close(2 * quad(lambda q: 1 / (2.0 * q * q + 3.0), -np.inf, np.inf)[0] / (2 * math.pi), 1 / math.sqrt(6.0))

# ---- ラウス模型 ----
def lap(N, ring=False):
    M = 2 * np.eye(N) - np.eye(N, k=1) - np.eye(N, k=-1)
    if ring:
        M[0, -1] = M[-1, 0] = -1
    else:
        M[0, 0] = M[-1, -1] = 1
    return M


def modes(N):
    p = np.arange(N)
    n = np.arange(1, N + 1)
    U = math.sqrt(2 / N) * np.cos(np.outer(p, n - 0.5) * math.pi / N)
    U[0] = 1 / math.sqrt(N)
    nu = 4 * np.sin(p * math.pi / (2 * N)) ** 2
    return U, nu


U, nu = modes(9)
close(np.abs(U @ U.T - np.eye(9)).max(), 0, 1e-12, rel=False)
close(np.abs(lap(9) @ U.T - U.T * nu).max(), 0, 1e-12, rel=False)
cov = sum(np.outer(U[p], U[p]) / nu[p] for p in range(1, 9))  # kT/κ=1
close(cov[0, 0] + cov[-1, -1] - 2 * cov[0, -1], 8)


def msd_mode(N, n, t, D=1.0, w=1.0):
    U, nu = modes(N)
    tau = 1 / (w * nu[1:])
    return 2 * D * t / N + np.sum(U[1:, n - 1] ** 2 * 2 * D * tau * (-np.expm1(-t / tau)))


for N, n, t in ((5, 3, 0.7), (12, 1, 5.0)):
    M = lap(N)
    integ = quad(lambda s: expm(-s * M)[n - 1, n - 1], 0, t)[0]
    close(msd_mode(N, n, t), 2 * integ, 1e-8)
# 鏡像の式
def q(k, s, w=1.0):
    return quad(lambda th: math.cos(k * th) * math.exp(-2 * w * s * (1 - math.cos(th))), -math.pi, math.pi,
                limit=200)[0] / (2 * math.pi)


N, n, s = 6, 3, 4.0
img = sum(q(2 * N * k, s) + q(2 * n - 1 + 2 * N * k, s) for k in range(-4, 5))
close(img, expm(-s * lap(N))[n - 1, n - 1], 1e-8)
# 無限の鎖：t^{1/2}
for t, tol in ((1e2, 0.1), (1e4, 0.01)):
    g = lambda u: i0e(2 * u * u) * 2 * u  # s=u^2
    msd_inf = 2 * quad(g, 0, math.sqrt(t), limit=500)[0]
    close(msd_inf / (2 * math.sqrt(t / math.pi)), 1, tol)
    close(q(0, min(t, 100.0)), i0e(2 * min(t, 100.0)), 1e-8)
# 有限の N=101：中ほどの玉と端の玉
for t in (10.0, 100.0):
    mid, end = msd_mode(101, 51, t), msd_mode(101, 1, t)
    close(mid / (2 * math.sqrt(t / math.pi)), 1, 0.12 if t < 20 else 0.04)
    assert 1.3 < end / mid < 2
# 端の玉は2倍に近づく（収束は遅い）。q_s(1)=e^{-2s} I_1(2s) を使う
from scipy.special import i1e
rs = []
for t in (1e2, 1e4, 1e6):
    mid = quad(lambda u: i0e(2 * u * u) * 2 * u, 0, math.sqrt(t), limit=500)[0]
    one = quad(lambda u: i1e(2 * u * u) * 2 * u, 0, math.sqrt(t), limit=500)[0]
    rs.append((mid + one) / mid)
assert rs[0] < rs[1] < rs[2] < 2, rs
close(rs[2], 2, 0.001)
close(msd_mode(101, 51, 1e-3), 2e-3, 1e-3)
w101 = 1 / (4 * math.sin(math.pi / 202) ** 2)
close(w101, 1034, 1e-3)
slope = (msd_mode(101, 51, 1e6) - msd_mode(101, 51, 5e5)) / 5e5
close(slope, 2 / 101, 1e-6)
m1, = coords("fig:04-msd")
A101 = lap(101)
ev, EV = np.linalg.eigh(A101)
for t, v in m1:
    k = np.where(ev > 1e-10, -np.expm1(-ev * t) / np.where(ev > 1e-10, ev, 1), t)
    # 3次元の MSD/b^2 = 3*2D∫K/b^2、D=b^2 w/3
    close(v, 2 * np.sum(EV[50] ** 2 * k), 2e-3)
for line in ("{2*x}", "{2*sqrt(x/3.141592653589793)}", "{2*x/101}"):
    assert line in TEX
# 桁の例
kT = 1.380649e-23 * 300
gam = 6 * math.pi * 1e-3 * 50e-9
close(gam, 9.4e-10, 0.01)
close(kT / gam, 4.4e-12, 0.01)
kap = 3 * kT / (106e-9) ** 2
close(kap, 1.11e-6, 0.01)
close(kap / gam, 1.2e3, 0.03)
close(1 / (kap / gam * 4 * math.sin(math.pi / 310) ** 2), 2.1, 0.02)
close(kT / gam / 155, 0.028e-12, 0.02)

# ---- フローリー ----
for N in (1e3, 1e5):
    v, b = 0.7, 1.3
    r = minimize_scalar(lambda R: 1.5 * R * R / (N * b * b) + v * N * N / R**3, bounds=(1, 1e6), method="bounded",
                        options={"xatol": 1e-8}).x
    close(r, (v * N**3 * b * b) ** 0.2, 1e-4)

# ---- 演習 ----
# A1
close(1.38e-23 * 300 / 50e-9, 0.083e-12, 0.01)
close(math.sqrt(2 * 50 * 16400 - 2 * 50**2), 1280, 0.002)
k = 3 * 4.14 / (2 * 50 * 16400)
close(k, 7.6e-6, 0.01)
close(k * 2000, 0.015, 0.02)
close(k * 2000 * 50 / 4.14, 0.183, 0.01)
close(ms(2000 / 16400), 0.196, 0.01)
close(ms(2000 / 16400) / (k * 2000 * 50 / 4.14), 1.07, 0.01)
# A4
close(ms(0.5), 1.25)
close(ms(0.9), 25.65)
close(1.25 * 4.14 / 50, 0.10, 0.04)
close(25.65 * 4.14 / 50, 2.12, 0.01)
close(10 * 4.14 / 100, 0.414)
# B2
d = lambda z: quad(lambda a: (2 - abs(z - a)) / 4 / 2 if abs(z - a) < 2 else 0.0, -1, 1, points=[z] if abs(z) < 1 else None)[0]
for z in (0.0, 0.4, 0.9):
    close(d(z), (3 - z * z) / 8, 1e-8)
# B3
for x in (1e-2, 30.0):
    var = 1 / x**2 - 1 / math.sinh(x) ** 2
    close(1 / var, 3 if x < 1 else x * x, 1e-3)
# B5
U, nu = modes(3)
close(np.abs(nu - [0, 1, 3]).max(), 0, 1e-12, rel=False)
for t in (0.2, 2.0):
    close(msd_mode(3, 1, t), 2 * t / 3 + (1 - math.exp(-t)) + (1 - math.exp(-3 * t)) / 9)
    close(msd_mode(3, 2, t), 2 * t / 3 + 4 / 9 * (1 - math.exp(-3 * t)))
# C1
def rg2(Lc):
    return Lc / 3 - 1 + 2 / Lc - 2 / Lc**2 * (1 - math.exp(-Lc))


for Lc in (0.3, 2.0, 30.0):
    close(rg2(Lc), quad(lambda u: (Lc - u) * wlc(u), 0, Lc)[0] / Lc**2, 1e-8)
close(rg2(0.01) / (0.01**2 / 12), 1, 0.01)
close(rg2(1e4) / (1e4 / 3), 1, 1e-3)
# C2
N, a1, c1, eps = 6, 1.0, 1.7, 2.0
for f in (0.5, eps / 0.7, 5.0):
    Zs = [(sum(s) * (c1 - a1) + N * a1, math.exp(f * (sum(s) * (c1 - a1) + N * a1) - eps * sum(s)))
          for s in itertools.product((0, 1), repeat=N)]
    Z = sum(w for _, w in Zs)
    m = sum(z * w for z, w in Zs) / Z
    var = sum(z * z * w for z, w in Zs) / Z - m * m
    p = 1 / (1 + math.exp(-(f * (c1 - a1) - eps)))
    close(m, N * (a1 + (c1 - a1) * p))
    close(var, N * (c1 - a1) ** 2 * p * (1 - p))
    assert var <= N * (c1 - a1) ** 2 / 4 + 1e-9
# C3
for N in (5, 12):
    M = lap(N, ring=True)
    C = np.linalg.pinv(M)
    for m in range(1, N):
        close(C[0, 0] + C[m, m] - 2 * C[0, m], m * (N - m) / N, 1e-9)
    close(np.sort(np.linalg.eigvalsh(M))[1], 4 * math.sin(math.pi / N) ** 2)
close((4 * math.sin(math.pi / 2000) ** 2) / (4 * math.sin(math.pi / 1000) ** 2), 0.25, 1e-4)

# ---- 密度の使える範囲：p_G/p と exp(N(I-3u^2/2)) ----
def I_rate(u):
    x = brentq(lambda x: L(x) - u, 1e-6, 100)
    return u * x - math.log(math.sinh(x) / x), x


for u in (0.05, 0.1):
    close(I_rate(u)[0], 1.5 * u**2 + 9 / 20 * u**4, 1e-4)
    close(I_rate(u)[1] / (3 * u) - 1, 3 * u * u / 5, 0.02)  # 力の相対的なずれ
for N, u in ((40, 0.3), (80, 0.3), (80, 0.5)):
    r = Fraction(int(round(N * u)))
    exact_log = math.log(pG(float(r), N) / p_sum(r, N))
    I, x = I_rate(u)
    Lp_ = 1 / x**2 - 1 / math.sinh(x) ** 2
    saddle = N * (I - 1.5 * u * u) + 0.5 * math.log(Lp_) + math.log(u / x) + 1.5 * math.log(3)  # 前の係数まで
    assert abs(exact_log - saddle) < 2 / N, (N, u, exact_log, saddle)
close(9 / 20 * 1e4 * 0.2**4, 7.2)
close(math.exp(1e4 * (I_rate(0.2)[0] - 1.5 * 0.04)), 1.6e3, 0.1)

# ---- 図4.3 左：隣との角がすべて40度 ----
zz = [(0, 0), (1.213, 0.302), (1.948, 1.313), (3.161, 1.615), (4.285, 1.067)]
assert all("(%s,%s)" % p in TEX for p in zz[1:])
ang = [math.degrees(math.atan2(q[1] - p[1], q[0] - p[0])) for p, q in zip(zz, zz[1:])]
for x, y in zip(ang, ang[1:]):
    close(abs(y - x), 40, 0.2, rel=False)

# ---- 伸びの寄与と D1 ----
close(1 - brentq(lambda s: ms(s) - 30 * 50 / 4.14, 0.5, 0.999999), 0.026, 0.03)
close(30 / 1100, 0.027, 0.02)
a_d, c_d = 0.5 * math.sqrt(4.14 / 50), 0.001
close(a_d, 0.1439, 1e-3)
for (f1, f2), sa, sc in (((1, 4), 1.18, 0.319), ((4, 16), 2.36, 0.080)):
    X = np.array([[f1**-0.5, -f1], [f2**-0.5, -f2]])
    cov = np.linalg.inv(X.T @ X)
    close(math.sqrt(cov[0, 0]), sa, 0.01)
    close(math.sqrt(cov[1, 1]), sc, 0.01)
close(2 * 1.178 * 0.001 / a_d, 0.016, 0.03)
close(2 * 2.356 * 0.001 / a_d, 0.033, 0.02)
close(0.319 * 0.001 / c_d, 0.32, 0.01)
for f, ratio_lp in ((4, 1.12), (16, 3.24)):
    y = a_d * f**-0.5 - c_d * f
    close((a_d / (y * math.sqrt(f))) ** 2, ratio_lp, 0.01)
v1 = 1 - brentq(lambda s: ms(s) - 50 / 4.14, 0.5, 0.999999)
close(v1, 0.1476, 2e-4)
dlt = []
for f, num, mod in ((1, 0.14411, 0.14387), (4, 0.07196, 0.07194)):
    yn = 1 - ext_leg(f * 50 / 4.14)
    close(yn, num, 1e-4)
    close(a_d / math.sqrt(f), mod, 1e-4)
    dlt.append(yn - a_d / math.sqrt(f))
close(dlt[0] / 0.001, 0.24, 0.02)
close((v1 - (1 - ext_leg(50 / 4.14))) / 0.001, 3.5, 0.02)
# the answer uses the values printed in the problem (5 decimals)
bias = np.linalg.solve(np.array([[1.0, -1.0], [0.5, -4.0]]),
                       [0.14411 - 0.14387, 0.07196 - 0.07194])
close(bias[0], 0.00027, 0.03)
close(bias[1], 0.000029, 0.05)
close(bias[0] / (1.178 * 0.001), 0.23, 0.03)
close(bias[1] / (0.319 * 0.001), 0.09, 0.02)

print("check_ch04: OK")
