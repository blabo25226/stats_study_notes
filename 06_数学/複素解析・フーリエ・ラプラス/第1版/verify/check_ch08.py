"""第8章「フーリエ変換」の本文と解答に出る数値・恒等式・反例を assert で確かめる。

使い方: python verify/check_ch08.py          （不一致があれば AssertionError で非0終了）
        python verify/check_ch08.py figure   （検算に加えて、図 figs/ch08_inversion.pdf と figs/ch08_fft.pdf を作り直す）

乱数は使わない。積分は mpmath の数値積分、閉じた式の変形は sympy で確かめる。
有限の点・有限の n, ε で調べるだけなので、一般の主張や極限の証明の代わりにはならない。

数値実験（決定論的。比べる理論値と合否の基準）
  実験1 FFT とガウス関数：e^{-x²/2}、x_0=-L/2。理論は「誤差の最大値 ≒ hat f(π/h) = sqrt(2π) exp(-π²/(2h²))」。
        窓が L>=16 で、理論値が 1e-12 より大きい h では、比が 1±0.01 なら合格。h=0.25 では丸め誤差（1e-13 以下）。
        誤差は h のべきで減るのではないので、両対数の傾きでは判定しない。
  実験2 壊れる条件：位相を掛けない（誤差が最大値 sqrt(2π) を超える）、h=1 で cos5x を含む関数（山が 5-2π に折り返す）、
        （h=0.25 の山の位置は N で変わる。本文と図の 5.0 は N=256、5.11 は N=64）、
        窓が短い（L=4。誤差が窓の外の積分と 10% 以内で合う）、コーシー分布（ξ=0 の不足分が 4/(πL) と 1% 以内で合う）。
"""
import pathlib
import platform
import sys

import mpmath as mp
import numpy as np
import sympy as sp

mpf, pi, sqrt, exp, inf = mp.mpf, mp.pi, mp.sqrt, mp.exp, mp.inf
mp.mp.dps = 20
q = mp.quad


def near(a, b, tol=1e-12):
    assert abs(a - b) <= tol, (a, b, tol)


def rd(a, s):
    """a を丸めると本文の数字 s になる"""
    digits = len(s.split(".")[1]) if "." in s else 0
    assert abs(mpf(a) - mpf(s)) <= mpf(10) ** (-digits) * mpf("0.5001"), (mp.nstr(mpf(a), 10), s)


def cut(f, x, lo=-12, hi=12, n=24, extra=()):
    """∫ f(y) e^{-i x y} dy（速く減る f）"""
    pts = sorted(set([mpf(lo) + (mpf(hi) - lo) * k / n for k in range(n + 1)] + [mpf(e) for e in extra]))
    return q(lambda y: f(y) * exp(-1j * x * y), pts)


def ft_exp(f, x, L=60):
    """±60 までの和。e^{-|x|} の形の関数用（0 で分ける）"""
    return cut(f, x, -L, L, 60, extra=(0,))


XI = [mpf("0.3"), mpf("-1.7"), mpf("4.1")]

# ---------- 1. 規約の換算表：N(μ,σ²) で全行を確かめる ----------
mu, s2 = mpf("0.7"), mpf("1.3")
p = lambda x: exp(-((x - mu) ** 2) / (2 * s2)) / sqrt(2 * pi * s2)
hp = lambda z: exp(-1j * mu * z - s2 * z**2 / 2)
for z in XI:
    near(cut(p, z), hp(z))                                      # この冊
    near(cut(p, -z), exp(1j * mu * z - s2 * z**2 / 2))          # 特性関数 = hat p(-t)
    near(cut(p, 2 * pi * z), exp(-2j * pi * mu * z - 2 * pi**2 * s2 * z**2))  # 周波数 = hat p(2πν)
    # 逆変換：この冊（1/2π）、周波数（係数なし）、特性関数（e^{-itx}、1/2π）
    near(cut(hp, -z, -14, 14) / (2 * pi), p(z))
    near(q(lambda v: hp(2 * pi * v) * exp(2j * pi * v * z), mp.linspace(-3, 3, 13)), p(z))
    near(cut(lambda t: hp(-t), z, -14, 14) / (2 * pi), p(z))
    near(cut(lambda t: hp(-t), -z, -14, 14) / (2 * pi), p(-z))  # 特性関数を e^{+itx} で戻すと -X の密度
near(mp.diff(lambda t: hp(-t), 0), 1j * mu, 1e-10)
near(mp.diff(hp, 0), -1j * mu, 1e-10)
gf = lambda v: hp(2 * pi * v)                                   # 周波数の規約：原点の値は同じ1、微分係数は -2πi E[X]
near(gf(0), 1); near(mp.diff(gf, 0), -2j * pi * mu, 1e-10)
for F_, d_ in ((lambda z: mpf("1.6") / (mpf("1.6") + 1j * z), -1j), (lambda z: mpf("1.6") / (mpf("1.6") - 1j * z), 1j),
               (lambda z: mpf("1.6") / (mpf("1.6") + 2j * pi * z), -2j * pi)):
    near(F_(0), 1); near(mp.diff(F_, 0), d_ / mpf("1.6"), 1e-10)       # A2(1)

# ---------- 2. 3つの変換、操作の対応、微分 ----------
lap = lambda x: exp(-abs(x))
hlap = lambda z: 2 / (1 + z**2)
for z in XI:
    near(q(lambda x: exp(-1j * z * x), [-1, 0, 1]), 2 * mp.sin(z) / z)
    near(ft_exp(lap, z), hlap(z))
    lam = mpf("1.6")
    near(q(lambda x: lam * exp(-(lam + 1j * z) * x), mp.linspace(0, 40, 41)), lam / (lam + 1j * z))
    a, c = mpf("0.9"), mpf("-1.4")
    near(cut(lambda x: lap(x - a), z, -50, 50, 50, (a,)), exp(-1j * a * z) * hlap(z))
    near(cut(lambda x: exp(1j * a * x) * lap(x), z, -50, 50, 50, (0,)), hlap(z - a))
    near(ft_exp(lambda x: lap(x / c), z, 80), abs(c) * hlap(c * z))
    # 微分：f' = -sgn e^{-|x|} の変換は 2iξ/(1+ξ²)、-ixf の変換は hat f'
    near(ft_exp(lambda x: -mp.sign(x) * lap(x), z), 2j * z / (1 + z**2))
    near(ft_exp(lambda x: -1j * x * lap(x), z), mp.diff(hlap, z), 1e-10)
    s = mpf("0.6")
    near(cut(lambda x: exp(-x * x / (2 * s)), z), sqrt(2 * pi * s) * exp(-s * z * z / 2))
    # A1
    near(cut(lambda x: exp(-2 * abs(x - 3)), z, -40, 40, 80, (3,)), 4 * exp(-3j * z) / (4 + z**2))
    near(ft_exp(lambda x: x * lap(x), z), -4j * z / (1 + z**2) ** 2)
    near(ft_exp(lambda x: mp.cos(2 * x) * lap(x), z), 1 / (1 + (z - 2) ** 2) + 1 / (1 + (z + 2) ** 2))
    near(cut(lambda x: lam / 2 * exp(-lam * abs(x - a)), -z, -40, 40, 80, (a,)), exp(1j * a * z) * lam**2 / (lam**2 + z**2))
    near(cut(lambda x: exp(-pi * x * x), z), exp(-z * z / (4 * pi)))                    # A2(2)
# 従属の例：X=Y なら φ_{X+Y}(t)=e^{-2t²}≠e^{-t²}
assert exp(mpf(-2)) != exp(mpf(-1))

# ---------- 3. 反転：重み付き、跳び、コーシー、e^{-t⁴} ----------
ncdf = mp.ncdf
ind_conv = lambda x, e: ncdf((x + 1) / sqrt(e)) - ncdf((x - 1) / sqrt(e))   # 1_{[-1,1]} * K_ε
for e in (mpf("0.25"), mpf("0.04")):
    for x in (mpf(0), mpf(1), mpf("1.2")):
        lhs = cut(lambda z: (2 * mp.sinc(z)) * exp(-e * z * z / 2), -x, -45, 45, 90) / (2 * pi)
        near(lhs, ind_conv(x, e), 1e-10)
near(ind_conv(mpf(1), mpf("1e-4")), mpf("0.5"), 1e-12)
SR = lambda x, R: (mp.si(R * (1 + x)) + mp.si(R * (1 - x))) / pi
for x, lim in ((mpf("0.4"), 1), (mpf(1), mpf("0.5")), (mpf("1.5"), 0)):
    near(SR(x, mpf(10) ** 5), lim, 1e-4)
near(q(lambda z: 2 * mp.sinc(z) * mp.cos(z * mpf("0.4")), mp.linspace(0, 20, 21)) / pi, SR(mpf("0.4"), 20))
near(mp.si(pi) / pi + mpf("0.5"), mpf("1.0895"), 5e-5)
# 行き過ぎ。R→∞ の値は 1/2+Si(π)/π=1.0895。初めは R=8 も「1.085〜1.095」と書いたが、R=8 では反対側の跳びの影響で
# 1.066 となり成り立たなかった。反対側の跳びの寄与は Si(R(1+x))/π で、部分積分より |Si(y)-π/2|<=2/y だから、
# 行き過ぎた値と 1.0895 の差は 2/(πR) 以下のはずである。これを条件にする（本文の主張も R が大きい場合）。
top = [max(SR(1 - pi * k / (20 * R), R) for k in range(1, 41)) for R in (8, 32, 128, 512)]
gap = [abs(v - (mpf("0.5") + mp.si(pi) / pi)) for v in top]
rd(top[0], "1.066")
assert all(g_ <= 2 / (pi * R) for g_, R in zip(gap, (8, 32, 128, 512))), top
for x in (mpf("0.5"), mpf(2)):   # コーシー：∫ e^{ixξ}/(π(1+ξ²)) dξ = e^{-|x|}
    v = 2 * mp.quadosc(lambda z: mp.cos(x * z) / (pi * (1 + z * z)), [0, inf], omega=x)
    near(v, exp(-x), 1e-10)
near(q(lambda x: lam / 2 * exp(-lam * abs(x)), mp.linspace(-40, 40, 81)), 1)
near(q(lambda x: x * x * lam / 2 * exp(-lam * abs(x)), mp.linspace(-40, 40, 81)), 2 / lam**2)
ts = np.array([0.0, 0.35, 0.7])      # e^{-t⁴} は正定値でない：負の固有値をもつ行列の例
assert np.linalg.eigvalsh(np.exp(-(ts[:, None] - ts[None, :]) ** 4)).min() < -1e-3
assert np.linalg.eigvalsh(np.exp(-(ts[:, None] - ts[None, :]) ** 2)).min() > 0

# ---------- 4. 熱核（B4 の移流つきも）を記号計算で確かめる ----------
x, y, t, D, v = sp.symbols("x y t D v", positive=True)
k = sp.exp(-x**2 / (4 * D * t)) / sp.sqrt(4 * sp.pi * D * t)
assert sp.simplify(sp.diff(k, t) - D * sp.diff(k, x, 2)) == 0
assert sp.simplify(sp.diff(k, t) / k - (x**2 / (4 * D * t**2) - 1 / (2 * t))) == 0
u = k.subs(x, x - y - v * t)
assert sp.simplify(sp.diff(u, t) + v * sp.diff(u, x) - D * sp.diff(u, x, 2)) == 0
assert sp.integrate(x**2 * sp.exp(-x**2 / (4 * D * t)) / sp.sqrt(4 * sp.pi * D * t), (x, 0, sp.oo)) * 2 == 2 * D * t

# ---------- 5. プランシュレル、sinc、L² でない例 ----------
near(2 * q(lambda x: exp(-2 * x), [0, inf]) * 2 * pi, 2 * q(lambda z: hlap(z) ** 2, [0, 1, inf]), 1e-12)
sin2 = 2 * (q(lambda z: mp.sinc(z) ** 2, mp.linspace(0, 40, 41)) + mpf(1) / 80 - mp.quadosc(lambda z: mp.cos(2 * z) / (2 * z * z), [40, inf], omega=2))
near(sin2, pi, 1e-10)
sin4 = 2 * q(lambda z: mp.sinc(z) ** 4, mp.linspace(0, 400, 401))
near(sin4, 2 * pi / 3, 2 * mpf(1) / (3 * 400**3) + 1e-12)
for z, val in ((mpf("0.5"), pi), (mpf(2), 0), (mpf(1), pi / 2)):     # ∫_{-R}^{R} sin x/x e^{-iξx} dx
    R = mpf(10) ** 5
    near(mp.si(R * (1 + z)) + mp.si(R * (1 - z)), val, 1e-4)
near(2 * q(lambda x: 1 / (1 + x), mp.linspace(0, 50, 51)), 2 * mp.log(51))
# x^{-1/2} on (0,1)：|hat f|² の積分が対数で増える（|hat f|² ~ π/|ξ|）
hf = lambda z: q(lambda w: 2 * exp(-1j * z * w * w), mp.linspace(0, 1, 40))
near(abs(hf(mpf(300))) ** 2 * 300 / pi, 1, 0.08)

# ---------- 6. 演習B・C・D ----------
a, c = mpf("0.8"), mpf("1.5")
cau = lambda w: c / (pi * (c * c + (w - a) ** 2))
near(2 * q(lambda w: c / (pi * (c * c + w * w)), [0, c]), mpf("0.5"))   # P(|Y|>1)=1/2
near(q(cau, [-inf, a, inf]), 1)
for z in (mpf("0.6"), mpf(2)):
    tz = q(lambda w: (1 - w) * 2 * mp.cos(z * w), [0, 1])
    near(tz, (2 * mp.sin(z / 2) / z) ** 2)
    near((2 * mp.sin(z / 2) / z) ** 2 / (2 * pi), (1 - mp.cos(z)) / (pi * z**2))
f2 = lambda w: max(2 - abs(w), 0) / mpf(4)                              # B3(3)
near(q(f2, [-2, 0, 2]), 1)
for z in XI:
    near(q(lambda w: f2(w) * exp(-1j * z * w), [-2, 0, 2]), mp.sinc(z) ** 2)
# C1：ガウス関数で等号、他の関数で不等号
A2 = q(lambda w: w * w * exp(-w * w), mp.linspace(-9, 9, 19)); B2 = q(lambda w: 2 * pi * w * w * exp(-w * w), mp.linspace(-9, 9, 19))
near(A2 * B2, pi**2 / 2); near(q(lambda w: exp(-w * w), mp.linspace(-9, 9, 19)) ** 2 * pi / 2, pi**2 / 2)
g = lambda w: w * exp(-w * w / 2); gp = lambda w: (1 - w * w) * exp(-w * w / 2)
I = lambda F: q(F, mp.linspace(-10, 10, 21))
assert I(lambda w: w * w * g(w) ** 2) * 2 * pi * I(lambda w: gp(w) ** 2) > pi / 2 * I(lambda w: g(w) ** 2) ** 2 * 1.5
ch = lambda w: exp(-(mpf(1) / 2 + 1j / 2) * w * w)                      # κ が実数でないと等号にならない
chp = lambda w: -(1 + 1j) * w * ch(w)
assert I(lambda w: w * w * abs(ch(w)) ** 2) * 2 * pi * I(lambda w: abs(chp(w)) ** 2) > pi / 2 * I(lambda w: abs(ch(w)) ** 2) ** 2 * 1.5
# C2：閉じた式、直接計算（1点での平均2乗誤差を積分）、展開、最小点
M = lambda b, n: (1 - 2 / sqrt(1 + b * b / 2) + 1 / sqrt(1 + b * b) + (1 / b - 1 / sqrt(1 + b * b)) / n) / (2 * sqrt(pi))
Nd = lambda w, var: exp(-w * w / (2 * var)) / sqrt(2 * pi * var)
for b, n in ((mpf("0.4"), 50), (mpf(1), 7)):
    near(q(lambda z: (1 - exp(-b * b * z * z / 2)) ** 2 * exp(-z * z) + exp(-b * b * z * z) * (1 - exp(-z * z)) / n,
           mp.linspace(-24, 24, 49)) / (2 * pi), M(b, n), 1e-10)
    # E p_n = N(0,1+b²)、E K² = N(·;0,b²/2 の畳み込み)/(2√π b)
    bias2 = I(lambda w: (Nd(w, 1 + b * b) - Nd(w, 1)) ** 2)
    var = I(lambda w: (Nd(w, 1 + b * b / 2) / (2 * sqrt(pi) * b) - Nd(w, 1 + b * b) ** 2) / n)
    near(bias2 + var, M(b, n), 1e-10)
bs = sp.symbols("b", positive=True)
ser = sp.series(1 - 2 / sp.sqrt(1 + bs**2 / 2) + 1 / sp.sqrt(1 + bs**2), bs, 0, 6).removeO()
assert sp.expand(ser - sp.Rational(3, 16) * bs**4) == 0
n = 10**8
b_opt = mp.findroot(lambda b: mp.diff(lambda w: M(w, n), b), (mpf(4) / (3 * n)) ** mpf("0.2"))
near(b_opt / (mpf(4) / (3 * n)) ** mpf("0.2"), 1, 0.01)
# C3：指数分布（中心化）で sup|p_n - 正規密度| が減る。可積分性は r=2 で成り立つ
xs = np.linspace(-4, 6, 2001)
sup = []
for n in (4, 16, 64, 256):
    w = n + np.sqrt(n) * xs
    lg = np.where(w > 0, (n - 1) * np.log(np.where(w > 0, w, 1)) - w - float(mp.loggamma(n)), -np.inf)
    sup.append(np.abs(np.sqrt(n) * np.exp(lg) - np.exp(-xs**2 / 2) / np.sqrt(2 * np.pi)).max())
assert all(1.7 < sup[i] / sup[i + 1] < 2.6 for i in range(3)), sup       # n^{-1/2} の速さ
# D1：安定分布の定数、裾、折り返しの速さ
calpha = lambda al: mp.gamma(1 + al) * mp.sin(pi * al / 2) / pi
for al in (mpf("0.5"), mpf(1), mpf("1.5")):
    val = q(lambda w: 2 * mp.sin(w / 2) ** 2 / w ** (1 + al), mp.linspace(0, 1, 5)) + 1 / al - mp.quadosc(lambda w: mp.cos(w) / w ** (1 + al), [1, inf], omega=1)
    near(val, 1 / (2 * calpha(al)), 1e-4)
rd(calpha(mpf("1.5")), "0.299")
for w, s in ((10, "0.331"), (20, "0.310"), (40, "0.303")):
    v15 = mp.quadosc(lambda z: exp(-z ** mpf("1.5")) * mp.cos(z * w), [0, inf], omega=w) / pi
    rd(v15 * mpf(w) ** mpf("2.5"), s)
def stable(al, dz, w, Z=60.0):
    z = np.arange(-round(Z / dz), round(Z / dz) + 1) * dz
    return (np.exp(-np.abs(z) ** al) * np.cos(z * w)).sum() * dz / (2 * np.pi)
er = [stable(1.0, d, 0.0) - 1 / np.pi for d in (0.2, 0.1, 0.05)]
assert all(3.8 < er[i] / er[i + 1] < 4.2 for i in range(2)), er          # 2^{1+α}=4
p15 = float(mp.gamma(1 + 1 / mpf("1.5")) / pi)                          # p_{1.5}(1,0)=Γ(1+1/α)/π
er = [stable(1.5, d, 0.0) - p15 for d in (0.2, 0.1, 0.05)]
assert all(5.4 < er[i] / er[i + 1] < 6.0 for i in range(2)), er          # 2^{1+α}=5.66
for al, s in ((2.5, "-0.0075"), (4.0, "-0.0298")):                     # α>2 では p_α(1,x) が負になる点がある
    rd(min(stable(al, 0.05, w, 12.0) for w in np.arange(0, 8, 0.1)), s)

# ---------- 7. FFT ----------
def ft(f, N, h, phase=True):
    """式 (8-fft)：h e^{-iξ_k x_0} F_k を ξ の昇順で返す"""
    x0 = -N * h / 2
    xi = 2 * np.pi * np.fft.fftfreq(N, h)
    F = h * np.fft.fft(f(x0 + h * np.arange(N)))
    if phase:
        F = F * np.exp(-1j * xi * x0)
    o = np.argsort(xi)
    return xi[o], F[o]


gau = lambda w: np.exp(-w * w / 2)
Gau = lambda z: np.sqrt(2 * np.pi) * np.exp(-z * z / 2)
err = lambda N, h, **kw: (lambda r: np.abs(r[1] - Gau(r[0])).max())(ft(gau, N, h, **kw))

# DFT の定義（和を直接計算）と numpy の一致
fj = gau(np.arange(8) - 3.0) + 0.1j * np.arange(8)
Fk = np.array([sum(fj[j] * np.exp(-2j * np.pi * j * kk / 8) for j in range(8)) for kk in range(8)])
assert np.allclose(Fk, np.fft.fft(fj)) and np.allclose(fj, np.array([sum(Fk * np.exp(2j * np.pi * j * np.arange(8) / 8)) / 8 for j in range(8)]))

# 実験1（本文の表）
for h, N, shown, pred in ((2, 16, "7.30e-01", "7.30e-01"), (1.5, 16, "2.80e-01", "2.80e-01"), (1, 16, "1.80e-02", "1.80e-02"),
                          (0.75, 24, "3.88e-04", "3.88e-04"), (0.5, 32, "6.71e-09", "6.71e-09")):
    e, g0 = err(N, h), Gau(np.pi / h)
    assert N * h >= 16 and abs(e / g0 - 1) < 0.01, (h, e, g0)
    assert f"{e:.2e}" == shown and f"{g0:.2e}" == pred, (h, e, g0)
assert err(64, 0.25) < 1e-14 and f"{Gau(np.pi/0.25):.1e}" == "1.3e-34"

# 折り返しの命題：h=1.5 で FFT は A(ξ)=Σ hat f(ξ+2πm/h)
xi, F = ft(gau, 16, 1.5)
A = sum(Gau(xi + 2 * np.pi * m / 1.5) for m in range(-6, 7))
assert np.abs(F - A).max() < 1e-13 and abs(A[0] / Gau(np.pi / 1.5) - 2) < 1e-6
for j in range(4):                                                       # 式 (8-alias)
    AA = lambda z: mp.fsum(sqrt(2 * pi) * exp(-((z + 2 * pi * m / mpf("1.5")) ** 2) / 2) for m in range(-6, 7))
    near(q(lambda z: AA(z) * mp.cos(z * j * mpf("1.5")), mp.linspace(-pi / mpf("1.5"), pi / mpf("1.5"), 9)) / (2 * pi), exp(-(j * mpf("1.5")) ** 2 / 2), 1e-12)
# 連続でなく（(H1) も）(H2) も成り立たない 1_{[-1,1]}（端点は 1/2 とする）：折り返しは h の1乗でしか減らない
box = lambda w: np.where(np.abs(w) < 1 - 1e-9, 1.0, np.where(np.abs(w) < 1 + 1e-9, 0.5, 0.0))
eb = []
for h in (0.25, 0.125, 0.0625):
    xi, F = ft(box, round(16 / h), h)
    eb.append(np.abs(F - 2 * np.sinc(xi / np.pi)).max())
assert all(1.7 < eb[i] / eb[i + 1] < 2.3 for i in range(2)), eb

# 実験2（壊れる条件）
e = err(64, 0.25, phase=False)
assert f"{e:.2f}" == "4.64" and e > np.sqrt(2 * np.pi)
xi, F = ft(gau, 64, 0.25, phase=False)
assert np.allclose(F, Gau(xi) * (-1.0) ** np.round(xi * 16 / (2 * np.pi)))
wav = lambda w: gau(w) * np.cos(5 * w)
Wav = lambda z: (Gau(z - 5) + Gau(z + 5)) / 2
xi, F = ft(wav, 256, 0.25)
assert np.abs(F - Wav(xi)).max() < 1e-12 and f"{abs(xi[np.abs(F).argmax()]):.1f}" == "5.0"
xi, F = ft(wav, 64, 0.25)                                                # N=64 では ξ_k の間隔 0.39 が粗い
assert f"{abs(xi[np.abs(F).argmax()]):.2f}" == "5.11" and f"{2*np.pi/16:.2f}" == "0.39" and f"{2*np.pi/64:.1f}" == "0.1"
for N in (64, 256):
    xi, F = ft(wav, N, 1.0)
    pk = abs(xi[np.abs(F).argmax()])
    # 山は ±(2π-5)=±1.283 に折り返し、2つが重なって頂上は z = c tanh(cz)（c=2π-5）の解へずれる。N を増やしても 5 には戻らない
    zc = float(mp.findroot(lambda w: w - (2 * pi - 5) * mp.tanh((2 * pi - 5) * w), 1.2))
    assert abs(pk - zc) <= np.pi / N + 1e-9 and 1.15 < zc < 1.18, (pk, zc)
    if N == 64:
        assert f"{pk:.2f}" == "1.18"
rd(5 - 2 * pi, "-1.28"); rd(pi, "3.14")
e, out = err(16, 0.25), float(2 * sqrt(2 * pi) * (1 - ncdf(2)))
assert f"{e:.3f}" == "0.117" and f"{out:.3f}" == "0.114" and abs(e / out - 1) < 0.1
rd(1 - ncdf(2), "0.0228"); rd(mpf("2.5066") * 2 * mpf("0.0228"), "0.114")
cauchy = lambda w: 1 / (np.pi * (1 + w * w))
xi, F = ft(cauchy, 1000, 0.1)
F0 = F[np.abs(xi).argmin()].real
assert f"{F0:.3f}" == "0.987" and abs((1 - F0) / (4 / (np.pi * 100)) - 1) < 0.01 and f"{4/(np.pi*100):.4f}" == "0.0127"
xi, F = ft(cauchy, 4000, 0.025)
assert abs(F[np.abs(xi).argmin()].real - F0) < 1e-4                       # h を小さくしても直らない

print("check_ch08: all passed; python", platform.python_version(), "numpy", np.__version__, "mpmath", mp.__version__, "sympy", sp.__version__)


# ---------- 図 ----------
def figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.special import ndtr, sici
    plt.rcParams.update({"mathtext.fontset": "cm", "font.family": ["BIZ UDGothic"], "font.size": 8.5, "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False})
    figs = pathlib.Path(__file__).resolve().parent.parent / "figs"
    figs.mkdir(exist_ok=True)
    blue, org, red, gray = "#1F4E79", "#B35C00", "#A12A2A", "#777777"

    fig, (a, b) = plt.subplots(1, 2, figsize=(6.4, 2.4), sharey=True)
    w = np.linspace(-0.2, 2.0, 1601)
    for ax in (a, b):
        ax.plot([-0.2, 1], [1, 1], color=gray, lw=1); ax.plot([1, 2], [0, 0], color=gray, lw=1)
        ax.plot([1, 1], [0, 1], color=gray, lw=0.8, ls=":"); ax.set_xlabel("$x$"); ax.set_xlim(-0.2, 2)
    for R, c, ls in ((8, org, "--"), (40, blue, "-")):
        a.plot(w, (sici(R * (1 + w))[0] + sici(R * (1 - w))[0]) / np.pi, color=c, ls=ls, lw=1.2, label=f"$S_R$, $R={R}$")
    for e, c, ls in ((0.04, org, "--"), (0.0025, blue, "-")):
        b.plot(w, ndtr((w + 1) / np.sqrt(e)) - ndtr((w - 1) / np.sqrt(e)), color=c, ls=ls, lw=1.2, label=rf"$f*K_\varepsilon$, $\varepsilon={e}$")
    b.plot([1], [0.5], "o", color=red, ms=4)
    a.set_ylim(-0.15, 1.2); a.legend(frameon=False, fontsize=8, loc="upper right"); b.legend(frameon=False, fontsize=8, loc="upper right")
    fig.tight_layout(); fig.savefig(figs / "ch08_inversion.pdf"); plt.close(fig)

    fig, (a, b) = plt.subplots(1, 2, figsize=(6.4, 2.6))
    z = np.linspace(-6, 6, 601)
    a.plot(z, Gau(z), color=gray, lw=1.2, label=r"正しい変換$\hat f$")
    xi, F = ft(gau, 64, 0.25)
    m = np.abs(xi) < 6
    a.plot(xi[m], F.real[m], "o", ms=4, mfc="none", color=blue, label="3つの補正をしたFFT")
    xi, F = ft(gau, 64, 0.25, phase=False)
    a.plot(xi[m], F.real[m], "x", ms=4, color=red, label="位相を忘れたFFT")
    a.set_ylim(-3, 5.6); a.set_xlabel(r"$\xi$"); a.legend(frameon=False, fontsize=8, loc="upper left", ncol=1)
    z = np.linspace(-9, 9, 901)
    b.axvspan(-np.pi, np.pi, color="#dddddd", lw=0)
    b.plot(z, np.abs(Wav(z)), color=gray, lw=1.2, label=r"$|\hat f|$")
    xi, F = ft(wav, 256, 0.25); m = np.abs(xi) < 9
    b.plot(xi[m][::2], np.abs(F[m])[::2], "o", ms=3, mfc="none", color=blue, label="$h=0.25$")
    xi, F = ft(wav, 64, 1.0)
    b.plot(xi[::2], np.abs(F)[::2], "s", ms=3, color=org, label="$h=1$")
    b.set_ylim(0, 1.55); b.set_xlabel(r"$\xi$"); b.legend(frameon=False, fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, columnspacing=1.0, handletextpad=0.4)
    fig.tight_layout(); fig.savefig(figs / "ch08_fft.pdf"); plt.close(fig)
    print("figures written to", figs)


if sys.argv[1:] == ["figure"]:
    figure()
