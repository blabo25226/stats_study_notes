"""第6章「漸近展開」の本文と解答に出る数値・恒等式・反例を assert で確かめる。

使い方: python verify/check_ch06.py          （不一致があれば AssertionError で非0終了）
        python verify/check_ch06.py figure   （検算に加えて、図 figs/ch06_numeric.pdf を作り直す）

乱数は使わない。積分は mpmath の数値積分（多倍長）で求め、公式と比べる。二重井戸の表だけは台形則で求め、
1つの温度で mpmath の値と照合する。
有限の λ、β、n で調べるだけなので、極限の主張の証明の代わりにはならない。
漸近の主張は、母数を増やしたときに誤差が理論どおりの速さで減るかで調べる。

数値実験（決定論的。比べる理論値と合否の基準は次のとおり）
  実験1 最適な打ち切り：S(x)=∫e^{-t}/(1+xt)dt の部分和の誤差 r_N。理論（命題「最適な打ち切り」）は
        r_N < N! x^N <= e^2 x^{-1/2} e^{-1/x}（N=floor(1/x)）。すべての N で成り立てば合格。
        失敗条件：N を 1/x より大きくすると誤差が増えること。
  実験2 二重井戸：T(x_c)/T_K → 1、T(x_b)/T_K → 1/2、T(x_c)/T(x_b) → 2（定理「クラマースの公式」）。
        1次の補正 1+(3/2)kT との差が (kT)^2 の 5 倍以上 12 倍以下（kT<=0.03）なら合格。
        失敗条件：βΔU=1.67 と 2.5 で公式の誤差が 20% を超えること。
        （初めは「βΔU<=2.5 なら 20% を超える」と書いたが、βΔU=1 の誤差は 18% で成り立たなかった。
          比は温度を上げると 1.26 付近で頭打ちになり、その後 1 を横切って下がる。比が 1 に近いだけでは
          公式が正しいとは言えないので、条件を上のように直し、本文にもこのことを書いた。）
  打ち切り誤差：z の下端は -4 とする（e^{-β(U(-4)-U(-1))} は最大の kT=0.25 でも e^{-200} 以下）。
"""
import pathlib
import platform
import sys
from math import comb, factorial

import mpmath as mp
import numpy as np
import sympy as sp

mpf, pi, sqrt, exp, log, gamma, inf = mp.mpf, mp.pi, mp.sqrt, mp.exp, mp.log, mp.gamma, mp.inf
mp.mp.dps = 20
q = mp.quad


def near(a, b, tol):
    assert abs(a - b) <= tol, (mp.nstr(a, 12), mp.nstr(b, 12), tol)


def rd(a, s):
    """a を丸めると本文の数字 s になる（最後の桁の 0.5 単位＋わずかな余裕）"""
    digits = len(s.split(".")[1]) if "." in s else 0
    assert abs(a - mpf(s)) <= mpf(10) ** (-digits) * mpf("0.5001"), (mp.nstr(a, 10), s)


# ---------- 1. S(x)：等式、剰余の評価、最適な打ち切り ----------
def S(x):
    return q(lambda t: exp(-t) / (1 + x * t), [0, 1, 5, 20, 60, 200])


def partial(x, N):
    return mp.fsum((-1) ** n * mp.factorial(n) * x**n for n in range(N))


with mp.workdps(40):
    for x in (mpf(1) / 5, mpf(1) / 10, mpf(1) / 20, mpf(1) / 7 + mpf(1) / 100):
        s, best = S(x), int(mp.floor(1 / x))
        for N in range(0, 30):
            r = (-1) ** N * (s - partial(x, N))
            assert 0 < r < mp.factorial(N) * x**N
        bounds = [mp.factorial(N) * x**N for N in range(60)]
        near(min(bounds), bounds[best], mpf(10) ** -30)
        assert bounds[best] <= exp(2) / sqrt(x) * exp(-1 / x)
    x = mpf(1) / 10
    rd(S(x), "0.91563")
    rd(partial(x, 5), "0.9164")
    rd(mp.factorial(10) * x**10 * 10**4, "3.6")
    rd(abs(S(x) - partial(x, 10)) * 10**4, "1.8")
    rd(abs(S(x) - partial(x, 20)) * 10**3, "8.0")
    rd(abs(S(mpf(1) / 20) - partial(mpf(1) / 20, 20)) * 10**8, "1.1")
    for N in range(1, 200):  # N! <= e sqrt(N)(N/e)^N
        assert mp.factorial(N) <= exp(1) * sqrt(N) * (mpf(N) / exp(1)) ** N * (1 + mpf(10) ** -30)
    # 演習D2：r_N/(N! x^N) = 1/2 - 1/(8N)+O(N^-2) と表
    tab = {10: ("1.8", "4.4", "1.2", 4, 6, 7), 20: ("1.1", "1.4", "1.8", 8, 10, 12), 40: ("3.4", "2.1", "1.3", 17, 19, 21)}
    for N, (a, b, c, i, j, k) in tab.items():
        x = mpf(1) / N
        s, p, B = S(x), partial(x, N), mp.factorial(N) * x**N
        ratio = abs(s - p) / B
        assert abs(ratio - (mpf(1) / 2 - mpf(1) / (8 * N))) < mpf(1) / N**2 / 10
        rd(abs(s - p) * mpf(10) ** i, a)
        rd(abs(s - p - (-1) ** N * B / 2) * mpf(10) ** j, b)
        rd(abs(s - p - (-1) ** N * B * (mpf(1) / 2 - mpf(1) / (8 * N))) * mpf(10) ** k, c)

# ---------- 2. ワトソンの補題 ----------
# 係数つきの一般の例：f=t^{-1/2}/(1+t)（α=1/2, m=1）。剰余が λ^{-s_N} の定数倍以下
for lam in (20, 80, 320):
    val = 2 * q(lambda u: exp(-lam * u * u) / (1 + u * u), [0, .1, .5, 1, 4])
    for N in (1, 2, 3):
        approx = mp.fsum((-1) ** n * gamma(n + mpf(1) / 2) * mpf(lam) ** (-(n + mpf(1) / 2)) for n in range(N))
        assert abs(val - approx) <= gamma(N + mpf(1) / 2) * mpf(lam) ** (-(N + mpf(1) / 2))
# 反例 (H1) を外す：λ log λ ∫ → 1（対数の速さなので単調な接近だけを見る）
v = [lam * log(lam) * q(lambda s: exp(-s) / (log(lam) - log(s)), [0, .01, 1, 5, 20, 50]) / lam
     for lam in (mpf(10) ** 3, mpf(10) ** 6, mpf(10) ** 12, mpf(10) ** 24)]
assert all(abs(a - 1) > abs(b - 1) for a, b in zip(v, v[1:])) and abs(v[-1] - 1) < 0.02
# 例題：Q(3)
Q = lambda x: mp.erfc(x / sqrt(2)) / 2
near(Q(3), exp(-mpf(9) / 2) / sqrt(2 * pi) * q(lambda t: exp(-3 * t - t * t / 2), [0, 1, 4, 12]), 1e-15)
coef = [(-1) ** n * mpf(factorial(2 * n)) / (2**n * factorial(n)) for n in range(8)]
assert [int(c) for c in coef[:5]] == [1, -1, 3, -15, 105]
pre = 1 / (mpf("2.7183") ** 4 * mpf("1.6487") * mpf("2.5066") * 3)
rd(mpf("2.7183") ** 4 * mpf("1.6487"), "90.02"); rd(pre, "0.001477")
sums = [mp.fsum(coef[n] * mpf(3) ** (-2 * n) for n in range(N)) for N in range(1, 8)]
rd(sums[3], "0.9053"); assert abs(sums[4] - mpf("0.9213")) < 1e-4
assert 0.001337 < pre * sums[3] < Q(3) < pre * sums[4] < 0.001362
near(mpf(105) / 3**8, mpf(945) / 3**10, 1e-18)
true = Q(3) / (exp(-mpf(9) / 2) / (3 * sqrt(2 * pi)))
assert all((true - a) * (true - b) < 0 for a, b in zip(sums, sums[1:]))

# ---------- 3. ラプラスの方法：4 つの場合 ----------
L = mpf(100)
k0 = q(lambda x: exp(-L * (mp.cosh(x) - 1)), [0, .1, .3, 1, 3])
rd(2 * k0 / sqrt(2 * pi / L), "0.9988")
rd(q(lambda x: exp(-L * mp.sinh(x)), [0, .01, .05, .3, 2]) * L, "0.9999")
rd(2 * q(lambda x: exp(-L * (mp.cosh(x) - 1 - x * x / 2)), [0, .3, 1, 2, 4]) / (2 * gamma(mpf(5) / 4) * (24 / L) ** mpf("0.25")), "0.9959")
# 反例：公式の 2 倍（λ=400）
lam = 400
half = 2 * q(lambda x: exp(-lam * x * x / (1 + x**4)) / (1 + x * x), [0, .05, .2, 1])
outer = 2 * q(lambda x: exp(-lam * x * x / (1 + x**4)) / (1 + x * x), [1, 5, 20, 100, 1000, inf])
near(half, outer, 1e-10); assert abs((half + outer) / sqrt(pi / lam) - 2) < 0.01
# 平らな最小点：e^{-1/x}。log λ ∫ → 1
flat = [log(l) * q(lambda x: exp(-l * exp(-1 / x)) if x > 0 else 1, [0, 1 / log(l) / 2, 1 / log(l), 2 / log(l), 1]) for l in (mpf(10) ** 4, mpf(10) ** 8, mpf(10) ** 16)]
assert abs(flat[0] - 1) > abs(flat[1] - 1) > abs(flat[2] - 1) and abs(flat[2] - 1) < 0.05

# ---------- 4. 1次の補正（記号計算と数値） ----------
h, s = sp.symbols("h s")
p2 = sp.symbols("p2", positive=True)
p3, p4, p5, g0, g1, g2, g3 = sp.symbols("p3 p4 p5 g0 g1 g2 g3")
Psi = h * p3 * s**3 / 6 + h**2 * p4 * s**4 / 24 + h**3 * p5 * s**5 / 120
ser = sp.expand((g0 + h * g1 * s + h**2 * g2 * s**2 / 2 + h**3 * g3 * s**3 / 6) * (1 - Psi + Psi**2 / 2 - Psi**3 / 6))
mom = lambda n: 0 if n % 2 else sp.factorial2(n - 1) / p2 ** sp.Rational(n, 2) if n else 1


def gauss(e):
    return sp.simplify(sum(c * mom(m[0]) for m, c in sp.Poly(e, s).terms()))


assert gauss(ser.coeff(h, 1)) == 0 and gauss(ser.coeff(h, 3)) == 0
C1 = g2 / (2 * p2) - g1 * p3 / (2 * p2**2) + g0 * (5 * p3**2 / (24 * p2**3) - p4 / (8 * p2**2))
assert sp.simplify(gauss(ser.coeff(h, 2)) - C1) == 0
assert C1.subs({g0: 1, g1: 0, g2: 0, p2: 1, p3: -2, p4: 6}) == sp.Rational(1, 12)
# g と φ が非対称な例で O(λ^-2)：φ=x-log(1+x), g=e^{x/2}
C = C1.subs({g0: 1, g1: sp.Rational(1, 2), g2: sp.Rational(1, 4), p2: 1, p3: -2, p4: 6})
err = []
for lam in (50, 100, 200):
    val = q(lambda x: exp(x / 2 - lam * (x - log(1 + x))), [-1, -.5, -.2, 0, .2, .5, 1, 4])
    err.append(val / sqrt(2 * pi / lam) - 1 - mpf(sp.Rational(C).p) / sp.Rational(C).q / lam)
assert all(3.6 < a / b < 4.4 for a, b in zip(err, err[1:]))
# スターリング
lead = sqrt(20 * pi) * mpf(10) ** 10 * exp(-10)
rd(lead, "3598696"); rd(lead * (1 + mpf(1) / 120), "3628685")
rd((1 - lead / factorial(10)) * 100, "0.8"); rd((1 - lead * (1 + mpf(1) / 120) / factorial(10)) * 100, "0.003")
near(q(lambda z: z * exp(1 - z), [0, 1, 10, 60]), mp.e, 1e-12)
# |x|^3：補正は -2 sqrt(2/π)/sqrt(λ)
for lam, tol in ((10**4, .06), (10**6, .006)):
    val = 2 * q(lambda u: exp(-u * u / 2 - u**3 / sqrt(lam)), [0, 1, 3, 12]) / sqrt(2 * pi)
    near((val - 1) * sqrt(lam), -2 * sqrt(2 / pi), tol * 2)

# ---------- 5. 周辺尤度と BIC ----------
assert comb(20, 10) == 184756
ex = mpf(factorial(10)) ** 2 / factorial(21); near(ex, mpf(1) / (21 * 184756), 1e-20)
lap = mpf(2) ** -20 * sqrt(pi / 40)
rd(ex * 10**7, "2.577"); rd(lap * 10**7, "2.673"); rd(ex / lap, "0.964"); rd(sqrt(pi / 40), "0.2802")
near(1 - mpf(96) / (8 * 16 * 20), 0.9625, 1e-15)
# 演習B4：ポアソン（x̄=θ0=2）。-2log m - BIC → 2θ0 - log(2πθ0)
dev = []
for n in (50, 500, 5000):
    s_ = 2 * n
    d = -2 * (mp.loggamma(s_ + 1) - (s_ + 1) * log(n + 1)) + 2 * (-s_ + s_ * log(2)) - log(n)
    dev.append(abs(d - (4 - log(4 * pi))))
assert dev[0] > dev[1] > dev[2] and dev[2] < 1e-3
# 定理6.12 の後の境界の例：N(θ,1)、Θ=[0,∞)、θ0=0、w=e^{-θ}、標本平均 0。式(6.11) の右辺の 1/2 倍で、log n の係数は 1 のまま
bd_ = []
for n in (10**2, 10**4, 10**6):
    m_ = q(lambda u: exp(-u / sqrt(mpf(n)) - u * u / 2), [0, 1, 4, 12]) / sqrt(mpf(n))  # m_n / e^{l_n(0)}
    bd_.append((m_ / sqrt(2 * pi / n), -2 * log(m_) - log(n)))
assert all(abs(a[0] - .5) > abs(b[0] - .5) for a, b in zip(bd_, bd_[1:])) and abs(bd_[-1][0] - .5) < 1e-3
near(bd_[-1][1], -log(2 * pi) + 2 * log(2), 2e-3)
# 演習C3：2 つの表示の一致と、主要項・定数項
for n in (100, 10**4, 10**6):
    K2 = q(lambda z: -log(z) * exp(-n * z * z / 2), [0, 1 / sqrt(mpf(n)), 5 / sqrt(mpf(n)), min(1, 12 / sqrt(mpf(n)))])
    near(sqrt(n) * K2, sqrt(pi / 2) / 2 * (log(n) + mp.euler + log(2)), 1e-6)
    if n == 100:
        inner = lambda x: sqrt(pi / (2 * n)) / x * mp.erf(x * sqrt(mpf(n) / 2)) if x > 0 else mpf(1)
        near(K2, q(inner, [0, .05, .2, 1]), 1e-9)

# ---------- 6. クラマースの公式 ----------
U = lambda x: x**4 / 4 - x**2 / 2


def T(kT, end):
    b = 1 / mpf(kT)
    pts = [-4, -2, -1.5, -1, -.5, 0, .5]
    F = lambda y: q(lambda z: exp(-b * (U(z) + mpf(1) / 4)), [p for p in pts if p < y] + [y])
    return b * exp(b / 4) * q(lambda y: exp(b * U(y)) * F(y), [-1, -.5, 0, .5, 1] if end else [-1, -.5, 0])


def T_grid(kT, end, n=500_000):
    """台形則（刻み 1e-5、[-4,1]）。内側の積分は累積和で求める"""
    x = np.linspace(-4, 1, n + 1); dx = 5 / n; b = 1 / kT
    e = np.exp(-b * (x**4 / 4 - x**2 / 2 + .25))
    F = np.concatenate([[0], np.cumsum(e[1:] + e[:-1]) * dx / 2])
    i, j = 3 * n // 5, (n if end else 4 * n // 5)  # x=-1 と x=1 または 0
    y = np.exp(b * (x[i:j + 1] ** 4 / 4 - x[i:j + 1] ** 2 / 2)) * F[i:j + 1]
    return b * exp(mpf(b) / 4) * float(y.sum() - (y[0] + y[-1]) / 2) * dx


mp.mp.dps = 15
rd(2 * pi / sqrt(2), "4.443")
rows = {.25: ("0.476", "1.182", "2.486"), .15: ("0.547", "1.256", "2.296"), .1: ("0.569", "1.224", "2.150"), .05: ("0.549", "1.107", "2.016"),
        .03: ("0.527", "1.054", "2.001"), .02: ("0.517", "1.034", "2.000"), .01: ("0.508", "1.016", "2.000")}
ratios = {}
for kT, r in rows.items():
    K = 2 * pi / sqrt(2) * exp(1 / (4 * mpf(kT)))
    a, c = T_grid(kT, False), T_grid(kT, True)
    if kT == .05:  # 別の方法（mpmath の入れ子の求積）と照合する
        near(T(kT, False) / a, 1, 1e-7); near(T(kT, True) / c, 1, 1e-7)
    ratios[kT] = (float(a / K), float(c / K))
    print(f"kT={kT}: beta*dU={.25/kT:.3g} top {float(a/K):.4f} other well {float(c/K):.4f} ratio {float(c/a):.4f}")
    rd(a / K, r[0]); rd(c / K, r[1]); rd(c / a, r[2])
    if kT <= .03:
        assert 5 < (c / K - 1 - 1.5 * kT) / kT**2 < 12
    if kT in (.15, .1):
        assert c / K - 1 > 0.2
x_ = sp.symbols("x")
Us = x_**4 / 4 - x_**2 / 2
d = lambda k, p: sp.diff(Us, x_, k).subs(x_, p)
Ca = sp.Rational(5) * d(3, -1) ** 2 / (24 * d(2, -1) ** 3) - d(4, -1) / (8 * d(2, -1) ** 2)
Cb = sp.Rational(5) * d(3, 0) ** 2 / (24 * abs(d(2, 0)) ** 3) + d(4, 0) / (8 * d(2, 0) ** 2)
assert Ca == Cb == sp.Rational(3, 4)
# (H4) だけを外した例：z<=-1 を U=-1/4+(1/4)p(-1-z)（p=4t^2-2t^3-3t^4+2t^5, 0<=t<=1）、z<=-2 を U=U(0)=0 に替える。
# C^2 級で左へ行くほど高いので (H1) は成り立ち、z<=-2 では e^{-βU}=1 なので積分は発散する
t_ = sp.symbols("t")
p_ = 4 * t_**2 - 2 * t_**3 - 3 * t_**4 + 2 * t_**5
assert [sp.diff(p_, t_, k).subs(t_, 0) / 4 for k in range(3)] == [0, d(1, -1), d(2, -1)]
assert [sp.diff(p_, t_, k).subs(t_, 1) for k in range(3)] == [1, 0, 0]
assert sp.expand(sp.diff(p_, t_) - 2 * t_ * (1 - t_) ** 2 * (4 + 5 * t_)) == 0  # 0<t<1 で正
# 演習C1(4)：U''(0)=-1, U'''(0)=2c の非対称な障壁で κ=-sqrt(2/π)·2c/3
c = mpf("0.3")
ks = []
for b in (mpf(10) ** 4, mpf(10) ** 6):
    f = lambda s: exp(-s * s / 2 - c * s**3 / (3 * sqrt(b)) + s**4 / (4 * b))
    ks.append((q(f, [0, 1, 3, 12]) / sqrt(pi / 2) - 1) * sqrt(b))
near(ks[1], -sqrt(2 / pi) * 2 * c / 3, 2e-3); assert abs(ks[0] - ks[1]) < 0.02
# 演習B5
rd(mpf("2.7183") ** 2, "7.389"); rd(mpf("7.389") / mpf("1.2"), "6.16")
E, l_ = sp.symbols("E l", positive=True)
Ub = E * (3 * (x_ / l_) ** 2 - 2 * (x_ / l_) ** 3)
assert sp.simplify(sp.diff(Ub, x_) - 6 * E * x_ * (l_ - x_) / l_**3) == 0
assert sp.simplify(sp.diff(Ub, x_, 2).subs(x_, 0) - 6 * E / l_**2) == 0 and sp.simplify(sp.diff(Ub, x_, 2).subs(x_, l_) + 6 * E / l_**2) == 0


# 演習D1：G(M)
def G(M):
    M = mpf(M); r = sqrt(M)
    f = lambda s: exp(M * s - s**3 / 12) * sqrt(pi / s) / 2 * mp.erfc(sqrt(s) * (-r - s / 2))
    return q(f, [0, .01, .1, .5, 1, max(2 * r, 1.5), 2 * max(2 * r, 1), 3 * max(2 * r, 1), 6 * max(2 * r, 1) + 8])


GK = lambda M: pi / sqrt(mpf(M)) * exp(4 * mpf(M) ** 1.5 / 3)
y0, z0 = sp.symbols("eta zeta")
assert sp.expand((y0**3 - z0**3) / 3 - (y0 - z0) * (y0 - (y0 - z0) / 2) ** 2 - (y0 - z0) ** 3 / 12) == 0
direct = q(lambda y: exp(y - y**3 / 3) * q(lambda z: exp(-z + z**3 / 3), [-9, -4, -1, y] if y > -1 else [-9, -4, y]), [-1, 0, 1, 2, 3, 4])
tail = G(1) - direct; assert 0 < tail < mpf(1) / 3.5  # y>4 の寄与は約 1/4
for M, b, r in ((.5, "0.47", "0.933"), (1, "1.33", "1.142"), (1.5, "2.45", "1.145"), (2, "3.77", "1.104"), (2.5, "5.27", "1.071"), (3, "6.93", "1.050"), (4, "10.7", "1.030")):
    rd(4 * mpf(M) ** 1.5 / 3, b); rd(G(M) / GK(M), r)
assert G(2.1) / GK(2.1) < 1.1 < G(2) / GK(2); rd(4 * mpf(2.1) ** 1.5 / 3, "4.1"); rd(mpf(5) / 24 / 8, "0.026")
full = lambda M: q(lambda s: sqrt(pi / s) * exp(M * s - s**3 / 12), [0, .01, .1, 1, 3, 5, 12])
near(full(0), sqrt(pi) / 3 * mpf(12) ** (mpf(1) / 6) * gamma(mpf(1) / 6), 1e-8); rd(full(0), "4.976")
assert abs(full(4) / GK(4) - 1) < 0.04
# (3)：下端を -∞ に替えた差の評価と、1 次の補正 5/(24 M^{3/2})
r_ = sp.symbols("r", positive=True)
ph, gg = r_**3 / 12 - r_, r_ ** sp.Rational(-1, 2)
at2 = lambda e, k: sp.diff(e, r_, k).subs(r_, 2)
c1 = C1.subs({g0: at2(gg, 0), g1: at2(gg, 1), g2: at2(gg, 2), p2: at2(ph, 2), p3: at2(ph, 3), p4: at2(ph, 4)})
assert at2(ph, 0) == sp.Rational(-4, 3) and at2(ph, 1) == 0 and sp.simplify(c1 / at2(gg, 0)) == sp.Rational(5, 24)
rem = []
for M in (1, 4, 8, 16):
    # 加えた部分を直接計算する（η<-√M の積分は erfc で表せる）
    add = q(lambda s: exp(M * s - s**3 / 12) * sqrt(pi / s) / 2 * mp.erfc(sqrt(s) * (sqrt(mpf(M)) + s / 2)), [0, .01, .1, .5, 1, 3, 8])
    assert 0 < add <= q(lambda s: sqrt(pi / s) / 2 * exp(-sqrt(mpf(M)) * s * s), [0, .01, .1, .5, 1, 3, 8])
    if M <= 4:
        near((full(M) - G(M)) / add, 1, 1e-6)
    pts = [0, .01, .1, 1, sqrt(mpf(M)), 2 * sqrt(mpf(M)), 3 * sqrt(mpf(M)), 4 * sqrt(mpf(M)) + 3]
    gt = q(lambda s: sqrt(pi / s) * exp(M * s - s**3 / 12), pts)
    rem.append(abs((gt - add) / GK(M) - 1 - mpf(5) / 24 / mpf(M) ** 1.5) * mpf(M) ** 3)
assert max(rem[1:]) < 1  # O(M^-3)

# ---------- 7. 停留位相法・鞍点近似 ----------
near(q(lambda r: exp(1j * mp.pi / 4 - r * r), [0, 1, 4, 9]), sqrt(pi) / 2 * exp(1j * pi / 4), 1e-12)
# φ=cosh x（c=0 は最小、φ''=1）、[-1,2]、g=1/(1+x)…端点を含まないよう g=e^{-x}
for sign in (1, -1):
    res = []
    for lam in (40, 160, 640):
        n = max(8, lam // 4)
        val = q(lambda x: exp(-x + sign * 1j * lam * mp.cosh(x)), mp.linspace(-1, 2, n * 3 + 1))
        res.append(abs(val - exp(sign * 1j * (lam + pi / 4)) * sqrt(2 * pi / lam)) * lam)
    assert max(res) < 5  # O(1/λ)
lam = 2000  # 退化した停留点 x^3
val = 2 * q(lambda x: mp.cos(lam * x**3), [0] + [(k * mp.pi * 4 / lam) ** (mpf(1) / 3) for k in range(1, 160)] + [1])
assert abs(val * lam ** (mpf(1) / 3) / (2 * gamma(mpf(4) / 3) * mp.cos(pi / 6)) - 1) < 0.05
for n in (2, 5, 50):  # 鞍点近似と厳密なガンマ密度の比は x によらない
    rat = [n**n * x ** (n - 1) * exp(-n * x) / gamma(n) / (sqrt(n / (2 * pi)) * x ** (n - 1) * exp(-n * (x - 1))) for x in (mpf(1) / 3, mpf(1), mpf(3))]
    near(rat[0], rat[2], 1e-12); assert abs(rat[0] - 1) < mpf(1) / (10 * n)
for x in (mpf(1) / 2, mpf(3)):  # 積分表示（元の道と、鞍点を通る道）n=6
    zh = 1 - 1 / x
    line = lambda c: 6 / (2 * pi) * q(lambda y: ((1 - c - 1j * y) ** -6 * exp(-6 * x * (c + 1j * y))).real, mp.linspace(-40, 40, 81))
    exact = mpf(6) ** 6 * x**5 * exp(-6 * x) / gamma(6)
    near(line(0), exact, 1e-6); near(line(zh), exact, 1e-6)

# 演習B6(1)：J_0 の主要項。誤差×λ が有界
for lam in (50, 200, 800):
    val = q(lambda th: mp.cos(lam * mp.sin(th)), mp.linspace(0, pi, lam // 5 + 3)) / pi
    near(val, mp.besselj(0, lam), 1e-10)
    assert abs(val - sqrt(2 / (pi * lam)) * mp.cos(lam - pi / 4)) * lam < 1
# 演習B6(2)-(4)：ガンマ分布 a=1.5、n=4 の積分表示（元の道と鞍点を通る道）、主要項、式(6.17) との一致
a_ = mpf(3) / 2
gam = lambda n, x: mpf(n) ** (n * a_) * mpf(x) ** (n * a_ - 1) * exp(-n * x) / gamma(n * a_)
main = lambda n, x: sqrt(n / (2 * pi * a_)) * (x / a_) ** (n * a_ - 1) * exp(-n * (x - a_))
for x in (mpf(1) / 2, mpf(4)):
    zh = 1 - a_ / x
    line = lambda c: 4 / (2 * pi) * q(lambda y: (mp.power(1 - c - 1j * y, -4 * a_) * exp(-4 * x * (c + 1j * y))).real, mp.linspace(-40, 40, 81))
    near(line(0), gam(4, x), 1e-6); near(line(zh), gam(4, x), 1e-6)
    for n in (20, 200, 2000):
        assert abs(gam(n, x) / main(n, x) - 1) < 1 / (10 * n * a_)
    dan = sqrt(200 / (2 * pi * a_ / (1 - zh) ** 2)) * exp(200 * (-a_ * log(1 - zh) - zh * x))
    near(dan / main(200, x), 1, 1e-10)

# ---------- 8. 残りの演習 ----------
lam = mpf(400)
near(q(lambda x: exp(-lam * (x + x * x)), [0, .01, .05, .3]) * lam, 1, .01)
near(q(lambda x: (1 + x) * exp(-lam * x * x), [-1, -.2, 0, .2, 2]) / sqrt(pi / lam), 1, 1e-8)
near(q(lambda x: exp(-lam * x * (1 - x)), [0, .02, .5, .98, 1]) * lam / 2, 1, .01)
near(2 * q(lambda x: exp(-10**9 * x**6) * mp.cos(x), [0, .02, .05, .1]) / (2 * gamma(mpf(7) / 6) * mpf(10**9) ** (-mpf(1) / 6)), 1, 1e-3)
F6 = q(lambda t: exp(-6 * t) / (1 + t * t), [0, .5, 2, 9])
bd = [mpf(factorial(2 * N)) / 6 ** (2 * N + 1) for N in range(8)]
for N in range(8):
    assert abs(F6 - mp.fsum((-1) ** n * bd[n] for n in range(N))) <= bd[N]
assert min(bd) == bd[3]; rd(bd[3], "0.00257")
P9 = mp.gammainc(mpf(3) / 2, mpf(9) / 2) / gamma(mpf(3) / 2)
base = sqrt(mpf(9) / 2) / (mpf("90.02") * gamma(mpf(3) / 2))
rd(base, "0.02659"); rd(base * (1 + mpf(1) / 9), "0.0295"); rd(base * (1 + mpf(1) / 9 - mpf(1) / 81), "0.0292"); rd(P9, "0.02929")
assert mpf("0.0292") < base * (1 + mpf(1) / 9 - mpf(1) / 81) < P9 < base * (1 + mpf(1) / 9)
near(mp.gammainc(2, 3), 4 * exp(-3), 1e-12)
v = []
for lam in (50, 100):
    num = 2 * q(lambda x: x * x * exp(-lam * (mp.cosh(x) - 1)), [0, .2, .6, 2]); den = 2 * q(lambda x: exp(-lam * (mp.cosh(x) - 1)), [0, .2, .6, 2])
    assert abs(num / (sqrt(2 * pi) * mpf(lam) ** -1.5) - 1) < 1.5 / lam; v.append(lam * num / den)
assert abs(v[1] - 1) < abs(v[0] - 1) < .02
for lam in (20, 40, 80):
    assert abs(mp.besseli(0, lam) * exp(-lam) * sqrt(2 * pi * lam) - 1 - mpf(1) / (8 * lam)) < .1 / mpf(lam) ** 2
    assert abs(mp.besseli(1, lam) / mp.besseli(0, lam) - 1 + mpf(1) / (2 * lam)) < .2 / mpf(lam) ** 2
for n in (50, 500):
    a = sqrt(n) * mpf(4) ** n * mp.factorial(n) ** 2 / mp.factorial(2 * n + 1); assert abs(a / (sqrt(pi) / 2) - 1) < 1 / mpf(n)
    for p in (mpf(1) / 2, 1, 2, 4):
        val = mp.beta(1 / mpf(p), n + 1) / p  # ∫_0^1(1-u^p)^n du
        assert abs(val / (gamma(1 + 1 / mpf(p)) * mpf(n) ** (-1 / mpf(p))) - 1) < 4 / mpf(n)


def R2(d_, l):
    c_ = 1 / (mpf(2) ** (mpf(d_) / 2) * gamma(mpf(d_) / 2))
    return q(lambda w: c_ * w ** (mpf(d_) / 2 - 1) * exp(-w / 2 - w * w / (4 * l)), [0, d_ / 2, d_, 2 * d_, 6 * d_ + 40])


R1 = lambda d_, l: q(lambda z: exp(-z * z / 2 - z**4 / (4 * mpf(l))) / sqrt(2 * pi), [-12, -3, 0, 3, 12]) ** d_
rd(R1(20, 400), "0.964"); rd(R2(20, 400), "0.771"); rd(exp(-mpf(1) / 4), "0.779")
print(f"OK (Python {platform.python_version()}, mpmath {mp.__version__}, NumPy {np.__version__}, SymPy {sp.__version__})")


def figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"mathtext.fontset": "cm", "font.family": "serif", "font.size": 9, "pdf.fonttype": 42})
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.4, 2.6))
    with mp.workdps(40):
        for x, col, mk in ((mpf(1) / 5, "#555555", "^"), (mpf(1) / 10, "#1F4E79", "o"), (mpf(1) / 20, "#B35C00", "s")):
            Ns = range(1, 31)
            s = S(x)
            a.semilogy(Ns, [float(abs(s - partial(x, N))) for N in Ns], mk, ms=3, color=col, label=f"$x={float(x):g}$")
            a.semilogy(Ns, [float(mp.factorial(N) * x**N) for N in Ns], "-", lw=0.8, color=col)
    a.set_ylim(1e-9, 1e6); a.set_xlabel("$N$"); a.set_ylabel(r"$|S(x)-\sum_{n<N}(-1)^n n!\,x^n|$")
    a.legend(frameon=False, fontsize=8, loc="upper left")
    ks = sorted(ratios)
    bx = [.25 / k for k in ks]
    b.semilogx(bx, [ratios[k][1] for k in ks], "o-", ms=4, lw=0.8, color="#2E6B30", label="$T(x_c)/T_K$")
    b.semilogx(bx, [ratios[k][0] for k in ks], "s-", ms=4, lw=0.8, color="#A12A2A", label="$T(x_b)/T_K$")
    xs = [1 + i * .25 for i in range(97)]
    b.semilogx(xs, [1 + .375 / u for u in xs], ":", lw=1.2, color="#555555")
    for lv in (1, .5):
        b.axhline(lv, ls="--", lw=0.8, color="#555555")
    b.set_xticks([1, 2.5, 5, 10, 25]); b.set_xticklabels(["1", "2.5", "5", "10", "25"]); b.minorticks_off()
    b.set_ylim(0, 1.85); b.set_xlabel(r"$\beta\Delta U$"); b.legend(frameon=False, fontsize=8, loc="upper right")
    for ax in (a, b):
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    out = pathlib.Path(__file__).resolve().parent.parent / "figs" / "ch06_numeric.pdf"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out)
    print("wrote", out.name)


if sys.argv[1:] == ["figure"]:
    figure()
