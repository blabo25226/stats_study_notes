"""PR3 第6章「ポアソン過程と計数過程」の本文と解答に出る数値・有限の反例・恒等式を assert で確かめる。

使い方: python verify/check_ch06.py   （不一致があれば AssertionError で非0終了）

乱数は使わない（可予測性と間引き法の実験は sim_ch06.py）。
コメントでは、番号が変わっても分かるように、本文のラベル（thm:… など）で場所を示す。
決めた母数での数値しか調べていないので、一般の主張の証明の代わりにはならない。
積分はガウス・ルジャンドル則、微分方程式は4次のルンゲ・クッタ法で計算する。
"""
from fractions import Fraction as F
from itertools import product
from math import comb, exp, factorial, gamma, isclose, log, pi, prod, sin, sqrt

import numpy as np

GX, GW = np.polynomial.legendre.leggauss(40)


def quad(f, a, b, m=20):
    """[a,b] を m 個に分けたガウス・ルジャンドル則"""
    e = np.linspace(a, b, m + 1)
    return sum((r - l) / 2 * sum(w * f((l + r) / 2 + (r - l) / 2 * x) for x, w in zip(GX, GW))
               for l, r in zip(e[:-1], e[1:]))


def po(m, k):
    return exp(-m) * m**k / factorial(k)


def near(a, b, tol=1e-9):
    assert isclose(a, b, rel_tol=tol, abs_tol=tol), (a, b)


def rk4(f, y, t, n=4000):
    y, h = np.array(y, float), t / n
    for _ in range(n):
        a = f(y); b = f(y + h / 2 * a); c = f(y + h / 2 * b); d = f(y + h * c)
        y = y + h / 6 * (a + 2 * b + 2 * c + d)
    return y


# ---------- 6.2 thm:threedef ----------
# (a)=>(D)：矩形の確率を、増分の独立性から計算した値と、密度の積分で比べる
lam = 1.7
for rect in ([(0.2, 0.5)], [(0.0, 0.4), (0.4, 1.1)], [(0.1, 0.3), (0.7, 0.9), (1.5, 2.2)]):
    p, prev = 1.0, 0.0
    for i, (s, t) in enumerate(rect):
        p *= exp(-lam * (s - prev))
        p *= lam * (t - s) * exp(-lam * (t - s)) if i < len(rect) - 1 else 1 - exp(-lam * (t - s))
        prev = t
    d = prod(lam * (t - s) for s, t in rect[:-1]) * quad(lambda y: lam * exp(-lam * y), *rect[-1])
    near(p, d)
# (D)=>(a)：T_{k+1} について積分した後の値が、ポアソン確率の積になる
for ks in product(range(4), repeat=3):
    ts = (0.0, 0.5, 1.2, 2.0)
    k = sum(ks)
    lhs = lam**k * exp(-lam * ts[-1]) * prod((ts[i + 1] - ts[i]) ** ks[i] / factorial(ks[i]) for i in range(3))
    near(lhs, prod(po(lam * (ts[i + 1] - ts[i]), ks[i]) for i in range(3)))
# 順序のついた領域の体積：帰納の1段
for k in range(1, 6):
    near(quad(lambda u: (u - 0.3) ** (k - 1) / factorial(k - 1), 0.3, 1.5), 1.2**k / factorial(k))
# (c)=>(a)：二項分布の収束（p_n=1-exp(-m/n)）
m = 3.4
for k in range(8):
    n = 10**6
    pn = 1 - exp(-m / n)
    assert abs(comb(n, k) * pn**k * (1 - pn) ** (n - k) - po(m, k)) < 1e-5

# cex:threedef(1)：Z=λ/2, 3λ/2。共分散、分散、微小時間の確率
lam = F(3, 2)
Z = (lam / 2, 3 * lam / 2)
EZ, VZ = sum(Z) / 2, sum(z * z for z in Z) / 2 - (sum(Z) / 2) ** 2
assert EZ == lam and VZ == lam**2 / 4
for t in (F(1, 2), F(2)):
    EN2 = sum(z * t + (z * t) ** 2 for z in Z) / 2
    assert EN2 - (lam * t) ** 2 == lam * t + lam**2 * t**2 / 4
for h in (1e-3, 1e-4):
    p1 = sum(po(float(z) * h, 1) for z in Z) / 2
    p2 = 1 - p1 - sum(po(float(z) * h, 0) for z in Z) / 2
    assert abs(p1 / h - float(lam)) < 10 * h and p2 / h < 10 * h

# ---------- 6.3 thm:thin、cex:thin、reidai:06-1、thm:compound ----------
# 間引き：同時の確率を有理数の部分で比べる（指数関数の因子は e^{-Λ}=Π e^{-p_jΛ} で等しい）
P3 = (F(1, 2), F(1, 3), F(1, 6))
L = F(7, 3)
for ks in product(range(4), repeat=3):
    k = sum(ks)
    multi = F(factorial(k)) / prod(factorial(j) for j in ks) * prod(p**j for p, j in zip(P3, ks))
    assert L**k / factorial(k) * multi == prod((p * L) ** j / F(factorial(j)) for p, j in zip(P3, ks))
# cex:thin：中央値までに種類1は起きない、確率は 1/2 ずつ
near(1 - exp(-1.7 * (log(2) / 1.7)), 0.5)
# 例題
assert round(exp(-2), 4) == 0.1353
assert F(1, 4) ** 2 == F(1, 16) and 4 * F(1, 4) * F(3, 4) ** 3 == F(27, 64)
near(po(1, 1) * po(3, 3) / po(4, 4), 27 / 64)
# 複合ポアソン：B in {1,2,5} の分布を数え上げて平均・分散・特性関数を比べる
B = {1: 0.5, 2: 0.3, 5: 0.2}
m, S = 1.4, 300
law, conv = np.zeros(S), np.zeros(S)
conv[0] = 1
for n in range(40):
    law += po(m, n) * conv
    new = np.zeros(S)
    for b, p in B.items():
        new[b:] += p * conv[:S - b]
    conv = new
x = np.arange(S)
b1, b2 = sum(b * p for b, p in B.items()), sum(b * b * p for b, p in B.items())
near(law.sum(), 1); near(law @ x, m * b1); near(law @ x**2 - (law @ x) ** 2, m * b2)
for u in (0.3, 1.1, 2.5):
    phi = sum(p * np.exp(1j * u * b) for b, p in B.items())
    assert abs(law @ np.exp(1j * u * x) - np.exp(m * (phi - 1))) < 1e-10

# ---------- 6.4 thm:pm3 ----------
for m in (0.3, 2.5):
    ks = range(80)
    near(sum((k - m) ** 2 * po(m, k) for k in ks), m)
    near(sum((k - m) ** 4 * po(m, k) for k in ks), 3 * m**2 + m)
    for th in (-1.0, 0.7):
        near(sum(exp(th * k) * po(m, k) for k in ks), exp(m * (exp(th) - 1)))

# ---------- 6.5 ex:local の下界 E|D-m| >= sqrt(m)/2（m>=1） ----------
for m in (1, 1.5, 3, 10, 50):
    assert sum(abs(k - m) * po(m, k) for k in range(160)) >= sqrt(m) / 2

# lem:product：ジャンプと連続部分をもつ道で確かめる
# x_t = t + 2*1{t>=1} - 1{t>=2}、y_t = t^2 - 3*1{t>=1}、t=3
xf = lambda t: t + 2 * (t >= 1) - (t >= 2)
yf = lambda t: t * t - 3 * (t >= 1)
seg = lambda f: sum(quad(f, a, b, 1) for a, b in ((0, 1), (1, 2), (2, 3)))
xdy = seg(lambda t: xf(t) * 2 * t) + xf(1 - 1e-12) * (-3)
ydx = seg(lambda t: yf(t)) + yf(1 - 1e-12) * 2 + yf(2 - 1e-12) * (-1)
near(xf(3) * yf(3), xdy + ydx + 2 * (-3), 1e-9)

# ---------- 6.6 cex:nonpred、cor:unbounded の後の分散 ----------
for n in range(12):
    assert sum(range(n)) == n * (n - 1) // 2 and sum(range(1, n + 1)) == n * (n + 1) // 2
lam, t = 2.0, 1.5
near(sum(k * (k + 1) / 2 * po(lam * t, k) for k in range(90)) - quad(lambda s: lam**2 * s, 0, t), lam * t)
near(sum(k * (k - 1) / 2 * po(lam * t, k) for k in range(90)) - quad(lambda s: lam**2 * s, 0, t), 0)
# 分散：N_t=n を与えると跳ぶ時刻は一様。X=n(n-1)/2-λΣ(t-T_i)、Σ は平均 nt/2、分散 nt²/12
v = sum(po(lam * t, n) * ((n * (n - 1) / 2 - lam * n * t / 2) ** 2 + lam**2 * n * t**2 / 12) for n in range(90))
near(v, lam**2 * t**2 / 2 + lam**3 * t**3 / 3)
# 1 回目だけに賭ける H=1{s=T_1}
near(quad(lambda s: lam * exp(-lam * s), 0, t), 1 - exp(-lam * t))
# cex:jumpA
for p in (F(1, 3), F(2, 5)):
    assert p * (1 - p) ** 2 + (1 - p) * p**2 == p * (1 - p) != p
# 図 fig:06-path の座標（右の図は M=N-0.625t）
jump = (1, 1.8, 4.6, 6.1)
seg_ = [(0, 0, 1, -0.625), (1, 0.375, 1.8, -0.125), (1.8, 0.875, 4.6, -0.875), (4.6, 0.125, 6.1, -0.8125), (6.1, 0.1875, 8, -1)]
for n, (a, ya, b, yb) in enumerate(seg_):
    near(ya, n - 0.625 * a); near(yb, n - 0.625 * b)
# 図 fig:06-thin：残す点は曲線の下、捨てる点は上
g = lambda s: 4 * sin(pi * s) ** 2
assert all(y < g(s) for s, y in ((0.33, 2.1), (0.46, 3.3), (0.55, 0.8), (0.68, 2.2), (1.36, 1.7), (1.49, 3.0), (1.62, 1.2)))
assert all(y > g(s) for s, y in ((0.09, 1.7), (0.2, 3.5), (0.88, 1.4), (1.08, 0.9), (0.83, 3.6), (1.18, 3.4), (1.8, 2.9), (1.93, 1.1)))

# ---------- 6.7 thm:surv、ex:frailty ----------
# ワイブル分布 S=exp(-t^1.5)、E[M_t]=0、E[M_t²]=P(T<=t)
Sf, hz, Lf = (lambda s: exp(-s**1.5)), (lambda s: 1.5 * s**0.5), (lambda s: s**1.5)
f = lambda s: Sf(s) * hz(s)
for t in (0.6, 1.8):
    near(quad(lambda s: (1 - Lf(s)) * f(s), 0, t, 60) - Lf(t) * Sf(t), 0, 1e-7)
    near(quad(lambda s: (1 - Lf(s)) ** 2 * f(s), 0, t, 60) + Lf(t) ** 2 * Sf(t), 1 - Sf(t), 1e-7)
# T~Ex(λ)：M_∞=1-λT
near(quad(lambda s: (1 - 2 * s) * 2 * exp(-2 * s), 0, 30), 0); near(quad(lambda s: (1 - 2 * s) ** 2 * 2 * exp(-2 * s), 0, 30), 1)
# フレイルティ：事後平均、回数の分布（enshu:06-B8）、強度の平均
ka, th, lam, t = 2.5, 1.3, 0.8, 1.7
dens = lambda z: th**ka / gamma(ka) * z ** (ka - 1) * exp(-th * z)
nb = lambda n: gamma(ka + n) / (gamma(ka) * factorial(n)) * (th / (th + lam * t)) ** ka * (lam * t / (th + lam * t)) ** n
for n in range(6):
    pn = quad(lambda z: po(z * lam * t, n) * dens(z), 0, 40, 60)
    near(pn, nb(n), 1e-6)
    near(quad(lambda z: z * po(z * lam * t, n) * dens(z), 0, 40, 60) / pn, (ka + n) / (th + lam * t), 1e-6)
    s = 0.9
    near(quad(lambda z: exp(-lam * s * z) * po(z * lam * t, n) * dens(z), 0, 40, 60) / pn, ((th + lam * t) / (th + lam * (t + s))) ** (ka + n), 1e-6)
    near(exp(-quad(lambda u: lam * (ka + n) / (th + lam * u), t, t + s)), ((th + lam * t) / (th + lam * (t + s))) ** (ka + n))
mn = sum(n * nb(n) for n in range(140))
near(mn, ka * lam * t / th, 1e-8)
near(sum(n * n * nb(n) for n in range(140)) - mn**2, ka * lam * t / th + ka * (lam * t / th) ** 2, 1e-7)
near(lam * (ka + mn) / (th + lam * t), lam * ka / th)

# ---------- 6.8 thm:campbell（3点の空間で数え上げ） ----------
mu, fv = (0.7, 1.2, 0.4), (0.5, 1.0, 2.0)
E1 = E2 = LT = 0.0
for ks in product(range(22), repeat=3):
    p = prod(po(a, k) for a, k in zip(mu, ks))
    v = sum(a * k for a, k in zip(fv, ks))
    E1 += p * v; E2 += p * v * v; LT += p * exp(-v)
near(E1, sum(a * b for a, b in zip(mu, fv)), 1e-8); near(E2 - E1**2, sum(a * b * b for a, b in zip(mu, fv)), 1e-8)
near(LT, exp(-sum(a * (1 - exp(-b)) for a, b in zip(mu, fv))), 1e-8)

# cex:r3：周辺分布と和の分布は変わらず、ラプラス変換だけが変わる。分散の公式 (c) は成り立つ
ep, K = 0.05, 30
assert 0 < ep <= exp(-2) / 2
J = np.array([[po(1, i) * po(1, j) for j in range(K)] for i in range(K)])
J2 = J.copy()
for i, j in ((0, 1), (2, 0), (1, 2)):
    J2[i, j] += ep; J2[j, i] -= ep
assert J2.min() >= 0
ii, jj = np.indices((K, K))
for a in (0, 1):
    assert np.abs(J2.sum(a) - J.sum(a)).max() < 1e-15
for s_ in range(2 * K - 1):
    assert abs(J2[ii + jj == s_].sum() - J[ii + jj == s_].sum()) < 1e-15
for f1, f2 in ((1.0, 2.0), (0.3, 0.9)):
    g_ = f1 * ii + f2 * jj
    near((J2 * g_**2).sum() - (J2 * g_).sum() ** 2, f1**2 + f2**2, 1e-9)
    x_, y_ = exp(-f1), exp(-f2)
    near((J2 * np.exp(-g_)).sum() - exp(-(1 - x_) - (1 - y_)), ep * (y_ - x_) * (1 - x_) * (1 - y_), 1e-9)
    assert abs((J2 * np.exp(-g_)).sum() - (J * np.exp(-g_)).sum()) > 1e-4
# ex:marked：X_t のラプラス変換を、複合の数え上げ（上の law、m=λt=1.4）と比べる
for u in (0.2, 1.0):
    near(law @ np.exp(-u * x), exp(1.4 * (sum(p * exp(-u * b) for b, p in B.items()) - 1)), 1e-9)
# tab:06-qv：λ=2、t=2 の理論値（4次のモーメントと、2つの積分）
for a in (0.7, 3.0):
    near(sum(k**4 * po(a, k) for k in range(90)), a + 7 * a**2 + 6 * a**3 + a**4)
near(quad(lambda a: a + 7 * a**2 + 6 * a**3 + a**4, 0, 4), 11192 / 15); near(quad(lambda a: a + a * a, 0, 4), 88 / 3)
assert round(sqrt(11192 / 15), 1) == 27.3
# thm:surv の (H1)：一様分布で A_t <= 1/S(T)
for T_ in (0.3, 0.9, 0.999):
    assert -log(1 - T_) <= 1 / (1 - T_)

# ---------- 演習 A ----------
near(po(2, 0) * po(4, 2), 8 * exp(-6)); assert round(exp(-3), 4) == 0.0498 and round(8 * 0.0498**2, 3) == 0.020
near(8 * exp(-6), 0.0198, 5e-3)
assert F(2 * 4**3, 6) * F(24, 6**4) == F(32, 81) == 4 * F(1, 3) * F(2, 3) ** 3
assert F(2, 5) ** 2 == F(4, 25) and 5 * F(1, 5) == 1
near(quad(lambda s: s * 2 * s * exp(-s * s), 0, 8), sqrt(pi) / 2)
near(quad(lambda s: exp(-1.3 * s), 0, 2.0), (1 - exp(-2.6)) / 1.3)            # A4: E[t∧T_1]
near(quad(lambda s: 1 / (1 - s), 0, 0.6), -log(0.4))                           # A5
near(quad(lambda s: s * s * exp(-s), 0, 40) - 1, 1)                             # Var(-log(1-T))=1

# ---------- 演習 B ----------
lam, t = 1.3, 2.0
near(sum(po(lam * t, n) * n * t / 2 for n in range(60)), lam * t**2 / 2)
near(sum(po(lam * t, n) * (n * t**2 / 12 + (n * t / 2) ** 2) for n in range(60)) - (lam * t**2 / 2) ** 2, lam * t**3 / 3)
near(quad(lambda v: exp(-lam * v), 0, t) + 1 / lam, (2 - exp(-lam * t)) / lam)
l0, l1 = 1.1, 2.4                                                               # B3
near(sum(po(l0 * t, k) * (l1 / l0) ** k * exp(-(l1 - l0) * t) for k in range(80)), 1)
near(po(l0 * t, 5) * (l1 / l0) ** 5 * exp(-(l1 - l0) * t), po(l1 * t, 5))
k_, be, de, s = 3.0, 2.0, 0.5, 1.4                                              # B4
near(exp(-k_ * quad(lambda u: s * exp(-de * u) / (be + s * exp(-de * u)), 0, t)), ((be + s * exp(-de * t)) / (be + s)) ** (k_ / de))
near(quad(lambda x: exp(-s * x) * be ** (k_ / de) / gamma(k_ / de) * x ** (k_ / de - 1) * exp(-be * x), 0, 40), (be / (be + s)) ** (k_ / de))
# B4(3)：定常の平均と分散をキャンベルの公式で別に計算する（E[B]=1/β、E[B²]=2/β²）
near(k_ / be * quad(lambda u: exp(-de * u), 0, 80, 60), k_ / (de * be)); near(k_ * 2 / be**2 * quad(lambda u: exp(-2 * de * u), 0, 80, 60), k_ / (de * be**2))
assert all(1 - exp(-x) - x < 0 for x in (0.01, 1, 5))                            # B6(3)
r = [0.4, 1.1, 0.7]                                                             # B7：対数尤度の最大
ll = lambda L: 3 * log(L) - pi * L * sum(x * x for x in r)
hat = 3 / (pi * sum(x * x for x in r))
assert all(ll(hat) > ll(hat * c) for c in (0.5, 0.9, 0.99, 1.01, 1.1, 2))
near(quad(lambda x: 2 * pi * 0.6 * x * exp(-pi * 0.6 * x * x), 0, 8), 1)

# ---------- 演習 C ----------
for n in range(7):                                                              # C1(1)
    for q in (0.3, 0.8):
        near(q**n, 1 - (1 - q) * sum(q**j for j in range(n)))
        near(q ** (2 * n), 1 - (1 - q * q) / 2 * sum(2 * q ** (2 * j) for j in range(n)))
for t in (0.0, 0.7, 3.0):                                                       # C2(4)
    q, y = exp(-t) / 2, (exp(-t) + exp(-2 * t)) / 2
    near(q / y, 1 / (1 + exp(-t))); near(quad(lambda s: 1 / (1 + exp(-s)), 0, t) if t else 0.0, log((1 + exp(t)) / 2))
near(100 - log((1 + exp(100)) / 2), log(2))
# thm:watanabe（一般の Λ）：Λ が一定の区間をもつ場合に、g=e^{-c(Λ(t)-Λ(s))} が積分方程式をみたす
La = lambda t: t * t if t <= 1 else (1.0 if t <= 2 else 1 + (t - 2) ** 3)
dLa = lambda t: 2 * t if t <= 1 else (0.0 if t <= 2 else 3 * (t - 2) ** 2)
c = 1 - exp(-0.8)
for t in (0.9, 1.6, 2.8):
    pts = [0.4] + [p for p in (1.0, 2.0) if p < t] + [t]
    I = sum(quad(lambda u: exp(-c * (La(u) - La(0.4))) * dLa(u), l, r, 4) for l, r in zip(pts[:-1], pts[1:]))
    near(1 - c * I, exp(-c * (La(t) - La(0.4))))
a, b, c = 0.6, 1.1, 0.8                                                          # C3
L_ = a + b + c
G = lambda s, t: exp(-a * s - b * t - c * max(s, t))
# E[T1T2]=∫∫G を s<t と s>t に分けて解析的に積分した値から相関係数を求める
I1 = quad(lambda s: exp(-a * s) * exp(-(b + c) * s) / (b + c), 0, 60, 60)       # t>s
I2 = quad(lambda t: exp(-b * t) * exp(-(a + c) * t) / (a + c), 0, 60, 60)       # s>t
cov = I1 + I2 - 1 / ((a + c) * (b + c))
near(cov * (a + c) * (b + c), c / L_)
near(c * quad(lambda u: exp(-L_ * u), 0, 1.7), c / L_ * (1 - exp(-L_ * 1.7)))
for y1, y2 in product(range(5), repeat=2):                                      # C4
    if y1 + y2:
        y = F(y1 + y2)
        assert (y2 / y) ** 2 * y1 + (y1 / y) ** 2 * y2 == y1 * y2 / y
        assert y1 * y2 / y**2 <= F(1, 4)
# C5：幾何分布のバースト。(1) を複合の数え上げと、(2)(3) を数値微分と比べる
k_, bb, de, t = 2.0, 1.5, 0.7, 1.9
ph = lambda z: 1 / (1 + bb - bb * z)
psi = lambda z, T=t: -k_ * quad(lambda u: 1 - ph(1 - (1 - z) * exp(-de * u)), 0, T)
h = 1e-4
d1 = (psi(1 + h) - psi(1 - h)) / (2 * h)
d2 = (psi(1 + h) - 2 * psi(1) + psi(1 - h)) / h**2
near(d1, k_ * bb / de * (1 - exp(-de * t)), 1e-6)
near((d2 + d1) / d1, 1 + bb * (1 + exp(-de * t)), 1e-4)                         # E[B(B-1)]/(2E[B])=b
near(exp(psi(0.4, 60.0)), (1 / (1 + bb * 0.6)) ** (k_ / de), 1e-8)
r_, p_ = k_ / de, 1 / (1 + bb)                                                   # 負の二項の平均と平均・分散
pm = lambda n: gamma(r_ + n) / (gamma(r_) * factorial(n)) * p_**r_ * (1 - p_) ** n
mn = sum(n * pm(n) for n in range(150)); vr = sum(n * n * pm(n) for n in range(150)) - mn**2
near(mn, k_ * bb / de, 1e-7); near(vr / mn, 1 + bb, 1e-6)

# ---------- 演習 D ----------
kon, kof, km, dm = 0.7, 1.3, 15.0, 1.0                                          # D1
def rhs(y):
    g, x, w, v = y
    return np.array([kon * (1 - g) - kof * g, km * g - dm * x,
                     kon * (x - w) - kof * w + km * g - dm * w, 2 * km * w + km * g - 2 * dm * v + dm * x])
g, x, w, v = rk4(rhs, [0, 0, 0, 0], 40.0, 20000)
near(g, kon / (kon + kof), 1e-8); near(x, 5.25, 1e-8)
near((v - x * x) / x, 1 + km * kof / ((kon + kof) * (kon + kof + dm)), 1e-6); near((v - x * x) / x, 4.25, 1e-6)
# 同じ平均とファノ因子を、状態数を打ち切った定常分布（生成行列）から別に計算する
n = 70
Q = np.zeros((2 * n, 2 * n))
for j in range(n):
    Q[2 * j, 2 * j + 1] += kon; Q[2 * j + 1, 2 * j] += kof
    if j < n - 1:
        Q[2 * j + 1, 2 * j + 3] += km
    if j:
        Q[2 * j, 2 * j - 2] += dm * j; Q[2 * j + 1, 2 * j - 1] += dm * j
Q -= np.diag(Q.sum(1))
A = np.vstack([Q.T, np.ones(2 * n)])
st = np.linalg.lstsq(A, np.r_[np.zeros(2 * n), 1], rcond=None)[0]
px, xs = st[::2] + st[1::2], np.arange(n)
mx = px @ xs
near(mx, 5.25, 1e-6); near((px @ xs**2 - mx**2) / mx, 4.25, 1e-6)
# D1(4)：合成が起きない間の P(オン|履歴)。線形の方程式の比と、p の微分方程式を比べる
for t in (0.3, 1.5):
    for p0 in (0.0, 1.0):
        q0, q1 = rk4(lambda y: np.array([-kon * y[0] + kof * y[1], kon * y[0] - (kof + km) * y[1]]), [1 - p0, p0], t, 6000)
        p1, = rk4(lambda y: kon * (1 - y) - kof * y - km * y * (1 - y), [p0], t, 6000)
        near(p1, q1 / (q0 + q1), 1e-8)
nu = 1.0                                                                        # D2
for al, be in ((1.0, 2.0), (2.0, 1.0), (1.5, 1.5)):
    sol = (lambda t: nu * (be - al * exp(-(be - al) * t)) / (be - al)) if al != be else (lambda t: nu * (1 + be * t))
    for t in (0.5, 2.0):
        near(sol(t), nu + al * quad(lambda s: exp(-be * (t - s)) * sol(s), 0, t))
near(quad(lambda s: 1.0 * exp(-2.0 * s), 0, 40), 0.5)
near(nu * 2 / (2 - 1), 2)
print("check_ch06: ok")
