"""第10章の式と数値を、本文の式とは別の方法 (総当たりの最小化、数値積分、差分) で確かめる.
不一致なら assert で非0終了する."""
import math

import numpy as np
from scipy import integrate
from scipy.optimize import brentq, minimize_scalar

E = math.e


def close(a, b, tol=1e-6):
    assert abs(a - b) <= tol * max(1.0, abs(b)), (a, b)


def argmin_grid(f, lo=-3.0, hi=3.0, n=600001):
    m = np.linspace(lo, hi, n)
    v = f(m)
    k = int(np.argmin(v))
    return float(m[k]), float(v[k])


# --- ランダウ (m^4) ------------------------------------------------------
a, b = 1.3, 0.7


def land(t, h):
    return lambda m: a * t * m**2 + b * m**4 - h * m


def mstar(t, h):
    r = minimize_scalar(land(t, h), bounds=(-3, 3), method="bounded", options={"xatol": 1e-12})
    g = argmin_grid(land(t, h))[0]
    r = brentq(lambda m: 2 * a * t * m + 4 * b * m**3 - h, g - 1e-3, g + 1e-3, xtol=1e-15)
    return r


for t in (-0.2, -0.05):
    close(abs(argmin_grid(land(t, 0))[0]), math.sqrt(a * abs(t) / (2 * b)), 2e-5)
for t, chi in ((0.1, 1 / (2 * a * 0.1)), (-0.1, 1 / (4 * a * 0.1))):
    h = 1e-7
    base = 0.0 if t > 0 else math.sqrt(a * 0.1 / (2 * b))
    close((mstar(t, h) - base) / h, chi, 1e-4)
for h in (1e-3, 0.2):
    close(mstar(0.0, h), (h / (4 * b)) ** (1 / 3), 1e-8)
# 比熱の跳び: -T d^2 g/dT^2 を差分で
Tc, d = 2.0, 1e-4


def g_of_T(T):
    t = (T - Tc) / Tc
    return argmin_grid(land(t, 0), n=2000001)[1]


T0 = Tc * (1 - 0.02)
C = -T0 * (g_of_T(T0 + 20 * d) - 2 * g_of_T(T0) + g_of_T(T0 - 20 * d)) / (20 * d) ** 2
close(C, a * a * T0 / (2 * b * Tc**2), 1e-3)
# キュリー・ワイスの展開: a = kTc/2, b = kTc/12 で跳びが 3k/2
close((0.5) ** 2 / (2 * (1 / 12) * 1.0), 1.5)


def fcw(m, T):
    return -0.5 * m * m + T * (0.5 * (1 + m) * math.log((1 + m) / 2) + 0.5 * (1 - m) * math.log((1 - m) / 2))


for m in (0.05, 0.1):
    T = 1.0
    close(fcw(m, T) - fcw(0, T), (T - 1) / 2 * m * m + T * m**4 / 12, 1e-6)

# --- m^6: 一次転移と三重臨界点 ------------------------------------------
A, B, Cc = 1.0, -1.0, 1.0
t1 = B * B / (4 * A * Cc)
close(t1, 0.25)


def f6(t, b_=B):
    return lambda m: A * t * m**2 + b_ * m**4 + Cc * m**6


for t, expect in ((t1 + 1e-3, 0.0), (t1 - 1e-3, None)):
    m = abs(argmin_grid(f6(t))[0])
    if expect == 0.0:
        assert m < 1e-4
    else:
        assert m > math.sqrt(-B / (2 * Cc)) - 1e-6
close(math.sqrt(-B / (2 * Cc)), math.sqrt(0.5))
# dg/dt = a m^2 (一次転移の下側)
g = lambda t: argmin_grid(f6(t), n=2000001)[1]
close((g(t1 - 2e-3) - g(t1 - 4e-3)) / 2e-3, A * abs(argmin_grid(f6(t1 - 3e-3))[0]) ** 2, 1e-4)
# スピノーダル: at = b^2/(3c) より下で m != 0 の極小
ts = B * B / (3 * A * Cc)
for t, has in ((ts - 1e-3, True), (ts + 1e-3, False)):
    u = np.roots([3 * Cc, 2 * B, A * t])
    assert any(abs(z.imag) < 1e-12 and z.real > 0 for z in u) == has
# 三重臨界点
for t in (-0.01, -0.1):
    m, v = argmin_grid(f6(t, 0.0), n=2000001)
    close(abs(m), (A * abs(t) / (3 * Cc)) ** 0.25, 1e-5)
    close(v, -(2 / 3) * (A * abs(t)) ** 1.5 / math.sqrt(3 * Cc), 1e-6)
    m = abs(m)
    close(2 * A * t + 30 * Cc * m**4, 8 * A * abs(t), 1e-4)
# 3次の項
w, bb = 0.6, 1.0
A1 = w * w / (4 * bb)
for s, zero in ((A1 + 1e-3, True), (A1 - 1e-3, False)):
    m = argmin_grid(lambda m: s * m**2 - w * m**3 + bb * m**4)[0]
    assert (abs(m) < 1e-4) == zero
    if not zero:
        assert abs(m - w / (2 * bb)) < 0.02

# --- フーリエのモード: 実座標の2次形式を求積で作って逆行列 ----------------
L, kT, kap, at, Lam = 10.0, 1.7, 0.8, 0.3, 4.0
ns = [n for n in range(1, 100) if 2 * math.pi * n / L <= Lam]
xg = np.arange(512) * L / 512
basis = [np.ones_like(xg)] + [f for n in ns for f in
                              (2 * np.cos(2 * math.pi * n * xg / L), -2 * np.sin(2 * math.pi * n * xg / L))]
dbasis = [np.zeros_like(xg)] + [f for n in ns for q in [2 * math.pi * n / L] for f in
                                (-2 * q * np.sin(q * xg), -2 * q * np.cos(q * xg))]
Bm, Dm = np.array(basis), np.array(dbasis)
H = (kap * Dm @ Dm.T + 2 * at * Bm @ Bm.T) * (L / 512)   # F = y^T H y / 2
cov = kT * np.linalg.inv(H)
for ix in (0, 37, 200):
    lhs = Bm[:, ix] @ cov @ Bm[:, 0]
    qs = [0.0] + [s * 2 * math.pi * n / L for n in ns for s in (1, -1)]
    rhs = sum(kT / (L * (kap * q * q + 2 * at)) * math.cos(q * xg[ix]) for q in qs)
    close(lhs, rhs, 1e-10)

# --- 3次元の積分 ----------------------------------------------------------
for r, mu in ((1.0, 1.0), (2.5, 0.7), (0.3, 2.0)):
    val = integrate.quad(lambda q: q / (q * q + mu * mu), 0, np.inf, weight="sin", wvar=r)[0]
    close(val, math.pi / 2 * math.exp(-mu * r), 1e-7)
# 鋭い打ち切りの残り: cos(Lambda r)/(Lambda r)
r, mu, Lm = 8.0, 1.0, 40.0
tail = math.pi / 2 * math.exp(-mu * r) - integrate.quad(lambda q: q * math.sin(q * r) / (q * q + mu * mu), 0, Lm, limit=2000)[0]
assert abs(tail - math.cos(Lm * r) / (Lm * r)) < 0.2 / (Lm * r)

# --- ギンツブルグ: I_1 = 1/e, I_3 ----------------------------------------
I1r = integrate.dblquad(lambda y, x: 0.5 * math.exp(-abs(x - y)), 0, 1, 0, 1, epsabs=1e-11)[0]
close(I1r, 1 / E, 1e-7)
I1k = 2 * sum(integrate.quad(lambda k: (np.sinc(k / (2 * math.pi)) ** 2) / (k * k + 1), i * 50, (i + 1) * 50, limit=200)[0] for i in range(400)) / (2 * math.pi)
close(I1k, 1 / E, 1e-6)


def I3():
    x, wx = np.polynomial.legendre.leggauss(80)
    # [0,1]^3 を8倍. u = s^2 で原点の 1/|u| を和らげる
    s = (x + 1) / 2
    u, wu = s**2, wx * s
    X, Y, Z = np.meshgrid(u, u, u, indexing="ij")
    W = wu[:, None, None] * wu[None, :, None] * wu[None, None, :]
    R = np.sqrt(X * X + Y * Y + Z * Z)
    return 8 * float(np.sum(W * (1 - X) * (1 - Y) * (1 - Z) * np.exp(-R) / (4 * math.pi * R)))


i3 = I3()
rng = np.random.default_rng(20261231)
pts = rng.random((2_000_000, 3)) - rng.random((2_000_000, 3))   # 2点の差
Rr = np.linalg.norm(pts, axis=1)
mc = np.exp(-Rr) / (4 * math.pi * Rr)
assert abs(mc.mean() - i3) < 4 * mc.std() / math.sqrt(len(mc))
print(f"I3 = {i3:.5f}")
close(i3, 0.09107, 1e-3)
for dim, I in ((1, 1 / E), (3, i3)):
    a_, b_, kap_, t_, kT_ = 1.1, 0.4, 0.9, -0.03, 1.3
    xi = math.sqrt(kap_ / (4 * a_ * abs(t_)))
    var = kT_ * I * xi ** (2 - dim) / kap_
    m2 = a_ * abs(t_) / (2 * b_)
    close(var / m2, 8 * b_ * kT_ * I * xi ** (4 - dim) / kap_**2)
    xi0 = math.sqrt(kap_ / (4 * a_))
    Tc_ = 2.0
    dC = a_**2 / (2 * b_ * Tc_)
    kB = 1.0
    close(8 * b_ * kB * Tc_ * I * xi0 ** (4 - dim) / kap_**2, I * kB / (4 * dC * xi0**dim))
tG = (i3 / (4 * 0.5)) ** 2
print(f"例: dC xi0^3/k = 0.5 のとき t_G = {tG:.2e}, xi0 を3倍で {tG / 729:.2e}")

# --- ラッシュブルックの反例: 凹で m が 0 に行かない -----------------------
hess = np.array([[-2.0, 0.0], [0.0, -1.0]])   # g = -T^2 - h - h^2/2
assert np.all(np.linalg.eigvalsh(hess) <= 0)

# --- スケーリング ---------------------------------------------------------
dim = 3.0
yt, yh = dim / 2, 3 * dim / 4


def fL(t, h):
    m = argmin_grid(lambda m: t * m**2 + m**4 - h * m, -4, 4, 800001)[0]
    return t * m * m + m**4 - h * m


for lam in (0.7, 1.6):
    close(fL(lam**yt * -0.3, lam**yh * 0.2), lam**dim * fL(-0.3, 0.2), 1e-6)
al, be, ga = 2 - dim / yt, (dim - yh) / yt, (2 * yh - dim) / yt
de = yh / (dim - yh)
close(al, 0.0), close(be, 0.5), close(ga, 1.0), close(de, 3.0)
for yt_, yh_, D in ((1.0, 15 / 8, 2.0), (1.3, 2.1, 3.0)):
    al, be, ga, de = 2 - D / yt_, (D - yh_) / yt_, (2 * yh_ - D) / yt_, yh_ / (D - yh_)
    close(al + 2 * be + ga, 2.0)
    close(be * (de - 1), ga)
al, be, ga, de, nu, eta = 0, 1 / 8, 7 / 4, 15, 1, 1 / 4
close(al + 2 * be + ga, 2), close(be * (de - 1), ga), close(nu * (2 - eta), ga), close(2 * nu, 2 - al)
assert 3 * 0.5 != 2 - 0
# 3次元の値 (引用) が関係式を誤差の範囲でみたす
al, be, ga, de, nu, eta = 0.110, 0.3265, 1.2372, 4.789, 0.6301, 0.0364
close(al + 2 * be + ga, 2, 1e-3), close(be * (de - 1), ga, 2e-3), close(nu * (2 - eta), ga, 1e-3), close(3 * nu, 2 - al, 1e-3)

# --- T_c をずらした当てはめ ----------------------------------------------
beta = 0.325
tau = np.array([0.01, 0.02, 0.04, 0.08])
m = tau**beta
for dT, want in ((0.0, 0.325), (0.01, 0.45), (-0.005, 0.25)):
    slope = np.polyfit(np.log(tau + dT), np.log(m), 1)[0]
    print(f"Tc のずれ {dT:+.3f}: 当てはめた beta = {slope:.4f}")
    assert abs(slope - want) < 0.005, (dT, slope)
for dT, tt in ((0.01, 0.01), (0.01, 0.1), (-0.005, 0.01), (0.002, 0.01), (0.002, 0.1)):
    h = 1e-6
    f = lambda x: beta * math.log(x - dT)
    x = tt + dT
    num = (f(x * math.exp(h)) - f(x * math.exp(-h))) / (2 * h)
    close(num, beta * (tt + dT) / tt, 1e-6)

# --- 演習の数値 -----------------------------------------------------------
close(math.sqrt(2 * 0.04 / 2), 0.2), close(1 / (2 * 2 * 0.04), 6.25), close(1 / (4 * 2 * 0.04), 3.125)
close(0.3 / math.sqrt(0.01), 3.0), close(3 / math.sqrt(2), 2.1213, 1e-4)
# 1次元の転移行列の相関長と、ランダウの1次元の比較
for K in (1.0, 2.0):
    close(-1 / math.log(math.tanh(K)), math.exp(2 * K) / 2, 3 * math.exp(-4 * K))
print("check_ch10: すべて合格")

# --- T_c と beta の同時推定の漸近分散 (本文の表) と例題 -------------------
def se(tau, s=0.01, beta_=0.325):
    J = np.c_[np.ones_like(tau), np.log(tau), beta_ / tau]
    Cf = s * s * np.linalg.inv(J.T @ J)
    sd = np.sqrt(np.diag(Cf))
    sd2 = np.sqrt(np.diag(s * s * np.linalg.inv(J[:, :2].T @ J[:, :2])))
    return sd2[1], sd[1], Cf[1, 2] / sd[1] / sd[2]


for lo, want in ((0.01, (0.0043, 0.0143, 0.95)), (0.001, (0.0022, 0.0042, 0.86))):
    got = se(np.geomspace(lo, 0.1, 10))
    print("se", lo, got)
    assert abs(got[0] - want[0]) < 6e-5 and abs(got[1] - want[1]) < 6e-5 and abs(got[2] - want[2]) < 6e-3
# キュリー・ワイスの例題
for t, m_, chi_ in ((-0.01, 0.173, 49.1), (-0.1, 0.525, 4.11)):
    T = 1 + t
    mm = brentq(lambda x: x - math.tanh(x / T), 1e-6, 1)
    assert abs(mm - m_) < 6e-4 and abs((1 - mm * mm) / (T - 1 + mm * mm) - chi_) < 0.06
close(0.30 / math.sqrt(0.001), 9.487, 1e-3)
assert abs(0.0911 / 4 / math.sqrt(0.001) - 0.72) < 0.005
# 有限サイズの山の温度 (表の値)
for L_, T_, want in ((4, 2.794, 2.10), (6, 2.618, 2.09), (8, 2.529, 2.08), (10, 2.477, 2.08)):
    assert abs((T_ - 2 / math.log(1 + math.sqrt(2))) * L_ - want) < 0.006

# --- 例題10.2, 10.3 と演習の数値 ------------------------------------------
# 例題 (一次転移): a=c=1, b=-0.20
t1_ = 0.2**2 / 4
close(t1_, 0.010), close(math.sqrt(0.2 / 2), 0.316, 1e-3), close(0.2**2 / 3, 0.0133, 3e-3)
assert abs(argmin_grid(f6(t1_ + 1e-4, -0.2))[0]) < 1e-4
close(abs(argmin_grid(f6(t1_ - 1e-6, -0.2))[0]), math.sqrt(0.1), 1e-3)
# 例題 (ギンツブルグ): t_G = (I_3/4)^2 と xi^3/xi0^3
assert abs((0.0911 / 4) ** 2 - 5e-4) < 5e-5
close(0.001 ** -1.5, 3e4, 0.06)
# 演習 B1: 跳び, エントロピー, 極小の上限 1/3
close(math.sqrt(0.5), 0.707, 1e-3), close(A * 0.5, 0.5)
close(B * B / (3 * A * Cc), 1 / 3)
# 演習 B3, B4
close((0.0911 / 4) ** 2, 5.2e-4, 5e-4), close(2.0 ** -6, 1 / 64)
assert abs((0.04 + 0.002) / 0.04 - 1 - 0.05) < 1e-12
# 演習 A4: m^3 の項, a=b=1, w=0.2
ts_ = 0.2**2 / 4
close(ts_, 0.01)
f3 = lambda t: argmin_grid(lambda m: t * m**2 - 0.2 * m**3 + m**4, -0.5, 0.5, 2000001)
assert abs(f3(ts_ + 1e-5)[0]) < 1e-5
close(f3(ts_ - 1e-5)[0], 0.1, 3e-3)
close((f3(ts_ - 1e-5)[1] - f3(ts_ - 3e-5)[1]) / 2e-5, 0.01, 5e-3)
# 演習 B5: I_2 を実空間の K_0 と波数空間の2通りで
from scipy import special
I2r = 4 * integrate.dblquad(lambda y, x: (1 - x) * (1 - y) * special.k0(math.hypot(x, y)) / (2 * math.pi), 0, 1, 0, 1)[0]
# 1/(k^2+1) = int_0^inf e^{-s(k^2+1)} ds で, 各方向の積分に分ける
def one_dim(s):
    # int dk/2pi e^{-s k^2} sinc^2 = int_{-1}^{1} (1-|u|) 熱核 du
    return 2 * integrate.quad(lambda u: (1 - u) * math.exp(-u * u / (4 * s)) / math.sqrt(4 * math.pi * s), 0, 1, points=[min(0.5, 6 * math.sqrt(s))])[0]
I2k = integrate.quad(lambda s: math.exp(-s) * one_dim(s) ** 2, 0, np.inf, limit=300)[0]
close(I2r, I2k, 1e-5)
assert abs(I2r - 0.167) < 5e-4 and abs(I2r / 4 - 0.042) < 5e-4
print(f"I2 = {I2r:.5f}, {I2k:.5f}")
# 演習 C3: クロスオーバー
for x in (0.01, 1.0, 3.0, 100.0):
    a_, b_, c_ = 1.3, 0.8, 0.6
    sx = b_ * b_ / (3 * a_ * c_)
    m0 = lambda s: math.sqrt(brentq(lambda u: -a_ * s + 2 * b_ * u + 3 * c_ * u * u, 0, 1e4, xtol=1e-16))
    h = 1e-5
    num = (math.log(m0(x * sx * math.exp(h))) - math.log(m0(x * sx * math.exp(-h)))) / (2 * h)
    close(num, (1 + 1 / math.sqrt(1 + x)) / 4, 1e-6)
    close(m0(x * sx) ** 2, b_ / (3 * c_) * (math.sqrt(1 + x) - 1), 1e-8)
# 3次元の指数 (本文の d nu と nu(2-eta))
close(3 * 0.6301, 1.890, 5e-4), close(0.6301 * (2 - 0.0364), 1.237, 5e-4)
# 打ち切りの尾を含めた G の遠方
assert abs(math.cos(40 * 8.0) / (40 * 8.0)) > math.pi / 2 * math.exp(-8.0)
print("check_ch10 (追加分): 合格")
