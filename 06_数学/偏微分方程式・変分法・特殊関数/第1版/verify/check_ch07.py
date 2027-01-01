"""第7章の数値・恒等式・反例・演習の答えの点検。乱数は使わない。不一致があれば非0で終了する。

本文の図（TikZ の座標と式）の値もここで確かめる。証明の代わりではない。
"""
import numpy as np
import sympy as sy
from scipy.integrate import quad
from scipy.special import erfc, gamma as Gam
from scipy.stats import norm


def close(a, b, tol=1e-7, rel=True):
    scale = max(1.0, abs(b)) if rel else 1.0
    assert abs(a - b) <= tol * scale, (a, b)


x, t, y, s = sy.symbols("x t y s", real=True)
D, lam, C, a, kap = sy.symbols("D lambda C a kappa", positive=True)
X, T = sy.symbols("X T", positive=True)

K = sy.exp(-X**2 / (4 * D * T)) / sy.sqrt(4 * sy.pi * D * T)
V = sy.erfc(X / sy.sqrt(4 * D * T))
g = X / sy.sqrt(4 * sy.pi * D * T**3) * sy.exp(-X**2 / (4 * D * T))


def heat(u):
    return sy.simplify(sy.diff(u, T) - D * sy.diff(u, X, 2))


# 熱核、V、g、双極子
assert heat(K) == 0 and heat(V) == 0 and heat(g) == 0
assert sy.simplify(sy.diff(V, T) - g) == 0
assert sy.simplify(g + 2 * D * sy.diff(K, X)) == 0
v = X / T * K
assert heat(v) == 0
assert sy.simplify(v.subs({X: lam * X, T: lam**2 * T}, simultaneous=True) - v / lam**2) == 0
assert sy.simplify(v.subs(X, sy.sqrt(2 * D * T)) - 1 / (sy.sqrt(2 * sy.pi * sy.E) * T)) == 0
# ||v||_1 = sqrt(4D/(pi t))
for Dn, tn in [(0.7, 0.3), (2.0, 0.01)]:
    val = 2 * quad(lambda z: z / tn * np.exp(-z * z / (4 * Dn * tn)) / np.sqrt(4 * np.pi * Dn * tn), 0, np.inf)[0]
    close(val, np.sqrt(4 * Dn / (np.pi * tn)))

# V の常微分方程式と数値
eta = sy.symbols("eta")
f = sy.erfc(eta)
assert sy.simplify(f.diff(eta, 2) + 2 * eta * f.diff(eta)) == 0
close(erfc(0.5), 2 * (1 - norm.cdf(0.5 * np.sqrt(2))))
assert abs(2 * (1 - 0.7611) - 0.48) < 0.005 and abs(norm.cdf(0.71) - 0.7611) < 5e-5

# 図1の座標（D=1）
for tn, pts in {
    1: [(0.5, .724), (1, .480), (1.5, .289), (2, .157), (2.5, .077), (3, .034), (4, .005), (5, 0)],
    4: [(1, .724), (2, .480), (3, .289), (4, .157), (5, .077), (6, .034), (8, .005), (10, 0)],
    16: [(1, .860), (2, .724), (3, .596), (4, .480), (5, .377), (6, .289), (7, .216), (8, .157), (9, .112), (10, .077)],
}.items():
    for xn, yn in pts:
        assert abs(erfc(xn / np.sqrt(4 * tn)) - yn) < 1.1e-3, (tn, xn, yn, erfc(xn / np.sqrt(4 * tn)))
for z, yn in [(.25, .860), (.75, .596), (1.25, .377), (1.75, .216), (2, .157), (2.5, .077), (3, .034)]:
    assert abs(erfc(z / 2) - yn) < 1.1e-3, (z, yn)


def gn(xn, tau, Dn):
    return xn / np.sqrt(4 * np.pi * Dn * tau**3) * np.exp(-xn * xn / (4 * Dn * tau)) if tau > 0 else 0.0


# 基本の変換、V の変換
for xn, sn, Dn in [(1.0, 0.5, 1.0), (0.3, 4.0, 0.5), (2.0, 1.3, 2.5)]:
    close(quad(lambda u: np.exp(-sn * u) * gn(xn, u, Dn), 0, np.inf, limit=200)[0], np.exp(-xn * np.sqrt(sn / Dn)))
    close(quad(lambda u: np.exp(-sn * u) * erfc(xn / np.sqrt(4 * Dn * u)), 0, np.inf, limit=200)[0],
          np.exp(-xn * np.sqrt(sn / Dn)) / sn)
for b in [0.0, 0.4, 2.0]:
    close(quad(lambda z: np.exp(-z * z - (b / z) ** 2) if z > 0 else float(b == 0), 0, np.inf)[0],
          np.sqrt(np.pi) / 2 * np.exp(-2 * b))
# 到達時刻の密度の換算
a_ = X / sy.sqrt(2 * D)
assert sy.simplify(a_ / sy.sqrt(2 * sy.pi * T**3) * sy.exp(-a_**2 / (2 * T)) - g) == 0

# デュアメルの具体例と反例
u = (1 - sy.exp(-D * T)) / D * sy.cos(X)
assert sy.simplify(sy.diff(u, T) - D * sy.diff(u, X, 2) - sy.cos(X)) == 0 and u.subs(T, 0) == 0
assert sy.integrate(sy.exp(-D * (T - y)), (y, 0, T)).equals((1 - sy.exp(-D * T)) / D)

# 端の値が変わる場合：h(s)=cos 3s + s で (c) の2つの表示が一致し、方程式を差分で満たす
h = lambda r: np.cos(3 * r) + r
dh = lambda r: -3 * np.sin(3 * r) + 1


def ub(xn, tn, Dn=0.8):
    return quad(lambda tau: gn(xn, tau, Dn) * h(tn - tau), 0, tn, epsabs=1e-12, epsrel=1e-12, limit=200)[0]


def uc(xn, tn, Dn=0.8):
    V_ = lambda tau: erfc(xn / np.sqrt(4 * Dn * tau)) if tau > 0 else 0.0
    return h(0) * V_(tn) + quad(lambda r: dh(r) * V_(tn - r), 0, tn, epsabs=1e-12, epsrel=1e-12, limit=200)[0]


close(ub(0.7, 1.3), uc(0.7, 1.3), 1e-8)
e = 1e-3
res = (ub(0.7, 1.3 + e) - ub(0.7, 1.3 - e)) / (2 * e) - 0.8 * (ub(0.7 + e, 1.3) - 2 * ub(0.7, 1.3) + ub(0.7 - e, 1.3)) / e**2
assert abs(res) < 1e-4, res
# 端の近くは y = x/sqrt(4 D tau) に置き換えて積分する（tau のままでは鋭い山を拾えない）
near = quad(lambda yy: 2 / np.sqrt(np.pi) * np.exp(-yy * yy) * h(1.3 - 1e-8 / (4 * 0.8 * yy * yy)),
            1e-4 / np.sqrt(4 * 0.8 * 1.3), np.inf, limit=500)[0]
assert abs(near - h(1.3)) < 2e-3, near - h(1.3)

# B1
f = (1 + 2 * eta**2) * sy.erfc(eta) - 2 * eta / sy.sqrt(sy.pi) * sy.exp(-eta**2)
assert sy.simplify(f.diff(eta, 2) + 2 * eta * f.diff(eta) - 4 * f) == 0
assert sy.simplify(f.diff(eta) - (4 * eta * sy.erfc(eta) - 4 / sy.sqrt(sy.pi) * sy.exp(-eta**2))) == 0
assert sy.simplify(f.diff(eta, 2) - 4 * sy.erfc(eta)) == 0 and f.subs(eta, 0) == 1
assert heat(T * f.subs(eta, X / sy.sqrt(4 * D * T))) == 0
flux = -D * sy.diff(T * f.subs(eta, X / sy.sqrt(4 * D * T)), X).subs(X, 0)
assert sy.simplify(flux - 2 * sy.sqrt(D * T / sy.pi)) == 0
for z in [0.0, 0.3, 1.0, 3.0]:
    assert erfc(z) <= np.exp(-z * z) + 1e-15
close(quad(lambda r: erfc(0.9 / np.sqrt(4 * 1.5 * r)) if r > 0 else 0, 0, 2.0)[0],
      2.0 * float(f.subs(eta, 0.9 / np.sqrt(4 * 1.5 * 2.0))))

# B2
for xn, sn, k_, Dn in [(1.0, 0.7, 2.0, 1.0), (0.4, 3.0, 0.5, 2.0)]:
    u_ = lambda tn: quad(lambda tau: gn(xn, tau, Dn) * np.exp(-k_ * tau), 0, tn, limit=200)[0]
    close(quad(lambda tn: np.exp(-sn * tn) * u_(tn), 0, np.inf, limit=200)[0],
          np.exp(-xn * np.sqrt((sn + k_) / Dn)) / sn, 1e-6)
    close(u_(200.0), np.exp(-xn * np.sqrt(k_ / Dn)))

# B3
for Dn in [1.0, 0.4]:
    Kn = lambda z, tn: np.exp(-z * z / (4 * Dn * tn)) / np.sqrt(4 * np.pi * Dn * tn)
    ux = lambda xn, tn: quad(lambda yy: Kn(xn - yy, tn) - Kn(xn + yy, tn), 0, 1, epsabs=1e-14, epsrel=1e-14)[0]
    tn = 4000.0
    close(tn * ux(np.sqrt(2 * Dn * tn), tn), 1 / (Dn * np.sqrt(8 * np.pi * np.e)), 2e-3)
    for tn in [0.1, 1.0, 10.0]:
        xs = np.linspace(0, 8 * np.sqrt(Dn * tn) + 2, 400)
        assert max(abs(ux(z, tn)) for z in xs) <= np.sqrt(2 / np.e) / (4 * np.sqrt(np.pi) * Dn * tn)

# 長時間の定理：L は |gamma'| の最大値、反例の次数 t^{-a/2}
z = np.linspace(0, 5, 200001)
close(np.max(2 * z * np.exp(-z * z)), np.sqrt(2 / np.e), 1e-8)
ae = 1.5
I = quad(lambda w: -np.expm1(-w * w) * w**-ae, 0, 1)[0] + quad(lambda w: -np.expm1(-w * w) * w**-ae, 1, np.inf)[0]
for tn in [1e6, 1e8]:
    # y = e^s に置き換える（長い裾を数値積分で拾うため）。上端の残りは解析的に足す
    top = 40.0
    lhs = quad(lambda q: -np.expm1(-np.exp(2 * q) / (4 * tn)) * np.exp((1 - ae) * q), 0, top,
               points=[0.5 * np.log(4 * tn)], epsabs=0, epsrel=1e-11, limit=500)[0]
    lhs += np.exp((1 - ae) * top) / (ae - 1)
    close(tn ** (ae / 2) * lhs / np.sqrt(4 * np.pi * tn), 4 ** ((1 - ae) / 2) * I / np.sqrt(4 * np.pi), 5e-3)

# 多孔質媒体方程式
m, lam_, al = sy.symbols("m lambda alpha", positive=True)
assert sy.simplify((-(al * m) - 2 * al).subs(al, 1 / (m + 1)) - (-al - 1).subs(al, 1 / (m + 1))) == 0
xi = sy.symbols("xi", positive=True)
for mv in [sy.Rational(3, 2), 2, 3, 5]:
    al_ = sy.Rational(1) / (mv + 1)
    k = (mv - 1) / sy.Integer(1) / (2 * mv * (mv + 1))
    F = (C - k * xi**2) ** (1 / sy.Integer(1) / (mv - 1))
    for Cv, xv in [(1.0, 0.3), (2.5, 0.9)]:
        r1 = (F**mv).diff(xi) + al_ * xi * F
        r2 = (F**mv).diff(xi, 2) + al_ * (xi * F).diff(xi)
        U = T**(-al_) * F.subs(xi, X * T**(-al_))
        r3 = sy.diff(U, T) - sy.diff(U**mv, X, 2)
        for r, sub in [(r1, {C: Cv, xi: xv}), (r2, {C: Cv, xi: xv}), (r3, {C: Cv, X: xv, T: 1.7})]:
            assert abs(sy.N(r.subs(sub), 30)) < 1e-12, (mv, r)
    # 全質量の式
    mf = float(mv)
    kf = float(k)
    Bm = quad(lambda zz: (1 - zz * zz) ** (1 / (mf - 1)), -1, 1)[0]
    for Cv in [0.2, 1.0, 3.0]:
        R = np.sqrt(Cv / kf)
        M = quad(lambda zz: max(Cv - kf * zz * zz, 0) ** (1 / (mf - 1)), -R, R)[0]
        close(M, Cv ** (1 / (mf - 1) + 0.5) * kf**-0.5 * Bm)
# 図2の定数（m=2、M=1）
C2 = (np.sqrt(3) / 8) ** (2 / 3)
assert abs(C2 - 0.36056) < 1e-5
close(8 / np.sqrt(3) * C2**1.5, 1.0)
close(8 ** (-1 / 3), 0.5)
assert abs((1 / 12) * 8 ** (-2 / 3) - 1 / 48) < 1e-15
close(np.sqrt(12 * C2) * 8 ** (1 / 3), 2 * np.sqrt(12 * C2))
# A3
aa = sy.sqrt(12 * C)
assert sy.simplify(sy.integrate(C - xi**2 / 12, (xi, -aa, aa)) - 8 * C**sy.Rational(3, 2) / sy.sqrt(3)) == 0

# 反例（端で切った形）：右辺の式を数値積分で確かめる（m=2）
al_ = 1 / 3
k_ = 1 / 12
Cv, acut = 1.0, 1.5
F = lambda z: Cv - k_ * z * z
chi = lambda t_: (t_ - 1) ** 3 * (2 - t_) ** 3
chid = lambda t_: 3 * (t_ - 1) ** 2 * (2 - t_) ** 2 * (3 - 2 * t_)
# テスト関数の代わりに、x の滑らかな関数 sin(x/2)+x^2/10（台は有界区間の積分なので影響しない）
th = lambda z: np.sin(z / 2) + z * z / 10
thd = lambda z: np.cos(z / 2) / 2 + z / 5
thdd = lambda z: -np.sin(z / 2) / 4 + 0.2


def inner(t_):
    R = acut * t_**al_
    U = lambda z: t_**-al_ * F(z * t_**-al_)
    return quad(lambda z: U(z) * chid(t_) * th(z) + U(z) ** 2 * chi(t_) * thdd(z), -R, R, epsabs=1e-13)[0]


lhs = quad(inner, 1, 2, epsabs=1e-12)[0]
rhs = F(acut) ** 2 * quad(lambda t_: t_ ** (-2 * al_) * chi(t_) * (thd(acut * t_**al_) - thd(-acut * t_**al_)), 1, 2)[0]
close(lhs, rhs, 1e-9, rel=False)
assert abs(rhs) > 1e-4

# m -> 1 の極限
M = 2.0
prev = None
for mv in [1.1, 1.01, 1.001, 1.0001]:
    p = 1 / (mv - 1)
    kv = (mv - 1) / (2 * mv * (mv + 1))
    Bm = np.sqrt(np.pi) * np.exp(__import__("math").lgamma(p + 1) - __import__("math").lgamma(p + 1.5))
    Cm = (M * np.sqrt(kv) / Bm) ** (1 / (p + 0.5))
    xv, tv = 1.3, 2.0
    al_ = 1 / (mv + 1)
    U = tv**-al_ * max(Cm - kv * (xv * tv**-al_) ** 2, 0) ** p
    err = abs(U - M / np.sqrt(4 * np.pi * tv) * np.exp(-xv**2 / (4 * tv)))
    assert prev is None or err < prev
    prev = err
assert prev < 1e-4, prev

# B4：不変性の指数
al, be = sy.symbols("alpha beta")
assert sy.solve(sy.Eq(al + be, m * al + 2), be)[0].equals((m - 1) * al + 2)

# C2(3)：Q の指数と (2) の整合（m=3）
mv = 3.0
al_ = 1 / (mv + 1)
kv = (mv - 1) / (2 * mv * (mv + 1))
R = np.sqrt(1 / kv)
Fm = lambda z: max(1 - kv * z * z, 0) ** (1 / (mv - 1))
I2 = quad(lambda z: z * z * Fm(z), -R, R)[0]
Im = quad(lambda z: Fm(z) ** mv, -R, R)[0]
close(2 * al_ * I2, 2 * Im, 1e-8)

# B5：u = e^{-kappa t} K*u0。u0 = K(., s0) の場合の方程式と、一般の u0 の積分
s0 = sy.symbols("s0", positive=True)
ub5 = sy.exp(-kap * T) * K.subs(T, T + s0)
assert sy.simplify(sy.diff(ub5, T) - D * sy.diff(ub5, X, 2) + kap * ub5) == 0
for kn, tn, Dn in [(0.8, 0.5, 1.0), (-0.4, 1.2, 0.6)]:
    # u0 = 1 (0<y<1), 2 (1<y<3)
    def ub5n(xn):
        sd = np.sqrt(2 * Dn * tn)
        P = lambda lo, hi: norm.cdf((xn - lo) / sd) - norm.cdf((xn - hi) / sd)
        return np.exp(-kn * tn) * (P(0, 1) + 2 * P(1, 3))
    close(quad(ub5n, -20, 23, points=[0, 1, 3], limit=200)[0], np.exp(-kn * tn) * 5)

print("check_ch07: すべて一致")
