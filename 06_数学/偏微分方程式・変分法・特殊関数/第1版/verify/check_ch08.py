"""第8章の本文と解答の検算（乱数は反例探しのためのもので、シードを固定する）。不一致なら非0で終わる。"""
import math

import numpy as np
import sympy as sp
from scipy.integrate import quad, solve_ivp
from scipy.linalg import eigh_tridiagonal

rng = np.random.default_rng(8)
z, x, y, t, k, c, D, r, a, tau = sp.symbols("z x y t k c D r a tau", real=True)


def zero(e):
    return sp.simplify(e) == 0


# 比較原理で使う関数 h は熱方程式の解（n=2）
h = (2 * tau - t) ** -1 * sp.exp((x**2 + y**2) / (4 * D * (2 * tau - t)))
assert zero((sp.diff(h, t) - D * (sp.diff(h, x, 2) + sp.diff(h, y, 2))) / h)
# リプシッツ性を外した反例
T = sp.symbols("T", positive=True)
assert zero(sp.diff(T**2, T) - 2 * sp.sqrt(T**2))


def wave_residual(U, speed, f, diff=1):
    return diff * sp.diff(U, z, 2) + speed * sp.diff(U, z) + f(U)


# 正値性を外した反例
assert zero(wave_residual(sp.exp(-z / 2) * sp.cos(sp.sqrt(3) * z / 2), 1, lambda u: u))


def num_zero(expr, subs_list):
    for s in subs_list:
        assert abs(float(expr.subs(s).evalf(30))) < 1e-18, (expr, s)


pts = [{z: sp.Rational(n, 3)} for n in (-7, -1, 0, 2, 9)]
# 3次の波（命題8.13）と Zeldovich 型（演習 B2）、押し出し型（命題8.9）
for rv, Dv, av in [(1, 1, sp.Rational(1, 4)), (2, sp.Rational(1, 2), sp.Rational(7, 10)), (3, 2, sp.Rational(1, 2))]:
    U = 1 / (1 + sp.exp(z * sp.sqrt(sp.Rational(1) * rv / (2 * Dv))))
    sp_c = sp.sqrt(2 * rv * Dv) * (sp.Rational(1, 2) - av)
    num_zero(wave_residual(U, sp_c, lambda u: rv * u * (1 - u) * (u - av), Dv), pts)
    # 定理8.11 の等式
    dU = sp.lambdify(z, sp.diff(U, z), "math")
    I = quad(lambda s: dU(s) ** 2, -40, 40)[0]
    assert abs(float(sp_c) * I - float(rv * (1 - 2 * av) / 12)) < 1e-9
gam = 1 / sp.sqrt(2)
U = 1 / (1 + sp.exp(gam * z))
num_zero(wave_residual(U, gam, lambda u: u**2 * (1 - u)), pts)
for av in (3, 8):
    kk = sp.sqrt(sp.Rational(av, 2))
    num_zero(wave_residual(1 / (1 + sp.exp(kk * z)), kk + 1 / kk, lambda u: u * (1 - u) * (1 + av * u)), pts)
    assert float(kk + 1 / kk) > 2

# 命題8.9：c=2 では u=1 から出た傾き Q が u=0 で 0 に戻らない（a=8）。c=c_e では戻る
a8 = 8.0
ce = 2.5


def Qend(speed):
    fa = lambda u: u * (1 - u) * (1 + a8 * u)
    mu = (-speed + math.sqrt(speed**2 + 4 * (1 + a8))) / 2
    u1 = 1 - 1e-6
    sol = solve_ivp(lambda u, q: speed - fa(u) / q, (u1, 1e-4), [mu * 1e-6], rtol=1e-10, atol=1e-14, method="Radau")
    assert sol.success
    return sol.y[0, -1]


assert abs(Qend(ce) - 2 * 1e-4 * (1 - 1e-4)) < 1e-6
assert Qend(2.0) > 1e-2

# 定理8.8：ロジスティックで (1,0) から出た軌道は三角形の中を通って (0,0) に入る
for speed in (2.0, 2.5, 3.5355339059):
    kap = (speed - math.sqrt(max(speed**2 - 4, 0))) / 2
    mu = (-speed + math.sqrt(speed**2 + 4)) / 2
    sol = solve_ivp(lambda s, w: [w[1], -speed * w[1] - w[0] * (1 - w[0])], (0, 200), [1 - 1e-6, -mu * 1e-6],
                    rtol=1e-11, atol=1e-13)
    u, p = sol.y
    s = u > 1e-7  # これより先は積分の絶対誤差（1e-13）に埋もれる
    assert np.all((u[s] < 1) & (p[s] < 0) & (p[s] > -kap * u[s]))
    assert u[-1] < 1e-6

# チューリング：3条件と、波数を総当たりした結果（境界に近い組は除く）
ss = np.concatenate([np.linspace(1e-6, 5, 20001), np.geomspace(5, 1e5, 4000)])
count = 0
while count < 1500:
    J = rng.uniform(-3, 3, (2, 2))
    d = float(np.exp(rng.uniform(-3, 4)))
    fu, fv, gu, gv = J.ravel()
    tr, det = fu + gv, fu * gv - fv * gu
    stable = tr < -1e-3 and det > 1e-3
    third = d * fu + gv - 2 * math.sqrt(d * det) if det > 0 else -1
    if not stable or abs(third) < 1e-2:
        continue
    count += 1
    H = d * ss**2 - (d * fu + gv) * ss + det
    assert (H.min() < 0) == (third > 0), (J, d)
    if third > 0:
        assert (d - 1) * fu > 0 and fv * gu < 0 and fu * gv < det
        if fu > 0:  # 命題8.18
            beta = math.sqrt(-fv * gu)
            sstar = (beta * (d + 1) / math.sqrt(d) - (fu - gv)) / (d - 1)
            lam = lambda s: np.max(np.linalg.eigvals(J - s * np.diag([1, d])).real)
            top = lam(sstar)
            assert top > 0
            assert all(lam(sstar * q) <= top + 1e-10 for q in (0.5, 0.9, 0.999, 1.001, 1.1, 2))
            assert max(lam(s) for s in np.linspace(0, 4 * sstar + 1, 800)) <= top + 1e-10
# 拡散係数が等しい場合（3成分）
for _ in range(300):
    M = rng.normal(size=(3, 3))
    M -= (np.linalg.eigvals(M).real.max() + 0.1) * np.eye(3)
    for s in (0.0, 0.3, 10.0):
        assert np.linalg.eigvals(M - s * np.eye(3)).real.max() < 0


def band(J, d):
    fu, fv, gu, gv = J
    B, det = d * fu + gv, fu * gv - fv * gu
    q = math.sqrt(B * B - 4 * d * det)
    return (B - q) / (2 * d), (B + q) / (2 * d)


def lam(J, d, s):
    fu, fv, gu, gv = J
    return np.linalg.eigvals(np.array([[fu - s, fv], [gu, gv - d * s]])).real.max()


# 例題8.1・8.2
J = (0.8, 1.0, -1.8, -1.0)
sm, sp_ = band(J, 40)
assert round(sm, 4) == 0.0337 and round(sp_, 3) == 0.741
assert round(math.sqrt(sm), 3) == 0.184 and round(math.sqrt(sp_), 3) == 0.861
rd = (1 + math.sqrt(1.8)) / 0.8
assert round(rd, 3) == 2.927 and round(rd**2, 2) == 8.57
beta = math.sqrt(1.8)
w = beta * 41 / math.sqrt(40)
sstar = (w - 1.8) / 39
assert round(w, 3) == 8.697 and round(sstar, 4) == 0.1769 and round(math.sqrt(sstar), 4) == 0.4205
assert round(2 * math.pi / math.sqrt(sstar), 1) == 14.9 and round(lam(J, 40, sstar), 3) == 0.411
modes = [m for m in range(1, 40) if sm < (m * math.pi / 20) ** 2 < sp_]
assert modes == [2, 3, 4, 5]
L = {m: lam(J, 40, (m * math.pi / 20) ** 2) for m in modes}
assert round(L[2], 3) == 0.362 and round(L[3], 3) == 0.403 and max(L, key=L.get) == 3
assert 4 * 1.8 == 7.2
# 本文の d=4
assert 4 * 0.8 - 1 < 2 * math.sqrt(4)
# 演習 A1
sm, sp_ = band((1, -1, 2, -1.5), 10)
assert round(sm, 4) == 0.0636 and round(sp_, 3) == 0.786
# 演習 A2, A3
assert round(math.sqrt(2 * 2 * 0.5) * (0.5 - 0.7), 3) == -0.283
assert sorted(np.roots([0.5, -2.5, 2]).real.tolist()) == [1.0, 4.0]
# 演習 B1
for y0 in (0.05, 0.5, 1.0, 2.0):
    C = max((1 - y0) / y0, 1)
    for s in np.linspace(0, 10, 101):
        yy = y0 / (y0 + (1 - y0) * math.exp(-s))
        assert abs(yy - 1) <= C * math.exp(-s) * (1 + 1e-12) + 1e-15
# 演習 B3
sm, sp_ = band(J, 20)
assert round(sm, 4) == 0.074 and round(sp_, 3) == 0.676
km, kp = math.sqrt(sm), math.sqrt(sp_)
assert round(km, 3) == 0.272 and round(kp, 3) == 0.822 and round(kp / km, 2) == 3.02
assert [m for m in range(1, 20) if km < m * math.pi / 10 < kp] == [1, 2]
for ell in np.linspace(math.pi / kp * 1.0001, 300, 3000):
    assert any(km < m * math.pi / ell < kp for m in range(1, 200))
# 演習 B4
for _ in range(2000):
    av, bv, d = rng.uniform(0, 2), rng.uniform(0.01, 3), float(np.exp(rng.uniform(0.01, 6)))
    m = av + bv
    JJ = ((bv - av) / m, m * m, -2 * bv / m, -m * m)
    cond = (bv > av) and (bv - av < m**3) and math.sqrt(d) > m**1.5 * (math.sqrt(m) + math.sqrt(2 * bv)) / (bv - av)
    tr, det = JJ[0] + JJ[3], JJ[0] * JJ[3] - JJ[1] * JJ[2]
    assert abs(det - m * m) < 1e-9 * max(1, m * m)
    full = tr < 0 and d * JJ[0] + JJ[3] > 2 * math.sqrt(d * det)
    assert full == cond
# 演習 C2
for _ in range(500):
    gv = rng.uniform(0.1, 2)
    fu = -gv - rng.uniform(0.1, 2)
    prod = fu * gv - rng.uniform(0.1, 2)  # fv*gu
    det0 = fu * gv - prod
    for s in det0 / gv * np.array([1.001, 2, 10, 1000]):
        ev = np.linalg.eigvals(np.array([[fu - s, 1.0], [prod, gv]])).real.max()
        assert 0 < ev < gv and gv - ev <= -prod / (s - fu) + 1e-9
# 演習 D1：U' は固有値 0 の固有関数
aa = sp.Rational(3, 10)
U = 1 / (1 + sp.exp(z / sp.sqrt(2)))
cc = sp.sqrt(2) * (sp.Rational(1, 2) - aa)
u_ = sp.symbols("u_")
fp = sp.diff(u_ * (1 - u_) * (u_ - aa), u_)
V = sp.diff(U, z)
num_zero(sp.diff(V, z, 2) + cc * sp.diff(V, z) + fp.subs(u_, U) * V, pts)
# 演習 D1：1/4<a<3/4 の第2固有値と固有関数（零点は1つ）
T_ = sp.symbols("T_")
g = 1 / sp.sqrt(2)
for av in (sp.Rational(3, 10), sp.Rational(1, 2), sp.Rational(7, 10)):
    b = sp.Rational(1, 2) - av
    cc = sp.sqrt(2) * b
    U = 1 / (1 + sp.exp(g * z))
    phi = sp.exp(-cc * z / 2) * sp.exp(2 * b * g * z) * (sp.tanh(g * z / 2) - 2 * b) / sp.cosh(g * z / 2)
    res = sp.diff(phi, z, 2) + cc * sp.diff(phi, z) + (-3 * U**2 + 2 * (1 + av) * U - av) * phi \
        + sp.Rational(3, 2) * av * (1 - av) * phi
    for q in (-3, -1, 0, sp.Rational(1, 2), 4):
        assert abs(float(res.subs(z, q).evalf(40))) < 1e-25
    assert abs(float(4 * b)) < 1 and abs(float(2 * b)) < 1  # 零点 tanh=2b はちょうど1つ


def spec_top(av, half, hh=0.05, n=3):
    """重み e^{cz/2} を掛けた対称な形の差分行列の、大きいほうから n 個の固有値"""
    zz = np.arange(-half, half + hh / 2, hh)
    U = 1 / (1 + np.exp(zz / math.sqrt(2)))
    c2 = 2 * (0.5 - av) ** 2
    V = -3 * U**2 + 2 * (1 + av) * U - av - c2 / 4
    N = len(zz)
    return eigh_tridiagonal(V - 2 / hh**2, np.full(N - 1, 1 / hh**2), select="i", select_range=(N - n, N - 1))[0][::-1]


for av in (0.3, 0.35, 0.5):
    ev = spec_top(av, 80)
    assert abs(ev[0]) < 1e-3 and abs(ev[1] + 1.5 * av * (1 - av)) < 1e-3
# 1/4<a<3/4 の外では、第2の値は区間を広げると本質的スペクトルの上端へ寄る
for av in (0.1, 0.2, 0.8):
    edge = -((0.5 - av) ** 2 / 2 + min(av, 1 - av))
    g40, g80 = edge - spec_top(av, 40)[1], edge - spec_top(av, 80)[1]
    assert 0 < g80 < 0.4 * g40, (av, g40, g80)

# 定理8.2の(H3)を外した例
xx, tt = sp.symbols("xx tt")
C = sp.cos(sp.pi * xx / 2)
u = tt**2 * C**4
res = sp.diff(u, tt) - sp.diff(u, xx, 2) - 12 * tt * C**2
form = tt * C**2 * ((2 + 4 * sp.pi**2 * tt) * C**2 - 3 * sp.pi**2 * tt - 12)
for xv, tv in [(0.1, 0.2), (0.7, 0.9), (-0.4, 1.0), (0.95, 0.5)]:
    assert abs(float((res - form).subs({xx: xv, tt: tv}).evalf(30))) < 1e-12
    assert float(res.subs({xx: xv, tt: tv})) <= 0
# 8.5節：区間の長さの例
assert round(math.pi / math.sqrt(band(J, 40)[1]), 2) == 3.65 and band(J, 40)[1] < (math.pi / 3.6) ** 2
print("check_ch08: all assertions passed")
