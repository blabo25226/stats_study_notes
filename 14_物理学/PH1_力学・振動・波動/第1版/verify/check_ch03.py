"""第3章「保存則：運動量・角運動量・エネルギー」の本文と解答の数値・恒等式・有限の反例を assert で確かめる。

使い方: python verify/check_ch03.py   （不一致があれば AssertionError で非0終了）

乱数は使わない。数値解との一致は有限個のパラメータで確かめるだけなので、証明の代わりにはならない。
ビリアル定理の時間平均の数値実験は sim_ch03.py に分けた。
"""
import math
import platform

import numpy as np
import scipy
import sympy as sp
from scipy.integrate import quad, solve_ivp

pi = math.pi
G0, GN = 9.8, 6.67e-11


def near(value, printed, digits):
    """value を有効数字 digits 桁に丸めると printed になるか。"""
    got = float(f"{value:.{digits - 1}e}")
    assert math.isclose(got, printed, rel_tol=1e-9), (value, printed)


def ivp(f, t1, y0, **kw):
    s = solve_ivp(f, (0, t1), y0, rtol=1e-11, atol=1e-13, **kw)
    assert s.success
    return s


# ---------- 3.1 仕事 ----------
def work():
    near(0.5 * 1000 * 20**2, 2.0e5, 2)
    near(20 * 3.6, 72, 2)
    rope, fric = 50 * math.cos(pi / 6) * 10, -30 * 10
    near(rope, 433, 3)
    near(rope + fric, 133, 3)
    near(math.sqrt(2 * 133 / 20), 3.6, 2)
    assert 20 * G0 - 50 * math.sin(pi / 6) > 0                       # そりは床を離れない
    near(60 * G0 * 3.0, 1.8e3, 2)
    near(60 * G0 * 3.0 / 4.0, 440, 2)
    food = 2000 * 4184 / 86400                                       # 食事の平均の仕事率
    near(food, 100, 1)
    assert 60 * G0 * 3.0 / 4.0 / food > 4                            # 本文「4倍以上」


# ---------- 3.2 保存力 ----------
def potential():
    x, y, z, b, k, a = sp.symbols("x y z b k a", real=True)
    r = sp.sqrt(x**2 + y**2 + z**2)
    X = sp.Matrix([x, y, z])
    assert sp.simplify(sp.Matrix([sp.diff(1 / r, v) for v in X]) + X / r**3) == sp.zeros(3, 1)
    near(0.5 * 200 * 0.10**2, 1.0, 2)
    near(GN * 5.97e24 / 6.37e6, 6.3e7, 2)
    Re, h, GM = sp.symbols("R h GM", positive=True)
    assert sp.simplify(GM * (1 / Re - 1 / (Re + h)) - GM / Re**2 * h * Re / (Re + h)) == 0
    Fx, Fy = -b * y / (x**2 + y**2), b * x / (x**2 + y**2)
    curl = b * (y**2 - x**2) / (x**2 + y**2) ** 2
    assert sp.simplify(sp.diff(Fy, x) - curl) == 0 and sp.simplify(sp.diff(Fx, y) - curl) == 0
    th, R = sp.symbols("theta R", positive=True)
    c = {x: R * sp.cos(th), y: R * sp.sin(th)}
    integrand = sp.simplify(Fx.subs(c) * sp.diff(c[x], th) + Fy.subs(c) * sp.diff(c[y], th))
    assert sp.simplify(integrand - b) == 0
    assert sp.integrate(integrand, (th, 0, 2 * sp.pi)) == 2 * sp.pi * b
    U = -b * sp.atan2(y, x)
    assert sp.simplify(sp.diff(U, x) + Fx) == 0 and sp.simplify(sp.diff(U, y) + Fy) == 0
    assert U.subs({x: 1, y: 0}) - U.subs({x: 0, y: 1}) == sp.pi * b / 2


# ---------- 3.3 力学的エネルギー ----------
def energy():
    # 宙返り
    h, a, g, m, p = sp.symbols("h a g m phi", positive=True)
    v2 = 2 * (g * h - g * a * (1 - sp.cos(p)))
    N = sp.expand(m * v2 / a + m * g * sp.cos(p))
    assert sp.simplify(N - m * g * (2 * h / a - 2 + 3 * sp.cos(p))) == 0
    assert sp.simplify(N.subs(p, sp.pi) - m * g * (2 * h / a - 5)) == 0
    assert sp.simplify(v2.subs(p, sp.pi) - 2 * g * (h - 2 * a)) == 0
    near(2.5 * 5.0, 12.5, 3)
    near(math.sqrt(2 * G0 * 12.5), 16, 2)
    # 2a<h<5a/2 では頂上に着く前に N=0、その点で v^2>0
    for q in (2.05, 2.2, 2.45):
        c = (2 - 2 * q) / 3
        assert -1 < c < 0 and 2 * q - 2 * (1 - c) > 0
    # 抵抗つき振動のグラフの式
    z, w = 0.1, math.sqrt(1 - 0.01)
    near(w, 0.99499, 5)
    s = ivp(lambda t, y: [y[1], -y[0] - 2 * z * y[1]], 10, [1, 0], t_eval=[1.0, 5.0, 10.0])
    for t, xx, vv in zip(s.t, *s.y):
        assert abs(xx - math.exp(-z * t) * (math.cos(w * t) + z / w * math.sin(w * t))) < 1e-8
        assert abs(vv + math.exp(-z * t) * math.sin(w * t) / w) < 1e-8
    near(2.0e5 / (10 * 450), 44, 2)
    near(80 * G0 * 56, 4.4e4, 2)
    # 手で引くばね
    t, k, V = sp.symbols("t k V", positive=True)
    om = sp.sqrt(k / m)
    x = V * t - V / om * sp.sin(om * t)
    assert sp.simplify(m * x.diff(t, 2) - k * (V * t - x)) == 0
    assert x.subs(t, 0) == 0 and x.diff(t).subs(t, 0) == 0
    E = m * x.diff(t) ** 2 / 2 + k * (V * t - x) ** 2 / 2
    assert sp.simplify(E - m * V**2 * (1 - sp.cos(om * t))) == 0
    assert sp.simplify(E.diff(t) - k * (V * t - x) * V) == 0


# ---------- 3.4 運動量・角運動量 ----------
def momentum():
    near(0.15 * 40, 6.0, 2)
    near(6.0 / 0.010, 600, 2)
    near(6.0 / 0.10, 60, 2)
    near(10 * 0.80, 8.0, 2)
    near(10 * 0.10, 1.0, 2)
    near(10 * 0.80 * math.sin(math.radians(30)), 4.0, 2)
    # 軸のまわりのモーメント：原点を軸の上でずらしても同じ。作用線が軸と交わる力、軸に平行な力では 0
    ev, rv, Fv = (sp.Matrix(sp.symbols(f"{c}1:4")) for c in "erF")
    lam, mu = sp.symbols("lam mu")
    assert sp.expand(ev.dot((rv - lam * ev).cross(Fv)) - ev.dot(rv.cross(Fv))) == 0
    assert sp.expand(ev.dot(rv.cross(mu * (rv - lam * ev)))) == 0 and sp.expand(ev.dot(rv.cross(mu * ev))) == 0
    m, r0, r1, v0 = 0.10, 0.40, 0.20, 1.0
    L = m * r0 * v0
    near(L / (m * r1), 2.0, 2)
    near(L**2 / (2 * m * r0**2), 0.050, 2)
    near(L**2 / (2 * m * r1**2), 0.20, 2)
    near(quad(lambda r: L**2 / (m * r**3), r1, r0)[0], 0.15, 2)
    # 有限の速さで引いても、L の保存と、張力の仕事 = K の増加が成り立つ（r(t) を滑らかに指定して積分）
    T1 = 40.0
    r = lambda t: r0 + (r1 - r0) * (t / T1 - math.sin(2 * pi * t / T1) / (2 * pi))
    rd = lambda t: (r1 - r0) / T1 * (1 - math.cos(2 * pi * t / T1))
    rdd = lambda t: (r1 - r0) * 2 * pi / T1**2 * math.sin(2 * pi * t / T1)
    W = quad(lambda t: -(L**2 / (m * r(t) ** 3) - m * rdd(t)) * rd(t), 0, T1, limit=200)[0]
    assert abs(W - 0.15) < 1e-9
    # 小刻みに揺らすと |r'|/v は小さくても |r''|/(v^2/r) は小さくない（条件が2つ要る理由）
    assert 1e-4 * 200 / v0 < 0.03 and 1e-4 * 200**2 / (v0**2 / r0) > 1
    assert abs(60 * (3.0 - 1.0) + 120 * (-1.0)) < 1e-12              # 船
    a, f = sp.symbols("a f", nonzero=True)
    e1, F = sp.Matrix([a, 0, 0]), sp.Matrix([0, f, 0])
    assert e1.cross(F) + (-e1).cross(-F) == sp.Matrix([0, 0, 2 * a * f])
    # K の変化 = 外力の仕事率 + 内力の組ごとの F_ij.(v_i-v_j)（3質点、F_ij=-F_ji だけを仮定）
    v = [sp.Matrix(sp.symbols(f"v{i}_1:4")) for i in range(3)]
    X = [sp.Matrix(sp.symbols(f"X{i}_1:4")) for i in range(3)]
    G = {(i, j): sp.Matrix(sp.symbols(f"G{i}{j}_1:4")) for i in range(3) for j in range(i + 1, 3)}
    tot = [X[i] + sum((G[i, j] if i < j else -G[j, i] for j in range(3) if j != i), sp.zeros(3, 1)) for i in range(3)]
    lhs = sum(tot[i].dot(v[i]) for i in range(3))
    rhs = sum(X[i].dot(v[i]) for i in range(3)) + sum(g.dot(v[i] - v[j]) for (i, j), g in G.items())
    assert sp.expand(lhs - rhs) == 0


# ---------- 3.5 対称性 ----------
def symmetry():
    # 無限小回転と e・(r×g) = (e×r)・g
    s = sp.symbols("s")
    e = sp.Matrix(sp.symbols("e1:4")); r = sp.Matrix(sp.symbols("r1:4")); q = sp.Matrix(sp.symbols("g1:4"))
    assert sp.expand(e.dot(r.cross(q)) - e.cross(r).dot(q)) == 0
    Rz = sp.Matrix([[sp.cos(s), -sp.sin(s), 0], [sp.sin(s), sp.cos(s), 0], [0, 0, 1]])
    assert (Rz * r).diff(s).subs(s, 0) == sp.Matrix([0, 0, 1]).cross(r)
    # 3体（対ポテンシャル u=-m_i m_j/r + 0.3 r^2）で P, L, E が数値解に沿って一定
    ms = np.array([1.0, 2.0, 0.5])

    def acc(x):
        A = np.zeros((3, 3))
        for i in range(3):
            for j in range(3):
                if i != j:
                    d = x[i] - x[j]; n = np.linalg.norm(d)
                    A[i] -= (ms[i] * ms[j] / n**2 + 0.6 * n) * d / n
        return A / ms[:, None]

    def inv(z):
        x, v = z[:9].reshape(3, 3), z[9:].reshape(3, 3)
        U = sum(-ms[i] * ms[j] / np.linalg.norm(x[i] - x[j]) + 0.3 * np.linalg.norm(x[i] - x[j]) ** 2
                for i in range(3) for j in range(i))
        P = (ms[:, None] * v).sum(0)
        L = np.cross(x, ms[:, None] * v).sum(0)
        return np.concatenate([P, L, [0.5 * (ms * (v**2).sum(1)).sum() + U]])

    z0 = np.array([1, 0, 0, -1, 0.5, 0.2, 0, -1.5, 0.4, 0.1, 0.6, 0, 0, -0.4, 0.3, 0.5, 0, -0.2], float)
    zz = ivp(lambda t, z: np.concatenate([z[9:], acc(z[:9].reshape(3, 3)).ravel()]), 5, z0).y
    assert np.max(np.abs(inv(zz[:, -1]) - inv(z0))) < 1e-7
    assert np.max(np.abs(zz[:, -1] - z0)) > 0.5


# ---------- 3.6 二体問題 ----------
def twobody():
    m1, m2 = sp.symbols("m1 m2", positive=True)
    M, mr = m1 + m2, m1 * m2 / (m1 + m2)
    Vc, v = sp.Matrix(sp.symbols("V1:4")), sp.Matrix(sp.symbols("v1:4"))
    Rc, r = sp.Matrix(sp.symbols("R1:4")), sp.Matrix(sp.symbols("r1:4"))
    v1, v2, r1, r2 = Vc + m2 / M * v, Vc - m1 / M * v, Rc + m2 / M * r, Rc - m1 / M * r
    assert sp.simplify(m1 * v1.dot(v1) + m2 * v2.dot(v2) - M * Vc.dot(Vc) - mr * v.dot(v)) == 0
    L = m1 * r1.cross(v1) + m2 * r2.cross(v2) - M * Rc.cross(Vc) - mr * r.cross(v)
    assert sp.simplify(L) == sp.zeros(3, 1)
    assert sp.simplify(mr * (1 / m1 + 1 / m2) - 1) == 0
    # 質点1だけに外力 -k r1: m_r r'' = F - (m2/M) k r1
    k, F, x1 = sp.symbols("k F x1")
    assert sp.simplify(mr * ((F - k * x1) / m1 + F / m2) - F + m2 / M * k * x1) == 0
    # 質点2に乗って見る: m1 r'' = F + (m1/m2) F から m_r r'' = F
    assert sp.simplify(mr * (F + m1 / m2 * F) / m1 - F) == 0
    # (H2) だけを外す: F=-k(1+R^2/l^2) r（1次元）。全運動量は 0 のままだが、r の動きが重心の位置で変わる
    rs = []
    for Rc0 in (0.0, 3.0):
        f = lambda t, z: [z[2], z[3], -(1 + 0.2 * ((z[0] + z[1]) / 2) ** 2) * (z[0] - z[1]),
                          (1 + 0.2 * ((z[0] + z[1]) / 2) ** 2) * (z[0] - z[1])]
        z = ivp(f, 2.0, [Rc0 + 0.5, Rc0 - 0.5, 0, 0]).y[:, -1]
        assert abs(z[2] + z[3]) < 1e-9
        rs.append(z[0] - z[1])
    assert abs(rs[0] - rs[1]) > 0.5
    ME, Mm, d = 5.97e24, 7.35e22, 3.84e8
    near(Mm / (ME + Mm) * d, 4.7e6, 2)
    near(ME / (ME + Mm), 0.988, 3)
    # 51 Peg
    GMs, T = 1.1 * 1.33e20, 4.23 * 86400
    vp = (2 * pi * GMs / T) ** (1 / 3)
    near(vp, 1.4e5, 2)
    aa = vp * T / (2 * pi)
    near(aa, 7.9e9, 2)
    assert abs(vp**2 / aa / (GMs / aa**2) - 1) < 1e-12
    assert 18 < 1.5e11 / aa < 20
    near(59 / vp, 4.3e-4, 2)
    near(1.1 * 2.0e30 * 59 / vp, 9.5e26, 2)
    assert 0.48 < 1.1 * 2.0e30 * 59 / vp / 1.9e27 < 0.52
    assert 2000 < vp / 59 < 2500


# ---------- 3.7 衝突 ----------
def collision():
    m, M, h = 0.010, 2.0, 0.20
    V = math.sqrt(2 * G0 * h)
    near(V, 1.98, 3)
    near((M + m) / m * V, 4.0e2, 2)
    near(m / (M + m) * 100, 0.5, 1)
    near(math.sqrt(2 * (M + m) * G0 * h / m), 28, 2)
    # 衝突の間の外力の条件：1ミリ秒、糸1 m、張力 30 N（重さ+向心力より大きい）
    shift = V / 2 * 1e-3
    near(shift, 1e-3, 1)
    assert (M + m) * (G0 + V**2) < 30 and 30 * 1e-3 * 1e-3 / ((M + m) * V) < 1e-5
    near((M + m) * V, 4.0, 2)
    # 一直線上の衝突：運動量保存と反発係数から損失の式
    a, b, u, w, e = sp.symbols("a b u w e", positive=True)
    x, y = sp.symbols("x y")
    s = sp.solve([a * x + b * y - a * u - b * w, (y - x) - e * (u - w)], [x, y])
    loss = (a * u**2 + b * w**2 - a * s[x] ** 2 - b * s[y] ** 2) / 2
    assert sp.simplify(loss - a * b / (a + b) * (u - w) ** 2 * (1 - e**2) / 2) == 0
    # 静止した相手への正面衝突の速度
    assert sp.simplify(s[x].subs(w, 0) - (a - e * b) / (a + b) * u) == 0
    assert sp.simplify(s[y].subs(w, 0) - (1 + e) * a / (a + b) * u) == 0
    # 図の三角形：cos35*4 = 3.2766、直角、重心の系の角 70 度
    near(4 * math.cos(math.radians(35)), 3.2766, 5)
    p = 3.2766 * np.array([math.cos(math.radians(35)), math.sin(math.radians(35))])
    assert abs(p @ (np.array([4, 0]) - p)) < 1e-3 and abs(np.hypot(*(p - [2, 0])) - 2) < 1e-4
    assert abs(math.degrees(math.atan2(p[1], p[0] - 2)) - 70) < 1e-2


# ---------- 3.8 ビリアル定理 ----------
def virial():
    s, E, Kb, Ub = sp.symbols("s E K U")
    sol = sp.solve([2 * Kb - s * Ub, Kb + Ub - E], [Kb, Ub])
    assert sp.simplify(sol[Kb] - s * E / (s + 2)) == 0 and sp.simplify(sol[Ub] - 2 * E / (s + 2)) == 0
    # 4乗のばね: 1周期の平均で <K>=2<U>、2次+4次: 2<K>=<k x^2+4 b x^4>
    for kk, bb in ((0.0, 1.0), (1.0, 0.7)):
        f = lambda t, z: [z[1], -kk * z[0] - 4 * bb * z[0] ** 3]
        ev = lambda t, z: z[1]
        ev.direction = -1
        q = lambda t, z: [*f(t, z), z[1] ** 2 / 2, kk * z[0] ** 2 / 2 + bb * z[0] ** 4, kk * z[0] ** 2 + 4 * bb * z[0] ** 4]
        r = ivp(q, 20, [1, 0, 0, 0, 0], events=ev)
        i = [j for j, t in enumerate(r.t_events[0]) if t > 1e-6][0]
        K, U, W = r.y_events[0][i][2:]
        assert abs(2 * K / W - 1) < 1e-8
        assert (abs(K / U - 2) < 1e-8) == (kk == 0)
    # 楕円軌道（離心率0.6）の |r.v| の最大値は 0.6
    u = np.linspace(0, 2 * pi, 100001)
    near(np.max(0.6 * np.sin(u)), 0.6, 6)
    assert abs(0.5 * 1.6**2 - 1 - 0.28) < 1e-12


# ---------- 演習 A, B ----------
def ex_ab():
    near(math.sqrt(2 * G0 * 3.0), 7.7, 2)
    near(20 * G0 * 3.0, 588, 3)
    near(588 - 0.5 * 20 * 5**2, 338, 3)
    near(338 / 6.0, 56, 2)
    v = math.sqrt(2 * G0)
    near(v, 4.43, 3)
    near(60 * v, 266, 3)
    N1, N2 = 588 + 60 * v / 0.010, 588 + 60 * v / 0.20
    near(N1, 2.7e4, 2); near(N2, 1.9e3, 2); near(N1 / 588, 46, 2); near(N2 / 588, 3.3, 2)
    assert 0.27 < 588 / N2 < 0.33
    # B2
    loss = 0.20 * 0.20 * G0 * 1.0
    near(loss, 0.392, 3)
    near(math.sqrt(2 * 1.0 / 0.20), 3.2, 2)
    near(1 - loss, 0.608, 3); near((1 - loss) / (0.20 * G0), 0.31, 2)
    near(1 - 2 * loss, 0.216, 3); near((1 - 2 * loss) / loss, 0.55, 2); near(1 / loss, 2.55, 3)
    # B3
    mr = 6.0e24 * 7.3e22 / 6.073e24
    near(mr, 7.2e22, 2)
    vv = 2 * pi * 3.8e8 / (27 * 86400)
    near(vv, 1.0e3, 2)
    K, U = 0.5 * mr * vv**2, GN * 6.0e24 * 7.3e22 / 3.8e8
    near(K, 4e28, 1); near(U, 8e28, 1); near(2 * K / U, 0.98, 2)
    # B4
    mass = lambda ratio: (14 - ratio) / (ratio - 1)
    q = 3.3e7 / 4.7e6
    near(q, 7.02, 3); near(mass(q), 1.16, 3)
    near(0.9 * 4.7e6, 4.23e6, 3); near(1.1 * 4.7e6, 5.17e6, 3)
    near(q / 0.9, 7.80, 3); near(mass(q / 0.9), 0.91, 2)
    near(q / 1.1, 6.38, 3); near(mass(q / 1.1), 1.42, 3)
    near(4 * 207 / 208**2, 0.019, 2)
    # B5
    near(50 * 2.0, 100, 2); near(50 * 2.0**2, 200, 2)
    near(0.5 * 50 * 2.0**2, 100, 2); near(50 * 2.0**2 - 0.5 * 50 * 2.0**2, 100, 2)
    mu, g, V = sp.symbols("mu g V", positive=True)
    t1 = V / (mu * g)
    slip = V * t1 - mu * g * t1**2 / 2
    assert sp.simplify(mu * g * slip - V**2 / 2) == 0


# ---------- 演習 D1(d) ----------
def hard_wall():
    """硬い壁の立方体（1辺3、原点は中心）、反発力 u=exp(-r^2)、6粒子。2通りの圧力の差が (Q(t)-Q(0))/(3Vt) に合うか。"""
    ell, t_end, res = 3.0, 4.0, []
    x0 = np.array([[-1, -1, -1], [1, -1, 0.3], [0.2, 1, -0.8], [-0.9, 0.7, 0.9], [0.8, 0.6, 1.1], [0.1, -0.4, 0.2]])
    v0 = np.array([[1.1, 0.7, -0.4], [-0.8, 1.3, 0.5], [0.6, -1.2, 0.9], [1.4, 0.3, -1.0], [-0.5, -0.9, 1.2], [0.9, 0.4, 0.8]])

    def force(x):
        d = x[:, None] - x[None]
        F = 2 * d * np.exp(-(d**2).sum(-1))[..., None]               # F_ij = -grad u
        return F.sum(1), 0.5 * (d * F).sum()

    for n in (4000, 8000):
        h, x, v, wall = t_end / n, x0.copy(), v0.copy(), 0.0
        F, vir = force(x)
        acc = 0.5 * ((v**2).sum() + vir)                             # 台形則で 2K + sum r_ij.F_ij
        for i in range(n):
            v += 0.5 * h * F
            x += h * v
            out = np.abs(x) > ell / 2
            wall += 2 * np.abs(v[out]).sum()
            x[out] = np.sign(x[out]) * ell - x[out]
            v[out] *= -1
            F, vir = force(x)
            v += 0.5 * h * F
            acc += (0.5 if i == n - 1 else 1.0) * ((v**2).sum() + vir)
        pv, pw = acc * h / t_end / (3 * ell**3), wall / (6 * ell**2 * t_end)
        rhs = ((x * v).sum() - (x0 * v0).sum()) / (3 * ell**3 * t_end)
        res.append(abs(pv - pw - rhs) / pw)
        assert abs(rhs) / pw > 1e-2 and wall > 0                     # 差そのものは小さくない
    assert res[0] < 2e-3 and res[1] < 1e-3, res
    print("   hard wall mismatch", res)


# ---------- 演習 C, D ----------
def ex_cd():
    r, c = sp.symbols("rho c", positive=True)
    assert sp.simplify(1 / r**2 - (1 - c**2) / (1 + 2 * r * c + r**2)
                       - (1 + r * c) ** 2 / (r**2 * (1 + 2 * r * c + r**2))) == 0
    for m1, m2 in ((1.0, 1.0), (3.0, 1.0), (0.4, 1.0), (7300.0, 1.0)):
        rho, M = m1 / m2, m1 + m2
        th = np.linspace(0, pi, 200001)[:-1]
        d = np.stack([np.cos(th), np.sin(th)])
        ex = np.array([[1.0], [0.0]])
        v1, v2 = m1 / M * ex + m2 / M * d, m1 / M * ex - m1 / M * d
        assert np.allclose(m1 * v1 + m2 * v2, m1 * ex)
        assert np.allclose(m1 * (v1**2).sum(0) + m2 * (v2**2).sum(0), m1)
        n = np.hypot(*v1)
        assert np.allclose(v1[0] / n, (rho + np.cos(th)) / np.sqrt(1 + 2 * rho * np.cos(th) + rho**2))
        frac = m2 * (v2**2).sum(0) / m1
        assert np.allclose(frac, 4 * rho / (1 + rho) ** 2 * np.sin(th / 2) ** 2)
        ang = np.arctan2(v1[1], v1[0])
        if rho > 1:
            assert abs(math.sin(ang.max()) - 1 / rho) < 1e-6 / rho
        assert (ang.max() > pi / 2) == (rho < 1)
        if rho > 1000:
            assert np.all(ang**2 <= frac / rho * (1 + 1e-3) + 1e-18)
    near(math.degrees(1 / 7300), 0.008, 1)
    near(math.sqrt(1 / 7300), 0.012, 2); near(math.degrees(math.sqrt(1 / 7300)), 0.7, 1)
    near((pi / 2) ** 2 * 7300, 2e4, 1)
    # alpha粒子 5 MeV と、金の最も内側の電子（v=79/137 c）の運動量の比
    p_a = math.sqrt(2 * 6.64e-27 * 5e6 * 1.602e-19)
    b = 79 / 137
    assert 9.11e-31 * 3e8 * b / math.sqrt(1 - b * b) / p_a < 1e-2
    # 動く電子1個が渡せる運動量の上限: alpha が止まって見える系での電子の運動量の2倍（alpha を無限に重いとみなす）
    va = p_a / 6.64e-27 / 3e8
    near(va, 0.05, 1); near(b, 0.6, 1)
    vr = (b + va) / (1 + b * va)
    kick = 2 * 9.11e-31 * 3e8 * vr / math.sqrt(1 - vr * vr) / p_a
    assert 240 < 1 / kick < 260 and math.degrees(kick) < 0.25
    # 積み重ねの多めの見積もり。金の原子の並び（間隔 n^{-1/3}）と、殻ごとの電子の速さ（水素型、遮蔽なし、速さ Z*c*alpha/n）
    atoms = 0.4e-6 * (19300 / (196.97 * 1.66054e-27)) ** (1 / 3)
    near(atoms, 1600, 2)
    assert 2900 < 2 * atoms < 3300 and 13.5 < math.sqrt(3000) * 0.25 < 14
    va, p_alpha, tot = 0.05, 7294.3 * 0.05, 2 * atoms * 0.25**2
    for shell, num in ((2, 8), (3, 18), (4, 32), (5, 18), (6, 1)):
        ve = 79 / 137.036 / shell
        pe = (ve + va) / math.sqrt(1 - (ve + va) ** 2)          # 相対速度での運動量（mc 単位）。渡る運動量は高々この2倍
        one = math.degrees(2 * pe / p_alpha)
        assert one < 0.25
        tot += num * atoms * one**2
    assert 20 < math.sqrt(tot) < 30, math.sqrt(tot)
    # C2 (2): 弱い抵抗を入れた運動方程式の数値解で、dv/dt が f/m に近い
    f = 1e-4
    rhs = lambda t, z: [z[2], z[3],
                        -z[0] / math.hypot(z[0], z[1]) ** 3 - f * z[2] / math.hypot(z[2], z[3]),
                        -z[1] / math.hypot(z[0], z[1]) ** 3 - f * z[3] / math.hypot(z[2], z[3])]
    sol = solve_ivp(lambda t, z: [*rhs(t, z[:4]), f * math.hypot(z[2], z[3])], (0, 400), [1, 0, 0, 1, 0],
                    rtol=1e-11, atol=1e-13, dense_output=True)
    y = sol.y[:, -1]
    dv = math.hypot(y[2], y[3]) - 1
    assert dv > 0 and abs(dv / (f * 400) - 1) < 0.02
    # 収支 dK : dU : 熱 = 1 : -2 : 1 と、半径の減る速さ 2 f r^2（GM=m=1、v=1/sqrt(r)）
    dK, dU = (math.hypot(y[2], y[3]) ** 2 - 1) / 2, 1 - 1 / math.hypot(y[0], y[1])
    assert abs(dU / dK + 2) < 0.02 and abs(y[4] / dK - 1) < 0.02 and abs(dK + dU + y[4]) < 1e-8
    ra = lambda t0: np.mean(np.hypot(*sol.sol(np.linspace(t0, t0 + 2 * pi, 2001)[:-1])[:2]))
    rate, rm = (ra(380) - ra(0)) / 380, (ra(380) + ra(0)) / 2
    assert abs(rate / (-2 * f * rm**1.5) - 1) < 0.02                 # r' = -2 f r^2 v = -2 f r^{3/2}
    # C2 (3)-(5)
    Mreq = 5 * 1.0e22 * 3.0e12 / (3 * GN)
    near(Mreq, 7.5e44, 2)
    lum = 800 * 1e9 * 2.0e30
    near(lum, 1.6e42, 2); near(Mreq / lum, 470, 2); near(Mreq / lum / 2, 230, 2)
    # 等しくない質量では、単純な2乗平均では 2K にならない
    assert 10 * 1 + 1 * 4 == 14 and 11 * (1 + 4) / 2 == 27.5
    near(1.0e22 / 1.0e6 / (365.25 * 86400), 3e8, 1)
    hard_wall()
    # D1: 2通りの B2 の式の一致（u=e^{-r^2}-0.5 e^{-(r-1.5)^2} と u=1/r^12-1/r^6、k_BT=1）
    u1 = lambda x: math.exp(-x * x) - 0.5 * math.exp(-(x - 1.5) ** 2)
    d1 = lambda x: -2 * x * math.exp(-x * x) + (x - 1.5) * math.exp(-(x - 1.5) ** 2)
    u2 = lambda x: x**-12 - x**-6
    d2 = lambda x: -12 * x**-13 + 6 * x**-7
    for uu, dd, lo in ((u1, d1, 0.0), (u2, d2, 0.3)):
        A = -2 * pi / 3 * (quad(lambda x: x**3 * dd(x) * math.exp(-uu(x)), lo, 3, limit=400)[0]
                           + quad(lambda x: x**3 * dd(x) * math.exp(-uu(x)), 3, np.inf, limit=400)[0])
        B = -2 * pi * (quad(lambda x: (math.exp(-uu(x)) - 1) * x * x, lo, 3, limit=400)[0]
                       + quad(lambda x: (math.exp(-uu(x)) - 1) * x * x, 3, np.inf, limit=400)[0])
        if lo > 0:
            B += 2 * pi * lo**3 / 3                                    # r<lo では e^{-u} は 1e-300 以下
        assert abs(A - B) < 1e-6 * max(1, abs(A)), (A, B)
    near(1.5 * 1.0e5, 1.5e5, 2)


if __name__ == "__main__":
    for fn in (work, potential, energy, momentum, symmetry, twobody, collision, virial, ex_ab, ex_cd):
        fn()
        print("ok", fn.__name__)
    print("python", platform.python_version(), "numpy", np.__version__, "scipy", scipy.__version__, "sympy", sp.__version__)
