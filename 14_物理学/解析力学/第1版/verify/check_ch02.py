"""第2章「ラグランジュ形式」の本文と解答の数値・恒等式・反例を assert で確かめる。

使い方: python verify/check_ch02.py   （不一致なら非0で終了。乱数は使わない）
"""
import platform

import numpy as np
import scipy
import sympy as sp
from scipy.integrate import quad, solve_ivp

G = 9.8
pi = np.pi
t = sp.Symbol("t", real=True)


def near(a, b, tol, what):
    assert abs(a - b) <= tol, f"{what}: {a} != {b} (許容 {tol})"


def zero(e, what):
    assert sp.simplify(sp.expand_trig(sp.expand(e))) == 0, f"{what}: {sp.simplify(e)}"


def EL(L, q):
    """L を q_i(t) と q_i'(t) の式で与え、d/dt(dL/dq') - dL/dq を返す"""
    out = []
    for x in q:
        v = sp.Dummy("v")
        dv = L.subs(x.diff(t), v).diff(v).subs(v, x.diff(t))
        s = sp.Dummy("s")
        hold = sp.Dummy("h")
        dq = L.subs(x.diff(t), hold).subs(x, s).diff(s).subs(s, x).subs(hold, x.diff(t))
        out.append(dv.diff(t) - dq)
    return out


def sq(R):
    return sum(c.diff(t) ** 2 for c in R)


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def theorem_lagrange():
    # (1) の恒等式 m r''.dR/dq = E[K] を、時刻を含む2自由度の一般的な R で
    q1, q2 = [sp.Function(n)(t) for n in ("q1", "q2")]
    m = sp.Symbol("m", positive=True)
    R = [q1 * sp.cos(q2 + t**2), q1 * sp.sin(q2 + t**2) + t * q2, sp.exp(q1) * t + q1 * q2]
    K = m / 2 * sq(R)
    for x, e in zip((q1, q2), EL(K, (q1, q2))):
        assert sp.simplify(sp.expand(m * dot([c.diff(t, 2) for c in R], [c.diff(x) for c in R]) - e)) == 0, "定理(1)"
    # 振り子
    m, l, g = sp.symbols("m ell g", positive=True)
    th = sp.Function("th")(t)
    R = [l * sp.sin(th), -l * sp.cos(th)]
    e = EL(m / 2 * sq(R) - m * g * R[1], [th])[0]
    zero(e - (m * l**2 * th.diff(t, 2) + m * g * l * sp.sin(th)), "振り子")
    # つり合いのてこ: 左右 a1, a2 の所の重力の仮想仕事（delta theta = 0 での係数）
    m1, m2, a1, a2 = sp.symbols("m1 m2 a1 a2", positive=True)
    d = sp.Symbol("d")
    r1, r2 = [-a1 * sp.cos(d), -a1 * sp.sin(d)], [a2 * sp.cos(d), a2 * sp.sin(d)]
    zero((-m1 * g * r1[1] - m2 * g * r2[1]).diff(d).subs(d, 0) - (m1 * g * a1 - m2 * g * a2), "てこ")


def bead():
    m, Om = sp.symbols("m Omega", positive=True)
    r = sp.Function("r")(t)
    R = [r * sp.cos(Om * t), r * sp.sin(Om * t)]
    e = EL(m / 2 * sq(R), [r])[0]
    zero(e - m * (r.diff(t, 2) - Om**2 * r), "回される針金")
    er, ep = [sp.cos(Om * t), sp.sin(Om * t)], [-sp.sin(Om * t), sp.cos(Om * t)]
    acc = [c.diff(t, 2) for c in R]
    zero(dot(acc, ep) - 2 * Om * r.diff(t), "押す力")
    zero(dot(acc, er) - (r.diff(t, 2) - Om**2 * r), "動径")
    C = [2 * m * Om * r.diff(t) * c for c in ep]
    zero(dot(C, [c.diff(t) for c in R]) - 2 * m * Om**2 * r * r.diff(t), "実際の仕事率")
    zero((m / 2 * sq(R)).diff(t).subs(r.diff(t, 2), Om**2 * r) - 2 * m * Om**2 * r * r.diff(t), "K の増加")
    # 静かに放した後（r'^2 = Om^2 (r^2 - r0^2)）の仕事と K の増加
    R1, R0 = sp.symbols("R1 R0", positive=True)
    kin = m / 2 * (Om**2 * (R1**2 - R0**2) + Om**2 * R1**2)
    zero(sp.integrate(2 * m * Om**2 * R1, (R1, R0, R1)) - m * Om**2 * (R1**2 - R0**2), "針金の仕事")
    zero(kin - m / 2 * Om**2 * R0**2 - m * Om**2 * (R1**2 - R0**2), "仕事 = K の増加")
    Om, r0, m = 5.0, 0.10, 0.020
    T = np.arccosh(10) / Om
    near(T, 0.60, 0.005, "着く時刻")
    v = Om * r0 * np.sinh(Om * T)
    near(v, Om * np.sqrt(1 - 0.01), 1e-12, "速さの式")
    near(v, 5.0, 0.05, "速さ")
    near(2 * m * Om * v, 1.0, 0.01, "押す力の値")
    near(2 * m * Om * v / (m * G), 5, 0.1, "重さとの比")


def train():
    m, a0 = sp.symbols("m a0", positive=True)
    x = sp.Function("x")(t)
    zero(EL(m / 2 * (x.diff(t) + a0 * t) ** 2, [x])[0] - m * (x.diff(t, 2) + a0), "電車")


def freedom():
    # 点変換: 極座標（回転する）で E' = J^T E
    s1, s2 = [sp.Function(n)(t) for n in ("s1", "s2")]
    x, y = [sp.Function(n)(t) for n in ("x", "y")]
    m, k = sp.symbols("m k", positive=True)
    L = m / 2 * (x.diff(t) ** 2 + y.diff(t) ** 2) - k * x**2 * y + t * x * y.diff(t)
    E = EL(L, (x, y))
    psi = {x: s1 * sp.cos(s2 + t), y: s1 * sp.sin(s2 + t)}
    Lp = L.subs(psi).doit()
    Ep = EL(Lp, (s1, s2))
    for s, e in zip((s1, s2), Ep):
        rhs = sum(psi[c].diff(s) * E[i].subs(psi).doit() for i, c in enumerate((x, y)))
        assert sp.simplify(sp.expand(e - rhs)) == 0, "共変性"
    # 反例 q = s^2
    g = sp.Symbol("g", positive=True)
    q, s = sp.Function("q")(t), sp.Function("s")(t)
    L = m / 2 * q.diff(t) ** 2 - m * g * q
    e = EL(L.subs(q, s**2).doit(), [s])[0]
    zero(e - 2 * s * (2 * m * s * s.diff(t, 2) + 2 * m * s.diff(t) ** 2 + m * g), "q=s^2")
    # 全微分
    F = sp.sin(x * y) * t**2 + x**3 * sp.exp(-t) + y * t
    for e in EL(F.diff(t), (x, y)):
        zero(e, "全微分")
    # 反例: 速度の1次式
    kap = sp.Symbol("kappa")
    e = EL(kap / 2 * (x * y.diff(t) - y * x.diff(t)), (x, y))
    zero(e[0] + kap * y.diff(t), "L0 x")
    zero(e[1] - kap * x.diff(t), "L0 y")


def spherical():
    m, l, g, J = sp.symbols("m ell g J", positive=True)
    th, ph = sp.Function("th")(t), sp.Function("ph")(t)
    R = [l * sp.sin(th) * sp.cos(ph), l * sp.sin(th) * sp.sin(ph), -l * sp.cos(th)]
    L = m / 2 * l**2 * (th.diff(t) ** 2 + sp.sin(th) ** 2 * ph.diff(t) ** 2) + m * g * l * sp.cos(th)
    zero(m / 2 * sq(R) - m * g * R[2] - L, "球面振り子の L")
    e = EL(L, (th, ph))[0]
    zero(e / (m * l**2) - (th.diff(t, 2) - sp.sin(th) * sp.cos(th) * ph.diff(t) ** 2 + g / l * sp.sin(th)), "theta の式")
    u = sp.Symbol("u")
    W = J**2 / (2 * m * l**2 * sp.sin(u) ** 2) - m * g * l * sp.cos(u)
    rhs = sp.sin(u) * sp.cos(u) * (J / (m * l**2 * sp.sin(u) ** 2)) ** 2 - g / l * sp.sin(u)
    zero(rhs + W.diff(u) / (m * l**2), "有効な位置エネルギー")
    nu = np.sqrt(G / np.cos(pi / 6))
    near(nu, 3.36, 0.005, "円錐振り子の角速度")
    near(2 * pi / nu, 1.9, 0.05, "円錐振り子の周期")
    near(2 * pi / np.sqrt(G), 2.0, 0.01, "小さい振れ")
    # 図「谷」: theta0 = 30度が谷底になる J_z の係数、往復の両端
    cf = np.sin(pi / 6) ** 4 / np.cos(pi / 6) / 2
    near(cf, 0.036084, 1e-6, "谷の係数")
    val = lambda deg: cf / np.sin(np.deg2rad(deg)) ** 2 - np.cos(np.deg2rad(deg))
    near(val(30), -0.7217, 1e-4, "谷底")
    assert min(val(d) for d in np.linspace(5, 90, 1701)) >= val(30) - 1e-12
    near(val(19.55), -0.62, 1e-3, "往復の左端")
    near(val(46.48), -0.62, 1e-3, "往復の右端")
    # C2(2) の張力: 支点を向く力 S が、つり合う円運動の S = mg/cos(theta0) になる
    acc = [c.diff(t, 2) for c in R]
    a_r = dot(acc, [c / l for c in R])
    al, nn = sp.symbols("alpha n", positive=True)
    a_r = a_r.subs({th: al, ph: nn * t}).doit()
    ten = m * (-a_r) + m * g * sp.cos(al)  # -S + mg cos = m a_r
    zero(ten.subs(nn, sp.sqrt(g / (l * sp.cos(al)))) - m * g / sp.cos(al), "C2 張力")
    # C2: W''、ずれ
    Wd = (W / (m * l**2)).diff(u, 2).subs(J, m * l**2 * sp.sin(u) ** 2 * sp.sqrt(g / (l * sp.cos(u))))
    zero(Wd - g / (l * sp.cos(u)) * (1 + 3 * sp.cos(u) ** 2), "C2 W''")
    adv = 2 * sp.pi / sp.sqrt(1 + 3 * sp.cos(u) ** 2)
    zero(sp.series(adv, u, 0, 4).removeO() - sp.pi * (1 + sp.Rational(3, 8) * u**2), "C2 進む角")
    # C2(3) を元の方程式で: theta0 = 0.8, J を固定してずらす
    th0, ell = 0.8, 1.0
    J0 = np.sin(th0) ** 2 * np.sqrt(G / np.cos(th0))
    f = lambda s, z: [z[1], np.cos(z[0]) * J0**2 / np.sin(z[0]) ** 3 - G * np.sin(z[0])]
    ev = lambda s, z: z[1]
    ev.direction = -1
    sol = solve_ivp(f, (0, 20), [th0 + 1e-3, 0], events=ev, rtol=1e-11, atol=1e-13)
    te = sol.t_events[0]
    te = te[te > 0.1]
    w = 2 * pi / np.diff(te).mean()
    near(w, np.sqrt(G / np.cos(th0)) * np.sqrt(1 + 3 * np.cos(th0) ** 2), 1e-4, "C2 数値")
    # C2(6)
    assert all(-J0**2 * np.cos(a) / np.sin(a) ** 3 - G * np.sin(a) < 0 for a in np.linspace(0.01, pi / 2, 200))


def double_pendulum():
    m1, m2, l1, l2, g = sp.symbols("m1 m2 l1 l2 g", positive=True)
    a, b = sp.Function("a")(t), sp.Function("b")(t)
    R1 = [l1 * sp.sin(a), -l1 * sp.cos(a)]
    R2 = [R1[0] + l2 * sp.sin(b), R1[1] - l2 * sp.cos(b)]
    K = m1 / 2 * sq(R1) + m2 / 2 * sq(R2)
    U = m1 * g * R1[1] + m2 * g * R2[1]
    ad, bd = a.diff(t), b.diff(t)
    zero(K - ((m1 + m2) * l1**2 * ad**2 / 2 + m2 * l2**2 * bd**2 / 2 + m2 * l1 * l2 * ad * bd * sp.cos(a - b)), "K")
    zero(U + (m1 + m2) * g * l1 * sp.cos(a) + m2 * g * l2 * sp.cos(b), "U")
    e = EL(K - U, (a, b))
    D = a - b
    zero(e[0] - ((m1 + m2) * l1**2 * a.diff(t, 2) + m2 * l1 * l2 * (b.diff(t, 2) * sp.cos(D) + bd**2 * sp.sin(D))
                 + (m1 + m2) * g * l1 * sp.sin(a)), "二重振り子1")
    zero(e[1] - (m2 * l2**2 * b.diff(t, 2) + m2 * l1 * l2 * (a.diff(t, 2) * sp.cos(D) - ad**2 * sp.sin(D))
                 + m2 * g * l2 * sp.sin(b)), "二重振り子2")
    # 支点のまわりの全体の角運動量 = p1 + p2（p1 だけではない）
    ang = sum(mm * (R[0] * R[1].diff(t) - R[1] * R[0].diff(t)) for mm, R in ((m1, R1), (m2, R2)))
    w1, w2 = sp.symbols("w1 w2")
    Kw = K.subs({ad: w1, bd: w2})
    p1, p2 = [Kw.diff(w).subs({w1: ad, w2: bd}) for w in (w1, w2)]
    zero(ang - p1 - p2, "全角運動量")
    w = np.sqrt((2 + np.array([-1, 1]) * np.sqrt(2)) * G)
    near(2 * pi / w[0], 2.6, 0.05, "周期1")
    near(2 * pi / w[1], 1.1, 0.05, "周期2")
    # C1
    from scipy.linalg import eigh
    for mu in (0.01, 0.3, 1.0, 50.0):
        M = np.array([[1 + mu, mu], [mu, mu]])
        lam, V = eigh(np.diag([1 + mu, mu]), M)
        s = np.sqrt(mu / (1 + mu))
        near(lam[0], 1 / (1 + s), 1e-10, "C1 遅い")
        near(lam[1], 1 / (1 - s), 1e-8 * lam[1], "C1 速い")
        near(V[1, 0] / V[0, 0], 1 / s, 1e-8 / s, "形+")
        near(V[1, 1] / V[0, 1], -1 / s, 1e-8 / s, "形-")
    mu = 1e4
    s = np.sqrt(mu / (1 + mu))
    near(1 / (1 - s) / (2 * mu), 1, 1e-3, "C1 極限")
    s = np.sqrt(0.01 / 1.01)
    wp, wm = np.sqrt(G / (1 + s)), np.sqrt(G / (1 - s))
    near(s, 0.0995, 5e-5, "s")
    near(wp, 2.985, 1e-3, "omega+")
    near(wm, 3.299, 1e-3, "omega-")
    near(wm - wp, 0.313, 1e-3, "差")
    near(pi / (wm - wp), 10, 0.1, "移る時間")
    # theta2 そのものの山は、振れ幅が最大になる時刻の前後にある
    lin = lambda x: (np.cos(wp * x) - np.cos(wm * x)) / (2 * s)
    peak = lambda lo, hi: (lambda x: x[np.argmax(np.abs(lin(x)))])(np.linspace(lo, hi, 10001))
    near(peak(9.0, 10.0), 9.5, 0.05, "前の山")
    near(peak(10.0, 11.0), 10.5, 0.05, "後の山")
    assert abs(lin(pi / (wm - wp))) < 1.0, "振れ幅が最大の時刻では theta2 は小さい"
    # 近似しない方程式（mu = 0.010、l = 1 m、A = 1度）との差

    def full(x, y):
        a_, b_, u_, v_ = y
        c_, s_, mu_ = np.cos(a_ - b_), np.sin(a_ - b_), 0.01
        M_ = [[1 + mu_, mu_ * c_], [mu_ * c_, mu_]]
        rhs = [-mu_ * s_ * v_**2 - (1 + mu_) * G * np.sin(a_), mu_ * s_ * u_**2 - mu_ * G * np.sin(b_)]
        return [u_, v_, *np.linalg.solve(M_, rhs)]
    A1, x = np.deg2rad(1.0), np.linspace(0, 10, 5001)
    y2 = solve_ivp(full, (0, 10), [A1, 0, 0, 0], t_eval=x, method="DOP853", rtol=1e-10, atol=1e-12).y[1]
    near(np.abs(y2 - A1 * lin(x)).max() / np.abs(A1 * lin(x)).max(), 0.023, 0.001, "C1 近似の誤差")
    tt = np.linspace(0, 20, 200001)
    th2 = np.abs(np.cos(wp * tt) - np.cos(wm * tt)) / (2 * s)
    near(th2.max(), 1 / np.sqrt(0.01), 0.1, "振れ幅の比")


def charged():
    m, qe = sp.symbols("m q_e", positive=True)
    X = [sp.Function(n)(t) for n in "xyz"]
    c = sp.symbols("cx cy cz")
    phi = c[0] * c[1] ** 2 * sp.cos(t) + sp.sin(c[2])
    A = [c[1] * c[2] * t, sp.exp(c[0]) * c[2] ** 2, c[0] ** 2 * c[1] * sp.sin(t)]
    E = [-phi.diff(c[i]) - A[i].diff(t) for i in range(3)]
    curl = lambda V: [V[2].diff(c[1]) - V[1].diff(c[2]), V[0].diff(c[2]) - V[2].diff(c[0]), V[1].diff(c[0]) - V[0].diff(c[1])]
    B = curl(A)
    on = dict(zip(c, X))
    v = [x.diff(t) for x in X]
    L = m / 2 * dot(v, v) - qe * phi.subs(on) + qe * dot(v, [a.subs(on) for a in A])
    E1, B1 = [e.subs(on) for e in E], [b.subs(on) for b in B]
    F = [E1[0] + v[1] * B1[2] - v[2] * B1[1], E1[1] + v[2] * B1[0] - v[0] * B1[2], E1[2] + v[0] * B1[1] - v[1] * B1[0]]
    for i, e in enumerate(EL(L, X)):
        zero(e - (m * X[i].diff(t, 2) - qe * F[i]), "ローレンツ力")
    # ゲージ変換
    chi = c[0] ** 2 * c[2] * t + sp.sin(c[1] * t)
    phi2, A2 = phi - chi.diff(t), [A[i] + chi.diff(c[i]) for i in range(3)]
    for i in range(3):
        zero(-phi2.diff(c[i]) - A2[i].diff(t) - E[i], "E 不変")
        zero(curl(A2)[i] - B[i], "B 不変")
    L2 = m / 2 * dot(v, v) - qe * phi2.subs(on) + qe * dot(v, [a.subs(on) for a in A2])
    zero(L2 - L - qe * chi.subs(on).diff(t), "L の変化")
    # 磁場が湧き出す場合の流量
    near(quad(lambda th: 2 * pi * np.sin(th), 0, pi)[0], 4 * pi, 1e-9, "球面を貫く量")
    # 数値
    me, e = 9.11e-31, 1.60e-19
    near(me * 1.0e7 / (e * 5e-5), 1.1, 0.05, "電子の半径")
    near(2 * pi * me / (e * 5e-5), 7.2e-7, 0.05e-7, "電子の周期")
    near(e * 1.0e7 * 5e-5, 8e-17, 0.05e-17, "電子が受ける磁場の力")
    near(me * G, 9e-30, 0.1e-30, "電子の重さ")
    mp = 1.67e-27
    near(mp * 1e6 / (e * 0.5), 2.1e-2, 0.05e-2, "陽子の半径")
    near(2 * pi * mp / (e * 0.5), 1.3e-7, 0.05e-7, "陽子の周期")
    # 相対論の展開
    V, cc = sp.symbols("V c", positive=True)
    ser = sp.series(-m * cc**2 * sp.sqrt(1 - V**2 / cc**2), V, 0, 6).removeO()
    zero(ser - (-m * cc**2 + m * V**2 / 2 + m * V**4 / (8 * cc**2)), "相対論の L")
    Lr = -m * cc**2 * sp.sqrt(1 - V**2 / cc**2)
    zero(Lr.diff(V) - m * V / sp.sqrt(1 - V**2 / cc**2), "相対論の p")
    zero(V * Lr.diff(V) - Lr - m * cc**2 / sp.sqrt(1 - V**2 / cc**2), "相対論の h")
    assert sp.simplify((V * Lr.diff(V) - 2 * Lr).diff(V)) != 0, "K と L の差は定数でない"


def foucault():
    m = sp.Symbol("m", positive=True)
    Om = sp.symbols("O1:4", real=True)
    X = [sp.Function(n)(t) for n in "xyz"]
    c = sp.symbols("cx cy cz")
    U = c[0] ** 2 * c[1] + c[2] ** 3
    cross = lambda a, b: [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
    v = [x.diff(t) for x in X]
    on = dict(zip(c, X))
    w = [p + q for p, q in zip(v, cross(Om, X))]
    L = m / 2 * dot(w, w) - U.subs(on)
    cor, cen = cross(Om, v), cross(Om, cross(Om, X))
    for i, e in enumerate(EL(L, X)):
        zero(e - (m * X[i].diff(t, 2) + U.diff(c[i]).subs(on) + 2 * m * cor[i] + m * cen[i]), "回る座標系")
    # 軸を z とした Omega x r、地面の座標での第3項の成分
    O_, la = sp.symbols("Omega lambda", positive=True)
    for p, q in zip(cross([0, 0, O_], X), [-O_ * X[1], O_ * X[0], 0]):
        zero(p - q, "Omega x r")
    third = dot(v, cross([0, O_ * sp.cos(la), O_ * sp.sin(la)], X))
    zero(third - O_ * sp.sin(la) * (X[0] * v[1] - X[1] * v[0]) - O_ * sp.cos(la) * (X[2] * v[0] - X[0] * v[2]), "第3項")
    fc = [-2 * q for q in cross([0, O_ * sp.cos(la), O_ * sp.sin(la)], v)]
    zero(fc[0].subs(v[2], 0) - 2 * O_ * sp.sin(la) * v[1], "コリオリ力 x")
    zero(fc[1].subs(v[2], 0) + 2 * O_ * sp.sin(la) * v[0], "コリオリ力 y")
    # 命題（フーコー振り子）
    O, om = sp.symbols("O omega", positive=True)
    wf = sp.Function("w")(t)
    z = sp.exp(-sp.I * O * t) * wf
    zero((z.diff(t, 2) + 2 * sp.I * O * z.diff(t) + om**2 * z) * sp.exp(sp.I * O * t) - (wf.diff(t, 2) + (om**2 + O**2) * wf), "zeta")
    x, y = X[:2]
    Lf = m / 2 * (v[0] ** 2 + v[1] ** 2) + m * O * (x * v[1] - y * v[0]) - m / 2 * om**2 * (x**2 + y**2)
    e = EL(Lf, (x, y))
    zero(e[0] / m - (x.diff(t, 2) - 2 * O * v[1] + om**2 * x), "x の式")
    zero(e[1] / m - (y.diff(t, 2) + 2 * O * v[0] + om**2 * y), "y の式")
    # 数値
    O0 = 2 * pi / 86164
    near(O0, 7.29e-5, 0.005e-5, "自転")
    lat = np.deg2rad(48.85)
    Oz, w0 = O0 * np.sin(lat), np.sqrt(G / 67)
    near(Oz, 5.49e-5, 0.005e-5, "Omega_z")
    near(np.rad2deg(Oz) * 3600, 11.3, 0.05, "1時間の角")
    near(2 * pi / Oz / 3600, 32, 0.5, "1周")
    T = 2 * pi / w0
    near(w0, 0.382, 0.0005, "omega")
    near(T, 16.4, 0.05, "1往復")
    near(np.rad2deg(Oz) * T, 0.052, 0.0005, "1往復の角")
    near(3.0 * Oz * T * 1e3, 2.7, 0.05, "ずれ mm")
    near(3.0 * Oz / w0 * 1e3, 0.43, 0.005, "短いほうの半径 mm")
    near(2.3e-3 / (Oz * T), 2.5, 0.06, "2.3 mm にあたる距離 m")
    near(3 / 8 * (3.0 / 67) ** 2, 0.00075, 0.000005, "楕円による向きの変化の割合")
    near((86400 - 86164) / 60, 4, 0.1, "太陽日との差（分）")
    near(360 / 365.25, 1, 0.02, "1日の公転の角")
    near(O0**2 / w0**2, 4e-8, 0.5e-8, "Omega^2/omega^2")
    near(np.rad2deg(O0 * np.sin(np.deg2rad(35.7))) * 3600, 8.8, 0.05, "東京")
    near(O0 * 6.4e6 * np.cos(lat) * 3.6, 1100, 60, "地面の速さ km/h")
    near(O0**2 * 6.4e6 / G, 0.0035, 0.0001, "遠心力の割合")
    near(67 / 6.4e6, 1e-5, 0.1e-5, "l/R")
    # D1 の見積もり
    w2 = np.sqrt(G / 2)
    near(0.01 * Oz * 8 * 67**2 / (3 * 3.0 * w0) * 1e3, 5.7, 0.05, "b 67 m")
    b2 = 0.01 * Oz * 8 * 2**2 / (3 * 0.2 * w2)
    near(b2 * 1e3, 0.013, 0.0005, "b 2 m")
    near(b2 * w2 * 1e3, 0.03, 0.002, "初速 mm/s")
    near(0.20 * Oz / w2 * 1e3, 0.005, 0.0001, "静かに放した楕円 mm")
    near(0.20 * Oz / w2 / b2, 0.4, 0.03, "上限に対する割合")
    near(2 * b2 / (0.2 * w2 * 3600), 2e-8, 0.4e-8, "非対称")
    # D1 の平均: H1/m = (r.v)^2/(2 l^2) + g rho^4/(8 l^3) (x = a cos, y = b sin)。符号: L の補正は -H1
    a, b, l, g, s, I, j = sp.symbols("a b ell g s I j", positive=True)
    w = sp.sqrt(g / l)
    xx, yy = a * sp.cos(s), b * sp.sin(s)
    rv = w * (xx * xx.diff(s) + yy * yy.diff(s))
    # 運動量で書くと運動エネルギーの補正は -(r.p)^2/(2 m l^2) になる
    H1 = -rv**2 / (2 * l**2) + g * (xx**2 + yy**2) ** 2 / (8 * l**3)
    av = sp.simplify(sp.integrate(sp.expand(H1), (s, 0, 2 * sp.pi)) / (2 * sp.pi))
    form = w**2 / l**2 * (sp.Rational(3, 16) * j**2 + I**2 * sp.Rational(-1, 64))
    zero(av - form.subs({j: a * b, I: a**2 + b**2}), "平均したエネルギー")
    zero((form.diff(j) / w).subs(j, a * b) - sp.Rational(3, 8) * a * b / l**2 * w, "向きの変わる速さ")


def exercises():
    m, M, l, g, a, Om = sp.symbols("m M ell g a Omega", positive=True)
    th, x = sp.Function("th")(t), sp.Function("x")(t)
    # A2
    M1, M2, Q, S = sp.symbols("M1 M2 Q S", positive=True)
    so = sp.solve([M1 * Q - (M1 * g - S), M2 * Q - (S - M2 * g)], [Q, S])
    zero(so[Q] - (M1 - M2) / (M1 + M2) * g, "A2 加速度")
    zero(so[S] - 2 * M1 * M2 / (M1 + M2) * g, "A2 張力")
    m1, m2 = 0.52, 0.48
    near((m1 - m2) / (m1 + m2) * G, 0.392, 1e-9, "A2 加速度の値")
    near(np.sqrt(2 / ((m1 - m2) / (m1 + m2) * G)), 2.3, 0.05, "A2")
    # A3
    k, l0, w = sp.symbols("k l0 w", positive=True)
    r = k * l0 / (k - m * w**2)
    zero(m * r * w**2 - k * (r - l0), "A3")
    # B1
    R = [a * sp.sin(th) * sp.cos(Om * t), a * sp.sin(th) * sp.sin(Om * t), -a * sp.cos(th)]
    L = m / 2 * sq(R) - m * g * R[2]
    zero(L - (m * a**2 / 2 * (th.diff(t) ** 2 + Om**2 * sp.sin(th) ** 2) + m * g * a * sp.cos(th)), "B1 L")
    zero(EL(L, [th])[0] / (m * a**2) - (th.diff(t, 2) - sp.sin(th) * (Om**2 * sp.cos(th) - g / a)), "B1 式")
    u = sp.Symbol("u")
    W = -Om**2 * sp.sin(u) ** 2 / 2 - g / a * sp.cos(u)
    zero(W.diff(u, 2).subs(g, a * Om**2 * sp.cos(u)) - Om**2 * sp.sin(u) ** 2, "B1 W''")
    Oc = np.sqrt(G / 0.10)
    near(Oc, 9.9, 0.05, "Omega_c")
    near(Oc / (2 * pi), 1.6, 0.05, "回転数")
    near(G / (0.10 * 14**2), 0.50, 1e-12, "cos theta0")
    near(14 * np.sqrt(1 - (Oc / 14) ** 4), 14 * np.sin(pi / 3), 1e-9, "B1 角振動数")
    near(2 * pi / (14 * np.sin(pi / 3)), 0.52, 0.005, "B1 周期")
    # B2
    R = [x + l * sp.sin(th), -l * sp.cos(th)]
    L = M / 2 * x.diff(t) ** 2 + m / 2 * sq(R) - m * g * R[1]
    e = EL(L, (x, th))
    P = (M + m) * x.diff(t) + m * l * th.diff(t) * sp.cos(th)
    zero(e[0] - P.diff(t), "B2 P")
    zero(e[1] - m * l * (x.diff(t, 2) * sp.cos(th) + l * th.diff(t, 2) + g * sp.sin(th)), "B2 theta")
    # 小さい振動: L の2次の部分の質量行列と剛性行列から
    M2_ = sp.Matrix([[M + m, m * l], [m * l, m * l**2]])
    K2_ = sp.Matrix([[0, 0], [0, m * g * l]])
    vx, vt, tt0 = sp.symbols("vx vt tt0")
    Lq = L.subs({x.diff(t): vx, th.diff(t): vt}).subs(th, tt0)
    zero(sp.Matrix([[Lq.diff(p, q).subs(tt0, 0) for q in (vx, vt)] for p in (vx, vt)])[0, 1] - M2_[0, 1], "B2 M12")
    zero(-Lq.diff(tt0, 2).subs({tt0: 0, vx: 0, vt: 0}) - K2_[1, 1], "B2 K")
    lam = sp.Symbol("lam")
    assert {sp.simplify(z) for z in sp.solve((K2_ - lam * M2_).det(), lam)} == {0, sp.simplify((1 + m / M) * g / l)}, "B2 角振動数"
    near(2 * pi / np.sqrt(1.5 * G / 0.5), 1.2, 0.05, "B2 周期")
    near(np.sqrt(1.5 * G / 0.5), 5.4, 0.05, "B2 角振動数")
    near(np.sqrt(G / 0.5), 4.4, 0.05, "B2 固定")
    near(2 * pi / np.sqrt(G / 0.5), 1.4, 0.05, "B2 固定の周期")
    # B3
    ys = sp.Function("ys")(t)
    R = [l * sp.sin(th), ys - l * sp.cos(th)]
    L = m / 2 * sq(R) - m * g * R[1]
    F = m * l * ys.diff(t) * sp.cos(th)
    Lp = m * l**2 * th.diff(t) ** 2 / 2 + m * (g + ys.diff(t, 2)) * l * sp.cos(th)
    zero(L + F.diff(t) - Lp - (m / 2 * ys.diff(t) ** 2 - m * g * ys), "B3")
    near(np.sqrt(G / 0.010), 31, 0.5, "B3 nu")
    near(np.sqrt(G / 0.010) / (2 * pi), 5.0, 0.05, "B3 回数")
    # B4
    B, q, X, Y, rho, d = sp.symbols("B q X Y rho d", positive=True)
    wc = q * B / m
    xx, yy = X + rho * sp.cos(wc * t + d), Y - rho * sp.sin(wc * t + d)
    zero(m * xx.diff(t, 2) - q * B * yy.diff(t), "B4 x")
    zero(m * yy.diff(t) + q * B * xx - q * B * X, "B4 p_y'")
    zero(m * yy.diff(t) + q * B * xx / 2 - q * B * (X - xx / 2), "B4 p_y")
    # B5
    near(1.0e3 / 1.0e-2, 1.0e5, 1e-6, "B5 平均の速さ")
    E = sp.Symbol("E", positive=True)
    xx = E / B * t - E / (B * wc) * sp.sin(wc * t)
    yy = E / (B * wc) * (1 - sp.cos(wc * t))
    zero(xx.diff(t, 2) - wc * yy.diff(t), "B5 x")
    zero(yy.diff(t, 2) - q * E / m + wc * xx.diff(t), "B5 y")
    assert xx.subs(t, 0) == 0 and sp.simplify(xx.diff(t).subs(t, 0)) == 0 and yy.diff(t).subs(t, 0) == 0
    assert sp.simplify(sp.limit(yy, B, 0) - q * E * t**2 / (2 * m)) == 0 and sp.limit(xx, B, 0) == 0
    xi, y = sp.Function("xi")(t), sp.Function("y")(t)
    V = E / B
    Lf = lambda p: m / 2 * (p.diff(t) ** 2 + y.diff(t) ** 2) + q * B / 2 * (p * y.diff(t) - y * p.diff(t))
    rest = Lf(xi + V * t) + q * E * y - Lf(xi) - (m * V * xi + m * V**2 * t / 2 + q * B * V * t * y / 2).diff(t)
    zero(rest, "B5 点変換")
    # C3(5)
    y = sp.Function("y")(t)
    kap = sp.Symbol("kappa")
    for e in EL(kap * (x * y.diff(t) - y * x.diff(t)) / (x**2 + y**2), (x, y)):
        zero(e, "C3(5)")
    near(quad(lambda s: np.cos(s) * np.cos(s) + np.sin(s) * np.sin(s), 0, 2 * pi)[0], 2 * pi, 1e-9, "C3 一周")


if __name__ == "__main__":
    print("Python", platform.python_version(), "NumPy", np.__version__, "SciPy", scipy.__version__, "SymPy", sp.__version__)
    for f in (theorem_lagrange, bead, train, freedom, spherical, double_pendulum, charged, foucault, exercises):
        f()
        print("OK", f.__name__)
    print("すべて一致")
