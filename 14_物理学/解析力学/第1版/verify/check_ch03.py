"""第3章「拘束とラグランジュの未定乗数」の本文と解答の数値・恒等式・反例を assert で確かめる。

使い方: python verify/check_ch03.py   （不一致なら非0で終了。乱数は使わない）
"""
import platform

import numpy as np
import scipy
import sympy as sp
from scipy.integrate import quad, solve_ivp
from scipy.special import ellipk

G = 9.8
pi = np.pi
t = sp.Symbol("t", real=True)
m, g, l, b, al, a = sp.symbols("m g ell b alpha a", positive=True)


def near(x, y, tol, what):
    assert abs(x - y) <= tol, f"{what}: {x} != {y} (許容 {tol})"


def zero(e, what):
    r = sp.simplify(sp.expand_trig(sp.expand(e)))
    assert r == 0, f"{what}: {r}"


def EL(L, q):
    """L を q_i(t) と q_i'(t) の式で与え、d/dt(dL/dq') - dL/dq を返す"""
    out = []
    for x in q:
        v, s, hold = sp.Dummy("v"), sp.Dummy("s"), sp.Dummy("h")
        dv = L.subs(x.diff(t), v).diff(v).subs(v, x.diff(t))
        dq = L.subs(x.diff(t), hold).subs(x, s).diff(s).subs(s, x).subs(hold, x.diff(t))
        out.append(dv.diff(t) - dq)
    return out


def funcs(names):
    return [sp.Function(n)(t) for n in names.split()]


def multipliers(L, q, fs):
    """定理3.2(2) のとおりに、加速度と乗数を1次方程式から解く"""
    lam = sp.symbols(f"lam1:{len(fs) + 1}")
    acc = sp.symbols(f"acc1:{len(q) + 1}")
    sub = {x.diff(t, 2): s for x, s in zip(q, acc)}
    eqs = [(e - sum(k * f.diff(x) for k, f in zip(lam, fs))).subs(sub) for e, x in zip(EL(L, q), q)]
    eqs += [f.diff(t, 2).subs(sub) for f in fs]
    sol = sp.solve(eqs, list(acc) + list(lam), dict=True)
    assert len(sol) == 1, "乗数が1通りに決まらない"
    return [sp.simplify(sol[0][s]) for s in acc], [sp.simplify(sol[0][k]) for k in lam]


def pendulum_and_slope():
    r, th = funcs("r th")
    L = m / 2 * (r.diff(t) ** 2 + r**2 * th.diff(t) ** 2) + m * g * r * sp.cos(th)
    e = EL(L, [r, th])
    zero(e[0] - (m * r.diff(t, 2) - m * r * th.diff(t) ** 2 - m * g * sp.cos(th)), "3.1節 r の式")
    zero(e[1] - ((m * r**2 * th.diff(t)).diff(t) + m * g * r * sp.sin(th)), "3.1節 theta の式")
    acc, lam = multipliers(L, [r, th], [r - l])
    w = sp.Symbol("w")
    sub = lambda x: x.subs(r.diff(t), 0).subs(th.diff(t), w).subs(r, l)
    zero(sub(lam[0]) + m * g * sp.cos(th) + m * l * w**2, "振り子の乗数")
    zero(sub(acc[1]) + g / l * sp.sin(th), "振り子の方程式")
    # 直交座標で f = (x^2+z^2-l^2)/2 とすると lambda = -S/l
    x, z = funcs("x z")
    acc, lam = multipliers(m / 2 * (x.diff(t) ** 2 + z.diff(t) ** 2) - m * g * z, [x, z], [(x**2 + z**2 - l**2) / 2])
    th0 = sp.Symbol("theta")
    v = lam[0].subs({x.diff(t): l * w * sp.cos(th0), z.diff(t): l * w * sp.sin(th0)}).subs({x: l * sp.sin(th0), z: -l * sp.cos(th0)})
    zero(v + (m * g * sp.cos(th0) + m * l * w**2) / l, "乗数の読み方 lambda = -S/l")
    # 斜面（面に垂直な座標 y）
    x, y = funcs("x y")
    L = m / 2 * (x.diff(t) ** 2 + y.diff(t) ** 2) + m * g * x * sp.sin(al) - m * g * y * sp.cos(al)
    zero(multipliers(L, [x, y], [y])[1][0] - m * g * sp.cos(al), "斜面の乗数")
    near(2.0 * G * np.cos(pi / 6), 17, 0.05, "斜面 17 N")


def augmented_and_counterexamples():
    # 系3.3: 乗数を入れた作用の停留条件（被積分関数の1次の変化と、部分積分した形の差が全微分）
    x, z, lam, e1, e2, ze = funcs("x z lam e1 e2 ze")
    ep = sp.Symbol("epsilon")
    f = lambda p, q: (p**2 + q**2 - l**2) / 2
    LL = lambda p, q, k: m / 2 * (p.diff(t) ** 2 + q.diff(t) ** 2) - m * g * q + k * f(p, q)
    first = LL(x + ep * e1, z + ep * e2, lam + ep * ze).doit().diff(ep).subs(ep, 0).doit()
    E = EL(m / 2 * (x.diff(t) ** 2 + z.diff(t) ** 2) - m * g * z, [x, z])
    target = (-E[0] + lam * x) * e1 + (-E[1] + lam * z) * e2 + f(x, z) * ze
    zero(first - target - (m * x.diff(t) * e1 + m * z.diff(t) * e2).diff(t), "系3.3")
    # 反例3.4: 2乗した条件の勾配は円の上で0
    X, Z, th = sp.symbols("X Z theta")
    F = (X**2 + Z**2 - l**2) ** 2
    for s in (X, Z):
        zero(F.diff(s).subs({X: l * sp.sin(th), Z: -l * sp.cos(th)}), "2乗した条件")
    # 3本の脚
    d, N1, h, be = sp.symbols("d N1 h beta")
    A = sp.Matrix([[c.diff(h), c.diff(be)] for c in (h - d * be, h, h + d * be)])
    assert A.rank() == 2 and A.rows == 3
    k = sp.Matrix([N1, m * g - 2 * N1, N1])
    assert sp.simplify(A.T * k - sp.Matrix([m * g, 0])) == sp.zeros(2, 1)
    near(100 / 3, 33, 0.5, "脚 33 N")


def rope_and_sphere():
    mg = 60 * G
    S = lambda th: mg * (3 * np.cos(th) - 2 * np.cos(pi / 3))
    near(mg, 588, 1e-9, "縄 mg")
    near(S(pi / 3), 294, 1e-9, "縄 放した直後")
    near(S(0), 1176, 1e-9, "縄 最も低い点")
    c = (1000 / 588 + 1) / 3
    near(c, 0.900, 5e-4, "縄 cos")
    near(np.degrees(np.arccos(c)), 26, 0.5, "縄 角")
    near(S(np.arccos(c)), 1000, 1e-9, "縄 切れる所")
    # 運動方程式を直接解いて、張力の式と比べる
    s = solve_ivp(lambda _, q: [q[1], -G / 4 * np.sin(q[0])], (0, 3), [pi / 3, 0], rtol=1e-11, atol=1e-12)
    assert np.abs(60 * (G * np.cos(s.y[0]) + 4 * s.y[1] ** 2) - S(s.y[0])).max() < 1e-5
    # 球
    r, th = funcs("r th")
    L = m / 2 * (r.diff(t) ** 2 + r**2 * th.diff(t) ** 2) - m * g * r * sp.cos(th)
    lam = multipliers(L, [r, th], [r - a])[1][0]
    w, v0, x = sp.symbols("w v0 x")
    lam = lam.subs(r.diff(t), 0).subs(th.diff(t), w).subs(r, a)
    w2 = (2 * g * (1 - sp.cos(th)) + v0**2 / a) / a
    zero(lam.subs(w, sp.sqrt(w2)) - m * g * (3 * sp.cos(th) - 2 - v0**2 / (g * a)), "式 (3.6)")
    ang = np.arccos(2 / 3)
    near(np.degrees(ang), 48, 0.5, "球 48度")
    sp0 = np.sqrt(2 * G / 3)
    near(sp0, 2.56, 0.005, "球 速さ")
    vx, vz, x0, z0 = sp0 * np.cos(ang), sp0 * np.sin(ang), np.sin(ang), 1 + np.cos(ang)
    near(x0, 0.745, 5e-4, "B2 水平の位置"), near(z0, 1.67, 0.005, "B2 高さ")
    near(vx, 1.70, 0.01, "B2 水平の速さ"), near(vz, 1.91, 0.005, "B2 下向きの速さ")
    T = (-vz + np.sqrt(vz**2 + 2 * G * z0)) / G
    near(T, 0.42, 0.005, "B2 時間")
    near(x0 + vx * T, 1.46, 0.005, "球 着く点")
    tt = np.linspace(1e-3, T, 4000)
    assert np.all((x0 + vx * tt) ** 2 + (z0 - 1 - vz * tt - G / 2 * tt**2) ** 2 > 1), "球に再び触れる"
    for q in (1.0, 1.3, 4.0):  # v0^2 = q g R で飛び出す場合
        T2 = np.sqrt(4 / G)
        tt = np.linspace(1e-2, T2, 4000)
        assert np.all(q * G * tt**2 + (1 - G / 2 * tt**2) ** 2 > 1), "B2(2)"
    # Delta の3階までの微分
    vx, vy, X, Y, g_ = sp.symbols("vx vy X Y g_")
    D = (X + vx * t) ** 2 + (Y + vy * t - g_ * t**2 / 2) ** 2
    zero(D.diff(t, 3) - 6 * (-g_) * (vy - g_ * t), "Delta の3階微分")
    zero(D.diff(t, 2).subs(t, 0) - 2 * (vx**2 + vy**2 - g_ * Y), "Delta の2階微分")
    near(np.sqrt(G * 20), 14, 1e-9, "道路のこぶ")
    near(14 * 3.6, 50, 0.5, "時速 50 km")


def stiff_spring_and_multinomial():
    k = 0.60e3 / 0.0050
    near(k, 1.2e5, 1e-6, "ばね定数")
    near(np.sqrt(k / 60), 45, 0.5, "ばねの振動")
    near(np.sqrt(G / 4.0), 1.6, 0.05, "振り子")
    near(4.0 / 0.0050, 800, 1e-9, "伸び 800分の1")
    assert 0.60e3 < 1.0e3, "例題3.1の縄が切れない力"
    near(k * 4.0 / (60 * G), 800, 20, "上の縄の kappa l / (m g)")
    n1, n2, n3, c0, k = sp.symbols("n1 n2 n3 c0 lambda", positive=True)
    ns, n = (n1, n2, n3), n1 + n2 + n3
    sol = sp.solve(sum(x / k for x in ns) - 1, k)
    assert sol == [n], "多項分布の乗数"
    zero(sum(x * sp.log(c0 * x / n) for x in ns).diff(c0).subs(c0, 1) - n, "最大値の変化率")
    cnt = np.array([3.0, 5.0, 2.0])  # 格子の上でも最大を確かめる
    p1, p2 = np.meshgrid(np.linspace(0.01, 0.98, 98), np.linspace(0.01, 0.98, 98))
    p3 = 1 - p1 - p2
    ok = p3 > 0.005
    ll = cnt[0] * np.log(p1[ok]) + cnt[1] * np.log(p2[ok]) + cnt[2] * np.log(p3[ok])
    i = ll.argmax()
    near(p1[ok][i], 0.3, 1e-9, "多項 p1"), near(p2[ok][i], 0.5, 1e-9, "多項 p2")


def sled():
    # 切り返し
    near(np.sin(np.radians(10)), 0.17, 0.005, "切り返し 17 cm")
    s = 10 * t**3 - 15 * t**4 + 6 * t**5
    assert [s.subs(t, 0), s.subs(t, 1)] == [0, 1]
    assert all(s.diff(t, i).subs(t, c) == 0 for i in (1, 2) for c in (0, 1))
    zero(s.diff(t) - 30 * t**2 * (1 - t) ** 2, "sigma は増加")
    # 運動エネルギー
    x, y, p, mu, u = funcs("x y p mu u")
    K = sum(m / 4 * ((x + e * b * sp.cos(p)).diff(t) ** 2 + (y + e * b * sp.sin(p)).diff(t) ** 2) for e in (1, -1))
    L = m / 2 * (x.diff(t) ** 2 + y.diff(t) ** 2) + m * b**2 / 2 * p.diff(t) ** 2
    zero(K - L, "そりの運動エネルギー")
    # ダランベール・ラグランジュ方程式の解（円）
    u0, w0 = sp.symbols("u0 omega0", positive=True)
    ph, R = w0 * t, u0 / w0
    X, Y, lam = R * sp.sin(ph), R * (1 - sp.cos(ph)), m * u0 * w0
    zero(m * X.diff(t, 2) + lam * sp.sin(ph), "円 x")
    zero(m * Y.diff(t, 2) - lam * sp.cos(ph), "円 y")
    zero(-sp.sin(ph) * X.diff(t) + sp.cos(ph) * Y.diff(t), "円 拘束")
    near(2.0 * 1.0 * 1.0, 2.0, 1e-12, "刃の力")
    near(2 * pi, 6.3, 0.05, "1周")
    # 乗数を作用に入れた方程式
    e = EL(L + mu * (-sp.sin(p) * x.diff(t) + sp.cos(p) * y.diff(t)), [x, y, p])
    zero(e[0] - (m * x.diff(t) - mu * sp.sin(p)).diff(t), "(3.11) x")
    zero(e[1] - (m * y.diff(t) + mu * sp.cos(p)).diff(t), "(3.11) y")
    zero(e[2] - (m * b**2 * p.diff(t, 2) + mu * (sp.cos(p) * x.diff(t) + sp.sin(p) * y.diff(t))), "(3.11) phi")
    # e, n 成分
    U, Mu, P = sp.symbols("U Mu P")
    Px, Py = m * U * sp.cos(P) - Mu * sp.sin(P), m * U * sp.sin(P) + Mu * sp.cos(P)
    zero(Px * sp.cos(P) + Py * sp.sin(P) - m * U, "m u")
    zero(-Px * sp.sin(P) + Py * sp.cos(P) - Mu, "mu")
    # mu(0) = 0: u = u0 cos phi, mu = -m u0 sin phi から (3.12)
    acc = -(-m * u0 * sp.sin(P)) * u0 * sp.cos(P) / (m * b**2)
    zero(acc - u0**2 / (2 * b**2) * sp.sin(2 * P), "(3.12) 左")
    zero((w0**2 + u0**2 / b**2 * sp.sin(P) ** 2).diff(P) / 2 - acc, "(3.12) 右")
    near(np.sqrt(1 + 4), 2.2, 0.05, "角速度の最大")
    half = quad(lambda q: 1 / np.sqrt(1 + 4 * np.sin(q) ** 2), 0, pi, epsabs=1e-11)[0]
    near(half, 2.0, 0.05, "D1 半回転（乗数を作用に入れた場合）")
    near(pi, 3.1, 0.05, "D1 半回転（ダランベール・ラグランジュ）")
    # 反例: omega0 = 0 ではまっすぐ進む運動が mu = 0 で両方をみたす
    sub = {x: u0 * t, y: 0, p: 0, mu: 0}
    assert all(sp.simplify(q.subs(sub).doit()) == 0 for q in e)


def variation_difference():
    # 3.5節: 2つの条件の差と、演習3.12(2)
    q = funcs("q1 q2 q3")
    Q = sp.symbols("Q1:4")
    A = [Q[1] ** 2 * Q[2], sp.sin(Q[0]) + Q[2] ** 3, Q[0] * Q[1] + sp.exp(Q[1])]
    on = dict(zip(Q, q))
    at = lambda F: F.subs(on)
    eta = funcs("h1 h2 h3")
    mu = sp.Function("mu")(t)
    R3 = range(3)
    after = sum(at(A[i]) * eta[i].diff(t) for i in R3) + sum(at(A[i].diff(Q[j])) * eta[j] * q[i].diff(t) for i in R3 for j in R3)
    inst = sum(at(A[i]) * eta[i] for i in R3).diff(t)
    curl = sum(at(A[i].diff(Q[j]) - A[j].diff(Q[i])) * q[j].diff(t) * eta[i] for i in R3 for j in R3)
    zero(inst - after - curl, "2つの条件の差")
    e = EL(mu * sum(at(A[i]) * q[i].diff(t) for i in R3), q)
    for i in R3:
        zero(e[i] - mu.diff(t) * at(A[i]) - mu * sum(at(A[i].diff(Q[j]) - A[j].diff(Q[i])) * q[j].diff(t) for j in R3), "C3(2)")
    f = Q[0] ** 2 * Q[1] + sp.sin(Q[2]) * Q[0]
    e = EL(mu * sum(at(f.diff(Q[i])) * q[i].diff(t) for i in R3), q)
    for i in R3:
        zero(e[i] - mu.diff(t) * at(f.diff(Q[i])), "C3(3)")
    # C3(4): そりの3つの式
    x, y, p = funcs("x y p")
    u, lam = sp.Function("u")(t), sp.Symbol("lam")
    e = EL(mu * (-sp.sin(p) * x.diff(t) + sp.cos(p) * y.diff(t)), [x, y, p])
    on = lambda s: s.subs({x.diff(t): u * sp.cos(p), y.diff(t): u * sp.sin(p)})
    c = [-sp.sin(p), sp.cos(p), 0]
    want = [-(lam + mu.diff(t)) * sp.sin(p) - mu * p.diff(t) * sp.cos(p),
            (lam + mu.diff(t)) * sp.cos(p) - mu * p.diff(t) * sp.sin(p), mu * u]
    for i in R3:
        zero(lam * c[i] + on(e[i]) - want[i], "C3(4)")
    # C3(1): f = 0 の上で力が変わらない（k = 2 の例）
    f1, f2 = Q[0] + Q[1] ** 2, Q[2] - Q[0] * Q[1]
    B = sp.Matrix([[2 + Q[0] ** 2, Q[1]], [1, 1 + Q[1] ** 2 + Q[2] ** 2]])
    k1, k2 = sp.symbols("k1 k2")
    ft = B * sp.Matrix([f1, f2])
    kt = B.T.inv() * sp.Matrix([k1, k2])
    pt = {Q[0]: -sp.Rational(1, 4), Q[1]: sp.Rational(1, 2), Q[2]: -sp.Rational(1, 8)}
    assert f1.subs(pt) == 0 and f2.subs(pt) == 0
    for s in Q:
        zero((kt[0] * ft[0].diff(s) + kt[1] * ft[1].diff(s) - k1 * f1.diff(s) - k2 * f2.diff(s)).subs(pt), "C3(1)")


def exercises_ab():
    # A2
    x, z = funcs("x z")
    L = m / 2 * (x.diff(t) ** 2 + z.diff(t) ** 2) - m * g * z
    acc, lam = multipliers(L, [x, z], [x * sp.sin(al) + z * sp.cos(al)])
    zero(lam[0] - m * g * sp.cos(al), "A2 乗数")
    zero(acc[0] - g * sp.sin(al) * sp.cos(al), "A2 x"), zero(acc[1] + g * sp.sin(al) ** 2, "A2 z")
    zero(multipliers(L, [x, z], [z + x * sp.tan(al)])[1][0] - m * g * sp.cos(al) ** 2, "A2(3)")
    near(G * 0.5, 4.9, 1e-9, "A2(4)")
    # A3
    q1, q2 = funcs("q1 q2")
    m1, m2 = sp.symbols("m1 m2", positive=True)
    acc, lam = multipliers(m1 / 2 * q1.diff(t) ** 2 + m2 / 2 * q2.diff(t) ** 2 + g * (m1 * q1 + m2 * q2), [q1, q2], [q1 + q2])
    zero(lam[0] + 2 * m1 * m2 * g / (m1 + m2), "A3 乗数"), zero(acc[0] - (m1 - m2) * g / (m1 + m2), "A3 加速度")
    near(2 * 0.52 * 0.48 * G, 4.9, 0.05, "A3(3)")
    # B2(2): v0^2 >= g R なら、面に沿って動くとした N は theta > 0 で負
    th = np.linspace(1e-3, pi / 2, 2000)
    assert all(np.all(3 * np.cos(th) - 2 - q <= 3 * (np.cos(th) - 1) + 1e-12) for q in (1.0, 1.5, 4.0)) and np.all(np.cos(th) < 1)
    # A4(d) の1周: y の変化 = z dx の和
    s = 0.7
    path = [(0, 0), (0, 1), (s, 1), (s, 0), (0, 0)]
    near(sum((p[1] + q[1]) / 2 * (q[0] - p[0]) for p, q in zip(path, path[1:])), s, 1e-12, "A4(d)")
    # B1
    near(np.degrees(np.arccos((2 - 3.5) / 3)), 120, 1e-9, "B1 角")
    near(np.sqrt(3.5 * G), 5.9, 0.05, "B1 v0"), near(np.sqrt(0.5 * G), 2.2, 0.05, "B1 速さ")
    near(np.sqrt(5 * G), 7.0, 1e-9, "B1 糸"), near(np.sqrt(4 * G), 6.3, 0.05, "B1 棒")
    th = np.linspace(0, pi, 20001)
    for q, slack in ((1.0, False), (1.99, False), (2.01, True), (3.5, True), (4.99, True), (5.01, False), (8.0, False)):
        w2 = q - 2 * (1 - np.cos(th))
        stop = np.argmax(w2 < 0) if np.any(w2 < 0) else len(th)
        assert np.any((3 * np.cos(th) - 2 + q)[:stop] < 0) == slack, f"B1(2) v0^2 = {q} g l"
    # B2(4)
    near(np.sqrt(1.6 / G), 0.40, 0.005, "B2 倍率"), near(np.sqrt(2 * 1.6 / 3), 1.0, 0.05, "B2 月")
    # B3
    x, p = funcs("x p")
    acc, lam = multipliers(m / 2 * x.diff(t) ** 2 + m * a**2 / 2 * p.diff(t) ** 2 + m * g * x * sp.sin(al), [x, p], [x - a * p])
    zero(acc[0] - g * sp.sin(al) / 2, "B3 加速度"), zero(lam[0] + m * g * sp.sin(al) / 2, "B3 乗数")
    A = np.radians(20)
    near(np.tan(A), 0.36, 0.005, "B3 tan"), near(G * np.sin(A) / 2, 1.7, 0.05, "B3"), near(G * np.sin(A), 3.4, 0.06, "B3 箱")
    # B4: 円を1周転がす
    rho, c = 0.3, 0.012
    s = solve_ivp(lambda _, q: [rho * np.cos(q[2]), rho * np.sin(q[2]), 1, rho / c], (0, 2 * pi), [0, 0, 0, 0], rtol=1e-11, atol=1e-12)
    near(np.hypot(s.y[0, -1], s.y[1, -1]), 0, 1e-8, "B4 元の点"), near(s.y[3, -1], 2 * pi * rho / c, 1e-6, "B4 psi")


def local_integrability():
    # 許される速度の場 X に沿って f が一定なら X f = 0。f の勾配に課される条件の行列の階数を、いくつかの向きをまとめて調べる
    def rank(rows):
        return sp.Matrix(rows).rank()
    ph = [sp.Integer(0), sp.pi / 60, sp.pi / 40]  # 小さい区間の中の3つの向き
    # 硬貨: f_phi = 0、a(cos f_x + sin f_y) + f_psi = 0。未知数 (f_x, f_y, f_psi) が 0 だけ
    assert rank([[a * sp.cos(p), a * sp.sin(p), 1] for p in ph]) == 3, "B4(4)(ii)"
    # そり: cos f_x + sin f_y = 0
    assert rank([[sp.cos(p), sp.sin(p)] for p in ph]) == 2, "命題3.6(2)"
    # 本文の例 y' = z x', w' = 0: f_z = 0、f_x + z f_y = 0 で、f_x = f_y = 0、f_w は自由
    assert rank([[1, z, 0] for z in (0, sp.Rational(1, 100))]) == 2, "w だけの関数"
    # 因子の付く拘束 a = rho grad f: 拘束をみたす運動では E_a[L_mu] = (mu rho)' f_a
    x, y, mu = funcs("x y mu")
    e = EL(mu * (y * x.diff(t) - x * y.diff(t)), [x, y])  # f = y/x, rho = -x^2
    on = lambda s: s.subs(y.diff(t), y * x.diff(t) / x)
    for ei, fa in zip(e, (-y / x**2, 1 / x)):
        zero(on(ei) - on((mu * -x**2).diff(t)) * fa, "C3(3) 補足")


def sled_blade_force():
    # 刃の力は両端へ半分ずつ伝わる。棒に沿う内力 tau は一般化力に現れず、引き算から phi'' = 0
    p, lam, tau = sp.symbols("p lam tau")
    e, n = sp.Matrix([sp.cos(p), sp.sin(p)]), sp.Matrix([-sp.sin(p), sp.cos(p)])
    fp, fm = lam / 2 * n + tau * e, lam / 2 * n - tau * e
    assert sp.simplify(fp + fm - lam * n) == sp.zeros(2, 1)
    zero((fp - fm).dot(n), "棒のモーメント")
    zero(fp.dot(b * n) - fm.dot(b * n), "Q_phi")
    q = funcs("q")[0]
    E = sp.Matrix([sp.cos(q), sp.sin(q)])
    zero((2 * b * E).diff(t, 2).dot(sp.Matrix([-sp.sin(q), sp.cos(q)])) - 2 * b * q.diff(t, 2), "2 b phi''")


def exercise_b5():
    r, p = funcs("r p")
    W = sp.Symbol("Omega", positive=True)
    L = m / 2 * (r.diff(t) ** 2 + r**2 * p.diff(t) ** 2)
    acc, lam = multipliers(L, [r, p], [p - W * t])
    on = lambda s: s.subs(p.diff(t), W)
    zero(on(acc[0]) - W**2 * r, "B5 r"), zero(on(lam[0]) - 2 * m * W * r * r.diff(t), "B5 乗数")
    K = m / 2 * (r.diff(t) ** 2 + W**2 * r**2)
    zero(K.diff(t).subs(r.diff(t, 2), W**2 * r) - 2 * m * W**2 * r * r.diff(t), "B5 仕事率")
    k, c = sp.symbols("k c", positive=True)
    s = W * (sp.sqrt(1 + c**2) - c)
    zero(s**2 + 2 * c * W * s - W**2, "B5 k")
    near(5 * (np.sqrt(1.09) - 0.30), 3.7, 0.05, "B5 値")
    # 静かに放した数値解でも dr/dt > 0 で、r'/r が k に近づく
    f = solve_ivp(lambda _, q: [q[1], 25 * q[0] - 2 * 0.30 * 5 * q[1]], (0, 4), [0.1, 0], rtol=1e-10, atol=1e-12, t_eval=np.linspace(0, 4, 400)).y
    assert np.all(f[1][1:] > 0)
    near(f[1][-1] / f[0][-1], 5 * (np.sqrt(1.09) - 0.30), 1e-6, "B5 増え方")


def pendulum_multiplier():
    # 式(3.13) と、引き戻す項を入れた形
    x, z, be = *funcs("x z"), sp.Symbol("beta")
    L = m / 2 * (x.diff(t) ** 2 + z.diff(t) ** 2) - m * g * z
    f = (x**2 + z**2 - l**2) / 2
    lam = multipliers(L, [x, z], [f])[1][0]
    base = x.diff(t) ** 2 + z.diff(t) ** 2 - g * z
    zero(lam + m * base / (x**2 + z**2), "式(3.13)")
    k = -m * (base + 2 * be * f.diff(t) + be**2 * f) / (x**2 + z**2)
    dd = f.diff(t, 2).subs({x.diff(t, 2): k * x / m, z.diff(t, 2): -g + k * z / m})
    zero(dd + 2 * be * f.diff(t) + be**2 * f, "式(3.14)")


def exercise_c1():
    x1, z1, x2, z2 = q = funcs("x1 z1 x2 z2")
    L = m / 2 * sum(c.diff(t) ** 2 for c in q) - m * g * (z1 + z2)
    # 棒の拘束は、2乗した式の勾配を長さで割って確かめる: f3 の乗数 = 2 l * (2乗した式の乗数)
    f3 = (x1 - x2) ** 2 + (z1 - z2) ** 2 - l**2
    acc, lam = multipliers(L, q, [x1, z2, f3])
    th, w = sp.symbols("theta w")
    pos = {x1: 0, z1: l * sp.cos(th), x2: l * sp.sin(th), z2: 0}
    vel = {x1.diff(t): 0, z1.diff(t): -l * sp.sin(th) * w, x2.diff(t): l * sp.cos(th) * w, z2.diff(t): 0}
    val = lambda e: e.subs(vel).subs(pos).subs(w, sp.sqrt(2 * g * (1 - sp.cos(th)) / l))
    c = sp.cos(th)
    zero(val(lam[2]) * 2 * l - m * g * (3 * c - 2), "C1 lambda3")
    zero(val(lam[0]) - m * g * sp.sin(th) * (3 * c - 2), "C1 lambda1")
    zero(val(lam[1]) - m * g * (1 - 2 * c + 3 * c**2), "C1 lambda2")
    zero(val(acc[1]) + g * (1 + 2 * c - 3 * c**2), "C1 検算")
    zero(sp.sqrt((x1 - x2) ** 2 + (z1 - z2) ** 2).diff(z1).subs(pos) - c, "C1 勾配")
    p = funcs("p")[0]
    K = m / 2 * ((l * sp.cos(p)).diff(t) ** 2 + (l * sp.sin(p)).diff(t) ** 2)
    zero(EL(K - m * g * l * sp.cos(p), [p])[0] - m * l * (l * p.diff(t, 2) - g * sp.sin(p)), "C1(2)")
    # (5)
    ell, cs = 2.0, 2 / 3
    w = np.sqrt(2 * G * (1 - cs) / ell)
    near(w**2, 2 * G / (3 * ell), 1e-12, "C1 角速度")
    near(ell * w * cs / 2, np.sqrt(2 * G * ell / 3) / 3, 1e-12, "C1(5) 式")
    near(ell * w * cs / 2, 1.2, 0.05, "C1(5) 値"), near(2 * G * ell / 3, 13.1, 0.05, "C1 13.1")


def exercise_c2():
    w, gp = sp.symbols("omega gp", positive=True)
    x = gp / (4 * w**2) * (1 - sp.cos(2 * w * t))
    y = gp / (4 * w**2) * (2 * w * t - sp.sin(2 * w * t))
    ph, u = w * t, gp / w * sp.sin(w * t)
    lam = 2 * m * gp * sp.sin(w * t)
    zero(x.diff(t) - u * sp.cos(ph), "C2 x'"), zero(y.diff(t) - u * sp.sin(ph), "C2 y'")
    zero(m * x.diff(t, 2) - m * gp + lam * sp.sin(ph), "C2 x の式")
    zero(m * y.diff(t, 2) - lam * sp.cos(ph), "C2 y の式")
    zero(lam - m * u * w - m * gp * sp.sin(ph), "C2 刃の力")
    zero(m * u**2 / 2 - m * gp * x, "C2 エネルギー")
    zero(y.subs(t, t + sp.pi / w) - y - sp.pi * gp / (2 * w**2), "C2 1周期")
    assert sp.simplify(sp.limit(x, w, 0) - gp * t**2 / 2) == 0 and sp.limit(y, w, 0) == 0
    g1 = G * np.sin(np.radians(10))
    near(g1, 1.70, 0.005, "C2 g'"), near(g1 / 8, 0.21, 0.005, "C2 最大"), near(g1 / 4, 0.43, 0.005, "C2 速さ")


def drift_section():
    near(100 / np.sqrt(G), 32, 0.1, "32 秒")
    near(100 / (4 * ellipk(0.5)), 13, 0.5, "約13往復")
    f, be = sp.Function("f")(t), sp.Symbol("beta", positive=True)
    c1, c2 = sp.symbols("c1 c2")
    s = (c1 + c2 * t) * sp.exp(-be * t)
    zero(s.diff(t, 2) + 2 * be * s.diff(t) + be**2 * s, "引き戻す項の解")
    # 4次のルンゲ・クッタ法で y' = -beta y を解くときの倍率。beta h = 4 では1を超え、0.5 では超えない
    amp = lambda z: abs(1 - z + z**2 / 2 - z**3 / 6 + z**4 / 24)
    assert amp(4.0) > 1 > amp(0.5)


if __name__ == "__main__":
    print("Python", platform.python_version(), "NumPy", np.__version__, "SciPy", scipy.__version__, "SymPy", sp.__version__)
    for fn in (pendulum_and_slope, augmented_and_counterexamples, rope_and_sphere, stiff_spring_and_multinomial, sled,
               variation_difference, exercises_ab, local_integrability, sled_blade_force, exercise_b5,
               pendulum_multiplier, exercise_c1, exercise_c2, drift_section):
        fn()
        print("OK", fn.__name__)
    print("すべて一致")
