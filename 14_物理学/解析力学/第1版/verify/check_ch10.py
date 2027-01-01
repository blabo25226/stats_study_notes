"""第10章（相空間・リウヴィルの定理）の本文と解答の式・数値の検算。

使い方: python check_ch10.py   （不一致があれば AssertionError で非0終了。乱数は種を固定）
証明の代わりにはならない。式の計算、反例、代入した数値だけを確かめる。
数値実験（面積の追跡、粗く見た分布、戻る時間、反転）は sim_ch10.py にある。
"""
import math

import numpy as np
import sympy as sp
from scipy.integrate import quad, solve_ivp

count = 0


def ok(name, cond):
    global count
    assert bool(cond), f"NG: {name}"
    count += 1
    print(f"ok  {name}")


def zero(name, expr):
    ok(name, sp.simplify(expr) == 0)


def near(name, a, b, rel=1e-2):
    ok(f"{name}: {a:.6g} ~ {b:.6g}", abs(a - b) <= rel * abs(b))


def pb(f, g, qs, ps):
    return sum(sp.diff(f, a) * sp.diff(g, b) - sp.diff(f, b) * sp.diff(g, a) for a, b in zip(qs, ps))


t = sp.symbols("t", real=True)
m, w, k, c, l, B, lam, dt = sp.symbols("m omega k gamma l beta lambda Delta", positive=True)
q, p, x, v = sp.symbols("q p x v", real=True)

# ---- 10.1 投げ上げたボールの雲 ----
M, G = 0.15, 9.8
corners = [(1.0, 1.35), (1.8, 1.35), (1.8, 1.65), (1.0, 1.65)]


def ball(z, s):
    return z[0] + z[1] / M * s - G * s**2 / 2, z[1] - M * G * s


def shoelace(P):
    P = np.array(P, float)
    X, Y = P[:, 0], P[:, 1]
    return 0.5 * abs(np.dot(X, np.roll(Y, -1)) - np.dot(Y, np.roll(X, -1)))


for s, want in [(1.0, [(5.1, -0.12), (5.9, -0.12), (7.9, 0.18), (7.1, 0.18)]),
                (1.6, [(2.856, -1.002), (3.656, -1.002), (6.856, -0.702), (6.056, -0.702)])]:
    got = [ball(z, s) for z in corners]
    ok(f"図1の座標 t={s}", np.allclose(got, want, atol=1e-9))
    near(f"雲の面積 t={s}", shoelace(got), 0.24, 1e-9)
got = [ball(z, 1.0)[0] for z in corners]
near("t=1 の高さの範囲", max(got) - min(got), 2.8, 1e-9)
near("空気 1 cm^3 の分子の個数（大気圧、室温）", 101325 * 1e-6 / 4.14e-21, 2e19, 0.25)
ok("相空間の次元は約 1e20", 1e20 / 2 < 6 * 101325 * 1e-6 / 4.14e-21 < 2e20)

# ---- 10.2 H = q^2 p ----
Fl = sp.Matrix([q / (1 - q * t), (1 - q * t) ** 2 * p])
zero("q^2p: qdot", sp.diff(Fl[0], t) - Fl[0] ** 2)
zero("q^2p: pdot", sp.diff(Fl[1], t) + 2 * Fl[0] * Fl[1])
zero("q^2p: det=1", Fl.jacobian([q, p]).det() - 1)
zero("q^2p: 像 1+t*Q=1/(1-qt)", 1 + t * Fl[0] - 1 / (1 - q * t))

# ---- 10.3 行列式の微分（3次、成分は一般の関数） ----
A = sp.Matrix(3, 3, lambda i, j: sp.Symbol(f"a{i}{j}"))
Mx = sp.Matrix(3, 3, lambda i, j: sp.Symbol(f"m{i}{j}"))
Md = A * Mx
d = sum(sp.diff(Mx.det(), Mx[i, j]) * Md[i, j] for i in range(3) for j in range(3))
ok("行列式の微分 (3次)", sp.expand(d - A.trace() * Mx.det()) == 0)
# 逆立ちした振り子
Fl = sp.Matrix([q * sp.cosh(lam * t) + p / (m * lam) * sp.sinh(lam * t),
                m * lam * q * sp.sinh(lam * t) + p * sp.cosh(lam * t)])
zero("鞍点: det=1", Fl.jacobian([q, p]).det().rewrite(sp.exp) - 1)
zero("鞍点: p+m lam q は e^{lam t} 倍",
     (Fl[1] + m * lam * Fl[0] - sp.exp(lam * t) * (p + m * lam * q)).rewrite(sp.exp))
la = math.sqrt(9.8 / 0.15)
near("lambda", la, 8.1)
near("1秒の伸び", math.exp(la), 3.2e3, 2e-2)
near("1秒後まで使える初めの幅の目安", 0.15 / math.exp(la), 5e-5, 0.08)
th = sp.symbols("theta", real=True)
ok("cos の近似で捨てた項の比は theta^2/12", sp.limit((sp.cos(th) - 1 + th**2 / 2) / (th**2 / 2) / th**2, th, 0) == sp.Rational(1, 12))
# 針金（速度の座標）
mu = m * (1 + x**2 / l**2)
L = mu * v**2 / 2
vdot = -sp.diff(mu, x) / (2 * mu) * v**2
zero("針金のラグランジュ方程式", sp.diff(sp.diff(L, v), x) * v + sp.diff(L, v, 2) * vdot - sp.diff(L, x))
zero("針金の発散", sp.diff(v, x) + sp.diff(vdot, v) + sp.diff(sp.log(mu), x) * v)
zero("針金: x=l で傾き 45 度、(長さ, 速さ) から (x, v) への面積の倍率は 1/2",
     (1 / sp.sqrt(1 + sp.diff(x**2 / (2 * l), x) ** 2)).subs(x, l) ** 2 - sp.Rational(1, 2))
Hw = p**2 / (2 * mu)
zero("針金の正準方程式の発散", sp.diff(Hw, p, q) + sp.diff(sp.diff(Hw, p), x) - sp.diff(sp.diff(Hw, x), p))


def wire(t_, z):
    return [z[1], -z[0] / (1 + z[0] ** 2) * z[1] ** 2]


def flow_wire(z0, T):
    return solve_ivp(wire, (0, T), z0, rtol=1e-11, atol=1e-13).y[:, -1]


h = 1e-5
T1 = quad(lambda s: math.sqrt(1 + s * s), 0, 1)[0]      # v0=1, x: 0 -> 1
J = np.column_stack([(flow_wire([h, 1], T1) - flow_wire([-h, 1], T1)) / (2 * h),
                     (flow_wire([0, 1 + h], T1) - flow_wire([0, 1 - h], T1)) / (2 * h)])
near("針金: x=0 から l で面積が半分", np.linalg.det(J), 0.5, 1e-5)
near("図3の倍率", 0.0608 / 0.12, 0.51)
near("摩擦 1 マイクロ秒", math.exp(-1e-6 / 5.6e-8), 2e-8, 0.15)
near("m/gamma", 5.24e-16 / 9.42e-9, 5.6e-8)

# ---- 10.4 密度 ----
r0 = sp.Function("r0")
f = r0(q - p * t / m, p)
H = p**2 / (2 * m)
zero("自由粒子: 符号", (sp.diff(f, t) + pb(f, H, [q], [p])).doit())
Hs = p**2 / (2 * m) + m * w**2 * q**2 / 2
zero("exp(-beta H) は定常", pb(sp.exp(-B * Hs), Hs, [q], [p]))
Z = sp.integrate(sp.integrate(sp.exp(-B * Hs), (q, -sp.oo, sp.oo)), (p, -sp.oo, sp.oo))
zero("ばねの Z=2pi/(beta w)", Z - 2 * sp.pi / (B * w))
# 双対: int {f,H} rho = - int f {rho,H}
rho = sp.exp(-(q - 1) ** 2 - p**2 - q * p / 2)
ff = q**2 * p + p**3
I1 = pb(ff, Hs, [q], [p]) * rho + ff * pb(rho, Hs, [q], [p])
zero("双対の部分積分は発散の形", I1 - pb(ff * rho, Hs, [q], [p]))

# ---- 10.5 待つ時間 ----
for N, want, rel in [(10, 0.020, 0.03), (100, 2.5e24, 0.02)]:
    near(f"待つ時間 N={N}", 2.0**N * 0.10 / (N * 5.0e2), want, rel)
yr = 365.25 * 86400
near("N=100 の年数", 2.0**100 * 0.1 / (100 * 500) / yr, 8e16, 0.02)
near("宇宙の年齢との比", 2.0**100 * 0.1 / (100 * 500) / yr / 1.4e10, 6e6, 0.06)

# ---- 10.6 緩和 ----
near("固くなるばね 角速度 0.8", 2 * math.pi / 5.18, 1.21)
near("固くなるばね 角速度 1.6", 2 * math.pi / 3.71, 1.69)


def period(a):
    E = a * a / 2 + a**4 / 4
    # q = a sin s
    g = lambda s: 1 / math.sqrt(1 + a * a * (1 + math.sin(s) ** 2) / 2)
    return 4 * quad(g, 0, math.pi / 2)[0]


near("周期 0.8", period(0.8), 5.18, 1e-3)
near("周期 1.6", period(1.6), 3.71, 1e-3)
u = sp.symbols("u", positive=True)
ok("可積分でない例: 規格化は有限", sp.integrate(1 / u**2, (u, sp.log(2), sp.oo)) == 1 / sp.log(2))
ok("可積分でない例: rho|log rho| は発散", sp.integrate(1 / u, (u, sp.log(2), sp.oo)) == sp.oo)
k3 = sp.symbols("k3", positive=True)
lu, tu = sp.sqrt(k / k3), sp.sqrt(m / k)
zero("運動量の単位", m * lu / tu - k * sp.sqrt(m / k3))
E0 = (k * sp.sqrt(m / k3)) ** 2 / m
zero("無次元化 (q^2)", k * lu**2 / E0 - 1)
zero("無次元化 (q^4)", k3 * lu**4 / E0 - 1)

# ---- 10.7 クラマース方程式 ----
kT = 1 / B
U = sp.Function("U")
req = sp.exp(-B * (p**2 / (2 * m) + U(q)))


def kram(r_, dU):
    a = -p / m * sp.diff(r_, q) + dU * sp.diff(r_, p)
    b = sp.diff(c / m * p * r_, p) + c * kT * sp.diff(r_, p, 2)
    return a, b


a, b = kram(req, sp.diff(U(q), q))
zero("定常解: リウヴィルの項", a)
zero("定常解: 摩擦+打撃の項", b)
Th = sp.symbols("Theta", positive=True)
r_T = sp.exp(-(p**2 / (2 * m) + U(q)) / Th)
zero("打撃の強さ gamma*Theta なら exp(-H/Theta)", sp.diff(c / m * p * r_T, p) + c * Th * sp.diff(r_T, p, 2))
near("熱速度", math.sqrt(4.14e-21 / 5.24e-16), 2.8e-3)

# ---- 10.6 H の値で分けた不変集合（E/2 では足りない例と、最小値と E の間の値） ----
gq, gp = np.meshgrid(np.linspace(-2, 2, 801), np.linspace(-2, 2, 801))
for name, hh, E_, e1 in [("二重井戸 E=-0.1", gp**2 / 2 - gq**2 / 2 + gq**4 / 4, -0.1, -0.2),
                         ("H=1+(p^2+q^2)/2, E=1.5", 1 + (gp**2 + gq**2) / 2, 1.5, 1.2)]:
    M_ = hh <= E_
    half = (hh <= E_ / 2) & M_
    part = (hh <= e1) & M_
    ok(f"{name}: E/2 では分かれず、間の値では分かれる", half.sum() in (0, M_.sum()) and 0 < part.sum() < M_.sum())

# ---- 10.8 1歩の写像 ----
Up = sp.Function("V")
D1 = sp.Matrix([q + dt * p / m, p - dt * sp.diff(Up(q), q)]).jacobian([q, p]).det()
zero("オイラー法の行列式", D1 - 1 - dt**2 / m * sp.diff(Up(q), q, 2))
W = lambda s: k * s**2 / 2 + k3 * s**4 / 4
Wp = lambda s: k * s + k3 * s**3
ph = p - dt / 2 * Wp(q)
q1 = q + dt * ph / m
p1 = ph - dt / 2 * Wp(q1)
ok("速度ベレ法の行列式", sp.expand(sp.Matrix([q1, p1]).jacobian([q, p]).det() - 1) == 0)

near("オイラー法: 1歩の倍率の積は約 e^{w^2 t dt}", (1 + 1e-4) ** 10000, math.exp(1.0), 1e-4)
ok("オイラー法: 指数の相対誤差は (w dt)^2/2", sp.series(sp.log(1 + dt**2) / dt**2, dt, 0, 4).removeO() == 1 - dt**2 / 2)

# ---- 演習 A ----
Fl = sp.Matrix([q * sp.cos(w * t) + p / (m * w) * sp.sin(w * t), -m * w * q * sp.sin(w * t) + p * sp.cos(w * t)])
zero("A1 解", sp.diff(Fl[0], t) - Fl[1] / m)
zero("A1 det", Fl.jacobian([q, p]).det() - 1)
near("A1 位置の幅", 0.020 / 10, 2.0e-3, 1e-9)
near("A1 運動量の幅", 10 * 0.010, 0.10, 1e-9)
near("A1 面積", 0.0020 * 0.10, 0.010 * 0.020, 1e-9)
sq, sp_, s_ = sp.symbols("sigma_q sigma_p s", positive=True)
S = sp.Matrix([[sq**2 + sp_**2 * t**2 / m**2, sp_**2 * t / m], [sp_**2 * t / m, sp_**2]])
zero("A3 行列式", S.det() - sq**2 * sp_**2)
near("A3 時刻", math.sqrt(3) * 1.0e-4 / 1.0e3, 1.73e-7)
near("A3 エントロピー", -quad(lambda y: math.exp(-y * y / 2) / math.sqrt(2 * math.pi)
                       * (-y * y / 2 - 0.5 * math.log(2 * math.pi)), -30, 30)[0] * 2, 1 + math.log(2 * math.pi), 1e-8)
f = -q**2 / (2 * sq**2) - p**2 / (2 * s_**2)
zero("A4(c)", pb(f, Hs, [q], [p]) - (m * w**2 / s_**2 - 1 / (m * sq**2)) * q * p)
zero("A4(e)", sp.integrate(m * w**2 * q**2 / 2 * sp.exp(-B * m * w**2 * q**2 / 2), (q, -sp.oo, sp.oo))
     / sp.integrate(sp.exp(-B * m * w**2 * q**2 / 2), (q, -sp.oo, sp.oo)) - 1 / (2 * B))

ss, cc = sp.sin(w * t), sp.cos(w * t)
Fr = sp.Matrix([Fl[0], Fl[1] / (m * w)]) - sp.Matrix([[cc, ss], [-ss, cc]]) * sp.Matrix([q, p / (m * w)])
ok("A4(c) 縦軸を p/(m w) にすると回転", all(sp.simplify(e) == 0 for e in Fr))

# ---- 演習 B ----
z0 = np.array([1.0, 0.0, 0.0, 1.0])     # r, phi, rdot, phidot


def polar(t_, z):
    return [z[2], z[3], z[0] * z[3] ** 2, -2 * z[2] * z[3] / z[0]]


def fp(z):
    return solve_ivp(polar, (0, 2.0), z, rtol=1e-11, atol=1e-13).y[:, -1]


J = np.column_stack([(fp(z0 + h * e) - fp(z0 - h * e)) / (2 * h) for e in np.eye(4)])
near("B1 倍率 1/5", np.linalg.det(J), 0.20, 1e-5)
near("B2 倍率", math.exp(-5.0), 0.0067)
Q = sp.Function("Q")(t)
Lg = sp.exp(c * t / m) * (m * sp.diff(Q, t) ** 2 / 2 - k * Q**2 / 2)
eq = sp.diff(sp.diff(Lg, sp.diff(Q, t)), t) - sp.diff(Lg, Q)
zero("B2 L_gamma の方程式", eq - sp.exp(c * t / m) * (m * sp.diff(Q, t, 2) + c * sp.diff(Q, t) + k * Q))
Hg = sp.exp(-c * t / m) * p**2 / (2 * m) + sp.exp(c * t / m) * k * q**2 / 2
vv = sp.exp(-c * t / m) * p / m
zero("B2 H_gamma", p * vv - sp.exp(c * t / m) * (m * vv**2 / 2 - k * q**2 / 2) - Hg)
pn = p - dt * Wp(q)
ok("B3(1)", sp.expand(sp.Matrix([q + dt * pn / m, pn]).jacobian([q, p]).det() - 1) == 0)
near("B3(3)", (1 + 1e-4) ** 10000, 2.72, 1e-3)
zero("B3(4)", sp.Matrix([q + dt * p / m, p - dt * (k * q + c * p / m)]).jacobian([q, p]).det()
     - (1 - c * dt / m + k * dt**2 / m))
near("B3(4) 数値", 0.10 / 20, 5.0e-3, 1e-9)
zero("B3(4) 行列式の最小値", (1 - c * dt / m + k * dt**2 / m).subs(dt, c / (2 * k)) - (1 - c**2 / (4 * k * m)))
grid = np.linspace(1e-6, 0.05, 50001)
det4 = lambda m_, c_, k_, s: 1 - c_ * s / m_ + k_ * s**2 / m_
big = grid[np.abs(det4(0.20, 0.10, 20.0, grid)) > 1]
ok("B3(4) gamma^2 < 8km では gamma/k が境目", 0.10**2 < 8 * 20 * 0.20 and abs(big.min() - 5.0e-3) < 2e-6)
ok("B3(4) gamma^2 > 8km では gamma/k より小さい刻みでも増える", abs(det4(1.0, 4.0, 1.0, 2.0)) == 3.0)
qq = np.linspace(-2, 2, 40001)
for s, same in [(1.4, True), (1.5, False)]:     # a = b = m = 1。a dt^2 < 2m をみたす例とみたさない例
    shrink = np.abs(1 + s**2 * (-1 + 3 * qq**2)) < 1
    ok(f"B3(2) dt={s}: 縮む範囲と |q|<sqrt(a/3b) が{'一致' if same else '一致しない'}",
       np.array_equal(shrink, np.abs(qq) < math.sqrt(1 / 3)) == same)
ok("B4(3) 最短 82 s", min(a_ for a_ in range(1, 200) if (200 * a_) % 205 == 0) * 2.00 == 82)
near("B4(4) N=10 の年数", 1e9 * 2 / yr, 63, 0.01)
near("B4(4) N=20 の年数", 1e19 * 2 / yr, 6e11, 0.06)
rng = np.random.default_rng(20261225)
bad = 0
for _ in range(300):                      # B4(2) を N=3, K=5 で直接に確かめる
    al = 2 * np.pi * rng.random(2)
    kk = np.arange(1, 26)[:, None]
    dist = np.abs((kk * al + np.pi) % (2 * np.pi) - np.pi).max(axis=1)
    bad += dist.min() > 2 * np.pi / 5 + 1e-12
ok("B4(2) 鳩の巣（300通り）", bad == 0)
# B5: 随伴の作用
for name, f, want in [("q", q, p / m), ("p", p, -k * q - c * p / m), ("q^2", q**2, 2 * q * p / m),
                      ("qp", q * p, p**2 / m - k * q**2 - c * q * p / m),
                      ("p^2", p**2, -2 * k * q * p - 2 * c * p**2 / m + 2 * c * kT)]:
    gen = p / m * sp.diff(f, q) - k * q * sp.diff(f, p) - c / m * p * sp.diff(f, p) + c * kT * sp.diff(f, p, 2)
    zero(f"B5 モーメント {name}", gen - want)
near("B5 位置", math.sqrt(4.14e-21 / 1.0e-5), 2.0e-8, 0.02)

# ---- 演習 C ----
w0, al, a0 = sp.symbols("omega_0 alpha a_0", positive=True)
Jv = (q**2 + p**2) / 2
Hc = w0 * Jv + al * Jv**2 / 2
zero("C1 qdot", sp.diff(Hc, p) - (w0 + al * Jv) * p)
zero("C1 J は一定", pb(Jv, Hc, [q], [p]))
zero("C1 alpha=0 は普通のばね", (w0 * Jv).subs({q: sp.sqrt(m * w0) * q, p: p / sp.sqrt(m * w0)}, simultaneous=True)
     - p**2 / (2 * m) - m * w0**2 * q**2 / 2)
# C1(3): rho0 = (1+cos theta) を J で一様、f=q としたときの減衰（J<=1, alpha=1）
val = [abs(quad(lambda s: math.sqrt(2 * s) * math.cos(s * T_), 0, 1, limit=2000)[0]) for T_ in (0, 30, 300)]
ok("C1(3) リーマン・ルベーグの減衰", val[0] > 10 * val[1] > 10 * 3 * val[2])
# C2: 有限集合の置換で、int n_A = mu(U T^k A)
for _ in range(200):
    n_ = 12
    perm = rng.permutation(n_)
    AA = set(rng.choice(n_, rng.integers(1, 6), replace=False).tolist())
    tot, orb = 0, set()
    for y in AA:
        z, r_ = perm[y], 1
        orb.add(y)
        while int(z) not in AA:
            orb.add(int(z)); z = perm[z]; r_ += 1
        tot += r_
    assert tot == len(orb)
ok("C2(2) 置換 200 通り", True)
# C3: 1自由度。形式的な恒等式（被積分関数の差が発散の形）
R_ = sp.Function("rho", positive=True)(q, p)
V = sp.Function("U")(q)
HH = p**2 / (2 * m) + V
mu_ = HH + kT * sp.log(a0 * R_)
ww = p / m + kT * sp.diff(sp.log(R_), p)
zero("C3 d/dp(H+kT log)=w", sp.diff(mu_, p) - ww)
zero("C3 摩擦+打撃=div(gamma rho w)", sp.diff(c * R_ * ww, p) - sp.diff(c / m * p * R_, p) - c * kT * sp.diff(R_, p, 2))
lio = -pb(R_, HH, [q], [p])
zero("C3 リウヴィルの項は発散の形", lio * (mu_ + kT) + pb(R_ * mu_, HH, [q], [p]))
gq = sp.Function("g")(q)
r_ = gq * sp.exp(-B * p**2 / (2 * m))
zero("C3(4)", -pb(r_, HH, [q], [p]) + p / m * (sp.diff(gq, q) + B * gq * sp.diff(V, q)) * sp.exp(-B * p**2 / (2 * m)))

# ---- 演習 D ----
near("D1 log 面積", math.log(0.16 * math.pi), -0.69)
near("D1 角度の半幅", 0.4 / 1.2, 0.33, 0.02)
print(f"すべて一致（{count}件）")
