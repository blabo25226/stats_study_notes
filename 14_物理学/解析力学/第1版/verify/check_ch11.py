"""第11章（ポアソン括弧と正準変換）の本文と解答の式・数値の検算。

使い方: python check_ch11.py   （不一致があれば AssertionError で非0終了。乱数は種を固定）
証明の代わりにはならない。式の計算、反例、代入した数値だけを確かめる。
2つの振り子の数値実験と、演習 11.13 の変動の幅と点の数は sim_ch11.py にある。
"""
import math

import numpy as np
import sympy as sp

count = 0


def ok(name, cond):
    global count
    assert bool(cond), f"NG: {name}"
    count += 1
    print(f"ok  {name}")


def zero(name, expr):
    if isinstance(expr, sp.MatrixBase):
        ok(name, expr.applyfunc(sp.simplify) == sp.zeros(*expr.shape))
    else:
        ok(name, sp.simplify(expr) == 0)


def near(name, a, b, rel=1e-2):
    ok(f"{name}: {a:.6g} ~ {b:.6g}", abs(a - b) <= rel * abs(b))


def pb(f, g, qs, ps):
    return sp.expand(sum(sp.diff(f, a) * sp.diff(g, b) - sp.diff(f, b) * sp.diff(g, a) for a, b in zip(qs, ps)))


def Jm(n):
    return sp.Matrix(sp.BlockMatrix([[sp.zeros(n), sp.eye(n)], [-sp.eye(n), sp.zeros(n)]]))


def sympl(name, Z, qs, ps, lam=1):
    """M^T J M = lam J"""
    M = sp.Matrix(Z).jacobian(list(qs) + list(ps))
    J = Jm(len(qs))
    zero(name, M.T * J * M - lam * J)
    return M


def field(H, qs, ps):
    return [sp.diff(H, b) for b in ps] + [-sp.diff(H, a) for a in qs]


t, s = sp.symbols("t s", real=True)
m, w, g, k, c, kap, b, V0, Om, a0 = sp.symbols("m omega g k gamma kappa b V_0 Omega a_0", positive=True)
q, p, Q, P = sp.symbols("q p Q P", real=True)
x, y, z, px, py, pz = sp.symbols("x y z p_x p_y p_z", real=True)
R3, P3 = (x, y, z), (px, py, pz)
R2, P2 = (x, y), (px, py)

# ---- 11.1 定義と時間変化 ----
f, h, u = (sp.Function(n)(q, p) for n in "fhu")
grad = lambda F: sp.Matrix([sp.diff(F, q), sp.diff(F, p)])
zero("{f,h} = grad f^T J grad h", pb(f, h, [q], [p]) - (grad(f).T * Jm(1) * grad(h))[0])
Hb = pz**2 / (2 * m) + m * g * z
zero("落ちるボール {p,H} = -mg", pb(pz, Hb, R3, P3) + m * g)
zero("p + mgt は保存", pb(pz + m * g * t, Hb, R3, P3) + sp.diff(pz + m * g * t, t))

# ---- 11.2 ヤコビ恒等式 ----
q1, q2, p1, p2 = sp.symbols("q1 q2 p1 p2", real=True)
F1_, F2_, F3_ = (sp.Function(n)(q1, q2, p1, p2) for n in ("f", "g", "h"))
br = lambda a, d: pb(a, d, (q1, q2), (p1, p2))
zero("ヤコビ恒等式（n=2、任意の関数）", br(F1_, br(F2_, F3_)) + br(F2_, br(F3_, F1_)) + br(F3_, br(F1_, F2_)))
hc = q * p * (q**2 - p**2) / (q**2 + p**2)
hq0 = sp.simplify(sp.diff(hc, q).subs(q, 0)); hp0 = sp.simplify(sp.diff(hc, p).subs(p, 0))
ok("反例11.5: h_p(q,0)=q, h_q(0,p)=-p", sp.simplify(hp0 - q) == 0 and sp.simplify(hq0 + p) == 0)
ok("反例11.5: 和は 2", sp.diff(hp0, q) - sp.diff(hq0, p) == 2)
X3 = sp.symbols("x1:4", real=True)
A3 = sp.Matrix([X3[1], 0, 1])  # {x2,x3}'=x2, {x3,x1}'=0, {x1,x2}'=1
b3 = lambda f, h: sp.expand(A3.dot(sp.Matrix([sp.diff(f, v) for v in X3]).cross(sp.Matrix([sp.diff(h, v) for v in X3]))))
ok("反例11.5: 積の値", (b3(X3[0], X3[1]), b3(X3[1], X3[2]), b3(X3[2], X3[0])) == (1, X3[1], 0))
ok("反例11.5: 定数でない J では和が 1", b3(X3[0], b3(X3[1], X3[2])) + b3(X3[1], b3(X3[2], X3[0])) + b3(X3[2], b3(X3[0], X3[1])) == 1)
zero("{H,p}=mg, {H,p^2}=2mgp", sp.Matrix([pb(Hb, pz, R3, P3) - m * g, pb(Hb, pz**2, R3, P3) - 2 * m * g * pz]))
zero("{p, pt-mq} = m", pb(p, p * t - m * q, [q], [p]) - m)

# ---- 11.3 角運動量、円の中心、ケプラー ----
Jx, Jy, Jz = y * pz - z * py, z * px - x * pz, x * py - y * px
B3 = lambda a, d: pb(a, d, R3, P3)
zero("角運動量", sp.Matrix([B3(Jx, Jy) - Jz, B3(Jy, Jz) - Jx, B3(Jz, Jx) - Jy]))
B2 = lambda a, d: pb(a, d, R2, P2)
Ax, Ay = (sp.Function(n)(x, y) for n in ("A_x", "A_y"))
qe = sp.symbols("q_e", positive=True)
zero("{Pi_x,Pi_y} = q_e B（一般の A）", B2(px - qe * Ax, py - qe * Ay) - qe * (sp.diff(Ay, x) - sp.diff(Ax, y)))
U = sp.Function("U")(x, y)
for name, Pix, Piy in (("A=(0,Bx)", px, py - b * x), ("A=(-By,Bx)/2", px + b * y / 2, py - b * x / 2)):
    X, Y = x + Piy / b, y - Pix / b
    H = (Pix**2 + Piy**2) / (2 * m)
    zero(f"{name}: {{X,Y}} = -1/b", B2(X, Y) + 1 / b)
    zero(f"{name}: X,Y と Pi の括弧は 0", sp.Matrix([B2(X, Pix), B2(X, Piy), B2(Y, Pix), B2(Y, Piy)]))
    zero(f"{name}: 式(11.8)", sp.Matrix([B2(X, H + U) + sp.diff(U, y) / b, B2(Y, H + U) - sp.diff(U, x) / b]))
    zero(f"{name}: -bY は x へ、bX は y へ", sp.Matrix([B2(x, -b * Y) - 1, B2(y, -b * Y), B2(x, b * X), B2(y, b * X) - 1]))
    Lam = b / 2 * (X**2 + Y**2 - (Pix**2 + Piy**2) / b**2)
    zero(f"{name}: 演習11.5(4)", sp.Matrix([B2(Lam, H), B2(X, Lam) + Y, B2(Y, Lam) - X, B2(x, Lam) + y, B2(y, Lam) - x]))
    zero(f"{name}: Pi_x' = (b/m) Pi_y", sp.Matrix([B2(Pix, H) - b / m * Piy, B2(Piy, H) + b / m * Pix]))
ok("A=(0,Bx) では J_z は保存しない", sp.simplify(B2(Jz, (px**2 + (py - b * x)**2) / (2 * m))) != 0)
r = sp.sqrt(x**2 + y**2)
HK = (px**2 + py**2) / (2 * m) - kap / r
Wx, Wy = py * Jz - m * kap * x / r, -px * Jz - m * kap * y / r
pt12 = {x: 0.7, y: -0.4, px: 0.3, py: 0.5, m: 1.3, kap: 0.8}
rt = sp.sqrt(-2 * m * HK)
ok("演習11.12(5) の点で H<0", HK.subs(pt12) < 0)
for nm, F_, G_, T_ in (("{J_z,D_x}=D_y", Jz, Wx / rt, Wy / rt), ("{D_x,D_y}=J_z", Wx / rt, Wy / rt, Jz), ("{D_y,J_z}=D_x", Wy / rt, Jz, Wx / rt)):
    lhs = sum(sp.diff(F_, a) * sp.diff(G_, d) - sp.diff(F_, d) * sp.diff(G_, a) for a, d in zip(R2, P2))
    ok(f"演習11.12(5) {nm}（1点で数値的に）", abs(float((lhs - T_).subs(pt12))) < 1e-10)
e02 = (Wx**2 + Wy**2) / (m * kap)**2
zero("演習11.12(6) 長軸の長さ", 2 * Jz**2 / (m * kap) - (1 - e02) * kap / (-HK))
zero("ケプラーの括弧", sp.Matrix([B2(Jz, Wx) - Wy, B2(Jz, Wy) + Wx, B2(Wx, Wy) + 2 * m * HK * Jz, B2(Wx, HK), B2(Wy, HK)]))
zero("W^2 = m^2 kappa^2 + 2mH J^2", Wx**2 + Wy**2 - m**2 * kap**2 - 2 * m * HK * Jz**2)
zero("{p_y J, -p_x J} = -p^2 J", B2(py * Jz, -px * Jz) + (px**2 + py**2) * Jz)
G4 = sp.Matrix([HK, Jz, Wx, Wy]).jacobian([x, y, px, py]).subs({x: 0.7, y: -0.4, px: 0.3, py: 0.9, m: 1.3, kap: 0.8})
sv = np.linalg.svd(np.array(G4.evalf(), float), compute_uv=False)
ok("H,J,W の勾配は階数 3", sv[2] > 1e-3 and sv[3] < 1e-12)
D = sp.symbols("D", positive=True)  # -2mH
zero("H = -m kappa^2 / 2(J^2+D_x^2+D_y^2)", -m * kap**2 / (2 * ((m**2 * kap**2 - D * Q**2) / D + Q**2)) + D / (2 * m))

# ---- 11.4 正準変換 ----
th, rho = sp.symbols("theta rho", positive=True)
sympl("ばねの (theta,P) -> (q,p)", [sp.sqrt(2 * rho / (m * w)) * sp.sin(th), sp.sqrt(2 * m * w * rho) * sp.cos(th)], [th], [rho])
ok("(theta,半径) は不可", sp.simplify(sp.Matrix([rho * sp.sin(th), rho * sp.cos(th)]).jacobian([th, rho]).det()) == rho)
M2 = sp.Matrix(2, 2, sp.symbols("a:d"))
xs, ys = sp.sqrt(m * w) * q, p / sp.sqrt(m * w)
HO = p**2 / (2 * m) + m * w**2 * q**2 / 2
zero("ばねの円: H, x', y'", sp.Matrix([HO - w * (xs**2 + ys**2) / 2, pb(xs, HO, [q], [p]) - w * ys, pb(ys, HO, [q], [p]) + w * xs]))
zero("n=1: M^T J M = det M J", M2.T * Jm(1) * M2 - M2.det() * Jm(1))
Zv = [2 * q1, q2 / 2, p1, p2]
M = sp.Matrix(Zv).jacobian([q1, q2, p1, p2])
ok("反例11.12: det=1、括弧 2 と 1/2", M.det() == 1 and br(Zv[0], Zv[2]) == 2 and br(Zv[1], Zv[3]) == sp.Rational(1, 2))
Q1, Q2 = sp.symbols("Q1 Q2", real=True)
H2 = (p1**2 + p2**2) / 2 + (q1 - q2)**2 / 2
dPnew = [(-sp.diff(H2, v)).subs({q1: Q1 / 2, q2: 2 * Q2}) for v in (q1, q2)]
zero("反例11.12: P の方程式", sp.Matrix(dPnew) - sp.Matrix([-(Q1 / 2 - 2 * Q2), Q1 / 2 - 2 * Q2]))
ok("反例11.12: 混合微分が -2 と -1/2", (-sp.diff(dPnew[0], Q2), -sp.diff(dPnew[1], Q1)) == (-2, -sp.Rational(1, 2)))
uu, vv = sp.Matrix(sp.symbols("u1:5")), sp.Matrix(sp.symbols("v1:5"))
zero("影の面積の和", (uu.T * Jm(2) * vv)[0] - (uu[0] * vv[2] - uu[2] * vv[0] + uu[1] * vv[3] - uu[3] * vv[1]))
rng = np.random.default_rng(11)
Jn = np.array(Jm(2), float)
S = rng.normal(size=(4, 4)); S = S + S.T


def expm(A):
    E, T = np.eye(4), np.eye(4)
    for i in range(1, 60):
        T = T @ A / i; E = E + T
    return E


Mt = expm(0.5 * Jn @ S)
ok("定理11.13（線形）: exp(tJS) はシンプレクティック", np.abs(Mt.T @ Jn @ Mt - Jn).max() < 1e-12)
ok("式(11.11): M J M^T = J", np.abs(Mt @ Jn @ Mt.T - Jn).max() < 1e-12)
ok("摩擦があると発散 -gamma/m", sp.Matrix([p / m, -k * q - c * p / m]).jacobian([q, p]).trace() == -c / m)

# ---- 11.5 母関数 ----
a_, b_, c_, d_, e_ = (sp.MatrixSymbol(n, 2, 2).as_explicit() for n in "abcde")
I2, O2, J2 = sp.eye(2), sp.zeros(2), Jm(2)
blk = lambda A, B, C, E: sp.Matrix(sp.BlockMatrix([[A, B], [C, E]]))
DA, DB = blk(I2, O2, a_, b_), blk(O2, I2, -b_.T, -c_)
zero("式(11.17) 左", DA.T * J2 * DA - blk(a_ - a_.T, b_, -b_.T, O2))
zero("式(11.17) 右", DB.T * J2 * DB - blk(O2, b_, -b_.T, c_.T - c_))
DB2 = blk(O2, I2, d_, e_)
zero("定理11.14(2) の行列", DB2.T * J2 * DB2 - blk(O2, -d_.T, d_, e_ - e_.T))

F1 = m * w * q**2 * sp.cot(Q) / 2
zero("ばねの F1", sp.Matrix([sp.diff(F1, q) - m * w * q * sp.cot(Q), -sp.diff(F1, Q) - m * w * q**2 / (2 * sp.sin(Q)**2),
                          sp.diff(F1, q, Q) + m * w * q / sp.sin(Q)**2]))
qs_, ps_ = sp.sqrt(2 * rho / (m * w)) * sp.sin(th), sp.sqrt(2 * m * w * rho) * sp.cos(th)
zero("H = omega P", ps_**2 / (2 * m) + m * w**2 * qs_**2 / 2 - w * rho)
# 例11.17: q < 0 の側（pi < Q < 2 pi）でも、同じ F1 が式(11.20)を与える
for q0, Q0 in ((1.0, 0.7), (1.0, 2.5), (-1.0, 4.0), (-0.6, 5.9)):
    val = {m: 1.3, w: 0.8, q: q0, Q: Q0}
    p_, P_, mix = (float(E.subs(val)) for E in (sp.diff(F1, q), -sp.diff(F1, Q), sp.diff(F1, q, Q)))
    back = (math.sqrt(2 * P_ / (1.3 * 0.8)) * math.sin(Q0), math.sqrt(2 * 1.3 * 0.8 * P_) * math.cos(Q0))
    ok(f"例11.17: q={q0}, Q={Q0} で F1 と式(11.20)が一致", abs(mix) > 0.1 and P_ > 0 and abs(back[0] - q0) < 1e-12 and abs(back[1] - p_) < 1e-12)
near("P = E/omega", 0.50 / 10, 0.050); near("振れ幅", math.sqrt(2 * 0.050 / (1.0 * 10)), 0.10)


def check_F2(name, F2, qs, Ps, H, Qs, extra=None):
    """F2(q,P,t) が与える Q = Qs(q,t) について、Z の時間変化が H~ = H + F2_t の正準方程式に一致するか（P は q,p,t の式に解く）"""
    ps = sp.symbols(f"pp1:{len(qs) + 1}", real=True)
    sol = sp.solve([sp.diff(F2, a) - d for a, d in zip(qs, ps)], Ps, dict=True)[0]
    Pn = [sol[v] for v in Ps]
    Qn = [sp.diff(F2, v).subs(sol) for v in Ps]
    zero(f"{name}: Q", sp.Matrix(Qn) - sp.Matrix(Qs))
    Z = Qn + Pn
    sympl(f"{name}: 正準", Z, qs, ps)
    Hz = H(qs, ps)
    Ht_q = (H(qs, [sp.diff(F2, a) for a in qs]) + sp.diff(F2, t))  # (q,P,t) で書いた H~
    # H~(Q,P,t) の勾配を連鎖律で求める
    MQ = sp.Matrix(Qs).jacobian(qs)
    dHq = sp.Matrix([sp.diff(Ht_q, a) for a in qs]); dHP = sp.Matrix([sp.diff(Ht_q, v) for v in Ps])
    gradQ = MQ.T.inv() * dHq
    rhs = sp.Matrix(list(dHP) + list(-gradQ)).subs(sol)
    fl = field(Hz, qs, ps)
    zd = sp.Matrix([sp.diff(F, t) + sum(sp.diff(F, v) * d for v, d in zip(list(qs) + list(ps), fl)) for F in Z])
    zero(f"{name}: 方程式", zd - rhs)
    return Ht_q


Px, Py = sp.symbols("P_x P_y", real=True)
V1, V2 = sp.Function("V")(x), sp.Function("V")(x, y)
H1 = lambda q_, p_: p_[0]**2 / (2 * m) + V1
H22 = lambda q_, p_: (p_[0]**2 + p_[1]**2) / (2 * m) + V2
check_F2("恒等変換", x * P, [x], [P], H1, [x])
e1 = check_F2("動く座標", (x - V0 * t) * P, [x], [P], H1, [x - V0 * t])
zero("動く座標: H - V0 P", e1 - (P**2 / (2 * m) + V1 - V0 * P))
rx, ry = x * sp.cos(Om * t) + y * sp.sin(Om * t), -x * sp.sin(Om * t) + y * sp.cos(Om * t)
FR = rx * Px + ry * Py
e2 = check_F2("回る座標", FR, [x, y], [Px, Py], H22, [rx, ry])
zero("回る座標: H - Omega J_z", sp.diff(FR, t) + Om * (rx * Py - ry * Px))
zero("回る座標: J_z は同じ形", (x * sp.diff(FR, y) - y * sp.diff(FR, x)) - (rx * Py - ry * Px))
zero("回る座標: r' の時間微分", sp.Matrix([sp.diff(rx, t) - Om * ry, sp.diff(ry, t) + Om * rx]))
xt, yt = sp.Function("x")(t), sp.Function("y")(t)
rxt, ryt = xt * sp.cos(Om * t) + yt * sp.sin(Om * t), -xt * sp.sin(Om * t) + yt * sp.cos(Om * t)
zero("回る座標: P_x = m(dx'/dt - Omega y')", sp.diff(xt, t) * sp.cos(Om * t) + sp.diff(yt, t) * sp.sin(Om * t) - (sp.diff(rxt, t) - Om * ryt))
La = sp.Function("Lambda")(x, t)
check_F2("ゲージ", x * P - La, [x], [P], H1, [x])
psi = sp.exp(x) + t * x
check_F2("点変換の例 psi=e^x+tx", psi * P, [x], [P], H1, [psi])

# ---- 11.6 生成関数 ----
e = sp.Matrix(sp.symbols("e1:4", real=True)); rv, pv = sp.Matrix(R3), sp.Matrix(P3)
B3v = lambda G: (sp.Matrix([B3(v, G) for v in R3]), sp.Matrix([B3(v, G) for v in P3]))
G = e.dot(pv * t - m * rv)
zero("ガリレイのずれ", sp.Matrix.vstack(B3v(G)[0] - t * e, B3v(G)[1] - m * e))
r3 = sp.sqrt(x**2 + y**2 + z**2)
W3 = pv.cross(rv.cross(pv)) - m * kap * rv / r3
zero("{r, e.W} = psi（第4章）", B3v(e.dot(W3))[0] - (2 * e.dot(rv) * pv - rv.dot(pv) * e - e.dot(pv) * rv))
# 2質点の10個の保存量: 括弧は10個と定数の中に閉じる
rs = [sp.Matrix(sp.symbols(f"x{i} y{i} z{i}", real=True)) for i in (1, 2)]
pps = [sp.Matrix(sp.symbols(f"u{i} v{i} w{i}", real=True)) for i in (1, 2)]
ms = sp.symbols("m1 m2", positive=True)
d2 = sum((rs[0][i] - rs[1][i])**2 for i in range(3))
Hn = sum((pps[i].dot(pps[i])) / (2 * ms[i]) for i in range(2)) + k * d2 / 2 + d2**2
PT = pps[0] + pps[1]; MR = ms[0] * rs[0] + ms[1] * rs[1]; JT = rs[0].cross(pps[0]) + rs[1].cross(pps[1]); GT = PT * t - MR
Bn = lambda a, d: pb(a, d, list(rs[0]) + list(rs[1]), list(pps[0]) + list(pps[1]))
MM = ms[0] + ms[1]
ep = sp.LeviCivita
res = []
for i in range(3):
    res += [Bn(PT[i], Hn), Bn(JT[i], Hn), Bn(GT[i], Hn) + PT[i]]
    for j in range(3):
        res += [Bn(PT[i], PT[j]), Bn(GT[i], GT[j]), Bn(PT[i], GT[j]) - (MM if i == j else 0)]
        for name, V in (("J", JT), ("P", PT), ("G", GT)):
            res.append(Bn(JT[i], V[j]) - sum(ep(i, j, l) * V[l] for l in range(3)))
zero("10個の保存量の括弧", sp.Matrix(res))
lam = sp.symbols("lambda", positive=True)
sympl("ケプラーの拡大は M^T J M = lambda J", [lam**2 * x, lam**2 * y, px / lam, py / lam], R2, P2, lam)
# 反例11.22: 時刻を変えない拡大では、Z' = lambda^3 J grad H(Z) になる
Zk = [lam**2 * x, lam**2 * y, px / lam, py / lam]
fK = field(HK, R2, P2)
zdK = sp.Matrix([sum(sp.diff(F, v_) * d for v_, d in zip(R2 + P2, fK)) for F in Zk])
atZ = lambda F: F.subs(dict(zip(R2 + P2, Zk)), simultaneous=True)
zero("反例11.22: ケプラーの拡大の方程式", zdK - lam**3 * sp.Matrix([atZ(F) for F in fK]))
fO = field(p**2 / (2 * m) + m * w**2 * q**2 / 2, [q], [p])
zero("反例11.22: ばねの拡大は、時刻を変えずに解を解に移す", sp.Matrix([lam * F - F.subs({q: lam * q, p: lam * p}, simultaneous=True) for F in fO]))
zero("反例11.22: ばねの拡大の括弧", pb(lam * q, lam * p, [q], [p]) - lam**2)
zero("ガリレイ: {e.P, G} = M", pb(p1 + p2, t * (p1 + p2) - ms[0] * q1 - ms[1] * q2, (q1, q2), (p1, p2)) - MM)
zero("動く座標: J grad R = (-V0, 0)", Jm(1) * sp.Matrix([sp.diff(-V0 * P, Q), sp.diff(-V0 * P, P)]) - sp.Matrix([-V0, 0]))
# 11.7節: q^ = q を掛ける、p^ = -i hbar d/dq
hb = sp.symbols("hbar", positive=True); ps1 = sp.Function("psi")(q)
ph = lambda F: -sp.I * hb * sp.diff(F, q)
zero("[q^, p^] = i hbar", q * ph(ps1) - ph(q * ps1) - sp.I * hb * ps1)
# 定理11.19(2): 式(11.22) を G = p t - m q, H = p^2/2m で確かめる（ずらした解も解）
z0q, z0p = sp.symbols("q0 p0", real=True)
yq, yp = z0q + z0p * t / m + s * t, z0p + s * m
zero("ガリレイでずらした解も解", sp.Matrix([sp.diff(yq, t) - yp / m, sp.diff(yp, t)]))

# ---- 11.8 数値解法 ----
T = sp.MatrixSymbol("T", 2, 2).as_explicit()
sh = blk(I2, O2, T, I2)
zero("演習11.11(1)", sh.T * J2 * sh - blk(T - T.T, I2, -I2, O2))
tau, dt = sp.symbols("tau Delta", positive=True)
dr = blk(I2, tau * I2, O2, I2)
zero("q だけをずらす写像", dr.T * J2 * dr - J2)
Ss = sp.Matrix(4, 4, lambda i, j: sp.Symbol(f"s{min(i, j)}{max(i, j)}"))
ME = sp.eye(4) + dt * J2 * Ss
zero("演習11.11(3)", (ME.T * J2 * ME - J2 - dt**2 * Ss * J2 * Ss).applyfunc(sp.expand))
Sn = np.array(S, float)
for h_ in (0.1, 0.7):
    A_ = h_ / 2 * Jn @ Sn
    MC = np.linalg.solve(np.eye(4) - A_, np.eye(4) + A_)
    ok(f"演習11.11(4) 中点を使う方法 dt={h_}", np.abs(MC.T @ Jn @ MC - Jn).max() < 1e-10)
Sp = sp.diag(m * w**2, 1 / m)
zero("演習11.11(6)", (sp.eye(2) + dt * Jm(1) * Sp).det() - (1 + w**2 * dt**2))
v = sp.symbols("vartheta", positive=True)
A1 = v * Jm(1)
RK = sp.eye(2) + A1 + A1**2 / 2 + A1**3 / 6 + A1**4 / 24
zero("ばねのルンゲ・クッタ法の行列式", RK.det() - (1 - v**6 / 72 + v**8 / 576))
# 演習11.11(5): ∮ sum p dq = -∬ u^T J v を、曲がった曲面で数値的に
al = np.linspace(0, 2 * math.pi, 4001)


def surf(a, b_):
    return np.array([a + 0.3 * b_**2, b_ - 0.2 * a * b_, 0.5 * b_ + a**2 / 3, 0.4 * a - b_ * a])


Zc = surf(np.cos(al), np.sin(al))
line = sum(np.sum((Zc[2 + i, 1:] + Zc[2 + i, :-1]) / 2 * np.diff(Zc[i])) for i in range(2))
aa, bb = sp.symbols("aa bb", real=True)
Zs = sp.Matrix([aa + sp.Rational(3, 10) * bb**2, bb - aa * bb / 5, bb / 2 + aa**2 / 3, sp.Rational(2, 5) * aa - aa * bb])
integ = -(Zs.diff(aa).T * J2 * Zs.diff(bb))[0]
rr, tt = sp.symbols("rr tt", positive=True)
area = sp.integrate(sp.integrate(sp.expand(integ.subs({aa: rr * sp.cos(tt), bb: rr * sp.sin(tt)}) * rr), (rr, 0, 1)), (tt, 0, 2 * sp.pi))
near("演習11.11(5) 線積分と面積分", line, float(area), 1e-4)

# ---- 演習 A, B ----
f1, f2 = pz + m * g * t, z - pz * t / m - g * t**2 / 2
zero("演習11.1(1)(3)", sp.Matrix([B3(f2, Hb) + sp.diff(f2, t), B3(f1, f2) + 1]))
near("演習11.1 速さ", (0.030 + 0.15 * 9.8) / 0.15, 10); near("演習11.1 高さ", 6.5 - 0.030 / 0.15 - 4.9, 1.4)
F0 = sp.symbols("F_0", real=True)
b1 = lambda a, d: pb(a, d, [q], [p])
ok("演習11.2(a)-(d)", (b1(p, q), b1(q, p / m), b1(lam * q, p / lam), b1(q, p + F0 * t)) == (-1, 1 / m, 1, 1))
sympl("演習11.2(e)", [2 * q1, q2, p1 / 2, p2], (q1, q2), (p1, p2))
Mf = sp.Matrix([q1, q2, p1 + q2, p2]).jacobian([q1, q2, p1, p2])
ok("演習11.2(f)", Mf.det() == 1 and br(p1 + q2, p2) == 1)
Hg = sp.Function("H")
QQ, PP = sp.symbols("QQ PP", real=True)
Hq, Hp = sp.symbols("Hq Hp")
hh = q**3 * p + q * p**2 + sp.cos(q) * p  # 試しの H
zero("演習11.2(g)", sp.Matrix([
    -sp.diff(hh, q) - sp.diff(-hh.subs({q: PP, p: QQ}, simultaneous=True), PP).subs({QQ: p, PP: q}, simultaneous=True),
    sp.diff(hh, p) + sp.diff(-hh.subs({q: PP, p: QQ}, simultaneous=True), QQ).subs({QQ: p, PP: q}, simultaneous=True),
    sp.diff(hh, p) - sp.diff(hh.subs(p, m * PP) / m, PP).subs(PP, p / m),
    -sp.diff(hh, q) / m + sp.diff(hh.subs(p, m * PP) / m, q).subs(PP, p / m)]))
ht = hh.subs({q: QQ, p: PP - F0 * t}, simultaneous=True) - F0 * QQ
zero("演習11.2(h)", sp.Matrix([sp.diff(hh, p) - sp.diff(ht, PP).subs({QQ: q, PP: p + F0 * t}), -sp.diff(hh, q) + F0 + sp.diff(ht, QQ).subs({QQ: q, PP: p + F0 * t})]))
Fe = (x - a0 * t**2 / 2) * (P + m * a0 * t)
e3 = check_F2("演習11.3", Fe, [x], [P], lambda q_, p_: p_[0]**2 / (2 * m), [x - a0 * t**2 / 2])
zero("演習11.3(2)", e3 - (P**2 / (2 * m) + m * a0 * (x - a0 * t**2 / 2) - m * a0**2 * t**2 / 2))
zero("演習11.4", sp.Matrix([B3(x, Jz) + y, B3(y, Jz) - x, B3(px, Jz) + py, B3(py, Jz) - px, B3(x**2 + y**2, Jz), B3(px**2 + py**2, Jz), B3(x * px + y * py, Jz)]))
H3 = (px**2 + py**2 + pz**2) / (2 * m) + m * g * z
zero("演習11.4(4)", sp.Matrix([B3(Jx, H3) + m * g * y, B3(Jy, H3) - m * g * x, B3(Jz, H3)]))
near("演習11.5(5) E/B", 1.0e3 / 0.50, 2.0e3)
Mt_ = ms[0] + ms[1]
RC, qr, Pc, pr = (ms[0] * q1 + ms[1] * q2) / Mt_, q1 - q2, p1 + p2, (ms[1] * p1 - ms[0] * p2) / Mt_
sympl("演習11.6(2)", [RC, qr, Pc, pr], (q1, q2), (p1, p2))
mu = ms[0] * ms[1] / Mt_
zero("演習11.6(3)", p1**2 / (2 * ms[0]) + p2**2 / (2 * ms[1]) - Pc**2 / (2 * Mt_) - pr**2 / (2 * mu))
zero("演習11.6(4)", br(RC, p1) - ms[0] / Mt_)
near("演習11.6(5)", math.sqrt(12 / 0.75), 4.0)
be = c / (2 * m)
e4 = check_F2("演習11.7", sp.exp(be * t) * x * P, [x], [P], lambda q_, p_: sp.exp(-c * t / m) * p_[0]**2 / (2 * m) + sp.exp(c * t / m) * k * q_[0]**2 / 2, [sp.exp(be * t) * x])
Qx = sp.exp(be * t) * x
zero("演習11.7(1)", e4 - (P**2 / (2 * m) + k * Qx**2 / 2 + c / (2 * m) * Qx * P))
qt = sp.Function("q")(t); vd = sp.diff(qt, t)
HT = sp.exp(c * t / m) * (m * vd**2 / 2 + k * qt**2 / 2 + c * qt * vd / 2)
zero("演習11.7(2) 保存", sp.diff(HT, t).subs(sp.diff(qt, t, 2), -(c * vd + k * qt) / m))
near("演習11.7(4) Omega", math.sqrt(100 - 0.0625), 9.997, 1e-4); near("演習11.7(4) 差", 1 - math.sqrt(1 - 0.000625), 0.0003, 0.1)
for sg, Us in ((-2, k / (x**2 + y**2 + z**2)), (-1, -kap / r3), (2, k * (x**2 + y**2 + z**2) / 2)):
    Kk = pv.dot(pv) / (2 * m)
    zero(f"演習11.8(2) sigma={sg}", B3(rv.dot(pv), Kk + Us) - (2 * Kk - sg * Us))
Hx, Hy = px**2 / (2 * m) + m * w**2 * x**2 / 2, py**2 / (2 * m) + m * w**2 * y**2 / 2
S1, S2, S3 = (Hx - Hy) / (2 * w), (px * py / m + m * w**2 * x * y) / (2 * w), Jz / 2
zero("演習11.9", sp.Matrix([B2(S1, S2) - S3, B2(S2, S3) - S1, B2(S3, S1) - S2, S1**2 + S2**2 + S3**2 - ((Hx + Hy) / (2 * w))**2,
                         B2(S1, Hx + Hy), B2(S2, Hx + Hy), B2(S3, Hx + Hy), B2(Hx, S2) - w * S3]))
rh = sp.symbols("r_h", positive=True)
circ = {x: rh, y: 0, px: 0, py: m * w * rh}
zero("演習11.9(5) 円運動", sp.Matrix([S1.subs(circ), S2.subs(circ), S3.subs(circ) - (Hx + Hy).subs(circ) / (2 * w)]))
k2 = sp.symbols("k2", positive=True)
Han = Hx + py**2 / (2 * m) + k2 * y**2 / 2
ok("演習11.9(6) 強さが違うと J_z は保存しない、Hx は保存", sp.simplify(B2(Jz, Han)) != 0 and B2(Hx, Han) == 0)

# ---- 演習 D1 ----
Mv = sp.Matrix([[1 - v**2 / 2, v], [-v * (1 - v**2 / 4), 1 - v**2 / 2]])
kick = sp.Matrix([[1, 0], [-v / 2, 1]]); drift = sp.Matrix([[1, v], [0, 1]])
zero("D1(a) 1歩の行列", kick * drift * kick - Mv)
E2 = sp.diag(1 - v**2 / 4, 1)
zero("D1(a) 保たれる2次式", Mv.T * E2 * Mv - E2)
Uq = sp.Function("U")(q); Kp = p**2 / (2 * m)
zero("D1(b)", b1(Kp, b1(Kp, Uq)) / 12 - b1(Uq, b1(Uq, Kp)) / 24 - (p**2 * sp.diff(Uq, q, 2) / (12 * m**2) - sp.diff(Uq, q)**2 / (24 * m)))
# 11.8節: 単位付きの H を m g l で割ると、無次元の H になる
el, CC, a1, a2, u1, u2 = sp.symbols("ell C a1 a2 u1 u2", positive=True)
Pu = m * el**2 * sp.sqrt(g / el)
Hd = ((Pu * u1)**2 + (Pu * u2)**2) / (2 * m * el**2) + m * g * el * (2 - sp.cos(a1) - sp.cos(a2)) + CC * (a1 - a2)**2 / 2
zero("2つの振り子の無次元化", Hd / (m * g * el) - ((u1**2 + u2**2) / 2 + 2 - sp.cos(a1) - sp.cos(a2) + CC / (m * g * el) * (a1 - a2)**2 / 2))
zero("D1(b) 係数の比", sp.series((1 - v**2 / 12) / (1 + v**2 / 6), v, 0, 4).removeO() - (1 - v**2 / 4))

print(f"すべて一致（{count}件）")
