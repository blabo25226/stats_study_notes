"""第4章の検算（SymPy）。本文と解答の恒等式、反例、数値を確かめる。乱数は使わない。

使い方: python verify/check_ch04.py   （不一致があれば AssertionError で非0終了）

(psi, tau, F) の組が準不変の条件をみたすことは、運動方程式を使わず、q(t) を任意の関数としたまま確かめる。
"""
import math
import platform

import sympy as sp

t, eps = sp.symbols("t epsilon", real=True)
m, k, g, V, Om, B, qe, kap, b, a, c, al, gam, M, l = sp.symbols("m k g V Omega B q_e kappa b a c alpha gamma M l", positive=True)
D = lambda f: sp.diff(f, t)
count = 0


def zero(e, what):
    global count
    # 展開してから整理して0にならない式（一般のべき）は、展開せずに整理する
    assert sp.simplify(sp.expand(e)) == 0 or sp.simplify(e) == 0, f"{what}: {sp.simplify(e)}"
    count += 1


def near(x, y, tol, what):
    global count
    assert abs(x - y) <= tol, f"{what}: {x} != {y} (許容 {tol})"
    count += 1


def fun(*names):
    q = [sp.Function(n)(t) for n in names]
    return q, [D(x) for x in q]


class Lag:
    """q, v を記号に置き換えて偏微分し、経路 q(t) に戻す"""

    def __init__(self, L, q):
        self.q, self.qd, self.L = q, [D(x) for x in q], L
        n = len(q)
        self.Q, self.W, self.T = sp.symbols(f"Q0:{n}"), sp.symbols(f"W0:{n}"), sp.Symbol("T")
        s = L.subs(dict(zip(self.qd, self.W)), simultaneous=True).subs(dict(zip(q, self.Q)), simultaneous=True)
        self.s = s.subs(t, self.T)
        self.p = [self.back(sp.diff(self.s, w)) for w in self.W]
        self.Lq = [self.back(sp.diff(self.s, x)) for x in self.Q]
        self.Lt = self.back(sp.diff(self.s, self.T))
        self.h = sum(v * p for v, p in zip(self.qd, self.p)) - L
        self.E = [D(p) - x for p, x in zip(self.p, self.Lq)]

    def back(self, e):
        return e.subs(self.T, t).subs(dict(zip(self.Q, self.q))).subs(dict(zip(self.W, self.qd)))

    def cal_D(self, psi, tau):
        return sum(ps * x + (D(ps) - v * D(tau)) * p for ps, x, v, p in zip(psi, self.Lq, self.qd, self.p)) + tau * self.Lt + self.L * D(tau)

    def charge(self, psi, tau, F):
        return sum(p * ps for p, ps in zip(self.p, psi)) - self.h * tau - F

    def noether(self, psi, tau, F, Q, what):
        """条件（任意の経路）、保存量の式、dQ/dt = sum E (psi - v tau)（任意の経路）"""
        psi, tau, F = [sp.sympify(x) for x in psi], sp.sympify(tau), sp.sympify(F)
        zero(self.cal_D(psi, tau) - D(F), what + "：準不変の条件")
        ch = self.charge(psi, tau, F)
        zero(ch - Q, what + "：保存量")
        zero(D(ch) - sum(e * (ps - v * tau) for e, ps, v in zip(self.E, psi, self.qd)), what + "：dQ/dt")
        return ch


# ---------- 補題（恒等式）と D の式。psi, tau は (q,v,t) の一般の関数。
# 式は L について線形なので、L = exp(k1 q1 + k2 q2 + k3 v1 + k4 v2 + k5 t)（k は任意の定数）で確かめる ----------
(q1, q2), (v1, v2) = fun("q1", "q2")
ks_ = sp.symbols("k1:6")
G = Lag(sp.exp(sum(kk * zz for kk, zz in zip(ks_, (q1, q2, v1, v2, t)))), [q1, q2])
P1, P2, T0 = [sp.Function(n)(q1, q2, v1, v2, t) for n in ("psi1", "psi2", "tau")]
lhs = G.cal_D([P1, P2], T0)
rhs = D(G.p[0] * P1 + G.p[1] * P2 - G.h * T0) - G.E[0] * (P1 - v1 * T0) - G.E[1] * (P2 - v2 * T0)
zero(sp.expand((lhs - rhs).doit()), "補題 恒等式")
# 作用の被積分関数を epsilon で微分すると D になる（具体的な L で確かめる）
s1 = sp.Symbol("s1")
(x,), (xd,) = fun("x")
Lx = lambda X, v, T: m * v**2 / 2 * sp.cos(X) - X**3 * T + v * X * T**2
ps, ta = x**2 * t + xd, sp.sin(t) * x
inner = Lx(x + eps * ps, (xd + eps * D(ps)) / (1 + eps * D(ta)), t + eps * ta) * (1 + eps * D(ta))
zero(sp.diff(inner, eps).subs(eps, 0) - Lag(Lx(x, xd, t), [x]).cal_D([ps], ta), "作用の1次の変化")
# (psi - v tau, 0, F - L tau) は同じ Q
zero(G.charge([P1, P2], T0, 0) - G.charge([P1 - v1 * T0, P2 - v2 * T0], sp.S(0), -G.L * T0), "表し方の自由")
# 命題：全微分だけの L の Q は 0（Lambda の具体例で確かめる）
lam_ex = q1**2 * q2 * sp.sin(t) + q2**3 * t
G3 = Lag(D(lam_ex), [q1, q2])
Fex = sp.diff(lam_ex, q1) * P1 + sp.diff(lam_ex, q2) * P2 + (q1**2 * q2 * sp.cos(t) + q2**3) * T0
zero(sp.expand((G3.cal_D([P1, P2], T0) - D(Fex)).doit()), "全微分の L の F")
zero(G3.charge([P1, P2], T0, Fex), "全微分の L の Q は 0")

# ---------- エネルギー関数 ----------
(r,), (rd,) = fun("r")
bead = Lag(m * (rd**2 + Om**2 * r**2) / 2, [r])
Eb = m * (rd**2 + Om**2 * r**2) / 2
zero(bead.h - (m * rd**2 / 2 - m * Om**2 * r**2 / 2), "ビーズの h")
zero(Eb - bead.h - Om * m * r**2 * Om, "ビーズ E - h = Omega J")
h0 = -0.5 * 0.020 * 25 * 0.01
near(h0, -2.5e-3, 1e-12, "ビーズ h")
near(h0 + 0.020 * 25 * 1.0, 0.50, 0.005, "ビーズ r=1 での E")
(xi,), (xid,) = fun("xi")
sx = Lag(m * xd**2 / 2 - k * (V * t - x)**2 / 2, [x])
sxi = Lag(m * (xid + V)**2 / 2 - k * xi**2 / 2, [xi])
zero(sx.h - (m * xd**2 / 2 + k * (V * t - x)**2 / 2), "ばね h（地面）")
assert sp.simplify(sx.Lt) != 0 and sp.simplify(sxi.Lt) == 0
zero(sxi.h - (m * xid**2 / 2 + k * xi**2 / 2 - m * V**2 / 2), "ばね h'（手）")
zero((sxi.h - (sx.h - m * V * xd)).subs(xi, x - V * t).doit(), "h' = E - m V xdot")
U = sp.Function("U")
mv = Lag(m * xd**2 / 2 - U(x - V * t), [x])
mv_D = mv.cal_D([V], sp.S(1))
zero(mv_D.doit(), "一緒に動く並進")
zero(mv.charge([V], 1, 0) - (V * m * xd - (m * xd**2 / 2 + U(x - V * t))), "Q = Vp - E")
# 動く坂：L は t を含まず、エネルギー関数は E - V p_x
bf = sp.Function("b_f")
hill = bf(xi)
ramp = Lag(m * ((xid + V)**2 + D(hill)**2) / 2 - m * g * hill, [xi])
zero(ramp.Lt, "坂の L は t を含まない")
zero((ramp.h - (m * ((xid + V)**2 + D(hill)**2) / 2 + m * g * hill - V * m * (xid + V))).doit(), "坂 h' = E - V p_x")
# 支点を上下に揺らす振り子
(tp,), (tpd,) = fun("theta_p")
yst = sp.Function("y_s")(t)
Kp = m * (l**2 * tpd**2 + 2 * l * D(yst) * tpd * sp.sin(tp) + D(yst)**2) / 2
Up = m * g * (yst - l * sp.cos(tp))
pw = tpd * sp.diff((Kp - Up).subs(tpd, sp.Symbol("w_p")), sp.Symbol("w_p")).subs(sp.Symbol("w_p"), tpd)
zero(Kp + Up - (pw - (Kp - Up)) - m * D(yst) * (D(yst) + l * tpd * sp.sin(tp)), "揺れる支点の振り子 E - h")

# ---------- 例 ----------
free = Lag(m * xd**2 / 2, [x])
free.noether([t], 0, m * x, m * xd * t - m * x, "ガリレイ変換")
(X, Y), (Xd, Yd) = fun("X", "Y")
mag = Lag(m * (Xd**2 + Yd**2) / 2 + qe * B / 2 * (X * Yd - Y * Xd), [X, Y])
Qx = mag.noether([1, 0], 0, qe * B / 2 * Y, m * Xd - qe * B * Y, "磁気的な並進 x")
Qy = mag.noether([0, 1], 0, -qe * B / 2 * X, m * Yd + qe * B * X, "磁気的な並進 y")
zero((m * (Xd**2 + Yd**2) / 2 - qe * B / 2 * (X * Yd - Y * Xd)) - (mag.h - qe * B / 2 * (X * Yd - Y * Xd)), "磁場 K+U = h - q v.A")
wc = qe * B / m
Qrot = m * (X * Yd - Y * Xd) + qe * B / 2 * (X**2 + Y**2)
mag.noether([-Y, X], 0, 0, Qrot, "B4(1) 回転")
mag2 = Lag(m * (Xd**2 + Yd**2) / 2 + qe * B * X * Yd, [X, Y])
mag2.noether([-Y, X], 0, qe * B / 2 * (X**2 - Y**2), Qrot, "B4(2) 回転")
mag2.noether([0, 1], 0, 0, m * Yd + qe * B * X, "A' での y の並進")
zero(mag2.L - mag.L - D(qe * B / 2 * X * Y), "B4(2) Lambda")
cx, cy = X + Yd / wc, Y - Xd / wc
zero(cx - Qy / (qe * B), "中心 X"); zero(cy + Qx / (qe * B), "中心 Y")
zero(qe * B / 2 * (cx**2 + cy**2 - (Xd**2 + Yd**2) / wc**2) - Qrot, "B4(3)")
# 2質点（3次元）：並進、回転、ガリレイ変換
n1, n2 = fun("x1", "y1", "z1"), fun("x2", "y2", "z2")
R1, R2, W1, W2 = sp.Matrix(n1[0]), sp.Matrix(n2[0]), sp.Matrix(n1[1]), sp.Matrix(n2[1])
m1, m2 = sp.symbols("m1 m2", positive=True)
e = sp.Matrix(sp.symbols("e1:4"))
two = Lag(m1 * W1.dot(W1) / 2 + m2 * W2.dot(W2) / 2 - al * (R1 - R2).dot(R1 - R2)**2, n1[0] + n2[0])
two.noether(list(e) * 2, 0, 0, e.dot(m1 * W1 + m2 * W2), "並進")
two.noether(list(e.cross(R1)) + list(e.cross(R2)), 0, 0, e.dot(m1 * R1.cross(W1) + m2 * R2.cross(W2)), "回転")
two.noether(list(t * e) * 2, 0, m1 * e.dot(R1) + m2 * e.dot(R2), t * e.dot(m1 * W1 + m2 * W2) - e.dot(m1 * R1 + m2 * R2), "ガリレイ 2質点")

# ---------- スケール変換 ----------
rv, rvd = fun("x", "y", "z")
R, W = sp.Matrix(rv), sp.Matrix(rvd)
rad = sp.sqrt(R.dot(R))
s = sp.Symbol("s", real=True)
kep = Lag(m * W.dot(W) / 2 + kap / rad, rv)
zero(kep.cal_D(list(2 * R), 3 * t) - kep.L, "ケプラーの拡大 D = L")
zero(kep.charge(list(2 * R), 3 * t, 0) - (2 * m * R.dot(W) - 3 * kep.h * t), "G")
assert any(sp.simplify(x) != 0 for x in kep.E)  # L は全微分でない
gen = Lag(m * W.dot(W) / 2 - al * R.dot(R)**(s / 2), rv)
zero(gen.cal_D(list(R), (1 - s / 2) * t) - (1 + s / 2) * gen.L, "s 次同次 D = (1+s/2) L")
near(0.25 * 8, 2, 0, "4倍の軌道の作用")

# ---------- A ----------
(x1, x2, th), (xd1, xd2, thd) = fun("x1", "x2", "theta")
A1c = Lag(m * (xd + a * t)**2 / 2, [x])
zero(A1c.h - m * (xd**2 - a**2 * t**2) / 2, "A1(c) h"); zero(A1c.Lt - m * a * (xd + a * t), "A1(c) L_t")
A1d = Lag((M + m) * xd**2 / 2 + m * l * xd * thd * sp.cos(th) + m * l**2 * thd**2 / 2 + m * g * l * sp.cos(th), [x, th])
zero(A1d.p[0] - ((M + m) * xd + m * l * thd * sp.cos(th)), "A1(d) p")
zero(A1d.h - (A1d.L + 0 - 2 * m * g * l * sp.cos(th)), "A1(d) h = K+U")
A2 = Lag(m1 * xd1**2 / 2 + m2 * xd2**2 / 2 - al * t**2 * sp.cos((x1 - x2) * (1 + t)), [x1, x2])
A2.noether([t, t], 0, m1 * x1 + m2 * x2, t * (m1 * xd1 + m2 * xd2) - m1 * x1 - m2 * x2, "A2")
near((180 * 0.5 * 10 - 60 * 3.0) / 180, 4.0, 1e-12, "A2(2)")
w = 1.60e-19 * 0.50 / 1.67e-27
near(w, 4.79e7, 5e4, "A3 omega_c"); near(1e6 / w, 0.021, 5e-4, "A3 中心"); near(1e6 - w * 0.015, 2.8e5, 5e3, "A3 ydot")
A4 = Lag(m * xd**2 / 2 - m * g * x, [x])
A4.noether([1], 0, -m * g * t, m * xd + m * g * t, "A4(1)")
A4.noether([t], 0, m * x - m * g * t**2 / 2, m * t * xd - m * x + m * g * t**2 / 2, "A4(3)")
z0, w0 = sp.symbols("z0 w0")
zero((m * t * xd - m * x + m * g * t**2 / 2).subs(x, z0 + w0 * t - g * t**2 / 2).doit() + m * z0, "A4(3) 値")

# ---------- B ----------
B1 = Lag(m * a**2 * (thd**2 + Om**2 * sp.sin(th)**2) / 2 + m * g * a * sp.cos(th), [th])
zero(B1.h - (m * a**2 * (thd**2 - Om**2 * sp.sin(th)**2) / 2 - m * g * a * sp.cos(th)), "B1 h")
E1 = m * a**2 * (thd**2 + Om**2 * sp.sin(th)**2) / 2 - m * g * a * sp.cos(th)
zero(E1 - B1.h - Om * m * a**2 * sp.sin(th)**2 * Om, "B1 E-h")
near(2 * 9.8 / (0.10 * 14**2) - 1, 0, 1e-12, "B1 cos"); near(0.020 * 0.01 * 196, 0.039, 5e-4, "B1 仕事")
near(0.020 * 9.8 * 0.10, 0.0196, 1e-12, "B1 mga"); near(0.5 * 0.020 * 0.01 * 196, 0.0196, 1e-12, "B1 K")
(rho, ph, z), (rhod, phd, zd) = fun("rho", "phi", "z")
heli = Lag(m * (rhod**2 + rho**2 * phd**2 + zd**2) / 2 - al * rho**2 * sp.cos((z - b * ph) / b), [rho, ph, z])
heli.noether([0, 1, b], 0, 0, m * rho**2 * phd + b * m * zd, "B2")
near(0.10 * 2.0 - 0.10 * 1.5, 0.050, 1e-12, "B2(5)")
inv = Lag(m * W.dot(W) / 2 - al / R.dot(R), rv)
inv.noether(list(R), 2 * t, 0, m * R.dot(W) - 2 * inv.h * t, "B3")
zero(D(m * R.dot(R) / 2) - m * R.dot(W), "B3(2)")
near(1 / math.sqrt(2), 0.71, 0.005, "B3 時刻")
(xs, ys, f), (xsd, ysd, fd) = fun("x", "y", "phi")
sled = Lag(m * (xsd**2 + ysd**2) / 2 + m * b**2 * fd**2 / 2, [xs, ys, f])
sled.noether([-ys, xs, 1], 0, 0, m * (xs * ysd - ys * xsd) + m * b**2 * fd, "B5 回転")
u0, o0, lam, c1, c2 = sp.symbols("u0 omega0 lambda c1 c2", positive=True)
path = {xs: c1 + u0 / o0 * sp.sin(o0 * t), ys: c2 - u0 / o0 * sp.cos(o0 * t), f: o0 * t}
on = lambda ex: ex.subs(path).doit()
lamv = m * u0 * o0
for E_, f_ in zip(sled.E, (-lamv * sp.sin(o0 * t), lamv * sp.cos(o0 * t), 0)):
    zero(on(E_) - f_, "B5 運動方程式")
zero(on(xs * sp.cos(f) + ys * sp.sin(f)) - c1 * sp.cos(o0 * t) - c2 * sp.sin(o0 * t), "B5(4)")
zero((on(m * (xs * ysd - ys * xsd) + m * b**2 * fd) - m * u0**2 / o0 - m * b**2 * o0).subs({c1: 0, c2: 0}), "B5 Jz")

# ---------- C1 ----------
p = m * W
J = R.cross(p)
ea, rp, ep = e.dot(R), R.dot(p), e.dot(p)
psi = 2 * ea * p - rp * e - ep * R
F = e.dot(p.cross(J)) + m * kap * ea / rad
Wv = p.cross(J) - m * kap * R / rad
zero(kep.cal_D(list(psi), sp.S(0)) - D(F), "C1(2) 条件")
zero(p.dot(psi) - F - e.dot(Wv), "C1(2) Q")
zero(R.dot(Wv) - (J.dot(J) - m * kap * rad), "C1(4) W.r")
zero(Wv.dot(Wv) - m**2 * kap**2 - 2 * m * kep.h * J.dot(J), "C1(4) |W|^2")
zero(Wv.dot(J), "C1(4) W.J")

# ---------- C2 ----------
a0, a1, a2, b0, b1 = sp.symbols("a0 a1 a2 b0 b1")
tau = a0 + a1 * t + a2 * t**2
pp, hh = m * xd, m * xd**2 / 2
QQ = free.charge([(a1 + 2 * a2 * t) * x / 2 + b0 + b1 * t], tau, m * (a2 * x**2 / 2 + b1 * x))
zero(free.cal_D([(a1 + 2 * a2 * t) * x / 2 + b0 + b1 * t], tau) - D(m * (a2 * x**2 / 2 + b1 * x)), "C2 条件")
N = pp * t - m * x
zero(QQ - (b0 * pp + b1 * N - a0 * pp**2 / (2 * m) - a1 * pp * N / (2 * m) - a2 * N**2 / (2 * m)), "C2(4)")
zero(sp.expand(QQ).coeff(a1) - (pp * x / 2 - hh * t), "C2(3) a1")
zero(sp.expand(QQ).coeff(a2) - (t * pp * x - hh * t**2 - m * x**2 / 2), "C2(3) a2")
C25 = Lag(m * xd**2 / 2 - al / x**2, [x])
zero(C25.cal_D([(a1 + 2 * a2 * t) * x / 2], tau) - D(m * a2 * x**2 / 2), "C2(5)")
zero(C25.cal_D([b0 + b1 * t], sp.S(0)) - m * b1 * xd - 2 * al * (b0 + b1 * t) / x**3, "C2(5) 並進は残らない")

# ---------- C3 ----------
co, si = sp.cos(Om * t), sp.sin(Om * t)
om0 = sp.Symbol("omega_0", positive=True)
XI, ET = X * co + Y * si, -X * si + Y * co
Us = m * om0**2 * (XI**2 - ET**2) / 2
zero(XI**2 - ET**2 - ((X**2 - Y**2) * sp.cos(2 * Om * t) + 2 * X * Y * sp.sin(2 * Om * t)), "C3(1) U")
sad = Lag(m * (Xd**2 + Yd**2) / 2 - Us, [X, Y])
sad.noether([-Om * Y, Om * X], 1, 0, Om * m * (X * Yd - Y * Xd) - (m * (Xd**2 + Yd**2) / 2 + Us), "C3(1)")
zero(-sad.Lt - 2 * m * om0**2 * Om * XI * ET, "C3(2)")
(xi, et), (xid, etd) = fun("xi", "eta")
rot = Lag(m * ((xid - Om * et)**2 + (etd + Om * xi)**2) / 2 - m * om0**2 * (xi**2 - et**2) / 2, [xi, et])
zero(rot.h - (m * (xid**2 + etd**2) / 2 + m * ((om0**2 - Om**2) * xi**2 - (om0**2 + Om**2) * et**2) / 2), "C3(3)")
zero(rot.L.subs({xi: XI, et: ET}).doit() - sad.L, "C3(3) L の書き換え")
zero(rot.E[0] / m - (D(xid) - 2 * Om * etd + (om0**2 - Om**2) * xi), "C3(4) xi")
zero(rot.E[1] / m - (D(etd) + 2 * Om * xid - (om0**2 + Om**2) * et), "C3(4) eta")
la = sp.Symbol("lambda")
zero((la**2 + om0**2 - Om**2) * (la**2 - om0**2 - Om**2) + 4 * Om**2 * la**2 - ((la**2 + Om**2)**2 - om0**4), "C3 特性方程式")
w0n = math.sqrt(2 * 9.8 * 0.010 / 0.10**2)
near(w0n, 4.4, 0.05, "C3 omega_0"); near(w0n / (2 * math.pi), 0.70, 0.006, "C3 回転数")

# ---------- D1 ----------
ex = sp.exp(gam * t / m)
Lg = Lag(ex * (m * xd**2 / 2 - k * x**2 / 2), [x])
zero(Lg.E[0] - ex * (m * D(xd) + gam * xd + k * x), "D1(b)")
zero(Lg.cal_D([sp.S(0)], sp.S(1)) - gam / m * Lg.L, "D1(c) 時間並進")
be = sp.Symbol("beta")
zero(Lg.cal_D([-be * x], sp.S(1)) - (gam / m - 2 * be) * Lg.L, "D1(c) beta")
Lg.noether([-gam / (2 * m) * x], 1, 0, -ex * (m * xd**2 / 2 + k * x**2 / 2 + gam * x * xd / 2), "D1(c)")
Uf = sp.Function("U")
LU = Lag(ex * (m * xd**2 / 2 - Uf(x)), [x])
dU = sp.diff(Uf(s1), s1).subs(s1, x)
zero((LU.cal_D([-gam / (2 * m) * x], sp.S(1)) - gam / (2 * m) * ex * (x * dU - 2 * Uf(x))).doit(), "D1(d)")
ks = 2 * gam**2 / (9 * m)
Lq = Lag(ex * (m * xd**2 / 2 - ks * x**2 / 2 - c * x**4), [x])
t3 = sp.exp(gam * t / (3 * m))
I = sp.exp(4 * gam * t / (3 * m)) * (m * (xd + gam * x / (3 * m))**2 / 2 + c * x**4)
Lq.noether([-gam / (3 * m) * t3 * x], t3, -gam**2 / (18 * m) * t3**4 * x**2, -I, "D1(d) 4次のばね")
acc = -(gam * xd + ks * x + 4 * c * x**3) / m
zero(D(I).subs(D(xd), acc), "D1(d) dI/dt = 0")
# 「限られる」：psi = sigma q/2 + beta、sigma = tau' - mu tau（v^2 の係数）を入れ、v^1 と v^0 の係数の両立条件を q のべきで見る
mu, y = sp.symbols("mu y", positive=True)
ta_, be_ = sp.Function("tau")(t), sp.Function("beta")(t)
sg = D(ta_) - mu * ta_
em = sp.exp(mu * t)
ps_ = sg * y / 2 + be_
Uy = k * y**2 / 2 + c * y**4
cond = sp.expand(sp.simplify((sp.diff(-(ps_ * sp.diff(Uy, y) + (D(ta_) + mu * ta_) * Uy), y) - D(em * m * D(ps_)) / em)))
zero(cond.coeff(y, 3) + 4 * c * (3 * D(ta_) - mu * ta_), "D1(d) y^3：3 tau' = mu tau")
zero(cond.coeff(y, 2) + 12 * c * be_, "D1(d) y^2：beta = 0")
zero(cond.coeff(y, 1).subs(ta_, sp.exp(mu * t / 3)).doit() - (-sp.Rational(2, 3) * k * mu + sp.Rational(4, 27) * m * mu**3) * sp.exp(mu * t / 3), "D1(d) y^1：k = 2 m mu^2/9")

print("Python", platform.python_version(), "SymPy", sp.__version__)
print(f"{count} 件の確認がすべて一致した")
