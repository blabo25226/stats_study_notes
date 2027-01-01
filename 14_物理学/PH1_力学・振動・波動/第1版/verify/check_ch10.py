"""第10章の本文と解答の数値・恒等式・反例を確かめる。不一致なら非0で終わる。乱数は使わない。

使い方: python verify/check_ch10.py
"""
import math
import sys

import numpy as np
import sympy as sp
from scipy.integrate import quad, solve_ivp

bad = []


def check(name, ok):
    print(("OK  " if ok else "NG  ") + name)
    if not ok:
        bad.append(name)


close = lambda a, b, tol: abs(a - b) <= tol

# 素朴な展開 u1
t = sp.symbols("t")
u0 = sp.cos(t)
u1 = -sp.Rational(3, 8) * t * sp.sin(t) + (sp.cos(3 * t) - sp.cos(t)) / 32
check("secular u1 eq", sp.simplify(sp.diff(u1, t, 2) + u1 + u0 ** 3) == 0 and u1.subs(t, 0) == 0 and sp.diff(u1, t).subs(t, 0) == 0)


# 周期の厳密な式と展開
def T(e):
    return 4 * quad(lambda p: (1 + e / 2 * (1 + math.sin(p) ** 2)) ** -0.5, 0, math.pi / 2, epsabs=1e-14)[0]


for e in (0.01, -0.01):
    w = 2 * math.pi / T(e)
    check(f"omega series e={e}", close(w, 1 + 3 * e / 8 - 21 * e * e / 256, 0.1 * abs(e) ** 3))
check("ex:10-freq", close(1 + 0.075 - 21 * 0.04 / 256, 1.0717, 5e-5) and close(1 / 1.0717, 0.933, 5e-4))
s = solve_ivp(lambda x, y: [y[1], -y[0] - 0.2 * y[0] ** 3], (0, T(0.2)), [1, 0], rtol=1e-12, atol=1e-12)
check("period by ODE", close(s.y[0, -1], 1, 1e-8) and close(s.y[1, -1], 0, 1e-8))
check("pendulum 90deg 18%", close(4 * quad(lambda p: (1 - 0.5 * math.sin(p) ** 2) ** -0.5, 0, math.pi / 2)[0] / (2 * math.pi), 1.18, 0.001))
t_ratio = 1 - 3 * 0.2 / 8 + 57 * 0.04 / 256
check("A1", close(t_ratio, 0.9339, 5e-5) and close(2 * math.pi / 10 * t_ratio, 0.587, 5e-4) and close(1 - t_ratio, 0.066, 5e-4))

# 摂動 C1: a1, a2
eps = sp.symbols("eps")
s_ = sp.symbols("s")
a1, a2 = -sp.Rational(1, 8), sp.Rational(7, 1536)
v1 = (sp.cos(s_) - sp.cos(3 * s_)) / 192
rhs2 = -a1 * sp.diff(v1, s_, 2) + a2 * sp.cos(s_) + sp.cos(s_) ** 2 * v1 / 2 - sp.cos(s_) ** 5 / 120
coef = sp.integrate(sp.expand(rhs2.rewrite(sp.exp) * sp.cos(s_).rewrite(sp.exp)), (s_, 0, 2 * sp.pi)) / sp.pi
check("C1 solvability", sp.simplify(coef) == 0)
om = sp.sqrt(1 + a1 * eps + a2 * eps ** 2).series(eps, 0, 3).removeO()
check("C1 omega", om == 1 - eps / 16 + eps ** 2 / 3072)
check("C1 period", sp.expand((1 / om).series(eps, 0, 3).removeO()) == 1 + eps / 16 + sp.Rational(11, 3072) * eps ** 2)

# 平均値
th = sp.symbols("th")
av = lambda f: sp.integrate(sp.expand(f), (th, 0, 2 * sp.pi)) / (2 * sp.pi)
check("averages", av(sp.sin(th) ** 2 * sp.cos(th) ** 2) == sp.Rational(1, 8) and av(sp.cos(th) ** 4) == sp.Rational(3, 8))
check("quadratic drag", close(quad(lambda x: abs(math.sin(x)) ** 3, 0, 2 * math.pi)[0] / (2 * math.pi), 4 / (3 * math.pi), 1e-12))
r = sp.symbols("r", positive=True)
ex = 4 / (1 + (400 - 1) * sp.exp(-sp.Rational(1, 10) * t))
rr = sp.sqrt(ex)
check("vdP averaged solution", all(close(float((sp.diff(rr, t) - 0.05 * rr * (1 - rr ** 2 / 4)).subs(t, x)), 0, 1e-12) for x in (0, 10, 50)))
check("A4", close(10 * math.log(133), 48.9, 0.05) and close(0.285 + 2 * 2.303, 4.891, 1e-9))

# 共鳴曲線の行列式の恒等式
a, b, nu, z, k = sp.symbols("a b nu z k")
D = nu ** 2 - 1 - sp.Rational(3, 4) * k * (a * a + b * b)
F1 = (-D * b - 2 * z * nu * a) / (2 * nu)
F2 = (D * a - 2 * z * nu * b) / (2 * nu)
J = sp.Matrix([F1, F2]).jacobian([a, b])
rho = sp.symbols("rho")
G = rho * ((nu ** 2 - 1 - sp.Rational(3, 4) * k * rho) ** 2 + 4 * z * z * nu * nu)
check("det J = G'/4nu^2", sp.simplify(J.det() * 4 * nu ** 2 - sp.diff(G, rho).subs(rho, a * a + b * b)) == 0)
check("trace J", sp.simplify(J.trace() + 2 * z) == 0)
# 跳躍の境目
p = sp.symbols("p", positive=True)
kk = sp.symbols("kk", positive=True)
y = 2 * p / sp.sqrt(3)
d0 = sp.sqrt(3) * p
check("fold point", sp.simplify(3 * y ** 2 - 4 * d0 * y + d0 ** 2 + p ** 2) == 0)
check("fold G", sp.simplify(4 * y / (3 * kk) * ((y - d0) ** 2 + p ** 2) - 32 * p ** 3 / (9 * sp.sqrt(3) * kk)) == 0)
nu0 = math.sqrt(1 + math.sqrt(3) * 2 * 0.02 * 1.035)
fc = math.sqrt(32 * (2 * 0.02 * nu0) ** 3 / (9 * math.sqrt(3) * 0.04))
check("f_c approx 0.060", close(fc, 0.060, 0.001))
check("f_c at nu=1 is 0.057", close(math.sqrt(32 * 0.04 ** 3 / (9 * math.sqrt(3) * 0.04)), 0.057, 5e-4))
nroot = lambda v: sum(1 for q in np.roots([(0.03) ** 2, -2 * 0.03 * (v * v - 1), (v * v - 1) ** 2 + (0.04 * v) ** 2, -0.01]) if abs(q.imag) < 1e-9 and q.real > 0)
check("three roots interval", [nroot(v) for v in (1.054, 1.058, 1.077, 1.081)] == [1, 3, 3, 1])
xa = math.sqrt(8 * 0.01 / (3 * math.sqrt(3) * 1e12))
check("B5", close(xa, 1.24e-7, 2e-9))

# 支点の式・A3・例
check("A3", close(math.sqrt(2 * 9.8 * 0.1), 1.4, 0.001) and close(1.4 / 0.005 / (2 * math.pi), 44.6, 0.1))
check("ex:10-kapitza", close(math.sqrt(2 * 9.8 * 0.2), 1.98, 0.001) and close(1.98 / 0.01 / (2 * math.pi), 31.5, 0.1))
check("mathieu h=0.1", close(4 * 0.025 / 1.0, 0.1, 1e-12))


# 反例 cex:10-kapitza
def trace_up(e, w=0.1):
    f = lambda t_, y_: [y_[1], (w * w - e * math.cos(t_)) * y_[0], y_[3], (w * w - e * math.cos(t_)) * y_[2]]
    q = solve_ivp(f, (0, 2 * math.pi), [1, 0, 0, 1], rtol=1e-11, atol=1e-13, method="DOP853").y[:, -1]
    return q[0] + q[3]


check("cex kapitza stable 0.15-0.43", all(abs(trace_up(e)) < 2 for e in np.linspace(0.15, 0.43, 15)))
check("cex kapitza unstable 0.5", abs(trace_up(0.5)) > 2 and 0.25 > 2 * 0.01 and close(math.sqrt(2) * 0.1, 0.141, 5e-4))


# B4 階段関数
def tr_step(h):
    w1, w2 = math.sqrt(1 + h), math.sqrt(1 - h)
    M = lambda w: np.array([[math.cos(w * math.pi / 2), math.sin(w * math.pi / 2) / w], [-w * math.sin(w * math.pi / 2), math.cos(w * math.pi / 2)]])
    P = M(w2) @ M(w1)
    form = 2 * math.cos(w1 * math.pi / 2) * math.cos(w2 * math.pi / 2) - (w1 / w2 + w2 / w1) * math.sin(w1 * math.pi / 2) * math.sin(w2 * math.pi / 2)
    assert abs(np.trace(P) - form) < 1e-12
    return float(np.trace(P))


for h in (0.02, 0.05):
    check(f"B4 h={h}", close(tr_step(h), -2 - h * h, 2 * h ** 4))

# B2
w0 = math.sqrt(9.8 / 2.5)
rate = w0 * (0.12 / 4 - 1 / 100)
check("B2", close(w0, 1.98, 0.001) and close(rate, 0.040, 0.001) and close(math.log(2) / rate, 17.5, 0.1))
# B2 の h=3 eta（線形化した係数の第1フーリエ成分）
eta = 1e-4
q = lambda x: (9.8 + 2.5 * eta * (2 * w0) ** 2 * math.cos(x)) / (2.5 * (1 + eta * math.cos(x)))
c1 = quad(lambda x: q(x) * math.cos(x), 0, 2 * math.pi)[0] / math.pi
check("B2 h=3eta", close(c1 / w0 ** 2 / eta, 3, 1e-6))

# B1
th0 = 0.3
e = -th0 ** 2 / 6
w = 1 + 3 * e / 8
check("B1", close(w, 1 - th0 ** 2 / 16, 1e-12))

# C3 の解と保存量
tt = sp.symbols("tt")
w_, c_, B0 = sp.symbols("w c B0", positive=True)
al = B0 / 2 * sp.tanh(c_ * B0 * tt / (4 * w_))
Bb = B0 / sp.cosh(c_ * B0 * tt / (4 * w_))
A_ = -sp.I * al
e1 = sp.diff(A_, tt) + sp.I * c_ / (8 * w_) * Bb ** 2
e2 = sp.diff(Bb, tt) + sp.I * c_ / (2 * w_) * A_ * Bb
check("C3 tanh solution", sp.simplify(e1.rewrite(sp.exp)) == 0 and sp.simplify(e2.rewrite(sp.exp)) == 0)
check("C3 fraction 93%", close(math.tanh(2) ** 2, 0.93, 0.005))

# 緩和振動
check("relaxation integral", close(quad(lambda x: x - 1 / x, 1, 2)[0], 1.5 - math.log(2), 1e-12))
check("period numbers", close(3 - 2 * math.log(2), 1.6137, 1e-4) and close(16.137 / 19.078, 1 - 0.154, 0.001) and close(19.078 / 16.137 - 1, 0.182, 0.001))

# 主不安定領域の跡（本文の式）
def tr_mathieu(h, D):
    Om = 2 + D
    f = lambda t_, y_: [y_[1], -(1 + h * math.cos(Om * t_)) * y_[0], y_[3], -(1 + h * math.cos(Om * t_)) * y_[2]]
    q_ = solve_ivp(f, (0, 2 * math.pi / Om), [1, 0, 0, 1], rtol=1e-12, atol=1e-13, method="DOP853").y[:, -1]
    return q_[0] + q_[3]


for h1, d1 in ((1.0, 0.0), (1.0, 0.8)):
    res = []
    for en in (0.02, 0.01):
        pred = -2 - math.pi ** 2 * en ** 2 * (h1 ** 2 / 16 - d1 ** 2 / 4)
        res.append(abs(tr_mathieu(en * h1, en * d1) - pred))
    check(f"tr formula h1={h1} d1={d1} (O(eps^3))", res[0] / res[1] > 6 and res[1] < 1e-5)

# thm:10-trace の C2: q<=0 の例
qf = lambda t_: -0.3 * (1 + math.cos(t_))
f = lambda t_, y_: [y_[1], -qf(t_) * y_[0], y_[3], -qf(t_) * y_[2]]
q_ = solve_ivp(f, (0, 2 * math.pi), [1, 0, 0, 1], rtol=1e-10, atol=1e-12).y[:, -1]
check("C2 example tr>2", q_[0] + q_[3] > 2)

# B4: 階段関数の基本波は sin 型で振幅 4/pi
sq = lambda x: 1.0 if x < math.pi else -1.0
bs = quad(lambda x: sq(x) * math.sin(x), 0, 2 * math.pi, points=[math.pi])[0] / math.pi
bc = quad(lambda x: sq(x) * math.cos(x), 0, 2 * math.pi, points=[math.pi])[0] / math.pi
check("B4 fundamental", close(bs, 4 / math.pi, 1e-10) and close(bc, 0, 1e-10))

# D1: 極小点の個数はアステロイドの内側で2、外側で1
TH = np.linspace(-math.pi, math.pi, 20000, endpoint=False)
ok, n_pts = True, 0
for kk_ in np.linspace(0.3, 4.0, 38):
    for al_ in np.linspace(0, math.pi / 2, 19):
        hh_ = 2 / kk_ ** 2
        lhs = abs(hh_ * math.cos(al_)) ** (2 / 3) + abs(hh_ * math.sin(al_)) ** (2 / 3)
        if abs(lhs - 1) < 0.03:
            continue
        V = -np.cos(TH) + kk_ ** 2 / 4 * np.sin(TH + al_) ** 2
        n_min = int(np.sum((V < np.roll(V, 1)) & (V < np.roll(V, -1))))
        ok &= n_min == (2 if lhs < 1 else 1)
        n_pts += 1
check(f"D1 astroid ({n_pts} points)", ok)

print("ALL PASS" if not bad else f"FAILED {bad}")
sys.exit(1 if bad else 0)
