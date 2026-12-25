"""MB1 第7章の本文と解答の数値・恒等式の検算。不一致なら非0で終わる。乱数はシード0の母数の抽出にだけ使う。"""
import math

import numpy as np
import sympy as sp
from scipy.integrate import quad, solve_ivp
from scipy.special import ai_zeros

n_ok = 0


def ok(cond, msg):
    global n_ok
    assert cond, msg
    n_ok += 1


def close(a, b, tol, msg):
    ok(abs(a - b) <= tol, f"{msg}: {a} != {b}")


def pos_roots(coeffs, lo=0.0):
    r = np.roots(coeffs)
    return sorted(z.real for z in r if abs(z.imag) < 1e-7 and z.real > lo)


# ---- 7.2 自己活性化 ----
x = sp.symbols("x", positive=True)
h = x**2 / (1 + x**2)
A = (1 + x**2) ** 2 / (2 * x)
S = x * (1 - x**2) / 2
a_, s_ = sp.symbols("a s")
f = s_ + a_ * h - x
ok(sp.simplify(f.subs({a_: A, s_: S})) == 0, "fold f=0")
ok(sp.simplify(sp.diff(f, x).subs(a_, A)) == 0, "fold f_x=0")
ok(sp.simplify(sp.diff(f, x, 2).subs(a_, A) - (1 - 3 * x**2) / (x * (1 + x**2))) == 0, "f_xx")
xc = 1 / sp.sqrt(3)
ac, sc = 8 * sp.sqrt(3) / 9, sp.sqrt(3) / 9
ok(sp.simplify(A.subs(x, xc) - ac) == 0 and sp.simplify(S.subs(x, xc) - sc) == 0, "cusp")
ok(sp.simplify(sp.diff(f, x, 3).subs({a_: ac, x: xc}) + sp.Rational(9, 2)) == 0, "f_xxx")
ok(sp.simplify(h.subs(x, xc) - sp.Rational(1, 4)) == 0, "h(xc)")
ok(sp.simplify(sp.diff(h, x).subs(x, xc) - 3 * sp.sqrt(3) / 8) == 0, "h'(xc)")
ok(sp.simplify(sp.diff(h, x, 3).subs(x, xc) + 81 / (16 * sp.sqrt(3))) == 0, "h'''(xc)")
close(float(ac), 1.540, 5e-4, "ac")
ok(A.subs(x, sp.Rational(1, 3)) == sp.Rational(50, 27), "a=50/27")
ok(S.subs(x, sp.Rational(1, 3)) == sp.Rational(4, 27), "s_on=4/27")
ok(sp.expand((x - sp.Rational(1, 3)) * (x**3 + x**2 / 3 + 19 * x / 9 - 3)
             - (x**4 + 2 * x**2 - sp.Rational(100, 27) * x + 1)) == 0, "因数分解")
x2 = pos_roots([1, 1 / 3, 19 / 9, -3])[0]
close(x2, 0.919, 5e-4, "x2")
close(x2 * (1 - x2**2) / 2, 0.071, 5e-4, "s_off")


def equil(s, a):
    # s + a x^2/(1+x^2) - x = 0  <=>  x^3 - (s+a) x^2 + x - s = 0
    return pos_roots([1, -(s + a), 1, -s])


def folds(a):
    r = [z for z in pos_roots([1, 0, 2, -2 * a, 1])]
    return r


rng = np.random.default_rng(0)  # 格子の代わりに固定シードで母数を選ぶ
cnt = 0
for _ in range(3000):
    a, s = rng.uniform(0.2, 3.5), rng.uniform(0.001, 0.4)
    if a <= float(ac):
        expect = 1
    else:
        x1_, x2_ = folds(a)
        on, off = x1_ * (1 - x1_**2) / 2, x2_ * (1 - x2_**2) / 2
        if min(abs(s - on), abs(s - off)) < 1e-4:
            continue
        expect = 3 if off < s < on else 1
    ok(len(equil(s, a)) == expect, f"count a={a} s={s}")
    cnt += 1
ok(cnt > 2900, "count samples")
# 指数1では正の平衡点は1つ
for a in (0.5, 2.0, 10.0):
    for s in (0.01, 0.5, 3.0):
        ok(len(pos_roots([1, 1 - a - s, -s])) == 1, "n=1")

# ---- 7.3 パルス ----
a = 2.5
rm, rp = 0.5, 2.0
x1_ = folds(a)[0]
son = x1_ * (1 - x1_**2) / 2
close(son, 0.105, 5e-4, "son a=2.5")


def q(y, a=2.5):
    return a * y * y / (1 + y * y) - y


Tstar = quad(lambda y: 1 / (0.2 + q(y)), 0, rm)[0]
close(Tstar, 4.0, 0.05, "T* s1=0.2")


def pulse(a, s1, T, tend=400.0):
    k = dict(rtol=1e-10, atol=1e-12)
    y1 = solve_ivp(lambda t, y: s1 + q(y, a), (0, T), [0.0], **k).y[0, -1]
    return y1, solve_ivp(lambda t, y: q(y, a), (T, T + tend), [y1], **k).y[0, -1]


for T, high in ((Tstar - 0.05, False), (Tstar + 0.05, True)):
    end = pulse(2.5, 0.2, T)[1]
    ok(abs(end - (rp if high else 0)) < 1e-4, f"pulse T={T}: {end}")
ok(pulse(2.5, 0.10, 1000)[1] < 1e-4, "弱い入力は残らない")
ok(pulse(1.8, 1.0, 100)[1] < 1e-4, "a<2 は残らない")
# B2
for s1 in (0.13, 0.2, 0.4, 2.0):
    T = quad(lambda y: 1 / (s1 + q(y)), 0, rm)[0]
    ok(1 / (2 * s1) <= T <= 1 / (2 * (s1 - 0.125)), f"B2 bounds {s1}")
close(1 / (2 * 0.4), 1.25, 1e-12, "B2 low")
close(1 / (2 * (0.4 - 0.125)), 1.82, 5e-3, "B2 high")

# ---- 7.4 SIS と輸入 ----
for R0, eps in ((0.5, 0.01), (1.0, 0.01), (2.5, 0.1)):
    r = np.roots([-R0, R0 - 1 - eps, eps])
    ok(sum(r.real >= 0) == 1 and abs(r.imag).max() == 0, "非負の根は1つ")
close(1 - 1 / 2.5, 0.6, 1e-12, "R0=2.5")
for e in (1e-2, 1e-4):
    i = (-e + math.sqrt(e * e + 4 * e)) / 2
    close((i + e) * (1 - i) - i, 0, 1e-12, "B3 root")
    close(e + 2 * i, math.sqrt(e * e + 4 * e), 1e-12, "B3 lambda")


# ---- 7.5 非対称トグル ----
def toggle_eq(a1, a2):
    # u(1+v^2)=a1, v=a2/(1+u^2)  <=>  u((1+u^2)^2+a2^2) - a1(1+u^2)^2 = 0
    return pos_roots([1, -a1, 2, -2 * a1, 1 + a2**2, -a1])


def alpha_f(eta):
    from scipy.optimize import brentq
    et = lambda u: 4 * u**3 / ((1 + u * u) ** 1.5 * math.sqrt(3 * u * u - 1)) - 1 - eta
    u = brentq(et, 1 / math.sqrt(3) + 1e-9, 1e5)
    return u, (1 + u * u) ** 1.5 / math.sqrt(3 * u * u - 1)


u = sp.symbols("u", positive=True)
al = (1 + u**2) ** sp.Rational(3, 2) / sp.sqrt(3 * u**2 - 1)
et = 4 * u**3 / ((1 + u**2) ** sp.Rational(3, 2) * sp.sqrt(3 * u**2 - 1))
d1 = sp.diff(sp.expand_log(sp.log(et), force=True), u) + 3 * (u**2 - 1) ** 2 / (u * (1 + u**2) * (3 * u**2 - 1))
d2 = sp.diff(sp.expand_log(sp.log(al), force=True), u) - 6 * u * (u**2 - 1) / ((1 + u**2) * (3 * u**2 - 1))
ok(sp.simplify(d1) == 0 and sp.simplify(d2) == 0, "対数微分")
for eta in (-0.5, -0.05, -0.001, 0.001, 0.01, 0.3, 2.0):
    uf, af = alpha_f(eta)
    ok(af > 2, "alpha_f>2")
    for fac, m in ((0.3, 1), (0.995, 1), (1.005, 3), (3.0, 3)):
        ok(len(toggle_eq(af * fac * (1 + eta), af * fac)) == m, f"toggle count eta={eta} fac={fac}")
for eta in (1e-4, -1e-4, 1e-6):
    close((alpha_f(eta)[1] - 2) / (3 * abs(eta) ** (2 / 3)), 1, 0.05, "2/3乗")
close(alpha_f(0.01)[1], 2.135, 5e-4, "alpha_f(0.01)")
close(2 + 3 * 0.01 ** (2 / 3), 2.139, 5e-4, "approx")
# G_uu の式と cusp
v = sp.symbols("v", positive=True)
a1, a2, uu = sp.symbols("a1 a2 u", positive=True)
vv = a2 / (1 + uu**2)
G = a1 / (1 + vv**2) - uu
pt = {a1: 3 * sp.sqrt(3) / 2, a2: 2 * sp.sqrt(2), uu: sp.sqrt(3)}
ok(sp.simplify(G.subs(pt)) == 0 and sp.simplify(sp.diff(G, uu).subs(pt)) == 0, "B1 degenerate")
ok(sp.simplify(sp.diff(G, uu, 2).subs(pt) + sp.sqrt(3) / 2) == 0, "B1 G_uu")
ok(sp.simplify(sp.diff(G, a1).subs(pt) - sp.Rational(2, 3)) == 0, "B1 G_a1")
r = toggle_eq(3 * math.sqrt(3) / 2, 2 * math.sqrt(2))
other = min(r)
close(other, 0.356, 1e-3, "B1 u")
close(2 * math.sqrt(2) / (1 + other**2), 2.51, 5e-3, "B1 v")


# ---- 7.6 セルコフ ----
def l1(N1, N2, p, qq, om):
    d = lambda F, *v: sp.diff(F, *v).subs({p: 0, qq: 0})
    return (d(N1, p, p, p) + d(N1, p, qq, qq) + d(N2, p, p, qq) + d(N2, qq, qq, qq)) / 16 + (
        d(N1, p, qq) * (d(N1, p, p) + d(N1, qq, qq)) - d(N2, p, qq) * (d(N2, p, p) + d(N2, qq, qq))
        - d(N1, p, p) * d(N2, p, p) + d(N1, qq, qq) * d(N2, qq, qq)) / (16 * om)


p, qq, B, b, om, a = sp.symbols("p qq B b omega a", positive=True)
# 厳密な恒等式 zdot = -p
y = b / (a + b**2)
xx, yy = b + p, y + qq
ok(sp.simplify((-xx + a * yy + xx**2 * yy) + (b - a * yy - xx**2 * yy) + p) == 0, "zdot")
w = -qq / om - p
N = (b / om**2 - 2 * b) * p**2 + 2 * b * p * (w + p) * 0
N = (b / om**2) * p**2 + 2 * b * p * w + p**2 * w
aL = l1(N, sp.Integer(0), p, qq, om)
target = -sp.Rational(3, 8) - b**2 / (4 * om**2) * (1 / om**2 - 2)
ok(sp.simplify(aL - target) == 0, "a_L selkov")
bb = sp.sqrt(B * (1 + B) / 2)
ok(sp.simplify(target.subs({om: sp.sqrt(B), b: bb}) + (1 + 2 * B * (1 - B)) / (8 * B)) == 0, "a_L in B")
close(float((-(1 + 2 * B * (1 - B)) / (8 * B)).subs(B, 0.2)), -0.825, 1e-9, "a_L .2")
close(float((-(1 + 2 * B * (1 - B)) / (8 * B)).subs(B, 0.8)), -0.206, 5e-4, "a_L .8")
for Bv in (sp.Rational(1, 4), sp.Rational(3, 4)):
    av = sp.Rational(3, 32)
    ok(Bv * (1 - Bv) / 2 == av and (Bv - av) == Bv * (1 + Bv) / 2, "A4 B")
    ok(-(1 + 2 * Bv * (1 - Bv)) / (8 * Bv) == -sp.Rational(11, 64) / Bv, "A4 aL")
    ap = float(sp.sqrt(Bv - av) * (1 - 2 * Bv) / Bv)
    close(ap, 2 * math.sqrt(5 / 32) if Bv < 0.5 else -2 / 3 * math.sqrt(21 / 32), 1e-12, "A4 alpha'")


def tr(a, b):
    Bv = a + b * b
    J = np.array([[-1 + 2 * b * b / Bv, Bv], [-2 * b * b / Bv, -Bv]])
    return np.trace(J), np.linalg.det(J), Bv


for a0 in (0.02, 0.08, 0.12):
    for b0 in (0.1, 0.4, 0.6, 1.2):
        t, det, Bv = tr(a0, b0)
        close(t, 1 - 2 * a0 / Bv - Bv, 1e-12, "trace")
        close(det, Bv, 1e-12, "det")
    for sgn in (-1, 1):
        Bh = (1 + sgn * math.sqrt(1 - 8 * a0)) / 2
        bh = math.sqrt(Bh - a0)
        close(tr(a0, bh)[0], 0, 1e-12, "hopf point")
        close((tr(a0, bh + 1e-6)[0] - tr(a0, bh - 1e-6)[0]) / 4e-6, bh * (1 - 2 * Bh) / Bh, 1e-6, "alpha'")
close(math.sqrt(0.12), 0.346, 5e-4, "b1")
close(math.sqrt(0.72), 0.849, 5e-4, "b2")
# 振幅の主要項と数値積分（b1 の少し上）
a0, Bh = 0.08, 0.2
bh = math.sqrt(Bh - a0)
errs = []
for mu in (0.01, 0.0025):
    b0 = bh + mu
    rhs = lambda t, z: [-z[0] + a0 * z[1] + z[0] ** 2 * z[1], b0 - a0 * z[1] - z[0] ** 2 * z[1]]
    alpha = tr(a0, b0)[0] / 2
    T = 14 / alpha
    pred = math.sqrt(-bh * (1 - 2 * Bh) / Bh * mu / (-(1 + 2 * Bh * (1 - Bh)) / (8 * Bh)))
    sol = solve_ivp(rhs, (0, T), [b0 + pred, b0 / (a0 + b0**2)], method="DOP853", rtol=1e-9, atol=1e-11,
                    dense_output=True)
    tt = np.linspace(T - 60, T, 30000)
    # 最大値だけでは半径の1次の補正が残るので、山と谷の差の半分で主要項を比べる
    amp = np.ptp(sol.sol(tt)[0]) / 2
    errs.append(abs(amp / pred - 1))
ok(errs[1] < errs[0] and errs[1] < 0.05, f"hopf amplitude {errs}")
# a=1/8 では trace<=0
for b0 in np.linspace(0.05, 2, 100):
    ok(tr(0.125, b0)[0] <= 1e-12, "a=1/8")

# ---- 7.7 亜臨界 ----
mu = sp.symbols("mu")
r2 = p**2 + qq**2
ok(l1(p * r2 - p * r2**2, qq * r2 - qq * r2**2, p, qq, om) == 1, "quintic a_L=1")
for m in (-0.2, -0.1, 0.0, 0.2):
    roots = pos_roots([-1, 1, m], 1e-12)
    ok(len(roots) == (2 if -0.25 < m < 0 else 1), "cycle count")

# ---- 7.8 臨界減速 ----
x1_ = 1 / 3
fxx = (1 - 3 * x1_**2) / (x1_ * (1 + x1_**2))
close(fxx, 1.8, 1e-12, "fxx")
prev = 1
for d in (1e-2, 1e-4, 1e-6):
    xl = equil(4 / 27 - d, 50 / 27)[0]
    lam = 1 - 50 / 27 * 2 * xl / (1 + xl * xl) ** 2
    err = abs(lam / math.sqrt(3.6 * d) - 1)
    ok(err < prev, "sqrt law")
    prev = err
ok(prev < 0.01, "sqrt law limit")
close(math.sqrt(3.6 * 0.01), 0.19, 5e-3, "lambda .01")
for h0, lam in ((0.21, 0.4), (0.2475, 0.1)):
    close(math.sqrt(1 - 4 * h0), lam, 1e-12, "A2")
close(math.exp(-0.4), 0.670, 5e-4, "e^-.4")
close(math.exp(-0.1), 0.905, 5e-4, "e^-.1")
# A3
ok(A.subs(x, sp.Rational(1, 2)) == sp.Rational(25, 16) and S.subs(x, sp.Rational(1, 2)) == sp.Rational(3, 16), "A3")
ok(sp.simplify(((1 - 3 * x**2) / (x * (1 + x**2))).subs(x, sp.Rational(1, 2))) == sp.Rational(2, 5), "A3 fxx")
rr = equil(3 / 16 - 1e-6, 25 / 16)
close((rr[0] - 0.5) / math.sqrt(5e-6), -1, 0.02, "A3 root")
# B4
close(math.log(2), 0.693, 5e-4, "log2")
close(-math.log(0.8), 0.223, 5e-4, "log1.25")
close(2 * 0.693 * 1.0, 1.39, 5e-3, "s2 1")
close(2 * 0.223 * 1.5, 0.669, 1e-9, "s2 2")
close(0.223 / 0.693, 0.32, 5e-3, "lam ratio")
close(0.669 / 1.386, 0.48, 5e-3, "s ratio")

# ---- C1 ----
for n in (1.5, 2.0, 4.0):
    xcn = ((n - 1) / (n + 1)) ** (1 / n)
    Af = lambda y: (1 + y**n) ** 2 / (n * y ** (n - 1))
    ok(Af(xcn) < Af(xcn * 0.99) and Af(xcn) < Af(xcn * 1.01), "C1 min")
    close(Af(xcn), 4 * n / (n + 1) ** 2 * ((n + 1) / (n - 1)) ** ((n - 1) / n), 1e-12, "C1 ac")
    y = np.linspace(0.05, 6, 200001)
    close((y + y ** (1 - n)).min(), n * (n - 1) ** (-(n - 1) / n), 1e-6, "C1 irreversible")

# ---- C2 ブリュッセレータ ----
Av = sp.symbols("A", positive=True)
N = ((1 + Av**2) / Av - 2 * Av) * p**2 - 2 * p * qq - p**3 - p**2 * qq / Av
ok(sp.simplify(l1(N, sp.Integer(0), p, qq, Av) + (Av**2 + 2) / (8 * Av**2)) == 0, "brusselator a_L")
Bs = 1 + Av**2
ex = (Bs / Av) * p**2 + 2 * Av * p * (-qq / Av - p) + p**2 * (-qq / Av - p)
ok(sp.simplify(ex - N) == 0, "brusselator N")

# ---- 7.9 擬弧長法とエアリー ----
g = lambda x_, a_v: x_ - a_v * x_**2 / (1 + x_**2)
av = 50 / 27
z = np.array([0.0, 0.0])  # (x, s)
tan = np.array([1.0, 1.0]) / math.sqrt(2)
worst, smax_seen, smin_after = 0.0, 0.0, 1.0
for _ in range(200):
    zp = z + 0.02 * tan
    for _ in range(20):
        xv, sv = zp
        F = np.array([sv - g(xv, av), tan @ (zp - z) - 0.02])
        J = np.array([[-(1 - av * 2 * xv / (1 + xv**2) ** 2), 1.0], tan])
        zp = zp - np.linalg.solve(J, F)
    new = (zp - z) / np.linalg.norm(zp - z)
    z, tan = zp, new
    worst = max(worst, abs(z[1] - g(z[0], av)))
    smax_seen = max(smax_seen, z[1])
    if z[0] > 0.4:
        smin_after = min(smin_after, z[1])
    if z[0] > 1.3:
        break
ok(z[0] > 1.3 and worst < 1e-10, "arclength reaches upper branch")
close(smax_seen, 4 / 27, 2e-4, "fold passed")
close(smin_after, x2 * (1 - x2**2) / 2, 2e-4, "second fold")
close(-ai_zeros(1)[0][0], 2.338, 5e-4, "Airy zero")
close(10 ** (2 / 3), 4.6, 0.05, "4.6")

# 追加した例題と本文の数値
for xv, lam in ((0.2, 0.313), (0.5, -0.189), (9 / 7, 0.322)):
    close(9 / 70 + 13 / 7 * xv**2 / (1 + xv**2) - xv, 0, 1e-12, "例題の平衡点")
    close(1 - 13 / 7 * 2 * xv / (1 + xv**2) ** 2, lam, 5e-4, "例題の率")
for av, frac in ((2.5, 0.75), (2.05, 0.36)):
    d = math.sqrt(av * av - 4)
    close(d / ((av + d) / 2), frac, 5e-3, "記憶の強さ")
for d, lam in ((0.04, 0.476), (0.0025, 0.102)):
    xl = equil(4 / 27 - d, 50 / 27)[0]
    close(1 - 50 / 27 * 2 * xl / (1 + xl * xl) ** 2, lam, 5e-4, "lambda exact")
close(9e-6 / (2 * 0.476), 9.5e-6, 1e-7, "var1")
close(9e-6 / (2 * 0.102), 4.4e-5, 5e-7, "var2")
close(math.sqrt(0.0104 / 0.825), 0.11, 5e-3, "振幅の例題")
close(2 * math.pi / math.sqrt(0.2), 14, 0.1, "周期の例題")
close(2.338 * 0.9 ** (-1 / 3) * 1e-4 ** (2 / 3), 0.0052, 5e-5, "遅れの例")

for mu_, target_t in ((-0.5, 4.4), (0.0, 90.0)):
    sol = solve_ivp(lambda t, y: mu_ * y - (1 + mu_) * y * y, (0, 100), [0.1], rtol=1e-10, atol=1e-13,
                    events=lambda t, y: y[0] - 0.01)
    close(sol.t_events[0][0], target_t, 0.05, "SIS の時間")
close(math.log10(101 / 11), 0.963, 5e-4, "log10")
for m_, rate in ((0.7, -0.56), (0.3, 0.24)):
    close(-0.21 + m_ - m_**2, 0, 1e-12, "kick root")
    close(2 * m_ * (1 - 2 * m_), rate, 1e-12, "kick rate")

x1g = folds(2.5)[0]
fg = (1 - 3 * x1g**2) / (x1g * (1 + x1g**2))
close(x1g, 0.220, 5e-4, "x1 a=2.5")
close(fg, 3.71, 5e-3, "fxx a=2.5")
for s1, T_, est, tol in ((0.2, 4.0, 7.5, 0.05), (0.11, 27.4, 31.3, 0.06), (0.105, 109, 113, 0.6)):
    close(quad(lambda y: 1 / (s1 + q(y)), 0, 0.5, points=[x1g], limit=200)[0], T_, tol, "ghost T*")
    close(math.pi * math.sqrt(2 / (fg * (s1 - x1g * (1 - x1g**2) / 2))), est, tol, "ghost 見積もり")
close(0.31 / 0.15, 2.07, 5e-3, "振幅の比")

# 演習 B5: mu = -3/16
for m_, rate in ((0.25, 0.25), (0.75, -0.75)):
    close(-3 / 16 + m_ - m_**2, 0, 1e-12, "B5 root")
    close(2 * m_ * (1 - 2 * m_), rate, 1e-12, "B5 rate")
for r0, target in ((0.49, 0.0), (0.51, math.sqrt(3) / 2)):
    sol = solve_ivp(lambda t, y: y * (-3 / 16 + y**2 - y**4), (0, 300), [r0], rtol=1e-10, atol=1e-12)
    close(sol.y[0, -1], target, 1e-6, "B5 行き先")
close((math.sqrt(3) - 1) / 2, 0.366, 5e-4, "B5 減らす量")
# 演習 B1: a1 の両側の平衡点の数と安定性
for da, m in ((1e-4, 3), (-1e-4, 1)):
    a1v, a2v = 3 * math.sqrt(3) / 2 + da, 2 * math.sqrt(2)
    near = []
    for z_ in toggle_eq(a1v, a2v):
        w_ = a2v / (1 + z_**2)
        Pi = 4 * z_**2 * w_**2 / ((1 + z_**2) * (1 + w_**2))
        if abs(z_ - math.sqrt(3)) < 0.1:
            near.append((z_, Pi))
    ok(len(toggle_eq(a1v, a2v)) == m and len(near) == m - 1, "B1 count")
    if near:
        ok(near[0][1] > 1 > near[1][1], "B1 鞍点と安定")

print(f"OK: {n_ok} checks")
