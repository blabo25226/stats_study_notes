"""SV4 第8章の決定論的な検算。本文と解答の式を、方程式への代入、数値積分、有限の模型の全列挙で確かめる。

不一致があれば例外で非0終了する。乱数は使わない。
"""
import itertools
import math
import pathlib
import sys

import numpy as np
import sympy as sp
from scipy.integrate import dblquad, quad
from scipy.optimize import brentq, minimize_scalar
from scipy.stats import norm

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from sim_ch08 import surv_grid  # noqa: E402

COUNT = 0


def ok(cond, label):
    global COUNT
    COUNT += 1
    assert cond, label


def close(a, b, tol, label):
    ok(abs(a - b) <= tol, f"{label}: {a} != {b}")


def pab(t, x, y, mu, s=1.0):
    return norm.pdf(y, x - mu * t, s * math.sqrt(t)) * -math.expm1(-2 * x * y / (s * s * t))


def f(t, x, mu, s=1.0):
    return x / (s * math.sqrt(2 * math.pi * t ** 3)) * math.exp(-(x - mu * t) ** 2 / (2 * s * s * t))


def S(t, x, mu, s=1.0):
    if t == 0:
        return 1.0
    r = s * math.sqrt(t)
    return norm.cdf((x - mu * t) / r) - math.exp(2 * mu * x / s ** 2 + norm.logcdf((-x - mu * t) / r))


I = lambda g, a=0, b=np.inf: quad(g, a, b, limit=200, epsabs=1e-12, epsrel=1e-12)[0]  # noqa: E731

# ---- 命題8.6: p^ab は吸収つき前進方程式の解 ----
t, x, y, mu, s = sp.symbols("t x y mu sigma", positive=True)
free = sp.exp(-(y - x + mu * t) ** 2 / (2 * s ** 2 * t)) / sp.sqrt(2 * sp.pi * s ** 2 * t)
p = free * (1 - sp.exp(-2 * x * y / (s ** 2 * t)))
res = sp.diff(p, t) - mu * sp.diff(p, y) - s ** 2 / 2 * sp.diff(p, y, 2)
ok(sp.simplify(res / free) == 0, "forward equation")
ok(sp.simplify(p.subs(y, 0)) == 0, "absorbing boundary")
p0 = p.subs(mu, 0)
ok(sp.simplify(sp.expand_power_exp(p / p0 * sp.exp(mu * (y - x) / s ** 2 + mu ** 2 * t / (2 * s ** 2)))) == 1
   or abs(float((p / p0 * sp.exp(mu * (y - x) / s ** 2 + mu ** 2 * t / (2 * s ** 2))).subs(
       {t: 1.3, x: 0.7, y: 2.1, mu: 0.4, s: 1.7}).evalf()) - 1) < 1e-12, "tilt")
for (tt, xx, m, sg) in [(1, 1, 0, 1), (4, 2, 0.5, 1), (2, 1.5, -0.7, 2)]:
    close(I(lambda v: pab(tt, xx, v, m, sg)), S(tt, xx, m, sg), 1e-8, "S = int pab")
    close(I(lambda u: f(u, xx, m, sg), 0, tt), 1 - S(tt, xx, m, sg), 1e-8, "f")

# ---- 定理8.2・命題8.4: 有限状態の吸収マルコフ連鎖で全列挙と照合（測定時刻は前の測定値で決まる） ----
P = np.array([[1.0, 0.0, 0.0], [0.2, 0.6, 0.2], [0.05, 0.25, 0.7]])  # 状態0で発症
G = np.array([[0.0, 0.0], [0.8, 0.2], [0.3, 0.7]])
NSTEP = 5


def second_time(z1):
    return 2 if z1 == 0 else 3


def brute(z1, z2, onset):
    total = 0.0
    for path in itertools.product(range(3), repeat=NSTEP):
        st, pr = 2, 1.0
        states = [2]
        for nxt in path:
            pr *= P[st, nxt]
            st = nxt
            states.append(st)
        T = next((k for k, v in enumerate(states) if v == 0), None)
        t2 = second_time(z1)
        if T == onset and T > t2:
            total += pr * G[states[1], z1] * G[states[t2], z2]
    return total


def recursion(z1, z2, onset):
    Q = P[1:, 1:]
    exit_ = P[1:, 0]
    a = np.array([0.0, 1.0])
    a = (a @ Q) * G[1:, z1]
    t2 = second_time(z1)
    a = (a @ np.linalg.matrix_power(Q, t2 - 1)) * G[1:, z2]
    return a @ np.linalg.matrix_power(Q, onset - t2 - 1) @ exit_


for z1, z2 in itertools.product(range(2), repeat=2):
    for onset in (4, 5):
        close(brute(z1, z2, onset), recursion(z1, z2, onset), 1e-14, "forward recursion")

# ---- 例題8.1（誤差つきの測定と打ち切り） ----
val = I(lambda v: norm.pdf(0.5, v, 0.75) * pab(1, 2, v, 0.5))
m_post = (0.5625 * 1.5 + 0.5) / 1.5625
closed = norm.pdf(-1, 0, 1.25) * (norm.cdf(m_post / 0.6) - math.exp(-0.56) * norm.cdf((m_post - 4 * 0.36) / 0.6))
close(val, closed, 1e-10, "ex81 closed")
close(m_post, 0.86, 1e-12, "ex81 mean")
close(val, 0.192, 5e-4, "ex81 value")
close(norm.pdf(-1, 0, 1.25), 0.232, 5e-4, "ex81 first")
close(val / norm.pdf(-1, 0, 1.25), 0.829, 5e-4, "ex81 second")

# ---- 例題8.x（2種類の記録） ----
r = minimize_scalar(lambda m: -(math.log(f(2, 2, m)) + math.log(pab(1, 2, 2.5, m))), bounds=(-3, 3), method="bounded")
close(r.x, 0.5, 1e-5, "two records")

# ---- 区間打ち切りの数値例 ----
first = pab(1, 2, 2, 0.5)
second = I(lambda u_: f(u_, 2, 0.5), 0, 1)
close(first, 0.352, 5e-4, "interval first")
close(second, 0.113, 5e-4, "interval second")
close(first * second, 0.040, 5e-4, "interval lik")

# ---- 反例8.5: 体調で決まる来院 ----
diffs = []
for m in (0.0, 0.5):
    true = I(lambda v: pab(1, 1, v, m) * S(1, v, m), 1, np.inf)
    d = S(2, 1, m) - true
    close(d, I(lambda v: pab(1, 1, v, m) * S(1, v, m), 0, 1), 1e-8, "visit diff")
    ok(d > 0.01, "visit diff positive")
    diffs.append(d / true)
ok(abs(diffs[0] - diffs[1]) > 0.01, "visit diff depends on mu")


# ---- 定理8.7・例題8.2・定理8.8 ----
def mean_alive(t_, x0, m, sg=1.0):
    return I(lambda v: v * pab(t_, x0, v, m, sg)) / I(lambda v: pab(t_, x0, v, m, sg))


for (t_, x0, m, sg) in [(4, 2, 0.5, 1), (1, 1, -0.5, 2), (3, 0.5, 1.5, 0.7), (4, 1, 0, 1)]:
    H = math.exp(2 * m * x0 / sg ** 2) * norm.cdf(-(x0 + m * t_) / (sg * math.sqrt(t_)))
    form = x0 - m * t_ + 2 * x0 * H / S(t_, x0, m, sg)
    close(mean_alive(t_, x0, m, sg), form, 1e-7, "survivor mean")
    ok(form > x0 - m * t_, "inequality")
close(mean_alive(4, 2, 0.5), 2.026, 5e-4, "ex82")
close((2 - mean_alive(4, 2, 0.5)) / 4, -0.0065, 5e-5, "naive limit")
close(brentq(lambda m: mean_alive(4, 2, m) - mean_alive(4, 2, 0.5), 0, 2), 0.5, 1e-7, "conditional MLE")

# 例題8.3
u = mean_alive(4, 2, 0.5)
close(6.08 / u, 3.0, 2e-3, "ex83 sigma")
close(mean_alive(4, 6.0, 1.5, 3.0), 3 * u, 1e-6, "ex83 scale")

# 例題8.4
r = minimize_scalar(lambda m: -sum(math.log(f(v, 2, m)) for v in (2, 4, 6)), bounds=(-3, 3), method="bounded")
close(r.x, 0.5, 1e-5, "ex84")
close(1 / math.sqrt(12), 0.29, 2e-3, "ex84 se")


# ---- 定理8.9・定理8.11: 時刻 tm の誤差なし測定、打ち切り 4 ----
def lik_moments(mu_, tm, x0=2.0, end=4.0):
    """全結果を足した確率、スコアの平均、スコアの2乗の平均を数値積分で出す（微分は中心差分）。"""
    h = 1e-5

    def dlog(fun):
        return (math.log(fun(mu_ + h)) - math.log(fun(mu_ - h))) / (2 * h)

    mass = score = info = 0.0
    # 測定の前に発症
    for k in range(3):
        g = lambda r_: f(r_, x0, mu_) * dlog(lambda m: f(r_, x0, m)) ** k
        v = I(g, 0.02, tm)
        if k == 0:
            mass += v
        elif k == 1:
            score += v
        else:
            info += v
    nodes, wts = np.polynomial.legendre.leggauss(80)
    ys = 7.5 * (nodes + 1)
    wy = 7.5 * wts
    rn = (nodes + 1) / 2 * (end - tm) + tm
    wr = wts / 2 * (end - tm)
    for yy, w1 in zip(ys, wy):
        outcomes = [(w2, lambda m, rr=rr: pab(tm, x0, yy, m) * f(rr - tm, yy, m)) for rr, w2 in zip(rn, wr)]
        outcomes.append((1.0, lambda m: pab(tm, x0, yy, m) * S(end - tm, yy, m)))
        for w2, fun in outcomes:
            d = fun(mu_)
            if d < 1e-14:
                continue
            sc = dlog(fun)
            mass += w1 * w2 * d
            score += w1 * w2 * d * sc
            info += w1 * w2 * d * sc ** 2
    return mass, score, info


Erho = I(lambda t_: S(t_, 2, 0.5), 0, 4)


def var_alive(u_, xx):
    m = [I(lambda v: v ** k * pab(u_, xx, v, 0.5), 0, xx + 30) for k in range(3)]
    return m[2] / m[0] - (m[1] / m[0]) ** 2, m[0]


v4, s4 = var_alive(4, 2)
I_time = Erho - s4 * v4
close(I_time, 2.19, 5e-3, "I_time")
close(Erho, 2.66, 5e-3, "I_path")
table = {1: 2.22, 2: 2.28, 3: 2.41}
for tm, shown in table.items():
    def inner(yy, tm=tm):
        vv, z = var_alive(4 - tm, yy)
        return pab(tm, 2, yy, 0.5) * z * vv

    formula = Erho - I(inner, 1e-6, 25)
    close(formula, shown, 5e-3, f"I_{tm}")
    mass, score, info = lik_moments(0.5, tm)
    close(mass, 1.0, 2e-3, "total mass")
    close(score, 0.0, 2e-3, "score mean")
    close(info, formula, 5e-3, "info = E score^2")


# ---- 定理8.14: h変換 ----
c = sp.symbols("c", positive=True)
h = 1 + c * (sp.exp(2 * mu * x) - 1)
ok(sp.simplify(-mu * sp.diff(h, x) + sp.diff(h, x, 2) / 2) == 0, "Lh=0")
pp = p.subs(s, 1)
hy, h0 = h.subs(x, y), h
bc = -mu + sp.diff(hy, y) / hy
q = pp * hy / h0
res = sp.diff(q, t) + sp.diff(bc * q, y) - sp.diff(q, y, 2) / 2
for vals in [(1.3, 0.7, 2.1, 0.4, 0.3), (0.6, 2.0, 0.4, 1.1, 3.0), (2.5, 1.0, 1.0, 0.5, 2.0)]:
    rep = dict(zip((t, x, y, mu, c), vals))
    close(float(res.subs(rep).evalf(30)), 0.0, 1e-12, "forward eq for h-transform")
    flux = float((sp.diff(q, y) / 2).subs({**rep, y: 0}).evalf(30))
    ft = f(vals[0], vals[1], vals[3]) / float(h0.subs(rep))
    close(flux, ft, 1e-12, "onset density = f/h(x0)")
for cc, shown in zip((0, 0.3, 1, 3), (1, 0.66, 0.37, 0.16)):
    close(1 / (1 + cc * math.expm1(1)), shown, 5e-3, "incidence list")

# ---- 命題8.13・演習8.5: 変数変換 ----
b_, sg_ = sp.Function("b")(x), sp.Function("s")(x)
phi = sp.Function("phi")
g = (1 + x) ** 2 - 1
xv = sp.sqrt(1 + y) - 1
lhs = b_ * sp.diff(phi(g), x) + sg_ ** 2 / 2 * sp.diff(phi(g), x, 2)
drift = s ** 2 - 2 * mu * sp.sqrt(1 + y)
diff2 = (2 * s * sp.sqrt(1 + y)) ** 2
test = y ** 3 + 2 * y
lhsY = (drift * sp.diff(test, y) + diff2 / 2 * sp.diff(test, y, 2)).subs(y, g)
lhsX = -mu * sp.diff(test.subs(y, g), x) + s ** 2 / 2 * sp.diff(test.subs(y, g), x, 2)
for vals in [(0.3, 0.5, 1.2), (2.0, -0.4, 0.7)]:
    rep = {x: vals[0], mu: vals[1], s: vals[2]}
    close(float(lhsY.subs(rep)), float(lhsX.subs(rep)), 1e-9, "transform generator")
ok(g.subs(x, 0) == 0 and float(g.subs(x, xv).subs(y, 3)) == 3, "inverse")
ok((x * (x - 1) ** 2).subs(x, 1) == 0, "non-monotone counterexample")

# ---- 8.7節の固定係数の例と 8.8節 ----
frozen = S(1, 2, 0.5)
close(frozen, 0.887, 5e-4, "frozen")
close(norm.cdf(1.5), 0.933, 5e-4, "no bridge")
sg_fine = surv_grid(0.5, 1.0, 0.05, 1 / 32)
close(sg_fine[0], 0.947, 5e-4, "OU S(1)")
close(1 - sg_fine[4], 0.55, 5e-3, "P(T<=5)")

# 命題8.16(b): 定数ドリフト、測定1回、誤差の標準偏差 0.6
diff = I(lambda z: norm.pdf(z, 1.5, math.sqrt(1.36))
         - I(lambda v: norm.pdf(z, v, 0.6) * pab(1, 2, v, 0.5)), -8, 11)
close(diff, 1 - S(1, 2, 0.5), 1e-7, "free - absorbed mass")

# ---- 8.5節: 閾値の位置が未知の場合 ----
def e_given_onset(v, a=2.0, b=0.5, tm=4.0):
    """E[U_t | T=v] を、b が消えた式と、同時密度の式の両方で出す。"""
    lam = v / (tm * (v - tm))
    short = lambda u_: u_ * math.sinh(a * u_ / tm) * math.exp(-lam * u_ * u_ / 2)
    joint = lambda u_: pab(tm, a, u_, b) * f(v - tm, u_, b)
    return [I(lambda u_: u_ * g_(u_), 0, 40) / I(g_, 0, 40) for g_ in (short, joint)]


ev = []
for v in (4.5, 6, 10, 30):
    e1, e2 = e_given_onset(v)
    close(e1, e2, 1e-7, "E[U|T=v] formula")
    ev.append(e1)
ok(all(p_ < q_ for p_, q_ in zip(ev, ev[1:])), "E[U|T=v] increasing")
z0 = I(lambda u_: pab(4, 2, u_, 0.5))
m1_ = I(lambda u_: u_ * pab(4, 2, u_, 0.5)) / z0
close(I(lambda u_: (u_ - m1_) ** 3 * pab(4, 2, u_, 0.5)) / z0, 1.39, 5e-3, "third central moment")

# ---- 定理8.2(c): R が次の測定時刻を超えると式は成り立たない ----
close(S(0.5, 2, 0.5) - S(2, 2, 0.5), 0.353, 5e-4, "interval formula beyond t1")
close(S(0.5, 2, 0.5) - S(1, 2, 0.5), 0.101, 5e-4, "true probability")

# ---- 定理8.8の後の数値例、反例8.5の比 ----
for sg, inc, bias in ((0.1, 1.000, 0.256), (1.0, 0.885, 0.547)):
    H = math.exp(2 * 0.5 * 2 / sg ** 2 + norm.logcdf(-(2 + 0.5 * 8) / (sg * math.sqrt(8))))
    sv = S(8, 2, 0.5, sg)
    close(1 - sv, inc, 5e-4, "incidence")
    close(2 * 2 * H / (8 * sv), bias, 5e-4, "bias")
for d_, shown in zip(diffs, (0.227, 0.300)):
    close(d_, shown, 5e-4, "visit ratio")

# ---- 演習の解答 ----
a1 = pab(1, 1, 2, 0)
close(a1, 0.2375, 2e-4, "A1 pab")
close(a1 * S(4, 2, 0), 0.162, 5e-4, "A1-1")
close(a1 * (1 - S(1, 2, 0)), 0.0108, 5e-5, "A1-2")
close(1 - S(1, 1, 0), 0.317, 5e-4, "A1-3")
close(mean_alive(4, 1, 0), 2.61, 5e-3, "A2-1")
close((1 - mean_alive(4, 1, 0)) / 4, -0.40, 5e-3, "A2-2")
for cc, prob, b0 in ((0.5, 0.538, 0.0), (2, 0.225, 1.5)):
    close(1 / (1 + cc * math.expm1(1)), prob, 5e-4, "A3")
    close(float(bc.subs({mu: 0.5, c: cc, y: 0})), b0, 1e-12, "A3 drift")
w = [max(0.0, -math.expm1(-4 * v)) for v in (0.5, 1.5, -0.2)]
close(sum(w) / 3, 0.621, 5e-4, "B3-1")
close(I(lambda v: pab(0.5, 1, v, 0)), 0.843, 5e-4, "B3-2")
vals = [mean_alive(2, 1, m) for m in np.linspace(-2, 3, 11)]
ok(all(a > b > 0 for a, b in zip(vals, vals[1:])), "C1 monotone")
for m in (-1.0, 0.4, 2.0):
    e1, e2 = mean_alive(2, 1, m - 1e-4), mean_alive(2, 1, m + 1e-4)
    mm = mean_alive(2, 1, m)
    var = I(lambda v: v * v * pab(2, 1, v, m)) / I(lambda v: pab(2, 1, v, m)) - mm ** 2
    close((e2 - e1) / 2e-4, -var, 1e-5, "C1 derivative")
h1 = 1 + c * x
ok(sp.diff(h1, x, 2) == 0, "C2 harmonic")
q2 = p.subs({mu: 0, s: 1}) * h1.subs(x, y) / h1
res = sp.diff(q2, t) + sp.diff(c / (1 + c * y) * q2, y) - sp.diff(q2, y, 2) / 2
rep = {t: 1.4, x: 0.8, y: 1.9, c: 2.5}
close(float(res.subs(rep).evalf(30)), 0.0, 1e-12, "C2 forward eq")
close(float((sp.diff(q2, y) / 2).subs({**rep, y: 0}).evalf(30)), f(1.4, 0.8, 0) / 3.0, 1e-12, "C2 density")
# D1: 時刻が違うと生存者の平均が違う（2時点を使う場合の補足）
ok(abs(mean_alive(1, 2, 0.5) - mean_alive(3, 2, 0.5)) > 0.05, "D1 distinct")

print(f"check_ch08: {COUNT} 件すべて合格")
