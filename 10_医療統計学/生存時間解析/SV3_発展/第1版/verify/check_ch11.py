"""SV3 第11章の検算。本文の式を写すのとは別の方法（数値積分、級数、格子探索、
記号計算）で確かめる。不一致なら非0で終わる。乱数は、数値実験の最尤推定を
確かめる (6) の人工データ（固定シード）にだけ使う。"""
import itertools
import math
import sys

import numpy as np
import sympy as sp
from scipy.integrate import quad
from scipy.optimize import brentq, minimize

FAIL = []


def check(name, cond):
    if not cond:
        FAIL.append(name)
        print("NG", name)


def close(a, b, tol=1e-9):
    return abs(a - b) <= tol


# (1) ハザードの極限 ---------------------------------------------------------
def haz(pi, fu, su, t):
    return (1 - pi) * fu(t) / (pi + (1 - pi) * su(t))


# 三角の山をもつ密度。生存関数は数値積分で作る
def bump(t):
    n = int(round(t))
    return max(0.0, 1 - 2 ** (n + 1) * abs(t - n)) if n >= 1 else 0.0


def f_spike(t):
    return 0.5 * math.exp(-t) + bump(t)


def s_spike(t):
    pts = [k for k in range(1, 60) if k > t]
    tail = 0.5 * math.exp(-t)
    for k in pts + ([int(math.floor(t))] if t >= 1 else []):
        h = 2.0 ** -(k + 1)
        a, b = max(t, k - h), k + h
        if b > a:
            tail += quad(bump, a, b, points=[k] if a < k < b else None, limit=200)[0]
    return tail


check("spike density integrates to 1", close(s_spike(0.0), 1.0, 1e-7))
for n in (1, 3, 8, 12):
    h = haz(0.4, f_spike, s_spike, n)
    check(f"spike hazard at {n} >= 1-pi", h >= 0.6 - 1e-9)
    check(f"spike hazard_u grows {n}", f_spike(n) / s_spike(n) > n)
check("bounded hazard_u gives hazard to 0",
      haz(0.4, lambda t: math.exp(-t), lambda t: math.exp(-t), 30) < 1e-12)
for t, val, tol in [(0, 0.6, 1e-5), (1, 0.356, 5e-4), (5, 0.010, 5e-4)]:
    S = lambda u: 0.4 + 0.6 * math.exp(-u)
    h = -(math.log(S(t + 1e-6)) - math.log(S(max(t - 1e-6, 0)))) / (1e-6 + min(t, 1e-6))
    check(f"ex mix hazard {t}", close(h, val, tol))
# 治癒割合だけが違う2群
for s, val in [(1.0, 4 / 3), (0.5, 14 / 9), (1e-9, 8 / 3)]:
    t = -math.log(s)
    lam = [(1 - p) * s / (p + (1 - p) * s) for p in (0.4, 0.2)]
    check(f"ratio at Su={s}", close(lam[1] / lam[0], val, 1e-6))

# (2) ポアソン機構と2つの型 ---------------------------------------------------
for theta, Ft in itertools.product((0.3, 1.0, 2.5), (0.0, 0.2, 0.5, 0.9)):
    series = sum(math.exp(-theta) * theta ** n / math.factorial(n) * (1 - Ft) ** n for n in range(60))
    check("poisson series", close(series, math.exp(-theta * Ft), 1e-12))
    pi = math.exp(-theta)
    # 条件つき確率 P(T>t | N>=1) を級数から直接
    cond = sum(math.exp(-theta) * theta ** n / math.factorial(n) * (1 - Ft) ** n for n in range(1, 60)) / (1 - pi)
    check("S_u conditional", close(pi + (1 - pi) * cond, math.exp(-theta * Ft), 1e-12))
th, t = sp.symbols("th t", positive=True)
F = 1 - sp.exp(-t)
S = sp.exp(-th * F)
lam = sp.simplify(-sp.diff(S, t) / S)
check("PH ratio", sp.simplify(lam.subs(th, 2 * th) / lam - 2) == 0)
G = sp.Rational(2, 5) + sp.Rational(3, 5) * sp.exp(-2 * t)
theta_b = -sp.log(sp.Rational(2, 5))
Fb = -sp.log(G) / theta_b
check("reverse conversion", sp.simplify(sp.exp(-theta_b * Fb) - G) == 0)
check("reverse F(0)=0", sp.simplify(Fb.subs(t, 0)) == 0)
check("ex bch", close(math.exp(-1 * (1 - 2 ** -1)), 0.6065, 5e-5))
# A2
check("A2 theta", close(-math.log(0.25), 1.386, 5e-4))
check("A2 S,Su", close(math.exp(-math.log(4) * 0.5), 0.5) and close((0.5 - 0.25) / 0.75, 1 / 3))

# (3) 識別 ------------------------------------------------------------------
grid = np.linspace(0, 40, 4001)


def S_true(u):
    return np.where(u < 3, 1 - 0.2 * u, 0.4)


tau = 5.0
for pi in (0.0, 0.1, 0.25, 0.4):
    su = np.where(grid <= tau, (S_true(grid) - pi) / (1 - pi),
                  (S_true(np.array(tau)) - pi) / (1 - pi) * np.exp(-(grid - tau)))
    mono = np.all(np.diff(su) <= 1e-12)
    check(f"construct pi={pi} monotone/start/end", mono and close(su[0], 1) and su[-1] <= 1e-10)
    mix = pi + (1 - pi) * su
    check(f"construct pi={pi} matches S", np.max(np.abs(mix - S_true(grid))[grid <= tau]) < 1e-12)
# 階段の読み取り A3
check("A3 uniform Su", all(0 <= (v - 0.2) / 0.8 <= 1 for v in (1, .8, .62, .48, .35)))
# 反例の平らな曲線
Sf = lambda u: 0.6 * math.exp(-2 * u) + 0.4 * math.exp(-u / 50)
check("flat S(3),S(5)", close(Sf(3), 0.378, 5e-4) and close(Sf(5), 0.362, 5e-4) and close(Sf(3) - Sf(5), 0.016, 5e-4))
# (H2) を外した反例
u = np.linspace(0, 20, 50)
check("two mixtures coincide",
      np.max(np.abs((0.2 + 0.8 * (0.5 + 0.5 * np.exp(-u))) - (0.6 + 0.4 * np.exp(-u)))) < 1e-12)

# ワイブルの識別。t->0 の差分から (pi,a,k) を数値で復元
for pi, a, k in [(0.3, 0.8, 1.5), (0.0, 2.0, 0.7), (0.6, 0.5, 2.0)]:
    Fw = lambda s: -(1 - pi) * math.expm1(-a * s ** k)
    t1, t2 = 1e-6, 2e-6
    khat = math.log(Fw(t2) / Fw(t1)) / math.log(2)
    check("weib k", close(khat, k, 2e-3))
    s = 10 ** (-3 / k)
    # c1, c2 を2点から解く： F = c1 x - c2 x^2, x = s^k
    x1, x2 = s ** k, 2 * s ** k
    M = np.array([[x1, -x1 ** 2], [x2, -x2 ** 2]])
    c1, c2 = np.linalg.solve(M, [Fw(x1 ** (1 / k)), Fw(x2 ** (1 / k))])
    ahat = 2 * c2 / c1
    check("weib a,pi", close(ahat, a, 0.02 * a) and close(1 - c1 / ahat, pi, 0.02))


# E[S_hat(t_n)/S(t_n)] = 1 の n=2 の数値積分による確認（T~Exp(1), C~U(0,2)）
def km2(t1, d1, t2, d2):
    obs = sorted([(t1, -d1), (t2, -d2)])
    s, risk = 1.0, 2
    for tt, md in obs:
        s *= 1 - (-md) / risk
        risk -= 1
    return s / math.exp(-obs[-1][0])


def dens(tt, d):  # (T~, delta) の密度
    G = max(1 - tt / 2, 0)
    return math.exp(-tt) * G if d == 1 else math.exp(-tt) * 0.5


tot = 0.0
for d1, d2 in itertools.product((0, 1), repeat=2):
    # t1<t2 と t1>t2 は対称でないので順序で分ける
    for lo_first in (True, False):
        def inner(x2, x1):
            a, b = (x1, x2) if lo_first else (x2, x1)
            return km2(a, d1, b, d2) * dens(a, d1) * dens(b, d2)
        tot += quad(lambda x1: quad(lambda x2: inner(x2, x1), x1, 2, epsabs=1e-11)[0], 0, 2, epsabs=1e-11)[0]
check("E[KM/S(t_n)]=1 (n=2)", close(tot, 1.0, 1e-6))
# 依存打ち切りの反例
check("depcens S(1)", close(0.4 + 0.6 * math.exp(-1), 0.621, 5e-4))

# (4) 尤度の最大点 ------------------------------------------------------------
TAU = 5.0


def loglik(pi, lam, D, W, m):
    return D * math.log1p(-pi) + D * math.log(lam) - lam * W + m * math.log(pi + (1 - pi) * math.exp(-lam * TAU))


def numeric_max(D, W, m):
    best = None
    for p0, l0 in itertools.product((0.01, 0.3, 0.6, 0.9), (0.02, 0.1, 0.4, 1.5)):
        r = minimize(lambda z: -loglik(z[0], z[1], D, W, m), [p0, l0], method="L-BFGS-B",
                     bounds=[(0, 0.999999), (1e-6, 50)], options={"ftol": 1e-15, "gtol": 1e-11})
        if best is None or r.fun < best.fun:
            best = r
    return best.x


datasets = [(5, 5.0, 5), (5, 12.5, 5), (8, 16.0, 2), (3, 3.0, 3), (20, 20.0, 1),
            (4, 9.9, 6), (9, 13.5, 1), (2, 2.0, 30), (1, 4.0, 1)]
for D, W, m in datasets:
    ratio = W / D / TAU
    n = D + m
    cond = ratio < 1 / math.log(n / m) - m / D
    pi_num, lam_num = numeric_max(D, W, m)
    if cond:
        h = lambda x: 1 / x - 1 / math.expm1(x) - ratio
        x = brentq(h, 1e-4, 500)
        pi_t, lam_t = 1 - (D / n) / -math.expm1(-x), x / TAU
        check(f"interior {D,W,m}", close(pi_num, pi_t, 1e-4) and close(lam_num, lam_t, 1e-4) and pi_t > 0)
    else:
        check(f"boundary {D,W,m}", pi_num < 1e-4 and close(lam_num, D / (W + m * TAU), 1e-4))
    print(f"data D={D} W={W} m={m}: ratio={ratio:.4f} cond={cond} grid=({pi_num:.4f},{lam_num:.4f})")
# 演習 B2
check("B2 I", 0.2 < 1 / math.log(2) - 1)
check("B2 III", close(1 / math.log(5) - 0.25, 0.3713, 1e-4) and 0.4 > 0.3713)
check("B2 II lam", close(5 / (12.5 + 25), 2 / 15))
check("B2 III lam", close(8 / (16 + 10), 4 / 13))
# C2 のスコア（数値微分）と不等式
for D, W, m in [(5, 12.5, 5), (8, 30.0, 2), (3, 9.0, 7)]:
    l0 = D / (W + m * TAU)
    e = 1e-7
    num = (loglik(e, l0, D, W, m) - loglik(0.0, l0, D, W, m)) / e
    U = m * math.expm1(l0 * TAU) - D
    check("C2 score", close(num, U, 1e-4))
    check("C2 sign", W / D < TAU / 2 or U <= 0)
for r in np.logspace(-4, 4, 200):
    check("log ineq", math.log1p(r) >= 2 * r / (2 + r) - 1e-15)


# (5) EM ----------------------------------------------------------------------
def obs_ll(pi, lam, ev, cens):
    return sum(math.log((1 - pi) * lam) - lam * x for x in ev) + sum(
        math.log(pi + (1 - pi) * math.exp(-lam * c)) for c in cens)


def em_step(pi, lam, ev, cens):
    w = [(1 - pi) * math.exp(-lam * c) / (pi + (1 - pi) * math.exp(-lam * c)) for c in cens]
    n = len(ev) + len(cens)
    return sum(1 - x for x in w) / n, len(ev) / (sum(ev) + sum(a * c for a, c in zip(w, cens))), w


ev, cens = [0.5, 1, 1.5], [4, 4, 4]
p1, l1, w = em_step(0.5, 0.5, ev, cens)
ll0, ll1 = obs_ll(0.5, 0.5, ev, cens), obs_ll(p1, l1, ev, cens)
print(f"EM example: w={w[0]:.4f} pi={p1:.4f} lam={l1:.4f} ll0={ll0:.3f} ll1={ll1:.3f}")
check("EM example values", close(w[0], 0.1192, 5e-5) and close(p1, 0.4404, 5e-5) and close(l1, 0.6771, 1e-4))
check("EM ll", close(ll0, -7.36, 5e-3) and close(ll1, -7.16, 5e-3) and ll1 > ll0)
check("EM cond", 0.25 < 1 / math.log(2) - 1)
pi_, lam_ = 0.5, 0.5
prev = obs_ll(pi_, lam_, ev, cens)
for _ in range(200):
    pi_, lam_, _w = em_step(pi_, lam_, ev, cens)
    cur = obs_ll(pi_, lam_, ev, cens)
    check("EM monotone", cur >= prev - 1e-12)
    prev = cur
r = minimize(lambda z: -obs_ll(z[0], z[1], ev, cens), [0.4, 0.5], bounds=[(0, .99), (1e-3, 20)],
             method="L-BFGS-B", options={"ftol": 1e-15, "gtol": 1e-11})
check("EM converges to MLE", close(pi_, r.x[0], 1e-4) and close(lam_, r.x[1], 1e-4))
p3, l3, w3 = em_step(0.5, 0.5, [1, 2], [2, 4, 4])
print(f"B3: w={w3} pi={p3:.4f} lam={l3:.4f}")
check("B3", close(p3, 0.4985, 1e-4) and close(l3, 0.4453, 1e-4))

# 反例(d)・B1 -----------------------------------------------------------------
S1 = lambda u: 0.4 + 0.6 * math.exp(-u)
S2 = lambda u: 0.4 + 0.6 * math.exp(-2 * u)


def integrand(u):
    l1 = 0.6 * math.exp(-u) / S1(u)
    l2 = 1.2 * math.exp(-2 * u) / S2(u)
    y1, y2 = S1(u) / 2, S2(u) / 2
    return y1 * y2 / (y1 + y2) * (l1 - l2)


lr = quad(integrand, 0, 5)[0]
print(f"logrank limit = {lr:.4f}")
check("logrank", close(lr, -0.024, 5e-4))
check("d values", close(S1(1), 0.621, 5e-4) and close(S2(1), 0.481, 5e-4)
      and close(S1(5), 0.4040, 5e-5) and close(S2(5), 0.4000, 5e-5))
for s, val in [(1.0, 1.6), (0.5, 2.0), (1e-9, 4.0)]:
    lam = [(1 - p) * s / (p + (1 - p) * s) for p in (0.5, 0.2)]
    check("B1", close(lam[1] / lam[0], val, 1e-6))
# A1
check("A1", close(0.175 / (1 - 0.35), 0.269, 5e-4) and close(0.3 / (0.3 + 0.35), 6 / 13))
# C1: a と theta を H=-log S の微分から復元
a_, th_ = sp.symbols("a_ th_", positive=True)
H = th_ * (1 - sp.exp(-a_ * t))
H1, H2 = sp.diff(H, t).subs(t, 0), sp.diff(H, t, 2).subs(t, 0)
check("C1", sp.simplify(-H2 / H1 - a_) == 0 and sp.simplify(H1 ** 2 / -H2 - th_) == 0)

# 本文の例（8人のKM、条件の右辺、極限、群A・B）
def km_value(data):
    s, n = 1.0, len(data)
    for tt, ev_ in sorted(data, key=lambda z: (z[0], -z[1])):
        if ev_:
            s *= 1 - 1 / n
        n -= 1
    return s


eight = [(1, 1), (2, 1), (3, 1), (4, 0), (5, 1), (6, 0), (7, 0), (7, 0)]
check("8 people KM", close(km_value(eight), 0.469, 5e-4))
check("rhs D=9 m=1", close(1 / math.log(10) - 1 / 9, 0.323, 5e-4))
for c_, val in [(1, 0.621), (2, 0.481), (5, 0.404)]:
    check("km limit example", close(0.4 + 0.6 * math.exp(-c_), val, 5e-4))
check("groups A/B", close((0.8 * 1) / 0.6, 4 / 3) and close(0.6 * (4 / 3) / 0.6, 4 / 3))

# (H2) の独立性を外した反例（全部の Z_i が同じ Z）。級数から直接
common = math.exp(-1) + sum(math.exp(-1) / math.factorial(n) * 0.5 for n in range(1, 40))
check("common Z", close(common, 0.684, 5e-4) and common - math.exp(-0.5) > 0.07)

# (6) sim_ch11.py の最尤推定が解けていること --------------------------------------
import sim_ch11 as sim  # noqa: E402

for seed, pi, c in [(1, 0.3, 2.0), (2, 0.3, 3.0), (3, 0.3, 5.0), (4, 0.0, 2.0)]:
    t_, d_ = sim.generate(np.random.default_rng(seed), pi, c)
    lt = np.log(t_)
    pi0 = min(max(sim.km_last(t_, d_), 0.01), 0.9)
    for wb in (True, False):
        bd = sim.bounds_for(wb)
        x, ok = sim.fit(t_, d_, lt, pi0, wb)
        f = lambda z: sim.nll(z, t_, d_, lt, wb)[0]
        # 勾配は差分で独立に求める（下端の pi=0 では片側差分）
        g = []
        for j, (lo, hi) in enumerate(bd):
            e = np.zeros(len(x))
            e[j] = 1e-6
            a = x - e if x[j] - 1e-6 >= lo else x
            b = x + e if x[j] + 1e-6 <= hi else x
            g.append((f(b) - f(a)) / (b[j] - a[j]) / len(t_))
        pg = sim.projected_grad(x, g, bd)
        check(f"sim fit gradient {seed,wb}", ok and np.max(np.abs(pg)) <= 1e-4)
        # 勾配を使わない方法：pi の格子ごとに残りの母数を Nelder-Mead で最小化
        best = np.inf
        start = [0.0, np.log(d_.sum() / t_.sum())] if wb else [np.log(d_.sum() / t_.sum())]
        for p in np.linspace(0.0, 0.6, 25):
            r_ = minimize(lambda z: f(np.r_[p, z]), start, method="Nelder-Mead", bounds=bd[1:],
                          options={"xatol": 1e-7, "fatol": 1e-9, "maxiter": 2000})
            if r_.fun < best:
                best, p_best = r_.fun, p
        check(f"sim fit vs grid {seed,wb}", f(x) <= best + 1e-6 and best - f(x) < 0.5)
        print(f"sim fit seed={seed} weib={wb}: pi={x[0]:.4f} grid pi={p_best:.3f} gap={best - f(x):.4f}")

print("FAIL" if FAIL else "ALL OK", len(FAIL))
sys.exit(1 if FAIL else 0)
