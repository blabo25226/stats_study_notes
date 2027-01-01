"""第4章（極値と制約つき最適化）の本文と解答の数値・反例・恒等式を確かめる。不一致なら非0で終わる。乱数は使わない。
数値は sympy で厳密に計算し、有限の格子点の照合を補助に使う（格子点の照合は証明の代わりではない）。
実行: PYTHONIOENCODING=utf-8 python verify/check_ch04.py
"""
import math
import sys

import numpy as np
import sympy as sp

x, y, z, t, c, u, w, lam = sp.symbols("x y z t c u w lam", real=True)
results = []


def check(name, cond):
    assert cond, name
    results.append(name)
    print("ok:", name)


def hess(f, vars_):
    return sp.Matrix([[sp.diff(f, a, b) for b in vars_] for a in vars_])


r2 = sp.sqrt(2)
s = 1 / r2

# 4.1 反例 4.6（鞍点）：f=x^2-y^2
H = hess(x**2 - y**2, [x, y])
check("saddle: H=diag(2,-2)", H == sp.diag(2, -2))

# 4.1 反例（半正定値だけでは不足）：x^2+y^4, x^2-y^4
H_f = hess(x**2 + y**4, [x, y]).subs({x: 0, y: 0})
H_g = hess(x**2 - y**4, [x, y]).subs({x: 0, y: 0})
check("semidef: H_f(0)=H_g(0)=diag(2,0)", H_f == sp.diag(2, 0) and H_g == sp.diag(2, 0))
check("semidef: g(0,y)=-y^4<0 (not a min)", all(sp.Rational(1, 1) * (0 - y0**4) < 0 for y0 in [sp.Rational(1, 2), 1]))

# 4.2 例：凸性 H_f=diag(2,12y^2) PSD, H_g=diag(2,-12y^2) not PSD for y!=0
check("convex: H(x^2+y^4)=diag(2,12y^2)", hess(x**2 + y**4, [x, y]) == sp.diag(2, 12 * y**2))
check("nonconvex: H(x^2-y^4) at y=1 is diag(2,-12)", hess(x**2 - y**4, [x, y]).subs({x: 0, y: 1}) == sp.diag(2, -12))

# 4.2 反例：C=[-1,0] U [1,2], f(x)=x
h3 = x**3 - 3 * x
check("nonconvex f=x^3-3x: f'(1)=0, f''(1)=6>0, f(-3)<f(1)",
      sp.diff(h3, x).subs(x, 1) == 0 and sp.diff(h3, x, 2).subs(x, 1) == 6 and h3.subs(x, -3) == -18 and h3.subs(x, 1) == -2)

# 4.2 補題 4.11(b) 形：二次関数の二階差分
check("midpoint identity: sum of Taylor = phi'' h^2 (phi=t^2)",
      sp.simplify(((1 + t) ** 2 + (1 - t) ** 2 - 2) - 2 * t**2) == 0)

# 4.3 例 4.16：x+y on circle
cand = [(s, s), (-s, -s)]
vals = [sp.simplify(a + b) for a, b in cand]
check("circle x+y: values sqrt2 and -sqrt2", sp.simplify(vals[0] - r2) == 0 and sp.simplify(vals[1] + r2) == 0)
for a, b in cand:
    grad_f = sp.Matrix([1, 1])
    grad_g = sp.Matrix([2 * a, 2 * b])
    l_ = sp.simplify(grad_f[0] / grad_g[0])
    check(f"circle x+y: Df = lambda Dg at {a}", sp.simplify(grad_f - l_ * grad_g) == sp.zeros(2, 1))

# 4.3 反例 4.17：y^2=x^3, the constraint set has x>=0, gradient of g vanishes at 0
g_cusp = y**2 - x**3
check("cusp: grad g(0,0)=0", sp.Matrix([sp.diff(g_cusp, x), sp.diff(g_cusp, y)]).subs({x: 0, y: 0}) == sp.zeros(2, 1))
check("cusp: Lagrange system 1=-3 lam x^2, 0=2 lam y, y^2=x^3 has no solution",
      sp.solve([1 + 3 * lam * x**2, 2 * lam * y, y**2 - x**3], [x, y, lam], dict=True) == [])
check("cusp: f=x^2 has Df(0,0)=0, so any lambda works",
      sp.Matrix([sp.diff(x**2, x), sp.diff(x**2, y)]).subs({x: 0, y: 0}) == sp.zeros(2, 1))
check("cusp: param x=t^2,y=t^3 satisfies y^2=x^3",
      sp.expand((t**3) ** 2 - (t**2) ** 3) == 0)

# 4.4 例 4.23：x^2+y^2 on x+y=1 -> (1/2,1/2), H_L=2I, T=(w,-w)
Hl = 2 * sp.eye(2)
v = sp.Matrix([w, -w])
check("x^2+y^2 on line: v^T H_L v = 4 w^2", sp.simplify((v.T * Hl * v)[0] - 4 * w**2) == 0)

# 4.4 例 4.24：xy on x+y=2 at (1,1): H_L = H_f, v=(w,-w) gives -2w^2, f(1+w,1-w)=1-w^2
Hf_xy = hess(x * y, [x, y])
check("xy: (1,1) is not a stationary point; only (0,0) is",
      [sp.diff(x * y, q).subs({x: 1, y: 1}) for q in (x, y)] == [1, 1]
      and sp.solve([y, x], [x, y], dict=True) == [{x: 0, y: 0}])
# KKT: x^2<=0, f=x (fails), f=x^2 (holds with mu=0)
mu = sp.symbols("mu", real=True)
gk = x**2
check("kkt: f=x has no multiplier at 0", sp.solve((sp.diff(x, x) + mu * sp.diff(gk, x)).subs(x, 0), mu) == [])
check("kkt: f=x^2 holds with mu=0 at 0", (sp.diff(x**2, x) + 0 * sp.diff(gk, x)).subs(x, 0) == 0)
check("xy: v^T H v = -2w^2", sp.simplify((sp.Matrix([w, -w]).T * Hf_xy * sp.Matrix([w, -w]))[0] + 2 * w**2) == 0)
check("xy: f(1+w,1-w)=1-w^2", sp.expand((1 + w) * (1 - w) - (1 - w**2)) == 0)

# 4.4 反例 4.22：f=x^4+y, g=y, H_L=diag(12x^2,0) vanishes at 0
HL22 = hess(x**4 + y - y, [x, y]).subs({x: 0, y: 0})
check("degenerate: H_L(0)=0", HL22 == sp.zeros(2, 2))

# 4.5 例 4.26：circle radius sqrt(c)
V = -sp.sqrt(2 * c)
lam_c = -1 / sp.sqrt(2 * c)
check("env circle: V'(c) = lambda(c)", sp.simplify(sp.diff(V, c) - lam_c) == 0)
check("env circle: x(c)=y(c)=-sqrt(c/2) satisfies x^2+y^2=c",
      sp.simplify(2 * (sp.sqrt(c / 2)) ** 2 - c) == 0)
# multiplier check at c=2
cc = sp.Integer(2)
xc = -sp.sqrt(cc / 2)
check("env circle: 1 = 2 lam x at c=2", sp.simplify(1 - 2 * lam_c.subs(c, cc) * xc) == 0)

# 4.5 反例（包絡線の (H3) 外し）：f=x, g=(x-t)^2
g_e = (x - t) ** 2
x_t = t
check("env (H3) fails: g(x(t),t)=0 and D_x g=0", g_e.subs(x, x_t) == 0 and sp.diff(g_e, x).subs(x, x_t) == 0)
check("env (H3) fails: partial_t f - lam*partial_t g = 0 but V'=1",
      sp.diff(x, t) - lam * sp.diff(g_e, t).subs(x, x_t) == 0 and sp.diff(x.subs(x, x_t), t) == 1)
check("env cube root: difference quotient h^(-2/3) grows", all((10.0**-k) ** (1 / 3) / 10.0**-k >= 10.0 ** (k / 2) for k in (3, 6, 9)))

# 4.6 反例 4.30：f=1/(1+x^2) > 0 and -> 0
xs = np.linspace(-1e3, 1e3, 200001)
fs = 1 / (1 + xs**2)
check("1/(1+x^2): positive on grid", fs.min() > 0)
check("1/(1+x^2): tends to 0 at infinity", 1 / (1 + 1e6**2) < 1e-11)

# 4.6 例題 4.1：xy(1-x-y) on triangle
f_tri = x * y * (1 - x - y)
sol = sp.solve([sp.diff(f_tri, x), sp.diff(f_tri, y)], [x, y], dict=True)
interior = [d for d in sol if d[x] > 0 and d[y] > 0 and d[x] + d[y] < 1]
check("triangle: unique interior critical point (1/3,1/3)", len(interior) == 1 and interior[0] == {x: sp.Rational(1, 3), y: sp.Rational(1, 3)})
check("triangle: value 1/27", f_tri.subs(interior[0]) == sp.Rational(1, 27))
n_grid = 120
best_max, best_min = -1, 1
for i in range(n_grid + 1):
    for j in range(n_grid + 1 - i):
        X, Y = i / n_grid, j / n_grid
        val = X * Y * (1 - X - Y)
        best_max = max(best_max, val)
        best_min = min(best_min, val)
check("triangle grid: max <= 1/27 + tiny", best_max <= 1 / 27 + 1e-12)
check("triangle grid: min = 0 (boundary)", abs(best_min) < 1e-15)

# 4.6 例題 4.2：x^2-xy+y^2 on closed disk
f_disk = x**2 - x * y + y**2
ang = np.linspace(0, 2 * math.pi, 720001)
circ = (1 - np.cos(ang) * np.sin(ang))  # f on circle = 1 - xy
check("disk: circle values in [1/2, 3/2]", abs(circ.max() - 1.5) < 1e-9 and abs(circ.min() - 0.5) < 1e-9)
check("disk: f at (1/sqrt2,-1/sqrt2) = 3/2",
      sp.simplify(f_disk.subs({x: s, y: -s}) - sp.Rational(3, 2)) == 0)
check("disk: f at (1/sqrt2,1/sqrt2) = 1/2",
      sp.simplify(f_disk.subs({x: s, y: s}) - sp.Rational(1, 2)) == 0)
# Lagrange candidate completeness: y^2=x^2 from the system
sys_eq = [2 * x - y - 2 * lam * x, 2 * y - x - 2 * lam * y]
elim = sp.expand(sys_eq[0] * y - sys_eq[1] * x)
check("disk: y*(first) - x*(second) = x^2 - y^2 (lambda cancels)", sp.simplify(elim - (x**2 - y**2)) == 0)

# 4.7 例題 4.3：multinomial MLE, Gibbs inequality on grids
def loglik(p, counts):
    return sum(nj * math.log(pj) if nj > 0 else 0.0 for nj, pj in zip(counts, p))


def check_mle(counts):
    n = sum(counts)
    phat = [nj / n for nj in counts]
    best = loglik(phat, counts)
    k = len(counts)
    step = 40
    worst_gap = -1e9
    grid_pts = 0
    for a in range(1, step):
        for b in range(1, step - a):
            p = [a / step, b / step, 1 - a / step - b / step]
            if k != 3:
                raise ValueError
            if any(pp <= 0 for pp, nn in zip(p, counts) if nn > 0):
                continue
            grid_pts += 1
            worst_gap = max(worst_gap, loglik(p, counts) - best)
    return worst_gap, grid_pts


gap, npts = check_mle([2, 5, 3])
check(f"mle (2,5,3): loglik(p) <= loglik(phat) on {npts} grid points", gap <= 1e-12)
check("mle (2,5,3): phat=(2/10,5/10,3/10)", [sp.Rational(n_, 10) for n_ in (2, 5, 3)] == [sp.Rational(1, 5), sp.Rational(1, 2), sp.Rational(3, 10)])
gap2, npts2 = check_mle([2, 0, 8])
check(f"mle (2,0,8): loglik(p) <= loglik(phat) on {npts2} grid points", gap2 <= 1e-12)
# Gibbs step identity for (2,5,3)
pp = np.array([0.25, 0.45, 0.30])
phat3 = np.array([0.2, 0.5, 0.3])
counts3 = np.array([2, 5, 3])
lhs = float(np.sum(counts3 * np.log(pp / phat3)))
rhs = float(10 * np.sum(phat3 * (pp / phat3 - 1)))
check("mle: Gibbs step lhs <= rhs", lhs <= rhs + 1e-12)
check("mle (4-cell B4): phat=(3/8,0,1/2,1/8) sums to 1", sp.Rational(3, 8) + sp.Rational(1, 2) + sp.Rational(1, 8) == 1)

# 4.8 演習 A1: f=x^3+y^3-3xy
f_a1 = x**3 + y**3 - 3 * x * y
crit = sp.solve([sp.diff(f_a1, x), sp.diff(f_a1, y)], [x, y], dict=True)
check("A1: critical points (0,0),(1,1)", sorted([(d[x], d[y]) for d in crit]) == [(0, 0), (1, 1)])
H11 = hess(f_a1, [x, y]).subs({x: 1, y: 1})
check("A1: H(1,1)=[[6,-3],[-3,6]], det 27", H11 == sp.Matrix([[6, -3], [-3, 6]]) and H11.det() == 27)
H00 = hess(f_a1, [x, y]).subs({x: 0, y: 0})
check("A1: H(0,0) indefinite", (sp.Matrix([1, 1]).T * H00 * sp.Matrix([1, 1]))[0] < 0 < (sp.Matrix([1, -1]).T * H00 * sp.Matrix([1, -1]))[0])
check("A1: f(1,1) = -1", f_a1.subs({x: 1, y: 1}) == -1)

# A2: min x^2+y^2+z^2 on x+2y+3z=6
f_a2 = x**2 + y**2 + z**2
pt = {x: sp.Rational(3, 7), y: sp.Rational(6, 7), z: sp.Rational(9, 7)}
check("A2: constraint satisfied", pt[x] + 2 * pt[y] + 3 * pt[z] == 6)
check("A2: grad f = lambda (1,2,3) with lambda=6/7", [2 * pt[x], 2 * pt[y], 2 * pt[z]] == [sp.Rational(6, 7) * q for q in (1, 2, 3)])
check("A2: min value 18/7", f_a2.subs(pt) == sp.Rational(18, 7))
# Check against projection formula: min = 6^2 / (1+4+9)
check("A2: min = 36/14 = 18/7", sp.Rational(36, 14) == sp.Rational(18, 7))

# A3: f=x^2-y^2 on x+y=2: no candidate; along the line f=4t
check("A3: f(1+t,1-t)=4t", sp.expand((1 + t) ** 2 - (1 - t) ** 2 - 4 * t) == 0)

# B1: V(c)=c^2/2, lambda=c, dV/dc = lambda
check("B1: identity x^2+y^2 = ((x+y)^2+(x-y)^2)/2", sp.expand(((x + y) ** 2 + (x - y) ** 2) / 2 - x**2 - y**2) == 0)
sol_b1 = sp.solve([2 * x - lam, 2 * y - lam, x + y - c], [x, y, lam], dict=True)
check("B1: x=y=c/2, lambda=c", sol_b1 == [{x: c / 2, y: c / 2, lam: c}])
V_b1 = (x**2 + y**2).subs(sol_b1[0])
check("B1: V'(c)=lambda(c)", sp.simplify(sp.diff(V_b1, c) - sol_b1[0][lam]) == 0)

# B2: xy on closed unit disk: max 1/2, min -1/2
ang2 = np.linspace(0, 2 * math.pi, 400001)
xy_circ = np.cos(ang2) * np.sin(ang2)
check("B2: xy on circle max 1/2, min -1/2", abs(xy_circ.max() - 0.5) < 1e-9 and abs(xy_circ.min() + 0.5) < 1e-9)
check("B2: interior critical point only origin", sp.solve([sp.diff(x * y, x), sp.diff(x * y, y)], [x, y], dict=True) == [{x: 0, y: 0}])

# B3: x^2+y^2 on xy=1: candidates (1,1),(-1,-1) with lambda=2
f_b3 = x**2 + y**2
for p0 in [(1, 1), (-1, -1)]:
    gg = sp.Matrix([p0[1], p0[0]])
    check(f"B3: Df = 2 Dg at {p0}", sp.Matrix([2 * p0[0], 2 * p0[1]]) == 2 * gg)
HLb3 = 2 * sp.eye(2) - 2 * sp.Matrix([[0, 1], [1, 0]])
check("B3: H_L=[[2,-2],[-2,2]]", HLb3 == sp.Matrix([[2, -2], [-2, 2]]))
check("B3: v^T H_L v = 8w^2 on T=(w,-w)", sp.simplify((sp.Matrix([w, -w]).T * HLb3 * sp.Matrix([w, -w]))[0] - 8 * w**2) == 0)
gridb3 = np.linspace(-5, 5, 2001)
Xg, Yg = np.meshgrid(gridb3, gridb3[gridb3 != 0])
mask = np.abs(Xg * Yg - 1) < 1e-2
check("B3: x^2+y^2 - 2|xy| >= 0 on grid (so f >= 2 when xy=1)", ((Xg**2 + Yg**2) - 2 * np.abs(Xg * Yg)).min() >= -1e-12)
check("B3: on grid points with |xy-1| < 1e-2 the value f >= 1.98 (grid check only)", (Xg[mask] ** 2 + Yg[mask] ** 2).min() >= 1.98 - 1e-9)

# B4: (3,0,4,1), n=8
gap4 = -1e9
for a in range(1, 40):
    for b in range(1, 40):
        for d in range(1, 40):
            if a + b + d >= 40:
                continue
            e = 40 - a - b - d
            if e <= 0:
                continue
            pvec = [a / 40, b / 40, d / 40, e / 40]
            ll = 3 * math.log(pvec[0]) + 4 * math.log(pvec[2]) + 1 * math.log(pvec[3])
            llhat = 3 * math.log(3 / 8) + 4 * math.log(1 / 2) + math.log(1 / 8)
            gap4 = max(gap4, ll - llhat)
check("B4: loglik on grid <= loglik(phat)", gap4 <= 1e-12)

# C1: f=xy/(x^2+y^2): degree 0 and Euler identity, max 1/2, min 0
f_c1 = x * y / (x**2 + y**2)
check("C1: f(tx,ty)=f", sp.simplify(f_c1.subs({x: t * x, y: t * y}, simultaneous=True) - f_c1) == 0)
check("C1: Euler x f_x + y f_y = 0", sp.simplify(x * sp.diff(f_c1, x) + y * sp.diff(f_c1, y)) == 0)
check("C1: f(1,1)=1/2", f_c1.subs({x: 1, y: 1}) == sp.Rational(1, 2))
check("C1: f(2,1)=2/5, f(3,0)=0", f_c1.subs({x: 2, y: 1}) == sp.Rational(2, 5) and f_c1.subs({x: 3, y: 0}) == 0)
qa = np.linspace(0, 1, 2001)
QX, QY = np.meshgrid(qa, qa)
mq = (QX**2 + QY**2) > 1e-12
vals_q = QX[mq] * QY[mq] / (QX[mq] ** 2 + QY[mq] ** 2)
check("C1 grid: max <= 1/2", vals_q.max() <= 0.5 + 1e-12)

f_x = sp.simplify(sp.diff(f_c1, x) - y * (y**2 - x**2) / (x**2 + y**2) ** 2)
check("C1: f_x = y(y^2-x^2)/(x^2+y^2)^2", f_x == 0)
check("C1: f=0 at endpoints (1,0),(0,1)", f_c1.subs({x: 1, y: 0}) == 0 and f_c1.subs({x: 0, y: 1}) == 0)
# C2: AM-GM with product 1: check on random-free grid
grid = [0.5, 1.0, 2.0, 4.0]
okc2 = True
for a in grid:
    for b in grid:
        cc3 = 1 / (a * b)
        if sum([a, b, cc3]) < 3 - 1e-12:
            okc2 = False
check("C2: n=3 AM-GM on grid", okc2)
xs_c2 = sp.symbols("x1 x2 x3", positive=True)
gg_ = [sp.diff(xs_c2[0] * xs_c2[1] * xs_c2[2] - 1, a) for a in xs_c2]
check("C2: at (1,1,1): grad g = (1,1,1), so grad f = 1 * grad g", [q.subs({a: 1 for a in xs_c2}) for q in gg_] == [1, 1, 1])

# C3: f=2x^2+2xy+2y^2 on the unit circle: max 3, min 1
f_c3 = 2 * x**2 + 2 * x * y + 2 * y**2
check("C3: f at (1,1)/sqrt2 = 3", sp.simplify(f_c3.subs({x: s, y: s}) - 3) == 0)
check("C3: f at (1,-1)/sqrt2 = 1", sp.simplify(f_c3.subs({x: s, y: -s}) - 1) == 0)
th = np.linspace(0, 2 * math.pi, 200001)
fc3 = 2 * np.cos(th) ** 2 + 2 * np.cos(th) * np.sin(th) + 2 * np.sin(th) ** 2
check("C3: circle max 3 min 1 (grid)", abs(fc3.max() - 3) < 1e-8 and abs(fc3.min() - 1) < 1e-8)
HL_c3 = hess(f_c3, [x, y]) - 3 * hess(x**2 + y**2, [x, y])
check("C3: H_L=[[-2,2],[2,-2]] at the max", HL_c3 == sp.Matrix([[-2, 2], [2, -2]]))
HL_c3min = hess(f_c3, [x, y]) - hess(x**2 + y**2, [x, y])
check("C3: at the min, v^T H_L v = 8w^2 on T=(w,w)",
      sp.simplify((sp.Matrix([w, w]).T * HL_c3min * sp.Matrix([w, w]))[0] - 8 * w**2) == 0)
check("C3: H_f positive definite (convex)", all(ev > 0 for ev in hess(f_c3, [x, y]).eigenvals()))
check("C3: v^T H_L v = -8w^2 on T", sp.simplify((sp.Matrix([w, -w]).T * HL_c3 * sp.Matrix([w, -w]))[0] + 8 * w**2) == 0)

print(f"\n{len(results)} checks passed.")
sys.exit(0)
