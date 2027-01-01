"""第8章（曲率）の本文と解答の恒等式・数値を確かめる。不一致なら非0で終わる。

方針：本文の曲率の式とは別の道（共変微分を2回作る、平行移動や測地線を数値積分する、
対称性の条件を連立1次方程式として数える、など）で同じ値が出ることを確かめる。
乱数は対称性の確認用の係数にだけ使う（シード固定）。
"""
import itertools
import math

import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp

FAILS = []


def check(name, cond):
    print(("ok   " if cond else "FAIL ") + name)
    if not cond:
        FAILS.append(name)


def zero(e):
    return sp.simplify(e) == 0 or sp.simplify(sp.sympify(e).rewrite(sp.exp)) == 0


def christoffel(g, x, simp=True):
    n = len(x)
    gi = g.inv()
    dg = [[[sp.diff(g[a, b], x[c]) for c in range(n)] for b in range(n)] for a in range(n)]
    G = [[[sum(gi[r, k] * (dg[k][s][m] + dg[k][m][s] - dg[m][s][k]) for k in range(n)) / 2
           for s in range(n)] for m in range(n)] for r in range(n)]
    if simp:
        G = [[[sp.simplify(e) for e in row] for row in mat] for mat in G]
    return G


def riemann(g, x, simp=True):
    """R[r][s][m][v] = R^r_{s m v}"""
    n = len(x)
    G = christoffel(g, x, simp)
    R = [[[[0] * n for _ in range(n)] for _ in range(n)] for _ in range(n)]
    for r, s, m, v in itertools.product(range(n), repeat=4):
        e = sp.diff(G[r][v][s], x[m]) - sp.diff(G[r][m][s], x[v]) + sum(
            G[r][m][k] * G[k][v][s] - G[r][v][k] * G[k][m][s] for k in range(n))
        R[r][s][m][v] = sp.simplify(e) if simp else e
    return R


def ricci(R, g, simp=True):
    n = g.shape[0]
    Ric = sp.Matrix(n, n, lambda s, v: sum(R[r][s][r][v] for r in range(n)))
    gi = g.inv()
    S = sum(gi[a, b] * Ric[a, b] for a in range(n) for b in range(n))
    if simp:
        Ric, S = Ric.applyfunc(sp.simplify), sp.simplify(S)
    return Ric, S


# ---------- 順序の差：共変微分の定義を2回使って作る ----------
x, y, z = sp.symbols("x y z")
X = [x, y]
g = sp.Matrix([[1 + y**2, x * y / 3], [x * y / 3, 2 + sp.sin(x)]])
G = christoffel(g, X, False)
V = [x**2 * y, sp.cos(x) + y**3]
W = [x + y**2, x * y]
R = riemann(g, X, False)


def nabla_vec(m, r):
    return sp.diff(V[r], X[m]) + sum(G[r][m][s] * V[s] for s in range(2))


def nabla_cov(m, s):
    return sp.diff(W[s], X[m]) - sum(G[r][m][s] * W[r] for r in range(2))


def second(T, m, v, idx, upper):
    e = sp.diff(T(v, idx), X[m]) - sum(G[k][m][v] * T(k, idx) for k in range(2))
    if upper:
        e += sum(G[idx][m][k] * T(v, k) for k in range(2))
    else:
        e -= sum(G[k][m][idx] * T(v, k) for k in range(2))
    return e


pt = {x: sp.Rational(3, 10), y: sp.Rational(7, 10)}
ok1 = ok2 = True
for m, v, i in itertools.product(range(2), repeat=3):
    lhs = second(nabla_vec, m, v, i, True) - second(nabla_vec, v, m, i, True)
    rhs = sum(R[i][s][m][v] * V[s] for s in range(2))
    ok1 &= abs(float((lhs - rhs).subs(pt).evalf(30))) < 1e-20
    lhs = second(nabla_cov, m, v, i, False) - second(nabla_cov, v, m, i, False)
    rhs = -sum(R[r][i][m][v] * W[r] for r in range(2))
    ok2 &= abs(float((lhs - rhs).subs(pt).evalf(30))) < 1e-20
check("共変微分の順序の差（上つき）", ok1)
check("共変微分の順序の差（下つき）", ok2)

# ---------- 一周の平行移動を数値積分 ----------
X3 = [x, y, z]
g3 = sp.Matrix([[1 + y * z / 3 + x**2 / 5, z / 5, y / 9],
                [z / 5, 1 + y**2 / 2 + x / 4, x / 7],
                [y / 9, x / 7, 2 + x * z / 3 + y / 5]])
G3 = christoffel(g3, X3, False)
Gf = sp.lambdify((x, y, z), G3, "numpy")
dG = [[[[sp.diff(G3[r][m][s], X3[k]) for s in range(3)] for m in range(3)] for r in range(3)] for k in range(3)]
dGf = sp.lambdify((x, y, z), dG, "numpy", cse=True)


def Rnum(p):
    """R^r_{s m v}。Γ とその偏微分の数値から組み立てる。"""
    G_, dG_ = np.array(Gf(*p), dtype=float), np.array(dGf(*p), dtype=float)
    return (np.einsum("mrvs->rsmv", dG_) - np.einsum("vrms->rsmv", dG_)
            + np.einsum("rmk,kvs->rsmv", G_, G_) - np.einsum("rvk,kms->rsmv", G_, G_))


P = np.array([0.2, 0.3, 0.1])
R3P = Rnum(P)


def transport(V0, p0, d):
    def f(t, V):
        gam = np.array(Gf(*(p0 + t * d)), dtype=float)
        return -np.einsum("rms,m,s->r", gam, d, V)
    return solve_ivp(f, (0, 1), V0, rtol=1e-12, atol=1e-14).y[:, -1]


V0 = np.array([0.5, -0.3, 0.8])
errs = []
for h in (0.02, 0.01):
    ea, eb = np.array([h, 0, 0]), np.array([0, h, 0])
    v = transport(V0, P, ea)
    v = transport(v, P + ea, eb)
    v = transport(v, P + ea + eb, -ea)
    v = transport(v, P + eb, -eb)
    pred = -np.einsum("rs,s->r", R3P[:, :, 0, 1], V0) * h * h
    errs.append(np.linalg.norm(v - V0 - pred) / h**3)
    rel = np.linalg.norm(v - V0 - pred) / np.linalg.norm(pred)
    check(f"一周のずれ h={h}（相対誤差 {rel:.1e}）", rel < 0.1)
check("一周の残りは h^3 の大きさ", abs(errs[0] / errs[1] - 1) < 0.2)

# ---------- 測地線偏差：隣の測地線を数値積分する（本文の偏差の式を使わずに左辺を作る） ----------
def geo(t, Y):
    p, u = Y[:3], Y[3:]
    gam = np.array(Gf(*p), dtype=float)
    return np.concatenate([u, -np.einsum("rms,m,s->r", gam, u, u)])


u0, du = np.array([0.6, 0.2, -0.3]), np.array([-0.1, 0.5, 0.2])
dp = np.array([0.3, -0.2, 0.4])
tau = 0.3
taus = np.array([tau - 2e-2, tau - 1e-2, tau, tau + 1e-2, tau + 2e-2])


def sol(s):
    return solve_ivp(geo, (0, taus[-1]), np.concatenate([P + s * dp, u0 + s * du]),
                     t_eval=taus, rtol=1e-13, atol=1e-14).y


eps = 1e-4
c, pl, mi = sol(0), sol(eps), sol(-eps)
xi = (pl[:3] - mi[:3]) / (2 * eps)
Dxi = []
for i in range(1, 4):
    gam = np.array(Gf(*c[:3, i]), dtype=float)
    d = (xi[:, i + 1] - xi[:, i - 1]) / 2e-2
    Dxi.append(d + np.einsum("rms,m,s->r", gam, c[3:, i], xi[:, i]))
gam = np.array(Gf(*c[:3, 2]), dtype=float)
D2 = (Dxi[2] - Dxi[0]) / 2e-2 + np.einsum("rms,m,s->r", gam, c[3:, 2], Dxi[1])
Rt = Rnum(c[:3, 2])
rhs = -np.einsum("rsmv,s,m,v->r", Rt, c[3:, 2], xi[:, 2], c[3:, 2])
check(f"測地線偏差（差 {np.linalg.norm(D2 - rhs):.1e}、大きさ {np.linalg.norm(rhs):.1e}）",
      np.linalg.norm(D2 - rhs) < 1e-2 * np.linalg.norm(rhs))

# 面の上の間隔：球面、鞍の面（負の一定の曲率）を数値積分
a = 2.0


def spread(h_, dh, t1):
    """計量 dr^2+h(r)^2 dw^2 の w 一定の線は測地線。少し傾けずに出た隣の線との距離。"""
    def f(t, Y):
        r, w, vr, vw = Y
        return [vr, vw, h_(r) * dh(r) * vw**2, -2 * dh(r) / h_(r) * vr * vw]
    d = 1e-4
    ends = [solve_ivp(f, (0, t1), [0, s * d, 1, 0], rtol=1e-12, atol=1e-14).y[:, -1] for s in (0, 1)]
    return h_(ends[0][0]) * (ends[1][1] - ends[0][1]) / d


t1 = 1.7
check("球面の間隔 cos", abs(spread(lambda r: math.cos(r / a), lambda r: -math.sin(r / a) / a, t1) - math.cos(t1 / a)) < 1e-6)
check("鞍の面の間隔 cosh", abs(spread(lambda r: math.cosh(r / a), lambda r: math.sinh(r / a) / a, t1) - math.cosh(t1 / a)) < 1e-6)
r_, w_ = sp.symbols("r w")
for h_, K in ((sp.cos(r_ / 2), sp.Rational(1, 4)), (sp.cosh(r_ / 2), -sp.Rational(1, 4)), (sp.Integer(1), 0)):
    gm = sp.diag(1, h_**2)
    _, S = ricci(riemann(gm, [r_, w_]), gm)
    check(f"dr^2+h^2dw^2 の R/2={K}", zero(S / 2 - K))

# ---------- 対称性から成分を数える（連立1次方程式の解の次元） ----------
for n in (2, 3, 4, 5):
    idx = list(itertools.product(range(n), repeat=4))
    pos = {t: i for i, t in enumerate(idx)}
    rows = []
    for a_, b_, c_, d_ in idx:
        for terms in ([((a_, b_, c_, d_), 1), ((b_, a_, c_, d_), 1)],
                      [((a_, b_, c_, d_), 1), ((a_, b_, d_, c_), 1)],
                      [((a_, b_, c_, d_), 1), ((a_, c_, d_, b_), 1), ((a_, d_, b_, c_), 1)],
                      [((a_, b_, c_, d_), 1), ((c_, d_, a_, b_), -1)]):
            row = np.zeros(len(idx))
            for t, s in terms:
                row[pos[t]] += s
            rows.append(row)
    M = np.array(rows)
    dim = len(idx) - np.linalg.matrix_rank(M.T @ M)
    check(f"独立な成分 n={n}: {dim}", dim == n * n * (n * n - 1) // 12)
check("6次と80個の数え上げ", 10 * 10 - 4 * math.comb(6, 3) == 20)

# 3次元の表示式：対称性と全射性
rng = np.random.default_rng(8)
A = rng.normal(size=(3, 3))
gm3 = A @ A.T + np.eye(3)
imgs = []
ok = True
for i, j in itertools.combinations_with_replacement(range(3), 2):
    S_ = np.zeros((3, 3))
    S_[i, j] = S_[j, i] = 1
    T = (np.einsum("rm,sv->rsmv", gm3, S_) - np.einsum("rv,sm->rsmv", gm3, S_)
         - np.einsum("sm,rv->rsmv", gm3, S_) + np.einsum("sv,rm->rsmv", gm3, S_))
    ok &= np.allclose(T, -T.transpose(1, 0, 2, 3)) and np.allclose(T, -T.transpose(0, 1, 3, 2))
    ok &= np.allclose(T, T.transpose(2, 3, 0, 1))
    ok &= np.allclose(T + T.transpose(0, 2, 3, 1) + T.transpose(0, 3, 1, 2), 0)
    gi = np.linalg.inv(gm3)
    Ric = np.einsum("rm,rsmv->sv", gi, T)
    ok &= np.allclose(Ric, S_ + np.sum(gi * S_) * gm3)
    imgs.append(T.ravel())
check("3次元の表示式の対称性と縮約", ok)
check("3次元の表示式は6次元を張る", np.linalg.matrix_rank(np.array(imgs)) == 6)

# ---------- 局所慣性座標の2次の項：対称性をもつ乱数の R から計量を作り、曲率を計算し直す ----------
X4 = sp.symbols("x0:4")
eta = np.diag([-1, 1, 1, 1])
Q = np.zeros((4, 4, 4, 4))
for _ in range(6):
    h1 = rng.integers(-2, 3, size=(4, 4))
    h1 = h1 + h1.T
    Q += (np.einsum("rm,sv->rsmv", h1, h1) - np.einsum("rv,sm->rsmv", h1, h1))
gq = sp.Matrix(4, 4, lambda m, v: int(eta[m, v]) - sp.Rational(1, 3) * sum(
    int(Q[m, i, v, j]) * X4[i] * X4[j] for i in range(4) for j in range(4)))
dd = {(m, v, i, j): float(sp.diff(gq[m, v], X4[i], X4[j])) for m, v, i, j in itertools.product(range(4), repeat=4)}
Rq = np.array([0.5 * (dd[r, v, s, m] + dd[s, m, r, v] - dd[s, v, r, m] - dd[r, m, s, v])
               for r, s, m, v in itertools.product(range(4), repeat=4)]).reshape(4, 4, 4, 4)
check("g=eta-(1/3)Rxx の原点の曲率は R（2階微分の式）", np.allclose(Rq, Q))

# 局所慣性座標の式そのものを、一般の定義（クリストッフェル記号の微分）と比べる（3次元）
gl = sp.Matrix([[1 + x * y + z**2, x * z, y**2 / 2], [x * z, 1 + x**2, y * z], [y**2 / 2, y * z, 1 + x * z - y**2]])
Rl = riemann(gl, X3, False)
z0 = {x: 0, y: 0, z: 0}
ok = True
for r, s, m, v in itertools.product(range(3), repeat=4):
    lhs = Rl[r][s][m][v].subs(z0)  # 原点では g=単位行列なので添字の上下は同じ
    d = lambda p, q, a_, b_: sp.diff(gl[a_, b_], X3[p], X3[q]).subs(z0)
    rhs_ = (d(s, m, r, v) + d(r, v, s, m) - d(r, m, s, v) - d(s, v, r, m)) / 2
    ok &= zero(lhs - rhs_)
check("局所慣性座標の R の式", ok)

# ---------- ビアンキ恒等式（一般の3次元の計量の1点で） ----------
g3f = sp.lambdify((x, y, z), g3, "numpy")


def Rlow(p):
    return np.einsum("rk,ksmv->rsmv", np.array(g3f(*p), dtype=float), Rnum(p))


G0, RL = np.array(Gf(*P), dtype=float), Rlow(P)
h = 1e-3
dRL = np.array([(-Rlow(P + 2 * e) + 8 * Rlow(P + e) - 8 * Rlow(P - e) + Rlow(P - 2 * e)) / (12 * h)
                for e in h * np.eye(3)])
nab = (dRL - np.einsum("klr,ksmv->lrsmv", G0, RL) - np.einsum("kls,rkmv->lrsmv", G0, RL)
       - np.einsum("klm,rskv->lrsmv", G0, RL) - np.einsum("klv,rsmk->lrsmv", G0, RL))
cyc = nab + np.einsum("mrsvl->lrsmv", nab) + np.einsum("vrslm->lrsmv", nab)
check("ビアンキ恒等式", np.abs(cyc).max() < 1e-9 and np.abs(nab).max() > 1e-3)
gP = np.array(g3f(*P), dtype=float)
giP = np.linalg.inv(gP)
# nabla_l Ric_{sv}, nabla_l R
nRic = np.einsum("rm,lrsmv->lsv", giP, nab)
nR = np.einsum("sv,lsv->l", giP, nRic)
divG = np.einsum("lm,lmv->v", giP, nRic) - 0.5 * nR
check("縮約したビアンキ恒等式", np.abs(divG).max() < 1e-9 and np.abs(nR).max() > 1e-3)

# ---------- 具体例 ----------
th, ph = sp.symbols("theta varphi", positive=True)
A_ = sp.symbols("a", positive=True)
gs = sp.diag(A_**2, A_**2 * sp.sin(th)**2)
Rs = riemann(gs, [th, ph])
Ric, S = ricci(Rs, gs)
check("球面 R_{th ph th ph}", zero(gs[0, 0] * Rs[0][1][0][1] - A_**2 * sp.sin(th)**2))
check("球面 リッチ", zero(Ric[0, 0] - 1) and zero(Ric[1, 1] - sp.sin(th)**2) and zero(Ric[0, 1]))
check("球面 R=2/a^2", zero(S - 2 / A_**2))
check("球面 R^ph_{th th ph}=-1", zero(Rs[1][0][0][1] + 1))

eta_, Xr = sp.symbols("eta X", positive=True)
gr = sp.diag(-Xr**2, 1)
Rr = riemann(gr, [eta_, Xr])
check("リンドラーは平ら", all(zero(Rr[i][j][k][l]) for i, j, k, l in itertools.product(range(2), repeat=4)))

t, xx, yy, zz = sp.symbols("t x y z")
c_ = sp.symbols("c", positive=True)
af = sp.Function("a")(t)
T = sp.symbols("x0")
af0 = sp.Function("a")(T / c_)
gf = sp.diag(-1, af0**2, af0**2, af0**2)
Rf = riemann(gf, [T, xx, yy, zz])
Ric, S = ricci(Rf, gf)
ad, add = sp.diff(af, t), sp.diff(af, t, 2)


def to_t(e):
    return sp.simplify(e.subs(T, c_ * t).doit())


check("FLRW R00", zero(to_t(Ric[0, 0]) + 3 * add / (c_**2 * af)))
check("FLRW Rij", zero(to_t(Ric[1, 1]) - (af * add + 2 * ad**2) / c_**2))
check("FLRW R0i と非対角", zero(Ric[0, 1]) and zero(Ric[1, 2]))
check("FLRW R", zero(to_t(S) - 6 * (add / af + ad**2 / af**2) / c_**2))
check("演習B1 R^1_{010}", zero(to_t(Rf[1][0][1][0]) + add / (c_**2 * af)))
t0 = sp.symbols("t0", positive=True)
tp = sp.symbols("tp", positive=True)
a23 = (tp / t0)**sp.Rational(2, 3)
check("演習B1 a''/a", zero(sp.diff(a23, tp, 2) / a23 + sp.Rational(2, 9) / tp**2) and sp.diff(a23, tp).subs({tp: 1, t0: 1}) > 0)

# R=0 だが平らでない
r, w = sp.symbols("r w")
gp = sp.diag(A_**2, A_**2 * sp.sin(th)**2, 1, sp.cosh(r / A_)**2)
Rp = riemann(gp, [th, ph, r, w])
Ric, S = ricci(Rp, gp)
check("積の空間 R=0", zero(S))
check("積の空間 曲率は0でない", not zero(Rp[0][1][0][1]) and not zero(Rp[2][3][2][3]))
check("積の空間 リッチは±g/a^2", all(zero(Ric[i, i] - gp[i, i] / A_**2 * (1 if i < 2 else -1)) for i in range(4)))

u, v_ = sp.symbols("u v")
gw = sp.Matrix([[xx**2 - yy**2, -1, 0, 0], [-1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
Rw = riemann(gw, [u, v_, xx, yy])
Ric, _ = ricci(Rw, gw)
check("平面波 リッチ0", all(zero(e) for e in Ric))
check("平面波 R^x_{uxu}=-1, R^y_{uyu}=+1", Rw[2][0][2][0] == -1 and Rw[3][0][3][0] == 1)
ev = np.linalg.eigvalsh(np.array(gw.subs({xx: 0.3, yy: 0.7}).tolist(), dtype=float))
check("平面波の符号は(-,+,+,+)", (ev < 0).sum() == 1 and (ev > 0).sum() == 3)

# 円錐：切り開いた平面の直交座標の一定ベクトルと比べるかわりに、平行移動を数値積分
k = math.sin(math.radians(40))


def cone(t, V):  # r=1 の円、(V^r, V^phi)
    return [k * k * V[1], -V[0]]


ve = solve_ivp(cone, (0, 2 * math.pi), [1.0, 0.0], rtol=1e-12, atol=1e-14).y[:, -1]
ang = math.atan2(k * ve[1], ve[0]) % (2 * math.pi)
check("円錐の一周のずれ 2pi(1-k)", abs(ang - 2 * math.pi * (1 - k)) < 1e-8)

# 演習A1
f = sp.Function("f")(r)
ga = sp.diag(1, f**2)
Ra = riemann(ga, [r, w])
_, S = ricci(Ra, ga)
check("演習A1", zero(Ra[0][1][0][1] + f * f.diff(r, 2)) and zero(S + 2 * f.diff(r, 2) / f))
fe = 1 + r**2
check("演習B2(3) の K", zero(-fe.diff(r, 2) / fe + 2 / (1 + r**2)))
for n in (3, 4):
    B = rng.normal(size=(n, n))
    gm = B @ B.T + np.eye(n)
    gi = np.linalg.inv(gm)
    T = np.einsum("rm,sv->rsmv", gm, gm) - np.einsum("rv,sm->rsmv", gm, gm)
    Ric = np.einsum("rm,rsmv->sv", gi, T)
    S = np.sum(gi * Ric)
    check(f"演習B2 n={n}", np.allclose(Ric, (n - 1) * gm) and np.allclose(S, n * (n - 1))
          and np.allclose(Ric - S * gm / 2, -(n - 1) * (n - 2) / 2 * gm))

# 演習B3：球面の座標の長方形を平行移動（正規直交の成分 p,q）
th0, dth, dph = 1.0, 0.4, 0.7


def sph(th_a, ph_a, dth_, dph_, V):
    def f_(s, V):
        t_ = th_a + s * dth_
        Vt, Vp = V
        return [math.sin(t_) * math.cos(t_) * dph_ * Vp, -(1 / math.tan(t_)) * (dth_ * Vp + dph_ * Vt)]
    return solve_ivp(f_, (0, 1), V, rtol=1e-12, atol=1e-14).y[:, -1]


V = [1.0, 0.0]
V = sph(th0, 0, dth, 0, V)
V = sph(th0 + dth, 0, 0, dph, V)
V = sph(th0 + dth, dph, -dth, 0, V)
V = sph(th0, dph, 0, -dph, V)
ang = math.atan2(math.sin(th0) * V[1], V[0])
exact = dph * (math.cos(th0) - math.cos(th0 + dth))
check("演習B3 の角＝面積/a^2", abs(ang - exact) < 1e-8)
d1 = 0.01
lead = math.cos(th0) * d1**2 * d1 / 2
diff = d1 * (math.cos(th0) - math.cos(th0 + d1)) - math.sin(th0) * d1 * d1
check("演習B3 の差の主な項", abs(diff / lead - 1) < 0.02)

# 演習A2：3次元の座標で2人の位置を作り、緯度の円の長さを測る
R_E = 6370.0
for d, want in ((1000.0, 98.8), (math.pi * R_E / 3, 50.0)):
    lat, dlon = d / R_E, 100.0 / R_E
    p1 = R_E * np.array([math.cos(lat), 0, math.sin(lat)])
    p2 = R_E * np.array([math.cos(lat) * math.cos(dlon), math.cos(lat) * math.sin(dlon), math.sin(lat)])
    chord = np.linalg.norm(p1 - p2)
    check(f"演習A2 d={d:.0f}: {chord:.2f} km", abs(chord - want) < 0.05)
check("演習A2 の道のり", abs(math.pi * R_E / 3 - 6.67e3) < 5)

# ---------- 弱い重力場：曲率と潮汐、演習C1 ----------
Xs = sp.symbols("T x y z")
_, px, py, pz = Xs
M = sp.Rational(1, 10**6)
Phi = -M / sp.sqrt(px**2 + py**2 + pz**2)
gw_ = sp.diag(-(1 + 2 * Phi), 1 - 2 * Phi, 1 - 2 * Phi, 1 - 2 * Phi)
G = christoffel(gw_, Xs, False)
p0 = {px: 1, py: sp.Rational(1, 2), pz: sp.Rational(-1, 3)}
for i, j in ((1, 1), (1, 2), (2, 3)):
    e = sp.diff(G[i][0][0], Xs[j]) + sum(G[i][j][l] * G[l][0][0] - G[i][0][l] * G[l][j][0] for l in range(4))
    exact_ = float(e.subs(p0).evalf(30))
    newton = float(sp.diff(Phi, Xs[i], Xs[j]).subs(p0).evalf(30))
    check(f"R^{i}_0{j}0 と ddPhi（相対差 {abs(exact_ / newton - 1):.1e}）", abs(exact_ / newton - 1) < 2e-5)

lam = sp.symbols("lam")
phi = sp.Function("phi")(px, py, pz)
lap = sum(sp.diff(phi, q, 2) for q in (px, py, pz))


def first_order_G(spatial):
    s = 1 if spatial else 0
    gl_ = sp.diag(-(1 + 2 * lam * phi), *[1 - 2 * s * lam * phi] * 3)
    Rl_ = riemann(gl_, Xs, False)
    Ric_, S_ = ricci(Rl_, gl_, False)
    Gt = Ric_ - S_ * gl_ / 2
    return sp.Matrix(4, 4, lambda i, j: sp.simplify(sp.diff(Gt[i, j], lam).subs(lam, 0).doit()))


G1 = first_order_G(True)
check("演習C1 G00=2Δφ", zero(G1[0, 0] - 2 * lap))
check("演習C1 ほかの成分は0", all(zero(G1[i, j]) for i in range(4) for j in range(4) if (i, j) != (0, 0)))
G2 = first_order_G(False)
check("演習C1 空間の補正なし", zero(G2[0, 0]) and zero(G2[1, 1] - (lap - phi.diff(px, 2))) and zero(G2[1, 2] + phi.diff(px, py)))

# ---------- 本文の数値 ----------
GM, RE, cc = 3.99e14, 6.37e6, 2.998e8
k_ = GM / RE**3
check("地表の GM/r^3", abs(k_ / 1.5e-6 - 1) < 0.05)
curv = k_ / cc**2
check("地表の曲率", abs(curv / 1.7e-23 - 1) < 0.02)
check("曲率の長さの尺度", abs(curv**-0.5 / 2.4e11 - 1) < 0.02)
h_ = 1.0
x1 = np.array([-500.0, RE])
x2 = np.array([500.0, RE])
acc = lambda p: -GM * p / np.linalg.norm(p)**3
check("1km の相対加速度 1.5 mm/s^2", abs(-(acc(x2) - acc(x1))[0] / 1.5e-3 - 1) < 0.05)
aE = 6.4e6
check("地球の大きさの球", abs(aE**2 / 4.1e13 - 1) < 0.01 and abs(2 / aE**2 / 4.9e-14 - 1) < 0.01)

# 査読の指摘で足した例
r, w = sp.symbols("r w")
g4 = sp.diag(-1, 1, (1 + r**2)**2, 1)
xs4 = [sp.Symbol("T4"), r, w, sp.Symbol("Z4")]
R4 = riemann(g4, xs4)
Ric4, S4 = ricci(R4, g4)
G4c = christoffel(g4, xs4)
gi4 = g4.inv()


def div_r(Tm, nu):
    return sp.simplify(sum(gi4[m, l] * (sp.diff(Tm[m, nu], xs4[l]) - sum(
        G4c[k][l][m] * Tm[k, nu] + G4c[k][l][nu] * Tm[m, k] for k in range(4)))
        for m in range(4) for l in range(4)))


check("R=-4/(1+r^2)", zero(S4 + 4 / (1 + r**2)))
check("リッチの発散 4r/(1+r^2)^2", zero(div_r(Ric4, 1) - 4 * r / (1 + r**2)**2))
check("G の発散は0", zero(div_r(Ric4 - S4 * g4 / 2, 1)))
for d_ in (0.1, 0.01):
    diff_ = math.cos(math.pi / 2) - math.cos(math.pi / 2 + d_) - d_
    check(f"演習B3 赤道の4次の項 d={d_}", abs(diff_ / (-d_**3 / 6) - 1) < 0.01)
gpw = sp.Matrix([[xx**2 - yy**2, -1, 0, 0], [-1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
Gpw = christoffel(gpw, [u, v_, xx, yy])
want = {(2, 0, 0): -xx, (3, 0, 0): yy, (1, 0, 2): -xx, (1, 2, 0): -xx, (1, 0, 3): yy, (1, 3, 0): yy}
check("平面波の Γ", all(zero(Gpw[a_][b_][c2] - want.get((a_, b_, c2), 0))
                        for a_, b_, c2 in itertools.product(range(4), repeat=3)))

print("FAIL:", len(FAILS))
raise SystemExit(1 if FAILS else 0)
