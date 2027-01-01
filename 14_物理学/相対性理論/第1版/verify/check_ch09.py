"""第9章の式と数値の検算。不一致なら assert で止まる（非0終了）。

曲率は M4 定義6.7 のクリストッフェル記号の式から自分で組み立て、球面で確かめてから使う。
乱数は式の照合用の点の値を作るだけで、シードを固定する。
"""
import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp, quad

rng = np.random.default_rng(20270102)
G_N, c0 = 6.6743e-11, 299792458.0
ETA = sp.diag(-1, 1, 1, 1)


# ---------- 曲率の計算（記号） ----------
def christoffel(g, x):
    n = len(x)
    gi = g.inv()
    dg = [[[sp.diff(g[a, b], x[d]) for b in range(n)] for a in range(n)] for d in range(n)]
    return [[[sp.simplify(sum(gi[k, l] * (dg[i][j][l] + dg[j][i][l] - dg[l][i][j]) for l in range(n)) / 2)
              for j in range(n)] for i in range(n)] for k in range(n)]


def ricci(g, x, Gam=None):
    n = len(x)
    Gam = Gam or christoffel(g, x)
    Ric = sp.zeros(n)
    for s in range(n):
        for v in range(n):
            Ric[s, v] = sp.simplify(sum(
                sp.diff(Gam[r][v][s], x[r]) - sp.diff(Gam[r][r][s], x[v])
                + sum(Gam[r][r][l] * Gam[l][v][s] - Gam[r][v][l] * Gam[l][r][s] for l in range(n))
                for r in range(n)))
    return Ric


def scalar(g, Ric):
    gi = g.inv()
    return sp.simplify(sum(gi[i, j] * Ric[i, j] for i in range(gi.rows) for j in range(gi.rows)))


def divergence(T, g, x, Gam):
    """反変テンソル T^{mu nu} の nabla_mu T^{mu nu}"""
    n = len(x)
    return [sp.simplify(sum(sp.diff(T[m, v], x[m])
                            + sum(Gam[m][m][l] * T[l, v] + Gam[v][m][l] * T[m, l] for l in range(n))
                            for m in range(n))) for v in range(n)]


# 球面で曲率の関数を確かめる
a, th, ph = sp.symbols("a theta phi", positive=True)
gs = sp.diag(a**2, a**2 * sp.sin(th) ** 2)
assert sp.simplify(scalar(gs, ricci(gs, [th, ph])) - 2 / a**2) == 0

# ---------- FLRW: 流体の式、b=-a/2、R_{mn}=kT の不都合 ----------
t, x, y, z, c = sp.symbols("t x y z c", positive=True)
af, rho, p = sp.Function("a")(t), sp.Function("rho")(t), sp.Function("p")(t)
X = [t, x, y, z]  # 座標は (t,x,y,z)
g = sp.diag(-c**2, af**2, af**2, af**2)
Gam = christoffel(g, X)
u = [sp.Integer(1), 0, 0, 0]  # dt/dtau=1
gi = g.inv()
T = sp.Matrix(4, 4, lambda i, j: (rho + p / c**2) * u[i] * u[j] + p * gi[i, j])
div = divergence(T, g, X, Gam)
energy = sp.diff(rho, t) + 3 * sp.diff(af, t) / af * (rho + p / c**2)
assert sp.simplify(div[0] - energy) == 0 and all(d == 0 for d in div[1:])

# 塵と放射の保存量は、微分方程式を数値積分して確かめる
H = lambda s: 2 / (3 * s)  # a=t^(2/3)
for w, power in ((0.0, 3), (1.0 / 3.0, 4)):
    sol = solve_ivp(lambda s, r: -3 * H(s) * (1 + w) * r, (1.0, 5.0), [1.0], rtol=1e-11, atol=1e-13)
    assert abs(sol.y[0, -1] * (5.0 ** (2 / 3)) ** power - 1) < 1e-8

Ric = ricci(g, X, Gam)
R = scalar(g, Ric)
pw = {af: t ** sp.Rational(2, 3)}
assert sp.simplify(R.subs(pw).doit() - sp.Rational(4, 3) / (c**2 * t**2)) == 0
aa, bb, Lp = sp.symbols("aa bb Lp")
E = aa * Ric + bb * R * g + Lp * g
E_up = gi * E * gi
dE = divergence(E_up, g, X, Gam)
dE0 = sp.simplify(dE[0].subs(pw).doit())
assert sp.solve(dE0, bb) == [-aa / 2]
assert all(sp.simplify(d.subs(bb, -aa / 2)) == 0 for d in dE)

# 第8章の例 ds^2=-c^2dt^2+dr^2+(1+r^2)^2 dphi^2+dz^2 でも R_{mn} の発散は 0 でない
r, vp = sp.symbols("r vphi", positive=True)
Xc = [t, r, vp, z]
gc = sp.diag(-c**2, 1, (1 + r**2) ** 2, 1)
Gc = christoffel(gc, Xc)
Rc = ricci(gc, Xc, Gc)
dRc = divergence(gc.inv() * Rc * gc.inv(), gc, Xc, Gc)
assert sp.simplify(dRc[1] - 4 * r / (1 + r**2) ** 2) == 0

# ---------- 静止した流体のつり合い（圧力の式 9.5 と発散を照合） ----------
phi = sp.Function("phi")(x)
rr, pp = sp.Function("r")(x), sp.Function("p")(x)
gst = sp.diag(-c**2 * (1 + 2 * phi), 1, 1, 1)
Gst = christoffel(gst, X)
u0 = 1 / sp.sqrt(1 + 2 * phi)
Tst = sp.Matrix(4, 4, lambda i, j: (rr + pp / c**2) * (u0**2 if i == j == 0 else 0) + pp * gst.inv()[i, j])
dst = divergence(Tst, gst, X, Gst)
hydro = sp.diff(pp, x) + (rr * c**2 + pp) * sp.diff(phi, x) / (1 + 2 * phi)
assert sp.simplify(dst[1] - hydro) == 0


# ---------- 点の上の値（計量の値、1階、2階の微分）から曲率を作る ----------
def sym_rand(scale):
    m = rng.normal(size=(4, 4)) * scale
    return (m + m.T) / 2


def ricci_point(g0, d1, d2):
    """d1[c][a,b]=∂_c g_ab, d2[c][d][a,b]=∂_c∂_d g_ab（数値または記号）"""
    gi = np.linalg.inv(g0)
    dgi = [-gi @ d1[k] @ gi for k in range(4)]
    low = [[[(d1[i][j, l] + d1[j][i, l] - d1[l][i, j]) / 2 for j in range(4)] for i in range(4)] for l in range(4)]
    Gam = np.empty((4, 4, 4), dtype=object)
    dGam = np.empty((4, 4, 4, 4), dtype=object)
    for k in range(4):
        for i in range(4):
            for j in range(4):
                Gam[k, i, j] = sum(gi[k, l] * low[l][i][j] for l in range(4))
                for m in range(4):
                    dGam[m, k, i, j] = sum(
                        dgi[m][k, l] * low[l][i][j]
                        + gi[k, l] * (d2[m][i][j, l] + d2[m][j][i, l] - d2[m][l][i, j]) / 2 for l in range(4))
    Ric = np.empty((4, 4), dtype=object)
    for s in range(4):
        for v in range(4):
            Ric[s, v] = sum(
                dGam[r_, r_, v, s] - dGam[v, r_, r_, s]
                + sum(Gam[r_, r_, l] * Gam[l, v, s] - Gam[r_, v, l] * Gam[l, r_, s] for l in range(4))
                for r_ in range(4))
    return Ric


eta = np.diag([-1.0, 1, 1, 1])

# 1次の曲率の式 R=1/2(∂∂h+∂∂h-□h-∂∂trh) を、完全な曲率の計算の微小振幅と比べる
d2h = [[sym_rand(1.0) for _ in range(4)] for _ in range(4)]
d2h = [[(d2h[i][j] + d2h[j][i]) / 2 for j in range(4)] for i in range(4)]
d1h = [sym_rand(1.0) for _ in range(4)]
eps = 1e-6
full = lambda e: ricci_point(eta + 0 * eta, [e * m for m in d1h], [[e * m for m in row] for row in d2h]).astype(float)
numeric = (full(eps) - full(-eps)) / (2 * eps)
formula = np.zeros((4, 4))
for s in range(4):
    for v in range(4):
        formula[s, v] = sum(eta[r_, r_] * (d2h[s][r_][r_, v] + d2h[v][r_][r_, s] - d2h[r_][r_][s, v]
                                           - d2h[s][v][r_, r_]) for r_ in range(4)) / 2
assert np.allclose(numeric, formula, atol=1e-8)

# 線形化：H=0 なら G = -1/2 □hbar（代数として H を使う一般の式を確かめる）
trh = [[sum(eta[k, k] * d2h[i][j][k, k] for k in range(4)) for j in range(4)] for i in range(4)]
hbar = [[d2h[i][j] - eta * trh[i][j] / 2 for j in range(4)] for i in range(4)]
dH = np.array([[sum(eta[r_, r_] * hbar[s][r_][r_, v] for r_ in range(4)) for v in range(4)] for s in range(4)])
box = sum(eta[k, k] * hbar[k][k] for k in range(4))
Gl = formula - eta * np.sum(eta * formula) / 2
assert np.allclose(Gl, (dH + dH.T) / 2 - eta * np.sum(eta * dH) / 2 - box / 2)

# 時間の2階微分が G^{0 nu} に現れない（点の値をランダムに、2階の時間微分だけを記号にする）
S = [[sp.Symbol(f"s{min(i, j)}{max(i, j)}") for j in range(4)] for i in range(4)]
g0 = eta + sym_rand(0.08)
d1 = [sym_rand(0.3) for _ in range(4)]
d2 = [[sym_rand(0.3) for _ in range(4)] for _ in range(4)]
d2 = [[(d2[i][j] + d2[j][i]) / 2 for j in range(4)] for i in range(4)]
d2sym = [[d2[i][j].astype(object) for j in range(4)] for i in range(4)]
d2sym[0][0] = np.array(S, dtype=object)
Rp = ricci_point(g0, d1, d2sym)
gi0 = np.linalg.inv(g0)
Rsc = sum(gi0[i, j] * Rp[i, j] for i in range(4) for j in range(4))
Gup = gi0 @ (Rp - g0 * Rsc / 2) @ gi0
syms = sorted({s for row in S for s in row}, key=str)
coef = lambda e: max(abs(float(sp.expand(e).coeff(s))) for s in syms)
assert max(coef(Gup[0, v]) for v in range(4)) < 1e-10
assert max(coef(Gup[i, j]) for i in (1, 2, 3) for j in (1, 2, 3)) > 1e-3  # 空間の成分には現れる

# ---------- 弱い静的な場 ----------
e = sp.Symbol("e")
f1, f2 = sp.Function("f")(x, y, z), sp.Function("q")(x, y, z)
gw = sp.diag(-(1 + 2 * e * f1), 1 - 2 * e * f2, 1 - 2 * e * f2, 1 - 2 * e * f2)  # x^0=ct
Xw = [t, x, y, z]
Rw = ricci(gw, Xw)
lin = Rw.applyfunc(lambda s: sp.simplify(sp.diff(s, e).subs(e, 0)))
lap = lambda f: sum(sp.diff(f, v, 2) for v in (x, y, z))
chi = f2 - f1
assert sp.simplify(lin[0, 0] - lap(f1)) == 0
for i, vi in enumerate((x, y, z), 1):
    for j, vj in enumerate((x, y, z), 1):
        assert sp.simplify(lin[i, j] - sp.diff(chi, vi, vj) - (lap(f2) if i == j else 0)) == 0
Rlin = -lin[0, 0] + lin[1, 1] + lin[2, 2] + lin[3, 3]
Glin = lin - ETA * Rlin / 2
assert sp.simplify(Glin[0, 0] - 2 * lap(f2)) == 0
for i, vi in enumerate((x, y, z), 1):
    for j, vj in enumerate((x, y, z), 1):
        assert sp.simplify(Glin[i, j] - sp.diff(chi, vi, vj) + (lap(chi) if i == j else 0)) == 0

# 静止した流体のトレース反転: T00 - T g00/2 = (rho c^2+3p)(-g00)/2
g00, r0, p0 = sp.symbols("g00 r0 p0")
gm = sp.diag(g00, 1, 1, 1)
ud = sp.Matrix([g00 * c / sp.sqrt(-g00), 0, 0, 0])
Tlow = (r0 + p0 / c**2) * ud * ud.T + p0 * gm
tr = sum(gm.inv()[i, i] * Tlow[i, i] for i in range(4))
assert sp.simplify(tr - (-r0 * c**2 + 3 * p0)) == 0
assert sp.simplify(Tlow[0, 0] - tr * g00 / 2 - (r0 * c**2 + 3 * p0) * (-g00) / 2) == 0

# 一定密度の球：球対称のポアソン方程式を数値で解き、閉じた式と比べる（G rho=1, a0=1）
rhs = lambda s, y_: [y_[1], 4 * np.pi * (1.0 if s < 1 else 0.0) - 2 * y_[1] / s]
s0 = 1e-6
Mg = 4 * np.pi / 3
phi_exact = lambda s: -Mg / 2 * (3 - s**2) if s <= 1 else -Mg / s
sol = solve_ivp(rhs, (s0, 1.0), [phi_exact(s0), 4 * np.pi * s0 / 3], rtol=1e-11, atol=1e-13)
sol2 = solve_ivp(rhs, (1.0 + 1e-12, 3.0), sol.y[:, -1], rtol=1e-11, atol=1e-13)
assert abs(sol.y[0, -1] - phi_exact(1.0)) < 1e-6 and abs(sol2.y[0, -1] - phi_exact(3.0)) < 1e-6
phic = 3 * 6.67e-11 * 2.0e30 / (2 * 7.0e8 * (3.0e8) ** 2)
assert 3.1e-6 < phic < 3.25e-6
assert abs(quad(lambda s: 6.67e-11 * 2.0e30 * s / 7.0e8**3, 7.0e8, 0)[0] - (-6.67e-11 * 2.0e30 / (2 * 7.0e8))) < 1e3

# 係数の大きさ
kappa = 8 * np.pi * G_N / c0**4
assert abs(kappa / 2.08e-43 - 1) < 5e-3
assert abs(kappa * 1.0e3 * c0**2 / 1.9e-23 - 1) < 0.03
assert abs(8 * np.pi * 6.67e-11 * 1.0e3 / 9.00e16 / 1.86e-23 - 1) < 5e-3

# ---------- 宇宙定数 ----------
rs, Lam, th2 = sp.symbols("rs Lambda theta")
f = 1 - rs / r - Lam * r**2 / 3
gL = sp.diag(-f, 1 / f, r**2, r**2 * sp.sin(th2) ** 2)  # x^0=ct
XL = [t, r, th2, vp]
GamL = christoffel(gL, XL)
RL = ricci(gL, XL, GamL)
assert all(sp.simplify(RL[i, j] - Lam * gL[i, j]) == 0 for i in range(4) for j in range(4))
# 静止した瞬間の d^2r/d(ct)^2 = -Gamma^r_00 の主な項が -rs/(2r^2)+Lambda r/3
eL = sp.Symbol("eL")
acc = -GamL[1][0][0].subs({rs: eL * rs, Lam: eL * Lam})
assert sp.simplify(sp.series(acc, eL, 0, 2).removeO().coeff(eL) - (-rs / (2 * r**2) + Lam * r / 3)) == 0

H0 = 67.4e3 / 3.0857e22
Lam_v = 3 * (1 - 0.315) * H0**2 / c0**2
assert abs(Lam_v / 1.09e-52 - 1) < 5e-3
assert abs(Lam_v / 1.088e-52 - 1) < 0.01  # PDG の表の値
assert abs(1.09e-52 * c0**2 / (8 * np.pi * G_N) / 5.8e-27 - 1) < 0.01
rr_ = 1.50e11
assert abs(1.33e20 / rr_**2 / 5.9e-3 - 1) < 0.01
assert abs(1.09e-52 * 9e16 * rr_ / 3 / 4.9e-25 - 1) < 0.01
assert abs(1.09e-52 * 9e16 * rr_**3 / (3 * 1.33e20) / 8.3e-23 - 1) < 0.01

# ---------- 作用の変分：-N(t)^2dt^2 + a(t)^2 dx^2 に縮めた作用の停留 ----------
Nf, Af, L0 = sp.Function("N")(t), sp.Function("A")(t), sp.Symbol("L0")
gm2 = sp.diag(-Nf**2, Af**2, Af**2, Af**2)  # c=1
Gm = christoffel(gm2, X)
Rm = ricci(gm2, X, Gm)
Rs = scalar(gm2, Rm)
Lag = (Rs - 2 * L0) * Nf * Af**3


def euler(L, q):
    d1q, d2q = sp.diff(q, t), sp.diff(q, t, 2)
    return sp.diff(L, q) - sp.diff(sp.diff(L, d1q), t) + sp.diff(sp.diff(L, d2q), t, 2)


Gmn = Rm - gm2 * Rs / 2 + L0 * gm2
gi2 = gm2.inv()
for q, idx in ((Nf, (0,)), (Af, (1, 2, 3))):
    # delta g^{mn} = -2 g^{mm} delta q/q（対角）。作用の密度の変分は G_mn delta g^mn sqrt|g|
    expect = sum(Gmn[i, i] * (-2 * gi2[i, i] / q) for i in idx) * Nf * Af**3
    assert sp.simplify(euler(Lag, q) - expect) == 0


# ---------- 電磁場の T を作用の数値微分から ----------
F = rng.normal(size=(4, 4))
F = F - F.T


def lag_density(ginv):
    return -0.25 * np.einsum("ab,cd,ac,bd->", F, F, ginv, ginv) * np.sqrt(abs(np.linalg.det(np.linalg.inv(ginv))))


gmn = eta + sym_rand(0.05)
gin = np.linalg.inv(gmn)
Tnum = np.zeros((4, 4))
for m in range(4):
    for n_ in range(4):
        k = np.zeros((4, 4))
        k[m, n_] += 0.5
        k[n_, m] += 0.5
        Tnum[m, n_] = -2 / np.sqrt(abs(np.linalg.det(gmn))) * (lag_density(gin + 1e-6 * k) - lag_density(gin - 1e-6 * k)) / 2e-6
Fup = gin @ F @ gin
Tform = F @ gin @ F.T - 0.25 * gmn * np.sum(F * Fup)
assert np.allclose(Tnum, Tform, atol=1e-6)
assert abs(np.sum(gin * Tform)) < 1e-10  # トレース0

# 行列式の変化（補題）
k = sym_rand(1.0)
num = (np.sqrt(-np.linalg.det(gmn + 1e-6 * k)) - np.sqrt(-np.linalg.det(gmn - 1e-6 * k))) / 2e-6
assert abs(num - 0.5 * np.sqrt(-np.linalg.det(gmn)) * np.sum(gin * k)) < 1e-7

# ---------- 塵の例（演習）：自由な粒子の数を数えて密度の形を確かめる ----------
vs = np.linspace(-0.9, 0.9, 400001)  # c=1, x=vt
weight = (1 + vs**2)  # 速さの分布 g(v)


def rest_density(time, v_c):
    half = 0.005 * time
    xs = vs * time
    sel = np.abs(xs - v_c * time) < half
    n_lab = weight[sel].sum() * (vs[1] - vs[0]) / (2 * half)
    return n_lab * np.sqrt(1 - v_c**2)  # 静止系の密度 = 実験室の数密度 / gamma


for v_c in (0.0, 0.4, -0.6):
    d1_, d2_ = rest_density(1.0, v_c), rest_density(3.0, v_c)
    tau1, tau2 = np.sqrt(1 - v_c**2), 3 * np.sqrt(1 - v_c**2)
    assert abs(d1_ * tau1 / (d2_ * tau2) - 1) < 2e-3
# 記号でも発散を確かめる
cs, C = sp.symbols("c C", positive=True)
fz = sp.Function("f")
tau = sp.sqrt(t**2 - x**2 / cs**2)
rho_d = C / tau * fz(x / (cs * t))
um = [cs * t / tau, x / tau]  # x^0=ct
x0 = sp.Symbol("x0", positive=True)
sub = {t: x0 / cs}
for v in range(2):
    d = sp.diff((rho_d * um[0] * um[v]).subs(sub), x0) + sp.diff((rho_d * um[1] * um[v]).subs(sub), x)
    assert sp.simplify(d.doit()) == 0

# ---------- 平面波の例：Ricci は 0、曲率は 0 でない ----------
U, V = sp.symbols("U V")
gp = sp.Matrix([[x**2 - y**2, -1, 0, 0], [-1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
Xp = [U, V, x, y]
Gp = christoffel(gp, Xp)
assert ricci(gp, Xp, Gp) == sp.zeros(4)
Rxuxu = sp.diff(Gp[2][0][0], x) - sp.diff(Gp[2][2][0], U) + sum(
    Gp[2][2][l] * Gp[l][0][0] - Gp[2][0][l] * Gp[l][2][0] for l in range(4))
assert sp.simplify(Rxuxu) == -1

# ---------- 横波でトレース0の重力波 ----------
hp, hx = sp.Function("hp")(t - z), sp.Function("hx")(t - z)  # c=1
gh = sp.Matrix([[-1, 0, 0, 0], [0, 1 + e * hp, e * hx, 0], [0, e * hx, 1 - e * hp, 0], [0, 0, 0, 1]])
Gh = christoffel(gh, X)
first = lambda s: sp.simplify(sp.diff(s, e).subs(e, 0))
hmat = {(1, 1): hp, (2, 2): -hp, (1, 2): hx, (2, 1): hx}
for i in range(1, 4):
    assert sp.simplify(Gh[i][0][0]) == 0
    for j in range(1, 4):
        Ri0j0 = sp.diff(Gh[i][0][0], X[j]) - sp.diff(Gh[i][j][0], t) + sum(
            Gh[i][j][l] * Gh[l][0][0] - Gh[i][0][l] * Gh[l][j][0] for l in range(4))
        assert sp.simplify(first(Ri0j0) + sp.diff(hmat.get((i, j), 0), t, 2) / 2) == 0
Rh = ricci(gh, X, Gh)
assert all(first(Rh[i, j]) == 0 for i in range(4) for j in range(4))

# 測地線偏差を数値積分し、座標の固有距離と比べる（h は見やすい大きさ h0=1e-4）
h0, om, L, t1 = 1.0e-4, 2.0, 1.0, 4.0
smooth = lambda s: 0.0 if s <= 0 else (1.0 if s >= t1 else (s / t1) ** 3 * (10 - 15 * s / t1 + 6 * (s / t1) ** 2))
ts = sp.Symbol("ts")
win = (ts / t1) ** 3 * (10 - 15 * ts / t1 + 6 * (ts / t1) ** 2)
ddh_mid = sp.lambdify(ts, sp.diff(h0 * win * sp.sin(om * ts), ts, 2), "math")
ddh = lambda s: ddh_mid(s) if 0 < s < t1 else (-h0 * om**2 * np.sin(om * s) if s >= t1 else 0.0)
for ang in (0.0, np.pi / 8, np.pi / 2):
    n = np.array([np.cos(ang), np.sin(ang)])
    M = lambda s: ddh(s) * np.array([[1.0, 0], [0, -1]]) / 2
    sol = solve_ivp(lambda s, y_: np.r_[y_[2:], M(s) @ y_[:2]], (0, 12), np.r_[L * n, 0, 0],
                    rtol=1e-12, atol=1e-14, max_step=0.05, dense_output=True)
    for s in (6.0, 9.3, 12.0):
        xi = sol.sol(s)[:2]
        hh = h0 * smooth(s) * np.sin(om * s)
        proper = L * np.sqrt(n @ (np.eye(2) + hh * np.array([[1, 0], [0, -1]])) @ n)
        assert abs(np.linalg.norm(xi) - proper) < 0.02 * h0  # 差は2次（t^2 に比例する項を含む）
        assert abs(proper - L - 0.5 * L * hh * np.cos(2 * ang)) < h0**2

# 観測の数値
assert np.isclose(1.0e-21 * 4.0e3, 4.0e-18) and np.isclose(0.5 * 1.0e-21 * 4.0e3, 2.0e-18)
assert 1.15e6 < c0 / 250 < 1.25e6 and 8.5e6 < c0 / 35 < 8.65e6

# ---------- 静止した流体のつり合い（演習9.4(3)の解答の式） ----------
zz = sp.Symbol("zz")
N2, pf, rf = sp.Function("N2")(zz), sp.Function("pf")(zz), sp.Function("rf")(zz)  # c=1, g00=-N2
gs = sp.diag(-N2, 1, 1, 1)
Xs = [t, x, y, zz]
us = [1 / sp.sqrt(N2), 0, 0, 0]
Ts = sp.Matrix(4, 4, lambda a, b: (rf + pf) * us[a] * us[b] + pf * gs.inv()[a, b])
dz = divergence(Ts, gs, Xs, christoffel(gs, Xs))[3]
assert sp.simplify(dz - (sp.diff(pf, zz) + (rf + pf) * sp.diff(sp.log(sp.sqrt(N2)), zz))) == 0

print("check_ch09: all assertions passed")
