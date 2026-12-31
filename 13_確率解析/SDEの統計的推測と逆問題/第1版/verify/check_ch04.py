"""第4章の数値・恒等式・有限の反例の検算。不一致なら非0で終了する。"""
import sys

import numpy as np
import sympy as sp
from numpy.polynomial import hermite_e as He
from scipy.integrate import quad
from scipy.optimize import minimize
from scipy.stats import beta as beta_dist
from scipy.stats import gamma as gamma_dist
from scipy.stats import ncx2, norm

FAIL = []


def check(name, cond):
    cond = bool(cond)
    if not cond:
        FAIL.append(name)
    print(("ok " if cond else "NG ") + name)


def close(a, b, tol):
    return abs(float(a) - float(b)) <= tol


def integ(f, z):
    return float(np.sum((f[1:] + f[:-1]) * np.diff(z)) / 2)


# --- ランペルティ：CIR ---
x, g = sp.symbols("x gamma", positive=True)
k, m = sp.symbols("kappa m", positive=True)
y = sp.symbols("y", positive=True)
X_of_y = (g * y / 2) ** 2
# b_Y = b/sigma - sigma'/2, sigma'=gamma/(2 sqrt(x))
bY = sp.simplify(k * (m - X_of_y) / (g * (g * y / 2)) - g / (4 * (g * y / 2)))
claim = (4 * k * m - g**2) / (2 * g**2 * y) - k * y / 2
check("CIR Lamperti drift", sp.simplify(bY - claim) == 0)
check("Feller equality 2km=g^2", sp.simplify(claim.subs(m, g**2 / (2 * k)) - (1 / (2 * y) - k * y / 2)) == 0)
check("reidai lamp", sp.simplify(claim.subs({k: 1, m: 1, g: 1}) - (sp.Rational(3, 2) / y - y / 2)) == 0)

# --- 多次元の可積分条件 ---
x1, x2 = sp.symbols("x1 x2", real=True)


def curls(M):
    return [sp.simplify(sp.diff(M[i, 1], x1) - sp.diff(M[i, 0], x2)) for i in range(2)]


check("cex 2d not integrable", curls(sp.Matrix([[1, 0], [x2, 1]]).inv()) == [0, 1])
Rm = sp.Matrix([[sp.cos(x1), -sp.sin(x1)], [sp.sin(x1), sp.cos(x1)]])
check("rotation: R R^T = I", sp.simplify(Rm * Rm.T - sp.eye(2)) == sp.zeros(2))
check("rotation: sigma^-1 row1 not gradient", sp.simplify(curls(Rm.T)[0] + sp.cos(x1)) == 0
      or sp.simplify(curls(Rm.T)[0] - sp.cos(x1)) == 0)
check("enshu B1(1) integrable", curls(sp.Matrix([[1 + x1**2, 0], [0, 1]]).inv()) == [0, 0])
check("enshu B1(2) not integrable", curls(sp.Matrix([[1, x1], [0, 1]]).inv())[0] != 0)


# --- 反例 dX=(1+X^2) dW の定常密度 ---
def dens(z):
    return (2 / np.pi) / (1 + z**2) ** 2


mass, _ = quad(dens, -np.inf, np.inf)
mean, _ = quad(lambda z: z * dens(z), -np.inf, np.inf)
m2, _ = quad(lambda z: z**2 * dens(z), -np.inf, np.inf)
check("inv mass", close(mass, 1, 1e-8))
check("inv mean 0", close(mean, 0, 1e-8))
check("inv second moment", close(m2, 1, 1e-6))
xs_ = sp.symbols("xs", real=True)
check("cex int: (phi')^2 sigma^2 mu' = 2/pi",
      sp.simplify((1 + xs_**2) ** 2 * (2 / sp.pi) / (1 + xs_**2) ** 2 - 2 / sp.pi) == 0)
# Y = arctan X のドリフト: (1/2) F'' sigma^2 = -x
check("cex arctan drift",
      sp.simplify(sp.diff(sp.atan(xs_), xs_, 2) * (1 + xs_**2) ** 2 / 2 + xs_) == 0)

# --- CIR 条件付き分散（PR4 定理7.14 から） ---
kap, mu, nu, t, xx = sp.symbols("kap mu nu t xx", positive=True)
var = (mu * nu**2 / (2 * kap)) * (1 - sp.exp(-2 * kap * t)) + (
    nu**2 * (xx - mu) / kap
) * (sp.exp(-kap * t) - sp.exp(-2 * kap * t))
ph = sp.exp(-kap * t)
claim_v = xx * nu**2 / kap * (ph - ph**2) + mu * nu**2 / (2 * kap) * (1 - ph) ** 2
check("CIR cond var", sp.simplify(var - claim_v) == 0)

# --- ピアソン固有値 ---
th, sigo, xv = sp.symbols("theta sigma x", positive=True)


def L_ou(f):
    return -th * xv * sp.diff(f, xv) + (sigo**2 / 2) * sp.diff(f, xv, 2)


check("OU eigenvalue deg1", sp.simplify(L_ou(xv) + th * xv) == 0)
f2 = xv**2 - sigo**2 / (2 * th)
check("OU He2", sp.simplify(L_ou(f2) + 2 * th * f2) == 0)

f = x - m
Lf = k * (m - x) * sp.diff(f, x) + (g**2 * x / 2) * sp.diff(f, x, 2)
check("CIR deg1", sp.simplify(Lf + k * f) == 0)

q = 2 * k * m / g**2
r = 2 * k / g**2
a = q - 1
z = r * x
check("CIR laguerre L1 prop. to x-m", sp.simplify((a + 1 - z) + r * (x - m)) == 0)
L2 = z**2 / 2 - (a + 2) * z + (a + 1) * (a + 2) / 2
LfL = k * (m - x) * sp.diff(L2, x) + (g**2 * x / 2) * sp.diff(L2, x, 2)
check("CIR deg2", sp.simplify(LfL + 2 * k * L2) == 0)
phi2 = x**2 - (2 * m + g**2 / k) * x + m / 2 * (2 * m + g**2 / k)
check("CIR phi2", sp.simplify(k * (m - x) * sp.diff(phi2, x) + g**2 * x / 2 * sp.diff(phi2, x, 2) + 2 * k * phi2) == 0)
check("CIR phi2 centered form", sp.simplify(phi2 - ((x - m) ** 2 - g**2 / k * (x - m / 2))) == 0)

# ヤコビ: 固有値（-L の）の符号とベータ型の不変密度
xj = sp.symbols("xj", positive=True)
ok = True
for nn in (1, 2, 3, 4):
    lead = sp.Poly(sp.expand(k * (m - xj) * sp.diff(xj**nn, xj)
                             + g**2 * xj * (1 - xj) / 2 * sp.diff(xj**nn, xj, 2)), xj).coeff_monomial(xj**nn)
    ok &= sp.simplify(-lead - (nn * k + nn * (nn - 1) * g**2 / 2)) == 0
check("Jacobi eigenvalue table", ok)
al, be = 2 * k * m / g**2, 2 * k * (1 - m) / g**2
pd = xj ** (al - 1) * (1 - xj) ** (be - 1)
flux = k * (m - xj) * pd - sp.diff(g**2 * xj * (1 - xj) * pd / 2, xj)
check("Jacobi beta zero flux", sp.simplify(flux / pd) == 0)
check("Jacobi example alpha=1/2", al.subs({k: 1, m: sp.Rational(1, 4), g: 1}) == sp.Rational(1, 2))
assert beta_dist  # 使っている分布の名前

# 固有値重なりの例: L(x^2+a x+b) = (2-a)x+(a+1)
al_, be_ = sp.symbols("al_ be_")
p_ = xv**2 + al_ * xv + be_
Lp = sp.expand((1 - xv) * sp.diff(p_, xv) + (1 + 2 * xv**2) / 2 * sp.diff(p_, xv, 2))
check("double eigenvalue: L phi", sp.simplify(Lp - ((2 - al_) * xv + al_ + 1)) == 0)
check("double eigenvalue: no solution", sp.solve([2 - al_, al_ + 1], [al_]) == [])

# --- 変数変換（式 eq:04-jac）: 幾何ブラウン運動で両辺を別々に計算 ---
from scipy.stats import lognorm

mg, sg, Dg, x0g, y1g = 0.3, 0.7, 0.5, 1.2, 1.9
px = lognorm.pdf(y1g, s=sg * np.sqrt(Dg), scale=x0g * np.exp((mg - sg**2 / 2) * Dg))
py = norm.pdf(np.log(y1g) / sg, loc=np.log(x0g) / sg + (mg - sg**2 / 2) / sg * Dg, scale=np.sqrt(Dg))
check("jacobian (GBM)", close(px, py / (sg * y1g), 1e-12))

# --- OU の1次推定関数と条件付き最尤 ---
rng = np.random.default_rng(1)
path = [1.0]
for _ in range(60):
    path.append(0.6 * path[-1] + 0.5 * rng.standard_normal())
path = np.array(path)
u, w = path[:-1], path[1:]
ef_root = (u @ w) / (u @ u)
res = minimize(lambda p: 0.5 * len(u) * p[1] + ((w - p[0] * u) ** 2).sum() / (2 * np.exp(p[1])),
               [0.3, 0.0], method="Nelder-Mead", options={"xatol": 1e-9, "fatol": 1e-12, "maxiter": 2000})
check("OU EF equals conditional MLE (sigma free)", close(res.x[0], ef_root, 1e-6))


# sigma 既知では一致しない: sigma=1, Delta=1, 観測 (1,1,0)
def ll_known(t_):
    v = (1 - np.exp(-2 * t_)) / (2 * t_)
    ph_ = np.exp(-t_)
    R = (1 - ph_) ** 2 + (0 - ph_) ** 2
    return -np.log(v) - R / (2 * v)


h = 1e-5
score = (ll_known(np.log(2) + h) - ll_known(np.log(2) - h)) / (2 * h)
check("OU sigma known: score at EF root 0.417", close(score, 0.4174, 5e-4))

# --- 数値：CIR 遷移の平均・分散・密度 ---
kap0, m0, g0, dt, x0 = 0.8, 1.0, 0.4, 0.5, 1.2
c = g0**2 * (1 - np.exp(-kap0 * dt)) / (4 * kap0)
df = 4 * kap0 * m0 / g0**2
nc = x0 * np.exp(-kap0 * dt) / c
mean_th = m0 + (x0 - m0) * np.exp(-kap0 * dt)
check("CIR ncx2 mean", close(c * (df + nc), mean_th, 1e-12))
var_th = x0 * g0**2 / kap0 * (np.exp(-kap0 * dt) - np.exp(-2 * kap0 * dt)) + m0 * g0**2 / (
    2 * kap0
) * (1 - np.exp(-kap0 * dt)) ** 2
check("CIR ncx2 var", close(c**2 * 2 * (df + 2 * nc), var_th, 1e-12))
ys = np.linspace(1e-6, 8, 4000)
check("CIR dens integral", close(integ(ncx2.pdf(ys / c, df, nc) / c, ys), 1, 2e-3))

# --- OU の定義どおりの標準化とエルミート展開 ---
th0, Dlt, y0 = 1.0, 0.5, 0.3
mZ = -y0 * (1 - np.exp(-th0 * Dlt)) / np.sqrt(Dlt)
s2 = (1 - np.exp(-2 * th0 * Dlt)) / (2 * th0 * Dlt)
check("OU s2<1", s2 < 1)
eta = [1.0, mZ, mZ**2 + s2 - 1, mZ * (mZ**2 + 3 * s2 - 3),
       mZ**4 + 6 * mZ**2 * s2 + 3 * s2**2 - 6 * (mZ**2 + s2) + 3]
zq = [quad(lambda z_, j=j: He.hermeval(z_, [0] * j + [1]) * norm.pdf(z_, mZ, np.sqrt(s2)),
           -np.inf, np.inf)[0] for j in range(5)]
check("OU eta_j closed form = quadrature", np.allclose(eta, zq, atol=1e-8))

# 生成作用素の展開と厳密式の Δ 展開（2項）
tS, D_, y0S, yS = sp.symbols("theta Delta y0 y", positive=True)


def L_Y(h_):
    return -tS * yS * sp.diff(h_, yS) + sp.diff(h_, yS, 2) / 2


def gen(h_, K):
    tot, cur = 0, h_
    for i in range(K + 1):
        tot += D_**i / sp.factorial(i) * cur.subs(yS, y0S)
        cur = L_Y(cur)
    return sp.expand(sp.simplify(tot))


g1 = gen((yS - y0S) / sp.sqrt(D_), 2)
g2 = gen((yS - y0S) ** 2 / D_ - 1, 3)
mZs = -y0S * (1 - sp.exp(-tS * D_)) / sp.sqrt(D_)
s2s = (1 - sp.exp(-2 * tS * D_)) / (2 * tS * D_)
e1 = sp.series(mZs * sp.sqrt(D_), D_, 0, 3).removeO()
e2 = sp.series(mZs**2 + s2s - 1, D_, 0, 3).removeO()
check("OU eta1 generator 2 terms", sp.simplify(g1 * sp.sqrt(D_) - e1) == 0)
check("OU eta2 generator 2 terms", sp.expand(g2 - e2) == 0)

zs = np.linspace(-10, 10, 20001)
phi = np.exp(-zs**2 / 2) / np.sqrt(2 * np.pi)
exact = norm.pdf(zs, mZ, np.sqrt(s2))
facts = [1, 1, 2, 6, 24]
l1 = []
for J, table in zip((0, 2, 4), (0.256, 0.080, 0.027)):
    approx = phi * He.hermeval(zs, [eta[j] / facts[j] for j in range(J + 1)])
    l1.append(integ(np.abs(approx - exact), zs))
    check(f"OU L1 table J={J}", close(l1[-1], table, 5e-4))
    check(f"OU signed integral J={J}", close(integ(approx, zs), 1, 1e-10))
    if J >= 2:
        check(f"OU moments kept J={J}", close(integ(zs * approx, zs), mZ, 1e-10)
              and close(integ(zs**2 * approx, zs), mZ**2 + s2, 1e-10))
print("OU trunc L1", l1)

# --- 重い裾 n=1 は可積分、n=2 は発散（定常密度 (1+x^2)^-2） ---


def integ_n(n, R):
    xs = np.linspace(-R, R, 20001)
    d_ = (2 / np.pi) / (1 + xs**2) ** 2
    return integ((n * xs ** (n - 1)) ** 2 * (1 + xs**2) * d_, xs)


check("heavy n1 finite", integ_n(1, 40) < 10)
check("heavy n2 grows", integ_n(2, 80) > integ_n(2, 20) + 1)

# --- 定理の (H10) を外した反例：定常 AR(1) の標本平均の分散 ---
Va, pa, na = 0.7, 0.5, 4000
idx = np.arange(na)
cov = Va * pa ** np.abs(idx[:, None] - idx[None, :])
var_mean = cov.sum() / na
ks = np.arange(1, na)
check("AR1 var formula", close(var_mean, Va * (1 + 2 * np.sum((1 - ks / na) * pa**ks)), 1e-9))
check("AR1 var limit", close(var_mean, Va * (1 + pa) / (1 - pa), 2e-3))
check("AR1 differs from B/A^2", var_mean > 2 * Va)

# --- 演習 C1: B の明示式 ---
kc, mc, gc, Dc = 0.8, 1.0, 0.6, 0.5
qc = np.exp(-kc * Dc)
st = gamma_dist(a=2 * kc * mc / gc**2, scale=gc**2 / (2 * kc))
V = st.var()


def vx(x_):
    return x_ * gc**2 / kc * (qc - qc**2) + mc * gc**2 / (2 * kc) * (1 - qc) ** 2


B_num = quad(lambda x_: (x_ - mc) ** 2 * vx(x_) * st.pdf(x_), 0, np.inf)[0]
B_form = V * gc**2 / (2 * kc) * (mc * (1 - qc**2) + 2 * gc**2 / kc * (qc - qc**2))
check("enshu C1 B formula", close(B_num, B_form, 1e-8))

# --- CIR 三母数の閉じた式は3本の方程式を解く ---
n_ = 400
p_ = np.empty(n_ + 1)
p_[0] = rng.gamma(2 * kap0 * m0 / g0**2, g0**2 / (2 * kap0))
for i in range(n_):
    p_[i + 1] = c * rng.noncentral_chisquare(df, p_[i] * np.exp(-kap0 * dt) / c)
u, w = p_[:-1], p_[1:]
fh = ((u - u.mean()) @ (w - w.mean())) / ((u - u.mean()) @ (u - u.mean()))
mh = (w.mean() - fh * u.mean()) / (1 - fh)
kh = -np.log(fh) / dt
res_ = w - fh * u - (1 - fh) * mh
A_ = u * (fh - fh**2) / kh + mh * (1 - fh) ** 2 / (2 * kh)
g2h = (res_**2).sum() / A_.sum()
check("CIR closed form: 3 equations", abs(res_.sum()) < 1e-8 and abs(u @ res_) < 1e-8
      and abs((res_**2 - g2h * A_).sum()) < 1e-8)
p2u = (u - mh) ** 2
p2w = (w - mh) ** 2
ratio = (p2w - fh**2 * p2u).sum() / ((w - mh / 2) - fh**2 * (u - mh / 2)).sum()
gg = ratio * kh


def ph2(v_):
    return (v_ - mh) ** 2 - gg / kh * (v_ - mh / 2)


check("CIR phi2 equation linear in gamma^2", abs((ph2(w) - fh**2 * ph2(u)).sum()) < 1e-8)

# --- 演習 D1 の数値例: CIR kappa=m=gamma=X0=1, Delta=1 ---
ph_ = np.exp(-1.0)
cD = (1 - ph_) / 4


def pz(z_):
    yy = 2 + z_
    if yy <= 0:
        return 0.0
    return ncx2.pdf(yy**2 / 4 / cD, 4, ph_ / cD) / cD * yy / 2


et = [quad(lambda z_, j=j: He.hermeval(z_, [0] * j + [1]) * pz(z_), -2, 40,
           limit=400, epsabs=1e-13)[0] for j in range(5)]
check("D1 eta", np.allclose(et, [1, -0.1072, -0.5712, 0.2654, 0.9328], atol=5e-5))
zz = np.linspace(-12, 12, 2400001)
base = np.exp(-zz**2 / 2) / np.sqrt(2 * np.pi)
sup = zz >= -2
table = {2: (-0.0138, 2.40, 1.0, 1.0188, 1.0023, 1.0163), 4: (-0.0099, 2.07, 1.0, 1.0115, 1.0053, 1.0113)}
for J, row in table.items():
    pj = base * He.hermeval(zz, [et[j] / facts[j] for j in range(J + 1)])
    i = int(np.argmin(pj))
    got = (pj[i], zz[i], integ(pj, zz), integ(np.maximum(pj, 0), zz),
           integ(pj[sup], zz[sup]), integ(np.maximum(pj[sup], 0), zz[sup]))
    print("D1 J=%d" % J, ["%.4f" % v for v in got])
    check(f"D1 table J={J}", np.allclose(got, row, atol=[5e-5, 5e-3, 5e-5, 5e-5, 5e-5, 5e-5]))
check("D1 true density at z=2.07", close(pz(2.07), 0.0046, 5e-5))

if FAIL:
    print("FAILED:", ", ".join(FAIL))
    sys.exit(1)
print("all checks passed")
sys.exit(0)
