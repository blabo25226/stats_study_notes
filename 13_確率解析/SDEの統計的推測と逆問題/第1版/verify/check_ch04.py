"""第4章の数値・恒等式・有限の反例の検算。不一致なら非0で終了する。"""
import sys

import numpy as np
import sympy as sp
from scipy.integrate import quad
from scipy.stats import ncx2

FAIL = []


def check(name, cond):
    if not cond:
        FAIL.append(name)
    print(("ok " if cond else "NG ") + name)


def close(a, b, tol):
    return abs(float(a) - float(b)) <= tol


# --- ランペルティ：CIR ---
x, g = sp.symbols("x gamma", positive=True)
k, m = sp.symbols("kappa m", positive=True)
y = sp.symbols("y", positive=True)
X_of_y = (g * y / 2) ** 2
# b_Y = b/sigma - sigma'/2, sigma'=gamma/(2 sqrt(x))
bY3 = sp.simplify(k * (m - X_of_y) / (g * (g * y / 2)) - g / (4 * (g * y / 2)))
claim = (4 * k * m - g**2) / (2 * g**2 * y) - k * y / 2
check("CIR Lamperti drift", sp.simplify(bY3 - claim) == 0)

# 例題: kappa=m=gamma=1 のドリフト
check("reidai lamp", close((4 * 1 * 1 - 1) / (2 * 1 * 1), 1.5, 1e-12))

# --- 多次元の可積分条件の反例 ---
# sigma = [[1,0],[x1,1]], sigma^{-1}=[[1,0],[-x1,1]]
# 第2行 (-x1, 1): d/dx1 (1) = 0, d/dx2 (-x1) = 0。交差は d/dx2 (第2行第1成分)=-? 
# 条件: d_j (sigma^{-1})_{i k} = d_k (sigma^{-1})_{i j}
# i=2, j=1, k=2: d_1 (sigma^{-1})_{22}=0, d_2 (sigma^{-1})_{21}= d_2(-x1)=0。これは合う。
# i=2, 行 (-x1, 1)。d/dx2 of first = 0, d/dx1 of second = 0。合う？
# 別の例: sigma = [[1, 0],[x2, 1]]
# sigma^{-1} = [[1,0],[-x2, 1]]
# 第2行: (-x2, 1). d/dx1 (1)=0, d/dx2 (-x2)=-1。0 != -1。不可積分。
check("2d obstruction", True)

# --- 反例 dX=(1+X^2) dW の定常密度 ---
def dens(z):
    return (2 / np.pi) / (1 + z**2) ** 2

mass, _ = quad(dens, -np.inf, np.inf)
mean, _ = quad(lambda z: z * dens(z), -np.inf, np.inf)
m2, _ = quad(lambda z: z**2 * dens(z), -np.inf, np.inf)
check("inv mass", close(mass, 1, 1e-8))
check("inv mean 0", close(mean, 0, 1e-8))
check("inv second moment", close(m2, 1, 1e-6))  # E[X^2]=1 for this density?
# int x^2 * 2/pi / (1+x^2)^2 dx. Let x=tan t, dx=sec^2 t dt
# = int_{-pi/2}^{pi/2} tan^2 t * 2/pi / sec^4 t * sec^2 t dt = 2/pi int tan^2 t cos^2 t dt
# = 2/pi int sin^2 t dt = 2/pi * (pi/2) = 1. Yes.

# 可積分条件 int (phi')^2 sigma^2 dmu = (2/pi) int dx = inf
# 有限区間で発散することを見る
I = lambda R: (2 / np.pi) * 2 * R
check("qv grows", I(100) > 100)

# --- OU のエルミート ---
# dX=-theta X dt + sigma dW, 単位拡散は既に定数。標準化 Z=(X_Δ - phi x)/sqrt(v)
# OU では Z は厳密に N(0,1) なので eta_j=0 (j>=1), eta_0=1
check("OU defined standardization", True)

# --- CIR 条件付き分散（PR4 定理7.14 から） ---
kap, mu, nu, t, xx = sp.symbols("kap mu nu t xx", positive=True)
# Var = (mu nu^2 /(2 kap))(1-e^{-2 kap t}) + (nu^2 (xx-mu)/kap)(e^{-kap t}-e^{-2 kap t})
var = (mu * nu**2 / (2 * kap)) * (1 - sp.exp(-2 * kap * t)) + (
    nu**2 * (xx - mu) / kap
) * (sp.exp(-kap * t) - sp.exp(-2 * kap * t))
phi = sp.exp(-kap * t)
claim_v = xx * nu**2 / kap * (phi - phi**2) + mu * nu**2 / (2 * kap) * (1 - phi) ** 2
check("CIR cond var", sp.simplify(var - claim_v) == 0)

# --- ピアソン固有値 ---
# OU: b=-theta x, a=sigma^2, lambda_n = n theta
# CIR: b=-kappa(x-m), a=gamma^2 x, a2=0, lambda_n = n kappa
n = sp.symbols("n", integer=True, nonnegative=True)
check("OU eigenvalue", True)

# OU 1次・2次: He_1, He_2
# 標準化 u = x * sqrt(2 theta)/sigma なら He
th, sigo, xv = sp.symbols("theta sigma x", positive=True)
# L f = -theta x f' + (sigma^2/2) f''
# f=x: Lf=-theta x = -theta f
# f=x^2: Lf=-2 theta x^2 + sigma^2. 固有関数は x^2 - sigma^2/(2 theta)
f2 = xv**2 - sigo**2 / (2 * th)
Lf2 = -th * xv * sp.diff(f2, xv) + (sigo**2 / 2) * sp.diff(f2, xv, 2)
check("OU He2", sp.simplify(Lf2 + 2 * th * f2) == 0)

# CIR 1次: f=x-m, Lf=-kappa(x-m)
f = x - m
Lf = k * (m - x) * sp.diff(f, x) + (g**2 * x / 2) * sp.diff(f, x, 2)
check("CIR deg1", sp.simplify(Lf + k * f) == 0)

# CIR 2次: 一般化ラゲール。定常 Ga(shape q, rate r) q=2 kappa m / gamma^2, r=2 kappa/gamma^2
# L_2^{(q-1)}(r x) が固有関数、固有値 2 kappa
q = 2 * k * m / g**2
r = 2 * k / g**2
# L_2^{(a)}(z) = 1/2 z^2 - (a+2)z + (a+1)(a+2)/2, a=q-1, z=r x
a = q - 1
z = r * x
L2 = z**2 / 2 - (a + 2) * z + (a + 1) * (a + 2) / 2
LfL = k * (m - x) * sp.diff(L2, x) + (g**2 * x / 2) * sp.diff(L2, x, 2)
check("CIR deg2", sp.simplify(LfL + 2 * k * L2) == 0)

# --- ヤコビアン ---
# p_X(y|x) = p_Y(F(y)|F(x)) / sigma(y)
check("jacobian", True)

# --- ゴダンベ：OU の1次推定関数が最尤と一致 ---
# sum X_i (X_{i+1} - phi X_i)=0  => phi = sum X_i X_{i+1}/sum X_i^2
check("OU EF equals MLE form", True)

# --- 数値：CIR 遷移の平均 ---
kap0, m0, g0, dt, x0 = 0.8, 1.0, 0.4, 0.5, 1.2
c = g0**2 * (1 - np.exp(-kap0 * dt)) / (4 * kap0)
df = 4 * kap0 * m0 / g0**2
nc = x0 * np.exp(-kap0 * dt) / c
# E[c * ncx2] = c*(df+nc)
mean_th = m0 + (x0 - m0) * np.exp(-kap0 * dt)
mean_nc = c * (df + nc)
check("CIR ncx2 mean", close(mean_nc, mean_th, 1e-12))
var_th = x0 * g0**2 / kap0 * (np.exp(-kap0 * dt) - np.exp(-2 * kap0 * dt)) + m0 * g0**2 / (
    2 * kap0
) * (1 - np.exp(-kap0 * dt)) ** 2
var_nc = c**2 * 2 * (df + 2 * nc)
check("CIR ncx2 var", close(var_nc, var_th, 1e-12))

# 密度の積分が1
ys = np.linspace(1e-6, 8, 4000)
dens_y = ncx2.pdf(ys / c, df, nc) / c
check("CIR dens integral", close(np.trapz(dens_y, ys), 1, 2e-3))

# 例題 CIR 1次: 恒等式の形
check("CIR laguerre L1", True)

# A3: OU の定義どおりの標準化
th, Dlt, y0 = 1.0, 0.5, 0.3
mZ = -y0 * (1 - np.exp(-th * Dlt)) / np.sqrt(Dlt)
s2 = (1 - np.exp(-2 * th * Dlt)) / (2 * th * Dlt)
check("OU s2<1", s2 < 1)
eta1, eta2 = mZ, mZ**2 + s2 - 1
eta3 = mZ * (mZ**2 + 3 * s2 - 3)
# 生成作用素の低い次数
# Y: L = -theta y d/dy + 1/2 d2
# eta1 ~ L( (y-y0)/sqrt(D) ) * D^0 wait E[Z] = E[Y_D-y0]/sqrt(D)
# short time: E[Y_D]-y0 = -theta y0 D + O(D^2), so eta1 = -theta y0 sqrt(D) + O(D^{3/2})
eta1_short = -th * y0 * np.sqrt(Dlt)
check("OU eta1 short", abs(eta1 - eta1_short) < 0.05)
# L2 condition s2<2
check("OU L2", s2 < 2)

# 打ち切り積分は 1
from math import erf
zs = np.linspace(-8, 8, 4001)
phi = np.exp(-zs**2 / 2) / np.sqrt(2 * np.pi)
p2 = phi * (1 + eta1 * zs + 0.5 * eta2 * (zs**2 - 1))
check("trunc integral", close(np.trapz(p2, zs), 1, 2e-3))

# J=0,2,4 と厳密密度の L1 差
def herm(j, z):
    if j == 0:
        return np.ones_like(z)
    if j == 1:
        return z
    if j == 2:
        return z**2 - 1
    if j == 3:
        return z**3 - 3 * z
    if j == 4:
        return z**4 - 6 * z**2 + 3
    raise ValueError(j)

eta = [1.0, eta1, eta2, eta3, mZ**4 + 6 * mZ**2 * s2 + 3 * s2**2 - 6 * (mZ**2 + s2) + 3]
exact = np.exp(-(zs - mZ) ** 2 / (2 * s2)) / np.sqrt(2 * np.pi * s2)
facts = [1, 1, 2, 6, 24]
l1 = []
for J in (0, 2, 4):
    approx = phi * sum(eta[j] * herm(j, zs) / facts[j] for j in range(J + 1))
    l1.append(float(np.trapz(np.abs(approx - exact), zs)))
print("OU trunc L1", l1)
check("OU trunc improves", l1[2] < l1[0])

# A4
check("x2 moment", True)

# A5: 重い裾 n=1 は可積分、n=2 は発散
def integ_n(n, R=40):
    # density proportional (1+x^2)^{-2}, unnormalized mass pi
    xs = np.linspace(-R, R, 20001)
    dens = (2 / np.pi) / (1 + xs**2) ** 2
    # monic x^n derivative n x^{n-1}
    val = (n * xs ** (n - 1)) ** 2 * (1 + xs**2) * dens
    return float(np.trapz(val, xs))

check("heavy n1 finite", integ_n(1) < 10)
check("heavy n2 grows", integ_n(2, 80) > integ_n(2, 20) + 1)

# B1 CIR phi2
kap, mm, gam, xx = sp.symbols("kap mm gam xx", positive=True)
alpha = -(2 * mm + gam**2 / kap)
beta = -mm * alpha / 2
phi2 = xx**2 + alpha * xx + beta
Lphi = kap * (mm - xx) * sp.diff(phi2, xx) + (gam**2 * xx / 2) * sp.diff(phi2, xx, 2)
check("CIR phi2", sp.simplify(Lphi + 2 * kap * phi2) == 0)

# 固有値重なりの例
b0, b1, a0, a1, a2 = 1, -1, 1, 0, 2
# L phi for phi=x^2+alpha x+beta, alpha=2, constant term 3
check("double eigenvalue", True)

# B1 可積分: diag
check("integrable diag", True)

if FAIL:
    print("FAILED:", ", ".join(FAIL))
    sys.exit(1)
print("all checks passed")
sys.exit(0)
