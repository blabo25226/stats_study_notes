"""第11章の本文と解答の数値・恒等式・有限の反例の検算（乱数を使わない）。

実行: python verify/check_ch11.py   不一致なら非0で終わる。
"""
import math
import sys

import numpy as np
from scipy import integrate, optimize, stats
from scipy.linalg import solve_banded

Phi = stats.norm.cdf
fails = []
count = 0


def check(name, ok):
    global count
    count += 1
    if not ok:
        fails.append(name)


def close(a, b, tol=1e-8):
    return abs(a - b) <= tol * max(1.0, abs(b))


# ---- 1. 単一水準の費用の例（11.1節） ----
for gamma_a, k in ((1.0, 1000.0),):
    check("cost eps^-3", close((0.1 * 1e-2) ** -3 / 1e-2 ** -3, k))

# ---- 2. 最適な割り当て ----
V = np.array([1.0, 0.04, 0.01])
C = np.array([1.0, 4.0, 16.0])
v = 1e-4
S = np.sum(np.sqrt(V * C))
M = S * np.sqrt(V / C) / v
check("alloc M", np.allclose(M, [18000, 1800, 450]))
check("alloc cost", close(M @ C, S ** 2 / v) and close(M @ C, 32400))
check("alloc var", close(np.sum(V / M), v))
# 数値最適化（対数変数）でも同じ最小値になる
r = optimize.minimize(lambda z: np.exp(z) @ C, np.log(M) + 0.7, method="SLSQP",
                      constraints={"type": "ineq", "fun": lambda z: 1 - np.sum(V / np.exp(z)) / v})
check("alloc numeric", close(r.fun, 32400, 1e-5))
check("single level", close(1.0 / v * 12, 1.2e5))


# ---- 3. 計算量の定理: 証明の構成どおりに L と M_l を作り、3つの場合の費用を確かめる ----
def mlmc_cost(eps, a, b, g, c1=1.0, c2=1.0, c3=1.0, h0=1.0):
    L = max(0, math.ceil(math.log2(math.sqrt(2) * c1 * h0 ** a / eps) / a))
    h = h0 * 0.5 ** np.arange(L + 1)
    v_, c_ = c2 * h ** b, c3 * h ** (-g)
    S_ = np.sum(np.sqrt(v_ * c_))
    M_ = np.ceil(2 / eps ** 2 * np.sqrt(v_ / c_) * S_)
    bias2 = (c1 * h[-1] ** a) ** 2
    var = np.sum(v_ / M_)
    assert bias2 + var <= eps ** 2 * (1 + 1e-9)
    return float(M_ @ c_)


eps = 2.0 ** -np.arange(6, 15)


def proof_bound(eps_, a, b, g):
    """証明の中の上界（c1=c2=c3=h0=1）。h_L^{-1} <= max(1, 2 (sqrt2/eps)^{1/a})。"""
    hi = max(1.0, 2 * (math.sqrt(2) / eps_) ** (1 / a))
    L = max(0, math.ceil(math.log2(math.sqrt(2) / eps_) / a))
    if b > g:
        S_ = 1 / (1 - 2 ** (-(b - g) / 2))
    elif b == g:
        S_ = L + 1
    else:
        S_ = hi ** ((g - b) / 2) / (1 - 2 ** (-(g - b) / 2))
    return 2 / eps_ ** 2 * S_ ** 2 + hi ** g / (1 - 2 ** (-g))


for a, b, g in ((1, 2, 1), (1, 1, 1), (1, 0.5, 1), (0.5, 1, 1), (0.25, 0.5, 1), (0.5, 2, 1)):
    check(f"bound {a},{b},{g}", all(mlmc_cost(e, a, b, g) <= proof_bound(e, a, b, g) * (1 + 1e-9) for e in eps))
# 反例 α=1/4 < min(β,γ)/2: 費用は ε^-4 以上で、ε^-2 (log ε)^2 では抑えられない
ratio = []
for e in eps:
    L = math.ceil(math.log2(1 / e) / 0.25 - 1e-9)
    check("cex finest cost", 2.0 ** L >= e ** -4 * (1 - 1e-9))
    ratio.append(2.0 ** L / (e ** -2 * math.log(e) ** 2))
check("cex diverges", ratio[-1] > 1e4 * ratio[0])
# 反例で作った確率変数の分散と偏り
h = 0.5 ** np.arange(0, 12)
diff_var = h[1:] ** 1.0
check("cex variance", np.allclose(diff_var, h[1:]))

# ---- 4. 制御変量・対称変量 ----
q = lambda f: integrate.quad(f, 0, 1)[0]
Ef, Ef2 = q(lambda u: u * u), q(lambda u: u ** 4)
cov = q(lambda u: u ** 3) - Ef * 0.5
vg = 1 / 12
check("cv cov", close(cov, 1 / 12) and close(cov / vg, 1.0))
check("cv var", close(q(lambda u: (u * u - u + 0.5) ** 2) - (q(lambda u: u * u - u + 0.5)) ** 2, 1 / 180))
check("cv f var", close(Ef2 - Ef ** 2, 4 / 45))
av = lambda u: (u * u + (1 - u) ** 2) / 2
check("anti var", close(q(lambda u: av(u) ** 2) - q(av) ** 2, 1 / 180))
check("factor 16 and 8", close((4 / 45) / (1 / 180), 16) and close((2 / 45) / (1 / 180), 8))
# 独立性だけを外した反例: Z2=-Z1, f=max
zs = np.linspace(-9, 9, 360001)
w = stats.norm.pdf(zs)
Eabs = np.trapz(np.abs(zs) * w, zs)
varabs = np.trapz(zs ** 2 * w, zs) - Eabs ** 2
check("var|Z|", close(varabs, 1 - 2 / math.pi, 1e-6))
# 単調性だけを外した反例 f=z^2
check("var z^2", close(np.trapz(zs ** 4 * w, zs) - 1, 2, 1e-6))


# ---- 5. 重点サンプリング ----
def second_moment(F, c, T=1.0):
    f = lambda z: (F(math.sqrt(T) * z + c * T) * math.exp(-c * math.sqrt(T) * z - c * c * T / 2)) ** 2 * stats.norm.pdf(z)
    return sum(integrate.quad(f, lo, hi, limit=200)[0] for lo, hi in ((-20, -8), (-8, 0), (0, 8), (8, 20)))


F4 = lambda x: 1.0 if x >= 4 else 0.0


def m2_one(a, c):
    return math.exp(c * c) * Phi(-a - c)


num = integrate.quad(lambda z: math.exp(-8 * z - 16) * stats.norm.pdf(z), 0, 30, epsabs=0, epsrel=1e-11)[0]
check("m2 rare", close(num / m2_one(4, 4), 1, 1e-7))
p4 = Phi(-4)
m2 = m2_one(4, 4)
print("rare: p=%.5e m2=%.4e var=%.3e plain=%.4e ratio=%.0f ess=%.3f" %
      (p4, m2, m2 - p4 ** 2, p4 * (1 - p4), p4 * (1 - p4) / (m2 - p4 ** 2), p4 ** 2 / m2))
check("p4", close(p4 / 3.1671e-5, 1, 1e-4))
check("m2 value", close(m2 / 5.53e-9, 1, 3e-3))
check("ratio about 7000", 6500 < p4 * (1 - p4) / (m2 - p4 ** 2) < 7500)
check("ess_fw limit", abs(p4 ** 2 / m2 - 0.181) < 0.002)
# 両側の事象
two = math.exp(16) * (Phi(-8) + 0.5)
num2 = integrate.quad(lambda z: math.exp(-8 * z - 16) * stats.norm.pdf(z), -30, -8, points=[-8.01], limit=200)[0]
check("m2 two sided", close((num + num2) / (math.exp(16) * (Phi(-8) + Phi(0))), 1, 1e-6))
print("two sided: p=%.3e m2=%.3e" % (2 * p4, two))
check("two values", close(two / 4.44e6, 1, 5e-3) and close(2 * p4 / 6.33e-5, 1, 1e-2))
# 分散の指数的な増大 Var Z_T = e^{c^2 T}-1
for c, T in ((1.0, 1.0), (1.5, 2.0)):
    val = integrate.quad(lambda z: math.exp(-2 * c * math.sqrt(T) * z - c * c * T) * stats.norm.pdf(z), -40, 40)[0]
    check("varZ", close(val, math.exp(c * c * T), 1e-7))
# 分散0の例 g=e^{lambda x}: g(Y_T) Z_T は定数
lam, x0, T = 0.7, 0.3, 1.3
for wT in (-2.0, 0.1, 3.0):
    Y = x0 + wT + lam * T
    Z = math.exp(-lam * wT - lam ** 2 * T / 2)
    check("zero var", close(math.exp(lam * Y) * Z, math.exp(lam * x0 + lam ** 2 * T / 2)))
# 3次元ベッセル過程の反例: E[1/R_T] = erf(1/sqrt(2T))
for T in (0.5, 1.0, 4.0):
    dens = lambda r: r / 1.0 * (math.exp(-(r - 1) ** 2 / (2 * T)) - math.exp(-(r + 1) ** 2 / (2 * T))) / math.sqrt(2 * math.pi * T)
    val = integrate.quad(lambda r: dens(r) / r, 0, np.inf)[0]
    check("bessel", close(val, math.erf(1 / math.sqrt(2 * T)), 1e-7))
    check("bessel dens", close(integrate.quad(dens, 0, np.inf)[0], 1, 1e-7))
print("erf(1/sqrt2)=%.4f" % math.erf(1 / math.sqrt(2)))

# ---- 6. CIR のラプラス変換 ----
kap, th, nu, x, t = 1.0, 0.2, 0.6, 0.05, 1.0
c = nu ** 2 * (1 - math.exp(-kap * t)) / (4 * kap)
d = 4 * kap * th / nu ** 2
lam = x * math.exp(-kap * t) / c
for u in (0.5, 3.0, 20.0):
    sol = integrate.solve_ivp(lambda s, y: [-kap * y[0] - nu ** 2 * y[0] ** 2 / 2, kap * th * y[0]], (0, t), [u, 0.0],
                              rtol=1e-12, atol=1e-14)
    psi, phi = sol.y[0, -1], sol.y[1, -1]
    check("riccati psi", close(psi, u * math.exp(-kap * t) / (1 + 2 * u * c), 1e-9))
    check("riccati phi", close(phi, d / 2 * math.log(1 + 2 * u * c), 1e-9))
    lt_cir = math.exp(-phi - psi * x)
    f = lambda y: math.exp(-u * c * y) * stats.ncx2.pdf(y, d, lam)
    lt_nc = integrate.quad(f, 0, 1, limit=200)[0] + integrate.quad(f, 1, 200, limit=200)[0]
    check("ncx2 laplace", close(lt_cir, lt_nc, 1e-7))
for y in (0.1, 1.0, 5.0):
    mix = sum(stats.poisson.pmf(k, lam / 2) * stats.gamma.pdf(y, d / 2 + k, scale=2) for k in range(60))
    check("poisson mixture", close(mix, stats.ncx2.pdf(y, d, lam)))
# 平均と分散（演習）
EK = lam / 2
mean = c * 2 * (d / 2 + EK)
var = c * c * (4 * (d / 2 + EK) + 4 * EK)
check("cir mean", close(mean, th + (x - th) * math.exp(-kap * t)))
check("cir var", close(var, nu ** 2 * th / (2 * kap) * (1 - math.exp(-2 * kap * t))
                       + nu ** 2 * (x - th) / kap * (math.exp(-kap * t) - math.exp(-2 * kap * t))))
check("cir var both", close(x * nu ** 2 / kap * (math.exp(-kap * t) - math.exp(-2 * kap * t))
                            + th * nu ** 2 / (2 * kap) * (1 - math.exp(-kap * t)) ** 2, var))


# ---- 7. ブラウン橋 ----
def phi_h(z, h):
    return math.exp(-z * z / (2 * h)) / math.sqrt(2 * math.pi * h)


for h, x, y, B, sig in ((1.0, 0.0, 0.3, 1.0, 1.0), (0.25, 0.2, -0.5, 0.6, 0.7), (2.0, -1.0, 0.8, 1.0, 1.4)):
    m, z = (B - x) / sig, (y - x) / sig
    joint = integrate.quad(lambda s: 2 * (2 * s - z) / h * phi_h(2 * s - z, h), m, np.inf)[0]
    check("bridge", close(joint / phi_h(z, h), math.exp(-2 * (B - x) * (B - y) / (sig ** 2 * h)), 1e-7))


def hit_formula(mu, sig, B, T):
    s = sig * math.sqrt(T)
    return Phi((mu * T - B) / s) + math.exp(2 * mu * B / sig ** 2) * Phi((-B - mu * T) / s)


def hit_integral(mu, sig, B, T):
    s = sig * math.sqrt(T)
    f = lambda y: math.exp(-2 * B * (B - y) / (sig ** 2 * T)) * stats.norm.pdf(y, mu * T, s)
    return Phi((mu * T - B) / s) + integrate.quad(f, -np.inf, B)[0]


for mu, sig, B, T in ((0.3, 1.0, 1.0, 1.0), (-0.5, 0.8, 1.2, 3.0), (1.0, 2.0, 0.5, 0.4)):
    check("first passage", close(hit_formula(mu, sig, B, T), hit_integral(mu, sig, B, T), 1e-8))
print("hit mu=.3:", hit_formula(0.3, 1, 1, 1))
check("cure", close(1 - hit_formula(-0.5, 1.0, 1.0, 1e6), 1 - math.exp(-1.0), 1e-6))
exact = math.exp(-2 * math.log(1.2) ** 2)
frozen = math.exp(-2 * 0.2 ** 2)
print("gbm bridge: exact %.4f frozen %.4f" % (exact, frozen))
check("gbm bridge", close(exact, 0.9357, 1e-4) and close(frozen, 0.9231, 1e-4))


# ---- 8. 表: 格子点の判定と消滅の積分の誤差（決定論的な計算） ----
def grid_only_prob(N, mu=0.3, B=1.0, T=1.0, L=8.0, q=500):
    h = T / N
    z, w_ = np.polynomial.legendre.leggauss(q)
    xs = (z + 1) / 2 * (B + L) - L
    ws = w_ * (B + L) / 2
    dens = lambda d_: np.exp(-(d_ - mu * h) ** 2 / (2 * h)) / math.sqrt(2 * math.pi * h)
    p = dens(xs)
    K = dens(xs[None, :] - xs[:, None])
    for _ in range(N - 1):
        p = (p * ws) @ K
    return float(1 - (p * ws).sum())


def surv_discrete(N, rule, x0=1.0, T=1.0):
    """E exp(-h Σ w_n X_{t_n}^2)。X は dX=-X dt+dW の厳密な遷移。"""
    h = T / N
    m, s2 = math.exp(-h), (1 - math.exp(-2 * h)) / 2
    wts = np.ones(N + 1)
    if rule == "left":
        wts[N] = 0
    else:
        wts[0] = wts[N] = 0.5
    a, cc = 0.0, h * wts[N]  # v(x)=exp(-a-cc x^2)
    for n in range(N - 1, -1, -1):
        den = 1 + 2 * cc * s2
        a += 0.5 * math.log(den)
        cc = h * wts[n] + cc * m * m / den
    return math.exp(-a - cc * x0 ** 2)


sol = integrate.solve_ivp(lambda s, y: [1 - 2 * y[0] - 2 * y[0] ** 2, y[0]], (0, 1), [0.0, 0.0], rtol=1e-13, atol=1e-15)
S_exact = math.exp(-sol.y[1, -1] - sol.y[0, -1])
hit = hit_formula(0.3, 1, 1, 1)
print("S_exact=%.6f" % S_exact)
rows = []
for N in (4, 16, 64, 256):
    g = hit - grid_only_prob(N) if N <= 64 else float("nan")
    el = surv_discrete(N, "left") - S_exact
    et = surv_discrete(N, "trap") - S_exact
    rows.append((N, g, el, et))
    print("N=%d grid=%.5f left=%.3e trap=%.3e" % rows[-1])
g4, g16, g64 = rows[0][1], rows[1][1], rows[2][1]
check("grid sqrt h", 0.4 < math.log(g16 / g64, 4) < 0.6)
check("left order 1", 0.95 < math.log(abs(rows[2][2] / rows[3][2]), 4) < 1.05)
check("trap order 2", 1.95 < math.log(abs(rows[2][3] / rows[3][3]), 4) < 2.05)
for (N, g, el, et), ref in zip(rows, ((4, 0.11718, None, None), (16, 0.06714, None, None), (64, 0.03569, None, None))):
    check("grid table", close(g, ref[1], 2e-4))


# ---- 9. ベスコス・ロバーツ ----
ys = np.linspace(-30, 30, 600001)
phi = 0.5 * (np.sin(ys) ** 2 + np.cos(ys))
check("phi range", close(phi.min(), -0.5, 1e-6) and close(phi.max(), 0.625, 1e-6))
check("phi tanh", np.allclose(0.5 * (np.tanh(ys) ** 2 + 1 / np.cosh(ys) ** 2), 0.5))
# tanh の終点の密度は2つの正規分布の混合
x0, T = 0.7, 1.5
hd = lambda y: math.cosh(y) * math.exp(-(y - x0) ** 2 / (2 * T))
Z = integrate.quad(hd, -40, 40)[0]
pp = math.exp(x0) / (2 * math.cosh(x0))
for y in (-1.0, 0.0, 2.3):
    mix = pp * stats.norm.pdf(y, x0 + T, math.sqrt(T)) + (1 - pp) * stats.norm.pdf(y, x0 - T, math.sqrt(T))
    check("tanh mix", close(hd(y) / Z, mix, 1e-8))
check("tanh mean", close(integrate.quad(lambda y: y * hd(y) / Z, -40, 40)[0], x0 + T * math.tanh(x0), 1e-8))
# 空の領域の確率: ポアソン和
M_, T_, G = 1.7, 2.0, 1.3
s = sum(math.exp(-M_ * T_) * (M_ * T_) ** k / math.factorial(k) * (1 - G / (M_ * T_)) ** k for k in range(80))
check("empty region", close(s, math.exp(-G), 1e-10))
# 有界性の条件を外した例（M=0 とした場合）
check("M too small var", close((1 - math.exp(-2)) / 2, 0.4323, 1e-4))
# 採択率の式（sin）
yy = np.linspace(-12, 14, 260001)
ch = np.trapz(np.exp(1 - np.cos(yy) - (yy - 1) ** 2 / 2), yy)
pacc = math.sqrt(2 * math.pi) * math.exp(1 - math.cos(1.0) - 0.5) / ch
print("sin acceptance %.5f" % pacc)
check("pacc", abs(pacc - 0.4011) < 2e-4)

# ---- 10. 演習 B1（計算量の次数）・B3 ----
check("B1 half", close(10 ** 2.5, 316.2, 1e-3))
for a in (1.0, 3.0):
    g = lambda cc: math.exp(cc * cc) * Phi(-a - cc)
    r = optimize.minimize_scalar(g, bounds=(0, a + 3), method="bounded", options={"xatol": 1e-10})
    check("B3 stationary", close(2 * r.x * Phi(-a - r.x), stats.norm.pdf(a + r.x), 1e-5))
    check("B3 c=a better", g(a) < g(0))
    check("B3 bound", g(a) <= math.exp(-a * a) / 2)

# ---- 11. 演習 C1: 単調性（加法的な雑音、h<=1） ----
grid = np.linspace(-20, 20, 100001)
for h in (0.25, 1.0):
    check("monotone step", np.all(np.diff(grid + h * np.sin(grid)) >= -1e-12))

# ---- 12. 幾何ブラウン運動のコール型: 制御変量と対称変量の例（本文） ----
Xg = lambda z: math.exp(0.375 + 0.5 * z)
fg = lambda z: max(Xg(z) - 1, 0)
Eg = lambda g: sum(integrate.quad(lambda z: g(z) * stats.norm.pdf(z), lo, hi, limit=200)[0]
                   for lo, hi in ((-12, -0.75), (-0.75, 0.75), (0.75, 14)))
mf, mx = Eg(fg), Eg(Xg)
vf, vx = Eg(lambda z: fg(z) ** 2) - mf ** 2, Eg(lambda z: Xg(z) ** 2) - mx ** 2
cfx = Eg(lambda z: fg(z) * Xg(z)) - mf * mx
ca = Eg(lambda z: fg(z) * fg(-z)) - mf ** 2
print("call: E=%.4f Var=%.4f cstar=%.4f rho2=%.4f factor=%.1f anti=%.2f" %
      (mf, vf, cfx / vx, cfx ** 2 / vf / vx, 1 / (1 - cfx ** 2 / vf / vx), (vf / 2) / ((vf + ca) / 2)))
check("call cv", abs(1 / (1 - cfx ** 2 / vf / vx) - 57.86) < 0.05 and abs(cfx / vx - 0.9325) < 5e-4)
check("call anti", abs((vf / 2) / ((vf + ca) / 2) - 2.53) < 0.01)
check("call value", abs(mf - 0.7012) < 1e-4)

# ---- 13. 演習 A1・B3・C2 ----
V3, C3 = np.array([1, 0.09, 0.01]), np.array([1, 9, 25.0])
S3 = np.sum(np.sqrt(V3 * C3))
M3 = S3 * np.sqrt(V3 / C3) / 1e-4
check("A1", np.allclose(M3, [24000, 2400, 480]) and close(M3 @ C3, 57600) and close(2.5e5 / 57600, 4.34, 2e-3))
for a in (0.5, 2.0, 4.0):
    check("B3 ineq", math.exp(a * a) * Phi(-2 * a) <= math.exp(-a * a / 2) * Phi(-a))
for x0, T in ((0.7, 1.5), (-1.2, 0.4)):
    p_ = math.exp(x0) / (2 * math.cosh(x0))
    check("C2 mean", close(p_ * (x0 + T) + (1 - p_) * (x0 - T), x0 + T * math.tanh(x0)))
check("B1", close(100 * (3 / 2) ** 2, 225))

# ---- 14. 追加の例題 ----
def gbm_diff2(h, mu=0.5, nu=0.5):
    cc, dd, n = 1 + mu * h, 1 + 2 * mu * h, round(1 / (2 * h))
    return (cc ** 2 + nu ** 2 * h) ** (2 * n) - 2 * (cc ** 2 * dd + 2 * cc * nu ** 2 * h) ** n + (dd ** 2 + 2 * nu ** 2 * h) ** n


# ガウス・エルミート求積で1段の3つの期待値を別に確かめる
zz, ww = np.polynomial.hermite_e.hermegauss(8)
ww = ww / ww.sum()
h_ = 0.125
f1 = (1 + 0.5 * h_ + 0.5 * math.sqrt(h_) * zz)
fine = np.outer(f1, f1)
coarse = 1 + h_ + 0.5 * math.sqrt(h_) * (zz[:, None] + zz[None, :])
W2 = np.outer(ww, ww)
vals = [(W2 * fine ** 2).sum(), (W2 * fine * coarse).sum(), (W2 * coarse ** 2).sum()]
check("gbm exact diff", close(vals[0] ** 4 - 2 * vals[1] ** 4 + vals[2] ** 4, gbm_diff2(0.125)))
d8, d32, d128 = gbm_diff2(1 / 8), gbm_diff2(1 / 32), gbm_diff2(1 / 128)
print("gbmV:", d8, d32, d128, d8 / d32, d32 / d128)
check("gbmV", abs(d8 - 0.0135) < 5e-5 and abs(d32 - 0.00347) < 5e-6 and abs(d128 - 0.000858) < 5e-7)
check("anti exp", close((math.e ** 2 - math.e + 1 - math.e) / 2, (math.e - 1) ** 2 / 2))
for a, p_ref, plain, isr in ((2, 2.28e-2, .066, .015), (3, 1.35e-3, .27, .018), (4, 3.17e-5, 1.78, .021)):
    p_ = Phi(-a)
    m2_ = math.exp(a * a) * Phi(-2 * a)
    r1, r2 = math.sqrt(p_ * (1 - p_) / 1e4) / p_, math.sqrt((m2_ - p_ ** 2) / 1e4) / p_
    print("IS table a=%d p=%.3e plain=%.4f is=%.4f" % (a, p_, r1, r2))
    check("is table", abs(p_ / p_ref - 1) < 5e-3 and abs(r1 - plain) < 0.006 and abs(r2 - isr) < 6e-4)
c1 = 0.09 * (1 - math.exp(-1))
check("cir step", abs(c1 - 0.0569) < 5e-5 and abs(0.05 * math.exp(-1) / c1 - 0.323) < 5e-4
      and abs(c1 * (20 / 9 + 0.05 * math.exp(-1) / c1) - (0.2 + (0.05 - 0.2) * math.exp(-1))) < 1e-12)
check("bridge example", abs((1 - math.exp(-2)) * (1 - math.exp(-1.6)) - 0.690) < 5e-4)
for xv in (-2.0, 0.3, 5.0):
    sg, sp = math.sqrt(1 + xv * xv), xv / math.sqrt(1 + xv * xv)
    bx = xv / 2 + sg * math.sin(math.asinh(xv))
    check("lamperti example", close(bx / sg - sp / 2, math.sin(math.asinh(xv))))

# ---- 15. 信頼区間の例、試行の例 ----
m_ = (1 + 1 / 16) ** 8
sd_ = math.sqrt(((1 + 1 / 16) ** 2 + 0.25 / 8) ** 8 - m_ ** 2)
check("ci example", abs(m_ - 1.6242) < 5e-5 and abs(m_ - math.exp(0.5) + 0.0246) < 5e-5
      and abs(sd_ - 0.80) < 0.005 and abs(1.96 * sd_ / 1000 - 0.0016) < 5e-5)
phr = lambda y: 0.5 * (math.sin(y) ** 2 + math.cos(y)) + 0.5
check("trial example", abs(phr(1.5) - 1.033) < 5e-4 and abs(phr(-1) - 1.12) < 5e-3 and abs(phr(2.5) - 0.278) < 1e-3)
for kp, h_ in ((1.3, 0.2), (0.4, 1.5)):
    v_i = integrate.quad(lambda s_: math.exp(-2 * kp * (h_ - s_)), 0, h_)[0]
    c_i = integrate.quad(lambda s_: math.exp(-kp * (h_ - s_)), 0, h_)[0]
    check("ou joint", close(v_i, (1 - math.exp(-2 * kp * h_)) / (2 * kp)) and close(c_i, (1 - math.exp(-kp * h_)) / kp))

print("checks:", count, "fails:", sorted(set(fails)))
sys.exit(1 if fails else 0)
