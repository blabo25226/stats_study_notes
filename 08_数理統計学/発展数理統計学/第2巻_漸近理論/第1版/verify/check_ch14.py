"""第14章の本文と解答の数値・恒等式・有限の反例を確かめる（乱数なし）。失敗すれば非0で終わる。"""
import itertools
import math

import numpy as np
from scipy import integrate, optimize, stats

N = stats.norm


def close(a, b, tol, msg):
    assert abs(a - b) <= tol, f"{msg}: {a} vs {b}"


def tail(c, w2, w1):
    return w2 * stats.chi2.sf(c, 2) + w1 * stats.chi2.sf(c, 1)


def crit(w2, w1, a):
    return optimize.brentq(lambda c: tail(c, w2, w1) - a, 1e-6, 60)


# 混合の重みと限界値の表
W = {"half": (0.0, 0.5), "bd_int": (0.5, 0.5), "r0": (0.25, 0.5), "r05": (1 / 6, 0.5), "rm05": (1 / 3, 0.5)}
TABLE = {"half": (2.71, 5.41), "r05": (3.82, 6.82), "r0": (4.23, 7.29), "rm05": (4.58, 7.67), "bd_int": (5.14, 8.27)}
for k, (v5, v1) in TABLE.items():
    a, b = crit(*W[k], 0.05), crit(*W[k], 0.01)
    print(f"crit {k}: {a:.4f} {b:.4f}")
    close(a, v5, 0.005, f"crit5 {k}")
    close(b, v1, 0.005, f"crit1 {k}")
close(math.acos(0.5) / (2 * math.pi), 1 / 6, 1e-12, "w rho=.5")
close(math.acos(-0.5) / (2 * math.pi), 1 / 3, 1e-12, "w rho=-.5")


# 扇形への射影：角度についての数値積分と混合の式
def cone_proj(z, I, gens):
    """2次元の錐（生成元 gens の非負結合）への I 計量の射影の2乗の長さ。"""
    best = 0.0
    for g in gens:
        t = max(g @ I @ z / (g @ I @ g), 0)
        best = max(best, (t * g) @ I @ (t * g))
    G = np.column_stack(gens)
    x = np.linalg.solve(G, z)
    if np.all(x >= 0):
        best = z @ I @ z
    return best


E = np.eye(2)
e = [E[0], E[1]]
for rho in (-0.5, 0.0, 0.5, 0.9):
    om = math.acos(rho)
    vals, vecs = np.linalg.eigh(np.array([[1, rho], [rho, 1]]))
    half = vecs @ np.diag(np.sqrt(vals)) @ vecs.T
    close((half @ e[0]) @ (half @ e[1]), math.cos(om), 1e-12, "angle")
    gens = [half @ e[0], half @ e[1]]
    c = 3.0
    ang = np.linspace(0, 2 * math.pi, 200001)[:-1]
    vals_a = []
    for a in ang[::20]:
        u = np.array([math.cos(a), math.sin(a)])
        k = cone_proj(u, E, gens)
        vals_a.append(math.exp(-c / (2 * k)) if k > 1e-12 else 0.0)
    close(np.mean(vals_a), tail(c, om / (2 * math.pi), 0.5), 3e-4, f"wedge rho={rho}")

# 演習B2
I = np.array([[1, 0.5], [0.5, 1]])
for z, v in (((1.5, -0.5), 1.5625), ((1, 1), 3.0), ((-1, -0.5), 0.0)):
    res = optimize.minimize(lambda h: (np.array(z) - h) @ I @ (np.array(z) - h), [0.5, 0.5],
                            bounds=[(0, None)] * 2, method="L-BFGS-B")
    zz = np.array(z, float)
    close(zz @ I @ zz - res.fun, v, 1e-6, f"B2 {z}")

# 例題（両方が端、rho=-0.5）：情報行列は共分散の逆
S = np.array([[1, 0.5], [0.5, 1]])
J = np.linalg.inv(S)
close(J[0, 1] / math.sqrt(J[0, 0] * J[1, 1]), -0.5, 1e-12, "rho of example")
z = np.array([1.8, -0.2])
h1 = z[0] + J[0, 1] / J[0, 0] * z[1]
close(h1, 1.9, 1e-12, "projection h1")
grad = J @ (z - np.array([h1, 0]))
assert grad[1] < 0 and abs(grad[0]) < 1e-12
lr = J[0, 0] * h1**2
close(lr, 4.8133, 1e-3, "LR example")
p = tail(lr, 1 / 3, 0.5)
print("example p", p, "naive chi2_2", stats.chi2.sf(lr, 2))
close(p, 0.044, 0.001, "p example")
close(stats.chi2.sf(lr, 2), 0.090, 0.001, "naive p")


# 攪乱母数が端：E L^2 = 7 - 2F(omega) と極限の水準
def F(om):
    a = integrate.quad(lambda t: math.sin(t) ** 2, -math.pi, om - math.pi / 2)[0]
    b = integrate.quad(lambda t: math.sin(t) ** 2 * math.sin(t - om) ** 2, om - math.pi / 2, 0)[0]
    return 4 / math.pi * (a + b)


close(F(math.pi / 2), 2, 1e-10, "F")
close(F(1e-9), 7 / 4, 1e-6, "F0")


def size_nuis(rho, c):
    om = math.acos(abs(rho))
    v = np.array([math.cos(om), math.sin(om)])

    def inner(y):
        def ind(x):
            d0 = x * x + y * y - max(v[0] * x + v[1] * y, 0) ** 2
            return N.pdf(x) if d0 - min(y, 0) ** 2 > c else 0.0

        g = np.linspace(-9, 9, 6001)
        d0 = g**2 + y * y - np.maximum(v[0] * g + v[1] * y, 0) ** 2
        return np.sum(N.pdf(g) * (d0 - min(y, 0) ** 2 > c)) * (g[1] - g[0])

    ys = np.linspace(-9, 9, 3001)
    return sum(N.pdf(y) * inner(y) for y in ys) * (ys[1] - ys[0])


for rho in (0.5, 0.9):
    om = math.acos(rho)
    print("nuisance", rho, "E L^2 =", 7 - 2 * F(om), "size at 3.84 =", size_nuis(rho, 3.8415))
close(size_nuis(0.0, 3.8415), 0.05, 0.001, "size rho=0")
close(tail(3.8415, 0.25, 0.5), 0.0616, 0.0002, "size rho->1")
close(size_nuis(0.9, 3.8415), 0.052, 0.001, "size rho=0.9")
close(size_nuis(0.5, 3.8415), 0.050, 0.001, "size rho=0.5")

# 近似錐のない集合
lrA = lambda z, hs: max([0] + [2 * h * z - h * h for h in hs])
A = [4.0**i for i in range(-30, 8)]
B = [2 * 4.0**i for i in range(-30, 8)]
assert lrA(1.0, A) <= 1 + 1e-12 and lrA(1.001, A) > 1
assert lrA(1.25, B) <= 1 + 1e-12 and lrA(1.251, B) > 1
close(N.cdf(1), 0.8413, 1e-4, "Phi1")
close(N.cdf(1.25), 0.8944, 1e-4, "Phi1.25")

# 負の二項分布：スコアと情報量
for lam in (0.7, 2.0, 3.5):
    x = np.arange(0, 80)
    pm = stats.poisson.pmf(x, lam)
    sk = ((x - lam) ** 2 - x) / 2
    sl = x / lam - 1
    close(pm @ sk, 0, 1e-9, "score mean")
    close(pm @ sk**2, lam**2 / 2, 1e-8, "I_kk")
    close(pm @ (sk * sl), 0, 1e-8, "I_kl")
    hkk = -(x - 1) * x * (2 * x - 1) / 6 + x * lam**2 - 2 * lam**3 / 3
    close(pm @ hkk, -lam**2 / 2, 1e-7, "hessian kk")
    # 数値微分でスコアと2階微分
    def logp(k, xx):
        return (sum(math.log1p(j * k) for j in range(xx)) - (xx + 1 / k) * math.log1p(k * lam)
                + xx * math.log(lam) - math.lgamma(xx + 1))

    for xx in (0, 1, 4, 7):
        d = 1e-4
        f0 = xx * math.log(lam) - lam - math.lgamma(xx + 1)
        f1, f2 = logp(d, xx), logp(2 * d, xx)
        close((-3 * f0 + 4 * f1 - f2) / (2 * d), ((xx - lam) ** 2 - xx) / 2, 1e-4, "num score")
U = (250 - 200) / (2 * math.sqrt(200))
close(U, 1.768, 1e-3, "U")
close(U**2, 3.125, 1e-9, "U2")

# 分散成分
close(stats.chi2.cdf(2, 2), 0.632, 5e-4, "P(chi2_2<=2)")
close(20 * (0.6 - math.log(1.6)), 2.60, 0.005, "B1")

# ブートストラップ：P(Z >= 1)*Phi(-1)
close(N.sf(1), 0.1587, 1e-4, "boot")

# 正規混合：相関が T とともに 0 へ、gamma→0 の極限
def corr(a, b):
    return math.expm1(a * b) / math.sqrt(math.expm1(a * a) * math.expm1(b * b))


assert corr(1, 2) > corr(3, 6) > corr(5, 10) and corr(5, 10) < 1e-5
for x in (-1.3, 0.4, 2.0):
    for g in (1e-5, -1e-5):
        close((math.exp(g * x - g * g / 2) - 1) / math.sqrt(math.expm1(g * g)), math.copysign(1, g) * x, 1e-4, "g->0")

# 向きが未知の平均：確率の式
for om, c in itertools.product((math.pi / 2, math.pi, 4.0, 5.5), (1.0, 1.645)):
    ang = np.linspace(0, 2 * math.pi, 400001)[:-1]
    d = np.where(ang <= om, 0, np.minimum(ang - om, 2 * math.pi - ang))
    k = np.maximum(np.cos(d), 0) ** 2
    num = np.mean(np.where(k > 0, np.exp(-c * c / (2 * np.where(k > 0, k, 1))), 0))
    davies = N.cdf(-c) + om / (2 * math.pi) * math.exp(-c * c / 2)
    if om <= math.pi:
        close(num, davies, 1e-5, f"arc {om}")
    else:
        psi = 2 * math.pi - om
        f = om / (2 * math.pi) * math.exp(-c * c / 2) + integrate.quad(
            lambda a: math.exp(-c * c / (2 * math.cos(a) ** 2)), 0, psi / 2)[0] / math.pi
        close(num, f, 1e-5, f"C5 {om}")
        assert f < davies
arc = N.cdf(-1.645) + 0.25 * math.exp(-1.645**2 / 2)
print("arc size pi/2", arc)
close(arc, 0.115, 0.001, "arc")

# 型3
close(0.85**20, 0.0388, 1e-4, "A2 p")
close(-40 * math.log(0.85), 6.50, 0.005, "A2 LR")
up = 0.85 * 20 ** (1 / 20)
close(up, 0.987, 5e-4, "CI")
for th, h in ((1.0, 1e-4), (2.0, 1e-4)):
    H2 = 2 - 2 * math.sqrt(th / (th + h))
    close(H2 / (h / th), 1, 1e-3, "hellinger")
n = 20
for th in (0.9, 1.0, 1.1):
    cut = 0.05 ** (1 / n)
    pw = min(cut / th, 1) ** n + 1 - min(1, (1 / th) ** n)
    print("power", th, pw)
close(min(0.05 ** (1 / n) / 0.9, 1) ** n, 0.41, 0.005, "power .9")
close(0.05 / 1.1**20 + 1 - 1.1**-20, 0.859, 0.001, "power 1.1")

# Wald for theta^3
close(2 * N.sf(math.sqrt(3.8415 / 9)), 0.514, 0.001, "wald theta3")

# チェルノフの最頻値：標準正規
V = 2 * N.pdf(1)
close(V, 0.484, 5e-4, "V")
close(V ** (-1 / 3), 1.274, 0.001, "scale")

# 解答の値
close(N.sf(1.75), 0.0401, 1e-4, "A1")
close(math.exp(-2) / 6 + N.sf(2), 0.045, 0.001, "A3")
close(N.cdf(2.46 - 1.64), 0.794, 0.001, "B3a")
close(N.cdf(2.46 - 1.96), 0.6915, 5e-5, "B3b")
S6 = 18 / math.sqrt(100 * (math.e - 1))
close(S6**2, 1.89, 0.005, "B6")
Ie = np.array([[3, 1], [1, 3]]) - np.outer([2, 2], [2, 2]) / 4
assert np.allclose(Ie, 2 * np.eye(2))
close(tail(4, 0.25, 0.5), 0.057, 0.001, "C1")
close(math.acos(1 / 3) / (2 * math.pi), 0.196, 0.001, "C1 known")
# 1元配置の変量効果
close(stats.f.cdf(5 / 4, 4, 15), 0.668, 5e-4, "anova P0")
rng_y = np.array([[1.0, 2.0, 0.5], [3.0, 3.5, 4.0], [0.0, 1.0, -1.0], [2.0, 2.5, 1.5]])
m, r = rng_y.shape
ssw = ((rng_y - rng_y.mean(1, keepdims=True)) ** 2).sum()
ssb = r * ((rng_y.mean(1) - rng_y.mean()) ** 2).sum()
s2, lam, s0 = ssw / (m * (r - 1)), ssb / m, (ssw + ssb) / (m * r)
assert lam > s2
closed = m * r * math.log(s0) - m * (r - 1) * math.log(s2) - m * math.log(lam)


def nll(par):
    mu, ls, tau = par
    cov = math.exp(ls) * np.eye(r) + tau * np.ones((r, r))
    return -2 * stats.multivariate_normal(np.full(r, mu), cov).logpdf(rng_y).sum()


full = optimize.minimize(nll, [1.5, 0.0, 1.0], bounds=[(None, None), (-5, 5), (0, 50)]).fun
null = optimize.minimize(lambda p: nll([p[0], p[1], 0.0]), [1.5, 0.0]).fun
close(null - full, closed, 1e-5, "anova LR")
# 範囲を区切った正規混合の上界
lam = lambda g: math.sqrt(math.exp(g * g) * (math.expm1(g * g) - g * g) / math.expm1(g * g) ** 2) if 1e-3 < g < 20 else (math.sqrt(0.5) if g <= 1e-3 else 1.0)
# 相関の混合2階微分を数値微分で確かめる
R = lambda s, t: math.expm1(s * t) / math.sqrt(math.expm1(s * s) * math.expm1(t * t))
for g in (0.5, 1.0, 2.0):
    h = 1e-4
    d = (R(g + h, g + h) - R(g + h, g - h) - R(g - h, g + h) + R(g - h, g - h)) / (4 * h * h)
    close(d, lam(g) ** 2, 1e-5, f"lambda {g}")
for K, v in ((1, 4.80), (3, 6.22), (10, 8.39)):
    L = integrate.quad(lam, 0, K, limit=200)[0]
    c = optimize.brentq(lambda c: 2 * N.cdf(-c) + math.exp(-c * c / 2) / math.pi * L - 0.05, 0.5, 8)
    print("davies", K, L, c * c)
    close(c * c, v, 0.05, f"davies {K}")
# 例題14.1の解答で付表から引く値
close(math.exp(-2.405), 0.090, 5e-4, "14.1 exp")
close(2 * N.sf(2.19), 0.0286, 1e-4, "14.1 normal")
close(0.090 / 3 + 0.0286 / 2, 0.044, 5e-4, "14.1 p")
close(1.1618 * 0.9998, 0.05 ** (-1 / 20), 1e-4, "20^(1/20)")

# チェルノフの分布との尺度：s = c t, c = 2^(2/3) で c^2/2 = sqrt(c)
c23 = 2 ** (2 / 3)
close(c23**2 / 2, math.sqrt(c23), 1e-12, "chernoff scale")


# 演習14.16：LR は kappa だけで決まり、kappa について単調（直接の最大化と sim_ch14.py の式を比べる）
def nll4(par, m4, m2):
    a, b = par
    top = b * b / (4 * a) if b < 0 else 0.0
    peak = math.sqrt(-b / (2 * a)) if b < 0 else 0.0
    end = peak + min(8 / a**0.25, 8 / math.sqrt(b) if b > 0 else math.inf)
    z = 2 * integrate.quad(lambda x: math.exp(-a * x**4 - b * x * x - top), 0, end,
                           points=[peak] if peak > 0 else None, limit=200)[0]
    return a * m4 + b * m2 + math.log(z) + top


def lr4(x, null):
    m4, m2 = np.mean(x**4), np.mean(x**2)
    full = -optimize.minimize(nll4, [0.3, 0.3], args=(m4, m2), bounds=[(1e-4, 50), (-30, 30)]).fun
    if null == "unimodal":
        rest = -optimize.minimize(nll4, [0.3, 0.3], args=(m4, m2), bounds=[(1e-4, 50), (0, 30)]).fun
    else:
        rest = -0.5 * math.log(2 * math.pi * m2) - 0.5
    return 2 * x.size * (full - rest)


from sim_ch14 import lr_per_obs

xs = np.array([-1.3, -1.1, -0.9, -0.2, 0.1, 0.8, 1.0, 1.2, 1.4, -1.0])
for null in ("unimodal", "normal"):
    direct = lr4(xs, null)
    assert direct > 0.1
    k = np.mean(xs**4) / np.mean(xs**2) ** 2
    t = optimize.brentq(lambda t: lr_per_obs(t, null)[0] - k, -30, 30)
    close(2 * xs.size * lr_per_obs(t, null)[1], direct, 1e-4, f"D1 LR {null}")
    close(lr4(3 * xs, null), direct, 1e-3, f"D1 scale {null}")
    grid = [lr_per_obs(t, null) for t in np.linspace(-8, -0.1, 30)]
    assert all(k1 < k2 and l1 > l2 for (k1, l1), (k2, l2) in zip(grid, grid[1:])), "D1 monotone"

# 演習14.17：分散と平均の2乗の比 b/{a(a+b+1)} と、rho が大きくなる例
for k in (10, 1000):
    a, b, rho = k, k * k, 2.0 * (1 + k)
    close(rho * stats.beta.mean(a, b), 2.0, 1e-9, "D2 mean")
    close(stats.beta.var(a, b) / stats.beta.mean(a, b) ** 2, b / (a * (a + b + 1)), 1e-9, "D2 ratio")
    assert b / (a * (a + b + 1)) <= 1 / a
for a in (0.3, 1.0, 4.0):
    m = 1e-3
    for b in (0.5, 2.0, 50.0):
        inside = stats.beta.cdf(1.5 * m, a, b) - stats.beta.cdf(0.5 * m, a, b)
        assert inside <= 2 * (3**a - 1) * stats.beta.cdf(0.5 * m, a, b), "D2 bound"
# 台が動いても DQM が成り立つ例：q=√30 x(1-x)
q = lambda x: math.sqrt(30) * x * (1 - x) if 0 < x < 1 else 0.0
dq = lambda x: math.sqrt(30) * (1 - 2 * x) if 0 < x < 1 else 0.0
close(integrate.quad(lambda x: q(x) ** 2, 0, 1)[0], 1, 1e-10, "q mass")
close(4 * integrate.quad(lambda x: dq(x) ** 2, 0, 1)[0], 40, 1e-9, "q info")
ratios = []
for h in (1e-1, 1e-2, 1e-3):
    rem = lambda x: (q(x - h) - q(x) + h * dq(x)) ** 2
    ratios.append(sum(integrate.quad(rem, a, b)[0] for a, b in ((0, h), (h, 1), (1, 1 + h))) / h**2)
assert ratios[0] > ratios[1] > ratios[2] and ratios[2] < 0.05, ratios

# 例題14.3：全部0の標本では帰無の最大点は a。同じ要約統計でも厳密な LR は K で変わる
a_, b_ = 1.0, 3.0
lam_all0 = optimize.minimize_scalar(lambda l: 100 * l, bounds=(a_, b_), method="bounded").x
close(lam_all0, a_, 1e-4, "clipped MLE")
data = np.repeat([0, 1, 3, 4], 25)
close(data.mean(), 2, 1e-12, "14.3 mean")
close(data.var(), 2.5, 1e-12, "14.3 var")


def nb_ll(k, l):
    return sum(sum(math.log1p(j * k) for j in range(int(v))) - (v + 1 / k) * math.log1p(k * l)
               + v * math.log(l) - math.lgamma(v + 1) for v in data)


null_ll = sum(stats.poisson.logpmf(data, 2.0))
assert 2 * 100 * 10.5 * 1e-6 <= 0.0021 + 1e-12
assert max(2 * (nb_ll(1e-6, l) - null_ll) for l in np.linspace(a_, b_, 201)) <= 0.0021
assert 2 * (nb_ll(0.2, 2.0) - null_ll) > 3.84

# 例題14.4：P(LR=0)=P(A-B/(r-1)<=0) は 1/2 に近づく
for r_ in (2, 4):
    gaps = [abs(stats.f.cdf(m_ / (m_ - 1), m_ - 1, m_ * (r_ - 1)) - 0.5) for m_ in (10, 100, 10000)]
    assert gaps[0] > gaps[1] > gaps[2] and gaps[2] < 0.01, gaps


# 演習14.16（n=2）：W=(sin^2, cos^2)。棄却確率は t で非減少、b で非増加
def cond_rej(t, a, cut=0.62):
    w = lambda th: math.exp(-a * t * t * (math.sin(th) ** 4 + math.cos(th) ** 4 - 0.5))  # 定数は約分される
    th0 = 0.5 * math.asin(math.sqrt(2 * (1 - cut)))  # s = 1 - sin^2(2θ)/2 < cut
    return integrate.quad(w, th0, math.pi / 2 - th0)[0] / integrate.quad(w, 0, math.pi / 2)[0]


def rej(a, b):
    m = lambda t: integrate.quad(lambda th: math.exp(-a * t * t * (math.sin(th) ** 4 + math.cos(th) ** 4)),
                                 0, math.pi / 2)[0]
    num = integrate.quad(lambda t: math.exp(-b * t) * m(t) * cond_rej(t, a), 0, np.inf)[0]
    return num / integrate.quad(lambda t: math.exp(-b * t) * m(t), 0, np.inf)[0]


vals = [cond_rej(t, 1.0) for t in (0.0, 0.5, 1.0, 2.0, 4.0)]
assert all(x < y for x, y in zip(vals, vals[1:])), vals
vals = [rej(1.0, b) for b in (0.0, 0.5, 2.0, 6.0)]
assert all(x > y for x, y in zip(vals, vals[1:])), vals

# 演習14.17：E min(ρΦ,1) の式と、ρ=e^k, a=k^-2, b=1
for a, b, rho in ((0.5, 2.0, 7.0), (2.0, 3.0, 1.5), (1.5, 0.7, 0.4)):
    num = stats.beta(a, b).expect(lambda x: np.minimum(rho * x, 1), points=[min(1 / rho, 0.999)]) if rho > 1 \
        else rho * stats.beta.mean(a, b)
    x0 = min(1 / rho, 1)
    f = rho * a / (a + b) * stats.beta.cdf(x0, a + 1, b) + 1 - stats.beta.cdf(x0, a, b)
    close(num, f if rho > 1 else rho * a / (a + b), 1e-5, "Emin")
tail_p = [1 - (0.1 / math.exp(k)) ** (k**-2) for k in (10, 100, 500)]
assert tail_p[0] > tail_p[1] > tail_p[2] and tail_p[2] < 0.01
assert math.exp(20) / (1 + 20**2) > 1e6

# 幅2の区間の確率を最大にする中心は、非対称なら最頻値と違う（密度 ∝ e^x, e^{-2x}）
M_ = lambda t: integrate.quad(lambda x: math.exp(x) if x <= 0 else math.exp(-2 * x), t - 1, t + 1,
                              points=[0] if t - 1 < 0 < t + 1 else None)[0]
close(optimize.minimize_scalar(lambda t: -M_(t), bounds=(-1.5, 1.5), method="bounded").x, -1 / 3, 1e-4, "center")
close(2.3026 * 1.3010, math.log(20), 1e-3, "log20 table")
print("check_ch14: all passed")
