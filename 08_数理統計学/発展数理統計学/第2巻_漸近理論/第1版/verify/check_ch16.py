"""第16章の本文と解答の数値・有限の反例・恒等式を assert で確かめる。図 figs/ch16_cover.pdf も作る。

不一致があれば AssertionError で非0終了する。乱数は使わない（乱数の実験は sim_ch16.py）。
"""
import math
import pathlib

import numpy as np
from scipy import integrate, special, stats

N = stats.norm
Phi = special.ndtr
HERE = pathlib.Path(__file__).resolve().parent
FIGS = HERE.parent / "figs"
Z = 1.959963984540054


def phi(x):
    return np.exp(-0.5 * np.asarray(x) ** 2) / math.sqrt(2 * math.pi)


def near(a, b, tol, name):
    assert abs(a - b) <= tol, f"{name}: {a} != {b} (tol {tol})"


# ---------- 例題16.1: 過分散ポアソン ----------
A, B = 4 / 16, 9 / 16
near(B / A, 9 / 4, 1e-12, "TIC trace")

# ---------- 反例16(H5): 偏り = 2 - (c phi(c))/n - 1/n ----------
for n in (10**2, 10**4, 10**6, 10**8):
    c = N.isf(1 / n)
    total = 1.0 - c * phi(c) / n - 1 / n + 1.0
    # E[n Xbar^2 ; X1>c] を数値積分で確かめる
    num = integrate.quad(lambda x: (x**2 + (n - 1)) / n * phi(x), c, np.inf)[0]
    near(num, c * phi(c) / n + 1 / n, 1e-10, "ui term")
near(total, 2.0, 1e-6, "ui bias limit")

# ---------- ベルヌーイの周辺尤度 ----------
exact = math.lgamma(31) + math.lgamma(71) - math.lgamma(102)
lhat = 30 * math.log(0.3) + 70 * math.log(0.7)
bic = lhat - 0.5 * math.log(100)
lap = bic + 0.5 * math.log(2 * math.pi) + 0.5 * math.log(0.21)
near(lhat, -61.09, 0.006, "lhat")
near(bic, -63.39, 0.006, "bic")
near(lap, -63.25, 0.006, "laplace")
print(f"BERN exact log m_n = {exact:.4f}, laplace err {lap-exact:.4f}, bic err {bic-exact:.4f}")
near(exact, -63.26, 0.006, "exact log m_n")
near(lap - exact, 0.01, 0.006, "laplace error")
near(exact - bic, 0.13, 0.006, "bic error")
near(0.92 - 0.78, 0.14, 1e-9, "bic dropped term")
# 反例の前の数値実験: 標本の和が0になる確率 (4/9)^1280
near(1280 * math.log10(4 / 9), -450.8, 0.1, "log10 P(sum=0)")

# ---------- 事前密度 |θ| の反例: 恒等式 ----------
for n, xb in ((10, 0.3), (50, -0.1)):
    lhs = 0.5 * integrate.quad(lambda t: abs(t) * math.exp(-(n + 1) * t * t / 2 + n * xb * t), -10, 10, points=[0])[0]
    tau = 1 / math.sqrt(n + 1)
    a = n * xb * tau
    eabs = integrate.quad(lambda g: abs(a + g) * phi(g), -12, 12, points=[-a])[0]
    near(lhs, 0.5 * math.sqrt(2 * math.pi) * tau**2 * math.exp(a * a / 2) * eabs, 1e-9, "prior zero identity")

# ---------- AIC の選択確率 ----------
aic = [stats.chi2.sf(2 * r, r) for r in (1, 2, 3, 4)]
print("AIC1..4 =", [f"{v:.4f}" for v in aic])
near(aic[0], 0.1573, 5e-5, "aic1")
bound = N.sf(math.sqrt(2))
print(f"BOUND = {bound:.4f}")
near(bound, aic[0] / 2, 1e-12, "boundary half")

# ---------- 最大リスク ----------
def risk(h, c):
    a = math.sqrt(c)
    u, v = -a - h, a - h
    return 1 + (h * h - 1) * (Phi(v) - Phi(u)) + v * phi(v) - u * phi(u)


for h in (0.0, 0.7, 2.0, 5.0):
    for c in (2.0, math.log(1000)):
        a = math.sqrt(c)
        num = integrate.quad(lambda z: ((z - (h + z) * (abs(h + z) <= a)) ** 2) * phi(z), -12, 12,
                             points=[p for p in (-a - h, a - h) if -12 < p < 12])[0]
        near(num, risk(h, c), 1e-7, "risk formula")
        assert risk(h, c) <= 1 + c + 2 * a * math.sqrt(2 / math.pi) + 1e-12
for c in (math.log(100), math.log(1e6), 100.0):
    assert risk(math.sqrt(c) / 2, c) >= c / 4 * (2 * Phi(math.sqrt(c) / 2) - 1) - 1e-9
near(risk(0, 2), 0.572, 1e-3, "R(0) AIC")
near(risk(2, 2), 1.643, 3e-3, "R(2) AIC")

# ---------- 予備検定 ----------
n1, n2, s1, s2 = 10, 40, 2.0, 1.0
nu1, nu2 = n1 - 1, n2 - 1
lo, hi = stats.f.ppf([0.025, 0.975], nu1, nu2)
V = s1**2 / n1 + s2**2 / n2


def pretest(m):
    """標本分散の分布の上の2次元積分。u は S1^2 の分位、S2^2 は F の切れ目で区間を分ける。"""
    x, w = np.polynomial.legendre.leggauss(m)
    u, wu = (x + 1) / 2, w / 2
    S1 = s1**2 * stats.chi2.ppf(u, nu1) / nu1
    out = np.zeros(6)
    for a, wa in zip(S1, wu):
        cuts = [0.0]
        for f in (hi, lo):  # F = a/S2 が区間 [lo,hi] ⇔ S2 in [a/hi, a/lo]
            cuts.append(float(stats.chi2.cdf(nu2 * (a / f) / s2**2, nu2)))
        cuts.append(1.0)
        for i in range(3):
            left, right = cuts[i], cuts[i + 1]
            if right - left <= 0:
                continue
            q = np.minimum(left + (right - left) * u, 1 - 1e-15)  # q=1 の分位は無限大になる
            b = s2**2 * stats.chi2.ppf(q, nu2) / nu2
            ww = wa * (right - left) * wu
            sp = (nu1 * a + nu2 * b) / (nu1 + nu2)
            rS = 2 * Phi(-stats.t.ppf(0.975, nu1 + nu2) * np.sqrt(sp * (1 / n1 + 1 / n2) / V))
            df = (a / n1 + b / n2) ** 2 / ((a / n1) ** 2 / nu1 + (b / n2) ** 2 / nu2)
            rW = 2 * Phi(-stats.t.ppf(0.975, df) * np.sqrt((a / n1 + b / n2) / V))
            keep = i == 1
            out += [np.sum(ww * (rS if keep else rW)), np.sum(ww * rS), np.sum(ww * rW), np.sum(ww) * keep,
                    np.sum(ww * rS) * keep, np.sum(ww * rW) * (not keep)]
    return out


p1, p2 = pretest(96), pretest(160)
assert np.max(np.abs(p1 - p2)) < 2e-4, f"pretest quadrature not converged {p1} {p2}"
PP, PS, PW, PKEEP, KS, RW = p2
near(KS + RW, PP, 1e-12, "pretest split")
print(f"PRECOND keep={KS/PKEEP:.4f} reject={RW/(1-PKEEP):.4f}")
print(f"PRE pretest={PP:.4f} student={PS:.4f} welch={PW:.4f} keep={PKEEP:.4f}")
near(PP, 0.073, 5e-4, "pretest level")
near(PS, 0.18, 0.005, "student level")
near(PW, 0.051, 5e-4, "welch level")
near(PKEEP, 0.22, 0.005, "keep prob")
near(KS / PKEEP, 0.22, 0.005, "level given keep")
near(RW / (1 - PKEEP), 0.029, 5e-4, "level given reject")

# ---------- 変数選択後の被覆率 ----------
x, w = np.polynomial.legendre.leggauss(400)


def gl(f, a, b):
    a = np.asarray(a, float)
    b = np.maximum(np.asarray(b, float), a)
    mid, half = (a + b) / 2, (b - a) / 2
    return half * np.sum(w * f(mid[..., None] + half[..., None] * x), axis=-1)


def cover(g, rho, c, z=Z):
    g = np.atleast_1d(np.asarray(g, float))
    r = math.sqrt(1 - rho * rho)
    m = rho * g / r
    first = (Phi(c - g) - Phi(-c - g)) * (Phi(z - m) - Phi(-z - m))

    def f(v):
        return phi(v) * (Phi((z + rho * v) / r) - Phi((-z + rho * v) / r))

    second = gl(f, np.full_like(g, -12.0), np.clip(-c - g, -12, 12)) + gl(f, np.clip(c - g, -12, 12), np.full_like(g, 12.0))
    return first + second


grid = np.linspace(0, 12, 6001)
table = {}
for rho in (0.5, 0.7, 0.9):
    for c, lab in ((math.sqrt(2), "A"), (Z, "T")):
        v = cover(grid, rho, c)
        i = int(np.argmin(v))
        table[(rho, lab)] = v[i]
        near(cover(-grid[i], rho, c)[0], v[i], 1e-10, "symmetry")
        near(v[-1], 0.95, 1e-6, "limit gamma")
        print(f"COVER rho={rho} {lab}: min={v[i]:.4f} at gamma={grid[i]:.3f}, at 0: {v[0]:.4f}")
for key, val in (((0.5, "A"), 0.908), ((0.5, "T"), 0.872), ((0.7, "A"), 0.825),
                 ((0.7, "T"), 0.733), ((0.9, "A"), 0.556), ((0.9, "T"), 0.384)):
    near(table[key], val, 5e-4, f"cover table {key}")
# 公式の独立な確かめ: 2次元正規の直接積分
for g, rho, c in ((1.5, 0.7, math.sqrt(2)), (3.0, 0.9, Z)):
    r = math.sqrt(1 - rho * rho)
    mvn = stats.multivariate_normal([0, 0], [[1, -rho], [-rho, 1]])

    def box(a, b, lo_v, hi_v):
        return mvn.cdf([b, hi_v]) - mvn.cdf([a, hi_v]) - mvn.cdf([b, lo_v]) + mvn.cdf([a, lo_v])

    second = box(-Z, Z, c - g, 12) + box(-Z, Z, -12, -c - g)
    first = (Phi(c - g) - Phi(-c - g)) * (Phi(Z - rho * g / r) - Phi(-Z - rho * g / r))
    near(first + second, cover(g, rho, c)[0], 2e-4, "cover vs mvn")
near(cover(0.7, 0.0, Z)[0], 0.95, 1e-9, "rho=0")

# 図
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

FIGS.mkdir(exist_ok=True)
g = np.linspace(-6, 6, 481)
fig, ax = plt.subplots(figsize=(5.2, 3.0))
ax.plot(g, cover(g, 0.7, math.sqrt(2)), color="#1F4E79", lw=1.6, label="c = sqrt(2) (AIC)")
ax.plot(g, cover(g, 0.7, Z), color="#A12A2A", lw=1.6, ls="--", label="c = 1.96 (5% test)")
ax.axhline(0.95, color="gray", lw=0.8, ls=":")
ax.set_xlabel(r"$\gamma$")
ax.set_ylabel("coverage")
ax.set_ylim(0.65, 1.0)
ax.legend(frameon=False, fontsize=8, loc="lower center")
fig.tight_layout()
fig.savefig(FIGS / "ch16_cover.pdf", metadata={"CreationDate": None})
plt.close(fig)

# ---------- 最大値・多重性 ----------
near(1 - 0.95**10, 0.401, 5e-4, "min p")
near(0.95**10, 0.599, 5e-4, "max of 10")
K10 = N.isf((1 - 0.95**0.1) / 2)
print(f"K10 = {K10:.4f}")
near(K10, 2.80, 0.005, "K10")
near(stats.chi2.isf(0.05, 10), 18.31, 0.005, "chi2_10")
assert K10 < math.sqrt(stats.chi2.isf(0.05, 10))
near(1 - 0.95**2, 0.0975, 1e-12, "reuse")

# ---------- 上位の選択 ----------
K, k = 40, 5
tot = 0.0
for r in range(K - k + 1, K + 1):
    lc = math.lgamma(K + 1) - math.lgamma(r) - math.lgamma(K - r + 1)
    tot += integrate.quad(lambda t: t * math.exp(lc + (r - 1) * special.log_ndtr(t) + (K - r) * special.log_ndtr(-t)) * phi(t), -10, 10)[0]
ws = tot / k * math.sqrt(0.5)
print(f"WS = {ws:.4f}, WT = {ws/2:.4f}")
near(ws, 1.13, 0.006, "winner s")
tanh = 0.5 * math.tanh(0.5 * 1.13 / 0.25)
print(f"TANH = {tanh:.4f}")
near(tanh, 0.489, 5e-4, "two-point posterior")

# ---------- 非正規の反例: P(U=0|E)=2/3 ----------
pE = 0.5 + 0.5 * 0.5
near(0.5 / pE, 2 / 3, 1e-12, "nonnormal")

# ---------- 単調性（切断正規） ----------
def F(m, y, a):
    return (Phi(m - a) - Phi(m - y)) / Phi(m - a)  # 右裾の桁落ちを避けた形


ms = np.linspace(-6, 8, 400)
assert np.all(np.diff(F(ms, 2.5, 1.0)) < 0)

# ---------- 演習 ----------
l200 = 2.3026 * 2.3010
near(l200, 5.298, 5e-4, "log200")
near(824 + 3 * l200, 839.89, 0.01, "A1 bic1")
near(813 + 6 * l200, 844.79, 0.01, "A1 bic2")
near(math.exp(-2), 0.1353, 5e-5, "A2")
near(math.exp(-4), 0.0183, 5e-5, "A2b")
# A3
ex = -0.5 * math.log(26) - 25 * 0.16 / 52
num = math.log(integrate.quad(lambda t: math.exp(-25 * (t - 0.4) ** 2 / 2) * phi(t), -8, 8)[0])
near(ex, num, 1e-9, "A3 exact")
ap = -0.5 * math.log(25) + 0.5 * math.log(2 * math.pi) + N.logpdf(0.4)
near(ex, -1.706, 1e-3, "A3 ex")
near(ap, -1.689, 1e-3, "A3 ap")
near(1 - 0.995**10, 0.049, 5e-4, "A4 bonferroni")
# B1
e1 = integrate.quad(lambda t: t * 4 * t * math.exp(-2 * t), 0, np.inf)[0]
e2 = integrate.quad(lambda t: t * t * 4 * t * math.exp(-2 * t), 0, np.inf)[0]
near(e1, 1, 1e-9, "B1 mean")
near(e2 - e1**2, 0.5, 1e-9, "B1 var")
# B3
near(stats.chi2.sf(0.5, 1), 0.4795, 5e-5, "B3 sigma=2")
# B4
b4 = 0.5 * stats.chi2.sf(4, 1) + 0.25 * stats.chi2.sf(4, 2)
near(b4, 0.0566, 5e-5, "B4")
# B6: 前半と後半の両方を使う場合（Z=(G1+G2)/sqrt2, |G1| は10個の最大）
def b6(g):
    a = abs(g)
    dens = 10 * (2 * Phi(a) - 1) ** 9 * phi(g)  # 符号つきの選んだ値の密度
    return dens * (Phi(-Z * math.sqrt(2) - g) + Phi(-Z * math.sqrt(2) + g))


B6 = integrate.quad(b6, -12, 12, points=[0])[0]
near(integrate.quad(lambda g: 10 * (2 * Phi(abs(g)) - 1) ** 9 * phi(g), -12, 12, points=[0])[0], 1, 1e-9, "max density")
print(f"B6 = {B6:.4f}")
near(B6, 0.2125, 5e-4, "B6 value")
# B8
emax = integrate.quad(lambda t: t * 2 * Phi(t) * phi(t), -12, 12)[0]
near(emax, 1 / math.sqrt(math.pi), 1e-9, "B8")
near(emax / 2, 0.282, 5e-4, "B8 half")
# B7: シェフェ以下（直交計画 d=p=10、nu=∞）は K10 で確認済み
# C2
for n in (2, 5, 30):
    v = integrate.quad(lambda g: n * (n / g - 1) * stats.gamma.pdf(g, n), 0, np.inf)[0]
    near(v, n / (n - 1), 1e-7, "C2")
# C4, C5
c4 = 1 - N.sf(2.5) / N.sf(2.0)
c5 = 1 - N.sf(2.5) / N.sf(1.0)
near(c4, 0.727, 1e-3, "C4")
near(c5, 0.961, 1e-3, "C5")
near(2 * N.sf(2.5), 0.0124, 5e-5, "C5 naive p")
near(F(0.0, 2.5, 1.0), c5, 1e-12, "C5 F")
# ---------- 追加の例: ポアソン2群、切り詰めたベルヌーイ、最大値の例題、リスクの図 ----------
d = 50 * (3 * math.log(3 / 3.5) + 4 * math.log(4 / 3.5))
near(d, 3.58, 0.006, "poisson groups")


def bern_bias(n, th=0.3, de=0.05):
    k = np.arange(n + 1)
    pm = stats.binom.pmf(k, n, th)
    xb = k / n
    t = np.clip(xb, de, 1 - de)
    ell = n * (xb * np.log(t) + (1 - xb) * np.log(1 - t))
    nM = n * (th * np.log(t) + (1 - th) * np.log(1 - t))
    return float(np.sum(pm * (ell - nM)))


be = {n: bern_bias(n) for n in (50, 800, 20000)}
print("BERNBIAS", {n: round(v, 4) for n, v in be.items()})
near(be[20000], 1.0, 2e-3, "bern bias limit")
near(be[50], 1.030, 5e-4, "bern bias n=50")
near(be[800], 1.002, 5e-4, "bern bias n=800")
near(math.exp(2.45), 7.389 * 1.568, 0.01, "bic weights")
near(2 * (1 - N.cdf(0)), 1.0, 1e-12, "sanity")
for y2, val, tol in ((1.0, 0.984, 1e-3), (2.7, 0.26, 0.015)):
    near(1 - N.sf(2.8) / N.sf(y2), val, tol, "max2 example")
near(1 - Phi(-0.586 - 0) + Phi(-3.414), 0.72, 0.002, "h=2 aic select")

hs = np.linspace(0, 6, 1201)
fig, ax = plt.subplots(figsize=(5.2, 3.0))
ax.plot(hs, risk(hs, 2.0), color="#1F4E79", lw=1.6, label="AIC")
ax.plot(hs, risk(hs, math.log(100)), color="#A12A2A", lw=1.6, ls="--", label="BIC n=100")
ax.plot(hs, risk(hs, math.log(1e6)), color="#B35C00", lw=1.6, ls=":", label="BIC n=1e6")
ax.axhline(1.0, color="gray", lw=0.8)
ax.set_xlabel(r"$h$")
ax.set_ylabel("risk")
ax.legend(frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig(FIGS / "ch16_risk.pdf", metadata={"CreationDate": None})
plt.close(fig)
wide = np.linspace(0, 30, 30001)
for c, val, tol in ((2.0, 1.65, 0.006), (math.log(100), 2.8, 0.05), (math.log(1e6), 7.7, 0.05)):
    near(float(np.max(risk(wide, c))), val, tol, "max risk on grid")
print("MAXRISK AIC", round(float(np.max(risk(wide, 2.0))), 3), "BIC100", round(float(np.max(risk(wide, math.log(100)))), 3),
      "BIC1e6", round(float(np.max(risk(wide, math.log(1e6)))), 3))

# 3つの方法の比較と、c_n=0.02n の反例
near(N.isf((1 - math.sqrt(0.95)) / 2), 2.24, 0.005, "K for two")
near(1 - math.sqrt(0.95), 0.0253, 5e-5, "two tail")
near(math.sqrt(0.02), 0.141, 5e-4, "big penalty threshold")
near(math.sqrt(2), 1.41, 5e-3, "split width"); near(2.80 / 1.96, 1.43, 5e-3, "posi width")
# 切断の端の近くでの条件つき区間（a=1）
from scipy import optimize

for y, L0, U0 in ((1.05, -72.74, 1.53), (1.5, -5.99, 3.31), (2.5, -0.34, 4.46), (4.0, 1.96, 5.96)):
    def Fm(m, y=y):
        return 1 - math.exp(special.log_ndtr(m - y) - special.log_ndtr(m - 1.0))

    L = optimize.brentq(lambda m: Fm(m) - 0.975, -200, 20)
    U = optimize.brentq(lambda m: Fm(m) - 0.025, -200, 20)
    near(L, L0, 0.006, "cond L")
    near(U, U0, 0.006, "cond U")
# 演習16-C1(3): rho=0.9, c=z, gamma=1.5 の被覆率の上界（付表の丸め値と厳密値）
g0, rho0 = 1.5, 0.9
m0 = rho0 * g0 / math.sqrt(1 - rho0**2)
in0 = Phi(Z - g0) - Phi(-Z - g0)
first0 = in0 * (Phi(Z - m0) - Phi(-Z - m0))
near(m0, 3.097, 5e-4, "C1 m")
near(in0, 0.677, 1e-3, "C1 keep")
near(first0, 0.086, 1e-3, "C1 first")
near(1 - in0, 0.323, 1e-3, "C1 include")
assert cover(g0, rho0, Z)[0] <= first0 + 1 - in0 < 0.41
print(f"C1 exact={cover(g0, rho0, Z)[0]:.4f} bound={first0 + 1 - in0:.4f}")
# 演習16-B1: E[lambda_hat]=2n/(2n-1) から期待値は n/(2n-1)
for n in (1, 3, 20):
    v1 = integrate.quad(lambda g: n * (2 * n / g - 1) * stats.gamma.pdf(g, 2 * n), 0, np.inf)[0]
    near(v1, n / (2 * n - 1), 1e-7, "B1 exact bias")
# 予備検定の分解の表示値
near(0.223 * 0.224 + 0.777 * 0.0294, PP, 5e-4, "pretest display")
print("check_ch16: all assertions passed")
