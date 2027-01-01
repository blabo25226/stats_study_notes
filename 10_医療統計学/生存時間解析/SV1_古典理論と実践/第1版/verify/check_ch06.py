"""SV1 第6章「パラメトリックモデル：ハザード形状の一覧」の検算。

本文・例題・演習の数値、有限の反例、恒等式を assert で確かめる。不一致なら非0で終わる。
証明の代わりではない。外挿の実験は sim_ch06.py。ここでは、その結果のファイルと本文の値を照合する。

使い方: python check_ch06.py
"""
import json
import pathlib
import re

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq, minimize
from scipy.stats import beta, gamma as gamma_d, norm
from scipy.special import gamma, gammaincc, gammaln

NCHECK = 0
HERE = pathlib.Path(__file__).resolve().parent
TEX = (HERE.parent / "parts" / "ch06.tex").read_text(encoding="utf-8")


def ok(cond, msg):
    global NCHECK
    NCHECK += 1
    assert cond, msg


def near(a, b, tol, msg):
    ok(abs(a - b) <= tol, f"{msg}: {a} != {b}")


def shape(lam, grid):
    """数値でハザードの形を分類する。"""
    v = lam(grid)
    d = np.diff(v)
    d = d[np.abs(d) > 1e-12 * np.abs(v[:-1])]
    s = np.sign(d)
    if len(s) == 0:
        return "const"
    changes = s[np.r_[True, s[1:] != s[:-1]]]
    return {(1,): "inc", (-1,): "dec", (1, -1): "hump", (-1, 1): "bath"}.get(tuple(int(x) for x in changes), "other")


# ---------- 対数ロジスティック ----------
def lam_llog(t, k, th):
    x = t / th
    return k / th * x ** (k - 1) / (1 + x ** k)


g = np.linspace(0.01, 40, 4000)
ok(shape(lambda t: lam_llog(t, 0.7, 2), g) == "dec", "llog k<1")
ok(shape(lambda t: lam_llog(t, 1.0, 2), g) == "dec", "llog k=1")
ok(shape(lambda t: lam_llog(t, 2.5, 2), g) == "hump", "llog k>1")
near(g[np.argmax(lam_llog(g, 2.5, 2))], 2 * 1.5 ** (1 / 2.5), 0.02, "llog peak")
near(lam_llog(4, 2, 4), 0.25, 1e-12, "ex 6.A2")


# ---------- 一般化ガンマの五つの形 ----------
def lam_gg(t, nu, p, th=1.0):
    x = (t / th) ** p
    f = p / (th * gamma(nu / p)) * (t / th) ** (nu - 1) * np.exp(-x)
    return f / gammaincc(nu / p, x)


for nu, p, want in [(1, 1, "const"), (2, 1, "inc"), (1, 2, "inc"), (2, 3, "inc"), (0.5, 1, "dec"),
                    (1, 0.5, "dec"), (0.4, 0.6, "dec"), (0.5, 2, "bath"), (3, 0.5, "hump")]:
    hi = 4.0 if p >= 1 else 60.0
    if (nu, p) == (0.5, 2):
        hi = 3.0
    got = shape(lambda t: lam_gg(t, nu, p), np.geomspace(1e-4, hi, 3000))
    ok(got == want, f"GG shape nu={nu} p={p}: {got}")
near(lam_gg(1e-9, 1, 2), 2 / gamma(0.5), 1e-6, "GG f(0+) at nu=1")
for nu, p in [(2, 1), (3, 0.5), (0.5, 2)]:
    near(quad(lambda t: p / gamma(nu / p) * t ** (nu - 1) * np.exp(-t ** p), 0, np.inf)[0], 1, 1e-7, "GG density integrates to 1")


# ---------- 対数正規と逆ガウス ----------
for mu, sg in [(0, 0.3), (0, 1), (1, 2)]:
    lam = lambda t, mu=mu, sg=sg: norm.pdf((np.log(t) - mu) / sg) / (sg * t) / norm.sf((np.log(t) - mu) / sg)
    ok(shape(lam, np.geomspace(1e-2 * np.exp(mu - 2 * sg), np.exp(mu + 5 * sg), 3000)) == "hump", f"lognormal hump {sg}")


def ig_f(t, mu, phi):
    return np.sqrt(phi / (2 * np.pi * t ** 3)) * np.exp(-phi * (t - mu) ** 2 / (2 * mu ** 2 * t))


def ig_S(t, mu, phi):
    r = np.sqrt(phi / t)
    return norm.cdf(r * (1 - t / mu)) - np.exp(2 * phi / mu) * norm.cdf(-r * (1 + t / mu))


for mu, phi in [(1.0, 0.5), (2.0, 3.0), (0.7, 1.4)]:
    near(quad(ig_f, 0, np.inf, args=(mu, phi))[0], 1, 1e-7, "IG integrates to 1")
    for t in [0.2, 1.0, 3.0]:
        near(ig_S(t, mu, phi), quad(ig_f, t, np.inf, args=(mu, phi))[0], 1e-7, "IG survival formula")
    grid = np.geomspace(0.05 * min(mu, phi), 12 * mu * max(1, mu / phi), 2000)
    ok(shape(lambda t: ig_f(t, mu, phi) / ig_S(t, mu, phi), grid) == "hump", "IG hump")
    far = 30 * mu ** 2 / phi
    near(ig_f(far, mu, phi) / ig_S(far, mu, phi), phi / (2 * mu ** 2), 0.12 * phi / mu ** 2, "IG limit (slow)")

# ---------- 対数正規への極限 ----------
ws = np.linspace(-4, 4, 201)
errs = []
for Q in [0.4, 0.1, 0.02, -0.02]:
    k = Q ** -2
    dens = np.exp(np.log(abs(Q)) + k * np.log(k) - gammaln(k) + k * Q * ws - k * np.exp(Q * ws))
    errs.append(np.max(np.abs(dens - norm.pdf(ws))))
ok(errs[0] > errs[1] > errs[2] and errs[2] < 0.01 and errs[3] < 0.01, f"limit to normal {errs}")
Q, sg, mu = 0.8, 0.5, 0.3
p_, nu_, th_ = Q / sg, 1 / (sg * Q), np.exp(mu) * Q ** (2 * sg / Q)
G = Q ** -2
for w in [-1.0, 0.0, 0.7]:
    t = np.exp(mu + sg * w)
    near(gamma_d.sf(G * np.exp(Q * w), G), gammaincc(nu_ / p_, (t / th_) ** p_), 1e-10, "Stacy parameters")

# ---------- スプライン型 ----------
def s_prime(x, g1, g2):
    plus = lambda u: np.maximum(u, 0) ** 2
    return g1 + g2 * 3 * (plus(x - 1) - 0.5 * plus(x) - 0.5 * plus(x - 2))


xs = np.linspace(-3, 8, 100001)
dv = (s_prime(xs, 0, 1))
near(dv.min(), -3, 1e-9, "v1' min")
near(dv.max(), 0, 1e-12, "v1' max")
ok(s_prime(xs, 1, 0.333).min() > 0 and s_prime(xs, 1, 0.334).min() < 0, "gamma2 < 1/3")
near(s_prime(5.0, 1, -0.2), 1.6, 1e-12, "tail slope")
for x in [0.5, 1.5, 3.0]:
    near(s_prime(x, 0, 1), [-1.5 * 0.25, 3 * 0.25 - 1.5 * 2.25, -3][[0.5, 1.5, 3.0].index(x)], 1e-12, "v1' pieces")

# ---------- ワイブルの例題 ----------
t = np.array([1, 2, 3, 4, 6.0])
d = np.array([1, 0, 1, 1, 0])


def gk(k, t=t, d=d):
    D = d.sum()
    return D / k + np.sum(d * np.log(t)) - D * np.sum(t ** k * np.log(t)) / np.sum(t ** k)


near(np.sum(d * np.log(t)), 2.4849, 1e-4, "sum delta log t")
near(np.sum(t ** 2 * np.log(t)), 99.35, 0.01, "sum t^2 log t")
near(gk(2), -0.531, 0.001, "g(2)")
near(np.sum(t ** 1.5), 31.72, 0.005, "sum t^1.5")
near(np.sum(t ** 1.5 * np.log(t)), 45.09, 0.005, "sum t^1.5 log t")
near(np.sum(t ** 1.5 * np.log(t) ** 2), 70.19, 0.01, "sum t^1.5 log^2 t")
near(gk(1.5), 0.220, 0.001, "g(1.5)")
h = 1e-5
near(-(gk(1.5 + h) - gk(1.5 - h)) / (2 * h), 1.909, 0.002, "-g'(1.5)")
near(1.5 + gk(1.5) / 1.909, 1.62, 0.006, "Newton step")
khat = brentq(gk, 0.5, 5)
near(khat, 1.623, 0.0005, "k hat")
near(3 / np.sum(t ** khat), 0.079, 0.0005, "a hat")
near(1 / np.sqrt(-(gk(khat + h) - gk(khat - h)) / (2 * h)), 0.77, 0.005, "se k")
nll = lambda p: -(3 * p[0] + 3 * p[1] + (np.exp(p[1]) - 1) * np.sum(d * np.log(t)) - np.exp(p[0]) * np.sum(t ** np.exp(p[1])))
r = minimize(nll, [np.log(0.1), 0.0], method="Nelder-Mead", options={"xatol": 1e-9, "fatol": 1e-12, "maxiter": 4000})
near(np.exp(r.x[1]), khat, 1e-4, "joint maximization agrees")

# 存在しないデータ：全イベントが最大の時刻
tb, db = np.array([2, 5, 5.0]), np.array([0, 1, 1])
ok(all(gk(k, tb, db) > 0 for k in [0.1, 1, 10, 100]), "no MLE: g>0")

# 演習 B2
for tt, dd, exists in [([1, 2, 3, 3], [0, 0, 1, 1], False), ([3, 3, 5], [1, 1, 0], True),
                       ([1, 2], [0, 1], False), ([2, 7], [1, 0], True)]:
    tt, dd = np.array(tt, float), np.array(dd)
    ok(bool(np.any((dd == 1) & (tt < tt.max()))) == exists, "B2 condition")
    ok((min(gk(k, tt, dd) for k in np.linspace(0.05, 60, 600)) < 0) == exists, "B2 sign change")
tt, dd = np.array([3, 3, 5.0]), np.array([1, 1, 0])
for k, val in [(2, 0.203), (3, -0.023)]:
    near(gk(k, tt, dd) / 2, val, 0.001, "B2 values")
    rr = (5 / 3) ** k
    near(gk(k, tt, dd) / 2, 1 / k - np.log(5 / 3) * rr / (2 + rr), 1e-12, "B2 identity")

# ---------- 区分指数 ----------
def expo(t, d, cut):
    t, d = np.array(t, float), np.array(d)
    e1, e2 = np.minimum(t, cut).sum(), np.maximum(t - cut, 0).sum()
    return e1, e2, int(d[t <= cut].sum()), int(d[t > cut].sum())


e1, e2, d1, d2 = expo([0.5, 1.2, 1.8, 2.5, 3, 4], [1, 0, 1, 1, 0, 1], 2)
ok((e1, e2, d1, d2) == (9.5, 3.5, 2, 2), "reidai 6.2 totals")
near(d1 / e1, 0.211, 5e-4, "l1")
near(d2 / e2, 0.571, 5e-4, "l2")
near(np.exp(-(2 * d1 / e1 + d2 / e2)), 0.371, 5e-4, "S(3)")
e1, e2, d1, d2 = expo([1, 1.5, 3, 4, 5], [1, 0, 1, 0, 1], 2)
ok((e1, e2, d1, d2) == (8.5, 6.0, 1, 2), "A3 totals")
near(np.exp(-(2 * d1 / e1 + d2 / e2)), 0.566, 5e-4, "A3 S(3)")

# 尤度の定数倍（乱数でない任意のデータ）
T = np.array([0.5, 1.2, 1.8, 2.5, 3, 4.0])
Dl = np.array([1, 0, 1, 1, 0, 1])
Z = np.array([0, 1, 1, 0, 1, 0])
cuts = [0, 2, np.inf]
ratios = []
for lam, b in [((0.2, 0.4), 0.3), ((1.1, 0.1), -0.7), ((0.5, 0.5), 0.0)]:
    Lo, Lp = 0.0, 0.0
    for ti, di, zi in zip(T, Dl, Z):
        for m in range(2):
            E = max(0, min(ti, cuts[m + 1]) - cuts[m])
            dim = int(di and cuts[m] < ti <= cuts[m + 1])
            rate = lam[m] * np.exp(b * zi)
            Lo += dim * np.log(rate) - E * rate
            if E > 0:
                Lp += dim * np.log(E * rate) - E * rate
    ratios.append(Lp - Lo)
ok(np.ptp(ratios) < 1e-12, "Poisson likelihood differs by a constant")

# 演習 B5
th = 22 / 13
score = lambda x: 22 - x * (18 / (100 + 50 * x) * 50 + 30 / (80 + 40 * x) * 40)
near(score(th), 0, 1e-12, "B5 score")
p = th / (2 + th)
near(48 * p * (1 - p), 11.92, 0.005, "B5 info")
se = 1 / np.sqrt(48 * p * (1 - p))
near(se, 0.290, 5e-4, "B5 se")
for v, w in zip(np.exp(np.log(th) + np.array([-1.96, 1.96]) * se), [0.96, 2.99]):
    near(v, w, 0.005, "B5 CI")


def nll5(q):
    l1, l2, b = q
    cells = [(100, 10, l1, 0), (50, 8, l1, 1), (80, 16, l2, 0), (40, 14, l2, 1)]
    return -sum(dd_ * (ll + b * z) - E * np.exp(ll + b * z) for E, dd_, ll, z in cells)


near(np.exp(minimize(nll5, [-2, -1.5, 0.3], method="BFGS").x[2]), th, 1e-4, "B5 joint fit")

# ---------- 残差 ----------
t7, d7 = np.array([1, 2, 3, 3, 6.0]), np.array([1, 0, 1, 0, 1])
lam7 = d7.sum() / t7.sum()
near(lam7, 0.2, 1e-12, "B3 lambda")
res = lam7 * t7
near(res.sum(), 3, 1e-12, "sum of residuals = D")
H, vals = 0.0, []
for x, di in zip(res, d7):
    if di:
        H += 1 / np.sum(res >= x - 1e-12)
        vals.append(H)
for a_, b_ in zip(vals, [0.2, 0.533, 1.533]):
    near(a_, b_, 5e-4, "B3 Nelson-Aalen")
near(np.sum(3 / np.sum(t ** khat) * t ** khat), 3, 1e-10, "Weibull residual sum = D")
for n in [5, 10]:
    for x in [0.5, 2.0, 3.0]:
        near(beta.sf(x / n, 1, n - 1), (1 - x / n) ** (n - 1), 1e-12, "beta tail")
near(0.6 ** 4, 0.130, 5e-4, "n=5")
near(0.7 ** 9, 0.040, 5e-4, "n=10")
n = 10
near(n ** 2 * beta.var(1, n - 1), (n - 1) / (n + 1), 1e-12, "var r")
near(-(n - 1) / (n + 1) / (n - 1), -1 / (n + 1), 1e-12, "cov r")

# ---------- ワイブルと対数正規 ----------
a_w = -np.log(0.8)
k_w = np.log(np.log(0.4) / np.log(0.8)) / np.log(3)
sg_l = np.log(3) / (norm.ppf(0.6) - norm.ppf(0.2))
mu_l = -sg_l * norm.ppf(0.2)
for val, want in [(a_w, 0.223), (k_w, 1.286), (mu_l, 0.844), (sg_l, 1.003)]:
    near(val, want, 5e-4, "matched parameters")
Sw = lambda x: np.exp(-a_w * x ** k_w)
Sl = lambda x: norm.sf((np.log(x) - mu_l) / sg_l)
for x, w, l in [(2, 0.580, 0.560), (10, 0.013, 0.073)]:
    near(Sw(x), w, 6e-4, "W value")
    near(Sl(x), l, 6e-4, "LN value")
near(a_w ** (-1 / k_w) * gamma(1 + 1 / k_w), 2.97, 0.005, "W mean")
near(np.exp(mu_l + sg_l ** 2 / 2), 3.85, 0.005, "LN mean")
for x, y in re.findall(r"\((\d+(?:\.\d+)?),(\d\.\d{3}|1)\)", TEX.split(r"\paragraph{二つの分布")[1].split("bkorange,dashed] coordinates {")[1].split("};")[0]):
    near(float(y), Sw(float(x)) if float(x) > 0 else 1, 6e-4, f"figure W at {x}")

for x, y in re.findall(r"\((\d+(?:\.\d+)?),(\d\.\d{3}|1)\)", TEX.split(r"\paragraph{二つの分布")[1].split("bkblue] coordinates {")[1].split("};")[0]):
    near(float(y), Sl(float(x)) if float(x) > 0 else 1, 6e-4, f"figure LN at {x}")

# ---------- 演習の数値 ----------
near(np.exp(-0.5), 0.607, 5e-4, "A1")
a1 = 3 / 90
near(1 / np.sqrt(3), 0.577, 5e-4, "B1 se")
near(np.exp(1.132), 3.102, 5e-4, "B1 exp")
near(a1 / 3.102, 0.0107, 5e-5, "B1 CI a lower")
near(a1 * 3.102, 0.103, 5e-4, "B1 CI a upper")
med = np.sqrt(np.log(2) / a1)
near(med, 4.56, 0.005, "B1 median")
for v, w in zip(med * np.exp(np.array([-0.98, 0.98]) / np.sqrt(3)), [2.59, 8.03]):
    near(v, w, 0.006, "B1 CI median")
for lam_, w in [(0.2, 4.8), (0.1, 7.3), (0.05, 12.3)]:
    near(2.3 + 0.5 / lam_, w, 1e-9, "C3")

# 演習 C1：ゴンペルツの存在条件
def gg_b(b, tt, dd):
    A = quad(lambda s: np.exp(b * s) * np.sum(tt >= s), 0, tt.max(), points=list(tt[:-1]))[0]
    B = quad(lambda s: s * np.exp(b * s) * np.sum(tt >= s), 0, tt.max(), points=list(tt[:-1]))[0]
    return np.sum(dd * tt) - dd.sum() * B / A


tt = np.array([1, 2, 4.0])
ok(gg_b(-20, tt, np.array([1, 0, 1])) > 0 and gg_b(20, tt, np.array([1, 0, 1])) < 0, "C1 exists")
ok(all(gg_b(b, tt, np.array([0, 0, 1])) > 0 for b in [-10, -1, 0.5, 5, 20]), "C1 not exists")

# ---------- 補題の後の例：eta が山型でも lambda は単調減少 ----------
def ex_int(t):
    return t + 1.9 - (t + 1.9) * np.exp(-t)


ex_total = quad(lambda t: np.exp(-ex_int(t)), 0, np.inf)[0]
ex_f0 = 1 / ex_total
ok(ex_f0 < 1.9, "eta example f(0+)")
near(ex_f0, 1.79, 0.01, "eta example f(0+) value")
ok(1 / 1.91 + np.exp(-1.91) * (1 / 1.70 - 1 / 1.91) >= 0.533 > 1 / 1.9, "eta example bound")
ok(1 + np.exp(-0.1) < 1.91 and 1 + 1.9 * np.exp(-1) < 1.70, "eta example eta bounds")
ex_lam = [np.exp(-ex_int(t)) / quad(lambda u: np.exp(-ex_int(u)), t, np.inf)[0] for t in np.linspace(0, 10, 201)]
ok(np.all(np.diff(ex_lam) < 0), "eta example lambda decreasing")

# ---------- 区分指数の定理の反例 ----------
ok(1 / (2 * np.e) < 2 * np.exp(-2), "pe counterexample")

# ---------- 外挿の実験の表 ----------
res = json.loads((HERE / "sim_ch06_result.json").read_text(encoding="utf-8"))
ok(all(res["checks"].values()), "sim checks")
near(res["true_rmst"], 4.09, 0.005, "true RMST")
rows = {"指数": "exp", "ワイブル": "weibull", "ゴンペルツ": "gompertz", "対数正規": "lognormal",
        "対数ロジスティック（正しい）": "loglogistic", "一般化ガンマ": "gengamma"}
table = TEX.split(r"\label{tab:06-sim}")[1].split(r"\end{tabular}")[0]
for name, key in rows.items():
    line = [ln for ln in table.splitlines() if ln.startswith(name + " &")][0]
    nums = [float(x) for x in re.findall(r"[+-]?\d+\.\d+", line)]
    m = res["models"][key]
    near(nums[0], m["bias"], 0.005, name + " bias")
    near(nums[1], m["sd"], 0.005, name + " sd")
    near(nums[2], m["s3"], 0.0005, name + " S3")
    near(nums[3], 100 * m["aic_win"], 0.05, name + " AIC")
    ok(m["mcse"] <= 0.012, "mcse")
ok(max(abs(m["s3"] - 0.5) for m in res["models"].values()) <= 0.015, "S3 within 0.015")

print(f"OK: {NCHECK} checks")
