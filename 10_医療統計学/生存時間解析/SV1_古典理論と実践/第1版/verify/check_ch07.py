"""SV1 第7章の本文と解答の数値・反例・恒等式の検算。不一致なら非0で終わる。乱数を使う実験は sim_ch07.py。"""
import itertools
import math
from math import exp, log, sqrt

import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm

n_ok = 0


def close(a, b, tol, name):
    global n_ok
    assert abs(a - b) <= tol, f"{name}: {a} != {b}"
    n_ok += 1


def true(cond, name):
    global n_ok
    assert cond, name
    n_ok += 1


# --- 7.1 節：対数ロジスティック、時間比 1.5 ---
def hr_ll(t):
    return (2 * t / (36 + t * t)) / (2 * t / (16 + t * t))


close(hr_ll(1e-9), 0.444, 5e-4, "HR0")
close(hr_ll(4), 0.615, 5e-4, "HR4")
close(hr_ll(12), 0.889, 5e-4, "HR12")
theta = 1.5 ** -2
for t in (0.3, 4, 12, 80):
    O0 = (t / 4) ** 2
    close(hr_ll(t), theta * (1 + O0) / (1 + theta * O0), 1e-12, "PO HR identity")
# 図7.1：AFT は前半で上、後半で PH が上
S0 = lambda t: 1 / (1 + (t / 4) ** 2)
true(S0(2 / 2) > S0(2) ** 0.5 and S0(16 / 2) < S0(16) ** 0.5, "fig crossing")


# --- 対数周期の反例 ---
def V(t, k, A, d):
    return t ** k * (1 + A * np.sin(2 * np.pi * np.log(t) / d))


d, k = log(2), 1.4
A = 0.3 * log(2) / (2 * pi) if (pi := math.pi) else 0
close(A, 0.0331, 5e-5, "A")
bound = k / (k + 2 * math.pi / d)
close(bound, 0.134, 5e-4, "bound")
true(A < bound, "A<bound")
grid = np.exp(np.linspace(-8, 8, 200001))
for kk, AA in ((1.4, A), (1.0, 0.05), (2.0, 0.1)):
    true(AA < kk / (kk + 2 * math.pi / d), "amplitude")
    true(np.all(np.diff(V(grid, kk, AA, d)) > 0), "monotone")
    close(V(2 * 1.7, kk, AA, d), 2 ** kk * V(1.7, kk, AA, d), 1e-10, "scaling 2")
    close(V(4 * 1.7, kk, AA, d), 4 ** kk * V(1.7, kk, AA, d), 1e-10, "scaling 4")
close(V(1.5, k, A, d) / V(1.0, k, A, d), 1.734, 5e-4, "ratio t=1")
close(V(1.5 * sqrt(2), k, A, d) / V(sqrt(2), k, A, d), 1.794, 5e-4, "ratio t=sqrt2")
close(log(1.5) / log(2), 0.585, 5e-4, "fig shift")
close(1 / (1 + 2 * math.pi / d), 0.0994, 5e-5, "B4 bound")
close(2 / (2 + 2 * math.pi / d), 0.181, 5e-4, "C2 bound")


# --- ワイブルの換算と例題7.1 ---
mu, gam, sig = 2.0, 0.5, 0.5
kk, a, beta = 1 / sig, exp(-mu / sig), -gam / sig
for t, z in itertools.product((0.5, 3, 11), (0, 1)):
    close(math.exp(-math.exp((log(t) - mu - gam * z) / sig)), exp(-a * t ** kk * exp(beta * z)), 1e-12, "conversion")
close(exp(beta), 0.368, 5e-4, "HR")
med0 = exp(mu) * log(2) ** sig
close(med0, 6.15, 5e-3, "med0")
close(med0 * exp(gam), 10.14, 1.5e-2, "med1")
var = (0.2 ** 2 + gam ** 2 * 0.1 ** 2 - 0) / sig ** 2
close(var, 0.17, 1e-12, "var")
lo, hi = beta - 1.96 * sqrt(var), beta + 1.96 * sqrt(var)
close(lo, -1.808, 1e-3, "lo")
close(hi, -0.192, 1e-3, "hi")
close(exp(lo), 0.164, 5e-4, "exp lo")
close(exp(hi), 0.825, 5e-4, "exp hi")
# デルタ法の偏微分
f = lambda g, s: -g * exp(-s)
h = 1e-6
s0 = log(sig)
close((f(gam + h, s0) - f(gam - h, s0)) / (2 * h), -1 / sig, 1e-6, "dg")
close((f(gam, s0 + h) - f(gam, s0 - h)) / (2 * h), gam / sig, 1e-6, "ds")


# --- 例題7.2 ---
def groups(data):
    D = sum(d for _, d in data)
    return D, sum(t * t for t, _ in data)


D0, R0 = groups([(2, 1), (3, 1), (5, 0), (6, 1)])
D1, R1 = groups([(4, 1), (6, 0), (8, 1), (10, 0)])
true((D0, R0, D1, R1) == (3, 74, 2, 216), "sums")
a0, a1 = D0 / R0, D1 / R1
close(a0, 0.04054, 5e-6, "a0")
close(a1, 0.009259, 5e-7, "a1")
close(a1 / a0, 0.2284, 5e-5, "ratio")
close(log(a1 / a0), -1.477, 5e-4, "beta")
close(-log(a1 / a0) / 2, 0.738, 5e-4, "gamma")
close(sqrt(a0 / a1), 2.09, 5e-3, "time ratio")

# --- 定理の凹性：(log S)'' と (log f)'' が負 ---
w = np.linspace(-8, 8, 3201)
haz = np.exp(norm.logpdf(w) - norm.logsf(w))
true(np.all(haz > w) and np.all(haz * (haz - w) > 0), "normal hazard")
for logf, logS in (
    (lambda x: x - np.exp(x), lambda x: -np.exp(x)),
    (lambda x: x - 2 * np.log1p(np.exp(x)), lambda x: -np.log1p(np.exp(x))),
    (norm.logpdf, norm.logsf),
):
    x = np.linspace(-4, 4, 801)
    e = 1e-3
    for g in (logf, logS):
        true(np.all((g(x + e) - 2 * g(x) + g(x - e)) / e ** 2 < 0), "log-concave")

# 換算後の母数で数値最大化しても同じ点（ワイブル、打ち切りあり、固定データ）
t = np.array([2, 3, 5, 6, 4, 6, 8, 10.0])
de = np.array([1, 1, 0, 1, 1, 0, 1, 0.0])
z = np.array([0, 0, 0, 0, 1, 1, 1, 1.0])


def nll_aft(p):
    m, g, s = p
    w = (np.log(t) - m - g * z) / np.exp(s)
    return -np.sum(de * (w - s - np.log(t)) - np.exp(w))


def nll_ph(p):
    la, b, lk = p
    k_ = np.exp(lk)
    return -np.sum(de * (la + lk + (k_ - 1) * np.log(t) + b * z) - np.exp(la + b * z) * t ** k_)


opt = dict(method="BFGS", options={"gtol": 1e-9})
r1 = minimize(nll_aft, [1, 0, 0], **opt).x
r2 = minimize(nll_ph, [-3, 0, 0], **opt).x
s_hat = exp(r1[2])
close(r2[2], -r1[2], 1e-5, "k=1/sigma")
close(r2[1], -r1[1] / s_hat, 1e-5, "beta=-gamma/sigma")
close(r2[0], -r1[0] / s_hat, 1e-5, "a=exp(-mu/sigma)")
close(nll_aft(r1), nll_ph(r2), 1e-8, "same max")

# 単調尤度：群1が全員打ち切りなら alpha_gamma を大きくすると増え続ける
de2 = np.array([1, 1, 0, 1, 0, 0, 0, 0.0])


def ll_alpha(kk, a0_, a1_):
    w = kk * np.log(t) - a0_ - a1_ * z
    return np.sum(de2 * (w + np.log(kk) - np.log(t)) - np.exp(w))


vals = [ll_alpha(2.0, 4.0, c) for c in (0, 2, 5, 10, 20)]
true(all(x < y for x, y in zip(vals, vals[1:])), "no maximum")

# --- フレイルティ（ガンマ）のラプラス変換 ---
from scipy.integrate import quad
from scipy.stats import gamma as gam_dist

for r, s in ((0.5, 0.7), (1.0, 2.0), (2.0, 0.3)):
    val = quad(lambda u: math.exp(-u * s) * gam_dist.pdf(u, 1 / r, scale=r), 0, np.inf)[0]
    close(val, (1 + r * s) ** (-1 / r), 1e-6, "laplace")

# --- 演習 A1〜A3 ---
close(1 / 0.8, 1.25, 1e-12, "A1 k")
close(exp(0.5), 1.649, 5e-4, "A1 HR")
close(exp(-0.4), 0.670, 5e-4, "A1 TR")
close(log(6.931), 1.9360, 5e-5, "A1 log")
close(3 + 0.8 * log(log(2)), 2.707, 5e-4, "A1 logt")
close(exp(3) * log(2) ** 0.8, 14.98, 5e-3, "A1 median")
hrA = lambda t: 0.25 * (1 + (t / 5) ** 2) / (1 + 0.25 * (t / 5) ** 2)
close(hrA(5), 0.4, 1e-12, "A2")
close(hrA(10), 0.625, 1e-12, "A2")
close(hrA(5 * sqrt(2)), 0.5, 1e-12, "A2")
close(5 * sqrt(2), 7.07, 5e-3, "A2")
close(exp(-0.5), 0.607, 5e-4, "A3")
close(sqrt(200 * 0.6931), 11.77, 5e-3, "A3 median")
close(1 / 1.5, 0.667, 5e-4, "A3 PO")

# --- B1 ---
l0, l1 = 3 / 18, 2 / 40
b = log(l1 / l0)
close(b, -1.204, 5e-4, "B1")
se = sqrt(1 / 3 + 1 / 2)
close(se, 0.913, 5e-4, "B1 se")
close(b - 1.96 * 0.913, -2.993, 1e-3, "B1 lo")
close(b + 1.96 * 0.913, 0.585, 1e-3, "B1 hi")
close(exp(-2.993), 0.050, 5e-4, "B1")
close(exp(0.585), 1.795, 5e-4, "B1")


# --- B3 順位推定 ---
def U(r):
    data = [(1, 0), (4, 0), (3 / r, 1), (12 / r, 1)]
    return sum(zi - np.mean([zj for tj, zj in data if tj >= ti]) for ti, zi in data)


for r, v in ((0.5, -7 / 6), (1.5, -2 / 3), (6, 2 / 3), (20, 7 / 6)):
    close(U(r), v, 1e-12, "B3")

# --- B2：ゴンペルツは theta=1 以外で AFT にならない（格子で確認） ---
ts = np.linspace(0.05, 3, 60)
for th in (0.5, 2.0):
    res = min(np.max(np.abs(th * np.expm1(ts) - np.expm1(c * ts))) for c in np.linspace(0.05, 4, 4000))
    true(res > 0.05, "B2")
# --- B4(ii) 2^q=3^p は自然数の解をもたない（小さい範囲） ---
true(all(2 ** q != 3 ** p for p in range(1, 60) for q in range(1, 100)), "irrational")

# --- C1 ---
for th, r in ((0.5, 1.5), (3.0, 0.7)):
    xs = np.linspace(0, 50, 501)
    R = th * (1 + r * xs) / (1 + r * th * xs)
    true(np.all(np.sign(np.diff(R)) == np.sign(1 - th)), "C1 monotone")
    close(R[0], th, 1e-12, "C1 at 0")
    close(th * (1 + r * 1e9) / (1 + r * th * 1e9), 1, 1e-6, "C1 limit")
a_, k_, th = 0.3, 1.7, 0.4
for tt in (0.5, 2, 9):
    close(1 / (1 + a_ * tt ** k_ * th), 1 / (1 + a_ * (tt * th ** (1 / k_)) ** k_), 1e-12, "C1 AFT")

# --- (H3) を外した PO の例 ---
S = lambda t: (1 + math.exp(-t)) / 2
O = lambda t: (1 - S(t)) / S(t)
close(2 * (1 + O(40)) / (1 + 2 * O(40)), 4 / 3, 1e-10, "cure limit")

# --- R の survreg の出力（survreg_ch07.R の保存結果）と、本文の換算 ---
import pathlib

res = {}
for line in (pathlib.Path(__file__).with_name("survreg_ch07_result.txt")).read_text(encoding="utf-8").splitlines():
    key, val = line.split()
    res[key] = val
close(float(res["intercept"]), r1[0], 1e-4, "survreg intercept")
close(float(res["z"]), r1[1], 1e-4, "survreg z")
close(float(res["scale"]), s_hat, 1e-4, "survreg scale")
close(float(res["intercept"]), 1.6032, 5e-5, "text mu")
close(float(res["z"]), 0.6939, 5e-5, "text gamma")
close(float(res["scale"]), 0.4093, 5e-5, "text sigma")
close(1 / 0.4093, 2.443, 5e-4, "text k")
close(-0.6939 / 0.4093, -1.695, 5e-4, "text beta")
close(exp(-1.6032 / 0.4093), 0.0199, 5e-5, "text a")
# 比例ハザード形を直接最大にした値（r2 = log a, beta, log k）
close(r2[2], log(2.443), 3e-4, "PH direct k")
close(r2[1], -1.695, 1e-3, "PH direct beta")
close(exp(r2[0]), 0.0199, 5e-5, "PH direct a")

# --- 7.6 節：Lambda0 の連続性だけを外す例（t=1 で 1 跳ぶ） ---
Sj = lambda t: exp(-t) if t < 1 else exp(-(t + 1))
atom = Sj(1 - 1e-12) - Sj(1)
close(atom, exp(-1) - exp(-2), 1e-9, "atom")
close(-log(Sj(1)), 2.0, 1e-12, "Lambda0(1)")
true(-log(Sj(1 - 1e-9)) < 1 and -log(Sj(1 + 1e-9)) > 2, "Lambda0 strictly increasing with jump")

# --- 7.9 節：正安定（alpha=1/2 はレヴィ分布）のラプラス変換 ---
from scipy.stats import levy

for s in (0.3, 1.0, 4.0):
    val = quad(lambda u: math.exp(-u * s) * levy.pdf(u, scale=0.5), 0, np.inf)[0]
    close(val, math.exp(-sqrt(s)), 1e-6, "positive stable")

# --- 定理の後の注意：全員 t_i=1 で打ち切りなら k によらず、切片を大きくすると 0 に近づく ---
ll0 = lambda kk, a0_: float(np.sum(-np.exp(kk * np.log(np.ones(4)) - a0_)))
close(ll0(0.5, 1.0), ll0(3.0, 1.0), 1e-12, "flat in k")
true(ll0(1, 0) < ll0(1, 5) < ll0(1, 20) < 0, "no maximum when D=0")

# --- 演習 B1 (4) ：デザイン行列の階数 ---
X = np.column_stack([np.ones(8), [0, 0, 0, 0, 1, 1, 1, 1]])
true(np.linalg.matrix_rank(X) == 2, "B1 rank")

print(f"check_ch07: {n_ok} 件すべて一致")
