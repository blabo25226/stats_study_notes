"""第8章「検定の最適性」の数値・有限の反例・恒等式の検算。不一致なら例外で非0終了する。

正規分散の両側検定（n=10, n=5）の UMPU 境界もここで数値的に解く。
"""
import itertools
from fractions import Fraction as F
from math import comb, exp, log, factorial

import numpy as np
from scipy import integrate, optimize, stats

TOL = 1e-8


def close(a, b, tol=TOL):
    assert abs(float(a) - float(b)) <= tol, (a, b)


# ---- 冒頭の例と演習 A1 ----
close(F(1, 16) + F(15, 100) * F(4, 16), F(1, 10))
close((81 + 0.15 * 108) / 256, 0.3797, 5e-5)

# ---- 反例: (b) の k>=0 を外す ----
g, f1 = (-1, -2), (1, 1)
for gi, fi, phi in zip(g, f1, (1, 0)):
    assert (gi > -1.5 * fi) == (phi == 1)
grid = np.linspace(0, 1, 101)
eq = [(-a - 2 * b) for a in grid for b in grid if abs(a + b - 1) < 1e-12]
le = [(-a - 2 * b) for a in grid for b in grid if a + b <= 1 + 1e-12]
close(max(eq), -1)
close(max(le), 0)

# ---- 反例: 相似でない不偏検定 (alpha=0.05) ----
a = 0.05
z = stats.norm.isf(a)
assert stats.norm.sf(z + 0.5) < a
for th in [1e-9, 0.1, 1, 3]:
    assert stats.norm.sf(z + 0.5 - (th + 1)) > a


# ---- 補題: 確率化した確率積分変換（離散分布で厳密に） ----
def phi_R(pmf, R):
    """R は [(lo,hi),...]。各点の棄却確率 = 飛びの区間のうち R に入る割合。"""
    out, cum = [], F(0)
    for p in pmf:
        lo, hi = cum, cum + p
        inter = sum(max(F(0), min(hi, r1) - max(lo, r0)) for r0, r1 in R)
        out.append(inter / p)
        cum = hi
    return out


def two_sided(vals, pmf, alpha):
    """2条件をみたす配分 u を二分法なしで厳密に解く（h は区分的に1次）。"""
    mean = sum(v * p for v, p in zip(vals, pmf))

    def h(u):
        phi = phi_R(pmf, [(F(0), u), (1 - alpha + u, F(1))])
        assert sum(f * p for f, p in zip(phi, pmf)) == alpha
        return sum(v * f * p for v, f, p in zip(vals, phi, pmf)) - alpha * mean

    cums = [sum(pmf[:i], F(0)) for i in range(len(pmf) + 1)]
    knots = sorted({F(0), alpha} | {c for c in cums if 0 < c < alpha}
                   | {c - 1 + alpha for c in cums if 0 < c - 1 + alpha < alpha})
    for lo, hi in zip(knots, knots[1:]):
        hl, hh = h(lo), h(hi)
        assert hl >= hh
        if hl >= 0 >= hh:
            u = lo if hl == hh else lo + (hi - lo) * hl / (hl - hh)
            assert h(u) == 0
            return phi_R(pmf, [(F(0), u), (1 - alpha + u, F(1))])
    raise AssertionError("no root")


bin2 = [F(1, 4), F(1, 2), F(1, 4)]
# 演習 B1
for al in [F(1, 10), F(1, 2), F(7, 10)]:
    phi = two_sided([0, 1, 2], bin2, al)
    want = [2 * al, 0, 2 * al] if al <= F(1, 2) else [1, 2 * al - 1, 1]
    assert phi == want, (al, phi)
p34 = [F(1, 16), F(6, 16), F(9, 16)]
close(sum(f * p for f, p in zip(two_sided([0, 1, 2], bin2, F(1, 10)), p34)), 0.125)
# 演習 B2 (2)
hg = [F(1, 20), F(9, 20), F(9, 20), F(1, 20)]
assert two_sided([0, 1, 2, 3], hg, F(1, 10)) == [1, 0, 0, 1]
# 演習 B6
assert two_sided([0, 1, 2], [F(1, 16), F(6, 16), F(9, 16)], F(1, 10)) == [F(2, 5), 0, F(2, 15)]

# 演習 A2, B2 (1): 片側
b6 = [F(comb(6, x), 64) for x in range(7)]
assert phi_R(b6, [(F(19, 20), F(1))]) == [0, 0, 0, 0, 0, F(11, 30), 1]
assert phi_R(hg, [(F(9, 10), F(1))]) == [0, 0, F(1, 9), 1]


# ---- UMPU の最適性を線形計画で確かめる（有限の台） ----
def lp_max(obj, A_eq, b_eq, n):
    r = optimize.linprog(-np.array(obj), A_eq=np.array(A_eq), b_eq=b_eq, bounds=[(0, 1)] * n)
    assert r.success
    return -r.fun


m = 6
base = np.array([comb(m, x) / 2 ** m for x in range(m + 1)])
xs = np.arange(m + 1)
phi = np.array([float(v) for v in two_sided(list(range(m + 1)), [F(comb(m, x), 64) for x in range(m + 1)], F(1, 20))])
for p in [0.1, 0.3, 0.7, 0.95]:
    q = np.array([comb(m, x) * p ** x * (1 - p) ** (m - x) for x in range(m + 1)])
    best = lp_max(q, [base, xs * base], [0.05, 0.05 * 3], m + 1)
    close(best, q @ phi, 1e-9)
# 非対称な帰無仮説 p0=0.3
p0 = F(3, 10)
pm = [comb(m, x) * p0 ** x * (1 - p0) ** (m - x) for x in range(m + 1)]
phi = np.array([float(v) for v in two_sided(list(range(m + 1)), pm, F(1, 20))])
base = np.array([float(v) for v in pm])
for p in [0.05, 0.2, 0.5, 0.9]:
    q = np.array([comb(m, x) * p ** x * (1 - p) ** (m - x) for x in range(m + 1)])
    close(lp_max(q, [base, xs * base], [0.05, 0.05 * 1.8], m + 1), q @ phi, 1e-9)

# ---- 指数分布の例 ----
c1, c2 = -log(0.975), -log(0.025)
close(c1, 0.0253, 5e-5)
close(c2, 3.689, 5e-4)
close(c1 * exp(-c1), 0.0247, 5e-5)
close(c2 * exp(-c2), 0.0922, 5e-5)
beta = lambda lam: 1 - exp(-lam * c1) + exp(-lam * c2)
close(beta(1), 0.05)
assert beta(1.05) < 0.05


# ---- U(0,theta) の両側 UMP ----
def beta_unif(th, th0, al, n):
    cdf = lambda t: min((t / th) ** n, 1.0)
    return (1 - cdf(th0)) + cdf(th0 * al ** (1 / n))


for n, al in [(1, 0.05), (3, 0.2), (7, 0.5)]:
    for th in [0.2, 0.6, 0.95, 1.0, 1.3, 4.0]:
        want = 1 - (1 - al) / th ** n if th >= 1 else min(al / th ** n, 1)
        close(beta_unif(th, 1.0, al, n), want)
    close(beta_unif(1.0, 1.0, al, n), al)
# 上界: 区間を細かく刻んだ線形計画（Y=M の分布で十分）
n, al, K = 3, 0.2, 400
edges = np.linspace(0, 2, K + 1)
mass = lambda th: np.diff(np.minimum((edges / th) ** n, 1.0))
for th in [0.5, 0.8, 1.25, 1.75]:
    r = optimize.linprog(-mass(th), A_ub=[mass(1.0)], b_ub=[al], bounds=[(0, 1)] * K)
    assert r.success
    close(-r.fun, beta_unif(th, 1.0, al, n), 1e-7)
# 演習 A3
close(beta_unif(2, 1, 1 / 16, 4), F(241, 256))
close(beta_unif(0.8, 1, 1 / 16, 4), 0.1526, 5e-5)

# 演習 C1: 指数分布の位置母数
for n, al in [(1, 0.05), (4, 0.1)]:
    c = -log(al) / n
    surv = lambda t, th: min(1.0, exp(-n * (t - th)))
    for th in [-1, -0.1, 0.1, 1, 5]:
        power = (1 - surv(0, th)) + surv(c, th)
        want = 1 - exp(n * th) + al * exp(n * th) if th < 0 else min(al * exp(n * th), 1)
        close(power, want)

# ---- 例: 有界完備でないとき ----
for al in [0.05, 0.3]:
    close(integrate.quad(lambda r: 2 * (1 - r), 1 - al ** 0.5, 1)[0], al)


# ---- フィッシャーの正確検定 m=n=4 ----
def cond(mm, nn, t):
    xs_ = list(range(max(0, t - nn), min(mm, t) + 1))
    return xs_, [F(comb(mm, x) * comb(nn, t - x), comb(mm + nn, t)) for x in xs_]


def nonrandom_size(mm, nn, al):
    tot, region = F(0), []
    for t in range(mm + nn + 1):
        xs_, pm_ = cond(mm, nn, t)
        s = F(0)
        for x, p in sorted(zip(xs_, pm_), reverse=True):
            if s + p > al:
                break
            s += p
            region.append((x, t - x))
        tot += F(comb(mm + nn, t), 2 ** (mm + nn)) * s
    return tot, region


xs_, pm_ = cond(4, 4, 4)
assert [p * 70 for p in pm_] == [1, 16, 36, 16, 1]
assert phi_R(pm_, [(F(19, 20), F(1))]) == [0, 0, 0, F(5, 32), 1]
assert nonrandom_size(4, 4, F(1, 20)) == (F(1, 256), [(4, 0)])
assert nonrandom_size(3, 3, F(1, 10)) == (F(1, 64), [(3, 0)])


# ---- 反例: Omega が開でない（lambda2=1 既知） ----
def po(x, lam):
    return exp(-lam) * lam ** x / factorial(x)


al = 0.05
N = 40
# X だけの片側検定
pm1 = [po(x, 1.0) for x in range(N)]
c = next(x for x in range(N) if sum(pm1[x + 1:]) <= al)
gam = (al - sum(pm1[c + 1:])) / pm1[c]
uncond = lambda lam: sum(po(x, lam) for x in range(c + 1, N)) + gam * po(c, lam)


def cond_power(lam):
    tot = 0.0
    for t in range(N):
        pmf = [comb(t, x) / 2 ** t for x in range(t + 1)]
        cc = next(x for x in range(t + 1) if sum(pmf[x + 1:]) <= al)
        gg = (al - sum(pmf[cc + 1:])) / pmf[cc]
        for x in range(t + 1):
            f = 1.0 if x > cc else gg if x == cc else 0.0
            tot += f * po(x, lam) * po(t - x, 1.0)
    return tot


assert c >= 1
close(uncond(1.0), al)
close(cond_power(1.0), al)
for lam in [1.5, 3, 6]:
    assert uncond(lam) > cond_power(lam) + 1e-3

# ---- t 検定の統計量の恒等式 ----
rng = np.random.default_rng(8)
for _ in range(20):
    x = rng.normal(0.3, 2, 7)
    n = len(x)
    W = x.sum() / np.sqrt((x ** 2).sum())
    t = np.sqrt(n) * x.mean() / x.std(ddof=1)
    close(t, np.sqrt(n - 1) * W / np.sqrt(n - W ** 2), 1e-10)


# ---- 正規分散の両側検定 ----
def umpu_chi(m, al):
    a, b = stats.chi2.ppf([al / 2, 1 - al / 2], m)

    def eqs(c):
        return [stats.chi2.cdf(c[1], m) - stats.chi2.cdf(c[0], m) - (1 - al),
                m * log(c[1] / c[0]) - (c[1] - c[0])]

    c = optimize.fsolve(eqs, [a * 1.1, b * 1.1], xtol=1e-13)
    assert max(abs(v) for v in eqs(c)) < 1e-10
    # 第2の条件を2通りの形で確認する
    close(stats.chi2.cdf(c[1], m + 2) - stats.chi2.cdf(c[0], m + 2), 1 - al)
    close(integrate.quad(lambda w: w * stats.chi2.pdf(w, m), *c)[0], (1 - al) * m)
    return (a, b), tuple(c)


def power(r, c, m):
    return stats.chi2.cdf(c[0] / r, m) + stats.chi2.sf(c[1] / r, m)


for x_ in [0.5, 3.0, 12.0]:
    for m_ in [1, 4, 9]:
        close(stats.chi2.cdf(x_, m_) - stats.chi2.cdf(x_, m_ + 2), 2 * stats.chi2.pdf(x_, m_ + 2))
        close(x_ * stats.chi2.pdf(x_, m_), m_ * stats.chi2.pdf(x_, m_ + 2))

(eq9, um9) = umpu_chi(9, 0.05)
close(eq9[0], 2.700, 5e-4)
close(eq9[1], 19.023, 5e-4)
close(um9[0], 2.953, 5e-4)
close(um9[1], 20.305, 5e-4)
close(9 * 2.3026 * 0.8479, 17.57, 5e-3)
close(9 * log(eq9[1] / eq9[0]), 17.570, 2e-3)
assert power(0.95, eq9, 9) < 0.05
rs = np.linspace(0.5, 2, 1501)
assert min(power(r, um9, 9) for r in rs) > 0.05 - 1e-9
assert power(1.3, eq9, 9) > power(1.3, um9, 9)
# 図の座標
for r, e, u in [(0.7, .0808, .1042), (0.9, .0478, .0552), (0.929, .0473, .0526),
                (1.2, .0832, .0681), (1.4, .1452, .1159)]:
    close(power(r, eq9, 9), e, 5e-5)
    close(power(r, um9, 9), u, 5e-5)
# 演習 B5
(eq4, um4) = umpu_chi(4, 0.05)
close(eq4[0], 0.484, 5e-4)
close(eq4[1], 11.143, 5e-4)
assert 4 * log(eq4[1] / eq4[0]) > eq4[1] - eq4[0] and power(0.95, eq4, 4) < 0.05
# 検出力は r0 より左で減少、右で増加。r>1 では 0.05 を上回る
r0 = (eq4[1] - eq4[0]) / (4 * log(eq4[1] / eq4[0]))
close(r0, 0.85, 5e-3)
assert all(np.diff([power(r, eq4, 4) for r in np.linspace(0.3, r0, 200)]) < 0)
assert all(np.diff([power(r, eq4, 4) for r in np.linspace(r0, 5, 500)]) > 0)
assert min(power(r, eq4, 4) for r in np.linspace(1.001, 5, 500)) > 0.05
assert power(0.85, eq4, 4) < 0.05 < power(0.6, eq4, 4)

# ---- レーマン型の尤度比検定 ----
for al, C in [(F(1, 10), F(2, 25)), (F(2, 5), F(3, 10))]:
    assert al / (2 - al) < C < al
    P0 = [al / 2, F(1, 2) - al, al, F(1, 2) - al, al / 2]
    k = (1 - C) / (1 - al)
    Pp = lambda p: [p * C, k * P0[1], k * al, k * P0[3], (1 - p) * C]
    assert sum(P0) == 1 and all(sum(Pp(F(i, 4))) == 1 for i in range(5))
    sup = [max(Pp(F(0))[i], Pp(F(1))[i]) for i in range(5)]
    lr = [P0[i] / max(P0[i], sup[i]) for i in range(5)]
    assert lr[0] == lr[4] == al / (2 * C) < min(lr[1:4])
    for i in range(5):
        q = Pp(F(i, 4))
        assert q[0] + q[4] == C < al < q[2] == al * k
close(F(1, 10) * F(23, 25) / F(9, 10), 0.102, 3e-4)

# ---- コックスの2つの測定器 ----
s = np.array([1.0, 10.0])
t1 = 5.0
size = lambda L: stats.norm.sf(t1 / (2 * s) + s * L / t1)
L = optimize.brentq(lambda L: size(L).mean() - 0.05, -50, 50)
close(size(L)[0], 0.005, 5e-4)
close(size(L)[1], 0.095, 5e-4)
assert stats.norm.sf(t1 / (2 * s) + s * L / t1 - t1 / s).mean() > stats.norm.sf(stats.norm.isf(0.05) - t1 / s).mean()

# ---- 演習 A5, B3, B4, C3 ----
close(stats.norm.sf(0.96) + stats.norm.cdf(-2.96), 0.170, 5e-4)
al = 0.1
assert al < exp(-1) / 2 and -log(2 * al) > 1
close(2 * al * exp(1) * 0.5 * exp(-1), al)
for a_ in [0.2, 0.7]:
    k = 2 * a_ / (1 + a_ * a_)
    for x_ in [a_ - 0.01, a_ + 0.01, 1 / a_ - 0.01, 1 / a_ + 0.01]:
        assert (2 * x_ / (1 + x_ * x_) > k) == (a_ < x_ < 1 / a_)
    cauchy = lambda th: stats.cauchy.cdf(1 / a_, th) - stats.cauchy.cdf(a_, th)
    close(cauchy(0), (np.arctan(1 / a_) - np.arctan(a_)) / np.pi)
    assert cauchy(100) < cauchy(0) / 10
# C3: 正規平均（U=X, theta1=-1, theta2=1）で区間検定の検出力
c = optimize.brentq(lambda c: stats.norm.cdf(c - 1) - stats.norm.cdf(-c - 1) - 0.05, 1e-6, 10)
pw = lambda th: stats.norm.cdf(c - th) - stats.norm.cdf(-c - th)
assert all(pw(t) > 0.05 for t in [-0.9, 0, 0.9]) and all(pw(t) < 0.05 for t in [-3, -1.1, 1.1, 3])

# ---- 演習 C2: 条件付き分布が a_i を含まない ----
for a_i, th in itertools.product([-2.0, 0.0, 1.5], [-1.0, 0.7]):
    p1, p2 = 1 / (1 + exp(-a_i)), 1 / (1 + exp(-a_i - th))
    close((1 - p1) * p2 / ((1 - p1) * p2 + p1 * (1 - p2)), 1 / (1 + exp(-th)))

# ---- 演習 A4 ----
for p in [0.1, 0.5, 0.9]:
    al, v = 0.3, 0.1
    phi = {(0, 0): al, (1, 1): al, (0, 1): v, (1, 0): 2 * al - v}
    close(sum(f * p ** (i + j) * (1 - p) ** (2 - i - j) for (i, j), f in phi.items()), al)

# ---- 本文の追加例 ----
# U(0,1) 対 U(0,2)
for al in [0.05, 0.6]:
    close(0.5 + 0.5 * al, (1 + al) / 2)
# 指数寿命
close(stats.chi2.isf(0.05, 20), 31.410, 5e-4)
close(stats.chi2.isf(0.95, 20), 10.851, 5e-4)
close(31.410 / 10.851, 2.89, 5e-3)
th = 31.410 / 10.851
close(stats.gamma.sf(31.410 / 2, 10, scale=th), 0.95, 1e-4)
# Bin(2,1/3)
pm = [F(4, 9), F(4, 9), F(1, 9)]
assert two_sided([0, 1, 2], pm, F(1, 10)) == [F(3, 20), 0, F(3, 10)]
for p in [0.0, 0.2, 0.5, 1.0]:
    close(0.15 * (1 - p) ** 2 + 0.3 * p ** 2 - 0.1, 0.45 * (p - 1 / 3) ** 2)
close(0.1125 * 0.64 + 0.45 * 0.04, 0.09)
# 付表の表示桁の値から結論が出ること
a9, b9 = stats.chi2.ppf(0.025, 9), stats.chi2.ppf(0.975, 9)
assert b9 / a9 > 7.0 and b9 - a9 < 16.4 and 9 * 2.3026 * 0.8451 > 17.5
a4, b4 = stats.chi2.ppf(0.025, 4), stats.chi2.ppf(0.975, 4)
assert b4 / a4 > 22 and b4 - a4 < 10.7 and 4 * 2.3026 * 1.3424 > 12.3
close((b4 - a4) / (4 * log(b4 / a4)), 0.85, 5e-3)
close(31.41 / 10.85, 2.89, 6e-3)
c1_, c2_ = -log(0.975), -log(0.025)
assert c1_ <= 0.025 / 0.975 and c1_ * 0.975 <= 0.025 < c2_ * 0.025
# 8.8 節の図の下の説明：a < c1 < b < c2
assert a9 < 2.953 < b9 < 20.305
# 演習 B4：a = tan(pi/4 - pi alpha/2) は alpha の両側でサイズ alpha を与える
for al_ in [0.1, 0.4, 0.6, 0.75, 0.95]:
    a_ = np.tan(np.pi / 4 - np.pi * al_ / 2)
    cdf = stats.cauchy.cdf
    sz = cdf(1 / a_) - cdf(a_) if al_ < 0.5 else cdf(1 / a_) + 1 - cdf(a_)
    close(sz, al_)

# 2標本 t の恒等式
m_, n_ = 5, 7
for _ in range(20):
    x, y = rng.normal(0, 2, m_), rng.normal(1, 2, n_)
    z_ = np.concatenate([x, y])
    D = x.mean() - y.mean()
    QT = ((z_ - z_.mean()) ** 2).sum()
    Sin = ((x - x.mean()) ** 2).sum() + ((y - y.mean()) ** 2).sum()
    kap = m_ * n_ / (m_ + n_)
    W = D / np.sqrt(QT)
    close(QT, Sin + kap * D ** 2, 1e-9)
    close(stats.ttest_ind(x, y).statistic, np.sqrt(kap * (m_ + n_ - 2)) * W / np.sqrt(1 - kap * W ** 2), 1e-9)
# 分散の尤度比検定は n log(c2/c1)=c2-c1
n_ = 10
lr = lambda w: (w / n_) ** (n_ / 2) * exp(-(w - n_) / 2)
w1 = 3.0
w2 = optimize.brentq(lambda w: lr(w) - lr(w1), n_, 100)
close(n_ * log(w2 / w1), w2 - w1, 1e-9)

# 非対称な両側の条件付き検定 m=3, n=5, t=3 と、Bin(4,1/2) の確率化
_, pm35 = cond(3, 5, 3)
assert [p * 56 for p in pm35] == [10, 30, 15, 1]
assert two_sided([0, 1, 2, 3], pm35, F(1, 10)) == [F(59, 200), 0, F(11, 100), 1]
assert phi_R([F(comb(4, x), 16) for x in range(5)], [(F(9, 10), F(1))]) == [0, 0, 0, F(3, 20), 1]

# r>1 では等裾の検定のほうが検出力が高い（n=10）
assert all(power(r, eq9, 9) > power(r, um9, 9) for r in np.linspace(1.01, 30, 3000))

print("check_ch08: all assertions passed")
