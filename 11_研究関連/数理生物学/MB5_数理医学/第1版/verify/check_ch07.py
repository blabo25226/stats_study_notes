"""第7章の本文・例題・演習の数値と恒等式を、本文の式を写すのとは別の方法で確かめる。

使い方: PYTHONIOENCODING=utf-8 python check_ch07.py  （不一致なら AssertionError で非0終了）
"""
import itertools
import math

import numpy as np
from scipy.integrate import dblquad, quad
from scipy.optimize import brentq, minimize_scalar
from scipy.stats import binom, gamma, nbinom, poisson


def close(a, b, tol=1e-9):
    assert abs(a - b) <= tol * max(1.0, abs(b)), (a, b)


# ---------- 連鎖二項模型: 個々の感染の接触を総当たり ----------
def brute_household(s, i0, q):
    """感受性者と感染者の組ごとに 伝わる/伝わらない を全列挙する。"""
    out = {}

    def rec(S, I, path, prob):
        if I == 0:
            out[path] = out.get(path, 0.0) + prob
            return
        if S == 0:
            rec(0, 0, path + (0,), prob)
            return
        for contacts in itertools.product((0, 1), repeat=S * I):
            pr = 1.0
            for c in contacts:
                pr *= (1 - q) if c else q
            new = sum(any(contacts[k * I + j] for j in range(I)) for k in range(S))
            rec(S - new, new, path + (new,), prob * pr)

    rec(s, i0, (), 1.0)
    return out


def final_dist(s, i0, q):
    d = [0.0] * (s + 1)
    for path, pr in brute_household(s, i0, q).items():
        d[sum(path)] += pr
    return d


for q in (0.2, 0.5, 0.8):
    p = 1 - q
    d = final_dist(2, 1, q)
    for a, b in zip(d, (q**2, 2 * p * q**2, p**2 * (1 + 2 * q))):
        close(a, b)
    close(final_dist(1, 1, q)[0], q)
# 反例 7.5 : s=2, i0=2, 道 (1,0)
r = minimize_scalar(lambda q: -brute_household(2, 2, q)[(1, 0)], bounds=(1e-6, 1 - 1e-6), method="bounded",
                    options={"xatol": 1e-10})
close(r.x, math.sqrt(3 / 5), 1e-6)


def mle(loglik):
    r = minimize_scalar(lambda q: -loglik(q), bounds=(1e-6, 1 - 1e-6), method="bounded", options={"xatol": 1e-11})
    return r.x


def chain_ll(counts):
    return lambda q: sum(n * math.log(brute_household(2, 1, q)[path]) for path, n in counts.items())


def final_ll(n):
    return lambda q: sum(k * math.log(v) for k, v in zip(n, final_dist(2, 1, q)))


# 例題 7.1
ex_paths = {(0,): 5, (1, 0): 2, (1, 1): 1, (2, 0): 2}


def paths_ll(counts):
    def f(q):
        d = brute_household(2, 1, q)
        tot = 0.0
        for key, n in counts.items():
            # 末尾の 0 を除いた形で突き合わせる
            pr = sum(v for path, v in d.items() if tuple(x for x in path if x) == tuple(x for x in key if x))
            tot += n * math.log(pr)
        return tot
    return f


close(mle(paths_ll(ex_paths)), 15 / 23, 1e-6)
close(mle(final_ll((5, 2, 3))), (3 + math.sqrt(184)) / 25, 1e-6)
# 演習 7.1 : 列 (I0,I1,...) = (1,0),(1,1,0),(1,1,1),(1,2)
close(mle(paths_ll({(0,): 4, (1,): 2, (1, 1): 2, (2,): 2})), 7 / 12, 1e-6)
# 演習 7.8
close(mle(final_ll((4, 2, 4))), (5 + math.sqrt(649)) / 52, 1e-6)


# 情報量: 道の分布と最終人数の分布を数値微分して定義どおりに
def fisher(dist_fn, q, h=1e-5):
    a, b, c = dist_fn(q - h), dist_fn(q), dist_fn(q + h)
    return sum(((c[k] - a[k]) / (2 * h)) ** 2 / b[k] for k in b if b[k] > 0)


for q in (0.3, 0.5, 0.7):
    p = 1 - q
    full = fisher(lambda x: brute_household(2, 1, x), q)
    fin = fisher(lambda x: dict(enumerate(final_dist(2, 1, x))), q)
    close(full, 2 / (p * q) + 2, 1e-6)
    close(fin, 2 / (p * q) + 2 - 2 * p**2 / (q * (1 + 2 * q)), 1e-6)
close(2 / .25 + 2, 10)

# ---------- ポアソン極限 ----------
for R, k in ((1.5, 1), (2.0, 3)):
    n = 10**6
    for j in range(6):
        close(binom.pmf(j, n, 1 - (1 - R / n) ** k), poisson.pmf(j, k * R), 1e-4)
        close(binom.pmf(j, n // 2, 1 - (1 - R / n) ** k), poisson.pmf(j, k * R / 2), 1e-4)

# ---------- 冒頭の表、再生の式 ----------
I = [2, 3, 5, 6, 9, 12, 17, 22, 26, 24]
w = [0.2, 0.5, 0.3]


def lam(series, w, t):
    return float(np.dot(w, [series[t - 1 - s] if t - 1 - s >= 0 else 0 for s in range(1, len(w) + 1)]))


for t, L, ratio in zip(range(4, 11), (3.1, 4.6, 6.3, 8.7, 12.1, 16.5, 21.3), (1.94, 1.96, 1.90, 1.95, 1.82, 1.58, 1.13)):
    close(lam(I, w, t), L)
    assert round(I[t - 1] / lam(I, w, t), 2) == ratio
# 反例 7.10 (模型を直接シミュレーション)
rng = np.random.default_rng(1)
m2 = rng.poisson(0.9 * np.dot(w, [38, 80, 40]), size=400000).mean()
assert abs(m2 - 53.64) < 5 * math.sqrt(53.64 / 400000)
close(0.9 * np.dot(w, [80, 40, 20]), 37.8)
# 感染者ごとのポアソンの和がポアソンになること(畳み込み)
pm = np.array([1.0])
for lamk, n in ((0.3, 4), (0.7, 2)):
    for _ in range(n):
        pm = np.convolve(pm, poisson.pmf(np.arange(40), lamk))[:40]
assert np.allclose(pm[:20], poisson.pmf(np.arange(20), 2.6))


# ---------- オイラー・ロトカ: 同伴行列の最大固有値と比べる ----------
def growth(wv, R):
    k = len(wv)
    M = np.zeros((k, k))
    M[0] = R * np.array(wv)
    M[1:, :-1] = np.eye(k - 1)
    return max(abs(np.linalg.eigvals(M)))


close(growth(w, 16 / 11), 1.2)
close(growth([0, 1], 1.5625), 1.25)
close(growth([0.5, 0, 0.5], 2 / (0.8 + 0.8**3)), 1.25)
assert round(2 / (0.8 + 0.8**3), 2) == 1.52
close(growth([0.5, 0.5], 1.8), 1.5)
close(growth([0.5, 0.5], 3), (3 + math.sqrt(33)) / 4)
assert growth(w, 0.9) < 1 < growth(w, 1.1)
# ガンマ世代時間: 数値積分
for k, rT in itertools.product((0.5, 1, 2, 6), (-0.3, 0.5, 1.0)):
    T = 5.0
    r = rT / T
    val = quad(lambda a: math.exp(-r * a + gamma.logpdf(a, k, scale=T / k)), 0, np.inf)[0]
    R = 1 / val
    close(R, (1 + rT / k) ** k, 1e-6)
    assert R <= math.exp(rT) + 1e-6
    if k >= 1:
        assert R >= 1 + rT - 1e-6
assert math.sqrt(3) < 2 and abs((1 + 1 / 0.5) ** 0.5 - math.sqrt(3)) < 1e-12


# ---------- 共役: 数値積分 ----------
def posterior_moments(a, b, data):
    dens = lambda R: R ** (a - 1) * math.exp(-b * R) * math.prod(poisson.pmf(i, R * L) for i, L in data)
    z = quad(dens, 0, 15, points=[1.4], limit=200)[0]
    m = quad(lambda R: R * dens(R), 0, 15, points=[1.4], limit=200)[0] / z
    return m, dens, z


m, _, _ = posterior_moments(2, 1, [(24, 17.0), (30, 22.0)])
close(m, 1.4, 1e-6)
close(0.5 * 20 + 0.5 * 14, 17)
close(54 / 39, 18 / 13)
m, _, _ = posterior_moments(1, 0.2, [(22, 12.1), (26, 16.5), (24, 21.3)])
close(m, 73 / 50.1, 1e-6)
assert round(73 / 50.1, 2) == 1.46 and round(math.sqrt(73) / 50.1, 2) == 0.17
assert round(73 / 50.1 - 1.96 * 0.17, 2) == 1.12 and round(73 / 50.1 + 1.96 * 0.17, 2) == 1.79
# 表 7.3 (事後確率はポアソンの累積でも確かめる)
J = I + [22]
for ww, LW, mean, pr in (([0.7, 0.3], 49.4, 0.95, 0.34), ([0.2, 0.5, 0.3], 45.7, 1.02, 0.54),
                         ([0, 0.1, 0.2, 0.4, 0.3], 30.5, 1.53, 0.996)):
    L = lam(J, ww, 10) + lam(J, ww, 11)
    close(L, LW)
    a, b = 47, 0.2 + L
    assert round(a / b, 2) == mean
    v = gamma.sf(1, a, scale=1 / b)
    close(v, poisson.cdf(a - 1, b), 1e-8)
    assert round(v, 3 if pr > 0.99 else 2) == pr, v

# ---------- 段差の例 ----------
m_path = [10.0] * 3
Ls = []
for t in range(1, 14):
    L = np.dot(w, m_path[::-1][:3])
    Ls.append(L)
    m_path.append((1.5 if t <= 10 else 0.8) * L)
for tau, Rbar, LW, sd in ((3, 0.8, 202, 0.063), (7, 1.12, 370, 0.055)):
    idx = range(13 - tau, 13)
    num = sum((1.5 if i + 1 <= 10 else 0.8) * Ls[i] for i in idx)
    den = sum(Ls[i] for i in idx)
    assert round(num / den, 2) == Rbar and round(den) == LW and round(math.sqrt(num / den / den), 3) == sd

# 過分散
close(1 + 1.2 * 20 / 10, 3.4)
mu, kap = 24.0, 10.0
close(nbinom.var(kap, kap / (kap + mu)) / mu, 1 + mu / kap)
assert round(math.sqrt(3.4), 2) == 1.84
# 演習 7.7
assert round(math.sqrt(1.2 / 140), 4) == 0.0926
v = 7 * nbinom.var(5, 5 / 29) / 140**2
assert round(v, 4) == 0.0497 and round(math.sqrt(v), 3) == 0.223
assert (round(1.2 - 1.96 * math.sqrt(v), 2), round(1.2 + 1.96 * math.sqrt(v), 2)) == (0.76, 1.64)
assert (round(1.2 - 1.96 * math.sqrt(1.2 / 140), 2), round(1.2 + 1.96 * math.sqrt(1.2 / 140), 2)) == (1.02, 1.38)
# 演習 7.5
rho = lambda u: 0.3 if u >= 0 else 0.2
ws5 = [0.2] * 5
for k in range(0, 8):
    ratio = rho(k) / sum(ws * rho(k - s) for s, ws in enumerate(ws5, 1))
    assert (ratio > 1 + 1e-12) == (k < 5)
close(rho(0) / sum(ws * rho(-s) for s, ws in enumerate(ws5, 1)), 1.5)


# ---------- 発症間隔: 総当たり ----------
def z_dist(Wd, Ad, same=False):
    out = {}
    for (W, pw), (a1, p1), (a2, p2) in itertools.product(Wd, Ad, Ad):
        if same and a2 != a1:
            continue
        pr = pw * p1 * (1 if same else p2)
        out[W + a2 - a1] = out.get(W + a2 - a1, 0) + pr
    return out


def mv(d):
    m = sum(k * v for k, v in d.items())
    return m, sum((k - m) ** 2 * v for k, v in d.items())


d = z_dist([(2, 1)], [(1, .5), (5, .5)])
assert d == {2: 0.5, 6: 0.25, -2: 0.25}
close(mv(d)[0], 2)
close(mv(d)[1], 8)
x = 0.8
ez = sum(v * x**k for k, v in d.items())
assert round(ez, 3) == 0.776 and round(1 / ez, 2) == 1.29 and round(1 / x**2, 2) == 1.56
assert mv(z_dist([(2, 1)], [(1, .5), (5, .5)], same=True))[1] == 0
d = z_dist([(1, 1)], [(2, .5), (4, .5)])
assert d == {1: 0.5, 3: 0.25, -1: 0.25}
assert mv(d) == (1.0, 2.0)

# ---------- 切断: 二重積分 ----------
mu, r, T = 0.2, 0.1, 3.0
g = lambda u: mu * math.exp(-mu * u)


def cond_mean(lo):
    num = dblquad(lambda s, u: u * g(u) * math.exp(r * s), 0, 200, lambda u: lo, lambda u: T - u)[0]
    den = dblquad(lambda s, u: g(u) * math.exp(r * s), 0, 200, lambda u: lo, lambda u: T - u)[0]
    return num / den


close(cond_mean(-300), 1 / (mu + r), 1e-5)
# ガンマ(2) の遅れ (演習 7.9)
num = quad(lambda u: u * mu**2 * u * math.exp(-mu * u) * math.exp(-r * u), 0, np.inf)[0]
den = quad(lambda u: mu**2 * u * math.exp(-mu * u) * math.exp(-r * u), 0, np.inf)[0]
close(num / den, 2 / (mu + r), 1e-8)
# 確率的な大小
for xx in (0.5, 2, 5, 20):
    assert math.exp(-(mu + r) * xx) < math.exp(-mu * xx)


# 最尤推定の有無: 尤度そのものを格子で調べる
def tr_ll(m, d, L):
    return sum(math.log(m) - m * di - math.log(-math.expm1(-m * Li)) for di, Li in zip(d, L))


grid = np.exp(np.linspace(math.log(1e-6), math.log(20), 3000))
for d_, L_, exists in (((1, 2, 3), (6, 8, 10), True), ((5, 6, 3), (6, 8, 10), False), ((2, 3, 4), (3, 4, 5), False)):
    vals = [tr_ll(m, d_, L_) for m in grid]
    i = int(np.argmax(vals))
    assert (i > 0) == exists, (d_, i)

# ---------- 間引き ----------
lam0, p = 7.0, 0.3
n = np.arange(80)
joint = poisson.pmf(n, lam0)
marg = np.array([sum(joint[N] * binom.pmf(k, N, p) for N in range(80)) for k in range(20)])
assert np.allclose(marg, poisson.pmf(np.arange(20), lam0 * p))
mse = sum(joint[N] * binom.pmf(k, N, p) * (k / p - N) ** 2 for N in range(80) for k in range(N + 1))
close(mse, lam0 * (1 - p) / p, 1e-9)
close(math.sqrt(100 / 0.1), math.sqrt(1000))
for nt, pt, est, sd in ((30, .8, 37.5, 6.8), (18, .5, 36, 8.5), (8, .2, 40, 14.1)):
    close(nt / pt, est)
    assert round(math.sqrt(est / pt), 1) == sd

# ---------- 逆計算 ----------
f = np.array([1, 4, 6, 4, 1]) / 16
t = np.arange(0, 60)
alt = np.convolve(5 + 3 * (-1.0) ** t, f)[4:60]
assert np.allclose(alt, 5)
for om in np.linspace(0.05, math.pi, 40):
    F = sum(fs * np.exp(-1j * om * s) for s, fs in enumerate(f))
    V = np.abs(np.diff(np.concatenate([[0], f, [0]]))).sum()
    assert abs(F) <= V / (2 * math.sin(om / 2)) + 1e-12
    close(abs(F), math.cos(om / 2) ** 4, 1e-9)
close(V, 2 * f.max())
# EM の1歩: 行列で
F_mat = np.array([[.5, 0, 0], [.5, .5, 0], [0, .5, .5]])
y = np.array([4, 10, 6.])
l0 = np.full(3, 10.)
l1 = l0 / F_mat.sum(0) * (F_mat.T @ (y / (F_mat @ l0)))
assert np.allclose(l1, [9, 8, 6])
ll = lambda l: poisson.logpmf(y, F_mat @ l).sum()
assert round(ll(l1) - ll(l0), 2) == 0.81
rng = np.random.default_rng(2)
l = rng.uniform(1, 20, 3)
for _ in range(50):
    ln = l / F_mat.sum(0) * (F_mat.T @ (y / (F_mat @ l)))
    assert ll(ln) >= ll(l) - 1e-10
    l = ln


# ---------- 確率SIR: 区間ごとの指数分布の積を最大化 ----------
def sir_ll(b, gm):
    events = [(1.0, "inf"), (2.0, "rec"), (4.0, "rec")]
    S, Y, last, tot = 9, 1, 0.0, 0.0
    for tm, kind in events:
        a, c = b * S * Y / 10, gm * Y
        tot += -(a + c) * (tm - last)
        tot += math.log(a if kind == "inf" else c)
        if kind == "inf":
            S, Y = S - 1, Y + 1
        else:
            Y -= 1
        last = tm
    return tot - (b * S * Y / 10 + gm * Y) * (5.0 - last)


bh = brentq(lambda b: (sir_ll(b + 1e-6, 0.4) - sir_ll(b - 1e-6, 0.4)), 0.01, 5)
gh = brentq(lambda gm: (sir_ll(0.244, gm + 1e-6) - sir_ll(0.244, gm - 1e-6)), 0.01, 5)
close(bh, 1 / 4.1, 1e-5)
close(gh, 0.4, 1e-5)

# ---------- 裁定で足した記述の確認 ----------
assert abs(0.8 ** -1 - 1.25) < 1e-12
# 形状5の負の二項の共通平均のスコアは、標本平均の前後で正から負に変わる
_I = [24.0] * 7
_score = lambda mu: sum((i - mu) / (mu * (1 + mu / 5)) for i in _I)
assert _score(23.9) > 0 > _score(24.1)

print("check_ch07: all passed")
