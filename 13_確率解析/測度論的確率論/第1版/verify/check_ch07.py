"""PR2 第7章「測度の弱収束」の本文と解答に出る数値・有限の反例・恒等式を assert で確かめる。

使い方: python verify/check_ch07.py   （不一致があれば AssertionError で非0終了）

設計書はこの章に数値実験を指定していないので、sim_ch07.py はない。ここで乱数を使うのは、
有限個の立方体に分けた確率（プロホロフの定理の証明の第2段）の例を作るときだけである。
有限個の n や特別な場合しか調べていないので、証明の代わりにはならない。
"""
from fractions import Fraction as F
from math import ceil, comb, erf, exp, factorial, floor, isqrt, log, pi, sqrt

import numpy as np
import sympy as sp
from scipy import integrate, stats

Phi = lambda x: 0.5 * (1 + erf(x / sqrt(2)))
quad = lambda f, a, b, **k: integrate.quad(f, a, b, limit=400, **k)[0]


def close(a, b, tol=1e-9):
    return abs(a - b) <= tol * max(1, abs(b))


# ---- 7.1 弱収束の定義 ----
# δ_n：f_k(x)=max(0,1-d(x,[-k,k])) は n>=k+1 で 0
fk = lambda x, k: max(0.0, 1 - max(0.0, abs(x) - k))
assert all(fk(n, k) == 0 for k in range(1, 30) for n in range(k + 1, 60)) and fk(3, 5) == 1

# ---- 7.2 ポートマントー ----
# δ_{1/n} と δ_0：閉集合{0}、開集合(0,∞)、A=(-1,1)
for n in range(2, 50):
    x = F(1, n)
    assert (x == 0) <= 1 and (x > 0) >= 0 and (-1 < x < 1)
# {f=t} の測度が 1/m 以上の t は m 個以下、∫f dμ = ∫_0^1 μ(f>t)dt（有限の場合）
rng = np.random.default_rng(0)
for _ in range(200):
    w = rng.integers(1, 9, 7); vals = rng.integers(0, 6, 7)
    W = int(w.sum()); f = [F(int(v), 5) for v in vals]
    lhs = sum(F(int(a), W) * b for a, b in zip(w, f))
    rhs = sum(F(1, 5) * sum(F(int(a), W) for a, b in zip(w, f) if b > F(j, 5)) for j in range(5))
    assert lhs == rhs
    for m in range(1, 8):
        assert sum(sum(F(int(a), W) for a, b in zip(w, f) if b == t) >= F(1, m) for t in set(f)) <= m
# 例題7.1：格子点
cnt = lambda n: sum(isqrt(n * n - i * i) for i in range(1, n + 1))
assert cnt(10) == 69 and cnt(100) == 7754 and round(pi / 4, 4) == 0.7854
assert abs(cnt(3000) / 3000 ** 2 - pi / 4) < 4 / 3000

# ---- 7.3 シェフェ ----
def tv_discrete(p, q):
    return 0.5 * float(np.abs(np.asarray(p) - np.asarray(q)).sum())


# 有限の場合に sup_B|μ(B)-ν(B)| = (1/2)Σ|p-q| を全部分集合で確かめる
for _ in range(50):
    p = rng.dirichlet(np.ones(6)); q = rng.dirichlet(np.ones(6))
    best = max(abs(sum(p[i] - q[i] for i in range(6) if m >> i & 1)) for m in range(64))
    assert close(best, tv_discrete(p, q), 1e-12)
# 例7.8：Bin(n,λ/n) と Po(λ)
lam = 2.5; prev = 1
for n in (10, 100, 1000, 10000):
    ks = np.arange(0, 80)
    p = stats.binom.pmf(ks, n, lam / n); q = stats.poisson.pmf(ks, lam)
    k = 3
    prod = lam ** k / factorial(k) * np.prod([(n - j) / n for j in range(k)]) * (1 - lam / n) ** (n - k)
    assert close(prod, comb(n, k) * (lam / n) ** k * (1 - lam / n) ** (n - k), 1e-10)
    d = tv_discrete(p, q); assert d < prev; prev = d
assert prev < 1e-3
# 反例7.9(2)：分布関数と全変動距離 1/π
x, y, u, t = sp.symbols("x y u t", positive=True)
for n in (1, 2, 5):
    Fn = sp.integrate(1 + sp.sin(2 * sp.pi * n * t), (t, 0, x))
    assert sp.simplify(Fn - (x + (1 - sp.cos(2 * sp.pi * n * x)) / (2 * sp.pi * n))) == 0
    val = 0.5 * sum(quad(lambda s: abs(np.sin(2 * pi * n * s)), j / (2 * n), (j + 1) / (2 * n)) for j in range(2 * n))
    assert close(val, 1 / pi, 1e-10)

# ---- 7.4 連続写像 ----
grid = np.linspace(0, 1, 2001)
h = np.minimum(2 * grid, 2 - 2 * grid)
def hit(f):
    idx = np.flatnonzero(f >= 1)
    return grid[idx[0]] if len(idx) else 1.0
assert hit(h) == 0.5
for n in (2, 10, 1000):
    hn = (1 - 1 / n) * h
    assert hit(hn) == 1.0 and close(np.max(np.abs(hn - h)), 1 / n, 1e-12)

# ---- 7.6 質量の逃げ ----
for n in (3, 10, 50):
    Fn = lambda s: (s >= -n) / 3 + Phi(s) / 3 + (s >= n) / 3
    for s in (-2.5, 0.0, 1.7):
        assert close(Fn(s), 1 / 3 + Phi(s) / 3)
assert close(1 / 3 + Phi(-40) / 3, 1 / 3) and close(1 / 3 + Phi(40) / 3, 2 / 3)

# ---- 7.7 プロホロフの証明の第2段：入れ子の区間（d=2、[0,2)^2 に質量、K 段） ----
K = 5
pts = rng.integers(0, 2 * 2 ** K, size=(400, 2)); wt = rng.dirichlet(np.ones(400))
mass = [dict() for _ in range(K + 1)]
for (a, b), w in zip(pts, wt):
    for k in range(K + 1):
        q = (int(a) >> (K - k), int(b) >> (K - k)); mass[k][q] = mass[k].get(q, 0) + w
inter = [dict() for _ in range(K + 1)]
s = 0.0
for q in sorted(mass[0]):
    inter[0][q] = (s, s + mass[0][q]); s += mass[0][q]
assert close(s, 1, 1e-12)
for k in range(K):
    for q, (lo, hi) in inter[k].items():
        s = lo
        for c in sorted(c for c in mass[k + 1] if (c[0] >> 1, c[1] >> 1) == q):
            inter[k + 1][c] = (s, s + mass[k + 1][c]); s += mass[k + 1][c]
        assert close(s, hi, 1e-11)                     # 子の長さの和 = 親の長さ
for v in rng.random(500):
    ys = []
    for k in range(K + 1):
        q = [q for q, (lo, hi) in inter[k].items() if lo <= v < hi]
        assert len(q) == 1
        ys.append(np.array(q[0]) / 2 ** k)
    for k in range(K + 1):
        for j in range(k, K + 1):
            assert np.linalg.norm(ys[j] - ys[k]) <= sqrt(2) * 2.0 ** -k + 1e-12
# 図7.3 の質量：親子の和
m2 = [F(5, 100), F(5, 100), F(15, 100), F(5, 100), F(20, 100), F(30, 100), F(10, 100), F(10, 100)]
m1 = [m2[2 * i] + m2[2 * i + 1] for i in range(4)]; m0 = [m1[0] + m1[1], m1[2] + m1[3]]
assert m1 == [F(1, 10), F(2, 10), F(5, 10), F(2, 10)] and m0 == [F(3, 10), F(7, 10)]
edges = [80 + 70 * float(sum(m2[:i])) for i in range(9)]
assert np.allclose(edges, [80, 83.5, 87, 97.5, 101, 115, 136, 143, 150])
cum = 0; pick = None                                     # 図の u=(125-80)/70 は6番目の区間、左端は 1.25
for i, m in enumerate(m2):
    if cum <= (125 - 80) / 70 < cum + m: pick = i
    cum += m
assert pick == 5 and pick * 0.25 * 32 == 40

# 定理7.17 の後の例：μ_n=δ_{1-1/n} では、1-2^-k を左端とする区間に n>=2^k で入り続ける（m=1、Y_k=1-2^-k）
for k in range(0, 9):
    for n in range(2 ** k, 2 ** k + 300):
        assert floor(2 ** k * (1 - F(1, n))) == 2 ** k - 1

# 命題7.14 の後の例：確率 2^-k で 2^(2^k)。r 次モーメントの項 2^(r2^k-k) は r>0 が小さくても発散する
assert sum(F(1, 2 ** k) for k in range(1, 50)) == 1 - F(1, 2 ** 49)
for r in (1.0, 0.1, 0.01):
    ex = [r * 2 ** k - k for k in range(1, 40)]        # 項の2を底とする対数
    assert ex[-1] > 1e6 and ex[-1] > ex[-2] > ex[-3]
# 前の版で挙げていたコーシー分布は、r=1/2 で有限（値は √2）なので、この例にならない
assert close(2 * quad(lambda s: 2 * s * s / (pi * (1 + s ** 4)), 0, np.inf), sqrt(2), 1e-8)

# 例題7.2：幾何分布
for n in (2, 7, 40):
    r = F(n - 1, n)
    EN = sp.Rational(1, 1) * n; VN = n * n * (1 - F(1, n))
    ks = range(1, 60 * n)
    assert close(sum(k * float(r) ** (k - 1) / n for k in ks), n, 1e-9)
    assert close(sum(k * k * float(r) ** (k - 1) / n for k in ks) / n ** 2, 2 - 1 / n, 1e-9)
    assert VN + n * n == n * n * (2 - F(1, n))
    for a in (F(1, 3), F(2, 5), F(1), F(9, 7)):
        for b in (F(1, 2), F(3, 4), F(2)):
            e1, e2, e12 = floor(n * a), floor(n * b), floor(n * (a + b))
            assert e12 - e1 - e2 in (0, 1)
            assert abs(r ** e12 - r ** (e1 + e2)) <= F(1, n)
# 2次モーメントの条件を外した例（例題7.2の後）：確率1-1/nで率2の指数分布、確率1/nで定数(n+1)/2
gaps, m2s = [], []
tg = np.linspace(0.01, 12, 400)
for n in (10, 1000, 10 ** 5):
    assert (1 - F(1, n)) * F(1, 2) + F(1, n) * F(n + 1, 2) == 1
    G = lambda z: (1 - 1 / n) * np.exp(-2 * z) + (z < (n + 1) / 2) / n
    gaps.append(float(np.abs(G(tg[:, None] + tg[None, :]) - np.outer(G(tg), G(tg))).max()))
    m2s.append((1 - 1 / n) * 0.5 + (n + 1) ** 2 / (4 * n))
    assert gaps[-1] <= 1 / n
assert m2s[0] < m2s[1] < m2s[2] and m2s[2] > 2e4

# ---- 演習 A ----
for n in range(1, 60):
    a = 1 + F((-1) ** n, n)
    assert (0 <= a <= 1) == (n % 2 == 1) and (0 < a < 1) == (n % 2 == 1 and n >= 3)
assert F(5, 23 ** 2) < F(1, 100)
for m in np.linspace(-1, 1, 9):
    for v in np.linspace(0.01, 4, 9):
        sd = sqrt(v); assert 1 - (Phi((23 - m) / sd) - Phi((-23 - m) / sd)) <= 0.01
assert all((n * n <= 10 ** 4) if n <= 100 else F(1, n) < F(1, 100) for n in range(1, 400))

# ---- B1 ----
for n, k in ((5, 1), (9, 3), (30, 4)):
    dens = lambda z: np.prod([(n - j) / n for j in range(k)]) * z ** (k - 1) / factorial(k - 1) * (1 - z / n) ** (n - k)
    assert close(quad(dens, 0, n), 1, 1e-8)
    z0 = 1.3; uu = z0 / n
    assert close(dens(z0), factorial(n) / factorial(k - 1) / factorial(n - k) * uu ** (k - 1) * (1 - uu) ** (n - k) / n)
def tv_b1(n, k=3):
    dens = lambda z: np.prod([(n - j) / n for j in range(k)]) * z ** (k - 1) / factorial(k - 1) * max(0, 1 - z / n) ** (n - k)
    lim = lambda z: z ** (k - 1) / factorial(k - 1) * exp(-z)
    return 0.5 * (quad(lambda z: abs(dens(z) - lim(z)), 0, min(n, 40), points=[1, 2, 4, 6, 8, 10]) + stats.gamma.sf(min(n, 40), k))
vals = [tv_b1(n) for n in (10, 50, 250)]
assert vals[0] > vals[1] > vals[2] and vals[2] < 0.01
assert close(sum((1 - exp(-1)) * exp(-(j - 1)) for j in range(1, 200)), 1)

# ---- B3 ----
assert close(quad(lambda w: 0.5 * exp(-w / 2), 0, 3.0), stats.chi2.cdf(3.0, 2))
# ---- B5：分散の上界 v <= 32M^2/(9π) ----
M, v = sp.symbols("M v", positive=True)
assert sp.simplify(sp.solve(sp.Eq(2 * sp.pi * v, (sp.Rational(8, 3) * M) ** 2), v)[0] - 32 * M ** 2 / (9 * sp.pi)) == 0
for m in np.linspace(-3, 3, 13):
    for vv in (0.01, 0.5, 2, 10, 50):
        for MM in (0.5, 1, 3):
            pr = Phi((MM - m) / sqrt(vv)) - Phi((-MM - m) / sqrt(vv))
            if pr >= 0.75:
                assert abs(m) <= MM and vv <= 32 * MM ** 2 / (9 * pi)

# ---- C1(2)：上限をとる関数 ----
for r in (0.0, 0.4, 1.9, 2.0, 5.0):
    f = lambda z: min(1.0, abs(z) - 1.0)               # x=0
    assert close(f(r) - f(0), min(2, r))
    zs = np.linspace(-6, 6, 241); fz = np.minimum(1, np.abs(zs) - 1)
    assert np.abs(fz).max() <= 1 and (np.abs(np.diff(fz)) <= np.diff(zs) + 1e-12).all()

# ---- C2(4) ----
for n in (2, 5, 30):
    assert [F(1, n) * n ** k for k in (1, 2, 3)] == [1, n, n ** 2]

# ---- C3 ----
a, c, x0 = 0.8, 1.7, -3.0                                # r_{j+1}=a r_j+c のとき r_j <= |x0|+c/(1-a)
r = abs(x0)
for j in range(200):
    assert r <= abs(x0) + c / (1 - a) + 1e-12
    assert close(r, a ** j * abs(x0) + c * (1 - a ** j) / (1 - a), 1e-9)
    r = a * r + c
h3 = lambda z: z / 2 if z > 0 else 1.0
z = 1.0
for j in range(40):
    assert z == 2.0 ** -j and 0 <= z <= 1
    z = h3(z)
assert h3(0) == 1 and h3(1e-9) < 1e-8
for tt in (0.01, 0.4, 1.0, 3.0):                        # x>0 では h(x)>t と x>2t が同じ
    for z in np.linspace(0.001, 9, 700):
        assert (h3(z) > tt) == (z > 2 * tt)
# telescoping：(ν_nκ)-(ν_n) = (μ^(n)-μ^(0))/n（3状態の推移行列）
P = np.array([[.2, .5, .3], [.1, .1, .8], [.6, .3, .1]]); mu = [np.array([1., 0, 0])]
for j in range(12): mu.append(mu[-1] @ P)
nu = sum(mu[:12]) / 12
assert np.allclose(nu @ P - nu, (mu[12] - mu[0]) / 12)

# ---- C4(2) ----
assert close(sum(0.3 * 2.0 ** -k for k in range(1, 60)), 0.3)

print("check_ch07: all assertions passed")
