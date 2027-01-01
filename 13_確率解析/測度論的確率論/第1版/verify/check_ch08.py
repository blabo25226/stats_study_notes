"""PR2 第8章「中心極限定理」の本文と解答に出る数値・不等式・反例を assert で確かめる。

使い方: python verify/check_ch08.py   （不一致があれば AssertionError で非0終了）

乱数は、不等式に代入する値を選ぶときだけに使う（シード固定）。分布の計算は、二項・ポアソンの確率、
たたみ込み、数値積分で行う。有限個の n や特別な場合しか調べていないので、証明の代わりにはならない。
乱数実験は sim_ch08.py にある（コルモゴロフ距離の関数はそこから読み込む）。
"""
import sys
from fractions import Fraction as F
from itertools import product
from math import ceil, comb, erf, exp, factorial, floor, inf, lgamma, log, pi, sqrt
from pathlib import Path

import numpy as np
import sympy as sp
from scipy import integrate, stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sim_ch08 import dk_coin, dk_exp, dk_unif, f_exp, pair_exact  # noqa: E402

Phi = lambda x: 0.5 * (1 + erf(x / sqrt(2)))
quad = lambda f, a, b, **k: integrate.quad(f, a, b, limit=400, **k)[0]
rng = np.random.default_rng(8)


def close(a, b, tol=1e-9):
    return abs(a - b) <= tol * max(1, abs(b))


# 付表の値（本文と解答で使ったもの）
assert round(1 - Phi(1.00), 4) == 0.1587 and round(1 - Phi(1.43), 4) == 0.0764 and round(1 - Phi(1.53), 4) == 0.0630
assert round(1 - Phi(0.25), 4) == 0.4013 and round(stats.norm.isf(0.025), 2) == 1.96
assert round(log(10), 4) == 2.3026 and round(exp(0.2), 4) == 1.2214 and round(exp(1), 4) == 2.7183
assert round(stats.chi2.isf(0.05, 3), 3) == 7.815

# ---- 8.1 独立で同分布な場合 ----
# 反例 cex:infvar：密度 |x|^{-3}。1-cos u >= 2u^2/5（|u|<=1）、1-φ(s) >= (4/5)s^2 log(1/s)
u = np.linspace(-1, 1, 20001)
assert np.all(1 - np.cos(u) >= 0.4 * u * u - 1e-16) and close(2 * quad(lambda x: x ** -2, 1, inf), 2)


def one_minus_phi_infvar(s):
    """2∫_1^∞ (1-cos sx)/x^3 dx = 2 s^2 ∫_s^∞ (1-cos u)/u^3 du"""
    a = quad(lambda v: (1 - np.cos(v)) / v ** 3 if v > 1e-4 else 0.5 / v, s, 20)
    b = 0.5 / 400 - integrate.quad(lambda v: v ** -3, 20, inf, weight="cos", wvar=1.0)[0]
    return 2 * s * s * (a + b)


for s in (0.9, 0.5, 0.1, 0.01, 1e-3, 1e-4):
    assert one_minus_phi_infvar(s) >= 0.8 * s * s * log(1 / s)
# √n X̄_n の特性関数は 0 に近づき、√(n log n) で割ると e^{-t^2/2} に近づく（後者は log の速さなので緩い基準）
g = [(1 - one_minus_phi_infvar(1 / sqrt(n))) ** n for n in (1e2, 1e4, 1e6, 1e8)]
assert g[0] > g[1] > g[2] > g[3] and g[3] < 1e-4
h = [abs((1 - one_minus_phi_infvar(1 / sqrt(n * log(n)))) ** n - exp(-0.5)) for n in (1e2, 1e4, 1e6, 1e8)]
assert h[0] > h[1] > h[2] > h[3]

# 反例 cex:pairclt：対ごとに独立（m=4 の全数）、T^2=m+2S、極限の値
eps = list(product((-1, 1), repeat=4))
pairs = [(j, l) for l in range(4) for j in range(l)]
for a in range(6):
    for b in range(a):
        cnt = {}
        for e in eps:
            k = (e[pairs[a][0]] * e[pairs[a][1]], e[pairs[b][0]] * e[pairs[b][1]])
            cnt[k] = cnt.get(k, 0) + 1
        assert len(cnt) == 4 and set(cnt.values()) == {4}
assert all(sum(e) ** 2 == 4 + 2 * sum(e[j] * e[l] for j, l in pairs) for e in eps)
# 3つ組は独立でない（ε1ε2・ε1ε3・ε2ε3=1）
assert all(e[0] * e[1] * e[0] * e[2] * e[1] * e[2] == 1 for e in eps)
assert 40 * 39 // 2 == 780 and round(pair_exact(40), 3) == 0.732

# 例題 8.1
assert round(5 * (1 - 0.196), 2) == 4.02 and round(5 * (1 + 0.196), 2) == 5.98
assert round(5 * exp(-0.196), 2) == 4.11 and round(5 * exp(0.196), 2) == 6.08 and abs(1.2214 * 0.996 - 1.2165) < 5e-5
lo, hi = 1000 / stats.chi2.isf(0.025, 200), 1000 / stats.chi2.ppf(0.025, 200)
assert round(lo, 2) == 4.15 and round(hi, 2) == 6.15

# ---- 8.2 2つの不等式 ----
for _ in range(2000):
    N = int(rng.integers(1, 8))
    z, w = [np.sqrt(rng.random(N)) * np.exp(2j * pi * rng.random(N)) for _ in range(2)]
    assert abs(np.prod(z) - np.prod(w)) <= np.abs(z - w).sum() + 1e-14
    tel = sum(np.prod(z[:j]) * (z[j] - w[j]) * np.prod(w[j + 1:]) for j in range(N))
    assert abs(tel - (np.prod(z) - np.prod(w))) < 1e-13
assert abs(2 * 2 - 1) > 1 + 1  # (H1) を外した例
x = np.concatenate([np.linspace(-60, 60, 120001), np.logspace(-2, 2, 500)])
rem = np.abs(np.exp(1j * x) - 1 - 1j * x + x * x / 2)
assert np.all(rem <= np.minimum(np.abs(x) ** 3 / 6, x * x) * (1 + 1e-9) + 1e-14)
z = -rng.exponential(2, 20000) + 1j * rng.normal(0, 4, 20000)
assert np.all(np.abs(np.exp(z) - 1 - z) <= np.abs(z) ** 2 / 2 * (1 + 1e-9))
# lem:cf8：指数分布-1（平均0、分散1）。両辺を数値積分で
for t in (0.1, 0.5, 1, 3):
    phi = np.exp(-1j * t) / (1 - 1j * t)
    mid = quad(lambda y: min(abs(t * (y - 1)) ** 3 / 6, (t * (y - 1)) ** 2) * exp(-y), 0, 60, points=[1])
    assert abs(phi - (1 - t * t / 2)) <= mid + 1e-10
    for e in (0.3, 1, 2):
        tail = 1 - quad(lambda y: (y - 1) ** 2 * exp(-y), max(0, 1 - e), 1 + e)
        assert mid <= e * t ** 3 / 6 + t * t * tail + 1e-10

# ---- 8.3 条件の関係 ----
# 弱い意味の無視可能性だけが成り立つ例：P(X≠0)=1/n^2、分散1
assert all(2 * F(1, 2 * n * n) == F(1, n * n) and 2 * F(1, 2 * n * n) * n * n == 1 for n in range(1, 30))
assert abs(2 ** 8 / 510 - 0.5) < 0.01 and sum(2 ** k for k in range(1, 9)) == 510 and sum(range(1, 9)) == 36

# k_n→∞ は自動的に出る：B_n^2 <= k_n max σ^2（重み付きの和では a_n^2 >= 1/k_n）
for _ in range(200):
    c2 = rng.exponential(1, int(rng.integers(1, 30)))
    assert c2.sum() <= len(c2) * c2.max() * (1 + 1e-12)

# ---- 8.4 リンデベルグ・フェラー ----
# eq:08-lf の右辺が左辺を抑える：I_k-1/k を B_n で割った配列（特性関数は閉じた形）
for n in (10, 1000):
    p = 1 / np.arange(1, n + 1)
    s2 = p * (1 - p); B = sqrt(s2.sum())
    for t in (0.5, 2.0):
        q = t / B
        lhs = abs(np.prod(np.exp(-1j * q * p) * (1 + p * (np.exp(1j * q) - 1))) - exp(-t * t / 2))
        for e in (0.05, 0.3, 1):
            L = (p * (1 - p) ** 2 * (1 - p > e * B) + (1 - p) * p ** 2 * (p > e * B)).sum() / B ** 2
            assert lhs <= e * t ** 3 / 6 + t * t * L + t ** 4 / 8 * s2.max() / B ** 2 + 1e-12
# リヤプノフが使えないが分散が有限な密度 c/(|x|^3 (log|x|)^2)
assert close(quad(lambda y: 1 / y ** 2, 1, inf), 1)  # x=e^y で ∫_e^∞ dx/(x log^2 x)=1
assert quad(lambda y: exp(0.1 * y) / y ** 2, 1, 200) > 1e4  # δ=0.1 の積分は発散していく
# 例題 8.2：R_n の正確な分布
n = 10 ** 6
kk = np.arange(1, n + 1); p = 1.0 / kk
m, v = p.sum(), (p * (1 - p)).sum()
assert abs(m - (log(n) + 0.5772157)) < 1e-5 and abs(v - (log(n) + 0.5772157 - pi ** 2 / 6)) < 1e-5
assert round(6 * 2.3026, 3) == 13.816 and round(m, 3) == 14.393 and round(v, 3) == 12.748 and round(sqrt(v), 3) == 3.570
assert round((19.5 - 14.393) / 3.570, 2) == 1.43 and round((19.5 - 13.816) / 3.717, 2) == 1.53 and round(sqrt(13.816), 3) == 3.717


def pgf_tail(p, r):
    """P(ΣI_k<r) を、確率母関数 Π(1-p_k+p_k z) の係数から（円周上の離散フーリエ変換）"""
    M = 128
    zz = np.exp(2j * pi * np.arange(M) / M)
    val = np.array([np.exp(np.log(1 - p[1:] + p[1:] * w).sum()) * w for w in zz])
    c = (np.fft.fft(val) / M).real
    assert abs(c.sum() - 1) < 1e-9 and c.min() > -1e-12
    return c[:r].sum()


assert round(1 - pgf_tail(p, 20), 4) == 0.0815

# ---- 8.5 逆と置換法 ----
for n in range(1, 40):
    assert 2 ** (n + 1) - 2 <= 2 * 2 ** n and F(2 ** n, 2 ** (n + 1) - 2) > F(1, 2)
w = np.linspace(-50, 50, 100001)
assert np.all(w * w / 2 - 1 + np.cos(w) >= -1e-12)
for e in (0.1, 0.5, 2):  # t^2=4/ε^2+2 とした評価
    t2 = 4 / e ** 2 + 2
    a = np.linspace(e, 50 * e, 5000)
    assert np.all(t2 * a * a / 2 - 1 + np.cos(sqrt(t2) * a) >= a * a - 1e-9)
assert close(quad(lambda y: 2 * y ** 3 * exp(-y * y / 2) / sqrt(2 * pi), 0, 40), 4 / sqrt(2 * pi)) and 4 / sqrt(2 * pi) < 2
# eq:08-swap：f=cos（K2=K3=1）、X_k=±1/√n
for n in (1, 4, 25, 400):
    lhs = abs(np.cos(1 / sqrt(n)) ** n - exp(-0.5))
    e = 1 / sqrt(n)  # |X|<=ε なので L_n(ε)=0
    assert lhs <= e / 6 + 1 / (3 * sqrt(n))

# ---- 8.6 多次元 ----
for _ in range(50):
    A = rng.normal(size=(3, 2)); S = A @ A.T  # 階数2（逆行列なし）
    lam, Q = np.linalg.eigh(S)
    R = Q @ np.diag(np.sqrt(np.clip(lam, 0, None)))
    assert np.allclose(R @ R.T, S)
# 例題 8.3：指数分布の中心モーメント、(3) の分散、恒等式
y = sp.symbols("y", positive=True)
mu = [sp.integrate((y - 1) ** j * sp.exp(-y), (y, 0, sp.oo)) for j in range(5)]
assert mu == [1, 0, 1, 2, 9]
S = sp.Matrix([[1, mu[3]], [mu[3], mu[4] - 1]]); t = sp.Matrix([-1, sp.Rational(1, 2)])
assert (t.T * S * t)[0] == 1 and sp.Rational(8, 4) + 1 == 3
for _ in range(100):
    n = int(rng.integers(2, 20)); X = rng.normal(2, 3, n)
    s2, D = X.var(ddof=1), ((X - 2) ** 2).mean()
    assert abs(sqrt(n) * (s2 - D) - (s2 / sqrt(n) - sqrt(n) * (X.mean() - 2) ** 2)) < 1e-9

# ---- 8.7 ポアソン ----
def conv(ps, M=60):
    c = np.zeros(M); c[0] = 1
    for q in ps:
        c[1:] = c[1:] * (1 - q) + c[:-1] * q; c[0] *= 1 - q
    return c


po = lambda lam, M=60: stats.poisson.pmf(np.arange(M), lam)
lam = 1.7
d = [np.abs(conv([lam / n] * n) - po(lam)).sum() / 2 for n in (10, 100, 1000)]
assert d[0] > d[1] > d[2] and all(a <= lam ** 2 / n for a, n in zip(d, (10, 100, 1000)))
c = conv([0.5] + [(lam - 0.5) / 1999] * 1999)  # (H3) を外す
lim = 0.5 * po(lam - 0.5) + 0.5 * np.concatenate([[0], po(lam - 0.5)[:-1]])
assert np.abs(c - lim).max() < 1e-3 and np.abs(c - po(lam)).max() > 0.03
for n in (100, 10 ** 4):  # リンデベルグの左辺
    q = lam / n
    L = n * (q * (1 - q) ** 2 * (1 - q > 0.5) + (1 - q) * q * q * (q > 0.5))
    assert abs(L - lam) <= 2 * lam * lam / n + 1e-12

# ---- 8.8 近似の誤差 ----
assert round((sqrt(10) + 3) / (6 * sqrt(2 * pi)), 4) == 0.4097 and ceil((0.4748 / 0.01) ** 2) == 2255
assert round(1 / sqrt(2 * pi), 3) == 0.399
ns = (4, 16, 64, 256)
assert [round(dk_exp(n)[0] * sqrt(n), 4) for n in ns] == [0.1334, 0.1331, 0.1330, 0.1330]
assert [round(dk_coin(n)[0] * sqrt(n), 3) for n in ns] == [0.375, 0.393, 0.397, 0.399]
assert [round(dk_unif(n) * n, 4) for n in ns] == [0.0295, 0.0279, 0.0276, 0.0276]
for n in ns:  # 跳びの下限と、ベリー・エッセン（ρ/σ^3：指数 12/e-2、硬貨 1）
    dc, jump = dk_coin(n)
    assert jump / 2 <= dc + 1e-12 <= 0.4748 / sqrt(n) and dk_exp(n)[0] <= 0.4748 * (12 / exp(1) - 2) / sqrt(n)
assert close(quad(lambda s: abs(s - 1) ** 3 * exp(-s), 0, 60, points=[1]), 12 / exp(1) - 2, 1e-7)
assert round(stats.binom.cdf(8, 16, 0.5), 4) == 0.5982 and round(1 - 0.4013, 4) == 0.5987
for q in (0.01, 0.3, 0.5):  # ベルヌーイの ρ/σ^3
    r = q * (1 - q) ** 3 + (1 - q) * q ** 3
    assert close(r / (q * (1 - q)) ** 1.5, (q * q + (1 - q) ** 2) / sqrt(q * (1 - q)))

# ==== 演習 A ====
assert 48 * F(1, 12) == 4 and F(26 - 24, 2) == 1
assert ceil(1.96 ** 2 / 12 / 0.0025) == 129 and round(1.96 ** 2 / 12 / 0.0025, 2) == 128.05
assert close(quad(lambda s: 3 * s ** -4, 1, inf), 1) and close(quad(lambda s: 3 * s ** -2, 1, inf), 3)
for n in (5, 50):
    assert sum(F(k) for k in range(1, n + 1)) == F(n * (n + 1), 2) and sum(4 ** k for k in range(1, n + 1)) == (4 ** (n + 1) - 4) // 3
assert abs(4 ** 30 / ((4 ** 31 - 4) / 3) - 0.75) < 1e-9
assert close(quad(lambda s: s * exp(-s), 1, 60), 2 / exp(1))
E = exp(-1); S = np.array([[1, E], [E, E * (1 - E)]])
assert close(np.array([1, -1]) @ S @ np.array([1, -1]), 1 - E - E * E) and np.linalg.eigvalsh(S).min() > 0
c = conv([2 * k / 2000 ** 2 for k in range(1, 2001)])
assert abs(c[0] - E) < 1e-3 and abs(1 - c[0] - c[1] - (1 - 2 * E)) < 1e-3
c = conv([0.5] + [1 / (2 * 1999)] * 1999)
assert abs(c[0] - 0.5 * exp(-0.5)) < 1e-3 and 0.5 + 1999 / (2 * 1999) == 1

# ==== 演習 B ====
# B1：P(√n(q̂-q)<=y)=P(Bin(n,F(x_n))>=np)。正規、p=0.5、分散 π/2。(4) は Φ(y|y|)
n = 10 ** 6
for yy in (-1.0, 0.3, 2.0):
    lhs = stats.binom.sf(ceil(n * 0.5) - 1, n, Phi(yy / sqrt(n)))
    assert abs(lhs - Phi(yy / sqrt(pi / 2))) < 2e-3
    xn = yy * n ** -0.25
    assert abs(stats.binom.sf(ceil(n * 0.5) - 1, n, 0.5 + xn * abs(xn) / 2) - Phi(yy * abs(yy))) < 2e-3
# B2：√2 W_{2n} = W_n+W_n'
X = rng.normal(size=20)
assert close((X[:10].sum() + X[10:].sum()) / sqrt(10) / sqrt(2), X.sum() / sqrt(20)) and (sqrt(2) - 1) ** 2 < 1
# B3：分散、リンデベルグの左辺
for k in range(2, 30):
    assert (1 - F(1, k * k)) + 2 * F(1, 2 * k * k) * k * k == 2 - F(1, k * k)
B2 = lambda n: 2 * n - float((1.0 / np.arange(1.0, n + 1) ** 2).sum())
for e in (0.1, 1.0):
    n = 10 ** 8 if e < 1 else 10 ** 6
    b2 = 2 * n - pi * pi / 6
    assert abs((n - floor(e * sqrt(b2))) / b2 - 0.5) < 2e-3
assert abs(B2(10 ** 6) / 10 ** 6 - 2) < 1e-5
# B4：Σ2^k ε_k/√A_n の分布（n=12 の全数）と一様分布
n = 12
vals = np.sort(np.array([sum(2 ** (k + 1) * (1 if b >> k & 1 else -1) for k in range(n)) for b in range(2 ** n)]))
u = vals / sqrt((4 ** (n + 1) - 4) / 3)
F_u = np.clip((u + sqrt(3)) / (2 * sqrt(3)), 0, 1)
assert np.abs(F_u - np.arange(1, 2 ** n + 1) / 2 ** n).max() < 1e-3 and close((2 * sqrt(3)) ** 2 / 12, 1)
for a in (0, 0.5, 2):
    for n in (5, 100):
        assert n ** (2 * a) / sum(k ** (2 * a) for k in range(1, n + 1)) <= 2 ** (2 * a + 1) / n
# B5
P = np.array([0.1, 0.2, 0.3, 0.4]); uu = np.sqrt(P)
C = np.diag(P) - np.outer(P, P)
assert np.allclose(C / np.outer(uu, uu), np.eye(4) - np.outer(uu, uu))
assert np.allclose(np.sort(np.linalg.eigvalsh(np.eye(4) - np.outer(uu, uu))), [0, 1, 1, 1])
assert F(sum((a - 25) ** 2 for a in (30, 20, 28, 22)), 25) == F(272, 100)
for _ in range(50):  # Q'-Q の書き換え
    N = rng.integers(1, 50, 4); E0 = N.sum() * P
    assert close(((N - E0) ** 2 / N).sum() - ((N - E0) ** 2 / E0).sum(), ((N - E0) ** 2 / E0 * (E0 / N - 1)).sum(), 1e-8)
# B6
for q in (0.0, 0.01, 0.4, 1.0):
    pj = [exp(-q) * q ** j / factorial(j) for j in range(1, 40)]
    tot = (1 - q) + exp(-q) - (1 - q) + sum(pj)
    ne = 1 - (1 - q) - pj[0]
    assert exp(-q) - (1 - q) >= 0 and close(tot, 1) and close(ne, q * (1 - exp(-q))) and ne <= q * q + 1e-15
c = conv([0.001] * 1000 + [0.002] * 1000)
assert round(4 * exp(-3), 3) == 0.199 and round(c[0] + c[1], 4) == 0.1989 and abs(c[0] + c[1] - 4 * exp(-3)) < 3e-4
assert close(1000 * 1e-6 + 1000 * 4e-6, 0.005) and round(2.7183 ** 3, 2) == 20.09
assert np.abs(c - po(3.0)).sum() / 2 <= 0.005
# B7
for n in (1, 3, 10, 40):
    lhs = sum(F(n - k) * F(n ** k, factorial(k)) for k in range(n + 1))
    assert lhs == F(n ** (n + 1), factorial(n))
stir = lambda n: exp(lgamma(n + 1) - 0.5 * log(2 * pi * n) - n * log(n) + n)
assert abs(stir(1000) - 1) < 1e-4 and close(quad(lambda s: s * exp(-s * s / 2) / sqrt(2 * pi), 0, 40), 1 / sqrt(2 * pi))

# ==== 演習 C ====
a = np.linspace(1e-6, 1, 10000)
assert np.all(1 - a <= -np.log(a) + 1e-15)
# C2：裾と切断モーメント、分散の和、(5) の計算
for cc in (1.5, 10):
    assert close(2 * quad(lambda s: s ** -3, cc, inf), cc ** -2) and close(2 * quad(lambda s: 1 / s, 1, cc), 2 * log(cc))
assert log(16) > exp(1)
for lg in (1e2, 1e4, 1e8):  # lg=log n。直接 n を作らずに計算する
    ll = log(lg)
    assert close((2 * (lg / 2 + log(ll))) / lg, (lg + 2 * log(ll)) / lg)
    for e in (0.1, 1):
        assert close(2 * (0.5 * ll - log(e)) / lg, (ll - 2 * log(e)) / lg)  # log(c'/(εb)) = (1/2)log log n - log ε
seq = [(lg + 2 * log(log(lg))) / lg for lg in (1e2, 1e4, 1e8)]
assert seq[0] > seq[1] > seq[2] > 1 and seq[2] - 1 < 1e-6 and log(1e8) / sqrt(1e8) < log(1e2) / sqrt(1e2) < 1
# C3：p'''、3次の評価、f(x)=min(|x|,1)（L=1）での確認
zz = sp.symbols("z", real=True); pz = sp.exp(-zz ** 2 / 2) / sp.sqrt(2 * sp.pi)
assert sp.simplify(sp.diff(pz, zz, 3) - (3 * zz - zz ** 3) * pz) == 0
assert sp.integrate(3 * zz ** 2 * pz + zz ** 4 * pz, (zz, -sp.oo, sp.oo)) == 6
gz = np.linspace(-9, 9, 18001); dz = gz[1] - gz[0]; pg = np.exp(-gz ** 2 / 2) / sqrt(2 * pi)
f0 = lambda s: np.minimum(np.abs(s), 1)
for eta in (0.1, 0.5, 2):
    xs = np.linspace(-3, 3, 121)
    f1 = np.array([(f0(s + eta * gz) * pg).sum() * dz for s in xs])
    f3 = np.array([-(f0(s + eta * gz) * (3 * gz - gz ** 3) * pg).sum() * dz / eta ** 3 for s in xs])
    assert np.abs(f1 - f0(xs)).max() <= eta and np.abs(f3).max() <= 6 / eta ** 2
for n in (1, 16, 256):  # (4)：硬貨（ρ=1）
    k = np.arange(n + 1)
    lhs = abs((stats.binom.pmf(k, n, 0.5) * f0((2 * k - n) / sqrt(n))).sum() - (f0(gz) * pg).sum() * dz)
    assert lhs <= 5 * n ** (-1 / 6)
r, L = 1.7, 0.8
eta = r ** (1 / 3)
assert close(2 * L * eta + 3 * L * r / eta ** 2, 5 * L * r ** (1 / 3))
# C4：指数分布（率θ）で U_n=√n(θ̂-θ0)(J_n-R_n)、|R_n| の上界。(4) の極限
for _ in range(50):
    X = rng.exponential(1 / 2.0, 200); n, th0, th = 200, 2.0, 1 / X.mean()
    U = (1 / th0 - X).sum() / sqrt(n); J = 1 / th0 ** 2
    R = J - U / (sqrt(n) * (th - th0))
    H = 2 / min(th, th0) ** 3  # ℓ'''=2/θ^3 の間での上限
    assert abs(R) <= abs(th - th0) / 2 * H + 1e-9
assert all(abs((1 - s / (1e6 * 3)) ** 1e6 - exp(-s / 3)) < 1e-5 for s in (0.5, 3, 10))
# C5：Bin(1,p)、指数の評価と一様収束、(4) の符号の例、(5)
sig = sqrt(0.3 * 0.7)
tt = np.linspace(-pi, pi, 200001)
ph = np.abs(0.7 + 0.3 * np.exp(1j * tt))
assert np.all(ph[np.abs(tt) <= 1] <= np.exp(-sig ** 2 * tt[np.abs(tt) <= 1] ** 2 / 4) + 1e-15) and ph[np.abs(tt) >= 1].max() < 1
er = []
for n in (10, 100, 1000):
    k = np.arange(n + 1); xk = (k - 0.3 * n) / (sig * sqrt(n))
    er.append(np.abs(sqrt(n) * stats.binom.pmf(k, n, 0.3) - np.exp(-xk ** 2 / 2) / (sig * sqrt(2 * pi))).max())
assert er[0] > er[1] > er[2] and er[2] < 0.02
# 図8.4 右の標準誤差（割合は sim_ch08.py の出力）
assert max(sqrt(q * (1 - q) / 400000) for q in (0.869, 0.925, 0.943)) <= 0.0006
n = 1000
FF = stats.binom.cdf(np.arange(n + 1), n, 0.3); xk = (np.arange(n + 1) - 300) / (sig * sqrt(n)); PP = np.array([Phi(s) for s in xk])
De = max(np.abs(FF - PP).max(), np.abs(np.concatenate([[0], FF[:-1]]) - PP).max())
assert sqrt(n) * De >= 0.99 / (2 * sig * sqrt(2 * pi))
assert close(sqrt(400) * comb(400, 200) / 2 ** 400, 2 / sqrt(2 * pi), 2e-3)  # ±1 では値が2倍

# ==== 演習 D ====
for n in (10, 57):  # ±1 の差：S_n=ε_{n+1}-ε_1、s^2=2+2(-1)=0
    e = 2 * rng.integers(0, 2, n + 1) - 1
    assert (e[1:] - e[:-1]).sum() == e[-1] - e[0]
assert 2 + 2 * (-1) == 0 and 3 * (F(1, 4) + F(9, 4)) / 2 == F(15, 4)
aa = 0.5
assert close(1 + aa ** 2 + 2 * aa, (1 + aa) ** 2)
# (5)：X_j=aX_{j-1}+ζ_j。(1-a)S_n=Σζ_j+a(X_0-X_n) と、分散の級数 = v/(1-a)^2
for aa in (0.5, -0.8):
    ze = rng.normal(size=60); X = [rng.normal()]
    for s in ze:
        X.append(aa * X[-1] + s)
    assert close((1 - aa) * sum(X[1:]), ze.sum() + aa * (X[0] - X[-1]), 1e-9)
    assert close((1 + 2 * sum(aa ** h for h in range(1, 400))) / (1 - aa ** 2), 1 / (1 - aa) ** 2)
    G = [[aa ** abs(i - j) / (1 - aa ** 2) for j in range(1000)] for i in range(1000)]  # Var(S_n)/n
    assert abs(np.sum(G) / 1000 - 1 / (1 - aa) ** 2) < 0.02 / (1 - aa) ** 2
for n in (10 ** 4, 10 ** 8, 10 ** 12):  # ブロックの割り方
    l = floor(n ** 0.25); r = n // (l + 3)
    assert r * l / n > 1 - 4 / l and l / sqrt(n) <= n ** -0.25 * (1 + 1e-9) and r * 9 / n <= 9 / l

print("check_ch08: all assertions passed")
