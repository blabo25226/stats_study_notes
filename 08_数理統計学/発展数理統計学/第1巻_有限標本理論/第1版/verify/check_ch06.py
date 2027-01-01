"""第6章の本文と解答の数値・恒等式の検算。不一致があれば assert で非0終了する。乱数は使わない。"""
import math
from fractions import Fraction as F

import numpy as np
from scipy import integrate, stats

n_ok = 0


def ok(cond, label):
    global n_ok
    assert cond, label
    n_ok += 1


def close(a, b, label, tol=1e-7):
    ok(abs(a - b) <= tol * max(1.0, abs(b)), f"{label}: {a} != {b}")


# 二項分布：eq:06-binrisk を全数え上げと照合、定数リスク
def bin_risk(n, a, b, th):
    return sum(math.comb(n, x) * th**x * (1 - th) ** (n - x) * (F(x + a) / (n + a + b) - th) ** 2
               for x in range(n + 1))


for n, a, b in [(5, F(1), F(2)), (7, F(1, 2), F(3))]:
    for th in [F(0), F(1, 7), F(1, 2), F(1)]:
        rhs = (n * th * (1 - th) + (a - (a + b) * th) ** 2) / (n + a + b) ** 2
        ok(bin_risk(n, a, b, th) == rhs, "binrisk formula")
for th in [F(0), F(1, 10), F(1, 3), F(1, 2), F(9, 10), F(1)]:
    ok(bin_risk(25, F(5, 2), F(5, 2), th) == F(1, 144), "A3 constant risk")
# A3 の範囲
edge = 0.5 - math.sqrt(11) / 12
close(edge * (1 - edge) / 25, 1 / 144, "A3 edge")
ok(round(edge, 3) == 0.224 and round(1 - edge, 3) == 0.776, "A3 numbers")

# A2
for th in [F(1, 4), F(3, 4)]:
    ok((1 - th) * (F(3, 8) - th) ** 2 + th * (F(5, 8) - th) ** 2 == F(3, 64), "A2 risk")
ok(F(3, 4) * F(3, 4) + F(1, 4) * F(1, 4) == F(5, 8), "A2 posterior mean")

# U(0,θ)、θ∈{1,2}
for c, want in [(0, F(5, 2)), (2, F(1, 2))]:
    ok(F(1, 2) * 1 + F(1, 2) * (c - 2) ** 2 == want, "cex unif")
# リスク集合：境界とベイズ解
for w in np.linspace(0, 1, 11):
    c = 2 / (1 + w)
    cs = np.linspace(0, 3, 30001)
    vals = w * (cs - 1) ** 2 + (1 - w) * 0.5 * (cs - 2) ** 2
    close(cs[np.argmin(vals)], c, "riskset bayes", 2e-4)
    close((c - 1) + math.sqrt(2 * 0.5 * (2 - c) ** 2), 1.0, "boundary")
close((4 / 3 - 1) ** 2, 1 / 9, "w=1/2 R1")
close(0.5 * (2 - 4 / 3) ** 2, 2 / 9, "w=1/2 R2")

# 不均一な (H3) の反例以外の有限問題 B4
pts = [(0, 4), (1, 1), (4, 0), (3, 3)]
for w, winners in [(F(3, 4), {0, 1}), (F(1, 4), {1, 2}), (F(1, 2), {1})]:
    v = [w * p[0] + (1 - w) * p[1] for p in pts]
    ok({i for i, x in enumerate(v) if x == min(v)} == winners, "B4 weights")

# 正規事前分布のベイズリスク p τ²/(1+τ²)
for tau in [0.5, 2.0]:
    k = tau**2 / (1 + tau**2)
    # E(kX-θ)^2 を θ について平均
    close(k**2 + (1 - k) ** 2 * tau**2, tau**2 / (1 + tau**2), "normal bayes risk")

# B2 と C4
for beta in [0.3, 1.0, 10.0]:
    k = beta / (1 + beta)
    close(k**2 + (1 - k) ** 2 * beta, k, "B2 bayes risk")
for m in [1, 4, 9]:
    cs = F(1, m + 1)
    f = lambda c: m * c**2 + (m * c - 1) ** 2
    ok(f(cs) == F(1, m + 1) and f(cs + F(1, 100)) > f(cs) and f(cs - F(1, 100)) > f(cs), "C4 optimum")

# 分散推定
for n in [2, 5, 20]:
    risk = lambda c: c**2 * (n**2 - 1) - 2 * c * (n - 1) + 1
    ok(risk(F(1, n - 1)) == F(2, n - 1) and risk(F(1, n + 1)) == F(2, n + 1), "var risks")
    # カイ二乗の積率から直接
    ok(all(risk(c) == c**2 * (2 * (n - 1) + (n - 1) ** 2) - 2 * c * (n - 1) + 1 for c in [F(1, 3), F(1, n)]), "var formula")


# E|X|^{-2} のポアソン混合と非心カイ二乗の数値積分
def inv_series(p, lam, K=400):
    if lam == 0:
        return 1 / (p - 2)
    k = np.arange(K)
    return float(np.sum(stats.poisson.pmf(k, lam / 2) / (p - 2 + 2 * k)))


for p in [3, 4, 5, 10]:
    for lam in [0.0, 1.0, 4.0, 16.0]:
        pdf = (lambda w: stats.chi2.pdf(w, p)) if lam == 0 else (lambda w: stats.ncx2.pdf(w, p, lam))
        v = sum(integrate.quad(lambda w: pdf(w) / w, lo, hi, limit=200)[0]
                for lo, hi in [(0, 1), (1, 30), (30, np.inf)])
        close(inv_series(p, lam), v, f"series p={p} lam={lam}", 1e-6)
        ok(inv_series(p, lam) >= 1 / (p - 2 + lam) - 1e-12, "jensen")
close(5 - (6 * 1 - 1) / 3, 10 / 3, "A4 c=1")
close(5 - (6 * 3 - 9) / 3, 2, "A4 c=3")
close(5 - (6 * 6 - 36) / 3, 5, "A4 c=6")


# (X1, W=残りの2乗和) の2次元積分
_zn, _zw = np.polynomial.legendre.leggauss(1200)


def expect(f, p, t):
    """W = s^2 と置換した2次元ガウス求積（f は配列を受け取る）。"""
    z, wz = 9 * _zn, 9 * _zw * stats.norm.pdf(9 * _zn)
    s = 5 * (_zn + 1)
    ws = 5 * _zw * 2 * s * stats.chi2.pdf(s * s, p - 1)
    x, w = np.meshgrid(t + z, s * s, indexing="ij")
    return float(wz @ f(x, w) @ ws)


# 座標ごとのリスク（命題の中の恒等式と、第1座標が悪くなること）
for p, t in [(5, 4.0), (10, 6.0)]:
    c = p - 2
    direct = expect(lambda x, w: ((1 - c / (x * x + w)) * x - t) ** 2, p, t)
    e_inv = inv_series(p, t * t)
    e_x = expect(lambda x, w: x * x / (x * x + w) ** 2, p, t)
    close(direct, 1 - 2 * c * e_inv + (4 * c + c * c) * e_x, "R1 identity", 1e-6)
    ok(direct > 1, f"R1>1 p={p} t={t}: {direct}")
    total = p - c**2 * e_inv
    ok(total < p and (total - direct) / (p - 1) < 1, "other coords")
# 漸近式
for p in [5, 10]:
    t = 40.0
    c = p - 2
    total = p - c**2 * inv_series(p, t * t, 3000)
    close((p - total) * t * t, c**2, "total asymptotic", 0.02)
    direct = expect(lambda x, w: ((1 - c / (x * x + w)) * x - t) ** 2, p, t)
    close((direct - 1) * t * t, p * (p - 2), "R1 asymptotic", 0.05)


# 正部分版の優越（p=3, 5）
for p in [3, 5]:
    for t in [0.0, 1.0, 3.0]:
        c = p - 2
        diff = expect(lambda x, w: np.where(x * x + w < c,
                                            (1 - c / (x * x + w)) ** 2 * (x * x + w)
                                            - 2 * (1 - c / (x * x + w)) * t * x, 0.0), p, t)
        ok(diff > 0, f"positive part p={p} t={t}: {diff}")

# 軟しきい値の不偏リスク推定（1座標）
for th, lam in [(0.0, 1.0), (1.5, 0.7)]:
    soft = lambda x: math.copysign(max(abs(x) - lam, 0), x)
    q = lambda f: integrate.quad(lambda x: f(x) * stats.norm.pdf(x - th), th - 10, th + 10,
                                 points=[-lam, lam], limit=200)[0]
    close(q(lambda x: (soft(x) - th) ** 2),
          q(lambda x: 1 + min(x * x, lam**2) - 2 * (abs(x) < lam)), "SURE soft", 1e-6)

# p=1 のブライス：比が 0 に行き、p=2 の同じ事前分布では行かない
ratio1 = [(1 / (1 + j * j)) / (math.erf(1 / (j * math.sqrt(2)))) for j in [10, 100, 1000]]
ok(ratio1[0] > ratio1[1] > ratio1[2] and ratio1[2] < 2e-3, "blyth p=1")
ratio2 = [(2 / (1 + j * j)) / (1 - math.exp(-1 / (2 * j * j))) for j in [10, 100, 1000]]
ok(abs(ratio2[2] - 4) < 1e-3, "blyth p=2 does not vanish")

# reidai:06-coord の数値（p=10, t=6）と、一様事前分布のベイズリスク
r1 = expect(lambda x, w: ((1 - 8 / (x * x + w)) * x - 6) ** 2, 10, 6.0)
total = 10 - 64 * inv_series(10, 36.0)
ok((round(r1, 2), round((total - r1) / 9, 3), round(total, 2), round(1 + 80 / 36, 2)) == (2.41, 0.675, 8.49, 3.22), "coord example")

# (H2) がない例：定数リスクの推定量の最悪値は X/n の最悪値 1/(4n) より小さい
for n in [1, 5, 25, 1000]:
    ok(1 / (4 * (1 + math.sqrt(n)) ** 2) < 1 / (4 * n), "minimax gap")

# 演習 06-D1：不偏推定の被積分関数の恒等式（全部の有理数演算）と、等分散の c*
for s2, x, c in [([1, 1, 1, 1, F(3, 2)], [1, -2, 3, F(1, 2), 2], F(7, 10)),
                 ([F(1, 3), 2, 5], [2, 1, -1], F(-3, 2))]:
    S = sum(F(v) ** 2 / s for v, s in zip(x, s2))
    w = [F(v) ** 2 / s / S for v, s in zip(x, s2)]
    lhs = sum((c * v / S) ** 2 + 2 * s * (-c / S + 2 * c * F(v) ** 2 / (s * S**2)) for v, s in zip(x, s2))
    ok(lhs == c / S * ((c + 4) * sum(s * wi for s, wi in zip(s2, w)) - 2 * sum(s2)), "D1 identity")
    T = sum(F(v) ** 2 / s**2 for v, s in zip(x, s2))
    lhs2 = sum((c * v / (s * T)) ** 2 + 2 * s * (-c / (s * T) + 2 * c * F(v) ** 2 / (s**3 * T**2))
               for v, s in zip(x, s2))
    ok(lhs2 == -(2 * c * (len(s2) - 2) - c**2) / T, "D1 second form identity")
for p in [3, 5, 10]:
    ok(F(2 * p * 4, 4) - 4 == 2 * (p - 2), "D1 c* equal variances")

# 図 06-riskset：R1>1 の下の境界は定数 c=1+sqrt(R1)
for r in [1.0, 1.2, 1.3]:
    cs = np.linspace(1 - math.sqrt(r), 1 + math.sqrt(r), 2)
    close(min(0.5 * (c - 2) ** 2 for c in cs), 0.5 * (math.sqrt(r) - 1) ** 2, "riskset right boundary")
close(1 + math.sqrt(1.3), 2.140175, "riskset c max", 1e-6)

# reidai:06-data
_y = np.array([3, -1, 2, 0, 1.0]); _m = np.ones(5); _r = _y - _m
ok(float(_r @ _r) == 10 and np.allclose(_m + (1 - 3 / (_r @ _r)) * _r, [2.4, -0.4, 1.7, 0.3, 1.0]), "data example")

# 演習 6.3 の境界（根号の式と丸めた値の向き）
for _th in [(6 - math.sqrt(11)) / 12, (6 + math.sqrt(11)) / 12]:
    close(_th * (1 - _th) / 25, 1 / 144, "enshu 6.3 boundary", 1e-12)
ok(0.2237 * (1 - 0.2237) / 25 > 1 / 144, "enshu 6.3: 0.224 is only approximate")

print(f"check_ch06: {n_ok} 件すべて一致")
