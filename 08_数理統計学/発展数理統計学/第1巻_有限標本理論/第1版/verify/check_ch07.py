"""第7章の本文と解答の数値・恒等式を確かめる（乱数は演習C2の一部で固定シードのものだけ）。不一致なら非0で終了する。"""
import itertools
import math
from fractions import Fraction as Fr

import numpy as np
from scipy import integrate, special, stats


def close(a, b, tol=1e-8):
    assert abs(a - b) <= tol * max(1.0, abs(b)), (a, b)


# 幅1の一様分布：中点 M のリスク 1/{2(n+1)(n+2)}。R の密度 n(n-1) r^{n-2}(1-r)
for n in (2, 3, 5, 12):
    risk = integrate.quad(lambda r: n * (n - 1) * r ** (n - 2) * (1 - r) * (1 - r) ** 2 / 12, 0, 1)[0]
    close(risk, 1 / (2 * (n + 1) * (n + 2)))
    second = integrate.quad(lambda u: u ** 2 * stats.beta.pdf(u, 2, n - 1), 0, 1)[0]
    close(second, 6 / ((n + 1) * (n + 2)))
assert Fr(1, 2 * 2 * 3) == Fr(1, 12) and Fr(1, 2 * 3 * 4) == Fr(1, 24)
for n in range(3, 30):
    assert Fr(1, 2 * (n + 1) * (n + 2)) < Fr(1, 12 * n)
# n=1 の不偏推定量 X - sin(2πX)/π は θ=0 で分散が小さい
v = integrate.quad(lambda x: (x - math.sin(2 * math.pi * x) / math.pi) ** 2, -0.5, 0.5)[0]
close(v, 1 / 12 - 1 / (2 * math.pi ** 2))
assert v < 1 / 12

# 指数分布の位置族（演習A1）：x_(1) - 1/n を式(ピットマン)の数値積分と照合
x = np.array([1.3, 0.7, 2.1, 0.9])
n = len(x)
num = integrate.quad(lambda th: th * math.exp(n * (th - x.min())), -np.inf, x.min())[0]
den = integrate.quad(lambda th: math.exp(n * (th - x.min())), -np.inf, x.min())[0]
close(num / den, x.min() - 1 / n)

# 整数の位置族（演習A2）：全列挙
for n in range(1, 8):
    risk = Fr(0)
    for xs in itertools.product((0, 1), repeat=n):
        ths = [th for th in range(-3, 4) if all(xi - th in (0, 1) for xi in xs)]
        d = Fr(sum(ths), len(ths))
        risk += Fr(1, 2 ** n) * d ** 2
    assert risk == Fr(1, 2 ** (n + 1))

# 正規分布：ピットマン推定量は標本平均
x = np.array([0.4, -1.2, 2.0])
f = lambda th: math.exp(-0.5 * float(np.sum((x - th) ** 2)))
close(integrate.quad(lambda t: t * f(t), -30, 30)[0] / integrate.quad(f, -30, 30)[0], x.mean())

# 分散分析の例（演習A3）
g = [np.array(a, float) for a in ((4, 5, 6), (6, 7, 8), (5, 9, 7))]
allx = np.concatenate(g)
ssb = sum(len(a) * (a.mean() - allx.mean()) ** 2 for a in g)
ssw = sum(np.sum((a - a.mean()) ** 2) for a in g)
close(ssb, 8), close(ssw, 12), close((ssb / 2) / (ssw / 6), 2.0)
close(round(stats.f.ppf(0.95, 2, 6), 2), 5.14)

# 例題：t = 2.0 と付表の値
close(math.sqrt(9) * 1.2 / 1.8, 2.0)
close(round(stats.t.ppf(0.95, 8), 3), 1.860), close(round(stats.t.ppf(0.975, 8), 3), 2.306)

# 演習B1：E(Th-1)^2 は h=1/(n+1) で最小値 1/(n+1)
for n in (1, 4, 9):
    h = np.linspace(0, 1, 100001)
    val = n * (n + 1) * h ** 2 - 2 * n * h + 1
    close(h[val.argmin()], 1 / (n + 1), 1e-4), close(val.min(), 1 / (n + 1), 1e-6)


# 非心t：積分表示（Q = Z/sqrt(V)、sqrt(m)Q が非心t）と単調尤度比
def H(a, m):
    return integrate.quad(lambda u: u ** m * math.exp(-u * u / 2 + a * u), 0, np.inf)[0]


for m in (1, 3, 10):
    C = 1 / (math.sqrt(2 * math.pi) * 2 ** (m / 2) * special.gamma(m / 2))
    for zeta in (-1.5, 0.0, 2.0):
        for t in (-2.0, -0.3, 0.5, 1.7):
            z = t / math.sqrt(1 + t * t)
            mine = 2 * C * math.exp(-zeta ** 2 / 2) * (1 + t * t) ** (-(m + 1) / 2) * H(zeta * z, m)
            ref = math.sqrt(m) * stats.nct.pdf(math.sqrt(m) * t, m, zeta) if zeta else \
                math.sqrt(m) * stats.t.pdf(math.sqrt(m) * t, m)
            close(mine, ref, 1e-6)
    zs = np.linspace(-0.99, 0.99, 100)
    for a, b in ((-3, -1), (-1, 2), (0.5, 4)):
        ratio = np.array([H(b * z, m) / H(a * z, m) for z in zs])
        assert np.all(np.diff(ratio) > 0)


# 非心F：級数表示（Q = |Y1|^2/W^2、(m/q)Q が非心F）と単調尤度比
def f_ncf(t, q, m, lam, J=200):
    z = t / (1 + t)
    j = np.arange(J)
    logc = -special.gammaln(j + 1) - special.betaln(q / 2 + j, m / 2)
    logterm = logc + j * math.log(lam * z / 2) if lam > 0 else np.where(j == 0, logc, -np.inf)
    return t ** (q / 2 - 1) * (1 + t) ** (-(q + m) / 2) * math.exp(-lam / 2) * math.exp(special.logsumexp(logterm))


for q, m in ((1, 4), (2, 10), (5, 3)):
    for lam in (0.0, 1.5, 6.0):
        for t in (0.05, 0.4, 2.0):
            scale = m / q
            ref = stats.ncf.pdf(scale * t, q, m, lam) if lam else stats.f.pdf(scale * t, q, m)
            close(f_ncf(t, q, m, lam), scale * ref, 1e-6)
    ts = np.linspace(0.01, 20, 200)
    for a, b in ((0, 1), (1, 3), (2, 8)):
        assert np.all(np.diff([f_ncf(t, q, m, b) / f_ncf(t, q, m, a) for t in ts]) > 0)

# 向きを知る両側t検定と F 検定（q=2, m=10, λ=6, α=0.05）
p_t = stats.ncf.sf(stats.f.ppf(0.95, 1, 10), 1, 10, 6)
p_F = stats.ncf.sf(stats.f.ppf(0.95, 2, 10), 2, 10, 6)
print(f"power: t_v {p_t:.4f}, F {p_F:.4f}")
assert round(p_t, 2) == 0.60 and round(p_F, 2) == 0.45

# 演習C1：密度の比の級数（λ=|θ|^2、自由度2）
for lam in (0.5, 4.0):
    for v in (0.3, 2.0, 9.0):
        series = math.exp(-lam / 2) * sum((lam * v / 4) ** j / math.factorial(j) ** 2 for j in range(60))
        close(series, stats.ncx2.pdf(v, 2, lam) / stats.chi2.pdf(v, 2), 1e-6)

# GL_p の反例：Δ≥Δ0 で第1成分の検定の検出力は α より大きい
c = stats.f.ppf(0.95, 1, 1)
for d0 in (1.01, 2, 10):
    assert stats.f.sf(c / d0, 1, 1) > 0.05
close(stats.f.sf(c, 1, 1), 0.05)

# 演習C2：|θ| = L-1（端の場合）で J が [-L, L] に含まれ、事後平均が中点 M になる
rng_c2 = np.random.default_rng(7)
for n in (1, 2, 6):
    for L in (2, 10):
        for th in (-(L - 1), L - 1):
            for _ in range(20):
                x = rng_c2.uniform(th - 0.5, th + 0.5, n)
                assert -L <= x.max() - 0.5 and x.min() + 0.5 <= L
                # 事前 U(-L, L) の下の事後平均を、尤度の格子積分で求める
                h = 2 * L / 400000
                grid = -L + h * (np.arange(400000) + 0.5)
                like = (grid >= x.max() - 0.5) & (grid <= x.min() + 0.5)
                close(grid[like].mean(), (x.min() + x.max()) / 2, 1e-4)

print("check_ch07: all passed")
