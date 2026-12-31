"""ST1 第1章の本文・解答の数値、有限の反例、恒等式を確かめる。不一致なら非0で終わる。

連続分布の積分は、台形則や閉じた式との数値比較で確かめる。測度論の証明そのものは、この検算の対象ではない。
乱数は使わない。
"""
import math
import sys
from fractions import Fraction as F

FAIL = []


def check(cond, name):
    if not cond:
        FAIL.append(name)
    print(("ok   " if cond else "NG   ") + name)


def close(a, b, tol=1e-9):
    return abs(a - b) <= tol * max(1.0, abs(a), abs(b))


def integrate(f, a, b, n=200000):
    """中点則。"""
    h = (b - a) / n
    return sum(f(a + (i + 0.5) * h) for i in range(n)) * h


def Phi(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def phi(x, m=0.0):
    return math.exp(-(x - m) ** 2 / 2) / math.sqrt(2 * math.pi)


def disc(p, q):
    """有限分布の TV, H^2, rho, KL。"""
    tv = sum(abs(a - b) for a, b in zip(p, q)) / 2
    rho = sum(math.sqrt(a * b) for a, b in zip(p, q))
    h2 = sum((math.sqrt(a) - math.sqrt(b)) ** 2 for a, b in zip(p, q))
    kl = 0.0
    for a, b in zip(p, q):
        if a > 0:
            kl = math.inf if b == 0 else kl + a * math.log(a / b)
    return tv, h2, rho, kl


# 定理 1.9（距離の不等式）を、3点分布の格子の上で確かめる
grid = [(i / 10, j / 10, 1 - i / 10 - j / 10) for i in range(11) for j in range(11 - i)]
grid = [tuple(max(0.0, v) if abs(v) > 1e-12 else 0.0 for v in g) for g in grid]
ok = True
for p in grid:
    for q in grid:
        tv, h2, rho, kl = disc(p, q)
        ok &= h2 / 2 <= tv + 1e-12
        ok &= tv <= math.sqrt(max(0, 1 - rho ** 2)) + 1e-7
        ok &= rho >= math.exp(-kl / 2) - 1e-12
        ok &= h2 <= 2 * (1 - math.exp(-kl / 2)) + 1e-12
        ok &= tv ** 2 <= kl / 2 + 1e-12
check(ok, "定理1.9 の (a)(b)(c)、3点分布の全組")

# 不等式 (1.1)
check(all(3 * (t - 1) ** 2 <= (2 * t + 4) * (t * math.log(t) - t + 1) + 1e-12
          for t in [i / 100 for i in range(1, 3000)]), "式(1.1)")
check(3 * 1 <= 4, "式(1.1) の t=0")

# 等号の例と定数の鋭さ
def unif(a, b):
    """U(a,b) の密度。"""
    return lambda x: 1 / (b - a) if a < x < b else 0.0


def dist_num(p, q, lo, hi, n=200000):
    """密度から数値積分で TV, H^2, rho。区間の端が小区間の境に来るように lo, hi, n を選ぶ。"""
    tv = integrate(lambda x: abs(p(x) - q(x)), lo, hi, n) / 2
    h2 = integrate(lambda x: (math.sqrt(p(x)) - math.sqrt(q(x))) ** 2, lo, hi, n)
    rho = integrate(lambda x: math.sqrt(p(x) * q(x)), lo, hi, n)
    return tv, h2, rho


for eps in [0.1, 0.5]:
    tv, h2, rho = dist_num(unif(0, 1), unif(eps, 1 + eps), 0, 2)
    check(close(tv, eps, 1e-8) and close(rho, 1 - eps, 1e-8) and close(h2, 2 * eps, 1e-8), f"一様のずれ eps={eps}")

# 一様位置族 U(θ,θ+1) の H^2=2h と、図1.3の一様分布の7点
for h, g in [(0.01, 0.02), (0.02, 0.04), (0.05, 0.1), (0.1, 0.2), (0.2, 0.4), (0.5, 1.0), (1.0, 2.0)]:
    h2 = dist_num(unif(0, 1), unif(h, 1 + h), 0, 2)[1]
    check(close(h2, 2 * h, 1e-8) and close(h2, g, 1e-8), f"一様位置族の図の座標 h={h}")
for a in [0.1, 0.6]:
    tv, h2, rho, kl = disc(((1 + a) / 2, (1 - a) / 2), ((1 - a) / 2, (1 + a) / 2))
    check(close(tv, a) and close(rho, math.sqrt(1 - a * a)) and close(tv, math.sqrt(h2 * (1 - h2 / 4))),
          f"ベルヌーイの上の等号 a={a}")
    check(close(kl, a * math.log((1 + a) / (1 - a))), f"そのときの K a={a}")
a = 1e-3
check(abs(a * math.log((1 + a) / (1 - a)) / a ** 2 - 2) < 1e-5, "K/TV^2 -> 2")

# 警告の箱：U(0,1) と U(0,1/2)
tv, h2, rho = dist_num(unif(0, 1), unif(0, 0.5), 0, 1)
check(close(tv, 0.5, 1e-8) and close(h2, 2 - math.sqrt(2), 1e-8), "U(0,1), U(0,1/2) の TV, H^2")

# (H1)を外す：P=2δ0, Q=δ0
h2 = (math.sqrt(2) - 1) ** 2
check(close(h2, 3 - 2 * math.sqrt(2)) and math.sqrt(h2 * (1 - h2 / 4)) < 0.41 < 1, "全質量を外した反例")

# 例題1.1
h = 1.0
rho_num = integrate(lambda x: math.sqrt(phi(x) * phi(x, h)), -12, 13)
check(close(rho_num, math.exp(-h * h / 8), 1e-7), "正規の rho")
check(abs(2 * Phi(0.5) - 1 - 0.383) < 5e-4, "例題 TV=0.383")
check(abs(2 * (1 - math.exp(-1 / 8)) - 0.235) < 5e-4, "例題 H^2=0.235")
check(abs((1 - 0.125 + 0.0078 - 0.0003) - math.exp(-0.125)) < 1e-4, "例題 e^{-1/8} の級数")
check(abs(math.sqrt(1 - 0.8825 ** 2) - 0.470) < 5e-4, "例題 上限 0.470")
check(abs(0.8825 ** 2 - math.exp(-0.25)) < 5e-4 and 0.8825 >= 0.779, "例題 (b) rho >= e^{-K/2}")
check(0.235 <= 2 * (1 - 0.779) <= 0.5 and abs(2 * (1 - 0.779) - 0.442) < 1e-9, "例題 (b) H^2 <= 2(1-e^{-K/2}) <= K")

# ラプラスの rho と H^2
for h in [0.01, 0.3, 1.0]:
    num = integrate(lambda x: 0.5 * math.exp(-(abs(x) + abs(x - h)) / 2), -40, 41)
    check(close(num, (1 + h / 2) * math.exp(-h / 2), 1e-7), f"ラプラスの rho h={h}")
h = 1e-3
check(abs(2 * (1 - (1 + h / 2) * math.exp(-h / 2)) / h ** 2 - 0.25) < 1e-3, "ラプラス H^2/h^2 -> 1/4")

# 図1.3 の座標
tex = [(0.01, 2.49998e-05, 2.49168e-05), (0.02, 9.99975e-05, 9.93362e-05), (0.05, 0.000624902, 0.000614749),
       (0.1, 0.00249844, 0.00241797), (0.2, 0.00997504, 0.00935766), (0.5, 0.0615328, 0.0529980),
       (1.0, 0.235006, 0.180408)]
for h, gn, gl in tex:
    n_ = -2 * math.expm1(-h * h / 8)
    l_ = 2 * (1 - (1 + h / 2) * math.exp(-h / 2))
    check(abs(n_ / gn - 1) < 2e-4 and abs(l_ / gl - 1) < 2e-4, f"図の座標 h={h}: {n_:.6g}, {l_:.6g}")

# 正規位置族の I=1、ベルヌーイの 4|s'|^2 = I
for t in [0.2, 0.5, 0.7]:
    check(close(4 * (1 / (4 * (1 - t)) + 1 / (4 * t)), 1 / (t * (1 - t))), f"ベルヌーイ I theta={t}")

# テンソル化（有限分布）と、独立性を外した反例
p, q = (0.5, 0.5), (0.1, 0.9)
pp = [a * b for a in p for b in p]
qq = [a * b for a in q for b in q]
check(close(disc(pp, qq)[2], disc(p, q)[2] ** 2) and close(disc(pp, qq)[3], 2 * disc(p, q)[3]), "テンソル化")
diag_p, diag_q = (0.5, 0, 0, 0.5), (0.1, 0, 0, 0.9)
check(close(disc(diag_p, diag_q)[2], disc(p, q)[2]) and not close(disc(diag_p, diag_q)[2], disc(p, q)[2] ** 2),
      "完全な従属では rho が2乗にならない")

# 指数の反例（定理1.5）
for x in [0.3, 1.0, 2.5]:
    M = max(t * math.exp(-t * x) for t in [i / 1000 for i in range(1, 20000)])
    check(abs(M - 1 / (math.e * x)) < 1e-5 and 1 + 1 / (math.e * x) > M, f"指数の版の反例 x={x}")

# ポアソンの支配測度の取り替え
for t in [0.5, 3.0]:
    for x in range(6):
        p_ = math.exp(-t) * t ** x / math.factorial(x)
        q_ = math.exp(1 - t) * t ** x
        check(close(q_, math.e * math.factorial(x) * p_), f"ポアソン c(x) t={t} x={x}")

# 演習 A1
n, n0, s = 10, 4, 12.0


def ll(pi, b):
    return n0 * math.log(pi) + (n - n0) * math.log(1 - pi) + (n - n0) * math.log(b) - b * s


best = max((ll(i / 100, j / 100), i / 100, j / 100) for i in range(1, 100) for j in range(1, 200))
check(close(best[1], 0.4) and close(best[2], 0.5), "A1 の最尤推定値")

# 演習 A2 (3): 平均と分散
for a, b in [(-1.0, 2.0), (0.5, 0.5)]:
    mean, var = (a + b) / 2, 1 + (b - a) ** 2 / 4
    check(close(mean - math.sqrt(var - 1), a) and close(mean + math.sqrt(var - 1), b), "A2 の復元")

# 演習 A3
tv, h2, rho, kl = disc((0.5, 0.5), (0.2, 0.8))
check(close(tv, 0.3) and abs(rho - 0.9487) < 5e-5 and abs(h2 - 0.1026) < 5e-5, "A3 TV, rho, H^2")
check(close(rho, 3 * math.sqrt(0.1)) and abs(kl - 0.2231) < 5e-5 and close(kl, math.log(1.25)), "A3 K")
check(abs(math.log10(1.25) - 0.0969) < 5e-5 and abs(2.3026 * 0.0969 - 0.2231) < 5e-5, "A3 付表の値の計算")

# 演習 D1 の判定基準: b=β（定数）の極限の式は N(x0+θβT,σ²T) と N(x0,σ²T) の密度比
for x0, th, be, sg, T, x in [(0.7, 1.2, -2.0, 0.5, 3.0, 1.9), (-1.0, 0.4, 1.5, 2.0, 0.5, -0.3)]:
    sd = sg * math.sqrt(T)
    lr = math.exp(th * be * (x - x0) / sg ** 2 - th ** 2 * be ** 2 * T / (2 * sg ** 2))
    check(close(lr, phi((x - x0 - th * be * T) / sd) / phi((x - x0) / sd)), f"D1 定数ドリフトの密度比 x0={x0}")
check(abs(math.sqrt(1 - rho ** 2) - 0.3162) < 5e-5, "A3 上限")
check(abs(math.exp(-kl / 2) - 0.8944) < 5e-5 and abs(2 * (1 - math.sqrt(0.8)) - 0.2111) < 5e-5, "A3 (b)")
check(tv ** 2 <= kl / 2 and abs(kl / 2 - 0.1116) < 5e-5, "A3 (c)")

# 演習 B1: 尤度方程式の根が1つ
d, m, n, s = 1.0, 2, 5, 7.0
f = lambda t: m * d / math.expm1(t * d) + (n - m) / t - s
vals = [f(i / 1000) for i in range(1, 20000)]
check(all(u > v for u, v in zip(vals, vals[1:])) and sum(u > 0 >= v for u, v in zip(vals, vals[1:])) == 1, "B1")

# 演習 B2
for a, b in [(1.0, 1.01), (1.0, 30.0), (5.0, 0.1), (2.0, 2.0)]:
    r = integrate(lambda x: math.sqrt(a * b) * math.exp(-(a + b) * x / 2), 0, 100 / (a + b), 100000)
    check(close(r, 2 * math.sqrt(a * b) / (a + b), 1e-6), f"指数の rho a={a} b={b}")
    u = math.sqrt(b / a)
    h2 = 2 * (math.sqrt(a) - math.sqrt(b)) ** 2 / (a + b)
    k = math.log(a / b) + b / a - 1
    check(close(h2, 2 * (u - 1) ** 2 / (1 + u * u)) and close(k, u * u - 1 - 2 * math.log(u)) and h2 <= k + 1e-12,
          f"指数の H^2<=K a={a} b={b}")
    if u < 1:
        check(k >= (u - 1) ** 2 * (u + 3) / (u + 1) - 1e-12 >= h2 - 2e-12, f"指数の中間の不等式 u={u:.3f}")
    r = sum(math.exp(-(a + b) / 2 + x * math.log(math.sqrt(a * b)) - math.lgamma(x + 1)) for x in range(200))
    check(close(r, math.exp(-(math.sqrt(a) - math.sqrt(b)) ** 2 / 2)), "ポアソンの rho")
    h2 = 2 * (1 - r)
    k = b - a + a * math.log(a / b)
    check(h2 <= (math.sqrt(a) - math.sqrt(b)) ** 2 + 1e-12 and (math.sqrt(a) - math.sqrt(b)) ** 2 <= k + 1e-12,
          "ポアソンの H^2<=K")
th, h = 2.0, 1e-4
check(abs(2 * (math.sqrt(th) - math.sqrt(th + h)) ** 2 / (2 * th + h) / h ** 2 - 1 / (4 * th ** 2)) < 1e-4, "指数の極限")
check(abs(-2 * math.expm1(-(math.sqrt(th) - math.sqrt(th + h)) ** 2 / 2) / h ** 2 - 1 / (4 * th)) < 1e-4, "ポアソンの極限")

# 演習 B3
check(all((1 + 1 / n) ** n <= math.e for n in range(1, 200)), "B3 (1+1/n)^n<=e")
for n in [1, 5]:
    t0, t1 = F(3), F(3) * (1 + F(1, n))
    tv = t0 ** n * (t0 ** -n - t1 ** -n)
    check(tv == 1 - (t0 / t1) ** n and ((t1 ** -n) * (t1 ** n - t0 ** n)) == tv, f"B3 TV n={n}")

# 演習 B4
for h in [0.5, 0.01]:
    r = integrate(lambda x: math.exp(-x / 2) * math.exp(-(x - h) / 2), h, h + 60)
    check(close(r, math.exp(-h / 2), 1e-6), f"B4 rho h={h}")

# 演習 C1
for rho in [0.0, 0.3, 0.9, 0.999, 1.0]:
    for n in [1, 2, 10, 1000]:
        H2 = 2 * (1 - rho)
        check(rho ** n <= math.exp(-n * H2 / 2) + 1e-12 and 2 * (1 - rho ** n) <= n * H2 + 1e-12, f"C1 rho={rho} n={n}")
n, h = 10 ** 6, 1.3
check(abs(-2 * n * math.expm1(-h * h / (8 * n)) - h * h / 4) < 1e-5, "C1 正規の極限")
check(abs(2 * n * (1 - (1 + h / n) ** -0.5) - h) < 1e-4, "C1 一様の極限")

# 演習 C3 (3)
for a, b, c in [(1.0, 3.0, 0.7), (0.2, 0.5, 4.0)]:
    m = (a + b) / 2
    rho_y = integrate(lambda y: math.sqrt(a * b) * math.exp(-m * y), 0, c) + math.exp(-m * c)
    rho = math.sqrt(a * b) / m
    check(close(2 * (1 - rho_y), 2 * (1 - rho) * (1 - math.exp(-m * c)), 1e-7), f"C3 打ち切り a={a} b={b} c={c}")

# 演習 D1 (3)
s1, s2 = 1.0, 2.0
num = integrate(lambda x: math.sqrt(phi(x / s1) / s1 * phi(x / s2) / s2), -30, 30)
check(close(num, math.sqrt(2 * s1 * s2 / (s1 ** 2 + s2 ** 2)), 1e-7), "D1 1個の rho")

print(f"\n{len(FAIL)} failures")
sys.exit(1 if FAIL else 0)
