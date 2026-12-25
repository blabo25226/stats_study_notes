"""第3章の本文と解答の数値・恒等式・有限の反例を確かめる。不一致なら非0で終わる。

有限個の値をとる分布は全列挙し Fraction で正確に計算する。指数分布などの積分は
数値積分（合成シンプソン則）で確かめる。乱数は使わない（乱数実験は sim_ch03.py）。
数値で確かめたものは、その母数の値での確認であり、一般の証明ではない。
"""
from fractions import Fraction as F
import cmath
import itertools
import json
import math
import sys
from pathlib import Path

count = 0
E = math.exp


def check(cond, name):
    global count
    if not cond:
        print("NG:", name)
        sys.exit(1)
    count += 1


def close(a, b, name, tol=1e-7):
    check(abs(a - b) <= tol * max(1.0, abs(b)), f"{name}: {a} vs {b}")


def simpson(f, a, b, n=4000):
    h = (b - a) / n
    s = f(a) + f(b)
    for k in range(1, n):
        s += (4 if k % 2 else 2) * f(a + k * h)
    return s * h / 3


def binom_pmf(n, k, p):
    return math.comb(n, k) * p**k * (1 - p) ** (n - k)


# ---- 計数過程の [M] と <M>（定理3.3、時刻1回の試行） ----
p = F(1, 3)
m2 = p * (1 - p) ** 2 + (1 - p) * p**2
check(m2 == p * (1 - p), "bernoulli variance")
check(m2 != p, "A is not <M> when A jumps")

# ---- 例題3.1（10人、ΔΛ=0.2、3件） ----
Yn, q = 10, F(1, 5)
check(Yn * q * (1 - q) == F(8, 5), "reidai tie <M>")
check((3 - Yn * q) ** 2 == 1, "reidai tie [M]")
check(3 * (1 - q) ** 2 + 7 * q**2 == F(11, 5), "reidai tie sum [M_i]")
pm = [F(math.comb(10, d)) * q**d * (1 - q) ** (10 - d) for d in range(11)]
check(sum(w * (d - 2) ** 2 for d, w in enumerate(pm)) == F(8, 5), "E[M]^2 of sum")
check(sum(w * (d * (1 - q) ** 2 + (10 - d) * q**2) for d, w in enumerate(pm)) == F(8, 5), "E sum[M_i]")

# ---- 図3.1の道 ----
lam = F(1, 2)
times = [1, 3]
A_end = lam * sum(times)
check(A_end == 2, "fig qv <M>")
check(lam * 2 == 1, "fig qv slope with two at risk")

# ---- 反例3.9（跳ぶ補償過程） ----
for U in (1, 2):
    M1 = F(int(U == 1)) - F(1, 2)
    M2 = F(int(U == 2)) - F(1, 2)
    check(M1 * M2 == F(-1, 4), "cex jump product")

# ---- 反例3.13（可予測性を外す） ----
eps = t = 0.1
eta = 0.01
lhs = E(-0.1)
rhs = eta / eps + (1 - E(-t))
check(lhs > rhs, "cex pred violates")
close(lhs, 0.905, "cex pred lhs", 1e-3)
close(rhs, 0.195, "cex pred rhs", 1e-3)
# E[X(t)] = E[T∧t] = 1-e^{-t} = E[A(t)]
close(simpson(lambda s: s * E(-s), 0, t) + t * E(-t), 1 - E(-t), "cex pred domination at fixed t")

# ---- 反例3.14（決まった時刻だけの支配） ----
for n in (3, 5, 10):
    for tt in (0.05, 0.2, 0.5, 1.0):
        ex = n * (min(tt, 1) - max(tt - 1 / n, 0))
        check(ex <= min(n * tt, 1) + 1e-12, "cex fixed domination at fixed times")
    check(2 / n < 1, "cex fixed rhs")

# ---- 例題3.2 ----
grid = [4 + k * 0.01 for k in range(100000)]
best = min(grid, key=lambda d: d / 1e4 + 4 / d)
close(best, 200, "heavy minimizer", 1e-3)
close(200 / 1e4 + 4 / 200, 0.04, "heavy value")

# ---- 例題3.3 と数値実験の V ----
l, m = 1.0, 0.5
for tt in (0.5, 1.0, 2.0):
    v = simpson(lambda s: l / E(-(l + m) * s), 0, tt)
    close(v, l / (l + m) * (E((l + m) * tt) - 1), "NA variance function")

# ---- 定理3.20 の第2段・第3段で使う評価 ----
for x in [k / 7 for k in range(-70, 71)]:
    check(abs(cmath.exp(1j * x) - 1 - 1j * x) <= x * x / 2 + 1e-12, "taylor 2")
    check(abs(cmath.exp(1j * x) - 1 - 1j * x + x * x / 2) <= abs(x) ** 3 / 6 + 1e-12, "taylor 3")
    check(abs(cmath.exp(1j * x) - 1) <= abs(x) + 1e-12, "taylor 1")
    if x <= 1:
        check(math.exp(x) <= 1 + x + x * x + 1e-12, "exp bound for C4")

# ---- 系3.23 の不等式 ----
vals = [0, 0.1, 0.4, 0.9, 1.3, 2.0]
for d in (2, 3):
    for xs in itertools.product(vals, repeat=d):
        for e in (0.05, 0.5, 1.0, 3.0):
            left = sum(xs) ** 2 if sum(xs) > e else 0
            right = d * d * sum(x * x for x in xs if x > e / d)
            check(left <= right + 1e-12, "multi lindeberg inequality")

# ---- 反例3.24（分散の極限がランダム） ----
EZ = F(1 + 4, 2)
EZ2 = F(1 + 16, 2)
check(EZ == F(5, 2), "random var")
check(3 * EZ2 == F(51, 2), "4th moment of mixture")
check(3 * EZ**2 == F(75, 4), "4th moment of normal")

# ---- 反例3.25（大きい跳び） ----
for n in (10**3, 10**5):
    a = 2.0 / n
    close(n * (1 - E(-a)), 2.0, "big jump mean", 3e-3 if n == 10**3 else 1e-4)
    close(simpson(lambda s: s * E(-s), 0, a) + a * E(-a), 1 - E(-a), "E[T∧a]")

# ---- 古典的な定理との対応：時刻を分散と無関係にとる例と、分散を時計にとる例 ----
def half_row(n):
    """偶数の行は前半、奇数の行は後半に分散を寄せた行の分散（和は約1）。"""
    h = n // 2
    if n % 2 == 0:
        return [F(2, n)] * h + [F(0)] * (n - h)
    return [F(0)] * h + [F(1, n - h)] * (n - h)


for n in (1000, 1001):
    v = half_row(n)
    check(sum(v) == 1, "row variance sum")
    by_index = sum(x for k, x in enumerate(v, 1) if F(k, n) <= F(1, 2))
    check(by_index == (1 if n % 2 == 0 else 0), "clock k/n: <M>(1/2) oscillates")
    clock = list(itertools.accumulate(v))
    for tt in (F(1, 4), F(1, 2), F(9, 10), F(1)):
        qv = sum(x for x, c in zip(v, clock) if x > 0 and c <= tt)
        check(0 <= tt - qv <= max(v), "variance clock: <M>(t) -> t")

# ---- 解答 A1, A2, A3 ----
check(F(3 * 7, 1000) == F(21, 1000) and F(3, 100) == F(3, 10**2), "A1 variances")
check(3 * (1 * 2 + 4 * 3) == 42, "A2 <X>")
check(1**2 + 2**2 == 5, "A2 [X]")
check(F(16, 144) == F(1, 9), "A3")

# ---- B2（多項分布の相関） ----
for n, p1, p2 in [(3, F(1, 5), F(3, 10)), (2, F(1, 2), F(1, 2)), (4, F(1, 3), F(1, 4))]:
    probs = [(1, 0, p1), (0, 1, p2), (0, 0, 1 - p1 - p2)]
    c = v1 = v2 = F(0)
    for combo in itertools.product(probs, repeat=n):
        w = F(1)
        for _, _, pr in combo:
            w *= pr
        a = sum(x for x, _, _ in combo) - n * p1
        b = sum(y for _, y, _ in combo) - n * p2
        c += w * a * b
        v1 += w * a * a
        v2 += w * b * b
    check(c == -n * p1 * p2 and v1 == n * p1 * (1 - p1), "B2 covariance")
    close(float(c) / math.sqrt(float(v1 * v2)), -math.sqrt(float(p1 * p2 / ((1 - p1) * (1 - p2)))), "B2 corr")

# ---- B4 ----
for lm, tt in [(1.0, 1.0), (0.5, 3.0)]:
    close(simpson(lambda s: lm * E(-3 * lm * s), 0, tt), (1 - E(-3 * lm * tt)) / 3, "B4 V")


# ---- B5（正規分布表の値と一致するか） ----
def Phi(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


close(1.96 * math.sqrt(2.5), 3.10, "B5 threshold", 1e-3)
close(Phi(3.10), 0.9990, "Phi 3.10", 1e-4)
close(Phi(1.55), 0.9394, "Phi 1.55", 1e-4)
close(0.5 * (2 * (1 - Phi(3.10)) + 2 * (1 - Phi(1.55))), 0.062, "B5 prob", 1e-2)

# ---- C2（二項分布の恒等式を正確に） ----
for Y in range(1, 8):
    for p in (F(1, 7), F(1, 2), F(5, 6)):
        w = [F(math.comb(Y, d)) * p**d * (1 - p) ** (Y - d) for d in range(Y + 1)]
        e1 = sum(wd * F(d * (Y - d), Y**3) for d, wd in enumerate(w))
        e2 = sum(wd * F(d, Y**2) for d, wd in enumerate(w))
        check(e1 == F(Y - 1, Y) * p * (1 - p) / Y, "C2 corrected")
        check(e2 == p / Y, "C2 uncorrected")
        if Y >= 2:
            e3 = sum(wd * F(d * (Y - d), Y**2 * (Y - 1)) for d, wd in enumerate(w))
            check(e3 == p * (1 - p) / Y, "C2 unbiased")

# ---- C3 の分散の被積分関数の整理 ----
for y0, y1 in [(3, 5), (1, 1), (7, 2)]:
    y = y0 + y1
    check(F(y0**2 * y1 + y1**2 * y0, y**2) == F(y0 * y1, y), "C3 integrand")
    check(F(y0 * y1, y**2) <= F(1, 4), "C3 bound")

# ---- C4 の最適化 ----
for v, c, a in [(2.0, 0.5, 3.0), (1.0, 1.0, 2.0)]:
    th = a / (2 * v)
    check(th <= 1 / c + 1e-12, "C4 theta range")
    close(-th * a + th * th * v, -a * a / (4 * v), "C4 value")

# ---- D1 の標準誤差 ----
close(math.sqrt(0.025 * 0.975 / 20000), 0.0011, "D1 se", 1e-4)
for n, k in [(100, 50), (400, 2)]:
    close(n * E(-1.5 * math.log(n / k) / 1.5), k, "D1 ny(tau)")

# ---- 数値実験の記録と本文の表の一致 ----
base = Path(__file__).resolve().parent
res = json.loads((base / "sim_ch03_result.json").read_text(encoding="utf-8"))
tex = (base.parent / "parts" / "ch03.tex").read_text(encoding="utf-8")
for r in res["rows"]:
    check(r["ok"], "sim row passed: " + r["name"])
    check("$%.4f$ & $%.4f$ & $%.4f$" % (r["theory"], r["est"], r["se"]) in tex, "table row " + r["name"])
ctrl = res["control"]
check(not ctrl["ok"], "control failed as expected")
for s in ("%.3f" % res["z"], "%.3f" % res["V1"], "%.3f" % res["V2"], "%.2f" % ctrl["theory"],
          "%.2f" % ctrl["est"], "%.2f" % ctrl["se"], "%.2f" % ctrl["v_exact"]):
    check(s in tex, "number in text " + s)
close(res["V2"], (E(1.5) - 1) / 1.5, "V(1)")

print(f"OK: {count} checks")
