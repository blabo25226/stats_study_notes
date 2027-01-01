"""ST1 第5章の本文・解答の有限の反例、恒等式、数値を確かめる。不一致なら非0で終わる。

有限分布は分数の厳密計算、連続分布は数値積分（中点公式・シンプソン公式）と解析的な値の照合で確かめる。
測度論の証明（特徴づけ、UMVUE の非存在、優収束）そのものは、この検算の対象ではない。
"""
import sys
from fractions import Fraction as F
from math import comb, cos, exp, factorial, floor, log, pi, sin, sqrt

FAIL = []


def check(cond, name):
    if not cond:
        FAIL.append(name)
    print(("ok   " if cond else "NG   ") + name)


def close(a, b, tol=1e-8):
    return abs(a - b) <= tol * max(1.0, abs(a), abs(b))


def simpson(f, a, b, n=4000):
    h = (b - a) / n
    s = f(a) + f(b)
    for i in range(1, n):
        s += f(a + i * h) * (4 if i % 2 else 2)
    return s * h / 3


def phi(x):
    return exp(-x * x / 2) / sqrt(2 * pi)


# ---- 型(1)：Theta = {1/4, 3/4}, n=1
for p in (F(1, 4), F(3, 4)):
    check(F(16, 3) * (1 - p) + 0 * p == 1 / p, f"binom finite Theta p={p}")

# ---- 型(2) と演習 A2：Po の不偏推定量
for lam in (0.3, 1.0, 2.5):
    pm = [exp(-lam) * lam**x / factorial(x) for x in range(80)]
    check(close(sum(pm[x] * (-1) ** x for x in range(80)), exp(-2 * lam)), f"(-1)^X {lam}")
    m1 = sum(pm[x] * (-2) ** x for x in range(80))
    m2 = sum(pm[x] * 4**x for x in range(80))
    check(close(m1, exp(-3 * lam)), f"(-2)^X mean {lam}")
    check(close(m2 - m1 * m1, exp(3 * lam) - exp(-6 * lam)), f"(-2)^X var {lam}")

# ---- 例題 5.1
for e in (F(0), F(1, 4), F(1, 2), F(1)):
    check((1 - e) ** 2 + e**2 == 1 - 2 * e + 2 * e**2, f"improve eps={e}")

# ---- 型(4)のモデル：分散の式、情報量、局所最小
for th in (0.1, 0.4, 0.7):
    N = 400
    probs = {-1: th, **{x: (1 - th) ** 2 * th**x for x in range(N)}}
    check(close(sum(probs.values()), 1), f"type4 total {th}")
    for c in (0.0, 0.25, 0.5, (1 - th) / 2):
        d = {x: (x == -1) + c * x for x in probs}
        m = sum(probs[x] * d[x] for x in probs)
        v = sum(probs[x] * d[x] ** 2 for x in probs) - m * m
        check(close(m, th), f"type4 unbiased th={th} c={c}")
        check(close(v, th * (1 - th) - 2 * c * th + 2 * c * c * th / (1 - th)), f"type4 var th={th} c={c}")
    score = {x: (1 / th if x == -1 else x / th - 2 / (1 - th)) for x in probs}
    info = sum(probs[x] * score[x] ** 2 for x in probs)
    check(close(info, 2 / (th * (1 - th))), f"type4 info {th}")
    c = (1 - th) / 2
    v = th * (1 - th) - 2 * c * th + 2 * c * c * th / (1 - th)
    check(close(v, th * (1 - th) / 2), f"type4 local min {th}")

# ---- 幅1の一様分布：階段推定量、sin の例、M と R の積分公式
for th in (-0.73, 0.2, 1.9):
    for th0 in (0.0, 0.35):
        n = 200000
        mean = sum(th0 + floor(th - 0.5 + (i + 0.5) / n - th0 + 0.5) for i in range(n)) / n
        check(abs(mean - th) < 1e-4, f"stair mean th={th} th0={th0}")
    m = simpson(lambda x: x * sin(2 * pi * x), th - 0.5, th + 0.5)
    check(close(m, cos(2 * pi * th) / (2 * pi)), f"sin cov {th}")
    for e in (0.2, 1 / pi):
        m1 = simpson(lambda x: x - e * sin(2 * pi * x), th - 0.5, th + 0.5)
        m2 = simpson(lambda x: (x - e * sin(2 * pi * x)) ** 2, th - 0.5, th + 0.5)
        check(close(m2 - m1 * m1, 1 / 12 - e * cos(2 * pi * th) / pi + e * e / 2), f"sin var {th} {e:.3f}")
    for k in (1, 3):
        for w in (0.9, 0.4):
            check(abs(simpson(lambda x: cos(2 * pi * k * x / w), th - w / 2, th + w / 2)) < 1e-9
                  and abs(simpson(lambda x: sin(2 * pi * k * x / w), th - w / 2, th + w / 2)) < 1e-9,
                  f"zero estimator k={k} w={w}")
for n in (2, 3, 7):
    check(close(simpson(lambda r: n * (n - 1) * r ** (n - 2) * (1 - r), 0, 1), 1), f"range density n={n}")

# ---- 正規平均の2乗：分散、バタチャリヤ
def normal_moment(k):
    return 0 if k % 2 else factorial(k) // (2 ** (k // 2) * factorial(k // 2))


for n in (1, 4, 9):
    for mu in (F(0), F(3, 2)):
        rn = int(sqrt(n))
        # delta = (mu + Z/sqrt n)^2 - 1/n を Z の多項式として
        poly = {0: mu**2 - F(1, n), 1: 2 * mu / rn, 2: F(1, n)}
        e1 = sum(a * normal_moment(i) for i, a in poly.items())
        e2 = sum(a * b * normal_moment(i + j) for i, a in poly.items() for j, b in poly.items())
        var = 4 * mu**2 / n + F(2, n * n)
        check(e1 == mu**2 and e2 - e1**2 == var, f"mu^2 var n={n} mu={mu}")
        check((2 * mu) ** 2 / F(n) + F(4, 2 * n * n) == var, f"bhat normal n={n} mu={mu}")
        # 演習 A3
        poly = {0: 2 * mu**2 + 3 * mu + 1 - F(2, n), 1: (4 * mu + 3) / rn, 2: F(2, n)}
        e1 = sum(a * normal_moment(i) for i, a in poly.items())
        e2 = sum(a * b * normal_moment(i + j) for i, a in poly.items() for j, b in poly.items())
        check(e1 == 2 * mu**2 + 3 * mu + 1 and e2 - e1**2 == (4 * mu + 3) ** 2 / F(n) + F(8, n * n), f"A3 n={n} mu={mu}")

# ---- 例題 5.5（正規の2次の積率）
for mu, s2, n in ((F(1), F(2), 5), (F(-3, 2), F(1, 3), 2)):
    ex2 = mu**2 + s2
    ex4 = mu**4 + 6 * mu**2 * s2 + 3 * s2**2
    check((ex4 - ex2**2) / n == (2 * mu) ** 2 * s2 / n + 2 * s2**2 / n, "second moment bound attained")

# ---- バタチャリヤの (H4) を外す3点分布
def probs3(t):
    return [t * t, F(1 - t * t, 1) / 2 + t / 4, F(1 - t * t, 1) / 2 - t / 4]


p0 = probs3(F(0))
h = F(1, 1000)
d1 = [(probs3(h)[i] - probs3(-h)[i]) / (2 * h) for i in range(3)]
d2 = [(probs3(h)[i] - 2 * p0[i] + probs3(-h)[i]) / h**2 for i in range(3)]
check(d1 == [0, F(1, 4), F(-1, 4)] and d2 == [2, -1, -1], "3pt derivatives")
psi1 = [0 if p0[i] == 0 else d1[i] / p0[i] for i in range(3)]
psi2 = [0 if p0[i] == 0 else d2[i] / p0[i] for i in range(3)]
E = lambda f: sum(p0[i] * f[i] for i in range(3))
K = [[E([a * b for a, b in zip(u, v)]) for v in (psi1, psi2)] for u in (psi1, psi2)]
check(K == [[F(1, 4), 0], [0, 4]], "3pt K")
check(E(psi2) == -2, "3pt E psi2")
check(F(2) ** 2 / K[1][1] == 1 and p0[0] == 0, "3pt bound 1 > var 0")

# ---- 遠くへ逃げる山
def bump(y):
    return exp(-1 / ((y - 1) * (2 - y))) if 1 < y < 2 else 0.0


NORM = simpson(bump, 1, 2)


def g(y):
    return bump(y) / NORM


def dg(y):
    if not 1 < y < 2:
        return 0.0
    w = (y - 1) * (2 - y)
    return g(y) * (3 - 2 * y) / w**2


u = lambda th, x: abs(th) * g(th * x)
for th in (0.2, -0.3, 0.05):
    lo, hi = sorted((1 / th, 2 / th))
    mass = simpson(lambda x: u(th, x), lo, hi)
    mom = simpson(lambda x: x * u(th, x), lo, hi)
    check(close(mass, 1) and close(mom, 1.5 / th), f"escape u_theta mass/mean {th}")
    mean = (1 - th * th) * th + th * th * mom
    check(close(mean, 2.5 * th - th**3), f"escape mean {th}")
for eps in (1e-4, -1e-4):
    check(abs((2.5 * eps - eps**3) / eps - 2.5) < 1e-3, "escape tau'(0)=5/2")
check(close(simpson(lambda x: x * x * phi(x), -12, 12), 1), "escape int delta pdot = 1")
C = max(max(g(1 + i / 2000), abs(dg(1 + i / 2000))) for i in range(2001))
bad = 0
for i in range(-99, 100):
    th = i / 100
    for j in range(-600, 601):
        x = j / 20
        d_move = 3 * th * abs(th) * g(th * x) + abs(th) ** 3 * x * dg(th * x)
        d_norm = -2 * th * phi(x - th) + (1 - th * th) * (x - th) * phi(x - th)
        lim_move = 5 * C * min(1.0, 4 / x**2) if x else 0.0
        lim_norm = (3 + abs(x)) * phi(max(abs(x) - 1, 0))
        bad += abs(d_move) > lim_move + 1e-12 or abs(d_norm) > lim_norm + 1e-12
check(bad == 0, "escape envelope (PR1 H3)")

# 図5.2の曲線の交点は 0<c+d<1 のときだけ
V = lambda th, c: th * (1 - th) - 2 * c * th + 2 * c * c * th / (1 - th)
for c, d in ((F(0), F(1)), (F(0), F(1, 2)), (F(1), F(1, 2)), (F(-1), F(1, 2))):
    for th in (F(1, 5), F(1, 2), F(4, 5)):
        check(V(th, c) - V(th, d) == 2 * th * (c - d) * (c + d - 1 + th) / (1 - th), f"curve diff c={c} d={d} th={th}")

# 台が動く3点モデルは 1 階の下限をみたす（delta = 1{X=1} - 1{X=2}）
dl = [0, 1, -1]
p0_ = [F(0), F(1, 2), F(1, 2)]
pd = [F(0), F(1, 4), F(-1, 4)]
info = sum(pd[i] ** 2 / p0_[i] for i in (1, 2))
var = sum(p0_[i] * dl[i] ** 2 for i in range(3))
tau1 = sum(pd[i] * dl[i] for i in range(3))
check(info == F(1, 4) and var == 1 and tau1 == F(1, 2) and var >= tau1**2 / info, "3pt first-order exchange holds")

# ---- U(theta) のクラメール・ラオ反例
for n in (1, 2, 5):
    th = 1.7
    m1 = simpson(lambda m: (n + 1) / n * m * n * m ** (n - 1) / th**n, 0, th)
    m2 = simpson(lambda m: ((n + 1) / n * m) ** 2 * n * m ** (n - 1) / th**n, 0, th)
    check(close(m1, th, 1e-6) and close(m2 - m1 * m1, th * th / (n * (n + 2)), 1e-6), f"unif umvue n={n}")
    check(th * th / (n * (n + 2)) < th * th / n**2, f"unif violates CR n={n}")

# ---- ポアソンのチャップマン・ロビンス
for lam, n, hh in ((2.0, 3, 0.5), (0.7, 1, -0.3)):
    m = n * lam
    pm = [exp(-m) * m**s / factorial(s) for s in range(120)]
    L = [exp(-n * hh) * (1 + hh / lam) ** s for s in range(120)]
    check(close(sum(p * l * l for p, l in zip(pm, L)), exp(n * hh * hh / lam)), "poisson EL^2")

# ---- 指数分布の平均の2乗
def gm(n, k):  # E u^k, u ~ Ga(n,1)
    r = 1
    for i in range(k):
        r *= n + i
    return r


for n in (1, 2, 5, 8):
    var = F(gm(n, 4), (n * (n + 1)) ** 2) - 1
    check(var == F(4 * n + 6, n * (n + 1)), f"exp var n={n}")
    z = lambda k: sum(comb(k, j) * gm(n, j) * (-n) ** (k - j) for j in range(k + 1))
    check((z(2), z(3), z(4)) == (n, 2 * n, 3 * n * n + 6 * n), f"gamma central moments n={n}")
    e12 = z(3) - 2 * z(2) - n * z(1)
    e22 = z(4) - 4 * z(3) + (4 - 2 * n) * z(2) + 4 * n * z(1) + n * n
    check(e12 == 0 and e22 == 2 * n * (n + 1), f"exp K n={n}")
    check(F(4, n) + F(4, e22) == var, f"exp bhat n={n}")

# ---- U(0,theta) のチャップマン・ロビンスと phi の最大
def B(n, r):
    return (1 - r) ** 2 / (r ** (-n) - 1)


def maximize(f, a, b):
    g = (sqrt(5) - 1) / 2
    for _ in range(200):
        c, d = b - g * (b - a), a + g * (b - a)
        if f(c) > f(d):
            b = d
        else:
            a = c
    return (a + b) / 2, f((a + b) / 2)


t, v = maximize(lambda t: t * t / (exp(t) - 1), 0.01, 20)
check(round(t, 3) == 1.594 and round(v, 3) == 0.648, f"phi max t={t:.6f} v={v:.6f}")
check(abs(2 * (exp(t) - 1) - t * exp(t)) < 1e-5, "phi stationary")
table = {1: 0.250, 2: 0.361, 5: 0.491, 10: 0.559}
for n, val in table.items():
    _, b = maximize(lambda r: B(n, r), 1e-9, 1 - 1e-9)
    print(f"     n={n}: n^2 sup B = {n*n*b:.6f}")
    check(round(n * n * b, 3) == val, f"table n={n}")
check([round(n / (n + 2), 3) for n in (1, 2, 5, 10)] == [0.333, 0.5, 0.714, 0.833], "table umvue")

# ---- 演習
for p in (0.2, 0.7):  # A5
    for q in (0.1, 0.9):
        chi = p * (q / p - 1) ** 2 + (1 - p) * ((1 - q) / (1 - p) - 1) ** 2
        check(close((q - p) ** 2 / chi, p * (1 - p)), "A5")
for lam, n in ((0.8, 3), (2.0, 5)):  # B1
    m = n * lam
    pm = [exp(-m) * m**s / factorial(s) for s in range(150)]
    d = [s * (s - 1) / n**2 for s in range(150)]
    m1 = sum(p * x for p, x in zip(pm, d))
    m2 = sum(p * x * x for p, x in zip(pm, d))
    check(close(m1, lam**2) and close(m2 - m1 * m1, 4 * lam**3 / n + 2 * lam**2 / n**2), "B1 var")
    psi1 = [(s - m) / lam for s in range(150)]
    psi2 = [a * a - s / lam**2 for s, a in enumerate(psi1)]
    ev = lambda f: sum(p * x for p, x in zip(pm, f))
    check(close(ev([a * a for a in psi1]), n / lam) and abs(ev([a * b for a, b in zip(psi1, psi2)])) < 1e-8
          and close(ev([b * b for b in psi2]), 2 * n * n / lam**2), "B1 K")
for n in (2, 5):  # B2
    for p in (F(1, 3), F(3, 4)):
        e = sum(comb(n, x) * p**x * (1 - p) ** (n - x) * F(x * (n - x), n * (n - 1)) for x in range(n + 1))
        check(e == p * (1 - p), f"B2 n={n}")
for n in (3, 6):  # B3
    check(F(n - 1, 1) ** 2 / ((n - 1) * (n - 2)) - 1 == F(1, n - 2), f"B3 n={n}")
x = [1, 2, 4]  # B4
s1, s2 = sum(x), sum(v * v for v in x)
det = 3 * s2 - s1 * s1
check(det == 14 and F(3, det) == F(3, 14) and s2 == 21, "B4")
for n in (1, 3):  # B5
    vals = [h * h / (exp(n * h * h) - 1) for h in range(1, 6)]
    check(max(vals) == vals[0], f"B5 n={n}")
for n in (1, 3):  # B6
    for th in (1.0, 2.5):
        g = simpson(lambda t: t - n / (n + 1) if n == 1 else (t - n / (n + 1)) * t ** (n - 1), 0, 1)
        mean = n / th**n * (simpson(lambda t: t ** (n - 1), 0, 1) + simpson(lambda t: (n + 1) / n * t**n, 1, th))
        check(abs(g) < 1e-10 and close(mean, th), f"B6 n={n} th={th}")
U = lambda v: (1, 1, -2)[v % 3]  # C1
check(all(U(t - 1) + U(t) + U(t + 1) == 0 for t in range(-6, 7)), "C1 zero estimator")
for th0 in (-4, 0, 5):
    Ux = lambda v: th0 - (th0 - 1 + (v - th0 + 1) % 3)
    check(all(Ux(t - 1) + Ux(t) + Ux(t + 1) == 0 for t in range(-9, 10))
          and all(v + Ux(v) == th0 for v in (th0 - 1, th0, th0 + 1)), f"C1 local th0={th0}")

# ---- 逆ガウス分布（lambda 既知）の mu^2 の不偏推定量 delta = lambda H/(2h)
from math import erfc

for lam, mu in ((1.0, 1.0), (2.0, 0.7)):
    kappa = lam / (2 * mu * mu)
    h = lambda x: sqrt(lam / (2 * pi * x**3)) * exp(-lam / (2 * x))
    H = lambda x: erfc(sqrt(lam / (2 * x)))
    # x = t^2 と置く。delta(x) * 密度 = (lambda/2) H(x) exp(lambda/mu - kappa x)
    top = sqrt(40 / kappa)
    mean = simpson(lambda t: 0.0 if t == 0 else lam / 2 * H(t * t) * exp(lam / mu - kappa * t * t) * 2 * t, 0, top)
    check(close(mean, mu * mu, 1e-7), f"invgauss E delta = mu^2 lam={lam} mu={mu}")
    check(all(H(x) <= x * h(x) for x in (lam * k / 300 for k in range(1, 101))), f"invgauss H <= x h lam={lam}")

# ---- 図5.2：Var delta_c - 各点の最小値 = theta (1-theta-2c)^2 / {2(1-theta)}
for th in (F(1, 5), F(1, 2), F(4, 5)):
    for c in (F(0), F(1, 4), F(1, 2)):
        v = th * (1 - th) - 2 * c * th + 2 * c * c * th / (1 - th)
        check(v - th * (1 - th) / 2 == th * (1 - th - 2 * c) ** 2 / (2 * (1 - th)), f"curve gap th={th} c={c}")

print(f"\n{len(FAIL)} failures")
sys.exit(1 if FAIL else 0)
