"""第1章の本文と解答の数値・有限の反例・恒等式の検査。不一致なら assert で非0で終わる。

乱数は使わない。最後の桁が計算機や numpy の版に依る値には許容幅をつける。
"""
import math
import platform
from decimal import Decimal, getcontext
from fractions import Fraction
from math import comb

import numpy as np

u = 2.0 ** -53
count = 0


def ok(cond, msg):
    global count
    assert cond, msg
    count += 1


def close(a, b, rel, msg=""):
    ok(abs(a - b) <= rel * abs(b), f"{msg}: {a} vs {b}")


# ---------- 浮動小数点数 ----------
ok(np.finfo(float).eps == 2.0 ** -52, "eps")
close(np.finfo(float).max, 1.8e308, 0.01)
close(np.finfo(float).tiny, 2.2e-308, 0.02)
close(u, 1.1e-16, 0.02)
ok(1.0 + u == 1.0 and 1.0 + 2 * u > 1.0, "1+u は偶数丸めで 1")
ok(1.0 - u < 1.0, "1 の下の間隔は u")
ok(str(Decimal(0.1)).startswith("0.1000000000000000055511"), "0.1")
ok(0.1 + 0.2 == 0.30000000000000004 and 0.1 + 0.2 != 0.3, "0.1+0.2")
ok((1.0 + u) + u == 1.0 and 1.0 + (u + u) == 1.0 + 2.0 ** -52, "結合法則")
ok(math.ldexp(1.0, -1076) == 0.0, "下位あふれ")
ok(1.0 - 2.0 ** -60 == 1.0, "ステルベンツの仮定を外した例")
for e in (-3, 0, 10):
    x = math.ldexp(1.0, e)
    ok(math.nextafter(x, math.inf) - x == math.ldexp(1.0, e - 52), "間隔")
for q in (Fraction(1, 3), Fraction(22, 7), Fraction(10) ** 20 / 7, Fraction(1, 10 ** 30)):
    ok(abs(Fraction(float(q)) - q) / q <= Fraction(u), "丸めの相対誤差")
# 近い2数の差は正確
rng_pairs = [(1.0, 0.7), (1e10 / 3, 2e10 / 7), (0.9999999, 1.9999997), (3e-300, 2e-300)]
for b, a in rng_pairs:
    lo, hi = min(a, b), max(a, b)
    ok(hi <= 2 * lo and Fraction(hi - lo) == Fraction(hi) - Fraction(lo), "Sterbenz")
# 演習 A1
ok(math.nextafter(1024.0, math.inf) - 1024.0 == 2.0 ** -42, "A1(1)")
close(2.0 ** -42, 2.3e-13, 0.02)
big = 2.0 ** 53
ok(big + 1.0 == big and (big + 1.0) - big == 0.0 and 1.0 + (big - big) == 1.0, "A1")

# ---------- 桁落ち ----------
for a, b, eps in ((1.0001, 1.0, 1e-8), (3.0, -2.0, 1e-3)):
    worst = max(abs((a * (1 + s * eps) - b * (1 + t * eps)) - (a - b)) / abs(a - b)
                for s in (-1, 0, 1) for t in (-1, 0, 1))
    close(worst, eps * (abs(a) + abs(b)) / abs(a - b), 1e-6, "桁落ちの等号")
close((1.0001 + 1) / 0.0001, 2e4, 0.01)
getcontext().prec = 60
true_root = (Decimal(10) ** 8 - (Decimal(10) ** 16 - 4).sqrt()) / 2
close(float(true_root), 1.0000000000000001e-8, 1e-14)
naive = (1e8 - math.sqrt(1e16 - 4)) / 2
better = 2 / (1e8 + math.sqrt(1e16 - 4))
close(naive, 7.45e-9, 0.001)
close(abs(naive - float(true_root)) / float(true_root), 0.25, 0.05)
close(better, 1.0e-8, 1e-12)
x = 1e-8
ok((1 - math.cos(x)) / x ** 2 == 0.0, "素直な式は 0（この環境の libm）")
close(2 * (math.sin(x / 2) / x) ** 2, 0.5, 1e-12)
close(x * x / 2, 5e-17, 0.01)
# 1 に丸まる境界は u/2（1 - cos x は x^2/2 で評価。次の項は x^4/24 で無視できる）
ok(Fraction(x) ** 2 / 2 <= Fraction(u) / 2 and math.cos(x) == 1.0, "u/2 以下なら 1")
y = Fraction(1.2e-8) ** 2 / 2
ok(Fraction(u) / 2 < y < Fraction(u) and math.cos(1.2e-8) != 1.0, "u/2 と u の間は 1 にならない")
close(u / 2, 5.6e-17, 0.01)


# ---------- 条件数 ----------
def supratio(f, x, eps):
    return max(abs(f(x * (1 + s)) - f(x)) for s in np.linspace(-eps, eps, 201)) / abs(f(x))


for f, x, k in ((lambda t: t ** 5, 1.7, 5), (math.sqrt, 2.0, 0.5), (math.exp, 3.0, 3.0),
                (lambda t: t - 1, 1.000001, 1000001.0)):
    eps = 1e-9 if k > 1e5 else 1e-5
    close(supratio(f, x, eps) / eps, k, 2e-3, "相対条件数")
for eps in (1e-4, 1e-8):
    close(supratio(lambda t: 1 + math.sqrt(abs(t - 1)), 1.0, eps), math.sqrt(eps), 1e-3, "微分不能")
# 2次方程式の条件数（小さい根）は約1
b, c = -1e8, 1.0
r = float(true_root)
close(abs(b / (2 * r + b)), 1, 1e-6)
close(abs(c / (r * (2 * r + b))), 1, 1e-6)
# 重根の近く: 条件数の式を根の差分で確かめる
for c in (0.9, 0.9999):
    root = lambda t: 1 + math.sqrt(1 - t)
    num = abs(root(c * (1 + 1e-9)) - root(c)) / root(c) / 1e-9
    close(num, c / (2 * root(c) * math.sqrt(1 - c)), 1e-3, "重根")
close(math.sqrt(1e-16), 1e-8, 1e-12)


def hinv(n):
    return [[(-1) ** (i + j) * (i + j - 1) * comb(n + i - 1, n - j) * comb(n + j - 1, n - i)
             * comb(i + j - 2, i - 1) ** 2 for j in range(1, n + 1)] for i in range(1, n + 1)]


for n, val in ((3, 5.2e2), (5, 4.8e5), (10, 1.6e13)):
    H = np.array([[1 / (i + j + 1) for j in range(n)] for i in range(n)])
    Hi = hinv(n)
    for i in range(n):  # 逆行列の式を有理数で確かめる
        for j in range(n):
            ok(sum(Fraction(1, i + k + 1) * Hi[k][j] for k in range(n)) == (i == j), "逆行列")
    close(np.linalg.norm(H, 2) * np.linalg.norm(np.array(Hi, float), 2), val, 0.03, "ヒルベルト")
sol = np.linalg.solve(H, H @ np.ones(10))
ok(1e-6 < np.max(np.abs(sol - 1)) < 1e-2, "n=10 の誤差は 1e-3 程度（環境に依る）")

A = np.array([[1, 1], [1, 1.0001]])
bv = np.array([2, 2.0001])
xt = np.array([2.0, 0])
close(np.linalg.solve(A, bv)[0], 1, 1e-9)
close(np.linalg.norm(bv - A @ xt) / np.linalg.norm(bv), 3.5e-5, 0.02)
close(np.linalg.norm(xt - 1) / np.sqrt(2), 1.0, 1e-12)
close(np.linalg.cond(A), 4.0e4, 0.01)
# 定理の上界（特異ベクトルで等号）
U_, s, Vt = np.linalg.svd(A)
b0, db = U_[:, 0], 1e-3 * U_[:, 1]
x0, dx = np.linalg.solve(A, b0), np.linalg.solve(A, db)
close(np.linalg.norm(dx) / np.linalg.norm(x0), s[0] / s[1] * 1e-3, 1e-8, "等号")


# ---------- 最適な刻み（上界の式を総当たりで最小化して比べる） ----------
def brute(fun, center):
    g = center * 10 ** np.linspace(-2, 2, 400001)
    v = fun(g)
    i = np.argmin(v)
    return g[i], v[i]


for ef, M2, M3 in ((u, math.sin(1), math.cos(1)), (1e-6, 3.0, 0.2)):
    hp = 2 * math.sqrt(ef / M2)
    h0 = (3 * ef / M3) ** (1 / 3)
    h, v = brute(lambda h: M2 * h / 2 + 2 * ef / h, hp)
    close(h, hp, 1e-4)
    close(v, 2 * math.sqrt(ef * M2), 1e-8)
    h, v = brute(lambda h: M3 * h ** 2 / 6 + ef / h, h0)
    close(h, h0, 1e-4)
    close(v, 1.5 * ef / h0, 1e-8)
    close(v, 1.5 * ef ** (2 / 3) * (M3 / 3) ** (1 / 3), 1e-8)
    # 演習 B1
    M4 = M2
    hs = (48 * ef / M4) ** 0.25
    h, v = brute(lambda h: M4 * h ** 2 / 12 + 4 * ef / h ** 2, hs)
    close(h, hs, 1e-4)
    close(v, 2 * math.sqrt(M4 * ef / 3), 1e-8)
close(2 * math.sqrt(u / math.sin(1)), 2.3e-8, 0.01)
close(2 * math.sqrt(u * math.sin(1)), 1.9e-8, 0.02)
h0 = (3 * u / math.cos(1)) ** (1 / 3)
close(h0, 8.5e-6, 0.01)
close(1.5 * u / h0, 2.0e-11, 0.03)
# 実際の誤差が上界以下（h=2^-k なら x+h は正確）
for k in range(2, 45):
    h = 2.0 ** -k
    ok(Fraction(1.0 + h) - 1 == Fraction(h), "x+h は正確")
    fwd = (math.sin(1 + h) - math.sin(1)) / h
    cen = (math.sin(1 + h) - math.sin(1 - h)) / (2 * h)
    ok(abs(fwd - math.cos(1)) <= math.sin(1 + h) * h / 2 + 2 * u / h, f"前進の上界 k={k}")
    ok(abs(cen - math.cos(1)) <= math.cos(1 - h) * h * h / 6 + u / h + 1e-16, f"中心の上界 k={k}")
ok(1 + 1e-16 == 1 and (math.sin(1 + 1e-16) - math.sin(1)) / 1e-16 == 0, "h=1e-16 で 0")
e15 = abs((math.sin(1 + 1e-15) - math.sin(1)) / 1e-15 - math.cos(1))
close(e15, 0.015, 0.05, "h=1e-15")
# x^{3/2} を外した反例
for h in (1e-2, 1e-6):
    close(abs(h) ** 1.5 / h, h ** 0.5, 1e-12)

# ---------- 振り子 ----------
g, ell, th = 9.8, 1.0, math.pi / 3
w = math.sqrt(g / ell)
T0 = 2 * math.pi / w


def agm(a, b):
    for _ in range(12):
        a, b = (a + b) / 2, math.sqrt(a * b)
    return a


k = math.sin(th / 2)
T = T0 / agm(1.0, math.cos(th / 2))
M = 20000  # 中点則で積分（別の方法）
phi = (np.arange(M) + 0.5) * (math.pi / 2) / M
vals = 1 / np.sqrt(1 - (k * np.sin(phi)) ** 2)
close(4 / w * vals.mean() * math.pi / 2, T, 1e-13, "周期の積分")
close(T0, 2.0071, 5e-5)
close(T, 2.1540, 5e-5)
close(T0 - T, -0.147, 0.005)
close((T0 - T) / T, -0.068, 0.01)
close(2 * math.pi / w * vals.std() / math.sqrt(1e4), 1.1e-3, 0.01, "標準誤差")
close(2 * math.pi / w * vals.std(), 0.11, 0.01)


def verlet_period(dt):
    x, v, t = th, 0.0, 0.0
    a = -w * w * math.sin(x)
    while True:
        vh = v + 0.5 * dt * a
        xn = x + dt * vh
        an = -w * w * math.sin(xn)
        if xn <= 0:
            return 4 * (t + dt * x / (x - xn))
        x, v, a, t = xn, vh + 0.5 * dt * an, an, t + dt


e1, e2 = verlet_period(0.01) - T, verlet_period(0.005) - T
close(e1, -7.6e-5, 0.02, "速度ベレ")
close(e1 / e2, 4, 0.05, "2次")
# 丸め誤差: 高精度の値との差
getcontext().prec = 50


def d_atan_inv(n):
    x = Decimal(1) / n
    term, s, k_ = x, x, 1
    while abs(term) > Decimal(10) ** -48:
        term *= -x * x
        k_ += 2
        s += term / k_
    return s


pi_d = 16 * d_atan_inv(5) - 4 * d_atan_inv(239)
a_, b_ = Decimal(1), Decimal("0.75").sqrt()  # cos 30° = sqrt(3)/2
for _ in range(12):
    a_, b_ = (a_ + b_) / 2, (a_ * b_).sqrt()
T_d = 2 * pi_d / (Decimal("9.8").sqrt()) / a_
ok(abs(Decimal(T) - T_d) < Decimal("1e-15"), f"丸め誤差 {abs(Decimal(T) - T_d)}")
print("周期の丸め誤差:", float(abs(Decimal(T) - T_d)))

# ---------- 次数と外挿 ----------
for p, C in ((1, 0.3), (2, -2.0), (3.5, 1.0)):
    E = lambda h: C * h ** p + 0.7 * h ** (p + 1)
    close(math.log2(abs(E(1e-5) / E(5e-6))), p, 1e-4, "(1)")
    uh = lambda h: 5.0 + E(h)
    h = 1e-2
    close((uh(h) - uh(h / 2)) / (uh(h / 2) - uh(h / 4)), 2 ** p, 2e-2, "(2)")
    R = lambda h: (2 ** p * uh(h / 2) - uh(h)) / (2 ** p - 1)
    ok(abs(R(h) - 5) <= 3 * 0.7 * h ** (p + 1), "(3)")


def trap(gf, N):
    h = Fraction(1, N)
    return h * (gf(Fraction(0)) / 2 + sum(gf(j * h) for j in range(1, N)) + gf(Fraction(1)) / 2)


f4 = lambda t: t ** 4
Ts = [trap(f4, n) for n in (1, 2, 4)]
ok(Ts == [Fraction(1, 2), Fraction(9, 32), Fraction(113, 512)], str(Ts))
errs = [float(t - Fraction(1, 5)) for t in Ts]
for a, b in zip(errs, (0.3, 0.081, 0.021)):
    close(a, b, 0.02)
Sv = [(4 * Ts[i + 1] - Ts[i]) / 3 for i in (0, 1)]
close(float(Sv[0]), 0.20833, 1e-4)
close(float(Sv[1]), 0.20052, 1e-4)
ok((Sv[0] - Fraction(1, 5)) / (Sv[1] - Fraction(1, 5)) == 16, "誤差の比 16")
simpson = lambda h: h / 3 * (f4(0) + 4 * f4(h) + f4(2 * h))
ok(Sv[0] == simpson(Fraction(1, 2)), "シンプソン則")
# 左端の和の反例: 有理数で正確に
es = []
for n in range(1, 12):
    h = Fraction(1, 2 ** n)
    es.append(h * sum(1 for j in range(2 ** n) if j * h < Fraction(1, 3)) - Fraction(1, 3))
    ok(abs(es[-1]) <= h, "1次の上界")
for i in range(len(es) - 1):
    n = i + 1
    ok(es[i] / es[i + 1] == (4 if n % 2 == 0 else 1), "次数が 2,0 で振動")
    ok(es[i] * 2 ** n in (Fraction(1, 3), Fraction(2, 3)), "誤差の形")


# ---------- 創成解 ----------
def lap(n):
    h = 1.0 / n
    return (2 * np.eye(n - 1) - np.eye(n - 1, k=1) - np.eye(n - 1, k=-1)) / h ** 2


def solve(n, f, ua=0.0, ub=0.0, c=0.0):
    x = np.arange(1, n) / n
    r = f(x).copy()
    r[0] += ua * n ** 2
    r[-1] += ub * n ** 2
    return x, np.linalg.solve(lap(n) + c * np.eye(n - 1), r)


errs = []
for n, val in zip((16, 32, 64, 128, 256), (3.22e-3, 8.04e-4, 2.01e-4, 5.02e-5, 1.25e-5)):
    x, U = solve(n, lambda x: math.pi ** 2 * np.sin(math.pi * x))
    e = np.max(np.abs(U - np.sin(math.pi * x)))
    close(e, val, 0.005, "創成解の誤差")
    ok(e <= math.pi ** 4 / 96 / n ** 2, "定理の上界")
    errs.append(e)
close(math.pi ** 4 / (96 * 256), 3.96e-3, 0.005)
for i in range(4):
    close(math.log2(errs[i] / errs[i + 1]), 2, 0.005)
# 演習 C1: c>0 でも同じ上界、c=-lambda_1 で特異
for c in (0.0, 5.0, 100.0):
    for n in (8, 32):
        x, U = solve(n, lambda x: (math.pi ** 2 + c) * np.sin(math.pi * x), c=c)
        ok(np.max(np.abs(U - np.sin(math.pi * x))) <= math.pi ** 4 / 96 / n ** 2, "C1 の上界")
        ok(np.all(np.linalg.inv(lap(n) + c * np.eye(n - 1)) >= -1e-14), "最大値原理（逆行列が非負）")
for n in (5, 16):
    lam = 4 * n ** 2 * math.sin(math.pi / (2 * n)) ** 2
    v = np.sin(math.pi * np.arange(1, n) / n)
    ok(np.max(np.abs((lap(n) - lam * np.eye(n - 1)) @ v)) < 1e-9 * lam, "固有ベクトル")


# 滑らかでない解
def order_rough(a, ns):
    es = []
    for n in ns:
        x, U = solve(n, lambda x: -a * (a - 1) * np.abs(x - 0.5) ** (a - 2), 0.5 ** a, 0.5 ** a)
        es.append(np.max(np.abs(U - np.abs(x - 0.5) ** a)))
    return [math.log(es[i] / es[i + 1]) / math.log(ns[i + 1] / ns[i]) for i in range(len(ns) - 1)]


p25 = order_rough(2.5, [16, 32, 64, 128, 256])
p15 = order_rough(1.5, [17, 33, 65, 129, 257])
ok(all(abs(p - 1.5) < 0.06 for p in p25), f"5/2: {p25}")
ok(all(0.4 < p < 0.55 for p in p15) and p15 == sorted(p15), f"3/2: {p15}")


# 見つからない誤り: -k u'' - k' u' = f
def kprob(n, kf, dk, sign):
    h = 1 / n
    x = np.arange(1, n) * h
    Amat = np.diag(2 * kf(x)) / h ** 2
    for i in range(n - 1):
        D = sign * dk(x[i])
        if i:
            Amat[i, i - 1] = -kf(x[i]) / h ** 2 + D / (2 * h)
        if i < n - 2:
            Amat[i, i + 1] = -kf(x[i]) / h ** 2 - D / (2 * h)
    ue = np.sin(math.pi * x)
    f = kf(x) * math.pi ** 2 * ue - dk(x) * math.pi * np.cos(math.pi * x)
    return np.max(np.abs(np.linalg.solve(Amat, f) - ue))


ns = [16, 32, 64, 128]
for kf, dk, sign, want, val in ((np.ones_like, np.zeros_like, -1, 2, None),
                                (lambda t: 1 + t, np.ones_like, 1, 2, None),
                                (lambda t: 1 + t, np.ones_like, -1, 0, 0.135)):
    e = [kprob(n, kf, dk, sign) for n in ns]
    ok(abs(math.log2(e[-2] / e[-1]) - want) < 0.05, f"kの例 {e}")
    if val:
        close(e[-1], val, 0.05)
        ok(all(0.13 < v < 0.14 for v in e), f"誤差は 0.13〜0.14 で止まる {e}")

# B3 の負の対照（対角 2.01 は c = 0.01 n^2 を足すのと同じ）: 誤差は 1 に近づき、次数は負
bad = []
for n in (16, 32, 64, 128, 256):
    x, U = solve(n, lambda x: math.pi ** 2 * np.sin(math.pi * x), c=0.01 * n ** 2)
    ok(np.max(np.abs(U)) <= math.pi ** 2 / (0.01 * n ** 2), "U の上界")
    bad.append(np.max(np.abs(U - np.sin(math.pi * x))))
ok(all(a < b < 1 for a, b in zip(bad, bad[1:])) and bad[-1] > 0.98, f"B3 {bad}")
ok(math.log2(bad[-2] / bad[-1]) < 0, "B3 次数は負")

# ---------- 注意の節と演習 ----------
ok((math.cos(1e-3) - math.cos(-1e-3)) / 1e-3 == 0, "x=0 では分母の誤りが見えない")
for h in (1e-2, 1e-3):
    close(math.sin(h) / h - 1, -h * h / 6, 1e-3)
# B2
for x in (10.0, 1e4):
    F = lambda t: math.sqrt(t + 1) - math.sqrt(t)
    close(supratio(F, x, 1e-5) / 1e-5, 0.5 * math.sqrt(x / (x + 1)), 1e-3)
    close((math.sqrt(x + 1) + math.sqrt(x)) ** 2,
          (math.sqrt(x + 1) + math.sqrt(x)) / F(x), 1e-7)
    close((math.sqrt(x + 1) + math.sqrt(x)) ** 2, 4 * x, 0.06)
# B3
w_ = np.array([3.0, 2, 7, 1, 5, 4, 5, 1, 7, 2, 3])
ok(abs(np.dot(w_, np.sin(2 * math.pi * np.arange(11) / 10))) < 1e-13, "B3 対称な重み")
for n in (10, 20, 40):
    ok(trap(lambda t: (1 + t) ** 2, n) - Fraction(7, 3) == Fraction(1, 6 * n * n), "B3 誤差 h^2/6")

# ---------- 数値実験の節に載せた値（sim_ch01.py と同じ量を別に計算） ----------
hs = 10.0 ** (-np.arange(20, 341) / 20)
fwd = np.abs((np.sin(1 + hs) - np.sin(1.0)) / hs - math.cos(1))
cen = np.abs((np.sin(1 + hs) - np.sin(1 - hs)) / (2 * hs) - math.cos(1))
for e, hstar, want in ((fwd, 2 * math.sqrt(u / math.sin(1)), 0.35),
                       (cen, (3 * u / math.cos(1)) ** (1 / 3), 0.33)):
    m = hs >= 0.999e-15
    he, le = hs[m], np.log10(e[m] + 1e-300)
    med = [np.median(le[max(i - 10, 0):i + 11]) for i in range(len(le))]
    close(he[int(np.argmin(med))] / hstar, want, 0.05, "最小の h の比")
for e, lo, hi, want in ((fwd, 1e-5, 1e-2, 1.000), (cen, 1e-3, 1e-1, 2.000),
                        (fwd, 1e-14, 1e-10, -1.01), (cen, 1e-14, 1e-8, -1.03)):
    m = (hs >= lo * 0.999) & (hs <= hi * 1.001)
    sl = np.polyfit(np.log(hs[m]), np.log(e[m]), 1)[0]
    ok(abs(sl - want) < 0.01, f"傾き {sl} vs {want}")
xc, Uc = solve(16, lambda x: math.pi ** 2 * np.sin(math.pi * x))
_, Uf = solve(32, lambda x: math.pi ** 2 * np.sin(math.pi * x))
close(np.max(np.abs((4 * Uf[1::2] - Uc) / 3 - np.sin(math.pi * xc))), 1.6e-6, 0.05, "外挿の誤差")

# ---------- 和 ----------
s = 0.0
kh, comp = 0.0, 0.0
for _ in range(10 ** 6):
    s += 0.1
    y = 0.1 - comp
    t = kh + y
    comp = (t - kh) - y
    kh = t
exact = math.fsum([0.1] * 10 ** 6)
rel_naive = abs(s - exact) / exact
ok(1e-12 < rel_naive < 1e-10, f"素直な和 {rel_naive}")
ok(kh == exact, "カハンの方法")

print(f"Python {platform.python_version()}, numpy {np.__version__}, {platform.system()}")
print(f"{count} 個の検査がすべて合格")
