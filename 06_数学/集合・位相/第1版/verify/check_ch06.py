"""第6章「完備性・ベール・関数空間」の検算。

本文と解答の数値・有限の反例・恒等式を assert で確かめる。無限についての主張は証明の対象で、
ここでは有限個の点・番号で合うことだけを見る。乱数は使わない。
使い方: python verify/check_ch06.py （不一致があれば非0で終わる）
"""
from fractions import Fraction as F
from math import sqrt, sin, cos, pi, isclose, hypot

# 例題：Tx = 1/(2+x)
T = lambda x: 1 / (2 + x)
x = [F(0)]
for _ in range(6):
    x.append(T(x[-1]))
assert x[1:5] == [F(1, 2), F(2, 5), F(5, 12), F(12, 29)]
star = sqrt(2) - 1
assert isclose(star ** 2 + 2 * star - 1, 0, abs_tol=1e-12)
q = F(1, 4)
apri = lambda n: q ** n / (1 - q) * abs(x[1] - x[0])
assert all(apri(n) == F(2, 3) / 4 ** n for n in range(1, 6))
assert min(n for n in range(1, 20) if apri(n) <= F(1, 100)) == 4
assert q / (1 - q) * abs(x[3] - x[2]) == F(1, 180) < F(1, 100)
assert q / (1 - q) * abs(x[2] - x[1]) > F(1, 100)
for n in range(1, 7):
    assert abs(float(x[n]) - star) <= float(apri(n)) + 1e-15

# 反例：Q∩[1,2] の x/2+1/x
S = lambda t: t / 2 + 1 / t
grid = [F(1) + F(k, 200) for k in range(201)]
for t in grid:
    assert 1 <= S(t) <= F(3, 2) and S(t) ** 2 >= 2 and S(t) != t
for a, b in zip(grid, grid[1:]):
    assert abs(S(a) - S(b)) <= abs(a - b) / 2

assert [F(1), S(F(1)), S(S(F(1)))] == [1, F(3, 2), F(17, 12)]

# 演習6.7(2)：S_n x=(1-1/n)x と n が奇数の T_n。不動点 0 と 1、差の上限 1/n
for n in range(3, 40, 2):
    qn = 1 - F(1, n)
    Sn = lambda t: qn * t
    Tn = lambda t: qn * t + F(1, n)
    assert Sn(F(0)) == 0 and Tn(F(1)) == 1
    assert all(Tn(F(k, 10)) - Sn(F(k, 10)) == F(1, n) for k in range(11))
    assert F(1, n) / (1 - qn) == 1

# 反例：1+x/2 と sqrt(x^2+1)
for k in range(101):
    t = F(k, 100)
    assert 1 <= 1 + t / 2 <= F(3, 2) and 1 + t / 2 != t
pts = [k / 7 for k in range(0, 400)]
for a, b in zip(pts, pts[1:]):
    assert abs(sqrt(a * a + 1) - sqrt(b * b + 1)) < abs(a - b) and sqrt(a * a + 1) > a

# 定理の例：x - x^2/2
U = lambda t: t - t * t / 2
g = [F(k, 60) for k in range(61)]
for a in g:
    assert 0 <= U(a) <= F(1, 2)
    for b in g:
        if a != b:
            assert abs(U(a) - U(b)) == abs(a - b) * (1 - (a + b) / 2) < abs(a - b)
y = 1.0
for n in range(1, 2000):
    z = y - y * y / 2
    assert 1 / z <= 1 / y + 1 + 1e-9
    assert isclose(1 / z, 1 / y + 1 / (2 - y), rel_tol=1e-12)
    y = z
    assert y >= 1 / (n + 1)

# 回転 pi/2 は円周の上で距離を保ち、不動点がない
for k in range(60):
    a, b = 2 * pi * k / 60, 2 * pi * (k * 7 % 60) / 60
    P = lambda t: (cos(t), sin(t))
    d = lambda u, v: hypot(u[0] - v[0], u[1] - v[1])
    assert isclose(d(P(a + pi / 2), P(b + pi / 2)), d(P(a), P(b)), abs_tol=1e-12)
    assert d(P(a + pi / 2), P(a)) > 1.4

# 演習 a1：T x = 1/(1+x)
V = lambda t: 1 / (1 + t)
r = (sqrt(5) - 1) / 2
assert isclose(V(r), r)
for a in [F(k, 11) for k in range(0, 120)]:
    b = a + F(1, 3)
    assert V(V(a)) == (1 + a) / (2 + a)
    assert abs(V(V(a)) - V(V(b))) <= abs(a - b) / 4
    assert abs(V(a) - V(b)) == abs(a - b) / ((1 + a) * (1 + b))
assert abs(V(F(0)) - V(F(1, 1000))) / F(1, 1000) > F(99, 100)

# 演習 a2, a3
for n in range(1, 50):
    assert min(1, n * 0) == 0 and min(1, n * F(1, n)) == 1
for n in range(1, 30):
    rad = F(1, n * (n + 1))
    assert [m for m in range(1, 500) if abs(F(1, m) - F(1, n)) < rad] == [n]

# 演習 b3：f_n の傾きと一様誤差
for n in (1, 3, 10, 100):
    fn = lambda t: sqrt((t - .5) ** 2 + n ** -2) - sqrt(.25 + n ** -2)
    assert abs(fn(0)) < 1e-12
    for k in range(200):
        t, u = k / 200, (k + 1) / 200
        assert abs(fn(u) - fn(t)) <= (u - t) + 1e-12
        assert abs(sqrt((t - .5) ** 2 + n ** -2) - abs(t - .5)) <= 1 / n + 1e-12

# 演習 b4：不動点が 0 と 1 を交互にとる
for n in range(2, 40):
    c = n % 2
    W = lambda t: (1 - F(1, n)) * t + F(c, n)
    assert W(F(c)) == c and all(0 <= W(F(k, 10)) <= 1 and abs(W(F(k, 10)) - F(k, 10)) <= F(1, n)
                                for k in range(11))

# 演習 c1：鋸歯を足すと、どの点にも急な傾きの相手がある
M, n, eps = 2, 7, F(1, 10)
nodes = [F(1, 5), F(7, 10), F(1, 2)]
L = max(abs(nodes[j + 1] - nodes[j]) * M for j in range(M))


def p(t):
    j = min(int(t * M), M - 1)
    return nodes[j] + (nodes[j + 1] - nodes[j]) * (t * M - j)


def phi(t):
    frac = t - (t.numerator // t.denominator)
    return 2 * min(frac, 1 - frac)


N = M
while not eps * N > L + n:
    N += M
g1 = lambda t: p(t) + eps / 2 * phi(N * t)
for k in range(0, 1001):
    t = F(k, 1000)
    j = min((t * 2 * N).numerator // (t * 2 * N).denominator, 2 * N - 1)
    lo, hi = F(j, 2 * N), F(j + 1, 2 * N)
    s = hi if t != hi else lo
    assert abs(g1(s) - g1(t)) > n * abs(s - t)
    assert 0 <= g1(t) - p(t) <= eps / 2

# 演習 d1(3)：t^{a/2} は指数 a のヘルダー球に入らない
for a in (0.3, 0.5, 1.0):
    assert (1e-12) ** (a / 2) / (1e-12) ** a > 50

# 図の折れ線（解答の図）：p + 鋸歯 の節点
pf = lambda t: 0.2 + t if t <= 0.5 else 0.7 - 0.4 * (t - 0.5)
for k in range(17):
    t = k / 16
    v = pf(t) + (0.2 if k % 2 else 0.0)
    fig = [0.2, .4625, .325, .5875, .45, .7125, .575, .8375, .7, .875, .65, .825, .6, .775, .55, .725, .5]
    assert isclose(v, fig[k], abs_tol=1e-9), (k, v, fig[k])

print("check_ch06: all assertions passed")
