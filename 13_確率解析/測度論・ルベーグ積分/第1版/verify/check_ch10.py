"""第10章（R の上の微分論）の数値、有限の例、恒等式の検算。乱数は使わない。不一致なら非0で終わる。"""
import itertools
import math
from fractions import Fraction as Q


def close(a, b, tol):
    assert abs(a - b) <= tol, (a, b)


# ---- 指示関数の極大関数（例10の max） ----
def avg01(x, r):
    return max(0.0, min(x + r, 1.0) - max(x - r, 0.0)) / (2 * r)


def Mf_formula(x):
    if x > 1:
        return 1 / (2 * x)
    if x < 0:
        return 1 / (2 * (1 - x))
    return 0.5 if x in (0, 1) else 1.0


for x in [-3.0, -0.5, 0.0, 0.2, 0.5, 0.9, 1.0, 1.3, 2.0, 7.0]:
    rs = [k * 0.001 for k in range(1, 20001)]
    close(max(avg01(x, r) for r in rs), Mf_formula(x), 2e-3)

for t in [Q(1, 4), Q(1, 10), Q(2, 5)]:
    lo, hi = 1 - 1 / (2 * t), 1 / (2 * t)
    assert hi - lo == 1 / t - 1
    assert hi - lo <= 3 / t
    assert Mf_formula(float(hi) - 1e-9) > t > Mf_formula(float(hi) + 1e-9)
assert (Q(1) / Q(1, 4) - 1, 3 / Q(1, 4)) == (3, 12)

# ---- 被覆補題：格子点を端点とする区間の族を全探索 ----
ivs = [(a, b) for a in range(0, 7) for b in range(a + 1, 7)]
disjoint = lambda I, J: I[1] <= J[0] or J[1] <= I[0]
triple = lambda I: (I[0] - (I[1] - I[0]), I[1] + (I[1] - I[0]))


def covered(I, union):
    pos = I[0]
    for a, b in sorted(union):
        if a <= pos < b:
            pos = b
        # 開区間の和：端点の重なりは3倍区間では内部になる
    return pos >= I[1]


count = 0
for m in (1, 2, 3, 4):
    for fam in itertools.combinations(ivs, m):
        rest = sorted(fam, key=lambda I: -(I[1] - I[0]))
        chosen = []
        for I in rest:
            if all(disjoint(I, J) for J in chosen):
                chosen.append(I)
        for I in fam:
            # 選ばれた区間の1つの3倍に含まれる（証明の主張そのもの）
            assert any(triple(J)[0] <= I[0] and I[1] <= triple(J)[1] for J in chosen), (fam, chosen)
        count += 1
assert count > 7000


# ---- カントール関数：C_n の区間での増分と長さ ----
def cantor_intervals(n):
    ivs_ = [(Q(0), Q(1))]
    for _ in range(n):
        ivs_ = [J for a, b in ivs_ for J in ((a, a + (b - a) / 3), (b - (b - a) / 3, b))]
    return ivs_


def cantor(x, depth=60):
    """x は Fraction。3進展開で値を計算する。"""
    val, w = Q(0), Q(1, 2)
    for _ in range(depth):
        x *= 3
        d = math.floor(x)
        if x == 3:
            return val + 2 * w
        x -= d
        if d == 1:
            return val + w
        if d == 2:
            val += w
        w /= 2
        if x == 0:
            break
    return val


for n in range(1, 8):
    js = cantor_intervals(n)
    assert len(js) == 2**n and sum(b - a for a, b in js) == Q(2, 3) ** n
    assert all(cantor(b) - cantor(a) == Q(1, 2**n) for a, b in js)
    assert sum(cantor(b) - cantor(a) for a, b in js) == 1
# 図の折れ線の節点（第3段階）
nodes = [(0, 0), (1, .125), (2, .125), (3, .25), (6, .25), (7, .375), (8, .375), (9, .5),
         (18, .5), (19, .625), (20, .625), (21, .75), (24, .75), (25, .875), (26, .875), (27, 1)]
assert all(float(cantor(Q(k, 27))) == v for k, v in nodes)
assert cantor(Q(3) ** -5) == Q(1, 32)


# ---- x sin(1/x) と x^2 sin(1/x^2) ----
def xk(k):
    return 1 / ((k + 0.5) * math.pi)


for k, pt in zip(range(1, 6), [(.21221, -.21221), (.12732, .12732), (.09095, -.09095),
                                (.07074, .07074), (.05787, -.05787)]):
    close(xk(k), pt[0], 1e-5)
    close(xk(k) * math.sin(1 / xk(k)), pt[1], 1e-5)
prev = 0.0
for n in (10**2, 10**4, 10**6):
    s = sum(xk(k) + xk(k + 1) for k in range(1, n))
    low = sum(2 / ((k + 1.5) * math.pi) for k in range(1, n))
    assert s >= low and s > prev + 2
    prev = s
for k in range(1, 50):
    y = ((k + .5) * math.pi) ** -.5
    close(y * y * math.sin(1 / y**2), (-1) ** k * y * y, 1e-12)
assert ((1.5) * math.pi) ** -.5 < 1


# ---- 例題 10-sin：V, U, W ----
def Vsin(x):
    if x <= math.pi / 2:
        return math.sin(x)
    if x <= 3 * math.pi / 2:
        return 2 - math.sin(x)
    return 4 + math.sin(x)


M = 40000  # 4 の倍数なので、折り返し点が分点に入る
grid = [2 * math.pi * i / M for i in range(M + 1)]
acc = 0.0  # 分点までの分割和
prevU = prevW = 0.0
for i, x in enumerate(grid):
    if i:
        acc += abs(math.sin(x) - math.sin(grid[i - 1]))
    close(acc, Vsin(x), 1e-8)
    U, W = (Vsin(x) + math.sin(x)) / 2, (Vsin(x) - math.sin(x)) / 2
    close(U + W, Vsin(x), 1e-12)
    close(U - W, math.sin(x), 1e-12)
    assert U >= prevU - 1e-12 and W >= prevW - 1e-12
    prevU, prevW = U, W
    # 本文の区間ごとの式
    if x <= math.pi / 2:
        ue, we = math.sin(x), 0.0
    elif x <= 3 * math.pi / 2:
        ue, we = 1.0, 1 - math.sin(x)
    else:
        ue, we = 2 + math.sin(x), 2.0
    close(U, ue, 1e-12)
    close(W, we, 1e-12)
close(acc, 4, 1e-8)


# ---- 例題 10-mix：跳びと密度 ----
def Fmix(x):
    if x < 0:
        return Q(0)
    if x < Q(1, 2):
        return x * x
    return x if x < 1 else Q(1)


def dFmix(x):
    if 0 < x < Q(1, 2):
        return 2 * x
    return Q(1) if Q(1, 2) < x < 1 else Q(0)


def int_dF(x, n=200):
    """[0,x] 上の F' の積分。1/2 で区切った中点和は、1次式なので厳密。"""
    total = Q(0)
    for lo, hi in ((Q(0), Q(1, 2)), (Q(1, 2), Q(1))):
        hi = min(hi, x)
        if hi > lo:
            step = (hi - lo) / n
            total += sum(dFmix(lo + (k + Q(1, 2)) * step) for k in range(n)) * step
    return total


jump = Fmix(Q(1, 2)) - (Q(1, 2)) ** 2
assert jump == Q(1, 4) and int_dF(Q(1)) == Q(3, 4) and jump + int_dF(Q(1)) == 1
for x in [Q(k, 20) for k in range(-4, 25)]:
    Fd = Q(1) if x >= Q(1, 2) else Q(0)
    Fa = Q(4, 3) * int_dF(x)
    assert Q(1, 4) * Fd + Q(3, 4) * Fa == Fmix(x), x

# ---- 演習 B5：H(x) + H(1-x) = 1 ----
assert all(cantor(Q(k, 3**6)) + cantor(1 - Q(k, 3**6)) == 1 for k in range(3**6 + 1))

# ---- 演習 A1 ----
def FA(x):
    return (x - 1) ** 2 if x < 2 else 4 - x


N = 30000
var = sum(abs(FA(3 * (i + 1) / N) - FA(3 * i / N)) for i in range(N))
close(var, 4, 1e-3)
nu_plus = 1 + 1  # 密度 2(x-1) の (1,2) 上の積分 1 と点2の質量 1
nu_minus = 1 + 1
assert nu_plus + nu_minus == 4 and nu_plus - nu_minus == FA(3) - FA(0) == 0
int_dF = sum((2 * (x - 1) if x < 2 else -1) * 3 / N for x in (3 * (i + .5) / N for i in range(N)))
close(int_dF, -1, 1e-3)

# ---- 演習 A2 ----
for c in [-1, 0, 0.3, 0.5, 1, 4]:
    assert (abs(c) + abs(1 - c)) / 2 >= 0.5

# ---- 演習 B4 ----
for t in [1.0, 1.7, 3.0]:
    S = lambda u: math.exp(-u) * (0.5 if u >= 1 else 1)
    atom = (math.exp(-1) - S(1)) / math.exp(-1)
    close(atom, 0.5, 1e-12)
    Lam = t + atom
    close(Lam, t + 0.5, 1e-12)
    close(-math.log(S(t)), t + math.log(2), 1e-12)
    close(math.exp(-t) * (1 - atom), S(t), 1e-12)
close(math.log(2), 0.6931, 5e-5)

# ---- 演習 B5 ----
# カントール分布の平均と分散：Y = (Y' + 2B)/3 の固定点
mean = Q(1, 2)
assert (mean + 2 * Q(1, 2)) / 3 == mean
vC = Q(1, 8)
assert vC / 9 + Q(4, 9) * Q(1, 4) == vC
# 第12段階の離散近似でも確認
pts = [a + (b - a) / 2 for a, b in cantor_intervals(12)]
m2 = sum((p - Q(1, 2)) ** 2 for p in pts) / len(pts)
close(float(m2), 0.125, 1e-5)
assert Q(1, 2) * Q(1, 12) + Q(1, 4) * vC == Q(7, 96)
assert Q(1, 4) * Q(1, 2) + Q(1, 2) * Q(1, 2) + Q(1, 4) * Q(1, 2) == Q(1, 2)

# ---- 演習 C1（指示関数、p=2） ----
norm2 = 1 + 2 * Q(1, 4)  # [0,1] 上の 1 と、両側の 1/(4x^2) の積分 1/4
p = 2
assert norm2 == Q(3, 2) and norm2 <= Q(3 * p * 2**p, p - 1)
assert Q(6 * p * 2 ** (p - 1), p - 1) == Q(3 * p * 2**p, p - 1)


# ---- 演習 C4 ----
def dyadic_values(pp, n):
    vals = [Q(0), Q(1)]
    for _ in range(n):
        left = [pp * v for v in vals]
        right = [pp + (1 - pp) * v for v in vals]
        vals = left + right[1:]
    return vals


for pp in (Q(1, 3), Q(4, 5)):
    n = 8
    v = dyadic_values(pp, n)
    assert len(v) == 2**n + 1 and all(a < b for a, b in zip(v, v[1:]))
    v7 = dyadic_values(pp, n - 1)
    for j in range(2**n):
        parent = (v7[j // 2 + 1] - v7[j // 2]) * 2 ** (n - 1)
        child = (v[j + 1] - v[j]) * 2**n
        assert child / parent in (2 * pp, 2 * (1 - pp))
    half = 2 ** (n - 1)
    assert all(v[j] == pp * v7[j] for j in range(half + 1))
    assert all(v[half + j] == pp + (1 - pp) * v7[j] for j in range(half + 1))

# ---- 反例（局所可積分でない関数）：和の有限性の評価 ----
assert sum(Q(n**4, 2**n) for n in range(1, 80)) < 151

print("check_ch10: OK")

# ---- 系の (H3) を外す例：A の区間は互いに素で、0 の密度は 0 ----
A = [(Q(1, 2**n), Q(1, 2**n) + Q(1, 4**n)) for n in range(1, 40)]
assert all(b2 < a1 for (a1, _), (_, b2) in zip(A, A[1:]))
for m in range(1, 20):
    r = Q(1, 2**m)
    mass = sum(b - a for a, b in A if a < r)
    assert mass <= Q(4, 3) * r**2 and mass / (2 * r) <= Q(2, 3) * r
for n in range(1, 20):
    h = Q(2, 2**n)
    a, b = A[n - 1]
    assert -h <= a < b <= h
# 被覆補題の例
assert triple((1, 4)) == (-2, 7)
print("check_ch10 (追加分): OK")
