"""SV1 第12章の本文と解答の数値・反例・恒等式の検算。不一致なら AssertionError で非0終了する。"""
from fractions import Fraction as Fr
from math import exp, log, sqrt, pi, inf
import itertools
import random


def turnbull(iv):
    """区間 (L,R] の組から、ターンブル区間と alpha を返す。"""
    ls = {a for a, _ in iv}
    rs = {b for _, b in iv}
    pts = ls | rs
    js = sorted((u, v) for u in ls for v in rs if u < v and not any(u < x < v for x in pts))
    al = [[1 if (a <= u and v <= b) else 0 for u, v in js] for a, b in iv]
    # 補題(1)：含むか交わらないか
    for (a, b), row in zip(iv, al):
        for (u, v), x in zip(js, row):
            assert x == 1 or v <= a or u >= b
    return js, al


def q_of(al, p):
    return [sum(a * b for a, b in zip(row, p)) for row in al]


def lik(al, p):
    out = 1
    for q in q_of(al, p):
        out *= q
    return out


def rho(al, p):
    q = q_of(al, p)
    n = len(al)
    return [sum(Fr(row[j]) / qi for row, qi in zip(al, q)) / n for j in range(len(p))]


def em(al, p):
    return [a * b for a, b in zip(p, rho(al, p))]


F = Fr
third = [F(1, 3)] * 3

# 例題 12.1
iv = [(0, 2), (0, 2), (1, 3), (2, inf), (3, inf), (3, inf)]
js, al = turnbull(iv)
assert js == [(1, 2), (2, 3), (3, inf)]
p1 = em(al, third)
p2 = em(al, p1)
assert p1 == [F(5, 12), F(1, 6), F(5, 12)]
assert p2 == [F(19, 42), F(2, 21), F(19, 42)]
mle = [F(1, 2), F(0), F(1, 2)]
assert rho(al, mle) == [1, F(2, 3), 1]
assert lik(al, mle) == F(1, 64) and lik(al, third) == F(4, 729)
assert round(float(F(1, 64)), 4) == 0.0156 and round(float(F(4, 729)), 4) == 0.0055
# 演習B3：RMST(3) の範囲と中点代入
lo = F(1, 2) * 1 + F(1, 2) * 3
hi = F(1, 2) * 2 + F(1, 2) * 3
assert (lo, hi) == (2, F(5, 2)) and F(1, 2) * F(3, 2) + F(1, 2) * 3 == F(9, 4)

# 反例 自己無撞着だが最大でない
iv = [(0, 1), (4, 5), (0, 3), (0, 3), (2, 5), (2, 5)]
js, al = turnbull(iv)
assert js == [(0, 1), (2, 3), (4, 5)]
assert al == [[1, 0, 0], [0, 0, 1], [1, 1, 0], [1, 1, 0], [0, 1, 1], [0, 1, 1]]
sc = [F(1, 2), F(0), F(1, 2)]
assert em(al, sc) == sc and rho(al, sc) == [1, F(4, 3), 1]
assert lik(al, sc) == F(1, 64) and lik(al, third) == F(16, 729)
assert rho(al, third) == [1, 1, 1]
assert round(16 / 729, 4) == 0.0219

# 演習A1・B1
iv = [(0, 2), (1, 4), (3, 5), (3, inf), (4, inf)]
js, al = turnbull(iv)
assert js == [(1, 2), (3, 4), (4, 5)]
assert al == [[1, 0, 0], [1, 1, 0], [0, 1, 1], [0, 1, 1], [0, 0, 1]]
assert q_of(al, third) == [F(1, 3), F(2, 3), F(2, 3), F(2, 3), F(1, 3)]
assert em(al, third) == [F(3, 10), F(3, 10), F(2, 5)]
sc = [F(2, 5), F(0), F(3, 5)]
assert em(al, sc) == sc and rho(al, sc)[1] == F(7, 6)
best = [F(1, 3), F(1, 6), F(1, 2)]
assert rho(al, best) == [1, 1, 1]


def gcm(n, r):
    """定理の作り方どおりに傾きを返す。"""
    N = [0] + list(itertools.accumulate(n))
    R = [0] + list(itertools.accumulate(r))
    out, k0, th = [], 0, []
    while k0 < len(n):
        sl = [(F(R[k] - R[k0], N[k] - N[k0]), k) for k in range(k0 + 1, len(n) + 1)]
        m = min(s for s, _ in sl)
        k1 = max(k for s, k in sl if s == m)
        out += [m] * (k1 - k0)
        th.append(m)
        k0 = k1
    assert all(a < b for a, b in zip(th, th[1:]))
    return out


n, r = [4, 5, 5, 4, 6, 4], [1, 0, 2, 3, 2, 4]
assert gcm(n, r) == [F(1, 9), F(1, 9), F(2, 5), F(1, 2), F(1, 2), 1]
assert list(itertools.accumulate(n)) == [4, 9, 14, 18, 24, 28]
assert list(itertools.accumulate(r)) == [1, 1, 3, 6, 8, 12]
assert gcm([5, 5, 10, 5, 5], [2, 1, 6, 2, 5]) == [F(3, 10), F(3, 10), F(8, 15), F(8, 15), 1]

# 定理の性質を乱数データで（小さい例の総当たりの点検）
rng = random.Random(12)


def logphi(n, r, y):
    s = 0.0
    for nk, rk, yk in zip(n, r, y):
        for c, q in ((rk, yk), (nk - rk, 1 - yk)):
            if c:
                if q <= 0:
                    return -inf
                s += c * log(q)
    return s


for _ in range(2000):
    K = rng.randint(1, 6)
    n = [rng.randint(1, 5) for _ in range(K)]
    r = [rng.randint(0, x) for x in n]
    yh = gcm(n, r)
    assert sum(a * b for a, b in zip(n, yh)) == sum(r)
    y = sorted(rng.random() for _ in range(K))
    assert logphi(n, r, y) <= logphi(n, r, [float(v) for v in yh]) + 1e-10
    h = [F(a, b) for a, b in zip(r, n)]
    yf = sorted(F(rng.randint(0, 20), 20) for _ in range(K))
    lhs = sum(a * (b - c) ** 2 for a, b, c in zip(n, h, yf))
    rhs = sum(a * ((b - d) ** 2 + (d - c) ** 2) for a, b, c, d in zip(n, h, yf, yh))
    assert lhs >= rhs

# ターンブル区間：alpha の列は一次独立、NPMLE はターンブル区間の外に置くより大きい、EM は単調
for _ in range(1500):
    iv = []
    for _ in range(rng.randint(1, 7)):
        a = rng.randint(0, 6)
        b = rng.choice([x for x in range(a + 1, 8)] + [inf])
        iv.append((a, b))
    js, al = turnbull(iv)
    m = len(js)
    assert 1 <= m <= len(iv) and all(any(row) for row in al)
    for k, (u, v) in enumerate(js):
        i = next(i for i, (a, b) in enumerate(iv) if b == v)
        assert al[i][k] == 1 and not any(al[i][k + 1:])
    p = [F(1, m)] * m
    for _ in range(3):
        new = em(al, p)
        assert sum(new) == 1 and lik(al, new) >= lik(al, p)
        p = new
    # 任意の分布（小区間ごとの質量）の尤度は、移し替えで下がらない
    pts = sorted({x for ab in iv for x in ab if 0 < x < inf})
    cells = list(zip([0] + pts, pts + [inf]))
    w = [F(rng.randint(1, 9)) for _ in cells]
    w = [x / sum(w) for x in w]
    moved = [F(0)] * m
    for (t, s), mass in zip(cells, w):
        if (t, s) in js:
            moved[js.index((t, s))] += mass
            continue
        M = [(a, b) for a, b in iv if a <= t and s <= b]
        if M:
            lo_, hi_ = max(a for a, _ in M), min(b for _, b in M)
            j = next(j for j, (u, v) in enumerate(js) if lo_ <= u and v <= hi_)
        else:
            j = 0
        moved[j] += mass
    before = 1
    for a, b in iv:
        before *= sum(mass for (t, s), mass in zip(cells, w) if a <= t and s <= b)
    after = lik(al, moved)
    assert after >= before
    if any((t, s) not in js for t, s in cells):
        assert after > before

# 反例 中点代入
prob = [F(4, 10), F(3, 10), F(2, 10), F(1, 10)]
mids = [F(1, 2), F(3, 2), F(5, 2), F(7, 2)]
assert sum(a * b for a, b in zip(prob, mids)) == F(3, 2)
assert sum(a for a, b in zip(prob, mids) if b > 1) == F(6, 10)

# 演習B2（付表の値）
assert abs(2.3026 * (0.7782 - 1) - (-0.5107)) < 5e-5
assert round(-(-0.5107) / 2, 3) == 0.255 and round(-log(0.6) / 2, 3) == 0.255
var = 0.4 / (50 * 4 * 0.6)
assert round(var, 6) == 0.003333 and round(sqrt(var), 3) == 0.058

# 演習B4
pc = lambda c: (0.25 * exp(-c / 2)) / (0.25 * exp(-c / 2) + exp(-2 * c))
assert abs(pc(1.0) - 1 / (1 + 4 / 4.4817)) < 1e-4 and round(pc(1.0), 3) == 0.528
assert round(pc(2.0), 3) == 0.834 and round(pc(1e-9), 3) == 0.2
assert round(1 - exp(-1), 3) == 0.632 and round(1 - exp(-2), 3) == 0.865
assert abs(2.7183 * 1.6487 - 4.4817) < 1e-4

# 演習C2：min(Z,0) の積率（数値積分）
h = 1e-4
phi0 = 1 / sqrt(2 * pi)
mom = [0.0, 0.0, 0.0]
x = h / 2
while x < 12:
    d = exp(-x * x / 2) * phi0 * h
    for k in range(3):
        mom[k] += x ** (k + 1) * d
    x += h
assert abs(mom[0] - phi0) < 1e-6 and abs(mom[1] - 0.5) < 1e-6 and abs(mom[2] - 2 * phi0) < 1e-6
k3 = mom[2] - 3 * mom[0] * mom[1] + 2 * mom[0] ** 3
assert abs(k3 - phi0 * (0.5 + 2 * phi0 ** 2)) < 1e-6 and k3 > 0

# 演習D1：F(t0)=theta0 の制約は、左右のデータを別々に単調回帰してから切る
def clipped(h1, h2, th):
    return (min(h1, th), max(h2, th))


n, r = [1, 1], [1, 0]
assert gcm(n, r) == [F(1, 2), F(1, 2)]
good = clipped(1.0, 0.0, 0.9)
assert good == (0.9, 0.9) and round(logphi(n, r, good), 2) == -2.41
assert round(logphi(n, r, (0.5, 0.9)), 2) == -3.0
for _ in range(500):
    K = rng.randint(2, 6)
    cut = rng.randint(1, K - 1)
    n = [rng.randint(1, 5) for _ in range(K)]
    r = [rng.randint(0, x) for x in n]
    th = rng.randint(1, 9) / 10
    yc = [min(float(v), th) for v in gcm(n[:cut], r[:cut])] + [max(float(v), th) for v in gcm(n[cut:], r[cut:])]
    y = sorted(rng.random() for _ in range(K))
    y = [min(v, th) for v in y[:cut]] + [max(v, th) for v in y[cut:]]
    z = [(1 - 1e-3) * a + 1e-3 * b for a, b in zip(yc, y)]
    best = logphi(n, r, yc)
    assert logphi(n, r, y) <= best + 1e-10 and logphi(n, r, z) <= best + 1e-10

print("check_ch12: all passed")
