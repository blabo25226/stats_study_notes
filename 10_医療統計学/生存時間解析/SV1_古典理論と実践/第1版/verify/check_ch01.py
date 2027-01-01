"""SV1 第1章の本文と解答の数値・恒等式の検算。不一致なら AssertionError で非0終了する。"""
from fractions import Fraction as Fr
from math import exp, log, sqrt
from itertools import product


def near(a, b, tol):
    assert abs(a - b) <= tol, (a, b)


# 例「二つの時点だけで死亡する分布」
haz = [Fr(1, 2), Fr(1)]
assert sum(haz) == Fr(3, 2)
assert [1 - haz[0], (1 - haz[0]) * (1 - haz[1])] == [Fr(1, 2), 0]
near(exp(-0.5), 0.6065, 5e-5)
near(exp(-1.5), 0.2231, 5e-5)


# 例「見込みとの差の和」：小さい有限の場合を全数列挙する
def mart_check(n, pT, pCs):
    """pT: {時点番号 or None(=∞): 確率}（全員同じ）。pCs: 個体ごとの打ち切り分布。"""
    m = 3
    INF = m + 1
    EM = EM2 = Fr(0)
    En = [Fr(0)] * m
    for Ts in product(pT.items(), repeat=n):
        for Cs in product(*[c.items() for c in pCs]):
            pr = Fr(1)
            for _, p in Ts + Cs:
                pr *= p
            obs = []
            for (t, _), (c, _) in zip(Ts, Cs):
                assert min(t, c) < INF  # (K1) 観測時刻は有限
                obs.append((min(t, c), t <= c))
            M = Fr(0)
            for k in range(1, m + 1):
                nk = sum(1 for y, _ in obs if y >= k)
                dk = sum(1 for y, d in obs if y == k and d)
                tail = sum(p for t, p in pT.items() if t >= k)
                lam = pT.get(k, 0) / tail if tail else 0
                M += dk - nk * lam
                En[k - 1] += pr * nk
            EM += pr * M
            EM2 += pr * M * M
    var = Fr(0)
    for k in range(1, m + 1):
        tail = sum(p for t, p in pT.items() if t >= k)
        lam = pT.get(k, 0) / tail if tail else 0
        var += lam * (1 - lam) * En[k - 1]
    assert EM == 0 and EM2 == var, (EM, EM2, var)


pT = {1: Fr(1, 5), 2: Fr(3, 10), 3: Fr(1, 4), 4: Fr(1, 4)}
pC1 = {1: Fr(1, 3), 2: Fr(1, 6), 3: Fr(1, 2)}
pC2 = {2: Fr(1, 2), 3: Fr(1, 2)}
mart_check(3, pT, [pC1, pC2, pC1])
mart_check(2, {1: Fr(1, 2), 2: Fr(1, 2)}, [pC1, pC2])  # 後の時点で誰も残らない場合


# 例「二つの型の混合」
def mix(t, p, a, b):
    S = p * exp(-a * t) + (1 - p) * exp(-b * t)
    pi = p * exp(-a * t) / S
    return S, pi, a * pi + b * (1 - pi)


for p, a, b in [(0.5, 1.0, 3.0), (0.2, 4.0, 0.5), (0.9, 0.3, 0.7)]:
    for t in [0.1, 0.7, 2.0]:
        h = 1e-5
        S, pi, lam = mix(t, p, a, b)
        near(-(mix(t + h, p, a, b)[0] - mix(t - h, p, a, b)[0]) / (2 * h) / S, lam, 1e-7)
        near((mix(t + h, p, a, b)[2] - mix(t - h, p, a, b)[2]) / (2 * h), -(a - b) ** 2 * pi * (1 - pi), 1e-6)
assert mix(0, 0.5, 1, 3)[2] == 2
near(exp(-1), 0.3679, 5e-5)
near(exp(-3), 0.0498, 5e-5)
near(0.3679 / (0.3679 + 0.0498), 0.881, 5e-4)
near(0.881 + 3 * 0.119, 1.24, 5e-3)
near(mix(1, 0.5, 1, 3)[2], 1.24, 5e-3)

# A1
S = lambda t: 1 / (1 + t)
assert S(1) == 0.5 and S(3) / S(1) == 0.5
near(-(S(2 + 1e-6) - S(2 - 1e-6)) / 2e-6, 1 / 9, 1e-8)


# A2
def km_na(data):
    out, s, h = {}, Fr(1), Fr(0)
    for t in sorted({t for t, d in data if d}):
        n = sum(1 for u, _ in data if u >= t)
        d = sum(1 for u, e in data if u == t and e)
        s *= 1 - Fr(d, n)
        h += Fr(d, n)
        out[t] = (n, d, s, h)
    return out


r = km_na([(2, 1), (3, 0), (4, 1), (4, 1), (7, 0), (9, 1)])
assert [(t, v[0], v[1], v[2]) for t, v in r.items()] == [(2, 6, 1, Fr(5, 6)), (4, 4, 2, Fr(5, 12)), (9, 1, 1, 0)]
assert r[4][3] == Fr(2, 3)
assert exp(-2 / 3) > 5 / 12

# A3
data = [(1, 1, 1), (4, 1, 1), (6, 0, 1), (2, 1, 0), (3, 0, 0), (5, 1, 0)]
U = V = Fr(0)
rows = []
for t in sorted({t for t, d, _ in data if d}):
    n1 = sum(1 for u, _, g in data if u >= t and g == 1)
    n0 = sum(1 for u, _, g in data if u >= t and g == 0)
    d1 = sum(1 for u, d, g in data if u == t and d and g == 1)
    n = n1 + n0
    E = Fr(n1, n)
    v = Fr(n1 * n0, n * n)
    rows.append((t, n1, n0, d1, E, v))
    U += d1 - E
    V += v
assert rows == [(1, 3, 3, 1, Fr(1, 2), Fr(1, 4)), (2, 2, 3, 0, Fr(2, 5), Fr(6, 25)),
                (4, 2, 1, 1, Fr(2, 3), Fr(2, 9)), (5, 1, 1, 0, Fr(1, 2), Fr(1, 4))]
assert U == Fr(-1, 15) and V == Fr(433, 450) and U * U / V == Fr(2, 433)
near(float(U * U / V), 0.0046, 5e-5)

# A4
obs = [(2, 1), (5, 0), (3, 1), (8, 0), (2, 1)]
d, W = sum(e for _, e in obs), sum(t for t, _ in obs)
assert (d, W) == (3, 20)
lam = d / W
ll = lambda x: d * log(x) - x * W
assert ll(lam) > ll(lam * 1.001) and ll(lam) > ll(lam * 0.999)
near(lam / sqrt(d), 0.0866, 5e-5)
near(log(2), 0.6931, 5e-5)
near(log(2) / lam, 4.62, 5e-3)
near(log(2) / lam / sqrt(d), 2.67, 5e-3)
near(4.62 / sqrt(3), 2.67, 5e-3)

# A5
assert abs(0.81 ** 0.5 - 0.9) < 1e-12


def logpl(b):
    th = exp(b)
    return log(th / (2 * th + 1)) + log(1 / (1 + th)) + log(th / th)


h = 1e-4
near((logpl(h) - logpl(-h)) / (2 * h), -1 / 6, 1e-7)
near(-(logpl(h) - 2 * logpl(0) + logpl(-h)) / h ** 2, 17 / 36, 1e-5)
assert Fr(-1, 6) ** 2 / Fr(17, 36) == Fr(1, 17)
near(1 / 17, 0.059, 5e-4)

# 考え方C：2状態の連鎖で λ(t) = -S'(t)/S(t) = E[k(X_t) | T>t] を確かめる
def chain(t, steps=2000):
    """p(t,x) = P(T>t, X_t=x) を前向き方程式 p' = Q^T p - k p の RK4 で解く。"""
    a, b, k0, k1 = 0.7, 0.4, 0.2, 1.5  # 推移率 0->1, 1->0 と消滅率
    p = [0.6, 0.4]
    dt = t / steps

    def f(q):
        return [-a * q[0] + b * q[1] - k0 * q[0], a * q[0] - b * q[1] - k1 * q[1]]

    for _ in range(steps):
        s1 = f(p)
        s2 = f([p[i] + dt / 2 * s1[i] for i in range(2)])
        s3 = f([p[i] + dt / 2 * s2[i] for i in range(2)])
        s4 = f([p[i] + dt * s3[i] for i in range(2)])
        p = [p[i] + dt / 6 * (s1[i] + 2 * s2[i] + 2 * s3[i] + s4[i]) for i in range(2)]

    # 後ろ向き方程式 u' = Q u - diag(k) u, u(0) = 1
    def g(u):
        return [-a * u[0] + a * u[1] - k0 * u[0], b * u[0] - b * u[1] - k1 * u[1]]

    u = [1.0, 1.0]
    for _ in range(steps):
        s1 = g(u)
        s2 = g([u[i] + dt / 2 * s1[i] for i in range(2)])
        s3 = g([u[i] + dt / 2 * s2[i] for i in range(2)])
        s4 = g([u[i] + dt * s3[i] for i in range(2)])
        u = [u[i] + dt / 6 * (s1[i] + 2 * s2[i] + 2 * s3[i] + s4[i]) for i in range(2)]
    S = 0.6 * u[0] + 0.4 * u[1]
    near(S, p[0] + p[1], 1e-9)
    return S, (k0 * p[0] + k1 * p[1]) / S


for t0 in (0.3, 1.0, 2.5):
    e = 1e-4
    near(-(chain(t0 + e)[0] - chain(t0 - e)[0]) / (2 * e) / chain(t0)[0], chain(t0)[1], 1e-6)

print("check_ch01: OK")
