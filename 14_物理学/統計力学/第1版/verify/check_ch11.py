"""第11章の本文と解答の数値・恒等式・反例を、式を写さない別の方法でも確かめる."""
import itertools
import math

import numpy as np

log, cosh, tanh = math.log, math.cosh, math.tanh
S = (-1, 1)


def close(a, b, tol=1e-9, msg=""):
    assert abs(a - b) <= tol * max(1.0, abs(b)), (a, b, msg)


def Z_ring(N, K, h=0.0):
    """全配置の総当たり."""
    s = np.array(list(itertools.product(S, repeat=N)))
    E = K * (s * np.roll(s, -1, axis=1)).sum(axis=1) + h * s.sum(axis=1)
    return float(np.exp(E).sum()), s, np.exp(E)


# 定理11 (1次元) と磁場
for K, h in [(1.0, 0.0), (-0.7, 0.0), (0.4, 0.3), (1.0, 1.0), (0.2, -1.3)]:
    p, q = cosh(2 * K + h), cosh(2 * K - h)
    Kp = 0.25 * log(p * q / cosh(h) ** 2)
    hp = h + 0.5 * log(p / q)
    c = log(2) + 0.25 * log(p * q * cosh(h) ** 2)
    for N in (4, 6, 8, 10):
        close(Z_ring(N, K, h)[0], math.exp(c * N / 2) * Z_ring(N // 2, Kp, hp)[0])
    if h == 0:
        close(Kp, 0.5 * log(cosh(2 * K)))
        close(tanh(Kp), tanh(K) ** 2)
close(0.25 * log(cosh(3) * cosh(1) / cosh(1) ** 2), 0.4689, 1e-4)


def psi_exact(K, h=0.0):
    T = np.array([[math.exp(K + h), math.exp(-K)], [math.exp(-K), math.exp(K - h)]])
    return log(max(np.linalg.eigvalsh(T)))


# 表と誤差の式
K, part = 1.0, 0.0
table = [(1.0, 0.677824, 1.024398), (0.662501, 0.521604, 1.111913), (0.350061, 0.403410, 1.126122),
         (0.113672, 0.352979, 1.126923), (0.012812, 0.346656, 1.126928)]
for n, (Kn, gn, psin) in enumerate(table):
    close(K, Kn, 2e-6)
    g = 0.5 * log(2) + 0.25 * log(cosh(2 * K))
    close(g, gn, 2e-6)
    part += g / 2**n
    close(part + log(2) / 2 ** (n + 1), psin, 2e-6)
    K = 0.5 * log(cosh(2 * K))
    close(psi_exact(1.0) - (part + log(2) / 2 ** (n + 1)), log(cosh(K)) / 2 ** (n + 1), 1e-9)
close(psi_exact(1.0), 1.126928, 1e-6)
close(math.e**2 + math.e**-2, 7.524, 1e-3)

# 相関長の関数方程式と反例
F = lambda x: (1 + 0.5 * math.sin(2 * math.pi * log(log(1 / x)) / log(2))) / log(1 / x)
for x in (0.01, 0.3, 0.9):
    close(F(x * x), F(x) / 2)
    assert F(x) > 0
assert abs(F(0.3) * log(1 / 0.3) - 1) > 0.05

# 2次元の係数: 16通りを積の基底へ展開する
for K in (0.3, 1.0, -0.8, 2.5):
    conf = np.array(list(itertools.product(S, repeat=4)))
    w = np.log(2 * np.cosh(K * conf.sum(axis=1)))
    coef = {sub: float((w * np.prod(conf[:, list(sub)], axis=1)).mean())
            for r in range(5) for sub in itertools.combinations(range(4), r)}
    c4, c2 = log(cosh(4 * K)), log(cosh(2 * K))
    close(coef[()], log(2) + c4 / 8 + c2 / 2)
    for sub, v in coef.items():
        want = {1: 0.0, 2: c4 / 8, 3: 0.0, 4: c4 / 8 - c2 / 2}.get(len(sub))
        if want is not None:
            close(v, want)
    assert coef[(0, 1)] > 0 and coef[(0, 1, 2, 3)] < 0
    # 蜂の巣 (演習 C2)
    Kp = 0.25 * log(2 * cosh(2 * K) - 1)
    A = (16 * cosh(3 * K) * cosh(K) ** 3) ** 0.25
    for s1, s2, s3 in itertools.product(S, repeat=3):
        close(2 * cosh(K * (s1 + s2 + s3)), A * math.exp(Kp * (s1 * s2 + s2 * s3 + s3 * s1)))


# ミグダル・カダノフ: 二分法と差分
def R(k):
    return 0.5 * log(cosh(4 * k))


def root(f, lo, hi):
    assert f(lo) < 0 < f(hi)
    for _ in range(80):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if f(mid) < 0 else (lo, mid)
    return lo


Ks = root(lambda k: R(k) - k, 0.1, 1.0)
lam = (R(Ks + 1e-6) - R(Ks - 1e-6)) / 2e-6
x = math.exp(2 * Ks)
close(x**3 - x**2 - x - 1, 0.0, 1e-9)
close(Ks, 0.304689, 1e-5)
close(lam, 1.678573, 1e-5)
close(lam, 2 - 2 / x**3, 1e-8)
close(log(lam) / log(2), 0.7472, 1e-4)
close(log(2) / log(lam), 1.338, 3e-4)
close(0.5 * log(1 + math.sqrt(2)), 0.4407, 1e-4)
close(1 / Ks, 3.282, 2e-4)
S2 = lambda k: log(cosh(2 * k))
close(S2(2 * Ks), 2 * Ks)
close(2 * Ks, 0.6094, 1e-4)
for start, want in [(0.25, [0.2169, 0.1684]), (0.35, [0.3829, 0.4421])]:
    k = start
    for v in want:
        k = R(k)
        close(k, v, 3e-4)


# 定理 nu: 厳密な鎖と近似の写像で、log xi / log u の傾き
def slope(xi, u1, u2):
    return (log(xi(u2)) - log(xi(u1))) / (log(u2) - log(u1))


xi_chain = lambda u: -1 / log((1 - u) / (1 + u))
for u in (0.1, 0.01):
    close(xi_chain(u), 2 * xi_chain(2 * u / (1 + u * u)))
    K = -0.5 * log(u)
    close(math.exp(-2 * (0.5 * log(cosh(2 * K)))), 2 * u / (1 + u * u))
close(slope(xi_chain, 1e-4, 1e-6), -1, 1e-5)


def xi_mk(delta):
    """delta = K* - K. 関係式 xi = 2 xi(R) で作る (出口で xi=1)."""
    k, n = Ks - delta, 0.0
    d = delta
    while d < 0.1:
        k = R(k)
        d = Ks - k
        n += 1
    return 2**n


dl = 0.01
vals = [log(xi_mk(dl * lam**-n)) for n in (8, 16)]
close((vals[1] - vals[0]) / (8 * log(lam)), log(2) / log(lam), 2e-3)

# 周辺的な写像: 回数は 1/u0 - 1/delta 以上
for u0 in (0.01, 0.001):
    u, n = u0, 0
    while u < 0.1:
        u, n = u + u * u, n + 1
    assert n >= 1 / u0 - 1 / 0.1

# 危険な関連しない変数の反例と、全縮尺がない反例
xi = lambda u, v: u**-2 / abs(v)
close(xi(0.3, 0.2), 2 * xi(0.6, 0.1))
ps = lambda u: u * u * (1 + 0.5 * math.sin(2 * math.pi * log(abs(u)) / log(2)))
for u in (0.11, 0.7):
    close(ps(u), ps(2 * u) / 4)
assert abs(ps(math.sqrt(2) * 0.7) - 2 * ps(0.7)) > 0.05
# 共鳴の log
lg = lambda u: -u * u * log(abs(u)) / log(2)
for u in (0.05, 0.4):
    close(lg(u) - lg(2 * u) / 4, u * u)


# 固定点ではない安定分布
def Psi(u):
    neg = sum(2.0**j * 2 * math.sin(u * 2.0**-j / 2) ** 2 for j in range(1, 50))
    return neg + sum(2.0**-k * (1 - math.cos(u * 2.0**k)) for k in range(0, 45))


close(2 * Psi(1.7 / 2), Psi(1.7), 1e-8)
close(Psi(math.pi) / math.pi, 2.036, 3e-4)
close(Psi(2 * math.pi / 3) / (2 * math.pi / 3), 2.427, 3e-4)

# 独立な和: 指数分布から始め、2^n 個の和の特性関数とキュムラント
for u in (0.5, 1.5):
    n = 20
    phi = lambda v: np.exp(-1j * v) / (1 - 1j * v)
    close(abs(phi(u * 2 ** (-n / 2)) ** (2**n) - math.exp(-u * u / 2)), 0, 2e-3)
# キュムラント: 離散分布の和を総当たり (2点分布)
def cumulants(vals, probs):
    m = sum(p * v for v, p in zip(vals, probs))
    mu = [sum(p * (v - m) ** r for v, p in zip(vals, probs)) for r in range(5)]
    return m, mu[2], mu[3], mu[4] - 3 * mu[2] ** 2


v, p = [0.0, 1.0], [0.8, 0.2]
vv = [(a + b) / math.sqrt(2) for a in v for b in v]
pp = [a * b for a in p for b in p]
for r, (a, b) in enumerate(zip(cumulants(v, p), cumulants(vv, pp)), start=1):
    close(b, 2 ** (1 - r / 2) * a)
assert 2 * 2 ** (-9 / 2) < 0.1 <= 2 * 2 ** (-8 / 2)

# 間引いた鎖: 周辺分布を総当たり
for K in (0.6, -0.9):
    N = 8
    Z, s, w = Z_ring(N, K)
    marg = {}
    for conf, wt in zip(s, w):
        key = tuple(conf[::2])
        marg[key] = marg.get(key, 0.0) + wt / Z
    Kp = 0.5 * log(cosh(2 * K))
    Z4, s4, w4 = Z_ring(N // 2, Kp)
    for conf, wt in zip(s4, w4):
        close(marg[tuple(conf)], wt / Z4)

# 演習
k1 = 0.5 * log(cosh(1.6))
k2 = 0.5 * log(cosh(2 * k1))
close(k1, 0.4734, 3e-4)
close(k2, 0.1969, 5e-4)
for k, want in [(0.8, 2.442), (k1, 1.221), (k2, 0.611)]:
    close(-1 / log(tanh(k)), want, 1e-3)
# B1: 縮尺3 を総当たり
for K in (0.5, -0.8):
    Kp = math.atanh(tanh(K) ** 3)
    A = 4 * cosh(K) ** 3 / cosh(Kp)
    for M in (2, 3, 4):
        close(Z_ring(3 * M, K)[0], A**M * Z_ring(M, Kp)[0])
# B2: d=3
R3 = lambda k: 0.5 * log(cosh(8 * k))
assert R3(0.065) < 0.065 and R3(0.066) > 0.066
K3 = root(lambda k: R3(k) - k, 0.03, 0.2)
l3 = (R3(K3 + 1e-6) - R3(K3 - 1e-6)) / 2e-6
close(l3, 1.92, 2e-3)
close(log(2) / log(l3), 1.06, 5e-3)
# B3
close(0.5 * log(1.8 / 0.2), 1.0986, 1e-4)
close(0.5 * log(1.64 / 0.36), 0.758, 1e-3)
p, k = 0.13, 3
P = np.array([[1 - p, p], [p, 1 - p]])
close(np.linalg.matrix_power(P, k)[0, 1], (1 - (1 - 2 * p) ** k) / 2)


# C1: 写像の形、微分 (差分)、磁化
def fmap(u, h):
    K = -0.5 * log(u)
    a, b = cosh(2 * K + h), cosh(2 * K - h)
    return math.exp(-0.5 * log(a * b / cosh(h) ** 2)), h + 0.5 * log(a / b)


for u, h in [(0.2, 0.1), (0.5, -0.7)]:
    up, hp = fmap(u, h)
    close(up, 2 * u * cosh(h) / math.sqrt(1 + 2 * u * u * cosh(2 * h) + u**4))
    close(hp, 2 * h + 0.5 * log((1 + u * u * math.exp(-2 * h)) / (1 + u * u * math.exp(2 * h))))
    close(psi_exact(-0.5 * log(u), h), -0.5 * log(u) + log(cosh(h) + math.sqrt(math.sinh(h) ** 2 + u * u)))
    m = (psi_exact(-0.5 * log(u), h + 1e-6) - psi_exact(-0.5 * log(u), h - 1e-6)) / 2e-6
    close(m, math.sinh(h) / math.sqrt(math.sinh(h) ** 2 + u * u), 1e-7)
e = 1e-6
close(fmap(e, 0.0)[0] / e, 2, 1e-6)
close((fmap(e, e)[1] - fmap(e, -e)[1]) / (2 * e), 2, 1e-6)

# ミグダル・カダノフの移動: 横と縦を両方動かした後の次数 (周期境界)
L = 6
deg = {(i, j): 0 for i in range(L) for j in range(L)}
for j in range(0, L, 2):
    for i in range(L):
        for a, b in (((i, j), ((i + 1) % L, j)), ((j, i), (j, (i + 1) % L))):
            deg[a] += 1
            deg[b] += 1
for (i, j), n in deg.items():
    assert n == {0: 4, 1: 2, 2: 0}[i % 2 + j % 2]

# 追加した演習 A4, B4, B5
xa = lambda u: u**-0.5 * (1 + 0.5 * math.sin(2 * math.pi * log(u) / log(4)))
for u in (0.013, 0.2):
    close(xa(u), 2 * xa(4 * u))
    pr = lambda w: -w**3 + w * w * math.sin(2 * math.pi * log(w) / log(2))
    close(pr(u), u**3 + pr(2 * u) / 4)
    for w in (0.3, -0.7, 0.0):
        x1 = lambda a, c: a**-0.5 * (1 + a * c * c)
        x2 = lambda a, c: a**-0.5 + (a**-1.5 * c**-2 if c else 0.0)
        close(x1(u, w), 2 * x1(4 * u, w / 2))
        close(x2(u, w), 2 * x2(4 * u, w / 2))
close(slope(lambda a: a**-0.5 + a**-1.5 / 0.09, 1e-8, 1e-10), -1.5, 1e-5)


# 演習 C3: 階層格子を総当たり
def hier(n):
    bonds, N = [(0, 1)], 2
    for _ in range(n):
        new = []
        for a, b in bonds:
            for m in (N, N + 1):
                new += [(a, m), (m, b)]
            N += 2
        bonds = new
    return N, bonds


def Z_hier(n, K):
    N, bonds = hier(n)
    s = np.array(list(itertools.product(S, repeat=N)))
    return float(np.exp(K * sum(s[:, a] * s[:, b] for a, b in bonds)).sum())


close(Z_hier(0, 0.7), 4 * cosh(0.7))
for K in (0.3, 0.9):
    for n in (1, 2):
        close(Z_hier(n, K), (4 * cosh(2 * K)) ** (4 ** (n - 1)) * Z_hier(n - 1, log(cosh(2 * K))))
S3 = lambda k: log(cosh(2 * k))
close(S3(2 * Ks), 2 * Ks)
close((S3(2 * Ks + 1e-6) - S3(2 * Ks - 1e-6)) / 2e-6, lam, 1e-7)
close(0.6931 / 0.5180, 1.338, 3e-4)

# 演習 C1: 間引きの定数の分け方
for u, h in [(0.2, 0.1), (1e-4, 0.5)]:
    K = -0.5 * log(u)
    c = log(2) + 0.25 * log(cosh(2 * K + h) * cosh(2 * K - h) * cosh(h) ** 2)
    close(c + 0.5 * log(u), log(2) + 0.25 * log((1 + 2 * u * u * cosh(2 * h) + u**4) / 4 * cosh(h) ** 2))

print("check_ch11: すべて合格")
