"""第8章の本文と解答の数値・恒等式・反例の確認（乱数なし）。不一致なら非0で終わる。図 ch08_mh.pdf も作る。"""
import itertools
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import integrate
from scipy.special import ellipk

FIGS = pathlib.Path(__file__).resolve().parent.parent / "figs"


def close(a, b, tol=1e-10, what=""):
    assert abs(a - b) <= tol * max(1.0, abs(b)), (what, a, b)


def spins(n):
    """2^n 通りの +-1 の配置（行が1つの配置）。"""
    a = np.arange(2 ** n)[:, None] >> np.arange(n) & 1
    return 2 * a - 1


# --- 1次元の輪：全列挙と転送行列、閉じた式 ---
def lam(K, b):
    R = np.sqrt(np.exp(2 * K) * np.sinh(b) ** 2 + np.exp(-2 * K))
    return np.exp(K) * np.cosh(b) + R, np.exp(K) * np.cosh(b) - R


def tmat(K, b):
    v = np.array([1.0, -1.0])
    return np.exp(K * np.outer(v, v) + b * (v[:, None] + v[None, :]) / 2)


def m_inf(K, b):
    return np.sinh(b) / np.sqrt(np.sinh(b) ** 2 + np.exp(-4 * K))


for N in range(3, 13):
    s = spins(N)
    bond = (s * np.roll(s, -1, axis=1)).sum(axis=1)
    tot = s.sum(axis=1)
    for K, b in [(0.3, 0.0), (1.0, 0.2), (2.0, -0.7), (-0.8, 0.5), (0.5, 1.5)]:
        w = np.exp(K * bond + b * tot)
        Z = w.sum()
        lp, lm = lam(K, b)
        close(np.trace(np.linalg.matrix_power(tmat(K, b), N)) / Z, 1.0, 1e-10, "trace")
        close((lp ** N + lm ** N) / Z, 1.0, 1e-10, "eig")
        r = lm / lp
        close((w * tot).sum() / Z / N, m_inf(K, b) * (1 - r ** N) / (1 + r ** N), 1e-10, "m_N")
    for K in [0.4, 1.2, -0.9]:
        w = np.exp(K * bond)
        t = np.tanh(K)
        for d in range(N + 1):
            close((w * s[:, 0] * s[:, d % N]).sum() / w.sum(), (t ** d + t ** (N - d)) / (1 + t ** N), 1e-10, "corr")
        # 磁化率（有限の輪）
        chi = (w * tot ** 2).sum() / w.sum() / N
        close(chi, (1 + t) * (1 - t ** N) / ((1 - t) * (1 + t ** N)), 1e-10, "chiN")
    # 奇数の反強磁性の輪
    close(lam(-0.9, 0)[1], -2 * np.sinh(0.9), 1e-12)

# 行列の固有値（対角化との一致）と判別式
for K, b in [(0.7, 0.3), (1.5, -1.0)]:
    ev = np.sort(np.linalg.eigvalsh(tmat(K, b)))
    close(ev[1], lam(K, b)[0])
    close(ev[0], lam(K, b)[1])
    T = tmat(K, b)
    close(np.trace(T) ** 2 - 4 * np.linalg.det(T), (T[0, 0] - T[1, 1]) ** 2 + 4 * T[0, 1] ** 2, 1e-9)

# m は log lambda_+ の微分、磁化率は相関の和（h != 0 も）
for K, b in [(0.5, 0.0), (1.0, 0.3), (0.8, 1.1)]:
    d = 1e-5
    close((np.log(lam(K, b + d)[0]) - np.log(lam(K, b - d)[0])) / (2 * d), m_inf(K, b), 1e-8, "dlog")
    lp, lm = lam(K, b)
    mu = lm / lp
    m = m_inf(K, b)
    close((m_inf(K, b + d) - m_inf(K, b - d)) / (2 * d), (1 - m * m) * (1 + mu) / (1 - mu), 1e-7, "sumrule")
close((m_inf(1.3, 1e-6) - m_inf(1.3, -1e-6)) / 2e-6, np.exp(2.6), 1e-6, "chi0")

# マルコフ連鎖
for K, b in [(0.7, 0.4), (1.1, 0.0)]:
    T = tmat(K, b)
    w, V = np.linalg.eigh(T)
    v = V[:, 1] * np.sign(V[0, 1])
    P = T * v[None, :] / (w[1] * v[:, None])
    pi = v ** 2
    assert np.all(P > 0)
    np.testing.assert_allclose(P.sum(axis=1), 1)
    np.testing.assert_allclose(pi @ P, pi)
    np.testing.assert_allclose(pi[:, None] * P, (pi[:, None] * P).T)
    close(np.linalg.det(P), w[0] / w[1])
    close(pi @ np.array([1, -1]), m_inf(K, b))
    if b == 0:
        close(P[0, 1], 1 / (1 + np.exp(2 * K)))

# J = +inf の反例：非対角を0にした行列の最大固有値は e^{K+|b|}
for b in [-0.2, 0.0, 0.2]:
    close(np.linalg.eigvalsh(np.diag([np.exp(1 + b), np.exp(1 - b)]))[-1], np.exp(1 + abs(b)))

# 開いた鎖：ボンドは独立
for N in [2, 5, 10]:
    s = spins(N)
    K = 0.8
    bonds = s[:, :-1] * s[:, 1:]
    w = np.exp(K * bonds.sum(axis=1))
    close(w.sum(), 2 * (2 * np.cosh(K)) ** (N - 1))
    p = 1 / (1 + np.exp(2 * K))
    walls = (bonds == -1).sum(axis=1)
    close((w * walls).sum() / w.sum(), (N - 1) * p)
    from math import comb
    for k in range(N):
        close(w[walls == k].sum() / w.sum(), comb(N - 1, k) * p ** k * (1 - p) ** (N - 1 - k))

# 1次元、両端 +1 の境界
for L in [1, 2, 4, 6]:
    n = 2 * L + 1
    s = spins(n)
    full = np.hstack([np.ones((len(s), 1)), s, np.ones((len(s), 1))])
    for K in [0.3, 1.5]:
        w = np.exp(K * (full[:, :-1] * full[:, 1:]).sum(axis=1))
        t = np.tanh(K)
        close((w * s[:, L]).sum() / w.sum(), 2 * t ** (L + 1) / (1 + t ** (2 * L + 2)))


# --- 2次元：パイエルス ---
def box(n):
    """n x n の箱、外は +1。配置と、満たされないボンドの数。"""
    s = spins(n * n).reshape(-1, n, n).astype(np.int8)
    f = np.ones((len(s), n + 2, n + 2), np.int8)
    f[:, 1:-1, 1:-1] = s
    ssum = (f[:, 1:, 1:-1] * f[:, :-1, 1:-1]).sum(axis=(1, 2), dtype=np.int64) + \
           (f[:, 1:-1, 1:] * f[:, 1:-1, :-1]).sum(axis=(1, 2), dtype=np.int64)
    nb = 2 * n * (n + 1)
    return s, ssum, (nb - ssum) // 2


NB4 = ((1, 0), (-1, 0), (0, 1), (0, -1))


def filled_cluster(minus, origin=(0, 0)):
    """マイナスの集合の中の origin のかたまりに、穴を埋めたもの。"""
    C = {origin}
    st = [origin]
    while st:
        x, y = st.pop()
        for dx, dy in NB4:
            p = (x + dx, y + dy)
            if p in minus and p not in C:
                C.add(p)
                st.append(p)
    xs = [p[0] for p in C]
    ys = [p[1] for p in C]
    x0, x1, y0, y1 = min(xs) - 1, max(xs) + 1, min(ys) - 1, max(ys) + 1
    out = {(x0, y0)}
    st = [(x0, y0)]
    while st:
        x, y = st.pop()
        for dx, dy in NB4:
            p = (x + dx, y + dy)
            if x0 <= p[0] <= x1 and y0 <= p[1] <= y1 and p not in out and p not in C:
                out.add(p)
                st.append(p)
    return frozenset((x, y) for x in range(x0, x1 + 1) for y in range(y0, y1 + 1) if (x, y) not in out)


def boundary(S):
    return frozenset(frozenset([p, (p[0] + dx, p[1] + dy)]) for p in S for dx, dy in NB4
                     if (p[0] + dx, p[1] + dy) not in S)


def bound(K):
    q = 9 * np.exp(-4 * K)
    return q * q / (3 * (1 - q) ** 2)


# 3x3 の箱で全配置：反転で満たされないボンドがちょうど |gamma| 減る
s, ssum, unsat = box(3)
for row, u in zip(s, unsat):
    if row[1, 1] != -1:
        continue
    minus = {(i - 1, j - 1) for i in range(3) for j in range(3) if row[i, j] == -1}
    S = filled_cluster(minus)
    g = boundary(S)
    flipped = row.copy()
    for x, y in S:
        flipped[x + 1, y + 1] *= -1
    f = np.ones((5, 5), int)
    f[1:-1, 1:-1] = flipped
    u2 = (f[1:, 1:-1] != f[:-1, 1:-1]).sum() + (f[1:-1, 1:] != f[1:-1, :-1]).sum()
    assert u - u2 == len(g)

# 輪郭の数：原点を含み穴のない、かたまりを小さい順に全部作る（周の長さ 12 以下）
sets = {frozenset([(0, 0)])}
frontier = set(sets)
found = {4: {frozenset([(0, 0)])}}
for size in range(2, 10):     # 周 12 以下の穴のない形の面積は 9 以下
    new = set()
    for S in frontier:
        for x, y in S:
            for dx, dy in NB4:
                p = (x + dx, y + dy)
                if p not in S:
                    new.add(S | {p})
    frontier = new
    for S in new:
        if filled_cluster(S) == S:
            found.setdefault(len(boundary(S)), set()).add(S)
for ell in [4, 6, 8, 10, 12]:
    cnt = len(found[ell])
    lim = (ell // 2 - 1) * 3 ** (ell - 1)
    assert cnt <= lim, (ell, cnt, lim)
    print("contours", ell, cnt, "<=", lim)

# 上界と、正確な値（4x4 の箱、原点は中央寄りの1点）
for n in [3, 4]:
    s, ssum, unsat = box(n)
    for K in [0.75, 1.0, 1.5]:
        w = np.exp(K * ssum)
        p = w[s[:, 1, 1] == -1].sum() / w.sum()
        assert p <= bound(K), (n, K, p, bound(K))
qstar = np.sqrt(1.5) / (1 + np.sqrt(1.5))
Kstar = np.log(9 / qstar) / 4
close(bound(Kstar), 0.5, 1e-12)
print("q*=%.4f  K*=%.4f  kT/J=%.4f" % (qstar, Kstar, 1 / Kstar))
assert abs(qstar - 0.5505) < 5e-4 and abs(1 / Kstar - 1.4316) < 1e-3

# 高温：全配置の値 <= 道の和
s4, ssum4, _ = box(3)


def paths_sum(n, start, t):
    total = 0.0

    def rec(p, seen, ell):
        nonlocal total
        for dx, dy in NB4:
            q = (p[0] + dx, p[1] + dy)
            if not (0 <= q[0] < n and 0 <= q[1] < n):
                total += t ** (ell + 1)
            elif q not in seen:
                rec(q, seen | {q}, ell + 1)
    rec(start, {start}, 0)
    return total


for K in [0.1, 0.25, 0.34]:
    w = np.exp(K * ssum4)
    mag = (w * s4[:, 1, 1]).sum() / w.sum()
    assert 0 <= mag <= paths_sum(3, (1, 1), np.tanh(K)), (K, mag)
close(np.arctanh(1 / 3), np.log(2) / 2)
close(2 / np.log(2), 2.885, 1e-3)


# --- オンサーガーの式（引用）の数値確認 ---
def phi(K):  # -beta f
    f = lambda y, x: np.log(np.cosh(2 * K) ** 2 - np.sinh(2 * K) * (np.cos(x) + np.cos(y)))
    v = integrate.dblquad(f, 0, np.pi, 0, np.pi, epsabs=1e-12, epsrel=1e-12)[0]
    return np.log(2) + v / (2 * np.pi ** 2)


def u_exact(K):
    k = 2 * np.sinh(2 * K) / np.cosh(2 * K) ** 2
    return -(1 / np.tanh(2 * K)) * (1 + 2 / np.pi * (2 * np.tanh(2 * K) ** 2 - 1) * ellipk(k * k))


for K in [0.25, 0.35, 0.6, 0.8]:
    d = 1e-4
    close(-(phi(K + d) - phi(K - d)) / (2 * d), u_exact(K), 1e-6, "onsager u")
Kc = np.log(1 + np.sqrt(2)) / 2
close(np.sinh(2 * Kc), 1.0)
close(1 / Kc, 2.269185, 1e-6)
mstar = lambda K: (1 - np.sinh(2 * K) ** -4) ** 0.125
close(mstar(0.5), 0.9113, 1e-4)
assert abs(np.sinh(1) - 1.1752) < 1e-4
assert bound(1.0) < 0.013 and 1 - 2 * bound(1.0) <= mstar(1.0)

# --- 格子気体：3x3 の輪（z=4） ---
s = spins(9).reshape(-1, 3, 3)
pairs = (s * np.roll(s, 1, 1)).sum((1, 2)) + (s * np.roll(s, 1, 2)).sum((1, 2))
n = (s + 1) // 2
npairs = (n * np.roll(n, 1, 1)).sum((1, 2)) + (n * np.roll(n, 1, 2)).sum((1, 2))
for J, h, beta in [(1.0, 0.0, 0.5), (0.7, 0.3, 1.1)]:
    eps, mu, z, Ns = 4 * J, 2 * h - 2 * J * 4, 4, 9
    Zi = np.exp(beta * (J * pairs + h * s.sum((1, 2))))
    Xi = np.exp(beta * (eps * npairs + mu * n.sum((1, 2))))
    close(Xi.sum() / (np.exp(beta * Ns * (h - J * z / 2)) * Zi.sum()), 1.0)
    np.testing.assert_allclose(Xi / Xi.sum(), Zi / Zi.sum())

# --- らせん・コイル ---
for sig, sw in [(1e-2, 0.9), (0.05, 1.0), (0.2, 1.4)]:
    N = 12
    x = (spins(N) + 1) // 2
    nh = x.sum(1)
    starts = ((x == 1) & (np.roll(x, 1, 1) == 0)).sum(1)
    w = sw ** nh * sig ** starts
    M = np.array([[1, sig * sw], [1, sw]])
    close(np.trace(np.linalg.matrix_power(M, N)) / w.sum(), 1.0)
    K, b = -np.log(sig) / 4, np.log(sw) / 2
    theta = 0.5 + (sw - 1) / (2 * np.sqrt((sw - 1) ** 2 + 4 * sig * sw))
    close(theta, (1 + m_inf(K, b)) / 2)
    r = lam(K, b)[1] / lam(K, b)[0]
    close((w * nh).sum() / w.sum() / N, (1 + m_inf(K, b) * (1 - r ** N) / (1 + r ** N)) / 2)
for sig in [1e-4, 1e-2]:
    th = lambda v: 0.5 + (v - 1) / (2 * np.sqrt((v - 1) ** 2 + 4 * sig * v))
    close((th(1 + 1e-7) - th(1 - 1e-7)) / 2e-7, 1 / (4 * np.sqrt(sig)), 1e-5)
th = lambda v, sig: 0.5 + (v - 1) / (2 * np.sqrt((v - 1) ** 2 + 4 * sig * v))
close(th(1.02, 1e-4), 0.852, 1e-3)

# --- ポッツ模型、はしご、間引き ---
for q in [3, 4]:
    for K in [0.5, 1.5]:
        T = np.ones((q, q)) + (np.exp(K) - 1) * np.eye(q)
        ev = np.sort(np.linalg.eigvalsh(T))
        close(ev[-1], np.exp(K) + q - 1)
        np.testing.assert_allclose(ev[:-1], np.exp(K) - 1)
        N = 6
        conf = np.array(list(itertools.product(range(q), repeat=N)))
        w = np.exp(K * (conf == np.roll(conf, -1, 1)).sum(1))
        lp, l2 = np.exp(K) + q - 1, np.exp(K) - 1
        close(w.sum(), lp ** N + (q - 1) * l2 ** N)
        r = 2
        c = (w * ((conf[:, 0] == conf[:, r]) - 1 / q)).sum() / w.sum()
        t = l2 / lp
        close(c, (1 - 1 / q) * (t ** r + t ** (N - r) + (q - 2) * t ** N) / (1 + (q - 1) * t ** N))
for K in [0.2, 0.8, 2.0]:
    st = list(itertools.product([1, -1], repeat=2))
    T = np.array([[np.exp(K * (a[0] * c[0] + a[1] * c[1]) + K / 2 * (a[0] * a[1] + c[0] * c[1])) for c in st] for a in st])
    l1 = 2 * np.cosh(K) * np.cosh(2 * K) + 2 * np.sqrt(np.sinh(K) ** 2 * np.cosh(2 * K) ** 2 + 1)
    close(np.linalg.eigvalsh(T)[-1], l1)
    Kp = 0.5 * np.log(np.cosh(2 * K))
    close(np.tanh(Kp), np.tanh(K) ** 2)
    for a, c in [(1, 1), (1, -1)]:
        close(sum(np.exp(K * (a + c) * m) for m in [1, -1]), 2 * np.sqrt(np.cosh(2 * K)) * np.exp(Kp * a * c))

# --- 本文と解答の数値 ---
xi = lambda K: -1 / np.log(np.tanh(K))
close(xi(2.0), 27.29, 1e-3)
close(np.exp(4) / 2, 27.30, 1e-3)
close(np.tanh(2.0) ** 10, 0.693, 1e-3)
close(27.3 * 0.3, 8.2, 2e-2)
close(np.tanh(1 / 3), 0.3215, 1e-3)
close(xi(1 / 3), 0.881, 2e-3)
close(np.exp(2) / (np.exp(2) + 1), 0.8808, 1e-4)
close(np.tanh(1.0), 0.7616, 1e-4)
close(np.tanh(1.5), 0.9051, 1e-4)
close(xi(1.5), 10.03, 1e-3)
close(np.tanh(1.5) ** 5, 0.607, 1e-3)
close(9 * np.exp(-4), 0.1648, 1e-3)
close(bound(1.0), 0.01298, 1e-3)
close(400 / 4 * 2.269, 227, 1e-3)
close((1 + mstar(0.5)) / 2, 0.956, 1e-3)
close(1 + np.exp(4), 55.60, 1e-3)

# --- 図：m と h ---
fig, ax = plt.subplots(1, 2, figsize=(7.4, 2.8))
b = np.linspace(-1.5, 1.5, 601)
for K, ls in [(0.0, ":"), (0.5, "--"), (1.0, "-."), (2.0, "-")]:
    ax[0].plot(b, m_inf(K, b) if K else np.tanh(b), ls=ls, label=r"$\beta J=%g$" % K)
ax[0].set_title(r"$N=\infty$")
b2 = np.linspace(-0.2, 0.2, 801)
r = lam(2.0, b2)[1] / lam(2.0, b2)[0]
ax[1].plot(b2, m_inf(2.0, b2), "k", label=r"$N=\infty$")
for N, ls in [(10, ":"), (50, "--")]:
    ax[1].plot(b2, m_inf(2.0, b2) * (1 - r ** N) / (1 + r ** N), ls=ls, label=r"$N=%d$" % N)
ax[1].set_title(r"$\beta J=2$")
for a in ax:
    a.set_xlabel(r"$\beta h$")
    a.set_ylabel(r"$m$")
    a.legend(fontsize=8)
fig.tight_layout()
fig.savefig(FIGS / "ch08_mh.pdf")
close(m_inf(0.0, 0.3), np.tanh(0.3))
print("OK")
close(4 / 3 * 0.735 ** 21 / 0.265, 0.0078, 1e-2)
close(2 * 100 / np.log(1 + np.sqrt(2)), 227, 1e-3)
close(mstar(Kc / (1 - 1e-6)), 0.217, 1e-2)
print("OK2")

# --- 査読後に足した文の確認 ---
for K in [-0.7, 0.4, 1.2]:
    # chi_N = beta * sum_r <s0 sr>（N=2 の輪はボンド2本）
    t = np.tanh(K)
    for N in [2, 3, 8]:
        sg = np.array(list(itertools.product([1, -1], repeat=N)))
        w = np.exp(K * (sg * np.roll(sg, -1, 1)).sum(1))
        var = (w * sg.sum(1) ** 2).sum() / w.sum() / N
        close(var, sum((t ** r + t ** (N - r)) / (1 + t ** N) for r in range(N)))
        wo = np.exp(K * (sg[:, :-1] * sg[:, 1:]).sum(1))
        assert np.exp(-abs(K)) * wo.sum() <= w.sum() * (1 + 1e-12) <= np.exp(abs(K)) * wo.sum() * (1 + 2e-12)
for K in [0.01, 0.3, 1.0, 3.0]:
    st = list(itertools.product([1, -1], repeat=2))
    T = np.array([[np.exp(K * (p[0] * c[0] + p[1] * c[1]) + K / 2 * (p[0] * p[1] + c[0] * c[1])) for c in st] for p in st])
    ev = np.linalg.eigvalsh(T)
    assert np.all(np.abs(ev[:-1]) < ev[-1])
    s2 = np.sinh(2 * K)
    close(np.cosh(2 * K) ** 2 - 2 * s2, (s2 - 1) ** 2)
assert abs(np.log(2.414) - 0.8813) < 5e-5 and abs(1.1752 ** 4 - 1.9074) < 5e-5
assert abs(np.sqrt(2.7183) - 1.6487) < 5e-5 and abs(np.tanh(0.25) - 0.2449) < 5e-5 and abs(np.log(0.2449) + 1.41) < 5e-3
assert abs(-1 / np.log(np.tanh(0.25)) - 0.71) < 5e-3
assert abs(mstar(1 / 2.269185) - 0.17) < 5e-3 and abs((1 - 2.269185 * np.log(1 + np.sqrt(2)) / 2) - 1.4e-7) < 5e-9
print("OK3")
