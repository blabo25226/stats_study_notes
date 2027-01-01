"""第9章（平均場近似と分岐理論）の数値・有限の反例・恒等式の確認。

本文の式を、総当たり、数値積分、求根、差分など、別の方法で確かめる。
不一致があれば assert で非0の終了になる。乱数は使わない（反例の探索に固定の種を使うだけ）。
"""
import itertools
import math

import numpy as np
from scipy import integrate, optimize, special


def eta(m):
    p = (1 + m) / 2
    return -(special.xlogy(p, p) + special.xlogy(1 - p, 1 - p))


def phi(m, a, b=0.0):
    return -a * m * m / 2 - b * m - eta(m)


def dphi(m, a, b=0.0):
    return np.arctanh(m) - a * m - b


def roots(a, b=0.0, n=200001):
    x = np.linspace(-1 + 1e-12, 1 - 1e-12, n)
    v = dphi(x, a, b)
    out = []
    for i in range(n - 1):
        if v[i] == 0:
            out.append(x[i])
        elif v[i] * v[i + 1] < 0:
            out.append(optimize.brentq(dphi, x[i], x[i + 1], args=(a, b), xtol=1e-15))
    return out


def m_star(a):
    return optimize.brentq(lambda m: math.atanh(m) - a * m, 1e-9, 1 - 1e-15, xtol=1e-15)


def lse(v):
    return float(special.logsumexp(v))


def states(n):
    return np.array(list(itertools.product([-1, 1], repeat=n)))


# ---- ギブス・ボゴリューボフ：総当たり ----
rng = np.random.default_rng(20260901)
for _ in range(300):
    n = int(rng.integers(2, 12))
    H = rng.normal(size=n) * 2
    H0 = rng.normal(size=n) * 2
    b = float(rng.uniform(0.1, 3))
    F = -lse(-b * H) / b
    F0 = -lse(-b * H0) / b
    p0 = np.exp(-b * H0 - lse(-b * H0))
    p = np.exp(-b * H - lse(-b * H))
    gap = F0 + p0 @ (H - H0) - F
    assert abs(gap - np.sum(p0 * np.log(p0 / p)) / b) < 1e-9 and gap > -1e-12
    assert F0 + p @ (H - H0) <= F + 1e-12  # 逆向きの不等式
# 反例：平均を本当の分布でとると上界でなくなる（1個のスピン、beta h=1）
F = -math.log(2 * math.cosh(1))
wrong = -math.log(2) - math.tanh(1)
assert round(F, 3) == -1.127 and round(wrong, 3) == -1.455 and wrong < F

# ---- Callen の恒等式：2次元の小さい格子を総当たり ----
L = 3
S = states(L * L)
nb = [[((x + 1) % L) * L + y, ((x - 1) % L) * L + y, x * L + (y + 1) % L, x * L + (y - 1) % L]
      for x in range(L) for y in range(L)]
beta, J, h = 0.37, 1.0, 0.21
E = np.zeros(len(S))
for i in range(L * L):
    E += -J / 2 * S[:, i] * S[:, nb[i]].sum(1) - h * S[:, i]
P = np.exp(-beta * E - lse(-beta * E))
assert abs(P @ S[:, 0] - P @ np.tanh(beta * (J * S[:, nb[0]].sum(1) + h))) < 1e-12
# 平均場の自由エネルギーは、本当の自由エネルギーの上界
mm = np.linspace(-0.999999, 0.999999, 200001)
F_true = -lse(-beta * E) / beta / (L * L)
assert np.min(phi(mm, 4 * beta * J, beta * h)) / beta >= F_true

# ---- 停留点の個数と最小点 ----
for a in [0.3, 0.9, 1.0]:
    for b in [0.0, 0.05, -0.4]:
        assert len(roots(a, b, 200000)) == 1
for a in [1.1, 1.5, 2.0, 4.0]:
    ms = math.sqrt(1 - 1 / a)
    bs = a * ms - math.atanh(ms)
    for fr in [0.0, 0.3, 0.9, 0.999, -0.7]:
        r = roots(a, fr * bs)
        assert len(r) == 3
        vals = [phi(x, a, fr * bs) for x in r]
        assert vals[0] < vals[1] > vals[2]
        if fr > 0:
            assert r[2] > ms and r[0] < -ms and r[1] < 0 and vals[2] < vals[0]
    for fr in [1.001, 2.0, -1.5]:
        assert len(roots(a, fr * bs)) == 1
    # 格子上の総当たりでも最小点が一致する
    x = np.linspace(-1, 1, 400001)
    assert abs(x[np.argmin(phi(x, a, 0.3 * bs))] - roots(a, 0.3 * bs)[2]) < 1e-4

ms2 = math.sqrt(0.5)
bs2 = 2 * ms2 - math.atanh(ms2)
assert round(bs2, 4) == 0.5328 and round(bs2 / 2, 3) == 0.266
assert round(m_star(2), 4) == 0.9575
print("a=2: m*", m_star(2), "b_s", bs2, "phi(m*)", phi(m_star(2), 2), "phi(0)", phi(0, 2))
r = roots(2, 0.1)
print("a=2,b=0.1 roots", r, "barrier from metastable", phi(r[1], 2, 0.1) - phi(r[0], 2, 0.1),
      "diff", phi(r[0], 2, 0.1) - phi(r[2], 2, 0.1))

# ---- 1次元との比較（K=0.25） ----
K = 0.25
assert abs(math.log(math.cosh(K)) - 0.0309) < 5e-5
a = 2 * K
assert abs(a * a / (4 * 2) - 0.03125) < 1e-12
assert round(math.exp(2 * 0.1), 4) == 1.2214 and round(1 / (1 - 0.2), 4) == 1.25
# 磁化率の高温展開の1次が一致（差は a^2 の大きさ）
for K in [1e-2, 1e-3]:
    assert abs((1 / (1 - 2 * K) - math.exp(2 * K)) / (2 * K) ** 2 - 0.5) < 3 * K

# ---- 臨界指数：差分と求根 ----
Jb, kB = 1.0, 1.0
for t in [1e-2, 1e-3, 1e-4]:
    a = 1 / (1 + t * -1)  # T = (1 - t) T_c
    m = m_star(a)
    assert abs(m / math.sqrt(3 * t) - 1) < 2 * t
    # 磁化率（h の差分）
    def m_of_h(hh, T):
        aa, bb = Jb / T, hh / T
        ms = math.sqrt(1 - 1 / aa) if aa > 1 else 0.0
        return optimize.brentq(dphi, ms if aa > 1 else -0.999999, 1 - 1e-15, args=(aa, bb), xtol=1e-15)
    d = 1e-6 * t ** 1.5
    chi_below = (m_of_h(d, 1 - t) - m_of_h(0.0, 1 - t)) / d
    chi_above = (m_of_h(d, 1 + t) - m_of_h(-d, 1 + t)) / (2 * d)
    assert abs(chi_below * 2 * t - 1) < 5 * t
    assert abs(chi_above * t - 1) < 1e-3
# 臨界等温線
for bb in [1e-3, 1e-5]:
    m = optimize.brentq(dphi, -0.5, 0.999, args=(1.0, bb), xtol=1e-16)
    assert abs(m / (3 * bb) ** (1 / 3) - 1) < (3 * bb) ** (2 / 3)


# 比熱の跳び：自由エネルギーの2階差分
def f_mf(T):
    a = 1 / T
    m = m_star(a) if a > 1 else 0.0
    return T * phi(m, a)


def C(T, d):
    return -T * (f_mf(T + d) - 2 * f_mf(T) + f_mf(T - d)) / d ** 2


assert abs(C(0.999, 1e-4) - 1.5) < 0.01 and abs(C(1.001, 1e-4)) < 1e-6
# スピノーダル磁場の臨界点近くの形
for d in [1e-2, 1e-3]:
    a = 1 + d
    ms = math.sqrt(1 - 1 / a)
    assert abs((a * ms - math.atanh(ms)) / (2 / 3 * d ** 1.5) - 1) < 2 * d

# ---- 分岐の条件（差分） ----
V = lambda m, a, b: -m + math.tanh(a * m + b)
e = 1e-3
f_xmu = (V(e, 1 + e, 0) - V(-e, 1 + e, 0) - V(e, 1 - e, 0) + V(-e, 1 - e, 0)) / (4 * e * e)
f_xxx = (V(2 * e, 1, 0) - 2 * V(e, 1, 0) + 2 * V(-e, 1, 0) - V(-2 * e, 1, 0)) / (2 * e ** 3)
assert abs(f_xmu - 1) < 1e-4 and abs(f_xxx + 2) < 1e-4
a = 2.0
m0 = -ms2
assert abs(V(m0, a, bs2)) < 1e-12
Vm = (V(m0 + e, a, bs2) - V(m0 - e, a, bs2)) / (2 * e)
Vb = (V(m0, a, bs2 + e) - V(m0, a, bs2 - e)) / (2 * e)
Vmm = (V(m0 + e, a, bs2) - 2 * V(m0, a, bs2) + V(m0 - e, a, bs2)) / e ** 2
assert abs(Vm) < 1e-5 and abs(Vb - 0.5) < 1e-5 and abs(Vmm - 2 * a * ms2) < 1e-4
# phi は緩和の式に沿って減る（数値積分）
for a, b, m in [(2, 0, 0.01), (2, -0.3, 0.9), (0.5, 0.2, -0.9), (2, 0.6, -0.95)]:
    sol = integrate.solve_ivp(lambda s, y: -y + np.tanh(a * y + b), (0, 40), [m], t_eval=np.linspace(0, 40, 400),
                              rtol=1e-10, atol=1e-12)
    assert np.all(np.diff(phi(sol.y[0], a, b)) < 1e-9)


# ---- キュリー・ワイス模型：二項の重みで厳密に ----
def cw(N, a, b=0.0):
    k = np.arange(N + 1)
    m = (2 * k - N) / N
    logC = special.gammaln(N + 1) - special.gammaln(k + 1) - special.gammaln(N - k + 1)
    lw = logC + N * (a * m * m / 2 + b * m)
    return m, logC, lw - lse(lw), lse(lw)


# 重みの式を、全配置の総当たりと比べる
for N in [3, 8]:
    S = states(N)
    a, b = 1.3, 0.2
    M = S.sum(1)
    lw = a * M ** 2 / (2 * N) + b * M
    m, logC, lp, logZ = cw(N, a, b)
    assert abs(lse(lw) - logZ) < 1e-10
    for i, mi in enumerate(m):
        assert abs(np.exp(lp[i]) - np.sum(np.exp(lw - lse(lw))[np.isclose(M, N * mi)])) < 1e-12
# 一様な上下の評価（両端を含む）
for N in [1, 2, 5, 37, 400, 3000]:
    m, logC, _, _ = cw(N, 1.0)
    d = logC - N * eta(m)
    assert d.max() < 1e-9 and d.min() > -math.log(N + 1) - 1e-9
    if N > 1:
        k = np.arange(1, N)
        mi = m[1:-1]
        r = d[1:-1] - 0.5 * np.log(2 / (math.pi * N * (1 - mi ** 2)))
        assert np.all(np.abs(r) <= (1 / N + 1 / k + 1 / (N - k)) / 12)
# レート関数への収束と自由エネルギー
xs = np.linspace(-1, 1, 2000001)
for a, b in [(2.0, 0.0), (0.7, 0.3), (1.5, -0.1)]:
    minphi = np.min(phi(xs, a, b))
    prev = 1e9
    for N in [100, 1000, 10000]:
        m, _, lp, logZ = cw(N, a, b)
        err = np.max(np.abs(-lp / N - (phi(m, a, b) - minphi)))
        assert err < 2 * math.log(N + 1) / N + 1e-6 and err < prev
        assert abs(-logZ / N - minphi) < math.log(N + 1) / N
        prev = err
# 半分ずつ、順序
m, _, lp, _ = cw(2000, 2.0)
p = np.exp(lp)
assert abs(p[m > 0].sum() - p[m < 0].sum()) < 1e-12
assert p[np.abs(np.abs(m) - m_star(2)) < 0.05].sum() > 0.99
m, _, lp, _ = cw(4000, 2.0, 0.05)
r = roots(2.0, 0.05)
assert abs(np.exp(lp) @ m - r[2]) < 2e-3
# 演習 A4（N=4, a=1）
m, _, lp, logZ = cw(4, 1.0)
p = np.exp(lp)
assert round(math.exp(logZ), 2) == 33.97
assert [round(x, 3) for x in p] == [0.218, 0.194, 0.177, 0.194, 0.218]
assert round(float(p @ m ** 2), 3) == 0.532
# ゆらぎ
x4 = math.sqrt(12) * math.gamma(0.75) / math.gamma(0.25)
num = integrate.quad(lambda x: x * x * math.exp(-x ** 4 / 12), -20, 20)[0]
den = integrate.quad(lambda x: math.exp(-x ** 4 / 12), -20, 20)[0]
assert abs(x4 - num / den) < 1e-9 and abs(x4 - 1.171) < 5e-4
prev_c, prev_g = 1e9, 1e9
for N in [100, 1000, 10000, 100000, 1000000]:
    m, _, lp, _ = cw(N, 1.0)
    v = math.sqrt(N) * float(np.exp(lp) @ m ** 2)
    m, _, lp, _ = cw(N, 0.5)
    g = N * float(np.exp(lp) @ m ** 2)
    print(f"N={N}: sqrtN<m2>(a=1)={v:.4f}  N<m2>(a=0.5)={g:.4f}")
    assert abs(v - x4) < prev_c and abs(g - 2) < prev_g
    prev_c, prev_g = abs(v - x4), abs(g - 2)
assert prev_c < 5e-3 and prev_g < 1e-4

# ---- 変分推論：座標ごとの更新と並行更新 ----
def Fmf(mv, K, b):
    return float(-0.5 * mv @ K @ mv - b @ mv - eta(mv).sum())


for _ in range(100):
    n = 6
    K = rng.normal(size=(n, n))
    K = (K + K.T) / 2
    np.fill_diagonal(K, 0)
    bb = rng.normal(size=n)
    mv = rng.uniform(-0.9, 0.9, n)
    for i in list(range(n)) * 3:
        before = Fmf(mv, K, bb)
        mv[i] = math.tanh(K[i] @ mv + bb[i])
        assert Fmf(mv, K, bb) <= before + 1e-12
K2 = np.array([[0, -2.0], [-2.0, 0]])
m0v = np.array([0.9, 0.9])
m1v = np.tanh(K2 @ m0v)
m2v = np.tanh(K2 @ m1v)
assert m1v[0] < 0 < m2v[0]
assert Fmf(m1v, K2, np.zeros(2)) > Fmf(m0v, K2, np.zeros(2))
print("parallel:", m1v[0], m2v[0], Fmf(m0v, K2, np.zeros(2)), Fmf(m1v, K2, np.zeros(2)))

# ---- 短い距離：ブロックの貼り合わせの不等式（1次元の鎖で総当たり） ----
for n in [4, 6]:
    for K in [0.4, 1.3]:
        def logZM(n_):
            S = states(n_)
            lw = K * (S[:, 1:] * S[:, :-1]).sum(1)
            M = S.sum(1)
            return {int(v): lse(lw[M == v]) for v in np.unique(M)}
        a_, b_ = logZM(n), logZM(2 * n)
        for M1 in a_:
            for M2 in a_:
                assert b_[M1 + M2] >= a_[M1] + a_[M2] - K - 1e-9

# ---- 演習 B1：反強磁性の2つの副格子 ----
a = -2.0  # beta z J
g = lambda x, y: -a * x * y / 2 - (eta(x) + eta(y)) / 2
ms = m_star(2.0)
assert g(ms, -ms) < g(0, 0) - 0.05 and abs(g(ms, -ms) - phi(ms, 2.0)) < 1e-12
assert abs(math.tanh(a * -ms) - ms) < 1e-9

# ---- 演習 B2：3値のスピン ----
f3 = lambda x: 2 * math.sinh(x) / (1 + 2 * math.cosh(x))
for d in [1e-2, 1e-3]:
    a = 1.5 * (1 + d)
    m = optimize.brentq(lambda m: m - f3(a * m), 1e-6, 1, xtol=1e-15)
    assert abs(m * m / (8 * d / 3) - 1) < 5 * d
assert abs(f3(1e-2) - (2 / 3 * 1e-2 - 1e-6 / 9)) < 1e-10

# ---- 演習 B3：緩和率 ----
for d in [1e-2, 1e-4]:
    ms = m_star(1 + d)
    lam = -1 + (1 + d) * (1 - ms ** 2)
    assert abs(lam / (-2 * d) - 1) < 3 * d

# ---- 演習 C1：積分表示 ----
for N, a, b in [(5, 0.8, 0.0), (20, 1.7, 0.3)]:
    top = max((math.log(2 * math.cosh(a * x + b)) - a * x * x / 2) for x in np.linspace(-4, 4, 80001))
    val = integrate.quad(lambda x: math.exp(N * (math.log(2 * math.cosh(a * x + b)) - a * x * x / 2 - top)),
                         -10, 10, points=[-1, 0, 1], limit=400)[0]
    logZ_int = 0.5 * math.log(N * a / (2 * math.pi)) + N * top + math.log(val)
    assert abs(logZ_int - cw(N, a, b)[3]) < 1e-8
    assert abs(top + np.min(phi(xs, a, b))) < 1e-7

# ---- 演習 C2：臨界点で弱い磁場 ----
lam = 1.0
num = integrate.quad(lambda x: x * math.exp(-x ** 4 / 12 + lam * x), -20, 20)[0]
den = integrate.quad(lambda x: math.exp(-x ** 4 / 12 + lam * x), -20, 20)[0]
prev = 1e9
for N in [1000, 100000, 10000000]:
    m, _, lp, _ = cw(N, 1.0, lam * N ** -0.75)
    v = N ** 0.25 * float(np.exp(lp) @ m)
    print("C2", N, v, num / den)
    assert abs(v - num / den) < prev
    prev = abs(v - num / den)

# ---- 本文の例の数値 ----
assert round(1.380649e-23 * 1000 / 1.6022e-19, 3) == 0.086
assert abs(1 / (1.38e-23 * 300) - 2.42e20) < 0.01e20
# 演習 A2, B4
ms3 = math.sqrt(2 / 3)
assert round((3 * ms3 - math.atanh(ms3)) / 3, 3) == 0.434
assert round(float(eta(0.9575)), 4) == 0.1029 and round(float(phi(0, 2) - phi(m_star(2), 2)), 3) == 0.327
m, _, lp, _ = cw(20000, 2.0)
assert abs(lp[10000] / 20000 + float(phi(0, 2) - phi(m_star(2), 2))) < 1e-3
# ---- 図9.3の飛び移りの矢印の両端（a=2） ----
bs_fig = math.sqrt(0.5) * 2 - math.atanh(math.sqrt(0.5))
for b_, start, end in [(-bs_fig, math.sqrt(0.5), -0.987), (bs_fig, -math.sqrt(0.5), 0.987)]:
    assert abs(dphi(start, 2.0, b_)) < 1e-12
    other = optimize.brentq(dphi, *sorted([math.copysign(0.75, end), math.copysign(1 - 1e-12, end)]), args=(2.0, b_))
    assert abs(other - end) < 1e-3

# ---- 図9.2右の停留点 ----
for m_, v_ in [(-0.946, -0.924), (-0.100, -0.688), (0.966, -1.116)]:
    assert abs(dphi(m_, 2.0, 0.1)) < 1e-2 and abs(phi(m_, 2.0, 0.1) - v_) < 1e-3

# ---- 演習 C3：b_k = a_k - beta|J|d 2^{-k} が増加し、上に有界（自由境界を総当たり） ----
for d, kmax in [(1, 4), (2, 2)]:
    for bJ in [-0.7, 0.4, 1.3]:
        for m_ in [0.0, 0.5, -1.0]:
            seq = []
            for k in range(kmax + 1):
                L = 2 ** k
                N_ = L ** d
                up = N_ * (1 + m_) / 2
                if up != int(up):
                    continue
                grid_ = np.arange(N_).reshape((L,) * d)
                bonds = []
                for ax_ in range(d):
                    g_ = np.moveaxis(grid_, ax_, 0)
                    bonds += list(zip(g_[:-1].ravel(), g_[1:].ravel()))
                sts = states(N_)
                sts = sts[sts.sum(axis=1) == 2 * int(up) - N_]
                en = np.zeros(len(sts))
                for i_, j_ in bonds:
                    en += sts[:, i_] * sts[:, j_]
                ak = lse(bJ * en) / N_
                assert ak <= math.log(2) + abs(bJ) * d + 1e-12
                seq.append(ak - abs(bJ) * d * 2.0 ** (-k))
            assert all(y >= x - 1e-12 for x, y in zip(seq, seq[1:]))

print("all checks passed")
