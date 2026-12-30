"""第3章（結合平衡と協同性）の数値・恒等式の検算。不一致なら非0で終わる。

本文の閉じた式は、状態の総当たり、差分法、質量保存の二分法、生成行列の直接解法など
別の方法でも同じ値になることを確かめる。
"""
import itertools
import math

import numpy as np

rng = np.random.default_rng(20261226)


def close(a, b, tol=1e-6, rel=True):
    scale = max(1.0, abs(b)) if not rel else max(abs(b), 1e-300)
    assert abs(a - b) <= tol * scale, (a, b)


def slope_loglog(f, x, h=1e-4):
    """d log{f/(1-f)} / d log x を中心差分で。"""
    g = lambda y: math.log(f(y) / (1 - f(y)))
    return (g(x * (1 + h)) - g(x * (1 - h))) / (math.log1p(h) - math.log1p(-h))


def stationary(Q):
    """生成行列（対角は自動）の定常分布。"""
    Q = np.array(Q, float)
    np.fill_diagonal(Q, 0.0)
    Q -= np.diag(Q.sum(1))
    M = Q.T.copy()
    M[-1] = 1.0
    v = np.zeros(len(Q))
    v[-1] = 1.0
    return np.linalg.solve(M, v)


# ---- 1部位 ----
def one(c, K):
    return c / (K + c)


close(one(1, 5), 1 / 6)
close(one(45, 5), 0.9)
close(5 / 9 / (5 + 5 / 9), 0.1)
close(math.log(5e-9), -19.11, 1e-3)
close(math.log(1e-9), -20.72, 1e-3)
kT = 1.380649e-23 * 310
close(kT, 4.28e-21, 1e-3)
close(20.72 * kT * 6.022e23 / 1000, 53.4, 2e-3)
close(2.303 * kT * 6.022e23 / 1000, 5.9, 1e-2)


# 減る場合：質量保存を二分法で解く
def bound_fraction(P, L, K):
    lo, hi = 0.0, 1.0
    for _ in range(200):
        m = (lo + hi) / 2
        c = L - P * m
        if c <= 0 or m > one(c, K):
            hi = m
        else:
            lo = m
    return lo


close(bound_fraction(10, 20, 10), 2 - math.sqrt(2))
close(bound_fraction(10, 20, 1), (31 - math.sqrt(161)) / 20)
close((31 - math.sqrt(161)) / 20, 0.916, 1e-3)
close(20 - 10 * bound_fraction(10, 20, 1), 10.84, 1e-3)


# ---- 占有率と分散：状態の総当たり ----
def random_states(n):
    """部位 n 個、部位の占有ベクトルと2つの形を状態にし、重みは乱数。"""
    out = []
    for conf in range(2):
        for occ in itertools.product((0, 1), repeat=n):
            out.append((sum(occ), math.exp(rng.normal(0, 2))))
    return out


def moments(states, c):
    w = np.array([wt * c ** k for k, wt in states])
    N = np.array([k for k, _ in states])
    p = w / w.sum()
    m = float((p * N).sum())
    return m, float((p * N * N).sum()) - m * m, float(w.sum())


max_ratio = 0.0
for trial in range(300):
    n = int(rng.integers(1, 6))
    st = random_states(n)
    c = math.exp(rng.normal(0, 2))
    m, v, Z = moments(st, c)
    h = 1e-5
    dlogZ = (math.log(moments(st, c * math.exp(h))[2]) - math.log(moments(st, c * math.exp(-h))[2])) / (2 * h)
    close(m, dlogZ, 1e-6)
    dm = (moments(st, c * math.exp(h))[0] - moments(st, c * math.exp(-h))[0]) / (2 * h)
    close(v, dm, 1e-5)
    nh = slope_loglog(lambda x: moments(st, x)[0] / n, c)
    close(nh, n * v / (m * (n - m)), 1e-5)
    assert 0 < nh <= n + 1e-7
    max_ratio = max(max_ratio, nh / n)
    # 混合
    st2 = random_states(n)
    lam = rng.uniform()
    mix = lambda x: (lam * moments(st, x)[0] + (1 - lam) * moments(st2, x)[0]) / n
    assert slope_loglog(mix, c) <= n + 1e-6
    # 2濃度の間で運べる割合
    r = math.exp(rng.uniform(0.01, 5))
    bound = (r ** (n / 2) - 1) / (r ** (n / 2) + 1)
    assert (moments(st, r * c)[0] - m) / n <= bound + 1e-12
# 等号（ヒル関数、c=K/sqrt r）
for n in (1, 2, 4):
    r, K = 5.0, 1.0
    th = lambda c: c ** n / (K ** n + c ** n)
    close(th(r * K / math.sqrt(r)) - th(K / math.sqrt(r)), (r ** (n / 2) - 1) / (r ** (n / 2) + 1))
close((math.sqrt(5) - 1) / (math.sqrt(5) + 1), 0.382, 1e-3)
close(24 / 26, 0.923, 1e-3)

# 2部位の相互作用
for om in (0.05, 1.0, 20.0):
    st = [(0, 1.0), (1, 1.0), (1, 1.0), (2, om)]
    x = 1 / math.sqrt(om)
    m, v, _ = moments(st, x)
    close(m, 1.0)
    close(slope_loglog(lambda y: moments(st, y)[0] / 2, x), 2 * math.sqrt(om) / (1 + math.sqrt(om)), 1e-5)
close(2 * math.sqrt(20) / (1 + math.sqrt(20)), 1.63, 3e-3)


# 独立で強さの違う2部位
def two_diff(c, K1=1, K2=100):
    return (one(c, K1) + one(c, K2)) / 2


close(slope_loglog(two_diff, 10), 40 / 121, 1e-5)
close(slope_loglog(two_diff, 1), 0.68, 1e-2)
close(slope_loglog(two_diff, 100), slope_loglog(two_diff, 1), 1e-5)
close(two_diff(1), 0.255, 2e-3)
close(two_diff(100), 0.745, 1e-3)


# ---- 血液の数値 ----
def hill(p, n, P50=26.8):
    return (p / P50) ** n / (1 + (p / P50) ** n)


close((100 / 26.8) ** 2.7, 35, 1e-2)
close((20 / 26.8) ** 2.7, 0.454, 1e-2)
close(hill(100, 2.7), 0.97, 3e-3)
close(hill(100, 2.7) - hill(20, 2.7), 0.66, 1e-2)
close(hill(100, 1) - hill(20, 1), 0.36, 1e-2)


# ---- 上限を超える3つの反例 ----
# (1) 全濃度を横軸
def total_slope(th, P=100.0):
    def theta_of_total(L):
        return bound_fraction(P, L, 1.0)

    c = th / (1 - th)
    L = c + P * th
    return slope_loglog(theta_of_total, L, 1e-4), (c + P * th) / (c + P * th * (1 - th))


for th, val in ((0.5, 1.96), (0.9, 5.5)):
    num, formula = total_slope(th)
    close(num, formula, 1e-5)
    close(formula, val, 1e-2)


# (2) 会合
def assoc_theta(x, A=1e4):
    lo, hi = 0.0, 1.0
    for _ in range(200):
        m = (lo + hi) / 2
        if m * (1 + x) + A * (x * m) ** 2 > 1:
            hi = m
        else:
            lo = m
    m = lo
    theta = x * m + A * (x * m) ** 2  # 埋まった部位の割合
    return theta


xs = np.logspace(-4, 0, 401)
sl = [slope_loglog(assoc_theta, float(x)) for x in xs]
i = int(np.argmax(sl))
close(sl[i], 1.90, 5e-3)
close(xs[i], 1.3e-3, 0.08)
for A in (1.0, 1e2, 1e6, 1e8):
    for x in np.logspace(-6, 3, 40):
        s = slope_loglog(lambda y: assoc_theta(y, A), float(x))
        assert 1 - 1e-4 <= s <= 2 + 1e-4, (A, x, s)


# (3) 駆動
def driven_theta(x, k=(100, 100, 0.1, 0.1, 100, 0.1, 0.1, 100)):
    a, b, d, e, f, g, h, i_ = k
    Q = np.zeros((4, 4))  # E, EL, E*, E*L
    Q[0, 1], Q[1, 0], Q[2, 3], Q[3, 2] = a * x, b, d * x, e
    Q[0, 2], Q[2, 0], Q[1, 3], Q[3, 1] = f, g, h, i_
    p = stationary(Q)
    return p[1] + p[3]


# 定常分布は一様化した遷移行列の反復でも確かめる
def driven_theta_power(x):
    a, b, d, e, f, g, h, i_ = (100, 100, 0.1, 0.1, 100, 0.1, 0.1, 100)
    Q = np.zeros((4, 4))
    Q[0, 1], Q[1, 0], Q[2, 3], Q[3, 2] = a * x, b, d * x, e
    Q[0, 2], Q[2, 0], Q[1, 3], Q[3, 1] = f, g, h, i_
    Q -= np.diag(Q.sum(1))
    P = np.eye(4) + Q / (1.1 * np.abs(Q).max())
    for _ in range(40):
        P = P @ P
        P /= P.sum(1, keepdims=True)
    return P[0, 1] + P[0, 3]


lo, hi = 1e-3, 1e5
for _ in range(80):
    m = math.sqrt(lo * hi)
    lo, hi = (m, hi) if driven_theta(m) < 0.5 else (lo, m)
close(lo, 30.7, 3e-3)
close(driven_theta_power(lo), 0.5, 1e-6)
close(slope_loglog(driven_theta, lo), 1.88, 3e-3)
a, b, d, e, f, g, h, i_ = (100, 100, 0.1, 0.1, 100, 0.1, 0.1, 100)
close((a * h * e * g) / (f * d * i_ * b), 1e-6)
# 詳細釣り合いなら双曲線（傾き1）
for _ in range(100):
    k1, k2, k3, k4, k5, k6, k7 = np.exp(rng.normal(0, 1.5, 7))
    k8 = k1 * k4 * k6 * k7 / (k2 * k3 * k5)
    rates = (k1, k2, k3, k4, k5, k6, k7, k8)
    A = k1 / k2 + k3 * k5 / (k4 * k6)
    B = 1 + k5 / k6
    for x in (0.1, 1.0, 10.0):
        close(driven_theta(x, rates), A * x / (B + A * x), 1e-7)

# D1: 4状態では、どんな率でも 0 < n_H < 2
top = 0.0
for _ in range(3000):
    rates = tuple(10 ** rng.uniform(-2, 2, 8))
    x = 10 ** rng.uniform(-3, 3)
    s = slope_loglog(lambda y: driven_theta(y, rates), float(x))
    assert -1e-4 < s < 2 + 1e-4, (rates, x, s)
    top = max(top, s)
assert top > 1.5

# omega=0.05 の有効ヒル係数
close(2 * math.sqrt(0.05) / (1 + math.sqrt(0.05)), 0.37, 2e-2)

# MB1定理6.6の後の注意（出力が占有率の2乗）
close(slope_loglog(lambda x: (x / (1 + x)) ** 2, 1e-4), 2 - 2e-4 / (1 + 2e-4), 1e-4)


# ---- MWC ----
def mwc_brute(alpha, q, L, n):
    w, N, conf = [], [], []
    for s, (amp, weight) in enumerate(((alpha, 1.0), (q * alpha, L))):
        for occ in itertools.product((0, 1), repeat=n):
            k = sum(occ)
            w.append(weight * amp ** k)
            N.append(k)
    w = np.array(w)
    return float((w * np.array(N)).sum() / w.sum()) / n


def mwc(alpha, q, L, n):
    num = alpha * (1 + alpha) ** (n - 1) + L * q * alpha * (1 + q * alpha) ** (n - 1)
    return num / ((1 + alpha) ** n + L * (1 + q * alpha) ** n)


for _ in range(200):
    n = int(rng.integers(1, 6))
    al, q, L = math.exp(rng.normal(1, 2)), math.exp(rng.normal(-2, 2)), math.exp(rng.normal(3, 3))
    close(mwc_brute(al, q, L, n), mwc(al, q, L, n), 1e-9)
    nh = slope_loglog(lambda x: mwc(x, q, L, n), al)
    pR, pT = al / (1 + al), q * al / (1 + q * al)
    wR, wT = (1 + al) ** n, L * (1 + q * al) ** n
    fR = wR / (wR + wT)
    pbar = fR * pR + (1 - fR) * pT
    var = fR * (1 - fR) * (pR - pT) ** 2
    close(nh, 1 + (n - 1) * var / (pbar * (1 - pbar)), 2e-5)
    assert 1 - 1e-6 <= nh <= n + 1e-6

# ヘモグロビン（Yonetani と Laberge の表1、pH 7.4）
Ka_T, Ka_R, L0 = 0.010, 0.13, 1.6e3
q = Ka_T / Ka_R
Y = lambda p: mwc(Ka_R * p, q, L0, 4)
lo, hi = 1e-2, 1e4
for _ in range(100):
    m = math.sqrt(lo * hi)
    lo, hi = (m, hi) if Y(m) < 0.5 else (lo, m)
close(lo, 52, 1e-2)
close(slope_loglog(Y, lo), 1.70, 5e-3)
ps = np.logspace(0, 3, 601)
close(max(slope_loglog(Y, float(p)) for p in ps), 1.76, 5e-3)
close(q, 0.077, 3e-3)

# B4
al = 10.0
close((1 + al) ** 2, 100 * (1 + 0.01 * al) ** 2)
close(mwc(al, 0.01, 100, 2), 0.5)
close(slope_loglog(lambda x: mwc(x, 0.01, 100, 2), al), 202 / 121, 1e-5)


# ---- 転写 ----
def rnap(xP, xA=0.0, om=1.0, xR=0.0):
    st = {(0, 0, 0): 1.0, (1, 0, 0): xP, (0, 1, 0): xA, (1, 1, 0): om * xP * xA, (0, 0, 1): xR}
    Z = sum(st.values())
    return sum(w for k, w in st.items() if k[0] == 1) / Z


FA = rnap(0.01, 3, 20) / rnap(0.01)
close(FA, 61 * 1.01 / (4 + 0.01 * 61))
close(FA, 13.36, 1e-3)
close(61 / 4, 15.25)
close(rnap(0.01, 1e9, 20) / rnap(0.01), 20 * 1.01 / 1.2, 1e-5)
close(rnap(0.01, xR=3) / rnap(0.01), 1.01 / 4.01)
for x in (0.01, 0.3, 5):
    p0, pinf = rnap(0.01, 0, 20), rnap(0.01, 1e12, 20)
    norm = lambda y: (rnap(0.01, y, 20) - p0) / (pinf - p0)
    close(slope_loglog(norm, x), 1.0, 1e-5)
xR = 10 / 5e6 * math.exp(15)
close(math.exp(15), 3.27e6, 2e-3)
close(xR, 6.5, 1e-2)
close(1 / (1 + xR), 0.13, 3e-2)


# ---- 校正 ----
def kpr_network(f, a, b, m, l, kp, mp=0.0, kd=0.0):
    """状態 E, Cc, Cc*, Cw, Cw* の生成行列から誤り率の比を出す。"""
    Q = np.zeros((5, 5))
    for off, i in ((1.0, 1), (1 / f, 3)):
        C, D = i, i + 1
        Q[0, C] = a
        Q[C, 0] = b * off
        Q[C, D] = m
        Q[D, C] = mp
        Q[D, 0] = l * off + kp
        Q[0, D] = kd
    # D->E は捨てる率と生成率の和（生成は kp 分）
    p = stationary(Q)
    return p[4] / p[2]


def kpr_formula(f, b, m, l, kp):
    return (b + m) / (b / f + m) * (l + kp) / (l / f + kp)


for _ in range(100):
    f = rng.uniform(0.01, 0.9)
    a, b, m, l, kp = np.exp(rng.normal(0, 1.5, 5))
    eta = kpr_network(f, a, b, m, l, kp)
    close(eta, kpr_formula(f, b, m, l, kp), 1e-8)
    assert f * f < eta < 1
close(kpr_formula(0.01, 10, 0.5, 2, 0.1), 1.10e-4, 5e-3)
close((10 + 0.5) / (1000 + 0.5), 0.010495, 1e-3)
assert 1e-4 < kpr_formula(0.01, 10, 0.5, 2, 0.1) < 1e-2
close((2 + 0.1) / 0.1, 21)


def eta_drive(D, f=0.01, a=1.0, b=1.0, m=0.01, l=1.0, kp=0.01, mp=0.001):
    kd = a * m * l / (b * mp * math.exp(D))
    Y = lambda bb, ll: (kd * (bb + m) + m * a) / ((mp + ll + kp) * (bb + m) - m * mp)
    return Y(b / f, l / f) / Y(b, l)


for D in (0.0, 4.0, 8.0, 16.0):
    kd = 1 * 0.01 * 1 / (1 * 0.001 * math.exp(D))
    close(eta_drive(D), kpr_network(0.01, 1, 1, 0.01, 1, 0.01, 0.001, kd), 1e-6)
close(eta_drive(0), 0.01, 2e-2)
close(eta_drive(30), 1e-4, 3e-2)


# 平衡の下限：乱数の状態の重み
for _ in range(2000):
    J = int(rng.integers(1, 6))
    f = rng.uniform(0.001, 0.99)
    D = -math.log(f)
    a_c = np.exp(rng.normal(0, 2, J))
    a_w = a_c * np.exp(-rng.uniform(0, D, J))
    k = rng.uniform(0, 1, J) + 1e-9
    assert (k * a_w).sum() / (k * a_c).sum() >= f * (1 - 1e-12)


# C3: N段の校正を生成行列で
def multi_eta(N, f, a, b, m, l, kp):
    n = 1 + 2 * (N + 1)
    Q = np.zeros((n, n))
    idx = []
    for s, off in enumerate((1.0, 1 / f)):
        C = [1 + s * (N + 1) + i for i in range(N + 1)]
        idx.append(C)
        Q[0, C[0]] = a
        Q[C[0], 0] = b * off
        for i in range(N):
            Q[C[i], C[i + 1]] = m
        for i in range(1, N + 1):
            Q[C[i], 0] += l * off + (kp if i == N else 0)
    p = stationary(Q)
    return p[idx[1][-1]] / p[idx[0][-1]], m * p[idx[0][0]] / (kp * p[idx[0][-1]])


for N in (1, 2, 3):
    f, a, b, m, l, kp = 0.1, 1.0, 2.0, 0.7, 3.0, 0.4
    eta, act = multi_eta(N, f, a, b, m, l, kp)
    close(eta, (b + m) / (b / f + m) * ((l + m) / (l / f + m)) ** (N - 1) * (l + kp) / (l / f + kp), 1e-8)
    close(act, ((l + m) / m) ** (N - 1) * (l + kp) / kp, 1e-8)
eta, _ = multi_eta(3, 0.1, 1, 1, 1e-3, 1, 1e-3)
close(eta, 0.1 ** 4, 1e-2)

# ---- 演習の数値 ----
close(moments([(0, 1), (1, 1), (1, 1), (2, 9)], 1 / 3)[0], 1.0)
close(moments([(0, 1), (1, 1), (1, 1), (2, 9)], 1 / 3)[1], 0.75)
close(10 ** 6 / (10 ** 6 + 17576), 0.983, 1e-3)
close(8000 / 25576, 0.313, 1e-3)
close((5 ** 1.5 - 1) / (5 ** 1.5 + 1), 0.836, 1e-3)
close(20 * math.sqrt(5), 45, 1e-2)
th3 = lambda x: x * (1 + 4 * x) / (1 + 2 * x + 4 * x * x)
close(th3(0.5), 0.5)
close(slope_loglog(th3, 0.5), 4 / 3, 1e-6)
close(2 * 0.5 / (1 + 1 + 1), 1 / 3)
for th, c, L, s in ((0.5, 1, 11, 11 / 6), (0.8, 4, 20, 20 / 7.2)):
    close(c + 20 * th, L)
    close(slope_loglog(lambda x: bound_fraction(20, x, 1), L, 1e-5), s, 1e-4)

# ---- 独立検証の後に足した本文の値 ----
# 3.4節の対数と指数、右へずれた曲線の例
close(math.log(100 / 26.8), 1.317, 1e-3)
close(math.log(20 / 26.8), -0.293, 2e-3)
close(math.exp(3.555), 35.0, 1e-3)
close(math.exp(-0.790), 0.454, 1e-3)
close(hill(20, 2.7, 35), 0.18, 1e-2)
close(hill(100, 2.7) - hill(20, 2.7, 35), 0.79, 1e-2)

# 駆動の反例の閉じた式
for x in (0.3, 3.0, 30.0, 300.0):
    th = driven_theta(x)
    close(th / (1 - th), (1001 * x * x + 3003 * x) / (1001 * x + 1002002), 1e-9)
xh = -1 + math.sqrt(1002)
close(xh, 30.7, 3e-3)
close(1 + xh / (xh + 3) - xh / (xh + 1001), 1.88, 2e-3)

# 校正：f^2 に下がるのに要る駆動の目安 l/(f m')
close(math.log(1 / (0.01 * 0.001)), 11.5, 1e-2)
close(eta_drive(math.log(1e5)) / 1e-4, 2.0, 0.2)  # e^{Dmu}=l/(f m') では f^2 の約2倍
assert eta_drive(math.log(10 / 0.001)) > 8e-4  # e^{Dmu}=10 l/m' では f^2 の約10倍


def tree_nh(edges, nstate, bound, K):
    """全域木の定理で、各組の率 K（組×辺）について theta=1/2 の n_H を返す。"""
    out = [[e for e in edges if e[0] == v] for v in range(nstate)]
    deg = nstate // 2
    D = np.zeros((len(K), deg + 1))
    N = np.zeros((len(K), deg + 1))
    for root in range(nstate):
        others = [v for v in range(nstate) if v != root]
        for ch in itertools.product(*[out[v] for v in others]):
            nxt = {e[0]: e[1] for e in ch}
            ok = True
            for v in others:
                seen = set()
                while v != root and ok:
                    ok = v not in seen
                    seen.add(v)
                    v = nxt[v]
            if ok:
                w = np.prod(K[:, [e[2] for e in ch]], axis=1)
                (N if root in bound else D)[:, sum(e[3] for e in ch)] += w
    p = np.arange(deg + 1)
    lo, hi = np.full(len(K), -30.0), np.full(len(K), 30.0)
    for _ in range(70):
        m = (lo + hi) / 2
        X = np.exp(m)[:, None] ** p
        big = (N * X).sum(1) > (D * X).sum(1)
        hi, lo = np.where(big, m, hi), np.where(big, lo, m)
    X = np.exp(lo)[:, None] ** p
    return (N * X * p).sum(1) / (N * X).sum(1) - (D * X * p).sum(1) / (D * X).sum(1)


# D1 の4状態：総当たりと図の値。率の順は k1..k8
E4 = [(0, 1, 0, 1), (1, 0, 1, 0), (2, 3, 2, 1), (3, 2, 3, 0), (0, 2, 4, 0), (2, 0, 5, 0), (1, 3, 6, 0), (3, 1, 7, 0)]
grid = np.array(list(itertools.product(range(-2, 3), repeat=8)))
nh4 = tree_nh(E4, 4, {1, 3}, 10.0 ** grid)
ratio = np.abs(grid[:, [0, 3, 5, 6]].sum(1) - grid[:, [1, 2, 4, 7]].sum(1))
env = [1, 1.514, 1.802, 1.910, 1.958, 1.961, 1.961, 1.961, 1.961, 1.907, 1.739, 1.362, 1.000, 0.999, 0.990, 0.909, 0.500]
for a, v in enumerate(env):
    close(float(nh4[ratio == a].max()), v, 6e-4)
close(float(nh4.max()), 1.96, 1e-3)
best = np.array([[-2, -2, 2, 2, -2, 2, 2, -2]])
close(float(tree_nh(E4, 4, {1, 3}, 10.0 ** best)[0]), float(nh4.max()), 1e-9)

# D1 の6状態：梯子形。n_H<3 と、探索で見つけた約2.8の例
E6 = []
for a, b, xa in [(0, 3, 1), (1, 4, 1), (2, 5, 1), (0, 1, 0), (1, 2, 0), (3, 4, 0), (4, 5, 0)]:
    E6.append((a, b, len(E6), xa))
    E6.append((b, a, len(E6), 0))
ex6 = np.array([[-2, 2, 1.43, 2, 2, 1.9, -2, 2, -2, 2, 1.62, -2, 1.55, -2]])
close(float(tree_nh(E6, 6, {3, 4, 5}, 10.0 ** ex6)[0]), 2.82, 3e-3)
r6 = tree_nh(E6, 6, {3, 4, 5}, 10.0 ** rng.uniform(-2, 2, (2000, 14)))
assert r6.max() < 3

print("check_ch03: all assertions passed; max n_H/n over random states =", round(max_ratio, 3))
