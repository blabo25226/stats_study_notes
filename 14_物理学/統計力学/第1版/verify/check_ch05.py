"""第5章の本文と解答の数値、有限の場合の恒等式と反例を確かめる。

不一致があれば AssertionError で非0終了する。乱数は使わない（乱数の実験は sim_ch05.py）。
"""
import itertools
import math
import sys

import numpy as np

checks = 0


def ok(cond, name):
    global checks
    assert cond, name
    checks += 1


def close(x, y, tol, name):
    ok(abs(x - y) <= tol, f"{name}: {x} vs {y}")


def eta(m):
    p = (1 + m) / 2
    out = 0.0
    for q in (p, 1 - p):
        if q > 0:
            out -= q * math.log(q)
    return out


def eta_v(m):
    p = np.clip((1 + m) / 2, 1e-300, 1)
    q = np.clip((1 - m) / 2, 1e-300, 1)
    return -p * np.log(p) - q * np.log(q)


A = 0.25
mg = np.linspace(0, 1, 2000001)
etag = eta_v(mg)
m4 = mg ** 4


def sbar(e):
    k = e + m4 / 4
    v = np.where(k > 0, etag + A * np.log(np.where(k > 0, k, 1)), -np.inf)
    i = int(np.argmax(v))
    return float(v[i]), float(mg[i])


# ---- 表 5.1 の模型：一次転移 ----
b = 4 * (math.log(2) - etag[1:]) / m4[1:]
i = int(np.argmin(b))
bt, mt = float(b[i]), float(mg[1:][i])
close(bt, 2.7552, 6e-5, "beta_t")
close(mt, 0.9906, 6e-5, "m_t")
close(1 / bt, 0.3630, 6e-5, "T_t")
e2 = A / bt
e1 = e2 - mt ** 4 / 4
close(e2, 0.0907, 6e-5, "e2")
close(e1, -0.1500, 6e-5, "e1")
close(e2 - e1, 0.241, 6e-4, "latent heat per arrow")
close((e2 - e1) * 100 * 8.314, 200, 1.0, "latent heat J/mol")
# beta_t での最大点は m=0 と m=m_t の2か所だけ（格子の上で）
g = etag + bt * m4 / 4 - math.log(2)
close(float(g.max()), 0.0, 1e-9, "max g at beta_t")
near = mg[g > -1e-7]
ok(np.all((near < 0.05) | (np.abs(near - mt) < 0.01)), "only two maximisers")
# rate 関数は e1, e2 で 0、間で正
phi_t = -A * math.log(bt) + A * math.log(A) - A + float((etag + bt * m4 / 4).max())
for e in (e1, e2):
    close(phi_t + bt * e - sbar(e)[0], 0.0, 2e-7, "rate zero")
for e in np.linspace(e1 + 0.01, e2 - 0.01, 12):
    ok(phi_t + bt * e - sbar(e)[0] > 1e-5, "rate positive inside")


# ---- 負の比熱 ----
def T_of(m):
    return m ** 3 / math.atanh(m)


ms = np.linspace(1e-3, 1 - 1e-6, 999999)
Ts = ms ** 3 / np.arctanh(ms)
m0 = float(ms[np.argmax(Ts)])
close(m0, 0.889, 6e-4, "m0")
close(float(Ts.max()), 0.4958, 6e-5, "T(m0)")
close(m0 ** 4, 0.6258, 2e-4, "m0^4")
E0 = A * T_of(m0) - m0 ** 4 / 4
close(E0, -0.0325, 6e-5, "E(m0)")
ok(E0 < 0, "E(m0)<0")
# R=(1-m^2)artanh(m)/m は減少し、m0 で 1/3
R = (1 - ms ** 2) * np.arctanh(ms) / ms
ok(np.all(np.diff(R) < 0), "R decreasing")
close(float((1 - m0 ** 2) * math.atanh(m0) / m0), 1 / 3, 1e-5, "R(m0)")
# (E(m0),0) で sbar は狭義に凸（2階差分）
es = np.linspace(E0 + 1e-3, -1e-3, 30)
h = 4e-4
for e in es:
    ok(sbar(e + h)[0] - 2 * sbar(e)[0] + sbar(e - h)[0] > 0, "sbar convex")


# e_t：秩序のある枝と m=0 の入れ替わり
def diff_branch(e):
    k = e + m4[200000:] / 4
    v = etag[200000:] + A * np.log(k)
    return float(v.max()) - (math.log(2) + A * math.log(e))


lo, hi = 0.01, 0.06
ok(diff_branch(lo) > 0 > diff_branch(hi), "bracket e_t")
for _ in range(40):
    mid = (lo + hi) / 2
    if diff_branch(mid) > 0:
        lo = mid
    else:
        hi = mid
et = lo
close(et, 0.031, 6e-4, "e_t")
_, m_at = sbar(et - 1e-5)
close(m_at, 0.74, 6e-3, "m at e_t")
close((et + m_at ** 4 / 4) / A, 0.43, 6e-3, "T ordered at e_t")
close(et / A, 0.12, 5e-3, "T disordered at e_t")

# ---- 演習 B5 と本文の数値 ----
for m, at, T_txt, e_txt in [(0.75, 0.973, 0.4336, 0.0293), (0.85, 1.256, 0.4889, -0.0083)]:
    close(math.atanh(m), at, 6e-4, "artanh")
    close(m ** 3 / at, T_txt, 6e-5, "T B5")
    close((T_txt - m ** 4) / 4, e_txt, 6e-5, "e B5")
de, dT = 0.0293 - (-0.0083), 0.4336 - 0.4889
close(de / dT, -0.68, 5e-3, "heat capacity ratio")
close(8.314 * 100 * de, 31, 0.5, "J per mol")
close(-dT * 100, 5.5, 0.05, "K drop")


# ---- 2準位系 ----
def I(beta, y):
    return math.log1p(math.exp(-beta)) + beta * y - eta(2 * y - 1)


close(I(1, 0.5), 0.1201, 6e-5, "I1(0.5)")
close(I(1, 0.35), 0.0158, 1e-4, "I1(0.35)")
close(1000 * I(1, 0.35), 15.8, 0.1, "exponent")
for beta in (-1.3, 0.2, 1.0, 2.7):
    p = 1 / (math.exp(beta) + 1)
    for y in (0.05, 0.35, 0.5, 0.9):
        kl = y * math.log(y / p) + (1 - y) * math.log((1 - y) / (1 - p))
        close(I(beta, y), kl, 1e-12, "rate = KL")

# ---- 命題 5.15 と演習 B3：超幾何分布の分散 ----
for N, n, M in [(20, 7, 10), (50, 13, 20), (100, 80, 50)]:
    pm = [math.comb(M, k) * math.comb(N - M, n - k) / math.comb(N, n) for k in range(0, min(M, n) + 1)]
    mean = sum(k * p for k, p in enumerate(pm))
    var = sum((k - mean) ** 2 * p for k, p in enumerate(pm))
    y = n / N
    close(var, M * y * (1 - y) * (N - M) / (N - 1), 1e-9, "hypergeometric variance")

# ---- 定理 5.14 の具体例と、相対エントロピーの不等式 ----
for N in (100, 10000):
    n, k, j = 3 * N // 10, 4, 2
    r = math.comb(N - k, n - j) / math.comb(N, n)
    close(r, 0.3 ** j * 0.7 ** (k - j), 2 / N, "local equivalence")
beta = math.log(0.7 / 0.3)
for N in (60, 600):
    delta, k = 0.05, 3
    ns = [n for n in range(N + 1) if abs(n / N - 0.3) <= delta + 1e-12]
    tot = sum(math.comb(N, n) for n in ns)
    D = 0.0
    for x in itertools.product((0, 1), repeat=k):
        j = sum(x)
        P = sum(math.comb(N - k, n - j) for n in ns if n >= j) / tot
        D += P * math.log(P / (0.3 ** j * 0.7 ** (k - j)))
    muG = sum(math.comb(N, n) * 0.3 ** n * 0.7 ** (N - n) for n in ns)
    ok(D <= (2 * N * beta * delta - math.log(muG)) / (N // k) + 1e-12, "finite N bound of D")

# ---- 定理 5.3 と演習 B1：1次元の矢印の列 ----
J = 1.0
for beta in (-0.7, 0.4, 1.5):
    Z = {}
    for N in range(1, 11):
        Z[N] = sum(math.exp(beta * J * sum(x[i] * x[i + 1] for i in range(N - 1)))
                   for x in itertools.product((-1, 1), repeat=N))
        close(Z[N] / (2 * (2 * math.cosh(beta * J)) ** (N - 1)), 1.0, 1e-12, "Z chain")
        phi = math.log(2 * math.cosh(beta * J))
        ok(abs(math.log(Z[N]) / N - phi) <= abs(beta) * J / N + 1e-12, "chain bound")
    for N in range(1, 10):
        for M in range(1, 11 - N):
            f = math.exp(abs(beta) * J)
            ok(Z[N] * Z[M] / f - 1e-9 <= Z[N + M] <= f * Z[N] * Z[M] + 1e-9, "sub/super additivity")

# ---- 反例 5.6 ----
for beta in (0.2, 2.0):
    N = 4000
    a = N * math.log1p(math.exp(-beta))
    c = N * beta
    logZ = max(a, c) + math.log1p(math.exp(-abs(a - c)))
    close(logZ / N, max(math.log1p(math.exp(-beta)), beta), 1e-3, "ground state example")


# ---- 有限の N の丸まり（図 5.8） ----
def finite_E(N, T):
    m = 2 * np.arange(N + 1) / N - 1
    lw = np.array([math.lgamma(N + 1) - math.lgamma(k + 1) - math.lgamma(N - k + 1)
                   for k in range(N + 1)]) + N * m ** 4 / (4 * T)
    w = np.exp(lw - lw.max())
    return A * T - float(np.sum(w * m ** 4 / 4) / np.sum(w))


Tt = 1 / bt
jump_small = finite_E(20, Tt + 0.005) - finite_E(20, Tt - 0.005)
jump_big = finite_E(1000, Tt + 0.005) - finite_E(1000, Tt - 0.005)
ok(jump_small < 0.05 and jump_big > 0.2, "finite-size rounding")

# ---- 演習 A1, A2, A3 ----
for e in (0.3, 1.0, 4.0):
    bs = math.log(1 + 1 / e)
    val = bs * e - math.log(1 - math.exp(-bs))
    close(val, (1 + e) * math.log(1 + e) - e * math.log(e), 1e-12, "A1")
    for d in (-1e-3, 1e-3):
        ok((bs + d) * e - math.log(1 - math.exp(-bs - d)) > val, "A1 minimum")
    b2 = 3 / (2 * e)
    close(b2 * e - 1.5 * math.log(b2), 1.5 + 1.5 * math.log(2 * e / 3), 1e-12, "A2")
close(math.exp(-3), 0.050, 3e-4, "e^-3")
for s, v in [(-3, -0.048), (3, -0.952)]:
    x = math.exp(s)
    close(-x / (1 + x), v, 6e-4, "A3")

# ---- 演習 B2 ----
t = (-1 + math.sqrt(13)) / 6
z = 1 + t + t * t
close((t + 2 * t * t) / z, 0.5, 1e-12, "B2 mean")
close(t, 0.4343, 6e-5, "B2 t")
close(-math.log(t), 0.834, 6e-4, "B2 beta")
close(-math.log(t) * 0.5 + math.log(z), 0.901, 6e-4, "B2 s")
close(math.log(3), 1.099, 5e-4, "log 3")

# ---- 演習 B4 ----
e = np.linspace(-6, 6, 1200001)
s4 = 0.5 - np.minimum((e + 1) ** 2, (e - 1) ** 2)
bet = np.linspace(-6, 6, 1201)
phi4 = np.array([np.max(s4 - x * e) for x in bet])
ok(np.max(np.abs(phi4 - (0.5 + bet ** 2 / 4 + np.abs(bet)))) < 1e-8, "B4 phi")
for x, v in [(0.0, 0.5), (0.7, 0.5), (-1.0, 0.5), (1.6, 0.5 - 0.36), (-2.0, -0.5)]:
    close(float(np.min(bet * x + phi4)), v, 1e-4, "B4 hull")

# ---- 演習 C3：2本の組では sbar が凹 ----
grid = np.linspace(-0.45, 1.0, 146)
vals = []
for x in grid:
    k = x + mg ** 2 / 2
    vals.append(float(np.max(np.where(k > 0, etag + A * np.log(np.where(k > 0, k, 1)), -np.inf))))
ok(np.all(np.diff(vals, 2) < 1e-9), "C3 concave")

# ---- 演習 C3：停留点の一意性と、端の値 ----
ms3 = np.linspace(1e-3, 1 - 1e-6, 400000)
eb3 = A * ms3 / np.arctanh(ms3) - ms3 ** 2 / 2
ok(np.all(np.diff(eb3) < 0), "C3 e_b decreasing")
for x in (-0.45, -0.3, -0.1, 0.1, 0.24):
    k = x + mg ** 2 / 2
    v = np.where(k > 0, etag + A * np.log(np.where(k > 0, k, 1)), -np.inf)
    top = float(v.max())
    ok(top > float(v[-1]) and (x <= 0 or top > float(v[0])), "C3 interior maximum")
    close(A * mg[int(np.argmax(v))] / math.atanh(mg[int(np.argmax(v))]) - mg[int(np.argmax(v))] ** 2 / 2, x, 1e-4,  # 格子の最大点の位置の誤差は 1e-4 の程度
          "C3 stationary")
# C3 の (H2)：有限の N の log Z_N/N（定数は 0 にそろえる）が psi(beta) に近づく
def lbinom(N):
    return np.array([math.lgamma(N + 1) - math.lgamma(k + 1) - math.lgamma(N - k + 1) for k in range(N + 1)])


def phi_finite(N, beta, power):
    """A_N N^{aN} = 1 とした log Z_N / N。power=4 が本文の模型（m^4/4）、2 が演習 C3（m^2/2）"""
    m = 2 * np.arange(N + 1) / N - 1
    lw = lbinom(N) + beta * N * np.abs(m) ** power / power
    top = lw.max()
    return (top + math.log(float(np.exp(lw - top).sum())) + math.lgamma(A * N) - A * N * math.log(beta * N)) / N


for beta in (0.6, 1.4, 3.0):
    es3 = np.linspace(-0.4999, 3.0, 1401)
    psi = max(float(np.max(np.where(x + mg[::50] ** 2 / 2 > 0,
                                    etag[::50] + A * np.log(np.maximum(x + mg[::50] ** 2 / 2, 1e-300)), -np.inf))) - beta * x
              for x in es3)
    close(phi_finite(20000, beta, 2), psi, 2e-3, "C3 phi=psi")

# ---- 式 (5.11)：有限の N の log Z_N/N と極限 ----
for beta in (1.0, 2.7, 3.5):
    lim = -A * math.log(beta) + A * math.log(A) - A + float((etag + beta * m4 / 4).max())
    errs = [abs(phi_finite(N, beta, 4) - lim) for N in (200, 2000, 20000)]
    ok(errs[0] > errs[1] > errs[2] and errs[2] < 1e-3, "phi of the model")

# ---- 秩序のある枝（図 5.6）と e_t での跳び、内訳 ----
eb = A * Ts - ms ** 4 / 4
mp = float(ms[np.argmax(eb)])
close(mp, 0.598, 6e-4, "m_p")
close(float(eb.max()), 0.0455, 6e-5, "e_b(m_p)")
close(A * T_of(m_at), 0.107, 6e-4, "K before the jump")
close(et, 0.031, 6e-4, "K after the jump")
close(-m_at ** 4 / 4, -0.076, 6e-4, "potential before the jump")
for m, pot, kin in [(0.85, -0.1305, 0.1222), (0.75, -0.0791, 0.1084)]:
    close(-m ** 4 / 4, pot, 6e-5, "potential energy")
    close(A * T_of(m), kin, 6e-5, "kinetic energy")
close((-0.0791 + 0.1305) + (0.1084 - 0.1222), 0.0376, 1e-4, "energy balance")
close(0.241 * 8.314 * 100, 200, 1.0, "latent heat J/mol (text)")
close(A / (0.01 + sbar(0.01)[1] ** 4 / 4), 2.1191, 1e-3, "limit beta at 0.01")
# e=0.01 の2つの山と谷
close(sbar(0.01)[1], 0.81, 6e-3, "higher peak at e=0.01")
v01 = etag + A * np.log(0.01 + m4 / 4)
i_val = int(np.argmin(v01[:1200000]))
close(float(mg[i_val]), 0.21, 6e-3, "valley at e=0.01")
ok(v01[0] > v01[i_val] and v01[0] < v01.max(), "two peaks at e=0.01")


# ---- 2本の矢印の相関（5.7節の終わりと演習 D1） ----
def corr(N, logw):
    m = 2 * np.arange(N + 1) / N - 1
    w = np.exp(logw - logw.max())
    return (N * float((w * m * m).sum() / w.sum()) - 1) / (N - 1)


def corr_micro(N, e):
    m = 2 * np.arange(N + 1) / N - 1
    K = e + m ** 4 / 4
    return corr(N, np.where(K > 0, lbinom(N) + (A * N - 1) * np.log(np.where(K > 0, K, 1)), -np.inf))


# 相関の式そのものを、小さい N の全配置で確かめる
N = 8
num = den = 0.0
for x in itertools.product((-1, 1), repeat=N):
    mm = sum(x) / N
    k = -0.01 + mm ** 4 / 4
    w = k ** (A * N - 1) if k > 0 else 0.0
    num += w * x[0] * x[1]
    den += w
close(num / den, corr_micro(N, -0.01), 1e-12, "s1 s2 formula")
m_zero = float(ms[600000 + int(np.argmin(np.abs(eb[600000:])))])
close(m_zero, 0.834, 6e-4, "m at e=0")
close(m_zero * math.atanh(m_zero), 1.0, 1e-4, "m artanh m = 1")
close(m_zero ** 2, 0.695, 6e-4, "correlation at e=0")
close(mt ** 2, 0.981, 6e-4, "m_t^2")
for e, lim in [(-0.1, 0.924), (0.0, 0.695), (0.05, 0.0)]:
    close(corr_micro(10000, e), lim, 1.5e-3, "microcanonical correlation")
close(corr_micro(10000, et), 0.209, 1.5e-3, "correlation at e_t")
for beta in (2.5, 2.8, 3.5):
    N = 10000
    m = 2 * np.arange(N + 1) / N - 1
    c = corr(N, lbinom(N) + beta * N * m ** 4 / 4)
    ok(c < 1e-3 if beta < bt else c > mt ** 2 - 1e-3, "canonical correlation")

# ---- 確率の見積もりと直接の和（5.5節、演習 A4） ----
p = 1 / (1 + math.e)
close(p, 0.269, 6e-4, "p")


def tail(N, k0):
    k = np.arange(k0, N + 1)
    return float(np.exp(lbinom(N)[k0:] + k * math.log(p) + (N - k) * math.log(1 - p)).sum())


close(tail(100, 50) / 7.5e-7, 1.0, 0.01, "tail N=100")
close(tail(1000, 350) / 1.1e-8, 1.0, 0.01, "tail N=1000")
close(math.exp(-12) / 6e-6, 1.0, 0.03, "e^-12")
close(math.exp(-1000 * I(1, 0.35)) / 1.4e-7, 1.0, 0.04, "e^{-NI}")
close(1e22 * I(1, 0.5) / 1.2e21, 1.0, 0.01, "exponent for 1e22")

# ---- (H3) を外す例：確率 1/(N+1) ----
for N in (5, 50):
    beta = 1.0
    logZ = N * math.log1p(math.exp(-beta))
    extra = beta * N ** 2 + logZ - math.log(N)      # 足した状態の数の対数（重み）
    lw = extra - beta * N ** 2                       # ボルツマン因子を掛けた後
    close(1 / (1 + math.exp(logZ - lw)), 1 / (N + 1), 1e-12, "no exponential tightness")

# ---- beta<0 では f は sup になる（5.3節） ----
ys = np.linspace(1e-9, 1 - 1e-9, 200001)
sb2 = -ys * np.log(ys) - (1 - ys) * np.log(1 - ys)
for beta in (-1.0, 1.0):
    fval = -math.log(1 + math.exp(-beta)) / beta
    vals2 = ys - sb2 / beta
    close(float(vals2.max() if beta < 0 else vals2.min()), fval, 1e-8, "f as inf / sup")

# ---- 命題 (K4)：二項係数の評価 ----
for N in (1, 7, 60):
    for k in range(N + 1):
        en = math.exp(N * eta(2 * k / N - 1))
        ok(en / (N + 1) <= math.comb(N, k) * (1 + 1e-12) and math.comb(N, k) <= en * (1 + 1e-12), "binomial bounds")

# ---- 5.2節：1/r の斥力では 1 個あたりのエネルギーが N^(2/3) で増える ----
prev = None
for n in (4, 6, 8, 10):
    g3 = np.array(list(itertools.product(range(n), repeat=3)), dtype=float)
    d = np.sqrt(((g3[:, None, :] - g3[None, :, :]) ** 2).sum(-1))
    per = float((1 / d[np.triu_indices(n ** 3, 1)]).sum()) / n ** 3
    ratio = per / n ** 2
    ok(0.85 < ratio < 1.0 and (prev is None or ratio > prev), "1/r repulsion")
    prev = ratio

# ---- 演習 C2：安定の条件 1/C1 + 1/C2 > 0 と 2階微分の符号 ----
for s2, r2, lam in [(0.5, -2.0, 3.0), (0.5, -2.0, 5.0), (0.3, -0.2, 0.5), (-0.4, -1.0, 2.0)]:
    T0 = 1.3
    second = s2 + r2 / lam
    C1, C2 = -1 / (T0 ** 2 * s2), -lam / (T0 ** 2 * r2)
    ok((second < 0) == (1 / C1 + 1 / C2 > 0), "C2 stability")

# ---- 演習 D1 (1)：縮退度 g のときのレート関数 ----
for g_, beta, y in [(3, 0.7, 0.4), (2, -0.5, 0.8), (5, 1.5, 0.1)]:
    z_ = 1 + g_ * math.exp(-beta)
    p_ = g_ * math.exp(-beta) / z_
    r1 = beta * y - eta(2 * y - 1) - y * math.log(g_) + math.log(z_)
    kl = y * math.log(y / p_) + (1 - y) * math.log((1 - y) / (1 - p_))
    t_ = math.log(y * (1 - p_) / (p_ * (1 - y)))
    cr = t_ * y - math.log(1 - p_ + p_ * math.exp(t_))
    close(r1, kl, 1e-12, "D1 rate")
    close(cr, kl, 1e-12, "D1 Cramer")

# ---- 命題 5.10 の後：1個あたりの体積が違う2相では、体積を決めた F は折れず、圧力を決めた G は折れる ----
# 単位のない簡単な2相の模型。g_i(T,p) = -c_i T log T + v_i p - k p^2/2（i=0 が低温の相）。T=1, p=0 で共存する。
C_, V_, K_ = (1.0, 2.0), (1.03, 1.0), 0.01


def g_two(T, p):
    return tuple(-C_[i] * T * np.log(T) + V_[i] * p - K_ * p * p / 2 for i in (0, 1))


def h_two(T, p):  # h = g + T s,  s = -dg/dT = c_i (log T + 1)
    return tuple(C_[i] * T + V_[i] * p - K_ * p * p / 2 for i in (0, 1))


v_fix = 1.015
Ts = np.linspace(0.93, 1.07, 141)
pg = np.linspace(-4, 4, 800001)
F_ = np.array([(np.minimum(*g_two(T, pg)) - pg * v_fix).max() for T in Ts])  # F = sup_p (g - p v)
eT, thetas = [], []
for T in Ts:
    p = T * math.log(T) / (V_[1] - V_[0])  # 共存の圧力
    th = (v_fix - (V_[1] - K_ * p)) / (V_[0] - V_[1])  # 体積の釣り合いから、相0の割合
    if not 0 <= th <= 1:  # 1相だけ
        i = 0 if th > 1 else 1
        p, th = (V_[i] - v_fix) / K_, 1.0 - i
    h0, h1 = h_two(T, p)
    eT.append(th * h0 + (1 - th) * h1 - p * v_fix)
    thetas.append(th)
eT, thetas = np.array(eT), np.array(thetas)
ok(thetas[0] == 1 and thetas[-1] == 0 and ((thetas > 0) & (thetas < 1)).sum() > 50, "one / two / one phase")
ok((np.diff(eT) > 0).all() and np.diff(eT).max() < 0.05, "fixed volume: e increases with T without a jump")
num_e = -Ts[1:-1] ** 2 * (F_[2:] / Ts[2:] - F_[:-2] / Ts[:-2]) / (Ts[2:] - Ts[:-2])  # e = -T^2 d(F/T)/dT
ok(np.abs(num_e - eT[1:-1]).max() < 0.02, "e from F agrees with the volume balance")
h0, h1 = h_two(1.0, 0.0)
close(h1 - h0, 1.0, 1e-12, "fixed pressure: latent heat")
slope = [(min(g_two(1 + d, 0.0)) - min(g_two(1.0, 0.0))) / d for d in (-1e-6, 1e-6)]
close(slope[0] - slope[1], 1.0, 1e-4, "fixed pressure: kink of G")

# ---- beta_t での2本の矢印の相関（3つの最大点の重みを、前の係数から見積もる） ----
wt = 1 / math.sqrt((1 - mt ** 2) * abs(-1 / (1 - mt ** 2) + 3 * bt * mt ** 2))
close(wt, 1.09, 6e-3, "weight of +-m_t relative to m=0")
close(2 * wt / (1 + 2 * wt) * mt ** 2, 0.67, 6e-3, "correlation at beta_t")
_n = 20000
_k = np.arange(_n + 1)
_m = 2 * _k / _n - 1
_lg = np.array([math.lgamma(_n + 1) - math.lgamma(i + 1) - math.lgamma(_n - i + 1) for i in _k]) + bt * _n * _m ** 4 / 4
_p = np.exp(_lg - _lg.max())
close((_p * _m ** 2).sum() / _p.sum(), 0.67, 2e-2, "correlation at beta_t, N=20000")

# ---- 衛星の速さ ----
GM, Re = 3.986e14, 6.371e6
close(math.sqrt(GM / (Re + 4e5)) / 1e3, 7.67, 5e-3, "v 400 km")
close(math.sqrt(GM / (Re + 3e5)) / 1e3, 7.73, 5e-3, "v 300 km")

print("python", sys.version.split()[0], "numpy", np.__version__)
print(f"check_ch05: {checks} checks passed")
print(f"beta_t={bt:.5f} m_t={mt:.5f} e1={e1:.5f} e2={e2:.5f} m0={m0:.5f} E(m0)={E0:.5f} e_t={et:.5f} m(e_t)={m_at:.4f}")
