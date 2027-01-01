"""第5章の本文と解答の数値・恒等式の検算。不一致なら非0で終わる。

式を写すだけにせず、反応の行列の指数関数（状態を大きい数で打ち切る）、数値微分、
乱数の道など、別の方法で同じ値が出ることを確かめる。
"""
import math
from math import comb, exp, log

import numpy as np
from scipy.linalg import expm
from scipy.optimize import minimize
from scipy.special import gammaln, hyp1f1
from scipy.stats import norm, poisson, binom

FAIL = []


def check(name, ok, info=""):
    print(("ok  " if ok else "NG  ") + name + (f"  [{info}]" if info else ""))
    if not ok:
        FAIL.append(name)


def close(a, b, tol=1e-9):
    return abs(a - b) <= tol * max(1.0, abs(b))


def gen(k, d, K):
    """移入死滅過程のQ行列（行が出発点）。箱{0..K}で切り出し、対角には外へ出る率も残す。"""
    Q = np.zeros((K + 1, K + 1))
    for x in range(K + 1):
        if x < K:
            Q[x, x + 1] = k
        if x > 0:
            Q[x, x - 1] = d * x
        Q[x, x] = -(k + d * x)
    return Q


def pmf(y, x, s, mu):
    return sum(binom.pmf(m, x, s) * poisson.pmf(y - m, mu) for m in range(min(x, y) + 1))


# ---- 1. 手計算の道 ----
T = 40.0
ev = [(3, 1), (5, -1), (12, -1), (18, 1), (24, 1), (27, -1), (33, -1), (36, -1)]
x, t0, H, obs, grid = 2, 0.0, 0.0, [], [0, 10, 20, 30, 40]
states = []
for t, j in ev:
    H += x * (t - t0)
    x += j
    t0 = t
    states.append(x)
H += x * (T - t0)


def at(t):
    return 2 + sum(j for s, j in ev if s <= t)


Nb = sum(j == 1 for _, j in ev)
Nd = sum(j == -1 for _, j in ev)
check("道の滞在時間の和=68", H == 68 and Nb == 3 and Nd == 5, f"H={H}, Nb={Nb}, Nd={Nd}")
check("10分ごとの値", [at(t) for t in grid] == [2, 2, 2, 2, 0])
print("     完全観測: k=%.4f d=%.4f" % (Nb / T, Nd / H))


# 同じ道の離散観測の尤度
def nll(p, tr, D):
    k, d = np.exp(p)
    s = exp(-d * D)
    mu = k / d * (1 - s)
    return -sum(math.log(pmf(b, a, s, mu)) for a, b in tr)


tr = [(2, 2), (2, 2), (2, 2), (2, 0)]
best = min((minimize(nll, np.log([a, b]), args=(tr, 10.0), method="Nelder-Mead",
                     options={"xatol": 1e-10, "fatol": 1e-12, "maxiter": 4000})
            for a in (0.03, 0.3, 2) for b in (0.02, 0.2, 1)), key=lambda r: r.fun)
kk, dd = np.exp(best.x)
print("     離散観測の最尤: k=%.5g d=%.5g nll=%.6f" % (kk, dd, best.fun))
print("     完全観測の推定値での離散の対数尤度 %.4f, 最大 %.4f" % (-nll(np.log([3 / 40, 5 / 68]), tr, 10.0), -best.fun))
# d を大きくする方向（定常ポアソン）の対数尤度
for d_ in (1.0, 10.0, 100.0):
    r = minimize(lambda p: nll([p[0], log(d_)], tr, 10.0), [log(1.5 * d_)], method="Nelder-Mead")
    print("     d=%g を固定した最大 %.6f (k/d=%.4f)" % (d_, -r.fun, math.exp(r.x[0]) / d_))
lim = max(sum(math.log(poisson.pmf(b, r)) for _, b in tr) for r in np.linspace(0.5, 3, 25001))
print("     定常ポアソンの極限 %.6f" % lim)

# ---- 2. 最尤推定量とマルチンゲール（乱数の道） ----
rng = np.random.default_rng(1)
k, d, T = 3.0, 1.0, 2.0
Mk, Md, Hs, Ns = [], [], [], []
for _ in range(20000):
    x, t, nb, nd, h = 0, 0.0, 0, 0, 0.0
    while True:
        a = k + d * x
        w = rng.exponential(1 / a)
        if t + w > T:
            h += x * (T - t)
            break
        h += x * w
        t += w
        if rng.random() < k / a:
            x += 1
            nb += 1
        else:
            x -= 1
            nd += 1
    Mk.append(nb - k * T)
    Md.append(nd - d * h)
    Hs.append(h)
    Ns.append(nd)
Mk, Md = np.array(Mk), np.array(Md)
se = Md.std() / math.sqrt(len(Md))
check("E[N_d - d H]=0 (3SE)", abs(Md.mean()) < 3 * se, f"{Md.mean():.4f}, se {se:.4f}")
check("E M_d^2 = d E H (3%)", abs((Md ** 2).mean() / (d * np.mean(Hs)) - 1) < 0.03)

# ---- 3. ジャンプ連鎖 ----
rho = 2.0
K = 60
pi = poisson.pmf(np.arange(K + 1), rho)
a0 = np.array([rho + x for x in range(K + 1)])  # k=2, d=1
nu = pi * a0
nu /= nu.sum()
R = gen(rho, 1.0, K)
R = R - np.diag(np.diag(R))
R = R / R.sum(1)[:, None]
check("nu R = nu（出生死滅）", np.abs(nu @ R - nu)[:40].max() < 1e-12)
check("出来事の前の状態の平均 rho+1/2", close((nu * np.arange(K + 1)).sum(), rho + 0.5, 1e-10))
pg = np.array([0.8, 0.2])
a0g = np.array([1.0, 4.0])
check("2状態の遺伝子: nu=(1/2,1/2)", np.allclose(pg * a0g / (pg @ a0g), [0.5, 0.5]))

# ---- 4. 純死滅・移入死滅の遷移確率 ----
n, d, D = 6, 0.7, 0.9
Q = np.zeros((n + 1, n + 1))
for x in range(1, n + 1):
    Q[x, x - 1] = d * x
    Q[x, x] = -d * x
P = expm(Q * D)
check("純死滅は二項分布", np.allclose(P[n], binom.pmf(np.arange(n + 1), n, exp(-d * D))))
k, d, D = 2 * log(2), log(2), 1.0
P = expm(gen(k, d, 60) * D)
check("移入死滅 p(y|2) 二項+ポアソン", all(close(P[2, y], pmf(y, 2, 0.5, 1.0), 1e-10) for y in range(8)))
check("p(2|2)=7/(8e), p(0|2)=1/(4e)", close(P[2, 2], 7 / (8 * math.e), 1e-10) and close(P[2, 0], 1 / (4 * math.e), 1e-10))
print("     p(2|2)=%.4f p(0|2)=%.4f 尤度=%.5g" % (P[2, 2], P[2, 0], P[2, 2] ** 3 * P[2, 0]))


# 純死滅の情報量の比（数値の和で）
def info_ratio(x, d, D, h=1e-5):
    def lp(dd_):
        return np.log(binom.pmf(np.arange(x + 1), x, exp(-dd_ * D)))
    sc = (lp(d + h) - lp(d - h)) / (2 * h)
    disc = (binom.pmf(np.arange(x + 1), x, exp(-d * D)) * sc ** 2).sum()
    full = x * (1 - exp(-d * D)) / d ** 2
    return disc / full


for u in (0.5, 1.0, 3.0, 5.0):
    r = (u / 2 / math.sinh(u / 2)) ** 2
    check(f"情報の比 u={u}", close(info_ratio(8, u, 1.0), r, 1e-6), f"{r:.4f}")

# 最適な間隔 u = 2(1-e^{-u})
u = 1.0
for _ in range(200):
    u = 2 * (1 - exp(-u))
g = lambda u: u * u * exp(-u) / (1 - exp(-u))
check("最適な u≈1.5936", abs(u - 1.5936) < 1e-4 and g(u) > g(u - 0.01) and g(u) > g(u + 0.01), f"{u:.6f}")
check("付表の値の符号 g(1.5)<0<g(1.7)", 1.5 - 2 * (1 - 0.2231) < 0 < 1.7 - 2 * (1 - 0.1827),
      f"{1.5-2*(1-0.2231):.4f}, {1.7-2*(1-0.1827):.4f}")

# ---- 5. 有限状態射影 ----
k, d, D = 2.0, 1.0, 1.0
s = exp(-d * D)
mu = k / d * (1 - s)
print("     FSP (k=2,d=1,Δ=1):")
for K, x, y in [(6, 2, 2), (6, 2, 6), (8, 2, 6), (12, 2, 6)]:
    PJ = expm(gen(k, d, K) * D)
    p = pmf(y, x, s, mu)
    pj = PJ[x, y]
    eps = 1 - PJ[x].sum()
    check(f"0<=pJ<=p<=pJ+eps K={K},y={y}", pj <= p + 1e-15 and p <= pj + eps + 1e-15)
    print("       K=%2d %d->%d p=%.4e pJ=%.4e eps=%.3e 相対誤差=%.3f 対数の誤差=%.4f 上界=%.4f" % (
        K, x, y, p, pj, eps, (p - pj) / p, log(p / pj), log(1 + eps / pj)))
# 演習: x=y=1, J={1}
k, d = 2 * log(2), log(2)
PJ = exp(-(k + d) * 1.0)
p = pmf(1, 1, 0.5, 1.0)
check("演習B4: pJ=1/8, p=1/e", close(PJ, 0.125) and close(p, exp(-1)), f"log比 {log(p/PJ):.4f}, 上界 {log(8):.4f}")

# ---- 6. スナップショットと時系列 ----
# 定常の移入死滅、間隔Δの時系列の平均の分散と、独立とみなした分散の比
s, n = 0.5, 10
C = np.array([[s ** abs(i - j) for j in range(n)] for i in range(n)])
ratio = C.sum() / n
check("R_n の式", close(ratio, 1 + 2 * sum((1 - h / n) * s ** h for h in range(1, n))), f"R_10={ratio:.4f}")


# ---- 7. テレグラフの定常分布: 最尤とモーメント法の漸近分散 ----
def tele_pmf(a, b, r, N):
    n = np.arange(N + 1)
    logpref = n * math.log(r) - gammaln(n + 1) + gammaln(a + n) - gammaln(a) - gammaln(a + b + n) + gammaln(a + b)
    # クンマー変換 M(a+n, c+n, -r) = e^{-r} M(b, c+n, r)（正の項の和で安定）
    return np.exp(logpref - r) * hyp1f1(b, a + b + n, r)


def tele_compare(a, b, r, N):
    th = np.array([a, b, r], float)
    p = tele_pmf(*th, N)
    assert abs(p.sum() - 1) < 1e-10
    # 生成行列の定常分布と一致するか
    Q = np.zeros((2 * (N + 1), 2 * (N + 1)))
    for m in range(N + 1):
        for g in (0, 1):
            i = 2 * m + g
            if g == 0:
                Q[i, i + 1] += a
            else:
                Q[i, i - 1] += b
                if m < N:
                    Q[i, i + 2] += r
            if m > 0:
                Q[i, i - 2] += m
    np.fill_diagonal(Q, Q.diagonal() - Q.sum(1))
    A = Q.T.copy()
    A[0] = 1
    rhs = np.zeros(len(A))
    rhs[0] = 1
    st = np.linalg.solve(A, rhs)
    assert np.abs(st[0::2] + st[1::2] - p).max() < 1e-9
    sc = []
    for i in range(3):
        h = 1e-5 * th[i]
        e = np.eye(3)[i] * h
        sc.append((tele_pmf(*(th + e), N) - tele_pmf(*(th - e), N)) / (2 * h))
    sc = np.array(sc)
    mask = p > 1e-300
    I = (sc[:, mask] / p[mask]) @ sc[:, mask].T
    V_ml = np.linalg.inv(I)
    n = np.arange(N + 1.0)
    F = np.array([n, n * (n - 1), n * (n - 1) * (n - 2)])
    m = F @ p
    cov = (F * p) @ F.T - np.outer(m, m)

    def est(m):
        r1, r2, r3 = m[0], m[1] / m[0], m[2] / m[1]
        c = 2 * (r3 - r2) / (2 * r2 - r1 - r3)
        rr = c * (r2 - r1) + r2
        al = r1 * c / rr
        return np.array([al, c - al, rr])

    check(f"モーメント法が真値を戻す ({a},{b},{r})", np.allclose(est(m), th, rtol=1e-8))
    J = np.zeros((3, 3))
    for i in range(3):
        h = 1e-6 * m[i]
        e = np.eye(3)[i] * h
        J[:, i] = (est(m + e) - est(m - e)) / (2 * h)
    V_mm = J @ cov @ J.T
    se_ml = np.sqrt(np.diag(V_ml))
    se_mm = np.sqrt(np.diag(V_mm))
    print("     (α,β,ρ)=(%g,%g,%g) sqrt(n)SE 最尤 %s  モーメント %s  比 %s" % (
        a, b, r, np.round(se_ml, 3), np.round(se_mm, 3), np.round(se_mm / se_ml, 3)))
    return se_ml, se_mm


tele_compare(1, 1, 4, 40)
tele_compare(1, 2, 20, 90)
tele_compare(0.5, 0.5, 20, 90)

# 例題2.6の値
r1, r2, r3 = 4, 6, 36 / 5
c = 2 * (r3 - r2) / (2 * r2 - r1 - r3)
rr = c * (r2 - r1) + r2
print("     例題2.6: c=%.4f rho=%.4f alpha=%.4f" % (c, rr, r1 * c / rr))

# ---- 8. LNA ----
p0 = math.exp(-0.3)
sd = math.sqrt(0.3)
q0 = norm.cdf((0.5 - 0.3) / sd) - norm.cdf((-0.5 - 0.3) / sd)
qneg = norm.cdf((-0.5 - 0.3) / sd)
print("     平均0.3: Poisson P0=%.4f, 正規(連続補正) P0=%.4f, 負の側 %.4f" % (p0, q0, qneg))
# 線形の場合の平均と分散（ODEと厳密な分布）
k, d, x0, t = 4.0, 1.0, 3, 0.8
h = 1e-4
m, V = float(x0), 0.0
for i in range(int(round(t / h))):
    def f(m, V):
        return np.array([k - d * m, -2 * d * V + k + d * m])
    y = np.array([m, V])
    k1 = f(*y)
    k2 = f(*(y + h / 2 * k1))
    k3 = f(*(y + h / 2 * k2))
    k4 = f(*(y + h * k3))
    m, V = y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
P = expm(gen(k, d, 60) * t)[x0]
n = np.arange(61)
em = P @ n
ev_ = P @ n ** 2 - em ** 2
s = exp(-d * t)
check("LNAの平均と分散は厳密", close(m, em, 1e-7) and close(V, ev_, 1e-7)
      and close(em, k / d + (x0 - k / d) * s) and close(ev_, x0 * s * (1 - s) + k / d * (1 - s)))
# 演習B5: 平均2, 分散2 で P(Y=0)
ex = math.exp(-2)
ap = norm.cdf((0.5 - 2) / math.sqrt(2)) - norm.cdf((-0.5 - 2) / math.sqrt(2))
print("     B5: 厳密 %.4f 正規 %.4f（付表 Φ(1.06), Φ(1.77): %.4f）" % (ex, ap, (1 - 0.8554) - (1 - 0.9616)))

# 双安定
Om = 50
K = 200
fp = lambda x: 0.1 + 2 * x * x / (1 + x * x)
Q = np.zeros((K + 1, K + 1))
for n_ in range(K + 1):
    if n_ < K:
        Q[n_, n_ + 1] = Om * fp(n_ / Om)
    if n_ > 0:
        Q[n_, n_ - 1] = n_
    Q[n_, n_] = -(Q[n_].sum() - Q[n_, n_])
roots = np.roots([1, -2.1, 1, -0.1])
check("固定点 0.1367, 0.5, 1.4633", np.allclose(np.sort(roots.real), [0.1367, 0.5, 1.4633], atol=5e-5))
fpd = 4 * 0.5 / (1 + 0.25) ** 2
check("f+'(0.5)-1=0.28, B=1", close(fpd - 1, 0.28) and close(fp(0.5) + 0.5, 1.0))
for t in (4.0, 8.0):
    P = expm(Q * t)[25]
    x = np.arange(K + 1) / Om
    V = (math.exp(0.56 * t) - 1) / 0.56
    sdx = math.sqrt(V / Om)
    mid = P[(x >= 0.3) & (x <= 0.7)].sum()
    midl = norm.cdf(0.7, 0.5, sdx + 0) - norm.cdf(0.3, 0.5, sdx)
    print("     t=%g: V=%.3f sd=%.3f 厳密 P(x<0.5)=%.3f P(0.3..0.7)=%.3f  LNA P(0.3..0.7)=%.3f P(x<0)=%.3f  上の箱の確率 %.1e"
          % (t, V, sdx, P[x < 0.5].sum(), mid, midl, norm.cdf(0, 0.5, sdx), P[-10:].sum()))

# 本文の図と値（Ω=100, t=8）
Om, K = 100, 350
Q = np.zeros((K + 1, K + 1))
for n_ in range(K + 1):
    if n_ < K:
        Q[n_, n_ + 1] = Om * fp(n_ / Om)
    if n_ > 0:
        Q[n_, n_ - 1] = n_
    Q[n_, n_] = -(Q[n_].sum() - Q[n_, n_])
P = expm(Q * 8.0)[50]
x = np.arange(K + 1) / Om
sdx = math.sqrt((math.exp(0.56 * 8) - 1) / 0.56 / Om)
vals = [P[x <= 0.3].sum(), P[(x >= 0.3) & (x <= 0.7)].sum(), P[(x >= 1.1) & (x <= 1.8)].sum(),
        norm.cdf(0.7, 0.5, sdx) - norm.cdf(0.3, 0.5, sdx), norm.cdf(0, 0.5, sdx), sdx]
print("     Ω=100 t=8:", np.round(vals, 3), "端の確率", P[-20:].sum())
check("Ω=100の値", np.allclose(vals, [0.44, 0.19, 0.23, 0.127, 0.344, 1.248], atol=0.006))
low = x[np.argmax(np.where(x < 0.5, P, 0))]
high = x[np.argmax(np.where(x > 0.5, P, 0))]
check("2つの山 0.14, 1.23", abs(low - 0.14) < 0.015 and abs(high - 1.23) < 0.015, f"{low}, {high}")

# ---- 9. EM: 端点を与えた反応の回数と滞在時間 ----
def estep(x, y, k, d, D):
    s = exp(-d * D)
    mu = k / d * (1 - s)
    w = np.array([binom.pmf(m, x, s) * poisson.pmf(y - m, mu) for m in range(min(x, y) + 1)])
    p = w.sum()
    Em = (np.arange(len(w)) * w).sum() / p
    EB = y - Em + k * D - mu
    ED = x + EB - y
    tau = 1 / d - D * s / (1 - s)
    EH = D * Em + (x - Em + y - Em) * tau + k * (D * (1 + s) / d - 2 * (1 - s) / d ** 2)
    return Em, EB, ED, EH, p


Em, EB, ED, EH, p = estep(2, 2, 2 * log(2), log(2), 1.0)
check("E[m]=8/7, E[B]=6/7+2log2-1", close(Em, 8 / 7) and close(EB, 6 / 7 + 2 * log(2) - 1), f"EB={EB:.4f}, EH={EH:.4f}")
print("     EM1歩: k=%.4f d=%.4f" % (EB / 1.0, ED / EH))
for x, y, k, d, D in [(2, 2, 1.3, 0.7, 1.0), (5, 1, 3.0, 1.2, 0.6), (0, 4, 2.0, 0.5, 2.0), (3, 7, 4.0, 1.0, 1.5)]:
    Em, EB, ED, EH, p = estep(x, y, k, d, D)
    lp = lambda k_, d_: math.log(expm(gen(k_, d_, 60) * D)[x, y])
    h = 1e-5
    gk = (lp(k + h, d) - lp(k - h, d)) / (2 * h)
    gd = (lp(k, d + h) - lp(k, d - h)) / (2 * h)
    check(f"フィッシャーの恒等式 {x}->{y}", close(gk, EB / k - D, 1e-6) and close(gd, ED / d - EH, 1e-6))
# EMは対数尤度を下げない
tr = [(0, 3), (3, 5), (5, 4), (4, 4)]
k, d = 1.0, 0.3
prev = -1e18
mono = True
for it in range(60):
    stats = [estep(a, b, k, d, 0.5) for a, b in tr]
    L = sum(math.log(st[4]) for st in stats)
    mono &= L >= prev - 1e-12
    prev = L
    k = sum(st[1] for st in stats) / (0.5 * len(tr))
    d = sum(st[2] for st in stats) / sum(st[3] for st in stats)
check("EMの単調性", mono)

# ---- 10. 解答の数値 ----
# A1: 遺伝子のオン・オフの道
on_t, off_t = [(0, 1), (5, 6), (10, 12)], [(1, 5), (6, 10)]
check("A1", (sum(b - a for a, b in on_t), sum(b - a for a, b in off_t)) == (4, 8))
# B1: 3状態 0<->1<->2
Q = np.array([[-2, 2, 0], [1, -3, 2], [0, 2, -2]], float)
A = Q.T.copy()
A[0] = 1
pi = np.linalg.solve(A, [1, 0, 0])
a0 = -np.diag(Q)
nu = pi * a0 / (pi @ a0)
check("B1 pi と nu", np.allclose(pi, np.array([1, 2, 2]) / 5) and np.allclose(nu, [1 / 6, 1 / 2, 1 / 3]))
check("B1 平均 6/5, 7/6", close(pi @ [0, 1, 2], 1.2) and close(nu @ [0, 1, 2], 7 / 6))
# B2
Em, EB, ED, EH, p = estep(1, 1, 2 * log(2), log(2), 1.0)
check("B2 p=1/e, E[m]=1/2", close(p, exp(-1)) and close(Em, 0.5), f"EB={EB:.4f} ED={ED:.4f}")
# C1: 純死滅の (d_i,h_i) のモーメント
d, T = 0.8, 1.5
s = exp(-d * T)
tau = np.random.default_rng(2).exponential(1 / d, 2_000_000)
di = (tau <= T).astype(float)
hi = np.minimum(tau, T)
check("C1 E d=1-s, E h=(1-s)/d, Var(d-δh)=1-s",
      abs(di.mean() - (1 - s)) < 2e-3 and abs(hi.mean() - (1 - s) / d) < 2e-3 and abs(np.var(di - d * hi) - (1 - s)) < 3e-3)
# C3: 2時点のスナップショット（t1, 2t1）。デルタ法の分散を乱数で確かめる
k, d, t1, n = 10.0, 1.0, 0.7, 400
a = math.exp(-d * t1)
m1, m2 = k / d * (1 - a), k / d * (1 - a * a)
check("C3 比 1+a", close(m2 / m1, 1 + a))
g = np.random.default_rng(3)
ah = g.poisson(m2 * n, 400000) / g.poisson(m1 * n, 400000) - 1
v = n * ah.var()
check("C3 aの漸近分散", abs(v / ((1 + a) * (2 + a) / m1) - 1) < 0.02, f"{v:.4f}")
# B5 の分散
t = math.log(2)
check("B5 平均=分散=2", close(4 * (1 - math.exp(-t)), 2))

# 推定値の幅の例題
check("区間の例題", close(1.96 / math.sqrt(3), 1.1316, 1e-4) and abs(exp(1.13) - 3.10) < 0.01 and abs(exp(0.877) - 2.40) < 0.01)
# 2状態の離散観測の最尤推定量（行列指数関数と数値の最大化で確かめる）
n00, n01, n10, n11 = 16, 4, 3, 7


def nll2(z):
    a, b = np.exp(z)
    P = expm(np.array([[-a, a], [b, -b]]) * 1.0)
    return -(n00 * log(P[0, 0]) + n01 * log(P[0, 1]) + n10 * log(P[1, 0]) + n11 * log(P[1, 1]))


r = minimize(nll2, np.log([1.0, 1.0]), method="Nelder-Mead", options={"xatol": 1e-10, "fatol": 1e-12, "maxiter": 4000})
check("2状態の最尤", np.allclose(np.exp(r.x), [-0.4 * log(0.5), -0.6 * log(0.5)], rtol=1e-5), str(np.round(np.exp(r.x), 4)))
# 移入死滅のLNAの雑音の分散（数値積分）
k, d, D, x0 = 4.0, 1.3, 0.7, 9.0
s, rho = exp(-d * D), k / d
for i in (1, 3):
    u = np.linspace((i - 1) * D, i * D, 20001)
    phi = rho + (x0 - rho) * np.exp(-d * u)
    f = np.exp(-2 * d * (i * D - u)) * (k + d * phi)
    Qnum = ((f[1:] + f[:-1]) / 2 * np.diff(u)).sum()
    phiprev = rho + (x0 - rho) * exp(-d * (i - 1) * D)
    check(f"LNAのQ_{i}", close(Qnum, phiprev * s * (1 - s) + rho * (1 - s), 1e-7))

# モーメント法の例題と EM の M 段階
for r, want in (((2, 3, 3.6), (1, 2, 6)), ((2, 3, 4.5), None)):
    r1, r2, r3 = r
    c_ = 2 * (r3 - r2) / (2 * r2 - r1 - r3)
    rr = c_ * (r2 - r1) + r2
    al = r1 * c_ / rr
    if want:
        check("モーメントの例題(1)", np.allclose([al, c_ - al, rr], want))
    else:
        check("モーメントの例題(2)", close(c_, -6))
Em, EB, ED, EH, p = estep(2, 2, 2 * log(2), log(2), 1.0)
check("EM の M 段階", abs(EB - 1.243) < 1e-3 and abs(EH - 2.016) < 1e-3 and abs(ED / EH - 0.617) < 1e-3)
# 図の2状態の道: オンの時間と切り替えの直後の数
check("図の道", (6 - 5) + (11 - 10) + (18 - 16) == 4 and 18 - 4 == 14)

# 読み違いのある2状態の例題（状態の列の総当たりと比べる）
Pm = np.array([[0.8, 0.2], [0.3, 0.7]])
em_ = np.array([0.2, 0.9])
mu0 = np.array([0.6, 0.4])
L = sum(mu0[a] * Pm[a, b] * em_[b] * Pm[b, c_] * em_[c_] for a in (0, 1) for b in (0, 1) for c_ in (0, 1))
check("読み違いの例題 L=0.2892", close(L, 0.2892) and close((mu0 @ em_) ** 2, 0.2304))

# 誤差のある観測のカルマンフィルタ（同時正規分布の密度と比べる）
from scipy.stats import multivariate_normal
cov = np.array([[1.5 + 1, 0.5 * 1.5], [0.5 * 1.5, 0.25 * 1.5 + 1.5 + 1]])
joint = multivariate_normal(mean=[2, 2], cov=cov).pdf([3, 1])
seq = norm.pdf(1, 0, math.sqrt(2.5)) * norm.pdf(-1.3, 0, math.sqrt(2.65))
check("カルマンの例題の尤度", close(joint, seq))

# ---- 11. 表の値と本文の範囲、追加の演習 ----
def rnd(v, ref, unit):
    return abs(v - ref) <= unit / 2 * 1.0001


k, d, D = 2.0, 1.0, 1.0
s = exp(-d * D)
mu = k / d * (1 - s)
# 表5.2: (K, 遷移, p, pJ, w, 対数の誤差, 上界)。None は「<1e-4」
for K, x, y, tp, tpj, tw, tl, tu in [
        (6, 2, 2, "0.294", "0.294", "6.1e-3", "0.0003", "0.020"),
        (6, 2, 6, "8.2e-3", "6.7e-3", "6.1e-3", "0.21", "0.65"),
        (8, 2, 6, "8.2e-3", "8.2e-3", "2.0e-4", "0.0026", "0.024"),
        (12, 2, 6, "8.2e-3", "8.2e-3", "5.4e-8", None, None)]:
    PJ = expm(gen(k, d, K) * D)
    p, pj, w = pmf(y, x, s, mu), PJ[x, y], 1 - PJ[x].sum()
    vals = [(p, tp), (pj, tpj), (w, tw), (log(p / pj), tl), (log(1 + w / pj), tu)]
    ok = True
    for val, txt in vals:
        if txt is None:
            ok &= val < 1e-4
            continue
        mant, _, ex = txt.partition("e")
        unit = 10.0 ** (-len(mant.partition(".")[2]) + int(ex or 0))
        ok &= rnd(val, float(txt), unit)
    check(f"表5.2 K={K} {x}->{y}", ok, " ".join("%.4g" % v for v, _ in vals))

# 表5.3 と「6〜34%」
ratios = []
for th, N, ml, mm in [((1, 1, 4), 40, ("7.9", "17.2", "19.9"), ("10.6", "22.6", "25.1")),
                      ((1, 2, 20), 90, ("2.46", "12.3", "55.2"), ("2.73", "13.4", "58.8")),
                      ((0.5, 0.5, 20), 90, ("1.06", "1.72", "16.4"), ("1.21", "1.94", "18.1"))]:
    a_, b_ = tele_compare(*th, N)
    for val, txt in zip(list(a_) + list(b_), ml + mm):
        check(f"表5.3 {th} {txt}", rnd(val, float(txt), 10.0 ** -len(txt.partition(".")[2])), f"{val:.4f}")
    ratios += list(b_ / a_ - 1)
check("表5.3の比は7〜34%", rnd(min(ratios), 0.07, 0.01) and rnd(max(ratios), 0.34, 0.01),
      f"{min(ratios):.4f}, {max(ratios):.4f}")

# 表5.4 の比（理論と3シード）
base = {"k": (0.158, 0.158, 0.158, 0.158), "d": (0.0210, 0.0211, 0.0216, 0.0214)}
B_ = {"k": (0.398, 0.380, 0.395, 0.383), "d": (0.0665, 0.0649, 0.0654, 0.0654)}
C_ = {"k": (0.776, 0.811, 0.771, 0.788), "d": (0.133, 0.139, 0.133, 0.134)}
for name, tab, lo, hi in (("B/A", B_, 2.4, 3.2), ("C/A", C_, 4.9, 6.6)):
    r = [v / u for key in base for v, u in zip(tab[key], base[key])]
    check(f"表5.4の比 {name}", rnd(min(r), lo, 0.1) and rnd(max(r), hi, 0.1), f"{min(r):.3f}, {max(r):.3f}")

# 演習A5
Lg = log(6)
check("演習A5", rnd(0.4 * Lg, 0.717, 1e-3) and rnd(0.6 * Lg, 1.075, 1e-3) and 3 / 5 + 3 / 5 >= 1)
# 演習B6
Em, EB, ED, EH, p = estep(1, 1, 2 * log(2), log(2), 1.0)
k2, d2 = EB, ED / EH
s2 = exp(-d2)
check("演習B6", rnd(EB, 0.886, 1e-3) and rnd(EH, 1.0573, 1e-4) and rnd(d2, 0.838, 1e-3)
      and pmf(1, 1, s2, k2 / d2 * (1 - s2)) >= p, f"L: {p:.5f} -> {pmf(1, 1, s2, k2 / d2 * (1 - s2)):.5f}")
# 演習B7: 同時正規分布と比べる
cov = np.array([[3 + 1, 0.5 * 3], [0.5 * 3, 0.25 * 3 + 3 + 1]])
joint = multivariate_normal(mean=[4, 4], cov=cov).pdf([6, 5])
seq = norm.pdf(2, 0, 2) * norm.pdf(0.25, 0, math.sqrt(67 / 16))
m21 = 4 + cov[1, 0] / cov[0, 0] * 2
v21 = cov[1, 1] - cov[1, 0] ** 2 / cov[0, 0]
check("演習B7", close(joint, seq) and close(m21, 4.75) and close(v21, 67 / 16) and close(cov[1, 1], 19 / 4))

print("失敗", len(FAIL), FAIL)
raise SystemExit(1 if FAIL else 0)
