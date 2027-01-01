"""第11章の本文と解答の数値・有限の反例・恒等式の確認。乱数は使わない。不一致なら非0で終わる。"""
import sys

import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.linalg import expm
from scipy.optimize import brentq, minimize_scalar
from scipy.special import gamma as gamma_fn
from scipy.stats import binom, gamma, ncx2, norm, poisson

n_fail = 0


def ok(name, cond):
    global n_fail
    if not cond:
        n_fail += 1
        print("FAIL", name)


def close(name, a, b, tol=5e-4):
    ok(f"{name}: {a} vs {b}", abs(a - b) <= tol)


# ---- 図11.1 の道（出生死滅、X0=2、期間2） ----
ev = [(0.3, -1), (0.5, 1), (0.8, -1), (1.4, 1), (1.6, -1), (1.8, 1)]
x, t, G, rb, rd, obs = 2, 0.0, 0.0, 0, 0, {0: 2}
for s, d in ev:
    if t < 1 < s:
        obs[1] = x
    G += x * (s - t)
    t, x = s, x + d
    rb += d == 1
    rd += d == -1
G += x * (2 - t)
obs[2] = x
ok("path counts", (rb, rd) == (3, 3) and obs == {0: 2, 1: 1, 2: 2})
close("integral", G, 3.0, 1e-12)
close("khat", rb / 2, 1.5, 1e-12)
close("dhat", rd / G, 1.0, 1e-12)

# ---- 例題：3時点 (2,1,2)、p=1/2 ----


def bd(y, x, rho, p=0.5):
    j = np.arange(0, min(x, y) + 1)
    return float(np.sum(binom.pmf(j, x, p) * poisson.pmf(y - j, rho * (1 - p))))


for lam in (0.3, 1.0, 2.5):
    close("p(1|2)", bd(1, 2, 2 * lam), np.exp(-lam) * (lam + 2) / 4, 1e-12)
    close("p(2|1)", bd(2, 1, 2 * lam), np.exp(-lam) * lam * (lam + 2) / 4, 1e-12)
lam_hat = (-1 + np.sqrt(17)) / 4
close("score root", -2 + 1 / lam_hat + 2 / (lam_hat + 2), 0, 1e-12)
r = minimize_scalar(lambda r: -np.log(bd(1, 2, r) * bd(2, 1, r)), bounds=(0.01, 20), method="bounded",
                    options={"xatol": 1e-10})
close("rho exact", r.x, 2 * lam_hat, 1e-6)
close("rho exact value", 2 * lam_hat, 1.5616, 5e-5)
close("khat discrete", 2 * lam_hat * np.log(2), 1.0824, 5e-4)


def cir(y, x, rho, p=0.5):
    c = 4 / (1 - p)
    return c * ncx2.pdf(c * (y + rho), 8 * rho, c * (x + rho) * p)


def gauss_re(y, x, rho):
    return norm.pdf(y, (rho + x) / 2, np.sqrt(x / 4 + rho / 2))


def mle_rho(f):
    g = minimize_scalar(f, bounds=(0.05, 20), method="bounded", options={"xatol": 1e-10})
    return g.x


r_cir = mle_rho(lambda r: -np.log(cir(1, 2, r) * cir(2, 1, r)))
r_re = mle_rho(lambda r: -np.log(gauss_re(1, 2, r) * gauss_re(2, 1, r)))


def nll_path(r):
    phi1 = (r + 2) / 2
    a = norm.pdf(1, phi1, np.sqrt(2 / 4 + r / 2))
    b = norm.pdf(2, (r + 1) / 2, np.sqrt(phi1 / 4 + r / 2))
    return -np.log(a * b)


r_path = mle_rho(nll_path)
print(f"rho: exact {2*lam_hat:.4f} cle {r_cir:.4f} restart {r_re:.4f} path {r_path:.4f}")
close("rho cle", r_cir, 1.508, 1e-3)
close("rho restart", r_re, 1.297, 1e-3)
close("rho path", r_path, 1.162, 1e-3)
# 非再出発型の平均と分散の式
for rr in (0.7, 2.0):
    phi1 = (rr + 2) / 2
    phi2 = (rr + phi1) / 2
    close("path mean", phi2 + 0.5 * (1 - phi1), (rr + 1) / 2, 1e-12)
    close("path var", phi1 / 4 + rr / 2, (5 * rr + 2) / 8, 1e-12)

# 遷移分布の表（rho=2, x=2, p=1/2）
table = []
for y in range(7):
    table.append((y, bd(y, 2, 2.0), gauss_re(y, 2, 2.0), cir(y, 2, 2.0)))
    print("y=%d exact %.4f lna %.4f cle %.4f" % table[-1])
exp_tab = [(0.0920, 0.0859, 0.0850), (0.2759, 0.2334, 0.2814), (0.3219, 0.3257, 0.3226),
           (0.1993, 0.2334, 0.1980), (0.0805, 0.0859, 0.0799), (0.0238, 0.0162, 0.0238), (0.0055, 0.0016, 0.0056)]
for (y, a, b, c), e in zip(table, exp_tab):
    for v, w in zip((a, b, c), e):
        close(f"table y={y}", v, w, 6e-5)
close("lna mass below -0.5", norm.cdf(-0.5, 2, np.sqrt(1.5)), 0.0206, 5e-4)
m = quad(lambda y: y * cir(y, 2, 2.0), -2, 40)[0]
v = quad(lambda y: (y - 2) ** 2 * cir(y, 2, 2.0), -2, 40)[0]
close("cle mean", m, 2.0, 1e-6)
close("cle var", v, 1.5, 1e-6)

# 定常分布の3次中心モーメントはポアソンとガンマ近似で一致、4次は違う
for rho in (0.5, 2.0, 7.0):
    k4 = lambda a, b: 3 * a * (a + 2) / b ** 4
    close("m3", 2 * 4 * rho / 2 ** 3, rho, 1e-12)
    close("m4 gamma", k4(4 * rho, 2), 3 * rho ** 2 + 1.5 * rho, 1e-12)
    g = gamma(4 * rho, scale=0.5)
    close("m4 scipy", g.expect(lambda y: (y - g.mean()) ** 4), 3 * rho ** 2 + 1.5 * rho, 1e-5)
    close("m4 poisson", poisson(rho).expect(lambda y: (y - rho) ** 4), rho + 3 * rho ** 2, 1e-6)

# ---- 有限状態射影の例題（k=2log2, delta=log2, 間隔1, 箱 {0..4}） ----


def Amat(k, d, K):
    n = np.arange(K + 1)
    return np.diag(-(k + d * n)) + np.diag(np.full(K, k), -1) + np.diag(d * n[1:], 1)


k, d = 2 * np.log(2), np.log(2)
for K in (3, 4, 6, 10):
    E = expm(Amat(k, d, K))
    w = 1 - E.sum(axis=0)
    pj = (E[1, 2], E[2, 1])
    pe = (bd(1, 2, 2.0), bd(2, 1, 2.0))
    for a, b, e in zip(pj, pe, (w[2], w[1])):
        ok("fsp sandwich", -1e-12 <= b - a <= e + 1e-12)
    L, LJ = pe[0] * pe[1], pj[0] * pj[1]
    gap = np.log(L / LJ)
    bnd = np.log1p(w[2] / pj[0]) + np.log1p(w[1] / pj[1])
    print(f"K={K} w2={w[2]:.4f} w1={w[1]:.4f} pJ={pj[0]:.4f},{pj[1]:.4f} p={pe[0]:.4f},{pe[1]:.4f} "
          f"L={L:.5f} LJ={LJ:.5f} gap={gap:.4f} bound={bnd:.4f}")
    if K == 3:
        print("K3", w[2], w[1], pj, gap, bnd)
    if K == 10:
        ok("K10 bound small", bnd < 3e-4)
for K, val in ((3, 1.469), (4, 1.552), (6, 1.5615)):
    def nll(r, K=K):
        E = expm(Amat(r * d, d, K))
        return -np.log(E[1, 2] * E[2, 1])
    rr = mle_rho(nll)
    print(f"box K={K} rho_hat={rr:.4f}")
    close(f"box {K}", rr, val, 1e-3)

# 隠れた観測の上界（p^J の積と道が箱を出ない確率）：小さい場合を全列挙
k, d, K = 2.0, 1.0, 5
E = expm(Amat(k, d, K))
Ebig = expm(Amat(k, d, 40))
mu = np.zeros(K + 1); mu[2] = 1
g = lambda z, x: binom.pmf(z, x, 0.6)
al, alb = mu.copy(), np.r_[mu, np.zeros(35)]
for z in (1, 2, 0):
    al = g(z, np.arange(K + 1)) * (E @ al)
    alb = g(z, np.arange(41)) * (Ebig @ alb)
wt = 1 - np.linalg.matrix_power(E, 3)[:, 2].sum()
ok("hidden bound", 0 <= alb.sum() - al.sum() <= wt)
w1 = 1 - E.sum(axis=0)
ok("w accumulate", wt <= 3 * w1.max() + 1e-12)

# ---- 定理11.3・11.4 の確認用の恒等式：テレグラフの gamma ----
kon, koff, kk, dd = 0.5, 1.0, 8.0, 1.0
pon = kon / (kon + koff)
close("var on", kon / (1 - pon), 0.75, 1e-12)
close("var off", koff / pon, 3.0, 1e-12)
close("var k", kk / pon, 24.0, 1e-12)
close("var d", dd / (kk * pon / dd), 0.375, 1e-12)

# ---- 二量体化：平均の微分は平均だけでは決まらない ----
for dist in ({2: 1.0}, {0: 0.5, 4: 0.5}):
    m = sum(x * p for x, p in dist.items())
    f2 = sum(x * (x - 1) * p for x, p in dist.items())
    ok("mean 2", m == 2)
    close("f2", f2, 2.0 if 2 in dist else 6.0, 1e-12)

# ---- 正規閉包の負の分散（3A -> A, a=x(x-1)(x-2), X0=3） ----


def closure(t, u):
    m, V = u
    r = [1, m]
    for j in range(2, 5):
        r.append(m * r[-1] + (j - 1) * V * r[-2])
    Ea = r[3] - 3 * r[2] + 2 * r[1]
    ExA = r[4] - 3 * r[3] + 2 * r[2]
    dm = -2 * Ea
    d2 = -4 * ExA + 4 * Ea
    return [dm, d2 - 2 * m * dm]


sol = solve_ivp(closure, (0, 1), [3, 0], method="Radau", rtol=1e-10, atol=1e-12, dense_output=True)
for t in (0.1, 1.0):
    q = np.exp(-6 * t)
    mc, Vc = sol.sol(t)
    print(f"closure t={t}: m={mc:.3f} V={Vc:.3f} exact m={1+2*q:.3f} V={4*q*(1-q):.3f}")
close("cl m1", sol.sol(1.0)[0], 2.058, 1e-3)
close("cl V1", sol.sol(1.0)[1], -0.643, 1e-3)
close("ex V1", 4 * np.exp(-6) * (1 - np.exp(-6)), 0.0099, 5e-5)
ts = np.linspace(0, 1, 100001)
t0 = ts[np.argmax(sol.sol(ts)[1] < 0)]
print("closure V<0 from t =", t0)
close("t0", t0, 0.80, 5e-3)

# ---- 化学ランジュバン方程式の負の確率（rho=1） ----
p_neg = gamma(4, scale=0.5).cdf(1.0)
close("cle neg formula", p_neg, 1 - 19 / 3 * np.exp(-2), 1e-12)
close("cle neg value", 1 - 19 / 3 * 0.1353, 0.1431, 5e-5)

# ---- テレグラフの線形ノイズ近似（k_on=k_off=0.3, k=30, delta=1） ----
al_, be_, rho = 0.3, 0.3, 30.0
c = al_ + be_
mean = rho * al_ / c
var = mean * (1 + rho * be_ / (c * (c + 1)))
close("tele mean", mean, 15, 1e-12)
close("tele var", var, 155.625, 1e-9)
close("normal at 15", norm.pdf(15, mean, np.sqrt(var)), 0.0320, 5e-5)
close("normal below -0.5", norm.cdf(-0.5, mean, np.sqrt(var)), 0.107, 5e-4)

# ---- 演習 ----
# A1：テレグラフの道
events = [(2, "on"), (3, "b"), (4, "b"), (5, "off"), (6, "d"), (7, "on"), (8, "b"), (9, "d")]
g_, n_, t, r = 0, 1, 0, dict(on=0, off=0, b=0, d=0)
G = dict(on=0.0, off=0.0, b=0.0, d=0.0)
for s, e in events + [(10, None)]:
    dt = s - t
    G["on"] += (1 - g_) * dt; G["off"] += g_ * dt; G["b"] += g_ * dt; G["d"] += n_ * dt
    t = s
    if e:
        ok("legal", not (e == "b" and g_ == 0))
        r[e] += 1
        g_ = 1 if e == "on" else 0 if e == "off" else g_
        n_ += 1 if e == "b" else -1 if e == "d" else 0
ok("A1 r", (r["on"], r["off"], r["b"], r["d"]) == (2, 1, 3, 2))
ok("A1 G", (G["on"], G["off"], G["b"], G["d"]) == (4, 6, 6, 20))
# A2
close("A2 mean", 5 / 5, 1.0, 1e-12)
close("A2 var", 5 / 25, 0.2, 1e-12)
close("A2 zero", 2 / 5, 0.4, 1e-12)
# B1: E min(tau,T)*2
kap, T = 0.7, 1.3
close("B1 EG", 2 * quad(lambda t: np.exp(-2 * kap * t), 0, T)[0], (1 - np.exp(-2 * kap * T)) / kap, 1e-10)
# B2: 純出生では箱の中で厳密
K, c, dt = 6, 1.7, 0.8
A = np.diag(np.full(K + 1, -c)) + np.diag(np.full(K, c), -1)
E = expm(A * dt)
for x in range(K + 1):
    for y in range(K + 1):
        close("B2 pmf", E[y, x], poisson.pmf(y - x, c * dt) if y >= x else 0.0, 1e-12)
    close("B2 w", 1 - E[:, x].sum(), poisson.sf(K - x, c * dt), 1e-12)
# B3: 間引きの同じ同時分布（lag 1）と、2つの時差
rho, s, q = 3.0, 0.6, 0.5


def joint(rho, s, q, N=25):
    c11 = rho * q * q * s
    c1 = rho * q - c11
    P = np.zeros((N, N))
    for a in range(N):
        for i in range(N - a):
            for j in range(N - a):
                P[a + i, a + j] += poisson.pmf(a, c11) * poisson.pmf(i, c1) * poisson.pmf(j, c1)
    return P


q2 = 0.8
P1 = joint(rho, s, q)
P2 = joint(rho * q / q2, q * s / q2, q2)
ok("B3 same law", np.abs(P1 - P2).max() < 1e-12)
# 直接の和でも確かめる（X0, 生き残り, 新生, 間引き）
N = 30
px = poisson.pmf(np.arange(N), rho)
D = np.zeros((8, 8))
born = poisson.pmf(np.arange(N), rho * (1 - s))
thin = np.array([[binom.pmf(y, x, q) for x in range(2 * N)] for y in range(8)])
trans = np.zeros((2 * N, N))
for x in range(N):
    sv = binom.pmf(np.arange(x + 1), x, s)
    conv = np.convolve(sv, born)
    trans[:len(conv), x] = conv[:2 * N]
D = (thin[:, :N] * px) @ (thin @ trans).T
ok("B3 direct", np.abs(D[:6, :6] - P1[:6, :6]).max() < 1e-10)
# C1: rho の漸近分散
k, d, T = 2.0, 0.5, 3.0
rho = k / d
grad = np.array([1 / d, -k / d ** 2])
V = np.diag([k / T, d / (rho * T)])
close("C1 var", grad @ V @ grad, 2 * rho / (d * T), 1e-12)
# C2: 母集団の規準は p0 で最大
p0, x0 = 0.6, 4


def crit(p, restart):
    tot = 0.0
    dist = {x0: 1.0}
    for i in range(1, 4):
        new = {}
        for x, pr in dist.items():
            for y in range(x + 1):
                w = pr * binom.pmf(y, x, p0)
                new[y] = new.get(y, 0) + w
                if restart and x == 0:
                    continue
                v = p * (1 - p) * (x if restart else x0 * p ** (i - 1))
                tot += w * (-0.5 * np.log(v) - (y - p * x) ** 2 / (2 * v))
        dist = new
    return tot


for restart in (True, False):
    res = minimize_scalar(lambda p: -crit(p, restart), bounds=(0.05, 0.95), method="bounded",
                          options={"xatol": 1e-9})
    close(f"C2 restart={restart}", res.x, p0, 1e-5)

# ---- ガンマ事前分布（alpha=beta=1）と3時点の観測：事後分布は3つのガンマの混合 ----
w = np.array([c_ * gamma_fn(1 + j) / 3 ** (1 + j) for j, c_ in ((1, 4), (2, 4), (3, 1))])
w = w / w.sum()
for v_, e_ in zip(w, (6 / 11, 4 / 11, 1 / 11)):
    close("mix weight", v_, e_, 1e-12)
dens = lambda l: np.exp(-3 * l) * l * (l + 2) ** 2
close("mix mean", quad(lambda l: l * dens(l), 0, 60)[0] / quad(dens, 0, 60)[0], 28 / 33, 1e-8)

# ---- 箱が1点 {2} のとき ----
close("one-state pJ", expm(np.array([[-(2 * np.log(2) + 2 * np.log(2))]]))[0, 0], 1 / 16, 1e-12)
close("one-state p", bd(2, 2, 2.0), 7 * np.exp(-1) / 8, 1e-12)

# ---- 箱の大きさの表 ----
k_, d_ = 2 * np.log(2), np.log(2)
pe_ = (bd(1, 2, 2.0), bd(2, 1, 2.0))
for K, row in ((3, (0.2107, 0.066, 0.853)), (4, (0.0597, 0.0050, 0.265)),
               (6, (0.0025, 0.0000, 0.011)), (8, (0.0001, 0.0000, 0.0002))):
    E = expm(Amat(k_, d_, K))
    w_ = 1 - E.sum(axis=0)
    gap_ = np.log(pe_[0] * pe_[1] / (E[1, 2] * E[2, 1]))
    bnd_ = np.log1p(w_[2] / E[1, 2]) + np.log1p(w_[1] / E[2, 1])
    print(f"boxtable K={K} w2={w_[2]:.6f} gap={gap_:.3e} bound={bnd_:.3e}")

# ---- 離散観測のフィッシャー情報（定常、k=2, delta=1） ----


def logp_row(k, d, x, D, ny=40):
    p = np.exp(-d * D)
    sv = binom.pmf(np.arange(x + 1), x, p)
    born = poisson.pmf(np.arange(ny), k / d * (1 - p))
    return np.convolve(sv, born)[:ny]


def asym_var(D, k=2.0, d=1.0, h=1e-5):
    I = np.zeros((2, 2))
    for x in range(25):
        px = poisson.pmf(x, k / d)
        row = logp_row(k, d, x, D)
        dk = (logp_row(k + h, d, x, D) - logp_row(k - h, d, x, D)) / (2 * h)
        dd_ = (logp_row(k, d + h, x, D) - logp_row(k, d - h, x, D)) / (2 * h)
        m_ = row > 1e-14
        S = np.array([dk[m_], dd_[m_]])
        I += px * (S / row[m_]) @ S.T
    return D * np.diag(np.linalg.inv(I))


for D, ek, ed in ((0.01, 2.051, 0.513), (0.1, 2.636, 0.658), (0.5, 8.027, 1.986), (1.0, 21.706, 5.345),
                  (2.0, 108.838, 26.896), (3.0, 547.170, 136.135)):
    vk, vd = asym_var(D)
    print("fisher D=%g k %.3f delta %.3f" % (D, vk, vd))
    close("fisher k", vk, ek, 2e-3 * ek)
    close("fisher d", vd, ed, 2e-3 * ed)

# ---- 二量体化の線形ノイズ近似（kappa=0.5, x0=2, Omega=1, t=1） ----
kap_ = 0.5
s_ = solve_ivp(lambda t, u: [-2 * kap_ * u[0] ** 2, -8 * kap_ * u[0] * u[1] + 4 * kap_ * u[0] ** 2],
               (0, 1), [2.0, 0.0], rtol=1e-11, atol=1e-13)
close("dimer phi", s_.y[0, -1], 2 / 3, 1e-8)
close("dimer V", s_.y[1, -1], 104 / 243, 1e-8)
close("dimer exact mean", 2 * np.exp(-1), 0.7358, 5e-5)
close("dimer exact var", 4 * np.exp(-1) * (1 - np.exp(-1)), 0.930, 5e-4)

# ---- 雑音つき観測の2歩（p=1/2, rho=2, R=1, y=(1,2), X0=2） ----
S1 = 1.5 + 1
m1 = 2 + 1.5 / S1 * (1 - 2)
P1_ = 1.5 - 1.5 ** 2 / S1
close("kf m1", m1, 1.4, 1e-12)
close("kf P1", P1_, 0.6, 1e-12)
close("kf pred m2 path", 0.5 * m1 + (2 - 0.5 * 2), 1.7, 1e-12)
close("kf S2 path", 0.25 * P1_ + 1.5 + 1, 2.65, 1e-12)
phi2_ = solve_ivp(lambda t, u: [2 * np.log(2) - np.log(2) * u[0],
                                -2 * np.log(2) * u[1] + 2 * np.log(2) + np.log(2) * u[0]],
                  (0, 1), [m1, P1_], rtol=1e-11, atol=1e-13).y[:, -1]
close("kf restart mean", phi2_[0], 1.7, 1e-8)
close("kf restart S", phi2_[1] + 1, 2.5, 1e-8)

# ---- オイラー法の1歩が負になる確率 ----
close("euler neg", norm.cdf(-2 * 0.5 / np.sqrt(2 * 0.5)), 0.1587, 5e-5)

# ---- 正規閉包の式の形 ----
for m_, V_ in ((3.0, 0.0), (1.5, 0.3), (2.2, 0.5)):
    am = m_ * (m_ - 1) * (m_ - 2)
    a1 = 3 * m_ ** 2 - 6 * m_ + 2
    Ea_ = am + 3 * (m_ - 1) * V_
    dm_ = -2 * Ea_
    dV_ = 4 * Ea_ - 4 * (a1 * V_ + 3 * V_ ** 2)
    ref = closure(0, (m_, V_))
    close("closure dm", dm_, ref[0], 1e-10)
    close("closure dV", dV_, ref[1], 1e-10)

# ---- 隠れた観測の例題（X0=0, p=1/2, rho=2, q=1/2, z=(1,1)） ----
k_, d_ = 2 * np.log(2), np.log(2)
zs = binom.pmf(1, np.arange(41), 0.5)
for K in (40, 3, 5):
    E = expm(Amat(k_, d_, K))
    al = np.zeros(K + 1); al[0] = 1
    out = []
    for _ in range(2):
        al = zs[:K + 1] * (E @ al)
        out.append(al.sum())
    w0 = 1 - np.linalg.matrix_power(E, 2)[:, 0].sum()
    print(f"hidden ex K={K} L1={out[0]:.5f} L2={out[1]:.5f} w={w0:.5f}")
    if K == 40:
        L1e, L2e = out
    else:
        ok("hidden ex bound", 0 <= L2e - out[1] <= w0)
close("hidden L1", L1e, 0.5 * np.exp(-0.5), 1e-9)

# ---- 反応の種類が見えない場合（図の道） ----
for k0 in np.linspace(0, 3, 121):
    for b0 in np.linspace(0, 2, 81):
        if k0 + b0 > 0:
            ok("boundary max", 3 * np.log(k0 + b0) - 2 * k0 - 3 * b0 <= 3 * np.log(1.5) - 3 + 1e-12)

# ---- 条件つきの出生回数（箱の鎖に出生回数を足して直接数える） ----
lam_ = (-1 + np.sqrt(17)) / 4
k1 = 2 * lam_ * np.log(2)


def births(x, y, k, d, K=14, B=14):
    Q = np.zeros(((K + 1) * (B + 1),) * 2)
    for n in range(K + 1):
        for b in range(B + 1):
            i = n * (B + 1) + b
            Q[i, i] = -(k + d * n)
            if n < K and b < B:
                Q[(n + 1) * (B + 1) + b + 1, i] = k
            if n > 0:
                Q[(n - 1) * (B + 1) + b, i] = d * n
    v = expm(Q)[:, x * (B + 1)][y * (B + 1): (y + 1) * (B + 1)]
    return float(v @ np.arange(B + 1) / v.sum())


e1, e2 = births(2, 1, k1, np.log(2)), births(1, 2, k1, np.log(2))
close("E births 2->1", e1, k1 - lam_ + lam_ / (lam_ + 2), 1e-6)
close("E births 1->2", e2, k1 - lam_ + 1 + lam_ / (lam_ + 2), 1e-6)
close("births 2->1 value", e1, 0.582, 5e-4)
close("births 1->2 value", e2, 1.582, 5e-4)
close("EM fixed point", e1 + e2, 2 * k1, 1e-6)

# ---- テレグラフの標準誤差の例題 ----
for c_, g_, sd in ((0.5, 2 / 3, 0.061), (1.0, 1 / 3, 0.12), (8.0, 1 / 3, 0.35), (1.0, 8 / 3, 0.043)):
    close("tele se", np.sqrt(c_ / (g_ * 200)), sd, 5e-3)
close("tele ratio", np.sqrt(2 / (8 * 200 / 3)), 0.061, 5e-4)

# ---- 正確な観測の粒子推定量の相対分散 ----
for N_, val, tol in ((100, 50, 1), (400, 1.7, 0.05)):
    close("pf relvar", (1 + 0.8 / (N_ * 0.2)) ** 100 - 1, val, tol)
ks = np.arange(101)
pm = binom.pmf(ks, 100, 0.2)
close("pf second moment", np.sum(pm * (ks / 100) ** 2), 0.04 + 0.2 * 0.8 / 100, 1e-12)

# ---- 命題11.6の後：箱の大きさと不足量（出生死滅 rho=2, delta=1） ----
def box_matrix(K, k=2.0, d=1.0):
    A = np.zeros((K + 1, K + 1))
    for x in range(K + 1):
        A[x, x] = -(k + d * x)
        if x < K:
            A[x + 1, x] = k
        if x > 0:
            A[x - 1, x] = d * x
    return A


for t_, K_ in ((10, 8), (100, 10), (1000, 12), (10000, 13)):
    w_now = 1 - expm(box_matrix(K_) * t_)[:, 0].sum()
    w_prev = 1 - expm(box_matrix(K_ - 1) * t_)[:, 0].sum()
    ok(f"min box t={t_}", w_now <= 0.01 < w_prev)
for K_, val, tol in ((8, 0.26, 5e-3), (40, 0.050, 5e-4)):
    close("max box deficit", max(1 - expm(box_matrix(K_)).sum(axis=0)), val, tol)

# ---- 演習11.C1(3)：(rho, delta) の情報行列の逆の rho 成分 ----
for rho_, d_, T_ in ((2.0, 1.0, 3.0), (0.7, 2.5, 0.4)):
    info = np.array([[(1 + d_ * T_) / rho_, T_], [T_, 2 * rho_ * T_ / d_]])
    close("full mle var", np.linalg.inv(info)[0, 0], rho_ / (1 + d_ * T_ / 2), 1e-10)

print("check_ch11:", "OK" if n_fail == 0 else f"{n_fail} failures")
sys.exit(1 if n_fail else 0)
