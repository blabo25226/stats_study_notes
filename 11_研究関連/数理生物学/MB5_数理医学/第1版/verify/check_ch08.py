"""第8章「機構モデルと臨床統計の接続」の本文・解答の数値と恒等式の検算。

本文の式を写して微分するのではなく、格子の総当たり、数値積分、級数の足し合わせ、
共分散行列、全列挙など、別の道で同じ値が出ることを確かめる。不一致なら非0で終わる。
使い方: PYTHONIOENCODING=utf-8 python check_ch08.py
"""
import itertools
import math

import numpy as np
from scipy import integrate, optimize, stats

NC = 0


def ok(cond, msg):
    global NC
    NC += 1
    assert cond, msg


def close(a, b, tol, msg):
    ok(abs(a - b) <= tol, f"{msg}: {a} != {b}")


def u(t, p, d, g):
    return (1 - p) * np.exp(-d * t) + p * np.exp(g * t)


def brute_tau(p, d, g, kappa=0.2, T=200.0, h=1e-3):
    t = np.arange(0, T, h)
    y = u(t, p, d, g)
    low = np.minimum.accumulate(y)
    hit = np.nonzero(y >= (1 + kappa) * low)[0]
    base = np.nonzero(y >= 1 + kappa)[0]
    i = int(np.argmin(y))
    return t[i], y[i], t[hit[0]], (t[base[0]] if base.size else np.inf)


# ---- 定理8.2と表 ----
for p, d, g in [(0.2, 0.15, 0.028), (0.2, 0.005, 0.028), (0.8, 0.3, 0.1), (0.5, 0.05, 0.05)]:
    ts, low, tau, _ = brute_tau(p, d, g, T=400)
    formula = math.log(d * (1 - p) / (g * p)) / (d + g) if d * (1 - p) > p * g else 0.0
    close(ts, formula, 2e-3, "t*")
    ok(np.all(np.diff(u(np.arange(0, 100, 0.5), p, d, g), 2) > 0), "凸")
for d, vals in {0.005: (1.0, 34.6, 34.6), 0.02: (0.886, 47.3, 55.0),
                0.15: (0.384, 29.0, 64.0), 0.6: (0.255, 15.2, 64.0)}.items():
    ts, low, tau, tau0 = brute_tau(0.2, d, 0.028)
    close(low, vals[0], 6e-4, "u*")
    close(tau, vals[1], 0.051, "tau")
    close(tau0, vals[2], 0.051, "tau0")
close(brute_tau(0.2, 0.15, 0.028)[0], 17.2, 0.05, "t* 本文")
# 向き: d<=d0 で増加、d>d0 で最小値は減少、d を大きくすると log1.2/g に近づく
d0 = 0.2 * 0.028 / 0.8
close(d0, 0.007, 1e-12, "d0")
vals = [brute_tau(0.2, d, 0.028) for d in (0.001, 0.003, 0.006, d0)]
ok(all(a[2] < b[2] for a, b in zip(vals, vals[1:])), "d<=d0 で tau 増加")
big = brute_tau(0.2, 40.0, 0.028, T=100)
bigger = brute_tau(0.2, 2000.0, 0.028, T=20, h=1e-4)
close(bigger[2], math.log(1.2) / 0.028, 0.02, "d→∞")
ok(bigger[2] < big[2], "dが大きいほど極限に近づく")
ok(big[2] < vals[-1][2], "tau(大d) < tau(d0)")
# t* の g, d に関する向き（格子の最小点の差分）
ok(brute_tau(0.2, 0.15, 0.04)[0] < brute_tau(0.2, 0.15, 0.028)[0], "g で減る")
for d in (0.008, 0.02, 0.1, 0.4):
    L = math.log(d * 0.8 / (0.028 * 0.2))
    diff = brute_tau(0.2, d * 1.05, 0.028)[0] - brute_tau(0.2, d * 0.95, 0.028)[0]
    ok((diff > 0) == (L < 1 + 0.028 / d), f"dの向き {d}")

# ---- 個人差の分布 ----
a, m, s = math.log(2), 0.02, 0.02


def prob_T_le(t):  # g の密度を、時刻 t で閾値に達している範囲で積分
    lo = optimize.brentq(lambda g: g * t - math.log(2.0), -1, 1)
    return integrate.quad(stats.norm(m, s).pdf, lo, m + 12 * s)[0]


close(prob_T_le(a / m), 0.5, 1e-9, "中央値")
close(1 - prob_T_le(1e7), 0.1587, 5e-5, "P(T=inf)")
close(a / m, 34.66, 0.01, "B1中央値")
close(prob_T_le(100), 0.743, 6e-4, "B1(3)")
# 対数正規と逆ガウス（平均35、変動係数0.5）
s2 = math.log(1.25)
muT = math.log(35) - s2 / 2


def ln_pdf(t):
    return math.exp(-(math.log(t) - muT) ** 2 / (2 * s2)) / (t * math.sqrt(2 * math.pi * s2))


kap = 35 / 0.25


def ig_pdf(t):
    return math.sqrt(kap / (2 * math.pi * t ** 3)) * math.exp(-kap * (t - 35) ** 2 / (2 * 35 ** 2 * t))


close(integrate.quad(lambda t: t * ig_pdf(t), 1e-9, np.inf)[0], 35, 1e-6, "IG平均")
close(integrate.quad(lambda t: (t - 35) ** 2 * ig_pdf(t), 1e-9, np.inf)[0], (35 * 0.5) ** 2, 1e-4, "IG分散")
grid = np.linspace(1e-3, 250, 250001)
F1 = integrate.cumulative_trapezoid([ln_pdf(t) for t in grid], grid, initial=0)
F2 = integrate.cumulative_trapezoid([ig_pdf(t) for t in grid], grid, initial=0)
close(np.max(np.abs(F1 - F2)), 0.007, 5e-4, "分布関数の差の最大")
for t, v1, v2 in [(20, 0.829, 0.824), (35, 0.407, 0.406), (52, 0.141, 0.145)]:
    close(1 - np.interp(t, grid, F1), v1, 6e-4, "LN表")
    close(1 - np.interp(t, grid, F2), v2, 6e-4, "IG表")
# 混合正規は正規でない: 4次モーメントを積分
sd, de = 0.4, 0.3
mix = lambda x: 0.5 * stats.norm.pdf(x, -de, sd) + 0.5 * stats.norm.pdf(x, de, sd)
v = integrate.quad(lambda x: x * x * mix(x), -6, 6)[0]
m4 = integrate.quad(lambda x: x ** 4 * mix(x), -6, 6)[0]
close(v, sd ** 2 + de ** 2, 1e-9, "混合の分散")
close(3 * v ** 2 - m4, 2 * de ** 4, 1e-9, "混合の尖り")


# ---- 増分の分散（共分散行列で） ----
def V(k, s2g, sw2, noise_var, h=1.0):
    t = h * np.arange(4)
    C = s2g * np.outer(t, t) + sw2 * np.minimum.outer(t, t) + np.diag(noise_var)
    c = np.zeros(4)
    c[k] += 1
    c[0] -= 1
    return float(c @ C @ c)


for s2g, sw2, e2, h in [(0.3, 0.0, 0.5, 1.0), (0.0, 0.7, 0.2, 2.0), (0.2, 0.4, 0.1, 1.5)]:
    v1, v2, v3 = (V(k, s2g, sw2, [e2] * 4, h) for k in (1, 2, 3))
    close(v3 - 2 * v2 + v1, 2 * s2g * h * h, 1e-12, "2階差分")
    rs = (v3 - 2 * v2 + v1) / (2 * h * h)
    rw = (v2 - v1 - 3 * rs * h * h) / h
    close(rs, s2g, 1e-12, "C2 s2")
    close(rw, sw2, 1e-12, "C2 sw2")
    close((v1 - rs * h * h - rw * h) / 2, e2, 1e-12, "C2 sigma2")
ok([V(k, 1, 0, [1.5] * 4) for k in (1, 2, 3)] == [4, 7, 12], "C2例1")
ok([V(k, 0, 3, [0.5] * 4) for k in (1, 2, 3)] == [4, 7, 10], "C2例2")
nv = [0.5 * (1 + j * j) for j in range(4)]
close(V(3, 0, 0.7, nv) - 2 * V(2, 0, 0.7, nv) + V(1, 0, 0.7, nv), 1.0, 1e-12, "不均一な誤差")

# ---- 再発のハザード ----
def surv_series(th, F):
    n = np.arange(200)
    return float(np.sum(stats.poisson.pmf(n, th) * (1 - F) ** n))


for th, F in [(2.479, 0.3), (0.335, 0.9), (5.0, 1.0)]:
    close(surv_series(th, F), math.exp(-th * F), 1e-12, "S=exp(-θF)")
close(1000 * math.exp(-6), 2.479, 5e-4, "θ3")
close(1000 * math.exp(-8), 0.335, 6e-4, "θ4")
close(surv_series(1000 * math.exp(-6), 1), 0.084, 5e-4, "治癒3")
close(surv_series(1000 * math.exp(-8), 1), 0.715, 5e-4, "治癒4")


def haz(S, t, h=1e-5):
    return -(math.log(S(t + h)) - math.log(S(t - h))) / (2 * h)


def rate_S(th, r):
    return lambda t: sum(stats.poisson.pmf(n, th) * math.exp(-r * t * n) for n in range(60))


for t, v in [(1e-3, 4 * math.exp(-0.05e-3)), (40, 0.54)]:
    close(haz(rate_S(1, 0.1), t) / haz(rate_S(0.5, 0.05), t), v, 2e-3, "率が線量で変わる")


def binS(q):  # F(t)=t/10
    return lambda t: sum(stats.binom.pmf(n, 2, q) * (1 - t / 10) ** n for n in range(3))


close(haz(binS(0.5), 1e-4) / haz(binS(0.25), 1e-4), 2, 1e-3, "binom F=0")
close(haz(binS(0.5), 5) / haz(binS(0.25), 5), 7 / 3, 1e-6, "binom F=1/2")

# ---- 同時モデル: 尤度の密度が確率として足して1になる（1回測定, 指数の基準ハザード, 打ち切り） ----
def joint_total():
    # b~N(0,0.25), m=b, h=0.2*exp(b), C~Exp(0.1), 測定は時刻0に1回（X は積分して1）
    nodes, w = np.polynomial.hermite_e.hermegauss(80)
    w = w / w.sum()
    b = 0.5 * nodes
    h = 0.2 * np.exp(b)
    ev = integrate.quad(lambda t: float(np.sum(w * h * np.exp(-h * t))) * math.exp(-0.1 * t), 0, np.inf)[0]
    ce = integrate.quad(lambda t: float(np.sum(w * np.exp(-h * t))) * 0.1 * math.exp(-0.1 * t), 0, np.inf)[0]
    return ev + ce


close(joint_total(), 1.0, 1e-8, "尤度の全確率")

# ---- 減衰と脱落 ----
sb, se = 0.5, 0.25
rho = sb ** 2 / (sb ** 2 + se ** 2)
close(rho, 0.8, 1e-12, "rho")


def short_haz(w, t=1e-4):  # P(T<=t | W=w)/t を b の事後積分で
    dens = lambda b: stats.norm.pdf(b, 0, sb) * stats.norm.pdf(w - b, 0, se)
    num = integrate.quad(lambda b: dens(b) * -math.expm1(-0.2 * math.exp(b) * t), -4, 4)[0]
    return num / integrate.quad(dens, -4, 4)[0] / t


close(math.log(short_haz(0.6) / short_haz(-0.4)) / 1.0, 0.8, 1e-3, "傾き")
L = integrate.quad(lambda s: 0.05 * u(s, 0.2, 0.15, 0.028), 0, 12)[0]
nodes, w = np.polynomial.hermite_e.hermegauss(100)
surv = np.exp(-L * np.exp(0.5 * nodes))
Eb = float(np.sum(w * 0.5 * nodes * surv) / np.sum(w * surv))
close(Eb, -0.093, 5e-4, "E[b|T>12]")
close((1 - rho) * Eb, -0.019, 5e-4, "偏り")

# ---- 記録される時刻 ----
rng = np.random.default_rng(1)
for D in (4.0, 12.0, 3.0):
    for T in rng.exponential(30, 300):
        k = 1
        while k * D < T:
            k += 1
        ok(T <= k * D < T + D, "区間")
    for t in (0.0, 3.0, 4.0, 11.9, 12.0, 31.0):
        s = sum(math.exp(-(k - 1) * D / 30) - math.exp(-k * D / 30)
                for k in range(1, 4000) if k * D > t)
        close(s, math.exp(-D * math.floor(t / D) / 30), 1e-9, "S_TΔ")
ok((math.ceil(29 / 4) * 4, math.ceil(29 / 6) * 6) == (32, 30), "倍数でない反例")


def mean_diff(D, pdf, upper=2000):
    return sum(integrate.quad(lambda t: (k * D - t) * pdf(t), (k - 1) * D, k * D)[0]
               for k in range(1, int(upper / D) + 1))


for D, v in [(4, 2.04), (12, 6.40)]:
    md = mean_diff(D, lambda t: math.exp(-t / 30) / 30, 900)
    close(md, v, 5e-3, "平均のずれ")
    close(md, D / (1 - math.exp(-D / 30)) - 30, 1e-9, "厳密式")
    ok(abs(md - D / 2) <= (1 / 30) * D * D / 2, "上界")
g = stats.gamma(3, scale=5)
Vg = integrate.quad(lambda t: abs((g.pdf(t + 1e-6) - g.pdf(max(t - 1e-6, 0))) / 2e-6), 0, 300, limit=200)[0]
for D in (1, 5, 12):
    ok(abs(mean_diff(D, g.pdf, 300) - D / 2) <= Vg * D * D / 2 + 1e-9, "上界ガンマ")
# 例題8.1
med = 30 * math.log(2)
ok(4 * math.ceil(med / 4) == 24 and 12 * math.ceil(med / 12) == 24, "例題 中央値")
ok(4 * math.ceil(26 / 4) == 28 and 12 * math.ceil(26 / 12) == 36, "例題 26週")
close(30 + mean_diff(4, lambda t: math.exp(-t / 30) / 30, 900), 32.0, 0.05, "例題平均4")
close(30 + mean_diff(12, lambda t: math.exp(-t / 30) / 30, 900), 36.4, 0.05, "例題平均12")
# 見逃し
for eta, v in [(0.8, 0.25), (0.5, 1.0)]:
    close(sum(j * eta * (1 - eta) ** j for j in range(200)), v, 1e-9, "見逃し")

# ---- 最尤推定量 ----
def mle_grid(counts, D):  # counts[k]=k回目で分かった人数
    def nll(lam):
        return -sum(n * math.log(math.exp(-lam * (k - 1) * D) - math.exp(-lam * k * D))
                    for k, n in counts.items())
    return optimize.minimize_scalar(nll, bounds=(1e-5, 5), method="bounded", options={"xatol": 1e-10}).x


lam = mle_grid({1: 8, 2: 6, 3: 6}, 6)
close(lam, 0.1245, 5e-5, "A2")
close(20 / (6 * 38), 0.0877, 5e-5, "A2 naive")
for D, v in [(4, 0.94), (12, 0.82)]:
    mean_time = 30 + mean_diff(D, lambda t: math.exp(-t / 30) / 30, 900)
    close(30 / mean_time, v, 5e-3, "naive比")
# C1: 打ち切りあり
T = rng.exponential(10, 500)
D, mm = 3.0, 4
K = np.ceil(T / D).astype(int)
Dn = int((K <= mm).sum())
A = int(np.minimum(K, mm).sum())


def nll(lam):
    return -sum(math.log(math.exp(-lam * (k - 1) * D) - math.exp(-lam * k * D)) if k <= mm
                else -lam * mm * D for k in K)


num = optimize.minimize_scalar(nll, bounds=(1e-4, 3), method="bounded", options={"xatol": 1e-10}).x
close(num, -math.log(1 - Dn / A) / D, 1e-6, "C1 MLE")
for lam in (0.03, 0.3, 1.0):
    D = 4.0
    EK = sum(k * (math.exp(-lam * (k - 1) * D) - math.exp(-lam * k * D)) for k in range(1, 5000))
    lim = 1 / (D * (EK - 0.5))
    close(lim / lam, math.tanh(lam * D / 2) / (lam * D / 2), 1e-9, "中点の極限")
    ok(lim < lam, "中点<λ")


# ---- 誤判定（全列挙） ----
def enum(k, q):
    any1 = any2 = 0.0
    for x in itertools.product((0, 1), repeat=k):
        pr = math.prod(q if i else 1 - q for i in x)
        any1 += pr * any(x)
        any2 += pr * any(x[i] and x[i + 1] for i in range(k - 1))
    return any1, any2


for k, q in [(6, 0.05), (18, 0.05), (6, 0.1)]:
    a1, a2 = enum(k, q)
    close(a1, 1 - (1 - q) ** k, 1e-9, "1回")
    ok(1 - (1 - q * q) ** (k // 2) - 1e-12 <= a2 <= (k - 1) * q * q + 1e-12, "上下")
    r = [1.0, 1.0]
    for i in range(2, k + 1):
        r.append((1 - q) * r[-1] + q * (1 - q) * r[-2])
    close(1 - r[-1], a2, 1e-9, "漸化式")
    if (k, q) == (6, 0.05):
        close(a1, 0.265, 5e-4, "k6")
        close(a2, 0.012, 5e-4, "k6c")
    if k == 18:
        close(a1, 0.603, 5e-4, "k18")
        close(a2, 0.040, 5e-4, "k18c")
    if q == 0.1:
        close(a1, 0.4686, 5e-5, "A3-1")
        close(a2, 0.0457, 5e-5, "A3-2")
# 遅れ: 状態(直前の超過の数)のマルコフ連鎖で2回目の番号の平均
for r, v in [(0.8, 0.5625), (0.5, 3.0), (1.0, 0.0)]:
    Q = np.array([[1 - r, r], [1 - r, 0]])
    E0 = np.linalg.solve(np.eye(2) - Q, np.ones(2))[0]
    close(E0 - 1 - 1 / r, v, 1e-12, "遅れ")
# 最小の偏り
sig = 0.08
val = integrate.quad(lambda z: z * 2 * stats.norm.pdf(z, 0, sig) * stats.norm.sf(z, 0, sig), -1, 1)[0]
close(val, -sig / math.sqrt(math.pi), 1e-10, "E min")
close(sig / math.sqrt(math.pi), 0.045, 5e-4, "0.045")


# ---- 例題（確認の規則） ----
def rule(z, confirm):
    for k in range(1, len(z)):
        thr = 1.2 * min(z[:k + 1]) - 1e-12
        if z[k] >= thr and (not confirm or (k + 1 < len(z) and z[k + 1] >= thr)):
            return k
    return None


z = [1.0, 0.6, 0.42, 0.52, 0.46, 0.55]
ok(rule(z, False) == 3 and rule(z, True) is None, "例題8.2")
ok(rule(z + [0.51], True) == 5, "例題8.2 次が超過")
z2 = [1.0, 0.6, 0.48, 0.52, 0.46, 0.55]
ok(rule(z2, False) is None, "例題8.2 低い値がない場合")

# ---- 反応で分ける（全列挙） ----
def immortal(Ts, Rs):  # Rs: {R: prob}
    joint = [(t, r, pr / len(Ts)) for t in Ts for r, pr in Rs.items()]
    mean = lambda S: sum(t * w for t, r, w in S) / sum(w for *_, w in S)
    return joint, mean


j, mean = immortal([1, 3, 5, 7], {2: 0.5, 99: 0.5})
close(mean([x for x in j if x[1] <= x[0]]), 5, 1e-12, "反応群")
close(mean([x for x in j if not x[1] <= x[0]]), 3.4, 1e-12, "非反応群")
for R in (2, 99):
    close(mean([x for x in j if x[0] > 2.5 and (x[1] <= 2.5) == (R == 2)]), 5, 1e-12, "LM")
j, mean = immortal([2, 4, 6, 8], {3: 0.4, 99: 0.6})
close(mean([x for x in j if x[1] <= x[0]]), 6, 1e-12, "B3反応")
close(mean([x for x in j if not x[1] <= x[0]]), 32 / 7, 1e-12, "B3非反応")
for flag in (True, False):
    close(mean([x for x in j if x[0] > 3.5 and (x[1] <= 3.5) == flag]), 6, 1e-12, "B3 LM")
for _ in range(2000):  # 命題（向き）: ランダムな分布で総当たり
    pt = rng.dirichlet(np.ones(6))
    pr = rng.dirichlet(np.ones(6))
    tv, rv = np.arange(1, 7), rng.permutation(8)[:6]
    J = np.outer(pt, pr)
    resp = (rv[None, :] <= tv[:, None]) * J
    if resp.sum() < 1e-12:
        continue
    for t in range(7):
        ok(resp[tv > t].sum() / resp.sum() >= pt[tv > t].sum() - 1e-12, "不死時間の向き")
# 体の状態
for pr_resp, v in [((0.8, 0.2), 0.72), ((0.2, 0.8), 0.48)]:
    w = np.array(pr_resp) * 0.5
    close(float(w @ np.array([0.8, 0.4]) / w.sum()), v, 1e-12, "U")

# ---- 線量と再発しない確率 ----
P = lambda D: float(stats.poisson.pmf(0, 1000 * math.exp(-2 * D)))  # 残る細胞が0個の確率
D50 = optimize.brentq(lambda D: P(D) - 0.5, 1, 8)
close(D50, math.log(1000 / math.log(2)) / 2, 1e-9, "D50")
close((P(D50 + 1e-5) - P(D50 - 1e-5)) / 2e-5, 2 * math.log(2) / 2, 1e-5, "D50の傾き")
slopes = np.array([(P(D + 1e-5) - P(D - 1e-5)) / 2e-5 for D in np.linspace(2, 6, 4001)])
close(np.linspace(2, 6, 4001)[slopes.argmax()], math.log(1000) / 2, 1e-3, "傾き最大はθ=1")

# ---- 例題（2つの型の事後確率）: b を直接引いて条件つき割合を数える ----
def post_B(hA, hB, term):
    wA, wB = term(hA), term(hB)
    return wB / (wA + wB)


close(post_B(0.1, 0.2, lambda h: integrate.quad(lambda t: h * math.exp(-h * t), 4.999, 5.001)[0]), 0.548, 5e-4, "型B 事象")
dens = lambda m: stats.norm.pdf(math.log(2) / 2, m, 0.3)
close(post_B(0.1, 0.2, lambda h: dens(0 if h == 0.1 else math.log(2)) * integrate.quad(lambda t: h * math.exp(-h * t), 20, np.inf)[0]),
      0.119, 5e-4, "型B 打ち切り")

# ---- 演習 A1, B2 ----
close(brute_tau(0.2, 0.3, 0.1, T=60, h=1e-4)[0], 6.21, 5e-3, "A1")
close(brute_tau(0.8, 0.3, 0.1, T=60, h=1e-4)[0], 0.0, 1e-9, "A1 p=.8")
Dmin = optimize.brentq(lambda D: stats.poisson.pmf(0, 1e6 * math.exp(-2 * D)) - 0.9, 5, 15)
close(Dmin, 8.033, 5e-4, "B2")
close(math.exp(-2), 0.135, 5e-4, "B2 HR")
print(f"check_ch08: {NC} 件の確認がすべて通った")
