"""第6章の本文と解答の数値・有限の反例・恒等式を確かめる。不一致なら非0で終わる。

本文の式を写すだけにせず、数え上げ、数値積分、生成行列の数値解、乱数の模擬で別に確かめる。
"""
import itertools
import math
from fractions import Fraction as Fr

import numpy as np
from scipy.integrate import quad
from scipy.stats import binom, gamma, nbinom, norm, poisson

N_OK = 0


def ok(cond, msg):
    global N_OK
    assert cond, msg
    N_OK += 1


def close(a, b, tol=1e-9, msg=""):
    ok(abs(a - b) <= tol, f"{msg}: {a} != {b}")


# ---------------- 重点サンプリング ----------------
def relvar(y, tau):
    L = norm.pdf(y, 0, math.sqrt(1 + tau**2))
    m2 = quad(lambda x: norm.pdf(x) * norm.pdf(y - x, 0, tau) ** 2, -12, 12)[0]
    f = (1 + tau**2) / (tau * math.sqrt(2 + tau**2)) * math.exp(y**2 / ((1 + tau**2) * (2 + tau**2)))
    close(m2 / L**2, f, 1e-8, "relvar formula")
    return m2 / L**2 - 1


close(relvar(0, 1), 2 / math.sqrt(3) - 1, 1e-9)
r3 = relvar(3, 0.5)
close(9 / (1.25 * 2.25), 3.2, 1e-12)
close(r3, 5 / 3 * math.exp(3.2) - 1, 1e-8)
print("relvar(0,1)=%.3f relvar(3,.5)=%.2f sd100=%.3f" % (relvar(0, 1), r3, math.sqrt(r3 / 100)))
# 最適な提案：事後分布 N(y/(1+t^2), t^2/(1+t^2)) から引くと重みは一定
for x in (-1.0, 0.3, 2.5):
    w = norm.pdf(x) * norm.pdf(3 - x, 0, .5) / norm.pdf(x, 3 / 1.25, math.sqrt(.25 / 1.25))
    close(w, norm.pdf(3, 0, math.sqrt(1.25)), 1e-12, "zero variance")
# (H3) だけを外す例：f=e^{-x}, r=3e^{-3x}
close(quad(lambda x: math.exp(-x), 0, np.inf)[0], 1)
vals = [quad(lambda x: math.exp(x) / 3, 0, b)[0] for b in (10, 20, 30)]
ok(vals[0] < vals[1] < vals[2] and vals[2] > 1e12, "second moment diverges")
# (H2) だけを外す例：r = U(0,1/2), f = U(0,1) の密度 -> 期待値は 1/2
close(quad(lambda x: 2 * 1.0 / 2, 0, .5)[0], 0.5)

# ---------------- 粒子フィルタ（2状態の遺伝子） ----------------
p0 = [Fr(3, 5), Fr(2, 5)]
F = [[Fr(4, 5), Fr(1, 5)], [Fr(3, 10), Fr(7, 10)]]
g = [Fr(1, 10), Fr(4, 5)]  # P(y=1 | off), P(y=1 | on)
pred1 = [sum(p0[i] * F[i][j] for i in (0, 1)) for j in (0, 1)]
ok(pred1 == p0, "stationary")
a1 = [pred1[j] * g[j] for j in (0, 1)]
a2 = [sum(a1[i] * F[i][j] for i in (0, 1)) * g[j] for j in (0, 1)]
L = sum(a2)
ok(sum(a1) == Fr(19, 50) and L == Fr(127, 625), f"L={L}")
ok(a1 == [Fr(3, 50), Fr(8, 25)] and a2 == [Fr(9, 625), Fr(118, 625)], str((a1, a2)))


def law(N, uniform=False):
    """(確率, Lhat) の一覧。時刻1の「オン」の粒子数 m1、時刻2の m2 で数え上げる。"""
    out = []
    for m1 in range(N + 1):
        pr1 = math.comb(N, m1) * pred1[1] ** m1 * pred1[0] ** (N - m1)
        w1 = ((N - m1) * g[0] + m1 * g[1]) / N
        if uniform:
            q = ((N - m1) * F[0][1] + m1 * F[1][1]) / N
        else:
            q = ((N - m1) * g[0] * F[0][1] + m1 * g[1] * F[1][1]) / (N * w1)
        for m2 in range(N + 1):
            pr2 = math.comb(N, m2) * q**m2 * (1 - q) ** (N - m2)
            w2 = ((N - m2) * g[0] + m2 * g[1]) / N
            out.append((pr1 * pr2, w1 * w2))
    return out


def brute(N):
    """親の番号まで全部数え上げる（law とは別の実装）。"""
    tot = Fr(0)
    for x0 in itertools.product((0, 1), repeat=N):
        p_0 = math.prod(p0[x] for x in x0)
        for anc in itertools.product(range(N), repeat=N):
            for x1 in itertools.product((0, 1), repeat=N):
                pr = p_0 * Fr(1, N**N) * math.prod(F[x0[anc[i]]][x1[i]] for i in range(N))
                w = [g[x] for x in x1]
                s = sum(w)
                inner = Fr(0)
                for anc2 in itertools.product(range(N), repeat=N):
                    pa = math.prod(w[j] / s for j in anc2)
                    for x2 in itertools.product((0, 1), repeat=N):
                        px = math.prod(F[x1[anc2[i]]][x2[i]] for i in range(N))
                        inner += pa * px * (s / N) * (sum(g[x] for x in x2) / N)
                tot += pr * inner
    return tot


ok(brute(2) == L, "brute force unbiased N=2")
tab = {}
for N in (1, 2, 4, 8, 16, 32, 64):
    d = law(N)
    EL = sum(p * v for p, v in d)
    ok(EL == L, f"unbiased N={N}")
    var = float(sum(p * (v / L - 1) ** 2 for p, v in d))
    elog = sum(float(p) * math.log(float(v / L)) for p, v in d)
    tab[N] = (var, elog)
    ok(elog < 0, "jensen")
    print("N=%2d relvar %.4f Elog-logL %.4f -var/2 %.4f -0.5log(1+v) %.4f"
          % (N, var, elog, -var / 2, -0.5 * math.log1p(var)))
ok(abs(tab[64][1] + tab[64][0] / 2) < 0.15 * tab[64][0] / 2, "approximation at N=64")
for v, pr in law(1):
    pass
d1 = {}
for p, v in law(1):
    d1[v] = d1.get(v, 0) + p
print("N=1 law", {str(k): str(v) for k, v in sorted(d1.items())})
# 親を一様に選ぶ（重みを使わない）と不偏でない
eu2 = sum(p * v for p, v in law(2, uniform=True))
eu1 = sum(p * v for p, v in law(1, uniform=True))
ok(eu1 == L and eu2 != L, "uniform ancestor")
print("uniform ancestor N=2: E=", eu2, float(eu2), "N=200:",
      float(sum(p * v for p, v in law(40, uniform=True))), "prod", float(sum(a1) ** 2))

# ---------------- 擬似周辺法の小さい例 ----------------
# theta=1: Lhat=1、theta=2: 0 か 4（確率1/2）。L=(1,2)、事前は等しい。提案は他方。
P_keep = np.array([[0.5, 0.5, 0.0], [0.25, 0.75, 0.0], [1.0, 0.0, 0.0]])  # 状態 (1),(2,4),(2,0)
pi = np.array([1 / 3, 2 / 3, 0.0])
close(float(np.abs(pi @ P_keep - pi).max()), 0, 1e-12, "pm invariant")
P_re = np.array([[0.5, 0.5], [5 / 8, 3 / 8]])
pi_re = np.array([5 / 9, 4 / 9])
close(float(np.abs(pi_re @ P_re - pi_re).max()), 0, 1e-12, "recompute invariant")
rng = np.random.default_rng(1)
th, Lcur, cnt = 1, 1.0, 0
n = 200000
th2, cnt2 = 1, 0
for _ in range(n):
    prop = 3 - th
    Lp = 1.0 if prop == 1 else 4.0 * rng.integers(2)
    if Lcur == 0 or rng.random() * Lcur < Lp:
        th, Lcur = prop, Lp
    cnt += th == 2
    prop = 3 - th2
    Lp = 1.0 if prop == 1 else 4.0 * rng.integers(2)
    Lc = 1.0 if th2 == 1 else 4.0 * rng.integers(2)
    if Lc == 0 or rng.random() * Lc < Lp:
        th2 = prop
    cnt2 += th2 == 2
ok(abs(cnt / n - 2 / 3) < 0.01 and abs(cnt2 / n - 4 / 9) < 0.01, f"sim {cnt/n} {cnt2/n}")

# ---------------- 演習 C2 ----------------
p = Fr(1, 2)
ok(Fr(1, 4) * p == Fr(3, 4) * p / 3, "C2 correct")
back = p * p / 3 + (1 - p)
ok(back == Fr(7, 12) and Fr(7, 13) * p == Fr(6, 13) * back, "C2 recompute")

# ---------------- ABC：最後の観測などの正規の例 ----------------
y = np.array([0.4, 2.1, 1.3, 0.2, 2.0])
close(y.mean(), 1.2)
mu = np.linspace(-6, 6, 4001)
w = norm.pdf(mu) * np.prod(norm.pdf(y[:, None], mu, 1), axis=0)
w /= w.sum()
close((mu * w).sum(), 1.0, 1e-6)
close(((mu - 1) ** 2 * w).sum(), 1 / 6, 1e-6)
close(float(np.sum(y**2) - 5 * 1.44), float(((y - 1.2) ** 2).sum()))
# 分散の分布は mu によらない（模擬で確認）
for m in (0.0, 3.0):
    s2 = np.var(rng.normal(m, 1, (200000, 5)), axis=1, ddof=1)
    ok(abs(s2.mean() - 1) < 0.01 and abs(s2.var() - 0.5) < 0.02, "S^2 ancillary")

# ---------------- ABC：(H4) だけを外す例 ----------------
EinvZ = quad(lambda z: (0.5 - abs(z - 1)) * 4 / z, 0.5, 1.5, points=[1])[0]
close(EinvZ, 6 * math.log(1.5) - 2 * math.log(2), 1e-9, "E[1/Z]")


def tri_cdf(x):
    x = np.clip(x, 0.5, 1.5)
    return np.where(x < 1, 2 * (x - 0.5) ** 2, 1 - 2 * (1.5 - x) ** 2)


for eps in (1e-3, 1e-4):
    f = lambda th: eps / 2 + 0.5 * float(tri_cdf(eps / th) - tri_cdf(-eps / th))
    tot = quad(f, 0, 1, points=[2 * eps / 3, eps, 2 * eps], limit=200)[0]
    close(tot / (2 * eps), 0.25 + EinvZ / 4, 2e-3, "H4 limit")
    atom = quad(f, 0, 2 * eps, points=[2 * eps / 3, eps], limit=200)[0]
    close((atom - eps * 2 * eps / 2) / tot, EinvZ / (1 + EinvZ), 2e-2, "mass near 0")
print("E[1/Z]=%.4f atom=%.4f" % (EinvZ, EinvZ / (1 + EinvZ)), "table",
      6 * 0.4055 - 2 * 0.6931)

# ---------------- ABC：離散の例と演習 A3 ----------------
post = {}
for th in (Fr(1, 5), Fr(3, 5)):
    tot = Fr(0)
    for ys in itertools.product((0, 1), repeat=3):
        if sum(ys) == 2:
            tot += math.prod(th if v else 1 - th for v in ys)
    post[th] = tot
ok(post[Fr(1, 5)] / sum(post.values()) == Fr(2, 11), "reidai disc")
# 演習 A3（和の観測値は 1）
pA3 = {th: sum(math.prod(th if v else 1 - th for v in ys)
               for ys in itertools.product((0, 1), repeat=3) if sum(ys) == 1)
       for th in (Fr(1, 5), Fr(3, 5))}
c0 = sum(pA3.values()) / 2
ok(pA3[Fr(1, 5)] == Fr(48, 125) and pA3[Fr(3, 5)] == Fr(36, 125) and c0 == Fr(42, 125), "A3 prob")
ok(pA3[Fr(1, 5)] / sum(pA3.values()) == Fr(4, 7), "A3")
close(float(1 / c0), 2.98, 5e-3, "A3 trials")
# 演習 B1 の付表による計算と、log 29 の出し方
close(math.log(2) + math.log(3) + math.log(5) - 2 / 59, math.log(29), 1e-5, "log29")
close(0.6931 + 1.0986 + 1.6094 - 2 / 59 - 2 * (0.6931 + 1.6094), -1.238, 5e-4, "log0.29 table")

# ---------------- ベイズ因子 ----------------
def m1y(ys):
    return quad(lambda l: math.exp(-l) * np.prod(poisson.pmf(ys, l)), 0, 60)[0]


def m2y(ys):
    return quad(lambda q: np.prod(q * (1 - q) ** np.array(ys)), 0, 1)[0]


def Bs_exact(n, t):
    num = quad(lambda l: math.exp(-l) * poisson.pmf(t, n * l), 0, 80, points=[t / n])[0]
    den = quad(lambda q: nbinom.pmf(t, n, q), 0, 1)[0]
    return num / den


close(m1y([2, 2, 2]), 90 / 16384, 1e-10)
close(m1y([0, 0, 6]), 1 / 16384, 1e-12)
close(m2y([2, 2, 2]), 1 / 840, 1e-10)
close(m1y([2, 2, 2]) / m2y([2, 2, 2]), 4.6143, 1e-3)
close(m1y([0, 0, 6]) / m2y([0, 0, 6]), 0.05127, 1e-4)
close(Bs_exact(3, 6), (729 / 4**7) / (28 / 840), 1e-8)
print("B(222)=%.4f B(006)=%.5f Bs=%.4f" % (90 / 16384 * 840, 840 / 16384, Bs_exact(3, 6)))
lim = 9 * math.exp(-2)
for n in (50, 500, 5000):
    t = 2 * n
    logm1 = t * math.log(n) - (t + 1) * math.log(n + 1)
    logm2 = math.log(n) - math.log(n + t) - math.log(n + t + 1)
    print(" n=%d Bs=%.4f limit %.4f" % (n, math.exp(logm1 - logm2), lim))
close(math.exp(logm1 - logm2), lim, 2e-3, "Bs limit")
close(math.exp(math.log(50) - math.log(150) - math.log(151)), Bs_exact(50, 100) / Bs_exact(50, 100)
      * math.exp(math.log(50) - math.log(150 * 151)), 1e-12)
close(Bs_exact(20, 40), math.exp(40 * math.log(20) - 41 * math.log(21) - math.log(20 / (60 * 61))), 1e-6)
print("e^-2 table", 9 * 0.1353)
# 全データは一貫して選ぶ：n^{-1} log B の極限
for truth in ("po", "geo"):
    n = 200000
    ys = rng.poisson(2, n) if truth == "po" else rng.geometric(1 / 3, n) - 1
    t = ys.sum()
    lb = (math.lgamma(n + t + 2) - math.lgamma(n + 1) - sum(math.lgamma(v + 1) for v in ys)
          - (t + 1) * math.log(n + 1))
    ks = np.arange(0, 200)
    pt = poisson.pmf(ks, 2) if truth == "po" else (1 / 3) * (2 / 3) ** ks
    Elf = float(sum(pt[i] * math.lgamma(i + 1) for i in range(200)))
    target = 3 * math.log(3) - 2 - Elf
    close(lb / n, target, 0.02, "consistency " + truth)
    ok((target > 0) == (truth == "po"), "sign")
    print(truth, "n^-1 logB", lb / n, target)
# 演習 A4
for ys, want in (([1, 1], 20 / 9), ([0, 2], 10 / 9)):
    close(m1y(ys) / m2y(ys), want, 1e-8, "A4")
close(Bs_exact(2, 2), 40 / 27, 1e-8, "A4 s")
# 演習 C3
b = 840 / 16384
print("C3 posterior M1", b / (1 + b), "Bs post", Bs_exact(3, 6) / (1 + Bs_exact(3, 6)))


# ---------------- 2次の反応：定常分布を生成行列から解く ----------------
def stat(k, M=200, c=1.0):
    Qm = np.zeros((M + 1, M + 1))
    for x in range(M + 1):
        if x < M:
            Qm[x, x + 1] = k
        if x >= 2:
            Qm[x, x - 2] = c * x * (x - 1) / 2
        Qm[x, x] = -Qm[x].sum()
    A = Qm.T.copy()
    A[-1] = 1
    rhs = np.zeros(M + 1)
    rhs[-1] = 1
    return np.linalg.solve(A, rhs)


rows = []
for k in (1, 4, 16, 100):
    pi_ = stat(k, M=int(60 + 4 * math.sqrt(k) * 3))
    x = np.arange(pi_.size)
    m = (x * pi_).sum()
    v = ((x - m) ** 2 * pi_).sum()
    f2 = (x * (x - 1) * pi_).sum()
    close(f2, k, 1e-7 * k, "exact identity")
    ok(v < m, "sub-poisson")
    rows.append((k, m, v / m, m**2, m**2 - k))
    # 本文の表の値（平均、分散/平均、閉包の極限、相対の偏り%）
    want = {1: ("1.158", "0.705", "1.34", "34"), 4: ("2.138", "0.732", "4.57", "14"),
            16: ("4.131", "0.742", "17.07", "6.7"), 100: ("10.127", "0.747", "102.56", "2.6")}[k]
    rel = 100 * (m**2 - k) / k
    got = ("%.3f" % m, "%.3f" % (v / m), "%.2f" % m**2, "%.*f" % (0 if rel >= 10 else 1, rel))
    ok(got == want, f"table k={k}: {got} != {want}")
    print("k=%g m=%.4f Fano=%.4f closure=%.4f bias=%.4f rel=%.3f" % (*rows[-1], rows[-1][-1] / k))
# 模擬（ジレスピー）でも同じ平均
def gill(k, T, seed):
    r = np.random.default_rng(seed)
    t, x, acc, f2 = 0.0, 0, 0.0, 0.0
    while t < T:
        a = k + x * (x - 1) / 2
        dt = r.exponential(1 / a)
        if t > 20:
            acc += x * dt
            f2 += x * (x - 1) * dt
        t += dt
        x += 1 if r.random() * a < k else -2
    return acc / (t - 20), f2 / (t - 20)


gm, gf = gill(4, 20000, 3)
ok(abs(gm - rows[1][1]) < 0.02 and abs(gf - 4) < 0.08, f"gillespie {gm} {gf}")

# ---------------- 合成尤度 ----------------
for M_ in (2, 10):
    val = quad(lambda m: norm.pdf(1.3, m, 1) * norm.pdf(m, 0.2, math.sqrt(1 / M_)), -10, 10)[0]
    close(val, norm.pdf(1.3, 0.2, math.sqrt(1 + 1 / M_)), 1e-10, "synthetic")

# ---------------- 演習 A1, A2, B1, B2, B3 ----------------
pp = [Fr(1, 2), Fr(3, 10), Fr(1, 5)]
gg = [Fr(1, 10), Fr(1, 5), Fr(9, 10)]
L1 = sum(a * b for a, b in zip(pp, gg))
E2 = sum(a * b * b for a, b in zip(pp, gg))
ok(L1 == Fr(29, 100) and E2 - L1**2 == Fr(949, 10000), "A1")
ok([a * b / L1 for a, b in zip(pp, gg)] == [Fr(5, 29), Fr(6, 29), Fr(18, 29)], "A1 opt")
# A2: pi=(0.6,0.4), Lhat=(0.02 現在, 0.015 提案), q(1,2)=0.5, q(2,1)=0.8
close(min(1, 0.4 * 0.015 * 0.8 / (0.6 * 0.02 * 0.5)), 0.8, 1e-12, "A2")
dist = {}
for i, j in itertools.product(range(3), repeat=2):
    v = (gg[i] + gg[j]) / 2
    dist[v] = dist.get(v, 0) + pp[i] * pp[j]
ok(sum(k_ * v for k_, v in dist.items()) == L1, "B1 mean")
ok(sum((k_ - L1) ** 2 * v for k_, v in dist.items()) == Fr(949, 20000), "B1 var")
el = sum(float(v) * math.log(float(k_)) for k_, v in dist.items())
el1 = sum(float(a) * math.log(float(b)) for a, b in zip(pp, gg))
ok(el1 < el < math.log(0.29), "B1 log")
print("B1 dist", {str(k_): str(v) for k_, v in sorted(dist.items())}, "Elog", el, el1, math.log(0.29))
# B3: 平坦な事前分布で s + N(0,v) + U(-eps,eps)
v_, e_, s_ = 0.5, 1.2, 0.7
th = np.linspace(-12, 12, 24001)
dens = norm.cdf(s_ + e_, th, math.sqrt(v_)) - norm.cdf(s_ - e_, th, math.sqrt(v_))
dens /= dens.sum()
close((th * dens).sum(), s_, 1e-6)
close(((th - s_) ** 2 * dens).sum(), v_ + e_**2 / 3, 1e-4, "B3")
# B4: 1次と2次の死滅がある場合の切断の式 k = d E[X] + c E[X(X-1)]
def stat2(k, d, c, M=120):
    Qm = np.zeros((M + 1, M + 1))
    for x in range(M + 1):
        if x < M:
            Qm[x, x + 1] = k
        if x >= 1:
            Qm[x, x - 1] += d * x
        if x >= 2:
            Qm[x, x - 2] += c * x * (x - 1) / 2
        Qm[x, x] = -Qm[x].sum()
    A = Qm.T.copy()
    A[-1] = 1
    rhs = np.zeros(M + 1)
    rhs[-1] = 1
    return np.linalg.solve(A, rhs)


pi_ = stat2(5.0, 0.7, 0.4)
x = np.arange(pi_.size)
close(0.7 * (x * pi_).sum() + 0.4 * (x * (x - 1) * pi_).sum(), 5.0, 1e-8, "B4")

# ---------------- 正規分布の受理確率 2Phi(-s/sqrt2) と付表の値 ----------------
for s in (1.0, 1.7):
    W = rng.normal(-s * s, math.sqrt(2) * s, 400000)
    ok(abs(np.minimum(1, np.exp(W)).mean() - 2 * norm.cdf(-s / math.sqrt(2))) < 0.005, "accept")
print("2Phi", 2 * norm.cdf(-1 / math.sqrt(2)), 2 * norm.cdf(-1.7 / math.sqrt(2)))

# ---------------- 再標本化の効果（状態が独立な場合） ----------------
v_, T_, N_ = 1.0, 50, 1000
ok(abs(((1 + v_) ** T_ - 1) / N_ - 1.126e12) < 2e9, "SIS relvar")
ok(abs((1 + v_ / N_) ** T_ - 1 - 0.0512) < 2e-4, "PF relvar")
# 小さい場合を全部数え上げる: g は 0 か 2（確率1/2）で c=1, v=1
for N_, T_ in ((1, 3), (2, 3), (3, 2)):
    m2s = sum((sum(math.prod(path[i * T_:(i + 1) * T_]) for i in range(N_)) / N_) ** 2
              for path in itertools.product((0, 2), repeat=N_ * T_)) / 2 ** (N_ * T_)
    m2p = sum(math.prod(sum(path[t * N_:(t + 1) * N_]) / N_ for t in range(T_)) ** 2
              for path in itertools.product((0, 2), repeat=N_ * T_)) / 2 ** (N_ * T_)
    close(m2s - 1, (2 ** T_ - 1) / N_, 1e-9, "resample S")
    close(m2p - 1, (1 + 1 / N_) ** T_ - 1, 1e-9, "resample PF")

# ---------------- 合成尤度の最大点 ----------------
lam = np.linspace(0.5, 4, 350001)
ls = -0.5 * np.log(lam) - 5 * (2 - lam) ** 2 / (2 * lam)
close(lam[ls.argmax()], (-0.2 + math.sqrt(0.04 + 16)) / 2, 2e-5, "synthetic max")

# ---------------- 手で追う例と、独立な細胞の反例 ----------------
close((0.1 + 0.8 + 0.8 + 0.1) / 4, 0.45)
close(0.45 * (0.8 * 3 + 0.1) / 4, 0.28125, 1e-12, "trace")
close(0.5 * 2 * 2, 2.0, 1e-12, "shared random numbers")

# ---------------- 幅の偏りは2次（正規の例を数値積分） ----------------
v2 = 0.5
th = np.linspace(-8, 8, 8001)
h = norm.pdf(0.7, th, math.sqrt(v2))
pr = norm.pdf(th)
p0_ = pr * h / (pr * h).sum()
m_ = np.trapz(pr * h, th)
a_ = 1 / (math.sqrt(2 * math.pi) * v2**1.5)  # sup|phi''|
dist_ = []
for eps in (0.2, 0.1):
    pe = pr * (norm.cdf(0.7 + eps, th, math.sqrt(v2)) - norm.cdf(0.7 - eps, th, math.sqrt(v2)))
    pe /= pe.sum()
    dist_.append(np.abs(pe - p0_).sum())
    ok(a_ * eps**2 <= m_ and dist_[-1] <= 2 * a_ / m_ * eps**2, "eps2 bound")
ok(3.8 < dist_[0] / dist_[1] < 4.2, f"order {dist_[0] / dist_[1]}")

# ---------------- 折れ目があると偏りは1次 ----------------
for eps in (0.01, 0.001):
    a1_ = quad(lambda t: 1 - abs(t), -eps, eps, points=[0])[0] / (2 * eps)
    pe = a1_ / (a1_ + 0.5)
    close((pe - 2 / 3) / eps, -1 / 9, 2e-3, "kink")

print("all OK:", N_OK)
