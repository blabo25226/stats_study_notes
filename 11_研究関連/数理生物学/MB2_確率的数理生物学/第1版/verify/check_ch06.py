"""第6章の数値・恒等式・有限の反例の検算。不一致なら非0で終わる。

本文の式をそのまま写すだけにせず、行列指数関数、連立方程式、総当たり、打ち切った
Q行列など、別の方法で同じ値が出ることを確かめる。乱数は使わない（使う実験は sim_ch06.py）。
"""
import itertools
import math

import numpy as np
from scipy.linalg import expm
from scipy.special import hyp1f1
from scipy.stats import binom, poisson

n_ok = 0


def check(cond, name):
    global n_ok
    assert bool(cond), name
    n_ok += 1


# ---------- 例題6.1 直接法の手計算 ----------
x, t, occ, traj = 0, 0.0, {}, []
for U, V in [(0.5, 0.3), (0.2, 0.5), (0.1, 0.8)]:
    a = [2.0, float(x)]
    a0 = sum(a)
    dt = -math.log(U) / a0
    k = 0 if a[0] >= V * a0 else 1
    occ[x] = occ.get(x, 0) + dt
    traj.append((x, k))
    t += dt
    x += 1 if k == 0 else -1
check([k for _, k in traj] == [0, 0, 1], "direct reactions")
check(abs(t - 1.459) < 1.5e-3 and abs(sum(s * v for s, v in occ.items()) / t - 1.16) < 5e-3, "direct average")

# ---------- 反応ごとの頻度（定理6.1）：打ち切ったジャンプ連鎖の定常分布と比べる ----------
k_, d_ = 2.0, 1.0
N = 60
P = np.zeros((N, N))
for n in range(N):
    up = k_ if n < N - 1 else 0.0
    q = up + d_ * n
    if n < N - 1:
        P[n, n + 1] = up / q
    if n > 0:
        P[n, n - 1] = d_ * n / q
A = np.vstack([P.T - np.eye(N), np.ones(N)])
w = np.linalg.lstsq(A, np.r_[np.zeros(N), 1], rcond=None)[0]
pi = poisson.pmf(np.arange(N), k_ / d_)
form = pi * (k_ + d_ * np.arange(N)) / (2 * k_)
check(np.abs(w - form).max() < 1e-10, "jump chain law")
check(abs(np.arange(N) @ w - (k_ / d_ + 0.5)) < 1e-9, "event mean = lambda+1/2")
# (H3)を外す反例：mu が不変測度、pi Q = 0
M = 40
mu = np.r_[1.0, 2 * np.ones(M - 1)]
q = 2.0 ** np.arange(M)
pim = mu / q
Q = np.zeros((M, M))
Q[0, 1] = q[0]
for n in range(1, M - 1):
    Q[n, n - 1] = Q[n, n + 1] = q[n] / 2
for n in range(M - 1):
    Q[n, n] = -q[n]
flux = pim @ Q
check(np.abs(flux[: M - 2]).max() < 1e-12, "counterexample pi Q = 0")

# 演習6.B1
pi2 = np.array([0.8, 0.2])
w2 = pi2 * np.array([1, 4]) / (pi2 @ [1, 4])
check(np.allclose(w2, [0.5, 0.5]), "B1")

# ---------- 反例6.5 換算を忘れる：2x2 の吸収の連立方程式と比べる ----------
# 状態 off, on, done
Qc = np.array([[-2.0, 1, 1], [0, -5, 5], [0, 0, 0]])
m = np.linalg.solve(-Qc[:2, :2], np.ones(2))
check(abs(m[0] - 0.6) < 1e-12, "E[T]=0.6")
for tt in (0.3, 1.0, 2.0):
    surv = expm(Qc * tt)[0, :2].sum()
    check(abs(surv - (math.exp(-2 * tt) + (math.exp(-2 * tt) - math.exp(-5 * tt)) / 3)) < 1e-12, "survival")

# ---------- 遅れのある転写：完成を段階で近似せず、ポアソンの間引きを数値積分で ----------
# 開始時刻 s の分子が時刻 t に残る確率 exp(-delta (t-s-h)) を積分する（別の道）
kk, dd, h, T = 5.0, 1.0, 1.0, 3.0
s = np.linspace(0, T - h, 200001)
mean_num = np.trapz(kk * np.exp(-dd * (T - s - h)), s)
check(abs(mean_num - kk / dd * (1 - math.exp(-dd * (T - h)))) < 1e-8, "delay mean")
# B5
lam = 2 * (1 - math.exp(-2))
check(abs(math.exp(-lam) - math.exp(-1.729329)) < 1e-5 and abs(math.exp(-lam) - 0.1774) < 5e-4, "B5")

# ---------- タウ・リープ ----------
check(abs(1 - poisson.cdf(10, 10) - 0.417) < 1e-3, "negative prob 0.42")
check(abs(100 * math.exp(-0.5) - 60.65) < 0.01 and 100 * 0.75 ** 2 == 56.25, "one step")
# 線形の出生 (B3)：確率母関数でなく、分布の漸化を打ち切って計算
beta, tau, x0, nstep = 1.0, 0.1, 3, 10
L = 400
dist = np.zeros(L)
dist[x0] = 1
trans = np.array([np.r_[np.zeros(z), poisson.pmf(np.arange(L - z), beta * tau * z)] for z in range(L)])
for _ in range(nstep):
    dist = dist @ trans
check(abs(dist @ np.arange(L) - x0 * (1 + beta * tau) ** nstep) < 1e-6, "B3 mean")
errs = [x0 * math.exp(1) - x0 * (1 + 1 / n) ** n for n in (100, 200)]
check(abs(errs[0] / errs[1] - 2) < 0.02, "B3 first order")
# 二項の方法 (B4)：1歩ごとの推移行列の n 乗が Bin(x0, e^{-delta n tau})
x0, delta, tau, n = 12, 1.3, 0.2, 5
p = 1 - math.exp(-delta * tau)
Tm = np.array([[binom.pmf(z - y, z, p) if y <= z else 0 for y in range(x0 + 1)] for z in range(x0 + 1)])
check(np.abs(np.linalg.matrix_power(Tm, n)[x0] - binom.pmf(np.arange(x0 + 1), x0, math.exp(-delta * n * tau))).max() < 1e-12, "B4")
# 定理6.13 の上界：出生死滅の結合を打ち切った組の連鎖の行列指数関数で厳密に
k_, d_, T = 3.0, 1.0, 1.0


def coupled_error(tau, M=18):
    states = [(x, z) for x in range(M) for z in range(-6, M)]
    ix = {s: i for i, s in enumerate(states)}
    dist = np.zeros(len(states))
    dist[ix[(0, 0)]] = 1
    mats = {}

    def gen(zb):
        G = np.zeros((len(states),) * 2)
        for (x, z), i in ix.items():
            a_x, a_z = d_ * max(x, 0), d_ * max(zb, 0)
            moves = [((x + 1, z + 1), k_), ((x - 1, z - 1), min(a_x, a_z)),
                     ((x - 1, z), a_x - min(a_x, a_z)), ((x, z - 1), a_z - min(a_x, a_z))]
            for (nx, nz), r in moves:
                if r > 0 and (nx, nz) in ix:
                    j = ix[(nx, nz)]
                    G[i, j] += r
                    G[i, i] -= r
        return expm(G * tau)

    n = int(round(T / tau))
    zs = np.array([s[1] for s in states])
    for _ in range(n):
        new = np.zeros_like(dist)
        for zb in np.unique(zs):
            part = np.where(zs == zb, dist, 0)
            if part.sum() < 1e-13:
                continue
            key = max(zb, 0)
            if key not in mats:
                mats[key] = gen(key)
            new += part @ mats[key]
        dist = new
    err = sum(dist[i] * abs(x - z) for (x, z), i in ix.items())
    xm = sum(dist[i] * x for (x, z), i in ix.items())
    return err, xm


e1, xm1 = coupled_error(0.25)
e2, xm2 = coupled_error(0.125)
check(abs(xm1 - k_ / d_ * (1 - math.exp(-T))) < 1e-6, "coupled marginal of X is exact birth-death")
Lc, A0 = d_, k_
C = Lc * T * math.exp(2 * Lc * T) * A0
check(e1 <= C * 0.25 and e2 <= C * 0.125, "tau bound")
check(1.7 < e1 / e2 < 2.4, "tau first order")
print(f"coupled error: tau=.25 {e1:.4f}, tau=.125 {e2:.4f}, ratio {e1 / e2:.3f}")

# ---------- 定理6.16 速い反応の消去：誤差が eps に比例 ----------
rng = np.random.default_rng(1)
sizes = [3, 2, 4]
n = sum(sizes)
cls = np.repeat(np.arange(3), sizes)
Qf = np.zeros((n, n))
start = 0
for s_ in sizes:
    B = rng.uniform(0.5, 2, (s_, s_))
    np.fill_diagonal(B, 0)
    B -= np.diag(B.sum(1))
    Qf[start:start + s_, start:start + s_] = B
    start += s_
Qs = rng.uniform(0, 1, (n, n))
np.fill_diagonal(Qs, 0)
Qs -= np.diag(Qs.sum(1))
Qbar = np.zeros((3, 3))
for y in range(3):
    idx = np.where(cls == y)[0]
    A = np.vstack([Qf[np.ix_(idx, idx)].T, np.ones(len(idx))])
    piy = np.linalg.lstsq(A, np.r_[np.zeros(len(idx)), 1], rcond=None)[0]
    for y2 in range(3):
        if y2 != y:
            Qbar[y, y2] = piy @ Qs[np.ix_(idx, np.where(cls == y2)[0])].sum(1)
    Qbar[y, y] = -Qbar[y].sum()
g = np.array([1.0, -0.5, 0.3])
errs = []
for eps in (1e-2, 1e-3, 1e-4):
    worst = 0
    for t in (0.0, 0.01, 0.3, 1.0, 2.0):
        u = expm(t * (Qf / eps + Qs)) @ g[cls]
        worst = max(worst, np.abs(u - (expm(t * Qbar) @ g)[cls]).max())
    errs.append(worst)
check(8 < errs[0] / errs[1] < 12 and 9 < errs[1] / errs[2] < 11, "O(eps)")
# 反例: 既約性を外す
Qn = np.array([[-1.0, 0, 1], [0, -3, 3], [0, 0, 0]])
P1 = expm(Qn)
check(abs(P1[0, :2].sum() - math.exp(-1)) < 1e-12 and abs(P1[1, :2].sum() - math.exp(-3)) < 1e-12, "no irreducibility")


# ---------- 酵素反応の表 ----------
def full(e0, s0, c1, cm, c2):
    st = [(p, c) for p in range(s0 + 1) for c in range(0, min(e0, s0 - p) + 1)]
    ix = {s: i for i, s in enumerate(st)}
    Q = np.zeros((len(st),) * 2)
    for (p, c), i in ix.items():
        Tr = s0 - p
        for nx, r in (((p, c + 1), c1 * (e0 - c) * (Tr - c)), ((p, c - 1), cm * c), ((p + 1, c - 1), c2 * c)):
            if r > 0:
                Q[i, ix[nx]] += r
                Q[i, i] -= r
    return st, ix, Q


def rates(e0, s0, c1, cm, c2, kind):
    out = []
    K = (cm + c2) / c1
    for p in range(s0):
        Tr = s0 - p
        if kind == "avg":
            # 速い反応だけの Q 行列の定常分布を数値で解き、本文の積の式と比べる
            m = min(e0, Tr)
            Qf = np.zeros((m + 1, m + 1))
            for c in range(m + 1):
                if c < m:
                    Qf[c, c + 1] = c1 * (e0 - c) * (Tr - c)
                if c > 0:
                    Qf[c, c - 1] = cm * c
                Qf[c, c] = -Qf[c].sum()
            A = np.vstack([Qf.T, np.ones(m + 1)])
            piy = np.linalg.lstsq(A, np.r_[np.zeros(m + 1), 1], rcond=None)[0]
            f = np.array([math.comb(e0, c) * math.perm(Tr, c) * (c1 / cm) ** c for c in range(m + 1)])
            assert np.abs(piy - f / f.sum()).max() < 1e-8, "pi_p formula"
            out.append(c2 * np.arange(m + 1) @ piy)
        elif kind == "sq":
            out.append(c2 * e0 * Tr / (K + Tr))
        else:
            b = e0 + K + Tr
            out.append(c2 * (b - math.sqrt(b * b - 4 * e0 * Tr)) / 2)
    return np.array(out)


def reduced(a):
    n = len(a)
    Q = np.zeros((n + 1, n + 1))
    for p in range(n):
        Q[p, p] = -a[p]
        Q[p, p + 1] = a[p]
    return Q


CASES = dict(A=(1, 20, 0.1, 10, 0.1), B=(1, 20, 0.1, 0, 1), C=(10, 10, 1, 10, 0.1),
             D=(10, 10, 1, 1, 10), E=(2, 20, 0.1, 0, 1), F=(10, 10, 0.1, 100, 1))
TABLE = dict(A=dict(avg=(0.014, -0.9), sq=(0.0003, 0.0), tq=(0.012, 0.9)),
             B=dict(sq=(0.153, 0.0), tq=(0.146, 4.6)),
             C=dict(avg=(0.005, -0.4), sq=(0.411, -37), tq=(0.025, 2.6)),
             D=dict(avg=(0.661, -40), sq=(0.399, -25), tq=(0.034, 20)),
             E=dict(sq=(0.157, -1.8), tq=(0.136, 7.4)),
             F=dict(avg=(0.010, -1.0), sq=(0.009, -0.9), tq=(0.001, 0.1)))
for name, par in CASES.items():
    e0, s0, c1, cm, c2 = par
    st, ix, Q = full(*par)
    tr = [i for i, (p, c) in enumerate(st) if p < s0]
    Mt = np.linalg.solve(-Q[np.ix_(tr, tr)], np.ones(len(tr)))[tr.index(ix[(0, 0)])]
    P = expm(Q * Mt / 2)[ix[(0, 0)]]
    marg = np.array([sum(P[i] for (p, c), i in ix.items() if p == q) for q in range(s0 + 1)])
    for kind, (tv_t, rel_t) in TABLE[name].items():
        a = rates(*par, kind)
        mg = expm(reduced(a) * Mt / 2)[0]
        tv = 0.5 * np.abs(mg - marg).sum()
        rel = 100 * (np.sum(1 / a) - Mt) / Mt
        print(f"{name} {kind}: TV={tv:.4f} rel={rel:+.2f}%")
        check(abs(tv - tv_t) <= (5e-5 if tv_t < 1e-3 else 6e-4), f"table TV {name} {kind}")
        check(abs(rel - rel_t) <= (0.5 if abs(rel_t) >= 10 else 0.05), f"table rel {name} {kind}")
st, ix, Q = full(*CASES["A"])
check(2 * (1 + CASES["A"][3] / CASES["A"][4]) == 202, "events per product")
# 反応の回数の平均：吸収までの時間と出る率の積分 = 2 s0 (1 + cm/c2)
for name in ("A", "C", "E"):
    e0, s0, c1, cm, c2 = CASES[name]
    st, ix, Q = full(*CASES[name])
    tr = [i for i, (p, c) in enumerate(st) if p < s0]
    cnt = np.linalg.solve(-Q[np.ix_(tr, tr)], -np.diag(Q)[tr])[tr.index(ix[(0, 0)])]
    check(abs(cnt / (2 * s0 * (1 + cm / c2)) - 1) < 1e-8, "expected number of reactions")

# ---------- 命題6.19 酵素1分子の待ち時間 ----------
for c1, cm, c2, Tr in [(0.1, 10, 0.1, 7), (0.1, 0, 1, 10), (2.0, 3.0, 5.0, 1)]:
    G = np.array([[-c1 * Tr, c1 * Tr], [cm, -(cm + c2)]])
    m1 = np.linalg.solve(-G, np.ones(2))
    m2 = np.linalg.solve(-G, 2 * m1)
    K = (cm + c2) / c1
    mean, var = m1[0], m2[0] - m1[0] ** 2
    check(abs(mean - (K + Tr) / (c2 * Tr)) < 1e-9, "one enzyme mean")
    check(abs(var - (mean ** 2 - 2 / (c1 * c2 * Tr))) < 1e-7, "one enzyme var")
    check(abs(var / mean ** 2 - (1 - 2 * c1 * c2 * Tr / (cm + c2 + c1 * Tr) ** 2)) < 1e-9, "CV2")
# C2: 密度と P(G>t) の差の符号
c1, c2 = 1.0, 2.0
G = np.array([[-c1, c1], [0, -c2]])
for t in (0.05, 0.5, 2.0):
    surv = expm(G * t)[0].sum()
    check(abs(surv - (c2 * math.exp(-c1 * t) - c1 * math.exp(-c2 * t)) / (c2 - c1)) < 1e-12, "C2 survival")
check(expm(G * 0.05)[0].sum() - math.exp(-0.05 / (1 / c1 + 1 / c2)) > 0, "C2 sign")
# C2(4): K=20, s0=1, c1*1 = c2 のとき
c1, c2, T0 = 0.1, 1.0, 10
check(1 / (T0 + c2 / c1) == 0.05, "C2(4) condition")
G = np.array([[-c1 * T0, c1 * T0], [0, -c2]])
check(abs(np.linalg.solve(-G, np.ones(2))[0] - 2.0) < 1e-12, "C2(4) mean")

# ---------- 命題6.20 全変動距離の期待値の上界（総当たり） ----------
p = np.array([0.5, 0.3, 0.2])
N = 12
ED = 0
for i, j in itertools.product(range(N + 1), repeat=2):
    if i + j <= N:
        c = np.array([i, j, N - i - j])
        pr = math.factorial(N) / np.prod([math.factorial(v) for v in c]) * np.prod(p ** c)
        ED += pr * 0.5 * np.abs(c / N - p).sum()
check(ED <= np.sqrt(p * (1 - p)).sum() / (2 * math.sqrt(N)), "null bound")

# ---------- テレグラフモデル：時刻20の分布と定常分布の差 ----------
kon, koff, k, delta = 0.7, 1.3, 15.0, 1.0
M = 60
n = 2 * M
Q = np.zeros((n, n))
for g in (0, 1):
    for m in range(M):
        i = g * M + m
        if g == 0:
            Q[i, M + m] += kon
        else:
            Q[i, m] += koff
            if m < M - 1:
                Q[i, i + 1] += k
        if m > 0:
            Q[i, i - 1] += delta * m
Q -= np.diag(Q.sum(1))
pt = expm(Q * 20)[0]
marg = pt[:M] + pt[M:]
al, be, rho = kon / delta, koff / delta, k / delta


def poch(a, r):
    out = 1.0
    for i in range(r):
        out *= a + i
    return out


stat = np.array([rho ** m / math.factorial(m) * poch(al, m) / poch(al + be, m) * hyp1f1(al + m, al + be + m, -rho) for m in range(M)])
check(0.5 * np.abs(marg - stat).sum() < 1e-6, "telegraph t=20 vs stationary")

# ---------- 演習の数値 ----------
# A1
t1 = math.log(2) / (1 + 1)
check([1 * 1, 2 * 1 / 2] == [1, 1.0], "A1 rates")
a = [1.0, 1.0]
check(a[0] < 0.8 * 2, "A1 first reaction is 2")
check(abs(t1 - 0.347) < 5e-4 and abs(math.log(4) / 1 - 1.386) < 5e-4, "A1 times")
# A2
new = 1.0 + 4 / 1 * (1.5 - 1.0)
check(new == 3.0, "A2 new")
rem = 1 * (3.0 - 2.0)
check(3.0 + rem / 2 == 3.5, "A2 final")
# A3
check(abs(20 * math.exp(-0.2) - 16.374) < 1e-3, "A3")
check(abs(math.sqrt(math.log(2)) - 0.8326) < 5e-4, "A4")
# C1：2x2 の行列指数と縮約
k1, k2, d, N, t = 2.0, 3.0, 0.5, 5, 1.0
errs = []
for eps in (1e-2, 1e-3):
    G = np.array([[-k1 / eps, k1 / eps], [k2 / eps, -k2 / eps - d]])
    s = expm(G * t)[0].sum()
    errs.append(abs(s - math.exp(-d * k1 / (k1 + k2) * t)))
check(8 < errs[0] / errs[1] < 12, "C1 O(eps)")

# ---------- 追加した例題：手で追った表を、別の実装（出来事の列）で確かめる ----------
def nrm(E1, E2, rate1, T_end, h=None):
    """合成(率 rate1)と分解(1分子あたり1)。h があれば合成は遅れて完成。内部時間で追う。"""
    t, x, R, queue, log = 0.0, 0, [E1[0], E2[0]], [], []
    i1, i2 = 1, 1
    while True:
        a = [rate1, float(x)]
        cand = [t + R[j] / a[j] if a[j] > 0 else math.inf for j in range(2)]
        tc = min(queue) if queue else math.inf
        tn = min(tc, *cand)
        if tn > T_end + 1e-9:
            return log
        for j in range(2):
            R[j] -= a[j] * (tn - t)
        t = tn
        if tc <= min(cand):
            queue.remove(tc)
            x += 1
            kind = "done"
        elif cand[0] <= cand[1]:
            R[0] = E1[i1]
            i1 += 1
            kind = "birth"
            if h is None:
                x += 1
            else:
                queue.append(t + h)
        else:
            R[1] = E2[i2]
            i2 += 1
            x -= 1
            kind = "death"
        log.append((round(t, 6), kind, x))


log = nrm([0.8, 1.0, 0.6, 9.0], [0.9, 1.2, 9.0], 2.0, 1.2)
check(log == [(0.4, "birth", 1), (0.9, "birth", 2), (1.1, "death", 1), (1.2, "birth", 2)], "reidai nrm")
log = nrm([0.8, 1.0, 0.6, 2.4, 9.0], [0.9, 1.5, 9.0], 2.0, 2.2, h=1.0)
check(log == [(0.4, "birth", 0), (0.9, "birth", 0), (1.2, "birth", 0), (1.4, "done", 1),
              (1.9, "done", 2), (2.1, "death", 1), (2.2, "done", 2)], "reidai queue")
# 表の最後の予定時刻 2.9 は、時刻 3.0 まで追って確かめる
log = nrm([0.8, 1.0, 0.6, 2.4, 9.0], [0.9, 1.5, 9.0], 2.0, 3.0, h=1.0)
check(log[-2:] == [(2.4, "birth", 2), (2.9, "death", 1)], "reidai queue next death")
# (H2)の反例（1回目の組を2回目も使う）：2回目の反応の時刻は 2*min(E1,E2)
r2 = np.random.default_rng(3)
E12 = r2.exponential(size=(10 ** 6, 2))
T2 = 2 * E12.min(1)
check(abs((T2 > 1).mean() - math.exp(-1)) < 3e-3, "reuse pair tail")
ok2 = (r2.exponential(0.5, size=10 ** 6) + r2.exponential(0.5, size=10 ** 6) > 1).mean()
check(abs(ok2 - 3 * math.exp(-2)) < 3e-3, "correct two-jump tail")
# 演習 C2(4)：行Bの最初の待ち時間の変動係数の2乗
check(abs((1 - 2 * 0.1 * 1 * 20 / 3 ** 2) - 5 / 9) < 1e-12, "C2(4) CV2")
# 解答 B5 の級数
check(abs(sum(0.2706 ** j / math.factorial(j) for j in range(5)) - 1.3107) < 5e-5, "B5 series")
kap, T0 = 0.01, 10
check(abs(0.1 * kap * T0 / (1 + kap * T0) - 0.00909) < 5e-6, "av")
check(abs(0.1 * 10 / 111 - 0.00901) < 5e-6, "sq")
check(abs(0.05 * (112 - math.sqrt(112 ** 2 - 40)) - 0.00894) < 5e-6, "tq")
al, be, r1 = 2.0, 5.0, 0.7
w = np.array([-r1 / (al + be), be * r1 / (al * (al + be))])
Qf2 = np.array([[-al, al], [be, -be]])
check(np.allclose(Qf2 @ w, [r1, -be * r1 / al]) and abs(be * w[0] + al * w[1]) < 1e-12, "poisson eq 2 states")

print(f"all {n_ok} checks passed")

# --- added: counterexamples and hand computation of the TV bound ---
def _extra():
    import math
    from itertools import count
    probs = [math.exp(-1) / math.factorial(k) for k in range(40)]
    Bs = sum(math.sqrt(x * (1 - x)) for x in probs)
    assert abs(Bs - 1.805) < 2e-3, Bs
    thr = Bs / 200 + math.sqrt(math.log(200) / 20000)
    assert abs(thr - 0.0253) < 1e-4, thr
    # e0=2, T=1, c_{-1}=0: mean from the two-stage chain (binding 2*c1, then c2)
    c1, c2 = 0.3, 0.7
    Q = np.array([[-2 * c1, 2 * c1], [0.0, -c2]])
    mean = np.linalg.solve(-Q, np.ones(2))[0]
    assert abs(mean - (1 / (2 * c1) + 1 / c2)) < 1e-12
    print("extra checks passed")


_extra()
