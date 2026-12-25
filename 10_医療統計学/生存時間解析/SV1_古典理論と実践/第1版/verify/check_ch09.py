"""SV1 第9章の本文と解答の数値・恒等式・有限の反例を確かめる。不一致なら非0で終了する。"""
import sys
from math import comb, exp, log, sqrt

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq, minimize_scalar

fails = []


def check(name, got, want, tol=5e-4):
    if np.any(np.abs(np.asarray(got, float) - np.asarray(want, float)) > tol):
        fails.append(f"{name}: got {got}, want {want}")


def cox(T, d, Zfun, beta):
    """同時刻はブレスロー。Zfun(i,t) は共変量。返り値は辞書。"""
    n = len(T)
    times = sorted({T[i] for i in range(n) if d[i]})
    A, M = np.zeros(n), np.zeros(n)
    w = np.zeros(n)
    y, V, Es, ds, Ws = [], [], [], [], []
    for t in times:
        R = [i for i in range(n) if T[i] >= t]
        D = [i for i in R if d[i] and T[i] == t]
        r = {i: exp(beta * Zfun(i, t)) for i in R}
        W = sum(r.values())
        E = sum(r[i] * Zfun(i, t) for i in R) / W
        v = sum(r[i] * (Zfun(i, t) - E) ** 2 for i in R) / W
        for i in R:
            A[i] += r[i] * len(D) / W
            w[i] -= r[i] * (Zfun(i, t) - E) * len(D) / W
        for i in D:
            w[i] += Zfun(i, t) - E
        y.append(sum(Zfun(i, t) - E for i in D))
        V.append(len(D) * v)
        Es.append(E)
        ds.append(len(D))
        Ws.append(W)
    M = np.array(d, float) - A
    return dict(times=times, A=A, M=M, w=w, y=np.array(y), V=np.array(V), E=np.array(Es),
                d=np.array(ds), W=np.array(Ws), U=sum(y), I=sum(V))


def static(Z):
    return lambda i, t: Z[i]


# ---------- 8人のデータ（第8章） ----------
T = [4, 9, 11, 15, 2, 5, 6, 12]
d = [1, 1, 0, 1, 1, 1, 0, 1]
Z = [1, 1, 1, 1, 0, 0, 0, 0]
b = log(0.5)
r = cox(T, d, static(Z), b)
check("U(bhat)", r["U"], 0, 1e-12)
check("I", r["I"], 1.14667)
order = [4, 0, 5, 6, 1, 2, 7, 3]  # 時刻順 2,4,5,6+,9,11+,12,15
check("Ahat", r["A"][order], [0.1667, 0.1833, 0.5889, 0.5889, 0.4944, 0.4944, 1.6556, 1.8278], 1e-4)
check("Mhat", r["M"][order], [0.8333, 0.8167, 0.4111, -0.5889, 0.5056, -0.4944, -0.6556, -0.8278], 1e-4)
check("sum M", r["M"].sum(), 0, 1e-12)
check("sum ZM", np.dot(Z, r["M"]), 0, 1e-12)
check("sum A", r["A"].sum(), 6, 1e-12)
dev = np.sign(r["M"]) * np.sqrt(-2 * (r["M"] + np.array(d) * np.log(np.where(np.array(d) == 1, r["A"], 1))))
check("dev", dev[order], [1.385, 1.326, 0.487, -1.085, 0.630, -0.994, -0.550, -0.670], 1e-3)
y = r["y"]
check("schoen", y, [-1 / 3, 3 / 5, -1 / 3, 2 / 5, -1 / 3, 0], 1e-12)
scaled = b + 6 / r["I"] * y
check("scaled", scaled, [-2.437, 2.446, -2.437, 1.400, -2.437, -0.693], 1e-3)


def ph_test(r, g):
    g = np.asarray(g, float)
    V, y = r["V"], r["y"]
    U = g @ y
    info = g @ (V * g) - (g @ V) ** 2 / V.sum()
    exact = U ** 2 / info
    gt = ((g - g.mean()) @ y) ** 2 / (V.sum() / len(g) * ((g - g.mean()) ** 2).sum())
    return U, info, exact, gt


U, info, ex, gt = ph_test(r, r["times"])
check("PH U,info", [U, info], [-0.3333, 14.711], 1e-2)
check("PH stat", [ex, gt], [0.0076, 0.0046], 1e-3)

# 累積 Cox-Snell の直線（共変量なし）
r0 = cox(T, d, static([0] * 8), 0.0)
A0 = r0["A"]
for t_val in sorted({A0[i] for i in range(8) if d[i]}):
    na = 0.0
    for s in sorted({A0[i] for i in range(8) if d[i] and A0[i] <= t_val + 1e-12}):
        na += sum(1 for i in range(8) if d[i] and abs(A0[i] - s) < 1e-12) / sum(1 for i in range(8) if A0[i] >= s - 1e-12)
    check("null line", na, t_val, 1e-12)
# 共変量があると直線に乗らない
A = r["A"]
na, pts = 0.0, []
for i in sorted(range(8), key=lambda i: A[i]):
    if d[i]:
        na += 1 / sum(1 for k in range(8) if A[k] >= A[i] - 1e-12)
        pts.append((A[i], na))
check("not line at first two", [pts[0][1], pts[1][1], pts[2][1]], [0.125, 0.2679, 0.4345], 1e-4)

# ---------- 両立: E[delta]=E[Lambda(Ttilde)] と関数形 ----------
for a in (1.0, exp(1)):
    pe = a / (a + 1)
    ET = 1 / (a + 1)
    check("E delta = E Lambda", a * ET, pe, 1e-12)
check("enshu B1", (exp(1) - 1) / (exp(1) + 1), 0.4621, 1e-4)

# ---------- 内的な共変量 ----------
a, l0, l1, t = 0.5, 0.2, 1.0, 3.0
num = exp(-(a + l0) * t)
die_healthy = l0 / (a + l0) * (1 - exp(-(a + l0) * t))
cond = num / (num + die_healthy)
check("internal", [exp(-l0 * t), num, die_healthy, cond], [0.5488, 0.1225, 0.2507, 0.3282], 1e-4)
marg = num + quad(lambda s: a * exp(-(a + l0) * s) * exp(-l1 * (t - s)), 0, t)[0]
check("marginal", marg, num + a / (a + l0 - l1) * (exp(-l1 * t) - exp(-(a + l0) * t)), 1e-10)
check("marginal value", marg, 0.2436, 1e-4)

# ---------- immortal time ----------
for a, lam, th in ((1.0, 1.0, 1.0), (0.5, 0.2, 3.0), (2.0, 0.7, 10.0)):
    pW = a / (a + lam)
    ET_ever = quad(lambda w: a * exp(-(a + lam) * w) * (w + 1 / (th * lam)), 0, np.inf)[0]
    rate_ever = pW / ET_ever
    ET_never = quad(lambda s: s * lam * exp(-(a + lam) * s), 0, np.inf)[0]
    rate_never = (lam / (a + lam)) / ET_never
    check("immortal ratio", rate_ever / rate_never, th * lam / (a + lam + th * lam), 1e-8)
check("ratio 1/3", 1.0 / (1 + 1 + 1), 1 / 3, 1e-12)

# ---------- 非比例ハザードの極限 ----------


def beta_star(end, cens=0.0, late=2.0):
    S0 = lambda t: exp(-t)
    l1 = lambda t: 0.5 if t <= 1 else late
    S1 = lambda t: exp(-0.5 * t) if t <= 1 else exp(-0.5 - late * (t - 1))

    def h(beta):
        th = exp(beta)

        def f(t):
            s0, s1 = S0(t), S1(t)
            return (l1(t) * s1 / (l1(t) * s1 + s0) - th * s1 / (th * s1 + s0)) * 0.5 * (l1(t) * s1 + s0) * exp(-cens * t)

        return quad(f, 0, min(1, end))[0] + (quad(f, 1, end)[0] if end > 1 else 0)

    return brentq(h, -10, 10, xtol=1e-12)


vals = [beta_star(1), beta_star(2), beta_star(4), beta_star(40, 1.0)]
check("beta*", vals, [log(0.5), -0.1217, -0.0518, -0.3719], 2e-4)
check("theta*", np.exp(vals), [0.5, 0.885, 0.950, 0.689], 1e-3)
check("rare approx", (0.5 * 1 + 2 * 3) / 4, 1.625, 1e-12)


# まれなイベントの近似は、ハザードを小さくすると厳密な極限に近づく
def beta_star_rare(eps, tau=4.0):
    def h(beta):
        th = exp(beta)

        def f(t):
            lam1 = (0.5 if t <= 1 else 2.0) * eps
            s0 = exp(-eps * t)
            s1 = exp(-eps * (0.5 * t if t <= 1 else 0.5 + 2 * (t - 1)))
            return (lam1 * s1 / (lam1 * s1 + eps * s0) - th * s1 / (th * s1 + s0)) * (lam1 * s1 + eps * s0)

        return quad(f, 0, 1)[0] + quad(f, 1, tau)[0]

    return brentq(h, -10, 10)


check("rare limit", exp(beta_star_rare(1e-4)), 1.625, 2e-3)

# ---------- ロバスト分散: スコア残差の和 = U ----------
T5, d5, Z5 = [1, 2, 3, 4], [1, 1, 1, 1], [1, 0, 1, 0]
r5 = cox(T5, d5, static(Z5), 0.0)
check("score resid", r5["w"], [0.375, -7 / 72, -7 / 72, 35 / 72], 1e-10)
check("B5 U I B", [r5["U"], r5["I"], (r5["w"] ** 2).sum()], [2 / 3, 13 / 18, 0.3958], 1e-4)
check("B5 tests", [r5["U"] ** 2 / r5["I"], r5["U"] ** 2 / (r5["w"] ** 2).sum()], [0.615, 1.123], 1e-3)

# ---------- ファース ----------


def pen(beta, risk):
    th = exp(beta)
    l = sum(-log(n1 * th + n0) for n1, n0 in risk)
    I = sum(n1 * n0 * th / (n1 * th + n0) ** 2 for n1, n0 in risk)
    return l + 0.5 * log(I)


risk = [(4, 4), (4, 3), (4, 2), (4, 1)]
o = minimize_scalar(lambda x: -pen(x, risk), bounds=(-20, 10), method="bounded", options={"xatol": 1e-10})
check("firth theta", [o.x, exp(o.x)], [-2.948, 0.0524], 2e-3)
for n1, n0 in ((3, 3), (4, 4), (5, 2)):
    o1 = minimize_scalar(lambda x: -pen(x, [(n1, n0)]), bounds=(-20, 10), method="bounded", options={"xatol": 1e-12})
    check("firth one time", exp(o1.x), n0 / (3 * n1), 1e-5)
# 尾部: I -> 0、l* -> -inf
check("tails", [pen(-60, risk) < -20, pen(60, risk) < -20], [1, 1], 0)
# 発散側の上限 sup l
check("sup l", -log(4 * 3 * 2 * 1), sum(-log(n0) for _, n0 in risk), 1e-12)

# ---------- 演習 ----------
# A1
T1 = [2, 3, 4, 8, 5, 7, 10, 13]
d1 = [1, 1, 0, 0, 1, 1, 1, 1]
Z1 = [1, 1, 1, 1, 0, 0, 0, 0]
r1 = cox(T1, d1, static(Z1), log(2))
check("A1 U", r1["U"], 0, 1e-12)
check("A1 A", r1["A"], [1 / 6, 0.3667, 0.3667, 1.1, 0.35, 0.55, 1.05, 2.05], 1e-4)
check("A1 M", r1["M"], [0.8333, 0.6333, -0.3667, -1.1, 0.65, 0.45, -0.05, -1.05], 1e-4)
check("A1 dev", sqrt(-2 * (5 / 6 + log(1 / 6))), 1.385, 1e-3)
check("A1 dev8", -sqrt(2 * 1.1), -1.483, 1e-3)
# A2: 移植
W = [4, None, None, 1]
T2, d2 = [6, 3, 9, 5], [1, 1, 0, 1]
td = lambda i, t: 1 if (W[i] is not None and W[i] < t) else 0
ev = lambda i, t: 1 if W[i] is not None else 0
ra, rb = cox(T2, d2, td, 0.0), cox(T2, d2, ev, 0.0)
check("A2 U", [ra["U"], rb["U"]], [7 / 12, 1 / 3], 1e-10)
for th in (0.3, 1.0, 2.7):
    La = th ** 2 / ((th + 3) * (2 * th + 1) * (th + 1))
    Lb = th ** 2 / ((2 * th + 2) * (2 * th + 1) * (th + 1))
    for Zf, L in ((td, La), (ev, Lb)):
        rr = cox(T2, d2, Zf, log(th))
        prod = 1.0
        for j, t in enumerate(rr["times"]):
            i = [k for k in range(4) if d2[k] and T2[k] == t][0]
            prod *= th ** Zf(i, t) / rr["W"][j]
        check("A2 L", prod, L, 1e-10)
# B2: 内的
check("B2 marg", marg, 0.2436, 1e-4)
# B4
check("B4 theta", [(0.5 + 2 * 1) / 2, (0.5 + 2 * 3) / 4, (0.5 + 2 * 9) / 10], [1.25, 1.625, 1.85], 1e-12)
# C1: g = 1{t>5}
g = [1 if t > 5 else 0 for t in r["times"]]
U, info, ex, gt = ph_test(r, g)
check("C1", [U, info, ex, gt], [0.0667, 0.2759, 0.0161, 0.0155], 3e-4)
check("C1 parts", [r["V"][3:].sum(), r["V"][:3].sum()], [0.4622, 0.6844], 1e-4)
# 対称な beta(t): g=(-1,0,1)、ずれ(-c,2c,-c)
check("symmetric", np.dot([-1, 0, 1], [-1, 2, -1]), 0, 0)
# C3: 時間依存共変量では sum Z(Ttilde) M は0と限らない
rc = cox(T2, d2, td, log(2))
i_end = [td(i, T2[i]) for i in range(4)]
check("C3 sum M", rc["M"].sum(), 0, 1e-12)
full = np.dot(i_end, rc["M"])
check("C3 end-value", full, -1 / 15, 1e-4)
check("C3 U", rc["U"], 2 - (2 / 5 + 4 / 5 + 2 / 3), 1e-10)
for th in (0.5, 2.0, 2.49):
    rr = cox(T2, d2, td, log(th))
    check("C3 diff", np.dot(i_end, rr["M"]), rr["U"] - 1 / (th + 3), 1e-10)
# B5
check("B5 w sum", r5["w"].sum(), r5["U"], 1e-12)
# B1, B2
check("B2 form", exp(-0.2 * 3), 0.5488, 1e-4)
# 本文の追加分
base = cox(T, d, static([0] * 8), 0.0)["A"]
check("wrong baseline sum", sum(a * (0.5 if z else 1) for a, z in zip(base, Z)), 4.09, 1e-2)
check("form cex", quad(lambda x: -x / 2 * exp(-x), 0, np.inf)[0], -0.5, 1e-10)
check("U(0)", cox(T, d, static(Z), 0.0)["U"], -0.821, 1e-3)
for x, m in ((0, 5), (3, 7)):
    o2 = minimize_scalar(lambda bb: -((x + 0.5) * bb - (m + 1) * log(1 + exp(bb))), bounds=(-20, 20), method="bounded")
    check("binom firth", 1 / (1 + exp(-o2.x)), (x + 0.5) / (m + 1), 1e-5)
for th in (0.3, 1.0, 2.7, 4.0):
    for Zf, L in ((lambda i, t: [1 if t > 3 else 0, 0, 1][i], 1 / (2 * (th + 2))),
                  (lambda i, t: [1, 0, 1][i], 1 / (2 * (2 * th + 1)))):
        ex3 = cox([8, 2, 6], [1, 1, 1], Zf, log(th))
        prod = 1.0
        for j, tj in enumerate(ex3["times"]):
            i = [8, 2, 6].index(tj)
            prod *= th ** Zf(i, tj) / ex3["W"][j]
        check("split example L", prod, L, 1e-12)
check("split example score", [cox([8, 2, 6], [1, 1, 1], lambda i, t: [1 if t > 3 else 0, 0, 1][i], 0.0)["U"],
                              cox([8, 2, 6], [1, 1, 1], static([1, 0, 1]), 0.0)["U"]], [-1 / 3, -2 / 3], 1e-12)

# 重みを観察中の人数だけにした時間平均（演習 B4 の解答）
for tau, want in ((2, 0.888), (4, 0.970)):
    tot = lambda t: exp(-t) + exp(-(0.5 * t if t <= 1 else 0.5 + 2 * (t - 1)))
    num = 0.5 * quad(tot, 0, 1)[0] + 2 * quad(tot, 1, tau)[0]
    check("weight by number at risk", num / (quad(tot, 0, 1)[0] + quad(tot, 1, tau)[0]), want, 2.5e-3)
check("group1 share at tau=2", [exp(0.5) / (1 + exp(0.5)), exp(-0.5) / (1 + exp(-0.5))], [0.62, 0.38], 5e-3)

# 移植の割合 pi(u)（演習 B3）。数値積分と閉じた式
for a, lam, th in ((1.0, 1.0, 3.0), (0.5, 0.2, 0.3), (1.0, 1.0, 2.0)):
    for u in (0.3, 2.0):
        Q = quad(lambda v: a * exp(-(a + lam) * v) * exp(-th * lam * (u - v)), 0, u)[0]
        k = a + lam - th * lam
        closed = a * u * exp(-(a + lam) * u) if abs(k) < 1e-12 else a * (exp(-th * lam * u) - exp(-(a + lam) * u)) / k
        check("transplant Q", Q, closed, 1e-10)

# ファース: p=3（定理 9.19 の行列式が0に近づくこと）
rng3 = np.random.default_rng(3)
Zm = rng3.integers(0, 2, (12, 3)).astype(float)


def det_info(beta):
    out = np.zeros((3, 3))
    for i in range(12):
        R = Zm[i:]
        x = R @ beta
        q = np.exp(x - x.max())
        q /= q.sum()
        E = q @ R
        out += (R - E).T @ ((R - E) * q[:, None])
    return np.linalg.det(out)


check("p=3 I(0) positive", det_info(np.zeros(3)) > 1e-3, 1, 0)
for _ in range(50):
    a3 = rng3.normal(size=3)
    a3 /= np.linalg.norm(a3)
    check("p=3 det tail", det_info(2000 * a3), 0, 1e-3)


# ファース: 打ち切りがあると極大が二つ
def firth_two(x):
    th = np.exp(x)
    return (-np.log(900 * th + 30) + x - np.log(th + 29)
            + 0.5 * np.log(30 * th / (30 * th + 1) ** 2 + 29 * th / (th + 29) ** 2))


grid = np.linspace(-10, 10, 200001)
f2 = firth_two(grid)
peak = np.where((f2[1:-1] > f2[:-2]) & (f2[1:-1] > f2[2:]))[0] + 1
check("two maxima count", len(peak), 2, 0)
check("two maxima", grid[peak], [-2.274, 2.240], 1e-3)
check("two maxima height", f2[peak][0], f2[peak][1], 1e-6)

# 命題9.20: 打ち切りのない2値の共変量では l_F'' <= -I/2 - E_w[k] < 0
grid = np.linspace(-15, 15, 601)
tg = np.exp(grid)
rng4 = np.random.default_rng(4)
worst, gap = -np.inf, 0.0
for k in range(2000):
    m1, m0 = (rng4.integers(1, 40, 2) if k % 2 else (rng4.integers(1, 6), rng4.integers(20, 200)))
    zz = np.r_[np.ones(m1), np.zeros(m0)]
    rng4.shuffle(zz)
    n1 = np.cumsum(zz[::-1])[::-1]
    n0 = np.cumsum((1 - zz)[::-1])[::-1]
    both = (n1 > 0) & (n0 > 0)
    n1, n0 = n1[both], n0[both]
    pj = np.outer(n1, tg) / (np.outer(n1, tg) + n0[:, None])
    qj = n0[:, None] / (np.outer(n1, tg) + n0[:, None])
    kj = pj * qj
    info = kj.sum(0)
    w = kj / info
    Ek = (w * kj).sum(0)
    var = (w * (pj - (w * pj).sum(0)) ** 2).sum(0)
    d2 = -info - Ek + 2 * var
    worst = max(worst, float((d2 + info / 2 + Ek).max()))
    if k < 20:  # 2次導関数の式を、直接の差分と比べる
        for x in (-2.0, 0.3, 1.5):
            h = 1e-4
            risk_k = list(zip(n1, n0))
            zsum = sum(zz[: len(n1)])
            f = lambda b: b * zsum + pen(b, risk_k)
            num = (f(x + h) - 2 * f(x) + f(x - h)) / h**2
            th = exp(x)
            p_ = n1 * th / (n1 * th + n0)
            k_ = p_ * (1 - p_)
            w_ = k_ / k_.sum()
            ana = -k_.sum() - w_ @ k_ + 2 * (w_ @ (p_ - w_ @ p_) ** 2)
            gap = max(gap, abs(num - ana) / (1 + abs(ana)))
check("prop firth uniq bound", worst <= 1e-12, 1, 0)
check("prop firth second derivative", gap, 0, 1e-4)


# 演習 B6: 共変量 0, 1, 20（死亡の順）では極大が二つ
def lF_b6(beta):
    zs = np.array([0.0, 1.0, 20.0])
    l, info = 0.0, 0.0
    for j in range(3):
        R = zs[j:]
        x = beta * R
        q = np.exp(x - x.max())
        l += beta * zs[j] - x.max() - log(q.sum())
        q /= q.sum()
        info += q @ (R - q @ R) ** 2
    return l + 0.5 * log(info)


va = [lF_b6(-log(3)), lF_b6(-log(2)), lF_b6(0.0)]
check("B6 values", va, [-1.1247, -1.1554, 0.7904], 1e-4)
check("B6 order", [va[1] < va[0], va[1] < va[2]], [1, 1], 0)
o_a = minimize_scalar(lambda x: -lF_b6(x), bounds=(-3, -0.7), method="bounded", options={"xatol": 1e-10})
o_b = minimize_scalar(lambda x: -lF_b6(x), bounds=(-0.6, 1), method="bounded", options={"xatol": 1e-10})
check("B6 maxima", [o_a.x, o_b.x], [-1.099, -0.0726], 1e-3)
# C4
ps = np.linspace(0, 1, 100001)
check("kappa3 max", np.abs(ps * (1 - ps) * (1 - 2 * ps)).max(), 1 / (6 * sqrt(3)), 1e-8)
rng = np.random.default_rng(1)
for _ in range(20000):
    p0, b0, delta = rng.uniform(0.01, 0.99), 0.0, rng.uniform(-3, 3)
    p1 = p0 * exp(delta) / (p0 * exp(delta) + 1 - p0)
    R = p1 - p0 - p0 * (1 - p0) * delta
    assert abs(R) <= delta ** 2 / (12 * sqrt(3)) + 1e-12
check("C4 V", [0.1 * 0.9, 0.25, 0.09 / 0.17, 0.25 / 0.17], [0.09, 0.25, 0.5294, 1.4706], 1e-4)

# 尺度化残差の例（本文）
check("V example", [2 / 9, 6 / 25, r["I"] / 6], [0.2222, 0.24, 0.1911], 1e-4)

if fails:
    print("\n".join(fails))
    sys.exit(1)
print("all checks passed")
