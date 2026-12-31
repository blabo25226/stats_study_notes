"""第7章の数値・有限の反例・恒等式の検算。不一致なら非0で終わる。

本文の式を写すだけにせず、介入した分布の全列挙、同時分布の全列挙、数値積分などの別の方法でも値を出す。
"""
import itertools
from fractions import Fraction as F

import numpy as np

H = F(1, 2)
checks = 0


def eq(a, b, msg, tol=None):
    global checks
    checks += 1
    ok = (a == b) if tol is None else abs(float(a) - float(b)) <= tol
    assert ok, f"{msg}: {a} != {b}"


def bern(p, v):
    return p if v else 1 - p


def joint(order, kernels, do=None):
    """2値の変数の切断した因数分解。kernels[v] = (親, 値1の確率を返す関数)"""
    do = do or {}
    out = {}
    for vals in itertools.product((0, 1), repeat=len(order)):
        d = dict(zip(order, vals))
        p = F(1)
        for v in order:
            if v in do:
                p *= int(d[v] == do[v])
            else:
                par, f = kernels[v]
                p *= bern(f(*[d[u] for u in par]), d[v])
        out[vals] = out.get(vals, 0) + p
    return order, out


def pr(dist, cond=None, **ev):
    order, out = dist
    cond = cond or {}
    num = den = F(0)
    for vals, p in out.items():
        d = dict(zip(order, vals))
        if all(d[k] == v for k, v in cond.items()):
            den += p
            if all(d[k] == v for k, v in ev.items()):
                num += p
    return num / den


def adjust(dist, a, Z):
    total = F(0)
    for z in itertools.product((0, 1), repeat=len(Z)):
        c = dict(zip(Z, z))
        pz = pr(dist, **c) if Z else F(1)
        total += pz * pr(dist, {**c, "A": a}, Y=1)
    return total


def bias(order, ker, Z):
    obs = joint(order, ker)
    truth = pr(joint(order, ker, {"A": 1}), Y=1) - pr(joint(order, ker, {"A": 0}), Y=1)
    est = adjust(obs, 1, Z) - adjust(obs, 0, Z)
    return truth, est


# --- 表7.1の4人 ---
A = [1, 1, 0, 0]
for y1, y0, ate in [([1, 1, 0, 0], [1, 1, 0, 0], 0), ([1, 1, 1, 1], [0, 0, 0, 0], 1)]:
    Y = [y1[i] if A[i] else y0[i] for i in range(4)]
    eq(Y, [1, 1, 0, 0], "four patients observed")
    eq(F(sum(y1) - sum(y0), 4), ate, "four patients ate")

# --- 例7.2 干渉 ---
p = {(0, 0): F(2, 5), (0, 1): F(1, 5), (1, 0): F(1, 10), (1, 1): F(1, 20)}


def diff_cov(p, q):
    return sum(bern(q, b) * (p[(1, b)] - p[(0, b)]) for b in (0, 1))


eq(diff_cov(p, F(1, 10)), F(-285, 1000), "vaccine q=.1")
eq(diff_cov(p, F(9, 10)), F(-165, 1000), "vaccine q=.9")
eq(p[(1, 1)] - p[(0, 0)], F(-35, 100), "vaccine all")

# --- 例題7.1（介入の分布を全列挙して真値を出す） ---
ker = {
    "X": ((), lambda: F(2, 5)),
    "A": (("X",), lambda x: F(1, 5) if x else F(7, 10)),
    "Y": (("A", "X"), lambda a, x: {(1, 0): F(9, 10), (1, 1): F(3, 5), (0, 0): F(4, 5), (0, 1): F(2, 5)}[(a, x)]),
}
order = ["X", "A", "Y"]
obs = joint(order, ker)
eq(pr(obs, A=1), H, "P(A=1)")
eq(pr(obs, {"A": 1}, Y=1), F(852, 1000), "naive1")
eq(pr(obs, {"A": 0}, Y=1), F(544, 1000), "naive0")
eq(pr(obs, {"A": 1}, Y=1) - pr(obs, {"A": 0}, Y=1), F(308, 1000), "naive diff")
for x, a, val in [(0, 1, F(378, 1000)), (1, 1, F(48, 1000)), (0, 0, F(144, 1000)), (1, 0, F(128, 1000))]:
    eq(pr(obs, X=x, A=a, Y=1), val, "ipw intermediate")
for a, val in [(1, F(39, 50)), (0, F(16, 25))]:
    eq(pr(joint(order, ker, {"A": a}), Y=1), val, "do")
    eq(adjust(obs, a, ["X"]), val, "standardization")
    ipw = sum(pr(obs, X=x, A=a, Y=1) / pr(obs, {"X": x}, A=a) for x in (0, 1))
    eq(ipw, val, "ipw")
eq(sum(pr(obs, {"A": 1}, X=x) * pr(obs, {"A": 0, "X": x}, Y=1) for x in (0, 1)), F(736, 1000), "E[Y0|A=1]")
eq(sum(pr(obs, {"A": 0}, X=x) * pr(obs, {"A": 0, "X": x}, Y=1) for x in (0, 1)), F(544, 1000), "E[Y0|A=0]")

# --- 反例：M字型 ---
km = {
    "U1": ((), lambda: H), "U2": ((), lambda: H),
    "X": (("U1", "U2"), lambda u, v: F(max(u, v))),
    "A": (("U1",), lambda u: F(1, 5) + F(3, 5) * u),
    "Y": (("U2",), lambda u: F(1, 5) + F(3, 5) * u),
}
om = ["U1", "U2", "X", "A", "Y"]
dm = joint(om, km)
eq(pr(dm, {"X": 0}, A=1), F(1, 5), "M pos0")
eq(pr(dm, {"X": 1}, A=1), F(3, 5), "M pos1")
eq(pr(dm, {"X": 0, "A": 1}, Y=1), F(1, 5), "M mu1(0)")
eq(pr(dm, {"X": 0, "A": 0}, Y=1), F(1, 5), "M mu0(0)")
eq(pr(dm, {"X": 1, "A": 1}, Y=1), F(8, 15), "M mu1")
eq(pr(dm, {"X": 1, "A": 0}, Y=1), F(7, 10), "M mu0")
eq(bias(om, km, ["X"])[1], F(-1, 8), "M bias")
eq(bias(om, km, ["X"])[0], 0, "M truth")
eq(bias(om, km, [])[1], 0, "M unadjusted")

# --- 反例：中間の変数 ---
kmed = {
    "A": ((), lambda: H),
    "M": (("A",), lambda a: F(1, 5) + F(3, 5) * a),
    "Y": (("M",), lambda m: F(3, 10) + F(2, 5) * m),
}
omed = ["A", "M", "Y"]
t, est = bias(omed, kmed, ["M"])
eq(t, F(6, 25), "med truth")
eq(pr(joint(omed, kmed, {"A": 1}), Y=1), F(31, 50), "med psi1")
eq(pr(joint(omed, kmed, {"A": 0}), Y=1), F(19, 50), "med psi0")
eq(est, 0, "med adjusted")
eq(bias(omed, kmed, [])[1], F(6, 25), "med unadjusted")

# --- 反例：選択 ---
ks = {"A": ((), lambda: H), "Y": ((), lambda: H),
      "S": (("A", "Y"), lambda a, y: F(1, 10) + F(2, 5) * a + F(2, 5) * y)}
ds = joint(["A", "Y", "S"], ks)
eq(pr(ds, {"A": 1, "S": 1}, Y=1), F(9, 14), "sel1")
eq(pr(ds, {"A": 0, "S": 1}, Y=1), F(5, 6), "sel0")
eq(F(9, 14) - F(5, 6), F(-4, 21), "sel diff")
eq(pr(ds, {"A": 1, "S": 0}, Y=1), F(1, 6), "sel1 S=0")
eq(pr(ds, {"A": 0, "S": 0}, Y=1), F(5, 14), "sel0 S=0")

# --- 反例：外挿 ---
eq(F(2, 10) + 2 * F(2, 10), F(3, 5), "linear extrapolation")
eq((F(1, 5) + F(2, 5) + F(3, 5)) / 3, F(2, 5), "psi1 linear")
eq((F(1, 5) + F(2, 5) + 1) / 3, F(8, 15), "upper")
eq((F(1, 5) + F(2, 5)) / 3, F(1, 5), "lower")

# --- 反例：打ち消し（共分散を行列で、正規の独立は共分散0で） ---
L = np.array([[1, 0, 0], [1, 1, 0], [1 - 2, 1, 1]])  # C, A=C+e, Y=A-2C+eta の係数行列
S = L @ L.T
eq(S[1, 2], 0, "cov A Y")
# 潜在結果 Y^a = a - 2C + eta と A の共分散（0 でないので交換可能でない）
eq((np.array([-2, 0, 1]) * L[1]).sum(), -2, "cov Y^a A")
coef = np.linalg.solve(S[np.ix_([1, 0], [1, 0])], S[[1, 0], 2])
eq(coef[0], 1, "adjusted slope", 1e-12)

# --- 併合できない指標 ---
r = {(0, 0): 0.1824, (0, 1): 0.8176, (1, 0): 0.5, (1, 1): 0.9526}  # (a,z)


def odds(p):
    return p / (1 - p)


expit = lambda t: 1 / (1 + np.exp(-t))
for (a, z), v in r.items():
    eq(round(float(expit(-1.5 + 1.5 * a + 3 * z)), 4), v, "risk table")
for z in (0, 1):
    eq(odds(r[(1, z)]) / odds(r[(0, z)]), 4.48, "conditional OR", 0.005)
psi1, psi0 = 0.5 * (r[(1, 0)] + r[(1, 1)]), 0.5 * (r[(0, 0)] + r[(0, 1)])
eq(odds(psi1) / odds(psi0), 2.65, "marginal OR", 0.005)
eq(psi1, 0.7263, "psi1", 5e-5)
eq(psi1 - psi0, 0.2263, "RD", 5e-5)
e = {0: 0.2, 1: 0.6}
cell = {(z, a): 0.5 * (e[z] if a else 1 - e[z]) * r[(a, z)] for z in (0, 1) for a in (0, 1)}
eq(cell[(0, 1)], 0.05, "cell01")
eq(cell[(1, 1)], 0.2858, "cell11", 5e-5)
eq(cell[(0, 1)] / e[0] + cell[(1, 1)] / e[1], psi1, "ipw psi1", 1e-12)
n1 = (cell[(0, 1)] + cell[(1, 1)]) / (0.5 * (e[0] + e[1]))
n0 = (cell[(0, 0)] + cell[(1, 0)]) / (1 - 0.5 * (e[0] + e[1]))
eq(n1, 0.8394, "crude1", 5e-5)
eq(n0, 0.3941, "crude0", 5e-5)
eq(odds(n1) / odds(n0), 8.0, "crude OR", 0.05)

# --- 上下限：端点と構成 ---
rng = np.random.default_rng(1)
for _ in range(2000):
    q = rng.dirichlet(np.ones(8))  # (A, Y0, Y1) の分布
    tab = q.reshape(2, 2, 2)
    psi = tab[:, :, 1].sum() - tab[:, 1, :].sum()
    pay = {}
    for a in (0, 1):
        for y in (0, 1):
            pay[(a, y)] = tab[a].take(y, axis=1 if a else 0).sum()
    lo = -(pay[(1, 0)] + pay[(0, 1)])
    hi = pay[(1, 1)] + pay[(0, 0)]
    assert lo - 1e-12 <= psi <= hi + 1e-12
    assert abs(hi - lo - 1) < 1e-12 and lo <= 0 <= hi
checks += 1

# --- 定理の調整の式を、乱数で作った因果ベイジアンネットワークで確かめる（親にだけ効く決定的な変数を含む） ---
rg = np.random.default_rng(20261231)


def rand_tab(k, det=False):
    t = {v: F(int(rg.integers(1, 9)), 10) for v in itertools.product((0, 1), repeat=k)}
    return t


for _ in range(200):
    # 変数: I -> A (I=0 なら A=0 を強制), C -> A, C -> L, L -> Y, A -> M -> Y, A -> Y。X={C}
    ta, tl, tm, ty = rand_tab(1), rand_tab(1), rand_tab(1), rand_tab(3)
    k = {
        "I": ((), lambda: H), "C": ((), lambda: F(2, 5)),
        "A": (("I", "C"), lambda i, c, ta=ta: ta[(c,)] if i else F(0)),
        "L": (("C",), lambda c, tl=tl: tl[(c,)]),
        "M": (("A",), lambda a, tm=tm: tm[(a,)]),
        "Y": (("L", "M", "A"), lambda l, m, a, ty=ty: ty[(l, m, a)]),
    }
    o = ["I", "C", "A", "L", "M", "Y"]
    d = joint(o, k)
    for a in (0, 1):
        truth = pr(joint(o, k, {"A": a}), Y=1)
        eq(adjust(d, a, ["C"]), truth, "backdoor X={C}")
        eq(adjust(d, a, ["L"]), truth, "backdoor X={L}")

# --- バタフライ型（演習B1）：乱数の分布で、調整の式が真値に一致する集合を調べる ---
need = [("L", "U1"), ("L", "U2"), ("L", "U1", "U2")]
allsets = [s for r_ in range(4) for s in itertools.combinations(("L", "U1", "U2"), r_)]
agree = {s: True for s in allsets}
for _ in range(20):
    tl, ta, ty = rand_tab(2), rand_tab(2), rand_tab(3)
    k = {
        "U1": ((), lambda: H), "U2": ((), lambda: F(2, 5)),
        "L": (("U1", "U2"), lambda u, v, t=tl: t[(u, v)]),
        "A": (("U1", "L"), lambda u, l, t=ta: t[(u, l)]),
        "Y": (("U2", "L", "A"), lambda u, l, a, t=ty: t[(u, l, a)]),
    }
    o = ["U1", "U2", "L", "A", "Y"]
    d = joint(o, k)
    for s in allsets:
        for a in (0, 1):
            if adjust(d, a, list(s)) != pr(joint(o, k, {"A": a}), Y=1):
                agree[s] = False
eq(sorted(s for s in allsets if agree[s]), sorted(need), "butterfly sets")

# --- 演習 ---
eq(F(30, 50) - F(10, 50), F(2, 5), "A1 naive")
eq((-(F(20 + 10, 100)), F(30 + 40, 100)), (F(-3, 10), F(7, 10)), "A1 bounds")
k = {"X": ((), lambda: H), "A": (("X",), lambda x: F(3, 4) if x else F(1, 4)),
     "Y": (("A", "X"), lambda a, x: {(1, 0): H, (1, 1): F(3, 10), (0, 0): F(2, 5), (0, 1): F(1, 10)}[(a, x)])}
d = joint(["X", "A", "Y"], k)
eq(adjust(d, 1, ["X"]) - adjust(d, 0, ["X"]), F(3, 20), "A2 psi")
eq(pr(d, {"A": 1}, Y=1), F(7, 20), "A2 naive1")
eq(pr(d, {"A": 0}, Y=1), F(13, 40), "A2 naive0")
pa = {(0, 0): F(1, 2), (0, 1): F(3, 10), (1, 0): F(1, 5), (1, 1): F(1, 10)}
eq(diff_cov(pa, F(1, 5)), F(-28, 100), "A4 .2")
eq(diff_cov(pa, F(4, 5)), F(-22, 100), "A4 .8")
eq(pa[(1, 1)] - pa[(0, 0)], F(-2, 5), "A4 all")
kb = {"A": ((), lambda: H), "U": ((), lambda: H),
      "M": (("A", "U"), lambda a, u: F(1, 10) + F(2, 5) * a + F(2, 5) * u),
      "Y": (("U",), lambda u: F(1, 5) + F(3, 5) * u)}
ob = ["A", "U", "M", "Y"]
db = joint(ob, kb)
for m in (0, 1):
    eq(pr(db, {"A": 1, "M": m}, Y=1) - pr(db, {"A": 0, "M": m}, Y=1), F(-4, 35), "B2")
    eq(pr(db, {"A": 1, "M": m}, U=1), F(9, 14) if m else F(1, 6), "B2 u1")
    eq(pr(db, {"A": 0, "M": m}, U=1), F(5, 6) if m else F(5, 14), "B2 u0")
# B3: (U1,U2,eX,eA,eY) -> (X,A,Y)
M = np.array([[1, 1, 1, 0, 0], [1, 0, 0, 1, 0], [0, 1, 0, 0, 1]])
C = M @ M.T
eq(np.linalg.solve(C[np.ix_([1, 0], [1, 0])], C[[1, 0], 2])[0], -0.2, "B3", 1e-12)
# C2(c)
kc = {"X": ((), lambda: H), "Y": ((), lambda: H), "S": (("X", "Y"), lambda x, y: F(int(x == y))),
      "T": (("S",), lambda s: F(1, 10) + F(4, 5) * s)}
dc = joint(["X", "Y", "S", "T"], kc)
eq(pr(dc, {"T": 1}, X=1, Y=1), F(9, 20), "C2c joint")
eq(pr(dc, {"T": 1}, X=1), H, "C2c marg")
# D1: 観測できない平均 m_a を [0,1] で切った上下限と、解答の区分ごとの式
clip = lambda v: min(max(v, 0.0), 1.0)
layers = [(0.6, 0.7, 0.9, 0.8), (0.4, 0.2, 0.6, 0.4)]  # (割合, e, mu1, mu0)


def piece(d, table):
    for upper, c0, c1 in table:
        if d <= upper:
            return c0 + c1 * d


low = [(0.2, 0.14, -1), (0.6, 0.056, -0.58), (0.9, -0.184, -0.18), (9, -0.346, 0)]
up = [(0.1, 0.14, 1), (0.4, 0.158, 0.82), (0.8, 0.318, 0.42), (9, 0.654, 0)]
for delta in np.linspace(0, 1, 201):
    lo = sum(w * (ex * m1 + (1 - ex) * clip(m1 - delta) - (1 - ex) * m0 - ex * clip(m0 + delta))
             for w, ex, m1, m0 in layers)
    hi = sum(w * (ex * m1 + (1 - ex) * clip(m1 + delta) - (1 - ex) * m0 - ex * clip(m0 - delta))
             for w, ex, m1, m0 in layers)
    eq(lo, piece(delta, low), "D1 lower", 1e-12)
    eq(hi, piece(delta, up), "D1 upper", 1e-12)
# delta>=0.9 の区間は仮定なしの上下限
eq(-(pr(obs, A=1, Y=0) + pr(obs, A=0, Y=1)), F(-346, 1000), "D1 no-assumption lower")
eq(pr(obs, A=1, Y=1) + pr(obs, A=0, Y=0), F(654, 1000), "D1 no-assumption upper")

# g-formula の後の注の反例: e(x)=x, A=1 の Y^1=±1/x。x の積分を対数目盛の台形則で出す
for eps in (1e-3, 1e-6):
    x = np.exp(np.linspace(np.log(eps), 0, 20001))
    abs_y1 = x * (1 / x)          # E|Y^1| の被積分関数 = 1
    ipw_abs = x * (1 / x) / x     # E|1_1 Y / e(X)| の被積分関数 = 1/x
    eq(np.trapz(abs_y1, x), 1 - eps, "E|Y1|", 1e-6)
    eq(np.trapz(ipw_abs, x), -np.log(eps), "E|IPW| diverges", 1e-5)

# --- 数値実験の理論分散：デルタ法を数値微分で別に出す ---
keys = [(x, a, y) for x in (0, 1) for a in (0, 1) for y in (0, 1)]
base = np.array([float(pr(obs, X=x, A=a, Y=y)) for x, a, y in keys])


def psi_hat(q):
    q = q.reshape(2, 2, 2)
    q = q / q.sum()
    m = q[:, :, 1] / q.sum(axis=2)
    return (q.sum(axis=(1, 2)) * (m[:, 1] - m[:, 0])).sum()


g = np.array([(psi_hat(base + 1e-6 * np.eye(8)[i]) - psi_hat(base - 1e-6 * np.eye(8)[i])) / 2e-6 for i in range(8)])
var = float(base @ g ** 2 - (base @ g) ** 2)
eq(var, 0.99954, "delta-method variance", 1e-4)
eq(psi_hat(base), 0.14, "psi", 1e-12)

print(f"OK: {checks} checks")
