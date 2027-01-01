"""SV1 第11章「RMSTと非比例ハザード下の要約指標」の検算。

本文・例題・演習の数値、有限の反例、恒等式を assert で確かめる。不一致なら非0で終わる。
証明の代わりではない。乱数は使わない（実験は sim_ch11.py。ここでは、結果のファイルと本文の表を照合する）。

使い方: python check_ch11.py
"""
import json
import pathlib
import re
from fractions import Fraction as Fr
from itertools import product
from math import exp, log, sqrt

from scipy.integrate import quad

NCHECK = 0
HERE = pathlib.Path(__file__).resolve().parent
TEX = (HERE.parent / "parts" / "ch11.tex").read_text(encoding="utf-8")


def ok(cond, msg):
    global NCHECK
    NCHECK += 1
    assert cond, msg


def near(a, b, tol, msg):
    ok(abs(a - b) <= tol, f"{msg}: {a} vs {b}")


def data(s):
    return [(Fr(x.strip("+")), 0 if "+" in x else 1) for x in s.split()]


def km_steps(d):
    """(時点, 直後の S, d, n) の列。同時刻はイベントが先"""
    s, out = Fr(1), []
    for t in sorted({x for x, e in d if e}):
        n = sum(1 for x, _ in d if x >= t)
        k = sum(1 for x, e in d if x == t and e)
        s *= 1 - Fr(k, n)
        out.append((t, s, k, n))
    return out


def area(d, a, b):
    """∫_a^b S^。定まらなければ None"""
    last = max(x for x, _ in d)
    st = km_steps(d)
    if b > last and (not st or st[-1][1] != 0):
        return None
    pts = [a] + [t for t, *_ in st if a < t < b] + [b]
    tot = Fr(0)
    for lo, hi in zip(pts, pts[1:]):
        s = Fr(1)
        for t, v, *_ in st:
            if t <= lo:
                s = v
        tot += s * (hi - lo)
    return tot


def rmst_var(d, tau):
    v = Fr(0)
    for t, _, k, n in km_steps(d):
        if t <= tau and n > k:
            v += area(d, t, tau) ** 2 * Fr(k, n * (n - k))
    return area(d, 0, tau), v


# ---- 12人の例題
g1, g0 = data("6 13+ 16 21+ 24 27+"), data("3 5 8+ 10 12 18")
m1, v1 = rmst_var(g1, 18)
m0, v0 = rmst_var(g0, 18)
ok(m1 == Fr(187, 12) and m0 == Fr(92, 9), "12人の面積")
for t, val in ((6, Fr(115, 12)), (16, Fr(5, 4))):
    ok(area(g1, t, 18) == val, "Psi1")
for t, val in ((3, 7.222), (5, 5.556), (10, 2.222), (12, 1.333)):
    near(float(area(g0, t, 18)), val, 5e-4, "Psi0")
near(float(v1), 3.19, 5e-3, "v1")
near(float(v0), 4.99, 5e-3, "v0")
d, se = float(m1 - m0), sqrt(v1 + v0)
near(d, 5.36, 5e-3, "差")
near(se, 2.86, 5e-3, "SE")
near(d - 1.96 * se, -0.25, 6e-3, "下限")
near(d + 1.96 * se, 10.97, 6e-3, "上限")
ratio = float(m1 / m0)
lse = sqrt(v1 / m1 ** 2 + v0 / m0 ** 2)
near(ratio, 1.524, 5e-4, "比")
near(float(v1 / m1 ** 2), 0.0131, 5e-5, "比の分散1")
near(float(v0 / m0 ** 2), 0.0478, 5e-5, "比の分散0")
near(lse, 0.247, 5e-4, "比のSE")
near(exp(log(ratio) - 1.96 * lse), 0.94, 5e-3, "比の下限")
near(exp(log(ratio) + 1.96 * lse), 2.47, 5e-3, "比の上限")
s1, s0 = km_steps(g1), km_steps(g0)
S = lambda st, t: ([Fr(1)] + [v for x, v, *_ in st if x <= t])[-1]
gw = lambda st, t: sum((Fr(k, n * (n - k)) for x, _, k, n in st if x <= t and n > k), Fr(0))
dm = S(s1, 12) - S(s0, 12)
sem = sqrt(S(s1, 12) ** 2 * gw(s1, 12) + S(s0, 12) ** 2 * gw(s0, 12))
near(float(dm), 0.611, 5e-4, "12か月の差")
near(sem, 0.245, 5e-4, "SE")
near(float(dm) / sem, 2.49, 5e-3, "Z")
ok(min(t for t, v, *_ in s1 if v <= Fr(1, 2)) == 24 and min(t for t, v, *_ in s0 if v <= Fr(1, 2)) == 10, "中央値")

# ---- 演習 A1
a = data("2 3+ 5 7 8+ 10")
m, v = rmst_var(a, 8)
ok(m == Fr(37, 6), "A1")
ok([area(a, t, 8) for t in (2, 5, 7)] == [Fr(25, 6), Fr(5, 3), Fr(5, 12)], "A1 Psi")
near(float(v), 0.839, 5e-4, "A1 v")
near(sqrt(v), 0.916, 5e-4, "A1 se")
# ---- A2
near(1 / 1.6487 - 1 / 2.7183, 0.239, 8e-4, "A2 S")
near(10 * (1 - 0.6065) - 5 * (1 - 0.3679), 0.774, 5e-4, "A2 RMST")
near(2.3026 * 0.3010 * 5, 3.47, 5e-3, "A2 median")


# ---- 擬似値と IPCW
def pseudo(d, tau):
    n = len(d)
    full = area(d, 0, tau)
    return [n * full - (n - 1) * area(d[:i] + d[i + 1:], 0, tau) for i in range(n)]


def Ghat_left(d, t):
    g = Fr(1)
    for s in sorted({x for x, e in d if not e and x < t}):
        y = sum(1 for x, _ in d if x >= s)
        ev = sum(1 for x, e in d if x == s and e)
        c = sum(1 for x, e in d if x == s and not e)
        g *= 1 - Fr(c, y - ev)
    return g


def ipcw(d, tau):
    w = []
    for x, e in d:
        xi = e or x >= tau
        w.append(Fr(int(bool(xi))) / Ghat_left(d, min(x, tau)) if xi else Fr(0))
    r = [min(x, tau) for x, _ in d]
    return sum(wi * ri for wi, ri in zip(w, r)) / len(d), sum(w) / len(d), w


d4 = data("1 2+ 3 4")
ok(area(d4, 0, 3) == Fr(5, 2), "例題 面積")
ok([area(d4[:i] + d4[i + 1:], 0, 3) for i in range(4)] == [3, Fr(7, 3), Fr(7, 3), Fr(7, 3)], "除いた面積")
ok(pseudo(d4, 3) == [1, 3, 3, 3], "例題 擬似値")
ok(ipcw(d4, 3)[2] == [1, 0, Fr(3, 2), Fr(3, 2)] and Ghat_left(d4, 3) == Fr(2, 3), "例題 重み")
d3 = data("2 4+ 6")
ok(area(d3, 0, 4) == Fr(10, 3) and pseudo(d3, 4) == [2, 4, 4] and ipcw(d3, 4)[2] == [1, 1, 1], "A3")
ok(area(data("1 2+"), 0, 3) is None and area(data("1 2+ 3"), 0, 3) is not None, "擬似値が作れない例")

# 恒等式（重み付き平均＝面積）を、4人・時刻 1..3・全打ち切りパターン・全ての τ で総当たり
count = 0
for times in product((1, 2, 3), repeat=4):
    for es in product((0, 1), repeat=4):
        dd = [(Fr(t), e) for t, e in zip(times, es)]
        for tau in (Fr(1, 2), Fr(1), Fr(3, 2), Fr(2), Fr(5, 2), Fr(3)):
            if tau > max(times):
                continue
            mean, one, _ = ipcw(dd, tau)
            ok(mean == area(dd, 0, tau) and one == 1, f"恒等式 {times} {es} {tau}")
            count += 1
# 打ち切りがなければ擬似値は min(T,tau)
for times in product((1, 2, 3), repeat=4):
    dd = [(Fr(t), 1) for t in times]
    ok(pseudo(dd, Fr(5, 2)) == [min(Fr(t), Fr(5, 2)) for t in times], "打ち切りなしの擬似値")

# ---- IPCW の反例（正確な有限の分布）
G = {1: Fr(1), 2: Fr(3, 4)}
Gz = {0: {1: Fr(1), 2: Fr(1)}, 1: {1: Fr(1), 2: Fr(1, 2)}}
cdist = {0: [(Fr(99), Fr(1))], 1: [(Fr(3, 2), Fr(1, 2)), (Fr(99), Fr(1, 2))]}


def expect(z, weights):
    tot = Fr(0)
    for t in (1, 2):
        for c, p in cdist[z]:
            if c >= min(t, 2):
                tot += Fr(1, 2) * p * t / weights[t]
    return tot


ok(expect(0, G) == Fr(11, 6) and expect(1, G) == Fr(7, 6), "反例の値")
ok(expect(0, Gz[0]) == Fr(3, 2) == expect(1, Gz[1]), "正しい重み")
ok(sum(Fr(1, 2) * sum(p for c, p in cdist[z] if c >= 2) for z in (0, 1)) == G[2], "周辺の G")
ok(Gz[1][2] / G[2] == Fr(2, 3) and Gz[0][2] / G[2] == Fr(4, 3), "B2 の比")

# ---- ch09 の交差の例
S0 = lambda t: exp(-t)
S1 = lambda t: exp(-0.5 * t) if t <= 1 else exp(1.5 - 2 * t)
dmu = lambda tau: quad(lambda t: S1(t) - S0(t), 0, tau, points=[1] if tau > 1 else None)[0]
for tau, ds, dm_ in ((1, 0.239, 0.155), (2, -0.053, 0.184), (4, -0.017, 0.108)):
    near(S1(tau) - S0(tau), ds, 5e-4, f"S 差 {tau}")
    near(dmu(tau), dm_, 5e-4, f"Δμ {tau}")
ok(S1(1.4) > S0(1.4) and S1(1.6) < S0(1.6), "1.5 で交差")
near(1 - 1.5 * 0.6065, 0.0902, 5e-5, "Δμ(∞)")
near(dmu(40), 1 - 1.5 * exp(-0.5), 1e-8, "Δμ(∞) の積分")
ok(min(dmu(k / 20) for k in range(1, 400)) > 0, "常に正")

# ---- 反例：群1の後のハザードが 4 なら Δμ は負になる
S1b = lambda t: exp(-0.5 * t) if t <= 1 else exp(3.5 - 4 * t)
near(quad(lambda t: S1b(t) - S0(t), 0, 4, points=[1])[0], -0.043, 5e-4, "反例 Δμ(4)")
near(2 * (1 - 0.6065) + 0.6065 / 4 - (1 - 0.0183), -0.043, 5e-4, "反例の手計算")


# ---- コックスの極限（式 9.3）：共通の打ち切りと群別の打ち切り
def cox_limit(G0, G1, cuts):
    def h(b):
        def f(t):
            a, c = 0.5 * G1(t) * S1(t), 0.5 * G0(t) * S0(t)
            return a * (0.5 if t <= 1 else 2.0) + c - (a * (0.5 if t <= 1 else 2.0) + c) * a * exp(b) / (a * exp(b) + c) - c
        return sum(quad(f, x, y, limit=200)[0] for x, y in zip(cuts, cuts[1:]))
    lo, hi = -3.0, 3.0
    for _ in range(50):
        m = (lo + hi) / 2
        lo, hi = (m, hi) if h(m) > 0 else (lo, m)
    return exp(lo)


one_ = lambda t: 1.0
near(cox_limit(one_, one_, [0, 1]), 0.50, 5e-4, "HR tau=1")
near(cox_limit(one_, one_, [0, 1, 40]), 0.951, 5e-4, "HR 打ち切りなし")
near(cox_limit(lambda t: 1.0 if t <= 0.001 else 0.01, one_, [0, 0.001, 1, 10]), 1.018, 5e-4, "HR 群別の打ち切り")

# ---- 命題11.2の後：w が単調でない例（λ0 は [0,1] で 10、その後 0、λ1=0、τ=10）
near((1 - exp(-10)) / 10 + 9 * exp(-10), 0.10, 5e-3, "w(0)")
near(exp(10) * 9 * exp(-10), 9, 1e-9, "w(1)")


# ---- 重み付き積分の表示（ch09 の例と指数分布）
def weight_side(S1_, S0_, l1, l0, tau, pts):
    inner = lambda s: quad(S0_, s, tau, points=[p for p in pts if s < p < tau] or None)[0]
    f = lambda s: S1_(s) / S0_(s) * inner(s) * (l1(s) - l0(s))
    cuts = [0] + [p for p in pts if p < tau] + [tau]
    return -sum(quad(f, a_, b_)[0] for a_, b_ in zip(cuts, cuts[1:]))


for tau in (0.7, 2.0, 4.0):
    near(weight_side(S1, S0, lambda s: 0.5 if s <= 1 else 2.0, lambda s: 1.0, tau, [1]), dmu(tau), 1e-8, "重み付き表示")
near(5 * (1 - 0.3679), 3.16, 5e-3, "具体例 μ0")
near(10 * (1 - 0.6065), 3.93, 6e-3, "具体例 μ1")

# ---- 二重積分の書き換え（跳びと連続部分のある v）
v_ = lambda t: 0.3 * t + (0.5 if t >= 1 else 0) + (0.7 if t >= 1.6 else 0)
Sf = lambda t: exp(-0.6 * t)
Psi = lambda s: quad(Sf, s, 2.5)[0]
lhs = 2 * sum(quad(lambda s: Sf(s) * v_(s) * Psi(s), a_, b_)[0] for a_, b_ in ((0, 1), (1, 1.6), (1.6, 2.5)))
rhs = 0.3 * quad(lambda u: Psi(u) ** 2, 0, 2.5)[0] + 0.5 * Psi(1) ** 2 + 0.7 * Psi(1.6) ** 2
near(lhs, rhs, 1e-8, "二重積分")


# ---- 有限個の時点：微分と C1
def mu_disc(lams, us, tau):
    tot, s, prev = 0.0, 1.0, 0.0
    for u, l in zip(us, lams):
        if u >= tau:
            break
        tot += s * (u - prev)
        s *= 1 - l
        prev = u
    return tot + s * (tau - prev)


us, lam = [1, 2, 3.5], [0.2, 0.4, 0.3]
for j in range(3):
    h = 1e-6
    up, dn = lam.copy(), lam.copy()
    up[j] += h
    dn[j] -= h
    psi_j = mu_disc(lam, us, 5) - mu_disc(lam, us, us[j])
    near((mu_disc(up, us, 5) - mu_disc(dn, us, 5)) / (2 * h), -psi_j / (1 - lam[j]), 1e-6, "微分")
c = {1: Fr(1), 2: Fr(2)}
ps = {2: {1: Fr(1, 2), 2: Fr(0)}, 3: {1: Fr(3, 4), 2: Fr(1, 4)}}
cov = lambda a_, b_: sum(ps[a_][u] * ps[b_][u] * c[u] for u in (1, 2))
ok((cov(2, 2), cov(3, 3), cov(2, 3)) == (Fr(1, 4), Fr(11, 16), Fr(3, 8)), "C1")
near(float(cov(2, 3)) / sqrt(cov(2, 2) * cov(3, 3)), 3 / sqrt(11), 1e-12, "相関")
near(3 / sqrt(11), 0.905, 5e-4, "相関の値")

# ---- B1
for x in (0.01, 0.3, 1, 3, 20):
    for r in (0.05, 0.4, 0.95):
        q = (1 - exp(-r * x)) / (r * (1 - exp(-x)))
        ok(1 < q < 1 / r, "B1")

# ---- 第5章の四つの対立仮説の真の値と B3
L = log(2)


def surv1(t, cut, h1, h2):
    return exp(-L * (h1 * min(t, cut) + h2 * max(t - cut, 0)))


from scipy.optimize import brentq

sc = {"PH": (1, .7, .7), "late": (1, 1, .5), "early": (.5, .4, 1), "cross": (.75, .5, 1.568464688959525)}
want = {"PH": (.071, .318, .116, .129, .429), "late": (0, .180, 0, .104, 0),
        "early": (.113, .238, .116, .058, .300), "cross": (.108, .046, .088, -.052, .148)}
for k, p in sc.items():
    diff = lambda t: surv1(t, *p) - exp(-L * t)
    vals = [quad(diff, 0, tau, points=[p[0]] if p[0] < tau else None)[0] for tau in (1, 3)]
    vals += [diff(1), diff(2), brentq(lambda t: surv1(t, *p) - .5, .01, 20) - 1]
    for got, w in zip(vals, want[k]):
        near(got, w, 5e-4, f"真値 {k}")
near(1 / (8 * 0.6931), 0.180, 5e-4, "B3")
near(sqrt(2) / 4, 0.3536, 5e-5, "B3 S1(2)")

# ---- 実験の結果と本文の表
res = json.loads((HERE / "sim_ch11_result.json").read_text(encoding="utf-8"))
old = json.loads((HERE / "sim_ch05_result.json").read_text(encoding="utf-8"))["scenarios"]
rows = {"帰無a": "null_a", "帰無b": "null_b", "比例": "PH", "遅発": "late", "早期": "early", "交差": "cross"}
tab = TEX[TEX.index(r"\label{tab:11-sim}"):]
tab = tab[:tab.index(r"\end{tabular}")]
for name, k in rows.items():
    line = next(x for x in tab.splitlines() if x.startswith(name + " &"))
    got = [float(x) for x in re.findall(r"\$([0-9.]+)\$", line)]
    r = res["scenarios"][k]
    exp_ = [old[k]["reject"][0], r["rmst_reject"][0], r["rmst_reject"][2], r["rmst_reject"][4],
            r["max_reject"], *r["milestone_reject"]]
    ok(len(got) == 7, f"表の列数 {name}")
    for g, e in zip(got, exp_):
        near(g, 100 * e, 0.051, f"表 {name}")
near(res["asymptotic_max"], 0.089, 5e-4, "漸近理論の値")

print(f"OK: {NCHECK} 件（恒等式の総当たり {count} 件を含む）")
