"""第6章の本文・解答の数値と恒等式の確認。不一致なら非0で終わる。"""
import itertools
from fractions import Fraction as F
from math import exp, log, sqrt

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.stats import norm


def close(a, b, tol=6e-4):
    assert abs(a - b) <= tol, (a, b)


def stats(data, w=lambda u, S: 1):
    """data: (時刻, イベント指示, 群)。U, V(超幾何), [U], 可予測型, 残差の和（重み1）を返す。"""
    U = V = Q = P = F(0)
    S, L = F(1), {}
    cum = F(0)
    for u in sorted({x for x, d, g in data if d}):
        Y = sum(x >= u for x, d, g in data)
        Y1 = sum(x >= u and g == 1 for x, d, g in data)
        d_ = sum(x == u and d for x, d, g in data)
        d1 = sum(x == u and d and g == 1 for x, d, g in data)
        x_ = d1 - F(Y1 * d_, Y)
        ww = w(u, S)
        U += ww * x_
        p = F(Y1, Y)
        if Y > 1:
            V += ww**2 * p * (1 - p) * F(Y - d_, Y - 1) * d_
        P += ww**2 * p * (1 - p) * d_
        Q += (ww * x_) ** 2
        S *= F(Y - d_, Y)
        cum += F(d_, Y)
        L[u] = cum
    resid = F(0)
    for x, d, g in data:
        if g == 1:
            resid += d - max([v for u, v in L.items() if u <= x], default=F(0))
    return U, V, Q, P, resid, L


# 6人の例 (eq:06-data)
D = [(2, 1, 0), (4, 0, 0), (5, 1, 0), (3, 1, 1), (7, 1, 1), (8, 0, 1)]
U, V, Q, P, R, L = stats(D)
assert U == F(-23, 30) == R and V == F(1, 4) + F(6, 25) + F(2, 9)
assert [L[u] for u in (2, 3, 5, 7)] == [F(1, 6), F(11, 30), F(7, 10), F(6, 5)]
close(float(V), 0.712); close(float(U) / sqrt(V), -0.91, 6e-3); close(float(Q), 0.854)

# 演習 A1
U, V, Q, P, R, L = stats([(1, 1, 1), (4, 1, 1), (6, 0, 1), (2, 1, 0), (3, 0, 0)])
assert (U, V, Q, R) == (F(-1, 10), F(49, 100), F(41, 100), F(-1, 10))
assert L[4] == F(19, 20) and L[2] == F(9, 20)

# 演習 A2
D2 = (1.96 + 1.282) ** 2 / (2 / 9 * 0.2877**2)
close(D2, 571.4, 0.05);assert int(np.ceil((norm.isf(.025) + norm.isf(.1)) ** 2 / (2 / 9 * log(.75) ** 2))) == 572

# 演習 A3、例題（2日のタイ）
day = lambda n1, n0, d1, d0: (d1 - F(n1 * (d1 + d0), n1 + n0),
                             F(n1 * n0 * (d1 + d0) * (n1 + n0 - d1 - d0), (n1 + n0) ** 2 * (n1 + n0 - 1)),
                             F(n1 * n0 * (d1 + d0), (n1 + n0) ** 2))
a, b = day(50, 50, 8, 12), day(42, 38, 3, 7)
assert a[0] == -2 and a[2] == 5 and b[0] == F(-9, 4)
close(float(a[1]), 4.040); close(-2 / sqrt(a[1]), -0.995); close(-2 / sqrt(5), -0.894)
close(float(b[1]), 2.210); close(float(a[1] + b[1]), 6.250, 1e-3); close(float(a[2] + b[2]), 7.494)
close(float(a[0] + b[0]) / sqrt(a[1] + b[1]), -1.70, 5e-3); close(float(a[0] + b[0]) / sqrt(a[2] + b[2]), -1.55, 5e-3)

# 2人の反例（T1<T0 と T0<T1 が確率1/2ずつ）
def two(first, weight):
    """first: 先に起こる群。weight(N1直前, N1直後, Y1直後) -> w"""
    total, N1, alive = F(0), 0, [1, 0]
    for g in (first, 1 - first):
        Y, Y1 = len(alive), alive.count(1)
        x = F(int(g == 1)) - F(Y1, Y)
        alive.remove(g)
        total += weight(N1, N1 + (g == 1), alive.count(1)) * x
        N1 += g == 1
    return total


E = lambda w: (two(1, w) + two(0, w)) / 2
assert E(lambda nb, na, y1: int(nb > 0)) == 0
assert E(lambda nb, na, y1: int(na > 0)) == F(1, 4)
assert E(lambda nb, na, y1: y1) == F(-1, 4)

# 定理6.4(c) E U = 0, Var U = E V：n=4（群1が2人）の全順位で厳密に確認（指数分布、打ち切りなし）
EU = EU2 = EV = F(0)
perms = list(itertools.permutations([1, 1, 0, 0]))
for order in perms:
    U, V, *_ = stats([(i + 1, 1, g) for i, g in enumerate(order)])
    EU += U; EU2 += U * U; EV += V
assert EU == 0 and EU2 == EV

# 反例6.8 の尖度
close(3 * (1 + 16) / 2 / (5 / 2) ** 2, 4.08, 1e-12)
# 反例6.17
close(2 * norm.sf(1.96 / sqrt(0.7)), 0.019, 5e-4)

# 例題6.1
v = quad(lambda s: .25 * exp(-1.5 * s), 0, 2)[0]
close(v, 0.1584, 1e-4); close(200 * v, 31.7, 0.05); close(sqrt(200 * v), 5.63, 0.01); close(1.96 * sqrt(200 * v), 11.0, 0.05)
v1 = quad(lambda s: .25 * exp(-3.5 * s), 0, 2)[0]; c01 = quad(lambda s: .25 * exp(-2.5 * s), 0, 2)[0]
close(v1, 0.0714, 1e-4); close(c01, 0.0993, 1e-4); close(c01 / sqrt(v * v1), 0.93, 5e-3)


def eff(w, th, dk, a, b, pts=()):
    q = lambda f: sum(quad(f, l, r)[0] for l, r in zip([a, *pts], [*pts, b]))
    return q(lambda t: w(t) * th(t) * dk(t)) ** 2 / q(lambda t: w(t) ** 2 * dk(t)) / q(lambda t: th(t) ** 2 * dk(t))


# 例題6.2
th = lambda t: float(t > 1)
dk = lambda t: .25 * exp(-t)
close(eff(lambda t: 1, th, dk, 0, 4, [1]), 0.356, 1e-3)
close(eff(lambda t: 1 - exp(-t), th, dk, 0, 4, [1]), 0.72, 5e-3)

# 演習 B2
q = 0.9
s00, s01, s11 = [quad(lambda u: .25 * (1 - u) ** k, 0, q)[0] for k in (0, 1, 2)]
close(s00, .225, 1e-9); close(s01, .12375, 1e-9); close(s11, .08325, 1e-9); close(s01 / sqrt(s00 * s11), .904)

# 演習 B3（比例オッズ）
for b_ in (0.01, 0.3):
    for s0 in (0.9, 0.4):
        S1 = lambda s: s / (s + exp(b_) * (1 - s))
        h = 1e-6
        ratio = (log(S1(s0 + h)) - log(S1(s0 - h))) / (log(s0 + h) - log(s0 - h))
        close(ratio, 1 / (1 - s0 * (1 - exp(-b_))), 1e-6)
po = lambda q: 3 * (q - q * q / 2) ** 2 / (q * (1 - (1 - q) ** 3))
close(po(.5), .964); close(po(1), .75, 1e-12)

# 演習 B4
G = lambda t: 1.0 if t < 1 else (4 - t) / 3
dk = lambda t: .25 * G(t) * 2 ** -t * log(2)
e = eff(lambda t: 1, th, dk, 0, 3, [1])
close(e, .357); close(1 / e, 2.8, 0.01)
close(quad(lambda t: (4 - t) / 3 * 2 ** -t * log(2), 1, 3)[0], .2780, 1e-4)

# 演習 C2（ゲーハン）
for c in (0, 0.7):
    for tau in (0.5, 3.0):
        y = lambda t: exp(-(1 + c) * t)
        got = eff(y, lambda t: 1, lambda t: .25 * y(t), 0, tau)
        r = exp(-(1 + c) * tau)
        close(got, .75 * (1 - r * r) ** 2 / ((1 - r) * (1 - r**3)), 1e-9)

# 表6.3：2つの近似と、SV1 の実験値（sim_ch05_result.json の値を転記）
import json, pathlib
sv1 = pathlib.Path(__file__).resolve().parents[3] / "SV1_古典理論と実践" / "第1版" / "verify" / "sim_ch05_result.json"
sim = json.loads(sv1.read_text(encoding="utf-8"))
Rc = sim["r_cross"]
lam = log(2)
S0 = lambda t: exp(-lam * t)
W = [lambda s: 1, lambda s: s, lambda s: 1 - s]
C = {"PH": (1, .7, .7), "late": (1, 1, .5), "early": (.5, .4, 1), "cross": (.75, .5, Rc)}
local = {"PH": (78.4, 72.0, 65.3), "late": (49.9, 17.1, 79.5), "early": (74.4, 93.5, 12.8), "cross": (18.4, 66.7, 17.7)}
fixed = {"PH": (75.2, 69.6, 62.4), "late": (37.5, 14.2, 67.9), "early": (44.9, 71.0, 7.1), "cross": (5.0, 28.3, 44.7)}
table = {"PH": (75.2, 69.4, 62.2), "late": (36.4, 14.0, 67.2), "early": (45.1, 70.7, 7.8), "cross": (5.2, 28.2, 44.0)}
effs = {"PH": (1, .86, .74), "late": (.37, .10, .74), "early": (.37, .65, .04)}
pw = lambda m: 100 * (norm.cdf(m - norm.isf(.025)) + norm.cdf(-m - norm.isf(.025)))
integ = lambda f: sum(quad(f, a, b)[0] for a, b in zip([0, .5, .75, 1], [.5, .75, 1, 4]))
maxdiff = 0
for k, (cut, h1, h2) in C.items():
    hr = lambda t: h1 if t < cut else h2
    S1 = lambda t: exp(-lam * (h1 * min(t, cut) + h2 * max(t - cut, 0)))
    for j, w in enumerate(W):
        k0 = lambda t: .25 * G(t) * S0(t) * lam
        th_ = lambda t: log(hr(t))
        m = sqrt(300) * integ(lambda t: w(S0(t)) * th_(t) * k0(t)) / sqrt(integ(lambda t: w(S0(t)) ** 2 * k0(t)))
        close(pw(m), local[k][j], 0.051)
        if k in effs:
            close(integ(lambda t: w(S0(t)) * th_(t) * k0(t)) ** 2
                  / integ(lambda t: w(S0(t)) ** 2 * k0(t)) / integ(lambda t: th_(t) ** 2 * k0(t)), effs[k][j], 6e-3)
        y1 = lambda t: .5 * G(t) * S1(t)
        y0 = lambda t: .5 * G(t) * S0(t)
        ww = lambda t: w((S0(t) + S1(t)) / 2)
        mu = integ(lambda t: ww(t) * y1(t) * y0(t) / (y1(t) + y0(t)) * lam * (hr(t) - 1))
        vf = integ(lambda t: ww(t) ** 2 * y1(t) * y0(t) / (y1(t) + y0(t)) ** 2 * lam * (hr(t) * y1(t) + y0(t)))
        m = sqrt(300) * mu / sqrt(vf)
        close(pw(m), fixed[k][j], 0.051)
        close(100 * sim["scenarios"][k]["reject"][j], table[k][j], 0.051)
        maxdiff = max(maxdiff, abs(pw(m) - 100 * sim["scenarios"][k]["reject"][j]))
close(maxdiff, 1.1, 0.05)

# 順位：比例・遅発・早期は局所近似と実験が一致、交差は不一致。固定した対立仮説の近似は4条件とも一致
rank = lambda v: list(np.argsort(v))
for k in C:
    assert (rank(local[k]) == rank(table[k])) == (k != "cross")
    assert rank(fixed[k]) == rank(table[k])

# 演習 C4(2)：1.96 では正規の両側確率が 0.05 未満。z_{0.025} を使う
assert 2 * norm.sf(1.96) < 0.05
close(2 * norm.sf(norm.isf(.025)), 0.05, 1e-12)

# 6.7節の数値実験の値は sim_ch06_result.json と一致する
r = json.loads((pathlib.Path(__file__).resolve().parent / "sim_ch06_result.json").read_text(encoding="utf-8"))
for got, want in ((r["A"]["theory"], (42.2, 71.3, 83.8)), (r["A"]["empirical"], (38.5, 66.8, 81.0)),
                  (r["A2"]["empirical"], (40.9, 69.3, 81.8)), (r["A"]["fixed_approx"], (38.1, 67.0, 81.1))):
    for a, b in zip(got, want):
        close(100 * a, b, 0.051)
assert max(abs(a - b) for a, b in zip(r["A"]["empirical"], r["A"]["fixed_approx"])) <= 0.005
B = r["B"]
# 表6.4のA'用の近似値（結果を見た後の計算。sim_ch06.fixed_A と同じ式を NG=4000, b=-0.125 で）
import sim_ch06
sim_ch06.NG, sim_ch06.BETA = 4000, -0.125
fixed2 = sim_ch06.fixed_A()
for a, b, p in zip(fixed2, (40.2, 69.2, 82.5), r["A2"]["empirical"]):
    close(100 * a, b, 0.051)
    assert abs(a - p) <= 2 * sqrt(p * (1 - p) / r["A2"]["R"]), (a, p)
    assert abs(a - p) <= 0.008, (a, p)
# 実験A'の差と MCSE の比（本文の「約4倍と約5倍」）
for j, (mcse, ratio) in ((1, (0.5, 3.7)), (2, (0.4, 4.6))):
    p = r["A2"]["empirical"][j]
    se = sqrt(p * (1 - p) / r["A2"]["R"])
    close(100 * se, mcse, 0.05)
    close((r["A2"]["theory"][j] - p) / se, ratio, 0.05)
close(B["var_ratio"], .993, 5e-4); close(B["V_ratio"], .998, 5e-4)
close(100 * B["rej_hyper"], 5.07, 5e-3); close(100 * B["rej_pred"], 1.88, 5e-3); close(100 * B["rej_pred_theory"], 1.91, 5e-3)

print("check_ch06: all assertions passed")
