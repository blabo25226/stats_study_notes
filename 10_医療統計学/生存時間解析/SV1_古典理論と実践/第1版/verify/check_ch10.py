"""SV1 第10章の本文と解答の数値・恒等式・反例を確かめる。不一致なら非0で終わる。"""
import itertools
import json
import math
import pathlib
from statistics import NormalDist

import numpy as np

Phi = NormalDist().cdf
Z025, Z10, Z20 = 1.9600, 1.2816, 0.8416
HERE = pathlib.Path(__file__).resolve().parent


def close(x, y, tol):
    assert abs(x - y) <= tol, (x, y)


def simpson(f, a, b, n=4000):
    x = np.linspace(a, b, n + 1)
    y = f(x)
    return (b - a) / n / 3 * (y[0] + y[-1] + 4 * y[1:-1:2].sum() + 2 * y[2:-1:2].sum())


def d_s(hr, zb=Z20, p=0.5):
    return (Z025 + zb) ** 2 / (p * (1 - p) * math.log(hr) ** 2)


def d_f(hr, zb=Z20, p=0.5):
    return (Z025 + zb) ** 2 * (hr * p + 1 - p) ** 2 / (p * (1 - p) * (hr - 1) ** 2)


# 例題10.1
close(Phi(0.3567 * math.sqrt(12.5) - Z025), 0.24, 5e-3)
close(Phi(0.3567 * math.sqrt(37.5) - Z025), 0.59, 5e-3)
close(math.log(0.7), -0.3567, 5e-5)
close(math.log(0.75), -0.2877, 5e-5)
close((Z025 + Z10) ** 2, 10.508, 1e-3)
close((Z025 + Z20) ** 2, 7.849, 1e-3)
close(d_s(0.7, Z10), 330.4, 0.1)
assert math.ceil(d_s(0.7, Z10)) == 331
assert math.ceil(d_s(0.75)) == 380
close(d_s(0.75), 379.3, 0.15)

# 表：2つの式
table = {0.5: (65.4, 70.7, 87.5, 94.6), 0.7: (246.8, 252.0, 330.4, 337.4),
         0.75: (379.4, 384.6, 507.8, 514.9), 0.8: (630.5, 635.8, 844.1, 851.2)}
for hr, v in table.items():
    got = (d_s(hr), d_f(hr), d_s(hr, Z10), d_f(hr, Z10))
    for g, w in zip(got, v):
        close(g, w, 0.11)
    print("table", hr, [f"{g:.2f}" for g in got], [math.ceil(g) for g in got])

# 命題：1:1 なら D_F >= D_S、2:1 では逆になりうる
for hr in np.r_[np.linspace(0.05, 0.99, 95), np.linspace(1.01, 20, 100)]:
    assert d_f(hr) >= d_s(hr)
close(d_f(0.5, p=2 / 3) / d_s(0.5, p=2 / 3), 0.854, 1e-3)

# 反例：打ち切りが群で違う（tau=3、群1だけに率1の脱落、生存時間 Exp(1)）
u = math.exp(-3)
a1 = lambda s: 0.5 * np.exp(-2 * s)
a0 = lambda s: 0.5 * np.exp(-s)
sig2 = simpson(lambda s: a1(s) * a0(s) / (a1(s) + a0(s)), 0, 3)
nu = simpson(lambda s: a1(s) + a0(s), 0, 3)
close(sig2, 0.5 * ((1 - u) - math.log(2 / (1 + u))), 1e-10)
close(nu, 0.5 * ((1 - u) + (1 - u * u) / 2), 1e-10)
close(sig2, 0.1528, 1e-4)
close(nu, 0.7245, 1e-4)
close(nu / 4, 0.1811, 1e-4)
close(sig2 / (nu / 4), 0.844, 1e-3)
close(nu / 4 / sig2, 1.185, 1e-3)
# その場合の検出力（nu/4 を使った式で80%のつもり）
eta = (Z025 + Z20) * math.sqrt(sig2 / (nu / 4))
close(Phi(eta - Z025), 0.730, 2e-3)


# 例題10.2（イベントの確率）
def p_event(lam, eta_, R, F):
    k = lam + eta_
    return lam / k * (1 - (math.exp(-k * F) - math.exp(-k * (F + R))) / (k * R))


P0 = p_event(0.06, 0.01, 24, 12)
P1 = p_event(0.042, 0.01, 24, 12)
close(P0, 0.6779, 1e-4)
close(P1, 0.5605, 1e-4)
close((P0 + P1) / 2, 0.6192, 1e-4)
assert math.ceil(331 / ((P0 + P1) / 2)) == 535
# 数値積分で公式を確かめる
for lam, P in ((0.06, P0), (0.042, P1)):
    q = simpson(lambda s: lam * np.exp(-(lam + 0.01) * s) * np.clip((36 - s) / 24, 0, 1), 0, 12) + \
        simpson(lambda s: lam * np.exp(-(lam + 0.01) * s) * np.clip((36 - s) / 24, 0, 1), 12, 36)
    close(q, P, 1e-8)
for v, w in ((0.84, 0.4317), (2.52, 0.0805), (0.624, 0.5358), (1.872, 0.1538), (0.72, 0.4868), (2.16, 0.1153)):
    close(math.exp(-v), w, 5e-5)
# 反例：全員が最初に登録（36か月追跡）
Q0 = 6 / 7 * (1 - math.exp(-2.52))
Q1 = 0.042 / 0.052 * (1 - math.exp(-1.872))
close(Q0, 0.788, 5e-4)
close(Q1, 0.683, 5e-4)
assert math.ceil(331 / ((Q0 + Q1) / 2)) == 450
# 反例：脱落が生存時間に従属（脱落が先に起きない）
M0 = p_event(0.06, 0.0, 24, 12)
M1 = p_event(0.042, 0.0, 24, 12)
close(M0, 0.742, 5e-4)
close(M1, 0.6194, 5e-4)

# 非比例ハザードの例（6か月遅れて効く）
S = lambda t: math.exp(-0.1 * t)
ratio = (S(6) - S(36)) / (1 - S(36))
close(S(6), 0.5488, 5e-5)
close(S(36), 0.0273, 5e-5)
close(ratio, 0.536, 1e-3)
close(1 / ratio ** 2, 3.48, 5e-3)

# 付表（e^x は 0.01〜1.00、常用対数は 0.1 刻み）だけで本文の値が出ること
E1 = 2.7183
interp = lambda lo, hi, w: lo + w * (hi - lo)
for got, x, shown in (
        (1 / 2.3164, 0.84, 0.4317), (1 / (E1 ** 2 * 1.6820), 2.52, 0.0805),
        (1 / interp(1.8589, 1.8776, 0.4), 0.624, 0.5358), (1 / (E1 * interp(2.3869, 2.4109, 0.2)), 1.872, 0.1538),
        (1 / 2.0544, 0.72, 0.4868), (1 / (E1 ** 2 * 1.1735), 2.16, 0.1153),
        (1 / interp(1.6487, 1.6653, 0.4), 0.504, 0.6041), (1 / (E1 * interp(1.6653, 1.6820, 0.2)), 1.512, 0.2205),
        (1 / 1.8221, 0.60, 0.5488), (1 / (E1 * 1.2214), 1.2, 0.3012), (1 / (E1 * 1.9739), 1.68, 0.1864),
        (1 / 1.6161, 0.48, 0.6188), (1 / (E1 ** 3 * 1.8221), 3.6, 0.0273), (1 / E1 ** 3, 3.0, 0.0498)):
    close(got, shown, 5.1e-5)
    close(got, math.exp(-x), 1e-4)
for got, shown in ((2.3026 * -0.1549, -0.3567), (2.3026 * (0.8751 - 1), -0.2876),
                   (2.3026 * -0.2218, -0.5107), (2.3026 * -0.0969, -0.2231)):
    close(got, shown, 5e-5)
close(0.64 + 0.01 * (1.9051 - 1.8965) / (1.9155 - 1.8965), 0.6445, 5e-5)
assert math.ceil(4 * 7.849 / 0.2876 ** 2) == 380 and math.ceil(4 * 7.849 / 0.5107 ** 2) == 121
assert math.ceil(120.4 / 0.2874) == 419

# 演習
close(math.log(0.6), -0.5108, 5e-5)
assert math.ceil(d_s(0.6)) == 121                                    # A1
close(d_s(0.6, p=2 / 3), 135.4, 0.1)
assert math.ceil(d_s(0.6, p=2 / 3)) == 136
e = 0.2877 * math.sqrt(200) / 2                                      # A2
close(e, 2.034, 1e-3)
close(Phi(0.07), 0.5279, 1e-4)
close(Phi(e - Z025) + Phi(-e - Z025), 0.529, 2e-3)
P = 1 - (math.exp(-0.6) - math.exp(-1.2)) / 0.6                      # A3
close(P, 0.5873, 1e-4)
assert math.ceil(200 / P) == 341
close(d_f(0.8), 635.8, 0.1)                                          # B1
assert math.ceil(d_f(0.8)) == 636 and math.ceil(d_s(0.8)) == 631
# B2
popt = (4 - math.sqrt(7)) / 3
close(popt, 0.4514, 1e-4)
N = lambda p: 1 / (p * (1 - p) * (p * 0.4 + (1 - p) * 0.6))
grid = np.linspace(0.01, 0.99, 98001)
close(grid[np.argmin(N(grid))], popt, 2e-5)
close(N(popt) / N(0.5), 0.9902, 5e-4)
# B3
k = 0.07
good = 5 / 7 * (1 - math.exp(-k * 24))
close(math.exp(-1.68), 0.1864, 5e-5)
close(good, 0.5812, 1e-4)
close((1 - math.exp(-1.2)) * math.exp(-0.48), 0.4324, 1e-4)
assert math.ceil(200 / good) == 345 and math.ceil(200 / 0.4324) == 463
# B4
r4 = (S(6) - S(36)) / (1 - S(36))
assert math.ceil(d_s(0.6)) == 121 and math.ceil(d_s(0.6) / r4 ** 2) == 419
close(d_s(0.6) / r4 ** 2, 418.6, 1.0)
# C1 の不等式 sigma^2 <= nu/4 と、tau=3 の値は上で確認
# C2：pi(eta) の単調性と超過分
power = lambda h: Phi(h - Z025) + Phi(-h - Z025)
hs = np.linspace(0, 8, 801)
assert all(power(x) < power(y) for x, y in zip(hs, hs[1:]))
close(Phi(-2 * Z025 - Z20), 0.0000009, 2e-7)
close(power(Z025 + Z20) - Phi(Z20), Phi(-2 * Z025 - Z20), 1e-9)

# 理論の確認：有限の n で V/n が sigma^2 に近いこと（順位のみ、乱数は固定）
rng = np.random.default_rng(10)
n = 400000
g = rng.integers(0, 2, n)
T = rng.standard_exponential(n)
C = np.where(g == 1, rng.standard_exponential(n), np.inf)
C = np.minimum(C, 3.0)
obs = np.minimum(T, C)
dlt = T <= C
o = np.argsort(obs)
g, dlt = g[o], dlt[o]
n1j = g.sum() - np.cumsum(g) + g
nj = n - np.arange(n)
share = n1j / nj
close(np.sum(dlt * share * (1 - share)) / n, sig2, 2e-3)

# 実験の結果（sim_ch10.py の出力）と本文の表
res = json.loads((HERE / "sim_ch10_result.json").read_text(encoding="utf-8"))
assert res["failures"] == []
got = {(r["design_hr"], r["setting"], r["true_hr"] == 1.0): r["reject"] for r in res["results"]}
body = {(0.8, "half"): (0.800, 0.049), (0.8, "most"): (0.800, 0.053), (0.5, "half"): (0.794, 0.051),
        (0.5, "most"): (0.797, 0.054), (0.3, "half"): (0.778, 0.052), (0.3, "most"): (0.786, 0.059)}
for (hr, s), (pw, size) in body.items():
    close(got[(hr, s, False)], pw, 6e-4)
    close(got[(hr, s, True)], size, 6e-4)
for hr, d, th in ((0.8, 631, 0.800), (0.5, 66, 0.804), (0.3, 22, 0.806)):
    h = -math.log(hr) * math.sqrt(d) / 2
    close(power(h), th, 6e-4)
    print("theory", hr, power(h))
print("check_ch10: OK")
