"""第7章の数値・恒等式・有限の反例の検算。不一致なら AssertionError で非0終了する。"""
from fractions import Fraction as F
from math import exp, log, e, sqrt

import numpy as np


def close(a, b, tol=1e-6):
    assert np.all(np.abs(np.asarray(a) - np.asarray(b)) <= tol), (a, b)


# ---------- 恒等式: U = grad l, I = -Hess l, スコアの打ち消し（時間依存共変量、2次元） ----------
rng = np.random.default_rng(1)
n = 30
T = rng.exponential(1.0, n)
D = rng.random(n) < 0.7
S = rng.uniform(0, 1, n)  # 治療開始時刻
W = rng.normal(size=n)


def Z(s):
    return np.column_stack([(S < s).astype(float), W])


def quantities(beta):
    ell, U, I = 0.0, np.zeros(2), np.zeros((2, 2))
    for i in np.where(D)[0]:
        z = Z(T[i])
        Y = T >= T[i]
        w = Y * np.exp(z @ beta)
        E = w @ z / w.sum()
        V = (z * w[:, None]).T @ z / w.sum() - np.outer(E, E)
        ell += beta @ z[i] - log(w.sum())
        U += z[i] - E
        I += V
        close((z - E).T @ w, 0, 1e-9)  # sum (Z-E) Y e^{beta Z} = 0
        assert np.linalg.eigvalsh(V).min() > -1e-12
    return ell, U, I


b = np.array([0.3, -0.5])
_, U, I = quantities(b)
h = 1e-5
for k in range(2):
    d = np.eye(2)[k] * h
    close((quantities(b + d)[0] - quantities(b - d)[0]) / (2 * h), U[k], 1e-5)
    close((quantities(b + d)[1] - quantities(b - d)[1]) / (2 * h), -I[k], 1e-5)

# ---------- 例（3人） ----------
U3 = (1 - F(2, 3)) + (1 - F(1, 2))
I3 = F(2, 9) + F(1, 4)
assert U3 == F(5, 6) and I3 == F(17, 36)

# ---------- 例題（8人） ----------
data = [(4, 1, 1), (9, 1, 1), (11, 0, 1), (15, 1, 1), (2, 1, 0), (5, 1, 0), (6, 0, 0), (12, 1, 0)]
th = F(1, 2)
rows, info, score = {}, F(0), F(0)
for t, d, z in sorted(data):
    if d:
        risk = [zz for tt, _, zz in data if tt >= t]
        Wt = sum(th ** zz for zz in risk)
        E = sum(th ** zz for zz in risk if zz) / Wt
        rows[t] = (Wt, E)
        info += E * (1 - E)
        score += z - E
assert score == 0
assert [rows[t][0] for t in (2, 4, 5, 9, 12)] == [6, 5, F(9, 2), F(5, 2), F(3, 2)]
assert [rows[t][1] for t in (2, 4, 5, 9, 12)] == [F(1, 3), F(2, 5), F(1, 3), F(3, 5), F(1, 3)]
assert info == F(86, 75)
ts = (2, 4, 5, 9, 12)
lam = sum(1 / rows[t][0] for t in ts)
a = sum(1 / rows[t][0] ** 2 for t in ts)
q = sum(rows[t][1] / rows[t][0] for t in ts)
assert lam == F(149, 90)
close([float(a), float(q), float(info)], [0.7216, 0.6719, 1.1467], 5e-5)
v0 = a + q * q / info
close([float(q * q / info), float(v0)], [0.3937, 1.1153], 2e-4)
close(sqrt(v0), 1.06, 5e-3)
dz = q - lam
v1 = F(1, 4) * (a + dz * dz / info)
close([float(lam / 2), float(dz), float(v1)], [0.828, -0.9837, 0.3914], 5e-4)
close(sqrt(v1), 0.63, 5e-3)

# ---------- 例（2群・指数分布） ----------
for t in (0.5, 1.0, 2.0):
    s = np.linspace(0, t, 20001)
    s0 = np.exp(-s)
    close(np.trapz(0.25 * s0, s), 0.25 * (1 - exp(-t)))
    close(np.trapz(1 / s0, s), exp(t) - 1)
    close(np.trapz(0.5 + 0 * s, s), t / 2)

# ---------- 独立増分をもたない ----------
Sig = 0.25 * (1 - exp(-2))
s_, t_ = 0.5, 1.5
cov = lambda x, y: exp(min(x, y)) - 1 + (x / 2) * (y / 2) / Sig
close(cov(s_, t_) - cov(s_, s_), s_ * (t_ - s_) / (4 * Sig))
assert cov(s_, t_) - cov(s_, s_) > 0

# ---------- 反例: 可予測性を外す ----------
for c in (0.5, 1.0, 2.0):
    s = np.linspace(0, c, 20001)
    ev = 1 - np.exp(-(c - s))
    close(np.trapz((1 - ev) * np.exp(-s), s), c * exp(-c))
# 有限標本で対数部分尤度が単調に増える
Ts = np.random.default_rng(2).exponential(1.0, 40)
Zs = (Ts <= 1.0).astype(float)
ll = [sum(bb * Zs[i] - log(np.sum((Ts >= Ts[i]) * np.exp(bb * Zs))) for i in range(40)) for bb in np.linspace(-3, 8, 60)]
assert np.all(np.diff(ll) > 0)

# ---------- 反例: 非確率でない極限（尺度混合の尖度） ----------
S1 = 0.25 * (1 - exp(-1))
S2 = 0.09 * (1 - exp(-1))
w1, w2 = 1 / S1, 1 / S2
kurt = 3 * ((w1 ** 2 + w2 ** 2) / 2) / ((w1 + w2) / 2) ** 2
assert kurt > 3.5

# ---------- ベクトルの平均値の定理の反例 ----------
u = np.linspace(0, 2 * np.pi, 100)
close(np.hypot(-np.sin(u), np.cos(u)), 1)
close([np.cos(2 * np.pi) - 1, np.sin(2 * np.pi)], [0, 0])

# ---------- 図: 凹関数の補題の点 ----------
X = lambda x: -1.1 * (x - 0.25) ** 2 + 0.1
close([X(-1), X(0), X(1)], [-1.619, 0.031, -0.519], 1e-3)
xs = np.linspace(1, 3.2, 50)
assert np.all(X(xs) <= X(0) + (X(1) - X(0)) * xs + 1e-9)

# ---------- 反例: 凹性を外す ----------
for m in (5, 50, 500):
    Xn = lambda x: -x ** 2 + (m ** 2 + 1) * max(0, 1 - abs(x - m))
    assert Xn(m) == 1 and Xn(2.0) == -4

# ---------- 一部の係数のスコア検定 = SV1 の式 ----------
g = np.array([0.1, 0.5, 0.9, 1.4])
Vj = np.array([0.25, 0.2, 0.16, 0.22])
I11, I12, I22 = Vj.sum(), (g * Vj).sum(), (g * g * Vj).sum()
close(I22 - I12 ** 2 / I11, (g ** 2 * Vj).sum() - (g * Vj).sum() ** 2 / Vj.sum())

# ---------- 演習 ----------
# A1
U_A = -F(1, 4) + 0 + 0
I_A = F(3, 16)
Zr = [0, 0, 1, 0]
assert F(sum(Zr), 4) == F(1, 4) and I_A == F(1, 4) * (1 - F(1, 4))
assert U_A / I_A == F(-4, 3)
# B1
a1, q1, S = e - 1, 0.5, 0.25 * (1 - 1 / e)
close([a1, S, q1 ** 2 / S, a1 + q1 ** 2 / S, (a1 + q1 ** 2 / S) / a1], [1.7183, 0.1580, 1.5820, 3.3003, 1.92], 5e-3)
# B2: 中心化しても不変（指数分布の設定の式で確かめる）
for c0 in (0.3, -1.2):
    t = 0.8
    Lam, qv = t, t / 2
    Lam_c, q_c = exp(0) * Lam, qv - c0 * Lam  # beta0=0
    for z in (0, 1, 2.5):
        close(q_c - (z - c0) * Lam_c, qv - z * Lam)
# B3
lamz = exp(0.5) * 0.40
var_log = (1.2 + (0.30 - 0.40) ** 2 / 0.15) / (400 * 0.40 ** 2)
se = sqrt(var_log)
lo, hi = lamz * exp(-1.96 * se), lamz * exp(1.96 * se)
close([lamz, var_log, se, 1.96 * se, lo, hi], [0.6595, 0.019792, 0.1407, 0.2757, 0.5006, 0.8688], 3e-4)
close([exp(-lamz), exp(-hi), exp(-lo)], [0.517, 0.419, 0.606], 4.9e-4)
assert round(exp(-0.869), 3) == 0.419 and round(exp(-0.501), 3) == 0.606  # 本文の丸めた端から
# C3: コックス <= 経験分布
for tau in (0.3, 1.0, 3.0, 8.0):
    for t in np.linspace(0.01, tau, 50):
        cox = exp(-2 * t) * (exp(t) - 1 + t * t / (1 - exp(-tau)))
        km = 2 * exp(-t) * (1 - exp(-t))
        assert cox <= km + 1e-12

# ---------- 2人の例（独立な和ではない） ----------
X = [(-F(1, 2), F(0)), (F(0), F(1, 2))]
m1 = sum(x for x, _ in X) / 2
m2 = sum(y for _, y in X) / 2
assert m1 == F(-1, 4) and m2 == F(1, 4)
assert sum(x * y for x, y in X) / 2 - m1 * m2 == F(1, 16)

# ---------- 治療の開始の例、効果がある例 ----------
g = np.linspace(0, 60, 600001)
for mu in (0.3, 1 / sqrt(2), 3.0):
    close(np.trapz((1 - np.exp(-mu * g)) * np.exp(-mu * g - g), g), mu / ((1 + mu) * (1 + 2 * mu)), 1e-6)
f = lambda mu: mu / ((1 + mu) * (1 + 2 * mu))
assert f(1 / sqrt(2)) > max(f(0.69), f(0.72))
ev = 2 * np.exp(-g) / (2 * np.exp(-g) + 1)
s0 = 0.5 * (2 * np.exp(-2 * g) + np.exp(-g))
close(ev * (1 - ev) * s0, np.exp(-2 * g) / (2 * np.exp(-g) + 1), 1e-12)
close(np.trapz(ev * (1 - ev) * s0, g), 0.5 - log(3) / 4, 1e-6)
close(0.5 - log(3) / 4, 0.225, 5e-4)

# 例題: 時間依存共変量 mu=1, tau=1, n=400
_x = np.linspace(0.0, 1.0, 200001)
_sig = np.trapz((1 - np.exp(-_x)) * np.exp(-_x) * np.exp(-_x), _x)
assert abs(_sig - ((1 - np.exp(-2)) / 2 - (1 - np.exp(-3)) / 3)) < 1e-9
assert abs(_sig - 0.1156) < 5e-4
assert abs(1 / np.sqrt(400 * _sig) - 0.147) < 5e-4
assert abs(1 / np.sqrt(400 * 0.25 * (1 - np.exp(-1))) - 0.126) < 5e-4


print("check_ch07: OK")
