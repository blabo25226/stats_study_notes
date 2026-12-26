"""第8章の本文と解答の数値、恒等式、有限の反例を確かめる。失敗すれば非0で終わる。"""
import math

import numpy as np
from scipy.linalg import expm, solve_continuous_lyapunov

J = np.array([[0.0, -1.0], [1.0, 0.0]])
E = np.eye(2)


def close(x, y, tol=1e-9):
    assert np.allclose(x, y, atol=tol, rtol=0), (x, y)


def lyap(A, a):
    return solve_continuous_lyapunov(A, -a)


# 例題8 異方的な雑音
A = -E + J
a = np.diag([2.0, 0.2])
S = lyap(A, a)
close(S, [[0.775, 0.225], [0.225, 0.325]])
M = J @ S + S @ J.T
close(M, [[-0.45, 0.45], [0.45, 0.45]])
for kap in (-7.0, -6.0, -2.0, 0.3, 2 * math.pi):
    close(np.linalg.det(a - kap * M), 0.4 - 0.81 * kap - 0.405 * kap**2)
assert abs(0.405 * 36 - 14.58) < 1e-9 and abs(0.81 * 6 + 0.4 - 5.26) < 1e-9
for k in range(-200, 201):
    ak = A + 2 * math.pi * k * J
    ad = -(ak @ S + S @ ak.T)
    close(expm(ak), expm(A), 1e-6)
    assert (np.linalg.eigvalsh(ad).min() >= -1e-12) == (k == 0)
kap = -2 * math.pi / 3  # Delta=3, k=-1
ad = a - kap * M
assert abs(np.linalg.det(ad) - 0.32) < 0.005 and np.linalg.eigvalsh(ad).min() > 0
close(expm(3 * (A + kap * J)), expm(3 * A))
assert abs(math.sin(1)) > 0.1 and abs(math.sin(3)) > 0.1

# 共鳴 nu*Delta=2 pi
D, Dt = 0.7, 1.3
for h in (0.3, 0.01):
    P = np.diag([1.0, 1.0 + h])
    AP = -E + 2 * math.pi / Dt * P @ J @ np.linalg.inv(P)
    close(expm(AP * Dt), math.exp(-Dt) * E)
    ad = -(AP * D + D * AP.T)
    w = 2 * math.pi * D / Dt * ((1 + h) - 1 / (1 + h))
    close(np.linalg.eigvalsh(ad), [2 * D - w, 2 * D + w])
assert np.linalg.eigvalsh(ad).min() > 0

# 回転OUの1区間の情報量
for nu, Dt in ((0.7, 0.5), (2.0, 1.0)):
    h = 1e-5
    F = lambda v: expm((-E + v * J) * Dt)
    dF = (F(nu + h) - F(nu - h)) / (2 * h)
    var = D * (1 - math.exp(-2 * Dt))
    info = np.trace(dF @ (D * E) @ dF.T) / var
    close(info, 2 * Dt**2 / (math.exp(2 * Dt) - 1), 1e-6)

# 雑音つきOU: 情報行列の階数 3、零方向 (0, kappa, -sigma, 0)
def Sig(p, n):
    th, ka, sg, om = p
    i = np.arange(n + 1)
    lag = np.abs(i[:, None] - i[None, :])
    return ka**2 * sg**2 / (2 * th) * np.exp(-th * 0.5 * lag) + om**2 * np.eye(n + 1)


p0 = np.array([1.1, 2.0, 0.8, 0.5])
for n in (2, 6):
    dS = [(Sig(p0 + 1e-6 * e, n) - Sig(p0 - 1e-6 * e, n)) / 2e-6 for e in np.eye(4)]
    Si = np.linalg.inv(Sig(p0, n))
    info = np.array([[0.5 * np.trace(Si @ x @ Si @ y) for y in dS] for x in dS])
    ev, V = np.linalg.eigh(info)
    assert ev[0] < 1e-7 * ev[-1] and ev[1] > 1e-5 * ev[-1], ev
    v = np.array([0, p0[1], -p0[2], 0])
    close(info @ v, 0, 1e-6)
# 2点では同じ法則の族がある（B1）
for r in (0.4, 0.5, 0.9):
    s2, w2 = 1 / r, 3 - 1 / r
    assert w2 > 0
    close([s2 + w2, s2 * r], [3, 1])
s2 = 2.0
close([s2 + 1, s2 * 0.5, s2 * 0.25], [3, 1, 0.5])
assert abs(2 * math.sqrt(0.6931) - 1.665) < 5e-4
close(math.sqrt(4 * math.log(2)), 2 * math.sqrt(math.log(2)))

# 区間平均の自己共分散の比（表8の区間平均の行）
th, sg, d = 0.9, 1.2, 0.4
x = th * d
v = sg**2 / (2 * th)
g1 = v * (1 - math.exp(-x))**2 / x**2
g2 = g1 * math.exp(-x)
close(g2 / g1, math.exp(-th * d))

# 3時点の例
V, C1, C2 = 5.0, 3.5, 2.75
rho = (C1 - C2) / (V - C1)
vv = (V - C1) / (1 - rho)
close([rho, vv, V - vv], [0.5, 3.0, 2.0])
close(V - vv + vv * rho**2, C2)

# 到達時刻：ラプラス変換の傾きと切片
for a_, b_ in ((1.3, 0.7), (2.0, -0.4), (0.5, 0.0)):
    f = lambda s: -(a_ * b_ - a_ * math.sqrt(b_**2 + 2 * s))
    for s in (0.5, 2.0):
        fp = (f(s + 1e-6) - f(s - 1e-6)) / 2e-6
        close(1 / fp**2, b_**2 / a_**2 + 2 * s / a_**2, 1e-5)
close([math.sqrt(2 / 0.5), math.sqrt(2 / 0.5) * 2], [2, 4])

# テレグラフ：3つの階乗モーメントから復元
rng = np.random.default_rng(1)
for al, be, rh in [(1, 2, 10)] + [tuple(rng.uniform(0.05, 20, 3)) for _ in range(200)]:
    c = al + be
    r1, r2, r3 = (rh * (al + j - 1) / (c + j - 1) for j in (1, 2, 3))
    den = r1 - 2 * r2 + r3
    close(den / (-2 * rh * be / (c * (c + 1) * (c + 2))), 1, 1e-6)
    chat = 2 * (r2 - r3) / den
    rhat = r2 * (chat + 1) - r1 * chat
    close([chat / c, rhat / rh, r1 * chat / rhat / al], [1, 1, 1], 1e-6)
close([6 / (18 / 6 - 1), 18 / 6 - 1], [3, 2])

# B2: m=theta^3-3theta
m = lambda t: t**3 - 3 * t
for t in (-2.0, 0.3, 1.0, 5.0):
    close((t - 1)**2 * (t + 2), m(t) + 2)
h = 0.05
assert m(1 - h) < m(1 + h) < m(1 - 2 * h)
for c, k in ((3.0, 1), (-3.0, 1), (0.5, 3), (2.0, 2), (-2.0, 2)):
    roots = np.roots([1, 0, -3, -c])
    real = {round(z.real, 4) for z in roots if abs(z.imag) < 1e-4}
    assert len(real) == k, (c, roots)

# B3: 間隔 1 と 3/2
nu = 0.3
for j in (-2, 1, 3):
    for dt in (1.0, 1.5):
        close(expm((-E + (nu + 4 * math.pi * j) * J) * dt), expm((-E + nu * J) * dt), 1e-8)
assert not np.allclose(expm((-E + (nu + 2 * math.pi) * J) * 1.5), expm((-E + nu * J) * 1.5))

# C2: 比の単調性
t1, t2 = 0.4, 1.7
psi = np.exp(np.linspace(-6, 3, 400))
g = np.expm1(-psi * t2) / np.expm1(-psi * t1)
assert np.all(np.diff(g) < 0) and abs(g[0] - t2 / t1) < 0.01

# KL: N(theta^3,1) は theta^6/2
x = np.linspace(-12, 12, 200001)
t = 0.8
p = lambda mu: np.exp(-(x - mu)**2 / 2) / math.sqrt(2 * math.pi)
close(np.sum(p(0) * (-(x**2) + (x - t**3)**2) / 2) * (x[1] - x[0]), t**6 / 2, 1e-8)
# 2時点の法則が同じ2組、3時点目で区別
for t2_, v_, rho_, c2_ in ((2, 3, 0.5, 2.75), (3, 2, 0.25, 3.125)):
    close([t2_ + v_, t2_ + v_ * rho_, t2_ + v_ * rho_**2], [5, 3.5, c2_])
# 到達時刻の同じ法則の2組と、b の符号を変えた密度の比が定数
for S_, mu_, sg_ in ((1, 0.5, 0.5), (4, 2, 2)):
    close([S_ / sg_, mu_ / sg_], [2, 1])
dens = lambda t, a_, b_: a_ / math.sqrt(2 * math.pi * t**3) * math.exp(-(a_ - b_ * t)**2 / (2 * t))
for t in (0.3, 1.0, 4.0):
    close(dens(t, 2, -1) / dens(t, 2, 1), math.exp(-4))
# テレグラフの例題
close([2 * (5 - 6) / (10 / 3 - 10 + 6), 5 * 4 - 10 / 3 * 3], [3, 10])

# (H3)の例: Σが特異なら遷移行列が違っても定常過程の自己共分散は同じ
_A, _B, _S = np.diag([-1.0, -2.0]), np.diag([-1.0, -3.0]), np.diag([0.5, 0.0])
close(_A @ _S + _S @ _A.T + np.diag([1.0, 0.0]), np.zeros((2, 2)))
close(_B @ _S + _S @ _B.T + np.diag([1.0, 0.0]), np.zeros((2, 2)))
for u in (0.3, 1.0, 2.7):
    close(expm(_A * u) @ _S, expm(_B * u) @ _S)

# 表8.2の下: mu 未知の1時点は、任意の theta に同じ平均と分散の (mu, sigma^2) がある
_x0, _t, _m, _v = 2.0, 0.7, 0.4, 0.9
for th in (0.2, 1.0, 5.0):
    e = math.exp(-th * _t)
    mu = (_m - _x0 * e) / (1 - e)
    s2 = 2 * th * _v / (1 - math.exp(-2 * th * _t))
    close([mu + (_x0 - mu) * e, s2 * (1 - e * e) / (2 * th)], [_m, _v])

# 2状態の切替: (l1,l2,h1,h2)=(1,1,1,3) と同じ生存関数をもつ別の母数
def _surv(l1, l2, h1, h2, t):
    M = np.array([[-l1 - h1, l1], [l2, -l2 - h2]])
    pi = np.array([l2, l1]) / (l1 + l2)
    return pi @ expm(M * t) @ np.ones(2)

_l1, _l2, _h1, _h2 = 1.0, 1.0, 1.0, 3.0
_s = _l1 + _l2 + _h1 + _h2
_p = _l1 * _h2 + _l2 * _h1 + _h1 * _h2
_hb = (_l2 * _h1 + _l1 * _h2) / (_l1 + _l2)
for g1 in (0.8, 1.2):
    g2 = (_p - _hb * (_s - g1)) / (g1 - _hb)
    cc = _s - g1 - g2
    w = (_hb - g2) / (g1 - g2)
    assert g2 > 0 and cc > 0 and 0 < w < 1
    for t in (0.1, 1.0, 4.0):
        close(_surv(cc * (1 - w), cc * w, g1, g2, t), _surv(_l1, _l2, _h1, _h2, t), 1e-10)

print("check_ch08: OK")
