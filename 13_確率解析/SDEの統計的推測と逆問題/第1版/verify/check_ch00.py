"""序章の式・反例・演習の数値を確かめる（乱数は固定した有限の例にだけ使う）。不一致なら非0で終わる。"""
import math
import sys

import numpy as np

failures = []


def check(name, cond):
    if not cond:
        failures.append(name)


def close(a, b, tol=1e-9):
    return np.allclose(a, b, rtol=tol, atol=tol)


rng = np.random.default_rng(1)

# 命題：ドリフトつきブラウン運動の最尤推定
n, d, mu, s = 7, 0.3, 0.8, 1.7
D = mu * d + math.sqrt(s * d) * rng.standard_normal(n)
T = n * d
mh = D.sum() / T
sh = ((D - mh * d) ** 2).sum() / (n * d)


def loglik(m, v):
    return -n / 2 * math.log(2 * math.pi * v * d) - ((D - m * d) ** 2).sum() / (2 * v * d)


for dm in (-0.05, 0.05):
    for dv in (-0.05, 0.05):
        check("mle max", loglik(mh, sh) > loglik(mh + dm, sh + dv))
h = 1e-5
check("score mu", abs((loglik(mh + h, sh) - loglik(mh - h, sh)) / (2 * h)) < 1e-6)
check("score s", abs((loglik(mh, sh + h) - loglik(mh, sh - h)) / (2 * h)) < 1e-6)
# 分解 (b)
Z = (D - mu * d) / math.sqrt(s * d)
check("muh decomposition", close(mh, mu + math.sqrt(s) * Z.mean() / math.sqrt(d)))
check("chi2 decomposition", close(n * sh / s, ((Z - Z.mean()) ** 2).sum()))
# (d) MSE の式（カイ二乗の平均と分散から）
for k in (2, 5, 40):
    e, v = s * (k - 1) / k, 2 * s ** 2 * (k - 1) / k ** 2
    check("mse", close(v + (e - s) ** 2, s ** 2 * (2 * k - 1) / k ** 2))
# (e) と定理：密度の比は端点だけで決まる（不揃いの間隔）
t = np.array([0, 0.1, 0.45, 0.5, 1.3])
dt = np.diff(t)
sig, m0, m1 = 1.3, 0.2, -0.7
dX = m0 * dt + sig * np.sqrt(dt) * rng.standard_normal(len(dt))
lr = (-((dX - m1 * dt) ** 2) + (dX - m0 * dt) ** 2) / (2 * sig ** 2 * dt)
c = (m1 - m0) / sig
W = (dX.sum() - m0 * t[-1]) / sig
check("likelihood ratio", close(lr.sum(), c * W - c * c * t[-1] / 2))
# E L^2 = exp(c^2 u)：ガウス・エルミート求積
x, w = np.polynomial.hermite_e.hermegauss(80)
w = w / w.sum()
u = t[-1]
check("E L^2", close((w * np.exp(2 * (c * math.sqrt(u) * x - c * c * u / 2))).sum(), math.exp(c * c * u), 1e-8))

# 回転OU：行列指数、遷移共分散、2πk/Δ の不定性、無理数比
I2 = np.eye(2)
J = np.array([[0.0, -1.0], [1.0, 0.0]])


def R(a):
    return np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])


def expm(A, terms=60):
    out, P = I2.copy(), I2.copy()
    for k in range(1, terms):
        P = P @ A / k
        out = out + P
    return out


nu, Delta, Dc = 1.9, 0.7, 0.5
check("expm", close(expm((-I2 + nu * J) * Delta), math.exp(-Delta) * R(nu * Delta)))
nu2 = nu + 2 * math.pi * 3 / Delta
check("aliasing", close(R(nu * Delta), R(nu2 * Delta)))
check("aliasing broken at Delta/sqrt2", not close(R(nu * Delta / math.sqrt(2)), R(nu2 * Delta / math.sqrt(2)), 1e-3))
q, qw = np.polynomial.legendre.leggauss(40)
uu = Delta * (q + 1) / 2
cov = sum(wi * Delta / 2 * 2 * Dc * expm((-I2 + nu * J) * ui) @ expm((-I2 + nu * J) * ui).T for ui, wi in zip(uu, qw))
check("transition cov", close(cov, Dc * (1 - math.exp(-2 * Delta)) * I2))
tau = 0.4
check("cross cov", close((expm((-I2 + nu * J) * tau) * Dc)[1, 0], Dc * math.exp(-tau) * math.sin(nu * tau)))


# 周辺分布の命題
def v(th, sg, tt):
    return sg ** 2 * (1 - math.exp(-2 * th * tt)) / (2 * th)


check("stationary pair", close(1 ** 2 / (2 * 1), 2 ** 2 / (2 * 4)))
th, sg, tt, x0 = 0.9, 1.4, 0.8, 2.0
m = x0 * math.exp(-th * tt)
th_r = -math.log(m / x0) / tt
check("(b) recover", close(th_r, th) and close(2 * th_r * v(th, sg, tt) / (1 - math.exp(-2 * th_r * tt)), sg ** 2))
th2 = 3.0
sg2 = math.sqrt(2 * th2 * v(th, sg, tt) / (1 - math.exp(-2 * th2 * tt)))
check("(c) one time same law", close(v(th2, sg2, tt), v(th, sg, tt)))
ths = np.linspace(0.01, 20, 2000)
r = (1 - np.exp(-2 * ths * 1.5)) / (1 - np.exp(-2 * ths * 0.5))
check("(c) ratio strictly decreasing", bool(np.all(np.diff(r) < 0)))

# 演習1
for dd, nn, T_, vm, vs in [(0.1, 40, 4, 0.25, 78 / 1600), (0.001, 4000, 4, 0.25, 7998 / 4000 ** 2),
                          (0.1, 4000, 400, 0.0025, 7998 / 4000 ** 2)]:
    check("A1", close(dd * nn, T_) and close(1 / T_, vm) and close(2 * (nn - 1) / nn ** 2, vs))
# 演習3(3)：同じ法則
tau2, s2, T_, cc = 0.5, 2.0, 3.0, 0.9
check("A3", close(tau2 * T_ ** 2 + s2 * T_, (tau2 + cc / T_) * T_ ** 2 + (s2 - cc) * T_))
# 演習5(iii) の微分
bx, xx = 1.3, 0.7
a = lambda b: 1 + b * xx ** 2 / (1 + xx ** 2)
check("A5", close((math.log(a(bx + h)) - math.log(a(bx - h))) / (2 * h), xx ** 2 / (1 + (1 + bx) * xx ** 2), 1e-7))

print("checks done, failures:", len(failures), failures)
sys.exit(1 if failures else 0)
