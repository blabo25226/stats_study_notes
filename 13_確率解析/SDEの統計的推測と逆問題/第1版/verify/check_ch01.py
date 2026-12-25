"""第1章の本文と解答の数値・恒等式・有限の反例を確かめる。不一致なら非0で終わる。"""
import math

import numpy as np
from scipy import integrate
from scipy.stats import norm

FAIL = []


def check(name, cond):
    if not cond:
        FAIL.append(name)
        print("NG", name)


def close(name, a, b, tol):
    check(f"{name}: {a} vs {b}", abs(a - b) <= tol)


# ---- 離散の密度比（節の導入）: 同じ sigma では正規化定数が打ち消し合う
x, y, b, s, d = 0.3, 0.71, -0.9, 1.4, 0.01
lr = norm.logpdf(y, x + b * d, s * math.sqrt(d)) - norm.logpdf(y, x, s * math.sqrt(d))
close("euler ratio", lr, b * (y - x) / s**2 - b**2 * d / (2 * s**2), 1e-12)


# ---- 例題1.1: OU の2組の数値
def ou_mle(sig, T, x0, xT, S):
    return (sig**2 * T + x0**2 - xT**2) / (2 * S)


close("reidai1 a", ou_mle(1, 10, 0.5, -0.3, 4.2), 10.16 / 8.4, 1e-12)
close("reidai1 a value", ou_mle(1, 10, 0.5, -0.3, 4.2), 1.2095, 5e-5)
close("reidai1 a se", 1 / math.sqrt(4.2), 0.488, 5e-4)
close("reidai1 b", ou_mle(1, 2, 0, 1.8, 1.5), -1.24 / 3, 1e-12)
close("reidai1 b value", ou_mle(1, 2, 0, 1.8, 1.5), -0.4133, 5e-5)
# 図の放物線
for sig, T, x0, xT, S, c1, c2 in [(1, 10, 0.5, -0.3, 4.2, 5.08, 2.1), (1, 2, 0, 1.8, 1.5, -0.62, 0.75)]:
    I = (xT**2 - x0**2 - sig**2 * T) / 2
    close("parabola c1", -I / sig**2, c1, 1e-12)
    close("parabola c2", S / (2 * sig**2), c2, 1e-12)


# ---- 定常な初期分布の尤度方程式の正の根（演習 B1 と反例）
def stat_mle(sig, T, x0, xT, S):
    # -(S/sig^2) th^2 - (J/sig^2) th + 1/2 = 0, J = (xT^2 + x0^2 - sig^2 T)/2
    J = (xT**2 + x0**2 - sig**2 * T) / 2
    return (-J + math.sqrt(J**2 + 2 * sig**2 * S)) / (2 * S)


def stat_loglik(th, sig, T, x0, xT, S):
    I = (xT**2 - x0**2 - sig**2 * T) / 2
    return -th * I / sig**2 - th**2 * S / (2 * sig**2) + 0.5 * math.log(th) - th * x0**2 / sig**2


args = (1.0, 2.0, 0.0, 1.8, 1.5)
r = stat_mle(*args)
check("stationary mle positive", r > 0)
for dlt in (-1e-4, 1e-4):
    check("stationary mle max", stat_loglik(r + dlt, *args) < stat_loglik(r, *args))
close("stationary example", r, (-0.62 + math.sqrt(0.62**2 + 3)) / 3, 1e-12)
close("stationary example value", r, 0.4066, 5e-5)

# ---- OU の偏りと分散の厳密値（定常初期分布）
SIG, TH0 = 0.7, 1.0


def F(th, u, T, th0=TH0):
    g = np.sqrt(th**2 + 2 * u * SIG**2)
    v = SIG**2 * (-np.expm1(-2 * g * T)) / (2 * g)
    c = (th - g) / (2 * SIG**2)
    s0 = SIG**2 / (2 * th0)
    q = 1 + 2 * c * v
    k = c * (1 - np.exp(-2 * g * T) / q)
    # exp(c sig^2 T) は大きな T で下にあふれないよう対数で合わせる
    return np.exp(c * SIG**2 * T - 0.5 * np.log(q) - 0.5 * np.log(1 - 2 * k * s0))


def dF(th, u, T):  # 複素ステップ微分
    return np.imag(F(th + 1e-30j, u, T)) / 1e-30


def d2F(th, u, T, e=1e-4):
    return (dF(th + e, u, T) - dF(th - e, u, T)) / (2 * e)


def duF(th, u, T):
    return np.imag(F(th, u + 1e-30j, T)) / 1e-30


def quad_log(f):
    val, _ = integrate.quad(lambda w: f(math.exp(w)) * math.exp(w), -25, 25, limit=400)
    return val


def bias_var(T):
    bias = SIG**2 * quad_log(lambda u: dF(TH0, u, T))
    m2 = SIG**4 * quad_log(lambda u: u * (d2F(TH0, u, T) - duF(TH0, u, T) / SIG**2))
    return bias, m2 - bias**2


# F(th0, u) の確認: モンテカルロでなく、u が小さいときの E S = sig^2 T/(2 th)
for T in (5.0, 20.0):
    close("E S", -duF(TH0, 1e-12, T), SIG**2 * T / (2 * TH0), 1e-6 * T)
table = {20: (0.0975, 1.193), 100: (0.0199, 1.040), 500: (0.0040, 1.008)}
for T, (b_, v_) in table.items():
    bias, var = bias_var(T)
    ratio = T * var / (2 * TH0)
    print(f"T={T}: bias={bias:.5f}  T*Var/(2theta)={ratio:.4f}  T*bias={T * bias:.4f}")
    close("exact bias", bias, b_, 5e-5)
    close("exact var", ratio, v_, 5e-4)
bias, _ = bias_var(2000)
close("T*bias -> 2", 2000 * bias, 2.0, 0.02)

# ---- S_T のラプラス変換の式を、リッカチ方程式の数値解と突き合わせる
# E[exp(-u S_T) | x0] = exp(A(T) + B(T) x0^2), B' = -u - 2 th B + 2 sig^2 B^2, A' = sig^2 B
for th, u, T in ((1.0, 0.3, 5.0), (-0.4, 1.2, 2.0), (0.0, 0.05, 8.0)):
    sol = integrate.solve_ivp(
        lambda t, y: [-u - 2 * th * y[0] + 2 * SIG**2 * y[0] ** 2, SIG**2 * y[0]],
        (0.0, T), [0.0, 0.0], rtol=1e-11, atol=1e-13)
    B, A = sol.y[0, -1], sol.y[1, -1]
    s0 = 0.245
    ode = math.exp(A) / math.sqrt(1 - 2 * B * s0)
    g = math.sqrt(th**2 + 2 * u * SIG**2)
    v = SIG**2 * (1 - math.exp(-2 * g * T)) / (2 * g)
    cc = (th - g) / (2 * SIG**2)
    q = 1 + 2 * cc * v
    k = cc * (1 - math.exp(-2 * g * T) / q)
    closed = math.exp(cc * SIG**2 * T) / math.sqrt(q * (1 - 2 * k * s0))
    close("laplace", closed, ode, 1e-8)

# ---- 台形和は望遠鏡和
rng = np.random.default_rng(1)
p = np.cumsum(rng.standard_normal(1001)) * 0.1
dx = np.diff(p)
close("trapezoid", float(np.sum((p[:-1] + p[1:]) / 2 * dx)), (p[-1] ** 2 - p[0] ** 2) / 2, 1e-9)
close("left", float(np.sum(p[:-1] * dx)), (p[-1] ** 2 - p[0] ** 2 - np.sum(dx**2)) / 2, 1e-9)

# ---- 二進の2乗和の分散 2 T^2 2^-n
n, T = 8, 3.0
close("qv var", 2**n * 2 * (T / 2**n) ** 2, 2 * T**2 / 2**n, 1e-12)


# ---- 打ち切りのある到達時刻の情報量
def surv(t, mu, x0, sig):
    r = sig * np.sqrt(t)
    return norm.cdf((x0 - mu * t) / r) - math.exp(2 * mu * x0 / sig**2) * norm.cdf((-x0 - mu * t) / r)


def dens(t, mu, x0, sig):
    return x0 / (sig * math.sqrt(2 * math.pi * t**3)) * math.exp(-((x0 - mu * t) ** 2) / (2 * sig**2 * t))


def info_pair(mu, x0, sig, c):
    path = integrate.quad(lambda t: surv(t, mu, x0, sig), 1e-9, c)[0] / sig**2
    hit = integrate.quad(lambda t: ((x0 - mu * t) / sig**2) ** 2 * dens(t, mu, x0, sig), 1e-9, c)[0]
    S = surv(c, mu, x0, sig)
    e = 1e-5
    dS = (surv(c, mu + e, x0, sig) - surv(c, mu - e, x0, sig)) / (2 * e)
    time = hit + dS**2 / S

    def killed(z):
        r = sig * math.sqrt(c)
        return (norm.pdf((z - x0 + mu * c) / r) - math.exp(2 * mu * x0 / sig**2) * norm.pdf((z + x0 + mu * c) / r)) / r

    m0, m1, m2 = (integrate.quad(lambda z: z**k * killed(z), 0, np.inf)[0] for k in range(3))
    close("killed mass", m0, S, 1e-8)
    return path, time, S * (m2 / m0 - (m1 / m0) ** 2) / sig**4


for mu, x0, sig, c in [(1, 1, 1, 1), (0.3, 2, 1.5, 4), (-0.5, 1, 1, 2), (0, 1, 1, 1)]:
    path, time, diff = info_pair(mu, x0, sig, c)
    close("info identity", path - time, diff, 1e-6)
    check("path more", path > time)
# 打ち切りがなければ x0/(mu sig^2)
mu, x0, sig = 1.0, 2.0, 1.5
full = integrate.quad(lambda t: ((x0 - mu * t) / sig**2) ** 2 * dens(t, mu, x0, sig), 1e-9, np.inf)[0]
close("uncensored info", full, x0 / (mu * sig**2), 1e-7)

# 例題1.2 の数値（x0 = mu = sigma = 1、打ち切り時刻 1）
path, time, diff = info_pair(1, 1, 1, 1)
S1_ = float(surv(1, 1, 1, 1))
print(f"reidai2: S(c)={S1_:.4f} path={path:.4f} time={time:.4f} diff={diff:.4f}")
for nm, a_, b_ in (("S", S1_, 0.3319), ("path", path, 0.6638), ("time", time, 0.5470), ("diff", diff, 0.1168)):
    close("reidai2 " + nm, a_, b_, 5e-4)
close("reidai2 S formula", S1_, 0.5 - math.e**2 * norm.cdf(-2), 1e-12)

# ---- 演習 A1
mu_hat = 7 / 25
close("A1 mu", mu_hat, 0.28, 1e-12)
close("A1 se", math.sqrt(4 / 25), 0.4, 1e-12)
close("A1 ci lo", mu_hat - 1.96 * 0.4, -0.504, 1e-12)
close("A1 ci hi", mu_hat + 1.96 * 0.4, 1.064, 1e-12)
close("A1 T", 4 / 0.1**2, 400, 1e-9)
# ---- 演習 A3
close("A3 i", ou_mle(1, 2, 0, 1.8, 1.5), -0.413, 5e-4)
close("A3 ii", ou_mle(1, 20, 1, -0.2, 12), 0.8733, 5e-5)
close("A3 ii se", 1 / math.sqrt(12), 0.289, 5e-4)
close("A3 ii ci lo", ou_mle(1, 20, 1, -0.2, 12) - 1.96 * 0.289, 0.307, 1e-3)
close("A3 ii ci hi", ou_mle(1, 20, 1, -0.2, 12) + 1.96 * 0.289, 1.440, 1e-3)

# ---- 演習 C1, C2, B2: 正規方程式の解を数値で確かめる
p = 1.0 + 0.3 * np.sin(np.linspace(0, 7, 2001)) + 0.02 * np.cumsum(rng.standard_normal(2001))
h = 0.01
T = h * 2000
dX = np.diff(p)
xl = p[:-1]
S1, S2, DX, Iv = xl.sum() * h, (xl**2).sum() * h, p[-1] - p[0], (xl * dX).sum()
a, th = np.linalg.solve([[T, -S1], [-S1, S2]], [DX, -Iv])
xbar = S1 / T
th_f = -(Iv - xbar * DX) / (S2 - S1**2 / T)
close("C1 theta", th, th_f, 1e-9)
close("C1 mu", a / th, xbar + DX / (T * th_f), 1e-9)
# CIR
q = np.abs(p) + 0.5
A = (1 / q[:-1]).sum() * h
Sq = q[:-1].sum() * h
Lg, DQ = 0.37, q[-1] - q[0]
a1, k = np.linalg.solve([[A, -T], [-T, Sq]], [Lg, -DQ])
D = A * Sq - T**2
check("C2 D positive", D > 0)
close("C2 a", a1, (Sq * Lg - T * DQ) / D, 1e-9)
close("C2 k", k, (T * Lg - A * DQ) / D, 1e-9)

print("FAILED:" if FAIL else "all checks passed", FAIL if FAIL else "")
raise SystemExit(1 if FAIL else 0)
