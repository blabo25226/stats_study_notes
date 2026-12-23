# -*- coding: utf-8 -*-
"""記号統一のあとの式の検算（生存時間ノート・分野横断ノート・確率的遺伝子発現ノート）。
記号は統一後のもの: ハザード lam、累積ハザード Lam、補償過程 A、傾向関数 a_r、分解速度 delta、捕捉効率 q。
"""
import sys
import itertools
import numpy as np
import sympy as sp
from scipy import integrate, optimize, stats
from scipy.linalg import eigh_tridiagonal

sys.stdout.reconfigure(encoding="utf-8")
bad = []


def ck(name, ok, info=""):
    print(("OK " if ok else "NG ") + name, info)
    if not ok:
        bad.append(name)


def zero(e):
    return sp.simplify(sp.expand(e)) == 0


# ---------- 生存時間 ----------
# 命題2.2(2): 離散ハザードの補償過程 A で <M> = sum (1-dA) dA
haz = [sp.Rational(k, 10) for k in (1, 3, 2, 5, 4)]
EM2 = 0
EA = 0
EV = 0
for ev in range(len(haz) + 1):  # ev 番目で事象、最後は事象なし
    pr = sp.Integer(1)
    for j in range(min(ev, len(haz))):
        pr *= 1 - haz[j]
    n = 0
    at_risk = haz[: ev + 1] if ev < len(haz) else haz
    if ev < len(haz):
        pr *= haz[ev]
        n = 1
    A = sum(at_risk)
    EM2 += pr * (n - A) ** 2
    EA += pr * A
    EV += pr * sum((1 - d) * d for d in at_risk)
ck("離散の可予測二次変分", EM2 == EV and abs(float(EM2) - 0.566280) < 1e-9 and abs(float(EA) - 0.8488) < 1e-9,
   (float(EM2), float(EA)))

# 7節 ガンマ frailty: S = L(Lam), 周辺ハザード, ハザード比
th, Lam, lam, r, w = sp.symbols("theta Lambda lambda r w", positive=True)
Lap = lambda u: (1 + th * u) ** (-1 / th)
mu = lam * (-sp.diff(Lap(Lam), Lam) / Lap(Lam))
ck("周辺ハザード lam/(1+theta Lam)", zero(mu - lam / (1 + th * Lam)))
mfun = lambda u: 1 / (1 + th * u)
ck("ハザード比", zero(r * mfun(r * Lam) / mfun(Lam) - r * (1 + th * Lam) / (1 + th * r * Lam)))
m2 = lambda u: (np.exp(-u) + 20 * np.exp(-20 * u)) / (np.exp(-u) + np.exp(-20 * u))
o = optimize.minimize_scalar(lambda u: 1.5 * m2(1.5 * u) / m2(u), bounds=(0.01, 0.6), method="bounded")
ck("2点分布のハザード比の最小", abs(o.fun - 0.868) < 1e-3 and abs(o.x - 0.115) < 2e-3, (o.x, o.fun))

# 8節 部分分布ハザード tilde lam_1 = F_1'/(1-F_1)、2原因・定数ハザード
l1, l2, t, s = sp.symbols("l1 l2 t s", positive=True)
F1 = sp.integrate(sp.exp(-(l1 + l2) * s) * l1, (s, 0, t))
ck("CIF", zero(F1 - l1 / (l1 + l2) * (1 - sp.exp(-(l1 + l2) * t))))
sub = sp.diff(F1, t) / (1 - F1)
ck("部分分布ハザードと原因別ハザードの関係", zero(sub - l1 * sp.exp(-(l1 + l2) * t) / (1 - F1)) and
   sp.simplify(sub.subs({t: 1, l1: 1, l2: 1}) - 1) != 0)

# Duhamel: S_hat/S* の増分（階段関数の S_hat、連続な S* = exp(-Lam*)）
jumps = [(0.5, 0.2), (1.1, 0.3), (1.7, 0.25)]
lst = 0.4
S = 1.0
rhs = 1.0
prev = 0.0
for tj, d in jumps + [(2.0, 0.0)]:
    # 区間 (prev, tj): d(S/S*) = S/S* dLam*
    rhs += S * (np.exp(lst * tj) - np.exp(lst * prev))
    rhs -= S * np.exp(lst * tj) * d
    S *= 1 - d
    prev = tj
ck("Duhamel の等式", abs(S * np.exp(lst * 2.0) - rhs) < 1e-12)

# 9節 逆Gaussハザード lam(t)
c, mu0, sg = 2.0, 1.0, 1.0
f = lambda x: c / (sg * np.sqrt(2 * np.pi * x ** 3)) * np.exp(-(c - mu0 * x) ** 2 / (2 * sg ** 2 * x))
surv = lambda x: stats.norm.cdf((c - mu0 * x) / (sg * np.sqrt(x))) - np.exp(2 * mu0 * c / sg ** 2) * stats.norm.cdf(
    (-c - mu0 * x) / (sg * np.sqrt(x)))
hz = lambda x: f(x) / surv(x)
o = optimize.minimize_scalar(lambda x: -hz(x), bounds=(0.5, 6), method="bounded")
ck("逆Gaussハザードの値", abs(-o.fun - 0.758) < 1e-3 and abs(hz(30) - 0.545) < 1e-3 and abs(hz(60) - 0.524) < 1e-3,
   (o.x, -o.fun, hz(30), hz(60)))

# 9.4節 CIR（水準 m）の Riccati
ka, m, et, x = sp.symbols("kappa m eta x", positive=True)
B, C = sp.Function("B")(t), sp.Function("C")(t)
u = sp.exp(-C - B * x)
pde = sp.expand((sp.diff(u, t) - (ka * (m - x) * sp.diff(u, x) + et ** 2 * x / 2 * sp.diff(u, x, 2) - x * u)) / u)
ck("Riccati 方程式", zero(pde.coeff(x, 1) + sp.diff(B, t) - (1 - ka * B - et ** 2 * B ** 2 / 2)) and
   zero(pde.coeff(x, 0) + sp.diff(C, t) - ka * m * B))
kv, mv, ev = 0.7, 1.3, 0.9
g = np.sqrt(kv ** 2 + 2 * ev ** 2)
Bn = lambda y: 2 * (np.exp(g * y) - 1) / ((g + kv) * (np.exp(g * y) - 1) + 2 * g)
Cn = integrate.quad(lambda y: kv * mv * Bn(y), 0, 3)[0]
closed = (2 * g * np.exp((kv + g) * 1.5) / ((g + kv) * (np.exp(3 * g) - 1) + 2 * g)) ** (2 * kv * mv / ev ** 2)
ck("exp(-C) の閉形式と長時間ハザード", abs(np.exp(-Cn) - closed) < 1e-9 and abs(kv * mv * Bn(60) - 2 * kv * mv / (g + kv)) < 1e-9)

# ---------- 分野横断 ----------
# Gamma（1/2 つき）
X, Y = sp.symbols("x y", real=True)
bf, a11 = sp.Function("b")(X), sp.Function("a")(X)
F, G = sp.Function("f")(X), sp.Function("g")(X)
L = lambda h: bf * sp.diff(h, X) + a11 / 2 * sp.diff(h, X, 2)
ck("拡散の Gamma = 1/2 a f' g'", zero((L(F * G) - F * L(G) - G * L(F)) / 2 - a11 * sp.diff(F, X) * sp.diff(G, X) / 2))
f0, f1, ar = sp.symbols("f0 f1 a_r")
ck("ジャンプの Gamma = 1/2 a_r (Df)^2", zero((ar * (f1 ** 2 - f0 ** 2) - 2 * f0 * ar * (f1 - f0)) / 2 - ar * (f1 - f0) ** 2 / 2))
# d<M^f>/dt = 2 Gamma: 出生死滅 f(n)=n で E[M^2] = int E[a_1+a_2]
k_, de = 4.0, 0.8
N = 80
n = np.arange(N)
Q = np.zeros((N, N))
for i in range(N):
    if i + 1 < N:
        Q[i, i + 1] = k_
    if i > 0:
        Q[i, i - 1] = de * i
    Q[i, i] = -Q[i].sum()
from scipy.linalg import expm
p0 = np.zeros(N)
p0[2] = 1
T = 1.3
# E[(n_T - n_0 - int(k-de n))^2] を拡大モーメント方程式で: M = n - I, dI=(k-de n)dt
# y = (E n, E n^2, E I, E nI, E I^2)
rhsf = lambda _, y: [k_ - de * y[0], k_ + (2 * k_ + de) * y[0] - 2 * de * y[1], k_ - de * y[0],
                     k_ * y[2] - de * y[3] + k_ * y[0] - de * y[1], 2 * (k_ * y[2] - de * y[3])]
sol = integrate.solve_ivp(rhsf, (0, T), [2, 4, 0, 0, 0], rtol=1e-11, atol=1e-12, dense_output=True)
en, en2, ei, eni, ei2 = sol.y[:, -1]
EM = en2 + ei2 + 4 - 2 * eni - 4 * en + 4 * ei
two_gamma = integrate.quad(lambda y: k_ + de * sol.sol(y)[0], 0, T)[0]
ck("E[(M^f)^2] = E int 2 Gamma", abs(EM - two_gamma) < 1e-7, (EM, two_gamma))
# 時間平均の漸近分散 sigma_f^2 = 2 int Gamma(u,u) dpi = 2 int u(f - pi f) dpi
tt, ss = sp.symbols("theta sigma", positive=True)
dens = sp.sqrt(tt / (sp.pi * ss ** 2)) * sp.exp(-tt * X ** 2 / ss ** 2)
Gam = ss ** 2 / 2 * sp.diff(X / tt, X) ** 2
ck("OU: Gamma(u,u)=sigma^2/(2 theta^2), sigma_f^2=sigma^2/theta^2",
   zero(Gam - ss ** 2 / (2 * tt ** 2)) and zero(sp.integrate(2 * X / tt * X * dens, (X, -sp.oo, sp.oo)) - 2 * Gam))
# 5.5節 二次ハザードの主固有値 nu_1
th_, sg_, kp = 1.0, 0.8, 2.0
al = (np.sqrt(th_ ** 2 + sg_ ** 2 * kp) - th_) / sg_ ** 2
nu1 = sg_ ** 2 * al / 2
M_ = 4000
xs = np.linspace(-6, 6, M_)
h = xs[1] - xs[0]
pi_ = np.exp(-th_ * (xs[:-1] + h / 2) ** 2 / sg_ ** 2)
pc = np.exp(-th_ * xs ** 2 / sg_ ** 2)
diag = np.zeros(M_)
diag[:-1] += pi_
diag[1:] += pi_
d0 = sg_ ** 2 / 2 * diag / pc / h ** 2 + kp / 2 * xs ** 2
e0 = -sg_ ** 2 / 2 * pi_ / np.sqrt(pc[:-1] * pc[1:]) / h ** 2
nu_num = eigh_tridiagonal(d0, e0, select="i", select_range=(0, 0))[0][0]
ck("二次ハザードの nu_1", abs(nu1 - 0.254983) < 1e-6 and abs(nu_num - nu1) < 1e-5, (nu1, nu_num))
# d h/dt = pi_t(Lc) - Var(c): 有限状態で確認
Lm = np.array([[-1.0, 1.0, 0], [0.5, -1.2, 0.7], [0, 0.4, -0.4]])
cc = np.array([0.3, 1.0, 2.0])
p_ini = np.array([0.2, 0.5, 0.3])
hh = lambda tm: (p_ini @ expm(tm * (Lm - np.diag(cc))) @ cc) / (p_ini @ expm(tm * (Lm - np.diag(cc))) @ np.ones(3))
v = p_ini @ expm(0.7 * (Lm - np.diag(cc)))
v /= v.sum()
ck("集団ハザードの微分", abs((hh(0.7 + 1e-5) - hh(0.7 - 1e-5)) / 2e-5 - (v @ Lm @ cc - (v @ cc ** 2 - (v @ cc) ** 2))) < 1e-8)
# CME と CLE の指数
xx, xst, p = sp.symbols("x x_s p", positive=True)
Hm = lambda q_: xst * (sp.exp(q_) - 1) + xx * (sp.exp(-q_) - 1)
Hl = lambda q_: xst * (q_ + q_ ** 2 / 2) + xx * (-q_ + q_ ** 2 / 2)
ck("phi_CME, phi_CLE", zero(Hm(sp.log(xx / xst))) and
   zero(Hl(sp.diff(2 * (xx - xst) - 4 * xst * sp.log((xx + xst) / (2 * xst)), xx))))

# ---------- 遺伝子発現 ----------
# 捕捉効率 q の二項間引き: Poisson(Lam) → Poisson(q Lam)、Fano 因子 F_y - 1 = q (F_N - 1)
kon, koff, rho, q = 0.9, 2.3, 12.0, 0.15
rng_n = np.arange(0, 80)
ygrid, wgt = np.polynomial.legendre.leggauss(300)
ph = (ygrid + 1) / 2
wb = wgt / 2 * stats.beta.pdf(ph, kon, koff)
wb /= wb.sum()
PN = np.array([(wb * stats.poisson.pmf(i, rho * ph)).sum() for i in rng_n])
Py = np.array([(PN * stats.binom.pmf(i, rng_n, q)).sum() for i in rng_n])
Py2 = np.array([(wb * stats.poisson.pmf(i, q * rho * ph)).sum() for i in rng_n])
fano = lambda P: ((P * rng_n ** 2).sum() - (P * rng_n).sum() ** 2) / (P * rng_n).sum()
ck("間引きと Fano 因子", np.abs(Py - Py2).max() < 1e-9 and abs(fano(Py) - 1 - q * (fano(PN) - 1)) < 1e-6)
# 階乗モーメントからの復元 q rho
c_ = kon + koff
mk = [1.0]
for i in range(3):
    mk.append(mk[-1] * q * rho * (kon + i) / (c_ + i))
r1, r2, r3 = mk[1], mk[2] / mk[1], mk[3] / mk[2]
ck("q rho の復元", abs((-r1 * r2 + 2 * r1 * r3 - r2 * r3) / (r1 - 2 * r2 + r3) - q * rho) < 1e-10)

print("\n不一致:", bad)
