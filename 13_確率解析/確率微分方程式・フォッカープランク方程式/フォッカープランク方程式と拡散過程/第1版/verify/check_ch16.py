"""第16章の本文・解答の数値、反例、恒等式の検算。不一致なら非0で終了する。

本文の式を写すだけでなく、別の計算（有限体積法、数値積分、固有値分解、常微分方程式の解）と突き合わせる。
許容は本文の表示の桁に合わせる（3桁表示なら 5e-4、4桁表示なら 5e-5）。
"""
import pathlib
import sys

import numpy as np
import scipy.sparse as sp
from scipy.integrate import quad, solve_ivp
from scipy.sparse.linalg import splu
from scipy.special import erf, hyp1f1, ndtr

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from fv_ch15 import operator  # noqa: E402

FAIL = []
N_CHECK = 0


def check(name, ok, info=""):
    global N_CHECK
    N_CHECK += 1
    if not ok:
        FAIL.append(name)
        print("FAIL", name, info)


half = lambda y: 0.5
zero = lambda y: 0 * y


def implicit(Q, P, dt, n):
    lu = splu((sp.identity(Q.shape[0], format="csc") - dt * Q).tocsc())
    out = [P]
    for _ in range(n):
        out.append(lu.solve(out[-1]))
    return out


# --- 例16.2: 定数の消滅がある両端吸収 ---------------------------------
c = 0.7
x, h, Q, out, k = operator(zero, half, 0, 1, 400, ends=("abs", "abs"), kill=lambda y: c + 0 * y)
P = implicit(Q, np.pi / 2 * np.sin(np.pi * x), 1e-4, 2000)
S1, S2 = h * P[-2].sum(), h * P[-1].sum()
check("ex-sine hazard", abs(np.log(S1 / S2) / 1e-4 - (np.pi**2 / 2 + c)) < 2e-3)

# --- 反例 (a=0 の端): q=e^{-t} が方程式をみたし、流れは ±e^{-t}/2 ------
y = np.linspace(0.01, 0.99, 99)
e = 1e-4
aq = lambda z: z * (1 - z)
check("wf forward", np.allclose((aq(y + e) - 2 * aq(y) + aq(y - e)) / e**2 / 2, -1, atol=1e-5))
J = lambda z: -(1 - 2 * z) / 2
check("wf flux", J(1.0) - J(0.0) == 1.0)

# --- 例 (OU, 2次の消滅率): 定理 加齢と選択、閉形式の生存関数と比較 ------
th, sig, kap, m0, g0 = 0.7, 1.1, 0.9, 0.8, 0.3


def rhs(t, z):
    m, g, L = z
    return [-th * m - kap * g * m, -2 * th * g + sig**2 - kap * g**2, kap / 2 * (m * m + g)]


sol = solve_ivp(rhs, (0, 3), [m0, g0, 0], rtol=1e-11, atol=1e-13, dense_output=True)
for t in (0.1, 1.0, 2.5):
    d = 1e-4
    lam = lambda s: rhs(s, sol.sol(s))[2]
    m, g, _ = sol.sol(t)
    rhs_form = kap * (sig**2 / 2 - th * (m * m + g)) - kap**2 * (g * g / 2 + m * m * g)
    check(f"ou aging t={t}", abs((lam(t + d) - lam(t - d)) / (2 * d) - rhs_form) < 1e-5)
# 別の方法: OU を有限体積法で解き、点出発の正規近似ではなく同じ正規初期分布で S を比べる
x, h, Q, out, k = operator(lambda y: th * y**2 / sig**2, lambda y: sig**2 / 2, -8, 8, 800,
                           kill=lambda y: kap / 2 * y**2)
P0 = np.exp(-(x - m0) ** 2 / (2 * g0))
P0 /= h * P0.sum()
P = implicit(Q, P0, 2e-4, 5000)
check("ou S fvm", abs(h * P[-1].sum() - np.exp(-sol.sol(1.0)[2])) < 2e-3)

# --- 反例 (k' != 0 の反射端): lambda'(0) = -4/45 -----------------------
x, h, Q, out, k = operator(zero, half, 0, 1, 1000, kill=lambda y: y**2)
P = implicit(Q, np.ones(1000), 1e-5, 2)
S = [h * p.sum() for p in P]
lam0 = h * np.sum(k * P[0])
lam1 = h * np.sum(k * P[1]) / S[1]
check("reflect lambda'(0)", abs((lam1 - lam0) / 1e-5 - (-4 / 45)) < 2e-3, (lam1 - lam0) / 1e-5)
EX2 = quad(lambda z: z**2, 0, 1)[0]
var = quad(lambda z: z**4, 0, 1)[0] - EX2**2
check("reflect naive", abs((1 - var) - 41 / 45) < 1e-12 and abs((1 - var - 1) + 4 / 45) < 1e-12)
# 系 (境界の項) を t=0.5 で
P = implicit(Q, np.ones(1000), 1e-4, 5001)


def lam_of(p):
    return np.sum(k * p) / np.sum(p)


lhs = (lam_of(P[5001]) - lam_of(P[4999])) / 2e-4
q = P[5000]
S5 = h * q.sum()
cond = lambda f: h * np.sum(f * q) / S5
q1 = 1.5 * q[-1] - 0.5 * q[-2]
rhs_ = cond(1 + 0 * x) - (cond(x**4) - cond(x**2) ** 2) - 2 * q1 / (2 * S5)
check("reflect boundary term t=.5", abs(lhs - rhs_) < 2e-3, (lhs, rhs_))

# --- 定理 定常可逆: 一様分布の反射BM で lambda 非増加 -------------------
P = implicit(Q, np.ones(1000), 1e-3, 1500)
lam = np.array([lam_of(p) for p in P])
check("stationary monotone", np.all(np.diff(lam) <= 1e-12))

# --- 反例 (可逆でない回転): lambda(0)=lambda(pi)=1, lambda'(0)=-1/2 -----
u = 2 * np.pi * np.arange(4096) / 4096


def rot(t):
    A = t + np.sin(u + t) - np.sin(u)
    w = np.exp(-A)
    return np.sum((1 + np.cos(u + t)) * w) / w.sum()


check("rot ends", abs(rot(0) - 1) < 1e-12 and abs(rot(np.pi) - 1) < 1e-12)
check("rot slope", abs((rot(1e-5) - rot(0)) / 1e-5 + 0.5) < 1e-4)
check("rot increases", max(rot(s + 1e-3) - rot(s) for s in np.linspace(0, np.pi, 300)) > 0)

# --- 2つの出口 ----------------------------------------------------------
mu = 0.8
n = np.arange(1, 400)
nu = mu**2 / 2 + (n * np.pi) ** 2 / 2


def fpm(t, x0):
    w = np.exp(-nu * t) * np.sin(n * np.pi * x0) * n * np.pi
    return -np.exp(mu * (1 - x0)) * np.sum(w * np.cos(n * np.pi)), np.exp(-mu * x0) * np.sum(w)


def Sx(t, x0):
    I = n * np.pi * (1 - np.exp(mu) * np.cos(n * np.pi)) / (mu**2 + (n * np.pi) ** 2)
    return 2 * np.exp(-mu * x0) * np.sum(np.sin(n * np.pi * x0) * I * np.exp(-nu * t))


# 級数の流れの和 = -dS/dt
d = 1e-5
for t in (0.1, 0.5):
    check("flux sum", abs(sum(fpm(t, 0.3)) + (Sx(t + d, 0.3) - Sx(t - d, 0.3)) / (2 * d)) < 1e-5)
p_up = (1 - np.exp(-0.48)) / (1 - np.exp(-1.6))
check("F+inf 0.4777", abs(p_up - 0.4777) < 5e-5 and abs(p_up / (1 - p_up) - 0.914) < 5e-4)
check("exp table", abs(np.exp(-0.48) - 0.6188) < 5e-5 and abs(np.exp(-1.6) - 0.2019) < 5e-5)
# 1-exp(-Lambda+) と F+ (t=1)。有限体積法で別に計算する
x, h, Q, out, k = operator(lambda y: -2 * mu * y, half, 0, 1, 800, ends=("abs", "abs"))
P0 = np.zeros(800)
i = int(np.searchsorted(x, 0.3)) - 1
w = (0.3 - x[i]) / h
P0[i], P0[i + 1] = (1 - w) / h, w / h
dt = 5e-5
P = implicit(Q, P0, dt, 20000)
Fp = sum(dt * h * np.sum(out[1] * p) for p in P[1:])
Lp = sum(dt * np.sum(out[1] * p) / np.sum(p) for p in P[1:])
check("F+(1)=0.473", abs(Fp - 0.473) < 1e-3, Fp)
check("1-exp(-Lambda+)=0.959", abs(1 - np.exp(-Lp) - 0.959) < 1e-3, 1 - np.exp(-Lp))
Ls = quad(lambda t: fpm(t, 0.3)[0] / Sx(t, 0.3), 2e-3, 1, limit=200)[0]
Fs = quad(lambda t: fpm(t, 0.3)[0], 2e-3, 1, limit=200)[0]
check("series F+ 0.473 / 0.959", abs(Fs - 0.473) < 5e-4 and abs(1 - np.exp(-Ls) - 0.959) < 5e-4, (Fs, Ls))
# 定理(iii): 長時間の lambda+ は QSD の流れ
phi1 = lambda z: np.exp(-mu * z) * np.sin(np.pi * z)  # -L phi = nu1 phi (rho = 2 e^{2 mu z})
rho = lambda z: 2 * np.exp(2 * mu * z)
Z = quad(lambda z: phi1(z) * rho(z), 0, 1)[0]
dphi = lambda z, e=1e-6: (phi1(z + e) - phi1(z - e)) / (2 * e)
qsd_up = -0.5 * rho(1) * dphi(1) / Z
qsd_lo = 0.5 * rho(0) * dphi(0) / Z
fp, fm = fpm(3.0, 0.3)
check("qsd flux", abs(fp / Sx(3, 0.3) - qsd_up) < 1e-4 and abs(fm / Sx(3, 0.3) - qsd_lo) < 1e-4)
check("qsd sum", abs(qsd_up + qsd_lo - nu[0]) < 1e-5)
# 中点の比 (命題) と、ラプラス変換の式 (演習C1)
for t in (0.05, 0.3, 2.0):
    fp, fm = fpm(t, 0.5)
    check("mid ratio", abs(fp / fm - np.exp(mu)) < 1e-9)
s = 1.3
gam = np.sqrt(mu**2 + 2 * s)
ul = np.exp(mu * 0.5) * np.sinh(gam * 0.5) / np.sinh(gam)
u0 = np.exp(-mu * 0.5) * np.sinh(gam * 0.5) / np.sinh(gam)
num_up = sum((-np.exp(mu * 0.5) * np.sin(n * np.pi * 0.5) * n * np.pi * np.cos(n * np.pi)) / (nu + s))
num_lo = sum(np.exp(-mu * 0.5) * np.sin(n * np.pi * 0.5) * n * np.pi / (nu + s))
check("laplace C1", abs(num_up - ul) < 1e-2 and abs(num_lo - u0) < 1e-2, (num_up, ul))
# ライト・フィッシャー: u=x(1-x) は L u = -u
check("wf eigen", np.allclose(y * (1 - y) / 2 * (-2), -y * (1 - y)))

# --- 区間BMの収束の速さ -------------------------------------------------
c_n = lambda m, x0: (1 - np.cos(m * np.pi)) * np.sin(m * np.pi * x0)
check("even modes vanish", all(abs(c_n(m, 0.3)) < 1e-12 for m in (2, 4)))
check("third mode at 1/3", abs(c_n(3, 1 / 3)) < 1e-12 and abs(c_n(3, 0.3)) > 0.1)

# --- 裾が重い初期分布 ----------------------------------------------------
def S_v(v, al):
    g = lambda z: erf(z / np.sqrt(2))
    lo = v**-0.5
    return al * v ** (-al / 2) * (quad(lambda z: g(z) * z ** (-al - 1), lo, 1, limit=400)[0]
                                  + quad(lambda z: g(z) * z ** (-al - 1), 1, np.inf, limit=400)[0])


def lam_t(t, al, th=1.0):
    v = lambda s: np.expm1(2 * th * s) / (2 * th)
    d = 1e-4
    return -(np.log(S_v(v(t + d), al)) - np.log(S_v(v(t - d), al))) / (2 * d)


check("pareto 0.5", abs(lam_t(10, 0.5) - 0.5) < 2e-2 and abs(lam_t(16, 0.5) - 0.5) < 2e-3, lam_t(16, 0.5))
check("pareto 2 -> theta", abs(lam_t(6, 2.0) - 1.0) < 2e-2, lam_t(6, 2.0))
# 直接の数値積分 (x について) と一致
t = 2.0
v = np.expm1(2 * t) / 2
direct = quad(lambda z: erf(z / np.sqrt(2 * v)) * 0.5 * z**-1.5, 1, np.inf, limit=400)[0]
check("pareto S direct", abs(direct - S_v(v, 0.5)) < 1e-6)

# --- 演習C2(2): 半直線の準定常な初期分布でハザードが一定 ------------------
mu_, gam_ = 1.0, 0.4
q0 = lambda z: np.exp(-gam_ * z) - np.exp(-(2 * mu_ - gam_) * z)
norm = quad(q0, 0, np.inf)[0]
nu_ = gam_ * mu_ - gam_**2 / 2
for t in (0.5, 2.0):
    pS = lambda x0: ndtr((x0 - mu_ * t) / np.sqrt(t)) - np.exp(2 * mu_ * x0 + __import__("scipy").special.log_ndtr((-x0 - mu_ * t) / np.sqrt(t)))
    S_ = quad(lambda z: q0(z) * pS(z), 0, 60, limit=400)[0] / norm
    check("C2 constant hazard", abs(S_ - np.exp(-nu_ * t)) < 1e-6, (S_, np.exp(-nu_ * t)))

# --- OU の準定常分布 (超幾何関数) -----------------------------------------
th_, sg = 1.0, 1.0
for nuu in (0.3, 0.7, 1.0):
    qf = lambda z: z * np.exp(-th_ * z**2) * hyp1f1((1 - nuu / th_) / 2, 1.5, th_ * z**2)
    e = 1e-4
    for z in (0.4, 1.0, 1.8):
        adj = th_ * ((z + e) * qf(z + e) - (z - e) * qf(z - e)) / (2 * e) + 0.5 * (qf(z + e) - 2 * qf(z) + qf(z - e)) / e**2
        check("ou qsd eq", abs(adj + nuu * qf(z)) < 1e-5, (nuu, z, adj, -nuu * qf(z)))
    if nuu < 1:
        r = np.log(qf(20.0) / qf(10.0)) / np.log(2)  # 裾は z=theta y^2 の 1/z の補正が小さい所で測る
        check("ou qsd tail", abs(r - (-1 - nuu / th_)) < 0.05, (nuu, r))

# --- Q過程のドリフトと固有関数 -----------------------------------------
phi = lambda z: z * np.exp(z)
e = 1e-4
z = np.linspace(0.3, 3, 10)
check("phi1", np.allclose(-(phi(z + e) - phi(z - e)) / (2 * e) + (phi(z + e) - 2 * phi(z) + phi(z - e)) / e**2 / 2,
                          -0.5 * phi(z), rtol=1e-5))
check("coth drift", np.allclose(0.8 + 1.6 * np.exp(-1.6 * z) / (1 - np.exp(-1.6 * z)), 0.8 / np.tanh(0.8 * z)))
check("density 2sin^2", abs(quad(lambda s: 2 * np.sin(np.pi * s) ** 2, 0, 1)[0] - 1) < 1e-12)

# --- 時計の取り替え: 時間依存の係数を有限体積法で解く -------------------
rho0, x0 = 1.0, 1.0
sigf = lambda t: 1 + 0.5 * np.sin(t)
x, h, Q0, out, k = operator(lambda y: 2 * rho0 * y, half, 0, 12, 1200, ends=("abs", "refl"))
P = np.zeros(1200)
i = int(np.searchsorted(x, x0)) - 1
w = (x0 - x[i]) / h
P[i], P[i + 1] = (1 - w) / h, w / h
dt = 1e-3
I = sp.identity(1200, format="csc")
for m in range(1000):
    P = splu((I - dt * sigf((m + 0.5) * dt) ** 2 * Q0).tocsc()).solve(P)
A = quad(lambda t: sigf(t) ** 2, 0, 1)[0]
S0 = lambda a: ndtr((x0 - rho0 * a) / np.sqrt(a)) - np.exp(2 * rho0 * x0) * ndtr((-x0 - rho0 * a) / np.sqrt(a))
check("clock S", abs(h * P.sum() - S0(A)) < 2e-3, (h * P.sum(), S0(A)))

# --- 動く境界の積分方程式 -------------------------------------------------
# (a) 直線の境界 (演習C3)
mu_, x0 = 0.7, 1.2
f = lambda s: x0 / np.sqrt(2 * np.pi * s**3) * np.exp(-(x0 - mu_ * s) ** 2 / (2 * s))
for t in (0.5, 2.0, 5.0):
    rhs_ = quad(lambda s: ndtr(mu_ * np.sqrt(t - s)) * f(s), 0, t, limit=200)[0]
    check("moving linear", abs(rhs_ - ndtr((mu_ * t - x0) / np.sqrt(t))) < 1e-7)
# (b) 曲がった境界: Y = X - beta を有限体積法で解いて F を作る (別の方法)
beta = lambda t: 0.5 * np.sin(2 * t)
x0 = 1.0
N, L_, dt, T_ = 2000, 10.0, 5e-4, 2.0
h = L_ / N
x = (np.arange(N) + 0.5) * h
P = np.zeros(N)
i = int(np.searchsorted(x, x0)) - 1
w = (x0 - x[i]) / h
P[i], P[i + 1] = (1 - w) / h, w / h
F = []
I = sp.identity(N, format="csc")
for m in range(round(T_ / dt)):
    tm = (m + 0.5) * dt
    drift = -(beta((m + 1) * dt) - beta(m * dt)) / dt
    _, _, Q, out, _ = operator(lambda y: -2 * drift * y, half, 0, L_, N, ends=("abs", "refl"))
    P = splu((I - dt * Q).tocsc()).solve(P)
    F.append(dt * h * np.sum(out[0] * P))
F = np.array(F)
tm = (np.arange(len(F)) + 0.5) * dt
for t in (1.0, 2.0):
    sel = tm < t
    rhs_ = np.sum(F[sel] * ndtr((beta(t) - beta(tm[sel])) / np.sqrt(t - tm[sel])))
    lhs = ndtr((beta(t) - x0) / np.sqrt(t))
    check("moving curved", abs(lhs - rhs_) < 3e-3, (t, lhs, rhs_))
# (c) 跳ぶ境界では左辺 > 右辺
c1, c2, t = -1.0, -0.3, 2.0
dens = lambda y: (np.exp(-y**2 / 2) - np.exp(-(2 * c1 - y) ** 2 / 2)) / np.sqrt(2 * np.pi)
gap = quad(lambda y: dens(y) * (ndtr((c2 - y) / 1.0) - 0.5), c1, c2)[0]
check("jump boundary gap", gap > 0.01, gap)

# --- 治療効果のハザード比 -------------------------------------------------
def haz(t, m, x0=1.0):
    """0 へ速さ m で向かうブラウン運動の到達時刻のハザード。"""
    S_ = ndtr((x0 - m * t) / np.sqrt(t)) - np.exp(2 * m * x0) * ndtr((-x0 - m * t) / np.sqrt(t))
    return x0 / np.sqrt(2 * np.pi * t**3) * np.exp(-(x0 - m * t) ** 2 / (2 * t)) / S_


check("HR t->0", abs(haz(0.02, 1.5) / haz(0.02, 0.5) / np.exp(1.0 * 1.0 - (1.5**2 - 0.5**2) * 0.02 / 2) - 1) < 1e-6)
check("HR t->inf trend", 5 < haz(30, 1.5) / haz(30, 0.5) < 9)

# --- CIR 型の強度 ---------------------------------------------------------
th_, m_, sg, be = 0.6, 1.3, 0.9, 0.7
sol = solve_ivp(lambda t, z: [be - th_ * z[0] - sg**2 / 2 * z[0] ** 2, th_ * m_ * z[0]], (0, 40), [0, 0], rtol=1e-11, atol=1e-12)
G = np.sqrt(th_**2 + 2 * be * sg**2)
check("cir Binf", abs(sol.y[0, -1] - 2 * be / (G + th_)) < 1e-8)
check("cir lambda<beta m", 2 * be * th_ * m_ / (th_ + G) < be * m_)

# --- 演習の値 ----------------------------------------------------------
S_ = lambda t: (1 + 2 * t) ** -0.5 / (1 + t)
check("A1", abs(-(np.log(S_(1 + 1e-6)) - np.log(S_(1 - 1e-6))) / 2e-6 - (1 / 3 + 1 / 2)) < 1e-6)
x, h, Q, out, k = operator(zero, half, 0, 1, 400, ends=("refl", "abs"))
P = implicit(Q, np.pi / 2 * np.cos(np.pi * x / 2), 1e-4, 2000)
check("B1", abs(np.log(h * P[-2].sum() / (h * P[-1].sum())) / 1e-4 - np.pi**2 / 8) < 1e-3)

# --- 例題・表の値 -------------------------------------------------------
check("ig haz", abs(np.exp(2) - 7.3891) < 5e-5 and abs(ndtr(-2) - 0.02275) < 5e-6
      and abs((1 / np.sqrt(2 * np.pi)) / (0.5 - 7.3891 * 0.02275) - 1.20) < 5e-3 and abs(haz(1.0, 1.0) - 1.20) < 5e-3)
obs = [(2, 0), (3, 1), (5, 1), (5, 0), (8, 1)]
na, km = [], 1.0
acc, kms = 0.0, []
for tj in (3, 5, 8):
    nj = sum(o >= tj for o, _ in obs)
    dj = sum(o == tj and d for o, d in obs)
    acc += dj / nj
    km *= 1 - dj / nj
    na.append(acc)
    kms.append(km)
check("km/na", np.allclose(na, [0.25, 7 / 12, 19 / 12]) and np.allclose(kms, [0.75, 0.5, 0]))
check("mle", sum(d for _, d in obs) == 3 and sum(o for o, _ in obs) == 23
      and abs(3 / 23 - 0.130) < 5e-4 and abs(5 / 23 - 0.217) < 5e-4)
for t_, mu_ in ((0.5, 1.0), (2.0, 3.0)):
    S_ = lambda s: quad(lambda z: z * np.exp(-z - z * s - mu_ * s**2 / 2), 0, np.inf)[0]
    lam_ = lambda s: -(np.log(S_(s + 1e-5)) - np.log(S_(s - 1e-5))) / 2e-5
    check("linear killing", abs(lam_(t_) - (2 / (1 + t_) + mu_ * t_)) < 1e-4)
for t_, v_ in ((0.1, 2.47), (1, 2.77), (5, 4.41), (50, 7.61)):
    check(f"HR t={t_}", abs(haz(t_, 1.5) / haz(t_, 0.5) - v_) < 5e-3, haz(t_, 1.5) / haz(t_, 0.5))
check("season A(1)=1", abs(quad(lambda s: 1 + 0.5 * np.sin(2 * np.pi * s), 0, 1)[0] - 1) < 1e-9)
# 表の長時間の値: 2次の消滅率の定常分散 / CIR 停止
th_, kap_, sg_ = 0.7, 0.9, 1.1
om = np.sqrt(th_**2 + kap_ * sg_**2)
g_ = (om - th_) / kap_
check("quad kill limit", abs(-2 * th_ * g_ + sg_**2 - kap_ * g_**2) < 1e-12 and abs(kap_ * g_ / 2 - (om - th_) / 2) < 1e-12)
# 準定常分布からの出発: 有限体積法で lambda = nu1 が続く
x, h, Q, out, k = operator(zero, half, 0, 1, 400, ends=("abs", "abs"))
P = implicit(Q, np.pi / 2 * np.sin(np.pi * x), 1e-4, 1000)
check("qsd shape", np.allclose(P[-1] / P[-1].sum(), P[0] / P[0].sum(), atol=1e-6))
check("qsd two flux", abs(np.pi / 2 * np.pi / 2 - np.pi**2 / 4) < 1e-12)

# --- 追加した例題 -------------------------------------------------------
th_, sg_, kap_ = 1.0, 1.0, 3.0
for g0, lam0, dlam0 in ((0.0, 0.0, 1.5), (0.5, 0.75, -9 / 8)):
    s_ = solve_ivp(lambda t, z: [-2 * th_ * z[0] + sg_**2 - kap_ * z[0] ** 2], (0, 40), [g0], rtol=1e-12, atol=1e-13)
    d_ = kap_ / 2 * (-2 * th_ * g0 + sg_**2 - kap_ * g0**2)
    check("ou example", abs(kap_ / 2 * g0 - lam0) < 1e-12 and abs(d_ - dlam0) < 1e-12 and abs(kap_ / 2 * s_.y[0, -1] - 0.5) < 1e-6)
s_, x_ = 1e6, 0.7
u_ = lambda z: 2 * ndtr(z / np.sqrt(s_)) - 1
check("Q drift", abs((u_(x_ + 1e-3) - u_(x_ - 1e-3)) / 2e-3 / u_(x_) - 1 / x_) < 1e-4)
L0 = lambda s, ph: ((1 + 2 * s) ** ph - 1) / ph  # S=1/(1+2s) を出す基準累積ハザード
check("frailty nonid", all(abs((1 + ph * L0(1.3, ph)) ** (-1 / ph) - 1 / 3.6) < 1e-12 for ph in (0.2, 1.0, 3.0)))
sol = solve_ivp(lambda t, z: [1.5 - z[0] - 0.5 * z[0] ** 2, z[0]], (0, 40), [0, 0], rtol=1e-11, atol=1e-12)
check("cir example", abs(sol.y[0, -1] - 1.0) < 1e-8)

mu_ = 0.8
Z_ = quad(lambda x: np.exp(mu_ * x) * np.sin(np.pi * x), 0, 1)[0]
nu_ = (np.pi**2 + mu_**2) / 2
check("long drift", abs(np.pi * np.exp(mu_) / (2 * Z_) - nu_ * np.exp(mu_) / (1 + np.exp(mu_))) < 1e-10 and abs(np.pi / (2 * Z_) - nu_ / (1 + np.exp(mu_))) < 1e-10)
check("long drift value", round(np.pi * np.exp(mu_) / (2 * Z_), 2) == 3.63 and round(np.pi / (2 * Z_), 2) == 1.63)
w_ = lambda z, k: z * np.exp(-z) * z**k * np.exp(-z * 3.0)
for n_ in (0, 5):
    check("mixed posterior", abs(quad(lambda z: z * w_(z, n_), 0, np.inf)[0] / quad(w_, 0, np.inf, args=(n_,))[0] - (n_ + 2) / 4) < 1e-9)
m1_ = quad(lambda z: (3 * z) * z * np.exp(-z), 0, np.inf)[0]
m2_ = quad(lambda z: (3 * z + 9 * z**2) * z * np.exp(-z), 0, np.inf)[0]
check("mixed moments", abs(m1_ - 6) < 1e-8 and abs(m2_ - m1_**2 - 24) < 1e-7)

for y_, u_, lam_ in ((1.0, 2.0, 0.96), (2.0, 1.0, 0.63), (0.5, 1.0, 1.39)):
    f_ = y_ / np.sqrt(2 * np.pi * u_**3) * np.exp(-(y_ - u_) ** 2 / (2 * u_))
    S_ = ndtr((y_ - u_) / np.sqrt(u_)) - np.exp(2 * y_) * ndtr((-y_ - u_) / np.sqrt(u_))
    check("update example", round(f_ / S_, 2) == lam_)

# --- 独立検証の指摘への対応で書いた式 ---------------------------------
# 例題16.5(2): gamma は 1/2 から 1/3 へ単調に下がる
s_ = solve_ivp(lambda t, z: [1 - 2 * z[0] - 3 * z[0] ** 2], (0, 3), [0.5], rtol=1e-12, atol=1e-13, t_eval=np.linspace(0, 3, 150))
check("riccati monotone", np.all(np.diff(s_.y[0]) < 0) and s_.y[0, -1] > 1 / 3 and s_.y[0, -1] - 1 / 3 < 1e-5)
# 例題16.3: 付表の補間値
check("update table", abs(ndtr(-1 / np.sqrt(2)) - 0.23975) < 1e-5 and abs(ndtr(-3 / np.sqrt(2)) - 0.01695) < 5e-6
      and round(0.23975 - 7.3891 * 0.01695, 4) == 0.1145)
# 例16.24: t=0 でのハザード比の対数の傾きは -(mu1^2-mu0^2)/2
sl_ = (np.log(haz(0.03, 1.5) / haz(0.03, 0.5)) - np.log(haz(0.02, 1.5) / haz(0.02, 0.5))) / 0.01
check("HR slope at 0", abs(sl_ + 1.0) < 2e-3, sl_)


# 演習D1: 開き角 pi/m では鏡像の和が厳密な解。n=1 の項の漸近式と比べる
def wedge_images(t, r0, th0, m, n=1200):
    om = np.pi / m
    R = r0 + 9 * np.sqrt(t)
    xr, wr = np.polynomial.legendre.leggauss(n)
    r = (xr + 1) * R / 2
    wr = wr * R / 2
    xa, wa = np.polynomial.legendre.leggauss(80)
    th = (xa + 1) * om / 2
    wa = wa * om / 2
    rr, tt = r[:, None], th[None, :]
    p = 0.0
    for j in range(m):
        for sign, ang in ((1, th0 + 2 * j * om), (-1, -th0 + 2 * j * om)):
            p = p + sign * np.exp(-(rr**2 + r0**2 - 2 * rr * r0 * np.cos(tt - ang)) / (2 * t))
    return np.sum(wr[:, None] * wa[None, :] * rr * p) / (2 * np.pi * t)


from scipy.special import gamma as Gam  # noqa: E402

for m_ in (1, 2, 3, 4):
    t_, r0_, th0_ = 400.0, 1.0, 0.37 * np.pi / m_
    nu_w = m_
    asym = 4 / np.pi * np.sin(nu_w * th0_) * Gam(nu_w / 2 + 1) / Gam(nu_w + 1) * (r0_**2 / (2 * t_)) ** (nu_w / 2)
    ex = wedge_images(t_, r0_, th0_, m_)
    check(f"wedge tail m={m_}", abs(ex / asym - 1) < 5e-3, (ex, asym))

# 演習D2: 出口別のラプラス変換 (有限差分) と、C=lim g e^{m gamma}
v_, d_, L_ = 0.9, 0.35, 1.0
for s0 in (0.5, 3.0):
    N = 2000
    hh = L_ / N
    main = -1 / hh**2 - s0
    up_ = 0.5 / hh**2 + v_ / (2 * hh)
    lo_ = 0.5 / hh**2 - v_ / (2 * hh)
    A_ = sp.diags([np.full(N - 2, lo_), np.full(N - 1, main), np.full(N - 2, up_)], [-1, 0, 1], format="csc")
    gm_ = np.sqrt(v_**2 + 2 * s0)
    i_ = round(d_ / hh) - 1
    for name_, rhs0, ex in (("low", (0, -lo_), np.exp(-v_ * d_) * np.sinh(gm_ * (L_ - d_))),
                            ("high", (N - 2, -up_), np.exp(v_ * (L_ - d_)) * np.sinh(gm_ * d_))):
        b_ = np.zeros(N - 1)
        b_[rhs0[0]] = rhs0[1]
        check(f"D2 laplace {name_} s={s0}", abs(splu(A_).solve(b_)[i_] - ex / np.sinh(gm_ * L_)) < 1e-6)
for d2, Cex in ((0.35, np.exp(-v_ * 0.35)), (0.65, np.exp(v_ * 0.35)), (0.5, 2 * np.cosh(v_ * 0.5))):
    gm_ = np.sqrt(v_**2 + 2 * 2000.0)
    g_ = (np.exp(-v_ * d2) * np.sinh(gm_ * (1 - d2)) + np.exp(v_ * (1 - d2)) * np.sinh(gm_ * d2)) / np.sinh(gm_)
    check(f"D2 constant d={d2}", abs(g_ * np.exp(min(d2, 1 - d2) * gm_) / Cex - 1) < 1e-6)
# 断面: a2/a1
x0_, ell_, tau_ = 0.3, 1.0, 0.4
a_ = lambda n: np.sin(n * np.pi * x0_ / ell_) * np.exp(-tau_ * n * n)
check("D2 a2/a1", abs(a_(2) / a_(1) - 2 * np.cos(np.pi * x0_) * np.exp(-3 * tau_)) < 1e-12)

print(f"checks: {N_CHECK}, failed: {len(FAIL)} {FAIL}")
sys.exit(1 if FAIL else 0)
