"""第9章の本文と解答の数値・恒等式・反例の検算。

本文の式を写すだけにせず、別の方法（数値積分、常微分方程式、差分で解いた
分布の方程式、最適化、厳密なガウス推移の積）で同じ値が出ることを確かめる。
一つでも合わなければ非0で終わる。乱数は使わない。
"""
import numpy as np
from scipy import integrate, optimize

N_OK = 0


def ok(cond, name):
    global N_OK
    assert cond, name
    N_OK += 1


def close(a, b, rtol=1e-6, atol=0.0, name=""):
    ok(abs(a - b) <= rtol * abs(b) + atol, f"{name}: {a} != {b}")


kT = 4.14e-21
g, kap = 9.42e-9, 1.0e-6
tk = g / kap
D = kT / g
close(tk, 9.42e-3, name="tau_kappa")
close(np.sqrt(kT / kap), 64.3e-9, 1e-3, name="eq sd")

# ---- 引かれる罠：平均と分散を、差の過程の常微分方程式と2重積分で ----
v, tf = 10e-6, 0.1
sol = integrate.solve_ivp(lambda t, y: [-y[0] / tk - v, -kap * v * y[0], y[0] / tk * 0 + (v + (-y[0] / tk - v)) ** 2],
                          (0, tf), [0.0, 0.0, 0.0], rtol=1e-11, atol=1e-30)
mW_ode = sol.y[1, -1]
mW = g * v**2 * (tf - tk * (1 - np.exp(-tf / tk)))
close(mW_ode, mW, 1e-7, name="mean work")
close(mW / kT, 20.6, 3e-3, name="example work in kT")
# 熱：-gamma ∫(d<X>/dt)^2 と ΔU - W
mQ_int = -g * sol.y[2, -1]
mY = sol.y[0, -1]
close(kap * mY**2 / 2 - mW, mQ_int, 1e-6, name="mean heat two ways")
close(-mQ_int / kT, 19.5, 5e-3, name="example heat")
close(kap * mY**2 / 2 / kT, 1.07, 5e-3, name="example stored")


def var_factor(lamdot, T, tau, n=4000):
    """∫∫ s(t)s(u) exp(-|t-u|/tau) を台形でなく中点則で。"""
    h = T / n
    t = (np.arange(n) + 0.5) * h
    s = lamdot(t)
    K = np.exp(-np.abs(t[:, None] - t[None, :]) / tau)
    return h * h * s @ K @ s


tau = 1.0
for T in (0.3, 2.0, 5.0):
    num = var_factor(lambda t: np.ones_like(t), T, tau)
    close(num, 2 * tau * (T - tau * (1 - np.exp(-T / tau))), 1e-5, name="var one-way")
# 行って戻る
for t1 in (0.3, 1.0, 4.0):
    a = t1 / tau
    num = var_factor(lambda t: np.where(t < t1, 1.0, -1.0), 2 * t1, tau)
    meanW = 2 * (t1 - tau * (1 - np.exp(-a))) - tau * (1 - np.exp(-a)) ** 2  # 単位 gamma v^2
    close(num / (2 * tau), meanW, 2e-5, name="out and back var")
    s2 = integrate.solve_ivp(lambda t, y: [-y[0] / tau - (1 if t < t1 else -1),
                                           -(1 if t < t1 else -1) * y[0] / tau],
                             (0, 2 * t1), [0, 0], rtol=1e-10, atol=1e-12, max_step=t1 / 200)
    close(s2.y[1, -1], meanW, 1e-4, name="out and back mean")

# ---- クルックス：正規の仕事分布の比 ----
for mu in (0.5, 2.0, 7.0):
    for w in (-3.0, 0.4, 5.0):
        lp = lambda x: -(x - mu) ** 2 / (4 * mu)
        close(lp(w) - lp(-w), w, 1e-12, 1e-12, name="crooks gaussian")

# ---- 最小散逸：離散化した制御を最適化する（本文の式を使わない） ----
for T in (0.2, 1.0, 5.0):
    n = 80
    h = T / n
    e = np.exp(-h)  # tau=1, kappa=1, gamma=1

    def work(lam):  # lam: 各区間の一定の位置。区間の初めに跳び、最後に 1 へ跳ぶ
        m, prev, W = 0.0, 0.0, 0.0
        for x in lam:
            W += 0.5 * ((m - x) ** 2 - (m - prev) ** 2)
            m = x + (m - x) * e
            prev = x
        W += 0.5 * ((m - 1.0) ** 2 - (m - prev) ** 2)
        return W

    # 2次形式なので、値の差分から係数を作って連立一次方程式を解く
    I = np.eye(n)
    w0 = work(np.zeros(n))
    wi = np.array([work(I[i]) for i in range(n)])
    wm = np.array([work(-I[i]) for i in range(n)])
    lin = (wi - wm) / 2
    H = np.empty((n, n))
    for i in range(n):
        for j in range(i, n):
            H[i, j] = H[j, i] = work(I[i] + I[j]) - wi[i] - wi[j] + w0 if i != j else wi[i] + wm[i] - 2 * w0
    lam = np.linalg.solve(H, -lin)
    best = work(lam)
    close(best, 1 / (T + 2), 1e-2, name=f"optimal work T={T}")
    ok(best >= 1 / (T + 2) - 1e-12, "discrete cannot beat bound")
    close(lam[0], 1 / (T + 2), 8e-2, name="initial jump")
    close(1 - lam[-1], 1 / (T + 2), 8e-2, name="final jump")
# 一定の速さ
close((1 / 1.0**2) * (1.0 - (1 - np.exp(-1.0))), np.exp(-1), name="linear at tf=tau")
close((1 / 3) / np.exp(-1), 0.906, 1e-3, name="ratio 0.906")
close((1 / (4 + 2)) / ((4 - 1 + np.exp(-4)) / 16), 0.884, 2e-3, name="ratio tf=4tau")

# ---- 境界の反例：区間[0,1]、力なし、p=2(1+x)/3 ----
p = lambda x: 2 * (1 + x) / 3
J = -2 / 3  # D=1
ok(abs(integrate.quad(p, 0, 1)[0] - 1) < 1e-12, "normalized")
prod = integrate.quad(lambda x: J**2 / p(x), 0, 1)[0]
close(prod, 2 / 3 * np.log(2), name="boundary production")
bnd = J * ((np.log(p(1)) + 1) - (np.log(p(0)) + 1))
close(bnd, -prod, name="boundary term cancels")

# ---- 直線の上の広がる粒：Σ = k(v^2/D + 1/(2t)) ----
vv, DD, t = 1.3, 0.7, 0.9


def S(t):
    s2 = 2 * DD * t
    q = lambda x: np.exp(-(x - vv * t) ** 2 / (2 * s2)) / np.sqrt(2 * np.pi * s2)
    return integrate.quad(lambda x: -q(x) * np.log(q(x) + 1e-300), vv * t - 12, vv * t + 12)[0]


dS = (S(t + 1e-4) - S(t - 1e-4)) / 2e-4
# 熱：力 f = gamma v。-Q/T = f <dX>/(kT) = v^2/D
close(dS + vv**2 / DD, vv**2 / DD + 1 / (2 * t), 1e-5, name="free line production")


# ---- 環：定常密度の積分表示を、差分で解いた定常解と比べる ----
def ring_ops(n, L, D, F):
    """周期境界の保存形の生成行列（指数型の流れ）。dp/dt = A p"""
    h = L / n
    A = np.zeros((n, n))
    for i in range(n):
        j = (i + 1) % n
        xm = (i + 0.5) * h + 0.5 * h
        d = F(xm % L) * h / D  # D*beta*F = F (kT=gamma=1 なら D=1)
        Bp = d / (np.expm1(d)) if abs(d) > 1e-10 else 1 - d / 2
        Bm = Bp + d
        rij = D / h**2 * Bm  # i -> j
        rji = D / h**2 * Bp  # j -> i
        A[j, i] += rij
        A[i, i] -= rij
        A[i, j] += rji
        A[j, j] -= rji
    return A


L, f, A0 = 2 * np.pi, 0.8, 1.5
U = lambda x: -A0 * np.cos(x)
F = lambda x: -A0 * np.sin(x) + f
V = lambda x: U(x) - f * x
raw = lambda x: np.exp(-V(x)) * integrate.quad(lambda y: np.exp(V(y)), x, x + L)[0]
Nn = integrate.quad(raw, 0, L)[0]
pss = lambda x: raw(x) / Nn
Jss = (1 - np.exp(-f * L)) / Nn
for x in (0.3, 2.0, 5.1):
    h = 1e-5
    close(F(x) * pss(x) - (pss(x + h) - pss(x - h)) / (2 * h), Jss, 1e-5, name="ring current")
    close(pss(x + L), pss(x), 1e-8, name="ring periodic")
n = 400
M = ring_ops(n, L, 1.0, F)
w, vec = np.linalg.eig(M)
pn = np.real(vec[:, np.argmin(abs(w))])
pn = pn / pn.sum() * n / L
xc = (np.arange(n) + 0.5) * L / n
ok(np.max(abs(pn - np.array([pss(x + 0.0) for x in xc]))) < 3e-3, "ring stationary vs finite difference")
sig = integrate.quad(lambda x: Jss**2 / pss(x), 0, L)[0]
close(sig, f * L * Jss, 1e-7, name="ring Sigma = f L J / T")

# ---- 波多野・佐々：重みつきの分布の方程式を差分で解いて、全重みが1か ----
n = 100
h = L / n
xc = (np.arange(n) + 0.5) * h
lam = lambda t: 0.5 + 1.5 * np.sin(np.pi * t / 2) ** 2  # 力の大きさ f を操作
Ff = lambda t: (lambda x: -A0 * np.sin(x) + lam(t))


def pss_num(t):
    M = ring_ops(n, L, 1.0, Ff(t))
    M = M.copy()
    M[0, :] = h
    rhs = np.zeros(n)
    rhs[0] = 1
    return np.linalg.solve(M, rhs)


def jac_hs(t, gg):
    e = 1e-5
    dPhi = -(np.log(pss_num(t + e)) - np.log(pss_num(t - e))) / (2 * e)
    return ring_ops(n, L, 1.0, Ff(t)) - np.diag(dPhi)


res = integrate.solve_ivp(lambda t, gg: jac_hs(t, gg) @ gg, (0, 1.0), pss_num(0), method="BDF",
                          jac=jac_hs, rtol=1e-7, atol=1e-10)
close(res.y[:, -1].sum() * h, 1.0, 1e-4, name="Hatano-Sasa total weight")
ok(np.max(abs(res.y[:, -1] - pss_num(1.0))) < 1e-3, "weighted density stays stationary density")

# ---- ジャルジンスキー：2つの谷の位置エネルギーで、重みつきの分布を解く ----
nx = 240
x = np.linspace(-3, 3, nx)
h = x[1] - x[0]
Ux = lambda x, l: (x**2 - 1) ** 2 - l * x
lam = lambda t: 2 * t


def Amat(t):
    A = np.zeros((nx, nx))
    for i in range(nx - 1):
        d = -(Ux(x[i + 1], lam(t)) - Ux(x[i], lam(t)))  # F h / kT
        Bp = d / np.expm1(d) if abs(d) > 1e-10 else 1 - d / 2
        rij, rji = (Bp + d) / h**2, Bp / h**2
        A[i + 1, i] += rij
        A[i, i] -= rij
        A[i, i + 1] += rji
        A[i + 1, i + 1] -= rji
    return A


Z = lambda t: np.exp(-Ux(x, lam(t))).sum() * h
g0 = np.exp(-Ux(x, 0)) / Z(0)
res = integrate.solve_ivp(lambda t, q: Amat(t) @ q + 2 * x * q, (0, 0.7), g0, method="BDF",
                          jac=lambda t, q: Amat(t) + np.diag(2 * x),
                          rtol=1e-8, atol=1e-12)  # -beta dU/dt = +2x
close(res.y[:, -1].sum() * h, Z(0.7) / Z(0), 2e-4, name="Jarzynski double well")

# ---- 初期分布を外した反例 ----
a, s2 = 1.2, 2.0  # beta=kappa=1
val = integrate.quad(lambda y: np.exp(-y**2 / (2 * s2)) / np.sqrt(2 * np.pi * s2)
                     * np.exp(-(a * a / 2 - a * y)), -40, 40)[0]
close(val, np.exp(a * a / 2 * (s2 - 1)), 1e-8, name="wrong initial")
# 正しい初期分布と急な切り替え（ばねの強さ）
close(integrate.quad(lambda y: np.exp(-y**2 / 2) / np.sqrt(2 * np.pi) * np.exp(-1.5 * y**2), -30, 30)[0],
      0.5, name="stiffness switch")
close(np.log(2), 0.693, 1e-3, name="log2")

# ---- フィードバックの反例：W = -kappa x0^2/2 の平均 ----
close(integrate.quad(lambda y: -y**2 / 2 * np.exp(-y**2 / 2) / np.sqrt(2 * np.pi), -30, 30)[0], -0.5,
      name="feedback mean")


# ---- 熱力学的不確定性関係 ----
# 緩和の反例：比 (1+e^{-u})/2
for u in (0.1, 1.0, 3.0):
    a, s2 = 0.7, 1.0
    mean = -a * (1 - np.exp(-u))
    var = 2 * s2 * (1 - np.exp(-u))
    kl = lambda m: m * m / (2 * s2)
    Sig = kl(a) - kl(a * np.exp(-u))
    close(var * Sig / (2 * mean**2), (1 + np.exp(-u)) / 2, 1e-12, name="TUR counterexample")
# 環で一定の力：等号
close((2 * 0.7 * 3.0) * (3.0 * 1.3**2 / 0.7), 2 * (1.3 * 3.0) ** 2, 1e-12, name="TUR equality")

# 回る罠：厳密なガウス推移を細かく刻んだ共分散の和で分散を出す
th, om, Dr, T = 1.0, 0.8, 1.0, 3.0
s2 = Dr / th


def rot_var(n):
    """J = Σ (x1 Δx2 - x2 Δx1)（中点と同じ値）の分散をガウスの4次モーメントで。"""
    h = T / n
    c, s = np.cos(om * h), np.sin(om * h)
    R = np.exp(-th * h) * np.array([[c, -s], [s, c]])
    pw = [np.eye(2)]
    for _ in range(n):
        pw.append(pw[-1] @ R)
    # Z=(X_0..X_n), J = Z' Q Z
    m = 2 * (n + 1)
    C = np.zeros((m, m))
    for i in range(n + 1):
        for j in range(i + 1):
            C[2 * i:2 * i + 2, 2 * j:2 * j + 2] = s2 * pw[i - j]
            C[2 * j:2 * j + 2, 2 * i:2 * i + 2] = s2 * pw[i - j].T
    Q = np.zeros((m, m))
    S_ = np.array([[0.0, 1.0], [-1.0, 0.0]])  # x' S y = x1 y2 - x2 y1
    for i in range(n):
        Q[2 * i:2 * i + 2, 2 * i + 2:2 * i + 4] += S_ / 2
        Q[2 * i + 2:2 * i + 4, 2 * i:2 * i + 2] += S_.T / 2
    QC = Q @ C
    return np.trace(QC), 2 * np.trace(QC @ QC)


mean, var = rot_var(600)
close(mean, 2 * om * s2 * T, 5e-3, name="rot mean")
var_th = 4 * th * s2**2 * T + 4 * om**2 * s2**2 * (T / th - (1 - np.exp(-2 * th * T)) / (2 * th**2))
close(var, var_th, 1e-2, name="rot var")
ok(var_th * (2 * om**2 * T / th) >= 2 * (2 * om * s2 * T) ** 2, "rot TUR")

# ---- ばねの強さをゆっくり変える：分散の方程式と近似式 ----
for T in (100.0, 400.0):
    k0, k1 = 1.0, 4.0
    k = lambda t: k0 + (k1 - k0) * t / T
    kd = (k1 - k0) / T
    r = integrate.solve_ivp(lambda t, y: [-2 * k(t) * y[0] + 2, kd * y[0] / 2], (0, T), [1.0, 0.0],
                            method="BDF", rtol=1e-11, atol=1e-13)
    diss = r.y[1, -1] - 0.5 * np.log(k1 / k0)
    approx = integrate.quad(lambda t: kd**2 / (4 * k(t) ** 3), 0, T)[0]
    close(diss, approx, 5 / T, name="slow stiffness")
    bound = (k1**-0.5 - k0**-0.5) ** 2 / T
    ok(approx >= bound, "thermodynamic length bound")

# ---- ジャルジンスキー推定量 ----
close(np.exp(6), 403.43, 1e-4, name="e6")
close(20.0855**2, 403.43, 1e-4, name="e3 squared")
ok((403.43 - 1) / (2 * 2013) < 0.1 <= (403.43 - 1) / (2 * 2012), "n=2013")
close((np.exp(10) - 1), 22025, 1e-3, name="Var Y s=5")
# n=2 の偏りを数値積分で（正規の W、s=1）
s = 1.0
z, wz = np.polynomial.hermite_e.hermegauss(120)
wz = wz / wz.sum()
W = s + np.sqrt(2 * s) * z
Y = np.exp(-W)
b1 = wz @ W
b2 = -sum(wz[i] * (wz @ np.log((Y[i] + Y) / 2)) for i in range(len(z)))
ok(b1 > b2 > 0, "bias decreases")
close(b1, s, 1e-10, name="n=1 bias")

# ---- 演習の数値 ----
# A1
g1, k1, v1, t1, kt1 = 1.0e-8, 1.0e-6, 2.0e-6, 0.21, 4.0e-21
W1 = g1 * v1**2 * (t1 - g1 / k1 * (1 - np.exp(-t1 * k1 / g1)))
close(W1 / kt1, 2.0, 1e-6, name="A1 mean")
# A2
close(kt1 / (g1 / k1), 4.0e-19, 1e-12, name="A2 rate")
# A3
g3, f3 = 1.0e-8, 1.0e-13
close(f3 / g3, 1.0e-5, name="A3 v")
close(f3**2 / g3 / (kt1), 250.0, 1e-9, name="A3 rate")
# B5
close((1.0e-6) ** 2 / 5.0e-13, 2.0, name="B5")
# 本文の例：RNA の引き算
close(110.3 - 23.8 - 23.7, 62.8, 1e-9, name="RNA")

# 本文の例：v=3 um/s の平均の仕事と、仕事が負になる確率
from scipy.stats import norm

mu = g * (3e-6) ** 2 * (0.1 - tk * (1 - np.exp(-0.1 / tk))) / kT
close(mu, 1.86, 3e-3, name="mean work v=3")
close(norm.cdf(-np.sqrt(mu / 2)), 0.17, 2e-2, name="P(W<0)")

# 演習 B1(2)：a=1 の往復と、同じ速さで時間 2 tau の片道（単位 gamma v^2 tau）
close(2 * (1 - (1 - np.exp(-1))) - (1 - np.exp(-1)) ** 2, 0.336, 2e-3, name="B1 out and back")
close(2 - (1 - np.exp(-2)), 1.135, 1e-3, name="B1 one way")

# 演習 B2：生成率を数値積分した全生成（tau_kappa=1、単位 k_B）
for r0 in (0.3, 2.5):
    rt = lambda t: 1 + (r0 - 1) * np.exp(-2 * t)
    total = integrate.quad(lambda t: (1 - rt(t)) ** 2 / rt(t), 0, 40)[0]
    close(total, (r0 - 1 - np.log(r0)) / 2, 1e-8, name="B2 total production")

# 演習 D1：X1 だけからの下限（theta=D=1、z=sin kX1）。真の値 2 omega^2 以下
for om, k, ref in ((0, 0.95, 0.0), (1, 0.8, 0.050), (3, 0.95, 1.64), (10, 0.95, 28.5)):
    V = (1 - np.exp(-2 * k * k)) / 2
    Tz = integrate.quad(lambda t: np.exp(-k * k) * np.sinh(k * k * np.exp(-t) * np.cos(om * t)),
                        0, 40, limit=800)[0]
    low = max(V / np.sqrt(Tz) - np.sqrt(k * k * (1 + np.exp(-2 * k * k)) / 2), 0) ** 2
    ok(low <= 2 * om**2 + 1e-12, "D1 bound below truth")
    close(low, ref, 2e-2, 1e-12, name=f"D1 bound omega={om}")

print(f"check_ch09: all {N_OK} assertions passed")
