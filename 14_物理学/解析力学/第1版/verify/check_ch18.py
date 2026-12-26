"""第18章の本文と解答の数値・恒等式・反例を確かめる。不一致なら非0で終わる。乱数は固定の種で恒等式の点を選ぶだけ。"""
import sys

import numpy as np
import sympy as sp
from scipy.integrate import quad, solve_ivp
from scipy.linalg import solve_continuous_lyapunov, expm
from scipy.optimize import brentq, minimize

rng = np.random.default_rng(20261226)
FAIL = []


def check(name, cond):
    if not bool(cond):
        FAIL.append(name)
        print("NG", name)


def close(a, b, tol=1e-6):
    return abs(a - b) <= tol * max(1.0, abs(b))


J = np.array([[0.0, -1.0], [1.0, 0.0]])

# 1. WKB の次数ごとの展開は恒等式（1次元と2次元の具体例）
e = sp.symbols("e", positive=True)
x, y, t = sp.symbols("x y t")
X = [x, y]
b = [x - x**3 - y, sp.sin(x) + x * y]
a = sp.Matrix([[2 + x**2, x * y / 3], [x * y / 3, 1 + y**2]])
S = x**2 * y + sp.cos(x + t) + y**2 * t
rho = sp.exp(-S / e)
fp = -sum(sp.diff(b[i] * rho, X[i]) for i in range(2)) + e / 2 * sum(sp.diff(a[i, j] * rho, X[i], X[j]) for i in range(2) for j in range(2))
lhs = -e * (sp.diff(rho, t) - fp) / rho  # = dS/dt - (右辺)
dS = [sp.diff(S, v) for v in X]
H = sum(b[i] * dS[i] for i in range(2)) + sum(dS[i] * a[i, j] * dS[j] for i in range(2) for j in range(2)) / 2
o1 = sum(sp.diff(b[i], X[i]) for i in range(2)) + sum(sp.diff(a[i, j], X[i]) * dS[j] for i in range(2) for j in range(2)) \
    + sum(a[i, j] * sp.diff(S, X[i], X[j]) for i in range(2) for j in range(2)) / 2
o2 = sum(sp.diff(a[i, j], X[i], X[j]) for i in range(2) for j in range(2))
resid = sp.lambdify((x, y, t, e), lhs - (sp.diff(S, t) + H - e * o1 + e**2 / 2 * o2))
for _ in range(5):
    pt = rng.uniform(-0.8, 0.8, 3)
    check("wkb identity", abs(resid(*pt, 0.7)) < 1e-9)

# 2. 二重井戸の固有値と固有ベクトルの傾き
for xs, lam, slope in [(-1, 2, 4), (0, 1, -2), (1, 2, 4)]:
    B = 1 - 3 * xs**2
    M = np.array([[B, 1.0], [0.0, -B]])
    w, v = np.linalg.eig(M)
    check("eig", np.allclose(sorted(w.real), [-lam, lam]))
    k = np.argmax(np.abs(v[1]))
    check("slope", close(v[1, k] / v[0, k], slope))

# 3. 時間を選べる最小の費用：固定時間の最小値を T について下げると幾何学的な値になる（b=-x, a=1）
yv = 1.3
IT = [yv**2 / (1 - np.exp(-2 * T)) for T in (1, 2, 4, 8)]
check("OU monotone", all(np.diff(IT) < 0) and close(IT[-1], yv**2, 1e-5))
# 曲がった曲線で、時刻の付け方を総当たりに近い最小化して A と比べる（b=Ax, c=2）
A = np.array([[-1.0, -2.0], [2.0, -1.0]])
lam = (np.arange(200) + 0.5) / 200
gam = np.stack([lam, 0.5 * np.sin(np.pi * lam)], 1)
dgam = np.stack([np.ones_like(lam), 0.5 * np.pi * np.cos(np.pi * lam)], 1)
bv = gam @ A.T
nb, ng = np.linalg.norm(bv, axis=1), np.linalg.norm(dgam, axis=1)
geo = np.mean(ng * nb - np.sum(dgam * bv, 1))


def f_tau(logtau):
    tau = np.exp(logtau)
    val = np.mean(ng**2 / (2 * tau) + tau * nb**2 / 2 - np.sum(dgam * bv, 1))
    grad = (-ng**2 / (2 * tau) + tau * nb**2 / 2) / len(tau)
    return val, grad


res = minimize(f_tau, np.zeros(200), jac=True, method="L-BFGS-B", options={"ftol": 1e-15, "gtol": 1e-12})
check("geometric action", close(res.fun, geo, 1e-6) and res.fun >= geo - 1e-12)

# 4. 反例 b=1: V(y)=0 (y>=0), 2|y| (y<0)。離散化の総当たりで
for target, val in [(1.0, 0.0), (-1.0, 2.0)]:
    best = min(0.5 * (target / T - 1) ** 2 * T for T in np.linspace(0.01, 50, 500000))
    check("cex b=1", abs(best - val) < 2e-3)
check("H(0,-1)", close(1 * (-1) + 0.5, -0.5))

# 5. 分解と対称性 H(x, grad V - p) = H_*(x, p)
for _ in range(20):
    z, p = rng.normal(size=2), rng.normal(size=2)
    c = 1.7
    gU = np.array([z[0]**3 - z[0], z[1]])
    g = 2 * gU
    ell = c * J @ gU
    bb = -0.5 * g + ell
    bs = -0.5 * g - ell
    Hf = lambda d, q: d @ q + 0.5 * q @ q
    check("HJ", abs(Hf(bb, g)) < 1e-10)
    check("reflection", close(Hf(bb, g - p), Hf(bs, p)))

# 6. D が場所による例
xx = 3.0
val = quad(lambda s: 2 * s / (1 + s * s), 0, xx)[0]
check("log10", close(val, np.log(10)) and close(val, 2.302585, 1e-5))

# 7. 回る系の費用を、解を数値積分して作用を積分して確かめる
for c in (2.0, 0.7):
    Ac = np.array([[-1.0, -c], [c, -1.0]])
    xs = np.array([1.0, 0.0])
    f1 = lambda s: 0.5 * np.sum(((2 * np.eye(2)) @ (expm((Ac + 2 * np.eye(2)) * s) @ xs)) ** 2)
    f2 = lambda s: 0.5 * np.sum((2 * Ac @ (expm(Ac * s) @ xs)) ** 2)
    check("climb cost", close(quad(f1, -40, 0)[0], 1.0, 1e-7))
    check("reversed cost", close(quad(f2, 0, 40)[0], 1 + c * c, 1e-7))
check("e-10,e-50", close(1 / 0.1, 10) and close(5 / 0.1, 50))

# 8. 線形の系の相空間
for _ in range(5):
    M = rng.normal(size=(3, 3))
    M -= (np.max(np.linalg.eigvals(M).real) + 0.5) * np.eye(3)
    Q = rng.normal(size=(3, 3))
    am = Q @ Q.T + np.eye(3)
    Sig = solve_continuous_lyapunov(M, -am)
    P = np.linalg.inv(Sig)
    Ham = np.block([[M, am], [np.zeros((3, 3)), -M.T]])
    V0 = np.vstack([np.eye(3), P])
    check("unstable subspace", np.allclose(Ham @ V0, V0 @ (-Sig @ M.T @ P)))

# 9. 位置と速度の系：登り道を運動方程式の数値積分で作り、作用を積分する
m, gam_, sig = 1.3, 0.5, 0.8
dU = lambda u: u**3 - u  # U=(u^2-1)^2/4, x_s=-1
U = lambda u: (u * u - 1) ** 2 / 4
yw = (-0.6, 0.2)


def damped(s, z):
    u, du, cost = z
    acc = (-gam_ * du - dU(u)) / m
    # 逆回し psi(t)=u(S-t): 速度 -du, 加速度 acc
    force = m * acc + gam_ * (-du) + dU(u)
    return [du, acc, force**2 / (2 * sig**2)]


sol = solve_ivp(damped, (0, 80), [yw[0], -yw[1], 0.0], rtol=1e-11, atol=1e-13)
E = 0.5 * m * yw[1] ** 2 + U(yw[0])
check("damped goes to -1", abs(sol.y[0, -1] + 1) < 1e-6)
check("underdamped cost", close(sol.y[2, -1], 2 * gam_ / sig**2 * E, 1e-7))
# 別の道（直接の最小化）でも下界を下回らない
Tm, N = 12.0, 240
h = Tm / N


def cost_q(q):
    z = np.concatenate([[-1.0, -1.0], q, [yw[0] - h * yw[1], yw[0]]])
    v = (z[2:] - z[:-2]) / (2 * h)
    acc = (z[2:] - 2 * z[1:-1] + z[:-2]) / h**2
    r = m * acc + gam_ * v + dU(z[1:-1])
    return np.sum(r * r) * h / (2 * sig**2)


s = np.linspace(0, 1, N - 2)
r1 = minimize(cost_q, -1 + (yw[0] + 1) * s**3, method="BFGS", options={"maxiter": 4000, "gtol": 1e-7})
bound = 2 * gam_ / sig**2 * E
print("underdamped discrete min", round(r1.fun, 4), "theory", round(bound, 4))
check("underdamped min", abs(r1.fun - bound) / bound < 0.03)
check("barrier cex", U(0) - U(-1) == 0.25 and U(1) - U(-1) == 0)

# 10. OM：二重井戸の定数の道
db = lambda z: 1 - 3 * z * z
check("OM ratio", db(0) == 1 and db(-1) == -2 and close(np.exp(-0.5 * db(-1) * 4) / np.exp(-0.5 * db(0) * 4), np.exp(6)))
check("e6", close(np.exp(6), 403.4, 1e-3))

# 11. 化学反応：p の差の級数、例の指数
d = -0.5
pC, pF = np.log(3.0), 1.0
check("series", close(pC - pF, sum(-2 * d**k / k for k in range(3, 80, 2)), 1e-12))
check("A3 numbers", abs((pC - pF) - 0.0986) < 1e-4 and abs(-(2 / 3) * d**3 - (2 / 5) * d**5 - 0.0958) < 1e-4)
SC = quad(np.log, 1, 3)[0]
SF = quad(lambda s: 2 * (s - 1) / (s + 1), 1, 3)[0]
check("Poisson S", close(SC, 3 * np.log(3) - 2) and close(SF, 4 - 4 * np.log(2)) and abs(SC - 1.296) < 5e-4 and abs(SF - 1.2274) < 5e-4)
check("ratio 900", 850 < np.exp(100 * (SC - SF)) < 1000)
# C2
SC2 = quad(lambda s: np.log(3 / (1 + s)), 0, 2)[0]
SF2 = quad(lambda s: 2 * (2 - s) / (4 + s), 0, 2)[0]
check("C2", close(SC2, 2 - np.log(3)) and close(SF2, 12 * np.log(1.5) - 4))
print("C2 S", SC2, SF2, "ratio", np.exp(100 * (SC2 - SF2)))


# 平均絶滅時間の厳密な和（出生死滅）と指数の比較
def logT(Om, n0):
    N = int(12 * Om)
    n = np.arange(1, N + 1)
    lamn = 3.0 * n
    mun = n * (1 + n / Om)
    # E_{1}T = sum_k (1/mu_k) prod_{j<k} lam_j/mu_j
    logterm = np.concatenate([[0], np.cumsum(np.log(lamn[:-1] / mun[:-1]))]) - np.log(mun)
    m_ = logterm.max()
    return m_ + np.log(np.exp(logterm - m_).sum())


slope = (logT(400, 1) - logT(200, 1)) / 200
print("C2 exact slope", slope, "S_C", SC2)
check("C2 slope", abs(slope - SC2) < 0.01)

# 12. 2つの深さの違う谷
U2 = lambda z: z**4 / 4 - z**3 / 3 - z**2
check("U values", close(U2(-1), -5 / 12) and close(U2(2), -8 / 3))


def Vfrom(x0, z):
    """1次元の勾配系の準ポテンシャル：上る区間の長さだけ 2 dU を足す。"""
    s = np.linspace(x0, z, 40001)
    dUs = np.diff(U2(s))
    return 2 * np.sum(dUs[dUs > 0])


for z in [-2.0, -1.3, -0.5, 0.0, 0.7, 1.5, 2.0, 2.6]:
    phi = 2 * (U2(z) - U2(2))
    glued = min(4.5 + Vfrom(-1, z), Vfrom(2, z))
    check(f"glue {z}", abs(phi - glued) < 1e-6)
check("V(-1,2)", abs(Vfrom(-1, 2) - 5 / 6) < 1e-6)

# 追加の演習 18-B5：一定の流れ b=(1,0) の準ポテンシャル r - y1
for y1, y2 in [(0.0, 1.0), (-0.7, 0.4), (1.2, -0.5)]:
    r = np.hypot(y1, y2)
    p1, p2 = y1 / r - 1, y2 / r
    check("B5 H=0", abs(p1 + 0.5 * (p1**2 + p2**2)) < 1e-12)
    N = 200
    s_ = np.linspace(0, 1, N + 1)
    v = np.array([y1, y2]) / r  # 最適な道は速さ 1、時間 r
    check("B5 action", close(0.5 * np.sum((v - np.array([1.0, 0.0])) ** 2) * r, r - y1))

# 追加の演習 18-C3：組み立てた道の作用が gamma/(2 sigma^2) に近づく（m=1, gamma=0.5, sigma=1）
gm, dl = 0.5, 1e-3
Ud = lambda u: (u * u - 1) ** 2 / 4
dU = lambda u: u**3 - u
t_ = np.linspace(0, 1, 2001)
def cubic_action(c0, c1, c2, c3):
    q = c0 + c1 * t_ + c2 * t_**2 + c3 * t_**3
    qd = c1 + 2 * c2 * t_ + 3 * c3 * t_**2
    qdd = 2 * c2 + 6 * c3 * t_
    f = (qdd + gm * qd + dU(q)) ** 2 / 2
    return float(np.sum(f[1:] + f[:-1]) * (t_[1] - t_[0]) / 2)
climb = 2 * gm * (Ud(dl) - Ud(1.0))
bridge = cubic_action(-dl, 0.0, 6 * dl, -4 * dl)
damp = solve_ivp(lambda t, z: [z[1], -gm * z[1] - dU(z[0])], (0, 80), [dl, 0.0], rtol=1e-10, atol=1e-12)
z, zd = damp.y[0, -1], damp.y[1, -1]
last = cubic_action(z, zd, 3 * (1 - z) - 2 * zd, -2 * (1 - z) + zd)
check("C3 converge", abs(z - 1) < 1e-3 and abs(zd) < 1e-3)
check("C3 total", abs(climb + bridge + last - gm / 2) < 1e-4)

# 13. 演習の数値
th, sg = 0.7, 1.4
Tx, yy = 1.1, 0.9
xt = lambda s: yy * np.sinh(th * s) / np.sinh(th * Tx)
vt = lambda s: yy * th * np.cosh(th * s) / np.sinh(th * Tx)
I_num = quad(lambda s: (vt(s) + th * xt(s)) ** 2 / (2 * sg**2), 0, Tx)[0]
I_T = lambda T: th * yy**2 / (sg**2 * (1 - np.exp(-2 * th * T)))
check("B4 I", close(I_num, I_T(Tx)))
Hs = 0.5 * (vt(0.4) ** 2 - (th * xt(0.4)) ** 2) / sg**2
check("B4 H", close(Hs, th**2 * yy**2 / (2 * sg**2 * np.sinh(th * Tx) ** 2)))
check("B4 dI/dT", close((I_T(Tx + 1e-5) - I_T(Tx - 1e-5)) / 2e-5, -Hs))
check("A1 action", close(quad(lambda s: 0.5 * sg**2 * (2 * th * 2 * np.exp(th * (s - 1)) / sg**2) ** 2,
                             1 + np.log(0.5 / 2) / th, 1)[0], th * (4 - 0.25) / sg**2))
check("A2", close(2 * ((0 - 0) - (0.25 - 0.5)), 0.5) and close(0.5 / 0.05, 10) and abs(np.exp(-10) - 4.54e-5) < 1e-7)

# C1
B = np.array([[-1.0, 3.0], [0.0, -2.0]])
Sg = solve_continuous_lyapunov(B, -np.eye(2))
check("C1 Sigma", np.allclose(Sg, [[1.25, 0.25], [0.25, 0.25]]))
Pm = np.linalg.inv(Sg)
check("C1 V", np.allclose(Pm, [[1, -1], [-1, 5]]))
check("C1 climb matrix", np.allclose(B + Pm, [[0, 2], [-1, 3]]))
xs = np.array([0.0, 1.0])
rev = quad(lambda s: 0.5 * np.sum((2 * B @ expm(B * s) @ xs) ** 2), 0, 40)[0]
cl = quad(lambda s: 0.5 * np.sum((Pm @ expm((B + Pm) * s) @ xs) ** 2), -40, 0)[0]
check("C1 costs", close(rev, 5.0, 1e-7) and close(cl, 2.5, 1e-7))

# D1
wp = lambda z: 0.05 + 2.5 * z * z / (1 + z * z)
F = lambda z: wp(z) - z
ra, rb, rc = brentq(F, 0.01, 0.1), brentq(F, 0.2, 1.0), brentq(F, 1.0, 3.0)
print("D1 roots", ra, rb, rc)
for r0, sgn in [(ra, -1), (rb, 1), (rc, -1)]:
    check("D1 stability", np.sign((F(r0 + 1e-6) - F(r0 - 1e-6))) == sgn)
out = {}
for name, start in [("low", ra), ("high", rc)]:
    sc = quad(lambda z: np.log(z / wp(z)), start, rb)[0]
    sf = quad(lambda z: 2 * (z - wp(z)) / (z + wp(z)), start, rb)[0]
    out[name] = (sc, sf, np.log(10) / (sc - sf))
    print("D1", name, sc, sf, "Omega for factor 10:", np.log(10) / (sc - sf))
check("D1 order", all(v[0] > v[1] > 0 for v in out.values()))

print("FAILED:" if FAIL else "all checks passed", FAIL if FAIL else "")
sys.exit(1 if FAIL else 0)
