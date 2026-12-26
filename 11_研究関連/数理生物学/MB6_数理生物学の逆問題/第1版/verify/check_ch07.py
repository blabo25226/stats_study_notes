"""第7章の本文と解答の数値・恒等式・反例の検算（乱数を使わない）。不一致なら非0で終わる。"""
import itertools
import math
import sys

import numpy as np
from scipy.integrate import dblquad, quad, solve_ivp
from scipy.linalg import expm
from scipy.optimize import brentq
from scipy.stats import norm, poisson

FAIL = []


def ok(name, cond):
    if not cond:
        FAIL.append(name)
        print("NG", name)


def close(name, a, b, tol=1e-9):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok(name, np.allclose(a, b, rtol=tol, atol=tol))


# --- 区間平均の増分の共分散：カーネル積分による別経路 ---
def avg_cov(i, j, D, w):
    """X=W。区間 [iD-w,iD] の平均と [jD-w,jD] の平均の共分散 = 二重積分 min(s,t)/w^2。"""
    a, b, c, d = i * D - w, i * D, j * D - w, j * D
    f = lambda t, s: min(s, t)
    return dblquad(f, a, b, lambda s: c, lambda s: d, epsabs=1e-12, epsrel=1e-12)[0] / w**2


for D, w in [(1.0, 1.0), (1.0, 0.4), (0.5, 0.2)]:
    idx = range(2, 6)
    C = np.array([[avg_cov(i, j, D, w) for j in idx] for i in idx])
    T = np.diff(np.eye(4), axis=0)
    R = T @ C @ T.T
    close("expo R0", R[0, 0], D - w / 3, 1e-6)
    close("expo R1", R[0, 1], w / 6, 1e-6)
    close("expo R2", R[0, 2], 0, 1e-6)
# 分散 (9n-1)/(9n^2)
for n in (5, 100):
    M = (2 / 3) * np.eye(n) + (1 / 6) * (np.eye(n, k=1) + np.eye(n, k=-1))
    close("var naive", 2 * np.trace(M @ M) / n**2, (9 * n - 1) / (9 * n**2))
    Sig = (5 / 6) * np.eye(n) + (1 / 12) * (np.eye(n, k=1) + np.eye(n, k=-1))
    if n == 100:
        close("misspec", np.trace(np.linalg.solve(M, Sig)) / n, 1.3647, 1e-4)
close("track10", 1 - 10 / 90, 8 / 9)
close("A1", 2.6 / (1 - 0.2 / 1.5), 3.0)
close("A2", [1 + (4.2 / 3 - 1) / 0.2, 3 / 0.2], [3, 15])

# --- 情報量の単調性（正規の格子、誤差あり） ---
def info(times, s2, tau2, h=1e-5):
    t = np.array(times)
    base = lambda s: s * np.minimum.outer(t, t) + tau2 * np.eye(len(t))
    S = base(s2)
    dS = (base(s2 + h) - base(s2 - h)) / (2 * h)
    A = np.linalg.solve(S, dS)
    return 0.5 * np.trace(A @ A)


coarse = [k / 4 for k in range(1, 5)]
fine = [k / 8 for k in range(1, 9)]
ok("info monotone", info(fine, 1.0, 0.1) >= info(coarse, 1.0, 0.1))

# --- レポーター：閉じた式と行列指数関数・微分方程式の数値解 ---
def psi(a, D):
    return D if a == 0 else (1 - math.exp(-a * D)) / a


for th, de, ka, mu, sg, D in [(1.3, 0.4, 2.0, 5.0, 0.7, 0.8), (0.5, 0.0, 1.0, 0.0, 1.0, 0.5), (0.7, 2.5, 0.3, -1.0, 2.0, 1.2)]:
    A = np.array([[-th, 0], [ka, -de]])
    g = lambda s: (math.exp(-de * s) - math.exp(-th * s)) / (th - de)
    Phi = np.array([[math.exp(-th * D), 0], [ka * g(D), math.exp(-de * D)]])
    close("expm", expm(A * D), Phi)
    c = [mu * (1 - math.exp(-th * D)), th * mu * ka * (psi(de, D) - psi(th, D)) / (th - de)]
    sol = solve_ivp(lambda t, z: A @ z + np.array([th * mu, 0]), (0, D), [0, 0], rtol=1e-12, atol=1e-14)
    close("c", c, sol.y[:, -1], 1e-8)
    Q = sg**2 * np.array([
        [psi(2 * th, D), ka * (psi(th + de, D) - psi(2 * th, D)) / (th - de)],
        [ka * (psi(th + de, D) - psi(2 * th, D)) / (th - de),
         ka**2 * (psi(2 * de, D) - 2 * psi(th + de, D) + psi(2 * th, D)) / (th - de) ** 2]])
    Sg = np.diag([sg**2, 0.0])
    sol = solve_ivp(lambda t, p: (A @ p.reshape(2, 2) + p.reshape(2, 2) @ A.T + Sg).ravel(), (0, D), np.zeros(4), rtol=1e-12, atol=1e-14)
    close("Q", Q, sol.y[:, -1].reshape(2, 2), 1e-7)
    ok("Q22>0", Q[1, 1] > 0)
# delta=0 で PR9 命題6.12 の Q_XJ
th, D = 0.9, 0.6
ph = math.exp(-th * D)
close("QXJ", (psi(th, D) - psi(2 * th, D)) / th, (1 - ph) ** 2 / (2 * th**2))

# カルマンの尤度と、同時正規密度（Y の共分散行列を直接作る）の一致
th, de, ka, mu, sg, D, tau = 1.0, 0.3, 2.0, 4.0, 1.5, 0.5, 0.2
A = np.array([[-th, 0], [ka, -de]])
v = sg**2 / (2 * th)
V = ka**2 * v / (de * (th + de))
Ps = np.array([[v, ka * v / (th + de)], [ka * v / (th + de), V]])
ms = np.array([mu, ka * mu / de])
close("lyap", A @ Ps + Ps @ A.T + np.diag([sg**2, 0]), np.zeros((2, 2)))
close("stat mean", A @ ms + np.array([th * mu, 0]), [0, 0])
ok("Ps pd", np.linalg.det(Ps) > 0)
close("det Ps", np.linalg.det(Ps), ka**2 * v**2 * th / (de * (th + de) ** 2))
Phi = expm(A * D)
Q = Ps - Phi @ Ps @ Phi.T
y = np.array([ms[1] + 1.0, ms[1] - 0.5, ms[1] + 0.3, ms[1] + 2.0])
m, P, ll = ms.copy(), Ps.copy(), 0.0
c = ms - Phi @ ms
for yi in y:
    mp, Pp = Phi @ m + c, Phi @ P @ Phi.T + Q
    S = Pp[1, 1] + tau**2
    vv = yi - mp[1]
    ll += norm.logpdf(vv, 0, math.sqrt(S))
    K = Pp[:, 1] / S
    m, P = mp + K * vv, Pp - np.outer(K, K) * S


def f(u, th, de):
    if th == de:
        return (1 + th * u) * math.exp(-th * u)
    return (th * math.exp(-de * u) - de * math.exp(-th * u)) / (th - de)


t = np.arange(1, 5) * D
Sig = np.array([[V * f(abs(a - b), th, de) for b in t] for a in t]) + tau**2 * np.eye(4)
r = y - ms[1]
close("kalman=joint", ll, -0.5 * (4 * math.log(2 * math.pi) + np.linalg.slogdet(Sig)[1] + r @ np.linalg.solve(Sig, r)))
# 定常の自己共分散を行列指数関数からも
for u in (0.0, 0.4, 2.0):
    close("autocov", (expm(A * u) @ Ps)[1, 1], V * f(u, th, de))
    close("autocov th=de", f(u, 0.7, 0.7), f(u, 0.7, 0.7 + 1e-7), 1e-5)
close("ratio", (V / (ka * mu / de) ** 2) / (v / mu**2), de / (th + de))
close("ratio ex", [0.1 / 1.1, 10 / 11], [1 / 11, 10 / 11])
for w in (0.0, 0.7, 3.0):
    spec = 2 * quad(lambda u: V * f(u, th, de), 0, np.inf, weight="cos", wvar=w)[0] if w else 2 * quad(lambda u: V * f(u, th, de), 0, np.inf)[0]
    close("spectrum", spec, ka**2 / (de**2 + w**2) * sg**2 / (th**2 + w**2), 1e-6)

# --- 識別：漸化式、行列式、復元 ---
for th, de in [(1.0, 0.3), (0.3, 1.0), (0.8, 0.8), (2.0, 5.0)]:
    D = 0.7
    z1, z2 = math.exp(-de * D), math.exp(-th * D)
    fk = [f(k * D, th, de) for k in range(6)]
    p1, p2 = z1 + z2, z1 * z2
    for k in range(4):
        close("recurr", fk[k + 2], p1 * fk[k + 1] - p2 * fk[k])
        det = fk[k] * fk[k + 2] - fk[k + 1] ** 2
        ref = -(th * D) ** 2 * z1 ** (2 * k + 2) if th == de else (th / (th - de)) * (-de / (th - de)) * p2**k * (z1 - z2) ** 2
        close("det", det, ref, 1e-8)
    V0, tau2 = 2.5, 0.4
    gam = [V0 + tau2] + [V0 * fk[k] for k in range(1, 5)]
    Mx = np.array([[gam[2], -gam[1]], [gam[3], -gam[2]]])
    q1, q2 = np.linalg.solve(Mx, [gam[3], gam[4]])
    close("recover p", [q1, q2], [p1, p2], 1e-7)
    close("recover V", (q1 * gam[1] - gam[2]) / q2, V0, 1e-6)
    roots = np.sort(np.real(np.roots([1, -q1, q2])))
    close("recover rates", roots, np.sort([z1, z2]), 1e-4)
    # 入れ替えの不変性
    kap, mu, sg = 2.0, 3.0, 1.1
    mean = lambda th, de, mu: kap * mu / de
    var = lambda th, de: kap**2 * sg**2 / (2 * th * de * (th + de))
    close("swap", [mean(th, de, mu), var(th, de)], [mean(de, th, mu * th / de), var(de, th)])
# theta=delta: (1,-1,-mu/theta0,0) の向きでは平均と自己共分散が1次で変わらない
def law(th, de, mu):
    a = [2.0 * mu / de, 2.0**2 * 1.1**2 / (2 * th * de * (th + de))]
    for u in (0.3, 1.0, 2.5):
        f = (1 + th * u) * math.exp(-th * u) if th == de else (th * math.exp(-de * u) - de * math.exp(-th * u)) / (th - de)
        a.append(a[1] * f)
    return np.array(a)


t0, mu0, h = 0.8, 3.0, 1e-4
d1 = (law(t0 + h, t0 - h, mu0 - h * mu0 / t0) - law(t0 - h, t0 + h, mu0 + h * mu0 / t0)) / (2 * h)
ok("theta=delta null direction", np.max(np.abs(d1)) < 1e-5)
close("theta=delta swap pair", law(t0 + 0.1, t0 - 0.1, mu0), law(t0 - 0.1, t0 + 0.1, mu0 * (t0 + 0.1) / (t0 - 0.1)))
# オイラー近似でも tau=0 の予測誤差の分散 S_i は i>=2 で (kappa*Delta)^2 sigma^2 Delta 以上
th, de, kap, sg, D = 1.0, 0.5, 1.5, 0.7, 0.2
F = np.array([[1 - th * D, 0.0], [kap * D, 1 - de * D]])
P = np.eye(2)
H = np.array([0.0, 1.0])
for i in range(1, 8):
    Pp = F @ P @ F.T + np.diag([sg**2 * D, 0.0])
    S = H @ Pp @ H
    ok("euler S_i", S > 0 if i == 1 else S >= (kap * D) ** 2 * sg**2 * D * (1 - 1e-9))
    K = Pp @ H / S
    P = Pp - np.outer(K, H @ Pp)
# R0=0 の分散の立ち上がり
th, de, kap, sg = 1.0, 3.0, 1.5, 1.0
v = sg**2 / (2 * th)
tt = 1e-3
var_t = kap**2 * v * dblquad(lambda r, s: math.exp(-de * (tt - s) - de * (tt - r) - th * abs(s - r)), 0, tt, lambda s: 0, lambda s: tt, epsabs=1e-16)[0]
ok("R0=0 var", abs(var_t / tt**2 / (kap**2 * v) - 1) < 0.01)

# --- 薄化：全列挙 ---
def moments_thin(pN, qs):
    pts = {}
    for n, pn in pN.items():
        for q, pq in qs.items():
            for y in range(n + 1):
                pts[y] = pts.get(y, 0) + pn * pq * math.comb(n, y) * q**y * (1 - q) ** (n - y)
    m = sum(y * p for y, p in pts.items())
    return m, sum((y - m) ** 2 * p for y, p in pts.items())


pN = {0: 0.1, 2: 0.3, 7: 0.4, 9: 0.2}
qs = {0.2: 0.5, 0.7: 0.5}
EN = sum(n * p for n, p in pN.items())
FN = sum((n - EN) ** 2 * p for n, p in pN.items()) / EN
Eq = sum(q * p for q, p in qs.items())
Eq2 = sum(q * q * p for q, p in qs.items())
m, va = moments_thin(pN, qs)
close("thin mean", m, Eq * EN)
close("thin fano", va / m - 1, Eq2 / Eq * (FN - 1) + (Eq2 - Eq**2) / Eq * EN)
close("thin 5", 0.1 * (5 - 1) + 1, 1.4)
# 独立性を外す反例
m = 0.5 * 1 * 1 + 0.5 * 3 * (1 / 3)
close("indep cex", [m, (1 + 1 / 3) / 2, 2], [1, 2 / 3, 2])
# B4
pN = {k: poisson.pmf(k, 10) for k in range(80)}
m, va = moments_thin(pN, {0.1: 0.5, 0.3: 0.5})
close("B4", [m, va, va / m], [2, 3, 1.5])

# --- 前向き計算：全経路の総当たりと比較 ---
P = np.array([[0.8, 0.2], [0.4, 0.6]])
p0 = np.array([2 / 3, 1 / 3])
g = {1: np.array([0.1, 0.8]), 0: np.array([0.9, 0.2])}


def brute(obs):
    tot = 0.0
    for path in itertools.product(range(2), repeat=len(obs) + 1):
        pr = p0[path[0]]
        for i, o in enumerate(obs):
            pr *= P[path[i], path[i + 1]] * g[o][path[i + 1]]
        tot += pr
    return tot


close("hmm", brute((1, 1, 0)), 0.07872)
close("hmm A3", brute((0, 1)), 67 / 375)
al = p0.copy()
post = []
for o in (1, 1, 0):
    a = g[o] * (al @ P)
    al = a / a.sum()
    post.append(al[1])
close("posterior", post, [0.8, 26 / 29, 3.24 / 14.76])
# 遷移行列の式と生成行列の指数関数
kon, koff, D = 0.7, 1.4, 0.9
pi1, lam = kon / (kon + koff), math.exp(-(kon + koff) * D)
Pm = np.array([[1 - pi1 * (1 - lam), pi1 * (1 - lam)], [(1 - pi1) * (1 - lam), pi1 + (1 - pi1) * lam]])
close("P", expm(np.array([[-kon, kon], [koff, -koff]]) * D), Pm)
# 共分散の式
g0, g1 = 0.1, 0.8
st = np.array([1 - pi1, pi1])
gv = np.array([g0, g1])
E2 = sum(st[i] * Pm[i, j] * gv[i] * gv[j] for i in range(2) for j in range(2))
close("cov Y", E2 - (st @ gv) ** 2, (g1 - g0) ** 2 * pi1 * (1 - pi1) * lam)

# --- スナップショット、過渡の出生死滅 ---
def cme_bd(k, d, t, N=80):
    Qm = np.zeros((N, N))
    for n in range(N):
        if n + 1 < N:
            Qm[n, n + 1] = k
        if n > 0:
            Qm[n, n - 1] = d * n
        Qm[n, n] = -Qm[n].sum()
    return expm(Qm * t)[0]


k, d = 4 * math.log(2) / 0.5, math.log(2)
for t, mean in [(1, 4), (2, 6)]:
    p = cme_bd(k, d, t)
    close("bd", p[:20], poisson.pmf(np.arange(20), mean), 1e-6)
close("B2", k, 5.545, 1e-3)
# 共通環境の反例
for n in (2, 10, 100):
    close("shared env", np.var([1]) + (np.ones((n, n)) + np.eye(n)).sum() / n**2, 1 + 1 / n)
# 代謝の標識
for delta, T in [(0.5, 2.0)]:
    k = 3.0
    sol = solve_ivp(lambda t, z: [-delta * z[0], k - delta * z[1]], (0, T), [k / delta, 0], rtol=1e-11, atol=1e-13)
    close("label", sol.y[0, -1] / sol.y[:, -1].sum(), math.exp(-delta * T), 1e-8)
close("C2", -math.log(0.3) / 2, 0.602, 1e-3)

# --- 細胞内と細胞間 ---
def split(C0, C1, C2, D):
    ph = (C1 - C2) / (C0 - C1)
    vU = (C0 - C1) / (1 - ph)
    return C0 - vU, vU, -math.log(ph) / D, ph


close("B3", split(10, 7, 5.5, 2)[:3], [4, 6, math.log(2) / 2])
close("B3b", 10 - 3 / (1 - 0.7), 0)
vz, vu, _, ph = split(3, 2, 1.68, 1)
close("mixed", [ph, vu, vz], [0.32, 1 / 0.68, 3 - 1 / 0.68])
C = [1 + 2 * (0.8**k + 0.2**k) / 2 for k in range(3)]
close("mixed C", C, [3, 2, 1.68])
# 検出限界：切断の平均、打ち切りの尤度方程式
lam, ell = 1.7, 0.5
num = quad(lambda x: x * lam * math.exp(-lam * x), ell, np.inf)[0] / math.exp(-lam * ell)
close("trunc mean", num, ell + 1 / lam)
xs, n = np.array([0.9, 2.0, 0.7]), 8
m, S = len(xs), xs.sum()
score = lambda L: m / L - S + (n - m) * ell / math.expm1(L * ell)
root = brentq(score, 1e-6, 100)
ll = lambda L: m * math.log(L) - L * S + (n - m) * math.log1p(-math.exp(-L * ell))
ok("censor max", ll(root) > max(ll(root * 0.99), ll(root * 1.01)))
# B5
s2 = 1.6 - 0.4
close("B5", [s2, s2 * 0.6 / 6 + 0.2], [1.2, 0.32])
for w in (0.3, 1.0):
    close("B5 id", s2 * (1 - w / 3) + 2 * (s2 * w / 6 + 0.2), 1.6)
# AR(1) 極限（PR9 定理6.10）
x = 0.5
phi1 = (1 - math.exp(-x)) ** 2 / (2 * (x - 1 + math.exp(-x)))
close("theta_a", -math.log(phi1) / 0.5, 0.6387, 1e-4)

if FAIL:
    print("FAILED", FAIL)
    sys.exit(1)
print("check_ch07: all passed")

# --- 追加した例題と命題 ---
FAIL2 = []
th, de = math.log(2), 2 * math.log(2)
A = np.array([[-th, 0.0], [1.0, -de]])
Sg = np.diag([1.0, 0.0])
sol = solve_ivp(lambda t, p: (A @ p.reshape(2, 2) + p.reshape(2, 2) @ A.T + Sg).ravel(), (0, 1), np.zeros(4), rtol=1e-12, atol=1e-14)
Q = sol.y[:, -1].reshape(2, 2)
close("ex Q", Q, [[0.5411, 0.1735], [0.1735, 0.0782]], 2e-3)
S = Q[1, 1] + 0.01
K = Q[:, 1] / S
close("ex m1", K * 0.5, [0.983, 0.443], 2e-3)
close("ex P1", Q - np.outer(Q[:, 1], Q[:, 1]) / S, [[0.200, 0.020], [0.020, 0.0089]], 5e-4)
close("ex Phi", expm(A)[1, 0], 0.3607, 1e-3)
# 重み付き平均の分散
th, de = 1.3, 0.4
val = dblquad(lambda s, r: math.exp(-de * (s + r) - th * abs(s - r)), 0, 80, lambda r: 0, lambda r: r, epsabs=1e-11)[0] * 2
close("weight var", de**2 * val, de / (de + th), 1e-6)
# 三角形の重み
close("tri", [2 * quad(lambda x: x * x, 0, 1)[0], quad(lambda x: (1 - x) * x, 0, 1)[0]], [2 / 3, 1 / 6])
# HMM の数値
close("hmm num", [0.1 + 0.7 * 0.3, 0.49 * 0.3 * 0.7 * 0.4, -math.log(0.4) * 0.3, -math.log(0.4) * 0.7], [0.31, 0.04116, 0.2749, 0.6414], 1e-3)
# 回転する OU
J = np.array([[0.0, -1.0], [1.0, 0.0]])
for c in (0.0, 1.7, -4.0):
    A = -np.eye(2) + c * J
    close("rot lyap", A + A.T + 2 * np.eye(2), np.zeros((2, 2)))
    u = 0.6
    R = np.array([[math.cos(c * u), -math.sin(c * u)], [math.sin(c * u), math.cos(c * u)]])
    close("rot cov", expm(A * u), math.exp(-u) * R)
    close("alias", expm((-np.eye(2) + (c + 2 * math.pi / u) * J) * u), expm(A * u), 1e-9)
# 組み合わせた例題
k_q, d = 4 * math.log(2), math.log(2)
close("combo", [k_q * (1 - math.exp(-d)) / d, k_q * (1 - math.exp(-2 * d)) / d], [2, 3])
if FAIL:
    print("FAILED", FAIL)
    sys.exit(1)
print("check_ch07 (additions): all passed")

# --- Van Loan、占有割合、数値の例 ---
rng_A = np.array([[-1.0, 0.0], [2.0, -0.4]])
S = np.diag([0.7, 0.0])
D = 0.8
M = np.block([[-rng_A, S], [np.zeros((2, 2)), rng_A.T]])
E = expm(M * D)
Phi = E[2:, 2:].T
close("vl Phi", Phi, expm(rng_A * D))
sol = solve_ivp(lambda t, p: (rng_A @ p.reshape(2, 2) + p.reshape(2, 2) @ rng_A.T + S).ravel(), (0, D), np.zeros(4), rtol=1e-12, atol=1e-14)
close("vl Q", Phi @ E[:2, 2:], sol.y[:, -1].reshape(2, 2), 1e-8)
for k, w in [(0.3, 1.0), (4.0, 2.0)]:
    val = dblquad(lambda s, r: math.exp(-k * abs(s - r)), 0, w, lambda r: 0, lambda r: r)[0] * 2 / w**2
    close("occupancy", val, 2 * (k * w - 1 + math.exp(-k * w)) / (k * w) ** 2, 1e-8)
close("OU avg var x=1", 2 * math.exp(-1), 0.736, 1e-3)
close("rv numbers", [1 + 2 * 100 * 0.01, 1 + 2 * 10**4 * 0.01], [3, 201])
if FAIL:
    print("FAILED", FAIL)
    sys.exit(1)
print("check_ch07 (additions2): all passed")

# --- レポーターを X とみなした速さ ---
th, de, D = 1.0, 0.1, 0.5
fD = (th * math.exp(-de * D) - de * math.exp(-th * D)) / (th - de)
close("wrong f", fD, 0.9895, 1e-4)
ta = -math.log(fD) / D
close("wrong theta", [ta, th / ta], [0.021, 47.5], 2e-2)
ok("below min", ta < min(th, de))
for a, b, u in [(2.0, 0.7, 0.9), (0.5, 3.0, 2.0)]:
    conv = math.exp(-a * u) + quad(lambda x: a * math.exp(-a * x) * math.exp(-b * (u - x)), 0, u)[0]
    close("hypo surv", conv, (a * math.exp(-b * u) - b * math.exp(-a * u)) / (a - b))
    small = 1e-4
    fs = (a * math.exp(-b * small) - b * math.exp(-a * small)) / (a - b)
    close("small D", -math.log(fs) / small, a * b * small / 2, 1e-3)
if FAIL:
    print("FAILED", FAIL)
    sys.exit(1)
print("check_ch07 (additions3): all passed")

# --- 2回測る例題の最尤推定：数値の最大化と比較 ---
from scipy.optimize import minimize
for Y in [np.array([[1.0, 1.4], [3.0, 2.5], [0.2, 0.6], [2.2, 2.0]]), np.array([[1.0, 3.0], [2.5, 0.8], [1.2, 2.9]])]:
    n = len(Y)
    Mc, dc = Y.mean(1), Y[:, 0] - Y[:, 1]
    S, T = ((Mc - Mc.mean()) ** 2).sum(), (dc**2).sum()
    if S / n >= T / (4 * n):
        s2, t2 = S / n - T / (4 * n), T / (2 * n)
    else:
        s2, t2 = 0.0, S / n + T / (4 * n)

    def nll(z):
        mu, a, b = z
        C = a * np.ones((2, 2)) + b * np.eye(2)
        r = Y - mu
        return 0.5 * (n * np.linalg.slogdet(C)[1] + np.sum(r @ np.linalg.inv(C) * r))

    res = minimize(nll, [Mc.mean(), 0.5, 0.5], bounds=[(None, None), (0, None), (1e-6, None)], method="L-BFGS-B", options={"ftol": 1e-15, "gtol": 1e-10})
    close("rep2", [res.x[1], res.x[2]], [s2, t2], 1e-4)
if FAIL:
    print("FAILED", FAIL)
    sys.exit(1)
print("check_ch07 (additions4): all passed")

# --- 復元の数値例と反例 ---
th, de = 2 * math.log(2), math.log(2)
fk = [(th * math.exp(-de * k) - de * math.exp(-th * k)) / (th - de) for k in range(4)]
close("recover ex f", fk[1:], [0.75, 0.4375, 0.234375])
close("recover ex p", np.linalg.solve([[fk[1], -fk[0]], [fk[2], -fk[1]]], [fk[2], fk[3]]), [0.75, 0.125])
close("info split", [1 / 1.0, 2 / 10], [1, 0.2])
if FAIL:
    print("FAILED", FAIL)
    sys.exit(1)
print("check_ch07 (additions5): all passed")
