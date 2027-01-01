"""第26章の本文と解答の数値・恒等式を、式を写すのとは別の方法で確かめる（乱数は固定した行列の生成だけ）。"""
import sys
from statistics import NormalDist

import numpy as np

PHI = NormalDist()
fails = []


def check(name, ok):
    print(("PASS " if ok else "FAIL ") + name)
    if not ok:
        fails.append(name)


def kernel_eig(K, n=1200):
    t = (np.arange(n) + 0.5) / n
    vals, vecs = np.linalg.eigh(K(t[:, None], t[None, :]) / n)
    return t, vals[::-1], vecs[:, ::-1] * np.sqrt(n)


# 1. min の核: 固有値・固有関数・トレース・打ち切り誤差
t, vals, vecs = kernel_eig(np.minimum)
k = np.arange(1, 7)
om = (k - 0.5) * np.pi
check("BM eigenvalues", np.allclose(vals[:6], 1 / om**2, rtol=1e-3))
E = np.sqrt(2) * np.sin(np.outer(t, om))
overlap = np.abs(np.sum(vecs[:, :6] * E, axis=0)) / len(t)
check("BM eigenfunctions", np.all(overlap > 1 - 1e-6))
check("BM trace (matrix)", abs(vals.sum() - 0.5) < 1e-6)
for N in (1, 2, 10, 100):
    j = np.arange(N + 1, 2_000_001)
    tail = np.sum(1 / ((j - 0.5) * np.pi) ** 2) + 1 / (np.pi**2 * 2_000_000)
    check(f"tail bounds N={N}", 1 / (np.pi**2 * (N + 1)) <= tail <= 1 / (np.pi**2 * N))

# 2. 最良性: ランダムな正規直交系では誤差が固有値の尾以上
rng = np.random.default_rng(2600)
M = t.size
Kmat = np.minimum(t[:, None], t[None, :]) / M
for N in (1, 3, 8):
    F, _ = np.linalg.qr(rng.standard_normal((M, N)))
    err = np.trace(Kmat) - np.trace(F.T @ Kmat @ F)
    check(f"best approx N={N}", err >= vals[N:].sum() - 1e-12)
one = np.ones(M) / np.sqrt(M)
err1 = np.trace(Kmat) - one @ Kmat @ one
check("B4 constant error", abs(err1 - 1 / 6) < 1e-5)
check("B4 KL one-term error smaller", abs((vals[1:].sum()) - (0.5 - 4 / np.pi**2)) < 1e-5 and vals[1:].sum() < err1)

# 3. ブラウン橋
_, bv, _ = kernel_eig(lambda s, u: np.minimum(s, u) - s * u)
kk = np.arange(1, 6)
check("bridge eigenvalues", np.allclose(bv[:5], 1 / (kk * np.pi) ** 2, rtol=1e-3))
check("bridge trace", abs(bv.sum() - np.mean(t * (1 - t))) < 1e-6)

# 4. det の式と不等式（相関のある2次元をガウス求積で）
x, w = np.polynomial.hermite_e.hermegauss(80)
w = w / w.sum()
X1, X2 = np.meshgrid(x, x, indexing="ij")
W = np.outer(w, w)
for _ in range(5):
    A = rng.standard_normal((2, 2))
    Q = A @ A.T / 2
    L = np.linalg.cholesky(Q)
    Y = np.stack([L[0, 0] * X1, L[1, 0] * X1 + L[1, 1] * X2])
    val = np.sum(W * np.exp(-0.5 * np.sum(Y**2, axis=0)))
    d = np.linalg.det(np.eye(2) + Q)
    check("det formula", abs(val - d**-0.5) < 1e-6 and d >= 1 + np.trace(Q))

# 5. キャメロン・マーティン密度（2次元に切って積分）
q = np.array([1.0, 0.25])
h = np.array([0.6, -0.4])
u = np.array([0.7, 1.3])
x1, x2 = np.sqrt(q[0]) * X1, np.sqrt(q[1]) * X2
rho = np.exp(h[0] * x1 / q[0] + h[1] * x2 / q[1] - 0.5 * np.sum(h**2 / q))
check("CM density integrates to 1", abs(np.sum(W * rho) - 1) < 1e-10)
lhs = np.sum(W * rho * np.exp(1j * (u[0] * x1 + u[1] * x2)))
direct = np.sum(W * np.exp(1j * (u[0] * (x1 + h[0]) + u[1] * (x2 + h[1]))))  # X+h の平均をとる
check("CM characteristic functional", abs(lhs - direct) < 1e-10)
# C1: 検定の水準と検出力（格子の上で密度を足し合わせる）
g = np.linspace(-9, 9, 3001)
d = g[1] - g[0]
G1, G2 = np.meshgrid(g, g, indexing="ij")
norm_h = np.sqrt(np.sum(h**2 / q))
Tstat = (h[0] * G1 / q[0] + h[1] * G2 / q[1]) / norm_h
for alpha in (0.1, 0.01):
    z = PHI.inv_cdf(1 - alpha)
    for mean, target in ((0 * h, alpha), (h, 1 - PHI.cdf(z - norm_h))):
        dens = np.exp(-0.5 * ((G1 - mean[0]) ** 2 / q[0] + (G2 - mean[1]) ** 2 / q[1])) / (2 * np.pi * np.sqrt(q.prod()))
        check("C1 level/power", abs(np.sum(dens[Tstat > z]) * d * d - target) < 2e-3)

# 6. ブラウン運動の H_Q: 座標を数値積分で作る
s = (np.arange(200000) + 0.5) / 200000
om = (np.arange(1, 401) - 0.5) * np.pi
coef = lambda f: np.array([np.mean(f * np.sqrt(2) * np.sin(o * s)) for o in om])
hk = coef(np.minimum(s, 0.5))
check("|min(t,1/2)|^2 = 1/2", abs(np.sum(om**2 * hk**2) - 0.5) < 2e-3)
hk = coef(s)
e1 = np.sqrt(2) * np.sin(om)
check("h=t: h_k/q_k = e_k(1)", np.allclose(om[:50] ** 2 * hk[:50], e1[:50], atol=1e-4))
ha = coef(np.minimum(s, 0.3))
check("h=min(t,a): h_k/q_k = e_k(a)", np.allclose(om[:50] ** 2 * ha[:50], np.sqrt(2) * np.sin(om[:50] * 0.3), atol=1e-4))

# 7. 差分法の定常値: リアプノフ方程式を直接解く
for m in (1, 2, 5, 9):
    dx = 1 / (m + 1)
    A = -(np.eye(m, k=1) + np.eye(m, k=-1) - 2 * np.eye(m)) / dx**2
    I = np.eye(m)
    Sig = np.linalg.solve(np.kron(A, I) + np.kron(I, A), (I / dx).ravel()).reshape(m, m)
    check(f"FD stationary m={m}", abs(dx * np.trace(Sig) - (1 - dx**2) / 12) < 1e-12)
j = np.arange(1, 1_000_001)
check("heat trace 1/12", abs(np.sum(1 / (2 * (j * np.pi) ** 2)) + 1 / (2 * np.pi**2 * 1e6) - 1 / 12) < 1e-9)

# 8. OU の分散: 積分を数値で
mu, gam, x0, tt = 3.0, 1.7, 0.4, 0.8
ss = (np.arange(100000) + 0.5) / 100000 * tt
var = gam * np.mean(np.exp(-2 * mu * (tt - ss))) * tt
check("OU variance", abs(var - gam * (1 - np.exp(-2 * mu * tt)) / (2 * mu)) < 1e-8)
v0 = gam / (2 * mu)
check("OU invariance", abs(np.exp(-2 * mu * tt) * v0 + var - v0) < 1e-8)

# 9. C2: 指数モーメントと4次モーメント
y = np.linspace(-40, 40, 800001)
dy = y[1] - y[0]
phi = np.exp(-y**2 / 2) / np.sqrt(2 * np.pi)
q2 = np.array([0.5, 0.2])
eps = 0.6  # 2*eps*max q < 1
val = np.prod([np.sum(np.exp(eps * qi * y**2) * phi) * dy for qi in q2])
check("C2 exp moment", abs(val - np.prod((1 - 2 * eps * q2) ** -0.5)) < 1e-6)
val4 = np.sum(W * (q2[0] * X1**2 + q2[1] * X2**2) ** 2)
check("C2 fourth moment", abs(val4 - (q2.sum() ** 2 + 2 * np.sum(q2**2))) < 1e-10)

# 10. 例題26.1: 階数2の共分散を離散化して固有値を求める
t2, rv, _ = kernel_eig(lambda a, b: 1 + a * b)
check("rank2 eigenvalues", np.allclose(rv[:2], [(4 + 13**0.5) / 6, (4 - 13**0.5) / 6], rtol=1e-6) and abs(rv.sum() - 4 / 3) < 1e-6)

# 11. 定常分布の H_Q: 座標を数値積分で作る
x = s
for f, target in ((np.sin(np.pi * x), 2 * np.mean((np.pi * np.cos(np.pi * x)) ** 2)),):
    hk = np.array([np.mean(f * np.sqrt(2) * np.sin(m * np.pi * x)) for m in range(1, 60)])
    check("heat CM norm sin(pi x)", abs(np.sum(2 * (np.arange(1, 60) * np.pi) ** 2 * hk**2) - target) < 1e-6)
m = np.arange(1, 60)
hk = np.array([np.mean(np.sqrt(2) * np.sin(i * np.pi * x)) for i in m])
check("constant shift: k^2 h_k^2 does not decay", np.allclose((m * hk)[::2] ** 2, 8 / np.pi**2, rtol=1e-6))

# 12. 例題26.3: 直接の和で必要な項数
lam = 1 / ((np.arange(1, 101) - 0.5) * np.pi) ** 2
rest = 0.5 - np.cumsum(lam)
need = int(np.argmax(rest <= 0.005)) + 1
print("terms needed:", need)
check("terms for 1%", need in (20, 21))

# 13. 例題26.4: 有限次元に切った行列指数と比べる
n = 200
mu = (np.arange(1, n + 1) * np.pi) ** 2
for tt in (0.001, 0.05, 0.3):
    m0 = np.zeros(n)
    m0[0] = 1.0
    v = np.zeros(n)
    dt = tt / 20000
    for _ in range(20000):  # 分散の常微分方程式 v' = -2 mu v + 1 を指数積分で解く
        v = v * np.exp(-2 * mu * dt) + (1 - np.exp(-2 * mu * dt)) / (2 * mu)
    total = np.sum((np.exp(-mu * tt) * m0) ** 2) + v.sum() + np.sum(1 / (2 * (np.arange(n + 1, 10**6) * np.pi) ** 2))
    check(f"heat example bound t={tt}", abs(total - 1 / 12) <= (1 + 1 / 12) * np.exp(-2 * np.pi**2 * tt) + 1e-3)

# 14. 共分散の打ち切りの最大誤差（本文の値）と、差分の量の収束の速さ（演習26.10）
from math import gamma, pi, sqrt

grid = np.linspace(0, 1, 401)
for N, shown in ((10, 0.0202), (100, 0.00203), (1000, 0.000203)):
    om = (np.arange(1, N + 1) - 0.5) * np.pi
    E = np.sqrt(2) * np.sin(np.outer(grid, om))
    err = np.max(np.abs(np.minimum.outer(grid, grid) - (E / om**2) @ E.T))
    tail = 0.5 - np.sum(1 / om**2)
    check(f"cov truncation N={N}", abs(err - 2 * tail) < 1e-10 and abs(err - shown) < 0.005 * shown)
for s_ in (0.125, 0.25, 0.375):
    cs = 2 ** (2 * s_ - 3) * gamma(s_ - 0.5) / (sqrt(pi) * gamma(s_))
    J = 4_000_000
    full = np.sum((np.arange(1, J + 1) * pi) ** (2 * s_ - 2)) + pi ** (2 * s_ - 2) * (J + 0.5) ** (2 * s_ - 1) / (1 - 2 * s_)
    ratios = []
    for M_ in (2**10 - 1, 2**14 - 1, 2**18 - 1):
        dx = 1 / (M_ + 1)
        muh = 4 / dx**2 * np.sin(np.arange(1, M_ + 1) * pi * dx / 2) ** 2
        ratios.append((np.sum(muh ** (s_ - 1)) - full) / 2 / dx ** (1 - 2 * s_))
    print("D1", s_, cs, ratios)
    check(f"D1 rate s={s_}", cs < 0 and abs(ratios[-1] / cs - 1) < 0.01 and abs(ratios[-1] - cs) < abs(ratios[0] - cs))
    # 演習26.10 の解答の表（6桁）と、誤差そのものから見た次数
    shown_row = {0.125: (-0.042659, -0.042589, -0.042584, -0.042584),
                 0.25: (-0.134925, -0.134844, -0.134838, -0.134838),
                 0.375: (-0.436274, -0.436178, -0.436172, -0.436171)}[s_]
    check(f"D1 table s={s_}", all(abs(v - w) < 5.1e-7 for v, w in zip(ratios + [cs], shown_row)))
    errs = [abs(r) * 2.0 ** (-p * (1 - 2 * s_)) for r, p in zip(ratios, (10, 14, 18))]
    order = np.log(errs[1] / errs[2]) / np.log(16)
    check(f"D1 observed order s={s_}", abs(order - (1 - 2 * s_)) < 1e-4)
for M_ in (7, 15, 31):
    dx = 1 / (M_ + 1)
    mu1 = 4 / dx**2 * np.sin(pi * dx / 2) ** 2
    check(f"T=1 residual M={M_}", (1 + 2e-3 * mu1) ** -1000 < 1e-8 and np.exp(-2 * pi**2) < 1e-8)

print("failed:", fails if fails else "none")
sys.exit(1 if fails else 0)
