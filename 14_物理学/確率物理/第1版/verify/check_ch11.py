"""第11章の本文と解答の式・数値を、本文とは別の方法で確かめる。不一致なら非0で終わる。"""
import numpy as np
import scipy
from scipy.integrate import quad, dblquad
from scipy.linalg import expm, solve_continuous_lyapunov


def close(a, b, tol=1e-8, msg=""):
    assert abs(a - b) <= tol * max(1.0, abs(b)), (msg, a, b)


# --- 向きの相関: 平面はガウス求積、d次元は x_i/|x| の差分ラプラシアン（球面の固有値 -(d-1)）
xh, wh = np.polynomial.hermite_e.hermegauss(80)
wh = wh / wh.sum()
for Dr, t in [(0.3, 1.0), (1.0, 2.5)]:
    close(np.sum(wh * np.cos(np.sqrt(2 * Dr * t) * xh)), np.exp(-Dr * t), 1e-10, "2d corr")
for d in (2, 3, 5):
    x0 = np.arange(1, d + 1, dtype=float)
    x0 /= np.linalg.norm(x0)
    f = lambda x: x[0] / np.linalg.norm(x)
    h = 1e-4
    lap = sum((f(x0 + h * e) - 2 * f(x0) + f(x0 - h * e)) / h**2 for e in np.eye(d))
    close(lap, -(d - 1) * x0[0], 1e-5, "sphere eigenvalue")


# --- 平均二乗変位: 相関の2重積分を数値で
def msd(t, Dt, v0, tp, d):
    return 2 * d * Dt * t + 2 * v0**2 * tp**2 * (t / tp - 1 + np.exp(-t / tp))


for t, tp in [(0.2, 1.0), (3.0, 0.7)]:
    num = 2 * dblquad(lambda r, s: 1.7**2 * np.exp(-(s - r) / tp), 0, t, 0, lambda s: s)[0]
    close(num, msd(t, 0, 1.7, tp, 2), 1e-9, "msd")

# 反例: B の第1成分を W にした場合の交差の項（ガウス求積で E[W_t sin(c W_s)] を作る）
Dr, Dt, v0, t = 0.8, 0.3, 1.5, 2.0
c = np.sqrt(2 * Dr)


def cross_integrand(s):
    ws = np.sqrt(s) * xh
    return -np.sum(wh * np.sin(c * ws) * ws)  # E[W_t | W_s] = W_s


cross = 2 * v0 * np.sqrt(2 * Dt) * quad(cross_integrand, 0, t)[0]
close(cross, -4 * v0 * np.sqrt(Dt * Dr) / Dr**2 * (1 - (1 + Dr * t) * np.exp(-Dr * t)), 1e-8, "cross")

# --- 電信方程式: x^2 のモーメント系を行列指数で解く（m_s, n_s を向きごとに）
v0, lam, t = 1.3, 0.6, 2.2
# 状態: P(s=+), P(s=-), E[x;+], E[x;-], E[x^2;+], E[x^2;-]
A = np.zeros((6, 6))
for i, s in enumerate((1, -1)):
    j = 1 - i
    A[i, i], A[i, j] = -lam, lam
    A[2 + i, 2 + i], A[2 + i, 2 + j], A[2 + i, i] = -lam, lam, s * v0
    A[4 + i, 4 + i], A[4 + i, 4 + j], A[4 + i, 2 + i] = -lam, lam, 2 * s * v0
y = expm(A * t) @ np.array([0.5, 0.5, 0, 0, 0, 0])
close(y[4] + y[5], v0**2 / (2 * lam**2) * (2 * lam * t - 1 + np.exp(-2 * lam * t)), 1e-10, "telegraph msd")

# --- 調和の罠の RTP: 定常モーメントの階層（本文はベータ分布から）
for v0, lam, th in [(20, 0.5, 0.1), (20, 0.5, 1), (20, 0.5, 10), (10, 2, 4)]:
    m2 = v0 * (v0 / (th + 2 * lam)) / th
    sx3 = 3 * v0 * m2 / (3 * th + 2 * lam)
    m4 = v0 * sx3 / th
    q = lam / th
    close(m2, v0**2 / (th * (2 * lam + th)), 1e-12, "var")
    close(m4 / m2**2, 3 * (2 * q + 1) / (2 * q + 3), 1e-12, "kurt")
# 密度の規格化と2次モーメント
from scipy.special import beta as Bfun
for q in (0.5, 2.0, 5.0):
    L = 1.7
    P = lambda u: (1 - u * u) ** (q - 1) / (2 ** (2 * q - 1) * Bfun(q, q) * L)
    close(quad(lambda u: P(u) * L, -1, 1)[0], 1, 1e-7, "norm")
    close(quad(lambda u: P(u) * L * (L * u) ** 2, -1, 1)[0], L**2 / (2 * q + 1), 1e-7, "m2")
# 例の表
for th, L, q, sd, ratio, ku in [(0.1, 200, 5, 60, 0.91, 2.54), (1, 20, 0.5, 14, 0.50, 1.50), (10, 2, 0.05, 1.9, 0.091, 1.06)]:
    assert abs(20 / th - L) < 1e-9 and abs(0.5 / th - q) < 1e-9
    assert abs(np.sqrt(400 / (th * (1 + th))) - sd) / sd < 0.02
    assert abs(1 / (1 + th) - ratio) < 0.006 and abs(3 * (2 * q + 1) / (2 * q + 3) - ku) < 0.006

# --- 一般の U の密度: 弱い定常の式 ∫Lf dπ = 0 を数値で（非対称な4次のポテンシャル）
v0, lam = 1.0, 4.0  # 端で境界の項が速く0になる値（打ち切りの幅の影響を避ける）
f = lambda x: -(x + 0.3 * x**2 + x**3)
from scipy.optimize import brentq
xm = brentq(lambda x: f(x) - v0, -3, 0)
xp = brentq(lambda x: f(x) + v0, 0, 3)


def P(x):
    I = quad(lambda y: f(y) / (v0**2 - f(y) ** 2), 0, x, limit=200)[0]
    return np.exp(2 * lam * I) / (v0**2 - f(x) ** 2)


eps = 1e-7
for g, dg in [(lambda x: x, lambda x: 1), (lambda x: x**3, lambda x: 3 * x * x), (np.sin, np.cos)]:
    for sgn in (1, -1):  # f(x,s) = g(x) または s g(x)
        def Lf(x):
            tot = 0
            for s in (1, -1):
                ps = P(x) * (1 - s * f(x) / v0) / 2
                w = 1 if sgn == 1 else s
                jump = 0 if sgn == 1 else lam * (-s - s) * g(x)
                tot += ps * ((s * v0 + f(x)) * w * dg(x) + jump)
            return tot
        val = quad(Lf, xm + eps, xp - eps, limit=400)[0]
        assert abs(val) < 2e-4, ("weak", val)

# --- 壁: 格子の上のマルコフ連鎖（dt = dx / v0）の定常分布
v0, lam, ell, n = 1.0, 0.8, 2.0, 400
dx = ell / n
pf = lam * dx / v0
N = n + 1
pp = np.ones(N) / (2 * N)
pm = pp.copy()
for _ in range(60000):
    a = (1 - pf) * pp + pf * pm
    b = (1 - pf) * pm + pf * pp
    pp = np.r_[0.0, a[:-1]]
    pp[-1] += a[-1]
    pm = np.r_[b[1:], 0.0]
    pm[0] += b[0]
wall = pp[-1] + pm[0]
close(wall, (v0 / lam) / (ell + v0 / lam), 0.01, "wall fraction")

# --- 整流の具体例の仮定
z = np.linspace(0, 2 * np.pi, 200001)
g = np.cos(z) + 0.5 * np.cos(2 * z)
close(g.max(), 1.5, 1e-8)
close(g.min(), -0.75, 1e-8)
close(g[:-1].mean(), 0, 1e-8)


# --- AOUP: 分散・相関（リヤプノフ方程式と行列指数）
def aoup(th, tau, Dt, Da):
    A = np.array([[-th, 1.0], [0, -1 / tau]])
    D = np.diag([Dt, Da / tau**2])
    return A, D, solve_continuous_lyapunov(A, -2 * D)


for th, tau, Dt, Da in [(2.0, 1.0, 0.5, 1.0), (0.3, 2.5, 0.2, 3.0), (5.0, 0.7, 1.0, 0.4)]:
    A, D, S = aoup(th, tau, Dt, Da)
    close(S[0, 0], (Dt + Da / (1 + th * tau)) / th, 1e-10, "var x")
    close(S[0, 1], Da / (1 + th * tau), 1e-10, "cov")
    close(S[1, 1], Da / tau, 1e-10, "var v")
    C = lambda t: (expm(A * t) @ S)[0, 0]
    for t in (0.4, 1.9):
        close(C(t), Dt / th * np.exp(-th * t) + Da / (th * (1 - th**2 * tau**2))
              * (np.exp(-th * t) - th * tau * np.exp(-t / tau)), 1e-9, "C(t)")
    h = 1e-4
    close((-3 * C(0) + 4 * C(h) - C(2 * h)) / (2 * h), -Dt, 1e-5, "C'")
    close((2 * C(0) - 5 * C(h) + 4 * C(2 * h) - C(3 * h)) / h**2,
          th * Dt - Da / (tau * (1 + th * tau)), 2e-3, "C''")

    # エントロピー生成率: 刻み h の厳密な遷移密度の比の期待値（本文の2つの計算と別の方法）
    def rate(h, eps_v):
        F = expm(A * h)
        Q = S - F @ S @ F.T
        Qi = np.linalg.inv(Q)
        E = np.diag([1.0, eps_v])
        # y' = F y + noise;  逆向き: 出発 E y' から行き先 E y
        Cj = np.block([[S, S @ F.T], [F @ S, S]])  # (y, y') の共分散
        M1 = np.hstack([-F, np.eye(2)])            # y' - F y
        M2 = np.hstack([E, -F @ E])                # E y - F E y'
        e1 = np.trace(Qi @ M1 @ Cj @ M1.T)
        e2 = np.trace(Qi @ M2 @ Cj @ M2.T)
        return 0.5 * (e2 - e1) / h

    ev = Da / (Dt * tau * (1 + th * tau))
    od = th * Da / (Dt * (1 + th * tau))
    for eps_v, target in ((1.0, ev), (-1.0, od)):
        r1, r2 = rate(2e-4, eps_v), rate(1e-4, eps_v)
        close(2 * r2 - r1, target, 2e-3, f"EP {eps_v}")
    close(ev + od, Da / (Dt * tau), 1e-12, "sum")
    # 跡の式
    B = A + D @ np.linalg.inv(S)
    close(np.trace(B.T @ np.linalg.inv(D) @ B @ S), ev, 1e-9, "trace")

# 演習 B1: ランダムな行列
rng = np.random.default_rng(11)
cnt = 0
while cnt < 20:
    A = rng.standard_normal((2, 2))
    if max(np.linalg.eigvals(A).real) > -0.1:
        continue
    cnt += 1
    D1, D2 = rng.uniform(0.1, 2, 2)
    D = np.diag([D1, D2])
    S = solve_continuous_lyapunov(A, -2 * D)
    B = A + D @ np.linalg.inv(S)
    close(np.trace(B.T @ np.linalg.inv(D) @ B @ S),
          (A[0, 1] * D2 - A[1, 0] * D1) ** 2 / (-np.trace(A) * D1 * D2), 1e-8, "B1")

# --- MIPS: 線形化の固有値
vm, rs, lam, k = 1.0, 1.0, 0.7, 0.9
for rho, unstable in [(0.3, False), (0.49, False), (0.51, True), (0.9, True)]:
    v, dv = vm * (1 - rho / rs), -vm / rs
    M = np.array([[0, -1j * k * v], [-1j * k * (v + rho * dv), -2 * lam]])
    assert (max(np.linalg.eigvals(M).real) > 1e-12) == unstable

# --- 本文の数値
kB, T, mu, r0 = 1.380649e-23, 300.0, 1.0e-3, 1e-6
Dtr = kB * T / (6 * np.pi * mu * r0)
Drot = kB * T / (8 * np.pi * mu * r0**3)
assert abs(Dtr * 1e12 - 0.22) < 0.005 and abs(Drot - 0.17) < 0.006
close(Dtr / Drot, 4 * r0**2 / 3, 1e-10)
assert abs(1 / (2 * Drot) - 3.0) < 0.05
m = 1050 * 4 / 3 * np.pi * r0**3
assert 1.5e-7 < m / (6 * np.pi * mu * r0) < 2.6e-7
assert abs(9 * 3 / 2 - 13.5) < 1e-9 and abs(13.75 / 0.25 - 55) < 1e-9
assert abs(400 / 0.7 / 3 - 190) < 1 and abs(190.5 / 0.22 - 900) < 40
g_ = kB * T / 0.25e-12
assert abs(g_ - 1.66e-8) < 0.01e-8
for kap, val in [(1e-8, 20.2), (1e-6, 1.30)]:
    assert abs(1 + 54 / (1 + kap * 3 / g_) - val) < 0.15
th = 1e-8 / g_
ev = 13.5 / (0.25 * 3 * (1 + th * 3))
od = th * 13.5 / (0.25 * (1 + th * 3))
assert abs(th - 0.6) < 0.01 and abs(ev - 6.4) < 0.1 and abs(od - 12) < 0.5, (th, ev, od)

# --- 演習の数値
close(0.2 + 4 / 1.0, 4.2)
assert abs(msd(2, 0.2, 2, 2, 2) - 13.4) < 0.05
assert abs(225 / 1.7 / 3 - 44) < 0.2
assert abs(100 / (4 * 8) - 3.125) < 1e-12
assert abs(40 / 90 - 0.444) < 1e-3 and abs(40 / 1040 - 0.0385) < 1e-3
for th, ratio in [(1, 5), (4, 3)]:
    close(1 + 6 / (1 + th * 0.5), ratio)
# C1: 積分の実部の式
Dr, om, t = 0.7, 1.9, 2.3
z = Dr - 1j * om
close(quad(lambda s: (t - s) * np.exp(-Dr * s) * np.cos(om * s), 0, t)[0],
      (t / z - (1 - np.exp(-z * t)) / z**2).real, 1e-10, "C1")
# C2: 非対称な切り替えの定常モーメント
v0, th, l1, l2 = 1.4, 0.9, 1.7, 0.5
# P(s), E[x;s], E[x^2;s] の定常値を線形方程式で
A = np.zeros((6, 6))
for i, (s, out, inn) in enumerate(((1, l1, l2), (-1, l2, l1))):
    j = 1 - i
    A[i, i], A[i, j] = -out, inn
    A[2 + i, i], A[2 + i, 2 + i], A[2 + i, 2 + j] = s * v0, -th - out, inn
    A[4 + i, 2 + i], A[4 + i, 4 + i], A[4 + i, 4 + j] = 2 * s * v0, -2 * th - out, inn
A2 = np.vstack([A, [1, 1, 0, 0, 0, 0]])
y = np.linalg.lstsq(A2, np.r_[np.zeros(6), 1], rcond=None)[0]
mean, second = y[2] + y[3], y[4] + y[5]
L, q1, q2 = v0 / th, l1 / th, l2 / th
close(mean, L * (l2 - l1) / (l1 + l2), 1e-10, "C2 mean")
close(second - mean**2, 4 * L**2 * q1 * q2 / ((q1 + q2) ** 2 * (q1 + q2 + 1)), 1e-10, "C2 var")

# --- 演習 D1: D_r=0 の畳み込み。中央が谷になる境目は R^2 = 2 sigma^2
from scipy.special import i0e


def p_ring(r, R):  # sigma = 1、定数倍を除く
    return np.exp(-(r - R) ** 2 / 2) * i0e(r * R)


for R, valley in [(0.9, False), (1.1, False), (1.3, False), (1.4, False), (1.43, True), (1.5, True)]:
    assert (p_ring(0.05, R) > p_ring(0.0, R)) == valley, ("D1", R)

# --- 整流の図の説明: U の微分、f の符号の割合、停止点
z = np.linspace(0, 2 * np.pi, 200001)
g = np.cos(z) + 0.5 * np.cos(2 * z)
assert np.max(np.abs(np.gradient(np.sin(z) + 0.25 * np.sin(2 * z), z) - g)) < 1e-6
assert abs(np.mean(g > 0) - 0.38) < 0.005
assert abs(np.cos(0.604) + 0.5 * np.cos(1.208) - 1) < 2e-3

# --- 演習 B5: 速度の符号と区間
f5 = lambda x: 2 * np.sin(2 * np.pi * x)  # v0 = ell = 1
assert f5(-0.25) + 1 < 0 and f5(0.25) - 1 > 0
close(f5(5 / 12), 1.0, 1e-12)
close(f5(7 / 12), -1.0, 1e-12)

# --- 演習 C3: (-1)^n C^(n)(0) の符号（指数の和は厳密に微分できる）
def derivs(th, tau, Dt, Da, n):
    if abs(th * tau - 1) < 1e-12:
        k = Da / (2 * th)
        return th**n * (Dt / th + k - n * k)
    a = Dt / th + Da / (th * (1 - th**2 * tau**2))
    b = -Da * tau / (1 - th**2 * tau**2)
    return a * th**n + b * tau ** (-n)


for th, tau, Dt, Da in [(1, 0.5, 1, 0.01), (1, 1, 1, 0.1), (2, 1, 1, 0.5), (2, 1, 1, 2.9), (2, 1, 1, 3.1), (3, 1, 0.5, 10)]:
    cm = all(derivs(th, tau, Dt, Da, n) >= 0 for n in range(60))
    assert cm == (th * tau > 1 and Da <= ((th * tau) ** 2 - 1) * Dt), ("C3", th, tau, Da)

print("check_ch11: all passed; numpy", np.__version__, "scipy", scipy.__version__)
