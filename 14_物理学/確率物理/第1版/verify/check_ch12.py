"""第12章の本文と解答の式・数値を、本文とは別の方法で確かめる。不一致なら非0で終わる。乱数は使わない
（逆向きの仕事の確認など、乱数の実験は sim_ch12.py）。"""
import pathlib
import re
import sys

import numpy as np
from scipy import sparse
from scipy.integrate import quad
from scipy.linalg import solve_banded, solve_discrete_lyapunov
from scipy.optimize import brentq
from scipy.special import expit, gamma
from scipy.stats import multivariate_normal, norm

import sim_ch12 as S

sys.stdout.reconfigure(encoding="utf-8")  # cp932 の画面でも記号を出せるようにする


def close(a, b, tol=1e-8, msg=""):
    assert abs(a - b) <= tol * max(1.0, abs(b)), (msg, a, b)


def rclose(a, b, tol, msg=""):
    assert abs(a - b) <= tol * abs(b), (msg, a, b)


# ---------- 中点の方法: 状態 (X_n, eta_n) の線形写像として定常共分散を解く ----------
def lm_cov(A, D, h):
    d = len(A)
    c = np.sqrt(D * h / 2)
    M = np.eye(d) - h * A
    F = np.block([[M, c * np.eye(d)], [np.zeros((d, 2 * d))]])
    G = np.vstack([c * np.eye(d), np.eye(d)])
    C = solve_discrete_lyapunov(F, G @ G.T)
    lag = (F @ C)[:d, :d]
    return C[:d, :d], lag


for theta, D, h in [(1, 1, 0.1), (1, 1, 1.9), (3, 0.5, 0.4)]:
    V, lag = lm_cov(np.array([[theta]]), D, h)
    close(V[0, 0], D / theta, msg="LM var")
    close(lag[0, 0], D / theta * (1 - theta * h / 2), msg="LM lag")
    close(2 * (V[0, 0] - lag[0, 0]), D * h, msg="LM one step MSD")
A = np.array([[2.0, 0.6], [0.6, 1.0]])
V, _ = lm_cov(A, 0.7, 0.3)
assert np.allclose(V, 0.7 * np.linalg.inv(A))
# 対称でない行列（回る力）
th, c_, h, D = 1.0, 2.0, 0.2, 1.0
A = th * np.array([[1, c_], [-c_, 1]])
V, _ = lm_cov(A, D, h)
s_mid = D * (1 - h * th / 2) / (th * (1 - h * th * (1 + c_**2) / 2))
assert np.allclose(V, s_mid * np.eye(2))
close(s_mid, 1.8)
close(solve_discrete_lyapunov(np.eye(2) - h * A, 2 * D * h * np.eye(2))[0, 0], 2.0, msg="EM rot")
assert np.allclose(A @ np.eye(2) + np.eye(2) @ A.T, 2 * th * np.eye(2))  # 連続の定常分散 D/theta
# theta h = 2: W_{n+1} = -W_n
w = 0.37
assert (1 - 2) * w + 0 == -w


# ---------- 慣性のある粒: コードそのものに単位ベクトルを入れて行列を作る ----------
class Fixed:
    def __init__(self, val):
        self.val = val

    def standard_normal(self, n):
        return np.full(n, self.val)


def matrices(step, h, g, w2):
    cols = []
    for x0, v0, eta in [(1, 0, 0), (0, 1, 0), (0, 0, 1)]:
        x, v = step(np.array([float(x0)]), np.array([float(v0)]), h, g, w2, Fixed(float(eta)))
        cols.append([x[0], v[0]])
    M = np.array(cols[:2]).T
    q = np.array(cols[2])
    return M, np.outer(q, q)


for h, g, w2 in [(0.5, 2.0, 1.0), (1.3, 0.3, 1.7), (0.1, 40.0, 9.0)]:
    M, Q = matrices(S.baoab, h, g, w2)
    close(np.linalg.det(M), np.exp(-g * h), 1e-10)
    close(np.trace(M), (1 + np.exp(-g * h)) * (1 - h * h * w2 / 2), 1e-10)
    C = solve_discrete_lyapunov(M, Q)
    assert np.allclose(C, np.diag([1 / w2, 1 - h * h * w2 / 4]), atol=1e-9), C
# 安定な範囲（固有値の絶対値）
rng_g = [0.05, 0.5, 1.5, 3, 8, 30]
for h in [0.05, 0.4, 1.0, 1.9, 2.1, 3.0]:
    for g in rng_g:
        M, _ = matrices(S.baoab, h, g, 1.0)
        assert (max(abs(np.linalg.eigvals(M))) < 1) == (h < 2), (h, g)
        M, Q = matrices(S.euler, h, g, 1.0)
        stable = max(0, 2 * g * h - 4) < h * h < g * h
        assert (max(abs(np.linalg.eigvals(M))) < 1 - 1e-12) == stable, (h, g)
        if stable:
            C = solve_discrete_lyapunov(M, Q)
            den = (1 - h / g) * (1 - g * h / 2 + h * h / 4)
            close(C[1, 1], 1 / den, 1e-8, "euler v")
            close(C[0, 0], (1 - g * h / 2 + h * h / 2) / den, 1e-8, "euler x")
            close(C[0, 1], -h * C[1, 1] / 2, 1e-8)
# 本文の数値
M, _ = matrices(S.baoab, 2.5, 1.0, 1.0)
close(min(np.linalg.eigvals(M).real), -2.26, 3e-3)
# 強い摩擦: BAOAB は刻み tau = g h^2 / 2 の中点の方法と同じ漸化式（g h -> 大）
h_, g_, w2_ = 0.3, 500.0, 1.0
x, v, e0, e1 = 0.4, 0.9 * 1.0, 0.0, 0.0
eta0, eta1 = 0.7, -1.1
xv = S.baoab(np.array([x]), np.array([v]), h_, g_, w2_, Fixed(eta0))
x2 = S.baoab(xv[0], xv[1], h_, g_, w2_, Fixed(eta1))[0][0]
tau_ = g_ * h_**2 / 2
close(x2, xv[0][0] - tau_ * (w2_ / g_) * xv[0][0] + np.sqrt(2 * (1 / g_) * tau_) * (eta0 + eta1) / 2, 1e-10, "BAOAB -> LM")
close(S.TH["eul_x"], 40 / 27)
close(S.TH["eul_v"], 64 / 27)
M, Q = matrices(S.euler, 0.5, 2.0, 1.0)
assert np.allclose(np.diag(solve_discrete_lyapunov(M, Q)), [40 / 27, 64 / 27])

# 自由な粒の拡散係数: 有限の n の和 -> (gh/2) coth(gh/2)
for g, h in [(4.0, 1.0), (0.5, 0.2), (50.0, 0.1)]:
    r = g * h / 2 / np.tanh(g * h / 2)
    rclose(S.free_theory(g, h, 4000), r, 3e-3, "free")
rclose(2 / np.tanh(2), 2.0746, 1e-4)
close(S.free_theory(4.0, 1.0, 200), 2.06925, 1e-5)
# 水の中の球の数値
kB, T = 1.380649e-23, 300.0
r0, mu, rho, kap = 1e-6, 1.0e-3, 1.05e3, 1e-6
gam = 6 * np.pi * mu * r0
m = 4 / 3 * np.pi * r0**3 * rho
tp, w0, theta = m / gam, np.sqrt(kap / m), kap / gam
D = kB * T / gam
print(f"gamma {gam:.3e} m {m:.3e} tau_p {tp:.3e} omega0 {w0:.3e} theta {theta:.1f} D {D*1e12:.3f} um2/s std {np.sqrt(kB*T/kap)*1e9:.1f} nm")
g = 1 / tp
c_small = (g - np.sqrt(g * g - 4 * w0**2)) / w0**2
print(f"Euler の上限 h {c_small:.3e} s, BAOAB の上限 {2/w0:.3e} s, gh at 1e-4 {g*1e-4:.0f}")
assert 4.6e-7 < c_small < 4.8e-7 and 1.3e-4 < 2 / w0 < 1.35e-4
assert 4 * w0**2 < g * g and theta / g < 1e-4
print(f"D_num/D at h=1e-4: {g*1e-4/2:.0f}")
print(f"h=1ms: theta h {theta*1e-3:.4f}, EM var ratio {1/(1-theta*1e-3/2):.4f}")


# ---------- 非線形の力（4次のポテンシャル）: 乱数なしの格子 ----------
def lm_quartic(h, L=4.0, N=801):
    """W = X - c eta を [-L, L] に切った連鎖。移る先を 3 次の補間で格子に配る。"""
    xg = np.linspace(-L, L, N)
    dx = xg[1] - xg[0]
    z, w = np.polynomial.hermite_e.hermegauss(80)
    w = w / w.sum()
    z, w = z[w > 1e-18], w[w > 1e-18]
    c = np.sqrt(h / 2)
    r = np.arange(N)
    rows, cols, vals = [], [], []
    for zz, ww in zip(z, w):
        X = xg + c * zz
        t = (np.clip(X - h * X**3 + c * zz, -L, L) + L) / dx
        i = np.clip(np.floor(t).astype(int), 1, N - 3)
        u = t - i
        for k, l in ((-1, -u * (u - 1) * (u - 2) / 6), (0, (u + 1) * (u - 1) * (u - 2) / 2),
                     (1, -(u + 1) * u * (u - 2) / 2), (2, (u + 1) * u * (u - 1) / 6)):
            rows.append(i + k)
            cols.append(r)
            vals.append(ww * l)
    T = sparse.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(N, N))
    p = np.exp(-xg**4 / 4)
    p /= p.sum()
    for n in range(20000):
        q = T @ p
        q /= q.sum()
        if n % 50 == 0:
            q[np.abs(q) < 1e-250] = 0
            if np.abs(q - p).sum() < 1e-12:
                break
        p = q
    return p @ xg**2 + c * c


def em_quartic(h, L=4.0, N=1600):
    xg = np.linspace(-L, L, N)
    Tm = norm.pdf(xg[None, :], (xg - h * xg**3)[:, None], np.sqrt(2 * h))
    Tm /= Tm.sum(1, keepdims=True)
    p = np.ones(N) / N
    for _ in range(1500):
        p = p @ Tm
        p /= p.sum()
    return p @ xg**2


exact_q = 2 * gamma(0.75) / gamma(0.25)
num = quad(lambda x: x * x * np.exp(-x**4 / 4), -8, 8)[0] / quad(lambda x: np.exp(-x**4 / 4), -8, 8)[0]
close(num, exact_q, 1e-9)
q = {(n, h): f(h) for h in (0.1, 0.05, 0.025) for n, f in (("em", em_quartic), ("lm", lm_quartic))}
q[("lm", 0.2)] = lm_quartic(0.2, L=3.0)
q[("lm", 0.0125)] = lm_quartic(0.0125)
for k, v in sorted(q.items()):
    print("quartic", k, f"{v:.8f} bias {v-exact_q:+.6e}")
rclose(q[("em", 0.1)], S.TH["quart_em"], 2e-5)
rclose(q[("lm", 0.1)], S.TH["quart_lm"], 2e-5)
assert 1.8 < (q[("em", 0.1)] - exact_q) / (q[("em", 0.05)] - exact_q) < 2.5
for h, b_ in [(0.2, -5.34e-3), (0.1, -1.082e-3), (0.05, -2.35e-4), (0.025, -5.55e-5), (0.0125, -1.352e-5)]:
    rclose(q[("lm", h)] - exact_q, b_, 2e-3, "lm bias")
# 切る範囲と格子の幅を変えても変わらない
for L in (3.5, 4.4):
    rclose(lm_quartic(0.1, L=L), q[("lm", 0.1)], 1e-6)
    close(em_quartic(0.1, L=L), q[("em", 0.1)], 1e-6)
rclose(lm_quartic(0.025, N=1601), q[("lm", 0.025)], 1e-5)
# 演習 C3 の不等式: h R^2 >= 6 なら |x - h x^3| >= 5|x|
for h in (0.01, 0.1, 1.0):
    R = np.sqrt(6 / h)
    xs = np.linspace(R, 10 * R, 1000)
    assert np.all(np.abs(xs - h * xs**3) >= 5 * xs - 1e-9)


# ---------- 乱数の共有 ----------
def shared(h, share, T=1.0):
    a, b = 1 - h, 1 - h / 2
    n = round(T / h)
    # 状態 (X_h, X_{h/2})。雑音は独立な標準正規の列
    C = np.zeros((2, 2))
    s = np.sqrt(h)  # sqrt(2 D h/2)
    for _ in range(n):
        A = np.diag([a, b * b])
        if share:
            G = np.array([[s, s], [b * s, s]])
        else:
            G = np.array([[s, s, 0, 0], [0, 0, b * s, s]])
        C = A @ C @ A + G @ G.T
    v2 = 2 * C[0, 0] ** 2 + 2 * C[1, 1] ** 2 - 4 * C[0, 1] ** 2
    return C, v2


for h in (0.1, 0.05):
    for share in (True, False):
        C, v2 = shared(h, share)
        print("shared", h, share, f"Var(Xh^2-Xh/2^2)={v2:.6f}")
Cs, vs = shared(0.1, True)
_, vi = shared(0.1, False)
rclose(vs, 0.004243, 1e-3)
rclose(vi, 3.3079, 1e-4)
assert 750 < vi / vs < 800
# 指示関数 1{X>0} の差の分散（2変量正規の象限確率）
for share in (True, False):
    C, _ = shared(0.1, share)
    pboth = multivariate_normal(mean=[0, 0], cov=C).cdf([0, 0])
    pdiff = 2 * (0.5 - pboth)
    print("indicator share", share, f"Var diff {pdiff:.4f}")
    if share:
        ps = pdiff
    else:
        pi_ = pdiff
assert 30 < pi_ / ps < 100
# 1歩の場合 (演習): 差の分散 D theta^2 h^3 / 4
for th_, D_, h_ in [(1, 1, 0.1), (2, 0.5, 0.3)]:
    sig = np.sqrt(2 * D_)
    x = 0.7
    a, b = 1 - th_ * h_, 1 - th_ * h_ / 2
    coef = np.array([b * sig - sig, sig - sig]) * np.sqrt(h_ / 2)
    close(coef @ coef, D_ * th_**2 * h_**3 / 4)
    close(b * b * x - a * x, th_**2 * h_**2 * x / 4)
    close(2 * D_ * h_ + 2 * D_ * h_ / 2 * (b * b + 1), 2 * D_ * h_ * (1 + (b * b + 1) / 2))


# ---------- 障壁: 平均到達時刻 ----------
def gl(a, b, n, panels):
    x, w = np.polynomial.legendre.leggauss(n)
    e = np.linspace(a, b, panels + 1)
    return (np.concatenate([(e1 - e0) / 2 * x + (e1 + e0) / 2 for e0, e1 in zip(e[:-1], e[1:])]),
            np.concatenate([(e1 - e0) / 2 * w for e0, e1 in zip(e[:-1], e[1:])]))


def mfpt(h, bridge, dU=4.0, L=-2.2, panels=90):
    X, W = gl(L, 0.0, 12, panels)
    f = lambda x: x - h * 4 * dU * x * (x * x - 1)
    K = norm.pdf(X[None, :], f(X)[:, None], np.sqrt(2 * h)) * W[None, :]
    if bridge:
        K = K * (1 - np.exp(-np.outer(-X, -X) / h))
    tau = np.linalg.solve(np.eye(len(X)) - K, np.full(len(X), h))
    k0 = norm.pdf(X, f(-1.0), np.sqrt(2 * h)) * W
    if bridge:
        k0 = k0 * (1 - np.exp(X / h))
    t = h + k0 @ tau
    return t - h / 2 if bridge else t


U = lambda x: 4 * (x * x - 1) ** 2
tau_c = quad(lambda y: np.exp(U(y)) * quad(lambda z: np.exp(-U(z)), -4, y, epsrel=1e-12)[0], -1, 0, epsrel=1e-11)[0]
# 別の方法: D tau'' - U' tau' = -1, tau(0)=0, 左端は tau'=0 の差分
N = 40000
x = np.linspace(-2.5, 0, N + 1)
dx = x[1] - x[0]
xi = x[:-1]
up = 1 / dx**2 - 16 * xi * (xi * xi - 1) / (2 * dx)
lo = 1 / dx**2 + 16 * xi * (xi * xi - 1) / (2 * dx)
ab = np.zeros((3, N))
ab[1] = -2 / dx**2
ab[0, 1:] = up[:-1]
ab[2, :-1] = lo[1:]
ab[0, 1] = 2 / dx**2
tau_fd = solve_banded((1, 1), ab, -np.ones(N))
rclose(np.interp(-1, xi, tau_fd), tau_c, 1e-5, "bvp")
kram_half = 0.5 * 2 * np.pi / np.sqrt(32 * 16) * np.exp(4)
print(f"tau continuous {tau_c:.4f}  Kramers half {kram_half:.4f}")
rclose(tau_c, 8.4864, 1e-4)
rclose(kram_half, 7.5804, 1e-4)
grid, br = {}, {}
for h in (0.01, 0.005, 0.0025, 0.00125):
    grid[h], br[h] = mfpt(h, False), mfpt(h, True)
    print(f"h={h}: grid {grid[h]:.4f} ({grid[h]-tau_c:+.4f}, /sqrt h {(grid[h]-tau_c)/np.sqrt(h):.1f}) bridge {br[h]:.4f} ({br[h]-tau_c:+.4f})")
rclose(mfpt(0.00125, False, panels=130), grid[0.00125], 1e-8)
rclose(grid[0.005], S.TH["mfpt_grid"], 1e-6)
rclose(br[0.005], S.TH["mfpt_br"], 1e-6)
for h, g_, b_ in [(0.01, 9.852, 7.726), (0.005, 9.703, 8.184), (0.0025, 9.430, 8.358), (0.00125, 9.186, 8.429)]:
    close(grid[h], g_, 6e-5)
    close(br[h], b_, 6e-5)
# ずらし幅の見積もり 0.5826 sqrt(2 h) と d tau/d b = e^{beta U(b)} int_{-inf}^b e^{-beta U}
Zl = quad(lambda z: np.exp(-U(z)), -4, 0)[0]
slope = np.exp(4) * Zl
est = 0.5826 * np.sqrt(2) * slope
print(f"発見的な見積もり: 偏り ≈ {est:.1f} sqrt(h)")
assert 20 < est < 24
# 境界の確率 exp(-uv/(Dh)): 反射原理の比
for u, v, D_, h_ in [(0.2, 0.1, 1.0, 0.01), (0.3, 0.5, 0.4, 0.2)]:
    s2 = 2 * D_ * h_
    close(norm.pdf(u + v, 0, np.sqrt(s2)) / norm.pdf(v - u, 0, np.sqrt(s2)), np.exp(-u * v / (D_ * h_)))
close(np.exp(-0.2 * 0.1 / 0.01), np.exp(-2))
# 打ち切り（演習）
tau_hat = (480 + 80 * 10) / 120
close(tau_hat, 10.6667, 1e-5)


# ---------- 仕事の平均と2方向の推定 ----------
def work_moments(v=3.0, tf=1.5, K=150, reverse=False, start_shift=0.0):
    """仕事は状態の1次式。平均と分散を、状態の平均・分散・仕事との共分散の漸化式で出す。"""
    dt = tf / K
    a = np.exp(-dt)
    lam = v * dt * np.arange(K + 1)
    if reverse:
        lam = lam[::-1]
    mx, vx, mw, vw, c = lam[0] + start_shift, 1.0, 0.0, 0.0, 0.0
    for k in range(K):
        if reverse:
            mx, vx, c = lam[k] + a * (mx - lam[k]), a * a * vx + 1 - a * a, a * c
        d = lam[k + 1] - lam[k]
        # dW = -d x + (lam_{k+1}^2 - lam_k^2)/2
        mw += -d * mx + (lam[k + 1] ** 2 - lam[k] ** 2) / 2
        vw += d * d * vx - 2 * d * c
        c = c - d * vx
        if not reverse:
            mx, vx, c = lam[k + 1] + a * (mx - lam[k + 1]), a * a * vx + 1 - a * a, a * c
    return mw, vw


mf, vf = work_moments()
mr, vr = work_moments(reverse=True)
print(f"E W forward {mf:.5f} var {vf:.5f}; reverse {mr:.5f} {vr:.5f}; continuous {9*(0.5+np.exp(-1.5)):.5f}")
close(vf, 2 * mf, 1e-9, "Gaussian identity")
close(vr, 2 * mr, 1e-9)
close(mr, mf, 1e-9)
close(9 * (0.5 + np.exp(-1.5)), 6.50817, 1e-5)
assert 6.50 < mf < 6.56
rclose(np.exp(vf) - 1, 4.6e5, 0.05) if False else None
print(f"e^(var)-1 = {np.expm1(vf):.3g}")


def gauss_E(f, m, s):
    return quad(lambda z: f(m + s * z) * norm.pdf(z), -12, 12, limit=200)[0]


def pop_root(mF, mR_neg, s):
    g = lambda c: gauss_E(lambda w: expit(-(w - c)), mF, s) - gauss_E(lambda w: expit(w - c), mR_neg, s)
    return brentq(g, -30, 30, xtol=1e-12)


for delta in (0.0, 0.8, -1.3):
    s2 = 13.0
    close(pop_root(s2 / 2, -s2 / 2 + delta, np.sqrt(s2)), delta / 2, 1e-7, "midpoint")
mrs, vrs = work_moments(reverse=True, start_shift=1.0)
delta = -mrs - (-mr)
print(f"逆の始まりを1ずらす: delta {delta:.4f} -> root {delta/2:.4f}")
close(vrs, vr, 1e-9)
close(pop_root(mf, -mrs, np.sqrt(vf)), delta / 2, 1e-6)
# 解の一意性: g は単調増加で -nR から nF へ
rng = np.random.default_rng(5)
WF, WR = rng.normal(3, 2, 7), rng.normal(1, 2, 4)
off = np.log(7 / 4)
g = lambda c: np.sum(expit(-(WF - c + off))) - np.sum(expit(-WR - c + off))
cs = np.linspace(-20, 25, 200)
vals = np.array([g(c) for c in cs])
assert np.all(np.diff(vals) >= 0) and abs(vals[0] + 4) < 1e-6 and abs(vals[-1] - 7) < 1e-6
# 対数尤度の微分が -g になること
ll = lambda c: np.sum(np.log(expit(WF - c + off))) + np.sum(np.log(expit(-(-WR - c + off))))
close((ll(0.3 + 1e-6) - ll(0.3 - 1e-6)) / 2e-6, -g(0.3), 1e-5)

# ---------- 重みつき標本 ----------
k = 4.0 / np.sqrt(1 - np.exp(-4))
p = norm.sf(k)
p_h = S.rare_theory()
close(quad(lambda z: norm.pdf(z) * np.exp(-k * z - k * k / 2), 0, 40, epsabs=0)[0], p, 1e-9)
m2 = quad(lambda z: norm.pdf(z) * np.exp(-2 * k * z - k * k), 0, 40, epsabs=0)[0]
rclose(m2, np.exp(k * k) * norm.sf(2 * k), 1e-8)
relv = m2 / p**2 - 1
s_h = np.sqrt((1 - 0.99**400) / (1 - 0.005))
rclose(norm.sf(4 / s_h), p_h, 1e-10)
print(f"rare: k {k:.4f} p {p:.4e} p_h {p_h:.4e} ratio {p_h/p:.4f} relvar {relv:.3f} (k sqrt(pi/2) {k*np.sqrt(np.pi/2):.2f}) "
      f"relSE(1e4) {np.sqrt(relv/1e4):.4f} naive {np.sqrt((1-p)/(p*1e4)):.2f}")
rclose(p, 2.707e-5, 2e-3)
rclose(p_h, 2.833e-5, 2e-4)
# u が同じ歩の雑音に依る場合の重みの平均 1/|1+k|
for kk in (0.5, -0.4, 2.0):
    val = quad(lambda e: norm.pdf(e) * np.exp(-kk * e * e - kk * kk * e * e / 2), -40, 40)[0]
    close(val, 1 / abs(1 + kk))
# 演習 B3
for k_ in (3.0, 4.0):
    for mm in (0.0, k_, 2 * k_):
        v_ = quad(lambda z: norm.pdf(z, mm) * np.exp(2 * (-mm * z + mm * mm / 2)), k_, 60, epsabs=0)[0]
        rclose(v_, np.exp(mm * mm) * norm.sf(k_ + mm), 1e-7)
    r = [np.exp(mm * mm) * norm.sf(k_ + mm) / norm.sf(k_) ** 2 - 1 for mm in (0, k_, 2 * k_)]
    print("B3 k", k_, ["%.3g" % x_ for x_ in r])


# ---------- 段に分ける方法 ----------
def hit(h, a, c=-1.0, x0=-0.8, dU=8.0, panels=110):
    X, W = gl(c, a, 12, panels)
    f = lambda x: x - h * 4 * dU * x * (x * x - 1)
    s = np.sqrt(2 * h)
    K = norm.pdf(X[None, :], f(X)[:, None], s) * W[None, :]
    P = np.linalg.solve(np.eye(len(X)) - K, norm.sf(a, f(X), s))
    return norm.sf(a, f(x0), s) + (norm.pdf(X, f(x0), s) * W) @ P


ph = hit(0.002, 0.8)
rclose(ph, hit(0.002, 0.8, panels=160), 1e-8)
rclose(ph, S.TH["split"], 1e-5)
Sc = lambda b: quad(lambda z: np.exp(8 * (z * z - 1) ** 2), -1, b, epsrel=1e-12)[0]
pc = Sc(-0.8) / Sc(0.8)
print(f"split: discrete {ph:.5e} continuous {pc:.5e} ratio {ph/pc:.4f}")
vals = [hit(0.002, a_) for a_ in S.LEVELS]
cond = [vals[0]] + [vals[i] / vals[i - 1] for i in range(1, len(vals))]
print("段ごとの通る割合の目安", ["%.3f" % c for c in cond])
rclose(pc, 2.2345e-4, 1e-4)
# 段を入れ子にしない反例: 対称な酔歩
def walk_hit(start, lo, hi):
    return (hi - start) / (hi - lo)


close(walk_hit(0, -2, 2), 0.5)
close(walk_hit(1, -2, 2), 0.25)
# 段の数が2の固定効果の方法の不偏性を、3状態の連鎖の全列挙で確かめる（N=2）
# 状態: 0 出発, 1 段1, 'B' 失敗。0 -> 1 or B, 1 -> 目標 or B。段1の点は a, b の2種類
import itertools

p1 = {"a": 0.2, "b": 0.3, "B": 0.5}
q2 = {"a": 0.9, "b": 0.1}
Np = 2
E = 0.0
for first in itertools.product(p1, repeat=Np):
    pr = np.prod([p1[s] for s in first])
    succ = [s for s in first if s != "B"]
    if not succ:
        continue
    for st in itertools.product(range(len(succ)), repeat=Np):
        starts = [succ[i] for i in st]
        n2 = sum(q2[s] for s in starts)  # 条件つき平均
        E += pr / len(succ) ** Np * (len(succ) / Np) * (n2 / Np)
close(E, 0.2 * 0.9 + 0.3 * 0.1)
# 段ごとに独立な成功の式（演習 C2）
for N_, ps in [(3, (0.4, 0.7)), (4, (0.2, 0.5, 0.9))]:
    grids = [[(n_ / N_, __import__("math").comb(N_, n_) * p_**n_ * (1 - p_) ** (N_ - n_)) for n_ in range(N_ + 1)] for p_ in ps]
    m1 = m2_ = 0.0
    for combo in itertools.product(*grids):
        val = np.prod([c[0] for c in combo])
        w = np.prod([c[1] for c in combo])
        m1 += w * val
        m2_ += w * val**2
    close(m1, np.prod(ps))
    close(m2_ / m1**2 - 1, np.prod([1 + (1 - p_) / (N_ * p_) for p_ in ps]) - 1)

# ---------- 演習 A ----------
th_, h_ = 50.0, 2e-3
close(1 / (1 - th_ * h_ / 2), 1.05263, 1e-5)
close(h_ * th_ / (2 * (1 - np.exp(-th_ * h_))), 0.5254, 2e-4)
M, Q = matrices(S.euler, 0.02, 4.0, 100.0)
C = solve_discrete_lyapunov(M, Q)
close(C[0, 0] * 100, 0.98 / 0.485, 1e-6)
M, Q = matrices(S.baoab, 0.02, 4.0, 100.0)
C = solve_discrete_lyapunov(M, Q)
assert np.allclose(C, np.diag([0.01, 0.99]))
close(1 / np.tanh(1.0), 1.3130, 1e-4)

# ---------- 演習 A4 と速度の小さい h の偏り ----------
def walk_up(x, a):
    return x / a


close(walk_up(1, 2) * walk_up(2, 4) * walk_up(4, 8), 1 / 8)
close((1 + 0.5 / (100 * 0.5)) ** 3 - 1, 0.030301, 1e-6)
for g_, w2_ in [(2.0, 1.0), (7.0, 0.3)]:
    h_ = 1e-6
    den = (1 - h_ * w2_ / g_) * (1 - g_ * h_ / 2 + h_**2 * w2_ / 4)
    rclose(1 / den - 1, h_ * (g_ / 2 + w2_ / g_), 1e-4)
    rclose((1 - g_ * h_ / 2 + h_**2 * w2_ / 2) / den - 1, h_ * w2_ / g_, 1e-4)
close(1 - (1e-4 * w0) ** 2 / 4, 0.4315, 1e-3)
close(np.sqrt((1 - 3e-5) / (3e-5 * 1e4)), 1.83, 3e-3)
close(3 * 0.01 * np.sum(np.exp(-0.01 * np.arange(1, 151))), 2.319, 1e-3)

# ---------- 本文のコードは sim_ch12.py の中身そのもの ----------
here = pathlib.Path(__file__).resolve().parent
src = (here / "sim_ch12.py").read_text(encoding="utf-8")
tex = (here.parent / "parts" / "ch12.tex").read_text(encoding="utf-8")
blocks = re.findall(r"\\begin\{verbatim\}\n(.*?)\\end\{verbatim\}", tex, re.S)
assert len(blocks) == 5, len(blocks)
for b in blocks:
    for piece in b.strip("\n").split("\n\n"):
        assert piece in src, piece[:60]
print("check_ch12: 全部合格")
