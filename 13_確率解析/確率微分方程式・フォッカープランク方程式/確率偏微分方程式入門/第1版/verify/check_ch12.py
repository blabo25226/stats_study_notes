"""第12章（数値解法）の本文・例題・解答の式と数値を、本文とは別の方法で確かめる。

行列方程式を直接解く、数値積分と比べる、微分方程式に代入する、級数を足し上げる、の形で確かめる。
不一致が1つでもあれば非0で終了する。
"""
import sys

import numpy as np
import sympy as sp
from scipy import integrate
from scipy.linalg import expm, solve_continuous_lyapunov, solve_discrete_lyapunov
from scipy.special import erf, i0e, zeta

N_FAIL = 0
N_ALL = 0


def check(name, cond, info=""):
    global N_FAIL, N_ALL
    N_ALL += 1
    if not cond:
        N_FAIL += 1
        print("FAIL", name, info)


def close(name, a, b, rel=1e-8, abs_=0.0):
    check(name, np.allclose(a, b, rtol=rel, atol=abs_), f"{a} vs {b}")


def lap(J, L=np.pi):
    dx = L / J
    n = J - 1
    return (-2 * np.eye(n) + np.eye(n, k=1) + np.eye(n, k=-1)) / dx**2, dx


def green(x, y, L=np.pi):
    return np.minimum(x, y) * (L - np.maximum(x, y)) / L


# ---- セル平均の分散（細かい独立ノイズの平均として作る） ----
for d in (1, 2, 3):
    h, dt, k = 0.3, 0.07, 5
    hf = h / k
    n_f = k**d
    var_each = (dt * hf**d) / hf ** (2 * d)  # 細かいセルの平均の分散
    close(f"cell d={d}", var_each * n_f / n_f**2, dt / h**d)

# ---- 陽的差分の定常分散：離散リヤプノフ方程式を直接解く ----
vals = {}
for J in (16, 32, 64, 128):
    A, dx = lap(J)
    r = 0.2
    dt = r * dx**2
    M = np.eye(J - 1) + dt * A
    C = solve_discrete_lyapunov(M, np.eye(J - 1) * dt / dx)
    vals[J] = C[J // 2 - 1, J // 2 - 1]
    Cw = solve_discrete_lyapunov(M, np.eye(J - 1) * dt)
    close(f"wrong coef J={J}", Cw, dx * C, rel=1e-9, abs_=1e-14)
    check(f"bounds J={J}", np.pi / 8 <= vals[J] <= np.pi / 8 / (1 - 2 * r))
print("midpoint var", {J: round(v, 4) for J, v in vals.items()},
      "wrong", {J: round(v * np.pi / J, 4) for J, v in vals.items()})
for J, ref, refw in ((16, 0.4054, 0.0796), (32, 0.3990, 0.0392), (64, 0.3959, 0.0194), (128, 0.3943, 0.0097)):
    check(f"table J={J}", abs(vals[J] - ref) < 5e-5 and abs(vals[J] * np.pi / J - refw) < 5e-5,
          f"{vals[J]} {vals[J] * np.pi / J}")
close("pi/8", np.pi / 8, 0.3927, rel=2e-4)

# ---- 半離散系：連続リヤプノフ方程式の解とグリーン関数 ----
for J in (2, 4, 7, 50):
    A, dx = lap(J)
    C = solve_continuous_lyapunov(A, -np.eye(J - 1) / dx)
    x = dx * np.arange(1, J)
    close(f"semi J={J}", C, green(x[:, None], x[None, :]) / 2, rel=1e-9, abs_=1e-12)
# M=4 の手計算
A, dx = lap(4)
close("J=4 inverse", np.linalg.inv(-A), dx**2 / 4 * np.array([[3, 2, 1], [2, 4, 2], [1, 2, 3]]))
close("J=4 C", solve_continuous_lyapunov(A, -np.eye(3) / dx), dx / 8 * np.array([[3, 2, 1], [2, 4, 2], [1, 2, 3]]))
# 非一様格子でも節点で一致する（演習）
nodes = np.array([0, 0.2, 0.5, 1.4, 1.7, 2.6, np.pi])
h = np.diff(nodes)
w = (h[:-1] + h[1:]) / 2
n = len(w)
Lm = np.zeros((n, n))
for j in range(n):
    Lm[j, j] = -1 / h[j] - 1 / h[j + 1]
    if j + 1 < n:
        Lm[j, j + 1] = Lm[j + 1, j] = 1 / h[j + 1]
A = Lm / w[:, None]
C = solve_continuous_lyapunov(A, -np.diag(1 / w))
x = nodes[1:-1]
close("nonuniform", C, green(x[:, None], x[None, :]) / 2, rel=1e-9, abs_=1e-12)
# 格子の幅を平均値でそろえた係数では一致しない
C2 = solve_continuous_lyapunov(A, -np.eye(n) / w.mean())
check("nonuniform wrong", np.max(np.abs(C2 - C)) > 0.02)
# 零次の項を加えると一致しない（反例）
A, dx = lap(2)
disc = solve_continuous_lyapunov(A - np.eye(1), -np.eye(1) / dx)[0, 0]
kk = np.arange(1, 400001, dtype=float)
cont = np.sum((2 / np.pi) * np.sin(kk * np.pi / 2) ** 2 / (2 * (kk**2 + 1)))
close("mass continuum", cont, np.tanh(np.pi / 2) / 4, rel=1e-5)
close("mass disc", disc, 1 / (np.pi * (8 / np.pi**2 + 1)))
print("mass: disc", round(disc, 4), "cont", round(np.tanh(np.pi / 2) / 4, 4))

# ---- 安定条件と r=1/2 の極限 ----
for J in (10, 16):
    A, dx = lap(J)
    lam_max = -np.linalg.eigvalsh(A).min()
    thr = dx**2 / (2 * np.cos(np.pi / (2 * J)) ** 2)
    close(f"threshold J={J}", 2 / lam_max, thr)
    for f, ok in ((0.999, True), (1.001, False)):
        rad = np.max(np.abs(np.linalg.eigvalsh(np.eye(J - 1) + f * thr * A)))
        check(f"stab J={J} {f}", (rad < 1) == ok)
print("J=10 threshold/dx^2", round(1 / (2 * np.cos(np.pi / 20) ** 2), 5),
      "J=16", round(1 / (2 * np.cos(np.pi / 32) ** 2), 5))
for J in (4, 16, 64, 256):
    dx = np.pi / J
    k = np.arange(1, J, 2)
    mode = dx / (2 * np.sin(k * dx) ** 2)  # (2/J)/(dx mu (2-z)) を整理した形
    v = np.sum(mode * (2 / J) / dx * J * dx / np.pi)
    mu = 4 / dx**2 * np.sin(k * dx / 2) ** 2
    v_direct = np.sum((2 / J) / (dx * mu * (2 - 0.5 * dx**2 * mu)))
    close(f"r=1/2 J={J}", v_direct, np.pi / 4, rel=1e-9)
    # 漸化式を直接回す
    A, _ = lap(J)
    if J <= 16:
        M = np.eye(J - 1) + 0.5 * dx**2 * A
        C = np.zeros((J - 1, J - 1))
        for _ in range(40 * J * J):
            C = M @ C @ M + np.eye(J - 1) * 0.5 * dx
        close(f"r=1/2 recursion J={J}", C[J // 2 - 1, J // 2 - 1], np.pi / 4, rel=1e-6)

# ---- 2次元：点の分散と下からの評価 ----
prev = 0
for J in (6, 10, 18):
    A1, dx = lap(J)
    I = np.eye(J - 1)
    A = np.kron(A1, I) + np.kron(I, A1)
    C = solve_continuous_lyapunov(A, -np.eye(A.shape[0]) / dx**2)
    c = (J // 2 - 1) * (J - 1) + (J // 2 - 1)
    k = np.arange(1, J, 2)
    mu = 4 / dx**2 * np.sin(k * dx / 2) ** 2
    series = 2 / np.pi**2 * np.sum(1 / (mu[:, None] + mu[None, :]))
    close(f"2d formula J={J}", C[c, c], series)
    p = int(np.floor(np.log2(J - 1))) - 1
    check(f"2d lower J={J}", C[c, c] >= 2 / np.pi**2 * p / 32 and C[c, c] > prev, f"{C[c, c]} p={p}")
    prev = C[c, c]

# ---- 1モード：定常分散と共分散 ----
z_, D_, lam_ = sp.symbols("z dt lam", positive=True)
schemes_sym = {
    "exp": (1 - z_, sp.Integer(1), 1 / (2 - z_)),
    "imp": (1 / (1 + z_), 1 / (1 + z_), 1 / (2 + z_)),
    "cn": ((1 - z_ / 2) / (1 + z_ / 2), 1 / (1 + z_ / 2), sp.Rational(1, 2)),
}
for name, (m, g, lv) in schemes_sym.items():
    v = lv / (z_ / D_)
    check(f"var {name}", sp.simplify(v - (m**2 * v + g**2 * D_)) == 0)
th_ = sp.symbols("theta")
m = (1 - (1 - th_) * z_) / (1 + th_ * z_)
g = 1 / (1 + th_ * z_)
v = D_ / (z_ * (2 + (2 * th_ - 1) * z_))
check("theta var", sp.simplify(v - (m**2 * v + g**2 * D_)) == 0)
semi_v = z_ / (sp.exp(2 * z_) - 1) / (z_ / D_)
check("var semi", sp.simplify(semi_v - (sp.exp(-2 * z_) * semi_v + sp.exp(-2 * z_) * D_)) == 0)


def mg(z, s):
    if s == "exp":
        return 1 - z, 1.0
    if s == "imp":
        return 1 / (1 + z), 1 / (1 + z)
    if s == "cn":
        return (1 - z / 2) / (1 + z / 2), 1 / (1 + z / 2)
    return np.exp(-z), np.exp(-z)


def E_formula(z, s):
    if s == "imp" and np.any(np.asarray(z) < 2e-3):
        z = np.asarray(z, dtype=float)
        small = z < 2e-3
        big = E_formula(np.where(small, 1.0, z), s)
        return np.where(small, 5 / 48 * z**2 * (1 + C3 * z), big)
    a = -np.expm1(-z)
    if s == "imp":
        return 0.5 + 1 / (2 + z) - 2 * a / (z + a)
    if s == "cn":
        return 1 - 4 * a / (2 * a + z * (2 - a))
    e = np.exp(-z)
    return 0.5 + z * e**2 / (-np.expm1(-2 * z)) - 2 * e / (1 + e)


C3 = float(sp.series(sp.Rational(1, 2) + 1 / (2 + z_) - 2 * (1 - sp.exp(-z_)) / (z_ + 1 - sp.exp(-z_)), z_, 0, 5)
           .removeO().coeff(z_, 3) * sp.Rational(48, 5))
for s in ("exp", "imp", "cn", "semi"):
    for z in (0.05, 0.7, 1.9) + (() if s == "exp" else (5.0,)):
        lam, dt = 2.0, z / 2.0
        m, g = mg(z, s)
        # 定常の共分散と2乗誤差を、区間ごとの積分を足して求める
        nmax = 1
        while max(abs(m), np.exp(-z)) ** nmax > 1e-9 and nmax < 4000:
            nmax += 1
        s_ = (np.polynomial.legendre.leggauss(12)[0] + 1) / 2 * dt
        ws = np.polynomial.legendre.leggauss(12)[1] / 2 * dt
        i = np.arange(nmax)[:, None]
        ex = np.exp(-lam * (i * dt + s_))
        disc = g * m**i
        tail = np.exp(-2 * lam * nmax * dt) / (2 * lam)
        mse = np.sum((ex - disc) ** 2 * ws) + tail
        cov = np.sum(ex * disc * ws)
        close(f"cov {s} z={z}", cov, g * (1 - np.exp(-z)) / (lam * (1 - m * np.exp(-z))), rel=1e-7)
        vs = g**2 * dt / (1 - m**2)
        close(f"mse {s} z={z}", mse, 1 / (2 * lam) + vs - 2 * g * (1 - np.exp(-z)) / (lam * (1 - m * np.exp(-z))),
              rel=1e-6, abs_=1e-9)
        if s != "exp":
            close(f"E {s} z={z}", lam * mse, E_formula(z, s), rel=1e-6, abs_=1e-9)

# ---- E(z) の上界と原点の展開 ----
z = np.concatenate([np.logspace(-2, 0, 300)])
check("imp <= 3z/4", np.all(E_formula(z, "imp") <= 0.75 * z))
check("imp <= 3z^2/8", np.all(E_formula(z, "imp") <= 0.375 * z**2))
check("cn <= 2z", np.all(np.abs(E_formula(z, "cn")) <= 2 * z))
zz = np.logspace(-2, 3, 500)
for s, sup in (("imp", 0.5), ("cn", 1.0), ("semi", 0.5)):
    e = E_formula(zz, s)
    check(f"range {s}", e.min() >= -1e-12 and e.max() <= sup + 1e-9, f"{e.min()} {e.max()}")
a_ = 1 - sp.exp(-z_)
E_imp = sp.Rational(1, 2) + 1 / (2 + z_) - 2 * a_ / (z_ + a_)
check("identity imp", sp.simplify(E_imp - (z_**2 + 4 * z_ - 4 * a_ - 3 * a_ * z_) / (2 * (2 + z_) * (z_ + a_))) == 0)
E_cn = 1 - 4 * a_ / (2 * a_ + z_ * (2 - a_))
check("identity cn", sp.simplify(E_cn - (2 * (z_ - a_) - a_ * z_) / (2 * a_ + z_ * (2 - a_))) == 0)
check("series imp", sp.limit(E_imp / z_**2, z_, 0) == sp.Rational(5, 48))

# ---- 定数 C^2 = int E(y^2)/y^2 dy と、モードの和 ----
c2 = {}
for s in ("imp", "cn", "semi"):
    f = lambda y: E_formula(y * y, s) / y**2 if y > 1e-3 else E_formula(1e-6, s) / 1e-6
    v1 = integrate.quad(f, 0, 1, limit=200)[0]
    v2 = integrate.quad(lambda u: E_formula(1 / u**2, s) if u > 1e-3 else {"imp": 0.5, "cn": 1.0, "semi": 0.5}[s],
                        0, 1, limit=200)[0]  # y = 1/u
    c2[s] = v1 + v2


def mode_sum(tau, s, power=0.0, K=4_000_000):
    k = np.arange(1, K + 1, dtype=float)
    return np.sum(E_formula(k**2 * tau, s) / k ** (2 + 2 * power))


tau = 1e-6
for s in ("imp", "cn", "semi"):
    lim = {"imp": 0.5, "cn": 1.0, "semi": 0.5}[s]
    full = mode_sum(tau, s) + lim / 4e6
    close(f"riemann {s}", full / np.sqrt(tau), c2[s], rel=2e-3)
print("C^2", {s: round(v, 4) for s, v in c2.items()}, "C", {s: round(np.sqrt(v), 4) for s, v in c2.items()})
check("table C2", abs(c2["imp"] - 0.3049) < 5e-5 and abs(c2["cn"] - 0.4540) < 5e-5 and abs(c2["semi"] - 0.4323) < 5e-5,
      str(c2))
check("table C", abs(np.sqrt(c2["imp"]) - 0.552) < 5e-4 and abs(np.sqrt(c2["cn"]) - 0.674) < 5e-4
      and abs(np.sqrt(c2["semi"]) - 0.657) < 6e-4, str({s: np.sqrt(v) for s, v in c2.items()}))
# 分散の欠損 C'
d_imp = integrate.quad(lambda y: 1 / (2 * (2 + y * y)), 0, np.inf)[0]
close("C' imp", d_imp, np.pi / (4 * np.sqrt(2)))
d_semi = integrate.quad(lambda y: (0.5 - y * y / np.expm1(2 * y * y)) / y**2 if 0.01 < y < 15 else
                        (0.5 / y**2 if y >= 15 else 0.5), 0, 15)[0] + 0.5 / 15
print("C'", round(d_imp, 4), "semi", round(d_semi, 4))
check("C' table", abs(d_imp - 0.5554) < 5e-5 and abs(d_semi - 0.915) < 1e-3, f"{d_imp} {d_semi}")
k = np.arange(1, 4_000_001, dtype=float)
deficit = np.sum(1 / (2 * k**2) - 1 / (k**2 * (2 + k**2 * 0.01)))
print("deficit dt=0.01", round(deficit, 4))
close("deficit approx", deficit, d_imp * 0.1, rel=0.08)
close("deficit corrected", deficit, d_imp * 0.1 - 0.01 / 8, rel=1e-3)
# 全体の分散に対する比
close("sum var", np.sum(1 / (2 * k**2)), np.pi**2 / 12, rel=1e-6)

# ---- 有色ノイズ ----
for gam in (0.0, 0.5, 1.0):
    F = lambda y: E_formula(y * y, "imp") / y ** (2 + 2 * gam) if y > 1e-2 else 5 / 48 * y ** (2 - 2 * gam)
    val = integrate.quad(F, 0, 1e-2)[0] + integrate.quad(F, 1e-2, 1, limit=200)[0] + integrate.quad(F, 1, np.inf, limit=400)[0]
    theta = 0.5 + gam
    r = [mode_sum(t, "imp", gam) / t**theta / val for t in (1e-4, 1e-6)]
    check(f"colored gamma={gam}", abs(r[1] - 1) < 1e-3 and abs(r[0] - 1) < 5e-3, str(r))
    ts = np.array([2.0**-p for p in range(12, 19)])
    sl = np.polyfit(np.log(ts), [0.5 * np.log(mode_sum(t, "imp", gam, 10**6)) for t in ts], 1)[0]
    print("colored order gamma", gam, round(sl, 3))
    check(f"order gamma={gam}", abs(sl - theta / 2) < 0.012, str(sl))
# 端：gamma=3/2 では対数、gamma=2 では tau^2 * (5/48) zeta(2)
a, b = mode_sum(1e-6, "imp", 1.5), mode_sum(1e-8, "imp", 1.5)
slope = (b / 1e-16 - a / 1e-12) / np.log(100)
close("endpoint log coefficient", slope, 5 / 96, rel=2e-3)
close("endpoint gamma=2", mode_sum(1e-8, "imp", 2.0) / 1e-16, 5 / 48 * zeta(2.0), rel=3e-3)
# N^2 dt が小さいと次数1に近い
ts = np.array([2.0**-p for p in range(12, 17)])
sl = np.polyfit(np.log(ts), [0.5 * np.log(mode_sum(t, "imp", 0, 8)) for t in ts], 1)[0]
print("N=8 small dt slope", round(sl, 3))
check("finite-dim order 1", abs(sl - 1) < 0.05, str(sl))

# ---- 12-B の対照（独立な道）の理論値の傾き ----
lam = np.arange(1, 1025, dtype=float) ** 2
ts = np.array([2.0**-p for p in range(6, 11)])
ind = [np.sqrt(np.sum(-np.expm1(-2 * lam) / (2 * lam) + t / (1 + lam * t) ** 2 * (1 - (1 + lam * t) ** (-2 / t))
                      / (1 - (1 + lam * t) ** -2))) for t in ts]
sl = np.polyfit(np.log(ts), np.log(ind), 1)[0]
print("independent control: theoretical slope", round(sl, 4))
check("independent slope", abs(sl) < 0.02, str(sl))

# ---- 例題（Delta t = 0.01） ----
close("reidai err", [np.sqrt(c2["imp"]) * 0.01**0.25, np.sqrt(c2["cn"]) * 0.01**0.25,
                     np.sqrt(mode_sum(0.01, "imp")), np.sqrt(np.pi**2 / 12), deficit / (np.pi**2 / 12)],
      [0.175, 0.213, 0.17, 0.907, 0.066], rel=0.04)
print("reidai exact sums", np.sqrt(mode_sum(0.01, "imp")), np.sqrt(mode_sum(0.01, "cn")))

# ---- 計算量 ----
for al, be, order in ((0.5, 0.25, 1 / 6), (0.5, 1.0, 1 / 3), (0.5, 0.5, None)):
    if order is None:
        continue
    res = []
    for R in (1e8, 1e12):
        N = np.logspace(0, np.log10(R), 20001)
        res.append(np.min(N**-al + (R / N) ** -be))
    close(f"cost {order}", np.log(res[1] / res[0]) / np.log(1e4), -order, rel=1e-3)
res = []
for R in (1e12, 1e18):
    N = np.logspace(0, np.log10(R) / 2, 20001)
    res.append(np.min(N**-0.5 + (R / N**2) ** -0.5))
close("cost d B4", np.log(res[1] / res[0]) / np.log(1e6), -1 / 6, rel=1e-3)
e1 = 100**-0.5 + 10000**-0.25
e2 = 1000**-0.5 + 1000**-0.25
check("A3", abs(e1 - 0.2) < 1e-12 and abs(e2 - 0.2094) < 5e-4, f"{e1} {e2}")

# ---- 乗法的ノイズ ----
for t in (0.3, 1.0, 2.0):
    p2 = integrate.quad(lambda x: np.exp(-x * x / (2 * t)) / (4 * np.pi * t), -np.inf, np.inf)[0]
    close("heat kernel square", p2, 1 / np.sqrt(8 * np.pi * t))
for kap, t in ((1.5, 1.0), (0.7, 2.0), (2.0, 0.5)):
    m = lambda s: np.exp(kap**4 * s / 8) * (1 + erf(kap**2 * np.sqrt(s) / np.sqrt(8)))
    # s = t - u^2 で特異性を消す
    rhs = 1 + kap**2 / np.sqrt(8 * np.pi) * integrate.quad(lambda u: 2 * m(t - u * u), 0, np.sqrt(t))[0]
    close(f"volterra {kap} {t}", m(t), rhs)
    b = kap**2 / np.sqrt(8)
    from scipy.special import gamma as G
    close("series", m(t), sum(b**n * t ** (n / 2) / G(n / 2 + 1) for n in range(120)))
    Phi = 0.5 * (1 + erf(kap**2 * np.sqrt(t) / 2 / np.sqrt(2)))
    close("Phi form", m(t), 2 * np.exp(kap**4 * t / 8) * Phi)
exact = np.exp(1.5**4 / 8) * (1 + erf(1.5**2 / np.sqrt(8)))
print("exact second moment", round(exact, 4))
check("3.2751", abs(exact - 3.2751) < 5e-5)


def semi_discrete(dx, kap=1.5, t=1.0, n=4000):
    """半離散系の2次モーメントのヴォルテラ方程式を、台形型の積分で解く（格子の漸化式とは別の方法）。"""
    dt = t / n
    r = dt * np.arange(n + 1)
    # 核 K(r) = p_{2r}(0)/dx：格子熱核は e^{-4r/dx^2} I_0(4r/dx^2)
    prim = np.empty(n + 1)
    prim[0] = 0
    fine = lambda s: i0e(4 * s / dx**2) / dx
    for i in range(1, n + 1):
        prim[i] = prim[i - 1] + integrate.fixed_quad(fine, r[i - 1], r[i], n=20 if i < 5 else 4)[0]
    w = np.diff(prim)
    m = np.ones(n + 1)
    for i in range(1, n + 1):
        rest = np.dot(w[1:i], (m[i - 1:0:-1] + m[i - 2::-1]) / 2) if i > 1 else 0.0
        m[i] = (1 + kap**2 * (rest + w[0] * m[i - 1] / 2)) / (1 - kap**2 * w[0] / 2)
    return m[-1]


sd = {dx: semi_discrete(dx) for dx in (0.1, 0.05, 0.025)}
print("semi-discrete", {k: round(v, 4) for k, v in sd.items()}, "Richardson", round(2 * sd[0.025] - sd[0.05], 4))
check("semi vs exact", abs((2 * sd[0.025] - sd[0.05]) / exact - 1) < 0.002)


def renewal(dx, kap=1.5, t=1.0, L=20.0, r=0.2):
    n = int(round(L / dx))
    steps = int(round(t / (r * dx**2)))
    dt = t / steps
    a = dt / dx**2
    b2 = (1 - 4 * a * np.sin(np.pi * np.arange(n) / n) ** 2) ** 2
    K = np.empty(steps)
    p = np.ones(n)
    for m in range(steps):
        K[m] = p.mean()
        p = p * b2
    c = np.ones(steps + 1)
    w = kap**2 * dt / dx
    for m in range(1, steps + 1):
        c[m] = 1 + w * np.dot(K[:m], c[m - 1::-1])
    return c[-1]


lat = {dx: renewal(dx) for dx in (0.1, 0.05, 0.025)}
rich = 2 * lat[0.025] - lat[0.05]
print("lattice", {k: round(v, 4) for k, v in lat.items()}, "Richardson", round(rich, 4))
for dx, ref in ((0.1, 3.387), (0.05, 3.333), (0.025, 3.305)):
    check(f"lattice value {dx}", abs(lat[dx] - ref) < 5e-4, f"{lat[dx]}")
check("Richardson", abs(rich - 3.276) < 1.5e-3 and abs(rich / exact - 1) < 0.005, f"{rich}")

# ---- ストラトノビッチ型の補正とホイン法 ----
dx, kap, dt = 0.2, 1.3, 1e-4
A, _ = lap(5, 1.0)
u = np.array([0.7, -0.2, 1.1, 0.4])
nodes_, wts = np.polynomial.hermite_e.hermegauss(5)
wts = wts / wts.sum()
mean = np.zeros(4)
for j in range(4):
    # 1点 j の増分だけが j 成分の拡散に入る
    for xi, wt in zip(nodes_, wts):
        dW = np.sqrt(dt / dx) * xi
        uj = u + dt * A @ u
        pred_j = uj[j] + kap * u[j] * dW
        mean[j] += wt * (u[j] + dt / 2 * (A @ u)[j] + dt / 2 * (A @ uj)[j] + (kap * u[j] + kap * pred_j) / 2 * dW)
# 予測子の他の成分の乱数は、j 成分の平均には dt/2 (A·ノイズ) として入るだけで平均0
expected = u + dt * A @ u + kap**2 * u * dt / (2 * dx) + dt**2 / 2 * A @ A @ u
close("Heun one step", mean, expected, rel=1e-12, abs_=1e-14)
A, dx = lap(5)
m0 = expm(0.4 * (A + np.eye(4) * kap**2 / (2 * dx))) @ np.ones(4)
close("strato mean factor", m0, np.exp(0.4 * kap**2 / (2 * dx)) * (expm(0.4 * A) @ np.ones(4)))

# ---- 勾配系 ----
J = 6
dx = np.pi / J
V = lambda u: u**4 / 4 - u**2 / 2
energy = lambda u: dx * np.sum((np.diff(np.concatenate([[0], u, [0]])) / dx) ** 2) / 2 + dx * np.sum(V(u))
A, _ = lap(J)
u = np.linspace(-0.4, 0.9, J - 1) ** 2
grad = np.array([(energy(u + 1e-6 * e) - energy(u - 1e-6 * e)) / 2e-6 for e in np.eye(J - 1)])
close("gradient", -grad / dx, A @ u - (u**3 - u), rel=1e-6)

# ---- 本文・例題・演習の数値 ----
close("intro factor J=50", np.sqrt(50 / np.pi), 3.99, rel=2e-3)
close("A1", [np.sqrt(0.001 / 0.1**2), np.sqrt(0.001 / 0.1)], [0.316, 0.1], rel=2e-3)
close("reidai cell", [np.sqrt(0.01 / 0.1), np.sqrt(0.01 / 0.1**3)], [0.316, 3.16], rel=2e-3)
close("B2", 3 * np.pi / 32, solve_continuous_lyapunov(lap(4)[0], -np.eye(3) * 4 / np.pi)[0, 0])

# ---- 増分だけを使う下限、J=3、零次の項、2次元の値、2点関数の漸化式 ----
def _r(z):
    return 0.5 - np.tanh(z / 2) / z


_c2 = integrate.quad(lambda y: _r(y * y) / y**2 if y > 1e-2 else y * y / 24, 0, 50, limit=400)[0]
_c2 += integrate.quad(lambda y: (0.5 - 1 / y**2) / y**2, 50, np.inf)[0]
close("lower const", _c2, 0.2805, rel=2e-4)
close("lower sqrt", np.sqrt(_c2), 0.530, rel=1e-3)
for _z in [0.03, 0.7, 4.0, 30.0]:
    _a = -np.expm1(-_z)
    _m, _g = np.exp(-_z), _a / _z
    close("optimal e=r %g" % _z, 0.5 + _g**2 * _z / (1 - _m**2) - 2 * _g * _a / (1 - _m * np.exp(-_z)), _r(_z))
    # 1区間の残差分散を、細かい独立増分への分解で作る
    _M = 20000
    _f = np.exp(-_z * (1 - (np.arange(_M) + 0.5) / _M))
    close("residual %g" % _z, _z * (np.mean(_f**2) - np.mean(_f) ** 2) / (1 - _m**2), _r(_z), rel=1e-5)
    check("r bounds %g" % _z, 0 <= _r(_z) <= min(_z * _z / 24, 0.5))
for _dt in [1e-2, 1e-4]:
    _k = np.arange(1, 400001, dtype=float)
    close("R riemann %g" % _dt, (np.sum(_r(_k * _k * _dt) / _k**2) + 0.5 / 400000) / np.sqrt(_dt), _c2, rel=1e-3)
_A3, _dx3 = lap(3)
_C3 = solve_continuous_lyapunov(_A3, -np.eye(2) / _dx3)
close("J=3", _C3, np.pi / 18 * np.array([[2, 1], [1, 2]]))
_vals = []
for _J in [2, 4, 8, 16, 32]:
    _A, _dx = lap(_J)
    _C = solve_continuous_lyapunov(_A - np.eye(_J - 1), -np.eye(_J - 1) / _dx)
    _vals.append(_C[_J // 2 - 1, _J // 2 - 1])
close("mass term", _vals, [0.1758, 0.2120, 0.2246, 0.2281, 0.2290], rel=3e-4)
close("mass limit", np.tanh(np.pi / 2) / 4, 0.2293, rel=2e-4)
_V = []
for _J in [8, 16, 32, 64, 128]:
    _dx = np.pi / _J
    _k = np.arange(1, _J, 2)
    _mu = 4 / _dx**2 * np.sin(_k * _dx / 2) ** 2
    _V.append(2 / np.pi**2 * np.sum(1 / (_mu[:, None] + _mu[None, :])))
close("2D values", _V, [0.244, 0.300, 0.355, 0.410, 0.466], rel=2e-3)
close("2D step", _V[-1] - _V[-2], np.log(2) / (4 * np.pi), rel=2e-3)
# 2点関数の漸化式を、格子の共分散行列の漸化式と比べる
_J, _rho, _kap = 7, 0.2, 1.5
_dx = 2 * np.pi / _J
_dt = _rho * _dx**2
_I = np.eye(_J)
_P = (1 - 2 * _rho) * _I + _rho * (np.roll(_I, 1, 0) + np.roll(_I, -1, 0))
_M2, _R = np.ones((_J, _J)), np.ones(_J)
_p = {-1: _rho, 0: 1 - 2 * _rho, 1: _rho}
for _n in range(6):
    _M2 = _P @ _M2 @ _P.T + _kap**2 * _dt / _dx * np.diag(np.diag(_M2))
    _N = np.array([sum(_p[a] * _p[b] * _R[(r + b - a) % _J] for a in _p for b in _p) for r in range(_J)])
    _N[0] += _kap**2 * _dt / _dx * _R[0]
    _R = _N
close("two point recursion", _M2[0], _R)
close("z=1 ratios", [2 / (2 - 1), 2 / (2 + 1), 2 / (np.e**2 - 1)], [2, 2 / 3, 0.313], rel=2e-3)

# ---- 追加した段落の数値 ----
close("CN residual", (49 / 51) ** 10, 0.67, rel=2e-3)
close("richardson", [2 * 3.3048 - 3.3334, 2 * 3.3334 - 3.3868, (4 * 3.3048 - 3.3334) / 3], [3.2762, 3.2800, 3.2953], rel=2e-5)
close("ratio", (3.3868 - 3.3334) / (3.3334 - 3.3048), 1.87, rel=3e-3)
for _J in [8, 16, 32]:
    _A, _dx = lap(_J)
    _A2 = np.kron(_A, np.eye(_J - 1)) + np.kron(np.eye(_J - 1), _A)
    _x = _dx * np.arange(1, _J)
    for _phi in [np.ones((_J - 1) ** 2), np.sign(np.outer(np.sin(3 * _x), np.cos(_x))).ravel()]:
        _var = _dx**2 / 2 * _phi @ np.linalg.solve(-_A2, _phi)
        check("2D averaged bound J=%d" % _J, _var <= np.pi**4 / 16, _var)
_k, _t = 1.5, 1.0
_exact = 2 * np.exp(_k**4 * _t / 8) * 0.5 * (1 + erf(_k**2 * np.sqrt(_t) / 2 / np.sqrt(2)))
close("moment exact", _exact, 3.2751, rel=5e-5)
_k = 0.05
_exact = np.exp(_k**4 / 8) * (1 + erf(_k**2 / np.sqrt(8)))
close("moment small kappa", _exact - 1, _k**2 * np.sqrt(1 / (2 * np.pi)), rel=3e-3)

# ---- 打ち切りを含めた上界 ----
_k = np.arange(1, 200001, dtype=float)
for _dt in [10.0, 1.0, 0.1, 1e-3, 1e-5]:
    _z = _k * _k * _dt
    _a = -np.expm1(-_z)
    _e = np.where(_z < 2e-3, 5 / 48 * _z**2, 0.5 + 1 / (2 + _z) - 2 * _a / (_z + _a))
    check("total bound dt=%g" % _dt, np.sum(_e / _k**2) <= 2 * np.sqrt(_dt))
    check("e le min dt=%g" % _dt, np.all(_e <= np.minimum(1, np.where(_z <= 1, 3 / 8 * _z**2, 1)) + 1e-12))

# ---- N, M の決め方と安定条件の歩数 ----
check("NM bound", 2 * np.sqrt(1 / 40000) + 1 / 100 <= 0.02 + 1e-12)
close("NM asympt", (0.3049 / 0.01) ** 2, 930, rel=1e-3)
close("NM ratio", 40000 / 930, 43, rel=1e-2)
close("explicit steps", 2 / (np.pi / 100) ** 2, 2026.4, rel=1e-4)

print(f"{N_ALL - N_FAIL}/{N_ALL} passed")
sys.exit(1 if N_FAIL else 0)
