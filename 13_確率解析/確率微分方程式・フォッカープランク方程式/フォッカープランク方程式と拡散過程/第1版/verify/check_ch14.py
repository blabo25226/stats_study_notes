"""第14章（経路積分とオンサーガー・マハラップ汎関数）の検算。乱数は使わない。
不一致があれば非0で終わる。図 figs/ch14_mpp.pdf も作る。
"""
import pathlib
import sys
import numpy as np
import sympy as sp
from scipy.linalg import solve_banded
from scipy.optimize import minimize
from scipy.integrate import solve_bvp, solve_ivp

FIG = pathlib.Path(__file__).resolve().parent.parent / "figs" / "ch14_mpp.pdf"
fails = []


def ok(cond, msg):
    print(("OK  " if cond else "NG  ") + msg)
    if not cond:
        fails.append(msg)


# ---------- 1. 管の確率（偏微分方程式で直接計算） ----------
def tube(drift, delta, T=1.0, M=200, N=4000):
    """Y_t=X_t-phi(t) が [0,T] で (-delta,delta) にとどまる確率。drift(t,y) は Y のドリフト。
    後退方程式をクランク・ニコルソン法で解く（最初の4歩は後退オイラー法）。"""
    y = np.linspace(-delta, delta, M + 1)[1:-1]
    dy = 2 * delta / M
    dt = T / N
    u = np.ones_like(y)

    def bands(t):
        b = drift(t, y)
        lo = 0.5 / dy**2 - b / (2 * dy)
        up = 0.5 / dy**2 + b / (2 * dy)
        return lo, -np.ones_like(y) / dy**2, up

    t = T
    for n in range(N):
        th = 1.0 if n < 4 else 0.5
        lo, di, up = bands(t - th * dt)
        rhs = u + (1 - th) * dt * (di * u + np.r_[0.0, lo[1:] * u[:-1]] + np.r_[up[:-1] * u[1:], 0.0])
        ab = np.zeros((3, len(y)))
        ab[0, 1:] = -th * dt * up[:-1]
        ab[1] = 1 - th * dt * di
        ab[2, :-1] = -th * dt * lo[1:]
        u = solve_banded((1, 1), ab, rhs)
        t -= dt
    return u[M // 2 - 1]


b = lambda x: x - x**3
db = lambda x: 1 - 3 * x**2
zero = lambda t: 0.0 * t
s = lambda t: -(3 * t**2 - 2 * t**3)
ds = lambda t: -(6 * t - 6 * t**2)


def action(phi, dphi, T=1.0):
    t = np.linspace(0, T, 200001)
    f = 0.5 * (dphi(t) - b(phi(t)))**2 + 0.5 * db(phi(t))
    return np.trapz(f, t)


S1, S2 = action(zero, zero), action(s, ds)
ok(abs(S1 - 0.5) < 1e-10, f"S(0)=0.5 : {S1:.6f}")
print(f"    S(phi2)={S2:.6f}  exp(-S1)={np.exp(-S1):.5f}  exp(-S2)={np.exp(-S2):.5f}")
table = []
for delta in [0.5, 0.25, 0.125]:  # これより細いと確率が非常に小さく、桁落ちする
    p0 = tube(lambda t, y: 0.0 * y, delta)
    r1 = tube(lambda t, y: b(y), delta) / p0
    r2 = tube(lambda t, y: b(y + s(t)) - ds(t), delta) / p0
    table.append((delta, p0, r1, r2))
    print(f"    delta={delta}: P0={p0:.3e}  ratio1={r1:.5f}  ratio2={r2:.5f}")
e1 = [abs(r[2] - np.exp(-S1)) for r in table]
e2 = [abs(r[3] - np.exp(-S2)) for r in table]
ok(all(e1[i + 1] < e1[i] for i in range(2)) and e1[-1] < 3e-3, f"管の比1 -> exp(-S): 差 {e1[-1]:.2e}")
ok(all(e2[i + 1] < e2[i] for i in range(2)) and e2[-1] < 3e-3, f"管の比2 -> exp(-S): 差 {e2[-1]:.2e}")
# 本文の表の6値と exp(-S) の2値
printed = [(0.6423, 0.7265), (0.6152, 0.7248), (0.6090, 0.7257)]
for (d, _, r1, r2), (p1, p2) in zip(table, printed):
    ok(abs(r1 - p1) < 1e-4 and abs(r2 - p2) < 1e-4, f"表の値 delta={d}: {p1}, {p2}")
ok(abs(np.exp(-S1) - 0.6065) < 1e-4 and abs(np.exp(-S2) - 0.7257) < 1e-4, "表の exp(-S)")
# 格子を倍にしても表示の桁が変わらないこと
fine = tube(lambda t, y: b(y + s(t)) - ds(t), 0.25, M=400, N=8000) / tube(lambda t, y: 0 * y, 0.25, M=400, N=8000)
ok(abs(fine - table[1][3]) < 5e-4, f"格子の細分で比が変わらない: {abs(fine - table[1][3]):.1e}")
# 一般の乗法的雑音でない場合の確認: ランペルティ変換の恒等式
x = sp.symbols("x")
bb, sg = sp.Function("b")(x), sp.Function("s")(x)
beta = bb / sg - sp.diff(sg, x) / 2
lhs = sg * sp.diff(beta, x)
rhs = sp.diff(bb, x) - bb * sp.diff(sg, x) / sg - sg * sp.diff(sg, x, 2) / 2
ok(sp.simplify(lhs - rhs) == 0, "beta'(F(x)) = b' - b s'/s - s s''/2")

# ---------- 2. 勾配型の密度 ----------
# b=-x: E exp(-W_T^2/2 - 1/2∫W^2) = exp(-T/2) をリッカチ方程式で確かめる
T = 1.7
sol = solve_ivp(lambda t, y: [y[0]**2 - 1, -0.5 * y[0]], (0, T), [1.0, 0.0], rtol=1e-11, atol=1e-13)
# u(t,w)=exp(c - g w^2/2), 時間を逆にして g'=1-g^2, c'=-g/2
sol = solve_ivp(lambda r, y: [1 - y[0]**2, -0.5 * y[0]], (0, T), [1.0, 0.0], rtol=1e-11, atol=1e-13)
ok(abs(np.exp(sol.y[1, -1]) - np.exp(-T / 2)) < 1e-9, "E Z_T = 1 (OU)")


# b=tanh: 密度 N(y;x,T) cosh y/cosh x e^{-T/2} は2つの正規分布の混合
def N_(y, m, v):
    return np.exp(-(y - m)**2 / (2 * v)) / np.sqrt(2 * np.pi * v)


yy = np.linspace(-6, 8, 101)
x0, T = 0.7, 1.3
left = N_(yy, x0, T) * np.cosh(yy) / np.cosh(x0) * np.exp(-T / 2)
pp = (1 + np.tanh(x0)) / 2
right = pp * N_(yy, x0 + T, T) + (1 - pp) * N_(yy, x0 - T, T)
ok(np.max(np.abs(left - right)) < 1e-14, "tanh の密度 = 混合")

# ---------- 3. 評価点 alpha ----------
for al in [0.0, 0.5, 1.0]:
    for x0 in [0.3, 2.0]:
        h = 0.05
        y = np.linspace(x0 - 3, x0 + 3, 200001)
        xi = y - x0
        xa = x0 + al * xi
        q = np.exp(-(xi - h * 2 * np.sin(xa))**2 / (2 * h)) / np.sqrt(2 * np.pi * h) * (1 - al * h * 2 * np.cos(xa))
        m = np.trapz(q, y)
        ok(abs(m - 1) < 1e-9, f"q_alpha の積分=1 (alpha={al}, x={x0}): {m:.12f}")
al, x0 = 0.7, 0.4
res = []
for h in [1e-2, 1e-3, 1e-4, 1e-5]:
    worst = 0
    for c in [-2.0, -1.0, 0.5, 1.5]:
        xi = c * np.sqrt(h)
        bx = lambda z: 2 * np.sin(z)
        xa = x0 + al * xi
        lr = (-(xi - h * bx(xa))**2 + (xi - h * bx(x0))**2) / (2 * h) + np.log(1 - al * h * 2 * np.cos(xa))
        worst = max(worst, abs(lr - al * 2 * np.cos(x0) * (xi**2 - h)) / h**1.5)
    res.append(worst)
ok(max(res) < 20 and abs(res[-1] - res[-2]) < 0.05 * res[-2], f"log(q_a/q_0)-主項 = O(h^1.5): {np.round(res, 3)}")

# ---------- 4. ばね（OU）の経路積分 ----------
kap, eps, T, x0, y1 = 1.3, 0.7, 2.0, 1.0, -0.4
v = (1 - np.exp(-2 * kap * T)) / (2 * kap)
exact = N_(y1, x0 * np.exp(-kap * T), eps * v)
for n in [50, 400]:
    h = T / n
    r = 1 - kap * h
    # xi = A x_inner + c,  A は n×(n-1)
    A = np.zeros((n, n - 1))
    c = np.zeros(n)
    for k in range(n - 1):
        A[k, k] = 1
        A[k + 1, k] = -r
    c[0] = -r * x0
    c[n - 1] = y1
    H = A.T @ A / (eps * h)
    g = A.T @ c / (eps * h)
    xs = -np.linalg.solve(H, g)
    Amin = np.sum((A @ xs + c)**2) / (2 * eps * h)
    sign, ld = np.linalg.slogdet(H)
    pn = np.exp(-Amin - n / 2 * np.log(2 * np.pi * eps * h) + (n - 1) / 2 * np.log(2 * np.pi) - ld / 2)
    vn = eps * h * np.sum(r**(2 * np.arange(n)))
    ok(abs(pn / N_(y1, r**n * x0, vn) - 1) < 1e-9, f"ガウス積分 = 正規密度 (n={n})")
    print(f"    n={n}: p_n={pn:.6f}  exact={exact:.6f}")
ok(abs(pn / exact - 1) < 0.01, "p_n -> OU の遷移密度")
# 停留の道と作用
t = np.linspace(0, T, 200001)
path = (x0 * np.sinh(kap * (T - t)) + y1 * np.sinh(kap * t)) / np.sinh(kap * T)
dp = np.gradient(path, t, edge_order=2)
Imin = np.trapz((dp + kap * path)**2, t) / (2 * eps)
ok(abs(Imin - (y1 - x0 * np.exp(-kap * T))**2 / (2 * eps * v)) < 1e-6, f"停留の道の作用 {Imin:.6f}")
formal = (2 * np.pi * eps * T)**-0.5 * (np.sinh(kap * T) / (kap * T))**-0.5 * np.exp(kap * T / 2 - Imin)
ok(abs(formal / exact - 1) < 1e-6, "前因子と作用から厳密な密度")
# 行列式の比を離散の固有値で
n = 4000
h = T / n
lam = 4 / h**2 * np.sin(np.arange(1, n) * np.pi / (2 * n))**2
ok(abs(np.exp(np.sum(np.log1p(kap**2 / lam))) / (np.sinh(kap * T) / (kap * T)) - 1) < 1e-3, "det比 = sinh(kT)/(kT)")

# ---------- 5. 二重井戸の最小の道 ----------
T = 5.0
N = 500
h = T / N


def J(inner, eps):
    p = np.r_[0.0, inner, 0.0]
    d = np.diff(p) / h
    U = 0.5 * (b(p)**2 + eps * db(p))
    w = np.full(N + 1, h)
    w[[0, -1]] = h / 2
    val = 0.5 * h * np.sum(d**2) + np.sum(w * U)
    dU = b(p) * db(p) + 0.5 * eps * (-6 * p)
    grad = -np.diff(d) + h * dU[1:-1]
    return val, grad


tt = np.linspace(0, T, N + 1)
results = {}
for eps in [0.6, 0.4, 0.2, 0.1, 0.05]:
    best = None
    for amp in [0.0, -0.1, -0.6, -1.0]:
        init = amp * np.sin(np.pi * tt / T)[1:-1]
        r = minimize(J, init, args=(eps,), jac=True, method="BFGS" if amp == 0 else "L-BFGS-B",
                     options={"maxiter": 20000, "gtol": 1e-10})
        if best is None or r.fun < best.fun - 1e-10:
            best = r
    J0 = J(np.zeros(N - 1), eps)[0]
    p = np.r_[0.0, best.x, 0.0]
    if p[N // 2] > 0:
        p = -p
    results[eps] = (p, best.fun, J0)
    print(f"    eps={eps}: phi(T/2)={p[N//2]:+.4f}  J_min={best.fun:.5f}  J(0)={J0:.5f}  diff={J0-best.fun:.5f}")
ec = (1 + np.pi**2 / T**2) / 3
print(f"    eps_c={ec:.4f}")
ok(results[0.6][0][N // 2] < -0.5, "eps=0.6>eps_c で非零の道")
# 別の方法: 境界値問題を解いて同じ道が出ること
for eps in [0.6, 0.2]:
    p = results[eps][0]
    f = lambda t, y: np.vstack([y[1], b(y[0]) * db(y[0]) - 3 * eps * y[0]])
    guess = np.vstack([p, np.gradient(p, tt)])
    sol = solve_bvp(f, lambda ya, yb: [ya[0], yb[0]], tt, guess, tol=1e-8, max_nodes=100000)
    ok(sol.success and np.max(np.abs(sol.sol(tt)[0] - p)) < 2e-3,
       f"BVP と一致 (eps={eps}): {np.max(np.abs(sol.sol(tt)[0]-p)):.1e}")
    E = 0.5 * sol.sol(tt)[1]**2 - 0.5 * (b(sol.sol(tt)[0])**2 + eps * db(sol.sol(tt)[0]))
    ok(np.ptp(E) < 1e-5, f"第1積分が一定 (eps={eps}): {np.ptp(E):.1e}")
ok(np.max(np.abs(results[0.05][0])) < 0.05, "eps=0.05 では道は 0 に近い")
# 本文の例題の値
for eps, val in [(0.6, -1.23), (0.4, -1.17), (0.2, -1.09)]:
    ok(abs(results[eps][0][N // 2] - val) < 0.01, f"中央の値 eps={eps}: {val}")
for eps in [0.1, 0.05]:
    ok(np.max(np.abs(results[eps][0])) < 1e-3, f"eps={eps} の最小の道は 0")
ok(abs(results[0.2][1] - 0.299) < 5e-4 and abs(results[0.2][2] - 0.5) < 1e-10, "eps=0.2: G は 0.299 と 0.5")

# 図
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(5.6, 2.7))
styles = {0.6: "-", 0.4: "--", 0.2: "-.", 0.1: ":", 0.05: (0, (5, 1))}
for eps, (p, *_) in results.items():
    ax.plot(tt, p, linestyle=styles[eps], lw=1.6, label=rf"$\varepsilon={eps}$")
ax.axhline(-1, color="gray", lw=0.7)
ax.set_xlabel("$t$")
ax.set_ylabel(r"$\varphi_\varepsilon(t)$")
ax.set_ylim(-1.32, 0.34)
ax.legend(ncol=5, fontsize=8, loc="upper center", frameon=False, handlelength=1.8, columnspacing=1.0)
fig.tight_layout()
FIG.parent.mkdir(exist_ok=True)
fig.savefig(FIG)

# ---------- 6. 演習の数値 ----------
# A1: b=-x, T=1, phi1=0 と phi2=t
S = lambda phi, dphi: np.trapz(0.5 * (dphi + phi)**2 - 0.5, tt / 5)
u = tt / 5
ok(abs(S(0 * u, 0 * u) + 0.5) < 1e-12 and abs(S(u, 1 + 0 * u) - (7 / 6 - 0.5)) < 1e-4, "演習A1: S=-1/2, 2/3")
# B2: b=-k x の最小作用
kap, T, x0, y1 = 0.8, 1.5, 0.5, 1.2
t = np.linspace(0, T, 200001)
path = (x0 * np.sinh(kap * (T - t)) + y1 * np.sinh(kap * t)) / np.sinh(kap * T)
dp = np.gradient(path, t, edge_order=2)
I = np.trapz(0.5 * (dp + kap * path)**2, t)
v = (1 - np.exp(-2 * kap * T)) / (2 * kap)
ok(abs(I - (y1 - x0 * np.exp(-kap * T))**2 / (2 * v)) < 1e-6, "演習B2: 最小作用")
# C1: T=pi, eps>2/3
ok(abs((1 + np.pi**2 / np.pi**2) / 3 - 2 / 3) < 1e-15, "演習C1: eps_c=2/3")



# D1: eps_*(T) = inf N/D / 3 （N=∫(φ'^2+b^2)、D=∫φ^2）
def eps_star(T, n):
    h = T / n
    t = np.linspace(0, T, n + 1)

    def f(inner):
        p = np.r_[0.0, inner, 0.0]
        d = np.diff(p) / h
        num = h * np.sum(d**2) + h * np.sum(b(p)**2)
        den = h * np.sum(p**2)
        g_num = -2 * np.diff(d) + h * (2 * b(p) * db(p))[1:-1]
        return np.log(num / den), g_num / num - 2 * h * inner / den

    init = np.minimum(1.0, np.minimum(t, T - t))[1:-1]
    r = minimize(f, init, jac=True, method="L-BFGS-B",
                 options={"maxiter": 200000, "maxfun": 400000, "ftol": 1e-15, "gtol": 1e-10, "maxcor": 50})
    return np.exp(r.fun) / 3


for T, val, tval, tol in [(5, 0.161, 0.80, 5e-4), (10, 0.055, 0.55, 5e-4), (20, 0.022, 0.44, 5e-4),
                          (40, 0.0097, 0.39, 5e-5), (80, 0.0045, 0.36, 5e-5)]:
    e1, e2 = eps_star(T, 800), eps_star(T, 1600)
    ok(abs(e1 - e2) < 2e-6 and abs(e2 - val) < tol and abs(T * e2 - tval) < 5e-3
       and e2 >= 1 / (3 * (T + 2 * T**(2 / 3))), f"演習D1: T={T} eps*={e2:.6f} T eps*={T * e2:.4f}")

if fails:
    print("FAILED", fails)
    sys.exit(1)
print("ALL OK")
