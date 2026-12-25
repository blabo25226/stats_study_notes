"""第7章の式・数値・反例の検算。失敗したら非0で終わる。

使い方: PYTHONIOENCODING=utf-8 python check_ch07.py
"""
import numpy as np
import scipy
import scipy.special
import scipy.stats
from scipy.integrate import quad, solve_ivp
from scipy.linalg import expm, solve_continuous_lyapunov

n_ok = 0


def ok(cond, name):
    global n_ok
    assert cond, name
    n_ok += 1


def close(a, b, name, tol=1e-7):
    ok(np.allclose(a, b, rtol=tol, atol=tol), f"{name}: {a} != {b}")


def ode(f, y0, T):
    s = solve_ivp(f, (0, T), y0, rtol=1e-11, atol=1e-13)
    return s.y[:, -1]


rng = np.random.default_rng(7)

# --- 線形SDEのモーメント（命題の式と、閉じた形の比較）
for x in (-1.5, 0.3, 2.0):
    for T in (0.4, 1.3):
        # 演習B1
        m, v = ode(lambda t, y: [y[0], 3 * y[1] + (y[0] + 2) ** 2], [x, 0.0], T)
        close(m, x * np.exp(T), "B1 mean")
        close(v, x**2 * (np.exp(3 * T) - np.exp(2 * T)) + 2 * x * (np.exp(3 * T) - np.exp(T))
              + 4 / 3 * (np.exp(3 * T) - 1), "B1 var")
        # 演習A1
        _, v = ode(lambda t, y: [-y[0], -2 * y[1] + np.exp(-2 * t)], [0.0, 0.0], T)
        close(v, T * np.exp(-2 * T), "A1 var")
# 演習B2: dX=(2-X)/(2-t)dt+2dW のモーメントと条件つき分布
for T in (0.5, 1.0, 1.5):
    m, v = ode(lambda t, y: [(2 - y[0]) / (2 - t), -2 * y[1] / (2 - t) + 4], [0.0, 0.0], T)
    close([m, v], [T, 2 * T * (2 - T)], "B2 moments")
cov = 2.0 * np.exp(-quad(lambda u: 1 / (2 - u), 1.0, 1.5)[0])
close(cov, 1.0, "B2 cov")
close([1.5 - cov / 2.0, 1.5 - cov**2 / 2.0], [1.0, 1.0], "B2 conditional at y=0")
close(1 - scipy.stats.norm.cdf(1.0), 0.1587, "B2 prob", tol=2e-4)
# 演習A2
m, v = ode(lambda t, y: [2 * (1 - y[0]), -4 * y[1] + 1], [3.0, 0.0], 0.7)
close([m, v], [1 + 2 * np.exp(-1.4), (1 - np.exp(-2.8)) / 4], "A2")

# --- 例題(X+1)dW: 解の公式と (xi+1)Phi-1 を同じ道で比べる（離散化誤差の範囲）
N = 200000
h = 1.0 / N
dW = rng.standard_normal(N) * np.sqrt(h)
W = np.concatenate([[0], np.cumsum(dW)])
t = np.linspace(0, 1, N + 1)
Phi = np.exp(W - t / 2)
xi = 0.7
brace = xi - np.sum(1 / Phi[:-1]) * h + np.sum(dW / Phi[:-1])
close(Phi[-1] * brace, (xi + 1) * Phi[-1] - 1, "shift example", tol=3e-2)
# 補正の項 -B beta を落とすと合わないこと
wrong = Phi[-1] * (xi + np.sum(dW / Phi[:-1]))
ok(abs(wrong - ((xi + 1) * Phi[-1] - 1)) > 0.3, "correction needed")

# --- 加法的雑音の共分散
A = np.array([[-0.5, 1.0], [-1.0, -0.2]])
S = np.array([[0.0, 0.0], [0.3, 1.0]])
Q = S @ S.T
S0 = np.array([[1.0, 0.2], [0.2, 0.5]])
T = 1.1
y = ode(lambda t, y: (A @ y.reshape(2, 2) + y.reshape(2, 2) @ A.T + Q).ravel(), S0.ravel(), T)
integ = np.array([[quad(lambda u: (expm(A * u) @ Q @ expm(A.T * u))[i, j], 0, T)[0] for j in range(2)] for i in range(2)])
close(y.reshape(2, 2), expm(A * T) @ S0 @ expm(A.T * T) + integ, "Sigma(t)")

# --- 振動子の定常共分散
for k, g, nu in [(2.0, 1.0, 1.0), (0.5, 3.0, 0.7)]:
    A = np.array([[0, 1], [-k, -g]])
    Q = np.array([[0, 0], [0, nu**2]])
    close(solve_continuous_lyapunov(A, -Q), np.diag([nu**2 / (2 * g * k), nu**2 / (2 * g)]), "osc")
# 演習A4
A = np.array([[-1.0, 1.0], [0.0, -2.0]])
close(solve_continuous_lyapunov(A, -np.eye(2)), np.array([[7, 1], [1, 3]]) / 12, "A4")
# 回転つき: どのcでも Sigma=I
for c in (0.0, 2.0, -5.0):
    A = -np.eye(2) + c * np.array([[0, 1], [-1, 0]])
    close(solve_continuous_lyapunov(A, -2 * np.eye(2)), np.eye(2), "rotation")
# 可制御性の例
A = np.diag([1.0, -1.0])
s = np.array([[0.0], [1.0]])
ok(np.linalg.matrix_rank(np.hstack([s, A @ s])) == 1, "not controllable")

# --- 非可換な例
A = np.array([[0.0, 1], [0, 0]])
B = np.array([[0.0, 0], [1, 0]])
ok(not np.allclose(A @ B, B @ A), "noncommute")
close(B @ B, 0, "B^2")
tt, w = 0.8, -1.3
u = tt * w
C = sum(u**n / scipy.special.factorial(2 * n) for n in range(20))
close(expm(A * tt + B * w)[0, 0], C, "exp(1,1)")
# E C(tW_t) = sum t^{3k} (2k-1)!! / (4k)!
for tt in (0.5, 1.5):
    series = sum(tt ** (3 * k) * scipy.special.factorial2(2 * k - 1) / scipy.special.factorial(4 * k)
                 for k in range(1, 15)) + 1
    z, wz = np.polynomial.hermite_e.hermegauss(120)
    vals = sum((tt * np.sqrt(tt) * z) ** n / scipy.special.factorial(2 * n) for n in range(40))
    close(np.dot(wz, vals) / np.sqrt(2 * np.pi), series, "E C")
    ok(series > 1, "mean >1")
z, wz = np.polynomial.hermite_e.hermegauss(60)
small = 0.1
val = wz @ sum((small**1.5 * z) ** n / scipy.special.factorial(2 * n) for n in range(12)) / np.sqrt(2 * np.pi)
close((val - 1) / small**3, 1 / 24, "t^3/24", tol=1e-4)
# 2次モーメント (C2)
for T in (0.5, 2.0, 4.0):
    p = ode(lambda t, y: [2 * y[1], y[2], y[0]], [1.0, 0, 0], T)
    lam = 2 ** (1 / 3)
    close(p[0], (np.exp(lam * T) + 2 * np.exp(-lam * T / 2) * np.cos(np.sqrt(3) * lam * T / 2)) / 3, "C2 p11")

# --- OU過程
th, mu, sg = 1.7, 0.4, 0.9
v = lambda s: sg**2 * (1 - np.exp(-2 * th * s)) / (2 * th)
close(v(0.3) * np.exp(-2 * th * 0.5) + v(0.5), v(0.8), "semigroup")
s_, t_ = 0.6, 1.5
close(np.exp(-th * (t_ - s_)) * v(s_), sg**2 / (2 * th) * (np.exp(-th * (t_ - s_)) - np.exp(-th * (t_ + s_))), "cov fixed start")
# オイラー法の定常分散
for hh in (0.5, 0.125):
    close(hh / (1 - (1 - hh) ** 2), 0.5 / (1 - hh / 2), "EM var")

# --- ブラウン橋
for T, s_, t_ in [(1.0, 0.2, 0.7), (3.0, 1.0, 2.9)]:
    cov = (T - s_) * (T - t_) * quad(lambda u: (T - u) ** -2, 0, s_)[0]
    close(cov, s_ * (T - t_) / T, "bridge cov")
    b = 2.3
    close((T - t_) * quad(lambda s: b / (T - s) ** 2, 0, t_)[0], b * t_ / T, "bridge drift")
# 演習C1の分散
T = 1.4
for k in (0.2, 0.5, 1.0, 2.5):
    for t_ in (0.3, 1.3):
        V = (T - t_) ** (2 * k) * quad(lambda s: (T - s) ** (-2 * k), 0, t_)[0]
        if k == 0.5:
            close(V, (T - t_) * np.log(T / (T - t_)), "C1 half")
        else:
            close(V, ((T - t_) - (T - t_) ** (2 * k) * T ** (1 - 2 * k)) / (2 * k - 1), "C1")


# --- ランペルティ変換: mu=b/sigma - sigma'/2
def lam_mu(b, s, x, d=1e-6):
    return b(x) / s(x) - (s(x + d) - s(x - d)) / (4 * d)


xs = np.linspace(-2, 2, 9)
sq = lambda x: np.sqrt(1 + x**2)
close(lam_mu(lambda x: x / 2 + sq(x), sq, xs), np.ones_like(xs), "sinh example")
close(lam_mu(lambda x: x / 2, sq, xs), np.zeros_like(xs), "A3")
close(lam_mu(lambda x: -0.5 * np.exp(-2 * x), lambda x: np.exp(-x), xs), np.zeros_like(xs), "exp example")
k, m, nu = 1.3, 0.8, 0.6
xp = np.linspace(0.2, 3, 8)
y = 2 * np.sqrt(xp) / nu
close(lam_mu(lambda x: k * (m - x), lambda x: nu * np.sqrt(x), xp), (4 * k * m - nu**2) / (2 * nu**2 * y) - k * y / 2, "CIR lamperti")
ylog = np.log(xp) / nu
a_, K_ = 0.9, 2.5
close(lam_mu(lambda x: a_ * x, lambda x: nu * x, xp), np.full_like(xp, a_ / nu - nu / 2), "GBM lamperti")
close(lam_mu(lambda x: a_ * x * (1 - x / K_), lambda x: nu * x, xp),
      a_ * (1 - np.exp(nu * ylog) / K_) / nu - nu / 2, "logistic lamperti")

# --- CIR のモーメント（分散のODEと式）
x, V0 = 2.0, 0.3
for T in (0.3, 2.0):
    m1, V = ode(lambda t, y: [k * (m - y[0]), -2 * k * y[1] + nu**2 * y[0]], [x, V0], T)
    e1, e2 = np.exp(-k * T), np.exp(-2 * k * T)
    close(m1, m + (x - m) * e1, "CIR mean")
    close(V, e2 * V0 + nu**2 * m / (2 * k) * (1 - e2) + nu**2 * (x - m) / k * (e1 - e2), "CIR var")
    _, V = ode(lambda t, y: [k * (m - y[0]), -2 * k * y[1] + nu**2 * y[0]], [x, 0.0], T)
    close(V, x * nu**2 / k * (e1 - e2) + m * nu**2 / (2 * k) * (1 - e1) ** 2, "CIR var fixed")
q, rate = 2 * k * m / nu**2, 2 * k / nu**2
close([q / rate, q / rate**2], [m, m * nu**2 / (2 * k)], "gamma moments")
# 2乗和: f=|y|^2 に生成作用素を差分で当てると、ドリフトは kappa(mu-f)、拡散係数の2乗は nu^2 f
for d in (1, 2, 3):
    yv = rng.standard_normal(d)
    f = lambda z: np.sum(z**2)
    eps = 1e-4
    E_ = np.eye(d) * eps
    grad = np.array([(f(yv + e_) - f(yv - e_)) / (2 * eps) for e_ in E_])
    hess = np.array([(f(yv + e_) - 2 * f(yv) + f(yv - e_)) / eps**2 for e_ in E_])
    close(np.dot(-k / 2 * yv, grad) + nu**2 / 8 * hess.sum(), k * (d * nu**2 / (4 * k) - f(yv)), "square drift", tol=1e-5)
    close(np.sum((nu / 2 * grad) ** 2), nu**2 * f(yv), "square diffusion")
# 反例（X<0 から出発）: 定理の分散の式は t0 で負になる
for xneg in (-0.3, -2.0):
    t0 = np.log((m - xneg) / m) / k
    e1, e2 = np.exp(-k * t0), np.exp(-2 * k * t0)
    formula = nu**2 * m / (2 * k) * (1 - e2) + nu**2 * (xneg - m) / k * (e1 - e2)
    close(formula, nu**2 / (2 * k) * (1 - e1) * (m * xneg / (m - xneg)), "negative start formula")
    ok(formula < 0, "negative variance")
# 例題（ずれが半分になる時刻）
m1, V = ode(lambda t, y: [2 - y[0], -2 * y[1] + y[0]], [5.0, 0.0], np.log(2))
close([m1, V], [3.5, 1.5], "CIR half")

# --- ロジスティック: 雑音なしと 1/X の式
r, K, x = 1.2, 3.0, 0.5
sol = ode(lambda t, y: [r * y[0] * (1 - y[0] / K)], [x], 2.0)[0]
close(sol, x * np.exp(2 * r) / (1 + r * x / K * (np.exp(2 * r) - 1) / r), "logistic nu=0")
# 雑音ありは細かいミルスタイン法の道と比べる
nu = 0.5
Phi = np.exp((r - nu**2 / 2) * t + nu * W)
I = np.concatenate([[0], np.cumsum((Phi[1:] + Phi[:-1]) / 2) * h])
exact = x * Phi[-1] / (1 + r * x / K * I[-1])
X = x
for d in dW:
    X += r * X * (1 - X / K) * h + nu * X * d + 0.5 * nu**2 * X * (d * d - h)
close(X, exact, "logistic path", tol=2e-3)
# ストラトノビッチ版: 補正を足したドリフトは、増加率 r2、収容力 K2 のロジスティック型
r2, K2 = r + nu**2 / 2, K * (r + nu**2 / 2) / r
xx = np.linspace(0.1, 4, 7)
half = nu * xx * (nu * (xx + 1e-6) - nu * (xx - 1e-6)) / 4e-6
close(r * xx * (1 - xx / K) + half, r2 * xx * (1 - xx / K2), "strat")

# --- 積分観測
th, sg = 1.3, 0.8
for T in (0.05, 0.7, 3.0):
    e = np.exp(-th * T)
    g = lambda u: (1 - np.exp(-th * u)) / th
    f = lambda u: np.exp(-th * u)
    vx = sg**2 * quad(lambda u: f(u) ** 2, 0, T)[0]
    c = sg**2 * quad(lambda u: f(u) * g(u), 0, T)[0]
    vi = sg**2 * quad(lambda u: g(u) ** 2, 0, T)[0]
    close(c, sg**2 * (1 - e) ** 2 / (2 * th**2), "cov XI")
    close(vi, sg**2 / th**2 * (T - 2 * (1 - e) / th + (1 - e * e) / (2 * th)), "var I")
    v0 = sg**2 / (2 * th)
    close(vx + e**2 * v0, v0, "st var X")
    close(c + e * g(T) * v0, sg**2 * (1 - e) / (2 * th**2), "st cov")
    close(vi + g(T) ** 2 * v0, sg**2 / th**2 * (T - (1 - e) / th), "st var I")
D = 0.6
rho = np.exp(-th * D)
from scipy.integrate import dblquad
for kk in (1, 2, 4):
    val = dblquad(lambda t_, s_: sg**2 / (2 * th) * np.exp(-th * (t_ - s_)), 0, D, lambda s_: kk * D, lambda s_: (kk + 1) * D)[0]
    close(val, sg**2 / (2 * th**3) * (1 - rho) ** 2 * rho ** (kk - 1), "cov Y")
close(sg**2 / th**2 * (1e-3 - (1 - np.exp(-th * 1e-3)) / th), sg**2 / (2 * th) * 1e-6, "small t stationary", tol=1e-6)

# --- 追加の例題
a, b, nu, x = 1.3, 0.9, 0.7, 2.0
q = ode(lambda t, y: [a - b * y[0], (nu**2 - 2 * b) * y[1] + 2 * a * y[0]], [x, x**2], 40.0)
close(q[1] - q[0] ** 2, a**2 * nu**2 / (b**2 * (2 * b - nu**2)), "immigration var", tol=1e-6)
Sig = ode(lambda t, y: [2 * y[1], y[2], 0.49], [0, 0, 0], 1.7)
close(Sig, 0.49 * np.array([1.7**3 / 3, 1.7**2 / 2, 1.7]), "integrated BM")
close(Sig[1] / np.sqrt(Sig[0] * Sig[2]), np.sqrt(3) / 2, "corr")
close(dblquad(lambda t_, s_: min(s_, t_) - s_ * t_, 0, 1, 0, 1)[0], 1 / 12, "bridge average", tol=1e-6)
A = -np.eye(2) + 2.0 * np.array([[0, 1], [-1, 0]])
close(expm(A * 0.6), np.exp(-0.6) * np.array([[np.cos(1.2), np.sin(1.2)], [-np.sin(1.2), np.cos(1.2)]]), "rot cov")
# OU の条件つき最尤推定量は、数値最適化の結果と一致する
from scipy.optimize import minimize
xs_ = [0.0]
for _ in range(200):
    xs_.append(0.3 + 0.6 * xs_[-1] + 0.5 * rng.standard_normal())
xs_ = np.array(xs_)
xm, xp_ = xs_[:-1], xs_[1:]
rh = np.sum((xm - xm.mean()) * (xp_ - xp_.mean())) / np.sum((xm - xm.mean()) ** 2)
ch = xp_.mean() - rh * xm.mean()
vh = np.mean((xp_ - ch - rh * xm) ** 2)
nll = lambda z: 100 * z[2] + np.sum((xp_ - z[0] - z[1] * xm) ** 2) / (2 * np.exp(z[2]))
opt = minimize(nll, [0, 0, 0], method="BFGS", options={"gtol": 1e-10})
close([opt.x[0], opt.x[1], np.exp(opt.x[2])], [ch, rh, vh], "OU mle", tol=1e-4)
# ロジスティックの平均の上界（同じ式を大きな標本で）
r, K, x, nu, T = 1.0, 2.0, 0.5, 0.8, 1.0
n_, N_ = 20000, 200
hh = T / N_
Wp = np.zeros(n_)
Ip = np.zeros(n_)
Ph = np.ones(n_)
for k_ in range(N_):
    Wp += rng.standard_normal(n_) * np.sqrt(hh)
    new = np.exp((r - nu**2 / 2) * (k_ + 1) * hh + nu * Wp)
    Ip += hh * (Ph + new) / 2
    Ph = new
Xs = x * Ph / (1 + r * x / K * Ip)
y_det = x * np.exp(r * T) / (1 + x / K * (np.exp(r * T) - 1))
ok(Xs.mean() + 4 * Xs.std() / np.sqrt(n_) < y_det, "mean below deterministic")

# 2段の系と、厳密な遷移の共分散の式
a, c, k, nu = 1.4, 0.6, 2.0, 0.7
A = np.array([[-a, 0], [k, -c]])
Si = solve_continuous_lyapunov(A, -np.diag([nu**2, 0]))
close(Si, nu**2 * np.array([[1 / (2 * a), k / (2 * a * (a + c))], [k / (2 * a * (a + c)), k**2 / (2 * a * c * (a + c))]]), "cascade")
close(Si[0, 1] / np.sqrt(Si[0, 0] * Si[1, 1]), np.sqrt(c / (a + c)), "cascade corr")
h_ = 0.4
Sh = ode(lambda t, y: (A @ y.reshape(2, 2) + y.reshape(2, 2) @ A.T + np.diag([nu**2, 0])).ravel(), np.zeros(4), h_)
close(Sh.reshape(2, 2), Si - expm(A * h_) @ Si @ expm(A.T * h_), "exact step cov")

print(f"numpy {np.__version__}, scipy {scipy.__version__}")
print(f"all {n_ok} checks passed")
