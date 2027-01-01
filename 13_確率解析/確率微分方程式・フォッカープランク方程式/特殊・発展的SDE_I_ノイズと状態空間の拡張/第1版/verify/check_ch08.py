"""第8章の本文と解答の式・数値の検算。本文の式を写すのではなく、数値積分、行列の計算、
記号計算での代入など、別の方法と比べる。不一致なら非0で終了する。"""
import numpy as np
import sympy as sp
from scipy.integrate import quad, solve_ivp
from scipy.linalg import expm, solve_continuous_lyapunov
from scipy.special import gamma as Gamma

done = []


def ok(name, cond):
    assert cond, name
    done.append(name)


def close(a, b, tol=1e-7):
    return np.allclose(a, b, rtol=tol, atol=tol)


def cov_quad(K, s, t):
    return quad(lambda r: K(s - r) * K(t - r), 0, s, limit=200)[0]


# 図8.1 の曲線: 記憶核 2e^{-t} の自由粒子を行列指数で解いた速度
A0 = np.array([[0.0, 1.0], [-2.0, -1.0]])  # (v, z)
for t in [0.3, 1.0, 2.5, 6.0]:
    u = expm(A0 * t)[0, 0]
    formula = np.exp(-t / 2) * (np.cos(1.32288 * t) + np.sin(1.32288 * t) / (2 * 1.32288))
    ok(f"fig1 {t}", close(u, formula, 1e-4))
ok("fig1 negative", min(expm(A0 * t)[0, 0] for t in np.linspace(0, 8, 400)) < -0.1)

# 分数核の分散と増分の分散
for alpha, t in [(0.75, 1.0), (0.6, 2.3), (0.9, 0.4)]:
    # u = y^{1/(2a-1)} の置換で特異性を消して積分する
    p = 2 * alpha - 1
    num = quad(lambda y: (y ** (1 / p)) ** (2 * alpha - 2) * y ** (1 / p - 1) / p, 0, t**p)[0] / Gamma(alpha) ** 2
    ok("frac var", close(num, t**p / (p * Gamma(alpha) ** 2), 1e-6))
alpha, h = 0.75, 0.2
inc = [quad(lambda u: ((u + h) ** (alpha - 1) - u ** (alpha - 1)) ** 2, 0, t, limit=200)[0] for t in [0.5, 1, 2, 4]]
ok("increments grow", all(a < b for a, b in zip(inc, inc[1:])))
ok("A1 ratio", close((16.0**0.5), 4.0) and close((2 * np.sqrt(3.0) / Gamma(0.75) ** 2),
                                                3.0**0.5 / (0.5 * Gamma(0.75) ** 2)))

# 2項の核の自己共分散（本文は e^{-t}+e^{-2t}、演習 B1 は差）
for sign, limA, limB in [(1, 5 / 6, 7 / 12), (-1, 1 / 6, -1 / 12)]:
    K = lambda u: np.exp(-u) + sign * np.exp(-2 * u)
    A = lambda s: (1 - np.exp(-2 * s)) / 2 + sign * (1 - np.exp(-3 * s)) / 3
    B = lambda s: sign * (1 - np.exp(-3 * s)) / 3 + (1 - np.exp(-4 * s)) / 4
    for s, t, u in [(0.4, 0.9, 2.0), (1.0, 2.0, 3.0), (6.0, 7.0, 8.0)]:
        R = lambda a, b: cov_quad(K, a, b)
        tau = t - s
        ok("cov formula", close(R(s, t), np.exp(-tau) * A(s) + np.exp(-2 * tau) * B(s)))
        a, c = np.exp(-(t - s)), np.exp(-(u - t))
        lhs = R(s, u) * R(t, t) - R(s, t) * R(t, u)
        rhs = a * c * (1 - c) * (A(s) * B(t) - a * B(s) * A(t))
        ok("markov identity", close(lhs, rhs))
        ok("markov fails", abs(lhs) > 1e-6)
    ok("limits", close(A(60.0), limA) and close(B(60.0), limB))
# B1: X = Y1 - Y2 の雑音の係数は打ち消し合う
Y = np.array([[-1.0, 0.0], [0.0, -2.0]])
w = np.array([1.0, -1.0])
ok("B1 drift", close(w @ Y, [-1.0, 2.0]) and close(w @ np.ones(2), 0.0))

# A2: 1項の核の定常平均と分散（ヴォルテラ方程式の線形化を格子で解いて平均を比べる）
x0, dt, n = 1.7, 2e-4, 40000
m_y = 0.0
for _ in range(n):
    X = x0 + 2 * m_y
    m_y += dt * (-3 * m_y - X)
ok("A2 mean", close(x0 + 2 * m_y, 3 * x0 / 5, 1e-3))
var = quad(lambda r: (2 * np.exp(-5 * r)) ** 2, 0, np.inf)[0]
ok("A2 var", close(var, 0.4))

# A3: 共分散
c, g, kT, v0, s, t = 1.3, 0.7, 2.0, 0.4, 0.8, 2.1
num = v0 * np.exp(-g * (t + s)) + 2 * g * c * kT * quad(lambda r: np.exp(-g * (t - r) - g * (s - r)), 0, s)[0]
ok("A3", close(num, c * kT * np.exp(-g * (t - s)) + (v0 - c * kT) * np.exp(-g * (t + s))))

# 定理: 定常密度を前進方程式に記号的に代入（2項）
q, v, z1, z2 = sp.symbols("q v z1 z2")
m, b, c1, c2, g1, g2 = sp.symbols("m beta c1 c2 g1 g2", positive=True)
U = sp.Function("U")(q)
rho = sp.exp(-b * (U + m * v**2 / 2 + z1**2 / (2 * c1) + z2**2 / (2 * c2)))
Lstar = (-sp.diff(v * rho, q) - sp.diff((-sp.diff(U, q) + z1 + z2) / m * rho, v)
         - sp.diff((-g1 * z1 - c1 * v) * rho, z1) - sp.diff((-g2 * z2 - c2 * v) * rho, z2)
         + g1 * c1 / b * sp.diff(rho, z1, 2) + g2 * c2 / b * sp.diff(rho, z2, 2))
ok("invariant density", sp.simplify(Lstar / rho) == 0)


def amat(k, mass, cs, gs):
    n = len(cs)
    A = np.zeros((n + 2, n + 2))
    A[0, 1] = 1
    A[1, 0] = -k / mass
    for j in range(n):
        A[1, 2 + j] = 1 / mass
        A[2 + j, 1] = -cs[j]
        A[2 + j, 2 + j] = -gs[j]
    return A


rng = np.random.default_rng(0)
for _ in range(20):
    k, mass, kT = rng.uniform(0.2, 3, 3)
    cs, gs = rng.uniform(0.2, 3, 3), rng.uniform(0.2, 3, 3)
    A = amat(k, mass, cs, gs)
    Q = np.diag([0, 0, *(2 * gs * cs * kT)])
    S = solve_continuous_lyapunov(A, -Q)
    ok("harmonic cov", close(S, np.diag([kT / k, kT / mass, *(cs * kT)])))
    ok("stable", max(np.linalg.eigvals(A).real) < 0)
    # ラプラス変換の式: 分解行列 (pI - A)^{-1} と比べる
    p = rng.uniform(0.1, 3)
    chat = (np.linalg.inv(p * np.eye(5) - A) @ S)[1, 1]
    khat = np.sum(cs / (p + gs))
    ok("laplace", close(chat, kT * p / (mass * p**2 + p * khat + k)))
    # 白色雑音（揺動散逸の破れ）
    c, gam, gn = rng.uniform(0.2, 3, 3)
    A = amat(k, mass, [c], [gam])
    Q = np.diag([0, gn**2 / mass**2, 0])
    S = solve_continuous_lyapunov(A, -Q)
    ok("break q", close(S[0, 0], gn**2 * (k + mass * gam**2) / (2 * mass * k * gam * c)))
    ok("break v", close(S[1, 1], gn**2 * (k + c + mass * gam**2) / (2 * mass**2 * gam * c)))
    ok("break others", close([S[0, 1], S[1, 2], S[0, 2], S[2, 2]],
                             [0, -gn**2 / (2 * mass), -gn**2 / (2 * mass * gam), c * gn**2 / (2 * mass * gam)]))
    ok("no equipartition", mass * S[1, 1] > k * S[0, 0])
    ok("char poly", close(np.poly(A), [1, gam, (k + c) / mass, gam * k / mass]))

S = solve_continuous_lyapunov(amat(1, 1, [2.0], [1.0]), -np.diag([0, 4.0, 0]))
ok("example", close([S[0, 0], S[1, 1]], [2.0, 4.0]))

# B2: C の畳み込み方程式を、解を数値的に求めて確かめる
cs, gs, k = np.array([1.0, 2.0]), np.array([0.5, 4.0]), 1.0
A = amat(k, 1.0, cs, gs)
ts = np.linspace(0, 3, 3001)
u = np.array([expm(A * t)[1, 1] for t in ts])
du = np.array([(A @ expm(A * t))[1, 1] for t in ts[::500]])
for i, idx in enumerate(range(0, 3001, 500)):
    t = ts[idx]
    ker = k + np.sum(cs[:, None] * np.exp(-gs[:, None] * (t - ts[: idx + 1])), axis=0)
    rhs = -np.trapz(ker * u[: idx + 1], ts[: idx + 1])
    ok("B2 volterra", close(du[i], rhs, 1e-4))

# 短い記憶の極限: gamma = 200 と通常のランジュバン方程式の自己相関
A200 = amat(1.0, 1.0, [400.0], [200.0])
AL = np.array([[0.0, 1.0], [-1.0, -2.0]])
diff = max(abs(expm(A200 * t)[1, 1] - expm(AL * t)[1, 1]) for t in np.linspace(0, 8, 801))
print("gamma=200 max diff", diff)
ok("short memory", diff < 0.01)
sol = solve_ivp(lambda t, y: AL @ y, (0, 1), [0.0, 1.0], rtol=1e-10, atol=1e-12)
ok("C1 initial slope", close((AL @ np.array([0.0, 1.0]))[1], -2.0) and close(sol.y[1, -1], expm(AL)[1, 1]))

# 図8.2 の重み: 格子点で分散が厳密値になる
for al in [0.6, 0.8]:
    n, dt = 50, 0.02
    j = np.arange(1, n + 1)
    w = ((j * dt) ** (2 * al - 1) - ((j - 1) * dt) ** (2 * al - 1)) / (2 * al - 1) / Gamma(al) ** 2
    ok("path weights", close(w.sum(), 1.0 / ((2 * al - 1) * Gamma(al) ** 2)))

print(f"all {len(done)} checks passed")

# 記憶の現れる2変数の例: 2変数を解いた v と、記憶の式の右辺を比べる
a, mm, M = 1.3, 0.8, 2.0
mu = a / M
A2v = np.array([[-a / mm, a / mm], [mu, -mu]])
ts = np.linspace(0, 2, 4001)
sol = np.array([expm(A2v * t) @ [1.0, 0.0] for t in ts])
t, vs = ts[-1], sol[:, 0]
rhs = -a * np.exp(-mu * t) * vs[-1] - a * np.trapz(mu * np.exp(-mu * (t - ts)) * (vs[-1] - vs), ts)
ok("two body memory", close(mm * (A2v @ sol[-1])[0], rhs, 1e-5))

# 例: 平均のヴォルテラ方程式の解を、積分に代入する
rho, x0 = 1.7, 0.9
mf = lambda t: x0 / (1 + rho) + rho * x0 / (1 + rho) * np.exp(-(1 + rho) * t)
for t in [0.3, 2.0]:
    ok("mean volterra", close(mf(t), x0 - rho * quad(lambda s: np.exp(-(t - s)) * mf(s), 0, t)[0]))

# 重みの大きさ: 分数核のラプラス積分
for al, c in [(0.75, 3.0), (0.65, 1.2)]:
    r = (4 * c * Gamma(2 * al - 1) / Gamma(al) ** 2) ** (1 / (2 * al - 1))
    p = 2 * al - 1
    val = c * quad(lambda y: np.exp(-r * y ** (1 / p)) / p, 0, np.inf)[0] / Gamma(al) ** 2
    ok("rho", close(val, 0.25, 1e-5))

# 2項の線形な例の行列と、指数の予測
ok("two-term matrix", close(np.diag([-1, -2]) - np.ones((2, 2)), [[-2, -1], [-1, -3]]))

# エネルギーの釣り合い（白色雑音の場合）
S = solve_continuous_lyapunov(amat(1.4, 0.7, [2.2], [0.6]), -np.diag([0, 1.9**2 / 0.7**2, 0]))
ok("energy balance", close(1.9**2 / (2 * 0.7), 0.6 * S[2, 2] / 2.2))
print(f"all {len(done)} checks passed (with additions)")

# 分数核の指数の重ね合わせ
for al, t in [(0.75, 0.7), (0.3, 2.0)]:
    # lambda = y^{1/(1-a)} の置換で 0 の特異性を消す
    val = quad(lambda y: np.exp(-(y ** (1 / (1 - al))) * t) / (1 - al), 0, np.inf)[0] / (Gamma(al) * Gamma(1 - al))
    ok("exp mixture", close(val, t ** (al - 1) / Gamma(al), 1e-6))
print(f"all {len(done)} checks passed (final)")

# 例: 自由粒子の拡散係数は kB T / zeta
cs, gs, kT = np.array([1.0, 2.0]), np.array([0.5, 4.0]), 1.6
A = amat(0.0, 1.0, cs, gs)[1:, 1:]
val = quad(lambda t: kT * expm(A * t)[0, 0], 0, 60, limit=400)[0]
ok("diffusion", close(val, kT / np.sum(cs / gs), 1e-6))
print(f"all {len(done)} checks passed (final)")

# 演習 A4: X = 2Y1 + Y2 の定常分散と予測の係数
Y_S = solve_continuous_lyapunov(np.diag([-1.0, -3.0]), -np.ones((2, 2)))
w = np.array([2.0, 1.0])
ok("A4 var", close(w @ Y_S @ w, 19 / 6) and close(quad(lambda u: (2 * np.exp(-u) + np.exp(-3 * u)) ** 2, 0, np.inf)[0], 19 / 6))

# 演習 B4: 自由粒子と白色雑音。定常分散と拡散係数（C の時間積分）
for mm, c, gam, gn in [(1.3, 2.0, 0.7, 1.1), (0.6, 0.5, 2.5, 1.8)]:
    A = np.array([[0.0, 1 / mm], [-c, -gam]])
    S = solve_continuous_lyapunov(A, -np.diag([gn**2 / mm**2, 0]))
    ok("B4 var", close(S[0, 0], gn**2 * (c + mm * gam**2) / (2 * mm**2 * gam * c)))
    D = (np.linalg.solve(-A, S))[0, 0]
    ok("B4 diffusion", close(D, gn**2 / (2 * (c / gam) ** 2)))
    # (3): g^2 = 2 zeta kB T (zeta = c / gam) を代入した E v^2 と拡散係数
    zeta, kT = c / gam, 1.4
    S3 = solve_continuous_lyapunov(A, -np.diag([2 * zeta * kT / mm**2, 0]))
    ok("B4 (3) var", close(S3[0, 0], kT / mm * (1 + c / (mm * gam**2))) and S3[0, 0] > kT / mm)
    ok("B4 (3) diffusion", close(np.linalg.solve(-A, S3)[0, 0], kT / zeta))

# 演習 C2: 速度の摩擦 a と z の雑音 h。条件をみたすと等分配、外すとみたさない
for _ in range(30):
    k, mm, c, gam, a, kT = rng.uniform(0.2, 3, 6)
    A = np.array([[0.0, 1, 0], [-k / mm, -a / mm, 1 / mm], [0, -c, -gam]])
    ok("C2 stable", max(np.linalg.eigvals(A).real) < 0)
    ok("C2 char", close(np.poly(A), [1, gam + a / mm, (a * gam + c + k) / mm, gam * k / mm]))
    for tg, th in [(1, 1), (1.5, 1), (1, 0.5)]:
        Q = np.diag([0, tg * 2 * a * kT / mm**2, th * 2 * gam * c * kT])
        S = solve_continuous_lyapunov(A, -Q)
        boltz = close([S[0, 1], mm * S[1, 1] / (k * S[0, 0]), mm * S[1, 1]], [0, 1, kT])
        ok("C2 iff", boltz == (tg == 1 and th == 1))
print(f"all {len(done)} checks passed (exercises added)")
