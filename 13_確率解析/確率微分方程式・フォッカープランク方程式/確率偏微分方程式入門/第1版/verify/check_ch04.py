"""第4章の式と、例題・演習の数値を、本文とは別の方法で確かめる。不一致なら非0で終わる。"""
import numpy as np
from scipy import integrate, linalg
from scipy.integrate import solve_ivp

PI = np.pi
N = 200000
K = np.arange(1, N + 1, dtype=float)
checks = 0


def ok(cond, msg):
    global checks
    assert cond, msg
    checks += 1


def e(x, k=K):
    return np.sqrt(2 / PI) * np.sin(k * x)


def G(x, y, L=PI):
    return min(x, y) * (L - max(x, y)) / L


# グリーン関数の展開（級数を直接足す。裾は 2/(pi N) 以下）
for x, y in [(0.3, 2.0), (1.5, 1.5), (PI / 2, PI / 2 + 0.1), (3.0, 0.2)]:
    ok(abs(np.sum(e(x) * e(y) / K**2) - G(x, y)) < 2 / (PI * N), f"green {x} {y}")

# ダーランの挟み撃ち：時間積分を数値積分で作り、上下の定数と比べる
for t in [0.05, 0.4, 1.0, 3.0, 10.0]:
    for b in [0.0, 0.2, 0.9, 1.0 / t, 2.0, 7.0, 30.0]:
        a = b * b
        cut = min(t, 20 / (a + 1))
        heat = integrate.quad(lambda r: np.exp(-2 * r * a), 0, cut)[0] + integrate.quad(lambda r: np.exp(-2 * r * a), cut, t)[0]
        ok(min(t, 0.5) / (1 + a) <= heat * (1 + 1e-9) and heat <= (t + 0.5) / (1 + a) * (1 + 1e-9), f"heat {t} {b} {heat}")
        wave = integrate.quad(lambda r: r * r if b == 0 else np.sin(r * b) ** 2 / a, 0, t, limit=500)[0]
        c1 = min(t / 4, t**3 * np.sin(1) ** 2 / 3)
        ok(c1 / (1 + a) <= wave * (1 + 1e-9) and wave <= (t + t**3 / 3) / (1 + a) * (1 + 1e-9), f"wave {t} {b}")


# 増分：モードごとの共分散から2乗平均を組み立てる
def cov_z(s, t):
    m = min(s, t)
    return np.exp(-K**2 * (t + s - 2 * m)) * (-np.expm1(-2 * K**2 * m)) / (2 * K**2)


rng = np.random.default_rng(4)
for _ in range(25):
    t, h = 10 ** rng.uniform(-3, 0.5), 10 ** rng.uniform(-4, 0)
    x, y = rng.uniform(0, PI, 2)
    space = np.sum(cov_z(t, t) * (e(x) - e(y)) ** 2)
    time = np.sum((cov_z(t, t) + cov_z(t + h, t + h) - 2 * cov_z(t, t + h)) * e(x) ** 2)
    d = abs(x - y)
    ok(space <= d / 2 + 1e-9 and time <= 2 * np.sqrt(h / PI) + 1e-9, "upper")
    ok(space >= (1 - np.exp(-2 * t)) * (d / 2 - d * d / (2 * PI)) - 1e-5, "lower space")
    if h**-0.5 >= 1 + 2 / np.sin(x):
        ok(time >= (1 - np.exp(-2)) / (8 * PI) * np.sqrt(h), "lower time")

# 定常な時間の増分の主要項 sqrt(h/pi)
for x in [0.4, PI / 2, 2.5]:
    for h in [1e-2, 1e-3, 1e-4]:
        V = np.sum(-np.expm1(-K**2 * h) / K**2 * e(x) ** 2)
        ok(abs(V - np.sqrt(h / PI)) <= (1 / np.sin(x) + 1) * h / PI + 2 / (PI * N), f"const {x} {h}")
    # 2次・4次の変分の期待値
    T, n = 1.0, 10000
    V = np.sum(-np.expm1(-K**2 * T / n) / K**2 * e(x) ** 2)
    ok(abs(3 * n * V**2 / (3 * T / PI) - 1) < 0.05, "quartic")

# 例題：定常状態の2点の差
var_diff = np.sum((e(PI / 2) - e(PI / 2 + 0.1)) ** 2 / (2 * K**2))
ok(abs(var_diff - 0.04841) < 1e-5, "diff var")
ok(abs(np.sqrt(var_diff) - 0.220) < 5e-4 and abs(np.sqrt(PI / 8) - 0.627) < 5e-4, "sd")

# 因数分解の等式
for al in [0.1, 0.25, 0.45]:
    for sig, t in [(0.0, 1.0), (0.7, 2.5)]:
        val = integrate.quad(lambda r: 1.0, sig, t, weight="alg", wvar=(-al, al - 1))[0]
        ok(abs(val - PI / np.sin(PI * al)) < 1e-8, "beta")


# 不変測度：差分化した作用素のリアプノフ方程式を解く（固有展開を使わない）
def stationary(L, theta, sigma, n):
    h = L / n
    A = (np.diag(-2 * np.ones(n - 1)) + np.diag(np.ones(n - 2), 1) + np.diag(np.ones(n - 2), -1)) * theta / h**2
    C = linalg.solve_continuous_lyapunov(A, -np.eye(n - 1) * sigma**2 / h)
    return h, C


h, C = stationary(PI, 1, 1, 400)
i, j, m = 99, 299, 199
ok(abs(C[m, m] - PI / 8) < 1e-4, "midpoint")
ok(abs(C[i, j] / np.sqrt(C[i, i] * C[j, j]) - 1 / 3) < 1e-4, "corr")
h, C = stationary(2.0, 3, 2, 400)
ok(abs(C[199, 199] - 1 / 3) < 1e-4 and abs(C[99, 299] - 1 / 12) < 1e-4, "A1")
ok(abs(integrate.quad(lambda x: x * (PI - x) / (2 * PI), 0, PI)[0] - np.sum(1 / (2 * K**2))) < 1e-5, "L2 norm")

# 全直線と1次元の全空間の分散（熱核の2乗を数値積分）
for t in [0.5, 2.0]:
    inner = lambda r: np.sqrt(r) * integrate.quad(lambda w: np.exp(-w * w / 2), -np.inf, np.inf)[0] / (4 * PI * r)
    val = integrate.quad(inner, 0, t, limit=200)[0]
    ok(abs(val - np.sqrt(t / (2 * PI))) < 1e-4, "line")


# 波動：1モードの共分散の微分方程式を解いて分散と比べる
def rhs(_, c, k):
    a, b, d = c  # Var z, Cov(z, zeta), Var zeta
    return [2 * b, d - k * k * a, -2 * k * k * b + 1]


for k in [1, 2, 5]:
    for t in [0.7, PI, 6.0]:
        sol = solve_ivp(rhs, (0, t), [0, 0, 0], args=(k,), rtol=1e-11, atol=1e-13)
        a, b, d = sol.y[:, -1]
        ok(abs(a - (t / (2 * k * k) - np.sin(2 * k * t) / (4 * k**3))) < 1e-8, "wave var")
        ok(abs(0.5 * (d + k * k * a) - t / 2) < 1e-8, "energy")


def wave_cov(t, x, y):
    return np.sum(e(x) * e(y) * (t / (2 * K**2) - np.sin(2 * K * t) / (4 * K**3)))


tail = 10 / N
for x, t in [(1.0, 0.8), (PI / 2, 1.0), (2.6, 0.5)]:
    ok(abs(wave_cov(t, x, x) - t * t / 4) < tail, "cone")
for t in [0.5, PI / 2, 2.0, 2.9, PI]:
    exact = t * t / 4 if t <= PI / 2 else PI**2 / 8 - (PI - t) ** 2 / 4
    ok(abs(wave_cov(t, PI / 2, PI / 2) - exact) < tail, "reflect")
ok(abs(wave_cov(1.0, PI / 2, PI / 2) - 0.25) < tail, "A3")


# 折り返しの核のノルム（区間の指示関数を直接折り返して数値積分）
def g(x, r, y):
    m = np.arange(-4, 5)[:, None]
    chi = lambda w: ((w > x - r) & (w < x + r)).astype(float)
    return 0.5 * np.sum(chi(y + 2 * PI * m) - chi(2 * PI * m - y), axis=0)


M = 200000
yy = (np.arange(M) + 0.5) * PI / M
for x, r in [(0.5, 1.7), (1.2, 4.0), (2.0, 7.5)]:
    gy = g(x, r, yy)
    for k in [1, 2, 7]:
        ok(abs(np.sum(gy * e(yy, k)) * PI / M - e(x, k) * np.sin(k * r) / k) < 1e-3, "kernel coeff")

# C3：波動の2点の共分散と増分
for x, y, t in [(1.0, 1.5, 0.8), (1.0, 2.0, 0.4)]:
    d = y - x
    ok(abs(wave_cov(t, x, y) - max(0, t - d / 2) ** 2 / 4) < tail, "C3 cov")
    if d <= 2 * t:
        inc = wave_cov(t, x, x) + wave_cov(t, y, y) - 2 * wave_cov(t, x, y)
        ok(abs(inc - (t * d / 2 - d * d / 8)) < 4 * tail, "C3 inc")

# B2：ノイマン条件（有限体積の行列の逆で定常共分散を作る）
for mm in [0.3, 1.0, 4.0]:
    n = 2000
    h = PI / n
    main = 2 * np.ones(n) / h**2 + mm
    main[0] -= 1 / h**2
    main[-1] -= 1 / h**2
    ab = np.zeros((3, n))
    ab[0, 1:] = -1 / h**2
    ab[1] = main
    ab[2, :-1] = -1 / h**2
    rhsv = np.zeros(n)
    rhsv[0] = 1 / (2 * h)
    v0 = linalg.solve_banded((1, 1), ab, rhsv)[0]
    ok(abs(v0 / (1 / np.tanh(np.sqrt(mm) * PI) / (2 * np.sqrt(mm))) - 1) < 3e-3, f"B2 {mm}")
mm = 1e-4
ok(abs(1 / np.tanh(np.sqrt(mm) * PI) / (2 * np.sqrt(mm)) - (1 / (2 * PI * mm) + PI / 6)) < 1e-3, "B2 limit")

# B3：有色ノイズの時間の増分
for gam in [0.0, 0.2, 0.45]:
    I = integrate.quad(lambda y: -np.expm1(-y * y) * y ** (-2 - 2 * gam), 0, 1)[0] + \
        integrate.quad(lambda y: -np.expm1(-y * y) * y ** (-2 - 2 * gam), 1, np.inf)[0]
    for h in [0.5, 1e-2, 1e-3]:
        lhs = np.sum(K ** (-2 * gam) * -np.expm1(-K**2 * h) / K**2 * e(1.1) ** 2)
        ok(lhs <= 2 / PI * I * h ** (0.5 + gam), "B3")

# C1：リース核の定数（ガウス型の試験関数で両辺を数値積分）
from scipy.special import gamma as Gam

for d, beta in [(1, 0.5), (3, 1.4)]:
    Cdb = Gam((d - beta) / 2) / (2**beta * PI ** (d / 2) * Gam(beta / 2))
    area = 2 * PI ** (d / 2) / Gam(d / 2)
    left = area * integrate.quad(lambda r: r ** (d - 1 - beta) * np.exp(-r * r), 0, np.inf)[0]
    right = Cdb * area * integrate.quad(lambda r: r ** (beta - 1) * PI ** (d / 2) * np.exp(-r * r / 4), 0, np.inf)[0]
    ok(abs(left / right - 1) < 1e-6, f"riesz {d}")

# C2：積分した観測の分散（共分散の2重積分を数値で作る）と極限
for k, T in [(1, 2.0), (3, 1.0)]:
    lam = k * k
    cov = lambda s, t: np.exp(-lam * abs(t - s)) * (1 - np.exp(-2 * lam * min(s, t))) / (2 * lam)
    val = 2 * integrate.dblquad(cov, 0, T, lambda t: 0, lambda t: t)[0]
    form = (T - 2 * (-np.expm1(-lam * T)) / lam + (-np.expm1(-2 * lam * T)) / (2 * lam)) / lam**2
    ok(abs(val - form) < 1e-7, "C2 mode")
for x in [0.7, PI / 2]:
    val = integrate.quad(lambda y: G(x, y) ** 2, 0, PI, points=[x])[0]
    ok(abs(val - x**2 * (PI - x) ** 2 / (3 * PI)) < 1e-9, "C2 limit")
    ok(abs(val - np.sum(e(x) ** 2 / K**4)) < 1e-9, "C2 series")

# 対角でない例：定常共分散の行列要素（時間積分を数値で）
kap2 = lambda x: (1 + np.sin(x)) ** 2
for j, k in [(1, 2), (2, 3), (1, 3)]:
    ip = integrate.quad(lambda x: kap2(x) * e(x, j) * e(x, k), 0, PI)[0]
    num = integrate.quad(lambda r: np.exp(-(j * j + k * k) * r) * ip, 0, np.inf)[0]
    ok(abs(num - ip / (j * j + k * k)) < 1e-9, "nondiag")

# 正方形の区画の下界 1/32
for M0 in [2, 4, 8, 16, 64]:
    odd = np.arange(M0 + 1, 2 * M0 + 1)
    odd = odd[odd % 2 == 1].astype(float)
    ok(np.sum(1 / (odd[:, None] ** 2 + odd[None, :] ** 2)) >= 1 / 32, "block")

# 有色ノイズのしきい値：和の2進区画の比で、収束側と発散側を区別する
for gam, s in [(0.0, 0.3), (0.0, 0.7), (1.0, 1.3), (1.0, 1.7)]:
    term = lambda k: k ** (2 * (s - gam - 1))
    b1 = np.sum(term(np.arange(2**14, 2**15, dtype=float)))
    b2 = np.sum(term(np.arange(2**15, 2**16, dtype=float)))
    ok((b2 < b1) == (s < 1 + gam - 0.5), "threshold")

# 有色ノイズでない場合の H ノルムの時間増分
for h in [0.3, 1e-2, 1e-4]:
    ok(np.sum(-np.expm1(-K**2 * h) / K**2) <= np.sqrt(PI * h), "H time")

# 命題（H ノルム）：増分の座標の分散の上下の評価と、E||G||^2 >= c sqrt(h)
for h in [1.0, 0.3, 1e-2, 1e-4]:
    for t in [0.0, 0.5, 3.0]:
        sig2 = cov_z(t, t) + cov_z(t + h, t + h) - 2 * cov_z(t, t + h)
        ok(np.max(sig2) <= h * (1 + 1e-9), "sigma_k^2 <= h")
        ok(np.sum(sig2) >= (1 - np.exp(-2)) / 4 * np.sqrt(h), "H lower")
        ok(2 * np.sum(sig2**2) <= 2 * h * np.sum(sig2) * (1 + 1e-9), "H var")

# 表4.3：一般の (L, theta, sigma) の時間の増分の主要項 sigma^2 sqrt(h/(pi theta))
for L, th, sg in [(2.0, 3.0, 2.0), (5.0, 0.4, 0.7)]:
    x, h = 0.37 * L, 1e-6
    lam = th * (K * PI / L) ** 2
    V = np.sum(sg**2 * -np.expm1(-lam * h) / lam * 2 / L * np.sin(K * PI * x / L) ** 2)
    ok(abs(V / (sg**2 * np.sqrt(h / (PI * th))) - 1) < 1e-2, "general time increment")

# 演習 A4・A5
ok(integrate.quad(lambda r: r * r * (1 + r * r) ** -1.8, 0, np.inf, limit=500)[1] < 1e-6, "A4 finite")
ok(abs(np.sqrt(np.sqrt(1e-4 / PI)) - 0.0751) < 5e-5, "A5 time")
ok(abs(np.sqrt(0.005 - 1e-4 / (2 * PI)) - 0.0706) < 5e-5, "A5 space")

# 演習 B5：全直線の増分（波数の積分を数値で）
for t in [0.3, 2.0]:
    for d, h in [(0.2, 0.05), (1.5, 0.7)]:
        inner = lambda a: t if a == 0 else -np.expm1(-2 * a * t) / (2 * a)
        f = lambda s: (2 - 2 * np.cos(s * d)) * inner(s * s) / PI
        space = integrate.quad(f, 0, 400, limit=2000)[0]
        ok(space <= d / 2, f"B5 space {t} {d} {space}")
        g = lambda s: h * t if s == 0 else (np.expm1(-s * s * h) ** 2 * inner(s * s) - np.expm1(-2 * s * s * h) / (2 * s * s)) / PI
        time = integrate.quad(g, 0, np.inf, limit=2000)[0]
        ok(time <= np.sqrt(h / PI) + 1e-9, f"B5 time {t} {h} {time}")

# 演習 B6：積分 J の分散
odd = K[::2]
ok(abs(4 / PI * np.sum(odd**-4) - PI**3 / 24) < 1e-10, "B6 limit")
ok(abs(integrate.dblquad(lambda y, x: G(x, y) / 2, 0, PI, 0, PI, epsabs=1e-10)[0] - PI**3 / 24) < 1e-6, "B6 green")


# 演習 C4：鏡像の表示と固有展開の一致、増分の2乗平均 <= (3/2) M_1 h^2、h^2 で割った極限
def heat_parts(r, y, x=1.5):
    m = np.arange(-6, 7)[:, None]
    val, der = 0.0, 0.0
    for z, sign in ((x - y + 2 * PI * m, 1.0), (x + y + 2 * PI * m, -1.0)):
        p = np.exp(-z * z / (4 * r)) / np.sqrt(4 * PI * r)
        val = val + sign * np.sum(p, axis=0)
        der = der + sign * np.sum(p * (z * z / (4 * r * r) - 1 / (2 * r)), axis=0)
    return val, der


def gauss_on(lo, hi, n):
    nodes, w = np.polynomial.legendre.leggauss(n)
    return (hi - lo) / 2 * nodes + (hi + lo) / 2, (hi - lo) / 2 * w


Y0, W0 = gauss_on(0.0, 1.0, 60)
Y1, W1 = gauss_on(2.0, PI, 60)
YS, WS = np.concatenate([Y0, Y1]), np.concatenate([W0, W1])
kk = np.arange(1, 41, dtype=float)[:, None]
for r in [0.3, 2.0]:
    series = 2 / PI * np.sum(np.exp(-kk**2 * r) * np.sin(kk * 1.5) * np.sin(kk * YS), axis=0)
    ok(np.max(np.abs(series - heat_parts(r, YS)[0])) < 1e-10, "images")


def norm2(f, r):
    return np.sum(WS * f(r) ** 2)


# r<=0.005 の寄与は e^{-0.25/(2r)} 程度で無視でき、r>=30 は e^{-60} 程度
der2 = lambda r: norm2(lambda s: heat_parts(s, YS)[1], r)
M1 = integrate.quad(der2, 0.005, 1, limit=200)[0] + integrate.quad(der2, 1, 30, limit=200)[0]
sig2 = integrate.quad(der2, 0.005, 1, limit=200)[0]


def incr(t, h):
    diff = lambda r: np.sum(WS * (heat_parts(r + h, YS)[0] - heat_parts(r, YS)[0]) ** 2)
    first = integrate.quad(diff, 0.005, t, limit=200, epsabs=0, epsrel=1e-10)[0]
    second = integrate.quad(lambda r: norm2(lambda s: heat_parts(s, YS)[0], r), 0.005 if h > 0.005 else h / 2, h, limit=200, epsabs=0, epsrel=1e-10)[0] if h > 0.005 else 0.0
    return first + second


for h in [0.5, 0.1, 0.02]:
    ok(incr(1.0, h) <= 1.5 * M1 * h * h, f"C4 bound {h}")
ratio = incr(1.0, 0.002) / 0.002**2
ok(abs(ratio / sig2 - 1) < 0.02, f"C4 ratio {ratio} {sig2}")

# 演習 D1(1)：離散化した1モードの作用の最小値（制約つき最小ノルム）と閉じた式
for lam, T in [(1.0, 2.0), (4.0, 1.0)]:
    n = 4000
    dt = T / n
    w = np.exp(-lam * (T - (np.arange(n) + 0.5) * dt)) * dt
    ok(abs(0.5 * dt / np.sum(w * w) / (1 / (2 * -np.expm1(-2 * lam * T) / (2 * lam))) - 1) < 1e-4, "D1 action")

print(f"check_ch04: {checks} checks passed")
