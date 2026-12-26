"""第8章（スペクトル理論）の数値と恒等式の確認。乱数は使わない。不一致なら非0で終わる。"""
import math
import pathlib
import sys

import numpy as np
from scipy import integrate, linalg, special, stats

ROOT = pathlib.Path(__file__).resolve().parent.parent
FIGS = ROOT / "figs"
FIGS.mkdir(exist_ok=True)


def check(cond, msg):
    if not cond:
        print("NG:", msg)
        sys.exit(1)
    print("OK:", msg)


def near(x, y, tol, msg):
    check(np.max(np.abs(np.asarray(x) - np.asarray(y))) <= tol, f"{msg} (diff {np.max(np.abs(np.asarray(x) - np.asarray(y))):.2e})")


# ---------- OU: 固有値は差分行列、核はメーラーの式と正規密度 ----------
def fd_eigs(U, D, R, n, k=6):
    """[-R,R]（両端は反射）の -L を、流束形の差分で対称三重対角にして固有値と固有ベクトルを返す。"""
    h = 2 * R / n
    x = -R + h * (np.arange(n) + 0.5)
    xf = -R + h * np.arange(1, n)
    w = D * np.exp(-(U(xf) - U(x[:-1])) / (2 * D) - (U(xf) - U(x[1:])) / (2 * D)) / h**2
    wl = D * np.exp(-(U(xf) - U(x[:-1])) / D) / h**2
    wr = D * np.exp(-(U(xf) - U(x[1:])) / D) / h**2
    d = np.zeros(n)
    d[:-1] += wl
    d[1:] += wr
    ev, vec = linalg.eigh_tridiagonal(d, -w, select="i", select_range=(0, k - 1))
    return ev, vec, x, h


print("-- OU finite difference")
ou_rows = []
for n in (100, 200, 400, 800):
    ev, _, _, h = fd_eigs(lambda x: x**2 / 2, 1.0, 8.0, n, 5)
    err = np.abs(ev[1:5] - np.arange(1, 5))
    ou_rows.append((h, ev[1:5], err))
    print(f"  h={h:.3f} eig={np.round(ev[1:5], 6)} err={err}")
orders = [np.log2(ou_rows[i][2] / ou_rows[i + 1][2]) for i in range(3)]
print("  orders", np.round(orders, 3).tolist())
check(all(np.all((o > 3.9) & (o < 4.15)) for o in orders), "OU の差分の固有値は 1,2,3,4 に近づく（観測した次数は約4）")
ref = fd_eigs(lambda x: x**4 / 4 - x**2 / 2, 0.1, 3.0, 12800, 3)[0][1]
dwc = [abs(fd_eigs(lambda x: x**4 / 4 - x**2 / 2, 0.1, 3.0, n, 3)[0][1] - ref) for n in (100, 200, 400, 800)]
print("  double well D=0.1 errors", dwc, np.round(np.log2(np.array(dwc[:-1]) / np.array(dwc[1:])), 3).tolist(), ref)

t, x0, y0 = 0.7, 1.3, -0.4
rho = math.exp(-t)
he = [lambda z, n=n: special.eval_hermitenorm(n, z) for n in range(80)]
series = sum(rho**n / math.factorial(n) * he[n](x0) * he[n](y0) for n in range(60))
near(series * stats.norm.pdf(y0), stats.norm.pdf(y0, rho * x0, math.sqrt(1 - rho**2)), 1e-12, "OU: 固有関数展開は正規遷移密度と一致")
z, w = special.roots_hermitenorm(60)
w = w / math.sqrt(2 * math.pi)
G = np.array([[np.sum(w * he[m](z) * he[n](z)) / math.sqrt(math.factorial(m) * math.factorial(n)) for n in range(8)] for m in range(8)])
near(G, np.eye(8), 1e-10, "OU: He_n/sqrt(n!) は正規直交")

# 初期分布 N(0,tau^2) の係数（p0/pi が L^2 に入る境目）
for r in (0.5, 1.5):
    lhs = integrate.quad(lambda y: math.exp(2 * stats.norm.logpdf(y, 0, math.sqrt(r)) - stats.norm.logpdf(y)), -40, 40)[0]
    rhs = sum(math.factorial(2 * k) / (4**k * math.factorial(k)**2) * (r - 1)**(2 * k) for k in range(80))
    near(lhs, rhs, 1e-6, f"p0/pi の2乗ノルム = 係数の2乗和 = 1/sqrt(r(2-r)) (r={r})")
    near(lhs, 1 / math.sqrt(r * (2 - r)), 1e-8, "閉じた式")

# ---------- CIR ----------
print("-- CIR")
kappa, mu, nu = 1.3, 0.6, 1.5
alpha, beta = 2 * kappa * mu / nu**2 - 1, 2 * kappa / nu**2
check(-1 < alpha < 0, "alpha は (-1,0)（境界0に着く場合）")


def r_cir(t, x, y):
    ro = math.exp(-kappa * t)
    pref = (1 - ro)**(-alpha - 1) * math.exp(-beta * ro * (x + y) / (1 - ro)) * math.gamma(alpha + 1)
    q = beta**2 * ro * x * y / (1 - ro)**2
    return pref * sum(math.exp(j * math.log(q) - math.lgamma(j + 1) - math.lgamma(j + alpha + 1)) for j in range(200))


def r_series(t, x, y, N=200):
    n = np.arange(N)
    coef = np.exp(special.gammaln(n + 1) + math.lgamma(alpha + 1) - special.gammaln(n + alpha + 1) - kappa * n * t)
    return np.sum(coef * special.eval_genlaguerre(n, alpha, beta * x) * special.eval_genlaguerre(n, alpha, beta * y))


t, x0, y0 = 0.5, 0.9, 0.4
near(r_series(t, x0, y0), r_cir(t, x0, y0), 1e-10, "CIR: ラゲール展開 = 閉じた核（ヒレ・ハーディの式）")
c = beta / (1 - math.exp(-kappa * t))
ncx = stats.ncx2.pdf(2 * c * y0, df=2 * alpha + 2, nc=2 * c * x0 * math.exp(-kappa * t)) * 2 * c
pi_y = stats.gamma.pdf(y0, alpha + 1, scale=1 / beta)
near(r_cir(t, x0, y0) * pi_y, ncx, 1e-10, "CIR: 核×定常密度 = 非心カイ二乗の遷移密度（別の方法）")
s, ws = special.roots_genlaguerre(40, alpha)
ws = ws / math.gamma(alpha + 1)
G = np.array([[np.sum(ws * special.eval_genlaguerre(m, alpha, s) * special.eval_genlaguerre(n, alpha, s)) for n in range(6)] for m in range(6)])
h_n = [math.gamma(n + alpha + 1) / (math.factorial(n) * math.gamma(alpha + 1)) for n in range(6)]
near(G, np.diag(h_n), 1e-10, "CIR: ラゲールの直交性と二乗ノルム")


def absorbed_eig_check(n, x):
    """f = x^{-alpha} L_n^{(-alpha)}(beta x) の L f = -kappa(n-alpha) f を数値微分で確かめる。"""
    f = lambda y: y**(-alpha) * special.eval_genlaguerre(n, -alpha, beta * y)
    e = 1e-4
    d1 = (f(x + e) - f(x - e)) / (2 * e)
    d2 = (f(x + e) - 2 * f(x) + f(x - e)) / e**2
    return kappa * (mu - x) * d1 + nu**2 * x / 2 * d2 + kappa * (n - alpha) * f(x)


near([absorbed_eig_check(n, 0.8) for n in range(4)], 0, 1e-5, "CIR 吸収: 固有値は kappa(n-alpha)")

# ---------- ヤコビ: 多項式の上の行列の固有値（別の方法） ----------
print("-- Jacobi")
km, m, sg = 1.0, 0.3, 0.8
xi, eta = 2 * km * m / sg**2, 2 * km * (1 - m) / sg**2
N = 7
M = np.zeros((N, N))
for n in range(N):
    # L x^n = sg^2/2 [ n(n-1)(x^{n-1}-x^n) + n(xi x^{n-1} - (xi+eta) x^n) ]
    M[n, n] += sg**2 / 2 * (-n * (n - 1) - n * (xi + eta))
    if n:
        M[n - 1, n] += sg**2 / 2 * (n * (n - 1) + n * xi)
ev = np.sort(-np.linalg.eigvals(M).real)
near(ev, [km * n + sg**2 * n * (n - 1) / 2 for n in range(N)], 1e-9, "ヤコビの固有値 kappa n + sigma^2 n(n-1)/2")

# チェビシェフの場合の演習の値
def pcheb(t, x0, N=60):
    th = math.acos(1 - 2 * x0)
    return 0.5 + 2 / math.pi * sum(math.sin(n * math.pi / 2) / n * math.cos(n * th) * math.exp(-n**2 * t / 2) for n in range(1, N))


# 別の方法: theta は [0,pi] の反射ブラウン運動なので、鏡像の和で確率を出す
def pcheb_img(t, x0):
    th = math.acos(1 - 2 * x0)
    s = math.sqrt(t)
    tot = 0.0
    for k in range(-20, 21):
        for c in (th, -th):
            tot += stats.norm.cdf((math.pi / 2 - c - 2 * math.pi * k) / s) - stats.norm.cdf((-c - 2 * math.pi * k) / s)
    return tot


near(pcheb(1.0, 0.25), pcheb_img(1.0, 0.25), 1e-12, f"演習B1の確率 = {pcheb(1.0,0.25):.4f}")
near(pcheb(1.0, 0.25), 0.695, 5e-4, "演習B1の本文の値 0.695")

# ---------- 反射ブラウン運動 ----------
def p_cos(t, x, y, K=60):
    return 1 + 2 * sum(math.cos(k * math.pi * x) * math.cos(k * math.pi * y) * math.exp(-(math.pi * k)**2 * t / 2) for k in range(1, K))


def p_img(t, x, y):
    s = math.sqrt(t)
    return sum(stats.norm.pdf(y - x + 2 * n, 0, s) + stats.norm.pdf(y + x + 2 * n, 0, s) for n in range(-20, 21))


near(p_cos(0.05, 0.25, 0.6), p_img(0.05, 0.25, 0.6), 1e-12, "反射BM: 余弦展開 = 鏡像の和")
tstar = 2 * math.log(math.sqrt(0.5) / 0.01) / math.pi**2
check(0.86 < tstar < 0.87, f"演習A1の時刻 {tstar:.4f}")

# 演習A2: E X_t^3 を正規分布の3次モーメントから
t, x = 0.4, 2.0
m1, v = x * math.exp(-t), 1 - math.exp(-2 * t)
near(m1**3 + 3 * m1 * v, 2 * math.exp(-3 * t) + 6 * math.exp(-t), 1e-12, "演習A2")

# ---------- シュレーディンガー変換: 差分で両辺を比べる ----------
Phi = lambda x: x**4 / 4 - x**2 / 2
dP = lambda x: x**3 - x
ddP = lambda x: 3 * x**2 - 1
f = lambda x: np.sin(x) + x**2
e = 1e-4
for x in (-1.2, 0.3, 0.9):
    g = lambda y: np.exp(-Phi(y) / 2) * f(y)
    lhs = np.exp(-Phi(x) / 2) * -((f(x + e) - 2 * f(x) + f(x - e)) / e**2 - dP(x) * (f(x + e) - f(x - e)) / (2 * e))
    W = dP(x)**2 / 4 - ddP(x) / 2
    rhs = -(g(x + e) - 2 * g(x) + g(x - e)) / e**2 + W * g(x)
    near(lhs, rhs, 1e-6, f"ユニタリ変換 x={x}")

# ---------- ギャップがない例: Phi=(1+x^2)^{1/4} ----------
print("-- no gap")
a = 0.5
W = lambda x: (a * x * (1 + x**2)**(a / 2 - 1))**2 / 4 - (a * (1 + x**2)**(a / 2 - 2) * (1 + (a - 1) * x**2)) / 2
chi = lambda u: np.where(np.abs(u) < 1, np.exp(-1 / np.maximum(1 - u**2, 1e-300)), 0.0)
logZ = math.log(integrate.quad(lambda x: math.exp(-(1 + x**2)**0.25), -np.inf, np.inf, limit=500)[0])
ratios = []
for n in (10, 100, 1000, 10000):
    u = np.linspace(-1, 1, 200001)
    x = 2 * n + n * u
    g = chi(u)
    dg = np.gradient(g, x)
    norm2 = integrate.trapezoid(g**2, x)
    q = integrate.trapezoid(dg**2 + W(x) * g**2, x)
    mean = integrate.trapezoid(g * np.exp((-(1 + x**2)**0.25 - logZ) / 2), x)
    ratios.append(q / (norm2 - mean**2))
    print(f"  n={n}: ratio={ratios[-1]:.3e} mean={mean:.3e}")
check(all(ratios[i + 1] < ratios[i] / 5 for i in range(3)) and ratios[-1] < 1e-4, "レイリー商が0へ")

# Phi = 2 log(1+x^2) の W
for x in (0.0, 0.7, 3.0):
    d1 = 4 * x / (1 + x**2)
    d2 = 4 * (1 - x**2) / (1 + x**2)**2
    near(d1**2 / 4 - d2 / 2, (6 * x**2 - 2) / (1 + x**2)**2, 1e-12, "演習B2の W")

# ---------- 二重井戸 ----------
print("-- double well")
U = lambda x: x**4 / 4 - x**2 / 2


def T_of(x, D):
    """T(x)=int_x^0 (1/(D p)) int_{-inf}^y p。"""
    ys = np.linspace(-2.5, 0.0, 400001)
    p = np.exp(-(U(ys) - U(-1)) / D)
    P = integrate.cumulative_trapezoid(p, ys, initial=0)
    T = integrate.cumulative_trapezoid(P / (D * p), ys, initial=0)
    return np.interp(0, ys, T) - np.interp(x, ys, T), ys, p, T[-1] - T


dw_rows = []
for D in (0.1, 0.0625, 0.04, 0.025):
    lam = fd_eigs(U, D, 3.0, 4000, 3)[0]
    rsum = math.sqrt(2) / math.pi * math.exp(-1 / (4 * D))
    Tz, ys, p, Tall = T_of(-0.5, D)
    Tinf = Tall[0]
    upper = integrate.trapezoid(Tall * p, ys) / integrate.trapezoid(Tall**2 * p, ys)
    dw_rows.append((D, lam[1], rsum, lam[1] / rsum, 1 / Tinf, upper, lam[2]))
    print(f"  D={D}: l1={lam[1]:.5e} r={rsum:.5e} ratio={lam[1]/rsum:.4f} lower={1/Tinf:.5e} upper={upper:.5e} l2={lam[2]:.3f}")
    check(1 / Tinf <= lam[1] * (1 + 1e-4) and lam[1] <= upper * (1 + 1e-4), "下界 <= lambda1 <= 上界")
print("  ratios", [round(r_[3], 4) for r_ in dw_rows])
check(abs(dw_rows[-1][3] - 1) < abs(dw_rows[-2][3] - 1) and abs(dw_rows[-1][3] - 1) < 0.05, "lambda1/(r_- + r_+) -> 1")
near(dw_rows[1][2], math.sqrt(2) / math.pi * math.exp(-4), 1e-12, "演習B5")
print("  B5:", dw_rows[1][2], 1 / dw_rows[1][2])
near(math.exp(-4), 0.0183, 5e-5, "演習B5の付表の値 e^-4")
near(dw_rows[1][2], 0.0082, 5e-5, "演習B5の主要項 0.0082")
near(dw_rows[1][1], 0.0074, 5e-5, "演習B5の差分の固有値 0.0074")
near(1 / dw_rows[1][1], 134, 0.5, "演習B5の差分の時定数 134")

# ---------- ジョルダン細胞をもつ線形ドリフト ----------
A = np.array([[-1.0, 1.0], [0.0, -1.0]])
S = linalg.solve_continuous_lyapunov(A, -2 * np.eye(2))
near(S, [[1.5, 0.5], [0.5, 1.0]], 1e-12, "定常共分散")
lam_max = max(np.linalg.eigvalsh(S))
near(lam_max, (2.5 + math.sqrt(1.25)) / 2, 1e-12, "最大固有値")
gam = 1 / lam_max
near(gam, 0.553, 5e-4, "例の速さ 0.553")
Sh = linalg.sqrtm(S).real
B = np.linalg.inv(Sh) @ A @ Sh
near(B + B.T, -2 * np.linalg.inv(S), 1e-10, "B + B^T = -2 Sigma^{-1}")
for t in (0.5, 2, 5, 10):
    M = linalg.expm(t * B)
    check(np.linalg.norm(M, 2) <= math.exp(-gam * t) + 1e-12, f"||e^(tB)|| <= e^(-gamma t) at t={t}")
r = [np.linalg.norm(linalg.expm(t * B), 2) * math.exp(t) for t in (5, 10, 20, 40)]
check(all(r[i + 1] / r[i] > 1.8 for i in range(3)), "||e^(tB)|| e^t は t に比例して増える")
# 次数3の多項式の上の -L の固有値と固有ベクトルの本数（行列の階数で確認）
for n in (1, 2, 3, 4):
    Mn = np.zeros((n + 1, n + 1))
    for k in range(n + 1):  # v1^k v2^(n-k) に  -(v1 d1 + v2 d2) + v1 d2
        Mn[k, k] = -n
        if k < n:
            Mn[k + 1, k] = n - k
    check(np.linalg.matrix_rank(Mn + n * np.eye(n + 1)) == n, f"次数{n}の固有ベクトルは1本")

# 回転するOU: L(H_{mk}) を2次で数値微分で確認
om = 0.9
for (m_, k_, f_) in ((0, 1, lambda z: z), (1, 1, lambda z: abs(z)**2 - 2), (0, 2, lambda z: z**2), (2, 1, lambda z: np.conj(z) * (abs(z)**2 - 4))):
    z0 = 0.7 + 0.4j
    e = 1e-4
    F = lambda a, b: f_(a + 1j * b)
    a, b = z0.real, z0.imag
    d1 = (F(a + e, b) - F(a - e, b)) / (2 * e)
    d2 = (F(a, b + e) - F(a, b - e)) / (2 * e)
    lap = (F(a + e, b) + F(a - e, b) + F(a, b + e) + F(a, b - e) - 4 * F(a, b)) / e**2
    Lf = (-a - om * b) * d1 + (-b + om * a) * d2 + lap
    val = -(m_ + k_) - 1j * om * (m_ - k_)
    near(Lf, val * F(a, b), 1e-5, f"回転OUの固有値 (m,k)=({m_},{k_})")

# ---------- 区間の吸収（偶数モードが消える） ----------
x = 0.2
S_ = lambda t, x: sum(4 / (n * math.pi) * math.sin(n * math.pi * x) * math.exp(-(n * math.pi)**2 * t / 2) for n in range(1, 400, 2))


def S_img(t, x):
    s = math.sqrt(t)
    return sum(stats.norm.cdf((1 - x - 2 * k) / s) - stats.norm.cdf((-x - 2 * k) / s) - (stats.norm.cdf((1 + x - 2 * k) / s) - stats.norm.cdf((x - 2 * k) / s)) for k in range(-20, 21))


near(S_(0.3, x), S_img(0.3, x), 1e-12, "吸収の生存確率: 展開 = 鏡像")


def haz_gap(t, x):
    h = 1e-5
    return -(math.log(S_(t + h, x)) - math.log(S_(t - h, x))) / (2 * h) - math.pi**2 / 2


for x, rate in ((0.2, 4), (1 / 3, 12)):
    g1, g2 = haz_gap(0.15, x), haz_gap(0.2, x)
    obs = -math.log(abs(g2 / g1)) / 0.05 / math.pi**2
    check(abs(obs - rate) < 0.1 * rate / 4, f"ハザードの収束の速さ x={x:.3f}: {obs:.3f} pi^2")
# 反射-吸収と定数の消滅: 固有値を差分で
n = 2000
h = 1 / (n + 0.5)
d = np.full(n, 1 / h**2) + 0.7
d[0] = 0.5 / h**2 + 0.7
ev = linalg.eigh_tridiagonal(d, np.full(n - 1, -0.5 / h**2), select="i", select_range=(0, 2))[0]
x_off = 0.7 + (math.pi * (np.arange(3) + 0.5))**2 / 2
check(np.max(np.abs(ev / x_off - 1)) < 2e-3, f"演習B4の固有値 {np.round(ev,3)} {np.round(x_off,3)}")

# 吸収CIRの生存確率: 固有展開を、鏡像でない別の式（ガンマ分布関数）と比べる
x0, t = 0.8, 0.6
ro = math.exp(-kappa * t)
arg = beta * ro * x0 / (1 - ro)
closed = special.gammainc(-alpha, arg)
phi_coef = []
tot = 0.0
a2 = -alpha
for n in range(150):
    # <1, f_n>_pi / <f_n,f_n>_pi, f_n = x^{-alpha} L_n^{(-alpha)}(beta x)
    hn = math.exp(math.lgamma(n + a2 + 1) - math.lgamma(n + 1))  # int y^{a2} e^{-y} L_n^2
    ip = integrate_val = None
    # int_0^inf e^{-y} L_n^{(a2)}(y) dy = sum_k (-1)^k binom(n+a2, n-k)
    ip = math.exp(math.lgamma(n + a2) - math.lgamma(n + 1) - math.lgamma(a2)) if n >= 0 else 0
    tot += math.exp(-kappa * (n + a2) * t) * ip / hn * (beta * x0)**a2 * special.eval_genlaguerre(n, a2, beta * x0)
near(tot, closed, 1e-10, "吸収CIRの生存確率: 展開 = 不完全ガンマ関数")

# ---------- 図: 二重井戸の第1固有関数 ----------
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6))
xs = np.linspace(-1.8, 1.8, 400)
ax[0].plot(xs, U(xs), color="black")
ax[0].set_title(r"$U(x)=x^4/4-x^2/2$", fontsize=9)
for D, ls in ((0.1, "--"), (0.04, "-")):
    ev, vec, x, h = fd_eigs(U, D, 3.0, 4000, 3)
    p = np.exp(-(U(x) - U(-1)) / D)
    p /= p.sum() * h
    phi = vec[:, 1] / np.sqrt(p * h)
    phi = phi / np.interp(1.0, x, phi)
    sel = np.abs(x) < 1.8
    ax[1].plot(x[sel], phi[sel], ls, color="black", label=f"D={D}")
ax[1].set_title(r"$\varphi_1$ (scaled: $\varphi_1(1)=1$)", fontsize=9)
ax[1].legend(fontsize=8)
for a_ in ax:
    a_.set_xlabel("x", fontsize=8)
    a_.tick_params(labelsize=8)
fig.tight_layout()
fig.savefig(FIGS / "ch08_doublewell.pdf", metadata={"CreationDate": None})
print("all checks passed")

# ---------- ヤコビのヘテロ接合度（例題） ----------
kj, sj = 0.7, 0.9
xij = kj / sj**2
h_ = lambda x: x * (1 - x)
hbar = xij / (2 + 4 * xij)
for x in (0.1, 0.45, 0.8):
    Lh = sj**2 / 2 * (x * (1 - x) * -2 + (xij - 2 * xij * x) * (1 - 2 * x))
    near(Lh, -(2 * kj + sj**2) * (h_(x) - hbar), 1e-12, "ヘテロ接合度の固有方程式")
near(integrate.quad(lambda x: h_(x) * stats.beta.pdf(x, xij, xij), 0, 1)[0], hbar, 1e-8, "h の定常平均")

# ---------- 係数が場所による区間の生存確率: 固有展開と時間発展を比べる ----------
N = 1500
hh = 1.0 / N
xg = hh * np.arange(1, N)
a_f = lambda x: (1 + 0.5 * x)**2
b_f = lambda x: 1 - 2 * x
k_f = lambda x: 3 * x**2
Ld = (np.diag(-a_f(xg) / hh**2 - k_f(xg)) + np.diag(a_f(xg[:-1]) / (2 * hh**2) + b_f(xg[:-1]) / (2 * hh), 1)
      + np.diag(a_f(xg[1:]) / (2 * hh**2) - b_f(xg[1:]) / (2 * hh), -1))
direct = linalg.expm(0.2 * Ld) @ np.ones(N - 1)
# 対称化して固有展開する
sup, sub = np.diag(Ld, 1), np.diag(Ld, -1)
dsc = np.concatenate([[1.0], np.cumprod(np.sqrt(sup / sub))])
ev, V = linalg.eigh_tridiagonal(-np.diag(Ld), -np.sqrt(sup * sub))
c = V.T @ dsc
expa = (V @ (np.exp(-ev * 0.2) * c)) / dsc
near(direct, expa, 1e-8, "生存確率: 固有展開 = 行列の指数関数")
i = N // 3
hz = lambda t: np.sum(ev * np.exp(-ev * t) * c * V[i]) / np.sum(np.exp(-ev * t) * c * V[i])
ratio = (hz(0.5) - ev[0]) / (V[i, 1] * c[1] / (V[i, 0] * c[0]) * (ev[1] - ev[0]) * math.exp(-(ev[1] - ev[0]) * 0.5))
check(ev[0] > 0 and abs(ratio - 1) < 1e-2, f"ハザードの主要項の比 {ratio:.6f}")
print("all checks passed (追加分)")

# ---------- OU を 0 で吸収: He_1 の打ち切りと、パレート初期分布のハザード ----------
def S_pareto(t, th=1.0, al=0.5):
    """E min(1, (sqrt(v)|Z|)^{-al})。v = (e^{2 th t}-1)/(2 th)。"""
    sv = math.sqrt(math.expm1(2 * th * t) / (2 * th))
    head = 2 * stats.norm.cdf(1 / sv) - 1
    tail = integrate.quad(lambda z: 2 * stats.norm.pdf(z) * (sv * z)**(-al), 1 / sv, np.inf, epsabs=0, epsrel=1e-12)[0]
    return head + tail


h_ = 1e-4
for th, al in ((1.0, 0.5), (2.0, 0.3)):
    t_ = 12.0 / th
    haz = -(math.log(S_pareto(t_ + h_, th, al)) - math.log(S_pareto(t_ - h_, th, al))) / (2 * h_)
    near(haz, al * th, 2e-3, f"パレート初期分布のハザード -> alpha*theta ({al * th})")

# ---------- 4次ポテンシャルの試験関数 ----------
Z4 = integrate.quad(lambda x: math.exp(-x**4 / 4), -np.inf, np.inf)[0]
m = {k: integrate.quad(lambda x: x**k * math.exp(-x**4 / 4), -np.inf, np.inf)[0] / Z4 for k in (2, 4, 6)}
near(m[4], 1, 1e-10, "m4=1")
near(m[6], 3 * m[2], 1e-10, "m6=3 m2")
ritz = linalg.eigh(np.array([[1, 3 * m[2]], [3 * m[2], 9 * m[4]]]), np.array([[m[2], m[4]], [m[4], m[6]]]), eigvals_only=True)[0]
l1 = fd_eigs(lambda x: x**4 / 4, 1.0, 5.0, 4000, 3)[0][1]
print(f"  m2={m[2]:.4f} 1/m2={1/m[2]:.4f} ritz={ritz:.4f} fd={l1:.4f}")
check(l1 < ritz < 1 / m[2] and abs(m[2] - 0.6760) < 5e-5 and abs(1 / m[2] - 1.479) < 5e-4 and abs(ritz - 1.379) < 5e-4 and abs(l1 - 1.369) < 5e-4 and abs(ritz / l1 - 1 - 0.0075) < 5e-4, "例題の数値")
# 二重井戸で f=x
xs_ = np.linspace(-3, 3, 200001)
pw = np.exp(-(xs_**4 / 4 - xs_**2 / 2 + 0.25) / 0.04)
bound = 0.04 / (integrate.trapezoid(xs_**2 * pw, xs_) / integrate.trapezoid(pw, xs_))
print(f"  f=x bound at D=0.04: {bound:.4f}, ratio {bound/8.087e-4:.1f}")
check(45 < bound / 8.087e-4 < 55, "f=x の評価は約50倍")

# ---------- ランペルティ変換後のCIRのポテンシャル ----------
alpha, kp, nu_, mu_ = -0.4, 1.3, 1.5, None
mu_ = (alpha + 1) * nu_**2 / (2 * kp)
beta_f = lambda y: (kp * (mu_ - nu_**2 * y**2 / 4)) / (nu_ * (nu_ * y / 2)) - (nu_ / (2 * (nu_ * y / 2))) / 2
for y in (0.3, 1.0, 2.5):
    e = 1e-5
    lhs = (beta_f(y)**2 + (beta_f(y + e) - beta_f(y - e)) / (2 * e)) / 2
    rhs = ((alpha**2 - 0.25) / y**2 + kp**2 * y**2 / 4 - kp * (alpha + 1)) / 2
    near(lhs, rhs, 1e-6, "CIR の DW")
print("all checks passed (追加分2)")

# reidai:08-time の数値
import math as _m
assert abs(_m.sqrt(_m.e - 1) - 1.311) < 5e-4 and abs(_m.log(100*_m.sqrt(_m.e - 1)) - 4.876) < 5e-3
_r = _m.exp(-2); _a = _r*9/(1+_r); _v = _m.exp(_a)/_m.sqrt(1-_r*_r)
assert abs(_r-0.1353) < 5e-5 and abs(_a-1.073) < 5e-4 and abs(_m.exp(_a)-2.924) < 5e-4
assert abs(_m.sqrt(1-_r*_r)-0.9908) < 5e-5 and abs(_v-2.951) < 5e-4
assert abs(100*_m.sqrt(_v-1)-139.7) < 0.05 and abs(1+_m.log(100*_m.sqrt(_v-1))-5.94) < 5e-3
print("reidai:08-time OK")

# reidai:08-killx の数値（差分）と分散の不等式
import numpy as _np
from scipy.linalg import eigh_tridiagonal as _et
_vals = []
for _N in (1000, 2000):
    _h = 1.0/_N; _x = _h*_np.arange(1, _N)
    _w = _et(1.0/_h**2 + 4*_x, _np.full(_N-2, -0.5/_h**2), select="i", select_range=(0, 0))[0][0]
    _vals.append(_w)
assert abs(_vals[0]-_vals[1]) < 1e-4 and abs(_vals[1]-6.90) < 5e-3
assert _np.pi**2/2 < _vals[1] < _np.pi**2/2 + 2
_xq, _wq = _np.polynomial.hermite_e.hermegauss(80); _wq = _wq/_wq.sum()
for _g, _dg in ((_np.sin, _np.cos), (lambda z: z**2, lambda z: 2*z), (lambda z: _np.exp(0.7*z), lambda z: 0.7*_np.exp(0.7*z))):
    _v = (_wq*_g(_xq)**2).sum() - (_wq*_g(_xq)).sum()**2
    assert (_wq*_dg(_xq)).sum()**2 <= _v + 1e-12 and _v <= (_wq*_dg(_xq)**2).sum() + 1e-12
print("reidai:08-killx", _vals[1], "/ kei:08-gauss OK")
