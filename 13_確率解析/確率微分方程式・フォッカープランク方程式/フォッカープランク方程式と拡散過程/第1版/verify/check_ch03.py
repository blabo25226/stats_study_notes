"""第3章の数値・恒等式・反例を確かめる。不一致なら非0で終わる。乱数は使わない。"""
import math
import sys

import numpy as np
from scipy import integrate, linalg, special, stats

FAIL = []


def check(name, cond):
    if not cond:
        FAIL.append(name)
        print("NG", name)


def close(name, a, b, tol=1e-8):
    check(f"{name}: {a} vs {b}", abs(a - b) <= tol)


def g(v, z):
    return math.exp(-z * z / (2 * v)) / math.sqrt(2 * math.pi * v)


Phi = stats.norm.cdf


def fp_res(p, b, a, t, y, h=1e-4):
    """d=1 の前進方程式の残差 p_t + (b p)_y - (a p)_yy/2（中心差分）"""
    pt = (p(t + h, y) - p(t - h, y)) / (2 * h)
    bp = (b(y + h) * p(t, y + h) - b(y - h) * p(t, y - h)) / (2 * h)
    ap = (a(y + h) * p(t, y + h) - 2 * a(y) * p(t, y) + a(y - h) * p(t, y - h)) / h ** 2
    return pt + bp - 0.5 * ap


# --- 線形SDE: 特性関数、リャプノフの微分方程式、階数条件 ---
A = np.array([[-1.0, 1.0], [0.3, -0.5]])
sig = np.array([[0.2], [1.0]])
a = sig @ sig.T


def Sigma(t, A=A, a=a):
    return integrate.quad_vec(lambda u: linalg.expm(A * u) @ a @ linalg.expm(A.T * u), 0, t,
                              epsabs=1e-13)[0]


h = 1e-5
dS = (Sigma(1 + h) - Sigma(1 - h)) / (2 * h)
check("Lyapunov ODE", np.abs(dS - (A @ Sigma(1) + Sigma(1) @ A.T + a)).max() < 1e-6)
x0 = np.array([0.4, -0.2])
f = np.array([0.1, 0.2])


def mean(t):
    return linalg.expm(A * t) @ x0 + integrate.quad_vec(lambda u: linalg.expm(A * u) @ f, 0, t)[0]


def chi(t, k):
    return np.exp(1j * k @ mean(t) - 0.5 * k @ Sigma(t) @ k)


k = np.array([0.7, -0.4])
t = 0.8
lhs = (chi(t + h, k) - chi(t - h, k)) / (2 * h)
grad = np.array([(chi(t, k + h * e) - chi(t, k - h * e)) / (2 * h) for e in np.eye(2)])
res = lhs - (A.T @ k) @ grad - (1j * f @ k - 0.5 * k @ a @ k) * chi(t, k)
check("chi PDE", abs(res) < 1e-6)

# 速度だけに雑音: Sigma
An = np.array([[0.0, 1.0], [0.0, 0.0]])
S3 = Sigma(3.0, An, np.array([[0.0, 0.0], [0.0, 1.0]]))
check("vel Sigma", np.allclose(S3, [[9, 4.5], [4.5, 3]]))
close("vel det", np.linalg.det(S3), 3 ** 4 / 12, 1e-8)
close("vel prob", Phi(-1), 0.1587, 5e-5)
# 階数の反例
check("degenerate rank", abs(np.linalg.det(Sigma(2.0, np.zeros((2, 2)), np.ones((2, 2))))) < 1e-10)
# 演習 B1, B2
AB = np.array([[-1.0, 1.0], [0.0, -1.0]])
Sinf = linalg.solve_continuous_lyapunov(AB, -np.diag([0.0, 2.0]))
check("B1 Sigma_inf", np.allclose(Sinf, [[0.5, 0.5], [0.5, 1.0]]))
s2 = np.array([1.0, 1.0])
check("B2 rank1", np.linalg.matrix_rank(np.c_[s2, -s2]) == 1)
check("B2 rank2", np.linalg.matrix_rank(np.c_[s2, np.diag([-1.0, -2.0]) @ s2]) == 2)

# --- OU とメーラー ---
He = lambda n, z: special.eval_hermitenorm(n, z)
for z, w, rho in [(1.0, 0.5, math.exp(-1)), (-0.7, 2.0, 0.8)]:
    series = sum(rho ** n / math.factorial(n) * He(n, z) * He(n, w) for n in range(150))
    exact = g(1 - rho ** 2, w - rho * z) / g(1, w)
    close("Mehler", series, exact, 1e-7)
rho = math.exp(-1)
s3 = sum(rho ** n / math.factorial(n) * He(n, 1) * He(n, 0.5) for n in range(4))
close("Mehler 3 terms", s3, 1.2068, 1e-4)
close("Mehler exact", g(1 - rho ** 2, 0.5 - rho) / g(1, 0.5), 1.206, 1e-3)
for m, n in [(2, 3), (3, 3), (4, 4)]:
    val = integrate.quad(lambda z: He(m, z) * He(n, z) * g(1, z), -np.inf, np.inf)[0]
    close("He orth", val, math.factorial(n) if m == n else 0.0, 1e-7)
close("He(rho=1) term", He(20, 0) ** 2 / math.factorial(20), math.comb(20, 10) / 4 ** 10, 1e-12)

# --- 対数正規 ---
r, s, x = 0.1, 0.2, 1.3
pl = lambda t, y: g(t, (math.log(y / x) - (r - s * s / 2) * t) / s) / (s * y)
check("GBM FP", abs(fp_res(pl, lambda y: r * y, lambda y: (s * y) ** 2, 1.0, 1.5)) < 1e-5)
close("GBM mass", integrate.quad(lambda y: pl(4, y), 1e-9, 30)[0], 1.0, 1e-7)
close("A3 prob", 1 - Phi((0 - 0.32) / 0.4), 0.7881, 5e-5)
close("A3 median (table)", 1.3499 * 1.0202, 1.3772, 5e-5)
close("A3 mean", math.exp(0.4), 1.4918, 5e-5)

# --- CIR d=1 の反例と混合の表示 ---
kap, nu, x = 0.8, 1.3, 0.6
t = 0.9
m = math.sqrt(x) * math.exp(-kap * t / 2)
v = nu ** 2 * (1 - math.exp(-kap * t)) / (4 * kap)
c = 2 * kap / (nu ** 2 * (1 - math.exp(-kap * t)))
u = c * x * math.exp(-kap * t)


def mix(y, q, c, u):
    return sum(math.exp(-u + j * math.log(u) - math.lgamma(j + 1) + math.log(c)
                        + (j + q) * math.log(c * y) - c * y - math.lgamma(j + q + 1))
               for j in range(80))


fold = lambda y: (g(v, math.sqrt(y) - m) + g(v, math.sqrt(y) + m)) / (2 * math.sqrt(y))
for y in (0.05, 0.4, 1.7):
    close("CIR fold=mix", fold(y), mix(y, -0.5, c, u), 1e-9)
naive = integrate.quad(lambda z: g(v, z - m), 0, np.inf)[0]
close("naive mass", naive, Phi(m / math.sqrt(v)), 1e-8)
check("naive mass<1", naive < 0.999)
# 失われる質量は P(Y_t<0)。0 に着く確率はその2倍で、0 に着いた道を除いた質量は 1-2P(Y_t<0)
first = lambda y: g(v, math.sqrt(y) - m) / (2 * math.sqrt(y))
image = lambda y: g(v, math.sqrt(y) + m) / (2 * math.sqrt(y))
neg = Phi(-m / math.sqrt(v))
close("first term mass in y", integrate.quad(first, 0, np.inf)[0], 1 - neg, 1e-7)
close("image term mass = lost mass", integrate.quad(image, 0, np.inf)[0], neg, 1e-7)
close("killed mass", integrate.quad(lambda y: first(y) - image(y), 0, np.inf)[0], 1 - 2 * neg, 1e-7)
for q in (-0.4, 0.7):
    u0, c0 = 1.2, 1.5
    y_mom = [integrate.quad(lambda z: z ** k_ * mix(z / c0, q, c0, u0) / c0 if z > 0 else 0, 0, 80,
                            limit=200)[0] for k_ in (0, 1, 2)]
    close("mix mass", y_mom[0], 1, 1e-5)
    close("mix mean", y_mom[1], u0 + q + 1, 1e-4)
    close("mix var", y_mom[2] - y_mom[1] ** 2, 2 * u0 + q + 1, 1e-3)
    bessel = c0 * math.exp(-u0 - 2.0) * (2.0 / u0) ** (q / 2) * special.iv(q, 2 * math.sqrt(u0 * 2.0))
    close("Bessel form", mix(2.0 / c0, q, c0, u0), bessel, 1e-10)
# モーメント（定理7.14 との一致）
kap, mu, nu, x, t = 1.4, 0.7, 0.9, 2.0, 0.6
e = math.exp(-kap * t)
c = 2 * kap / (nu ** 2 * (1 - e))
u, q = c * x * e, 2 * kap * mu / nu ** 2 - 1
close("CIR mean", (u + q + 1) / c, mu + (x - mu) * e, 1e-12)
close("CIR var", (2 * u + q + 1) / c ** 2,
      nu ** 2 * mu / (2 * kap) * (1 - e * e) + nu ** 2 * (x - mu) / kap * (e - e * e), 1e-12)

# --- 半直線 ---
x, c, s = 1.2, 0.5, 0.8
pD = lambda t, y: g(s * s * t, y - x - c * t) - math.exp(-2 * c * x / s ** 2) * g(s * s * t, y + x - c * t)
S = lambda t: Phi((x + c * t) / (s * math.sqrt(t))) - math.exp(-2 * c * x / s ** 2) * Phi((-x + c * t) / (s * math.sqrt(t)))
ft = lambda t: x / t * g(s * s * t, x + c * t)
check("half FP", abs(fp_res(pD, lambda y: c, lambda y: s * s, 1.0, 0.9)) < 1e-6)
close("half bc", pD(1.0, 0.0), 0.0, 1e-14)
close("half S", integrate.quad(lambda y: pD(2.0, y), 0, np.inf)[0], S(2.0), 1e-8)
close("half flux", s * s / 2 * (pD(2.0, 1e-6) - pD(2.0, 0)) / 1e-6, ft(2.0), 1e-5)
close("half -S'", -(S(2 + 1e-5) - S(2 - 1e-5)) / 2e-5, ft(2.0), 1e-7)
close("half int f", integrate.quad(ft, 0, np.inf, limit=200)[0], math.exp(-2 * c * x / s ** 2), 1e-7)
S4 = Phi(0) - math.exp(2) * Phi(-2)
close("reidai half S", S4, 0.3319, 3e-4)
close("reidai half S(table)", 0.5 - 7.3891 * 0.0228, 0.3315, 5e-5)
close("reidai half f", 0.5 * g(4, 0), 0.0997, 5e-5)
close("reidai half lambda", 0.0997 / 0.3315, 0.301, 5e-4)
close("B4 S", Phi(1.5) - math.exp(-1) * Phi(0.5), 0.6788, 1e-4)
close("B4 never", 1 - math.exp(-1), 0.6321, 5e-5)
close("A1", 1 - Phi(0.5), 0.3085, 5e-5)

# --- 反射: 鏡像と候補の失敗、演習 B6 ---
for c in (-0.7, 0.6):
    x = 0.9
    pr = lambda t, y: (g(t, y - x - c * t) + math.exp(-2 * c * x) * g(t, y + x - c * t)
                       - 2 * c * math.exp(2 * c * y) * Phi(-(y + x + c * t) / math.sqrt(t)))
    check("B6 FP", abs(fp_res(pr, lambda y: c, lambda y: 1.0, 1.0, 0.8)) < 1e-6)
    close("B6 flux", c * pr(1.0, 0) - 0.5 * (pr(1.0, 1e-5) - pr(1.0, -1e-5)) / 2e-5, 0.0, 1e-7)
    close("B6 mass", integrate.quad(lambda y: pr(1.0, y), 0, 25)[0], 1.0, 1e-8)
    # 1つの影の点では流れが 0 にならない
    u_ = g(1.0, -x - c)
    for K in (-math.exp(-2 * c * x), math.exp(-2 * c * x)):
        J = [u_ * ((c * t - x) + K * math.exp(2 * c * x) * (c * t + x)) for t in (0.5, 1.0, 2.0)]
        check("single image fails", max(map(abs, J)) > 1e-3)

# --- OU と平衡点の壁 ---
th, sg, x, t = 0.7, 1.1, 0.8, 1.3
vt = sg ** 2 * (1 - math.exp(-2 * th * t)) / (2 * th)
pw = lambda t_, y: (g(sg ** 2 * (1 - math.exp(-2 * th * t_)) / (2 * th), y - x * math.exp(-th * t_))
                    - g(sg ** 2 * (1 - math.exp(-2 * th * t_)) / (2 * th), y + x * math.exp(-th * t_)))
check("OU wall FP", abs(fp_res(pw, lambda y: -th * y, lambda y: sg ** 2, t, 0.6)) < 1e-6)
close("OU wall S", integrate.quad(lambda y: pw(t, y), 0, np.inf)[0],
      2 * Phi(x * math.exp(-th * t) / math.sqrt(vt)) - 1, 1e-9)
Sw = lambda t_: 2 * Phi(x * math.exp(-th * t_) / math.sqrt(sg ** 2 * (1 - math.exp(-2 * th * t_)) / (2 * th))) - 1
close("OU wall hazard", -(math.log(Sw(12 + 1e-4)) - math.log(Sw(12 - 1e-4))) / 2e-4, th, 1e-5)
# 生存確率の比（終点固定）: OU は BM と違う
y = 0.6
h_ou = pw(t, y) / g(vt, y - x * math.exp(-th * t))
close("h_OU", h_ou, 1 - math.exp(-2 * x * y * math.exp(-th * t) / vt), 1e-12)
check("h differs", abs(h_ou - (1 - math.exp(-2 * x * y / (sg ** 2 * t)))) > 1e-2)
# mu != 0: log K が定数にならない
logK = [-4 * x * 0.5 * th / sg ** 2 * math.exp(-th * t_) / (1 + math.exp(-th * t_)) for t_ in (0.5, 2.0)]
check("mu!=0 logK varies", abs(logK[0] - logK[1]) > 1e-2)


# --- 両端吸収 ---
def p_img(t, x, y, c=0.0, s=1.0, L=1.0, N=20):
    v = s * s * t
    tot = sum(g(v, y - x + 2 * n * L) - g(v, y + x + 2 * n * L) for n in range(-N, N + 1))
    return math.exp(c * (y - x) / s ** 2 - c * c * t / (2 * s * s)) * tot


def nu_(k, c, s=1.0, L=1.0):
    return c * c / (2 * s * s) + s * s * math.pi ** 2 * k * k / (2 * L * L)


def p_eig(t, x, y, c=0.0, s=1.0, L=1.0, K=80):
    tot = sum(math.sin(k * math.pi * x / L) * math.sin(k * math.pi * y / L) * math.exp(-nu_(k, c, s, L) * t)
              for k in range(1, K + 1))
    return math.exp(c * (y - x) / s ** 2) * 2 / L * tot


for t in (0.05, 0.3, 1.0):
    for c in (0.0, 1.2, -0.8):
        close("img=eig", p_img(t, 0.3, 0.6, c, 0.9, 1.4), p_eig(t, 0.3, 0.6, c, 0.9, 1.4), 1e-10)
check("two FP", abs(fp_res(lambda t, y: p_eig(t, 0.3, y, 0.7), lambda y: 0.7, lambda y: 1.0, 0.3, 0.6)) < 1e-4)


def alpha(k, x, c, s=1.0, L=1.0):
    kl = k * math.pi / L
    I = kl * (1 - (-1) ** k * math.exp(c * L / s ** 2)) / ((c / s ** 2) ** 2 + kl ** 2)
    return 2 / L * math.sin(k * math.pi * x / L) * math.exp(-c * x / s ** 2) * I


S_two = lambda t, x, c: sum(alpha(k, x, c) * math.exp(-nu_(k, c) * t) for k in range(1, 200))
for c in (0.0, 1.0):
    close("S series=int", S_two(0.2, 0.3, c), integrate.quad(lambda y: p_img(0.2, 0.3, y, c), 0, 1)[0], 1e-9)
# S' = -(両端の流れ)
t, x, c, d = 0.2, 0.3, 0.5, 1e-6
flux = 0.5 * (p_eig(t, x, d, c) - p_eig(t, x, 0, c)) / d + 0.5 * (p_eig(t, x, 1 - d, c) - p_eig(t, x, 1, c)) / d
close("S' flux", -(S_two(t + 1e-5, x, c) - S_two(t - 1e-5, x, c)) / 2e-5, flux, 1e-4)
close("nu1", nu_(1, 1.0), 5.4348, 5e-5)
a1 = alpha(1, 0.5, 1.0)
close("alpha1", a1, 1.3037, 5e-5)
close("exp", math.exp(-2.7174), 0.06604, 2e-5)
close("S(0.5)", S_two(0.5, 0.5, 1.0), 0.0861, 1e-4)
close("alpha2", alpha(2, 0.5, 1.0), 0.0, 1e-12)
close("B5", S_two(1.0, 0.5, 0.0), 0.00916, 1e-5)
close("B5 first", 4 / math.pi * math.exp(-math.pi ** 2 / 2), S_two(1.0, 0.5, 0.0), 1e-12)
lam = lambda t: -(math.log(S_two(t + 1e-5, 0.3, 0.5)) - math.log(S_two(t - 1e-5, 0.3, 0.5))) / 2e-5
close("hazard limit", lam(3.0), nu_(1, 0.5), 1e-6)


# 打ち切り誤差の上界と項数
def bound_eig(tau, K):
    return 2 * math.exp(-math.pi ** 2 * tau * (K + 1) ** 2 / 2) / (1 - math.exp(-math.pi ** 2 * tau * (2 * K + 3) / 2))


def bound_img(tau, N):
    return 2 * g(tau, 2 * N) / (1 - math.exp(-2 * (2 * N + 1) / tau))


need = {}
for tau in (0.05, 1.0):
    K = next(K for K in range(1, 200) if bound_eig(tau, K) < 1e-10)
    N = next(N for N in range(1, 200) if bound_img(tau, N) < 1e-10)
    need[tau] = (K, N)
    exact = p_eig(tau, 0.3, 0.6, K=300)
    for KK in range(1, 12):
        check("eig bound", abs(p_eig(tau, 0.3, 0.6, K=KK) - exact) <= bound_eig(tau, KK) + 1e-14)
    for NN in range(1, 5):
        check("img bound", abs(p_img(tau, 0.3, 0.6, N=NN) - exact) <= bound_img(tau, NN) + 1e-14)
print("terms (K,N):", need)
check("terms in text", need == {0.05: (9, 1), 1.0: (2, 4)})

# 演習 B3
for t, x in [(0.5, 0.0), (1.5, 2.0)]:
    e = math.exp(-t)
    c = 1 / (2 * (1 - e))
    u = c * x * e
    close("B3 mean", (u + 0.5) / c, 1 + (x - 1) * e, 1e-12)
    close("B3 var", (2 * u + 0.5) / c ** 2, 4 * x * (e - e * e) + 2 * (1 - e) ** 2, 1e-12)
# 演習 C2
x, t, y = 0.3, 0.2, 0.55
img = sum(g(t, y - x + 2 * n) + g(t, y + x + 2 * n) for n in range(-20, 21))
cos = 1 + 2 * sum(math.cos(k * math.pi * x) * math.cos(k * math.pi * y) * math.exp(-math.pi ** 2 * k * k * t / 2)
                  for k in range(1, 60))
close("C2", img, cos, 1e-10)

# --- 半直線のハザードの極限、sinh の例 ---
for cc, lim in [(-0.8, 0.32), (0.0, 0.0), (0.6, 0.0)]:
    xx = 1.0
    fT = lambda t: xx / t * g(t, xx + cc * t)
    ST = lambda t: integrate.quad(fT, t, np.inf)[0] + max(0.0, 1 - math.exp(-2 * cc * xx))
    T_ = 60.0 if cc else 4000.0
    close("half hazard", fT(T_) / ST(T_), lim, 0.03)
ps = lambda t, y: g(t, math.asinh(y) - math.asinh(0.4)) / math.sqrt(1 + y * y)
check("sinh FP", abs(fp_res(ps, lambda y: y / 2, lambda y: 1 + y * y, 0.8, 1.1)) < 1e-6)

# --- 2つの壁の橋の補正の積の誤差（l = sigma = 1, h = 1/16） ---
_h = 0.25 / 4
_k = 2 / _h
_grid = np.linspace(0, 1, 2001)[1:-1]
_a, _b = np.meshgrid(_grid, _grid, indexing="ij")
_exact = sum(np.exp(-_k * n * (n + _b - _a)) - np.exp(-_k * (n + _a) * (n + _b)) for n in range(-6, 7))
_prod = (1 - np.exp(-_k * _a * _b)) * (1 - np.exp(-_k * (1 - _a) * (1 - _b)))
_diff = np.abs(_prod - _exact)
_mid = len(_grid) // 2
close("bridge product error at center", _diff[_mid, _mid] / math.exp(-1 / _h), 1.0, 1e-3)
_dens = np.exp(-(_b - _a - 0.5 * _h) ** 2 / (2 * _h)) / math.sqrt(2 * math.pi * _h)
check("bridge product expected error", (_diff * _dens).sum(axis=1).max() * (_grid[1] - _grid[0]) <= 5e-6)

if FAIL:
    print(f"{len(FAIL)} failures")
    sys.exit(1)
print("all checks passed")
