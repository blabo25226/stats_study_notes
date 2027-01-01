"""第6章の本文と解答の式・数値を、別の方法で確かめる。不一致があれば非0で終わる。"""
import math
import sys

import numpy as np
import sympy as sp
from scipy.integrate import quad, solve_ivp
from scipy.linalg import eigh_tridiagonal
from scipy.optimize import brentq
from scipy.special import erfc, eval_hermite, factorial

fails = []


def check(name, ok):
    print(("ok   " if ok else "FAIL ") + name)
    if not ok:
        fails.append(name)


def close(a, b, tol=1e-9):
    return abs(a - b) <= tol * max(1.0, abs(b))


# 無次元化した波動関数（x0=1）。SciPy のエルミート多項式から作る
def psi(n, x):
    return eval_hermite(n, x) * np.exp(-x ** 2 / 2) / np.sqrt(2.0 ** n * factorial(n) * np.sqrt(np.pi))


def integ(f, a=-14.0, b=14.0):
    return quad(f, a, b, limit=400)[0]


# 1. SI の方程式に波動関数を記号で代入する
x, hb, m, w = sp.symbols("x hbar m omega", positive=True)
x0 = sp.sqrt(hb / (m * w))
ok = True
for n in range(6):
    f = sp.hermite(n, x / x0) * sp.exp(-x ** 2 / (2 * x0 ** 2))
    r = -hb ** 2 / (2 * m) * sp.diff(f, x, 2) + m * w ** 2 * x ** 2 * f / 2 - hb * w * (n + sp.Rational(1, 2)) * f
    ok &= sp.simplify(r / sp.exp(-x ** 2 / (2 * x0 ** 2))) == 0
check("H psi_n = hbar omega (n+1/2) psi_n (symbolic, SI)", ok)

# 2. 直交規格化と、上げる・下げる式（微分で作用させる）
G = np.array([[integ(lambda s: psi(i, s) * psi(j, s)) for j in range(6)] for i in range(6)])
check("orthonormal", np.allclose(G, np.eye(6), atol=1e-9))
s = sp.symbols("s", real=True)


def psym(n):
    return sp.hermite(n, s) * sp.exp(-s ** 2 / 2) / sp.sqrt(2 ** n * sp.factorial(n) * sp.sqrt(sp.pi))


ok = True
for n in range(5):
    down = (s * psym(n) + sp.diff(psym(n), s)) / sp.sqrt(2)
    up = (s * psym(n) - sp.diff(psym(n), s)) / sp.sqrt(2)
    ok &= sp.simplify(down - (sp.sqrt(n) * psym(n - 1) if n else 0)) == 0
    ok &= sp.simplify(up - sp.sqrt(n + 1) * psym(n + 1)) == 0
check("a, a^dagger on psi_n", ok)

# 3. 途中で切った行列
N = 7
a = np.diag(np.sqrt(np.arange(1, N)), 1)
C = a @ a.T - a.T @ a
check("truncated commutator", np.allclose(C, np.diag([1] * (N - 1) + [-(N - 1)])))


# 4. 固有値を級数を使わず、射撃法（微分方程式の数値積分）で探す
def shoot(eps, parity):
    sol = solve_ivp(lambda t, y: [y[1], (t ** 2 - 2 * eps) * y[0]], (0, 6.0), [1 - parity, parity],
                    rtol=1e-11, atol=1e-13)
    return sol.y[0, -1]


roots = []
for parity in (0, 1):
    grid = np.linspace(0.1, 5.9, 59)
    val = [shoot(e, parity) for e in grid]
    for i in range(len(grid) - 1):
        if val[i] * val[i + 1] < 0:
            roots.append(brentq(shoot, grid[i], grid[i + 1], args=(parity,)))
check("shooting eigenvalues = n+1/2", len(roots) == 6 and np.allclose(sorted(roots), np.arange(6) + 0.5, atol=1e-6))

# 級数の漸化式（切れない場合）と数値積分の一致、下からの評価
eps = 0.3
c = [1.0, 0.0]
for j in range(200):
    c.append((2 * j + 1 - 2 * eps) / ((j + 1) * (j + 2)) * c[j])
sol = solve_ivp(lambda t, y: [y[1], (t ** 2 - 2 * eps) * y[0]], (0, 6.0), [1.0, 0.0], rtol=1e-12, atol=1e-14,
                dense_output=True)
ok = all(close(np.polyval(c[::-1], t) * np.exp(-t ** 2 / 2), sol.sol(t)[0], 1e-7) for t in (1.0, 3.0, 5.0))
check("series recurrence vs ODE", ok)
r = [abs(sol.sol(t)[0]) * np.exp(-t ** 2 / 4) for t in (4.0, 5.0, 6.0)]
check("non-terminating solution grows at least like exp(xi^2/4)", r[0] < r[1] < r[2])
check("eps=-1/2 solution exp(xi^2/2)", sp.simplify(-sp.diff(sp.exp(s ** 2 / 2), s, 2) + s ** 2 * sp.exp(s ** 2 / 2)
                                                   + sp.exp(s ** 2 / 2)) == 0)

# 5. 平均（数値積分）。p^2 は微分の2乗の積分
for n in range(5):
    x2 = integ(lambda t: t ** 2 * psi(n, t) ** 2)
    p2 = integ(lambda t: ((psi(n, t + 1e-5) - psi(n, t - 1e-5)) / 2e-5) ** 2)
    x4 = integ(lambda t: t ** 4 * psi(n, t) ** 2)
    check(f"moments n={n}", close(x2, n + 0.5) and close(p2, n + 0.5, 1e-6) and close(x4, 0.75 * (2 * n * n + 2 * n + 1)))

# 6. 行けない所の確率、区間の確率
out = [1 - integ(lambda t: psi(n, t) ** 2, -math.sqrt(2 * n + 1), math.sqrt(2 * n + 1)) for n in range(5)]
check("P outside", close(out[0], erfc(1), 1e-10) and np.allclose(out, [0.157, 0.112, 0.095, 0.085, 0.079], atol=5e-4))


def herm_fun(t, nmax):
    f = [np.pi ** -0.25 * np.exp(-t ** 2 / 2)]
    f.append(np.sqrt(2) * t * f[0])
    for k in range(1, nmax):
        f.append(np.sqrt(2 / (k + 1)) * t * f[k] - np.sqrt(k / (k + 1)) * f[k - 1])
    return f


vals = []
for n in (0, 5, 20, 80):
    A = math.sqrt(2 * n + 1)
    t = np.linspace(-A / 2, A / 2, 20001)
    p = herm_fun(t, max(n, 1))[n] ** 2
    vals.append(np.sum((p[1:] + p[:-1]) / 2) * (t[1] - t[0]))
check("half-interval table", np.allclose(vals, [0.520, 0.367, 0.344, 0.333], atol=5e-4))

# 7. コヒーレント状態：級数の和とガウス型、平均、重なり
M = 90
alpha, beta = 1.3 - 0.7j, -0.4 + 0.9j
t = np.linspace(-14, 14, 4001)
dt = t[1] - t[0]
H = np.array(herm_fun(t, M - 1))


def coeff(al):
    c = np.empty(M, complex)
    c[0] = np.exp(-abs(al) ** 2 / 2)
    for k in range(1, M):
        c[k] = c[k - 1] * al / math.sqrt(k)
    return c


f_series = coeff(alpha) @ H
xc, ec = math.sqrt(2) * alpha.real, math.sqrt(2) * alpha.imag
f_gauss = np.pi ** -0.25 * np.exp(-(t - xc) ** 2 / 2 + 1j * ec * t)
phase = np.vdot(f_gauss, f_series) * dt
check("coherent wave function = series", close(abs(phase), 1.0) and np.max(np.abs(f_series - phase * f_gauss)) < 1e-9)
prob = np.abs(coeff(alpha)) ** 2
k = np.arange(M)
lam = abs(alpha) ** 2
check("Poisson mean and variance", close(prob @ k, lam) and close(prob @ (k - lam) ** 2, lam))
fb = coeff(beta) @ H
check("overlap", close(abs(np.vdot(f_series, fb) * dt) ** 2, math.exp(-abs(alpha - beta) ** 2)))


# 8. 時間発展：幅の広いガウス波束を固有関数に展開して位相を回す
def evolve(c, tau):
    return (c * np.exp(-1j * (k + 0.5) * tau)) @ H


def mom(f):
    p = np.abs(f) ** 2
    mean = np.sum(t * p) * dt
    return mean, np.sum((t - mean) ** 2 * p) * dt


for width, q, pc in [(1.4, 1.0, 0.6), (0.45, -0.8, 0.0)]:
    f0 = (2 * np.pi * width ** 2) ** -0.25 * np.exp(-(t - q) ** 2 / (4 * width ** 2) + 1j * pc * t)
    c0 = H @ f0 * dt
    ok = close(np.sum(np.abs(c0) ** 2), 1.0, 1e-8)
    s0 = 1 / math.sqrt(2)
    for tau in (0.4, 1.1, math.pi / 2, 2.5):
        mean, var = mom(evolve(c0, tau))
        ok &= close(mean, q * math.cos(tau) + pc * math.sin(tau), 1e-7)
        ok &= close(var, width ** 2 * math.cos(tau) ** 2 + s0 ** 4 / width ** 2 * math.sin(tau) ** 2, 1e-7)
    ok &= np.max(np.abs(evolve(c0, 2 * math.pi) + evolve(c0, 0))) < 1e-9
    check(f"width formula and U(T)=-1 (s={width})", ok)

# 9. 基底状態の変換（任意の関数で記号計算）
f = sp.Function("f")(s)
p0 = sp.exp(-s ** 2 / 2)
lhs = (-sp.diff(p0 * f, s, 2) / 2 + s ** 2 * p0 * f / 2 - p0 * f / 2) / p0
rhs = -(sp.diff(f, s, 2) / 2 - s * sp.diff(f, s))
check("ground state transform", sp.simplify(lhs - rhs) == 0)
ok = all(sp.expand(sp.diff(sp.hermite(n, s), s, 2) / 2 - s * sp.diff(sp.hermite(n, s), s) + n * sp.hermite(n, s)) == 0
         for n in range(6))
check("L H_n = -n H_n", ok)

# 10. 熱平衡（和を直接とる）
for y in (0.05, 0.8, 10.28):
    n = np.arange(2000)
    p = np.exp(-y * n)
    p /= p.sum()
    check(f"mean energy y={y}", close(p @ (n + 0.5), 0.5 + 1 / math.expm1(y)))
    check(f"thermal <x^2> y={y}", close(p @ (n + 0.5), 0.5 / math.tanh(y / 2)))

# 11. 本文の数値（振り子、CO）
hbar, h, cl, kB, eV, u = 1.054571817e-34, 6.62607015e-34, 2.99792458e8, 1.380649e-23, 1.602176634e-19, 1.66053907e-27
om = 2 * math.pi
x02 = hbar / (1e-3 * om)
a2 = 0.01 ** 2 / (2 * x02)
check("macroscopic pendulum", round(x02 / 1e-32, 2) == 1.68 and round(a2 / 1e27, 1) == 3.0
      and round(1 / math.sqrt(a2) / 1e-14, 1) == 1.8 and round(math.sqrt(x02 / 2) / 1e-17, 1) == 9.2)
nu = 2143e2
E = h * cl * nu
mu = 12 * 15.9949 / (12 + 15.9949) * u
omco = 2 * math.pi * cl * nu
xco = math.sqrt(hbar / (mu * omco))
q = math.exp(-E / (kB * 300))
check("CO numbers", round(E / 1e-20, 2) == 4.26 and round(E / eV, 3) == 0.266 and round(E / kB / 1e3, 2) == 3.08
      and round(E / kB / 300, 2) == 10.28 and round(q / 1e-5, 1) == 3.4 and round(mu / 1e-26, 3) == 1.138
      and round(omco / 1e14, 2) == 4.04 and round(xco / 1e-12, 1) == 4.8 and round(100 * xco / 113e-12) == 4)
we, wexe = 2169.81358, 13.28831


def Gv(n):
    return we * (n + 0.5) - wexe * (n + 0.5) ** 2


check("anharmonic spacings", [round(Gv(n + 1) - Gv(n)) for n in range(3)] == [2143, 2117, 2090])


# 12. 差分の誤差の係数（||psi''||^2 を数値積分）
def d2(n, t):
    d = 1e-3
    return (psi(n, t + d) - 2 * psi(n, t) + psi(n, t - d)) / d ** 2


check("FD coefficient", all(close(integ(lambda t: d2(n, t) ** 2) / 24, (2 * n * n + 2 * n + 1) / 32, 1e-4)
                            for n in range(4)))

# 13. 演習
hw = 10e-3 * eV
om1 = hw / hbar
x1 = math.sqrt(hbar / (9.109e-31 * om1))
check("A1", round(om1 / 1e13, 2) == 1.52 and round(x1 / 1e-9, 2) == 2.76 and round(hw / kB) == 116)
# A2: 2準位の重ね合わせを波動関数で積分
for tau in (0.0, 0.7, math.pi / 2):
    g = (np.exp(-0.5j * tau) * H[0] + np.exp(-1.5j * tau) * H[1]) / math.sqrt(2)
    mean, var = mom(g)
    pm = (-1j * np.vdot(g, np.gradient(g, dt)) * dt).real
    check(f"A2 t={tau:.2f}", abs(mean - math.cos(tau) / math.sqrt(2)) < 1e-9
          and abs(var - (1 - math.cos(tau) ** 2 / 2)) < 1e-9 and abs(pm + math.sin(tau) / math.sqrt(2)) < 1e-4)
E3 = h * cl * 500e2
y = E3 / (kB * 300)
q3 = math.exp(-y)
check("A3", round(E3 / 1e-21, 2) == 9.93 and round(E3 / kB) == 719 and round(q3, 3) == 0.091
      and round(q3 / (1 - q3), 2) == 0.10 and round(0.5 + q3 / (1 - q3), 2) == 0.60)
# B2: ずらした基底状態の重なりとエネルギー
d = 1.7
shifted = np.pi ** -0.25 * np.exp(-(t + d) ** 2 / 2)
c = H @ shifted * dt
check("B2", close(c[0] ** 2, math.exp(-d ** 2 / 2), 1e-9) and close(np.sum(c ** 2 * k), d ** 2 / 2, 1e-8))
# B3: 半直線の差分法
hh = 0.002
xs = hh * np.arange(1, 6000)
ev = eigh_tridiagonal(1 / hh ** 2 + xs ** 2 / 2, np.full(len(xs) - 1, -0.5 / hh ** 2), select="i",
                      select_range=(0, 3), eigvals_only=True)
check("B3 half line", np.allclose(ev, [1.5, 3.5, 5.5, 7.5], atol=1e-4))
# C1: ランダムな重ね合わせで下界
rng = np.random.default_rng(6)
A = np.diag(np.sqrt(np.arange(1, 60)), 1)
X = (A + A.T) / math.sqrt(2)
P = (A - A.T) / (1j * math.sqrt(2))
ok = True
for _ in range(200):
    v = np.zeros(60, complex)
    v[:8] = rng.normal(size=8) + 1j * rng.normal(size=8)
    v /= np.linalg.norm(v)
    qq = np.vdot(v, X @ v).real
    pp = np.vdot(v, P @ v).real
    en = np.sum(np.abs(v) ** 2 * (np.arange(60) + 0.5))
    ok &= en >= (qq ** 2 + pp ** 2) / 2 + 0.5 - 1e-12
check("C1 bound (random superpositions)", ok)
# C2: 固有関数への射影
for sw in (0.5, 1.8):
    g = (np.sqrt(np.pi) * sw) ** -0.5 * np.exp(-t ** 2 / (2 * sw ** 2))
    c = H @ g * dt
    mu_ = (sw ** 2 - 1) / (sw ** 2 + 1)
    th = [2 * sw / (sw ** 2 + 1) * mu_ ** (2 * j) * math.factorial(2 * j) / (4 ** j * math.factorial(j) ** 2)
          for j in range(8)]
    check(f"C2 s={sw}", np.allclose(c[0:16:2] ** 2, th, atol=1e-10) and np.max(np.abs(c[1:16:2])) < 1e-12
          and close(np.sum(c ** 2 * (k + 0.5)), (sw ** 2 + sw ** -2) / 4, 1e-7))
# D1 の lambda=0 の式
al = 3 / math.sqrt(2)
for tau in (0.5, 2.0, 2 * math.pi):
    ov = np.vdot(coeff(al), coeff(al) * np.exp(-1j * (k + 0.5) * tau))
    check(f"D1 revival t={tau:.2f}", close(abs(ov) ** 2, math.exp(-2 * al ** 2 * (1 - math.cos(tau)))))

# 14. 追加した本文の式と演習
from scipy.stats import norm

check("P outside n=0 = 2(1-Phi(sqrt2))", close(2 * (1 - norm.cdf(math.sqrt(2))), erfc(1)))
check("table interpolation Phi(1.414)", abs(2 * (1 - (0.9207 + 0.42 * (0.9222 - 0.9207))) - erfc(1)) < 5e-4)
check("P(|x|>x0) for n=1", close(1 - integ(lambda u: psi(1, u) ** 2, -1, 1), erfc(1) + 2 / (math.e * math.sqrt(math.pi))))
# 指数は演習で与えた定数（hbar, c, k_B の4桁）で確かめる
check("A3 exponent", round(2 * math.pi * 1.0546e-34 * 2.998e8 * 500e2 / (1.381e-23 * 300), 3) == 2.397)
nodes, weights = np.polynomial.hermite.hermgauss(80)


def normal_mean(g, mean, var):
    return np.sum(weights * g(mean + math.sqrt(2 * var) * nodes)) / math.sqrt(math.pi)


for tt in (0.3, 1.7):
    for xs0 in (-1.2, 0.4):
        v = (1 - math.exp(-2 * tt)) / 2
        check(f"C3(1) t={tt} x={xs0}", all(
            close(normal_mean(lambda u: eval_hermite(n, u), xs0 * math.exp(-tt), v),
                  math.exp(-n * tt) * eval_hermite(n, xs0), 1e-9) for n in range(6)))
    v = (1 - math.exp(-2 * tt)) / 2
    cov = normal_mean(lambda u0: u0 ** 2 * ((u0 * math.exp(-tt)) ** 2 + v), 0.0, 0.5) - 0.25
    check(f"C3(3) t={tt}", close(cov, math.exp(-2 * tt) / 2))
# B4: 実数値の非対称な状態
g = (np.exp(-(t - 1) ** 2) + 0.5 * np.exp(-(t + 1.5) ** 2 / 0.5)).astype(complex)
g /= math.sqrt(np.sum(np.abs(g) ** 2) * dt)
c0 = H @ g * dt
var0 = mom(g)[1]
dg = np.fft.ifft(1j * 2 * np.pi * np.fft.fftfreq(len(t), dt) * np.fft.fft(g))
varp = np.sum(np.abs(dg) ** 2) * dt
check("B4(1)", close(mom(evolve(c0, math.pi / 2))[1], varp, 1e-7))
check("B4(2)", np.max(np.abs(evolve(c0, math.pi) + 1j * g[::-1])) < 1e-7)
check("B4(3)", all(close(mom(evolve(c0, u))[1], var0 * math.cos(u) ** 2 + varp * math.sin(u) ** 2, 1e-7)
                   for u in (0.4, 1.3, 2.6)))
check("B5", all(close(integ(lambda u: u ** 4 * psi(n, u) ** 2) / integ(lambda u: u ** 2 * psi(n, u) ** 2) ** 2,
                      3 * (2 * n * n + 2 * n + 1) / (2 * n + 1) ** 2) for n in range(6)))
th = np.linspace(0, 2 * np.pi, 10001)[:-1]
check("B5 classical kurtosis", close(np.mean(np.sin(th) ** 4) / np.mean(np.sin(th) ** 2) ** 2, 1.5))

print("failures:", len(fails), fails)
sys.exit(1 if fails else 0)
