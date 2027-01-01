"""第24章の本文と解答の数値・有限の反例・恒等式の確認。乱数は使わない。

本文の式を写すだけにせず、別の方法(行列の固有値、数値積分、差分、行列の指数)で
同じ値が出るかを見る。1つでも合わなければ非0で終わる。
"""
import sys

import numpy as np
from numpy.polynomial import hermite_e
from scipy import integrate, linalg

N = 0
FAIL = []


def ok(name, cond):
    global N
    N += 1
    if not bool(cond):
        FAIL.append(name)
        print("FAIL", name)


def close(name, a, b, tol):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok(f"{name} got={a} want={b}", np.allclose(a, b, rtol=0, atol=tol))


def generator_eigs(phi, D, lo, hi, n, k=6, dirichlet=False):
    """-L = -D(d2 - phi' d) を L2(e^{-phi}) の対称形式で差分化(中点の重み)。端は流束0。"""
    h = (hi - lo) / n
    x = lo + h * (np.arange(n) + 0.5)
    ph = phi(x)
    mid = phi(x[:-1] + h / 2)
    # M^{-1/2} K M^{-1/2} を重みの比で作る(桁落ちを避ける)
    up = D / h**2 * np.exp(-(mid - ph[:-1]))
    dn = D / h**2 * np.exp(-(mid - ph[1:]))
    diag = np.zeros(n)
    diag[:-1] += up
    diag[1:] += dn
    if dirichlet:
        diag[0] += 2 * D / h**2 * np.exp(-(phi(lo) - ph[0]))
        diag[-1] += 2 * D / h**2 * np.exp(-(phi(hi) - ph[-1]))
    off = -np.sqrt(up * dn)
    return linalg.eigh_tridiagonal(diag, off, select="i", select_range=(0, k - 1))[0]


# ---- 1. OU: 固有値 n*theta ----
theta, D = 1.5, 0.7
s = np.sqrt(D / theta)
ou_phi = lambda x: theta * x**2 / (2 * D)
errs = []
for n in (400, 800, 1600):
    ev = generator_eigs(ou_phi, D, -9 * s, 9 * s, n)
    errs.append(np.max(np.abs(ev - theta * np.arange(6))))
    print(f"OU n={n} eig={np.round(ev, 4)} err={errs[-1]:.2e}")
ok("OU converge", errs[0] > errs[1] > errs[2] and errs[2] < 1e-3)
# 失敗条件: 切り口を狭くして Dirichlet にすると偽の固有値(0 が消える)
bad = generator_eigs(ou_phi, D, -2 * s, 2 * s, 800, dirichlet=True)
bad_n = generator_eigs(ou_phi, D, -2 * s, 2 * s, 800)
print("OU cut at 2sd Dirichlet:", np.round(bad[:3], 3), "Neumann:", np.round(bad_n[:3], 3))
ok("spurious", bad[0] > 0.1 and abs(bad_n[0]) < 1e-8 and bad_n[1] > 1.2 * theta)

# Mehler: P_t He_n(x/s) = e^{-n theta t} He_n(x/s)
z, w = hermite_e.hermegauss(60)
w = w / w.sum()
for n in range(6):
    c = [0] * n + [1]
    for x0 in (-1.3, 0.4):
        t = 0.6
        m = np.exp(-theta * t) * x0
        v = s * np.sqrt(1 - np.exp(-2 * theta * t))
        lhs = np.sum(w * hermite_e.hermeval((m + v * z) / s, c))
        close(f"mehler n={n}", lhs, np.exp(-n * theta * t) * hermite_e.hermeval(x0 / s, c), 1e-9)

# ---- 2. 二重井戸 U=(x^2-1)^2/4, gamma=1 ----
U = lambda x: (x**2 - 1) ** 2 / 4
ratios = []
for kT in (0.1, 0.05, 0.025):
    k = (
        np.sqrt(2.0 * 1.0) / (2 * np.pi) * np.exp(-0.25 / kT))
    lam = [generator_eigs(lambda x: U(x) / kT, kT, -2.6, 2.6, n, k=3)[1] for n in (1000, 2000, 4000)]
    ok("dw mesh", abs(lam[2] - lam[1]) < 1e-3 * lam[2])
    ratios.append(lam[2] / (2 * k))
    print(f"DW kT={kT} 2k={2*k:.6g} lam1={lam[2]:.6g} ratio={lam[2]/(2*k):.4f}")
ok("kramers ratio", abs(ratios[2] - 1) < abs(ratios[1] - 1) < abs(ratios[0] - 1) and abs(ratios[2] - 1) < 0.05)
# U''(±1)=2, U''(0)=-1 を差分で
for x0, v in ((1.0, 2.0), (-1.0, 2.0), (0.0, -1.0)):
    close("U''", (U(x0 + 1e-4) - 2 * U(x0) + U(x0 - 1e-4)) / 1e-8, v, 1e-5)

# 容量型の試験関数の上界 lam1 <= D/(Z I pi(<=-m) pi(>=m))
for kT in (0.1, 0.05):
    p0 = lambda x: np.exp(-U(x) / kT)
    Z = integrate.quad(p0, -np.inf, np.inf)[0]
    I = integrate.quad(lambda x: np.exp(U(x) / kT), -0.8, 0.8)[0]
    tail = integrate.quad(p0, -np.inf, -0.8)[0] / Z
    bound = kT / (Z * I * tail**2)
    lam1 = generator_eigs(lambda x: U(x) / kT, kT, -2.6, 2.6, 4000, k=3)[1]
    print(f"capacity kT={kT}: lam1={lam1:.6g} bound={bound:.6g}")
    ok("capacity bound", lam1 <= bound)

# ---- 3. 区間: コンパクト台の試験関数だけでは減衰の速さは分からない ----
for f, df in ((lambda x: np.sin(np.pi * x) ** 3, lambda x: 3 * np.pi * np.sin(np.pi * x) ** 2 * np.cos(np.pi * x)),
              (lambda x: (x * (1 - x)) ** 3, lambda x: 3 * (x * (1 - x)) ** 2 * (1 - 2 * x))):
    m = integrate.quad(f, 0, 1)[0]
    var = integrate.quad(lambda x: (f(x) - m) ** 2, 0, 1)[0]
    en = integrate.quad(lambda x: df(x) ** 2, 0, 1)[0]
    ok("wirtinger", en / var >= 4 * np.pi**2)
# H^1_0 の最小の比(差分の一般化固有値)は 4 pi^2
n = 600
h = 1 / n
K = (np.diag(2 * np.ones(n - 1)) - np.diag(np.ones(n - 2), 1) - np.diag(np.ones(n - 2), -1)) / h
V = h * np.eye(n - 1) - h * h * np.ones((n - 1, n - 1))
close("inf ratio H10", 1 / linalg.eigh(V, K, eigvals_only=True)[-1], 4 * np.pi**2, 0.05)
# cos(pi x): 流束0の半群での減衰は pi^2
close("neumann rate", generator_eigs(lambda x: 0 * x, 1.0, 0, 1, 1000, k=2)[1], np.pi**2, 1e-3)

# ---- 4. 裾の重い分布 Phi=(1+x^2)^{alpha/2} ----
alpha = 0.5
p = lambda x: np.exp(-(1 + x * x) ** (alpha / 2))
Z = 2 * integrate.quad(p, 0, np.inf, limit=500)[0]


def step(u):
    u = np.clip(u, 0, 1)
    return 3 * u**2 - 2 * u**3


prev = np.inf
for R in (10.0, 100.0, 1000.0):
    ell = R ** (1 - alpha)
    tailR = integrate.quad(p, R, np.inf, limit=500)[0]
    tailRl = integrate.quad(p, R + ell, np.inf, limit=500)[0]
    ok("shift bound", tailRl >= np.exp(-alpha) * tailR)
    en = integrate.quad(lambda x: (6 * ((x - R) / ell) * (1 - (x - R) / ell) / ell) ** 2 * p(x), R, R + ell)[0] / Z
    m1 = (integrate.quad(lambda x: step((x - R) / ell) * p(x), R, R + ell)[0] + tailRl) / Z
    m2 = (integrate.quad(lambda x: step((x - R) / ell) ** 2 * p(x), R, R + ell)[0] + tailRl) / Z
    r = en / (m2 - m1**2)
    print(f"heavy R={R:g} E/Var={r:.4g} bound={2*2.25*np.exp(alpha)/ell**2:.4g}")
    ok("heavy ratio", r <= 2 * 2.25 * np.exp(alpha) / ell**2 and r < prev)
    prev = r

# ---- 5. 回転を加えた2次元 OU ----
for kap, c in ((3.0, 2.0), (0.5, 1.0), (4.0, 0.3)):
    B = np.array([[1, c * kap], [-c, kap]])
    Sig = np.diag([1, 1 / kap])
    close("lyapunov", B @ Sig + Sig @ B.T, 2 * np.eye(2), 1e-12)
    ev = np.linalg.eigvals(B)
    disc = (1 + kap) ** 2 - 4 * kap * (1 + c * c)
    want = (1 + kap) / 2 - (np.sqrt(disc) / 2 if disc > 0 else 0)
    close("rot min real part", ev.real.min(), want, 1e-10)
    ok("faster than PI", ev.real.min() > min(1, kap))

# 円周: 対称部分と回転部分。中心差分の行列で固有値の実部
n, Dc, c = 512, 0.8, 3.0
h = 2 * np.pi / n
I_ = np.eye(n)
Sp, Sm = np.roll(I_, 1, axis=1), np.roll(I_, -1, axis=1)
L = Dc * (Sp - 2 * I_ + Sm) / h**2 + c * (Sp - Sm) / (2 * h)
ev = np.linalg.eigvals(L)
ev = ev[np.argsort(-ev.real)]
close("circle gap", -ev[1].real, Dc, 1e-3)
close("circle imag", abs(ev[1].imag), c, 1e-3)

# ---- 6. 低減衰(退化)の行列の指数 ----
Bk = np.array([[0.0, 1.0], [-1.0, -2.0]])
for t in (0.01, 0.3, 1.0, 4.0):
    norm = np.linalg.norm(linalg.expm(t * Bk), 2)
    close("kinetic norm", norm, np.exp(-t) * (t + np.sqrt(1 + t * t)), 1e-10)
    ok("norm<1", norm < 1)
close("kinetic small t", (1 - np.linalg.norm(linalg.expm(0.01 * Bk), 2)) / 0.01**3, 1 / 6, 2e-3)
for g in (0.5, 1.0, 3.0):
    B = np.array([[0.0, 1.0], [-1.0, -g]])
    rate = g / 2 if g < 2 else (g - np.sqrt(g * g - 4)) / 2
    r = -np.log(np.linalg.norm(linalg.expm(80 * B), 2)) / 80
    close(f"kinetic rate g={g}", r, rate, 0.03)
# Mehler 型の作用素のノルム = ||M||: 2次の Hermite 部分でも ||M||^2 (モンテカルロなしで求積)
M = linalg.expm(0.7 * Bk)
Q = np.eye(2) - M @ M.T
ok("Q psd", np.linalg.eigvalsh(Q).min() > 0)
z, w = hermite_e.hermegauss(12)
w = w / w.sum()
pts = np.array([(a, b) for a in z for b in z])
wt = np.array([a * b for a in w for b in w])
root = np.real(linalg.sqrtm(Q))


def basis(x):
    x1, x2 = x[..., 0], x[..., 1]
    return np.stack([x1, x2, (x1**2 - 1) / np.sqrt(2), x1 * x2, (x2**2 - 1) / np.sqrt(2)], axis=-1)


Pf = np.einsum("j,ijk->ik", wt, basis((pts @ M.T)[:, None, :] + (pts @ root.T)[None, :, :]))
G = (basis(pts) * wt[:, None]).T @ Pf
nM = np.linalg.norm(M, 2)
close("chaos1", np.linalg.norm(G[:2, :2], 2), nM, 1e-9)
close("chaos2", np.linalg.norm(G[2:, 2:], 2), nM**2, 1e-9)

# ---- 7. 有限の反例と演習 ----
a_, b_ = 1.0, 0.0  # 2 -> 1 だけ(状態の番号は0,1)
Qm = np.array([[0.0, 0.0], [1.0, -1.0]])
for t in (0.2, 1.0):
    P = linalg.expm(t * Qm)
    f = np.array([1.0, 0.0])
    close("no invariance", np.mean(np.abs(P @ f)), 1 - np.exp(-t) / 2, 1e-12)
    ok("expands", np.mean(np.abs(P @ f)) > 0.5)
# 3状態の一方向の巡回
C = np.array([[-1, 1, 0], [0, -1, 1], [1, 0, -1]], float)
close("cycle real", np.sort(np.linalg.eigvals(C).real), [-1.5, -1.5, 0], 1e-10)
close("cycle sym gap", np.sort(np.linalg.eigvalsh((C + C.T) / 2)), [-1.5, -1.5, 0], 1e-10)
# 2状態
al, be = 0.7, 1.9
Q2 = np.array([[-al, al], [be, -be]])
pi = np.array([be, al]) / (al + be)
close("two state balance", pi[0] * al, pi[1] * be, 1e-12)
f = np.array([1.0, -0.5])
E = -np.sum(pi * f * (Q2 @ f))
var = np.sum(pi * f**2) - np.sum(pi * f) ** 2
close("two state gap", E / var, al + be, 1e-12)

# ---- 8. 基底状態変換の恒等式(差分) ----
Phi = lambda x: x**4 / 4 - x**2 / 2 + 0.3 * x
dPhi = lambda x: x**3 - x + 0.3
d2Phi = lambda x: 3 * x**2 - 1
g = lambda x: np.exp(-(x - 0.2) ** 2)
h = 1e-4
d1 = lambda F, x: (F(x + h) - F(x - h)) / (2 * h)
d2 = lambda F, x: (F(x + h) - 2 * F(x) + F(x - h)) / h**2
f = lambda x: np.exp(Phi(x) / 2) * g(x)
for x in (-1.1, 0.0, 0.7):
    lhs = np.exp(-Phi(x) / 2) * (-0.6) * (d2(f, x) - dPhi(x) * d1(f, x))
    W = dPhi(x) ** 2 / 4 - d2Phi(x) / 2
    close("ground state", lhs, 0.6 * (-d2(g, x) + W * g(x)), 1e-5)

# ---- 9. Gamma2 (2次元, 差分) ----
Phi2 = lambda x, y: 0.5 * x * x + y**4 / 4 + 0.3 * x * y
F = lambda x, y: np.sin(x) * np.cos(2 * y) + 0.1 * x * x * y
h = 2e-3
Dx = lambda G: (lambda x, y: (G(x + h, y) - G(x - h, y)) / (2 * h))
Dy = lambda G: (lambda x, y: (G(x, y + h) - G(x, y - h)) / (2 * h))
Dc = 0.6
Lop = lambda G: (lambda x, y: Dc * (Dx(Dx(G))(x, y) + Dy(Dy(G))(x, y)
                                   - Dx(Phi2)(x, y) * Dx(G)(x, y) - Dy(Phi2)(x, y) * Dy(G)(x, y)))
Gam = lambda G, H: (lambda x, y: Dc * (Dx(G)(x, y) * Dx(H)(x, y) + Dy(G)(x, y) * Dy(H)(x, y)))
G2 = lambda x, y: 0.5 * Lop(Gam(F, F))(x, y) - Gam(F, Lop(F))(x, y)
x, y = 0.4, -0.7
Hs = np.array([[Dx(Dx(F))(x, y), Dx(Dy(F))(x, y)], [Dx(Dy(F))(x, y), Dy(Dy(F))(x, y)]])
HP = np.array([[1, 0.3], [0.3, 3 * y * y]])
gr = np.array([Dx(F)(x, y), Dy(F)(x, y)])
close("gamma2", G2(x, y), Dc**2 * (np.sum(Hs**2) + gr @ HP @ gr), 1e-3)

# ---- 10. 1次元の境界の恒等式(非可逆の係数でも) ----
a = lambda x: 1 + x * x
b = lambda x: np.cos(3 * x)
f = lambda x: np.sin(2 * x + 0.3)
u = lambda x: np.exp(x) * (1 + x)
h = 1e-4
d1 = lambda F, x: (F(x + h) - F(x - h)) / (2 * h)
d2 = lambda F, x: (F(x + h) - 2 * F(x) + F(x - h)) / h**2
Lf = lambda x: b(x) * d1(f, x) + 0.5 * a(x) * d2(f, x)
Ls = lambda x: -d1(lambda y: b(y) * u(y), x) + 0.5 * d2(lambda y: a(y) * u(y), x)
J = lambda x: b(x) * u(x) - 0.5 * d1(lambda y: a(y) * u(y), x)
bd = lambda x: 0.5 * a(x) * u(x) * d1(f, x) + f(x) * J(x)
close("green 1d", integrate.quad(lambda x: Lf(x) * u(x) - f(x) * Ls(x), 0, 1)[0], bd(1) - bd(0), 1e-5)

# ---- 11. 演習: 箱型の初期値の減衰 OU f=x^2 ----
for t in (0.1, 1.0):
    x0 = 0.9
    m, v = np.exp(-theta * t) * x0, D / theta * (1 - np.exp(-2 * theta * t))
    close("Pt x^2", m * m + v, D / theta + np.exp(-2 * theta * t) * (x0**2 - D / theta), 1e-12)

# 演習 C4: W = |Phi'|^2/4 - Phi''/2 for Phi=x^4/4-x^2/2
x = np.linspace(-4, 4, 9)
close("W quartic", (x**3 - x) ** 2 / 4 - (3 * x**2 - 1) / 2, x**6 / 4 - x**4 / 2 - 5 * x**2 / 4 + 0.5, 1e-12)


# 演習 B5 の数値（付表の q=0.1587 と級数の最初の4項）
I4 = 2 * (1 + 1 / 6 + 1 / 40 + 1 / 336)
I_true = integrate.quad(lambda x: np.exp(x * x / 2), -1, 1)[0]
ok("B5 series", I4 <= I_true <= I4 + 1e-3)
close("B5 bound", 1 / (2.5066 * I4 * 0.1587**2), 6.63, 0.005)
# 演習 A4: 定常密度は前進の式の核
p = lambda x: np.exp(x) / (np.e - 1)
close("A4 mass", integrate.quad(p, 0, 1)[0], 1, 1e-12)
# 演習 C4: 解の公式（中心差分で方程式と端の条件を見る）
lam, mu = 0.8, np.sqrt(1.6)
g = lambda y: np.cos(3 * y) + y
A = 2 * integrate.quad(lambda y: np.cosh(mu * (1 - y)) * g(y), 0, 1)[0] / (mu * np.sinh(mu))
u = lambda x: A * np.cosh(mu * x) - 2 / mu * integrate.quad(lambda y: np.sinh(mu * (x - y)) * g(y), 0, x)[0]
h = 1e-3
for x0 in (0.2, 0.7):
    close("C4 ode", lam * u(x0) - 0.5 * (u(x0 + h) - 2 * u(x0) + u(x0 - h)) / h**2, g(x0), 1e-5)
for x0 in (0.0, 1.0):
    close("C4 boundary", (u(x0 + h) - u(x0 - h)) / (2 * h), 0, 1e-5)
# L^2(dx) で対称でないこと（本文の u, v）
u0 = lambda x: np.exp(-x * x / 2)
v0 = lambda x: np.exp(-(x - 1) ** 2 / 2)
Ls = lambda F, x, th=1.0, Dd=0.5: th * ((x + 1e-4) * F(x + 1e-4) - (x - 1e-4) * F(x - 1e-4)) / 2e-4 + Dd * (F(x + 1e-4) - 2 * F(x) + F(x - 1e-4)) / 1e-8
lhs = integrate.quad(lambda x: v0(x) * Ls(u0, x) - u0(x) * Ls(v0, x), -10, 11)[0]
rhs = integrate.quad(lambda x: -x * u0(x) * v0(x), -10, 11)[0]
close("not symmetric in dx", lhs, rhs, 1e-5)
ok("nonzero", abs(rhs) > 0.1)


# 本文の例: 二重井戸の3番目の固有値は D→0 で |U''(0)|=1 の近くへ
lam2 = [generator_eigs(lambda x: U(x) / kT, kT, -2.6, 2.6, 4000, k=4)[2] for kT in (0.05, 0.025, 0.0125)]
print("third eigenvalue", np.round(lam2, 4))
ok("lam2 -> 1", abs(lam2[2] - 1) < abs(lam2[1] - 1) < abs(lam2[0] - 1) and abs(lam2[2] - 1) < 0.1)
# 区間の固有値 n^2 pi^2 + 1/4 (Lf=f''+f')
ev = generator_eigs(lambda x: -x, 1.0, 0, 1, 2000, k=4)
close("interval", ev, [0] + [n * n * np.pi**2 + 0.25 for n in (1, 2, 3)], 2e-3)
# 密度の比のχ2距離 (OU, 初期 N(s,s^2)) を数値積分で
th, s = 1.0, 1.0
for t in (0.5, 1.0):
    m = s * np.exp(-th * t)
    h = lambda x: np.exp(m * x / s**2 - m * m / (2 * s * s))
    val = integrate.quad(lambda x: (h(x) - 1) ** 2 * np.exp(-x * x / 2) / np.sqrt(2 * np.pi), -15, 15)[0]
    close("chi2 OU", val, np.exp(m * m / s**2) - 1, 1e-9)
    ok("chi2 bound", val <= np.exp(-2 * t) * (np.e - 1))
close("chi2 t=1", [np.sqrt(np.exp(np.exp(-2)) - 1), np.sqrt(np.exp(-2) * (np.e - 1))], [0.381, 0.482], 5e-4)
# ノルムの取り替え (gamma=1)
B1 = np.array([[0.0, 1.0], [-1.0, -1.0]])
Q1 = np.array([[2.0, -1.0], [-1.0, 2.0]])
close("lyap Q1", B1 @ Q1 + Q1 @ B1.T, -Q1, 1e-12)
for t in (0.3, 2.0, 6.0):
    ok("sqrt3 bound", np.linalg.norm(linalg.expm(t * B1), 2) <= np.sqrt(3) * np.exp(-t / 2) + 1e-12)

# 例題: s^2 (E g')^2 <= Var g(X) <= s^2 E g'^2, g=x^2
for m, s in ((0.7, 0.5), (-2.0, 1.3)):
    dens = lambda x: np.exp(-(x - m) ** 2 / (2 * s * s)) / np.sqrt(2 * np.pi * s * s)
    E = lambda h: integrate.quad(lambda x: h(x) * dens(x), m - 12 * s, m + 12 * s)[0]
    var = E(lambda x: x**4) - E(lambda x: x**2) ** 2
    close("var X^2", var, 4 * m * m * s * s + 2 * s**4, 1e-8)
    close("delta lower", s * s * E(lambda x: 2 * x) ** 2, 4 * m * m * s * s, 1e-8)
    close("gauss PI upper", s * s * E(lambda x: 4 * x * x), 4 * m * m * s * s + 4 * s**4, 1e-8)

# ---- 独立レビュー後に足した内容 ----
# 反例(定常でない): b = 1+x^2 - x/(1+x^2), f=arctan で Lf の下界
xs = np.linspace(-50, 50, 200001)
bb = 1 + xs**2 - xs / (1 + xs**2)
Lf = bb / (1 + xs**2) - xs / (1 + xs**2) ** 2
close("noninv Lf formula", Lf, 1 - 2 * xs / (1 + xs**2) ** 2, 1e-12)
ok("noninv Lf>0.35", Lf.min() > 0.35 and Lf.min() >= 1 - 3 * np.sqrt(3) / 8 - 1e-12)
pc = (bb - (-xs / (1 + xs**2))) / (np.pi * (1 + xs**2))
close("noninv flux", pc, 1 / np.pi, 1e-12)
ok("noninv E tau", np.pi / 0.35 < 9)
# 固有関数の反例: W = 1/4 - V0
for x0 in (-3.0, 0.0, 0.7, 5.0):
    d1, d2 = x0 / np.sqrt(1 + x0**2), (1 + x0**2) ** -1.5
    close("W exp tail", d1**2 / 4 - d2 / 2, 0.25 - 1 / (4 * (1 + x0**2)) - d2 / 2, 1e-12)
ok("V0 integrable", np.isfinite(integrate.quad(lambda x: 1 / (4 * (1 + x * x)) + 0.5 * (1 + x * x) ** -1.5, -np.inf, np.inf)[0]))
# 裾の命題: Phi=sqrt(1+x^2), R=1, delta=1/sqrt2 の定数を段の関数と多項式で確かめる
Zt = integrate.quad(lambda x: np.exp(-np.sqrt(1 + x * x)), -np.inf, np.inf)[0]
dens = lambda x: np.exp(-np.sqrt(1 + x * x)) / Zt
const = 8 / 0.5 + 3 / dens(1.0)
for f, df in ((lambda x: x, lambda x: 1.0), (lambda x: x**2, lambda x: 2 * x), (np.tanh, lambda x: 1 / np.cosh(x) ** 2)):
    E = lambda h: integrate.quad(lambda x: h(x) * dens(x), -60, 60, limit=200)[0]
    ok("tail PI", E(lambda x: f(x) ** 2) - E(f) ** 2 <= const * E(lambda x: df(x) ** 2))
# 基底状態変換の形式の恒等式 int f'^2 p = int g'^2 + W g^2
f = lambda x: np.exp(-(x - 0.4) ** 2) * np.sin(2 * x)
g = lambda x: np.sqrt(dens(x)) * f(x)
der = lambda F, x: (F(x + 1e-5) - F(x - 1e-5)) / 2e-5
Wt = lambda x: x * x / (4 * (1 + x * x)) - 0.5 * (1 + x * x) ** -1.5
close("form identity", integrate.quad(lambda x: der(f, x) ** 2 * dens(x), -9, 10)[0],
      integrate.quad(lambda x: der(g, x) ** 2 + Wt(x) * g(x) ** 2, -9, 10)[0], 1e-7)
# 演習 B9
Z9 = integrate.quad(lambda x: np.exp(-x * x / 2 - x**4 / 4), -np.inf, np.inf)[0]
m2, m4 = (integrate.quad(lambda x: x**k * np.exp(-x * x / 2 - x**4 / 4), -np.inf, np.inf)[0] / Z9 for k in (2, 4))
close("B9 identity", m2 + m4, 1, 1e-9)
ok("B9 var bounds", (np.sqrt(13) - 1) / 6 <= m2 <= (np.sqrt(5) - 1) / 2)
lam9 = generator_eigs(lambda x: x * x / 2 + x**4 / 4, 1.0, -5, 5, 3000, k=2)[1]
print("B9 var, lambda1", m2, lam9)
ok("B9 lambda1", 1 <= lam9 <= 6 / (np.sqrt(13) - 1))
# 演習 D2, D1: 最良の前因子
def best_prefactor(kappa, c):
    B = np.array([[1.0, c * np.sqrt(kappa)], [-c * np.sqrt(kappa), kappa]])
    mu = min(np.linalg.eigvals(B).real)
    ts = np.linspace(0, 25, 5001)
    step = linalg.expm(-(ts[1]) * (B - mu * np.eye(2)))
    M, best = np.eye(2), 1.0
    for _ in ts[1:]:
        M = step @ M
        best = max(best, np.linalg.norm(M, 2))
    return mu, best


for kappa in (4.0, 0.25):
    m, d = (1 + kappa) / 2, abs(kappa - 1) / 2
    for c in (0.0, 0.5, 0.65, 0.8, 1.0, 1.25, 2.0, 5.0, 20.0):
        w = abs(c) * np.sqrt(kappa)
        if abs(w - d) < 1e-9:
            continue
        mu, best = best_prefactor(kappa, c)
        if w < d:
            close("D2 rate", mu, m - np.sqrt(d * d - w * w), 1e-9)
            close("D2 pref below", best, d / np.sqrt(d * d - w * w), 2e-3)
        else:
            close("D2 rate", mu, m, 1e-9)
            close("D2 pref above", best, np.sqrt((w + d) / (w - d)), 2e-3)
ok("D1 range", best_prefactor(4, 0.66)[1] > 2 > best_prefactor(4, 0.64)[1] and best_prefactor(4, 1.24)[1] > 2 > best_prefactor(4, 1.26)[1])
close("D1 ends", [3 * np.sqrt(3) / 8, 5 / 4], [0.6495, 1.25], 1e-4)
# 演習 D2: m より小さい指数 lam に固定した前因子 C(c)
def prefactor_at(kappa, c, lam):
    B = np.array([[1.0, c * np.sqrt(kappa)], [-c * np.sqrt(kappa), kappa]])
    ts = np.linspace(0, 20, 8001)
    step = linalg.expm(-ts[1] * (B - lam * np.eye(2)))
    M, best = np.eye(2), 1.0
    for _ in ts[1:]:
        M = step @ M
        best = max(best, np.linalg.norm(M, 2))
    return best


for kappa, lam in ((4.0, 2.0), (0.25, 0.4)):
    m, d = (1 + kappa) / 2, abs(kappa - 1) / 2
    vals = []
    for c in (1.0, 2.0, 5.0, 10.0, 30.0, 100.0):
        w = c * np.sqrt(kappa)
        if w <= d:
            continue
        C = prefactor_at(kappa, c, lam)
        ok("D2 lam<m bounds", 1 < C <= np.sqrt((w + d) / (w - d)) + 1e-9)
        vals.append(C)
    print("D2 C(c)", kappa, lam, vals)
    ok("D2 lam<m to 1", vals[-1] < 1.01)
for c in (0.0, 0.5, 2.0, 20.0):
    close("D2 lam<=min", prefactor_at(4.0, c, 1.0), 1.0, 1e-9)
# 演習 D3: gamma=2 の x の自己相関
for t in (0.5, 1.0, 3.0):
    close("D3 acf", linalg.expm(t * np.array([[0.0, 1], [-1, -2]]))[0, 0], (1 + t) * np.exp(-t), 1e-12)
# 演習 D4: div(e^{-U/D} J grad U) = 0
Ud = lambda x, y: (x * x - 1) ** 2 / 4 + y * y / 2
F1 = lambda x, y: np.exp(-Ud(x, y) / 0.1) * y
F2 = lambda x, y: -np.exp(-Ud(x, y) / 0.1) * (x**3 - x)
for x0, y0 in ((0.3, 0.2), (-0.8, 0.5), (1.1, -0.3)):
    h = 1e-5
    close("D4 div", (F1(x0 + h, y0) - F1(x0 - h, y0)) / (2 * h) + (F2(x0, y0 + h) - F2(x0, y0 - h)) / (2 * h), 0, 1e-6)

print(f"total {N} checks, {len(FAIL)} failed")
sys.exit(1 if FAIL else 0)
