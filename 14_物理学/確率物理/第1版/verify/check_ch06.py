"""第6章の本文と解答の数値・恒等式・反例の確かめ。不一致なら非0で終了する。

弱い摩擦の zeta = 0.005, 0.002 は、位置の格子を細かくすると値が少し下がる（本文にもそう書いた）。
ここでは粗い格子で「約」の値を幅をつけて確かめる。
"""
import os
import sys

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import numpy as np
import scipy.linalg as la
import scipy.sparse as sp
import scipy.sparse.linalg as sla
import sympy as sym
from scipy.integrate import quad
from scipy.special import erf

fails = []


def check(name, cond):
    print(("ok  " if cond else "NG  ") + name)
    if not cond:
        fails.append(name)


def near(a, b, rel=5e-3):
    return abs(a - b) <= rel * abs(b)


def cum(f, h):
    return np.concatenate([[0], np.cumsum((f[1:] + f[:-1]) / 2)]) * h


U = lambda x: x**4 / 4 - x**2 / 2


def mfpt(x0, b, kT, V=U, lo=-2.5, n=600001, shift=0.25):
    y = np.linspace(lo, b, n)
    h = y[1] - y[0]
    f = np.exp(-(V(y) + shift) / kT)
    G = cum(np.exp((V(y) + shift) / kT) * cum(f, h), h)
    return (G[-1] - np.interp(x0, y, G)) / kT


tauK = lambda bd: 2 * np.pi / np.sqrt(2) * np.exp(bd)

# ---- 表6.2、表6.5、補正式 ----
vals = {}
for bd, ratio, corr, top, ex, K in ((2, 1.250, 1.188, 0.449, 41.03, 32.83), (5, 1.107, 1.075, 0.496, 729.7, 659.4),
                                    (8, 1.057, 1.047, 0.4998, 14000, 13240)):
    kT = 1 / (4 * bd)
    t1, t0 = mfpt(-1, 1, kT), mfpt(-1, 0, kT)
    vals[bd] = t1
    check(f"ratio bd={bd}", near(t1 / tauK(bd), ratio, 1e-3))
    check(f"corr bd={bd}", near(1 + 1.5 * kT, corr, 1e-3))
    check(f"top bd={bd}", near(t0 / t1, top, 2e-3))
    check(f"tau, tauK bd={bd}", near(t1, ex, 1e-3) and near(tauK(bd), K, 1e-3))
check("tau_b0 bd=5 = 361.9", near(mfpt(-1, 0, 0.05), 361.9, 1e-3))

# 補正の係数 3/2
x = sym.symbols("x")
W = x**4 / 4 - x**2 / 2
d = [sym.diff(W, x, k) for k in range(5)]
at = lambda k, p: d[k].subs(x, p)
c = (5 * at(3, -1) ** 2 / (24 * at(2, -1) ** 3) - at(4, -1) / (8 * at(2, -1) ** 2)
     + 5 * at(3, 0) ** 2 / (24 * abs(at(2, 0)) ** 3) + at(4, 0) / (8 * at(2, 0) ** 2))
check("correction coefficient 3/2", c == sym.Rational(3, 2))

# ---- 定理6.2 の式が方程式を解くこと、右向きの力の例 ----
xx, F, g, bb, b = sym.symbols("x F gamma beta b", positive=True)
tau = g * (b - xx) / F
check("linear force L tau = -1", sym.simplify(F / g * sym.diff(tau, xx) + 1 / (bb * g) * sym.diff(tau, xx, 2) + 1) == 0)

# ---- 流束法の恒等式 n/J = tau(x_a) ----
kT = 0.125
y = np.linspace(-2.5, 1, 350001)
h = y[1] - y[0]
w = np.exp((U(y) + 0.25) / kT)
S = cum(w[::-1], h)[::-1]  # 右端からの積分（桁落ちを避ける）
i_a = np.argmin(abs(y + 1))
p = np.exp(-(U(y) + 0.25) / kT) * S[np.maximum(np.arange(y.size), i_a)] / kT
check("flux n/J = tau(x_a)", near(np.trapz(p, y), mfpt(-1, 1, kT), 1e-3))

# ---- 分岐の確率 → 1/2 ----
for bd, tol in ((5, 0.01), (8, 0.01)):
    kT = 1 / (4 * bd)
    I = lambda a, c_: quad(lambda s: np.exp(U(s) / kT), a, c_)[0]
    check(f"splitting from top bd={bd}", abs(I(-1, 0) / I(-1, 1) - 0.5) < tol)


# ---- 固有値（表6.3）と吸収の固有値 ----
def fv(kT, lo, hi, N, dirichlet):
    x = np.linspace(lo, hi, N + 1)
    h = x[1] - x[0]
    mid = (x[1:] + x[:-1]) / 2
    w = np.exp(-(U(mid) + 0.25) / kT)
    pi = np.exp(-(U(x) + 0.25) / kT)
    main = np.zeros(N + 1)
    off = -kT * w / h**2
    main[:-1] += kT * w / h**2
    main[1:] += kT * w / h**2
    vol = pi.copy()
    vol[0] *= 0.5
    vol[-1] *= 0.5
    if dirichlet:
        main, off, vol, x = main[:-1], off[:-1], vol[:-1], x[:-1]
    s = 1 / np.sqrt(vol)
    A = sp.diags([off * s[1:] * s[:-1], main * s * s, off * s[1:] * s[:-1]], [-1, 0, 1]).tocsc()
    ev, vec = sla.eigsh(A, k=4, sigma=-1e-6, which="LM")
    i = np.argsort(ev)
    return ev[i], vec[:, i] * s[:, None], vol, x


for bd, l1, l2, rat, q in ((0.5, 0.423, 2.31, 5.5, 1.42), (2, 0.0568, 1.02, 18, 1.17),
                           (5, 0.00278, 0.822, 296, 1.013), (8, 0.000143, 0.873, 6100, 1.001)):
    kT = 1 / (4 * bd)
    ev = fv(kT, -3.0 if bd < 5 else -2.5, 3.0 if bd < 5 else 2.5, 3000, False)[0]
    t = mfpt(-1, 1, kT)
    check(f"eig sym bd={bd}", near(ev[1], l1, 5e-3) and near(ev[2], l2, 5e-3) and near(ev[2] / ev[1], rat, 2e-2)
          and near(ev[1] * t / 2, q, 5e-3))
check("overdamped lambda1 is 8.5% below 2k", near(1 - 0.00277614 / (2 * np.sqrt(2) / (2 * np.pi) * np.exp(-5)), 0.085, 2e-2))
for bd, l1, l2, c1, s in ((2, 0.0261, 0.854, 1.076, 0.396), (5, 0.00138, 0.778, 1.006, 0.370),
                          (8, 0.0000715, 0.864, 1.0004, 0.368)):
    kT = 1 / (4 * bd)
    ev, phi, vol, z = fv(kT, -3.0 if bd < 5 else -2.5, 1.0, 3000, True)
    j = np.argmin(abs(z + 1))
    cf = phi[j] * (vol @ phi)
    if cf[0] < 0:
        cf = -cf
    print(f"   dir bd={bd}: {ev[:2]} c1={cf[0]:.5f} S={np.sum(cf * np.exp(-ev / ev[0])):.5f}")
    check(f"eig absorbing bd={bd}", near(ev[0], l1, 5e-3) and near(ev[1], l2, 5e-3) and near(cf[0], c1, 2e-3)
          and near(float(np.sum(cf * np.exp(-ev / ev[0]))), s, 5e-3))


# ---- クライン・クラマース方程式の固有値（表6.4、図6.8） ----
def kramers_l1(zeta, Nh, Nx=161, L=2.4, kT=0.05):
    x = np.linspace(-L, L, Nx)
    h = x[1] - x[0]
    cfd = {1: 3 / 4, 2: -3 / 20, 3: 1 / 60}
    D = sp.diags([np.full(Nx - j, c_ / h) for j, c_ in cfd.items()] + [np.full(Nx - j, -c_ / h) for j, c_ in cfd.items()],
                 [1, 2, 3, -1, -2, -3]).tocsr()
    B = sp.diags((x**3 - x) / (2 * kT))
    n = np.arange(1, Nh)
    M = -(np.sqrt(kT) * (sp.kron(sp.diags(np.sqrt(n), 1), D - B) + sp.kron(sp.diags(np.sqrt(n), -1), D + B))
          - zeta * sp.kron(sp.diags(np.arange(Nh)), sp.identity(Nx)))
    perm = np.arange(Nh * Nx).reshape(Nh, Nx).T.ravel()
    M = M.tocsr()[perm][:, perm].tocsc()
    ev = sla.eigs(M, k=3, sigma=1e-7, which="LM", return_eigenvectors=False)
    return ev[np.argsort(ev.real)][1].real


wa, wb = np.sqrt(2), 1.0
kihd = lambda z: wa / (2 * np.pi) * (np.sqrt(z * z / 4 + wb**2) - z / 2) / wb * np.exp(-5)
lam = {}
for z, Nh, ref in ((20, 60, 1.38523e-4), (10, 60, 2.75372e-4), (5, 80, 5.38066e-4), (2, 100, 1.17896e-3),
                   (1, 140, 1.78535e-3), (0.5, 140, 2.21681e-3), (0.1, 140, 1.49195e-3)):
    lam[z] = kramers_l1(z, Nh)
    check(f"KK lambda1 zeta={z}: {lam[z]:.6g}", near(lam[z], ref, 2e-3))
for z in (20, 10, 5, 2, 1, 0.5):
    check(f"lambda1/2 below IHD by 5-9% at zeta={z}", 0.045 < 1 - lam[z] / 2 / kihd(z) < 0.09)
# zeta <= 0.05 の固有値は計算が重いので eig_ch06.py で確かめる


# ---- エネルギー拡散 ----
def action(E):
    r = np.sqrt(4 * E)
    a, c_ = np.sqrt(max(1 - r, 0)), np.sqrt(1 + r)
    th = np.linspace(0, np.pi, 4001)
    q = (a + c_) / 2 - (c_ - a) / 2 * np.cos(th)
    pm = np.sqrt(np.maximum(2 * (E - (U(q) + 0.25)), 0))
    return 2 * np.trapz(pm * (c_ - a) / 2 * np.sin(th), th)


beta, Eb, N = 20, 0.25, 2000
edges = np.linspace(0, Eb, N + 1)
Ie = np.array([action(e) for e in edges])
check("I(Eb)=4/3", near(Ie[-1], 4 / 3, 1e-4))
hE = Eb / N
mid = (edges[1:] + edges[:-1]) / 2
vol = np.diff(Ie) * np.exp(-beta * mid)
flux = Ie * np.exp(-beta * edges) / (beta * hE)
diag = np.zeros(N)
diag[:-1] += flux[1:-1]
diag[1:] += flux[1:-1]
diag[-1] += 2 * flux[-1]
s = 1 / np.sqrt(vol)
lamE = la.eigh_tridiagonal(diag * s * s, -flux[1:-1] * s[1:] * s[:-1], select="i", select_range=(0, 0))[0][0]
check("k_esc = zeta/33.82", near(1 / lamE, 33.82, 1e-3))
kasym = beta * Ie[-1] * wa / (2 * np.pi) * np.exp(-5)
check("asymptotic = zeta/24.73, ratio 1.4", near(1 / kasym, 24.73, 1e-3) and near(kasym / lamE, 1.37, 5e-3))
check("zeta beta I = 26.7 zeta", near(beta * Ie[-1], 26.7, 2e-3))
for z, l, r in ((0.1, 0.00149, 0.50), (0.02, 0.000447, 0.76), (0.005, 0.000129, 0.87), (0.002, 0.0000555, 0.94)):
    check(f"table 6.4 ratio zeta={z}", abs(l / (z * lamE) - r) < 0.008)

# ---- 中〜強摩擦の式の導出 ----
v, yy, z_, wbs, kTm = sym.symbols("v y zeta omega kTm", positive=True)
lp = sym.sqrt(z_**2 / 4 + wbs**2) - z_ / 2
lm = lp + z_
s2 = lp / (z_ * kTm)
Fz = (1 + sym.erf(sym.sqrt(s2 / 2) * (v - lm * yy))) / 2
res = -v * sym.diff(Fz, yy) - wbs**2 * yy * sym.diff(Fz, v) - z_ * v * sym.diff(Fz, v) + z_ * kTm * sym.diff(Fz, v, 2)
pts = [{v: 0.3, yy: -0.2, z_: 0.7, wbs: 1.3, kTm: 0.4}, {v: -1.1, yy: 0.5, z_: 3, wbs: 0.8, kTm: 1.5}]
check("F solves stationary eq", all(abs(float(res.subs(p))) < 1e-12 for p in pts))
for zv in (0.3, 2.0, 7.0):
    sg2, lpv = 0.6, np.sqrt(zv**2 / 4 + 1) - zv / 2
    sv = np.sqrt(lpv / (zv * sg2))
    Jn = quad(lambda t: t * np.exp(-t * t / (2 * sg2)) * 0.5 * (1 + erf(sv * t / np.sqrt(2))), -np.inf, np.inf)[0]
    check(f"flux integral zeta={zv}", near(Jn, sg2 * lpv, 1e-6))

# ---- 反例：左に同じ深さ・同じ曲がりの井戸が2つ → β を上げると 2 倍に近づく ----
# x<=-2 は放物線、x>-2 は h(x)(1-cos πx)。h は 0<x<2 だけで盛り上がる滑らかな関数（x<=0 では 1/2）。
# 谷 x=-2, 0 は深さ 0、曲がり π^2/2（全体は C^2 級）。高い頂上は x=1（高さ 2）。


def V(t):
    d = 1 - (t - 1) ** 2
    hump = np.where(d > 0, np.exp(1 - 1 / np.where(d > 0, d, 1.0)), 0.0)
    return np.where(t <= -2, np.pi**2 / 4 * (t + 2) ** 2, (0.5 + 0.5 * hump) * (1 - np.cos(np.pi * t)))


eps = 1e-4
d2 = lambda p: float((V(np.array(p + eps)) - 2 * V(np.array(p)) + V(np.array(p - eps))) / eps**2)
check("two wells: equal curvature pi^2/2", near(d2(-2.0), np.pi**2 / 2, 1e-3) and near(d2(0.0), np.pi**2 / 2, 1e-3))
grid = np.linspace(-2, 1.6, 36001)
check("two wells: top is x=1", abs(grid[np.argmax(V(grid))] - 1) < 1e-3)
rs = []
for bd in (10, 20, 40):
    one = 2 * np.pi / np.sqrt(abs(d2(1.0)) * d2(0.0)) * np.exp(bd)
    rs.append(mfpt(0, 1.6, 2 / bd, V=V, lo=-5, shift=0.0) / one)
print("   two wells ratio:", [round(float(q), 4) for q in rs])
check("two equal wells: ratio -> 2", abs(rs[0] - 2) > abs(rs[1] - 2) > abs(rs[2] - 2) and abs(rs[2] - 2) < 0.06)

# ---- C1: 比の恒等式と、頂上に置いた場合の beta^{-1/2} の係数 ----
for bd in (2, 5, 8):
    kT = 1 / (4 * bd)
    I0 = quad(lambda s: np.exp(-U(s) / kT), -np.inf if bd < 0 else -4, 0, epsabs=0, epsrel=1e-12)[0]
    K = quad(lambda s: np.exp(U(s) / kT), 0, 1, epsabs=0, epsrel=1e-12)[0]
    R = quad(lambda y_: quad(lambda s: np.exp((U(y_) - U(s)) / kT), 0, y_)[0], 0, 1)[0]
    ratio = mfpt(-1, 0, kT) / mfpt(-1, 1, kT)
    check(f"C1 ratio identity bd={bd}: {ratio:.5f}", 0 <= R <= 0.5 and abs(ratio - (0.5 - R / (2 * I0 * K))) < 1e-6)
cc = 0.3
W3 = lambda t: t**4 / 4 - t**2 / 2 + cc * t**3 / 3
xa3 = (-cc - np.sqrt(cc**2 + 4)) / 2
coef = -np.sqrt(2 / np.pi) * (2 * cc) / 3
errs = []
for kT in (0.008, 0.004, 0.002):
    tk = 2 * np.pi / np.sqrt(3 * xa3**2 + 2 * cc * xa3 - 1) * np.exp(-W3(xa3) / kT)
    t_top = mfpt(xa3, 0, kT, V=W3, lo=xa3 - 0.45, shift=-W3(xa3))
    errs.append(float((2 * t_top / tk - 1) / np.sqrt(kT)))
print("   C1 coefficient:", [round(q, 4) for q in errs], "theory", round(float(coef), 4))
# 次の項は sqrt(kT) の大きさ。kT を半分ずつにした 2 点から外挿する
ext = (np.sqrt(2) * errs[2] - errs[1]) / (np.sqrt(2) - 1)
check(f"C1 beta^{-1/2} coefficient: extrapolated {ext:.4f}", abs(ext / coef - 1) < 0.03)

# ---- 解答の数値 ----
kT300, gam, D = 1.381e-23 * 300, 9.42e-9, 4.40e-13
check("example: 38 s, prefactor 79", near(4 * np.sqrt(2) * 8 * D / (200e-9) ** 2 / (2 * np.pi), 79, 5e-3)
      and near(2 * np.pi / (4 * np.sqrt(2) * 88) * np.exp(8), 37.7, 5e-3)
      and near(1 / (8 * 87.9), 1.42e-3, 5e-3) and near(1 + 3 / 64, 1.047, 1e-3))
check("A1", near(1e6 * np.exp(-10), 45.4) and near(np.log(100), 4.605, 1e-3))
check("A2", near(9.42e-9 * 2e-6 / 4.14e-15, 4.55, 2e-3) and near((2e-6) ** 2 / (2 * D), 4.55, 2e-3))
pref = 4 * np.sqrt(2) * 6 * D / (200e-9) ** 2 / (2 * np.pi)
check("A3", near(pref, 59.4) and near(pref * np.exp(-6), 0.147) and near(1 / (pref * np.exp(-6)), 6.8))
check("A4", near(kihd(2), 6.28e-4) and near(wa / (2 * np.pi) * np.exp(-5), 1.52e-3) and near(wa / (4 * np.pi) * np.exp(-5), 7.6e-4))
check("B1 Phi(1)", near(0.5 * (1 + erf(1 / np.sqrt(2))), 0.841, 1e-3))
check("B4", near(np.sqrt(26) - 5, 0.0990, 1e-3) and near(0.1 / (np.sqrt(26) - 5) - 1, 0.010, 3e-2))
u = sym.symbols("u", positive=True)
taus = lambda uu: -(sym.exp(uu) - 1) / uu
check("C2: L tau = -1 (zeta=1)", sym.simplify((1 - u) * taus(u) + u * sym.diff(taus(u), u) + 1) == 0)
for bd in (20, 40):
    val = quad(lambda s_: np.expm1(s_) / s_, 0, bd)[0]
    check(f"C2 leading term bd={bd}", abs(val / (np.exp(bd) / bd) - 1) < 1.5 / bd)

# ---- C3: レイリー商が lambda1 以上で、2k に近い ----
for bd in (5, 8):
    kT = 1 / (4 * bd)
    y = np.linspace(-2.5, 2.5, 500001)
    h = y[1] - y[0]
    pi = np.exp(-(U(y) + 0.25) / kT)
    pi /= np.trapz(pi, y)
    grow = np.where(np.abs(y) <= 1, np.exp(U(y) / kT), 0.0)
    Gc = cum(grow, h)
    f = Gc - np.interp(0, y, Gc)
    f /= np.interp(1, y, f)
    f = np.clip(f, -1, 1)
    df = np.gradient(f, h)
    R = kT * np.trapz(df**2 * pi, y) / np.trapz(f**2 * pi, y)
    ev = fv(kT, -2.5, 2.5, 3000, False)[0]
    k2 = 2 * np.sqrt(2) / (2 * np.pi) * np.exp(-bd)
    check(f"C3 bd={bd}: lambda1<=R, R/2k={R/k2:.3f}", ev[1] <= R * 1.001 and abs(R / k2 - 1) < 0.6 / bd)

print("FAILED:" if fails else "ALL PASS", fails if fails else "")
sys.exit(1 if fails else 0)
