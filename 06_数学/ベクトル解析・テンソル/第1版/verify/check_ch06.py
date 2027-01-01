"""第6章（テンソルと座標変換）の式・例・反例・演習の数値確認。

本文の式を、差分・数値積分・格子上の数え上げなど別の計算で確かめる。不一致なら非0で終了する。
"""
import numpy as np
from scipy.integrate import solve_ivp, quad

FAIL = []


def ok(name, cond):
    print(("OK   " if cond else "FAIL ") + name)
    if not cond:
        FAIL.append(name)


def close(a, b, tol):
    return np.max(np.abs(np.asarray(a) - np.asarray(b))) < tol


def d(f, x, i, h=1e-5):
    e = np.zeros(len(x))
    e[i] = h
    return (np.asarray(f(x + e)) - np.asarray(f(x - e))) / (2 * h)


def christ(g, x, h=1e-5):
    """計量の関数 g から Gamma[k,i,j] を差分で作る。"""
    n = len(x)
    dg = np.array([d(g, x, l, h) for l in range(n)])  # dg[l,i,j]
    low = np.array([[[0.5 * (dg[i, j, l] + dg[j, i, l] - dg[l, i, j]) for j in range(n)]
                     for i in range(n)] for l in range(n)])
    return np.einsum("kl,lij->kij", np.linalg.inv(g(x)), low)


def curvature(g, x, h=1e-4):
    """R[i,j,k,l]（本文の曲率テンソルの定義の添字順）。"""
    G = christ(g, x)
    dG = np.array([d(lambda z: christ(g, z), x, k, h) for k in range(len(x))])  # dG[k,i,l,j]
    return (np.einsum("kilj->ijkl", dG) - np.einsum("likj->ijkl", dG)
            + np.einsum("ikm,mlj->ijkl", G, G) - np.einsum("ilm,mkj->ijkl", G, G))


# ---- 6.1 斜めの格子 ----
E = np.array([[1.0, 0.0], [0.5, np.sqrt(3) / 2]])  # 行が e1, e2
V = np.array([2.0, np.sqrt(3)])
Vup = np.linalg.solve(E.T, V)
Vdn = E @ V
ok("斜交の成分 (1,2) と (2,5/2)", close(Vup, [1, 2], 1e-12) and close(Vdn, [2, 2.5], 1e-12))
ok("長さの2乗 7、成分の2乗和 5", close(Vup @ Vdn, 7, 1e-12) and close(V @ V, 7, 1e-12) and close(Vup @ Vup, 5, 1e-12))

# ---- 極座標と球面 ----
gpol = lambda x: np.diag([1.0, x[0] ** 2])
gsph = lambda x: np.diag([1.0, np.sin(x[0]) ** 2])
x = np.array([1.7, 0.6])
G = christ(gpol, x)
ok("極座標の Gamma", close([G[0, 1, 1], G[1, 0, 1], G[1, 1, 0]], [-x[0], 1 / x[0], 1 / x[0]], 1e-7))
ok("極座標の曲率は0", close(curvature(gpol, x), 0, 1e-5))
x = np.array([0.8, 0.3])
G = christ(gsph, x)
ok("球面の Gamma", close([G[0, 1, 1], G[1, 0, 1]], [-np.sin(x[0]) * np.cos(x[0]), 1 / np.tan(x[0])], 1e-7))
ok("球面の R^theta_{lambda theta lambda}=sin^2", close(curvature(gsph, x)[0, 1, 0, 1], np.sin(x[0]) ** 2, 1e-5))


# ---- 測地線：極座標で解いて直交座標の直線と比べる ----
def geo(t, s):
    r, th, vr, vth = s
    return [vr, vth, r * vth ** 2, -2 * vr * vth / r]


p0, v0 = np.array([1.0, 0.5]), np.array([-0.4, 0.9])
r0, th0 = np.hypot(*p0), np.arctan2(p0[1], p0[0])
s0 = [r0, th0, (p0 @ v0) / r0, (p0[0] * v0[1] - p0[1] * v0[0]) / r0 ** 2]
sol = solve_ivp(geo, (0, 2), s0, rtol=1e-11, atol=1e-12)
r, th = sol.y[0, -1], sol.y[1, -1]
ok("測地線は直線 p0+2 v0", close([r * np.cos(th), r * np.sin(th)], p0 + 2 * v0, 1e-7))


# ---- 一般の非線形な座標変換 ----
def phi(x):
    return np.array([x[0] + 0.2 * np.sin(x[1]), x[1] + 0.15 * x[0] ** 2])


def jac(f, x, h=1e-5):
    return np.array([d(f, x, i, h) for i in range(len(x))]).T


def psi(y):
    z = np.array(y, float)
    for _ in range(50):
        z = z - np.linalg.solve(jac(phi, z), phi(z) - y)
    return z


def g0(x):
    return np.array([[2 + np.sin(x[0]), 0.3 * x[1]], [0.3 * x[1], 1.5 + x[0] ** 2]])


def gt(y):
    B = jac(psi, y)
    return B.T @ g0(psi(y)) @ B


x0 = np.array([0.4, 0.7])
y0 = phi(x0)
A = jac(phi, x0)
B = np.linalg.inv(A)
ddphi = np.array([d(lambda z: jac(phi, z), x0, l, 1e-4) for l in range(2)])  # [l,k,j]
ddphi = np.einsum("lkj->kjl", ddphi)
G = christ(g0, x0)
rhs = np.einsum("ki,ihj,hm,jn->kmn", A, G, B, B) - np.einsum("khj,hm,jn->kmn", ddphi, B, B)
lhs = christ(gt, y0, 1e-4)
ok("Gamma の変換則（新座標の計量を差分して比較）", close(lhs, rhs, 1e-4))
ok("2階微分の項は0でない", np.max(np.abs(np.einsum("khj,hm,jn->kmn", ddphi, B, B))) > 0.1)

# 曲率はテンソル
R = curvature(g0, x0)
Rt = curvature(gt, y0, 1e-3)
ok("曲率の変換則", close(Rt, np.einsum("si,ijkl,jm,kq,ln->smqn", A, R, B, B, B), 2e-3) and np.max(np.abs(R)) > 0.05)


# ---- 伊藤型のドリフト：短時間の平均（ガウス求積）と比べる ----
def bfun(x):
    return np.array([np.cos(x[1]), -x[0] + 0.3])


def sig(x):
    return np.array([[0.8 + 0.2 * x[1], 0.1], [0.3 * x[0], 0.6]])


def afun(x):
    return sig(x) @ sig(x).T


nodes, w = np.polynomial.hermite_e.hermegauss(20)
w = w / w.sum()


def mean_inc(h):
    m = 0
    for z1, w1 in zip(nodes, w):
        for z2, w2 in zip(nodes, w):
            m = m + w1 * w2 * phi(x0 + bfun(x0) * h + sig(x0) @ np.array([z1, z2]) * np.sqrt(h))
    return (m - phi(x0)) / h


bt = A @ bfun(x0) + 0.5 * np.einsum("kij,ij->k", ddphi, afun(x0))
ok("b~ = 短時間の平均の増分", close(mean_inc(1e-4), bt, 1e-3))
ok("矢印の規則 A b は合わない", np.max(np.abs(A @ bfun(x0) - bt)) > 0.02)

# 計量で補正したドリフトはベクトル
at = A @ afun(x0) @ A.T
Vx = bfun(x0) + 0.5 * np.einsum("jl,ijl->i", afun(x0), G)
Vy = bt + 0.5 * np.einsum("mn,kmn->k", at, lhs)
ok("b + a Gamma/2 はベクトル", close(Vy, A @ Vx, 1e-4))


# ストラトノビッチのドリフトの変換
def corr(sfun, x):
    s = sfun(x)
    ds = np.array([d(sfun, x, j) for j in range(2)])  # [j,i,al]
    return 0.5 * np.einsum("ja,jia->i", s, ds)


sigt = lambda y: jac(phi, psi(y)) @ sig(psi(y))
ok("b^-hat はベクトル", close(bt - corr(sigt, y0), A @ (bfun(x0) - corr(sig, x0)), 1e-4))


# ---- 密度と確率流 ----
def pfun(x):
    return np.exp(-(x[0] ** 2 + 0.5 * x[1] ** 2 + 0.3 * x[0] * x[1]))


def flux(bf, af, pf, x, h=1e-4):
    return bf(x) * pf(x) - 0.5 * sum(d(lambda z: af(z)[:, j] * pf(z), x, j, h) for j in range(2))


def beta(y):
    return 1 / abs(np.linalg.det(jac(phi, psi(y))))


pt = lambda y: pfun(psi(y)) * beta(y)


def b_tilde(y):
    z = psi(y)
    dd = np.array([d(lambda q: jac(phi, q), z, l, 1e-4) for l in range(2)])
    return jac(phi, z) @ bfun(z) + 0.5 * np.einsum("lkj,jl->k", dd, afun(z))


a_tilde = lambda y: jac(phi, psi(y)) @ afun(psi(y)) @ jac(phi, psi(y)).T
Jt = flux(b_tilde, a_tilde, pt, y0, 1e-3)
J = flux(bfun, afun, pfun, x0)
ok("J~ = beta A J", close(Jt, beta(y0) * A @ J, 1e-4))
divt = sum(d(lambda y: flux(b_tilde, a_tilde, pt, y, 1e-3), y0, k, 1e-3)[k] for k in range(2))
div = sum(d(lambda z: flux(bfun, afun, pfun, z), x0, i, 1e-3)[i] for i in range(2))
ok("div J~ = beta div J", close(divt, beta(y0) * div, 1e-3))

# ---- 例：対数正規と混合分布の峰 ----
nd = lambda y, m, s: np.exp(-(y - m) ** 2 / (2 * s * s)) / (s * np.sqrt(2 * np.pi))


def peaks(v):
    return np.where((v[1:-1] > v[:-2]) & (v[1:-1] > v[2:]))[0] + 1


y = np.linspace(-8, 11, 190001)
m, s = 0.4, 0.7
pX = nd(y, m, s) * np.exp(-y)  # x=e^y の点での p_X
i = peaks(pX)
ok("対数正規の峰 y=m-s^2", len(i) == 1 and abs(y[i[0]] - (m - s * s)) < 1e-3)
pY = 0.5 * nd(y, 0, 1) + 0.5 * nd(y, 3, 1)
ok("混合分布：Yは2峰、Xは1峰", len(peaks(pY)) == 2 and len(peaks(pY * np.exp(-y))) == 1)
ustar = 2 / 3 * np.arccosh(1.5)
h_u = -ustar + 1.5 * np.tanh(1.5 * ustar)
ok("u*=0.642, h(u*)=0.476", abs(ustar - 0.642) < 5e-4 and abs(h_u - 0.476) < 1e-3
   and abs(np.tanh(1.5 * ustar) - np.sqrt(5) / 3) < 1e-12 and abs(np.log(2.618) - 0.962) < 1e-3)

# ---- 6-D1 の条件：格子で峰を数える ----
good = True
for s, c in [(1, 1.5), (1, 3), (1, 4), (1, 5), (1, 6), (0.5, 1.2), (0.5, 2), (0.5, 3), (1.5, 4), (1.5, 8)]:
    yy = np.linspace(-15, c + 10, 400001)
    logp = np.logaddexp(-yy ** 2 / (2 * s * s), -(yy - c) ** 2 / (2 * s * s))
    nY, nX = len(peaks(logp)), len(peaks(logp - yy))
    want_Y = 2 if c > 2 * s else 1
    hmax = -1e9
    if c > 2 * s:
        r_ = np.sqrt(c * c - 4 * s * s)
        hmax = r_ / (2 * s * s) - 2 / c * np.log((c + r_) / (2 * s))
    good &= nY == want_Y and nX == (2 if hmax > 1 else 1)
    print(f"     s={s} c={c}: peaks Y={nY} X={nX} hmax={hmax:.3f}")
ok("等分散の混合分布の峰の数の条件", good)

# ---- 演習 A2, A3, B3, C1, C2 ----
yv = 1.7
xv = np.log(yv)
ok("A2 ドリフト", abs((-xv * yv + 0.5 * yv) - yv * (0.5 - np.log(yv))) < 1e-12)
ok("A3 Gamma=-1/x", abs(christ(lambda z: np.array([[1 / z[0] ** 2]]), np.array([1.3]))[0, 0, 0] + 1 / 1.3) < 1e-7)

kap = 2.6
p = lambda x: x ** (kap - 1) * np.exp(-x)
pt3 = lambda y: 2 * y ** (2 * kap - 1) * np.exp(-y * y)
y1, h = 1.1, 1e-5
Jt3 = (2 * kap - 1 - 2 * y1 ** 2) / (4 * y1) * pt3(y1) - 0.25 * (pt3(y1 + h) - pt3(y1 - h)) / (2 * h)
gx = np.linspace(0.05, 6, 600001)
ok("B3 J~=0 と峰 kappa-1, kappa-1/2",
   abs(Jt3) < 1e-8 and abs(gx[np.argmax(p(gx))] - (kap - 1)) < 1e-4
   and abs(gx[np.argmax(pt3(gx))] ** 2 - (kap - 0.5)) < 1e-3)


# C1(3): b = -g Gamma/2 なら J = -sqrt(g) g^{ij} d_j rho / 2
def c1_b(x):
    return -0.5 * np.einsum("ij,kij->k", np.linalg.inv(g0(x)), christ(g0, x))


ginv = lambda x: np.linalg.inv(g0(x))
rho = lambda x: pfun(x) / np.sqrt(np.linalg.det(g0(x)))
J1 = flux(c1_b, ginv, pfun, x0)
J2 = -0.5 * np.sqrt(np.linalg.det(g0(x0))) * ginv(x0) @ np.array([d(rho, x0, j) for j in range(2)])
ok("C1 流れの式", close(J1, J2, 1e-6))

# C2: Lamperti 変換。sigma=1+x^2/2, b=sin x
sg = lambda x: 1 + 0.5 * x * x
ph = lambda x: quad(lambda u: 1 / sg(u), 0, x, epsabs=1e-13)[0]
x2, h = 0.8, 1e-3
Lphi = np.sin(x2) * (ph(x2 + h) - ph(x2 - h)) / (2 * h) + 0.5 * sg(x2) ** 2 * (ph(x2 + h) - 2 * ph(x2) + ph(x2 - h)) / h ** 2
ok("C2 ドリフト b/sigma - sigma'/2", abs(Lphi - (np.sin(x2) / sg(x2) - x2 / 2)) < 1e-5)

# C2(3): b=-x, sigma^2 の J=0 の密度で停留点
s1 = lambda x: np.sqrt(1 + x * x)  # sigma sigma' = x
bb = lambda x: 2 * x - x ** 3 / 2
gx = np.linspace(-4, 4, 80001)
logp = np.concatenate([[0], np.cumsum((2 * bb(gx) / s1(gx) ** 2)[1:] * np.diff(gx))]) - 2 * np.log(s1(gx))
ipk, irho = peaks(logp), peaks(logp + np.log(s1(gx)))
ok("C2 p の峰は b=sigma sigma'、rho の峰は b=sigma sigma'/2",
   len(ipk) == 2 and len(irho) == 2 and close(np.abs(gx[ipk]), np.sqrt(2), 1e-3) and close(np.abs(gx[irho]), np.sqrt(3), 1e-3))


# B2: 生成作用素を差分で作って比べる
def b2():
    mu1, mu2, s1_, s2_, k = 0.3, -0.2, 0.5, 0.8, 0.4
    xx = np.array([1.2, 0.7])
    b = np.array([mu1 * xx[0], mu2 * xx[1]])
    S = np.array([[s1_ * xx[0], 0], [s2_ * k * xx[1], s2_ * np.sqrt(1 - k * k) * xx[1]]])
    a = S @ S.T
    f = lambda z: np.array([z[0] * z[1], z[0] / z[1]])
    D2 = np.array([d(lambda z: jac(f, z), xx, l, 1e-4) for l in range(2)])
    bt_ = jac(f, xx) @ b + 0.5 * np.einsum("lkj,jl->k", D2, a)
    y_ = f(xx)
    w1 = y_[0] * (mu1 + mu2 + k * s1_ * s2_)
    w2 = y_[1] * (mu1 - mu2 + s2_ ** 2 - k * s1_ * s2_)
    at_ = jac(f, xx) @ a @ jac(f, xx).T
    wa = np.array([[y_[0] ** 2 * (s1_ ** 2 + s2_ ** 2 + 2 * k * s1_ * s2_), y_[0] * y_[1] * (s1_ ** 2 - s2_ ** 2)],
                   [y_[0] * y_[1] * (s1_ ** 2 - s2_ ** 2), y_[1] ** 2 * (s1_ ** 2 + s2_ ** 2 - 2 * k * s1_ * s2_)]])
    hat = np.array([y_[0] * (mu1 + mu2 - (s1_ ** 2 + s2_ ** 2) / 2), y_[1] * (mu1 - mu2 - (s1_ ** 2 - s2_ ** 2) / 2)])
    St = lambda q: jac(f, np.array([np.sqrt(q[0] * q[1]), np.sqrt(q[0] / q[1])])) @ np.array(
        [[s1_ * np.sqrt(q[0] * q[1]), 0], [s2_ * k * np.sqrt(q[0] / q[1]), s2_ * np.sqrt(1 - k * k) * np.sqrt(q[0] / q[1])]])
    return close(bt_, [w1, w2], 1e-6) and close(at_, wa, 1e-8) and close(bt_ - corr(St, y_), hat, 1e-5)


ok("B2 の係数", b2())

# D1: 共通の分散と異なる重み。峰が2つになる条件を格子の数え上げと比べる
def h_max(c, s):
    r = np.sqrt(c * c - 4 * s * s)
    return r / (2 * s * s) - 2 / c * np.log((c + r) / (2 * s))


yy = np.linspace(-15, 20, 140001)
bad = 0
for w in [0.02, 0.1, 0.3, 0.5, 0.7, 0.9]:
    for c, s in [(1.5, 1), (2.5, 1), (3, 1), (4, 1), (2, 0.6), (5, 1.5)]:
        L = np.log((1 - w) / w)
        q = w * nd(yy, 0, s) + (1 - w) * nd(yy, c, s)
        for shift, v in [(0, q), (c, q * np.exp(-yy))]:
            two = c > 2 * s and abs(L - shift) < c * h_max(c, s)
            bad += len(peaks(v)) != (2 if two else 1)
ok("D1 等分散・重み違いの峰の数", bad == 0)
q = 0.1 * nd(yy, 0, 1) + 0.9 * nd(yy, 3, 1)
ok("D1 例 w=0.1：Yは1峰、Xは2峰", len(peaks(q)) == 1 and len(peaks(q * np.exp(-yy))) == 2)
z = np.linspace(-6, 6, 1001)
ok("D1 平方完成の恒等式", close(nd(z, 1.2, 0.8) * np.exp(-z) / (np.exp(-1.2 + 0.32) * nd(z, 1.2 - 0.64, 0.8)), 1, 1e-9))

print("failures:", FAIL)
raise SystemExit(1 if FAIL else 0)
