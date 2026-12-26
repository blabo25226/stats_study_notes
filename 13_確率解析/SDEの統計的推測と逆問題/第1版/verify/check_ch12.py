"""第12章の本文と解答の数値・恒等式・反例を確かめる。不一致なら非0で終了。

図と実験は sim_ch12.py。不等式の検査の1か所だけ乱数を使う（シード1）。
"""
import numpy as np
from scipy.integrate import quad
from scipy.stats import norm

fails = []


def chk(name, cond):
    print(("OK " if cond else "NG ") + name)
    if not cond:
        fails.append(name)


pi = np.pi
# 冒頭の図と例題12.1
chk("fig coefficient k=1", abs(np.exp(-pi ** 2 * 0.01) - 0.90601) < 1e-5)
chk("fig coefficient k=8", abs(np.exp(-64 * pi ** 2 * 0.01) - 0.001806) < 2e-6)
chk("fig residual 0.0009", round(0.5 * np.exp(-64 * pi ** 2 * 0.01), 4) == 0.0009)
chk("reidai factor", abs(1e-3 * 7.3891 ** 4 - 2.98) < 0.005)

# 反例 white noise: variance >= delta^2 K^3/12 and diverges
prev = 0
for d in (1e-2, 1e-3, 1e-4):
    a = d ** 1.5
    k = np.arange(1, 2_000_001, dtype=float)
    s2 = k ** -2
    var = d ** 2 * np.sum(s2 / (s2 + a) ** 2)
    K = int(a ** -0.5)
    chk(f"cex white delta={d}", var >= d ** 2 * K ** 3 / 12 and var > prev and d ** 2 / a < 1)
    prev = var

# 例題: 事後分布
C = np.linalg.inv(np.diag([1, 0.1]) @ np.diag([1, 0.1]) / 0.01 + np.eye(2))
m = C @ np.diag([1, 0.1]) @ np.array([0.9, 0.05]) / 0.01
chk("reidai posterior", np.allclose(np.diag(C), [1 / 101, 0.5]) and np.allclose(m, [90 / 101, 0.25]))

# 補題: ヘリンジャーの上界（離散の一様事前分布で乱雑でないポテンシャル）
th = np.linspace(-1, 1, 2001)
w = np.ones_like(th) / th.size


def post(phi):
    q = w * np.exp(-phi)
    return q / q.sum()


def dh(p, q):
    return np.sqrt(0.5 * np.sum((np.sqrt(p) - np.sqrt(q)) ** 2))


M = 2.0
L = 2.0
C_M = 0.5 * np.sqrt(np.exp(2 * M) + np.exp(4 * M))
ok = True
for y in np.linspace(-1, 1, 9):
    for y2 in np.linspace(-1, 1, 9):
        ok &= dh(post((y - th ** 2) ** 2 / 2), post((y2 - th ** 2) ** 2 / 2)) <= C_M * L * abs(y - y2) + 1e-12
chk("thm stab bound (example G=theta^2)", ok)

# 反例 step
tt = (np.arange(200000) + 0.5) / 200000


def step_dh(y, y2):
    def p(v):
        q = np.exp(-(tt < v).astype(float))
        return q / q.sum()
    return dh(p(y), p(y2))


chk("cex step Z", abs((1 - 0.5 * (1 - 0.3679)) - 0.6840) < 1e-4 and abs(1 - 0.6 * (1 - 0.3679) - 0.6207) < 1e-4)
chk("cex step diff>0.43", 1.209 - np.sqrt(0.3679 / 0.6207) > 0.43)
ok = all(step_dh(0.5, 0.5 + D) >= 0.3 * np.sqrt(D) for D in (0.1, 0.01, 0.001))
chk("cex step dH>=0.3 sqrt(D)", ok)

# 期待値の不等式
x = np.linspace(-12, 12, 40001)
dx = x[1] - x[0]
p, q = norm.pdf(x), norm.pdf(x, 0.7, 1.3)
d = np.sqrt(0.5 * np.sum((np.sqrt(p) - np.sqrt(q)) ** 2) * dx)
g = x ** 2
chk("eq expect", abs(np.sum(g * (p - q)) * dx) <= 2 * np.sqrt(np.sum(g ** 2 * (p + q)) * dx) * d)
# B2
v, m1, m2 = 0.7, 0.2, 1.1
p, q = norm.pdf(x, m1, np.sqrt(v)), norm.pdf(x, m2, np.sqrt(v))
chk("B2 hellinger", abs(0.5 * np.sum((np.sqrt(p) - np.sqrt(q)) ** 2) * dx - (1 - np.exp(-(m1 - m2) ** 2 / (8 * v)))) < 1e-9)


# 随伴の例: 感度方程式を有限差分で解く（セル中心、陰的オイラー）
def solve(theta_fun, p0, D, T, n=400, nt=4000):
    h = 1.0 / n
    xc = h * (np.arange(n) + 0.5)
    xf = h * np.arange(1, n)
    b = theta_fun(xf)
    Mx = np.zeros((n, n))
    i = np.arange(n - 1)
    # 中心差分の流束（滑らかな例なので2次精度）
    for s, coeff_l, coeff_r in ((1, b / 2 + D / h, b / 2 - D / h),):
        Mx[i, i] -= coeff_l / h
        Mx[i + 1, i] += coeff_l / h
        Mx[i, i + 1] -= coeff_r / h
        Mx[i + 1, i + 1] += coeff_r / h
    I = np.eye(n)
    dt = T / nt
    S = np.linalg.solve(I - dt / 2 * Mx, I + dt / 2 * Mx)  # クランク・ニコルソン
    Sn = np.linalg.matrix_power(S, nt)
    return xc, h, Sn @ p0(xc)


D = 0.3
T = 0.8
nu = D * pi ** 2
p0 = lambda x: 1 - np.cos(2 * pi * x)


def F(th, weight, shape):
    xc, h, pT = solve(lambda x: th * shape(x), p0, D, T)
    return np.sum(weight(xc) * pT) * h


eps = 1e-4
cos1 = lambda x: np.cos(pi * x)
fd = (F(eps, cos1, lambda x: np.ones_like(x)) - F(-eps, cos1, lambda x: np.ones_like(x))) / (2 * eps)
exact = -2 * (1 - np.exp(-nu * T)) / nu - 2 / (9 * nu) * np.exp(-nu * T) * (1 - np.exp(-3 * nu * T))
print("  rei adj:", fd, exact)
chk("rei adj gradient", abs(fd - exact) < 2e-4)
fd = (F(eps, cos1, lambda x: x) - F(-eps, cos1, lambda x: x)) / (2 * eps)
exactA3 = -(1 - np.exp(-nu * T)) / nu - np.exp(-nu * T) * (1 - np.exp(-3 * nu * T)) / (9 * nu)
print("  A3:", fd, exactA3)
chk("A3 gradient", abs(fd - exactA3) < 2e-4)

# 反例: 境界条件を外した随伴
D, T = 1 / pi ** 2, 1.0
fd = (F(eps, lambda x: x, lambda x: np.ones_like(x)) - F(-eps, lambda x: x, lambda x: np.ones_like(x))) / (2 * eps)
print("  cex bc true gradient:", fd, "naive:", T)
# 境界条件をみたす随伴の固有関数展開で独立に計算する（D*pi^2=1、T=1）
k = np.arange(1, 4000, 2, dtype=float)
series = quad(lambda t: np.sum(4 / (k * pi) * np.exp(-k ** 2 * (1 - t)) * (2 / (k * pi) - np.exp(-4 * t) * 2 * k / (pi * (k ** 2 - 4)))), 0, 1, limit=200)[0]
print("  cex bc series:", series)
chk("cex bc ~0.56 < T", abs(fd - 0.555) < 0.002 and abs(series - fd) < 0.002)


# 離散化してから微分 と 微分してから離散化（rei:12-adj を粗い格子で）
def two_gradients(n, nt):
    D, T = 0.3, 0.8
    h = 1.0 / n
    xc = h * (np.arange(n) + 0.5)
    i = np.arange(n - 1)

    def mat(th):
        Mx = np.zeros((n, n))
        w = th * h / D
        Bm = 1 + w / 2 if abs(w) < 1e-6 else (-w) / np.expm1(-w)
        Bp = 1 - w / 2 if abs(w) < 1e-6 else w / np.expm1(w)
        c = D / h ** 2
        Mx[i, i] -= c * Bm
        Mx[i + 1, i] += c * Bm
        Mx[i, i + 1] += c * Bp
        Mx[i + 1, i + 1] -= c * Bp
        return Mx

    dt = T / nt
    I = np.eye(n)

    def run(th):
        S = np.linalg.inv(I - dt * mat(th))
        P = [p0(xc)]
        for _ in range(nt):
            P.append(S @ P[-1])
        return S, P

    r = np.cos(pi * xc) * h
    eps = 1e-5
    fd = (r @ run(eps)[1][-1] - r @ run(-eps)[1][-1]) / (2 * eps)
    S, P = run(0.0)
    dM = (mat(1e-5) - mat(-1e-5)) / 2e-5
    lam = r.copy()
    disc = 0.0
    for k in range(nt, 0, -1):
        mu = S.T @ lam
        disc += dt * mu @ dM @ P[k]
        lam = mu
    # 連続の随伴を別に離散化: u は後退オイラー、u_x は中心差分、時間は左端の p
    u = np.cos(pi * xc)
    Su = np.linalg.inv(I - dt * mat(0.0).T)
    cont = 0.0
    for k in range(nt, 0, -1):
        ux = np.gradient(u, h)
        cont += dt * h * np.sum(ux * P[k - 1])
        u = Su @ u
    return fd, disc, cont


fd, disc, cont = two_gradients(20, 40)
print("  discrete/continuous:", fd, disc, cont)
chk("discrete adjoint exact", abs(disc - fd) / abs(fd) < 1e-6)
chk("continuous-then-discretize differs", abs(cont - fd) / abs(fd) > 1e-3)
fd2, _, cont2 = two_gradients(80, 640)
chk("difference shrinks", abs(cont2 - fd2) < abs(cont - fd))


# 到達時刻
def fpt(t, S, mu, s):
    return S / (s * np.sqrt(2 * pi * t ** 3)) * np.exp(-(S - mu * t) ** 2 / (2 * s * s * t))


for S, mu, s, c in ((1.0, 0.5, 0.8, 2.0), (2.0, 0.0, 1.0, 3.0), (0.7, 1.5, 1.2, 0.4)):
    H = norm.cdf((S - mu * c) / (s * np.sqrt(c))) - np.exp(2 * mu * S / s ** 2) * norm.cdf((-S - mu * c) / (s * np.sqrt(c)))
    chk(f"B1 survival S={S} mu={mu}", abs(H - (1 - quad(fpt, 0, c, args=(S, mu, s))[0])) < 1e-8)
chk("scale invariance", abs(fpt(1.3, 1, 0.5, 0.8) - fpt(1.3, 3, 1.5, 2.4)) < 1e-12)

# 吸収: 級数と g(1-x)
k = np.arange(1, 400)
xx = np.linspace(0, 1, 4001)
h = xx[1] - xx[0]


def bump(a, b):
    z = (2 * xx - a - b) / (b - a)
    f = np.where(np.abs(z) < 1, np.exp(-1 / np.maximum(1 - z * z, 1e-300)), 0)
    return f / (f.sum() * h)


def surv(g, t, D=0.5):
    E = np.sqrt(2) * np.sin(np.outer(k, pi * xx))
    gk = E @ g * h
    ck = np.sqrt(2) * (1 - (-1.0) ** k) / (k * pi)
    return np.sum(np.exp(-D * pi ** 2 * k ** 2 * t) * ck * gk)


g = bump(0.1, 0.5)
chk("prop init symmetry", all(abs(surv(g, t) - surv(g[::-1], t)) < 1e-10 for t in (0.02, 0.2, 1)))
g0 = bump(0.2, 0.8)
diffs, norms = [], []
for n in (4, 16, 64):
    hn = 0.5 * g0 * np.cos(2 * pi * n * xx)
    gn = (g0 + hn) / (1 + hn.sum() * h)
    diffs.append(max(abs(surv(gn, t) - surv(g0, t)) for t in (0.001, 0.01, 0.1, 0.5)))
    norms.append(np.sqrt(np.sum((gn - g0) ** 2) * h))
print("  C2 data diff", diffs, "L2", norms)
chk("C2 data diff -> 0, L2 stays", diffs[2] < 0.05 * diffs[0] and norms[2] > 0.3 * np.sqrt(np.sum(g0 ** 2) * h))

# A1, A2, B3, C1
chk("A1", min(n for n in range(1, 10) if np.exp(n * n / 4) >= 10) == 4)
chk("A2", abs(0.2 * 2 * 3 - 1.2) < 1e-12)
s, dlt, f = 0.6, 0.3, 1.7
al = np.linspace(0, 1, 200001)
R = (al ** 2 * f ** 2 + dlt ** 2 * s ** 2) / (s ** 2 + al) ** 2
chk("B3 optimal alpha", abs(al[R.argmin()] - dlt ** 2 / f ** 2) < 1e-4 and abs(R.min() - dlt ** 2 * f ** 2 / (s ** 2 * f ** 2 + dlt ** 2)) < 1e-8)
rng_ok = True
DD, TT, Mm = 0.1, 0.5, 1.0
ks = np.arange(1, 60)
lam = DD * pi ** 2 * ks ** 2
for j in (1, 3, 8, 15):
    fk = np.zeros_like(lam)
    fk[j - 1] = Mm / np.sqrt(lam[j - 1])
    e = np.linalg.norm(np.exp(-lam * TT) * fk)
    for N in (1, 4, 10):
        rng_ok &= np.sum(fk ** 2) <= np.exp(2 * lam[N - 1] * TT) * e ** 2 + Mm ** 2 / lam[N] + 1e-12
chk("C1 (1) on single modes", rng_ok)

# 追加の例題
sg = np.exp(-np.arange(1, 5) ** 2 / 2)
al = 1e-3
chk("reidai filter", np.allclose(sg / (sg ** 2 + al), [1.64, 7.0, 9.9, 0.34], rtol=0.02) and np.allclose(al / (sg ** 2 + al), [0.003, 0.05, 0.89, 1.0], atol=0.005))
ck = np.arange(1, 4) ** -4.0
ratio = 1e-4 / (ck * np.exp(-np.arange(1, 4) ** 2.0) + 1e-4)
chk("reidai var", np.allclose(ratio, [0.0003, 0.081, 0.98], atol=0.005))


def cell(th):
    w = th
    Bm = 1 + w / 2 if abs(w) < 1e-9 else (-w) / np.expm1(-w)
    Bp = 1 - w / 2 if abs(w) < 1e-9 else w / np.expm1(w)
    M2 = np.array([[-Bm, Bp], [Bm, -Bp]])
    return np.linalg.solve(np.eye(2) - M2, np.array([1.0, 0]))[0]


chk("reidai cell -1/6", abs((cell(1e-4) - cell(-1e-4)) / 2e-4 + 1 / 6) < 1e-6)
t = np.array([0.5, 1, 1.5, 2])
a1 = 1 / np.sqrt(np.mean(1 / t) - 1 / t.mean())
b1 = a1 / t.mean()


def ll(a, b):
    return 4 * np.log(a) - a ** 2 / 2 * np.sum(1 / t) + 4 * a * b - b ** 2 / 2 * t.sum()


chk("reidai fpt MLE", abs(a1 - 2.034) < 2e-3 and abs(b1 - 1.627) < 2e-3 and all(ll(a1, b1) >= ll(a1 + da, b1 + db) for da in (-0.01, 0, 0.01) for db in (-0.01, 0, 0.01)))
# 安定性の速さ sqrt(2 M eps)
rr = np.random.default_rng(1)
kk = np.arange(1, 50)
ok = True
for _ in range(200):
    d = rr.standard_normal(kk.size) / kk ** 2
    ok &= np.sum(d ** 2) <= np.linalg.norm(d / kk) * np.linalg.norm(kk * d) + 1e-12
chk("interpolation inequality", ok)

chk("odd mode ratio", abs(np.exp(-9) / np.exp(-1) - 3.4e-4) < 1e-5 and abs(np.sqrt(0.25 / 1e4) - 0.005) < 1e-12)
hs = np.linspace(0.01, 1.0, 100000)
bd = 0.001 / hs + 3 * hs**2 / 6
chk("reidai diff", abs(hs[bd.argmin()] - 0.1) < 1e-4 and abs(bd.min() - 0.015) < 1e-9)
# 演習12-A4（ノイマン条件）
chk("A4 neumann", abs(0.1 * np.e - 0.272) < 5e-4 and abs(0.01 * np.exp(9 / 4) - 0.095) < 5e-4
    and abs(7.3891 * 1.2840 - 9.49) < 5e-3)
# 端ごとの部分密度: 差は偶数モードだけ、積分すると d_{r,k}
ke = np.arange(1, 7)
gk = np.random.default_rng(3).standard_normal(ke.size) / ke ** 3
Dv, tv = 0.5, 0.05
nu = Dv * pi ** 2 * ke ** 2


def pdens(x, t):
    return np.sum(np.exp(-nu * t) * gk * np.sqrt(2) * np.sin(ke * pi * x))


hh = 1e-5
j1 = -Dv * (pdens(1, tv) - pdens(1 - hh, tv)) / hh
j0 = Dv * (pdens(hh, tv) - pdens(0, tv)) / hh
f1 = np.sqrt(2) * pi * Dv * np.sum((-1.0) ** (ke + 1) * ke * gk * np.exp(-nu * tv))
f0 = np.sqrt(2) * pi * Dv * np.sum(ke * gk * np.exp(-nu * tv))
even = 2 * np.sqrt(2) * pi * Dv * np.sum((ke % 2 == 0) * ke * gk * np.exp(-nu * tv))
chk("end flux", abs(j1 - f1) < 1e-6 and abs(j0 - f0) < 1e-6 and abs(f0 - f1 - even) < 1e-12)
xq = (np.arange(20000) + 0.5) / 20000
d1 = np.array([np.mean(xq * np.sqrt(2) * np.sin(k * pi * xq)) for k in ke])
chk("end survival coef", np.allclose(d1, np.sqrt(2) * (-1.0) ** (ke + 1) / (ke * pi), atol=1e-7))
# チホノフの偏りの上界（alpha=delta、sum lambda f^2 <= M^2）
ok = True
kk = np.arange(1, 400)
for Tv in (0.01, 0.1):
    lam_k = pi ** 2 * kk ** 2
    sig = np.exp(-lam_k * Tv)
    for al in (1e-2, 1e-4, 1e-8):
        for k0 in range(1, 30):
            f = np.zeros(kk.size)
            f[k0 - 1] = 1 / np.sqrt(lam_k[k0 - 1])
            bias2 = np.sum((al / (sig ** 2 + al) * f) ** 2)
            ok &= bias2 <= al * np.sum(f ** 2) + 4 * Tv / np.log(1 / al) + 1e-15
chk("tikhonov bias bound", ok)
if fails:
    raise SystemExit(f"failed: {fails}")
print("ALL OK")
