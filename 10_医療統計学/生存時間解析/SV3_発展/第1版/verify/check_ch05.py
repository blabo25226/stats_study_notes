"""SV3 第5章の数値・反例・恒等式の検算。不一致があれば assert で非0終了する。"""
import numpy as np
from scipy.integrate import quad
from scipy.linalg import expm
from scipy.optimize import minimize
from scipy.special import digamma, exp1, gammaln

TOL = 1e-9


def close(a, b, tol=TOL):
    assert abs(a - b) <= tol * max(1.0, abs(b)), (a, b)


def near(a, b, d=0.0006):
    """本文の丸めた数値との一致。"""
    assert abs(a - b) <= d, (a, b)


# ---- 冒頭の表（ガンマ theta=1, r=0.5） ----
def rho_g(s, r=0.5, th=1.0):
    return r * (1 + th * s) / (1 + th * r * s)


for t, v in [(0, 0.50), (1, 0.67), (4, 0.83), (18, 0.95)]:
    near(rho_g(t), v, 0.005)

# ---- 2種類の患者（Z=0.5, 1.5） ----
for t, v in [(0, 0.5), (1, 0.269), (2, 0.119), (4, 0.018)]:
    near(1 / (1 + np.exp(t)), v)


def m2(s, lo, hi):
    w = np.array([np.exp(-lo * s), np.exp(-hi * s)])
    return float((w * [lo, hi]).sum() / w.sum())


for s in [0.3, 1.0, 2.5, 7.0]:
    close(m2(s, 0.5, 1.5), 0.5 + 1 / (1 + np.exp(s)))
    close(m2(s, 0.1, 1.9), 0.1 + 1.8 / (1 + np.exp(1.8 * s)))

# ---- 跳びの反例 ----
L13 = lambda s: 0.5 * (np.exp(-s) + np.exp(-3 * s))
near(1 - L13(1), 0.791)

# ---- 3分布の L と m（数値積分） ----
th = 0.7
for s in [0.1, 1.0, 5.0]:
    f_g = lambda z: z ** (1 / th - 1) * np.exp(-z / th - gammaln(1 / th) - np.log(th) / th)
    num = quad(lambda z: np.exp(-s * z) * f_g(z), 0, np.inf)[0]
    close(num, (1 + th * s) ** (-1 / th), 1e-6)
    f_ig = lambda z: np.exp(-(z - 1) ** 2 / (2 * th * z)) / np.sqrt(2 * np.pi * th * z ** 3) if z > 0 else 0.0
    I0 = quad(lambda z: np.exp(-s * z) * f_ig(z), 0, np.inf)[0]
    I1 = quad(lambda z: z * np.exp(-s * z) * f_ig(z), 0, np.inf)[0]
    I2 = quad(lambda z: z * z * np.exp(-s * z) * f_ig(z), 0, np.inf)[0]
    c = np.sqrt(1 + 2 * th * s)
    close(I0, np.exp((1 - c) / th), 1e-6)
    close(I1 / I0, 1 / c, 1e-6)
    close(I2 / I0 - (I1 / I0) ** 2, th / c ** 3, 1e-6)
    f_ps = lambda z: z ** -1.5 * np.exp(-1 / (4 * z)) / (2 * np.sqrt(np.pi)) if z > 0 else 0.0
    P0 = quad(lambda z: np.exp(-s * z) * f_ps(z), 0, np.inf)[0]
    P1 = quad(lambda z: z * np.exp(-s * z) * f_ps(z), 0, np.inf)[0]
    close(P0, np.exp(-np.sqrt(s)), 1e-6)
    close(P1 / P0, 0.5 * s ** -0.5, 1e-6)

# ---- PVF: m の式、平均1・分散theta、alpha=1/2 は逆ガウス ----
for a in [0.2, 0.5, 0.8]:
    logL = lambda s: (1 - a) / (a * th) * (1 - (1 + th * s / (1 - a)) ** a)
    for s in [0.5, 2.0]:
        h = 1e-6
        m = -(logL(s + h) - logL(s - h)) / (2 * h)
        close(m, (1 + th * s / (1 - a)) ** (a - 1), 1e-6)
    d = 1e-5
    close((logL(2 * d) - 2 * logL(d) + logL(0)) / d ** 2, th, 1e-3)
close((1 - 0.5) / (0.5 * th) * (1 - np.sqrt(1 + 2 * th * 3)), (1 - np.sqrt(1 + 2 * th * 3)) / th)

# ---- 2点反例の数値 ----
m19 = lambda s: 0.1 + 1.8 / (1 + np.exp(1.8 * s))
near(m19(2.5), 0.1198, 0.0001)
near(m19(1.25), 0.2716, 0.0001)
near(0.5 * m19(1.25) / m19(2.5), 1.13, 0.005)
near(m19(5), 0.1002, 0.0001)
near(0.5 * m19(5) / m19(10), 0.501, 0.001)
assert all(0.5 * (np.exp(-0.05 * s) + np.exp(-0.95 * s)) > 0.5 * (np.exp(-0.1 * s) + np.exp(-1.9 * s))
           for s in np.linspace(0.01, 30, 300))

# ---- ハザード比の式と図の値 ----
near(0.5 ** 0.7, 0.6156, 0.0001)
near(np.sqrt(0.5), 0.707)

# ---- ケンドールの tau ----
def tau_from_L(dL):
    return 1 - 4 * quad(lambda s: s * dL(s) ** 2, 0, np.inf, limit=400)[0]


for t in [0.3, 2.0, 5.0]:
    close(tau_from_L(lambda s: -(1 + t * s) ** (-1 / t - 1)), t / (t + 2), 1e-6)
for a in [0.3, 0.5, 0.8]:
    I = quad(lambda u: a * u * np.exp(-2 * u), 0, np.inf)[0]
    close(1 - 4 * I, 1 - a, 1e-8)
    # s の積分でも確かめる（置換 s=u**(1/a)）
for t in [0.5, 1.0, 4.0, 40.0]:
    num = tau_from_L(lambda s: -np.exp((1 - np.sqrt(1 + 2 * t * s)) / t) / np.sqrt(1 + 2 * t * s))
    closed = 0.5 - 1 / t + 2 / t ** 2 * np.exp(2 / t) * exp1(2 / t)
    close(num, closed, 1e-6)
    assert 0 < closed < 0.5
# E[((Z-Z')/(Z+Z'))^2] と 1-4∫ が一致（2点分布）
lo, hi = 0.1, 1.9
direct = 0.5 * ((hi - lo) / (hi + lo)) ** 2
dL = lambda s: -0.5 * (lo * np.exp(-lo * s) + hi * np.exp(-hi * s))
close(tau_from_L(dL), direct, 1e-6)
# 反例 Z∈{0,2}
close(tau_from_L(lambda s: -np.exp(-2 * s)), 0.75, 1e-8)
rng = np.random.default_rng(1)
n = 200000
Z = 2.0 * rng.integers(0, 2, (n, 2))
with np.errstate(divide="ignore"):
    T1 = np.where(Z > 0, rng.exponential(1, (n, 2)) / np.where(Z > 0, Z, 1), np.inf)
    T2 = np.where(Z > 0, rng.exponential(1, (n, 2)) / np.where(Z > 0, Z, 1), np.inf)
sg = lambda x: np.where(x[:, 0] == x[:, 1], 0, np.where(x[:, 0] > x[:, 1], 1, -1))
assert abs(np.mean(sg(T1) * sg(T2)) - 0.5) < 0.01

# ---- 相互比 ----
def cross(L, s, h=1e-4):
    d1 = (L(s + h) - L(s - h)) / (2 * h)
    d2 = (L(s + h) - 2 * L(s) + L(s - h)) / h ** 2
    return L(s) * d2 / d1 ** 2


for s in [0.3, 1.0, 3.0]:
    close(cross(lambda x: (1 + x) ** -1, s), 2.0, 1e-5)
    close(cross(lambda x: np.exp((1 - np.sqrt(1 + 2 * x)) / 1.0), s), 1 + 1 / np.sqrt(1 + 2 * s), 1e-5)
    close(cross(lambda x: np.exp(-np.sqrt(x)), s), 1 + 1 / np.sqrt(s), 1e-5)

# ---- 識別: S=(1+t)^-2 の3通り ----
for t in [0.2, 1.0, 3.0]:
    S = (1 + t) ** -2
    close(np.exp(-2 * np.log(1 + t)), S)
    close(1 / (1 + ((1 + t) ** 2 - 1)), S)
    close(np.exp(-np.sqrt(4 * np.log(1 + t) ** 2)), S)
    h = 1e-6
    close((4 * np.log(1 + t + h) ** 2 - 4 * np.log(1 + t - h) ** 2) / (2 * h), 8 * np.log(1 + t) / (1 + t), 1e-6)
    close((np.expm1(0.5 * (t + h)) - np.expm1(0.5 * (t - h))) / (2 * h) / 0.5, np.exp(0.5 * t), 1e-6)

# ---- ガンマ共有フレイルティ: 尤度・事後分布・スコア ----
def marg(th, D, H):
    k = 1 / th
    f = lambda z: z ** (k + D - 1) * np.exp(-(k + H) * z - gammaln(k) - k * np.log(th))
    I0 = quad(f, 0, np.inf)[0]
    I1 = quad(lambda z: z * f(z), 0, np.inf)[0]
    return I0, I1 / I0


for th_, D, H in [(0.5, 2, 0.8), (2.0, 0, 1.3), (1.3, 3, 2.2)]:
    I0, w = marg(th_, D, H)
    close(I0, np.prod([1 + k * th_ for k in range(D)]) * (1 + th_ * H) ** (-1 / th_ - D), 1e-7)
    close(w, (1 + th_ * D) / (1 + th_ * H), 1e-7)
close(marg(0.5, 2, 0.8)[1], 10 / 7, 1e-7)
near(4 / 2.8 ** 2, 0.510)
near(1.5 / 1.4 ** 4, 0.390)


def li(th, D, H):
    return sum(np.log1p(k * th) for k in range(D)) - (1 / th + D) * np.log1p(th * H)


DH = [(3, 1.5), (0, 1.0), (2, 1.0), (0, 1.5)]
for D, H in DH:
    e = 1e-5
    fd = (li(2 * e, D, H) - li(e, D, H)) / e
    close(fd, ((D - H) ** 2 - D) / 2, 1e-3)
close(sum(((D - H) ** 2 - D) / 2 for D, H in DH), 0.75)
assert sum(D for D, _ in DH) == sum(H for _, H in DH)

# ---- 固定した theta で EM と罰則つき部分尤度が一致（人工データ、同順位なし） ----
rng = np.random.default_rng(5)
G, ni, theta, beta0 = 12, 3, 0.8, 0.7
gid = np.repeat(np.arange(G), ni)
x = rng.integers(0, 2, G * ni).astype(float)
z = rng.gamma(1 / theta, theta, G)
T = rng.exponential(1, G * ni) / (z[gid] * np.exp(beta0 * x))
C = rng.exponential(2, G * ni)
tt, d = np.minimum(T, C), (T <= C).astype(float)
assert len(np.unique(tt)) == len(tt)
risk = (tt[None, :] >= tt[:, None]).astype(float)  # risk[k, j]: j は k の時刻で at risk
D_i = np.bincount(gid, d, G)


def neg_ppl(p):
    b, u = p[0], p[1:]
    eta = b * x + u[gid]
    S0 = risk @ np.exp(eta)
    val = np.sum(d * (eta - np.log(S0))) + np.sum(u - np.exp(u)) / theta
    grad_eta = d - np.exp(eta) * (risk.T @ (d / S0))
    g = np.r_[np.sum(x * grad_eta), np.bincount(gid, grad_eta, G) + (1 - np.exp(u)) / theta]
    return -val, -g


res = minimize(neg_ppl, np.zeros(G + 1), jac=True, method="BFGS", options={"gtol": 1e-10, "maxiter": 2000})
b_ppl, w_ppl = res.x[0], np.exp(res.x[1:])

b, w = 0.0, np.ones(G)
for it in range(3000):
    for _ in range(3):  # M 段階: log w をオフセットにしたコックスのニュートン法
        r = w[gid] * np.exp(b * x)
        S0, S1 = risk @ r, risk @ (r * x)
        U = np.sum(d * (x - S1 / S0))
        I = np.sum(d * (risk @ (r * x * x) / S0 - (S1 / S0) ** 2))
        b += U / I
    jump = d / (risk @ (w[gid] * np.exp(b * x)))
    Lam = risk.T @ jump  # Lambda0(t_j)
    H_i = np.bincount(gid, Lam * np.exp(b * x), G)
    w_new = (1 + theta * D_i) / (1 + theta * H_i)  # E 段階
    done = np.max(np.abs(w_new - w)) < 1e-12
    w = w_new
    if done:
        break
close(b, b_ppl, 1e-5)
assert np.max(np.abs(w - w_ppl)) < 1e-5
close(w.mean(), 1.0, 1e-6)

# ---- 動くフレイルティ（2状態） ----
def nu1(a, b, q):
    return (a + b) / 2 + q - np.hypot((b - a) / 2, q)


A = np.array([[1.0, -0.5], [-0.5, 2.0]])
close(np.linalg.eigvalsh(A)[0], nu1(0.5, 1.5, 0.5))
S = lambda t: np.sum(expm(-A * t) @ np.array([0.5, 0.5]))
close(-(np.log(S(31)) - np.log(S(30))), nu1(0.5, 1.5, 0.5), 1e-8)
near(nu1(0.5, 1.5, 0.5), 0.7929, 0.0001)
near(nu1(0.25, 0.75, 0.5), 0.4410, 0.0001)
near(nu1(0.25, 0.75, 0.5) / nu1(0.5, 1.5, 0.5), 0.556)
close(nu1(0.25, 0.75, 1e-9) / nu1(0.5, 1.5, 1e-9), 0.5, 1e-6)
close(nu1(0.25, 0.75, 1e5) / nu1(0.5, 1.5, 1e5), 0.5, 1e-4)

# ---- 相関ガンマ（演習 C3） ----
th_, k0 = 0.8, 0.5
k1 = 1 / th_ - k0
lS = lambda a, b: -k0 * np.log1p(th_ * (a + b)) - k1 * (np.log1p(th_ * a) + np.log1p(th_ * b))
h = 1e-4
S_ = lambda a, b: np.exp(lS(a, b))
d12 = (S_(h, h) - S_(h, 0) - S_(0, h) + 1) / h ** 2
d1 = (S_(h, 0) - 1) / h
close(1 * d12 / d1 ** 2, 1 + k0 * th_ * th_, 1e-3)

# ---- 演習の数値 ----
near((1 + 0.5) ** -2, 0.444)
near(0.5 * np.sqrt(9 / 5), 0.671)
near(1 / np.sqrt(7), 0.378)
near(1 / (1 + np.e ** 2), 0.119)
near(m2(2, 0.5, 1.5), 0.619)
near(m2(1, 0.5, 1.5), 0.769)
near(0.5 * m2(1, 0.5, 1.5) / m2(2, 0.5, 1.5), 0.621)
close(0.7 ** 2, 0.49)
assert digamma(1.0) < 0  # E[log Z] の計算に使う関数が読める

# ---- 本文の例：組の生存と EM の1回 ----
near(0.5 * (np.exp(-0.5) + np.exp(-1.5)), 0.415)
near(0.5 * (np.exp(-1) + np.exp(-3)), 0.209)
near(0.415 ** 2, 0.172)
W, D = np.array([3.0, 9.0, 7.0]), np.array([2.0, 0.0, 1.0])
w1 = (1 + D) / (1 + 0.2 * W)
assert np.allclose(w1, [1.875, 0.357143, 0.833333], atol=1e-4)
near(D.sum() / (w1 * W).sum(), 0.204)

# ---- 実データ（kidney, rats） ----
import glob
import os
import shutil
import subprocess

rs = os.environ.get("RSCRIPT") or shutil.which("Rscript")
if not rs:
    cand = sorted(glob.glob(os.path.join(os.environ.get("ProgramFiles", ""), "R", "*", "bin", "Rscript.exe")))
    rs = cand[-1] if cand else None
if rs:
    code = (
        'suppressMessages(library(survival));'
        'a<-function(f) cat(unname(f$coef[1]), 0, "");'
        'b<-function(f) cat(unname(f$coef[1]), f$history[[1]]$theta, "");'
        'k<-survival::kidney; k2<-subset(k, id!=21); r<-subset(survival::rats, sex=="f");'
        'a(coxph(Surv(time,status)~sex, data=k));'
        'b(coxph(Surv(time,status)~sex+frailty(id,method="em"), data=k));'
        'a(coxph(Surv(time,status)~sex, data=k2));'
        'b(coxph(Surv(time,status)~sex+frailty(id,method="em"), data=k2));'
        'a(coxph(Surv(time,status)~rx, data=r));'
        'b(coxph(Surv(time,status)~rx+frailty(litter,method="em"), data=r));'
        'cat(length(unique(k$id)), length(unique(k2$id)), nrow(r), sum(r$status), length(unique(r$litter)),'
        ' k$sex[k$id==21][1])'
    )
    v = [float(x) for x in subprocess.run([rs, "-e", code], check=True, capture_output=True, text=True).stdout.split()]
    for i, (coef, th_hat) in enumerate(
        [(-0.838, 0), (-1.563, 0.398), (-1.680, 0), (-1.680, 0.000), (0.905, 0), (0.914, 0.499)]
    ):
        near(v[2 * i], coef)
        near(v[2 * i + 1], th_hat)
    assert v[12:] == [38, 37, 150, 40, 50, 1]
else:
    print("Rscript がないので kidney と rats の確認は飛ばした")

print("check_ch05: all passed")
