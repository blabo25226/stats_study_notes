"""第9章の決定的な検算。不一致なら非0で終わる。本文の式を別の方法でも確かめる。"""
import itertools
import math
import pathlib
import re
import sys

import numpy as np
from scipy.integrate import dblquad, quad
from scipy.linalg import expm, null_space

PARTS = pathlib.Path(__file__).resolve().parents[1] / "parts"
TEX = (PARTS / "ch09.tex").read_text(encoding="utf-8")
log2 = math.log(2)


def close(a, b, tol, msg=""):
    assert abs(a - b) <= tol, f"{msg}: {a} != {b}"


def has(s):
    assert s in TEX, f"本文にない: {s}"


# 9.1 濃度の限界
n_um3 = 6.02214e23 * 1e-6 / 1e15
close(n_um3, 602, 1, "1uM")
close(math.sqrt(3 / (5 * math.pi * 500 * 1 * 602 * 1)), 8.0e-4, 5e-6)
close(20 / 8.0e-4 / 1000, 25, 0.1)

# 9.2 拡散係数：生成行列の指数で相関を作り、MSD を数値積分
lam, v, t = 0.7, 3.0, 2.3
Q = np.array([[-lam, lam], [lam, -lam]])
s = np.array([1.0, -1.0])
corr = lambda w: 0.5 * s @ expm(Q * w) @ s
msd = 2 * v**2 * quad(lambda w: (t - w) * corr(w), 0, t)[0]
close(msd, v**2 / lam * (t - (1 - math.exp(-2 * lam * t)) / (2 * lam)), 1e-9, "MSD")

# 定理9.2：定常密度を積分し、定常の式 E[Lf]=0 と線形式の誤差の上限を確かめる
for a, eps in itertools.product([0.3, 1.0, 4.0], [0.02, 0.1, 0.4]):
    al, be = a * (1 - eps) - 1, a * (1 + eps) - 1
    g = lambda x: math.exp(-2 * a * eps * x)
    E = lambda h: quad(lambda x: h(x) * g(x), -1, 1, weight="alg", wvar=(be, al))[0]
    Z = E(lambda x: 1)
    Es = E(lambda x: x) / Z          # E[s|x]=x
    assert abs(Es - eps / (1 + 2 * a)) <= 2 * a * eps**2 / (1 + 2 * a) + 1e-9, (a, eps, Es)
    # f = s x^2, x^3 に対する E[Lf]=0（x=r/w、時間の単位 1/lambda0 ではなく tau=a/lambda0, lambda0=1）
    for k in range(4):
        for par in (0, 1):
            def Lf(x, k=k, par=par):
                tot = 0
                for sg in (1, -1):
                    p = (1 + sg * x) / 2
                    f = lambda s_: s_**par * x**k
                    d = sg**par * k * x**(k - 1) if k else 0
                    tot += p * ((sg - x) / a * d + (1 - eps * x) * (f(-sg) - f(sg)))
                return tot
            close(E(Lf) / Z, 0, 1e-7, f"Lf {a} {eps} {k} {par}")
    if a == 1.0 and eps == 0.1:
        close(Es, 0.03351, 5e-6, "SIM theory")
has("0.03351")
close(20 * 0.1 / (1 + 2 * 0.5 * 3), 0.5, 1e-12)
close(20**2 / (2 * 0.5), 400, 1e-9)

# 反例9.3：位置だけに依存する率。有限体積の生成行列の定常分布は一様
N = 60
L, vv = 1.0, 1.0
h = L / N
lamx = 3 * (1 - 0.8 * (np.arange(N) + 0.5) * h)
G = np.zeros((2 * N, 2 * N))
def add(i, j, r):
    G[i, j] += r
    G[i, i] -= r
for i in range(N):
    add(i, N + i, lamx[i]); add(N + i, i, lamx[i])
    add(i, i + 1, vv / h) if i < N - 1 else add(i, N + i, vv / h)
    add(N + i, N + i - 1, vv / h) if i > 0 else add(N + i, i, vv / h)
p = null_space(G.T)[:, 0]
p /= p.sum()
assert np.ptp(p[:N] + p[N:]) < 1e-10, "一様でない"

# 定理9.4：適応。G の形を変えても落ち着き先は同じ。RK4
def run(k_R, k_B, Gf, u_of_t, m0, T, dt=0.01, F=None):
    F = F or (lambda a, u: k_R - k_B * a)
    m, tt, integ, a_star = m0, 0.0, 0.0, k_R / k_B
    while tt < T - 1e-12:
        u0 = u_of_t(tt + dt / 2)
        f = lambda mm: F(Gf(mm, u0), u0)
        k1 = f(m); k2 = f(m + dt * k1 / 2); k3 = f(m + dt * k2 / 2); k4 = f(m + dt * k3)
        mn = m + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6
        integ += dt * ((Gf(m, u0) - a_star) + 4 * (Gf((m + mn) / 2, u0) - a_star) + (Gf(mn, u0) - a_star)) / 6
        m, tt = mn, tt + dt
    return m, Gf(m, u_of_t(T)), integ

logistic = lambda e: (lambda m, u: 1 / (1 + math.exp(u - e * m)))
hill = lambda m, u: math.exp(0.7 * m) / (math.exp(0.7 * m) + 3 * math.exp(u))
for Gf, u in [(logistic(2), 0), (logistic(2), 3), (hill, 1), (hill, 4)]:
    _, a, _ = run(0.1, 0.3, Gf, lambda t: u, 0.0, 600, 0.05)
    close(a, 1 / 3, 1e-6, "適応")
close(1 / (0.3 * 2 * (2 / 9)), 7.5, 1e-12)
# 定理9.6：パルスの積分は非線形でも 0
Gf = logistic(2)
m0 = (1.0 - math.log(3 - 1)) / 2  # u=1 で a=1/3: exp(u-2m)=2
m0 = (1 - math.log(2)) / 2
_, _, integ = run(0.1, 0.3, Gf, lambda t: 4.0 if 2 <= t < 9 else 1.0, m0, 250)
close(integ, 0, 2e-3, "積分0")
# 階段では 0 でない（線形化の値 -g_u h tau_a に近い）
h_ = 1e-3
_, _, integ = run(0.1, 0.3, Gf, lambda t: 1 + h_, m0, 150)
close(integ, -(2 / 9) * h_ * 7.5, 2e-6, "step")
# 反例9.5
_, a0, _ = run(0.1, 0.3, Gf, lambda t: 0, 0, 300, 0.05, F=lambda a, u: 0.1 * (1 + 0.1 * u) - 0.3 * a)
_, a2, _ = run(0.1, 0.3, Gf, lambda t: 2, 0, 300, 0.05, F=lambda a, u: 0.1 * (1 + 0.1 * u) - 0.3 * a)
close(a0, 1 / 3, 1e-6); close(a2, 0.4, 1e-6)
# パルスの図：本文の式と飛びの値、面積
assert "{-exp(-x)+exp(-(x-2))}" in TEX
m_ = re.search(r"axis cs:2,(-?[\d.]+)\)--\(axis cs:2,([\d.]+)", TEX)
close(float(m_[1]), -math.exp(-2), 5e-5); close(float(m_[2]), 1 - math.exp(-2), 5e-5)
area = quad(lambda x: -math.exp(-x), 0, 2)[0] + quad(lambda x: -math.exp(-x) + math.exp(-(x - 2)), 2, 60)[0]
close(area, 0, 1e-9)

# 定理9.7：平衡。乱数の有限系で差分と分散を比べる
rng = np.random.default_rng(7)
for _ in range(20):
    H = rng.normal(size=(2, 4)); A = np.arange(2)[:, None] * np.ones((1, 4))
    def pi(u):
        w = np.exp(-H - u * A); return w / w.sum()
    u0, d = 0.3, 1e-5
    pz = pi(u0).sum(0)
    Ai = lambda u: (pz * pi(u)[1] / pi(u).sum(0)).sum()
    Af = lambda u: (pi(u) * A).sum()
    dAi = (Ai(u0 + d) - Ai(u0 - d)) / (2 * d); dAf = (Af(u0 + d) - Af(u0 - d)) / (2 * d)
    P = pi(u0); close(dAf, -(Af(u0) - Af(u0)**2), 1e-7)
    q = P[1] / P.sum(0)
    close(dAi, -(P.sum(0) * q * (1 - q)).sum(), 1e-7)
    assert abs(dAi) <= abs(dAf) + 1e-9
# 反例9.8：2次元の数値積分
k, kap = 2.0, 0.7
def mean_a(u):
    w = lambda z, a: math.exp(-(k / 2 * (a - z)**2 + kap / 2 * a**2 - u * (a - z)))
    Z = dblquad(w, -12, 12, -14, 14)[0]
    return dblquad(lambda z, a: a * w(z, a), -12, 12, -14, 14)[0] / Z
close(mean_a(1.0), 0, 1e-6, "spring")
close(quad(lambda a: a * math.exp(-(k / 2 * a**2 + kap / 2 * a**2 - 1.0 * a)), -20, 20)[0] /
      quad(lambda a: math.exp(-(k / 2 * a**2 + kap / 2 * a**2 - 1.0 * a)), -20, 20)[0], 1 / (k + kap), 1e-9)

# 定理9.9：はしご。有限の打ち切りで定常分布を直接解く
def ladder(kR, kRm, kB, kBm, em, u, sw=1.0, M=200, lo=-120):
    ms = np.arange(lo, lo + M + 40)
    n = len(ms)
    G = np.zeros((2 * n, 2 * n))
    def add(i, j, r):
        G[i, j] += r; G[i, i] -= r
    rates = []
    for i, m in enumerate(ms):
        d = em * m - u
        u01, u10 = sw * min(1, math.exp(min(d, 0))), sw * min(1, math.exp(min(-d, 0)))
        add(i, n + i, u01); add(n + i, i, u10); rates.append((u01, u10))
        if i < n - 1:
            add(i, i + 1, kR); add(i + 1, i, kRm)
            add(n + i, n + i + 1, kBm); add(n + i + 1, n + i, kB)
    A_ = np.vstack([G.T, np.ones(2 * n)])
    b = np.zeros(2 * n + 1); b[-1] = 1
    P = np.linalg.lstsq(A_, b, rcond=None)[0]
    P0, P1 = P[:n], P[n:]
    J = sum(P0[i] * kR - P0[i + 1] * kRm for i in range(n - 1))
    ja = [P0[i] * rates[i][0] - P1[i] * rates[i][1] for i in range(n)]
    sig = sum(ja[i] * (em * ms[i] - u) for i in range(n))
    sig += J * math.log(kR / kRm) + sum(P1[i] * kBm - P1[i + 1] * kB for i in range(n - 1)) * math.log(kBm / kB)
    return P1.sum(), J, sig

for u, sw in [(0, 1.0), (3, 1.0), (1, 0.05), (2, 20.0)]:
    A, J, sig = ladder(1, .2, .6, .2, 2.0, u, sw)
    close(A, 2 / 3, 3e-4, f"ladder A {u} {sw}")
    close(J, 0.8 / 3, 3e-4, "ladder J")
    close(sig, J * (2 + math.log(1 * .6 / (.2 * .2))), 2e-3, "sigma=J Delta")  # 切り替えが遅いと尾が長く、打ち切りの誤差が残る
has("0.6667"); has("0.2667")
# 反例9.10（有限の段）
q = lambda m, u: 1 / (1 + math.exp(u - 4 * m))
for u, val in [(1, 0.566), (2, 0.500), (3, 0.434)]:
    A = q(1, u) / (1 + q(1, u) - q(0, u))
    close(A, val, 5e-4)
    f = 1e4  # 切り替えを速くした4状態の直接の解
    G = np.zeros((4, 4))  # (a,m): 0=(0,0) 1=(1,0) 2=(0,1) 3=(1,1)
    def add(i, j, r):
        G[i, j] += r; G[i, i] -= r
    for m, i0, i1 in [(0, 0, 1), (1, 2, 3)]:
        add(i0, i1, f * q(m, u)); add(i1, i0, f * (1 - q(m, u)))
    add(0, 2, 1.0); add(3, 1, 1.0)
    P = null_space(G.T)[:, 0]; P /= P.sum()
    close(P[1] + P[3], A, 2e-3, "4状態")

# 情報：データ処理不等式
def mi(P):
    px = P.sum(1, keepdims=True); py = P.sum(0, keepdims=True)
    m = P > 0
    return float((P[m] * np.log(P[m] / (px * py)[m])).sum())
for _ in range(50):
    px = rng.dirichlet(np.ones(3)); A = rng.dirichlet(np.ones(4), 3); B = rng.dirichlet(np.ones(3), 4)
    Pxy = px[:, None] * A
    assert mi(Pxy @ B) <= mi(Pxy) + 1e-12
# 通信路
def mix_mi(means, sds, probs):
    phi = lambda y, m, s: math.exp(-(y - m)**2 / (2 * s * s)) / (s * math.sqrt(2 * math.pi))
    def f(y):
        py = sum(p * phi(y, m, s) for m, s, p in zip(means, sds, probs))
        return sum(p * phi(y, m, s) * math.log(phi(y, m, s) / py) for m, s, p in zip(means, sds, probs) if phi(y, m, s) > 0)
    return quad(f, -25, 25, limit=200)[0] / log2
b = mix_mi([-math.sqrt(7), math.sqrt(7)], [1, 1], [.5, .5])
close(b, 0.984, 6e-4, "binary"); assert b <= 1
close(mix_mi([0, 0], [1, 2], [.5, .5]), 0.134, 6e-4, "noise depends")
# 正規入力は数値積分でも 1/2 log(1+SNR)
x = np.linspace(-8, 8, 801) * math.sqrt(7); px = np.exp(-x**2 / 14); px /= px.sum()
y = np.linspace(-30, 30, 1201); dy = y[1] - y[0]
W = np.exp(-(y[None, :] - x[:, None])**2 / 2) / math.sqrt(2 * math.pi) * dy
py = px @ W
I = float((px[:, None] * W * np.log(np.where(W > 0, W, 1) / np.where(py > 0, py, 1))).sum()) / log2
close(I, 1.5, 1e-3, "gauss 1.5bit")
close(math.log2(3) - 1.5, 0.085, 1e-3)
close(2 ** 1.5, 2.83, 0.01)
# 消失の例と演習B3
P = np.zeros((4, 5))
for i in range(4):
    P[i, i] = .25 * .75; P[i, 4] = .25 * .25
close(mi(P) / log2, 1.5, 1e-12)
h2 = lambda p: -p * math.log2(p) - (1 - p) * math.log2(1 - p)
close(h2(.1875) + .1875 * math.log2(3), 0.993, 1e-3)
assert 2 - 1.5 <= h2(.1875) + .1875 * math.log2(3)
# 小雑音の最適入力：離散化して I を直接計算し、p* が一様より良く log Z に近いことを確かめる
def mi_noise(dens, s0):
    c = np.linspace(0, 1, 1201)
    w = dens(c); w /= w.sum()
    sd = s0 * (0.5 + c)
    y = np.linspace(-.1, 1.1, 4001); dy = y[1] - y[0]
    W = np.exp(-(y[None, :] - c[:, None])**2 / (2 * sd[:, None]**2)) / (math.sqrt(2 * math.pi) * sd[:, None]) * dy
    py = w @ W
    return float((w[:, None] * W * np.log(np.where(W > 1e-300, W, 1) / np.where(py > 1e-300, py, 1))).sum())
s0 = 0.004
Ip = mi_noise(lambda c: 1 / (0.5 + c), s0); Iu = mi_noise(lambda c: np.ones_like(c), s0)
logZ = math.log(math.log(3) / (s0 * math.sqrt(2 * math.pi * math.e)))
assert Ip > Iu and abs(Ip - logZ) < 0.03, (Ip, Iu, logZ)
assert "{1/((0.5+x)*ln(3))}" in TEX
close(quad(lambda c: 1 / ((0.5 + c) * math.log(3)), 0, 1)[0], 1, 1e-12)
# 有限標本の偏り：小さい N の全列挙
def exp_plugin(N):
    tot = 0
    for c in itertools.product(range(N + 1), repeat=3):
        d = N - sum(c)
        if d < 0:
            continue
        coef = math.factorial(N) / math.prod(math.factorial(k) for k in (*c, d))
        tot += coef * 0.25**N * mi(np.array([[c[0], c[1]], [c[2], d]]) / N)
    return tot
assert exp_plugin(2) > 0 and exp_plugin(30) > 0
close(exp_plugin(60), 1 / 120, 1e-3)
close(49 / 200, 0.245, 1e-12); close(49 / 200 / log2, 0.353, 5e-4)
close(49 / (2000 * log2), 0.0353, 5e-5)

# 校正：定常の連立方程式を直接解く
def kpr(koff, m, l, kp, f, a=1.0):
    out = []
    for kf, lf in [(koff, l), (koff / f, l / f)]:
        C = a / (kf + m); Cs = m * C / (lf + kp)
        out.append((m * C, kp * Cs))
    (act_c, prod_c), (act_w, prod_w) = out
    return prod_w / prod_c, act_c / prod_c, (act_c + act_w) / prod_c
for f, e2 in [(.01, .1), (.01, .02), (.01, .0101)]:
    close(e2 * (1 - f) / (e2 - f), {0.1: 1.1, .02: 1.98, .0101: 100}[e2], 0.02)
eta, Nc, tot = kpr(1, .01, 1, .01, .01)
e1 = 1.01 / 100.01; e2 = eta / e1
close(e2, 0.010099, 1e-6); close(Nc, 101, 1e-9); close(e2 * .99 / (e2 - .01), 101, 1e-6)
close(tot, Nc * (1 + e1), 1e-9)
a1 = kpr(1, .1, 1, .05, .02); a2 = kpr(1, .001, 1, .05, .02)
assert a2[0] < a1[0] and a2[1] == a1[1] and a2[2] < a1[2]
assert "x*(1-0.01)/(x-0.01)" in TEX

# 演習
close(25**2 / 1.6, 391, 0.7); close(25 * .05 / 5, .25, 1e-12)
close(1 / (0.5 * 1.5 * .24), 5.56, 5e-3); close((2 - math.log(1.5)) / 1.5, 1.06, 5e-3)
close(0.5 * math.log2(16), 2, 1e-12); close(4 * 63 / 60, 4.2, 1e-12)
eta, Nc, tot = kpr(1, .01, 1, .05, .02)
close(Nc, 21, 1e-9); close(tot, 21.4, 0.03); close(eta, 4.24e-4, 1e-6)
close((1 + .01) / (50 + .01), .0202, 5e-5); close(1.05 / 50.05, .0210, 5e-5)
A, J, sig = ladder(2, .5, 1.5, .5, 2.0, 0.0)
close(A, .6, 1e-6); close(J, .6, 1e-6); close(sig, 2.69, 5e-3); close(2 + math.log(12), 4.485, 1e-3)
# B5
Z = quad(lambda c: 1 / (math.sqrt(2 * math.pi * math.e) * .01 * math.sqrt(c)), 1, 4)[0]
close(Z, 48.39, 0.01); close(math.log2(Z), 5.60, 5e-3)
Iu = math.log(3) - quad(lambda c: math.log(math.sqrt(2 * math.pi * math.e) * .01 * math.sqrt(c)) / 3, 1, 4)[0]
close(Iu / log2, 5.570, 1e-3)
# C2
for n, val in [(1, .5), (3, 1), (15, 2)]:
    cov = np.ones((n + 1, n + 1)); cov[1:, 1:] += np.eye(n)
    I = .5 * math.log(1 * np.linalg.det(cov[1:, 1:]) / np.linalg.det(cov)) / log2
    close(I, val, 1e-9, "C2")
# 定理9.7 大きな段：3値の反例と、2値では部分的な戻りがないこと
H0 = np.array([[0, 5], [1.5, -6], [-6, 1.5]]); av = np.array([0, .5, 1])[:, None] * np.ones((1, 2))
def pi3(u):
    w = np.exp(-H0 - u * av); return w / w.sum()
P8 = pi3(8)
close((pi3(0) * av).sum(), 0.749, 5e-4)
close((pi3(0).sum(0) * (P8 * av).sum(0) / P8.sum(0)).sum(), 0.310, 5e-4)
close((P8 * av).sum(), 0.449, 5e-4)
A2 = np.arange(2)[:, None] * np.ones((1, 4))
for _ in range(300):
    H = rng.normal(scale=4, size=(2, 4)); u = rng.uniform(0.1, 10)
    def pi2(v):
        w = np.exp(-H - v * A2); return w / w.sum()
    P = pi2(u)
    Ai = (pi2(0).sum(0) * P[1] / P.sum(0)).sum()
    assert P[1].sum() <= Ai + 1e-12 and Ai <= pi2(0)[1].sum() + 1e-12
# 有限の状態の反例：初めの応答 1/4 + (1/2) e^u/(1+e^u)、定常は 1/2
for u in [-2.0, 0.5, 3.0]:
    w = {(a, d): math.exp(u * d) for a in (0, 1) for d in (0, 1)}
    Z = sum(w.values())
    close(sum(a * p for (a, d), p in w.items()) / Z, 0.5, 1e-12)
    Ai = sum((0.25 if z else 0.5) * sum(a * p for (a, d), p in w.items() if a - d == z) /
             sum(p for (a, d), p in w.items() if a - d == z) for z in (-1, 0, 1))
    close(Ai, 0.25 + 0.5 * math.exp(u) / (1 + math.exp(u)), 1e-12)
# 命題（はしごの定常分布）：リアプノフ関数の不等式
for kR, kRm, kB, kBm, em, u in [(1, .2, .6, .2, 2.0, 0.0), (2, .5, 1.5, .5, 2.0, 3.0), (.3, .25, 5, 4.9, .5, -2.0)]:
    th = min((kR - kRm) / (8 * (kR + kRm)), (kB - kBm) / (8 * (kB + kBm)), 0.02)
    def W(a, m):
        y = m - u / em
        return math.exp(th * abs(y)) * (2 if (a == 0) == (y >= 0) else 1)
    for m in itertools.chain(range(-3000, -1000, 7), range(1000, 3000, 7)):
        d = em * m - u
        for a, up, dn in [(0, kR, kRm), (1, kBm, kB)]:
            sw = min(1, math.exp(min(d if a == 0 else -d, 0)))
            QW = up * (W(a, m + 1) - W(a, m)) + dn * (W(a, m - 1) - W(a, m)) + sw * (W(1 - a, m) - W(a, m))
            assert QW < -1e-6 * W(a, m), (a, m, QW / W(a, m))
# 反例(b)(c)
for rho in [0.5]:
    C = np.array([[1, 1 + rho], [1 + rho, 2 + 2 * rho]])
    close(0.5 * math.log(C[0, 0] * C[1, 1] / np.linalg.det(C)) / log2, 1.0, 1e-12)
assert len({round(k * 0.6 + z, 9) for k in range(4) for z in (-1, 1)}) == 8
close(np.var(np.arange(4) * 0.6), 5 * 0.36 / 4, 1e-12)
# 受容体1つの情報量
close(math.log(2) + .25 * math.log(.25) + .75 * math.log(.75), 0.131, 5e-4)
close(1 + .25 * math.log2(.25) + .75 * math.log2(.75), 0.189, 5e-4)
# 偏り：均等な8x8、N=100 の乱数平均
X = np.random.default_rng(910).multinomial(100, np.ones(64) / 64, size=200000).reshape(-1, 8, 8) / 100
pp = X.sum(2, keepdims=True) * X.sum(1, keepdims=True)
Ih = (X * np.log(np.where(X > 0, X, 1) / np.where(X > 0, pp, 1))).sum((1, 2)).mean() / log2
close(Ih, 0.425, 2e-3, "bias N=100")
print("check_ch09: OK")
sys.exit(0)
