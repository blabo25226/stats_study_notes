"""第4章の数値、有限の反例、恒等式の確認（乱数なし）。不一致なら例外で非0終了。"""
import math
from itertools import product

KB = 1.38e-23


def close(a, b, rel=1e-2):
    assert abs(a - b) <= rel * abs(b), (a, b)


def pois(k, m):
    return math.exp(-m) * m ** k / math.factorial(k)


def binom_pmf(k, n, p):
    return math.comb(n, k) * p ** k * (1 - p) ** (n - k)


# ---- 空気の小区画（例題、図4.3の表）----
kT = KB * 300
close(kT, 4.14e-21)
n = 1.0e5 / 4.14e-21
close(n, 2.42e25)
for side, mean, rel in [(100e-9, 2.42e4, 0.0064), (10e-9, 24.2, 0.20)]:
    m = n * side ** 3
    close(m, mean)
    close(1 / math.sqrt(m), rel, 2e-2)
close(n * (3e-9) ** 3, 0.652, 2e-3)
close(1 / math.sqrt(0.652), 1.24)
close(math.exp(-0.652), 0.521, 2e-3)
for k, v in enumerate([0.521, 0.340, 0.111, 0.024, 0.004, 0.0005]):
    assert abs(pois(k, 0.652) - v) < 6e-4, (k, pois(k, 0.652))
# 図4.3の右の表の値は、本文の TeX から読んで照合する
import pathlib
import re
tex = (pathlib.Path(__file__).resolve().parent.parent / "parts" / "ch04.tex").read_text(encoding="utf-8")
block = tex[tex.index("x y\n10 "):]
block = block[:block.index("};")]
rows = re.findall(r"^(\d+) (0\.\d+)$", block, re.M)
assert len(rows) == 31
for k, v in rows:
    assert abs(pois(int(k), 24.2) - float(v)) < 1e-5, (k, v)
for k, v in enumerate([0.521, 0.340, 0.111, 0.024, 0.004, 0.0005]):
    assert f"({k},{v:g})" in tex.replace("0.340", "0.34"), (k, v)

# ---- 二項分布からポアソン分布へ（全変動距離が減る）----
nVa = 3.0
tv = []
for Nt in [10, 100, 1000]:
    p = nVa / Nt
    d = sum(abs((binom_pmf(k, Nt, p) if k <= Nt else 0) - pois(k, nVa)) for k in range(60)) / 2
    tv.append(d)
assert tv[0] > tv[1] > tv[2] and tv[2] < 2e-3, tv

# ---- 窒素の化学ポテンシャル ----
lam = 1.9e-11
h = 6.626e-34
m_n2 = 28e-3 / 6.022e23
close(h / math.sqrt(2 * math.pi * m_n2 * kT), lam, 1e-2)
nl3 = n * lam ** 3
close(nl3, 1.66e-7, 5e-3)
close(math.log(nl3), -15.6, 5e-3)
kT_meV = 25.9
close(math.log(nl3) * kT_meV, -404, 5e-3)
close(kT_meV * math.log(10), 60, 1e-2)
# 回転の状態の和（回転の定数 1.99 cm^-1、対称数 2。核スピンの重みは含めない）
th_rot = 1.99 * 1.4388
z_rot = sum((2 * J + 1) * math.exp(-J * (J + 1) * th_rot / 300) for J in range(200)) / 2
close(z_rot, 50, 6e-2)
close(kT_meV * math.log(z_rot), 100, 5e-2)

# ---- 液体の水のゆらぎ ----
n_w = 998 / 0.018015 * 6.022e23
close(n_w, 3.34e28, 5e-3)
close(n_w * KB * 293.15 * 4.6e-10, 0.062, 1e-2)
# 光の波長の立方体
close(n * (0.5e-6) ** 3, 3e6, 2e-2)
close(1 / math.sqrt(n * (0.5e-6) ** 3), 6e-4, 5e-2)

# ---- 反例 4.3：小さい熱浴 ----
nu = [1, 2, 1]
WR = [math.comb(2, 2 - N) for N in range(3)]
w = [a * b for a, b in zip(nu, WR)]
assert w == [1, 4, 1]
assert w[1] ** 2 / (w[0] * w[2]) == 16
assert (nu[1]) ** 2 / (nu[0] * nu[2]) == 4

# ---- 格子の熱浴の極限 (4.3) ----
L, c = 10 ** 7, 0.3
Nt = int(c * L)
for N in [1, 3, 6]:
    r = 1.0
    for j in range(N):
        r *= (Nt - j) / (L - Nt + N - j)
    direct = math.exp(math.lgamma(L + 1) - math.lgamma(Nt - N + 1) - math.lgamma(L - Nt + N + 1)
                      - (math.lgamma(L + 1) - math.lgamma(Nt + 1) - math.lgamma(L - Nt + 1)))
    close(r, direct, 1e-6)
    close(r, (c / (1 - c)) ** N, 1e-5)

# 格子と振動子の熱浴：比の収束、(H2) の delta -> 0、(H4) の D0=0 の評価
def lnC(a, b_):
    return math.lgamma(a + 1) - math.lgamma(b_ + 1) - math.lgamma(a - b_ + 1)


def s_bath(r, x):
    return (1 + r) * math.log(1 + r) - r * math.log(r) - x * math.log(x) - (1 - x) * math.log(1 - x)


rho = 0.7
for n0, N in [(0, 2), (3, 1), (5, 4)]:
    errs, dels = [], []
    for L in [10 ** 2, 10 ** 3, 10 ** 4]:
        q, Nt = round(rho * L), round(c * L)
        lr = (lnC(q - n0 + L - 1, q - n0) - lnC(q + L - 1, q) + lnC(L, Nt - N) - lnC(L, Nt))
        errs.append(abs(lr - n0 * math.log(rho / (1 + rho)) - N * math.log(c / (1 - c))))
        dels.append(abs(lr - L * (s_bath((q - n0) / L, (Nt - N) / L) - s_bath(q / L, Nt / L))))
    assert errs[0] > errs[1] > errs[2] and errs[2] < 1e-2, errs
    assert dels[0] > dels[1] > dels[2] and dels[2] < 1e-2, dels
for L, q, Nt in [(20, 15, 6), (20, 5, 17), (7, 3, 3)]:
    for n0, N in product(range(q + 1), range(Nt + 1)):
        r = (math.comb(q - n0 + L - 1, q - n0) * math.comb(L, Nt - N)
             / (math.comb(q + L - 1, q) * math.comb(L, Nt)))
        assert r <= (q / (q + L - 1)) ** n0 * (Nt / (L - Nt)) ** N * (1 + 1e-12), (L, n0, N)

# ---- 定理4.7：理想気体で max{beta mu n + psi(n)} = zeta/lambda^3、有限 V の log Xi ----
z = 2.5   # zeta/lambda^3
psi = lambda x: x - x * math.log(x) if x > 0 else 0.0
grid = [i * 1e-4 for i in range(0, 200001)]
close(max(x * math.log(z) + psi(x) for x in grid), z, 1e-6)
V = 400.0
K = 10.0  # K > e*z
logterms = [N * math.log(V * z) - math.lgamma(N + 1) for N in range(0, int(3 * K * V))]
big = max(logterms)
logXi = big + math.log(sum(math.exp(t - big) for t in logterms))
close(logXi / V, z, 1e-9)
assert sum(math.exp(t) for t in logterms[int(K * V) + 1:] if t > -700) <= 1

# ---- 反例 4.8：どんなに離れていても引き合う格子気体 ----
prev = 0
for V_ in [10, 100, 1000]:
    bJ, zeta = 0.1, 0.3
    lt = [lnC(V_, N) + bJ * N * (N - 1) / 2 + N * math.log(zeta) for N in range(V_ + 1)]
    big = max(lt)
    val = (big + math.log(sum(math.exp(x - big) for x in lt))) / V_
    assert val >= math.log(zeta) + bJ * (V_ - 1) / 2 - 1e-9 and val > 5 * prev
    prev = val

# ---- 例 4.9：表面の項 ----
zg, lg, sig = 1.7, math.log(1 + 0.8), 0.5
omega = lambda v: -(v * zg + sig * v ** (2 / 3) * lg)  # Omega_c / kT
v0, d = 50.0, 1e-4
p_mech = -(omega(v0 + d) - omega(v0 - d)) / (2 * d)
close(p_mech, zg + (2 / 3) * sig * v0 ** (-1 / 3) * lg, 1e-7)
assert abs(p_mech - (-omega(v0) / v0)) > 1e-2
# 例 4.9 は定理4.7の (H2) をみたす：気体だけの Z_N との比の上下の評価と、差の減少（lambda=1）
K_, w_b, prev = 3.0, 2.0, 9e9
for V_ in [27, 216, 1728]:
    Ms_ = round(0.5 * V_ ** (2 / 3))
    worst = 0.0
    for N in range(0, int(K_ * V_) + 1, max(1, V_ // 27)):
        # Z_N / Z_N^gas = sum_k C(Ms,k) w^k N!/(N-k)! / V^k
        term, tot = 1.0, 1.0
        for k in range(1, min(N, Ms_) + 1):
            term *= (Ms_ - k + 1) / k * w_b * (N - k + 1) / V_
            tot += term
        assert 1 <= tot <= (1 + K_ * w_b) ** Ms_ * (1 + 1e-9)
        worst = max(worst, math.log(tot) / V_)
    assert worst < prev
    prev = worst

# ---- 定理4.6：分散は mu 微分（数値微分）----
def moments(beta, gamma):
    # 3つの部位、引き合いのある小さい系
    Z = m1 = m2 = e1 = e2 = en = 0.0
    for s in product([0, 1], repeat=3):
        N = sum(s)
        E = -0.7 * N - 0.4 * (s[0] * s[1] + s[1] * s[2])
        wt = math.exp(-beta * E + gamma * N)
        Z += wt
        m1 += N * wt
        m2 += N * N * wt
        e1 += E * wt
        e2 += E * E * wt
        en += E * N * wt
    return (math.log(Z), m1 / Z, m2 / Z - (m1 / Z) ** 2, e1 / Z, e2 / Z - (e1 / Z) ** 2,
            en / Z - m1 * e1 / Z ** 2)


b, g, d = 1.3, -0.9, 1e-5
_, N0, VN, U0, VE, CEN = moments(b, g)
close((moments(b, g + d)[0] - moments(b, g - d)[0]) / (2 * d), N0, 1e-7)
close((moments(b, g + d)[1] - moments(b, g - d)[1]) / (2 * d), VN, 1e-7)
close(-(moments(b + d, g)[0] - moments(b - d, g)[0]) / (2 * d), U0, 1e-7)
# 演習 C1：Var E = -(dU/dbeta)_Nbar + Cov^2/Var N
gamma_slope = CEN / VN
dU = (moments(b + d, g + gamma_slope * d)[3] - moments(b - d, g - gamma_slope * d)[3]) / (2 * d)
close(VE, -dU + CEN ** 2 / VN, 1e-6)
close(3 / 2 + (3 / 2) ** 2, 15 / 4, 1e-12)
close(1.5 + 1.5 ** 2, 15 / 4, 1e-12)

# ---- 定理4.13 の検算（理想気体）と反例 4.14 ----
Vn_g, Ms, th = 40.0, 10.0, 0.6
lhs = Vn_g + Ms * th * (1 - th)
rhs = (Vn_g + Ms * th) ** 2 / Vn_g
close(rhs, Vn_g + 2 * Ms * th + (Ms * th) ** 2 / Vn_g, 1e-12)
assert abs(lhs - rhs) > 1

# 全か無か
M, t = 1000, 0.5
close(math.sqrt(M ** 2 * t * (1 - t)) / (M * t), 1.0, 1e-12)

# ---- T-p 集団（数値積分）----
def integ(f, a, b_, m=200000):
    step = (b_ - a) / m
    return sum(f(a + (i + 0.5) * step) for i in range(m)) * step


N, bp = 4, 2.0
for shift, shape in [(0, N + 1), (-1, N)]:
    f = lambda v: v ** (N + shift) * math.exp(-bp * v)
    I0 = integ(f, 0, 30)
    I1 = integ(lambda v: v * f(v), 0, 30)
    I2 = integ(lambda v: v * v * f(v), 0, 30)
    close(I1 / I0, shape / bp, 1e-6)
    close(I2 / I0 - (I1 / I0) ** 2, shape / bp ** 2, 1e-5)
    close(I0 / math.factorial(N), 1 / bp ** (N + 1) if shift == 0 else 1 / (N * bp ** N), 1e-6)
close(4.14e-21 / 1e5, 4.14e-26, 1e-12)
# 図4.4：共存する圧力（換算したファンデルワールスの式、T=0.9）と面積の条件
vdw = lambda v: 8 * 0.9 / (3 * v - 1) - 3 / v ** 2
assert "(0.6034,0.647)(2.3488,0.647)" in tex
close(vdw(0.6034), 0.647, 1e-3)
close(vdw(2.3488), 0.647, 1e-4)
assert abs(integ(lambda v: vdw(v) - 0.647, 0.6034, 2.3488)) < 1e-3

# 全部を母数にした和：r = p_mu/p < 1 で幾何分布
r = 0.9
probs = [(1 - r) * r ** k for k in range(2000)]
mean = sum(k * p for k, p in enumerate(probs))
var = sum(k * k * p for k, p in enumerate(probs)) - mean ** 2
close(mean, r / (1 - r), 1e-9)
close(var, r / (1 - r) ** 2, 1e-9)
assert var >= mean ** 2

# ---- ラングミュアと例題、反例 4.20 ----
close(math.log(1e8), 18.4, 2e-3)
for cc, t in [(10, 0.5), (30, 0.75), (90, 0.9), (10 / 9, 0.1)]:
    close(cc / (cc + 10), t, 1e-12)
theta = (110 - math.sqrt(110 ** 2 - 4 * 50 * 50)) / 100
close(theta, 0.64, 1e-2)
cL = 50 * (1 - theta)
close(cL / (10 + cL), theta, 1e-12)
close(50 / 60, 0.83, 1e-2)

# ---- 有限の箱（4.8節）と演習 C2 ----
def finite(M, L, Nt, w):
    ks = range(min(M, Nt) + 1)
    p = [math.comb(M, k) * math.comb(L, Nt - k) * w ** k for k in ks]
    s = sum(p)
    return [x / s for x in p]


for L, Nt, mean, var in [(10000, 1000, 24.66, 12.33), (100, 10, 7.97, 1.54)]:
    p = finite(50, L, Nt, 9)
    m = sum(k * x for k, x in enumerate(p))
    v = sum(k * k * x for k, x in enumerate(p)) - m * m
    close(m, mean, 1e-3)
    close(v, var, 3e-3)
    lhs = sum(k * (L - Nt + k) * x for k, x in enumerate(p))
    rhs = 9 * sum((50 - k) * (Nt - k) * x for k, x in enumerate(p))
    close(lhs, rhs, 1e-10)
close(7.97 / 50, 0.16, 1e-2)
# 連鎖の遷移率が厳密な分布と詳細釣り合いをみたす
L, Nt, M = 100, 10, 50
p = finite(M, L, Nt, 9)
for k in range(len(p) - 1):
    up = (1 - k / M) * (Nt - k) / L
    down = ((k + 1) / M) * (1 - (Nt - k - 1) / L) / 9
    close(p[k] * up, p[k + 1] * down, 1e-10)
# 演習 C2(4)
p = finite(1, 9, 1, 9)
close(p[1], 0.5, 1e-12)
root = (26 - math.sqrt(388)) / 16
close(root * (9 - 1 + root), 9 * (1 - root) ** 2, 1e-12)
close(root, 0.39, 2e-2)
# 演習 C2(4)：大小と、ずれが (w-1)Var(k) であること
for L, w in product([2, 9, 50], [0.2, 0.9, 1.0, 1.5, 9.0]):
    f = lambda th: th * (L - 1 + th) - w * (1 - th) ** 2
    ex = w / (L + w)
    assert abs(f(ex) - w * L * (w - 1) / (L + w) ** 2) < 1e-12
    lo_, hi_ = 0.0, 1.0
    for _ in range(80):
        mid = (lo_ + hi_) / 2
        lo_, hi_ = (mid, hi_) if f(mid) < 0 else (lo_, mid)
    if w == 1:
        close(lo_, ex, 1e-9)
    else:
        assert (lo_ < ex) == (w > 1)
for M, L, Nt, w in [(5, 12, 7, 3.0), (4, 3, 3, 0.4), (1, 9, 1, 9.0), (6, 6, 6, 1.0)]:
    p = finite(M, L, Nt, w)
    m = sum(k * x for k, x in enumerate(p))
    v = sum(k * k * x for k, x in enumerate(p)) - m * m
    assert abs(m * (L - Nt + m) - w * (M - m) * (Nt - m) - (w - 1) * v) < 1e-10

# ---- 演習 C3：区画に1個までの気体 ----
hh = lambda x: 0.0 if x in (0, 1) else -x * math.log(x) - (1 - x) * math.log(1 - x)
for L in [1, 2, 7, 40]:
    for N in range(L + 1):
        up_ = math.exp(L * hh(N / L))
        assert up_ / (L + 1) <= math.comb(L, N) * (1 + 1e-12) and math.comb(L, N) <= up_ * (1 + 1e-12)
for zeta in [0.01, 0.8, 30.0]:
    y = zeta / (1 + zeta)
    obj = lambda x: x * math.log(zeta) + hh(x)
    close(obj(y), math.log(1 + zeta), 1e-12)
    assert all(obj(i / 1000) <= obj(y) + 1e-12 for i in range(1001))
    pv = lambda x: -math.log(1 - x)      # p v0 / kT
    close(pv(y), math.log(1 + zeta), 1e-12)
    slope = (pv(y * (1 + 1e-6)) - pv(y * (1 - 1e-6))) / (2e-6 * y)
    close(1 / (y * slope), (1 - y) / y, 1e-4)

# ---- 演習 A ----
close(2 * 1.5 / (1 + 2 * 1.5), 0.75, 1e-12)
close(math.sqrt(100 * 3 / 16), 4.3, 1e-2)
na = 2.0e5 / 4.14e-21
close(na, 4.83e25, 2e-3)
close(na * (20e-9) ** 3, 386, 3e-3)
close(math.sqrt(386), 19.6, 3e-3)
close(na * 1e-26, 0.483, 2e-3)
close(math.exp(-0.483), 0.617, 2e-3)
close(0.51 - 7 * 2.30, -15.59, 1e-9)
close(-15.59 * 25.9e-3, -0.404, 1e-3)
close(1 / 5, 0.2, 1e-12)
close(76 / 80, 0.95, 1e-12)

# ---- 演習 B1：ヒル係数 ----
def hill_parts(x1, x2, al):
    w = [1, x1 + x2, al * x1 * x2]
    Z = sum(w)
    m = (w[1] + 2 * w[2]) / Z
    v = (w[1] + 4 * w[2]) / Z - m * m
    return m / 2, v


for al in [0.1, 1.0, 5.0, 100.0]:
    x = al ** -0.5
    th, v = hill_parts(x, x, al)
    close(th, 0.5, 1e-12)
    close(v / (2 * th * (1 - th)), 2 * math.sqrt(al) / (1 + math.sqrt(al)), 1e-12)
    d = 1e-5
    lo = lambda y: math.log(hill_parts(math.exp(y), 3 * math.exp(y), al)[0] /
                            (1 - hill_parts(math.exp(y), 3 * math.exp(y), al)[0]))
    th, v = hill_parts(0.7, 2.1, al)
    close((lo(math.log(0.7) + d) - lo(math.log(0.7) - d)) / (2 * d), v / (2 * th * (1 - th)), 1e-6)
for x1, r in product([0.01, 0.3, 1, 5, 40], [0.01, 0.5, 1, 7, 100]):
    th, v = hill_parts(x1, r * x1, 1.0)
    assert v / (2 * th * (1 - th)) <= 1 + 1e-12
    if r != 1:
        assert v / (2 * th * (1 - th)) < 1 - 1e-6

# ---- 演習 B3：層の分布（二項分布＝ポアソンの条件付け）----
m1, m2, tot = 1.3, 2.2, 6
for k in range(tot + 1):
    cond = pois(k, m1) * pois(tot - k, m2) / pois(tot, m1 + m2)
    close(cond, binom_pmf(k, tot, m1 / (m1 + m2)), 1e-10)

# ---- 演習 D1：同じ曲線を与える族 ----
a1, a2 = 2.0, 4.0
curve = lambda c, K1, K2, al: ((c / K1 + c / K2 + 2 * al * c * c / (K1 * K2)) /
                               (2 * (1 + c / K1 + c / K2 + al * c * c / (K1 * K2))))
for t in [0.1, 0.5, 0.8]:
    K1, K2, al = 1 / (a1 * t), 1 / (a1 * (1 - t)), a2 / (a1 ** 2 * t * (1 - t))
    for c in [0.05, 0.4, 3.0]:
        close(curve(c, K1, K2, al), (a1 * c + 2 * a2 * c * c) / (2 * (1 + a1 * c + a2 * c * c)), 1e-12)

# Var(k) - 2 theta (1-theta) = c^2 (4a2-a1^2) / (2 Z^2)
for x1, x2, al in product([0.1, 1.0, 6.0], [0.3, 2.0], [0.2, 1.0, 1.3, 20.0]):
    th, v = hill_parts(x1, x2, al)
    A1, A2 = x1 + x2, al * x1 * x2
    assert abs(v - 2 * th * (1 - th) - (4 * A2 - A1 ** 2) / (2 * (1 + A1 + A2) ** 2)) < 1e-12

print("check_ch04: all passed")
