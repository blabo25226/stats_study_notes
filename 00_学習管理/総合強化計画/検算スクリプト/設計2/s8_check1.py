# -*- coding: utf-8 -*-
"""設計書 S8（SPDE）の検算 1: 乱数を使わない計算。

規約: du = u_xx dt + dW、(0,pi)、Dirichlet条件、e_k = sqrt(2/pi) sin kx、lambda_k = k^2。
各項目は assert で判定し、不一致なら非0で終了する。
"""
import sys
import numpy as np
from scipy import integrate, optimize, special, stats
from scipy.linalg import solve_continuous_lyapunov

pi = np.pi


def ok(name, got, want, rtol):
    rel = abs(got - want) / abs(want)
    print(f"  {name}: 計算 {got:.6g} / 理論 {want:.6g} (相対差 {rel:.1e})")
    assert rel <= rtol, name


print("numpy", np.__version__)

# ---------------------------------------------------------------- 1. 時間スキーム
print("[1] 定常モードでの強誤差・分散欠損の定数（モード和と積分）")


def mse(z, lam, m, g):
    """定常状態での E|x-y|^2。x: 厳密なOU、y: y'=m y+g dB、同じBrown運動。"""
    vx = 1 / (2 * lam)
    vy = g ** 2 * (z / lam) / (1 - m ** 2)
    c = g * (-np.expm1(-z)) / lam / (1 - m * np.exp(-z))
    return vx + vy - 2 * c


schemes = {
    "陰的Euler": lambda z: (1 / (1 + z), 1 / (1 + z)),
    "Crank-Nicolson": lambda z: ((1 - z / 2) / (1 + z / 2), 1 / (1 + z / 2)),
    "半群Euler(素朴)": lambda z: (np.exp(-z), np.exp(-z)),
}
k = np.arange(1, 2_000_001, dtype=float)
const = {}
for nm, f in schemes.items():
    r = []
    for dt in (1e-3, 1e-4, 1e-5):
        z = k ** 2 * dt
        m, g = f(z)
        r.append(np.sum(mse(z, k ** 2, m, g)) / np.sqrt(dt))
    print(f"  {nm}: MSE/sqrt(dt) = {r[0]:.4f}, {r[1]:.4f}, {r[2]:.4f}")
    assert abs(r[2] / r[1] - 1) < 0.02
    const[nm] = r[2]
dt = 1e-6
z = k ** 2 * dt
ok("陰的Euler 分散欠損/sqrt(dt)", np.sum(1 / (2 * k ** 2) - 1 / (k ** 2 * (2 + z))) / np.sqrt(dt),
   pi / (4 * np.sqrt(2)), 2e-3)
d_naive = np.sum(1 / (2 * k ** 2) - dt / np.expm1(np.minimum(2 * z, 700))) / np.sqrt(dt)
th = integrate.quad(
    lambda s: 1 / (2 * s * s) - 1 / np.expm1(2 * s * s), 1e-4, 18)[0] + 1 / 36 + 0.5e-4
ok("半群Euler 分散欠損/sqrt(dt)", d_naive, th, 3e-3)

# ---------------------------------------------------------------- 2. 陽的差分
print("[2] 陽的差分（dt=0.2dx^2）の中点の定常分散。極限 pi/8 =", round(pi / 8, 6))
good, bad = [], []
for M in (16, 32, 64, 128):
    dx = pi / M
    dt = 0.2 * dx ** 2
    j = np.arange(1, M)
    mu = 4 / dx ** 2 * np.sin(j * dx / 2) ** 2
    e2 = (2 / M) * np.sin(j * pi / 2) ** 2
    v = np.sum(e2 / (dx * mu * (2 - mu * dt)))
    good.append(v)
    bad.append(v * dx)
print("  係数 sqrt(dt/dx):", np.round(good, 5))
print("  誤った sqrt(dt) :", np.round(bad, 5))
assert abs(good[-1] - pi / 8) < 0.002 and bad[-1] < 0.03

# ---------------------------------------------------------------- 3. d=2,3 の点分散
print("[3] 質量項1、一辺2piのトーラス格子での定常点分散 C_h")


def lap_eigs(n, d):
    h = 2 * pi / n
    a = 4 / h ** 2 * np.sin(np.arange(n) * h / 2) ** 2
    s = a
    for _ in range(d - 1):
        s = np.add.outer(s, a)
    return s, h


c2 = []
for n in (128, 256, 512, 1024):
    s, h = lap_eigs(n, 2)
    c2.append(np.sum(1 / (2 * (1 + s))) / (2 * pi) ** 2)
print("  d=2:", np.round(c2, 5))
ok("d=2 格子を半分にしたときの増分", c2[3] - c2[2], np.log(2) / (4 * pi), 1e-3)
c3 = []
for n in (32, 64, 128):
    s, h = lap_eigs(n, 3)
    c3.append(np.sum(1 / (2 * (1 + s))) / (2 * pi) ** 3)
h = 2 * pi / 128
print("  d=3:", np.round(c3, 5))
ok("d=3 増分", c3[2] - c3[1], 0.2527310 / 2 * (1 / h - 1 / (2 * h)), 1e-2)

# ---------------------------------------------------------------- 4. Wick3乗の分散
print("[4] 固定時刻のWick3乗: 6∫C(x)^3dx （d=2は収束、d=3は対数発散）")
for d, ns in ((2, (128, 256, 512, 1024)), (3, (32, 64, 128, 192))):
    val = []
    for n in ns:
        s, h = lap_eigs(n, d)
        C = np.real(np.fft.ifftn(1 / (2 * (1 + s)))) * n ** d / (2 * pi) ** d
        val.append(6 * np.sum(C ** 3) * h ** d)
    print(f"  d={d}:", np.round(val, 6), "増分", np.round(np.diff(val), 6))
    if d == 2:
        assert abs(val[3] - val[2]) < 0.002 * val[3]
    else:
        ok("d=3 の64→128の増分", val[2] - val[1], 6 * np.log(2) / (128 * pi ** 2), 0.05)

# ---------------------------------------------------------------- 5. 波動方程式
print("[5] 確率波動方程式 d=1: 境界の影響が届く前は Var u(t,x)=t^2/4")
kk = np.arange(1, 2_000_001, 2, dtype=float)
for t in (0.5, 1.0, 1.5):
    v = 2 / pi * np.sum(t / (2 * kk ** 2) - np.sin(2 * kk * t) / (4 * kk ** 3))
    ok(f"t={t}", v, t * t / 4, 1e-5)

# ---------------------------------------------------------------- 6. 乗法的ノイズの2次モーメント
print("[6] dZ=Z_xx dt+kappa Z dW（全直線、Z0=1、Itô）: E Z^2=2 exp(kappa^4 t/8) Phi(kappa^2 sqrt(t)/2)")
kap, T = 1.5, 1.0
exact = 2 * np.exp(kap ** 4 * T / 8) * stats.norm.cdf(kap ** 2 * np.sqrt(T) / 2)
Ls = 24.0
res = []
for n in (240, 480, 960):
    dx = Ls / n
    nt = int(np.ceil(T / (0.2 * dx ** 2)))
    dt = T / nt
    A = np.zeros(n)
    A[0] = 1 - 2 * dt / dx ** 2
    A[1] = A[-1] = dt / dx ** 2
    F = np.fft.rfft(A).real ** 2          # 2点関数は相対座標の関数。A⊗A が作用
    c = np.ones(n)
    for _ in range(nt):
        c0 = c[0]
        c = np.fft.irfft(np.fft.rfft(c) * F, n)
        c[0] += kap ** 2 * dt / dx * c0
    res.append(c[0])
rich = 2 * res[2] - res[1]
print("  dx=0.1,0.05,0.025:", np.round(res, 4), "外挿", round(rich, 4), "厳密", round(exact, 4))
assert abs(rich - exact) / exact < 5e-3
p = kap ** 4 / 8
lap = kap ** 2 * integrate.quad(lambda s: 2 * np.exp(-p * s * s) / np.sqrt(8 * pi), 0, np.inf)[0]
ok("指数増大率の方程式 kappa^2∫e^{-ps}(8 pi s)^{-1/2}ds=1", lap, 1.0, 1e-8)

# ---------------------------------------------------------------- 7. RDME
print("[7] RDME: 一様初期値からの平均反応時間 = L^d/k + sum_{j≠0} 1/mu_j")


def rdme_direct(n, d, D, kr):
    h = 1.0 / n
    N = n ** d
    P = np.zeros((n, n))
    for i in range(n):
        P[i, (i + 1) % n] += 1
        P[i, (i - 1) % n] += 1
        P[i, i] -= 2
    G = np.zeros((N, N))
    for a in range(d):
        mats = [np.eye(n)] * d
        mats[a] = P
        t = mats[0]
        for q in mats[1:]:
            t = np.kron(t, q)
        G += t
    G *= D / h ** 2
    G[0, 0] -= kr / h ** d
    return np.linalg.solve(G, -np.ones(N)).mean()


def rdme_formula(n, d, D, kr):
    h = 1.0 / n
    a = 4 * D / h ** 2 * np.sin(np.arange(n) * pi / n) ** 2
    s = a
    for _ in range(d - 1):
        s = np.add.outer(s, a)
    s = s.ravel()[1:]
    return 1 / kr + np.sum(1 / s)


for n, d in ((40, 1), (24, 2), (9, 3)):
    ok(f"d={d}, n={n} 直接解と公式", rdme_formula(n, d, 0.1, 1.0), rdme_direct(n, d, 0.1, 1.0), 1e-8)
D = 0.1
for d, ns in ((1, (64, 128, 256)), (2, (64, 128, 256)), (3, (32, 64, 128))):
    print(f"  d={d}:", [round(rdme_formula(n, d, D, 1.0), 4) for n in ns])
ok("d=1 の極限 1/k+L^2/(12D)", rdme_formula(4096, 1, D, 1.0), 1 + 1 / (12 * D), 1e-4)
ok("d=2 の増分 log2/(2 pi D)", rdme_formula(512, 2, D, 1.0) - rdme_formula(256, 2, D, 1.0),
   np.log(2) / (2 * pi * D), 1e-3)
ok("d=3 の増分", rdme_formula(128, 3, D, 1.0) - rdme_formula(64, 3, D, 1.0), 0.2527310 * 64 / D, 1e-2)

# ---------------------------------------------------------------- 8. 遷移状態のエネルギー
print("[8] Allen-Cahn（Neumann条件、(0,L)）の活性化エネルギー dE(L)。L<=pi では L/4")
W = lambda u: (1 - u * u) ** 2 / 4


def LE(a):
    # u=a sin(th)。W(u)-W(a)=(a^2-u^2)(2-a^2-u^2)/4
    f = lambda th: 1 / np.sqrt((2 - a * a - (a * np.sin(th)) ** 2) / 2)
    L = 2 * integrate.quad(f, 0, pi / 2, limit=400)[0]
    E = 2 * integrate.quad(lambda th: (2 * W(a * np.sin(th)) - W(a)) * f(th), 0, pi / 2, limit=400)[0]
    return L, E


ok("a→0 で L→pi", LE(1e-4)[0], pi, 1e-6)
for L in (4.0, 6.0, 10.0):
    a = optimize.brentq(lambda a: LE(a)[0] - L, 1e-3, 1 - 1e-7)
    E = LE(a)[1]
    print(f"  L={L}: 振幅 {a:.5f}  dE={E:.5f}  L/4={L/4}")
    assert E < L / 4
ok("L→大 でキンクのエネルギー 2sqrt2/3", E, 2 * np.sqrt(2) / 3, 2e-3)
K = np.arange(1, 400001, dtype=float)
L = 2.0
ok("前因子の無限積 (L=2)", np.exp(np.sum(np.log(((K * pi / L) ** 2 - 1) / ((K * pi / L) ** 2 + 2)))),
   np.sqrt(2) * np.sin(L) / np.sinh(np.sqrt(2) * L), 1e-5)

# ---------------------------------------------------------------- 9. 爆発時間の上界
print("[9] dz=(z^2-z)dt+c dB, c^2=pi/8, z0=0 の平均爆発時間")
c = np.sqrt(pi / 8)
# E T=∫_0^∞ s'(y)∫_{-∞}^y (2/c^2)/s'(z) dz dy、log s'(y)=-(2/c^2)(y^3/3-y^2/2)
g = lambda y: 2 / c ** 2 * (y ** 3 / 3 - y ** 2 / 2)
r = np.concatenate([[0], np.geomspace(1e-7, 40, 40001)])   # 端の鋭いピークを拾うため対数格子
inner = lambda y: integrate.simpson(np.exp(g(y - r) - g(y)), x=r)
ET = 2 / c ** 2 * integrate.quad(inner, 0, 60, limit=400, points=[1, 3, 10])[0]
ET += 1 / 60  # y>60 では内側の積分 ≈ c^2/(2(y^2-y))
print(f"  E T = {ET:.4f}")
# 別法: w=T' の1階方程式 w'=-(2/c^2)(1+(z^2-z)w) を左端の漸近値から積分する
rhs = lambda y, w: [-2 / c ** 2 * (1 + (y * y - y) * w[0]), w[0]]
opt = dict(method="Radau", rtol=1e-9, atol=1e-12)
w0 = integrate.solve_ivp(rhs, (-15, 0), [-1 / 240, 0], **opt).y[0, -1]
ok("常微分方程式による別法", -integrate.solve_ivp(rhs, (0, 60), [w0, 0], **opt).y[1, -1] + 1 / 60, ET, 1e-3)

# ---------------------------------------------------------------- 10. 空間的な線形ノイズ近似
print("[10] 一定サイズbのバースト生成+一次分解+拡散の格子共分散（線形なので厳密）")
n, h, Dc, de, kb, b = 32, 0.25, 0.5, 1.0, 3.0, 5.0   # kb: 単位長さあたりの生成頻度
cbar = kb * b / de
I = np.eye(n)
Pm = np.roll(I, 1, 0) + np.roll(I, -1, 0) - 2 * I
J = Dc / h ** 2 * Pm - de * I
nb = cbar * h
B_hop = -2 * Dc / h ** 2 * nb * Pm
B_rxn = (kb * h * b * b + de * nb) * I
q = np.arange(n)
mu = 4 / h ** 2 * np.sin(pi * q / n) ** 2


def Sk(B):
    C = solve_continuous_lyapunov(J, -B)
    return np.real(np.fft.fft(C[0])) / h


S = Sk(B_hop + B_rxn)
th = cbar * (1 + (b - 1) / 2 * de / (Dc * mu + de))
print("  最大相対差", np.max(np.abs(S / th - 1)))
assert np.max(np.abs(S / th - 1)) < 1e-10
S1 = Sk(-2 * Dc / h ** 2 * nb * Pm + 2 * de * nb * I)
assert np.max(np.abs(S1 / cbar - 1)) < 1e-10
S2 = Sk(2 * de * nb * I)
print("  b=1: 拡散ノイズあり S/c=1（一様）、なしだと最高波数で S/c=", round(S2[n // 2] / cbar, 4))
assert np.max(np.abs(S2 / (cbar * de / (Dc * mu + de)) - 1)) < 1e-10

# ---------------------------------------------------------------- 11. その他
print("[11] 因数分解法の定数、Fisher情報量")
al = 0.2
ok("∫(1-r)^{a-1}r^{-a}dr=pi/sin(pi a)", special.beta(al, 1 - al), pi / np.sin(pi * al), 1e-12)
ok("反応率のFisher情報量/T の極限 pi^2/12", np.sum(1 / (2 * k ** 2)), pi ** 2 / 12, 1e-6)
N = 400
ok("拡散係数のFisher情報量 T N^3/(6 theta)", 0.5 * np.sum(np.arange(1, N + 1.0) ** 2), N ** 3 / 6, 5e-3)
print("[12] 有色ノイズ q_k=lam_k^{-g}（d=1）での陰的Eulerの強次数 (1/2+g)/2")
for gam in (0.0, 0.5, 1.0):
    e2 = []
    for dt in (1e-4, 1e-5):
        z = k ** 2 * dt
        e2.append(np.sum(k ** (-2 * gam) * mse(z, k ** 2, 1 / (1 + z), 1 / (1 + z))))
    ok(f"gamma={gam}", 0.5 * np.log10(e2[0] / e2[1]), (0.5 + gam) / 2, 0.02)
print("[13] KPZの傾きの分散とItô項: (lam/2)*D/(2nu) = (2nu/lam)*(1/2)*(lam^2 D/(4nu^2))")
nu_, la, DD = 0.7, 1.3, 0.4
ok("delta(0)の係数", la / 2 * DD / (2 * nu_), (2 * nu_ / la) * 0.5 * la ** 2 * DD / (4 * nu_ ** 2), 1e-12)
print("すべて合格")
sys.exit(0)
