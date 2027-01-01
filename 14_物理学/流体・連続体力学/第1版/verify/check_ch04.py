"""第4章の式・反例・数値の検算。不一致なら AssertionError で非0終了。乱数は固定シード。"""
import math

import numpy as np
import sympy as sp

x, y, z, t, X = sp.symbols("x y z t X", real=True)
nu, rho, mu, lam, a, b, rp = sp.symbols("nu rho mu lam a b rhop", positive=True)
V3 = (x, y, z)


def grad(f):
    return [sp.diff(f, v) for v in V3]


def div(v):
    return sum(sp.diff(v[i], V3[i]) for i in range(3))


def lap(f):
    return sum(sp.diff(f, v, 2) for v in V3)


def zero(e):
    return sp.simplify(e) == 0


# (1) div sigma の恒等式：非圧縮でない具体場と、粘性率が一様でない場合
u = [sp.sin(x * y) + z**2, sp.exp(z) * x, y**3 * sp.cos(x)]
p = x * y * z
delta = sp.eye(3)
sig = [[-p * delta[i, j] + mu * (sp.diff(u[i], V3[j]) + sp.diff(u[j], V3[i])) + lam * div(u) * delta[i, j]
        for j in range(3)] for i in range(3)]
for i in range(3):
    lhs = sum(sp.diff(sig[i][j], V3[j]) for j in range(3))
    assert zero(lhs - (-grad(p)[i] + mu * lap(u[i]) + (lam + mu) * grad(div(u))[i]))
# 反例 mu が一様でない
s = [y, 0, 0]
m = 1 + y
E = [[(sp.diff(s[i], V3[j]) + sp.diff(s[j], V3[i])) / 2 for j in range(3)] for i in range(3)]
assert [sum(sp.diff(2 * m * E[i][j], V3[j]) for j in range(3)) for i in range(3)] == [1, 0, 0]
assert [m * lap(c) for c in s] == [0, 0, 0]

# (2) 圧力：周期箱の乱数の非圧縮場から、運動方程式の勾配部分として p を取り出し、式と比べる
rng = np.random.default_rng(4)
N = 32
k = np.fft.fftfreq(N, 1 / N)
KX, KY, KZ = np.meshgrid(k, k, k, indexing="ij")
K = [KX, KY, KZ]
K2 = KX**2 + KY**2 + KZ**2
K2i = np.where(K2 == 0, 1, K2)
mask = (np.abs(KX) <= 4) & (np.abs(KY) <= 4) & (np.abs(KZ) <= 4)


def f_(g):
    return np.fft.fftn(g)


def b_(g):
    return np.real(np.fft.ifftn(g))


def random_solenoidal():
    uh = [f_(rng.standard_normal((N, N, N))) * mask for _ in range(3)]
    kdu = sum(K[i] * uh[i] for i in range(3))
    return [uh[i] - K[i] * kdu / K2i for i in range(3)]


uh = random_solenoidal()
U = [b_(c) for c in uh]
G = [[b_(1j * K[j] * uh[i]) for j in range(3)] for i in range(3)]
adv = [sum(U[j] * G[i][j] for j in range(3)) for i in range(3)]
NU = 0.3
rhs = [-f_(adv[i]) - NU * K2 * uh[i] for i in range(3)]  # du/dt + grad p / rho
ph = sum(1j * K[i] * rhs[i] for i in range(3)) / (-K2i)  # rho=1
ph[0, 0, 0] = 0
dudt = [rhs[i] - 1j * K[i] * ph for i in range(3)]
assert max(np.abs(b_(sum(1j * K[i] * dudt[i] for i in range(3)))).max() for _ in [0]) < 1e-8
lp = b_(-K2 * ph)
trGG = sum(G[i][j] * G[j][i] for i in range(3) for j in range(3))
e = [[(G[i][j] + G[j][i]) / 2 for j in range(3)] for i in range(3)]
om = [G[2][1] - G[1][2], G[0][2] - G[2][0], G[1][0] - G[0][1]]
alt = sum(e[i][j] ** 2 for i in range(3) for j in range(3)) - sum(o**2 for o in om) / 2
scale = np.abs(trGG).max()
assert np.abs(lp + trGG).max() < 1e-9 * scale
assert np.abs(trGG - alt).max() < 1e-9 * scale
# 回転と密度一様でない反例
r, Om = sp.symbols("r Omega", positive=True)
rr = sp.Function("rr")(r)
Lp = sp.diff(r * rr * Om**2 * r, r) / r
assert zero(Lp - Om**2 * (2 * rr + r * sp.diff(rr, r)))

# (4) 散逸の2つの表示：周期の乱数場では一致する
d1 = 2 * sum((e[i][j] ** 2).mean() for i in range(3) for j in range(3))
d2 = sum((G[i][j] ** 2).mean() for i in range(3) for j in range(3))
assert abs(d1 - d2) < 1e-10 * d2
# 壁で0の場（単位円板でなく正方形 [0,pi]^2）：数値積分で比べる
n = 400
h = math.pi / n
c = (np.arange(n) + 0.5) * h
XX, YY = np.meshgrid(c, c, indexing="ij")
# 流れ関数 sin^2 x sin^2 y
ux_x = 2 * np.sin(XX) * np.cos(XX) * 2 * np.sin(YY) * np.cos(YY)
ux_y = np.sin(XX) ** 2 * 2 * np.cos(2 * YY)
uy_x = -2 * np.cos(2 * XX) * np.sin(YY) ** 2
uy_y = -ux_x
A1 = (2 * (ux_x**2 + uy_y**2) + (ux_y + uy_x) ** 2).sum() * h * h  # 2 e:e
A2 = (ux_x**2 + ux_y**2 + uy_x**2 + uy_y**2).sum() * h * h
assert abs(A1 - A2) < 1e-6 * A2
# 剛体回転：e=0 だが |grad u|^2 = 2 Omega^2（壁で0でないと一致しない）
Gr = np.array([[0, -1.3], [1.3, 0]])
assert np.allclose(Gr + Gr.T, 0) and math.isclose((Gr**2).sum(), 2 * 1.3**2)
# 減衰：熱方程式を差分で時間積分し、速さ nu (pi/h)^2 を別に出す
H, nuw, M = 0.01, 1.0e-6, 100
dy = H / M
yy = np.linspace(0, H, M + 1)
v = np.sin(math.pi * yy / H)
dt = 0.4 * dy**2 / nuw
T = 0.0
E0 = (v**2).sum()
while (v**2).sum() > E0 / 2:
    v[1:-1] += nuw * dt / dy**2 * (v[2:] - 2 * v[1:-1] + v[:-2])
    T += dt
rate = 2 * nuw * (math.pi / H) ** 2
assert abs(rate - 0.197) < 5e-4 and abs(1 / rate - 5.0) < 0.1
assert abs(T - math.log(2) / rate) < 0.01 and abs(T - 3.5) < 0.05

# (5) 尺度変換：一般の関数で方程式の残差が b^2/a 倍になる
Y = [x / a, y / a, z / a]
tau = b * t / a
s1, s2, s3, s4 = sp.symbols("s1 s2 s3 s4")
F = [sp.Function(f"v{i}")(s1, s2, s3, s4) for i in range(3)]
P = sp.Function("q")(s1, s2, s3, s4)
S = (s1, s2, s3, s4)


def res(vel, pr, dens, visc, vars_, tv):
    return [sp.diff(vel[i], tv) + sum(vel[j] * sp.diff(vel[i], vars_[j]) for j in range(3))
            + sp.diff(pr, vars_[i]) / dens - visc * sum(sp.diff(vel[i], w, 2) for w in vars_) for i in range(3)]


orig = res(F, P, rho, nu, S[:3], s4)
sub = {s1: Y[0], s2: Y[1], s3: Y[2], s4: tau}
Fp = [b * f.subs(sub, simultaneous=True) for f in F]
Pp = rp * b**2 / rho * P.subs(sub, simultaneous=True)
new = res(Fp, Pp, rp, a * b * nu, V3, t)
for i in range(3):
    d = new[i].doit() - b**2 / a * orig[i].subs(sub, simultaneous=True).doit()
    assert zero(d.doit()), i
# レイリーの解の変換
U0 = sp.symbols("U0", positive=True)
w = b * U0 * sp.erfc((y / a) / (2 * sp.sqrt(nu * b * t / a)))
assert zero(sp.diff(w, t) - a * b * nu * sp.diff(w, y, 2))

# (6) 次元行列の階数と核
A = sp.Matrix([[1, 1, 0, 0, 1], [1, -3, 1, 1, -1], [-2, 0, -1, 0, -1]])  # D rho U L mu
assert A.rank() == 3 and len(A.nullspace()) == 2
for w_ in ([1, -1, -2, -2, 0], [0, -1, -1, -1, 1]):
    assert A * sp.Matrix(w_) == sp.zeros(3, 1)
assert A[:, :4].rank() == 3 and len(A[:, :4].nullspace()) == 1  # mu を落とす
pend = sp.Matrix([[0, 0, 0], [0, 1, 1], [1, 0, -2]])  # T l g
assert pend.rank() == 2 and len(pend.nullspace()) == 1
pipe = sp.Matrix([[1, 0, 0, 0, 1, 1], [-1, 1, 1, 1, -3, -1], [-2, 0, 0, -1, 0, -1]])  # dp l d U rho mu
assert pipe.rank() == 3 and len(pipe.nullspace()) == 3
wave = sp.Matrix([[0, 0, 0, 0, 1], [1, 1, 1, 1, -3], [-1, 0, 0, -2, 0]])  # c lam h g rho
assert wave.rank() == 3 and all(v[4] == 0 for v in wave.nullspace()) and len(wave.nullspace()) == 2
wave2 = wave.row_join(sp.Matrix([1, 0, -2]))
assert wave2.rank() == 3 and len(wave2.nullspace()) == 3
gam = sp.Matrix([1, 0, -2]); target = gam - (sp.Matrix([1, -3, 0]) + sp.Matrix([0, 1, -2]) + 2 * sp.Matrix([0, 1, 0]))
assert target == sp.zeros(3, 1)  # gamma/(rho g lam^2)
assert abs(0.072 / (1000 * 9.8 * 1.0) - 7.3e-6) < 5e-8 and abs(0.072 / (1000 * 9.8 * 0.005**2) - 0.29) < 0.005
# ストークスの抵抗則 D=3 pi mu U L（L は直径）と rho U^2 L^2 の比
L_, Us, nus, mus = 1e-3, 1e-3, 1e-6, 1e-3
assert math.isclose(3 * math.pi * mus * Us * L_ / (1000 * Us**2 * L_**2), 3 * math.pi / (Us * L_ / nus))
# 管の層流
mu_, l_, d_, U_, r_ = 2e-3, 3.0, 0.01, 0.2, 900.0
assert math.isclose(32 * mu_ * l_ * U_ / d_**2, (l_ / d_) * r_ * U_**2 * 32 / (r_ * U_ * d_ / mu_))

# (7) 吸い出し壁：2点境界値問題を差分で解き、散逸を数値積分
Vs, nuv, Uf, rr_ = 0.5, 0.05, 2.0, 1.2
ell = nuv / Vs
n = 4000
Lm = 30 * ell
h = Lm / n
main = -2 * nuv / h**2 * np.ones(n - 1)
lo = (nuv / h**2 - Vs / (2 * h)) * np.ones(n - 2)
up = (nuv / h**2 + Vs / (2 * h)) * np.ones(n - 2)
rhsv = np.zeros(n - 1)
rhsv[-1] = -(nuv / h**2 + Vs / (2 * h)) * Uf
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve

sol = spsolve(diags([lo, main, up], [-1, 0, 1], format="csc"), rhsv)  # -V u' = nu u''
full = np.concatenate([[0], sol, [Uf]])
yy = np.linspace(0, Lm, n + 1)
assert np.abs(full - Uf * (1 - np.exp(-Vs * yy / nuv))).max() < 1e-4
diss = rr_ * nuv * ((np.diff(full) / h) ** 2).sum() * h
assert abs(diss / (rr_ * Uf**2 * Vs / 2) - 1) < 1e-3
# 数の見積もり
assert math.isclose(1e-6 * 30e-6 / 1e-6, 3e-5)
assert abs(1.7 * 1.5 / 1e-6 / 2.6e6 - 1) < 0.02 and abs(5 * 70 / 1.5e-5 / 2.3e7 - 1) < 0.02
assert abs((30 / 340) ** 2 - 0.008) < 3e-4 and math.isclose(30e-6 * 1e-6 / 1e-9, 0.03)
assert math.isclose(2000 * 1e-6 / 0.02, 0.10)
assert abs(300 / 340 - 0.9) < 0.02
b_m = (1.0e-6 / 1.5e-5) / 0.1
assert math.isclose(30 * b_m, 20) and abs((1000 / 1.2) / 225 - 3.70) < 0.01
assert math.isclose((1 / 25) ** 1.5, 1 / 125)

# (8) テイラー・グリーン渦の残差（記号計算）と、反例
F_ = sp.exp(-2 * nu * t)
ug = [sp.sin(x) * sp.cos(y) * F_, -sp.cos(x) * sp.sin(y) * F_, 0]
pg = rho / 4 * (sp.cos(2 * x) + sp.cos(2 * y)) * F_**2
assert zero(div(ug))
for i in range(3):
    assert zero(sp.diff(ug[i], t) + sum(ug[j] * sp.diff(ug[i], V3[j]) for j in range(3))
                + sp.diff(pg, V3[i]) / rho - nu * lap(ug[i]))
E_ = sp.integrate(sp.integrate(rho / 2 * (ug[0] ** 2 + ug[1] ** 2), (x, 0, 2 * sp.pi)), (y, 0, 2 * sp.pi))
assert zero(E_ - rho * sp.pi**2 * F_**2)
Dg = sum(sp.diff(ug[i], V3[j]) ** 2 for i in range(2) for j in range(2))
Di = sp.integrate(sp.integrate(sp.expand(Dg), (x, 0, 2 * sp.pi)), (y, 0, 2 * sp.pi))
assert zero(nu * rho * Di - 4 * sp.pi**2 * nu * rho * F_**2) and zero(sp.diff(E_, t) + nu * rho * Di)
psi = sp.sin(x) * sp.sin(y) + sp.sin(2 * y)
vx, vy = sp.diff(psi, y), -sp.diff(psi, x)
adx = vx * sp.diff(vx, x) + vy * sp.diff(vx, y)
ady = vx * sp.diff(vy, x) + vy * sp.diff(vy, y)
assert not zero(sp.diff(ady, x) - sp.diff(adx, y))  # 勾配でない

# 演習
assert math.isclose(0.1 * 0.02 / 1e-6, 2000) and math.isclose(0.1 * 15, 1.5) and abs(1.5 / 340 - 4.4e-3) < 2e-5
k_ = sp.symbols("k", positive=True)
us = [k_ * x, -k_ * y, 0]
ps = -rho * k_**2 * (x**2 + y**2) / 2
for i in range(3):
    assert zero(sum(us[j] * sp.diff(us[i], V3[j]) for j in range(3)) + sp.diff(ps, V3[i]) / rho - nu * lap(us[i]))
b5 = (1 / 15) / 0.2
assert math.isclose(20 * b5, 20 / 3) and abs(74 / ((1000 / 1.2) / 225) - 20) < 0.05
assert math.isclose(3 * 0.5 / 1.5e-5, 1e5) and math.isclose(1.2 * 9 * 0.25 * 0.2, 0.54)
assert math.isclose(1e5 * 1e-6 / 0.05, 2.0) and math.isclose(1000 * 4 * 0.0025 * 0.2, 2.0)
assert abs(2e-6 * 9.870 / 1e-4 - 0.1974) < 1e-4 and abs(0.6931 / 0.1974 - 3.5) < 0.05
# 演習D1：定常解の残差
kap = 4
ud = [sp.sin(kap * y), 0, 0]
fd = nu * kap**2 * sp.sin(kap * y)
assert zero(-nu * lap(ud[0]) - fd)

# 演習B3(2)：表面張力と重力の比 gamma k^2/(rho g) と、両者が同じになる波長
for lam_, val, tol in ((1.0, 2.9e-4, 1e-5), (0.005, 11.6, 0.05)):
    assert abs(0.072 * (2 * math.pi / lam_) ** 2 / (1000 * 9.8) - val) < tol
assert abs(2 * math.pi * math.sqrt(0.072 / (1000 * 9.8)) - 0.017) < 5e-4
# 4.7節：細菌が止まる時間と距離
tau_ = (1e-6) ** 2 / (18 * 1e-6)
assert math.isclose(1000 * math.pi * 1e-18 / 6 / (3 * math.pi * 1e-3 * 1e-6), tau_)
assert abs(tau_ - 6e-8) < 5e-9 and abs(30e-6 * tau_ - 2e-12) < 5e-13
# 図4.2：法線の矢印 (-0.1, 0.8) が水面の接線とほぼ直交する
tb = 4.2 / 4.5
dyb = 3 * ((1 - tb) ** 2 * 0.3 + 2 * (1 - tb) * tb * (-0.6) + tb**2 * 0.3)
assert abs((-0.1 * 4.5 + 0.8 * dyb) / math.hypot(4.5, dyb) / math.hypot(0.1, 0.8)) < 0.01


# 演習D1(4)：コルモゴロフ流の線形化。x方向の波数 m ごとに y方向のフーリエ係数の行列を作る
def growth(kap, Re, trunc):
    U_ = Re * kap  # nu = 1
    best = -np.inf
    ns = np.arange(-trunc, trunc + 1)
    for m_ in range(1, 2 * kap + 2):
        q = m_**2 + ns**2
        M_ = np.diag(-q.astype(float))
        c_ = U_ * m_ / 2 * (1 - kap**2 / q)
        for j in range(len(ns)):
            if j + kap < len(ns):
                M_[j + kap, j] -= c_[j]
            if j - kap >= 0:
                M_[j - kap, j] += c_[j]
        best = max(best, np.linalg.eigvals(M_).real.max())
    return best


assert all(growth(1, Re, 48) < 0 for Re in (2, 10, 100))
for trunc in (48, 80):
    assert growth(4, 1.54, trunc) < 0 < growth(4, 1.56, trunc)

print("check_ch04: all assertions passed")
