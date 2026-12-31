"""第10章の検算。本文と解答の恒等式・数値・反例を、記号計算と別の方法（差分、数値積分、FDTD）で確かめる。
乱数は固定シードで点を選ぶためだけに使う。不一致なら assert で非0終了する。
"""
import numpy as np
import sympy as sp
from scipy.integrate import quad

from fig_ch10 import T, dp, p, r as rfig, rest, total

x, y, z, t, c, a, B, E0, q, m, al = sp.symbols("x y z t c a B E0 q m alpha")
X = (x, y, z)
grad = lambda f: [sp.diff(f, v) for v in X]
div = lambda F: sum(sp.diff(F[i], X[i]) for i in range(3))
curl = lambda F: [sp.diff(F[2], y) - sp.diff(F[1], z), sp.diff(F[0], z) - sp.diff(F[2], x),
                  sp.diff(F[1], x) - sp.diff(F[0], y)]
lap = lambda f: sum(sp.diff(f, v, 2) for v in X)
zero = lambda v: all(sp.simplify(e) == 0 for e in (v if isinstance(v, list) else [v]))
fields = lambda phi, A: ([-sp.diff(phi, v) - sp.diff(A[i], t) for i, v in enumerate(X)], curl(A))

# --- 定理10.4(a) と 式(10.phi),(10.A)：適当な多項式・三角のポテンシャルで
phi = sp.sin(x + 2 * y - t) * z + x**2 * t
A = [sp.cos(y - t) * z, x * z**2 * t, sp.exp(x - t) * y]
chi = sp.sin(x * y - z * t) + x * t**2
E, Bf = fields(phi, A)
E2, B2 = fields(phi - sp.diff(chi, t), [A[i] + grad(chi)[i] for i in range(3)])
assert zero([E2[i] - E[i] for i in range(3)]) and zero([B2[i] - Bf[i] for i in range(3)])
# 源を Maxwell の2式で定義し、10.phi / 10.A と一致すること（eps0=1/(mu0 c^2)）
mu0 = sp.symbols("mu0")
eps0 = 1 / (mu0 * c**2)
rho = eps0 * div(E)
J = [(curl(Bf)[i] - sp.diff(E[i], t) / c**2) / mu0 for i in range(3)]
g = div(A) + sp.diff(phi, t) / c**2
assert zero(lap(phi) + sp.diff(div(A), t) + rho / eps0)
assert zero([lap(A[i]) - sp.diff(A[i], t, 2) / c**2 - sp.diff(g, X[i]) + mu0 * J[i] for i in range(3)])
# 電荷の保存は源の定義から自動
assert zero(sp.diff(rho, t) + div(J))
# 定理10.9 の恒等式：box g = -mu0 (div J' + dt rho')、J', rho' は波動方程式の源
box = lambda f: lap(f) - sp.diff(f, t, 2) / c**2
rho_w = -eps0 * box(phi)
J_w = [-box(A[i]) / mu0 for i in range(3)]
assert zero(box(g) + mu0 * (div(J_w) + sp.diff(rho_w, t)))
# t=0 の dg/dt = -div E + rho_w/eps0
assert zero(sp.diff(g, t) - (-div(E) + rho_w / eps0))

# --- 反例10.10
al_phi = al * c**2 * t**3 / (6 * eps0 * 1)  # alpha c^2 t^3/(6 eps0)
assert zero(box(al_phi) + al * t / eps0)
assert sp.simplify(sp.diff(al_phi, t) / c**2 - al * t**2 / (2 * eps0)) == 0

# --- 一様磁場の2つのゲージ、ソレノイドの外
Asym = [-B * y / 2, B * x / 2, 0]
chiL = B * x * y / 2
ALan = [Asym[i] + grad(chiL)[i] for i in range(3)]
assert zero([ALan[0], ALan[1] - B * x, ALan[2]]) and zero([curl(ALan)[2] - B, curl(Asym)[2] - B])
Phi = sp.symbols("Phi")
Asol = [-Phi * y / (2 * sp.pi * (x**2 + y**2)), Phi * x / (2 * sp.pi * (x**2 + y**2)), 0]
assert zero(curl(Asol))
loop = quad(lambda th: (-np.sin(th)) * (-np.sin(th) * 1.7 / (2 * np.pi * 1.7**2)) * 1.7
            + np.cos(th) * (np.cos(th) * 1.7 / (2 * np.pi * 1.7**2)) * 1.7, 0, 2 * np.pi)[0]
assert abs(loop - 1.0) < 1e-10  # Phi=1 の周回積分

# --- 命題10.14（双極子）：p を滑らかな関数として記号で
r = sp.sqrt(x**2 + y**2 + z**2)
ct = z / r
P = sp.Function("P")
tr = t - r / c
w = sp.symbols("w")
P0 = P(tr)
p_tr = P(w).diff(w).subs(w, tr)
# 具体的な関数で数値検証（P = sin^6, 点はランダム）
Pf = lambda u: sp.sin(u) ** 6
pf = lambda u: sp.diff(Pf(w), w).subs(w, u)
dpf = lambda u: sp.diff(Pf(w), w, 2).subs(w, u)
e0, u0 = sp.Integer(1), sp.Integer(1)
cc = sp.Rational(13, 10)
tr = t - r / cc
psi = ct * (Pf(tr) / r**2 + pf(tr) / (cc * r))
phiL = ct / (4 * sp.pi) * (pf(tr) / r**2 + dpf(tr) / (cc * r))
AL = [0, 0, (1 / (cc**2)) / (4 * sp.pi) * pf(t - r / cc) * 0 + 0]
mu = 1 / cc**2  # eps0=1
AL = [0, 0, mu / (4 * sp.pi) * dpf(tr) * 0]
AL = [0, 0, mu / (4 * sp.pi) * (pf(tr).diff(t)) / r] if False else [0, 0, mu / (4 * sp.pi) * dpf(tr) / r]
chi = ct / (4 * sp.pi * r**2) * (Pf(tr) + r / cc * pf(tr) - Pf(t))
AC = [AL[i] + grad(chi)[i] for i in range(3)]
phiC = ct / (4 * sp.pi) * pf(t) / r**2
pts = np.random.default_rng(1).uniform(0.4, 1.5, size=(4, 4))
checks = [div(AL) + sp.diff(phiL, t) / cc**2, div(AC), phiL - sp.diff(chi, t) - phiC,
          sp.diff(psi, t) / (4 * sp.pi) - phiL]
boxc = lambda f: lap(f) - sp.diff(f, t, 2) / cc**2
checks += [boxc(AL[2]), boxc(phiL), boxc(psi)]
for expr in checks:
    f = sp.lambdify((x, y, z, t), expr, "mpmath")
    for pt in pts:
        assert abs(float(f(*map(float, pt)))) < 1e-7, expr
# E_z（軸上）= (1/4 pi eps0)(2p/r^3 + 2pdot/(c r^2))：差分で確かめる（c=1）
def phiL_num(rr, tt):
    return (p(tt - rr) / rr**2 + dp(tt - rr) / rr) / (4 * np.pi)


def Az_num(rr, tt):
    return dp(tt - rr) / rr / (4 * np.pi)


h = 1e-5
for rr in [0.3, 0.7, 1.1]:
    Ez = -(phiL_num(rr + h, T) - phiL_num(rr - h, T)) / (2 * h) - (Az_num(rr, T + h) - Az_num(rr, T - h)) / (2 * h)
    want = (2 * p(T - rr) + 2 * rr * dp(T - rr)) / (4 * np.pi * rr**3)
    assert abs(Ez - want) < 1e-6 * max(1, abs(want))
# 図の点：先端より外で合計0、寄与の和が合計
assert np.all(np.abs(total[rfig > T]) < 1e-12) and np.allclose(rest + 2 * p(T), total)
# 7次多項式の端の滑らかさ（3回微分まで0/1で接続）
s = sp.symbols("s")
poly = 35 * s**4 - 84 * s**5 + 70 * s**6 - 20 * s**7
assert [poly.subs(s, 1)] + [sp.diff(poly, s, k).subs(s, 1) for k in (1, 2, 3)] == [1, 0, 0, 0]
assert [sp.diff(poly, s, k).subs(s, 0) for k in (0, 1, 2, 3)] == [0, 0, 0, 0]
# 近距離の誤差評価 (10.near)
dd = lambda u: (dp(u + h) - dp(u - h)) / (2 * h)
for rr in [0.05, 0.2, 0.5]:
    for tt in [0.3, 0.6, 0.9, 1.4]:
        lhs = abs(2 * p(tt - rr) + 2 * rr * dp(tt - rr) - 2 * p(tt))
        bound = rr**2 * np.max(np.abs(dd(np.linspace(tt - rr, tt, 4001))))
        assert lhs <= bound * (1 + 1e-6) + 1e-12
# 例題10.1
c3 = 3.0e8
tau = 1 / (2 * np.pi * 50)
assert abs(c3 * tau / 9.5e5 - 1) < 0.01 and 0.9e-13 < (0.30 / (c3 * tau)) ** 2 < 1.1e-13
assert abs(c3 * 1e-9 - 0.30) < 1e-12

# --- 演習
# A1
E1 = fields(-E0 * x, [0, 0, 0])
for ph, AA, same in [(0, [-E0 * t, 0, 0], True), (0, [E0 * t, 0, 0], False),
                     (-E0 * x, [al * y, al * x, 0], True)]:
    Ei, Bi = fields(ph, AA)
    assert zero(Bi) and zero([Ei[i] - E1[0][i] for i in range(3)]) == same
# A2
Bs = 4e-7 * np.pi * 1000 * 1.0
As = 0.01**2 * Bs / (2 * 0.05)
assert abs(As - 1.26e-6) < 0.01e-6 and abs(As / 1e-3 - 1.26e-3) < 1e-5
# B1
X_, V_ = sp.Function("X")(t), None
L1 = m * X_.diff(t) ** 2 / 2 + q * E0 * X_
L2 = m * X_.diff(t) ** 2 / 2 - q * E0 * t * X_.diff(t)
assert sp.simplify(L2 - L1 - sp.diff(-q * E0 * t * X_, t)) == 0
# B3
kx, ky, kz, ax, ay, az, f0 = sp.symbols("kx ky kz ax ay az f0")
cp = sp.symbols("cp", positive=True)
kk = sp.sqrt(kx**2 + ky**2 + kz**2)
om = cp * kk
th = kx * x + ky * y + kz * z - om * t
ph = f0 * sp.cos(th)
Aw = [ax * sp.cos(th), ay * sp.cos(th), az * sp.cos(th)]
gw = div(Aw) + sp.diff(ph, t) / cp**2
assert sp.simplify(gw - (-(kx * ax + ky * ay + kz * az) + om * f0 / cp**2) * sp.sin(th)) == 0
chiw = -f0 / om * sp.sin(th)
assert sp.simplify(ph - sp.diff(chiw, t)) == 0
# C2：1次元波動方程式を蛙飛び法で解き、解析解と比べる（c=mu0=1、面電流 K=sin^4(t)、0<t<pi）
K = lambda u: np.where((u > 0) & (u < np.pi), np.sin(u) ** 4, 0.0)
FK = lambda u: quad(lambda s_: float(K(s_)), 0, max(0.0, min(u, np.pi)))[0]


def fdtd(N):
    L, Tend = 6.0, 3.0
    dx = L / N
    dt = dx / 2
    xs = np.linspace(-L / 2, L / 2, N + 1)
    i0 = N // 2
    prev = np.zeros(N + 1)
    cur = np.zeros(N + 1)
    for n in range(round(Tend / dt)):
        new = np.zeros(N + 1)
        new[1:-1] = 2 * cur[1:-1] - prev[1:-1] + (dt / dx) ** 2 * (cur[2:] - 2 * cur[1:-1] + cur[:-2])
        new[i0] += dt**2 * K(n * dt) / dx
        prev, cur = cur, new
    exact = np.array([0.5 * FK(Tend - abs(v)) for v in xs])
    return np.abs(cur - exact).max()


e1, e2 = fdtd(600), fdtd(1200)
assert e2 < 0.01 and e2 < 0.6 * e1, (e1, e2)
# 収支：両側の S の和 = 外から加える電力
Kv = 0.7
assert abs(2 * (0.5 * Kv) * (0.5 * Kv) - Kv**2 / 2) < 1e-15
print("check_ch10 OK", "fdtd", e1, e2)
