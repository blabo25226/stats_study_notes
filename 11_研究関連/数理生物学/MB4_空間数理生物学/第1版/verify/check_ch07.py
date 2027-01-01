"""第7章の本文と解答の数値・恒等式・有限の反例を、式を写すのとは別の方法で確かめる。

python check_ch07.py   （不一致なら非0で終わる。sim_ch07.py の出力 json と dat も読む）
"""
import json
from pathlib import Path

import numpy as np
import sympy as sp
from scipy.integrate import quad, solve_bvp, solve_ivp, trapezoid
from scipy.linalg import solve_banded
from scipy.optimize import brentq, fsolve
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
PI = np.pi


def near(a, b, tol, msg=""):
    assert abs(a - b) <= tol, (msg, a, b)


# ---------- 座標変換（記号計算。具体的な関数を代入して両辺の差が0） ----------
x, t, xi, D, rho = sp.symbols("x t xi D rho", positive=True)
L = sp.exp(sp.Rational(3, 10) * t) + t
U = sp.exp(-t) * sp.cos(2 * xi) + t * xi**3
c = U.subs(xi, x / L)
r_ = sp.diff(L, t) / L
for v, extra in ((r_ * x, None), (r_ * x**2 / L, "nonuniform")):
    lhs = sp.diff(c, t) + sp.diff(v * c, x) - D * sp.diff(c, x, 2)
    vx = v.subs(x, L * xi)
    rhs = (sp.diff(U, t) - D / L**2 * sp.diff(U, xi, 2)
           - (xi * sp.diff(L, t) - vx) / L * sp.diff(U, xi)
           + sp.diff(v, x).subs(x, L * xi) * U)
    diff = (lhs.subs(x, L * xi) - rhs)
    for a, b in ((0.3, 0.2), (0.7, 1.4), (0.95, 2.0)):
        near(float(diff.subs({xi: a, t: b, D: 0.7}).evalf()), 0, 1e-10, extra)
# 例 7.6：v=rho x^2/L での式の係数
assert sp.simplify(((xi * sp.diff(L, t) - r_ * (L * xi)**2 / L) / L) - r_ * xi * (1 - xi)) == 0
# d 次元（d=2,3）：c(x)=u(x/L) の Δ と div(vc)
for d in (2, 3):
    X = sp.symbols("x0:%d" % d)
    u = sp.exp(-t) * sp.cos(sum((i + 1) * X[i] / L for i in range(d)))
    cd = u
    lhs = sp.diff(cd, t) + sum(sp.diff(r_ * X[i] * cd, X[i]) for i in range(d))
    Xi = sp.symbols("y0:%d" % d)
    uy = sp.exp(-t) * sp.cos(sum((i + 1) * Xi[i] for i in range(d)))
    rhs = (sp.diff(uy, t) + d * r_ * uy).subs({Xi[i]: X[i] / L for i in range(d)})
    pt = {t: 0.8, **{X[i]: 0.3 * (i + 1) for i in range(d)}}
    near(float((lhs - rhs).subs(pt).evalf()), 0, 1e-10, d)

# 例 7.6：一様でない成長でも全体の量は保たれる（有限体積の時間発展）
n = 200
xe = np.linspace(0, 1, n + 1)
xc = (xe[1:] + xe[:-1]) / 2
rr, DD = 0.4, 0.3


def nonuni(tt, m):
    ll = np.exp(rr * tt)
    u = m * n / ll  # m = 区間ごとの量
    # 面の相対流束: -D c_x（組織に相対）。物質区間の面は組織と一緒に動く
    flux = np.zeros(n + 1)
    # 固定 xi の面を通る流束 = 拡散 + 面が組織に対して動く分
    w = rr * xe * (1 - xe) * ll  # xi L' - v
    up = np.where(w[1:-1] > 0, u[1:], u[:-1])
    flux[1:-1] = -DD * (u[1:] - u[:-1]) * n / ll - w[1:-1] * up
    return -(flux[1:] - flux[:-1])


sol = solve_ivp(nonuni, (0, 3), (1 + 0.3 * np.cos(PI * xc)) / n, method="BDF", rtol=1e-9, atol=1e-12)
near(sol.y[:, -1].sum(), sol.y[:, 0].sum(), 1e-8, "nonuniform mass")
u_end = sol.y[:, -1] * n / np.exp(rr * 3)
assert u_end.max() - u_end.min() > 0.05 * u_end.mean()  # 一様にならない

# ---------- 線形の解：差分の行列を時間発展して式と比べる ----------
nm = 400
h = 1 / nm
xm = (np.arange(nm) + 0.5) * h
main = np.full(nm, -2.0)
main[0] = main[-1] = -1.0
Lap = (np.diag(main) + np.diag(np.ones(nm - 1), 1) + np.diag(np.ones(nm - 1), -1)) / h**2
w_, V = np.linalg.eigh(Lap)
u0 = 1 + 0.5 * np.cos(PI * xm) + 0.3 * np.cos(2 * PI * xm)
coef0 = V.T @ u0
laws = {
    "exp": (lambda s: np.exp(0.5 * s), 0.5),
    "lin": (lambda s: 1 + 0.5 * s, 0.5),
    "sqrt": (lambda s: np.sqrt(1 + 0.5 * s), 0.5),
}
Dm, T = 0.05, 40.0
for name, (Lf, g) in laws.items():
    tau = Dm * quad(lambda s: Lf(s)**-2, 0, T, limit=200)[0]
    closed = {"exp": Dm * (1 - np.exp(-2 * g * T)) / (2 * g),
              "lin": Dm / g * (1 - 1 / (1 + g * T)),
              "sqrt": Dm / g * np.log(1 + g * T)}[name]
    near(tau, closed, 1e-9, name)
    uT = V @ (np.exp(w_ * tau) * coef0)
    for k, a0 in ((1, .5), (2, .3)):
        ratio = 2 * np.mean(uT * np.cos(k * PI * xm)) / uT.mean()
        near(ratio, a0 * np.exp(-(k * PI)**2 * tau), 2e-4, (name, k))
    if name == "sqrt":
        s = Lf(T)
        near(np.exp(-PI**2 * tau), s**(-2 * PI**2 * Dm / g), 1e-9)
# 時間依存の係数のまま直接積分しても同じ（指数型、r=0.2）
r0 = 0.2




n2 = 60
xs = (np.arange(n2) + 0.5) / n2
m2 = np.full(n2, -2.0)
m2[0] = m2[-1] = -1
Lp = (np.diag(m2) + np.diag(np.ones(n2 - 1), 1) + np.diag(np.ones(n2 - 1), -1)) * n2**2
s1 = solve_ivp(lambda s, y: Dm * np.exp(-s) * (Lp @ y) + (r0 - 0.5) * y, (0, 4),
               1 + 0.5 * np.cos(PI * xs), method="BDF", rtol=1e-9, atol=1e-12)
yT = s1.y[:, -1]
tau4 = Dm * (1 - np.exp(-4))
near(2 * np.mean(yT * np.cos(PI * xs)), 0.5 * np.exp(-0.5 * 4 + r0 * 4 - PI**2 * tau4), 2e-4)
# 反例・例題の数値
near(0.5 * np.exp(-PI**2 * 0.05), 0.305, 5e-4)
for val, num in ((np.exp(-PI**2 * .05), .61), (np.exp(-4 * PI**2 * .05), .14),
                 (np.exp(-PI**2 * .1), .37), (np.exp(-4 * PI**2 * .1), .019)):
    near(val, num, 5e-3 if num > .1 else 5e-4, num)
near(10 / (0.01 * 100**2), 0.1, 1e-12)  # 例題：D/(rho L0^2)
# E(t) の級数とパーセバル（直接の数値積分と比べる）
tau = 0.02
uu = 1 + 0.5 * np.cos(PI * xm) * np.exp(-PI**2 * tau) + 0.3 * np.cos(2 * PI * xm) * np.exp(-4 * PI**2 * tau)
E_direct = np.mean((uu / uu.mean() - 1)**2)
E_series = 0.5 * (0.5**2 * np.exp(-2 * PI**2 * tau) + 0.3**2 * np.exp(-8 * PI**2 * tau))
near(E_direct, E_series, 1e-10)
# 演習 C1 の不等式
for t1, t2 in ((0.01, 0.03), (0.02, 0.2)):
    E = lambda tt: 0.5 * (.25 * np.exp(-2 * PI**2 * tt) + .09 * np.exp(-8 * PI**2 * tt))
    assert E(t2) <= np.exp(-2 * PI**2 * (t2 - t1)) * E(t1) + 1e-15

# ---------- 生きのびる条件：ディリクレの差分 ----------
md = np.full(n2, -2.0)
md[0] = md[-1] = -3.0
Ld = (np.diag(md) + np.diag(np.ones(n2 - 1), 1) + np.diag(np.ones(n2 - 1), -1)) * n2**2


def survive(Dv, r, rh, L0, u0f, T):
    s = solve_ivp(lambda s, y: Dv / (L0 * np.exp(rh * s))**2 * (Ld @ y) + (r - rh) * y, (0, T),
                  u0f(xs), method="BDF", rtol=1e-9, atol=1e-13, t_eval=np.linspace(0, T, 401))
    return s.t, s.y


for r, rh in ((1.0, 0.1), (0.1, 0.1), (0.05, 0.1)):
    ts, ys = survive(1.0, r, rh, 2.0, lambda z: np.sin(PI * z), 40.0)
    nrm = np.sqrt(np.mean(ys**2, axis=0)) * np.exp(-(r - rh) * ts)
    M = 2.0 * np.exp(rh * ts) * ys.mean(axis=0) * np.exp(-r * ts)
    exact = np.exp(-PI**2 * (1 - np.exp(-2 * rh * ts)) / (2 * rh * 4))  # 演習 B1
    near(np.max(np.abs(nrm / (exact / np.sqrt(2)) - 1)), 0, 5e-3, "dirichlet")
    near(np.max(np.abs(M / (2 * 2 / PI * exact) - 1)), 0, 5e-3, "mass B1")
assert 2.0 < PI and 0.9 - PI**2 / 4 < 0
near(0.9 - PI**2 / 4, 0.9 - 2.47, 5e-3)
near(brentq(lambda s: 0.9 - PI**2 / (2 * np.exp(0.1 * s))**2, 0, 30), 5.0, 0.05)
# 反例：固定した短い区間では減る／u0=sin2πξ は全体の量0
ts, ys = survive(1.0, 1.0, 0.0, 2.0, lambda z: np.sin(PI * z), 5.0)
assert ys[:, -1].max() < 1e-3
ts, ys = survive(1.0, 1.0, 0.1, 2.0, lambda z: np.sin(2 * PI * z), 5.0)
assert np.abs(ys.mean(axis=0)).max() < 1e-10

# ---------- 薄まりのある定常状態とヤコビ行列 ----------
a, b, du, dv = 0.1, 0.9, 1.0, 10.0


def steady(rh):
    # 3次式の根（別の方法：多項式の求根）
    roots = np.roots([-(1 + rh), a + b, -(1 + rh) * rh, a * rh])
    real = [z.real for z in roots if abs(z.imag) < 1e-9 and abs(z.real - 1) < 0.2]
    assert len(real) == 1
    u = real[0]
    v = b / (u * u + rh)
    assert abs(a - (1 + rh) * u + u * u * v) < 1e-12 and abs(b - u * u * v - rh * v) < 1e-12
    return u, v


def jac(rh):
    u, v = steady(rh)
    F = lambda w: np.array([a - w[0] + w[0]**2 * w[1] - rh * w[0], b - w[0]**2 * w[1] - rh * w[1]])
    e = 1e-6
    return np.column_stack([(F(np.array([u, v]) + e * np.eye(2)[i]) - F(np.array([u, v]) - e * np.eye(2)[i])) / (2 * e)
                            for i in range(2)])


def lam(rh, k, J=None):
    J = jac(rh) if J is None else J
    return max(np.linalg.eigvals(J - k * k * np.diag([du, dv])).real)


def ends(rh):
    J = jac(rh)
    ks = np.linspace(0.05, 1.5, 3000)
    s = np.array([lam(rh, k, J) for k in ks])
    idx = np.flatnonzero(np.diff(np.sign(s)) != 0)
    assert len(idx) == 2
    return [brentq(lambda k: lam(rh, k, J), ks[i], ks[i + 1], xtol=1e-12) for i in idx]


J0 = np.array([[0.8, 1], [-1.8, -1]])
near(np.abs(jac(0.0) - J0).max(), 0, 1e-6)
near(np.abs(np.linalg.solve(J0, [1, .9]) - [-1.9, 2.52]).max(), 0, 1e-12)
u1, v1 = steady(0.01)
near(u1, 0.9809, 5e-5)
near(v1, 0.9257, 5e-5)
near(1 - 0.01 * 1.9, 0.981, 1e-12)
near(0.9 + 0.01 * 2.52, 0.9252, 1e-12)
bands = {0.01: (0.428, 0.725), 0.001: (0.445, 0.709), 0.0: (0.447, 0.707)}
got = {}
for rh, (lo, hi) in bands.items():
    got[rh] = ends(rh)
    near(got[rh][0], lo, 6e-4, rh)
    near(got[rh][1], hi, 6e-4, rh)
for L_, want in ((12, [2]), (24, [4, 5]), (48, [7, 8, 9, 10, 11])):
    assert [k for k in range(1, 40) if lam(0.01, k * PI / L_) > 0] == want, L_
    lo, hi = got[0.01][0] * L_ / PI, got[0.01][1] * L_ / PI
    near(lo, {12: 1.64, 24: 3.27, 48: 6.54}[L_], 6e-3)
    near(hi, {12: 2.77, 24: 5.54, 48: 11.08}[L_], 6e-3)
assert [k for k in range(1, 40) if got[0.001][0] < k * PI / 45 < got[0.001][1]] == [7, 8, 9, 10]
# 帯にいる時間と増幅
for rh, Ival, Aval in ((0.01, 0.026, 14), (0.001, 0.018, 1e8)):
    J = jac(rh)
    ks = np.linspace(*got[rh], 4001)
    I = trapezoid([lam(rh, k, J) / k for k in ks], ks)
    near(I, Ival, 6e-4)
    assert 0.5 < np.exp(I / rh) / Aval < 2, np.exp(I / rh)
    # 時間で積分しても同じ値（k = n*pi/L(t), n=2）
    t0, t1 = [np.log(2 * PI / (kk * 6)) / rh for kk in (got[rh][1], got[rh][0])]
    ts = np.linspace(t0, t1, 4001)
    I2 = trapezoid([lam(rh, 2 * PI / (6 * np.exp(rh * s)), J) for s in ts], ts)
    near(I2, I / rh, 1e-3 * I / rh)
    near(t1 - t0, np.log(got[rh][1] / got[rh][0]) / rh, 1e-9)
# 反例 det J=0：解は2つ
for rh in (1e-2, 1e-4):
    roots = np.roots([1, -(2 + rh), 1])
    assert len(roots) == 2 and all(abs(z.imag) < 1e-12 for z in roots)
    near(max(roots.real), 1 + np.sqrt(rh), rh)
    near(min(roots.real), 1 - np.sqrt(rh), rh)
# 演習 A3
assert [k for k in range(1, 40) if 0.5 < k * PI / 30 < 0.8] == [5, 6, 7]
near(15 / PI, 4.77, 5e-3)
near(24 / PI, 7.64, 5e-3)
# M5 の凍結固有値の反例（第7章が引く例）：各時刻の固有値は負、解は増える
def MY(s):
    return np.array([[-1 + 1.5 * np.cos(s)**2, 1 - 1.5 * np.sin(s) * np.cos(s)],
                     [-1 - 1.5 * np.sin(s) * np.cos(s), -1 + 1.5 * np.sin(s)**2]])


assert all(max(np.linalg.eigvals(MY(s)).real) < 0 for s in np.linspace(0, 7, 50))
so = solve_ivp(lambda s, y: MY(s) @ y, (0, 8), [-1, 0], rtol=1e-10, atol=1e-12)
near(np.linalg.norm(so.y[:, -1]), np.exp(4), 1e-4 * np.exp(4))

# ---------- 折り返し ----------
Lf = 6.0
f = lambda z: z - z**3
xg = np.linspace(0, Lf, 60)
th = np.tanh((xg - 3) / np.sqrt(2))
sol = solve_bvp(lambda s, y: np.vstack([y[1], -f(y[0])]), lambda p, q: np.array([p[1], q[1]]), xg,
                np.vstack([th, (1 - th**2) / np.sqrt(2)]), tol=1e-8)
assert sol.status == 0 and np.ptp(sol.sol(np.linspace(0, Lf, 100))[0]) > 1
N = 2400
h = 2 * Lf / N
xx = np.linspace(0, 2 * Lf, N + 1)
C = sol.sol(np.where(xx <= Lf, xx, 2 * Lf - xx))[0]
res = (C[2:] - 2 * C[1:-1] + C[:-2]) / h**2 + f(C[1:-1])
assert np.abs(res).max() < 1e-4
near((C[1] - C[0]) / h, 0, 1e-2)
near((C[-1] - C[-2]) / h, 0, 1e-2)
# 反例（端の条件を外す）：傾きが L から -L に跳ぶ
cc = lambda s: s**2 / 2
near((cc(3) - cc(3 - 1e-6)) / 1e-6, 3, 1e-4)
near((cc(3 - 1e-6) - cc(3)) / 1e-6, -3, 1e-4)
# 反例（位置による反応）：折り返すと x=3L/2 で式の値が違う
LL = 2.0
cx = lambda s: -(s**3 / 6 - LL * s**2 / 4)
e = 1e-4
z = 1.5 * LL
Cf = lambda s: cx(2 * LL - s)
near((Cf(z + e) - 2 * Cf(z) + Cf(z - e)) / e**2, 0, 1e-5)
assert abs(0 + (z - LL / 2)) > 1

# ---------- 勾配と成長 ----------
def grad(k, rh, Dg=1.0, J=1.0):
    lamb = np.sqrt(Dg / (k + rh))
    X = 14 * lamb
    mu = (-rh * X + np.sqrt((rh * X)**2 + 4 * Dg * (k + rh))) / (2 * Dg)
    xg = np.linspace(0, X, 2000)
    far = (k + rh) / (rh * X) if k == 0 else mu
    s = solve_bvp(lambda s, y: np.vstack([y[1], (rh * s * y[1] + (k + rh) * y[0]) / Dg]),
                  lambda p, q: np.array([-Dg * p[1] - J, q[1] + far * q[0]]), xg,
                  np.vstack([J * lamb / Dg * np.exp(-xg / lamb), -J / Dg * np.exp(-xg / lamb)]),
                  tol=1e-10, max_nodes=200000)
    assert s.status == 0
    return s, lamb


def particle(x0, k, rh, Dg=1.0, J=1.0):
    """別の方法：源から出た粒子の熱核表示 c=2J∫e^{-ks}phi_{sigma(s)}(x) ds。"""
    def integrand(q):
        s = q * q  # s=q^2 で特異性を消す
        sig2 = Dg * np.expm1(2 * rh * s) / rh
        return 2 * q * 2 * J * np.exp(-k * s - x0**2 / (2 * sig2)) / np.sqrt(2 * PI * sig2)
    return quad(integrand, 1e-9, np.sqrt(60.0), limit=400)[0]


table = {9: (1.03, 1.08, 1.18, 1.36), 1: (1.13, 1.39, 2.02, 3.29), 0: (1.25, 1.78, 3.11, 6.12)}
for k, row in table.items():
    s, lamb = grad(float(k), 1.0)
    for m, want in enumerate(row):
        cv = s.sol(m * lamb)[0]
        ca = lamb * np.exp(-m)
        near(cv / ca, want, 6e-3, (k, m))
        if k > 0:
            near(cv, particle(m * lamb, float(k), 1.0), 2e-4 * cv + 1e-6, (k, m))
        else:
            mills = norm.sf(m) / norm.pdf(m)  # rho=D=1：c=e^{x^2/2}∫_x^∞ e^{-s^2/2}
            near(cv, mills, 1e-4, m)
        bound = 1.0 / (np.e * (k + 1.0)) * lamb
        assert -1e-6 <= cv - ca <= bound + 1e-6, (k, m)
near(norm.sf(0) / norm.pdf(0), np.sqrt(PI / 2), 1e-12)
near(np.sqrt(PI / 2), 1.253, 5e-4)
for k, rh in ((5, .1), (0.3, 2.0), (100, 1.0)):
    s, lamb = grad(k, rh)
    xg = np.linspace(0, 10 * lamb, 500)
    e_ = s.sol(xg)[0] - lamb * np.exp(-xg / lamb)
    assert e_.min() > -1e-6 and e_.max() <= rh / (np.e * (k + rh)) * lamb + 1e-6
    assert np.all(np.diff(s.sol(xg)[0]) < 1e-9)  # 演習 C2 (1)
# 演習 C2 (2)：∫c=J/k（熱核の表示を x で積分すると 2∫phi=1）
k = 2.0
total = quad(lambda z: particle(z, k, 1.0), 0, 40, limit=200)[0]
near(total, 1 / k, 1e-3)
# (H4) を外す：h(0)=1,h'(0)=0 の解は増え続ける
s = solve_ivp(lambda s, y: [y[1], s * y[1] + 2 * y[0]], (0, 4), [1, 0], rtol=1e-9)
assert np.all(np.diff(s.y[0]) >= 0) and s.y[0, -1] > 10


# ---------- 先端の成長：固定座標の有限体積 ----------
def tip(cn_mode, T=2.0, n=200, Dg=0.5):
    Lt = lambda s: 1 + 0.5 * s
    xe = np.linspace(0, 1, n + 1)

    def rhs(s, m):
        ll = Lt(s)
        u = m * n / ll
        w = xe * 0.5  # 固定 xi の面が物質に対して動く速さ xi L'
        flux = np.zeros(n + 1)
        flux[1:-1] = -Dg * (u[1:] - u[:-1]) * n / ll - w[1:-1] * u[1:]
        # 右端：新しい組織が濃度 cn をもって入る
        cn = 0.0 if cn_mode == "zero" else u[-1]
        flux[-1] = -cn * 0.5
        return -(flux[1:] - flux[:-1])

    s = solve_ivp(rhs, (0, T), np.full(n, 1.0 / n), method="BDF", rtol=1e-9, atol=1e-12)
    return s.y[:, -1].sum(), s.y[:, -1] * n / Lt(T)


M, u = tip("zero")
near(M, 1.0, 1e-7)
assert u[-1] < 0.5 * u[0] + 0.5 and np.ptp(u) > 0.1
M, u = tip("same")
near(M, 2.0, 1e-6)
near(np.ptp(u), 0, 1e-6)
# 反例 (H5)：c=x、L=1+t、D=1：全体の変化 L L' は c_n=L で成り立つが先端の式は破れる
L_, Lp = 3.0, 1.0
near((lambda z: z**2 / 2)(L_ + 1e-6) - (L_**2 / 2), L_ * 1e-6, 1e-9)
assert 1.0 * 1.0 != (L_ - L_) * Lp
# ---------- 薄まりの項を落とすと量が L に比例 ----------
Lno = (np.diag(m2) + np.diag(np.ones(n2 - 1), 1) + np.diag(np.ones(n2 - 1), -1)) * n2**2
s = solve_ivp(lambda s, y: 0.3 * np.exp(-0.8 * s) * (Lno @ y),
              (0, 5), 1 + 0.5 * np.cos(PI * xs), method="BDF", rtol=1e-9, atol=1e-12)
near(np.exp(0.4 * 5) * s.y[:, -1].mean() / s.y[:, 0].mean(), np.exp(0.4 * 5), 1e-6)
# 演習 A2
near(6 * 1 / 3, 2, 1e-12)
# 演習 A1：alpha と発散
for al, div in ((0.5, True), (0.6, False)):
    v1, v2 = [quad(lambda y: np.exp((1 - 2 * al) * y), 0, np.log1p(T_))[0] for T_ in (1e4, 1e8)]
    assert (v2 / v1 > 1.5) == div

# ---------- 数値実験の出力と本文の数値 ----------
sim = json.loads((HERE / "ch07_sim_summary.json").read_text(encoding="utf-8"))
i = sim["i"]
assert i["coarse"]["mass_drift"] < 1e-13 * 2 and i["pass_a"] and i["pass_b"] and i["pass_c"]
for a_, b_ in zip(i["coarse"]["exact"], (0.3053, 0.0417)):
    near(a_, b_, 5e-5)
for a_, b_ in zip(i["coarse"]["ratio"], (0.3058, 0.0421)):
    near(a_, b_, 5e-5)
near(100 * i["coarse"]["err"][0], 0.15, 5e-3)
near(100 * i["coarse"]["err"][1], 1.0, 5e-2)
near(sim["ii"]["mass_factor"], 54.598, 5e-4)
assert sim["ii"]["diff"] < 5e-14 and sim["ii"]["passed"]
assert not sim["iii"]["passed"]
runs = sim["iii"]["runs"]
assert [r["formed"] for r in runs] == [50, 54, 53, 0, 0, 0]
assert [round(r["frac"], 2) for r in runs[:3]] == [0.86, 0.87, 0.87]
assert all(r["seq"] == [2, 4, 8] for r in runs[:3])
iv = {r["rho"]: r for r in sim["iv"]}
assert iv[0.001]["seq"] == [2, 4, 7, 8] and not iv[0.001]["passed"]
near(iv[0.001]["agree"], 0.885, 5e-4)
assert iv[0.01]["passed"]
near(iv[0.01]["agree"], 0.955, 5e-4)
for sd in (1, 2, 3):
    dat = np.loadtxt(HERE.parent / "figs" / f"ch07_n_r10s{sd}.dat", skiprows=1)
    assert dat[:, 2].max() < 0.002
    dat = np.loadtxt(HERE.parent / "figs" / f"ch07_n_r01s{sd}.dat", skiprows=1)
    km, kp = got[0.001]
    out = dat[(dat[:, 2] >= 0.1) & ~((km * dat[:, 0] / PI < dat[:, 1]) & (dat[:, 1] < kp * dat[:, 0] / PI))]
    assert np.all(out[:, 1] < km * out[:, 0] / PI)  # 外れは下端に追い越された側だけ
    if sd == 1:
        four = dat[(dat[:, 2] >= 0.1) & (dat[:, 1] == 4)]
        near(4 * PI / km, 28.2, 0.05)
        near(four[:, 0].max(), 29.1, 0.1)
for j, n_ in ((74, 2), (141, 4), (200, 8)):
    d_ = np.loadtxt(HERE.parent / "figs" / f"ch07_u_r01s1_{j}.dat", skiprows=1)
    z = d_[:, 1] - d_[:, 1].mean()
    assert np.count_nonzero(np.signbit(z[1:]) != np.signbit(z[:-1])) == n_
    near(d_[-1, 0], {74: 13, 141: 26, 200: 48}[j], 0.2)
print("check_ch07: all assertions passed")
