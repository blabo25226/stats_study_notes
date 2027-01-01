"""第7章の式と数値の検算。本文の式を別の方法（記号計算で方程式に代入、数値積分、差分の解）で確かめる。

使い方: python verify/check_ch07.py  （不一致があれば非0で終了）
"""
import sys

import numpy as np
import sympy as sp
from scipy.integrate import quad, solve_bvp, solve_ivp
from scipy.sparse import csc_matrix, diags, identity, kron
from scipy.sparse.linalg import spsolve
from scipy.special import erfc, jv

count = 0


def ok(cond, msg):
    global count
    count += 1
    if not cond:
        print("FAIL:", msg)
        sys.exit(1)


def close(a, b, rel=1e-6, abs_=1e-12):
    return abs(a - b) <= rel * abs(b) + abs_


y, z, t, x = sp.symbols("y z t x", real=True)
h, U, G, mu, rho, nu, R, r, V = sp.symbols("h U G mu rho nu R r V", positive=True)

# 重ね合わせの反例：和 (u1, V, 0) が要求する圧力勾配は可積分でない
u1 = G * y * (h - y) / (2 * mu)
u = sp.Matrix([u1, V])
adv = [u[0] * sp.diff(c, x) + u[1] * sp.diff(c, y) for c in u]
lap = [sp.diff(c, x, 2) + sp.diff(c, y, 2) for c in u]
px = sp.simplify(mu * lap[0] - rho * adv[0])   # dp/dx
py = sp.simplify(mu * lap[1] - rho * adv[1])
ok(sp.simplify(sp.diff(px, y) - sp.diff(py, x)) != 0, "superposition counterexample")
ok(sp.simplify(-px - (G + rho * V * G * (h - 2 * y) / (2 * mu))) == 0, "-dp/dx of sum")

# 板の間：差分で解いた解と式、流量、力、逆流の条件
def plates(Gv, Uv, hv=1.0, muv=1.0, n=400):
    d = hv / n
    yy = d * np.arange(n + 1)
    A = diags([np.ones(n - 2), -2 * np.ones(n - 1), np.ones(n - 2)], [-1, 0, 1], format="csc") / d**2
    b = -Gv / muv * np.ones(n - 1)
    b[-1] -= Uv / d**2
    w = np.concatenate([[0], spsolve(A, b), [Uv]])
    return yy, w


for Gv, Uv, hv, muv in [(3.0, 2.0, 0.7, 0.5), (-9.0, 1.0, 1.0, 1.0), (-1.9, 1.0, 1.0, 1.0), (-2.1, 1.0, 1.0, 1.0)]:
    yy, w = plates(Gv, Uv, hv, muv)
    f = Uv * yy / hv + Gv * yy * (hv - yy) / (2 * muv)
    ok(np.max(np.abs(w - f)) < 1e-8, "plate profile")
    ok(close(np.trapz(w, yy), Uv * hv / 2 + Gv * hv**3 / (12 * muv), 1e-4, 1e-4), "plate flux")
    ok(bool(w[1:-1].min() < -1e-9) == bool(Gv < -2 * muv * Uv / hv**2), "backflow criterion")
    d = yy[1]
    s0 = (-3 * w[0] + 4 * w[1] - w[2]) / (2 * d)
    sh = (3 * w[-1] - 4 * w[-2] + w[-3]) / (2 * d)
    ok(close(muv * (s0 - sh), Gv * hv, 1e-6), "force on plates")

# 円管：ODE を中心から数値で解く
Gv, muv, Rv = 7.0, 0.3, 1.4
sol = solve_ivp(lambda s, q: [q[1], -Gv / muv - q[1] / s], (1e-8, Rv), [Gv * Rv**2 / (4 * muv), 0.0], rtol=1e-11, atol=1e-13, dense_output=True)
ok(abs(sol.y[0, -1]) < 1e-6, "pipe wall value")
Q = quad(lambda s: 2 * np.pi * s * sol.sol(s)[0], 1e-8, Rv)[0]
ok(close(Q, np.pi * Rv**4 * Gv / (8 * muv), 1e-6), "Q")
ok(close(-muv * sol.y[1, -1], Gv * Rv / 2, 1e-6), "tau_w")
ok(close(Q / (np.pi * Rv**2), 0.5 * sol.sol(1e-8)[0], 1e-6), "mean=half center")
diss = muv * quad(lambda s: 2 * np.pi * s * sol.sol(s)[1] ** 2, 1e-8, Rv)[0]
ok(close(diss, Q * Gv, 1e-6), "dissipation = Q dP per length")
ok(close(0.9**4, 0.656, 1e-3) and close(0.9**-4, 1.52, 5e-3), "10 percent numbers")

# 例題
Rv, Lv, muv, nuv, dP = 1.0e-3, 1.0, 1.0e-3, 1.0e-6, 1.0e3
Q = quad(lambda s: 2 * np.pi * s * dP / Lv / (4 * muv) * (Rv**2 - s**2), 0, Rv)[0]
ub = Q / (np.pi * Rv**2)
ok(close(Q, 3.9e-7, 1e-2) and close(ub, 0.125, 1e-6) and close(2 * Rv * ub / nuv, 250, 1e-6), "example")

# 正方形の管：級数、差分、円管の式との比
k = np.arange(1, 400, 2, dtype=float)
M, N = np.meshgrid(k, k)
series = 64 / np.pi**6 * np.sum(1 / (M**2 * N**2 * (M**2 + N**2)))
n = 160
m = n - 1
D = diags([-np.ones(m - 1), 2 * np.ones(m), -np.ones(m - 1)], [-1, 0, 1], format="csc") * n**2
I = identity(m)
q_fd = spsolve(csc_matrix(kron(I, D) + kron(D, I)), np.ones(m * m)).sum() / n**2
ok(close(series, 0.03514, 2e-4) and close(q_fd, series, 2e-4), "square series vs FD")
ok(close(1 / (8 * np.pi), 0.0398, 2e-3) and close(series * 8 * np.pi, 0.88, 5e-3), "same area circle")
ok(close(series * 32, 1.12, 5e-3), "hydraulic diameter")

# ストークスの第1問題：熱核の数値積分、壁の力、運動量
nuv, Uv = 0.8, 1.3
for yv, tv in [(0.3, 0.5), (1.0, 2.0), (2.5, 1.0)]:
    K = lambda s: np.exp(-(yv - s) ** 2 / (4 * nuv * tv)) / np.sqrt(4 * np.pi * nuv * tv)
    w = Uv * (quad(K, -60, 0)[0] - quad(K, 0, 60, points=[yv])[0])
    ok(close(Uv + w, Uv * erfc(yv / (2 * np.sqrt(nuv * tv))), 1e-8), "erfc from heat kernel")
u_f = lambda yv, tv: Uv * erfc(yv / (2 * np.sqrt(nuv * tv)))
tv, e = 1.7, 1e-5
slope = (-3 * u_f(0, tv) + 4 * u_f(e, tv) - u_f(2 * e, tv)) / (2 * e)
ok(close(slope, -Uv / np.sqrt(np.pi * nuv * tv), 1e-5), "wall slope")
mom = quad(u_f, 0, 60, args=(tv,))[0]
imp = quad(lambda s: nuv * Uv / np.sqrt(np.pi * nuv * s), 0, tv)[0]
ok(close(mom, 2 * Uv * np.sqrt(nuv * tv / np.pi), 1e-7) and close(mom, imp, 1e-6), "momentum = impulse")
ok(close(erfc(1.8214), 0.01, 1e-3), "eta99")
for T, tv in [(1, 4e-3), (100, 4e-2)]:
    ok(close(2 * 1.8214 * np.sqrt(1e-6 * T), tv, 0.1), "thickness numbers")

# ストークスの第2問題：静止から差分で長く計算し、周期解に落ち着くことを確かめる。仕事と散逸
om, nuv = 2.0, 0.5
k = np.sqrt(om / (2 * nuv))
H, n = 14.0 / k, 700
d = H / n
m = n - 1
per = 2 * np.pi / om
steps = 200
dt = per / steps
A = diags([np.ones(m - 1), -2 * np.ones(m), np.ones(m - 1)], [-1, 0, 1], format="csc") * nuv / d**2
from scipy.sparse.linalg import splu

lu = splu(csc_matrix(identity(m) - dt / 2 * A))
B = identity(m) + dt / 2 * A
w = np.zeros(m)
for i in range(120 * steps):
    rhs = B @ w
    rhs[0] += dt / 2 * nuv / d**2 * (np.cos(om * i * dt) + np.cos(om * (i + 1) * dt))
    w = lu.solve(rhs)
yy = d * np.arange(1, n)
tv = 120 * per
ok(np.max(np.abs(w - np.exp(-k * yy) * np.cos(om * tv - k * yy))) < 5e-3, "Stokes 2nd periodic state")
muv, Uv = 1.7, 1.2
tt = np.linspace(0, per, 2001)
uf = lambda yv, s: Uv * np.exp(-k * yv) * np.cos(om * s - k * yv)
e = 1e-5
s0 = (-3 * uf(0, tt) + 4 * uf(e, tt) - uf(2 * e, tt)) / (2 * e)
work = np.trapz(-muv * s0 * uf(0, tt), tt) / per
dis = quad(lambda yv: muv * np.mean(((uf(yv + e, tt[:-1]) - uf(yv - e, tt[:-1])) / (2 * e)) ** 2), 0, 20 / k)[0]
ok(close(work, muv * k * Uv**2 / 2, 1e-4) and close(dis, work, 1e-4), "work = dissipation")
ok(np.max(np.abs(muv * s0 + np.sqrt(2) * muv * k * Uv * np.cos(om * tt + np.pi / 4))) < 1e-3, "wall stress phase")
ok(close(np.sqrt(2e-6 / (2 * np.pi)), 0.56e-3, 1e-2), "delta water 1Hz")

# 拍動流：複素の境界値問題を solve_bvp で解き、式と比べる
for alpha in (1.0, 4.0, 12.0):
    beta = alpha * np.exp(0.75j * np.pi)
    ok(close(abs(beta**2 + 1j * alpha**2), 0, 0, 1e-9), "beta^2")

    def rhs(s, q, a=alpha):
        # F'' + F'/s = i a^2 F - 1  (R=nu=rho=K=1, omega=a^2)。実部と虚部に分ける
        fr, fi, gr, gi = q
        return np.vstack([gr, gi, -a**2 * fi - 1.0, a**2 * fr])

    S = np.array([[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, -1, 0], [0, 0, 0, -1]], float)
    s = np.linspace(0, 1, 200)
    res = solve_bvp(rhs, lambda a_, b_: np.array([a_[2], a_[3], b_[0], b_[1]]), s, np.zeros((4, s.size)), S=S, tol=1e-9, max_nodes=100000)
    ok(res.success, "bvp")
    ss = np.linspace(0, 1, 11)
    F = (1 / (1j * alpha**2)) * (1 - jv(0, beta * ss) / jv(0, beta))
    ok(np.max(np.abs(res.sol(ss)[0] + 1j * res.sol(ss)[1] - F)) < 1e-6, "womersley profile")
    ok(np.all(np.diff(np.abs(jv(0, beta * ss) / jv(0, beta))) >= -1e-12), "|v| increasing")
    Qh = quad(lambda s_: 2 * np.pi * s_ * res.sol(s_)[0], 0, 1)[0] + 1j * quad(lambda s_: 2 * np.pi * s_ * res.sol(s_)[1], 0, 1)[0]
    Qf = np.pi / (1j * alpha**2) * (1 - 2 * jv(1, beta) / (beta * jv(0, beta)))
    ok(abs(Qh - Qf) < 1e-6 * abs(Qf), "flux formula")
    amp = abs(Qf) / (np.pi / 8)
    lag = -np.angle(Qf) * 180 / np.pi
    want = {1.0: (0.99, 9), 4.0: (0.35, 66), 12.0: (0.049, 83)}[alpha]
    ok(abs(amp - want[0]) < 0.006 and abs(lag - want[1]) < 0.6, f"amp lag {amp} {lag}")

# 極限
a = 1e-2
s = np.linspace(0, 1, 21)
F = (1 / (1j * a**2)) * (1 - jv(0, a * np.exp(0.75j * np.pi) * s) / jv(0, a * np.exp(0.75j * np.pi)))
ok(np.max(np.abs(F - (1 - s**2) / 4)) < 1e-4, "small alpha")
for a in (40.0, 80.0):
    b = a * np.exp(0.75j * np.pi)
    for sv in (0.5, 0.9):
        v = jv(0, b * sv) / jv(0, b)
        ok(close(abs(v), sv**-0.5 * np.exp(-a * (1 - sv) / np.sqrt(2)), 2e-2), "wall layer")
    Qf = np.pi / (1j * a**2) * (1 - 2 * jv(1, b) / (b * jv(0, b)))
    ok(close(abs(Qf) / (np.pi / 8), 8 / a**2, 5e-2), "8/alpha^2")
ok(close(1e-2 * np.sqrt(2 * np.pi * 1.2 / 3.3e-6), 15, 2e-2) and close(4e-6 * np.sqrt(2 * np.pi * 1.2 / 3.3e-6), 0.006, 2e-2), "alpha numbers")

# 演習
R_, L_, mu_, Q_ = 5e-4, 0.10, 1e-3, 1e-7
dp = Q_ / quad(lambda s_: 2 * np.pi * s_ / (4 * mu_ * L_) * (R_**2 - s_**2), 0, R_)[0]
ok(close(8 * mu_ * L_ * Q_ / (3.14 * R_**4), 408, 2e-3) and close(dp, 408, 2e-3), "A1 dp")
ok(close(dp / L_ * R_ / 2, 1.02, 5e-3) and close(Q_ / (3.14 * R_**2) * 2 * R_ / 1e-6, 127, 5e-3), "A1 tau Re")
ratio = 2 ** -0.25
ok(close(2 * ratio**4, 1.0) and close(0.5 / ratio**3, ratio) and close(ratio, 0.84, 2e-3), "A2")
ok(close((16 / 2), 8), "A2(3)")
de = np.sqrt(2e-6 / np.pi)
yv = de * np.log(10)
ok(close(de, 8.0e-4, 5e-3) and close(yv, 1.84e-3, 5e-3) and close(np.log(10) / np.pi, 0.733, 2e-3), "A3")
# B1
yy, w = plates(-6.0, 1.0)
ok(abs(np.trapz(w, yy)) < 1e-4 and close(w.min(), -1 / 3, 1e-4) and close(yy[w.argmin()], 1 / 3, 1e-2), "B1 profile")
dy_ = yy[1]
sh = (3 * w[-1] - 4 * w[-2] + w[-3]) / (2 * dy_)
ok(close(sh, 4, 1e-6) and close(np.sum((np.diff(w) / dy_) ** 2) * dy_, 4, 1e-4), "B1 power = dissipation")
# B2：境界値を差分で解いて重ね合わせの式と比べる
H, n, t1 = 12.0, 1200, 0.5
d = H / n
dt = 0.0025
m = n - 1
A = diags([np.ones(m - 1), -2 * np.ones(m), np.ones(m - 1)], [-1, 0, 1], format="csc") / d**2
lu = splu(csc_matrix(identity(m) - dt * A))  # 後退オイラー法
w = np.zeros(m)
for i in range(1, round(1.5 / dt) + 1):
    rhs = w.copy()
    rhs[0] += dt / d**2 * (1.0 if i * dt <= t1 + 1e-12 else 0.0)
    w = lu.solve(rhs)
yy = d * np.arange(1, n)
ex = erfc(yy / (2 * np.sqrt(1.5))) - erfc(yy / (2 * np.sqrt(1.5 - t1)))
ok(np.max(np.abs(w - ex)) < 5e-3, "B2 superposition")
ok(close(np.sum(w) * d, 2 * (np.sqrt(1.5) - np.sqrt(1.0)) / np.sqrt(np.pi), 1e-2), "B2 momentum")
ok((w[0] - 0) / d > 0 and close(w[0] / d, (1 / np.sqrt(1.0) - 1 / np.sqrt(1.5)) / np.sqrt(np.pi), 2e-2), "B2 wall stress")
# B3：楕円管（格子の外を0とした差分と、式の比較）
aa, bb = 1.5, 0.8
cc = aa**2 * bb**2 / (2 * (aa**2 + bb**2))
ya, za = sp.symbols("ya za")
uu = cc * (1 - ya**2 / aa**2 - za**2 / bb**2)
ok(abs(float(sp.diff(uu, ya, 2) + sp.diff(uu, za, 2)) + 1) < 1e-12, "B3 equation")
from scipy.integrate import dblquad

Qe = dblquad(lambda zz, yy_: cc * (1 - yy_**2 / aa**2 - zz**2 / bb**2), -aa, aa,
             lambda yy_: -bb * np.sqrt(1 - yy_**2 / aa**2), lambda yy_: bb * np.sqrt(1 - yy_**2 / aa**2))[0]
ok(close(Qe, np.pi * aa**3 * bb**3 / (4 * (aa**2 + bb**2)), 1e-6), "B3 Q")
ok(close(Qe / (np.pi * (aa * bb) ** 2 / 8), 2 * aa * bb / (aa**2 + bb**2), 1e-6), "B3 ratio")
# C1：円管で定常+振動の時間発展を解き、仕事=散逸=定常分+振動分
alpha = 3.0
om = alpha**2
n = 200
dr = 1.0 / n
rr = dr * np.arange(n)
lo = [1 / dr**2 - 1 / (2 * rr[j] * dr) for j in range(1, n)]
up = [4 / dr**2] + [1 / dr**2 + 1 / (2 * rr[j] * dr) for j in range(1, n - 1)]
main = [-4 / dr**2] + [-2 / dr**2] * (n - 1)
A = diags([lo, main, up], [-1, 0, 1], format="csc")
steps = 400
dt = 2 * np.pi / om / steps
lu = splu(csc_matrix(identity(n) - dt / 2 * A))
B = identity(n) + dt / 2 * A
Gf = lambda s_: 1.0 + 5.0 * np.cos(om * s_)
w = (1 - rr**2) / 4
P = W = 0.0
rf = dr * (np.arange(n) + 0.5)
Nper = 20
for i in range(Nper * steps):
    new = lu.solve(B @ w + dt / 2 * (Gf(i * dt) + Gf((i + 1) * dt)))
    if i >= (Nper - 1) * steps:
        mid = (w + new) / 2
        gm = (Gf(i * dt) + Gf((i + 1) * dt)) / 2
        P += gm * np.sum(2 * np.pi * rr * mid) * dr / steps
        full = np.append(mid, 0.0)
        W += np.sum(2 * np.pi * rf * (np.diff(full) / dr) ** 2) * dr / steps
    w = new
beta = alpha * np.exp(0.75j * np.pi)
Qosc = 5 * np.pi / (1j * om) * (1 - 2 * jv(1, beta) / (beta * jv(0, beta)))
pred = np.pi / 8 + 5 * Qosc.real / 2
ok(close(P, W, 5e-3) and close(P, pred, 5e-3) and Qosc.real > 0, f"C1 {P} {W} {pred}")
# 有界性を外した反例：熱方程式を満たし、板の条件を保ち、非有界
tt_, yy_s, om_, nu_, C_ = sp.symbols("tt yy om nu C", positive=True)
k_ = sp.sqrt(om_ / (2 * nu_))
extra = C_ * (sp.exp(k_ * yy_s) * sp.cos(om_ * tt_ + k_ * yy_s) - sp.exp(-k_ * yy_s) * sp.cos(om_ * tt_ - k_ * yy_s))
ok(sp.simplify(sp.diff(extra, tt_) - nu_ * sp.diff(extra, yy_s, 2)) == 0 and sp.simplify(extra.subs(yy_s, 0)) == 0, "2nd problem counterexample")
w1 = C_ * yy_s * tt_ ** sp.Rational(-3, 2) * sp.exp(-yy_s**2 / (4 * nu_ * tt_))
ok(sp.simplify(sp.diff(w1, tt_) - nu_ * sp.diff(w1, yy_s, 2)) == 0, "1st problem counterexample")
ok(sp.simplify(w1.subs(yy_s, sp.sqrt(nu_ * tt_)) - C_ * sp.sqrt(nu_) * sp.exp(-sp.Rational(1, 4)) / tt_) == 0, "1st blow-up")

# 第4章の例との対応、入口の長さの目安
ok(close(2e-3 * 250 / 4, 0.125) and close(1e-3 * 127 / 4, 0.032, 1e-2), "entrance estimate")

# 壁の近くの山（分布の図の説明）
for alpha in (4.0, 12.0):
    beta = alpha * np.exp(0.75j * np.pi)
    ss = np.linspace(0, 1, 201)
    uu = (4 / (1j * alpha**2) * (1 - jv(0, beta * ss) / jv(0, beta))).real
    ok(uu.max() > uu[0] + 1e-3 and ss[uu.argmax()] > 0.5, "near-wall hump")

# 演習 B4
for R_, a_want in ((2e-4, 0.501), (1e-2, 25.1)):
    ok(close(R_ * np.sqrt(2 * 3.14 / 1e-6), a_want, 2e-3), "B4 alpha")
for a_ in (0.501, 25.1):
    b = a_ * np.exp(0.75j * np.pi)
    ratio_ = (1 - 2 * jv(1, b) / (b * jv(0, b))) / (1j * a_**2 / 8)
    if a_ < 1:
        ok(abs(ratio_ - (1 - 1j * a_**2 / 6)) < a_**4 / 10, "B4 expansion")
        ok(close(-np.angle(ratio_), a_**2 / 6, 1e-2) and close(a_**2 / 6 / 6.28, 6.7e-3, 1e-2), "B4 lag")
    else:
        amp_ = abs(ratio_)
        ok(close(amp_, 8 / a_**2, 7e-2) and close(8 / 628, 0.0127, 1e-2), "B4 large alpha")
print(f"all {count} checks passed")
