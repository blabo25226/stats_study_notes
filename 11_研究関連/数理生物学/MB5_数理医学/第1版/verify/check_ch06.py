"""第6章の本文・演習の式と数値を、本文の式を写すのとは別の方法（数値積分・総当たり・固有ベクトル・
最小二乗の多点出発・投与の逐次計算）で確かめる。不一致があれば非0で終わる。"""
import numpy as np
from scipy.integrate import solve_ivp, quad
from scipy.linalg import expm
from scipy.optimize import brentq, least_squares

rng = np.random.default_rng(6)
TOL = dict(rtol=1e-11, atol=1e-13, method="DOP853")


def sol(f, y0, t):
    r = solve_ivp(f, (0, t[-1]), np.atleast_1d(y0).astype(float), t_eval=t, **TOL)
    assert r.success
    return r.y


def close(a, b, tol=1e-6):
    a, b = np.asarray(a, float), np.asarray(b, float)
    assert np.all(np.abs(a - b) <= tol * (1 + np.abs(b))), (a, b)


def c_oral(t, D, ka, ke, W):
    return D * ka / (W * (ka - ke)) * (np.exp(-ke * t) - np.exp(-ka * t))


t = np.linspace(0, 30, 30001)

# ---- (1) 1区画: 行列指数と総当たりの最大点・求積
for trial in range(8):
    ka, ke, V = rng.uniform(0.1, 2, 3) * [1, 1, 10]
    FD = 80.0
    if trial == 0:
        ka = ke = 0.4
    M = np.array([[-ka, 0], [ka, -ke]])
    ts = np.linspace(0.3, 20, 7)
    ref = np.array([(expm(M * s) @ [FD, 0])[1] / V for s in ts])
    form = FD * ka / V * ts * np.exp(-ka * ts) if ka == ke else c_oral(ts, FD, ka, ke, V)
    close(form, ref)
    grid = np.linspace(0, 60, 600001)
    vals = FD * ka / V * grid * np.exp(-ka * grid) if ka == ke else c_oral(grid, FD, ka, ke, V)
    tm = 1 / ke if ka == ke else np.log(ka / ke) / (ka - ke)
    close(grid[vals.argmax()], tm, 2e-4)
    close(vals.max(), FD / V * np.exp(-ke * tm), 1e-7)
    if min(ka, ke) > 0.2:
        f = (lambda s: FD * ka / V * s * np.exp(-ka * s)) if ka == ke else (lambda s: c_oral(s, FD, ka, ke, V))
        close(quad(f, 0, np.inf)[0], FD / (V * ke), 1e-7)
# 本文の例
g = np.linspace(0, 20, 2000001)
v = c_oral(g, 100, 1.0, 0.2, 10)
close(round(g[v.argmax()], 3), 2.012, 1e-6)
close(round(v.max(), 2), 6.69, 1e-6)
close(quad(lambda s: c_oral(s, 100, 1.0, 0.2, 10), 0, np.inf)[0], 50)

# ---- (2) 入れ替え: 無雑音データを多数の出発点から当てはめ、見つかる解が2つだけ
obs = np.linspace(0.2, 20, 60)
y = c_oral(obs, 100, 1.0, 0.2, 10)
found = []
for _ in range(60):
    x0 = np.log(rng.uniform([0.05, 0.05, 0.5], [3, 3, 30]))
    r = least_squares(lambda u: c_oral(obs, 100, *np.exp(u)) - y, x0, ftol=1e-14, xtol=1e-14, gtol=1e-14)
    if np.sum(r.fun ** 2) < 1e-18:
        p = np.round(np.exp(r.x), 5)
        if not any(np.allclose(p, q, rtol=1e-3) for q in found):
            found.append(p)
assert len(found) == 2, found
close(sorted(p[0] for p in found), [0.2, 1.0], 1e-4)
close(sorted(p[2] for p in found), [2.0, 10.0], 1e-4)
close(found[0][1] * found[0][2], found[1][1] * found[1][2], 1e-4)
close(np.log(2) / 0.2, 3.466, 1e-3)
assert round(np.log(2) / 0.05, 1) == 13.9

# ---- (3) 2区画: 固有値・固有ベクトルから係数を作り、逆の式へ往復
for _ in range(200):
    D, V1, k10, k12, k21 = rng.uniform(0.05, 3, 5) * [50, 5, 1, 1, 1]
    M = np.array([[-(k10 + k12), k21], [k12, -k21]])
    w, U = np.linalg.eig(M)
    order = np.argsort(w.real)
    w, U = w.real[order], U.real[:, order]
    coef = np.linalg.solve(U, [D, 0]) * U[0] / V1
    (al, be), (A, B) = -w, coef
    assert al > k21 > be > 0 and al > k10 > be and A > 0 and B > 0
    K21 = (A * be + B * al) / (A + B)
    close([D / (A + B), K21, al * be / K21, al + be - K21 - al * be / K21], [V1, k21, k10, k12], 1e-7)
    close(A / al + B / be, D / (V1 * k10))
w = np.linalg.eigvals([[-1.6, 0.5], [1.2, -0.5]])
close(sorted(-w.real), [0.1, 2.0])
A = 100 / 10 * (2 - 0.5) / 1.9
close([round(A, 2), round(10 - A, 2)], [7.89, 2.11], 1e-9)
assert round(np.log(2) / 0.1, 1) == 6.9 and round(np.log(2) / 0.4, 1) == 1.7


# ---- (4) 反復投与: 投与ごとに状態へ加えて逐次計算する
def repeat(M, jump, tau, n):
    x = np.zeros(len(jump))
    P = expm(np.array(M) * tau)
    for _ in range(n - 1):
        x = P @ (x + jump)
    return x + jump


tau, ke, ka, V, D = 8.0, 0.2, 1.0, 10.0, 100.0
Mo = [[-ka, 0], [ka, -ke]]
kap = D * ka / (V * (ka - ke))
for s in (0.0, 1.5, 7.9):
    brute = (expm(np.array(Mo) * s) @ repeat(Mo, [D / V, 0], tau, 80))[1]
    closed = kap * (np.exp(-ke * s) / (1 - np.exp(-ke * tau)) - np.exp(-ka * s) / (1 - np.exp(-ka * tau)))
    close(brute, closed, 1e-9)
# 蓄積係数と到達割合
q = np.exp(-ke * tau)
for n in (1, 3, 10):
    x = repeat([[-ke]], [D / V], tau, n)[0]
    close(x / (D / V / (1 - q)), 1 - q ** n, 1e-10)
close(round(1 / np.log10(2), 2), 3.32, 1e-12)
assert round(2 / np.log10(2), 2) == 6.64
# 90% に最初に達する投与回数 N = ceil(log10/(ke tau))
for k_, tau_ in ((0.1, 12.0), (0.2, 3.0), (0.05, 5.0), (1.0, 7.0)):
    N = int(np.ceil(np.log(10) / (k_ * tau_)))
    assert 1 - np.exp(-k_ * N * tau_) >= 0.9 > 1 - np.exp(-k_ * (N - 1) * tau_)
# 負荷投与: 静注は最初から定常、経口は最初の間隔の s=0 で 0
x = D / V / (1 - q)
for n in range(5):
    close(x, D / V / (1 - q), 1e-12)
    x = x * q + D / V
assert c_oral(0.0, D, ka, ke, V) == 0 and c_oral(tau, D, ka, ke, V) > 0

# ---- (5) 飽和する消失
Vm, Km = 2.0, 5.0
g = lambda c: Vm * c / (Km + c)
for C0, auc in ((10, 50), (20, 150)):
    te = np.linspace(0, 120, 2001)
    c = sol(lambda s, z: -g(z), C0, te)[0]
    close(Km * np.log(C0 / c[:600]) + C0 - c[:600], Vm * te[:600], 1e-7)
    assert np.all(c <= C0 * np.exp(C0 / Km) * np.exp(-Vm * te / Km) + 1e-9)
    r = solve_ivp(lambda s, z: [-g(z[0]), z[0]], (0, 400), [C0, 0], **TOL)
    close(r.y[1, -1], auc)
# 点滴
for R in (0.5, 1.5):
    c = sol(lambda s, z: R - g(z), 0.0, np.array([0, 2000.0]))[0, -1]
    close(c, Km * R / (Vm - R))
c = sol(lambda s, z: Vm - g(z), 0.0, np.array([0, 1000.0, 4000.0]))[0]
close(Km * c[1:] + c[1:] ** 2 / 2, Vm * Km * np.array([1000.0, 4000.0]))
assert sol(lambda s, z: 2.5 - g(z), 0.0, np.array([0, 500.0]))[0, -1] > 200


def flow(c, tau, extra=0.0):
    return sol(lambda s, z: -g(z) - extra * z, c, np.array([0, tau]))[0, -1]


for c in (0.5, 3, 20, 200):
    h = 1e-4
    dp = (flow(c + h, 6) - flow(c - h, 6)) / (2 * h)
    assert 0 < dp < 1
    close(dp, g(flow(c, 6)) / g(c), 1e-5)
    assert c - flow(c, 6) < 12
# 不動点をODEの写像から直接探す
for d, tau_ in ((6, 6.0), (10, 6.0), (5, 5.0)):
    root = brentq(lambda x: flow(x + d, tau_) - x, 1e-9, 2000, xtol=1e-12)
    close(root, d / np.expm1((Vm * tau_ - d) / Km), 1e-7)
    r = solve_ivp(lambda s, z: [-g(z[0]), z[0]], (0, tau_), [root + d, 0], **TOL)
    close(r.y[1, -1], d * (Km + root + d / 2) / Vm, 1e-7)
assert round(6 / np.expm1(1.2), 2) == 2.59 and round(11.5 / np.expm1(0.1)) == 109
x = 0.0
for _ in range(60):
    y_ = flow(x + 10, 5.0)
    assert y_ > x  # d = Vm*tau では増え続ける（平方根の速さ）
    x = y_
assert x > 60
x5 = 5 / np.expm1(1.0)
close(round(x5, 2), 2.91, 1e-12)
assert round(5 * (Km + x5 + 2.5) / 2, 1) == 26.0 and round(5 * (Km + x5 + 2.5) / 2 / 18.75, 2) == 1.39
# 並行消失: どの d でも収束
for d in (1.0, 30.0, 200.0):
    x = 0.0
    for _ in range(60):
        x = flow(x + d, 6.0, extra=0.1)
    close(flow(x + d, 6.0, extra=0.1), x, 1e-8)


# ---- (6) 遅れの補題・効果区画・間接反応
def lag(u, k, te):
    return sol(lambda s, z: k * (u(s) - z), 0.0, te)[0]


te = np.linspace(0, 80, 40001)
for _ in range(6):
    a1, a2, k = rng.uniform(0.2, 2, 3)
    u = (lambda s, a=a1, b=a2: s ** a * np.exp(-b * s))  # 単峰、頂点 a/b
    yv = lag(u, k, te)
    i = yv.argmax()
    assert te[i] > a1 / a2
    close(yv[i], u(te[i]), 1e-3)
    big = u(te) > 1e-6  # それより小さい所は積分の丸め誤差に埋もれる
    big[0] = False
    assert np.sum(np.diff(np.sign(u(te[big]) - yv[big])) != 0) == 1
yv = lag(lambda s: 1 + np.exp(-2 * s), 1.0, np.linspace(0, 10, 101))
close(yv, 1 - np.exp(-2 * np.linspace(0, 10, 101)), 1e-8)


def bottom(C0):
    I = lambda s: 0.9 * C0 * np.exp(-0.2 * s) / (1 + C0 * np.exp(-0.2 * s))
    yv = lag(I, 0.3, te)
    tb = te[yv.argmax()]
    # 別法: 求積の式の微分が0になる点
    F = lambda s: I(s) - quad(lambda r: 0.3 * np.exp(-0.3 * (s - r)) * I(r), 0, s, epsabs=1e-12)[0]
    close(brentq(F, 0.5, 60), tb, 1e-3)
    return tb


tbs = [bottom(c) for c in (1, 10, 100)]
print("indirect response bottom times:", [round(float(x), 2) for x in tbs])
close([round(float(x), 1) for x in tbs], [4.9, 7.4, 11.3], 1e-9)
# 効果区画の最大時刻は投与量によらない（本文の図の値と演習A3）
Cc = lambda s: c_oral(s, 100, 1.0, 0.2, 10)
tc = np.linspace(0, 40, 40001)
ce = lag(Cc, 0.3, tc)
close(tc[lag(lambda s: 7 * Cc(s), 0.3, tc).argmax()], tc[ce.argmax()], 2e-3)
E = 100 * ce / (3 + ce)
up = brentq(lambda s: Cc(s) - 3, 1e-6, 2)
down = brentq(lambda s: Cc(s) - 3, 2, 30)
eu, ed = np.interp([up, down], tc, E)
print("C=3 times", round(up, 2), round(down, 2), "effects", round(float(eu), 1), round(float(ed), 1),
      "Ce peak", round(float(tc[ce.argmax()]), 2), round(float(ce.max()), 2))
assert 0.3 < up < 0.45 and 6.9 < down < 7.3 and 3 < eu < 7 and 54 < ed < 60
assert 5.2 < tc[ce.argmax()] < 5.8 and 4.1 < ce.max() < 4.5
# 閾値を超える時間: 格子の総当たり
gt = np.linspace(0, 100, 1000001)


def T(D, k=0.2, V=10.0, Cth=2.0):
    return np.sum(D / V * np.exp(-k * gt) >= Cth) * (gt[1] - gt[0])


close(T(200) - T(100), np.log(2) / 0.2, 1e-3)
close(T(500), 2 * T(100), 1e-3)
assert T(50) > 2 * T(25) and abs(T(80) - 2 * T(40)) < 1e-2 and T(200) < 2 * T(100)
# 平均の有効性
h = lambda c: c / (1 + c)
for _ in range(100):
    c = rng.uniform(0, rng.uniform(0.1, 50), 40)
    assert h(c).mean() <= h(c.mean()) + 1e-15
    m, d_ = c.mean(), c - c.mean()
    close(h(c), h(m) + d_ / (1 + m) ** 2 - d_ ** 2 / ((1 + m) ** 2 * (1 + c)), 1e-12)
a = 8.0
ebar = quad(lambda s: h(a * 0.5 ** s), 0, 1)[0]
cbar = quad(lambda s: a * 0.5 ** s, 0, 1)[0]
assert round(ebar, 3) == 0.848 and round(float(h(cbar)), 3) == 0.852

# ---- (7) 標的に結合する薬: 標的の総量が一定、準定常の根
kon, koff, kint, ksyn, ke_ = 1.3, 0.7, 0.4, 0.8, 0.2
kdeg = kint
QT = ksyn / kdeg


def tm(s, z):
    C, Q, Z = z
    b = kon * C * Q
    return [-ke_ * C - b + koff * Z, ksyn - kdeg * Q - b + koff * Z, b - (koff + kint) * Z]


r = sol(tm, [5.0, QT, 0.0], np.linspace(0, 20, 50))
close(r[1] + r[2], QT, 1e-8)
KM = (koff + kint) / kon
for CT in (0.1, 2.0, 30.0):
    z = brentq(lambda Z: kon * (CT - Z) * (QT - Z) - (koff + kint) * Z, 0, min(CT, QT))
    b = QT + CT + KM
    close(z, (b - np.sqrt(b * b - 4 * QT * CT)) / 2, 1e-9)

# ---- (8) 個体差: 入れ替えは対数の座標で1次変換
Tm = np.array([[0, 1, 0], [1, 0, 0], [-1, 1, 1]], float)
for _ in range(50):
    u = rng.normal(0, 1, 3)
    p, p2 = np.exp(u), np.exp(Tm @ u)
    if abs(p[0] - p[1]) > 0.05:
        close(c_oral(obs, 100, *p2), c_oral(obs, 100, *p), 1e-8)
S = Tm @ np.diag([0.3, 0.2, 0.1]) @ Tm.T
close(S[0, 2], 0.2, 1e-12)  # 変換後の対角でない成分 = Var(log ke)
close(S[1, 2], -0.3, 1e-12)  # もう1つは -Var(log ka)

# ---- 例題と追加の例
assert round(150 / 3, 6) == 50 and round(5 * np.exp(-1), 2) == 1.84 and round(10 * np.log(5), 1) == 16.1
gg = np.linspace(0, 60, 600001)
close(12.5 * (np.exp(-0.2 * gg) - np.exp(-gg)), c_oral(gg, 100, 1.0, 0.2, 10), 1e-9)
close(12.5 * (np.exp(-0.2 * gg) - np.exp(-gg)), c_oral(gg, 100, 0.2, 1.0, 2), 1e-9)
M2 = [[-1.6, 0.5], [1.2, -0.5]]
hi = repeat(M2, [100.0, 0], 12.0, 60)
lo = expm(np.array(M2) * 12) @ hi
assert round(hi[0] / 10, 1) == 10.9 and round(lo[0] / 10, 2) == 0.91
for C0, th in ((1, 1.98), (50, 14.2)):
    tt = np.linspace(0, 40, 400001)
    cc = sol(lambda s, z: -g(z), C0, tt)[0]
    assert abs(tt[np.argmax(cc <= C0 / 2)] - th) < 0.02 * th
d0 = brentq(lambda d: flow(10 + d, 6.0) - 10, 1, 11.9)
assert 8.8 < d0 < 8.9
assert round(6 * (5 + 6 / np.expm1(1.2) + 3) / 2, 1) == 31.8
close([round(float(d / np.expm1((12 - d) / 5)), 1) for d in (10, 11.9)], [20.3, 589.1], 1e-9)
for D_, want in ((80, 2.88), (100, 3.99), (200, 7.46)):
    assert abs(T(D_, Cth=4.5) - want) < 0.01
assert T(40, Cth=4.5) == 0
k0 = 0.5
tt = np.linspace(0, 30, 300001)
for C0 in (1.0, 40.0):
    ce_ = lag(lambda s, C0=C0: C0 * np.exp(-0.2 * s), k0, tt)
    close(tt[ce_.argmax()], np.log(k0 / 0.2) / (k0 - 0.2), 1e-3)
h2 = lambda c: c * c / (1 + c * c)
assert (h2(0) + h2(0.5)) / 2 > h2(0.25)
partial = [sum(1 / (1 + j * 8.0) for j in range(n)) for n in (10 ** 3, 10 ** 6)]
assert partial[1] - partial[0] > 0.8  # 10^3 倍の項数で log(10^3)/8 ほど増え続ける

# ---- 局所と大域、速い交換、外挿、平均の曲線
def jac(p):
    h = 1e-6
    return np.array([(c_oral(obs, 100, *(p + h * e)) - c_oral(obs, 100, *(p - h * e))) / (2 * h)
                     for e in np.eye(3)]).T


for p_ in ((1.0, 0.2, 10.0), (0.2, 1.0, 2.0)):
    assert np.linalg.svd(jac(np.array(p_)), compute_uv=False)[-1] > 1e-2
k10, rho = 0.4, 2.4
for k21, tol in ((1e2, 2e-2), (1e4, 2e-4)):
    M = np.array([[-(k10 + rho * k21), k21], [rho * k21, -k21]])
    for s_ in (0.5, 3.0):
        close((expm(M * s_) @ [100, 0])[0] / 10, 100 / (10 * 3.4) * np.exp(-k10 * s_ / 3.4), tol)
q_ = np.exp(-2.4)
assert round(float(q_), 4) == 0.0907 and round(float(11.5 * q_ / (1 - q_)), 2) == 1.15
assert 94 < 11.5 / np.expm1(0.1) / (11.5 * q_ / (1 - q_)) < 96
for k1, k2 in rng.uniform(0.05, 2, (50, 2)):
    tt = np.linspace(0.1, 10, 20)
    assert np.all((np.exp(-k1 * tt) + np.exp(-k2 * tt)) / 2 >= np.exp(-(k1 + k2) / 2 * tt) - 1e-15)

# ---- 演習の数値
close(round(np.exp(-1.2), 4), 0.3012, 1e-12)
x = 0.0
for _ in range(60):
    x = (x + 8.0) * np.exp(-0.1 * 12)
assert round(x + 8, 2) == 11.45 and round(x, 2) == 3.45
assert round(200 / 2.5 / 12, 2) == 6.67 and round(np.log(2) / 0.1, 2) == 6.93
gg = np.linspace(0, 20, 2000001)
v = c_oral(gg, 120, 0.6, 0.2, 20)
assert round(float(gg[v.argmax()]), 2) == 2.75 and round(float(v.max()), 2) == 3.46
close(v, c_oral(gg, 120, 0.2, 0.6, 20 / 3), 1e-9)
ts = np.linspace(0.05, 40, 200)
yy = 6 * np.exp(-1.5 * ts) + 2 * np.exp(-0.1 * ts)
r = sol(lambda s, z: [-(1 / 3 + 49 / 60) * z[0] + 0.45 * z[1], 49 / 60 * z[0] - 0.45 * z[1]],
        [80, 0], np.r_[0, ts])
close(r[0, 1:] / 10, yy, 1e-8)
print("check_ch06: OK")
