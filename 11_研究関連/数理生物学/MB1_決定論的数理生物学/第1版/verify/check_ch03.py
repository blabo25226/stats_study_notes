"""MB1 第3章の本文と演習の数値・恒等式・反例を確かめる。不一致なら非0で終わる。

式を写して微分するだけにせず、数値積分・固有値計算・総当たりの初期値・差分でも同じ結論になることを見る。
乱数は固定したシードの一様乱数を「恒等式を当てる点」の生成にだけ使う。
"""
import math
import sys

import numpy as np

fails = []


def check(name, cond):
    if not cond:
        fails.append(name)
        print("NG", name)


def rk4(f, z, h):
    k1 = f(z)
    k2 = f(z + 0.5 * h * k1)
    k3 = f(z + 0.5 * h * k2)
    k4 = f(z + h * k3)
    return z + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6


def flow(f, z0, h, T):
    z = np.array(z0, float)
    for _ in range(int(round(T / h))):
        z = rk4(f, z, h)
    return z


def jac(f, z, e=1e-6):
    z = np.array(z, float)
    n = len(z)
    return np.array([(f(z + e * np.eye(n)[j]) - f(z - e * np.eye(n)[j])) / (2 * e)
                     for j in range(n)]).T


rng = np.random.default_rng(20261231)

# ---- ロトカ・ヴォルテラ
AL, BE, GA, DE = 1.0, 0.5, 0.5, 0.25
lv = lambda z: np.array([z[0] * (AL - BE * z[1]), z[1] * (-GA + DE * z[0])])
H = lambda x, y: DE * x - GA * math.log(x) + BE * y - AL * math.log(y)
phi = lambda x: DE * (x - 2) - GA * math.log(x / 2)
psi = lambda y: BE * (y - 2) - AL * math.log(y / 2)
k = phi(4)
check("k=0.153", abs(k - 0.1534) < 5e-4)
check("xmin", abs(phi(0.813) - k) < 5e-4 and abs(phi(0.81) - 0.154) < 1e-3)
check("ymin ymax", abs(psi(1.08) - 0.156) < 5e-4 and abs(psi(1.09) - 0.152) < 5e-4
      and psi(1.09) < k < psi(1.08) and abs(psi(3.32) - k) < 5e-4)
z = np.array([4.0, 2.0])
xs, ys = [], []
for _ in range(20000):
    z = rk4(lv, z, 0.001)
    xs.append(z[0])
    ys.append(z[1])
check("orbit range", abs(min(xs) - 0.813) < 5e-3 and abs(max(xs) - 4) < 1e-3
      and abs(min(ys) - 1.09) < 1e-2 and abs(max(ys) - 3.32) < 1e-2)
check("period lin", abs(2 * math.pi / math.sqrt(AL * GA) - 8.886) < 1e-3)
check("A1 period", abs(2 * math.pi / math.sqrt(0.75) - 7.26) < 0.01)
check("Euler step example", abs((H(4, 2.1) - H(4, 2)) - (0.05 - math.log(1.05))) < 1e-12
      and abs(0.05 - math.log(1.05) - 0.0012) < 2e-4)
for _ in range(2000):
    x, y = rng.uniform(0.1, 8, 2)
    h = rng.uniform(1e-4, 0.3)
    xp, yp = x * (1 + h * (AL - BE * y)), y * (1 + h * (DE * x - GA))
    if xp > 0 and yp > 0:
        check("Euler H increases", H(xp, yp) >= H(x, y) - 1e-12)
# 周期の下界 T >= log(ymax/ymin)/gamma
check("T lower bound", 9.230 >= math.log(3.32 / 1.09) / GA)

# 密度の効果
eps = 0.05
dens = lambda z: np.array([z[0] * (AL - eps * z[0] - BE * z[1]), z[1] * (-GA + DE * z[0])])
ev = np.linalg.eigvals(jac(dens, [2, 1.8]))
check("dens eig", abs(ev[0].real + 0.05) < 1e-5 and abs(abs(ev[0].imag) - 0.669) < 1e-3)
check("decay factor", abs(math.exp(-0.05 * 2 * math.pi / 0.669) - 0.625) < 3e-3)
for x0 in ([6, 2], [0.2, 0.3], [1, 6]):
    check("dens converges", np.linalg.norm(flow(dens, x0, 0.05, 400) - [2, 1.8]) < 1e-4)
crit = (math.sqrt(3) - 1) / 2
for e_, spiral in ((crit - 0.02, True), (crit + 0.02, False)):
    f = lambda z: np.array([z[0] * (AL - e_ * z[0] - BE * z[1]), z[1] * (-GA + DE * z[0])])
    ev = np.linalg.eigvals(jac(f, [2, (AL - 2 * e_) / BE]))
    check("spiral threshold", (abs(ev[0].imag) > 1e-6) == spiral)

# ---- ローゼンツワイグ・マッカーサー
def rm(b, d, kap):
    return lambda z: np.array([z[0] * (1 - z[0] / kap) - z[0] * z[1] / (1 + z[0]),
                               z[1] * (b * z[0] / (1 + z[0]) - d)])


def rm_log(b, d, kap):
    return lambda w: np.array([1 - math.exp(w[0]) / kap - math.exp(w[1]) / (1 + math.exp(w[0])),
                               b * math.exp(w[0]) / (1 + math.exp(w[0])) - d])


for kap, ys_, re, im in ((2.5, 1.2, -0.05, 0.545), (4.0, 1.5, 0.0625, 0.609)):
    ev = np.linalg.eigvals(jac(rm(2, 1, kap), [1, ys_]))
    check("rm eig", abs(ev[0].real - re) < 1e-5 and abs(abs(ev[0].imag) - im) < 1e-3)
ev = np.linalg.eigvals(jac(rm(2, 1, 3), [1, 4 / 3]))
check("hopf period", abs(2 * math.pi / abs(ev[0].imag) - 10.9) < 0.05 and abs(ev[0].real) < 1e-6)
# 第1リヤプノフ係数 a=-1/(4κ) を、時間を変えた系の1周の戻り写像から独立に確かめる
KC = 3.0
tc = lambda z: np.array([z[0] * ((1 - z[0] / KC) * (1 + z[0]) - z[1]), z[1] * (z[0] - 1)])
om = math.sqrt(4 / 3)


def return_radius(r):
    # (u,w)=(x-1,(y-4/3)/ω) の正の u 軸から1周して戻る半径
    z = np.array([1 + r, 4 / 3])
    h = 2e-3
    t = 0.0
    while True:
        zn = rk4(tc, z, h)
        t += h
        if t > 1 and z[1] < 4 / 3 <= zn[1] and zn[0] > 1:
            s = (4 / 3 - z[1]) / (zn[1] - z[1])
            return z[0] + s * (zn[0] - z[0]) - 1
        z = zn


for r in (0.05, 0.1):
    a_num = (return_radius(r) - r) / (2 * math.pi / om) / r ** 3
    check("lyapunov coefficient", abs(a_num - (-1 / (4 * KC))) < 0.012)
    print("a_num", r, a_num, -1 / (4 * KC))

# 捕捉領域（補題）: 5つの辺のすべての点で内向き。x*<κ の全体で使うので κ<=1+2x* の場合と C を大きくした場合も見る。
# 下の辺の y は非常に小さいので、座標は (log x, log y) のまま扱う。
def trap(b, d, kap, scale):
    xst = d / (b - d)
    x2 = (xst + kap) / 2
    q = lambda x: (1 - x / kap) * (1 + x)
    m = min(1, q(x2))
    C = scale * (b * kap * (1 + 1 / (4 * d)) + kap + 1)
    sig = 2 / ((b - d) * xst)
    c1 = math.log(xst / 2) - sig * C
    nu = 4 * (b - d) * xst / m
    logeta = math.log(m / 2) + nu * (c1 - math.log(x2))

    def g(lx, ly):
        x, y = math.exp(lx), math.exp(ly)
        return [x - kap, b * x + y - C, c1 + sig * y - lx, logeta - ly,
                logeta + nu * math.log(x2) - ly - nu * lx]

    def dg(lx, ly):
        x, y = math.exp(lx), math.exp(ly)
        px = 1 - x / kap - y / (1 + x)
        py = b * x / (1 + x) - d
        return [x * px, b * x * px + y * py, sig * y * py - px, -py, -py - nu * px]

    lxs = np.concatenate([np.linspace(c1, math.log(kap), 400), np.log(np.linspace(kap / 400, kap, 400))])
    pts = []
    for lx in lxs:
        x = math.exp(lx)
        pts.append((3, lx, logeta))
        pts.append((4, lx, logeta + nu * (math.log(x2) - lx)))
        pts.append((1, lx, math.log(C - b * x)))
    for y in np.concatenate([np.geomspace(1e-12, C, 400), np.linspace(C / 400, C, 400)]):
        pts.append((2, c1 + sig * y, math.log(y)))
        pts.append((0, math.log(kap), math.log(y)))
    count = [0] * 5
    for i, lx, ly in pts:
        if max(g(lx, ly)) > 1e-9:
            continue
        count[i] += 1
        check(f"trap inward g{i+1} b={b} kap={kap} scale={scale}", dg(lx, ly)[i] < 0)
    check(f"trap all sides b={b} kap={kap}: {count}", min(count) > 20)
    check("eq inside", max(g(math.log(xst), math.log(q(xst)))) < 0)


for b, d, kap in ((2, 1, 4.0), (3, 1, 3.0), (1.2, 1, 20.0), (2, 1, 1.8), (2, 1, 3.0), (2, 1, 1.2)):
    for scale in (1.0, 5.0):
        trap(b, d, kap, scale)

# 大域収束（デュラックの関数 y^{s-1}(1+x)/x の発散の恒等式）
for _ in range(500):
    d = rng.uniform(0.2, 2)
    b = d + rng.uniform(0.2, 2)
    xst = d / (b - d)
    kap = rng.uniform(xst, 1 + 2 * xst)
    s = (4 * xst - kap + 1) / ((b - d) * kap)
    x, y = rng.uniform(0.2, 3, 2)

    def Bf(x, y):
        B = y ** (s - 1) * (1 + x) / x
        return np.array([B * x * ((1 - x / kap) - y / (1 + x)), B * y * (b * x / (1 + x) - d)])

    e = 1e-6
    div = (Bf(x + e, y)[0] - Bf(x - e, y)[0] + Bf(x, y + e)[1] - Bf(x, y - e)[1]) / (2 * e)
    rhs = -2 * y ** (s - 1) / (kap * x) * ((x - xst) ** 2 + xst * (xst - (kap - 1) / 2))
    check("dulac identity", abs(div - rhs) < 1e-5 * (1 + abs(rhs)) and rhs <= 0)
for kap in (2.2, 2.6, 2.9):
    for x0 in ([0.1, 2.0], [2.4, 0.2], [4.0, 3.0]):
        z = flow(rm(2, 1, kap), x0, 0.1, 1500)
        check(f"rm global kap={kap}", np.linalg.norm(z - [1, 2 * (1 - 1 / kap)]) < 1e-3)
# 境目 κ=1+2x* では収束が遅い（代数的）ので、距離が減り続けることを見る
dist = [np.linalg.norm(flow(rm(2, 1, 3.0), [2.0, 0.5], 0.1, T) - [1, 4 / 3]) for T in (250, 1000, 4000)]
check("rm global at boundary", dist[0] > 1.5 * dist[1] > 2.25 * dist[2] and dist[2] < 0.1)

# A4
f = lambda z: np.array([z[0] * (1 - 0.2 * z[0] - 0.5 * z[1]), z[1] * (-0.75 + 0.25 * z[0])])
ev = np.linalg.eigvals(jac(f, [3, 0.8]))
check("A4", np.linalg.norm(f(np.array([3, 0.8]))) < 1e-12 and abs(ev[0].real + 0.3) < 1e-5
      and abs(abs(ev[0].imag) - math.sqrt(0.21)) < 1e-5)
check("A4 limit", np.allclose(flow(f, [1, 3], 0.05, 200), [3, 0.8], atol=1e-6))

# 本文の数値: 周期（x(0)=4,16, y(0)=2）、表 tab:03-rich、ホップ分岐の半径、滞在時間


def lv_period(x0, h=0.002):
    z, t = np.array([x0, 2.0]), 0.0
    while True:
        zn = rk4(lv, z, h)
        t += h
        if t > 1 and z[1] < 2 <= zn[1] and zn[0] > 2:
            return t - h + h * (2 - z[1]) / (zn[1] - z[1])
        z = zn


check("period 4", abs(lv_period(4.0) - 9.23) < 0.005)
check("period 16", abs(lv_period(16.0) - 14.7) < 0.06)


def cycle(kap, T_trans, T_obs, h):
    f = rm_log(2, 1, kap)
    w = np.log([1.3, (1 - 1 / kap) * 2])
    for _ in range(int(T_trans / h)):
        w = rk4(f, w, h)
    xs, ys = [], []
    for _ in range(int(T_obs / h)):
        w = rk4(f, w, h)
        xs.append(math.exp(w[0]))
        ys.append(math.exp(w[1]))
    return min(xs), min(ys), max(xs)


for kap, want in ((4.0, (0.153, 0.219, 3.14)), (6.0, (0.0147, 0.0205, 5.66)), (10.0, (1.2e-4, 1.7e-4, 9.95))):
    got = cycle(kap, 150, 60, 0.01)
    print("rich", kap, got)
    for g_, w_, tol in zip(got, want, (0.04, 0.04, 0.005)):
        check(f"table rich kap={kap} {w_}", abs(g_ / w_ - 1) < tol)
lo, _, hi = cycle(3.02, 2500, 30, 0.05)
print("hopf half width", (hi - lo) / 2)
check("hopf half width 0.2003", abs((hi - lo) / 2 - 0.2003) < 5e-4)

f = lambda p: 1 - np.exp(p) - 1.6 * np.roll(np.exp(p), -1) - 0.6 * np.roll(np.exp(p), 1)
w, h, dom, sw = np.log([0.5, 0.3, 0.2]), 0.02, None, []
for i in range(int(1500 / h)):
    w = rk4(f, w, h)
    j = int(np.argmax(w))
    if dom is not None and j != dom:
        sw.append(i * h)
    dom = j
res = np.diff(sw)
print("residence", res[0], res[8], res[14])
check("residence", abs(res[0] - 8.2) < 0.1 and abs(res[8] - 29) < 1 and abs(res[14] - 267) < 2)
check("residence ratio", abs(res[1] / res[0] - 1.04) < 0.02 and abs(res[14] / res[13] - 1.49) < 0.01)

# 共存点がない場合・大域収束
for kap, target in ((0.8, (0.8, 0.0)), (1.0, (1.0, 0.0)), (1.8, (1.0, 2 * (1 - 1 / 1.8))),
                    (2.0, (1.0, 1.0))):
    f = rm(2, 1, kap)
    for x0 in ([0.1, 2.0], [3.0, 0.3]):
        T = 3000 if kap == 1.0 else 600
        z = flow(f, x0, 0.1, T)
        tol = 2e-2 if kap == 1.0 else 1e-4
        check(f"rm limit kap={kap}", np.linalg.norm(z - target) < tol)

# ホップ: 半径
check("radius", abs(math.sqrt(2 * 1 * 0.02) - 0.2) < 1e-12)
# A3
for kap, stable, ys_ in ((1.5, True, 1.0), (3.0, False, 1.25)):
    ev = np.linalg.eigvals(jac(rm(3, 1, kap), [0.5, ys_]))
    check("A3", np.all(ev.real < 0) == stable and np.linalg.norm(rm(3, 1, kap)(np.array([0.5, ys_]))) < 1e-12)

# ---- 競争
def comp(a, b, rho=1.0):
    return lambda z: np.array([z[0] * (1 - z[0] - a * z[1]), rho * z[1] * (1 - z[1] - b * z[0])])


grid = [(x, y) for x in (0.05, 0.4, 1.0, 1.7) for y in (0.05, 0.4, 1.0, 1.7)]
for a, b, rho, targets in ((0.6, 0.6, 1.0, [(0.625, 0.625)]), (0.6, 1.6, 0.5, [(1, 0)]),
                           (1.6, 0.6, 2.0, [(0, 1)]), (1.6, 1.6, 1.0, [(1, 0), (0, 1), (1 / 2.6, 1 / 2.6)]),
                           (1.3, 2.0, 0.7, [(1, 0), (0, 1)])):
    for z0 in grid:
        z = flow(comp(a, b, rho), z0, 0.1, 500)
        check(f"comp {a},{b}", min(np.linalg.norm(z - np.array(t)) for t in targets) < 1e-4)
check("A2", np.allclose([100 * 6 / 7, 80 * 5 / 14], [600 / 7, 200 / 7]))
z = flow(comp(0.4, 0.75, 0.5), (0.3, 0.3), 0.1, 500)
check("A2 limit", np.allclose(z, [6 / 7, 5 / 14], atol=1e-5))
check("saddle det", abs((1 / 2.6) ** 2 * (1 - 1.6 ** 2) + 0.231) < 1e-3)

# ---- メイ・レナード
def ml(a, b):
    return lambda x: x * (1 - x - a * np.roll(x, -1) - b * np.roll(x, 1))


for _ in range(500):
    a, b = rng.uniform(0.1, 3, 2)
    x = rng.uniform(0.01, 2, 3)
    S, P = x.sum(), x.prod()
    e = 1e-6
    f = ml(a, b)(x)
    xp, xm = x + e * f, x - e * f
    lhs = (math.log(xp.prod() / xp.sum() ** 3) - math.log(xm.prod() / xm.sum() ** 3)) / (2 * e)
    rhs = -(a + b - 2) / (2 * S) * sum((x[i] - x[j]) ** 2 for i, j in ((0, 1), (0, 2), (1, 2)))
    check("W identity", abs(lhs - rhs) < 1e-6 * (1 + abs(rhs)))
    Q = x[0] * x[1] + x[0] * x[2] + x[1] * x[2]
    check("S identity", abs(f.sum() - (S - S * S + (2 - a - b) * Q)) < 1e-10)
ev = np.linalg.eigvals(jac(ml(1.6, 0.6), np.ones(3) / 3.2))
ev = sorted(ev, key=lambda v: v.real)
check("ml eig", abs(ev[0] + 1) < 1e-5 and abs(ev[2].real - 0.03125) < 1e-5 and abs(abs(ev[2].imag) - 0.2706) < 1e-3)
z = flow(ml(1.2, 0.5), [0.5, 0.3, 0.2], 0.05, 800)
check("a+b<2 converges", np.allclose(z, 1 / 2.7, atol=1e-4))
z = flow(ml(1.5, 1.2), [0.9, 0.05, 0.02], 0.05, 200)
check("b>1 converges to e1", np.allclose(z, [1, 0, 0], atol=1e-4))
z = flow(ml(1.5, 0.5), [0.5, 0.3, 0.2], 0.01, 100)
check("a+b=2 S->1, W const", abs(z.sum() - 1) < 1e-6 and abs(z.prod() / z.sum() ** 3 - 0.03 / 1.0) < 1e-6)
# 固有ベクトル (-a/(2-b),1)
a, b = 1.6, 0.6
J = np.array([[-1, -a], [0, 1 - b]])
v = np.array([-a / (2 - b), 1])
check("eigvec", np.allclose(J @ v, (1 - b) * v))

# ---- 雑音: 自己共分散とスペクトル
lam, w = 0.2, 1.0
s = np.linspace(-150, 150, 600001)
c = np.exp(-lam * np.abs(s)) * np.cos(w * s) / (2 * lam)
for fr in (0.0, 0.7, 1.0, 2.0):
    num = np.trapz(c * np.cos(fr * s), s)
    exact = 0.5 * (1 / (lam ** 2 + (fr - w) ** 2) + 1 / (lam ** 2 + (fr + w) ** 2))
    check("spectrum", abs(num - exact) < 1e-3)
for ratio, peak in ((0.55, False), (0.62, True)):
    w = ratio
    fr = np.linspace(0, 3, 30001)
    S = 1 / (1 + (fr - w) ** 2) + 1 / (1 + (fr + w) ** 2)
    check("peak condition", (fr[S.argmax()] > 1e-3) == peak)

# ---- 演習 C3
al, be, ga, de, ep, mu = 2.0, 1.0, 0.5, 1.0, 0.3, 0.7
x_ = (al * mu + be * ga) / (ep * mu + be * de)
y_ = (al * de - ep * ga) / (ep * mu + be * de)
f = lambda z: np.array([z[0] * (al - ep * z[0] - be * z[1]), z[1] * (-ga + de * z[0] - mu * z[1])])
check("C3 eq", np.linalg.norm(f(np.array([x_, y_]))) < 1e-12)
check("C3 conv", np.linalg.norm(flow(f, [3, 0.1], 0.02, 200) - [x_, y_]) < 1e-6)
# B1: 面積
h, al, be, ga, de = 0.1, 1.0, 0.5, 0.5, 0.25


def symp(z):
    p, q = z
    p1 = p + h * (al - be * math.exp(q))
    return np.array([p1, q + h * (-ga + de * math.exp(p1))])


check("B1 area", abs(np.linalg.det(jac(symp, [0.7, 0.3])) - 1) < 1e-6)

print("checks done; failures:", len(fails))
sys.exit(1 if fails else 0)
