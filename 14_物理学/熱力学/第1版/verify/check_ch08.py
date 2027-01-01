"""第8章の検算。本文と解答の数値、有限の反例、恒等式を確かめる。乱数は使わない。

使い方: python verify/check_ch08.py   （不一致があれば AssertionError で非0終了）

定数の出典: k_B、N_A、e は SI の定義値。水と OH- の値は CODATA Key Values（公開されている表）。
ATP の標準値 -32.49 kJ/mol は第4章の表（Alberty 1994 の値から計算したもの）。
砂糖水の浸透圧の測定値はペッファーの値で、van 't Hoff (1887) を紹介する公開教材から写した。
神経の細胞の濃度は Gerstner ら (2014) の2.1節。水の体膨張率 2.6e-4 /K は概数。
細胞の ATP/ADP = 10、リン酸 10 mM、演習の値は、本文で仮定した値。
"""
import itertools
import math

import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp
from scipy.linalg import expm
from scipy.optimize import brentq, minimize_scalar

KB, NA, QE = 1.380649e-23, 6.02214076e23, 1.602176634e-19
R = KB * NA
log, exp, sqrt = math.log, math.exp, math.sqrt
count = 0


def digit(x, text, what):
    """x が、本文に書いた値 text と、最後の桁まで合う（差が最後の桁の半分以下）"""
    global count
    m, _, e = text.partition("e")
    half = 0.5 * 10.0 ** (int(e or 0) - len(m.partition(".")[2]))
    assert abs(x - float(text)) <= half * (1 + 1e-9), f"{what}: {x} は、本文の {text} と最後の桁が合わない"
    count += 1


def near(x, y, rel, what):
    global count
    assert abs(x - y) <= rel * abs(y), f"{what}: {x} != {y}"
    count += 1


def ok(cond, what):
    global count
    assert cond, what
    count += 1


def zero(e, what):
    r = sp.simplify(sp.expand_log(sp.expand(e), force=True))
    ok(r == 0, f"{what}: {r}")


# ---------- 8.1〜8.3節：言葉の数、理想混合 ----------
digit(QE, "1.602e-19", "電気素量"); digit(0.1 * 342, "34.2", "砂糖 0.10 mol の質量（g）")
near(1000 / 18, 55, 0.02, "水の濃度（mol/L）"); digit(1000 / 18 / 1e-7, "6e8", "水が何個に1組分かれているか")
T, p, k, c0, v0 = sp.symbols("T p k c0 v0", positive=True)
n = sp.symbols("n0:3", positive=True)
gs = [sp.Function(f"g{i}")(T, p) for i in range(3)]
Nt = sum(n)
G = sum(n[i] * (gs[i] + k * T * sp.log(n[i] / Nt)) for i in range(3))
for i in range(3):
    zero(sp.diff(G, n[i]) - gs[i] - k * T * sp.log(n[i] / Nt), "mu_i = g_i + kT log x_i")
zero(sum(n[i] * sp.diff(G, n[i]) for i in range(3)) - G, "オイラーの関係式")
dn = sp.symbols("dn0:3")
zero(sum(n[i] * sum(sp.diff(G, n[i], n[j]) * dn[j] for j in range(3)) for i in range(3)), "sum N_i dmu_i = 0")
H = G - T * sp.diff(G, T)
zero(H - sum(n[i] * (gs[i] - T * sp.diff(gs[i], T)) for i in range(3)), "H に log x_i の項がない")
pi = sp.symbols("p_i", positive=True)  # 気体：mu0(T) + kT log p_i を、x_i と c_i で書く
m0, cc, x = sp.symbols("m0 c_c x", positive=True)
zero(m0 + k * T * sp.log(cc * k * T) - (m0 + k * T * sp.log(p) + k * T * sp.log(c0 * k * T / p) + k * T * sp.log(cc / c0)),
     "気体の mu° に p が残らない")
digit(R * 298.15 / 1e3, "2.479", "RT(298.15)"); digit(R * 298 / 1e3, "2.48", "RT(298)")
digit(R * 298.15 * log(10) / 1e3, "5.71", "RT log10"); digit(log(10), "2.30", "log10")

# ---------- 8.4節：G(xi) の最小、反例 ----------
xi = sp.symbols("xi", positive=True)
nu = (-1, -2, 1)  # A + 2B -> C と、変わらない成分
Ni = [3 - xi, 5 - 2 * xi, 1 + xi, sp.Integer(2)]
Ntot = sum(Ni)
Gx = sum(q * sp.log(q / Ntot) for q in Ni)
d2 = sum(sp.Integer(a) ** 2 / q for a, q in zip(nu, Ni)) - sp.Integer(sum(nu)) ** 2 / Ntot
zero(sp.diff(Gx, xi, 2) - d2, "G'' の式")
fd2 = sp.lambdify(xi, d2)
ok(all(fd2(t) > 0 for t in np.linspace(-0.99, 2.49, 300)), "G''>0")
fd1 = sp.lambdify(xi, sp.diff(Gx, xi))
ok(fd1(-1 + 1e-9) < -15 and fd1(2.5 - 1e-9) > 15, "端で傾きが -∞、+∞")
f3 = lambda t: -log(3) * t + t * log(t) + (1 - t) * log(1 - t)
near(minimize_scalar(f3, bounds=(1e-9, 1 - 1e-9), method="bounded", options={"xatol": 1e-10}).x, 0.75, 1e-6, "図8.2 の最小点 3/4")
digit(f3(0.75), "-1.3863", "図8.2 の最小値"); digit(f3(0.13), "-0.529", "図8.2 の接点")
digit(-log(3) + log(0.13 / 0.87), "-3.0", "図8.2 の接線の傾き")
reg = lambda t: t * log(t) + (1 - t) * log(1 - t) + 3 * t * (1 - t)
dreg = lambda t: log(t / (1 - t)) + 3 * (1 - 2 * t)
ok(dreg(0.5) == 0 and 4 - 6 < 0, "chi=3：x=1/2 は極大")
r1 = brentq(dreg, 0.01, 0.3); digit(r1, "0.071", "最小点（左）"); digit(1 - r1, "0.929", "最小点（右）")
ok(reg(r1) < reg(0.5) and abs(reg(r1) - reg(1 - r1)) < 1e-12 and reg(r1) < min(reg(t) for t in np.linspace(1e-6, 1 - 1e-6, 2001)) + 1e-5, "2つとも最小")

# ---------- 8.5節：質量作用の法則、水、ATP、ファントホッフの式 ----------
# 薄い溶液の誤差が x_s に比例すること。A <-> B + C、溶質の体積 v_i は溶媒の 3, 1, 5 倍
err = []
for xs in (1e-2, 1e-3, 1e-4):
    # 溶質の割合 (a, b, b)：x_b^2/x_a = Kx と、a + 2b = xs
    Kx = 1e-3
    b = brentq(lambda b: b * b - Kx * (xs - 2 * b), 0, xs / 2); a = xs - 2 * b
    V = (1 - xs) + 3 * a + 1 * b + 5 * b  # N = 1, v0 = 1
    err.append(((b / V) ** 2 / (a / V) / Kx - 1) / xs)
ok(all(abs(e) < 5 for e in err) and abs(err[1] - err[2]) < 0.05 * abs(err[2]), "質量作用の法則の誤差は O(x_s)")
digit(0.1 / 55.4, "0.0018", "0.1 M の溶質の割合")
RT = R * 298.15 / 1e3
dH = 0 + (-230.015) - (-285.830); dS = 0 + (-10.90) - 69.95  # H+ は約束で 0
digit(dH, "55.815", "水 ΔH°"); digit(dS, "-80.85", "水 ΔS°")
dG = dH - 298.15 * dS / 1e3
digit(dG, "79.92", "水 ΔG°"); digit(-dG / RT, "-32.24", "log K")
Kw = exp(-dG / RT); digit(Kw, "1.0e-14", "Kw"); digit(sqrt(Kw), "1.0e-7", "イオンの濃度")
digit(Kw * 1e6, "1.0e-8", "c°=1 mM の K"); digit(RT * log(1e6), "34.2", "ΔG° の減り")
digit(100 * (1 - 0.99705), "0.3", "mol/kg と mol/L の差（%）、水の密度 0.99705")
g0 = -32.49
Q = 0.1 * 0.010
digit(RT * log(Q), "-17.1", "RT log Q"); digit(-32.5 - 17.1, "-49.6", "ATP ΔG"); digit(g0 + RT * log(Q), "-49.6", "ATP ΔG")
near(49.6 / RT, 20, 0.01, "20 kT"); Ka = exp(-g0 / RT); digit(Ka, "4.9e5", "ATP の K"); digit(Ka / Q, "5e8", "平衡からの隔たり")
digit(log(Ka) / log(10), "5.692", "図8.4 の横の位置"); digit(RT * log(10), "5.708", "図8.4 の傾き")
digit(1 / 298.15 - 1 / 310.15, "1.298e-4", "1/T の差")
lnr = 55815 / 8.314 * (1 / 298.15 - 1 / 310.15); digit(lnr, "0.871", "log K の増え"); digit(exp(lnr), "2.4", "倍率")
digit(Kw * exp(lnr), "2.4e-14", "310.15 K の K"); digit(sqrt(Kw * exp(lnr)), "1.5e-7", "体温のイオン")
digit(100 * 2 * 2.6e-4 / (dH * 1e3 / (R * 298.15 ** 2)), "0.7", "膨張の補正（%）")
gA, gB = sp.Function("gA")(T), sp.Function("gB")(T)
Kx = sp.exp(-(2 * gB - gA) / (k * T)); vT = sp.Function("v")(T)
h = lambda q: q - T * sp.diff(q, T)
dHs = 2 * h(gB) - h(gA)
zero(sp.diff(sp.log(Kx), T) - dHs / (k * T ** 2), "ファントホッフの式")
zero(sp.diff(sp.log(Kx) - sp.log(c0 * vT), T) - dHs / (k * T ** 2) + sp.diff(vT, T) / vT, "溶液：右辺に -alpha sum nu")
zero(sp.diff(sp.log(Kx) - sp.log(c0 * k * T / p), T) - (dHs - k * T) / (k * T ** 2), "気体：ΔH - (sum nu) kT")

# ---------- 8.6節：浸透圧 ----------
digit(100 * R * 298, "2.5e5", "0.10 M の浸透圧"); digit(100 * R * 298 / (1e3 * 9.8), "25", "水柱（m）")
per = [q / w for w, q in zip((1, 2, 2.74, 4, 6), (535, 1016, 1518, 2082, 3075))]
digit(min(per), "508", "濃度で割った値の最小"); digit(max(per), "554", "同じく最大")
cal = 10 / 342 * 1e3 * R * 288
digit(cal, "7.0e4", "1% の計算値"); digit(cal / 133.322, "525", "mm"); digit(100 * (535 - cal / 133.322) / 535, "2", "差（%）")
for xs in (1e-2, 1e-3):
    ok(abs(-log(1 - xs) / xs - 1) < 0.6 * xs, "log の展開")

# ---------- 8.7節：ネルンストの式 ----------
Vt = lambda t: 1e3 * KB * t / QE
digit(Vt(298), "25.7", "kT/e(298)"); digit(Vt(310), "26.7", "kT/e(310)"); digit(log(5 / 140), "-3.33", "log(5/140)")
digit(Vt(310) * log(5 / 140), "-89", "K+"); digit(log(28), "3.3", "図8.6"); digit(Vt(298) * log(10), "59", "10倍の電位差")

# ---------- 8.8節：ミカエリス・メンテン、輪 ----------
s_, KM = sp.symbols("s K_M", positive=True)
vel = s_ / (KM + s_)
digit(float((vel.subs(s_, KM / 5) / vel.subs(s_, KM / 10))), "1.83", "s=KM/10"); digit(float(vel.subs(s_, 20 * KM) / vel.subs(s_, 10 * KM)), "1.05", "s=10KM")
rng = [0.3, 1.0, 2.0, 5.0]


def stat(K):  # 定常分布（K[i][j] は i から j への率）
    A = np.array(K, float).T
    A -= np.diag(A.sum(axis=0))
    M = np.vstack([A, np.ones(3)])
    return np.linalg.lstsq(M, np.array([0, 0, 0, 1.0]), rcond=None)[0]


for mu in ((0.0, 0.7, -0.4), (0.0, -2.0, 1.0)):  # 共通の mu から作った率は、輪の条件をみたす
    B = {(0, 1): 1.3, (1, 2): 0.6, (0, 2): 2.1}
    K = np.zeros((3, 3))
    for (i, j), b in B.items():
        K[i, j], K[j, i] = b * exp(mu[i]), b * exp(mu[j])
    near(K[0, 1] * K[1, 2] * K[2, 0], K[1, 0] * K[2, 1] * K[0, 2], 1e-12, "輪の条件")
    q = stat(K); ok(all(abs(q[i] * K[i, j] - q[j] * K[j, i]) < 1e-12 for i, j in B), "詳細釣り合い")
near(exp(49.6 / RT), 5e8, 0.05, "ATP で回る輪の、積の比")

# ---------- 演習 A ----------
R3 = 8.314
RT3 = R3 * 310 / 1e3; F = 9.649e4
digit(RT3, "2.577", "RT(310)"); digit(RT3 * log(10), "5.93", "A2(1)"); digit(RT3 * log(20), "7.7", "A2(2)"); digit(log(20), "2.996", "log20")
digit(300 * R3 * 310, "7.7e5", "A3"); digit(300 * R3 * 310 / 9.8e3, "79", "A3（m）")
Vm = R3 * 310 / F * 1e3
digit(Vm, "26.7", "A4"); eK, eN = Vm * log(5 / 140), Vm * log(145 / 10)
digit(eK, "-89", "A4 K+"); digit(eN, "71", "A4 Na+"); digit(-70 - eK, "19", "A4(2)"); digit(-70 - eN, "-141", "A4(2)")

# ---------- 演習 B ----------
al = sp.symbols("alpha", positive=True)
zero((2 * al / (1 + al)) ** 2 / ((1 - al) / (1 + al)) - 4 * al ** 2 / (1 - al ** 2), "B1(1)")
digit(sqrt(0.16 / 4.16), "0.20", "B1(2)"); digit(sqrt(1.6 / 5.6), "0.53", "B1(2)")
a3 = brentq(lambda a: (2 * a) ** 2 / ((1 - a) * (10 + a)) - 0.16, 0, 0.999)
near(4.16 * a3 ** 2 + 1.44 * a3, 1.6, 1e-9, "B1(3) の方程式"); digit(a3, "0.47", "B1(3)")
near(a3, (-1.44 + sqrt(2.0736 + 26.624)) / 8.32, 1e-9, "B1(3) の解")
RT2 = R3 * 298 / 1e3
digit(-RT2 * log(1e8), "-46", "B2(1)"); digit(-RT2 * log(0.1), "5.7", "B2(1)")
y = (110 - sqrt(2100)) / 2
near((50 - y) ** 2, 10 * y, 1e-9, "B2(3)"); digit(y, "32.1", "B2(3)"); digit(y / 50, "0.64", "theta"); digit(50 - y, "17.9", "付いていない P"); digit(50 / 60, "0.83", "誤った値")
near((50 - y) / (10 + 50 - y), y / 50, 1e-9, "theta = c_P/(K_d+c_P)"); digit(10e-9 * NA * 1e-15, "6.0", "B2(4)")
di = 1 / 288 - 1 / 308
digit(di, "2.255e-4", "B3"); h3 = -R3 * log(4) / di; digit(h3 / 1e3, "-51.1", "B3(1)")
near(log((1 / 16e-9) / (1 / 4e-9)), -h3 / R3 * (1 / 308 - 1 / 288), 1e-9, "B3 の式の符号")
g3 = -R3 * 288 * log(2.5e8); digit(log(2.5e8), "19.34", "B3(2)"); digit(g3 / 1e3, "-46.3", "B3(2)")
s3 = (h3 - g3) / 288; digit(s3, "-17", "B3(2) ΔS°"); digit(R3 * log(55), "33.3", "B3(3)"); digit(s3 + R3 * log(55), "17", "B3(3)")
f7 = F * 0.070 / 1e3; digit(f7, "6.75", "B4 電位の分")
na, kk = RT3 * log(14.5) + f7, RT3 * log(28) - f7
digit(na, "13.65", "B4 Na+"); digit(kk, "1.83", "B4 K+"); w4 = 3 * na + 2 * kk
digit(w4, "44.6", "B4(1)"); digit(w4 - 50, "-5.4", "B4(2)"); near(w4 / 50, 0.90, 0.02, "約90%")
lq = (32 - w4) / RT3; digit(lq, "-4.89", "B4(3)"); digit(exp(lq), "7.5e-3", "B4(3) Q"); digit(0.010 / exp(lq), "1.3", "B4(3)")
k1, k1m, k2, k2m, s, P, eT = sp.symbols("k1 k1m k2 k2m s P e_T", positive=True)
D = k1m + k2 + k1 * s + k2m * P
e_, x_ = (k1m + k2) * eT / D, (k1 * s + k2m * P) * eT / D
zero(e_ + x_ - eT, "B5 合計"); zero(k1 * e_ * s + k2m * P * e_ - (k1m + k2) * x_, "B5 ES が一定")
zero(k2 * x_ - k2m * P * e_ - eT * (k1 * k2 * s - k1m * k2m * P) / D, "B5(1)")
zero(vel.subs(s_, 2 * s_) / vel - 2 * (KM + s_) / (KM + 2 * s_), "B5(4)")

# ---------- 演習 C1：2つの反応の例（A<->B、2B<->C）で、最小点がすべての反応の条件をみたす ----------
nus = np.array([[-1, 1, 0, 0], [0, -2, 1, 0]], float)
N0 = np.array([3.0, 1.0, 0.5, 2.0]); gg = np.array([0.3, -0.5, -2.0, 0.0]); Mm = np.array([1.0, 1, 2, 5])
ok(np.allclose(nus @ Mm, 0), "質量の保存")


def newton(z):
    for _ in range(200):
        Nn = N0 + z @ nus
        gr = nus @ (gg + np.log(Nn / Nn.sum()))
        He = nus @ (np.diag(1 / Nn) - 1 / Nn.sum()) @ nus.T
        st = np.linalg.solve(He, gr); t = 1.0
        while np.any(N0 + (z - t * st) @ nus <= 0):
            t /= 2
        z = z - 0.5 * t * st if t < 1 else z - st
    return z


zs = [newton(np.array(z0)) for z0 in ((0.0, 0.0), (2.5, 0.2), (-0.9, -0.4), (1.0, 0.9))]
ok(all(np.allclose(z, zs[0], atol=1e-9) for z in zs), "どこから始めても同じ最小点")
Nn = N0 + zs[0] @ nus; X = Nn / Nn.sum()
ok(np.all(Nn > 0) and np.allclose(np.prod(X ** nus, axis=1), np.exp(-nus @ gg), rtol=1e-9), "すべての反応の質量作用の法則")
He = np.diag(1 / N0) - 1 / N0.sum()
ok(abs(N0 @ He @ N0) < 1e-12, "bm delta = N では2階微分が 0")

# ---------- 演習 C2：ドナン平衡 ----------
c, w = 150.0, 20.0
cp, cm = sqrt(c * c + w * w / 4) + w / 2, sqrt(c * c + w * w / 4) - w / 2
near(cp * cm, c * c, 1e-12, "c+c-=c^2"); near(cp - cm, w, 1e-12, "電荷")
digit(cp, "160.3", "c+"); digit(cm, "140.3", "c-"); digit(-Vm * log(cp / c), "-1.8", "Δφ")
dc = 2 + cp + cm - 2 * c; digit(dc, "2.67", "粒の濃度の差"); digit(dc * R3 * 310, "6.9e3", "圧力の差"); digit(2 * R3 * 310, "5.2e3", "RT c_X")
digit(100 * (dc / 2 - 1), "33", "差（%）")
near(sqrt(4 * 1e6 + 1) - 2e3, 1 / 4e3, 1e-6, "c>>w の極限"); near(sqrt(4e-12 + 1) - 2e-6, 1, 3e-6, "c<<w の極限")

# ---------- 演習 C3：G と KL 情報量 ----------
mu0 = np.array([0.0, 0.8, -0.5]); qs = np.exp(-mu0) / np.exp(-mu0).sum()
for q in ([0.2, 0.5, 0.3], [0.9, 0.05, 0.05]):
    q = np.array(q)
    near(float(q @ (mu0 + np.log(q)) - qs @ (mu0 + np.log(qs))), float(q @ np.log(q / qs)), 1e-10, "G-G* = n kT KL")
Kc = np.array([[0, 3.0, 0.2], [0.4, 0, 2.5], [1.9, 0.1, 0]])  # 輪の条件をみたさない率
ok(Kc[0, 1] * Kc[1, 2] * Kc[2, 0] > 10 * Kc[1, 0] * Kc[2, 1] * Kc[0, 2], "輪の条件が破れている")
ps = stat(Kc)
sol = solve_ivp(lambda t, q: q @ Kc - q * Kc.sum(axis=1), (0, 6), [0.98, 0.01, 0.01], rtol=1e-11, atol=1e-13, t_eval=np.linspace(0, 6, 200))
kl = np.sum(sol.y * np.log(sol.y / ps[:, None]), axis=0)
ok(np.all(np.diff(kl) < 1e-11) and kl[-1] < 1e-8 < kl[0], "詳細釣り合いがなくても KL は増えない")

# ---------- 演習 D1 ----------
K12, K13, K21, K23, K31, K32 = sp.symbols("k12 k13 k21 k23 k31 k32", positive=True)
t1 = K21 * K31 + K21 * K32 + K23 * K31
t2 = K12 * K32 + K13 * K32 + K31 * K12
t3 = K13 * K23 + K12 * K23 + K21 * K13
J = K12 * K23 * K31 - K13 * K32 * K21
for e in (t1 * K12 - t2 * K21, t2 * K23 - t3 * K32, t3 * K31 - t1 * K13):
    zero(e - J, "D1(2)")
for vals in itertools.islice(itertools.product(rng, repeat=6), 0, 4096, 97):
    K = np.array([[0, vals[0], vals[1]], [vals[2], 0, vals[3]], [vals[4], vals[5], 0]])
    d = dict(zip((K12, K13, K21, K23, K31, K32), vals)); S = float((t1 + t2 + t3).subs(d))
    q = stat(K); ok(np.allclose(q, [float(t.subs(d)) / S for t in (t1, t2, t3)], atol=1e-10), "D1(2) 定常の濃度")
tm = lambda a, b: 9 * (a + b) / (a - b) ** 2
digit(tm(1.1, 1), "1890", "D1(5)"); digit(2.1 * tm(1.1, 1), "4e3", "D1(5) 回数"); digit(tm(2, 1), "27", "D1(5)"); digit(3 * tm(2, 1), "81", "D1(5) 回数")


def back(K, t):  # 形1を離れてから戻るまでの時間の密度
    B = np.array([[-(K[1, 0] + K[1, 2]), K[1, 2]], [K[2, 1], -(K[2, 0] + K[2, 1])]])
    return float(K[0, 1:] / K[0, 1:].sum() @ expm(B * t) @ K[1:, 0])


ts = np.linspace(0.01, 6, 300)
Kdb = np.array([[0, 2.0, 0.5], [1.0, 0, 0.7], [0.5, 1.4, 0]])  # 重み (1, 2, 1) で詳細釣り合い
q = stat(Kdb); ok(np.allclose(q, [0.25, 0.5, 0.25]) and abs(q[1] * 0.7 - q[2] * 1.4) < 1e-12, "D1(6) 詳細釣り合いの例")
f = np.log([back(Kdb, t) for t in ts]); ok(np.all(np.diff(f) < 0) and np.all(np.diff(f, 2) > -1e-12), "J=0：単調に減り、log が凸")


def mix(K):  # 密度 = sum A_m exp(-lam_m t) の (lam, A)
    B = np.array([[-(K[1, 0] + K[1, 2]), K[1, 2]], [K[2, 1], -(K[2, 0] + K[2, 1])]])
    w, V = np.linalg.eig(B)
    return -w, (K[0, 1:] / K[0, 1:].sum() @ V) * np.linalg.solve(V, K[1:, 0])


lam, A = mix(Kdb); ok(np.all(lam > 0) and np.all(A > 1e-3) and abs(lam[0] - lam[1]) > 0.1, "J=0：係数が正")
Kpt = Kdb.copy(); Kpt[0, 1] = 2.02
lam, A = mix(Kpt); ok(np.isrealobj(lam) and np.all(lam > 0) and np.all(A > 1e-3), "J≠0 でも係数が正")
ok(abs(Kpt[0, 1] * Kpt[1, 2] * Kpt[2, 0] - Kpt[0, 2] * Kpt[2, 1] * Kpt[1, 0]) > 1e-3, "J≠0")
Kcy = np.array([[0, 1.0, 1e-4], [1e-4, 0, 1.0], [1.0, 1e-4, 0]])
f = np.array([back(Kcy, t) for t in ts]); ok(0 < np.argmax(f) < 299 and np.max(abs(f - ts * np.exp(-ts))) < 1e-3, "片向きの輪：t exp(-t)")

# ---------- 反例8.8（活量）、浸透圧の活量、反例8.13（逆向きも入れた酵素の反応） ----------
nA, nB, chi = sp.symbols("n_A n_B chi", positive=True)
Gr = nA * sp.log(nA / (nA + nB)) + nB * sp.log(nB / (nA + nB)) + chi * nA * nB / (nA + nB)
for me, other in ((nA, nB), (nB, nA)):
    zero(sp.diff(Gr, me) - sp.log(me / (nA + nB)) - chi * (other / (nA + nB)) ** 2, "log gamma = chi x^2")
digit(r1, "0.0707", "反例8.8 の x_B"); digit(1 - r1, "0.9293", "反例8.8 の x_A"); digit(r1 / (1 - r1), "0.0761", "x_B/x_A")
near(r1 / (1 - r1) * exp(3 * ((1 - r1) ** 2 - r1 ** 2)), 1, 1e-10, "活量の比は K_x=1")
digit(0.0761 * exp(3 * (0.9293 ** 2 - 0.0707 ** 2)), "1.00", "反例8.8 の数値")
digit(reg(r1), "-0.0583", "図8.3 の最小値"); digit(reg(0.5), "0.0569", "図8.3 の極大値"); digit(-log(2), "-0.693", "図8.3 の理想混合")
ok(all(dreg(t) < 0 for t in np.linspace(1e-4, r1 - 1e-4, 50)) and all(dreg(t) > 0 for t in np.linspace(r1 + 1e-4, 0.5 - 1e-4, 50)), "x<1/2 からは 0.071 へ")
# log gamma_1 = 2 B c のとき、dPi = kT c d log a（ギブス・デュエム）。溶質の活量に替えた式とは合わない
cv, Bv = sp.symbols("c_v B_v", positive=True)
Pi = sp.integrate(cv * sp.diff(sp.log(cv) + 2 * Bv * cv, cv), (cv, 0, cv))
ok(abs(float(Pi.subs({cv: 0.1, Bv: 2})) - 0.12) < 1e-12 and 0.1 * exp(0.4) > 0.149, "浸透圧に溶質の活量を入れると合わない")
near(18 / 1000 * 1, 1 / 55, 0.02, "N_A c° v_0")
near(30.88 + 1.61 + 17.1, 49.6, 1e-3, "ATP：熱の分、標準の TΔS、濃度の分の和")
k_1, k_1m, k_2, k_2m = 1.0, 2.0, 3.0, 5.0
vv = lambda s, p: (k_1 * k_2 * s - k_1m * k_2m * p) / (k_1m + k_2 + k_1 * s + k_2m * p)
Ks = k_1 * k_2 / (k_1m * k_2m); digit(Ks, "0.3", "反例8.13 の K")
for cx in (1e-6, 0.7, 1e9):
    near(vv(cx, 0) / -vv(0, cx), Ks * (k_1m + k_2 + k_2m * cx) / (k_1m + k_2 + k_1 * cx), 1e-12, "速さの比")
near(vv(1e-6, 0) / -vv(0, 1e-6), 0.3, 1e-4, "薄い極限は K"); digit(vv(1e9, 0) / -vv(0, 1e9), "1.5", "濃い極限は k2/k-1")

# ---------- 査読の後に加えた解答の主張 ----------
for zz in (1.0, 10.0, 50.0):  # C2(4)：補正と c_X の比は zw/(4c) 以下で、c が大きいと近づく
    for cc_ in (150.0, 1e5):
        ww = 20.0; cX = ww / zz; rr = (sqrt(4 * cc_ ** 2 + ww ** 2) - 2 * cc_) / cX
        ok(rr <= zz * ww / (4 * cc_) and rr > 0.98 * zz * ww / (4 * cc_), "C2(4) 補正の比")
digit(10 * 20 / (4 * 150), "0.33", "C2(5) の比")
pq = np.array([0.98, 0.01, 0.01])  # C3(4)：q != pi の間は dD/dt < 0
for q in (pq, np.array([0.1, 0.1, 0.8]), np.array([0.3, 0.6, 0.1])):
    qd = q @ Kc - q * Kc.sum(axis=1); ok(float(qd @ np.log(q / ps)) < -1e-3, "C3(4) 減り方が負")
qd = ps @ Kc - ps * Kc.sum(axis=1); ok(np.max(abs(qd)) < 1e-12, "C3(4) 定常")
Kz = np.array([[0, 1.0, 1.0], [2.0, 0, 0.7], [2.0, 0.7, 0]])  # D1(6)：k21=k31 なら、係数の片方が 0
ok(abs(Kz[0, 1] * Kz[1, 2] * Kz[2, 0] - Kz[0, 2] * Kz[2, 1] * Kz[1, 0]) < 1e-12, "D1(6) J=0")
lam, A = mix(Kz); ok(min(abs(A)) < 1e-12 and abs(max(A) - 2) < 1e-12, "D1(6) 係数の片方が 0")

print(f"第8章の検算：{count} 項目、すべて合格")
