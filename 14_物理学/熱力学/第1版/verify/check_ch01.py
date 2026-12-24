"""第1章の検算。本文と解答の数値、有限の反例、恒等式を確かめる。乱数は使わない。

使い方: python verify/check_ch01.py   （不一致があれば AssertionError で非0終了）

定数の出典: k_B と N_A は SI の定義値。水の密度と圧縮率は Jones and Harris (1992) の式(3)、式(7)。
ファンデルワールス定数は OpenStax, Chemistry 2e の9.6節の表。
"""
import itertools
import math

import numpy as np
import sympy as sp
from scipy.integrate import quad, solve_ivp
from scipy.optimize import brentq

KB, NA = 1.380649e-23, 6.02214076e23
R = KB * NA
ATM = 101325.0
G = 9.8
count = 0


def near(x, y, rel, what):
    """x が、本文の値 y に、相対誤差 rel 以内で一致する（rel は本文の有効数字に合わせる）"""
    global count
    assert abs(x - y) <= rel * abs(y), f"{what}: {x} != {y}"
    count += 1


def ok(cond, what):
    global count
    assert cond, what
    count += 1


def zero(e, what):
    ok(sp.simplify(e) == 0, f"{what}: {sp.simplify(e)}")


# ---------- 1.1〜1.4節：個数、圧力 ----------
near(180 / 18 * NA, 6e24, 0.01, "コップの水の分子の数")
near(6 * 180 / 18 * NA, 3.6e25, 0.01, "位置と速度の数（10^25 個ほど）")
m0 = 28e-3 / NA
near(m0, 4.65e-26, 0.002, "窒素分子の質量")
near(math.sqrt(KB * 300 / m0), 300, 0.01, "窒素分子の1方向の速さの目安")
near(10 / (2 * 4.65e-26 * 300), 4e23, 0.11, "1秒に1平方センチに当たる数")
near(1.36e4 * G * 0.76, 1.01e5, 0.005, "水銀柱")
near(1e5 / (KB * 300) * 1e-18, 2.4e7, 0.01, "1立方マイクロメートルの空気")
near(1 / math.sqrt(2.4e7), 2e-4, 0.03, "揺れの割合")
for N_ in (4, 100):  # 左半分にいる数（二項分布）の標準偏差÷平均が 1/sqrt(N)
    pr = [math.comb(N_, k_) / 2**N_ for k_ in range(N_ + 1)]
    mu = sum(k_ * q_ for k_, q_ in enumerate(pr))
    sd = math.sqrt(sum((k_ - mu) ** 2 * q_ for k_, q_ in enumerate(pr)))
    near(sd / mu, 1 / math.sqrt(N_), 1e-12, "左半分にいる数の揺れ")

# ---------- 定理1.4：経験温度の構成（有限の集合で全数を調べる） ----------


def sym_trans(X, rel):
    s = all((y, x) in rel for (x, y) in rel)
    tr = all((x, w) in rel for (x, y) in rel for (z, w) in rel if y == z)
    return s and tr


def theta_from(X, rel, Gs, r):
    """(H2)(H3) を調べ、みたせば theta を返す"""
    if any(((g, h) in rel) != (r[g] == r[h]) for g in Gs for h in Gs):
        return None
    th = {}
    for x in X:
        vals = {r[g] for g in Gs if (x, g) in rel}
        if not vals:
            return None
        th[x] = vals
    return th


X = range(4)
pairs = list(itertools.product(X, X))
n_ok = 0
for bits in range(1 << len(pairs)):
    rel = {p for i, p in enumerate(pairs) if bits >> i & 1}
    if len(rel) < 4 or not sym_trans(X, rel):
        continue
    for k in range(1, 5):
        for Gs in itertools.combinations(X, k):
            for r in itertools.product((0, 1, 2, 3), repeat=k):
                th = theta_from(X, rel, Gs, dict(zip(Gs, r)))
                if th is None:
                    continue
                n_ok += 1
                assert all(len(v) == 1 for v in th.values()), "theta が1つに決まらない"
                assert all(((x, y) in rel) == (th[x] == th[y]) for x in X for y in X), "式(1.2)が破れた"
ok(n_ok > 100, f"定理1.4 の全数検査: {n_ok}")

# 反例1.6：推移しない関係には、式(1.2) をみたす関数がない
st = (20, 21, 22)
ok(not any(all((abs(a - b) <= 1) == (th[i] == th[j]) for i, a in enumerate(st) for j, b in enumerate(st))
           for th in itertools.product(range(3), repeat=3)), "反例1.6")
close = {(a, b) for a in st for b in st if abs(a - b) <= 1}
th6 = theta_from(st, close, (20, 22), {20: 20, 22: 22})
ok(th6 is not None and th6[21] == {20, 22}, "反例1.6：(H2)(H3) は成り立ち、21度の theta が2つの値をとる")

# 反例1.5：水の体積。Kell の式は、論文の写しの係数の誤植を直し、式(3) と突き合わせてから使う
rho3 = lambda t: 999.85308 + 6.32693e-2 * t - 8.523829e-3 * t**2 + 6.943248e-5 * t**3 - 3.821216e-7 * t**4
rhoK = lambda t: ((999.83952 + 16.945176 * t - 7.9870401e-3 * t**2 - 46.170461e-6 * t**3 + 105.56302e-9 * t**4
                   - 280.54253e-12 * t**5) / (1 + 16.879850e-3 * t))
ok(max(abs(rhoK(t) - rho3(t)) for t in np.linspace(5, 40, 71)) < 6e-3, "密度の2つの式の一致（kg/m^3）")
tt = np.linspace(0, 4, 100)
ok(bool(np.all(np.diff(rhoK(np.linspace(0, 3.9, 100))) > 0) and np.all(np.diff(rhoK(np.linspace(4.1, 40, 200))) < 0)),
   "約4度まで縮み、その上で膨らむ")
near(brentq(lambda t: rhoK(t) - rhoK(2.0), 4.5, 9), 6.0, 0.005, "2.0度と同じ体積の温度")

# ---------- 1.6節：理想気体 ----------
near(R, 8.314, 1e-4, "気体定数")
near(KB * 300, 4.14e-21, 0.002, "kT")
near(R * 300, 2.49e3, 0.003, "RT")
nd = 1e5 / (KB * 300)
near(nd, 2.4e25, 0.01, "空気の数密度")
near(nd ** (-1 / 3), 3.5e-9, 0.02, "分子1個あたりの1辺")
near(nd * (0.3e-9) ** 3, 7e-4, 0.08, "占める割合")
p = 1e5 + 4.0 * G / 2.0e-3
near(p, 1.196e5, 1e-4, "例題1.1 圧力")
n = p * 2.0e-4 / (R * 300)
near(n, 9.6e-3, 0.003, "例題1.1 物質量")
near(10.0 * 330 / 300, 11.0, 1e-9, "例題1.1 高さ")
near(p * 2.0e-3, 239, 0.002, "例題1.1 力")
near(p * 2.0e-3 * 0.010, 2.4, 0.005, "例題1.1 仕事")
near(p * 1.1, 1.32e5, 0.004, "例題1.1 (3)")

# ---------- ファンデルワールス気体と気体温度計の図 ----------
VDW = {"CO2": (3.59 * 0.101325, 0.0427e-3), "N2": (1.39 * 0.101325, 0.0391e-3), "He": (0.0342 * 0.101325, 0.0237e-3)}
near(VDW["CO2"][0], 0.364, 0.001, "a_m の換算")
T3 = 273.16


def p_vdw(T, v, a, b):
    return R * T / (v - b) - a / v**2


def v_gas(T, p, a, b):
    """p が小さいときの、気体の側の解"""
    v0 = R * T / p
    return brentq(lambda v: p_vdw(T, v, a, b) - p, 0.5 * v0, 2 * v0, xtol=1e-18, rtol=1e-14)


def t_app(T, p3, gas):
    a, b = VDW[gas]
    return T3 * p_vdw(T, v_gas(T3, p3, a, b), a, b) / p3


FIG = {"CO2": (373.3267, 373.5044, 373.6830, 373.8625), "N2": (373.2183, 373.2866, 373.3551, 373.4236),
       "He": (373.1517, 373.1534, 373.1550, 373.1567)}
LINE = {"CO2": lambda x: 373.15 + 0.00705 * x + 0.00000075 * x * x, "N2": lambda x: 373.15 + 0.0027347 * x,
        "He": lambda x: 373.15 + 0.000067 * x}
for gas, ys in FIG.items():
    for x, y in zip((25, 50, 75, 100), ys):
        ok(abs(t_app(373.15, x * 1e3, gas) - y) < 1e-4, f"図1.3 {gas} {x}")
        ok(abs(LINE[gas](x) - y) < 2e-3, f"図1.3 破線 {gas} {x}")
near(t_app(373.15, ATM, "CO2") - 373.15, 0.7, 0.05, "二酸化炭素の1気圧でのずれ")
near(R * 300 / 1e-3, 2.49e6, 0.003, "1 L の理想気体")
near(p_vdw(300, 1e-3, 0.364, 4.27e-5), 2.24e6, 0.002, "1 L のファンデルワールス気体")
near(4.27e-5 / 1e-3, 0.043, 0.01, "Nb/V（二酸化炭素 1 L）")
near(0.364 / (1e-3 * R * 300), 0.15, 0.03, "aN/(VkT)（二酸化炭素 1 L）")
near(p_vdw(300, 1e-3, 0.364, 4.27e-5) * 1e-3 / (R * 300), 1 / (1 - 0.0427) - 0.364 / (R * 0.3), 1e-9, "式(1.7) の書き直し")
v_air = R * 300 / 1e5
near(VDW["N2"][1] / v_air, 2e-3, 0.25, "Nb/V（窒素、大気圧）")
near(VDW["N2"][0] / (v_air * R * 300), 2e-3, 0.15, "aN/(VkT)（窒素、大気圧）")
near(VDW["N2"][0], 0.141, 0.002, "窒素の a_m")
near(9.3e-24 / (KB * 300), 2e-3, 0.13, "常磁性体 1テスラ、300 K")
near(9.3e-24 / KB, 0.7, 0.05, "常磁性体 1テスラ、1 K")

# ---------- 定理1.7：循環の公式 ----------
P, V, T, N, k, a, b, A0, lam, f, B, M, C = sp.symbols("p V T N k a b A_0 lambda f B M C", positive=True)


def cyc(F, x, y, z):
    """(dx/dz)_y (dz/dy)_x (dy/dx)_z を、陰関数の微分で作る"""
    d = lambda u, w: -sp.diff(F, w) / sp.diff(F, u)
    return d(x, z) * d(z, y) * d(y, x)


ideal = P * V - N * k * T
p_, T_, V_ = N * k * T / V, P * V / (N * k), N * k * T / P
zero((sp.diff(p_, T) * sp.diff(T_, V) * sp.diff(V_, P)).subs(P, p_) + 1, "理想気体を直接に微分")
for F, xs in ((ideal, (P, V, T)), ((P + a * N**2 / V**2) * (V - N * b) - N * k * T, (P, V, T)),
              (M * T - C * B, (M, B, T)), (f - A0 * T * (lam - lam**-2), (f, lam, T))):
    zero(cyc(F, *xs) + 1, f"循環の公式 {xs}")
t0 = 20.0
h = 1e-3
alpha = -(rho3(t0 + h) - rho3(t0 - h)) / (2 * h) / rho3(t0)
kap = (50.83101e-8 - 3.68293e-9 * t0 + 7.263725e-11 * t0**2 - 6.597702e-13 * t0**3 + 2.87767e-15 * t0**4) / 1e3
near(alpha, 2.1e-4, 0.02, "水の体膨張率")
near(kap, 4.6e-10, 0.005, "水の圧縮率")
near(alpha / kap, 4.5e5, 0.005, "水の圧力の上がり方")
near(1e5 / 300, 3.3e2, 0.02, "空気の圧力の上がり方")
ok(alpha / kap > 1000 * 1e5 / 300, "1000倍以上")
c, V0, Ts, p0, k0 = sp.symbols("c V_0 T_s p_0 kappa_0", positive=True)
F = V - V0 * (1 + c * (T - Ts) ** 2 - k0 * (P - p0))
ok(sp.diff(F, T).subs(T, Ts) == 0 and sp.simplify(F.subs(T, Ts + 1) - F.subs(T, Ts - 1)) == 0, "反例1.8")

# ---------- 1.9節 ----------
near(772 * 0.3048 * 9.80665 / (5 / 9), 4.15e3, 0.002, "ジュールの値の換算")
ok(abs(4153.6 / 4.18e3 - 1) < 0.01, "現在の値との差は1%未満")
near(0.10 / 340, 3e-4, 0.03, "音の時間")
near(0.10**2 / 2e-5, 500, 1e-9, "温度の時間")
near(772 * 0.3048 * 9.8 * 1.8, 4.15e3, 0.001, "ジュールの値の換算（本文の式）")
near(2 * 4.0 * 0.10, 0.80, 1e-9, "摩擦の具体例")
A, f0 = 1.0e-3, 8.0
nRT = 0.040 * R * 300
V1, V2 = 1.0e-3, 0.5e-3
for pf in (lambda v: nRT / v, lambda v: 3e4 + 1e7 * v):  # p(V) の形によらない
    up = quad(lambda v: pf(v) + f0 / A, V2, V1)[0]
    down = -quad(lambda v: pf(v) - f0 / A, V2, V1)[0]
    near(up + down, 2 * f0 * (V1 - V2) / A, 1e-9, "命題1.12")
near(2 * f0 * (V1 - V2) / A, 8.0, 1e-9, "演習1.7(2) 損")
path = [V1, V2, (V1 + V2) / 2, V2, V1]  # 途中で向きを変える：損は f_0 × 道のり
w = sum((quad(lambda v: nRT / v + (f0 / A if y < x_ else -f0 / A), y, x_)[0]) for x_, y in zip(path, path[1:]))
near(w, f0 * sum(abs(x_ - y) for x_, y in zip(path, path[1:])) / A, 1e-9, "命題1.12 の一般化")
near(w, 1.5 * 8.0, 1e-9, "向きを変えると式(1.8) の1.5倍")
W0 = nRT * math.log(V1 / V2)
near(nRT, 99.8, 0.001, "nRT")
near(W0, 69.1, 0.002, "演習1.7(1)")
near(W0 + 4.0, 73.1, 0.002, "縮める間")
near(W0 - 4.0, 65.1, 0.002, "戻す間")
loss = lambda t: 2 * 20 * (0.5 / t) * 0.5
near(loss(10), 1.0, 1e-9, "演習1.7(3) 10秒")
near(loss(1000), 0.010, 1e-9, "演習1.7(3) 1000秒")

# ---------- 演習 A ----------
near(9600 / (8.314 * 293), 3.94, 0.001, "演習1.2 物質量")
near(3.94 * NA, 2.4e24, 0.02, "演習1.2 分子の数")
near(3.94 * 29, 114, 0.003, "演習1.2 質量")
near(3.2e5 * 323 / 293, 3.53e5, 0.001, "演習1.2 圧力")
near(3.2e5 * 323 / 293 - 1e5, 2.5e5, 0.012, "演習1.2 圧力計")
near(2.2e5 * 50 / 20, 5.5e5, 1e-9, "演習1.2 誤り")
near((0.030 / 2.37e24) ** (1 / 3), 2.33e-9, 0.002, "演習1.2 1辺")
near((0.3 / 2.33) ** 3, 2e-3, 0.08, "演習1.2 割合")
near(0.141 * 3.94 / (0.030 * 2436), 8e-3, 0.06, "演習1.2 引き合う効果")
pv = p_vdw(293, 0.030 / 3.94, 0.141, VDW["N2"][1])
ok(abs(pv * 0.030 / (3.94 * R * 293) - 1) < 0.01, "演習1.2 理想気体からのずれは1%以内")
dl = -sp.diff(A0 * T * (lam - lam**-2), T) / sp.diff(A0 * T * (lam - lam**-2), lam)
near(float(dl.subs({lam: 2, T: 300})), -4.7e-3, 0.01, "演習1.3 ゴム")
lam310 = brentq(lambda x: 310 * (x - x**-2) - 300 * 1.75, 1.5, 2.5)
near(lam310 - 2, -0.047, 0.05, "演習1.3 解き直した変化")

# ---------- 演習1.5：気体温度計 ----------
x = np.array([2e4, 4e4, 6e4, 8e4])
DATA = {"N2": (25629, 51264, 76906, 102553), "CO2": (25634, 51284, 76950, 102632)}
TABLE = {"N2": (350.04, 350.08, 350.13, 350.17), "CO2": (350.11, 350.22, 350.33, 350.44)}
icpt = {}
for gas in DATA:
    ok(all(round(t_app(350.0, q, gas) * q / T3) == d for q, d in zip(x, DATA[gas])), f"データの再現 {gas}")
    Ta = np.round(T3 * np.array(DATA[gas]) / x, 2)
    ok(bool(np.allclose(Ta, TABLE[gas], atol=1e-9)), f"見かけの温度 {gas}")
    s, icpt[gas] = np.polyfit(x / 1e4, Ta, 1)
    near(s, {"N2": 0.022, "CO2": 0.055}[gas], 1e-6, f"傾き {gas}")
near(icpt["N2"], 349.995, 1e-9, "切片 A")
near(icpt["CO2"], 350.000, 1e-9, "切片 B")
near(T3 * 2 / 2e4, 0.027, 0.02, "読みの誤差 薄い")
near(T3 * 2 / 8e4, 0.007, 0.03, "読みの誤差 濃い")
wt = np.array([np.polyfit(x / 1e4, np.eye(4)[i], 1)[1] for i in range(4)])
ok(bool(np.allclose(wt, [1, 0.5, 0, -0.5])), "切片の重み")
er = T3 * 2 / x
ok(bool(np.allclose(er, [0.027, 0.014, 0.009, 0.007], atol=5e-4)), "4点の誤差")
near(math.sqrt(float(np.sum((wt * er) ** 2))), 0.03, 0.06, "切片の誤差")
ok(math.sqrt(float(np.sum((wt * er) ** 2))) > er[0], "切片の誤差は、最も薄い1点の誤差より小さくない")

# ---------- 演習1.6 ----------
near(0.30 * R * 300 / 0.012, 6.24e4, 0.001, "(a)")
near(0.20 * R * 300 / 0.006, 8.31e4, 0.001, "(b) 左")
near(0.10 * R * 300 / 0.006, 4.16e4, 0.001, "(b) 右")
# (c)：どちらも、式と、内部エネルギー（理想気体では nT の和に比例）をみたすのに、温度が違う
for T1 in (250.0, 320.0):
    n1, n2, tot = 0.20, 0.10, 0.30 * 300
    T2 = (tot - n1 * T1) / n2
    pc = R * tot / 0.012
    near(n1 * R * T1 / pc + n2 * R * T2 / pc, 0.012, 1e-12, "(c) 体積の和")

# ---------- 演習1.8 ----------
sol = solve_ivp(lambda t, y: [-(y[0] + 0.3 * 0.7 * t) / 2.0], (0, 9), [0.0], rtol=1e-10, atol=1e-12)
near(sol.y[0, -1] + 0.3 * 0.7 * 9, 0.3 * 0.7 * 2.0 * (1 - math.exp(-4.5)), 1e-7, "(1) の解（s=0.3, q=0.7, tau=2）")
D = 4.0 / 2.303
near(D, 1.74, 0.003, "Delta")
near(D * 60, 104, 0.003, "tau(Tg)")
near(10**2.5, 316, 0.001, "10度下")
near(10**2.5 * 104.2, 3.3e4, 0.005, "10度下の秒")
near(10**2.5 * 104.2 / 3600, 9, 0.03, "時間")
near(10**7.5 * 104.2, 3.3e9, 0.005, "30度下の秒")
near(10**7.5 * 104.2 / 3.156e7, 100, 0.05, "年")
near(3.3e9 / 8.64e4, 4e4, 0.06, "1日との比")


# 遅れが目に見え始める温度が T_g の近くにあり、冷やす速さ10倍で Delta log 10 だけ動くことを、数値解で見る
def frozen(q):
    """tau_*=1, T_*=0, Delta=1, s=1。十分冷やした後の体積を、V_eq が等しくなる温度で表す"""
    f_ = lambda T_, y: [(y[0] - T_) / q * math.exp(T_)]
    s_ = solve_ivp(f_, (math.log(q) + 12, math.log(q) - 25), [math.log(q) + 12.0], method="Radau", rtol=1e-9, atol=1e-10)
    return s_.y[0, -1]


z1, z2 = frozen(0.01), frozen(0.1)
near(z2 - z1, math.log(10), 1e-4, "T_g のずれ")
ok(abs(z1 - math.log(0.01)) < 1.0, "固まる温度は T_g から Delta 以内")

# ---------- 演習1.9 ----------
hA, hB = lambda q, v: q * (v - 1), lambda q, v: q * v + 1 / v
ok(hA(1, 2) == 1 and hB(0.25, 2) == 1 and 1 * 2 != 0.25 * 2, "(2) の3つの状態")
a1, b1, Q = sp.symbols("a_1 b_1 P", positive=True)
pB = Q / 2 - a1 / (4 * b1**2)
zero(pB * 2 * b1 + a1 / (2 * b1) - Q * b1, "(2) 一般の a_1, b_1")

# ---------- 演習1.10 ----------
am, bm, v, Rg, c_, t3, bq = sp.symbols("a_m b_m v R c T_3 beta", positive=True)
pv = Rg * T / (v - bm) - am / v**2
al = -sp.diff(pv, T) / sp.diff(pv, v) / v
zero(al - Rg * v**2 * (v - bm) / (Rg * T * v**3 - 2 * am * (v - bm) ** 2), "(1) alpha")
zero(al.subs({am: 0, bm: 0}) - 1 / T, "(1) 極限")
hv = 2 * am * (v - bm) ** 2 / (Rg * v**3)
zero(sp.diff(pv, v) + Rg / (v - bm) ** 2 * (T - hv), "(2) 書き換え")
zero(sp.diff(hv, v) - 2 * am * (v - bm) * (3 * bm - v) / (Rg * v**4), "(2) h'")
zero(hv.subs(v, 3 * bm) - 8 * am / (27 * Rg * bm), "(2) 最大値")
cc = am * (v - bm) / (Rg * v**2)
zero(t3 * pv / pv.subs(T, t3) - T - cc * (T - t3) / (t3 - cc), "(3)")
zero(sp.diff(cc, v).subs(v, 2 * bm), "(3) c は v=2b_m で極値")
zero(cc.subs(v, 2 * bm) - am / (4 * Rg * bm), "(3) c の最大値")
a_, b_ = 0.364, 4.27e-5
near(a_ / (4 * 8.314 * b_), 256, 0.002, "(3) 二酸化炭素の c の最大値")
Tq, p3 = 373.15, 1.013e5
lead = a_ * p3 / (8.314 * T3) ** 2
near(lead, 7.15e-3, 0.001, "(5) 係数")
near(lead * (Tq - T3), 0.71, 0.01, "(5) 体積一定")
beta = lambda T_: b_ - a_ / (R * T_)
near(beta(Tq), -7.46e-5, 0.001, "beta(T)")
near(beta(T3), -1.176e-4, 0.001, "beta(T3)")
first = p3 / R * (beta(Tq) - Tq / T3 * beta(T3))
near(first, 1.05, 0.005, "(5) 圧力一定")
# (4) の誤差が p の2次で小さくなる
err = []
for q in (4e4, 2e4, 1e4):
    ex = T3 * v_gas(Tq, q, a_, b_) / v_gas(T3, q, a_, b_) - Tq
    err.append(ex - q / R * (beta(Tq) - Tq / T3 * beta(T3)))
ok(3.8 < err[0] / err[1] < 4.3 and 3.8 < err[1] / err[2] < 4.3, f"(4) の次数 {err}")

print(f"check_ch01: {count} 件すべて一致（定理1.4 の全数検査は {n_ok} 通り）")
