"""第2章の検算。本文と解答の数値、有限の反例、恒等式を確かめる。乱数は使わない。

使い方: python verify/check_ch02.py   （不一致があれば AssertionError で非0終了）

定数の出典: k_B と N_A は SI の定義値。窒素と二酸化炭素の熱容量は NIST Chemistry WebBook の
Shomate の式の係数。空気の U の圧力による変化は Rossini and Frandsen (1932)。
ジュールの値は Joule (1845) と Joule (1850)。ファンデルワールス定数は第1章と同じ。
水 4.18e3 J/(kg K)、鉄 450 J/(kg K)、熱拡散率 2e-5 m^2/s は、本文で概数として使う値。
"""
import itertools
import math

import sympy as sp
from scipy.integrate import quad, solve_ivp
from scipy.optimize import brentq, minimize_scalar

KB, NA = 1.380649e-23, 6.02214076e23
R = KB * NA
ATM = 101325.0
G, CW, DH = 9.8, 4.18e3, 2e-5
GAM = 1.4
count = 0


def near(x, y, rel, what):
    """x が y に、相対誤差 rel 以内で一致する（厳密な関係と、数値計算どうしの比較に使う）"""
    global count
    assert abs(x - y) <= rel * abs(y), f"{what}: {x} != {y}"
    count += 1


def digit(x, text, what):
    """x が、本文に書いた値 text と、最後の桁まで合う（差が最後の桁の半分以下）"""
    global count
    m, _, e = text.partition("e")
    half = 0.5 * 10.0 ** (int(e or 0) - len(m.partition(".")[2]))
    assert abs(x - float(text)) <= half * (1 + 1e-9), f"{what}: {x} は、本文の {text} と最後の桁が合わない"
    count += 1


def ok(cond, what):
    global count
    assert cond, what
    count += 1


def zero(e, what):
    ok(sp.simplify(e) == 0, f"{what}: {sp.simplify(e)}")


# ---------- 2.2節：ジュールの値と、定理2.1 ----------
joule = [772.7, 772.8, 775.4, 776.0, 773.9]
ok((max(joule) - min(joule)) / min(joule) < 0.005, "ジュールの値の違いは 0.5% 以内")


def models(n):
    """(H1)〜(H3) をみたす (矢印の集合, 仕事の表) をすべて作る。仕事は -1, 0, 1 の値に限る"""
    pairs = list(itertools.combinations(range(n), 2))
    for pat in itertools.product((0, 1, 2), repeat=len(pairs)):
        rel = {(i, i) for i in range(n)}
        for (i, j), k in zip(pairs, pat):
            if k != 1:
                rel.add((i, j))
            if k != 0:
                rel.add((j, i))
        chains = [(x, y, z) for (x, y) in rel for z in range(n) if (y, z) in rel]
        if any((x, z) not in rel for x, _, z in chains):
            continue  # 2つを続けた操作も断熱操作なので、矢印は推移的
        arrows = [a for a in rel if a[0] != a[1]]
        for w in itertools.product((-1, 0, 1), repeat=len(arrows)):
            W = dict(zip(arrows, w))
            W.update({(i, i): 0 for i in range(n)})
            if all(W[x, y] + W[y, z] == W[x, z] for x, y, z in chains):
                yield W


n_model = 0
for n in (2, 3, 4):
    for W in models(n):
        D = {(x, y): W[x, y] if (x, y) in W else -W[y, x] for x in range(n) for y in range(n)}
        good = all(D[x, y] == -D[y, x] for x, y in D)
        good &= all(D[x, y] + D[y, z] + D[z, x] == 0 for x, y, z in itertools.product(range(n), repeat=3))
        U = [D[0, x] for x in range(n)]
        good &= all(U[y] - U[x] == w for (x, y), w in W.items())
        # 一意性: 矢印でつないだグラフが連結なら、差の条件をみたす U は定数を除いて1つ
        seen, stack = {0}, [0]
        while stack:
            x = stack.pop()
            for (a, b) in W:
                for p, q in ((a, b), (b, a)):
                    if p == x and q not in seen:
                        seen.add(q)
                        stack.append(q)
        good &= len(seen) == n
        assert good, (n, W)
        n_model += 1
ok(n_model > 1000, f"定理2.1 の全数検査 {n_model} 通り")
# 反例2.3: (H2) を外す。0-1 と 2-3 の間だけに矢印があると、片方だけ 100 足しても条件をみたす
W = {(0, 1): 5, (2, 3): 7}
for U in ([0, 5, 0, 7], [0, 5, 100, 107]):
    ok(all(U[y] - U[x] == w for (x, y), w in W.items()), "反例2.3")
# (H2) を外すと (1) も壊れる例: X→Z, X→Z*, X*→Z は 0、X*→Z* は 1 J。連立方程式に解がない
M4 = sp.Matrix([[-1, 0, 1, 0], [-1, 0, 0, 1], [0, -1, 1, 0], [0, -1, 0, 1]])  # 列は X, X*, Z, Z*
ok((M4.rank(), M4.row_join(sp.Matrix([0, 0, 0, 1])).rank()) == (3, 4), "反例2.3 の後半")
near(1.0 * CW, 4.18e3, 1e-9, "水1kgを1度")
near(CW / 2, 2.09e3, 1e-9, "反例2.2 半分ずつ")
near(0.3e-9 / 1e-2, 3e-8, 1e-9, "d/L")

# ---------- 2.3節 ----------
t = (45 * 80 + 836 * 20) / (45 + 836)
near(0.10 * 450, 45, 1e-9, "鉄")
near(0.20 * CW, 836, 1e-9, "水")
digit(t, "23.1", "終わりの温度")
digit(836 * (t - 20), "2.6e3", "鉄から水への熱")
near(45 * (80 - t), 836 * (t - 20), 1e-9, "熱の和が0")
t2 = (45 * 80 + 836 * 20 + 500) / (45 + 836)
digit(836 * (t2 - 20), "3.0e3", "かき混ぜたときの水のΔU")
digit(836 * (t2 - 20) - 500, "2.5e3", "かき混ぜたときの水の熱")
near(45 * (80 - t2), 836 * (t2 - 20) - 500, 1e-9, "かき混ぜても Q1+Q2=0")
digit(t2, "23.6", "かき混ぜたときの温度")
digit(t2 - 20, "3.63", "かき混ぜたときの上昇")
digit(80 - t2, "56.4", "かき混ぜたときの鉄の下降")
near(G * 100, 980, 1e-9, "滝 J/kg")
digit(980 / CW, "0.23", "滝の温度")

# ---------- 2.4節 ----------
digit(1.013e5 * 1e-3, "101", "1 atm L")
near(2e5 * 0.5e-3, 100, 1e-9, "(a) 100 J")
digit(1 / math.sqrt(2), "0.707", "1段目の体積")
digit(math.sqrt(2) * 1e5 * (1 - 1 / math.sqrt(2)) * 1e-3, "41.4", "(b) 1段目")
digit(2e5 * (1 / math.sqrt(2) - 0.5) * 1e-3, "41.4", "(b) 2段目")
digit(100 * math.log(2), "69.3", "(c)")
digit(100 - 100 * math.log(2), "30.7", "(a)と(c)の熱の差")


def step_work(k):
    """圧力を等しい比で k 段に分けて上げるときの仕事（J）。体積は毎回 pV=100 J で決まる"""
    q = 2 ** (1 / k)
    V = [1e-3 / q**i for i in range(k + 1)]
    return sum(1e5 * q ** (i + 1) * (V[i] - V[i + 1]) for i in range(k))


for k in (1, 2, 5, 100):
    near(step_work(k), 100 * k * (2 ** (1 / k) - 1), 1e-10, f"k={k} 段の仕事")
digit(step_work(2), "82.8", "(b) 合計")
digit(step_work(2000), "69.3", "k を大きくした極限")
ok(all(step_work(k) > step_work(k + 1) > 100 * math.log(2) for k in range(1, 20)), "段を増やすと減る")
near(quad(lambda V: 100 / V, 0.5, 1)[0], 100 * math.log(2), 1e-9, "等温の仕事の積分")

# ---------- 2.5節 ----------
CVA = 20.8
digit(6.08 * 11, "67", "自由膨張 J/mol")
digit(67 / CVA, "3.2", "空気の冷え")
V_j = 136.5 * 0.0254**3  # Joule (1845) の容器 136.5 立方インチ
n_j = 22 * ATM * V_j / (R * 286)
digit(n_j, "2.1", "ジュールの空気の量")
digit(16.5 * 0.45359, "7.5", "ジュールの水 16.5 ポンド")
digit(7.5 * CW, "3.1e4", "水を1度温める熱")
digit(2.1 * 67 / 3.1e4, "0.0045", "水の温度の変化")
# Joule (1845) の表III、水の温度の変化（華氏の度。膨張と対照の11回。増えた向きが正）
runs = [-0.003, 0.018, 0.025, 0, 0.010, 0.003, 0, 0.010, 0.005, 0.003, 0]
digit((max(runs) - min(runs)) * 5 / 9, "0.016", "1回ごとの測定のばらつき")
digit(6.08 * 0.5 / CVA, "0.15", "1気圧の空気の冷え")


# ---------- 2.6節 ----------
def shomate(T_, c):
    x = T_ / 1000
    return c[0] + c[1] * x + c[2] * x**2 + c[3] * x**3 + c[4] / x**2


N2L = (28.98641, 1.853978, -9.647459, 16.63537, 0.000117)
N2H = (19.50583, 19.88705, -8.598535, 1.369784, 0.527601)
CO2 = (24.99735, 55.18696, -33.69137, 7.948387, -0.136638)


def cv_n2(T_):
    return shomate(T_, N2L if T_ <= 500 else N2H) - R


for nm, cp, row in (("1原子", 2.5 * R, (20.8, 12.5, 1.50, 1.67)), ("N2", shomate(298.15, N2L), (29.1, 20.8, 2.50, 1.40)),
                    ("CO2", shomate(298.15, CO2), (37.1, 28.8, 3.47, 1.29))):
    for x, y, dg in zip((cp, cp - R, (cp - R) / R, cp / (cp - R)), row, (0.05, 0.05, 0.005, 0.005)):
        ok(abs(x - y) <= dg * 1.02, f"熱容量の表 {nm}: {x} {y}")
digit(R, "8.31", "差 R")
n_p = 9.6e-3
digit(n_p * CVA * 30, "6.0", "留めたピストン")
digit(n_p * R * 30, "2.4", "動くピストンの仕事")
digit(n_p * 29.1 * 30, "8.4", "動くピストンの熱")

T, V, N, kB, a, b, v, am, bm, Rs, p = sp.symbols("T V N k_B a b v a_m b_m R p", positive=True)
U0 = sp.Function("U_0")
# 命題2.10 を、ファンデルワールスの式で確かめる（反例2.12）
pv = Rs * T / (v - bm) - am / v**2
dvdT = -sp.diff(pv, T) / sp.diff(pv, v)
diffC = sp.simplify((pv + am / v**2) * dvdT)
zero(diffC - Rs / (1 - 2 * am * (v - bm) ** 2 / (Rs * T * v**3)), "反例2.12 の C_p-C_V")
co2 = {am: 0.364, bm: 4.27e-5, v: 1e-3, T: 300, Rs: R}
digit(float(diffC.subs(co2)) / R, "1.365", "CO2 で 1.365R")
digit(float((pv * dvdT).subs(co2)) / R, "1.174", "内訳：外を押す仕事")
digit(float((am / v**2 * dvdT).subs(co2)) / R, "0.191", "内訳：分子を引き離すエネルギー")
zero(dvdT / v - Rs * v**2 * (v - bm) / (Rs * T * v**3 - 2 * am * (v - bm) ** 2), "ファンデルワールスの式の体膨張率")
cc, eps = sp.symbols("c varepsilon", positive=True)
Vp = N * kB * T / p
zero(sp.diff(cc * T + eps * Vp, T) + p * sp.diff(Vp, T) - cc - N * kB * (1 + eps / p), "反例2.12：(H2)だけを外す")
# 20度の水。alpha と kappa_T は第1章の値
digit(293 * 2.1e-4 / 4.6e-10 - 1e5, "1.3e8", "水の (dU/dV)_T = T alpha/kappa_T - p")
digit(293 * 1e-3 * 2.1e-4**2 / 4.6e-10 / CW, "0.007", "水 1 kg の C_p-C_V の C_p に対する割合")
ok(sp.limit(diffC, v, sp.oo) == Rs, "薄い極限で R")
# C_p を差分で直接求める（U = c T - a/v、V は p 一定で解く）
def v_of(T_, p_):
    return brentq(lambda y: R * T_ / (y - 4.27e-5) - 0.364 / y**2 - p_, 6e-4, 3e-3, xtol=1e-18, rtol=1e-14)


p1 = R * 300 / (1e-3 - 4.27e-5) - 0.364 / 1e-6
h = 0.01
H = lambda T_: 28.8 * T_ - 0.364 / v_of(T_, p1) + p1 * v_of(T_, p1)
digit(((H(300 + h) - H(300 - h)) / (2 * h) - 28.8) / R, "1.365", "差分でも 1.365R")

# ---------- 2.7節 ----------
CV = sp.Function("C_V")
zero(sp.diff(N * kB * T / V, T) - sp.diff(CV(T), V) - N * kB / V, "定理2.13(2)")
T1, T2, V1, V2 = sp.symbols("T_1 T_2 V_1 V_2", positive=True)
rect = sp.integrate(N * kB * T2 / V, (V, V1, V2)) + sp.integrate(N * kB * T1 / V, (V, V2, V1))
zero(sp.expand_log(rect - N * kB * (T2 - T1) * sp.log(V2 / V1), force=True), "定理2.13(3)")
zero(sp.diff(CV(T) / T, V) - sp.diff(N * kB / V, T), "1/T は積分因子")
digit(200 * math.log(2), "139", "例題 (III)")
digit(quad(lambda x: 2 / x, 1, 2)[0] * 100, "139", "例題 (III) の積分")
near(2e5 * 1e-3, 200, 1e-9, "例題 (I)")
near(1e5 * 1e-3, 100, 1e-9, "例題 (II)")

# ---------- 2.8節 ----------
digit(300 * 2**-0.4, "227", "2倍に膨らませる")
digit(300 * 2**0.4, "396", "半分に縮める")
g = sp.symbols("gamma", positive=True)
sol = solve_ivp(lambda V_, y: [-(GAM - 1) * y[0] / V_], (1, 2), [300.0], rtol=1e-10, atol=1e-10)
near(sol.y[0, -1], 300 * 2**-0.4, 1e-7, "断熱の微分方程式を直接解く")
zero(sp.diff(V**-g, V) + g * V**-g / V, "断熱曲線の傾き")
digit(300 * 20**0.4, "994", "20分の1")
digit(cv_n2(1000), "24.4", "窒素の C_V 1000 K")
digit(cv_n2(300), "20.8", "窒素の C_V 300 K")
f = lambda T_: quad(lambda s: cv_n2(s) / s, 300, 500)[0] + quad(lambda s: cv_n2(s) / s, 500, T_)[0] - R * math.log(20)
Th = brentq(f, 600, 1200)
digit(Th, "941", "C_V の変化を入れた温度")
ok(abs(994 - Th - 50) < 5, "差は 50 K ほど")

# ---------- 2.9節 ----------
digit(0.015**2 / DH, "11", "筒の熱の時間")
digit(0.5 / 343, "1.5e-3", "筒の圧力の時間")
digit(4 ** (0.4 / 1.4), "1.486", "4^(2/7)")
digit(300 * 4 ** (0.4 / 1.4), "446", "空気入れ")
ok(446 - 273.15 > 170, "170度を超える")
digit(CVA * 146, "3.0e3", "空気入れの仕事")
digit(4 ** (-1 / 1.4), "0.37", "空気入れの体積")
W_atm = R * 300 * (1 - 4 ** (-1 / 1.4))
digit(1 - 4 ** (-1 / 1.4), "0.63", "大気の仕事の係数")
digit(W_atm, "1.6e3", "大気の仕事")
digit(CVA * 146 - W_atm, "1.5e3", "手の仕事")
lay = math.sqrt(DH * 0.3)
digit(lay, "2.4e-3", "0.3 秒で熱が伝わる厚さ")
digit(1 - (1 - lay / 0.015) ** 2, "0.3", "その層の体積の割合")
c_s = math.sqrt(GAM * R * 293 / 0.029)
digit(c_s, "343", "音の速さ")
digit(math.sqrt(R * 293 / 0.029), "290", "等温とした音の速さ")
digit(1 - 1 / math.sqrt(GAM), "0.15", "15%")
digit(343 / 440, "0.78", "波長")
near(340 / 440, 0.78, 0.01, "波長（概数の 340 m/s）")
digit(0.39**2 / DH, "8e3", "音の熱の時間")
digit(0.5 / 440, "1e-3", "半周期")
x, tt, om, c0 = sp.symbols("x t omega c", positive=True)
wave = sp.cos(om * (x / c0 - tt))
zero(sp.diff(wave, tt, 2) - c0**2 * sp.diff(wave, x, 2), "波の方程式の解")

# ---------- 2.10節 ----------
pts = [(1, 1), (1, 2), (2, 2), (2, 1)]  # (V, p)
Qs = []
for (Va, pa), (Vb, pb) in zip(pts, pts[1:] + pts[:1]):
    dU = 2.5 * (pb * Vb - pa * Va)
    Qs.append(dU + (pa + pb) / 2 * (Vb - Va))
for q, y in zip(Qs, (2.5, 7, -5, -3.5)):
    near(q, y, 1e-12, "長方形サイクルの熱")
Qin = sum(q for q in Qs if q > 0)
near(sum(Qs), 1, 1e-12, "面積と合う")
near(Qin, 9.5, 1e-12, "Q_in")
digit(1 / Qin, "0.105", "熱効率")

# ---------- 演習A ----------
W1 = 12 * (G * 2.0 - 1.5**2 / 2)
digit(W1, "222", "A2(1)")
digit(20 * W1, "4.43e3", "A2(2) 仕事")
digit(20 * W1 / 4380, "1.01", "A2(2) 温度")
digit(19.6 / 18.475 - 1, "0.061", "A2(4)")
near(2 * CVA * 50, 2.08e3, 1e-9, "A3 ΔU")
digit(2 * R * 50, "831", "A3 W")
digit(2 * CVA * 50 + 2 * R * 50, "2.91e3", "A3 Q")
digit(2 * 29.1 * 50, "2.91e3", "A3 Q（C_p）")
digit(2 * R * 50 / 1.013e5 * 1e3, "8.2", "A3 体積")

# ---------- 演習B1 ----------
UA, UB, UC = 0, 60, 90
UD = UC - 50
ok((UD, UC - UB) == (40, 30), "B1(1)(2)")
q1, q2 = (UC - UA) - 20, (UA - UC) + 35
ok((q1, q2, 20 - 35, q1 + q2) == (70, -55, -15, 15), "B1(3)")
ok((UB - UD) - 35 == -15, "B1(4)")


# ---------- 演習B2 ----------
def jump(T_, r_):
    """外から押す圧力を急に r 倍にする。ΔU=W と力のつり合いを数値で解く（nR=1、初めの圧力1）"""
    return brentq(lambda y: 2.5 * (y - T_) + r_ * (y / r_ - T_), 0.01 * T_, 100 * T_ * (1 + r_))


for r_ in (0.5, 1.5, 2, 10):
    near(jump(1.0, r_), (5 + 2 * r_) / 7, 1e-9, "B2(1)")
T2n = jump(300, 2)
digit(T2n, "386", "B2(2) 温度")
digit(T2n / 600, "0.643", "B2(2) 体積")
digit(2e5 * (1 - T2n / 600) * 1e-3, "71.4", "B2(2) 仕事")
digit(2.5 * 100 * (T2n / 300 - 1), "71.4", "B2(2) 検算")
digit(2 ** (2 / 7), "1.219", "2^(2/7)")
digit(300 * 2 ** (2 / 7), "366", "B2(2) 準静的な温度")
digit(2 ** (2 / 7) / 2, "0.610", "B2(2) 準静的な体積")
digit(250 * (2 ** (2 / 7) - 1), "55", "B2(2) 準静的な仕事")
digit(quad(lambda V_: 1e5 * V_**-GAM, 2 ** (2 / 7) / 2, 1)[0] * 1e-3, "55", "B2(2) 仕事の積分")
T3n = jump(T2n, 0.5)
digit(T3n, "331", "B2(3) 温度")
digit(T3n / 300, "1.10", "B2(3) 体積")
digit(100 * (T3n / 300 - T2n / 600), "45.9", "B2(3) 返した仕事")
digit(250 * (T3n / 300 - 1), "25.5", "B2(3) 残り")
near(71.4 - 45.9, 25.5, 1e-9, "B2(3) 書いた数どうしの差")
ok(all((5 + 2 * r_) / 7 > r_ ** (2 / 7) for r_ in (1.01, 1.5, 2, 5, 100, 1e4)), "B2(4)")
r = sp.symbols("r", positive=True)
ok(sp.series(r ** sp.Rational(2, 7), r, 1, 2).removeO().equals(1 + sp.Rational(2, 7) * (r - 1)), "B2(4) 1次")
zero((5 + 2 * r) / (7 * r) - sp.Rational(2, 7) - 5 / (7 * r), "B2(5)")

# ---------- 演習B3 ----------
digit(0.029 * G / 29.1 * 1e3, "9.8", "B3(2) 1 km あたり")
gg = 29.1 / (29.1 - R)
atm = solve_ivp(lambda z, y: [-0.029 * G / (R * y[1]) * y[0], (gg - 1) / gg * y[1] / y[0] * (-0.029 * G / (R * y[1]) * y[0])],
                (0, 1000), [1e5, 290], rtol=1e-10, atol=1e-8)
digit(290 - atm.y[1, -1], "9.8", "B3(2) 連立で解く")
near(1e6 / DH, 5e10, 1e-9, "B3(3)")
ok(5e10 / 3.156e7 > 1000, "B3(3) 1000年以上")
digit(1000 / 343, "3", "B3(3) 音の時間")

# ---------- 演習B4 ----------
t1 = 2 ** (-2 / 7)
digit(t1, "0.820", "2^(-2/7)")
n1 = 0.5 / t1
n2 = 1 - n1
t2_ = 0.5 / n2
digit(n1, "0.610", "B4 n1")
digit(n2, "0.390", "B4 n2")
digit(t2_, "1.28", "B4 T2/T0")
digit(290 * t1, "238", "B4 T1")
digit(290 * t2_, "371", "B4 T2")
near(n1 * t1 + n2 * t2_, 1, 1e-12, "B4 エネルギーの保存")
near(n1 * (1 - t1), n2 * (t2_ - 1), 1e-12, "B4(4) 熱が等しい")
digit(2.5 * R * n1 * (1 - t1) * 2.7 * 290, "1.8e3", "B4(4) 値")
digit(0.5 * 2.7 * R * 290, "3.3e3", "B4(5) 両方の容器が T_0 に保たれる極端")


def open_valve(y0, k):
    """栓を開けたまま温度を戻すとき、容器1が受け取る熱。単位は nRT_0。熱の入り方は温度差に比例し、
    k は容器2と容器1の比例係数の比。両側の圧力はいつも等しい（n1 T1 = n2 T2）"""
    def rhs(_, y):
        m, Ta, Tb, _q = y
        qa, qb = 1 - Ta, k * (1 - Tb)
        up = Ta if qa > qb else Tb  # 流れ出る側の温度
        J = (qa - qb) / 2 / (3.5 * up)  # 1から2への流れ。d(n1 T1) = d(n2 T2) から決まる
        return [-J, ((qa - 3.5 * up * J) / 2.5 + J * Ta) / m, ((qb + 3.5 * up * J) / 2.5 - J * Tb) / (1 - m), qa]
    return solve_ivp(rhs, (0, 500 / min(k, 1)), y0, rtol=1e-10, atol=1e-12).y[:, -1]


m_, Ta_, Tb_, q_ = open_valve([n1, t1, t2_, 0], 1)
near(m_, 0.5, 1e-6, "B4(5) 終わりの量は半分ずつ")
# 出入りする熱が等しい場合：流れの勘定を直接解いて、式と比べる
bal = solve_ivp(lambda m, y: [-3.5 * 0.5 / m], (n1, 0.5), [0.0], rtol=1e-11, atol=1e-13).y[0, -1]
near(bal, 0.5 * math.log(2), 1e-8, "B4(5) 栓を開けたままの熱の式")
digit(bal * 2.7 * R * 290, "2.3e3", "B4(5) 栓を開けたままの熱")
for k in (0.3, 3):  # 熱の入り方が両側で違っても、(4)と等温の極端の間で、大きさはあまり変わらない
    ok(2.1e3 < open_valve([n1, t1, t2_, 0], k)[3] * 2.7 * R * 290 < 2.4e3, "B4(5) 熱の入り方を変える")
digit(3828 * 0.0254**3 * ATM / (R * 285), "2.7", "B4 別々の水の実験の空気 3828 立方インチ（1気圧）")
digit(2.36 * 0.45359 * 5 / 9 * CW, "2.5e3", "B4(5) ジュールの測定 2.36 ポンド・華氏度")
# 残る空気の温度を、出ていく流れの勘定 d(n1 U1) = h dn1 からも求める
flow = solve_ivp(lambda n_, y: [(GAM - 1) * y[0] / n_], (1, n1), [1.0], rtol=1e-10, atol=1e-12)
near(flow.y[0, -1], t1, 1e-7, "B4(2) 流れの勘定")

# ---------- 演習C1 ----------
Uf, pf, mu = sp.Function("U")(T, V), sp.Function("p")(T, V), sp.Function("mu")
zero(sp.diff(Uf, T, V) - sp.diff(sp.diff(Uf, V) + pf, T) + sp.diff(pf, T), "C1(1)")
zero(sp.diff(mu(T) * CV(T), V) - sp.diff(mu(T) * N * kB * T / V, T) + N * kB / V * sp.diff(mu(T) * T, T), "C1(2)")
cond = T**2 * (sp.diff(sp.diff(Uf, T) / T, V) - sp.diff((sp.diff(Uf, V) + pf) / T, T))
zero(cond - (sp.diff(Uf, V) + pf - T * sp.diff(pf, T)), "C1(3) の条件")
pw = N * kB * T / (V - N * b) - a * N**2 / V**2
zero(T * sp.diff(pw, T) - pw - sp.diff(U0(T) - a * N**2 / V, V), "C1(3) の U")
num = {N: 1, kB: 8.0, b: 0.1, a: 3.0}
loop = quad(lambda y: float((pw.subs(T, 400) - pw.subs(T, 300)).subs(num).subs(V, y)), 1, 2)[0]
near(loop, 8.0 * 100 * math.log(1.9 / 0.9), 1e-9, "C1(4)")

# ---------- 演習C2 ----------
th = lambda y: y * (4 - y)
ok(th(1) == th(3) == 3, "C2(1) 同じ温度")
digit(minimize_scalar(lambda y: -th(y), bounds=(1, 3), method="bounded").x, "2", "C2(1) 最高の位置")
X = sp.symbols("X", positive=True)
zero(sp.Rational(5, 2) * sp.diff(X * (4 - X), X) + (4 - X) - (14 - 6 * X), "C2(2)")
x0 = sp.Rational(7, 3)
ok(-sp.Rational(7, 5) * (4 - x0) / x0 == -1, "C2(4) 傾き")
Wc = 4 - 3 * math.log(3)
near(3 * 1.099, 3.297, 1e-9, "C2(5) 3 log 3")
digit(4 - 3 * 1.099, "0.703", "C2(5) 仕事（問題文の log 3 = 1.099 を使う）")
near(Wc, 0.703, 0.002, "C2(5) 仕事（丸めない log 3 では 0.704）")
Qp = sp.integrate(14 - 6 * X, (X, 1, x0))
Qm = -sp.integrate(14 - 6 * X, (X, x0, 3))
ok(Qp == sp.Rational(16, 3) and Qm == sp.Rational(4, 3) and Qp - Qm == 4, "C2(5) 熱")
digit(Wc / float(Qp), "0.132", "C2(5) 熱効率")
digit(Wc / 4, "0.176", "C2(5) 誤答")
near(float(Qp) - float(Qm) - 3 * math.log(3), Wc, 1e-12, "C2(5) 検算")

print(f"check_ch02: {count} 件すべて一致（定理2.1 の全数検査は {n_model} 通り）")
