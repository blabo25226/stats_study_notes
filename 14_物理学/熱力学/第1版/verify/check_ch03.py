"""第3章の検算。本文と解答の数値、有限の反例、恒等式を確かめる。乱数は使わない。

使い方: python verify/check_ch03.py   （不一致があれば AssertionError で非0終了）

定数の出典: k_B と N_A は SI の定義値。氷の融解熱は Dickinson and Osborne (1915) の 79.75 cal/g。
水のエントロピーの内訳は Giauque and Stout (1936) の表の値（cal/(deg mol)）。
水 4.18e3 J/(kg K)、鉄 45 J/K と水 836 J/K（第2章の例）、部品1個 110 g/mol、1日 300 g は、本文で仮定した値。
"""
import itertools
import math

import sympy as sp
from scipy.integrate import quad, solve_ivp
from scipy.optimize import minimize_scalar

KB, NA = 1.380649e-23, 6.02214076e23
R = KB * NA
ATM, CW, LF = 101325.0, 4.18e3, 3.34e5
log = math.log
count = 0


def near(x, y, rel, what):
    """x が y に、相対誤差 rel 以内で一致する"""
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


# ---------- 3.3節：カルノーサイクル ----------
Th, Tc = 500.0, 300.0
Qh, Qc = R * Th * log(2), -R * Tc * log(2)
digit(Qh / 1e3, "2.88", "Q_h"); digit(Qc / 1e3, "-1.73", "Q_c"); digit((Qh + Qc) / 1e3, "1.15", "W")
digit((Qh + Qc) / Qh, "0.40", "熱効率"); digit(1 - 350 / 450, "0.22", "温度差のある例")


def carnot(Th, Tc, V1, V2, CV):
    """熱容量 CV(T) の 1 mol の理想気体で、断熱曲線の微分方程式を解き、熱を数値積分で求める"""
    def adia(T0, V0, T1):  # C_V dT = -(RT/V) dV を、T を独立変数にして解く
        s = solve_ivp(lambda T, y: [-CV(T) / (R * T)], (T0, T1), [log(V0)], rtol=1e-11, atol=1e-12)
        return math.exp(s.y[0, -1])
    V3, V4 = adia(Th, V2, Tc), adia(Th, V1, Tc)
    qh = quad(lambda V: R * Th / V, V1, V2)[0]
    qc = quad(lambda V: R * Tc / V, V3, V4)[0]
    return qh, qc, V3 / V4


for CV in (lambda T: 2.5 * R, lambda T: R * (1.5 + T / 400)):  # 一定でない熱容量でも成り立つ
    qh, qc, ratio = carnot(Th, Tc, 1.0, 2.0, CV)
    near(ratio, 2.0, 1e-7, "V3/V4 = V2/V1")
    ok(abs(qh / Th + qc / Tc) < 1e-6, "Q_h/T_h + Q_c/T_c = 0")
    near((qh + qc) / qh, 0.4, 1e-7, "1 - Tc/Th")
near(1.6 * 1.3 ** 2.5, 3.083, 5e-4, "図3.2の V3"); near(1.3 ** 2.5, 1.927, 5e-4, "図3.2の V4")

# ---------- 3.5節：カルノーの定理の、回数と余りの議論 ----------
for eA, eR, QA, qR in ((0.41, 0.40, 1.0, math.sqrt(2)), (0.301, 0.30, math.pi, 7.0)):
    found = False
    for m in range(1, 5000):
        n = math.ceil(m * QA / qR)
        eps = n * qR - m * QA
        ok(-1e-9 <= eps < qR, "余り")
        W = m * eA * QA - n * eR * qR
        near(W, m * (eA - eR) * QA - eR * eps, 1e-6, "仕事の恒等式") if abs(W) > 1e-3 else None
        if W > 0:
            found = True
            break
    ok(found, "回数を増やせば正の仕事が残る")
# 1200 K の熱源を加えると、2つの熱源の上限を超える例
qc3 = 300 * (1000 / 1200 + 1000 / 500)
near(qc3, 850, 1e-12, "熱源3つの捨てる熱"); near((2000 - qc3) / 2000, 0.575, 1e-12, "熱源3つの熱効率")
ok((2000 - qc3) / 2000 > 1 - 300 / 500, "2つの熱源の上限を超える")
digit((1 - 300 / 873) * 100, "66", "水蒸気と海水"); digit((1 - 278 / 298) * 100, "7", "海の温度差")

# ---------- 3.6節：長方形のサイクル ----------
S = 9.5 / 4 - 8.5
digit(S, "-6.1", "括弧") if abs(S + 6.1) <= 0.05 else near(S, -6.125, 1e-12, "括弧")
digit(ATM * 1e-3 / 300 * S, "-2.1", "長方形の Q/T の和")
digit(100 * 1 / 9.5, "10.5", "長方形の熱効率"); ok(1 - 300 / 1200 == 0.75, "上限 75%")
temps, caps = (300, 600, 1200, 600, 300), (2.5, 3.5, 2.5, 3.5)  # A, B, C, D, A の温度と、辺ごとの熱容量 / R
ok(abs(sum(cm * quad(lambda t: 1 / t, t0, t9)[0] for cm, t0, t9 in zip(caps, temps, temps[1:]))) < 1e-12, "気体の温度で割ると 0")
near(sum(cm * (t9 - t0) / (1200 if t9 > t0 else 300) for cm, t0, t9 in zip(caps, temps, temps[1:])), S, 1e-12,
     "熱源の温度で割った和（p0V0/T_A が単位）")


def sigma(M, slope):
    """系3.7 の証明の Σ_M。300→600 K に温め、600→300 K に冷やす（熱容量 1）。熱源と物体の温度差は slope K"""
    tot = 0.0
    for lo in (300 + 300 * k / M for k in range(M)):
        hi, dq = lo + 300 / M, 300 / M
        tot += dq / ((hi + slope) * (1 + 1 / M)) - dq / ((lo - slope) * (1 - 1 / M))
    return tot


for M in (10, 100, 1000, 10000):  # 可逆な1周では、Σ_M は 0 以下で、1/M の程度で 0 に近づく
    ok(sigma(M, 0) < 0 and abs(sigma(M, 0)) < 4 / M, "可逆な1周の Σ_M")
near(sigma(20000, 20), log(620 / 320) - log(580 / 280), 1e-2, "温度差のある1周では、負の値に近づく")
# カルノーの定理と、熱源2つのクラウジウスの不等式は同じ
qh, qc, th, tc = sp.symbols("qh qc th tc", positive=True)
zero((1 - tc / th) * qh - (qh - qc) + tc * (qh / th - qc / tc), "2つの式の言い換え")

# ---------- 3.7節：エントロピー ----------
digit(0.80 / 300 * 1e3, "2.7", "摩擦の例")
# 準静的だが不可逆な例：体積一定の気体を、壁を隔てた 400 K の熱源で 300 K から 390 K へ
g_in = quad(lambda t: 1000 / t, 300, 390)[0]
digit(g_in, "262", "準静的な加熱 気体"); near(1000 * 90 / 400, 225, 1e-12, "準静的な加熱 熱源"); digit(g_in - 225, "37", "準静的な加熱 合計")
digit(R * log(2), "5.76", "R log 2")
Cv = 2.5 * R
q1, q2 = Cv * 300, R * 600 * log(2)
q3 = R * 300 * log(2)
for x, s in ((q1, "6.236"), (q2, "3.458"), (q3, "1.729"), (q1 + q2, "9.694"), (q3 + q1, "7.965")):
    digit(x / 1e3, s, "図3.4の熱")
sA = quad(lambda T: Cv / T, 300, 600)[0] + q2 / 600
sB = q3 / 300 + quad(lambda T: Cv / T, 300, 600)[0]
near(sA, sB, 1e-10, "2つの道のエントロピー"); digit(sA, "20.2", "図3.4")
digit(79.75 * 4.1840 * 1e3 / 1e5, "3.34", "融解熱"); digit(LF / 273 / 1e3, "1.22", "融ける")
digit(CW * log(373 / 273) / 1e3, "1.30", "温まる")
cal = 4.184
digit(9.081 * cal, "38.0", "氷 10 K から"); digit(1435.7 / 273.10 * cal, "22.0", "融解"); digit(1.580 * cal, "6.6", "水")
digit(5.257 * cal / R, "2.6", "融解 / k_B"); digit(log(2), "0.69", "体積2倍"); digit(5.257 * cal / R / log(2), "4", "体積2倍との比")

T, V, N, kB, c, eps, a, b = sp.symbols("T V N k_B c epsilon a b", positive=True)
g = sp.Function("g")
for name, p, U, closed in (
    ("理想気体", N * kB * T / V, sp.Integral(g(T), T), True),
    ("ファンデルワールス", N * kB * T / (V - b) - a / V ** 2, c * T - a / V, True),
    ("仮想の気体", N * kB * T / V, c * T + eps * V, False),
):
    M1, M2 = sp.diff(U, T) / T, (sp.diff(U, V) + p) / T
    d = sp.simplify(sp.diff(M2, T) - sp.diff(M1, V))
    ok((d == 0) == closed, f"{name}: dS が閉じるか")
    e = sp.simplify(sp.diff(U, V) - (T * sp.diff(p, T) - p))
    ok((e == 0) == closed, f"{name}: 2番目の式")

# ---------- 3.8節 ----------
digit(R * 300 * log(2) / 1e3, "1.73", "自由膨張で失った仕事")
C1, C2, T1, T2 = 45.0, 836.0, 353.15, 293.15
Tf = (C1 * T1 + C2 * T2) / (C1 + C2)
digit(Tf, "296.2147", "T_f")
s1, s2 = C1 * log(Tf / T1), C2 * log(Tf / T2)
digit(s1, "-7.91", "鉄"); digit(s2, "8.69", "水"); digit(s1 + s2, "0.78", "合計")
w1, w2 = 45 * log(296.2147 / 353.15), 836 * log(296.2147 / 293.15)  # 本文に書いた丸め値での計算
digit(w1, "-7.91", "鉄 本文の計算"); digit(w2, "8.69", "水 本文の計算"); digit(w1 + w2, "0.78", "合計 本文の計算")
for r1, r2, d in itertools.product((0.1, 1, 30), (0.1, 1, 30), (-150, -5, 5, 400)):
    tf = (r1 * 300 + r2 * (300 + d)) / (r1 + r2)
    ok(r1 * log(tf / 300) + r2 * log(tf / (300 + d)) > 0, "接触のエントロピーは正")
f = lambda d: log((300 + d / 2) / 300) + log((300 + d / 2) / (300 + d))
near(f(2.0) / f(1.0), 4, 0.02, "温度差の2乗")
mix = -(0.79 * log(0.79) + 0.21 * log(0.21))
digit(mix, "0.514", "混合"); digit(mix * R, "4.27", "混合")
# 過冷却
digit(41800 / LF, "0.125", "凍る量")
u, w = CW * log(273.15 / 263.15), 41800 / 273.15
digit(u, "155.9", "温まる"); digit(w, "153.0", "凍る"); digit(u - w, "2.9", "過冷却の合計")
# 生物
E = 2000e3 * cal
digit(E / 1e6, "8.4", "食べ物"); digit(E / 293 / 1e4, "2.9", "許される量")
nm = 300 / 110
digit(nm, "2.73", "mol"); digit(2.73 * 8.314 * 3.00, "68", "並び 本文の計算");
digit(-20 * (1 / 20) * log(1 / 20), "3.00", "20種類の混合"); digit(log(20), "3.00", "log 20"); digit(nm * R * log(20), "68", "並び")
ok(E / 293 / (nm * R * log(20)) > 400, "400分の1より小さい")

# ---------- 3.9節 ----------
RT = R * 300
digit(RT * log(2) / 1e3, "1.73", "上限"); digit(RT / 2 / 1e3, "1.25", "急な膨張")
digit(RT * (log(2) - 0.5) / 1e3, "0.48", "差"); digit(R * (log(2) - 0.5), "1.6", "エントロピー")
digit(300 * (1 - log(2)), "92", "反例の上限")
w_out = quad(lambda t: 1 - 300 / t, 300, 600)[0]  # 小さなカルノーサイクルの仕事の和
near(w_out, 300 * (1 - log(2)), 1e-10, "反例の上限は可逆な過程で実現する")

# ---------- 3.10節：外積（dx,dy,dz の係数で計算） ----------


def wedge3(om, x):
    """1次微分形式 om = sum om[i] dx_i の、om ∧ d(om) の係数（dx0∧dx1∧dx2 に対する）"""
    curl = [sp.diff(om[2], x[1]) - sp.diff(om[1], x[2]),
            sp.diff(om[0], x[2]) - sp.diff(om[2], x[0]),
            sp.diff(om[1], x[0]) - sp.diff(om[0], x[1])]
    return sp.simplify(sum(o * k for o, k in zip(om, curl)))


x, y, z = sp.symbols("x y z", real=True)
ok(wedge3([-y, 0, 1], (x, y, z)) == 1, "dz - y dx")
F, m = x * sp.exp(y) + z ** 3 + y * z, 2 + sp.sin(x * z)
zero(wedge3([sp.diff(F, s) / m for s in (x, y, z)], (x, y, z)), "積分因子があれば 0")
# 原点から (a, b, c) へ、dz = y dx をみたす折れ線で行ける
for pa, pb, pc in ((0.1, -2, 5), (0, 0, 0.01), (-3, 1, -1)):
    path = [(0, 0), (pa - 1, 0), (pa - 1, pc), (pa, pc), (pa, pb)]
    zz = sum((q[1] + p[1]) / 2 * (q[0] - p[0]) for p, q in zip(path, path[1:]))
    ok(path[-1] == (pa, pb) and abs(zz - pc) < 1e-12, "折れ線の終点")

# ---------- 演習 A ----------
for W, s, t in ((450, "-550", "0.167"), (400, "-600", "0"), (300, "-700", "-0.333")):
    digit(W - 1000, s, "A2 Q_c"); digit(1000 / 500 + (W - 1000) / 300, t, "A2 和")
near(300 * (-1000 / 500 + 700 / 300), 100, 1e-12, "A2 失った仕事")
digit(100 * (300 / 275 - 1), "9.1", "A2 冷蔵庫"); digit(100 / (100 * (300 / 275 - 1)), "11", "A2 11倍"); digit(100 * 300 / 275, "109.1", "A2 部屋へ捨てる熱")
for Qh_, Qc_ in ((1000, -700), (1000, -650), (800, -600)):  # 失った仕事 = Tc × エントロピーの増え
    dS = -Qh_ / 500 - Qc_ / 300
    near(Qh_ + Qc_, (1 - 300 / 500) * Qh_ - 300 * dS, 1e-12, "A2 失った仕事の式")
a1, a2 = 0.10 * LF / 273, 418 * log(298 / 273)
digit(a1, "122.3", "A3 融ける"); digit(a2, "36.6", "A3 温まる"); digit(a1 + a2, "159", "A3 計")
rm = -(33400 + 418 * 25) / 298
digit(rm, "-147.1", "A3 部屋"); digit(a1 + a2 + rm, "11.8", "A3 合計"); digit(log(298 / 273), "0.0876", "A3 log")
# A4：急な変化の終わりの状態（第一法則）と、エントロピー。p1=V1=T1=1 とする
v2 = sp.Symbol("v2", positive=True)
s = sp.solve(sp.Rational(5, 2) * (2 * v2 - 1) - 2 * (1 - v2), v2)[0]
ok(s == sp.Rational(9, 14) and 2 * s == sp.Rational(9, 7), "A4 1段目")
v3 = sp.solve(sp.Rational(5, 2) * (v2 - sp.Rational(9, 7)) + (v2 - sp.Rational(9, 14)), v2)[0]
ok(v3 == sp.Rational(54, 49), "A4 2段目")
digit(log(9 / 7), "0.2513", "A4"); digit(log(14 / 9), "0.4418", "A4"); digit(log(54 / 49), "0.0972", "A4")
d1, d2 = 2.5 * log(9 / 7) - log(14 / 9), 3.5 * log(54 / 49)
digit(d1, "0.1865", "A4"); digit(d1 / 3, "0.062", "A4 1段目"); digit(d2, "0.340", "A4")
digit(d2 / 3, "0.113", "A4 計"); digit((d2 - d1) / 3, "0.051", "A4 2段目")
ok((14 / 9) ** 0.4 < 9 / 7, "A4 可逆な圧縮のほうが低温")

# ---------- 演習 B2 ----------


def steps(C, T1, T2, k):
    """k 個の熱源に順に触れさせたときの、全体のエントロピーの変化を直接足し上げる"""
    r, t, tot = T2 / T1, T1, 0.0
    for j in range(1, k + 1):
        th = T1 * r ** (j / k)
        tot += C * log(th / t) - C * (th - t) / th
        t = th
    return tot


for k in (1, 2, 3, 10, 200):
    r = 373 / 273
    near(steps(1, 273, 373, k), log(r) - k * (1 - r ** (-1 / k)), 1e-8, "B2 の式")
    ok(0 < steps(1, 273, 373, k) <= log(r) ** 2 / (2 * k), "B2 の上限")
digit(log(373 / 273), "0.3121", "B2"); digit(math.sqrt(273 * 373), "319.1", "B2")
digit(273 / 319.1, "0.8555", "B2"); digit(steps(CW, 273, 373, 1), "184", "B2 k=1"); digit(steps(CW, 273, 373, 2), "97", "B2 k=2")
digit(CW * (0.3121 - 0.2681), "184", "B2 k=1 解答の計算"); digit(CW * 0.0231, "97", "B2 k=2 解答の計算")
# (5) 同じ熱源で冷やして戻すとき、残る差は 1/k の程度で 0 に近づく（熱容量で割った値、K）
for k in (10, 100, 1000):
    q = (373 / 273) ** (1 / k)
    rest = sum(273 * q ** j * (q - 1) - 273 * q ** j * (1 - 1 / q) for j in range(1, k))
    top, body = 373 * (1 - 1 / q), 273 * (q - 1)
    ok(0 < rest < 35 / k and top < 120 / k and body < 90 / k, "B2 (5) 残る差")
    near(rest + body, top, 1e-9, "B2 (5) 残る差のエネルギーの勘定")
# ---------- 演習 B3 ----------
digit(log(0.79), "-0.2357", "B3"); digit(log(0.21), "-1.5606", "B3"); digit(0.79 * 0.2357 + 0.21 * 1.5606, "0.5139", "B3 与えた値での計算")
digit(R * 300 * mix / 1e3, "1.28", "B3 仕事")
nb = lambda n1, n2: n1 * log(2 * n1 / (n1 + n2)) + n2 * log(2 * n2 / (n1 + n2))
for n1, n2 in itertools.product((0.1, 0.3, 1, 5), repeat=2):
    ok(abs(nb(n1, n2)) < 1e-12 if n1 == n2 else nb(n1, n2) > 0, "B3 符号")
digit(nb(0.3, 0.1), "0.052", "B3"); near(0.434, R * nb(0.3, 0.1), 3e-3, "B3 同じ気体（付表の値で計算）")
digit(0.30 * 0.405 - 0.10 * 0.693, "0.0522", "B3 解答の計算"); digit(0.0522 * 8.314, "0.434", "B3 解答の計算")
digit(0.40 * 8.314 * 0.693, "2.30", "B3 誤った式")
# ---------- 演習 B4 ----------
pV = 1.0e6
digit(pV * log(10) / 1e6, "2.30", "B4 (1)"); digit((pV * log(10) - 9e5) / 1e6, "1.40", "B4 (2)")
k = 10 ** (-2 / 7)
digit(k, "0.518", "B4"); digit(300 * k, "155", "B4 温度"); digit(10 * k, "5.18", "B4 体積")
wa = 2.5 * pV * (1 - k)
digit(2.5 * (1 - 0.518), "1.205", "B4 (4)"); digit((wa - 1e5 * (10 * k - 1)) / 1e5, "7.9", "B4 (4) 役に立つ仕事")
near(quad(lambda v: 1e6 * v ** -1.4, 1, 10 * k)[0], wa, 1e-9, "B4 断熱の仕事を積分で")
near(quad(lambda v: 1e6 * v ** -1.4, 1, 10 ** (1 / 1.4))[0], wa, 1e-9, "B4 終わりの体積")
sg = pV / 300 * log(10)
digit(sg / 1e3, "7.68", "B4 空気"); digit((sg - 9e5 / 300) / 1e3, "4.68", "B4 合計"); near(300 * (sg - 3e3), 1.4026e6, 1e-4, "B4 失った仕事")

# ---------- 演習 C1 ----------
for C1, C2, T1, T2 in ((1, 1, 373, 293), (2, 5, 500, 300), (1, 40, 373, 293)):
    Ts = math.exp((C1 * log(T1) + C2 * log(T2)) / (C1 + C2))
    Wm = C1 * T1 + C2 * T2 - (C1 + C2) * Ts
    # 束縛（エントロピーが増えない側）の境界の上で、仕事を数値で最大にする
    W = lambda t: C1 * (T1 - t) + C2 * (T2 - T2 * (T1 / t) ** (C1 / C2))
    r = minimize_scalar(lambda t: -W(t), bounds=(T2 * 0.5, T1 * 1.5), method="bounded", options={"xatol": 1e-9})
    near(-r.fun, Wm, 1e-7, "C1 最大仕事"); near(r.x, Ts, 1e-4, "C1 終わりの温度")
    # 小さなカルノーサイクルを続ける（微分方程式）
    s = solve_ivp(lambda q, y: [-1 / C1, y[1] / y[0] / C2], (0, C1 * (T1 - Ts)), [T1, T2], rtol=1e-10, atol=1e-10)
    near(s.y[1, -1], Ts, 1e-7, "C1 可逆な過程の終わり")


def finite(C1, C2, T1, T2, d):
    """有限の刻み d のカルノーサイクルを、続けられなくなるまで繰り返す（解答 (2)、(3)）"""
    a, b = T1, T2
    while True:
        db = -log(1 - C1 / C2 * (math.exp(d) - 1))
        if a * math.exp(-d) < b * math.exp(db):
            return a, b, C1 * (T1 - a) + C2 * (T2 - b)
        a, b = a * math.exp(-d), b * math.exp(db)


for C1, C2 in ((1, 1), (2, 5)):
    Ts = math.exp((C1 * log(373) + C2 * log(293)) / (C1 + C2))
    Wm = C1 * 373 + C2 * 293 - (C1 + C2) * Ts
    for d in (1e-2, 1e-3, 1e-4):
        a, b, W = finite(C1, C2, 373, 293, d)
        grow = C1 * log(a / 373) + C2 * log(b / 293)
        ok(0 < grow < 3 * d and 0 <= a - b < 700 * d and 0 < Wm - W < 900 * d, "C1 (2) 刻みに比例して上限に近づく")
near(math.sqrt(373) - math.sqrt(293), 2.196, 5e-4, "C1"); digit(2.196 ** 2, "4.822", "C1")
digit(math.sqrt(373), "19.313", "C1"); digit(math.sqrt(293), "17.117", "C1"); digit(log(373 / 293), "0.2414", "C1")
digit(CW * (math.sqrt(373) - math.sqrt(293)) ** 2 / 1e4, "2.02", "C1 (4a)")
Winf = lambda C2: 373 + C2 * 293 - (1 + C2) * math.exp((log(373) + C2 * log(293)) / (1 + C2))
near(Winf(1e6), 80 - 293 * log(373 / 293), 1e-4, "C1 極限")
digit(80 - 293 * 0.2414, "9.27", "C1 (4b)"); digit(CW * 9.27 / 1e4, "3.87", "C1 (4b) 解答の計算")
near(CW * Winf(1e6), 3.87e4, 3e-3, "C1 (4b) 付表を使わない値との差")
digit(1 - 293 / 373, "0.214", "C1"); digit(CW * 80 / 1e5, "3.3", "C1 熱"); digit(CW * 80 * (1 - 293 / 373) / 1e4, "7.2", "C1 誤った値")
digit(log(333 ** 2 / (373 * 293)), "0.01453", "C1 (5)"); digit(CW * 0.01453, "60.7", "C1 (5)")
digit(math.sqrt(373 * 293), "330.6", "C1"); digit(333 - 330.6, "2.4", "C1 (5) 温度の差"); digit(2 * 4180 * 2.4 / 1e4, "2.0", "C1 (5) 解答の計算"); digit(2 * CW * (333 - math.sqrt(373 * 293)) / 1e4, "2.0", "C1 損した仕事")

# ---------- 演習 C2 ----------
digit(10 ** 0.4, "2.512", "C2"); digit(1 - 1 / 2.512, "0.602", "C2"); ok(300 * 2.512 < 2000, "C2 温める辺"); near(1 - 300 / 2000, 0.85, 1e-12, "C2 (2) 上限")
near(3 ** 0.4, 1.5518, 1e-4, "図3.7 の θ2"); near(3 / 3 ** 1.4, 0.6444, 1e-4, "図3.7 の θ4 の圧力")
t1, t3 = 300.0, 2000.0
otto = lambda u: t3 - t1 * u - t3 / u + t1
r = minimize_scalar(lambda u: -otto(u), bounds=(1, t3 / t1), method="bounded", options={"xatol": 1e-10})
near(r.x, math.sqrt(t3 / t1), 1e-5, "C2 最大の位置"); near(-r.fun, (math.sqrt(t3) - math.sqrt(t1)) ** 2, 1e-9, "C2 最大値")
# 1周の仕事を、体積についての積分で確かめる（C_V = 1、nR = 0.4、V = 1、r = 10）
u = 10 ** 0.4
Wo = quad(lambda v: 0.4 * t3 * 0.1 ** 0.4 * v ** -1.4, 0.1, 1)[0] - quad(lambda v: 0.4 * t1 * v ** -1.4, 0.1, 1)[0]
near(Wo, otto(u), 1e-8, "C2 オットーの仕事"); near(Wo / (t3 - t1 * u), 1 - 1 / u, 1e-8, "C2 オットーの熱効率")
Q1, Q2 = 600 * 0.693 + 2.5 * 300, -300 * 0.693 - 2.5 * 300
digit(300 * 0.693, "207.9", "C2"); digit(Q1, "1165.8", "C2 Q_h"); digit((Q1 + Q2) / Q1, "0.178", "C2 (4)")
near(Q1 / 600 + Q2 / 300, -2.5 * 300 ** 2 / (600 * 300), 1e-12, "C2 (4) の和")

# ---------- 演習 C3 ----------
V1, V2 = sp.symbols("V1 V2", positive=True)
U1, U2, p1, p2 = (sp.Function(n) for n in ("U1", "U2", "p1", "p2"))
om = [sp.diff(U1(T, V1) + U2(T, V2), T), sp.diff(U1(T, V1), V1) + p1(T, V1), sp.diff(U2(T, V2), V2) + p2(T, V2)]
zero(wedge3(om, (T, V1, V2)) - (om[2] * sp.diff(p1(T, V1), T) - om[1] * sp.diff(p2(T, V2), T)), "C3 (1)")
nn = sp.Symbol("n2", positive=True)
fic = [c + 1, N * kB * T / V1 + eps, nn * kB * T / V2]
zero(wedge3(fic, (T, V1, V2)) + eps * nn * kB / V2, "C3 (5)")
vdw = [c + 1, N * kB * T / (V1 - b), nn * kB * T / V2]  # ファンデルワールス気体と理想気体
zero(wedge3(vdw, (T, V1, V2)), "C3 (4) ファンデルワールスと理想気体")
om2 = [o / T for o in vdw]
phi = sp.Function("phi")  # φ(S)/T も積分因子になる（理想気体1つで確かめる）
Sid = c * sp.log(T) + N * kB * sp.log(V)
zero(sp.diff(phi(Sid) * c / T, V) - sp.diff(phi(Sid) * N * kB / V, T), "C3 (5) φ(S)/T も積分因子")
ok(all(sp.simplify(sp.diff(om2[i], v) - sp.diff(om2[j], w)) == 0
       for (i, w), (j, v) in itertools.combinations(list(enumerate((T, V1, V2))), 2)), "C3 (4) 1/T で閉じる")

print(f"check_ch03: {count} 件すべて一致")
