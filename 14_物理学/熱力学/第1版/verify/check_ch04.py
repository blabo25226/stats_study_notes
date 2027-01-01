"""第4章の検算。本文と解答の数値、有限の反例、恒等式を確かめる。乱数は使わない。

使い方: python verify/check_ch04.py   （不一致があれば AssertionError で非0終了）

定数の出典: k_B と N_A は SI の定義値。水素・酸素・水の値は CODATA Key Values（公開されている表）。
ATP などの生成の値は Alberty (1994) の Table III（IUBMB が公開しているウェブ版）。
水の表面張力 0.073 J/m^2 は PH1 第1章の演習の値。N_A b = 0.040 L、演習4.6 の a と b、
体積変化 10 cm^3、演習4.10 のゴムの値は、本文で仮定した値。
"""
import math

import numpy as np
import sympy as sp
from scipy.optimize import brentq, minimize, minimize_scalar

KB, NA = 1.380649e-23, 6.02214076e23
R = KB * NA
log = math.log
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


# ---------- 記号 ----------
U, V, N, T, S, k, c, p, mu = sp.symbols("U V N T S k c p mu", positive=True)
Ts, vs, ss = sp.symbols("T_s v_s s_s", positive=True)
us, ps = c * k * Ts, k * Ts / vs
a, b, lam, s0, b0 = sp.symbols("a b lambda s_0 b_0", positive=True)

# ---------- 4.1節：同じ U(T,V) の2つの気体 ----------
pA, pB = R * 300 / 1e-3, R * 300 / (1e-3 - 0.040e-3)
digit(pA, "2.49e6", "p_A"); digit(pB, "2.60e6", "p_B"); digit(100 * (pB / pA - 1), "4", "圧力の差（%）")
for P in (N * k * T / V, N * k * T / (V - N * b)):
    zero(T * sp.diff(P, T) - P, "T dp/dT - p = 0")
g = -N * k * sp.log(1 - N * b / V)
zero(-T * sp.diff(g, V) - (N * k * T / (V - N * b) - N * k * T / V), "圧力の差 = -T g'(V)")

# ---------- 4.2節：基準の自由度と化学ポテンシャル ----------
Sid = N * k * (c * sp.log(U / (N * us)) + sp.log(V / (N * vs))) + N * ss
Sshift = Sid.subs(U, U - b0 * N) + s0 * N
T1 = 1 / sp.diff(Sid, U)
mu_of = lambda X: sp.simplify(-sp.diff(X, N) / sp.diff(X, U))
zero(mu_of(Sshift) - (mu_of(Sid).subs(U, U - b0 * N) + b0 - s0 * T1.subs(U, U - b0 * N)), "mu' = mu + b0 - s0 T")
digit(KB * 300 * log(2), "2.87e-21", "k_B T log2"); digit(R * 300 * log(2) / 1e3, "1.73", "RT log2（kJ）")
digit(R * log(2), "5.76", "R log2")

# ---------- 4.3節：最大の原理の例 ----------
x = sp.symbols("x", positive=True)  # 断熱で動く仕切り：U1/U = V1/V = x、U = (3/2) pV
Sx = sum(Sid.subs(c, sp.Rational(3, 2)).subs({U: U * f, V: V * f}, simultaneous=True) for f in (x, 1 - x))
zero(sp.diff(Sx - sp.Rational(5, 2) * N * k * sp.log(x * (1 - x)), x), "S = (5/2)Nk log x(1-x) + 定数")
ok(sp.solve(sp.diff(sp.log(x * (1 - x)), x), x) == [sp.Rational(1, 2)], "最大は x = 1/2")
Sm = Sid.subs(c, sp.Rational(3, 2))
Tm_, pm_ = 1 / sp.diff(Sm, U), sp.diff(Sm, V) / sp.diff(Sm, U)
st1, st2 = ({U: U * f, V: V * f} for f in (x, 1 - x))
zero(pm_.subs(st1, simultaneous=True) - pm_.subs(st2, simultaneous=True), "圧力はどの x でも等しい")
zero(Tm_.subs(st1, simultaneous=True) / Tm_.subs(st2, simultaneous=True) - x / (1 - x), "温度の比は x/(1-x)")
digit(2.5 * log(3 / 16), "-4.18", "x=1/4 で止まったときの値"); digit(2.5 * log(1 / 4), "-3.47", "最大の値")
# X1 = tX はどれも同じ最大の S をもつ（仕切りが熱、体積、粒子を全部通すとき）
tt = sp.symbols("t", positive=True)
Xsc = lambda q: {U: q * U, V: q * V, N: q * N}
zero(Sid.subs(Xsc(tt), simultaneous=True) + Sid.subs(Xsc(1 - tt), simultaneous=True) - Sid, "S(tX) + S((1-t)X) = S(X)")
# 理想気体の S は凹（ヘッセ行列の固有値が 0 以下。1次同次なので X の方向は 0）
H = sp.hessian(Sid.subs(c, sp.Rational(3, 2)).subs({k: 1, Ts: 1, vs: 1, ss: 0}), (U, V, N))
for pt in ((1, 1, 1), (2.0, 0.3, 1.5), (0.2, 5.0, 0.7)):
    M = np.array(H.subs(dict(zip((U, V, N), pt))), float)
    ev = np.linalg.eigvalsh(M)
    ok(ev[-1] < 1e-9 * abs(ev[0]) and np.abs(M @ np.array(pt, float)).max() < 1e-9 * abs(ev[0]), "S の凹性と 1次同次")

# ---------- 4.4節：オイラー、液滴、重力 ----------
zero(Sid.subs({U: lam * U, V: lam * V, N: lam * N}, simultaneous=True) - lam * Sid, "S は 1次同次")
digit(18e-6 * 1.0e5, "1.8", "水の dmu（J/mol）"); digit(R * 300 * log(2), "1.73e3", "気体の dmu")
v = 18e-6 / NA
digit(v, "3.0e-29", "水1分子の体積")
sig = 0.073
for r, t in ((1e-3, "1.6e-6"), (10e-9, "0.16"), (1e-9, "1.6")):
    digit(3 * sig * v / r / (KB * 300), t, f"液滴 r={r}")
digit(2 ** (2 / 3), "1.59", "表面積の比"); digit(2 ** (-1 / 3), "0.79", "2つの合計に対する比"); digit(2 ** (5 / 3), "3.2", "重力の比（1つに対する）"); digit(2 ** (5 / 3) / 2, "1.6", "重力の比（2つの合計に対する）")
rr, Rs, rho, GN = sp.symbols("r R_s rho G_N", positive=True)
E = -sp.integrate(GN / rr * sp.Rational(4, 3) * sp.pi * rho * rr**3 * 4 * sp.pi * rho * rr**2, (rr, 0, Rs))
Mm = sp.Rational(4, 3) * sp.pi * rho * Rs**3
zero(E + sp.Rational(3, 5) * GN * Mm**2 / Rs, "球の重力エネルギー")
digit(0.6 * 6.67e-11 * (4 / 3 * math.pi * 1000), "1.7e-7", "水の球 1 m（J/kg）")
digit(0.6 * 6.67e-11 * 6.0e24 / 6.4e6, "4e7", "地球の大きさ（J/kg）")
digit(KB * 300 / (0.018 / NA), "1.4e5", "k_BT/m（J/kg）")

# ---------- 4.5節：凸でない U の反例、定理4.14 の反例、折れ目 ----------
Uw = lambda s: 0.25 * (s * s - 1) ** 2
grid = np.linspace(-4, 4, 80001)
Fw = lambda t: float(np.min(Uw(grid) - t * grid))
ts = np.linspace(-2, 2, 401)
vals = [Fw(t) for t in ts]
ok(all(f <= -abs(t) + 1e-12 for f, t in zip(vals, ts)), "F(T) <= -|T|")
ok(abs(max(vals)) < 1e-9 and Uw(0) == 0.25, "sup F = 0 で、U(0) = 1/4 は戻らない")
s = sp.symbols("s", real=True)
sstar = sp.log(T)
zero((sp.exp(s) - T * s).subs(s, sstar) - (T - T * sp.log(T)), "inf(e^S - TS) = T - T log T")
# 氷と水：H(S) が線分を含むとき、G の左右の微分は -S氷、-S水 に近い
Tm, dSm = 273.15, 3.34e5 / 273.15
digit(dSm, "1.22e3", "融解のエントロピー")
Hs = lambda q: np.where(q < 0, Tm * q + 1e-2 * q * q, np.where(q > dSm, Tm * q + 1e-2 * (q - dSm) ** 2, Tm * q))
qg = np.linspace(-1000, 2500, 700001)
Gf = lambda t: float(np.min(Hs(qg) - t * qg))
h = 0.01
near((Gf(Tm + h) - Gf(Tm)) / h, -dSm, 1e-2, "右微分 = -S水")
ok(abs((Gf(Tm) - Gf(Tm - h)) / h) < 1e-2 * dSm, "左微分 = -S氷（=0 に選んだ）")

# 体積を止めた2相共存では、U(S) は1次関数でなく、T は S とともに上がる（ファンデルワールス流体、還元単位、c = 3/2、V = 2Vc）
# p = 8T/(3v-1) - 3/v^2、s = (8/3){1.5 log T + log(3v-1)}
prs = lambda t, w_: 8 * t / (3 * w_ - 1) - 3 / w_**2
def coexist(t):
    """等圧と等面積の条件から、液体と気体の体積を出す"""
    ext = np.sort([z.real for z in np.roots([4 * t, -9, 6, -1]) if abs(z.imag) < 1e-9 and z.real > 1 / 3])
    lo, hi = ext[-2:]
    def ends(P):
        rs = np.sort([z.real for z in np.roots([3 * P, -(P + 8 * t), 9, -3]) if abs(z.imag) < 1e-9])
        return rs[0], rs[-1]
    def area(P):
        vl_, vg_ = ends(P)
        return 8 * t / 3 * log((3 * vg_ - 1) / (3 * vl_ - 1)) + 3 / vg_ - 3 / vl_ - P * (vg_ - vl_)
    P = brentq(area, max(prs(t, lo), 0) + 1e-6, prs(t, hi) - 1e-6, xtol=1e-13)
    return (P, *ends(P))
def fixedV(t, vbar=2.0):
    P, vl_, vg_ = coexist(t)
    y = (vbar - vl_) / (vg_ - vl_)
    ok(0 < y < 1, "共存している")
    s_ = lambda w_: 8 / 3 * (1.5 * log(t) + log(3 * w_ - 1))
    u_ = lambda w_: 4 * t - 3 / w_
    return (1 - y) * s_(vl_) + y * s_(vg_), (1 - y) * u_(vl_) + y * u_(vg_)
Tl = np.linspace(0.82, 0.90, 9)
Sl, Ul = np.array([fixedV(float(t)) for t in Tl]).T
ok(np.all(np.diff(Sl) > 0), "体積を止めた共存で、T は S の狭義の増加関数")
near((Ul[2] - Ul[0]) / (Sl[2] - Sl[0]), Tl[1], 2e-3, "dU/dS = T（低いほう）"); near((Ul[8] - Ul[6]) / (Sl[8] - Sl[6]), Tl[7], 2e-3, "dU/dS = T（高いほう）")

# 命題4.13(2)：H、G、Omega から U を戻す（c = 3/2、k = T* = v* = 1、s* = 0、状態は S = 0.7、V = 2、N = 1）
U00 = 1.5 * math.exp((0.7 - log(2.0)) / 1.5)
Hn = lambda p_: 2.5 * p_**0.4 * math.exp(0.7 / 2.5)
Gn = lambda t, p_: t * (2.5 - 2.5 * log(t) + log(p_))
On = lambda t, m_: -2.0 * t**2.5 * math.exp(m_ / t - 2.5)
q = minimize_scalar(lambda z: -(Hn(math.exp(z)) - 2.0 * math.exp(z)), bracket=(-2, 1)); near(-q.fun, U00, 1e-8, "U = max{H - pV}")
q = minimize(lambda z: -(Gn(math.exp(z[0]), math.exp(z[1])) + 0.7 * math.exp(z[0]) - 2.0 * math.exp(z[1])), [0.0, 0.0], method="Nelder-Mead", options={"xatol": 1e-9, "fatol": 1e-13}); near(-q.fun, U00, 1e-8, "U = max{G + TS - pV}")
q = minimize(lambda z: -(On(math.exp(z[0]), z[1]) + 0.7 * math.exp(z[0]) + z[1]), [0.0, 0.5], method="Nelder-Mead", options={"xatol": 1e-9, "fatol": 1e-13}); near(-q.fun, U00, 1e-8, "U = max{Omega + TS + mu N}")

# ---------- 4.6節：熱源の中の仕切り（出発点を変えて最小を確かめる） ----------
RT = R * 300
Fv = lambda v1: -0.30 * RT * log(v1) - 0.10 * RT * log(10 - v1)
m = minimize_scalar(Fv, bounds=(0.01, 9.99), method="bounded", options={"xatol": 1e-9})
near(m.x, 7.5, 1e-5, "V1 = 7.5 L")
for st in (0.5, 2.0, 5.0, 9.5):
    q = minimize(lambda z: Fv(10 / (1 + math.exp(-z[0]))) / RT, [log(st / (10 - st))], method="BFGS")
    near(10 / (1 + math.exp(-q.x[0])), 7.5, 1e-4, f"出発点 {st} L")
dF = Fv(7.5) - Fv(5.0)
digit(dF, "-1.3e2", "dF"); digit(-2494 * 0.0522, "-1.3e2", "与えた log での dF"); digit(2494 * 0.0522 / 300, "0.43", "全体のエントロピーの増え（問題で与えた3桁の log を使う）"); near(-dF / 300, 0.43, 0.015, "正確な log では 0.435"); digit(0.3 * 0.405 - 0.1 * 0.693, "0.0522", "log の和")
# Φ = U - T_ext S を U と V1 の両方で最小にしても同じ点（c = 3/2、左右の U を独立に動かす）
def Phi(z):
    t1, t2, v1 = math.exp(z[0]), math.exp(z[1]), 1 / (1 + math.exp(-z[2]))
    e = 1.5 * (0.3 * t1 + 0.1 * t2)
    ent = 0.3 * (1.5 * log(t1) + log(v1)) + 0.1 * (1.5 * log(t2) + log(1 - v1))
    return e - ent  # 温度は T_ext 単位、エネルギーは RT_ext 単位
for st in ([0.5, -0.5, 0.0], [-1.0, 1.0, -2.0], [0.0, 0.0, 3.0]):
    q = minimize(Phi, st, method="BFGS", options={"gtol": 1e-9})
    ok(abs(q.x[0]) < 1e-4 and abs(q.x[1]) < 1e-4 and abs(1 / (1 + math.exp(-q.x[2])) - 0.75) < 1e-4, "T = T_ext、V1 = 0.75V")

# ---------- 4.7節：理想気体の全ポテンシャル ----------
zero(1 / sp.diff(Sid, U) - U / (c * N * k), "U = cNk T")
zero(sp.diff(Sid, V) / sp.diff(Sid, U) - U / (c * V), "pV = NkT")
muTV = k * T * (c + 1 - c * sp.log(T / Ts) - sp.log(V / (N * vs))) - T * ss
zero(mu_of(Sid).subs(U, c * N * k * T) - muTV, "mu(T,V,N)")
F = N * k * T * (c - c * sp.log(T / Ts) - sp.log(V / (N * vs))) - N * T * ss
STV = Sid.subs(U, c * N * k * T)
zero(F - (c * N * k * T - T * STV), "F = U - TS")
zero(-sp.diff(F, T) - STV, "S = -dF/dT"); zero(-sp.diff(F, V) - N * k * T / V, "p = -dF/dV"); zero(sp.diff(F, N) - muTV, "mu = dF/dN")
zero(sp.diff(F, T, 2) + c * N * k / T, "F_TT = -C_V/T"); zero(sp.diff(F, V, 2) - N * k * T / V**2, "F_VV = NkT/V^2")
Hh = (c + 1) * N * k * Ts * (p / ps) ** (1 / (c + 1)) * sp.exp((S - N * ss) / ((c + 1) * N * k))
TH = Hh / ((c + 1) * N * k)
zero(sp.diff(Hh, S) - TH, "T = dH/dS"); zero(sp.diff(Hh, p) - N * k * TH / p, "V = dH/dp")
zero(sp.log(TH / Ts) - ((S - N * ss) / (N * k) + sp.log(p / ps)) / (c + 1), "S(T,p) と合う")
G = N * k * T * (c + 1 - (c + 1) * sp.log(T / Ts) + sp.log(p / ps)) - N * T * ss
zero(sp.diff(G, p) - N * k * T / p, "V = dG/dp")
zero(G / N - muTV.subs(V, N * k * T / p), "G = mu N"); zero(sp.diff(G, T) + STV.subs(V, N * k * T / p), "S = -dG/dT")
Pm = ps * (T / Ts) ** (c + 1) * sp.exp((mu + T * ss) / (k * T) - c - 1)
zero(sp.log(Pm.subs(mu, muTV)) - sp.log(N * k * T / V), "Omega = -pV")
zero((F + V * N * k * T / V - muTV * N), "F + pV = mu N")
# 数値で：下限の定義 (4.8) と、出した式が合う（c = 3/2、k = T* = v* = 1、s* = 0、N = 1）
Unum = lambda S_, V_, N_: 1.5 * N_ * math.exp((S_ / N_ - log(V_ / N_)) / 1.5)
num = {c: sp.Rational(3, 2), k: 1, Ts: 1, vs: 1, ss: 0}
q = minimize_scalar(lambda S_: Unum(S_, 2.0, 1.0) - 1.3 * S_, bracket=(-1, 1))
near(q.fun, float(F.subs(num).subs({T: 1.3, V: 2, N: 1})), 1e-8, "F = inf")
q = minimize_scalar(lambda lv: Unum(0.7, math.exp(lv), 1.0) + 0.6 * math.exp(lv), bracket=(-1, 1))
near(q.fun, float(Hh.subs(num).subs({S: 0.7, p: 0.6, N: 1})), 1e-8, "H = inf")
q = minimize(lambda z: Unum(z[0], math.exp(z[1]), 1.0) - 1.3 * z[0] + 0.6 * math.exp(z[1]), [0, 0], method="BFGS")
near(q.fun, float(G.subs(num).subs({T: 1.3, p: 0.6, N: 1})), 1e-7, "G = inf")
q = minimize(lambda z: Unum(z[0], 2.0, math.exp(z[1])) - 1.3 * z[0] + 0.4 * math.exp(z[1]), [0, 0], method="BFGS")
near(q.fun, float((-2 * Pm).subs(mu, sp.Symbol("m")).subs(num).subs({T: 1.3, sp.Symbol("m"): -0.4})), 1e-7, "Omega = inf")

# ---------- 4.8節：グルコースと ATP（kJ/mol、T = 298.15 K） ----------
Hf = dict(ATP=-2981.79, ADP=-2000.19, G6P=-2279.09, Glc=-1267.11, Pi=-1299.13, W=-286.65)
Gt = dict(ATP=-2102.88, ADP=-1231.48, G6P=-1318.99, Glc=-426.70, Pi=-1059.55, W=-155.66)
rea = (("G6P", "W", "Glc", "Pi"), ("ADP", "Pi", "ATP", "W"), ("ADP", "G6P", "ATP", "Glc"))
txt = (("0.50", "-11.10", "11.60"), ("-30.88", "1.61", "-32.49"), ("-30.38", "-9.49", "-20.89"))
for (r1, r2, l1, l2), (th, tts, tg) in zip(rea, txt):
    dh, dg = (D[r1] + D[r2] - D[l1] - D[l2] for D in (Hf, Gt))
    digit(dh, th, "dH"); digit(dh - dg, tts, "T dS"); digit(dg, tg, "dG")
w1 = 32.49e3 / NA
digit(w1, "5.4e-20", "ATP 1個（J）"); digit(w1 / 1e-21, "54", "pN nm"); digit(w1 / (KB * 298.15), "13", "k_BT の倍数")
ok(6 * 8 == 48 and 48 < w1 / 1e-21, "6 pN x 8 nm = 48 pN nm"); digit(1e5 * 10e-6, "1", "p dV（J）")

# ---------- 演習 4.1(d)：25 度の部屋で 0 度の氷 1 kg が融ける ----------
digit(298 * 1.22e3, "3.64e5", "T_ext dS"); digit(3.34e5 - 298 * 1.22e3, "-3.0e4", "dPhi"); digit(3.34e5 - 298 * 3.34e5 / 273.15, "-3.0e4", "dPhi（丸めない値）")

# ---------- 演習 4.2, 4.3 ----------
digit(R * 300 * log(2) / 1.8, "9.6e2", "1/960")
dS = 69.95 - 130.68 - 205.15 / 2
ok(abs(dS + 163.31) <= 0.0051, "dS（-163.305 を丸めた値）")
TdS = 298.15 * dS / 1e3
digit(TdS, "-48.69", "TdS"); digit(-285.83 - TdS, "-237.14", "dG")
pdV = -1.5 * R * 298.15 / 1e3
digit(pdV, "-3.72", "p dV"); digit(-285.83 - pdV, "-282.11", "dU"); digit(-285.83 - TdS - pdV, "-233.42", "dF")
digit(285.83 * (1 - 298 / 600), "144", "熱機関（kJ）"); digit(237.14 - 3.72, "233.42", "仕事の合計")

# ---------- 演習 4.4 ----------
al, uu, vv, ep = sp.symbols("alpha u_s v_u epsilon", positive=True)
Sa = al * sp.sqrt(N * U) + N * k * sp.log(V / (N * vs))
Sb, Sc = N * k * sp.log(U * V / (uu * vv)), al * U**2 / V
sc = lambda X: X.subs({U: lam * U, V: lam * V, N: lam * N}, simultaneous=True) - lam * X
zero(sc(Sa), "(a) 1次同次"); zero(sc(Sc), "(c) 1次同次"); ok(sp.simplify(sp.expand_log(sc(Sb), force=True)) != 0, "(b) は 1次同次でない")
UT = al**2 * N * T**2 / 4
zero((1 / sp.diff(Sa, U)).subs(U, UT) - T, "U = alpha^2 N T^2/4")
mua = -al**2 * T**2 / 4 - k * T * sp.log(V / (N * vs)) + k * T
zero(mu_of(Sa).subs(U, UT) - mua, "(a) の mu")
zero(T * Sa.subs(U, UT) - N * k * T + mua * N - UT, "(a) のオイラーの関係式")
zero(Sb.subs({U: 2 * U, V: 2 * V, N: 2 * N}, simultaneous=True) - 2 * Sb - 4 * N * k * sp.log(2), "(b) の増え 4Nk log2")
zero(Sc.subs(U, U + ep) + Sc.subs(U, U - ep) - al * (2 * U**2 + 2 * ep**2) / V, "(c) の合計")

# ---------- 演習 4.5 ----------
digit(8.314 * 288 / (0.029 * 9.8), "8.4e3", "1/e の高さ")
# 系4.7 の仮定と、重力がある場合：体積の等しい2つの部分（c = 3/2、k = T* = v* = 1、s* = 0、V = 1）で、全体の S を数値で最大にする。
# G = mg(z2 - z1)。変わらないのは U1 + U2 + G N2 = 10 と N1 + N2 = 4。G = 0 なら mu、G = 1 なら mu + mgz がそろう。
s2 = lambda u, n: n * (1.5 * log(u / (1.5 * n)) - log(n))
mu2 = lambda u, n: (t := u / (1.5 * n)) * (2.5 - 1.5 * log(t) + log(n))
for G in (0.0, 1.0):
    def tot(z):  # z = (N1, U1)
        n1, u1 = z
        n2, u2 = 4 - n1, 10 - G * (4 - n1) - u1
        return -(s2(u1, n1) + s2(u2, n2)) if min(n1, n2, u1, u2) > 0 else 1e9
    for st in ([1.0, 2.0], [3.0, 5.0], [2.0, 7.0]):
        q = minimize(tot, st, method="Nelder-Mead", options={"xatol": 1e-9, "fatol": 1e-14, "maxiter": 4000})
        n1, u1 = q.x
        n2, u2 = 4 - n1, 10 - G * (4 - n1) - u1
        near(u1 / n1, u2 / n2, 1e-5, "温度がそろう")
        ok(abs(mu2(u1, n1) - mu2(u2, n2) - G) < 1e-5, "mu の差が mg(z2 - z1) に等しい")
        near(n2 / n1, math.exp(-G * 1.5 * n1 / u1), 1e-5, "分子の数の比")

# ---------- 演習 4.6 ----------
ph = sp.Function("varphi")(T)
Fw_ = N * ph - N * k * T * sp.log((V - N * b) / (N * vs)) - a * N**2 / V
pw, Sw, muw = -sp.diff(Fw_, V), -sp.diff(Fw_, T), sp.diff(Fw_, N)
zero(pw - (N * k * T / (V - N * b) - a * N**2 / V**2), "p"); zero(Fw_ + T * Sw - (N * (ph - T * sp.diff(ph, T)) - a * N**2 / V), "U に b がない")
zero(muw - (ph - k * T * sp.log((V - N * b) / (N * vs)) + k * T + N * b * k * T / (V - N * b) - 2 * a * N / V), "mu")
ok(sp.simplify(Fw_ + pw * V - muw * N) == 0, "F = -pV + mu N")
pv, p0 = R * 300 / (1e-3 - 4.3e-5) - 0.36 / 1e-6, R * 300 / 1e-3 - 0.36 / 1e-6
digit(pv, "2.25e6", "p"); digit(p0, "2.13e6", "b=0 の p"); digit(100 * (1 - p0 / pv), "5", "差（%）")
t1, t2 = R * 200 / (1.3e-4 - 4.3e-5) ** 2, 2 * 0.36 / 1.3e-4**3
digit(t1, "2.20e11", "第1項"); digit(t2, "3.28e11", "第2項"); ok(t1 < t2, "F_VV < 0")

# ---------- 演習 4.7 ----------
C1, th = 10.0, 1 / 30
Phi1 = -C1 * 300 * (th - log(1 + th))
digit(Phi1, "-1.6", "dPhi"); digit(-10 * 300 * (0.03333 - 0.03279), "-1.6", "与えた log での値"); digit(log(31 / 30), "0.03279", "log(31/30)")
for C, t in ((4180.0, "0.24"), (41.8, "19")):
    d = C1 * th / (C + C1)
    exact = (C + C1) * log(1 + d) - C1 * log(1 + th)
    ideal = -Phi1 / 300
    ok(0 < exact < ideal, "有限の水槽では増えが小さい")
    digit(100 * C1 / (C + C1), t, "ずれの割合（%）")
    near((ideal - exact) / ideal, C1 / (C + C1), 0.03, "近似の割合と正確な割合")

# ---------- 演習 4.8 ----------
f0, sg, vl = sp.symbols("f_0 sigma v", positive=True)
rN = (3 * N * vl / (4 * sp.pi)) ** sp.Rational(1, 3)
Fd = N * f0 + 4 * sp.pi * rN**2 * sg
ok(sp.simplify(sp.diff(Fd, N) - f0 - 2 * sg * vl / rN) == 0, "mu = f0 + 2 sigma v/r")
ok(sp.simplify(Fd - N * sp.diff(Fd, N) - sg * 4 * sp.pi * rN**2 / 3) == 0, "F - mu N = sigma A/3")
e1 = 4 * math.pi * 1e-16 * sig
digit(e1, "9.17e-17", "表面のエネルギー"); digit((1.587 - 2) * e1, "-3.79e-17", "dF")
digit((1.587 - 2) * e1 / 4.14e-21, "-9.15e3", "dF / k_BT"); digit((1.587 - 2) * 9.17e-17 / 4.14e-21, "-9.15e3", "dF / k_BT（丸めた値から）"); digit(-3.79e-17 / 4.14e-21, "-9.15e3", "dF / k_BT（書いた dF から）")
vd, Ntot = 3.0e-29, 2e5  # 大きさの違う2つの水滴：小から大へ移ると F の和が減る
Fs = lambda n: 4 * math.pi * (3 * n * vd / (4 * math.pi)) ** (2 / 3) * sig
ok(Fs(0.4e5 - 100) + Fs(1.6e5 + 100) < Fs(0.4e5) + Fs(1.6e5), "小さい水滴から大きい水滴へ移ると F の和が減る")
digit(3 * sig * 3.0e-29 / 4.14e-23, "1.6e-7", "半径")

# ---------- 演習 4.9：理想気体で (1)(3)(4)(5) ----------
NP, SP = V * sp.diff(Pm, mu), V * sp.diff(Pm, T)
zero(NP - Pm * V / (k * T), "PV = NkT"); zero(SP - (NP * k * (c + 1) - NP * mu / T), "S = Nk(c+1) - N mu/T")
zero(T * SP - Pm * V + mu * NP - c * NP * k * T, "U = cNkT")
muU = muTV.subs(T, U / (c * N * k))
zero(SP.subs(mu, muTV).subs(T, U / (c * N * k)) - Sid, "S(U,V,N) に戻る")
T0, p0_, m0 = 1.3, 0.6, float(muTV.subs(num).subs({T: 1.3, V: 1.3 / 0.6, N: 1}))
gap = [Unum(s_, v_, n_) - T0 * s_ + p0_ * v_ - m0 * n_ for s_ in np.linspace(-6, 8, 57) for v_ in np.geomspace(0.05, 20, 31) for n_ in np.geomspace(0.05, 20, 31)]
ok(min(gap) > -1e-9, "U - T0 S + p0 V - mu0 N >= 0"); S0 = float(STV.subs(num).subs({T: 1.3, V: 1.3 / 0.6, N: 1}))
ok(abs(Unum(S0, 1.3 / 0.6, 1) - T0 * S0 + p0_ * 1.3 / 0.6 - m0) < 1e-12, "等号")
Pn = lambda t, m_: t**2.5 * math.exp(m_ / t - 2.5)
for st in ([0.0, 0.0], [1.0, -2.0], [-0.7, 1.0]):
    q = minimize(lambda z: (1.8 + Pn(math.exp(z[0]), z[1]) * 2.0 - z[1]) / math.exp(z[0]), st, method="Nelder-Mead", options={"xatol": 1e-10, "fatol": 1e-13, "maxiter": 4000})
    near(q.fun, float(Sid.subs(num).subs({U: 1.8, V: 2, N: 1})), 1e-7, "min{(U + PV - mu N)/T} = S")

# ---------- 演習 4.10 ----------
L = sp.symbols("L", positive=True)
hh = L**2 / 2 + 1 / L - sp.Rational(3, 2)
zero(sp.diff(hh, L) - (L - L**-2), "h' = L - L^-2"); zero(sp.diff(hh, L, 2) - (1 + 2 / L**3), "h'' > 0"); ok(hh.subs(L, 1) == 0 and hh.subs(L, 2) == 1, "h(1)=0, h(2)=1")
A0, l0 = 4.0e-3, 0.10
w = A0 * 300 * (2 - 0.25)
digit(w, "2.1", "w"); Q = -w * l0
digit(Q, "-0.21", "Q"); dSr, dSe = -A0 * l0, -Q / 300
digit(dSr, "-4.0e-4", "ゴム"); digit(dSe, "7.0e-4", "熱源"); digit(dSr + dSe, "3.0e-4", "合計")
dPhi = -300 * dSr - w * l0
digit(dPhi, "-0.09", "dPhi"); near(-dPhi / 300, dSr + dSe, 1e-12, "-dPhi/T = 全体の増え")
root = lambda t: brentq(lambda z: A0 * t * (z - z**-2) - w, 0.5, 5, xtol=1e-14)
dl = (root(300.01) - root(299.99)) / 0.02
near(dl, -1.75 / (300 * 1.25), 1e-6, "dlambda/dT（数値微分）"); digit(dl, "-4.7e-3", "dlambda/dT"); digit(-dl * l0 * 1e3, "0.47", "mm")
for st in (0.3, 1.0, 4.0):
    q = minimize(lambda z: A0 * 300 * (math.exp(2 * z[0]) / 2 + math.exp(-z[0])) - w * math.exp(z[0]), [log(st)], method="BFGS")
    near(math.exp(q.x[0]), 2.0, 1e-5, "ただ1つの最小点")
Yf = lambda f: min(A0 * 300 * l0 * (z * z / 2 + 1 / z - 1.5) - f * l0 * z for z in [brentq(lambda y: A0 * 300 * (y - y**-2) - f, 0.05, 50, xtol=1e-14)])
near((Yf(w + 1e-4) - Yf(w - 1e-4)) / 2e-4, -2 * l0, 1e-6, "dY/df = -l")
ok(Yf(w + 0.1) + Yf(w - 0.1) < 2 * Yf(w), "Y は f について凹")

print(f"check_ch04: {count} 件すべて一致")
