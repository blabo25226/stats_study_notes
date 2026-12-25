"""第1章の検算。本文と解答の数値、有限の反例、恒等式を確かめる。乱数は使わない（乱数の実験は sim_ch01.py）。

使い方: python verify/check_ch01.py   （不一致があれば AssertionError で非0終了）

定数の出典: k_B, N_A, h, c, 1 eV は SI の定義値。窒素の振動の波数 2358.57 /cm、1段目の間隔 2329.9168 /cm、
回転の定数 1.998241 /cm は NIST Chemistry WebBook。窒素の分子の直径 0.364 nm は kinetic diameter の表の値
（英語版ウィキペディアの表で見た。もとの本 Ismail ほか『Gas Separation Membranes』2015 は読んでいない）。
窒素 4.65e-26 kg、ヘリウム 6.65e-27 kg は、モル質量 28.0、4.00 g/mol を N_A で割った値。
宇宙の年齢 1.4e10 年は PH4 第10章で使った値。
"""
import itertools
import math
from fractions import Fraction

import numpy as np
import sympy as sp
from scipy.integrate import quad
from scipy.special import beta as B, gamma, gammaln, j0
from scipy.stats import beta as betadist, chi2, norm

KB, NA, H, C, EV = 1.380649e-23, 6.02214076e23, 6.62607015e-34, 299792458.0, 1.602176634e-19
HBAR, R = H / (2 * math.pi), KB * NA
M_N2, M_HE = 4.65e-26, 6.65e-27
log, sqrt, pi, exp = math.log, math.sqrt, math.pi, math.exp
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


near(28.0e-3 / NA, M_N2, 1e-3, "窒素の質量"); near(4.00e-3 / NA, M_HE, 2e-3, "ヘリウムの質量")

# ---------- 1.1節 ----------
N1L = 1.0e5 * 1.0e-3 / (KB * 300)
digit(N1L, "2.4e22", "1 L の分子の数"); digit(6 * N1L, "1.4e23", "数の個数")

# ---------- 1.2節：左右の分子 ----------
for N in (10, 100, 1000):
    p = [math.comb(N, n) / 2**N for n in range(N + 1)]
    ok(abs(sum(n * q for n, q in enumerate(p)) - N / 2) < 1e-9, "平均")
    ok(abs(sum((n - N / 2) ** 2 * q for n, q in enumerate(p)) - N / 4) < 1e-6, "分散")
    for d in (0.02, 0.05, 0.1, 0.2, 0.4):
        t = sum(q for n, q in enumerate(p) if abs(n / N - 0.5) >= d - 1e-12)
        ok(t <= 1 / (4 * N * d * d) + 1e-12 and t <= 2 * exp(-2 * N * d * d) + 1e-12, "命題の2つの上界")
for t in np.linspace(-20, 20, 401):
    ok(math.cosh(t / 2) <= exp(t * t / 8) * (1 + 1e-14), "cosh の上界")
digit(2 * exp(-48), "2.9e-21", "1立方マイクロメートル、ずれ 1e-3")
digit(1 / sqrt(2.4e7), "2.0e-4", "割合の揺れ")
digit(1 - math.comb(10, 5) / 2**10, "0.754", "N=10 の反例")
digit(R * log(2), "5.76", "自由膨張 1 mol")
near(math.comb(4, 2) / 16, 0.375, 1e-12, "N=4"); ok(math.comb(10, 6) == 210, "左に6個の並び")

# ---------- 1.4節：量子の事実 ----------
nu = 2358.57 * 100 * C
digit(nu, "7.07e13", "窒素の振動数"); digit(H * nu, "4.69e-20", "hν"); digit(H * nu / (KB * 300), "11.3", "hν/kT")
digit((1 - 2329.9168 / 2358.57) * 100, "1", "実際の1段目は約1%小さい")
brot = 1.998241 * 100 * C * H   # 回転の1段の目安 hbar^2/2I
digit(brot, "4.0e-23", "窒素の回転"); near(KB * 300 / brot, 100, 0.05, "kT と回転の1段の比")
digit(4.9 * EV, "7.9e-19", "4.9 eV"); near(4.9 * EV / (KB * 300), 190, 5e-3, "4.9 eV / kT")
digit(HBAR, "1.05e-34", "hbar")
for e in np.linspace(0.5, 60.4, 700):   # E/(ħω) = e
    cnt = math.floor(e - 0.5) + 1
    ok(abs(cnt - e) <= 0.5 + 1e-9, "振動子の状態の数と面積/h の差は 1/2 以下")
for k in range(12):  # 2次元振動子の縮退
    ok(sum(1 for a in range(k + 1) for b in range(k + 1) if a + b == k) == k + 1, "縮退 k+1")

# ---------- 1.5節：状態数 ----------
for a in (0.5, 1.5, 10, 1000.0):
    for u in (1e-8, 1e-4, 0.01, 0.3, 1.0):   # u = δE/E
        d = -log(-math.expm1(a * math.log1p(-u))) if u < 1 else 0.0
        ok(-1e-9 <= d <= log(1 + 1 / (a * u)) + 1e-9, "logΣ - logW の評価")
E1L = 1.5 * N1L * KB * 300
near(E1L, 150, 1e-9, "1 L の気体のエネルギー")
lam3 = (H / sqrt(2 * pi * M_N2 * KB * 300)) ** 3
logS = N1L * log(1e-3 * (2 * pi * M_N2 * E1L) ** 1.5 / H**3) - gammaln(1.5 * N1L + 1)
near(logS / N1L, log(1e-3 / lam3) + 1.5, 1e-9, "体積の式とスターリング")
near(log(1e-3) + 1.5 * log(4 * pi * M_N2 * E1L / (3 * N1L * H**2)) + 1.5, 69, 1e-2, "本文の途中の式")
digit(logS, "1.7e24", "logΣ"); near(logS / N1L, 69, 1e-2, "1個あたり")
logSN = (logS - gammaln(N1L + 1)) / N1L
near(logSN, 18, 1e-2, "N! で割ったとき")
digit(log(1 + 1 / (1.5 * N1L * 1e-30)), "17", "δE/E = 1e-30"); ok(log(1 + 1 / (1.5 * N1L * 1e-20)) < 0.003, "δE/E = 1e-20")
hh = lambda x: -x * log(x) - (1 - x) * log(1 - x)
digit(hh(0.75), "0.562", "h(3/4)"); digit(log(2), "0.693", "log 2")
N = 4000
lC = lambda N, n: gammaln(N + 1) - gammaln(n + 1) - gammaln(N - n + 1)
near(lC(N, 3000) / N, hh(0.75), 3e-3, "2準位の W")
cum = sum(math.comb(N, k) for k in range(3001))
near(float(sp.log(sp.Integer(cum)).evalf()) / N, log(2), 1e-4, "2準位の Σ")

# ---------- 1.7節：高次元 ----------
digit(0.9**150, "1.4e-7", "N=100, 1割"); digit(0.9**1.5, "0.85", "分子1個"); near(1.5 * N1L * 1e-20, 360, 1e-2, "指数")
ok(exp(-360) < 1e-156, "e^-360"); digit(1 - 0.9**3, "0.27", "d=3 の外側1割")


def cn(n, k=1):
    return exp(gammaln(n / 2) - gammaln((n - k) / 2) - k / 2 * log(n * pi))


for n in (4, 5, 20, 300):
    near(quad(lambda x: cn(n) * (1 - x * x / n) ** ((n - 3) / 2), -sqrt(n), sqrt(n))[0], 1, 1e-6, "密度の全積分")
near(cn(3) * 2 * sqrt(3), 1, 1e-12, "n=3 は一様")
near(quad(lambda r: 2 * pi * r * cn(9, 2) * (1 - r * r / 9) ** 2.5, 0, 3)[0], 1, 1e-8, "k=2 の密度")
near(cn(10**7), 1 / sqrt(2 * pi), 1e-6, "定数の極限")


def tv(n):  # 全変動距離 (1/2)∫|f_n - φ|
    f = lambda x: abs((cn(n) * max(0.0, 1 - x * x / n) ** ((n - 3) / 2)) - norm.pdf(x))
    s = sqrt(n)
    pts = [p for p in np.linspace(-s, s, 41)]
    return 0.5 * (sum(quad(f, a, b, limit=200)[0] for a, b in zip(pts, pts[1:])) + 2 * norm.sf(s))


t10, t100, t1000 = tv(10), tv(100), tv(1000)
print("全変動距離", t10, t100, t1000)
digit(t10, "0.040", "TV n=10"); digit(t100, "0.0035", "TV n=100"); digit(t1000, "0.00035", "TV n=1000")

# 反例1.10：k = d/2 のときの、2乗の和 S の分布と、カイ二乗分布の全変動距離（もとの距離の下界）
for d in (20, 200, 2000, 20000):
    k = d // 2
    near(d * d * betadist.var(k / 2, (d - k) / 2), 2 * k * (d - k) / (d + 2), 1e-9, "S の分散")
    g = np.linspace(0, d, 400001)
    diff = np.abs(betadist.pdf(g / d, k / 2, (d - k) / 2) / d - chi2.pdf(g, k))
    tvS = 0.5 * float(np.sum((diff[1:] + diff[:-1]) / 2) * (g[1] - g[0])) + 0.5 * chi2.sf(d, k)
    print("反例1.10", d, tvS); ok(tvS > 0.166, "0 に近づかない")
xc = sqrt(log(2))   # N(0,1/2) と N(0,1) の密度が交わる点
lim = 2 * (norm.cdf(xc * sqrt(2)) - norm.cdf(xc))
digit(lim, "0.166", "極限の2つの正規分布の距離"); near(tvS, lim, 1e-3, "d=20000 と極限")

# ---------- 1.8節：速度 ----------
s = sqrt(KB * 300 / M_N2)
digit(KB * 300, "4.14e-21", "kT"); digit(s, "298", "成分の標準偏差"); digit(s * sqrt(3), "517", "二乗平均")
digit(s * sqrt(8 / pi), "476", "平均の速さ"); digit(s * sqrt(2), "422", "最も多い速さ"); digit(1.5 * R, "12.5", "3R/2"); digit(2.5 * R, "20.8", "5R/2"); digit(3.5 * R, "29.1", "7R/2")
near(quad(lambda c: sqrt(2 / pi) * c**3 * exp(-c * c / 2), 0, 40)[0], sqrt(8 / pi), 1e-9, "平均の速さの式")
x = sp.symbols("x", positive=True)
zero(sp.diff(x**2 * sp.exp(-x**2 / 2), x).subs(x, sp.sqrt(2)), "最も多い速さの式")
zero(sp.integrate(x**2 * sp.exp(-x**2 / 2), (x, 0, sp.oo)) / sp.sqrt(2 * sp.pi) * 2 - 1, "圧力：半分の分子が 2m v_x")

flux = 1e5 / (KB * 300) * s / sqrt(2 * pi)
digit(1e5 / (KB * 300), "2.4e25", "数密度"); digit(flux, "2.9e27", "壁に当たる数"); near(flux, 1e5 / sqrt(2 * pi * M_N2 * KB * 300), 1e-12, "別の式")
digit(10 / (2 * M_N2 * 300) / (flux * 1e-4), "1.2", "PH3 の見積もりとの比（丸める前）"); digit(10 / (2 * M_N2 * 300), "3.6e23", "PH3 の見積もり、丸める前"); digit(1 / sqrt(2.9e23), "2e-12", "揺れ")
digit(chi2.sf(3, 3), "0.39", "速さが √3σ を超える割合")

# ---------- 1.9節：時間 ----------
digit(sqrt(2.9e-21), "5.4e-11", "√η"); digit(sqrt(2 / pi) * s, "238", "|v_x| の平均")
rate = 200 * 2.4e4
digit(rate, "4.8e6", "並びの変わる頻度"); digit(2.0**200 / rate, "3.3e53", "200個の時間")
digit(2.0**200 * 0.01 / (200 * 238) / 1e53, "3.4", "PH4 の見積もりの再帰の時間")
digit(1.4e10 * 3.156e7, "4.4e17", "宇宙の年齢"); digit(0.01 / 300, "3.3e-5", "圧力がならされる時間")

# ---------- 1.10節・1.11節：衝突 ----------
d0, nd = 0.364e-9, 1e5 / (KB * 300)
mfp = 1 / (sqrt(2) * pi * d0**2 * nd)
digit(mfp, "7e-8", "平均して進む距離"); near(mfp / d0, 200, 0.05, "直径との比"); digit(sqrt(8 / pi) * s / mfp, "7e9", "1秒の衝突の回数")
# 平面、直径1、密度 0.25、成分の分散1：頻度 2 d n <相対速さ>、<相対速さ> = sqrt(2) * sqrt(pi/2)
freq2 = 2 * 0.25 * sqrt(2) * sqrt(pi / 2)
digit(freq2, "0.9", "平面の衝突の頻度"); digit(freq2 * 3.73, "3", "t_kappa までの衝突の回数")
digit(40 / sqrt(2), "28", "箱を横切る時間")

# ---------- 演習 A2 ----------
ok([math.comb(4, n) for n in range(5)] == [1, 4, 6, 4, 1], "A2(1)")
digit(sqrt(2 / (100 * 3.1416)), "0.0798", "A2(2)"); near(math.comb(100, 50) / 2**100, 0.0796, 1e-3, "A2(2) 正確な値")
near(1 / (4 * 100 * 0.01), 0.25, 1e-12, "A2(3)"); digit(2 * 0.1353, "0.271", "A2(3)"); near(1 / (4 * 1e4 * 0.01), 0.0025, 1e-12, "A2(3)")
digit(sum(math.comb(100, n) for n in range(101) if abs(n - 50) >= 10) / 2**100, "0.057", "A2(3) 正確な値")
digit(200 / 2.303, "86.8", "A2(3) 桁")

# ---------- 演習 A3 ----------
digit(6.63e-34 * 7.07e13, "4.69e-20", "A3(1)"); digit(4.69e-20 / 4.14e-21, "11.3", "A3(1)"); digit(1e-3 / 6.63e-34, "1.5e30", "A3(3)")
ok(math.floor(10.4 - 0.5) + 1 == 10 and math.floor(10 - 0.5) + 1 == 10, "A3(4)")

# ---------- 演習 A4 ----------
digit(4.14e-21 / 6.65e-27, "6.23e5", "A4"); digit(sqrt(6.23e5), "789", "A4"); digit(789 * 1.732, "1367", "A4")
digit(sqrt(7.0), "2.65", "A4 比"); digit(150 * 0.01005, "1.5075", "A4"); digit(exp(-1.5075), "0.221", "A4") ; near(0.99**150, 0.2215, 1e-3, "A4")
digit(15000 * 0.01005 / 2.303, "65.5", "A4 桁"); digit(1.5 * 4.14e-21, "6.21e-21", "A4 1個のエネルギー")

# ---------- 演習 B1 ----------
a, b = sp.symbols("a b", positive=True)
N_ = sp.symbols("N", positive=True)
var = a * b / ((a + b) ** 2 * (a + b + 1))
zero(var.subs({a: 3 * N_ / 2, b: 3 * N_ / 2}) - 1 / (4 * (3 * N_ + 1)), "B1 分散")
digit(1 / (4 * 3e22 * 1e-12), "8.3e-12", "B1(3)")
for N in (2, 5, 20):
    near(betadist.var(1.5 * N, 1.5 * N), 1 / (4 * (3 * N + 1)), 1e-9, "B1")
N = 4000   # (4) 1分子のエネルギー。ε/kT = 1.5 N x
for e in (0.3, 1.0, 3.0):
    near(betadist.pdf(e / (1.5 * N), 1.5, 1.5 * (N - 1)) / (1.5 * N), 2 / sqrt(pi) * sqrt(e) * exp(-e), 3e-3, "B1(4) 極限")
for N2 in (10**4, 10**6):   # 係数 C の極限（k_B T = 1）
    near(exp(gammaln(1.5 * (N2 + 1)) - gammaln(1.5) - gammaln(1.5 * N2) - 1.5 * log(1.5 * (N2 + 1))), 2 / sqrt(pi), 3 / N2, "B1(4) 係数")
near(quad(lambda e: 2 / sqrt(pi) * sqrt(e) * exp(-e), 0, 60)[0], 1, 1e-7, "B1(4) 極限は確率密度")

# ---------- 演習 B2 ----------
near(quad(math.sin, 0, pi)[0] * 2 * pi, 4 * pi, 1e-12, "B2 角度")
near(1.5 / 2.5, 0.6, 1e-12, "B2 並進の割合")
ok(Fraction(2, 3) * Fraction(3, 5) == Fraction(2, 5) and Fraction(2, 3) * Fraction(3, 7) == Fraction(2, 7), "B2(4)(5) pV と E の比")
for al in (0.0, pi / 6, pi / 4, 1.2):   # 棒の片端が滑らかな壁に当たる弾性衝突。渡す運動量は 2mv/(1+sin^2)
    J = 2 / (1 + math.sin(al) ** 2)     # m = v = l = 1、慣性モーメント 1
    near((1 - J) ** 2 + (J * math.sin(al)) ** 2, 1, 1e-12, "B2(4) エネルギーの保存")

# ---------- 演習 B3 ----------
for N, M in itertools.product(range(1, 7), range(0, 8)):
    W = sum(1 for c in itertools.product(range(M + 1), repeat=N) if sum(c) == M) if N <= 4 else math.comb(M + N - 1, M)
    ok(W == math.comb(M + N - 1, M), "B3 W")
    S = sum(math.comb(m + N - 1, m) for m in range(M + 1))
    ok(S == math.comb(M + N, N), "B3 Σ")
    ok(Fraction(math.comb(M + N - 1, M), S) == Fraction(N, M + N), "B3 比")
digit(2e22 * 0.693, "1.39e22", "B3(3)")
M, N = 200000, 5
near(math.comb(M + N, N) / ((M + N / 2) ** N / math.factorial(N)), 1, 1e-4, "B3(4) 古典の体積")

# ---------- 演習 B4 ----------
digit(2.4e4 * 50, "1.2e6", "B4"); digit(1.13e15 / 1.2e6, "9.4e8", "B4"); digit(9.4e8 / 3.16e7, "30", "B4 年")
digit(2.0**50, "1.13e15", "2^50"); digit(2.0**100, "1.27e30", "2^100"); digit(1.27e30 / 2.4e6, "5.3e23", "B4"); digit(5.3e23 / 4.4e17, "1.2e6", "B4")
digit(3600e-10, "3.6e-7", "B4(2)")

# ---------- 演習 B5 ----------
y = sp.symbols("y")
hs = -(sp.Rational(1, 2) + y) * sp.log(sp.Rational(1, 2) + y) - (sp.Rational(1, 2) - y) * sp.log(sp.Rational(1, 2) - y)
zero(sp.series(hs, y, 0, 4).removeO() - (sp.log(2) - 2 * y**2), "B5(2)")
for N in (100, 10000, 10**6):
    n = N // 4
    ok(abs(lC(N, n) / N - hh(0.25)) <= log(N) / N, "B5(1) 誤差")
digit(0.79 * 0.2357 + 0.21 * 1.5606, "0.514", "B5(3)"); digit(8.314 * 0.514, "4.27", "B5(3)")
digit(1 / sqrt(24), "0.20", "B5(4)"); near(2.4e25 * 1e-24, 24, 1e-9, "B5(4)"); digit(1 / sqrt(2.4e7), "2.0e-4", "B5(4)")

# ---------- 演習 C1 ----------
dist = {}
for c in itertools.product(range(4), repeat=3):
    if sum(c) == 3:
        dist[c[0]] = dist.get(c[0], 0) + 1
ok([dist[j] for j in range(4)] == [4, 3, 2, 1], "C1(1)")
near(sum(j * dist[j] for j in range(4)) / 10, 1.0, 1e-12, "C1(1) 平均")
N, M = 10**6, 2 * 10**6
for j in range(6):
    pj = exp(lC(M - j + N - 2, M - j) - lC(M + N - 1, M))
    near(pj, (1 / 3) * (2 / 3) ** j, 1e-5, "C1(2) 幾何分布")
rho = 0.5
near(sum(j * (1 / (1 + rho)) * (rho / (1 + rho)) ** j for j in range(400)), rho, 1e-9, "C1 平均")
digit(exp(-11.3), "1.2e-5", "C1(4)"); digit(11.3**2 * 1.2e-5, "1.5e-3", "C1(4) 熱容量"); near(11.3**2 * exp(11.3) / math.expm1(11.3) ** 2, 1.5e-3, 0.06, "C1(4) 丸めない値")
near(1 / math.expm1(log(1 + 1 / rho)), rho, 1e-12, "C1(4) ρ と βħω")

# ---------- 演習 C2 ----------
near(sum(4 / (pi**2 * k * k) for k in range(1, 200001, 2)), 0.5, 1e-5, "C2 t=0")


def left(phi, t):
    return 0.5 + sum(4 / (pi * k) ** 2 * phi(pi * k * t) for k in range(1, 4001, 2))


# 直接の数値積分（L=1、正規分布の速度、s=1）と比べる
def direct(t):
    def frac(y0):  # 円周の長さ 2 の上で |y| < 1/2 に入る確率
        return sum(norm.cdf((0.5 - y0 + 2 * m) / t) - norm.cdf((-0.5 - y0 + 2 * m) / t) for m in range(-20, 21))
    return 2 * quad(frac, 0, 0.5, epsabs=1e-11)[0]


for t in (0.2, 0.5, 1.0):
    near(left(lambda z: exp(-z * z / 2), t), direct(t), 1e-6, "C2(3)")
digit(1 / (3.14 * 298) * 0.01, "1.1e-5", "C2(3) 時間")
digit(exp(-0.5), "0.61", "C2(3)"); digit(exp(-4.5), "0.011", "C2(3)")
digit(left(lambda z: exp(-z * z / 2), 1 / pi), "0.75", "C2(3) 目安の時刻の値"); digit(left(lambda z: exp(-z * z / 2), 3 / pi), "0.50", "C2(3) 3倍の時刻の値")
z = np.linspace(0, 10, 100001)
zmin = z[np.argmin(j0(z))]
digit(zmin, "3.83", "J0 の最小の位置"); digit(float(j0(zmin)), "-0.403", "J0 の最小値")
digit(3.83 * 40 / (3.142 * 1.414), "34.5", "C2(4) 時刻"); digit(0.5 - 0.405 * 0.403, "0.337", "C2(4)"); digit(4 / pi**2, "0.405", "4/π^2")
near(left(lambda z: float(j0(sqrt(2) * z)), 34.5 / 40), 0.337, 3e-2, "C2(4) 全部の項")
digit(min(left(lambda z: float(j0(sqrt(2) * z)), t / 40) for t in np.linspace(25, 45, 81)), "0.333", "C2(4) 全部の項の最小")

# ---------- 演習 C3 ----------
n = sp.symbols("n", positive=True)
mom = lambda k: sp.prod([n + 2 * i for i in range(k)])   # E|G|^{2k}
m4, m22 = 3 * n**2 / mom(2), n**2 / mom(2)
m8, m44 = 105 * n**4 / mom(4), 9 * n**4 / mom(4)
VarA = sp.simplify((m8 + (n - 1) * m44) / n - m4**2)
zero(VarA - 24 * n**2 * (n - 1) / ((n + 2) ** 2 * (n + 4) * (n + 6)), "C3(3)")
ok(sp.limit(VarA * n, n, sp.oo) == 24, "C3(3) 極限")
zero(m22 - 1 + 2 / (n + 2), "C3(2) 共分散")
near(quad(lambda x: x**4 * cn(7) * (1 - x * x / 7) ** 2, -sqrt(7), sqrt(7))[0], 21 / 9, 1e-8, "C3 4次")
ok(105 - 9 == 96 and 15 - 3 == 12 and 96 - 12**2 / 2 == 24, "C3(4)")
zero((2 * m4 + 2 * m22) / 4 - 2 * n / (n + 2), "C3(5) 2次元の kappa")
zero((3 * m4 + 6 * m22) / 9 - sp.Rational(5, 3) * n / (n + 2), "C3(5) 3次元の kappa")
digit(2 * 400 / 401, "1.995", "kappa の理論値")

print(f"check_ch01: {count} 項目すべて一致")
