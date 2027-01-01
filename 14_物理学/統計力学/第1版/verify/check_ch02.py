"""第2章の検算。本文と解答の数値、有限の反例、恒等式を確かめる。乱数は使わない（乱数の実験は sim_ch02.py）。

使い方: python verify/check_ch02.py   （不一致があれば AssertionError で非0終了）

定数の出典: k_B, N_A, h, 1気圧 は定義値。モル質量 4.0026, 20.180, 28.0, 39.948, 83.798, 200.59 g/mol は、標準的な原子量。
熱の測定から積み上げたエントロピーと、クリプトンの潜熱、沸騰する温度 119.81 K は、文献 panos2014 の本文と表の値。
この文献は、ほかの3つの気体の沸騰する温度を書いていない（出典はハンドブックとだけある）。ネオン 27.1、アルゴン 87.3、水銀 629.88 K は、
元素の沸点をまとめたウィキペディアの表にある値（ハンドブックの値 27.104, 87.302, 629.88 K を引用したもの）で、アルゴンは
J. Phys. Chem. Ref. Data 18, 639 (1989) の 87.293 K とも合う。同位体の割合は、クリプトンと水銀の同位体の公開の表（ウィキペディア）の値。クリプトンの別の潜熱 2162 cal/mol は
beaumont1961 の要旨の値。フッ素の核の 40.05 MHz/T（総説 PMC3613763）と磁気モーメント 2.6289 核磁子（WebElements の表）は、
検索結果に出た抜粋で確かめた（元の頁は開いていない）。核磁子とボーア磁子の比は、電子と陽子の質量の比 1/1836.15。
"""
import itertools
import math

import numpy as np
import sympy as sp
from scipy.integrate import quad
from scipy.special import gammaln
from scipy.stats import beta as betadist, norm

KB, NA, H, ATM = 1.380649e-23, 6.02214076e23, 6.62607015e-34, 101325.0
R = KB * NA
log, sqrt, pi, exp, comb = math.log, math.sqrt, math.pi, math.exp, math.comb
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


def lbin(n, k):
    return gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1)


def h2(y):
    return -y * log(y) - (1 - y) * log(1 - y)


N1L = 1.0e5 * 1.0e-3 / (KB * 300)

# ---------- 2.1節 ----------
Omega = lambda n: sum(sp.factorint(n).values())     # 素因数の個数
ok(all(Omega(a * b) == Omega(a) + Omega(b) for a in range(1, 60) for b in range(1, 60)), "素因数の個数は (H1) をみたす")
ok(Omega(8) == 3 and Omega(11) == 1, "(H2) が破れる")
digit(1 / KB, "7.24e22", "1/k_B"); digit(1e-9 / KB, "7.2e13", "1e-9 J/K")

# ---------- 2.2節：小さい例と定理2.2 ----------
w1 = [comb(q + 2, q) for q in range(7)]; w2 = [comb(q + 5, q) for q in range(7)]
prod = [w1[q] * w2[6 - q] for q in range(7)]
ok(prod == [462, 756, 756, 560, 315, 126, 28] and sum(prod) == 3003 == comb(14, 6), "量子の分け方")
ok(sum(1 for c in itertools.product(range(7), repeat=4) if sum(c) == 6) == comb(9, 6), "振動子の数え方（直接の列挙）")
# 図2.2 右: 分布の指数は 3N/4 - 1
for N, p in ((10, 6.5), (100, 74), (1000, 749)):
    ok(3 * N / 4 - 1 == p, "図の指数")
for a1 in (0.5, 0.2, 0.7):          # 質点の気体どうし: 定理の (1)-(4)
    a2, e, kap = 1 - a1, 1.0, None
    c = 1.5 / e**2 * min(a1, a2) ** 2; kap = c / (a1 * a2)
    phi = lambda y: 1.5 * (a1 * np.log(y / a1) + a2 * np.log((e - y) / a2))
    ys = a1 * e; yy = np.linspace(1e-6, 1 - 1e-6, 4001)
    ok(np.all(phi(yy) <= phi(ys) - kap / 2 * (yy - ys) ** 2 + 1e-12), "式(2.3)")
    s2 = 2 / 3 * a1 * a2
    hh = 1e-4; near(-1 / ((phi(ys + hh) - 2 * phi(ys) + phi(ys - hh)) / hh**2), s2, 1e-5, "sigma^2")
    r = []
    for N in (100, 1000, 10000):
        d = betadist(1.5 * a1 * N, 1.5 * a2 * N)
        near(d.var(), 2 * a1 * a2 / (3 * N + 2), 1e-9, "割合の分散")
        for z in (0.5, 1, 2):        # (3) 正規分布への収束
            if N == 10000:
                ok(abs(d.cdf(a1 + z * sqrt(s2 / N)) - norm.cdf(z)) < 0.005, "(3)")
        # (2) K0 = 4 M/(g sqrt(2 pi) sigma) ととれる（m0 = 1）
        g = 1 / (ys * (e - ys)); Mc = quad(lambda y: exp(phi(y) - phi(ys)) / (y * (e - y)), 0, 1)[0]
        K0 = 2 * Mc / (g * sqrt(2 * pi * s2)) * 1.01
        for de in (0.01, 0.03, 0.1, 0.2):
            if a1 - de > 0 and a1 + de < 1:
                ok(d.cdf(a1 - de) + d.sf(a1 + de) <= K0 * sqrt(N) * exp(-(N - 1) * kap * de**2 / 2), "(2) の上界")
        # (4) ∫E1^{a-1}(E-E1)^{b-1}dE1 と、最大点の値 × sqrt(2 pi N s2) の比（E = N e、対数で）
        A, B = 1.5 * a1 * N, 1.5 * a2 * N
        ex = gammaln(A) + gammaln(B) - gammaln(A + B) + (A + B - 1) * log(N)
        ap = (A - 1) * log(N * a1) + (B - 1) * log(N * a2) + 0.5 * log(2 * pi * N * s2)
        r.append(abs(ex - ap))
    ok(r[0] > r[1] > r[2] and r[2] < 1e-3, "(4)")
digit(sqrt(2 * 0.25 / (3 * 2 * N1L)), "1.9e-12", "1 L ずつの標準偏差")
z = (1e-9) ** 2 / (2 * (2 * 0.25 / (3 * 2 * N1L))); digit(z, "1.4e5", "1e-9 ずれの指数")

# ---------- 2.3節 ----------
digit(1 / (KB * 300), "2.4e20", "1 J で増える log W")

# ---------- 2.4節：升目、ザックール・テトローデ ----------
for K, N in ((10, 3), (50, 10), (1000, 30), (7, 6), (100000, 100)):
    a, b, c = comb(K, N), sp.Rational(K**N, math.factorial(N)), comb(K + N - 1, N)
    bd = N * (N - 1) / (2 * (K - N))
    ok(a <= b <= c, "式(2.6) の大小")
    lb = N * log(K) - log(math.factorial(N))      # b は float に収まらないことがあるので、対数で計算する
    ok(lb - log(a) <= bd + 1e-12 and log(c) - lb <= bd + 1e-12, "式(2.6) の差")
ok(sum(1 for c in itertools.combinations(range(5), 3)) == comb(5, 3) and
   sum(1 for c in itertools.combinations_with_replacement(range(5), 3)) == comb(7, 3), "番号のない配置（直接の列挙）")
near((1000 * log(1000) - gammaln(1001)) / 1000, 1, 5e-3, "N=K の差は1個あたり1")
# 定理2.7: 有限の N の (1/N) log W と極限の差が O(log N / N)
v, eb, prev = 5.0, 0.7, None            # V/N、2 pi m eps/h^2
for N in (10**2, 10**4, 10**6):
    lsig = N * log(v * N) - gammaln(N + 1) + 1.5 * N * log(eb * N) - gammaln(1.5 * N + 1)
    lw = lsig + np.log(-np.expm1(1.5 * N * np.log1p(-1e-3 / 1)))     # 幅 dE = E/1000
    lim = log(v) + 1.5 * log(2 * eb / 3) + 2.5
    ok(abs(lw / N - lim) < 3 * log(N) / N, "定理2.7")
    ok(0 <= lsig - lw + 1e-9 and lsig - lw <= log(1 + 2 / (3 * N * 1e-3)) + 1e-6, "幅の評価")
E, V, n, m, hs, kb = sp.symbols("E V N m h k", positive=True)
S = n * kb * (sp.log(V / n * (4 * sp.pi * m * E / (3 * n * hs**2)) ** sp.Rational(3, 2)) + sp.Rational(5, 2))
T = sp.symbols("T", positive=True); e_of_T = sp.Rational(3, 2) * n * kb * T
lam = hs / sp.sqrt(2 * sp.pi * m * kb * T)
zero(sp.diff(S, E).subs(E, e_of_T) - 1 / T, "1/T"); zero(sp.diff(S, V) - n * kb / V, "p/T")
zero(sp.expand_log(sp.diff(S, n).subs(E, e_of_T) - kb * sp.log(V / (n * lam**3)), force=True), "-mu/T")
zero(sp.expand_log(S.subs(E, e_of_T) - n * kb * (sp.log(V / (n * lam**3)) + sp.Rational(5, 2)), force=True), "S")


def lam_(M, T):
    return H / sqrt(2 * pi * M * 1e-3 / NA * KB * T)


def ST(M, T, p):
    return log(KB * T / p / lam_(M, T) ** 3) + 2.5


for M, l, nl in ((4.0026, "0.0504", "3.1e-6"), (20.180, "0.0224", "2.7e-7"), (28.0, "0.0190", "1.7e-7"), (39.948, "0.0159", "9.8e-8"), (83.798, "0.0110", "3.2e-8")):
    digit(lam_(M, 300) * 1e9, l, f"lambda {M}"); digit(1e5 / (KB * 300) * lam_(M, 300) ** 3, nl, f"N lambda^3/V {M}")
digit((KB * 300 / 1e5) ** (1 / 3) * 1e9, "3.46", "間隔"); digit(ST(4.0026, 300, 1e5), "15.2", "He の S/(N k)")
digit(1e5 / (KB * 4.2) * lam_(4.0026, 4.2) ** 3, "0.13", "4.2 K のヘリウム")
digit(R * ST(83.798, 119.81, ATM), "145.03", "Kr"); digit(R * ST(39.948, 87.3, ATM), "129.21", "Ar")
digit(log(3.2e5), "12.7", "He の -mu/kT"); digit(R * ST(20.180, 27.1, ATM), "96.37", "Ne"); digit(R * ST(200.59, 629.88, ATM), "190.41", "Hg")
# 表2.3 の右は、表に書いた丸めたモル質量からも同じ値になる
for M, Tb, s in ((20.18, 27.1, "96.37"), (39.95, 87.3, "129.21"), (83.80, 119.81, "145.03"), (200.59, 629.88, "190.41")):
    digit(R * ST(M, Tb, ATM), s, f"表2.3 {M}")
# 同位体の混合の分と、平均のモル質量を使うことのずれ
kr = {77.920: .00355, 79.916: .02286, 81.913: .11593, 82.914: .11500, 83.912: .56987, 85.911: .17279}
hg = {195.966: .0015, 197.967: .1004, 198.968: .1694, 199.968: .2314, 200.970: .1317, 201.971: .2974, 203.973: .0682}
for d, mix in ((kr, "10.2"), (hg, "14.1")):
    near(sum(d.values()), 1, 1e-9, "割合の和"); digit(-R * sum(x * log(x) for x in d.values()), mix, "同位体の混合の分")
    ok(0 <= 1.5 * R * (log(sum(M * x for M, x in d.items())) - sum(x * log(M) for M, x in d.items())) < 0.002, "平均の質量を使うずれ")


# 図2.4: 固体の曲線（低温で T^3、高温で一定に近づく熱容量の式に、T^2 の項を足し、12 K の 3.520 と 115.77 K の 53.232 に合わせた目安）
def solid(t, th=64.4085, b=3.84729e-4):
    z = th / t; D = 3 / z**3 * quad(lambda x: x**3 / math.expm1(x), 0, z)[0]
    return 3 * R * (4 / 3 * D - log(-math.expm1(-z))) + b * t * t


near(solid(12), 0.002 + 3.518, 1e-3, "図2.4 12 K"); near(solid(115.77), 53.232, 1e-3, "図2.4 融ける温度")
for t_, s in ((4, "0.2"), (8, "1.2"), (16, "6.5"), (20, "9.7"), (25, "13.6"), (30, "17.2"), (40, "23.5"), (50, "28.9"), (60, "33.6"), (70, "37.7"),
              (80, "41.5"), (90, "45.0"), (100, "48.3"), (110, "51.5")):
    digit(solid(t_), s, "図2.4 固体")
for t_, s in ((125, "145.91"), (130, "146.72"), (135, "147.51"), (140, "148.26"), (145, "148.99")):
    digit(R * ST(83.798, t_, ATM), s, "図2.4 気体")
digit(53.232 + 14.166, "67.40", "図2.4"); digit(53.232 + 14.166 + 1.5, "68.90", "図2.4"); digit(53.232 + 14.166 + 1.5 + 75.787, "144.69", "図2.4")
tot = 53.232 + 14.166 + 1.500 + 75.787 + 0.503
digit(tot, "145.19", "Kr の合計"); digit(1640 / 115.77, "14.17", "融けるとき"); near(9080 / 119.81, 75.787, 1e-4, "沸騰するとき")
q = 2162 * 4.184 / 119.81; digit(q, "75.50", "別の潜熱"); digit(tot - 75.787 + q, "144.90", "別の合計")
digit(145.19 - 145.03, "0.16", "Kr の差"); digit(0.16 / 145.03 * 100, "0.1", "%"); digit(0.16 / (3 * R) * 100, "0.6", "h の誤差 %")
dif = [((96.37 - 95.0) / 0.7), (190.41 - 190.26) / 0.04]; ok(1.9 < min(dif) and max(dif) < 4, "誤差の2倍から4倍")
ok(max(1.37 / 95.0, 0.41 / 128.8, 0.16 / 145, 0.15 / 190) < 0.015, "1.5% 以内")
digit(N1L * ST(4.0026, 300, 1e5), "3.7e23", "例題 log W"); digit(1.5 * N1L * KB, "0.50", "例題 dE")
dS = 1.5 * N1L * KB / 300; digit(dS, "1.7e-3", "例題 dS"); digit(dS / KB, "1.2e20", "例題 指数")
digit(1.2e20 / 3.7e23 * 100, "0.03", "例題 %")

# ---------- 2.5節 ----------
for N in (10, 100, 1000):
    near(2 * N * log(2) - lbin(2 * N, N), 0.5 * log(pi * N), 0.02, "仕切り")
digit(0.5 * log(pi * 2.4e22), "26", "log sqrt(pi N)"); digit(2 * 2.4e22 * log(2), "3.3e22", "2N log 2")
Sp = lambda E, V, N: N * (log(V) + 1.5 * log(E / N) + 1.5)
near(Sp(2 * 3.0, 2 * 5.0, 2 * 7.0) - 2 * Sp(3.0, 5.0, 7.0), 2 * 7 * log(2), 1e-12, "割らないと 2N log 2 増える")
# 命題2.10: 3個の番号付き粒子、升目 2 と 3 での直接の列挙
for N1 in range(4):
    c = sum(1 for s in itertools.product(range(5), repeat=3) if sum(x < 2 for x in s) == N1)
    ok(c == comb(3, N1) * 2**N1 * 3 ** (3 - N1), "命題2.10")

# ---------- 2.6節 ----------
digit(2.4e22 * log(2) / log(10), "7.2e21", "2^-N")

# ---------- 2.7節 ----------
digit(100 / log(3), "91", "y=1/4 の温度")
for y in (0.1, 0.25, 0.6, 0.9):
    near(lbin(10**6, y * 10**6) / 10**6, h2(y), 1e-4, "命題2.13 の極限"); near(1 / (exp(log((1 - y) / y)) + 1), y, 1e-12, "逆に解く")
    ok(-1 / (y * (1 - y)) <= -4, "h''")
digit(40.05e6, "4.0e7", "フッ素の核の振動数"); ok(1 / 2000 < 2.6289 / 1836.15 < 1 / 500, "磁気モーメントは 1/1000 の程度")
mF = 2.6289 * 9.2740e-24 / 1836.15; digit(mF, "1.33e-26", "フッ素の核の磁気モーメント"); near(9.274e-24 / mF, 700, 0.01, "約700分の1")
digit(2 * mF, "2.66e-26", "1 T での間隔"); near(2 * mF, H * 40.05e6, 2e-3, "振動数からの間隔と一致")
x = 2 * mF / (KB * 300); digit(x, "6.4e-6", "核の間隔"); digit(math.tanh(x / 2), "3.2e-6", "かたより")
# 反例2.14の後: エネルギーに上限がなくても、状態の総数が有限なら 1/T<0 になる例（1個の状態密度 e^{-e}、N個の和の密度は E^{N-1}e^{-E}/(N-1)!）
E_, N_ = sp.symbols("E_ N_", positive=True)
zero(sp.diff((N_ - 1) * sp.log(E_) - E_, E_) - ((N_ - 1) / E_ - 1), "上限のない例"); ok((100 - 1) / 150 - 1 < 0 < (100 - 1) / 50 - 1, "1個あたり1を超えると負")
digit(log((1 - .9) / .9), "-2.20", "2準位系の初め"); digit(log(1 + 200 / 400), "0.41", "振動子の初め")

# ---------- 2.8節 ----------
digit(3 * 10 / 28, "1.07", "N=10"); digit(2 / (3 * 1e22), "7e-23", "N=1e22"); digit(log(2) - h2(.75), "0.13", "log2-h(3/4)")
N = 2000; Sg = np.logaddexp.reduce(np.array([lbin(N, k) for k in range(3 * N // 4 + 1)]))
near((Sg - lbin(N, 3 * N // 4)) / N, log(2) - h2(.75), 0.03, "Sigma/W の指数")

# ---------- 演習 A ----------
kb_, kT, hh, RR = 1.38e-23, 4.14e-21, 6.63e-34, 8.31
digit(kb_ * log(2), "1e-23", "A1")
q = 2 * pi * 6.63e-26 * kT; digit(q, "1.725e-45", "A2"); digit(sqrt(q), "4.153e-23", "A2"); l = hh / sqrt(q); digit(l, "1.60e-11", "A2 lambda")
v = kT / 1e5; digit(v, "4.14e-26", "A2 V/N"); digit(l**3, "4.07e-33", "A2"); digit(v / l**3, "1.02e7", "A2 比"); digit(log(1.02e7), "16.14", "A2 log")
digit(RR * (16.14 + 2.5), "155", "A2 S"); digit(1.5 * RR * 2.303, "28.7", "A2 (4)"); digit(1.02e7**0.4, "636", "A2 (5)"); digit(300 / 636, "0.47", "A2 (5)")
digit(kb_ / 1e-22, "0.138", "A3"); digit(2 * 1.099, "2.198", "A3"); digit(.138 * 2.198, "0.303", "A3"); digit(1 / .3033, "3.30", "A3")
digit(1e-22 / kT, "0.0242", "A3"); digit(1 / (exp(.0242) + 1), "0.494", "A3")
digit(exp(-1.5), "0.223", "A4"); near(50 * 0 + 1.5 * 100 * log(1 - .01), -1.5, 0.01, "A4 近似"); digit(1.5 * 2.4e22 * 1e-12, "3.6e10", "A4")
digit(30 * log(10), "69", "A4 e^69"); ok(4e17 / 1e-12 < 1e30, "A4 回数")

# ---------- 演習 B ----------
rho, X = sp.symbols("rho x", positive=True)
s = (1 + rho) * sp.log(1 + rho) - rho * sp.log(rho); zero(sp.diff(s, rho) - sp.log(1 + rho) + sp.log(rho), "B1 (2)")
zero(X * X * sp.exp(X) / (sp.exp(X) - 1) ** 2 + X * X * sp.diff(1 / (sp.exp(X) - 1), X), "B1 (3)")
near((lbin(3 * 10**6 - 1, 2 * 10**6)) / 10**6, 3 * log(3) - 2 * log(2), 1e-4, "B1 (1)")
digit(2.718 / 1.718**2, "0.921", "B1 (5)"); digit(11.3**2 * 1.24e-5, "1.58e-3", "B1 (5)"); digit(exp(-11.3), "1.24e-5", "B1")
near(11.3**2 * exp(11.3) / (exp(11.3) - 1) ** 2, 1.58e-3, 3e-3, "B1 近似しない式")
digit(1 / log(3), "0.910", "B2"); Ng = 0.5 / (1.5 * (1 / log(3) - .5)); digit(Ng, "0.813", "B2 Ng"); digit(1 / (3 * (1 / 1.099 - .5)), "0.813", "B2 Ng 与えた値から"); digit(1.5 * .813 * .599, "0.73", "B2 dS"); digit(log(2) - h2(.75), "0.131", "B2 後半の減り"); digit(1.5 * Ng * log(2 / log(3)), "0.73", "B2 dS")
digit(log(1.82), "0.599", "B2"); digit(h2(.75), "0.562", "B2 h"); digit(log(2), "0.693", "B2")
digit(comb(100, 50) / 2**100, "0.0796", "B3"); digit(log(.0796), "-2.53", "B3"); digit(100 * log(2), "69.3", "B3")
near(100 * log(2) - lbin(100, 50), .5 * log(pi * 50), 0.01, "B3 漸近")
for y in np.linspace(.01, .99, 99):
    ok(log(2) - h2(y) >= -1e-15, "B3 の符号")
digit(1.6e-11**3, "4.10e-33", "B4"); p0 = kT / 1.6e-11**3; digit(p0, "1.01e12", "B4"); digit(log(1.01e7), "16.1", "B4"); digit(log(p0 / 1e5) * kT, "6.7e-20", "B4")
# B4: 有限の表面での厳密な最大が theta = p/(p+p0) に合う（p/p0 = 3/7）
M = 10**5; w = np.array([lbin(M, k) + k * log(3 / 7) for k in range(M + 1)]); near(w.argmax() / M, .3, 1e-3, "B4 (3)")
for N, t in ((1, "3"), (2, "1.5"), (100, "1.007")):
    digit(3 * N / (3 * N - 2), t, "B5")
for N1, N2 in ((2, 3), (5, 40)):
    a, b = 1.5 * N1, 1.5 * N2; g = np.linspace(1e-5, 1 - 1e-5, 200001); d = (a - 1) * np.log(g) + (b - 1) * np.log(1 - g); e1 = g[d.argmax()]
    near(e1 / (a - 1), (1 - e1) / (b - 1), 1e-3, "B5 最大点で T_W"); near(betadist(a, b).mean(), N1 / (N1 + N2), 1e-12, "B5 平均")
ok([comb(4, k) for k in range(5)] == [1, 4, 6, 4, 1] and list(np.cumsum([comb(4, k) for k in range(5)])) == [1, 5, 11, 15, 16], "B5 (4)")

# ---------- 演習 C ----------
N1, N2, Kb, TT = sp.symbols("N1 N2 k T", positive=True); NN = N1 + N2
C1, C2 = sp.Rational(3, 2) * N1 * Kb, sp.Rational(3, 2) * N2 * Kb; a, b = sp.Rational(3, 2) * N1, sp.Rational(3, 2) * N2
zero(Kb * TT**2 * C1 * C2 / (C1 + C2) / ((sp.Rational(3, 2) * NN * Kb * TT) ** 2 * a * b / ((a + b) ** 2 * (a + b + 1))) - 1 - 2 / (3 * NN), "C1 (3)")
digit(sqrt(1.5 * 2.4e22), "1.90e11", "C1"); digit(kT * sqrt(1.5 * 2.4e22), "7.9e-10", "C1"); digit(1.5 * 2.4e22 * kT, "149", "C1"); digit(7.9e-10 / 149, "5e-12", "C1")
digit(sqrt(kb_ / 1e-20), "0.0371", "C1"); digit(300 * sqrt(kb_ / 1e-20), "11", "C1")
P, u = sp.symbols("P q", positive=True); v = sp.Rational(4, 3) * sp.pi * P**3
for N in range(2, 6):                 # C2 (1): 積分を実際に実行する
    v = sp.integrate(sp.expand(4 * sp.pi * u**2 * v.subs(P, P - u)), (u, 0, P)); zero(v - (8 * sp.pi) ** N * P ** (3 * N) / sp.factorial(3 * N), "C2 (1)")
for N in (10**4, 10**6):              # C2 (2): V/N = 2, E/(N h c0) = 3
    ls = N * log(2 * N) - gammaln(N + 1) + N * log(8 * pi) - gammaln(3 * N + 1) + 3 * N * log(3 * N); ok(abs(ls / N - (log(16 * pi) + 4)) < 5 * log(N) / N, "C2 (2)")
near((8 * pi) ** (1 / 3), 2 * pi ** (1 / 3), 1e-12, "C2 (4)"); near(8 ** (-1 / 3), .5, 1e-12, "C2 (5)"); near(8 ** (-2 / 3), .25, 1e-12, "C2 (5)")
xx = sp.symbols("x", positive=True); hx = lambda y: -y * sp.log(y) - (1 - y) * sp.log(1 - y)
zero(sp.expand_log(sp.diff(hx((1 + xx) / 2), xx) - sp.log((1 - xx) / (1 + xx)) / 2, force=True), "C3 (3)")
digit(kT * 1e-8 / (100 * 5e-10**2), "1.7e-12", "C3"); digit(kT / 1e-9 * log(1.2 / .8), "1.7e-12", "C3")
digit((log(2) - h2(.75)) / 3, "0.044", "C3 指数"); digit((0.693 - 0.562) / 3, "0.0437", "C3"); digit(exp(.0437), "1.0447", "C3"); digit(300 * 1.0447, "313.4", "C3"); digit(sqrt(sum(comb(100, k) * (2 * k / 100 - 1) ** 2 for k in range(101)) / 2**100), "0.1", "C3 揺れ"); digit(300 * exp((log(2) - h2(.75)) / 3), "313", "C3")

# ---------- 演習 D ----------


def dist(NS, bias=0.0):
    Q = NS * 29 // 10; k = np.arange(NS + 1); w = np.array([lbin(NS, i) + lbin(Q - i + NS - 1, NS - 1) - bias * i for i in k]); p = np.exp(w - w.max())
    return k, p / p.sum(), Q


def center(NS, Q, bias=0.0):
    lo, hi = 1e-9, NS - 1e-9
    for _ in range(200):
        c = (lo + hi) / 2
        lo, hi = (c, hi) if log((NS - c) / c) - log(1 + NS / (Q - c)) > bias else (lo, c)
    return lo, 1 / (1 / lo + 1 / (NS - lo) + 1 / (Q - lo) - 1 / (Q - lo + NS))


for NS, a, b, tv in ((10, "0.1545", "0.1537", "0.015"), (20, "0.1090", "0.1087", "0.010"), (50, "0.0688", "0.0688", "0.006"),
                     (100, "0.0486", "0.0486", "0.004"), (200, "0.0344", "0.0344", "0.003")):
    k, p, Q = dist(NS); mu = (k * p).sum(); sd = sqrt(((k - mu) ** 2 * p).sum()); c, s2 = center(NS, Q); s = sqrt(s2)
    digit(sd / NS, a, "D 厳密"); digit(s / NS, b, "D 定理"); cell = norm.cdf((k + .5 - c) / s) - norm.cdf((k - .5 - c) / s)
    digit(.5 * (np.abs(p - cell).sum() + 1 - cell.sum()), tv, "D 全変動距離")
c, _ = center(200, 580, log(2)); digit(c, "53", "D (4)"); digit(log((200 - c) / c), "1.01", "D (4) T1"); digit(log(1 + 200 / (580 - c)), "0.32", "D (4) T2")
# D (4): 小さい系（2準位系2個、振動子2個、量子3個）で、偏った規則の定常分布が 2^{-n} に比例することを、遷移行列で確かめる
st = [q for q in itertools.product(range(4), repeat=4) if sum(q) == 3 and q[0] < 2 and q[1] < 2]; idx = {q: i for i, q in enumerate(st)}
for bias in (1.0, 2.0):
    A = np.zeros((len(st),) * 2)
    for q in st:
        for i, j in itertools.permutations(range(4), 2):
            if q[i] and not (j < 2 and q[j] == 1):
                r = list(q); r[i] -= 1; r[j] += 1; A[idx[q], idx[tuple(r)]] += (bias if i < 2 <= j else 1.0) / 50
    A += np.diag(1 - A.sum(1)); w = np.array([bias ** -(q[0] + q[1]) for q in st]); w /= w.sum()
    ok(np.abs(w @ A - w).max() < 1e-14, "定常分布"); ok((np.linalg.matrix_power(A, 200) > 0).all(), "どの状態にも行ける")

print(f"check_ch02: {count} 件すべて一致")
