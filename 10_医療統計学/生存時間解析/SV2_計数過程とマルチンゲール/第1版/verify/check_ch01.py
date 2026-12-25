"""第1章の本文と解答の数値・恒等式を確かめる。不一致なら非0で終わる。

有理数で正確に計算できるものは Fraction を使う。積分は区分的に一定な量なら
正確に、指数関数を含むものは数値積分（合成シンプソン則）で確かめる。
乱数は使わない（乱数実験は sim_ch01.py）。
"""
from fractions import Fraction as F
from itertools import product
import math
import sys

count = 0


def check(cond, name):
    global count
    if not cond:
        print("NG:", name)
        sys.exit(1)
    count += 1


def close(a, b, name, tol=1e-9):
    check(abs(a - b) <= tol * max(1.0, abs(b)), f"{name}: {a} vs {b}")


def simpson(f, a, b, n=4000):
    h = (b - a) / n
    s = f(a) + f(b)
    for k in range(1, n):
        s += (4 if k % 2 else 2) * f(a + k * h)
    return s * h / 3


# ---- 道ごとの積分（区分的一定なリスク集合） ----
def path_integrals(data, lam, t):
    """data: (時刻, delta) の列。戻り値は H ごとの int H dM。"""
    times = sorted({x for x, _ in data if x <= t} | {0, t})
    Y = lambda s: sum(1 for x, _ in data if x >= s)
    N = lambda s: sum(1 for x, d in data if d == 1 and x <= s)
    Nm = lambda s: sum(1 for x, d in data if d == 1 and x < s)
    out = {}
    hs = {
        "one": lambda s: F(1),
        "JY": lambda s: F(1, Y(s)) if Y(s) else F(0),
        "Y": lambda s: F(Y(s)),
        "Nminus": lambda s: F(Nm(s)),
        "N": lambda s: F(N(s)),
    }
    for key, H in hs.items():
        jumps = sum(H(x) for x, d in data if d == 1 and x <= t)
        comp = F(0)
        for a, b in zip(times, times[1:]):
            mid = F(a + b, 2)
            comp += H(mid) * lam * Y(mid) * (b - a)
        out[key] = jumps - comp
    return out


r = path_integrals([(1, 1), (2, 0), (4, 1)], F(1, 4), 4)
check(r["one"] == F(1, 4), "例題1.1 M(4)")
check(r["JY"] == F(1, 3), "例題1.1 J/Y")
check(r["Y"] == F(1, 4), "例題1.1 Y")
check(r["Nminus"] == 0, "例題1.1 N(s-)")
check(r["N"] == 2, "例題1.1 N(s)")

r = path_integrals([(2, 1), (3, 1), (5, 0), (6, 1)], F(1, 10), 6)
check(r["one"] == F(7, 5), "演習A2 M")
check(r["JY"] == F(59, 60), "演習A2 J/Y")
check(r["Y"] == F(3), "演習A2 Y")
check(r["Nminus"] == F(17, 10), "演習A2 N-")

# ---- 離散時間（1.2 節、A4） ----


def discrete(p, n, H):
    """離散ハザード p の T について E[(H.M)_n]。T>n はまとめて n+1。"""
    total = F(0)
    for T in range(1, n + 2):
        pr = (1 - p) ** (T - 1) * (p if T <= n else 1)
        g = sum(H(j, T) * ((1 if T == j else 0) - p * (1 if T >= j else 0))
                for j in range(1, n + 1))
        total += pr * g
    return total


check(discrete(F(1, 3), 3, lambda j, T: int(T == j)) == F(38, 81), "38/81")
check(discrete(F(1, 2), 3, lambda j, T: int(T >= j)) == 0, "A4 可予測")
check(discrete(F(1, 2), 3, lambda j, T: int(T > j)) == F(-7, 16), "A4 -7/16")
# 有界で過去だけで決まる賭け金は平均0（1人なので H_j は j の関数）
for hv in product([-2, 0, 1], repeat=3):
    check(discrete(F(1, 3), 3, lambda j, T: hv[j - 1] * int(T >= j)) == 0, "変換の平均0")

# ---- 演習B1: T~Exp(lambda) ----
for lam, t in [(0.7, 1.3), (2.0, 0.5)]:
    f = lambda u: lam * math.exp(-lam * u)
    mean_a = simpson(lambda u: -lam * u * f(u), 0, t) - lam * t * math.exp(-lam * t)
    close(mean_a, -(1 - math.exp(-lam * t)), "B1(a)")
    close(simpson(f, 0, t), 1 - math.exp(-lam * t), "B1(b)")

# ---- 演習B3 ----
for t in [0.3, 1.0, 2.5, 30.0]:
    p = lambda s: math.exp(-s)
    py1 = lambda s: 2 * p(s) * (1 - p(s))
    py2 = lambda s: p(s) ** 2
    m = simpson(lambda s: py1(s) + py2(s), 0, t)
    v = simpson(lambda s: py1(s) + py2(s) / 2, 0, t)
    close(m, 2 * (1 - math.exp(-t)) - (1 - math.exp(-2 * t)) / 2, "B3(1)", 1e-8)
    close(v, 2 * (1 - math.exp(-t)) - 0.75 * (1 - math.exp(-2 * t)), "B3(2)", 1e-8)
# 極限を max(T1,T2) の分布から直接
dens = lambda u: 2 * (1 - math.exp(-u)) * math.exp(-u)
m1 = simpson(lambda u: u * dens(u), 0, 50, 20000)
m2 = simpson(lambda u: u * u * dens(u), 0, 50, 20000)
close(m1, 1.5, "E max")
close(m2 - m1 * m1, 1.25, "Var max")
close(simpson(lambda u: (1.5 - u) ** 2 * dens(u), 0, 50, 20000), 1.25, "E X(inf)^2")

# ---- 反例1.16（一様分布、H=Y/S） ----


def X(t, T):
    return -t / (1 - t) if t < T else 1.0


for t in [0.1, 0.5, 0.9]:
    ex = (1 - t) * (-t / (1 - t)) + t * 1.0
    close(ex, 0.0, "E X(t)")
    ex2 = (1 - t) * (t / (1 - t)) ** 2 + t
    close(ex2, t / (1 - t), "E X(t)^2")
    close(simpson(lambda s: (1 - s) * (1 - s) ** -3, 0, t), t / (1 - t), "E<X>(t)", 1e-8)
    # 定義式 N/S(T) - int_0^{t^T} lambda/S との一致
    for T in [0.05, 0.3, 0.7, 0.95]:
        comp = simpson(lambda s: 1 / (1 - s) ** 2, 0, min(t, T))
        val = (1 / (1 - T) if T <= t else 0.0) - comp
        close(val, X(t, T), "X の表示", 1e-7)
        close(simpson(lambda s: (1 - s) ** -3, 0, min(t, T)),
              0.5 * ((1 - min(t, T)) ** -2 - 1), "<X> の表示", 1e-7)
check(all(X(1.0, T) == 1.0 for T in [0.05, 0.5, 0.999]), "X(1)=1")

# ---- 演習C1: 指数分布の T と C で確かめる ----
a, b, t0 = 1.0, 0.6, 1.4   # T の率, C の率, t0
S = lambda s: math.exp(-a * s)
G = lambda s: math.exp(-b * s)     # P(C>=s)
rhs = simpson(lambda s: G(s) * a * S(s) / S(s) ** 2, 0, t0)
# X(t0)^2 の期待値を (T~, delta) の分布から直接
fdelta1 = lambda u: a * S(u) * G(u)
fdelta0 = lambda u: b * G(u) * S(u)
x1 = 1.0
x0 = lambda u: 1 - 1 / S(u)
direct = (simpson(lambda u: fdelta1(u) * x1 ** 2 + fdelta0(u) * x0(u) ** 2, 0, t0)
          + S(t0) * G(t0) * x0(t0) ** 2)
close(direct, rhs, "C1(2)", 1e-8)
mean = (simpson(lambda u: fdelta1(u) * x1 + fdelta0(u) * x0(u), 0, t0)
        + S(t0) * G(t0) * x0(t0))
check(abs(mean) < 1e-9, f"C1 平均0 {mean}")
# 打ち切りなし
close(simpson(lambda s: a / S(s), 0, t0), (1 - S(t0)) / S(t0), "C1(3)", 1e-8)
# C=c<t0
c = 0.8
close(1 - (1 - S(c)), S(c), "C1(4) E Shat")
check(S(c) > S(t0), "C1(4) 偏り")

# ---- 演習D1 ----
e = math.exp
lim = 60
P_UT = simpson(lambda t: e(-t) * (1 - e(-t)), 0, lim, 20000)
E_T_UT = simpson(lambda t: t * e(-t) * (1 - e(-t)), 0, lim, 20000)
E_T_TU = simpson(lambda t: t * e(-t) * e(-t), 0, lim, 20000)
close(P_UT, 0.5, "P(U<T)")
close(E_T_UT, 0.75, "E T 1{U<T}")
close(P_UT - E_T_UT, -0.25, "D1 -1/4")
close(P_UT / E_T_UT, 2 / 3, "治療群の率")
close((1 - P_UT) / E_T_TU, 2.0, "対照群の率")
# 人時間 E(T-U)+ と E min(T,U)
E_plus = simpson(lambda u: e(-u) * e(-u) * 1.0, 0, lim, 20000)  # E(T-U)+ = P(T>U)*E Exp(1)
close(E_plus, 0.5, "E(T-U)+")
close(simpson(lambda t: t * 2 * e(-2 * t), 0, lim, 20000), 0.5, "E min")
for lam, mu in [(1.0, 1.0), (0.5, 2.0), (2.0, 0.3)]:
    f = lambda t: lam * e(-lam * t)
    p1 = simpson(lambda t: f(t) * (1 - e(-mu * t)), 0, 120, 40000)
    et1 = simpson(lambda t: t * f(t) * (1 - e(-mu * t)), 0, 120, 40000)
    p0 = simpson(lambda t: f(t) * e(-mu * t), 0, 120, 40000)
    et0 = simpson(lambda t: t * f(t) * e(-mu * t), 0, 120, 40000)
    close((p1 / et1) / (p0 / et0), lam / (2 * lam + mu), "一般の率の比", 1e-7)

# 指数分布の打ち切り（率 c）を加えた場合: 比は (lam+c)/(2(lam+c)+mu)
for lam, mu, c in [(1.0, 1.0, 0.5), (0.5, 2.0, 1.0)]:
    ft = lambda t: e(-(lam + c) * t)          # P(T~>t)。密度は (lam+c) 倍、うち事象は lam
    p1 = simpson(lambda t: lam * ft(t) * (1 - e(-mu * t)), 0, 120, 40000)
    et1 = simpson(lambda t: t * (lam + c) * ft(t) * (1 - e(-mu * t)), 0, 120, 40000)
    p0 = simpson(lambda t: lam * ft(t) * e(-mu * t), 0, 120, 40000)
    et0 = simpson(lambda t: t * (lam + c) * ft(t) * e(-mu * t), 0, 120, 40000)
    close((p1 / et1) / (p0 / et0), (lam + c) / (2 * (lam + c) + mu), "打ち切りつきの率の比", 1e-7)

# ---- 反例1.12の後の例: ポアソン過程で H=s^(-1/4)（s=u^4 と置換して数値積分） ----
for lam, t in [(1.0, 1.0), (2.5, 3.0)]:
    close(simpson(lambda u: lam * 4 * u ** 2, 0, t ** 0.25), 4 * lam * t ** 0.75 / 3, "E int H dA")
    close(simpson(lambda u: lam * 4 * u, 0, t ** 0.25), 2 * lam * math.sqrt(t), "E int H^2 dA")

# ---- 有限の反例: H=Delta N と左端の和 ----
for T in [0.3, 0.55, 0.9]:
    n = 2000
    left = right = 0.0
    lamfun = 1.0
    for k in range(1, n + 1):
        s0, s1 = (k - 1) / n, k / n
        dM = (1.0 if s0 < T <= s1 else 0.0) - lamfun * max(0.0, min(T, s1) - s0)
        left += (1.0 if T <= s0 else 0.0) * dM
        right += (1.0 if T <= s1 else 0.0) * dM
    check(abs(left) <= 1e-12, f"C2 左端の和 {left}")
    check(abs(right - 1.0) <= 2 / n, f"C2 右端の和 {right}")

print(f"OK: {count} 件の確認がすべて通った")
