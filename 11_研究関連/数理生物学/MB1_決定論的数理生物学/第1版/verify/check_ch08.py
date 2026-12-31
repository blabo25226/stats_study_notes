"""MB1 第8章の本文と解答の数値・恒等式・反例の確認。不一致なら非0で終わる。乱数は使わない。

本文の式を写すだけにせず、別の方法（数値積分、Lambert W、行列の固有値、有理数の計算、差分）で確かめる。
"""
import math
import sys
from fractions import Fraction

import numpy as np
from scipy.integrate import quad
from scipy.special import lambertw

FAIL = []


def check(name, ok):
    if not ok:
        FAIL.append(name)
    print(("ok   " if ok else "FAIL ") + name)


# --- 単調性が壊れる例 cos t、ステップ法の例と級数 (eq:08-series) ---
h = 1e-6
for t in [0.3, 1.0, 2.7]:
    check("cos は x'=-x(t-pi/2) の解",
          abs((math.cos(t + h) - math.cos(t - h)) / (2 * h) + math.cos(t - math.pi / 2)) < 1e-8)


def series(t):
    if t <= 0:
        return 1.0
    n = math.ceil(t - 1e-12)
    return sum((-1) ** k * (t - k + 1) ** k / math.factorial(k) for k in range(n + 1))


for t in [0.5, 1.5, 2.5, 3.7]:
    integral = sum(quad(lambda s: series(s - 1), a, min(a + 1, t))[0] for a in range(0, math.ceil(t)))
    check(f"級数解 t={t}", abs(series(t) - (1 - integral)) < 1e-10)
check("x(2)=-1/2", abs(series(2.0) + 0.5) < 1e-12)


# --- 演習A1 ---
def a1(t):
    return 1 + t if t <= 0 else (1 - t * t / 2 if t <= 1 else 0.5 - (t - 1) + (t - 1) ** 3 / 6)


for t in [0.6, 1.4, 2.0]:
    integral = quad(lambda s: a1(s - 1), 0, t, points=[1.0] if t > 1 else None)[0]
    check(f"A1 t={t}", abs(a1(t) - (1 - integral)) < 1e-10)

# --- (H2) だけを外す反例 N(1)=exp(20/3) ---
phi = lambda s: 1 + 40 * s * (1 + s)
val = math.exp(quad(lambda t: 1 - phi(t - 1), 0, 1)[0])
check("N(1)=exp(20/3)≈786", abs(val / math.exp(20 / 3) - 1) < 1e-10 and round(val) == 786 and phi(-0.5) == -9)


# --- 特性根: Lambert W で全部の枝を調べる ---
def rightmost(delta, b, tau):
    vals = [complex(lambertw(-b * tau * math.exp(delta * tau), k)) / tau - delta for k in range(-6, 7)]
    for v in vals:
        assert abs(v + delta + b * np.exp(-v * tau)) < 1e-6 * (1 + abs(b))
    return max(v.real for v in vals)


check("r tau=1.5 は負", rightmost(0, 1, 1.5) < 0)
check("r tau=1.65 は正", rightmost(0, 1, 1.65) > 0)
check("r tau=pi/2 は 0", abs(rightmost(0, 1, math.pi / 2)) < 1e-10)
ok = True
for delta in [0.0, 0.3, 1.0, 2.5]:
    for b in [0.2, 0.9, 1.5, 3.0, 8.0]:
        if b <= delta:
            ok &= all(rightmost(delta, b, tau) < 0 for tau in [0.1, 1, 5, 20])
            continue
        tc = math.acos(-delta / b) / math.sqrt(b * b - delta * delta)
        ok &= all(rightmost(delta, b, f * tc) < 0 for f in [0.1, 0.7, 0.98])
        ok &= all(rightmost(delta, b, f * tc) > 0 for f in [1.02, 1.5, 4.0])
        # 虚軸を越える向き（差分）と式 omega^2/|F_lambda|^2
        om = math.sqrt(b * b - delta * delta)
        d = (rightmost(delta, b, tc * 1.0001) - rightmost(delta, b, tc * 0.9999)) / (0.0002 * tc)
        ok &= abs(d - om ** 2 / abs(1 + tc * delta + 1j * tc * om) ** 2) < 1e-3 * (1 + abs(d))
check("境目の定理（Lambert W と一致）、横切る速さ", ok)
# 実根: c<=1/e
for c, n in [(0.2, 2), (0.36, 2), (0.38, 0), (1.0, 0)]:
    x = np.linspace(-30, 0, 600001)
    g = x + c * np.exp(-x)
    check(f"実根の個数 c={c}", int(np.sum(g[1:] * g[:-1] < 0)) == n)
# r tau=pi/2+2πk を越えるたびに右半平面の根が2つ増える
for c, n in [(1.0, 0), (3.0, 2), (8.0, 4), (15.0, 6)]:
    roots = [complex(lambertw(-c, k)) for k in range(-40, 41)]
    check(f"右半平面の個数 c={c}", sum(z.real > 0 for z in roots) == n)


# --- アーラン分布の境目: 多項式の根と鎖の行列 ---
def chain_matrix(n, c):
    # tau=1, r=c
    a = float(n)
    M = np.zeros((n + 1, n + 1))
    M[0, n] = -c
    for j in range(1, n + 1):
        M[j, j] = -a
        M[j, j - 1] = a
    return M


def cn(n):
    th = math.pi / (2 * n)
    return n * math.tan(th) / math.cos(th) ** n


check("c2=4, c3=8/3", abs(cn(2) - 4) < 1e-12 and abs(cn(3) - 8 / 3) < 1e-12)
check("c4≈2.274, c10≈1.793", round(cn(4), 3) == 2.274 and round(cn(10), 3) == 1.793)
check("c_n>pi/2 と極限", all(cn(n) > math.pi / 2 for n in range(2, 2000)) and abs(cn(10 ** 6) - math.pi / 2) < 1e-4)
ok = True
for n in range(1, 13):
    cs = [0.1, 1, 10, 100] if n == 1 else [0.5 * cn(n), 0.99 * cn(n), 1.01 * cn(n), 3 * cn(n)]
    for c in cs:
        m = max(np.linalg.eigvals(chain_matrix(n, c)).real)
        ok &= (m < 0) == (n == 1 or c < cn(n))
check("鎖の固有値の符号が c_n で分かれる", ok)
ok = True
for n in [2, 3, 7]:
    for f in [0.2, 0.5, 0.9]:
        th = math.pi / (2 * n) + f * (math.pi / (n + 1) - math.pi / (2 * n))
        beta = math.pi - n * th
        z = n * math.sin(th) / math.sin(beta - th) * complex(math.cos(beta), math.sin(beta))
        c = n * math.sin(th) * math.sin(n * th) ** n / math.sin((n + 1) * th) ** (n + 1)
        ok &= abs(z * (1 + z / n) ** n + c) < 1e-8 * (1 + c) and z.real > 0
check("c>c_n の根の作り方", ok)

# --- 鎖への書き換え: 微分積分方程式を直接（台形の和で）解いて鎖と比べる ---
n, a, r = 3, 3.0, 1.0
dt, T = 0.002, 3.0
S = 14.0
s = np.arange(0, S + dt / 2, dt)
g = a ** n * s ** (n - 1) * np.exp(-a * s) / math.factorial(n - 1)
phi_fn = lambda t: 0.5 + 0.2 * np.sin(t)
hist = list(phi_fn(np.arange(-S, dt / 2, dt)))


def y_of(arr):
    seg = np.array(arr[-len(s):])[::-1]
    w = g * seg
    return dt * (w.sum() - 0.5 * (w[0] + w[-1]))


for _ in range(int(round(T / dt))):
    x = hist[-1]
    k1 = r * x * (1 - y_of(hist))
    pred = x + dt * k1
    k2 = r * pred * (1 - y_of(hist + [pred]))
    hist.append(x + dt / 2 * (k1 + k2))
w0 = [quad(lambda u: phi_fn(-u) * a ** j * u ** (j - 1) * math.exp(-a * u) / math.factorial(j - 1), 0, 60)[0]
      for j in range(1, n + 1)]
v = np.array([phi_fn(0.0)] + w0)
F = lambda v: np.array([r * v[0] * (1 - v[n])] + [a * (v[j - 1] - v[j]) for j in range(1, n + 1)])
for _ in range(int(round(T / dt))):
    k1 = F(v); k2 = F(v + dt / 2 * k1); k3 = F(v + dt / 2 * k2); k4 = F(v + dt * k3)
    v = v + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
check(f"鎖と積分の式の一致 差={abs(v[0]-hist[-1]):.2e}", abs(v[0] - hist[-1]) < 1e-5)

# --- 反例: f=y では差が有界でない ---
tau = 1.0
mu = float(lambertw(1.0).real)
for n in [1, 4, 32]:
    lo, hi = 0.0, 5.0
    for _ in range(100):
        m = (lo + hi) / 2
        lo, hi = (m, hi) if m - (1 + m * tau / n) ** (-n) < 0 else (lo, m)
    check(f"mu_n>mu (n={n})", lo > mu + 1e-6)

# --- 輪の固有値 (thm:08-secant) ---
ok = True
for m in range(1, 9):
    for B in [0.5, 3.0, 7.9, 8.1, 50.0]:
        k = [1.3, 0.7, 2.0, 0.9, 1.1, 0.5, 1.7, 1.0][:m]
        k[-1] = -B / np.prod(k[:-1])
        J = -np.eye(m)
        for j in range(m):
            J[j, (j - 1) % m] += k[j]
        ev = np.linalg.eigvals(J)
        formula = [-1 + B ** (1 / m) * np.exp(1j * math.pi * (2 * l + 1) / m) for l in range(m)]
        ok &= all(min(abs(e - f) for f in formula) < 1e-8 for e in ev)
        if m >= 3:
            sec = math.cos(math.pi / m) ** (-m)
            ok &= (max(ev.real) < 0) == (B < sec)
        else:
            ok &= max(ev.real) < 0
check("輪の固有値と sec^m", ok)
check("sec^3=8, sec^4=4, sec^5≈2.89",
      abs(math.cos(math.pi / 3) ** -3 - 8) < 1e-9 and abs(math.cos(math.pi / 4) ** -4 - 4) < 1e-9
      and round(math.cos(math.pi / 5) ** -5, 2) == 2.89)
check("A4", round(-1 + 3 ** 0.25 * math.cos(math.pi / 4), 3) == -0.069
      and round(-1 + 5 ** 0.25 * math.cos(math.pi / 4), 3) == 0.057
      and round(5 ** 0.25 * math.sin(math.pi / 4), 3) == 1.057)


# --- シンプソンの誤差（有理数の計算）---
def rk4_quad(dt, nsteps):
    def x_exact(t):
        total = Fraction(0)
        k = 0
        n = math.ceil(t)
        for k in range(n + 1):
            total += Fraction((-1) ** k) * (t - k + 1) ** k / math.factorial(k)
        return total

    def y(t):
        return Fraction(1) if t <= 1 else x_exact(t - 1)

    x = Fraction(1)
    out = []
    for i in range(nsteps):
        t = i * dt
        x -= dt / 6 * (y(t) + 4 * y(t + dt / 2) + y(t + dt))
        out.append((t + dt, x - x_exact(t + dt)))
    return out


for m in [5, 12]:
    d = Fraction(2, 2 * m + 1)
    res = rk4_quad(d, int(3 / d))
    sel = [e for t, e in res if (m + 1) * d <= t <= 3]
    check(f"反例 -D^2/24 (m={m})", len(sel) > 0 and all(e == -d * d / 24 for e in sel))
    d = Fraction(1, m)
    check(f"D=1/m は [0,4] で厳密 (m={m})", all(e == 0 for _, e in rk4_quad(d, 4 * m)))
    d = Fraction(4, 4 * m + 1)
    sel = [e for t, e in rk4_quad(d, 2 * m) if (m + 1) * d <= t <= 2 * m * d]
    check(f"B4 +D^2/96 (m={m})", len(sel) > 0 and all(e == d * d / 96 for e in sel))

# --- 演習の数値 ---
check("A2", abs(math.pi / (2 * 0.5) - math.pi) < 1e-12 and round(2 * math.pi / 0.5, 1) == 12.6
      and round(math.exp(1) * 1000) == 2718)
tc = 2 * math.pi / (3 * math.sqrt(3))
check("B1 tau_c≈1.21/delta と x*=3", round(tc, 2) == 1.21 and rightmost(1, 2, 0.98 * tc) < 0 < rightmost(1, 2, 1.02 * tc)
      and abs(math.exp(3) * 3 * math.exp(-3) - 3) < 1e-12)
# A2(2): r=0.5, K=1000, tau=2, phi=500 の非線形の解が K を何度も横切る (中点法の予測子修正子)
r_, K_, tau_, m_ = 0.5, 1000.0, 2.0, 400
d_ = tau_ / m_
Ns = [500.0] * (m_ + 1)
for i in range(30 * m_):  # t <= 60
    now = len(Ns) - 1
    f0 = r_ * Ns[now] * (1 - Ns[now - m_] / K_)
    pred = Ns[now] + d_ * f0
    f1 = r_ * pred * (1 - Ns[now - m_ + 1] / K_)
    Ns.append(Ns[now] + d_ * (f0 + f1) / 2)
cross = sum((a - K_) * (b - K_) < 0 for a, b in zip(Ns, Ns[1:]))
check("A2 非線形の解は K を何度も横切り K に近づく", cross >= 8 and abs(Ns[-1] - K_) < 1)
check("A2 の矛盾に使う値 r'tau=1/2>1/e", 0.5 > 1 / math.e
      and max(math.log(q) / q for q in np.linspace(1, 20, 20000)) <= 1 / math.e + 1e-12)

# データの段落: 同じ周期 P を与える (delta, b, tau) は多数あり、P/4 <= tau < P/2
P_ = 10.0
w_ = 2 * math.pi / P_
ok = True
for delta in [0.0, 0.1, 1.0, 10.0]:
    b_ = math.hypot(w_, delta)
    t_ = math.acos(-delta / b_) / w_
    ok &= abs(1j * w_ + delta + b_ * np.exp(-1j * w_ * t_)) < 1e-10
    ok &= P_ / 4 - 1e-12 <= t_ < P_ / 2
check("同じ周期をもつ母数の組と遅れの範囲", ok)

# B3: V の時間微分
ok = True
for N, w in [(0.3, 2.0), (1.7, 0.1), (3.0, 3.0), (0.9, 1.0)]:
    r_, K_, tau_ = 1.3, 1.6, 4.0
    dN, dw = r_ * N * (1 - w / K_), (N - w) / tau_
    Vd = (1 - K_ / N) * dN + r_ * tau_ / K_ * (w - K_) * dw
    ok &= abs(Vd + r_ / K_ * (w - K_) ** 2) < 1e-12
check("B3 の V'", ok)
# C2: b < 2(a+delta)^2/a
ok = True
for delta in [0.3, 1.0, 2.0]:
    for a in [0.1, 0.5, 1.0, 3.0, 20.0]:
        bc = 2 * (a + delta) ** 2 / a
        for f, sign in [(0.99, True), (1.01, False)]:
            M = np.array([[-delta, 0, -f * bc], [a, -a, 0], [0, a, -a]])
            ok &= (max(np.linalg.eigvals(M).real) < 0) == sign
        ok &= bc >= 8 * delta - 1e-12
check("C2 の条件と 8delta", ok)
# ヒル型の利得 G<n、固定した遅れの臨界値
ok = True
for n_, al in [(1.0, 50.0), (4.0, 5.0)]:
    lo, hi = 0.0, al
    for _ in range(200):
        m = (lo + hi) / 2
        lo, hi = (m, hi) if m * (1 + m ** n_) < al else (lo, m)
    G = n_ * lo ** n_ / (1 + lo ** n_)
    ok &= G < n_
    if G > 1:
        t_c = math.acos(-1 / G) / math.sqrt(G * G - 1)
        ok &= rightmost(1, G, 0.97 * t_c) < 0 < rightmost(1, G, 1.03 * t_c)
check("ヒル型の利得と臨界の遅れ", ok)

# 例題
n1 = 0.5 * math.exp(0.5)
n2 = n1 * math.exp(1 - (math.exp(0.5) - 1))
check("例題の N(1), N(2)", round(n1, 3) == 0.824 and round(n2, 2) == 1.17)
check("例題の臨界の遅れと周期", round(2 * math.pi / (0.3 * math.sqrt(3)), 1) == 12.1
      and round(2 * math.pi / (0.1 * math.sqrt(3))) == 36 and rightmost(0.1, 0.2, 12.0) < 0 < rightmost(0.1, 0.2, 12.2))
check("b<0 の反例", rightmost(1, -2, 1.0) > 0)

# 率の違う3段の輪の境目
ok = True
for d1, d2, d3 in [(1, 1, 1), (1, 1, 0.1), (0.5, 2, 3)]:
    g = (d1 + d2 + d3) * (1 / d1 + 1 / d2 + 1 / d3) - 1
    for f in [0.99, 1.01]:
        ev = np.roots(np.polyadd(np.poly([-d1, -d2, -d3]), [f * g * d1 * d2 * d3]))
        ok &= (max(ev.real) < 0) == (f < 1)
    ok &= g >= 8 - 1e-12
check("率の違う3段の境目", ok)

print("失敗:", FAIL if FAIL else "なし")
sys.exit(1 if FAIL else 0)
