"""第6章の数値・恒等式・有限の反例の検査（乱数は使わない）。不一致なら非0で終わる。"""
import math
import sys

import numpy as np
from scipy.integrate import quad, solve_ivp

fails = []


def chk(name, got, want, tol=1e-6):
    if not abs(got - want) <= tol:
        fails.append((name, got, want))


def d1(f, x, h=1e-4):
    return (f(x + h) - f(x - h)) / (2 * h)


def d2(f, x, h=1e-4):
    return (f(x + h) - 2 * f(x) + f(x - h)) / h ** 2


# 6.3 2乗の積分の指数モーメント: PDE と、Riccati の常微分方程式
lam = 0.7
g = math.sqrt(2 * lam)


def u_cos(t, x):
    return math.cos(g * t) ** -0.5 * math.exp(g * x * x / 2 * math.tan(g * t))


for t, x in [(0.3, 0.5), (0.9, -0.8)]:
    chk("cos-pde", d1(lambda s: u_cos(s, x), t), 0.5 * d2(lambda y: u_cos(t, y), x) + lam * x * x * u_cos(t, x), 1e-4)
chk("cos-example", u_cos(0, 0), 1)
chk("cos-quarter", math.cos(math.pi / 4) ** -0.5, 2 ** 0.25)
chk("cos-number", 2 ** 0.25, 1.1892, 5e-5)


# 同じ値を、ブラウン運動の共分散の固有値の積（Karhunen-Loeve）でも確かめる（x=0, t=1）
n = np.arange(1, 2_000_000)
ev = 1 / ((n - 0.5) ** 2 * math.pi ** 2)
chk("cos-KL", float(np.exp(-0.5 * np.sum(np.log1p(-2 * lam * ev)))), u_cos(1.0, 0), 1e-4)


# チコノフの級数（熱方程式）。G の導関数は Cauchy の積分で数値的に求める
def Gk(k, t, m=400):
    th = 2 * np.pi * np.arange(m) / m
    z = t + t / 2 * np.exp(1j * th)
    return math.factorial(k) * np.mean(np.exp(-1 / z ** 2) * (2 / t) ** k * np.exp(-1j * k * th)).real


def tych(t, x, K=30):
    return sum(Gk(k, t) * 2 ** k * x ** (2 * k) / math.factorial(2 * k) for k in range(K))


chk("tych-pde", d1(lambda s: tych(s, 0.7), 1.0), 0.5 * d2(lambda y: tych(1.0, y), 0.7, 1e-3), 1e-5)
chk("tych-origin", tych(1.0, 0.0), math.exp(-1), 1e-10)

# V<0 の反例
chk("negV-pde", 0.5 * d2(lambda y: math.cos(2 * y) / math.cos(2), 0.3) + 2 * math.cos(0.6) / math.cos(2), 0, 1e-5)
if not 1 / math.cos(2) < 0:
    fails.append(("negV-sign",))

# 例題: 上半分の滞在時間
occ = quad(lambda y: 2 * min(0.25, y) * (1 - max(0.25, y)), 0.5, 1)[0]
chk("occ", occ, 1 / 16)
chk("exit-time", quad(lambda y: 2 * min(0.25, y) * (1 - max(0.25, y)), 0, 1, points=[0.25])[0], 3 / 16)

# ポアソン核と級数
r, ph = 0.5, math.pi / 3
pk = quad(lambda s: abs(math.sin(s)) * (1 - r * r) / (2 * math.pi * (1 - 2 * r * math.cos(ph - s) + r * r)),
          0, 2 * math.pi, points=[math.pi])[0]
k = np.arange(1, 200)
ser = 2 / math.pi - 4 / math.pi * np.sum(r ** (2 * k) * np.cos(2 * k * ph) / (4 * k * k - 1))
chk("poisson", pk, float(ser), 1e-9)


# h 変換の恒等式（時刻に依存、k あり）: h = 閉形式の解を時間反転
def hs(t, y, t1=1.0, kap=1.0):
    gm = math.sqrt(kap)
    s = t1 - t
    return math.cosh(gm * s) ** -0.5 * math.exp(-gm / 2 * y * y * math.tanh(gm * s))


f = lambda t, y: math.sin(y) * math.exp(t / 3) + y ** 2 * t
t0, y0 = 0.4, 0.6
kk = y0 ** 2 / 2
hf = lambda t, y: hs(t, y) * f(t, y)
lhs = (d1(lambda t: hf(t, y0), t0) + 0.5 * d2(lambda y: hf(t0, y), y0) - kk * hf(t0, y0)) / hs(t0, y0)
rhs = d1(lambda t: f(t, y0), t0) + 0.5 * d2(lambda y: f(t0, y), y0) + d1(lambda y: math.log(hs(t0, y)), y0) * d1(lambda y: f(t0, y), y0)
chk("htrans", lhs, rhs, 1e-4)

# 出口で条件づけたドリフト
for mu in (1.0, -2.0):
    h = lambda x: (1 - math.exp(-2 * mu * x)) / (1 - math.exp(-2 * mu))
    chk("coth", mu + d1(h, 0.5) / h(0.5), mu / math.tanh(mu * 0.5), 1e-6)
chk("h-number", (1 - math.exp(-1)) / (1 - math.exp(-2)), 0.7311, 5e-5)
chk("coth-number", 1 / math.tanh(0.5), 2.164, 5e-4)

# 生存条件つき
chk("S1", math.cosh(1) ** -0.5, 0.805, 5e-4)
chk("haz1", math.tanh(1) / 2, 0.381, 5e-4)
sol = solve_ivp(lambda t, v: -2 * math.tanh(1 - t) * v + 1, (0, 1), [0.0], rtol=1e-10, atol=1e-12)
chk("var-surv", float(sol.y[0, -1]), math.tanh(1), 1e-7)
t = 0.4
vt = math.cosh(1 - t) ** 2 * (math.tanh(1) - math.tanh(1 - t))
sol = solve_ivp(lambda s, v: -2 * math.tanh(1 - s) * v + 1, (0, t), [0.0], rtol=1e-10, atol=1e-12)
chk("var-surv-t", float(sol.y[0, -1]), vt, 1e-7)

# 演習
A1 = lambda t, x: math.exp(-0.3 * t) * (x ** 4 + 6 * x * x * t + 3 * t * t)
chk("A1", d1(lambda s: A1(s, 0.8), 0.5), 0.5 * d2(lambda y: A1(0.5, y), 0.8) - 0.3 * A1(0.5, 0.8), 1e-5)
chk("A2", 1 / math.cosh(1), 0.648, 5e-4)
chk("A4", math.exp(-1), 0.3679, 5e-5)
kap, x = 1.7, 0.9
gm = math.sqrt(kap)
S = lambda s: math.cosh(gm * s) ** -0.5 * math.exp(-gm * x * x / 2 * math.tanh(gm * s))
chk("B1", -d1(lambda s: math.log(S(s)), 0.7), gm / 2 * math.tanh(gm * 0.7) + kap * x * x / (2 * math.cosh(gm * 0.7) ** 2), 1e-6)
v3 = lambda y: (y - y ** 3) / 3
chk("B3", 0.5 * d2(v3, 0.37), -0.37, 1e-6)
chk("B3-b", v3(0.37) / 0.37, (1 - 0.37 ** 2) / 3)
d = 3
u4 = lambda rr: (1 - rr ** 4) / (2 * (d + 2))
chk("B4", 0.5 * (d2(u4, 0.6) + (d - 1) / 0.6 * d1(u4, 0.6)), -0.36, 1e-6)
chk("B5", math.log(0.5) / math.log(0.01), 0.1505, 5e-5)
# C1: 級数解と (4/pi) sin x e^{-t/2}
xx, t = 1.1, 6.0
n = np.arange(1, 400, 2)
series = float(np.sum(4 / math.pi * np.exp(-n * n * t / 2) * np.sin(n * xx) / n))
chk("C1", series, 4 / math.pi * math.sin(xx) * math.exp(-t / 2), 1e-5)
chk("C1-int", quad(lambda y: 2 / math.pi * math.sin(y), 0, math.pi)[0], 4 / math.pi)
lamC = lambda s: (math.exp(-s) + 2 * math.exp(-2 * s)) / (math.exp(-s) + math.exp(-2 * s))
chk("C2", lamC(math.log(2)), 4 / 3)
# C4
lam = 0.9
g = math.sqrt(2 * lam)
chk("C4", 0.5 * d2(lambda y: math.cos(g * y) / math.cos(g), 0.2), -lam * math.cos(0.2 * g) / math.cos(g), 1e-5)

# 割引つきの全時間の平均
lm = 0.8
chk("resolvent", quad(lambda s: math.exp(-lm * s - s / 2) * math.cos(0.3), 0, np.inf)[0], math.cos(0.3) / (lm + 0.5))
# 有限の場合の h 変換
for p in (0.6, 0.4):
    rq = (1 - p) / p
    chk("ruin", p * (1 - rq ** 3) / (1 - rq ** 2), 0.76, 1e-12)
# 3次元ベッセル過程の推移密度
pt = lambda t, z: math.exp(-z * z / (2 * t)) / math.sqrt(2 * math.pi * t)
q = lambda t, x, y: y / x * (pt(t, y - x) - pt(t, y + x))
chk("bes-mass", quad(lambda y: q(0.7, 1.3, y), 0, np.inf)[0], 1, 1e-8)
chk("bes-second", quad(lambda y: y * y * q(0.7, 1.3, y), 0, np.inf)[0], 1.3 ** 2 + 3 * 0.7, 1e-8)
chk("bes-maxwell", q(0.7, 1e-4, 0.9), math.sqrt(2 / math.pi) * 0.81 / 0.7 ** 1.5 * math.exp(-0.81 / 1.4), 1e-6)
chk("bridge-number", 0.5 * math.erfc(1 / math.sqrt(2)), 0.1587, 5e-5)
chk("bridge-free", 0.5 * math.erfc(1.41 / math.sqrt(2)), 0.0793, 5e-5)

# 到達時刻のラプラス変換（逆ガウス型の密度を積分）
for mu in (0.8, -0.5):
    x0, lm = 1.2, 0.6
    dens = lambda s: x0 / math.sqrt(2 * math.pi * s ** 3) * math.exp(-(x0 - mu * s) ** 2 / (2 * s))
    chk("hit-lap", quad(lambda s: math.exp(-lm * s) * dens(s), 0, np.inf)[0],
        math.exp(-x0 * (math.sqrt(mu * mu + 2 * lm) - mu)), 1e-8)
# 消滅と流出の区間
cc = 0.7
ui = lambda s, y: math.exp(-(cc + math.pi ** 2 / 2) * s) * math.sin(math.pi * y)
chk("interval-pde", d1(lambda s: ui(s, 0.3), 0.4), 0.5 * d2(lambda y: ui(0.4, y), 0.3) - cc * ui(0.4, 0.3), 1e-4)

if fails:
    for item in fails:
        print("NG", item)
    sys.exit(1)
print("check_ch06: all passed")
