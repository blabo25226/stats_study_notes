"""第9章の本文・解答の数値、恒等式、反例を確かめる。不一致があれば非0で終わる。

乱数を使う実験は sim_ch09.py。ここでは乱数は恒等式の確認にだけ使う（シード固定）。
"""
import math
import sys

import numpy as np

fails = []


def ok(cond, msg):
    if not cond:
        fails.append(msg)


def close(a, b, tol, msg):
    ok(abs(a - b) <= tol, f"{msg}: {a} != {b}")


rng = np.random.default_rng(9)

# 本文: 手で1刻み, 演習A1
y1 = 1 + (-2) * 1 * 0.25 + 0.3
y2 = y1 + (-2) * y1 * 0.25 - 0.1
close(y1, 0.8, 1e-12, "A1 Y1")
close(y2, 0.3, 1e-12, "A1 Y2")
close(0.8 - 2 * 0.8 * 0.25, 0.4, 1e-12, "A1 mean")

# A2: 漸化式と閉じた式
theta, sig, T, N = 1.3, 0.7, 2.0, 40
h = T / N
v = 0.0
for _ in range(N):
    v = (1 - theta * h) ** 2 * v + sig ** 2 * h
close(v, sig ** 2 / (2 * theta) * (1 - (1 - theta * h) ** (2 * N)) / (1 - theta * h / 2), 1e-12, "A2 closed")
N = 10 ** 6
h = T / N
close(sig ** 2 / (2 * theta) * (1 - (1 - theta * h) ** (2 * N)) / (1 - theta * h / 2),
      sig ** 2 / (2 * theta) * (1 - math.exp(-2 * theta * T)), 1e-5, "A2 limit")

# 命題: int W dW の恒等式
n, T = 50, 1.7
dw = rng.standard_normal(n) * math.sqrt(T / n)
w = np.concatenate([[0], np.cumsum(dw)])
close((w[-1] ** 2 - T) / 2 - float(np.sum(w[:-1] * dw)), 0.5 * float(np.sum(dw ** 2 - T / n)), 1e-12, "WdW identity")

# 幾何ブラウン運動: 求積で E[e^{D-h/2}(1+D)] = 1+h, および下からの評価
x, wt = np.polynomial.hermite_e.hermegauss(80)
wt = wt / wt.sum()
for h in (0.5, 0.1):
    d = math.sqrt(h) * x
    close(float(np.sum(wt * np.exp(d - h / 2) * (1 + d))), 1 + h, 1e-10, "gbm cross")
    close(float(np.sum(wt * np.exp(d))), math.exp(h / 2), 1e-10, "mgf")
    close(float(np.sum(wt * d * np.exp(d))), h * math.exp(h / 2), 1e-10, "E De^D")
    close(float(np.sum(wt * d ** 2 * np.exp(d))), (h + h * h) * math.exp(h / 2), 1e-10, "E D2e^D")
for h in np.linspace(1e-4, 1, 2000):
    ok(math.e - (1 + h) ** (1 / h) >= 11 * math.e / 72 * h - 1e-12, f"gbm lower {h}")
    ok(math.log1p(h) <= h - h * h / 2 + h ** 3 / 3 + 1e-15, "log ineq")
close(math.e - 1.25 ** 4, 0.277, 5e-4, "h=1/4")
close(math.e - 1.125 ** 8, 0.152, 1e-3, "h=1/8")

# 弱収束の線形の例: 主要項
mu, x0, T = 0.8, 1.5, 1.0
h = 1e-5
err = x0 * (1 + mu * h) ** round(T / h) - x0 * math.exp(mu * T)
close(err / h, -0.5 * x0 * mu ** 2 * T * math.exp(mu * T), 1e-3, "weak leading term")

# 超線形の反例: 解, 近似の下界, u の後退方程式
for t in (0.3, 2.0):
    xi = 1.7
    s = lambda t: xi / math.sqrt(1 + 2 * xi ** 2 * t)
    close((s(t + 1e-6) - s(t - 1e-6)) / 2e-6, -s(t) ** 3, 1e-6, "ode")
z = 2.0
for n in range(1, 6):
    z = z * abs(1 - 2 * z * z)
    ok(math.log(z) >= 3 ** n * math.log(2) - 1e-9, "double exponential")
u = lambda t, x: x * x / (1 + 2 * x * x * (1.0 - t))
for t, xx in ((0.2, 0.7), (0.9, -2.0)):
    e = 1e-5
    ut = (u(t + e, xx) - u(t - e, xx)) / (2 * e)
    ux = (u(t, xx + e) - u(t, xx - e)) / (2 * e)
    close(ut - xx ** 3 * ux, 0, 1e-5, "backward eq cubic")
    close(u(1.0, xx), xx * xx, 1e-12, "terminal")

# 弱収束の例: u(t,y)=y^2 exp((2mu+s^2)(T-t))
mu, s = 0.3, 0.6
u = lambda t, y: y * y * math.exp((2 * mu + s * s) * (1 - t))
t, y, e = 0.4, 1.2, 1e-4
res = ((u(t + e, y) - u(t - e, y)) / (2 * e) + mu * y * (u(t, y + e) - u(t, y - e)) / (2 * e)
       + 0.5 * s * s * y * y * (u(t, y + e) - 2 * u(t, y) + u(t, y - e)) / e ** 2)
close(res, 0, 1e-5, "backward eq gbm")

# 加法的雑音の証明の恒等式: int M ds = int (t_{k+1}-s) dM （折れ線で確認）
m = 20000
s = np.linspace(0, 0.25, m + 1)
M = np.concatenate([[0], np.cumsum(rng.standard_normal(m) * math.sqrt(0.25 / m))])
lhs = float(np.sum((M[1:] + M[:-1]) / 2 * np.diff(s)))
rhs = float(np.sum((0.25 - (s[1:] + s[:-1]) / 2) * np.diff(M)))
close(lhs, rhs, 1e-10, "parts identity")

# B1
for mu in (-0.9, 0.5, 2.0):
    for h in (0.5, 0.1, 0.01):
        N = round(1 / h)
        ok((1 + mu * h) ** N < math.exp(mu), "B1 inequality")

# B2
eps2 = 1e-4
h = 0.01 / math.sqrt(1.92)
close(h, 0.00722, 5e-6, "B2 h")
close(2 / (eps2 - 0.64 * h * h), 30000, 1e-6, "B2 M")
h = 1 / 139
need = 2 / (eps2 - 0.64 * h * h)
ok(math.ceil(need) == 29907, f"B2 M integer {need}")
ok((0.8 * h) ** 2 + 2 / 29907 <= eps2, "B2 check")
close(1 / 0.00722, 138.5, 0.2, "B2 N")
close((0.8 * h) ** 2, 3.312e-5, 1e-8, "B2 bias2")
grid = np.linspace(1e-4, 0.0124, 4000)
cost = 2 / (grid * (eps2 - 0.64 * grid ** 2))
close(float(grid[cost.argmin()]), 0.00722, 1e-5, "B2 optimum")

# B3
th, D = 1.4, 1e-4
close(((1 - math.exp(-th * D)) / D - th) / D, -th ** 2 / 2, 1e-3, "B3")

# B4
mu, T = 0.7, 2.0
A = lambda h: (1 + mu * h) ** (T / h)
e = math.exp(mu * T)
c1 = -mu ** 2 * T * e / 2
close((A(1e-5) - e) / 1e-5, c1, 1e-3, "B4 c1")
r = [(2 * A(h / 2) - A(h) - e) / h ** 2 for h in (1e-2, 5e-3)]
close(r[0] / r[1], 1, 0.05, "B4 second order")

# C2: 求積で式を確認し、h^2 の係数を確認
for h in (0.5, 0.1):
    d = math.sqrt(h) * x
    g = 1 + d + d * d / 2
    close(float(np.sum(wt * np.exp(d) * g)), math.exp(h / 2) * (1 + h) * (1 + h / 2), 1e-10, "C2 cross")
    close(float(np.sum(wt * g * g)), 1 + 2 * h + 0.75 * h * h, 1e-10, "C2 square")


def c2(N):
    h = 1.0 / N
    p = N * (h / 2 + math.log1p(h) + math.log1p(h / 2) - 2 * h)
    q = N * (math.log1p(2 * h + 0.75 * h * h) - 2 * h)
    return math.e ** 2 * (-2 * math.expm1(p) + math.expm1(q))


close(c2(64) * 64 ** 2, 5.74, 0.006, "C2 N=64")
close(c2(1024) * 1024 ** 2, 5.95, 0.006, "C2 N=1024")
close(c2(16384) * 16384 ** 2, 155 * math.e ** 2 / 192, 0.002, "C2 limit")
close(155 * math.e ** 2 / 192, 5.97, 0.01, "C2 constant")

# 数値実験の節: 理論値の表と傾き
for h, v in ((1 / 8, 0.1525), (1 / 32, 0.0413), (1 / 64, 0.0209)):
    close(math.e - (1 + h) ** (1 / h), v, 6e-5, "table A")
    close((1 + h) ** (1 / h) - math.e, -v, 6e-4, "table B sign")
for h, v in ((1 / 8, -0.15250), (1 / 32, -0.04129), (1 / 64, -0.02094)):
    close((1 + h) ** (1 / h) - math.e, v, 6e-6, "table B")
hs = np.array([2.0 ** -k for k in range(2, 7)])
sl = np.polyfit(np.log(hs), np.log([math.e - (1 + h) ** (1 / h) for h in hs]), 1)[0]
close(float(sl), 0.93, 0.006, "exact weak slope")

# 追加した本文の数値
for k, v in ((4, 2.4414), (8, 2.5658), (16, 2.6379), (32, 2.6770)):
    close((1 + 1 / k) ** k, v, 5e-5, "ode table")
A = lambda k: (1 + 1 / k) ** k
close(2 * A(8) - A(4), 2.69016, 5e-6, "richardson 1")
close(2 * A(16) - A(8), 2.71007, 5e-6, "richardson 2")
for k, v in ((4, 0.27688), (8, 0.15250), (16, 0.08035)):
    close(math.e - A(k), v, 5e-6, "rich err")
close(math.e - (2 * A(8) - A(4)), 0.02812, 5e-6, "rich err2")
close(math.e - (2 * A(16) - A(8)), 0.00821, 5e-6, "rich err3")
close(1.3 * 0.9 * 1.2 * 1.4, 1.9656, 1e-12, "coarse fine")
close(1.2 * 1.6, 1.92, 1e-12, "coarse")
close(math.exp(0.3), 1.350, 5e-4, "exact path")
for h in (0.3, 0.05):
    d = math.sqrt(h) * x
    delta = np.exp(d - h / 2) - 1 - d
    close(float(np.sum(wt * delta)), 0, 1e-12, "local mean")
    close(float(np.sum(wt * delta ** 2)), math.expm1(h) - h, 1e-12, "local ms")
th, sg, h = 1.2, 0.8, 1e-3
uu = np.linspace(0, h, 100001)
close(float(np.sum((1 - np.exp(-th * (uu[1:] + uu[:-1]) / 2)) ** 2) * (uu[1] - uu[0])) * sg ** 2 / (sg ** 2 * th ** 2 * h ** 3 / 3), 1, 2e-3, "OU local")
close(2 * math.exp(-16), 2.3e-7, 5e-9, "tail bound")

# 超線形の注意: h=1/16 では |y|<=sqrt(2/h) で絶対値が増えず、超えると発散する
h = 1 / 16
thr = math.sqrt(2 / h)
close(thr, math.sqrt(32), 1e-12, "threshold")
for y0, grows in ((0.999 * thr, False), (1.001 * thr, True), (-0.999 * thr, False), (-1.001 * thr, True)):
    y, up = y0, False
    for _ in range(16):
        yn = y * (1 - h * y * y)
        up = up or abs(yn) > abs(y)
        y = yn
        if abs(y) > 1e50:
            break
    ok(up == grows, f"threshold behaviour {y0}")
ok(math.erfc(thr / math.sqrt(2)) <= 2 * math.exp(-16), "tail prob")

# 不連続な f の反例: (1+1/N)^N < e
for N in (1, 2, 10, 100, 10 ** 4, 10 ** 6):
    ok((1 + 1 / N) ** N < math.e, f"nonsmooth {N}")

# 演習A3(iv): E Y_N^2 の閉じた式と誤差の 1 次
T = 1.3
rs = []
for N in (50, 100, 200, 400):
    h = T / N
    v = 0.0
    for _ in range(N):
        v = (1 - h) ** 2 * v + 4 * h
    close(v, 2 * (1 - (1 - h) ** (2 * N)) / (1 - h / 2), 1e-12, "A3iv closed")
    rs.append(abs(v - 2 * (1 - math.exp(-2 * T))) / h)
ok(max(rs) / min(rs) < 1.05, f"A3iv order {rs}")

# 演習B2: N=138 と 139 の比較
m138 = math.ceil(2 / (1e-4 - (0.8 / 138) ** 2))
m139 = math.ceil(2 / (1e-4 - (0.8 / 139) ** 2))
ok((m138, m139, 138 * m138, 139 * m139) == (30124, 29907, 4157112, 4157073), "B2 compare")
close(2 / (1e-4 - (0.8 / 139) ** 2), 29906.35, 0.05, "B2 M real")
close((0.8 / 139) ** 2 + 2 / 29907, 9.99986e-5, 5e-11, "B2 sum")

# 演習C2: xi の積率の式と次数、max の2乗誤差が h^2 の大きさ（乱数）
for h in (0.5, 0.1, 0.02):
    d = math.sqrt(h) * x
    g = 1 + d + d * d / 2
    xik = np.exp(d) - g
    close(float(np.sum(wt * xik)), math.exp(h / 2) - 1 - h / 2, 1e-12, "C2 xi mean")
    close(float(np.sum(wt * xik ** 2)),
          math.exp(2 * h) - 2 * math.exp(h / 2) * (1 + 1.5 * h + 0.5 * h * h) + 1 + 2 * h + 0.75 * h * h,
          1e-10, "C2 xi square")
    close(float(np.sum(wt * (g - 1 - h / 2) ** 2)), h + h * h / 2, 1e-10, "C2 var g")
    ok(float(np.sum(wt * xik ** 2)) <= h ** 3, "C2 xi order")
ratios = []
for N in (16, 64, 256):
    h = 1 / N
    d = math.sqrt(h) * rng.standard_normal((20000, N))
    err = np.exp(np.cumsum(d, axis=1)) - np.cumprod(1 + d + d * d / 2, axis=1)
    ratios.append(float(np.mean(np.max(err ** 2, axis=1))) / h ** 2)
# 裾が重いので比は揺れる。h を 1/16 倍にしても h^2 で割った値が大きくならないことだけを見る
ok(max(ratios) < 30, f"C2 max order {ratios}")
close(2 * math.sqrt(2), 2.8, 0.03, "cost constant")

# 追加2: 振動子の2歩、OUの重みの差、GBMの c1、共通乱数の本数
q, pp = 1.0, 0.0
for dwn in (0.2, -0.4):
    q, pp = q + pp * 0.5, pp - (q + pp) * 0.5 + dwn
    if dwn == 0.2:
        close(q, 1.0, 1e-12, "osc Q1"); close(pp, -0.3, 1e-12, "osc P1")
close(q, 0.85, 1e-12, "osc Q2"); close(pp, -1.05, 1e-12, "osc P2")
th = 1.5
for N in (10, 100, 1000):
    h = 1.0 / N
    s_ = (np.arange(N * 20) + 0.5) / (N * 20)
    k = np.floor(s_ / h + 1e-12)
    diff = np.abs(np.exp(-th * (1 - s_)) - (1 - th * h) ** (N - 1 - k))
    ok(diff.max() <= 3 * h, f"OU weight {N} {diff.max() / h}")
for mu, sg in ((0.0, 1.0), (0.3, 0.6)):
    T, x0, h = 1.0, 1.2, 1e-5
    a = 2 * mu + sg ** 2
    err = x0 ** 2 * (((1 + mu * h) ** 2 + sg ** 2 * h) ** round(T / h) - math.exp(a * T))
    close(err / h, x0 ** 2 * math.exp(a * T) * T * (mu ** 2 - a ** 2 / 2), 2e-2, "GBM c1")
close((1.4 / 0.0021) ** 2 / 4.4e5, 1, 0.02, "M independent")
close((0.077 / 0.0021) ** 2 / 1.3e3, 1, 0.04, "M coupled")

# 追加3: 一般の GBM の2乗誤差と表、局所の交差項
for N, v, w in ((4, 0.5722, 0.2769), (16, 0.2087, 0.0804), (64, 0.0801, 0.0209), (256, 0.0357, 0.0053)):
    h = 1 / N
    ms = math.exp(2.25) - 2 * (math.exp(h) * (1 + h + 0.25 * h)) ** N + ((1 + h) ** 2 + 0.25 * h) ** N
    close(math.sqrt(ms), v, 5e-5, "gbm strong table")
    close(math.e - (1 + h) ** N, w, 5e-5, "gbm weak table")
for h in (0.25, 0.05):
    d = math.sqrt(h) * x
    close(float(np.sum(wt * np.exp((1 - 0.125) * h + 0.5 * d) * (1 + h + 0.5 * d))),
          math.exp(h) * (1 + h + 0.25 * h), 1e-10, "gbm general cross")

# 追加4
close(math.sqrt(0.02 ** 2 + 2 / 1e4), 0.0245, 5e-5, "mse example")
# P_2 上の GBM 生成作用素の行列指数: y^2 の係数は exp((2mu+s^2) tau)
mu, sg, tau = 0.4, 0.7, 0.8
Lk = np.diag([0.0, mu, 2 * mu + sg ** 2])
close(float(np.exp(np.diag(Lk) * tau)[2]), math.exp((2 * mu + sg ** 2) * tau), 1e-12, "affine")

# 追加5: 偏りがあるときの区間の被覆確率
from statistics import NormalDist
Phi = NormalDist().cdf
close(Phi(1.96 - 1) - Phi(-1.96 - 1), 0.83, 5e-3, "coverage r=1")
close(Phi(1.96 - 2) - Phi(-1.96 - 2), 0.48, 5e-3, "coverage r=2")

if fails:
    print(f"FAILED {len(fails)}")
    for f in fails[:20]:
        print(" ", f)
    sys.exit(1)
print("check_ch09: all assertions passed")
