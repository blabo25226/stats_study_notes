"""第2章の数値・恒等式・反例の確認。本文の式を、数値の解・階数の計算などの別の方法で確かめる。

不一致があれば AssertionError で非0終了する。
"""
import numpy as np
import sympy as sp
from scipy.integrate import quad, solve_ivp
from scipy.linalg import expm

rng = np.random.default_rng(20261226)


def close(a, b, tol=1e-7):
    assert np.allclose(a, b, rtol=tol, atol=tol), (a, b)


def ivp(f, x0, t):
    sol = solve_ivp(f, (t[0], t[-1]), x0, t_eval=t, rtol=1e-11, atol=1e-13)
    assert sol.success
    return sol.y


T = np.linspace(0, 10, 101)

# ---- flip-flop: 行列指数で解き、入れ替えた母数が同じ濃度を与える ----
def oral(ka, ke, V, D=100.0, F=1.0):
    A = np.array([[-ka, 0.0], [ka, -ke]])
    return np.array([(expm(A * t) @ [F * D, 0])[1] / V for t in T]), \
        np.array([(expm(A * t) @ [F * D, 0])[0] for t in T])


y1, g1 = oral(1.5, 0.3, 20)
y2, g2 = oral(0.3, 1.5, 4)
close(y1, y2)
assert np.max(np.abs(g1 - g2)) > 10
# Bateman の式と k_a=k_e の式
close(y1, 100 * 1.5 / (20 * 1.2) * (np.exp(-0.3 * T) - np.exp(-1.5 * T)))
close(oral(0.7, 0.7, 3)[0], 100 * 0.7 / 3 * T * np.exp(-0.7 * T))

# ---- テイラー係数と階数（記号微分。行列の冪で独立に確認） ----
ka, ke, V, D, F = sp.symbols("ka ke V D F", positive=True)
A = sp.Matrix([[-ka, 0], [ka, -ke]])
h = sp.Matrix([0, 1 / V])
x0 = sp.Matrix([D, 0])
ys = [sp.factor((h.T * A**k * x0)[0]) for k in range(6)]
a = D * ka / V
assert sp.simplify(ys[0]) == 0
assert sp.simplify(ys[1] - a) == 0
assert sp.simplify(ys[2] + a * (ka + ke)) == 0
assert sp.simplify(ys[3] - a * ((ka + ke) ** 2 - ka * ke)) == 0
J = sp.Matrix([[sp.diff(ys[i], v) for v in (ka, ke, V)] for i in (1, 2, 3)])
assert sp.simplify(J.det() + D**3 * ka**3 * (ka - ke) / V**4) == 0
assert J.subs({ka: 2, ke: 2, V: 1, D: 1}).rank() == 2
# F を未知にすると階数は3のまま（高次の係数を足しても）
ysF = [y.subs(D, F * D) for y in ys]
JF = sp.Matrix([[sp.diff(ysF[i], v) for v in (ka, ke, V, F)] for i in range(1, 6)])
assert JF.subs({ka: 2, ke: sp.Rational(1, 3), V: 3, F: sp.Rational(1, 2), D: 5}).rank() == 3

# ---- 伝達関数とマルコフ母数、有限個の一致（命題） ----
s = sp.symbols("s")
G = sp.factor((h.T * (s * sp.eye(2) - A).inv() * sp.Matrix([1, 0]))[0])
assert sp.simplify(G - ka / V / ((s + ka) * (s + ke))) == 0
# n+n'-1 個一致しても足りない最小の例（n=n'=1: k=0 だけ一致）
assert 1 * (-1) ** 0 == 1 * (-2) ** 0 and (-1) ** 1 != (-2) ** 1

# ---- 解析性を外す反例 ----
phi = lambda u: np.exp(-1 / u) if u > 0 else 0.0
assert quad(lambda t: phi(t - 1), 0, 2)[0] > 0.1

# ---- 独立性を外す反例: x20=0 なら b によらない、ロンスキアン ----
x1, x2, a_, b_ = sp.symbols("x1 x2 a b")
yy = [x1 * (-a_) ** k + x2 * (-b_) ** k for k in range(3)]
assert sp.factor(yy[1] ** 2 - yy[0] * yy[2] + x1 * x2 * (a_ - b_) ** 2) == 0

# ---- 標的細胞制限モデル ----
def tcl(beta, delta, c, p, T0, I0, V0):
    f = lambda t, z: [-beta * z[0] * z[2], beta * z[0] * z[2] - delta * z[1], p * z[1] - c * z[2]]
    return ivp(f, [T0, I0, V0], T)


base = tcl(0.4, 1.3, 2.1, 3.0, 2.0, 0.2, 0.5)
scaled = tcl(0.4, 1.3, 2.1, 3.0 / 5, 10.0, 1.0, 0.5)
close(base[2], scaled[2])
# c <-> delta の入れ替え（P=pT, Q=pI）
u = tcl(0.5, 3.0, 1.0, 1.0, 4.0, 1.0, 1.0)
w_ = tcl(0.5, 1.0, 3.0, 1.0, 4.0, 3.0, 1.0)
close(u[2], w_[2])

# I0=0: テイラー係数の式と、2根の差の恒等式
P, Q, W, b, c, d, w, z, V0 = sp.symbols("P Q W b c d w z V0", positive=True)
field = {P: -b * P * W, Q: b * P * W - d * Q, W: Q - c * W}
lie = lambda e: sp.expand(sum(sp.diff(e, v) * field[v] for v in field))
e, yt = W, []
for k in range(6):
    yt.append(sp.expand(e.subs({Q: 0, P: w / b, W: V0}).subs(b, z / V0)))
    e = lie(e)
sm = z + d
assert sp.simplify(yt[1] + c * V0) == 0
assert sp.simplify(yt[2] - V0 * (w + c**2)) == 0
assert sp.simplify(yt[3] + w * V0 * (c + sm) + c * yt[2]) == 0
S = sp.symbols("S")
assert sp.simplify(yt[4] - (w * V0 * (z**2 + (2 * c - sm) * z + sm * (sm + c) + w + c**2) - c * yt[3])) == 0
other = {z: d - 2 * c, d: z + 2 * c}
diff5 = yt[5] - yt[5].subs(other, simultaneous=True)
z2 = d - 2 * c
assert sp.simplify(diff5 + V0 * w * (c * (sm - 2 * c) + 3 * w) * (z - z2)) == 0
# y4 は2根で一致する
assert sp.simplify(yt[4] - yt[4].subs(other, simultaneous=True)) == 0
# 式 y5 + c y4 = (c,w,s,V0,K だけの式) - wV0{c(s-2c)+3w} z
K = sp.symbols("K")
expr = sp.expand((yt[5] + c * yt[4]).subs(d, S - z))
rem = sp.rem(expr, z**2 + (2 * c - S) * z - K, z)
assert sp.degree(rem, z) == 1
assert sp.simplify(rem.coeff(z, 1) + w * V0 * (c * (S - 2 * c) + 3 * w)) == 0

# 入出力方程式の恒等式とロンスキアン（P0,Q0,V0 は自由）
e, der = W, []
for k in range(8):
    der.append(e)
    e = lie(e)
sig, pi_ = c + d, c * d
iot = der[0] * der[3] - der[1] * der[2] + sig * (der[0] * der[2] - der[1] ** 2) \
    + b * der[0] ** 2 * der[2] + b * sig * der[0] ** 2 * der[1] + b * pi_ * der[0] ** 3
assert sp.expand(iot) == 0

point = {b: 1, c: 1, d: 2, P: 1, Q: 1, W: 1}
t_ = sp.symbols("t")
values = [sp.nsimplify(x.subs(point)) for x in der]
series = sum(values[k] * t_**k / sp.factorial(k) for k in range(8))
m = [series * series.diff(t_, 2) - series.diff(t_) ** 2, series**2 * series.diff(t_, 2),
     series**2 * series.diff(t_), series**3]
Wr = sp.Matrix([[m[j].diff(t_, i).subs(t_, 0) for j in range(4)] for i in range(4)]).det()
print("target-cell Wronskian at test point:", Wr)
assert Wr == -1

# ---- 酵素反応: 復元式を無作為な有理点で確かめ、数値解でも y2..y3 を確かめる ----
Sx, Cx, k1, km, k2, E0, S0 = sp.symbols("S C k1 km k2 E0 S0", positive=True)
fld = {Sx: -k1 * (E0 - Cx) * Sx + km * Cx, Cx: k1 * (E0 - Cx) * Sx - (km + k2) * Cx}
e, ye = k2 * Cx, [0]
for k in range(1, 6):
    ye.append(sp.expand(e.subs({Sx: S0, Cx: 0})))
    e = sp.expand(sum(sp.diff(e, v) * fld[v] for v in fld))
aa = k1 * k2 * E0
Aa = k1 * (S0 + E0) + k2 + km
r_ = k1 / k2
assert sp.simplify(ye[2] - aa * S0) == 0
assert sp.simplify(-ye[3] / ye[2] - Aa) == 0
assert sp.simplify(ye[4] / ye[2] - Aa**2 + aa - 2 * S0 * aa * r_) == 0
assert sp.simplify(-ye[5] / ye[2] - (Aa**3 + 8 * Aa * S0 * aa * r_ - 2 * Aa * aa - 3 * S0 * aa * r_ * k2)) == 0
for _ in range(5):
    pt = {v: sp.Rational(int(rng.integers(1, 30)), int(rng.integers(1, 9))) for v in (k1, km, k2, E0, S0)}
    y = [x.subs(pt) if x != 0 else 0 for x in ye]
    a_v = y[2] / pt[S0]
    A_v = -y[3] / y[2]
    r_v = (y[4] / y[2] - A_v**2 + a_v) / (2 * pt[S0] * a_v)
    k2_v = (A_v**3 + 8 * A_v * pt[S0] * a_v * r_v - 2 * A_v * a_v + y[5] / y[2]) / (3 * pt[S0] * a_v * r_v)
    k1_v = r_v * k2_v
    E_v = a_v / (k1_v * k2_v)
    km_v = A_v - k1_v * (pt[S0] + E_v) - k2_v
    assert (k1_v, km_v, k2_v, E_v) == (pt[k1], pt[km], pt[k2], pt[E0])

# 数値解との照合（生成物の小時刻の級数）
pv = dict(k1=1.5, km=0.4, k2=0.7, E=0.3, S=2.0)
f = lambda t, z: [-pv["k1"] * (pv["E"] - z[1]) * z[0] + pv["km"] * z[1],
                  pv["k1"] * (pv["E"] - z[1]) * z[0] - (pv["km"] + pv["k2"]) * z[1], pv["k2"] * z[1]]
tt = 0.01
sol = ivp(f, [pv["S"], 0, 0], np.array([0, tt]))[2, -1]
sub = {k1: pv["k1"], km: pv["km"], k2: pv["k2"], E0: pv["E"], S0: pv["S"]}
ser = sum(float(ye[k].subs(sub)) * tt**k / float(sp.factorial(k)) for k in range(2, 6))
assert abs(sol - ser) < 1e-9

# ---- テレグラフ: 打ち切った CME の定常分布から復元 ----
def telegraph_stationary(kon, koff, k, delta, N=80):
    n = N + 1
    M = np.zeros((2 * n, 2 * n))
    for g in (0, 1):
        for m in range(n):
            i = g * n + m
            moves = [((1 - g) * n + m, kon if g == 0 else koff)]
            if g == 1 and m < N:
                moves.append((i + 1, k))
            if m > 0:
                moves.append((i - 1, delta * m))
            for j, rate in moves:
                M[i, j] += rate
                M[i, i] -= rate
    Aeq = M.T.copy()
    Aeq[-1] = 1
    rhs = np.zeros(2 * n)
    rhs[-1] = 1
    p = np.linalg.solve(Aeq, rhs)
    return p[:n] + p[n:]


def recover(p):
    n = np.arange(len(p))
    m1 = p @ n
    m2 = p @ (n * (n - 1))
    m3 = p @ (n * (n - 1) * (n - 2))
    r1, r2, r3 = m1, m2 / m1, m3 / m2
    ks = 2 * (r3 - r2) / (2 * r2 - r1 - r3)
    rho = r2 * (ks + 1) - r1 * ks
    kon = r1 * ks / rho
    return kon, ks - kon, rho


p1 = telegraph_stationary(0.7, 1.3, 15, 1.0)
close(recover(p1), (0.7, 1.3, 15), 1e-6)
p5 = telegraph_stationary(3.5, 6.5, 75, 5.0)
close(p1, p5, 1e-9)

# ---- 出生死滅: 打ち切った CME の行列指数 ----
def bd_moments(lam, mu, n0, t, N=400):
    M = np.zeros((N + 1, N + 1))
    for x in range(N + 1):
        if x < N:
            M[x, x + 1] += lam * x
            M[x, x] -= lam * x
        if x > 0:
            M[x, x - 1] += mu * x
            M[x, x] -= mu * x
    p0 = np.zeros(N + 1)
    p0[n0] = 1
    p = expm(M.T * t) @ p0
    n = np.arange(N + 1)
    mean = p @ n
    return mean, p @ n**2 - mean**2


for lam, mu in [(1.0, 0.5), (0.4, 0.9), (0.7, 0.7)]:
    n0, t, r = 10, 1.0, lam - mu
    mean, var = bd_moments(lam, mu, n0, t)
    ph = t if r == 0 else np.exp(r * t) * (np.exp(r * t) - 1) / r
    close((mean, var), (n0 * np.exp(r * t), n0 * (lam + mu) * ph), 1e-6)

# ---- 演習の答え ----
# A3
mean, var = bd_moments(2 * np.log(2), np.log(2), 10, 1.0, N=500)
close((mean, var), (20, 60), 1e-6)
# A4
assert (2 * 2, 2 * 2 * 3) == (4, 12)
# B1, B2
k10, k12, k21, k20 = sp.symbols("k10 k12 k21 k20", positive=True)
A2 = sp.Matrix([[-(k10 + k12), k21], [k12, -(k21 + k20)]])
G2 = sp.factor((sp.Matrix([[1, 0]]) * (s * sp.eye(2) - A2).inv() * sp.Matrix([1, 0]))[0] / V)
av, dv = k21 + k20, k10 + k12
assert sp.simplify(G2 - (s + av) / V / (s**2 + (dv + av) * s + dv * av - k12 * k21)) == 0
# B3
Vm, Km, x = sp.symbols("Vm Km x", positive=True)
fm = -Vm * x / (Km + x)
m1_, m2_ = fm, fm.diff(x) * fm
assert sp.simplify(m2_ * x / m1_**2 - Km / (Km + x)) == 0
detm = sp.Matrix([[m1_.diff(Vm), m1_.diff(Km)], [m2_.diff(Vm), m2_.diff(Km)]]).det()
assert sp.simplify(detm + Vm**2 * x**3 / (Km + x) ** 5) == 0
# B5
t1, t2, t3, t4 = sp.symbols("t1:5", positive=True)
yb = [t1 * (-t2) ** j + t3 * (-t4) ** j for j in range(4)]
detb = sp.Matrix([[sp.diff(q, v) for v in (t1, t2, t3, t4)] for q in yb]).det()
assert sp.simplify(detb**2 - (t1 * t3 * (t2 - t4) ** 4) ** 2) == 0
# B4: 尺度変換は y を変えない
def enz(k1v, kmv, k2v, E, Sv, al):
    g = lambda t, z: [-k1v * (E - z[1]) * z[0] + kmv * z[1], k1v * (E - z[1]) * z[0] - (kmv + k2v) * z[1], k2v * z[1]]
    return al * ivp(g, [Sv, 0, 0], T)[2]


close(enz(1.5, 0.4, 0.7, 0.3, 2.0, 2.5), enz(0.5, 0.4, 0.7, 0.9, 6.0, 2.5 / 3))
# C1 の反例
for k in range(6):
    assert np.array([1, 0]) @ np.linalg.matrix_power(np.diag([-1, -2]), k) @ [1, 1] == (-1) ** k
    assert np.array([1, 0]) @ np.linalg.matrix_power(np.diag([-1, -3]), k) @ [1, 1] == (-1) ** k
# C2
def sir(beta, gam, kap, S0v, I0v):
    g = lambda t, z: [-beta * z[0] * z[1], beta * z[0] * z[1] - gam * z[1]]
    return kap * ivp(g, [S0v, I0v], T)[1]


close(sir(0.8, 0.3, 0.5, 1.0, 0.02), sir(0.2, 0.3, 0.125, 4.0, 0.08))
# C1 以外の C^1 反例: phi'(1/(2 pi m)) = -1/2
th = sp.symbols("th")
ph = th / 2 + th**2 * sp.sin(1 / th)
for mm in (1, 5, 50):
    assert sp.simplify(ph.diff(th).subs(th, 1 / (2 * sp.pi * mm))) == -sp.Rational(1, 2)

# 平均だけのテレグラフ(D1の既知部分): delta と kon+koff の入れ替え
def meanpath(kon, koff, k, delta):
    g = lambda t, z: [kon - (kon + koff) * z[0], k * z[0] - delta * z[1]]
    return ivp(g, [0, 0], T)[1]


close(meanpath(0.5, 1.5, 6, 0.8), meanpath(0.3, 0.5, 10, 2.0))

print("check_ch02: all assertions passed")

# ---- 本文の追加した例題 ----
for bb_ in ((2.0, 3.0, 4.0),):
    r, kap, y0 = sp.symbols("r kap y0", positive=True)
    f_ = lambda u: r * u * (1 - u / kap)
    y1_ = f_(y0)
    y2_ = sp.diff(f_(y0), y0) * y1_
    assert sp.simplify(2 * y1_ / y0 - y2_ / y1_ - r) == 0
    assert sp.simplify((y1_ / y0 - y2_ / y1_) / y0 - r / kap) == 0
ks_ = 2 * (sp.Rational(36, 5) - 6) / (12 - 4 - sp.Rational(36, 5))
assert ks_ == 3 and 6 * 4 - 4 * 3 == 12
# 尿中排泄: 2組の母数で k_e V が同じ
assert 0.3 * 20 == 1.5 * 4
# x2 の式
a1_, a2_, x1_, x2_ = sp.symbols("th1 th2 x1 x2")
fl = {x1_: -a1_ * x1_ * x2_, x2_: a1_ * x1_ * x2_ - a2_ * x2_}
L_ = lambda u: sum(sp.diff(u, v) * fl[v] for v in fl)
Y1 = L_(x2_)
assert sp.expand(L_(Y1) - ((a1_ * x1_ - a2_) * Y1 - a1_**2 * x1_ * x2_**2)) == 0
print("check_ch02 (additions): passed")

# ---- 追加2: 末梢排泄、約分、ロジスティックの階数 ----
k12_, k21_, k20_, ss, a0, kk, bb = sp.symbols("k12 k21 k20 s a k b", positive=True)
Ap = sp.Matrix([[-k12_, k21_], [k12_, -(k21_ + k20_)]])
Gp = (sp.Matrix([[1, 0]]) * (ss * sp.eye(2) - Ap).inv() * sp.Matrix([1, 0]))[0]
assert sp.simplify(Gp - (ss + k21_ + k20_) / (ss**2 + (k12_ + k21_ + k20_) * ss + k12_ * k20_)) == 0
Ac = sp.Matrix([[-(a0 + kk), 0], [kk, -bb]])
Gc = (sp.Matrix([[1, 0]]) * (ss * sp.eye(2) - Ac).inv() * sp.Matrix([1, 0]))[0]
assert sp.simplify(Gc - 1 / (ss + a0 + kk)) == 0
r_, kap_, y0_ = sp.symbols("r kap y0", positive=True)
Y1 = r_ * y0_ * (1 - y0_ / kap_)
Y2 = r_ * (1 - 2 * y0_ / kap_) * Y1
detl = sp.Matrix([[Y1.diff(r_), Y1.diff(kap_)], [Y2.diff(r_), Y2.diff(kap_)]]).det()
assert sp.simplify(detl - y0_**2 * Y1 * r_ / kap_**2) == 0
# 重みの条件: (a_T,a_I,b_beta,b_delta,b_p,b_c) の解は1次元
aT, aI, bbe, bde, bpp, bcc = sp.symbols("aT aI bb bd bp bc")
sol = sp.solve([bbe, aI - bbe - aT, bde, bpp + aI, bcc], [bbe, bde, bpp, bcc, aI], dict=True)
assert sol == [{bbe: 0, bde: 0, bpp: -aT, bcc: 0, aI: aT}]
print("check_ch02 (additions 2): passed")

# ---- 追加3: 定理の y5+c y4 の具体式 ----
P, Q, W, b, c, d, w, z, V0, S, K = sp.symbols("P Q W b c d w z V0 S K")
fl3 = {P: -b * P * W, Q: b * P * W - d * Q, W: Q - c * W}
e, yt = W, []
for k in range(6):
    yt.append(sp.expand(e.subs({Q: 0, P: w / b, W: V0}).subs(b, z / V0)))
    e = sum(sp.diff(e, v) * fl3[v] for v in fl3)
rem = sp.rem(sp.expand((yt[5] + c * yt[4]).subs(d, S - z)), z**2 + (2 * c - S) * z - K, z)
claim = -w * V0 * (c**3 + c**2 * S + c * S**2 + S**3 + 2 * c * w + 2 * S * w + (4 * c + 2 * S) * K) \
    - w * V0 * (c * (S - 2 * c) + 3 * w) * z
assert sp.expand(rem - claim) == 0

# ---- 演習 A2 の復元式 ----
th1, th2, xx = sp.symbols("th1 th2 x0", positive=True)
u = sp.symbols("u")
f2 = -th1 * u - th2 * u**2
z1 = f2.subs(u, xx)
z2_ = f2.diff(u).subs(u, xx) * z1
al1, al2 = -z1 / xx, -z2_ / z1
assert sp.simplify((al2 - al1) / xx - th2) == 0
assert sp.simplify(2 * al1 - al2 - th1) == 0

# ---- 例題の数値（付表の e^{1/2}=1.6487 を使う） ----
eh = 1.6487
assert round(10 * eh, 2) == 16.49
ph_ = 2 * eh * (eh - 1)
assert round(ph_, 3) == 2.139
assert round(10 * 1.5 * ph_, 1) == 32.1 and round(10 * 3.5 * ph_, 1) == 74.9

# ---- 演習 B6: 倍率 alpha の変換は alpha V を変えない ----
def scaled_obs(beta, delta, c, P0, Q0, V0v, al):
    g = lambda t, q: [-beta * q[0] * q[2], beta * q[0] * q[2] - delta * q[1], q[1] - c * q[2]]
    return al * ivp(g, [P0, Q0, V0v], T)[2]


close(scaled_obs(0.5, 3.0, 1.0, 4.0, 1.0, 1.0, 2.0), scaled_obs(1.5, 3.0, 1.0, 4 / 3, 1 / 3, 1 / 3, 6.0))
close(scaled_obs(0.5, 3.0, 1.0, 4.0, 1.0, 1.0, 2.0), scaled_obs(1.5, 1.0, 3.0, 4 / 3, 1.0, 1 / 3, 6.0))

# ---- 演習 C3: 生成作用素から作ったモーメントの t=0 の導関数と復元式 ----
g_, n_, kon, koff, kk_, dl = sp.symbols("g n kon koff k delta")


def Lgen(f):
    # g は 0/1 なので g^2=g に落とす
    out = kon * (1 - g_) * (f.subs(g_, 1) - f.subs(g_, 0)) + koff * g_ * (f.subs(g_, 0) - f.subs(g_, 1)) \
        + kk_ * g_ * (f.subs(n_, n_ + 1) - f) + dl * n_ * (f.subs(n_, n_ - 1) - f)
    poly = sp.Poly(sp.expand(out), g_, n_)
    return sum(cf * g_**min(i, 1) * n_**j for (i, j), cf in poly.terms())


def derivs(f, order):
    res = []
    for _ in range(order + 1):
        res.append(sp.expand(f.subs({g_: 0, n_: 0})))
        f = sp.expand(Lgen(f))
    return res


mm, m2 = derivs(n_, 4), derivs(n_**2, 4)
tt_ = sp.symbols("t")
ms = sum(v * tt_**i / sp.factorial(i) for i, v in enumerate(mm))
Ws = sum(v * tt_**i / sp.factorial(i) for i, v in enumerate(m2)) - ms**2 - ms
dm = [sp.expand(ms.diff(tt_, i).subs(tt_, 0)) for i in range(5)]
dW = [sp.expand(Ws.diff(tt_, i).subs(tt_, 0)) for i in range(5)]
sv = kon + koff
assert dm[2] == kk_ * kon and sp.expand(dm[3] + kk_ * kon * (sv + dl)) == 0
assert dW[0] == 0 and dW[1] == 0 and dW[2] == 0
assert dW[3] == 2 * kk_**2 * kon
assert sp.expand(dW[4] + 2 * kk_**2 * kon * (2 * sv + 3 * dl + 2 * kon)) == 0
kr = sp.cancel(dW[3] / (2 * dm[2]))
konr = sp.cancel(dm[2] / kr)
tot = sp.cancel(-dm[3] / dm[2])
dr = sp.cancel(-dW[4] / dW[3] - 2 * tot - 2 * konr)
assert (kr, konr) == (kk_, kon) and sp.simplify(dr - dl) == 0 and sp.simplify(tot - dr - konr - koff) == 0
# C3(1): 平均を変えない族
close(meanpath(0.5, 1.5, 6, 0.8), meanpath(1.0, 1.0, 3, 0.8))
print("check_ch02 (additions 3): passed")
