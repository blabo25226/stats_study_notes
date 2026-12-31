"""MB1 第9章の本文と解答の数値・恒等式・反例の検算（乱数なし）。不一致なら非0で終わる。

本文の式を写すだけにせず、固有値の数値計算、ポアンカレ写像、常微分方程式の直接の数値解、総当たりで突き合わせる。
"""
import math

import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.optimize import brentq

n_ok = 0


def ok(cond, msg):
    global n_ok
    assert cond, msg
    n_ok += 1


def close(x, y, tol, msg):
    ok(abs(x - y) <= tol, f"{msg}: {x} != {y}")


F = lambda v: v - v ** 3 / 3


def rhs(a, b, eps, I):
    return lambda t, y: [F(y[0]) - y[1] + I, eps * (y[0] + a - b * y[1])]


def sol(a, b, eps, I, y0, T, **kw):
    return solve_ivp(rhs(a, b, eps, I), (0, T), y0, rtol=1e-10, atol=1e-12, dense_output=True, **kw)


def eqs(a, b, I):
    """静止点の v を、多項式の根としてすべて求める。"""
    r = np.roots([b / 3, 0, 1 - b, a - b * I]) if b else np.array([-a + 0j])
    return sorted(z.real for z in r if abs(z.imag) < 1e-9)


def jac_eig(a, b, eps, I, v, w, d=1e-6):
    f = rhs(a, b, eps, I)
    J = np.zeros((2, 2))
    for j, e in enumerate(np.eye(2) * d):
        J[:, j] = (np.array(f(0, np.array([v, w]) + e)) - np.array(f(0, np.array([v, w]) - e))) / (2 * d)
    return np.linalg.eigvals(J)


# ---- 定理9.1：V の微分の評価を格子の総当たりで ----
for a, b, I, eps in [(0.7, 0.8, 0, 0.08), (1.3, 0.2, -2, 3.0), (0, 2.5, 1, 0.5)]:
    g = np.linspace(-15, 15, 301)
    v, w = np.meshgrid(g, g)
    V = (eps * v ** 2 + w ** 2) / 2
    Vd = eps * v * (F(v) - w + I) + w * eps * (v + a - b * w)
    M, k = 3 + I ** 2 / 2 + a ** 2 / (2 * b), min(1 / eps, b)
    ok(np.all(Vd <= eps * (M - k * V) + 1e-9), "Vdot bound")
M = 3 + 0.49 / 1.6
close(M, 3.31, 0.01, "M")
ok(M / 0.8 < 4.14 < M / 0.8 + 0.01, "c>4.14")

# ---- 反例9.2（b=-1）：辺の向きと実際の解 ----
for w in np.linspace(10, 1000, 200):
    for v, sg in ((w / 2, -1), (-w / 2, 1)):
        dv, dw = rhs(0, -1, 0.1, 0)(0, [v, w])
        ok(sg * (dv + sg * dw / 2) > 0 and dw > 0, "edge")
    for v in np.linspace(-w / 2, w / 2, 11):
        ok(rhs(0, -1, 0.1, 0)(0, [v, w])[1] >= 0.1 * w / 2 - 1e-12, "dw")
s = sol(0, -1, 0.1, 0, [0, 10], 40)
ok(s.y[1, -1] >= 10 * math.exp(2), "b=-1 growth")

# ---- 命題9.3：根の数（総当たり） ----
for b in (0, 0.3, 1.0):
    for a in np.linspace(-3, 3, 25):
        for I in np.linspace(-3, 3, 13):
            g = np.linspace(-20, 20, 4000)  # 偶数個の格子で v=0 を避ける
            ok(np.count_nonzero(np.diff(np.sign(g + a - b * (F(g) + I)))) == 1, "unique (sign changes)")
for b in (1.5, 2.0, 4.0):
    vb = math.sqrt(1 - 1 / b)
    kb = 2 / 3 * (b - 1) * vb
    for x in (-1.5 * kb, -0.9 * kb, 0.0, 0.9 * kb, 1.5 * kb):
        ok(len(eqs(x, b, 0)) == (3 if abs(x) < kb else 1), "count b>1")
for x, y in zip(eqs(0, 2, 0), [-math.sqrt(1.5), 0, math.sqrt(1.5)]):
    close(x, y, 1e-9, "b=2 roots")

# ---- 定理9.4, 9.5：固有値と分岐点 ----
a, b, eps = 0.7, 0.8, 0.08
vH = math.sqrt(1 - eps * b)
Im = a / b - (vH / b - vH + vH ** 3 / 3)
Ip = 2 * a / b - Im
close(Im, 0.331, 5e-4, "I-")
close(Ip, 1.419, 5e-4, "I+")
for I, sign in [(Im - 0.01, -1), (Im + 0.01, 1), (Ip - 0.01, 1), (Ip + 0.01, -1)]:
    v = eqs(a, b, I)[0]
    ok(sign * max(jac_eig(a, b, eps, I, v, (v + a) / b).real) > 0, "stability switch")
for I, v0, ev in [(0.0, -1.199, -0.251 + 0.212j), (0.5, -0.805, 0.144 + 0.192j)]:
    v = eqs(a, b, I)[0]
    close(v, v0, 1e-3, "v*")
    z = max(jac_eig(a, b, eps, I, v, (v + a) / b), key=lambda z: z.imag)
    ok(abs(z - ev) < 1.5e-3, f"eig {z}")
aL = -(1 - 2 * b + eps * b * b) / (8 * (1 - eps * b * b))
close(aL, 0.072, 5e-4, "a_L")


def aL_poincare(a, b, eps, sign_v):
    """分岐点で標準形の座標 (x, Y) を作り、1周の半径の変化 2 pi a r^3 / omega から a を測る。"""
    v = sign_v * math.sqrt(1 - eps * b)
    w = (v + a) / b
    I = w - F(v)
    om = math.sqrt(eps * (1 - eps * b * b))

    def f(t, z):
        x, Y = z
        dv, dw = rhs(a, b, eps, I)(t, [v + x, w + om * Y + eps * b * x])
        return [dv, (dw - eps * b * dv) / om]

    out = []
    for r0 in (0.02, 0.01):
        ev = lambda t, z: z[1]
        ev.direction = 1
        s = solve_ivp(f, (0, 3 * 2 * math.pi / om), [r0, 0], rtol=1e-12, atol=1e-14, events=ev, dense_output=True)
        t1 = [t for t in s.t_events[0] if t > math.pi / om][0]
        r1 = s.sol(t1)[0]
        out.append((1 / r0 ** 2 - 1 / r1 ** 2) * om / (4 * math.pi))
    return (4 * out[1] - out[0]) / 3


for aa, bb, ee in [(0.7, 0.8, 0.08), (0.5, 0.5, 0.72), (0.0, 0.3, 0.5)]:
    for sg in (-1, 1):
        exact = -(1 - 2 * bb + ee * bb * bb) / (8 * (1 - ee * bb * bb))
        num = aL_poincare(aa, bb, ee, sg)
        ok(abs(num - exact) < 2e-3 * max(1, abs(exact)) + 3e-4, f"poincare a_L {num} {exact}")

# 亜臨界側の共存（I=0.325）
v = eqs(a, b, 0.325)[0]
close(v, -0.973, 5e-4, "v* 0.325")
ok(max(jac_eig(a, b, eps, 0.325, v, (v + a) / b).real) < 0, "stable at .325")
s = sol(a, b, eps, 0.325, [1.5, 0], 1500)
y = s.sol(np.linspace(1000, 1500, 50001))[0]
close(y.max() - y.min(), 3.71, 0.01, "big cycle")

# ---- 冒頭の例、静止点、速い部分系 ----
vs = eqs(a, b, 0)[0]
ws = F(vs)
close(vs, -1.199, 1e-3, "v*")
close(ws, -0.624, 1e-3, "w*")
peaks = {s0: sol(a, b, eps, 0, [vs + s0, ws], 100).sol(np.linspace(0, 100, 100001))[0].max() for s0 in (0.5, 0.6, 1.0)}
ok(peaks[0.5] < -0.6, "s=.5 returns")
close(peaks[0.6], 1.7, 0.05, "s=.6 fires")
ok(peaks[1.0] > 1.5, "M(1)>1.5")
vm = (-vs - math.sqrt(12 - 3 * vs ** 2)) / 2
vp = (-vs + math.sqrt(12 - 3 * vs ** 2)) / 2
for x in (vm, vp):
    close(F(x), F(vs), 1e-12, "roots")
close(vm, -0.786, 5e-4, "vm")
close(vp, 1.986, 5e-4, "vp")
close(vm - vs, 0.413, 5e-4, "s0")
for z0, lim in [(vm - 1e-3, vs), (vm + 1e-3, vp), (vs - 1, vs), (vp + 1, vp)]:
    z = solve_ivp(lambda t, z: [F(z[0]) - ws], (0, 60), [z0], rtol=1e-10).y[0, -1]
    close(z, lim, 1e-5, "layer limit")

# ---- 定理9.9 の具体例 ----
h = lambda v: v + a - b * F(v)
T1 = quad(lambda v: (v * v - 1) / h(v), 1, vp)[0]
close(T1, 0.578, 5e-4, "T1")
hp = lambda w: brentq(lambda v: F(v) - w, 1, 4)
w0 = solve_ivp(lambda T, w: [hp(w[0]) + a - b * w[0]], (0, 0.6 * T1), [ws], rtol=1e-11, atol=1e-13, dense_output=True)
for e, ratio in [(0.02, 2.75), (0.01, 2.80), (0.005, 2.83), (0.0025, 2.84)]:
    s = sol(a, b, e, 0, [vs + 1.0, ws], 0.6 * T1 / e)
    t = np.linspace(0, 0.6 * T1 / e, 4001)
    close(np.max(np.abs(s.sol(t)[1] - w0.sol(e * t)[0])) / e, ratio, 0.01, "tikhonov ratio")

# ---- 命題9.12（右の枝を下る時間）と周期 ----
d = 0.5
Td = quad(lambda v: v - 1 / v, 1 + d, 2)[0]
errs = []
for e in (0.01, 0.0025):
    ev = lambda t, y: y[1] - F(1 + d)
    ev.terminal = True
    s = sol(0, 0, e, 0, [2.0, -2 / 3], 3 / e, events=ev)
    errs.append(abs(e * s.t_events[0][0] - Td))
ok(errs[1] < errs[0] / 2 and errs[1] < 0.02, f"t_delta {errs}")
close(quad(lambda v: v - 1 / v, 1, 2)[0], 1.5 - math.log(2), 1e-12, "integral")


def period(a, b, eps, I, n=8):
    ev = lambda t, y: y[0]
    ev.direction = 1
    s = sol(a, b, eps, I, [2.0, I - 2 / 3], n / eps, events=ev)
    t = s.t_events[0]
    return t[-1] - t[-2]


for e, P in [(0.1, 28.69), (0.05, 48.58), (0.02, 103.56), (0.01, 190.78)]:
    close(period(0, 0, e, 0), P, 0.006, "P (solve_ivp)")

# 一般の母数
h2 = lambda v: v + 0.7 - 0.8 * (F(v) + 0.875)
K = quad(lambda v: (v * v - 1) / h2(v), 1, 2)[0] + quad(lambda v: (v * v - 1) / (-h2(v)), -2, -1)[0]
close(K, 1.806, 5e-4, "K")
for e, x in [(0.02, 2.260), (0.01, 2.097), (0.005, 1.992), (0.001, 1.872)]:
    close(e * period(0.7, 0.8, e, 0.875), x, 1.5e-3, "eps P general")
close(1 - K / (0.01 * period(0.7, 0.8, 0.01, 0.875)), 0.14, 0.005, "14%")

# ---- 命題9.13（SNIC） ----
for mu in (0.01, 0.3, 2.0):
    Q = quad(lambda t: 1 / (mu + 1 - math.cos(t)), 0, 2 * math.pi, points=[0.1, 2 * math.pi - 0.1], limit=200)[0]
    close(Q, 2 * math.pi / math.sqrt(mu * (mu + 2)), 1e-8, "snic")

# ---- 演習 ----
# A1
close(eqs(21 / 16, 0.5, 0)[0], -1.5, 1e-10, "A1 v*")
close(F(-1.5), -3 / 8, 1e-12, "A1 w*")
vmA = (1.5 - math.sqrt(12 - 27 / 4)) / 2
close(F(vmA), F(-1.5), 1e-12, "A1 vm")
close(vmA, -0.396, 5e-4, "A1 vm num")
close(vmA + 1.5, 1.10, 5e-3, "A1 s0")
ok(max(jac_eig(21 / 16, 0.5, 0.1, 0, -1.5, -3 / 8).real) < 0, "A1 stable")
# A2
for I, v in [(1 - (8 / 5 - 4 / 5 + 64 / 375), -0.8), (1 + (8 / 5 - 4 / 5 + 64 / 375), 0.8)]:
    close(eqs(0.5, 0.5, I)[0], v, 1e-9, "A2 v")
    z = jac_eig(0.5, 0.5, 18 / 25, I, v, (v + 0.5) / 0.5)
    ok(np.max(np.abs(z.real)) < 1e-8, "A2 pure imag")
    close(2 * math.pi / abs(z[0].imag), 8.18, 5e-3, "A2 period")
close(1 - (8 / 5 - 4 / 5 + 64 / 375), 0.029, 5e-4, "A2 I-")
close(-(0.18) / (8 * 0.82), -0.027, 5e-4, "A2 aL")
# A3
close((3 - 2 * 0.693) / 0.01, 161.4, 1e-9, "A3 P0")
close(quad(lambda v: v - 1 / v, 1.5, 2)[0] / 0.01, 58.7, 0.05, "A3 segment")
# A4
for y0 in ([3, 0], [-1, 5], [0.1, -0.1]):
    ok(np.linalg.norm(sol(0, 0.5, 4, 0, y0, 200).y[:, -1]) < 1e-3, "A4")
# B2
s0f = lambda v: (-3 * v - math.sqrt(12 - 3 * v * v)) / 2
ok(np.all(np.diff([s0f(v) for v in np.linspace(-2, -1, 101)]) < 0), "B2 decreasing")
close(s0f(-2), 3, 1e-12, "B2 -2")
close(s0f(-1), 0, 1e-12, "B2 -1")
close((-2 + 0.7) / 0.8 - F(-2), -2.292, 5e-4, "B2 Imin")
close((-1 + 0.7) / 0.8 - F(-1), 0.292, 5e-4, "B2 Imax")
# B3：小さい eps で切り替えの境目を確かめる
Ic = -2 / 3 - F(-37 / 30)
close(Ic, -0.0587, 5e-5, "B3")
for I1, fire in [(Ic - 0.02, True), (Ic + 0.02, False)]:
    v1 = eqs(0.7, 0.8, I1)[0]
    M1 = sol(0.7, 0.8, 1e-3, 0, [v1, (v1 + 0.7) / 0.8], 100).y[0].max()
    ok((M1 > 1) == fire, f"B3 rebound {I1} {M1}")
# B4
for aa in (0.0, 0.5, -0.8, 0.999):
    k = quad(lambda v: (v * v - 1) / (v + aa), 1, 2)[0] + quad(lambda v: (v * v - 1) / (-(v + aa)), -2, -1)[0]
    close(k, 3 - (1 - aa * aa) * math.log((4 - aa * aa) / (1 - aa * aa)), 1e-7, "B4")
close(3 - 0.75 * math.log(5), 1.79, 5e-3, "B4 half")
# C1
ok(len(eqs(0, 0.5, 0)) == 1, "C1 unique")
for e, cyc in [(1.0, True), (1.8, True), (2.5, False)]:
    y = sol(0, 0.5, e, 0, [0.5, 0], 600).y[0, -200:]
    ok((np.ptp(y) > 0.1) == cyc, f"C1 {e}")
# C2
for e in (0.05, 0.5, 2.0, 10.0):
    s = sol(0, 0, e, 0, [2, 0], 40 / e + 100)
    T = s.t[-1]
    y = s.sol(np.linspace(T - 20 / e - 40, T, 400001))[0]
    ok(y.max() > math.sqrt(3), "C2 max")
    close(y.max(), -y.min(), 1e-5, "C2 sym")

# ---- 定理9.5(a)の b=1, I=a：固有値は 0 と 1-eps ----
for e in (0.1, 0.5, 0.9):
    ev = np.sort(np.linalg.eigvals([[1, -1], [e, -e]]).real)
    close(ev[0], 0, 1e-12, "b=1 zero eig")
    close(ev[1], 1 - e, 1e-12, "b=1 unstable eig")
# 図での読み方：傾きの大小であって急さではない例
ok(1 / 0.8 > 1 - 4 and abs(1 / 0.8) < abs(1 - 4) and 1 - 0.8 + 0.8 * 4 > 0, "slope example")
# SNIC の平衡点の個数（cos th = 1 + mu）
th = np.linspace(0, 2 * math.pi, 200001)[:-1] + 1e-3
for mu, k in [(-0.5, 2), (-1.9, 2), (-3.0, 0)]:
    g = mu + 1 - np.cos(th)
    ok(np.sum(np.sign(g) != np.sign(np.roll(g, -1))) == k, f"SNIC count {mu}")
# 演習9.10(4)：ずらした恒等式と a != 0 の周期解の v の範囲
for aa in (0.3, -0.5, 0.9):
    rm, rp = (aa - math.sqrt(12 - 3 * aa * aa)) / 2, (aa + math.sqrt(12 - 3 * aa * aa)) / 2
    for v0 in np.linspace(-3, 3, 13):
        close((v0 + aa) * (F(v0) - F(-aa)), (v0 + aa) ** 2 * (3 - aa * aa + aa * v0 - v0 * v0) / 3, 1e-10, "C2 identity")
    for e in (0.1, 2.0):
        s = sol(aa, 0, e, 0, [2, 0], 40 / e + 200)
        T = s.t[-1]
        y = s.sol(np.linspace(T - 20 / e - 60, T, 400001))[0]
        ok(y.max() > rp or y.min() < rm, "C2 leaves interval")
        ok(np.ptp(y) > (math.sqrt(12 - 3 * aa * aa) - 3 * abs(aa)) / 2, "C2 amplitude")
# 演習9.11の見積もり：sigma=0.1 では発火は数千の時間に1回（オイラー・丸山法、刻み0.05）
rng = np.random.default_rng(1)
vv, ww = np.full(100, vs), np.full(100, ws)
armed = np.ones(100, dtype=bool)
count = 0
for _ in range(60000):
    vv, ww = (vv + (F(vv) - ww) * 0.05 + 0.1 * math.sqrt(0.05) * rng.standard_normal(100),
              ww + eps * (vv + a - b * ww) * 0.05)
    armed |= vv < -0.5
    fire = armed & (vv > 1)
    count += int(fire.sum())
    armed &= ~fire
ok(1000 < 100 * 3000 / max(count, 1) < 20000, f"D1 rate {count}")
print(f"D1: sigma=0.1 spikes {count}")

print(f"check_ch09: {n_ok} checks passed")

# ---- カナールの展開の第2項（形式計算の確かめ） ----
import sympy as sp

v_, e_ = sp.symbols("v e")
g1 = 1 / (1 + v_)
ok(sp.simplify((v_ - 1) + (1 - v_ ** 2) * g1) == 0, "g1")
close(float(-(sp.diff(g1, v_) * g1).subs(v_, 1)), 1 / 8, 1e-15, "a1")
print(f"check_ch09: {n_ok} checks passed (with canard expansion)")
