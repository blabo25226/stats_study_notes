"""第10章の式と数値の検算。本文の式を、別の方法（常微分方程式の直接の数値解、数値積分、差分）で確かめる。
不一致なら assert で非0終了する。乱数を使う箇所はシードを固定し、恒等式の確認にだけ使う。
"""
import numpy as np
from scipy.integrate import solve_ivp

rng = np.random.default_rng(20261226)
T = 1.0


def ode(f, y0, t1=T, **kw):
    s = solve_ivp(f, (0, t1), np.atleast_1d(y0), rtol=1e-11, atol=1e-12, dense_output=True, **kw)
    assert s.success
    return s


# 滑らかな道とその微分
w = lambda t: np.sin(3 * t) + 0.5 * t ** 2
dw = lambda t: 3 * np.cos(3 * t) + t
ts = np.linspace(0, T, 201)

# 例題10.1: b=-x, sigma=sqrt(1+x^2)。alpha の方程式の解と、もとの常微分方程式の直接の解
x0 = 0.7
direct = ode(lambda t, x: -x + np.sqrt(1 + x * x) * dw(t), x0)
al = ode(lambda t, a: -np.tanh(a + w(t)), np.arcsinh(x0))
assert np.max(np.abs(direct.sol(ts)[0] - np.sinh(al.sol(ts)[0] + w(ts)))) < 1e-8

# 補題10.1(a): du/dy = exp(int_0^w sigma'(u)) を差分で
for y in (-1.3, 0.2, 2.0):
    for ww in (-1.0, 0.8):
        u = lambda yy: ode(lambda s, v: ww * np.sqrt(1 + v * v), yy, 1.0).y[0, -1]
        num = (u(y + 1e-5) - u(y - 1e-5)) / 2e-5
        sol = ode(lambda s, v: ww * np.sqrt(1 + v * v), y, 1.0).sol
        s = np.linspace(0, 1, 4001)
        v = sol(s)[0]
        g = v / np.sqrt(1 + v * v)
        integ = ww * np.sum((g[1:] + g[:-1]) / 2) * (s[1] - s[0])
        assert abs(num - np.exp(integ)) < 1e-4

# 例題10.2・演習10.1: sigma=±x
for sign, r in ((1, 0.4), (-1, -0.3)):
    d = ode(lambda t, x: r * x + sign * x * dw(t), 1.5)
    assert np.max(np.abs(d.sol(ts)[0] - 1.5 * np.exp(r * ts + sign * w(ts)))) < 1e-7

# 演習10.2: sigma=sin(pi x)/pi の流れ
xa = 0.3
d = ode(lambda t, x: np.sin(np.pi * x) / np.pi * dw(t), xa)
ex = 2 / np.pi * np.arctan(np.tan(np.pi * xa / 2) * np.exp(w(ts)))
assert np.max(np.abs(d.sol(ts)[0] - ex)) < 1e-8

# 演習10.3(2): Lipschitz 定数 cosh(|arsinh x|+R)
for _ in range(2000):
    R, x = rng.uniform(0.1, 3), rng.uniform(-3, 3)
    a, b = rng.uniform(-R, R, 2)
    lhs = abs(np.sinh(np.arcsinh(x) + a) - np.sinh(np.arcsinh(x) + b))
    assert lhs <= np.cosh(abs(np.arcsinh(x)) + R) * abs(a - b) + 1e-12

# 反例10.4: x/(1-x w) が x^2 の方程式を満たす（道が 1/x に届かない範囲）
d = ode(lambda t, x: x * x * dw(t) * 0.2, 0.5)
assert np.max(np.abs(d.sol(ts)[0] - 0.5 / (1 - 0.5 * 0.2 * w(ts)))) < 1e-8


# 10.6 節: 長方形の1周で x3 が r^2 増える
def sig1(x):
    return np.array([1.0, 0.0, -x[1] / 2])


def sig2(x):
    return np.array([0.0, 1.0, x[0] / 2])


r = 0.37
z = np.array([0.4, -1.1, 0.2])
z0 = z.copy()
for f, sgn in ((sig1, 1), (sig2, 1), (sig1, -1), (sig2, -1)):
    z = ode(lambda t, x: sgn * f(x), z, r).y[:, -1]
assert np.allclose(z - z0, [0, 0, r * r], atol=1e-9)

# 定理10.18・演習10.5: 円の面積 (eps^2/2)(theta - sin theta) を常微分方程式で
for eps, c, al_ in ((0.2, 1.5, 2.0), (0.1, -2.0, 1.0), (0.3, 0.7, 2.5)):
    om = c * eps ** (-al_)
    q = lambda t: eps * np.array([np.cos(om * t) - 1, np.sin(om * t)])
    dq = lambda t: eps * om * np.array([-np.sin(om * t), np.cos(om * t)])
    A = ode(lambda t, a: [0.5 * (q(t)[0] * dq(t)[1] - q(t)[1] * dq(t)[0])], 0.0).y[0, -1]
    assert abs(A - eps ** 2 / 2 * (om - np.sin(om))) < 1e-7

# 定理10.18 第1段: 分点で折れ線の面積と左端点の和が一致。第2段: 面積の分解
n = 32
W = np.vstack([np.zeros(2), np.cumsum(rng.standard_normal((n, 2)) / np.sqrt(n), axis=0)])
cross = lambda a, b: a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]
mid = 0.5 * np.sum(cross((W[1:] + W[:-1]) / 2, np.diff(W, axis=0)))
left = 0.5 * np.sum(cross(W[:-1], np.diff(W, axis=0)))
assert abs(mid - left) < 1e-12
# E(N^n-A)^2 = T*delta/4 の積分部分: sum_k int 2(s-t_k) ds = T*delta
delta = T / n
assert abs(sum(delta ** 2 for _ in range(n)) - T * delta) < 1e-12

# 定理10.19: 二重井戸のエネルギーの条件と、3次多項式の制御が目標に届くこと
U = lambda x: (x * x - 1) ** 2 / 4
dU = lambda x: x ** 3 - x
xs = np.linspace(-20, 20, 400001)
assert np.all(np.abs(dU(xs)) <= 3 * (1 + U(xs)))
gam, kap, t1 = 0.8, 1.3, 1.7
x_0, v0, x1, v1 = -1.0, 0.5, 1.2, -0.3
M = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [1, t1, t1 ** 2, t1 ** 3], [0, 1, 2 * t1, 3 * t1 ** 2]])
co = np.linalg.solve(M, [x_0, v0, x1, v1])
p = lambda s: np.polyval(co[::-1], s)
dp = lambda s: np.polyval(np.polyder(co[::-1]), s)
ddp = lambda s: np.polyval(np.polyder(co[::-1], 2), s)
hdot = lambda s: (ddp(s) + gam * dp(s) + dU(p(s))) / kap
end = ode(lambda s, z: [z[1], -dU(z[0]) - gam * z[1] + kap * hdot(s)], [x_0, v0], t1).y[:, -1]
assert np.allclose(end, [x1, v1], atol=1e-8)

# 例題10.4: 費用 6/kappa^2。離散化した2次計画を別に解いて比較
N = 400
h = 1.0 / N
# x'' = kappa*hdot を区間一定として、x(1)=1, x'(1)=0 の最小ノルム解
sm = (np.arange(N) + 0.5) * h
C = np.vstack([(1 - sm) * h, np.ones(N) * h])
acc = C.T @ np.linalg.solve(C @ C.T, [1.0, 0.0])
cost = 0.5 * np.sum((acc / kap) ** 2) * h
assert abs(cost - 6 / kap ** 2) < 1e-3

# 演習10.6(4): 伊藤型のドリフトを使うと長さが e^{-t/2}
J = np.array([[0, -1], [1, 0]])
end = ode(lambda t, y: -y / 2 + J @ y * dw(t), [1.0, 0.0]).y[:, -1]
assert abs(np.linalg.norm(end) - np.exp(-T / 2)) < 1e-8

# 反例10.6: 三角形の山
for nn in (4, 40, 400):
    tt = np.linspace(0, 1, 100001)
    bump = np.maximum(0, 1 - np.abs(tt - 1 / nn) * nn)
    assert abs(np.max(np.exp(bump)) - np.e) < 1e-3 and bump[tt > 2 / nn].max(initial=0) < 1e-12

print("check_ch10: all assertions passed")
