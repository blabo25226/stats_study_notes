"""第3章の数値、有限の反例、恒等式の検算。不一致なら非0で終わる。"""
import math

import numpy as np

rng = np.random.default_rng(303)


def close(a, b, tol=1e-6):
    assert abs(a - b) <= tol * max(1.0, abs(b)), (a, b)


def Phi(z):
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


nodes, weights = np.polynomial.hermite_e.hermegauss(120)
weights = weights / weights.sum()


def gauss(f, m, v):
    return float(np.sum(weights * f(m + math.sqrt(v) * nodes)))


# 1. OU の半群：合成、f=x, x^2（演習 A1）、f=cos の後退方程式
th, sg = 0.7, 1.3


def v(t):
    return sg ** 2 * (1 - math.exp(-2 * th * t)) / (2 * th)


s, t, x = 0.4, 0.9, 1.7
for f in (lambda y: y, lambda y: y * y, np.cos):
    inner = lambda y: np.array([gauss(f, yy * math.exp(-th * t), v(t)) for yy in y])
    close(gauss(inner, x * math.exp(-th * s), v(s)), gauss(f, x * math.exp(-th * (s + t)), v(s + t)), 1e-9)
close(gauss(lambda y: y * y, x * math.exp(-th * t), v(t)), x * x * math.exp(-2 * th * t) + v(t), 1e-10)
h = 1e-5
for f2, lim in ((lambda u: x * math.exp(-th * u), -th * x),
                (lambda u: x * x * math.exp(-2 * th * u) + v(u), -2 * th * x * x + sg ** 2)):
    close((f2(h) - f2(0)) / h, lim, 1e-4)


def u(t, x):
    return math.exp(-v(t) / 2) * math.cos(x * math.exp(-th * t))


close(u(t, x), gauss(np.cos, x * math.exp(-th * t), v(t)), 1e-10)
ut = (u(t + h, x) - u(t - h, x)) / (2 * h)
ux = (u(t, x + h) - u(t, x - h)) / (2 * h)
uxx = (u(t, x + 1e-4) - 2 * u(t, x) + u(t, x - 1e-4)) / 1e-8
close(ut, -th * x * ux + sg ** 2 / 2 * uxx, 1e-5)

# 2. リアプノフの評価（定理の V=1/(1+|x|^2) と CIR の V=1/(1+x)）
for d in (1, 2, 3):
    B, S = rng.normal(size=(d, d)), rng.normal(size=(d, d))
    K1 = max(np.linalg.norm(B, 2), np.linalg.norm(S), 2.0)
    for _ in range(2000):
        y = rng.normal(size=d) * 10 ** rng.uniform(-2, 3)
        r2 = y @ y
        b = B @ y
        sig = S * math.sqrt(1 + r2) / math.sqrt(1 + d)
        a = sig @ sig.T
        # 解析式と、V の微分からの直接計算の一致
        grad = -2 * y / (1 + r2) ** 2
        hess = -2 * np.eye(d) / (1 + r2) ** 2 + 8 * np.outer(y, y) / (1 + r2) ** 3
        LV = b @ grad + 0.5 * np.sum(a * hess)
        formula = -(2 * y @ b + np.trace(a)) / (1 + r2) ** 2 + 4 * y @ a @ y / (1 + r2) ** 3
        close(LV, formula, 1e-9)
        assert abs(LV) <= (4 * K1 + 10 * K1 ** 2) / (1 + r2) * (1 + 1e-9)
kap, c, nu = 0.8, 0.3, 1.5
for y in np.concatenate([np.linspace(0, 5, 501), np.logspace(1, 6, 50)]):
    LV = -kap * (c - y) / (1 + y) ** 2 + nu ** 2 * y / (1 + y) ** 3
    assert LV <= (kap + nu ** 2) / (1 + y) + 1e-12

# 3. dX=-X^3 dt + dW の道ごとの上界（離散化した道で、厳密な流れと雑音の分割）
for x0 in (0.0, 5.0, -50.0, 1e4):
    n = 20000
    hh = 1.0 / n
    X, W, M = x0, 0.0, 0.0
    for k in range(1, n + 1):
        dW = rng.normal() * math.sqrt(hh)
        X = X / math.sqrt(1 + 2 * hh * X * X) + dW
        W += dW
        M = max(M, abs(W))
        if k % 500 == 0:
            t_ = k * hh
            assert abs(X) <= 2 * M + 1 / math.sqrt(2 * t_) + 0.05
# 付表の値：P(N<=1.16)=0.8770、4*(1-0.8770)<1/2、2*1.16+1/sqrt(2)<=3.03、g(3.03)>=0.098
close(Phi(1.16), 0.8770, 1e-4)
assert 4 * (1 - 0.8770) < 0.5
assert 2 * 1.16 + 1 / math.sqrt(2) <= 3.03
assert 1 / (1 + 3.03 ** 2) >= 0.098

# 4. 反例と演習 B1（sigma=0、b=3|x|^{2/3}）
for t_ in (0.5, 1.5, 2.0):
    for phi in (lambda r: max(r - 1, 0) ** 3, lambda r: (2.0 + r) ** 3, lambda r: (np.cbrt(-8.0) + r) ** 3):
        d = (phi(t_ + h) - phi(t_ - h)) / (2 * h)
        close(d, 3 * np.cbrt(phi(t_)) ** 2, 1e-4)
# チャップマン・コルモゴロフが壊れる：左 1/2、右 1/4
sA, tA = 1.0, 1.0
p = lambda y, T: {0.0: 0.5, T ** 3: 0.5} if y == 0 else {(np.cbrt(y) + T) ** 3: 1.0}
right = sum(q * p(y, tA).get(0.0, 0.0) for y, q in p(0.0, sA).items())
close(p(0.0, sA + tA)[0.0], 0.5)
close(right, 0.25)
# 一意性を外した選び方では、xi_n=2^{-n} の解は t^3 に近づき、(t-1)^3 には近づかない
close((2.0 ** (-20) + 2.0) ** 3, 8.0, 1e-4)

# 5. ガウス分布の L1 距離と強フェラーの上界
z = np.linspace(-12, 14, 400001)
phi0 = lambda m: np.exp(-(z - m) ** 2 / 2) / math.sqrt(2 * math.pi)
for delta in (0.01, 0.5, 2.0):
    diff = np.abs(phi0(0) - phi0(delta))
    L1 = float(np.sum((diff[1:] + diff[:-1]) * np.diff(z)) / 2)
    close(L1, 2 * (Phi(delta / 2) - Phi(-delta / 2)), 1e-7)
    assert L1 <= math.sqrt(2 / math.pi) * delta + 1e-12
close(1 / math.sqrt(2 * math.pi), 0.399, 2e-3)
close(math.sqrt(2 / math.pi), 0.798, 2e-3)

# 6. 演習 A2：E F(x,W_t)^2
mu, nv, x, t = 0.3, 0.6, 1.4, 0.8
close(gauss(lambda y: (x * np.exp((mu - nv ** 2 / 2) * t + nv * y)) ** 2, 0.0, t),
      x * x * math.exp((2 * mu + nv ** 2) * t), 1e-9)

# 7. 演習 B3：psi' * drift <= 0
b0, b1 = 0.4, 1.1
for y in np.linspace(-3, 4, 701):
    dpsi = -3 * max(-y, 0) ** 2 + 3 * max(y - 1, 0) ** 2
    assert dpsi * (b0 * (1 - y) - b1 * y) <= 1e-12

# 8. 演習 C2
for t_ in (0.3, 1.0, 2.5):
    S = np.array([[t_ ** 3 / 3, t_ ** 2 / 2], [t_ ** 2 / 2, t_]])
    Mt = np.array([[1, t_], [0, 1]])
    close(np.linalg.det(S), t_ ** 4 / 12, 1e-10)
    Q = Mt.T @ np.linalg.inv(S) @ Mt
    want = np.array([[12 / t_ ** 3, 6 / t_ ** 2], [6 / t_ ** 2, 4 / t_]])
    assert np.allclose(Q, want)


def u2(t_, x_, v_):   # f = cos(x) cos(v) の厳密な u
    m1, m2 = x_ + v_ * t_, v_
    s11, s12, s22 = t_ ** 3 / 3, t_ ** 2 / 2, t_
    cp = math.cos(m1 + m2) * math.exp(-(s11 + 2 * s12 + s22) / 2)
    cm = math.cos(m1 - m2) * math.exp(-(s11 - 2 * s12 + s22) / 2)
    return (cp + cm) / 2


t0, x0, v0, e = 0.7, 0.4, -1.1, 1e-4
dt = (u2(t0 + e, x0, v0) - u2(t0 - e, x0, v0)) / (2 * e)
dx = (u2(t0, x0 + e, v0) - u2(t0, x0 - e, v0)) / (2 * e)
dvv = (u2(t0, x0, v0 + e) - 2 * u2(t0, x0, v0) + u2(t0, x0, v0 - e)) / e ** 2
close(dt, v0 * dx + dvv / 2, 1e-5)

# 9. 演習 C3
obs = np.array([2.0, 1, 1, 0, 1])
rho = obs[1:] @ obs[:-1] / (obs[:-1] @ obs[:-1])
S = float(np.sum((obs[1:] - rho * obs[:-1]) ** 2))
vh = S / 4
close(rho, 0.5)
close(S, 1.5)
th_h = -math.log(rho)
close(th_h, 0.6931, 1e-4)
close(2 * th_h * vh / (1 - rho ** 2), 0.6931, 1e-4)


def ll(r, w):
    return -2 * math.log(2 * math.pi * w) - np.sum((obs[1:] - r * obs[:-1]) ** 2) / (2 * w)


for r in np.linspace(0.01, 0.99, 99):
    for w in np.linspace(0.05, 2, 100):
        assert ll(r, w) <= ll(rho, vh) + 1e-12

# 10. CIR のラプラス変換：phi, psi の式が方程式をみたす
kap, c_, nu, lam = 0.8, 0.6, 1.2, 1.7


def vv(t_, x_):
    D = 1 + lam * nu ** 2 * (1 - math.exp(-kap * t_)) / (2 * kap)
    return D ** (-2 * kap * c_ / nu ** 2) * math.exp(-lam * math.exp(-kap * t_) * x_ / D)


for t_, x_ in ((0.3, 0.5), (1.5, 2.0)):
    dt = (vv(t_ + e, x_) - vv(t_ - e, x_)) / (2 * e)
    dx = (vv(t_, x_ + e) - vv(t_, x_ - e)) / (2 * e)
    dxx = (vv(t_, x_ + e) - 2 * vv(t_, x_) + vv(t_, x_ - e)) / e ** 2
    close(dt, kap * (c_ - x_) * dx + nu ** 2 * x_ / 2 * dxx, 1e-5)
    close(vv(0, x_), math.exp(-lam * x_), 1e-12)
    close(vv(60, x_), (1 + lam * nu ** 2 / (2 * kap)) ** (-2 * kap * c_ / nu ** 2), 1e-9)

# 11. 反例（C_b で強連続でない）と例題（幾何ブラウン運動の差の2次モーメント）
for k in (10, 100, 1000):
    xk = math.pi / 2 + 2 * math.pi * k
    tk = -math.log(1 - math.pi / xk) / th
    close(math.sin(xk * math.exp(-th * tk)), -1.0, 1e-9)
    assert abs(math.exp(-v(tk) / 2) * math.sin(xk * math.exp(-th * tk)) - math.sin(xk)) >= 1
mu, nv, t_ = 0.3, 0.6, 0.8
close(gauss(lambda y: np.exp(2 * ((mu - nv ** 2 / 2) * t_ + nv * y)), 0.0, t_),
      math.exp((2 * mu + nv ** 2) * t_), 1e-9)

# 12. 演習 A2(5)：u=E f(x exp(...)) が後退方程式をみたす（f=cos）
mu, nv, e = 0.3, 0.6, 1e-4


def ug(t_, x_):
    return gauss(lambda y: np.cos(x_ * np.exp((mu - nv ** 2 / 2) * t_ + nv * y)), 0.0, t_)


for t_, x_ in ((0.4, 0.7), (0.8, -1.2)):
    dt = (ug(t_ + e, x_) - ug(t_ - e, x_)) / (2 * e)
    dx = (ug(t_, x_ + e) - ug(t_, x_ - e)) / (2 * e)
    dxx = (ug(t_, x_ + e) - 2 * ug(t_, x_) + ug(t_, x_ - e)) / e ** 2
    close(dt, mu * x_ * dx + nv ** 2 * x_ ** 2 / 2 * dxx, 1e-5)

# 13. 演習 C3：n=1 では残差が必ず 0 で、v->0 で尤度が上に有界でない
x0_, x1_ = 2.0, 1.0
r1 = x1_ / x0_
assert (x1_ - r1 * x0_) == 0.0
vals = [-0.5 * math.log(2 * math.pi * w) for w in (1e-2, 1e-6, 1e-12)]
assert vals[0] < vals[1] < vals[2]

# 14. 具体例（確率ロジスティック）：PR4 定理7.16 の式は正で有限
xs_, W_, I_ = 0.5, 0.0, 0.0
rr, KK, nn, hh = 1.0, 2.0, 0.8, 1e-3
for k in range(1, 20001):
    W_ += rng.normal() * math.sqrt(hh)
    Phi_ = math.exp((rr - nn ** 2 / 2) * k * hh + nn * W_)
    I_ += Phi_ * hh
    X_ = xs_ * Phi_ / (1 + rr * xs_ / KK * I_)
    assert 0 < X_ <= xs_ * Phi_

print("check_ch03: OK")
