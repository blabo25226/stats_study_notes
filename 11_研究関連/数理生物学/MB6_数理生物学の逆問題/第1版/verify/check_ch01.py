"""第1章の本文・解答の数値と恒等式を確かめる。不一致なら assert で非0終了する。

本文の式を書き写すだけでなく、数値の解法、階数・特異値の計算、数値積分などの別の方法でも同じ値になることを見る。
実行: python check_ch01.py
"""
import numpy as np
from scipy import integrate, optimize

rng = np.random.default_rng(101)


def close(a, b, tol=1e-9):
    assert np.all(np.abs(np.asarray(a) - np.asarray(b)) <= tol), (a, b)


# ---- 例: 残差0の母数と、1母数の最小二乗 ----
t = np.arange(1, 6) * 0.1
g = np.array([0.12, 0.18, 0.32, 0.38, 0.52])
close(np.diff(np.r_[0, g]) / 0.1, [1.2, 0.6, 1.4, 0.6, 1.4])
close(np.linalg.lstsq(t[:, None], g, rcond=None)[0][0], 0.556 / 0.55)
assert round(0.556 / 0.55, 3) == 1.011

# ---- 定理: 指数の核の逆。数値積分で A k = y を確かめる ----
for eps, dp in [(0.2, 0.0), (0.2, 1.3), (0.1, 0.7)]:
    k = lambda s: np.cos(s / eps**2) / eps + dp * eps * np.sin(s / eps**2)
    for tt in [0.3, 0.77]:
        val = integrate.quad(lambda s: np.exp(-dp * (tt - s)) * k(s), 0, tt, limit=800)[0]
        close(val, eps * np.sin(tt / eps**2), 1e-8)

# ---- 例: 積分の行列の特異値と条件数の表 ----
for N, cond in [(10, 13.2), (100, 127.9), (1000, 1273.9)]:
    E = np.tril(np.ones((N, N)))
    s = np.linalg.svd(E / N, compute_uv=False)
    j = np.arange(1, N + 1)
    close(s, (1 / N) / (2 * np.sin((2 * j - 1) * np.pi / (4 * N + 2))), 1e-9)
    c = np.cos(np.pi / (2 * N + 1)) / np.sin(np.pi / (4 * N + 2))
    close(s[0] / s[-1], c, 1e-6)
    assert round(c, 1) == cond, (N, c)

# 交互の誤差の増幅
N, h, d = 50, 0.01, 0.01
e = d * (-1.0) ** np.arange(1, N + 1)
err = np.diff(np.r_[0, e]) / h
close(np.abs(err[1:]), 2 * d / h)

# ---- 定理: 差分の上界と最適な刻み（数値の最小化と比べる） ----
for M, dlt in [(1.0, 0.009), (4.0, 0.01)]:
    r = optimize.minimize_scalar(lambda h: M * h / 2 + 2 * dlt / h, bounds=(1e-4, 10), method="bounded",
                                 options={"xatol": 1e-10})
    close([r.x, r.fun], [2 * np.sqrt(dlt / M), 2 * np.sqrt(M * dlt)], 1e-6)
    r = optimize.minimize_scalar(lambda h: M * h**2 / 6 + dlt / h, bounds=(1e-4, 10), method="bounded",
                                 options={"xatol": 1e-10})
    close([r.x, r.fun], [(3 * dlt / M) ** (1 / 3), 0.5 * 3 ** (2 / 3) * M ** (1 / 3) * dlt ** (2 / 3)], 1e-6)
assert round(2 * np.sqrt(0.009), 3) == 0.190
tab_f = [h / 2 + 2 * 0.009 / h for h in (0.01, 0.1, 0.3, 1)]
tab_c = [h**2 / 6 + 0.009 / h for h in (0.01, 0.1, 0.3, 1)]
for v, w in zip(tab_f, [1.805, 0.230, 0.210, 0.518]):
    assert abs(v - w) <= 0.005, (v, w)
for v, w in zip(tab_c, [0.900, 0.092, 0.045, 0.176]):
    assert abs(v - w) <= 0.001, (v, w)
# 下界の関数
M, dlt = 2.0, 0.01
om = np.sqrt(M / dlt)
x = np.linspace(-1, 1, 200001)
phi = dlt * np.sin(om * x)
assert np.max(np.abs(phi)) <= dlt + 1e-12
assert np.max(np.abs(np.gradient(np.gradient(phi, x), x)[5:-5])) <= M * 1.001
close(dlt * om, np.sqrt(M * dlt))
# 反例: C^2 の仮定を外す / C^3 の仮定を外す
for hh in [0.1, 0.001]:
    close((abs(hh) ** 1.5 - 0) / hh, hh**0.5)
    f = lambda s: max(s, 0) ** 2.5
    close((f(hh) - f(-hh)) / (2 * hh), hh**1.5 / 2)

# 刻みを c 倍に誤ったときの、最小値に対する比（中心差分の方が大きい）
for c in [0.1, 0.5, 0.9, 1.0, 1.1, 2.0, 10.0]:
    fw = lambda h: h / 2 + 2 * 0.009 / h
    ce = lambda h: h**2 / 6 + 0.009 / h
    rf = fw(c * 2 * np.sqrt(0.009)) / fw(2 * np.sqrt(0.009))
    rc = ce(c * (3 * 0.009) ** (1 / 3)) / ce((3 * 0.009) ** (1 / 3))
    close([rf, rc], [(c + 1 / c) / 2, (c**2 + 2 / c) / 3])
    close(rc - rf, (c - 1) ** 2 * (2 * c + 1) / (6 * c))
assert all(c_ < f_ for c_, f_ in zip(tab_c, tab_f))
# 中心差分の確率的な誤差: 最適な刻みは (3 tau / M3)^(1/3)
M3, tau = 1.7, 0.05
r = optimize.minimize_scalar(lambda h: (M3 * h**2 / 6) ** 2 + tau**2 / (2 * h**2), bounds=(1e-3, 10),
                             method="bounded", options={"xatol": 1e-10})
close(r.x, (3 * tau / M3) ** (1 / 3), 1e-6)

# ---- 2つの測り方の例 ----
A = np.array([[1, 1], [1, 1.01]])
close(np.linalg.solve(A, [2, 2.01]), [1, 1])
close(np.linalg.solve(A, [2, 2.02]), [0, 2])
for y, w in [([2, 2.01], [0.995, 1.000]), ([2, 2.02], [0.995, 1.005])]:
    th = np.linalg.solve(A.T @ A + 0.01 * np.eye(2), A.T @ y)
    assert np.all(np.abs(th - w) < 6e-4), th

# ---- チホノフ: 特異値の形、拡大行列の最小二乗、数値最小化の3通り ----
for trial in range(5):
    n, p, rk = 6, 4, 3
    A = rng.standard_normal((n, rk)) @ rng.standard_normal((rk, p))
    y = rng.standard_normal(n)
    al = 0.3
    th1 = np.linalg.solve(A.T @ A + al * np.eye(p), A.T @ y)
    U, s, Vt = np.linalg.svd(A)
    assert np.sum(s > 1e-10) == rk
    b = U.T @ y
    th2 = sum(s[j] / (s[j] ** 2 + al) * b[j] * Vt[j] for j in range(rk))
    th3 = np.linalg.lstsq(np.vstack([A, np.sqrt(al) * np.eye(p)]), np.r_[y, np.zeros(p)], rcond=None)[0]
    th4 = optimize.minimize(lambda q: np.sum((A @ q - y) ** 2) + al * q @ q, np.zeros(p), tol=1e-12).x
    close(th1, th2)
    close(th1, th3)
    close(th1, th4, 1e-4)
    res2 = sum((al / (s[j] ** 2 + al)) ** 2 * b[j] ** 2 for j in range(rk)) + np.sum(b[rk:] ** 2)
    close(np.sum((A @ th1 - y) ** 2), res2)
    close(th1 @ th1, sum(s[j] ** 2 * b[j] ** 2 / (s[j] ** 2 + al) ** 2 for j in range(rk)))
    v = Vt[-1]  # 核の向き
    close(v @ th1, 0)
    # 事後分散: 同時正規の条件つき分散と比べる
    tau, vs = 0.5, 1.7
    a = tau**2 / vs**2
    Syy = vs**2 * A @ A.T + tau**2 * np.eye(n)
    post = vs**2 * np.eye(p) - vs**4 * A.T @ np.linalg.solve(Syy, A)
    close(post, tau**2 * np.linalg.inv(A.T @ A + a * np.eye(p)))
    close(vs**2 * A.T @ np.linalg.solve(Syy, y), np.linalg.solve(A.T @ A + a * np.eye(p), A.T @ y))
    close(v @ post @ v, vs**2)

# ---- ラプラス事前分布: MAPは0、事後平均は正 ----
def post_l(q, y=0.5):
    return np.exp(-0.5 * (y - q) ** 2 - abs(q))


Z = integrate.quad(post_l, -30, 30, points=[0])[0]
m = integrate.quad(lambda q: q * post_l(q), -30, 30, points=[0])[0] / Z
assert m > 0.05, m
r = optimize.minimize_scalar(lambda q: 0.5 * (0.5 - q) ** 2 + abs(q), bounds=(-3, 3), method="bounded")
assert abs(r.x) < 1e-4

# ---- 例題: どの向きが教えられたか ----
A = np.diag([1, 0.1])
post = 0.01 * np.linalg.inv(A.T @ A + 0.01 * np.eye(2))
close(np.diag(post), [0.01 / 1.01, 0.5])
assert round(np.sqrt(post[0, 0]), 3) == 0.1 and round(np.sqrt(post[1, 1]), 2) == 0.71

# ---- 相関のある事前分布 ----
rho, tau = 0.6, 0.8
Scov = np.array([[1, rho], [rho, 1]])
A = np.array([[1.0, 0]])
syy = A @ Scov @ A.T + tau**2
gain = Scov @ A.T / syy
close(gain[1, 0], rho / (1 + tau**2))
close((Scov - gain @ A @ Scov)[1, 1], 1 - rho**2 / (1 + tau**2))

# ---- 信用区間の被覆確率（固定した真値） ----
from scipy.stats import norm
for th, v, w in [(0.0, 2 * norm.cdf(2.77) - 1, 0.994), (3.0, norm.cdf(5.77) - norm.cdf(0.23), 0.409)]:
    z = 1.96 * np.sqrt(2)
    exact = norm.cdf(th + z) - norm.cdf(th - z)
    assert abs(exact - w) < 0.002, (exact, w)
    assert abs(v - w) < 6e-4

# ---- 食い違い原理の例題 ----
A = np.diag([1.0, 0.1])
y = np.array([1.0, 0.2])
sol = lambda al: np.linalg.solve(A.T @ A + al * np.eye(2), A.T @ y)
res = lambda al: np.linalg.norm(A @ sol(al) - y)
for al, w in [(0.01, 0.0101), (0.03, 0.0233), (0.025, 0.0210), (0.028, 0.02246)]:
    assert abs(res(al) ** 2 - w) < 6e-5, (al, res(al) ** 2)
al = optimize.brentq(lambda a: res(a) - 0.15, 1e-6, 10)
assert abs(al - 0.028) < 5e-4, al
th = sol(0.028)
assert np.all(np.abs(th - [0.973, 0.526]) < 5e-4)
assert abs(np.linalg.norm(th - 1) - 0.474) < 6e-4
assert np.linalg.norm(th) <= np.sqrt(2)
close(sol(1e-13), [1, 2], 1e-8)
err = [np.linalg.norm(sol(a) - 1) for a in np.logspace(-3, 0, 3000)]
amin = np.logspace(-3, 0, 3000)[int(np.argmin(err))]
print(f"誤差最小のalpha={amin:.4f} 誤差={min(err):.3f}  食い違い原理のalpha={al:.4f}")
for al_, v1, v2 in [(0.014, 0.986, 0.83), (0.056, 0.947, 0.30)]:
    assert np.all(np.abs(sol(al_) - [v1, v2]) < 6e-3), sol(al_)

# 仮定を外すと alpha がない
for y0, target in [([2.0, 1.0], 0.5), ([0.3, 0.0], 0.5)]:
    A0 = np.array([[1.0], [0.0]])
    r = [np.linalg.norm(A0 @ np.linalg.solve(A0.T @ A0 + a * np.eye(1), A0.T @ y0) - y0) for a in np.logspace(-8, 8, 400)]
    assert min(r) > target or max(r) < target

# ---- 演習の解答 ----
# A3
close(np.linalg.solve(np.diag([4.25, 0.5]), [4, 0.5]), [16 / 17, 1])
# A4
close([15 / 9.25, 1 / 9.25], [60 / 37, 4 / 37])
# B2: 数値の最小化
th, tau = 1.3, 0.7
f = lambda a: (a**2 * th**2 + tau**2) / (1 + a) ** 2
r = optimize.minimize_scalar(f, bounds=(0, 20), method="bounded", options={"xatol": 1e-10})
close([r.x, r.fun], [tau**2 / th**2, tau**2 * th**2 / (th**2 + tau**2)], 1e-6)
# B3
A = np.ones((3, 1))
y = np.array([2.1, 1.9, 2.0])
rr = lambda a: np.linalg.norm(A @ np.linalg.solve(A.T @ A + a * np.eye(1), A.T @ y) - y)
a = optimize.brentq(lambda a: rr(a) - 0.2, 1e-8, 100)
tt = 1 / np.sqrt(600)
close(a, 3 * tt / (1 - tt), 1e-8)
assert abs(a - 0.1277) < 5e-5 and abs(6 / (3 + a) - 1.918) < 5e-4
assert abs(np.sqrt(0.02) - 0.141) < 5e-4 and abs(np.sqrt(12.02) - 3.467) < 5e-4
# C1: 上界を乱数の例で
for trial in range(200):
    A = rng.standard_normal((5, 3))
    w = rng.standard_normal(5)
    thd = A.T @ w
    E = np.linalg.norm(w)
    e = rng.standard_normal(5)
    dlt = 0.3
    e *= dlt / np.linalg.norm(e)
    al = 10 ** rng.uniform(-4, 2)
    sol_ = np.linalg.solve(A.T @ A + al * np.eye(3), A.T @ (A @ thd + e))
    assert np.linalg.norm(sol_ - thd) <= dlt / (2 * np.sqrt(al)) + np.sqrt(al) * E / 2 + 1e-9
    assert np.linalg.norm(np.linalg.pinv(A) @ (A @ thd + e) - thd) <= dlt / np.linalg.svd(A, compute_uv=False)[-1] + 1e-9
# C2: 最適な H と最小値
M, tau = 1.5, 0.2
r = optimize.minimize_scalar(lambda H: M**2 * H**2 / 4 + 2 * tau**2 / H**2, bounds=(1e-3, 10), method="bounded",
                             options={"xatol": 1e-10})
close([r.x, r.fun], [(8 * tau**2 / M**2) ** 0.25, np.sqrt(2) * M * tau], 1e-6)
# A2
close([2 * np.sqrt(0.01 / 4), 2 * np.sqrt(4 * 0.01), np.sqrt(0.04)], [0.1, 0.4, 0.2])
# C2: 整数倍は差の近さでなく右辺の値で選ぶ（H*=1, h=0.69）
M, tau = 1.0, 1 / 8**0.5
gH = lambda H: M**2 * H**2 / 4 + 2 * tau**2 / H**2
close((8 * tau**2 / M**2) ** 0.25, 1.0)
assert gH(1.38) < gH(0.69) and abs(1.38 - 1) > abs(0.69 - 1)
# B1: k の上限から作る M3 は delta_p とともに増え、h* は減る
hs = [(3 * 0.01 / (1 + dp_ * 1 + 2 * dp_**2 * 1)) ** (1 / 3) for dp_ in (0.1, 0.5, 1.0, 3.0)]
assert np.all(np.diff(hs) < 0)
# 模型の誤り: k を自由にすると、どの delta でも同じ P が作れる
for d_ in [0.0, 0.3, 2.0]:
    k_ = lambda t_: np.exp(-t_ / 2) + d_ * 2 * (1 - np.exp(-t_ / 2))
    q = integrate.solve_ivp(lambda t_, P_: k_(t_) - d_ * P_, (0, 2), [0], rtol=1e-11, atol=1e-13)
    close(q.y[0, -1], 2 * (1 - np.exp(-1)), 1e-8)
# B1: P''' の式を、定数でない k の微分で確かめる（k=cos t）
dp = 0.8
import sympy as sp
s = sp.symbols("s")
P = sp.Function("P")
kk = sp.cos(s)
d1 = kk - dp * P(s)
d2 = sp.diff(d1, s).subs(P(s).diff(s), d1)
d3 = sp.diff(d2, s).subs(P(s).diff(s), d1)
target = sp.diff(kk, s, 2) - dp * sp.diff(kk, s) + dp**2 * kk - dp**3 * P(s)
assert sp.simplify(d3 - target) == 0

# 拡大行列の条件数と模型の誤りの例
A = np.array([[1, 1], [1, 1.01]])
s = np.linalg.svd(A, compute_uv=False)
assert abs(s[0] - 2.005) < 5e-4 and abs(s[1] - 0.00499) < 5e-6 and abs(s[0] / s[1] - 402) < 0.5
aug = np.vstack([A, 0.1 * np.eye(2)])
assert abs(np.linalg.cond(aug) - np.sqrt((s[0] ** 2 + 0.01) / (s[1] ** 2 + 0.01))) < 1e-9
assert abs(np.linalg.cond(aug) - 20) < 0.1, np.linalg.cond(aug)
assert abs(np.linalg.cond(A.T @ A) / 1.6e5 - 1) < 0.02
sol_ = integrate.solve_ivp(lambda t_, P_: 1 - 0.5 * P_, (0, 2), [0], rtol=1e-11, atol=1e-13)
assert abs((1 - 0.5 * sol_.y[0, -1]) - np.exp(-1)) < 1e-9
assert abs(sol_.y[0, -1] - 2 * (1 - np.exp(-1))) < 1e-9

print("check_ch01: すべて一致")
