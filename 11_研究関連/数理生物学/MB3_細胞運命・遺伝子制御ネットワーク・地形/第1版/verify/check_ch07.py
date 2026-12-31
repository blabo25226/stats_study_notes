"""MB3 第7章の検算。本文と解答の式を、別の方法（固有値の計算、常微分方程式の数値解、
差分法で離散化した作用素、総当たりの級数、乱数の系図）で確かめる。不一致なら非0で終わる。"""
import itertools

import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.linalg import eig, eigh_tridiagonal, expm
from scipy.optimize import brentq

rng = np.random.default_rng(7)


def close(a, b, tol=1e-8, msg=""):
    assert np.allclose(a, b, atol=tol, rtol=tol), (msg, a, b)


def pf(Q, g):
    """(lambda, rho, h, pi)。固有ベクトルを直接求める。"""
    M = Q.T + np.diag(g)
    w, vl, vr = eig(M, left=True)
    i = np.argmax(w.real)
    lam = w[i].real
    rho = vr[:, i].real
    rho /= rho.sum()
    h = vl[:, i].real
    h /= rho @ h
    A = np.vstack([Q.T, np.ones(len(g))])
    pi = np.linalg.lstsq(A, np.r_[np.zeros(len(g)), 1], rcond=None)[0]
    return lam, rho, h, pi


def randQ(n):
    Q = rng.random((n, n)) * (rng.random((n, n)) < 0.7)
    for i in range(n):  # 輪を足して既約にする
        Q[i, (i + 1) % n] += 0.2
    np.fill_diagonal(Q, 0)
    np.fill_diagonal(Q, -Q.sum(1))
    return Q


# 乱数の行列で：固有値の式、下からの評価の恒等式、微分 dλ/dg = ρh、凸性
for trial in range(200):
    n = int(rng.integers(2, 7))
    Q, g = randQ(n), rng.normal(size=n)
    lam, rho, h, pi = pf(Q, g)
    assert (rho > 0).all() and (h > 0).all()
    close(lam, g @ rho)
    assert pi @ g <= lam + 1e-10 and g.min() < lam < g.max()
    r = h[None, :] / h[:, None]
    off = Q - np.diag(np.diag(Q))
    close(lam - pi @ g, np.sum(pi[:, None] * off * (r - 1 - np.log(r))), 1e-7, "identity")
    for x in range(n):
        e = np.eye(n)[x] * 1e-5
        close((pf(Q, g + e)[0] - pf(Q, g - e)[0]) / 2e-5, rho[x] * h[x], 1e-5, "derivative")
    g2 = rng.normal(size=n)
    assert pf(Q, (g + g2) / 2)[0] <= (lam + pf(Q, g2)[0]) / 2 + 1e-10
    # h で傾けた生成行列と、その定常分布 rho*h
    Qh = np.diag(1 / h) @ (Q + np.diag(g) - lam * np.eye(n)) @ np.diag(h)
    close(Qh.sum(1), 0)
    close((rho * h) @ Qh, 0)
    # 線形の式を常微分方程式として解き、割合が rho へ
    sol = solve_ivp(lambda t, p: (Q.T + np.diag(g)) @ p - (g @ p / p.sum()) * p, (0, 400),
                    np.eye(n)[0], rtol=1e-10, atol=1e-12)
    if trial < 20:
        close(sol.y[:, -1], rho, 1e-5, "normalized ode")

# 2状態の式
for _ in range(100):
    k1, k2 = rng.uniform(0.1, 3, 2)
    g1, g2 = rng.uniform(-2, 2, 2)
    D = g1 - g2
    Q = np.array([[-k1, k1], [k2, -k2]])
    lam, rho, h, pi = pf(Q, np.array([g1, g2]))
    p = rho[0]
    close(p, (D - k1 - k2 + np.sqrt((D - k1 + k2) ** 2 + 4 * k1 * k2)) / (2 * D), 1e-6)
    close(p - k2 / (k1 + k2), D / (k1 + k2) * p * (1 - p), 1e-7)
    close(p / (1 - p) / (k2 / k1), 1 / (1 - D / k1 * (1 - p)), 1e-6)
    close(lam, g2 + D * p)
    a = rho * h
    close(a[0] / a[1], k2 / k1 * (h[0] / h[1]) ** 2, 1e-6)
    r = h[1] / h[0]
    close([D * (1 - p) / (1 - r), D * p * r / (1 - r)], [k1, k2], 1e-5, "D1")

# 黄金比の例と演習 A3
lam, rho, h, pi = pf(np.array([[-1.0, 1], [1, -1]]), np.array([1.0, 0]))
phi = (np.sqrt(5) - 1) / 2
close([rho[0], lam, (rho * h)[0], h[1] / h[0]], [phi, phi, 1 / (2 - phi), phi])
close(1 / (2 - phi), (5 + np.sqrt(5)) / 10)
lam, rho, h, pi = pf(np.array([[-2.0, 2], [1, -1]]), np.array([2.0, 0]))
close([rho[0], lam, pi[0], (rho * h)[0]], [0.5, 1, 1 / 3, 2 / 3])

# 切り替えの速い極限と遅い極限
for kap, target in ((1e4, 0.5 + 0.25 / 2e4), (1e-4, 1 - 1e-4)):
    _, rho, _, _ = pf(kap * np.array([[-1.0, 1], [1, -1]]), np.array([1.0, 0]))
    close(rho[0], target, 1e-6)

# 3状態で峰が2つ
Q3 = np.array([[-2.0, 2, 0], [1, -2, 1], [0, 2, -2]])
for c, two in ((2.9, False), (3.1, True)):
    _, rho, _, pi = pf(Q3, np.array([c, 0, c]))
    assert (rho[0] > rho[1]) == two
    close(pi, [0.25, 0.5, 0.25])
lam, rho, _, _ = pf(Q3, np.array([4.2, 0, 4.2]))
close([lam, *rho], [3, 5 / 14, 4 / 14, 5 / 14])

# 可逆な場合（演習 B1）
pi = np.array([0.2, 0.3, 0.5])
S = rng.random((3, 3))
S = S + S.T
Q = S / pi[:, None]
np.fill_diagonal(Q, 0)
np.fill_diagonal(Q, -Q.sum(1))
_, rho, h, _ = pf(Q, np.array([1.0, -0.5, 0.3]))
ratio = rho**2 / (pi * rho * h)
close(ratio, ratio[0])

# 端から出る例（反例）：積分 ∫ n''/2 は 0 でない
close(quad(lambda x: -np.sin(x) / 2, 0, np.pi)[0], -1.0)


# 拡散の例：差分法で離散化した作用素の最大固有値・固有ベクトルと比べる
def fp_top(kappa, eps, g, L=7.0, N=1400):
    """反射壁つきの対称化した差分作用素。詳細釣り合いを保つ離散化。"""
    x = np.linspace(-L, L, N)
    dx = x[1] - x[0]
    U = kappa * x**2 / 2
    mid = (x[1:] + x[:-1]) / 2
    Um = kappa * mid**2 / 2
    c = eps / 2 / dx**2
    up = c * np.exp(-2 * (Um - U[:-1]) / eps)   # i -> i+1
    dn = c * np.exp(-2 * (Um - U[1:]) / eps)    # i+1 -> i
    diag = g(x).astype(float)
    diag[:-1] -= up
    diag[1:] -= dn
    off = np.sqrt(up * dn)
    w, v = eigh_tridiagonal(diag, off, select="i", select_range=(N - 1, N - 1))
    p = np.abs(v[:, 0]) * np.exp(-U / eps)
    p /= p.sum()
    return w[0], x @ p, (x**2) @ p - (x @ p) ** 2


for kap, eps, al in ((1.0, 0.5, 0.7), (2.0, 1.0, -1.0)):
    lam, m, s = fp_top(kap, eps, lambda x: 0.3 + al * x)
    close([lam, m, s], [0.3 + al**2 * eps / (2 * kap**2), al * eps / (2 * kap**2), eps / (2 * kap)], 2e-3)
for kap, eps, c in ((1.0, 1.0, 4.0), (0.5, 0.3, 1.0), (0.0, 0.5, 1.0)):
    lam, m, s = fp_top(kap, eps, lambda x: 1 - c * x**2)
    sex = (np.sqrt(kap**2 + 2 * c * eps) - kap) / (2 * c)
    close([lam, m, s], [1 - c * sex, 0, sex], 2e-3)
    close(eps / (2 * sex), kap + c * sex)
close((np.sqrt(1 + 8) - 1) / 8, 0.25)

# 反射壁の区間：λ ≥ ∫g dπ
for kap in (0.0, 1.0):
    g = lambda x: np.sin(3 * x) + x
    lam = fp_top(kap, 0.5, g, L=1.0)[0]
    w = lambda x: np.exp(-kap * x**2 / 0.5)
    assert lam > quad(lambda x: g(x) * w(x), -1, 1)[0] / quad(w, -1, 1)[0]

# 時間に依存するガウス解（演習 B3）
kap, eps, al, m0, s0, T = 1.3, 0.7, 0.9, -0.4, 0.2, 2.0
sol = solve_ivp(lambda t, y: [-kap * y[0] + al * y[1], -2 * kap * y[1] + eps], (0, T), [m0, s0], rtol=1e-11, atol=1e-12)
mT = (m0 * np.exp(-kap * T) + al * eps / (2 * kap**2) * (1 - np.exp(-kap * T))
      + al / kap * (s0 - eps / (2 * kap)) * (np.exp(-kap * T) - np.exp(-2 * kap * T)))
close(sol.y[0, -1], mT, 1e-8)

# 齢：オイラー・ロトカの根を数値積分で解く
for k, m in itertools.product((1, 2, 4), (1.0, 2.5)):
    rate = k / m
    fact = {1: 1, 2: 1, 4: 6}[k]
    f = lambda a: rate**k * a ** (k - 1) * np.exp(-rate * a) / fact
    lam = brentq(lambda l: 2 * quad(lambda a: np.exp(-l * a) * f(a), 0, np.inf)[0] - 1, 1e-6, 5)
    close(lam, k * (2 ** (1 / k) - 1) / m, 1e-7)
    assert lam >= np.log(2) / m
    close(2 * quad(lambda a: a * np.exp(-lam * a) * f(a), 0, np.inf)[0], m * 2 ** (-1 / k), 1e-7)
close([2 * (2**0.5 - 1), 4 * (2**0.25 - 1)], [0.828, 0.757], 1e-3)

# 再生方程式を差分で解き、B(t)e^{-λt} -> 1/m*
lam = 2 * (np.sqrt(2) - 1)
dt = 0.005
t = np.arange(0, 12, dt)
f = 4 * t * np.exp(-2 * t)
B = np.zeros_like(t)
for i in range(1, len(t)):
    B[i] = 2 * f[i] + 2 * dt * np.dot(f[1 : i + 1], B[i - 1 :: -1][:i])  # f(0)=0
mstar = 2 * quad(lambda a: a * np.exp(-lam * a) * 4 * a * np.exp(-2 * a), 0, np.inf)[0]
close(B[-1] * np.exp(-lam * t[-1]), 1 / mstar, 1e-3)

# 固定時間の齢と擬時間（演習 A4, B5）
close(quad(lambda a: 2 * np.log(2) * np.exp(-np.log(2) * a), 0, 0.5)[0], 2 - np.sqrt(2))
for F, val in ((0.25, 0.193), (0.5, 0.415), (0.75, 0.678)):
    u = brentq(lambda u: quad(lambda a: 2 * np.log(2) * 2 ** (-a), 0, u)[0] - F, 0, 1)
    close(u, val, 2e-3)
close([0.0580 / 0.3010, 0.1250 / 0.3010, 0.2041 / 0.3010], [0.193, 0.415, 0.678], 2e-3)

# 増える細胞と増えない細胞（級数の総和）
for t_ in (0.3, np.log(2), 2.0):
    r, q = np.exp(-t_), 1 - np.exp(-t_)
    close(sum(r * q ** (j - 1) / (j + 1) for j in range(1, 2000)), r * (t_ - q) / q**2)
close(2 * (0.6931 - 0.5), 0.386, 1e-3)
# 2つの型がともに増える場合（演習 B4）：合計 n の条件で一様
r, q = 0.1, 0.9
tot = {n: [r * q ** (i - 1) * r * q ** (n - i - 1) for i in range(1, n)] for n in (2, 5, 9)}
for n, v in tot.items():
    close(v, v[0])
    i = np.arange(1, n)
    close(np.var(i / n), (n - 2) / (12 * n))

# 娘の相関
for k, s in ((1.0, 0.3), (2.0, 0.5)):
    P = expm(s * np.array([[-k, k], [k, -k]]))
    px = P[:, 0]
    close((np.mean(px**2) - 0.25) / 0.25, np.exp(-4 * k * s))

# 状態が受け継がれない場合：列の和は g
K = rng.random((4, 4))
K /= K.sum(1, keepdims=True)
beta, d, Q = rng.random(4), rng.random(4), randQ(4)
close((Q.T - np.diag(beta + d) + 2 * K.T @ np.diag(beta)).sum(0), beta - d)

# 世代 n の系図（演習 C1）：2^n 本の和
tau = rng.gamma(2.0, 0.5, (200000, 3))
lam = 2 * (np.sqrt(2) - 1)
close(8 * np.mean(np.exp(-lam * tau.sum(1))), 1.0, 1e-2)
print("check_ch07: all passed")

# 分散の大きい方が遅い2点分布の例（定理(c)の直後）
for vals, probs, expected, var in (((0.5, 1.5), (0.5, 0.5), 0.764, 0.25), ((10, 10 / 11), (0.01, 0.99), 0.751, 0.818)):
    vals, probs = np.array(vals), np.array(probs)
    close(vals @ probs, 1)
    close(vals**2 @ probs - 1, var, 1e-3)
    close(brentq(lambda l: 2 * probs @ np.exp(-l * vals) - 1, 1e-6, 5), expected, 1e-3)

# 演習 B4：合計 n の分布、E[1/n]、分散、割合の分布
for t_ in (0.3, 1.0, 2.0):
    r, q = np.exp(-t_), 1 - np.exp(-t_)
    n = np.arange(2, 2000)
    Pn = (n - 1) * r**2 * q ** (n - 2)
    close(Pn.sum(), 1)
    close(Pn @ (1 / n), r - r**2 * (t_ - q) / q**2)
    close(Pn @ ((n - 2) / (12 * n)), 1 / 12 - r / 6 + r**2 * (t_ - q) / (6 * q**2))
    for k, m in ((1, 2), (1, 3), (3, 4)):
        direct = sum(r * q ** (j * k - 1) * r * q ** (j * (m - k) - 1) for j in range(1, 2000))
        close(direct, r**2 * q ** (m - 2) / (1 - q**m))

# 演習 A2：変換後の調和振動子の固有値（最大の成長率は g0-1 で、固有関数は N(0,1/4)）
# 差分法の調和振動子 -ψ"/2 + (9/2)x^2 ψ
x = np.linspace(-6, 6, 1500)
dx = x[1] - x[0]
w, v = eigh_tridiagonal(1 / dx**2 + 4.5 * x**2, np.full(x.size - 1, -0.5 / dx**2), select="i", select_range=(0, 0))
close(0.5 - w[0], -1.0, 1e-4)
p = np.abs(v[:, 0]) * np.exp(-x**2 / 2)
p /= p.sum()
close((x**2) @ p, 0.25, 1e-4)

# 数値実験の z
from scipy.stats import norm

close(norm.ppf(1 - 0.005 / 18), 3.45, 5e-3)

# 本文の表（割合から読んだ率の比の偏り）、黄金比の例の総数、例の小さな計算
for kap, pv, av in ((0.1, 0.910, 0.990), (0.5, 0.707, 0.854), (1, 0.618, 0.724), (2, 0.562, 0.621), (10, 0.512, 0.525)):
    _, rho, h, _ = pf(kap * np.array([[-1.0, 1], [1, -1]]), np.array([1.0, 0]))
    close([rho[0], (rho * h)[0]], [pv, av], 1e-3)
l1, l2 = (np.sqrt(5) - 1) / 2, -(np.sqrt(5) + 1) / 2
c1 = (2 + np.sqrt(5)) / (2 * np.sqrt(5))
for t_ in (0.5, 3.0):
    close((expm(t_ * np.array([[0.0, 1], [1, -1]])) @ [0.5, 0.5]).sum(), c1 * np.exp(l1 * t_) + (1 - c1) * np.exp(l2 * t_))
# 1刻みの模型：分裂してから確率1/4で型が変わる
mix = np.array([[0.75, 0.25], [0.25, 0.75]])
v = mix @ np.diag([2, 1]) @ np.array([100.0, 100])
close(v, [175, 125])
# 齢の例と道の時間の例
r = 2 * np.sqrt(2)
close(2 * (r - 2) * (1 / r**2 + 4 / r**3), 0.5)
close(quad(lambda a: a * (1 + 2 * a) * np.exp(-2 * a), 0, np.inf)[0], 0.75)
close(np.log(1 + (np.e - 1) / 2), 0.620, 1e-3)
print("check_ch07 (additions): all passed")

# 表（何を測れば何が決まるか）の2行目：g2 = λ - Δp
_, rho, _, _ = pf(np.array([[-2.0, 2], [1, -1]]), np.array([2.5, 0.5]))
lam = pf(np.array([[-2.0, 2], [1, -1]]), np.array([2.5, 0.5]))[0]
close(lam - 2.0 * rho[0], 0.5)
