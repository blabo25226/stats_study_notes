"""第2章の数値と恒等式の検算。失敗があれば非0で終わる。"""
import sys

import numpy as np
from scipy.integrate import quad

FAIL = []


def check(name, cond):
    if not cond:
        FAIL.append(name)
        print("NG", name)


def close(a, b, tol=1e-8):
    return np.all(np.abs(np.asarray(a) - np.asarray(b)) <= tol)


# 2.1節 E S_T / sigma^2（x0=0）と演習 B1
for th in (1.0, 0.3, -0.5):
    for T in (1.0, 7.0):
        v = quad(lambda t: (1 - np.exp(-2 * th * t)) / (2 * th), 0, T)[0]
        check("ES", close(v, T / (2 * th) - (1 - np.exp(-2 * th * T)) / (4 * th**2), 1e-6 * max(1, abs(v))))
        if th < 0:
            a = -th
            check("ES neg", close(v, (np.exp(2 * a * T) - 1 - 2 * a * T) / (4 * a**2), 1e-6 * v))

# 例 tanh: 情報量 1/3、例題の区間
I = quad(lambda x: np.tanh(x) ** 2 * 0.5 / np.cosh(x) ** 2, -40, 40)[0]
check("tanh info", close(I, 1 / 3))
th = 124 / 128
check("reidai", close(th, 0.969, 5e-4) and close(1.96 / np.sqrt(128), 0.173, 5e-4))
check("reidai ci", close(th - 0.173, 0.80, 5e-3) and close(th + 0.173, 1.14, 5e-3))
check("reidai sd", close(np.sqrt(3 / 400), 0.087, 5e-4))

# 例題: 2つの母数の観測期間
theta, sig, target = 0.5, 1.0, 0.1
check("design mu", close((sig / (theta * target)) ** 2, 400) and close(sig / (theta * np.sqrt(400)), target))
check("design theta", close(2 * theta / target**2, 100) and close(np.sqrt(2 * theta / 100), target))

# 反例 escape: 2つの根
for w in (0.05, 0.3, 0.49):
    r = np.sort(np.roots([w, -1, w]).real)
    check("escape roots", r[0] < 1 < r[1] and close(r[0] * r[1], 1))
    check("escape value", close(r / (1 + r**2), w))


def gamma_moment(k, q, rate):
    logc = q * np.log(rate) - np.sum(np.log(np.arange(1, int(q))))  # 整数の q
    f = lambda x: x**k * np.exp(logc + (q - 1) * np.log(x) - rate * x)
    return quad(f, 1e-300, np.inf, limit=200)[0]


# CIR: E[1/X] と逆行列、時間平均の分散
for kappa, m, sig in ((1.0, 2.0, 1.0), (2.0, 1.5, 1.0), (0.5, 3.0, 1.0)):
    a = kappa * m
    q, rate = 2 * a / sig**2, 2 * kappa / sig**2
    inv1 = gamma_moment(-1, q, rate)
    check("E1/X", close(inv1, 2 * kappa / (2 * a - sig**2), 1e-7))
    Imat = np.array([[inv1, -1], [-1, m]]) / sig**2
    Iinv = np.array([[m * (2 * a - sig**2), 2 * a - sig**2], [2 * a - sig**2, 2 * kappa]])
    check("CIR inverse", close(Imat @ Iinv, np.eye(2), 1e-6))
    # デルタ法で m = a/kappa
    d = np.array([1 / kappa, -a / kappa**2])
    check("CIR m var", close(d @ Iinv @ d, sig**2 * m / kappa**2))
    T = 2000.0
    v = 2 / T**2 * quad(lambda t: (T - t) * m * sig**2 / (2 * kappa) * np.exp(-kappa * t), 0, T, points=[5, 20])[0]
    check("time average", close(T * v, sig**2 * m / kappa**2, 2e-3 * sig**2 * m / kappa**2))

# 2つの母数の OU: デルタ法
for theta, mu, sig in ((1.0, 0.5, 0.7), (2.0, -1.0, 1.3)):
    Ia = np.array([[1, -mu], [-mu, mu**2 + sig**2 / (2 * theta)]]) / sig**2
    cov = np.linalg.inv(Ia)
    check("OU inverse", close(cov, [[2 * theta * mu**2 + sig**2, 2 * theta * mu], [2 * theta * mu, 2 * theta]]))
    Dg = np.array([[0, 1], [1 / theta, -mu / theta]])  # (theta, mu) を (a, theta) で微分
    check("OU delta", close(Dg @ cov @ Dg.T, np.diag([2 * theta, sig**2 / theta**2])))

# 誤ったモデルの例
mu, ex, ex2 = 1.0, 1.0, 1.5
I1, pgb = ex2, ex2 - mu * ex
ts = pgb / I1
check("miss theta*", close(ts, 1 / 3))
x, w = np.polynomial.hermite_e.hermegauss(40)
X, w = mu + x * np.sqrt(0.5), w / w.sum()
g = -X
e = (mu - X) - ts * g
phi1 = 2 / 3 * X - 1 / 3
check("poisson", close((mu - X) * phi1 + 0.5 * 2 / 3, -g * e))
V = w @ (g + phi1) ** 2
check("miss V", close(V, 0.5) and close(V / I1**2, 2 / 9))
corr = (w @ (g * phi1)) / np.sqrt((w @ g**2) * (w @ phi1**2))
check("miss corr", close(corr, -2 * np.sqrt(2) / 3))
check("miss parts", close(w @ g**2, 1.5) and close(w @ phi1**2, 1 / 3) and close(2 * (w @ (g * phi1)), -4 / 3))

# 相対エントロピー: x0=0 の例
for T in (0.5, 3.0, 20.0):
    v = 0.5 * quad(lambda t: (1 - np.exp(-2 * t)) / 2, 0, T)[0]
    check("KL x0", close(v, T / 4 - (1 - np.exp(-2 * T)) / 8))
# 演習 B3
for t0, t1 in ((1.0, 2.5), (2.0, 0.7)):
    v0, v1 = 1 / (2 * t0), 1 / (2 * t1)
    p0 = lambda y: np.exp(-y**2 / (2 * v0)) / np.sqrt(2 * np.pi * v0)
    kl0 = quad(lambda y: p0(y) * (-y**2 / (2 * v0) + y**2 / (2 * v1) + 0.5 * np.log(v1 / v0)), -12, 12)[0]
    check("B3 initial", close(kl0, 0.5 * (t1 / t0 - 1 - np.log(t1 / t0))))
    check("B3 rate", close(0.5 * (t1 - t0) ** 2 * quad(lambda y: y**2 * p0(y), -12, 12)[0], (t1 - t0) ** 2 / (4 * t0)))


# 偏り: E theta_hat = sigma^2 T E[1/S] / 2（定常な出発では E X0^2/S = E X_T^2/S）
def laplace(theta, u, T, sig):
    gam = np.sqrt(theta**2 + 2 * u * sig**2)
    c = (theta - gam) / (2 * sig**2)
    v = sig**2 * (1 - np.exp(-2 * gam * T)) / (2 * gam)
    w_ = 1 + 2 * c * v
    k = c * (1 - np.exp(-2 * gam * T) / w_)
    s0 = sig**2 / (2 * theta)
    return np.exp(-(gam - theta) * T / 2) / np.sqrt(w_ * (1 - 2 * k * s0)), w_, k, gam


for theta in (0.3, 1.0, 4.0):
    for u in (0.0, 0.01, 1.0, 50.0):
        for T in (0.2, 3.0, 40.0):
            F, w_, k, gam = laplace(theta, u, T, 0.7)
            check("F bound", w_ >= (gam + theta) / (2 * gam) - 1e-12 and k <= 1e-12
                  and F <= np.sqrt(2) * np.exp(-(gam - theta) * T / 2) + 1e-12)
for T, ref in ((20, 0.0975), (100, 0.0199), (500, 0.0040)):
    m = 0.7**2 * T / 2
    ES1 = quad(lambda z: laplace(1.0, z / m, T, 0.7)[0], 0, np.inf, limit=400)[0] / m
    bias = 0.7**2 * T * ES1 / 2 - 1
    print(f"bias T={T}: {bias:.5f}  2/T={2 / T:.5f}")
    check("bias", close(bias, ref, 1e-4) and abs(bias - 2 / T) <= 2 * T**-1.5)

# 演習 A1
G = np.array([[100, -50], [-50, 75]], float)
c = np.array([0.7 - 0.2, -(0.7**2 - 0.2**2 - 100) / 2])
hat = np.linalg.solve(G, c)
check("A1", close(c, [0.5, 49.775]) and close(hat, [0.505, 1.000], 1e-3) and close(hat[0] / hat[1], 0.505, 1e-3))
Gi = np.linalg.inv(G)
check("A1 se", close(np.sqrt(Gi[1, 1]), 0.141, 5e-4) and close(1.96 * np.sqrt(Gi[1, 1]), 0.277, 5e-4)
      and close(1 / (hat[1] * 10), 0.100, 5e-4))
# 演習 A2
check("A2", close(2 / 200, 0.1**2) and close(np.sqrt(1 * 2 / (1 * 200)), 0.1))
# 演習 B2
for T in (1.0, 10.0):
    check("B2", close((0.5 + 0.5 - 2 * np.exp(-T) / 2) / T**2, (1 - np.exp(-T)) / T**2))

# 畳み込み定理の指数の恒等式
rng = np.random.default_rng(20261231)
for _ in range(20):
    A = rng.standard_normal((3, 3))
    Im = A @ A.T + np.eye(3)
    Ii = np.linalg.inv(Im)
    t, s = rng.standard_normal(3), rng.standard_normal(3)
    u = 1j * (s - Ii @ t)
    lhs = 1j * t @ u + 0.5 * u @ Im @ u
    check("conv", close(lhs, 0.5 * t @ Ii @ t - 0.5 * s @ Im @ s, 1e-9))

# 表の後の比
check("ratios", 6 <= 16.7 / 2.7 and 37.8 / 2.7 <= 15 and 22.5 / 1.48 <= 15.3)

# Poisson 方程式の解の式（誤ったモデルの例）
for xx in (-0.5, 1.0, 2.5):
    pdens = lambda y: np.exp(-(y - 1) ** 2) / np.sqrt(np.pi)
    num = quad(lambda y: -y * ((1 - y) + y / 3) * pdens(y), -12, xx)[0]
    check("poisson formula", close(-2 * num / pdens(xx), 2 / 3 * xx - 1 / 3, 1e-7))

# 非線形の漸近正規性の例: 余りの評価
for th0 in (-0.6, 0.0, 0.7):
    for v in (-0.2, 0.05, 0.3):
        y = np.linspace(-5, 5, 201)
        rho = (np.tanh((th0 + v) * y) - np.tanh(th0 * y) - v * y / np.cosh(th0 * y) ** 2) / v**2
        check("rho bound", np.all(np.abs(rho) <= y**2 + 1e-9))

# 双安定な系
SIG = 0.35


def mom(eta, lo, hi, k):
    V = lambda y: 2 * (eta * y + y * y / 2 - y**4 / 4) / SIG**2
    f = lambda y: y**k * np.exp(V(y) - V(1.0))
    return quad(f, lo, hi, limit=300, points=[p for p in (-1, 0, 1) if lo < p < hi])[0]


rows = []
for eta in (0.0, 0.1, 0.2):
    top = float(sorted(np.roots([-1, 0, 1, eta]).real)[1])
    v2, v3, mass = [], [], None
    for lo, hi in ((-4, 4), (top, 4), (-4, top)):
        Z = mom(eta, lo, hi, 0)
        M = [mom(eta, lo, hi, k) / Z for k in range(7)]
        I3 = np.array([[1, M[1], -M[3]], [M[1], M[2], -M[4]], [-M[3], -M[4], M[6]]]) / SIG**2
        v2.append(np.linalg.inv(I3[1:, 1:])[0, 0])
        v3.append(np.linalg.inv(I3)[1, 1])
        if lo == top:
            mass = Z / mom(eta, -4, 4, 0)
        if eta == 0:
            if lo == -4 and hi == 4:
                full = M
                check("moment id", close(M[4], M[2] + SIG**2 / 2, 1e-8)
                      and close(M[6], M[4] + 1.5 * SIG**2 * M[2], 1e-8))
            else:
                check("symmetric", close([M[2], M[4], M[6]], [full[2], full[4], full[6]], 1e-8))
            if lo == top:
                check("one well mean", close(M[1], 0.93, 5e-3))
    rows.append([eta, mass, *v2, *v3])
    pos = mom(eta, 0, 4, 0) / mom(eta, -4, 4, 0)
    print(f"eta={eta}: x_b={top:.4f}  pi(X>x_b)={mass:.4f}  pi(X>0)={pos:.4f}")
    check("x_b", close(top, {0.0: 0.0, 0.1: -0.101, 0.2: -0.209}[eta], 5e-4))
    print("row", np.round(rows[-1], 3).tolist())

def g3(v):
    return f"{v:.2f}" if v < 2 else f"{v:.1f}"


fmt = lambda r: (f"${r[0]:g}$ & ${r[1]:.3f}$ & ${r[2]:.2f}$ & ${r[3]:.2f}$ & ${r[4]:.2f}$ & "
                 f"${g3(r[5])}$ & ${r[6]:.1f}$ & ${r[7]:.1f}$ \\\\")
TABLE = "\n".join(fmt(r) for r in rows)
print(TABLE)
check("values", close(rows[0][2], 1.48, 5e-3) and close(rows[0][6], 22.5, 5e-2) and close(rows[1][2], 1.54, 5e-3)
      and close(rows[1][4], 1.42, 5e-3))
TK = np.sqrt(2) * np.pi * np.exp(1 / (2 * SIG**2))
check("Kramers", 255 < TK < 265)


def mean_passage(start=1.0, end=-1.0):
    """E_start[end に着く時刻] = int_end^start s'(y) int_y^inf m(dz) dy。"""
    expo = lambda y: 2 * (y * y / 2 - y**4 / 4) / SIG**2
    inner = lambda y: quad(lambda z: np.exp(expo(z) - expo(y)), y, 4, limit=300,
                           points=[p for p in (0.0, 1.0) if p > y] or None)[0]
    return 2 / SIG**2 * quad(inner, end, start, limit=300, points=[0.0])[0]


T1 = mean_passage()
print(f"mean passage {T1:.1f}, Kramers {TK:.1f}")
check("passage", 295 < T1 < 305 and 1.1 < T1 / TK < 1.2)

# 本文の表の行と一致すること
import pathlib

tex = (pathlib.Path(__file__).resolve().parent.parent / "parts" / "ch02.tex").read_text(encoding="utf-8")
check("table in tex", TABLE in tex)

if FAIL:
    print("FAILED", sorted(set(FAIL)))
    sys.exit(1)
print("all checks passed")
