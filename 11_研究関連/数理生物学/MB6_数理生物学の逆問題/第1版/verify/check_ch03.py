"""第3章と解答の数値・恒等式の検算（乱数は使わない）。失敗すれば非0で終了する。"""
import numpy as np
from mpmath import mp, mpf, matrix, exp as mexp, det
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares, minimize_scalar

mp.dps = 60


def close(a, b, tol=1e-6):
    assert abs(a - b) <= tol * max(1.0, abs(b)), (a, b)


def num_jac(fun, th, h=1e-6):
    th = np.array(th, float)
    cols = []
    for j in range(len(th)):
        e = np.zeros_like(th)
        e[j] = h * max(1, abs(th[j]))
        cols.append((fun(th + e) - fun(th - e)) / (2 * e[j]))
    return np.array(cols).T


# 感度の方程式（数値解）と閉じた式
s, k = 2.0, 0.7
rhs = lambda t, v: [s - k * v[0], -k * v[1] + 1, -k * v[2] - v[0]]
sol = solve_ivp(rhs, (0, 3), [0, 0, 0], rtol=1e-11, atol=1e-13)
m, Zs, Zk = sol.y[:, -1]
close(Zs, (1 - np.exp(-3 * k)) / k)
close(Zk, -s / k**2 * (1 - np.exp(-3 * k)) + s / k * 3 * np.exp(-3 * k))
fm = lambda th: np.array([th[0] / th[1] * (1 - np.exp(-3 * th[1]))])
for a, b in zip(num_jac(fm, [s, k])[0], [Zs, Zk]):
    close(a, b)

# 2時点の設計：行列式と逆行列の対角
for A, k, T in [(1.0, 0.3, 1.0), (10.8, 0.18, 1.0), (2.0, 1.5, 0.7)]:
    z = np.exp(-k * T)
    f = lambda th: th[0] * (1 - np.exp(-th[1] * T * np.array([1, 2])))
    X = num_jac(f, [A, k])
    close(np.linalg.det(X), -A * T * z * (1 - z) ** 2, 1e-5)
    Iinv = np.linalg.inv(X.T @ X)
    close(Iinv[1, 1], (1 + (1 + z) ** 2) / (A * T * z * (1 - z)) ** 2, 1e-5)
    close(Iinv[0, 0], (1 + 4 * z * z) / (1 - z) ** 4, 1e-5)
F = lambda u: np.sqrt(1 + (1 + np.exp(-u)) ** 2) / (u * np.exp(-u) * (1 - np.exp(-u)))
uopt = minimize_scalar(F, bounds=(0.05, 6), method="bounded").x
print("optimal u=kT:", round(uopt, 3))
assert abs(uopt - 1.57) < 0.01
# u が小さいとき両方の相対誤差は sqrt5/u^2
u = 1e-3
z = np.exp(-u)
close(np.sqrt(1 + (1 + z) ** 2) / (z * (1 - z)) * u, np.sqrt(5), 1e-2)  # sqrt(I^-1_kk)/k = sqrt5 sigma/(A u^2)
close(np.sqrt(1 + 4 * z * z) / (1 - z) ** 2 * u**2, np.sqrt(5), 1e-2)


# 例題（閉じる区間と開く区間）：A を数値で消した尤離度の総当たりと比べる
def d_brute(k, Y, sig, T=1.0):
    g = 1 - np.exp(-k * T * np.array([1, 2]))
    r = least_squares(lambda a: (Y - a[0] * g) / sig, [Y[0] / g[0]]).fun
    return float(r @ r)


def roots(Y, sig, q=3.84):
    c = q * sig**2
    return np.sort(np.roots([Y[0] ** 2 - c, -2 * Y[0] * Y[1], Y[1] ** 2 - c]))


Y = np.array([1.8, 3.3])
r1, r2 = roots(Y, 0.1)
assert round(r1, 3) == 1.626 and round(r2, 3) == 2.085, (r1, r2)
assert round(-np.log(r1 - 1), 3) == 0.469
for k in (0.05, 0.3, -np.log(r1 - 1)):
    a = 1 + np.exp(-k)
    close(d_brute(k, Y, 0.1), (Y[1] - a * Y[0]) ** 2 / ((1 + a * a) * 0.01), 1e-6)
close(d_brute(-np.log(r1 - 1), Y, 0.1), 3.84, 1e-5)
se = 0.1 * np.sqrt(1 + (11 / 6) ** 2) / (10.8 * 5 / 36)
khat = np.log(1.2)
print("wald", round(se, 3), round(khat - 1.96 * se, 3), round(khat + 1.96 * se, 3))
assert round(se, 3) == 0.139 and round(khat - 1.96 * se, 2) == -0.09 and round(khat + 1.96 * se, 2) == 0.46
r1, r2 = roots(Y, 0.05)
assert (round(r1, 3), round(r2, 3)) == (1.725, 1.953), (r1, r2)
assert (round(-np.log(r2 - 1), 3), round(-np.log(r1 - 1), 3)) == (0.048, 0.322)

# 区間の開き方：単調性と端の極限
z = np.linspace(1e-6, 1 - 1e-6, 20001)
for A0, z0, d0, d1 in [(10, 0.5, 31.25, 29.17), (3, 0.2, 0.37, 4.76), (2, 0.5, 1.25, 1.17), (4, 0.5, 5.0, 4.67)]:
    Yv = A0 * np.array([1, z0, z0**2])
    V = np.stack([np.ones_like(z), z, z * z])
    d = Yv @ Yv - (Yv @ V) ** 2 / (V * V).sum(0)
    assert np.all(np.diff(d[z < z0]) < 0) and np.all(np.diff(d[z > z0]) > 0)
    close(d[0], A0**2 * z0**2 * (1 + z0**2), 1e-4)
    close(d[-1], 2 * A0**2 * (1 - z0) * (1 - z0**3) / 3, 1e-4)
    assert abs(d[0] - d0) < 0.006 and abs(d[-1] - d1) < 0.006, (d[0], d[-1])
# 因数分解の恒等式
for a in (0.1, 0.5, 0.9):
    for x in (0.0, 0.3, 0.8, 2.0):
        lhs = a + (2 * a * a - 1) * x + (a * a - 2) * x**3 - a * x**4
        close(lhs, -(x - a) * (a * x**3 + 2 * x * x + 2 * a * x + 1), 1e-12)


# 長時間の値 A のプロファイル
def dA(Aval, sig=0.1):
    zz = np.linspace(0, 1, 2_000_001)[1:-1]
    v = (Y[0] - Aval * (1 - zz)) ** 2 + (Y[1] - Aval * (1 - zz**2)) ** 2
    i = int(np.argmin(v))
    lo, hi = zz[max(i - 2, 0)], zz[min(i + 2, len(zz) - 1)]
    g = lambda x: (Y[0] - Aval * (1 - x)) ** 2 + (Y[1] - Aval * (1 - x * x)) ** 2
    return minimize_scalar(g, bounds=(lo, hi), method="bounded", options={"xatol": 1e-12}).fun / sig**2


vals = [dA(a) for a in (5, 10.8, 30, 100, 1000)]
print("d(A):", [round(v, 2) for v in vals])
assert abs(vals[0] - 4.74) < 0.01 and vals[1] < 1e-6
assert abs(vals[2] - 0.81) < 0.01 and abs(vals[3] - 1.47) < 0.01 and abs(vals[4] - 1.77) < 0.01
lo = [a for a in np.arange(4.5, 8, 0.02) if dA(a) <= 3.84][0]
print("A lower end:", round(float(lo), 2))
assert 5.0 < lo < 6.0
close((2 * 1.8 - 3.3) ** 2 / (5 * 0.01), 1.8)
assert abs(2 * Y[0] - Y[1]) / np.sqrt(5) < 0.1 * np.sqrt(3.84)


# 指数関数の和：合流型ファンデルモンドの式と eta^8
def Xsum(ts, A1, k1, A2, k2):
    return matrix([[mexp(-k1 * t), -A1 * t * mexp(-k1 * t), mexp(-k2 * t), -A2 * t * mexp(-k2 * t)] for t in ts])


A1, A2, k1, T = mpf(2), mpf(3), mpf("0.8"), mpf("0.6")
ts = [i * T for i in range(4)]
for eta in (mpf("0.5"), mpf("0.01")):
    w1, w2 = mexp(-k1 * T), mexp(-(k1 + eta) * T)
    close(float(abs(det(Xsum(ts, A1, k1, A2, k1 + eta))) / (A1 * A2 * T**2 * w1 * w2 * (w1 - w2) ** 4)), 1.0, 1e-12)
ts = [mpf(x) for x in ("0", "0.3", "0.9", "1.4", "2.2", "3")]
W = matrix([[(-t) ** j * mexp(-k1 * t) for j in range(4)] for t in ts])
lim = A1**2 * A2**2 * det(W.T * W) / 144
for eta in (mpf("1e-3"), mpf("1e-5")):
    X = Xsum(ts, A1, k1, A2, k1 + eta)
    ratio = float(det(X.T * X) / (lim * eta**8))
    assert abs(ratio - 1) < 20 * float(eta), ratio

# 固有値の表
t = np.linspace(0, 5, 21)
rows = []
for mm in (1, 2, 3, 4):
    rates = 2.0 ** np.arange(mm)
    cols = [c for r in rates for c in (np.exp(-r * t), -r * t * np.exp(-r * t))]  # log A, log k (A=1)
    sv = np.linalg.svd(np.array(cols).T, compute_uv=False)
    rows.append((mm, sv[0] ** 2, sv[-1] ** 2, (sv[0] / sv[-1]) ** 2))
for r in rows:
    print("m=%d max=%.3g min=%.3g ratio=%.3g" % r)
table = [(3.02, 0.523, 5.77), (4.63, 2.99e-4, 1.55e4), (5.53, 7.09e-6, 7.8e5), (6.17, 1.37e-7, 4.5e7)]
for (mm, a, b, c), (ta, tb, tc) in zip(rows, table):
    assert abs(a / ta - 1) < 0.05 and abs(b / tb - 1) < 0.05 and abs(c / tc - 1) < 0.05, (mm, a, b, c)

# 合同変換、固有値の指定、R の不変性、C2
I = np.array([[4.0, 3], [3, 4]])
w, V = np.linalg.eigh(I)
J = V @ np.diag(w**-0.5) @ V.T @ np.diag(np.sqrt([7.0, 0.01]))
assert np.allclose(J.T @ I @ J, np.diag([7, 0.01]))
J = np.diag([1, 0.1])
assert np.allclose(J.T @ I @ J, [[4, 0.3], [0.3, 0.04]])
corr = lambda M: M / np.sqrt(np.outer(np.diag(M), np.diag(M)))
assert np.allclose(corr(J.T @ I @ J), corr(I)) and np.isclose(corr(I)[0, 1], 0.75)
assert np.allclose(np.linalg.eigvalsh(I), [1, 7])
for rho in (0.75, -0.4):
    kap = [np.linalg.cond(np.array([[1, c * rho], [c * rho, c * c]])) for c in np.linspace(0.2, 5, 4801)]
    close(min(kap), (1 + abs(rho)) / (1 - abs(rho)), 1e-5)

# 速い変数の消去
for r, sv_, de, ga in [(2.0, 3.0, 10.0, 1.0), (1.0, 1.0, 0.5, 2.0)]:
    tt = np.linspace(0, 20, 400)
    sol = solve_ivp(lambda t, v: [sv_ - de * v[0], r * v[0] - ga * v[1], r * sv_ / de - ga * v[2]],
                    (0, 20), [0, 0, 0], t_eval=tt, rtol=1e-11, atol=1e-13)
    e = sol.y[2] - sol.y[1]
    assert e.min() > -1e-9 and e.max() <= r * sv_ / de**2 + 1e-9
    closed = r * sv_ * (1 / (de * ga) + np.exp(-de * tt) / (de * (de - ga)) + np.exp(-ga * tt) / (ga * (ga - de)))
    assert np.allclose(closed, sol.y[1], atol=1e-7)

# 演習 A1, A3, B1, B3, B4
A, k, T = 3.0, 0.8, 1.3
X = num_jac(lambda th: th[0] * np.exp(-th[1] * np.array([0, T])), [A, k])
close(np.linalg.inv(X.T @ X)[1, 1], (1 + np.exp(2 * k * T)) / (A * T) ** 2, 1e-6)
r1, r2 = roots(np.array([2.0, 3.0]), 0.1)
print("B1", r1, r2, -np.log(r2 - 1), -np.log(r1 - 1))
assert (round(r1, 3), round(r2, 3)) == (1.336, 1.693) or (round(r1, 4), round(r2, 4)) == (1.3365, 1.6926)
assert abs(-np.log(r2 - 1) - 0.367) < 1e-3 and abs(-np.log(r1 - 1) - 1.089) < 1e-3
V_, K, S1, S2 = 2.0, 1.5, 0.4, 3.0
X = num_jac(lambda th: th[0] * np.array([S1, S2]) / (th[1] + np.array([S1, S2])), [V_, K])
close(np.linalg.det(X), V_ * S1 * S2 * (S2 - S1) / ((K + S1) ** 2 * (K + S2) ** 2), 1e-6)
k1, k2, T = 0.4, 1.1, 0.9
w1, w2 = np.exp(-k1 * T), np.exp(-k2 * T)
X = num_jac(lambda th: np.array([np.exp(-th[0] * t) + np.exp(-th[1] * t) for t in (T, 2 * T)]), [k1, k2])
close(np.linalg.det(X), 2 * T**2 * w1 * w2 * (w2 - w1), 1e-6)
# 本文の追加の数値
tt = np.arange(1, 9) / 10
X = np.array([10 * (1 - np.exp(-0.5 * tt)), 10 * tt * 0.5 * np.exp(-0.5 * tt)]).T
I = X.T @ X / 0.05**2
assert np.allclose(I, [[15028, 12820], [12820, 10958]], rtol=1e-4)
w, v = np.linalg.eigh(I)
assert abs(w[1] / 2.6e4 - 1) < 0.01 and abs(w[0] - 12.7) < 0.1 and np.allclose(np.abs(v[:, 0]), [0.649, 0.761], atol=1e-3)
C = np.linalg.inv(I)
assert np.allclose(np.sqrt(np.diag(C)), [0.182, 0.214], atol=1e-3) and np.allclose(1 / np.sqrt(np.diag(I)), [0.0082, 0.0096], atol=1e-4)
for tau, sd in ((0.4, 0.0244), (3.0, 0.704), (1e9, 1.824)):
    g = np.array([10 * (1 - np.exp(-0.5 * tau)), 10 * tau * 0.5 * np.exp(-0.5 * tau) if tau < 1e6 else 0.0])
    close(np.sqrt(g @ C @ g), sd, 1e-3)
for k2, sds in ((2.0, [0.385, 0.123, 0.383, 0.320]), (1.2, [20.26, 1.795, 20.26, 2.30])):
    t_ = np.linspace(0, 5, 21)
    X = np.array([np.exp(-t_), -t_ * np.exp(-t_), np.exp(-k2 * t_), -t_ * np.exp(-k2 * t_)]).T
    assert np.allclose(np.sqrt(np.diag(np.linalg.inv(X.T @ X / 0.01**2))), sds, rtol=5e-3)
assert abs(d_brute(0.1, Y, 0.1) - 0.358) < 1e-3
g = 10.8 * (1 - np.exp(-0.1 * np.array([1, 2])))
assert abs(((Y - g) ** 2).sum() / 0.01 - 239.8) < 0.1
close(0.005 * (1 + 0.2 + 0.2 * 4), 0.01)
for u_, v_ in ((0.2, 1.40), (0.5, 0.32), (1.57, 0.12), (3.0, 0.20)):
    assert abs(F(u_) * 0.02 - v_) < 0.006, (u_, F(u_) * 0.02)
a1, a2, e1, e2 = 2.0, 3.0, 0.3, -0.4
Mm = lambda th: np.array([th[0] * th[1] ** i + th[2] * th[3] ** i for i in range(4)])
close(abs(np.linalg.det(num_jac(Mm, [a1, e1, a2, e2]))), a1 * a2 * (e1 - e2) ** 4, 1e-6)

# 低い次数の量と速さの和の下限（3.8節）
t_ = np.linspace(0, 5, 21)
for B1, B2, s_sum, s_w in ((1, 1, 4.09, 0.0244), (1, 3, 2.56, 0.0121)):
    X = np.array([np.exp(-t_), -B1 * t_ * np.exp(-t_), np.exp(-1.2 * t_), -B2 * t_ * np.exp(-1.2 * t_)]).T
    C = 0.01**2 * np.linalg.inv(X.T @ X)
    w = (B1 * 1 + B2 * 1.2) / (B1 + B2)
    for g, sd in (([0, 1, 0, 1], s_sum), ([(1 - w) / (B1 + B2), B1 / (B1 + B2), (1.2 - w) / (B1 + B2), B2 / (B1 + B2)], s_w), ([1, 0, 1, 0], 0.00948)):
        g = np.array(g, float)
        close(np.sqrt(g @ C @ g) / sd, 1.0, 5e-3)

# 演習 C1(3)：同じ時刻を r 回測るときの q/r（m=3, p=1 の上側5%点）は m=3 に近づく
from scipy.stats import chi2

qr = [chi2.ppf(0.95, 3 * r - 1) / r for r in (1, 10, 100, 10000)]
assert np.allclose(qr, [5.99, 4.26, 3.40, 3.04], atol=0.006), qr

# テレグラフモデルの2階の差（3.11節）
kon, bbar = 0.7, 4.0
for koff in (3.0, 50.0, 1e4):
    rho_, S = bbar * koff, kon + koff
    rj = [rho_ * (kon + j) / (S + j) for j in range(3)]
    D = 2 * rj[1] - rj[0] - rj[2]
    close(D / (2 * rho_ * koff / (S * (S + 1) * (S + 2))), 1.0, 1e-6 if koff < 100 else 1e-3)
close(D / (2 * bbar / koff), 1.0, 1e-3)


# κ_off を変えても κ_on と bbar を取り直せば m1, m2 は一致し、r3 だけがずれる（3.11節）
def tele_r(a, b, koff):
    return [b * koff * (a + j) / (a + koff + j) for j in range(3)]


a0, b0 = 1.0, 1.0
for koff1, koff2 in ((10.0, 20.0), (100.0, 200.0), (1000.0, 3000.0), (5.0, 0.5)):
    r = tele_r(a0, b0, koff1)
    c = r[1] / r[0] - 1
    # c = koff2 / (a (a + koff2 + 1)) の正の根
    a2 = (-(koff2 + 1) + np.sqrt((koff2 + 1) ** 2 + 4 * koff2 / c)) / 2
    b2 = r[0] * (a2 + koff2) / (a2 * koff2)
    q = tele_r(a2, b2, koff2)
    assert a2 > 0 and b2 > 0
    close(q[0], r[0], 1e-10)
    close(q[1], r[1], 1e-10)
    assert abs(q[2] - r[2]) > 0
    if koff1 >= 100:
        close((q[2] - r[2]) / (2 * b0 * (1 / koff1 - 1 / koff2)), 1.0, 0.1)
        print("r3 shift", koff1, koff2, q[2] - r[2], r[2])

# 外挿 y(t*) (t*>2T) の上からの抑え（命題の(b)）
for A_, k_ in ((1.0, 0.01), (10.0, 0.5), (3.0, 4.0)):
    m_ = lambda s: A_ * (1 - np.exp(-k_ * s))
    for ts_ in (2.5, 7.0, 100.0):
        assert m_(2.0) < m_(ts_) <= ts_ / 2.0 * m_(2.0)
print("check_ch03: all passed")
