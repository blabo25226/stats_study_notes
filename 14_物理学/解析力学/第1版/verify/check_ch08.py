"""第8章の本文と演習の数値・式・有限の反例の検算。乱数は使わない（数値実験は sim_ch08.py）。

使い方: python verify/check_ch08.py   （1つでも合わなければ AssertionError で非0終了）
本文と解答に書いた値を右辺に直接書き、独立に計算した値（格子の上の最大値、数値積分、記号計算など）と比べる。
"""
import itertools
import math

import numpy as np
import sympy as sp
from scipy.integrate import quad
from scipy.optimize import brentq, minimize, minimize_scalar
from scipy.stats import expon, poisson

G = 9.8


def near(x, y, rel=0.0, tol=0.0, name=""):
    assert abs(x - y) <= rel * abs(y) + tol, (name, x, y)


def conj(f, p, lo, hi, n=200001):
    """sup_v {p v - f(v)} を格子で求め、最大点の近くを細かく探し直す"""
    v = np.linspace(lo, hi, n)
    i = int(np.argmax(p * v - f(v)))
    w = np.linspace(v[max(i - 1, 0)], v[min(i + 1, n - 1)], 20001)
    return float(np.max(p * w - f(w)))


def pos(s):
    return np.maximum(s, 0.0)


# ---------- 8.1 動機 ----------
def motive():
    J = 6.0
    near(J**2 / (2 * 0.15), 120, tol=1e-9); near(J**2 / (2 * 15), 1.2, tol=1e-9)
    m, b, v = 60, 0.5, 1.5
    p, f = m * (v - b), m * (v - b) ** 2 / 2
    assert (p, f, p * v - f, b * p + p * p / (2 * m)) == (60, 30, 60, 60)
    k, F = 200, 1.0 * G
    x = F / k
    near(x, 0.049, tol=1e-12); near(F * x, 0.48, tol=5e-3); near(k * x * x / 2, 0.24, tol=5e-3)
    near(F * x - k * x * x / 2, 0.24, tol=5e-3); near(F * F / (2 * k), k * x * x / 2, tol=1e-12)
    # おもりを放したあとに摩擦で失われるエネルギー = W*(F)。減衰振動を直接に解いて確かめる
    from scipy.integrate import solve_ivp
    s = solve_ivp(lambda t, y: [y[1], F - k * y[0] - 3 * y[1], 3 * y[1] ** 2], (0, 30), [0, 0, 0], rtol=1e-10, atol=1e-12)
    near(s.y[2, -1], F * F / (2 * k), rel=1e-6)


# ---------- 8.2, 8.3 凸共役の例と反例 ----------
def conjugates():
    # 性質(4) ずらしと定数倍
    f = lambda v: v**4 / 4 + v**2
    for al, b, c, p in itertools.product((0.5, 2.0), (-1.0, 0.7), (0.3,), (-2.0, 0.4, 3.0)):
        near(conj(lambda v: al * f(v - b) + c, p, -10, 10), al * conj(f, p / al, -10, 10) + b * p - c, tol=1e-6)
    for p in (0.0, 0.3, 0.9, -0.6, 1.0):
        near(conj(lambda v: np.sqrt(1 + v * v), p, -3000, 3000), -math.sqrt(1 - p * p), tol=2e-4)
    assert conj(lambda v: np.sqrt(1 + v * v), 1.1, -1e4, 1e4) > 900  # |p|>1 では発散
    for p in (-2.0, -0.4, 0.0, 0.5, 1.7):
        near(conj(lambda v: pos(abs(v) - 1) ** 3 / 3, p, -6, 6), abs(p) + 2 / 3 * abs(p) ** 1.5, tol=1e-7)
        near(conj(lambda v: abs(v) + v * v / 2, p, -6, 6), pos(abs(p) - 1) ** 2 / 2, tol=1e-7)
    # 摩擦の例: f* の微分が速さになる
    mu, ga = 1.5, 0.8
    fs = lambda F: pos(abs(F) - mu) ** 2 / (2 * ga)
    for F in (-3.0, -1.0, 0.7, 2.6):
        near(conj(lambda v: mu * abs(v) + ga * v * v / 2, F, -8, 8), fs(F), tol=1e-7)
        near((fs(F + 1e-6) - fs(F - 1e-6)) / 2e-6, math.copysign(pos(abs(F) - mu) / ga, F), tol=1e-6)
    # D^2 f* = (D^2 f)^{-1}（2変数、格子を使わずニュートン法で V を求める）
    x, y = sp.symbols("x y")
    F2 = x**4 / 4 + x**2 + x * y + y**2 + sp.exp(y)
    gr, he = sp.lambdify((x, y), [F2.diff(x), F2.diff(y)]), sp.lambdify((x, y), sp.hessian(F2, (x, y)))
    val = sp.lambdify((x, y), F2)

    def V(p):
        z = np.zeros(2)
        for _ in range(100):
            z = z - np.linalg.solve(np.array(he(*z), float), np.array(gr(*z), float) - p)
        return z
    p0, h = np.array([0.7, 1.9]), 1e-4
    fst = lambda p: p @ V(p) - val(*V(p))
    I = np.eye(2)
    H = np.array([[(fst(p0 + h * (I[i] + I[j])) - fst(p0 + h * (I[i] - I[j])) - fst(p0 - h * (I[i] - I[j]))
                    + fst(p0 - h * (I[i] + I[j]))) / (4 * h * h) for j in range(2)] for i in range(2)])
    assert np.allclose(H, np.linalg.inv(np.array(he(*V(p0)), float)), atol=1e-5)
    assert np.allclose([(fst(p0 + h * I[i]) - fst(p0 - h * I[i])) / (2 * h) for i in range(2)], V(p0), atol=1e-6)
    # ばねの付いた質点
    m, k, X, P, v = sp.symbols("m k x p v", positive=True)
    L = m * v**2 / 2 - k * X**2 / 2
    sol = sp.solve(L.diff(v) - P, v)[0]
    Hm = sp.simplify((P * v - L).subs(v, sol))
    assert sp.simplify(Hm - P**2 / (2 * m) - k * X**2 / 2) == 0
    assert sp.simplify(Hm.diff(X) + L.diff(X)) == 0 and sp.simplify(Hm.diff(P) - sol) == 0


# ---------- 8.4 2次関数 ----------
def quadratics():
    p1, p2, v1, v2, b1, b2, a11, a12, a22 = sp.symbols("p1 p2 v1 v2 b1 b2 a11 a12 a22")
    p, v, b, a = sp.Matrix([p1, p2]), sp.Matrix([v1, v2]), sp.Matrix([b1, b2]), sp.Matrix([[a11, a12], [a12, a22]])
    y = v - b
    lhs = p.dot(v) - (y.T * a.inv() * y)[0] / 2
    z = y - a * p
    assert sp.simplify(lhs - (b.dot(p) + p.dot(a * p) / 2 - (z.T * a.inv() * z)[0] / 2)) == 0
    # 退化した場合: 最小ノルムの u、一般逆行列、格子の外での発散
    sg = np.array([[1.0, 0.5], [2.0, 1.0], [0.0, 1.0]]) @ np.array([[1.0, 2.0, 0.0], [0.0, 1.0, 1.0]])  # 3x3 で階数 2
    A, bb = sg @ sg.T, np.array([0.3, -1.0, 2.0])
    assert np.linalg.matrix_rank(A) == 2
    yv = sg @ np.array([0.4, -1.1, 0.8])
    u = np.linalg.lstsq(sg, yv, rcond=None)[0]
    near(u @ u / 2, yv @ np.linalg.pinv(A) @ yv / 2, tol=1e-10)
    r = minimize(lambda q: -(q @ (yv + bb) - bb @ q - q @ A @ q / 2), np.zeros(3), tol=1e-12)
    near(-r.fun, u @ u / 2, tol=1e-7)
    n0 = np.linalg.svd(A)[0][:, 2]
    assert abs(A @ n0).max() < 1e-12  # 核の向きに進むと上限が発散
    out = yv + 0.1 * n0
    assert (1e4 * n0) @ out - (1e4 * n0) @ A @ (1e4 * n0) / 2 > 900
    # 力で動かす質点
    m, k, ga, x, w, px, pw, F = sp.symbols("m k gamma x w p_x p_w F", positive=True)
    H = px * w - pw * (k * x + ga * w) / m + pw**2 / (2 * m**2)
    wd = -(k * x + ga * w) / m + F / m
    G2 = sp.simplify((pw * wd + px * w - H).subs(pw, m * F))  # q=(任意, mF)
    assert sp.simplify(G2 - (m * wd + k * x + ga * w) ** 2 / 2) == 0


# ---------- 8.5, 8.6 二重共役 ----------
def biconjugate():
    # (H3) を外す例: [-1,1] の上で 0、端で 1
    v = np.linspace(-1, 1, 2001); f = np.zeros_like(v); f[[0, -1]] = 1
    p = np.linspace(-1e4, 1e4, 4001)
    fs = np.array([np.max(q * v - f) for q in p])
    assert abs(fs - np.abs(p)).max() <= 1e-3 * 1e4 + 1e-9  # 格子の端の1つ内側まで（|p| の (1-1e-3) 倍以上）
    near(np.max(p * 1.0 - np.abs(p)), 0, tol=1e-12)  # f**(1)=0
    W = lambda x: (x * x - 1) ** 2 / 4
    assert W(0) == 0.25
    near(conj(W, 0.0, -3, 3), 0, tol=1e-9)
    h = 1e-5
    near((conj(W, h, -3, 3) - 0) / h, 1, tol=1e-4); near((0 - conj(W, -h, -3, 3)) / h, -1, tol=1e-4)  # 右微分 1、左微分 -1
    # E_2 と上界。W(±1+d)=(±2d+d^2)^2/4
    d = sp.symbols("d")
    for s in (1, -1):
        assert sp.expand(((s + d) ** 2 - 1) ** 2 / 4 - (2 * s * d + d**2) ** 2 / 4) == 0
    for N, val in ((1, 2.25), (4, 0.0791), (8, 0.0176), (32, 0.00101)):
        near((1 + 1 / (2 * N)) ** 2 / N**2, val, tol=6e-5 if N < 32 else 6e-6)
    x1 = brentq(lambda y: y**3 - y - 1, 1, 2)
    near(1.5 - (x1 - W(x1)), 0.3177, tol=5e-5); near(W(1.5), 0.3906, tol=5e-5)
    # 下半連続性を外す例、(d) から (a) が出ない例
    assert conj(lambda v: np.where(v == 0, 1.0, v * v / 2), 0.0, -1, 1) < 1e-9


# ---------- 8.7 統計 ----------
def stats():
    A = lambda t: np.exp(t)
    for eta in (0.2, 1.0, 3.5):
        near(conj(A, eta, -30, 5), eta * math.log(eta) - eta, tol=1e-7)
    near(conj(A, 0.0, -60, 5), 0, tol=1e-12); assert conj(A, -1.0, -500, 5) > 499
    for lam, x in ((1.0, 2.0), (2.5, 1.0)):
        near(conj(lambda t: lam * (np.exp(t) - 1), x, -30, 5), x * math.log(x / lam) - x + lam, tol=1e-7)
    near(2 * math.log(2) - 1, 0.386, tol=5e-4); near(0.5 - 1 / 6, 0.333, tol=5e-4)
    # 近似 (8.9): f=e^v を使い、誤差が q^4 で減ることを見る
    v0 = 0.4; k = c = math.exp(v0)
    fs = lambda p: p * math.log(p) - p
    e = [abs(fs(k + q) - (fs(k) + v0 * q + q * q / (2 * k) - c * q**3 / (6 * k**3))) for q in (0.1, 0.05)]
    near(math.log2(e[0] / e[1]), 4, tol=0.1)


# ---------- 演習 A, B ----------
def exercises_ab():
    m, v, b = 2.0, 3.0, 1.0
    assert (m * v, m * v * v / 2, m * v * v - m * v * v / 2, (m * v) ** 2 / (2 * m)) == (6, 9, 9, 9)
    p, f = m * (v - b), m * (v - b) ** 2 / 2
    assert (p, f, p * v - f, b * p + p * p / (2 * m)) == (4, 4, 8, 8)
    c, F = 4e4, 40.0
    x = (F / c) ** (1 / 3)
    near(x, 0.10, tol=1e-12); near(c * x**4 / 4, 1.0, tol=1e-9)
    Ws = 0.75 * c ** (-1 / 3) * F ** (4 / 3)
    near(Ws, 3.0, tol=1e-9); near(conj(lambda y: c * y**4 / 4, F, -1, 1), 3.0, tol=1e-8)
    f3 = lambda v: np.maximum(np.maximum(-v, 0), 2 * (v - 1))
    for q in (-1.0, -0.5, 0.0, 0.8, 2.0):
        near(conj(f3, q, -50, 50), max(0, q), tol=1e-6)
    assert conj(f3, 2.1, -500, 500) > 45 and conj(f3, -1.1, -500, 500) > 45
    near(conj(np.cos, 0.0, -10, 10), 1, tol=1e-9); assert conj(np.cos, 0.1, -1e4, 1e4) > 900
    # B1
    m, k = 0.5, 200.0
    p = m * G * math.sqrt(m / k)
    near(p, 0.245, tol=1e-9); near(p / m, 0.49, tol=1e-9)
    xe = m * G / k
    near(p * p / (2 * m) + k * xe**2 / 2 - m * G * xe, 0, tol=1e-12)
    # B2
    a, b = np.array([[2.0, 1], [1, 1]]), np.array([1.0, -1])
    f = lambda v: (v - b) @ np.linalg.inv(a) @ (v - b) / 2
    fs = lambda p: p[0] - p[1] + (2 * p[0] ** 2 + 2 * p[0] * p[1] + p[1] ** 2) / 2
    p = np.array([1.0, 1]); v = b + a @ p
    assert np.allclose(v, [4, 1]); near(f(v), 2.5, tol=1e-12); near(fs(p), 2.5, tol=1e-12); near(p @ v, 5, tol=1e-12)
    w = np.array([0.3, 2.0])
    near(f(w), ((w[0] - 1) ** 2 - 2 * (w[0] - 1) * (w[1] + 1) + 2 * (w[1] + 1) ** 2) / 2, tol=1e-12)
    a0 = np.outer([1, 2], [1, 2.0])
    for eps in (1e-3, 1e-6):
        q = lambda v: np.array(v) @ np.linalg.inv(a0 + eps * np.eye(2)) @ np.array(v) / 2
        near(q([1, 2]), 5 / (2 * (5 + eps)), rel=1e-6); near(q([2, -1]), 5 / (2 * eps), rel=1e-6)
    near(np.array([1, 2]) @ np.linalg.pinv(a0) @ np.array([1, 2]) / 2, 0.5, tol=1e-12)
    # B3
    lam = 1.7
    La = lambda t: math.log(quad(lambda x: lam * math.exp(-(lam - t) * x), 0, np.inf)[0])
    for t in (-2.0, 0.5, 1.2):
        near(La(t), -math.log(1 - t / lam), tol=1e-8)
    for x in (0.2, 1 / lam, 2.0):
        r = minimize_scalar(lambda t: -(t * x + math.log(1 - t / lam)), bounds=(-60, lam - 1e-9), method="bounded", options={"xatol": 1e-11})
        near(-r.fun, lam * x - 1 - math.log(lam * x), tol=1e-8)
    near(1 / expon(scale=1 / lam).var(), lam**2, tol=1e-9)
    near(0.5 - math.log(1.5), 0.0945, tol=5e-5); near(0.125 - 0.125 / 3, 0.0833, tol=5e-5)
    # B4
    k, d = 3.0, 0.7
    W = lambda x: np.minimum(k * (x - d) ** 2 / 2, k * (x + d) ** 2 / 2)
    for F in (-2.0, 0.0, 0.3, 1.9):
        near(conj(W, F, -5, 5), d * abs(F) + F * F / (2 * k), tol=1e-8)
    for N in (1, 2, 3):
        best = 0.0
        for X in np.linspace(-d, d, 13):
            formula = k / 2 * min((X - (2 * j - N) / N * d) ** 2 for j in range(N + 1))
            if N == 1:
                val = W(X)
            else:  # 残りの1個で平均を合わせる総当たり
                g = np.linspace(-2 * d, 2 * d, 561)
                grids = np.meshgrid(*[g] * (N - 1), indexing="ij")
                val = ((sum(W(z) for z in grids) + W(N * X - sum(grids))) / N).min()
            near(val, formula, tol=5e-5)
        for X in np.linspace(-d, d, 6 * N * 50 + 1):
            best = max(best, k / 2 * min((X - (2 * j - N) / N * d) ** 2 for j in range(N + 1)))
        near(best, k * d * d / (2 * N * N), rel=1e-9)
    # B5
    k1, k2, F = 200.0, 300.0, 12.0
    ks = 1 / (1 / k1 + 1 / k2)
    near(ks, 120, tol=1e-9); near(F / ks, 0.10, tol=1e-12); near(F * F / (2 * ks), 0.60, tol=1e-12)
    near(F / (k1 + k2), 0.024, tol=1e-12); near(F * F / (2 * (k1 + k2)), 0.144, tol=1e-12)
    k, d = 2.0, 0.6
    for x in (-1.5, 0.2, 0.9):
        x2 = np.linspace(-d, d, 100001)
        near(np.min(k * (x - x2) ** 2 / 2), k / 2 * float(pos(abs(x) - d)) ** 2, tol=1e-8)
    for F in (-1.0, 0.0, 2.0):
        near(conj(lambda x: k / 2 * pos(abs(x) - d) ** 2, F, -5, 5), F * F / (2 * k) + d * abs(F), tol=1e-8)


# ---------- 演習 C ----------
def exercises_c():
    # C1
    m, d, T, t, s = sp.symbols("m d T t s", positive=True)
    F = 6 * m * d / T**2 * (1 - 2 * t / T)
    w = sp.integrate(F.subs(t, s) / m, (s, 0, t)); x = sp.integrate(w.subs(t, s), (s, 0, t))
    assert sp.simplify(w.subs(t, T)) == 0 and sp.simplify(x.subs(t, T) - d) == 0
    assert sp.simplify(sp.integrate(t * F, (t, 0, T)) + m * d) == 0
    assert sp.simplify(sp.integrate(F**2, (t, 0, T)) / 2 - 6 * m**2 * d**2 / T**3) == 0
    pw, px = m * F, -m * F.diff(t)
    assert sp.simplify(px - 12 * m**2 * d / T**3) == 0
    H = sp.simplify(w * px + pw**2 / (2 * m**2))
    assert sp.simplify(H - 18 * m**2 * d**2 / T**4) == 0
    near(6 / 2.0**3, 0.75, tol=0); near(6 / 2.0**2, 1.5, tol=0)
    # C2
    near(2 * math.log(2) - 1, 0.3863, tol=5e-5); near(math.exp(-3.863), 0.0210, tol=5e-5)
    P = poisson(10).sf(19)
    near(P, 0.00345, tol=5e-6); near(math.exp(-3.863) / P, 6, tol=0.3)
    ex = 40 - 80 * 0.69315 - 6.220 / 2 - 1 / 960
    near(ex, -18.56, tol=5e-3); near(math.log(160 * math.pi), 6.220, tol=5e-4)
    assert math.lgamma(81) <= 0.5 * math.log(160 * math.pi) + 80 * math.log(80 / math.e) + 1 / 960
    assert poisson(40).sf(79) >= math.exp(ex - 0.005) > math.exp(-20)
    # C3
    W0 = lambda x: (x * x - 1) ** 2 / 4
    c = 0.35
    for F in (-0.6, 0.35, 1.2):
        near(conj(lambda x: W0(x) + c * x, F, -4, 4), conj(W0, F - c, -4, 4), tol=1e-9)
    near(quad(lambda x: x**3 - x, -1, 0)[0], 0.25, tol=1e-12); near(quad(lambda x: x**3 - x, 0, 1)[0], -0.25, tol=1e-12)
    # D1 の見積もり
    rho = sp.symbols("rho", positive=True); z = sp.symbols("z")
    assert sp.simplify(sp.integrate(sp.sqrt(2 * rho) * (1 - z**2) / 2, (z, -1, 1)) - sp.Rational(2, 3) * sp.sqrt(2 * rho)) == 0
    near(2 / 3 * math.sqrt(8), 1.886, tol=5e-4)


# ---------- 独立検証の指摘を受けて足した主張 ----------
def after_review():
    W = lambda x: (x * x - 1) ** 2 / 4
    # 8.1: pv-f は地面から見た運動エネルギーと m b^2/2 だけ違う
    m, b, v = 60, 0.5, 1.5
    near(m * (v - b) * v - m * (v - b) ** 2 / 2, m * v * v / 2 - m * b * b / 2, tol=1e-12)
    # 8.2: 糸
    near(conj(lambda x: 0 * x, -1.3, -0.7, 0.7), 0.7 * 1.3, tol=1e-12)
    # 8.2: x0 から放して最も低い所に落ち着くまでに失われるエネルギー = W(x0)+W*(F)-F x0（摩擦つきの運動を直接に解く）
    from scipy.integrate import solve_ivp
    k, F, x0 = 200.0, 9.8, 0.12
    s = solve_ivp(lambda t, y: [y[1], F - k * y[0] - 3 * y[1], 3 * y[1] ** 2], (0, 30), [x0, 0, 0], rtol=1e-10, atol=1e-12)
    near(s.y[2, -1], k * x0**2 / 2 + F * F / (2 * k) - F * x0, rel=1e-6)
    # 谷が2つあると、元の谷にとどまり、失われるエネルギーは W* に等しくない
    s = solve_ivp(lambda t, y: [y[1], 0.1 - (y[0] ** 3 - y[0]) - 3 * y[1], 3 * y[1] ** 2], (0, 100), [-1.0, 0, 0], rtol=1e-10, atol=1e-12)
    assert s.y[0, -1] < -0.9 and s.y[2, -1] < 0.01 < conj(W, 0.1, -3, 3)
    # 例8.13: f は仕事率と違う
    mu, ga, v = 10.0, 2.0, 1.5
    assert (mu * v + ga * v * v / 2, mu * v + ga * v * v) == (17.25, 19.5)
    # 系: 折れ目 -> 平らな部分。劣勾配の端の間で f*(p)=p v-f(v)。f=max(-v,0,2(v-1))+v^2/2、v=1 で劣勾配は [1,3]
    f = lambda v: np.maximum(np.maximum(-v, 0), 2 * (v - 1)) + v * v / 2
    for p in (1.0, 1.7, 3.0):
        near(conj(f, p, -10, 10), p - 0.5, tol=1e-8)
    assert conj(f, 3.3, -10, 10) > 3.3 - 0.5 + 1e-3 and conj(f, 0.7, -10, 10) > 0.7 - 0.5 + 1e-3
    # 平らな部分の傾きが dom f* の端にある例（演習8.3）。p=-1, 2 では半直線の全点で上限を達成し、その外では上限が発散する
    f3 = lambda v: max(-v, 0, 2 * (v - 1))
    for p, vs, val in ((-1, (0, -1, -7), 0), (2, (1, 2, 9), 2), (0, (0, 0.5, 1), 0)):
        assert all(p * v - f3(v) == val for v in vs) and max(p * v - f3(v) for v in range(-50, 51)) == val
    assert -1.1 * -1e6 - f3(-1e6) > 9e4 and 2.1 * 1e6 - f3(1e6) > 9e4
    # 凸でない関数の上に出た折れ目（演習8.8）は平らな部分を作らない: 2階差分が正
    g = lambda v: np.minimum((v - 1) ** 2 / 2, (v + 1) ** 2 / 2)
    for p in (-0.5, -0.1, 0.1, 0.5):
        assert conj(g, p + 0.05, -5, 5) + conj(g, p - 0.05, -5, 5) - 2 * conj(g, p, -5, 5) > 1e-3
    # 8.6: W' の極大値、力の単位 4 E_b / l_0
    x = sp.symbols("x")
    assert sp.simplify((x**3 - x).subs(x, -1 / sp.sqrt(3)) - 2 / (3 * sp.sqrt(3))) == 0
    near(2 / (3 * math.sqrt(3)), 0.385, tol=5e-4); near(4 * 1e-3 / 2e-3, 2.0, tol=1e-12)
    # 8.8: c=0 の例。正しい値 14、2次式 50、f'' は 1 から 13
    q4 = lambda v: v * v / 2 + v**4 / 4
    near(conj(q4, 10.0, -5, 5), 14, tol=1e-8); assert 10**2 / 2 == 50 and 1 + 3 * 2**2 == 13
    # c=0 のときの4次の項の割合 |f^(4)| q^2/(12 kappa^3) = q^2/2
    q = 0.05
    near((q * q / 2 - conj(q4, q, -1, 1)) / (q * q / 2), 6 * q * q / 12, rel=0.02)
    # 区間での評価: |f''/kappa-1|<=e なら誤差は2次の項の e/(1-e) 倍以下
    for q in (0.1, 0.3, 0.5):
        V = brentq(lambda v: v + v**3 - q, 0, 1); e = 3 * V * V
        assert e < 1 and abs(q * q / 2 - conj(q4, q, -2, 2)) <= e / (1 - e) * q * q / 2
    # 図8.6 右の2直線は壁 v=1.5 の上で交わる
    l1 = lambda v: 0.35 + (v + 1.6) * 0.65 / 4.6
    lt = lambda v: -0.235 + (v - 0.95) * (2.834 + 0.235) / (2.6 - 0.95)
    near(l1(1.5), 0.788, tol=1e-3); near(lt(1.5), l1(1.5), tol=1e-3)
    # 演習8.5(4): つり合いの位置を下向きと上向きに通る
    m, k = 0.5, 200.0
    om = math.sqrt(k / m)
    for t, sgn in ((math.pi / 2 / om, 1), (3 * math.pi / 2 / om, -1)):
        near(m * m * G / k * om * math.sin(om * t), sgn * 0.245, tol=1e-9)
        near(m * G / k * (1 - math.cos(om * t)), m * G / k, tol=1e-12)
    # 演習8.10: 速度の最大値 3d/(2T)
    near(max(6 * u * (1 - u) for u in np.linspace(0, 1, 1001)), 1.5, tol=1e-12)
    # 演習8.13: 差の2乗和の行列の固有値 2-2cos(j pi/N)
    N = 20
    D = np.diff(np.eye(N), axis=0)
    assert np.allclose(np.linalg.eigvalsh(D.T @ D), 2 - 2 * np.cos(np.arange(N) * np.pi / N), atol=1e-12)


if __name__ == "__main__":
    for f in (motive, conjugates, quadratics, biconjugate, stats, exercises_ab, exercises_c, after_review):
        f()
        print("OK", f.__name__)
    print("check_ch08: OK")
