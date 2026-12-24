"""第3章「熱方程式」の本文と解答に出る数値・恒等式・反例を assert で確かめる。

使い方: python verify/check_ch03.py          （不一致があれば AssertionError で非0終了）
        python verify/check_ch03.py figure   （検算に加えて、図 figs/ch03_schemes.pdf を作り直す）

乱数は使わない。恒等式は sympy、積分は scipy と mpmath、差分法は numpy で確かめる。
有限個の点・有限個の条件で調べるだけなので、一般の主張や極限の証明の代わりにはならない。

数値実験（決定論的。D=1、l=1、両端ディリクレ。合否の基準）
  実験1 時間刻みの次数：U0=sin(pi x)、N=20、t=0.1。空間だけを離散化した連立常微分方程式の厳密解と比べる。
        理論は、誤差が陰解法で dt^1、クランク・ニコルソン法で dt^2 に比例。dt=0.01/2^k (k=0..3) の両対数の傾きが
        理論値から 0.2 以内なら合格。
  実験2 空間刻みの次数：U0=sin(pi x)、陽解法、r=0.4 に固定、t=0.1、N=10,20,40,80。熱方程式の厳密解と比べる。
        理論は dx^2。傾きが 2±0.2 なら合格。
  実験3 不連続な初期値（(1/4,3/4) で 1）、N=50、t=0.02。陽解法は r=0.5 で値が [0,1] に収まり、r=0.51 で外へ出ること。
        r=10 では、陰解法は (0,1/2) で単調に増えるが、クランク・ニコルソン法は隣どうしの差の符号が入れ替わること
        （厳密解は単調に増える）。
        最初の2歩だけ陰解法にすると、最大誤差が 1/10 以下になること。
        実験3の設定（N、r、t）と 1/10 という基準は、試しの計算を見てから決めた。再現性の検査として使う。
"""
import math
import pathlib
import platform
import sys

import numpy as np
import scipy
import sympy as sp
from scipy.integrate import quad
from scipy.linalg import solve_banded
from scipy.special import erf
from scipy.stats import norm

HERE = pathlib.Path(__file__).resolve().parent
Phi, phi = norm.cdf, norm.pdf


def near(a, b, tol=1e-9):
    assert abs(a - b) <= tol, (a, b, tol)


def rd(a, s):
    """a を文字列 s と同じ桁に丸めると s になること。"""
    k = len(s.split(".")[1]) if "." in s else 0
    assert abs(a - float(s)) <= 0.5 * 10.0 ** -k * (1 + 1e-9), (a, s)


def K(x, t, D=1.0):
    return np.exp(-x * x / (4 * D * t)) / np.sqrt(4 * np.pi * D * t)


# ---------- 3.1、3.2節：熱核 ----------
def kernel():
    x, y, b = sp.symbols("x y b", real=True)
    t, D, tau, a = sp.symbols("t D tau alpha", positive=True)
    k = sp.exp(-x**2 / (4 * D * t)) / sp.sqrt(4 * sp.pi * D * t)
    heat = lambda u: sp.simplify(sp.diff(u, t) - D * sp.diff(u, x, 2))
    assert heat(k) == 0
    v = x / t * k                                         # 双極子
    assert heat(v) == 0 and sp.simplify(v + 2 * D * sp.diff(k, x)) == 0
    val = v.subs(x, sp.sqrt(2 * D * t))
    assert sp.simplify(val - 1 / (sp.sqrt(2 * sp.pi * sp.E) * t)) == 0
    h = (tau - t) ** sp.Rational(-1, 2) * sp.exp(x**2 / (4 * D * (tau - t)))
    assert sp.simplify(heat(h) / h) == 0                  # 一意性の証明で使う比較関数
    # n 次元（n=3）の熱核
    X = sp.symbols("x1:4", real=True)
    k3 = (4 * sp.pi * D * t) ** sp.Rational(-3, 2) * sp.exp(-sum(c**2 for c in X) / (4 * D * t))
    assert sp.simplify((sp.diff(k3, t) - D * sum(sp.diff(k3, c, 2) for c in X)) / k3) == 0
    # 平方完成 (a)
    beta = 1 - 4 * D * a * t
    lhs = -(x - y) ** 2 / (4 * D * t) + a * y**2
    rhs = -beta / (4 * D * t) * (y - x / beta) ** 2 + a * x**2 / beta
    assert sp.simplify(lhs - rhs) == 0
    w = sp.exp(a * x**2 / beta) / sp.sqrt(beta)
    assert sp.simplify(heat(w) / w) == 0
    for DD, tt in ((0.5, 0.3), (2.0, 0.07)):
        near(quad(lambda z: K(z, tt, DD), -np.inf, np.inf)[0], 1)
        near(quad(lambda z: z * z * K(z, tt, DD), -np.inf, np.inf)[0], 2 * DD * tt)
        s = 0.2
        near(quad(lambda z: K(0.7 - z, s, DD) * K(z, tt, DD), -np.inf, np.inf)[0], K(0.7, s + tt, DD))
        # 増大する初期値：|x|=0.4、alpha*4Dt<1
        al = 0.3 / (4 * DD * tt)
        near(quad(lambda z: K(0.4 - z, tt, DD) * math.exp(al * z * z), -30, 30, points=[0], limit=400)[0],
             0.7 ** -0.5 * math.exp(al * 0.16 / 0.7), 1e-7)
        # L^1 -> L^inf、|u_x| の定数
        near(quad(lambda z: abs(z) / (2 * DD * tt) * K(z, tt, DD), -np.inf, np.inf)[0], 1 / math.sqrt(math.pi * DD * tt))
        near(quad(lambda z: K(z, tt, DD) ** 2, -np.inf, np.inf)[0], (8 * math.pi * DD * tt) ** -0.5)
    # 跳びのある初期値：x=0 で 1/2、近づき方によって極限が違う
    near(Phi(0), 0.5)
    # 双極子の L^1 ノルム 2/sqrt(pi D t)*D ... = 2 sqrt(D/(pi t))
    DD, tt = 0.5, 0.3
    near(quad(lambda z: abs(z) / tt * K(z, tt, DD), -np.inf, np.inf)[0], 2 * math.sqrt(DD / (math.pi * tt)))
    # t を -t に替えた式（n=2）は、負の値をとり、絶対値は |x| とともに増える
    neg = lambda q: math.exp(q * q / (4 * DD * tt)) / (4 * math.pi * DD * -tt)
    assert neg(1.0) < 0 and abs(neg(3.0)) > abs(neg(1.0))
    print("3.1-3.2 ok")


# ---------- 3.3、3.4節 ----------
def images(sign, u0, x, t, D=1.0, ell=1.0, kk=range(-6, 7)):
    f = lambda y: sum(K(x - y + 2 * k * ell, t, D) + sign * K(x + y + 2 * k * ell, t, D) for k in kk) * u0(y)
    return quad(f, 0, ell, epsabs=1e-12, limit=300)[0]


def ibvp():
    # 奇関数・偶関数への延長：sin、cos の固有解と一致
    for x in (0.0, 0.2, 0.77, 1.0):
        for t in (0.02, 0.2):
            near(images(-1, lambda y: math.sin(math.pi * y), x, t), math.exp(-math.pi**2 * t) * math.sin(math.pi * x), 1e-9)
            near(images(1, lambda y: 2 + math.cos(math.pi * y), x, t), 2 + math.exp(-math.pi**2 * t) * math.cos(math.pi * x), 1e-9)
    # 両端で 0 の双極子の列（区間 (0,1)、D=1）
    v = lambda x, t: sum((x + 2 * k) / t * K(x + 2 * k, t) for k in range(-40, 41))
    for t in (1e-3, 1e-2, 0.1):
        near(v(0.0, t), 0, 1e-9); near(v(1.0, t), 0, 1e-9)
        h, e = 1e-3, 1e-5 * t
        x0 = 0.3
        ut = (v(x0, t + e) - v(x0, t - e)) / (2 * e)
        uxx = (v(x0 + h, t) - 2 * v(x0, t) + v(x0 - h, t)) / h**2
        assert abs(ut - uxx) <= 1e-2 * (1 + abs(ut)), (ut, uxx)
    assert all(v(x, 1e-5) < 1e-6 for x in (0.05, 0.3, 0.9))            # 各点では 0 に近づく
    for t in (1e-4, 1e-6):
        near(v(math.sqrt(2 * t), t) * t, 1 / math.sqrt(2 * math.pi * math.e), 1e-9)  # 角の近くで発散
    # 項別微分の優級数：第 k 項の t 微分、x の2階微分を C|k|^m exp(-((2|k|-1)l)^2/(4Dt2)) で抑える（l=D=1、m=5）
    y, q = sp.symbols("y q", positive=True)
    term = y / q * sp.exp(-y**2 / (4 * q)) / sp.sqrt(4 * sp.pi * q)
    ders = [sp.lambdify((y, q), sp.Abs(d)) for d in (sp.diff(term, q), sp.diff(term, y, 2))]
    t1, t2 = 0.05, 0.5
    ratio = lambda k: max(d(abs(z + 2 * k), w) / (abs(k) ** 5 * math.exp(-(2 * abs(k) - 1) ** 2 / (4 * t2)))
                          for d in ders for z in np.linspace(0, 1, 11) for w in np.linspace(t1, t2, 11))
    assert max(ratio(k) for k in range(-12, 13) if k) == max(ratio(k) for k in (-2, -1, 1, 2))
    # (H3) の符号を逆にした反例：u=e^{Dt}sin x は u_t=-D u_xx を満たし、内部で最大
    x, (t, D) = sp.symbols("x", real=True), sp.symbols("t D", positive=True)
    u = sp.exp(D * t) * sp.sin(x)
    assert sp.simplify(sp.diff(u, t) + D * sp.diff(u, x, 2)) == 0
    assert u.subs({x: sp.pi / 2, t: 1, D: 1}) > 1 and u.subs(x, 0) == 0 and u.subs(x, sp.pi) == 0
    # 角の両立条件が破れると極限が近づき方による：半直線の解 erf(x/sqrt(4Dt))
    x, c = sp.symbols("x c", real=True)
    t, D = sp.symbols("t D", positive=True)
    e = sp.erf(x / sp.sqrt(4 * D * t))
    assert sp.simplify(sp.diff(e, t) - D * sp.diff(e, x, 2)) == 0
    assert sp.simplify(e.subs(x, c * sp.sqrt(4 * D * t)) - sp.erf(c)) == 0
    # ロビン条件の符号（演習B2）：u=e^{D b^2 t} cosh(b(x-l/2))
    b, l = sp.symbols("b l", positive=True)
    u = sp.exp(D * b**2 * t) * sp.cosh(b * (x - l / 2))
    kap = -D * b * sp.tanh(b * l / 2)
    assert sp.simplify(sp.diff(u, t) - D * sp.diff(u, x, 2)) == 0
    assert sp.simplify((D * sp.diff(u, x) - kap * u).subs(x, 0).rewrite(sp.exp)) == 0
    assert sp.simplify((-D * sp.diff(u, x) - kap * u).subs(x, l).rewrite(sp.exp)) == 0
    print("3.3-3.4 ok")


# ---------- 3.5節：ポアンカレの不等式 ----------
def poincare():
    x, l = sp.symbols("x l", positive=True)
    c = sp.pi / l
    w = sp.Function("w")(x)
    lhs = (sp.diff(w, x) - c * sp.cot(c * x) * w) ** 2
    rhs = sp.diff(w, x) ** 2 - c**2 * w**2 - sp.diff(c * sp.cot(c * x) * w**2, x)
    assert sp.simplify(sp.expand(lhs - rhs)) == 0
    s = lambda f: sp.integrate(f, (x, 0, 1))
    w = x * (1 - x)                                       # 両端 0
    r1 = s(w**2) / s(sp.diff(w, x) ** 2)
    assert r1 == sp.Rational(1, 10) and float(r1) < 1 / math.pi**2
    w = x - sp.Rational(1, 2)                             # 平均 0
    r2 = s(w**2) / s(sp.diff(w, x) ** 2)
    assert r2 == sp.Rational(1, 12) and float(r2) < 1 / math.pi**2
    w = sp.sin(sp.pi * x)
    assert sp.simplify(s(w**2) / s(sp.diff(w, x) ** 2) - 1 / sp.pi**2) == 0
    # 帯 R×(0,l)（D=l=1）：u=K(x1,t+s)e^{-λt}sin(πx2) の 2乗積分は e^{-2λt} 倍以下。全直線では t^{-1/2}
    s0, lam = 0.3, math.pi**2
    I = lambda T: quad(lambda z: K(z, T + s0) ** 2, -np.inf, np.inf)[0] * math.exp(-2 * lam * T) / 2
    for T in (0.1, 0.5, 1.0):
        assert I(T) <= math.exp(-2 * lam * T) * I(0)
        near(quad(lambda z: K(z, T + s0) ** 2, -np.inf, np.inf)[0], (8 * math.pi * (T + s0)) ** -0.5)
    # 初期値の因子は落とせない：u0=10 sin(πx) では ∫u^2=50e^{-2λt}
    near(quad(lambda z: (10 * math.sin(math.pi * z)) ** 2, 0, 1)[0], 50)
    print("3.5 ok")


# ---------- 3.6節：吸収壁・反射壁 ----------
def walls():
    x, y = sp.symbols("x y", real=True)
    t, D = sp.symbols("t D", positive=True)
    k = lambda z: sp.exp(-z**2 / (4 * D * t)) / sp.sqrt(4 * sp.pi * D * t)
    G, H = k(x - y) - k(x + y), k(x - y) + k(x + y)
    assert sp.simplify(G.subs(x, 0)) == 0 and sp.simplify(sp.diff(H, x).subs(x, 0)) == 0
    assert sp.simplify(D * sp.diff(G, x).subs(x, 0) - y / t * k(y)) == 0
    M = sp.erf(y / sp.sqrt(4 * D * t))
    assert sp.simplify(-sp.diff(M, t) - y / t * k(y)) == 0
    for DD, yy, tt in ((0.5, 1.0, 1.0), (2.0, 0.6, 0.1)):
        g = lambda z, s: K(z - yy, tt, DD) + s * K(z + yy, tt, DD)
        near(quad(lambda z: g(z, -1), 0, np.inf)[0], 2 * Phi(yy / math.sqrt(2 * DD * tt)) - 1, 1e-8)
        near(quad(lambda z: g(z, 1), 0, np.inf)[0], 1, 1e-8)
    rd(2 * 0.8413 - 1, "0.6826"); rd(Phi(1), "0.8413")
    # 初到達時刻の密度の全積分は 1
    near(quad(lambda s: K(1.0, 1 / s**2, 0.5) * s**2 * 2 / s**3, 0, np.inf, limit=300)[0], 1, 1e-7)
    print("3.6 ok")


# ---------- 3.7節：チコノフの例 ----------
def tychonoff():
    import mpmath as mp
    # 双極子は増大条件も破る：sup_x |v|e^{-αx^2} が t↓0 で 1/t の速さで発散する（D=α=1）
    z = np.linspace(0, 2, 200001)
    sup = [float((z / T * K(z, T) * np.exp(-z * z)).max()) for T in (1e-2, 1e-3, 1e-4)]
    assert sup[1] > 9 * sup[0] and sup[2] > 9 * sup[1]
    near(sup[2] * 1e-4, 1 / math.sqrt(2 * math.pi * math.e), 1e-3)
    # 初期値のとり方を弱めた一意性の優関数：t/2<=t-ε<t なら K(z,t-ε)<=(2πDt)^{-1/2}exp(-z^2/(4Dt))
    T = 0.2
    for e in (1e-6, 0.03, 0.1):
        assert (K(z, T - e) <= np.exp(-z * z / (4 * T)) / math.sqrt(2 * math.pi * T) * (1 + 1e-12)).all()
    mp.mp.dps = 60
    rho = mp.mpf(1) / 4
    # 円 |z-t|=t/4 の上で Re z^{-2} >= 1/(2t^2)（t=1 で十分）。最小値は (4/5)^2=0.64
    m = min(mp.re((1 + rho * mp.expjpi(2 * mp.mpf(j) / 2000)) ** -2) for j in range(2000))
    assert m >= mp.mpf("0.5") and abs(m - mp.mpf("0.64")) < mp.mpf("1e-20")
    t0 = mp.mpf(1) / 2
    c = mp.taylor(lambda z: mp.exp(-1 / z**2), t0, 24)    # c_k = g^{(k)}/k!
    for k, ck in enumerate(c):
        assert abs(ck) <= (4 / t0) ** k * mp.exp(-1 / (2 * t0**2))
    # 級数の部分和が u_t=u_xx を満たす：係数の関係を sympy で
    x = sp.symbols("x")
    t = sp.symbols("t", positive=True)
    g = sp.exp(-1 / t**2)
    n = 5
    u = sum(sp.diff(g, t, k) * x ** (2 * k) / sp.factorial(2 * k) for k in range(n + 1))
    res = sp.simplify(sp.diff(u, t) - sp.diff(u, x, 2) - sp.diff(g, t, n + 1) * x ** (2 * n) / sp.factorial(2 * n))
    assert res == 0
    assert all(math.factorial(k) ** 2 <= math.factorial(2 * k) for k in range(60))
    # 上界 exp(4x^2/t-1/(2t^2)) の t についての最大は e^{8x^4}
    s, X = sp.symbols("s X", positive=True)
    f = 4 * X**2 * s - s**2 / 2
    assert sp.simplify(f.subs(s, sp.solve(sp.diff(f, s), s)[0]) - 8 * X**4) == 0
    print("3.7 ok")


# ---------- 3.8節：差分法 ----------
def lap(V):
    return np.r_[0.0, V[2:] - 2 * V[1:-1] + V[:-2], 0.0]


def step(U, r, th):
    n = len(U) - 2
    b = (U + r * (1 - th) * lap(U))[1:-1]
    if th:
        b = solve_banded((1, 1), np.vstack([np.full(n, -r * th), np.full(n, 1 + 2 * r * th), np.full(n, -r * th)]), b)
    return np.r_[0.0, b, 0.0]


def run(U, r, th, m, start=0):
    """最初の start 歩は陰解法、残りは theta 法。"""
    for i in range(m):
        U = step(U, r, 1.0 if i < start else th)
    return U


def exact_box(x, t):
    s, F = 0.0, lambda y: erf(y / math.sqrt(4 * t)) / 2
    for k in range(-4, 5):
        s = s + F(x - 0.25 + 2 * k) - F(x - 0.75 + 2 * k) - F(x + 0.75 + 2 * k) + F(x + 0.25 + 2 * k)
    return s


def slope(h, e):
    return np.polyfit(np.log(h), np.log(e), 1)[0]


def numeric():
    N = 12
    k = np.arange(1, N)
    s = np.sin(k * np.pi / (2 * N)) ** 2
    A = -2 * np.eye(N - 1) + np.eye(N - 1, k=1) + np.eye(N - 1, k=-1)
    assert np.allclose(np.sort(np.linalg.eigvalsh(A)), np.sort(-4 * s))
    I = np.eye(N - 1)
    for r in (0.3, 0.5, 0.7, 10.0):
        for th in (0.0, 0.5, 1.0):
            B = np.linalg.solve(I - r * th * A, I + r * (1 - th) * A)
            g = (1 - 4 * r * (1 - th) * s) / (1 + 4 * r * th * s)
            near(np.linalg.norm(B, 2), np.abs(g).max(), 1e-10)
            if th or r <= 0.5:
                assert np.abs(g).max() < 1
            if th == 1 or (th == 0 and r <= 0.5) or (th == 0.5 and r <= 1):
                assert B.min() >= -1e-14 and B.sum(axis=1).max() <= 1 + 1e-12     # 最大値原理
    # 1点の初期値に対するクランク・ニコルソン法の1歩：中心は 2/sqrt(1+2r)-1
    U = np.zeros(401); U[200] = 1
    for r in (1.0, 1.5, 10.0):
        near(step(U, r, 0.5)[200], 2 / math.sqrt(1 + 2 * r) - 1, 1e-10)
    rd(2 / math.sqrt(21) - 1, "-0.564"); near(2 / math.sqrt(4) - 1, 0)
    assert step(U, 10.0, 1.0).min() >= 0
    # r=10 の最高周波数の増幅率（N=50）
    s49 = math.sin(49 * math.pi / 100) ** 2
    rd((1 - 20 * s49) / (1 + 20 * s49), "-0.905"); rd(1 / (1 + 40 * s49), "0.024"); rd(((1 - 20 * s49) / (1 + 20 * s49)) ** 5, "-0.606")

    # 実験1
    N = 20; x = np.linspace(0, 1, N + 1); U0 = np.sin(np.pi * x); lam = 4 * N**2 * math.sin(math.pi / (2 * N)) ** 2
    dts = np.array([0.01 / 2**j for j in range(4)])
    E1 = {}
    for th in (1.0, 0.5):
        E1[th] = np.array([abs(run(U0, dt * N**2, th, round(0.1 / dt)) - math.exp(-lam * 0.1) * U0).max() for dt in dts])
    s1, sc = slope(dts, E1[1.0]), slope(dts, E1[0.5])
    assert abs(s1 - 1) <= 0.2 and abs(sc - 2) <= 0.2, (s1, sc)
    # 実験2
    Ns = np.array([10, 20, 40, 80]); E2 = []
    for n in Ns:
        X = np.linspace(0, 1, n + 1); m = round(0.1 * n**2 / 0.4)
        E2.append(abs(run(np.sin(np.pi * X), 0.4, 0.0, m) - math.exp(-math.pi**2 * 0.1) * np.sin(np.pi * X)).max())
    s2 = slope(1 / Ns, np.array(E2))
    assert abs(s2 - 2) <= 0.2, s2
    # 実験3
    N = 50; x = np.linspace(0, 1, N + 1); U0 = np.where((x > 0.25) & (x < 0.75), 1.0, 0.0); T = 0.02
    ex = exact_box(x, T)
    a = {r: run(U0, r, 0.0, round(T * N**2 / r)) for r in (0.5, 0.51)}
    assert a[0.5].min() >= 0 and a[0.5].max() <= 1
    assert a[0.51].min() < 0 and a[0.51].max() > 1
    be, cn, fix = run(U0, 10.0, 1.0, 5), run(U0, 10.0, 0.5, 5), run(U0, 10.0, 0.5, 5, start=2)
    left = slice(0, N // 2 + 1)
    flips = lambda U: int(np.sum(np.diff(np.sign(np.diff(U[left]))) != 0))
    assert flips(ex) == 0 and flips(be) == 0 and flips(cn) > 0
    err = {n: abs(U - ex).max() for n, U in (("陰", be), ("CN", cn), ("CN+陰2", fix))}
    assert err["CN+陰2"] <= err["CN"] / 10
    print("実験1 傾き 陰 %.3f CN %.3f / 実験2 傾き %.3f" % (s1, sc, s2))
    print("実験3 r=0.51 の最小 %.3f 最大 %.3f（%d歩）/ 最大誤差" % (a[0.51].min(), a[0.51].max(), round(T * N**2 / 0.51)),
          {k: round(float(v), 4) for k, v in err.items()}, "符号の入れ替わり", flips(cn))
    rd(s1, "0.98"); rd(sc, "2.00"); rd(s2, "2.01")
    rd(a[0.51].min(), "-0.48"); rd(a[0.51].max(), "1.63")
    rd(err["陰"], "0.017"); rd(err["CN"], "0.158"); rd(err["CN+陰2"], "0.006")
    print("3.8 ok")
    return dict(x=x, ex=ex, a=a, be=be, cn=cn, fix=fix, dts=dts, E1=E1)


# ---------- 演習 ----------
def exercises():
    # A1：分散 s^2+2Dt、原点の値が半分になる時刻 3s^2/(2D)
    s, D = 0.8, 0.7
    t = 3 * s * s / (2 * D)
    conv = quad(lambda y: K(y, t, D) * phi(y, 0, s), -np.inf, np.inf)[0]
    near(conv, phi(0, 0, s) / 2, 1e-9)
    # A2：v=4x(1-x) は v_t-Dv_xx=8D
    x = sp.symbols("x", real=True)
    assert sp.diff(4 * x * (1 - x), x, 2) == -8
    # A3：u=3e^{-λt}sin+e^{-9λt}sin3、質量と端の流束（l=1）
    t, lam = sp.symbols("t lam", positive=True)
    u = 3 * sp.exp(-lam * t) * sp.sin(sp.pi * x) + sp.exp(-9 * lam * t) * sp.sin(3 * sp.pi * x)
    M = sp.integrate(u, (x, 0, 1))
    assert sp.simplify(M - (6 * sp.exp(-lam * t) + sp.Rational(2, 3) * sp.exp(-9 * lam * t)) / sp.pi) == 0
    flux = (lam / sp.pi**2) * (sp.diff(u, x).subs(x, 1) - sp.diff(u, x).subs(x, 0))
    assert sp.simplify(sp.diff(M, t) - flux) == 0
    # B1：L^p の誤差
    for p in (1, 2, 3):
        D, tt = 0.7, 0.2
        a = math.sqrt(2 * D * tt)
        L = 2 * quad(lambda z: Phi(-z / a) ** p, 0, np.inf)[0]
        near(L, 2 * a * quad(lambda z: Phi(-z) ** p, 0, np.inf)[0])
        if p == 1:
            near(L, 2 * math.sqrt(D * tt / math.pi))
    # B2：跡の不等式 w(0)^2 <= (1/l+1/e)∫w^2+e∫w'^2 の数値例
    for f, df in ((np.cos, lambda z: -np.sin(z)), (lambda z: np.exp(-5 * z), lambda z: -5 * np.exp(-5 * z))):
        for e in (0.1, 1, 5):
            i0, i1 = quad(lambda z: f(z) ** 2, 0, 1)[0], quad(lambda z: df(z) ** 2, 0, 1)[0]
            assert f(0) ** 2 <= (1 + 1 / e) * i0 + e * i1
    # B3：u0=sgn で等号、√t||u||^2 の極限
    D, tt = 0.7, 0.2
    near(2 * phi(0) / math.sqrt(2 * D * tt), 1 / math.sqrt(math.pi * D * tt))
    u0 = lambda z: float(0 < z < 1)
    f = lambda T: math.sqrt(T) * quad(lambda z: (Phi(z / math.sqrt(2 * D * T)) - Phi((z - 1) / math.sqrt(2 * D * T))) ** 2, -np.inf, np.inf, limit=400)[0]
    lim = (8 * math.pi * D) ** -0.5
    assert f(1.0) < f(10.0) <= lim and lim - f(10.0) < 0.01 * lim
    # B4：D=l=1、N=10、dt=0.006、s_9=0.9755
    s9 = math.sin(9 * math.pi / 20) ** 2
    rd(s9, "0.9755"); g = 1 - 2.4 * 0.9755
    rd(g, "-1.3412")
    m = next(m for m in range(1, 100) if abs(g) ** m >= 100)
    assert m == 16 and next(m for m in range(1, 100) if (2.4 * s9 - 1) ** m >= 100) == 16
    for n, v in ((2, "1.7988"), (4, "3.2357"), (8, "10.470"), (16, "109.6"), (15, "81.7")):
        rd(1.3412 ** n, v)
    rd(109.6 / 1.3412, "81.7")
    rd(1 / (1 + 40 * 0.9755), "0.0250"); gc = (1 - 20 * 0.9755) / (1 + 20 * 0.9755)
    rd(gc, "-0.9025")
    for n, v in ((2, "0.8145"), (4, "0.6634"), (8, "0.4401"), (16, "0.1937"), (20, "0.1285"), (22, "0.1047"), (23, "0.0945")):
        rd(0.9025 ** n, v)
    rd(0.1937 * 0.6634, "0.1285"); rd(0.1285 * 0.8145, "0.1047"); rd(0.1047 * 0.9025, "0.0945")   # 解答の途中の丸めでも同じ
    assert next(m for m in range(1, 100) if abs(gc) ** m <= 0.1) == 23
    # B5：ドリフトの消去、反射壁→ロビン、定常密度
    x = sp.symbols("x", real=True); b = sp.symbols("b", real=True)
    t, D = sp.symbols("t D", positive=True); q = sp.Function("q")(x, t)
    p = sp.exp(b * x / (2 * D) - b**2 * t / (4 * D)) * q
    e = sp.diff(p, t) - D * sp.diff(p, x, 2) + b * sp.diff(p, x)
    e2 = sp.exp(b * x / (2 * D) - b**2 * t / (4 * D)) * (sp.diff(q, t) - D * sp.diff(q, x, 2))
    assert sp.simplify(e - e2) == 0
    J = b * p - D * sp.diff(p, x)
    J2 = sp.exp(b * x / (2 * D) - b**2 * t / (4 * D)) * (b * q / 2 - D * sp.diff(q, x))
    assert sp.simplify(J - J2) == 0
    c = sp.symbols("c", positive=True)
    ps = c / D * sp.exp(-c * x / D)
    assert sp.simplify(-c * ps - D * sp.diff(ps, x)) == 0 and sp.integrate(ps, (x, 0, sp.oo)) == 1
    # C1：√t M_- の極限（u0=y e^{-y}、∫y u0=2）
    D = 0.7
    f = lambda T: math.sqrt(T) * quad(lambda y: (2 * Phi(y / math.sqrt(2 * D * T)) - 1) * y * math.exp(-y), 0, np.inf, limit=300)[0]
    lim = 2 / math.sqrt(math.pi * D)
    assert f(1.0) < f(100.0) < f(1e4) <= lim and lim - f(1e4) < 1e-3 * lim
    # C2：M の上下の評価（u0=x(1-x)、D=1）と率
    u0 = lambda y: y * (1 - y)
    lamv = math.pi**2
    coef = lambda k: 2 * quad(lambda y: u0(y) * math.sin(k * math.pi * y), 0, 1)[0]
    ck = {k: coef(k) for k in range(1, 40, 2)}
    for T in (0.05, 0.2, 0.5):
        M = sum(ck[k] * math.exp(-(k * math.pi) ** 2 * T) * 2 / (k * math.pi) for k in ck)
        lo = math.exp(-lamv * T) * quad(lambda y: u0(y) * math.sin(math.pi * y), 0, 1)[0]
        hi = math.exp(-lamv * T) * math.sqrt(quad(lambda y: u0(y) ** 2, 0, 1)[0])
        assert lo <= M <= hi, (lo, M, hi)
    # C3：対数凸性（w=sin πx e^{-λt}+0.3 sin 3πx e^{-9λt}）、安定性の破れ
    E = lambda T: 0.5 * (math.exp(-2 * lamv * T) + 0.09 * math.exp(-18 * lamv * T))
    for T in (0.1, 0.3):
        for th in (0.2, 0.5, 0.8):
            assert E(th * T) <= E(0) ** (1 - th) * E(T) ** th * (1 + 1e-12)
    # C3(1)：E'=-2D∫w_x^2、E''=4D^2∫w_xx^2（w=sin πx e^{-λt}+0.3 sin 3πx e^{-9λt}、l=1）
    x, (t, D) = sp.symbols("x", real=True), sp.symbols("t D", positive=True)
    w = sum(c * sp.sin(k * sp.pi * x) * sp.exp(-D * k**2 * sp.pi**2 * t) for k, c in ((1, 1), (3, sp.Rational(3, 10))))
    J = lambda h: sp.integrate(sp.expand(h), (x, 0, 1))
    En = J(w**2)
    assert sp.simplify(sp.diff(En, t) + 2 * D * J(sp.diff(w, x) ** 2)) == 0
    assert sp.simplify(sp.diff(En, t, 2) - 4 * D**2 * J(sp.diff(w, x, 2) ** 2)) == 0
    print("exercises ok")


def figure(d):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": ["Yu Gothic", "sans-serif"], "mathtext.fontset": "cm",
                         "font.size": 9.5, "pdf.fonttype": 42})
    blue, org, red, green = "#1F4E79", "#B35C00", "#A12A2A", "#2E6B30"
    fig, ax = plt.subplots(1, 3, figsize=(9.6, 3.3), constrained_layout=True)
    X = np.linspace(0, 1, 801); ex = exact_box(X, 0.02)
    ax[0].plot(X, ex, color="0.65", lw=4, label="厳密解")
    ax[0].plot(d["x"], d["a"][0.5], "o", ms=2.8, color=blue, label="$r=0.50$")
    ax[0].plot(d["x"], d["a"][0.51], "-", lw=1.1, color=red, label="$r=0.51$")
    ax[0].set_title("(a) 陽解法、$t=0.02$"); ax[0].set_ylim(-0.6, 2.5)
    ax[1].plot(X, ex, color="0.65", lw=4, label="厳密解")
    ax[1].plot(d["x"], d["be"], "s", ms=2.8, color=green, label="陰解法")
    ax[1].plot(d["x"], d["cn"], "-", lw=1.1, color=red, label="クランク・ニコルソン法")
    ax[1].plot(d["x"], d["fix"], "o", ms=2.4, color=blue, label="最初の2歩だけ陰解法")
    ax[1].set_title("(b) $r=10$、5歩、$t=0.02$"); ax[1].set_ylim(-0.05, 1.45)
    for a in ax[:2]:
        a.set_xlabel("$x$"); a.legend(fontsize=8, loc="upper center", ncol=1, frameon=False)
    ax[2].loglog(d["dts"], d["E1"][1.0], "s-", color=green, ms=4, label="陰解法")
    ax[2].loglog(d["dts"], d["E1"][0.5], "o-", color=red, ms=4, label="クランク・ニコルソン法")
    h = d["dts"]
    ax[2].loglog(h, 0.55 * d["E1"][1.0][0] * h / h[0], "--", color="0.5", lw=1)
    ax[2].loglog(h, 0.45 * d["E1"][0.5][0] * (h / h[0]) ** 2, ":", color="0.3", lw=1.2)
    ax[2].set_title("(c) 時間刻みによる最大誤差"); ax[2].set_xlabel(r"$\Delta t$")
    ax[2].set_xticks([0.00125, 0.0025, 0.005, 0.01], ["0.00125", "0.0025", "0.005", "0.01"]); ax[2].minorticks_off()
    ax[2].set_ylim(1e-6, 1.5); ax[2].legend(fontsize=8, loc="upper left", frameon=False)
    out = HERE.parent / "figs" / "ch03_schemes.pdf"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, metadata={"CreationDate": None})
    print("wrote figs/ch03_schemes.pdf")


if __name__ == "__main__":
    print("python", platform.python_version(), "numpy", np.__version__, "scipy", scipy.__version__, "sympy", sp.__version__)
    kernel(); ibvp(); poincare(); walls(); tychonoff()
    data = numeric()
    exercises()
    if len(sys.argv) > 1 and sys.argv[1] == "figure":
        figure(data)
    print("all ok")
