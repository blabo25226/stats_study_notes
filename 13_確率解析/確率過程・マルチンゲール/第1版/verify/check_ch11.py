"""PR3 第11章「連続時間マルチンゲール」の本文と解答に出る数値・有限の反例・恒等式を assert で確かめる。

使い方: python verify/check_ch11.py   （不一致があれば AssertionError で非0終了）

乱数は使わない（標本平均の実験は sim_ch11.py）。
コメントでは、番号が変わっても分かるように、本文のラベル（thm:… など）で場所を示す。
決めた母数での値しか調べていないので、一般の主張（極限の交換、a.s. の収束、可測性）の証明の代わりにはならない。
到達時刻の公式は、本文の任意停止とは別の経路（微分方程式の境界値問題、鏡像原理による密度、対称ランダムウォーク）で確かめた。
"""
from fractions import Fraction as F
from itertools import product
from math import cosh, e, exp, inf, isclose, log, pi, sqrt

import numpy as np
import sympy as sp
from scipy.integrate import dblquad, quad
from scipy.stats import norm

Phi = norm.cdf


def near(a, b, tol=1e-8):
    assert isclose(a, b, rel_tol=tol, abs_tol=tol), (a, b)


def radial(p, r, t):
    """eq:11-radial の |x+W_t| の密度"""
    s = sqrt(t)
    return p / r * (norm.pdf(p, r, s) - norm.pdf(p, -r, s))


def rad_int(g, r, t):
    s = sqrt(t)
    cut = [0, r / 2, r, r + s, r + 5 * s, r + 40 * s]
    return sum(quad(lambda p: g(p) * radial(p, r, t), a, b, limit=300)[0] for a, b in zip(cut, cut[1:]))


def martingales():
    # E[...|W_s=w]：D~N(0,t-s) を足した多項式・指数の期待値（enshu:11-A1, B2(1)）
    w, s, t, d, th = sp.symbols("w s t d theta", real=True)
    u = t - s
    mom = {0: 1, 1: 0, 2: u, 3: 0, 4: 3 * u**2}

    def ce(f):
        q = sp.Poly(sp.expand(f(w + d, t)), d)
        return sp.expand(sum(c * mom[k[0]] for k, c in q.terms()))

    for f in (lambda x, v: x, lambda x, v: x**2 - v, lambda x, v: x**3 - 3 * v * x,
              lambda x, v: x**4 - 6 * v * x**2 + 3 * v**2):
        assert sp.expand(ce(f) - f(w, s)) == 0
    assert sp.expand(ce(lambda x, v: x**3) - w**3 - 3 * u * w) == 0
    # e^{W}: 劣。cex:11-exp の切断した期待値
    for K, tt in product((0.5, 1, 7.0), (0.3, 2.0, 30.0)):
        lo = log(K) + tt / 2
        v = quad(lambda y: exp(y - tt / 2) * norm.pdf(y, 0, sqrt(tt)), lo, lo + 30 * sqrt(tt) + tt, limit=300)[0]
        near(v, Phi(sqrt(tt) / 2 - log(K) / sqrt(tt)), 1e-7)
    # thm:11-sup の後の例：(H2) が破れる一様可積分なマルチンゲール（T は (0,1) 上の一様分布）
    x = sp.symbols("x", positive=True)
    k = 1 - sp.log(1 - x)
    g = 1 / ((1 - x) * k**2)
    assert sp.simplify(sp.diff(1 / k, x) + g) == 0 and k.subs(x, 0) == 1           # ∫_t^1 g = 1/k(t)、E g(T) = 1
    assert sp.simplify(sp.diff(sp.log(k), x) - 1 / ((1 - x) * k)) == 0             # E M_{T-} = lim log k = ∞
    assert sp.limit(k, x, 1, "-") == sp.oo
    for tt in (0.2, 0.7, 0.99):  # E[M_t] = E[g(T);T<=t] + P(T>t)/((1-t)k(t)) = 1
        near(quad(lambda y: 1 / ((1 - y) * (1 - log(1 - y)) ** 2), 0, tt)[0] + 1 / (1 - log(1 - tt)), 1)
    # enshu:11-C1(1) の極限と同じ理由で、K を固定して t→∞ で 1 へ
    assert Phi(sqrt(1e4) / 2 - log(100) / 100) > 1 - 1e-9


def regular():
    # cex:11-reg(1)：E[M_t|F_s]=M_s（s<=1<t では F_s は自明なので平均）。右極限 ω は M_1=0 と違う
    assert F(1, 2) * 1 + F(1, 2) * (-1) == 0
    # lem:11-back：有限の例。確率 1/4 の4点、G_1⊃G_2⊃G_3、Y_n=X^2 型の劣マルチンゲールの分解
    P = [F(1, 4)] * 4
    G = [[[0], [1], [2], [3]], [[0, 1], [2, 3]], [[0, 1, 2, 3]]]
    ce = lambda y, g: [next(sum(P[i] * y[i] for i in b) / sum(P[i] for i in b) for b in g if w in b) for w in range(4)]
    x = [F(3), F(-1), F(2), F(0)]
    Y = [[v * v for v in ce(x, g)] for g in G]
    D = [[a - b for a, b in zip(ce(Y[n], G[n + 1]), Y[n + 1])] for n in range(2)]
    assert all(v >= 0 for d in D for v in d)
    R = [[sum(D[j][w] for j in range(n, 2)) for w in range(4)] for n in range(3)]
    M = [[Y[n][w] - R[n][w] for w in range(4)] for n in range(3)]
    for n in range(2):
        assert ce(M[n], G[n + 1]) == M[n + 1]          # 逆向きマルチンゲール
        assert ce(R[n], G[n + 1]) == R[n]              # R_n は G_{n+1}-可測


def hitting():
    # prop:11-hit(a)：½u''=0, ½v''=-1 の境界値問題（任意停止とは別の経路）と、対称ランダムウォーク
    x, a, b, s = sp.symbols("x a b s", positive=True)
    v = (x + a) * (b - x)
    assert sp.diff(v, x, 2) == -2 and v.subs(x, 0) == a * b
    A, B = 3, 5
    n = A + B
    T = np.zeros((n - 1, n - 1))
    for i in range(n - 1):
        for j in (i - 1, i + 1):
            if 0 <= j < n - 1:
                T[i, j] = 0.5
    I = np.eye(n - 1)
    rhs = np.zeros(n - 1)
    rhs[-1] = 0.5
    near(np.linalg.solve(I - T, rhs)[A - 1], A / (A + B))
    m1 = np.linalg.solve(I - T, np.ones(n - 1))
    near(m1[A - 1], A * B)
    # (b)：鏡像原理の密度 a/sqrt(2πt^3) e^{-a²/2t} のラプラス変換（第9章で証明する事実との照合）
    for aa, ss in ((1.0, 0.5), (0.7, 2.0)):
        f = lambda t: aa / sqrt(2 * pi * t**3) * exp(-aa**2 / (2 * t) - ss * t)
        near(quad(f, 0, 1, limit=300)[0] + quad(f, 1, inf, limit=300)[0], exp(-aa * sqrt(2 * ss)), 1e-7)
    # A2, A3
    assert F(4, 36) == F(1, 9) and F(3 * 16, 6**4) == F(1, 27)
    assert round(exp(-4.5), 4) == 0.0111 and round(2 * exp(-4.5), 4) == 0.0222
    assert round(exp(0.5), 4) == 1.6487 and round(e, 4) == 2.7183      # 付表の値と、それだけを使う計算
    assert round(2.7183**4 * 1.6487, 1) == 90.0 and round(1 / 90.0, 4) == 0.0111
    assert 2 * exp(-4.5) < 1 / 27 < 1 / 9
    assert F(9, 4) + F(3, 4) == 3 and F(2, 10) == F(1, 5)


def ex_b():
    # B1(2)(3)：密度 a/sqrt(2πt^3) exp(-(a-μt)²/2t) の全質量と平均
    a = 1.3
    for mu in (-0.4, 0.8):
        f = lambda t: a / sqrt(2 * pi * t**3) * exp(-((a - mu * t) ** 2) / (2 * t))
        q = lambda g: sum(quad(g, u, v, limit=300)[0] for u, v in ((0, 1), (1, 5), (5, 50), (50, 400)))
        near(q(f), 1 if mu > 0 else exp(2 * mu * a), 1e-6)
        if mu > 0:
            near(q(lambda t: t * f(t)), a / mu, 1e-6)
    # B2：½v2''=-2 v1, v1=a²-x²。E e^{-sτ} は ½φ''=sφ, φ(±a)=1
    x, A, s = sp.symbols("x A s", positive=True)
    v1 = A**2 - x**2
    v2 = sp.integrate(sp.integrate(-4 * v1, x), x)
    v2 = sp.expand(v2 - v2.subs(x, A))
    assert sp.simplify(sp.diff(v2, x, 2) + 4 * v1) == 0
    assert sp.simplify(v2.subs(x, 0) - sp.Rational(5, 3) * A**4) == 0
    ph = sp.cosh(x * sp.sqrt(2 * s)) / sp.cosh(A * sp.sqrt(2 * s))
    assert sp.simplify(sp.diff(ph, x, 2) / 2 - s * ph) == 0
    ser = sp.series(1 / sp.cosh(A * sp.sqrt(2 * s)), s, 0, 3).removeO()
    assert sp.simplify(ser.coeff(s, 1) + A**2) == 0 and sp.simplify(ser.coeff(s, 2) - sp.Rational(5, 6) * A**4) == 0
    # B3：ガンマ分布
    lam, ss, n = 1.7, 0.6, 4
    g = lambda t: lam**n * t ** (n - 1) / 6 * exp(-lam * t)
    near(quad(lambda t: exp(-ss * t) * g(t), 0, 60)[0], (lam / (lam + ss)) ** n)
    near(quad(lambda t: t * g(t), 0, 60)[0], n / lam)
    near(lam * (exp(log(1 + ss / lam)) - 1), ss)
    # B5
    for c in (0.3, 2.0):
        near(quad(lambda y: y * lam * exp(-lam * y), 0, c)[0] + (c + 1 / lam) * exp(-lam * c), 1 / lam)
    # B7
    u, l = sp.symbols("u l", positive=True)
    al, be = (1 - l) / (u - l), l * (u - 1) / (u - l)
    assert sp.simplify(u * al + l * (1 - al) - 1) == 0 and sp.simplify(be / l + (1 - be) / u - 1) == 0
    assert sp.simplify((1 - be) / al - u) == 0 and sp.simplify(be / (1 - al) - l) == 0
    assert round(2.3026 * 1.2788, 3) == 2.945
    near(log(19), 2.9444, 2e-5)
    assert round(7.2 * 2.945, 1) == 21.2 and round((3.29 / 0.5) ** 2, 1) == 43.3
    assert round(8 * 0.9 * log(19), 1) == 21.2
    # 別の経路：ドリフト -δ/2 の log Λ/δ が (-L,L)、L=log19/δ から出る平均時間（常微分方程式の解）
    d = 0.5
    L, m = log(19) / d, -d / 2
    ET = (L / -m) * (1 - 2 / (1 + exp(-2 * m * L)))
    near(ET, 8 * 0.9 * log(19), 1e-8)


def inverse_bm():
    # q は u=1 で u^{-1/2} と2階まで一致。1/|y| と log|y| は調和
    u = sp.symbols("u", positive=True)
    q = sp.Rational(1, 8) * (15 - 10 * u + 3 * u**2)
    for k, val in ((0, 1), (1, sp.Rational(-1, 2)), (2, sp.Rational(3, 4))):
        assert sp.diff(q, u, k).subs(u, 1) == sp.diff(u ** sp.Rational(-1, 2), u, k).subs(u, 1) == val
    y = sp.symbols("y1:4", positive=True)
    n3 = sp.sqrt(sum(v**2 for v in y))
    assert sp.simplify(sum(sp.diff(1 / n3, v, 2) for v in y)) == 0
    assert sp.simplify(sp.diff(1 / n3, y[0], 2) - (-n3**-3 + 3 * y[0] ** 2 * n3**-5)) == 0
    n2 = sp.sqrt(y[0] ** 2 + y[1] ** 2)
    assert sp.simplify(sum(sp.diff(sp.log(n2), v, 2) for v in y[:2])) == 0
    # 動径密度の全質量、E|x+W_t|²=r²+3t、E[1/R]。3次元正規の直接の数値積分（軸対称の2重積分）とも照合
    for r, t in ((1.0, 0.1), (1.0, 1.0), (1.0, 25.0), (0.6, 2.0)):
        near(rad_int(lambda p: 1, r, t), 1, 1e-7)
        near(rad_int(lambda p: p * p, r, t), r * r + 3 * t, 1e-7)
        near(rad_int(lambda p: 1 / p, r, t), (2 * Phi(r / sqrt(t)) - 1) / r, 1e-7)
    d = dblquad(lambda ph, p: p * np.sin(ph) * (2 * pi) ** -0.5 * exp(-(p * p + 1 - 2 * p * np.cos(ph)) / 2),
                0, 12, 0, pi)[0]  # 2π/(2π)^{3/2}=(2π)^{-1/2}
    near(d, 2 * Phi(1) - 1, 1e-6)
    # 数値実験の節に印刷した理論値（4桁）
    assert [round(2 * Phi(1 / sqrt(t)) - 1, 4) for t in (0.1, 0.5, 1, 4, 25)] == [0.9984, 0.8427, 0.6827, 0.3829, 0.1585]
    assert round(Phi(-sqrt(5)), 4) == 0.0127
    # E[1/R²]（|x|=1）：1.16,1.08,0.72,0.23,0.04。上界 (4+2π(6/πe)^{3/2})/r² < 11/r²
    m2 = [rad_int(lambda p: p**-2, 1, t) for t in (0.1, 0.5, 1, 4, 25)]
    assert [round(v, 2) for v in m2] == [1.16, 1.08, 0.72, 0.23, 0.04], m2
    ts = np.geomspace(1e-3, 1e3, 200)
    assert max(rad_int(lambda p: p**-2, 1, t) for t in ts) < 4 + 2 * pi * (6 / (pi * e)) ** 1.5 < 4 + 2 * pi < 11
    dens = lambda t: (2 * pi * t) ** -1.5 * exp(-1 / (8 * t))
    near(dens(1 / 12), (6 / (pi * e)) ** 1.5)
    assert max(dens(t) for t in np.geomspace(1e-3, 10, 4000)) <= dens(1 / 12) * (1 + 1e-12) and pi * e > 6
    # 狭義減少
    v = [2 * Phi(1 / sqrt(t)) - 1 for t in (0.5, 1, 2, 4, 25, 1e4)]
    assert all(a > b for a, b in zip(v, v[1:])) and v[-1] < 0.01
    # eq:11-lost：3次元での到達時刻の公式 P(σ_ε<=t)=(ε/r)·2(1-Φ((r-ε)/√t))（1次元の到達時刻に直した式）と極限
    r, t = 1.0, 1.0
    lim = 2 / r * (1 - Phi(r / sqrt(t)))
    vals = [2 / r * (1 - Phi((r - ep) / sqrt(t))) for ep in (1e-2, 1e-4, 1e-6)]
    assert abs(vals[-1] - lim) < 1e-5 and abs(vals[0] - lim) > abs(vals[1] - lim)
    near(lim, 1 / r - (2 * Phi(r / sqrt(t)) - 1) / r)


def ex_c():
    # C2：つなぎの多項式と χ、円周平均、E log R_t
    u, w = sp.symbols("u w", positive=True)
    g = (u - 1) / 2 - (u - 1) ** 2 / 4
    for k in range(3):
        assert sp.diff(g, u, k).subs(u, 1) == sp.diff(sp.log(u) / 2, u, k).subs(u, 1)
    chi = w * sp.exp(-w**3)
    assert [sp.diff(chi, w, k).subs(w, 0) for k in range(3)] == [0, 1, 0]
    for r, p in ((1.0, 0.4), (1.0, 2.5)):
        al = (np.arange(20000) + 0.5) * 2 * pi / 20000
        near(np.log(np.hypot(r + p * np.cos(al), p * np.sin(al))).mean(), log(max(r, p)), 1e-6)
    r, t = 1.0, 1.0  # |W_t| はレイリー分布
    lhs = dblquad(lambda b, a: 0.5 * np.log((r + a) ** 2 + b * b) * norm.pdf(a) * norm.pdf(b), -10, 10, -10, 10,
                  epsabs=1e-6)[0]
    rhs = log(r) + quad(lambda p: log(p / r) * p * exp(-p * p / 2), r, 40)[0]
    near(lhs, rhs, 1e-4)
    near(quad(lambda p: p * log(1 / p), 0, 1)[0], 0.25)
    # C4：(5) の数値と、一般の対の公式（分布が ξ に、平均が分散に合うこと）
    for law in ({-2: F(1, 8), -1: F(1, 4), 0: F(1, 8), 1: F(1, 2)},
                {-3: F(1, 10), -1: F(3, 10), 0: F(1, 10), 1: F(2, 5), 2: F(1, 10)}):
        assert sum(law.values()) == 1 and sum(x * p for x, p in law.items()) == 0
        m = sum(x * p for x, p in law.items() if x > 0)
        uv = {(a, b): (b - a) * law[a] * law[b] / m for a in law for b in law if a < 0 < b}
        out = {x: F(0) for x in law}
        out[0] = law.get(0, F(0))
        for (a, b), p in uv.items():
            out[b] += p * F(-a, b - a)
            out[a] += p * F(b, b - a)
        assert sum(uv.values()) + law[0] == 1 and out == law
        assert sum(-a * b * p for (a, b), p in uv.items()) == sum(x * x * p for x, p in law.items())
        if -2 in law:
            assert uv == {(-2, 1): F(3, 8), (-1, 1): F(1, 2)} and sum(-a * b * p for (a, b), p in uv.items()) == F(5, 4)
    # C5：混合の積分、平均1、b(t)、(5) の数値
    rho, t, wv = 0.8, 2.5, 1.3
    lam = lambda W: exp(rho**2 * W * W / (2 * (1 + rho**2 * t))) / sqrt(1 + rho**2 * t)
    near(quad(lambda th: exp(th * wv - th * th * t / 2) * norm.pdf(th, 0, rho), -10, 10)[0], lam(wv))
    near(quad(lambda y: lam(y) * norm.pdf(y, 0, sqrt(t)), -60, 60, limit=300, points=[0])[0], 1, 1e-7)
    b = lambda t, rho, al: sqrt((t + rho**-2) * (log(1 + rho**2 * t) + 2 * log(1 / al)))
    bb = b(t, rho, 0.05)
    near(lam(bb), 20.0)
    B = b(99, 1, 0.05)
    assert round(B, 2) == 32.55 and round(B / 99, 3) == 0.329 and round(1.96 / sqrt(99), 3) == 0.197
    assert round(B / 99 / (1.96 / sqrt(99)), 2) == 1.67 and round(0.329 / 0.197, 2) == 1.67
    near(4.6052 + 2 * 2.9957, 10.5966, 1e-9)
    assert round(log(100), 4) == 4.6052 and round(log(20), 4) == 2.9957
    assert round(2.3026 * 2, 4) == 4.6052 and round(2.3026 * 1.3010, 4) == 2.9957  # 付表の常用対数だけを使う計算


if __name__ == "__main__":
    for f in (martingales, regular, hitting, ex_b, inverse_bm, ex_c):
        f()
        print("ok", f.__name__)
    print("check_ch11: ok")
