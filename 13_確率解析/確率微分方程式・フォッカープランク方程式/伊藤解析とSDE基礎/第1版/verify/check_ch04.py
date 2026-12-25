"""第4章の本文・解答の式と数値、有限の反例を確かめる（乱数を使わない）。

不一致なら AssertionError で非0終了する。
"""
import itertools
import math
import platform

import numpy as np
import scipy
import sympy as sp
from scipy import integrate
from scipy.stats import norm, poisson


def close(a, b, tol=1e-9):
    assert abs(a - b) <= tol * max(1.0, abs(b)), (a, b)


def zero(expr):
    assert sp.simplify(expr) == 0, sp.simplify(expr)


t, s, x, T, a, p, u = sp.symbols("t s x T a p u", real=True)


def heat(f):
    """(d/dt + 1/2 d^2/dx^2) f"""
    return sp.diff(f, t) + sp.diff(f, x, 2) / 2


def check_levy_and_exponential():
    # 指数 exp(iux + u^2 t/2) は逆向きの熱方程式をみたす
    f = sp.exp(sp.I * u * x + u ** 2 * t / 2)
    zero(heat(f))
    # 回転行列は直交
    th = sp.symbols("th")
    O = sp.Matrix([[sp.cos(th), sp.sin(th)], [-sp.sin(th), sp.cos(th)]])
    assert sp.simplify(O * O.T - sp.eye(2)) == sp.zeros(2)


def check_representation():
    # W_T^3 の表現
    f = x ** 3 + 3 * x * (T - t)
    zero(heat(f))
    zero(sp.diff(f, x) - (3 * x ** 2 + 3 * (T - t)))
    # 指示関数 1{W_T>0}
    z = x / sp.sqrt(T - t)
    Phi = (1 + sp.erf(z / sp.sqrt(2))) / 2
    zero(heat(Phi))
    zero(sp.diff(Phi, x) - sp.exp(-z ** 2 / 2) / sp.sqrt(2 * sp.pi) / sp.sqrt(T - t))
    # 被積分過程の2乗の期待値の時間積分は Var = 1/4
    TT = 1.0
    def g(tt):
        # E[phi(W_t/sqrt(T-t))^2]/(T-t), W_t ~ N(0,t)
        val, _ = integrate.quad(
            lambda w: norm.pdf(w / math.sqrt(TT - tt)) ** 2 * norm.pdf(w, scale=math.sqrt(tt)), -np.inf, np.inf)
        return val / (TT - tt)
    v, _ = integrate.quad(g, 1e-12, TT, limit=200)
    close(v, 0.25, 1e-5)
    # e^{W_T} の表現と分散
    f = sp.exp(x + (T - t) / 2)
    zero(heat(f))
    zero(sp.integrate(sp.exp(T + t), (t, 0, T)) - (sp.exp(2 * T) - sp.exp(T)))
    # int_0^T W ds の分散
    zero(sp.integrate((T - t) ** 2, (t, 0, T)) - T ** 3 / 3)


def check_bdg():
    for pp in (2, 3, 4, 6):
        q = pp / (pp - 1)
        C = (q ** pp * pp * (pp - 1) / 2) ** (pp / 2)
        c = (2 * pp) ** (-pp / 2)
        # M = W, tau = 1 では E<M>^{p/2} = 1、E sup^p は E|W_1|^p 以上 (ドゥーブで q^p E|W_1|^p 以下)
        m = 2 ** (pp / 2) * math.gamma((pp + 1) / 2) / math.sqrt(math.pi)
        assert c <= m and q ** pp * m <= C * (1 + 1e-12), (pp, c, m, C)
    close((4 / 3) ** 4 * 6, 18.962962962962962)
    close(((4 / 3) ** 4 * 6) ** 2, 359.59, 1e-4)
    close((2 * 4) ** (-2), 1 / 64)
    close((4 / 3) ** 4 * 3, 9.48148148, 1e-8)
    # 下からの評価で使う int a^g da = a^{g+1}/(g+1) と alpha = (p-2)/4
    zero(2 * (p - 2) / 4 - (p - 2) / 2)
    zero(1 / ((p - 2) / 2 + 1) - 2 / p)
    # 補償ポアソンの4次の中心モーメント t + 3t^2（打ち切った和で）
    for lam in (0.01, 0.3, 2.0):
        k = np.arange(0, 80)
        close(float(np.sum((k - lam) ** 4 * poisson.pmf(k, lam))), lam + 3 * lam ** 2, 1e-10)


def check_exit_time():
    f = x ** 4 - 6 * t * x ** 2 + 3 * t ** 2
    zero(heat(f))
    e_tau = a ** 2
    e_tau2 = sp.solve(a ** 4 - 6 * a ** 2 * e_tau + 3 * u, u)[0]
    zero(e_tau2 - sp.Rational(5, 3) * a ** 4)
    assert float(e_tau2.subs(a, 1)) <= 64 and 1 <= ((4 / 3) ** 4 * 6) ** 2 * 5 / 3
    # 固有値展開による独立な確認（a=1 の出口時刻の2次モーメント）
    # P(tau>t) = (4/pi) sum (-1)^k/(2k+1) exp(-(2k+1)^2 pi^2 t/8)
    k = np.arange(0, 4000)
    lam = (2 * k + 1) ** 2 * math.pi ** 2 / 8
    coef = 4 / math.pi * (-1.0) ** k / (2 * k + 1)
    close(float(np.sum(coef / lam)), 1.0, 1e-9)
    close(float(np.sum(2 * coef / lam ** 2)), 5 / 3, 1e-9)


def check_exercises():
    # B1
    v, _ = integrate.quad(lambda ss: math.exp(-ss / 2), 0, 1)
    close(v, 2 * (1 - math.exp(-0.5)))
    # B2
    close(float(sp.integrate(sp.exp(-2 * s), (s, 0, sp.oo))), 0.5)
    assert round(float(norm.cdf(1.41)), 4) == 0.9207 and round(float(norm.cdf(1.42)), 4) == 0.9222
    interp = 0.9207 + 0.42 * (0.9222 - 0.9207)
    assert round(interp, 4) == 0.9213
    close(round(2 * (1 - 0.9213), 3), 0.157)
    close(2 * (1 - norm.cdf(math.sqrt(2))), 0.157, 2e-3)
    # C1: E|W_s| = sqrt(2s/pi)
    val = 2 * sp.integrate(sp.sqrt(2 * s / sp.pi), (s, 0, t))
    zero(val.subs(t, 4) - (sp.Rational(4, 3) * sp.sqrt(2 / sp.pi) * 8))


def check_oscillating():
    """E(int_0^1 cos 2nW ds)^2 と E(int sin nW ds)^2 を被積分関数の式から数値積分し、n とともに減ることを見る。"""
    def moment(k, sign):
        def inner(ss):
            def g(uu):
                m = min(ss, uu)
                d = abs(ss - uu)
                sm = ss + uu + 2 * m
                return 0.5 * (math.exp(-k * k * d / 2) + sign * math.exp(-k * k * sm / 2))
            v, _ = integrate.quad(g, 0, 1, points=[ss], limit=200)
            return v
        v, _ = integrate.quad(inner, 0, 1, limit=200)
        return v
    for sign in (1, -1):
        vals = [moment(k, sign) for k in (2, 4, 8, 16)]
        assert all(v2 < v1 for v1, v2 in zip(vals, vals[1:])) and vals[-1] < 0.02, vals
    # 恒等式 (1+sin)^2 = 3/2 + 2 sin - cos(2x)/2
    zero(((1 + sp.sin(x)) ** 2 - (sp.Rational(3, 2) + 2 * sp.sin(x) - sp.cos(2 * x) / 2)).rewrite(sp.exp))
    zero((2 * sp.cos(x) ** 2 - 1 - sp.cos(2 * x)).rewrite(sp.exp))


def check_discrete_identities():
    """有限の模型：±1 の公正な硬貨の道で、(a) 表現が必ずできること、(b) 情報を広げると壊れること。"""
    n = 4
    paths = list(itertools.product((-1, 1), repeat=n))
    rng_vals = [math.sin(3 * i + 1) for i in range(len(paths))]
    Y = dict(zip(paths, rng_vals))

    def cond(prefix):
        sel = [Y[w] for w in paths if w[: len(prefix)] == prefix]
        return sum(sel) / len(sel)
    for w in paths:
        acc = cond(())
        for k in range(n):
            H = (cond(w[:k] + (1,)) - cond(w[:k] + (-1,))) / 2
            acc += H * w[k]
        close(acc, Y[w], 1e-12)
    # 2つの独立な硬貨：第2の硬貨 v は sum H_k w_k の形（H は過去に依存）に書けない
    joint = list(itertools.product((-1, 1), repeat=2))
    # H は定数（過去なし）: E[(v - c - H w)^2] の最小は Var v = 1
    A = np.array([[1, w] for w, v in joint], float)
    b = np.array([v for w, v in joint], float)
    coef = np.linalg.lstsq(A, b, rcond=None)[0]
    close(float(np.mean((A @ coef - b) ** 2)), 1.0)


def check_flat_and_clock():
    """区分1次の時計 A と逆 T_s の性質（補題）を例で確かめる。"""
    def A(tt):
        if tt <= 2:
            return 0.7 * tt
        if tt <= 3.5:
            return 1.4
        return 1.4 + (tt - 3.5)

    grid = np.arange(0, 8, 0.001)
    vals = np.array([A(v) for v in grid])

    def T_(ss):
        return grid[np.argmax(vals > ss + 1e-12)]
    close(T_(1.4), 3.501, 1e-9)
    close(grid[np.argmax(vals >= 1.4 - 1e-12)], 2.0, 1e-9)
    for tt in (0.5, 2.5, 4.0):
        assert T_(A(tt)) >= tt and abs(A(T_(A(tt))) - A(tt)) < 2e-3


def check_bdg_constant_example():
    import sympy as sp
    r, s, t = sp.symbols('r s t', positive=True)
    val = 2 * sp.integrate(sp.integrate(r * s + 2 * r**2, (r, 0, s)), (s, 0, t))
    assert sp.simplify(val - sp.Rational(7, 12) * t**4) == 0
    z = sp.symbols('z')
    poly = sp.Poly((z**2 - 1)**4, z)
    mom = sum(c * (0 if k % 2 else sp.factorial2(k - 1) if k else 1) for (k,), c in poly.terms())
    assert mom == 60
    p, q = 4, sp.Rational(4, 3)
    assert sp.Rational(1, (2 * p)**(p // 2)) == sp.Rational(1, 64)
    cp = (q**p * p * (p - 1) / 2)**(p // 2)
    assert cp == sp.Rational(512, 27)**2
    assert cp * sp.Rational(7, 12) > 200
    assert q**4 * sp.Rational(15, 4) < 12


def check_added_examples():
    """本文の追加の例題の式。"""
    tau, d, y = sp.symbols("tau d y", positive=True)
    phi = lambda z: sp.exp(-z ** 2 / 2) / sp.sqrt(2 * sp.pi)
    Phi = lambda z: (1 + sp.erf(z / sp.sqrt(2))) / 2
    # 最大値の表現: g の偏微分と dt の項の打ち消し
    dg_d = -2 * (1 - Phi(d / sp.sqrt(tau)))
    dg_tau = phi(d / sp.sqrt(tau)) / sp.sqrt(tau)
    zero(-dg_tau + sp.diff(dg_d, d) / 2)
    def g(tv, dv):
        v, _ = integrate.quad(lambda yy: 2 * (1 - norm.cdf(yy / math.sqrt(tv))), dv, np.inf)
        return v
    for tv, dv in ((0.5, 0.3), (2.0, 1.0)):
        h = 1e-5
        close((g(tv + h, dv) - g(tv - h, dv)) / (2 * h), norm.pdf(dv / math.sqrt(tv)) / math.sqrt(tv), 1e-4)
    close(g(1.0, 0.0), math.sqrt(2 / math.pi), 1e-8)
    close(1 + float(dg_d.subs(d, 0)), 0.0)
    # OU: v(t) の微分は sigma^2 e^{2 kappa t}
    kap, sig, tt = sp.symbols("kappa sigma t", positive=True)
    zero(sp.diff(sig ** 2 * (sp.exp(2 * kap * tt) - 1) / (2 * kap), tt) - sig ** 2 * sp.exp(2 * kap * tt))
    # 二乗和の誤差: E V = 1/2, E V^2 = 7/12, Var V = 1/3
    uu, vv = sp.symbols("u v", positive=True)
    ev2 = 2 * sp.integrate(sp.integrate(uu * vv + 2 * uu ** 2, (uu, 0, vv)), (vv, 0, 1))
    zero(ev2 - sp.Rational(7, 12))
    zero(ev2 - sp.Rational(1, 4) - sp.Rational(1, 3))
    # 相関の分解
    r = sp.symbols("rho")
    zero((1 - 2 * r ** 2 + r ** 2) / (1 - r ** 2) - 1)
    # ランダムな分散の混合
    close(3 * (1 + 16) / 2, 51 / 2)
    assert 51 / 2 != 3 * (5 / 2) ** 2
    # ポアソンの特性関数（打ち切った和）
    k = np.arange(0, 80)
    for lam, w in ((0.7, 1.3), (2.0, 0.4)):
        lhs = np.sum(np.exp(1j * w * (k - lam)) * poisson.pmf(k, lam))
        assert abs(lhs - np.exp(lam * (np.exp(1j * w) - 1 - 1j * w))) < 1e-10


if __name__ == "__main__":
    print("Python", platform.python_version(), "NumPy", np.__version__, "SciPy", scipy.__version__, "SymPy", sp.__version__)
    for f in (check_levy_and_exponential, check_representation, check_bdg, check_exit_time,
              check_exercises, check_oscillating, check_discrete_identities, check_flat_and_clock,
              check_added_examples, check_bdg_constant_example):
        f()
        print("OK", f.__name__)
    print("all OK")
