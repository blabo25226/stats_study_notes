"""M5 第11章の本文と解答の数値・恒等式の検算。不一致なら非0で終わる。

使い方: python check_ch11.py          # 検算
        python check_ch11.py figure   # 検算と図 figs/ch11_average.pdf の作成

乱数は使わない。合格の基準（実行の前に決めた）
  - 理論が誤差 O(eps^p) を与える量は、eps を 0.1, 0.05, 0.025 の3段階にとり、
    両対数の傾きが p から 0.2 以内。
  - 境界層の定理の上界は、すべての eps で実際の最大誤差がそれ以下。
  - 設計書の検算（K=1, lambda=0.5, s(0)=1, c(0)=0）は、外部解の c の最大誤差が 0.5、
    合成近似の c の最大誤差が 0.0063, 0.0032, 0.0016（小数第4位まで一致、末位の差は 1 以内）。
  - 【結果を見た後の変更】定理の例（a=1+t, b=cos t）と演習C1(1)の合成近似は、最初の
    3段階では傾きが 0.68 と 0.53 で基準を外れた。最大誤差/eps が eps→0 で定数にゆっくり近づく
    （eps log(1/eps) 程度の補正がある）ためなので、この2つだけ eps = 0.00625, 0.003125, 0.0015625 で
    傾きを測る。誤差が定理の上界以下という基準は変えていない。
  - 常微分方程式は4次のルンゲ・クッタ法で解き、刻みを半分にしても最大誤差の変化が 1% 以内。
"""
import pathlib
import sys

import numpy as np

EPS = (0.1, 0.05, 0.025)
FINE = (0.00625, 0.003125, 0.0015625)
FAIL = []


def check(name, cond, info=""):
    print(("ok  " if cond else "NG  ") + name, info)
    if not cond:
        FAIL.append(name)


def slope(vals, eps=EPS):
    return float(np.polyfit(np.log(eps), np.log(vals), 1)[0])


def rk4(f, y0, T, n):
    t = np.linspace(0.0, T, n + 1)
    h = T / n
    y = [tuple(y0)]
    u = tuple(float(v) for v in y0)
    for i in range(n):
        s = t[i]
        k1 = f(s, u)
        k2 = f(s + h / 2, tuple(a + h / 2 * b for a, b in zip(u, k1)))
        k3 = f(s + h / 2, tuple(a + h / 2 * b for a, b in zip(u, k2)))
        k4 = f(s + h, tuple(a + h * b for a, b in zip(u, k3)))
        u = tuple(a + h / 6 * (b + 2 * c + 2 * d + e) for a, b, c, d, e in zip(u, k1, k2, k3, k4))
        y.append(u)
    return t, np.array(y)


def refined(errfun, n):
    """刻みを半分にして値の変化が 1% 以内であることも確かめる。"""
    a, b = np.array(errfun(n)), np.array(errfun(2 * n))
    check("    刻みの確認", bool(np.all(np.abs(a - b) <= 0.01 * np.abs(b) + 1e-12)))
    return b


# 11.1 eps x'' + x' + x = 0, x(0)=1, x'(0)=0
def opening():
    sups = []
    for e in EPS[1:] + (0.0125,):
        r = np.sqrt(1 - 4 * e)
        lp, lm = (-1 + r) / (2 * e), (-1 - r) / (2 * e)
        t = np.linspace(0, 5, 200001)
        x = (lm * np.exp(lp * t) - lp * np.exp(lm * t)) / (lm - lp)
        v = lm * lp * (np.exp(lp * t) - np.exp(lm * t)) / (lm - lp)
        check("例の初速度は0", abs(v[0]) < 1e-12)
        sups.append(np.max(np.abs(x - np.exp(-t))))
    check("例 x と e^{-t} の差は eps の1次", abs(slope(sups, (0.05, 0.025, 0.0125)) - 1) < 0.2, str(sups))


# 例題11.1 と 演習11.1
def linear_exact():
    t = np.linspace(0, 3, 30001)
    for e in EPS:
        y = 1 + t - e - (1 - e) * np.exp(-t / e)
        dy = 1 + (1 - e) / e * np.exp(-t / e)
        check("例題 方程式", np.max(np.abs(e * dy - (-y + 1 + t))) < 1e-10)
        check("例題 外部解の誤差の最大は1", abs(np.max(np.abs(y - (1 + t))) - 1) < 1e-12)
        check("例題 合成の誤差は eps 以下", abs(np.max(np.abs(y - (1 + t - np.exp(-t / e)))) - e) < 1e-6)
        check("例題 内部解との差", np.max(np.abs((y - (1 - np.exp(-t / e))) - (t - e + e * np.exp(-t / e)))) < 1e-12)
        z = 2 + t - e / 2 - (2 - e / 2) * np.exp(-2 * t / e)
        dz = 1 + (4 - e) / e * np.exp(-2 * t / e)
        check("演習A1 方程式", np.max(np.abs(e * dz - (-2 * z + 4 + 2 * t))) < 1e-9)
        check("演習A1 合成の誤差", np.max(np.abs(z - (2 + t - 2 * np.exp(-2 * t / e)))) <= e / 2 + 1e-12)


# 定理11.x の上界: a=1+t, b=cos t, eta=2, T=2
def layer_bound():
    T, eta = 2.0, 2.0
    g = np.linspace(0, T, 200001)
    y0 = np.cos(g) / (1 + g)
    dy0 = -np.sin(g) / (1 + g) - np.cos(g) / (1 + g) ** 2
    alpha, A, M1, D = 1.0, 1.0, np.max(np.abs(dy0)), eta - 1.0

    def errs(n, eps=EPS):
        out = []
        for e in eps:
            t, y = rk4(lambda s, u: ((-(1 + s) * u[0] + np.cos(s)) / e,), (eta,), T, n)
            comp = np.cos(t) / (1 + t) + D * np.exp(-t / e)
            out.append(np.max(np.abs(y[:, 0] - comp)))
        return out

    v = refined(errs, 4000)
    for e, w in zip(EPS, v):
        check("境界層の定理の上界", w <= e * (M1 / alpha + A * D / alpha**2), f"{w:.5f}")
    f = errs(int(T / FINE[-1] * 20), FINE)
    check("合成の誤差は eps の1次", abs(slope(f, FINE) - 1) < 0.2, f"{slope(f, FINE):.3f}")


# 反例: b = sqrt(t)
def sqrt_cex():
    def errs(n):
        out = []
        for e in EPS:
            t, y = rk4(lambda s, u: ((-u[0] + np.sqrt(s)) / e,), (0.0,), 1.0, n)
            out.append(np.max(np.abs(y[:, 0] - np.sqrt(t))))
        return out

    v = np.array(errs(80000))
    check("b=sqrt(t) では eps^{1/2}", abs(slope(v) - 0.5) < 0.1, f"{slope(v):.3f} {v / np.sqrt(EPS)}")


# 設計書の検算（ミカエリス・メンテン）
def mm():
    K, lam, T = 1.0, 0.5, 5.0

    def run(per):
        cerr, serr, outer = [], [], []
        for e in EPS:
            def f(s, u):
                x, y, z = u
                return (-x + (x + K - lam) * y, (x - (x + K) * y) / e, -lam * z / (z + K))

            t, u = rk4(f, (1.0, 0.0, 1.0), T, int(T / e * per))
            x, y, x0 = u[:, 0], u[:, 1], u[:, 2]
            h = x0 / (x0 + K)
            cerr.append(np.max(np.abs(y - (h - np.exp(-(K + 1) * t / e) / (1 + K)))))
            serr.append(np.max(np.abs(x - x0)))
            outer.append(np.max(np.abs(y - h)))
        return cerr, serr, outer

    c1, s1, o1 = run(20)
    c2, s2, o2 = run(40)
    c3, s3, o3 = run(80)
    check("MM 刻み3段階", np.allclose(c1, c3, rtol=1e-2) and np.allclose(s2, s3, rtol=1e-2))
    print("    c composite", np.round(c3, 5), "s", np.round(s3, 5), "outer", np.round(o3, 4))
    check("MM 表の s の値", [f"{x:.2g}" for x in s3] == ["0.035", "0.018", "0.0091"], str(s3))
    check("MM 外部解の c の誤差は 0.5", np.allclose(o3, 0.5, atol=1e-12))
    check("MM 合成の c の誤差は設計書の値", np.all(np.abs(np.round(c3, 4) - np.array([0.0063, 0.0032, 0.0016])) <= 1.0001e-4))
    check("MM c の次数", abs(slope(c3) - 1) < 0.2, f"{slope(c3):.3f}")
    check("MM s の次数", abs(slope(s3) - 1) < 0.2, f"{slope(s3):.3f}")


# 反例11.10: f=1, g=-(y-x)^3。z=y-x は eps z' = -z^3 - eps、Z=(1+2t/eps)^{-1/2}
def cubic_cex():
    eps = (1e-3, 1.25e-4, 1.5625e-5)
    end, sup = [], []
    for e in eps:
        t, u = rk4(lambda s, q: ((-q[0] ** 3 - e) / e,), (1.0,), 1.0, int(20 / e))
        w = u[:, 0] - 1 / np.sqrt(1 + 2 * t / e)
        a = e ** (1 / 3)
        check("反例 z(T) <= -a/2", u[-1, 0] <= -a / 2, f"{u[-1, 0] / a:.4f}")
        check("反例 -(4eps)^{1/3} <= z-Z <= 0", np.max(w) <= 1e-12 and np.min(w) >= -(4 * e) ** (1 / 3))
        end.append(abs(w[-1]))
        sup.append(np.max(np.abs(w)))
    check("反例の t=T の誤差は eps^{1/3}", abs(slope(end, eps) - 1 / 3) < 0.05, str(end))
    check("反例の最大誤差は eps^{1/3}", abs(slope(sup, eps) - 1 / 3) < 0.05, str(sup))


def period_duffing(A, e, n=2000):
    th = (np.arange(n) + 0.5) * (np.pi / 2) / n
    return 4 * np.sum(1 / np.sqrt(1 + e * A**2 * (1 + np.sin(th) ** 2) / 2)) * (np.pi / 2) / n


def duffing():
    d = [abs(2 * np.pi / period_duffing(1.0, e) - (1 + 3 * e / 8)) for e in EPS]
    check("ダフィングの振動数の残りは eps の2次", abs(slope(d) - 2) < 0.2, f"{slope(d):.3f}")
    om = 2 * np.pi / period_duffing(1.0, 0.1)
    print("    eps=0.1: omega =", om, "approx", 1 + 0.3 / 8)
    check("本文の振動数 1.0367 と 1.0375", f"{om:.4f}" == "1.0367" and abs((1 + 0.3 / 8) - 1.0375) < 1e-12)


def averaging():
    tau1 = 5.0

    def vdp(e, per=60):
        return rk4(lambda s, u: (u[1], -u[0] - e * (u[0] ** 2 - 1) * u[1]), (0.5, 0.0), tau1 / e, int(tau1 / e * per))

    def amp(tau):
        return 2 / np.sqrt(1 + (4 / 0.25 - 1) * np.exp(-tau))

    v, w, z = [], [], []
    for e in EPS:
        t, u = vdp(e)
        v.append(np.max(np.abs(u[:, 0] - amp(e * t) * np.cos(t))))
        t, u = rk4(lambda s, q: (q[1], -q[0] - e * q[0] ** 3), (1.0, 0.0), 1 / e, int(60 / e))
        w.append(np.max(np.abs(u[:, 0] - np.cos((1 + 3 * e / 8) * t))))
        A = 1.0
        t, u = rk4(lambda s, q: (q[1], -q[0] - e * (2 * q[1] + q[0] ** 3)), (A, 0.0), tau1 / e, int(tau1 / e * 60))
        z.append(np.max(np.abs(u[:, 0] - A * np.exp(-e * t) * np.cos(t + 3 * A**2 / 16 * (1 - np.exp(-2 * e * t))))))
    print("    vdp", np.round(v, 4), "duffing", np.round(w, 4), "damped", np.round(z, 4))
    check("ファン・デル・ポールの平均化は eps の1次", abs(slope(v) - 1) < 0.2, f"{slope(v):.3f}")
    check("ダフィングの平均化は eps の1次", abs(slope(w) - 1) < 0.2, f"{slope(w):.3f}")
    check("演習B1 は eps の1次", abs(slope(z) - 1) < 0.2, f"{slope(z):.3f}")
    # 平均の式（角度について数値積分）
    th = 2 * np.pi * np.arange(64) / 64
    for a, b in ((0.7, -0.4), (1.9, 0.8)):
        x, xd = a * np.cos(th) + b * np.sin(th), -a * np.sin(th) + b * np.cos(th)
        for N, fa, fb in (
            (-(x**2 - 1) * xd, 0.5 * (1 - (a * a + b * b) / 4) * a, 0.5 * (1 - (a * a + b * b) / 4) * b),
            (-x**3, 3 / 8 * (a * a + b * b) * b, -3 / 8 * (a * a + b * b) * a),
            (-2 * xd - x**3, -a + 3 / 8 * (a * a + b * b) * b, -b - 3 / 8 * (a * a + b * b) * a),
        ):
            check("平均した右辺", abs(np.mean(-N * np.sin(th)) - fa) < 1e-12 and abs(np.mean(N * np.cos(th)) - fb) < 1e-12)
    # 演習A3
    x0 = 0.3
    r = []
    for e in EPS:
        t, u = rk4(lambda s, q: (e * (2 * q[0] * np.cos(s) ** 2 - q[0] ** 2),), (x0,), 3 / e, int(3 / e * 40))
        r.append(np.max(np.abs(u[:, 0] - 1 / (1 + (1 / x0 - 1) * np.exp(-e * t)))))
    check("演習A3 は eps の1次", abs(slope(r) - 1) < 0.2, f"{slope(r):.3f}")


def averaging_cex():
    v = [2 * e * (np.sqrt(1 + 1 / e) - 1) for e in (1e-4, 1e-5, 1e-6)]
    check("周期性を外すと eps^{1/2}", abs(slope(v, (1e-4, 1e-5, 1e-6)) - 0.5) < 0.02)
    e, x0 = 0.1, 0.7
    t = np.linspace(0, 40, 4001)
    x = x0 * np.exp(e * t) + e * (np.sin(t) - e * np.cos(t) + e * np.exp(e * t)) / (1 + e**2)
    dx = e * x0 * np.exp(e * t) + e * (np.cos(t) + e * np.sin(t) + e**2 * np.exp(e * t)) / (1 + e**2)
    check("x'=eps(x+cos t) の解", np.max(np.abs(dx - e * (x + np.cos(t)))) < 1e-10 and abs(x[0] - x0) < 1e-14)


def wkb():
    for n in (1, 2, 5):
        lam = (n * np.pi / np.log(2)) ** 2 + 0.25
        t, u = rk4(lambda s, q: (q[1], -lam * q[0] / (1 + s) ** 2), (0.0, 1.0), 1.0, 4000)
        mu = np.sqrt(lam - 0.25)
        check("固有値の厳密解", abs(u[-1, 0]) < 1e-7 and np.max(np.abs(u[:, 0] - np.sqrt(1 + t) * np.sin(mu * np.log1p(t)) / mu)) < 1e-7)
    h = 1e-4
    for x in (0.3, 1.0, 2.0):
        A = lambda s: s ** (-0.25)
        d2 = (A(x + h) - 2 * A(x) + A(x - h)) / h**2
        check("(Q^{-1/4})''/Q^{-1/4} = 5/(16x^2)", abs(d2 / A(x) - 5 / (16 * x**2)) < 1e-5)


def manifolds():
    for e in (0.3, 0.05):
        x = np.linspace(-1, 1, 11)
        check("y=x/(1-eps) は不変", np.allclose(e * (-x) / (1 - e), -x / (1 - e) + x))
        check("y=x^2/(1-2eps) は不変", np.allclose(e * (-2 * x**2) / (1 - 2 * e), -x**2 / (1 - 2 * e) + x**2))


def boundary_value():
    w, v = [], []
    for e in FINE:
        r = np.sqrt(1 - 4 * e)
        lp, lm = (-1 + r) / (2 * e), (-1 - r) / (2 * e)
        t = np.linspace(0, 1, 800001)
        y = (np.exp(lp * t) - np.exp(lm * t)) / (np.exp(lp) - np.exp(lm))
        v.append(np.max(np.abs(y - (np.exp(1 - t) - np.exp(1 - t / e)))))
    for e in EPS:
        r = np.sqrt(1 - 4 * e)
        lp, lm = (-1 + r) / (2 * e), (-1 - r) / (2 * e)
        t = np.linspace(0, 1, 100001)
        q = 1 - t
        D = np.exp(lp) - np.exp(lm)
        y = (np.exp(lp * q) - np.exp(lm * q)) / D
        dy = -(lp * np.exp(lp * q) - lm * np.exp(lm * q)) / D
        d2y = (lp**2 * np.exp(lp * q) - lm**2 * np.exp(lm * q)) / D
        check("演習C1(3) 方程式と境界値", np.max(np.abs(e * d2y - dy + y)) < 1e-8 and abs(y[0] - 1) < 1e-12 and abs(y[-1]) < 1e-12)
        w.append(np.max(np.abs(y - (np.exp(t) - np.exp(1 - (1 - t) / e)))))
    check("演習C1(3) の誤差は eps の定数倍以下", all(x <= 3 * e for x, e in zip(w, EPS)), str(np.round(w, 4)))
    check("演習C1 は eps の1次", abs(slope(v, FINE) - 1) < 0.2, f"{slope(v, FINE):.3f} {np.round(v, 4)}")


# 定理11.4 (b)(c): 外部解と内部解の誤差
def layer_bc():
    T, eta, delta, L = 2.0, 2.0, 0.5, 5.0
    D = eta - 1.0
    outer_all, outer_far, inner_all, inner_near = [], [], [], []
    for e in FINE:
        t, u = rk4(lambda s, q: ((-(1 + s) * q[0] + np.cos(s)) / e,), (eta,), T, int(T / e * 20))
        y0 = np.cos(t) / (1 + t)
        out = np.abs(u[:, 0] - y0)
        inn = np.abs(u[:, 0] - (1 + D * np.exp(-t / e)))
        outer_all.append(np.max(out))
        outer_far.append(np.max(out[t >= delta]))
        inner_all.append(np.max(inn))
        inner_near.append(np.max(inn[t <= e * L]))
        limit = np.max(np.abs(y0 - 1))
    check("定理11.4(b) 全区間の外部解の誤差は |Delta| に近づく", all(x >= abs(D) - 1e-12 for x in outer_all) and abs(outer_all[-1] - abs(D)) < 0.01)
    check("定理11.4(b) 層の外では eps の1次", abs(slope(outer_far, FINE) - 1) < 0.2, f"{slope(outer_far, FINE):.3f}")
    check("定理11.4(c) 内部解の誤差の極限", abs(inner_all[-1] - limit) < 0.01, f"{inner_all[-1]:.4f} {limit:.4f}")
    check("定理11.4(c) 層の近くでは eps の1次", abs(slope(inner_near, FINE) - 1) < 0.2, f"{slope(inner_near, FINE):.3f}")


# 演習B4(演習11.7): Z と爆発時刻
def exercise_b4():
    t, u = rk4(lambda s, q: (-q[0] * (1 + q[0]),), (-0.5,), 10.0, 4000)
    check("演習B4 Z=-1/(1+e^tau)", np.max(np.abs(u[:, 0] + 1 / (1 + np.exp(t)))) < 1e-9)
    for eta in (-0.5, -2.0):
        for e in EPS:
            dt = e / abs(eta) / 20000
            x, y, s = 1.0, eta, 0.0
            while y > -1e4 and s < 2 * e / abs(eta):
                def f(a, b):
                    return -a, b * (a - b) / e
                h = min(dt, 0.001 * e / abs(y))
                k1 = f(x, y)
                k2 = f(x + h / 2 * k1[0], y + h / 2 * k1[1])
                k3 = f(x + h / 2 * k2[0], y + h / 2 * k2[1])
                k4 = f(x + h * k3[0], y + h * k3[1])
                x += h / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
                y += h / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
                s += h
            check("演習B4 発散は eps/|eta| より前", y <= -1e4 and s < e / abs(eta), f"{s:.5f}")


# 演習C2(演習11.9): Q=1+x, [0,1] で |y-W| が eps の1次
def exercise_c2():
    eps = (0.05, 0.025, 0.0125)
    err = []
    for e in eps:
        def W(x):
            return (1 + x) ** -0.25 * np.exp(1j * (2 / 3) * ((1 + x) ** 1.5 - 1) / e)
        dW0 = -0.25 + 1j / e
        def f(s, q):
            return (q[2], q[3], -(1 + s) * q[0] / e**2, -(1 + s) * q[1] / e**2)
        t, u = rk4(f, (1.0, 0.0, dW0.real, dW0.imag), 1.0, int(40 / e))
        err.append(np.max(np.abs(u[:, 0] + 1j * u[:, 1] - W(t))))
    check("演習C2 は eps の1次", abs(slope(err, eps) - 1) < 0.2, f"{slope(err, eps):.3f}")


# 演習D1(演習11.10): 2つの極限の右辺の関係
def exercise_d1():
    al, dm, koff = 2.0, 0.7, 1.3
    m = np.linspace(0.1, 5, 50)
    kon = 0.4 * (1 + m**2)
    fast = al * kon / (kon + koff) - dm * m
    slow = kon * (al / dm - m) - koff * m
    check("演習D1 速い極限 = dm/(kon+koff) * 遅い極限", np.allclose(fast, dm / (kon + koff) * slow, atol=1e-12))


# 演習D2(演習11.11): 周期の主な項 (3-2 log 2) mu
def exercise_d2():
    ratio = []
    for mu in (10.0, 20.0, 40.0):
        def f(x, y):
            return mu * (y - x**3 / 3 + x), -x / mu
        h = 0.05 / mu
        x, y, s, cross = 2.0, 0.0, 0.0, []
        while len(cross) < 3:
            k1 = f(x, y)
            k2 = f(x + h / 2 * k1[0], y + h / 2 * k1[1])
            k3 = f(x + h / 2 * k2[0], y + h / 2 * k2[1])
            k4 = f(x + h * k3[0], y + h * k3[1])
            xn = x + h / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
            y += h / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
            if x < 0 <= xn:
                cross.append(s + h * (-x) / (xn - x))
            x, s = xn, s + h
        ratio.append((cross[2] - cross[1]) / ((3 - 2 * np.log(2)) * mu))
    check("演習D2 周期と主な項の比は 1 に近づく", ratio[0] > ratio[1] > ratio[2] > 1 and ratio[2] < 1.15, str(np.round(ratio, 4)))


def figure():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": ["Yu Gothic", "MS Gothic", "DejaVu Sans"], "mathtext.fontset": "cm",
                         "axes.unicode_minus": False, "pdf.fonttype": 42})
    e = 0.1
    t, u = rk4(lambda s, q: (q[1], -q[0] - e * (q[0] ** 2 - 1) * q[1]), (0.5, 0.0), 60.0, 3000)
    R = 2 / np.sqrt(1 + 15 * np.exp(-e * t))
    fig, ax = plt.subplots(figsize=(6.0, 2.4))
    ax.plot(t, u[:, 0], lw=0.9, color="#1F4E79", label="数値解 $x(t)$")
    ax.plot(t, R, "--", lw=1.2, color="#A12A2A", label=r"$\pm R(\varepsilon t)$")
    ax.plot(t, -R, "--", lw=1.2, color="#A12A2A")
    ax.set_xlabel("$t$")
    ax.set_ylabel("$x$")
    ax.set_ylim(-2.3, 3.0)
    ax.legend(loc="upper left", ncol=2, fontsize=8, frameon=False)
    fig.tight_layout()
    out = pathlib.Path(__file__).resolve().parent.parent / "figs" / "ch11_average.pdf"
    fig.savefig(out)
    print("wrote", out.name)


if __name__ == "__main__":
    print("numpy", np.__version__, "python", sys.version.split()[0])
    for fn in (opening, linear_exact, layer_bound, layer_bc, sqrt_cex, mm, cubic_cex, duffing, averaging, averaging_cex, wkb, manifolds,
               boundary_value, exercise_b4, exercise_c2, exercise_d1, exercise_d2):
        fn()
    if "figure" in sys.argv[1:]:
        figure()
    print("NG:", len(FAIL), FAIL)
    sys.exit(1 if FAIL else 0)
