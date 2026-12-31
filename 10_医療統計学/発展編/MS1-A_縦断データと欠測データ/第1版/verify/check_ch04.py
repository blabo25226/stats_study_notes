"""MS1-A 第4章の本文と解答の数値・反例・恒等式の検算。不一致なら非0で終わる。"""
import itertools
import sys

import numpy as np
from scipy.integrate import dblquad, quad
from scipy.optimize import brentq, minimize, minimize_scalar
from scipy.special import expit, gamma, gammaln, logit, logsumexp
from scipy.stats import norm

import sim_ch04 as S

N_OK = 0


def check(cond, name):
    global N_OK
    if not cond:
        raise AssertionError(name)
    N_OK += 1


def close(a, b, tol, name):
    check(abs(a - b) <= tol, f"{name}: {a} != {b}")


Z, W = np.polynomial.hermite_e.hermegauss(200)
W = W / W.sum()
mz = lambda eta, s: float((W * expit(eta + s * Z)).sum())


def intro():
    # reidai 4.1、演習A1：2つの型
    for o1, o2, k, ans in ((0.25, 4.0, 4.0, 2.58), (1 / 3, 3.0, 3.0, 7 / 3)):
        p = lambda o: o / (1 + o)
        m0, m1 = (p(o1) + p(o2)) / 2, (p(k * o1) + p(k * o2)) / 2
        close(m1 / (1 - m1) / (m0 / (1 - m0)), ans, 0.006, "two types")


def links():
    # 定理：プロビット・対数（別の方法 = 直接の数値積分と比較）
    rng = np.random.default_rng(1)
    for _ in range(20):
        a = rng.normal(size=(2, 2))
        G = a @ a.T + 0.1 * np.eye(2)
        x = rng.uniform(-1.5, 1.5)
        zv = np.array([1.0, x])
        eta = rng.normal()
        sd = np.sqrt(zv @ G @ zv)
        num = quad(lambda u: norm.cdf(eta + sd * u) * norm.pdf(u), -12, 12, epsabs=1e-13)[0]
        close(num, norm.cdf(eta / np.sqrt(1 + zv @ G @ zv)), 1e-9, "probit")
        L = np.linalg.cholesky(G)
        t1, w1 = np.polynomial.hermite_e.hermegauss(60)
        w1 = w1 / w1.sum()
        num2 = sum(wa * wb * np.exp(eta + zv @ L @ [ua, ub])
                   for ua, wa in zip(t1, w1) for ub, wb in zip(t1, w1))
        close(num2 / np.exp(eta + zv @ G @ zv / 2), 1, 1e-8, "log link")
    # 反例：独立性を外す
    close(2 * quad(lambda b: norm.cdf(b) * norm.pdf(b), 0, 12)[0], 0.75, 1e-10, "3/4")
    r = quad(lambda b: np.exp(b) * norm.pdf(b), 0, 30)[0] / quad(lambda b: np.exp(b) * norm.pdf(b), -30, 0)[0]
    close(r, norm.cdf(1) / norm.cdf(-1), 1e-9, "log ratio")
    close(0.8413 / 0.1587, 5.30, 0.005, "table ratio")
    # ロジットで条件つき -0.5 でも周辺の対数オッズ比は正
    p1 = 2 * quad(lambda b: expit(-0.5 + b) * norm.pdf(b), 0, 30)[0]
    p0 = 2 * quad(lambda b: expit(b) * norm.pdf(b), -30, 0)[0]
    check(logit(p1) - logit(p0) > 0, "sign reversal")
    # 両端の極限
    for s in (1, 2):
        for e, lim in ((-25, s * s / 2), (25, -s * s / 2)):
            m = quad(lambda u: expit(e + s * u) * norm.pdf(u), -15, 15, epsabs=0, epsrel=1e-12,
                     points=[-e / s if abs(e / s) < 15 else 0])[0]
            if e < 0:
                close(logit(m) - e, lim, 1e-4, "tail limit")
            else:
                close(-(logit(quad(lambda u: expit(-e + s * u) * norm.pdf(u), -15, 15, epsabs=0,
                                   epsrel=1e-12)[0])) - e, lim, 1e-4, "tail limit+")


def attenuation():
    c = 16 * np.sqrt(3) / (15 * np.pi)
    close(c, 0.588, 5e-4, "c")
    close(c * c, 0.346, 5e-4, "c2")
    exact = {1: 0.832, 2: 0.609, 3: 0.461}
    approx = {1: 0.862, 2: 0.648, 3: 0.493}
    for s in (1, 2, 3):
        close(logit(mz(0, s)) - logit(mz(-1, s)), exact[s], 6e-4, "exact OR")
        close(1 / np.sqrt(1 + c * c * s * s), approx[s], 6e-4, "approx OR")
    u = np.linspace(-20, 20, 400001)
    md = lambda k: np.abs(expit(u) - norm.cdf(k * u)).max()
    r = minimize_scalar(md, bounds=(0.55, 0.63), method="bounded", options={"xatol": 1e-7})
    close(r.x, 0.5876, 2e-4, "minimax c")
    close(md(c), 0.0095, 1e-4, "max diff c")
    close(md(np.sqrt(2 * np.pi) / 4), 0.0177, 5e-4, "slope")
    close(md(np.sqrt(3) / np.pi), 0.0227, 5e-4, "variance")
    # 図の座標（いくつか）
    for e0, s, v in ((-10, 1, 1.000), (-5, 2, 0.778), (-1, 3, 0.461), (4, 2, 0.778), (9, 3, 0.799)):
        close(logit(mz(e0 + 1, s)) - logit(mz(e0, s)), v, 6e-4, "figure")
    # 周辺の差 < 条件つきの差（正規でない b、凹な I）
    rng = np.random.default_rng(2)
    links = [(expit, logit), (norm.cdf, norm.ppf),
             (lambda e: -np.expm1(-np.exp(e)), lambda p: np.log(-np.log1p(-p)))]
    for h, g in links:
        for _ in range(300):
            b = rng.uniform(-2, 2, 3)
            pr = rng.dirichlet(np.ones(3))
            e0, e1 = sorted(rng.uniform(-1.5, 1.0, 2))
            if e1 - e0 < 0.05 or np.ptp(b) < 0.3 or pr.min() < 0.05:
                continue
            d = g(pr @ h(e1 + b)) - g(pr @ h(e0 + b))
            check(0 < d < e1 - e0, "attenuation")
    # コーシーのリンクの反例
    h = lambda e: 0.5 + np.arctan(e) / np.pi
    g = lambda p: np.tan(np.pi * (p - 0.5))
    m = lambda e: (h(e + 3) + h(e - 3)) / 2
    close(m(-6), 0.0688, 1e-4, "cauchit m-6")
    close(m(-5), 0.0936, 1e-4, "cauchit m-5")
    close(g(m(-5)) - g(m(-6)), 1.25, 0.005, "cauchit")
    # 狭義凹性の式
    for p in (0.1, 0.4, 0.8):
        close(1 / (np.pi * (1 + np.tan(np.pi * (p - 0.5)) ** 2)), np.sin(np.pi * p) ** 2 / np.pi, 1e-12, "I")


def rel_error(n, y, sg=1.0, eta=0.0):
    bh = S.mode(np.array([eta]), np.array([float(y)]), n, sg, 200)[0]
    h = lambda b: y * (eta + b) - n * np.logaddexp(0, eta + b) - b * b / (2 * sg ** 2)
    p = expit(eta + bh)
    H = n * p * (1 - p) + 1 / sg ** 2
    I = quad(lambda b: np.exp(h(b) - h(bh)), bh - 40, bh + 40, points=[bh], limit=400, epsabs=0, epsrel=1e-12)[0]
    return I / np.sqrt(2 * np.pi / H) - 1, bh, H


def laplace():
    # 1点の適応求積 = ラプラス近似（2次元、行列を使って直接）
    y = np.array([1.0, 0, 1, 1])
    X = np.array([[1, 0], [1, 1], [1, 2], [1, 3]], float)
    Gi = np.linalg.inv(np.array([[1.0, 0.3], [0.3, 0.5]]))
    psi = lambda b: -np.sum(y * (X @ b) - np.logaddexp(0, X @ b)) + b @ Gi @ b / 2
    r = minimize(psi, np.zeros(2), method="BFGS", options={"gtol": 1e-10})
    p = expit(X @ r.x)
    H = X.T @ np.diag(p * (1 - p)) @ X + Gi
    A = np.linalg.cholesky(np.linalg.inv(H))
    lap = 2 * np.pi / np.sqrt(np.linalg.det(H)) * np.exp(-r.fun)
    z1, w1 = np.array([0.0]), np.array([1.0])
    agh = sum((2 * np.pi) * abs(np.linalg.det(A)) * wa * wb * np.exp(-psi(r.x + A @ [a, b]) + (a * a + b * b) / 2)
              for a, wa in zip(z1, w1) for b, wb in zip(z1, w1))
    close(agh / lap, 1, 1e-10, "1pt")
    # O(1/n) と極限 0.361
    vals = [n * rel_error(n, n // 4)[0] for n in (64, 256, 1024)]
    close(vals[-1], 0.355, 0.002, "n rel")
    p = 0.25
    p2 = p * (1 - p)
    p3 = p2 * (1 - 2 * p)
    p4 = p2 * (1 - 6 * p2)
    close(5 * p3 ** 2 / (24 * p2 ** 3) - p4 / (8 * p2 ** 2), 0.361, 5e-4, "coef")
    # M3 定理6.10 の C1 から、事前分布を含む最頻値との差を引いた値でも同じ
    c = np.log(p / (1 - p))
    g1, g2 = -c, c * c - 1
    C1 = g2 / (2 * p2) - g1 * p3 / (2 * p2 ** 2) + 5 * p3 ** 2 / (24 * p2 ** 3) - p4 / (8 * p2 ** 2)
    d = c * c / (2 * p2) + c * p3 / (2 * p2 ** 2) - 1 / (2 * p2)
    close(C1 - d, 0.361, 5e-4, "C1-d")
    # 反例：全員0
    want = {4: 0.04, 16: 0.11, 64: 0.41, 256: 1.7, 1024: 6.7}
    for n, v in want.items():
        e, bh, H = rel_error(n, 0)
        close(n * e, v, 0.05 if v > 1 else 0.005, "zero")
        if n == 4:
            close(bh, -1.04, 0.005, "bh4")
        if n == 1024:
            close(bh, -5.27, 0.005, "bh1024")
            close(H, 6.2, 0.05, "H1024")
    # reidai
    ex = quad(lambda u: expit(2 * u) * (1 - expit(2 * u)) * norm.pdf(u), -12, 12)[0]
    close(ex, 0.151, 5e-4, "exact")
    close(1 / (4 * np.sqrt(3)), 0.144, 4e-4, "lap")
    close(ex / (1 / (4 * np.sqrt(3))) - 1, 0.05, 0.002, "rel")


def fixed_n():
    x, s = np.zeros(3), np.arange(3.0)
    pr = 2 * S.true_probs(2, 2.0, (-1.0, 0.0))[:3]
    # 真の確率を別の方法（quad）でも確かめる
    q = [quad(lambda u: (2 if k == 1 else 1) * expit(-1 + 2 * u) ** k * expit(1 - 2 * u) ** (2 - k)
              * norm.pdf(u), -12, 12)[0] for k in range(3)]
    check(np.allclose(q, pr, atol=1e-9), "true probs")
    nodes, wts = S.NODES["Laplace"]
    f = lambda th: -np.dot(pr, S.loglik((th[0], 0.0, th[1]), x, s, 2, nodes, wts))
    e = 1e-5
    g = [-(f(np.array([-1, 2]) + v) - f(np.array([-1, 2]) - v)) / (2 * e) for v in np.eye(2) * e]
    close(g[0], -0.0085, 1e-4, "grad0")
    close(g[1], -0.0175, 1e-4, "grad1")
    r = minimize(f, [-1, 2], method="Nelder-Mead", options={"xatol": 1e-9, "fatol": 1e-14, "maxiter": 4000})
    close(r.x[0], -0.935, 1e-3, "lim b0")
    close(r.x[1], 1.60, 5e-3, "lim sg")
    # 正確な尤度の極限は真値で最大
    z15, w15 = np.polynomial.hermite_e.hermegauss(80)
    fx = lambda th: -np.dot(pr, S.loglik((th[0], 0.0, th[1]), x, s, 2, z15, w15 / w15.sum()))
    r2 = minimize(fx, [-0.5, 1.5], method="Nelder-Mead", options={"xatol": 1e-9, "fatol": 1e-14, "maxiter": 4000})
    check(np.allclose(r2.x, [-1, 2], atol=2e-3), f"exact ML limit {r2.x}")
    # 本文の K→∞ の値（PQL、ラプラス）
    x, s = S.patterns(2)
    pr = S.true_probs(2, 2.0)
    close(S.fit(pr, x, s, 2, "PQL")[1], 0.648, 1e-3, "pql lim")
    close(S.fit(pr, x, s, 2, "Laplace", (-1, 1, 2))[1], 0.923, 1e-3, "lap lim")


def pql():
    # 1歩 = ヘンダーソン = フィッシャーのスコア法（任意の値で）
    rng = np.random.default_rng(3)
    X = np.column_stack([np.ones(12), rng.normal(size=12)])
    Zm = np.kron(np.eye(3), np.ones((4, 1)))
    y = rng.integers(0, 2, 12).astype(float)
    Gi = np.eye(3) / 1.7
    for link in ("logit", "probit"):
        beta, b = rng.normal(size=2) * 0.3, rng.normal(size=3) * 0.3
        eta = X @ beta + Zm @ b
        if link == "logit":
            mu = expit(eta); dmu = mu * (1 - mu)
        else:
            mu = norm.cdf(eta); dmu = norm.pdf(eta)
        v = mu * (1 - mu)
        Wm = np.diag(dmu ** 2 / v)
        ys = eta + (y - mu) / dmu
        M = np.hstack([X, Zm])
        C = M.T @ Wm @ M
        C[2:, 2:] += Gi
        new = np.linalg.solve(C, M.T @ Wm @ ys)
        score = M.T @ ((y - mu) * dmu / v)
        score[2:] -= Gi @ b
        check(np.allclose(new, np.concatenate([beta, b]) + np.linalg.solve(C, score)), "henderson " + link)
    # 演習B3
    Xm = np.ones((8, 1)); Zb = np.kron(np.eye(2), np.ones((4, 1)))
    yy = np.array([1, 1, 1, 1, 1, 1, 0, 0.0])
    M = np.hstack([Xm, Zb]); C = M.T @ M * 0.25; C[1:, 1:] += np.eye(2)
    sol = np.linalg.solve(C, M.T @ (0.25 * 4 * (yy - 0.5)))
    check(np.allclose(sol, [1, 0.5, -0.5]), "B3")


def incidental():
    rng = np.random.default_rng(4)
    K, beta = 2000000, 0.7
    a = rng.uniform(-2, 2, K)
    y1 = rng.random(K) < expit(a)
    y2 = rng.random(K) < expit(a + beta)
    n01 = np.sum(~y1 & y2); n10 = np.sum(y1 & ~y2)
    close(np.log(n01 / n10), beta, 0.02, "conditional")
    # 断面尤度を数値的に（alpha を消す）
    def prof(bt):
        tot = 0
        for y1_, y2_, c in ((0, 1, n01), (1, 0, n10)):
            r = minimize_scalar(lambda al: -(al * 1 + bt * y2_ - np.log1p(np.exp(al)) - np.log1p(np.exp(al + bt))),
                                bounds=(-20, 20), method="bounded", options={"xatol": 1e-10})
            tot += c * r.fun
        return tot
    r = minimize_scalar(prof, bounds=(-3, 5), method="bounded", options={"xatol": 1e-9})
    close(r.x, 2 * np.log(n01 / n10), 1e-5, "profile 2x")
    close(30 / 12, 2.5, 1e-12, "pairs")
    close(2.5 ** 2, 6.25, 1e-12, "pairs2")


def misspec():
    z, w = np.polynomial.hermite_e.hermegauss(150)
    w = w / w.sum()

    def bdist(kind, x, sd=2.0):
        if kind == "normal":
            return sd * z, w
        if kind == "two":
            return np.array([-sd, sd]), np.array([.5, .5])
        if kind == "exp":
            t, u = np.polynomial.laguerre.laggauss(150)
            return sd * (t - 1), u / u.sum()
        return (1.0 if x == 0 else 3.0) * z, w

    def fit(P, E, n_of):
        """P: パターン確率、E: (x, s) の列。各行の対数尤度は block ごとに和。"""
        def nll(th):
            a0, a1, ls = th
            sg = np.exp(ls)
            ll = 0
            for x, s, m in E:
                u = a0 + a1 * x + sg * z
                ll = ll + s[None, :] * u[:, None] - m * np.logaddexp(0, u)[:, None]
            return -np.dot(P, logsumexp(ll + np.log(w)[:, None], axis=0))
        r = minimize(nll, [-1.0, 1.0, np.log(2)], method="BFGS", options={"gtol": 1e-10})
        return np.array([r.x[0], r.x[1], np.exp(r.x[2])])

    def between(kind, b1=1.0, n=5):
        s = np.arange(n + 1.0)
        C = np.exp(gammaln(n + 1) - gammaln(s + 1) - gammaln(n - s + 1))
        out = []
        for x in (0, 1):
            b, u = bdist(kind, x)
            p = expit(-1 + b1 * x + b)
            out.append(0.5 * C * ((p[:, None] ** s) * ((1 - p[:, None]) ** (n - s)) * u[:, None]).sum(0))

        def nll(th):
            a0, a1, ls = th
            tot = 0
            for x in (0, 1):
                e = a0 + a1 * x + np.exp(ls) * z
                ll = s[None, :] * e[:, None] - n * np.logaddexp(0, e)[:, None] + np.log(w)[:, None]
                tot -= np.dot(out[x], logsumexp(ll, axis=0))
            return tot
        r = minimize(nll, [-1.0, b1, np.log(2)], method="BFGS", options={"gtol": 1e-10})
        return np.array([r.x[0], r.x[1], np.exp(r.x[2])])

    def within(kind):
        pats = list(itertools.product(range(3), range(3)))
        s0 = np.array([p[0] for p in pats], float)
        s1 = np.array([p[1] for p in pats], float)
        cm = np.array([1, 2, 1.0])
        b, u = bdist(kind, 0)
        p0, p1 = expit(-1 + b), expit(b)
        P = np.array([(cm[i] * cm[j] * u * p0 ** i * (1 - p0) ** (2 - i) * p1 ** j * (1 - p1) ** (2 - j)).sum()
                      for i, j in pats])
        return fit(P, [(0, s0, 2), (1, s1, 2)], None)

    table = {("between", "normal"): (-1, 1, 2), ("within", "normal"): (-1, 1, 2),
             ("between", "two"): (-1.07, 1.07, 2.91), ("within", "two"): (-1.03, 0.99, 3.00),
             ("between", "exp"): (-1.31, 1.01, 1.86), ("within", "exp"): (-1.31, 0.99, 1.87),
             ("between", "het"): (-1.23, 1.23, 1.88)}
    for (d, k), v in table.items():
        got = between(k) if d == "between" else within(k)
        check(np.all(np.abs(got - np.array(v)) <= 0.0065), f"misspec {d} {k} {got}")
    got = between("het", b1=0.0)
    close(got[1], 0.45, 0.005, "het null")


def nlme():
    # FO：固定した作業分散では beta0+sigma^2/2
    rng = np.random.default_rng(5)
    ybar = np.exp(rng.normal(1.0, 0.5, 2000000))
    close(np.log(ybar.mean()), 1.125, 0.002, "FO gls")
    b0, sb, se, n = 1.0, 0.5, 1.0, 5
    M = np.exp(b0 + sb ** 2 / 2)
    S2 = np.exp(2 * b0 + sb ** 2) * (np.exp(sb ** 2) - 1) + se ** 2 / n

    def neg(b):
        m = np.exp(b)
        v = m * m * sb ** 2 + se ** 2 / n
        return 0.5 * np.log(v) + (S2 + (M - m) ** 2) / (2 * v)
    r = minimize_scalar(neg, bounds=(-2, 4), method="bounded", options={"xatol": 1e-10})
    close(r.x, 1.146, 1e-3, "FO ML")
    # FOCE とラプラス：直接の行列計算
    t = np.array([0.5, 1, 2, 4.0])
    f = lambda phi: np.exp(phi[0]) * np.exp(-np.exp(phi[1]) * t)
    beta = np.array([1.0, -0.5]); G = np.array([[0.2, 0.05], [0.05, 0.1]]); Gi = np.linalg.inv(G); s2 = 0.09
    y = np.array([2.2, 1.4, 0.9, 0.1])
    psi = lambda b: np.sum((y - f(beta + b)) ** 2) / (2 * s2) + b @ Gi @ b / 2
    r = minimize(psi, np.zeros(2), method="BFGS", options={"gtol": 1e-9})
    bh = r.x; h = 1e-5; I2 = np.eye(2)
    J = np.column_stack([(f(beta + bh + h * I2[i]) - f(beta + bh - h * I2[i])) / (2 * h) for i in range(2)])
    k = 1e-4
    H = np.array([[(psi(bh + k * (I2[i] + I2[j])) - psi(bh + k * (I2[i] - I2[j])) - psi(bh - k * (I2[i] - I2[j]))
                    + psi(bh - k * (I2[i] + I2[j]))) / (4 * k * k) for j in range(2)] for i in range(2)])
    Hgn = J.T @ J / s2 + Gi
    e = y - f(beta + bh) + J @ bh
    V = J @ G @ J.T + s2 * np.eye(4)
    foce = np.exp(-0.5 * e @ np.linalg.solve(V, e)) / np.sqrt((2 * np.pi) ** 4 * np.linalg.det(V))
    lap = (2 * np.pi * s2) ** -2 * np.linalg.det(G) ** -0.5 * np.linalg.det(H) ** -0.5 * np.exp(-psi(bh))
    close(foce / lap, np.sqrt(np.linalg.det(H) / np.linalg.det(Hgn)), 1e-4, "FOCE")
    # 演習B4
    y4 = 2 + np.log(2) / 2
    b = brentq(lambda b: -(y4 - np.exp(b)) * np.exp(b) + b, -1, 2)
    close(b, np.log(2), 1e-12, "B4 mode")
    close(2 * np.exp(2 * b) - y4 * np.exp(b) + 1, 5 - np.log(2), 1e-10, "B4 H")
    close(np.sqrt((5 - np.log(2)) / 5), 0.928, 5e-4, "B4 ratio")
    check(y4 < 2 * np.sqrt(2), "B4 convex")
    # SAEM の例：定常分散
    g, s2_, K = 1.0, 2.0, 5
    lam = g / (g + s2_)
    close((lam * s2_ / K) / (1 - (1 - lam) ** 2), s2_ / (K * (2 - lam)), 1e-12, "saem")
    # 積だけに依存：(beta, G) を変えても分布の母数は同じ
    G1 = np.array([[0.3, 0.1], [0.1, 0.2]]); G2 = np.array([[0.4, 0.05], [0.05, 0.2]])
    close(G1.sum(), G2.sum(), 1e-12, "sum")


def tables():
    sg = 2.0
    want = {(2, 1): ([1.65, 1.17, 1.052, 1.0007], [0.953, 0.998, 1.0000, 1.0000]),
            (50, 45): ([8.1e-8, 0.098, 1.05, 0.84], [0.987, 0.991, 0.999, 1.0000]),
            (50, 25): ([7.1, 4.7, 3.8, 2.3], [0.995, 1.0000, 1.0000, 1.0000])}
    for (n, s), (na_w, ad_w) in want.items():
        lf = lambda b: s * b - n * np.logaddexp(0, b) - b * b / (2 * sg * sg) - np.log(sg * np.sqrt(2 * np.pi))
        bh = S.mode(np.array([0.0]), np.array([float(s)]), n, sg, 200)[0]
        ex = quad(lambda b: np.exp(lf(b) - lf(bh)), bh - 15, bh + 15, points=[bh], epsabs=0, epsrel=1e-12)[0] * np.exp(lf(bh))
        p = expit(bh)
        tau = (n * p * (1 - p) + 1 / sg ** 2) ** -0.5
        for i, Q in enumerate((1, 3, 5, 15)):
            z, w = np.polynomial.hermite_e.hermegauss(Q)
            w = w / w.sum()
            na = (w * np.exp(s * sg * z - n * np.logaddexp(0, sg * z))).sum()
            ad = np.sqrt(2 * np.pi) * tau * (w * np.exp(z * z / 2 + lf(bh + tau * z))).sum()
            close(na / ex / na_w[i], 1, 0.02, f"quad na {n} {s} {Q}")
            close(ad / ex, ad_w[i], 6e-4, f"quad ad {n} {s} {Q}")
        if (n, s) == (50, 45):
            close(bh, 2.09, 0.005, "mode 45")
    # 1人の非線形モデルの3つの近似
    t = np.array([0.5, 1, 2, 4.0])
    f = lambda phi: np.exp(phi[0]) * np.exp(-np.exp(phi[1]) * t)
    beta = np.array([1.0, -0.5]); G = np.array([[0.2, 0.05], [0.05, 0.1]]); Gi = np.linalg.inv(G); s2 = 0.09
    y = np.array([2.2, 1.4, 0.9, 0.1])
    psi = lambda b: np.sum((y - f(beta + b)) ** 2) / (2 * s2) + b @ Gi @ b / 2
    r = minimize(psi, np.zeros(2), method="BFGS", options={"gtol": 1e-9})
    bh = r.x
    check(np.allclose(bh, [0.073, 0.062], atol=6e-4), "nl mode")
    c = (2 * np.pi * s2) ** -2 / (2 * np.pi) / np.sqrt(np.linalg.det(G))
    ex = c * dblquad(lambda b2, b1: np.exp(-psi(np.array([b1, b2]))), bh[0] - 3, bh[0] + 3,
                     bh[1] - 3, bh[1] + 3, epsabs=0, epsrel=1e-9)[0]
    I = np.eye(2); h = 1e-5
    jac = lambda b0: np.column_stack([(f(b0 + h * I[i]) - f(b0 - h * I[i])) / (2 * h) for i in range(2)])
    J = jac(beta + bh)
    k = 1e-4
    H = np.array([[(psi(bh + k * (I[i] + I[j])) - psi(bh + k * (I[i] - I[j])) - psi(bh - k * (I[i] - I[j]))
                    + psi(bh - k * (I[i] + I[j]))) / (4 * k * k) for j in range(2)] for i in range(2)])
    Hg = J.T @ J / s2 + Gi

    def lin(e, Jm):
        V = Jm @ G @ Jm.T + s2 * np.eye(4)
        return np.exp(-0.5 * e @ np.linalg.solve(V, e)) / np.sqrt((2 * np.pi) ** 4 * np.linalg.det(V))
    lap = (2 * np.pi * s2) ** -2 / np.sqrt(np.linalg.det(G) * np.linalg.det(H)) * np.exp(-psi(bh))
    close(lap / ex, 0.981, 1e-3, "nl lap")
    close(lin(y - f(beta + bh) + J @ bh, J) / ex, 0.985, 1e-3, "nl foce")
    close(lin(y - f(beta), jac(beta)) / ex, 1.046, 1e-3, "nl fo")
    close(np.linalg.det(H), 1706, 1.0, "nl detH")
    close(np.linalg.det(Hg), 1692, 1.0, "nl detHgn")
    # 条件つき尤度が b によらないこと
    x = np.array([0.0, 1.0, 2.5]); beta1 = 0.4
    for b0 in (-3.0, 0.0, 2.0):
        pr = {yy: np.prod([expit(b0 + beta1 * xi) if v else 1 - expit(b0 + beta1 * xi) for v, xi in zip(yy, x)])
              for yy in itertools.product((0, 1), repeat=3) if sum(yy) == 2}
        want_ = np.exp(beta1 * (x[0] + x[1])) / sum(np.exp(beta1 * np.dot(yy, x)) for yy in pr)
        close(pr[(1, 1, 0)] / sum(pr.values()), want_, 1e-12, "cml")


def exercises():
    close(0.5 + 0.1, 0.6, 1e-12, "A2")
    for x, v in ((0, 0.3085), (1, 0.5398)):
        close(norm.cdf((-1 + 1.2 * x) / 2), v, 5e-5, "B1")
    close(np.sqrt(2 * np.pi / 4.5) / np.sqrt(4 * np.pi), 1 / 3, 1e-12, "B2")
    p0, p1 = norm.cdf(-1 / np.sqrt(2)), norm.cdf(-1 / np.sqrt(10))
    close(p0, 0.239, 1e-3, "C1 p0")
    close(p1, 0.375, 2e-3, "C1 p1")
    close((0.375 / 0.625) / (0.239 / 0.761), 1.91, 0.005, "C1 OR")
    for m in (0.5, 3.0, 40.0):
        ex = gamma(m)
        lap = m ** m * np.exp(-m) * np.sqrt(2 * np.pi / m)
        close(ex / lap, gamma(m) * np.exp(m) / m ** m * np.sqrt(m / (2 * np.pi)), 1e-12, "C3")
    close((gamma(40) * np.exp(40) / 40 ** 40 * np.sqrt(40 / (2 * np.pi)) - 1) * 40, 1 / 12, 2e-3, "C3 1/12")
    # C2 のポアソン：断面尤度の最大点
    rng = np.random.default_rng(6)
    a = rng.uniform(-1, 1, 500000)
    y1 = rng.poisson(np.exp(a)); y2 = rng.poisson(np.exp(a + 0.4))
    close(np.log(y2.sum() / y1.sum()), 0.4, 0.01, "C2")


def revisions():
    # 命題4.7の下：beta1(sigma) は p0=p1 なら0、違えば |beta1| は sigma=0 のときより大きい
    inv = lambda p, s: brentq(lambda e: mz(e, s) - p, -60, 60, xtol=1e-12)
    def beta1(p0, p1, s):
        # 1回測定の式 m_s(b0)=p0、m_s(b0+b1)=p1 を b1 について数値で解く
        b0 = inv(p0, s)
        return brentq(lambda b1: mz(b0 + b1, s) - p1, -40, 40, xtol=1e-12)

    sds = (0.0, 0.5, 1.0, 2.0, 3.0)
    for p in (0.05, 0.3, 0.8):
        for s in sds:
            close(beta1(p, p, s), 0.0, 1e-9, "beta1 null")
    for p0, p1 in ((0.3, 0.6), (0.6, 0.3)):
        b = [beta1(p0, p1, s) for s in sds]
        close(b[0], logit(p1) - logit(p0), 1e-9, "beta1 sigma0")
        check(np.all(np.sign(b) == np.sign(p1 - p0)), "beta1 sign")
        check(np.all(np.diff(np.abs(b)) > 1e-3), "beta1 changes with sigma")
    # 演習D1：E p を固定すると E p^2 は s について増え、導関数は 2E[g']Cov_Q(p,Z)
    for m in (0.05, 0.3, 0.8):
        def second(s):
            e = inv(m, s)
            return float((W * expit(e + s * Z) ** 2).sum()), e
        vals = [second(s)[0] for s in np.linspace(0, 6, 25)]
        check(np.all(np.diff(vals) > 0), "D1 monotone")
        s, h = 1.3, 1e-4
        e = second(s)[1]
        p = expit(e + s * Z)
        q = W * p * (1 - p)
        eg = q.sum()
        q = q / eg
        cov = (q * p * Z).sum() - (q * p).sum() * (q * Z).sum()
        close((second(s + h)[0] - second(s - h)[0]) / (2 * h), 2 * eg * cov, 1e-6, "D1 derivative")
    # 演習B5：有限の eta0 で |D|<|beta|、両端で beta
    for beta in (1.0, -0.7):
        D = lambda e0: logit(mz(e0 + beta, 2.0)) - logit(mz(e0, 2.0))
        for e0 in (-3.0, 0.0, 2.0):
            check(abs(D(e0)) < abs(beta), "B5 finite")
        for e0 in (-20.0, 20.0):
            close(D(e0), beta, 1e-3, "B5 limit")


if __name__ == "__main__":
    for fn in (intro, links, attenuation, laplace, fixed_n, pql, incidental, misspec, nlme, tables, exercises, revisions):
        fn()
        print("ok", fn.__name__, flush=True)
    print(f"ALL PASS ({N_OK} checks)")
    sys.exit(0)
