"""SV4 第7章の決定論的な検算。本文の式とは別の方法（数値積分、数値最適化、行列計算）で確かめる。

不一致があれば assert で止まり、非0で終了する。乱数は使わない。
"""
import pathlib
import re

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq, minimize
from scipy.special import digamma, gammaincc
from scipy.stats import chi2, gamma, invgauss, multivariate_normal, norm, poisson

import fig_ch07

TEX = (pathlib.Path(__file__).resolve().parent.parent / "parts" / "ch07.tex").read_text(encoding="utf-8")
Phi = norm.cdf


def close(a, b, tol=1e-8, msg=""):
    assert np.all(np.abs(np.asarray(a) - np.asarray(b)) <= tol), (msg, a, b)


def dens(t, c, nu, s):
    return c / (s * np.sqrt(2 * np.pi * t**3)) * np.exp(-((c - nu * t) ** 2) / (2 * s**2 * t))


def F(t, c, nu, s):
    r = s * np.sqrt(t)
    return Phi((nu * t - c) / r) + np.exp(2 * nu * c / s**2) * Phi((-c - nu * t) / r)


def reach():
    for c, nu, s, t in [(2, .5, 1, 4), (4, -.5, 2, 4), (4, 0, 2, 4), (3, 1, 1, 3)]:
        num = quad(dens, 0, t, args=(c, nu, s))[0]
        close(num, F(t, c, nu, s), 1e-8, "F")
        assert num > norm.sf(c, nu * t, s * np.sqrt(t))
    close(F(4, 4, 0, 2), 2 * norm.sf(4, 0, 4), 1e-12)
    close(F(4, 2, .5, 1), .668, 5e-4, "text example")
    # 図7.2の座標
    blocks = re.findall(r"\\addplot\[(bkblue,very thick|bkorange,very thick,dashed)\] coordinates \{([^}]*)\}", TEX)
    assert len(blocks) == 2
    for style, body in blocks:
        for t, v in re.findall(r"\(([\d.]+),([\d.]+)\)", body):
            t, v = float(t), float(v)
            if t == 0:
                assert v == 0
                continue
            th = F(t, 2, .5, 1) if style.startswith("bkblue") else norm.sf(2, .5 * t, np.sqrt(t))
            close(v, th, 6e-4, "fig2")
    # A3
    close([norm.sf(4, -2, 4), F(4, 4, -.5, 2), np.exp(-1)], [.0668, .180, .368], 5e-4, "A3")


def wiener_mle():
    t = np.array([1., 2, 4])
    y = np.array([1.5, 2, 5])
    K = np.minimum.outer(t, t)

    def nll(p):
        return -multivariate_normal.logpdf(y, p[0] * t, np.exp(p[1]) * K)

    r = minimize(nll, [0, 0], method="Nelder-Mead", options={"xatol": 1e-10, "fatol": 1e-12, "maxiter": 5000})
    close([r.x[0], np.exp(r.x[1])], [1.25, .25], 1e-5, "example 7.1")
    close([chi2.isf(.025, 2), chi2.isf(.975, 2)], [7.38, .05], 5e-3)
    close([.75 / 7.38, .75 / .05], [.10, 15.0], 5e-3)
    # n*sigma2hat = y'Ay, nu_hat = l'y。Ky=sigma^2 K のもとで独立性と自由度 n-1 を行列で確かめる
    D = np.eye(3) - np.eye(3, k=-1)
    d_t = D @ t
    P = (np.eye(3) - np.outer(d_t, np.ones(3)) / t[-1]) @ D
    A = P.T @ np.diag(1 / d_t) @ P
    close(A @ K @ A, A, 1e-10, "idempotent")
    close(np.trace(A @ K), 2, 1e-10, "df")
    close(A @ K @ np.array([0, 0, 1 / t[-1]]), 0, 1e-10, "independence")
    close(A @ t, 0, 1e-10)
    # A1
    t = np.array([2., 3, 5])
    y = np.array([3., 4, 7])
    r = minimize(lambda p: -multivariate_normal.logpdf(y, p[0] * t, np.exp(p[1]) * np.minimum.outer(t, t)),
                 [1, -2], method="Nelder-Mead", options={"xatol": 1e-10, "fatol": 1e-12, "maxiter": 5000})
    close([r.x[0], np.exp(r.x[1]), (10 - 7) / r.x[0]], [1.4, .0667, 2.14], 5e-3, "A1")


def residual_and_bridge():
    c, nu, s = 3.0, .7, 1.2
    r, u = 1.0, 2.0

    def killed(y):  # 時刻 r まで c に着かず Y_r が y にある密度
        free = norm.pdf(y, nu * r, s * np.sqrt(r))
        return free * -np.expm1(-2 * c * (c - y) / (s**2 * r))

    lhs = 1 - F(r + u, c, nu, s)
    rhs = quad(lambda y: killed(y) * (1 - F(u, c - y, nu, s)), -15, c)[0]
    close(lhs, rhs, 1e-8, "Markov")
    # 格子点の通過確率: 初めて着く時刻で分解した密度 / 自由な密度
    a, b, D = 2.0, 1.0, 2.0  # 限界までの距離（始点、終点）
    for nu in (0.0, 0.8, -0.4):
        y0, y1 = c - a, c - b
        cross = quad(lambda v: dens(v, a, nu, s) * norm.pdf(y1, c + nu * (D - v), s * np.sqrt(D - v)), 0, D,
                     limit=200)[0]
        close(cross / norm.pdf(y1, y0 + nu * D, s * np.sqrt(D)), np.exp(-2 * a * b / (s**2 * D)), 1e-7, "bridge")
    y = np.array([0, 1.5, 2, 5.])
    d = np.array([1., 1, 2])
    expo = 2 * (6 - y[:-1]) * (6 - y[1:]) / d
    close(expo, [54, 36, 4], 1e-12)
    close(np.prod(-np.expm1(-expo)), .982, 5e-4, "example 7.2")
    # B2
    p = (1 - np.exp(-10)) * (1 - np.exp(-4))
    close(p, .982, 5e-4, "B2")
    close(1 - F(1, 1, 1, 1), .332, 5e-4)
    close(quad(dens, 0, np.inf, args=(1, 1, 1))[0], 1, 1e-8)
    close(quad(lambda v: v * dens(v, 1, 1, 1), 0, np.inf)[0], 1, 1e-8)


def failure_observed():  # C1: nu_hat = c/theta
    t = np.array([1., 2, 4])
    y = np.array([1.5, 2, 5])
    c, theta = 6.0, 5.5
    inc, dt = np.diff(np.r_[0, y]), np.diff(np.r_[0, t])
    for s2 in (.3, 1.0, 2.5):
        def nll(nu):
            a, u = c - y[-1], theta - t[-1]
            mean, lam = a / nu, a**2 / s2  # nu>0 の逆ガウス分布
            return -(norm.logpdf(inc, nu * dt, np.sqrt(s2 * dt)).sum()
                     + invgauss.logpdf(u, mean / lam, scale=lam))
        grid = np.linspace(.3, 3, 27001)
        close(grid[np.argmin([nll(v) for v in grid[::10]]) * 10], c / theta, 2e-3, "C1")


def error_model():
    sig, tau, nu, L = 1.0, .5, 1.0, 4.0
    for n in (4, 16, 64):
        D = L / n
        t = D * np.arange(n + 1)
        Kz = sig**2 * np.minimum.outer(t, t) + tau**2 * np.eye(n + 1)
        M = np.diff(np.eye(n + 1), axis=0)
        C = np.eye(n) - np.ones((n, n)) / n
        A = C @ M
        mean = A @ (nu * t)
        E = (np.trace(A @ Kz @ A.T) + mean @ mean) / (n * D)
        close(E, sig**2 * (1 - 1 / n) + 2 * tau**2 / D * (1 - 1 / n**2), 1e-10, "bias")
        KD = M @ Kz @ M.T
        want = np.diag(np.full(n, sig**2 * D + 2 * tau**2)) - tau**2 * (np.eye(n, k=1) + np.eye(n, k=-1))
        close(KD, want, 1e-12, "cov")
        close(2 * np.trace(KD @ KD), 2 * (n * KD[0, 0] ** 2 + 2 * (n - 1) * tau**4), 1e-9, "C2")
        close(-np.mean(np.diag(KD, 1)), tau**2, 1e-12)
        w = np.linalg.solve(Kz[1:, 1:], t[1:])
        assert np.max(np.abs(w[:-1])) > 1e-3, "GLS weights"
    close([1 + 2 * tau**2 / 1, 1 + 2 * tau**2 / .1], [1.5, 6], 1e-12)
    # カルマンの1回分: (Y1, Z1) の同時正規分布からの条件つき分布
    cov = np.array([[1.0, 1.0], [1.0, 1.25]])
    close([1 + cov[0, 1] / cov[1, 1] * (2 - 1), cov[0, 0] - cov[0, 1] ** 2 / cov[1, 1]], [1.8, .2], 1e-12)


def random_drift():
    def f76(t, c, m, s2, sig2=1.0):
        v = sig2 + s2 * t
        return c / np.sqrt(2 * np.pi * t**3 * v) * np.exp(-((c - m * t) ** 2) / (2 * t * v))

    for c, m, s, sig, t in [(2, 1, .5, 1, 1.5), (.5, 1, 1, 1, 3), (3, -.5, .8, 1.3, 2)]:
        num = quad(lambda v: dens(t, c, v, sig) * norm.pdf(v, m, s), m - 12 * s, m + 12 * s)[0]
        close(num, f76(t, c, m, s * s, sig * sig), 1e-10, "7.6")
        mass = quad(f76, 0, np.inf, args=(c, m, s * s, sig * sig), limit=300)[0]
        closed = Phi(-m / s) - np.exp(2 * m * c / sig**2 + 2 * c**2 * s**2 / sig**4) * Phi(-(m + 2 * c * s**2 / sig**2) / s)
        close(1 - mass, closed, 1e-7, "B1")
        t_big = 1e7
        close(t_big**2 * f76(t_big, c, m, s * s, sig * sig),
              c * np.exp(-m**2 / (2 * s**2)) / (np.sqrt(2 * np.pi) * s), 1e-5, "tail")
    close(Phi(-1) - np.exp(1.5) * Phi(-2), .057, 5e-4, "B1 value")
    # 事後分布
    t = np.array([1., 2, 4])
    y = np.array([1.5, 2, 5])
    m, s, sig = .5, .7, .9
    inc, dt = np.diff(np.r_[0, y]), np.diff(np.r_[0, t])

    def post(v):
        return norm.pdf(v, m, s) * np.prod(norm.pdf(inc, v * dt, sig * np.sqrt(dt)))

    Z = quad(post, -10, 10)[0]
    m1 = quad(lambda v: v * post(v), -10, 10)[0] / Z
    m2 = quad(lambda v: v * v * post(v), -10, 10)[0] / Z
    vbar = 1 / (1 / s**2 + t[-1] / sig**2)
    close([m1, m2 - m1**2], [vbar * (m / s**2 + y[-1] / sig**2), vbar], 1e-8, "posterior")


def gamma_process():
    for a, b, c, t in [(1, 1, 3, 2), (1, 1, 3, 4), (.5, 1, 4, 4), (.5, 1, 4, 6), (2, 1, 3, 2)]:
        k = int(a * t)
        close(gamma.sf(c, a * t, scale=1 / b), poisson.cdf(k - 1, b * c), 1e-12)
    close([poisson.cdf(1, 4), poisson.cdf(2, 4)], [.0915, .238], 5e-4, "A2")
    D = np.array([1., 1, 2])
    d = np.array([.5, 1.5, 2])
    nll = lambda p: -gamma.logpdf(d, np.exp(p[0]) * D, scale=np.exp(-p[1])).sum()
    r = minimize(nll, [1, 1], method="Nelder-Mead", options={"xatol": 1e-10, "fatol": 1e-12, "maxiter": 5000})
    ah, bh = np.exp(r.x)
    w = D / D.sum()
    R = np.log(d.sum() / D.sum()) - w @ np.log(d / D)
    root = brentq(lambda a: w @ (np.log(a * D) - digamma(a * D)) - R, 1e-3, 1e3)
    close([ah, bh], [root, root * D.sum() / d.sum()], 1e-5, "gamma MLE")
    close([R, ah, bh], [.0719, 5.35, 5.35], 5e-3, "example gamma")
    close(gammaincc(ah * 8, bh * 8), .48, 5e-3)
    # 複合ポアソンの衝撃: E T = (1+beta c)/k
    k, b, c = 1.7, 2.0, 3.0
    j = np.arange(1, 80)
    surv = lambda t: poisson.pmf(0, k * t) + np.sum(poisson.pmf(j, k * t) * gamma.cdf(c, j, scale=1 / b))
    close(quad(surv, 0, 30, limit=200)[0], (1 + b * c) / k, 1e-6, "shock mean")


def ig_process():
    def P(t, c, mu, eta):
        return (Phi((eta * t - mu * c) / np.sqrt(c))
                - np.exp(2 * mu * eta * t) * Phi((-eta * t - mu * c) / np.sqrt(c)))

    for t, c, mu, eta in [(1, 1, 1, 1), (2, 1, 1, 1), (1.5, 2.5, .8, 1.3)]:
        mean, lam = eta * t / mu, (eta * t) ** 2
        close(P(t, c, mu, eta), invgauss.sf(c, mean / lam, scale=lam), 1e-10, "IG cdf")
    close([P(1, 1, 1, 1), P(2, 1, 1, 1)], [.332, .768], 5e-4)
    close([gamma.sf(1, 1), gamma.sf(1, 2)], [.368, .736], 5e-4)
    D = np.array([1., 1])
    d = np.array([.5, 1.5])

    def nll(p):
        mu, eta = np.exp(p)
        mean, lam = eta * D / mu, (eta * D) ** 2
        return -invgauss.logpdf(d, mean / lam, scale=lam).sum()

    r = minimize(nll, [0, 0], method="Nelder-Mead", options={"xatol": 1e-10, "fatol": 1e-12, "maxiter": 5000})
    close(np.exp(r.x), [np.sqrt(3)] * 2, 1e-5, "B3")


def paths_figure():  # 図7.1の座標が fig_ch07.py の出力と一致する
    blocks = re.findall(r"\\addplot\[(?:bkblue|bkorange),thick(?:,const plot)?\] coordinates \{([^}]*)\}", TEX)
    seed = fig_ch07.find_seed()
    assert seed == 20270153 and len(blocks) == 4, (seed, len(blocks))
    for body, x in zip(blocks, fig_ch07.paths(seed)):
        assert body == fig_ch07.coords(x), "fig1"


def revision_points():
    # 誤差を無視した分散の偏り（sigma=1, tau=.5, L=4）
    bias = [-1 / n + 2 * .25 / 4 * (n - 1 / n) for n in (1, 2, 4)]
    close(bias, [-1, -.31, .22], 5e-3, "bias sign")
    assert np.all(np.diff([-1 / n + .125 * (n - 1 / n) for n in range(1, 200)]) > 0)
    # 周辺尤度の共分散: nu を数値積分した密度と一致する
    d, D, m, s2, sig2 = np.array([.5, 2.0]), np.array([1., 2]), .8, .6, 1.3
    num = quad(lambda v: norm.pdf(v, m, np.sqrt(s2)) * np.prod(norm.pdf(d, v * D, np.sqrt(sig2 * D))), -12, 14)[0]
    close(num, multivariate_normal.pdf(d, m * D, sig2 * np.diag(D) + s2 * np.outer(D, D)), 1e-9, "marginal")
    t1, tn = 1.0, 4.0
    close(np.linalg.det([[t1**2, t1], [tn**2, tn]]), t1 * tn * (t1 - tn), 1e-9, "identify")
    # 7.5節の数値例
    vbar = 1 / (1 / .25 + 4)
    close([vbar, vbar * (1 / .25 + 5)], [.125, 1.125], 1e-12)
    # B4: 故障しない確率を nu の事後分布の数値積分で確かめる
    vb = 1 / (1 + 3)
    nb = vb * (1 + 1)
    num = quad(lambda v: (1 - np.exp(4 * v)) * norm.pdf(v, nb, np.sqrt(vb)), -12, 0)[0]
    close([vb, nb, num], [.25, .5, .085], 5e-4, "B4")


if __name__ == "__main__":
    for f in (reach, wiener_mle, residual_and_bridge, failure_observed, error_model, random_drift,
              gamma_process, ig_process, paths_figure, revision_points):
        f()
        print("ok", f.__name__)
    print("ALL PASS")
