"""第4章の本文・解答の数値と恒等式を assert で確かめる。図 figs/ch04_cir.pdf も作る。"""
import pathlib
import sys

import numpy as np
from scipy import integrate, special, stats

HERE = pathlib.Path(__file__).resolve().parent
Phi = stats.norm.cdf


def quad(f, a, b):
    return integrate.quad(f, a, b, epsabs=1e-13, epsrel=1e-13, limit=200)[0]


def d1(f, x, h=1e-5):
    return (f(x + h) - f(x - h)) / (2 * h)


def d2(f, x, h=1e-4):
    return (f(x + h) - 2 * f(x) + f(x - h)) / h**2


def green_1d(b, db, a, da, d2a, p, dp, d2p, f, df, d2f, l, r):
    Lstar = lambda x: -(db(x) * p(x) + b(x) * dp(x)) + 0.5 * (d2a(x) * p(x) + 2 * da(x) * dp(x) + a(x) * d2p(x))
    L = lambda x: b(x) * df(x) + 0.5 * a(x) * d2f(x)
    J = lambda x: b(x) * p(x) - 0.5 * (da(x) * p(x) + a(x) * dp(x))
    lhs = quad(lambda x: f(x) * Lstar(x) - p(x) * L(x), l, r)
    rhs = -(f(r) * J(r) - f(l) * J(l)) - 0.5 * (p(r) * a(r) * df(r) - p(l) * a(l) * df(l))
    return lhs, rhs


def check_green():
    c = lambda v: (lambda x: v + 0 * x)
    # 本文の具体例: b=1, a=2, p=x^2, f=x^2
    lhs, rhs = green_1d(c(1), c(0), c(2), c(0), c(0), lambda x: x**2, lambda x: 2 * x, c(2),
                        lambda x: x**2, lambda x: 2 * x, c(2), 0, 1)
    assert abs(lhs + 1) < 1e-10 and abs(rhs + 1) < 1e-10
    # 一般の係数（a が場所による）
    lhs, rhs = green_1d(np.sin, np.cos, lambda x: 2 + np.cos(x), lambda x: -np.sin(x), lambda x: -np.cos(x),
                        np.exp, np.exp, np.exp, np.cos, lambda x: -np.sin(x), lambda x: -np.cos(x), -0.4, 1.3)
    assert abs(lhs - rhs) < 1e-9
    # 演習A1: b=x, a=2, p=1-x, f=x
    lhs, rhs = green_1d(lambda x: x, c(1), c(2), c(0), c(0), lambda x: 1 - x, c(-1), c(0),
                        lambda x: x**2, lambda x: 2 * x, c(2), 0, 1)
    print("A1", lhs, rhs)
    assert abs(lhs + 1) < 1e-10 and abs(rhs + 1) < 1e-10


def check_green_disk():
    # 単位円板、非対角の a、b は場所による
    a = lambda x, y: np.array([[2 + x * x, 0.3 * x * y], [0.3 * x * y, 1 + y * y]])
    b = lambda x, y: np.array([np.sin(y), x])
    p = lambda x, y: np.exp(x - 0.5 * y)
    f = lambda x, y: x * x * y + np.cos(y)
    h = 1e-4

    def grad(g, x, y):
        return np.array([(g(x + h, y) - g(x - h, y)) / (2 * h), (g(x, y + h) - g(x, y - h)) / (2 * h)])

    def J(x, y):
        ap = lambda u, v: a(u, v) * p(u, v)
        div = (ap(x + h, y)[:, 0] - ap(x - h, y)[:, 0]) / (2 * h) + (ap(x, y + h)[:, 1] - ap(x, y - h)[:, 1]) / (2 * h)
        return b(x, y) * p(x, y) - 0.5 * div

    def integrand(x, y):
        Lstar = -((J(x + h, y)[0] - J(x - h, y)[0]) + (J(x, y + h)[1] - J(x, y - h)[1])) / (2 * h)
        g = grad(f, x, y)
        H = np.array([(grad(f, x + h, y) - grad(f, x - h, y)) / (2 * h), (grad(f, x, y + h) - grad(f, x, y - h)) / (2 * h)])
        Lf = b(x, y) @ g + 0.5 * np.sum(a(x, y) * H)
        return f(x, y) * Lstar - p(x, y) * Lf

    nr, wr = np.polynomial.legendre.leggauss(30)
    r = (nr + 1) / 2
    wr = wr / 2
    th = 2 * np.pi * np.arange(80) / 80
    lhs = sum(wi * ri * integrand(ri * np.cos(t), ri * np.sin(t)) for ri, wi in zip(r, wr) for t in th) * 2 * np.pi / 80
    rhs = 0.0
    for t in th:
        x, y = np.cos(t), np.sin(t)
        n = np.array([x, y])
        rhs += -f(x, y) * J(x, y) @ n - 0.5 * p(x, y) * (a(x, y) @ grad(f, x, y)) @ n
    rhs *= 2 * np.pi / 80
    print("disk", lhs, rhs)
    assert abs(lhs - rhs) < 1e-4


def check_neumann_counter():
    # (H2)を外す反例: a=[[1,1/2],[1/2,1]]
    p = lambda x1, x2: np.exp(-(x1**2 + x2**2) / 2)
    x2 = 0.7
    Jn = -(-0.5 * (d1(lambda u: p(u, x2), 0.0) + 0.5 * d1(lambda v: p(0.0, v), x2)))
    assert abs(Jn - (-0.25 * x2 * p(0, x2))) < 1e-8
    assert abs(-4 - d1(lambda x: 2 * np.exp(-2 * x), 0.0)) < 1e-6


def check_both_ends():
    # 例題: p0 = (pi/2) sin(pi x)
    t = 0.3
    p = lambda y: np.pi / 2 * np.exp(-np.pi**2 * t / 2) * np.sin(np.pi * y)
    assert abs(quad(p, 0, 1) - np.exp(-np.pi**2 * t / 2)) < 1e-12
    out = -0.5 * d1(p, 1.0) + 0.5 * d1(p, 0.0)
    assert abs(out - np.pi**2 / 2 * np.exp(-np.pi**2 * t / 2)) < 1e-7


def check_wf():
    # V_n の上で L の行列指数を作り、積分が exp(-t) 倍になることを確かめる
    from scipy.linalg import expm
    from numpy.polynomial import Polynomial as P
    n = 6
    base = [P([0, 1, -1]) * P.basis(k) for k in range(n + 1)]
    L = np.zeros((n + 1, n + 1))
    for k, f in enumerate(base):
        q = 0.5 * f.deriv(2)  # Lf = x(1-x) q
        c = q.coef
        L[: len(c), k] = c
    t = 0.8
    E = expm(t * L)
    integ = np.array([f.integ()(1) - f.integ()(0) for f in base])
    assert np.allclose(integ @ E, np.exp(-t) * integ, atol=1e-10)


# ---------- CIR ----------
def cir_const(k, m, s, x, t):
    q = 2 * k * m / s**2
    kp = 2 * k / s**2
    c = kp / (1 - np.exp(-k * t))
    u = kp * x / np.expm1(k * t)
    return q, kp, c, u


def p_abs(y, k, m, s, x, t):
    q, kp, c, u = cir_const(k, m, s, x, t)
    nu = 1 - q
    z = 2 * np.sqrt(u * c * y)
    return c * np.exp(-u - c * y + z) * (u / (c * y))**(nu / 2) * special.ive(nu, z)


def p_ref(y, k, m, s, x, t):
    q, kp, c, u = cir_const(k, m, s, x, t)
    z = 2 * np.sqrt(u * c * y)
    return c * np.exp(-u - c * y + z) * (c * y / u)**((q - 1) / 2) * special.ive(q - 1, z) if q >= 1 else \
        sum(np.exp(-u - c * y + (j) * np.log(u) + (j + q - 1) * np.log(c * y) - special.gammaln(j + 1) - special.gammaln(j + q)) for j in range(80)) * c


def p_abs_series(y, k, m, s, x, t):
    q, kp, c, u = cir_const(k, m, s, x, t)
    return c * sum(np.exp(-u - c * y + (j + 1 - q) * np.log(u) + j * np.log(c * y) - special.gammaln(j + 1) - special.gammaln(j + 2 - q)) for j in range(80))


def flux(p, y, k, m, s):
    return k * (m - y) * p(y) - 0.5 * s**2 * d1(lambda v: v * p(v), y, 1e-6 * y)


def check_cir():
    for (k, m, s, x, t) in [(1, .25, 1, 1, 1), (2, .1, 1.3, .4, .5), (.7, .5, 1.1, 2, 2)]:
        q, kp, c, u = cir_const(k, m, s, x, t)
        assert q < 1
        pa = lambda y: p_abs(y, k, m, s, x, t)
        assert abs(pa(0.3) - p_abs_series(0.3, k, m, s, x, t)) < 1e-10
        mass = quad(pa, 0, np.inf)
        assert abs(mass - special.gammainc(1 - q, u)) < 1e-9
        mref = quad(lambda w: p_ref(w**(1 / q), k, m, s, x, t) * w**(1 / q - 1) / q, 0, 40**q)
        assert abs(mref - 1) < 1e-7, mref
        p0 = c * np.exp(-u) * u**(1 - q) / special.gamma(2 - q)
        assert abs(pa(1e-12) - p0) < 1e-8 * max(1, p0)
        S = lambda tt: special.gammainc(1 - q, cir_const(k, m, s, x, tt)[3])
        f = -d1(S, t)
        assert abs(s**2 / 2 * (1 - q) * p0 - f) < 1e-7
        assert abs(-flux(pa, 1e-7, k, m, s) - f) < 1e-4
        pr = lambda y: p_ref(y, k, m, s, x, t)
        j1, j2 = flux(pr, 1e-4, k, m, s), flux(pr, 1e-6, k, m, s)
        assert abs(j2) < abs(j1) and abs(j2) < 20 * (1e-6)**q and pr(1e-8) > 100
        # 前進方程式（両方の密度）
        for pf in (p_abs_series, p_ref):
            for y in (0.2, 0.9, 2.0):
                pt = d1(lambda tt: pf(y, k, m, s, x, tt), t)
                J = lambda v: k * (m - v) * pf(v, k, m, s, x, t) - 0.5 * s**2 * d1(lambda w: w * pf(w, k, m, s, x, t), v, 1e-5)
                assert abs(pt + d1(J, y, 1e-3)) < 2e-4, (pf.__name__, y, pt + d1(J, y, 1e-3))
        # ラプラス変換、後退方程式、lambda の方程式
        def E_R(tt, lam, xx=x):
            kk = (1 - np.exp(-k * tt)) / kp
            return (1 + lam * kk)**(-q) * np.exp(-xx * lam * np.exp(-k * tt) / (1 + lam * kk))

        def E_A(tt, lam, xx=x):
            kk = (1 - np.exp(-k * tt)) / kp
            phi = np.exp(-k * tt) / (kk * (1 + lam * kk))
            return E_R(tt, lam, xx) * special.gammainc(1 - q, xx * phi)

        for lam in (0.0, 0.7, 3.0):
            assert abs(quad(lambda y: np.exp(-lam * y) * pa(y), 0, np.inf) - E_A(t, lam)) < 1e-9
            for E in (E_A, E_R):
                lhs = d1(lambda tt: E(tt, max(lam, 0.5)), t)
                lm = max(lam, 0.5)
                rhs = k * (m - x) * d1(lambda z: E(t, lm, z), x) + 0.5 * s**2 * x * d2(lambda z: E(t, lm, z), x)
                assert abs(lhs - rhs) < 1e-5
                J0 = -f if E is E_A else 0.0
                rhs2 = -k * m * lm * E(t, lm) - (k * lm + s**2 / 2 * lm**2) * d1(lambda z: E(t, z), lm) + J0
                assert abs(lhs - rhs2) < 1e-6, (lhs, rhs2)
    # q=1 の入口: p(0+) = c e^{-u}
    q, kp, c, u = cir_const(1, .5, 1, 1, 1)
    assert q == 1 and abs(p_ref(1e-12, 1, .5, 1, 1, 1) - c * np.exp(-u)) < 1e-8
    # q=1 の定常の流れ: p = e^{-kp y}(C - 2J0/s^2 Ei) は J = J0
    J0, C = 0.3, 1.0
    p = lambda y: np.exp(-kp * y) * (C - 2 * J0 * (special.expi(kp * y) - special.expi(kp)))
    for y in (0.01, 0.5, 2.0):
        assert abs(flux(p, y, 1, .5, 1) - J0) < 1e-5
    # 演習B3
    q, kp, c, u = cir_const(1, .25, 1, 1, 1)
    S = special.gammainc(.5, u)
    assert abs(S - (2 * Phi(np.sqrt(2 * u)) - 1)) < 1e-12
    p0 = c * np.exp(-u) * np.sqrt(u) / special.gamma(1.5)
    f1 = 0.25 * p0
    print(f"B3 u={u:.4f} sqrt2u={np.sqrt(2*u):.4f} S={S:.4f} p0={p0:.4f} f={f1:.4f}")
    assert abs(u - 1.1640) < 1e-4 and abs(S - 0.873) < 5e-4


def check_reflect():
    t, s = 0.7, 1.3
    # E K_t = E X_t - x (x=0)
    v = s**2 * t
    EK = quad(lambda y: y * 2 * stats.norm.pdf(y, 0, np.sqrt(v)), 0, np.inf)
    assert abs(EK - s * np.sqrt(2 * t / np.pi)) < 1e-10
    # 折り返しの恒等式
    rho = lambda z: np.where(np.mod(z, 2) <= 1, np.mod(z, 2), 2 - np.mod(z, 2))
    rng = np.random.default_rng(1)
    z, g = rng.uniform(-5, 5, 1000), rng.uniform(-3, 3, 1000)
    lhs = rho(rho(z) + g)
    assert np.all(np.minimum(np.abs(lhs - rho(z + g)), np.abs(lhs - rho(z - g))) < 1e-9)
    # 半平面の法線反射の例: 境界の項の恒等式
    c = 0.4
    f = lambda y: np.exp(-y * y)
    df = lambda y: -2 * y * f(y)
    J1 = lambda y: np.cos(y) * np.exp(-y * y / 4)
    p = lambda y: np.exp(-(y - 0.5)**2)
    a = quad(lambda y: f(y) * J1(y) + 0.5 * c * p(y) * df(y), -12, 12)
    b = quad(lambda y: f(y) * (J1(y) - 0.5 * c * d1(p, y)), -12, 12)
    assert abs(a - b) < 1e-8


def S_el(t, x, s, kb):
    z = x / (s * np.sqrt(t))
    w = z + kb * s * np.sqrt(t)
    return 2 * Phi(z) - 1 + 2 * np.exp(-z * z / 2) * 0.5 * special.erfcx(w / np.sqrt(2))


def check_elastic():
    for s, kb, x, t in [(1, 1, 1, 1), (1.7, 0.4, .3, 2)]:
        S = lambda tt, xx: S_el(tt, xx, s, kb)
        assert abs(d1(lambda tt: S(tt, x), t) - s**2 / 2 * d2(lambda z: S(t, z), x)) < 1e-6
        assert abs(d1(lambda z: S(t, z), 0.0) - kb * S(t, 0.0)) < 1e-8
        w = x / (s * np.sqrt(t)) + kb * s * np.sqrt(t)
        ex = np.exp(kb * x + kb**2 * s**2 * t / 2)
        assert abs(ex * stats.norm.pdf(w) - stats.norm.pdf(x / (s * np.sqrt(t)))) < 1e-12
        rhs = kb**2 * s**2 * ex * Phi(-w) - kb * s * stats.norm.pdf(x / (s * np.sqrt(t))) / np.sqrt(t)
        assert abs(rhs - d1(lambda tt: S(tt, x), t)) < 1e-7
    v = S_el(1, 1, 1, 1)
    print(f"elastic S(1,1)={v:.4f}")
    assert abs(v - 0.8866) < 5e-5
    assert abs(2 * 0.8413 - 1 + 2 * 4.4817 * 0.0228 - 0.8870) < 5e-5
    # 演習C1
    s, kb, x = 1.3, 0.8, 0.5
    assert abs(S_el(2, x, s, 1e-9) - 1) < 1e-6
    assert abs(S_el(2, x, s, 1e9) - (2 * Phi(x / (s * np.sqrt(2))) - 1)) < 1e-6
    for t in (1e6,):
        lim = np.sqrt(2 / np.pi) * (x / s + 1 / (kb * s))
        assert abs(S_el(t, x, s, kb) * np.sqrt(t) - lim) < 1e-4
        haz = -d1(lambda tt: np.log(S_el(tt, x, s, kb)), t, 1.0)
        assert abs(haz * 2 * t - 1) < 1e-4
    # 前進側の係数: a(x)=(1+x)^2, kappa_J=1/2 -> kappa_b=1, p'(0)=-p(0)
    p = lambda y: np.exp(-y)
    J0 = -0.5 * d1(lambda y: (1 + y)**2 * p(y), 0.0)
    assert abs(-J0 - 0.5 * p(0)) < 1e-6


def check_exercises():
    # A2
    p = lambda x: np.exp(-x * x)
    assert abs(d1(p, 0.0)) < 1e-9 and abs(d1(p, 1.0) + 2 * np.exp(-1)) < 1e-8
    # B1
    mu, s = 0.7, 1.2
    a = s * s
    pb = lambda x: 2 * mu / a * np.exp(-2 * mu * x / a)
    assert abs(quad(pb, 0, np.inf) - 1) < 1e-10 and abs(-mu * pb(0) - a / 2 * d1(pb, 0.0)) < 1e-8
    # B4: 定常な前進方程式と流れ
    c = 0.6
    P = lambda x1: np.exp(-2 * x1) / np.pi
    J1 = -P(0.4) - 0.5 * d1(P, 0.4)
    J2 = -0.5 * c * d1(P, 0.4)
    assert abs(J1) < 1e-9 and abs(J2 - c * P(0.4)) < 1e-9
    assert abs(quad(P, 0, np.inf) * 2 * np.pi - 1) < 1e-10


def check_examples():
    """本文の例題の値と、反例に使う数値。"""
    # 例題(円板): p=1-|x|^2, f=|x|^2, a=I。両辺は -2 pi
    lhs = 2 * np.pi * quad(lambda r: (r * r * (-2) - (1 - r * r) * 2) * r, 0, 1)
    rhs = -1.0 * 2 * np.pi  # p=0, f=1, J.n=1
    assert abs(lhs + 2 * np.pi) < 1e-10 and abs(rhs - lhs) < 1e-10
    # 例題(区間の条件): J(1) = -(3/2) p(1) - p'(1)
    p = lambda x: np.exp(0.3 * x)
    J = (1 - 2 * 1.0) * p(1.0) - 0.5 * d1(lambda x: (1 + x) * p(x), 1.0)
    assert abs(J - (-1.5 * p(1.0) - d1(p, 1.0))) < 1e-8
    # 例題(長い時間): 条件つき密度 -> kp e^{-kp y}, ハザード -> kappa(1-q)
    k, m, s, x, t = 1, .25, 1, 1, 14.0
    q, kp, c, u = cir_const(k, m, s, x, t)
    surv = special.gammainc(1 - q, u)
    for y in (0.0, 0.5, 1.5):
        dens = p_abs_series(y, k, m, s, x, t) if y > 0 else c * np.exp(-u) * u**(1 - q) / special.gamma(2 - q)
        assert abs(dens / surv - kp * np.exp(-kp * y)) < 1e-4
    haz = s**2 / 2 * (1 - q) * c * np.exp(-u) * u**(1 - q) / special.gamma(2 - q) / surv
    assert abs(haz - k * (1 - q)) < 1e-4
    # 例題(区間の反射と吸収): x=1/2 では p(t,y) - 1 ~ -2 cos(2 pi y) e^{-2 pi^2 t}
    t, y = 0.5, 0.1
    dev = 2 * sum(np.cos(n * np.pi * .5) * np.cos(n * np.pi * y) * np.exp(-n * n * np.pi**2 * t / 2) for n in range(1, 40))
    assert abs(dev / (-2 * np.cos(2 * np.pi * y) * np.exp(-2 * np.pi**2 * t)) - 1) < 1e-8
    # 例題(端の分類): 0<q<1 は int y^{-q} と int y^{q-1} がともに有限
    for q in (0.3, 0.8):
        assert abs(quad(lambda v: v**(-q), 0, 1) - 1 / (1 - q)) < 1e-6
        assert abs(quad(lambda v: v**(q - 1), 0, 1) - 1 / q) < 1e-6
    # 演習B2(2): p = x(1-x) - t は p_t = p''/2 をみたし、全質量は率 1 で減る
    P = lambda tt, xx: xx * (1 - xx) - tt
    assert abs(d1(lambda tt: P(tt, .3), .1) - 0.5 * d2(lambda z: P(.1, z), .3)) < 1e-6
    assert abs(d1(lambda tt: quad(lambda z: P(tt, z), 0, 1), 0.0) + 1) < 1e-8
    # 定理4.4 の反例: p = 1 - e^{-2 pi^2 t} cos 2 pi y（反射の解）
    P = lambda tt, yy: 1 - np.exp(-2 * np.pi**2 * tt) * np.cos(2 * np.pi * yy)
    assert abs(d1(lambda tt: P(tt, .3), .05) - 0.5 * d2(lambda z: P(.05, z), .3)) < 1e-5
    assert abs(d1(lambda z: P(.05, z), 0.0)) < 1e-8 and abs(d1(lambda z: P(.05, z), 1.0)) < 1e-8
    assert P(.05, 0.0) > 0.5 and abs(quad(lambda z: P(.05, z), 0, 1) - 1) < 1e-12 and P(0, 0.0) == 0
    # 4.7節: 定数ドリフトの道をそのまま折り返すと p_y(0)=0 なので J(0)=c p(0) != 0
    c, v = 0.7, 0.6
    P = lambda yy: stats.norm.pdf(yy - 1 - c * v, 0, np.sqrt(v)) + stats.norm.pdf(yy + 1 + c * v, 0, np.sqrt(v))
    assert abs(d1(P, 0.0)) < 1e-9 and c * P(0.0) > 0.01
    # 定理4.14 の反例: U=1 は E exp(-kb K_t) = S(t,x) < 1 と一致しない
    assert S_el(1.0, 1.0, 1.0, 1.0) < 0.99
    # CIR の (H2) の反例: 1<q<2 では p_A の全質量が 1 を超える
    k, m, s, x, t = 1, .75, 1, 1, 6.0
    q, kp, c, u = cir_const(k, m, s, x, t)
    mass = quad(lambda w: p_abs_series(w, k, m, s, x, t), 1e-12, 60)
    assert q == 1.5 and mass > 1 and mass >= np.exp(-u) * u**(1 - q) / special.gamma(2 - q) - 1e-6
    # T_{m,n} の恒等式 (d_t - L^*) T = s2 c u (T_{m,n} - T_{m-1,n-1})
    k, m0, s, x, t, y = 1.2, .3, .9, .8, .7, .6
    q = 2 * k * m0 / s**2
    s2 = s**2 / 2

    def T(mm, nn, tt, yy):
        _, _, c, u = cir_const(k, m0, s, x, tt)
        return c * np.exp(-u - c * yy) * u**mm * (c * yy)**nn * special.rgamma(mm + 1) * special.rgamma(nn + 1)

    _, _, c, u = cir_const(k, m0, s, x, t)
    for mm, nn in ((2, 1 + q), (3 - q, 2)):
        flux_ = lambda v: k * (m0 - v) * T(mm, nn, t, v) - s2 * d1(lambda w: w * T(mm, nn, t, w), v)
        lhs = d1(lambda tt: T(mm, nn, tt, y), t) + d1(flux_, y, 1e-4)
        rhs = s2 * c * u * (T(mm, nn, t, y) - T(mm - 1, nn - 1, t, y))
        assert abs(lhs - rhs) < 1e-5, (lhs, rhs)


def check_sim_table():
    """4.11節の表と傾きが、sim_ch04.py の出力の要約と合うことを確かめる。"""
    import re
    out = (HERE / "sim_ch04_out.txt").read_text(encoding="utf-8")
    tex = (HERE.parent / "parts" / "ch04.tex").read_text(encoding="utf-8")
    rows = re.findall(r"n=\s*(\d+) A=([\d.]+)±([\d.]+).*?B=([\d.]+)±([\d.]+) bias=([+\-][\d.]+).*?atom=([\d.]+)", out)
    assert [r[0] for r in rows] == ["20", "80", "320", "1280"] and "PASS" in out
    for n, a, ea, b, eb, bias, atom in rows:
        line = (f"$T/{n}$ & ${float(a):.4f}\\pm{float(ea):.4f}$ & ${float(b):.4f}\\pm{float(eb):.4f}$ & "
                f"${float(bias):+.4f}$ & ${float(atom):.3f}$")
        assert line in tex, line
    slope = float(re.search(r"slope=([\d.]+)", out).group(1))
    assert f"回帰の傾きは${slope:.2f}$" in tex


def figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    matplotlib.rcParams.update({"pdf.fonttype": 42, "font.family": "Yu Gothic"})
    k, m, s, x, t = 1, .25, 1, 1, 1
    y = np.linspace(0.004, 2.0, 400)
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.plot(y, [p_ref(v, k, m, s, x, t) for v in y], color="#1F4E79", label=r"$p_R$ （反射）")
    ax.plot(y, [p_abs(v, k, m, s, x, t) for v in y], "--", color="#A12A2A", label=r"$p_A$ （吸収）")
    q, kp, c, u = cir_const(k, m, s, x, t)
    ax.plot([0], [c * np.exp(-u) * u**(1 - q) / special.gamma(2 - q)], "o", color="#A12A2A")
    ax.set_ylim(0, 2.5)
    ax.set_xlim(-0.02, 2)
    ax.set_xlabel("y")
    ax.legend()
    fig.tight_layout()
    fig.savefig(HERE.parent / "figs" / "ch04_cir.pdf")


if __name__ == "__main__":
    for fn in (check_green, check_green_disk, check_neumann_counter, check_both_ends, check_wf,
               check_cir, check_reflect, check_elastic, check_exercises, check_examples,
               check_sim_table, figure):
        fn()
        print("ok", fn.__name__)
    sys.exit(0)
