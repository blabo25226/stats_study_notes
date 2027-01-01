"""第12章の本文と解答の数値・恒等式の確認。不一致なら非0で終了する。"""
import sys
from math import erf, exp, log, pi, sqrt

import numpy as np
from scipy import integrate, special, stats

bad = []


def check(name, cond):
    if not cond:
        bad.append(name)


def Phi(x):
    return 0.5 * (1 + erf(x / sqrt(2)))


def phi(x):
    return exp(-x * x / 2) / sqrt(2 * pi)


def E(f, pts=(), lim=12.0):
    """E f(Z), Z~N(0,1)。pts で区間を分ける。"""
    cuts = [-lim] + sorted(p for p in pts if -lim < p < lim) + [lim]
    return sum(integrate.quad(lambda z: f(z) * phi(z), a, b, epsabs=1e-13)[0]
               for a, b in zip(cuts[:-1], cuts[1:]))


def R(n, th):
    mu, c = sqrt(n) * th, n ** 0.25
    a, b = -c - mu, c - mu
    return 1 + (mu * mu - 1) * (Phi(b) - Phi(a)) + b * phi(b) - a * phi(a)


# 命題：ホッジスのリスクの式と数値積分
for n in (100, 1000, 10000):
    c = n ** 0.25
    for th in (0.0, 0.05, n ** -0.25 / 2, 0.3, 1.0):
        mu = sqrt(n) * th
        num = E(lambda z: (mu + z if abs(mu + z) >= c else 0.0) * 0 +
                ((z if abs(mu + z) >= c else -mu) ** 2), pts=(-c - mu, c - mu),
                lim=max(12.0, abs(mu) + c + 2))
        check(f"R formula {n} {th}", abs(num - R(n, th)) < 1e-7)
    th = n ** -0.25 / 2
    check(f"R lower bound {n}", R(n, th) >= sqrt(n) / 4 * (Phi(c / 2) - Phi(-c / 2)) - 1e-12)
check("R(0) decreasing", R(100, 0) > R(1000, 0) > R(10000, 0) >= 0)
check("R(0) small", R(10000, 0) < 1e-6)

# 中央値の例と影響関数
check("E|Z|", abs(E(abs, pts=(0,)) - sqrt(2 / pi)) < 1e-10)
check("median cov", abs(E(lambda z: sqrt(pi / 2) * np.sign(z) * z, pts=(0,)) - 1) < 1e-10)
check("median var", abs(E(lambda z: (sqrt(pi / 2) * np.sign(z) - z) ** 2, pts=(0,)) - (pi / 2 - 1)) < 1e-10)

# アンダーソンの補題（打ち切った正規密度、碗型の損失）
for loss in (lambda y: min(y * y, 1.0), lambda y: float(abs(y) > 0.7), abs):
    for a in (0.5, 2.0):
        def val(w):
            cuts = sorted({-a, a, *[p for p in (-w, -w - 1, -w + 1, -w - 0.7, -w + 0.7) if -a < p < a]})
            return sum(integrate.quad(lambda u: loss(w + u) * phi(u), x, y)[0]
                       for x, y in zip(cuts[:-1], cuts[1:]))
        check("anderson", all(val(w) >= val(0) - 1e-10 for w in np.linspace(-4, 4, 33)))

# V_h = p(h-X)/p(X)
for I, X, h in ((2.0, 0.3, -1.1), (0.5, -2.0, 0.7)):
    p = lambda u: sqrt(I / (2 * pi)) * exp(-I * u * u / 2)
    check("Vh", abs(p(h - X) / p(X) - exp(h * I * X - h * h * I / 2)) < 1e-10)

# 雑音の例：W=2*Phi((X1-X2)/sqrt2)-1 は U(-1,1) で Xbar と独立（モンテカルロ）
rng = np.random.default_rng(20261225)
X = rng.normal(0.7, 1.0, size=(400000, 4))
W = 2 * stats.norm.cdf((X[:, 0] - X[:, 1]) / sqrt(2)) - 1
Zb = sqrt(4) * (X.mean(axis=1) - 0.7)
check("noise unif", stats.kstest(W, stats.uniform(-1, 2).cdf).statistic < 0.004)
check("noise indep", all(abs(np.mean(f * g) - f.mean() * g.mean()) < 0.01
                         for f in (Zb, Zb ** 2) for g in (W, W ** 2)))
for t in (0.8, 2.0):
    check("noise cf", abs(np.mean(np.cos(t * (Zb + W))) - exp(-t * t / 2) * np.sin(t) / t) < 0.006)

# 例題（攪乱母数）：(I^{-1})_11 = 1/(I11 - I12 I22^{-1} I21)
for k in (2, 3, 5):
    A = rng.normal(size=(k, k))
    I = A @ A.T + np.eye(k)
    tilde = I[0, 0] - I[0, 1:] @ np.linalg.solve(I[1:, 1:], I[1:, 0])
    check("nuisance", abs(np.linalg.inv(I)[0, 0] - 1 / tilde) < 1e-9 and tilde <= I[0, 0])

# 例題（指数分布の平均）
for lam in (0.4, 3.0):
    Ex = lambda g: integrate.quad(lambda x: g(x) * lam * exp(-lam * x), 0, np.inf)[0]
    check("exp I", abs(Ex(lambda x: (1 / lam - x) ** 2) - 1 / lam ** 2) < 1e-7)
    check("exp cov", abs(Ex(lambda x: (x - 1 / lam) * (1 / lam - x)) + 1 / lam ** 2) < 1e-7)

# 例題（微分が0の点）の恒等式
for n, h, ph in ((25, 1.3, 0.62), (400, -2.0, 0.41)):
    p = 0.5 + h / sqrt(n)
    lhs = n * (ph * (1 - ph) - p * (1 - p))
    check("flat", abs(lhs - (h * h - (sqrt(n) * (ph - p) + h) ** 2)) < 1e-9)

# 例題（コーシー）
cau = lambda g: sum(integrate.quad(lambda e: g(e) / (pi * (1 + e * e)), a, b, epsabs=1e-12)[0]
                    for a, b in ((-np.inf, 0), (0, np.inf)))
score = lambda e: 2 * e / (1 + e * e)
check("cauchy I", abs(cau(lambda e: score(e) ** 2) - 0.5) < 1e-9)
check("cauchy cov", abs(cau(lambda e: pi / 2 * np.sign(e) * score(e)) - 1) < 1e-9)
check("cauchy M", abs(cau(lambda e: (pi / 2 * np.sign(e) - 2 * score(e)) ** 2) - (pi ** 2 / 4 - 2)) < 1e-9)
check("cauchy eff", abs(2 / (pi ** 2 / 4) - 8 / pi ** 2) < 1e-12 and abs(8 / pi ** 2 - 0.81) < 5e-3)

# 分解定理の指数の恒等式（h = i(s - I^{-1} D^T t)）
for k, m in ((1, 1), (3, 2), (4, 4)):
    A = rng.normal(size=(k, k))
    I = A @ A.T + np.eye(k)
    D = rng.normal(size=(m, k))
    t, s, d = rng.normal(size=m), rng.normal(size=k), rng.normal(size=k)
    Ii = np.linalg.inv(I)
    v = t @ D @ Ii @ D.T @ t
    h = 1j * (s - Ii @ D.T @ t)
    check("decomp hD", abs(h @ d - (1j * s @ d - 1j * t @ D @ Ii @ d)) < 1e-9)
    check("decomp quad", abs(-0.5 * h @ I @ h - (0.5 * s @ I @ s - s @ D.T @ t + v / 2)) < 1e-9)
    check("decomp Dh", abs(1j * t @ D @ h - (-t @ D @ s + v)) < 1e-9)
    total = 1j * t @ D @ h - (0.5 * s @ I @ s - s @ D.T @ t + v / 2)
    check("decomp total", abs(total - (-0.5 * s @ I @ s + v / 2)) < 1e-9)

# 反例（対称性を外す）
c = 0.5
check("asym", 1 - Phi(c) < 0.5)

# A1
for lam in (0.3, 1.0, 2.5, 6.0):
    p = exp(-lam)
    Ef = lambda g: integrate.quad(lambda x: g(x) * lam * exp(-lam * x), 0, 1)[0] + \
        integrate.quad(lambda x: g(x) * lam * exp(-lam * x), 1, np.inf)[0]
    cov = Ef(lambda x: (float(x > 1) - p) * (1 / lam - x))
    check("A1 cov", abs(cov + p) < 1e-8)
    check("A1 M", p * (1 - p) - lam ** 2 * p ** 2 > 0)
check("A1 num", abs(0.3679 / 0.6321 - 0.582) < 5e-4 and abs(exp(-1) / (1 - exp(-1)) - 0.582) < 5e-4)

# A3
for v, cc in ((1.7, 0.8), (0.4, -2.0)):
    s = sqrt(v)
    D = np.array([1, cc / (2 * s)])
    I = np.diag([1 / v, 1 / (2 * v * v)])
    check("A3", abs(D @ np.linalg.solve(I, D) - v * (1 + cc * cc / 2)) < 1e-10)
    check("A3 phi var", abs(E(lambda z: (s * z + cc * (v * z * z - v) / (2 * s)) ** 2) - v * (1 + cc * cc / 2)) < 1e-8)

# B1：ラプラス
lap = lambda g: sum(integrate.quad(lambda e: g(e) * 0.5 * exp(-abs(e)), a, b)[0] for a, b in ((-np.inf, 0), (0, np.inf)))
check("B1", abs(lap(lambda e: (e - np.sign(e)) ** 2) - 1) < 1e-8)
check("B1 cov", abs(lap(lambda e: (e - np.sign(e)) * np.sign(e))) < 1e-8)

# B2
for th0, h in ((0.7, 2.0),):
    n = 1e10
    th = th0 + h / sqrt(n)
    check("B2", abs(n * (1 + th ** 2) / (sqrt(n) + 1) ** 2 - (1 + th0 ** 2)) < 1e-3)

# B3
check("B3", abs(2 * (1 - 0.9772) - 0.0456) < 1e-9 and abs(stats.norm.cdf(2) - 0.9772) < 5e-5)

# B3：固定した delta の下界は 1/2 に近い点で大きくなる。標本の割合は p_h で下界に近づく
L = lambda p, c=1.0: 2 * (1 - Phi(c / sqrt(p * (1 - p))))
check("B3 nbhd", L(0.25) > L(0.2) and L(0.75) > L(0.8))
for p0, h in ((0.5, 1.5), (0.2, -2.0)):
    n = 4_000_000
    p = p0 + h / sqrt(n)
    b = stats.binom(n, p)
    pr = b.cdf(np.ceil(n * p - sqrt(n)) - 1) + b.sf(np.floor(n * p + sqrt(n)))
    check("B3 limit", abs(pr - L(p0)) < 2e-3)

# B4
for n, lam in ((5, 0.7), (40, 2.0)):
    k = np.arange(0, 2000)
    w = stats.poisson.pmf(k, n * lam)
    T = (1 - 1 / n) ** k
    check("B4 mean", abs((w * T).sum() - exp(-lam)) < 1e-10)
    var = (w * T * T).sum() - exp(-2 * lam)
    check("B4 var", abs(var - exp(-2 * lam) * (exp(lam / n) - 1)) < 1e-10)
    eps = -n * log(1 - 1 / n) - 1
    check("B4 eps", 0 <= eps <= 1 / n)

# C1
for kap in (0.5, 1.0, 3.0):
    r0 = E(lambda z: z * z if abs(z) >= kap else 0.0, pts=(-kap, kap))
    check("C1 r0", abs(r0 - (2 * kap * phi(kap) + 2 * (1 - Phi(kap)))) < 1e-9 and r0 < 1)
    vals = [E(lambda z: (z - (m + z if abs(m + z) < kap else 0.0)) ** 2, pts=(-kap - m, kap - m), lim=25)
            for m in np.linspace(-10, 10, 201)]
    check("C1 sup", 1 - 1e-8 <= max(vals) <= 2 + 2 * kap ** 2)

# C2：ガンマ
for al, be in ((0.3, 2.0), (1.0, 1.0), (4.0, 0.5)):
    psi1 = float(special.polygamma(1, al))
    I = np.array([[psi1, 1 / be], [1 / be, al / be ** 2]])
    check("C2 det", al * psi1 > 1)
    inv11 = np.linalg.inv(I)[0, 0]
    check("C2 bound", abs(inv11 - al / (al * psi1 - 1)) < 1e-9 and inv11 > 1 / psi1)
    m, v = al * be, al * be ** 2
    d = stats.gamma(al, scale=be)
    mu3 = d.expect(lambda x: (x - m) ** 3)
    mu4 = d.expect(lambda x: (x - m) ** 4)
    check("C2 mu", abs(mu3 - 2 * al * be ** 3) < 1e-5 * (1 + mu3) and abs(mu4 - 3 * al * (al + 2) * be ** 4) < 1e-5 * (1 + mu4))
    g = np.array([2 / be, -1 / be ** 2])
    S = np.array([[v, 2 * al * be ** 3], [2 * al * be ** 3, (2 * al ** 2 + 6 * al) * be ** 4]])
    check("C2 var", abs(g @ S @ g - 2 * al * (al + 1)) < 1e-9)
    check("C2 ineq", 2 * al * (al + 1) > inv11)

# 数値実験(b)：Var(X - sgn X) = 2 - e^{-2a} - 2a e^{-a}（X = a + ラプラス）
for _a in (0.0, 0.1, 0.7, 2.0):
    _d = lambda x: 0.5 * exp(-abs(x - _a))
    _m = [sum(integrate.quad(lambda x: (x - np.sign(x)) ** k * _d(x), lo, hi, epsabs=1e-13)[0]
              for lo, hi in ((-np.inf, 0), (0, _a), (_a, np.inf)) if lo < hi) for k in (1, 2)]
    check("Var K exact", abs(_m[1] - _m[0] ** 2 - (2 - exp(-2 * _a) - 2 * _a * exp(-_a))) < 1e-9)
# 反例の局所母数：Pn,h(T≠Xbar)=1-Phi(c_n-h/sqrt n) は 0 に行く
_p = [stats.norm.sf(stats.norm.isf(n ** -2.0) - 2 / sqrt(n)) for n in (10, 1000, 100000)]
check("local prob to 0", _p[0] > _p[1] > _p[2] and _p[2] < 1e-9)

if bad:
    print("NG:", bad)
    sys.exit(1)
print("check_ch12: all OK")


# 例題12.3: psi(p)=p(1-p) の差の恒等式（直接の計算）
for _p, _q in ((0.0, 0.53), (1.0, 0.47), (0.3, 0.5)):
    assert abs((_p * (1 - _p) - _q * (1 - _q)) + (_p - _q) * (_p + _q - 1)) < 1e-12
