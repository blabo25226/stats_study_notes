"""PR2 第6章「特性関数」の本文と解答に出る数値・恒等式・有限の反例を assert で確かめる。

使い方: python verify/check_ch06.py   （不一致があれば AssertionError で非0終了）

設計書はこの章に数値実験を指定していないので、sim_ch06.py はない。
乱数を使うのは、正定値性と不等式を確かめる点を選ぶときだけである（seed は固定）。
有限個の t, n, T しか調べていないので、証明の代わりにはならない。
"""
from fractions import Fraction as F
from math import comb, erf, exp, factorial, log, pi, sqrt

import mpmath as mp
import numpy as np
import sympy as sp
from scipy import integrate, special, stats

rng = np.random.default_rng(6)
quad = lambda f, a, b, **k: integrate.quad(f, a, b, limit=500, **k)[0]


def close(a, b, tol=1e-9):
    return abs(a - b) <= tol * max(1, abs(b))


def cf(p, t, a, b):
    """密度 p の ∫_a^b p(x) e^{itx} dx"""
    return quad(lambda x: p(x) * np.cos(t * x), a, b) + 1j * quad(lambda x: p(x) * np.sin(t * x), a, b)


sinc = lambda x: np.sinc(np.asarray(x) / pi)  # sin x / x
Si = lambda T: special.sici(T)[0]
T7 = [-3.1, -1.0, -0.2, 0.3, 1.5, 2.7, 6.0]

# ---- 表6.4 主な分布の特性関数と、φ'(0)=i EX, φ''(0)=-EX^2 ----
t, s = sp.symbols("t s", real=True)
lam, a, m, v, p = sp.symbols("lambda a m v p", positive=True)
n = 7
tab = {
    "bin": ((1 - p + p * sp.exp(sp.I * t)) ** n, n * p, n * p * (1 - p)),
    "poi": (sp.exp(lam * (sp.exp(sp.I * t) - 1)), lam, lam),
    "exp": (lam / (lam - sp.I * t), 1 / lam, 1 / lam ** 2),
    "nor": (sp.exp(sp.I * m * t - v * t ** 2 / 2), m, v),
    "lap": (1 / (1 + t ** 2), 0, 2),
}
for f, mean, var in tab.values():
    m1 = sp.simplify(sp.diff(f, t).subs(t, 0) / sp.I)
    m2 = sp.simplify(-sp.diff(f, t, 2).subs(t, 0))
    assert sp.simplify(m1 - mean) == 0 and sp.simplify(m2 - m1 ** 2 - var) == 0
ser = sp.series(sp.sin(a * t) / (a * t), t, 0, 4).removeO()
assert sp.simplify(ser - (1 - a ** 2 * t ** 2 / 6)) == 0  # 分散 a^2/3
for u in T7:
    assert close(sum(stats.binom.pmf(k, 7, .3) * np.exp(1j * u * k) for k in range(8)), (1 - .3 + .3 * np.exp(1j * u)) ** 7)
    assert close(sum(stats.poisson.pmf(k, 1.7) * np.exp(1j * u * k) for k in range(80)), np.exp(1.7 * (np.exp(1j * u) - 1)))
    assert close(cf(lambda x: 1 / 5, u, -2.5, 2.5), sinc(2.5 * u))
    assert close(cf(lambda x: 2 * exp(-2 * x), u, 0, 30), 2 / (2 - 1j * u), 1e-8)
    assert close(cf(lambda x: stats.norm.pdf(x, .4, 1.3), u, -15, 15), np.exp(.4j * u - 1.69 * u * u / 2), 1e-8)
    assert close(cf(lambda x: exp(-abs(x)) / 2, u, -40, 0) + cf(lambda x: exp(-abs(x)) / 2, u, 0, 40), 1 / (1 + u * u), 1e-8)
    cau = 2 * integrate.quad(lambda x: 1 / (pi * (1 + x * x)), 0, np.inf, weight="cos", wvar=abs(u))[0]
    assert close(cau, exp(-abs(u)), 1e-7)

# 符号：率1の指数分布。φ(ξ)=1/(1-iξ), p^(ξ)=1/(1+iξ)=φ(-ξ)
assert sp.diff(1 / (1 - sp.I * t), t).subs(t, 0) == sp.I and sp.diff(1 / (1 + sp.I * t), t).subs(t, 0) == -sp.I

# ---- 命題6.x 正定値、図6.1、反例（コーシー X=Y）、1_{0} ----
cfs = [np.cos, lambda x: np.exp(-abs(x)), lambda x: np.exp(-x * x / 2), lambda x: 1 / (1 + x * x), sinc,
       lambda x: np.maximum(0, 1 - abs(x)), lambda x: (np.abs(x) < 1e-12).astype(float)]
for _ in range(60):
    q = rng.choice(np.arange(-6, 7) / 2, size=7)  # 重なる点も含む
    D = q[:, None] - q[None, :]
    assert all(np.linalg.eigvalsh(f(D)).min() > -1e-10 for f in cfs)
# e^{-t^4} は正定値でない（ある有限個の点で負の固有値が出る）
g = np.linspace(-1, 1, 9)
assert np.linalg.eigvalsh(np.exp(-(g[:, None] - g[None, :]) ** 4)).min() < -1e-3
assert close(np.mean(np.exp(1j * 2 * pi * np.arange(4))), 1)
for u in np.linspace(-pi / 2 + .01, pi / 2 - .01, 101):  # |t|<π/2 で φ=e^{3it/2} cos t cos(t/2)、偏角は 3t/2
    c4 = np.mean(np.exp(1j * u * np.arange(4)))
    assert abs(c4 - np.exp(1.5j * u) * np.cos(u) * np.cos(u / 2)) < 1e-12
    assert abs(np.angle(c4 * np.exp(-1.5j * u))) < 1e-9

# ---- 補題 展開の誤差 ----
for x in np.concatenate([rng.uniform(-12, 12, 300), [0.0, 1e-2]]):
    acc = 0
    for k in range(9):
        acc += (1j * x) ** k / factorial(k)
        bd = min(abs(x) ** (k + 1) / factorial(k + 1), 2 * abs(x) ** k / factorial(k))
        assert abs(np.exp(1j * x) - acc) <= bd * (1 + 1e-9) + 1e-11

# ---- 反例 連続微分可能だが平均がない（項別微分した級数の一様収束） ----
nn = np.arange(2, 400_001, dtype=float)
a_n = 1 / (nn * np.log(nn))
assert np.all(np.diff(a_n) < 0)
Ns = (2, 10, 100, 1000, 10000)
worst = dict.fromkeys(Ns, 0.0)
for u in np.concatenate([np.geomspace(1e-5, pi, 60), [2.0, 3.0, pi]]):
    term = np.sin(nn * u) * a_n
    for N in Ns:
        T_, idx = term[N - 2:], nn[N - 2:]
        A = idx <= 1 / u
        sA, sB = np.cumsum(T_[A]), np.cumsum(T_[~A])  # N' を動かしたときの部分和
        if sA.size:
            assert np.abs(sA).max() <= 1 / log(N) + 1e-12
        if sB.size:
            assert np.abs(sB).max() <= pi / log(N) + 1e-12
        worst[N] = max(worst[N], np.abs(np.cumsum(T_)).max())
    if u >= .01:  # 部分和 |Σ sin nt| <= 1/sin(t/2) <= π/t
        for p0 in (2, 7, 50):
            assert np.abs(np.cumsum(np.sin(nn[p0 - 2:20000] * u))).max() <= 1 / np.sin(u / 2) + 1e-7
        assert 1 / np.sin(u / 2) <= pi / u + 1e-12
assert all(worst[N] <= (1 + pi) / log(N) for N in Ns) and worst[10000] < worst[1000] < worst[100] < worst[10]
psi_ = lambda u: np.sum(np.cos(nn * u) * a_n / nn)  # Σ cos nt/(n² log n)
for u in (.05, .5, 2.0):
    assert abs((psi_(u + 1e-4) - psi_(u - 1e-4)) / 2e-4 + np.sum(np.sin(nn * u) * a_n)) < 2e-3
# 奇数次 2m-1（m=2）：確率 c/(n^4 log n) の特性関数の2階微分は -Σ cos nt/(n² log n) の定数倍
phi4 = lambda u: mp.fsum(mp.cos(k * u) / (mp.mpf(k) ** 4 * mp.log(k)) for k in range(2, 400))
psi4 = lambda u: mp.fsum(mp.cos(k * u) / (mp.mpf(k) ** 2 * mp.log(k)) for k in range(2, 400))
assert abs(mp.diff(phi4, .7, 2) + psi4(.7)) < 1e-6

# ---- 反転公式 ----
def JT(x, a_, b_, T):
    return (np.sign(x - a_) * Si(abs(x - a_) * T) - np.sign(x - b_) * Si(abs(x - b_) * T)) / pi


def IT(phi, a_, b_, T):
    f = lambda u: (((np.exp(-1j * u * a_) - np.exp(-1j * u * b_)) / (1j * u)) * phi(u)).real
    return integrate.quad(f, 1e-12, T, limit=4000)[0] / pi


K = max(Si(x) for x in np.linspace(0, 60, 60001))
assert close(K, Si(pi), 1e-6) and 1.85 < K < 1.86
for x, lim in ((-1.3, 0), (0, .5), (.4, 1), (1, .5), (1.7, 0)):
    assert abs(JT(x, 0, 1, 4000.) - lim) < 1e-3
    assert abs(IT(lambda u: np.exp(1j * u * x), 0, 1, 40.) - JT(x, 0, 1, 40.)) < 1e-8
    assert all(abs(JT(x, 0, 1, T)) <= 2 * K / pi for T in np.linspace(0, 90, 400))
assert abs(IT(lambda u: 1, 0, 1, 50.) - Si(50.) / pi) < 1e-8  # δ_0, a=0, b=1
# 混合：0 と 1 に 1/4 ずつ、残り 1/2 は N(0,1)。a=0,b=1
Phi = lambda x: .5 * (1 + erf(x / sqrt(2)))
mix = lambda u: .25 + .25 * np.exp(1j * u) + .5 * np.exp(-u * u / 2)
assert abs(IT(mix, 0, 1, 300.) - (.5 * (Phi(1) - Phi(0)) + .125 + .125)) < 2e-3
# ラプラス分布の特性関数から e^{-|x|}
for x in (0.3, 1.0, 2.5):
    val = 2 * integrate.quad(lambda u: 1 / (pi * (1 + u * u)), 0, np.inf, weight="cos", wvar=x)[0]
    assert close(val, exp(-x), 1e-7)

# ---- [-1,1] だけで等しい2つの特性関数 ----
q = lambda x: (1 - np.cos(x)) / (pi * x * x) if abs(x) > 1e-4 else 1 / (2 * pi)
tq = lambda u, L=4000: 2 * sum(quad(lambda x: q(x) * np.cos(u * x), j * 40, (j + 1) * 40) for j in range(L // 40))
assert abs(tq(0) - 1) < 2 / (pi * 4000) * 1.5
for u in (.25, .5, .9, 1.5, 2.0):
    assert abs(tq(u) - max(0, 1 - u)) < 1e-3
kk = np.arange(1, 400001, 2, dtype=float)
nu = 2 / (pi * kk) ** 2
assert abs(.5 + 2 * nu.sum() - 1) < 2e-6
for u in (0, .3, .7, 1, 1.4, 2, 2.6):
    tri = 1 - abs((u + 1) % 2 - 1)
    assert abs(.5 + 2 * np.sum(nu * np.cos(pi * kk * u)) - tri) < 2e-6
for k in (1, 2, 3, 4):
    c = quad(lambda x: (1 - x) * np.cos(pi * k * x), 0, 1)
    assert abs(c - (1 - (-1) ** k) / (pi * k) ** 2) < 1e-10
assert close(2 / pi ** 2, .2026, 1e-3) and close(2 / (9 * pi ** 2), .0225, 2e-3)  # 図の高さ

# ---- 多次元 ----
S, U = sp.symbols("S U", real=True)
assert sp.expand((S + U) ** 2 / 2 + (S - U) ** 2 / 2 - S ** 2 - U ** 2) == 0
assert exp(-abs(1 - 1)) == 1 and exp(-1 - 1) < 1 and close(exp(-abs(1 + 2)), exp(-1 - 2))

# ---- 裾の評価と連続性定理 ----
for u in (.1, .5, 1, 2, 5):
    # コーシー、正規、±1、一様(-3,3)
    rhs = lambda ph: 2 / u * quad(lambda x: 1 - ph(x), 0, u)
    assert 2 * (.5 - np.arctan(2 / u) / pi) <= rhs(lambda x: exp(-x)) + 1e-12
    assert 2 * (1 - Phi(2 / u)) <= rhs(lambda x: exp(-x * x / 2)) + 1e-12
    assert (1 if 2 / u <= 1 else 0) <= rhs(np.cos) + 1e-12
    assert max(0, 1 - (2 / u) / 3) <= rhs(lambda x: sinc(3 * x)) + 1e-12
for u in T7:
    c = 1.7 * (np.exp(1j * u) - 1)
    errs = []
    for N in (10, 100, 1000):
        z, w_ = 1 + c / N, np.exp(c / N)
        assert abs(z) <= 1 + 1e-15 and abs(w_) <= 1 + 1e-15
        assert abs(z ** N - np.exp(c)) <= N * abs(z - w_) + 1e-12
        errs.append(N * abs(z - w_))
    assert errs[2] < errs[0] / 50 or errs[0] < 1e-12
# n>=λ を外すと |z_n|<=1 が壊れる：λ=3, n=1, t=π で z=-5
assert abs(1 + 3 * (np.exp(1j * pi) - 1) + 5) < 1e-12
# P(X_n=n)=1/n : φ_n→1, 平均 1
assert all(abs((1 - 1 / N) + np.exp(1j * u * N) / N - 1) <= 2 / N for N in (10, 1000) for u in T7)

# ---- モーメント問題 ----
# 第1段の評価：ラプラス分布 r=1/2 で C=E e^{|X|/2}=2, E|X|^n=n! <= C n!/r^n
assert close(quad(lambda x: exp(-x / 2), 0, 80), 2)
# 局所展開の誤差 C(|h|/r)^{2m}：ラプラス分布、t0=1.3, h=0.2
f = sp.lambdify(t, 1 / (1 + t ** 2), "mpmath")
mp.mp.dps = 40
co = mp.taylor(f, mp.mpf("1.3"), 14)
for mm in range(1, 7):
    app = sum(co[k] * mp.mpf("0.2") ** k for k in range(2 * mm))
    assert abs(f(mp.mpf("1.5")) - app) <= 2 * mp.mpf("0.4") ** (2 * mm)
# 対数正規：モーメントが a によらない
gauss = lambda y: mp.exp(-y * y / 2) / mp.sqrt(2 * mp.pi)
for k in range(6):
    base = mp.quad(lambda z: mp.exp(k * z) * gauss(z), mp.linspace(k - 14, k + 14, 57))
    pert = mp.quad(lambda z: mp.exp(k * z) * gauss(z) * mp.sin(2 * mp.pi * z), mp.linspace(k - 14, k + 14, 57))
    assert abs(base / mp.exp(mp.mpf(k * k) / 2) - 1) < 1e-15 and abs(pert) < 1e-14 * mp.exp(mp.mpf(k * k) / 2)
pert = mp.quad(lambda z: mp.exp(z / 4) * gauss(z) * mp.sin(2 * mp.pi * z), mp.linspace(-14, 14, 57))
assert abs(pert - mp.exp(mp.mpf(1) / 32) * mp.exp(-2 * mp.pi ** 2)) < 1e-18
# s^k e^{k^2/2}/k! は k→∞ で発散
assert all(k * log(.01) + k * k / 2 - special.gammaln(k + 1) > k for k in range(25, 200))
# 第1段から E[X^{2k}]^{1/(2k)} <= max(C,1) 2k/r
assert all((C_ * factorial(2 * k)) ** (1 / (2 * k)) <= max(C_, 1) * 2 * k for C_ in (1, 2, 9.5) for k in range(1, 60))
# 率1の指数分布のモーメント
assert [sp.diff(1 / (1 - sp.I * t), t, k).subs(t, 0) for k in (1, 2)] == [sp.I, -2]

# ラプラス変換：対数正規分布（s>0 で M(s)=∞）でも L(-iu)=φ(u)。変数 z=log x と x で別々に積分して比べる
mp.mp.dps = 15
for u in (.5, 1.5):
    lz = mp.quad(lambda y: mp.exp(1j * u * mp.exp(y)) * gauss(y), mp.linspace(-10, 5, 121))
    assert abs(complex(lz) - cf(stats.lognorm(1).pdf, u, 0, 150)) < 1e-5

# ==== 演習 ====
# A1
phiS = 2 / (2 - sp.I * t) * sp.series(sp.sin(t) / t, t, 0, 4).removeO()
assert sp.simplify(sp.diff(phiS, t).subs(t, 0) - sp.I / 2) == 0
assert sp.simplify(sp.diff(2 / (2 + sp.I * t), t).subs(t, 0) + sp.I / 2) == 0
# A2 (ア) (ウ)
assert sp.simplify(sp.cos(t) ** 2 - (sp.Rational(1, 2) + sp.cos(2 * t) / 2)) == 0
assert sp.diff(sp.cos(t ** 2), t, 2).subs(t, 0) == 0
# A3 (3)
assert close(float(sinc(3 * pi / 2)), -2 / (3 * pi))
# A4 (イ)
for u in T7:
    for N in (5, 50):
        r = np.arange(1, 60 * N)
        assert close(np.sum((1 - 1 / N) ** (r - 1) / N * np.exp(1j * u * r / N)), 1 / (1 + N * (np.exp(-1j * u / N) - 1)), 1e-8)
    assert abs(1 / (1 + 1e6 * (np.exp(-1j * u / 1e6) - 1)) - 1 / (1 - 1j * u)) < 1e-4
# B1
pB = lambda x: sqrt(2) / (pi * (1 + x ** 4))
u = sp.symbols("u", positive=True)
fB = sp.exp(-u) * (sp.cos(u) + sp.sin(u))
for x in (.4, 1., 3.):
    val = 2 * integrate.quad(pB, 0, np.inf, weight="cos", wvar=x)[0]
    assert close(val, float(fB.subs(u, x / sqrt(2))), 1e-7)
d1 = sp.simplify(sp.diff(fB, u) / sp.sqrt(2)); d2 = sp.simplify(sp.diff(fB, u, 2) / 2)
assert sp.simplify(d1 + sp.sqrt(2) * sp.exp(-u) * sp.sin(u)) == 0
assert sp.simplify(d2 + sp.exp(-u) * (sp.cos(u) - sp.sin(u))) == 0
assert d2.subs(u, 0) == -1 and sp.diff(d2, u).subs(u, 0) / sp.sqrt(2) == sp.sqrt(2)
assert close(2 * quad(pB, 0, np.inf), 1) and close(2 * quad(lambda x: x * x * pB(x), 0, np.inf), 1)
# B1 (1) 半円の上の積分は上界 πR/(R^4-1) 以下
for R_ in (3., 10.):
    z_ = lambda th: R_ * np.exp(1j * th)
    ig = lambda th: np.exp(1j * z_(th)) / (1 + z_(th) ** 4) * 1j * z_(th)
    assert abs(quad(lambda th: ig(th).real, 0, pi) + 1j * quad(lambda th: ig(th).imag, 0, pi)) <= pi * R_ / (R_ ** 4 - 1)
# B2
for N in range(1, 12):
    assert close(quad(lambda x: np.cos(x) ** (2 * N), -pi / 2, pi / 2) / pi, comb(2 * N, N) / 4 ** N)
assert F(comb(10, 5), 2 ** 10) == F(252, 1024) and round(252 / 1024, 4) == .2461
assert round(5 * 3.1416, 3) == 15.708 and round(sqrt(15.708), 3) == 3.963 and round(1 / 3.963, 4) == round(1 / sqrt(5 * pi), 4) == .2523
assert .024 < .2523 / .2461 - 1 < .026
x = np.linspace(-pi / 2, pi / 2, 2001)
assert np.all(np.cos(x) <= np.exp(-x * x / 2) + 1e-15)
assert abs(sqrt(5000) * exp(special.gammaln(10001) - 2 * special.gammaln(5001) - 10000 * log(2)) - 1 / sqrt(pi)) < 1e-4
# B3 (2)：X は 0,1,√2 を 1/2,1/3,1/6 → Σ=1/4+1/9+1/36=7/18
pts, w3 = np.array([0, 1, sqrt(2)]), np.array([1 / 2, 1 / 3, 1 / 6])
diff = pts[:, None] - pts[None, :]
assert abs(np.sum(np.outer(w3, w3) * sinc(1e5 * diff)) - 7 / 18) < 1e-4
# B3 (4)
val = lambda N: np.prod([abs(np.cos(2 * pi * 3.0 ** (N - k))) for k in range(1, 40)])
assert all(close(val(N), val(1), 1e-8) for N in range(1, 7)) and abs(val(1) - .3714) < 5e-4
assert close(abs(np.cos(2 * pi / 3)), .5) and 2 * pi / 9 < pi / 2
# B4 (3)
assert sp.expand((1 - sp.I) ** 2 + 1) == 1 - 2 * sp.I and sp.expand((1 - sp.I) ** 2 * 2) == -4 * sp.I
assert sp.expand((1 - sp.I * (S + U)) * (1 - sp.I * (S - U)) - ((1 - sp.I * S) ** 2 + U ** 2)) == 0
# B5
b = sp.symbols("beta", positive=True)
fs = sp.exp(lam * (b / (b - sp.I * t) - 1))
assert sp.simplify(b / (b - sp.I * t) - 1 - sp.I * t / (b - sp.I * t)) == 0
m1 = sp.simplify(sp.diff(fs, t).subs(t, 0) / sp.I); m2 = sp.simplify(-sp.diff(fs, t, 2).subs(t, 0))
assert sp.simplify(m1 - lam / b) == 0 and sp.simplify(m2 - m1 ** 2 - lam * 2 / b ** 2) == 0
assert sp.limit(sp.I * t / (b - sp.I * t), t, sp.oo) == -1
# C1 (4)(5)
f1 = lambda x: abs(np.exp(1j * x) + np.exp(4j * x) + np.exp(10j * x)) / 3
assert close(f1(2 * pi / 3), 1) and max(f1(np.linspace(.05, 2 * pi / 3 - .05, 4000))) < 1 - 1e-3
f2 = lambda x: abs(1 + np.exp(1j * x) + np.exp(1j * sqrt(2) * x)) / 3
for M in (5, 50, 500):
    Q = min(range(1, M + 1), key=lambda j: abs(j * sqrt(2) - round(j * sqrt(2))))
    assert abs(Q * sqrt(2) - round(Q * sqrt(2))) < 1 / M and f2(2 * pi * Q) >= 1 - 2 * pi / (3 * M)
# C2：φ(2t)=φ(t)^4 と誤差評価 4^n |φ(h)-e^{-h²/2}|（φ=cos の場合は 0 に近づき、cos 自身は (4) の関係をみたさない）
assert all(close(exp(-(2 * x) ** 2 / 2), exp(-x * x / 2) ** 4) for x in (.3, 1.1))
# C3 (2)(3)(4)
knots = np.array([0, .5, 1.5, 4.0]); vals = np.array([1, .5, .2, 0])
sl = -np.diff(vals) / np.diff(knots); cc = np.append(sl, 0)
pj = (cc[:-1] - cc[1:]) * knots[1:]
assert np.all(pj >= 0) and close(pj.sum(), 1)
x = np.linspace(0, 5, 501)
assert np.allclose(sum(q_ * np.maximum(0, 1 - x / s_) for q_, s_ in zip(pj, knots[1:])), np.interp(x, knots, vals))
for al in (.5, 1.0):
    N = 4; tj = np.arange(4 ** N + 1) / 2 ** N; y = np.exp(-tj ** al)
    assert np.all(np.diff(y, 2) >= -1e-15)
    slope = (y[-1] - y[-2]) * 2 ** N
    assert slope <= 0 and y[-1] >= 0
# C3 (5)
tri = lambda x: 1 - abs((x + 1) % 2 - 1)
x = np.linspace(-7, 7, 1401)
assert np.allclose(np.maximum(0, 1 - abs(x)) ** 2, np.maximum(0, 1 - abs(x)) * tri(x)) and tri(2) == 1
# C4：n=⌈1/|h|⌉ で 1<=|nh|<=2
for h in rng.uniform(1e-6, 1, 2000):
    assert 1 - 1e-12 <= np.ceil(1 / h) * h <= 2

print("check_ch06: all assertions passed")
