"""第15章の本文と解答の数値・恒等式・有限の反例を確かめる（乱数は使わない）。

本文の式を写すのではなく、数値積分という別の方法で同じ値が出ることを調べる。
不一致があれば非0で終わる。
"""
import sys

import numpy as np
from scipy.integrate import quad, dblquad

FAIL = []
PI = np.pi


def check(name, cond):
    if not cond:
        FAIL.append(name)
    print(("ok  " if cond else "NG  ") + name)


def close(a, b, tol=1e-7):
    return abs(a - b) <= tol


def cquad(f, a, b, **kw):
    kw.setdefault("limit", 400)
    return quad(lambda t: np.real(f(t)), a, b, **kw)[0] + 1j * quad(lambda t: np.imag(f(t)), a, b, **kw)[0]


def FT(f, xi, A=12.0):
    """ユニタリな規約の1次元フーリエ変換（数値積分）。"""
    return cquad(lambda x: f(x) * np.exp(-1j * xi * x), -A, A) / np.sqrt(2 * PI)


# --- 規約の表：畳み込み・反転・ノルム（非対称な関数で符号も見る） ---
f = lambda x: np.exp(-(x - 0.7) ** 2)
g = lambda x: (1 + x) * np.exp(-2 * x ** 2)
conv = lambda x: quad(lambda y: f(x - y) * g(y), -10, 10)[0]
for xi in (0.3, -1.1):
    check(f"F(f*g)=(2pi)^(1/2) Ff Fg at {xi}", close(FT(conv, xi), np.sqrt(2 * PI) * FT(f, xi) * FT(g, xi)))
check("F(f') = i xi Ff", close(FT(lambda x: -2 * (x - .7) * f(x), 1.3), 1.3j * FT(f, 1.3)))
check("Plancherel", close(quad(lambda x: f(x) ** 2, -10, 10)[0],
                          quad(lambda s: abs(FT(f, s)) ** 2, -10, 10)[0]))
check("F^-1 g(x)=Fg(-x)", close(FT(lambda s: FT(f, s), -0.4, 10), f(0.4)))

# --- H^{-s} の双対の式 f(u) = int Ff(xi) Fu(-xi) ---
check("duality pairing", close(quad(lambda x: f(x) * g(x), -10, 10)[0],
                               cquad(lambda s: FT(f, s) * FT(g, -s), -14, 14)))

# --- delta^(k) の階数：psi_eps の半ノルム ---
x0 = np.linspace(-1, 1, 4001)
k = 3
# psi(x) = x^3/6 * exp(1 - 1/(1-x^2))：psi'''(0) = 1
psi = lambda x: np.where(np.abs(x) < 1, x ** 3 / 6 * np.exp(1 - 1 / np.clip(1 - x ** 2, 1e-12, None)), 0.0)
h = 1e-2
d3 = (psi(2 * h) - 2 * psi(h) + 2 * psi(-h) - psi(-2 * h)) / (2 * h ** 3)
check("psi'''(0)=1", abs(d3 - 1) < 2e-3)
seminorms = []
for eps in (1e-1, 1e-2):
    x = eps * x0
    y = eps ** k * psi(x / eps)
    tot = 0.0
    for j in range(k):
        tot += np.max(np.abs(y))
        y = np.gradient(y, x)
    seminorms.append(tot)
check("p_{k-1}(psi_eps) -> 0 (ratio about 1/10)", seminorms[1] < 0.2 * seminorms[0])

# --- 主値の下からの評価 ---
def bump_int(t):
    return np.exp(-1 / (1 - t * t)) if abs(t) < 1 else 0.0


Z = quad(bump_int, -1, 1)[0]
H = lambda t: -1.0 if t <= -1 else (1.0 if t >= 1 else 2 * quad(bump_int, -1, t)[0] / Z - 1)


def chi(x):
    a = abs(x)
    if a <= 0.5:
        return 1.0
    if a >= 1:
        return 0.0
    return (1 - H(4 * a - 3)) / 2


for m in (4, 32, 256):
    val = 2 * quad(lambda x: H(m * x) * chi(x) / x, 0, 1, points=[1 / m, .5], limit=200)[0]
    check(f"PV(phi_{m}) >= 2 log(m/2)", val >= 2 * np.log(m / 2) - 1e-8)

# --- ラプラシアンの基本解（n=2..5）：int E(-Delta phi) = phi(0) ---
for n in (2, 3, 4, 5):
    from math import gamma
    sig = 2 * PI ** (n / 2) / gamma(n / 2)
    E = (lambda r: -np.log(r) / (2 * PI)) if n == 2 else (lambda r, n=n, s=sig: 1 / ((n - 2) * s * r ** (n - 2)))
    phi = lambda r: (1 - r * r) ** 5
    d1 = lambda r: -10 * r * (1 - r * r) ** 4
    d2 = lambda r: -10 * (1 - r * r) ** 4 + 80 * r * r * (1 - r * r) ** 3
    val = quad(lambda r: E(r) * (-(d2(r) + (n - 1) / r * d1(r))) * sig * r ** (n - 1), 0, 1)[0]
    check(f"-Delta E = delta, n={n}", close(val, phi(0)))

# --- 熱作用素の基本解（n=1,2）：phi = exp(-t^2-|x|^2)(1+t) ---
for n in (1, 2):
    sig = 2.0 if n == 1 else 2 * PI
    def integrand(r, t):
        e = (4 * PI * t) ** (-n / 2) * np.exp(-r * r / (4 * t))
        a = np.exp(-t * t - r * r)
        dt = a * (1 - 2 * t * (1 + t))
        lap = (1 + t) * a * (4 * r * r - 2 * n)
        return e * (-dt - lap) * sig * r ** (n - 1)
    # r = sqrt(t) w, t = s^2 で特異性を除く
    val = dblquad(lambda w, s: integrand(s * w, s * s) * s * 2 * s, 1e-9, 7, 0, 14, epsabs=1e-11)[0]
    check(f"(d_t - Delta)E = delta, n={n}", close(val, 1.0, 1e-6))

# --- R^3 の湯川型 G と FG ---
G = lambda r: np.exp(-r) / (4 * PI * r)
phi = lambda r: np.exp(-r * r)
lap = lambda r: (4 * r * r - 6) * np.exp(-r * r)
check("(1-Delta)G = delta", close(quad(lambda r: G(r) * (phi(r) - lap(r)) * 4 * PI * r * r, 0, 12)[0], 1.0))
for s in (0.0, 0.8, 2.5):
    val = (2 * PI) ** (-1.5) * quad(lambda r: G(r) * np.sinc(s * r / PI) * 4 * PI * r * r, 0, 60, limit=400)[0]
    check(f"FG({s}) = (2pi)^(-3/2)/(1+s^2)", close(val, (2 * PI) ** -1.5 / (1 + s * s)))

# --- -u''+u=delta の解 e^{-|x|}/2 ---
for xi in (0.0, 1.7):
    val = 2 * quad(lambda x: np.exp(-x) / 2 * np.cos(xi * x), 0, 60, limit=400)[0] / np.sqrt(2 * PI)
    check(f"F(e^-|x|/2)({xi})", close(val, (2 * PI) ** -.5 / (1 + xi * xi)))

# --- F PV = -i sqrt(pi/2) sgn：奇関数の試験関数で PV(F phi) と比べる ---
ph = lambda s: s * np.exp(-s * s)
Fph = lambda x: -1j * x / (2 * np.sqrt(2)) * np.exp(-x * x / 4)
check("F(s e^{-s^2}) closed form", close(FT(ph, 1.2), Fph(1.2)))
lhs = cquad(lambda x: Fph(x) / x if x != 0 else -1j / (2 * np.sqrt(2)), -30, 30)
rhs = -1j * np.sqrt(PI / 2) * cquad(lambda s: np.sign(s) * ph(s), -10, 10, points=[0])
check("PV(F phi) = F(PV)(phi)", close(lhs, rhs))

# --- F cos(ax), F x, x delta' ---
a = 1.3
psi_ = lambda s: np.exp(-(s - .4) ** 2)
Fpsi = lambda x: FT(psi_, x, 14)
lhs = cquad(lambda x: np.cos(a * x) * Fpsi(x), -14, 14)
check("F cos(ax)", close(lhs, np.sqrt(PI / 2) * (psi_(a) + psi_(-a)), 1e-6))
lhs = cquad(lambda x: x * Fpsi(x), -14, 14)
dpsi0 = -2 * (0 - .4) * psi_(0)
check("F x = i sqrt(2pi) delta'", close(lhs, 1j * np.sqrt(2 * PI) * (-dpsi0), 1e-6))

# --- 演習B3 ---
for m in (1.0, 2.0, 3.0):
    val = quad(lambda x: np.sin(m * x) ** 2 * np.exp(-x * x), -12, 12, limit=400)[0]
    check(f"int sin^2(mx) e^(-x^2), m={m}", close(val, np.sqrt(PI) / 2 * (1 - np.exp(-m * m))))

# --- 演習A1：d1 d2 1_{quadrant} = delta ---
phi2 = lambda x, y: np.exp(-(x - .3) ** 2 - (y + .2) ** 2)
d12 = lambda x, y: 4 * (x - .3) * (y + .2) * phi2(x, y)
check("A1", close(dblquad(lambda y, x: d12(x, y), 0, 12, 0, 12)[0], phi2(0, 0), 1e-6))

# --- delta in H^s の境目（n=1,3）：部分積分の増え方 ---
for n in (1, 3):
    for s, conv_ in ((-n / 2 - 0.3, True), (-n / 2, False)):
        I = [quad(lambda t: (1 + np.exp(2 * t)) ** s * np.exp(n * t), 0, T, limit=400)[0] for T in (20, 40, 80)]
        inc1, inc2 = I[1] - I[0], I[2] - I[1]
        check(f"H^s threshold n={n}, s={s}", (inc2 < 0.1 * inc1) if conv_ else (inc2 > 1.9 * inc1))

# --- e^x は S' にない：q_N(phi_k) -> 0 なのに作用は発散 ---
vals = [np.exp(k_ / 2) * quad(lambda t: np.exp(t) * bump_int(t), -1, 1)[0] for k_ in (20, 40, 80)]
sn = [(1 + (k_ + 1) ** 2) ** 3 * np.exp(-k_ / 2) for k_ in (40, 80, 160)]
check("e^x counterexample", vals[0] < vals[1] < vals[2] and sn[0] > sn[1] > sn[2] and sn[2] < 1e-18)

# --- 例題：|u(0)| <= C ||u||_{H^1} の最小の C = ||delta||_{H^{-1}} ---
C2 = quad(lambda s: 1 / (1 + s * s), -np.inf, np.inf)[0] / (2 * PI)
n2 = 2 * quad(lambda x: 2 * np.exp(-2 * x), 0, np.inf)[0]
check("||delta||_{H^-1}^2 = 1/2", close(C2, 0.5))
check("equality for e^{-|x|}", close(n2, 2.0) and close(1.0, np.sqrt(C2 * n2)))

print(f"{len(FAIL)} failures")
sys.exit(1 if FAIL else 0)
