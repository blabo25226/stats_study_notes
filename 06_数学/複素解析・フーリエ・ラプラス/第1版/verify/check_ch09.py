"""第9章「超関数の入口とポアソンの和公式」の本文と解答に出る数値・恒等式・反例を assert で確かめる。

使い方: python verify/check_ch09.py          （不一致があれば非0で終了）
        python verify/check_ch09.py table    （検算に加えて、本文の表9の行を表示する）

乱数は使わない（この章に乱数実験はない）。超関数の式は、左右対称でない試験関数を1つ以上とって、
両辺の積分を mpmath で比べる。有限個の試験関数と有限の ε で調べるだけなので、証明の代わりにはならない。
"""
import sys

import mpmath as mp
import numpy as np
from scipy import integrate

mp.mp.dps = 20
mpf, pi, exp, sqrt, inf, q = mp.mpf, mp.pi, mp.exp, mp.sqrt, mp.inf, mp.quad


def near(a, b, tol=mpf("1e-12")):
    assert abs(a - b) <= tol, (mp.nstr(a, 20), mp.nstr(b, 20), tol)


def bump0(x):
    return exp(-1 / (1 - x * x)) if abs(x) < 1 else mpf(0)


CN = 1 / q(bump0, [-1, 0, 1])
near(CN, mpf("2.2523"), mpf("5e-5"))  # 図9.1 の係数
rho = lambda x: CN * bump0(x)


def drho(x):
    return rho(x) * (-2 * x / (1 - x * x) ** 2) if abs(x) < 1 else mpf(0)


# 非対称な試験関数（台 [-1.7, 2.3]）
def phi(x, k=0):
    u = (x - mpf("0.3")) / 2
    if abs(u) >= 1:
        return mpf(0)
    f = lambda y: bump0((y - mpf("0.3")) / 2) * (1 + y / 3 + mp.sin(y) / 5)
    return mp.diff(f, x, k) if k else f(x)


R = [mpf("-1.7"), -1, 0, 1, mpf("2.3")]


def pair(f, k=0, pts=R):
    return q(lambda x: f(x) * phi(x, k), pts)


# ---- 系 H'=δ, |x|''=2δ と例題9.1
near(-pair(lambda x: 1 if x > 0 else 0, 1), phi(0), mpf("1e-9"))
near(pair(abs, 2), 2 * phi(0), mpf("1e-9"))
tri = lambda x: max(1 - abs(x), 0)
near(pair(tri, 2), phi(-1) - 2 * phi(0) + phi(1), mpf("1e-9"))
# 演習A1
e = lambda x: exp(-abs(x))
near(-pair(e, 2) + pair(e), 2 * phi(0), mpf("1e-9"))
par = lambda x: max(1 - x * x, 0)
near(pair(par, 2), -2 * q(phi, [-1, 0, 1]) + 2 * phi(-1) + 2 * phi(1), mpf("1e-9"))
# 演習A3： aδ' = a(0)δ' - a'(0)δ（a=e^{2x}）
a = lambda x: exp(2 * x)
near(-mp.diff(lambda x: a(x) * phi(x), 0), a(0) * (-phi(0, 1)) - 2 * phi(0), mpf("1e-12"))
# 定理（基本解）：u = E*f は -u''=f
f = lambda y: rho(y - mpf("0.4"))
u = lambda x: q(lambda y: -abs(x - y) / 2 * f(y), sorted({mpf("-0.6"), mpf("1.4"), min(max(x, mpf("-0.6")), mpf("1.4"))}))
for x0 in [mpf("0.1"), mpf("0.7"), 2]:
    near(-mp.diff(u, x0, 2), f(x0), mpf("1e-8"))

# ---- 反例（H2を外す）：k = ρ_ε - ρ_ε' は δ-δ' に近づく
for eps in [mpf("0.01"), mpf("0.001")]:
    kv = q(lambda v: rho(v) * phi(eps * v) - drho(v) / eps * phi(eps * v), [-1, 0, 1])
    near(kv, phi(0) + phi(0, 1), 3 * eps)
    l1 = q(lambda v: abs(drho(v)) / eps, [-1, 0, 1])
    near(l1, 2 * rho(0) / eps, mpf("1e-10") / eps)

# ---- フーリエ変換の例（試験関数 g = 非対称なガウス関数）
g = lambda x: exp(-(x - mpf("0.7")) ** 2 / 2)
ghat = lambda z: sqrt(2 * pi) * exp(-z * z / 2 - 1j * mpf("0.7") * z)
W = [-inf, -5, 0, 5, inf]
W = mp.linspace(-14, 14, 29)
near(q(lambda x: x * ghat(x), W), -2j * pi * mp.diff(g, 0))           # x^ = 2πiδ'
near(q(lambda x: mp.cos(x) ** 2 * ghat(x), W), pi * g(0) + pi / 2 * (g(2) + g(-2)))
near(q(lambda x: mp.sin(2 * x) * ghat(x), W), -1j * pi * (g(2) - g(-2)))
near(-mp.diff(ghat, 0), q(lambda x: 1j * x * g(x), W))                 # δ'^ = iξ

# ---- ポアソンの和公式、テータ関数
S = lambda F, N=60: mp.fsum(F(n) for n in range(-N, N + 1))
s = mpf("0.3")
for x in [0, mpf("0.27")]:
    lhs = S(lambda n: exp(-(x + n) ** 2 / (2 * s)) / sqrt(2 * pi * s))
    rhs = S(lambda k: exp(-2 * pi ** 2 * s * k * k) * mp.expj(2 * pi * k * x))
    near(lhs, rhs)
theta = lambda t, N: S(lambda n: exp(-pi * n * n * t), N)
for t in [mpf("0.1"), mpf("0.7"), 2]:
    near(theta(t, 80), theta(1 / t, 80) / sqrt(t))
near(theta(mpf("0.1"), 80), sqrt(10), mpf("1e-12"))
assert mp.nstr(sqrt(10), 4) == "3.162"
assert abs(mp.log10(exp(-10 * pi)) + mpf("13.6")) < mpf("0.05")
full = theta(mpf("0.1"), 80)
assert full - theta(mpf("0.1"), 7) < mpf("1e-8") < full - theta(mpf("0.1"), 6)  # |n|<=7 の15項
# 系（周期 L）
L, x = mpf("1.7"), mpf("0.4")
h = lambda y: exp(-(y - mpf("0.2")) ** 2)
hh = lambda z: sqrt(pi) * exp(-z * z / 4 - 1j * mpf("0.2") * z)
near(S(lambda n: h(x + n * L)), S(lambda k: hh(2 * pi * k / L) * mp.expj(2 * pi * k * x / L)) / L)
# 演習B2
for a_ in [mpf("0.5"), 2]:
    val = mp.nsum(lambda n: 1 / (n * n + a_ * a_), [1, inf]) * 2 + 1 / a_ ** 2
    near(val, pi / a_ * mp.coth(pi * a_), mpf("1e-15"))
    near(2 * mp.quadosc(lambda t: mp.cos(t) / (t * t + a_ ** 2), [0, inf], omega=1), pi / a_ * exp(-a_), mpf("1e-12"))
a_ = mpf("1e-3")
near((pi / a_ * mp.coth(pi * a_) - 1 / a_ ** 2) / 2, pi ** 2 / 6, mpf("1e-5"))
# 反例（H3を外す）で使う分割：Σ τ(x+n)=1
tau = lambda x: max(1 - abs(x), 0)
for x in [mpf("0"), mpf("0.31"), mpf("0.99"), mpf("-2.4")]:
    near(S(lambda n: tau(x + n), 6), 1)
# 系(c)：h Σ f(jh)e^{-iξjh} = Σ f^(ξ+2πm/h)（f は上の非対称なガウス関数 h）
for step, xi in [(mpf("0.8"), mpf("0.9")), (mpf("1.7"), mpf("-2.3"))]:
    near(step * S(lambda j: h(j * step) * mp.expj(-xi * j * step)), S(lambda m: hh(xi + 2 * pi * m / step)))
# 演習B1(1)：g' = -1/2 + πΣδ_{2πm}。試験関数の台 [-1.7, 2.3] に入る跳びは 0 だけ
saw = lambda x: (pi - x) / 2 if x > 0 else (-pi - x) / 2
near(-pair(saw, 1), -q(phi, R) / 2 + pi * phi(0), mpf("1e-9"))
# 演習B1(2)：Σ_{|k|<=n} e^{ikx} = 1+2Σcos
x = mpf("1.3")
near(mp.fsum(mp.expj(k * x) for k in range(-9, 10)).real, 1 + 2 * mp.fsum(mp.cos(k * x) for k in range(1, 10)))

# ---- 演習B3：主値
eps = mpf("1e-7")
lhs = -q(lambda t: mp.log(abs(t)) * phi(t, 1), [R[0], -1, 0, 1, R[-1]])
rhs = q(lambda t: (phi(t) - phi(-t)) / t, [eps, 1, mpf("1.7"), mpf("2.3")])
near(lhs, rhs, mpf("1e-6"))
# (2)：x を掛けると定数関数 1（主値に xφ を入れると ∫φ）
xphi = lambda t: t * phi(t)
near(q(lambda t: (xphi(t) - xphi(-t)) / t, [eps, 1, mpf("1.7"), mpf("2.3")]), q(phi, R), mpf("1e-5"))

# ---- 定理（熱作用素の基本解）：試験関数の代わりに急減少のガウス関数 ψ(t,x)
D = mpf("0.7")
psi = lambda t, x: exp(-(t - mpf("0.2")) ** 2 - (x - mpf("0.5")) ** 2)


GH_z, GH_w = np.polynomial.hermite_e.hermegauss(80)  # N(0,1) の積分則
GH_w = GH_w / GH_w.sum()


def inner(t):
    """∫k(t,x){-ψ_t - Dψ_xx}dx を x=sqrt(2Dt) z の置換で計算（ψ_t, ψ_xx は手計算の式）"""
    xs = np.sqrt(2 * float(D) * t) * GH_z
    p = np.exp(-(t - 0.2) ** 2 - (xs - 0.5) ** 2)
    val = 2 * (t - 0.2) * p - float(D) * (4 * (xs - 0.5) ** 2 - 2) * p
    return float(np.dot(GH_w, val))


total = sum(integrate.quad(inner, lo, hi, epsabs=1e-13)[0] for lo, hi in [(0, 1), (1, 9)])
near(total, psi(0, 0), mpf("1e-9"))

# ---- 定理（積の極限）
rf = lambda v: float(CN) * np.exp(-1 / (1 - v * v)) if abs(v) < 1 else 0.0
H1 = lambda v: 0.0 if v <= -1 else integrate.quad(rf, -1, min(v, 1), epsabs=1e-13)[0]
c = {sh: integrate.quad(lambda w: H1(w - sh) * rf(w), -1, 1, epsabs=1e-12)[0] for sh in [-2, -0.5, 0, 0.5, 2]}
near(c[0], mpf("0.5"), mpf("1e-9"))
near(c[-2], 1, mpf("1e-9"))
near(c[2], 0, mpf("1e-9"))
near(c[0.5] + c[-0.5], 1, mpf("1e-9"))
assert c[-2] > c[-0.5] > c[0] > c[0.5] > c[2]
# (b) 非対称な試験関数で ∫H_ε(x−aε)ρ_ε φ → c(a)φ(0)。(c) ε∫ρ_ε²φ → φ(0)∫ρ²
p0 = float(phi(0))
rho2 = integrate.quad(lambda v: rf(v) ** 2, -1, 1, epsabs=1e-13)[0]
for e_ in [1e-2, 1e-3]:
    for sh in c:
        val = integrate.quad(lambda v: H1(v - sh) * rf(v) * float(phi(mpf(e_ * v))), -1, 1, epsabs=1e-10)[0]
        assert abs(val - c[sh] * p0) <= 2 * e_, (sh, e_, val)
    val = integrate.quad(lambda v: rf(v) ** 2 * float(phi(mpf(e_ * v))), -1, 1, epsabs=1e-12)[0]
    assert abs(val - p0 * rho2) <= 2 * e_ and p0 > 0

# ---- 例 e^{x^2} が緩増加でないこと
for n in [5, 10]:
    val = q(lambda x: exp(x * x - mpf(n * n) / 2) * rho(x - n), [n - 1, n, n + 1])
    assert val >= exp(mpf((n - 1) ** 2) - mpf(n * n) / 2)

# ---- 円周上の熱核と表9
mp.mp.dps = 30  # 表9の誤差は 1e-20 の桁まであるので、ここから30桁


def k_(t, x):
    return exp(-x * x / (4 * t)) / sqrt(4 * pi * t)


def p_images(t, x, M):
    return mp.fsum(k_(t, x + 2 * pi * n) for n in range(-M, M + 1))


def p_eigen(t, x, N):
    return (1 + 2 * mp.fsum(exp(-k * k * t) * mp.cos(k * x) for k in range(1, N + 1))) / (2 * pi)


grid = [pi * j / 40 for j in range(41)]  # p_t は偶関数なので [0,π]
rows = []
for t in [mpf("0.1"), mpf("0.5"), pi, mpf(10)]:
    exact = {x: p_images(t, x, 60) for x in grid}
    for x in grid[::8]:
        near(exact[x], p_eigen(t, x, 80), mpf("1e-20"))
    out = []
    for fn, is_img in [(p_images, True), (p_eigen, False)]:
        for M in range(0, 200):
            err = max(abs(fn(t, x, M) - exact[x]) for x in grid)
            if is_img:
                bound = 2 * mp.fsum(exp(-pi ** 2 * (2 * n - 1) ** 2 / (4 * t)) for n in range(M + 1, M + 60)) / sqrt(4 * pi * t)
            else:
                bound = exp(-t * (M + 1) ** 2) / (pi * (1 - exp(-t * (2 * M + 3))))
            assert err <= bound * (1 + mpf("1e-10")) + mpf("1e-25")
            if err <= mpf("1e-6"):
                out += [2 * M + 1, err]
                break
    rows.append((t, out))

# ---- 演習C1
mp.mp.dps = 20
per = [-pi, 0, pi]
for t in [mpf("0.3"), mpf("1.5")]:
    near(q(lambda y: p_images(t, y, 6), per), 1, mpf("1e-12"))  # (1)
# (3) 半群
s_, t_, x_ = mpf("0.4"), mpf("0.9"), mpf("0.8")
near(q(lambda y: p_eigen(s_, x_ - y, 12) * p_eigen(t_, y, 12), per), p_eigen(s_ + t_, x_, 12), mpf("1e-12"))
# (4) L^2 の減り方。φ(x)=x（非対称、m=0）と、等号になる φ=1+cos x+2 sin x
t_ = mpf("0.6")
ck2 = lambda k: mpf(1) / k ** 2  # φ=x の |c_k|^2
lhs = 2 * pi * 2 * mp.fsum(exp(-2 * k * k * t_) * ck2(k) for k in range(1, 30))
assert lhs < exp(-2 * t_) * q(lambda y: y * y, per)
phi4 = lambda y: 1 + mp.cos(y) + 2 * mp.sin(y)
u4 = lambda x: q(lambda y: p_eigen(t_, x - y, 10) * phi4(y), per)
near(u4(mpf("0.7")), 1 + exp(-t_) * (mp.cos(mpf("0.7")) + 2 * mp.sin(mpf("0.7"))), mpf("1e-10"))


def sci(v):
    m, ex = mp.nstr(v, 2, min_fixed=1, max_fixed=0, show_zero_exponent=True).split("e")
    return rf"${m}\times10^{{{int(ex)}}}$"


labels = ["$0.1$", "$0.5$", r"$\pi$", "$10$"]
table = [f"{lab} & {o[0]} & {sci(o[1])} & {o[2]} & {sci(o[3])} \\\\" for lab, (_, o) in zip(labels, rows)]
if len(sys.argv) > 1:
    print("\n".join(table))
else:
    import pathlib

    tex = (pathlib.Path(__file__).resolve().parent.parent / "parts" / "ch09.tex").read_text(encoding="utf-8")
    for line in table:
        assert line in tex, ("表9の行が本文と違う", line)
print("check_ch09: すべての assert を通過")
