"""第10章「ラプラス変換」の本文と解答に出る式・数値・反例を assert で確かめる。

使い方: python verify/check_ch10.py          （不一致があれば非0で終了）
        python verify/check_ch10.py figure   （検算に加えて figs/ch10_numeric.pdf を作る）

乱数は使わない（雑音の実験は sim_ch10.py）。有限個の点で調べるだけなので、証明の代わりにはならない。
"""
import pathlib
import sys

import mpmath as mp
import numpy as np
import sympy as sp
from scipy import linalg

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from sim_ch10 import nodes  # noqa: E402

mp.mp.dps = 30
mpf, mpc, exp, sin, cos, sqrt, pi, inf, quad = (mp.mpf, mp.mpc, mp.exp, mp.sin, mp.cos,
                                               mp.sqrt, mp.pi, mp.inf, mp.quad)


def near(a, b, tol=1e-12):
    assert abs(a - b) <= tol, (a, b, tol)


def lt(f, s, pts=(0, 1, 5, 20, inf)):
    return quad(lambda t: exp(-s * t) * f(t), list(pts))


# 1節の初期値問題
for s in (mpf("0.7"), mpf(3)):
    near(lt(lambda t: mpf(1) / 2 + mpf(5) / 2 * exp(-2 * t), s), (3 * s + 1) / (s * (s + 2)), 1e-12)

# 基本の公式
s = mpf("2.5")
near(lt(lambda t: t**3 * exp(-t), s), 6 / (s + 1) ** 4)
near(lt(lambda t: cos(2 * t), s), s / (s * s + 4), 1e-10)
near(lt(lambda t: sin(2 * t), s), 2 / (s * s + 4), 1e-10)

# 導関数（複素数の s）と反例
s = mpc("1.3", "0.8")
near(lt(lambda t: -exp(-t) * sin(t) + exp(-t) * cos(t), s),
     s * lt(lambda t: exp(-t) * sin(t), s) - 0, 1e-10)
s = mpf("0.9")
near(lt(lambda t: 1 if t >= 1 else 0, s, (1, 5, 20, inf)) * s - 0, exp(-s))

# 畳み込み
near(lt(lambda t: quad(lambda u: (t - u) * exp(-u), [0, t]), mpf(2)), mpf(1) / 4 * mpf(1) / 3, 1e-12)

# 例題10.1 初期値問題
t, sv = sp.symbols("t s", positive=True)
y = sp.Rational(1, 2) - sp.exp(-t) + sp.exp(-2 * t) / 2
assert sp.simplify(y.diff(t, 2) + 3 * y.diff(t) + 2 * y - 1) == 0
assert y.subs(t, 0) == 0 and y.diff(t).subs(t, 0) == 0

# 例題10.2 留数
f = 1 - (1 + t) * sp.exp(-t)
assert sp.simplify(sp.laplace_transform(f, t, sv, noconds=True) - 1 / (sv * (sv + 1) ** 2)) == 0
z = sp.symbols("z")
assert sp.simplify(sp.residue(sp.exp(z * 3) / (z * (z + 1) ** 2), z, -1) + 4 * sp.exp(-3)) == 0

# 反転（対称な打ち切り）：跳びのある点 t=0 と連続点
for tt, val in ((0.0, 0.5), (1.0, np.exp(-1))):
    c, R = 0.5, 4000.0
    xi = np.linspace(-R, R, 3_200_001)
    g = np.exp((c + 1j * xi) * tt) / (c + 1j * xi + 1)
    near(np.trapz(g, xi).real / (2 * np.pi), val, 2e-3)
# 反例 cex:10-left
for xv in (mpf(0), mpf("1.7")):
    near(quad(lambda u: -u * exp(u) * exp(-1j * xv * u), [-inf, -20, -5, 0]), 1 / (1j * xv - 1) ** 2, 1e-12)

# 初期値定理の反例 sin(log t)
for s in (mpf(3), mpf(50)):
    lhs = quad(lambda x: exp(-mp.e**x) * sin(x - mp.log(s)) * mp.e**x, [-60, -20, 0, 2, 5])
    near(lhs, mp.im(mp.gamma(1 + 1j) * mpc(s) ** (-1j)), 1e-10)

# 最終値の例
assert sp.simplify((1 - sp.cos(2 * t)).diff(t, 2) + 4 * (1 - sp.cos(2 * t)) - 4) == 0
y = sp.inverse_laplace_transform(5 / (sv * (sv**2 + 2 * sv + 5)), sv, t)
near(float(y.subs(t, 40)), 1.0, 1e-12)


# cex:10-sinexp：F(s)=int_1^inf u^{-s-1} sin u du と漸化式
def Fs(s):
    # u = 1 + i v の線に積分路を回して計算する（sin u = Im e^{iu}）
    a = quad(lambda v: (1 + 1j * v) ** (-s - 1) * exp(1j * (1 + 1j * v)) * 1j, [0, 10, 40, 120])
    b = quad(lambda v: (1 - 1j * v) ** (-s - 1) * exp(-1j * (1 - 1j * v)) * (-1j), [0, 10, 40, 120])
    return (a - b) / (2j)


near(Fs(mpf(0)), pi / 2 - mp.si(1), 1e-12)
for s in (mpf("-0.5"), mpf("0.4"), mpc("0.2", "1.5")):
    near(Fs(s), cos(1) + (s + 1) * sin(1) - (s + 1) * (s + 2) * Fs(s + 2), 1e-10)

# タウバー型の反例
for s in (mpf("0.2"), mpf("0.05")):
    om = quad(lambda u: exp(-s * u) * (2 + u * cos(u)), mp.linspace(0, 80 / s, int(80 / s / 3) + 2))
    near(om, 2 / s + (s * s - 1) / (s * s + 1) ** 2, 1e-8)
    near(lt(lambda u: 1 + sin(u), s, mp.linspace(0, 80 / s, int(80 / s / 3) + 2)), 1 / s + 1 / (s * s + 1), 1e-8)
u = sp.symbols("u")
assert sp.simplify(sp.integrate(2 + u * sp.cos(u), (u, 0, t)) - (2 * t + t * sp.sin(t) + sp.cos(t) - 1)) == 0
assert min(x * (2 + np.sin(x)) + np.cos(x) - 1 for x in np.linspace(0, 100, 20001)) >= 0

# 例題10.4 再生方程式（形状2、率 lam）
lam = 1.7
m = lambda x: lam * x / 2 - 0.25 + 0.25 * np.exp(-2 * lam * x)
for x in (0.3, 1.0, 4.0):
    direct = 0.0
    from scipy.stats import gamma as G

    direct = sum(G.cdf(x, 2 * n, scale=1 / lam) for n in range(1, 80))
    near(direct, m(x), 1e-10)

# 初到達時刻
a = mpf("1.4")
p = lambda x: a / sqrt(2 * pi * x**3) * exp(-a * a / (2 * x)) if x > 0 else mpf(0)
for s in (mpf("0.5"), mpf(1), mpf(2)):
    near(lt(p, s, (0, mpf("0.5"), 2, 10, 50, inf)), exp(-a * sqrt(2 * s)), 1e-10)
near(lt(lambda x: x * p(x), mpf(1), (0, mpf("0.5"), 2, 10, 50, inf)), a / sqrt(2) * exp(-a * sqrt(2)), 1e-10)
big = mpf("1e8")
near((2 * mp.ncdf(a / sqrt(big)) - 1) / (a * sqrt(2 / (pi * big))), 1, 1e-6)

# 数値逆変換の表（本文 tab:10-num）
truth = np.exp(-1.0)


def stats(M):
    s, w, r = nodes(1.0, M)
    F = 1 / (s + 1) ** 2
    e = (r / M) * np.sum((w * F).real) - truth
    A = (r / M) * np.sum(np.abs(w))
    B = (r / M) * np.sqrt(np.sum(np.abs(w) ** 2))
    assert A >= np.exp(2 * M / 5) / 5 * (1 - 1e-12)
    return abs(e), B


table = {4: (4.4e-4, 4.4e-4, 4.8e-4), 8: (9.1e-8, 1.5e-7, 1.2e-3),
         16: (1.1e-12, 3.4e-6, 3.4e-2), 24: (4.4e-14, 9.3e-5, 9.3e-1)}
for M, (e0, e8, e4) in table.items():
    e, B = stats(M)
    # 1e-12 以下の誤差は丸めで決まるので桁だけを見る
    if M <= 16:
        near(e / e0, 1, 0.06)
    else:
        assert 1e-14 < e < 2e-13, e
    near(np.hypot(e, 1e-8 * B) / e8, 1, 0.05)
    near(np.hypot(e, 1e-4 * B) / e4, 1, 0.05)
assert stats(20)[0] < 3e-14
near(stats(40)[0] / 1.0e-11, 1, 0.5)

# 不安定性
for n in (10, 1000):
    assert max(n**1.5 / (s**2 + n**2) for s in (0.1, 1.0, 10.0)) <= n**-0.5

# 演習A
near(lt(lambda x: x * x * exp(-x), mpf("0.5")), 2 / mpf("1.5") ** 3)
near(lt(lambda x: exp(2 * x) * cos(3 * x), mpf(4), (0, 2, 5, 10, 20, inf)), mpf(2) / 13, 1e-10)
y = sp.exp(-t) - sp.exp(-2 * t)
assert sp.simplify(y.diff(t) + 2 * y - sp.exp(-t)) == 0 and y.subs(t, 0) == 0

# 演習B1
y = t + t**3 / 6
assert sp.simplify(t + sp.integrate(sp.sin(t - u) * y.subs(t, u), (u, 0, t)) - y) == 0

# 演習B2（q=0.3, lambda=2）の部分和
q, lam, s = 0.3, 2.0, 0.7
near(sum(q * (1 - q) ** (n - 1) * (lam / (lam + s)) ** n for n in range(1, 400)), q * lam / (s + q * lam), 1e-12)

# 演習B3
tri = lambda x: x if 0 <= x <= 1 else (2 - x if 1 < x <= 2 else 0)
for s in (mpf("0.3"), mpf(2)):
    near(lt(tri, s, (0, 1, 2)), (1 - exp(-s)) ** 2 / s**2)

# 演習C1(3)：2状態の行列指数と比べる
al, be = 0.7, 1.9
Q = np.array([[-be, be], [al, -al]])
for x in (0.0, 0.4, 3.0):
    near(linalg.expm(Q * x)[0, 0], al / (al + be) + be / (al + be) * np.exp(-(al + be) * x), 1e-12)

# 演習D1：V の方程式を記号計算で確かめる
x, a_, b_, sg = sp.symbols("x a b sigma")
V = sp.Function("V")(x)
V1 = (x * V.diff(x) + sg * V - 1) / x
second = x * V1.diff(x) - (a_ * (V - V1) - (b_ + sg) * V1 + x * V1)
ode = (x**2 * V.diff(x, 2) + x * (a_ + b_ + 2 * sg - x) * V.diff(x)
       + (sg * (a_ + b_ + sg - 1) - (a_ + sg) * x) * V - (a_ + b_ + sg - 1 - x))
assert sp.simplify(sp.expand(sp.simplify(second * x - ode))) == 0
# 右辺0の解は x^{-sigma} 1F1(a; a+b; x)
av, bv, sv_ = mpf("0.8"), mpf("1.3"), mpf("0.6")
W = lambda y: y ** (-sv_) * mp.hyp1f1(av, av + bv, y)
for y0 in (mpf("0.7"), mpf(2)):
    res = (y0**2 * mp.diff(W, y0, 2) + y0 * (av + bv + 2 * sv_ - y0) * mp.diff(W, y0)
           + (sv_ * (av + bv + sv_ - 1) - (av + sv_) * y0) * W(y0))
    near(res, 0, 1e-15)

# 演習D1：打ち切った連鎖で V の方程式（z=0.6）を確かめる
kon, koff, k, d, s, zz, N = 0.8, 1.3, 3.0, 1.0, 0.9, 0.6, 40
A = np.zeros((2 * N, 2 * N))
for g in (0, 1):
    for n in range(N):
        i = g * N + n
        sw = kon if g == 0 else koff
        A[i, (1 - g) * N + n] += sw
        A[i, i] -= sw
        if g == 1 and n + 1 < N:
            A[i, i + 1] += k
            A[i, i] -= k
        if n > 0:
            A[i, i - 1] += n * d
            A[i, i] -= n * d
p0 = np.zeros(2 * N)
p0[0] = 1
ph = linalg.solve(s * np.eye(2 * N) - A.T, p0)
tot = ph[:N] + ph[N:]
n = np.arange(N)
uu, sg_, aa, bb = k / d * (zz - 1), s / d, kon / d, koff / d
v0 = d * np.sum(tot * zz**n)
v1 = d * np.sum(tot[1:] * n[1:] * zz ** (n[1:] - 1)) / (k / d)
v2 = d * np.sum(tot[2:] * n[2:] * (n[2:] - 1) * zz ** (n[2:] - 2)) / (k / d) ** 2
near(uu**2 * v2 + uu * (aa + bb + 2 * sg_ - uu) * v1 + (sg_ * (aa + bb + sg_ - 1) - (aa + sg_) * uu) * v0,
     aa + bb + sg_ - 1 - uu, 1e-9)

# 演習D1：V の 2F2 表示を、打ち切った連鎖の解と比べる（3番目は a+b+sigma=1）
for kon, koff, k, s in ((0.8, 1.3, 3.0, 0.9), (2.0, 0.5, 6.0, 0.2), (0.2, 0.3, 2.0, 0.5)):
    N = 60
    A = np.zeros((2 * N, 2 * N))
    for g in (0, 1):
        for j in range(N):
            i = g * N + j
            sw = kon if g == 0 else koff
            A[i, (1 - g) * N + j] += sw
            A[i, i] -= sw
            if g == 1 and j + 1 < N:
                A[i, i + 1] += k
                A[i, i] -= k
            if j > 0:
                A[i, i - 1] += j
                A[i, i] -= j
    p0 = np.zeros(2 * N)
    p0[0] = 1
    ph = linalg.solve(s * np.eye(2 * N) - A.T, p0)
    tot = ph[:N] + ph[N:]
    for zz in (0.0, 0.4, 0.9):
        uu = k * (zz - 1)
        V = 1 / s + kon * uu / (s * (1 + s) * (s + kon + koff)) * float(
            mp.hyp2f2(1, kon + s + 1, s + 2, s + kon + koff + 1, uu))
        near(V, np.sum(tot * zz ** np.arange(N)), 1e-10)

# 一意性の節の反例と、命題 meidai:10-noise の等号
assert sp.factor(1 / (sv + 1) - sp.Rational(3, 2) / (sv + 2) - (1 - sv) / (2 * (sv + 1) * (sv + 2))) == 0
s_, w_, r_ = nodes(1.0, 12)
d_ = 1e-3 * np.conj(w_) / np.abs(w_)
near((r_ / 12) * np.sum((w_ * d_).real), 1e-3 * (r_ / 12) * np.sum(np.abs(w_)), 1e-12)

print("check_ch10: all OK")

if len(sys.argv) > 1 and sys.argv[1] == "figure":
    import matplotlib

    matplotlib.use("pdf")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "Yu Gothic", "font.size": 9, "pdf.fonttype": 42})
    Ms = np.arange(4, 33, 2)
    e, B = np.array([stats(int(M)) for M in Ms]).T
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    for eta, style, label in ((0.0, "o-", "雑音なし（倍精度）"), (1e-8, "s--", r"$\eta=10^{-8}$"),
                              (1e-4, "^:", r"$\eta=10^{-4}$")):
        ax.semilogy(Ms, np.hypot(e, eta * B), style, label=label, ms=4)
    ax.set_xlabel("節点の数 $M$")
    ax.set_ylabel("誤差（平均2乗誤差の平方根）")
    ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1.01, 0.5))
    ax.grid(alpha=0.3)
    fig.tight_layout()
    out = pathlib.Path(__file__).resolve().parent.parent / "figs" / "ch10_numeric.pdf"
    fig.savefig(out)
    print("wrote", out.name)
