"""SV4 第0章「準備：生存時間解析の読者のための確率微分方程式」の検算スクリプト。

本文と解答の式・数値を、本文の式をそのまま写すのとは別の方法（数値積分、
差分法、行列の固有値と指数関数、差分連鎖のドゥーブ変換、記号計算）で確かめる。
図0.3（figs/ch00_hazard.pdf）も作る。乱数は使わない。不一致があれば非0で終了する。定理の証明そのものは検査しない。
"""
import math

import numpy as np
import sympy as sp
from scipy import integrate, sparse
from scipy.linalg import eigh_tridiagonal
from scipy.sparse.linalg import splu
from scipy.stats import norm

PI = math.pi


def check(name, cond):
    assert cond, name
    print("ok", name)


# ---------- 対訳表の反例：状態が人ごとに決まり動かない ----------
def mix_S(t):
    return 0.5 * (math.exp(-t) + math.exp(-2 * t))


for t in (0.0, 0.7, 3.0, 20.0):
    h = 1e-5
    haz = -(math.log(mix_S(t + h)) - math.log(mix_S(t - h))) / (2 * h)
    claimed = (math.exp(-t) + 2 * math.exp(-2 * t)) / (math.exp(-t) + math.exp(-2 * t))
    assert abs(haz - claimed) < 1e-6
check("混合のハザードは 3/2 から 1 へ下がる",
      abs(-(math.log(mix_S(1e-6)) - math.log(mix_S(0))) / 1e-6 - 1.5) < 1e-5
      and abs(-(math.log(mix_S(30.0 + 1e-4)) - math.log(mix_S(30.0))) / 1e-4 - 1) < 1e-6)


# ---------- 0.2 平均余命 ----------
def mean_residual(lam, x):
    """消滅率 lam を常微分方程式で積分して生存確率を作り、残り寿命の平均を積分する。"""
    def rhs(t, y):
        return [-lam(x + t) * y[0], y[0]]

    sol = integrate.solve_ivp(rhs, (0, 20.0), [1.0, 0.0], rtol=1e-11, atol=1e-14)
    return sol.y[1, -1], sol.y[0, -1]


gomp = lambda z: 0.1 * math.exp(0.3 * z)
for x in (0.0, 1.0, 3.0):
    d = 1e-3
    mp, tail = mean_residual(gomp, x + d)
    mm, _ = mean_residual(gomp, x - d)
    m0, tail0 = mean_residual(gomp, x)
    assert abs(tail0) < 1e-12
    assert abs((mp - mm) / (2 * d) - gomp(x) * m0 + 1) < 1e-5, (x, m0)
check("ゴンペルツの平均余命が m' - λm = -1", True)

for x in (0.0, 2.0, 5.0):
    m_num, _ = integrate.quad(lambda t: math.exp(-integrate.quad(lambda s: 2 / (1 + s), x, x + t)[0]),
                              0, np.inf, limit=200)
    assert abs(m_num - (1 + x)) < 1e-6
check("λ=2/(1+x) で m=1+x（有界でない）", True)
partial = [integrate.quad(lambda t: 1 / (1 + t), 0, T, limit=500)[0] for T in (1e2, 1e4, 1e6)]
check("λ=1/(1+x) では平均余命の積分が増え続ける", partial[2] - partial[1] > 4.5 and partial[1] - partial[0] > 4.5)


# ---------- 差分法（クランク・ニコルソン） ----------
def cn(Amat, u0, t_end, nt):
    n = Amat.shape[0]
    dt = t_end / nt
    I = sparse.identity(n, format="csc")
    # はじめは後退オイラーで不連続な初期値をならす
    u = u0.copy()
    be = splu((I - dt / 2 * Amat).tocsc())
    for _ in range(4):
        u = be.solve(u)
    lhs = splu((I - dt / 2 * Amat).tocsc())
    rhs = (I + dt / 2 * Amat).tocsr()
    for _ in range(nt - 2):
        u = lhs.solve(rhs @ u)
    return u


def generator(ys, b, a):
    """内点 ys（等間隔、両側はディリクレ）の上の b d/dy + a/2 d2/dy2。"""
    h = ys[1] - ys[0]
    bb = b(ys) * np.ones_like(ys)
    lo = a / (2 * h * h) - bb / (2 * h)
    up = a / (2 * h * h) + bb / (2 * h)
    return sparse.diags([lo[1:], -a / (h * h) * np.ones_like(ys), up[:-1]], [-1, 0, 1], format="csc")


# ---------- 0.3 鏡像原理、流れ、ドリフトがある場合 ----------
h = 0.005
ys = np.arange(1, int(20 / h)) * h
for drift, x0, t in ((0.0, 2.0, 1.5), (-1.0, 3.0, 2.0)):
    A = generator(ys, lambda y: drift + 0 * y, 1.0)
    S_x = cn(A, np.ones_like(ys), t, 2000)[int(round(x0 / h)) - 1]
    if drift == 0.0:
        check("ドリフトなしの生存関数 1-2Φ(-x/√t)", abs(S_x - (1 - 2 * norm.cdf(-x0 / math.sqrt(t)))) < 2e-3)
    else:
        S2 = S_x
        check("X=3-t+W の S(2)=0.6782（後退方程式の差分解）", abs(S2 - 0.6782) < 2e-3)
        refl = 2 * norm.cdf((t * 1.0 - x0) / math.sqrt(t))
        check("2P(X_2<=0)=0.480 は P(T<=2)=0.322 と違う", round(refl, 3) == 0.480 and abs((1 - S2) - 0.322) < 2e-3)


def f_hit(t, x):
    """前進方程式の差分解の、壁での傾きから流出量を作る（a=1, drift 0）。"""
    A = generator(ys, lambda y: 0 * y, 1.0)
    p0 = np.zeros_like(ys)
    p0[int(round(x / h)) - 1] = 1 / h
    p = cn(A.T.tocsc(), p0, t, 3000)
    return 0.5 * (4 * p[0] - p[1]) / (2 * h)


for t in (1.0, 3.0):
    x = 2.0
    dens = x / math.sqrt(2 * PI * t ** 3) * math.exp(-x * x / (2 * t))
    check(f"壁の傾きの半分が到達密度 t={t}", abs(f_hit(t, x) - dens) < 2e-3 * dens + 1e-5)
T = 4000.0
S_long = 1 - 2 * norm.cdf(-2 / math.sqrt(T))
lam_long = (2 / math.sqrt(2 * PI * T ** 3) * math.exp(-4 / (2 * T))) / S_long
check("長時間で S~x√(2/(πt))、λ~1/(2t)",
      abs(S_long / (2 * math.sqrt(2 / (PI * T))) - 1) < 1e-2 and abs(lam_long * 2 * T - 1) < 1e-2)

# 流れの図：t=2 の部分密度の面積
p2 = lambda y: 0.2820947918 * (math.exp(-(y - 1) ** 2 / 4) - math.exp(6 - (y + 5) ** 2 / 4))
area = integrate.quad(p2, 0, 30)[0]
check("図の部分密度の面積 0.6782、壁で 0", abs(area - 0.6782) < 5e-4 and abs(p2(0)) < 1e-9)

# ---------- 0.4 ディンキン ----------
n = 999
xs = np.linspace(0, 10, n + 2)[1:-1]
u = sparse.linalg.spsolve(generator(xs, lambda y: 0 * y, 4.0), -np.ones(n))
u3 = np.interp(3.0, xs, u)
check("(0,10)、σ=2 の平均脱出時間 5.25、最大 6.25（x=5）",
      abs(u3 - 5.25) < 1e-6 and abs(u.max() - 6.25) < 1e-6 and abs(xs[u.argmax()] - 5) < 1e-9)

# f が C_c^2 なら τ_1 でも両辺が一致する（占有密度 2(1-max(y,0))）
y = sp.symbols("y")
bump = (1 - (y - 1) ** 2 / 4) ** 3  # 台は [-1,3]、端で2階導関数まで 0
f_num = sp.lambdify(y, bump)
f2 = sp.lambdify(y, sp.diff(bump, y, 2))
rhs = integrate.quad(lambda z: 0.5 * f2(z) * 2 * (1 - max(z, 0.0)), -1, 1, points=[0])[0]
check("台がコンパクトな f では E f(W_τ1)-f(0) が右辺に一致", abs((f_num(1) - f_num(0)) - rhs) < 1e-10)
Es = [integrate.quad(lambda t: 2 * norm.cdf(1 / math.sqrt(t)) - 1, 0, T, limit=500)[0] for T in (1e2, 1e4)]
check("E(τ_1∧T) は √T の程度で増える", 9 < Es[1] / Es[0] < 12)


# ---------- 0.5 端点の分類（打ち切った積分の増え方） ----------
def sigma_n(c, eps):
    """dX=c dt+2√X dW。s' と速度密度を係数から数値で作り、[eps,1] の Σ, N を返す。"""
    def sprime(x):
        return math.exp(-integrate.quad(lambda z: 2 * c / (4 * z), 1.0, x)[0])

    def rhs(l, v):
        x = math.exp(l)
        sp_ = sprime(x)
        dm = 2 / (4 * x * sp_)
        # v = [M((x,1)), S((x,1)), Σ, N]
        return [-dm * x, -sp_ * x, -v[0] * sp_ * x, -v[1] * dm * x]

    sol = integrate.solve_ivp(rhs, (0.0, math.log(eps)), [0, 0, 0, 0], rtol=1e-8, atol=1e-10)
    return sol.y[2, -1], sol.y[3, -1]


for c, fin_S, fin_N in ((0, True, False), (1, True, True), (3, False, True)):
    v = [sigma_n(c, e) for e in (1e-4, 1e-6, 1e-8)]
    for idx, fin in ((0, fin_S), (1, fin_N)):
        d1, d2 = v[1][idx] - v[0][idx], v[2][idx] - v[1][idx]
        conv = d2 < 0.5 * d1 and d2 < 0.05
        assert conv == fin, (c, idx, [w[idx] for w in v])
check("端 0 の分類：c=0 流出、c=1 正則、c=3 入口", True)

# ---------- 0.5 区間 (0,π) ----------
N = 3000
hh = PI / (N + 1)
grid = np.arange(1, N + 1) * hh
w, V = eigh_tridiagonal(np.full(N, 1 / hh ** 2), np.full(N - 1, -0.5 / hh ** 2), select="i", select_range=(0, 59))
check("-L の固有値は n^2/2", np.allclose(w[:5], np.arange(1, 6) ** 2 / 2, rtol=1e-4))
coef = V.T @ np.ones(N)


def fd_surv(t, i):
    e = np.exp(-w * t)
    return float(V[i] @ (coef * e)), float(V[i] @ (coef * w * e))


def series(t, x, nmax=201):
    ns = np.arange(1, nmax + 1, 2)
    e = np.exp(-ns ** 2 * t / 2)
    S = np.sum(4 / (ns * PI) * np.sin(ns * x) * e)
    mS = np.sum(4 / (ns * PI) * np.sin(ns * x) * e * ns ** 2 / 2)
    return S, mS


for frac in (2, 6):
    i = int(round((N + 1) / frac)) - 1
    x = grid[i]
    for t in (0.3, 1.0, 2.0):
        S_fd, mS_fd = fd_surv(t, i)
        S_s, mS_s = series(t, x)
        assert abs(S_fd - S_s) < 2e-3 and abs(mS_fd / S_fd - mS_s / S_s) < 2e-3, (frac, t, S_fd, S_s)
check("固有値の差分解と級数の生存関数・ハザードが一致", True)

# 流れの式：両端の傾きの和の半分が -S'
for x in (PI / 2, PI / 6):
    t = 0.7
    ns = np.arange(1, 100)
    dens = lambda yy: float(np.sum(2 / PI * np.sin(ns * x) * np.sin(ns * yy) * np.exp(-ns ** 2 * t / 2)))
    d = 1e-5
    flux = 0.5 * ((dens(d) - dens(0)) / d - (dens(PI) - dens(PI - d)) / d)
    assert abs(flux - series(t, x)[1]) < 1e-6
check("両端への流れの和が -∂S/∂t", True)

# 展開の剰余：O(e^{-8t})
for x in (PI / 2, PI / 6, PI / 3, 1.0):
    ratios = []
    for t in (1.0, 1.5, 2.0):
        S, mS = series(t, x)
        # 大きな打ち消しを避けて、分子を直接足す
        ns = np.arange(3, 100, 2)
        num = np.sum(4 / (ns * PI) * np.sin(ns * x) * (ns ** 2 - 1) / 2 * np.exp(-ns ** 2 * t / 2))
        rem = num / S - 4 / 3 * math.sin(3 * x) / math.sin(x) * math.exp(-4 * t)
        ratios.append(abs(rem) * math.exp(8 * t))
    assert max(ratios) < 10, (x, ratios)
check("λ-1/2 = (4/3)(sin3x/sin x)e^{-4t}+O(e^{-8t})", True)

tt = np.linspace(0.1, 3, 600)
hz = {x: np.array([series(t, x)[1] / series(t, x)[0] for t in tt]) for x in (PI / 2, PI / 6)}
check("x=π/2 は下から、x=π/6 は 1/2 を超える山をもつ",
      hz[PI / 2].max() < 0.5 and hz[PI / 6].max() > 0.6 and hz[PI / 6][-1] > 0.5
      and abs(math.sin(3 * PI / 6) / math.sin(PI / 6) - 2) < 1e-12)
S0, mS0 = series(0.02, PI / 2, 401)
check("出発直後のハザードは 0 に近い", mS0 / S0 < 1e-6)
# ---------- 演習 ----------
# A3：境界条件で ∫(f L*p - p L f)=0 になる。p'(1)=0 に置き換えると（b≠0）残る
b, s2 = sp.Rational(3, 2), 2
f = y * (2 - y)  # f(0)=0, f'(1)=0
Lf = b * sp.diff(f, y) + sp.Rational(s2, 2) * sp.diff(f, y, 2)
def pairing(p):
    Lsp = -b * sp.diff(p, y) + sp.Rational(s2, 2) * sp.diff(p, y, 2)
    return sp.integrate(sp.expand(f * Lsp - p * Lf), (y, 0, 1))
c_ = sp.symbols("c")
trial = y + c_ * y ** 2
cJ = sp.solve((b * trial - sp.Rational(s2, 2) * sp.diff(trial, y)).subs(y, 1), c_)[0]
cN = sp.solve(sp.diff(trial, y).subs(y, 1), c_)[0]
check("J(1)=0 なら双対、∂p(1)=0 では双対でない",
      pairing(trial.subs(c_, cJ)) == 0 and pairing(trial.subs(c_, cN)) != 0)

# B1：定数の消滅は、ドリフトによらず e^{-ct}
xs_ = np.linspace(-15, 15, 1501)
A = generator(xs_, lambda z: np.sin(z), 1.0).tolil()
A[0, 0] += A[1, 0]
A[-1, -1] += A[-2, -1]  # 端は反射（行の和を 0 にする）
A = A.tocsc()
A = A - sparse.diags(np.asarray(A.sum(axis=1)).ravel()) - 0.4 * sparse.identity(A.shape[0])
u = cn(A.tocsc(), np.ones(len(xs_)), 2.0, 2000)
check("後退方程式の解は e^{-ct}", np.max(np.abs(u - math.exp(-0.8))) < 1e-5)

# B2
for drift, exact in ((lambda z: 1 / z, 2 / 3), (lambda z: 0 * z, 1 / 3)):
    zs = np.linspace(1, 4, 3001)[1:-1]
    A = generator(zs, drift, 1.0)
    rhs = np.zeros(len(zs))
    hz_ = zs[1] - zs[0]
    rhs[-1] = -(1 / (2 * hz_ ** 2) + drift(zs[-1:])[0] / (2 * hz_))
    p = sparse.linalg.spsolve(A, rhs)
    assert abs(np.interp(2.0, zs, p) - exact) < 1e-6
check("先に4に着く確率 2/3（ドリフトなしは 1/3）", True)

# B3：差分連鎖のドゥーブ変換の平均の動きが ∂log S。極限は cot
for t_left in (0.5, 3.0):
    hv = V @ (coef * np.exp(-w * t_left)) if t_left >= 0.5 else None
    for frac in (6, 3, 2):
        i = int(round((N + 1) / frac)) - 1
        x = grid[i]
        drift = 0.5 / hh ** 2 * (hv[i + 1] - hv[i - 1]) / hv[i] * hh
        d = 1e-5
        exact = (series(t_left, x + d)[0] - series(t_left, x - d)[0]) / (2 * d) / series(t_left, x)[0]
        assert abs(drift - exact) < 3e-3, (t_left, frac, drift, exact)
        if t_left == 3.0:
            assert abs(exact - 1 / math.tan(x)) < 1e-4
check("条件つきのドリフト ∂log S、極限 cot y", True)

# ---------- 0.6 尤度比 ----------
x0, mu, t = 2.0, 0.8, 1.7
for yy in (0.3, 1.0, 2.5):
    r = norm.pdf(yy, x0 - mu * t, math.sqrt(t)) / norm.pdf(yy, x0, math.sqrt(t))
    assert abs(r - math.exp(-mu * (yy - x0) - mu ** 2 * t / 2)) < 1e-10
h = 0.005
ys = np.arange(1, int(20 / h)) * h


def hit_density(drift):
    A = generator(ys, lambda z: drift + 0 * z, 1.0)
    d = 0.01
    i = int(round(x0 / h)) - 1
    return -(cn(A, np.ones_like(ys), t + d, 3000)[i] - cn(A, np.ones_like(ys), t - d, 3000)[i]) / (2 * d)


ratio = hit_density(-mu) / hit_density(0.0)
check("到達密度の比が exp(μx/σ²-μ²t/(2σ²))", abs(ratio / math.exp(mu * x0 - mu ** 2 * t / 2) - 1) < 3e-3)
# ---------- 追加した例 ----------
# 平均余命：状態が 1 か 2 で動かない人の集団
for t0 in (0.0, 1.0, 5.0):
    mrl = integrate.quad(mix_S, t0, np.inf)[0] / mix_S(t0)
    claimed = (math.exp(-t0) + 0.5 * math.exp(-2 * t0)) / (math.exp(-t0) + math.exp(-2 * t0))
    assert abs(mrl - claimed) < 1e-8
check("平均余命は 3/4 から 1 へ増える", abs(integrate.quad(mix_S, 0, np.inf)[0] - 0.75) < 1e-10)

# ドリフトのある到達時刻の平均 x/μ（生存関数の差分解を時間で積分する）
h_ = 0.01
ys_ = np.arange(1, int(25 / h_)) * h_
A = generator(ys_, lambda z: -1.0 + 0 * z, 1.0)
dt = 0.005
I_ = sparse.identity(A.shape[0], format="csc")
lhs = splu((I_ - dt / 2 * A).tocsc())
rhs_ = (I_ + dt / 2 * A).tocsr()
u = np.ones_like(ys_)
i2 = int(round(2.0 / h_)) - 1
vals = [1.0]
for _ in range(8000):
    u = lhs.solve(rhs_ @ u)
    vals.append(u[i2])
check("X=2-t+W の平均到達時刻は 2", abs(integrate.trapezoid(vals, dx=dt) - 2.0) < 1e-2)

# 部分積分の恒等式（記号計算、b と a が場所による場合）
b_, a_ = y ** 2 - 1, 1 + y ** 2
pp, ff = 1 + y + y ** 3, 2 - y + 3 * y ** 2
J_ = b_ * pp - sp.diff(a_ * pp, y) / 2
lhs_ = sp.integrate(sp.expand(pp * (b_ * sp.diff(ff, y) + a_ * sp.diff(ff, y, 2) / 2) + ff * sp.diff(J_, y)), (y, 0, 2))
bd = ff * J_ + a_ * pp * sp.diff(ff, y) / 2
check("部分積分の端の項", sp.simplify(lhs_ - (bd.subs(y, 2) - bd.subs(y, 0))) == 0)

# 二次の消滅率：u が方程式をみたし、x=0 のハザードが (g/2)tanh(gt)
tv, g = sp.symbols("t g", positive=True)
U = sp.exp(-g / 2 * y ** 2 * sp.tanh(g * tv)) / sp.sqrt(sp.cosh(g * tv))
res = (sp.diff(U, tv) - sp.diff(U, y, 2) / 2 + g ** 2 * y ** 2 / 2 * U) / U
check("ファインマン・カッツの例の方程式と初期値",
      sp.simplify(res.rewrite(sp.exp)) == 0 and sp.simplify(U.subs(tv, 0)) == 1
      and sp.simplify((-sp.diff(U, tv) / U).subs(y, 0) - g / 2 * sp.tanh(g * tv)) == 0)


# 到達時刻からのドリフトの最尤推定：密度の対数を数値的に最大化する
Ts = np.array([0.7, 1.9, 2.4, 5.0])
x_, s_ = 3.0, 1.5
nll = lambda m: -np.sum(np.log(x_ / (s_ * np.sqrt(2 * PI * Ts ** 3))) - (x_ - m * Ts) ** 2 / (2 * s_ ** 2 * Ts))
from scipy.optimize import minimize_scalar
check("μ の最尤推定値 n x/ΣT", abs(minimize_scalar(nll).x - len(Ts) * x_ / Ts.sum()) < 1e-6)


# ---------- 図0.3 ----------
def make_figure():
    import pathlib
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": ["Yu Gothic", "MS Gothic"], "pdf.fonttype": 42,
                         "mathtext.fontset": "cm", "font.size": 9})
    ts = np.linspace(0.005, 3, 900)
    fig, ax = plt.subplots(figsize=(5.4, 1.9))
    for x, style, color, label in ((PI / 2, "-", "#1F4E79", r"出発点 $x=\pi/2$"),
                                   (PI / 6, "--", "#B35C00", r"出発点 $x=\pi/6$")):
        vals_ = [series(t, x, 401) for t in ts]
        hz_x = [mS / S for S, mS in vals_]
        assert hz_x[0] < 1e-3
        ax.plot(ts, hz_x, style, color=color, label=label)
    assert max(mS / S for S, mS in (series(t, PI / 6, 401) for t in ts)) < 2.0
    ax.axhline(0.5, color="#555555", ls=":", label="極限 1/2")
    ax.set_xlim(0, 3)
    ax.set_ylim(0, 2)
    ax.set_xlabel("時刻 $t$")
    ax.set_ylabel("ハザード")
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout(pad=0.3)
    out = pathlib.Path(__file__).resolve().parent.parent / "figs" / "ch00_hazard.pdf"
    fig.savefig(out, metadata={"CreationDate": None})
    print("wrote", out.name)


make_figure()
print("すべて合格")
