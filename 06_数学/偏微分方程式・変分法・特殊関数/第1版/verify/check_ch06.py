"""第6章「固有関数展開とグリーン関数」の本文と解答に出る数値・恒等式・反例を assert で確かめる。

使い方: python verify/check_ch06.py          （不一致があれば AssertionError で非0終了）
        python verify/check_ch06.py figure   （検算に加えて、図 figs/ch06_well.pdf を作り直す）

乱数は使わない。恒等式は sympy、積分は scipy と mpmath、固有値は差分行列（対称三重対角）で求める。
有限個の点・有限個の条件で調べるだけなので、一般の主張や極限の証明の代わりにはならない。

数値実験（決定論的。U=x^4/4-x^2/2、dX=-U'dt+sqrt(2D)dW、[-2.5,2.5]、両端は反射壁）
  比べる理論：命題6.14 の 1/T_0(-R) <= lambda_1、命題6.13 の lambda_1 <= 試験関数のレイリー商、命題6.15 の lambda_1/K -> 1、
              K=(sqrt2/pi)exp(-1/(4D))。
  離散化：小区間の中点で値をとる対称三重対角行列。期待する次数は2。h=0.02,0.01,0.005 の lambda_1 の両対数の傾きが 2±0.005 なら合格。
          h=0.01 と 0.005 からの外挿値を使い、h=0.02 と 0.01 からの外挿値との相対差が 1e-5 未満、h=0.005 の値との相対差が 2e-4 未満であること。
  箱の影響：表6.2 のどの D でも、R=2.5 と R=3 の lambda_1 の相対差が 1e-5 未満であること。
  非対称な井戸：U+g x。lambda_1 を、相手の井戸の底までの平均時間の逆数（2つの率）の和、大きいほう、平均と比べる。
              命題6.14 の下限を、頂上の左の点 z でとると、浅いほうから出る率に近づくことも確かめる。
"""
import math
import pathlib
import platform
import sys

import mpmath as mp
import numpy as np
import scipy
import sympy as sp
from scipy.integrate import cumulative_simpson, quad, trapezoid
from scipy.linalg import eigh_tridiagonal
from scipy.optimize import brentq

HERE = pathlib.Path(__file__).resolve().parent
x, y, s = sp.symbols("x y s", real=True)
H = sp.Rational(1, 2)


def near(a, b, tol=1e-9):
    assert abs(a - b) <= tol, (a, b, tol)


def rd(a, st):
    """a を文字列 st と同じ桁に丸めると st になること。"""
    k = len(st.split(".")[1]) if "." in st else 0
    assert abs(a - float(st)) <= 0.5 * 10.0 ** -k * (1 + 1e-9), (a, st)


def zero(e):
    assert sp.simplify(e) == 0, sp.simplify(e)


# ---------- 6.1〜6.3節 ----------
def green():
    # -u''、両端0：2つの枝、跳び、解
    lo, hi = x * (1 - y), y * (1 - x)            # x<y, x>y
    zero((lo - hi).subs(x, y)); zero(sp.diff(hi, x) - sp.diff(lo, x) + 1)
    u = sp.integrate(hi, (y, 0, x)) + sp.integrate(lo, (y, x, 1))
    zero(u - x * (1 - x) / 2)
    # 一般の構成を、定数でない係数 P=1+x、w=2-x、Q=x、ロビン条件で数値的に確かめる
    P, w, Q = lambda t: 1 + t, lambda t: 2 - t, lambda t: t
    from scipy.integrate import solve_ivp
    rhs = lambda t, v: [v[1] / P(t), Q(t) * v[0]]
    a0, a1, b0, b1 = 1.0, -0.5, 1.0, 2.0
    sl = solve_ivp(rhs, (0, 1), [a1, -a0], rtol=1e-11, atol=1e-12, dense_output=True).sol
    sr = solve_ivp(rhs, (1, 0), [b1, -b0], rtol=1e-11, atol=1e-12, dense_output=True).sol
    cs = [-(sl(t)[0] * sr(t)[1] - sl(t)[1] * sr(t)[0]) for t in (0.0, 0.3, 0.8, 1.0)]
    assert max(cs) - min(cs) < 1e-8 and abs(cs[0]) > 0.1
    c = cs[0]
    G = lambda a, b: sl(min(a, b))[0] * sr(max(a, b))[0] * w(b) / c
    near(w(0.2) * G(0.2, 0.7), w(0.7) * G(0.7, 0.2), 1e-9)
    assert abs(G(0.2, 0.7) - G(0.7, 0.2)) > 1e-3
    f = lambda t: math.cos(3 * t)
    U = lambda t: quad(lambda b: G(t, b) * f(b), 0, t, epsabs=1e-11)[0] + quad(lambda b: G(t, b) * f(b), t, 1, epsabs=1e-11)[0]
    h = 1e-3
    for t in (0.35, 0.6):
        PuP = (P(t + h / 2) * (U(t + h) - U(t)) - P(t - h / 2) * (U(t) - U(t - h))) / h**2
        near(-(PuP - Q(t) * U(t)) / w(t), f(t), 1e-4)
    dU0 = (-3 * U(0) + 4 * U(h) - U(2 * h)) / (2 * h)
    near(a0 * U(0) + a1 * P(0) * dU0, 0, 1e-5)
    # 反例6.3：-(x u')'=1
    C1, C2 = sp.symbols("C1 C2"); xp = sp.symbols("x", positive=True)
    v = -xp + C1 * sp.log(xp) + C2
    zero(-sp.diff(xp * sp.diff(v, xp), xp) - 1)
    # 反例6.5：ドリフト
    mu = sp.log(16)
    Gd = lambda a, b: sp.exp(mu * b) * (1 - sp.exp(-mu * min(a, b))) * (sp.exp(-mu * max(a, b)) - sp.exp(-mu)) / (mu * (1 - sp.exp(-mu)))
    q, t = sp.Rational(1, 4), sp.Rational(3, 4)
    zero(Gd(q, t) - 4 / (15 * mu)); zero(Gd(t, q) - 1 / (15 * mu)); zero(sp.exp(mu / 2) - 4)
    rd(float(Gd(q, t)), "0.0962"); rd(float(Gd(t, q)), "0.0240")
    m = sp.symbols("m", positive=True)
    lo = sp.exp(m * y) * (1 - sp.exp(-m * x)) * (sp.exp(-m * y) - sp.exp(-m)) / (m * (1 - sp.exp(-m)))
    hi = sp.exp(m * y) * (1 - sp.exp(-m * y)) * (sp.exp(-m * x) - sp.exp(-m)) / (m * (1 - sp.exp(-m)))
    for g in (lo, hi):
        zero(sp.diff(g, x, 2) + m * sp.diff(g, x))
    zero((sp.diff(hi, x) - sp.diff(lo, x)).subs(x, y) + 1); zero(lo.subs(x, 0)); zero(hi.subs(x, 1))
    # 図6.1(b) の描画式の定数
    rd(math.log(16), "2.772589"); rd(math.log(16) * 15 / 16, "2.599302")
    # 随伴：L*v = (p2 v)''-(p1 v)'+p0 v
    p2, p1, p0, vv = [sp.Function(n)(x) for n in ("p2", "p1", "p0", "v")]
    Pf = sp.exp(sp.Integral(p1 / p2, x)); wf = Pf / p2
    Lg = lambda g: p2 * sp.diff(g, x, 2) + p1 * sp.diff(g, x) + p0 * g
    zero((wf * Lg(vv / wf) - (sp.diff(p2 * vv, x, 2) - sp.diff(p1 * vv, x) + p0 * vv)).doit())
    print("green ok")


# ---------- 6.4、6.5節 ----------
def modified():
    lo = sp.Rational(1, 3) - y + (x**2 + y**2) / 2
    hi = sp.Rational(1, 3) - x + (x**2 + y**2) / 2
    zero(sp.diff(lo, x, 2) - 1); zero(sp.diff(lo, x).subs(x, 0)); zero(sp.diff(hi, x).subs(x, 1))
    zero((sp.diff(hi, x) - sp.diff(lo, x)).subs(x, y) + 1)
    zero(sp.integrate(lo, (x, 0, y)) + sp.integrate(hi, (x, y, 1)))
    f = sp.cos(sp.pi * x)
    fy = f.subs(x, y)
    u = sp.integrate(sp.expand(hi * fy), (y, 0, x)) + sp.integrate(sp.expand(lo * fy), (y, x, 1))
    zero(u - f / sp.pi**2)
    mx = sp.integrate(x * fy, (y, 0, x)) + sp.integrate(y * fy, (y, x, 1))
    zero(mx + (1 + f) / sp.pi**2); zero(sp.integrate(y**2 / 2 * fy, (y, 0, 1)) + 1 / sp.pi**2)
    # 証明の構成（S と v1）を、断熱棒で本文の式と比べる：phi=1, psi=x, P=w=1
    v1 = sp.integrate(y, (y, 0, x)) - x * x
    S = y - x
    for br, tgt in ((S, hi), (0, lo)):
        g_lo, g_hi = -v1, S - v1
        proj = sp.integrate(g_lo, (x, 0, y)) + sp.integrate(g_hi, (x, y, 1))
        zero(br - v1 - proj - tgt)
    # 定理6.6 の式(6.9)：例 -u''-pi^2 u = f、phi=sin(pi x)、psi は P(phi psi'-phi' psi)=1
    phi = sp.sin(sp.pi * x); psi = -sp.cos(sp.pi * x) / sp.pi
    zero(phi * sp.diff(psi, x) - sp.diff(phi, x) * psi - 1)
    ff = x - H
    I = lambda e: sp.integrate(e.subs(x, s), (s, 0, x))
    v = phi * I(psi * ff) - psi * I(phi * ff)
    zero(-sp.diff(v, x, 2) - sp.pi**2 * v - ff); zero(v.subs(x, 0)); zero(v.subs(x, 1))
    print("fredholm / modified ok")


# ---------- 6.6、6.7節 ----------
def mfpt_expansion():
    T = x * (1 - x)
    zero(sp.diff(T, x, 2) / 2 + 1)
    zero(sp.integrate(x**2 * (1 - x)**2 / 3, (x, 0, 1)) - sp.Rational(1, 90))
    zero(sp.integrate((y * (1 - x))**2, (y, 0, x)) + sp.integrate((x * (1 - y))**2, (y, x, 1)) - x**2 * (1 - x)**2 / 3)
    near(sum(1 / n**4 for n in range(1, 4000)), math.pi**4 / 90, 1e-10)
    # 単純対称ランダムウォーク（刻み 1/N、1歩の時間 1/N^2）の平均到達時刻は i(N-i)/N^2 = x(1-x)
    N = 40
    A = np.eye(N - 1) - 0.5 * (np.eye(N - 1, k=1) + np.eye(N - 1, k=-1))
    t = np.linalg.solve(A, np.ones(N - 1)) / N**2
    i = np.arange(1, N) / N
    assert np.allclose(t, i * (1 - i))
    # 命題6.10(b)：b=-x、a=2+x の反射・吸収で、LT=-1 を数値で確かめる
    a, b = lambda z: 2 + z, lambda z: -z
    Phi = lambda z: quad(lambda q: 2 * b(q) / a(q), 0, z)[0]
    rho = lambda z: 2 / a(z) * math.exp(Phi(z)); P = lambda z: math.exp(Phi(z))
    dT = lambda z: -quad(rho, 0, z)[0] / P(z)
    h = 1e-4
    for z in (0.3, 0.8):
        near(b(z) * dT(z) + a(z) / 2 * (dT(z + h) - dT(z - h)) / (2 * h), -1, 1e-6)
    # 式(6.17)：両端0の -u''、u0=1 で、|e^{l0 t}u-c0 phi0| を右辺と比べる（番号は n=1 から。奇数だけ残る）
    n = np.arange(3, 60, 2); xs = np.linspace(0, 1, 201)
    c = 2 * math.sqrt(2) / (n * np.pi); ph = math.sqrt(2) * np.sin(np.outer(xs, n) * np.pi); lam = (n * np.pi)**2
    l0, l1 = np.pi**2, 4 * np.pi**2
    for t in (1.0, 1.2, 2.0):
        lhs = np.abs((ph * c * np.exp(-(lam - l0) * t)).sum(axis=1))
        rhs = math.exp(-(l1 - l0) * (t - 1)) * (np.abs(ph) * c * np.exp(-(lam - l0))).sum(axis=1)
        assert np.all(lhs <= rhs * (1 + 1e-12) + 1e-300)
    print("mfpt / expansion ok")


# ---------- 6.8節 ----------
def U0(z):
    return z**4 / 4 - z**2 / 2


def spectrum(D, h, R=2.5, g=0.0, vec=False):
    U = lambda z: U0(z) + g * z
    N = round(2 * R / h)
    z = -R + h * (np.arange(N) + 0.5)
    e = np.sqrt(np.exp((U(z[:-1]) - U(z[1:])) / D))              # sqrt(w_{i+1}/w_i)
    d = np.zeros(N); d[:-1] += e; d[1:] += 1 / e
    val, V = eigh_tridiagonal(d * D / h**2, -np.ones(N - 1) * D / h**2, select="i", select_range=(0, 2))
    if vec:
        return val, z, V[:, 1] * np.exp(U(z) / (2 * D))
    return val


def lam1(D, R=2.5, g=0.0):
    a, b, c = (spectrum(D, h, R, g)[1] for h in (0.02, 0.01, 0.005))
    e1, e2 = (4 * b - a) / 3, (4 * c - b) / 3
    assert abs(e1 / e2 - 1) < 1e-4, (D, e1, e2)      # R=3、D=0.02 では h=0.02 の行列の丸め誤差が 1e-4 ほど出る
    slope = math.log2((a - e2) / (b - e2))
    return e2, slope, abs(e1 / e2 - 1)


GRID = np.linspace(-2.5, 2.5, 100001)


def at(v):
    return int(round((v + 2.5) / 5 * 100000))


def times(D, start, stop, g=0.0):
    """[-2.5,2.5] で start から stop までの平均時間（出発した側の端は反射壁）。"""
    U = U0(GRID) + g * GRID
    if start > stop:
        U = U[::-1]; start, stop = -start, -stop
    F = cumulative_simpson(np.exp(-U / D), x=GRID, initial=0)
    i, j = at(start), at(stop)
    return cumulative_simpson(np.exp(U[i:j + 1] / D) * F[i:j + 1], x=GRID[i:j + 1], initial=0)[-1] / D


def low(D, z, g=0.0):
    """命題6.14 の下限 1/max{T_z(-R), T_z(R)}（R=2.5）。"""
    return 1 / max(times(D, -2.5, z, g), times(D, 2.5, z, g))


def trial(D, lo=-1.0, hi=1.0, top=0.0, g=0.0):
    """h=∫e^{U/D}（[lo,hi] の外は定数）のレイリー商（平均を引く）と、h。"""
    U = U0(GRID) + g * GRID
    i, j, k = at(lo), at(hi), at(top)
    inc = cumulative_simpson(np.exp(U[i:j + 1] / D), x=GRID[i:j + 1], initial=0)
    h = np.empty_like(GRID); h[i:j + 1] = inc; h[:i] = 0; h[j:] = inc[-1]
    w = np.exp(-(U - U.min()) / D)
    Z = trapezoid(w, GRID); m = trapezoid(h * w, GRID) / Z
    var = trapezoid((h - m)**2 * w, GRID)
    return D * inc[-1] / (var * math.exp(-U.min() / D)), h - h[k]


# 表6.2：D, lambda_1, 1/(T_0(-R)K), lambda_1/K, 試験関数/K, 1/(T_top K), 1/(T_well K)
TABLE = [
    (0.1, "3.355", -2, "0.857", "0.908", "0.920", "0.878", "0.408"),
    (0.05, "2.776", -3, "0.909", "0.915", "0.916", "0.911", "0.452"),
    (0.03, "1.027", -4, "0.949", "0.949", "0.949", "0.949", "0.474"),
    (0.02, "1.623", -6, "0.968", "0.968", "0.968", "0.968", "0.484"),
]
# 演習6.13（非対称）：g, D, lambda_1/(k_+ + k_-), k_-/k_+（相対誤差で比べる）, lambda_1/k_-, lambda_1, lambda_1/平均
TILT = [
    (0.02, 0.05, "1.014", 2.14, "1.488", 2.959e-3, "2.027"),
    (0.02, 0.03, "1.001", 3.66, "1.274", 1.237e-4, "2.001"),
    (0.05, 0.05, "1.018", 6.68, "1.170", 3.951e-3, "2.036"),
    (0.05, 0.03, "1.001", 25.65, "1.040", 2.517e-4, "2.003"),
    (0.2, 0.05, "1.124", 1.86e3, "1.125", 3.081e-2, "2.248"),
    (0.2, 0.03, "1.051", 3.83e5, "1.051", 1.011e-2, "2.102"),
]


def wells(show=False):
    Kf = lambda D: math.sqrt(2) / math.pi * math.exp(-0.25 / D)
    for row in TABLE:
        D = row[0]
        L, slope, ex = lam1(D)
        assert abs(slope - 2) < 0.005 and ex < 1e-5, (D, slope, ex)
        assert abs(spectrum(D, 0.005)[1] / L - 1) < 2e-4
        assert abs(L / lam1(D, R=3.0)[0] - 1) < 1e-5
        K = Kf(D)
        r = [1 / (times(D, -2.5, 0) * K), L / K, trial(D)[0] / K, 1 / (times(D, -1, 0) * K), 1 / (times(D, -1, 1) * K)]
        if show:
            print(D, L, ["%.4f" % q for q in r], "slope %.3f extrap %.1e" % (slope, ex), "1-1.5D=%.4f" % (1 - 1.5 * D))
            continue
        rd(L / 10.0 ** row[2], row[1])
        for q, st in zip(r, row[3:]):
            rd(q, st)
        assert r[0] < r[1] < r[2]
        gap = {0.1: "0.092", 0.05: "0.085", 0.02: "0.032"}.get(D)     # 1-lambda_1/K。3D/2 と比べる
        if gap:
            rd(1 - r[1], gap)
    # 非対称
    for g, D, ratio, rat2, rat3, lval, rat4 in TILT:
        r = np.sort(np.roots([1, 0, -1, g]).real)
        xl, xt, xr = r
        near(xl**3 - xl + g, 0, 1e-12)
        q = lambda v: GRID[at(v)]
        klr, krl = 1 / times(D, q(xl), q(xr), g), 1 / times(D, q(xr), q(xl), g)
        L = lam1(D, g=g)[0]
        ray = trial(D, q(xl), q(xr), q(xt), g)[0]
        assert L < ray
        if show:
            print("tilt", g, D, "lam/(sum) %.4f" % (L / (klr + krl)), "krl/klr %.4f" % (krl / klr), "ray/lam %.4f" % (ray / L), "lam %.4e klr %.4e krl %.4e" % (L, klr, krl))
            continue
        rd(L / (klr + krl), ratio)
        assert abs(krl / klr / rat2 - 1) < 2e-3
        rd(L / krl, rat3); rd(2 * L / (klr + krl), rat4); assert abs(L / lval - 1) < 5e-4
        assert abs(ray / L - 1) < 0.05
    # 下限を頂上の左の点でとる。g=0.05、D=0.03 の値と、D を下げると k_- に近づくこと
    g = 0.05; xl, xt, xr = np.sort(np.roots([1, 0, -1, g]).real)
    km = lambda D: 1 / times(D, GRID[at(xr)], GRID[at(xl)], g)
    V = lambda v: U0(v) + g * v
    cond = lambda z: V(z) - V(xl) < V(xt) - V(xr)          # 証明で z に課した条件
    assert cond(-0.5) and cond(-0.4132) and not cond(-0.413) and not cond(xt)
    rd(low(0.03, xt, g) / km(0.03), "0.079"); rd(low(0.02, xt, g) / km(0.02), "0.015")
    rd(low(0.03, -0.5, g) / km(0.03), "1.002"); rd(low(0.02, -0.5, g) / km(0.02), "1.000")
    rd(lam1(0.03, g=g)[0] / km(0.03), "1.040"); rd(lam1(0.02, g=g)[0] / km(0.02), "1.007")
    for D in (0.03, 0.02, 0.015):
        assert low(D, -0.5, g) < lam1(D, g=g)[0]
    near(low(0.015, -0.5, g) / km(0.015), 1, 1e-3)
    Ug = lambda v: U0(v) + 0.2 * v
    xl, xt, xr = np.sort(np.roots([1, 0, -1, 0.2]).real)
    rd(Ug(xt) - Ug(xr), "0.082"); rd((Ug(xt) - Ug(xr)) / 0.05, "1.6")
    print("wells ok")


# ---------- 演習 ----------
def exercises():
    # A1
    zero(sp.integrate(y, (y, 0, x)) + sp.integrate(x, (y, x, 1)) - (x - x**2 / 2))
    zero(sp.integrate(y * y, (y, 0, x)) + sp.integrate(x * y, (y, x, 1)) - (x / 2 - x**3 / 6))
    # A2
    u = -x**3 / 6 + x**2 / 4
    zero(-sp.diff(u, x, 2) - (x - H)); zero(sp.diff(u, x).subs(x, 0)); zero(sp.diff(u, x).subs(x, 1))
    u = -(x - H) / sp.pi**2 - sp.cos(sp.pi * x) / (2 * sp.pi**2)
    zero(-sp.diff(u, x, 2) - sp.pi**2 * u - (x - H)); zero(u.subs(x, 0)); zero(u.subs(x, 1))
    al = sp.symbols("alpha")
    assert sp.solve(sp.integrate((x - al) * sp.sin(sp.pi * x), (x, 0, 1)), al) == [H]
    # A3
    zero(2 * (1 - x) * x + sp.integrate(2 * (1 - y), (y, x, 1)) - (1 - x**2))
    zero(sp.integrate(2 * (1 - y), (y, 0, H)) - sp.Rational(3, 4))
    # B1
    b, D, R = sp.symbols("b D R", positive=True)
    for sg in (1, -1):
        B = sg * b
        T = (R - x) / B - D / B**2 * (sp.exp(-B * x / D) - sp.exp(-B * R / D))
        zero(D * sp.diff(T, x, 2) + B * sp.diff(T, x) + 1); zero(sp.diff(T, x).subs(x, 0)); zero(T.subs(x, R))
        zero(sp.limit(T, b, 0) - (R**2 - x**2) / (2 * D))
    T0 = lambda bb, DD=1.0, RR=1.0: RR / bb - DD / bb**2 * (1 - math.exp(-bb * RR / DD))
    near(T0(200.0) * 200, 1, 0.006); near(T0(-30.0) * 900 / math.exp(30), 1, 1e-9)
    # B2
    F = sp.integrate(s - H, (s, 0, x))
    zero(2 * sp.integrate(F**2 / H, (x, 0, 1)) - sp.Rational(1, 30))
    u = -x**3 / 3 + x**2 / 2
    zero(-sp.diff(u, x, 2) / 2 - (x - H)); zero(2 * sp.integrate(u * (x - H), (x, 0, 1)) - sp.Rational(1, 30))
    near(sum(2 * 2 * (4 / (math.sqrt(2) * n * n * math.pi**2))**2 / (n * n * math.pi**2 / 2) / 2 for n in range(1, 200, 2)), 1 / 30, 1e-9)
    # B3
    N = np.arange(1, 200001, dtype=float)
    for a, c in ((0.3, 0.7), (0.5, 0.5), (0.2, 0.2)):
        near(np.sum(2 * np.sin(N * np.pi * a) * np.sin(N * np.pi * c) / (N * np.pi)**2), min(a, c) * (1 - max(a, c)), 1e-5)
        near(np.sum(2 * np.cos(N * np.pi * a) * np.cos(N * np.pi * c) / (N * np.pi)**2), 1 / 3 - max(a, c) + (a * a + c * c) / 2, 1e-5)
    near(np.sum(1.0 / N[::2]**2), math.pi**2 / 8, 1e-5)
    # B4
    b, D, R = 1.3, 0.7, 2.0
    be = b / (2 * D); k = math.pi / R
    lam = b * b / (4 * D) + D * k * k
    ph = lambda z: math.exp(-be * z) * math.sin(k * z)
    h = 1e-4
    for z in (0.4, 1.5):
        near(-(D * (ph(z + h) - 2 * ph(z) + ph(z - h)) / h**2 + b * (ph(z + h) - ph(z - h)) / (2 * h)), lam * ph(z), 1e-5)
    w = lambda z: math.exp(b * z / D)
    c = quad(lambda z: w(z) * ph(z), 0, R)[0] / quad(lambda z: w(z) * ph(z)**2, 0, R)[0]
    near(c, 2 / R * k * (1 + math.exp(be * R)) / (be**2 + k**2), 1e-9)
    ch = lambda z: math.exp(-be * z) * (be * math.sin(k * z) + k * math.cos(k * z))   # 反射壁の固有関数
    near((ch(h) - ch(-h)) / (2 * h), 0, 1e-6); near((ch(R + h) - ch(R - h)) / (2 * h), 0, 1e-6)
    for z in (0.4, 1.5):
        near(-(D * (ch(z + h) - 2 * ch(z) + ch(z - h)) / h**2 + b * (ch(z + h) - ch(z - h)) / (2 * h)), lam * ch(z), 1e-5)
    # B5
    prev = 0
    for kap in (1e-4, 0.1, 1.0, 5.0, 1e4):
        k = brentq(lambda q: q * math.sin(q * R) - kap / D * math.cos(q * R), 1e-9, math.pi / (2 * R) - 1e-12)
        l0 = D * k * k
        assert l0 > prev and R / kap <= 1 / l0 <= R / kap + R * R / (2 * D)
        prev = l0
        if kap == 1e-4:
            near(l0 / kap * R, 1, 1e-3)
    near(prev, D * math.pi**2 / (4 * R * R), 1e-3)
    zero(sp.diff(-x**2 / 2, x, 2) + 1)
    # C1
    G0 = lambda a, c: min(a, c) * (1 - max(a, c))
    Gk = lambda k, a, c: math.sinh(k * min(a, c)) * math.sinh(k * (1 - max(a, c))) / (k * math.sinh(k))
    for k in (0.5, 2.0, 7.0):
        for a in np.linspace(0.05, 0.95, 10):
            for c in np.linspace(0.05, 0.95, 10):
                assert 0 < Gk(k, a, c) <= min(G0(a, c), math.exp(-k * abs(a - c)) / (2 * k))
        a, c = 0.3, 0.6
        r = quad(lambda z: G0(a, z) * k * k * Gk(k, z, c), 0, 1, points=[a, c])[0]
        near(G0(a, c) - Gk(k, a, c), r, 1e-9)
    # C2
    z = sp.symbols("z")
    M = x * (1 - x) * (1 + x - x**2) / 3
    zero(sp.diff(M, x, 2) / 2 + 2 * x * (1 - x)); zero(M - (x - 2 * x**3 + x**4) / 3)
    zero(M.subs(x, H) - sp.Rational(5, 48)); zero(M.subs(x, H) - sp.Rational(1, 16) - sp.Rational(1, 24))
    n = sp.symbols("n", integer=True, positive=True)
    zero(sp.integrate(x * (1 - x) * sp.sin(n * sp.pi * x), (x, 0, 1)) - 2 * (1 - (-1)**n) / (n * sp.pi)**3)
    od = np.arange(1, 4001, 2)
    for v in (0.2, 0.5):
        near(np.sum(8 / (od * np.pi)**3 * np.sin(od * np.pi * v)), v * (1 - v), 1e-9)
        near(np.sum(32 / (od * np.pi)**5 * np.sin(od * np.pi * v)), float(M.subs(x, v)), 1e-9)
    rd(math.pi**2 / 2, "4.93")
    # C3
    e = sp.symbols("e", positive=True)
    u = 1 / e + sp.cos(sp.pi * x) / (sp.pi**2 + e)
    zero(-sp.diff(u, x, 2) + e * u - 1 - sp.cos(sp.pi * x)); zero(sp.diff(u, x).subs(x, 0)); zero(sp.diff(u, x).subs(x, 1))
    nm2 = lambda q: sp.integrate(q**2, (x, 0, 1))
    zero(nm2(e * u - 1) - (e / (sp.pi**2 + e))**2 / 2); zero(nm2(1 + sp.cos(sp.pi * x)) - sp.Rational(3, 2))
    zero(nm2(u - 1 / e - sp.cos(sp.pi * x) / sp.pi**2) - (e / (sp.pi**2 * (sp.pi**2 + e)))**2 / 2)
    rd(math.exp(0.5) / math.sqrt(math.pi), "0.930"); rd(math.sqrt(2) / math.pi, "0.450")
    # D1(1)：δ=1/2 の指数。U(1/2)=-7/64、差 1/4-7/64=9/64
    zero(sp.Rational(1, 64) - sp.Rational(1, 8) + sp.Rational(7, 64)); zero(sp.Rational(1, 4) - sp.Rational(7, 64) - sp.Rational(9, 64))
    print("exercises ok")


def figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": ["Yu Gothic", "sans-serif"], "mathtext.fontset": "cm",
                         "font.size": 9, "pdf.fonttype": 42})
    blue, org, red, green_ = "#1F4E79", "#B35C00", "#A12A2A", "#2E6B30"
    fig, ax = plt.subplots(1, 2, figsize=(6.5, 3.2), constrained_layout=True)
    D = 0.05
    _, z, ph = spectrum(D, 0.01, vec=True)
    ph = ph / np.max(np.abs(ph)); ph = ph * np.sign(ph[-1])
    _, h = trial(D); h = h / h.max()
    m = np.abs(z) <= 1.75
    mu = np.abs(z) <= 1.6
    ax[0].fill_between(z[mu], 4 * U0(z[mu]) - 0.3, -1.45, color="0.88", lw=0)
    ax[0].plot(z[mu], 4 * U0(z[mu]) - 0.3, color="0.55", lw=1.2, label="$U$（縦の尺度は任意）")
    ax[0].plot(z[m], ph[m], color=blue, lw=2, label=r"$\varphi_1$")
    mm = np.abs(GRID) <= 1.75
    ax[0].plot(GRID[mm], h[mm], "--", color=red, lw=1.6, label="試験関数 $h$")
    ax[0].set_ylim(-1.45, 2.3); ax[0].set_xticks([-1, 0, 1]); ax[0].set_yticks([-1, 0, 1]); ax[0].set_xlabel("$x$")
    ax[0].legend(fontsize=8.5, loc="upper left", frameon=False, ncol=2, columnspacing=1.0, handlelength=1.6)
    ax[0].set_title("(a) $\\varphi_1$ と試験関数 $h$（$D=0.05$）", fontsize=9.5)
    Ds = np.linspace(0.018, 0.1, 22)
    K = math.sqrt(2) / math.pi * np.exp(-0.25 / Ds)
    ax[1].axhline(1, color="0.6", lw=0.8); ax[1].axhline(0.5, color="0.6", lw=0.8)
    ax[1].plot(Ds, [trial(d)[0] for d in Ds] / K, "--", color=red, lw=1.6, label="試験関数（上から）")
    ax[1].plot(Ds, [lam1(d)[0] for d in Ds] / K, "-", color=blue, lw=2, label=r"$\lambda_1$")
    ax[1].plot(Ds, [1 / times(d, -2.5, 0) for d in Ds] / K, ":", color=green_, lw=2, label="$1/T_0(-R)$（下から）")
    ax[1].plot(Ds, [1 / times(d, -1, 1) for d in Ds] / K, "-.", color=org, lw=1.6, label=r"$1/T_{\mathrm{well}}$（1方向の率）")
    ax[1].set_ylim(0.35, 1.2); ax[1].set_xlim(0.015, 0.102); ax[1].set_xlabel("$D$")
    ax[1].set_title(r"(b) $K=\frac{\sqrt{2}}{\pi}e^{-1/(4D)}$ との比", fontsize=9.5)
    ax[1].legend(fontsize=8.5, loc="center left", bbox_to_anchor=(0.02, 0.42), frameon=False)
    out = HERE.parent / "figs" / "ch06_well.pdf"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, metadata={"CreationDate": None})
    print("wrote figs/ch06_well.pdf")


if __name__ == "__main__":
    print("python", platform.python_version(), "numpy", np.__version__, "scipy", scipy.__version__, "sympy", sp.__version__)
    if len(sys.argv) > 1 and sys.argv[1] == "show":
        wells(show=True)
        sys.exit()
    green(); modified(); mfpt_expansion(); wells(); exercises()
    if len(sys.argv) > 1 and sys.argv[1] == "figure":
        figure()
    print("all ok")
