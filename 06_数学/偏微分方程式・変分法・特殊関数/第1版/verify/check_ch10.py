"""第10章「変分法」の本文と解答に出る数値・恒等式・反例を assert で確かめる。

使い方: python verify/check_ch10.py          （不一致があれば AssertionError で非0終了）
        python verify/check_ch10.py figure   （検算に加えて、図 figs/ch10_action.pdf を作り直す）

乱数は使わない。恒等式は sympy、積分は scipy と mpmath で求める。
有限個の点・有限個の条件で調べるだけなので、一般の主張や極限の証明の代わりにはならない。

数値実験（決定論的。U=x^4/4-x^2/2、-1 から 0 まで時間 T で登る曲線の作用の最小値 S*(T)）
  方法1：演習10.9（enshu:10-C2）の式。E について tau(E)=T を解き、S*=U(0)-U(-1)+W_E(0)-ET。
  方法2：時間を N 等分し、中点則で離散化した作用を、N-1 個の値についてニュートン法で直接に最小化する。
  比べる理論：S*(T) > 1/2、S*(T)-1/2 ~ (3/2)exp(-4T/3)。離散化の誤差は N の -2 乗に比例する（中点則）。
  合否の基準：T=2,5,8 で、N=200,400,800 の誤差の両対数の傾きが -2±0.05。N=800 の相対誤差が 1e-3 未満（結果は 1e-5 未満だったので、それも確かめる）。
              T=12 で {S*(T)-1/2}/{(3/2)exp(-4T/3)} が 1±0.01、T=8 で 1±0.05。解答の表の値は、書いた桁まで一致すること。

注記の番号は PDF の番号で、章の途中に定理を足すとずれる。かっこの中のラベルを正とする。
"""
import math
import pathlib
import platform
import sys

import mpmath as mp
import numpy as np
import scipy
import sympy as sp
from scipy.integrate import quad
from scipy.linalg import solveh_banded
from scipy.optimize import brentq

HERE = pathlib.Path(__file__).resolve().parent
x, t, s = sp.symbols("x t s", real=True)
R = sp.Rational


def near(a, b, tol=1e-9):
    assert abs(a - b) <= tol, (a, b, tol)


def zero(e):
    assert sp.simplify(e) == 0, sp.simplify(e)


# ---------- 本文 10.1〜10.6節 ----------
def body():
    # 反例10.2（cex:10-weak）：z_k
    k = sp.symbols("k", integer=True, positive=True)
    z = 2 / (k * sp.pi) * sp.sin(k * sp.pi * x)
    zp = sp.diff(z, x)
    zero(sp.integrate(sp.expand(zp**2 - zp**4), (x, 0, 1)) + 4)
    # 定理10.4（thm:10-el）の具体例の単調性、反例10.5（cex:10-c1、C^2 でない最小化関数）
    v = sp.symbols("v", real=True)
    zero(sp.diff(v / sp.sqrt(1 + v**2), v) - (1 + v**2) ** R(-3, 2))
    y0 = x**2
    zero(y0**2 * (2 * x - sp.diff(y0, x)) ** 2)
    # 自然境界条件の例
    a = x - x**2 / 2
    b = x * (1 - x) / 2
    J = lambda y: sp.integrate(sp.diff(y, x) ** 2 / 2 - y, (x, 0, 1))
    assert J(a) == R(-1, 6) and J(b) == R(-1, 24)
    assert sp.diff(a, x).subs(x, 1) == 0 and sp.diff(b, x).subs(x, 1) == R(-1, 2)
    # 制約の例：sqrt2 sin(k pi x)
    y = sp.sqrt(2) * sp.sin(k * sp.pi * x)
    zero(sp.integrate(y**2, (x, 0, 1)) - 1)
    zero(sp.integrate(sp.diff(y, x) ** 2, (x, 0, 1)) - k**2 * sp.pi**2)
    # 凸でない例 v^2-y^2
    T = sp.symbols("T", positive=True)
    z = s * sp.sin(sp.pi * x / T)
    zero(sp.integrate(sp.diff(z, x) ** 2 - z**2, (x, 0, T)) - s**2 * T / 2 * (sp.pi**2 / T**2 - 1))
    # ルジャンドル：F=v^2-v^4 の F_vv
    Fvv = sp.diff(v**2 - v**4, v, 2)
    assert Fvv.subs(v, 0) == 2 and Fvv.subs(v, 1) == -10
    # 定理10.12（thm:10-jacobi）の証明 (2) の平方完成（一般の P, w, rho）
    P, w, rh = (sp.Function(n)(x) for n in ("P", "w", "rho"))
    Q = sp.diff(P * sp.diff(w, x), x) / w
    eta = w * rh
    zero(sp.expand(P * sp.diff(eta, x) ** 2 + Q * eta**2 - P * w**2 * sp.diff(rh, x) ** 2
                   - sp.diff(P * w * sp.diff(w, x) * rh**2, x)))
    # ルジャンドルの証明の psi は C^1
    psi = (1 - t**2) ** 2
    assert psi.subs(t, 1) == 0 and sp.diff(psi, t).subs(t, 1) == 0
    # 定理10.4(c) の証明：端の外への延長 2k(l,v)-k(2l-x,v) は、x=l で値も1階の偏微分もつながる（具体的な k で）
    l = R(1, 3)
    kf = lambda X, V: sp.exp(X * V) + X**2 * sp.sin(V) + V**3 * X
    ext = 2 * kf(l, v) - kf(2 * l - x, v)
    for q in ((), (x,), (v,)):
        zero((sp.diff(ext - kf(x, v), *q) if q else ext - kf(x, v)).subs(x, l))
    # (H2) だけを外す例：F=y^2-v^2 のヤコビの方程式 (-2u')'=2u は u=sin x
    zero(sp.diff(-2 * sp.diff(sp.sin(x), x), x) - 2 * sp.sin(x))
    # 命題10.13（prop:10-conj）：F=v^2-y^2、[0,4]、x_*=pi。角を3次式で丸めた変分で第二変分が負になる
    conjugate()
    # 共役点が右端だけにある例
    zero(sp.integrate(sp.cos(x) ** 2 - sp.sin(x) ** 2, (x, 0, sp.pi)))
    zero(sp.integrate(sp.sin(x) ** 4, (x, 0, sp.pi)) - 3 * sp.pi / 8)


def conjugate():
    P, Q, xs, rr = 2.0, -2.0, math.pi, 4.0
    kap = P * math.cos(xs)
    rho = lambda u: kap * math.sin(math.pi * u / rr) / math.sin(math.pi * xs / rr)
    drho = lambda u: kap * math.pi / rr * math.cos(math.pi * u / rr) / math.sin(math.pi * xs / rr)
    I = quad(lambda u: P * drho(u) ** 2 + Q * rho(u) ** 2, 0, rr)[0]
    sv = 0.1
    e = lambda u: (math.sin(u) if u <= xs else 0.0) - sv * rho(u)
    de = lambda u, left: (math.cos(u) if left else 0.0) - sv * drho(u)
    qf = lambda u, left: P * de(u, left) ** 2 + Q * e(u) ** 2
    corner = quad(lambda u: qf(u, True), 0, xs)[0] + quad(lambda u: qf(u, False), xs, rr)[0]
    near(corner, -2 * sv * kap**2 + sv**2 * I, 1e-9); assert corner < 0
    gaps = []
    for h in (0.1, 0.01, 0.001):
        a, b, L = xs - h, xs + h, 2 * h
        ya, yb, da, db = e(a), e(b), de(a, True), de(b, False)
        c2 = (3 * (yb - ya) / L - 2 * da - db) / L
        c3 = (da + db - 2 * (yb - ya) / L) / L**2
        p = lambda u: ya + da * (u - a) + c2 * (u - a) ** 2 + c3 * (u - a) ** 3
        dp = lambda u: da + 2 * c2 * (u - a) + 3 * c3 * (u - a) ** 2
        near(p(b), yb, 1e-12); near(dp(b), db, 1e-9)
        val = quad(lambda u: qf(u, True), 0, a)[0] + quad(lambda u: P * dp(u) ** 2 + Q * p(u) ** 2, a, b)[0] + quad(lambda u: qf(u, False), b, rr)[0]
        gaps.append(abs(val - corner))
    assert val < 0 and gaps[0] > gaps[1] > gaps[2] and gaps[2] < 1e-2, gaps


# ---------- 10.7節 ----------
def noether():
    # I' = {F_x xi + F_y zeta + F_v(zeta'-y'xi') + F xi'} + (EL の左辺) の恒等式を、具体的な F, xi, zeta で
    X, Y, V = sp.symbols("X Y V")
    y = sp.Function("y")(x)
    yp = sp.diff(y, x)
    F = sp.exp(X * Y) * V**3 + sp.sin(X + Y) * V + X * Y**2
    xi, ze = X**2 + Y, sp.cos(X) * Y**2
    on = lambda e: e.subs({V: yp, Y: y, X: x}, simultaneous=True)
    Fv, Fy, Fx = (sp.diff(F, q) for q in (V, Y, X))
    I = on(Fv) * on(ze) + (on(F) - yp * on(Fv)) * on(xi)
    inner = on(Fx) * on(xi) + on(Fy) * on(ze) + on(Fv) * (sp.diff(on(ze), x) - yp * sp.diff(on(xi), x)) + on(F) * sp.diff(on(xi), x)
    el = sp.diff(on(Fv), x) - on(Fy)
    e = sp.diff(I, x) - inner - el * (on(ze) - yp * on(xi))
    assert sp.expand(e.doit()) == 0
    # 反例10.15（cex:10-noether）
    C, k = sp.symbols("C k")
    f = C - k * sp.exp(-x)
    fp = sp.diff(f, x)
    zero(sp.diff(sp.exp(x) * fp, x))
    zero(-sp.exp(x) * f * fp / 2 - sp.exp(x) * fp**2 / 2 + k * C / 2)
    zero(-sp.exp(x) * fp**2 / 2 + k**2 * sp.exp(-x) / 2)
    # 角運動量
    y1, y2, m = sp.Function("y1")(t), sp.Function("y2")(t), sp.symbols("m")
    r = sp.sqrt(y1**2 + y2**2)
    U = sp.Function("U")
    rr = sp.symbols("rr")
    Up = sp.diff(U(rr), rr).subs(rr, r)
    acc = {sp.diff(y1, t, 2): -Up * y1 / r / m, sp.diff(y2, t, 2): -Up * y2 / r / m}
    zero(sp.diff(m * (y1 * sp.diff(y2, t) - y2 * sp.diff(y1, t)), t).subs(acc))


# ---------- 10.8節 ----------
def existence():
    e = sp.symbols("e", positive=True)
    y = sp.sqrt(1 + e**2) * x / sp.sqrt(x**2 + e**2)
    assert sp.simplify(y.subs(x, 1)) == 1 and sp.simplify(y.subs(x, -1)) == -1
    zero(sp.diff(y, x) - sp.sqrt(1 + e**2) * e**2 / (x**2 + e**2) ** R(3, 2))
    prev = 9.0
    for ev in (0.5, 0.1, 0.02):
        val = 2 * quad(lambda u: u * u * (1 + ev**2) * ev**4 / (u * u + ev**2) ** 3, 0, 1, points=[ev], epsabs=1e-12)[0]
        assert 0 < val <= (1 + ev**2) * math.pi * ev and val < prev
        prev = val
    # 折れ線：int y_k^2 = 1/(12k^2) <= 1/(4k^2)
    for k in (1, 2, 4):
        kk = 2 * k * sp.integrate(x**2, (x, 0, R(1, 2 * k)))
        assert kk == R(1, 12 * k**2) and kk <= R(1, 4 * k**2)
    # 命題10.17（prop:10-direct）の後：O=(0,oo) では値が O の外に出る例
    y = 1 - x * (5 - x) / 4
    assert 2 * sp.diff(y, x, 2) == 1 and y.subs(x, 0) == 1 == y.subs(x, 5) and y.subs(x, R(5, 2)) < 0


# ---------- 10.9節と演習10.9（enshu:10-C2）、10.11（enshu:10-D1） ----------
Up = lambda u: u**3 - u
Un = lambda u: u**4 / 4 - u**2 / 2


def tau(E):
    f = lambda u: 1 / math.sqrt(Up(u) ** 2 + 2 * E)
    w = math.sqrt(2 * E)
    pts = sorted({p for m in (1, 10, 100, 1000) for p in (-1 + m * w, -m * w) if -1 < p < 0} | {-0.5})
    g = [-1.0, *pts, 0.0]
    return sum(quad(f, a, b, epsabs=1e-13, epsrel=1e-12, limit=200)[0] for a, b in zip(g[:-1], g[1:]))


def Wdiff(E):
    """W_E(0) - int|U'| = int 2E/(sqrt(U'^2+2E)+|U'|)（桁落ちを避けた形）"""
    f = lambda u: 2 * E / (math.sqrt(Up(u) ** 2 + 2 * E) + abs(Up(u)))
    w = math.sqrt(2 * E)
    pts = sorted({p for m in (1, 10, 100, 1000) for p in (-1 + m * w, -m * w) if -1 < p < 0} | {-0.5})
    g = [-1.0, *pts, 0.0]
    return sum(quad(f, a, b, epsabs=1e-15, epsrel=1e-12, limit=200)[0] for a, b in zip(g[:-1], g[1:]))


def energy(T):
    lE = brentq(lambda q: tau(math.exp(q)) - T, math.log(2) - 4 * T / 3 - 3, 8, xtol=1e-13)
    return math.exp(lE)


def excess(T):
    """S*(T) - 1/2"""
    E = energy(T)
    return Wdiff(E) - E * T


def direct(T, N):
    """中点則の離散作用 sum (dt/2){(p_{j+1}-p_j)/dt + U'(mid)}^2 を、減速つきニュートン法で最小化する"""
    dt = T / N
    p = -1 + np.linspace(0, 1, N + 1) ** 1.0
    act = lambda q: 0.5 * dt * np.sum(((q[1:] - q[:-1]) / dt + Up((q[1:] + q[:-1]) / 2)) ** 2)
    for _ in range(200):
        mid = (p[1:] + p[:-1]) / 2
        r = (p[1:] - p[:-1]) / dt + Up(mid)
        d1, d2 = 3 * mid**2 - 1, 6 * mid
        A, B = -1 / dt + d1 / 2, 1 / dt + d1 / 2               # dr/dp_j, dr/dp_{j+1}
        g = dt * (r[:-1] * B[:-1] + r[1:] * A[1:])
        if np.max(np.abs(g)) < 1e-11:
            break
        diag = dt * (B[:-1] ** 2 + A[1:] ** 2 + (r[:-1] * d2[:-1] + r[1:] * d2[1:]) / 4)
        off = dt * (A[1:-1] * B[1:-1] + r[1:-1] * d2[1:-1] / 4)
        shift = 0.0
        while True:
            try:
                ab = np.zeros((2, N - 1)); ab[0, 1:] = off; ab[1] = diag + shift
                step = solveh_banded(ab, -g)
                break
            except np.linalg.LinAlgError:
                shift = max(2 * shift, 1e-3)
        lam, S0 = 1.0, act(p)
        while lam > 1e-10:
            q = p.copy(); q[1:-1] += lam * step
            if act(q) <= S0 + 1e-4 * lam * g @ step or lam * np.max(np.abs(step)) < 1e-12:
                break
            lam /= 2
        p = q
    assert np.max(np.abs(g)) < 1e-9
    return act(p), p


def downhill(T):
    """0 から -0.999 まで時間 T で下る最小の作用。x -> -x で向きをそろえ、W_E の式を使う"""
    z = 0.999
    ta = lambda E: quad(lambda u: 1 / math.sqrt((u - u**3) ** 2 + 2 * E), 0, z, points=[min(0.5, math.sqrt(2 * E))], limit=400)[0]
    E = math.exp(brentq(lambda q: ta(math.exp(q)) - T, -40, 5, xtol=1e-12))
    # 下りでは U が減る：S = U(z)-U(0)+W_E(z)-ET = int 2E/(sqrt(U'^2+2E)+|U'|) - ET
    return quad(lambda u: 2 * E / (math.sqrt((u - u**3) ** 2 + 2 * E) + (u - u**3)), 0, z, points=[min(0.5, math.sqrt(2 * E))], limit=400)[0] - E * T


def fw(show=False):
    # 具体例 phi_*
    ph = -1 / sp.sqrt(1 + sp.exp(2 * t))
    zero(sp.diff(ph, t) - ph**3 + ph)
    val = quad(lambda u: 0.5 * (2 * math.exp(2 * u) / (1 + math.exp(2 * u)) ** 1.5) ** 2, -40, 40, epsabs=1e-12)[0]
    near(val, 0.5, 1e-9)
    # 平方完成
    a, b = sp.symbols("a b")
    zero((a + b) ** 2 / 2 - (a - b) ** 2 / 2 - 2 * a * b)
    # 演習10.9(3)（enshu:10-C2）：OU
    th, z, T = sp.symbols("theta z T", positive=True)
    p = z * sp.sinh(th * t) / sp.sinh(th * T)
    integrand = sp.simplify(((sp.diff(p, t) + th * p) ** 2 / 2).rewrite(sp.exp))
    S = sp.integrate(sp.expand(z**2 * th**2 * sp.exp(2 * th * t) / 2), (t, 0, T)) / sp.sinh(th * T) ** 2
    zero((integrand - z**2 * th**2 * sp.exp(2 * th * t) / (2 * sp.sinh(th * T) ** 2)).rewrite(sp.exp))
    zero((S - th * z**2 / (1 - sp.exp(-2 * th * T))).rewrite(sp.exp))
    # 演習10.9(1)（enshu:10-C2）：下からの評価を、適当な曲線と E で
    for E in (0.05, 0.5, 2.0):
        T0 = 3.0
        W = quad(lambda u: math.sqrt(Up(u) ** 2 + 2 * E), -1, 0)[0]
        for q in (1.0, 2.0, 0.7):
            f = lambda u: -1 + (u / T0) ** q
            df = lambda u: q * (u / T0) ** (q - 1) / T0
            act = quad(lambda u: 0.5 * (df(u) + Up(f(u))) ** 2, 1e-9, T0, limit=200)[0]
            assert act >= 0.25 + W - E * T0 - 1e-9
    # 演習10.11（enshu:10-D1）
    out = {}
    for T0 in (2, 5, 8):
        ex = 0.5 + excess(T0)
        errs = [abs(direct(T0, N)[0] - ex) for N in (200, 400, 800)]
        sl = [math.log2(errs[i + 1] / errs[i]) for i in (0, 1)]
        assert all(abs(q + 2) < 0.05 for q in sl), (T0, errs, sl)
        assert errs[2] / ex < 1e-5
        out[T0] = (ex, errs, sl)
    rat = {T0: excess(T0) / (1.5 * math.exp(-4 * T0 / 3)) for T0 in (1, 2, 3, 5, 8, 12)}
    assert abs(rat[12] - 1) < 0.01 and abs(rat[8] - 1) < 0.05
    # E ~ 2 exp(-4T/3)、dS*/dT = -E
    near(energy(12) / (2 * math.exp(-16)), 1, 0.01)
    near((excess(3.001) - excess(2.999)) / 0.002, -energy(3), 1e-5)
    # 解答(2)：分けた積分の定数、被積分関数の差の評価（格子点で）、tau の展開
    u = sp.symbols("u", positive=True)
    zero(sp.expand(Up(-u) - u * (1 - u**2)))
    zero(sp.expand(Up(-1 + u) - u * (1 - u) * (2 - u)))
    zero(1 / (u * (1 - u) * (2 - u)) - 1 / (2 * u) - 1 / (1 - u) + 1 / (2 * (2 - u)))
    c1 = quad(lambda q: q / (1 - q * q), 0, 0.5)[0]
    c2 = quad(lambda q: 1 / (1 - q) - 1 / (2 * (2 - q)), 0, 0.5)[0]
    near(c1, -0.5 * math.log(0.75), 1e-12); near(c2, math.log(2) + 0.5 * math.log(0.75), 1e-12)
    g = np.linspace(1e-6, 0.5, 2001)
    for d in (1.0, 1e-1, 1e-3):
        up1, up2 = g * (1 - g**2), g * (1 - g) * (2 - g)
        d1 = 1 / np.sqrt(up1**2 + d * d) - 1 / np.sqrt(g**2 + d * d)
        d2 = 1 / np.sqrt(up2**2 + d * d) - 1 / np.sqrt(4 * g**2 + d * d)
        assert np.all(d1 >= -1e-9) and np.all(d1 <= 2 * g + 1e-9) and np.all(d2 >= -1e-9) and np.all(d2 <= 3)
        assert np.all(up1 >= 0.75 * g - 1e-15) and np.all(up2 >= 0.75 * g - 1e-15)
        assert np.all(g**2 - up1**2 <= 2 * g**4 + 1e-15) and np.all(4 * g**2 - up2**2 <= 12 * g**3 + 1e-15)
    er = [abs(tau(d * d / 2) - 1.5 * math.log(2 / d)) for d in (1e-1, 1e-2, 1e-3)]
    assert all(q <= 2 * d for q, d in zip(er, (1e-1, 1e-2, 1e-3))), er   # 誤差は delta とともに 0 に近づく
    # 解答(3)：1次元では W=U+W_E が W'^2/2 + b W' = E を満たす（b=-U'）
    q1, q2 = sp.symbols("q1 q2")                              # q1=U', q2=W_E'
    zero(((q1 + q2) ** 2 / 2 - q1 * (q1 + q2)) - (q2**2 - q1**2) / 2)
    # 具体例：ちょうど峠から下る曲線の作用。0 から -0.999 まで、有限の T では正で、T とともに 0 に近づく
    down = [downhill(T0) for T0 in (2, 4, 6)]
    assert down[0] > down[1] > down[2] > 0 and down[2] < 1e-3, down
    lin = lambda T0: quad(lambda u: 0.5 * (1 / T0 + Up(-1 + u / T0)) ** 2, 0, T0)[0]
    # 解答の表
    tab = {1: "0.788", 2: "0.573", 3: "0.522", 5: "0.5018", 8: "0.500035"}
    for T0, st in tab.items():
        got = 0.5 + excess(T0)
        d = len(st.split(".")[1])
        assert f"{got:.{d}f}" == st, (T0, got, st)
    rtab = {1: "0.728", 2: "0.705", 3: "0.795", 5: "0.940", 8: "0.993", 12: "0.9995"}
    for T0, st in rtab.items():
        d = len(st.split(".")[1])
        assert f"{rat[T0]:.{d}f}" == st, (T0, rat[T0], st)
    if show:
        for T0 in (1, 2, 3, 5, 8, 12):
            print(T0, "S*", 0.5 + excess(T0), "excess", excess(T0), "ratio", rat[T0], "E", energy(T0), "linear", lin(T0))
        print(out)
    return lin


# ---------- 10.10節と演習10.7（enshu:10-B4）、10.12（enshu:10-D2） ----------
def gmix_h(comp):
    f = lambda u: sum(p * mp.npdf(u, m, sd) for p, m, sd in comp)
    pts = sorted({float(m + c * sd) for p, m, sd in comp for c in (-10, -4, 0, 4, 10)})
    g = lambda u: -f(u) * mp.log(f(u)) if f(u) > 0 else mp.mpf(0)
    return mp.quad(g, pts)


def entropy(show=False):
    assert 2 * math.pi * math.e > 12 and math.pi * math.e > 6
    top = 0.5 * math.log(2 * math.pi * math.e)
    near(float(gmix_h([(1, 0, 1)])), top, 1e-9)
    # ラプラス分布（分散1）で eq:10-ent：h = top - KL
    b = 1 / math.sqrt(2)
    f = lambda u: math.exp(-abs(u) / b) / (2 * b)
    g = lambda u: math.exp(-u * u / 2) / math.sqrt(2 * math.pi)
    kl = 2 * quad(lambda u: f(u) * math.log(f(u) / g(u)), 0, 25)[0]
    h = -2 * quad(lambda u: f(u) * math.log(f(u)), 0, 25)[0]
    near(h, top - kl, 1e-8); assert kl > 0
    # 演習10.7（enshu:10-B4）：指数分布
    m = sp.symbols("m", positive=True)
    xp = sp.symbols("xp", positive=True)
    ge = sp.exp(-xp / m) / m
    zero(sp.integrate(ge * (sp.log(m) + xp / m), (xp, 0, sp.oo)) - 1 - sp.log(m))
    # 演習10.12(1)（enshu:10-D2）：3次のモーメント rho=1 を合わせた混合。delta→0 で h→top
    rho, hs = 1.0, []
    for d in (1e-2, 1e-4, 1e-6):
        def par(q):
            M = q * d ** (-1 / 3)
            mm = -d * M / (1 - d)
            s2 = (1 - d * (M * M + 1)) / (1 - d) - mm * mm
            return M, mm, s2
        def third(q):
            M, mm, s2 = par(q)
            return (1 - d) * (mm**3 + 3 * mm * s2) + d * (M**3 + 3 * M) - rho
        q = brentq(third, 0.5, 2)
        M, mm, s2 = par(q); assert s2 > 0
        c = [(1 - d, mm, math.sqrt(s2)), (d, M, 1)]
        mom = lambda j: float(sum(p * mp.quad(lambda u: u**j * mp.npdf(u, a, sd), [a - 12 * sd, a, a + 12 * sd]) for p, a, sd in c))
        near(mom(0), 1, 1e-8); near(mom(1), 0, 1e-8); near(mom(2), 1, 1e-8); near(mom(3), rho, 1e-6)
        hs.append(float(gmix_h(c)))
    assert hs[0] < hs[1] < hs[2] < top and top - hs[2] < 0.01
    # 演習10.12(2)：exp(-b x^2 - x^4) の尖度は、1 と 3 の間を動く
    def stat(bv):
        c0 = max(0.0, -bv / 2)
        wt = lambda u: math.exp(-(u * u - c0) ** 2 - (bv + 2 * c0) * u * u)   # b<0 なら exp(-(u^2-|b|/2)^2)
        top_x = math.sqrt(c0) + 6
        I = [2 * quad(lambda u: u**j * wt(u), 0, top_x, points=[math.sqrt(c0)] if c0 > 0 else None, limit=400, epsabs=1e-14)[0] for j in (0, 2, 4)]
        return I[1] / I[0], I[2] / I[0], I[0], c0
    kur = lambda bv: stat(bv)[1] / stat(bv)[0] ** 2
    ks = [kur(bv) for bv in (-60, -10, -3, 0, 3, 10, 60)]
    assert all(p < q for p, q in zip(ks[:-1], ks[1:])) and 1 < ks[0] < 1.01 and 2.99 < ks[-1] < 3
    # c=-a→-oo の評価：Y=X^2 について E[(Y-a/2)^2] は a>=1 で有界、尖度 = 1 + V[Y]/E[Y]^2
    for av in (1, 3, 10, 40, 100):
        y1, y2, _, _ = stat(-av)
        msd = y2 - av * y1 + av * av / 4
        assert 0 < msd < 1 and kur(-av) < 1 + msd / y1**2 + 1e-9
    bq = brentq(lambda bv: kur(bv) - 2, -5, 1)
    m2, m4, Z, c0 = stat(bq)
    # X の分散 m2 を 1 にそろえたときの微分エントロピー
    hX = math.log(Z) + m4 - 2 * c0 * m2 + c0**2 + (bq + 2 * c0) * m2
    h2 = hX - 0.5 * math.log(m2)
    assert h2 < top
    # 分散1にそろえた密度 exp(-g0 - g2 x^2 - g4 x^4)
    g2, g4 = bq * m2, m2**2
    near(quad(lambda u: u * u * math.exp(-g2 * u * u - g4 * u**4), -6, 6)[0] / quad(lambda u: math.exp(-g2 * u * u - g4 * u**4), -6, 6)[0], 1, 1e-7)
    # 演習10.12(2)：beta=4 の3つ山の混合
    hs4 = []
    for d in (1e-2, 1e-4, 1e-6):
        def par4(q):
            M = q * d ** (-0.25)
            return M, (1 - d * (M * M + 1)) / (1 - d)
        fo = lambda q: 3 * (1 - d) * par4(q)[1] ** 2 + d * (par4(q)[0] ** 4 + 6 * par4(q)[0] ** 2 + 3) - 4
        q = brentq(fo, 0.3, 2.5); M, s2 = par4(q)
        hs4.append(float(gmix_h([(1 - d, 0, math.sqrt(s2)), (d / 2, M, 1), (d / 2, -M, 1)])))
    assert hs4[0] < hs4[1] < hs4[2] < top and top - hs4[2] < 0.01
    # 解答に載せる値
    assert f"{top:.4f}" == "1.4189" and [f"{v:.4f}" for v in hs] == ["1.3522", "1.3962", "1.4139"], hs
    assert [f"{v:.4f}" for v in hs4] == ["1.4094", "1.4150", "1.4185"], hs4
    assert f"{kur(0):.3f}" == "2.188" and f"{g2:.3f}" == "-0.278" and f"{g4:.3f}" == "0.195" and f"{h2:.4f}" == "1.3588", (kur(0), g2, g4, h2)
    if show:
        print("top", top, "h(rho=1)", hs, "beta=4", hs4, "kurt", ks, "beta=2:", bq, g2, g4, h2)


# ---------- 残りの演習 ----------
def exercises():
    J1 = lambda y: sp.integrate(sp.diff(y, x) ** 2 / 2 + x * y, (x, 0, 1))
    a, b = (x**3 - x) / 6, x**3 / 6 - x / 2
    for y in (a, b):
        zero(sp.diff(y, x, 2) - x)
    assert J1(a) == R(-1, 90) and J1(b) == R(-1, 15) and sp.diff(b, x).subs(x, 1) == 0
    # A1(3)：(1)の最小化関数は自然境界条件を満たさない
    assert sp.diff(a, x).subs(x, 1) == R(1, 3)
    # A2(c)
    z = s * sp.sin(sp.pi * x / 4)
    zero(sp.integrate(sp.diff(z, x) ** 2 - z**2 + z**4, (x, 0, 4)) - (2 * s**2 * (sp.pi**2 / 16 - 1) + R(3, 2) * s**4))
    # A3
    T = sp.symbols("T", positive=True)
    S = sp.integrate((1 / T + t / T) ** 2 / 2, (t, 0, T))
    zero(S - (T**2 + 3 * T + 3) / (6 * T))
    assert sp.solve(sp.diff(S, T), T) == [sp.sqrt(3)]
    zero(S.subs(T, sp.sqrt(3)) - (3 + 2 * sp.sqrt(3)) / 6)
    assert f"{(3 + 2 * math.sqrt(3)) / 6:.3f}" == "1.077"
    # B1
    D, k = sp.symbols("D kappa", positive=True)
    u = 1 / k + (1 - x**2) / (2 * D)
    zero(-D * sp.diff(u, x, 2) - 1); zero(-D * sp.diff(u, x).subs(x, 1) - k * u.subs(x, 1))
    zero(sp.integrate(D * sp.diff(u, x) ** 2 / 2 - u, (x, 0, 1)) + k * u.subs(x, 1) ** 2 / 2 + (1 / k + 1 / (3 * D)) / 2)
    # B2
    y = 6 * x * (1 - x)
    assert sp.integrate(y, (x, 0, 1)) == 1 and sp.integrate(sp.diff(y, x) ** 2, (x, 0, 1)) == 12
    zz = y + s * x**2 * (1 - x) * (R(3, 5) - x)                 # 制約を満たす比べる関数：int x^2(1-x)(3/5-x)=0
    zero(sp.integrate(zz, (x, 0, 1)) - 1)
    zero(sp.integrate(sp.diff(zz, x) ** 2, (x, 0, 1)) - 12 - sp.integrate(sp.diff(zz - y, x) ** 2, (x, 0, 1)))
    y = 3 * x - R(3, 2) * x**2
    assert sp.integrate(y, (x, 0, 1)) == 1 and sp.integrate(sp.diff(y, x) ** 2, (x, 0, 1)) == 3 and sp.diff(y, x).subs(x, 1) == 0
    # B3
    c, Rr = sp.symbols("c R", positive=True)
    y = sp.sqrt(Rr**2 - (x - c) ** 2); yp = sp.diff(y, x); q = sp.sqrt(1 + yp**2)
    I1, I2 = 1 / (y * q), yp / q + x / (y * q)
    pt = {c: 0.3, Rr: 2.0}
    v1 = [float(I1.subs(pt).subs(x, w)) for w in (-1.0, 0.2, 1.5)]
    v2 = [float(I2.subs(pt).subs(x, w)) for w in (-1.0, 0.2, 1.5)]
    assert max(v1) - min(v1) < 1e-12 and max(v2) - min(v2) < 1e-12
    near(v1[0], 0.5); near(v2[0] / v1[0], 0.3)
    near(quad(lambda w: 1 / math.sin(w), math.pi / 4, 3 * math.pi / 4)[0], 2 * math.log(1 + math.sqrt(2)))
    # フィッシャー情報による長さ（mu, sigma）を直接に計算
    mu = lambda w: math.sqrt(2) * math.sqrt(2) * math.cos(w)
    L = quad(lambda w: math.sqrt((2 * math.sin(w)) ** 2 + 2 * (math.sqrt(2) * math.cos(w)) ** 2) / (math.sqrt(2) * math.sin(w)), math.pi / 4, 3 * math.pi / 4)[0]
    near(mu(math.pi / 4), math.sqrt(2)); near(L, 2 * math.sqrt(2) * math.log(1 + math.sqrt(2))); assert L < 2 * math.sqrt(2)
    # C1(1)：F=v^2-v^4+y^2+xy、停留する y=0 ではなく、F=v^2+y^2 の停留解 y=sinh x で極限を確かめる
    F = lambda X, Y, V: V * V + Y * Y
    y, dy = math.sinh, math.cosh
    xi, ze, w = 0.4, 0.8, 3.0
    Eexact = (w - dy(xi)) ** 2
    errs = []
    for h in (1e-2, 1e-3, 1e-4):
        ch = y(xi) + w * h - y(xi + h)
        i1 = quad(lambda X: F(X, y(xi) + w * (X - xi), w) - F(X, y(X), dy(X)), xi, xi + h, epsabs=1e-14)[0]
        i2 = quad(lambda X: F(X, y(X) + ch * (ze - X) / (ze - xi - h), dy(X) - ch / (ze - xi - h)) - F(X, y(X), dy(X)), xi + h, ze, epsabs=1e-14)[0]
        errs.append(abs((i1 + i2) / h - Eexact))
    assert errs[0] > errs[1] > errs[2] and errs[2] < 1e-2, errs
    # C3：D_pi は分割を細かくすると int y'^2 に近づく。ワイエルシュトラスの例の y_eps(eps)
    yy = lambda u: np.sin(3 * u) + u**2
    ex = quad(lambda u: (3 * math.cos(3 * u) + 2 * u) ** 2, 0, 1)[0]
    vals = []
    for N in (4, 16, 64, 256):
        g = np.linspace(0, 1, N + 1); vals.append(float(np.sum(np.diff(yy(g)) ** 2 / np.diff(g))))
    assert all(p < q for p, q in zip(vals[:-1], vals[1:])) and vals[-1] < ex and ex - vals[-1] < 1e-3
    near(math.sqrt(1 + 1e-4) * 0.01 / math.sqrt(2e-4), math.sqrt((1 + 1e-4) / 2), 1e-12)


def figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.integrate import cumulative_simpson
    plt.rcParams.update({"font.family": ["Yu Gothic", "sans-serif"], "mathtext.fontset": "cm",
                         "font.size": 9, "pdf.fonttype": 42})
    blue, org, red, green_ = "#1F4E79", "#B35C00", "#A12A2A", "#2E6B30"
    fig, ax = plt.subplots(1, 2, figsize=(6.5, 2.75), constrained_layout=True)
    for T0, col, ls in ((2, green_, "-"), (5, org, "-"), (12, blue, "-")):
        E = energy(T0)
        th = np.linspace(-14, 14, 4001)                       # u=-1/(1+e^-th) の逆向きの変数で両端を細かくとる
        u = -1 / (1 + np.exp(th))
        lo, hi = -1.0, 0.0
        ut = np.concatenate([[lo], u, [hi]])
        dens = 1 / np.sqrt(Up(ut) ** 2 + 2 * E)
        tt = np.concatenate([[0], np.cumsum(np.diff(ut) * (dens[1:] + dens[:-1]) / 2)])
        near(tt[-1], T0, 2e-2)
        ax[0].plot(tt, ut, ls, color=col, lw=3.4 if T0 == 12 else 1.8, label=f"$T={T0}$")
        if T0 == 12:
            t0 = np.interp(-1 / math.sqrt(2), ut, tt)
    g = np.linspace(0, 12, 400)
    ax[0].plot(g, -1 / np.sqrt(1 + np.exp(2 * (g - t0))), "--", color="#FFC861", lw=1.4, label=r"$\varphi_*$")
    ax[0].set_xlabel("$t$"); ax[0].set_yticks([-1, -0.5, 0]); ax[0].set_ylim(-1.05, 0.05)
    ax[0].set_title(r"(a) 最小の曲線 $\varphi(t)$", fontsize=9.5)
    ax[0].legend(fontsize=8.5, loc="lower right", frameon=False)
    Ts = np.linspace(0.9, 10, 60)
    lin = [quad(lambda v: 0.5 * (1 / a + Up(-1 + v / a)) ** 2, 0, a)[0] for a in Ts]
    ax[1].axhline(0.5, color="0.5", lw=1, ls=":")
    ax[1].plot(Ts, lin, "--", color=red, lw=1.6, label="一定の速さで進む曲線")
    ax[1].plot(Ts, [0.5 + excess(a) for a in Ts], color=blue, lw=2, label="最小値")
    ax[1].annotate(r"$2\Delta U=\frac{1}{2}$", (0.2, 0.462), fontsize=9, va="top")
    ax[1].set_xlim(0, 10); ax[1].set_ylim(0.35, 1.1); ax[1].set_xlabel("$T$"); ax[1].set_yticks([0.5, 0.75, 1])
    ax[1].set_title("(b) 作用", fontsize=9.5)
    ax[1].legend(fontsize=8.5, loc="upper right", frameon=False)
    out = HERE.parent / "figs" / "ch10_action.pdf"
    fig.savefig(out, metadata={"CreationDate": None})
    print("wrote figs/ch10_action.pdf")


if __name__ == "__main__":
    print("python", platform.python_version(), "numpy", np.__version__, "scipy", scipy.__version__, "sympy", sp.__version__)
    if len(sys.argv) > 1 and sys.argv[1] == "show":
        try:
            fw(show=True)
        except AssertionError as e:
            print("fw", e)
        entropy(show=True)
        sys.exit()
    body(); noether(); existence(); fw(); entropy(); exercises()
    if len(sys.argv) > 1 and sys.argv[1] == "figure":
        figure()
    print("all ok")
