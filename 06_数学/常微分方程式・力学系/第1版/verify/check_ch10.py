"""第10章「分岐」の本文と解答に出る数値・恒等式・反例を assert で確かめる。

使い方: python verify/check_ch10.py          （不一致があれば AssertionError で非0終了）
        python verify/check_ch10.py figure   （検算に加えて、図 figs/ch10_branch.pdf を作り直す）

乱数は使わない（乱数を使う実験は sim_ch10.py）。恒等式は sympy、軌道は scipy の DOP853 で調べる。
有限個の点と有限の時間で調べるだけなので、証明の代わりにはならない。
引用した中心多様体の定理は確かめていない。

数値実験（決定論的。比べる理論値と合否の基準は、計算の前に決めた）
  実験1 枝の追跡（x' = h + mu x - x^3、h=0.1、mu=1.5 の下の枝から出発）
        母数を 0.05 ずつ減らす方法：mu_c=0.4072 を過ぎたところで下の枝を失い、
        折り返しから先の不安定な枝（x_c<x<0）の点を1つも得ない。
        擬弧長法（刻み 0.05）：折り返しを1回だけ通り、不安定な枝を mu=1.5 まで追う。
        折り返しの位置の誤差が 1e-3 以下。残差は 1e-12 以下。
  実験2 ホップ分岐の半径（x' = mu x - y - x^3, y' = x）
        周期軌道が正の x 軸と交わる点の、sqrt(4mu/3) に対する相対誤差が
        mu=0.2,0.1,0.05,0.025 で単調に減り、mu=0.025 で 1e-3 以下。
        （減り方の次数は定理が述べていないので、合否に使わず、結果として記録する。）
  実験3 演習10.13：非対称な遺伝子の対の折り返しの曲線。
        |eta| / {nu^{3/2}/(3 sqrt 3)} が nu=0.1,0.01,0.001 で 1 に単調に近づき、nu=0.001 で差が 5% 以下。
        （基準は eta>0 の側について計算の前に決めた。eta<0 の側は後から加え、同じ基準を当てた。）
本文と解答に載せた数値は、printed() で、載せた桁の丸めの範囲で一致することを確かめる。
"""
import math
import pathlib
import platform
import sys
from decimal import Decimal

import numpy as np
import scipy
import sympy as sp
from scipy.integrate import quad, solve_ivp
from scipy.optimize import brentq, fsolve

x, y, mu, s, d, nu, u, v = sp.symbols("x y mu s d nu u v", real=True)


def zero(e):
    assert sp.simplify(e) == 0, e


def printed(val, text):
    """本文に載せた値 text（10進の文字列）と、計算値 val が、最後の桁の丸めの範囲で一致する"""
    exp = Decimal(text).as_tuple().exponent
    assert abs(val - float(text)) <= 0.5000001 * 10.0**exp, (val, text)


def at0(e, *vs):
    return sp.simplify(sp.diff(e, *vs).subs({x: 0, mu: 0}))


def l1(N1, N2, om):
    """式(10.13)：第1リヤプノフ係数"""
    D = lambda F, *w: sp.diff(F, *w).subs({x: 0, y: 0})
    return sp.simplify(
        (D(N1, x, x, x) + D(N1, x, y, y) + D(N2, x, x, y) + D(N2, y, y, y)) / 16
        + (D(N1, x, y) * (D(N1, x, x) + D(N1, y, y)) - D(N2, x, y) * (D(N2, x, x) + D(N2, y, y))
           - D(N1, x, x) * D(N2, x, x) + D(N1, y, y) * D(N2, y, y)) / (16 * om))


def l1_int(N1, N2, om):
    """式(10.9)：平均の積分から直接"""
    th, r = sp.symbols("theta r")
    c, si = sp.cos(th), sp.sin(th)
    sub = {x: r * c, y: r * si}
    n1, n2 = sp.expand(N1.subs(sub, simultaneous=True)), sp.expand(N2.subs(sub, simultaneous=True))
    A, B = sp.expand(c * n1 + si * n2), sp.expand(c * n2 - si * n1)
    A2, A3, B2 = A.coeff(r, 2), A.coeff(r, 3), B.coeff(r, 2)
    zero(sp.integrate(A2, (th, 0, 2 * sp.pi)))
    return sp.simplify(sp.integrate(sp.expand(A3 - A2 * B2 / om), (th, 0, 2 * sp.pi)) / (2 * sp.pi))


# ---------------------------------------------------------------- 10.1〜10.4節
def sec_1d():
    c = sp.symbols("c")
    f = x * (1 - x) - c
    pt = {x: sp.Rational(1, 2), c: sp.Rational(1, 4)}
    assert [f.subs(pt), f.diff(x).subs(pt), f.diff(c).subs(pt), f.diff(x, 2).subs(pt)] == [0, 0, -1, -2]
    # 例と反例で使う偏微分
    f = mu - x**2
    assert (at0(f, x), at0(f, mu), at0(f, x, x)) == (0, 1, -2)
    for f in (mu**2 - x**2, -mu**2 - x**2):
        assert (at0(f, x), at0(f, mu), at0(f, x, x)) == (0, 0, -2)
    f = mu**2 * x - x**2
    assert (at0(f, x, mu), at0(f, x, x)) == (0, -2)
    f = mu * x - x**5
    assert (at0(f, x, mu), at0(f, x, x, x)) == (1, 0)
    # 反例10.7：ピッチフォークの (H2) だけを外す
    f = mu**2 * x - x**3
    assert [f.subs(x, 0), at0(f, x), at0(f, x, x), at0(f, x, mu), at0(f, x, x, x)] == [0, 0, 0, 0, -6]
    zero(f.subs(x, mu)); zero(f.subs(x, -mu)); zero(f.diff(x).subs(x, 0) - mu**2)
    # 命題10.1：双曲型（鞍点）の近くで V が狭義に増える（遺伝子の対、k=3 の対角線の上の平衡点）
    rng = np.random.default_rng(10)
    q0 = brentq(lambda t: t * (1 + t * t) - 3, 0, 10)
    a0 = 2 * q0**2 / (1 + q0**2)
    lp, lm = -1 + a0, -1 - a0  # (1,-1) の向きと (1,1) の向き
    assert lp > 0 > lm
    for _ in range(2000):
        kv = 3 + rng.uniform(-0.01, 0.01)
        qk = brentq(lambda t: t * (1 + t * t) - kv, 0, 10)
        w = rng.uniform(-0.01, 0.01, 2)
        X, Y = qk + w[0], qk + w[1]
        F = np.array([kv / (1 + Y * Y) - X, kv / (1 + X * X) - Y])
        yy, zz = (w[0] - w[1]) / math.sqrt(2), (w[0] + w[1]) / math.sqrt(2)
        dy, dz = (F[0] - F[1]) / math.sqrt(2), (F[0] + F[1]) / math.sqrt(2)
        assert 2 * yy * dy / (2 * lp) - 2 * zz * dz / (2 * abs(lm)) >= 0.5 * (w @ w)
    # ピッチフォーク：f = x g の微分の関係
    p = sp.Function("p")
    ff = x * p(x)
    zero(ff.diff(x, 2).subs(x, 0).doit() - 2 * p(x).diff(x).subs(x, 0))
    zero(ff.diff(x, 3).subs(x, 0).doit() - 3 * p(x).diff(x, 2).subs(x, 0))


def sec_imperfect():
    h = sp.symbols("h", positive=True)
    M = x**2 - h / x
    f = h + mu * x - x**3
    zero(f.subs(mu, M))
    zero(f.diff(x).subs(mu, M) + x * M.diff(x))
    zero(f.diff(x).subs(mu, M) - (-2 * x**2 - h / x))
    for hv in (0.1, 0.02, 1.7):
        xc, mc = -(hv / 2) ** (1 / 3), 3 * (hv / 2) ** (2 / 3)
        assert abs(xc**2 - hv / xc - mc) < 1e-12 and abs(2 * xc**3 + hv) < 1e-12
        assert abs(4 * mc**3 - 27 * hv**2) < 1e-10
        for m in np.linspace(-2, 4, 41):
            r = np.roots([-1, 0, m, hv])
            r = np.sort(r[abs(r.imag) < 1e-7].real)
            assert len(r) == (3 if m > mc else 1)
            st = m - 3 * r**2 < 0
            assert list(st) == ([True, False, True] if m > mc else [True])
            assert r[-1] > 0 and (len(r) == 1 or (r[0] < xc < r[1] < 0))
    assert abs(3 * 0.05 ** (2 / 3) - 0.4072) < 5e-5 and abs(0.05 ** (1 / 3) - 0.3684) < 5e-5
    # カスプを mu 軸に接して通る道 h=H(mu)=mu^2(h0+h1 mu)：枝の上が 0 になるようにずらすと定理10.6 の仮定をみたす
    h0, h1, a1, a2, a3 = sp.symbols("h0 h1 a1 a2 a3")
    X = a1 * mu + a2 * mu**2 + a3 * mu**3
    eq = sp.expand(mu**2 * (h0 + h1 * mu) + mu * X - X**3)
    so = sp.solve([eq.coeff(mu, j) for j in (2, 3, 4)], [a1, a2, a3], dict=True)[0]
    X = X.subs(so)
    F = (mu - 3 * X**2) * x - 3 * X * x**2 - x**3
    H1 = h0 + h1 * mu
    zero(sp.expand(mu**2 * H1 + mu * (X + x) - (X + x) ** 3 - (mu**2 * H1 + mu * X - X**3) - F))
    assert [F.subs(x, 0), at0(F, x), at0(F, x, x), at0(F, x, mu), at0(F, x, x, x)] == [0, 0, 0, 1, -6]
    # 道 h=mu^2 と、横切る道 h=mu の平衡点の数と安定性（原点の近く）
    for H, m, st0 in ((lambda t: t * t, -0.01, [True]), (lambda t: t * t, 0.01, [True, False, True]),
                      (lambda t: t, -0.01, [True]), (lambda t: t, 0.01, [True])):
        r = np.roots([-1, 0, m, H(m)])
        r = np.sort(r[abs(r.imag) < 1e-9].real)
        assert [bool(b) for b in m - 3 * r**2 < 0] == st0, (m, r)


# ---------------------------------------------------------------- 10.5節
def sec_toggle():
    k = 2 + nu
    phi = lambda w: 1 / (1 + (1 + w) ** 2)
    ser = sp.series(phi(u), u, 0, 4).removeO()
    zero(ser - (sp.Rational(1, 2) - u / 2 + u**2 / 4))
    e = sp.symbols("e")
    X, Y = 1 + s + d, 1 + s - d
    dx = k * phi(s - d) - X
    dy = k * phi(s + d) - Y

    def upto(F, n):
        G = F.subs({s: e * s, d: e * d, nu: e * nu}, simultaneous=True)
        return sp.expand(sp.series(G, e, 0, n + 1).removeO().subs(e, 1))
    zero(upto((dx - dy) / 2, 3) - sp.expand(nu * d / 2 - (1 + nu / 2) * s * d))
    zero(upto((dx + dy) / 2, 3) - sp.expand(nu / 2 - (2 + nu / 2) * s + (sp.Rational(1, 2) + nu / 4) * (s**2 + d**2)))
    # 中心多様体の2次の項と帰着した方程式
    zero(-2 * (d**2 / 4 - 3 * nu**2 / 64) - nu / 2 * nu / 4 + (nu**2 / 16 + d**2) / 2)
    red = sp.expand((nu * d / 2 - (1 + nu / 2) * s * d).subs(s, nu / 4 + d**2 / 4 - 3 * nu**2 / 64))
    assert red.coeff(nu, 0) == -d**3 / 4 and red.coeff(nu, 1).coeff(d, 1) == sp.Rational(1, 4)
    # 厳密な平衡点と固有値
    for kv in (1.0, 1.9, 2.1, 3.0, 5.0):
        J = lambda a, b: np.array([[-1, -2 * kv * b / (1 + b * b) ** 2], [-2 * kv * a / (1 + a * a) ** 2, -1]])
        q = brentq(lambda t: t * (1 + t * t) - kv, 0, 10)
        ev = np.sort(np.linalg.eigvals(J(q, q)).real)
        assert np.allclose(ev, [-1 - 2 * q * q / (1 + q * q), (q * q - 1) / (q * q + 1)])
        if kv > 2:
            a = (kv + math.sqrt(kv * kv - 4)) / 2
            b = 1 / a
            assert abs(kv / (1 + b * b) - a) < 1e-12 and abs(kv / (1 + a * a) - b) < 1e-12
            assert np.allclose(np.sort(np.linalg.eigvals(J(a, b)).real), [-1 - 2 / kv, -1 + 2 / kv])
            n = kv - 2
            assert abs((a - b) / 2 - math.sqrt(n + n * n / 4)) < 1e-12


# ---------------------------------------------------------------- 10.6節
def sec_hopf():
    # 一般の2次・3次の係数で、積分(10.9)と公式(10.13)と複素係数の式(10.12)が一致する
    om = sp.symbols("omega", positive=True)
    p = sp.symbols("p0:14", real=True)
    mons = [x**2, x * y, y**2, x**3, x**2 * y, x * y**2, y**3]
    N1 = sum(ci * m for ci, m in zip(p[:7], mons))
    N2 = sum(ci * m for ci, m in zip(p[7:], mons))
    a1 = sp.expand(l1(N1, N2, om))
    zero(a1 - sp.expand(l1_int(N1, N2, om)))
    N = N1 + sp.I * N2
    dz = lambda F: (F.diff(x) - sp.I * F.diff(y)) / 2
    db = lambda F: (F.diff(x) + sp.I * F.diff(y)) / 2
    o = {x: 0, y: 0}
    c20, c11, c21 = dz(dz(N)).subs(o), db(dz(N)).subs(o), db(dz(dz(N))).subs(o)
    ac = sp.re(sp.expand(c21)) / 2 - sp.im(sp.expand(c20 * c11)) / (2 * om)
    zero(sp.expand(a1 - ac))
    # 文献の l1 = Re(i c20 c11 + om c21)/(2 om^2) と a = om l1
    zero(sp.expand(sp.re(sp.expand(sp.I * c20 * c11 + om * c21)) / (2 * om) - a1))
    # 文献の例 x'=-y, y'=x-x^2-xy-y^2 で l1=-1/4
    assert l1(0 * x, -x**2 - x * y - y**2, 1) == -sp.Rational(1, 4)
    # 例題10.2
    assert l1(-x**3, 0 * x, 1) == l1_int(-x**3, 0 * x, 1) == -sp.Rational(3, 8)
    # 反例
    assert l1(-x * (x**2 + y**2), -y * (x**2 + y**2), 1) == -1
    # 基底 (e,Je)
    m = sp.symbols("m")
    A = sp.Matrix([[m, -1], [1, 0]])
    al, w = m / 2, sp.sqrt(1 - m**2 / 4)
    J = (A - al * sp.eye(2)) / w
    T = sp.Matrix.hstack(sp.Matrix([1, 0]), J * sp.Matrix([1, 0]))
    assert sp.simplify(J * J + sp.eye(2)) == sp.zeros(2) and T.subs(m, 0) == sp.eye(2)
    assert sp.simplify(T.inv() * A * T - sp.Matrix([[al, -w], [w, al]])) == sp.zeros(2)


def cycle(m):
    """周期軌道：(周期, 正の x 軸との交点, 距離の最小, 最大)。真上の向きに横切る点の写像をくり返す"""
    F = lambda t, z: [m * z[0] - z[1] - z[0] ** 3, z[0]]
    ev = lambda t, z: z[1]
    ev.direction = 1
    kw = dict(method="DOP853", rtol=1e-11, atol=1e-13)
    z = solve_ivp(F, (0, 40 / m), [math.sqrt(4 * m / 3), 0.0], **kw).y[:, -1]
    sol = solve_ivp(F, (0, 20), z, events=ev, dense_output=True, **kw)
    t0, t1 = sol.t_events[0][:2]
    p0, p1 = sol.y_events[0][0][0], sol.y_events[0][1][0]
    assert abs(p0 - p1) < 1e-9
    r = np.hypot(*sol.sol(np.linspace(t0, t1, 8001)))
    return t1 - t0, p0, r.min(), r.max()


def exp2():
    err, spread, rows = [], [], {}
    for m in (0.2, 0.1, 0.05, 0.025):
        T, r, lo, hi = cycle(m)
        R = math.sqrt(4 * m / 3)
        err.append(abs(r / R - 1))
        spread.append((hi - lo) / R / 2)
        rows[m] = (r, R, lo / R - 1, hi / R - 1)
        print(f"   mu={m}: r={r:.5f} theory={R:.5f} rel.err={err[-1]:.2e} min/R-1={lo/R-1:+.2e} max/R-1={hi/R-1:+.2e} T={T:.4f}")
    assert all(b < a for a, b in zip(err, err[1:])) and err[-1] < 1e-3
    for v0, t0 in zip(err, ("2.0e-3", "5.0e-4", "1.3e-4", "3.1e-5")):
        printed(v0, t0)
    printed(rows[0.05][0], "0.25817"); printed(rows[0.05][1], "0.25820")
    printed(100 * rows[0.05][2], "-0.53"); printed(100 * rows[0.05][3], "0.55")
    print("   order:", np.round(np.log2(np.array(err[:-1]) / err[1:]), 2), "spread order:", np.round(np.log2(np.array(spread[:-1]) / spread[1:]), 2))
    # mu<0 と平均化の向き：mu=-0.05 では原点に近づく
    F = lambda t, z: [-0.05 * z[0] - z[1] - z[0] ** 3, z[0]]
    assert np.hypot(*solve_ivp(F, (0, 400), [0.5, 0], rtol=1e-9, atol=1e-12).y[:, -1]) < 1e-3


# ---------------------------------------------------------------- 10.7節
H = 0.1


def newton1(xx, m, tol=1e-13, nmax=100):
    for i in range(nmax):
        f = H + m * xx - xx**3
        if abs(f) < tol:
            return xx, i
        xx -= f / (m - 3 * xx**2)
    return math.nan, nmax


def naive(dm=0.05):
    x0 = brentq(lambda t: H + 1.5 * t - t**3, -3, -math.sqrt(1.5 / 3) - 1e-9)
    out, xx = [], x0
    for m in np.round(np.arange(1.5, -0.5 - 1e-9, -dm), 10):
        new, it = newton1(xx, m)
        out.append((m, new, it))
        if not math.isnan(new):  # 収束しなければ、最後に得た解を次の初期値に使う
            xx = new
    return np.array(out)


def arclength(ds=0.05, n=200):
    x0 = brentq(lambda t: H + 1.5 * t - t**3, -3, -math.sqrt(1.5 / 3) - 1e-9)
    p, tau = np.array([x0, 1.5]), np.array([0.0, -1.0])
    pts, taus = [p], []
    for _ in range(n):
        g = np.array([p[1] - 3 * p[0] ** 2, p[0]])
        t = np.array([-g[1], g[0]]) / np.linalg.norm(g)
        t = t if t @ tau > 0 else -t
        taus.append(t)
        q = p + ds * t
        for _ in range(30):
            r = np.array([H + q[1] * q[0] - q[0] ** 3, t @ (q - p) - ds])
            if abs(r).max() < 1e-14:
                break
            J = np.array([[q[1] - 3 * q[0] ** 2, q[0]], t])
            q = q - np.linalg.solve(J, r)
        assert abs(H + q[1] * q[0] - q[0] ** 3) < 1e-12
        # 命題10.12：出発点でのヤコビ行列式の絶対値は |grad f|
        assert abs(abs(np.linalg.det(np.array([g, t]))) - np.linalg.norm(g)) < 1e-12
        p, tau = q, t
        pts.append(p)
        if p[1] > 1.5:
            break
    return np.array(pts), np.array(taus)


def exp1():
    mc, xc = 3 * (H / 2) ** (2 / 3), -((H / 2) ** (1 / 3))
    na = naive()
    ok = na[:, 1] < xc
    print("   naive around the fold (mu, x, iterations):", [tuple(np.round(r, 4)) for r in na[20:34]])
    assert np.all(ok[na[:, 0] > mc]) and not np.any(ok[na[:, 0] < mc])
    assert not np.any((na[:, 1] > xc) & (na[:, 1] < 0))
    row = {round(r[0], 2): r for r in na}
    assert row[0.45][1] < xc and math.isnan(row[0.4][1]) and row[0.4][2] == 100 and row[0.35][2] == 27
    printed(row[0.45][1], "-0.500"); printed(row[0.35][1], "0.702")
    assert np.all(na[na[:, 0] < 0.36][:, 1] > 0)  # その先は上の枝
    pts, taus = arclength()
    flips = np.nonzero(taus[:-1, 1] * taus[1:, 1] < 0)[0]
    assert len(flips) == 1 and pts[-1, 1] > 1.5 and xc < pts[-1, 0] < 0
    i = flips[0]
    w = taus[i, 1] / (taus[i, 1] - taus[i + 1, 1])
    # 接線の mu 成分が 0 になる x を補間し、枝の上の mu を求める
    xf = pts[i, 0] + w * (pts[i + 1, 0] - pts[i, 0])
    mf = xf**2 - H / xf
    print(f"   fold: interpolated x={xf:.5f} mu={mf:.6f}, exact x={xc:.5f} mu={mc:.6f}, diff={mf-mc:.1e}, points={len(pts)}")
    assert abs(mf - mc) < 1e-3  # 計算の前に決めた基準
    assert abs(mf - mc) < 3e-6  # 本文に載せた値
    return na, pts


# ---------------------------------------------------------------- 囲み
def exit_time(e, sg):
    """dX=(X^2-e)dt+sg dW が -sqrt(e) から +無限大に着くまでの平均時間（2重の積分）"""
    a, r = 2 / sg**2, math.sqrt(e)
    U = lambda t: e * t - t**3 / 3

    def inner(w):
        lo = min(-r, w) - 6
        pts = sorted(p for p in (-r, r, w - 10 / (a * max(w * w - e, 1))) if lo < p < w)
        return quad(lambda t: math.exp(a * (U(w) - U(t))), lo, w, points=pts or None, limit=400, epsabs=1e-13, epsrel=1e-10)[0]
    near = quad(inner, -r, 5, points=[r], limit=400, epsrel=1e-9)[0]
    far = quad(lambda t: inner(1 / t) / t**2, 1 / 30, 1 / 5, limit=200, epsrel=1e-7)[0]
    return a * (near + far) + 1 / 30  # 30 より先は、雑音を無視して 1/30


def sec_noise():
    for sg, b, rat in ((0.5, "10.7", "1.030"), (0.4, "16.7", "1.018"), (0.3, "29.6", "1.010")):
        ex = 8 / (3 * sg**2)
        printed(ex, b)
        printed(exit_time(1.0, sg) / (math.pi * math.exp(ex)), rat)
    e = sp.symbols("e", positive=True)
    U = e * x - x**3 / 3
    zero(U.subs(x, sp.sqrt(e)) - U.subs(x, -sp.sqrt(e)) - sp.Rational(4, 3) * e ** sp.Rational(3, 2))
    zero(U.diff(x, 2).subs(x, -sp.sqrt(e)) - 2 * sp.sqrt(e))
    # クラマースの前の因子 2 pi/sqrt(U''|U''|) = pi/sqrt(e)
    zero(2 * sp.pi / sp.sqrt(4 * e) - sp.pi / sp.sqrt(e))
    assert abs(quad(lambda t: 1 / (t * t + 0.07), -np.inf, np.inf)[0] - math.pi / math.sqrt(0.07)) < 1e-9
    # 乗法的雑音の定常密度：確率流 0 と峰の数
    sg = sp.symbols("sigma", positive=True)
    w = x * (1 - x)
    p = w**-2 * sp.exp(-1 / (sg**2 * w))
    zero(sp.simplify(((sp.Rational(1, 2) - x) * p - (sg**2 * w**2 * p).diff(x) / 2) / p))
    g = np.linspace(1e-3, 1 - 1e-3, 200001)[1:-1]
    for s2, n in ((0.5, 1), (1.0, 1), (1.9, 1), (2.2, 2), (4.0, 2), (9.0, 2)):
        lp = -2 * np.log(g * (1 - g)) - 1 / (s2 * g * (1 - g))
        pk = (lp[1:-1] > lp[:-2]) & (lp[1:-1] >= lp[2:])
        assert pk.sum() == n, (s2, pk.sum())
        assert np.isfinite(quad(lambda t: math.exp(-2 * math.log(t * (1 - t)) - 1 / (s2 * t * (1 - t))), 1e-9, 1 - 1e-9, points=[0.5])[0])


# ---------------------------------------------------------------- 解答
def ans_a():
    f = mu + 1 + x - sp.exp(x)
    assert [f.subs({x: 0, mu: 0}), at0(f, x), at0(f, mu), at0(f, x, x)] == [0, 0, 1, -1]
    f = (1 + mu) * x + 1 - sp.exp(x)
    assert [sp.simplify(f.subs(x, 0)), at0(f, x), at0(f, x, mu), at0(f, x, x)] == [0, 0, 1, -1]
    f = (1 + mu) * sp.tanh(x) - x
    assert [f.subs(x, 0), at0(f, x), at0(f, x, x), at0(f, x, mu), at0(f, x, x, x)] == [0, 0, 0, 1, -2]
    m = 1e-4
    a = brentq(lambda t: m + 1 + t - math.exp(t), 1e-6, 1)
    b = brentq(lambda t: (1 + m) * t - math.expm1(t), 1e-6, 1)
    c = brentq(lambda t: (1 + m) * math.tanh(t) - t, 1e-4, 1)
    assert abs(a / math.sqrt(2 * m) - 1) < 1e-2 and abs(b / (2 * m) - 1) < 1e-2 and abs(c / math.sqrt(3 * m) - 1) < 1e-2
    # A2：x'=-y, y'=x+(mu-x^2)y
    assert l1(0 * x, -x**2 * y, 1) == -sp.Rational(1, 8)
    F = lambda t, z: [-z[1], z[0] + (0.01 - z[0] ** 2) * z[1]]
    sol = solve_ivp(F, (0, 3000), [0.2, 0], rtol=1e-10, atol=1e-12, dense_output=True)
    assert abs(np.abs(sol.sol(np.linspace(2990, 3000, 20001))[0]).max() / 0.2 - 1) < 2e-3
    # A3
    for e in (1e-2, 1e-3, 1e-4):
        T = 2 / math.sqrt(e) * math.atan(1 / math.sqrt(e))
        assert abs(quad(lambda t: 1 / (t * t + e), -1, 1, points=[0])[0] / T - 1) < 1e-9
        assert abs(T - (math.pi / math.sqrt(e) - 2)) < e


def ans_b():
    # B1
    m = 2 / (3 * math.sqrt(3))
    assert abs(m - 0.3849) < 5e-5
    r = np.sort(np.roots([-1, 0, 1, m]).real)
    assert np.allclose(r, [-1 / math.sqrt(3), -1 / math.sqrt(3), 2 / math.sqrt(3)], atol=1e-6)
    zero((x**3 - x).subs(x, -1 / sp.sqrt(3)) - 2 / (3 * sp.sqrt(3)))
    # B2
    for h, mm in ((-0.3, 1.0), (-0.3, 1.2), (0.3, 0.0)):
        D = mm**2 + 4 * h
        assert (D >= 0) == (abs(mm) >= 2 * math.sqrt(max(-h, 0)))
    f = lambda xx, h, mm: h + mm * xx - xx * xx
    for sg in (1, -1):
        mm = sg * 2 * math.sqrt(0.3)
        assert abs(f(mm / 2, -0.3, mm)) < 1e-12
    # B3
    f = mu * x + x**3 - x**5
    assert (at0(f, x, mu), at0(f, x, x, x)) == (1, 6)
    pt = {x: 1 / sp.sqrt(2), mu: -sp.Rational(1, 4)}
    zero(f.subs(pt)); zero(f.diff(x).subs(pt))
    zero(f.diff(x, 2).subs(pt) + 4 / sp.sqrt(2))
    zero(sp.expand(f.subs(mu, -sp.Rational(1, 4)) + x * (x**2 - sp.Rational(1, 2)) ** 2))
    for mm, cnt in ((-0.3, 0), (-0.2, 4), (0.0, 2), (0.5, 2)):  # x が 0 でない平衡点の数
        sq = [(1 + t * math.sqrt(1 + 4 * mm)) / 2 for t in (1, -1)] if mm >= -0.25 else []
        assert 2 * sum(t > 0 for t in sq) == cnt
    xs = sp.symbols("xs")
    zero((mu + 3 * xs**2 - 5 * xs**4).subs(mu, xs**4 - xs**2) - 2 * xs**2 * (1 - 2 * xs**2))
    # B4
    S, I, b, rho, w = sp.symbols("S I beta rho w", positive=True)
    f1, f2 = 1 - S - b * S * I, b * S * I - (1 + rho) * I
    eq = {S: (1 + rho) / b, I: (b - 1 - rho) / (b * (1 + rho))}
    zero(f1.subs(eq)); zero(f2.subs(eq))
    assert [sp.simplify(eq[t].subs(b, 1 + rho)) for t in (S, I)] == [1, 0]  # 端点 beta=1+rho
    J = sp.Matrix([f1, f2]).jacobian([S, I])
    Je = J.subs(eq)
    zero(Je.trace() + b / (1 + rho)); zero(Je.det() - (b - 1 - rho))
    J0 = J.subs({S: 1, I: 0, b: 1 + rho})
    assert set(J0.eigenvals()) == {0, -1}
    c = 1 + rho
    n = sp.symbols("n")
    sv = w - c * I
    dw = (f1 + c * f2).subs({S: 1 + sv, b: c + n}, simultaneous=True)
    e = sp.symbols("e")
    low = sp.series(sp.expand(dw.subs({w: e * w, I: e * I, n: e * n}, simultaneous=True)), e, 0, 2).removeO()
    zero(low - (-e * w))
    dI = f2.subs({S: 1 + sv, b: c + n}, simultaneous=True).subs(w, 0)
    low = sp.series(sp.expand(dI.subs({I: e * I, n: e * n}, simultaneous=True)), e, 0, 3).removeO()
    zero(low - e**2 * (n * I - c**2 * I**2))
    # B5
    p, q = sp.symbols("p q")
    assert sp.expand(l1(p * x**2 - x**3, q * x**2, 1) + (3 + 2 * p * q) / 8) == 0
    X, Y = 1 + u, 2 + v
    F, G = 1 - 3 * X + X**2 * Y, 2 * X - X**2 * Y
    zero(sp.expand(F - (u + v + 2 * u**2 + 2 * u * v + u**2 * v)))
    vv = -x - y
    zero(sp.expand(F.subs({u: x, v: vv}, simultaneous=True) - (-y - 2 * x * y - x**3 - x**2 * y)))
    zero(sp.expand(-(F + G).subs({u: x, v: vv}, simultaneous=True) - x))
    assert l1(-2 * x * y - x**3 - x**2 * y, 0 * x, 1) == -sp.Rational(3, 8)
    # 数値：b=2.02 で交点の振幅 sqrt((b-2)/2/(3/8))
    B = 2.02
    Fn = lambda t, z: [1 - (B + 1) * z[0] + z[0] ** 2 * z[1], B * z[0] - z[0] ** 2 * z[1]]
    sol = solve_ivp(Fn, (0, 2500), [1.1, 2.0], method="DOP853", rtol=1e-10, atol=1e-12, dense_output=True)
    z = sol.sol(np.linspace(2480, 2500, 40001))
    amp = (z[0].max() - z[0].min()) / 2
    assert abs(amp / math.sqrt(8 * 0.01 / 3) - 1) < 0.03, amp


def ans_c():
    # C1 (5)
    m = sp.symbols("m", positive=True)
    g = x**2 / (1 + x**2)
    J = sp.Matrix([[-m, 1], [g.diff(x), -1]]).subs({x: 1, m: sp.Rational(1, 2)})
    vv, ww = sp.Matrix([1, sp.Rational(1, 2)]), sp.Rational(2, 3) * sp.Matrix([1, 1])
    assert J * vv == sp.zeros(2, 1) and (ww.T * J) == sp.zeros(1, 2) and (ww.T * vv)[0] == 1
    assert g.diff(x, 2).subs(x, 1) == -sp.Rational(1, 2)
    b, c = ww[0] * (-1), ww[1] * g.diff(x, 2).subs(x, 1)
    assert (b, c) == (-sp.Rational(2, 3), -sp.Rational(1, 3)) and J.trace() == -sp.Rational(3, 2)
    zero(sp.series((1 + s) / (1 + (1 + s) ** 2), s, 0, 3).removeO() - (sp.Rational(1, 2) - s**2 / 4))
    # C2：sqrt(mu) T -> pi/sqrt(bc)。例 f = 2 mu + 3x^2 + x^3/2 + mu x
    for mm, tol in ((1e-4, 3e-2), (1e-6, 3e-3)):
        T = quad(lambda t: 1 / (2 * mm + 3 * t * t + t**3 / 2 + mm * t), -1, 1, points=[-1e-2, 0, 1e-2], limit=500)[0]
        assert abs(math.sqrt(mm) * T * math.sqrt(6) / math.pi - 1) < tol
    assert abs(quad(lambda t: 1 / (1 + t**4), -np.inf, np.inf)[0] - math.pi / math.sqrt(2)) < 1e-9
    T = quad(lambda t: 1 / (1e-8 + t**4), -1, 1, points=[-0.05, 0, 0.05], limit=500)[0]
    assert abs(1e-6 * T / (math.pi / math.sqrt(2)) - 1) < 1e-3
    # C3
    q, k, n = sp.symbols("q k n", positive=True)
    ph = k / (1 + q**n)
    Sch = ph.diff(q, 3) / ph.diff(q) - sp.Rational(3, 2) * (ph.diff(q, 2) / ph.diff(q)) ** 2
    zero(sp.simplify(Sch + (n**2 - 1) / (2 * q**2)))
    f1, f2, f3, e, z2 = sp.symbols("f1 f2 f3 e z2")
    P = lambda t: f1 * t + f2 * t**2 / 2 + f3 * t**3 / 6
    dd = sp.expand((-d - (P(s + d) - P(s - d)) / 2).subs(f1, -1))
    ds = sp.expand((-s + (P(s + d) + P(s - d)) / 2).subs(f1, -1))
    zero(ds.subs(s, z2 * d**2).coeff(d, 2) - (-2 * z2 + f2 / 2))
    zero(dd.subs(s, f2 * d**2 / 4).expand().coeff(d, 3) - (-f3 - sp.Rational(3, 2) * f2**2) / 6)
    assert ds.subs(s, z2 * d**2).expand().coeff(d, 3) == 0  # 残りは O(d^4)
    for nv in (1.3, 2.0, 3.0, 6.0):
        qc = (nv - 1) ** (-1 / nv)
        kc = nv * (nv - 1) ** (-1 - 1 / nv)
        assert abs(qc * (1 + qc**nv) - kc) < 1e-12
        assert abs(kc * nv * qc ** (nv - 1) / (1 + qc**nv) ** 2 - 1) < 1e-12
        # 分岐の直後に非対称な平衡点がある
        kk = kc * 1.002
        g = lambda a: kk / (1 + (kk / (1 + a**nv)) ** nv) - a
        qs = brentq(lambda t: t * (1 + t**nv) - kk, 1e-6, 50)
        gr = np.linspace(qs * 0.8, qs * 1.2, 40002)
        sgn = np.sign([g(t) for t in gr])
        assert (np.diff(sgn) != 0).sum() == 3, nv
    assert abs(2 * (2 - 1) ** (-1.5) - 2) < 1e-15 and sp.simplify(Sch.subs({n: 2, q: 1}) + sp.Rational(3, 2)) == 0


def fold_eta(nv, side=1):
    """演習10.13：k=2+nv で、平衡点かつヤコビ行列式 0 となる (x,y,eta)（side は eta の符号）"""
    k = 2 + nv

    def G(z):
        a, b, et = z
        return [k * (1 + et) / (1 + b * b) - a, k / (1 + a * a) - b,
                1 - (2 * k * (1 + et) * b / (1 + b * b) ** 2) * (2 * k * a / (1 + a * a) ** 2)]
    dc = -side * math.sqrt(nv / 3)
    et = side * nv**1.5 / (3 * math.sqrt(3))
    z, info, ier, _ = fsolve(G, [1 + nv / 4 + dc, 1 + nv / 4 - dc, et], xtol=1e-13, full_output=True)
    assert max(abs(np.array(G(z)))) < 1e-11 and z[2] * side > 0, (ier, G(z))
    return z


def exp3():
    table = {1: (("6.388e-3", "1.050"), ("1.972e-4", "1.025"), ("6.139e-6", "1.009")),
             -1: (("-5.317e-3", "0.874"), ("-1.861e-4", "0.967"), ("-6.028e-6", "0.990"))}
    for side, tab in table.items():
        rat = []
        for nv, (te, tr) in zip((0.1, 0.01, 0.001), tab):
            z = fold_eta(nv, side)
            rat.append(abs(z[2]) / (nv**1.5 / (3 * math.sqrt(3))))
            print(f"   nu={nv}: eta={z[2]:.6e} ratio={rat[-1]:.4f} (x,y)=({z[0]:.4f},{z[1]:.4f})")
            printed(z[2], te); printed(rat[-1], tr)
        e = np.abs(np.array(rat) - 1)
        assert e[0] > e[1] > e[2] and e[2] < 0.05
    # (2) eta=0.02 の折り返しの k と、平衡点の数
    nf = brentq(lambda n: fold_eta(n)[2] - 0.02, 0.05, 0.6)
    print(f"   eta=0.02: fold at k={2+nf:.4f}; leading-order nu={(0.02*3*math.sqrt(3))**(2/3):.4f}")
    printed(2 + nf, "2.2146"); printed((0.02 * 3 * math.sqrt(3)) ** (2 / 3), "0.2210")
    for kv, cnt in ((2 + nf - 0.02, 1), (2 + nf + 0.02, 3)):
        g = lambda a: kv * 1.02 / (1 + (kv / (1 + a * a)) ** 2) - a
        sgn = np.sign([g(t) for t in np.linspace(0.05, 4, 200001)])
        assert (np.diff(sgn) != 0).sum() == cnt
    # 擬弧長法で上の枝・下の枝を追う（下の枝：折り返し1回、上の枝：0回）
    F = lambda z: np.array([z[2] * 1.02 / (1 + z[1] ** 2) - z[0], z[2] / (1 + z[0] ** 2) - z[1]])

    def DF(z):
        a, b, k = z
        return np.array([[-1, -2 * k * 1.02 * b / (1 + b * b) ** 2, 1.02 / (1 + b * b)],
                         [-2 * k * a / (1 + a * a) ** 2, -1, 1 / (1 + a * a)]])
    for start, nfold in (([0.4, 2.6, 3.0], 1), ([2.6, 0.4, 3.0], 0)):
        z = np.array(start)
        z[:2] = fsolve(lambda q: F([q[0], q[1], 3.0]), z[:2], xtol=1e-13)
        tau, flips, kmin = np.array([0, 0, -1.0]), 0, 3.0
        for _ in range(2000):
            t = np.linalg.svd(DF(z))[2][-1]
            t = t if t @ tau > 0 else -t
            flips += t[2] * tau[2] < 0
            q = z + 0.02 * t
            for _ in range(20):
                q = q - np.linalg.solve(np.vstack([DF(q), t]), np.append(F(q), t @ (q - z) - 0.02))
            assert abs(F(q)).max() < 1e-11
            z, tau, kmin = q, t, min(kmin, q[2])
            if z[2] > 3.0 or z[2] < 0.5:
                break
        assert flips == nfold, (start, flips)
        if nfold:
            assert abs(kmin - 2 - nf) < 1e-3
    # (4) 平衡点は3個を超えない：合成の S の式と、無作為な組での符号変化の数（証明の代わりではない）
    p1, p2 = sp.Function("p1"), sp.Function("p2")
    Sch = lambda F, t: F.diff(t, 3) / F.diff(t) - sp.Rational(3, 2) * (F.diff(t, 2) / F.diff(t)) ** 2
    A1, A2, A3 = sp.symbols("A1 A2 A3", nonzero=True)
    B1, B2, B3 = sp.symbols("B1 B2 B3", nonzero=True)
    # p1, p2 を3次の多項式で代表させ、x=0（p2(0)=0）で比べれば、3階までの微分の一般の恒等式になる
    P2 = B1 * x + B2 * x**2 / 2 + B3 * x**3 / 6
    P1 = lambda t: A1 * t + A2 * t**2 / 2 + A3 * t**3 / 6
    zero((Sch(sp.expand(P1(P2)), x) - Sch(P1(x), x) * B1**2 - Sch(P2, x)).subs(x, 0))
    rng = np.random.default_rng(20261224)
    lx = np.linspace(-14, 14, 20001)
    most = 0
    for _ in range(3000):
        n1, n2 = rng.uniform(1.01, 8, 2)
        k1, k2 = np.exp(rng.uniform(-2, 4, 2))
        lg = np.log(k1) - np.logaddexp(0, n1 * (np.log(k2) - np.logaddexp(0, n2 * lx)))  # log g(e^lx)
        most = max(most, int((np.diff(np.sign(lg - lx)) != 0).sum()))
    print("   largest number of equilibria found:", most)
    assert most == 3


def figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": ["Yu Gothic", "sans-serif"], "mathtext.fontset": "cm",
                         "font.size": 10, "pdf.fonttype": 42})
    blue, org, red = "#1F4E79", "#B35C00", "#A12A2A"
    na, pts = naive(), arclength()[0]
    fig, ax = plt.subplots(1, 2, figsize=(7.6, 2.9), constrained_layout=True)
    a = ax[0]
    xc = -((H / 2) ** (1 / 3))
    for lo, hi, ls in ((0.05, 1.4, "-"), (-1.4, xc, "-"), (xc, -0.05, (0, (4, 2)))):
        g = np.linspace(lo, hi, 400)
        a.plot(g * g - H / g, g, color="0.45", ls=ls, lw=1.3)
    a.plot(pts[::2, 1], pts[::2, 0], "o", ms=2.4, color=blue, label="擬弧長法")
    a.plot(na[:, 0], na[:, 1], "x", ms=4.5, mew=1.1, color=red, label="$\\mu$を減らす方法")
    i = int(np.nonzero(na[:, 1] > 0)[0][0])
    j = int(np.nonzero(na[:, 1] < 0)[0][-1])
    a.annotate("", xy=(na[i, 0], na[i, 1] - 0.05), xytext=(na[j, 0], na[j, 1] + 0.06),
               arrowprops=dict(arrowstyle="->", color=red, lw=1.2))
    a.set(xlabel="$\\mu$", ylabel="$x$", xlim=(-0.55, 1.6), ylim=(-1.4, 1.4))
    a.legend(loc="upper left", fontsize=9, frameon=False)
    b = ax[1]
    ms = np.linspace(0, 0.42, 200)
    b.plot(ms, np.sqrt(4 * ms / 3), color="0.45", lw=1.2, label="理論値 $\\sqrt{4\\mu/3}$")
    mm = np.array([0.025, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4])
    cy = np.array([cycle(m) for m in mm])
    b.vlines(mm, cy[:, 2], cy[:, 3], color=org, lw=1.6, label="原点からの距離の範囲")
    b.plot(mm, cy[:, 1], "o", ms=4, color=blue, label="正の$x$軸との交点")
    b.set(xlabel="$\\mu$", ylabel="半径", xlim=(0, 0.42), ylim=(0, 0.82))
    b.legend(loc="lower right", fontsize=9, frameon=False)
    for q in ax:
        q.spines[["top", "right"]].set_visible(False)
        q.grid(alpha=0.25, lw=0.5)
    out = pathlib.Path(__file__).resolve().parent.parent / "figs" / "ch10_branch.pdf"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, metadata={"CreationDate": None})
    print("wrote figs/ch10_branch.pdf")


if __name__ == "__main__":
    print("python", platform.python_version(), "numpy", np.__version__, "scipy", scipy.__version__, "sympy", sp.__version__)
    for fn in (sec_1d, sec_imperfect, sec_toggle, sec_hopf, exp1, exp2, sec_noise, ans_a, ans_b, ans_c, exp3):
        fn()
        print("ok", fn.__name__)
    if len(sys.argv) > 1 and sys.argv[1] == "figure":
        figure()
