"""第8章「線形化と不変多様体」の本文と解答に出る数値・恒等式・反例を assert で確かめる。

使い方: python verify/check_ch08.py          （不一致があれば AssertionError で非0終了）
        python verify/check_ch08.py figure   （検算に加えて、図 figs/ch08_manifold.pdf を作り直す）

乱数は使わない（sim_ch08.py はない）。恒等式は sympy、軌道は scipy の DOP853 で調べる。
有限個の点と有限の時間で調べるだけなので、証明の代わりにはならない。
引用した定理（ハートマン・グロブマン、中心多様体の存在・帰着・近似、安定多様体の滑らかさ）は確かめていない。

数値実験（決定論的。比べる理論値と合否の基準は、計算の前に決めた）
  実験1 中心多様体の近似の誤差の次数（例題8.1 の a=0：x'=-xy, y'=-y+x^2+y^2）
        基準の曲線は (0.5,0.25) から出た軌道（DOP853、rtol=1e-13、atol=1e-18）。
        近似 x^2、x^2+3x^4、x^2+3x^4+24x^6 の誤差の次数（x=0.1,0.05,0.025 の隣どうしの比から）が
        4、6、8 から ±0.2 以内。
        補足：出発点を (0.5,0) に替えた軌道との差が、x=0.1 では 1e-15 未満（選び方の差は指数的に小さい）。
  実験2 失敗例：x=0.3 では近似の誤差に意味がない。
        初めに決めた基準は「4項目までの誤差が単調に減らない」だったが、結果は単調に減り、不合格だった。
        調べると、x=0.3 では (0.5,0.25) から出た軌道と (0.5,0) から出た軌道がまだ 0.04 違い、
        この差は、項を1つ足したときに近似が変わる量（0.024, 0.017, 0.019）より大きい（1〜3項の誤差よりは小さい）。
        そのため、項を足して誤差が減ったかどうかを、この基準では判定できない。比べ方が誤っていた。
        そこで、確かめることを次の3つに替えた：2つの軌道の差が、2〜4項目のどれよりも大きいこと、
        5項目を足したときの誤差の増減が、2つの軌道のどちらを基準にするかで逆になること、
        級数の項 c_k x^{2k} が k=3 から先で増え始めること（級数は発散する。証明は本文）。
  実験3 減衰振り子（gamma=0.2）の真上の平衡点の安定多様体を、逆向きの時間の計算で描く。
        その両側に 1e-3 ずらした点から出た解が、別々の平衡点に収束すること。
"""
import itertools
import math
import pathlib
import platform
import sys

import numpy as np
import scipy
import sympy as sp
from scipy.integrate import quad, solve_ivp
from scipy.linalg import expm, solve_continuous_lyapunov

x, y, t, a, b, c, k, mu, nu = sp.symbols("x y t a b c k mu nu", real=True)
X0, Y0 = sp.symbols("x0 y0", real=True)


def zero(e):
    assert sp.simplify(e) == 0, e


def traj(f, z0, T, rtol=1e-11, atol=1e-13, **kw):
    return solve_ivp(f, (0, T), z0, method="DOP853", rtol=rtol, atol=atol, dense_output=True, **kw)


def lyap(A, Q):
    """A^T P + P A = -Q の解"""
    P = solve_continuous_lyapunov(A.T, -Q)
    assert np.allclose(A.T @ P + P @ A, -Q)
    return P


# ---------------------------------------------------------------- 8.1〜8.3節
def sec_linear():
    # 回転の例の極座標：rr' = kappa r^4、回転の速さ 1
    kap = sp.symbols("kappa", real=True)
    r2 = x**2 + y**2
    fx, fy = -y + kap * x * r2, x + kap * y * r2
    zero(x * fx + y * fy - kap * r2**2)
    zero(x * fy - y * fx - r2)
    r0 = sp.symbols("r0", positive=True)
    r = r0 / sp.sqrt(1 - 2 * kap * r0**2 * t)
    zero(r.diff(t) - kap * r**3)
    # 振り子の固有値
    for g in (0.2, 1.0, 1.9, 2.0, 3.0):
        l0 = np.linalg.eigvals([[0, 1], [-1, -g]])
        l1 = np.linalg.eigvals([[0, 1], [1, -g]])
        assert max(l0.real) < 0 and min(l1.real) < 0 < max(l1.real)
        if g < 2:
            assert np.allclose(l0.real, -g / 2)
    # 定理8.3 の証明の行列：(A+mu I)^T P + P(A+mu I) = -I と、閉じ込めの評価
    g = 0.2
    A = np.array([[0, 1.0], [-1, -g]])
    for m in (0.02, 0.05, 0.09):
        P = lyap(A + m * np.eye(2), np.eye(2))
        lam = np.linalg.eigvalsh(P)
        assert lam[0] > 0
        assert np.allclose(A.T @ P + P @ A, -2 * m * P - np.eye(2))
        # |g(x)| = |theta - sin theta| <= |x|^3/6 <= |x|/(2|P|) となる r
        rr = math.sqrt(3 / lam[1])
        eta = rr * math.sqrt(lam[0] / lam[1])
        for ang in np.linspace(0, 2 * math.pi, 9)[:-1]:
            z0 = 0.99 * eta * np.array([math.cos(ang), math.sin(ang)])
            s = np.linspace(0, 60, 601)
            z = traj(lambda _, w: [w[1], -math.sin(w[0]) - g * w[1]], z0, 60).sol(s)
            assert (np.hypot(*z) <= math.sqrt(lam[1] / lam[0]) * np.exp(-m * s) * np.hypot(*z0) * (1 + 1e-9)).all()
    # 実部が一番0に近い固有値の速さちょうどでは評価できない例：x'=-x+y, y'=-y
    xj, yj = (X0 + t * Y0) * sp.exp(-t), Y0 * sp.exp(-t)
    zero(xj.diff(t) + xj - yj)
    zero(yj.diff(t) + yj)
    assert sp.limit((xj * sp.exp(t)).subs({X0: 0, Y0: 1}), t, sp.oo) == sp.oo
    # 定理8.4 の V：3次元で固有値 1/2, 0, -1、beta=1/4
    A1, A2, be = np.array([[0.5]]), np.array([[0.0, 1.0], [0.0, -1.0]]), 0.25
    P1 = lyap(-(A1 - be * np.eye(1)), np.eye(1))
    P2 = lyap(A2 - be * np.eye(2), np.eye(2))
    assert P1[0, 0] > 0 and np.linalg.eigvalsh(P2)[0] > 0
    D = np.block([[P1, np.zeros((1, 2))], [np.zeros((2, 1)), -P2]])
    M = np.block([[A1, np.zeros((1, 2))], [np.zeros((2, 1)), A2]])
    assert np.allclose(M.T @ D + D @ M, 2 * be * D + np.eye(3))


# ---------------------------------------------------------------- 8.4節
def sec_stable():
    # 例：x'=-x, y'=y+x^2
    xs = X0 * sp.exp(-t)
    ys = (Y0 + X0**2 / 3) * sp.exp(t) - X0**2 * sp.exp(-2 * t) / 3
    zero(xs.diff(t) + xs)
    zero(ys.diff(t) - ys - xs**2)
    zero(ys.subs(t, 0) - Y0)
    zero((ys.subs(Y0, -X0**2 / 3) + xs**2 / 3))
    w = y + x**2 / 3
    zero(sp.diff(w, x) * (-x) + sp.diff(w, y) * (y + x**2) - w)
    # 重みつきの評価の積分
    al = sp.symbols("alpha", positive=True)
    s = sp.symbols("s", positive=True)
    i1 = sp.integrate(sp.exp(-al * s / 2), (s, 0, sp.oo))
    i2 = sp.integrate(sp.exp(-3 * al * s / 2), (s, 0, sp.oo))
    zero(i1 + i2 - sp.Rational(8, 3) / al)
    # C l = 3 alpha/16 のとき、重みつき 1/2、重みなし 3/8
    zero(sp.Rational(8, 3) * sp.Rational(3, 16) - sp.Rational(1, 2))
    zero(2 * sp.Rational(3, 16) - sp.Rational(3, 8))


# ---------------------------------------------------------------- 8.5節
def sec_conj():
    # 渦状点と結節点：z'=(-1+i w)z、arg z + w log|z| は一定
    om = 3.0
    z = (0.7 + 0.2j) * np.exp((-1 + 1j * om) * np.linspace(0, 2, 9))
    u = z * np.exp(1j * om * np.log(np.abs(z)))
    assert np.allclose(u, u[0] * np.exp(-np.linspace(0, 2, 9)))
    # 1つの項を消す：x_j = y_j + c y^m、c = a/(m.lam - lam_j)。例 x'=mu x+y^2, y'=y
    cc = 1 / (2 - mu)
    v = x - cc * y**2
    zero(sp.diff(v, x) * (mu * x + y**2) + sp.diff(v, y) * y - mu * v)
    # 共鳴の例 x'=2x+y^2, y'=y
    xs, ys = sp.exp(2 * t) * (X0 + t * Y0**2), Y0 * sp.exp(t)
    zero(xs.diff(t) - 2 * xs - ys**2)
    yy = sp.symbols("y", positive=True)
    u = x - yy**2 * sp.log(yy)
    zero(sp.diff(u, x) * (2 * x + yy**2) + sp.diff(u, yy) * yy - 2 * u)
    zero(sp.diff(yy**2 * sp.log(yy), yy) - 2 * yy * sp.log(yy) - yy)
    # 証明の2次の項：u=x+p x^2+q x y+r y^2 を (0,y) で比べると、差の y^2 の係数は t e^{2t}
    p, q, r = sp.symbols("p q r")
    U = lambda X, Y: X + p * X**2 + q * X * Y + r * Y**2
    d = sp.expand(U(sp.exp(2 * t) * t * y**2, sp.exp(t) * y) - sp.exp(2 * t) * U(0, y))
    zero(d.coeff(y, 2) - t * sp.exp(2 * t))


# ---------------------------------------------------------------- 8.6節
def series_center(f, g, order):
    """x'=f, y'=-y+g の中心多様体 h=sum c_j x^j (2<=j<=order) を不変方程式から求める"""
    cs = sp.symbols(f"c2:{order + 1}")
    h = sum(ci * x**j for j, ci in zip(range(2, order + 1), cs))
    e = sp.expand(sp.diff(h, x) * f.subs(y, h) + h - g.subs(y, h))
    sol = {}
    for j, ci in zip(range(2, order + 1), cs):
        eq = sp.expand(e.coeff(x, j).subs(sol))
        sol[ci] = sp.simplify(sp.solve(eq, ci)[0])
    return [sol[ci] for ci in cs]


COEF = [1, 3, 24, 285]


def sec_center():
    r = series_center(a * x**3 - x * y, x**2 + y**2, 4)
    assert r[:2] == [1, 0]
    zero(r[2] - (3 - 2 * a))
    r = series_center(-x * y, x**2 + y**2, 8)
    assert r == [1, 0, 3, 0, 24, 0, 285], r
    # 帰着した方程式 a x^3 - x h
    red = sp.expand(a * x**3 - x * (x**2 + (3 - 2 * a) * x**4))
    zero(red - ((a - 1) * x**3 - (3 - 2 * a) * x**5))
    # 0<a<1 で原点が漸近安定、a>1 で不安定（軌道の例）
    f = lambda q: (lambda _, z: [q * z[0] ** 3 - z[0] * z[1], -z[1] + z[0] ** 2 + z[1] ** 2])
    z = traj(f(0.5), [0.1, 0.0], 5000).y[:, -1]
    assert 0 < z[0] < 0.02 and abs(z[0] * math.sqrt(2 * 0.5 * 5000) - 1) < 0.05
    z = traj(f(1.0), [0.2, 0.0], 5000).y[:, -1]
    assert 0 < z[0] < 0.1
    ev = lambda _, z: z[0] - 0.4
    ev.terminal = True
    assert traj(f(1.5), [0.1, 0.0], 500, events=ev).status == 1
    # 中心多様体が一意でない例
    h = c * sp.exp(1 / x)
    zero(sp.diff(h, x) * x**2 + h)
    for n in range(1, 6):
        assert sp.limit(sp.diff(sp.exp(1 / x), x, n), x, 0, "-") == 0


def orbit_h(y0, xs, x0=0.5):
    """(x0,y0) から出た軌道の、横座標 xs での y（a=0 の系）。x を独立変数にして解く"""
    xs = np.asarray(xs, float)
    f = lambda s, z: [-z[0] * z[1], -z[1] + z[0] ** 2 + z[1] ** 2]
    out = []
    T = 1 / xs.min() ** 2
    r = solve_ivp(f, (0, T), [x0, y0], method="DOP853", rtol=1e-13, atol=1e-18, dense_output=True)
    for q in xs:
        lo, hi = 0.0, r.t[-1]
        for _ in range(200):
            m = (lo + hi) / 2
            lo, hi = (m, hi) if r.sol(m)[0] > q else (lo, m)
        out.append(r.sol((lo + hi) / 2)[1] + 0.0)
        xx = r.sol((lo + hi) / 2)[0]
        assert abs(xx / q - 1) < 1e-11
    return np.array(out)


def orbit_h2(y0, xs, x0=0.5):
    """同じ軌道を dy/dx の方程式で直接解く（補間の誤差を避ける。硬い方程式なので陰的なラダウ法）"""
    f = lambda q, z: [(-z[0] + q**2 + z[0] ** 2) / (-q * z[0])]
    r = solve_ivp(f, (x0, min(xs)), [y0], method="Radau", rtol=1e-12, atol=1e-18, t_eval=sorted(xs, reverse=True))
    return r.y[0][::-1]


def approx(xs, m):
    return sum(COEF[j] * np.asarray(xs) ** (2 * j + 2) for j in range(m))


def exp1():
    xs = np.array([0.1, 0.05, 0.025])
    ref = orbit_h(0.25, xs)
    alt = orbit_h2(0.25, xs)
    print("  two solvers agree (relative):", np.abs(alt / ref[np.argsort(xs)] - 1))
    for m, th, book in ((1, 4, (4.10, 4.02)), (2, 6, (6.15, 6.03)), (3, 8, (8.19, 8.04))):
        e = np.abs(ref - approx(xs, m))
        o = np.log2(e[:-1] / e[1:])
        print(f"  {m} terms: errors {e}, orders {o}")
        assert (np.abs(o - th) < 0.2).all()
        assert tuple(np.round(o, 2)) == book  # 本文に書いた値
    d = abs(orbit_h(0.0, [0.1])[0] - ref[0])
    print("  difference of two orbits at x=0.1:", d, " at 0.2:", abs(orbit_h(0.0, [0.2])[0] - orbit_h(0.25, [0.2])[0]))
    assert d < 1e-15


def exp2():
    q = 0.3
    ref = [orbit_h(y0, [q])[0] for y0 in (0.25, 0.0)]
    e = [abs(ref[0] - approx(q, m)) for m in (1, 2, 3, 4)]
    print("  x=0.3: h =", ref, " errors with 1..4 terms:", e)
    assert e[0] > e[1] > e[2] > e[3]  # 4項まで減り続ける（予想は外れた）
    gap = abs(ref[0] - ref[1])
    assert round(gap, 2) == 0.04
    steps = [COEF[j] * q ** (2 * j + 2) for j in (1, 2, 3)]
    assert [round(w, 3) for w in steps] == [0.024, 0.017, 0.019] and gap > max(steps)
    # 5項目 4284x^10 を足したときの誤差の増減は、基準の軌道によって逆になる
    five = approx(q, 4) + 4284 * q**10
    pair = [(round(abs(w - approx(q, 4)), 3), round(abs(w - five), 3)) for w in ref]
    print("  x=0.3: errors with 4 and 5 terms, for each reference orbit:", pair)
    assert pair == [(0.038, 0.012), (0.003, 0.028)]
    cf = [1]  # c_{k+1}=(k+2)[h^2]_{k+1}（s=x^2 のべき）
    for n in range(2, 9):
        cf.append((n + 1) * sum(cf[i] * cf[n - 2 - i] for i in range(n - 1)))
    assert cf[:4] == COEF and cf[4] == 4284, cf
    assert all(cf[n] >= 2 * (n + 2) * cf[n - 1] for n in range(2, 8))
    T = [w * q ** (2 * n + 2) for n, w in enumerate(cf)]
    print("  terms at x=0.3:", T)
    assert T[2] < min(T[0], T[1]) and all(T[n] < T[n + 1] for n in range(2, 7))


GAM = 0.2


def pend(_, z):
    return [z[1], -math.sin(z[0]) - GAM * z[1]]


def saddle_curves():
    lam = np.roots([1, GAM, -1])
    ls, lu = min(lam), max(lam)
    out = {}
    for sg in (1, -1):
        z0 = np.array([math.pi, 0]) + sg * 1e-6 * np.array([1, ls]) / math.hypot(1, ls)
        T = 22
        out["s", sg] = solve_ivp(lambda s, z: [-q for q in pend(s, z)], (0, T), z0, method="DOP853", rtol=1e-11, atol=1e-13, dense_output=True)
        z0 = np.array([math.pi, 0]) + sg * 1e-6 * np.array([1, lu]) / math.hypot(1, lu)
        out["u", sg] = solve_ivp(pend, (0, 80), z0, method="DOP853", rtol=1e-11, atol=1e-13, dense_output=True)
    return out


def exp3():
    cs = saddle_curves()
    for sg in (1, -1):
        for s in (15, 17, 18):
            z = cs["s", sg].sol(s)
            ends = []
            for d in (1e-3, -1e-3):
                e = traj(pend, [z[0], z[1] + d], 200).y[:, -1]
                assert abs(e[1]) < 1e-6 and abs(e[0] / (2 * math.pi) - round(e[0] / (2 * math.pi))) < 1e-6
                ends.append(round(e[0] / (2 * math.pi)))
            assert ends[0] != ends[1], (sg, s, z, ends)
    e = [round(cs["u", sg].y[0, -1] / (2 * math.pi), 2) for sg in (1, -1)]
    print("  unstable manifold branches end at theta/(2 pi) =", e)
    assert e == [1.0, 0.0]


# ---------------------------------------------------------------- 囲み
def sec_noise():
    # OU の定常共分散（1次元の確認）と、dX=-X^3dt+sqrt(eps)dW の定常密度
    e = sp.symbols("e", positive=True)
    p = sp.exp(-x**4 / (2 * e))
    zero(-(-x**3 * p) + e / 2 * sp.diff(p, x))
    xi = sp.symbols("xi", real=True)
    zero((x**4 / (2 * e)).subs(x, e ** sp.Rational(1, 4) * xi) - xi**4 / 2)
    # dY=-Y dt+sqrt(eps)dW の定常分散 eps/2
    zero(-2 * (e / 2) + e)
    # x'=x Y(t)^2 の解 X0 exp(int_0^t Y^2 ds)（Y は連続な道ならよいので、普通の微分で確かめる）
    Y, s = sp.Function("Y"), sp.symbols("s")
    X = X0 * sp.exp(sp.Integral(Y(s) ** 2, (s, 0, t)))
    zero(X.diff(t) - X * Y(t) ** 2)


# ---------------------------------------------------------------- 解答
def ans_a():
    f = sp.Matrix([y - x**2, 2 * x - y - x * y])
    J = f.jacobian([x, y])
    sols = {(sp.Integer(u), sp.Integer(v)) for u, v in sp.solve(list(f), [x, y])}
    assert sols == {(0, 0), (1, 1), (-2, 4)}
    for pt, ev in (((0, 0), {1, -2}), ((1, 1), {-1, -3}), ((-2, 4), {2, 3})):
        assert set(J.subs({x: pt[0], y: pt[1]}).eigenvals()) == ev
    w = y - x**2
    zero(sp.diff(w, x) * (-x) + (-3 * y + x**2 + x**3) - (-3 * w + x**3))
    s = sp.exp(-3 * t) * (Y0 + t * X0**3)
    zero(s.diff(t) + 3 * s - (X0 * sp.exp(-t)) ** 3)
    # 共鳴の列挙（非負整数、|m|>=2、十分大きい範囲まで）
    for lam, exp in (((-1, -3), {(1, (3, 0))}), ((2, 3), set()), ((-2, -1), {(0, (0, 2))}),
                     ((2, 1), {(0, (0, 2))})):  # 最後は本文の標準形の例
        got = {(j, m) for m in itertools.product(range(13), repeat=2) if sum(m) >= 2
               for j in range(2) if m[0] * lam[0] + m[1] * lam[1] == lam[j]}
        assert got == exp, (lam, got)


def ans_b():
    # 演習8.3
    P = sp.Matrix([[sp.Rational(3, 2), sp.Rational(1, 2)], [sp.Rational(1, 2), 1]])
    z = sp.Matrix([x, y])
    f = sp.Matrix([y, -x - y + x**2])
    V = (z.T * P * z)[0]
    zero(sp.diff(V, x) * f[0] + sp.diff(V, y) * f[1] + x**2 + y**2 - x**2 * (x + 2 * y))
    lmin = (5 - math.sqrt(5)) / 4
    assert abs(np.linalg.eigvalsh(np.array(P, float))[0] - lmin) < 1e-12
    cst = lmin / 5
    assert abs(cst - (5 - math.sqrt(5)) / 20) < 1e-15 and abs(cst - 0.138) < 5e-4
    F = lambda _, w: [w[1], -w[0] - w[1] + w[0] ** 2]
    L = np.linalg.cholesky(np.linalg.inv(np.array(P, float)))
    for ang in np.linspace(0, 2 * math.pi, 17)[:-1]:
        z0 = math.sqrt(0.999 * cst) * L @ np.array([math.cos(ang), math.sin(ang)])
        assert np.hypot(*traj(F, z0, 60).y[:, -1]) < 1e-8
    lam = np.linalg.eigvals([[0, 1], [1, -1]])
    assert np.allclose(sorted(lam), [(-1 - math.sqrt(5)) / 2, (-1 + math.sqrt(5)) / 2])
    # 演習8.4：x'=-x, y'=2y+xy+x^2
    s = sp.symbols("s", positive=True)
    y1 = -sp.integrate(sp.exp(2 * (t - s)) * a**2 * sp.exp(-2 * s), (s, t, sp.oo))
    zero(y1 + a**2 * sp.exp(-2 * t) / 4)
    y2 = -sp.integrate(sp.exp(2 * (t - s)) * (a * sp.exp(-s) * y1.subs(t, s) + a**2 * sp.exp(-2 * s)), (s, t, sp.oo))
    zero(y2 - (-a**2 * sp.exp(-2 * t) / 4 + a**3 * sp.exp(-3 * t) / 20))
    h = -6 / a**2 * (sp.exp(-a) - 1 + a - a**2 / 2 + a**3 / 6)
    zero(-a * sp.diff(h, a) - (2 + a) * h - a**2)
    ser = sp.series(h, a, 0, 7).removeO()
    for j in range(2, 7):
        assert ser.coeff(a, j) == (-1) ** (j - 1) * sp.Rational(6, math.factorial(j + 2))
    hh = lambda q: float(h.subs(a, q))
    G = lambda _, w: [-w[0], 2 * w[1] + w[0] * w[1] + w[0] ** 2]
    for q in (-1.5, 0.5, 2.0):
        r = traj(G, [q, hh(q)], 4)
        assert abs(r.y[1, -1]) < 1e-2
        assert abs(traj(G, [q, hh(q) + 1e-3], 6).y[1, -1]) > 1
    # 演習8.5
    H = x / (1 - x)
    zero(sp.diff(H, x) * (-x + x**2) + H)
    xs = X0 * sp.exp(-t) / (1 - X0 + X0 * sp.exp(-t))
    zero(xs.diff(t) + xs - xs**2)
    # 演習8.6：形式級数 a_{2k}=2^{k-1}(k-1)!、解の式
    r = series_center(-(x**3), x**2, 10)
    assert r == [1, 0, 2, 0, 8, 0, 48, 0, 384]
    for kk in range(1, 6):
        assert r[2 * kk - 2] == 2 ** (kk - 1) * math.factorial(kk - 1)
    zero(sp.diff(sp.exp(-1 / (2 * x**2)), x) * (-(x**3)) + sp.exp(-1 / (2 * x**2)))
    f = lambda q: math.exp(-1 / (2 * q * q)) * quad(lambda s_: math.exp(1 / (2 * s_ * s_)) / s_, q, 1)[0]
    d = (f(0.5 + 1e-5) - f(0.5 - 1e-5)) / 2e-5
    assert abs(d * (-(0.5**3)) - (-f(0.5) + 0.25)) < 1e-6


def ans_c():
    # 演習8.7
    w = y - c * x**2  # mu=-2 では、x^2 の係数は c によらず 1
    zero(sp.diff(w, x) * (-x) + (-2 * y + x**2) - (-2 * w + x**2))
    w = y + x**2 / (mu + 2)
    zero(sp.diff(w, x) * (-x) + mu * y + x**2 - mu * w)
    xx = sp.symbols("x", positive=True)
    w = y + xx**2 * sp.log(xx)
    zero(sp.diff(w, xx) * (-xx) + (-2 * y + xx**2) + 2 * w)
    p, m1, n1 = 3.0, 0.7, 2.1
    v = np.array([-1.2, 0.4])
    H = lambda q: np.sign(q) * np.abs(q) ** (n1 / m1)
    assert np.allclose(H(v * math.exp(m1 * 0.8)), H(v) * math.exp(n1 * 0.8)) and abs(n1 / m1 - p) < 1e-12
    # 演習8.8：2つの部屋の交換
    s, d = sp.symbols("s d", real=True)
    u, v = s + d, s - d
    F = v - u + u**2 - b * u**3
    G = u - v - v**2 - b * v**3
    sd = sp.expand((F + G) / 2)
    dd = sp.expand((F - G) / 2)
    zero(sd - (2 * s * d - b * (s**3 + 3 * s * d**2)))
    zero(dd - (-2 * d + s**2 + d**2 - b * (3 * s**2 * d + d**3)))
    h = s**2 / 2 - (sp.Rational(3, 8) + b / 4) * s**4
    e = sp.expand(sp.diff(h, s) * sd.subs(d, h) - dd.subs(d, h))
    for j in range(0, 6):
        zero(e.coeff(s, j))
    red = sp.expand(sd.subs(d, h))
    zero(red.coeff(s, 3) - (1 - b))
    zero(red.coeff(s, 5) + sp.Rational(3, 4) + 5 * b / 4)
    ff = lambda q: (lambda _, z: [z[1] - z[0] + z[0] ** 2 - q * z[0] ** 3, z[0] - z[1] - z[1] ** 2 - q * z[1] ** 3])
    for q, grow in ((0.5, True), (1.0, False), (1.5, False)):
        z = traj(ff(q), [0.1, 0.1], 60 if grow else 3000).y[:, -1]
        assert (abs(z.sum() / 2) > 0.1) if grow else (z.sum() / 2 < 0.09), (q, z)
        if q == 1:  # s'=-2s^5 なら s=(s0^{-4}+8t)^{-1/4}
            assert abs(z.sum() / 2 * (1e4 + 8 * 3000) ** 0.25 - 1) < 0.02
    # 演習8.9：phi_t(s v)/s -> e^{tA} v（振り子）
    A = np.array([[0, 1.0], [-1, -GAM]])
    v = np.array([0.6, -0.8])
    er = [np.hypot(*(traj(pend, q * v, 3, atol=1e-16).y[:, -1] / q - expm(3 * A) @ v)) for q in (1e-1, 1e-2)]
    assert er[1] < er[0] / 50
    # 演習8.10：3段の負のフィードバック
    for n in (2, 8, 9, 12):
        for al in (0.5, 2.0, 20.0, 1e3):
            lo, hi = 0.0, al
            for _ in range(200):
                m = (lo + hi) / 2
                lo, hi = (m, hi) if m * (1 + m**n) < al else (lo, m)
            K = n * lo**n / (1 + lo**n)
            J = np.array([[-1, 0, -K], [1, -1, 0], [0, 1, -1.0]])
            ev = np.sort_complex(np.linalg.eigvals(J))
            om = np.exp(1j * np.pi * np.array([1, 1 / 3, -1 / 3]))
            assert np.allclose(np.sort_complex(-1 + K ** (1 / 3) * om), ev, atol=1e-6)
            if n > 8:
                ac = (8 / (n - 8)) ** (1 / n) * n / (n - 8)
                assert (max(ev.real) > 0) == (al > ac), (n, al, ac)
            else:
                assert max(ev.real) < 0
    n, al = 12, 20.0
    f = lambda _, z: [al / (1 + z[2] ** n) - z[0], z[0] - z[1], z[1] - z[2]]
    zz = traj(f, [1.0, 1.1, 1.2], 200, rtol=1e-9, atol=1e-11).sol(np.linspace(150, 200, 501))
    assert np.ptp(zz[0]) > 0.5 and zz.min() > 0 and zz.max() < al


def figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": ["Yu Gothic", "Noto Sans CJK JP", "sans-serif"], "mathtext.fontset": "cm",
                         "font.size": 10, "pdf.fonttype": 42})
    blue, org, red = "#1F4E79", "#B35C00", "#A12A2A"
    fig, ax = plt.subplots(1, 2, figsize=(7.6, 3.1), constrained_layout=True)
    cs = saddle_curves()
    for sh in (-2 * math.pi, 0, 2 * math.pi):
        for sg in (1, -1):
            z = cs["s", sg].sol(np.linspace(0, 22, 3000))
            ax[0].plot(z[0] + sh, z[1], color=blue, lw=1.4)
            z = cs["u", sg].sol(np.linspace(0, 80, 6000))
            ax[0].plot(z[0] + sh, z[1], color=red, lw=0.8)
    ax[0].plot([0, 2 * math.pi], [0, 0], "o", ms=4, color="k", zorder=5)
    ax[0].plot([-math.pi, math.pi, 3 * math.pi], [0, 0, 0], "o", ms=4.5, color="k", mfc="w", zorder=5)
    ax[0].set_xticks([-math.pi, 0, math.pi, 2 * math.pi, 3 * math.pi], ["$-\\pi$", "$0$", "$\\pi$", "$2\\pi$", "$3\\pi$"])
    ax[0].set(xlabel="角度 $\\theta$", ylabel="角速度 $v$", xlim=(-math.pi - 0.3, 3 * math.pi + 0.3), ylim=(-3.2, 3.2))
    xs = np.geomspace(0.025, 0.3, 40)
    ref = orbit_h(0.25, xs)
    for m, col, ls, lb in ((1, blue, "-", "$x^2$（4次）"), (2, org, "--", "$x^2+3x^4$（6次）"),
                           (3, red, "-.", "$x^2+3x^4+24x^6$（8次）")):
        ax[1].loglog(xs, np.abs(ref - approx(xs, m)), color=col, ls=ls, lw=1.6, label=lb)
    ax[1].legend(loc="lower right", fontsize=9, frameon=False)
    ax[1].set(xlabel="$x$", ylabel="誤差", xlim=(0.024, 0.32), ylim=(1e-11, 1e-1))
    ax[1].set_xticks([0.025, 0.05, 0.1, 0.2, 0.3], ["0.025", "0.05", "0.1", "0.2", "0.3"])
    ax[1].minorticks_off()
    for q in ax:
        q.spines[["top", "right"]].set_visible(False)
        q.grid(alpha=0.25, lw=0.5)
    out = pathlib.Path(__file__).resolve().parent.parent / "figs" / "ch08_manifold.pdf"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, metadata={"CreationDate": None})
    print("wrote figs/ch08_manifold.pdf")


if __name__ == "__main__":
    print("python", platform.python_version(), "numpy", np.__version__, "scipy", scipy.__version__, "sympy", sp.__version__)
    for fn in (sec_linear, sec_stable, sec_conj, sec_center, exp1, exp2, exp3, sec_noise, ans_a, ans_b, ans_c):
        fn()
        print("ok", fn.__name__)
    if len(sys.argv) > 1 and sys.argv[1] == "figure":
        figure()
