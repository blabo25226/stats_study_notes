"""第4章「波動方程式」の本文と解答に出る数値・恒等式・反例を assert で確かめる。

使い方: python verify/check_ch04.py   （不一致があれば AssertionError で非0終了）

乱数は使わない。恒等式は sympy、数値積分は numpy と scipy で確かめる。
有限個の点で調べるだけなので、一般の主張や極限の証明の代わりにはならない。

数値実験（決定論的。c=1.5、t=0.8、g=0。h は2つの余弦波の和で、2次元では定数2を加える）
  比較相手：各フーリエ成分の厳密解 a cos(k.x+p) sin(c|k|t)/(c|k|)。
  刻み：N=8,16,32,64 の中点則。方位角は十分細かくとり、誤差に効かないようにする。
  実験1 3次元の球面平均（omega_3 を等分）：理論次数 2。両対数の傾きが 2±0.2 なら合格。
  実験2 2次元のポアソンの公式（|y-x|=ct sin(theta) と置換）：理論次数 2。2±0.2 なら合格。
  実験3 失敗例（2次元で置換せず半径方向を等分）：特異性 s^(-1/2) により理論次数 1/2。0.5±0.2 なら合格。
  2次元で定数2を加えたのは、試しの計算で実験3の誤差が正負の打ち消し合いを起こし、
  傾きが約0.7になったのを見た後である。
"""
import numpy as np
import sympy as sp
from scipy.integrate import quad, dblquad

x, t, r, s, c = sp.symbols("x t r s c", positive=True)
R = sp.Rational


def zero(e):
    assert sp.simplify(e) == 0, e


def close(a, b, tol=1e-8):
    assert abs(a - b) <= tol, (a, b)


def beta(k, v):
    v = np.asarray(v, dtype=float)
    return np.where(np.abs(v) < 1, (1 - v**2) ** k, 0.0)


def bpoly(k):
    return (1 - s**2) ** k


def dal(g, H, X=x, T=t):
    """H は h の原始関数。"""
    return (g(X + c * T) + g(X - c * T)) / 2 + (H(X + c * T) - H(X - c * T)) / (2 * c)


def wave_res(u, X=x):
    return sp.diff(u, t, 2) - c**2 * sp.diff(u, X, 2)


# ---------- 1次元 ----------
def one_dim():
    g, H = sp.Function("g"), sp.Function("H")
    u = dal(g, H)
    zero(wave_res(u))
    zero(u.subs(t, 0) - g(x))
    zero(sp.diff(u, t).subs(t, 0) - sp.diff(H(x), x))
    # 一意性の証明の積分（具体的な g, H で）
    gg, HH = (lambda e: e**3 + sp.sin(e)), (lambda e: sp.cos(2 * e) + e**2)
    q = lambda e: (HH(s) - c * gg(s)).diff(s).subs(s, e)
    tau = sp.Symbol("tau")
    zero(gg(x + c * t) + sp.integrate(q(x + c * t - 2 * c * tau), (tau, 0, t)) - dal(gg, HH))
    # 例
    u = dal(lambda e: e**2, lambda e: 2 * c * e)
    zero(u - (x**2 + c**2 * t**2 + 2 * c * t))
    zero(wave_res(u))
    zero(wave_res(sp.cos(x) * sp.cos(c * t)))
    # 反例：g=x|x| の2階微分の跳び
    assert sp.diff(s**2, s, 2) == 2 and sp.diff(-s**2, s, 2) == -2
    # beta_k の滑らかさ
    for k in (2, 3, 4):
        for j in range(k):
            assert sp.diff(bpoly(k), s, j).subs(s, 1) == 0
        assert sp.diff(bpoly(k), s, k).subs(s, 1) != 0


# ---------- 球の上の積分とエネルギー ----------
def energy():
    # 補題：2次元で射影による表示と角度による表示、発散定理
    phi = lambda a, b: np.exp(0.3 * a) + a * b + b**2
    rad = 1.3
    proj = quad(lambda z: phi(rad * z, rad * np.sqrt(1 - z * z)) + phi(rad * z, -rad * np.sqrt(1 - z * z)),
                -1, 1, weight="alg", wvar=(-0.5, -0.5))[0] * rad
    ang = quad(lambda th: phi(rad * np.cos(th), rad * np.sin(th)), 0, 2 * np.pi)[0] * rad
    close(proj, ang)
    a, b = sp.symbols("a b", real=True)
    F1, F2 = a**2 + b, a * b + b**3
    th = sp.Symbol("th", real=True)
    vol = sp.integrate(sp.integrate(((sp.diff(F1, a) + sp.diff(F2, b)) * r).subs({a: r * sp.cos(th), b: r * sp.sin(th)}),
                                    (r, 0, 2)), (th, 0, 2 * sp.pi))
    flux = sp.integrate(((F1 * sp.cos(th) + F2 * sp.sin(th)) * 2).subs({a: 2 * sp.cos(th), b: 2 * sp.sin(th)}), (th, 0, 2 * sp.pi))
    zero(vol - flux)
    # int_0^r rho G(rho) = J(r) （n=2, F=1+a+3b^2, 第2成分）
    F = 1 + a + 3 * b**2
    sub = {a: r * sp.cos(th), b: r * sp.sin(th)}
    G = lambda q: sp.integrate(sp.integrate((sp.diff(F, b) * r).subs(sub), (th, 0, 2 * sp.pi)), (r, 0, q))
    q = sp.Symbol("q", positive=True)
    J = sp.integrate(sp.integrate((b * F * r).subs(sub), (th, 0, 2 * sp.pi)), (r, 0, 2))
    zero(sp.integrate(q * G(q), (q, 0, 2)) - J)

    # 局所保存と平方完成
    ut, dn, gn = sp.symbols("ut dn gn", real=True)
    zero(c**2 * ut * dn - c / 2 * ut**2 - c**3 / 2 * gn**2 + c / 2 * ((ut - c * dn) ** 2 + c**2 * (gn**2 - dn**2)))
    u = sp.sin(a - c * t) + sp.cos(3 * a + 4 * b + 5 * c * t)
    e = (sp.diff(u, t) ** 2 + c**2 * (sp.diff(u, a) ** 2 + sp.diff(u, b) ** 2)) / 2
    div = sum(sp.diff(c**2 * sp.diff(u, t) * sp.diff(u, v), v) for v in (a, b))
    zero(sp.expand(sp.diff(e, t) - div))
    # 例 u=x-t
    zero((1 - t) * 2 - sp.integrate(1, (a, -(1 - t), 1 - t)))
    assert -R(1, 2) * ((-1 - (-1) * 1) ** 2 + (-1 - (-1) * (-1)) ** 2) == -2
    # 反例 u=t^2
    E = sp.integrate((2 * t) ** 2 / 2, (a, -(1 - t), 1 - t))
    zero(E - 4 * t**2 * (1 - t))
    assert sp.solve(sp.diff(E, t), t) == [R(2, 3)]
    # 固定区間に外から入る波
    d3 = sp.lambdify(s, sp.diff(bpoly(3), s))
    Ein = lambda tt: quad(lambda z: d3(z + 3 - tt) ** 2 if abs(z + 3 - tt) < 1 else 0, -1, 1, limit=200)[0]
    assert Ein(0.5) == 0 and Ein(2.5) > 0
    I3 = sp.integrate(sp.diff(bpoly(3), s) ** 2, (s, -1, 1))
    assert I3 == R(1024, 385)
    # (1+t) beta_3 のエネルギーは増える
    E = sp.integrate(bpoly(3) ** 2, (s, -1, 1)) / 2 + (1 + t) ** 2 / 2 * I3
    assert sp.diff(E, t).subs(t, 1) > 0
    # ガウス型の初期値
    gp = lambda e: -2 * e * sp.exp(-e**2)
    u = dal(lambda e: sp.exp(-e**2), lambda e: 0 * e)
    zero(sp.diff(u, t) ** 2 + c**2 * sp.diff(u, x) ** 2 - c**2 / 2 * (gp(x - c * t) ** 2 + gp(x + c * t) ** 2))


# ---------- 球面平均とキルヒホッフ ----------
def mean3(f, X, rad):
    """3次元の球面平均を sympy で（f は多項式向け）。"""
    mu, ph = sp.symbols("mu ph", real=True)
    w = (sp.sqrt(1 - mu**2) * sp.cos(ph), sp.sqrt(1 - mu**2) * sp.sin(ph), mu)
    e = sp.expand(f(*[X[i] + rad * w[i] for i in range(3)]))
    return sp.integrate(sp.integrate(e, (ph, 0, 2 * sp.pi)), (mu, -1, 1)) / (4 * sp.pi)


def kirchhoff():
    n = sp.Symbol("n", positive=True, integer=True)
    M = x**2 + r**2
    zero(sp.diff(M, r, 2) + (n - 1) / r * sp.diff(M, r) - 2 * n)
    zero(sp.integrate(r**2 * 4 * r**3, (r, 0, 1)) - R(4, 6))
    U = sp.Function("U")(r)
    zero((r * U).diff(r, 2) - r * (U.diff(r, 2) + (n - 1) / r * U.diff(r)) - (3 - n) * U.diff(r))
    v = r**3 + 2 * c**2 * t**2 * r
    zero(v.diff(t, 2) - 4 * c**2 * r); zero(c**2 * v.diff(r, 2) - 6 * c**2 * r)
    a, b, d = sp.symbols("a b d", real=True)
    X = (a, b, d)
    lap = lambda e: sum(sp.diff(e, v, 2) for v in X)
    g = lambda p, q, w: p**2 + q**2 + w**2
    zero(mean3(g, X, r) - (a**2 + b**2 + d**2 + r**2))
    u = sp.diff(t * mean3(g, X, c * t), t) + t
    zero(u - (a**2 + b**2 + d**2 + 3 * c**2 * t**2 + t))
    zero(u.diff(t, 2) - c**2 * lap(u))
    # 非対称な多項式で、導出の式と展開した式の一致
    g2 = lambda p, q, w: p**3 + p * q * w + q**2 + 1
    h2 = lambda p, q, w: p * w + 2 * q**2
    Wg, Wh = t * mean3(g2, X, c * t), t * mean3(h2, X, c * t)
    u = Wg.diff(t) + Wh
    zero(u.diff(t, 2) - c**2 * lap(u))
    zero(u.subs(t, 0) - g2(*X)); zero(u.diff(t).subs(t, 0) - h2(*X))
    G = lambda e: e * mean3(g2, X, e)
    H = lambda e: e * mean3(h2, X, e)
    v = (G(r + c * t) + G(r - c * t)) / 2 + sp.integrate(H(s), (s, r - c * t, r + c * t)) / (2 * c)
    zero(v.diff(r).subs(r, 0) - u)
    G2 = g2(*X)
    grad = [sp.diff(G2, v) for v in X]
    def integrand(p, q, w):
        sub = dict(zip(X, (p, q, w)))
        return G2.xreplace(sub) + sum(gr.xreplace(sub) * (y - v) for gr, y, v in zip(grad, (p, q, w), X)) + t * h2(p, q, w)
    zero(mean3(integrand, X, c * t) - u)
    # 焦点
    B = bpoly(3)
    zero(B.diff(s, 3) - (72 * s - 120 * s**3))
    u0 = (t * B.subs(s, t - 3)).diff(t)
    zero(u0 - (B + t * B.diff(s)).subs(s, t - 3))
    zero(u0.diff(t, 2) - (3 * B.diff(s, 2) + t * B.diff(s, 3)).subs(s, t - 3))
    assert u0.diff(t, 2).subs(t, 2) == 96
    u1 = t * bpoly(2).subs(s, t - 3)
    assert u1.diff(t).subs(t, 2) == 0 and u1.diff(t, 2).subs(t, 2) != 0


# ---------- 2次元と減衰 ----------
def radial3(rr, tt):
    f = lambda q: q * float(beta(3, q))
    lo, hi = max(rr - tt, -1), min(rr + tt, 1)
    return quad(f, lo, hi)[0] / (2 * rr) if lo < hi else 0.0


def poisson2(h, X, tt, cc=1.0):
    """台 |y|<1 の h に対する P_h。tt*cc > |X|+1 のとき。"""
    val = dblquad(lambda q, th: h(q * np.cos(th), q * np.sin(th)) * q
                  / np.sqrt(cc**2 * tt**2 - (q * np.cos(th) - X[0]) ** 2 - (q * np.sin(th) - X[1]) ** 2),
                  0, 2 * np.pi, 0, 1)[0]
    return val / (2 * np.pi * cc)


def decay():
    a, b = sp.symbols("a b", real=True)
    # 降下：射影した平均と3次元の平均の一致
    f = lambda p, q: p**2 + 3 * p * q + q**4 + p

    th = sp.Symbol("th", real=True)
    rho = sp.Symbol("rho", positive=True)
    e = sp.expand(f(a + c * t * rho * sp.cos(th), b + c * t * rho * sp.sin(th)))
    inner = sp.integrate(e, (th, 0, 2 * sp.pi))
    P = t / (2 * sp.pi) * sp.integrate(sp.expand(inner) * rho / sp.sqrt(1 - rho**2), (rho, 0, 1))
    zero(P - t * mean3(lambda p, q, w: f(p, q), (a, b, 0), c * t))
    zero(P.diff(t, 2) - c**2 * (P.diff(a, 2) + P.diff(b, 2)))
    zero(sp.integrate(s / sp.sqrt(c**2 * t**2 - s**2), (s, 0, c * t)) / c - t)
    u = sp.cos(c * t)
    zero(u.diff(t, 2) + c**2 * u)
    # 2次元の尾の評価
    th_ = np.linspace(0, 0.25, 50)
    assert np.all((1 - th_) ** -0.5 - 1 <= th_ + 1e-15)
    h = lambda p, q: (1 - p * p - q * q) ** 3
    X, cc = (1.5, -0.5), 1.7
    L = np.hypot(*X) + 1
    I = np.pi / 4
    for k in (2, 4, 8):
        tt = k * L / cc
        err = abs(tt * poisson2(h, X, tt, cc) - I / (2 * np.pi * cc**2))
        assert err <= L**2 / (2 * np.pi * cc**4 * tt**2) * I
    d2 = sp.Symbol("d2", nonnegative=True)
    zero(sp.diff(1 / (2 * sp.pi * c) / sp.sqrt(c**2 * t**2 - d2), t) + c * t / (2 * sp.pi) * (c**2 * t**2 - d2) ** -R(3, 2))
    # 3次元：球冠の面積 <= 2 pi R^2、評価
    for rr in (4, 6, 20):
        for dd in np.linspace(rr - 0.99, rr + 0.99, 9):
            cosang = (rr**2 + dd**2 - 1) / (2 * rr * dd)
            assert 2 * np.pi * rr**2 * (1 - cosang) <= 2 * np.pi
            assert (dd - 1) / rr > (rr - 2) / rr - 1e-12
            assert abs(radial3(dd, rr)) <= 1 / (2 * rr)
    close(radial3(7.0, 7.0), 1 / (16 * 7))
    assert radial3(3.0, 4.5) == 0
    # 図：1次元と3次元の最大値
    close(quad(lambda q: float(beta(3, q)), -1, 1)[0] / 2, 16 / 35)
    close(radial3(3, 3), 1 / 48)
    figure_signals()


def poisson2_at3(tt):
    """|x|=3、h=beta_3(|y|)、c=1 の P_h。受信点中心の極座標で s=tt*sin(a) と置く。"""
    d = 3.0

    def inner(a):
        q = tt * np.sin(a)
        if q <= d - 1 or q >= d + 1:
            return 0.0
        half = np.arccos(min(1.0, (d * d + q * q - 1) / (2 * d * q)))
        val = quad(lambda th: max(0.0, 1 - (d * d + q * q - 2 * d * q * np.cos(th))) ** 3,
                   -half, half, epsabs=1e-13)[0]
        return val * np.sin(a)

    pts = [np.arcsin(v / tt) for v in (d - 1, d, d + 1) if v < tt]
    return tt * quad(inner, 0, np.pi / 2, points=pts or None, epsabs=1e-13, limit=300)[0] / (2 * np.pi)


def figure_signals():
    """図の座標（小数3桁）を全点計算し直す。2次元は描いた点の最大値（t=3.3）で割る。"""
    one = {1.8: 0, 2: 0, 2.2: .003, 2.4: .033, 2.6: .126, 2.8: .290, 3: .5, 3.2: .710, 3.4: .874,
           3.6: .967, 3.8: .997, 4: 1, 9: 1}
    two = {1.8: 0, 2: 0, 2.2: .007, 2.4: .083, 2.6: .282, 2.8: .570, 3: .842, 3.1: .936, 3.2: .990,
           3.3: 1, 3.4: .970, 3.6: .829, 3.8: .668, 4: .562, 4.3: .471, 4.6: .412, 5: .357,
           5.5: .309, 6: .273, 7: .224, 8: .191, 9: .167}
    three = {1.8: 0, 2: 0, 2.2: .017, 2.4: .168, 2.6: .498, 2.8: .849, 2.9: .961, 3: 1, 3.1: .961,
             3.2: .849, 3.4: .498, 3.6: .168, 3.8: .017, 4: 0, 9: 0}
    for tt, v in one.items():
        lo, hi = max(3 - tt, -1), min(3 + tt, 1)
        val = quad(lambda q: float(beta(3, q)), lo, hi)[0] / 2 if lo < hi else 0.0
        close(val / (16 / 35), v, 6e-4)
    for tt, v in three.items():
        close(radial3(3, tt) * 48, v, 6e-4)
    top = poisson2_at3(3.3)
    assert max(two, key=two.get) == 3.3
    for tt, v in two.items():
        close(poisson2_at3(tt) / top, v, 6e-4)
    # 連続な時刻での最大値は t=3.3 の値より大きい
    assert poisson2_at3(3.2737) > top


# ---------- デュアメル、比較、適切性 ----------
def misc():
    a, b, d, tau = sp.symbols("a b d tau", real=True)
    X = (a, b, d)
    f = lambda p, q, w, tt: p**2 + q * tt + tt**2
    w = (t - tau) * mean3(lambda p, q, z: f(p, q, z, tau), X, c * (t - tau))
    u = sp.integrate(sp.expand(w), (tau, 0, t))
    zero(u.diff(t, 2) - c**2 * sum(u.diff(v, 2) for v in X) - f(a, b, d, t))
    zero(u.subs(t, 0)); zero(u.diff(t).subs(t, 0))
    # 遅延ポテンシャルの体積積分（数値）
    fn = lambda p, q, z, tt: p**2 + q * tt + tt**2
    X0, T0, C0 = (0.3, -0.2, 0.5), 0.9, 1.4
    mus, wm = np.polynomial.legendre.leggauss(12)
    phs = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    MU, PH = np.meshgrid(mus, phs, indexing="ij")
    om = np.stack([np.sqrt(1 - MU**2) * np.cos(PH), np.sqrt(1 - MU**2) * np.sin(PH), MU], -1)
    def shell(rho):
        Y = np.array(X0) + rho * om
        val = fn(Y[..., 0], Y[..., 1], Y[..., 2], T0 - rho / C0)
        surf = rho**2 * (wm[:, None] * val).sum() * (2 * np.pi / 24)
        return surf / (4 * np.pi * C0**2 * rho)
    close(quad(shell, 0, C0 * T0)[0], float(u.subs({a: 0.3, b: -0.2, d: 0.5, t: 0.9, c: 1.4})))
    zero(sp.integrate(t - tau, (tau, 0, t)) - t**2 / 2)
    # 最大値原理
    u = sp.cos(x) * sp.sin(t)
    zero(u.diff(t, 2) - u.diff(x, 2))
    zero(u.subs(x, sp.pi / 2)); zero(u.subs(x, -sp.pi / 2)); assert u.subs({x: 0, t: sp.pi / 2}) == 1
    # 時間反転
    F = sp.Function("F")
    u = F(x - c * t) + sp.sin(x + c * t)
    T = sp.Symbol("T", positive=True)
    w = u.subs(t, T - s)
    zero(w.diff(s, 2) - c**2 * w.diff(x, 2))
    zero(w.diff(s).subs(s, 0) + u.diff(t).subs(t, T))
    zero((sp.sin(c * t) * sp.cos(x)).subs(t, sp.pi / c))
    # 適切性の反例
    k = sp.Symbol("k", positive=True)
    B = bpoly(4)
    assert B.subs(s, R(1, 2)) == R(81, 256) and B.diff(s).subs(s, R(1, 2)) == R(-27, 16)
    uk = (t * B.subs(s, k * (c * t - 1)) / k).diff(t)
    val = uk.subs(t, (1 + 1 / (2 * k)) / c)
    zero(val - (R(81, 256) / k - R(27, 16) * (1 + 1 / (2 * k))))
    assert sp.limit(val, k, sp.oo) == R(-27, 16)
    lam = sp.Symbol("lam", positive=True)
    ul = (t * B.subs(s, k * (c * t / lam - 1)) / k).diff(t)
    zero(ul.subs(t, lam * (1 + 1 / (2 * k)) / c) - val)


# ---------- 数値実験 ----------
def numeric():
    cc, tt = 1.5, 0.8
    rad = cc * tt
    Ns = np.array([8, 16, 32, 64])

    def setup(modes, X, const):
        h = lambda P: const + sum(A * np.cos(P @ k + p) for k, A, p in modes)
        ex = const * tt + sum(A * np.cos(k @ X + p) * np.sin(cc * np.linalg.norm(k) * tt) / (cc * np.linalg.norm(k))
                              for k, A, p in modes)
        return h, ex

    h3, ex3 = setup([(np.array([1.0, 2, 2]), 1.0, 0.3), (np.array([0, -1.0, 2]), 0.7, 1.1)], np.array([0.2, -0.4, 0.5]), 0)
    h2, ex2 = setup([(np.array([1.5, 2]), 1.0, 0.3), (np.array([0, 1.5]), 0.7, 1.1)], np.array([0.2, -0.4]), 2.0)
    x3, x2 = np.array([0.2, -0.4, 0.5]), np.array([0.2, -0.4])

    def q3(N):
        Z, F = np.meshgrid(-1 + (np.arange(N) + .5) * 2 / N, (np.arange(2 * N) + .5) * np.pi / N, indexing="ij")
        S = np.sqrt(1 - Z**2)
        return tt * h3(x3 + rad * np.stack([S * np.cos(F), S * np.sin(F), Z], -1)).mean()

    def q2(N):
        T, F = np.meshgrid((np.arange(N) + .5) * np.pi / 2 / N, (np.arange(4 * N) + .5) * np.pi / (2 * N), indexing="ij")
        P = x2 + rad * np.stack([np.sin(T) * np.cos(F), np.sin(T) * np.sin(F)], -1)
        return tt * (h2(P) * np.sin(T)).mean() * np.pi / 2

    def q2bad(N):
        S, F = np.meshgrid((np.arange(N) + .5) / N, (np.arange(4 * N) + .5) * np.pi / (2 * N), indexing="ij")
        P = x2 + rad * np.stack([S * np.cos(F), S * np.sin(F)], -1)
        return tt * (h2(P) * S / np.sqrt(1 - S**2)).mean()

    # 図に載せた誤差（3次元、2次元の置換、失敗例）
    plotted = {"q3": [4.2262e-3, 1.0704e-3, 2.6840e-4, 6.7151e-5],
               "q2": [4.6483e-3, 1.1566e-3, 2.8881e-4, 7.2181e-5],
               "q2bad": [2.3424e-1, 1.6659e-1, 1.1805e-1, 8.3537e-2]}
    # 失敗例の主要項は H*zeta(1/2,1/2)/sqrt(2)*N^(-1/2)（H は円周上の h の平均の t 倍）
    zeta_half = -0.6048986434216304
    H = tt * quad(lambda a: h2(x2 + rad * np.array([np.cos(a), np.sin(a)])), 0, 2 * np.pi)[0] / (2 * np.pi)
    close((q2bad(1024) - ex2) * 1024**0.5, H * zeta_half / np.sqrt(2), 1e-3)
    # 方位角の分割は誤差に効かない（2次元の置換で分割を4倍にして比べる）
    for N in Ns:
        T, F = np.meshgrid((np.arange(N) + .5) * np.pi / 2 / N, (np.arange(16 * N) + .5) * np.pi / (8 * N), indexing="ij")
        P = x2 + rad * np.stack([np.sin(T) * np.cos(F), np.sin(T) * np.sin(F)], -1)
        close(tt * (h2(P) * np.sin(T)).mean() * np.pi / 2, q2(N), 1e-10)
        Z, F = np.meshgrid(-1 + (np.arange(N) + .5) * 2 / N, (np.arange(8 * N) + .5) * np.pi / (4 * N), indexing="ij")
        S = np.sqrt(1 - Z**2)
        close(tt * h3(x3 + rad * np.stack([S * np.cos(F), S * np.sin(F), Z], -1)).mean(), q3(N), 1e-8)

    for q, ex, order, shown in ((q3, ex3, 2, 1.99), (q2, ex2, 2, 2.00), (q2bad, ex2, 0.5, 0.50)):
        err = np.array([abs(q(N) - ex) for N in Ns])
        assert np.allclose(err, plotted[q.__name__], rtol=1e-4)
        slope = np.polyfit(np.log(1 / Ns), np.log(err), 1)[0]
        print(q.__name__, "slope %.3f" % slope)
        assert abs(slope - order) < 0.2 and round(slope, 2) == shown


# ---------- 演習 ----------
def exercises():
    B = bpoly(3)
    I = sp.integrate(B, (s, -1, 1))
    assert I == R(32, 35) and I / 4 == R(8, 35)
    # A1
    u = lambda X: 0.25 * quad(lambda q: float(beta(3, q)), max(-1, X - 6), min(1, X + 6))[0] if abs(X) < 7 else 0
    assert u(6.9) > 0 and u(-6.9) > 0 and u(7) == 0
    g = sp.Function("g")
    zero(((g(x + 2 * t) + g(x - 2 * t)) / 2 - (g(x + 2 * t) - g(x - 2 * t)) / 2) - g(x - 2 * t))
    # A2
    assert radial3(5, 3.9) == 0 and radial3(5, 4) == 0 and radial3(5, 5) > 0 and radial3(5, 6) == 0
    assert poisson2(lambda p, q: (1 - p * p - q * q) ** 3, (5, 0), 10) > 0
    # A2(2) の滑らかな山：|x0|=5 の球面平均は 4<t<6 で正、その外で 0
    def bump_mean(tt, d=5.0):
        def f(mu):
            q2 = d * d + tt * tt + 2 * d * tt * mu
            return np.exp(-1 / (1 - q2)) if q2 < 1 else 0.0
        top = min(1.0, (1 - d * d - tt * tt) / (2 * d * tt))
        return quad(f, -1, top, epsabs=1e-14)[0] / 2 if top > -1 else 0.0

    assert all(bump_mean(v) > 0 for v in (4.2, 5, 5.8)) and all(bump_mean(v) == 0 for v in (3.9, 4, 6, 6.1))
    # A3
    a = sp.Symbol("a", real=True)
    mu = sp.Symbol("mu")
    assert sp.integrate(2 * sp.pi * mu**2, (mu, -1, 1)) == 4 * sp.pi / 3
    M = mean3(lambda p, q, w: p**2, (a, 0, 0), r)
    zero(M - (a**2 + r**2 / 3))
    zero(M.diff(r, 2) + 2 / r * M.diff(r) - 2)
    zero((t * M.subs(r, c * t)).diff(t) - (a**2 + c**2 * t**2))
    # B1
    y = sp.Symbol("y", real=True)
    gg = lambda e: sp.exp(-e**2)
    hh = lambda e: (1 + e) * sp.exp(-e**2)
    Am, Ap = (gg(y).diff(y) - hh(y) / 2) / 2, (gg(y).diff(y) + hh(y) / 2) / 2
    fm, fp = sp.lambdify(y, Am), sp.lambdify(y, Ap)
    def en(tt):
        m, p = (lambda z: fm(z - 2 * tt)), (lambda z: fp(z + 2 * tt))
        K = quad(lambda z: 2 * (p(z) - m(z)) ** 2, -30, 30, limit=400)[0]
        Pp = quad(lambda z: 2 * (p(z) + m(z)) ** 2, -30, 30, limit=400)[0]
        mom = quad(lambda z: 2 * (p(z) - m(z)), -30, 30, limit=400)[0]
        return K, Pp, mom
    K0, P0, m0 = en(0); K1, P1, m1 = en(6)
    close(K1, P1, 1e-7); close(K1, (K0 + P0) / 2, 1e-7); close(m0, m1, 1e-7)
    u = dal(gg, lambda e: 0 * e, y, t)
    diff = sp.integrate(sp.expand((u.diff(t) ** 2 - c**2 * u.diff(y) ** 2) / 2), (y, -sp.oo, sp.oo))
    zero(diff + 2 * c**2 * sp.sqrt(sp.pi / 2) * sp.exp(-2 * c**2 * t**2) * (R(1, 4) - c**2 * t**2))
    # B2
    assert sp.integrate(s * B, (s, 0, 1)) == R(1, 8)
    close(radial3(5, 5), 1 / 80)
    G4 = s * bpoly(4)
    assert sp.integrate(G4, (s, -1, 1)) == 0 and G4.subs(s, R(1, 2)) > 0 > G4.subs(s, R(-1, 2))
    # B3
    assert sp.integrate(s * (1 - s**2) ** R(5, 2), (s, 0, 1)) == R(1, 7)
    assert 2 * sp.pi * R(1, 8) / (2 * sp.pi) == R(1, 8)
    close(100 * poisson2(lambda p, q: (1 - p * p - q * q) ** 3, (0, 0), 100), 1 / 8, 1e-4)
    close(poisson2(lambda p, q: p * (1 - p * p - q * q) ** 3, (0, 0), 3), 0, 1e-9)
    # C1
    A = 1 + sp.sin(y) / 2
    U = sp.Function("U")(y, t)
    ea = (U.diff(t) ** 2 + A * U.diff(y) ** 2) / 2
    zero((ea.diff(t) - (A * U.diff(t) * U.diff(y)).diff(y)).subs(U.diff(t, 2), (A * U.diff(y)).diff(y)))
    wv = sp.cos(y + 4 - 2 * c * t)
    zero(wv.diff(t, 2) - 4 * c**2 * wv.diff(y, 2))
    assert beta(3, np.linspace(-2, 2, 9) + 4).max() == 0 and beta(3, 0.0) == 1
    # C2
    V = sp.Function("V")(r)
    Lop = lambda f: f.diff(r, 2) + 4 / r * f.diff(r)
    Top = lambda f: r**2 * f.diff(r) + 3 * r * f
    zero(Top(V).diff(r, 2) - (r**2 * V.diff(r, 3) + 7 * r * V.diff(r, 2) + 8 * V.diff(r)))
    zero(Top(V).diff(r, 2) - Top(Lop(V)))
    zero((r**3 * V).diff(r) - r * Top(V))
    # 5次元の球対称な固有モードで (4) を確かめる
    k = sp.Symbol("k", positive=True)
    mode = (sp.sin(k * r) - k * r * sp.cos(k * r)) / (k * r) ** 3  # 中心で 1/3
    zero(Lop(mode) + k**2 * mode)
    sol = 3 * mode * sp.sin(c * k * t) / (c * k)
    psi = 3 * mode
    claim = t * psi.subs(r, c * t) + c * t**2 / 3 * psi.diff(r).subs(r, c * t)
    zero(sp.limit(sol, r, 0) - claim)
    # C3
    kap, z, ph, al = sp.symbols("kap z ph al", positive=True)
    u1 = sp.Function("u")(y, t)
    w = u1 * sp.cos(kap * z)
    zero(w.diff(t, 2) - c**2 * (w.diff(y, 2) + w.diff(z, 2)) - (u1.diff(t, 2) - c**2 * u1.diff(y, 2) + c**2 * kap**2 * u1) * sp.cos(kap * z))
    close(quad(lambda f: np.sin(0.7 * np.cos(f)), 0, 2 * np.pi)[0], 0)
    J = lambda q: quad(lambda f: np.cos(q * np.cos(f)), 0, 2 * np.pi)[0] / (2 * np.pi)
    # h=cos(mx) の厳密解と比べる
    m, K, C0, X0, T0 = 1.3, 0.8, 1.2, 0.4, 1.1
    om = C0 * np.hypot(m, K)
    val = quad(lambda e: np.cos(m * e) * J(K * np.sqrt(max(C0**2 * T0**2 - (X0 - e) ** 2, 0))), X0 - C0 * T0, X0 + C0 * T0)[0] / (2 * C0)
    close(val, np.cos(m * X0) * np.sin(om * T0) / om, 1e-7)
    assert J(0.5) >= np.cos(0.5) > 0
    assert quad(lambda e: float(beta(3, e)) * J(0.25 * np.sqrt(4 - e * e)), -1, 1)[0] > 0


if __name__ == "__main__":
    for fn in (one_dim, energy, kirchhoff, decay, misc, numeric, exercises):
        fn()
        print("ok", fn.__name__)
    print("all ok")
