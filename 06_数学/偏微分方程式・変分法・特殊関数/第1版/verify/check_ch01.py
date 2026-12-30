"""第1章（1階偏微分方程式と特性曲線）の検算。乱数は使わない。不一致なら AssertionError で非0終了。
figure を付けて実行すると、図 figs/ch01_upwind.pdf も作り直す。"""
import numpy as np
import sympy as sp
from scipy.integrate import quad, dblquad, solve_ivp

x, y, t, r, s, a = sp.symbols("x y t r s a", real=True)
k, d, lam, kap = sp.symbols("k delta lambda kappa", positive=True)
Z = lambda e: sp.simplify(e) == 0


def transport():
    c = sp.Rational(3, 2)
    g = lambda z: sp.sin(z)
    h = lambda z, q: z**2 * q
    u = g(x - c*t) + sp.integrate(h(x - c*(t - r), r), (r, 0, t))
    assert Z(sp.diff(u, t) + c*sp.diff(u, x) - h(x, t)) and Z(u.subs(t, 0) - g(x))
    # 例1.x の最大の位置
    u = 1/(1 + (x - 2*t)**2)
    assert Z(sp.diff(u, t) + 2*sp.diff(u, x))


def linear():
    # b=x, u=g(x e^{-t})
    u = sp.sin(x*sp.exp(-t))
    assert Z(sp.diff(u, t) + x*sp.diff(u, x))
    # 公式 (1.x): b=x, c=1, h=1
    g = lambda z: z**2
    u = g(x*sp.exp(-t))*sp.exp(-t) + sp.integrate(sp.exp(-(t - r)), (r, 0, t))
    assert Z(sp.diff(u, t) + x*sp.diff(u, x) + u - 1)
    # (H2) を外した反例 b=x^2: psi(k)=k^2 (k>0)
    u = (t + 1/x)**2
    assert Z(sp.diff(u, t) + x**2*sp.diff(u, x))
    # 演習 A1
    u = sp.exp(-t)/(1 + (x - 2*t)**2)
    assert Z(sp.diff(u, t) + 2*sp.diff(u, x) + u)
    assert u.subs({x: 6, t: 3}) == sp.exp(-3)


def quasilinear():
    w = x - y
    u = w/(1 - w*y)
    assert Z(sp.diff(u, x) + sp.diff(u, y) - u**2) and Z(u.subs(y, 0) - x)
    assert sp.Matrix([[1, 1], [1, 0]]).det() == -1
    # 反例 (H3): g=r なら u=x+phi(x-y)
    u = x + sp.sin(x - y)
    assert Z(sp.diff(u, x) + sp.diff(u, y) - 1) and Z(u.subs({x: r, y: r}) - r)
    assert sp.Matrix([[1, 1], [1, 1]]).det() == 0
    assert sp.Matrix([[1, 1], [0, 3*r**2]]).det() == 3*r**2
    # 演習 B1
    g = sp.sin
    u = y**2*g(x/y)
    assert Z(x*sp.diff(u, x) + y*sp.diff(u, y) - 2*u) and Z(u.subs(y, 1) - g(x))
    assert sp.Matrix([[r, 1], [1, 0]]).det() == -1
    u = y**2*sp.cos(x/y - 1)          # y=x 上で s^2
    assert Z(x*sp.diff(u, x) + y*sp.diff(u, y) - 2*u) and Z(u.subs({x: s, y: s}) - s**2)


def burgers():
    # 壊れる時刻（例題）
    u0 = 1/(1 + x**2)
    d1 = sp.diff(u0, x)
    xs = 1/sp.sqrt(3)
    assert Z(sp.diff(d1, x) - (6*x**2 - 2)/(1 + x**2)**3)
    m = sp.simplify(d1.subs(x, xs))
    assert Z(m + 3*sp.sqrt(3)/8) and Z(-1/m - 8*sp.sqrt(3)/9)
    assert abs(float(-1/m) - 1.540) < 5e-4
    grid = np.linspace(-20, 20, 400001)
    assert abs(min(-2*grid/(1 + grid**2)**2) - float(m)) < 1e-8
    # arctan の例
    d1 = sp.diff(-x + sp.atan(x), x)
    assert Z(d1 - (-1 + 1/(1 + x**2)))
    assert np.all(1 - 1 + 1/(1 + grid**2) > 0)          # t=1 の dX/dy
    # 演習 A3
    d3 = sp.diff(-x/(1 + x**2), x)
    assert Z(d3 - (x**2 - 1)/(1 + x**2)**2)
    f3 = sp.lambdify(x, d3)
    assert abs(f3(grid).min() + 1) < 1e-12
    assert set(sp.solve(sp.diff(d3, x), x)) == {0, sp.sqrt(3), -sp.sqrt(3)}
    # 演習 B2 の t<1
    u = (1 - x)/(1 - t)
    assert Z(sp.diff(u, t) + u*sp.diff(u, x))
    assert Z(u.subs(x, t) - 1) and u.subs(x, 1) == 0
    assert sp.Rational(1, 3)/sp.Rational(1, 2) == sp.Rational(2, 3)
    # 演習 C2
    E = (1 - sp.exp(-kap*t))/kap
    X = y + sp.sin(y)*E
    U = sp.sin(y)*sp.exp(-kap*t)
    assert Z(sp.diff(X, t) - U) and Z(sp.diff(U, t) + kap*U)
    m, kv = -3.0, 1.0
    T = -np.log(1 + kv/m)/kv
    assert abs((1 - np.exp(-kv*T))/kv + 1/m) < 1e-12


def bump(z, c, w):
    q = (z - c)/w
    return np.where(np.abs(q) < 1, (1 - q**2)**3, 0.0)


def dbump(z, c, w):
    q = (z - c)/w
    return np.where(np.abs(q) < 1, -6*q*(1 - q**2)**2/w, 0.0)


def weak():
    """積分形の式の左辺を、u が区分的に一定か x/t のとき数値積分で評価する。"""
    tc, tw, xc, xw = 0.5, 1.0, 0.4, 1.3   # t=0 を台に含むテスト関数
    phi = lambda xx, tt: float(bump(xx, xc, xw)*bump(tt, tc, tw))

    def residual(u, breaks, u0):
        def inner(tt):
            pts = [p for p in breaks(tt) if xc - xw < p < xc + xw]
            f = lambda xx: (u(xx, tt)*float(bump(xx, xc, xw)*dbump(tt, tc, tw))
                            + 0.5*u(xx, tt)**2*float(dbump(xx, xc, xw)*bump(tt, tc, tw)))
            return quad(f, xc - xw, xc + xw, points=pts or None, limit=200)[0]
        A = quad(inner, 0, tc + tw, limit=200)[0]
        B = quad(lambda xx: u0(xx)*phi(xx, 0), xc - xw, xc + xw, points=[0])[0]
        return A + B

    u0 = lambda xx: 1.0 if xx > 0 else 0.0
    rare = lambda xx, tt: 0.0 if xx < 0 else (1.0 if xx > tt else xx/tt)
    shock = lambda xx, tt: 1.0 if xx > tt/2 else 0.0
    al = 0.6
    fam = lambda xx, tt: (0.0 if xx < al*tt/2 else al if xx < al*tt else xx/tt if xx < tt else 1.0)
    for u, br in [(rare, lambda q: [0, q]), (shock, lambda q: [q/2]),
                  (fam, lambda q: [al*q/2, al*q, q])]:
        assert abs(residual(u, br, u0)) < 1e-6
    wrong = lambda xx, tt: 1.0 if xx > 2*tt/3 else 0.0
    assert abs(residual(wrong, lambda q: [2*q/3], u0)) > 1e-2
    # (H3) を外した反例: 時刻で跳ぶと左辺は -∫phi(x,1)dx
    jump = lambda xx, tt: 1.0 if tt >= 1 else 0.0
    val = quad(lambda tt: quad(lambda xx: float(bump(xx, xc, xw)*dbump(tt, tc, tw))
                               + 0.5*float(dbump(xx, xc, xw)*bump(tt, tc, tw)),
                               xc - xw, xc + xw)[0], 1, tc + tw)[0]
    assert abs(val + quad(lambda xx: phi(xx, 1), xc - xw, xc + xw)[0]) < 1e-8 and abs(val) > 0.1


def p0m(z):
    return 15/16*(1 - (z - 1)**2)**2 if 0 <= z <= 2 else 0.0


def continuity():
    # 例: b=k-delta x
    p0 = sp.Function("p0")
    p = sp.exp(d*t)*p0(k/d + (x - k/d)*sp.exp(d*t))
    assert Z((sp.diff(p, t) + sp.diff((k - d*x)*p, x)).doit())
    # 反例 b=x^2 の方程式と質量
    f = p0(x/(1 + t*x))/(1 + t*x)**2
    assert Z((sp.diff(f, t) + sp.diff(x**2*f, x)).doit())
    assert abs(quad(p0m, 0, 2)[0] - 1) < 1e-12
    for tt, mass in [(0.4, 1.0), (1.0, 0.5)]:
        dens = lambda xx: p0m(xx/(1 + tt*xx))/(1 + tt*xx)**2 if 1 + tt*xx > 0 else 0.0
        total = quad(dens, -1/tt + 1e-9, 0)[0] + quad(dens, 0, np.inf, limit=400)[0]
        assert abs(total - mass) < 1e-6, (tt, total)
        left = quad(dens := (lambda xx: p0m(xx/(1 + tt*xx))/(1 + tt*xx)**2),
                    -np.inf, -1/tt - 1e-9, limit=400)[0]
        assert abs(total + left - 1) < 1e-6
    # 演習 A2
    x1, x2 = sp.symbols("x1 x2")
    p = sp.exp(2*t)/(2*sp.pi)*sp.exp(-sp.exp(2*t)*(x1**2 + x2**2)/2)
    assert Z(sp.diff(p, t) + sp.diff(-x1*p, x1) + sp.diff(-x2*p, x2))
    # 演習 B3
    p = 1/(sp.pi*(1 + x**2))
    assert Z(sp.diff((1 + x**2)*p, x))
    q = sp.Function("q")
    p = q(sp.atan(x) - t)/(1 + x**2)
    assert Z((sp.diff(p, t) + sp.diff((1 + x**2)*p, x)).doit())

    def qv(th):
        if th >= -np.pi/2:
            return 1/np.pi
        w = th + np.pi/2
        return max(0.0, 1 - w*w)**2/np.pi
    for tt in (0.5, 2.0):
        mass = quad(lambda th: qv(th - tt), -np.pi/2, np.pi/2,
                    points=[-np.pi/2 + tt, -np.pi/2 + tt - 1] if tt > 1 else [-np.pi/2 + tt])[0]
        w = min(tt, 1.0)
        exact = (np.pi - tt + (w - 2*w**3/3 + w**5/5))/np.pi
        assert abs(mass - exact) < 1e-8 and abs(mass - 1) > 1e-3
    assert abs(1 - 2/3 + 1/5 - 8/15) < 1e-15


def pgf():
    n = sp.symbols("n", integer=True, nonnegative=True)
    q = sp.exp(-d*t)
    G = (1 - (1 - s)*q)**n*sp.exp(k/d*(s - 1)*(1 - q))
    L = n*sp.log(1 - (1 - s)*q) + k/d*(s - 1)*(1 - q)      # log G
    assert Z(sp.diff(L, t) - (s - 1)*(k - d*sp.diff(L, s))) and Z(G.subs(t, 0) - s**n)
    # 前進方程式を打ち切って数値積分し、二項+ポアソンと比べる
    kv, dv, n0, T, M = 5.0, 1.0, 3, 0.7, 60

    def rhs(_, p):
        m = np.arange(M)
        out = -(kv + dv*m)*p
        out[1:] += kv*p[:-1]
        out[:-1] += dv*m[1:]*p[1:]
        return out
    init = np.zeros(M)
    init[n0] = 1
    sol = solve_ivp(rhs, (0, T), init, rtol=1e-11, atol=1e-13).y[:, -1]
    from scipy.stats import binom, poisson
    qv = np.exp(-dv*T)
    exact = np.convolve(binom.pmf(np.arange(n0 + 1), n0, qv),
                        poisson.pmf(np.arange(M), kv/dv*(1 - qv)))[:M]
    assert np.max(np.abs(sol[:30] - exact[:30])) < 1e-8
    # 演習 B4（ユール過程）
    e = sp.exp(-lam*t)
    G = e*s/(1 - (1 - e)*s)
    assert Z(sp.diff(G, t) - lam*s*(s - 1)*sp.diff(G, s)) and Z(G.subs(t, 0) - s)
    L = 3*sp.log(G)
    assert Z(sp.diff(L, t) - lam*s*(s - 1)*sp.diff(L, s))
    from scipy.stats import nbinom
    qv, ss = 0.4, 0.7
    tot = sum(nbinom.pmf(m - 3, 3, qv)*ss**m for m in range(3, 200))
    assert abs(tot - (qv*ss/(1 - (1 - qv)*ss))**3) < 1e-12


def age():
    young = 100*(1 + t - a)/(1 + a)
    old = 100/((1 + a)*(1 + a - t))
    for f in (young, old):
        assert Z(sp.diff(f, t) + sp.diff(f, a) + f/(1 + a))
    assert Z(young.subs(a, t) - old.subs(a, t))
    assert Z(sp.diff(young, a).subs(a, t) - sp.diff(old, a).subs(a, t))
    assert Z(young.subs(a, 0) - 100*(1 + t)) and Z(old.subs(t, 0) - 100/(1 + a)**2)
    assert Z(young.subs({a: 2, t: 5}) - sp.Rational(400, 3))
    assert Z(old.subs({a: 5, t: 2}) - sp.Rational(100, 24))


def duality():
    # 演習 C1 の恒等式: b=sin x, コンパクト台の p(x,0)
    b = np.sin
    def flow(y0, T):
        return solve_ivp(lambda _, z: b(z), (0, T), np.atleast_1d(y0), rtol=1e-11, atol=1e-12).y[:, -1]
    p0 = lambda z: np.where(np.abs(z - 1) < 1, (1 - (z - 1)**2)**3, 0.0)
    T = 1.3
    xs = np.linspace(-1, 4, 2001)
    back = flow(xs, -T)
    eps = 1e-5
    det = (flow(xs + eps, -T) - flow(xs - eps, -T))/(2*eps)
    pt = p0(back)*det
    phi = np.cos
    lhs = np.trapz(phi(xs)*pt, xs)
    ys = np.linspace(0, 2, 2001)
    rhs = np.trapz(phi(flow(ys, T))*p0(ys), ys)
    assert abs(lhs - rhs) < 1e-5, (lhs, rhs)


def numerics():
    b = lambda z: 1 + 0.5*np.sin(z)

    def back(xx, T, n):
        h = -T/n
        z = np.array(xx, dtype=float)
        for _ in range(n):
            k1 = b(z); k2 = b(z + h*k1/2); k3 = b(z + h*k2/2); k4 = b(z + h*k3)
            z = z + h*(k1 + 2*k2 + 2*k3 + k4)/6
        return z
    test = np.linspace(0, 2*np.pi, 200, endpoint=False)
    ref = back(test, 1.0, 2000)
    rk = [np.max(np.abs(back(test, 1.0, n) - ref)) for n in (10, 20, 40)]
    up = []
    for N in (100, 200, 400):
        dx = 2*np.pi/N
        xx = dx*np.arange(N)
        steps = int(np.ceil(1.0/(0.5*dx/1.5)))
        dt = 1.0/steps
        nu = b(xx)*dt/dx
        assert nu.max() <= 1
        U = np.sin(xx)
        for _ in range(steps):
            U = U - nu*(U - np.roll(U, 1))
        up.append(np.max(np.abs(U - np.sin(back(xx, 1.0, 2000)))))
    ork = [np.log2(rk[i]/rk[i+1]) for i in range(2)]
    oup = [np.log2(up[i]/up[i+1]) for i in range(2)]
    print("RK4 errors", ["%.3e" % v for v in rk], "orders", ["%.3f" % v for v in ork])
    print("upwind errors", ["%.4e" % v for v in up], "orders", ["%.3f" % v for v in oup])
    assert all(abs(o - 4) < 0.2 for o in ork) and all(abs(o - 1) < 0.2 for o in oup)
    return rk, ork, up, oup


def upwind_stability(N=100, T=4.0):
    """風上差分の正常な例（max nu <= 0.5）と、条件 nu <= 1 を破った失敗例（max nu 約2）。"""
    b = lambda z: 1 + 0.5*np.sin(z)
    dx = 2*np.pi/N
    xx = dx*np.arange(N)
    z, n = xx.copy(), 8000
    h = -T/n
    for _ in range(n):
        k1 = b(z); k2 = b(z + h*k1/2); k3 = b(z + h*k2/2); k4 = b(z + h*k3)
        z = z + h*(k1 + 2*k2 + 2*k3 + k4)/6
    ref = np.sin(z)
    out = []
    for c in (0.5, 2.0):
        M = int(np.ceil(1.5*T/(c*dx)))
        nu = b(xx)*(T/M)/dx
        U = np.sin(xx)
        for _ in range(M):
            U = U - nu*(U - np.roll(U, 1))
        out.append((nu.max(), U))
    (nu1, U1), (nu2, U2) = out
    print("stability: max nu %.3f max|U| %.3f, max nu %.3f max|U| %.1f"
          % (nu1, np.abs(U1).max(), nu2, np.abs(U2).max()))
    assert nu1 <= 0.5 and np.abs(U1).max() <= 1
    assert 1.9 < nu2 < 2 and np.abs(U2).max() > 10
    return xx, ref, out


def figure():
    import pathlib
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    xx, ref, out = upwind_stability()
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.6))
    for axis, (nu, U) in zip(ax, out):
        axis.plot(xx, U, color="C0", lw=1.2, label="upwind")
        axis.plot(xx, ref, "k--", lw=1.0, label="reference")
        axis.set_title(r"$\max\,\nu_j=%.2f$" % nu, fontsize=10)
        axis.set_xlabel("$x$")
    ax[0].set_ylabel("$u(x,4)$")
    ax[0].legend(fontsize=8)
    fig.tight_layout()
    out_path = pathlib.Path(__file__).resolve().parent.parent / "figs" / "ch01_upwind.pdf"
    fig.savefig(out_path, metadata={"CreationDate": None})


if __name__ == "__main__":
    import sys
    for f in (transport, linear, quasilinear, burgers, weak, continuity, pgf, age, duality, numerics,
              upwind_stability):
        f()
        print("ok", f.__name__)
    if len(sys.argv) > 1 and sys.argv[1] == "figure":
        figure()
    print("すべて通過")
