"""第17章の本文・例・解答の式と数値の検算。不一致なら assert で非0終了する。

本文の式を写して微分するだけにせず、記号変分（sympy の euler_equations）、
玉の列（行列の固有値）、数値積分、差分法の時間発展と突き合わせる。
"""
import numpy as np
import sympy as sp
from scipy.integrate import dblquad, quad
from scipy.linalg import eigh
from scipy.optimize import brentq
from sympy.calculus.euler import euler_equations

t, x, y, z = sp.symbols("t x y z")


def residual(eqs):
    return [sp.expand(e.lhs - e.rhs) for e in eqs]


def check_symbolic():
    r, T, c, mu, s, Tm, EI, D = sp.symbols("rho T c mu sigma Tm EI D", positive=True)
    u = sp.Function("u")(t, x)
    # 弦、クライン・ゴルドン、膜、梁、補助の場
    (e,) = residual(euler_equations(r * u.diff(t) ** 2 / 2 - T * u.diff(x) ** 2 / 2, u, [t, x]))
    assert sp.simplify(e - (-r * u.diff(t, 2) + T * u.diff(x, 2))) == 0
    (e,) = residual(euler_equations(u.diff(t) ** 2 / 2 - c**2 * u.diff(x) ** 2 / 2 - mu**2 * u**2 / 2, u, [t, x]))
    assert sp.simplify(e + u.diff(t, 2) - c**2 * u.diff(x, 2) + mu**2 * u) == 0
    w = sp.Function("w")(t, x, y)
    f = sp.Function("f")(t, x, y)
    (e,) = residual(euler_equations(s * w.diff(t) ** 2 / 2 - Tm * (w.diff(x) ** 2 + w.diff(y) ** 2) / 2 + f * w, w, [t, x, y]))
    assert sp.simplify(e - (-s * w.diff(t, 2) + Tm * (w.diff(x, 2) + w.diff(y, 2)) + f)) == 0
    (e,) = residual(euler_equations(r * u.diff(t) ** 2 / 2 - EI * u.diff(x, 2) ** 2 / 2, u, [t, x]))
    assert sp.simplify(e + r * u.diff(t, 2) + EI * u.diff(x, 4)) == 0
    p = sp.Function("p")(t, x)
    eu, ep = residual(euler_equations(p * (u.diff(t) - D * u.diff(x, 2)), [u, p], [t, x]))
    assert sp.simplify(eu + p.diff(t) + D * p.diff(x, 2)) == 0
    assert sp.simplify(ep - (u.diff(t) - D * u.diff(x, 2))) == 0
    # 減衰振動子（B3(2)）
    m, g, k = sp.symbols("m gamma k", positive=True)
    q = sp.Function("q")(t)
    (e,) = residual(euler_equations(-sp.exp(g * t / m) * (m * q.diff(t) ** 2 / 2 - k * q**2 / 2), q, t))
    assert sp.simplify(e - sp.exp(g * t / m) * (m * q.diff(t, 2) + g * q.diff(t) + k * q)) == 0
    # B3(1)：P_M と形式的な共役の差
    M = sp.Function("M")(t, x)
    h = sp.Function("h")(t, x)
    diff = M * (h.diff(t) - D * h.diff(x, 2)) - (-(M * h).diff(t) - D * (M * h).diff(x, 2))
    want = 2 * M * h.diff(t) + M.diff(t) * h + 2 * D * M.diff(x) * h.diff(x) + D * M.diff(x, 2) * h
    assert sp.simplify(diff - want) == 0


def check_maxwell():
    e0, m0 = sp.symbols("eps0 mu0", positive=True)
    X = [x, y, z]
    V = sp.Function("V")(t, *X)
    A = [sp.Function(f"A{i}")(t, *X) for i in range(3)]
    rho = sp.Function("rho")(t, *X)
    J = [sp.Function(f"J{i}")(t, *X) for i in range(3)]
    curl = lambda F: [F[2].diff(y) - F[1].diff(z), F[0].diff(z) - F[2].diff(x), F[1].diff(x) - F[0].diff(y)]
    E = [-V.diff(X[i]) - A[i].diff(t) for i in range(3)]
    B = curl(A)
    L = e0 / 2 * sum(a**2 for a in E) - sum(b**2 for b in B) / (2 * m0) - rho * V + sum(J[i] * A[i] for i in range(3))
    res = residual(euler_equations(L, [V] + A, [t] + X))
    gauss = e0 * sum(E[i].diff(X[i]) for i in range(3)) - rho
    assert sp.simplify(res[0] - gauss) == 0
    amp = [e0 * E[i].diff(t) - curl(B)[i] / m0 + J[i] for i in range(3)]
    for i in range(3):
        assert sp.simplify(res[i + 1] - amp[i]) == 0


def check_conservation():
    """一般の L(phi,v,w) で d_t E + d_x S と d_t P + d_x T を恒等式として調べる。"""
    phi = sp.Function("phi")(t, x)
    a, v, w = sp.symbols("a v w")
    # 非2次の具体的な密度
    L0 = v**2 / 2 + v**4 / 4 - sp.sqrt(1 + w**2) - sp.cos(a) + a * v * w / 3
    on = {a: phi, v: phi.diff(t), w: phi.diff(x)}
    L, La, Lv, Lw = [e.subs(on, simultaneous=True) for e in (L0, L0.diff(a), L0.diff(v), L0.diff(w))]
    el = La - Lv.diff(t) - Lw.diff(x)
    energy = (Lv * phi.diff(t) - L).diff(t) + (phi.diff(t) * Lw).diff(x)
    assert sp.simplify(energy + phi.diff(t) * el) == 0
    mom = (-Lv * phi.diff(x)).diff(t) + (L - Lw * phi.diff(x)).diff(x)
    assert sp.simplify(mom - phi.diff(x) * el) == 0


def check_chain():
    rho, T, ell, tt = 1.3, 2.0, 1.5, 0.4
    u = lambda s, q: np.sin(np.pi * s / ell) * np.exp(s) * np.cos(3 * q)
    ut = lambda s: -3 * np.sin(np.pi * s / ell) * np.exp(s) * np.sin(3 * tt)
    ux = lambda s: (np.pi / ell * np.cos(np.pi * s / ell) + np.sin(np.pi * s / ell)) * np.exp(s) * np.cos(3 * tt)
    exact = quad(lambda s: rho / 2 * ut(s) ** 2 - T / 2 * ux(s) ** 2, 0, ell)[0]
    errs = []
    for N in (100, 200, 400):
        a = ell / N
        xs = np.linspace(0, ell, N + 1)
        La = np.sum(rho * a / 2 * ut(xs[1:-1]) ** 2) - np.sum(T / (2 * a) * np.diff(u(xs, tt)) ** 2)
        errs.append(abs(La - exact))
    assert errs[0] > errs[1] > errs[2] and errs[2] < 1e-3 * abs(exact)
    # ぎざぎざの列は 2 T eps^2 ell
    eps = 0.01
    for N in (1000, 1001):
        a = ell / N
        uj = eps * a * (-1.0) ** np.arange(N + 1)
        uj[0] = uj[-1] = 0
        pot = np.sum(T / (2 * a) * np.diff(uj) ** 2)
        assert abs(pot / (2 * T * eps**2 * ell) - 1) < 2e-3


def stiffness(N, a, T, free_end=False):
    n = N if free_end else N - 1
    K = (np.diag(np.full(n, 2.0)) - np.diag(np.ones(n - 1), 1) - np.diag(np.ones(n - 1), -1)) * T / a
    if free_end:
        K[-1, -1] = T / a
    return K


def check_string_numbers():
    rho, T, ell = 3.8e-4, 70.0, 0.65
    c = np.sqrt(T / rho)
    assert round(c) == 429
    N = 600
    a = ell / N
    om = np.sqrt(eigh(stiffness(N, a, T), np.eye(N - 1) * rho * a, eigvals_only=True))
    assert round(om[0] / (2 * np.pi)) == 330
    assert om.max() < 2 * c / a  # 玉の列の振動数の上限
    assert round(ell / (c * 1.0e-3), 1) == 1.5
    # 右端が自由：自然な境界条件 u_x=0 の振動数 (2n-1) pi c / (2 ell)
    m = np.full(N, rho * a)
    m[-1] = rho * a / 2
    om = np.sqrt(eigh(stiffness(N, a, T, True), np.diag(m), eigvals_only=True))
    for n in (1, 2, 3):
        assert abs(om[n - 1] / ((2 * n - 1) * np.pi * c / (2 * ell)) - 1) < 1e-4


def check_end_mass():
    """B2 と発散の項（ばねの端）：玉の列の固有値と、本文の端の条件の超越方程式。"""
    rho, T, ell = 1.0, 1.0, 1.0
    for M, kap in ((0.7, 3.0), (0.0, 3.0), (0.0, 0.0)):
        N = 1200
        a = ell / N
        K = stiffness(N, a, T, True)
        K[-1, -1] += kap
        m = np.full(N, rho * a)
        m[-1] = rho * a / 2 + M
        om = np.sqrt(eigh(K, np.diag(m), eigvals_only=True, subset_by_index=[0, 1]))
        # T k cos(k l) + (kap - M w^2) sin(k l) = 0
        f = lambda w: T * w * np.cos(w * ell) + (kap - M * w**2) * np.sin(w * ell)
        grid = np.linspace(0.05, 12, 4000)
        roots = [brentq(f, p, q) for p, q in zip(grid[:-1], grid[1:]) if f(p) * f(q) < 0]
        assert np.allclose(om, roots[:2], rtol=1e-4), (M, kap, om, roots[:2])


def check_second_variation():
    rho, T, ell = 1.3, 2.0, 1.5
    c = np.sqrt(T / rho)
    for tau in (0.05, 2.0, 9.0):
        u_t = lambda s, q: -np.pi * c / ell * np.sin(np.pi * s / ell) * np.sin(np.pi * c * q / ell)
        u_x = lambda s, q: np.pi / ell * np.cos(np.pi * s / ell) * np.cos(np.pi * c * q / ell)
        signs = []
        for n, k in ((1, int(c * tau / ell) + 1), (int(ell / (c * tau)) + 1, 1)):
            et = lambda s, q: k * np.pi / tau * np.sin(n * np.pi * s / ell) * np.cos(k * np.pi * q / tau)
            ex = lambda s, q: n * np.pi / ell * np.cos(n * np.pi * s / ell) * np.sin(k * np.pi * q / tau)
            S = lambda e: dblquad(lambda q, s: rho / 2 * (u_t(s, q) + e * et(s, q)) ** 2
                                  - T / 2 * (u_x(s, q) + e * ex(s, q)) ** 2, 0, ell, 0, tau,
                                  epsabs=1e-11, epsrel=1e-11)[0]
            d = S(1.0) - S(0.0)
            form = ell * tau / 8 * (rho * (k * np.pi / tau) ** 2 - T * (n * np.pi / ell) ** 2)
            assert abs(d - form) < 1e-6 * max(1, abs(form)), (tau, n, k, d, form)
            signs.append(np.sign(d))
        assert signs == [1, -1]


def check_nonadjoint():
    D = 0.7
    q, s = sp.symbols("q s")
    bump = lambda v: sp.exp(-1 / (1 - v**2))
    eta = bump(2 * q - 1) * bump(2 * s - 1) * (1 + q * s)
    zeta = -eta.diff(s)
    P = lambda f: f.diff(s) - D * f.diff(q, 2)
    g = (np.arange(400) + 0.5) / 400
    Q, S = np.meshgrid(g, g, indexing="ij")
    ev = lambda e: sp.lambdify((q, s), e, "numpy")(Q, S)
    lhs = np.mean(ev(eta) * ev(P(zeta)) - ev(zeta) * ev(P(eta)))
    rhs = 2 * np.mean(ev(eta.diff(s)) ** 2)
    assert rhs > 0 and abs(lhs / rhs - 1) < 1e-5, (lhs, rhs)


def check_flow():
    D = 0.7
    # 反例：(H2) を外すと F が増える
    F = [D / 2 * quad(lambda s: (np.exp(D * q) * np.sinh(s)) ** 2, 0, 1)[0] for q in (0.0, 0.5, 1.0)]
    assert F[0] < F[1] < F[2]
    # 端が自由な差分の熱方程式で dF/dt = -int (D u_xx)^2
    N = 200
    h = 1.0 / N
    xs = (np.arange(N) + 0.5) * h
    u = np.cos(np.pi * xs) + 0.4 * np.cos(3 * np.pi * xs)
    lap = lambda v: np.diff(np.concatenate([[v[0]], v, [v[-1]]]), 2) / h**2
    Fd = lambda v: D / 2 * np.sum(np.diff(v) ** 2) / h
    dt = 0.2 * h**2 / D
    for _ in range(2000):
        u = u + dt * D * lap(u)
    up, um = u + dt * D * lap(u), u
    rate = -h * np.sum((D * lap((up + um) / 2)) ** 2)
    assert abs((Fd(up) - Fd(um)) / dt / rate - 1) < 1e-3  # 時間の刻みの1次の誤差


def check_legendre():
    """正準形式：2次でない L=v^2/2+v^4/4 で、dH/dpi = v を数値で。"""
    L = lambda v: v**2 / 2 + v**4 / 4
    Vs = lambda p: brentq(lambda v: v + v**3 - p, -50, 50, xtol=1e-14)
    H = lambda p: p * Vs(p) - L(Vs(p))
    for p in (-2.0, 0.3, 5.0):
        assert abs((H(p + 1e-5) - H(p - 1e-5)) / 2e-5 - Vs(p)) < 1e-7


def check_exercises():
    # A1：正方形の膜の基本振動（差分の固有値）から波の速さ
    sig, Tm = 0.26, 3.0e3
    N = 400
    h = 1.0 / N
    lam = 2 * (4 / h**2) * np.sin(np.pi * h / 2) ** 2
    c = np.sqrt(Tm * lam / sig) / (np.pi * np.sqrt(2))
    assert abs(c / 107.4 - 1) < 2e-3
    # A2：周期の差分の固有値から omega と群速度
    def omega(k, n=2000):
        h = 2 * np.pi / k / n
        return np.sqrt(100.0**2 * 4 / h**2 * np.sin(np.pi / n) ** 2 + 300.0**2)
    assert abs(omega(4.0) - 500) < 1e-2
    assert abs((omega(4.001) - omega(3.999)) / 0.002 - 80) < 1e-3
    assert abs(omega(4.0) / 4 - 125) < 1e-2
    # A3：エネルギーを数値積分
    rho, T, ell, A = 3.8e-4, 70.0, 0.65, 2.0e-3
    om = np.pi * np.sqrt(T / rho) / ell
    for tq in (0.0, 3e-4, 1.1e-3):
        E = quad(lambda s: rho / 2 * (A * om * np.sin(np.pi * s / ell) * np.sin(om * tq)) ** 2
                 + T / 2 * (A * np.pi / ell * np.cos(np.pi * s / ell) * np.cos(om * tq)) ** 2, 0, ell)[0]
        assert abs(E - 1.063e-3) < 2e-6
    # B1：梁の分散関係（周期の差分の4階差分の固有値）
    EI, r, k, n = 2.0, 0.5, 3.0, 400
    h = 2 * np.pi / k / n
    D2 = (np.roll(np.eye(n), 1, 0) + np.roll(np.eye(n), -1, 0) - 2 * np.eye(n)) / h**2
    ev = eigh(EI * D2 @ D2 / r, eigvals_only=True, subset_by_index=[1, 2])
    assert np.allclose(np.sqrt(ev), np.sqrt(EI / r) * k**2, rtol=1e-3)
    # C1：u を前向き、p を後ろ向きにクランク・ニコルソンで解く
    D, kk, t1, n, m = 1.0, 0.5, 2.0, 128, 2000
    h = 2 * np.pi / n
    xs = np.arange(n) * h
    Lm = D * (np.roll(np.eye(n), 1, 0) + np.roll(np.eye(n), -1, 0) - 2 * np.eye(n)) / h**2 - kk * np.eye(n)
    dt = t1 / m
    step = np.linalg.solve(np.eye(n) - dt / 2 * Lm, np.eye(n) + dt / 2 * Lm)
    us = [1 + np.cos(xs)]
    ps = [-np.cos(xs)]
    for _ in range(m):
        us.append(step @ us[-1])
        ps.append(step @ ps[-1])  # p は t1-t について同じ形の式
    ps = ps[::-1]
    pair = [h * np.dot(ps[i], us[i]) for i in (0, m // 2, m)]
    assert np.ptp(pair) < 1e-10
    val = h * np.dot(np.cos(xs), us[-1])
    assert abs(val - np.pi * np.exp(-3)) < 1e-3
    assert abs(val + h * np.dot(ps[0], us[0])) < 1e-10
    assert round(3.1416 / 20.09, 3) == round(val, 3)


def check_added():
    """演習 A4・B4・C2、右進波の式、図17.3の面積。"""
    r, T, A, l, c, mu, k, B, V0 = sp.symbols("rho T A ell c mu k B V0", positive=True)
    zero = lambda e: sp.simplify(sp.expand(e.rewrite(sp.exp))) == 0
    # 右進波：P = E/c, S = c^2 P
    f = sp.Function("f")(x - c * t)
    ut, ux = f.diff(t), f.diff(x)
    P = -r * ut * ux
    assert sp.simplify(P - (r * ut**2 + r * c**2 * ux**2) / 2 / c) == 0
    assert sp.simplify(-r * c**2 * ut * ux - c**2 * P) == 0
    # A4
    kk = sp.pi / l
    om = kk * sp.sqrt(T / r)
    u = A * sp.sin(kk * x) * sp.cos(om * t)
    P = -r * u.diff(t) * u.diff(x)
    TT = r * u.diff(t) ** 2 / 2 + T * u.diff(x) ** 2 / 2
    assert zero(P.diff(t) + TT.diff(x))
    assert zero(P - r * A**2 * om * kk / 4 * sp.sin(2 * kk * x) * sp.sin(2 * om * t))
    # B4
    w = sp.Function("w")(t, x)
    (e,) = residual(euler_equations(r * (w.diff(t) + V0 * w.diff(x)) ** 2 / 2 - T * w.diff(x) ** 2 / 2, w, [t, x]))
    want = -(r * (w.diff(t, 2) + 2 * V0 * w.diff(t, x) + V0**2 * w.diff(x, 2)) - T * w.diff(x, 2))
    assert sp.simplify(e - want) == 0
    for s in (1, -1):
        sol = sp.cos(k * (x - (V0 + s * sp.sqrt(T / r)) * t))
        assert zero(e.subs(w, sol).doit())
    p, q = sp.symbols("p q")
    H = p**2 / (2 * r) - V0 * p * q + T * q**2 / 2
    assert sp.expand(H - (p - r * V0 * q) ** 2 / (2 * r) - (T - r * V0**2) * q**2 / 2) == 0
    # C2
    om = sp.sqrt(c**2 * k**2 + mu**2)
    phi = A * sp.cos(k * x - om * t) + B * sp.cos(k * x + om * t)
    nums = {A: 1.3, B: -0.4, k: 2.0, c: 1.7, mu: 0.9}
    E = (phi.diff(t) ** 2 + c**2 * phi.diff(x) ** 2 + mu**2 * phi**2) / 2
    P = -phi.diff(t) * phi.diff(x)
    w0 = float(om.subs(nums))
    for tq in (0.0, 0.37, 1.9):
        for dens, val in ((P, np.pi * w0 * (1.3**2 - 0.4**2)),
                          (E, w0**2 * np.pi / 2.0 * (1.3**2 + 0.4**2))):
            fn = sp.lambdify(x, dens.subs(nums).subs(t, tq), "numpy")
            assert abs(quad(fn, 0, np.pi)[0] - val) < 1e-9
    # C1(5) の 2.7183^3、図17.3の面積 h*w
    assert round(2.7183**3, 2) == 20.09
    assert abs(0.635 * 1.3 / (1.5 * 0.55) - 1) < 2e-3


if __name__ == "__main__":
    for fn in (check_symbolic, check_maxwell, check_conservation, check_chain, check_string_numbers,
               check_end_mass, check_second_variation, check_nonadjoint, check_flow, check_legendre,
               check_exercises, check_added):
        fn()
        print("OK", fn.__name__)
    print("ALL OK")
