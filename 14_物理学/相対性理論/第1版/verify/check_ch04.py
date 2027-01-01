"""第4章の本文・例題・解答の式と数値を、本文の式を写すのとは別の方法で確かめる。

使い方: python check_ch04.py （不一致があれば非0で終了する）
"""
import itertools

import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp
from scipy.optimize import root

c = 3.00e8
mu0 = 4e-7 * np.pi
eps0 = 1 / (mu0 * c**2)
e = 1.60e-19
eta = np.diag([-1.0, 1, 1, 1])
rng = np.random.default_rng(4)


def close(a, b, rtol=1e-8, atol=0.0):
    assert np.allclose(a, b, rtol=rtol, atol=atol), (a, b)


def boost(V):  # c = 1
    b2 = V @ V
    g = 1 / np.sqrt(1 - b2)
    L = np.eye(4)
    L[0, 0] = g
    L[0, 1:] = L[1:, 0] = -g * V
    L[1:, 1:] += (g - 1) * np.outer(V, V) / b2
    return L


def Fup(E, B):  # c = 1
    return np.array([[0, E[0], E[1], E[2]], [-E[0], 0, B[2], -B[1]],
                     [-E[1], -B[2], 0, B[0]], [-E[2], B[1], -B[0], 0]], float)


def split(F):
    return F[0, 1:].copy(), np.array([F[2, 3], F[3, 1], F[1, 2]])


def vec_transform(V, E, B):
    g = 1 / np.sqrt(1 - V @ V)
    n = V / np.linalg.norm(V)
    a, b = E + np.cross(V, B), B - np.cross(V, E)
    return (n * (n @ E) + g * (a - n * (n @ a)),
            n * (n @ B) + g * (b - n * (n @ b)))


def rand_V():
    n = rng.normal(size=3)
    return rng.uniform(0.1, 0.9) * n / np.linalg.norm(n)


# ---- 4.1 電流の4元ベクトル性：世界線を別の系の同時刻で数える ----
def check_current():
    v = np.array([0.5, 0.2, 0.0])      # 粒子の速度（S、c=1）
    V = np.array([-0.3, 0.4, 0.1])     # S' の速度
    L = boost(V)
    # S の格子点 a を t=0 に通る粒子群。S' の t'=0 での位置は線形写像 M a
    up = L @ np.concatenate([[1.0], v])
    vp = up[1:] / up[0]

    def pos_at_tprime0(a):
        x0 = L @ np.concatenate([[0.0], a])
        return x0[1:] - vp * x0[0]
    M = np.column_stack([pos_at_tprime0(a) for a in np.eye(3)])
    n_S = 1.0
    n_Sp = n_S / abs(np.linalg.det(M))
    J = n_S * np.concatenate([[1.0], v])
    close(L @ J, n_Sp * np.concatenate([[1.0], vp]))
    # (H1) を外した架空の法則 q = gamma q0 では4元ベクトルにならない
    g = lambda w: 1 / np.sqrt(1 - w @ w)
    assert not np.allclose(L @ (g(v) * J), g(vp) * n_Sp * np.concatenate([[1.0], vp]))


# ---- 4.2〜4.4 テンソル、マクスウェル方程式、T（記号計算） ----
def check_symbolic():
    t, x, y, z, cc, m0 = sp.symbols("t x y z c mu0", positive=True)
    X = (cc * t, x, y, z)
    d = lambda f, mu: sp.diff(f, t) / cc if mu == 0 else sp.diff(f, X[mu])
    phi = sp.Function("phi")(t, x, y, z)
    Av = [sp.Function(f"A{i}")(t, x, y, z) for i in range(1, 4)]
    A_low = [-phi / cc] + Av
    et = sp.diag(-1, 1, 1, 1)
    Fl = sp.Matrix(4, 4, lambda m, n: d(A_low[n], m) - d(A_low[m], n))
    Fu = et * Fl * et
    E = [-sp.diff(phi, X[i + 1]) - sp.diff(Av[i], t) for i in range(3)]
    B = [sp.diff(Av[2], y) - sp.diff(Av[1], z), sp.diff(Av[0], z) - sp.diff(Av[2], x),
         sp.diff(Av[1], x) - sp.diff(Av[0], y)]
    for i in range(3):
        assert sp.simplify(Fl[0, i + 1] + E[i] / cc) == 0
        assert sp.simplify(Fu[0, i + 1] - E[i] / cc) == 0
    assert sp.simplify(Fl[1, 2] - B[2]) == 0 and sp.simplify(Fl[2, 3] - B[0]) == 0
    # ビアンキの恒等式
    for a, b, g in itertools.combinations(range(4), 3):
        assert sp.simplify(d(Fl[b, g], a) + d(Fl[g, a], b) + d(Fl[a, b], g)) == 0
    # 作用の密度を sympy のオイラー・ラグランジュ方程式にかける
    J = [sp.Function(f"J{i}")(t, x, y, z) for i in range(4)]
    J_low = et * sp.Matrix(J)
    FF = sum(Fl[m, n] * Fu[m, n] for m in range(4) for n in range(4))
    lag = -FF / (4 * m0) + sum(A_low[m] * J[m] for m in range(4))
    funcs = [phi] + Av
    from sympy.calculus.euler import euler_equations
    eqs = euler_equations(lag, funcs, [t, x, y, z])
    div = [sum(d(Fu[nu, mu], mu) for mu in range(4)) - m0 * J[nu] for nu in range(4)]
    factors = [1 / (cc * m0), -1 / m0, -1 / m0, -1 / m0]  # phi と A_i の変分の係数
    for eq, nu in zip(eqs, range(4)):
        lhs = eq.lhs - eq.rhs if hasattr(eq, "lhs") else eq
        assert sp.simplify(sp.expand(lhs - factors[nu] * div[nu])) == 0, nu
    # エネルギー運動量テンソル：J を第1の式で定めて発散を調べる
    Jd = [sum(d(Fu[nu, mu], mu) for mu in range(4)) / m0 for nu in range(4)]
    Jd_low = et * sp.Matrix(Jd)
    mixed = Fu * et  # F^nu_alpha
    T = sp.Matrix(4, 4, lambda m, n: (sum(Fu[m, a] * mixed[n, a] for a in range(4))
                                      - et[m, n] * FF / 4) / m0)
    for nu in range(4):
        lhs = sum(d(T[mu, nu], mu) for mu in range(4))
        rhs = -sum(Fu[nu, l] * Jd_low[l] for l in range(4))
        assert sp.expand(lhs - rhs) == 0, nu
    assert sp.expand(sum(et[m, n] * T[m, n] for m in range(4) for n in range(4))) == 0
    ep0 = 1 / (m0 * cc**2)
    w = ep0 / 2 * sum(a**2 for a in E) + sum(b**2 for b in B) / (2 * m0)
    assert sp.simplify(sp.expand(T[0, 0] - w)) == 0
    assert sp.simplify(sp.expand(cc * T[0, 1] - (E[1] * B[2] - E[2] * B[1]) / m0)) == 0
    for i, j in itertools.product(range(3), repeat=2):
        d_ = 1 if i == j else 0
        TM = ep0 * (E[i] * E[j] - d_ * sum(a**2 for a in E) / 2) + (
            B[i] * B[j] - d_ * sum(b**2 for b in B) / 2) / m0
        assert sp.simplify(sp.expand(T[i + 1, j + 1] + TM)) == 0
    # 反例：磁気の法則を外す B=(x,0,0)
    Txx = -(x**2 - x**2 / 2) / m0
    assert sp.diff(Txx, x) == -x / m0


# ---- 4.3, 4.5 テンソルの変換、不変量、力の法則 ----
def levi():
    eps = np.zeros((4,) * 4)
    for p in itertools.permutations(range(4)):
        sgn = np.linalg.det(np.eye(4)[list(p)])
        eps[p] = sgn
    return eps


def check_transform():
    eps = levi()
    P = np.diag([1.0, -1, -1, -1])
    for _ in range(50):
        E, B, V = rng.normal(size=3), rng.normal(size=3), rand_V()
        L = boost(V)
        F = Fup(E, B)
        E2, B2 = split(L @ F @ L.T)
        a, b = vec_transform(V, E, B)
        close(E2, a)
        close(B2, b)
        low = lambda G: eta @ G @ eta
        close(np.sum(low(F) * F), 2 * (B @ B - E @ E))
        dual = lambda G: np.einsum("mnrs,mn,rs->", eps, low(G), low(G))
        close(dual(F), -8 * E @ B)
        close(dual(L @ F @ L.T), dual(F), atol=1e-9)
        close(dual(P @ F @ P.T), -dual(F))
        # 力の法則：S の dp/dtau をブーストすると、S' の場を使うローレンツ力になる
        w = rand_V()
        g = 1 / np.sqrt(1 - w @ w)
        u = g * np.concatenate([[1.0], w])
        K = np.concatenate([[g * E @ w], g * (E + np.cross(w, B))])
        up = L @ u
        vp, gp = up[1:] / up[0], up[0]
        Kp = np.concatenate([[gp * a @ vp], gp * (a + np.cross(vp, b))])
        close(L @ K, Kp, atol=1e-10)
    # 反例：S で磁場だけなら E'_y が生じる
    V = np.array([0.6, 0, 0])
    close(vec_transform(V, np.zeros(3), np.array([0, 0, 1.0]))[0], [0, -0.75, 0], atol=1e-14)


# ---- 4.6, 4.7 作用を離散化して停留点を求め、運動方程式の積分と比べる ----
def check_action():
    # c = m = q = 1。A = (0, 0, B x) と phi = -E0 x
    E0, B0 = 0.3, 0.8

    def rhs(t, y):
        r, p = y[:3], y[3:]
        v = p / np.sqrt(1 + p @ p)
        return np.concatenate([v, np.array([E0, 0, 0]) + np.cross(v, [0, 0, B0])])
    T, N = 2.0, 200
    ts = np.linspace(0, T, N + 1)
    sol = solve_ivp(rhs, (0, T), [0, 0, 0, 0.2, 0.4, 0], t_eval=ts, rtol=1e-12, atol=1e-12)
    end = sol.y[:2, -1]
    h = T / N

    def grad(flat):
        q = np.zeros((N + 1, 2))
        q[1:-1] = flat.reshape(N - 1, 2)
        q[-1] = end
        dv = np.diff(q, axis=0) / h
        mid = (q[1:] + q[:-1]) / 2
        pk = dv / np.sqrt(1 - np.sum(dv**2, axis=1))[:, None]  # -sqrt(1-v^2) の v 微分
        # L = -sqrt(1-v^2) + E0 x + B0 x v_y
        dLdv = pk + np.column_stack([np.zeros(N), B0 * mid[:, 0]])
        dLdx = np.column_stack([E0 + B0 * dv[:, 1], np.zeros(N)])
        g = h * (dLdx[:-1] + dLdx[1:]) / 2 + (dLdv[:-1] - dLdv[1:])
        return g.ravel() / h
    guess = np.outer(ts / T, end)[1:-1]
    res = root(grad, guess.ravel(), method="krylov", tol=1e-9)
    assert res.success or np.max(np.abs(grad(res.x))) < 1e-7
    assert np.max(np.abs(res.x.reshape(N - 1, 2) - sol.y[:2, 1:-1].T)) < 1e-4


# ---- 数値 ----
def check_numbers():
    # 最初の問い
    Ef = 9.0e9 * 1e-9 / 0.1**2
    close(Ef, 900)
    close(10 * Ef / c**2, 1.0e-13)
    # 例題4.1
    r = 1.00e12 / (c * 8.0)
    close(r, 4.2e2, 0.01)
    close(1.00e12 / 938.27e6, 1.07e3, 0.005)
    close(c / (2 * np.pi * r), 1.1e5, 0.05)
    close(1.602e-19 * 8 / (2 * np.pi * 1.6726e-27), 1.2e8, 0.02)
    # 例題4.2：イオンと電子の密度を長さの短縮で別々に求める
    I, s, q, V = 10.0, 0.01, e, 0.6 * c
    u = 1.0e-4
    lam0 = I / u
    g = 1 / np.sqrt(1 - (V / c) ** 2)
    ion = g * lam0
    ve = (-u - V) / (1 + u * V / c**2)
    rest_e = lam0 * np.sqrt(1 - (u / c) ** 2)
    ele = -rest_e / np.sqrt(1 - (ve / c) ** 2)
    ui = u  # noqa: F841
    # 大きな数の引き算を避けて、解析的な和と比べる
    lamp = -g * V * I / c**2
    close(ion + ele, lamp, 1e-1)  # 丸めのため粗い比較
    close(lamp, -2.5e-8, 1e-9)
    F = -mu0 * q * V * I / (2 * np.pi * s)
    Fp = q * lamp / (2 * np.pi * eps0 * s)
    close(F, -5.8e-15, 0.01)
    close(Fp, g * F, 1e-9)
    close(Fp, -7.2e-15, 0.01)
    # 演習4.1
    E0, B0 = 3.0e5, 2.0e-3
    close(2 * (B0**2 - (E0 / c) ** 2), 6.0e-6)
    # 演習4.2：4元の運動を実時間で積分して周期を測る
    mc2 = 0.511e6
    K = 2.0e6
    gam = 1 + K / mc2
    pc = np.sqrt((gam * mc2) ** 2 - mc2**2)
    close(pc, 2.46e6, 0.005)
    rad = pc / (c * 0.10)
    close(rad, 8.2e-2, 0.005)
    v = c * pc / (gam * mc2)
    om = c**2 * 0.10 / (gam * mc2)  # |q|B/(gamma m)
    sol = solve_ivp(lambda t, y: [y[2], y[3], om * y[3], -om * y[2]], (0, 2 * np.pi / om),
                    [0, 0, v, 0], rtol=1e-12, atol=1e-14)
    close(sol.y[2:, -1], [v, 0], atol=v * 1e-7, rtol=1e-7)
    close((sol.y[1].max() - sol.y[1].min()) / 2, rad, 2e-2)
    close(2 * np.pi / om, 1.75e-9, 0.01)
    rN = np.sqrt(2 * mc2 * K) / (c * 0.10)
    close(rN, 4.8e-2, 0.01)
    close(rad / rN, np.sqrt(1 + K / (2 * mc2)))
    close(rad / rN, 1.72, 0.005)


def check_exercises():
    # B1（c = m = q = 1）：数値積分と解
    E0, p0 = 0.7, 0.9
    eps = np.sqrt(1 + p0**2)
    sol = solve_ivp(lambda t, y: [y[2] / np.sqrt(1 + y[2]**2 + y[3]**2),
                                  y[3] / np.sqrt(1 + y[2]**2 + y[3]**2), E0, 0],
                    (0, 5), [0, 0, 0, p0], rtol=1e-12, atol=1e-12)
    x, y = sol.y[0, -1], sol.y[1, -1]
    close(x, eps / E0 * (np.sqrt(1 + (E0 * 5 / eps) ** 2) - 1))
    close(y, p0 / E0 * np.arcsinh(E0 * 5 / eps))
    close(x, eps / E0 * (np.cosh(E0 * y / p0) - 1))
    # B2：S の場で電子を固有時で積分し、速さの最大値と平均速度を測る
    F = Fup(np.array([0, 0.5, 0]), np.array([0, 0, 1.0]))
    gv = 1 / np.sqrt(0.75)
    om = np.sqrt(0.75)  # |q|B'/m
    period_tau = 2 * np.pi / om  # S' の固有時の1周
    taus = np.linspace(0, period_tau, 20001)
    s = solve_ivp(lambda _, Y: np.concatenate([Y[4:], -F @ eta @ Y[4:]]), (0, period_tau),
                  [0, 0, 0, 0, 1, 0, 0, 0], t_eval=taus, rtol=1e-12, atol=1e-12)
    sp_ = np.linalg.norm(s.y[5:] / s.y[4], axis=0)
    close(sp_.max(), 0.8, 1e-6)
    close(s.y[1, -1] / s.y[0, -1], 0.5)
    close(s.y[2, -1], 0, atol=1e-8)
    close(gv * np.sqrt(1 - 0.25) * 4.0e-3, 4.0e-3)
    close(np.sqrt((4.0e-3) ** 2 - (6.0e5 / c) ** 2), 3.46e-3, 0.002)
    close(6.0e5 / 4.0e-3, 0.5 * c)
    # 4.8節の例：一様な電場 E0 x の T^{xx} は負（引っ張り）、T^{yy} は正（押し）
    Fx = Fup(np.array([0.8, 0, 0]), np.zeros(3))  # c = mu0 = 1
    mixed = Fx @ eta  # F^{mu}{}_{alpha}
    inv = np.sum((eta @ Fx @ eta) * Fx)
    T = mixed @ Fx.T - 0.25 * eta * inv
    close(T[1, 1], -0.8**2 / 2)
    close(T[2, 2], 0.8**2 / 2)
    # 演習C1(3)：S' での位相は k'(x' - t')、k' = gamma (1 - beta) k
    k, bv, xp, tp = 1.7, 0.4, 0.3, 1.1
    gg = 1 / np.sqrt(1 - bv**2)
    close(k * (gg * (xp + bv * tp) - gg * (tp + bv * xp)), gg * (1 - bv) * k * (xp - tp))
    # B3：ポテンシャルを数値微分して場と比べる（c = 1, q/(4 pi eps0) = 1）
    V, b, h = 0.6, 1.3, 1e-5
    g = 1 / np.sqrt(1 - V**2)
    phi = lambda t, x, y, z: g / np.sqrt(g**2 * (x - V * t) ** 2 + y**2 + z**2)
    Ax = lambda *a: V * phi(*a)
    P = np.array([0.0, 0, b, 0])

    def D(f, k):
        dq = np.zeros(4)
        dq[k] = h
        return (f(*(P + dq)) - f(*(P - dq))) / (2 * h)
    close(-D(phi, 2), g / b**2, 1e-8)
    close(-D(phi, 1) - D(Ax, 0), 0, atol=1e-9)
    close(-D(Ax, 2), V * g / b**2, 1e-8)
    close(D(phi, 0) + D(Ax, 1), 0, atol=1e-9)
    # C1：T をブーストして平均をとる
    for beta in (0.3, -0.5, 0.9):
        L = boost(np.array([beta, 0, 0]))
        th = np.linspace(0, 2 * np.pi, 400, endpoint=False)
        vals = []
        for a in th:
            E = np.array([0, -np.sin(a), 0])
            B = np.array([0, 0, -np.sin(a)])
            F = Fup(E, B)
            Fp = L @ F @ L.T
            Ep, Bp = split(Fp)
            vals.append((Ep @ Ep + Bp @ Bp) / 2)
        close(np.mean(vals), (1 - beta) / (1 + beta) * 0.5)
    # C2：非相対論の極限
    for v in (1e-2, 1e-3):
        gm = 1 / np.sqrt(1 - v**2)
        close(gm * gm - gm * (1 + v**2 / 2), 0, atol=v**4)
    # A3：chi と場
    x, y, B0 = sp.symbols("x y B0")
    chi = B0 * x * y
    assert (sp.diff(chi, x), sp.diff(chi, y)) == (B0 * y, B0 * x)
    # 反例（対称な力は質量を保たない）：d(p.p)/dtau = -2 m kappa c^2
    u = np.array([1.25, 0.75, 0, 0])
    close(2 * (eta @ u) @ (0.4 * eta @ eta @ u), -0.8)


if __name__ == "__main__":
    for f in (check_current, check_symbolic, check_transform, check_action,
              check_numbers, check_exercises):
        f()
        print("ok", f.__name__)
    print("ALL PASS")
