"""第11章の本文と解答の数値・恒等式の点検。不一致なら非0で終わる。numpy と sympy だけを使う。"""
import sys

import numpy as np
import sympy as sp

rng = np.random.default_rng(1100)
FAILS = []


def check(name, ok):
    if not ok:
        FAILS.append(name)


def expm(a):
    """スケーリングと2乗法（非正規な行列にも使える）。"""
    a = np.asarray(a, dtype=complex)
    n = max(0, int(np.ceil(np.log2(max(np.linalg.norm(a, 1), 1e-12)))) + 4)
    b = a / 2**n
    term = np.eye(len(a), dtype=complex)
    out = term.copy()
    for k in range(1, 20):
        term = term @ b / k
        out += term
    for _ in range(n):
        out = out @ out
    return out


def trap(y, h):
    return h * (y.sum(axis=0) - 0.5 * (y[0] + y[-1]))


# ---- (1) 全体の運動方程式の数値解と一般化ランジュバン方程式 ----
def gle_residual():
    m = 1.3
    mj = np.array([0.4, 0.7, 1.1])
    wj = np.array([1.0, 1.7, 2.9])
    cj = np.array([0.5, -0.8, 1.2])
    dU = lambda x: x**3 - x

    def f(y):
        x, p, q, pj = y[0], y[1], y[2:5], y[5:8]
        zz = q - cj * x / (mj * wj**2)
        return np.concatenate(([p / m, -dU(x) + cj @ zz], pj / mj, -mj * wj**2 * zz))

    y = np.array([0.7, -0.3, 0.2, -0.5, 0.4, 0.1, 0.3, -0.2])
    y0 = y.copy()
    h, n = 1e-3, 4000
    traj = [y]
    for _ in range(n):
        k1 = f(y)
        k2 = f(y + h / 2 * k1)
        k3 = f(y + h / 2 * k2)
        k4 = f(y + h * k3)
        y = y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        traj.append(y)
    traj = np.array(traj)
    t = h * np.arange(n + 1)
    g = cj**2 / (mj * wj**2)
    Gam = lambda u: np.cos(np.outer(u, wj)) @ g
    v = traj[:, 1] / m
    z0 = y0[2:5] - cj * y0[0] / (mj * wj**2)
    for i in (1000, 2500, 4000):
        xi = cj @ (z0 * np.cos(wj * t[i]) + y0[5:8] / (mj * wj) * np.sin(wj * t[i]))
        mem = trap(Gam(t[i] - t[: i + 1]) * v[: i + 1], h)
        lhs = f(traj[i])[1]
        rhs = -dU(traj[i, 0]) - mem + xi
        check(f"gle residual {i}", abs(lhs - rhs) < 1e-5)
    return mj, wj, cj


# ---- (2) 雑音の共分散：全ハミルトニアンの熱浴部分のヘッセ行列と行列指数関数から ----
def noise_cov(mj, wj, cj):
    kT = 0.8
    n = len(mj)
    hess = np.diag(np.concatenate((mj * wj**2, 1 / mj)))
    cov = kT * np.linalg.inv(hess)
    gen = np.block([[np.zeros((n, n)), np.diag(1 / mj)], [-np.diag(mj * wj**2), np.zeros((n, n))]])
    row = np.concatenate((cj, np.zeros(n)))
    for t, s in ((0.0, 0.0), (1.3, 0.4), (5.0, 2.2)):
        val = (row @ expm(gen * t) @ cov @ expm(gen * s).T @ row).real
        check("fdt", abs(val - kT * np.sum(cj**2 / (mj * wj**2) * np.cos(wj * (t - s)))) < 1e-9)


# ---- (3) スペクトル密度、指数型の核、記憶の短い極限 ----
def spectral():
    gam, tau = 1.7, 0.6
    w = np.linspace(0, 4000, 4_000_001)
    for t in (0.3, 1.0, 2.5):
        val = 2 * gam / np.pi * trap(np.cos(w * t) / (1 + (w * tau) ** 2), w[1])
        check("lorentz", abs(val - gam / tau * np.exp(-t / tau)) < 1e-4)
    v = lambda s: np.cos(s) + s**2 + 1
    t, wc = 2.0, 4000.0
    u = np.linspace(0, t, 2_000_001)
    ker = 2 * gam / np.pi * wc * np.sinc(wc * u / np.pi)
    check("markov limit", abs(trap(ker * v(t - u), u[1]) - gam * v(t)) < 5e-3)
    # 有限の熱浴：周期と時間平均
    nu = np.array([2.0, 3.0, 3.0])
    g = np.array([1.0, 0.5, 2.0])
    s = np.linspace(0, 2000 * np.pi, 2_000_001)
    val = np.cos(np.outer(s[::1], [2.0, 3.0])) @ np.array([1.0, 2.5])
    check("period", abs((np.cos(nu * 2 * np.pi) @ g) - g.sum()) < 1e-12)
    check("time average", abs(trap(val**2, s[1]) / s[-1] - (1.0 + 2.5**2) / 2) < 1e-5)
    # 図の熱浴：t = 2 pi / dw で符号反転
    dw = 0.25
    wj = (np.arange(1, 81) - 0.5) * dw
    gj = 2 / np.pi * dw / (1 + wj**2)
    G = lambda x: np.sum(gj * np.cos(wj * x))
    check("antiperiod", abs(G(2 * np.pi / dw) + G(0)) < 1e-10 and abs(G(4 * np.pi / dw) - G(0)) < 1e-10)


# ---- (4) 埋め込みと定常分布 ----
def embedding():
    x, p, z = sp.symbols("x p z")
    m, g, tau, kT = sp.symbols("m g tau kT", positive=True)
    U = sp.Function("U")(x)
    v0 = g * kT / tau
    rho = sp.exp(-(U + p**2 / (2 * m)) / kT - z**2 / (2 * v0))
    fp = (-sp.diff(p / m * rho, x) - sp.diff((-U.diff(x) + z) * rho, p)
          - sp.diff((-z / tau - g * p / (tau * m)) * rho, z) + g * kT / tau**2 * sp.diff(rho, z, 2))
    check("fokker-planck", sp.simplify(fp / rho) == 0)
    # 雑音の代わりに滑らかな力 f を入れ、3変数の解と記憶のある方程式を比べる
    mm, gg, ta, k = 1.0, 0.5, 0.7, 1.0
    h, n = 1e-3, 5000
    frc = lambda t: np.sin(2.3 * t) + 0.4
    z0 = 0.6

    def f(t, y):
        xx, pp, zz = y
        return np.array([pp / mm, -k * xx + zz, -zz / ta - gg * pp / (ta * mm) + frc(t) / ta])

    def fxi(t, y):
        return (-y + frc(t)) / ta

    y = np.array([1.0, 0.0, z0])
    xi = z0
    ys, xis = [y], [xi]
    for i in range(n):
        t = i * h
        k1 = f(t, y)
        k2 = f(t + h / 2, y + h / 2 * k1)
        k3 = f(t + h / 2, y + h / 2 * k2)
        k4 = f(t + h, y + h * k3)
        y = y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        a1 = fxi(t, xi)
        a2 = fxi(t + h / 2, xi + h / 2 * a1)
        a3 = fxi(t + h / 2, xi + h / 2 * a2)
        a4 = fxi(t + h, xi + h * a3)
        xi = xi + h / 6 * (a1 + 2 * a2 + 2 * a3 + a4)
        ys.append(y)
        xis.append(xi)
    ys = np.array(ys)
    u = h * np.arange(n + 1)
    mem = trap(gg / ta * np.exp(-(u[-1] - u) / ta) * ys[:, 1] / mm, h)
    check("embedding", abs(ys[-1, 2] - (xis[-1] - mem)) < 1e-6)


# ---- 反例 (b)(c) と演習 B2、C2 ----
def lyap(a, q):
    n = len(a)
    return np.linalg.solve(np.kron(a, np.eye(n)) + np.kron(np.eye(n), a), -q.reshape(-1)).reshape(n, n)


def counterexamples():
    gam = 0.5
    A = lambda tau: np.array([[0, 1, 0], [-1, 0, 1], [0, -gam / tau, -1 / tau]])
    for theta in (1.0, 1.5):
        q = np.diag([0, 0, theta * 2 * gam / 2.0**2])
        S = lyap(A(2.0), q)
        check("lyapunov", np.allclose(S, theta * np.diag([1, 1, gam / 2.0])))
    mk = -0.25 + 1j * np.sqrt(15) / 4
    for tau, want in ((0.1, -0.261 + 0.993j), (2.0, -0.044 + 1.101j)):
        ev = np.linalg.eigvals(A(tau))
        r = ev[np.argmax(ev.imag)]
        check(f"roots {tau}", abs(r.real - want.real) < 6e-4 and abs(r.imag - want.imag) < 6e-4)
        check("cubic", np.allclose(tau * ev**3 + ev**2 + (tau + gam) * ev + 1, 0))
    ev = np.linalg.eigvals(A(2.0))
    check("real root", abs(ev[np.argmin(abs(ev.imag))] + 0.412) < 6e-4)
    r = ev[np.argmax(ev.imag)]
    check("ratio", abs(mk.real / r.real - 5.7) < 0.05 and abs(2 * np.pi / r.imag - 5.7) < 0.05
          and abs(2 * np.pi / mk.imag - 6.5) < 0.05)
    lam1 = mk**2 * gam / (2 * mk + gam)
    check("B2 lambda1", abs(lam1 - (-0.125 + 0.226j)) < 1e-3)
    h = 1e-5
    ev = np.linalg.eigvals(A(h))
    num = (ev[np.argmax(np.where(abs(ev) < 10, ev.imag, -np.inf))] - mk) / h
    check("B2 derivative", abs(num - lam1) < 1e-3)
    # C2：3変数のリャプノフ方程式と、スペクトルの数値積分
    m, g, tc, kT = 1.3, 0.8, 0.9, 1.1
    for tn in (0.2, 0.9, 2.5):
        a = np.array([[0, 1 / m, 1 / m], [-g / tc, -1 / tc, 0], [0, 0, -1 / tn]])
        q = np.diag([0, 0, 2 * g * kT / tn**2])
        formula = kT / m * (g * tc**2 + m * (tc + tn)) / (g * tn**2 + m * (tc + tn))
        check("C2 lyap", abs(lyap(a, q)[0, 0] - formula) < 1e-10)
        th = np.linspace(-np.pi / 2, np.pi / 2, 400001)[1:-1]
        w = np.tan(th)
        sxi = 2 * g * kT / (1 + (w * tn) ** 2)
        den = np.abs(-1j * w * m + g / (1 - 1j * w * tc)) ** 2
        val = trap(sxi / den * (1 + w**2), th[1] - th[0]) / (2 * np.pi)
        check("C2 spectrum", abs(val - formula) < 1e-3 * formula)
    check("reidai", abs(4 / 3 * np.pi * (5e-7) ** 3 * 1e3 - 5.24e-16) < 5e-19
          and abs(6 * np.pi * 1e-3 * 5e-7 - 9.42e-9) < 5e-12
          and abs(5.236e-16 / 9.425e-9 - 5.6e-8) < 5e-10 and abs((5e-7) ** 2 * 1e3 / 1e-3 / 5.56e-8 - 4.5) < 0.05)


# ---- (5) 森の射影 ----
def mori():
    n = 6
    ip = lambda a, b: np.vdot(b, a)  # 第1の変数に線形
    M = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
    L = (M - M.conj().T) / 2
    A = rng.standard_normal(n) + 1j * rng.standard_normal(n)
    P = np.outer(A, A.conj()) / ip(A, A)
    Q = np.eye(n) - P
    iW = ip(L @ A, A) / ip(A, A)
    check("omega real", abs(iW.real) < 1e-12)
    t_end, N = 1.5, 3000
    h = t_end / N
    EL, EQ = expm(L * h), expm(Q @ L * h)
    At = [A]
    Ft = [Q @ L @ A]
    for _ in range(N):
        At.append(EL @ At[-1])
        Ft.append(EQ @ Ft[-1])
    At, Ft = np.array(At), np.array(Ft)
    K = Ft @ Ft[0].conj() / ip(A, A)
    check("orthogonal", np.max(np.abs(Ft @ A.conj())) < 1e-9)
    check("norm", np.allclose(np.linalg.norm(Ft, axis=1), np.linalg.norm(Ft[0])))
    rhs = iW * At[-1] - trap(K[:, None] * At[::-1], h) + Ft[-1]
    check("mori equation", np.linalg.norm(L @ At[-1] - rhs) < 1e-4 * np.linalg.norm(rhs))
    pw = [expm(L * (t_end - s)) for s in np.linspace(0, t_end, 201)]
    qw = [expm(Q @ L * s) for s in np.linspace(0, t_end, 201)]
    arr = np.array([a @ P @ L @ b for a, b in zip(pw, qw)])
    hh = t_end / 200
    simp = hh / 3 * (arr[0] + arr[-1] + 4 * arr[1:-1:2].sum(axis=0) + 2 * arr[2:-1:2].sum(axis=0))
    check("dyson", np.linalg.norm(expm(L * t_end) - expm(Q @ L * t_end) - simp) < 1e-5)
    zeta = 0.7 + 0.4j
    Chat = ip(np.linalg.solve(zeta * np.eye(n) - L, A), A)
    Khat = ip(np.linalg.solve(zeta * np.eye(n) - Q @ L, Ft[0]), Ft[0]) / ip(A, A)
    check("laplace", abs(Chat - ip(A, A) / (zeta - iW + Khat)) < 1e-10)
    # エルミートな反例
    L2 = np.array([[0, 1], [1, 0]])
    t = 0.9
    Aint = np.array([np.sinh(t), np.cosh(t) - 1])
    rhs = -Aint + np.array([0, 1])
    check("hermite counterexample", np.allclose(rhs, [-np.sinh(t), 2 - np.cosh(t)])
          and np.allclose(Aint + [0, 1], L2 @ expm(L2 * t)[:, 0]))


def bath_example():
    """熱浴の模型で A = p の森の K が Gamma/m、ばねがあれば (Gamma + kappa)/m。"""
    m = 1.4
    mj = np.array([0.5, 0.9, 1.3])
    wj = np.array([1.1, 1.9, 2.4])
    cj = np.array([0.7, -0.4, 1.0])
    kT = 0.6
    for kappa in (0.0, 2.0):
        # 座標 y = (x, p, q~, p_j)。kappa = 0 なら x を除く
        d = 2 + 2 * len(mj)
        L = np.zeros((d, d))  # 1次式 a.y の時間微分は (L a).y
        x, p, q, pj = 0, 1, slice(2, 5), slice(5, 8)
        G = np.zeros((d, d))  # dy/dt = G y
        G[x, p] = 1 / m
        G[p, x] = -kappa
        G[p, q] = cj
        G[q, pj] = np.diag(1 / mj)
        G[q, p] = -cj / (mj * wj**2) / m
        G[pj, q] = -np.diag(mj * wj**2)
        var = np.concatenate(([kT / kappa if kappa else 0, m * kT], kT / (mj * wj**2), mj * kT))
        idx = list(range(d)) if kappa else list(range(1, d))
        L = G.T[np.ix_(idx, idx)]
        W = np.diag(var[idx])
        check("skew", np.allclose(L.T @ W + W @ L, 0))
        A = np.zeros(len(idx))
        A[idx.index(1)] = 1
        Q = np.eye(len(idx)) - np.outer(A, A @ W) / (A @ W @ A)
        F0 = Q @ L @ A
        for t in (0.0, 0.8, 3.1):
            K = (expm(Q @ L * t) @ F0) @ W @ F0 / (A @ W @ A)
            want = (np.sum(cj**2 / (mj * wj**2) * np.cos(wj * t)) + kappa) / m
            check(f"bath K {kappa}", abs(K - want) < 1e-9)


# ---- (6) 一般化マスター方程式 ----
def master():
    n = 4
    L = rng.standard_normal((n, n))
    P = rng.standard_normal((n, n)) * 0.5  # 射影でなくてもよい
    Q = np.eye(n) - P
    r0 = rng.standard_normal(n)
    t, N = 0.8, 2000
    h = t / N
    EL, EQ = expm(L * h), expm(Q @ L * h)
    rs, es = [r0], [np.eye(n)]
    for _ in range(N):
        rs.append(EL @ rs[-1])
        es.append(EQ @ es[-1])
    rs, es = np.array(rs), np.array(es)
    integ = trap(np.array([P @ L @ es[i] @ Q @ L @ P @ rs[N - i] for i in range(N + 1)]), h)
    rhs = P @ L @ P @ rs[-1] + integ + P @ L @ es[-1] @ Q @ r0
    check("zwanzig", np.linalg.norm(P @ L @ rs[-1] - rhs) < 1e-5 * max(1, np.linalg.norm(rhs)))
    # 3状態の例と演習 B4
    for a, b, c, k in ((3, 1, 1, 1), (2.0, 0.5, 0.8, 3.0)):
        gen = np.array([[-(a + k), k, c], [k, -(b + k), c], [a, b, -2 * c]])
        r0 = np.array([0.6, 0.1, 0.3])
        t, N = 1.1, 4000
        h = t / N
        E = expm(gen * h).real
        rs = [r0]
        for _ in range(N):
            rs.append(E @ rs[-1])
        rs = np.array(rs)
        s = rs[:, 0] + rs[:, 1]
        u0 = r0[0] - s[0] / 2
        nu = 2 * k + (a + b) / 2
        r = h * np.arange(N + 1)
        rhs = (-(a + b) / 2 * s[-1] + 2 * c * (1 - s[-1]) + (a - b) ** 2 / 4 * trap(np.exp(-nu * r) * s[::-1], h)
               - (a - b) * np.exp(-nu * t) * u0)
        lhs = (gen @ rs[-1])[:2].sum()
        check("three state", abs(lhs - rhs) < 1e-6)


def exercises():
    kT = 1.38e-23 * 300
    check("A1", abs(np.sqrt(kT * 4e-6) - 1.29e-13) < 5e-16)
    t1 = 2 * np.pi / 1e6
    G = lambda t: 1e-6 * np.cos(2e6 * t) + 3e-6 * np.cos(3e6 * t)
    s = np.linspace(t1 * 0.01, t1 * 0.999, 100000)
    check("A1 first return", abs(G(t1) - 4e-6) < 1e-15 and G(s).max() < 4e-6 * (1 - 1e-6))
    check("A2", abs(np.sqrt(kT * 1e-2) - 6.4e-12) < 5e-14)
    # B3: 調和振動子 A = x
    w0, m, k = 1.7, 0.9, 1.0
    L = np.array([[0, -m * w0**2], [1 / m, 0]])  # 基底 (x, p)
    W = np.diag([k / (m * w0**2), m * k])
    A = np.array([1.0, 0])
    Q = np.eye(2) - np.outer(A, A @ W) / (A @ W @ A)
    F0 = Q @ L @ A
    check("B3", np.allclose(Q @ L @ F0, 0) and abs(F0 @ W @ F0 / (A @ W @ A) - w0**2) < 1e-12)


def added_examples():
    """自由回転の C と K、調和振動子の森の F、非線形結合の 9、3SE、例題の数値。"""
    import json
    import pathlib

    # 自由回転：p の密度 2/[pi(1+p^2)^2]。p = tan(a) と置くと重みは (4/pi) cos^2 a（a は 0 から pi/2）
    a = np.linspace(0, np.pi / 2, 2_000_001)[:-1]
    h = a[1]
    w = 4 / np.pi * np.cos(a) ** 2
    check("rotor norm", abs(trap(w, h) - 1) < 1e-5)
    for t in (0.0, 0.7, 2.0):
        check("rotor C", abs(trap(w * np.cos(np.tan(a) * t), h) - (1 + t) * np.exp(-t)) < 1e-4)
    # C' = -int_0^t K(s) C(t-s) ds, K = exp(-2s)
    for t in (0.5, 1.7, 4.0):
        s = np.linspace(0, t, 20001)
        conv = trap(np.exp(-2 * s) * (1 + t - s) * np.exp(-(t - s)), s[1])
        check("rotor K", abs(-t * np.exp(-t) + conv) < 1e-7)
    z = sp.symbols("z", positive=True)
    t = sp.symbols("t", positive=True)
    Ch = sp.laplace_transform((1 + t) * sp.exp(-t), t, z, noconds=True)
    Kh = sp.laplace_transform(sp.exp(-2 * t), t, z, noconds=True)
    check("rotor laplace", sp.simplify(Ch - 1 / (z + Kh)) == 0)
    # 調和振動子、一様な位相
    ph = 2 * np.pi * np.arange(1000) / 1000
    x, p = np.cos(ph), np.sin(ph)
    L = np.array([[0.0, -1.0], [1.0, 0.0]])  # 基底 (x, p)：L x = p, L p = -x
    W = np.diag([np.mean(x * x), np.mean(p * p)])
    A = np.array([1.0, 0.0])
    Q = np.eye(2) - np.outer(A, A @ W) / (A @ W @ A)
    F0 = Q @ L @ A
    check("arcsine F", np.allclose(F0, [0, 1]) and np.allclose(Q @ L @ F0, 0)
          and abs(F0 @ W @ F0 / (A @ W @ A) - 1) < 1e-12
          and abs(np.mean(p**4) / np.mean(p**2) ** 2 - 1.5) < 1e-12)
    # f(x) = x^2/(2 l)：x xi / l の標準化4次モーメント
    u, gw = np.polynomial.hermite_e.hermegauss(20)
    gw = gw / gw.sum()
    m2, m4 = gw @ u**2, gw @ u**4
    check("nonlinear ratio", abs(m4**2 / m2**4 - 9) < 1e-9)
    # 保存した数値実験の結果が 3SE でも基準の内側か（参考。合否の基準は 4SE のまま）
    res = json.loads((pathlib.Path(__file__).resolve().parent / "sim_ch11_result.json").read_text(encoding="utf-8"))
    mz = res["max_z"]
    check("3SE reference", max(mz.values()) < 3 and res["min_z_from_kT_theta15"] >= 69)
    one = [r for r in res["runs"] if r["theta"] == 1.0 and r["dt"] == 0.05]
    many = [r for r in res["runs"] if r["theta"] == 1.5]
    check("theta scaling", all(abs(b["p2"][0] - 1.5 * a_["p2"][0]) < 1e-9 for a_, b in zip(one, many)))
    # 例題11.1：丸める前の値から
    r, rho, mu = 0.5e-6, 1.0e3, 1.0e-3
    mass = 4 / 3 * np.pi * r**3 * rho
    gam = 6 * np.pi * mu * r
    taup, tauf = mass / gam, r**2 * rho / mu
    shown = (f"{mass:.2e}", f"{gam:.2e}", f"{taup:.1e}", f"{tauf:.1e}", f"{tauf / taup:.1f}")
    check("reidai shown", shown == ("5.24e-16", "9.42e-09", "5.6e-08", "2.5e-07", "4.5"))


if __name__ == "__main__":
    bath = gle_residual()
    noise_cov(*bath)
    spectral()
    embedding()
    counterexamples()
    mori()
    bath_example()
    master()
    exercises()
    added_examples()
    print("FAIL" if FAILS else "OK", FAILS)
    sys.exit(1 if FAILS else 0)
