# -*- coding: utf-8 -*-
"""PR7 設計書の例・反例・公式の検算（記号計算と決定論的な数値計算が主）。

実行: python -u s7_check.py
"""
import sys
import numpy as np
import sympy as sp
from math import sqrt, exp, log, pi, tan, cos, acos, factorial
from scipy.integrate import quad
from scipy.linalg import solve_continuous_are
from scipy.optimize import fsolve, minimize_scalar
from scipy.stats import norm


def show(name, a, b, tol=1e-6):
    print(f"  {'OK' if abs(a - b) <= tol * max(1, abs(b)) else 'NG'}  {name}: {a:.8g} vs {b:.8g}")


def bursts():
    print("[1] バースト産生: 前進方程式の定常解は Gamma(shape=kb/delta, scale=m)")
    x, z, k, d, m = sp.symbols("x z k d m", positive=True)
    # 流束の釣り合い delta x p(x) = kb * int_0^x p(z) e^{-(x-z)/m} dz を kb/delta=2 で確認
    p = z * sp.exp(-z / m) / m ** 2
    r = d * x * p.subs(z, x) - 2 * d * sp.integrate(p * sp.exp(-(x - z) / m), (z, 0, x))
    print("     residual =", sp.simplify(r))


def levy_quartic():
    print("[2] Cauchy 駆動・4次ポテンシャルの定常密度")
    p = lambda x: 1 / (pi * (1 - x ** 2 + x ** 4))
    show("積分", quad(p, -np.inf, np.inf)[0], 1)
    show("E X^2", quad(lambda x: x * x * p(x), -np.inf, np.inf, limit=500)[0], 1, 1e-5)
    phi = lambda k: exp(-k / 2) * (cos(sqrt(3) * k / 2) + np.sin(sqrt(3) * k / 2) / sqrt(3))
    for k in (1.0, 2.0):
        show(f"phi({k})", 2 * quad(p, 0, np.inf, weight="cos", wvar=k)[0], phi(k), 1e-5)
    k = sp.symbols("k", positive=True)                      # 定常条件 phi''' = phi (k>0)
    f = sp.exp(-k / 2) * (sp.cos(sp.sqrt(3) * k / 2) + sp.sin(sp.sqrt(3) * k / 2) / sp.sqrt(3))
    print("     phi'''-phi =", sp.simplify(sp.diff(f, k, 3) - f))


def cle_ldp():
    print("[3] 移入死滅過程: 大偏差のポテンシャル（単位 k/gamma=1）")
    show("厳密 Phi(0)", quad(lambda x: -log(x), 0, 1)[0], 1)
    show("CLE  Phi(0)=4log2-2", quad(lambda x: 2 * (1 - x) / (1 + x), 0, 1)[0], 4 * log(2) - 2)


def ruin():
    print("[4] Cramer-Lundberg（指数請求）")
    u, z, lam, m, rho = sp.symbols("u z lambda m rho", positive=True)
    R = rho / ((1 + rho) * m)
    psi = lambda s: sp.exp(-R * s) / (1 + rho)
    c = (1 + rho) * lam * m
    r = c * sp.diff(psi(u), u) - lam * psi(u) + lam * sp.integrate(sp.expand(psi(u - z) * sp.exp(-z / m) / m), (z, 0, u)) + lam * sp.exp(-u / m)
    print("     residual =", sp.simplify(sp.powsimp(sp.expand(r))), " 指数: 厳密 R=rho/((1+rho)m), 拡散近似 2(c-lam m)/(lam E Z^2)=",
          sp.simplify(2 * (c - lam * m) / (lam * 2 * m ** 2)))
    for U in (5, 20):
        print("     rho=.2,m=1,u=%d: exact %.5f, diffusion approx %.5f" % (U, exp(-0.2 / 1.2 * U) / 1.2, exp(-0.2 * U)))


def merton():
    print("[5] Merton価格: Poisson混合 と 特性関数の反転")
    S, K, T, r, s, lam, a, d = 100., 100., 1., .03, .2, .5, -.1, .15
    kap = exp(a + d * d / 2) - 1

    def bs(S, K, T, r, s):
        d1 = (log(S / K) + (r + s * s / 2) * T) / (s * sqrt(T))
        return S * norm.cdf(d1) - K * exp(-r * T) * norm.cdf(d1 - s * sqrt(T))
    lp = lam * (1 + kap)
    mix = sum(exp(-lp * T) * (lp * T) ** n / factorial(n) * bs(S, K, T, r - lam * kap + n * log(1 + kap) / T, sqrt(s * s + n * d * d / T)) for n in range(40))
    psi = lambda u: 1j * u * (log(S) + (r - s * s / 2 - lam * kap) * T) - s * s * u * u * T / 2 + lam * T * (np.exp(1j * u * a - d * d * u * u / 2) - 1)
    f = lambda u, sh: (np.exp(psi(u - 1j * sh) - 1j * u * log(K)) / (1j * u)).real
    P1 = .5 + quad(lambda u: f(u, 1) / exp(psi(-1j).real), 1e-9, 200, limit=500)[0] / pi
    P2 = .5 + quad(lambda u: f(u, 0), 1e-9, 200, limit=500)[0] / pi
    show("Merton call", mix, S * P1 - K * exp(-r * T) * P2, 1e-6)
    print("     Black-Scholes (lam=0): %.6f" % bs(S, K, T, r, s))


def switching_lyap():
    print("[6] 切替による不安定化: A0=[[-1,K],[0,-1]], A1=[[-1,0],[K,-1]], K=4")
    K = 4.0
    print("     平均行列の固有値:", np.linalg.eigvals(np.array([[-1, K / 2], [K / 2, -1]])))
    for i, k in enumerate((0.05, 0.5, 5.0, 100.0)):
        rng = np.random.default_rng(np.random.SeedSequence(20261223, spawn_key=(3, 100, i)))
        n, M = 4000, 200
        v = np.tile([1.0, 1.0], (M, 1)) / sqrt(2)
        lg = np.zeros(M); T = np.zeros(M)
        for j in range(n):
            t = rng.exponential(1 / k, M)
            v[:, j % 2] += K * t * v[:, 1 - j % 2]
            nr = np.hypot(v[:, 0], v[:, 1]); v /= nr[:, None]
            lg += np.log(nr); T += t
        lam = -1 + lg / T
        print("     rate k=%6.2f: Lyapunov exponent %.4f (SE %.4f)" % (k, lam.mean(), lam.std(ddof=1) / sqrt(M)))


def homogenize():
    print("[7] 均質化の例: Var(X_D) と 二次変分の推定量")
    t, e, s, u = sp.symbols("t e s u", positive=True)
    v = 2 * sp.integrate(sp.integrate(sp.exp(-(u - s) / e) / e, (s, 0, u)), (u, 0, t))
    print("     Var - 2[t-e(1-e^{-t/e})] =", sp.simplify(v - 2 * (t - e * (1 - sp.exp(-t / e)))))
    for q in (0.01, 0.1, 1, 10, 100):
        print("     Delta/eps=%6.2f: E[X_Delta^2]/(2 Delta)=%.4f" % (q, 1 - (1 - exp(-q)) / q))


def bridge():
    print("[8] Gauss周辺の Schrodinger橋の共分散")
    s0, s1, sg, T = 1.0, 0.7, 0.8, 1.0
    x = np.linspace(-7, 7, 701); dx = x[1] - x[0]
    a = norm.pdf(x, 0, s0) * dx; b = norm.pdf(x, 0, s1) * dx
    G = np.exp(-(x[:, None] - x[None]) ** 2 / (2 * sg * sg * T))
    g = np.ones_like(x)
    for _ in range(500):
        f = a / (G @ g); g = b / (G.T @ f)
    P = f[:, None] * G * g
    show("cov", x @ P @ x, 0.5 * (sqrt(4 * s0 ** 2 * s1 ** 2 + (sg * sg * T) ** 2) - sg * sg * T), 1e-6)


def sync():
    print("[9] 加法的ノイズの1次元勾配系: Lyapunov指数 E[b'] = -(2/sigma^2)E[b^2]")
    for s in (0.5, 1.0):
        w = lambda x: exp(-2 / s ** 2 * (x ** 4 / 4 - x ** 2 / 2))
        Z = quad(w, -5, 5, points=[-1, 1])[0]
        l1 = quad(lambda x: (1 - 3 * x * x) * w(x), -5, 5, points=[-1, 1])[0] / Z
        l2 = -2 / s ** 2 * quad(lambda x: (x - x ** 3) ** 2 * w(x), -5, 5, points=[-1, 1])[0] / Z
        show(f"sigma={s}", l1, l2)


def delays():
    print("[10] 遅延: Erlang分布の臨界値 と ENSO遅延振動子")
    for m in (2, 3, 4, 10, 100):
        c = m * tan(pi / (2 * m)) / cos(pi / (2 * m)) ** m
        # x'=-b y_m, 平均遅延 1 の線形連鎖。b=c*(1±0.01) で最大実部の符号が変わる
        out = []
        for f in (0.99, 1.01):
            A = np.zeros((m + 1, m + 1)); A[0, m] = -c * f
            for i in range(1, m + 1):
                A[i, i - 1] = m; A[i, i] = -m
            out.append(np.linalg.eigvals(A).real.max())
        print("     m=%3d: b*tau critical=%.5f, max Re = %+.4f / %+.4f" % (m, c, *out))
    al = 0.75
    a = 3 * al - 2                                     # u' = a u - ... の線形化は u'=(1-3T*^2)u - al u(t-d)
    a = 1 - 3 * (1 - al)
    w = sqrt(al ** 2 - a ** 2); dc = acos(a / al) / w
    print("     ENSO alpha=.75: 線形化係数 a=%.3f, omega=%.5f, delta_c=%.5f, period=%.3f" % (a, w, dc, 2 * pi / w))
    print("     特性方程式の残差:", abs(1j * w - a + al * np.exp(-1j * w * dc)))
    for d in (dc * .98, dc * 1.02):
        g = lambda v: [v[0] - a + al * exp(-v[0] * d) * cos(v[1] * d), v[1] - al * exp(-v[0] * d) * np.sin(v[1] * d)]
        print("     delta=%.4f: Re root=%+.5f" % (d, fsolve(g, [0, w])[0]))


def reset():
    print("[11] リセット: 平均初到達時間の最小点")
    f = lambda z: (exp(z) - 1) / z ** 2
    r = minimize_scalar(f, bounds=(0.5, 3), method="bounded")
    print("     z*=%.5f, z/2 - (1-e^{-z}) = %.1e, D T/x_r^2 min=%.5f" % (r.x, r.x / 2 - 1 + exp(-r.x), r.fun))


def control():
    print("[12] LQR と Kalman-Bucy の双対性（2次元）")
    A = np.array([[0, 1.], [-1, -.3]]); C = np.array([[1., 0]]); Q = np.diag([0, .5]); R = np.array([[.2]])
    P = solve_continuous_are(A.T, C.T, Q, R)            # フィルタの P は (A^T, C^T) の LQR と同じ方程式
    S = np.zeros((2, 2)); h = 1e-3                      # Riccati微分方程式を前進積分
    F = lambda S: A @ S + S @ A.T + Q - S @ C.T @ np.linalg.solve(R, C @ S)
    for _ in range(60000):
        k1 = F(S); k2 = F(S + h / 2 * k1); S = S + h * k2
    print("     max|P_ARE - P_ODE| = %.2e" % np.abs(P - S).max())


def small_ones():
    print("[13] 小さな恒等式")
    t = sp.symbols("t", positive=True)
    print("     m=t^2: m'-2 sqrt(m) =", sp.simplify(sp.diff(t ** 2, t) - 2 * sp.sqrt(t ** 2)))
    a, s, h, x = sp.symbols("a s h x", real=True)       # Kubo振動子 dX=(a J - s^2/2)X dt + s J X dW のEM
    J = sp.Matrix([[0, -1], [1, 0]]); v = sp.Matrix([1, 0])
    d = (a * J - s ** 2 / 2 * sp.eye(2)) * h * v + v
    n = s * J * v
    print("     Kubo EM factor =", sp.factor(sp.expand((d.T * d)[0] + h * (n.T * n)[0])))
    T = sp.symbols("T")
    print("     FBSDE: sinT+cosT at 3pi/4 =", (sp.sin(T) + sp.cos(T)).subs(T, 3 * sp.pi / 4), ", cosT-sinT =", (sp.cos(T) - sp.sin(T)).subs(T, 3 * sp.pi / 4))
    # 線形BSDE: xi=W_T, f=ay+bz+c
    A, B, C, W = sp.symbols("A B C W")
    Y = sp.exp(A * (T - t)) * W + B * (T - t) * sp.exp(A * (T - t)) + C * (sp.exp(A * (T - t)) - 1) / A
    Z = sp.diff(Y, W)
    print("     linear BSDE residual =", sp.simplify(sp.diff(Y, t) + A * Y + B * Z + C))
    # 二状態の切替: 線形系の平均指数が負でも2次モーメントは発散しうる（GBM: a=0.3, sigma=1）
    print("     GBM a=.3, sigma=1: a-s^2/2=%.2f, 2a+s^2=%.2f" % (.3 - .5, .6 + 1))


def finance_and_others():
    print("[14] 金融: 実測度での価格、行使確率、分散をそろえた価格、永久プット")
    S, K, r, mu, s, T = 100., 100., .03, .1, .2, 1.
    d2 = lambda m, v: (log(S / K) + (m - v * v / 2) * T) / (v * sqrt(T))
    bs = lambda v: S * norm.cdf(d2(r, v) + v * sqrt(T)) - K * exp(-r * T) * norm.cdf(d2(r, v))
    th = (mu - r) / s
    g = lambda x: exp(-r * T - th * sqrt(T) * x - th * th * T / 2) * max(S * exp((mu - s * s / 2) * T + s * sqrt(T) * x) - K, 0) * norm.pdf(x)
    show("E_P[Gamma_T (S_T-K)^+] = BS", quad(g, -10, 10, limit=500, points=[-d2(mu, s)])[0], bs(s))
    print("     P(S_T>K): 実測度 %.4f, リスク中立 %.4f; 分散をそろえた BS %.4f" % (norm.cdf(d2(mu, s)), norm.cdf(d2(r, s)), bs(sqrt(.04 + .5 * (.01 + .0225)))))
    B = np.linspace(1, 99, 99001)
    show("永久プットの境界", B[np.argmax((K - B) * (S / B) ** (-2 * r / s ** 2))], 2 * r * K / (2 * r + s * s), 1e-4)
    print("[15] 歪Brown運動の接続条件、超Brown運動の全質量、リセットの小さい率での展開")
    a, q, m = sp.symbols("a q m")
    print("     f'(0+) =", sp.factor(sp.solve((2 * a - 1) * (q + m) / 2 + (q - m) / 2, q)[0]), " (m=f'(0-))")
    g_, t, l = sp.symbols("g t l", positive=True)
    U = l / (1 + g_ * l * t / 2)
    print("     Laplace指数の方程式の残差 =", sp.simplify(sp.diff(U, t) + g_ / 2 * U ** 2), ", l->oo:", sp.limit(U, l, sp.oo))
    R, m1, m2, m3 = sp.symbols("R m1 m2 m3")
    L = 1 - R * m1 + R ** 2 * m2 / 2 - R ** 3 * m3 / 6
    print("     E T_r =", sp.series((1 - L) / (R * L), R, 0, 2))
    print("[16] 核 e^{-t}+e^{-2t}: Gauss過程のMarkov条件 R(s,u)R(t,t)=R(s,t)R(t,u) (s,t,u=1,2,3)")
    k = lambda t: exp(-t) + exp(-2 * t)
    C = lambda s, t: quad(lambda x: k(s - x) * k(t - x), 0, s)[0]
    print("     %.4f vs %.4f" % (C(1, 3) * C(2, 2), C(1, 2) * C(2, 3)))
    print("[17] D25 の隣り合う新息の相関（離散の厳密値）")
    h, c, r_, b = .01, 2., .5, 1.
    for G in (1., 2., .5):
        gg = -1 - G * c
        P = (b * b + G * G * r_) / (-2 * gg - gg * gg * h)
        print("     K=%.1f: %.5f" % (G, c * h * ((1 + gg * h) * c * h * P - G * r_ * h) / (r_ * h + (c * h) ** 2 * P)))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    np.set_printoptions(precision=4)
    for f in (bursts, levy_quartic, cle_ldp, ruin, merton, switching_lyap, homogenize, bridge, sync, delays, reset, control, small_ones, finance_and_others):
        f()
