"""PR3 第13章の数値・有限の反例・恒等式を確かめる。不一致は assert で非0終了する。
有限の行列は有理数、積分は数値積分で確かめる（許容誤差は各行に書く）。
乱数を使う実験は sim_ch13.py にある。使い方: python check_ch13.py
"""
import math
import sys
from fractions import Fraction as F

import numpy as np
from scipy.integrate import quad
from scipy.linalg import expm
from scipy.stats import binom, norm

sys.stdout.reconfigure(encoding="utf-8")
PHI = norm.cdf
dens = norm.pdf
GH_x, GH_w = np.polynomial.hermite_e.hermegauss(120)
GH_w = GH_w / GH_w.sum()


def EZ(f):
    """E f(Z), Z~N(0,1)（f は滑らかなもの）"""
    return float(np.dot(GH_w, f(GH_x)))


def close(a, b, tol=1e-8, name=""):
    assert abs(a - b) <= tol, (name, a, b)


def ex_two_state():
    al, be, s, t = 0.7, 1.9, 0.4, 1.1
    c = al + be
    Q = np.array([[-al, al], [be, -be]])

    def P(u):
        e = math.exp(-c * u)
        return np.array([[be + al * e, al * (1 - e)], [be * (1 - e), al + be * e]]) / c

    assert np.allclose(P(t), expm(t * Q))
    assert np.allclose(P(s) @ P(t), P(s + t))
    assert np.allclose(np.array([be, al]) / c @ Q, 0)


def cex_pmp():
    Q = [[F(-1), F(-1, 2)], [F(-1, 2), F(-1)]]
    f = [1, -3]
    assert Q[0][0] * f[0] + Q[0][1] * f[1] == F(1, 2)  # 正の最大値の点で Qf>0
    Qn = np.array(Q, dtype=float)
    for t in (0.1, 1.0, 3.0):
        P = expm(t * Qn)
        close(np.abs(P).sum(axis=1).max(), math.exp(-t / 2), name="縮小")
        assert P[0, 1] < 0  # 正値でない


def cex_ctmc():
    # i>=1 から 0 へ率 1、または率 i。P_t 1_{0}(i)
    for t in (0.3, 2.0):
        for i in (1, 5, 1000):
            Q1 = np.array([[0.0, 0.0], [1.0, -1.0]])
            Qi = np.array([[0.0, 0.0], [i, -i]])
            close(expm(t * Q1)[1, 0], 1 - math.exp(-t))
            close(expm(t * Qi)[1, 0], 1 - math.exp(-i * t))
    # 線形死亡過程 P_t 1_j(i)=P(Bin(i,e^-t)=j)
    n, t = 12, 0.7
    Q = np.zeros((n + 1, n + 1))
    for i in range(1, n + 1):
        Q[i, i - 1], Q[i, i] = i, -i
    P = expm(t * Q)
    assert np.allclose(P[n], binom.pmf(np.arange(n + 1), n, math.exp(-t)))


def cex_delay():
    tent = lambda y: max(0.0, 1 - 2 * abs(y - 1))
    v0 = quad(lambda u: tent(max(1 - u, 0)) * math.exp(-u), 0, 60, points=[0.5])[0]
    assert v0 <= 1 - math.exp(-0.5) < 1
    close(tent(1e-9 + 1), 1.0, 1e-8)
    # チャップマン・コルモゴロフ（x=0）：E f((s+t-T)^+) = E[p_t(X_s, f)]
    f = lambda y: math.exp(-(y - 0.7) ** 2)
    P0 = lambda t: math.exp(-t) * f(0) + quad(lambda u: math.exp(-u) * f(t - u), 0, t)[0]
    s, t = 0.8, 1.3
    rhs = math.exp(-s) * P0(t) + quad(lambda u: math.exp(-u) * f(s - u + t), 0, s)[0]
    close(P0(s + t), rhs, 1e-10, "CK delay")


def cex_sin():
    for n in (10, 1000, 100000):
        x, y = math.sqrt(2 * math.pi * n), math.sqrt(2 * math.pi * n + math.pi / 2)
        close(math.sin(y * y) - math.sin(x * x), 1.0, 1e-6)
        assert y - x < math.pi / (4 * x) + 1e-9


def bm_resolvent():
    lam = 0.8
    k = math.sqrt(2 * lam)
    g = lambda y: math.exp(-y * y)

    def u(x):
        left = quad(lambda y: math.exp(-k * (x - y)) * g(y), -12, x, epsabs=1e-13)[0]
        right = quad(lambda y: math.exp(-k * (y - x)) * g(y), x, 12, epsabs=1e-13)[0]
        return (left + right) / k

    for x in (-1.0, 0.0, 0.6):
        h = 1e-3
        u2 = (u(x + h) - 2 * u(x) + u(x - h)) / h ** 2
        close(lam * u(x) - u2 / 2, g(x), 1e-5, "resolvent ODE")
        # ラプラス変換との一致
        lap = quad(lambda t: math.exp(-lam * t) * math.exp(-x * x / (1 + 2 * t)) / math.sqrt(1 + 2 * t), 0, 80)[0]
        close(u(x), lap, 1e-7, "resolvent Laplace")


def reflect_cex():
    F_ = lambda t: 2 * math.exp(t / 2) * PHI(-math.sqrt(t))
    for t in (0.1, 1.0, 3.0):
        direct = quad(lambda z: 2 * math.exp(-math.sqrt(t) * z) * dens(z), 0, 40)[0]
        close(F_(t), direct)
        integ = quad(F_, 0, t)[0]
        close(F_(t) - 1 - integ / 2, -math.sqrt(2 * t / math.pi), 1e-8, "E M_t")
        assert F_(t) - 1 <= t / 2 - math.sqrt(2 * t / math.pi)


def absorb_formula():
    f = lambda y: math.cos(y) * math.exp(-y / 3) + 0.5 * math.exp(-y * y)
    f0 = f(0)
    go = lambda y: math.copysign(1, y) * (f(abs(y)) - f0) if y != 0 else 0.0

    def S(fun, t, x):
        """遷移密度（壁で消える部分）と壁の質量による直接の式"""
        r = math.sqrt(t)
        if x == 0:
            return fun(0)
        inside = quad(lambda y: fun(y) * (dens((y - x) / r) - dens((y + x) / r)) / r, 0, x + 12 * r, epsabs=1e-12)[0]
        return inside + fun(0) * 2 * PHI(-x / r)

    for t, x in ((0.5, 0.3), (1.2, 2.0)):
        r = math.sqrt(t)
        ext = quad(lambda y: go(y) * dens((y - x) / r) / r, x - 12 * r, x + 12 * r, points=[0], epsabs=1e-12)[0]
        close(S(f, t, x), f0 + ext, 1e-9, "S=f0+P go")
    s, t, x = 0.3, 0.5, 0.8
    cache = {}

    def St(y):
        if y not in cache:
            cache[y] = S(f, t, y)
        return cache[y]

    close(S(St, s, x), S(f, s + t, x), 1e-7, "semigroup")
    # 形式的導出の m'(t)=p_y(t,0)/2
    x, t, h = 1.0, 0.7, 1e-5
    m = lambda t: 2 * PHI(-x / math.sqrt(t))
    p = lambda t, y: (dens((y - x) / math.sqrt(t)) - dens((y + x) / math.sqrt(t))) / math.sqrt(t)
    close((m(t + h) - m(t - h)) / (2 * h), (p(t, h) - p(t, -h)) / (4 * h), 1e-6, "flux")
    # 演習 B4
    close(1 - m(1.0), 2 * PHI(1) - 1)
    assert round(2 * 0.8413 - 1, 4) == 0.6826 and round(float(PHI(1)), 4) == 0.8413


def core_cex():
    for t in (0.2, 1.0, 4.0):
        close(EZ(lambda z: np.exp(-t * z * z)), 1 / math.sqrt(1 + 2 * t), 1e-8)
        assert 1 / math.sqrt(1 + 2 * t) < 1


def ou():
    th, sg = 1.3, 0.8
    var = lambda t: sg ** 2 * (1 - math.exp(-2 * th * t)) / (2 * th)  # 本文の v_t
    a, b = 0.4, 0.9
    close(math.exp(-2 * th * b) * var(a) + var(b), var(a + b), name="分散の合成")
    f = lambda x: np.exp(-(x - 0.5) ** 2)
    f1 = lambda x: -2 * (x - 0.5) * f(x)
    f2 = lambda x: (4 * (x - 0.5) ** 2 - 2) * f(x)
    L = lambda x: -th * x * f1(x) + sg ** 2 / 2 * f2(x)
    P = lambda fun, t, x: EZ(lambda z: fun(math.exp(-th * t) * x + math.sqrt(var(t)) * z))
    for t, x in ((0.3, -1.0), (1.1, 0.7)):
        h = 1e-5
        close((P(f, t + h, x) - P(f, t - h, x)) / (2 * h), P(L, t, x), 1e-7, "d/dt P f = P L f")
    v = sg ** 2 / (2 * th)
    Epi = lambda fun: EZ(lambda z: fun(math.sqrt(v) * z))
    close(Epi(L), 0.0, 1e-10, "不変")
    g = lambda x: 1 / np.cosh(x)
    g1 = lambda x: -np.tanh(x) / np.cosh(x)
    g2 = lambda x: (np.tanh(x) ** 2 - 1 / np.cosh(x) ** 2) / np.cosh(x)
    Lg = lambda x: -th * x * g1(x) + sg ** 2 / 2 * g2(x)
    close(Epi(lambda x: f(x) * Lg(x)), -sg ** 2 / 2 * Epi(lambda x: f1(x) * g1(x)), 1e-8, "C4(1)")
    t = 0.6
    left = Epi(lambda x: f(x) * np.array([P(g, t, xi) for xi in x]))
    right = Epi(lambda x: g(x) * np.array([P(f, t, xi) for xi in x]))
    close(left, right, 1e-8, "C4(2)")
    # 定義域の評価 |x f'(x)| <= sup_{y>=x}|Lf(y)|/theta
    xs = np.linspace(0.01, 8, 4000)
    Lv = np.abs(L(xs))
    tail = np.maximum.accumulate(Lv[::-1])[::-1]
    assert np.all(np.abs(xs * f1(xs)) <= tail / th + 1e-9)


def drift_exit():
    """演習 B1: 上端から出る確率と平均時間を、差分法で解いた境界値問題と比べる"""
    mu, a, b = 0.7, 1.0, 2.0
    n = 3000
    h = (a + b) / n
    i0 = int(round(a / h))
    A = np.zeros((n - 1, n - 1))
    for i in range(n - 1):
        A[i, i] = -1 / h ** 2
        if i > 0:
            A[i, i - 1] = 0.5 / h ** 2 - mu / (2 * h)
        if i < n - 2:
            A[i, i + 1] = 0.5 / h ** 2 + mu / (2 * h)
    rhs_p = np.zeros(n - 1)
    rhs_p[-1] = -(0.5 / h ** 2 + mu / (2 * h))
    p_num = np.linalg.solve(A, rhs_p)[i0 - 1]
    t_num = np.linalg.solve(A, -np.ones(n - 1))[i0 - 1]
    p = (math.exp(2 * mu * a) - 1) / (math.exp(2 * mu * a) - math.exp(-2 * mu * b))
    close(p, p_num, 1e-5, "B1 p")
    close((p * b - (1 - p) * a) / mu, t_num, 1e-5, "B1 E tau")


def laplace_exit():
    close(round((7.3891 + 0.1353) / 2, 4), 3.7622)
    close(1 / 3.7622, 0.2658, 5e-5)
    close(1 / math.cosh(2), 0.2658, 5e-5)
    close(round(math.exp(2), 4), 7.3891)
    close(round(math.exp(-2), 4), 0.1353)


def birth_death():
    lam, mu = F(2), F(5)
    rho = lam / mu
    pi = [(1 - rho) * rho ** n for n in range(8)]
    assert -lam * pi[0] + mu * pi[1] == 0
    for n in range(1, 7):
        assert lam * pi[n - 1] - (lam + mu) * pi[n] + mu * pi[n + 1] == 0


def uniform_jump():
    r, s, t = 1.7, 0.4, 0.9
    # p_t = e^{-rt} δ + (1-e^{-rt}) U の合成（係数の比較）
    a = lambda u: math.exp(-r * u)
    close(a(s) * a(t), a(s + t))
    close(a(t) * (1 - a(s)) + (1 - a(t)), 1 - a(s + t))


def derivatives():
    def d(f, x, k, h=1e-3):
        if k == 1:
            return (f(x + h) - f(x - h)) / (2 * h)
        return (f(x + h) - 2 * f(x) + f(x - h)) / h ** 2

    table = [(lambda x: math.exp(-x), -1, 1),
             (lambda x: (1 + x) * math.exp(-x), 0, -1),
             (lambda x: (2 + x) * math.exp(-x), -1, 0),
             (lambda x: math.exp(-x ** 3), 0, 0)]
    for f, d1, d2 in table:
        close(d(f, 0.0, 1), d1, 1e-5)
        close(d(f, 0.0, 2), d2, 1e-2)
    # A2(ウ)
    xs = np.linspace(-0.7, 0.7, 10001)
    poly = 1 - xs ** 2 / 2 + xs ** 4
    assert np.all(poly > 0) and np.all(poly <= 1 + 1e-15)
    assert math.factorial(4) * 1 == 24


def poisson_forward():
    lam, t, h = 1.4, 0.8, 1e-5
    p = lambda n, t: math.exp(-lam * t) * (lam * t) ** n / math.factorial(n)
    for n in (0, 1, 3):
        prev = p(n - 1, t) if n else 0.0
        close((p(n, t + h) - p(n, t - h)) / (2 * h), lam * (prev - p(n, t)), 1e-7)


def ou2d_counterexample():
    """演習 13-D1: v_r=p chi log N について、|v_r| と |L v_r| の上限が r によらず、(x・∇v_r)(r,0)=-4 log r となること。
    微分は多項式と対数の具体的な式（数式処理）で作り、原点の近くで細かい格子の上で評価する。"""
    import sympy as sp

    X, E, e4 = sp.symbols("X E e4", real=True)  # X=xi, E=eta, e4=r^{-4}
    bump = lambda u: sp.exp(1 - 1 / (1 - (2 * u) ** 2))  # 台は |u|<1/2。chi は 1 に平らに近づける
    flat = lambda u: 1 - (1 - bump(u)) ** 4  # 原点で 1、微分は 7 次まで 0
    chi = flat(X) * flat(E)
    v = (E ** 2 + X) * chi * sp.log(e4 + E ** 4 + X ** 2)
    Lv = sp.exp(-2 * X) / 2 * (sp.sqrt(e4) * sp.diff(v, X, 2) + sp.diff(v, E, 2)) - sp.diff(v, X)
    fv, fL, fD = (sp.lambdify((X, E, e4), g, "numpy", cse=True) for g in (v, Lv, sp.diff(v, X)))
    sup_v, sup_L = [], []
    for r in (10.0, 1e2, 1e3, 1e4):
        pos = np.concatenate([np.geomspace(1e-10, 0.05, 500), np.linspace(0.05, 0.499, 300)])
        g = np.concatenate([-pos[::-1], [0.0], pos])
        x, e = np.meshgrid(g, g, indexing="ij")
        with np.errstate(all="ignore"):
            a, b = fv(x, e, r ** -4), fL(x, e, r ** -4)
        assert np.isfinite(a).all() and np.isfinite(b).all()
        sup_v.append(np.abs(a).max())
        sup_L.append(np.abs(b).max())
        close(float(fD(0.0, 0.0, r ** -4)), -4 * math.log(r), 1e-9, "x・grad v")
    print("   sup|v_r| =", np.round(sup_v, 4), " sup|Lv_r| =", np.round(sup_L, 3))
    assert max(sup_v) <= 1.01 * min(sup_v) and max(sup_L) <= 1.05 * min(sup_L)


def reflected_ou_euler():
    """演習 13-D2: ドリフトを加えた方法(1)の E[X_t] の偏り（正規分布の式で厳密に計算）が h を半分にすると約半分になること"""
    absmean = lambda m, sd: 2 * sd * dens(m / sd) + m * (2 * PHI(m / sd) - 1)
    th, t = 1.0, 1.0
    for x in (0.0, 1.0):
        exact = absmean(math.exp(-th * t) * x, math.sqrt((1 - math.exp(-2 * th * t)) / (2 * th)))
        bias = []
        for n in (40, 80, 160):
            h = t / n
            a = 1 - th * h
            bias.append(absmean(a ** n * x, math.sqrt(h * (1 - a ** (2 * n)) / (1 - a * a))) - exact)
        for u, w in zip(bias, bias[1:]):
            assert 1.9 <= u / w <= 2.2, bias


def weak_not_strong():
    """定理13.8 の (H2) だけを外した例: t>0 で一様分布に移る核のチャップマン・コルモゴロフの等式"""
    one, half = [[F(1), F(0)], [F(0), F(1)]], [[F(1, 2)] * 2] * 2
    mul = lambda a, b: [[sum(a[i][k] * b[k][j] for k in range(2)) for j in range(2)] for i in range(2)]
    assert mul(half, half) == half and mul(one, half) == half and mul(half, one) == half and mul(one, one) == one


def main():
    tests = [ex_two_state, cex_pmp, cex_ctmc, cex_delay, cex_sin, bm_resolvent, reflect_cex, absorb_formula,
             core_cex, ou, drift_exit, laplace_exit, birth_death, uniform_jump, derivatives, poisson_forward,
             ou2d_counterexample, reflected_ou_euler, weak_not_strong]
    for t in tests:
        t()
        print("ok", t.__name__)
    print(f"全 {len(tests)} 項目が一致")


if __name__ == "__main__":
    main()
