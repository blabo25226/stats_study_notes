"""第7章「安定性とリヤプノフ関数」の本文と解答に出る数値・恒等式・反例を assert で確かめる。

使い方: python verify/check_ch07.py          （不一致があれば AssertionError で非0終了）
        python verify/check_ch07.py figure   （検算に加えて、図 figs/ch07_pendulum.pdf を作り直す）

乱数は使わない（sim_ch07.py はない）。恒等式は sympy、軌道は scipy の DOP853 と自作のルンゲ・クッタ法で調べる。
有限個の点と有限の時間で調べるだけなので、安定性や極限の証明の代わりにはならない。
次の証明は、数値では確かめていない：極限集合の性質（命題7.9）、演習7.8 の (1)(2)、演習7.11 (1) の V(y)>0。

数値実験（決定論的。比べる理論値と合否の基準は、計算の前に決めた）
  実験1 減衰振り子（gamma=0.2、(2.5,0) から）
        E はどの刻みでも、どの1歩でも増えない（許容 1e-14）。
        60<=t<=120 の log E の傾きが -gamma から 2% 以内（原点の近くの線形化から）。
        4次のルンゲ・クッタ法の t=20 の誤差（h=0.2,0.1,0.05,0.025）の次数が 4±0.2。
  実験2 失敗例：オイラー法は h>gamma で原点が不安定になる（|1+h lambda|^2=1-gamma h+h^2）。
        (0.1,0) から t=400 まで。h=0.1 で最後の E<1e-6、h=0.3 で最後の E>最初の E。
  実験3 準ポテンシャル（演習 D1）：曲線を折れ線にし、作用を L-BFGS-B で最小化する。
        初期の曲線は、まっすぐなもの1本と、左右に曲げたもの2本。3つの結果の最小値をとる。
        正解の分かる系（勾配+直交する回転）で、理論値 1.5 との相対差が 1e-3 以下で、N を2倍にすると差が 1/3 以下。
        D1(4) の系では、N と T を変えた相対差が 1e-4 未満で、流れに沿って値が減り、証明した下限 x^2/2+y^2 以上であること。
        失敗例：(2,0) では、まっすぐな初期の曲線だけだと x 軸を離れられず、最小でない値 4 に止まる。
        本文と解答に載せた計算値との照合は、試しの計算の値を写したもので、再現性の検査である。
"""
import math
import pathlib
import platform
import sys

import numpy as np
import scipy
import sympy as sp
from scipy.integrate import solve_ivp
from scipy.linalg import expm, solve_continuous_lyapunov
from scipy.optimize import minimize

x, y, v, th, xi, t, k = sp.symbols("x y v theta xi t k", real=True)
g, eps = sp.symbols("gamma epsilon", positive=True)


def zero(e):
    assert sp.simplify(e) == 0, e


def lie(V, f, z):
    return sum(sp.diff(V, a) * b for a, b in zip(z, f))


def traj(f, z0, T, **kw):
    r = solve_ivp(f, (0, T), z0, method="DOP853", rtol=1e-11, atol=1e-13, dense_output=True, **kw)
    return r


def sec_def():
    # 解の公式
    x0 = sp.symbols("x0", positive=True)
    s = x0 / (1 + x0 * t)  # 演習7.1 (ア)
    zero(s.diff(t) + s**2)
    s = x0 / (1 - x0 * t)  # 演習7.1 (イ)
    zero(s.diff(t) - s**2)
    for z0, lim in ((0.01, 1), (0.5, 1), (5.0, 1), (-0.01, -1), (-3.0, -1)):  # 演習7.1 (ウ) の吸引域
        assert abs(traj(lambda s_, z: [z[0] - z[0] ** 3], [z0], 40).y[0, -1] - lim) < 1e-8
    s = x0 / sp.sqrt(1 + 2 * x0**2 * t)
    zero(s.diff(t) + s**3)
    # 反例7.2：r と cot の式、t=cot(vt0/2) で vt=pi
    r0 = sp.symbols("r0", positive=True)
    r = 1 / (1 + (1 / r0 - 1) * sp.exp(-t))
    zero(r.diff(t) - r * (1 - r))
    f = lambda s_, z: [z[0] * (1 - z[0]), 1 - math.cos(z[1])]
    for a in (0.5, 0.1, 0.02):
        t1 = 1 / math.tan(a / 2)
        z = traj(f, [1.0, a], t1).y[:, -1]
        assert abs(z[1] - math.pi) < 1e-6
    for r0_, a in ((0.2, 1.0), (3.0, 4.0), (1.0, 0.01)):
        z = traj(f, [r0_, a], 4000).y[:, -1]
        d = math.hypot(z[0] * math.cos(z[1]) - 1, z[0] * math.sin(z[1]))
        assert d < 1e-2, d


def sec_direct():
    # 例題7.1
    F = (-x + 2 * y**2, -y - x * y)
    V = x**2 / 2 + y**2
    zero(lie(V, F, (x, y)) + 2 * V)
    c = sp.symbols("c")
    zero(lie((x**2 + c * y**2) / 2, F, (x, y)) - (-x**2 - c * y**2 + (2 - c) * x * y**2))
    # 反例7.6
    F = (-x + x**2 * y, -y)
    V = x**2 / (1 + x**2) + y**2
    s, q = x / (1 + x**2), x**2 / (1 + x**2)
    zero(lie(V, F, (x, y)) + 2 * (s**2 - q * s * y + y**2))
    w = x * y
    zero(lie(w, F, (x, y)) - w * (w - 2))
    X = np.linspace(-30, 30, 1201)
    Y = np.linspace(-5, 5, 401)
    XX, YY = np.meshgrid(X, Y)
    dV = sp.lambdify((x, y), lie(V, F, (x, y)))(XX, YY)
    S = XX / (1 + XX**2)
    assert (dV <= -(S**2 + YY**2) + 1e-12).all()
    # xy=2 の上の解は (x0 e^t, y0 e^-t)、V は 1 に減る
    vals = [(a * a / (1 + a * a) + 4 / a**2) for a in np.exp(np.linspace(0, 8, 50))]
    assert (np.diff(vals) < 0).all() and abs(vals[-1] - 1) < 1e-5


def sec_lin():
    A = sp.Matrix([[-1, k], [0, -1]])
    P = sp.Matrix([[1, k / 2], [k / 2, 1 + k**2 / 2]])
    assert sp.simplify(A.T * P + P * A + 2 * sp.eye(2)) == sp.zeros(2)
    zero(P.det() - 1 - k**2 / 4)
    # 定理7.7 の評価（いくつかの k と、演習A2 の行列）
    for K, Q in ((0, 2), (3, 2), (10, 2), (None, 1)):
        An = np.array([[-1, K], [0, -1]], float) if K is not None else np.array([[0, 1], [-1, -1]], float)
        Pn = solve_continuous_lyapunov(An.T, -Q * np.eye(2))
        lo, hi = np.linalg.eigvalsh(Pn)
        assert lo > 0
        for s in np.linspace(0, 20, 201):
            assert np.linalg.norm(expm(s * An), 2) <= math.sqrt(hi / lo) * math.exp(-Q * s / (2 * hi)) + 1e-12
    # |x|^2 の微分が正になる向き（|k|>2）
    An = np.array([[-1, 3], [0, -1]], float)
    assert np.linalg.eigvalsh(An + An.T).max() > 0
    assert np.linalg.eigvalsh(np.array([[-1, 1.9], [0, -1]]) + np.array([[-1, 1.9], [0, -1]]).T).max() < 0


def sec_lasalle():
    for F in ((0, -y), (y, -x - y)):
        zero(lie((x**2 + y**2) / 2, F, (x, y)) + y**2)
    lam = np.linalg.eigvals(np.array([[0, 1], [-1, -1]], float))
    assert np.allclose(sorted(lam.imag), [-math.sqrt(3) / 2, math.sqrt(3) / 2]) and np.allclose(lam.real, -0.5)
    s = sp.exp(sp.exp(-t) - 1)
    zero(s.diff(t) + sp.exp(-t) * s)
    assert sp.limit(s, t, sp.oo) == sp.exp(-1)


def sec_pend():
    # 無次元化：m l^2 th''=-m g0 l sin th-c th'、時間 s=t sqrt(g0/l)、両辺を m g0 l で割る
    m, l, g0, c, a1, a2 = sp.symbols("m l g0 c a1 a2", positive=True)  # a1、a2 は s での1階、2階微分
    w = sp.sqrt(g0 / l)
    zero((m * l**2 * w**2 * a2 + m * g0 * l * sp.sin(th) + c * w * a1) / (m * g0 * l)
         - (a2 + sp.sin(th) + c / (m * l**2) * sp.sqrt(l / g0) * a1))
    F = (v, -sp.sin(th) - g * v)
    E = v**2 / 2 + 1 - sp.cos(th)
    zero(lie(E, F, (th, v)) + g * v**2)
    # E<2、|theta|<pi の格子点から出た解は原点へ（gamma=0.2, 1）
    for gam in (0.2, 1.0):
        f = lambda s, z: [z[1], -math.sin(z[0]) - gam * z[1]]
        for a in (-3.0, -1.5, 0.0, 1.5, 3.0):
            vm = math.sqrt(2 * (1.98 - 1 + math.cos(a))) if 1.98 - 1 + math.cos(a) > 0 else 0
            for b in (-vm, 0.0, vm):
                z = traj(f, [a, b], 200).y[:, -1]
                assert np.abs(z).max() < 1e-6, (gam, a, b, z)
    # 真上の平衡点の V
    F = (v, sp.sin(xi) - g * v)
    V = v * sp.sin(xi) + g * (1 - sp.cos(xi))
    zero(lie(V, F, (xi, v)) - sp.sin(xi) ** 2 - v**2 * sp.cos(xi))


G = 0.2


def pf(z):
    return np.array([z[1], -np.sin(z[0]) - G * z[1]])


def energy(z):
    return 0.5 * z[1] ** 2 + 1 - np.cos(z[0])


def rk4(z, h, n):
    out = [np.array(z, float)]
    for _ in range(n):
        z = out[-1]
        a = pf(z)
        b = pf(z + h / 2 * a)
        c = pf(z + h / 2 * b)
        d = pf(z + h * c)
        out.append(z + h / 6 * (a + 2 * b + 2 * c + d))
    return np.array(out).T


def euler(z, h, n):
    out = [np.array(z, float)]
    for _ in range(n):
        out.append(out[-1] + h * pf(out[-1]))
    return np.array(out).T


def exp1():
    f = lambda s, z: pf(z)
    r = solve_ivp(f, (0, 120), [2.5, 0], method="DOP853", rtol=1e-12, atol=1e-13, dense_output=True)
    for s, val in ((0, 1.80), (20, 3.88e-2), (40, 7.93e-4), (60, 1.55e-5)):
        assert abs(energy(r.sol(s)) / val - 1) < 5e-3, (s, energy(r.sol(s)))
    s = np.linspace(60, 120, 6001)
    slope = np.polyfit(s, np.log(energy(r.sol(s))), 1)[0]
    print("  slope of log E:", slope)
    assert abs(slope + G) < 0.02 * G and abs(slope + 0.1999) < 5e-5
    ref = solve_ivp(f, (0, 20), [2.5, 0], method="DOP853", rtol=1e-13, atol=1e-14).y[:, -1]
    err = []
    for h, val in ((0.2, 5.2e-5), (0.1, 3.5e-6), (0.05, 2.3e-7), (0.025, 1.4e-8)):
        p = rk4([2.5, 0], h, round(20 / h))
        assert np.diff(energy(p)).max() <= 1e-14
        err.append(np.abs(p[:, -1] - ref).max())
        assert abs(err[-1] / val - 1) < 0.03, (h, err[-1])
    order = -np.diff(np.log2(err))
    print("  RK4 errors:", err, "order:", order)
    assert (abs(order - 4) < 0.2).all() and np.allclose(order, [3.90, 3.95, 3.98], atol=6e-3)
    # 図の右の計算（h=0.05、t=80 まで）でも E は増えない
    assert np.diff(energy(rk4([2.5, 0], 0.05, 1600))).max() <= 1e-14
    r = solve_ivp(f, (0, 200), [0, 3], method="DOP853", rtol=1e-12, atol=1e-13)
    assert np.abs(r.y[:, -1] - [2 * math.pi, 0]).max() < 1e-6


def exp2():
    for h in (0.1, 0.3):
        J = np.eye(2) + h * np.array([[0, 1], [-1, -G]])
        fac = math.sqrt(1 - G * h + h * h)
        assert abs(abs(np.linalg.eigvals(J)[0]) - fac) < 1e-12
        # 固有ベクトルの座標での長さは毎歩 fac 倍。ユークリッドの長さの比は歩ごとに変わる
        W = np.linalg.inv(np.linalg.eig(J)[1])
        z, ratio, tot = np.array([0.1, 0.0]), [], []
        for n in range(1, 201):
            z1 = J @ z
            assert abs(np.linalg.norm(W @ z1) / np.linalg.norm(W @ z) - fac) < 1e-12
            ratio.append(np.linalg.norm(z1) / np.linalg.norm(z))
            tot.append(np.linalg.norm(z1) / fac**n)
            z = z1
        assert max(ratio) - min(ratio) > 0.01 and np.linalg.norm(z) > 0
        cond = np.linalg.cond(W)
        assert 0.1 / cond - 1e-12 <= min(tot) and max(tot) <= 0.1 * cond + 1e-12
    e1 = energy(euler([0.1, 0], 0.1, 4000))
    e3 = energy(euler([0.1, 0], 0.3, 1333))
    print("  Euler E(400): h=0.1", e1[-1], " h=0.3", e3[0], "->", e3[-1], "range late", e3[-300:].min(), e3[-300:].max())
    assert e1[-1] < 1e-6 and e3[-1] > e3[0] and abs(e3[0] - 0.005) < 1e-4 and e3[-300:].min() > 0.8 and e3[-300:].max() < 1.5


def sec_grad():
    X = sp.symbols("X", positive=True)
    U = X**6 * (2 + sp.sin(1 / X))
    zero(U.diff(X) - X**4 * (X * (12 + 6 * sp.sin(1 / X)) - sp.cos(1 / X)))
    d1 = sp.lambdify(X, U.diff(X))
    d2 = sp.lambdify(X, U.diff(X, 2))
    for n in range(3, 60):
        assert d1(1 / (2 * n * math.pi)) < 0 < d1(1 / ((2 * n + 1) * math.pi))
    # U'' の候補が 0 に近づく（C^2 級）：|U''|<=C x^2
    for a in np.geomspace(1e-5, 1e-1, 400):
        assert abs(d2(a)) <= 150 * a**2
    # 極小点でないのに安定な例：U'=-x^4 sin^2(1/x)。C^2 級で、解は隣の平衡点を越えない
    dU = -X**4 * sp.sin(1 / X) ** 2
    zero(dU.diff(X) + 4 * X**3 * sp.sin(1 / X) ** 2 - X**2 * sp.sin(2 / X))
    q = lambda s, z: [z[0] ** 4 * math.sin(1 / z[0]) ** 2]
    for n in (1, 3, 10):
        lo, hi = 1 / ((n + 1) * math.pi), 1 / (n * math.pi)
        for z0, top in ((0.5 * (lo + hi), hi), (-0.5 * (lo + hi), -lo)):
            z = traj(q, [z0], 1e5).y[0]
            assert (np.diff(z) >= -1e-12).all() and z[-1] <= top + 1e-9 and z[-1] > z0


def sec_noise():
    # LV の計算
    s, T, mu, p, a = sp.symbols("sigma T mu p a", positive=True)
    L = lambda V, b, sg, z=x: b * sp.diff(V, z) + sg**2 / 2 * sp.diff(V, z, 2)
    zero(L(x**2, -a * x, s) - (-2 * a * x**2 + s**2))
    zero(L(x**2, mu * x, s * x) - (2 * mu + s**2) * x**2)
    E = v**2 / 2 + 1 - sp.cos(th)
    zero(v * E.diff(th) + (-sp.sin(th) - g * v) * E.diff(v) + g * T * E.diff(v, 2) - (-g * v**2 + g * T))


def ans_ab():
    # A1（ウ）指数安定の評価：x>=1/2 で u=(x-1)^2 の微分 <= -(3/2)u
    f = x - x**3
    zero(2 * (x - 1) * f + 2 * (x - 1) ** 2 * x * (x + 1))
    # A2
    A = sp.Matrix([[0, 1], [-1, -1]])
    P = sp.Matrix([[sp.Rational(3, 2), sp.Rational(1, 2)], [sp.Rational(1, 2), 1]])
    assert A.T * P + P * A == -sp.eye(2)
    ev = sorted(float(e) for e in P.eigenvals())
    assert abs(ev[0] - (5 - math.sqrt(5)) / 4) < 1e-12 and abs(ev[1] - (5 + math.sqrt(5)) / 4) < 1e-12
    assert abs(math.sqrt(ev[1] / ev[0]) - (1 + math.sqrt(5)) / 2) < 1e-12  # C は黄金比
    assert abs(1 / (2 * ev[1]) - (5 - math.sqrt(5)) / 10) < 1e-12
    # B1
    F = (v, -sp.sin(th) - g * v)
    V = v**2 / 2 + 1 - sp.cos(th) + eps * v * sp.sin(th)
    zero(lie(V, F, (th, v)) + (g - eps * sp.cos(th)) * v**2 + eps * g * v * sp.sin(th) + eps * sp.sin(th) ** 2)
    zero((g - eps) * eps - (eps * g / 2) ** 2 - eps * (4 * g - eps * (4 + g**2)) / 4)
    zero(g - 4 * g / (4 + g**2) - g**3 / (4 + g**2))
    # B2 (1)
    dV = lie(x**2 + y**2, (-x + x**2 * y, -y), (x, y))
    zero(dV + 2 * (x**2 + y**2) - 2 * x**3 * y)
    XX, YY = np.meshgrid(np.linspace(-1.5, 1.5, 301), np.linspace(-1.5, 1.5, 301))
    R2 = XX**2 + YY**2
    assert (sp.lambdify((x, y), dV)(XX, YY) <= -R2 * (2 - R2) + 1e-12).all()
    # B3：G が有界だと大域漸近安定でない例
    zero((x**2 / (2 * (1 + x**2))).diff(x) - x / (1 + x**2) ** 2)
    assert 4 - math.pi / 2 - 0.5 > 1.9
    r = traj(lambda s, z: [z[1], -z[1] / (1 + z[0] ** 2) - z[0] / (1 + z[0] ** 2) ** 2], [0, 4], 1000)
    print("  B3 counterexample: x(1000), v(1000) =", r.y[:, -1])
    assert r.y[1].min() > 1.9 and r.y[0, -1] > 1900
    # B2：有限時間の発散時刻
    F2 = lambda s, z: [-z[0] + z[0] ** 2 * z[1], -z[1]]
    for z0 in ((3.0, 1.0), (1.0, 5.0), (-2.0, -1.5)):
        w = z0[0] * z0[1]
        ts = 0.5 * math.log(w / (w - 2))
        ev_ = lambda s, z: abs(z[0]) - 1e7
        ev_.terminal = True
        r = solve_ivp(F2, (0, ts + 1), z0, method="DOP853", rtol=1e-11, atol=1e-12, events=ev_)
        assert abs(r.t[-1] - ts) < 1e-5, (r.t[-1], ts)
    for z0 in ((3.9, 0.5), (-5.0, 7.0), (0.3, 6.5)):
        r = solve_ivp(F2, (0, 60), z0, method="DOP853", rtol=1e-11, atol=1e-13)
        assert np.abs(r.y[:, -1]).max() < 1e-6
    # B4
    zero(lie(x**2 - y**2, (x**3 + x * y**2, -y**3 + x**2 * y), (x, y)) - 2 * (x**4 + y**4))
    zero(lie(x**2 + y**2, (-x**3 + x * y**2, -y**3 - x**2 * y), (x, y)) + 2 * (x**4 + y**4))


def ans_c():
    # C1：(4) の球に入ること（n=2、外乱つき）
    A = np.array([[-1.0, 3.0], [0.0, -2.0]])
    P = solve_continuous_lyapunov(A.T, -np.eye(2))
    lo, hi = np.linalg.eigvalsh(P)
    ell, dl = 0.5 / (2 * hi), 0.7
    R = math.sqrt(hi / lo) * 2 * dl * hi / (1 - 2 * ell * hi)
    f = lambda s, z: A @ z + ell * np.array([z[1], z[0]]) + dl * np.array([math.cos(z[0]), math.sin(z[0])])
    r = solve_ivp(f, (0, 100), [20, -30], rtol=1e-9, atol=1e-10, dense_output=True)
    assert np.linalg.norm(r.sol(np.linspace(60, 100, 500)), axis=0).max() <= R
    # C2 の座標
    X, Y = sp.cos(th), sp.sin(th)
    zero(X.diff(th) * v + Y * v)
    zero(Y.diff(th) * v - X * v)
    # C3
    a, b, c, d, e = sp.symbols("a b c d e", positive=True)
    X, Y = sp.symbols("X Y", positive=True)
    xs, ys = d / e, (a * e - b * d) / (c * e)
    F = (X * (a - b * X - c * Y), Y * (-d + e * X))
    zero(F[0].subs({X: xs, Y: ys}))
    zero(F[1].subs({X: xs}))
    V = e * (X - xs - xs * sp.log(X / xs)) + c * (Y - ys - ys * sp.log(Y / ys))
    zero(lie(V, F, (X, Y)) + b * e * (X - xs) ** 2)
    # C2：どの初期値でも (k pi,0) へ（E>=2 から出た解も含む）
    for z0 in ((0.3, 3.0), (-2.0, 5.0), (3.0, -4.0), (1.0, 0.5)):
        z = traj(lambda s_, w: [w[1], -math.sin(w[0]) - 0.3 * w[1]], z0, 200).y[:, -1]
        assert abs(z[1]) < 1e-6 and abs(z[0] / math.pi - round(z[0] / math.pi)) < 1e-6
    # C3：a=3、b=c=d=e=1 で (1,2) へ
    for z0 in ((0.1, 0.1), (5.0, 0.2), (0.5, 6.0)):
        z = traj(lambda s_, w: [w[0] * (3 - w[0] - w[1]), w[1] * (-1 + w[0])], z0, 100).y[:, -1]
        assert np.abs(z - [1, 2]).max() < 1e-6


def action(b, yend, T, N, bend=0.0):
    """終点 yend までの作用の極小値。bend は、初期の曲線を終点と直交する向きに曲げる大きさ。"""
    h = T / N
    yend = np.array(yend, float)

    def fun(z):
        p = np.vstack([[0, 0], z.reshape(-1, 2), yend])
        m = (p[1:] + p[:-1]) / 2
        B, J = b(m)
        r = (p[1:] - p[:-1]) / h - B
        JT = np.einsum("kij,ki->kj", J, r)
        D = np.zeros_like(p)
        D[1:] += r - h / 2 * JT
        D[:-1] += -r - h / 2 * JT
        return 0.5 * h * (r**2).sum(), D[1:-1].ravel()

    s = np.linspace(0, T, N + 1)[1:-1]
    e = np.exp(s - T)
    z0 = (np.outer(e, yend) + bend * np.outer(e * (1 - e), [-yend[1], yend[0]])).ravel()
    return minimize(fun, z0, jac=True, method="L-BFGS-B",
                    options=dict(maxiter=20000, maxfun=40000, ftol=1e-15, gtol=1e-9, maxcor=50)).fun


def action3(b, yend, T, N):
    return [action(b, yend, T, N, k) for k in (0.0, 1.0, -1.0)]


def b_rot(m, c=2.0):
    X, Y = m.T
    R = 1 + X * X + Y * Y
    return np.c_[-X * R - c * Y, -Y * R + c * X], np.array(
        [[-R - 2 * X * X, -2 * X * Y - c], [-2 * X * Y + c, -R - 2 * Y * Y]]).transpose(2, 0, 1)


def b_d1(m):
    X, Y = m.T
    o = np.ones_like(X)
    return np.c_[-X + 2 * Y * Y, -Y - X * Y], np.array([[-o, 4 * Y], [-Y, -1 - X]]).transpose(2, 0, 1)


def exp3():
    # (3) 線形の場合の恒等式
    A = np.array([[-1.0, 3.0], [0.5, -4.0]])
    S = solve_continuous_lyapunov(A, -np.eye(2))
    Si = np.linalg.inv(S)
    assert np.allclose(0.5 * (A.T @ Si + Si @ A), -0.5 * Si @ Si)
    # 正解の分かる系：U=r^2/2+r^4/4、(1,0) で V=2U=1.5
    v1, v2 = min(action3(b_rot, (1, 0), 8, 200)), min(action3(b_rot, (1, 0), 8, 400))
    print("  known case:", v1, v2)
    assert abs(v2 / 1.5 - 1) < 1e-3 and abs(v2 - 1.5) < abs(v1 - 1.5) / 3
    # (2) の平方完成：|p+gradU-l|^2=|p-gradU-l|^2+4 gradU.p-4 gradU.l（最後の項は 0）
    p1, p2, u1, u2, l1, l2 = sp.symbols("p1 p2 u1 u2 l1 l2", real=True)
    zero((p1 + u1 - l1) ** 2 + (p2 + u2 - l2) ** 2 - (p1 - u1 - l1) ** 2 - (p2 - u2 - l2) ** 2
         - 4 * (u1 * p1 + u2 * p2) + 4 * (u1 * l1 + u2 * l2))
    # (4) V>=W=x^2/2+y^2：1/2|p-b|^2-gradW.p の最小値は x^2/2
    b1, b2 = -x + 2 * y**2, -y - x * y
    zero(b1 * x + b2 * 2 * y + x**2 + 2 * y**2)
    zero(((p1 - b1) ** 2 + (p2 - b2) ** 2) / 2 - x * p1 - 2 * y * p2
         - ((p1 - b1 - x) ** 2 + (p2 - b2 - 2 * y) ** 2) / 2 - x**2 / 2)
    table = {(1, 0): 1.000, (-1, 0): 1.000, (0, 1): 1.158, (1, 1): 1.618, (-1, 1): 2.411, (-2, 1): 5.547, (2, 0): 3.626}
    for p, val in table.items():
        r3 = [action3(b_d1, p, T, N) for T, N in ((8, 200), (8, 400), (12, 300))]
        q = [min(w) for w in r3]
        print("  V", p, [round(w, 5) for w in q], "straight:", [round(w[0], 5) for w in r3])
        assert max(q) / min(q) - 1 < 1e-4 and abs(q[0] - val) < 6e-4
        assert q[0] >= p[0] ** 2 / 2 + p[1] ** 2
        for w in r3:
            assert abs(w[1] - w[2]) < 1e-4
            if p == (2, 0):  # まっすぐな初期の曲線は x 軸を離れられない
                assert abs(w[0] - 4) < 1e-3
            else:
                assert max(w) / min(w) - 1 < 1e-4
    # x 軸を横切る所での折れ（数値で見ただけ）
    q = [min(action3(b_d1, (2, a), 8, 200)) for a in (-0.05, -0.02, 0.0, 0.02, 0.05)]
    print("  V(2,y), y=-0.05,-0.02,0,0.02,0.05:", [round(w, 4) for w in q])
    assert abs(q[0] - 3.552) < 6e-4 and abs(q[4] - 3.552) < 6e-4
    assert abs((q[2] - q[1]) / 0.02 - 1.5) < 0.05 and abs((q[3] - q[2]) / 0.02 + 1.5) < 0.05
    f = lambda s, z: [-z[0] + 2 * z[1] ** 2, -z[1] - z[0] * z[1]]
    r = traj(f, [-1, 1], 2)
    vals = [min(action3(b_d1, r.sol(s), 8, 200)) for s in (0, 0.25, 0.5, 1.0, 2.0)]
    print("  along the flow from (-1,1):", vals)
    assert (np.diff(vals) < 0).all()
    for w, val in zip(vals, (2.411, 1.195, 0.604, 0.214, 0.039)):
        assert abs(w - val) < 1.1e-3, (w, val)


def figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": ["Yu Gothic", "Noto Sans CJK JP", "sans-serif"], "mathtext.fontset": "cm",
                         "font.size": 10, "pdf.fonttype": 42})
    blue, org, red = "#1F4E79", "#B35C00", "#A12A2A"
    fig, ax = plt.subplots(1, 2, figsize=(7.6, 3.0), constrained_layout=True)
    a = np.linspace(-math.pi, 3 * math.pi, 801)
    for sg in (1, -1):
        ax[0].plot(a, sg * 2 * np.abs(np.cos(a / 2)), color="0.45", lw=0.9, ls="--")
    h = 0.05
    P1, P2 = rk4([2.5, 0], h, 1600), rk4([0, 3], h, 1600)
    ax[0].plot(P1[0], P1[1], color=blue, lw=1.3)
    ax[0].plot(P2[0], P2[1], color=org, lw=1.3)
    ax[0].plot([2.5, 0], [0, 3], "o", ms=4, color="k", mfc="w")
    ax[0].plot([0, 2 * math.pi], [0, 0], "o", ms=4, color="k")
    ax[0].set_xticks([-math.pi, 0, math.pi, 2 * math.pi, 3 * math.pi], ["$-\\pi$", "$0$", "$\\pi$", "$2\\pi$", "$3\\pi$"])
    ax[0].set(xlabel="角度 $\\theta$", ylabel="角速度 $v$", xlim=(-math.pi, 3 * math.pi), ylim=(-2.4, 3.3))
    s = h * np.arange(1601)
    ax[1].semilogy(s, energy(P1), color=blue, lw=1.4)
    ax[1].semilogy(s, energy(P2), color=org, lw=1.4)
    e = energy(euler([0.1, 0], 0.3, 266))
    ax[1].semilogy(0.3 * np.arange(267), e, color=red, lw=1.4, ls=":")
    ax[1].semilogy(s, 6e-1 * np.exp(-G * s), color="0.55", lw=1.0, ls="--")
    ax[1].text(43, 2.2e-2, "オイラー法 $h=0.3$", color=red, fontsize=9)
    ax[1].text(8, 1.0e-4, "傾き $-\\gamma$", color="0.35", fontsize=9)
    ax[1].annotate("", xy=(33.0, 6e-1 * math.exp(-G * 33)), xytext=(21, 1.6e-4), arrowprops=dict(arrowstyle="-", color="0.55", lw=0.7))
    ax[1].set(xlabel="時刻 $t$", ylabel="エネルギー $E$", xlim=(0, 80), ylim=(1e-7, 10))
    for q in ax:
        q.spines[["top", "right"]].set_visible(False)
        q.grid(alpha=0.25, lw=0.5)
    out = pathlib.Path(__file__).resolve().parent.parent / "figs" / "ch07_pendulum.pdf"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, metadata={"CreationDate": None})
    print("wrote figs/ch07_pendulum.pdf")


if __name__ == "__main__":
    print("python", platform.python_version(), "numpy", np.__version__, "scipy", scipy.__version__, "sympy", sp.__version__)
    for fn in (sec_def, sec_direct, sec_lin, sec_lasalle, sec_pend, exp1, exp2, sec_grad, sec_noise, ans_ab, ans_c, exp3):
        fn()
        print("ok", fn.__name__)
    if len(sys.argv) > 1 and sys.argv[1] == "figure":
        figure()
