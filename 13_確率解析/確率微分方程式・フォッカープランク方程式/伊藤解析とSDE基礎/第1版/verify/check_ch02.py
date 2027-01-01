"""第2章の本文・解答の数値、有限の模型での恒等式と反例を確かめる（乱数を使わない）。

不一致なら AssertionError で非0終了する。
"""
import itertools
import math
import platform

import numpy as np
import scipy
from scipy import integrate
from scipy.special import erf

GH_X, GH_W = np.polynomial.hermite_e.hermegauss(80)
GH_W = GH_W / GH_W.sum()


def normal_mean(f, var):
    return float(np.sum(GH_W * f(math.sqrt(var) * GH_X)))


def close(a, b, tol=1e-10):
    assert abs(a - b) <= tol * max(1.0, abs(b)), (a, b)


def binary_tree():
    """歩幅 ±sqrt(dt) のランダムウォーク（全経路の列挙）で、単純過程の等長性を厳密に確かめる。"""
    n, dt = 8, 0.25
    paths = np.array(list(itertools.product([-1.0, 1.0], repeat=n))) * math.sqrt(dt)
    w = np.concatenate([np.zeros((len(paths), 1)), np.cumsum(paths, axis=1)], axis=1)
    xi = np.sin(1.3 * w[:, :-1]) + np.sign(w[:, :-1]) + 0.5  # 適合した有界な係数
    inc = np.diff(w, axis=1)
    cum = np.cumsum(xi * inc, axis=1)
    close(cum[:, -1].mean(), 0.0)
    close((cum[:, -1] ** 2).mean(), (xi**2).mean(axis=0).sum() * dt)
    # 条件付きの等長性：時刻 3 までの枝ごと
    k = 3
    q = np.cumsum(xi**2, axis=1) * dt
    for head in range(2**k):
        sel = slice(head * 2 ** (n - k), (head + 1) * 2 ** (n - k))
        d = cum[sel, -1] - cum[sel, k - 1]
        close(d.mean(), 0.0)
        close((d**2).mean(), (q[sel, -1] - q[sel, k - 1]).mean())
    # M^2 - <M> はマルチンゲール（平均が 0 のままであること）
    close(np.abs(((cum**2) - q).mean(axis=0)).max(), 0.0)
    # 反例：先の増分を見る係数では平均が 0 でない
    bad = np.sign(inc)
    assert abs((bad * inc).sum(axis=1).mean() - n * math.sqrt(dt)) < 1e-12
    print("binary tree: isometry ok")


def examples():
    # cex:02-peek
    close(integrate.quad(lambda z: abs(z) * math.exp(-z * z / 2) / math.sqrt(2 * math.pi), -12, 12)[0],
          math.sqrt(2 / math.pi), 1e-8)
    # A1: W1 + sgn(W1)*(W3-W1)
    x, y = np.meshgrid(GH_X, math.sqrt(2) * GH_X, indexing="ij")
    w = np.outer(GH_W, GH_W)
    for theta in (0.3, 1.0):
        close(float(np.sum(w * np.cos(theta * (x + np.sign(x) * y)))), math.exp(-1.5 * theta**2), 1e-6)
    # A2
    var = integrate.quad(lambda s: (2 - s) ** 2, 0, 2)[0]
    cov = integrate.quad(lambda s: 2 - s, 0, 2)[0]
    close(var, 8 / 3)
    close(cov, 2.0)
    close(var - 2 * cov + 2, 2 / 3)
    close(integrate.quad(lambda s: (1 - s) ** 2, 0, 2)[0], 2 / 3)
    close(integrate.quad(lambda s: s * s, 0, 1)[0], 1 / 3)
    # A3, B1
    for t in (0.5, 1.0, 2.0):
        close(integrate.quad(lambda s: normal_mean(lambda u: np.exp(2 * u), s), 0, t)[0],
              (math.exp(2 * t) - 1) / 2, 1e-8)
        close(integrate.quad(lambda s: normal_mean(lambda u: u**3, s), 0, t)[0], 0.0, 1e-8)
        close(integrate.quad(lambda s: normal_mean(lambda u: u**2, s), 0, t)[0], t * t / 2, 1e-8)
        close(integrate.quad(lambda s: normal_mean(np.exp, s), 0, t)[0], 2 * (math.exp(t / 2) - 1), 1e-8)
        # reidai 02-1, 02-2
        close(normal_mean(lambda u: (u**2 - t) ** 2 / 4, t), t * t / 2, 1e-8)
        close(integrate.quad(lambda s: normal_mean(lambda u: u**4, s), 0, t)[0], t**3, 1e-8)
        n = 40
        err = sum(integrate.quad(lambda s, a=i * t / n: s - a, i * t / n, (i + 1) * t / n)[0] for i in range(n))
        close(err, t * t / (2 * n))
    # B3
    for c, h, T in ((0.5, 0.2, 1.0), (1.0, 0.05, 3.0)):
        g = lambda s: 1.0 if s > c else 0.0
        gh = lambda s: min(max((s - c) / h, 0.0), 1.0)
        v = integrate.quad(lambda s: (gh(s) - g(s)) ** 2, 0, T, points=[c, c + h])[0]
        close(v, h / 3, 1e-9)
    print("examples ok")


def right_endpoint_control():
    """右端の値を使う和の2次モーメント 3T^2/2(1+1/n) を、n=1,2,3 の求積で確かめる。"""
    x, w = np.polynomial.hermite_e.hermegauss(12)
    w = w / w.sum()
    for n in (1, 2, 3):
        T, dt = 1.0, 1.0 / n
        lhs = 0.0
        rhs = 0.0
        for idx in itertools.product(range(12), repeat=n):
            d = x[list(idx)] * math.sqrt(dt)
            p = np.prod(w[list(idx)])
            path = np.cumsum(d)
            lhs += p * np.dot(path, d) ** 2
            rhs += p * np.sum(path**2) * dt
        close(lhs, 1.5 * T * T * (1 + 1 / n), 1e-9)
        close(rhs, 0.5 * T * T * (1 + 1 / n), 1e-9)
    print("right endpoint control ok")


def new_examples():
    """例題の数値：2段の賭け、平均による近似の誤差、符号の違う確率、ドリフトのある積分子。"""
    # reidai 02-0: I = W1 + 2 1{W1>0} (W2-W1)。W1=x で条件を付けて E I^2 = 3, E[W1 I] = 1
    phi = lambda x: math.exp(-x * x / 2) / math.sqrt(2 * math.pi)
    second = lambda x: (x * x + 4.0 * (x > 0)) * phi(x)
    close(integrate.quad(second, -12, 0)[0] + integrate.quad(second, 0, 12)[0], 3.0, 1e-8)
    close(integrate.quad(lambda x: x * x * phi(x), -12, 12)[0], 1.0, 1e-8)
    # reidai 02-5
    def int_min(a, b, c):  # int_a^b min(u, c) du（共分散 u∧c の積分。折れ点で分ける）
        m = min(max(c, a), b)
        return integrate.quad(lambda u: u, a, m)[0] + c * (b - m)

    def mse(t, h):  # E(W^{[h]}_t - W_t)^2 を、共分散 s∧u の重積分だけから計算する
        lo = max(t - h, 0.0)
        cuts = [lo, t]
        double = integrate.quad(lambda s: int_min(lo, t, s), *cuts)[0]
        return double / h**2 - 2 / h * int_min(lo, t, t) + t

    for T, h in ((1.0, 0.3), (2.0, 0.5)):
        for t in (h, 0.5 * (h + T), T):
            close(mse(t, h), h / 3, 1e-9)
        for t in (0.1 * h, 0.5 * h, 0.9 * h):
            close(mse(t, h), t**3 / (3 * h * h) - t * t / h + t, 1e-9)
        total = integrate.quad(lambda t: mse(t, h), 0, T, points=[h])[0]
        close(total, h * (T - h) / 3 + h * h / 4, 1e-8)
    # 2次元正規の符号の違う確率 arccos(rho)/pi
    from scipy.stats import multivariate_normal

    for rho in (0.2, 0.7, 0.95):
        p_pp = multivariate_normal(mean=[0, 0], cov=[[1, rho], [rho, 1]]).cdf([0, 0])
        close(2 * (0.5 - p_pp), math.acos(rho) / math.pi, 1e-5)
    # reidai 02-6: Var = t^2/2 + t^3/3
    for t in (0.5, 2.0):
        # 交差項 E[(W_t^2-t) W_s]=0：W_t = W_s + (W_t-W_s) として2重の求積
        for s in (0.2 * t, 0.7 * t, t):
            x, y = np.meshgrid(math.sqrt(s) * GH_X, math.sqrt(t - s) * GH_X, indexing="ij")
            close(float(np.sum(np.outer(GH_W, GH_W) * ((x + y) ** 2 - t) * x)), 0.0, 1e-9)
        v = integrate.dblquad(lambda v, u: min(u, v), 0, t, 0, t, epsabs=1e-12)[0]
        close(v, t**3 / 3, 1e-6)
    print("new examples ok")


def inverse_bessel():
    """E[1/|e1+W_t|] = erf(1/sqrt(2t)) を動径の積分で確かめる。"""
    for t in (0.25, 0.5, 1.0, 2.0, 4.0, 8.0):
        def dens(r):  # |e1 + sqrt(t) Z| の密度
            return r / math.sqrt(2 * math.pi * t) * (math.exp(-(r - 1) ** 2 / (2 * t)) - math.exp(-(r + 1) ** 2 / (2 * t)))

        v = integrate.quad(lambda r: dens(r) / r, 1e-12, 1 + 40 * math.sqrt(t), limit=200)[0]
        close(v, float(erf(1 / math.sqrt(2 * t))), 1e-7)
    print("erf formula ok")


def ou_and_exit():
    # C3 の共分散
    for s, t in ((0.3, 0.3), (0.5, 1.7), (2.0, 3.0)):
        v = math.exp(-s - t) * integrate.quad(lambda u: math.exp(2 * u), 0, min(s, t))[0]
        close(v, (math.exp(-abs(t - s)) - math.exp(-(t + s))) / 2)
    # B2(3) の a=1: E tau=1, E tau^2=5/3 （E exp(-l tau)=1/cosh sqrt(2l) の展開）、E int_0^tau W^2 = 1/6
    l = 1e-3
    f = 1 / math.cosh(math.sqrt(2 * l))
    close(f, 1 - l + (5 / 3) * l * l / 2, 1e-8)
    lhs = 5 / 3 - 2 + 1
    # u(x)=(1-x^4)/6 は u''/2=-x^2, u(±1)=0 の解
    u = lambda x: (1 - x**4) / 6
    h = 1e-4
    for x0 in (-0.5, 0.0, 0.7):
        close((u(x0 + h) - 2 * u(x0) + u(x0 - h)) / h**2 / 2, -x0 * x0, 1e-6)
    close(lhs, 4 * u(0.0))
    print("OU covariance and exit identity ok")


def remaining_examples():
    """本文の例・反例・演習のうち、上の関数にない値。"""
    w2 = np.outer(GH_W, GH_W)
    x, y = np.meshgrid(GH_X, GH_X, indexing="ij")
    # ex:02-sign: I_2 = W_1 + sgn(W_1)(W_2-W_1), E I_2^2 = 2, E I_2 = 0
    i2 = x + np.sign(x) * y
    close(float(np.sum(w2 * i2)), 0.0)
    close(float(np.sum(w2 * i2**2)), 2.0)
    # cex:02-anticipate: E(W_T^2)^2 = 3T^2, E int W_T^2 = T^2, E W_T^2 = T
    for T in (0.5, 2.0):
        close(normal_mean(lambda u: u**4, T), 3 * T * T)
        close(T * normal_mean(lambda u: u**2, T), T * T)
    # reidai 02-4: int_0^T P(W_s>0) ds = T/2
    T = 1.7
    p_pos = lambda s: integrate.quad(lambda u: math.exp(-u * u / (2 * s)) / math.sqrt(2 * math.pi * s),
                                     0, 40 * math.sqrt(s), points=[math.sqrt(s)])[0]
    close(integrate.quad(p_pos, 0, T)[0], T / 2, 1e-8)
    # 有限の模型（全経路の列挙）
    n, dt = 9, 0.2
    d = np.array(list(itertools.product([-1.0, 1.0], repeat=n))) * math.sqrt(dt)
    w = np.concatenate([np.zeros((len(d), 1)), np.cumsum(d, axis=1)], axis=1)
    h = (w[:, :-1] > 0).astype(float)
    i_t = np.sum(h * d, axis=1)
    close((w[:, -1] * i_t).mean(), (i_t**2).mean())  # E[W_T I_T] = E[I_T^2] = E int H ds
    close((i_t**2).mean(), h.mean(axis=0).sum() * dt)
    # cex:02-dense(2)：W_T の F_{t_i}-可測な最良近似は W_{t_i}、2乗誤差は T-t_i（連続では積分が T^2/2）
    for i in range(n):
        block = w[:, -1].reshape(2**i, -1)
        best = block.mean(axis=1, keepdims=True)
        close(np.abs(best[:, 0] - w[:: 2 ** (n - i), i]).max(), 0.0)
        close(((block - best) ** 2).mean(), (n - i) * dt)
    close(integrate.quad(lambda t: T - t, 0, T)[0], T * T / 2)
    # reidai 02-3：独立な2つの歩み。E[int H dW int K dB] = rho E int HK ds
    n, dt, rho = 4, 0.3, 0.6
    steps = np.array(list(itertools.product([-1.0, 1.0], repeat=2 * n))) * math.sqrt(dt)
    d1, d2 = steps[:, :n], steps[:, n:]
    w1 = np.concatenate([np.zeros((len(steps), 1)), np.cumsum(d1, axis=1)], axis=1)[:, :-1]
    w22 = np.concatenate([np.zeros((len(steps), 1)), np.cumsum(d2, axis=1)], axis=1)[:, :-1]
    h, k = np.cos(w1) + w22, 1.0 + w1 * w22 + w22  # 時刻 t_{i-1} までの2つの歩みの関数
    db = rho * d1 + math.sqrt(1 - rho**2) * d2
    lhs = (np.sum(h * d1, axis=1) * np.sum(k * db, axis=1)).mean()
    rhs = rho * (h * k).mean(axis=0).sum() * dt
    assert abs(rhs) > 0.1
    close(lhs, rhs)
    # enshu B4：s<1/4 で E exp(2 W_s^2) = (1-4s)^{-1/2}、s>=1/4 では発散する
    trunc = lambda s, r: integrate.quad(lambda z: math.exp((2 * s - 0.5) * z * z) / math.sqrt(2 * math.pi), -r, r, limit=400)[0]
    for s in (0.05, 0.15, 0.22):
        close(trunc(s, 60.0), (1 - 4 * s) ** -0.5, 1e-8)
    close(trunc(0.25, 60.0) / trunc(0.25, 30.0), 2.0, 1e-8)  # 境目では打ち切りの幅に比例して増える
    # enshu C2：時間変更した過程の分散は u
    for u in (0.5, 2.0, 5.0):
        close(integrate.quad(lambda s: 1 / (1 - s), 0, 1 - math.exp(-u))[0], u, 1e-8)
        close(integrate.quad(lambda s: 1 / (2 - s), 1, 2 - math.exp(-u))[0], u, 1e-8)
    # def:02-loc の下の例：A_t = -log(1-t) が n に達する時刻
    for m in (1, 3):
        close(integrate.quad(lambda s: 1 / (1 - s), 0, 1 - math.exp(-m))[0], m, 1e-8)
    # thm:02-char の反例：int_eps^1 ds/s = log(1/eps)
    for eps in (0.5, 0.01):
        close(integrate.quad(lambda s: 1 / s, eps, 1)[0], math.log(1 / eps), 1e-8)
    print("remaining examples ok")


def exit_and_truncation():
    """enshu D1：到達確率 1/(1+a) と、1-eps で打ち切ったときの q、m。"""
    from scipy.special import ndtr

    # (1) 格子 1/10 の対称ランダムウォークが 1 より先に -a に届く確率（連立1次方程式）。格子上では 1/(1+a) に等しい
    for a in (0.5, 1.0, 3.0):
        k = 10
        lo, hi = -round(a * k), k
        m = hi - lo - 1
        mat = np.eye(m) - 0.5 * np.eye(m, k=1) - 0.5 * np.eye(m, k=-1)
        rhs = np.zeros(m)
        rhs[0] = 0.5
        close(np.linalg.solve(mat, rhs)[-lo - 1], 1 / (1 + a), 1e-9)
    # (3) 届く時刻の分布 2(1-Phi(1/sqrt u)) のラプラス変換が exp(-sqrt(2l))（PR3 命題11.16(b)）になること
    for l in (0.3, 1.0, 2.5):
        lap = integrate.quad(lambda u: l * math.exp(-l * u) * 2 * ndtr(-1 / math.sqrt(u)), 0, 60 / l, limit=400)[0]
        close(lap, math.exp(-math.sqrt(2 * l)), 1e-7)
    # 1 で吸収されるブラウン運動の時刻 L での密度 phi_L(y)-phi_L(2-y)（y<1）
    for eps, q_ref in ((0.1, None), (1e-2, None), (1e-4, None), (1e-8, 0.18)):
        big_l = math.log(1 / eps)
        sd = math.sqrt(big_l)
        dens = lambda y: (math.exp(-y * y / (2 * big_l)) - math.exp(-((2 - y) ** 2) / (2 * big_l))) / math.sqrt(2 * math.pi * big_l)
        q = 2 * ndtr(1 / sd) - 1
        close(integrate.quad(dens, -40 * sd, 1, points=[-sd, 0.0], limit=400)[0], q, 1e-8)
        mean_left = integrate.quad(lambda y: y * dens(y), -40 * sd, 1, points=[-sd, 0.0], limit=400)[0]
        close(mean_left, -(1 - q), 1e-7)  # 届いた道の寄与 1-q と打ち消し合う
        if q_ref:
            assert abs(q - q_ref) < 0.005
            assert abs(q / math.sqrt(2 / (math.pi * big_l)) - 1) < 0.02
        print(f"  eps={eps:g}: q={q:.4f}, m={mean_left / q:.3f}")
    print("exit probability and truncation ok")


if __name__ == "__main__":
    print("python", platform.python_version(), "numpy", np.__version__, "scipy", scipy.__version__)
    binary_tree()
    examples()
    right_endpoint_control()
    new_examples()
    inverse_bessel()
    ou_and_exit()
    remaining_examples()
    exit_and_truncation()
    print("all checks passed")
