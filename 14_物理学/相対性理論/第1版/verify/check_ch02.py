"""第2章の本文と解答の数値・恒等式・有限の反例を確かめる（sympy と numpy）。

固有時は、本文の式を写すだけでなく、dtau/dt の常微分方程式の数値積分、行列による座標変換、
節点を動かす探索でも確かめる。不一致があれば assert で非0終了する。
"""
import numpy as np
import sympy as sp

C = 299792458.0
YEAR = 365.25 * 86400


def close(a, b, tol=1e-9):
    assert abs(a - b) <= tol * max(1.0, abs(b)), (a, b)


def boost(beta, n):
    n = np.array(n, float) / np.linalg.norm(n)
    g = 1 / np.sqrt(1 - beta**2)
    L = np.eye(4)
    L[0, 0] = g
    L[0, 1:] = L[1:, 0] = -g * beta * n
    L[1:, 1:] += (g - 1) * np.outer(n, n)
    return L


def s2(d):
    return -d[0] ** 2 + np.dot(d[1:], d[1:])


def norm(a):
    assert a[0] > np.linalg.norm(a[1:])
    return np.sqrt(-s2(a))


def rk4_tau(speed, t0, t1, n=20000):
    """dtau/dt = sqrt(1 - speed(t)^2)（c=1）を RK4 で積分する。"""
    h = (t1 - t0) / n
    tau = 0.0
    f = lambda t: np.sqrt(1 - speed(t) ** 2)
    for i in range(n):
        t = t0 + i * h
        tau += h / 6 * (f(t) + 4 * f(t + h / 2) + f(t + h))
    return tau


def lorentz_checks():
    # 軸と目盛り（beta=0.6）: S' の単位点を逆変換して S の座標にする
    L = boost(0.6, [1, 0, 0])
    inv = np.linalg.inv(L)
    ct_unit = inv @ np.array([1.0, 0, 0, 0])
    x_unit = inv @ np.array([0.0, 1, 0, 0])
    assert np.allclose(ct_unit[:2], [1.25, 0.75]) and np.allclose(x_unit[:2], [0.75, 1.25])
    close(s2(ct_unit), -1)
    close(s2(x_unit), 1)
    close(np.hypot(*ct_unit[:2]), np.sqrt((1 + 0.36) / (1 - 0.36)))
    close(round(float(np.hypot(*ct_unit[:2])), 2), 1.46)
    # 反例 cex:01-scale: lambda=2 なら s'^2 = 4 s^2
    lam = np.sqrt(1.6 / 0.4)
    close(lam, 2)
    # 演習 A3: 平行線の交点を連立方程式で解く（未知数 ct, x）
    p1 = np.linalg.solve([[1, -0.6], [-0.6, 1]], [5 - 0.6 * 4, 0])
    p2 = np.linalg.solve([[-0.6, 1], [1, -0.6]], [4 - 0.6 * 5, 0])
    assert np.allclose(p1, [4.0625, 2.4375]) and np.allclose(p2, [0.9375, 1.5625])
    e = L @ np.array([5.0, 4, 0, 0])
    assert np.allclose(e[:2], [p1[0] / 1.25, p2[1] / 1.25]) and np.allclose(e[:2], [3.25, 1.25])


def interval_checks():
    d = np.array([3.0, 5, 0, 0])
    assert abs((boost(0.6, [1, 0, 0]) @ d)[0]) < 1e-12
    close((boost(0.6, [1, 0, 0]) @ d)[1], 4)
    close((boost(0.8, [1, 0, 0]) @ d)[0], -5 / 3)
    e = boost(0.6, [1, 0, 0]) @ np.array([5.0, 3, 0, 0])
    assert abs(e[1]) < 1e-12
    close(e[0], 4)
    # 超光速の信号 (cΔt, Δx) = (1, 2)
    for b in (0.51, 0.9, 0.999):
        assert (boost(b, [1, 0, 0]) @ np.array([1.0, 2, 0, 0]))[0] < 0
    assert (boost(0.49, [1, 0, 0]) @ np.array([1.0, 2, 0, 0]))[0] > 0
    # 演習 A1
    e1, e2, e3 = np.array([5.0, 3, 0, 0]), np.array([3.0, 4, 0, 0]), np.array([13.0, 3, 4, 12])
    assert (s2(e1), s2(e2), s2(e3)) == (-16, 7, 0)
    assert np.allclose(boost(0.6, [1, 0, 0]) @ e1, [4, 0, 0, 0])
    assert abs((boost(0.75, [1, 0, 0]) @ e2)[0]) < 1e-12
    close(round(4 / C * 1e9, 1), 13.3)
    # ランダムな順序の検査
    rng = np.random.default_rng(1)
    for _ in range(3000):
        r = rng.normal(size=3)
        n = rng.normal(size=3)
        dt = np.linalg.norm(r) * (1 + rng.random()) * rng.choice([-1, 1])
        d = np.array([dt, *r])
        dd = boost(rng.uniform(-0.999, 0.999), n) @ d
        assert np.sign(dd[0]) == np.sign(dt)
        close(s2(dd), s2(d), 1e-7)


def proper_time_checks():
    # 不変性: 曲がった世界線を座標変換してから数値積分する
    t = np.linspace(0, 10, 200001)
    x = 0.7 * np.sin(t)
    y = 0.3 * t
    ev = np.stack([t, x, y, 0 * t])

    def tau_of(ev):
        d = np.diff(ev, axis=1)
        return np.sqrt(d[0] ** 2 - (d[1:] ** 2).sum(axis=0)).sum()

    tau0 = tau_of(ev)
    for b, n in [(0.6, [1, 0, 0]), (-0.9, [1, 2, 2])]:
        close(tau_of(boost(b, n) @ ev), tau0, 1e-8)
    close(tau0, rk4_tau(lambda s: np.hypot(0.7 * np.cos(s), 0.3), 0, 10), 1e-7)
    close(rk4_tau(lambda s: 0.6, 0, 10), 8)


def triangle_checks():
    a, b = np.array([5.0, 3, 0, 0]), np.array([5.0, -3, 0, 0])
    assert (norm(a), norm(b), norm(a + b)) == (4, 4, 10)
    assert np.sqrt(-s2(np.array([1.0, 0, 0, 0]))) < 2 + 1
    # 空間的な反例（両向き、a0, b0 > 0 は保つ）
    length = lambda v: np.sqrt(s2(v))
    u, w = np.array([1.0, 2, 0, 0]), np.array([1.0, 0, 2, 0])
    assert u[0] > 0 and w[0] > 0 and s2(u) == 3 and s2(w) == 3 and s2(u + w) == 4
    assert length(u + w) < length(u) + length(w)
    u, w = np.array([3.0, 5, 0, 0]), np.array([5.0, 13, 0, 0])
    assert u[0] > 0 and w[0] > 0 and s2(u) == 16 and s2(w) == 144 and s2(u + w) == 260
    assert length(u + w) > length(u) + length(w)
    # 連続性を外した反例：瞬間移動する世界線の式の値は 5 で、sqrt(-s^2)=4 を超える
    close(2.5 + 2.5, 5)
    close(np.sqrt(-s2(np.array([5.0, 3, 0, 0]))), 4)
    # 演習 A1(2)：n_x=0.8 でも beta=0.9375 で E2 は同時になる。図 fig:02-effects の点
    close(boost(0.9375, [0.8, 0.6, 0])[0] @ np.array([3.0, 4, 0, 0]), 0)
    B = boost(0.6, [1, 0, 0])
    close((B @ np.array([1.5, 2.5, 0, 0]))[0], 0)
    close((B @ np.array([1.5, 2.5, 0, 0]))[1], 2)
    close((B @ np.array([2.5, 1.5, 0, 0]))[0], 2)
    # 演習 C1：kappa -> infinity の極限 ct_R -> -beta L
    k, b, L = sp.symbols("k b L", positive=True)
    assert sp.limit(L * (2 - b * (k + 1 / k)) / (k - b), k, sp.oo) == -b * L
    # 1+1 次元の恒等式
    p, q, P, Q = sp.symbols("p q P Q", positive=True)
    gap = sp.expand((p + P) * (q + Q) - (sp.sqrt(p * q) + sp.sqrt(P * Q)) ** 2)
    assert sp.simplify(gap - (sp.sqrt(p * Q) - sp.sqrt(P * q)) ** 2) == 0
    rng = np.random.default_rng(2)
    for _ in range(3000):
        vecs = []
        for _ in range(4):
            r = rng.normal(size=3)
            vecs.append(np.array([np.linalg.norm(r) + rng.random() + 1e-3, *r]))
        assert norm(sum(vecs)) >= sum(norm(v) for v in vecs) - 1e-9
    # 演習 B3
    a, b = np.array([5.0, 3, 0, 0]), np.array([5.0, 0, 4, 0])
    close(norm(a), 4)
    close(norm(b), 3)
    close(norm(a + b) ** 2, 75)
    gw = (a[0] * b[0] - np.dot(a[1:], b[1:])) / 12
    close(gw, 25 / 12)
    close(round(float(np.sqrt(75)), 2), 8.66)
    rest = boost(0.6, [1, 0, 0]) @ b
    close(rest[0], gw * 3)


def maximum_by_search():
    """節点を1つずつ動かして固有時を最大化する。出発点を3通り変える。"""
    n, dt = 12, 1.0 / 12
    rng = np.random.default_rng(3)
    for _ in range(3):
        x = np.zeros(n + 1)
        x[1:-1] = rng.uniform(-0.03, 0.03, n - 1)

        def tau(x):
            v = np.diff(x) / dt
            return -np.inf if np.abs(v).max() >= 1 else np.sqrt(1 - v**2).sum() * dt

        assert np.isfinite(tau(x))
        step = 0.02
        while step > 1e-6:
            moved = False
            for i in range(1, n):
                for s in (step, -step):
                    y = x.copy()
                    y[i] += s
                    if tau(y) > tau(x):
                        x, moved = y, True
            if not moved:
                step /= 2
        assert np.abs(x).max() < 1e-4 and tau(x) <= 1 + 1e-12
        close(tau(x), 1, 1e-6)


def twin_checks():
    O, M, Q = np.array([0.0, 0, 0, 0]), np.array([5.0, 4, 0, 0]), np.array([10.0, 0, 0, 0])
    close(norm(M - O) + norm(Q - M), 6)
    close(norm(Q - O), 10)
    close(5 / 3, 1 / np.sqrt(1 - 0.8**2))
    # 同時の線: S1, S2 の時刻が M と同じで x=0 の事象
    for beta, want in [(0.8, 1.8), (-0.8, 8.2)]:
        L = boost(beta, [1, 0, 0])
        ct = np.linalg.solve([[L[0, 0]]], [(L @ M)[0]])[0]
        close(ct, want)
    close(1.8 + 6.4 + 1.8, 10)
    close(8.2 - 1.8, 6.4)
    # 図の点 (tau, ct, x) と同時の線の切片
    for tau, ct, x in [(1, 5 / 3, 4 / 3), (2, 10 / 3, 8 / 3), (3, 5, 4), (4, 20 / 3, 8 / 3), (5, 25 / 3, 4 / 3), (6, 10, 0)]:
        close(rk4_tau(lambda s: 0.8, 0, ct), tau, 1e-9)
        beta = 0.8 if tau <= 3 else -0.8
        icpt = ct - beta * x
        want = 0.6 * tau if tau <= 3 else 8.2 + 0.6 * (tau - 3)
        close(icpt, want)
    # 折り返さない側の光年
    close(round(C * YEAR / 1e15, 2), 9.46)
    # 最小は 0 に近づく
    for b, want in [(0.99, 1.41), (0.9999, 0.141)]:
        tau = 2 * norm(np.array([5.0, 5 * b, 0, 0]))
        close(float(f"{tau:.3g}"), want)
    # 滑らかな折り返し
    v0, T = 0.8, 10.0
    vals = {}
    for d, want in [(0.5, 6.435), (0.1, 6.087), (0.01, 6.0087)]:
        sp_ = lambda t: v0 * abs(np.tanh((t - T / 2) / d))
        tau = rk4_tau(sp_, 0, T, 40000)
        close(float(f"{tau:.{3 if d > 0.05 else 4}f}"), want)
        assert 0 <= tau - 6 <= v0**2 / 0.6 * d
        vals[d] = tau
    close(v0**2 / 0.6, 16 / 15)
    # 往復と到達距離: 位置を台形則で積分
    t = np.linspace(0, T, 1_000_001)
    v = -v0 * np.tanh((t - T / 2) / 0.1)
    xs = np.concatenate([[0], np.cumsum((v[1:] + v[:-1]) / 2) * (t[1] - t[0])])
    assert abs(xs[-1]) < 1e-9
    close(round(float(xs.max()), 2), 3.94)
    acc = v0 * C / (0.1 * YEAR)
    assert round(float(acc)) == 76 and round(float(acc) / 9.8) == 8
    close(float(f"{YEAR:.4g}"), 3.156e7)
    tau20 = rk4_tau(lambda s: v0 * abs(np.tanh((s - 10) / 0.1)), 0, 20, 80000)
    close(round(float(10 - vals[0.1]), 2), 3.91)
    close(round(float(20 - tau20), 2), 7.91)
    # 加速度に比例する項を足した時計: 追加分は delta によらず 2 beta0 k
    for d in (0.1, 0.001):
        v = -v0 * np.tanh((t - T / 2) / d)
        close(np.abs(np.diff(v)).sum(), 2 * v0, 1e-9)


def limit_checks():
    b = sp.symbols("b", positive=True)
    assert sp.series(1 - sp.sqrt(1 - b**2), b, 0, 4).removeO() == b**2 / 2
    assert sp.simplify((1 - sp.sqrt(1 - b**2)) - b**2 / (1 + sp.sqrt(1 - b**2))).equals(0)
    beta = sp.Rational(80) / sp.Integer(299792458)
    diff = sp.N(86400 * (1 - sp.sqrt(1 - beta**2)), 30)
    close(round(float(diff) * 1e9, 1), 3.1)
    close(float(f"{float(diff) / 86400:.3g}"), 3.56e-14)


def exercise_checks():
    # A2
    legs = [(3 / 0.6, 0.6), (1.0, 0.0), (3 / 0.8, 0.8)]
    close(sum(d for d, _ in legs), 9.75)
    close(sum(rk4_tau(lambda s, v=v: v, 0, d) for d, v in legs), 7.25)
    # B1: 光の線と世界線の交点を受信時刻として、beta=0.8, T=10
    b, T = 0.8, 10.0

    def reception(te):
        t = te / (1 - b)
        if t <= T / 2:
            return t * np.sqrt(1 - b * b)
        t = (te + b * T) / (1 + b)
        return (T / 2 + (t - T / 2)) * np.sqrt(1 - b * b)

    close(reception(1.0), 3)
    close(reception(10.0), 6)
    close(reception(0.5), 1.5)
    close(reception(4.0) - reception(3.0), 1 / 3)
    # B2
    c, U, u, t = 2.998e8, 465.0, 250.0, 40 * 3600.0
    for sign, want in [(1, -236), (-1, 136)]:
        V = U + sign * u
        exact = float(sp.N(t * (sp.sqrt(1 - (sp.Float(V) / c) ** 2) - sp.sqrt(1 - (sp.Float(U) / c) ** 2)), 30))
        assert round(exact * 1e9) == want, exact
    assert (715**2 - 465**2, 215**2 - 465**2) == (295000, -170000)
    # C1: 返信の事象を行列で求める
    for kappa, beta, L in [(2.0, 0.9, 1.0), (1.5, 0.95, 2.0), (0.9, 0.5, 1.0), (1.0, 0.3, 1.0), (3.0, 0.2, 1.0)]:
        B = boost(beta, [1, 0, 0])[:2, :2]
        P = B @ np.array([L / kappa, L])
        # x' = xP - kappa (ct' - ctP) と x' = -beta ct' の交点
        ct_r, x_r = np.linalg.solve([[kappa, 1.0], [beta, 1.0]], [P[1] + kappa * P[0], 0.0])
        assert ct_r > P[0]
        S = np.linalg.solve(B, [ct_r, x_r])
        assert abs(S[1]) < 1e-9
        close(S[0], L * (2 - beta * (kappa + 1 / kappa)) / (kappa - beta))
        if kappa <= 1:
            assert S[0] > 0
        else:
            assert (S[0] < 0) == (beta > 2 * kappa / (kappa**2 + 1))
    close((2 - 0.9 * 2.5) / (2 - 0.9), -5 / 22)


if __name__ == "__main__":
    for f in (lorentz_checks, interval_checks, proper_time_checks, triangle_checks,
              maximum_by_search, twin_checks, limit_checks, exercise_checks):
        f()
        print("ok", f.__name__)
    print("PASS")
