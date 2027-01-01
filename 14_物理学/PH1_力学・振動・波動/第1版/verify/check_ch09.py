"""第9章の本文と演習の数値・式の検算。乱数は使わない。

使い方: python verify/check_ch09.py   （1つでも合わなければ AssertionError で非0終了）
本文と解答に書いた値を右辺に直接書き、独立に計算した値と比べる。
"""
import math

import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp
from scipy.linalg import eigh, expm, solve_continuous_lyapunov
from scipy.optimize import brentq, minimize_scalar

PI = math.pi


def near(x, y, rel=0.0, tol=0.0, name=""):
    assert abs(x - y) <= rel * abs(y) + tol, (name, x, y)


def chain(N, k=1.0):
    return k * (2 * np.eye(N) - np.eye(N, k=1) - np.eye(N, k=-1))


def free(N):
    K = chain(N)
    K[0, 0] = K[-1, -1] = 1.0
    return K


# ---------- 9.1 つながった振り子 ----------
def pendula():
    g, l, m, k = 9.8, 1.0, 1.0, 0.5
    w1, w2 = math.sqrt(g / l), math.sqrt(g / l + 2 * k / m)
    near(w1, 3.13, tol=5e-3); near(w2, 3.29, tol=5e-3)
    T = PI / (w2 - w1)
    near(T, 20.16, tol=5e-3); near(T * (w1 + w2) / 2 / (2 * PI), 10, tol=0.5)
    near((w2 - w1) / 2, 0.07792, tol=1e-4); near((w1 + w2) / 2, 3.20842, tol=1e-4)
    # 運動方程式を直接に解いて、うなりの式と比べる
    s = solve_ivp(lambda t, y: [y[2], y[3], -g * y[0] + k * (y[1] - y[0]), -g * y[1] - k * (y[1] - y[0])],
                  (0, 25), [1, 0, 0, 0], rtol=1e-10, atol=1e-12, dense_output=True)
    for t in (3.0, 11.0, T, 24.0):
        near(s.sol(t)[0], math.cos((w2 - w1) * t / 2) * math.cos((w1 + w2) * t / 2), tol=1e-7)
        near(s.sol(t)[1], math.sin((w2 - w1) * t / 2) * math.sin((w1 + w2) * t / 2), tol=1e-7)
    # 揺れが移る向き: 1往復ごとの仕事は、k x1 の部分がいつも正、-k x2 の部分はほぼ 0
    P = 2 * PI / ((w1 + w2) / 2)
    for i in range(int(T // P)):
        t = i * P + np.arange(4000) * P / 4000
        x1, x2 = (np.cos(w1 * t) + np.cos(w2 * t)) / 2, (np.cos(w1 * t) - np.cos(w2 * t)) / 2
        v2 = (w2 * np.sin(w2 * t) - w1 * np.sin(w1 * t)) / 2
        W1, W2 = k * np.mean(x1 * v2) * P, -k * np.mean(x2 * v2) * P
        assert W1 > 0.1 and abs(W2) < 1e-2 * W1


# ---------- 9.2 同時対角化、二重振り子、反例 ----------
def diagonalise():
    th = sp.symbols("theta1 theta2")
    l, m, g = sp.symbols("l m g", positive=True)
    R1 = sp.Matrix([l * sp.sin(th[0]), -l * sp.cos(th[0])])
    R2 = R1 + sp.Matrix([l * sp.sin(th[1]), -l * sp.cos(th[1])])
    V = m * g * (R1[1] + R2[1])
    at0 = {th[0]: 0, th[1]: 0}
    M = sp.Matrix(2, 2, lambda a, b: sum(m * R.diff(th[a]).dot(R.diff(th[b])) for R in (R1, R2))).subs(at0)
    K = sp.hessian(V, th).subs(at0)
    assert M == m * l**2 * sp.Matrix([[2, 1], [1, 1]]) and K == m * g * l * sp.Matrix([[2, 0], [0, 1]])
    lam, Phi = eigh(np.diag([2.0, 1.0]), np.array([[2.0, 1], [1, 1]]))
    near(lam[0], 2 - math.sqrt(2), tol=1e-12); near(lam[1], 2 + math.sqrt(2), tol=1e-12)
    near(math.sqrt(lam[0]), 0.765, tol=5e-4); near(math.sqrt(lam[1]), 1.848, tol=5e-4)
    near(Phi[1, 0] / Phi[0, 0], math.sqrt(2), tol=1e-12); near(Phi[1, 1] / Phi[0, 1], -math.sqrt(2), tol=1e-12)
    near(math.sqrt(0.5), 0.707, tol=5e-4)
    # 下のおもりを 2m にすると、K も変わり、高いほうの角振動数は上がる
    lam = eigh(np.diag([3.0, 2]), np.array([[3.0, 2], [2, 2]]), eigvals_only=True)
    near(math.sqrt(lam[1]), 2.334, tol=5e-4); assert math.sqrt(lam[1]) > 2.334 - 5e-4 > 1.848
    # 反例: 固有値が +-i
    for M_, K_ in ((np.diag([1.0, -1]), np.array([[0.0, 1], [1, 0]])), (np.eye(2), np.array([[0.0, -1], [1, 0]]))):
        ev = np.linalg.eigvals(np.linalg.solve(M_, K_))
        assert np.allclose(np.sort(ev.imag), [-1, 1]) and np.allclose(ev.real, 0)
    # 慣性法則: 符号の個数は質量によらない
    K_ = np.array([[1.0, 2, 0], [2, 1, 0], [0, 0, 0]])
    lam = eigh(K_, np.array([[3.0, 1, 0], [1, 2, 0.5], [0, 0.5, 1]]), eigvals_only=True)
    assert (lam > 1e-9).sum() == 1 and (lam < -1e-9).sum() == 1


# ---------- 9.4 二酸化炭素、零モード ----------
def rigidity(P, bonds):
    N, d = P.shape
    B = np.zeros((len(bonds), N * d))
    for r, (i, j) in enumerate(bonds):
        e = (P[i] - P[j]) / np.linalg.norm(P[i] - P[j])
        B[r, d * i:d * i + d], B[r, d * j:d * j + d] = e, -e
    return N * d - np.linalg.matrix_rank(B, tol=1e-9)


def zero_modes():
    u, c = 1.66e-27, 2.998e10
    near(1333 * c / 1e12, 40.0, tol=0.05); near(2349 * c / 1e12, 70.4, tol=0.05)
    near(1285.40 * c / 1e12, 38.5, tol=0.05); near(1388.15 * c / 1e12, 41.6, tol=0.05); near(2283 * c / 1e12, 68.4, tol=0.05)
    # 炭素13の対称伸縮（推定値と、見える2本）、曲げ（炭素12、13）
    near(1334 * c / 1e12, 40.0, tol=0.05); near(1266.03 * c / 1e12, 38.0, tol=0.05); near(1369.90 * c / 1e12, 41.1, tol=0.05)
    near(667 * c / 1e12, 20.0, tol=0.05); near(649 * c / 1e12, 19.5, tol=0.05); near(2 * 16 / 12, 2.7, tol=0.05)
    inv = 1 / (16 * u) + 2 / (12 * u)
    near(inv, 1.38e26, tol=5e23)
    near((2 * PI * 70.4e12) ** 2 / inv, 1.4e3, tol=50)
    b = 70.4 / math.sqrt(1 + 32 / 12)
    near(b, 36.8, tol=0.05); near(1 - b / 40.0, 0.08, tol=5e-3)
    f = math.sqrt((1 / 16 + 2 / 13) / (1 / 16 + 2 / 12))
    near(f, 0.972, tol=5e-4); near(70.4 * f, 68.4, tol=0.05)
    K = np.array([[1.0, -1, 0], [-1, 2, -1], [0, -1, 1]])
    lam = eigh(K, np.diag([16.0, 12, 16]), eigvals_only=True)
    assert np.allclose(lam, [0, 1 / 16, 1 / 16 + 2 / 12])
    sq = np.array([[0.0, 0], [1, 0], [1, 1], [0, 1]])
    ring = [(0, 1), (1, 2), (2, 3), (3, 0)]
    assert rigidity(sq, ring) == 4 and rigidity(sq, ring + [(0, 2)]) == 3
    # 図の右: 1点でつながる2つの塊
    P = np.array([[0, 0], [1.5, .2], [1.1, 1.5], [-.3, 1.4], [3, .3], [3.4, 1.6], [2.1, 2]])
    q = [[0, 1, 2, 3], [1, 4, 5, 6]]
    bonds = [(a, b) for S in q for i, a in enumerate(S) for b in S[i + 1:]]
    assert len(bonds) == 12 and rigidity(P, bonds) == 4 and 14 - 12 < 3
    # 反例: 平衡でない点での2階微分（垂直な向き）
    x, y, k, l0, R = sp.symbols("x y k l0 R", positive=True)
    V = k * (sp.sqrt(x**2 + y**2) - l0) ** 2 / 2
    assert sp.simplify(V.diff(y, 2).subs(y, 0).subs(x, R) - k * (1 - l0 / R)) == 0


# ---------- 9.5, 9.6 鎖と連続極限 ----------
def chains():
    lam = np.linalg.eigvalsh(chain(3))
    near(lam[0], 0.59, tol=5e-3)
    lam = eigh(chain(3), np.diag([1.0, 2, 1]), eigvals_only=True)
    near(lam[0], (3 - math.sqrt(5)) / 2, tol=1e-12); near(lam[0], 0.38, tol=5e-3); near(lam[1], 2, tol=1e-12)
    assert np.allclose(np.linalg.eigvalsh(chain(2)), [1, 3])
    N = 20
    ratio = lambda r: 2 * (N + 1) * math.sin(r * PI / (2 * (N + 1))) / (r * PI)
    near(1 - ratio(1), 9e-4, tol=5e-5); near(1 - ratio(5), 0.023, tol=5e-4); near(1 - ratio(20), 0.33, tol=5e-3)
    near(2 / PI, 0.64, tol=5e-3)
    # 反例: r=N だけの初めの形では、時刻 pi a/c での差が 0 にならない（L=c=1）
    N = 20000; a = 1 / (N + 1); wN = 2 / a * math.sin(N * PI / (2 * (N + 1)))
    gap = np.max(np.abs((math.cos(wN * PI * a) - math.cos(N * PI * PI * a)) * np.sin(np.arange(1, N + 1) * N * PI / (N + 1))))
    near(gap, 1 - math.cos(PI**2), tol=1e-3); near(gap, 1.9, tol=0.05)
    near(2.0e11 * 1e-3 * 1e-4, 2e4, rel=1e-12); near(2e4 / 9.8 / 1e3, 2, tol=0.05)
    # 定理の誤差評価 (1), (2) を、行列の計算と比べる（L=rho=kappa=1）
    A = np.array([1.0, -0.5, 0.3])
    for N in (5, 20, 80):
        a = 1 / (N + 1)
        lam, Phi = np.linalg.eigh(chain(N, 1 / a) / a)
        for r in range(1, N + 1):
            d = r * PI - math.sqrt(lam[r - 1])
            assert -1e-9 <= d <= r * PI * (r * PI * a) ** 2 / 24 + 1e-9
        x = a * np.arange(1, N + 1)
        S = np.sin(np.outer(x, PI * np.arange(1, 4)))
        for t in (0.7, 5.0):
            u = Phi @ (np.cos(np.sqrt(lam) * t) * (Phi.T @ (S @ A)))
            w = S @ (A * np.cos(PI * np.arange(1, 4) * t))
            assert np.max(np.abs(u - w)) <= a**2 * t / 24 * np.sum(np.abs(A) * (PI * np.arange(1, 4)) ** 3) + 1e-10
    near(math.sqrt(2.0e11 / 7.9e3), 5.0e3, tol=50)
    # 図の右: 0.7pi と -1.3pi が質点の位置で一致する
    j = np.arange(11)
    assert np.allclose(np.sin(0.7 * PI * j), np.sin(-1.3 * PI * j))
    near(0.7 * PI, 2.1991, tol=1e-4); near(1.3 * PI, 4.0841, tol=1e-4)


# ---------- 9.7 レイリー商 ----------
def rayleigh():
    near(math.sqrt(1 / (1 + 0.1 / 3)), 0.9837, tol=6e-5)
    y = brentq(lambda y: y * math.tan(y) - 0.1, 0.01, 1.5)   # 連続なばね: y tan y = m_s/m、omega = y sqrt(k/m_s)
    exact = y / math.sqrt(0.1)
    near(y, 0.3111, tol=5e-5); assert all((n + 1) * (2 * n + 1) / (6 * n**2) > 1 / 3 for n in range(1, 200))
    near(exact, 0.9836, tol=6e-5); near(math.sqrt(1 / (1 + 0.1 / 3)) / exact - 1, 1e-4, tol=5e-5)
    # 鎖で近似した値でも確かめる
    N = 400
    K = chain(N, N); K[-1, -1] = N
    M = np.eye(N) * 0.1 / N; M[-1, -1] += 1
    near(math.sqrt(eigh(K, M, eigvals_only=True, subset_by_index=[0, 0])[0]), exact, tol=1e-4)
    near(math.sqrt(3) / (PI / 2) - 1, 0.10, tol=5e-3)
    rng = [np.array([math.sin(3 * i + 5 * s) for i in range(6)]) for s in range(40)]
    lam = np.linalg.eigvalsh(chain(6))
    assert all(lam[0] - 1e-12 <= v @ chain(6) @ v / (v @ v) <= lam[-1] + 1e-12 for v in rng)
    # 最小最大原理 (2): phi_1 に M の内積で直交する w を足したときの誤差
    M, K = np.diag([1.0, 2, 1.5, 0.7, 1, 3]), chain(6)
    lam, Phi = eigh(K, M)
    for v in rng:
        w = 0.1 * (v - Phi[:, 0] * (Phi[:, 0] @ M @ v)); u = Phi[:, 0] + w
        e = u @ K @ u / (u @ M @ u) - lam[0]
        assert -1e-12 <= e <= (lam[-1] - lam[0]) * (w @ M @ w) + 1e-12
    # 系: K を変えずに質量を足せば、どの固有値も増えない。ばねを足せば、減らない
    for v in rng:
        M2, K2 = M + np.diag(v**2) + np.outer(v, v), K + np.outer(v, v)
        assert np.all(eigh(K, M2, eigvals_only=True) <= lam + 1e-10) and np.all(eigh(K2, M, eigvals_only=True) >= lam - 1e-10)


# ---------- 9.8 減衰、非対称 ----------
def damped_nonsym():
    K = chain(2)

    def quad(g):
        A = np.block([[np.zeros((2, 2)), np.eye(2)], [-K, -np.diag([g, 0.0])]])
        w, V = np.linalg.eig(A)
        return w, V[:2]
    w, V = quad(1.0)
    i = [j for j in range(4) if w[j].imag > 0]
    i.sort(key=lambda j: w[j].imag)
    for z, v in ((w[i[0]], -0.29 + 1.03j), (w[i[1]], -0.21 + 1.60j)):
        near(z.real, v.real, tol=5e-3); near(z.imag, v.imag, tol=5e-3)
    s, g = sp.symbols("s gamma")
    assert sp.expand((s**2 * sp.eye(2) + s * sp.diag(g, 0) + sp.Matrix([[2, -1], [-1, 2]])).det() - (s**4 + g * s**3 + 4 * s**2 + 2 * g * s + 3)) == 0
    near(math.degrees(np.angle(V[1, i[0]] / V[0, i[0]])), 31, tol=0.5)
    near(-max(quad(4.0)[0].real), 0.06, tol=5e-3)
    # 比例減衰では、減衰比が本文の式になる
    N, al, be = 4, 0.1, 0.05
    A = np.block([[np.zeros((N, N)), np.eye(N)], [-chain(N), -al * np.eye(N) - be * chain(N)]])
    om = np.sqrt(np.linalg.eigvalsh(chain(N)))
    assert np.allclose(np.sort(-np.linalg.eigvals(A).real), np.sort(np.repeat((al / om + be * om) / 2 * om, 2)))
    A = np.array([[-1.0, 10], [0, -2]])
    r = minimize_scalar(lambda t: -np.linalg.norm(expm(t * A) @ [0, 1]), bounds=(0.1, 3), method="bounded")
    near(-r.fun, 2.5, tol=0.05)
    near(10 * (math.exp(-math.log(2)) - math.exp(-2 * math.log(2))), 10 / 4, tol=1e-12)
    B = lambda c: max(np.linalg.eigvalsh(np.array([[-1, c / 2], [c / 2, -2]])))
    assert B(2 * math.sqrt(2) - 1e-6) < 0 < B(2 * math.sqrt(2) + 1e-6)
    near(math.degrees(math.atan(1 / 10)), 6, tol=0.5)


# ---------- 演習 ----------
def exercises():
    # A1
    w1, w2 = 10.0, math.sqrt(120)
    near(math.sqrt((20 + 4) / 0.2), w2, tol=1e-12); near(w2, 10.95, tol=5e-3)
    near((w2 - w1) / 2, 0.477, tol=5e-4); near((w1 + w2) / 2, 10.48, tol=5e-3)
    T = PI / (w2 - w1)
    near(T, 3.3, tol=0.05); near(T * (w1 + w2) / (4 * PI), 5.5, tol=0.05)
    # A2
    lam = lambda K: int((np.abs(np.linalg.eigvalsh(K)) < 1e-9).sum())
    assert lam(free(3)) == 1 and lam(chain(3)) == 0
    tri = np.array([[0.0, 0, 0], [1, 0, 0], [0.3, 0.8, 0]])
    lin = np.array([[0.0, 0, 0], [1, 0, 0], [2, 0, 0]])
    assert rigidity(tri, [(0, 1), (1, 2), (2, 0)]) == 6 and rigidity(lin, [(0, 1), (1, 2)]) == 7
    # A3
    M, K = np.diag([1.0, 4]), np.array([[5.0, -4], [-4, 8]])
    l, Phi = eigh(K, M)
    assert np.allclose(l, [1, 6])
    E = 0.5 * (Phi.T @ M @ [1.0, 0]) ** 2
    assert np.allclose(E, [1 / 10, 4 / 10]) and math.isclose(E.sum(), 0.5)
    # A4 (a)
    near(math.sqrt((2 + math.sqrt(2)) / (2 - math.sqrt(2))), 1 + math.sqrt(2), tol=1e-12)
    # B1
    be, a1, a2 = 0.5, 9.8 + 0.5, 9.8 / 0.9 + 0.5
    near(4 * be**2 / ((a1 - a2) ** 2 + 4 * be**2), 0.46, tol=5e-3)
    th = math.atan2(2 * be, a1 - a2) / 2
    K = np.array([[a1, -be], [-be, a2]])
    va, vb = np.array([math.cos(th), -math.sin(th)]), np.array([math.sin(th), math.cos(th)])
    assert np.allclose(K @ va, (va @ K @ va) * va) and np.allclose(K @ vb, (vb @ K @ vb) * vb)
    near(math.sin(2 * th) ** 2, 0.457, tol=1e-3)
    l2 = 9.8 / (9.8 + 1 / 3)
    near(l2, 0.967, tol=5e-4); near(100 * (1 - l2), 3.3, tol=0.05)
    # B2
    m = 9.3e-26
    a = (m / 7.9e3) ** (1 / 3); k = 2.0e11 * a; w0 = math.sqrt(k / m)
    near(a, 2.3e-10, tol=5e-12); near(k, 46, tol=1); near(1.4e3 / k, 30, tol=1.5); near(w0, 2.2e13, tol=5e11)
    near(w0 * a, 5.0e3, tol=50); near(w0 / PI, 7e12, tol=5e11); near(w0 * a / 5e6, 1.0e-3, tol=5e-5)
    q = 2 * PI * 5e6 / (w0 * a)
    near(q * a, 1.4e-6, tol=5e-8); near((q * a) ** 2 / 24, 8.4e-14, tol=5e-16)
    near(math.sqrt(4.1e-21 / k), 9.4e-12, tol=2e-13); near(math.sqrt(4.1e-21 / k) / a, 0.04, tol=5e-3)
    # B3
    tet = np.array([[0.0, 0, 0], [1, 0, 0], [0.4, 0.9, 0], [0.3, 0.2, 0.8]])
    assert rigidity(tet, [(i, j) for i in range(4) for j in range(i)]) == 6 and 3 * 150 - 6 == 444
    near(2 * 444 / 150, 5.9, tol=0.05)
    # B4: 長い有限の鎖で、端を 2.2 w0 で動かした周期解を解く
    n = 60
    b = np.zeros(n); b[0] = 1
    X = np.linalg.solve(chain(n) - 2.2**2 * np.eye(n), b)
    s = 2 * math.acosh(1.1)
    near(s, 0.887, tol=5e-4); near(math.exp(-10 * s), 1.4e-4, tol=5e-6); near(X[9], math.exp(-10 * s), rel=1e-9)
    w = 1.3; qa = 2 * math.asin(w / 2); t = np.arange(4000) * 2 * PI / w / 4000
    near(np.mean((np.cos(w * t) - np.cos(qa - w * t)) * -w * np.sin(w * t)), w * math.sin(qa) / 2, tol=1e-9)
    f = -math.exp(-s)   # 2.2 w0 では u_1 = f u_0。端の仕事率の平均は 0
    t = np.arange(4000) * 2 * PI / 2.2 / 4000
    near(np.mean((1 - f) * np.cos(2.2 * t) * -2.2 * np.sin(2.2 * t)), 0, tol=1e-12)
    # B5
    mu = 0.05
    M, K = np.diag([1, mu]), np.array([[1 + mu, -mu], [-mu, mu]])
    l = eigh(K, M, eigvals_only=True)
    near(l[0], 0.80, tol=1e-9); near(l[1], 1.25, tol=1e-9)
    near(math.sqrt(l[0]), 0.89, tol=5e-3); near(math.sqrt(l[1]), 1.12, tol=5e-3)
    X = np.linalg.solve(K - M, [1.0, 0]); near(X[0], 0, tol=1e-12); near(X[1], -20, tol=1e-9)
    # C1
    for N in (2, 3, 7):
        l, V = np.linalg.eigh(free(N))
        assert np.allclose(l, 4 * np.sin(np.arange(N) * PI / (2 * N)) ** 2)
        for r in range(N):
            f = np.cos((np.arange(1, N + 1) - 0.5) * r * PI / N)
            assert np.allclose(free(N) @ f, l[r] * f)
    assert np.allclose(np.linalg.eigvalsh(free(3)), [0, 1, 3])
    # C2
    M = np.diag([1.0, 2, 1.5, 0.7, 1]); K = chain(5); K[0, 1] = K[1, 0] = -0.4
    b = np.array([1.0, 0, -1, 0.5, 0.2])
    l0 = eigh(K, M, eigvals_only=True)
    Y = np.linalg.svd(b[None])[2][1:].T
    ly = eigh(Y.T @ K @ Y, Y.T @ M @ Y, eigvals_only=True)
    for sg in (0.3, 10.0, 1e5):
        l = eigh(K + sg * np.outer(b, b), M, eigvals_only=True)
        assert np.all(l0[:-1] <= l[:-1] + 1e-9) and np.all(l[:-1] <= ly + 1e-7) and np.all(ly <= l0[1:] + 1e-9)
        near(l.sum(), l0.sum() + sg * b @ np.linalg.solve(M, b), rel=1e-9)
    assert np.allclose(l[:-1], ly, atol=1e-3)
    near(l[-1] / (1e5 * b @ np.linalg.solve(M, b)), 1, tol=1e-3)
    # C3
    def spec(j, g):
        C = np.zeros((5, 5)); C[j, j] = g
        return np.linalg.eigvals(np.block([[np.zeros((5, 5)), np.eye(5)], [-chain(5), -C]]))
    for g in (0.5, 5.0):
        s = spec(2, g); keep = np.sort(s[np.abs(s.real) < 1e-9].imag)
        assert np.allclose(keep, [-math.sqrt(3), -1, 1, math.sqrt(3)]) and max(spec(0, g).real) < -1e-4
    l, V = np.linalg.eigh(chain(5)); e = 1e-4; s = spec(0, e)
    for r in range(5):
        z = s[np.argmin(np.abs(s - 1j * math.sqrt(l[r])))]
        near(z, 1j * math.sqrt(l[r]) - e / 2 * V[0, r] ** 2, tol=1e-7)
    # D1
    N, c = 8, 3.0
    A = -np.eye(N) + c * np.eye(N, k=-1)
    t = N - 1
    near(expm(t * A)[-1, 0], (c * t) ** (N - 1) * math.exp(-t) / math.factorial(N - 1), rel=1e-8)
    near((c * t) ** (N - 1) * math.exp(-t) / math.factorial(N - 1), c ** (N - 1) / math.sqrt(2 * PI * (N - 1)), rel=0.02)
    near(c ** -(N - 1), 4.6e-4, tol=5e-6)
    for f, sign in ((0.9, -1), (1.1, 1)):
        B = A.copy(); B[0, -1] = f * c ** -(N - 1)
        assert sign * max(np.linalg.eigvals(B).real) > 0
    for N in (2, 4, 8):   # (d) z_1 だけに雑音（D=1）があるときの z_N の分散
        for c in (3.0, 1.0):
            Q = np.zeros((N, N)); Q[0, 0] = 2
            V = solve_continuous_lyapunov(-np.eye(N) + c * np.eye(N, k=-1), -Q)[-1, -1]
            near(V, c ** (2 * N - 2) * math.comb(2 * N - 2, N - 1) / 4 ** (N - 1), rel=1e-9)
            near(V, c ** (2 * N - 2) / math.sqrt(PI * (N - 1)), rel=0.13)
    # D2
    near(50 / (50 - 4 - 1), 1.11, tol=5e-3); near(2 * 50 / 45, 2.222, tol=5e-4)
    assert np.all(np.linalg.inv(chain(4)) > 0)
    J = np.array([[0.0, -1], [1, 0]])
    for w in (0.0, 2.0):
        A = -np.eye(2) + w * J
        assert np.allclose(A @ np.eye(2) + np.eye(2) @ A.T, -2 * np.eye(2))


if __name__ == "__main__":
    for f in (pendula, diagonalise, zero_modes, chains, rayleigh, damped_nonsym, exercises):
        f()
        print(f"{f.__name__}: OK")
    print("check_ch09: OK")
