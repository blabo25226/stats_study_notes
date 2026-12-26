"""第4章の数値・恒等式・反例の検算。不一致なら例外で非0終了。乱数は使わない（反例の無作為性はない）。

数値実験の合否の基準（実行の前に固定）：
  (1) マーカス・山辺の例を RK4 で t=2π まで解き、h=π/50, π/100, π/200 の終点誤差の
      両対数の傾きが 4±0.2 なら合格。
  (2) e^A を (I+hA)^(1/h) で近似し、h=0.02, 0.01, 0.005 の誤差の傾きが 1±0.2 なら合格。

`python check_ch04.py figure` で図4.3（figs/ch04_norm.pdf）を作り直す。
"""
import math
import pathlib
import sys

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import expm

E = math.e
I2 = np.eye(2)


def close(a, b, tol=1e-8):
    a, b = np.asarray(a), np.asarray(b)
    assert np.allclose(a, b, atol=tol, rtol=tol), (a, b)


def norm(M):
    return np.linalg.norm(M, 2)


def mu2(A):
    return np.linalg.eigvalsh((A + A.conj().T) / 2)[-1]


def alpha(A):
    return max(np.linalg.eigvals(A).real)


def phi(A_of_t, t1, n=2, t0=0.0):
    f = lambda t, y: (A_of_t(t) @ y.reshape(n, n)).ravel()
    sol = solve_ivp(f, (t0, t1), np.eye(n).ravel(), rtol=1e-11, atol=1e-13)
    return sol.y[:, -1].reshape(n, n)


# 4.1 過渡増幅の例
A = np.array([[-1.0, 10.0], [0.0, -2.0]])
for t in [0.1, math.log(2), 1.3, 4.0]:
    close(expm(t * A), [[math.exp(-t), 10 * (math.exp(-t) - math.exp(-2 * t))], [0, math.exp(-2 * t)]])
close(expm(math.log(2) * A) @ [0, 1], [2.5, 0.25])
close(mu2(A), (-3 + math.sqrt(101)) / 2)
close(alpha(A), -1)
ts = np.linspace(0, 6, 60001)
vals = np.array([norm(expm(t * A)) for t in ts[::20]])
i = int(vals.argmax())
assert abs(vals[i] - 2.56) < 0.005 and abs(ts[::20][i] - 0.66) < 0.005, (vals[i], ts[::20][i])
assert 9.9 < norm(expm(8 * A)) / math.exp(-8) < 10.1
V = np.array([[1.0, -10.0], [0.0, 1.0]])
assert 101.9 < np.linalg.cond(V) < 102.1
assert norm(expm(math.log(2) * A)) >= 2.5

# 4.2 反例
P = np.array([[0.0, 1], [0, 0]])
Q = P.T
close(expm(P) @ expm(Q), [[2, 1], [1, 1]])
close(expm(P + Q), [[math.cosh(1), math.sinh(1)], [math.sinh(1), math.cosh(1)]])
assert abs(math.cosh(1) - 1.543) < 5e-4 and abs(math.sinh(1) - 1.175) < 5e-4
a = np.diag([0, 2j * math.pi])
b = np.array([[0, 1], [0, 2j * math.pi]])
assert not np.allclose(a @ b, b @ a)
for M in (a, b, a + b):
    close(expm(M), I2)

# 4.2 連続でない A：x=ct^2 が解
for c in [1.0, -3.0]:
    for t in [-1.0, -0.2, 0.3, 2.0]:
        close(2 * c * t, 2 / t * c * t * t)

# 4.3 exp∫A が解でない例
Ft = lambda t: np.array([[1.0, 0], [2 * t, 0]])
close(phi(Ft, 1.0), [[E, 0], [2, 1]], 1e-7)
M = np.array([[1.0, 0], [1, 0]])
close(expm(M), [[E, 0], [E - 1, 1]])
close(Ft(0.3) @ Ft(1.7), Ft(0.3))
close(np.linalg.det(phi(Ft, 1.0)), E, 1e-7)

# 4.4 例題：定数外力
Ae = np.array([[-1.0, 0], [1, -2]])
x_star = -np.linalg.solve(Ae, [1, 0])
close(x_star, [1, 0.5])
x1 = x_star - expm(Ae) @ x_star
close(x1, [1 - 1 / E, 0.5 - 1 / E + 0.5 / E**2])
close(x1.round(4), [0.6321, 0.1998])
# 拡大した系
B = np.array([[0.3, 1.0], [-0.5, 0.2]])
bb = np.array([1.0, -2.0])
Cm = np.array([[1.0, 2.0]])
t = 0.8
ints = sum((t / 2) * w * expm((t / 2) * (x + 1) * B) for x, w in zip(*np.polynomial.legendre.leggauss(30)))
M1 = np.zeros((3, 3)); M1[:2, :2] = B; M1[:2, 2] = bb
close(expm(t * M1)[:2, 2], ints @ bb)
M2 = np.zeros((3, 3)); M2[:2, :2] = B; M2[2, :2] = Cm
close(expm(t * M2)[2, :2], (Cm @ ints)[0])

# 4.5 リウヴィル
Lt = lambda s: np.array([[math.sin(s), s], [1 / (1 + s * s), 1.0]])
for t1 in [0.5, 2.0, 4.0]:
    close(np.linalg.det(phi(Lt, t1)) / math.exp(1 - math.cos(t1) + t1), 1.0, 1e-7)

# 4.6 三角形からの評価（決定的な行列の列で確認）
for k in range(1, 60):
    n = 2 + k % 4
    idx = np.arange(n * n, dtype=float).reshape(n, n)
    T = np.triu(np.sin(k * idx + 1) * 3 + 1j * np.cos(2 * k + idx), 1)
    D = np.diag(np.sin(np.arange(n) * k + 0.5) - 1.5 + 1j * np.arange(n))
    for t1 in [0.1, 1.0, 5.0]:
        lhs = norm(expm(t1 * (D + T)))
        rhs = math.exp(t1 * alpha(D)) * sum((t1 * norm(T)) ** j / math.factorial(j) for j in range(n))
        assert lhs <= rhs * (1 + 1e-9)
# ジョルダン細胞
J = np.array([[-1.0, 1], [0, -1]])
for t1 in [10.0, 100.0]:
    assert norm(expm(t1 * J)) >= t1 * math.exp(-t1)


# マーカス・山辺
def MY(t):
    c, s = math.cos(t), math.sin(t)
    return np.array([[-1 + 1.5 * c * c, 1 - 1.5 * s * c], [-1 - 1.5 * s * c, -1 + 1.5 * s * s]])


def R(t):
    return np.array([[math.cos(t), math.sin(t)], [-math.sin(t), math.cos(t)]])


for t1 in np.linspace(0, 7, 29):
    close(np.trace(MY(t1)), -0.5)
    close(np.linalg.det(MY(t1)), 0.5)
    close(sorted(np.linalg.eigvals(MY(t1)), key=lambda z: z.imag),
          [(-1 - 1j * math.sqrt(7)) / 4, (-1 + 1j * math.sqrt(7)) / 4])
    x = math.exp(t1 / 2) * np.array([-math.cos(t1), math.sin(t1)])
    dx = 0.5 * x + math.exp(t1 / 2) * np.array([math.sin(t1), math.cos(t1)])
    close(dx, MY(t1) @ x)
close(phi(MY, 3.0), R(3.0) @ np.diag([math.exp(1.5), math.exp(-3.0)]), 1e-7)

# 4.7 対数ノルム、非正規
Bn = np.array([[-1.0, 1], [0, -2]])
close(mu2(Bn), (-3 + math.sqrt(2)) / 2)
assert not np.allclose(Bn @ Bn.T, Bn.T @ Bn)
assert all(norm(expm(t1 * Bn)) <= 1 + 1e-12 for t1 in np.linspace(0, 8, 400))
close((norm(expm(1e-6 * A)) - 1) / 1e-6, mu2(A), 1e-4)
# リヤプノフ
Pm = np.array([[0.5, 5 / 3], [5 / 3, 103 / 12]])
close(A.T @ Pm + Pm @ A, -I2)
Sg = np.array([[53 / 6, 5 / 6], [5 / 6, 0.25]])
close(A @ Sg + Sg @ A.T, -I2)


# 数値実験 (1)
def rk4_err(h):
    y = np.array([-1.0, 0.0])
    n = round(2 * math.pi / h)
    t1 = 0.0
    for _ in range(n):
        k1 = MY(t1) @ y
        k2 = MY(t1 + h / 2) @ (y + h / 2 * k1)
        k3 = MY(t1 + h / 2) @ (y + h / 2 * k2)
        k4 = MY(t1 + h) @ (y + h * k3)
        y = y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        t1 += h
    return np.linalg.norm(y - math.exp(math.pi) * np.array([-1.0, 0.0]))


def slope(hs, errs):
    return np.polyfit(np.log(hs), np.log(errs), 1)[0]


hs = [math.pi / 50, math.pi / 100, math.pi / 200]
e1 = [rk4_err(h) for h in hs]
hs2 = [0.02, 0.01, 0.005]
e2 = [norm(np.linalg.matrix_power(I2 + h * A, round(1 / h)) - expm(A)) for h in hs2]
s1, s2 = slope(hs, e1), slope(hs2, e2)
print("RK4 errors", e1, "slope", s1)
print("Euler errors", e2, "slope", s2)
assert abs(s1 - 4) < 0.2 and abs(s2 - 1) < 0.2
close(sorted(np.linalg.eigvals(I2 + 1.5 * A).real), [-2, -0.5])
assert norm(np.linalg.matrix_power(I2 + 1.5 * A, 20)) > 1e5

# 演習
A1 = np.array([[0.0, 1], [-1, -2]])
for t1 in [0.4, 3.0]:
    close(expm(t1 * A1), math.exp(-t1) * np.array([[1 + t1, t1], [-t1, 1 - t1]]))
A3 = np.array([[-2.0, 3], [0, -1]])
close(mu2(A3), (-3 + math.sqrt(10)) / 2)
assert abs(mu2(A3) - 0.081) < 5e-4
B3 = np.array([[-1.0, 2], [-2, -1]])
close(B3 @ B3.T, 5 * I2); close(B3.T @ B3, 5 * I2); close(mu2(B3), -1)
close(norm(expm(0.7 * B3)), math.exp(-0.7))
A4 = np.array([[-1.0, 4], [0, -1]])
C = 1 + 8 / E
assert abs(C - 3.94) < 0.005
assert all(norm(expm(t1 * A4)) <= C * math.exp(-t1 / 2) for t1 in np.linspace(0, 30, 3000))
assert norm(expm(2 * A4)) * E >= 8 / E
# B2
a_t = lambda t: -1 / (1 + t)
close(phi(lambda t: a_t(t) * I2 + np.array([[0, 1], [-1, 0]]), 3.0),
      0.25 * np.array([[math.cos(3), math.sin(3)], [-math.sin(3), math.cos(3)]]), 1e-7)
# B4
k, d, m0, t1 = 2.0, 0.7, 5.0, 1.9
M3 = np.array([[-d, 0, k], [1, 0, 0], [0, 0, 0]])
close((expm(t1 * M3) @ [m0, 0, 1])[1], k / d * t1 + (m0 - k / d) * (1 - math.exp(-d * t1)) / d)
M3[0, 0] = 0
close((expm(t1 * M3) @ [m0, 0, 1])[1], m0 * t1 + k * t1**2 / 2)
assert np.allclose(np.linalg.matrix_power(M3, 3), 0)
# C2
n = 2
Aa = np.array([[0.2, 1.0], [-1.0, -0.6]])
Qa = np.array([[1.0, 0.3], [0.3, 2.0]])
Mv = np.block([[-Aa, Qa], [np.zeros((n, n)), Aa.T]])
F = expm(1.3 * Mv)
Sig = sum(0.65 * w * expm(0.65 * (x + 1) * Aa) @ Qa @ expm(0.65 * (x + 1) * Aa.T)
          for x, w in zip(*np.polynomial.legendre.leggauss(40)))
close(F[2:, 2:].T @ F[:2, 2:], Sig)
# C3
A5 = np.array([[-1.0, 400], [0, -2]])
assert norm(expm(math.log(2) * A5)) >= 100
close(expm(math.log(2) * A5)[0, 1], 100)
# D1
km, kp, dm, dp, t1 = 3.0, 2.0, 1.3, 0.4, 2.7
M4 = np.array([[-dm, 0, 0, km], [kp, -dp, 0, 0], [1, 0, 0, 0], [0, 0, 0, 0]])
m_, p_, J_, _ = expm(t1 * M4) @ [0, 0, 0, 1]
close(m_, km / dm * (1 - math.exp(-dm * t1)))
close(p_, kp * km / dm * ((1 - math.exp(-dp * t1)) / dp - (math.exp(-dm * t1) - math.exp(-dp * t1)) / (dp - dm)))
close(J_, km / dm * (t1 - (1 - math.exp(-dm * t1)) / dm))


# D1(3)：打ち切った状態空間の厳密なモーメント方程式と照合
def mom(t_end, K=60):
    # p[m], u[m]=E[J;M=m], w[m]=E[J^2;M=m]
    up = np.full(K, km); up[-1] = 0
    down = dm * np.arange(K)
    G = np.diag(-(up + down)) + np.diag(up[:-1], -1) + np.diag(down[1:], 1)
    mm = np.arange(K)

    def f(t, y):
        p, u, w = y.reshape(3, K)
        return np.concatenate([G @ p, G @ u + mm * p, G @ w + 2 * mm * u])

    y0 = np.zeros(3 * K); y0[0] = 1
    p, u, w = solve_ivp(f, (0, t_end), y0, rtol=1e-10, atol=1e-13).y[:, -1].reshape(3, K)
    EM, EJ = mm @ p, u.sum()
    return np.array([(mm**2) @ p - EM**2, mm @ u - EM * EJ, w.sum() - EJ**2]), EM, EJ


def vode(t, y):
    vmm, vmj, vjj = y
    em = km / dm * (1 - math.exp(-dm * t))
    return [-2 * dm * vmm + km + dm * em, -dm * vmj + vmm, 2 * vmj]


got, EM, EJ = mom(2.0)
ref = solve_ivp(vode, (0, 2.0), [0, 0, 0], rtol=1e-10, atol=1e-13).y[:, -1]
close(got, ref, 1e-6)

# 4.2節の例：t=1/2 では e^{t(A+B)} と e^{tA}e^{tB} が一致しない
Ac = np.diag([0, 2j * math.pi])
Bc = np.array([[0, 1], [0, 2j * math.pi]])
close(expm(0.5 * (Ac + Bc)), I2)
close(expm(0.5 * Ac) @ expm(0.5 * Bc), [[1, 1j / math.pi], [0, 1]])

# 系（解の成分の形）：固有値 -1（3重）と 2 の上三角行列で、各成分を t^nu e^{lambda t} に回帰する
Tm = np.array([[-1, 2, 0, 1], [0, -1, 3, 0], [0, 0, -1, 1], [0, 0, 0, 0.5]])
ts = np.linspace(0, 2, 60)
basis = np.array([ts**nu * np.exp(lam * ts) for lam in (-1, 0.5) for nu in range(4)]).T
vals = np.array([expm(s * Tm).ravel() for s in ts])
coef = np.linalg.lstsq(basis, vals, rcond=None)[0]
close(basis @ coef, vals, 1e-7)

# マーカス・山辺の例：対称部分の固有値 1/2 の固有ベクトルが u(t)=(cos t, -sin t)
for s in (0.0, 0.7, 2.9):
    c, sn = math.cos(s), math.sin(s)
    Am = np.array([[-1 + 1.5 * c * c, 1 - 1.5 * sn * c], [-1 - 1.5 * sn * c, -1 + 1.5 * sn * sn]])
    close((Am + Am.T) / 2 @ [c, -sn], 0.5 * np.array([c, -sn]))


# D1(3) の計画で使う共分散 Cov(N(s),N(t)) = e^{-dm(t-s)} Var N(s)（N(0)=0）
def cov_nn(s, t, K=60):
    up = np.full(K, km); up[-1] = 0
    down = dm * np.arange(K)
    G = np.diag(-(up + down)) + np.diag(up[:-1], -1) + np.diag(down[1:], 1)
    mm = np.arange(K)
    ps = expm(s * G)[:, 0]
    Pst = expm((t - s) * G)
    return (mm @ Pst) @ (mm * ps) - (mm @ ps) * (mm @ Pst @ ps)


ms = km / dm * (1 - math.exp(-dm * 0.8))
close(cov_nn(0.8, 2.0), math.exp(-dm * 1.2) * ms, 1e-8)

print("ALL OK")

if len(sys.argv) > 1 and sys.argv[1] == "figure":
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = np.linspace(0, 6, 601)
    nv = [norm(expm(s * A)) for s in t]
    fig, ax = plt.subplots(figsize=(5.4, 2.7))
    ax.semilogy(t, nv, color="#A12A2A", lw=2, label=r"$\|e^{tA}\|$")
    ax.semilogy(t, np.exp(-t), color="#1F4E79", ls="--", label=r"$e^{\alpha(A)t}$")
    ax.semilogy(t, np.exp(mu2(A) * t), color="#555555", ls=":", lw=1.8, label=r"$e^{\mu_2(A)t}$")
    ax.set_ylim(2e-3, 30)
    ax.set_xlim(0, 6)
    ax.set_xlabel(r"$t$")
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    out = pathlib.Path(__file__).resolve().parents[1] / "figs" / "ch04_norm.pdf"
    fig.savefig(out, metadata={"CreationDate": None})
    print("saved", out.name)
