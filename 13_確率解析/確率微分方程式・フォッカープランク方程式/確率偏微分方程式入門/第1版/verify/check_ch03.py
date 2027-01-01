"""第3章の式の独立検算（決定論的な計算。乱数は使わない）。

本文の閉じた式を、別の計算法（数値積分、差分法、ガウス・エルミート求積、
有限和の直接計算）で求めた値と比べる。1つでも外れると非0で終了する。
式の誤りを見つけるための検査で、証明の代わりではない。

使い方: python check_ch03.py
"""
import sys

import numpy as np
from scipy.integrate import dblquad, quad
from scipy.linalg import solve_banded

results = []


def check(name, got, want, tol):
    err = abs(got - want)
    ok = bool(err <= tol * max(1.0, abs(want)))
    results.append(ok)
    print(f"{'PASS' if ok else 'FAIL'} {name}: got {got:.10g} want {want:.10g} err {err:.2e}")


def check_true(name, cond):
    results.append(bool(cond))
    print(f"{'PASS' if cond else 'FAIL'} {name}")


K = np.arange(1, 200001, dtype=float)


def z_second_moment(t):
    """E||Z(t)||^2 の級数。打ち切り以降は 1/(2k^2) の和の近似を足す。"""
    n = K[-1]
    return np.sum(-np.expm1(-2 * K**2 * t) / (2 * K**2)) + 1.0 / (2 * (n + 0.5))


# (1) 定理3.23: 級数と、HSノルムの2乗の時間積分（r = u^2 と置換して数値積分）
for t in (0.05, 0.5, 2.0):
    def integrand(u):
        r = u * u
        k = np.arange(1, int(7.0 / max(u, 2e-4)) + 2, dtype=float)
        return 2 * u * np.sum(np.exp(-2 * k**2 * r))

    # u -> 0 の極限は sqrt(pi/8)*2。打ち切り 2e-4 未満の区間はその値で置き換える
    val = quad(integrand, 2e-4, np.sqrt(t), limit=200)[0] + 2e-4 * 2 * np.sqrt(np.pi / 8)
    series = z_second_moment(t)
    check(f"E||Z({t})||^2 series vs time integral", series, val, 2e-4)
    check_true(f"bounds sqrt(pi t/2)-t <= E||Z({t})||^2 <= sqrt(pi t/2)",
               np.sqrt(np.pi * t / 2) - t <= series <= np.sqrt(np.pi * t / 2))
check("E||Z(t)||^2 as t->infinity", z_second_moment(50.0), np.pi**2 / 12, 1e-8)

# (2) 命題3.24: H^{-s} ノルム。d=1 の固有値で、各モードの分散を数値積分する
s_exp, t = 0.75, 0.4
modes = np.arange(1, 13)
got = sum(k ** (-2 * s_exp) * quad(lambda r: np.exp(-2 * k**2 * r), 0, t)[0] for k in modes)
want = np.sum(modes ** (-2.0 * s_exp) * -np.expm1(-2.0 * modes**2 * t) / (2.0 * modes**2))
check("H^{-s} second moment (12 modes)", got, want, 1e-10)

# (3) 命題3.25: E[Z(t)|F_s]=S(t-s)Z(s)。残差と Z(s) の直交をモードごとに確かめる
s, t = 0.3, 0.9
for k in (1, 2, 5):
    cov_ts = quad(lambda r: np.exp(-k**2 * (t - r)) * np.exp(-k**2 * (s - r)), 0, s)[0]
    var_s = quad(lambda r: np.exp(-2 * k**2 * (s - r)), 0, s)[0]
    check(f"Cov(z_{k}(t)-e^-.. z_{k}(s), z_{k}(s)) = 0",
          cov_ts - np.exp(-k**2 * (t - s)) * var_s, 0.0, 1e-12)

# (4) 例題3.1: <Q1,1> = pi^3/12。-w''=1 を差分法で解く
n = 2000
h = np.pi / n
ab = np.zeros((3, n - 1))
ab[0, 1:], ab[1, :], ab[2, :-1] = -1 / h**2, 2 / h**2, -1 / h**2
w = solve_banded((1, 1), ab, np.ones(n - 1))
check("<Q1,1> by finite differences", h * w.sum(), np.pi**3 / 12, 1e-5)

# (5) 演習3.1: <Qu,v> = 1/2 を Q = (-d^2/dx^2)^{-1} の差分解で
x = h * np.arange(1, n)
e1 = np.sqrt(2 / np.pi) * np.sin(x)
e2 = np.sqrt(2 / np.pi) * np.sin(2 * x)
Qu = solve_banded((1, 1), ab, e1 + 2 * e2)
check("<Qu,v> in exercise A1", h * np.dot(Qu, e1 - e2), 0.5, 1e-5)
check("Tr Q = pi^2/6", np.sum(K**-2) + 1 / (K[-1] + 0.5), np.pi**2 / 6, 1e-9)

# (6) 打ち切り誤差: 4T sum_{k>N} k^{-2} <= 4T/N
for N in (1, 10, 1000):
    check_true(f"tail bound N={N}", np.sum(K[N:] ** -2) + 1 / (K[-1] + 0.5) <= 1 / N)

# (7) 演習3.5: E||W(t)-W(s)||^4 = (t-s)^2 {(Tr Q)^2 + 2 Tr Q^2}。テンソル求積
q = np.array([1.0, 0.5, 0.2])
delta = 0.7
nodes, wts = np.polynomial.hermite_e.hermegauss(12)
wts = wts / wts.sum()
g1, g2, g3 = np.meshgrid(nodes, nodes, nodes, indexing="ij")
W3 = np.einsum("i,j,k->ijk", wts, wts, wts)
norm2 = delta * (q[0] * g1**2 + q[1] * g2**2 + q[2] * g3**2)
check("E||dW||^4 by Gauss-Hermite", np.sum(W3 * norm2**2),
      delta**2 * (q.sum() ** 2 + 2 * np.sum(q**2)), 1e-12)

# (8) 演習3.11: 分割の2乗和の分散 2 Tr Q^2 sum delta_i^2
deltas = np.array([0.1, 0.4, 0.5])
var_v = 0.0
for d_i in deltas:
    n2 = d_i * (q[0] * g1**2 + q[1] * g2**2 + q[2] * g3**2)
    var_v += np.sum(W3 * n2**2) - np.sum(W3 * n2) ** 2
check("Var V", var_v, 2 * np.sum(q**2) * np.sum(deltas**2), 1e-12)

# (9) 演習3.3: Var ∫_0^T W_t dt = T^3/3（共分散 min(a,b) の2重積分）
T = 1.7
var_A = 2 * dblquad(lambda b, a: b, 0, T, 0, lambda a: a)[0]
check("Var of time integral = T^3/3", var_A, T**3 / 3, 1e-10)

# (10) 例題3.2: E∫_0^T beta_1^2 = T^2/2、例3.16: E beta(1)^4 = 3
check("E int beta^2", quad(lambda r: np.sum(wts * (np.sqrt(r) * nodes) ** 2), 0, T)[0], T**2 / 2, 1e-10)
check("E beta(1)^4", np.sum(wts * nodes**4), 3.0, 1e-12)

# (11) 例題3.3: 対角な被積分の2次モーメント
got = sum(k**-2.0 * quad(lambda r: np.exp(-2 * r), 0, 1)[0] for k in range(1, 20001))
check("diagonal integrand", got + (1 - np.exp(-2)) / 2 / 20000.5,
      np.pi**2 / 6 * (1 - np.exp(-2)) / 2, 1e-7)

# (12) 例3.17: ||sigma e_k||^2 -> (1/pi)∫sigma^2（sigma は不連続な段差関数）
def sig(x_):
    return 2.0 if x_ < 1.0 else 0.5


lim = (4.0 * 1.0 + 0.25 * (np.pi - 1.0)) / np.pi
k = 401
val = sum(quad(lambda x_: sig(x_) ** 2 * 2 / np.pi * np.sin(k * x_) ** 2, a, b, limit=2000)[0]
          for a, b in ((0, 1.0), (1.0, np.pi)))
check("||sigma e_401||^2 near limit", val, lim, 3e-3)

# (13) 演習3.6: 増分の式を共分散から独立に計算し、4 sqrt(delta) 以下を確かめる
kk = np.arange(1, 20001, dtype=float)


def var_z(t_):
    return -np.expm1(-2 * kk**2 * t_) / (2 * kk**2)


for s, delta in ((0.01, 0.001), (0.5, 0.1), (1.0, 1.0)):
    t = s + delta
    by_cov = var_z(t) + var_z(s) - 2 * np.exp(-kk**2 * delta) * var_z(s)
    formula = ((-np.expm1(-kk**2 * delta)) ** 2 * var_z(s) - np.expm1(-2 * kk**2 * delta) / (2 * kk**2))
    check(f"increment formula s={s} delta={delta}", formula.sum(), by_cov.sum(), 1e-10)
    check_true(f"increment bound s={s} delta={delta}",
               by_cov.sum() + 1 / (2 * kk[-1]) <= 4 * np.sqrt(delta))

# (14) 演習3.10(2): A_T=∫Z の2次モーメントを、OU過程の共分散の2重積分と比べる
T = 0.8
for k in (1, 2, 3):
    lam = float(k * k)

    def cov(b, a):
        return (np.exp(-lam * (a - b)) - np.exp(-lam * (a + b))) / (2 * lam)  # b<=a

    double = 2 * dblquad(cov, 0, T, 0, lambda a: a, epsabs=1e-13)[0]
    formula = (T - 2 * (-np.expm1(-lam * T)) / lam + (-np.expm1(-2 * lam * T)) / (2 * lam)) / lam**2
    check(f"E<A_T,e_{k}>^2", formula, double, 1e-9)

# (15) 演習3.10(3): <Z(T),e_j> = ∫<Z,e_j''> dt + beta_j(T) の両辺の核の一致
j, T, r0 = 3, 0.8, 0.25
lhs = np.exp(-j**2 * (T - r0))
rhs = -j**2 * quad(lambda t_: np.exp(-j**2 * (t_ - r0)), r0, T)[0] + 1.0
check("weak form kernel identity", lhs, rhs, 1e-12)

# (16) 伊藤の公式の平均（例3.28）: E||Z_N||^2 = -2∫Σk^2 E z_k^2 ds + N t
N, t = 6, 0.7
k2 = np.arange(1, N + 1, dtype=float) ** 2
lhs = np.sum(-np.expm1(-2 * k2 * t) / (2 * k2))
rhs = -2 * quad(lambda s_: np.sum(-np.expm1(-2 * k2 * s_) / 2), 0, t)[0] + N * t
check("Ito formula expectation", lhs, rhs, 1e-10)

# (17) 演習3.11(2) の代数恒等式を、決定論的なベクトル列で確かめる
path = np.array([[0.0, 0.0], [0.3, -1.0], [1.1, 0.2], [-0.4, 0.9]])
d = np.diff(path, axis=0)
V = np.sum(d**2)
mid = np.sum((path[:-1] + path[1:]) / 2 * d)
check("midpoint sum", mid, np.sum(path[-1] ** 2) / 2, 1e-12)
check("left sum", np.sum(path[:-1] * d), mid - V / 2, 1e-12)
check("right sum", np.sum(path[1:] * d), mid + V / 2, 1e-12)

# (18) 数値実験の節に書いた値
h_step, t = 0.5 / 512, 0.5
m_h = sum(h_step * np.sum(np.exp(-2 * k**2 * (t - h_step * np.arange(512)))) for k in range(1, 33))
m = sum(-np.expm1(-2 * k**2 * t) / (2 * k**2) for k in range(1, 33))
check("m_h in the text", m_h, 0.60718, 2e-5)
check("m in the text", m, 0.62085, 2e-5)
qk = np.arange(1, 201, dtype=float) ** -2
check("E||dW||^4 theory in the table", 0.49 * (qk.sum() ** 2 + 2 * np.sum(qk**2)), 2.378, 5e-4)

# (19) 追加の演習（A4、B4、B5、C3）の式
check("H^{-1} second moment of embedding = t pi^2/6", 0.7 * (np.sum(K**-2) + 1 / (K[-1] + 0.5)),
      0.7 * np.pi**2 / 6, 1e-9)
for gam in (0.0, 0.5):
    got = sum(k ** (-2 * gam) * quad(lambda r: np.exp(-2 * k**2 * r), 0, 0.4)[0] for k in range(1, 13))
    k12 = np.arange(1, 13, dtype=float)
    check(f"colored noise variance gamma={gam}", got,
          np.sum(k12 ** (-2 * gam) * -np.expm1(-0.8 * k12**2) / (2 * k12**2)), 1e-10)
for s_ in (0.05, 0.15):
    got = quad(lambda x_: np.exp((2 - 1 / (2 * s_)) * x_**2) / np.sqrt(2 * np.pi * s_), -np.inf, np.inf)[0]
    check(f"E exp(2 beta({s_})^2)", got, (1 - 4 * s_) ** -0.5, 1e-9)
# C3(1): |z(t)| <= |z(a)| + 2 sup|b-b(a)| を、決定論的な粗い道で確かめる（指数積分を厳密に使う）
lam, dt = 9.0, 1e-4
tg = np.arange(0, 1 + dt / 2, dt)
b_ = np.sin(37 * tg) + 0.4 * np.sin(211 * tg + 1.0) - 0.4 * np.sin(1.0)
z_ = np.zeros_like(b_)
for i in range(1, tg.size):
    z_[i] = np.exp(-lam * dt) * z_[i - 1] + (b_[i] - b_[i - 1]) * np.exp(-lam * dt / 2)
ok = True
for i0 in range(0, 9):
    seg = slice(int(round(i0 / 9 / dt)), int(round((i0 + 1) / 9 / dt)) + 1)
    ok &= bool(np.max(np.abs(z_[seg])) <= abs(z_[seg.start]) + 2 * np.max(np.abs(b_[seg] - b_[seg.start])))
check_true("C3 pathwise bound on 9 intervals", ok)

print(f"{sum(results)}/{len(results)} passed")
sys.exit(0 if all(results) else 1)
