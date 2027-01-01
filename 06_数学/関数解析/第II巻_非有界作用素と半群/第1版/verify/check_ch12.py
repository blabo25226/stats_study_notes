"""第12章の本文と解答の数値・恒等式の検算。乱数は使わない。不一致なら非0で終わる。

調和振動子の数値実験の合否基準（実行前に固定。本文 12.7 節と同じ）:
  区間 (-8,8)、ディリクレ条件、中心差分。内点 N = 399, 799, 1599（刻みは順に半分）。
  (1) 小さい方から5個の固有値で、刻みを半分にするごとの誤差の比が 3.5 以上 4.5 以下。
  (2) N = 1599 の相対誤差が 1e-3 以下。
"""
import math

import numpy as np

PI = math.pi


def close(a, b, tol=1e-9, msg=""):
    a, b = np.asarray(a), np.asarray(b)
    err = float(np.max(np.abs(a - b)))
    assert err <= tol, f"{msg}: err={err:.3e} > {tol}"


def fun(A, f):
    w, V = np.linalg.eigh(A)
    return (V * f(w)) @ V.conj().T


# 1. 有界変換（補題 lem:12-bounded）
A = np.array([[3, 1 + 2j, 0], [1 - 2j, -4, 5], [0, 5, 0.5]], dtype=complex)
I = np.eye(3)
Ri = np.linalg.inv(A - 1j * I)
T = np.linalg.inv(A + 1j * I) @ Ri
close(T, np.linalg.inv(I + A @ A), msg="T=(I+A^2)^-1")
B = fun(T, np.sqrt)
Z = A @ B
close(Z, Z.conj().T, msg="Z self-adjoint")
close(Z @ Z + B @ B, I, msg="Z^2+B^2=I")
close(Z @ np.linalg.inv(fun(I - Z @ Z, np.sqrt)), A, 1e-8, "A = Z (1-Z^2)^-1/2")

# 2. レゾルベントのノルム（定理 thm:12-spec(iii)）とジョルダン行列
for z in (1j, 2 + 0.5j, -1 + 3j):
    d = np.min(np.abs(np.linalg.eigvalsh(A) - z))
    close(np.linalg.norm(np.linalg.inv(A - z * I), 2), 1 / d, msg="resolvent norm")
J = np.array([[0, 1], [0, 0]], dtype=complex)
assert np.linalg.norm(np.linalg.inv(J - 0.1 * np.eye(2)), 2) > 10 + 1

# 3. 演習 A2
M = np.array([[2.0, 1], [1, 2]])
P1 = np.array([[1.0, -1], [-1, 1]]) / 2
P3 = np.array([[1.0, 1], [1, 1]]) / 2
close(P1 + 3 * P3, M, msg="A2 spectral")
r3 = math.sqrt(3)
half = np.array([[r3 + 1, r3 - 1], [r3 - 1, r3 + 1]]) / 2
close(half @ half, M, msg="A2 sqrt")

# 4. G(x) のフーリエ変換が 1/(xi^2 - i)（例 ex:12-decay）
k = (1 + 1j) / math.sqrt(2)
h = 1e-3
x = np.arange(0, 45 + h / 2, h)
w = np.full(x.size, h)
w[0] = w[-1] = h / 2
for xi in (0.0, 0.7, 2.0, 5.0):
    val = 2 * np.sum(w * 1j / (2 * k) * np.exp(1j * k * x) * np.cos(xi * x))
    close(val, 1 / (xi**2 - 1j), 1e-5, f"G hat xi={xi}")


# 5. 調和振動子の差分近似
def osc(N, L=8.0, count=5):
    hh = 2 * L / (N + 1)
    xs = -L + hh * np.arange(1, N + 1)
    Hm = np.diag(2 / hh**2 + xs**2) - (np.eye(N, k=1) + np.eye(N, k=-1)) / hh**2
    return np.linalg.eigvalsh(Hm)[:count]


exact = 2 * np.arange(5) + 1.0
errs = {N: np.abs(osc(N) - exact) for N in (399, 799, 1599)}
r1 = errs[399] / errs[799]
r2 = errs[799] / errs[1599]
assert np.all((r1 >= 3.5) & (r1 <= 4.5)) and np.all((r2 >= 3.5) & (r2 <= 4.5)), (r1, r2)
assert np.max(errs[1599] / exact) <= 1e-3
print("oscillator ratios", np.round(r1, 3), np.round(r2, 3), "max rel", np.max(errs[1599] / exact))

# 6. (-R,R) のディリクレ固有値の個数（図 fig:12-dense）
for R in (2, 4, 8):
    ev = (np.arange(1, 200) * PI / (2 * R)) ** 2
    assert int(np.sum(ev <= 10)) == math.floor(2 * R * math.sqrt(10) / PI)


def d2(f, x, e=1e-4):
    return (f(x + e) - 2 * f(x) + f(x - e)) / e**2


# 7. 演習 B5: u = sech x は固有値 -1
s = lambda t: 1 / np.cosh(t)
xs = np.linspace(-6, 6, 121)
close(-d2(s, xs) - 2 * s(xs) ** 2 * s(xs), -s(xs), 1e-6, "sech")

# 8. 演習 A3: t = 1/(4 pi^2)
t = 1 / (4 * PI**2)
n = np.arange(1, 60)
vals = (n * PI) ** 2 * np.exp(-((n * PI) ** 2) * t)
assert n[np.argmax(vals)] == 2
close(vals.max(), 1 / (math.e * t), 1e-9, "A3")


# 9. 演習 B1 と例題の固有展開の係数
def simpson(f, a, b, m=4000):
    xs_ = np.linspace(a, b, m + 1)
    y = f(xs_)
    hh = (b - a) / m
    return hh / 3 * (y[0] + y[-1] + 4 * y[1:-1:2].sum() + 2 * y[2:-1:2].sum())


for j in range(1, 8):
    e = lambda x_, j=j: math.sqrt(2) * np.sin(j * PI * x_)
    c = simpson(lambda x_: x_ * (1 - x_) * e(x_), 0, 1)
    close(c, (4 * math.sqrt(2) / (j * PI) ** 3) if j % 2 else 0, 1e-10, "B1")
    c1 = simpson(e, 0, 1)
    close((j * PI) ** 2 * c1**2, 8 if j % 2 else 0, 1e-6, "reidai")

# 10. エルミート多項式: -p'' + 2x p' + p = (2n+1) p, p_{n+1} = 2x p_n - p_n'
P = np.polynomial.Polynomial
p = P([1])
X = P([0, 1])
for m in range(8):
    res = -p.deriv(2) + 2 * X * p.deriv() + p - (2 * m + 1) * p
    assert np.allclose(res.coef, 0), m
    assert p.degree() == m and p.coef[-1] == 2**m
    p = 2 * X * p - p.deriv()

# 11. 演習 C1: W(-f''+x f') = (-d^2 + x^2/4 - 1/2) W f
sq = lambda t_: np.exp(-t_**2 / 4) / (2 * PI) ** 0.25
f = P([1, -2, 0.5, 1])
g = lambda t_: f(t_) * sq(t_)
xs = np.linspace(-3, 3, 31)
lhs = (-f.deriv(2)(xs) + xs * f.deriv()(xs)) * sq(xs)
rhs = -d2(g, xs) + (xs**2 / 4 - 0.5) * g(xs)
close(lhs, rhs, 1e-5, "C1")

# 12. 熱核の変換（定理 thm:12-laplace(iv)、n=1）
for tt in (0.1, 1.0):
    for xi in (0.0, 1.5, 3.0):
        Kt = lambda x_, tt=tt: np.exp(-x_**2 / (4 * tt)) / math.sqrt(4 * PI * tt)
        close(simpson(lambda x_: Kt(x_) * np.cos(xi * x_), -30, 30, 12000), math.exp(-tt * xi**2), 1e-9, "heat")

# 13. 演習 C3: |C(t)|^2 >= 1 - t^2 V
lam = np.array([-2.0, 0.3, 1.0, 5.0])
pr = np.array([0.1, 0.4, 0.3, 0.2])
mean = pr @ lam
V = pr @ lam**2 - mean**2
ts = np.linspace(-6, 6, 4001)
C = np.exp(1j * np.outer(ts, lam)) @ pr
assert np.all(np.abs(C) ** 2 >= 1 - ts**2 * V - 1e-12)

# 14. 演習 C4: U(t)u(x) = e^{ik theta} u(x+t-k), k = floor(x+t)
theta = 1.3
for nn in (-2, 0, 3):
    ev = theta + 2 * PI * nn
    u = lambda y: np.exp(1j * ev * y)
    for tt in (0.4, 2.7, -1.9):
        xs = np.linspace(0.01, 0.99, 17)
        kk = np.floor(xs + tt)
        close(np.exp(1j * kk * theta) * u(xs + tt - kk), np.exp(1j * ev * tt) * u(xs), 1e-9, "C4")

# 15. 演習 B6: e^{isP} e^{itQ} = e^{ist} e^{itQ} e^{isP}
s_, t_ = 0.7, -1.2
u = lambda y: np.exp(-y**2) * (1 + y)
xs = np.linspace(-3, 3, 13)
close(np.exp(1j * t_ * (xs + s_)) * u(xs + s_), np.exp(1j * s_ * t_) * np.exp(1j * t_ * xs) * u(xs + s_), msg="Weyl")

# 16. 演習 B3 の変数変換: int e^{-it xi^2} g(xi) dxi = int e^{-itr} (g(√r)+g(-√r))/(2√r) dr
# （r=xi^2 で書き直す恒等式。t=2 で数値比較）
g = lambda y: np.exp(-y**2) * (1 + y + y**2)
left = simpson(lambda y: np.exp(-2j * y**2) * g(y), -8, 8, 40000)
# r = q^2 と置くと (g(q)+g(-q)) dq
right = simpson(lambda q: np.exp(-2j * q**2) * (g(q) + g(-q)), 0, 8, 20000)
close(left, right, 1e-8, "B3")

print("check_ch12: all passed")

# 17. 例題 reidai:12-packet: 波束の分散 sigma^2 + t^2/sigma^2（数値の逆変換で確かめる）
for sig, tt in ((0.7, 0.9), (1.2, 2.0)):
    xi = np.linspace(-12, 12, 4801)
    dxi = xi[1] - xi[0]
    xs = np.linspace(-25, 25, 1001)
    ft = np.exp(-(sig**2 + 1j * tt) * xi**2)
    psi = np.array([np.sum(ft * np.exp(1j * xi * x_)) * dxi for x_ in xs])
    dens = np.abs(psi) ** 2
    dens /= dens.sum()
    close(np.sum(xs**2 * dens), sig**2 + tt**2 / sig**2, 1e-6, "packet")

# 18. 調和振動子の熱半群のトレース
for tt in (0.1, 1.0):
    close(sum(math.exp(-(2 * m + 1) * tt) for m in range(2000)), math.exp(-tt) / (1 - math.exp(-2 * tt)), 1e-9, "trace")

print("check_ch12 (additional): all passed")

# 19. 例題 reidai:12-resolvent: 核 e^{-|x|}/2 の変換は 1/(1+xi^2)
for xi in (0.0, 0.8, 3.0):
    close(simpson(lambda x_: np.exp(-x_) * np.cos(xi * x_), 0, 45, 40000), 1 / (1 + xi**2), 1e-8, "resolvent kernel")

# 20. 可換な行列の共通固有基底
Am = np.diag([1.0, 1, 2])
Bm = np.array([[0, 1.0, 0], [1, 0, 0], [0, 0, 5]])
close(Am @ Bm, Bm @ Am)
print("check_ch12 (additional 2): all passed")

# 21. 例題 reidai:12-position: ||(Q-1)u_eps||^2 = eps^2/3
for eps in (1.0, 0.1, 0.01):
    close(simpson(lambda x_, eps=eps: (x_ - 1) ** 2 / eps, 1, 1 + eps), eps**2 / 3, 1e-12, "position")

# 22. 例題 reidai:12-gauss: |u|^2 は標準正規の密度（全質量1、平均0、2次の積率1）
dens_u = lambda x_: np.abs((2 * PI) ** -0.25 * np.exp(-x_**2 / 4)) ** 2
for power, value in ((0, 1.0), (1, 0.0), (2, 1.0)):
    close(simpson(lambda x_: x_**power * dens_u(x_), -12, 12), value, 1e-10, "gauss moment")

# 23. 例題 reidai:12-revival: 固有値 n^2 pi^2 では t = 2/pi で e^{-itA} = I
n = np.arange(1, 200)
close(np.exp(-1j * (2 / PI) * (n * PI) ** 2), np.ones(n.size), 1e-9, "revival")

# 24. 12.7節: (-R,R) の固有値の lambda 付近の間隔は pi sqrt(lambda)/R
for R in (50.0, 500.0):
    for lam0 in (1.0, 10.0):
        m = int(round(2 * R * math.sqrt(lam0) / PI))
        gap = ((m + 1) * PI / (2 * R)) ** 2 - (m * PI / (2 * R)) ** 2
        close(gap / (PI * math.sqrt(lam0) / R), 1.0, 2 / m, "spacing")
print("check_ch12 (additional 3): all passed")
