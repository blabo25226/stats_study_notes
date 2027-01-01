"""第10章の本文と解答の数値・有限の反例・恒等式の確認（乱数を使わない）。不一致なら非0で終了。"""
import math
import sys

import numpy as np
from scipy import integrate, sparse, stats
from scipy.linalg import expm
from scipy.optimize import brentq
from scipy.sparse.linalg import spsolve
from scipy.special import logsumexp

n_checks = 0


def ok(cond, msg):
    global n_checks
    n_checks += 1
    if not cond:
        print("NG:", msg)
        sys.exit(1)


def rel(a, b, tol, msg):
    ok(abs(a - b) <= tol * abs(b), f"{msg}: {a} != {b}")


def near(a, b, tol, msg):
    ok(abs(a - b) <= tol, f"{msg}: {a} != {b}")


fp = lambda x: 0.1 + 2 * x**2 / (1 + x**2)
fm = lambda x: x
F = lambda x: fp(x) - x
dF = lambda x: 4 * x / (1 + x**2) ** 2 - 1
a, b, c = (brentq(F, l, u) for l, u in [(0.01, 0.3), (0.3, 0.8), (1.0, 3.0)])
near(a, 0.1367, 5e-5, "a"); near(b, 0.5, 1e-9, "b"); near(c, 1.4633, 5e-5, "c")
near(dF(a), -0.473, 5e-4, "F'(a)"); near(dF(c), -0.407, 5e-4, "F'(c)")
bar = lambda x, y: integrate.quad(lambda t: math.log(t / fp(t)), x, y)[0]
bar_c = lambda x, y: integrate.quad(lambda t: 2 * (t - fp(t)) / (t + fp(t)), x, y)[0]
Da, Dc = bar(a, b), bar(c, b)
near(Da, 0.03056, 5e-6, "Delta_a"); near(Dc, 0.06298, 5e-6, "Delta_c")
near(bar_c(a, b), 0.03053, 5e-6, "CLE a"); near(bar_c(c, b), 0.06295, 5e-6, "CLE c")
ok(all(fp(x) <= 0.7 * y for x in np.linspace(3, 50, 200) for y in [3.0]), "(C3)")


# ---- 平均到達時間の和の式と第1歩の連立方程式 ----
def bd_times(lam, mu, N, target):
    """状態0..N（lam[N]=0）の出生死滅の平均到達時間を連立方程式で解く。"""
    A = np.zeros((N + 1, N + 1))
    rhs = np.ones(N + 1)
    for n in range(N + 1):
        if n == target:
            A[n, n] = 1; rhs[n] = 0
            continue
        A[n, n] = lam[n] + mu[n]
        if n < N:
            A[n, n + 1] -= lam[n]
        if n > 0:
            A[n, n - 1] -= mu[n]
    return np.linalg.solve(A, rhs)


rng = np.random.default_rng(1)
for _ in range(50):
    N = int(rng.integers(3, 9))
    lam = rng.uniform(0.2, 3, N + 1); mu = rng.uniform(0.2, 3, N + 1)
    lam[N] = 0; mu[0] = 0
    w = np.concatenate([[1], np.cumprod(lam[:-1] / mu[1:])])
    aa, bb = sorted(rng.choice(N + 1, 2, replace=False))
    up = sum(w[: k + 1].sum() / (lam[k] * w[k]) for k in range(aa, bb))
    down = sum(sum(w[k:]) / (mu[k] * w[k]) for k in range(aa + 1, bb + 1))
    rel(up, bd_times(lam, mu, N, bb)[aa], 1e-9, "up sum")
    rel(down, bd_times(lam, mu, N, aa)[bb], 1e-9, "down sum")
# 例 (3状態) と A1
h = bd_times([0, 2, 0], [0, 1, 2], 2, 0)
near(h[1], 2, 1e-12, "h1"); near(h[2], 2.5, 1e-12, "h2")
Q = np.array([[-3.0, 2], [2, -2]])
ev, V = np.linalg.eig(Q.T)
i = np.argmax(ev); th = -ev[i]; nu = V[:, i] / V[:, i].sum()
near(th, (5 - math.sqrt(17)) / 2, 1e-12, "theta"); near(nu[0], 0.4384, 5e-5, "nu1")
near(th, nu[0], 1e-12, "theta=nu1*q10"); near(1 / th, 2.281, 5e-4, "1/theta")
# 最小でない解（本文の例）
lm, mm, cc = 1.0, 2.0, 0.7
hh = lambda n: n / (mm - lm) + cc * ((mm / lm) ** n - 1)
for n in range(1, 8):
    near(hh(n), 1 / (lm + mm) + lm / (lm + mm) * hh(n + 1) + mm / (lm + mm) * hh(n - 1), 1e-9, "nonminimal")
# 反例(H3): 対称
g = lambda n: 3.0 * n - n * (n - 1) / 2
for n in range(1, 6):
    near(g(n), 0.5 + 0.5 * g(n + 1) + 0.5 * g(n - 1), 1e-9, "sym solution")

# ---- 補題: 積の指数、log n! の不等式 ----
for n in [1, 2, 5, 50, 500]:
    v = math.lgamma(n + 1)
    ok(n * math.log(n) - n <= v <= (n + 1) * math.log(n + 1) - n, "log n! bounds")


# ---- 切り替えの和（表） ----
def logw(Om, N):
    n = np.arange(1, N + 1)
    return np.concatenate([[0], np.cumsum(np.log(Om * fp((n - 1) / Om)) - np.log(n * 1.0))])


def log_up(Om, start, target):
    lw = logw(Om, target)
    cum = np.logaddexp.accumulate(lw)
    k = np.arange(start, target)
    return logsumexp(cum[k] - lw[k] - np.log(Om * fp(k / Om)))


def log_down(Om, start, target):
    N = int(8 * Om) + 50
    lw = logw(Om, N)
    cum = np.logaddexp.accumulate(lw[::-1])[::-1]
    k = np.arange(target + 1, start + 1)
    return logsumexp(cum[k] - lw[k] - np.log(k * 1.0))


K = lambda Om: 2 * math.pi / math.sqrt(abs(dF(a) * dF(b))) * math.sqrt(fp(b) / fp(a)) * math.exp(Om * Da)
table = {50: (1.82e2, 4.61, .104, 1.20, .37), 100: (7.79e2, 21.3, .0666, 1.11, .44),
         200: (1.56e4, 4.52e2, .0483, 1.05, .47), 400: (6.86e6, 2.04e5, .0394, 1.02, .48),
         800: (1.38e12, 4.16e10, .0349, 1.01, .48)}
for Om, (E, e, s, r, half) in table.items():
    na, nb, nc = (int(round(z * Om)) for z in (a, b, c))
    u = log_up(Om, na, nc)
    rel(math.exp(u), E, 5e-3, f"E_ac {Om}"); rel(math.exp(Om * Da), e, 5e-3, "exp")
    near(u / Om, s, 6e-4 if Om == 50 else 6e-5, "slope")
    near(math.exp(u) / K(Om), r, 5e-3, "Kramers ratio")
    near(math.exp(log_up(Om, na, nb) - u), half, 5e-3, "half")
na, nc = int(round(a * 100)), int(round(c * 100))
ratio = math.exp(log_down(100, nc, na) - log_up(100, na, nc))
near(ratio, 8.4, 0.05, "B3 exact ratio")
near(math.exp(log_down(100, nc, na)), 6574, 2, "down 100")
pref = math.sqrt(0.1367 * 0.473 / (1.4633 * 0.407))
near(pref, 0.3295, 5e-5, "B3 prefactor"); near(math.exp(3.24), 25.5, 0.05, "e^3.24")
# 指数が定理の値へ近づくこと（前の係数を割って）
for Om in [800, 3200]:
    na, nc = int(round(a * Om)), int(round(c * Om))
    near(log_up(Om, na, nc) / Om, Da, 6 / Om, "thm up")
    near(log_down(Om, nc, na) / Om, Dc, 6 / Om, "thm down")


# ---- 反例 (B2), (B3) ----
def hpw(x):
    return np.piecewise(x, [x <= 2, (x > 2) & (x <= 4), (x > 4) & (x <= 6), (x > 6) & (x <= 8), x > 8],
                        [lambda t: 1 - t, lambda t: t - 3, 1.0, lambda t: 7 - t, -1.0])


xs = np.arange(0, 12.0001, 0.001)
Psi = np.concatenate([[0], integrate.cumulative_trapezoid(hpw(xs), xs)])
for x0, val in [(1, .5), (3, -.5), (7, 2.5)]:
    near(Psi[int(x0 * 1000)], val, 1e-5, "two-well Psi")
near(Psi.max(), 2.5, 1e-5, "max Psi")
tail = lambda x: np.where(x <= 2, 1 - x, -np.exp(-(x - 2)))
near(float(tail(np.array(2.0))), -1, 1e-12, "continuity")
for Om in [20]:
    i = np.arange(1, 400 * Om)
    cs = np.cumsum(tail((i - 1) / Om))
    ok(cs[-1] - cs[200 * Om] > -1e-9, "tail product bounded below")


# ---- SIS ----
def sis(R0, N):
    n = np.arange(0, N + 1)
    return R0 * n * (1 - n / N), n * 1.0


S0 = lambda R: math.log(R) - 1 + 1 / R
Scl = lambda R: 2 / R * (R - 1 - 2 * math.log((R + 1) / 2))
for R, s, sc in [(2, .1931, .1891), (5, .8094, .7211), (10, 1.4026, 1.1181)]:
    near(S0(R), s, 6e-5, "S0"); near(Scl(R), sc, 6e-5, "SCLE")
    q = integrate.quad(lambda x: math.log(R * (1 - x)), 0, 1 - 1 / R)[0]
    near(q, S0(R), 1e-9, "S0 integral")
    q = integrate.quad(lambda x: 2 * (R * (1 - x) - 1) / (R * (1 - x) + 1), 0, 1 - 1 / R)[0]
    near(q, Scl(R), 1e-9, "SCLE integral")
rel(math.exp(100 * (S0(10) - Scl(10))), 2.26e12, 0.01, "R0=10 ratio")
rel(math.exp(100 * (S0(5) - Scl(5))), 6.86e3, 2e-3, "R0=5 ratio")
near(math.exp(100 * (S0(2) - Scl(2))), 1.5, 0.01, "R0=2 ratio")
near(100 * (S0(10) - Scl(10)), 28.45, 0.005, "28.45")
# 付表の値の丸め
near(0.2 * (9 - 2 * 2.3026 * 0.7404), 1.1181, 1e-4, "table CLE")
near(math.exp(1) ** 8, 2981, 0.5, "e^8"); near(2981 * 2.3164, 6905, 1, "e^8.84")
for d in [0.05, 0.02]:
    near((S0(1 + d) - (d**2 / 2 - 2 * d**3 / 3 + 36 * d**4 / 48)) / d**5, -0.8, 0.1, "S0 series")
    near((S0(1 + d) - Scl(1 + d)) / d**4, 1 / 48, 2 * d / 48 * 3, "difference d^4/48")


def sis_D(R0, N):
    lam, mu = sis(R0, N)
    D = [0.0] * (N + 2)
    for k in range(N, 0, -1):
        D[k] = 1 / mu[k] + lam[k] / mu[k] * D[k + 1]
    return np.cumsum(D[1:N + 1])  # h_1..h_N


for N, T in [(10, 12.9), (20, 68.0), (40, 2.04e3), (80, 3.05e6), (160, 1.07e13)]:
    rel(sis_D(2, N)[N // 2 - 1], T, 5e-3, "tab 08 ext")
for N, r in [(40, 1.137), (160, 1.027), (640, 1.006)]:
    pre = 2 / 1 * math.sqrt(2 * math.pi / N) * math.exp(N * S0(2))
    near(sis_D(2, N)[N // 2 - 1] / pre, r, 6e-4, "SIS prefactor")
for N in [20, 40]:
    lam, mu = sis(2, N)
    Qc = np.diag(-(lam + mu)[1:]) + np.diag(lam[1:-1], 1) + np.diag(mu[2:], -1)
    ev, V = np.linalg.eig(Qc.T)
    i = np.argmax(ev.real); th = -ev[i].real
    nu = V[:, i].real / V[:, i].real.sum()
    hs = sis_D(2, N)
    rel(float(nu @ hs), 1 / th, 1e-8, "E_qsd = 1/theta")
    ok(hs[0] <= 1 / th <= hs[-1], "h1<=1/theta<=hN")
    rel(float(np.ones(N) @ expm(Qc / th).T @ nu), math.exp(-1), 1e-8, "exp law")

# 吸収の式 (ruin) と B1
lam, mu = sis(2, 40)
b_ = 15
rho = np.concatenate([[1], np.cumprod(mu[1:b_] / lam[1:b_])])
A = np.zeros((b_ + 1, b_ + 1)); rhs = np.zeros(b_ + 1)
A[0, 0] = A[b_, b_] = 1; rhs[0] = 1
for m in range(1, b_):
    A[m, m] = lam[m] + mu[m]; A[m, m + 1] = -lam[m]; A[m, m - 1] = -mu[m]
u = np.linalg.solve(A, rhs)
for m in range(b_):
    rel(u[m], rho[m:].sum() / rho.sum(), 1e-9, "ruin")
lam, mu = sis(2, 4000)
rho = np.cumprod(mu[1:1600] / lam[1:1600])
near(1 / (1 + rho.sum()), 1 - 1 / 2, 1e-3, "B1 limit")

# ---- A3, A4, B2, B4 ----
al = 1.7
near(integrate.quad(lambda x: math.log(x / al), al, 2 * al)[0], al * (2 * math.log(2) - 1), 1e-10, "A3")
v = integrate.quad(lambda x: 2 * (x - al) / (x + al), al, 2 * al)[0]
near(v, al * (2 - 4 * math.log(1.5)), 1e-10, "A3 CLE"); near(v / al, 0.378, 5e-4, "0.378")
for r in [1.5, 2, 4]:
    near(integrate.quad(lambda x: math.log(r / (1 + x)), 0, r - 1)[0], r - 1 - math.log(r), 1e-10, "A4")
near(1 - math.log(2), 0.307, 5e-4, "A4 r=2")
al = 0.8
for x in [0.5, 1.6, 3.0]:
    z = (-al + math.sqrt(al**2 + 4 * al * x)) / (2 * al)
    near(al * (z**2 - 1) + x * (1 / z - 1), 0, 1e-10, "B2 root")
    p = 2 * (x - 2 * al) / (x + 4 * al)
    near(al * (2 * p + 2 * p * p) + x * (-p + p * p / 2), 0, 1e-10, "B2 CLE root")
# 第1章のポアソン裾、ラグランジュ関数の閉じた式
near(2 * math.log(2) - 1, 0.3863, 5e-5, "I(2)")
ok(-stats.poisson.logsf(199, 100) > 100 * 0.3863, "Chernoff")
for fpv, fmv, vv in [(1.0, 2.0, 0.3), (2.0, 0.5, -1.0)]:
    ps = np.linspace(-6, 6, 1200001)
    num = np.max(ps * vv - fpv * (np.exp(ps) - 1) - fmv * (np.exp(-ps) - 1))
    s = math.sqrt(vv**2 + 4 * fpv * fmv)
    near(vv * math.log((vv + s) / (2 * fpv)) - s + fpv + fmv, num, 1e-8, "Lagrangian")
    u = (fmv - fpv) / (fmv + fpv)
    near(math.log(fmv / fpv) - 2 * u, 2 * sum(u ** k / k for k in range(3, 200, 2)), 1e-10, "artanh")

# ---- C1: 3つの零点をもつ絶滅 ----
gp = lambda x: math.exp(np.interp(x, [0, 1, 2, 3, 4, 20], [-1, 0, 1, 0, -1, -1]))
Psi1 = lambda x: integrate.quad(lambda t: math.log(gp(t)), 0, x, limit=200, points=[1, 2, 3, 4] if x > 4 else None)[0]


def c1_log(Om, n0):
    N = 12 * Om
    th = np.array([math.log(gp((i - 1) / Om)) for i in range(1, N + 1)])
    A = np.concatenate([[0], np.cumsum(th)])  # A_n
    j = np.arange(1, N + 1)
    terms = A[1:] - np.log(j)
    suf = np.logaddexp.accumulate(terms[::-1])[::-1]
    return logsumexp([suf[k - 1] - A[k] for k in range(1, n0 + 1)])


near(Psi1(3), 0.5, 1e-8, "Psi(c)"); near(Psi1(1), -0.5, 1e-8, "Psi(b)")
for x0, val in [(2.0, 1.0), (0.5, max(0, Psi1(3) - Psi1(0.5)))]:
    near(c1_log(800, int(x0 * 800)) / 800, val, 0.02, f"C1 x0={x0}")

# ---- C2: 既約でない2状態 ----
for aa, bb in [(1.0, 3.0), (3.0, 1.0)]:
    Qc = np.array([[-bb, 0], [aa, -aa]])
    p = expm(Qc * 40 / min(aa, bb))[1]
    p = p / p.sum()
    want = np.array([aa / bb, (bb - aa) / bb]) if aa < bb else np.array([1.0, 0])
    ok(np.abs(p - want).max() < 1e-8, "C2 limit")
    if aa < bb:
        ok(np.allclose(want @ Qc, -aa * want), "C2 qsd")


# ---- D1: 遺伝子のオン・オフつき自己活性化 ----
def formal(kap):
    al0, al1 = 0.1, 2.1
    out = []
    xs = np.linspace(a, b, 401)
    vals = [0.0]
    for x in xs[1:-1]:
        P = np.polysub(np.polymul(np.polymul([1, -1], [al0, -x]), [al1, -x]),
                       kap * np.array([al0 + x**2 * al1, -(x + x**3), 0]))
        good = []
        for z in np.roots(P):
            if abs(z.imag) < 1e-9 and z.real > 0 and abs(z.real - 1) > 1e-7:
                z = z.real
                d0 = al0 * (z - 1) + x * (1 / z - 1); d1 = al1 * (z - 1) + x * (1 / z - 1)
                M = np.array([[d0 - kap * x**2, kap * x**2], [kap, d1 - kap]])
                if abs(max(np.linalg.eigvals(M).real)) < 1e-8:
                    good.append(z)
        ok(len(good) == 1, "unique root")
        vals.append(math.log(good[0]))
    vals.append(0.0)
    return integrate.simpson(vals, x=xs)


def gene_time(Om, kap, start, target):
    rows, cols, vals = [], [], []
    for n in range(target):
        x = n / Om
        for s in (0, 1):
            sw = Om * kap * (x**2 if s == 0 else 1.0)
            prod = Om * (0.1 if s == 0 else 2.1)
            i = 2 * n + s
            rows += [i, i]; cols += [i, 2 * n + 1 - s]; vals += [sw + prod + n, -sw]
            if n + 1 < target:
                rows.append(i); cols.append(2 * (n + 1) + s); vals.append(-prod)
            if n > 0:
                rows.append(i); cols.append(2 * (n - 1) + s); vals.append(-n)
    A = sparse.csc_matrix((vals, (rows, cols)), shape=(2 * target, 2 * target))
    return spsolve(A, np.ones(2 * target))[2 * start]


near(formal(1), 0.0150, 5e-5, "formal kappa=1")
near(formal(1000), Da, 5e-5, "formal kappa large")
ts = {}
for Om, want in zip([25, 50, 100, 200, 400, 800], [77, 116, 233, 967, 1.83e4, 7.14e6]):
    ts[Om] = gene_time(Om, 1.0, int(round(0.137 * Om)), int(round(1.463 * Om)))
    rel(ts[Om], want, 7e-3, f"gene {Om}")
near(math.log(ts[800] / ts[400]) / 400, 0.0149, 5e-5, "gene slope")
for Om in [50, 100]:
    na, nc = int(round(a * Om)), int(round(c * Om))
    rel(gene_time(Om, 1000.0, na, nc), math.exp(log_up(Om, na, nc)), 0.01, "fast limit")

# ---- 追加の例: Omega=3, h_i, 傾き, Psi の閉じた形 ----
h3 = sis_D(2, 3)
for v, w in zip(h3, [53 / 27, 145 / 54, 163 / 54]):
    near(v, w, 1e-12, "Omega=3")
for N, E, s_ in [(10, 12.9, .255), (20, 68.0, .211), (40, 2.04e3, .191), (80, 3.05e6, .187), (160, 1.07e13, .188), (640, 9.66e52, .191)]:
    v = sis_D(2, N)[N // 2 - 1]
    rel(v, E, 5e-3, "slope table E"); near(math.log(v) / N, s_, 6e-4, "slope table")
for N, vals in [(10, (6.61, 11.8, 13.9)), (20, (31.2, 65.7, 69.3)), (40, (960, 2038, 2044))]:
    lam, mu = sis(2, N)
    Qc = np.diag(-(lam + mu)[1:]) + np.diag(lam[1:-1], 1) + np.diag(mu[2:], -1)
    th = -max(np.linalg.eigvals(Qc).real)
    hs = sis_D(2, N)
    for v, w in zip((hs[0], 1 / th, hs[-1]), vals):
        rel(v, w, 5e-3, "theta table")


def Psi_closed(x):
    return (x * math.log(0.1 + 2.1 * x**2) + 2 * math.sqrt(0.1 / 2.1) * math.atan(math.sqrt(21) * x)
            - x * math.log(1 + x**2) - 2 * math.atan(x) - x * math.log(x) + x)


for x, v in [(a, .1092), (b, .0787), (c, .1416), (3, -.2145)]:
    near(Psi_closed(x), v, 5e-5, "Psi value")
    near(Psi_closed(x), integrate.quad(lambda t: math.log(fp(t) / t), 0, x, limit=200)[0], 1e-9, "Psi closed")
near(Psi_closed(c) - Psi_closed(3), 0.356, 5e-4, "z=3")

# 出生死滅でない例
A = np.array([[1.0, -1.0], [-1.0, 2.0]])
hh2 = np.linalg.solve(A, np.ones(2))
near(hh2[0], 3, 1e-12, "cex h1"); near(hh2[1], 2, 1e-12, "cex h2")
th2 = min(np.linalg.eigvalsh(A))
near(th2, (3 - math.sqrt(5)) / 2, 1e-12, "cex theta"); ok(hh2[0] > 1 / th2 > hh2[1], "cex order")
near(stats.poisson.logsf(199, 100), -41.5, 0.05, "logP"); near(-100 * (2 * math.log(2) - 1), -38.6, 0.05, "OmI")

for N, (r1, r2) in [(10, (11.8, .88)), (40, (2038, 1.6))]:
    lam, mu = sis(2, N)
    Qc = np.diag(-(lam + mu)[1:]) + np.diag(lam[1:-1], 1) + np.diag(mu[2:], -1)
    ev = np.sort(-np.linalg.eigvals(Qc).real)
    rel(1 / ev[0], r1, 5e-3, "theta1"); rel(1 / ev[1], r2, 2e-2, "theta2")

# ---- 裁定後に本文へ足した値 ----
lw = logw(3200, 8 * 3200)
na, nb_, nc = (int(round(z * 3200)) for z in (a, b, c))
near((lw[na] - lw[nb_]) / 3200, 0.03097, 5e-6, "stationary barrier a")
near((lw[nc] - lw[nb_]) / 3200, 0.06265, 5e-6, "stationary barrier c")
for N, E_ in [(10, 1.9), (160, 0.41), (640, 0.20)]:
    near(sis_D(2, N)[N // 2 - 1] / math.exp(N * S0(2)), E_, 0.05 if N == 10 else 5e-3, "E/e^{OmS0}")
for Om, (E, e, s_, r, half) in table.items():
    ok(E / e > 30, "switch ratio > 30")
for N, vals in [(20, (.617, .368, .131, .046)), (40, (.607, .368, .135, .050))]:
    lam, mu = sis(2, N)
    Qc = np.diag(-(lam + mu)[1:]) + np.diag(lam[1:-1], 1) + np.diag(mu[2:], -1)
    mean = sis_D(2, N)[N // 2 - 1]
    for s_, w in zip((0.5, 1, 2, 3), vals):
        near(expm(Qc * s_ * mean)[N // 2 - 1].sum(), w, 5e-4, "tail from n*")
# z>c の指数が Delta_a のままの範囲
zc = brentq(lambda z: Psi_closed(c) - Psi_closed(z) - Da, c, 2.5)
near(zc, 1.92, 5e-3, "z threshold")
for z in (1.7, 3.0):
    want = max(Da, Psi_closed(c) - Psi_closed(z))
    near(log_up(3200, int(round(a * 3200)), int(round(z * 3200))) / 3200, want, 6 / 3200, f"up to z={z}")
# 反例 cex:10-far
ffar = lambda x: fp(x) if x <= 2 else (1.7 + 4.3 * (x - 2) if x <= 3 else 6.0)
near(ffar(2.0), 1.7, 1e-12, "far continuity")
near(brentq(lambda x: ffar(x) - x, 2, 3), 23 / 11, 1e-9, "d")
far = integrate.quad(lambda t: math.log(ffar(t) / t), b, 6, points=[2, 3])[0]
near(far, 1.32, 5e-3, "Psi(6)-Psi(b)")
# 傾きの差分
near(math.log(1.38e12 / 6.86e6) / 400, 0.0305, 5e-5, "slope from two sizes")
# 2成分の最適経路の手順（S が分かる例）
al = 1.3
nus = np.array([[1, 0], [-1, 0], [-1, 1], [1, -1]], float)
rates = lambda z: np.array([al, z[0], z[0], z[1]])


def ham(t, y):
    z, p = y[:2], y[2:4]
    ex = np.exp(nus @ p)
    dz = nus.T @ (rates(z) * ex)
    grad = np.array([[0, 0], [1, 0], [1, 0], [0, 1]], float)
    return np.concatenate([dz, -grad.T @ (ex - 1), [p @ dz]])


eps = 1e-4
for e in ([1.0, 0.0], [0.6, 0.8], [-0.8, -0.6]):
    e = np.array(e)
    y0 = np.concatenate([al + eps * e, eps * e / al, [eps**2 / (2 * al)]])
    sol = integrate.solve_ivp(ham, (0, 7), y0, rtol=1e-10, atol=1e-13)
    z = sol.y[:2, -1]
    near(sol.y[4, -1], float(np.sum(z * np.log(z / al) - z + al)), 1e-6, "2D path S")
    ok(np.abs(z - al).max() > 0.01, "path moved")

print(f"check_ch10: all {n_checks} checks passed")
