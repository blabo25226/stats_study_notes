"""第2章の本文と解答の数値・恒等式・有限の反例を確かめる。不一致なら非0で終わる。乱数は使わない
（ランダムに選ぶ Q 行列は固定のシードから作る総当たりの検査である）。"""
import math
import sys

import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.linalg import expm, null_space
from scipy.stats import binom, gamma, poisson

FAIL = []


def ok(name, cond):
    if not cond:
        FAIL.append(name)
        print("NG", name)


def near(name, a, b, tol=1e-8):
    ok(f"{name}: {a} vs {b}", np.max(np.abs(np.asarray(a, float) - np.asarray(b, float))) <= tol)


def Qm(n, rates):
    Q = np.zeros((n, n))
    for (i, j), w in rates.items():
        Q[i, j] = w
    np.fill_diagonal(Q, -Q.sum(axis=1))
    return Q


def stat(Q):
    v = null_space(Q.T)
    assert v.shape[1] == 1
    return v[:, 0] / v[:, 0].sum()


def kl(p, r):
    p, r = np.asarray(p, float), np.asarray(r, float)
    m = p > 0
    return float(np.sum(p[m] * np.log(p[m] / r[m])))


# --- 2.1, 2.2 チャネル ---
e = 1.60e-19
near("ions/s", 2e-12 / e, 1.25e7, 1)
Qc = Qm(2, {(0, 1): 100, (1, 0): 400})
p2 = expm(Qc * 2e-3)[0]
near("pO 2ms (ODE)", solve_ivp(lambda t, p: [100 * (1 - p[0]) - 400 * p[0]], (0, 2e-3), [0],
                               rtol=1e-11, atol=1e-13).y[0, -1], p2[1])
near("pO 2ms value", round(p2[1], 3), 0.126)
kT = 1.38e-23 * 300
ok("dF", abs(kT * math.log(4) - 5.7e-21) < 0.05e-21)
ok("lattice w", abs(5e-10 / (0.3e-9) ** 2 / 1e9 - 5.6) < 0.1)

# --- 定理（収束）: ランダムな既約 Q で固有値と収束 ---
rng = np.random.default_rng(1)
for trial in range(200):
    n = int(rng.integers(2, 7))
    W = rng.random((n, n)) * (rng.random((n, n)) < 0.4)
    for i in range(n):
        W[i, (i + 1) % n] += 0.1 + rng.random()
    np.fill_diagonal(W, 0)
    Q = W - np.diag(W.sum(1))
    pi = stat(Q)
    ev = np.linalg.eigvals(Q)
    ok("pi>0", pi.min() > 0)
    ok("Re<0", np.sum(np.abs(ev) < 1e-9) == 1 and np.all(ev.real[np.abs(ev) > 1e-9] < 0))
    p0 = rng.dirichlet(np.ones(n))
    ts = np.linspace(0, 5, 26)
    ps = [p0 @ expm(Q * t) for t in ts]
    D = [kl(p, pi) for p in ps]
    chi = [np.sum((p - pi) ** 2 / pi) for p in ps]
    tv = [np.abs(p - pi).sum() for p in ps]
    for seq in (D, chi, tv):
        ok("monotone", np.all(np.diff(seq) <= 1e-10))
    # 式(dD)を数値微分と比べる
    t, h = 0.3, 1e-6
    p = p0 @ expm(Q * t)
    r = p / pi
    phi = lambda u: u * math.log(u) - u + 1
    rhs = -sum(pi[x] * Q[x, y] * r[y] * phi(r[x] / r[y]) for x in range(n) for y in range(n)
               if x != y and Q[x, y] > 0)
    lhs = (kl(p0 @ expm(Q * (t + h)), pi) - kl(p0 @ expm(Q * (t - h)), pi)) / (2 * h)
    near("dD/dt", lhs, rhs, 1e-5 * max(1, abs(rhs)))

# 例と反例
pi = stat(Qc)
near("pi channel", pi, [0.8, 0.2])
near("D0", round(kl([1, 0], pi), 3), 0.223)
near("D 2ms", round(kl(p2, pi), 3), 0.019)
S = lambda p: -sum(x * math.log(x) for x in p if x > 0)
near("S start/end", [round(S([.5, .5]), 3), round(S(pi), 3)], [0.693, 0.500])
near("D uniform", round(kl([.5, .5], pi), 3), 0.223)
ok("ref counterexample", kl(np.array([.5, .5]) @ expm(Qc * 1e-3), [.5, .5]) > 0)
Qr = Qm(4, {(0, 1): 1, (1, 0): 1, (2, 3): 1, (3, 2): 1})
for s in (0, 0.3, 1):
    near("reducible", np.array([s / 2, s / 2, (1 - s) / 2, (1 - s) / 2]) @ Qr, np.zeros(4))

# 輪の固有値
for a, b in ((2.0, 0.5), (1.0, 0.0), (1.3, 1.3)):
    Q = Qm(3, {(0, 1): a, (1, 2): a, (2, 0): a, (1, 0): b, (2, 1): b, (0, 2): b})
    ev = sorted(np.linalg.eigvals(Q), key=lambda z: (z.real, z.imag))
    im = math.sqrt(3) / 2 * abs(a - b)
    near("ring re", [z.real for z in ev], [-1.5 * (a + b)] * 2 + [0])
    near("ring im", sorted(z.imag for z in ev), [-im, 0, im])
    near("J12", (1 / 3) * Q[0, 1] - (1 / 3) * Q[1, 0], (a - b) / 3)
Q = Qm(3, {(0, 1): 1.0, (1, 2): 1.0, (2, 0): 1.0})
for t in (0.4, 2.0, 3.7):
    near("p1(t)", expm(Q * t)[0, 0], 1 / 3 + 2 / 3 * math.exp(-1.5 * t) * math.cos(math.sqrt(3) / 2 * t))
N, ev = 20, np.exp(2j * np.pi / 20) - 1
near("N ring eig", min(abs(np.linalg.eigvals(Qm(N, {(i, (i + 1) % N): 1.0 for i in range(N)})) - ev)), 0)
per = 2 * math.pi / ev.imag
ok("period ~20", abs(per - 20.3) < 0.1)
ok("decay ~0.37", abs(math.exp(ev.real * per) - 0.37) < 0.005)

# 演習B3：3成分の式と二乗和
Q = Qm(3, {(0, 1): 1.3, (1, 2): 1.3, (2, 0): 1.3})
for t in (0.1, 0.9, 2.5):
    p = expm(Q * t)[0]
    f = [1 / 3 + 2 / 3 * math.exp(-1.95 * t) * math.cos(math.sqrt(3) / 2 * 1.3 * t - 2 * math.pi * j / 3) for j in range(3)]
    near("B3 p", p, f)
    near("B3 sumsq", np.sum((p - 1 / 3) ** 2), 2 / 3 * math.exp(-3.9 * t))
    phi = lambda u: u * math.log(u) - u + 1
    dD = -1.3 * sum(p[(i + 1) % 3] * phi(p[i] / p[(i + 1) % 3]) for i in range(3))
    near("B3 dD", dD, float(np.sum((p @ Q) * np.log(3 * p))))

# 演習B5：±1, ±2 の跳び。打ち切った大きな行列で分散と4次キュムラント
a5, b5, L = 0.7, 0.3, 60
r5 = {}
for i in range(2 * L + 1):
    for r, w in ((1, a5), (-1, a5), (2, b5), (-2, b5)):
        if 0 <= i + r <= 2 * L:
            r5[(i, i + r)] = w
p = expm(Qm(2 * L + 1, r5) * 2.0)[L]
x = np.arange(-L, L + 1)
m2, m4 = p @ x ** 2, p @ x ** 4
near("B5 var", m2, (2 * a5 + 8 * b5) * 2.0, 1e-8)
near("B5 k4", m4 - 3 * m2 ** 2, (2 * a5 + 32 * b5) * 2.0, 1e-6)

# C3(3)：密度の比 p_F/π と 2√z/(1+z)·exp{Ω(I-I_F)}
for Om in (1000, 100000):
    n = int(Om + 2 * Om ** 0.75)
    z = n / Om
    lhs = gamma.logpdf(n + Om, 4 * Om, scale=0.5) - poisson.logpmf(n, Om)
    rhs = math.log(2 * math.sqrt(z) / (1 + z)) + Om * (z * math.log(z) - z + 1 - 2 * (z - 1) + 4 * math.log((z + 1) / 2))
    near("C3 ratio", lhs, rhs, 2e-2 if Om == 1000 else 1e-3)

# 2.5節の固有値、例の指数の差
near("eig im", max(z.imag for z in np.linalg.eigvals(Qm(3, {(0, 1): 1.0, (1, 2): 1.0, (2, 0): 0.01}))), 0.0999, 1e-4)
dS = (math.log(10) - 1 + 0.1) - 0.2 * (9 - 2 * math.log(5.5))
near("SIS diff", dS, 0.285, 1e-3)
ok("SIS ratio", abs(math.exp(100 * dS) / 2e12 - 1) < 0.2)

# 緩やかな 1→2→3→1
Q = Qm(3, {(0, 1): 1.0, (1, 2): 1.0, (2, 0): 0.01})
pi = stat(Q)
ev = np.linalg.eigvals(Q)
g = min(-z.real for z in ev if abs(z) > 1e-9)
near("gap", g, 1.005)
p3 = expm(Q * 3)[0]
nrm = lambda v: math.sqrt(np.sum(v ** 2 / pi))
ratio = nrm(p3 - pi) / (math.exp(-g * 3) * nrm(np.array([1, 0, 0]) - pi))
print("ratio", ratio)
ok("ratio ~3.1", abs(ratio - 3.1) < 0.05)
p2max = max(expm(Q * t)[0, 1] for t in np.linspace(0, 5, 501))
print("p2max", p2max, "pi2", pi[1])
ok("p2 max ~0.37", abs(p2max - 0.37) < 0.01)

# --- 出生死滅（打ち切った大きな行列の零空間で確かめる） ---
M = 120
Qb = Qm(M, {**{(n, n + 1): 10.0 for n in range(M - 1)}, **{(n, n - 1): 0.5 * n for n in range(1, M)}})
near("poisson", stat(Qb)[:60], poisson.pmf(np.arange(60), 20), 1e-10)
ok("e^-20", abs(math.exp(-20) - 2.06e-9) < 0.01e-9 and abs(0.1353 ** 10 - 2.06e-9) < 0.05e-9)
ok("sd", abs(math.sqrt(20) - 4.5) < 0.05)
near("birth n^2 mean", sum(1 / n ** 2 for n in range(1, 200000)), 1.64493, 1e-4)

# --- パウラの反例 ---
w = {1: 1, -1: 1, 2: -1 / 16, -2: -1 / 16}
Mk = lambda k, w: sum(v * r ** k for r, v in w.items())
near("signed", [Mk(2, w), Mk(4, w), Mk(6, w)], [1.5, 0, -6])
w = {1: 1, -1: 1}
near("odd", [Mk(2, w), Mk(3, w), Mk(4, w)], [2, 0, 2])

# --- 拡散近似 ---
for nbar in (20, 200):
    a = 4 * nbar
    f = lambda x: gamma.pdf(x + nbar, a, scale=0.5)
    lo, hi = -nbar, 6 * nbar
    mom = [quad(lambda x: f(x) * (x - nbar) ** j, lo, hi, points=[nbar], limit=400)[0] for j in range(5)]
    near("norm", mom[0], 1, 1e-6)
    near("k1", mom[1] / nbar, 0, 1e-6)
    near("k2", mom[2] / nbar, 1, 1e-6)
    near("k3", mom[3] / nbar, 1, 1e-5)
    near("k4", (mom[4] - 3 * mom[2] ** 2) / nbar, 1.5, 1e-3)
    # 定常の式（流れ0）を数値微分で
    for x in (nbar / 2, nbar, 2 * nbar):
        h = 1e-4
        flux = (nbar - x) * f(x) - 0.5 * ((nbar + x + h) * f(x + h) - (nbar + x - h) * f(x - h)) / (2 * h)
        ok("flux0", abs(flux) < 1e-5 * f(x) * nbar)
    row = []
    for z in (0, 0.5, 1, 1.5, 2, 3):
        n = int(z * nbar)
        row.append(math.exp(gamma.logpdf(n + nbar, a, scale=0.5) - poisson.logpmf(n, nbar)))
    print(nbar, ["%.3g" % v for v in row])
    expect = [17, 1.00, 1.00, 1.00, 1.11, 3.4] if nbar == 20 else [3e18, 1.6, 1.00, 1.14, 4.8, 8e5]
    for v, ex in zip(row, expect):
        ok(f"table {nbar} {ex}", abs(v / ex - 1) < 0.07)
ok("neg prob", gamma.cdf(20, 80, scale=0.5) > 0)
I = lambda z: z * math.log(z) - z + 1
IF = lambda z: 2 * (z - 1) - 4 * math.log((z + 1) / 2)
for z in (0.01, 0.3, 0.9, 1.2, 2, 5):
    ok("IF<I", IF(z) < I(z))
for u in (1e-2, -1e-2):
    near("u^4/48", (I(1 + u) - IF(1 + u)) / u ** 4, 1 / 48, 1e-3)
# Gamma・ポアソンの対数の漸近
for z in (0.5, 2.0):
    Om = 20000
    near("rate F", -gamma.logpdf(Om * z + Om, 4 * Om, scale=0.5) / Om, IF(z), 1e-3)
    near("rate P", -poisson.logpmf(int(Om * z), Om) / Om, I(z), 1e-3)
# C3: 一般の f
Lf = lambda z: 0.7 * (z - 1) + 0.4 * (z - 1) ** 2
for u in (0.02, -0.02):
    d = quad(lambda z: Lf(z) - 2 * math.tanh(Lf(z) / 2), 1, 1 + u, epsabs=1e-16, epsrel=1e-13)[0]
    near("C3", d / u ** 4, 0.7 ** 3 / 48, 0.02 * 0.7 ** 3 / 48 + 2e-3)

# --- 演習 ---
# A1
Q = Qm(2, {(0, 1): 200, (1, 0): 300})
near("A1 pi", stat(Q), [0.6, 0.4])
near("A1 p", round(expm(Q * 2e-3)[0, 1], 3), 0.253)
# A2
Q = Qm(3, {(0, 1): 2, (1, 0): 1, (1, 2): 1, (2, 1): 1, (2, 0): 1, (0, 2): 1})
pi = stat(Q)
near("A2 pi", pi, np.array([3, 5, 4.0]) / 12)
J = lambda i, j: pi[i] * Q[i, j] - pi[j] * Q[j, i]
near("A2 J", [J(0, 1), J(1, 2), J(2, 0)], [1 / 12] * 3)
# A3
Q = Qm(2, {(0, 1): 1, (1, 0): 3})
h = 1e-6
p0 = np.array([.5, .5])
pi = stat(Q)
d = (kl(p0 @ expm(Q * h), pi) - kl(p0, pi)) / h
near("A3 pi", pi, [.75, .25])
near("A3 dD", d, -math.log(3), 1e-4)
near("A3 p", p0 @ expm(Q * 0.3), [0.75 - 0.25 * math.exp(-1.2), 0.25 + 0.25 * math.exp(-1.2)])
# A4
lam, mu, M = 1.3, 1.0, 200
Q = Qm(M, {**{(n, n + 1): lam for n in range(M - 1)}, **{(n, n - 1): mu * min(n, 2) for n in range(1, M)}})
rho = lam / (2 * mu)
p0v = (1 - rho) / (1 + rho)
near("A4", stat(Q)[:10], [p0v] + [2 * p0v * rho ** n for n in range(1, 10)])
# B1
N, w = 6, 0.7
Q = Qm(N + 1, {**{(n, n + 1): w * (N - n) for n in range(N)}, **{(n, n - 1): w * n for n in range(1, N + 1)}})
near("B1 pi", stat(Q), binom.pmf(np.arange(N + 1), N, .5))
t = 0.9
q = (1 + math.exp(-2 * w * t)) / 2
pt = expm(Q * t)[N]
near("B1 dist", pt, binom.pmf(np.arange(N + 1), N, q))
near("B1 D", kl(pt, stat(Q)), N * kl([q, 1 - q], [.5, .5]))
# B2
a, b, r, M = 1.0, 2.5, 1.7, 200
Q = Qm(M, {**{(n, n + 1): a * (n + r) for n in range(M - 1)}, **{(n, n - 1): b * n for n in range(1, M)}})
pi = stat(Q)
rho = a / b
nb = [(1 - rho) ** r]
for n in range(1, 20):
    nb.append(nb[-1] * rho * (n - 1 + r) / n)
near("B2 pi", pi[:20], nb)
near("B2 mean", np.arange(M) @ pi, r * a / (b - a))
# B4
al, a, b = 200.0, 100.0, 20.0
S2 = np.array([[-(al + a), a], [b, -b]])
root = np.sort(np.roots([1, al + a + b, al * b]) * -1)
mu1, mu2 = root
near("B4 roots", [mu1, mu2], [160 - 146.97, 160 + 146.97], 0.01)
c1 = (mu2 - al) / (mu2 - mu1)
for t in (0.001, 0.02, 0.2):
    near("B4 S", (expm(S2 * t) @ np.ones(2))[0], c1 * math.exp(-mu1 * t) + (1 - c1) * math.exp(-mu2 * t))
near("B4 c", [c1, 1 - c1], [0.364, 0.636], 5e-4)
near("B4 mean", np.linalg.solve(-S2, np.ones(2))[0], (1 + a / b) / al)
near("B4 m2", (1 + a / b) / al, 0.03)
# D1 分散/平均^2
m1 = c1 / mu1 + (1 - c1) / mu2
m2 = 2 * (c1 / mu1 ** 2 + (1 - c1) / mu2 ** 2)
ok("D1 cv2", abs((m2 - m1 ** 2) / m1 ** 2 - 3.8) < 0.05)
# C2 星型
al, be = [1.0, 2.0, 0.5], [3.0, 1.0, 2.0]
Q = Qm(4, {**{(0, i + 1): al[i] for i in range(3)}, **{(i + 1, 0): be[i] for i in range(3)}})
v = np.array([1] + [al[i] / be[i] for i in range(3)])
near("C2 star", stat(Q), v / v.sum())
# C1(2)
Q = Qm(4, {(0, 1): 1, (1, 0): 2, (1, 2): 3, (2, 1): 1, (2, 3): 1, (3, 2): 2})
pi = stat(Q)
g = min(-z.real for z in np.linalg.eigvals(Q) if abs(z) > 1e-9)
p0 = np.array([1.0, 0, 0, 0])
for t in (0.2, 1, 3):
    ok("C1 chi", np.sum((p0 @ expm(Q * t) - pi) ** 2 / pi) <= math.exp(-2 * g * t) * np.sum((p0 - pi) ** 2 / pi) + 1e-12)

if FAIL:
    print("FAILED", len(FAIL))
    sys.exit(1)
print("PASS")
