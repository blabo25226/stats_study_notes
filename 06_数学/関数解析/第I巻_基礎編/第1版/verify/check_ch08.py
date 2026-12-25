"""第8章（コンパクト作用素）の本文と演習の解答の検算と、図の作成。

使い方:
    PYTHONIOENCODING=utf-8 python check_ch08.py          # 検算（不一致なら非0で終了）。図 ../figs/ch08_decay.pdf も作る

乱数は使わない。有限次元の行列による計算は、無限次元の主張の証明ではない。証明は本文にある。
"""
import math
import sys
from fractions import Fraction as Fr
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy
from scipy.integrate import quad
from scipy.optimize import brentq

HERE = Path(__file__).resolve().parent
TEX = HERE.parent / "parts"
FIGS = HERE.parent / "figs"
BODY = (TEX / "ch08.tex").read_text(encoding="utf-8")
PI = np.pi


def ok(name):
    print(f"ok  {name}")


def close(a, b, tol=1e-10):
    # 相対誤差（比べる値が 0 のときだけ絶対誤差）
    assert abs(a - b) <= tol * (abs(b) if b else 1.0), (a, b)


def mid(N):
    h = 1.0 / N
    return h, (np.arange(N) + 0.5) * h


def eig_desc(M):
    return np.linalg.eigvalsh(M)[::-1]


# ---------- 中点則の固有値（命題 prop:08-midpoint、表 tab:08-mid） ----------
table = {}
for N in (100, 200, 400, 800):
    h, x = mid(N)
    ev = eig_desc(h * np.minimum.outer(x, x))
    n = np.arange(1, N + 1)
    formula = h**2 / (4 * np.sin((n - 0.5) * PI * h / 2) ** 2)
    assert np.max(np.abs(ev - formula)) < 1e-13
    exact = 1 / ((n - 0.5) ** 2 * PI**2)
    ratio = ev / exact
    t = (n - 0.5) * PI * h / 2
    assert np.allclose(ratio, (t / np.sin(t)) ** 2, rtol=1e-6)
    table[N] = [ratio[0], ratio[9], ratio[49], ratio[N - 1]]
for N, r in table.items():
    row = f"{N} & " + " & ".join(f"{v:.4f}" for v in r)
    assert row in BODY, row
assert abs(table[800][3] - PI**2 / 4) < 0.01
ok("中点則の固有値の式と表")

# ---------- グリーン核 G=min(1-max)：固有値、HS、トレース ----------
h, x = mid(1600)
G = np.minimum.outer(x, x) * (1 - np.maximum.outer(x, x))
assert np.allclose(G, np.minimum.outer(x, x) - np.outer(x, x))
ev = eig_desc(h * G)
for n in range(1, 8):
    close(ev[n - 1], 1 / (n * PI) ** 2, 1e-4)
close(2 * quad(lambda y: (1 - y) ** 2 * y**3 / 3, 0, 1)[0], 1 / 90)
close(quad(lambda x: x * (1 - x), 0, 1)[0], 1 / 6)
close(sum(1 / (k * PI) ** 2 for k in range(1, 200001)) + 1 / (PI**2 * 200000.5), 1 / 6, 1e-9)
close(sum(1 / (k * PI) ** 4 for k in range(1, 2000)), 1 / 90, 1e-9)
B = (x[None, :] > x[:, None]).astype(float) - x[None, :]  # b(t,x)
assert np.max(np.abs(h * B.T @ B - G)) < 2 * h
ok("グリーン核：固有値、HS^2=1/90、トレース 1/6、G=B*B")

# ---------- Volterra：V^n のノルムの評価、(lambda-V)u=1 ----------
h, x = mid(600)
V = h * (np.tril(np.ones((600, 600)), -1) + 0.5 * np.eye(600))
P = np.eye(600)
for n in range(1, 8):
    P = P @ V
    assert np.linalg.norm(P, 2) <= 1 / math.factorial(n - 1) + 1e-9
for lam in (0.5, -1.0, 2.0):
    u = np.exp(x / lam) / lam
    assert np.max(np.abs(lam * u - V @ u - 1)) < 1e-4
sv = np.linalg.svd(V, compute_uv=False)
for n in range(1, 6):
    close(sv[n - 1], 2 / ((2 * n - 1) * PI), 1e-4)
close(sum(4 / ((2 * n - 1) * PI) ** 2 for n in range(1, 10**6)), 0.5, 1e-6)
ok("Volterra：||V^n||、解 e^{x/lambda}/lambda、特異値 2/((2n-1)pi)、HS^2=1/2")

# ---------- 例題 reidai:08-alt、演習 A5、B2、B3 ----------
h, x = mid(400)
one = np.ones_like(x)
K = h * np.outer(x, one)                 # Ku = x * int u
assert np.linalg.matrix_rank(np.eye(400) - 2 * K, tol=1e-9) == 399
assert np.allclose((np.eye(400) - 2 * K) @ x, 0, atol=1e-12)
f = np.cos(PI * x)                       # int f = 0
assert np.allclose((np.eye(400) - 2 * K) @ (f + 3 * x), f, atol=1e-10)
Ky = h * np.outer(one, x)                # Ku = int y u
assert np.allclose((np.eye(400) - 2 * Ky) @ x, x - 2 * (h * np.sum(x * x)), atol=1e-12)
m = 400
h2 = 2 * PI / m
t = (np.arange(m) + 0.5) * h2
C = h2 * np.cos(np.subtract.outer(t, t))
assert np.allclose(C @ C, PI * C, atol=1e-9)
mu = 0.2
assert np.allclose((np.eye(m) - mu * C) @ (np.eye(m) + mu / (1 - PI * mu) * C), np.eye(m), atol=1e-9)
N_ = h2 * np.outer(np.sin(t), np.cos(t))
assert np.max(np.abs(N_ @ N_)) < 1e-10
close(np.linalg.norm(N_, 2), PI, 1e-9)
ok("可解条件の例題、演習 B2、B3")

# ---------- 演習 A2、A3、C1 ----------
h, x = mid(1000)
S = h * np.add.outer(x, x)
ev = np.sort(np.linalg.eigvalsh(S))
close(ev[-1], 0.5 + 1 / 3**0.5, 1e-5)
close(ev[0], 0.5 - 1 / 3**0.5, 1e-5)
close(np.sum(S**2), 7 / 6, 1e-5)
close(np.trace(S), 1.0, 1e-9)
assert Fr(1, 2) ** 2 * 2 + 2 * Fr(1, 3) == Fr(7, 6)
n = 30
T = np.zeros((n + 1, n))
for k in range(n):
    T[k + 1, k] = 1 / (k + 1)
assert np.allclose(np.linalg.svd(T, compute_uv=False), 1 / np.arange(1, n + 1))
A = np.array([[0.0, 1], [0, 0]])
close(np.trace(A @ A.T), np.trace(A.T @ A))
ok("演習 A2、A3、C1")

# ---------- 反例 cex:08-trace：並べ替えで log 2 ----------
m = 10**5
H = lambda k: math.fsum(1 / j for j in range(1, k + 1))
close(H(2 * m) - H(m), math.log(2), 1e-5)
e = np.array([[0.0, 1], [1, 0]])
Q = np.array([[1.0, 1], [1, -1]]) / 2**0.5
assert np.allclose(Q.T @ e @ Q, np.diag([1, -1]))
ok("基底の順で値が変わる例")

# ---------- 演習 B4：固有値の交互性 ----------
for k in range(2, 50):
    g = lambda j: 1 / (j * PI) ** 2
    mm = 1 / ((k - 0.5) * PI) ** 2
    assert g(k) <= mm <= g(k - 1)
ok("演習 B4")

# ---------- 演習 C5、B1、B5 ----------
close(quad(lambda s: (s * (1 - s)) ** 2, 0, 1)[0], 1 / 30)
close(quad(lambda s: (1 - 2 * s) ** 2, 0, 1)[0], 1 / 3)
assert 1 / 30 <= 1 / (3 * PI**2)
close(sum(1 / (2 * n - 1) ** 2 for n in range(1, 10**6)), PI**2 / 8, 1e-6)
ok("演習 B1、C5")

# ---------- 演習 D1：exp(-|x-y|) ----------
F = lambda w: (w * w - 1) * math.sin(w) - 2 * w * math.cos(w)
ws = np.linspace(0.05, 1300, 650000)
vals = (ws * ws - 1) * np.sin(ws) - 2 * ws * np.cos(ws)
roots = [brentq(F, ws[i], ws[i + 1]) for i in np.nonzero(np.sign(vals[:-1]) != np.sign(vals[1:]))[0]]
lam = 2 / (1 + np.array(roots) ** 2)
within = {}
for N in (100, 200, 400):
    h, x = mid(N)
    ev = eig_desc(h * np.exp(-np.abs(np.subtract.outer(x, x))))
    assert ev[-1] > 0
    rel = np.abs(ev / lam[: N] - 1)
    bad = np.nonzero(rel > 0.01)[0]
    within[N] = int(bad[0]) if len(bad) else N
    print(f"    D1: N={N} 相対誤差1%以内の番号 n<={within[N]}, 最後の比 {ev[-1] / lam[N - 1]:.3f}")
assert within[400] == 44, within
assert within[100] < within[200] < within[400]
assert lam[0] < 2 and abs(roots[49] - 49 * PI) < 0.02
h, x = mid(400)
gev = eig_desc(h * np.exp(-np.subtract.outer(x, x) ** 2))
assert abs(gev[9]) < 1e-13 and abs(gev[15]) < 1e-15
print("    ガウス核の固有値 n=1..12:", " ".join(f"{v:.1e}" for v in gev[:12]))
ok("演習 D1、ガウス核の丸め誤差の水準")

# ---------- 演習 D2 ----------
om = lambda n: (n - 0.5) * PI
coef = lambda n: math.sqrt(2) * (-om(n) ** -2 + 2 * om(n) ** -3 * math.sin(om(n)))
for n in range(1, 8):
    close(quad(lambda s: s * (1 - s) * math.sqrt(2) * math.cos(om(n) * s), 0, 1)[0], coef(n), 1e-10)
ns = np.arange(1, 4001)
c = np.array([coef(k) for k in ns])
tail = np.concatenate([np.cumsum((c**2)[::-1])[::-1][1:], [0.0]])
best = {}
for d in (1e-2, 1e-3, 1e-4):
    err2 = tail + (d * (ns - 0.5) * PI) ** 2  # 最悪の場合 m=n
    i = int(np.argmin(err2[:2000]))
    best[d] = (int(ns[i]), float(err2[i] ** 0.5))
    print(f"    D2: delta={d:g} 最良の n={best[d][0]}, 誤差={best[d][1]:.3e}")
slope_n = math.log(best[1e-4][0] / best[1e-2][0]) / math.log(100)
slope_e = math.log(best[1e-2][1] / best[1e-4][1]) / math.log(100)
print(f"    D2: 指数 n: {slope_n:.2f}（予想 0.40）, 誤差: {slope_e:.2f}（予想 0.60）")
assert abs(slope_n - 0.4) < 0.1 and abs(slope_e - 0.6) < 0.1
assert [best[d][0] for d in (1e-2, 1e-3, 1e-4)] == [2, 4, 10]
assert [f"{best[d][1]:.2e}" for d in (1e-2, 1e-3, 1e-4)] == ["5.29e-02", "1.47e-02", "3.95e-03"]
assert (f"{slope_n:.2f}", f"{slope_e:.2f}") == ("0.35", "0.56")
ok("演習 D2")

# ---------- 本文の補足の例：連鎖、特異値、共鳴、指数、尾部の評価 ----------
A3 = np.array([[0.0, 1, 0], [0, 0, 0], [0, 0, 1]])
assert [3 - np.linalg.matrix_rank(np.linalg.matrix_power(A3, k)) for k in (1, 2, 3)] == [1, 2, 2]
T2 = np.array([[1.0, 1], [0, 1]])
close(np.linalg.svd(T2, compute_uv=False)[0], (1 + 5**0.5) / 2)
close(np.linalg.svd(T2, compute_uv=False)[1], (5**0.5 - 1) / 2)
assert np.allclose(T2.T @ T2, [[1, 1], [1, 2]])
for n in range(1, 7):
    coefficient = quad(lambda s: math.sqrt(2) * math.sin(n * PI * s), 0, 1)[0]
    assert abs(coefficient - math.sqrt(2) * (1 - (-1) ** n) / (n * PI)) < 1e-12
S = np.zeros((9, 8))
S[1:, :] = np.eye(8)
F = np.zeros((9, 8))
F[2, 1] = -1
x = np.arange(1.0, 9)
assert np.allclose((S + F) @ x, [0, 1, 0, 3, 4, 5, 6, 7, 8])
assert np.linalg.matrix_rank(S + F) == 7
# 尾部の評価：sum k^2|y_k|^2 = 1 の具体的な列で、sum_{k>n}|y_k|^2 <= 1/(n+1)^2
k = np.arange(1.0, 2001)
for n in range(1, 30):
    spike = np.zeros_like(k)
    spike[n] = 1 / (n + 1)          # e_{n+1}/(n+1)：等号になる列
    for y in (spike, k**-2.0, k**-1.6, np.where(k > n, k**-3.0, 0.0)):
        y = y / math.sqrt(np.sum((k * y) ** 2))
        assert np.sum(y[n:] ** 2) <= (1 + 1e-12) / (n + 1) ** 2
    close(np.sum(spike[n:] ** 2), 1 / (n + 1) ** 2)
h, x = mid(2000)
u = np.cos(3 * x) + x**2
E = np.exp(-np.abs(np.subtract.outer(x, x)))
g = h * E @ u
dg = h * (-E * np.sign(np.subtract.outer(x, x))) @ u
rhs = np.cumsum(g - 2 * u) * h
assert np.max(np.abs((dg - dg[0]) - (rhs - rhs[0]))) < 1e-2
lam_ = 0.7
w = np.cos(t) / math.sqrt(PI)
img = w / lam_ + N_ @ w / lam_**2
close(h2 * np.sum(img**2), lam_**-2 + PI**2 * lam_**-4, 1e-9)
ok("本文の補足の例")

# ---------- 図 ----------
FIGS.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 9})
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 2.7))
n = np.arange(1, 401)
a1.loglog(n, 1 / ((n - 0.5) ** 2 * PI**2), color="black", lw=1.2, label="exact")
for N, st in ((100, "--"), (400, ":")):
    h, x = mid(N)
    a1.loglog(np.arange(1, N + 1), eig_desc(h * np.minimum.outer(x, x)), st, lw=1.5, label=f"midpoint N={N}")
a1.set_xlabel("n")
a1.set_title("kernel min(x,y)")
a1.legend(frameon=False)
a2.semilogy(np.arange(1, 19), np.abs(gev[:18]), "o-", ms=3, color="black")
a2.set_xlabel("n")
a2.set_title("kernel exp(-(x-y)^2), N=400")
a2.axhline(1e-16, color="gray", ls="--", lw=0.8)
fig.tight_layout()
fig.savefig(FIGS / "ch08_decay.pdf", metadata={"CreationDate": None})
ok("図 figs/ch08_decay.pdf")

print(f"Python {sys.version.split()[0]}, NumPy {np.__version__}, SciPy {scipy.__version__}")
print("all checks passed")
