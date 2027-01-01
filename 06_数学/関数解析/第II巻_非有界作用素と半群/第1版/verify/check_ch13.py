"""第13章（C0半群）の数値・有限の反例・恒等式の検算と、図 figs/ch13_euler.pdf の作成。

乱数は使わない。不一致があれば assert で止まり、非0で終了する。

数値実験（13.13節）の合否の基準。実行する前に次のように固定した。
  A_h: (0,1) のディリクレ条件の離散ラプラシアン、h=1/(N+1)、N=19,39,79。
  u0(x)=x(1-x)、時刻 t=0.1、ノルムは ||v||_h=(h*sum v^2)^(1/2)。
  (B1) 後退オイラーの誤差 E(n)=||(I-tA_h/n)^{-n}u0 - e^{tA_h}u0||_h について、
       n=20,40,80,160 で E(n)/E(2n) が 1.6 以上 2.4 以下。
  (B2) すべての N と n=1,10,20,...,320 で E(n) <= 3 t^2 ||A_h^2 u0||_h/(2n)。
  (B3) 同じ範囲で後退オイラーの像のノルムが ||u0||_h 以下。
  (F1) 前進オイラー、時間刻み dt=r h^2。r=0.45, 0.50 では像のノルムが ||u0||_h 以下。
  (F2) N=19、r=0.501 でも像のノルムは ||u0||_h 以下
       （安定の限界は r=1/(2cos^2(pi h/2))=0.5031... であり、0.5 ではない）。
  (F3) r=0.55 では、どの N でも像のノルムが ||u0||_h の10倍を超える。
前進オイラーは dt=r h^2 とし、n=ceil(t/dt) 回繰り返す（最後の時刻は t 以上）。

実行後に変えた点（基準を結果の後で直したので、本文にもそう書く）。
  1回目の実行では dt=t/n（n=ceil(t/(r h^2))）としていた。この実装では r=0.501 の
  実際の比が 0.5 になり F2 を試せていなかったので、dt=r h^2 に直した。
  同じ1回目の実行で、N=19、r=0.55（実際の比は0.548）の像は約6.1倍で、F3（10倍超）を
  満たさなかった。dt=r h^2 に直した2回目は約10.1倍で、F3 をわずかに超えた。
  基準の数値は変えていない。実装を結果の後で直したことは本文にも書く。
"""
import pathlib

import numpy as np
from scipy.integrate import quad
from scipy.linalg import expm

FIGS = pathlib.Path(__file__).resolve().parent.parent / "figs"
FIGS.mkdir(exist_ok=True)


def close(a, b, tol=1e-9):
    assert np.allclose(a, b, rtol=tol, atol=tol), (a, b)


# ---------- 熱核のラプラス変換 ----------
def heat(t, x):
    return np.exp(-x * x / (4 * t)) / np.sqrt(4 * np.pi * t)


for lam in (0.5, 2.0, 7.0):
    for x in (0.0, 0.3, 2.0):
        v, _ = quad(lambda s: 2 * np.exp(-lam * s * s) * heat(s * s, x) * s, 0, np.inf, limit=200)
        close(v, np.exp(-np.sqrt(lam) * abs(x)) / (2 * np.sqrt(lam)), 1e-7)
    for xi in (0.0, 1.0, 3.0):
        v, _ = quad(lambda y: np.exp(-np.sqrt(lam) * y) * np.cos(xi * y) / np.sqrt(lam), 0, np.inf, limit=400)
        close(v, 1 / (lam + xi * xi), 1e-8)

# ---------- レゾルベントの冪とラプラス積分（行列） ----------
B = np.array([[-1.0, 4.0], [0.0, -1.0]])
lam = 0.7
R = np.linalg.inv(lam * np.eye(2) - B)
fact = 1.0
for n in range(1, 5):
    for i in range(2):
        for j in range(2):
            v, _ = quad(lambda s: s ** (n - 1) / fact * np.exp(-lam * s) * expm(s * B)[i, j], 0, 60, limit=300)
            close(v, np.linalg.matrix_power(R, n)[i, j], 1e-7)
    fact *= n

# ---------- 過渡的な増大 ----------
for t in (0.5, 1.0, 3.0):
    close(expm(t * B), np.exp(-t) * np.array([[1, 4 * t], [0, 1]]))
    assert np.linalg.norm(expm(t * B), 2) >= 4 * t * np.exp(-t)
assert np.linalg.norm(expm(B), 2) >= 4 / np.e > 1

# ---------- e^A e^B と e^{A+B} ----------
a = np.array([[0.0, 1], [0, 0]])
b = np.array([[0.0, 0], [1, 0]])
close(expm(a) @ expm(b), [[2, 1], [1, 1]])
close(expm(a + b), [[np.cosh(1), np.sinh(1)], [np.sinh(1), np.cosh(1)]])
# 可換でないのに e^A=e^B=e^{A+B}=I となる例（t=1 では等しいが、t=0.5 では等しくない）
a = np.array([[0, 0], [0, 2j * np.pi]])
b = np.array([[0, 1], [0, 2j * np.pi]])
assert np.abs(a @ b - b @ a).max() > 6
for m in (a, b, a + b):
    close(expm(m), np.eye(2), 1e-9)
assert np.abs(expm(0.5 * (a + b)) - expm(0.5 * a) @ expm(0.5 * b)).max() > 0.1

# ---------- 最大値の原理は消散性の必要条件ではない ----------
Q = np.array([[-1, -0.5], [-0.5, -1]])
close(Q @ np.array([1.0, -3.0]), [0.5, 2.5])
for t in (0.1, 0.5, 1.0, 3.0):
    assert np.abs(expm(t * Q)).sum(axis=1).max() < 1

# ---------- 完備でない空間の例の下界 e^{-2}/t ----------
for t in np.linspace(0.001, 1.0, 997):
    k = int(np.ceil(1 / t - 1e-12))
    assert t * k * k * np.exp(-k * t) >= np.exp(-2) / t * (1 - 1e-9)

# ---------- 例題（ロビン条件）の増大度 alpha^2 ----------
# (0,L) を格子で区切り、2次形式 -alpha|u(0)|^2-||u'||^2 を離散化した最大固有値
from scipy.linalg import eigh_tridiagonal

for alpha in (-1.0, -2.0):
    gap = []
    for h in (0.02, 0.01):
        n = int(round(12 / h))
        w = np.full(n, h)
        w[0] = h / 2  # 端の質量
        d = np.full(n, -2 / h)
        d[0] = -1 / h - alpha
        e = np.full(n - 1, 1 / h)
        top = eigh_tridiagonal(d / w, e / np.sqrt(w[:-1] * w[1:]), eigvals_only=True,
                               select="i", select_range=(n - 1, n - 1))[0]
        gap.append(abs(top - alpha ** 2))
    print(f"robin alpha={alpha}: |top eig - alpha^2| =", ["%.2e" % g for g in gap])
    assert gap[1] < 1e-3 and gap[1] < 0.3 * gap[0]

# ---------- n=1 の評価だけでは足りない例 ----------
for lam in (0.1, 1.0, 10.0):
    for k in (1, 3, 10, 100):
        A = np.array([[1j * k, k], [0, 1j * k]])
        R = np.linalg.inv(lam * np.eye(2) - A)
        assert np.linalg.norm(R, 2) <= 1.5 / lam + 1e-12
        for t in (0.01, 1.0):
            assert np.linalg.norm(expm(t * A), 2) >= t * k - 1e-9
# lambda^n ||R^n|| は n とともに増える（k を n ごとに選ぶ）
for n in (4, 16, 64, 256):
    lam = 1.0
    k = lam / np.sqrt(n)
    val = n * k * lam ** n / (lam ** 2 + k ** 2) ** ((n + 1) / 2)
    close(val, np.sqrt(n) / (1 + 1 / n) ** ((n + 1) / 2))
    assert val > 0.5 * np.sqrt(n)
# k は自然数なので、lambda を大きくとって k=lambda/sqrt(n) を自然数にする
for n in (4, 16, 64):
    k = 5
    lam = k * np.sqrt(n)
    R = np.linalg.inv(lam * np.eye(2) - np.array([[1j * k, k], [0, 1j * k]]))
    assert lam ** n * np.linalg.norm(np.linalg.matrix_power(R, n), 2) >= np.sqrt(n) / (1 + 1 / n) ** ((n + 1) / 2)

# ---------- 増大度1、スペクトル上界0 の例 ----------
prev = 0.0
for k in (10, 100, 1000):
    t = 1.0
    N = np.eye(k, k=1)
    v = np.ones(k) / np.sqrt(k)
    w = v.copy()
    term = v.copy()
    for j in range(1, 40):
        term = t / j * (N @ term)
        w = w + term
    r = np.linalg.norm(w)
    assert prev < r <= np.exp(t) + 1e-12
    prev = r
assert prev > np.exp(1.0) - 0.01
for k in (5, 40):
    for z in (2.0, 2.0j + k * 1j, -3 + 1j):
        M = (z - 1j * k) * np.eye(k) - np.eye(k, k=1)
        if abs(z - 1j * k) >= 2:
            assert np.linalg.norm(np.linalg.inv(M), 2) <= 1 + 1e-12
    # lambda = ik + eps でレゾルベントは大きい
    assert np.linalg.norm(np.linalg.inv(0.5 * np.eye(k) - np.eye(k, k=1)), 2) >= 2.0 ** k / 1.0001
    # 本文の点 ik+3/4 では、右上の成分が (4/3)^k
    Rk = np.linalg.inv(0.75 * np.eye(k) - np.eye(k, k=1))
    close(Rk[0, -1], (4 / 3) ** k, 1e-9)
    assert np.linalg.norm(Rk, 2) >= (4 / 3) ** k * (1 - 1e-12)

# ---------- 演習の行列 ----------
J = np.array([[0.0, 1], [-1, 0]])
for t in (0.3, 2.0):
    close(expm(t * J), [[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]])
lam = 1.3
close(np.linalg.inv(lam * np.eye(2) - J), np.array([[lam, 1], [-1, lam]]) / (lam ** 2 + 1))
for k in (1, 7):
    for alpha in (0.0, 0.5, 2.0):
        A = np.array([[1j * k, k ** alpha], [0, 1j * k]])
        t = 0.8
        close(expm(t * A), np.exp(1j * k * t) * np.array([[1, t * k ** alpha], [0, 1]]))

# ---------- 演習：lambda*||R(lambda,A)|| が有界なのは alpha<=1 ----------
def ratio_sup(alpha, k):
    """第 k ブロックの lambda*||(lambda-A_k)^{-1}|| の lambda>0 での最大（格子の上）"""
    lams = k * np.logspace(-2, 2, 201)
    return max(l * np.linalg.norm(np.array([[1, k ** alpha / (l - 1j * k)], [0, 1]]) / (l - 1j * k), 2) for l in lams)


for alpha in (-1.0, 0.0, 0.5, 1.0):
    assert max(ratio_sup(alpha, k) for k in (1, 10, 100, 1000)) <= 1.5
for alpha in (1.2, 1.5):
    s = [ratio_sup(alpha, k) for k in (10, 100, 1000, 10000)]
    assert all(q >= p * 1.1 for p, q in zip(s, s[1:])), (alpha, s)
    assert s[-1] >= 10000 ** (alpha - 1) / 2

# ---------- 演習：移流拡散の行列の固有値 ----------
for N in (8, 50):
    for eps in (0.1, 0.01):
        h = 1 / (N + 1)
        M = (np.diag(np.full(N, -2 * eps / h ** 2 - 1 / h)) + np.diag(np.full(N - 1, eps / h ** 2 + 1 / h), 1)
             + np.diag(np.full(N - 1, eps / h ** 2), -1))
        th = np.arange(1, N + 1) * np.pi / (N + 1)
        ev = -2 * eps / h ** 2 - 1 / h + 2 / h * np.sqrt(eps / h * (eps / h + 1)) * np.cos(th)
        # 固有値の数値計算は非正規性で誤差が出るので、固有ベクトル r^j sin(j th) の残差で確かめる
        r = np.sqrt((eps / h ** 2) / (eps / h ** 2 + 1 / h))
        j = np.arange(1, N + 1)
        for x_, th_ in zip(ev, th):
            z = np.sin(j * th_)
            S = np.diag(r ** (-j.astype(float))) @ M @ np.diag(r ** j.astype(float))
            assert np.linalg.norm(S @ z - x_ * z) <= 1e-8 * np.abs(ev).max() * np.linalg.norm(z)
        assert np.linalg.eigvalsh((M + M.T) / 2).max() <= 0
        assert np.linalg.norm(expm(0.3 * M), 2) <= 1 + 1e-12

# ---------- 演習：積分項の差分商を h<0 で分ける式（X=C、A=a、f(s)=cos s） ----------
av = -0.7
vv = lambda t: quad(lambda r: np.exp(av * r) * np.cos(t - r), 0, t)[0]
t0, hh = 1.3, -1e-3
lhs = (vv(t0 + hh) - vv(t0)) / hh
rhs = (quad(lambda r: np.exp(av * r) * (np.cos(t0 + hh - r) - np.cos(t0 - r)) / hh, 0, t0 + hh)[0]
       - quad(lambda r: np.exp(av * r) * np.cos(t0 - r), t0 + hh, t0)[0] / hh)
close(lhs, rhs, 1e-8)
lim = np.exp(av * t0) + quad(lambda r: -np.exp(av * r) * np.sin(t0 - r), 0, t0)[0]
assert abs(rhs - lim) < 2e-3

# ---------- 演習：積公式の誤差の次数（交互の積は1次、対称な積は2次） ----------
N = 60
h = 16 / (N + 1)
x = -8 + h * np.arange(1, N + 1)
Ah = (np.eye(N, k=1) + np.eye(N, k=-1) - 2 * np.eye(N)) / h ** 2
u0 = np.exp(-x * x / 2)
ref = expm(0.5 * (Ah - np.diag(x * x))) @ u0
e1, e2 = [], []
for n in (32, 64, 128):
    s = 0.5 / n
    Ea, Ev = expm(s * Ah), np.exp(-s * x * x)
    p1 = np.linalg.matrix_power(Ea * Ev, n) @ u0
    p2 = np.linalg.matrix_power(np.sqrt(Ev)[:, None] * Ea * np.sqrt(Ev), n) @ u0
    e1.append(np.linalg.norm(p1 - ref))
    e2.append(np.linalg.norm(p2 - ref))
r1 = [p / q for p, q in zip(e1, e1[1:])]
r2 = [p / q for p, q in zip(e2, e2[1:])]
print("product formula ratios", np.round(r1, 3), np.round(r2, 3))
assert all(abs(q - 2) < 0.1 for q in r1) and all(abs(q - 4) < 0.2 for q in r2)

# ---------- 演習：(0,1) の境界条件 u(1)=c u(0) ----------
for c, lam in ((0.5, 1.0), (1j, 0.7), (-1.0, 2.0)):
    f = lambda s: 1 + s
    F, _ = quad(lambda s: np.exp(-lam * s) * f(s), 0, 1)
    u0 = np.exp(lam) * F / (np.exp(lam) - c)

    def u(x):
        v, _ = quad(lambda s: np.exp(-lam * s) * f(s), 0, x)
        return np.exp(lam * x) * (u0 - v)

    close(u(1.0), c * u(0.0))
    x, d = 0.4, 1e-5
    close(lam * u(x) - (u(x + d) - u(x - d)) / (2 * d), f(x), 1e-6)

# |c|>1 では、定数 om をずらしても Re<(A_c-om)u,u> が正になる u がある
c = 1.2 * np.exp(0.5j)
for om in (1.0, 50.0):
    n = int(20 * om) + 10
    # u=max(0,1-nx)+c*max(0,1-n(1-x))。Re<u',u> と ||u||^2 を区間ごとに積分する
    ip = quad(lambda s: -n * (1 - n * s), 0, 1 / n)[0] + abs(c) ** 2 * quad(lambda s: n * (1 - n * s), 0, 1 / n)[0]
    n2 = (1 + abs(c) ** 2) * quad(lambda s: (1 - n * s) ** 2, 0, 1 / n)[0]
    close(ip, (abs(c) ** 2 - 1) / 2)
    assert ip - om * n2 > 0

# 吉田近似の対角の例: 成分の差の上界と、作用素ノルムで収束しないこと
import math as _m
for _lam in (1, 7, 100, 10000):
    for _k in (1, 3, _lam, 50 * _lam):
        _d = _k - _lam * _k / (_lam + _k)
        assert abs(_d - _k ** 2 / (_lam + _k)) <= 1e-9 * _k and _d <= _k ** 2 / _lam + 1e-9
    _t = 2 * _m.log(2) / _lam
    _gap = _m.exp(-_t * _lam * _lam / (2 * _lam)) - _m.exp(-_t * _lam)
    assert abs(_gap - 0.25) < 1e-12 and _t < 2

# ---------- 数値実験 ----------
T = 0.1
ns = [1, 10, 20, 40, 80, 160, 320]
errs = {}
forward = {}
for N in (19, 39, 79):
    h = 1.0 / (N + 1)
    x = h * np.arange(1, N + 1)
    A = (np.eye(N, k=1) + np.eye(N, k=-1) - 2 * np.eye(N)) / h ** 2
    mu, V = np.linalg.eigh(A)
    k = np.arange(1, N + 1)
    close(np.sort(mu), np.sort(-4 / h ** 2 * np.sin(k * np.pi * h / 2) ** 2), 1e-10)
    u0 = x * (1 - x)
    c = V.T @ u0
    nrm = lambda v: np.sqrt(h) * np.linalg.norm(v)
    exact = V @ (np.exp(T * mu) * c)
    a2 = nrm(A @ (A @ u0))
    close(A @ u0, -2 * np.ones(N), 1e-8)
    E = {}
    for n in ns:
        M = np.eye(N) - T / n * A
        v = u0.copy()
        for _ in range(n):
            v = np.linalg.solve(M, v)
        E[n] = nrm(v - exact)
        assert E[n] <= 3 * T ** 2 * a2 / (2 * n), ("B2", N, n)
        assert nrm(v) <= nrm(u0) * (1 + 1e-12), ("B3", N, n)
    for n in (20, 40, 80, 160):
        assert 1.6 <= E[n] / E[2 * n] <= 2.4, ("B1", N, n, E[n] / E[2 * n])
    errs[N] = E
    print(f"N={N}: E(n)=" + " ".join(f"{E[n]:.3e}" for n in ns), " a2=%.3e" % a2)
    print("   ratios", [round(E[n] / E[2 * n], 3) for n in (20, 40, 80, 160)])
    for r in (0.45, 0.5, 0.501, 0.55):
        if r == 0.501 and N != 19:
            continue
        dt = r * h * h
        n = int(np.ceil(T / dt - 1e-9))
        v = u0.copy()
        hist = [1.0]
        for _ in range(n):
            v = v + dt * (A @ v)
            hist.append(nrm(v) / nrm(u0))
        ratio = nrm(v) / nrm(u0)
        if N == 19 and r == 0.55:
            # 1回目の実装（dt=t/n）の再現。本文の「約6.1」「0.548」を確かめる
            w1 = u0.copy()
            for _ in range(n):
                w1 = w1 + T / n * (A @ w1)
            first = nrm(w1) / nrm(u0)
            print(f"   first implementation: r={T / n / h ** 2:.4f}, ratio={first:.3f}")
            assert abs(first - 6.1) < 0.05 and abs(T / n / h ** 2 - 0.548) < 5e-4 and first < 10
        lim = 1 / (2 * np.cos(np.pi * h / 2) ** 2)
        print(f"   forward r={r}: n={n}, limit={lim:.5f}, t_end={n * dt:.4f}, ||u^n||/||u0||={ratio:.3e}")
        if r <= 0.501:
            assert ratio <= 1 + 1e-12, ("F1/F2", N, r)
            assert r < lim
        else:
            assert ratio > 10, ("F3", N, r)
        if N == 19:
            m = int(np.ceil(0.3 / dt - 1e-9))
            while len(hist) <= m:
                v = v + dt * (A @ v)
                hist.append(nrm(v) / nrm(u0))
            forward[r] = (dt * np.arange(len(hist)), np.array(hist))

# ---------- 図 ----------
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.family": "Yu Gothic", "font.size": 9, "pdf.fonttype": 42})
fig, (p, q) = plt.subplots(1, 2, figsize=(6.3, 2.5))
for N, m in zip((19, 39, 79), ("o", "s", "^")):
    p.loglog(ns[1:], [errs[N][n] for n in ns[1:]], marker=m, ms=4, label=f"N={N}")
p.loglog(ns[1:], [errs[39][10] * 10 / n for n in ns[1:]], "k--", lw=0.8, label="傾き −1")
p.set_xlabel("分割数 n")
p.set_ylabel("誤差 E(n)")
p.set_title("後退オイラー法（t=0.1）")
p.legend(frameon=False)
for r, s in zip((0.45, 0.501, 0.55), ("-", "--", ":")):
    tt, hh = forward[r]
    q.semilogy(tt, hh, s, label=f"r={r}")
q.set_xlabel("時刻")
q.set_ylabel("ノルムの比")
q.set_title("前進オイラー法（N=19）")
q.legend(frameon=False)
fig.tight_layout()
fig.savefig(FIGS / "ch13_euler.pdf")
print("ALL CHECKS PASSED")
