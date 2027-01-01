"""第9章の数値・有限の反例・恒等式の検算（乱数なし）。不一致があれば非0で終わる。
--fig を付けると、本文の図 figs/ch09_pseudo.pdf を作り直す。
"""
import pathlib
import sys

import numpy as np
from scipy.linalg import expm, sqrtm, svdvals

HERE = pathlib.Path(__file__).resolve().parent


def norm(M):
    return np.linalg.norm(M, 2)


def smin(M):
    return svdvals(M)[-1]


def A_N(N):
    return -np.eye(N) + 2 * np.diag(np.ones(N - 1), 1)


# 例題9.2（2x2 の過渡増大）
A = np.array([[-1.0, 40], [0, -2]])
t = np.log(2)
E = expm(t * A)
assert abs(E[0, 1] - 10) < 1e-10 and norm(E) >= 10
ts = np.linspace(0, 8, 801)
assert max(expm(s * A)[0, 1] for s in ts) <= 10 + 1e-9

# 表：A_N = -I + 2 L_N
res = {}
for N in (10, 20, 40):
    M = A_N(N)
    ts = np.linspace(0, 80, 1601)
    vals = [norm(expm(s * M)) for s in ts]
    i = int(np.argmax(vals))
    assert 0 < i < len(ts) - 1
    fine = np.linspace(ts[i] - 0.05, ts[i] + 0.05, 201)
    fv = [norm(expm(s * M)) for s in fine]
    j = int(np.argmax(fv))
    res[N] = (fv[j], fine[j], smin(0.5 * np.eye(N) - M), 2 * 0.75 ** N)
    # 上界 ||e^{tA_N}|| <= e^t
    assert all(v <= np.exp(s) * (1 + 1e-9) for s, v in zip(ts, vals))
    assert res[N][2] <= res[N][3] * (1 + 1e-9)
    assert res[N][0] >= 0.5 / res[N][3]
    print(f"N={N}: max={res[N][0]:.4g} t={res[N][1]:.3f} smin={res[N][2]:.3g} bound={res[N][3]:.3g}")
assert res[10][0] < res[20][0] < res[40][0]
# 本文の表に書いた値
for N, (mx, tm, bd) in {10: (89.1, 8.4, 0.113), 20: (6.34e4, 18.4, 0.00634), 40: (4.66e10, 38.3, 2.01e-5)}.items():
    assert abs(res[N][0] / mx - 1) < 5e-3 and abs(res[N][1] - tm) < 0.06 and abs(res[N][3] / bd - 1) < 5e-3

# 擬スペクトル: smin の Lipschitz 性、冪零 2x2 の閉じた式
c = 3.0
Nm = np.array([[0, c], [0, 0]])
for z in (0.3, 1.0 + 0.5j, -2.0, 0.01j):
    r = abs(z)
    assert abs(smin(z * np.eye(2) - Nm) - (np.sqrt(c * c + 4 * r * r) - c) / 2) < 1e-10
    for w in (z + 0.1, z - 0.07j):
        assert abs(smin(z * np.eye(2) - Nm) - smin(w * np.eye(2) - Nm)) <= abs(z - w) + 1e-12
eps = 0.2
rho = np.sqrt(eps * (c + eps))
assert smin((rho - 1e-6) * np.eye(2) - Nm) < eps < smin((rho + 1e-6) * np.eye(2) - Nm)

# レゾルベントのノルム
N1 = np.array([[0, 1.0], [0, 0]])
R = np.linalg.inv(0.1 * np.eye(2) - N1)
assert np.allclose(R, np.eye(2) / 0.1 + N1 / 0.01) and norm(R) > 100
S = np.array([[2.0, 1], [1, -1]])
w = np.linalg.eigvalsh(S)
z = 0.3 + 0.4j
assert abs(norm(np.linalg.inv(z * np.eye(2) - S)) - 1 / min(abs(z - w))) < 1e-10

# 平方根・極分解
B = np.array([[5.0, 4], [4, 5]])
assert np.allclose(np.array([[2, 1], [1, 2]]) @ np.array([[2, 1], [1, 2]]), B)
assert np.allclose(sqrtm(B), [[2, 1], [1, 2]])
T = np.array([[0, 2.0], [0, 0]])
W = np.array([[0, 1.0], [0, 0]])
assert np.allclose(W @ np.diag([0, 2.0]), T)

# 演習9.B1: 重み付きシフト（十分大きい切断で T^n のノルム）
K = 60
Tw = np.zeros((K, K))
for k in range(1, K):
    Tw[k, k - 1] = 2.0 if k % 2 == 1 else 0.5
for n in range(1, 9):
    assert abs(norm(np.linalg.matrix_power(Tw, n)) - (2 if n % 2 else 1)) < 1e-10

# 演習9.B3: 半円分布のモーメントはカタラン数
th = np.linspace(0, np.pi, 20001)
J = np.diag(np.ones(39), 1) + np.diag(np.ones(39), -1)
for m, cat in enumerate([1, 1, 2, 5, 14, 42]):
    mom = np.trapz((2 / np.pi) * (2 * np.cos(th)) ** (2 * m) * np.sin(th) ** 2, th)
    assert abs(mom - cat) < 1e-6
    assert abs(np.linalg.matrix_power(J, 2 * m)[0, 0] - cat) < 1e-8
tt = np.linspace(-2, 2, 200001)
assert abs(np.trapz(np.sqrt(4 - tt ** 2) / (2 * np.pi), tt) - 1) < 1e-6

# 演習9.B4 の反例
K_ = 100.0
Nk = np.array([[0, K_], [0, 0]])
x = np.array([1, 1 / K_])
x /= np.linalg.norm(x)
assert np.linalg.norm((Nk - np.eye(2)) @ x) < 1.01 / K_

# 演習9.C3
T3 = np.array([[0.5, 4], [0, 0.5]])
R15 = np.linalg.inv(1.5 * np.eye(2) - T3)
assert np.allclose(R15, [[1, 4], [0, 1]])
assert abs(norm(R15) - (2 + np.sqrt(5))) < 1e-10
Msup = max(norm(np.linalg.matrix_power(T3, n)) for n in range(60))
assert Msup > 4 > 0.5 * norm(R15) > 2.11

# 演習9.B2
for n in (1, 5, 50):
    s = np.linspace(0, 1, 100001)
    assert abs(np.trapz(s ** n * 2 * s, s) - 2 / (n + 2)) < 1e-6


# 演習9.D1 の数値（c=40）
def conv(N, c=40.0):
    h = 1.0 / (N + 1)
    return (np.diag(np.full(N, 2 / h ** 2))
            + np.diag(np.full(N - 1, -1 / h ** 2 - c / (2 * h)), -1)
            + np.diag(np.full(N - 1, -1 / h ** 2 + c / (2 * h)), 1)), h


for N in (50, 100, 200):
    M, h = conv(N)
    lam = np.sort(np.linalg.eigvals(M).real)[0]
    exact = 2 / h ** 2 - 2 * np.sqrt(1 / h ** 4 - 1600 / (4 * h ** 2)) * np.cos(np.pi * h)
    sym = np.linalg.eigvalsh((M + M.T) / 2)[0]
    assert abs(sym - 4 / h ** 2 * np.sin(np.pi * h / 2) ** 2) < 1e-6
    n01 = norm(expm(-0.01 * M))
    assert n01 <= np.exp(-0.01 * sym) * (1 + 1e-9)
    print(f"D1 N={N}: lam1={lam:.2f} formula={exact:.2f} sym={sym:.3f} "
          f"||e^-0.01A||={n01:.3f} e^-0.01lam={np.exp(-0.01*exact):.4f}")
    assert n01 > 10 * np.exp(-0.01 * exact)
    # 解答9.D1 に書いた値との照合
    assert abs(lam - exact) < 1e-6 * exact
    assert abs(lam - {50: 425.8, 100: 413.7, 200: 410.8}[N]) < 0.05
    assert abs(n01 - 0.85) < 0.005
    assert abs(np.exp(-0.01 * (400 + np.pi ** 2)) - 0.017) < 5e-4
    # 時刻ごとのノルム（解答の表）
    tab_t = {50: (0.85, 0.45, 0.065, 1.0e-4), 100: (0.85, 0.44, 0.064, 1.1e-4),
             200: (0.85, 0.44, 0.063, 1.1e-4)}[N]
    for s, v, tol in zip((0.01, 0.02, 0.03, 0.05), tab_t, (0.005, 0.005, 0.0005, 0.05e-4)):
        assert abs(norm(expm(-s * M)) - v) <= tol
    # s_min(zI - A_N)（解答の表）
    tab_z = {50: (65.9, 16.1, 1.60, 0.0566), 100: (66.1, 16.2, 1.61, 0.0550),
             200: (66.2, 16.3, 1.62, 0.0546)}[N]
    for z, v, tol in zip((0, 100, 200, 300), tab_z, (0.05, 0.05, 0.005, 0.00005)):
        s = smin(z * np.eye(N) - M)
        assert abs(s - v) <= tol, (N, z, s)
    assert lam - 300 > 100
    print(f"D1 N={N}: table of norms and s_min checked")
print("exact continuum:", 400 + np.pi ** 2)

if "--fig" in sys.argv:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    matplotlib.rcParams["pdf.fonttype"] = 42
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.4, 3.6))
    xs = np.linspace(-3.6, 1.6, 131)
    ys = np.linspace(0, 2.6, 66)
    M = A_N(40)
    I = np.eye(40)
    Z = np.array([[smin((a + 1j * b) * I - M) for a in xs] for b in ys])
    Y = np.concatenate([-ys[:0:-1], ys])
    Zf = np.vstack([Z[:0:-1], Z])
    cs = ax1.contour(xs, Y, np.log10(np.maximum(Zf, 1e-300)), levels=[-10, -8, -6, -4, -2, -1], colors="navy", linewidths=0.7, linestyles="solid")
    ax1.clabel(cs, fmt="%d", fontsize=7)
    th = np.linspace(0, 2 * np.pi, 200)
    ax1.plot(-1 + 2 * np.cos(th), 2 * np.sin(th), "k--", lw=0.8)
    ax1.plot(-1, 0, "ro", ms=4)
    ax1.axvline(0, color="gray", lw=0.6)
    ax1.set_aspect("equal")
    ax1.set_xlabel("Re z")
    ax1.set_ylabel("Im z")
    ts = np.linspace(0, 40, 401)
    for N, ls in ((10, "-"), (20, "--"), (40, "-.")):
        ax2.semilogy(ts, [norm(expm(s * A_N(N))) for s in ts], ls, lw=1.2, label=f"N={N}")
    ax2.semilogy(ts[ts < 27], np.exp(ts[ts < 27]), ":", color="k", lw=1, label=r"$e^{t}$")
    ax2.set_xlabel("t")
    ax2.set_ylabel(r"$\|e^{tA_N}\|$")
    ax2.set_ylim(1e-3, 1e12)
    ax2.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(HERE.parent / "figs" / "ch09_pseudo.pdf", metadata={"CreationDate": None})
print("OK")

# 系9.x の例と対称部分による評価
T5 = np.array([[0.5, 10], [0, 0.5]])
assert norm(T5) >= 10 and abs(max(abs(np.linalg.eigvals(T5))) - 0.5) < 1e-12
assert norm(np.linalg.matrix_power(T5, 200)) < 1e-30
omega = np.linalg.eigvalsh((A + A.T) / 2)[-1]
assert abs(omega - (-3 + np.sqrt(1601)) / 2) < 1e-10
assert all(norm(expm(s * A)) <= np.exp(omega * s) * (1 + 1e-9) for s in np.linspace(0, 2, 41))

# 定理9.5 の「複素」を外した例: 90度回転と 1/2 の直和
Q = np.array([[0, -1.0, 0], [1, 0, 0], [0, 0, 0.5]])
assert all(abs(norm(np.linalg.matrix_power(Q, n)) - 1) < 1e-12 for n in range(1, 30))
ev = np.linalg.eigvals(Q)
assert np.allclose(ev[np.abs(ev.imag) < 1e-12].real, [0.5])
# 定理9.18 の例: N は正規でない
assert not np.allclose(N1 @ N1.T, N1.T @ N1)
# 定理9.26(i): 階数1の摂動 F u = <u,v> (zI-A)v
Ar = np.array([[-1.0, 40], [0, -2]])
z = 0.5 + 1j
_, sv, vh = np.linalg.svd(z * np.eye(2) - Ar)
v = vh[-1].conj()
F = np.outer((z * np.eye(2) - Ar) @ v, v.conj())
assert abs(norm(F) - sv[-1]) < 1e-10 and smin(z * np.eye(2) - Ar - F) < 1e-10
# 定理9.27 の後の例: T=-0.1, eps=1 は右に 0.9 はみ出すが増大しない
assert abs(0.9 - (-0.1)) <= 1 and max(np.exp(-0.1 * s) for s in np.linspace(0, 50, 501)) <= 1
print("OK (追加分)")
