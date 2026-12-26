"""第16章の数値実験（乱数は使わない）。

目的: -u'' = λu, u(0)=u(1)=0 の離散化から出るポアンカレ定数 C_h = λ_h^{-1/2} を、
理論値 1/π（定理16 区間の最良定数, L=1）と比べる。

理論値と導出箇所: 差分 C_h = h/(2 sin(πh/2))、P1有限要素 λ_h = 6(1-cos πh)/(h^2(2+cos πh))
（本文 16.6 節）。
離散化幅: h = 1/N, N = 16, 32, 64, 128。標本数・シード・統計誤差はない。
合否の基準（実行の前に固定）:
  (a) 行列の固有値の数値解と閉じた式の相対誤差が 1e-8 以下
  (b) 誤差 |C_h - 1/π| から出る次数が、隣り合うすべての N の組で 2 ± 0.05
  (c) 差分の C_h > 1/π > 有限要素の C_h
失敗条件: 差分の値を定数の上界・下界として一般に使うこと（ずれる側は離散化の仕方による）。

後半の2つ（演習 D1, D2 の観察）は記録だけで、合否の基準を置かない。
"""
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy
import scipy.linalg as sl
import scipy.sparse as sp
import scipy.sparse.linalg as spl

print("python", sys.version.split()[0], "numpy", np.__version__, "scipy", scipy.__version__)

Ns = [16, 32, 64, 128]
fd, fem = [], []
ok = True
for N in Ns:
    h = 1.0 / N
    m = N - 1
    A = (2 * np.eye(m) - np.eye(m, k=1) - np.eye(m, k=-1)) / h**2
    lam_fd = sl.eigh(A, eigvals_only=True, subset_by_index=[0, 0])[0]
    K = (2 * np.eye(m) - np.eye(m, k=1) - np.eye(m, k=-1)) / h
    M = (4 * np.eye(m) + np.eye(m, k=1) + np.eye(m, k=-1)) * h / 6
    lam_fem = sl.eigh(K, M, eigvals_only=True, subset_by_index=[0, 0])[0]
    ex_fd = 4 / h**2 * np.sin(np.pi * h / 2) ** 2
    ex_fem = 6 / h**2 * (1 - np.cos(np.pi * h)) / (2 + np.cos(np.pi * h))
    r1, r2 = abs(lam_fd / ex_fd - 1), abs(lam_fem / ex_fem - 1)
    ok &= r1 <= 1e-8 and r2 <= 1e-8
    fd.append(lam_fd**-0.5)
    fem.append(lam_fem**-0.5)
    ok &= fd[-1] > 1 / np.pi > fem[-1]
    print(f"N={N:4d} C_fd={fd[-1]:.10f} C_fem={fem[-1]:.10f} rel={r1:.1e},{r2:.1e}")

errs = [np.abs(np.array(v) - 1 / np.pi) for v in (fd, fem)]
for name, e in zip(("fd", "fem"), errs):
    orders = np.log2(e[:-1] / e[1:])
    ok &= bool(np.all(np.abs(orders - 2) <= 0.05))
    print(name, "orders", np.round(orders, 4))

fig, ax = plt.subplots(figsize=(5.2, 3.4))
hs = 1.0 / np.array(Ns)
ax.loglog(hs, errs[0], "o-", label="finite difference")
ax.loglog(hs, errs[1], "s--", label="P1 finite element")
ax.loglog(hs, np.pi * hs**2 / 24, "k:", label=r"$\pi h^2/24$")
ax.set_xticks(hs)
ax.set_xticklabels([f"1/{N}" for N in Ns])
ax.minorticks_off()
ax.set_xlabel("mesh size h")
ax.set_ylabel(r"$|C_h - 1/\pi|$")
ax.legend(frameon=False)
fig.tight_layout()
out = pathlib.Path(__file__).resolve().parent.parent / "figs" / "ch16_poincare.pdf"
fig.savefig(out, metadata={"CreationDate": None})
print("saved", out.name)


def lap(n, h):
    return sp.diags([-np.ones(n - 1), 2 * np.ones(n), -np.ones(n - 1)], [-1, 0, 1]) / h**2


def first_eig(L_shape, N):
    """単位正方形（L_shape=False）か、一辺2の正方形から右上の1/4を除いた領域の最小固有値。"""
    side = 2 if L_shape else 1
    n = side * N - 1
    h = 1.0 / N
    A = sp.kron(lap(n, h), sp.identity(n)) + sp.kron(sp.identity(n), lap(n, h))
    A = A.tocsr()
    if L_shape:
        x = h * np.arange(1, side * N)
        X, Y = np.meshgrid(x, x, indexing="ij")
        keep = np.flatnonzero(~((X > 1 - 1e-12) & (Y > 1 - 1e-12)).ravel())
        A = A[keep][:, keep]
    return spl.eigsh(A.tocsc(), k=1, sigma=0, which="LM")[0][0]


print("--- D1 (record only)")
for shape, label in ((False, "square"), (True, "L")):
    lam = [first_eig(shape, N) for N in (16, 32, 64, 128)]
    d = -np.diff(lam)
    print(label, "lambda", np.round(lam, 5), "C", np.round(np.array(lam) ** -0.5, 5),
          "orders", np.round(np.log2(np.abs(d[:-1] / d[1:])), 3))

print("--- D2 (record only): -u''+W u on (-R,R), Dirichlet, number of eigenvalues below 0.5")
for a in (0.5, 1.0, 2.0):
    row = []
    for R in (20, 40, 80):
        h = 0.05
        x = np.arange(-R + h, R - h / 2, h)
        s = 1 + x**2
        dphi = a * x * s ** (a / 2 - 1)
        ddphi = a * s ** (a / 2 - 1) + a * (a - 2) * x**2 * s ** (a / 2 - 2)
        W = dphi**2 / 4 - ddphi / 2
        d = 2 / h**2 + W
        e = -np.ones(len(x) - 1) / h**2
        ev = sl.eigh_tridiagonal(d, e, select="v", select_range=(-1.0, 0.5))[0]
        row.append((R, len(ev), None if len(ev) < 2 else round(float(ev[1]), 5)))
    print("a =", a, "(R, count, 2nd eigenvalue)", row)

print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
