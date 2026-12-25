"""第6章の表6.4の弱い摩擦の固有値（zeta = 0.1, 0.02, 0.005, 0.002）。引数なしで4点、引数に zeta を与えるとその点だけ。全部で10分を超える。

速度の向きはエルミート多項式 Nh 項、位置は6次の差分（[-L, L] を Nx 点）。
最小の速度モードへの縮約（ブロックの消去）で、最小の正の固有値を割線法で求める。
合否: 表の値との比が、zeta >= 0.02 は 1% 以内、zeta <= 0.005 は 3% 以内（格子の細かさで末尾が変わるため）。
"""
import os
import sys

os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")
import numpy as np
import scipy.linalg as la

kT = 0.05


def ops(Nx, L):
    x = np.linspace(-L, L, Nx)
    h = x[1] - x[0]
    D = np.zeros((Nx, Nx))
    for j, c in {1: 3 / 4, 2: -3 / 20, 3: 1 / 60}.items():
        i = np.arange(Nx - j)
        D[i, i + j] = c / h
        D[i + j, i] = -c / h
    B = np.diag((x**3 - x) / (2 * kT))
    return D - B, D + B


def schur0(lam, zeta, Nh, Am, Ap):
    I = np.eye(Am.shape[0])
    S = (zeta * (Nh - 1) - lam) * I
    for n in range(Nh - 2, -1, -1):
        X = la.solve(S, Ap, check_finite=False)
        S = (zeta * n - lam) * I - kT * (n + 1) * (Am @ X)
    return S


def lam1(zeta, Nh, Nx, guess, L=2.4):
    Am, Ap = ops(Nx, L)

    def g(l):
        w = la.eigvals(schur0(l, zeta, Nh, Am, Ap))
        return w[np.argsort(abs(w))][:2].real.max()

    l0, l1 = 0.98 * guess, 1.02 * guess
    g0, g1 = g(l0), g(l1)
    for _ in range(6):
        l0, l1, g0 = l1, l1 - g1 * (l1 - l0) / (g1 - g0), g1
        g1 = g(l1)
        if abs(l1 - l0) < 1e-5 * l1:
            break
    return l1


ok = True
for zeta, Nh, Nx, ref, tol in ((0.1, 140, 161, 0.00149, 0.01), (0.02, 500, 161, 0.000447, 0.01),
                               (0.005, 2000, 201, 0.000129, 0.03), (0.002, 2000, 221, 0.0000555, 0.03)):
    if len(sys.argv) > 1 and float(sys.argv[1]) != zeta:
        continue
    v = lam1(zeta, Nh, Nx, ref)
    passed = abs(v / ref - 1) < tol
    ok &= passed
    print(f"zeta={zeta} Nh={Nh} Nx={Nx} lambda1={v:.6g} table={ref} {'PASS' if passed else 'FAIL'}", flush=True)
sys.exit(0 if ok else 1)
