"""第20章の数値実験（乱数なし）。区間 (0,1) の -u'' + u^3 = lam, u(0)=u(1)=0。

実行前に固定した設定と合否の基準（結果を見た後で変えない）
  離散化: N 等分（h=1/N）の2階中心差分。K_h は (-D^2) の逆。ノルムは格子点の最大値。
  理論: 0 <= lam < (16/3)sqrt(8/3)=8.709... のとき、R は lam = 8R - R^3 の根で
        R < sqrt(8/3) となるもの。T(u)=K_h(lam-u^3) は半径 R の球で縮小率 theta=3R^2/8。
  (i)  反復: N=128、lam=4 と lam=8、u0=0。基準解はニュートン法で残差を丸めまで下げた離散解。
       合格: 誤差 e_k>1e-10 の範囲のすべての k で e_{k+1}/e_k <= theta。
  (ii) ニュートン法: N=128、lam=200、u0=0。e_k は基準解との差の最大値。
       次数は log(e_{k+1}/e_k)/log(e_k/e_{k-1}) を、e_{k-1}<0.5 かつ e_{k+1}>1e-12 の
       最後の3つ組で計算する。合格: 次数が [1.7, 2.3]。
  (iii) 格子: lam=8、N=32,64,128,256,512。M(N) は格子点の最大値。
       d_j = |M(N_j)-M(N_{j+1})|。合格: すべての log2(d_j/d_{j+1}) が [1.9, 2.1]。
"""
import pathlib
import platform
import sys

import numpy as np
import scipy
from scipy.linalg import solve_banded
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = pathlib.Path(__file__).resolve().parent


def solve_lin(N, diag_add, rhs):
    """(-D^2 + diag(diag_add)) x = rhs を解く（内点 N-1 個）。"""
    m = N - 1
    ab = np.zeros((3, m))
    ab[0, 1:] = -N**2
    ab[1, :] = 2 * N**2 + diag_add
    ab[2, :-1] = -N**2
    return solve_banded((1, 1), ab, rhs)


def apply_A(N, u):
    v = np.concatenate(([0.0], u, [0.0]))
    return (2 * v[1:-1] - v[:-2] - v[2:]) * N**2


def newton(N, lam, steps):
    u = np.zeros(N - 1)
    hist = [u]
    for _ in range(steps):
        res = apply_A(N, u) + u**3 - lam
        u = u - solve_lin(N, 3 * u**2, res)
        hist.append(u)
    return hist


def R_of(lam):
    """lam = 8R - R^3 の [0, sqrt(8/3)] の根を二分法で。"""
    lo, hi = 0.0, np.sqrt(8 / 3)
    for _ in range(80):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if 8 * mid - mid**3 < lam else (lo, mid)
    return hi


def main():
    ok = True
    print(f"python {platform.python_version()} numpy {np.__version__} scipy {scipy.__version__} "
          f"matplotlib {matplotlib.__version__}")
    N = 128
    fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.2))

    for lam, style in ((4.0, "o-"), (8.0, "s-")):
        ref = newton(N, lam, 12)[-1]
        R = R_of(lam)
        theta = 3 * R**2 / 8
        u = np.zeros(N - 1)
        err = [np.max(np.abs(u - ref))]
        while err[-1] > 1e-10 and len(err) < 200:
            u = solve_lin(N, 0.0, lam - u**3)
            err.append(np.max(np.abs(u - ref)))
        ratios = np.array(err[1:]) / np.array(err[:-1])
        ratios = ratios[np.array(err[:-1]) > 1e-10]
        passed = bool(np.all(ratios <= theta))
        ok &= passed
        print(f"(i) lam={lam:g} R={R:.6f} theta={theta:.6f} steps={len(err)-1} "
              f"ratio max={ratios.max():.6f} last={ratios[-1]:.6f} umax={ref.max():.6f} pass={passed}")
        ax[0].semilogy(err, style, ms=3, label=rf"$\lambda={lam:g}$")

    lam = 200.0
    hist = newton(N, lam, 30)
    ref = hist[-1]
    resid = np.max(np.abs(apply_A(N, ref) + ref**3 - lam))
    err = [np.max(np.abs(u - ref)) for u in hist[:16]]
    print(f"(ii) lam={lam:g} umax={ref.max():.6f} reference residual={resid:.2e}")
    print("     errors:", " ".join(f"{e:.3e}" for e in err))
    order = None
    for k in range(1, len(err) - 1):
        if err[k - 1] < 0.5 and err[k + 1] > 1e-12:
            order = np.log(err[k + 1] / err[k]) / np.log(err[k] / err[k - 1])
            trip = (k - 1, k, k + 1)
    passed = order is not None and 1.7 <= order <= 2.3
    ok &= bool(passed)
    print(f"     order={order} triple={trip if order is not None else None} pass={passed}")
    e = np.array(err)
    ax[1].semilogy(np.arange(len(e))[e > 0], e[e > 0], "o-", ms=3)

    lam = 8.0
    Ns = [32, 64, 128, 256, 512]
    Ms = [newton(n, lam, 12)[-1].max() for n in Ns]
    d = np.abs(np.diff(Ms))
    orders = np.log2(d[:-1] / d[1:])
    passed = bool(np.all((orders >= 1.9) & (orders <= 2.1)))
    ok &= passed
    print("(iii) M(N):", " ".join(f"{m:.10f}" for m in Ms))
    print("      d:", " ".join(f"{x:.3e}" for x in d))
    print("      orders:", " ".join(f"{x:.4f}" for x in orders), f"pass={passed}")
    ax[2].loglog(Ns[:-1], d, "o-", ms=4)
    ax[2].loglog(Ns[:-1], d[0] * (Ns[0] / np.array(Ns[:-1])) ** 2, "k--", lw=0.8)

    ax[0].set_title("fixed-point iteration: error")
    ax[0].set_xlabel("k")
    ax[0].legend()
    ax[1].set_title(r"Newton ($\lambda=200$): error")
    ax[1].set_xlabel("k")
    ax[2].set_title("grid: |M(N) - M(2N)|")
    ax[2].set_xlabel("N")
    ax[2].set_xticks(Ns[:-1], [str(n) for n in Ns[:-1]])
    ax[2].minorticks_off()
    fig.tight_layout()
    (HERE.parent / "figs").mkdir(exist_ok=True)
    fig.savefig(HERE.parent / "figs" / "ch20_sim.pdf", metadata={"CreationDate": None})
    print("ALL PASS" if ok else "SOME CRITERIA FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
