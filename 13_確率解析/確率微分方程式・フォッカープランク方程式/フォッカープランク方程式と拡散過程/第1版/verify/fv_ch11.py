"""第11章の数値実験: dX = (X - X^3) dt + sigma dW, X0 = 1 でガウス閉包・線形ノイズ近似を
有限体積法（シャーフェッター・ガンメル流束）と比べる。乱数は使わない。

実行の前に固定した条件（結果を見た後で変えない）
  sigma = 0.2, 0.4, 0.7   時刻 t = 1, 5, 50
  合格: |平均の差| <= 0.05 かつ |分散の差| <= 0.10 * (有限体積法の分散)
  有限体積法の離散化誤差の確認: 区間 [-3,3] を 1600 と 3200 に分け、平均の差と分散の相対差が
  どちらも合格の幅の 1/5 以下であること（満たさなければ非0で終わる）
  時間方向は固有分解で厳密に解くので、時間刻みの誤差はない（丸め誤差を除く）
出力: ../figs/ch11_closure.pdf と標準出力の表
"""
import pathlib
import sys

import numpy as np
import scipy
from scipy.integrate import quad, solve_ivp
from scipy.linalg import eigh_tridiagonal

SIGMAS = [0.2, 0.4, 0.7]
TIMES = [1.0, 5.0, 50.0]
TOL_M, TOL_V = 0.05, 0.10
L = 3.0


def decompose(sig, n):
    """生成行列は詳細釣り合いをみたすので、定常確率で対称化して固有分解する（両端は流束0）。"""
    h = 2 * L / n
    x = -L + h * (np.arange(n) + 0.5)
    D = sig**2 / 2
    U = x**4 / 4 - x**2 / 2
    z = np.diff(U) / D  # 隣り合うセルのポテンシャル差 / D

    def bern(u):
        u = np.where(np.abs(u) < 1e-10, 1e-10, u)
        return u / np.expm1(u)

    right = D / h**2 * bern(z)    # i -> i+1
    left = D / h**2 * bern(-z)    # i+1 -> i
    diag = np.zeros(n)
    diag[:-1] -= right
    diag[1:] -= left
    lam, Q = eigh_tridiagonal(diag, np.sqrt(right * left))
    logpi = -U / D
    return x, lam, Q, logpi


def fv(sig, n, times):
    x, lam, Q, logpi = decompose(sig, n)
    h = 2 * L / n
    p0 = np.zeros(n)
    # x0 = 1 を隣り合う2セルに線形に配る
    k = int(np.floor((1.0 + L) / h - 0.5))
    w = (1.0 - x[k]) / h
    p0[k], p0[k + 1] = 1 - w, w
    nz = [k, k + 1]
    c = sum(p0[i] * np.exp((logpi[k] - logpi[i]) / 2) * Q[i] for i in nz)
    root = np.exp((logpi - logpi[k]) / 2)
    out = []
    for t in times:
        p = root * (Q @ (np.exp(np.minimum(lam, 0) * t) * c))
        assert abs(p.sum() - 1) < 1e-6 and p.min() > -1e-8, (sig, n, t, p.sum(), p.min())
        m = float(p @ x)
        out.append((m, float(p @ (x - m) ** 2)))
    return out


def closure(sig, times):
    def f(t, y):
        m, v = y
        return [m - m**3 - 3 * m * v, 2 * v * (1 - 3 * m**2 - 3 * v) + sig**2]
    sol = solve_ivp(f, (0, max(times)), [1.0, 0.0], t_eval=times, rtol=1e-11, atol=1e-13)
    assert sol.success
    return list(zip(sol.y[0], sol.y[1]))


def lna(sig, times):
    return [(1.0, sig**2 * (1 - np.exp(-4 * t)) / 4) for t in times]


def stationary_m2(sig):
    f = lambda x: np.exp((x**2 - x**4 / 2 - 0.5) / sig**2)
    z = quad(f, 0, 6, points=[1.0], limit=200)[0]
    return quad(lambda x: x**2 * f(x), 0, 6, points=[1.0], limit=200)[0] / z


def judge(a, ref):
    dm, dv = abs(a[0] - ref[0]), abs(a[1] - ref[1]) / ref[1]
    return "合格" if dm <= TOL_M and dv <= TOL_V else "不合格"


def main():
    print("numpy", np.__version__, "scipy", scipy.__version__)
    bad = 0
    table = {}
    for s in SIGMAS:
        coarse, fine = fv(s, 1600, TIMES), fv(s, 3200, TIMES)
        cl, ln = closure(s, TIMES), lna(s, TIMES)
        for t, c, r, g, l in zip(TIMES, coarse, fine, cl, ln):
            dm, dv = abs(c[0] - r[0]), abs(c[1] - r[1]) / r[1]
            if dm > TOL_M / 5 or dv > TOL_V / 5:
                bad += 1
            table[(s, t)] = (r, g, l)
            print(f"sigma={s} t={t:>4}: FV m={r[0]:.4f} v={r[1]:.4f} | 閉包 m={g[0]:.4f} v={g[1]:.4f} {judge(g, r)}"
                  f" | LNA m={l[0]:.4f} v={l[1]:.4f} {judge(l, r)} | 格子差 {dm:.1e} {dv:.1e}")
    for s in SIGMAS:
        m2 = stationary_m2(s)
        v0 = (1 + np.sqrt(1 + 6 * s**2)) / 6
        print(f"定常 sigma={s}: 厳密 E X^2={m2:.4f} 閉包の対称な平衡点 v={v0:.4f}")
    draw()
    if bad:
        sys.exit(f"離散化の確認に失敗: {bad}")


def draw():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    matplotlib.rcParams["font.family"] = "MS Gothic"
    matplotlib.rcParams["pdf.fonttype"] = 42
    ts = np.concatenate([[0.0], np.geomspace(0.05, 100, 70)])
    fig, axes = plt.subplots(2, 3, figsize=(9.2, 4.6), sharex=True)
    for j, s in enumerate(SIGMAS):
        ref = [(1.0, 0.0)] + fv(s, 1600, list(ts[1:]))
        cl = closure(s, ts)
        ln = lna(s, ts)
        for i, name in enumerate(["平均", "分散"]):
            ax = axes[i][j]
            ax.plot(ts, [a[i] for a in ref], "k-", label="有限体積法")
            ax.plot(ts, [a[i] for a in cl], "--", color="#A12A2A", label="ガウス閉包")
            ax.plot(ts, [a[i] for a in ln], ":", color="#1F4E79", lw=2, label="線形ノイズ近似")
            ax.set_xscale("symlog", linthresh=1.0)
            ax.set_xlim(0, 100)
            if i == 0:
                ax.set_title(f"σ = {s}")
                ax.set_ylim(-0.05, 1.1)
            else:
                ax.set_xlabel("t")
            if j == 0:
                ax.set_ylabel(name)
    axes[0][0].legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(pathlib.Path(__file__).resolve().parent.parent / "figs" / "ch11_closure.pdf")


if __name__ == "__main__":
    main()
