"""第8章の図（figs/fig08_*.pdf）。軌道は乱数（説明用）、ほかは check_ch08.py の計算と sim_ch08.py の結果。"""
import os
import pathlib
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sim_ch08  # noqa: E402
from check_ch08 import cv, fp_reference, gene_logp, kramers  # noqa: E402

OUT = pathlib.Path(__file__).resolve().parent.parent / "figs"
plt.rcParams.update({"font.family": "Yu Gothic", "font.size": 9, "pdf.fonttype": 42,
                     "axes.unicode_minus": False})


def mean_path(A0, Om, D, dt, P, n, paths=4000, burn=5):
    """慣らした後の多数の経路の平均（時刻の原点は力の周期の整数倍）。"""
    rng = np.random.default_rng(82)
    m = int(round(P / dt))
    x = np.where(rng.random(paths) < 0.5, 1.0, -1.0)
    out = np.empty(n)
    for i in range(-burn * m, n):
        if i >= 0:
            out[i] = x.mean()
        x += (x - x ** 3 + A0 * np.cos(Om * dt * i)) * dt + np.sqrt(2 * D * dt) * rng.standard_normal(paths)
    return out


def traj():
    A0, Om, dt, P = 0.1, 2 * np.pi / 150, 0.02, 150.0
    n = int(3 * P / dt)
    t = dt * np.arange(n)
    fig, ax = plt.subplots(3, 1, figsize=(6.4, 4.2), sharex=True, sharey=True)
    for a, D, lab in zip(ax, (0.035, 0.11, 0.6), ("弱い雑音 D=0.035", "中くらい D=0.11", "強い雑音 D=0.6")):
        rng = np.random.default_rng(81)
        z = rng.standard_normal(n) * np.sqrt(2 * D * dt)
        x = np.empty(n)
        x[0] = -1.0
        for i in range(n - 1):
            x[i + 1] = x[i] + (x[i] - x[i] ** 3 + A0 * np.cos(Om * t[i])) * dt + z[i]
        a.plot(t[::5], x[::5], lw=0.5, color="C0")
        if D == 0.11:
            a.plot(t[::5], mean_path(A0, Om, D, dt, P, n)[::5], lw=1.4, color="k")
        a.plot(t, 1.6 * np.cos(Om * t), lw=0.9, color="C3", ls="--")
        a.set_title(lab, fontsize=9, loc="left")
        a.set_ylim(-2.3, 2.3)
        a.set_ylabel("位置 x")
    ax[-1].set_xlabel("時間（赤の破線は駆動の力の時間変化。縦の大きさは拡大）")
    fig.tight_layout()
    fig.savefig(OUT / "fig08_traj.pdf")
    plt.close(fig)


def snr():
    rows, fail = sim_ch08.main()
    assert fail == 0
    Ds = np.linspace(0.06, 0.45, 80)
    A0, Om = 0.02, 0.1
    k = np.array([kramers(D) for D in Ds])
    lam = 2 * k
    A2 = A0 / Ds * lam / np.sqrt(lam ** 2 + Om ** 2)
    R2 = (A0 / Ds) ** 2 * k / 4
    fps = [fp_reference(D, Om, N=800) for D in Ds]
    As = np.array([A0 * f["chi_s"] for f in fps])
    Rs = np.array([(A0 * f["chi_s"]) ** 2 / (4 * f["S_s"]) for f in fps])
    fig, ax = plt.subplots(1, 3, figsize=(6.8, 2.5))
    Dx = np.geomspace(0.02, 0.6, 80)
    fx = [fp_reference(D, Om, N=800) for D in Dx]
    ax[2].loglog(Dx, [(A0 * f["chi_x"]) ** 2 / (4 * f["S_x"]) for f in fx], color="C0")
    ax[2].loglog(Dx, A0 ** 2 / (8 * Dx), ":", color="k")
    ax[2].set_ylabel("位置 X の R と入力の値")
    ax[0].plot(Ds, A2, "--", color="C1", label="2状態模型（クラマースの率）")
    ax[0].plot(Ds, As, color="C0", label="二重井戸の線形応答")
    ax[1].plot(Ds, R2 * 1e4, "--", color="C1")
    ax[1].plot(Ds, Rs * 1e4, color="C0")
    for D, name, A, se, _, S, _, _, R in rows:
        if name in ("sign", "2state"):
            st = dict(marker="o" if name == "sign" else "s", color="C0" if name == "sign" else "C1",
                      ls="none", ms=4, mfc="none")
            ax[0].errorbar(D, A, yerr=2 * se, **st)
            ax[1].plot(D, R * 1e4, **st)
    ax[0].set_ylabel("線の振幅 A")
    ax[1].set_ylabel(r"信号対雑音比 R（$\times10^{-4}$）")
    for a in ax:
        a.set_xlabel("雑音の強さ D")
    ax[0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "fig08_snr.pdf")
    plt.close(fig)


def cvfig():
    D = np.geomspace(0.1, 8, 300)
    fig, ax = plt.subplots(figsize=(4.2, 2.6))
    ax.plot(D, [cv(d) for d in D], label=r"$\eta=0.5$（一周の時間が揺れる）")
    ax.plot(D, [cv(d, eta=0) for d in D], "--", label=r"$\eta=0$（一周の時間が一定）")
    ax.set_xscale("log")
    ax.set_ylim(0, 1.6)
    ax.set_xlabel("雑音の強さ D")
    ax.set_ylabel("間隔の変動係数 CV")
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "fig08_cv.pdf")
    plt.close(fig)


def gene():
    x = np.linspace(1e-3, 1 - 1e-3, 1000)
    y = np.linspace(-6, 6, 1000)
    xy = 1 / (1 + np.exp(-y))
    fig, ax = plt.subplots(1, 3, figsize=(6.8, 2.4))
    for s2, ls in ((1.0, ":"), (2.0, "--"), (6.0, "-")):
        for a, al, grid, xx, jac in ((ax[0], 0.0, x, x, 1.0), (ax[1], 1.0, x, x, 1.0),
                                     (ax[2], 0.0, y, xy, xy * (1 - xy))):
            p = np.exp(gene_logp(xx, s2, al)) * jac
            p /= np.trapz(p, grid)
            a.plot(grid, p, ls, lw=1.1, label=rf"$\sigma^2={s2:g}$")
    for a, title, xl in zip(ax, (r"(a) 伊藤型 $\alpha=0$", r"(b) $\alpha=1$", r"(c) 伊藤型を $y$ で見る"),
                            ("割合 x", "割合 x", r"$y=\log\{x/(1-x)\}$")):
        a.set_title(title, fontsize=9)
        a.set_xlabel(xl)
        a.set_ylim(bottom=0)
    ax[0].set_ylabel("定常密度")
    ax[2].legend(fontsize=7, frameon=False, loc="upper right", handlelength=1.2)
    fig.tight_layout()
    fig.savefig(OUT / "fig08_gene.pdf")
    plt.close(fig)


if __name__ == "__main__":
    traj()
    cvfig()
    gene()
    snr()
