"""PR2 第1章：分位点変換、F(X) の分布、2進展開の桁の振り分けの数値実験と図 fig:01-sim。

目的：本文の次の主張を、乱数で検査する（証明の代わりではない）。
  (A) 分位点変換（定理「分位点変換」）。例題の F（跳びと平らな部分をもつ）と、率1の指数分布。
  (B) F(X) の分布（定理「分布関数による変換」、反例「離散分布の F(X)」）。
      X は分位点変換を使わず、NumPy の指数乱数・二項乱数で作る（そうしないと F(F^{-1}(U)) を計算し直すだけになる）。
  (C) 1つの整数の2進の桁を重ならない組に分けた U1, U2 と、使い回した U, U'（定理「独立な一様乱数の列」、反例の (H2)）。

理論値と導出
  (A) P(X=0)=1/4, P(X=2)=1/2, E[X]=9/8（例題）。指数分布は E[X]=1, P(X>1)=1/e。
  (B) 指数分布では P(F(X)<=u)=u。Bin(3,1/2) では F の値が 1/8,1/2,7/8,1 なので P(F(X)<=0.3)=1/8, P(F(X)<=0.6)=1/2。
  (C) U1<1/4 は使う桁の先頭2つが 0 のことなので P(U1<1/4,U2<1/4)=1/16。15桁で切った U1, U2 は、
      {l/2^15} の上の独立な一様分布に従う。よって平均は m=(1-2^-15)/2、E[U1 U2]=m^2。
      U=0.b1b2..., U'=0.b2b3... では P(U<1/4,U'<1/4)=1/8。
      U は 60 桁、U' は 59 桁で切る。切らなければU=(b1+U')/2 なので
      E[UU']=E[U']/4+E[U'^2]/2。切り捨ての影響は 2^-50 より小さく、7/24 と比べる。

設定（結果を見る前に固定した）
  シード 20261224。標本数 N=4,000,000 を 40 個の独立な系列（SeedSequence.spawn）に分け、並列に計算する。
  桁の実験では、60 桁の一様な整数を 1 つの omega とみなす。U1 は番号 1,3,...,29、U2 は番号 2,6,...,58 の桁を使う。

合否の基準（結果を見る前に固定した）
  比較は 16 個。|推定値-理論値| <= z SE、z は両側確率 0.005/16 の値（約3.60）。かつ SE <= 0.02*|理論値|。
  失敗条件の確認：Bin(3,1/2) の P(F(X)<=0.3) は 0.3 から、使い回した桁の P(U<1/4,U'<1/4) は 1/16 から、
  それぞれ 10 SE 以上離れること。離れなければ、この実験は違いを見分けていない。

出力：標準出力の表と、図 ../figs/ch01_transform.pdf。
使い方: python sim_ch01.py
"""
import pathlib
import platform
import sys
from concurrent.futures import ThreadPoolExecutor
from math import exp, sqrt

import numpy as np
import scipy
from scipy import stats

SEED, N, STREAMS, K = 20261224, 4_000_000, 40, 16
Z = stats.norm.isf(0.005 / K / 2)
FIG = pathlib.Path(__file__).resolve().parent.parent / "figs" / "ch01_transform.pdf"
F_BIN = np.array([1, 4, 7, 8]) / 8


def digits(w, idx):
    """60桁の整数 w の、上から idx 番目の桁を並べて [0,1) の数にする"""
    out = np.zeros(w.shape)
    for j, k in enumerate(idx, 1):
        out += ((w >> np.uint64(60 - k)) & np.uint64(1)).astype(float) * 2.0 ** -j
    return out


IDX1 = [2 * j - 1 for j in range(1, 16)]
IDX2 = [2 * (2 * j - 1) for j in range(1, 16)]


def block(ss):
    rng = np.random.default_rng(ss)
    n = N // STREAMS
    u = rng.random(n)
    x = np.where(u <= 0.25, 0.0, np.where(u <= 0.5, 4 * u - 1, 2.0))
    e = -np.log1p(-u)
    fe = -np.expm1(-rng.standard_exponential(n))
    fb = F_BIN[rng.binomial(3, 0.5, n)]
    w = rng.integers(0, 2 ** 60, n, dtype=np.uint64)
    u1, u2 = digits(w, IDX1), digits(w, IDX2)
    v = w.astype(float) / 2.0 ** 60
    v2 = (w & np.uint64(2 ** 59 - 1)).astype(float) / 2.0 ** 59
    cols = [x == 0, x == 2, x, e, e > 1, fe <= 0.1, fe <= 0.3, fe <= 0.9, fb <= 0.3, fb <= 0.6,
            u1, u2, u1 * u2, (u1 < 0.25) & (u2 < 0.25), v * v2, (v < 0.25) & (v2 < 0.25)]
    cols = [c.astype(float) for c in cols]
    pts = (fe[:2000], fb[:2000], u1[:1500], u2[:1500], v[:1500], v2[:1500])
    return [c.sum() for c in cols], [(c * c).sum() for c in cols], pts


m = (1 - 2.0 ** -15) / 2
NAMES = ["P(X=0)", "P(X=2)", "E[X]", "Exp: E[X]", "Exp: P(X>1)", "Exp: P(F(X)<=0.1)", "Exp: P(F(X)<=0.3)",
         "Exp: P(F(X)<=0.9)", "Bin: P(F(X)<=0.3)", "Bin: P(F(X)<=0.6)", "E[U1]", "E[U2]", "E[U1U2]",
         "P(U1<1/4,U2<1/4)", "E[UU']", "P(U<1/4,U'<1/4)"]
TRUE = [1 / 4, 1 / 2, 9 / 8, 1, exp(-1), 0.1, 0.3, 0.9, 1 / 8, 1 / 2, m, m, m * m, 1 / 16, 7 / 24, 1 / 8]


def main():
    print(f"Python {platform.python_version()}, NumPy {np.__version__}, SciPy {scipy.__version__}")
    print(f"seed={SEED}, N={N}, streams={STREAMS}, z={Z:.3f}")
    with ThreadPoolExecutor() as ex:
        res = list(ex.map(block, np.random.SeedSequence(SEED).spawn(STREAMS)))
    s1 = np.sum([r[0] for r in res], axis=0)
    s2 = np.sum([r[1] for r in res], axis=0)
    est = s1 / N
    se = np.sqrt((s2 / N - est ** 2) / (N - 1))
    assert len(TRUE) == len(NAMES) == len(est) == K
    ok, worst = True, 0.0
    for nm, e, s, t in zip(NAMES, est, se, TRUE):
        d = abs(e - t) / s
        worst = max(worst, d)
        good = d <= Z and s <= 0.02 * abs(t)
        ok &= good
        print(f"{nm:20s} est={e:.6f} true={t:.6f} SE={s:.1e} |diff|/SE={d:.2f} {'ok' if good else 'NG'}")
    print(f"max |diff|/SE = {worst:.2f}")
    sep1, sep2 = abs(est[8] - 0.3) / se[8], abs(est[15] - 1 / 16) / se[15]
    print(f"separation: Bin vs uniform {sep1:.0f} SE, reused digits vs independent {sep2:.0f} SE")
    ok &= sep1 > 10 and sep2 > 10
    draw(res[0][2])
    if not ok:
        sys.exit("FAILED")
    print("sim_ch01: ok")


def draw(pts):
    import matplotlib
    matplotlib.use("pdf")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "Yu Gothic", "mathtext.fontset": "cm", "font.size": 9, "pdf.fonttype": 42})
    fe, fb, u1, u2, v, v2 = pts
    blue, orange, gray = "#1F4E79", "#B35C00", "#777777"
    fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.65), constrained_layout=True)
    g = np.linspace(0, 1, 2001)
    ax[0].plot([0, 1], [0, 1], color=gray, lw=0.8, ls="--")
    ax[0].plot(g, np.searchsorted(np.sort(fe), g, side="right") / len(fe), color=blue, lw=1.4)
    ax[0].plot(g, np.searchsorted(np.sort(fb), g, side="right") / len(fb), color=orange, lw=1.4)
    ax[0].text(0.03, 0.62, "指数分布", color=blue, transform=ax[0].transAxes)
    ax[0].text(0.52, 0.10, "二項分布", color=orange, transform=ax[0].transAxes)
    ax[0].set(xlabel=r"$u$", ylabel=r"$F(X)\leq u$ の割合", title=r"$F(X)$ の経験分布関数")
    ax[1].plot(u1, u2, ".", ms=1.6, color=blue)
    ax[1].set(xlabel=r"$U_1$", ylabel=r"$U_2$", title="重ならない桁")
    ax[2].plot(v, v2, ".", ms=1.6, color=orange)
    ax[2].set(xlabel=r"$U$", ylabel=r"$U'$", title="使い回した桁")
    for a in ax:
        a.set_xlim(0, 1)
        a.set_ylim(0, 1)
        a.set_aspect("equal")
        a.set_xticks([0, 0.5, 1])
        a.set_yticks([0, 0.5, 1])
        a.title.set_fontsize(9)
    FIG.parent.mkdir(exist_ok=True)
    fig.savefig(FIG, metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
