"""SV1 第3章：従属な打ち切りの下でのカプラン・マイヤー推定量の偏り（乱数を使う実験）。

設定（結果を見る前に固定した。本文の α をここでは v と書く）
  Θ ~ Ga(形状 1/v, 率 1)、Θ を与えて T, C は独立で、どちらも P(・>t | Θ) = exp{-Θ(e^{vt}-1)}。
  このとき T, C の周辺分布はどの v でも率1の指数分布で、同時生存関数は (e^{vt}+e^{vc}-1)^{-1/v}。
  v=0 は T, C が独立な率1の指数分布の場合とする。
  個体数 n=200、反復数 R=20000、時点 t0=log 2（真の生存確率 1/2）、シード 20261224。
  v ∈ {0, 0.5, 1, 2, 4}。

合否の基準（結果を見る前に固定した）
  (i)  v=0：平均と 1/2 の差が 3 MCSE 以内。
  (ii) v>0：平均と S#(t0)=(2e^{v t0}-1)^{-1/(2v)} の差が 3 MCSE 以内。
  どちらかが破れたら非0で終わる。

後から足した照合（結果を見た後に加えた。上の合否とは別に数える）
  (iii) 表3.1 に書いた推定値の平均とイベントの割合が、出力と丸めの範囲で一致する。
  (iv)  ケンドールの順位相関係数と理論値 v/(v+2) の差が 3 SE 以内。
  NumPy の版が違うと乱数列が変わり、(iii) が外れることがある。

出力：標準出力の表と、図 ../figs/ch03_bias.pdf。
使い方: python sim_ch03.py
"""
import pathlib
import platform
import sys
from math import log, sqrt

import numpy as np

SEED = 20261224
N, R, T0 = 200, 20000, log(2.0)
V = (0.0, 0.5, 1.0, 2.0, 4.0)
PRINTED = (0.5002, 0.5466, 0.5772, 0.6147, 0.6509)  # 本文の表3.1 の「推定値の平均」
CHUNK = 2000
FIG = pathlib.Path(__file__).resolve().parent.parent / "figs" / "ch03_bias.pdf"


def limit(v, t=T0):
    """カプラン・マイヤー推定量が近づく値 S#(t)"""
    return np.exp(-t) if v == 0 else (2 * np.exp(v * t) - 1) ** (-1 / (2 * v))


def draw(rng, v, size):
    e1, e2 = rng.exponential(size=size), rng.exponential(size=size)
    if v == 0:
        return e1, e2
    th = rng.gamma(1 / v, 1.0, size=size)
    return np.log1p(e1 / th) / v, np.log1p(e2 / th) / v


def km_at(t, c, t0):
    """各行を1標本とみて、時点 t0 のカプラン・マイヤー推定値を返す（同時刻は確率0）"""
    x, d = np.minimum(t, c), t <= c
    order = np.argsort(x, axis=1)
    x, d = np.take_along_axis(x, order, 1), np.take_along_axis(d, order, 1)
    at_risk = x.shape[1] - np.arange(x.shape[1])
    return np.where(d & (x <= t0), 1 - 1 / at_risk, 1.0).prod(axis=1)


def main():
    print(f"Python {platform.python_version()} / NumPy {np.__version__} / シード {SEED}")
    rows, failed, mismatch = [], False, []
    for v, ss, shown in zip(V, np.random.SeedSequence(SEED).spawn(len(V)), PRINTED):
        rng = np.random.default_rng(ss)
        est, conc, dead = [], [], []
        for _ in range(R // CHUNK):
            t, c = draw(rng, v, (CHUNK, N))
            est.append(km_at(t, c, T0))
            conc.append(np.sign((t[:, 0::2] - t[:, 1::2]) * (c[:, 0::2] - c[:, 1::2])).ravel())
            dead.append((t <= c).mean())
        est, conc = np.concatenate(est), np.concatenate(conc)
        mean, mcse = est.mean(), est.std(ddof=1) / sqrt(R)
        diff = mean - limit(v)
        good = abs(diff) <= 3 * mcse
        failed |= not good
        rows.append((v, mean, mcse, limit(v)))
        if f"{mean:.4f}" != f"{shown:.4f}" or f"{np.mean(dead):.2f}" != "0.50":
            mismatch.append(f"v={v}：表3.1 の値と違う")
        if abs(conc.mean() - v / (v + 2)) > 3 * conc.std() / sqrt(conc.size):
            mismatch.append(f"v={v}：順位相関が理論値と合わない")
        print(f"v={v:3.1f} 順位相関={conc.mean():.3f}(SE {conc.std() / sqrt(conc.size):.4f}) イベント割合={np.mean(dead):.3f} "
              f"平均={mean:.4f} MCSE={mcse:.5f} S#={limit(v):.4f} 真値との差={mean - 0.5:+.4f} "
              f"(平均-S#)/MCSE={diff / mcse:+.2f} {'合格' if good else '不合格'}")
    draw_figure(rows)
    if failed:
        sys.exit("基準を満たさない")
    if mismatch:
        sys.exit("照合が外れた：" + "、".join(mismatch))
    print("基準 (i)(ii) と照合 (iii)(iv) をすべて満たした")


def draw_figure(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"mathtext.fontset": "cm", "font.family": "serif", "font.size": 9, "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(3.5, 2.1))
    g = np.linspace(1e-3, 4.2, 300)
    ax.axhline(0, color="0.6", lw=0.8)
    ax.plot(g, [limit(v) - 0.5 for v in g], color="#1F4E79", lw=1.6)
    r = np.array(rows)
    ax.errorbar(r[:, 0], r[:, 1] - 0.5, yerr=3 * r[:, 2], fmt="o", ms=4, color="#A12A2A", capsize=2, lw=1)
    ax.set_xlabel(r"$\alpha$")
    ax.set_ylabel(r"$\widehat{S}(t_0)-S(t_0)$")
    ax.set_xlim(-0.15, 4.25)
    ax.set_ylim(-0.02, 0.18)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout(pad=0.3)
    FIG.parent.mkdir(exist_ok=True)
    fig.savefig(FIG, metadata={"CreationDate": None})


if __name__ == "__main__":
    main()
