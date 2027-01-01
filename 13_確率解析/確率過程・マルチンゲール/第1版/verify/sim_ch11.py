"""PR3 第11章：3次元ブラウン運動の E[1/|x+W_t|] と、e^{W_t-t/2} の道の数値実験と、図 fig:11-sim。

目的：公式 E[1/|x+W_t|] = (2Φ(r/√t)-1)/r（eq:11-inv、r=|x|=1）と、P(e^{W_t-t/2} >= 1) = Φ(-√t/2) を検査する
  （証明の代わりではない）。

設定（結果を見る前に固定した）
  シード 20270103。8 本の独立な系列（SeedSequence.spawn）、1本 50万、合計 N=400万。並列に計算する。
  (i) は時刻 t=0.1, 0.5, 1, 4, 25 ごとに、独立な3次元正規乱数から x+W_t を直接作る（時間の離散化の誤差はない）。
  (ii) は t=1, 4, 20 ごとに、W_t を直接作る。
  右の図の道は、別の系列（9本目）で、[0,20] を 2000 等分した格子の上に 8 本作る。

比べる量
  (i)  1/|x+W_t| の標本平均と (2Φ(1/√t)-1)。
  (ii) e^{W_t-t/2} >= 1 となる割合と Φ(-√t/2)。

標準誤差
  (i) は理論値を使う：E[1/|x+W_t|^2] を、動径の密度（eq:11-radial）の数値積分で求める。1/|x+W_t| の3次以上のモーメントは
  無限大なので、標本から計算した標準誤差は当てにならないからである。(ii) は二項分布の理論値を使う。

合否の基準（結果を見る前に固定した）
  上の 8 個の比較のどれも |推定値-理論値| <= 4 SE。(i) の SE は 0.0005 以下。
  失敗条件の確認：マルチンゲールなら期待値は 1 のはずである。t=0.5, 1, 4, 25 で、標本平均は 1 から 4 SE を超えて外れること。

出力：標準出力の表と、図 ../figs/ch11_sim.pdf。
使い方: python sim_ch11.py
"""
import pathlib
import platform
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.integrate import quad
from scipy.stats import norm

SEED, NSEQ, PER = 20270103, 8, 500_000
N = NSEQ * PER
TI = (0.1, 0.5, 1.0, 4.0, 25.0)
TE = (1.0, 4.0, 20.0)
FIG = pathlib.Path(__file__).resolve().parent.parent / "figs" / "ch11_sim.pdf"


def mean_inv(t):
    return 2 * norm.cdf(1 / np.sqrt(t)) - 1


def second_inv(t):
    """E[1/|x+W_t|^2]（r=1）。動径の密度 ρ{φ_t(ρ-1)-φ_t(ρ+1)} の数値積分"""
    s = np.sqrt(t)
    f = lambda p: (norm.pdf(p, 1, s) - norm.pdf(p, -1, s)) / p
    return quad(f, 0, 1, limit=200)[0] + quad(f, 1, 1 + 40 * s, limit=400, points=[1 + s, 1 + 5 * s])[0]


def work(ss):
    rng = np.random.default_rng(ss)
    a = []
    for t in TI:
        y = np.sqrt(t) * rng.standard_normal((PER, 3))
        y[:, 0] += 1.0
        a.append((1 / np.sqrt((y**2).sum(axis=1))).sum())
    b = [(np.sqrt(t) * rng.standard_normal(PER) >= t / 2).sum() for t in TE]
    return np.array(a), np.array(b)


def main():
    print(f"Python {platform.python_version()}, NumPy {np.__version__}, seed={SEED}, N={N}")
    seqs = np.random.SeedSequence(SEED).spawn(NSEQ + 1)
    with ProcessPoolExecutor() as ex:
        res = list(ex.map(work, seqs[:NSEQ]))
    a = sum(r[0] for r in res) / N
    b = sum(r[1] for r in res) / N
    z, ok, far = [], True, []
    for t, m in zip(TI, a):
        th = mean_inv(t)
        se = np.sqrt((second_inv(t) - th**2) / N)
        z.append(abs(m - th) / se)
        ok &= se <= 5e-4
        if t >= 0.5:
            far.append(abs(m - 1) / se)
        print(f"E 1/|x+W_t| t={t:>4}: est={m:.5f} theory={th:.5f} SE={se:.5f} z={z[-1]:.2f}")
    for t, m in zip(TE, b):
        th = norm.cdf(-np.sqrt(t) / 2)
        se = np.sqrt(th * (1 - th) / N)
        z.append(abs(m - th) / se)
        print(f"P(L_t>=1)   t={t:>4}: est={m:.5f} theory={th:.5f} SE={se:.5f} z={z[-1]:.2f}")
    print(f"max |diff|/SE = {max(z):.2f} ({len(z)} comparisons)")
    print(f"failure check: min |est-1|/SE (t>=0.5) = {min(far):.0f}")
    draw(a, np.random.default_rng(seqs[NSEQ]))
    if not (max(z) <= 4 and ok and min(far) > 4):
        sys.exit("FAILED")
    print("sim_ch11: ok")


def draw(a, rng):
    import matplotlib
    matplotlib.use("pdf")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "Yu Gothic", "mathtext.fontset": "cm", "font.size": 9, "pdf.fonttype": 42})
    fig, (p, q) = plt.subplots(1, 2, figsize=(6.7, 2.6), constrained_layout=True)
    g = np.geomspace(0.05, 40, 300)
    p.semilogx(g, mean_inv(g), color="#1F4E79", lw=1.3)
    p.semilogx(TI, a, "o", color="#B35C00", ms=4.5)
    p.axhline(1, color="#666666", lw=0.9, ls="--")
    p.set(xlabel="$t$", ylim=(0, 1.1), title="$1/|x+W_t|$ の期待値")
    n = 2000
    t = np.linspace(0, 20, n + 1)
    W = np.concatenate([np.zeros((8, 1)), np.cumsum(rng.standard_normal((8, n)) * np.sqrt(20 / n), axis=1)], axis=1)
    q.plot(t, (W - t / 2).T / np.log(10), color="#1F4E79", lw=0.6, alpha=0.75)
    q.axhline(0, color="#666666", lw=0.9, ls="--")
    q.set(xlabel="$t$", xlim=(0, 20), title="$\\log_{10}L_t$（8本の道）")
    for v in (p, q):
        v.title.set_fontsize(9)
        v.spines[["top", "right"]].set_visible(False)
    FIG.parent.mkdir(exist_ok=True)
    fig.savefig(FIG, metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
