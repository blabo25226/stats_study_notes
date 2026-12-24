"""PR2 第3章：条件付き期待値の数値実験と図 fig:03-sim。

目的：本文の次の主張を乱数で検査する（証明の代わりではない）。
  (A) X~U(0,1), Y=sin(2 pi X)+eps, eps~N(0,1/4) のとき、m 等分の区間ごとの平均 E[Y|X_m] による予測の
      平均二乗誤差が 1/4+(1/2){1-(sin(pi/m)/(pi/m))^2} で、E[Y|X] の誤差 1/4 に近づくこと。
      最もよい1次式の誤差は 1/4+1/2-3/pi^2。
  (B) (X,Y) が (0,1)^2 上一様のとき、A_h={|Y-X|<h}、B_h={|Y/X-1|<h} について
      E[X|A_h]=1/2、E[X|B_h]=(4+5h+2h^2)/(3(1+h)(2+h))（h->0 で 1/2 と 2/3）。

設定（結果を見る前に固定した）
  シード 20261226。独立な 40 系列（SeedSequence.spawn）に分け、並列に計算する。
  (A) 全部で 400 万組。(B) 全部で 4000 万組。
  失敗条件の実験：500 組の標本から区間平均を推定した予測の誤差（学習標本 400 組分の平均。各予測の誤差は、
  区間平均の誤差を式で積分して求め、検査用の標本を使わない。標本のない区間は全体の平均を使う）。

合否の基準（結果を見る前に固定した）
  比較は 12 個。|推定値-理論値| <= z SE、z は両側確率 0.005/12 の値（約3.53）。かつ SE <= 0.01*|理論値|。
  失敗条件の確認：(i) 500 組の標本では、m=250 の誤差が m=16 の誤差より 5 SE 以上大きいこと。
  (ii) h=0.01 で、E[X|B_h] と E[X|A_h] の推定値の差が 20 SE 以上であること。

出力：標準出力の表と、図 ../figs/ch03_condexp.pdf。
使い方: python sim_ch03.py
"""
import pathlib
import platform
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import scipy
from scipy import stats

SEED, STREAMS, K = 20261226, 40, 12
NA, NB = 4_000_000, 40_000_000
MS, HS = (4, 8, 16, 64), (0.2, 0.05, 0.01)
NTRAIN, NREP = 500, 400
SIG = 0.5
Z = stats.norm.isf(0.005 / K / 2)
FIG = pathlib.Path(__file__).resolve().parent.parent / "figs" / "ch03_condexp.pdf"


def mse_bin(m):
    """m 等分の区間平均による予測の平均二乗誤差（m>=3）"""
    m = np.asarray(m, float)
    return SIG ** 2 + 0.5 * (1 - (np.sin(np.pi / m) / (np.pi / m)) ** 2)


MSE_LIN = SIG ** 2 + 0.5 - 3 / np.pi ** 2


def bin_mean(m):
    """sin(2 pi x) の区間 j での平均"""
    return np.sin(np.pi / m) / (np.pi / m) * np.sin((2 * np.arange(m) + 1) * np.pi / m)


def cond_b(h):
    return (4 + 5 * h + 2 * h * h) / (3 * (1 + h) * (2 + h))


def moments(v):
    return np.array([v.size, v.sum(), (v * v).sum()])


def block_a(ss):
    rng = np.random.default_rng(ss)
    n = NA // STREAMS
    x = rng.random(n)
    y = np.sin(2 * np.pi * x) + SIG * rng.standard_normal(n)
    out = [moments((y - bin_mean(m)[(m * x).astype(int)]) ** 2) for m in MS]
    out.append(moments((y - np.sin(2 * np.pi * x)) ** 2))
    out.append(moments((y + 6 / np.pi * (x - 0.5)) ** 2))  # 傾きは Cov/Var=-(1/2pi)*12
    return np.array(out)


def block_b(ss):
    rng = np.random.default_rng(ss)
    n = NB // STREAMS
    x, y = rng.random(n), rng.random(n)
    d = np.abs(y - x)
    return np.array([moments(x[c]) for h in HS for c in (d < h, d < h * x)])


def train(ss, ms):
    """500 組から推定した区間平均の、予測としての平均二乗誤差（条件付きで厳密に計算）"""
    rng = np.random.default_rng(ss)
    x = rng.random(NTRAIN)
    y = np.sin(2 * np.pi * x) + SIG * rng.standard_normal(NTRAIN)
    out = []
    for m in ms:
        j = (m * x).astype(int)
        c = np.bincount(j, minlength=m)
        s = np.bincount(j, weights=y, minlength=m)
        est = np.where(c > 0, s / np.maximum(c, 1), y.mean())
        out.append(mse_bin(m) + np.mean((est - bin_mean(m)) ** 2))
    return out


def summarize(M):
    n, s, q = M
    mean = s / n
    return mean, np.sqrt((q / n - mean ** 2) / (n - 1))


def main():
    print(f"Python {platform.python_version()}, NumPy {np.__version__}, SciPy {scipy.__version__}")
    print(f"seed={SEED}, streams={STREAMS}, NA={NA}, NB={NB}, z={Z:.3f}")
    sa, sb, st, sp = np.random.SeedSequence(SEED).spawn(4)
    tm = [3, 4, 6, 8, 12, 16, 24, 32, 64, 125, 250]
    with ThreadPoolExecutor() as ex:
        A = sum(ex.map(block_a, sa.spawn(STREAMS)))
        B = sum(ex.map(block_b, sb.spawn(STREAMS)))
        T = np.array(list(ex.map(lambda s: train(s, tm), st.spawn(NREP))))
    rows = [(f"MSE bins m={m}", A[i], float(mse_bin(m))) for i, m in enumerate(MS)]
    rows += [("MSE E[Y|X]", A[4], SIG ** 2), ("MSE linear", A[5], MSE_LIN)]
    for i, h in enumerate(HS):
        rows += [(f"E[X|A_h] h={h}", B[2 * i], 0.5), (f"E[X|B_h] h={h}", B[2 * i + 1], cond_b(h))]
    assert len(rows) == K
    ok, worst, est = True, 0.0, {}
    for nm, M, t in rows:
        e, s = summarize(M)
        est[nm] = (e, s)
        d = abs(e - t) / s
        good = d <= Z and s <= 0.01 * abs(t)
        ok &= good
        worst = max(worst, d)
        print(f"{nm:18s} est={e:.5f} theory={t:.5f} SE={s:.5f} n={int(M[0])} |diff|/SE={d:.2f} {'ok' if good else 'NG'}")
    print(f"max |diff|/SE = {worst:.2f}")
    d = T[:, tm.index(250)] - T[:, tm.index(16)]
    sep1 = d.mean() / (d.std(ddof=1) / np.sqrt(NREP))
    (ea, s1), (eb, s2) = est["E[X|A_h] h=0.01"], est["E[X|B_h] h=0.01"]
    sep2 = (eb - ea) / np.hypot(s1, s2)
    print("trained MSE:", {m: round(v, 4) for m, v in zip(tm, T.mean(0))})
    print(f"m=250 minus m=16: {d.mean():.4f} ({sep1:.0f} SE);  B_h minus A_h: {eb - ea:.4f} ({sep2:.0f} SE)")
    ok &= bool(sep1 > 5 and sep2 > 20)
    draw(sp, tm, T.mean(0), est)
    if not ok:
        sys.exit("FAILED")
    print("sim_ch03: ok")


def draw(ss, tm, tmse, est):
    import matplotlib
    matplotlib.use("pdf")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "Yu Gothic", "mathtext.fontset": "cm", "font.size": 9, "pdf.fonttype": 42})
    blue, orange, gray = "#1F4E79", "#B35C00", "#777777"
    fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.7), constrained_layout=True)
    rng = np.random.default_rng(ss)
    x = rng.random(NTRAIN)
    y = np.sin(2 * np.pi * x) + SIG * rng.standard_normal(NTRAIN)
    ax[0].plot(x, y, ".", ms=2.2, color=gray, alpha=0.55)
    u = np.linspace(0, 1, 300)
    ax[0].plot(u, np.sin(2 * np.pi * u), color=blue, lw=1.5)
    c = np.bincount((8 * x).astype(int), minlength=8)
    mean = np.bincount((8 * x).astype(int), weights=y, minlength=8) / c
    for j in range(8):
        ax[0].plot([j / 8, (j + 1) / 8], [mean[j]] * 2, color=orange, lw=2)
    ax[0].text(0.50, 0.90, r"曲線 $E[Y\mid X]$", color=blue, transform=ax[0].transAxes)
    ax[0].text(0.04, 0.04, "階段：区間平均", color=orange, transform=ax[0].transAxes)
    ax[0].set(xlabel="$X$", title="$Y$ と、8区間の平均", ylim=(-2.6, 2.8))
    g = np.geomspace(3, 300, 200)
    ax[1].semilogx(g, mse_bin(g), color=blue, lw=1.4)
    ax[1].plot(MS, [est[f"MSE bins m={m}"][0] for m in MS], "o", color=blue, ms=4.5)
    ax[1].plot(tm, tmse, "^", color=orange, ms=4.5)
    ax[1].axhline(SIG ** 2, color=gray, lw=0.8, ls="--")
    ax[1].text(3.2, SIG ** 2 - 0.022, r"$E[Y\mid X]$ の誤差 $\sigma^2$", color=gray)
    ax[1].text(3.4, 0.452, "三角：500組から推定", color=orange)
    ax[1].text(4.6, 0.352, "理論値", color=blue)
    ax[1].set(xlabel="区間の数 $m$", title="平均二乗誤差", ylim=(0.22, 0.475), xticks=[4, 16, 64, 250])
    ax[1].set_xticklabels(["4", "16", "64", "250"])
    ax[1].minorticks_off()
    hh = np.linspace(0, 0.3, 100)
    ax[2].plot(hh, np.full_like(hh, 0.5), color=blue, lw=1.4)
    ax[2].plot(hh, cond_b(hh), color=orange, lw=1.4)
    for k, col, mk in (("A", blue, "o"), ("B", orange, "s")):
        ax[2].plot(HS, [est[f"E[X|{k}_h] h={h}"][0] for h in HS], mk, color=col, ms=4.5)
    ax[2].text(0.02, 0.618, r"$E[X\mid B_h]$（比が1に近い）", color=orange, ha="left", fontsize=8)
    ax[2].text(0.02, 0.513, r"$E[X\mid A_h]$（差が0に近い）", color=blue, ha="left", fontsize=8)
    ax[2].axhline(2 / 3, color=gray, lw=0.8, ls="--")
    ax[2].set(xlabel="$h$", title="2つの近似", ylim=(0.46, 0.70), xlim=(-0.01, 0.31), yticks=[0.5, 0.55, 0.6, 2 / 3])
    ax[2].set_yticklabels(["1/2", "0.55", "0.60", "2/3"])
    for a in ax:
        a.title.set_fontsize(9)
    FIG.parent.mkdir(exist_ok=True)
    fig.savefig(FIG, metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
