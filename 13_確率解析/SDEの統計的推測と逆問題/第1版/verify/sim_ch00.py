"""序章の数値実験と図（PR9-0）。

目的
  (A) 図0.1：OU過程 dX=-theta X dt + sigma dW の道を1本作り、5通りの観測の見方を並べる（合否はない）。
  (B) 命題「ドリフトつきブラウン運動の最尤推定量」の2つの式を、乱数で確かめる。
      E1 = Var(mu_hat) = sigma^2/T、E2 = E[(s_hat - sigma^2)^2] = sigma^4 (2n-1)/n^2。

実行前に固定した設定（結果を見てから変えない）
  シード 20261225（SeedSequence から条件ごとに独立な流れを作る）。
  mu=0.5, sigma=1.3。(T,n) = (4,100), (4,1000), (16,400)。反復 N=40000。
  比較は E1, E2 × 3条件 = 6個。
  合格基準：各比較で |推定値 - 理論値| <= z*SE、z は両側確率 0.005/6 の正規分位点（付表ではなく statistics.NormalDist で計算）、
            かつ SE <= 0.02*|理論値|。
  失敗条件：1つでも基準を外したら非0で終了する。シードを替えて通るまで試すことはしない。
  刻み幅・打ち切りの誤差はない（ブラウン運動の増分は厳密に生成する）。
"""
import pathlib
import platform
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from statistics import NormalDist

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

SEED = 20261225
ROOT = pathlib.Path(__file__).resolve().parents[1]


def figure(rng: np.random.Generator) -> None:
    theta, sigma, x0, T, h = 1.0, 1.0, 1.5, 4.0, 0.001
    m = round(T / h)
    a = np.exp(-theta * h)
    sd = sigma * np.sqrt((1 - a * a) / (2 * theta))
    z = rng.standard_normal(m)
    x = np.empty(m + 1)
    x[0] = x0
    for k in range(m):  # 厳密な遷移分布
        x[k + 1] = a * x[k] + sd * z[k]
    t = np.linspace(0, T, m + 1)
    delta = 0.5
    step = round(delta / h)
    idx = np.arange(0, m + 1, step)
    noisy = x[idx] + 0.3 * rng.standard_normal(len(idx))
    means = [np.trapz(x[i:i + step + 1], dx=h) / delta for i in idx[:-1]]

    # 図の日本語は TeX Live の IPAex ゴシックを使う。本文幅の 0.95 倍（約6インチ）でほぼ等倍になる
    font = subprocess.run(["kpsewhich", "ipaexg.ttf"], capture_output=True, text=True, check=True).stdout.strip()
    font_manager.fontManager.addfont(font)
    plt.rcParams["font.family"] = font_manager.FontProperties(fname=font).get_name()
    plt.rcParams["pdf.fonttype"] = 42
    fig, axes = plt.subplots(3, 2, figsize=(6.0, 4.6), sharex=True, sharey=True)
    ax = axes.ravel()
    blue, orange, gray = "#1F4E79", "#B35C00", "#BBBBBB"
    ax[0].plot(t, x, color=blue, lw=0.6)
    ax[0].set_title("(a) 連続観測", fontsize=9)
    for k in range(1, 5):
        ax[k].plot(t, x, color=gray, lw=0.4)
    ax[1].plot(t[idx], x[idx], "o", color=blue, ms=3)
    ax[1].set_title("(b) 離散観測", fontsize=9)
    ax[2].plot(t[idx], noisy, "x", color=orange, ms=4)
    ax[2].set_title("(c) 雑音つきの離散観測", fontsize=9)
    for i, v in zip(idx[:-1], means):
        ax[3].plot([t[i], t[i] + delta], [v, v], color=orange, lw=1.8)
    ax[3].set_title("(d) 区間の時間平均", fontsize=9)
    ax[4].plot([T], [x[-1]], "o", color=blue, ms=4, clip_on=False)
    ax[4].set_title("(e) 1時点", fontsize=9)
    ax[5].axis("off")
    for k in range(5):
        ax[k].tick_params(labelsize=8)
        ax[k].set_xlim(0, T)
    for k in (3, 4):
        ax[k].set_xlabel("時刻 $t$", fontsize=9)
    ax[3].tick_params(labelbottom=True)
    for k in (0, 2, 4):
        ax[k].set_ylabel("状態", fontsize=9)
    fig.tight_layout()
    fig.savefig(ROOT / "figs" / "ch00_views.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def one_condition(args):
    ss, T, n, N, mu, sigma = args
    rng = np.random.default_rng(ss)
    d = T / n
    muh = np.empty(N)
    sh = np.empty(N)
    block = 2000
    for s in range(0, N, block):
        D = mu * d + sigma * np.sqrt(d) * rng.standard_normal((block, n))
        mh = D.sum(axis=1) / T
        muh[s:s + block] = mh
        sh[s:s + block] = ((D - mh[:, None] * d) ** 2).sum(axis=1) / (n * d)
    return muh, sh


def main() -> int:
    print("python", platform.python_version(), "numpy", np.__version__)
    mu, sigma, N = 0.5, 1.3, 40000
    conds = [(4.0, 100), (4.0, 1000), (16.0, 400)]
    streams = np.random.SeedSequence(SEED).spawn(len(conds) + 1)
    (ROOT / "figs").mkdir(exist_ok=True)
    figure(np.random.default_rng(streams[-1]))
    with ThreadPoolExecutor(3) as ex:
        res = list(ex.map(one_condition, [(streams[i], T, n, N, mu, sigma) for i, (T, n) in enumerate(conds)]))
    z = NormalDist().inv_cdf(1 - 0.005 / 6 / 2)
    bad = 0
    for (T, n), (muh, sh) in zip(conds, res):
        # 平均が mu と分かっているので、分散は (muh-mu)^2 の平均で推定する
        for name, sample, theory in [
            ("Var(muh)", (muh - mu) ** 2, sigma ** 2 / T),
            ("MSE(sh)", (sh - sigma ** 2) ** 2, sigma ** 4 * (2 * n - 1) / n ** 2),
        ]:
            est = sample.mean()
            se = sample.std(ddof=1) / np.sqrt(N)
            ok = abs(est - theory) <= z * se and se <= 0.02 * abs(theory)
            bad += not ok
            print(f"T={T:g} n={n} {name}: theory {theory:.6g} est {est:.6g} SE {se:.2g} "
                  f"diff/SE {(est - theory) / se:+.2f} {'OK' if ok else 'NG'}")
    print(f"z={z:.3f} failures={bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
