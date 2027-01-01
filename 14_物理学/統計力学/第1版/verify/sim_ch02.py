"""第2章の数値実験（図 figs/ch02_sim.pdf）。負の温度の系と、ふつうの系を触れ合わせる。

使い方: python verify/sim_ch02.py   （合否の基準を外れたら AssertionError で非0終了。numba を使う）

モデル
    2準位系 NS = 200 個（それぞれ、低い準位 0 か高い準位 1）と、振動子 NO = 200 個（量子の数 0, 1, 2, ...）。
    準位の間隔は、どちらも同じ e0。エネルギーは e0 を単位として測る。全体の量子の数 M = 580 は変わらない。
    初め: 2準位系のうち 180 個が高い準位（どの 180 個かは乱数）。振動子には 400 個の量子を、等しい重みで配る。
動き
    400 個の中から、違う2個の組 (i, j) を、順番も区別して等しい確率で選び、i から j へ量子を1個移す。
    i に量子がないとき、または j が2準位系で既に高い準位にあるときは、何もしない。
    移す確率と戻す確率が等しいので、全体の量子の数が M のミクロ状態の上の、等しい重みの分布が、この動きで変わらない。
    また、どのミクロ状態からどのミクロ状態へも行ける。だから、長い時間の後の分布は、等しい重みの分布になる。
    1単位の時刻 = 400 回の試み（1個あたり平均1回、渡す側に選ばれる）。
理論（等しい重み）
    高い準位にいる2準位系の数 n の確率は  C(NS, n) C(M - n + NO - 1, NO - 1) に比例する（厳密）。
    定理2.2 の正規近似: n/N の密度の指数の2階微分から求めた分散。

結果を見る前に決めた基準（種 20261201, 20261202, 20261203。それぞれ独立な 2000 回。時刻 200 の値を1回につき1つ使う）
  S1  n の標本平均が、厳密な平均から、標準誤差の3倍以内（3つの種とも）
  S2  n の標本分散が、厳密な分散から、標準誤差の3倍以内（3つの種とも。標準誤差は厳密な4次の積率から計算する）
  S3  6000 回をまとめた n の度数を、期待度数 20 以上の階級に分けたカイ二乗適合度検定の p 値が 0.001 以上
  S4  2000 回の平均の n が、時刻 0, 1, 2, ..., 5 で減り続ける（エネルギーが2準位系から振動子へ流れる）
  S5  （失敗条件）時刻 1 の標本平均は、厳密な平均から標準誤差の 10 倍より離れている（止めるのが早すぎると合わない）
near(...) は、本文に載せた丸めた値の確認で、合否の基準とは別である（計算の後に加えた）。
"""
import math
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from numba import njit, prange
from scipy.special import gammaln
from scipy.stats import chi2, norm

FIGS = pathlib.Path(__file__).resolve().parent.parent / "figs"
NS, NO, M, N0 = 200, 200, 580, 180
SEEDS = (20261201, 20261202, 20261203)
REPS, TMAX = 2000, 200


@njit(parallel=True, cache=False)
def run(seeds, tmax):
    """n の時系列（回, 時刻）を返す。seeds は1回ごとの種"""
    reps, tot = len(seeds), NS + NO
    out = np.zeros((reps, tmax + 1), np.int64)
    for r in prange(reps):
        np.random.seed(seeds[r])
        q = np.zeros(tot, np.int64)
        perm = np.random.permutation(NS)
        for k in range(N0):
            q[perm[k]] = 1
        # 振動子: 量子 M-N0 個と仕切り NO-1 個を並べる並べ方を、等しい確率で選ぶ
        line = np.random.permutation(M - N0 + NO - 1)
        bars = np.sort(line[:NO - 1])
        prev = -1
        for k in range(NO - 1):
            q[NS + k] = bars[k] - prev - 1
            prev = bars[k]
        q[tot - 1] = M - N0 + NO - 1 - prev - 1
        n = N0
        out[r, 0] = n
        for t in range(1, tmax + 1):
            for _ in range(tot):
                i = np.random.randint(tot)
                j = np.random.randint(tot - 1)
                if j >= i:
                    j += 1
                if q[i] == 0 or (j < NS and q[j] == 1):
                    continue
                q[i] -= 1
                q[j] += 1
                n += (1 if j < NS else 0) - (1 if i < NS else 0)
            out[r, t] = n
        if q.sum() != M:
            out[r, tmax] = -1
    return out


def exact():
    n = np.arange(NS + 1)
    lw = gammaln(NS + 1) - gammaln(n + 1) - gammaln(NS - n + 1) + gammaln(M - n + NO) - gammaln(NO) - gammaln(M - n + 1)
    p = np.exp(lw - lw.max())
    return n, p / p.sum()


def near(x, y, tol, what):
    assert abs(x - y) <= tol, f"{what}: {x} != {y}"


def main():
    n, p = exact()
    mean = (n * p).sum()
    var = ((n - mean) ** 2 * p).sum()
    m4 = ((n - mean) ** 4 * p).sum()
    # 定理2.2: y = n/NS, rho = (M-n)/NO。log((1-y)/y) = log(1+1/rho) から y = rho/(1+2 rho)
    lo, hi = 0.0, 0.5
    for _ in range(80):
        y = (lo + hi) / 2
        rho = (M - NS * y) / NO
        lo, hi = (y, hi) if (1 - y) / y > 1 + 1 / rho else (lo, y)
    curv = 1 / (NS * y * (1 - y)) + 1 / (NO * rho * (1 + rho))   # -d^2 (log W)/dn^2
    print(f"厳密: 平均 {mean:.3f}, 分散 {var:.3f}; 定理2.2: 中心 {NS*y:.3f}, 分散 {1/curv:.3f}, y*={y:.4f}, rho*={rho:.4f}, "
          f"1/T(単位 kB/e0): 初め 2準位系 {math.log((1-.9)/.9):.3f}, 振動子 {math.log(1.5):.3f}, 終わり {math.log((1-y)/y):.4f}")
    allr = []
    for s in SEEDS:
        seeds = np.random.default_rng(s).integers(1, 2**31 - 1, REPS)
        x = run(seeds, TMAX)
        assert x.min() >= 0, "量子の総数が変わった"
        last = x[:, -1]
        se_m = math.sqrt(var / REPS)
        se_v = math.sqrt((m4 - var**2) / REPS)
        zm, zv = (last.mean() - mean) / se_m, (last.var(ddof=1) - var) / se_v
        z1 = (x[:, 1].mean() - mean) / (x[:, 1].std(ddof=1) / math.sqrt(REPS))
        print(f"種 {s}: 平均 {last.mean():.3f} (z={zm:.2f}), 分散 {last.var(ddof=1):.2f} (z={zv:.2f}), 時刻1の平均 {x[:,1].mean():.2f} (z={z1:.0f})")
        assert abs(zm) <= 3, "S1"
        assert abs(zv) <= 3, "S2"
        assert np.all(np.diff(x[:, :6].mean(0)) < 0), "S4"
        assert abs(z1) > 10, "S5"
        allr.append(x)
    x = np.concatenate(allr)
    last = x[:, -1]
    cnt, ex = np.bincount(last, minlength=NS + 1).astype(float), p * len(last)
    cells, a, b = [], 0.0, 0.0
    for c, e in zip(cnt, ex):
        a, b = a + c, b + e
        if b >= 20:
            cells.append([a, b]); a = b = 0.0
    cells[-1][0] += a; cells[-1][1] += b
    cells = np.array(cells)
    q = ((cells[:, 0] - cells[:, 1]) ** 2 / cells[:, 1]).sum()
    pv = chi2.sf(q, len(cells) - 1)
    print(f"適合度: 階級 {len(cells)}, カイ二乗 {q:.1f}, p = {pv:.3f}; まとめた平均 {last.mean():.3f} (標準誤差 {math.sqrt(var/len(last)):.3f}), 分散 {last.var(ddof=1):.2f}")
    assert pv >= 0.001, "S3"

    near(mean, 83.32, 0.005, "本文の厳密な平均"); near(var, 47.3, 0.05, "本文の厳密な分散"); near(NS * y, 83.24, 0.005, "本文の中心")
    near(1 / curv, 47.27, 0.005, "本文の正規近似の分散"); near(last.mean(), 83.25, 0.005, "本文の平均"); near(last.var(ddof=1), 46.8, 0.05, "本文の分散")
    near(pv, 0.67, 0.005, "本文の p"); near(x[:, 1].mean(), 124, 0.5, "時刻1の平均"); near(math.sqrt(var / len(last)), 0.09, 0.005, "標準誤差")
    m = x.mean(0)
    assert m[3] < 100, "時刻3までに半数を割る"
    bs, bo = np.log((1 - m / NS) / (m / NS)), np.log(1 + NO / (M - m))
    print("時刻 0..10 の平均の n:", np.round(m[:11], 1))
    print("平均が 100 を下回る時刻:", int(np.argmax(m < 100)), " 平衡の平均まで 1 以内になる時刻:", int(np.argmax(np.abs(m - mean) < 1)))

    B, O, G = "#1F4E79", "#B35C00", "#555555"
    plt.rcParams.update({"font.family": "Yu Gothic", "mathtext.fontset": "cm", "font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42})
    fig, ax = plt.subplots(1, 3, figsize=(7.6, 2.45))
    t = np.arange(31)
    for k in range(3):
        ax[0].plot(t, x[k, :31], color=B, lw=0.6, alpha=0.5)
    ax[0].plot(t, m[:31], color=B, lw=2); ax[0].axhline(mean, color=G, ls="--", lw=0.8)
    ax[0].axhline(100, color="#A12A2A", ls=":", lw=1); ax[0].text(30, 102, "半数", color="#A12A2A", ha="right", fontsize=8)
    ax[0].set_xlabel("時刻"); ax[0].set_title("高い準位にいる数 $n$", fontsize=9); ax[0].set_ylim(60, 185)
    ax[1].plot(t, bs[:31], color=B, lw=2); ax[1].plot(t, bo[:31], color=O, lw=2); ax[1].axhline(0, color=G, lw=0.6)
    ax[1].text(9, -0.75, "2準位系", color=B); ax[1].text(9, 0.5, "振動子", color=O); ax[1].set_ylim(-2.4, 1.0)
    ax[1].set_xlabel("時刻"); ax[1].set_title(r"$1/T$（単位 $k_B/\varepsilon_0$）", fontsize=9)
    nn = np.arange(55, 112)
    ax[2].bar(nn, cnt[nn] / len(last), width=1.0, color=B, alpha=0.3)
    ax[2].plot(nn, p[nn], color=B, lw=0, marker="o", ms=2.2)
    ax[2].plot(nn, norm.pdf(nn, NS * y, 1 / math.sqrt(curv)), color=O, lw=1.2)
    ax[2].set_xlabel("$n$"); ax[2].set_title("時刻 200 での割合", fontsize=9)
    fig.tight_layout(w_pad=1.6)
    fig.savefig(FIGS / "ch02_sim.pdf")
    plt.close(fig)
    print("OK")


if __name__ == "__main__":
    main()
