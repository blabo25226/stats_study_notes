"""PR3 第8章：シャウダー関数によるブラウン運動の生成、二次変分、1次の変動の数値実験と、図 fig:08-sim。

目的：レヴィ・チェシェルスキの級数（thm:lc）で作った道の共分散が s∧t に合うこと、一様分割の二乗和 Q_n の
  平均 t と平均二乗誤差 2t^2/n（thm:qv）、1次の変動 V_n の平均 sqrt(2nt/π) と分散 t(1-2/π)（eq:08-v1）を
  検査する（証明の代わりではない）。

設定（結果を見る前に固定した）
  シード 20270102。8 本の独立な系列（SeedSequence.spawn）、1本 5千、合計 N=4万本の道。並列に計算する。t=1。
  道は、W_1=Z_0 と、レベル n=0..9 のシャウダー関数の係数 Z_{n,k} から、格子 k/1024 の上で作る
  （格子の上では、レベル 10 以上の項は 0 なので、打ち切りの誤差はない）。
  Q_n と V_n は、同じ道を n=16, 64, 256, 1024 等分して計算する。

比べる量
  (i)   E[W_s W_t]、s,t ∈ {1/4, 1/2, 11/16, 1}（10 組）と s∧t。
  (ii)  Q_n の平均と 1、(Q_n-1)^2 の平均と 2/n。
  (iii) V_n の平均と sqrt(2n/π)、(V_n-sqrt(2n/π))^2 の平均と 1-2/π。
  (iv)  レベル n の項 F_n の sup_t|F_n(t)| の平均と、2^{-n/2-1} E[max_{k<2^n}|Z_k|]（1次元の数値積分）。n=0..9。

合否の基準（結果を見る前に固定した）
  上の 36 個の比較のどれも |推定値-理論値| <= 4 SE。
  分解能：(ii) の平均の SE は 0.002 以下、(ii) の平均二乗誤差の SE は理論値の 2% 以下。
  失敗条件の確認（どれも 4 SE を超えて外れること）：
    (F1) W の代わりに sqrt(t) Z（道は連続、各時刻の分布は同じ、増分は独立でない）を使うと、Q_1024 の平均が 1 から外れる。
    (F2) 道を見てから、2進の分割の中で二乗和が最大のものを選ぶと、平均が 1 を超える。
         深さ 4, 6, 8, 10 で、選べる分割が増えるほど大きくなる。

出力：標準出力の表と、図 ../figs/ch08_sim.pdf。
使い方: python sim_ch08.py
"""
import pathlib
import platform
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.integrate import quad
from scipy.special import erf

SEED, NSEQ, PER, LEV = 20270102, 8, 5_000, 10
N, M = NSEQ * PER, 2**LEV
NS = (16, 64, 256, 1024)
PTS = (256, 512, 704, 1024)
DEPTHS = (4, 6, 8, 10)
FIG = pathlib.Path(__file__).resolve().parent.parent / "figs" / "ch08_sim.pdf"


def schauder(n, k, t):
    """g_{n,k}(t)=∫_0^t h_{n,k}：区間 [k2^-n,(k+1)2^-n] の上の、高さ 2^{-n/2-1} の三角形"""
    u = t * 2**n - k
    return 2 ** (-n / 2) * np.clip(np.minimum(u, 1 - u), 0, None)


def paths(rng, size):
    """格子 0,1/M,...,1 の上の道と、レベルごとの sup|F_n|、部分和"""
    t = np.arange(M + 1) / M
    W = rng.standard_normal((size, 1)) * t
    sup, partial = [], [W[0].copy()]
    for n in range(LEV):
        z = rng.standard_normal((size, 2**n))
        k = np.minimum((t * 2**n).astype(int), 2**n - 1)
        F = z[:, k] * schauder(n, k, t)
        sup.append(np.abs(F).max(axis=1))
        W += F
        partial.append(W[0].copy())
    return W, np.array(sup), np.array(partial)


def tree(W, depth):
    """深さ depth までの2進の分割のうち、二乗和が最大のものの値（後ろから順に最大をとる）"""
    X = W[:, :: M // 2**depth]
    best = np.diff(X, axis=1) ** 2
    for d in range(depth - 1, -1, -1):
        X = X[:, ::2]
        best = np.maximum(np.diff(X, axis=1) ** 2, best[:, ::2] + best[:, 1::2])
    return best[:, 0]


def work(ss):
    rng = np.random.default_rng(ss)
    W, sup, partial = paths(rng, PER)
    cov = np.array([W[:, a] * W[:, b] for i, a in enumerate(PTS) for b in PTS[i:]])
    Q = np.array([(np.diff(W[:, :: M // n], axis=1) ** 2).sum(axis=1) for n in NS])
    V = np.array([np.abs(np.diff(W[:, :: M // n], axis=1)).sum(axis=1) for n in NS])
    T = np.array([tree(W, d) for d in DEPTHS])
    s = np.sqrt(np.arange(M + 1) / M)
    F1 = W[:, -1] ** 2 * (np.diff(s) ** 2).sum()
    return cov, Q, V, sup, T, F1, partial


def stat(x):
    return x.mean(), x.std(ddof=1) / np.sqrt(len(x))


def emax(m):
    """独立な m 個の |N(0,1)| の最大値の平均 = ∫_0^∞ (1-erf(x/√2)^m) dx"""
    return quad(lambda x: 1 - erf(x / np.sqrt(2)) ** m, 0, 12, limit=200)[0]


def main():
    print(f"Python {platform.python_version()}, NumPy {np.__version__}, seed={SEED}, N={N}")
    with ProcessPoolExecutor() as ex:
        res = list(ex.map(work, np.random.SeedSequence(SEED).spawn(NSEQ)))
    cov, Q, V, sup, T = (np.concatenate([r[i] for r in res], axis=1) for i in range(5))
    F1 = np.concatenate([r[5] for r in res])
    z = []

    def comp(name, x, th):
        m, s = stat(x)
        z.append(abs(m - th) / s)
        print(f"{name:>16}: est={m:.5f} theory={th:.5f} SE={s:.5f} z={z[-1]:.2f}")
        return m, s

    pairs = [(a, b) for i, a in enumerate(PTS) for b in PTS[i:]]
    for (a, b), c in zip(pairs, cov):
        comp(f"cov {a / M},{b / M}", c, a / M)
    qm, qe, vm, ok = [], [], [], True
    for i, n in enumerate(NS):
        _, s1 = comp(f"Q_{n}", Q[i], 1.0)
        e, s2 = comp(f"(Q_{n}-1)^2", (Q[i] - 1) ** 2, 2 / n)
        mv = np.sqrt(2 * n / np.pi)
        v, _ = comp(f"V_{n}", V[i], mv)
        comp(f"var V_{n}", (V[i] - mv) ** 2, 1 - 2 / np.pi)
        ok &= s1 <= 0.002 and s2 <= 0.02 * 2 / n
        qe.append(e), vm.append(v)
    for n in range(LEV):
        comp(f"sup|F_{n}|", sup[n], 2 ** (-n / 2 - 1) * emax(2**n))
    f1, s = stat(F1)
    fs = [abs(f1 - 1) / s]
    print(f"F1 sqrt(t)Z: Q_1024 mean={f1:.5f} SE={s:.5f}")
    tm = []
    for d, x in zip(DEPTHS, T):
        m, s = stat(x)
        tm.append(m)
        fs.append((m - 1) / s)
        print(f"F2 depth {d}: best partition mean={m:.4f} SE={s:.4f}")
    print(f"max |diff|/SE = {max(z):.2f} ({len(z)} comparisons)")
    draw(res[0][6], qe, vm)
    if not (max(z) <= 4 and ok and min(fs) > 4 and np.all(np.diff(tm) > 0)):
        sys.exit("FAILED")
    print("sim_ch08: ok")


def draw(partial, qe, vm):
    import matplotlib
    matplotlib.use("pdf")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "Yu Gothic", "mathtext.fontset": "cm", "font.size": 9, "pdf.fonttype": 42})
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(6.7, 2.45), constrained_layout=True, width_ratios=(1.5, 1, 1))
    t = np.arange(M + 1) / M
    for j, col, lw, lab in ((10, "#9DB4CC", 0.6, "$n<10$"), (4, "#B35C00", 1.0, "$n<4$"), (1, "#1F4E79", 1.4, "$n<1$")):
        a.plot(t, partial[j], color=col, lw=lw, label=lab)
    a.set(xlabel="$t$", title="級数の部分和（1本の道）", xlim=(0, 1))
    a.legend(frameon=False, fontsize=8)
    n = np.array(NS)
    g = np.array([10, 1600])
    b.loglog(g, 2 / g, color="#1F4E79", lw=1.1)
    b.loglog(n, qe, "o", color="#B35C00", ms=4)
    b.set(xlabel="$n$", title="$(Q_n-1)^2$ の平均")
    c.loglog(g, np.sqrt(2 * g / np.pi), color="#1F4E79", lw=1.1)
    c.loglog(n, vm, "o", color="#B35C00", ms=4)
    c.set(xlabel="$n$", title="$V_n$ の平均")
    for v in (a, b, c):
        v.title.set_fontsize(9)
        v.spines[["top", "right"]].set_visible(False)
    FIG.parent.mkdir(exist_ok=True)
    fig.savefig(FIG, metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
