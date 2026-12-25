"""PR3 第10章：不変原理の数値実験と図 fig:10-sim（証明の代わりではない）。

設定（結果を見る前に固定した）
  シード 20261225。各実験は 8 本の独立な系列（SeedSequence.spawn）、1本 25000、合計 N=20万。並列に計算する。
  歩幅（平均0・分散1）：対称 ±1、一様 U(-sqrt3, sqrt3)、中心化した指数分布 Exp(1)-1。
  (M) n=400 の折れ線の最大値 / sqrt(n)。x = 0.5, 1.0, 1.5, 2.0 の分布関数。
  (A) 折れ線が正の側にいる時間の割合（2n=400）。x = 0.1, 0.25, 0.5 の分布関数。
  (K) n=200 の sqrt(n) sup|G_n(t)-t|。a = 0.8, 1.0, 1.36。
  (D) 出生死滅 ∅->A (傾向 Vk)、A->∅ (傾向 δn)。V=50, k=δ=1, n(0)=50, t=1。直接法。
      v_hat = 標本分散 / V。

合否の基準（結果を見る前に固定した）。SE は二項比率の標準誤差（(D) は分散の推定量の標準誤差）。
  (M1) ±1 歩幅：反射の原理の正確な値との差が 4 SE 以内（x sqrt(n) 以下の確率）。
  (M2) 3種類とも：2Φ(x)-1 との差が 4 SE + 0.05 以内（有限の n の偏りの許容）。
  (A1) ±1 歩幅：辺の数の離散分布 u_{2k}u_{2n-2k} との差が 4 SE 以内。
  (A2) 3種類とも：(2/π)arcsin√x との差が 4 SE + 0.03 以内。
  (K)  K(a) との差が 4 SE + 0.04 以内。
  (D)  |v_hat - (1-e^{-2})| が 4 SE 以内。

出力：標準出力の表と、図 ../figs/ch10_sim.pdf。
使い方: python sim_ch10.py
"""
import math
import pathlib
import platform
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.stats import norm

SEED, NSEQ, PER = 20261225, 8, 25_000
N = NSEQ * PER
FIG = pathlib.Path(__file__).resolve().parent.parent / "figs" / "ch10_sim.pdf"
KINDS = ("pm1", "unif", "exp")


def steps(rng, kind, m, n):
    if kind == "pm1":
        return 2.0 * rng.integers(0, 2, (m, n)) - 1.0
    if kind == "unif":
        return rng.uniform(-math.sqrt(3), math.sqrt(3), (m, n))
    return rng.exponential(size=(m, n)) - 1.0


def run_walk(args):
    seq, kind = args
    rng = np.random.default_rng(seq)
    mx, frac = [], []
    n = 400
    for start in range(0, PER, 5000):
        m = min(5000, PER - start)
        s = np.cumsum(steps(rng, kind, m, n), axis=1)
        s0 = np.concatenate([np.zeros((m, 1)), s], axis=1)
        mx.append(s0.max(axis=1) / math.sqrt(n))
        a, b = s0[:, :-1], s0[:, 1:]
        # 線分 a->b が正の側にある長さの割合
        with np.errstate(divide="ignore", invalid="ignore"):
            part = np.where(a * b < 0, np.maximum(a, b) / np.abs(b - a), ((a + b) > 0) * 1.0)
        frac.append(part.mean(axis=1))
    return np.concatenate(mx), np.concatenate(frac)


def run_ks(seq):
    rng = np.random.default_rng(seq)
    n = 200
    out = []
    i = np.arange(1, n + 1)
    for start in range(0, PER, 5000):
        u = np.sort(rng.random((min(5000, PER - start), n)), axis=1)
        d = np.maximum((i / n - u).max(axis=1), (u - (i - 1) / n).max(axis=1))
        out.append(math.sqrt(n) * d)
    return np.concatenate(out)


def run_bd(seq):
    rng = np.random.default_rng(seq)
    V = 50
    n = np.full(PER, 50, dtype=np.int64)
    t = np.zeros(PER)
    alive = np.arange(PER)
    while alive.size:
        rate = V * 1.0 + n[alive] * 1.0
        t[alive] += rng.exponential(size=alive.size) / rate
        go = t[alive] <= 1.0
        alive, rate = alive[go], rate[go]
        up = rng.random(alive.size) * rate < V
        n[alive] += np.where(up, 1, -1)
    return n


def K(a):
    return sum((-1) ** abs(m) * np.exp(-2 * m * m * a * a) for m in range(-50, 51))


def main():
    root = np.random.SeedSequence(SEED)
    groups = root.spawn(5)
    with ProcessPoolExecutor() as ex:
        walk = {k: list(ex.map(run_walk, [(s, k) for s in g.spawn(NSEQ)])) for k, g in zip(KINDS, groups[:3])}
        ks = np.concatenate(list(ex.map(run_ks, groups[3].spawn(NSEQ))))
        bd = np.concatenate(list(ex.map(run_bd, groups[4].spawn(NSEQ))))
    mx = {k: np.concatenate([r[0] for r in v]) for k, v in walk.items()}
    fr = {k: np.concatenate([r[1] for r in v]) for k, v in walk.items()}
    print(f"python {sys.version.split()[0]} numpy {np.__version__} {platform.system()} N={N} seed={SEED}")
    fails = []

    def judge(name, est, target, allow):
        se = math.sqrt(max(target * (1 - target), 1e-12) / N)
        good = abs(est - target) <= 4 * se + allow
        print(f"{name:14s} est={est:.4f} target={target:.4f} SE={se:.4f} {'ok' if good else 'NG'}")
        if not good:
            fails.append(name)

    for x in (0.5, 1.0, 1.5, 2.0):
        a = math.floor(x * 20)
        # P(M<=a) = 1 - P(S>=a+1) - P(S>=a+2)
        tail = lambda c: sum(math.comb(400, b) for b in range(401) if 2 * b - 400 >= c) / 2 ** 400
        judge(f"M1 x={x}", float(np.mean(mx["pm1"] <= x + 1e-9)), 1 - tail(a + 1) - tail(a + 2), 0)
        for k in KINDS:
            judge(f"M2 {k} {x}", float(np.mean(mx[k] <= x + 1e-9)), 2 * norm.cdf(x) - 1, 0.05)
    u = lambda m: math.comb(2 * m, m) / 4 ** m
    for x in (0.1, 0.25, 0.5):
        disc = sum(u(k) * u(200 - k) for k in range(int(round(200 * x)) + 1))
        judge(f"A1 x={x}", float(np.mean(fr["pm1"] <= x + 1e-9)), disc, 0)
        for k in KINDS:
            judge(f"A2 {k} {x}", float(np.mean(fr[k] <= x + 1e-9)), 2 / math.pi * math.asin(math.sqrt(x)), 0.03)
    for a in (0.8, 1.0, 1.36):
        judge(f"K a={a}", float(np.mean(ks <= a)), float(K(a)), 0.04)
    v = bd / 50
    vhat = bd.var(ddof=1) / 50
    c = bd - bd.mean()
    se = math.sqrt((np.mean(c ** 4) - np.mean(c ** 2) ** 2) / N) / 50
    target = 1 - math.exp(-2)
    good = abs(vhat - target) <= 4 * se
    print(f"D v_hat={vhat:.4f} target={target:.4f} SE={se:.4f} {'ok' if good else 'NG'} mean={v.mean():.4f}")
    if not good:
        fails.append("D")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["MS Gothic", "DejaVu Sans"]
    plt.rcParams["pdf.fonttype"] = 42
    fig, ax = plt.subplots(1, 3, figsize=(10, 3.0), layout="constrained")
    xs = np.linspace(0, 3, 300)
    for k, lab, ls in zip(KINDS, ("±1", "一様", "指数−1"), ("-", "--", ":")):
        ax[0].step(np.sort(mx[k])[::200], np.arange(0, N, 200) / N, ls, lw=1.2, where="post", label=lab)
    ax[0].plot(xs, 2 * norm.cdf(xs) - 1, color="k", lw=0.8, label="P(|Z|≤x)")
    ax[0].set_xlim(0, 3)
    ax[0].set_xlabel("x")
    ax[0].set_title("最大値（n=400）")
    ax[0].legend(fontsize=8)
    ax[1].hist(fr["unif"], bins=20, range=(0, 1), density=True, color="#9bb7d4", edgecolor="white")
    t = np.linspace(0.005, 0.995, 400)
    ax[1].plot(t, 1 / (math.pi * np.sqrt(t * (1 - t))), color="k", lw=1)
    ax[1].set_ylim(0, 4)
    ax[1].set_title("正の側の時間（一様の歩幅）")
    ax[1].set_xlabel("割合")
    a = np.linspace(0.3, 2.0, 300)
    ax[2].step(np.sort(ks)[::200], np.arange(0, N, 200) / N, where="post", lw=1.2, label="n=200")
    ax[2].plot(a, K(a), "k--", lw=0.9, label="K(a)")
    ax[2].set_xlim(0.3, 2.0)
    ax[2].set_title("経験過程の上限")
    ax[2].set_xlabel("a")
    ax[2].legend(fontsize=8)
    FIG.parent.mkdir(exist_ok=True)
    fig.savefig(FIG)
    print("fail:", fails)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
