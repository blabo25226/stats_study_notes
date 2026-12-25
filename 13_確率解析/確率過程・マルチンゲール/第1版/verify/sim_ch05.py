"""PR3 第5章の数値実験と、図 fig:05-sim。

目的：3状態の巡回連鎖（cex:cycle5）で、定常状態にも辺の正味の流れが残ることを確かめる（証明の代わりではない）。

設定（結果を見る前に固定した）
  シード 20270105。反復数 R=200、各 T=10000 歩。p=0.7 と p=0.5。初期状態は一様分布（定常分布）から引く。
  統計量は、反復ごとの (1->2 の回数 - 2->1 の回数)/T。SE は反復間の標本標準偏差/sqrt(R)。

合否の基準（結果を見る前に固定した）
  |平均 - (2p-1)/3| <= 3 SE （p=0.7, 0.5 の両方）
不合格なら非0で終わる。
使い方: python sim_ch05.py
"""
import pathlib
import platform
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SEED, R, T = 20270105, 200, 10_000
FIG = pathlib.Path(__file__).resolve().parent.parent / "figs" / "ch05_sim.pdf"


def run(p, rng):
    state = rng.integers(0, 3, size=R)  # 0,1,2 が本文の 1,2,3
    net = np.zeros((T + 1, R))
    for t in range(T):
        step = np.where(rng.random(R) < p, 1, -1)
        new = (state + step) % 3
        net[t + 1] = net[t] + ((state == 0) & (new == 1)) - ((state == 1) & (new == 0))
        state = new
    return net


def main():
    print(f"python {platform.python_version()}, numpy {np.__version__}")
    rng = np.random.default_rng(SEED)
    ok = True
    paths = {}
    for p in (0.7, 0.5):
        net = run(p, rng)
        x = net[-1] / T
        mean, se = x.mean(), x.std(ddof=1) / np.sqrt(R)
        target = (2 * p - 1) / 3
        passed = abs(mean - target) <= 3 * se
        ok &= passed
        print(f"p={p}: mean flux {mean:.5f}, theory {target:.5f}, SE {se:.5f}, {'OK' if passed else 'NG'}")
        paths[p] = net[:, 0]

    FIG.parent.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    fig, (a, b) = plt.subplots(1, 2, figsize=(8.2, 2.7))
    for p, ls in ((0.5, "-"), (0.7, "--"), (1.0, ":")):
        M = np.zeros((3, 3))
        for i in range(3):
            M[i, (i + 1) % 3] += p
            M[i, (i - 1) % 3] += 1 - p
        v = np.array([1.0, 0, 0])
        tv = []
        for _ in range(21):
            tv.append(0.5 * np.abs(v - 1 / 3).sum())
            v = v @ M
        a.semilogy(range(21), tv, ls, label=f"p = {p}")
    a.set_xlabel("n")
    a.set_ylabel("total variation distance")
    a.legend(frameon=False)
    for p, ls in ((0.7, "-"), (0.5, "-")):
        line, = b.plot(np.arange(T + 1), paths[p], ls, lw=0.9, label=f"p = {p}")
        b.plot([0, T], [0, (2 * p - 1) / 3 * T], "--", lw=0.8, color=line.get_color())
    b.set_xlabel("n")
    b.set_ylabel("net flux 1 to 2")
    b.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG)
    print("saved figure")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
