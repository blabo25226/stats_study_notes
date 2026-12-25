"""PR3 第13章の数値実験：離散化したブラウン運動の平均脱出時間（ディンキンの公式の値 ab との比較）。

設定（結果を見る前に固定した）
  区間 (-a, b)、a=1、b=2、出発点 0。理論値 E[tau]=ab=2、P(W_tau=b)=a/(a+b)=1/3。
  時間刻み h = 0.01 と 0.0025 の乱歩 S_{n+1}=S_n+sqrt(h) Z。区間の外に出た最初の時刻を測る。
  (ア) 補正なし：境界 (-a, b)。
  (イ) 連続修正：境界を内側へ BETA*sqrt(h) 寄せる（BETA=0.5826）。
  各 (h, 方法) で 200000 本。シード 20270113。4 プロセスに分け、SeedSequence で独立な流れを作る。
合否基準
  1. 補正した推定値は、両方の h で |推定 - 2| <= 4*SE + 0.01
  2. 補正しない偏りの比 (h=0.01 の偏り)/(h=0.0025 の偏り) が 1.7 以上 2.3 以下
  3. 補正した方法で W_tau が上側に出る割合 p は、両方の h で |p - 1/3| <= 4*SE + 0.005
使い方: python sim_ch13.py （不合格なら非0終了。図を ../figs/ch13_exit.pdf に書く）
"""
import math
import platform
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

SEED = 20270113
A, B = 1.0, 2.0
BETA = 0.5826
HS = [0.01, 0.0025]
N_PATHS = 200_000
N_PROC = 4


def run(job):
    """1ブロック分。(脱出時刻の配列, 上側に出たかの配列) を返す。"""
    seed_seq, h, shift, n = job
    rng = np.random.default_rng(seed_seq)
    lo, hi = -A + shift, B - shift
    sq = math.sqrt(h)
    pos = np.zeros(n)
    steps = np.zeros(n)
    idx = np.arange(n)
    tau = np.empty(n)
    up = np.empty(n, dtype=bool)
    block = 64
    while idx.size:
        z = rng.standard_normal((idx.size, block))
        path = pos[:, None] + sq * np.cumsum(z, axis=1)
        out = (path <= lo) | (path >= hi)
        hit = out.any(axis=1)
        first = out.argmax(axis=1)
        h_idx = idx[hit]
        tau[h_idx] = (steps[hit] + first[hit] + 1) * h
        up[h_idx] = path[hit, first[hit]] >= hi
        keep = ~hit
        idx = idx[keep]
        pos = path[keep, -1]
        steps = steps[keep] + block
    return tau, up


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    print(f"Python {platform.python_version()}, NumPy {np.__version__}")
    settings = [(h, corrected) for h in HS for corrected in (False, True)]
    children = np.random.SeedSequence(SEED).spawn(len(settings) * N_PROC)
    jobs = []
    for i, (h, corrected) in enumerate(settings):
        shift = BETA * math.sqrt(h) if corrected else 0.0
        for k in range(N_PROC):
            jobs.append((children[i * N_PROC + k], h, shift, N_PATHS // N_PROC))
    with ProcessPoolExecutor(max_workers=N_PROC) as ex:
        results = list(ex.map(run, jobs))

    res = {}
    for i, (h, corrected) in enumerate(settings):
        tau = np.concatenate([r[0] for r in results[i * N_PROC:(i + 1) * N_PROC]])
        up = np.concatenate([r[1] for r in results[i * N_PROC:(i + 1) * N_PROC]])
        mean = tau.mean()
        se = tau.std(ddof=1) / math.sqrt(tau.size)
        p = up.mean()
        se_p = math.sqrt(p * (1 - p) / up.size)
        res[(h, corrected)] = (mean, se, p, se_p)
        print(f"h={h} 補正={corrected}: E[tau]={mean:.4f} (SE {se:.4f}), P(上)={p:.4f} (SE {se_p:.4f})")

    ok = []
    for h in HS:
        mean, se, p, se_p = res[(h, True)]
        ok.append((f"基準1 h={h}", abs(mean - A * B) <= 4 * se + 0.01))
        ok.append((f"基準3 h={h}", abs(p - A / (A + B)) <= 4 * se_p + 0.005))
    ratio = (res[(HS[0], False)][0] - A * B) / (res[(HS[1], False)][0] - A * B)
    print(f"補正しない偏りの比 = {ratio:.3f}")
    ok.append(("基準2", 1.7 <= ratio <= 2.3))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    matplotlib.rcParams["font.family"] = ["Yu Gothic", "MS Gothic", "sans-serif"]
    matplotlib.rcParams["pdf.fonttype"] = 42
    fig, ax = plt.subplots(figsize=(5.6, 3.0))
    x = [math.sqrt(h) for h in HS]
    for corrected, label, marker, color in ((False, "補正なし", "o", "tab:red"), (True, "連続修正", "s", "tab:blue")):
        ax.errorbar(x, [res[(h, corrected)][0] for h in HS], yerr=[4 * res[(h, corrected)][1] for h in HS],
                    fmt=marker, color=color, capsize=3, label=label)
    ax.axhline(A * B, color="black", linestyle="--", linewidth=1, label="理論値 ab = 2")
    ax.set_xlim(0, 0.115)
    ax.set_xlabel(r"時間刻みの平方根 $\sqrt{h}$")
    ax.set_ylabel("平均脱出時間の推定値")
    ax.legend(frameon=False)
    fig.tight_layout()
    out = Path(__file__).resolve().parent.parent / "figs" / "ch13_exit.pdf"
    fig.savefig(out, metadata={"CreationDate": None})
    print("図:", out.name)

    for name, flag in ok:
        print(name, "合格" if flag else "不合格")
    sys.exit(0 if all(flag for _, flag in ok) else 1)


if __name__ == "__main__":
    main()
