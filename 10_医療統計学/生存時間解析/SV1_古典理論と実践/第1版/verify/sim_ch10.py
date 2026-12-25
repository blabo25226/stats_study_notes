"""SV1 第10章の実験：シェーンフェルドの式で決めたイベント数で、検出力がどうなるか。

事前に決めたこと（実行前に固定し、結果を見て変えない）
  設定: 2群 1:1。群0の生存時間は Exp(1)、群1は Exp(HR)。全員が時刻0に登録し、
        2群を合わせて d 件目のイベントが起きた時点で打ち切る（打ち切りは両群共通）。
  d   : d = ceil(4 (1.959964 + 0.841621)^2 / (log HR)^2)（両側5%、検出力80%）
  N   : 「半分」N = 2d、「ほぼ全部」N = 2*ceil(d/(2*0.9))（全体の約9割がイベント）
  HR  : 0.8, 0.5, 0.3
  検定: |U|/sqrt(V) > 1.959964（ログランク、同時刻なし）
  シード 20261225、反復 40000。MCSE = sqrt(p(1-p)/R)（0.25ポイント以下）。
  合否の基準
    C1（実装の確認）: 帰無仮説 HR=1 を同じ (d, N) で動かした棄却率が 5% ± 1.0 ポイント。
    C2（近似が効くはずの範囲）: HR=0.8 で |検出力 - 0.80| <= 0.02 + 3 MCSE。
    HR=0.5, 0.3 には合否を付けず、0.80 からのずれを報告する。
"""
import json
import math
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

SEED = 20261225
REPS = 40000
Z_A = 1.959964
Z_B = 0.841621
HRS = (0.8, 0.5, 0.3)
HERE = pathlib.Path(__file__).resolve().parent


def design(hr):
    d = math.ceil(4 * (Z_A + Z_B) ** 2 / math.log(hr) ** 2)
    return d, {"half": 2 * d, "most": 2 * math.ceil(d / (2 * 0.9))}


def reject_rate(args):
    hr, d, n, seed = args
    rng = np.random.default_rng(seed)
    n1 = n // 2
    group = np.zeros(n, dtype=np.int8)
    group[:n1] = 1
    rate = np.where(group == 1, hr, 1.0)
    rej, done = 0, 0
    while done < REPS:
        m = min(REPS - done, max(1, 2_000_000 // n))
        t = rng.standard_exponential((m, n)) / rate
        order = np.argsort(t, axis=1)[:, :d]
        z = group[order].astype(float)            # k 番目のイベントの群
        before1 = np.cumsum(z, axis=1) - z        # それより前の群1のイベント数
        n1j = n1 - before1
        nj = n - np.arange(d)
        share = n1j / nj
        u = (z - share).sum(axis=1)
        v = (share * (1 - share)).sum(axis=1)
        ok = v > 0
        rej += int(np.sum(ok & (np.abs(u) > Z_A * np.sqrt(np.where(ok, v, 1)))))
        done += m
    return rej / REPS


def main():
    jobs, keys = [], []
    seeds = np.random.SeedSequence(SEED).spawn(2 * 2 * len(HRS))
    k = 0
    for hr in HRS:
        d, ns = design(hr)
        for name, n in ns.items():
            for true_hr in (hr, 1.0):
                jobs.append((true_hr, d, n, seeds[k]))
                keys.append((hr, name, d, n, true_hr))
                k += 1
    with ProcessPoolExecutor(max_workers=6) as ex:
        res = list(ex.map(reject_rate, jobs))
    out, fail = [], []
    for (hr, name, d, n, true_hr), p in zip(keys, res):
        se = math.sqrt(p * (1 - p) / REPS)
        out.append(dict(design_hr=hr, setting=name, d=d, n=n, true_hr=true_hr, reject=p, mcse=se))
        if true_hr == 1.0 and abs(p - 0.05) > 0.010:
            fail.append(f"C1 {hr} {name}: {p}")
        if true_hr == 0.8 and abs(p - 0.80) > 0.02 + 3 * se:
            fail.append(f"C2 {name}: {p}")
    (HERE / "sim_ch10_result.json").write_text(
        json.dumps(dict(seed=SEED, reps=REPS, results=out, failures=fail), indent=1), encoding="utf-8")
    for r in out:
        print(r["design_hr"], r["setting"], r["d"], r["n"], r["true_hr"], f"{r['reject']:.4f} ({r['mcse']:.4f})")
    print("failures:", fail)
    sys.exit(1 if fail else 0)


if __name__ == "__main__":
    main()
