"""第14章の数値実験。

実行の前に固定したもの（結果を見る前に書いた）
  目的: (1) 第2段階の症例数比 r を V1 で選び、普通に統合した片側 z 検定の第1種の過誤が
        数値積分の値と合うこと。(2) 同じ r の選び方でも、重みを固定した逆正規結合なら 0.025 の
        ままであること。(3) 増やすのを 1/2 以上の条件つき検出力に限る規則。(4) 平坦な事前分布で
        事後確率 0.975 超を 5 回見る規則。
  設定: 帰無仮説 theta=0、片側 alpha=0.025、z=norm.isf(0.025)、V1, V2 は独立な N(0,1)。
  規則A: V1<=0 で r=100、0<V1<z で r=min(max(z^2/V1^2-1, 1/100), 100)、V1>=z で r=1/100。
         普通の統合検定 (V1+sqrt(r)V2)/sqrt(1+r)>=z。
  規則B: r は規則Aと同じ。棄却は (V1+V2)/sqrt(2)>=z。理論値 0.025。
  規則C: z/sqrt(2)<=V1<z なら r=4、ほかは r=1。普通の統合検定。理論値は 0.025 以下の積分値。
  規則D: t=k/5 (k=1..5) で Z_k>=z となれば棄却。
  理論値: A, C は1次元の数値積分、D は check_ch14.py の再帰積分。
  シード: 20261401。SeedSequence から独立な流れを 4 本作り、並列に動かす。
  反復数: 各流れ 100000、合併 400000。
  合否: |推定値-理論値| <= z*SE かつ SE <= 0.02*理論値。z は比較 4 個のボンフェローニ法で
        両側 0.005/4 の正規点。SE は棄却の指示変数の標本標準偏差 / sqrt(合併本数)。
  失敗条件: 非有限の値が出た反復が1本でもあれば不合格。件数を報告する。
"""
import json
import math
import pathlib
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import scipy
from scipy.stats import norm

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from check_ch14 import bayes_seq, naive_level, rule_a, rule_c  # noqa: E402

SEED = 20261401
STREAMS = 4
REPS = 100000
Z = float(norm.isf(0.025))
ZCRIT = float(norm.isf(0.005 / 4 / 2))


def run(seq):
    rng = np.random.default_rng(seq)
    v1 = rng.standard_normal(REPS)
    v2 = rng.standard_normal(REPS)
    out, bad = {}, 0
    ra = np.where(v1 <= 0, 100.0,
                  np.where(v1 < Z, np.clip(Z**2 / np.maximum(v1, 1e-12) ** 2 - 1, 0.01, 100.0), 0.01))
    rc = np.where((v1 >= Z / math.sqrt(2)) & (v1 < Z), 4.0, 1.0)
    for name, stat in (("A", (v1 + np.sqrt(ra) * v2) / np.sqrt(1 + ra)),
                       ("B", (v1 + v2) / math.sqrt(2)),
                       ("C", (v1 + np.sqrt(rc) * v2) / np.sqrt(1 + rc))):
        bad += int(np.sum(~np.isfinite(stat)))
        out[name] = stat >= Z
    inc = rng.standard_normal((REPS, 5)) * math.sqrt(0.2)
    t = np.arange(1, 6) / 5
    zk = np.cumsum(inc, axis=1) / np.sqrt(t)
    bad += int(np.sum(~np.isfinite(zk)))
    out["D"] = np.any(zk >= Z, axis=1)
    return out, bad


def main():
    print("python", sys.version.split()[0], "numpy", np.__version__, "scipy", scipy.__version__)
    theory = {"A": naive_level(0.025, rule_a, pts=rule_a.points), "B": 0.025,
              "C": naive_level(0.025, rule_c, pts=rule_c.points), "D": bayes_seq(5)}
    with ThreadPoolExecutor(STREAMS) as ex:
        res = list(ex.map(run, np.random.SeedSequence(SEED).spawn(STREAMS)))
    bad = sum(b for _, b in res)
    summary = {"seed": SEED, "reps": STREAMS * REPS, "zcrit": ZCRIT, "nonfinite": bad, "results": {}}
    ok_all = bad == 0
    for k, m in theory.items():
        x = np.concatenate([o[k] for o, _ in res]).astype(float)
        est = float(x.mean())
        se = float(x.std(ddof=1) / math.sqrt(x.size))
        ok = abs(est - m) <= ZCRIT * se and se <= 0.02 * m
        ok_all &= ok
        summary["results"][k] = {"theory": float(m), "estimate": est, "se": se, "pass": bool(ok)}
        print(k, f"theory={m:.5f} est={est:.5f} se={se:.5f} pass={ok}")
    print("nonfinite", bad)
    (pathlib.Path(__file__).resolve().parent / "sim_ch14_result.json").write_text(
        json.dumps(summary, indent=1), encoding="utf-8")
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
