"""第13章の数値実験。

実行の前に固定したもの
  シード: 20261301。SeedSequence から流れを6本作り、(A)に3本、(B)に3本を使う。
  (A) 両側5%、等間隔5回、境界は定数 2.413（ポコック型として本文が使う値）。
      理論値は、同じ境界の再帰積分（check_ch13.py の求積。最初の実行では台形則を使い、
      切り取りの誤差があった。合否の基準は変えていない）。
      各流れ 20000 本。合併 60000 本。
  (B) 2段階の最尤推定量の偏り。t1=1/2、境界 c=1.8、vartheta=2。
      理論値は (1/t1-1)*sqrt(t1)*phi((c-vartheta*t1)/sqrt(t1))。
      各流れ 100000 本。合併 300000 本。
  合否: |平均-理論値| <= z*SE かつ 分解能。
      (A) の比較は1個なので z は両側 0.005 の正規点。分解能 SE<=0.02*|理論値|。
      (B) も比較は1個。分解能 SE<=0.02*|理論値|。
      2つは別々に判定する（z はどちらも約2.81）。品質基準の数え方で2個の比較と
      みると z は約3.02 で、上の基準より緩い。基準は実行前のものを変えない。
      SE は、(A) は棄却の指示変数、(B) は推定値-vartheta の標本標準偏差を
      sqrt(合併本数) で割る。
  失敗条件: 非有限の値が出た反復が1本でもあれば不合格。件数を報告する。
  仮定を外した設定: 重みの悪い平均の相関を、同じ流れとは別にシード 20261301 で
      20000 本推定し、Cov と Var の差が標準誤差の5倍を超えることを見る。
      これは(A)(B)の合格判定には入れない。
"""
import json
import math
import pathlib
import sys

import numpy as np
import scipy
from scipy.stats import norm

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from check_ch13 import naive  # noqa: E402

SEED = 20261301
Z_A = float(norm.ppf(1 - 0.005 / 2))
Z_B = float(norm.ppf(1 - 0.005 / 2))


def simulate_pocock(rng, reps, c=2.413, K=5):
    t = np.array([(k + 1) / K for k in range(K)])
    # B increments
    b = np.zeros(reps)
    alive = np.ones(reps, dtype=bool)
    reject = np.zeros(reps, dtype=bool)
    prev = 0.0
    fail = 0
    for tk in t:
        dt = tk - prev
        b = b + rng.normal(0.0, math.sqrt(dt), size=reps)
        prev = tk
        hit = alive & (np.abs(b) >= c * math.sqrt(tk))
        reject |= hit
        alive &= ~hit
    fail = int(np.sum(~np.isfinite(b)))
    return reject.astype(float), fail


def simulate_bias(rng, reps, t1=0.5, c=1.8, vartheta=2.0):
    b1 = rng.normal(vartheta * t1, math.sqrt(t1), size=reps)
    stop = b1 >= c
    b2 = b1 + rng.normal(vartheta * (1 - t1), math.sqrt(1 - t1), size=reps)
    hat = np.where(stop, b1 / t1, b2)
    fail = int(np.sum(~np.isfinite(hat)))
    return hat - vartheta, fail


def main():
    print("python", sys.version.split()[0], "numpy", np.__version__, "scipy", scipy.__version__)
    ss = np.random.SeedSequence(SEED)
    streams = ss.spawn(6)
    theory_a = float(naive(5, 2.413))
    print("theory_A", theory_a)

    hats = []
    fails_a = 0
    for i in range(3):
        rng = np.random.default_rng(streams[i])
        rej, fail = simulate_pocock(rng, 20000)
        fails_a += fail
        hats.append(rej)
        m = float(rej.mean())
        se = float(rej.std(ddof=1) / math.sqrt(len(rej)))
        print(f"A stream{i}", m, se, "fail", fail)
    all_a = np.concatenate(hats)
    m_a = float(all_a.mean())
    se_a = float(all_a.std(ddof=1) / math.sqrt(len(all_a)))
    ok_a = (fails_a == 0) and (abs(m_a - theory_a) <= Z_A * se_a) and (se_a <= 0.02 * abs(theory_a))
    print("A pooled", m_a, se_a, "pass" if ok_a else "FAIL")

    t1, c, vartheta = 0.5, 1.8, 2.0
    theory_b = (1 / t1 - 1) * math.sqrt(t1) * float(norm.pdf((c - vartheta * t1) / math.sqrt(t1)))
    print("theory_B", theory_b)
    hats_b = []
    fails_b = 0
    for i in range(3):
        rng = np.random.default_rng(streams[3 + i])
        d, fail = simulate_bias(rng, 100000)
        fails_b += fail
        hats_b.append(d)
        print(f"B stream{i}", float(d.mean()), float(d.std(ddof=1) / math.sqrt(len(d))), "fail", fail)
    all_b = np.concatenate(hats_b)
    m_b = float(all_b.mean())
    se_b = float(all_b.std(ddof=1) / math.sqrt(len(all_b)))
    ok_b = (fails_b == 0) and (abs(m_b - theory_b) <= Z_B * se_b) and (se_b <= 0.02 * abs(theory_b))
    print("B pooled", m_b, se_b, "pass" if ok_b else "FAIL")

    rng = np.random.default_rng(SEED)
    x = rng.normal(0.0, 1.0, size=(20000, 4))
    th1 = (x[:, 0] + x[:, 1]) / 2
    th2 = (2 * x[:, 0] + x[:, 1] + x[:, 2] + x[:, 3]) / 5
    cov = float(np.mean((th1 - th1.mean()) * (th2 - th2.mean())) * len(th1) / (len(th1) - 1))
    var = float(th2.var(ddof=1))
    # 対応のある積 Y(X-Y)（中心化後）の平均が Cov-Var。その標準誤差で差を見る。
    c1, c2 = th1 - th1.mean(), th2 - th2.mean()
    d = c2 * (c1 - c2)
    se_d = float(d.std(ddof=1) / math.sqrt(len(d)))
    print("inefficient cov", cov, "var", var, "diff", cov - var, "se", se_d, "ratio", (cov - var) / se_d)

    out = {
        "theory_A": theory_a,
        "A": {"mean": m_a, "se": se_a, "fail": fails_a, "pass": ok_a},
        "theory_B": theory_b,
        "B": {"mean": m_b, "se": se_b, "fail": fails_b, "pass": ok_b},
        "inefficient": {"cov": cov, "var": var, "diff_se": se_d},
    }
    path = pathlib.Path(__file__).resolve().parent / "sim_ch13_result.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    if not (ok_a and ok_b):
        sys.exit(1)


if __name__ == "__main__":
    main()
