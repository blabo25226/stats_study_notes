"""第15章の数値実験（群逐次の試験で主要・副次の2つの評価項目を順に調べる）。

実行の前に固定したもの（結果を見る前に書いた）
  目的: (1) 主要を2回の解析で調べ、棄却した回に副次を片側 0.025 のまま1回調べる手順（素朴な手順）の
        副次の過誤が、本文の積分の式と合うこと。(2) 副次にも2回用のポコック型の境界を使うと、副次の過誤が
        0.025 以下であること。(3) 前提（分散既知）を外し、少人数の t 統計量を正規の境界と比べた場合の様子。
  設定: 2群、各段階で各群 n 人（n=n1=n2、情報時間 t=1/2）。患者ごとの2項目は2変量正規（分散1、相関 rho）。
        主要の効果はドリフト vth1（vth1 = theta1 * sqrt(I_K)、I_K = 2n/2 = n）、副次の効果は 0（帰無）。
        主要の境界はポコック型、オブライエン・フレミング型（どちらも片側 0.025、2回）。
  比較: rho in {0.5, 0.8}、vth1 in {1, 2}、主要の型 2、副次の規則 2（素朴、独自の境界）の 16 通り。
  理論値: 素朴は check_ch15.alpha2 の積分。独自の境界も同じ積分で副次の境界を変えた値。
  方法: (1)(2) は段階ごとの平均差（2変量正規）を直接生成する。1人ずつの生成と同じ分布。
  シード: 20271501。SeedSequence から独立な流れを 8 本作り、並列に動かす。
  反復数: 各流れ 250000、合併 2000000。
  合否: |推定値-理論値| <= zcrit*SE かつ SE <= 0.02*理論値。zcrit は 16 個の比較のボンフェローニ法で
        両側 0.005/16 の正規点。SE は棄却の指示の標本標準偏差 / sqrt(合併本数)。
  失敗の条件(3): 分散未知で各段階の各群 n=5、主要の型はポコック型、rho=0.8、vth1=1、独自の境界。
        プールした分散の t 統計量を正規の境界と比べる。合否は付けない。予想は「副次の過誤が 0.025 を超える」。
        シード 20271502、流れ 8 本、各 50000。
  非有限の値が出た反復が1本でもあれば不合格。件数を報告する。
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
from check_ch15 import alpha2, bounds  # noqa: E402

SEED, SEED_T = 20271501, 20271502
STREAMS, REPS, REPS_T = 8, 250000, 50000
RHOS, DRIFTS, KINDS = (0.5, 0.8), (1.0, 2.0), ("pocock", "obf")
ZCRIT = float(norm.isf(0.005 / 16 / 2))


def one_stream(ss):
    rng = np.random.default_rng(ss)
    out, bad = {}, 0
    for rho in RHOS:
        # 段階ごとの標準化統計量（帰無の部分）
        a = rng.standard_normal((2, REPS))
        b = rho * a + math.sqrt(1 - rho * rho) * rng.standard_normal((2, REPS))
        bad += int((~np.isfinite(a)).sum() + (~np.isfinite(b)).sum())
        u1, u2 = a[0], (a[0] + a[1]) / math.sqrt(2)
        v1, v2 = b[0], (b[0] + b[1]) / math.sqrt(2)
        for vth in DRIFTS:
            z11, z12 = u1 + vth * math.sqrt(0.5), u2 + vth
            for kind in KINDS:
                c1, c2 = bounds(kind)
                stop1 = z11 >= c1
                stop2 = ~stop1 & (z12 >= c2)
                for rule in ("naive", "own"):
                    d1, d2 = bounds("naive") if rule == "naive" else bounds("pocock")
                    rej = (stop1 & (v1 >= d1)) | (stop2 & (v2 >= d2))
                    out[f"{kind}|{rule}|{rho}|{vth}"] = int(rej.sum())
    return out, bad


def t_stream(ss):
    """1人ずつ生成し、プールした分散の t 統計量を使う。各段階の各群 n=5。"""
    rng = np.random.default_rng(ss)
    n, rho, vth = 5, 0.8, 1.0
    theta1 = vth / math.sqrt(n)  # I_K = (2n)/2 = n
    c1, c2 = bounds("pocock")
    g = rng.standard_normal((2, 2 * n, REPS_T))  # 群, 患者, 反復
    h = rho * g + math.sqrt(1 - rho * rho) * rng.standard_normal((2, 2 * n, REPS_T))
    g = g.copy()
    g[1] += theta1  # 群1が試験治療

    def tstat(x, m):
        xc, xt = x[0, :m], x[1, :m]
        s2 = (xc.var(axis=0, ddof=1) + xt.var(axis=0, ddof=1)) / 2
        return (xt.mean(axis=0) - xc.mean(axis=0)) / np.sqrt(2 * s2 / m)

    z11, z12 = tstat(g, n), tstat(g, 2 * n)
    z21, z22 = tstat(h, n), tstat(h, 2 * n)
    bad = int(sum((~np.isfinite(v)).sum() for v in (z11, z12, z21, z22)))
    stop1 = z11 >= c1
    stop2 = ~stop1 & (z12 >= c2)
    rej = (stop1 & (z21 >= c1)) | (stop2 & (z22 >= c2))
    return int(rej.sum()), bad


def main() -> None:
    print("python", sys.version.split()[0], "numpy", np.__version__, "scipy", scipy.__version__)
    with ThreadPoolExecutor(max_workers=4) as ex:
        res = list(ex.map(one_stream, np.random.SeedSequence(SEED).spawn(STREAMS)))
        rest = list(ex.map(t_stream, np.random.SeedSequence(SEED_T).spawn(STREAMS)))
    n = STREAMS * REPS
    bad = sum(b for _, b in res) + sum(b for _, b in rest)
    result = {"seed": SEED, "reps": n, "zcrit": ZCRIT, "nonfinite": bad, "rows": []}
    ok = bad == 0
    for key in res[0][0]:
        kind, rule, rho, vth = key.split("|")
        rho, vth = float(rho), float(vth)
        p = sum(r[key] for r, _ in res) / n
        se = math.sqrt(p * (1 - p) / (n - 1))
        d = bounds("naive") if rule == "naive" else bounds("pocock")
        m = alpha2(vth, rho, bounds(kind), d)
        passed = abs(p - m) <= ZCRIT * se and se <= 0.02 * m
        ok &= passed
        result["rows"].append({"kind": kind, "rule": rule, "rho": rho, "vth": vth,
                               "theory": m, "est": p, "se": se, "z": (p - m) / se, "pass": bool(passed)})
        print(f"{kind:6s} {rule:5s} rho={rho} vth={vth}: theory={m:.5f} est={p:.5f} SE={se:.5f} "
              f"z={(p - m) / se:+.2f} {'ok' if passed else 'NG'}")
    nt = STREAMS * REPS_T
    pt = sum(r for r, _ in rest) / nt
    set_ = math.sqrt(pt * (1 - pt) / (nt - 1))
    result["t_small"] = {"seed": SEED_T, "reps": nt, "est": pt, "se": set_}
    print(f"small-sample t (n=5): est={pt:.5f} SE={set_:.5f}")
    print("nonfinite:", bad, "ALL PASS" if ok else "FAIL")
    pathlib.Path(__file__).with_name("sim_ch15_result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
