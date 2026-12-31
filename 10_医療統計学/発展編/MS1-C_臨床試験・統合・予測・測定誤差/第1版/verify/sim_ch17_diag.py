"""MS1-C 第17章 事後診断: (ii) が (iii) を下回った理由を調べる。

sim_ch17.py の結果を見た後に作った診断であり、合否の判定には使わない。
設定は sim_ch17.py と同じ。シード 20271799、200反復。反復ごとに次を求める。
  val120 : 開発データ 120 件で選択・当てはめたモデルの検証 AUC
  val96  : 5分割の各訓練分割（96件）で選択・当てはめた5モデルの検証 AUC の平均
  pooled : 5分割の予測を結合して計算した AUC（sim_ch17.py の (ii)）
  folded : 分割ごとの AUC（各24件）の平均（単一クラスの分割は除いて件数を数える）
非収束などが起きた反復は除き、件数を報告する。
"""
import json
import pathlib
import platform

import numpy as np
import scipy
from scipy.special import expit

import sim_ch17 as s

SEED = 20271799
REPS = 200


def one(rng, X_val, y_val):
    X = rng.standard_normal((s.N_DEV, s.P_TOTAL))
    y = rng.binomial(1, expit(s.BETA0 + X @ s.BETA)).astype(float)
    if y.sum() == 0 or y.sum() == s.N_DEV:
        return None, 0
    cols = s.select_top_k(X, y, s.K_SELECT)
    b, ok, _ = s.fit_logistic(X[:, cols], y)
    if not ok:
        return None, 0
    val120 = s.auc_mw(y_val, b[0] + X_val[:, cols] @ b[1:])
    folds = np.array_split(rng.permutation(s.N_DEV), s.N_FOLDS)
    pred = np.empty(s.N_DEV)
    val96, within, skipped = [], [], 0
    for i, te in enumerate(folds):
        tr = np.concatenate([f for j, f in enumerate(folds) if j != i])
        if y[tr].sum() == 0 or y[tr].sum() == len(tr):
            return None, 0
        c = s.select_top_k(X[tr], y[tr], s.K_SELECT)
        bf, ok, _ = s.fit_logistic(X[tr][:, c], y[tr])
        if not ok:
            return None, 0
        pred[te] = bf[0] + X[te][:, c] @ bf[1:]
        val96.append(s.auc_mw(y_val, bf[0] + X_val[:, c] @ bf[1:]))
        a = s.auc_mw(y[te], pred[te])
        if np.isnan(a):
            skipped += 1
        else:
            within.append(a)
    return (val120, float(np.mean(val96)), s.auc_mw(y, pred), float(np.mean(within))), skipped


def main():
    rng = np.random.default_rng(SEED)
    X_val = rng.standard_normal((s.N_VAL, s.P_TOTAL))
    y_val = rng.binomial(1, expit(s.BETA0 + X_val @ s.BETA)).astype(float)
    rows, fail, skipped = [], 0, 0
    for _ in range(REPS):
        r, k = one(rng, X_val, y_val)
        if r is None:
            fail += 1
        else:
            rows.append(r)
            skipped += k
    m = np.array(rows).mean(axis=0)
    out = {
        "env": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__},
        "seed": SEED, "reps": REPS, "n_ok": len(rows), "n_fail": fail,
        "single_class_folds_skipped": skipped,
        "val120": float(m[0]), "val96": float(m[1]),
        "pooled": float(m[2]), "folded": float(m[3]),
    }
    path = pathlib.Path(__file__).resolve().parent / "sim_ch17_diag_result.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
