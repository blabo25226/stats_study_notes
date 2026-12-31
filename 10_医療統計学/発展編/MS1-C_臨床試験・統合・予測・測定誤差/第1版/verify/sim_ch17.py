"""MS1-C 第17章 数値実験: 変数選択による楽観と較正傾きの縮小。

実行前の固定仕様（結果を見た後に変更しない）:
- 目的: 説明変数20個（真に効くのは3個）のロジスティック回帰で、
  (i) 全データで変数選択をしてから5分割交差検証した AUC（漏洩あり）、
  (ii) 変数選択を5分割交差検証の内側に入れた AUC（入れ子型）、
  (iii) 大きな独立検証データでの AUC
  を比較し、(i) の楽観性と (ii) の近さ、および較正傾き b < 1 を確かめる。
- データ生成:
  X_1, ..., X_20 ~ i.i.d. N(0, 1)
  beta_0 = -0.5, beta = (0.6, -0.5, 0.4, 0, ..., 0)
  Y | X ~ Bernoulli(expit(beta_0 + X @ beta))
  開発データ標本サイズ n = 120、独立検証データ標本サイズ n_val = 20000
- 変数選択: 訓練データ内で Y と X_j の標本相関係数の絶対値 |r_j| が大きい上位 k = 5 個を選択。
- モデルの当てはめ: 切片ありのロジスティック回帰（最尤推定、ニュートン・ラフソン法、正則化なし）。
- 交差検証: 5分割（Y の層化なし、ランダム分割）。
- 独立なシード（5個）: [20271701, 20271702, 20271703, 20271704, 20271705]
- 反復数: 各シード R = 100 回（合計 500 データセット）。
- 合格基準:
  C1: 全体平均で mean(AUC_i - AUC_iii) > 0.02 + 3 * SE、かつ5シードすべてで mean(AUC_i - AUC_iii) > 0。
  C2: 全体平均で |mean(AUC_ii - AUC_iii)| <= 0.03、かつ5シードすべてで |mean(AUC_ii - AUC_iii)| < |mean(AUC_i - AUC_iii)|。
  C3: 全体平均で mean(cal_slope) < 1 - 3 * SE、かつ5シードすべてで mean(cal_slope) < 1。
- 失敗条件（黙って除外せず件数を報告する）:
  - ニュートン・ラフソン法の非収束（max_iter=50、最大絶対勾配 > 1e-6）
  - ヘッセ行列の特異（線形方程式が解けない、または非有限値）
  - 完全分離・準完全分離（線形予測子 |eta| > 30）
  - 分割内または検証データで Y が単一クラスのみ
  - 上記いずれかが起きた反復は失敗として件数を記録し、成功した反復のみで集計するとともに、
    失敗率が 5% を超えたら全体判定を「要検討（失敗過多）」とする。

実行後の訂正の記録（上の仕様、シード、合否の基準は変えていない）:
- 2027-01-01 標準誤差の定義の訂正。検証データはシードごとに1組で、同じシードの100反復が共有する。
  検証データを使う量（AUC(iii)、オラクルAUC、(i)-(iii)、(ii)-(iii)、較正傾き、較正切片）を
  500個の独立な値とみなした sd/sqrt(500) は誤りだった。これらはシード平均5個の sd/sqrt(5) に直した。
  開発データだけで決まる量は反復が独立なので、もとの定義のままである。
  同じシードで再実行し、平均値は訂正前と一致した。C1, C2, C3 の合否は訂正の前後で同じ。
- 事後診断（別シード）は sim_ch17_diag.py にある。
- 本文の「(ii) 選択を各分割の内側で行う交差検証」は、上の仕様で「入れ子型」と呼んだものである
  （内側の調整用の交差検証はないので、呼び名を改めた）。
"""
import json
import pathlib
import platform
import time
import numpy as np
import scipy
from scipy.special import expit
from scipy.stats import rankdata

SEEDS = [20271701, 20271702, 20271703, 20271704, 20271705]
REPS_PER_SEED = 100
N_DEV = 120
N_VAL = 20000
P_TOTAL = 20
K_SELECT = 5
N_FOLDS = 5
BETA0 = -0.5
BETA = np.array([0.6, -0.5, 0.4] + [0.0] * (P_TOTAL - 3), dtype=float)
MAX_ITER = 50
TOL = 1e-6
ETA_LIMIT = 30.0


def fit_logistic(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, bool, str]:
    """切片ありロジスティック回帰のMLEをニュートン・ラフソン法で解く。"""
    n = X.shape[0]
    Xd = np.column_stack([np.ones(n), X])
    beta = np.zeros(Xd.shape[1], dtype=float)
    for _ in range(MAX_ITER):
        eta = Xd @ beta
        if not np.all(np.isfinite(eta)) or np.max(np.abs(eta)) > ETA_LIMIT:
            return beta, False, "separation_or_overflow"
        p = expit(eta)
        g = Xd.T @ (y - p)
        if np.max(np.abs(g)) <= TOL:
            return beta, True, "ok"
        w = p * (1.0 - p)
        H = Xd.T @ (w[:, None] * Xd)
        if not np.all(np.isfinite(H)):
            return beta, False, "nonfinite_hessian"
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            return beta, False, "singular_hessian"
        if not np.all(np.isfinite(step)):
            return beta, False, "nonfinite_step"
        # バックトラッキング（対数尤度が増える向きへ）
        ll_cur = np.sum(y * eta - np.logaddexp(0.0, eta))
        alpha = 1.0
        accepted = False
        while alpha >= 1.0 / 1024.0:
            beta_new = beta + alpha * step
            eta_new = Xd @ beta_new
            if np.all(np.isfinite(eta_new)) and np.max(np.abs(eta_new)) <= ETA_LIMIT:
                ll_new = np.sum(y * eta_new - np.logaddexp(0.0, eta_new))
                if ll_new >= ll_cur - 1e-12:
                    beta = beta_new
                    accepted = True
                    break
            alpha *= 0.5
        if not accepted:
            return beta, False, "line_search_failed"
    return beta, False, "max_iter_reached"


def select_top_k(X: np.ndarray, y: np.ndarray, k: int) -> np.ndarray:
    """|標本相関係数| が大きい上位 k 列のインデックスを返す。"""
    yc = y - y.mean()
    y_norm = np.linalg.norm(yc)
    if y_norm == 0.0:
        raise ValueError("single_class")
    Xc = X - X.mean(axis=0, keepdims=True)
    x_norms = np.linalg.norm(Xc, axis=0)
    corrs = np.zeros(X.shape[1], dtype=float)
    pos = x_norms > 0.0
    corrs[pos] = np.abs((Xc[:, pos].T @ yc) / (x_norms[pos] * y_norm))
    return np.argsort(-corrs, kind="mergesort")[:k]


def auc_mw(y: np.ndarray, score: np.ndarray) -> float:
    """同点を 0.5 で扱うマン・ホイットニー式 AUC。"""
    pos = y == 1
    n1 = int(np.sum(pos))
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    ranks = rankdata(score, method="average")
    return float((np.sum(ranks[pos]) - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def run_one_dataset(rng: np.random.Generator, X_val: np.ndarray, y_val: np.ndarray) -> dict:
    X = rng.standard_normal((N_DEV, P_TOTAL))
    y = rng.binomial(1, expit(BETA0 + X @ BETA)).astype(float)
    if y.sum() == 0 or y.sum() == N_DEV:
        return {"ok": False, "reason": "single_class_dev"}

    # 全データでの選択と当てはめ
    cols_full = select_top_k(X, y, K_SELECT)
    beta_full, ok, reason = fit_logistic(X[:, cols_full], y)
    if not ok:
        return {"ok": False, "reason": f"full_{reason}"}
    eta_app = beta_full[0] + X[:, cols_full] @ beta_full[1:]
    auc_app = auc_mw(y, eta_app)

    # 独立検証データでの評価と較正傾き・切片
    eta_val = beta_full[0] + X_val[:, cols_full] @ beta_full[1:]
    if not np.all(np.isfinite(eta_val)) or np.max(np.abs(eta_val)) > ETA_LIMIT:
        return {"ok": False, "reason": "val_eta_overflow"}
    auc_val = auc_mw(y_val, eta_val)
    cal_coef, ok, reason = fit_logistic(eta_val[:, None], y_val)
    if not ok:
        return {"ok": False, "reason": f"cal_{reason}"}
    cal_int_free, cal_slope = float(cal_coef[0]), float(cal_coef[1])
    # 較正切片（傾き1固定: logit P(Y=1|eta) = a + eta）
    a_citl = 0.0
    for _ in range(MAX_ITER):
        p_c = expit(a_citl + eta_val)
        g_c = float(np.sum(y_val - p_c))
        if abs(g_c) <= TOL:
            break
        h_c = float(np.sum(p_c * (1.0 - p_c)))
        if h_c <= 0.0:
            return {"ok": False, "reason": "citl_singular"}
        a_citl += g_c / h_c

    # 5分割交差検証（(i) 漏洩あり, (ii) 入れ子型）
    perm = rng.permutation(N_DEV)
    folds = np.array_split(perm, N_FOLDS)
    pred_leaky = np.empty(N_DEV, dtype=float)
    pred_nested = np.empty(N_DEV, dtype=float)
    for f_idx in range(N_FOLDS):
        te = folds[f_idx]
        tr = np.concatenate([folds[j] for j in range(N_FOLDS) if j != f_idx])
        y_tr = y[tr]
        if y_tr.sum() == 0 or y_tr.sum() == len(y_tr):
            return {"ok": False, "reason": "single_class_fold"}
        # (i) 漏洩あり
        b_l, ok, reason = fit_logistic(X[tr][:, cols_full], y_tr)
        if not ok:
            return {"ok": False, "reason": f"leaky_{reason}"}
        pred_leaky[te] = b_l[0] + X[te][:, cols_full] @ b_l[1:]
        # (ii) 入れ子型
        cols_tr = select_top_k(X[tr], y_tr, K_SELECT)
        b_n, ok, reason = fit_logistic(X[tr][:, cols_tr], y_tr)
        if not ok:
            return {"ok": False, "reason": f"nested_{reason}"}
        pred_nested[te] = b_n[0] + X[te][:, cols_tr] @ b_n[1:]

    auc_leaky = auc_mw(y, pred_leaky)
    auc_nested = auc_mw(y, pred_nested)
    true_selected = int(np.sum(cols_full < 3))
    return {
        "ok": True,
        "event_rate": float(y.mean()),
        "auc_app": auc_app,
        "auc_leaky": auc_leaky,
        "auc_nested": auc_nested,
        "auc_val": auc_val,
        "cal_slope": cal_slope,
        "cal_int_free": cal_int_free,
        "cal_int_large": float(a_citl),
        "true_selected": true_selected,
    }


def main() -> None:
    t0 = time.perf_counter()
    all_rows = []
    seed_summaries = []
    failures: dict[str, int] = {}

    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        X_val = rng.standard_normal((N_VAL, P_TOTAL))
        y_val = rng.binomial(1, expit(BETA0 + X_val @ BETA)).astype(float)
        # 真のモデル（オラクル）の検証データ AUC
        auc_oracle = auc_mw(y_val, BETA0 + X_val @ BETA)
        rows = []
        n_fail = 0
        for _ in range(REPS_PER_SEED):
            res = run_one_dataset(rng, X_val, y_val)
            if res["ok"]:
                res["seed"] = seed
                res["auc_oracle"] = auc_oracle
                rows.append(res)
                all_rows.append(res)
            else:
                n_fail += 1
                failures[res["reason"]] = failures.get(res["reason"], 0) + 1
        d1 = np.array([r["auc_leaky"] - r["auc_val"] for r in rows])
        d2 = np.array([r["auc_nested"] - r["auc_val"] for r in rows])
        sl = np.array([r["cal_slope"] for r in rows])
        seed_summaries.append({
            "seed": seed,
            "n_ok": len(rows),
            "n_fail": n_fail,
            "auc_oracle": auc_oracle,
            "mean_auc_app": float(np.mean([r["auc_app"] for r in rows])),
            "mean_auc_leaky": float(np.mean([r["auc_leaky"] for r in rows])),
            "mean_auc_nested": float(np.mean([r["auc_nested"] for r in rows])),
            "mean_auc_val": float(np.mean([r["auc_val"] for r in rows])),
            "mean_diff_leaky": float(d1.mean()),
            "se_diff_leaky": float(d1.std(ddof=1) / np.sqrt(len(d1))),
            "mean_diff_nested": float(d2.mean()),
            "se_diff_nested": float(d2.std(ddof=1) / np.sqrt(len(d2))),
            "mean_cal_slope": float(sl.mean()),
            "se_cal_slope": float(sl.std(ddof=1) / np.sqrt(len(sl))),
            "mean_cal_int_large": float(np.mean([r["cal_int_large"] for r in rows])),
            "mean_true_selected": float(np.mean([r["true_selected"] for r in rows])),
        })

    n_total = len(SEEDS) * REPS_PER_SEED
    n_ok = len(all_rows)
    n_fail_total = n_total - n_ok
    fail_rate = n_fail_total / n_total

    def mean_se(values: np.ndarray, shared_val: bool) -> tuple[float, float]:
        # shared_val: 同じシードの反復が検証データを共有する量。SE はシード平均から出す。
        if shared_val:
            seeds = np.array([r["seed"] for r in all_rows])
            units = np.array([values[seeds == s].mean() for s in SEEDS])
        else:
            units = values
        return float(values.mean()), float(units.std(ddof=1) / np.sqrt(len(units)))

    shared_keys = {"auc_val", "auc_oracle", "cal_slope", "cal_int_large", "cal_int_free"}

    def ms(key: str) -> tuple[float, float]:
        return mean_se(np.array([r[key] for r in all_rows]), key in shared_keys)

    d1_all = np.array([r["auc_leaky"] - r["auc_val"] for r in all_rows])
    d2_all = np.array([r["auc_nested"] - r["auc_val"] for r in all_rows])
    d1_mean, d1_se = mean_se(d1_all, True)
    d2_mean, d2_se = mean_se(d2_all, True)
    sl_mean, sl_se = ms("cal_slope")
    sl_lt1_frac = float(np.mean([r["cal_slope"] < 1.0 for r in all_rows]))

    c1_pass = (d1_mean > 0.02 + 3.0 * d1_se) and all(s["mean_diff_leaky"] > 0.0 for s in seed_summaries)
    c2_pass = (abs(d2_mean) <= 0.03) and all(abs(s["mean_diff_nested"]) < abs(s["mean_diff_leaky"]) for s in seed_summaries)
    c3_pass = (sl_mean < 1.0 - 3.0 * sl_se) and all(s["mean_cal_slope"] < 1.0 for s in seed_summaries)
    fail_ok = fail_rate <= 0.05

    elapsed = time.perf_counter() - t0
    out = {
        "spec": {
            "seeds": SEEDS,
            "reps_per_seed": REPS_PER_SEED,
            "n_dev": N_DEV,
            "n_val": N_VAL,
            "p_total": P_TOTAL,
            "k_select": K_SELECT,
            "n_folds": N_FOLDS,
            "beta0": BETA0,
            "beta": BETA.tolist(),
        },
        "env": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__},
        "elapsed_sec": round(elapsed, 2),
        "n_total": n_total,
        "n_ok": n_ok,
        "n_fail": n_fail_total,
        "fail_rate": fail_rate,
        "failures": failures,
        "overall": {
            "auc_app": ms("auc_app"),
            "auc_leaky": ms("auc_leaky"),
            "auc_nested": ms("auc_nested"),
            "auc_val": ms("auc_val"),
            "auc_oracle": ms("auc_oracle"),
            "diff_leaky_minus_val": [d1_mean, d1_se],
            "diff_nested_minus_val": [d2_mean, d2_se],
            "cal_slope": [sl_mean, sl_se],
            "cal_slope_lt1_frac": sl_lt1_frac,
            "cal_int_large": ms("cal_int_large"),
            "cal_int_free": ms("cal_int_free"),
            "event_rate": ms("event_rate"),
            "true_selected": ms("true_selected"),
        },
        "per_seed": seed_summaries,
        "criteria": {
            "C1_leaky_optimistic": c1_pass,
            "C2_nested_close": c2_pass,
            "C3_slope_lt_1": c3_pass,
            "failure_rate_le_5pct": fail_ok,
            "all_pass": bool(c1_pass and c2_pass and c3_pass and fail_ok),
        },
    }
    out_path = pathlib.Path(__file__).resolve().parent / "sim_ch17_result.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"env: {out['env']}")
    print(f"Elapsed: {elapsed:.2f}s, ok={n_ok}/{n_total}, fail={failures}")
    print(f"  AUC(oracle) = {out['overall']['auc_oracle'][0]:.4f}")
    print(f"  AUC(app)    = {out['overall']['auc_app'][0]:.4f} (SE {out['overall']['auc_app'][1]:.4f})")
    print(f"  AUC(i) leak = {out['overall']['auc_leaky'][0]:.4f} (SE {out['overall']['auc_leaky'][1]:.4f})")
    print(f"  AUC(ii) nest= {out['overall']['auc_nested'][0]:.4f} (SE {out['overall']['auc_nested'][1]:.4f})")
    print(f"  AUC(iii) val= {out['overall']['auc_val'][0]:.4f} (SE {out['overall']['auc_val'][1]:.4f})")
    print(f"  (i)-(iii)   = {d1_mean:+.4f} (SE {d1_se:.4f})")
    print(f"  (ii)-(iii)  = {d2_mean:+.4f} (SE {d2_se:.4f})")
    print(f"  cal_slope   = {sl_mean:.4f} (SE {sl_se:.4f}), frac<1 = {sl_lt1_frac:.3f}")
    print(f"  true_sel    = {out['overall']['true_selected'][0]:.2f}/3")
    print(f"  criteria    = {out['criteria']}")


if __name__ == "__main__":
    main()
