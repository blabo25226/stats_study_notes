"""第6章の数値実験：ラベルが雑音のデータで、リークのある評価とない評価を比べる。

目的・理論値（ch06.tex の命題・定理）・合否の基準は、実行の前にここへ固定した。
  乱数: SeedSequence(20261226).spawn(3)。シード1本あたり 200 反復（合計 600 反復）。
  推定値は反復の平均、標準誤差は反復の間の標準偏差/sqrt(反復数)。比較は同じデータで行い、差は対応のある差。
  A 変数選択  n=50, p=5000, 上位 k=20, 10分割, 最近重心。内側で選ぶ: 理論値 0.5。外側で選ぶ: 0.25 以下。
    候補 k in {5,10,20,50,100} の中の最小の CV（平らな交差検証）と、入れ子の交差検証（理論値 0.5）。
  B 標準化    n=50, p=20（列の尺度がばらばら）, 1近傍。理論値 0.5（内側）。外側との差は記録。|差|<0.02 を予想。
  C 補完      n=50, p=20, 欠測 30%（完全にランダム）, 最近重心。内側の平均で補完: 0.5。全体の平均: 記録。
              全体の「区分ごとの」平均（評価側のラベルを使う）: 0.5 より低くなるはず。
  D 過剰標本化 n=100, 陽性の確率 0.1, p=5, 1近傍, 区分ごとの誤りの平均。内側: |平均-0.5|<=0.02。外側: 記録。
  E 重複      患者50人×2行, p=5, 1近傍, 10分割。行で分割: 9/198。患者で分割: 0.5。
  F 時系列    ランダムウォーク n=200（増分は標準正規）。両隣の平均の一つ抜き（内部の点）: 0.5。
              最後の値で h 歩先を予測: h=1 で 1、h=10 で 10。
合否: 理論値を持つ量は |推定値-理論値| <= 4 SE。D の内側は上の幅。A の外側は 0.25 以下。
失敗条件: どれか1つでも外れたら非0で終了する。シードを変えて通るまで試さない。
変更の記録: 1回目の実行は全項目合格だったが約3分かかったので、順位の計算と並列の分け方だけを速くした。
  シード、反復数、乱数の使い方、基準は変えていない。
"""
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")  # 並列のプロセスどうしがスレッドを奪い合わないようにする
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
from concurrent.futures import ProcessPoolExecutor

import numpy as np

SEED = 20261226
REPS = 200
KS = (5, 10, 20, 50, 100)


def folds(rng, n, K=10):
    return np.array_split(rng.permutation(n), K)


def centroid_predict(Xtr, ytr, Xte):
    if ytr.min() == ytr.max():
        return np.full(len(Xte), ytr[0])
    c1, c0 = Xtr[ytr == 1].mean(0), Xtr[ytr == 0].mean(0)
    return (((Xte - c1) ** 2).sum(1) < ((Xte - c0) ** 2).sum(1)).astype(int)


def nn_predict(Xtr, ytr, Xte):
    d = ((Xte[:, None, :] - Xtr[None, :, :]) ** 2).sum(2)
    return ytr[d.argmin(1)]


def order_by_diff(X, y):
    if y.min() == y.max():
        return np.arange(X.shape[1])
    w = np.where(y == 1, 1.0 / y.sum(), -1.0 / (len(y) - y.sum()))  # 区分ごとの平均の差
    d = np.abs(w @ X)
    top = np.argpartition(-d, KS[-1])[:KS[-1]] if len(d) > KS[-1] else np.arange(len(d))
    return top[np.argsort(-d[top])]


def cv_select(X, y, fl, outer_order=None):
    """候補 KS ごとの誤分類数。outer_order を渡すと、その順位を全部の分割で使う（リーク）。"""
    wrong = np.zeros(len(KS))
    for te in fl:
        tr = np.ones(len(y), bool)
        tr[te] = False
        order = order_by_diff(X[tr], y[tr]) if outer_order is None else outer_order
        for j, k in enumerate(KS):
            cols = order[:k]
            wrong[j] += (centroid_predict(X[np.ix_(tr, cols)], y[tr], X[np.ix_(te, cols)]) != y[te]).sum()
    return wrong / len(y)


def exp_select(rng):
    n, p = 50, 5000
    X = rng.standard_normal((n, p))
    y = rng.integers(0, 2, n)
    fl = folds(rng, n)
    j20 = KS.index(20)
    inside = cv_select(X, y, fl)
    outside = cv_select(X, y, fl, outer_order=order_by_diff(X, y))
    nested = 0
    for te in fl:  # 外側
        tr = np.setdiff1d(np.arange(n), te)
        inner = cv_select(X[tr], y[tr], folds(rng, len(tr)))
        k = KS[int(inner.argmin())]
        cols = order_by_diff(X[tr], y[tr])[:k]
        nested += (centroid_predict(X[np.ix_(tr, cols)], y[tr], X[np.ix_(te, cols)]) != y[te]).sum()
    return inside[j20], outside[j20], inside.min(), nested / n


def plain_cv(X, y, fl, predict, prep=None):
    wrong = 0
    for te in fl:
        tr = np.ones(len(y), bool)
        tr[te] = False
        Xtr, Xte = X[tr], X[te]
        if prep is not None:
            Xtr, Xte = prep(Xtr, Xte)
        wrong += (predict(Xtr, y[tr], Xte) != y[te]).sum()
    return wrong / len(y)


def std_prep(Xtr, Xte):
    m, s = Xtr.mean(0), Xtr.std(0)
    return (Xtr - m) / s, (Xte - m) / s


def mean_impute(Xtr, Xte):
    m = np.nanmean(Xtr, axis=0)
    return np.where(np.isnan(Xtr), m, Xtr), np.where(np.isnan(Xte), m, Xte)


def exp_std(rng):
    n, p = 50, 20
    X = rng.standard_normal((n, p)) * np.logspace(-1, 1, p) + np.linspace(-3, 3, p)
    y = rng.integers(0, 2, n)
    fl = folds(rng, n)
    inside = plain_cv(X, y, fl, nn_predict, std_prep)
    outside = plain_cv((X - X.mean(0)) / X.std(0), y, fl, nn_predict)
    return inside, outside, outside - inside


def exp_impute(rng):
    n, p = 50, 20
    X = rng.standard_normal((n, p))
    X[rng.random((n, p)) < 0.3] = np.nan
    y = rng.integers(0, 2, n)
    fl = folds(rng, n)
    inside = plain_cv(X, y, fl, centroid_predict, mean_impute)
    allmean = plain_cv(np.where(np.isnan(X), np.nanmean(X, 0), X), y, fl, centroid_predict)
    Z = X.copy()
    for c in (0, 1):
        rows = y == c
        if rows.any():
            m = np.nanmean(X[rows], axis=0)
            Z[rows] = np.where(np.isnan(X[rows]), np.where(np.isnan(m), 0.0, m), X[rows])
    bylabel = plain_cv(Z, y, fl, centroid_predict)
    return inside, allmean, bylabel


def balanced_error(pred, y):
    return 0.5 * ((pred[y == 1] != 1).mean() + (pred[y == 0] != 0).mean())


def cv_pred(X, y, fl, predict):
    pred = np.empty(len(y), int)
    for te in fl:
        tr = np.ones(len(y), bool)
        tr[te] = False
        pred[te] = predict(X[tr], y[tr], X[te])
    return pred


def exp_over(rng):
    n, p = 100, 5
    while True:
        y = (rng.random(n) < 0.1).astype(int)
        if 0 < y.sum() < n / 2:
            break
    X = rng.standard_normal((n, p))
    # 内側: 学習側だけで陽性を複製する（1近傍では複製は予測を変えないので、そのまま1近傍）
    inside = balanced_error(cv_pred(X, y, folds(rng, n), nn_predict), y)
    pos = np.flatnonzero(y == 1)
    extra = rng.choice(pos, size=(n - len(pos)) - len(pos), replace=True)
    idx = np.concatenate([np.arange(n), extra])
    Xa, ya = X[idx], y[idx]
    outside = balanced_error(cv_pred(Xa, ya, folds(rng, len(ya)), nn_predict), ya)
    return inside, outside


def exp_dup(rng):
    M, p = 50, 5
    X = np.repeat(rng.standard_normal((M, p)), 2, axis=0)
    y = np.repeat(rng.integers(0, 2, M), 2)
    rows = plain_cv(X, y, folds(rng, 2 * M), nn_predict)
    gf = [np.concatenate([2 * g, 2 * g + 1]) for g in folds(rng, M)]
    grp = plain_cv(X, y, gf, nn_predict)
    return rows, grp


def exp_time(rng):
    n = 200
    y = np.cumsum(rng.standard_normal(n))
    loo = np.mean((y[1:-1] - 0.5 * (y[:-2] + y[2:])) ** 2)
    out = [loo]
    for h in (1, 10):
        t = np.arange(99, n - h)
        out.append(np.mean((y[t + h] - y[t]) ** 2))
    return tuple(out)


EXPS = {"select": exp_select, "std": exp_std, "impute": exp_impute,
        "over": exp_over, "dup": exp_dup, "time": exp_time}


def run(task):
    name, child = task
    rng = np.random.default_rng(child)
    return np.array([EXPS[name](rng) for _ in range(REPS)])


def main():
    print("python", sys.version.split()[0], "numpy", np.__version__)
    tasks = [(name, child) for ss in np.random.SeedSequence(SEED).spawn(3)
             for name, child in zip(EXPS, ss.spawn(len(EXPS)))]
    with ProcessPoolExecutor(6) as ex:
        done = list(ex.map(run, tasks))
    parts = [{name: done[i * len(EXPS) + j] for j, name in enumerate(EXPS)} for i in range(3)]
    names = {"select": ["inside k=20", "outside k=20", "flat min", "nested"],
             "std": ["inside", "outside", "diff"],
             "impute": ["inside", "all mean", "by label"],
             "over": ["inside", "outside"],
             "dup": ["rows", "patients"],
             "time": ["loo", "h=1", "h=10"]}
    theory = {("select", "inside k=20"): 0.5, ("select", "nested"): 0.5, ("std", "inside"): 0.5,
              ("impute", "inside"): 0.5, ("dup", "rows"): 9 / 198, ("dup", "patients"): 0.5,
              ("time", "loo"): 0.5, ("time", "h=1"): 1.0, ("time", "h=10"): 10.0}
    ok = True
    for name, cols in names.items():
        a = np.concatenate([p[name] for p in parts])
        for j, col in enumerate(cols):
            m, se = a[:, j].mean(), a[:, j].std(ddof=1) / np.sqrt(len(a))
            per = "/".join(f"{p[name][:, j].mean():.4f}" for p in parts)
            note = ""
            if (name, col) in theory:
                th = theory[(name, col)]
                passed = abs(m - th) <= 4 * se
                note = f"theory {th:.4f} dev {(m - th) / se:+.2f}SE {'OK' if passed else 'NG'}"
                ok &= bool(passed)
            if (name, col) == ("select", "outside k=20"):
                note = "OK" if m <= 0.25 else "NG"
                ok &= bool(m <= 0.25)
            if (name, col) == ("over", "inside"):
                note = "OK" if abs(m - 0.5) <= 0.02 else "NG"
                ok &= bool(abs(m - 0.5) <= 0.02)
            print(f"{name:7s} {col:13s} mean {m:.4f} SE {se:.4f} seeds {per} {note}")
    sel = np.concatenate([p["select"] for p in parts])
    for lab, d in [("outside-inside", sel[:, 1] - sel[:, 0]), ("flat-nested", sel[:, 2] - sel[:, 3])]:
        print(f"paired {lab}: {d.mean():.4f} SE {d.std(ddof=1) / np.sqrt(len(d)):.4f}")
    imp = np.concatenate([p["impute"] for p in parts])
    for lab, d in [("allmean-inside", imp[:, 1] - imp[:, 0]), ("bylabel-inside", imp[:, 2] - imp[:, 0])]:
        print(f"paired {lab}: {d.mean():.4f} SE {d.std(ddof=1) / np.sqrt(len(d)):.4f}")
    std = np.concatenate([p["std"] for p in parts])[:, 2]
    print("abs std diff mean", round(float(np.abs(std).mean()), 4))
    for lab, col in [("over diff", "over"), ("dup diff", "dup")]:
        a = np.concatenate([p[col] for p in parts])
        d = a[:, 1] - a[:, 0]
        print(f"paired {lab}: {d.mean():.4f} SE {d.std(ddof=1) / np.sqrt(len(d)):.4f}")
    print("outside k=20 quantiles", np.quantile(sel[:, 1], [0.1, 0.5, 0.9]))
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
