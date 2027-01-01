"""ML2 第6章の数値実験。numpy だけを使う。

以下の目的・設定・合格基準・失敗の条件・乱数の種は、最初の実行の前に書いて固定した。

目的: 学習しない1層の自己 Attention と平均プーリングで作る特徴量が、位置符号の有無で
      「語順」を区別できるかを調べる。最後の線形層だけを学習する。
設定:
  語彙は a, b, c, d, e の5個。系列の長さ n=8。埋め込みの次元 d=d_k=d_v=64。
  埋め込み E（5 x 64）の成分は N(0, 1/2)、W_Q, W_K, W_V の成分は N(0, 1/64)。すべて固定し学習しない。
  位置符号は正弦波: PE(t)=(sin(w_k t), cos(w_k t))_{k=1..32}、w_k=10000^{-(k-1)/32}、t=0..7。
  特徴量: Att(X) の行の平均（64次元）。X は埋め込みの行（位置符号ありでは PE を足す）。
  最後の層: 切片に罰則をかけないリッジ回帰。目的関数は 残差平方和 + 1e-3 * ||beta||^2。
      ラベルは +1/-1、予測は出力の符号。閉じた式で解く。
  課題 order  : a と b はちょうど1個ずつで、位置は異なる2か所を一様に選ぶ。残り6個は c,d,e から独立一様。
               ラベルは「a が b より前」。
  課題 contain: b は1個（位置一様）。確率1/2で別の位置に a を1個置く。残りは c,d,e から独立一様。
               ラベルは「a が含まれる」（負の対照）。
  訓練 4000、試験 4000。種 0, 1, 2（SeedSequence(seed).spawn で重み・訓練・試験を分ける）。
  位置符号の有無は、同じ重み・同じ訓練・同じ試験データで比べる。
合格基準（どの種でも）:
  S1 位置符号なし: 試験の200系列を無作為に並べ替えたとき、特徴量の差の最大が 1e-10 以下。
  S2 位置符号なしの order: |正答率 - 0.5| <= 4*sqrt(0.25/4000)。
  S3 位置符号ありの order: 正答率 >= 0.70。
  S4 contain: 位置符号の有無のどちらでも正答率 >= 0.90。
失敗の条件: 上の基準のどれかが成り立たなければ非0で終了する。基準と設定は結果を見た後で変えない。

追記（最初の実行の後、再実行の前に書いた）:
  最初の実行は、種1の S3 が不合格だった（正答率 0.6158 < 0.70）。他の基準は満たした。
  品質基準 7.4 に従い、新しい種 3, 4, 5 と、訓練・試験を4倍（16000）にした再実行を1回だけ行う
  （引数 --rerun）。合格基準の値は変えない（S2 の幅は試験の数で決まる式のまま）。
  最初の実行の不合格は取り消さず、両方の結果を本文に書く。
"""
import platform
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

V, LEN, D, NTR, NTE, LAM = 5, 8, 64, 4000, 4000, 1e-3


def pe_table():
    w = 10000.0 ** (-np.arange(D // 2) / (D // 2))
    t = np.arange(LEN)[:, None]
    out = np.zeros((LEN, D))
    out[:, 0::2] = np.sin(t * w)
    out[:, 1::2] = np.cos(t * w)
    return out


def make_data(rng, n, task):
    tok = rng.integers(2, V, (n, LEN))                 # c, d, e
    pos = rng.permuted(np.tile(np.arange(LEN), (n, 1)), axis=1)[:, :2]
    rows = np.arange(n)
    tok[rows, pos[:, 1]] = 1                           # b
    if task == "order":
        tok[rows, pos[:, 0]] = 0                       # a
        y = np.where(pos[:, 0] < pos[:, 1], 1.0, -1.0)
    else:
        has = rng.integers(0, 2, n).astype(bool)
        tok[rows[has], pos[has, 0]] = 0
        y = np.where(has, 1.0, -1.0)
    return tok, y


def features(X, WQ, WK, WV):
    """X: (N, LEN, D) -> (N, D)。各行は鍵の方向の softmax。"""
    q, k, v = X @ WQ, X @ WK, X @ WV
    m = q @ k.transpose(0, 2, 1) / np.sqrt(D)
    m -= m.max(axis=2, keepdims=True)
    a = np.exp(m)
    a /= a.sum(axis=2, keepdims=True)
    return (a @ v).mean(axis=1)


def ridge(F, y):
    mu, ybar = F.mean(axis=0), y.mean()
    Fc = F - mu
    beta = np.linalg.solve(Fc.T @ Fc + LAM * np.eye(F.shape[1]), Fc.T @ (y - ybar))
    return beta, ybar - mu @ beta


def one_seed(seed):
    s_w, s_tr, s_te = np.random.SeedSequence(seed).spawn(3)
    rw = np.random.default_rng(s_w)
    E = rw.normal(0, np.sqrt(0.5), (V, D))
    WQ, WK, WV = (rw.normal(0, 1 / np.sqrt(D), (D, D)) for _ in range(3))
    PE = pe_table()
    res = {}
    for task in ("order", "contain"):
        rtr, rte = (np.random.default_rng(s) for s in
                    (s_tr.spawn(1)[0], s_te.spawn(1)[0]))
        ttr, ytr = make_data(rtr, NTR, task)
        tte, yte = make_data(rte, NTE, task)
        for use_pe in (False, True):
            add = PE if use_pe else 0.0
            Ftr = features(E[ttr] + add, WQ, WK, WV)
            Fte = features(E[tte] + add, WQ, WK, WV)
            beta, b0 = ridge(Ftr, ytr)
            correct = ((Fte @ beta + b0 > 0) == (yte > 0))
            rp = np.random.default_rng(1000 + seed)
            perm = rp.permuted(tte[:200], axis=1)
            gap = np.abs(features(E[perm] + add, WQ, WK, WV) - Fte[:200]).max()
            res[(task, use_pe)] = (correct.astype(float), float(gap))
    return seed, res


def set_size(ntr, nte):
    global NTR, NTE
    NTR, NTE = ntr, nte


def main():
    print("python", platform.python_version(), "numpy", np.__version__)
    global NTR, NTE
    rerun = "--rerun" in sys.argv
    if rerun:
        NTR = NTE = 16000
    seeds = [3, 4, 5] if rerun else [0, 1, 2]
    print("train", NTR, "test", NTE, "seeds", seeds)
    with ProcessPoolExecutor(max_workers=3, initializer=set_size, initargs=(NTR, NTE)) as ex:
        results = list(ex.map(one_seed, seeds))
    fails = []
    band = 4 * np.sqrt(0.25 / NTE)
    for seed, res in results:
        for task in ("order", "contain"):
            c0, g0 = res[(task, False)]
            c1, g1 = res[(task, True)]
            diff = c1 - c0
            se = diff.std(ddof=1) / np.sqrt(NTE)
            print(f"seed {seed} {task:7s}: noPE {c0.mean():.4f}  PE {c1.mean():.4f}  "
                  f"diff {diff.mean():+.4f} (SE {se:.4f})  perm gap noPE {g0:.1e} PE {g1:.1e}")
            if g0 > 1e-10:
                fails.append(f"S1 seed {seed} {task}")
            if task == "order":
                if abs(c0.mean() - 0.5) > band:
                    fails.append(f"S2 seed {seed}")
                if c1.mean() < 0.70:
                    fails.append(f"S3 seed {seed}")
            elif min(c0.mean(), c1.mean()) < 0.90:
                fails.append(f"S4 seed {seed}")
    print(f"band for S2: 0.5 +- {band:.4f}")
    print("FAIL: " + ", ".join(fails) if fails else "ALL PASS")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
