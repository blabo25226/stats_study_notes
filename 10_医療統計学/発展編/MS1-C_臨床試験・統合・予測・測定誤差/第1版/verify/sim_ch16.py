"""第16章の数値実験（変量効果メタアナリシスの両側5%検定の第1種の過誤）。

実行の前に固定したもの（結果を見る前に書いた）
  目的: (1) 分散 v_k = sigma_k^2 + tau^2 の正しい重みを使うハルトゥング・クナップの検定（tau^2 既知）の過誤が
        定理の値 0.05 に一致すること。(2) tau^2 を DL で推定したとき、正規分布の検定と
        ハルトゥング・クナップの検定（打ち切りなし、q を max(1, q) に打ち切る版）の過誤を比べる。
  設定: mu = 0、tau^2 = 0.05。研究内分散 sigma_k^2 は反復ごとに独立に、中央値 0.05、対数の標準偏差 0.8 の
        対数正規分布から引き、解析では既知とする。y_k ~ N(0, sigma_k^2 + tau^2) は独立。K = 3, 5, 10。
  方法: A = DL の tau^2 と正規分布（両側）。B = DL の重みの HKSJ（t の自由度 K-1）。
        C = B の q を max(1, q) に置き換える。D = 真の tau^2 の重みの HKSJ（定理の検定）。
  シード: 20271601。SeedSequence を K ごとに分け、さらに 8 本の流れに分ける。
  反復数: 各 K で 8 x 50000 = 400000。
  合否（D だけ）: |推定 - 0.05| <= zcrit*SE かつ SE <= 0.02*0.05。zcrit は 3 個の比較のボンフェローニ法で
        両側 0.005/3 の正規点。A, B, C には理論値がないので合否を付けず、SE を付けて報告する。
  予想（合否ではない）: A は 3 つの K すべてで 0.05 を超える。B は A より 0.05 に近い。
  失敗の条件: 非有限の値（q = 0 で割る場合など）が1本でもあれば不合格。件数を報告する。
        DL の推定値が 0 に打ち切られた割合と、q < 1 の割合も報告する。
"""
import json
import pathlib
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import scipy
from scipy.stats import norm, t as tdist

SEED = 20271601
KS = (3, 5, 10)
STREAMS, REPS = 8, 50000
TAU2, MED, SLOG = 0.05, 0.05, 0.8
ZCRIT = float(norm.isf(0.005 / 3 / 2))


def one(args):
    K, ss = args
    rng = np.random.default_rng(ss)
    s2 = MED * np.exp(SLOG * rng.standard_normal((REPS, K)))
    y = np.sqrt(s2 + TAU2) * rng.standard_normal((REPS, K))
    w = 1 / s2
    sw = w.sum(1)
    mf = (w * y).sum(1) / sw
    Q = (w * (y - mf[:, None]) ** 2).sum(1)
    t2 = np.maximum(0, (Q - (K - 1)) / (sw - (w ** 2).sum(1) / sw))

    def fit(tau2):
        ws = 1 / (s2 + np.asarray(tau2)[..., None])
        S = ws.sum(1)
        m = (ws * y).sum(1) / S
        q = (ws * (y - m[:, None]) ** 2).sum(1) / (K - 1)
        return m, S, q

    m, S, q = fit(t2)
    mt, St, qt = fit(np.full(REPS, TAU2))
    zc, tc = norm.isf(0.025), tdist.isf(0.025, K - 1)
    rej = [np.abs(m) * np.sqrt(S) > zc,
           np.abs(m) * np.sqrt(S / q) > tc,
           np.abs(m) * np.sqrt(S / np.maximum(1, q)) > tc,
           np.abs(mt) * np.sqrt(St / qt) > tc]
    bad = int((~np.isfinite(m / np.sqrt(q)) | ~np.isfinite(mt / np.sqrt(qt))).sum())
    return [int(r.sum()) for r in rej] + [int((t2 == 0).sum()), int((q < 1).sum()), bad]


def main():
    print("python", sys.version.split()[0], "numpy", np.__version__, "scipy", scipy.__version__)
    root = np.random.SeedSequence(SEED).spawn(len(KS))
    N = STREAMS * REPS
    out, ok = {}, True
    with ThreadPoolExecutor(8) as ex:
        for K, ss in zip(KS, root):
            tot = np.sum(list(ex.map(one, [(K, s) for s in ss.spawn(STREAMS)])), axis=0)
            p = tot[:6] / N
            se = np.sqrt(p[:4] * (1 - p[:4]) / N)
            passed = bool(abs(p[3] - 0.05) <= ZCRIT * se[3] and se[3] <= 0.02 * 0.05 and tot[6] == 0)
            ok &= passed
            out[K] = dict(zip("ABCD", p[:4].tolist()), se=se.tolist(), tau0=float(p[4]),
                          qlt1=float(p[5]), nonfinite=int(tot[6]), D_pass=passed)
            print(K, {k: round(float(v), 5) for k, v in zip("ABCD", p[:4])},
                  "se", np.round(se, 5).tolist(), "tau0", round(float(p[4]), 4),
                  "q<1", round(float(p[5]), 4), "nonfinite", int(tot[6]), "D", passed)
    (pathlib.Path(__file__).with_name("sim_ch16_result.json")).write_text(json.dumps(out, indent=1), encoding="utf-8")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
