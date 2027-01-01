"""ML1 第4章の数値実験。LDA とロジスティック回帰の境界の推定。

実行の前に決めた内容（結果を見て変えない）:
  境界の推定値は、真の値（誤ったモデルでは極限）を内側に含む固定した区間に切り詰めてから使う。
  切り詰めないと LDA の境界は期待値をもたないためである（2群の標本平均の差 D が 0 の近くで 1/D の大きさになる）。
  区間は正規の実験で [-1, 1]（真の値 0 を中心に幅 1 ずつ）、指数の実験で [0, 2]
  （LDA の極限 2/3 と真の境界 log(3)/2=0.549 を内側に含み、下端は台 x>0 の端）。
  シード、反復回数、合格の基準は切り詰めを入れる前と同じ。
  実験1: pi=1/2, X|Y ~ N(±Delta/2, 1)。Delta=2,3。n=1000、反復 20000 回、シード 101, 202, 303。
         同じ標本に両方法を当て、切り詰めた境界 x*=-b0/b の平均2乗誤差の比 (LDA/ロジスティック) を
         理論値 (Delta^2+4)E[eta(1-eta)] と比べる。SE は対応を考えたデルタ法。
         合格: |比 - 理論値| <= 4 SE + 0.03（有限標本の許容幅）かつ SE <= 0.02*理論値。
         失敗条件: 有限の最尤推定量があるのに数値計算が失敗した反復がある、または上の条件を満たさない。
  推定値が定まらない反復（片群が空、群内の分散が0、傾きが0、有限の最尤推定量がない）は、
  本文の決まりどおり、その方法の境界を0で補う。補った回数と切り詰めた回数は別々に数える。
  実験2（仮定を外す）: X|Y=1 ~ 率1、Y=0 ~ 率3 の指数分布。n=4000、反復 2000 回、同じ3シード。
         切り詰めた境界の平均が LDA は 2/3、ロジスティックは log(3)/2 に、4 SE + 0.01 以内。
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import scipy
from scipy import integrate, stats

SEEDS = (101, 202, 303)
BOX_NORMAL = (-1.0, 1.0)
BOX_EXP = (0.0, 2.0)


def truncate(v, box):
    """区間に切り詰めた値と、区間の外に出た反復の数。v は有限の値だけを受け付ける。"""
    assert np.isfinite(v).all()
    return np.clip(v, *box), int(np.sum((v < box[0]) | (v > box[1])))


def finish(parts, box):
    """分割して計算した (境界, 補完, 数値失敗) をまとめ、切り詰めた値と3つの回数を返す。

    補完と数値失敗の反復は境界が0なので、切り詰めの回数には入らない。
    """
    v, comp, fail = (np.concatenate(a) for a in zip(*parts))
    t, clipped = truncate(v, box)
    return t, (int(comp.sum()), clipped, int(fail.sum()))


def fit_both(x, y):
    """x, y: (反復, n)。LDA と最尤ロジスティック回帰のそれぞれについて (境界, 補完, 数値失敗) を返す。

    境界はすべて有限。補完（数学的に定まらない）と数値失敗の反復の境界は0。
    """
    reps, n = y.shape
    one = y == 1
    n1 = y.sum(1); n0 = n - n1
    both = (n1 > 0) & (n0 > 0)
    hi1 = np.where(one, x, -np.inf).max(1); lo1 = np.where(one, x, np.inf).min(1)
    hi0 = np.where(one, -np.inf, x).max(1); lo0 = np.where(one, np.inf, x).min(1)
    m1 = (x * y).sum(1) / np.maximum(n1, 1); m0 = (x * (1 - y)).sum(1) / np.maximum(n0, 1)
    # 群内の値がそれぞれ一定なら群内の分散は0。丸め誤差を避けて最大値と最小値で判定する。
    constant = both & (hi1 == lo1) & (hi0 == lo0)
    flat = both & (m1 == m0)    # 傾きが0
    # 説明変数が1つのとき、有限の最尤推定量があるのは2群の範囲が内部で重なる場合に限る（ランク落ちも除かれる）。
    mle = both & (lo1 < hi0) & (lo0 < hi1)
    comp_l = ~both | constant | flat
    comp_r = ~mle | flat

    res = x - np.where(one, m1[:, None], m0[:, None])
    s2 = (res ** 2).mean(1)
    i = ~comp_l
    beta = np.zeros(reps); beta0 = np.zeros(reps); bnd_l = np.zeros(reps)
    beta[i] = (m1[i] - m0[i]) / s2[i]
    beta0[i] = np.log(n1[i] / n0[i]) - (m1[i] ** 2 - m0[i] ** 2) / (2 * s2[i])
    bnd_l[i] = -beta0[i] / beta[i]
    fail_l = ~np.isfinite(bnd_l)
    bnd_l[fail_l] = 0.0

    j = ~comp_r
    bnd_r = np.zeros(reps); fail_r = np.zeros(reps, dtype=bool)
    if not j.any():
        return (bnd_l, comp_l, fail_l), (bnd_r, comp_r, fail_r)
    x, y = x[j], y[j]
    b0, b1 = beta0[j], beta[j]     # 初期値は LDA
    for _ in range(30):
        p = 1 / (1 + np.exp(-(b0[:, None] + b1[:, None] * x)))
        g0 = (y - p).sum(1); g1 = ((y - p) * x).sum(1)
        w = p * (1 - p)
        h00 = w.sum(1); h01 = (w * x).sum(1); h11 = (w * x * x).sum(1)
        det = h00 * h11 - h01 ** 2
        d0 = (h11 * g0 - h01 * g1) / det; d1 = (h00 * g1 - h01 * g0) / det
        b0 += d0; b1 += d1
        if max(np.abs(d0).max(), np.abs(d1).max()) < 1e-8:
            break
    ok = (np.abs(d0) < 1e-8) & (np.abs(d1) < 1e-8) & np.isfinite(b0) & np.isfinite(b1) & (b1 != 0)
    b = np.zeros(ok.size)
    b[ok] = -b0[ok] / b1[ok]
    ok &= np.isfinite(b)
    b[~ok] = 0.0
    bnd_r[j] = b; fail_r[j] = ~ok
    return (bnd_l, comp_l, fail_l), (bnd_r, comp_r, fail_r)


def self_test():
    """定まらない標本の分類を、手で作った4標本で確かめる。"""
    x = np.array([[0.0, 1, 2, 3],     # 片群が空
                  [0.0, 0, 1, 1],     # 群内の分散が0（完全分離）
                  [-1.0, 1, -1, 1],   # 2群の平均が等しく傾きが0
                  [0.0, 2, 1, 3]])    # どちらの方法でも定まる
    y = np.array([[1.0, 1, 1, 1], [0, 0, 1, 1], [0, 0, 1, 1], [0, 0, 1, 1]])
    (bl, cl, fl), (br, cr, fr) = fit_both(x, y)
    assert cl.tolist() == [True, True, True, False] and cr.tolist() == [True, True, True, False]
    assert not fl.any() and not fr.any()
    assert np.allclose(bl, [0, 0, 0, 1.5]) and np.allclose(br, [0, 0, 0, 1.5])


def normal_job(args):
    delta, seed = args
    rng = np.random.default_rng(np.random.SeedSequence([seed, int(delta * 10)]))
    L, R = [], []
    for _ in range(40):
        y = rng.integers(0, 2, size=(500, 1000)).astype(float)
        x = rng.standard_normal((500, 1000)) + (y - 0.5) * delta
        l, r = fit_both(x, y); L.append(l); R.append(r)
    L, cL = finish(L, BOX_NORMAL)
    R, cR = finish(R, BOX_NORMAL)
    eL = L ** 2; eR = R ** 2
    ratio = eL.mean() / eR.mean()
    se = np.std(eL - ratio * eR, ddof=1) / eR.mean() / np.sqrt(eL.size)
    diff = eL - eR
    return ratio, se, 1000 * diff.mean(), 1000 * diff.std(ddof=1) / np.sqrt(diff.size), cL, cR


def exp_job(seed):
    rng = np.random.default_rng(np.random.SeedSequence([seed, 999]))
    L, R = [], []
    for _ in range(20):
        y = rng.integers(0, 2, size=(100, 4000)).astype(float)
        x = rng.exponential(1.0, (100, 4000)) / np.where(y == 1, 1.0, 3.0)
        l, r = fit_both(x, y); L.append(l); R.append(r)
    L, cL = finish(L, BOX_EXP)
    R, cR = finish(R, BOX_EXP)
    se = lambda v: v.std(ddof=1) / np.sqrt(v.size)
    return L.mean(), se(L), R.mean(), se(R), cL, cR


def theory(d):
    lam = lambda t: 1 / (1 + np.exp(-t))
    f = lambda x: 0.5 * (stats.norm.pdf(x, d / 2) + stats.norm.pdf(x, -d / 2)) * lam(d * x) * (1 - lam(d * x))
    return (d * d + 4) * integrate.quad(f, -30, 30)[0]


def main():
    print("python", sys.version.split()[0], "numpy", np.__version__, "scipy", scipy.__version__)
    self_test()
    ok = True
    cells = {}
    with ProcessPoolExecutor(max_workers=2) as ex:
        jobs = [(d, s) for d in (2.0, 3.0) for s in SEEDS]
        for (d, s), (ratio, se, md, mdse, cL, cR) in zip(jobs, ex.map(normal_job, jobs)):
            t = theory(d)
            passed = abs(ratio - t) <= 4 * se + 0.03 and se <= 0.02 * t and cL[2] == cR[2] == 0
            ok &= passed
            print(f"Delta={d} seed={s} ratio={ratio:.4f} se={se:.4f} theory={t:.4f} "
                  f"n*(MSE_L-MSE_R)={md:.3f}({mdse:.3f}) filled L={cL[0]} LR={cR[0]} "
                  f"clipped L={cL[1]} LR={cR[1]} failed L={cL[2]} LR={cR[2]} {'pass' if passed else 'FAIL'}")
            cells[(d, s)] = f"{ratio:.3f} ({se:.4f})"
        for s, (ml, sl, mr, sr, cL, cR) in zip(SEEDS, ex.map(exp_job, SEEDS)):
            passed = (abs(ml - 2 / 3) <= 4 * sl + 0.01 and abs(mr - np.log(3) / 2) <= 4 * sr + 0.01
                      and cL[2] == cR[2] == 0)
            ok &= passed
            print(f"exp seed={s} LDA={ml:.4f}({sl:.4f}) LR={mr:.4f}({sr:.4f}) filled L={cL[0]} LR={cR[0]} "
                  f"clipped L={cL[1]} LR={cR[1]} failed L={cL[2]} LR={cR[2]} {'pass' if passed else 'FAIL'}")
    # 本文の表（表の行: Delta & 理論値 & シード1 & シード2 & シード3）と出力を照合する
    tex = (Path(__file__).resolve().parent.parent / "parts" / "ch04.tex").read_text(encoding="utf-8")
    for d in (2.0, 3.0):
        row = " & ".join([f"{d:.0f}", f"{theory(d):.3f}"] + [cells[(d, s)] for s in SEEDS]) + r" \\"
        found = row in tex
        ok &= found
        print("table", "match" if found else "MISMATCH", row)
    if not ok:
        raise SystemExit(1)
    print("sim_ch04: すべて合格")


if __name__ == "__main__":
    main()
