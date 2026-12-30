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
         失敗条件: ニュートン法が収束しない反復がある、または上の条件を満たさない。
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
    """区間に切り詰めた値と、区間の外に出た反復の数。"""
    return np.clip(v, *box), int(np.sum((v < box[0]) | (v > box[1])))


def fit_both(x, y):
    """x, y: (反復, n)。LDA と最尤ロジスティック回帰の境界を返す。"""
    n = y.shape[1]
    n1 = y.sum(1); n0 = n - n1
    m1 = (x * y).sum(1) / n1; m0 = (x * (1 - y)).sum(1) / n0
    res = x - np.where(y == 1, m1[:, None], m0[:, None])
    s2 = (res ** 2).mean(1)
    beta = (m1 - m0) / s2
    beta0 = np.log(n1 / n0) - (m1 ** 2 - m0 ** 2) / (2 * s2)
    bnd_l = -beta0 / beta
    b0, b1 = beta0.copy(), beta.copy()     # 初期値は LDA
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
    else:
        raise RuntimeError("Newton did not converge")
    return bnd_l, -b0 / b1


def normal_job(args):
    delta, seed = args
    rng = np.random.default_rng(np.random.SeedSequence([seed, int(delta * 10)]))
    L, R = [], []
    for _ in range(40):
        y = rng.integers(0, 2, size=(500, 1000)).astype(float)
        x = rng.standard_normal((500, 1000)) + (y - 0.5) * delta
        l, r = fit_both(x, y); L.append(l); R.append(r)
    L, cL = truncate(np.concatenate(L), BOX_NORMAL)
    R, cR = truncate(np.concatenate(R), BOX_NORMAL)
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
    L, cL = truncate(np.concatenate(L), BOX_EXP)
    R, cR = truncate(np.concatenate(R), BOX_EXP)
    se = lambda v: v.std(ddof=1) / np.sqrt(v.size)
    return L.mean(), se(L), R.mean(), se(R), cL, cR


def theory(d):
    lam = lambda t: 1 / (1 + np.exp(-t))
    f = lambda x: 0.5 * (stats.norm.pdf(x, d / 2) + stats.norm.pdf(x, -d / 2)) * lam(d * x) * (1 - lam(d * x))
    return (d * d + 4) * integrate.quad(f, -30, 30)[0]


def main():
    print("python", sys.version.split()[0], "numpy", np.__version__, "scipy", scipy.__version__)
    ok = True
    cells = {}
    with ProcessPoolExecutor(max_workers=2) as ex:
        jobs = [(d, s) for d in (2.0, 3.0) for s in SEEDS]
        for (d, s), (ratio, se, md, mdse, cL, cR) in zip(jobs, ex.map(normal_job, jobs)):
            t = theory(d)
            passed = abs(ratio - t) <= 4 * se + 0.03 and se <= 0.02 * t
            ok &= passed
            print(f"Delta={d} seed={s} ratio={ratio:.4f} se={se:.4f} theory={t:.4f} "
                  f"n*(MSE_L-MSE_R)={md:.3f}({mdse:.3f}) clipped L={cL} LR={cR} {'pass' if passed else 'FAIL'}")
            cells[(d, s)] = f"{ratio:.3f} ({se:.4f})"
        for s, (ml, sl, mr, sr, cL, cR) in zip(SEEDS, ex.map(exp_job, SEEDS)):
            passed = abs(ml - 2 / 3) <= 4 * sl + 0.01 and abs(mr - np.log(3) / 2) <= 4 * sr + 0.01
            ok &= passed
            print(f"exp seed={s} LDA={ml:.4f}({sl:.4f}) LR={mr:.4f}({sr:.4f}) clipped L={cL} LR={cR} "
                  f"{'pass' if passed else 'FAIL'}")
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
