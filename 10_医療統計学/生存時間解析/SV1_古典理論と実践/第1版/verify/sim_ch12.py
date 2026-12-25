"""SV1 第12章の数値実験（現状データの NPMLE の収束の速さ）。

以下の設定と合否の基準は、結果を見る前に書いて固定した。

モデル: T ~ 指数分布（率1）、検査時刻 C は T と独立。推定するのは t0=1 での F(t0)=1-exp(-1)。
  F^_n(t0) は、現状データの NPMLE の、t0 以下で最大の検査時刻での値（なければ 0）とする。
設計A（連続な検査時刻）: C ~ U(0,2)。密度 g(t0)=0.5。
設計B（格子の検査時刻）: C は {0.5, 1, 1.5} の一様分布。
標本の大きさ n = 100, 400, 1600, 6400, 25600。反復 R=4000。
シード 20261225（SeedSequence.spawn で設計と n ごとに分ける）。
比べる理論値:
  設計A: n^{1/3}(F^-F) の標準偏差の極限 kappa*SD(Z)、kappa={4F(1-F)f/g}^{1/3}、
         Z=argmin{W(h)+h^2}（W は両側ブラウン運動）。SD(Z) は別の乱数で [-3,3] を刻み 0.002 で離散化して求める
         （反復 40000）。
判定:
  S1 設計Aの log RMSE の log n に対する回帰の傾き（5点）が [-0.37, -0.29]。
  S2 設計Bの同じ傾きが [-0.53, -0.47]。
  S3 設計Aの n=25600 で、|SD(n^{1/3}(F^-F)) / (kappa*SD(Z)) - 1| <= 0.08。
不合格なら非0で終わる。
"""
import json
import pathlib
import platform
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import scipy
import sklearn
from sklearn.isotonic import isotonic_regression

HERE = pathlib.Path(__file__).resolve().parent
SEED = 20261225
NS = [100, 400, 1600, 6400, 25600]
R = 4000
T0 = 1.0
F0 = 1.0 - np.exp(-1.0)
NBLOCK = 8


def one_block(args):
    design, n, reps, ss = args
    rng = np.random.default_rng(ss)
    out = np.empty(reps)
    for r in range(reps):
        t = rng.exponential(1.0, n)
        if design == "A":
            c = rng.uniform(0.0, 2.0, n)
            order = np.argsort(c, kind="stable")
            c, t = c[order], t[order]
            fit = isotonic_regression((t <= c).astype(float))
            k = np.searchsorted(c, T0, side="right")
            out[r] = fit[k - 1] if k > 0 else 0.0
        else:
            idx = rng.integers(0, 3, n)
            s = np.array([0.5, 1.0, 1.5])
            d = t <= s[idx]
            nk = np.bincount(idx, minlength=3)
            rk = np.bincount(idx, weights=d, minlength=3)
            keep = nk > 0
            fit = np.zeros(3)
            fit[keep] = isotonic_regression(rk[keep] / nk[keep], sample_weight=nk[keep])
            out[r] = fit[1]
    return out


def chernoff_block(args):
    reps, ss = args
    rng = np.random.default_rng(ss)
    step, half = 0.002, 1500
    h = step * np.arange(1, half + 1)
    res = np.empty(reps)
    for a in range(0, reps, 500):
        m = min(500, reps - a)
        right = np.cumsum(rng.standard_normal((m, half)), axis=1) * np.sqrt(step) + h**2
        left = np.cumsum(rng.standard_normal((m, half)), axis=1) * np.sqrt(step) + h**2
        path = np.concatenate([left[:, ::-1], np.zeros((m, 1)), right], axis=1)
        res[a:a + m] = (np.argmin(path, axis=1) - half) * step
    return res


def main():
    print("Python", platform.python_version(), "NumPy", np.__version__, "SciPy", scipy.__version__,
          "scikit-learn", sklearn.__version__)
    root = np.random.SeedSequence(SEED)
    children = root.spawn(2 * len(NS) + 1)
    result = {}
    with ProcessPoolExecutor(max_workers=NBLOCK) as ex:
        i = 0
        for design in "AB":
            for n in NS:
                subs = children[i].spawn(NBLOCK)
                i += 1
                est = np.concatenate(list(ex.map(one_block, [(design, n, R // NBLOCK, s) for s in subs])))
                e2 = (est - F0) ** 2
                rmse = float(np.sqrt(e2.mean()))
                se = float(e2.std(ddof=1) / np.sqrt(R) / (2 * rmse))
                sd = float(est.std(ddof=1))
                result[f"{design}{n}"] = {"rmse": rmse, "se": se, "sd": sd, "bias": float(est.mean() - F0)}
                print(design, n, f"rmse={rmse:.5f} se={se:.5f} sd={sd:.5f} bias={est.mean()-F0:+.5f}")
        subs = children[-1].spawn(NBLOCK)
        z = np.concatenate(list(ex.map(chernoff_block, [(5000, s) for s in subs])))
    x = np.log(NS)
    w = (x - x.mean()) / ((x - x.mean()) ** 2).sum()
    for design in "AB":
        rm = np.array([result[f"{design}{n}"]["rmse"] for n in NS])
        se = np.array([result[f"{design}{n}"]["se"] for n in NS])
        slope = float((w * np.log(rm)).sum())
        sse = float(np.sqrt(((w * se / rm) ** 2).sum()))
        result[f"slope{design}"] = slope
        result[f"slope{design}_se"] = sse
        print(f"slope {design} = {slope:.4f} (SE {sse:.4f})")
    kappa = (4 * F0 * (1 - F0) * np.exp(-1.0) / 0.5) ** (1 / 3)
    sdz = float(z.std(ddof=1))
    ratio = result["A25600"]["sd"] * 25600 ** (1 / 3) / (kappa * sdz)
    result.update({"kappa": float(kappa), "sdZ": sdz, "ratio": float(ratio)})
    print(f"kappa={kappa:.4f} sdZ={sdz:.4f} ratio={ratio:.4f}")
    checks = {
        "S1": -0.37 <= result["slopeA"] <= -0.29,
        "S2": -0.53 <= result["slopeB"] <= -0.47,
        "S3": abs(ratio - 1) <= 0.08,
    }
    print(checks)
    result["checks"] = {k: bool(v) for k, v in checks.items()}
    (HERE / "sim_ch12_result.json").write_text(json.dumps(result, indent=1), encoding="utf-8")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": ["Yu Gothic", "Meiryo", "MS Gothic"], "pdf.fonttype": 42,
                         "axes.unicode_minus": False})
    fig, ax = plt.subplots(figsize=(5.6, 2.8))
    ns = np.array(NS, float)
    for design, lab, mk, expo in (("A", "連続な検査時刻", "o", -1 / 3), ("B", "3点の格子", "s", -0.5)):
        rm = np.array([result[f"{design}{n}"]["rmse"] for n in NS])
        ax.loglog(ns, rm, mk + "-", color="C0" if design == "A" else "C1", label=lab)
        ax.loglog(ns, rm[-1] * (ns / ns[-1]) ** expo, ":", color="gray")
    ax.set_xlabel("標本の大きさ n")
    ax.set_ylabel("F(1) の推定の RMSE")
    ax.text(2000, 0.052, "点線の傾き -1/3", fontsize=8, color="gray")
    ax.text(130, 0.0135, "点線の傾き -1/2", fontsize=8, color="gray")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(HERE.parent / "figs" / "ch12_rate.pdf", metadata={"CreationDate": None})
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
