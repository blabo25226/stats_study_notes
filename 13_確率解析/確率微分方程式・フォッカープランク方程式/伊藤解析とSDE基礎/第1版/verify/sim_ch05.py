"""第5章の数値実験：dX = X dW（伊藤型の式）にオイラー・丸山法とホイン法を使う。

事前に固定した設定（結果を見る前に書いた。変えない）
  目的: T=1、sigma=1、X_0=1。刻み h=2^-4..2^-8（2^-8 の道を間引く）で
        EM:   X <- X (1 + dW)
        ホイン: 予測 X' = X + X dW、 X <- X + (X + X') dW / 2
  理論: E[EM] = 1（どの h でも厳密）、E[ホイン] = (1 + h/2)^(1/h)（どの h でも厳密、h->0 で e^{1/2}）。
        あわせて、左端の和 sum W_left dW の平均 0、端点の平均の和 sum (W_left+W_right)/2 dW の平均 1/2（厳密）。
        EM は exp(W_1 - 1/2)（伊藤解）、ホインは exp(W_1)（ストラトノビッチ解）に強収束する。
  シード: 20261231（SeedSequence.spawn で 40 ブロック）。道の数 M=400000。
  比較（k=4 個、h=2^-8）: EM の平均、ホインの平均、左端の和の平均、端点の平均の和の平均。
  合否: (1) |推定-理論| <= z*SE、z は両側 0.005/k。
        (2) SE <= 0.02*|理論|（理論が 0 の左端の和は、尺度 1/2 に対して SE <= 0.01）。
        (3) 対照: EM の平均は e^{1/2} から、ホインの平均は 1 から、z*SE より大きく離れる。
        (4) 根平均2乗誤差の両対数の傾き: EM（対 伊藤解）0.5±0.15、ホイン（対 ストラトノビッチ解）1±0.15。
  失敗条件: どれか1つでも外れたら非0で終了する。シードを変えてやり直さない。
  仮定を外す記録（合否に含めない）: ホイン法と伊藤解の根平均2乗誤差（0 に近づかないはず）。
"""
import json
import math
import pathlib
import platform
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import scipy
from scipy.stats import norm

SEED = 20261231
M, B = 400_000, 40
KS = [4, 5, 6, 7, 8]


def mom(a):
    return np.array([a.size, a.sum(), (a * a).sum()])


def block(ss):
    rng = np.random.default_rng(ss)
    m, n = M // B, 2 ** KS[-1]
    d = rng.standard_normal((m, n)) * math.sqrt(1.0 / n)
    w1 = d.sum(axis=1)
    ito, strat = np.exp(w1 - 0.5), np.exp(w1)
    out = {}
    for k in KS:
        s = 2 ** (KS[-1] - k)
        dw = d.reshape(m, n // s, s).sum(axis=2)
        em = np.prod(1 + dw, axis=1)
        heun = np.prod(1 + dw + dw**2 / 2, axis=1)
        out[("em", k)] = mom(em)
        out[("heun", k)] = mom(heun)
        out[("e_em", k)] = mom((em - ito) ** 2)
        out[("e_heun", k)] = mom((heun - strat) ** 2)
        out[("e_wrong", k)] = mom((heun - ito) ** 2)
        if k == KS[-1]:
            w = np.cumsum(dw, axis=1)
            left = w - dw
            out["left"] = mom(np.sum(left * dw, axis=1))
            out["trap"] = mom(np.sum((left + w) / 2 * dw, axis=1))
    return out


def stats(v):
    n, s, q = v
    mean = s / n
    return mean, math.sqrt(max(q / n - mean**2, 0) / (n - 1))


def main():
    print("python", platform.python_version(), "numpy", np.__version__, "scipy", scipy.__version__)
    seeds = np.random.SeedSequence(SEED).spawn(B)
    with ProcessPoolExecutor(max_workers=4) as ex:
        res = list(ex.map(block, seeds))
    tot = {k: sum(r[k] for r in res) for k in res[0]}
    z = float(norm.ppf(1 - 0.005 / 4 / 2))
    h8 = 2.0 ** -KS[-1]
    checks = [
        ("em", ("em", 8), 1.0, 0.02),
        ("heun", ("heun", 8), (1 + h8 / 2) ** 256, 0.02 * (1 + h8 / 2) ** 256),
        ("left", "left", 0.0, 0.01),
        ("trap", "trap", 0.5, 0.01),
    ]
    ok = True
    result = {"z": z, "M": M, "seed": SEED}
    for name, key, th, se_max in checks:
        mean, se = stats(tot[key])
        good = abs(mean - th) <= z * se and se <= se_max
        ok &= good
        result[name] = {"mean": mean, "se": se, "theory": th, "pass": bool(good)}
        print(f"{name}: mean={mean:.5f} se={se:.5f} theory={th:.5f} pass={good}")
    for name, other in (("em", math.exp(0.5)), ("heun", 1.0)):
        mean, se = stats(tot[(name, 8)])
        good = abs(mean - other) > z * se
        ok &= good
        print(f"control {name} vs {other:.4f}: rejected={good}")
    hs = [2.0**-k for k in KS]
    rmse = {nm: [math.sqrt(stats(tot[(nm, k)])[0]) for k in KS] for nm in ("e_em", "e_heun", "e_wrong")}
    for nm, target in (("e_em", 0.5), ("e_heun", 1.0)):
        slope = float(np.polyfit(np.log(hs), np.log(rmse[nm]), 1)[0])
        good = abs(slope - target) <= 0.15
        ok &= good
        result[nm + "_slope"] = slope
        print(f"{nm}: slope={slope:.3f} pass={good}")
    result["rmse"] = rmse
    result["means"] = {nm: [stats(tot[(nm, k)])[0] for k in KS] for nm in ("em", "heun")}
    result["ses"] = {nm: [stats(tot[(nm, k)])[1] for k in KS] for nm in ("em", "heun")}
    print("rmse", {k: [round(x, 4) for x in v] for k, v in rmse.items()})
    here = pathlib.Path(__file__).resolve().parent
    (here / "sim_ch05_result.json").write_text(json.dumps(result, indent=1), encoding="utf-8")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9))
    for nm, mk, lab in (("em", "o", "Euler-Maruyama"), ("heun", "s", "Heun")):
        ax[0].errorbar(hs, result["means"][nm], yerr=[z * s for s in result["ses"][nm]], fmt=mk, ms=4, label=lab)
    ax[0].plot(hs, [1.0] * len(hs), "k:", lw=1)
    ax[0].plot(hs, [(1 + h / 2) ** round(1 / h) for h in hs], "k--", lw=1)
    ax[0].set_xscale("log", base=2)
    ax[0].set_xlabel("h")
    ax[0].set_ylabel("sample mean of X_1")
    ax[0].set_ylim(0.9, 1.75)
    ax[0].legend(fontsize=7, loc="center right")
    for nm, mk, lab in (("e_em", "o", "EM vs Ito sol."), ("e_heun", "s", "Heun vs Strat. sol."), ("e_wrong", "^", "Heun vs Ito sol.")):
        ax[1].loglog(hs, rmse[nm], mk + "-", ms=4, label=lab)
    ax[1].set_xscale("log", base=2)
    ax[1].set_xlabel("h")
    ax[1].set_ylabel("root mean square error")
    ax[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(here.parent / "figs" / "ch05_sim.pdf")
    print("ALL PASS" if ok else "FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
