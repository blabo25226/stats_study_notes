"""第9章の乱数実験: オイラー・丸山法の強収束と弱収束の次数。

以下の設定と合否の基準は、実行の前に固定した。
A（強収束、乗法的雑音）: dX = X dW, X0=1, T=1。同じ道で厳密解 X_1=exp(W_1-1/2) と比べる。
   量は E(X_1-Y_N)^2。理論値 e-(1+h)^N（本文の式）。h=2^-3,...,2^-8、道 4e5 本。
B（弱収束、f(x)=x）: dX = X dt + 0.5 X dW, X0=1, T=1。同じ道の厳密解との差 Y_N-X_1 の平均で
   偏り E Y_N - E X_1 を推定する。理論値 (1+h)^N - e。h=2^-2,...,2^-6、道 1e6 本。
C（加法的雑音）: dX = -sin X dt + 0.5 dW, X0=1, T=1。刻み 2^-12 のオイラー・丸山解を参照解とする
   （厳密解ではない）。h=2^-3,...,2^-7、道 2e4 本。
シード 20261229。実験ごと、かたまり（A と B は2万本、C は2千本）ごとに SeedSequence.spawn で流れを分ける。
同じ実験の中では、同じ細かい増分を足し合わせて全部の h を作る（共通乱数）。
合否:
  (1) A, B の 11 個の比較で |推定値-理論値| <= z SE（z は両側 0.005/11 の点）。
  (2) A の SE <= 0.1*理論値、B の SE <= 0.1*|理論値|（統計誤差が離散化誤差より十分小さい）。
  (3) 傾き: A の根平均2乗誤差は 0.5±0.1、B の偏りの大きさは 1±0.15、C の根平均2乗誤差は 1±0.15。
傾きの標準誤差は、道を10組に分けて組ごとに回帰した傾きから求める。
実行: python verify/sim_ch09.py（全部合格なら終了コード0）。図は ../figs/ch09_sim.pdf。
"""
import json
import pathlib
import platform
import sys
from concurrent.futures import ProcessPoolExecutor
from statistics import NormalDist

import numpy as np

SEED = 20261229
CHUNK = 20_000
BATCHES = 10
CFG = {
    "A": {"levels": [3, 4, 5, 6, 7, 8], "fine": 8, "M": 400_000},
    "B": {"levels": [2, 3, 4, 5, 6], "fine": 6, "M": 1_000_000},
    "C": {"levels": [3, 4, 5, 6, 7], "fine": 12, "M": 20_000, "chunk": 2_000},
}


def chunk(args):
    exp, seq, m = args
    cfg = CFG[exp]
    nf = 2 ** cfg["fine"]
    rng = np.random.default_rng(seq)
    dw = rng.standard_normal((m, nf)) * np.sqrt(1.0 / nf)
    out = {}
    extra = {}
    if exp == "C":
        ref = np.ones(m)
        for k in range(nf):
            ref += -np.sin(ref) / nf + 0.5 * dw[:, k]
    else:
        w1 = dw.sum(axis=1)
        ref = np.exp(w1 - 0.5) if exp == "A" else np.exp(1.0 - 0.125 + 0.5 * w1)
    for lv in cfg["levels"]:
        n = 2 ** lv
        h = 1.0 / n
        inc = dw.reshape(m, n, nf // n).sum(axis=2)
        if exp == "A":
            y = np.prod(1.0 + inc, axis=1)
            out[lv] = (y - ref) ** 2
        elif exp == "B":
            y = np.prod(1.0 + h + 0.5 * inc, axis=1)
            out[lv] = y - ref
            extra[lv] = (y.sum(), (y ** 2).sum())
        else:
            y = np.ones(m)
            for k in range(n):
                y += -np.sin(y) * h + 0.5 * inc[:, k]
            out[lv] = (y - ref) ** 2
    stats = {lv: (v.sum(), (v ** 2).sum()) for lv, v in out.items()}
    return exp, m, stats, extra


def slope(hs, vals):
    return float(np.polyfit(np.log(hs), np.log(vals), 1)[0])


def main():
    print("Python", platform.python_version(), "NumPy", np.__version__)
    roots = np.random.SeedSequence(SEED).spawn(3)
    jobs = []
    for exp, root in zip("ABC", roots):
        size = CFG[exp].get("chunk", CHUNK)
        jobs += [(exp, s, size) for s in root.spawn(CFG[exp]["M"] // size)]
    with ProcessPoolExecutor(max_workers=8) as ex:
        results = list(ex.map(chunk, jobs))

    z = NormalDist().inv_cdf(1 - 0.005 / 11 / 2)
    ok = True
    summary = {"z": z}
    for exp in "ABC":
        res = [r for r in results if r[0] == exp]
        lvs = CFG[exp]["levels"]
        hs = np.array([2.0 ** -lv for lv in lvs])
        M = sum(r[1] for r in res)
        mean, se = [], []
        for lv in lvs:
            s1 = sum(r[2][lv][0] for r in res)
            s2 = sum(r[2][lv][1] for r in res)
            mu = s1 / M
            mean.append(mu)
            se.append(np.sqrt((s2 / M - mu ** 2) / (M - 1)))
        mean, se = np.array(mean), np.array(se)
        per = len(res) // BATCHES
        slopes = []
        for b in range(BATCHES):
            sub = res[b * per:(b + 1) * per]
            mb = np.array([sum(r[2][lv][0] for r in sub) for lv in lvs]) / sum(r[1] for r in sub)
            slopes.append(slope(hs, np.abs(mb) if exp == "B" else np.sqrt(mb)))
        sl = slope(hs, np.abs(mean) if exp == "B" else np.sqrt(mean))
        sl_se = float(np.std(slopes, ddof=1) / np.sqrt(BATCHES))
        target, tol = {"A": (0.5, 0.1), "B": (1.0, 0.15), "C": (1.0, 0.15)}[exp]
        ok_sl = abs(sl - target) <= tol
        ok &= ok_sl
        print(f"[{exp}] M={M} slope={sl:.3f} (SE {sl_se:.3f}) target {target}±{tol} {'PASS' if ok_sl else 'FAIL'}")
        entry = {"h": hs.tolist(), "mean": mean.tolist(), "se": se.tolist(), "slope": sl, "slope_se": sl_se}
        if exp in "AB":
            exact = [np.e - (1 + h) ** (1 / h) for h in hs] if exp == "A" else [(1 + h) ** (1 / h) - np.e for h in hs]
            entry["exact"] = exact
            for h, m_, s_, e_ in zip(hs, mean, se, exact):
                a = abs(m_ - e_) <= z * s_
                b = s_ <= 0.1 * abs(e_)
                ok &= a and b
                print(f"   h=1/{int(round(1/h))} est={m_:.6f} SE={s_:.6f} exact={e_:.6f} dev/SE={(m_-e_)/s_:+.2f} "
                      f"SE/|exact|={s_/abs(e_):.3f} {'PASS' if a and b else 'FAIL'}")
        else:
            for h, m_, s_ in zip(hs, mean, se):
                print(f"   h=1/{int(round(1/h))} rmse={np.sqrt(m_):.6f} SE(mse)/mse={s_/m_:.3f}")
        if exp == "B":
            ind = []
            for lv in lvs:
                s1 = sum(r[3][lv][0] for r in res) / M
                s2 = sum(r[3][lv][1] for r in res) / M
                ind.append(float(np.sqrt((s2 - s1 ** 2) / M)))
            entry["se_independent"] = ind
            print("   SE without coupling:", [f"{v:.6f}" for v in ind])
        summary[exp] = entry

    here = pathlib.Path(__file__).resolve().parent
    (here / "sim_ch09_result.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(9.0, 3.4))
    A, B, C = summary["A"], summary["B"], summary["C"]
    hA = np.array(A["h"])
    ax[0].loglog(hA, np.sqrt(A["mean"]), "o", label="multiplicative (dX = X dW)")
    ax[0].loglog(hA, np.sqrt(A["exact"]), "-", color="C0", lw=1)
    hC = np.array(C["h"])
    ax[0].loglog(hC, np.sqrt(C["mean"]), "s", color="C1", label="additive (dX = -sin X dt + 0.5 dW)")
    ax[0].loglog(hC, np.sqrt(C["mean"][0]) * hC / hC[0], "--", color="C1", lw=1, label="slope 1")
    ax[0].set_xlabel("h")
    ax[0].set_ylabel("root mean square error")
    ax[0].legend(fontsize=8)
    hB = np.array(B["h"])
    ax[1].errorbar(hB, np.abs(B["mean"]), yerr=z * np.array(B["se"]), fmt="o", label="|weak bias| (coupled)")
    ax[1].loglog(hB, np.abs(B["exact"]), "-", color="C0", lw=1, label="exact")
    ax[1].loglog(hB, B["se_independent"], "x--", color="C3", label="SE without coupling")
    ax[1].loglog(hB, B["se"], "^--", color="C2", label="SE with coupling")
    ax[1].set_xscale("log")
    ax[1].set_yscale("log")
    ax[1].set_xlabel("h")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(here.parent / "figs" / "ch09_sim.pdf", metadata={"CreationDate": None})
    print("ALL PASS" if ok else "FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
