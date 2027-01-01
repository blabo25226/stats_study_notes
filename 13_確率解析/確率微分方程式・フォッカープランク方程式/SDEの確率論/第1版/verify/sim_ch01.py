"""第1章の数値実験：同じ W に対する刻み h と h/4 のオイラー解の差。

目的    : 田中の方程式 dX = sg(X) dW では、刻みを細かくしても同じ W のオイラー解が
          近づかないことを観察する。比較として dX = (2+sin X) dW（係数はリプシッツ）。
          これは強解の非存在の証明ではない（有限の刻みでは常に X は W の関数）。
推定量  : D(h) = E (X^h_1 - X^{h/4}_1)^2、h = 2^-4, 2^-6, 2^-8, 2^-10
条件    : M = 20000 経路（2000 経路 × 10 組）、シード 2026、SeedSequence.spawn、X_0 = 0
誤差    : 離散化の誤差は h を変えて調べる。統計誤差は標準誤差（95% 区間は 1.96 SE）
合否（実行の前に固定）:
  (1) 田中：4つの h すべてで D(h) >= 0.5、かつ log D の log h への傾きが 0 ± 0.15
  (2) 比較：log D の log h への傾きが 1 ± 0.15（強収束の次数 1/2）
  (3) 田中の X^h_1 は N(0,1) に従う：4つの h と h/4 の E(X_1)^2 が 1 から 3.2 SE 以内、SE <= 0.02
  (4) 同じ B を X とし、X から作る W+ と -X から作る W- の E max|W- - W+|^2 が、
      4つの h すべてで理論値 4h から 3.2 SE 以内（乱数は上と同じ増分を使い、追加で引かない）
乱数を作る順序と判定は、結果を見てから変えない。
"""
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

SEED = 2026
BATCH, NBATCH = 2000, 10
NF = 2 ** 12                      # 最も細かい分割
LEVELS = [4, 6, 8, 10]            # h = 2^-k
FIGS = pathlib.Path(__file__).resolve().parent.parent / "figs"


def sg(x):
    return np.where(x >= 0.0, 1.0, -1.0)


def euler(coef, dw):
    x = np.zeros(dw.shape[0])
    for k in range(dw.shape[1]):
        x = x + coef(x) * dw[:, k]
    return x


def control(x):
    return 2.0 + np.sin(x)


def run_batch(ss):
    rng = np.random.default_rng(ss)
    fine = rng.standard_normal((BATCH, NF)) * np.sqrt(1.0 / NF)
    out = {}
    for name, coef in (("tanaka", sg), ("lip", control)):
        sols = {}
        for k in range(4, 13, 2):
            n = 2 ** k
            sols[k] = euler(coef, fine.reshape(BATCH, n, NF // n).sum(axis=2))
        out[name] = sols
    mirror = {}
    for k in LEVELS:
        n = 2 ** k
        dx = fine.reshape(BATCH, n, NF // n).sum(axis=2)
        x = np.concatenate([np.zeros((BATCH, 1)), np.cumsum(dx, axis=1)[:, :-1]], axis=1)
        diff = np.cumsum(sg(-x) * (-dx), axis=1) - np.cumsum(sg(x) * dx, axis=1)
        mirror[k] = np.max(diff ** 2, axis=1)
    out["mirror"] = mirror
    return out


def main():
    print("python", sys.version.split()[0], "numpy", np.__version__)
    seeds = np.random.SeedSequence(SEED).spawn(NBATCH)
    with ProcessPoolExecutor(max_workers=5) as ex:
        res = list(ex.map(run_batch, seeds))
    sol = {name: {k: np.concatenate([r[name][k] for r in res]) for k in range(4, 13, 2)}
           for name in ("tanaka", "lip")}
    M = BATCH * NBATCH
    hs = np.array([2.0 ** -k for k in LEVELS])
    D, SE = {}, {}
    for name in sol:
        d2 = [(sol[name][k] - sol[name][k + 2]) ** 2 for k in LEVELS]
        D[name] = np.array([v.mean() for v in d2])
        SE[name] = np.array([v.std(ddof=1) / np.sqrt(M) for v in d2])
        slope = np.polyfit(np.log(hs), np.log(D[name]), 1)[0]
        D[name + "_slope"] = slope
        print(name, "D=", np.round(D[name], 5), "SE=", np.round(SE[name], 5), "slope=%.3f" % slope)
    ok = bool(np.all(D["tanaka"] >= 0.5) and abs(D["tanaka_slope"]) <= 0.15)
    print("criterion (1):", ok)
    ok2 = bool(abs(D["lip_slope"] - 1.0) <= 0.15)
    print("criterion (2):", ok2)
    ok3 = True
    for k in range(4, 13, 2):
        v = sol["tanaka"][k] ** 2
        m, se = v.mean(), v.std(ddof=1) / np.sqrt(M)
        print("  k=%d E X^2=%.4f SE=%.4f z=%.2f" % (k, m, se, (m - 1) / se))
        ok3 &= bool(abs(m - 1) <= 3.2 * se and se <= 0.02)
    print("criterion (3):", ok3)
    ok4 = True
    lines = [r"\begin{tabular}{ccc}", r"\toprule",
             r"$h$ & $\E\max_n\abs{W^-_n-W^+_n}^2$の推定値 & 理論値$4h$\\", r"\midrule"]
    for k in LEVELS:
        v = np.concatenate([r["mirror"][k] for r in res])
        m, se, h = v.mean(), v.std(ddof=1) / np.sqrt(M), 2.0 ** -k
        print("  mirror k=%d mean=%.6f SE=%.6f 4h=%.6f z=%.2f" % (k, m, se, 4 * h, (m - 4 * h) / se))
        ok4 &= bool(abs(m - 4 * h) <= 3.2 * se)
        lines.append(r"$2^{-%d}$ & $%.5f\pm%.5f$ & $%.5f$\\" % (k, m, 1.96 * se, 4 * h))
    lines += [r"\bottomrule", r"\end{tabular}"]
    print("criterion (4):", ok4)
    FIGS.mkdir(exist_ok=True)
    (FIGS / "ch01_mirror.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    make_outputs(hs, D, SE, seeds[0])
    if not (ok and ok2 and ok3 and ok4):
        sys.exit(1)


def make_outputs(hs, D, SE, ss):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FIGS.mkdir(exist_ok=True)
    lines = [r"\begin{tabular}{ccc}", r"\toprule",
             r"$h$ & 田中の方程式の$D(h)$ & $\dd X=(2+\sin X)\,\dd W$の$D(h)$\\", r"\midrule"]
    for i, k in enumerate(LEVELS):
        lines.append(r"$2^{-%d}$ & $%.3f\pm%.3f$ & $%.5f\pm%.5f$\\"
                     % (k, D["tanaka"][i], 1.96 * SE["tanaka"][i], D["lip"][i], 1.96 * SE["lip"][i]))
    lines += [r"\midrule",
              r"両対数の傾き & $%.3f$ & $%.3f$\\" % (D["tanaka_slope"], D["lip_slope"]),
              r"\bottomrule", r"\end{tabular}"]
    (FIGS / "ch01_table.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    # 図：1本の W（第1組の最初の経路）と、D(h)
    rng = np.random.default_rng(ss)
    fine = rng.standard_normal((BATCH, NF))[0] * np.sqrt(1.0 / NF)
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    for k, style, col in ((6, "-", "tab:blue"), (12, "-", "tab:red")):
        n = 2 ** k
        dw = fine.reshape(n, NF // n).sum(axis=1)
        x = [0.0]
        for v in dw:
            x.append(x[-1] + (1.0 if x[-1] >= 0 else -1.0) * v)
        ax[0].plot(np.linspace(0, 1, n + 1), x, style, color=col, lw=0.8, label=r"$h=2^{-%d}$" % k)
    ax[0].set_xlabel("t")
    ax[0].set_ylabel(r"$X^h_t$")
    ax[0].legend(frameon=False)
    ax[1].errorbar(hs, D["tanaka"], 1.96 * SE["tanaka"], marker="o", color="tab:red", label="Tanaka")
    ax[1].errorbar(hs, D["lip"], 1.96 * SE["lip"], marker="s", color="tab:blue", label="Lipschitz")
    ax[1].set_xscale("log", base=2)
    ax[1].set_yscale("log")
    ax[1].set_xlabel("h")
    ax[1].set_ylabel("D(h)")
    ax[1].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIGS / "ch01_sim.pdf")


if __name__ == "__main__":
    main()
