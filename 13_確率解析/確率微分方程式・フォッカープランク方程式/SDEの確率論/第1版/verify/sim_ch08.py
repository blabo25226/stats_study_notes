"""第8章の数値実験。

以下の条件と合格の基準は、実行の前に書いて固定した。

実験A（図。合否の対象にしない）
    (i)  OU過程 dX = -X dt + dW（厳密な離散化、刻み 0.05）。
    (ii) dX = (X - X^3) dt + (1 - X^2) dW を Z = artanh X に変換した dZ = 2 tanh Z dt + dW（刻み 0.01）。
    どちらも X_0 = 0。1本の道の時間平均と、多数の道の各時刻の平均を描く。

実験B（合否の対象）
    二重井戸 dX = (X - X^3) dt + 0.5 dW、X_0 = 1。オイラー法、刻み h = 0.01 と h/2（同じブラウン運動の道）。
    道の数 M = 4000、T = 1000。乱数の種 20261226（SeedSequence.spawn で 8 分割、並列）。
    A_T = (1/T)∫ 1{X_t > 0} dt、B_T = (1/T)∫ X_t dt。
    基準1：T = 10 で A_T > 0.9 の道の割合が 0.5 以上。
    基準2：T = 1000 で T*Var(B_T) / sigma_f^2 が [0.85, 1.15]。sigma_f^2 は1次元の公式の数値積分。
    基準3：時刻 1000 で X > 0 の道の割合が 0.5 の周り 4 標準誤差（4*0.5/sqrt(M)）以内。
    基準4：離散化の誤差。|T Var(B_T)[h] - T Var(B_T)[h/2]| <= 0.05 * sigma_f^2。

後から足した出力（基準は変えていない）：表の各欄の95%信頼区間の半幅。
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

SEED = 20261226
SIGMA = 0.5
H = 0.01
T_END = 1000.0
M_TOTAL = 4000
CHUNKS = 8
CHECK_TIMES = (10.0, 100.0, 1000.0)
FIGS = Path(__file__).resolve().parent.parent / "figs"


def sigma_f2():
    x = np.linspace(-6.0, 6.0, 240001)
    dx = x[1] - x[0]
    logp = (2.0 / SIGMA**2) * (x**2 / 2 - x**4 / 4)
    p = np.exp(logp - logp.max())
    p /= p.sum() * dx
    # G(x) = ∫_x^∞ y p(y) dy
    f = x * p
    g = np.concatenate([np.cumsum((0.5 * (f[1:] + f[:-1]) * dx)[::-1])[::-1], [0.0]])
    # x<0 では G が大きな正負の項の差になり桁落ちする。p は偶関数で G も偶関数なので、x>=0 の2倍にする
    mask = (x >= -dx / 2) & (x <= 3.0)
    w = np.where(np.abs(x[mask]) < dx / 2, 0.5, 1.0)
    return 2 * 4.0 / SIGMA**2 * np.sum(w * g[mask] ** 2 / p[mask]) * dx


def run_chunk(args):
    seed_seq, m = args
    rng = np.random.default_rng(seed_seq)
    hf = H / 2
    n = int(round(T_END / H))
    marks = {int(round(t / H)): t for t in CHECK_TIMES}
    xc = np.ones(m)
    xf = np.ones(m)
    ic = np.zeros(m)  # ∫ 1{X>0}
    jc = np.zeros(m)  # ∫ X
    jf = np.zeros(m)
    out = {}
    sq = np.sqrt(hf)
    for k in range(1, n + 1):
        z = rng.standard_normal((2, m))
        ic += H * (xc > 0)
        jc += H * xc
        jf += hf * xf
        xf = xf + hf * (xf - xf * xf * xf) + SIGMA * sq * z[0]
        jf += hf * xf
        xf = xf + hf * (xf - xf * xf * xf) + SIGMA * sq * z[1]
        xc = xc + H * (xc - xc * xc * xc) + SIGMA * sq * (z[0] + z[1])
        if k in marks:
            t = marks[k]
            out[t] = (ic / t, jc / t, jf / t, xc > 0)
    return out


def figure():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ss = np.random.SeedSequence(SEED + 1).spawn(2)
    FIGS.mkdir(exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.6), sharex="col")
    m, t_end = 2000, 50.0
    for col, kind in enumerate(("ou", "well")):
        rng = np.random.default_rng(ss[col])
        h = 0.05 if kind == "ou" else 0.01
        n = int(round(t_end / h))
        t = h * np.arange(1, n + 1)
        z = np.zeros(m)
        ens = np.empty(n)
        path = np.empty(n)
        for k in range(n):
            xi = rng.standard_normal(m)
            if kind == "ou":
                z = z * np.exp(-h) + np.sqrt((1 - np.exp(-2 * h)) / 2) * xi
                x = z
            else:
                z = z + h * 2 * np.tanh(z) + np.sqrt(h) * xi
                x = np.tanh(z)
            ens[k] = x.mean()
            path[k] = x[0]
        run = np.cumsum(path) / np.arange(1, n + 1)
        axes[0, col].plot(t, path, lw=0.6, color="0.35")
        axes[0, col].set_ylabel("one path X_t")
        axes[1, col].plot(t, run, lw=1.4, color="C0", label="time average (one path)")
        axes[1, col].plot(t, ens, lw=1.0, color="C3", ls="--", label="ensemble average")
        axes[1, col].set_ylim(-1.05, 1.05)
        axes[1, col].set_xlabel("t")
        axes[0, col].set_title("(a) OU process" if kind == "ou" else "(b) noise vanishing at +1 and -1")
    axes[1, 0].legend(fontsize=7, loc="upper right")
    fig.tight_layout()
    fig.savefig(FIGS / "ch08_averages.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def main():
    figure()
    s2 = sigma_f2()
    seeds = np.random.SeedSequence(SEED).spawn(CHUNKS)
    jobs = [(s, M_TOTAL // CHUNKS) for s in seeds]
    with ProcessPoolExecutor(max_workers=min(CHUNKS, os.cpu_count() or 1)) as ex:
        res = list(ex.map(run_chunk, jobs))
    data = {t: [np.concatenate([r[t][i] for r in res]) for i in range(4)] for t in CHECK_TIMES}
    print(f"sigma_f^2 = {s2:.3f}")
    rows = []
    for t in CHECK_TIMES:
        a, b, bf, pos = data[t]
        row = (t, np.mean(a > 0.9), np.mean((a > 0.4) & (a < 0.6)), t * b.var(ddof=1),
               t * bf.var(ddof=1), pos.mean())
        rows.append(row)
        print("T={:6.0f}  P(A>0.9)={:.3f}  P(0.4<A<0.6)={:.3f}  TVar_h={:.2f}  TVar_h2={:.2f}  P(X_T>0)={:.3f}".format(*row))
    r10, r1000 = rows[0], rows[-1]
    se_var = r1000[3] * np.sqrt(2.0 / (M_TOTAL - 1))
    crit = {
        "1": r10[1] >= 0.5,
        "2": 0.85 <= r1000[3] / s2 <= 1.15,
        "3": abs(r1000[5] - 0.5) <= 4 * 0.5 / np.sqrt(M_TOTAL),
        "4": abs(r1000[3] - r1000[4]) <= 0.05 * s2,
    }
    print(f"ratio={r1000[3]/s2:.3f}  SE(TVar)={se_var:.2f}  |diff|={abs(r1000[3]-r1000[4]):.3f}")
    print(crit)
    # 95%信頼区間（合否の基準には使わず、表に併記する）
    def prop_cell(p):
        if p == 0.0:  # 正規近似の幅が 0 になるので、片側の上限 3/M を書く
            return "$0$（$<{:.4f}$）".format(3.0 / M_TOTAL)
        return "${:.3f}\\pm{:.3f}$".format(p, 1.96 * np.sqrt(p * (1 - p) / M_TOTAL))

    def var_cell(t, b):
        c = b - b.mean()
        v = b.var(ddof=1)
        half = 1.96 * t * np.sqrt((np.mean(c**4) - v**2) / M_TOTAL)
        return "${:.1f}\\pm{:.2g}$".format(t * v, half), half

    with open(FIGS / "ch08_table.tex", "w", encoding="utf-8") as fp:
        fp.write("\\begin{tabular}{rrrrrr}\n\\toprule\n")
        fp.write("$T$ & $A_T>0.9$の割合 & $0.4<A_T<0.6$の割合 & $T\\,\\Var B_T$（$h$） & $T\\,\\Var B_T$（$h/2$） & $X_T>0$の割合 \\\\\n\\midrule\n")
        for row in rows:
            t = row[0]
            _, b, bf, _ = data[t]
            (vh, half), (vf, _) = var_cell(t, b), var_cell(t, bf)
            print("T={:6.0f}  CI half width of TVar_h = {:.3f}".format(t, half))
            fp.write("{:.0f} & {} & {} & {} & {} & {} \\\\\n".format(
                t, prop_cell(row[1]), prop_cell(row[2]), vh, vf, prop_cell(row[5])))
        fp.write("\\bottomrule\n\\end{tabular}\n")
    if not all(crit.values()):
        sys.exit(1)


if __name__ == "__main__":
    main()
