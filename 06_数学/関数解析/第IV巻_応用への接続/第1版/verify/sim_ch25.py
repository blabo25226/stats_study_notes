"""第25章の数値実験: 周期ポテンシャルの有効拡散係数。

(結果を見る前に固定した設定と基準)
モデル: dX = -U'(X) dt + sqrt(2) dW、U = cos x (beta = D = 1)。
理論値: D_eff = 1/I_0(1)^2 (cref thm:25-cell)。
離散化: オイラー・丸山。刻み dt = 0.02 と 0.01 の2通り(独立な乱数の流れ)。
初期値: 全粒子を谷底 x = pi。粒子数 N = 20000。
推定量: D_hat = (V(100) - V(20)) / (2*80)、V(t) は t での標本分散。
標準誤差: 粒子ごとの寄与 ((x_i(100)-m)^2 - (x_i(20)-m')^2)/160 の標準偏差 / sqrt(N)。
乱数: SeedSequence(2507).spawn(4)。0, 1 が本試験、2, 3 が失敗条件の対照。
合否(各 dt): (1) |D_hat - D_eff| <= 3.02*SE (両側 0.0025、比較2個)、
             (2) SE <= 0.02*D_eff。両方を満たせば合格。
合格しなくても、シードや基準は変えない。
失敗条件の記録(合否なし): 短時間 t = 2 の V(t)/(2t)、山の上 x = 0 から出した場合の V(t)/(2t)。
"""
import platform
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
import numpy as np
from scipy.special import i0

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

N, T, T1 = 20000, 100.0, 20.0
CHECK_TIMES = [0.5, 1, 2, 5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
FIGS = Path(__file__).resolve().parent.parent / "figs"


def run(job):
    seq, dt, x0 = job
    rng = np.random.default_rng(seq)
    x = np.full(N, x0)
    sq = np.sqrt(2 * dt)
    marks = {int(round(t / dt)): t for t in CHECK_TIMES}
    out = {}
    z = np.empty(N)
    for k in range(1, int(round(T / dt)) + 1):
        rng.standard_normal(out=z)
        x += np.sin(x) * dt + sq * z
        if k in marks:
            out[marks[k]] = x.copy()
    return out


def estimate(snap):
    a, b = snap[T], snap[T1]
    d = ((a - a.mean()) ** 2 - (b - b.mean()) ** 2) / (2 * (T - T1))
    return d.mean() * N / (N - 1), d.std(ddof=1) / np.sqrt(N)


def main():
    print("python", platform.python_version(), "numpy", np.__version__)
    th = 1 / i0(1.0) ** 2
    seeds = np.random.SeedSequence(2507).spawn(4)
    jobs = [(seeds[0], 0.02, np.pi), (seeds[1], 0.01, np.pi),
            (seeds[2], 0.01, 0.0), (seeds[3], 0.02, 0.0)]
    with ProcessPoolExecutor(max_workers=4) as ex:
        res = list(ex.map(run, jobs))
    ok = True
    rows = []
    for (_, dt, _), snap in zip(jobs[:2], res[:2]):
        d, se = estimate(snap)
        good = abs(d - th) <= 3.02 * se and se <= 0.02 * th
        ok &= bool(good)
        print(f"dt={dt}: D={d:.4f} SE={se:.4f} th={th:.4f} z={(d-th)/se:.2f} "
              f"res={se/th:.4f} pass={good}")
        rows.append((dt, d, se, (d - th) / se, good))
    for label, snap in (("pi", res[1]), ("0", res[2])):
        for t in (2, 100):
            print(f"x0={label} V({t})/(2t) = {np.var(snap[t], ddof=1)/(2*t):.4f}")
    FIGS.mkdir(exist_ok=True)
    lines = [r"\begin{tabular}{@{}ccccc@{}}", r"\toprule",
             r"刻み & $\hat D$ & SE & $(\hat D-D_{\mathrm{eff}})/\mathrm{SE}$ & 判定 \\", r"\midrule"]
    for dt, d, se, z, good in rows:
        lines.append(f"${dt}$ & ${d:.4f}$ & ${se:.4f}$ & ${z:.2f}$ & {'合格' if good else '不合格'} \\\\")
    lines.append(r"\midrule")
    v0 = np.var(res[2][100], ddof=1) / 200
    v0s = np.var(res[2][2], ddof=1) / 4
    vp = np.var(res[1][100], ddof=1) / 200
    vps = np.var(res[1][2], ddof=1) / 4
    lines.append(r"\multicolumn{5}{@{}l@{}}{理論値 $D_{\mathrm{eff}}=" + f"{th:.4f}" + r"$。対照（$V(t)/(2t)$、刻み $0.01$）：}\\")
    lines.append(r"\multicolumn{5}{@{}l@{}}{谷 $x_0=\pio$：$t=2$ で $" + f"{vps:.3f}" + r"$、$t=100$ で $" + f"{vp:.3f}" + r"$。}\\")
    lines.append(r"\multicolumn{5}{@{}l@{}}{山 $x_0=0$：$t=2$ で $" + f"{v0s:.3f}" + r"$、$t=100$ で $" + f"{v0:.3f}" + r"$。}\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (FIGS / "ch25_table.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    plt.rcParams.update({"font.size": 9})
    fig, ax = plt.subplots(figsize=(6, 3.0))
    for snap, lab, st in ((res[1], r"$x_0=\pi_\circ$", "o-"), (res[2], r"$x_0=0$", "s--")):
        ax.plot(CHECK_TIMES, [np.var(snap[t], ddof=1) / (2 * t) for t in CHECK_TIMES], st, ms=3, label=lab)
    ax.axhline(th, color="k", ls=":", label=r"$D_{\rm eff}$")
    ax.set_xscale("log")
    ax.set_xlabel("t")
    ax.set_ylabel("V(t)/(2t)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGS / "ch25_msd.pdf")
    print("ALL PASS" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
