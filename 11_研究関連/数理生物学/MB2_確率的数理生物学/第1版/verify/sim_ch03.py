"""MB2 第3章「分枝過程」の数値実験と図の生成。

合否の基準（実行前に固定。結果を見て変更しない）
  シード: np.random.SeedSequence(20261231).spawn(3) の3本。基準は3本それぞれに当てる。
  比べる量（シードごとに 22 項目、3シード合計 K=66 項目）。理論値は有限の n、有限の R の厳密値。
    (A) 臨界の過程、世代 n=50、R=200000 本。
        子の数ポアソン(1): P(Z_n>0)、E[exp(-Z_n/n)|Z_n>0]、E[exp(-3Z_n/n)|Z_n>0]   （3項目）
        子の数幾何 G(s)=1/(2-s): 同じ3項目と、P(Z_n/n>1|Z_n>0)                    （4項目）
    (B) 負の二項分布の子の数 (R0=2, k=0.1,0.5,1,10) の絶滅確率。R=40000 本。
        個体数が 500 に達したら生き残りと数えて止める。                              （4項目）
    (C) ゆらぎ試験の模型: 培養の大きさの比 R=1000、変異の回数の平均 2、培養 100000 本。
        変異の時刻を抽出し、各クローンを分裂の待ち時間から1回ずつ育てる。
        P(V=n), n=0..10                                                             （11項目）
  合格: すべての項目で |推定値 - 理論値| <= z * SE。
        SE は、割合は sqrt(p(1-p)/標本数)（p は理論値）、ラプラス変換は標本標準偏差/sqrt(標本数)。
        z は両側確率 0.005/K の正規分位点。
  失敗条件（どれか1つでも起きたら不合格）:
    - k=0.1 と k=10 の絶滅確率の推定値の差が 10*SE 以下（k に依存しないという誤った主張を退けられない）。
    - (C) の P(V=1) の推定値と、p0 を合わせたポアソン分布の値 m*exp(-m) の差が 10*SE 以下。
  追加の基準（査読の指摘で後から厳しくした。上の合否の基準は変えていない）:
    どれかの項目で |推定値 - 理論値| > 3 * SE なら、原因を調べる（不合格とはしない。出力に INVESTIGATE と出る）。
    足した時点で保存していた表の実行では、差の最大は 2.32 * SE だった。
  打ち切りの影響: (B) で 500 に達した後に絶滅する確率は q_k^500 以下（k=0.1 で約 6e-26）。
  刻み: 時間の刻みは使わない（分布から直接抽出する）。打ち切りの上限を 100 に下げた (B) は合否外の参考。
"""
import math
import pathlib
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy
from scipy.stats import norm

FIGS = pathlib.Path(__file__).resolve().parent.parent / "figs"
SEED = 20261231
K = 66
ZC = float(norm.ppf(1 - 0.005 / K / 2))
NGEN, RA = 50, 200000
RB, CAP = 40000, 500
KS = (0.1, 0.5, 1.0, 10.0)
R0 = 2.0
RC, RATIO, MMUT = 100000, 1000.0, 2.0


def pgf_iter(G, s, n):
    for _ in range(n):
        s = G(s)
    return s


def exact_A(G):
    g0 = pgf_iter(G, 0.0, NGEN)
    pos = 1 - g0
    lap = [(pgf_iter(G, math.exp(-th / NGEN), NGEN) - g0) / pos for th in (1.0, 3.0)]
    return [pos] + lap


def q_nb(k):
    q = 0.0
    for _ in range(100000):
        new = (1 + R0 * (1 - q) / k) ** (-k)
        if abs(new - q) < 1e-15:
            break
        q = new
    return new


def pV_exact(nmax):
    w = 1 - 1 / RATIO
    a = [0.0] + [RATIO / (RATIO - 1) * (w**j / j - w**(j + 1) / (j + 1)) for j in range(1, nmax + 1)]
    p = [math.exp(-MMUT)]
    for n in range(1, nmax + 1):
        p.append(MMUT / n * sum(j * a[j] * p[n - j] for j in range(1, n + 1)))
    return p


def sim_crit(rng, kind):
    z = np.ones(RA, dtype=np.int64)
    for _ in range(NGEN):
        idx = np.nonzero(z)[0]
        if kind == "poisson":
            z[idx] = rng.poisson(z[idx])
        else:  # 幾何分布（平均1）の独立な和は負の二項分布
            z[idx] = rng.negative_binomial(z[idx], 0.5)
    return z[z > 0]


def sim_nb(rng, k, cap):
    z = np.ones(RB, dtype=np.int64)
    active = np.arange(RB)
    while active.size:
        x = z[active]
        new = rng.negative_binomial(k * x, k / (k + R0))
        z[active] = new
        active = active[(new > 0) & (new < cap)]
    return float(np.mean(z == 0))


def sim_ld(rng):
    beta = 1.0
    tf = math.log(RATIO) / beta
    nmut = rng.poisson(MMUT, RC)
    owner = np.repeat(np.arange(RC), nmut)
    t = np.log1p(rng.random(owner.size) * (RATIO - 1)) / beta  # 密度 beta e^{beta t}/(R-1)
    remain = tf - t
    size = np.ones(owner.size, dtype=np.int64)
    active = np.arange(owner.size)
    while active.size:
        wait = rng.exponential(1.0, active.size) / (beta * size[active])
        ok = wait < remain[active]
        active = active[ok]
        remain[active] -= wait[ok]
        size[active] += 1
    V = np.zeros(RC, dtype=np.int64)
    np.add.at(V, owner, size)
    return V


def figure_paths(rng):
    n = 40
    dead, alive = [], []
    while len(dead) < 18 or len(alive) < 2:
        z, path = 1, [1]
        for _ in range(n):
            z = int(rng.poisson(z))
            path.append(z)
        if z == 0 and len(dead) < 18:
            dead.append(path)
        elif z > 0 and len(alive) < 2:
            alive.append(path)
    surv = []
    g = 0.0
    for i in range(n + 1):
        surv.append(1 / (1 - g))
        g = math.exp(g - 1)
    fig, ax = plt.subplots(figsize=(7.2, 3.3))
    x = np.arange(n + 1)
    for p in dead:
        ax.step(x, p, where="post", color="0.55", lw=0.8)
    for p, c in zip(alive, ("#1F4E79", "#B35C00")):
        ax.step(x, p, where="post", color=c, lw=1.5)
    ax.plot(x, np.ones(n + 1), "--", color="#2E6B30", lw=1.4, label=r"$E[Z_n]=1$")
    ax.plot(x, surv, "-.", color="#A12A2A", lw=1.4, label=r"$E[Z_n \mid Z_n>0]$")
    ax.set_xlabel("generation $n$")
    ax.set_ylabel("$Z_n$")
    ax.set_xlim(0, n)
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIGS / "ch03_paths.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def main():
    t0 = time.time()
    print("python", sys.version.split()[0], "numpy", np.__version__, "scipy", scipy.__version__)
    print(f"K={K} z={ZC:.4f}")
    GP = lambda s: math.exp(s - 1)
    GG = lambda s: 1 / (2 - s)
    exP, exG = exact_A(GP), exact_A(GG)
    exG.append((1 - 1 / (NGEN + 1)) ** NGEN)  # 条件つきで公比 1-1/(n+1) の幾何分布
    exB = [q_nb(k) for k in KS]
    exC = pV_exact(10)
    seqs = np.random.SeedSequence(SEED).spawn(3)
    figure_paths(np.random.default_rng(np.random.SeedSequence(SEED + 1)))
    ok = True
    ratios, rows = [], []
    for si, ss in enumerate(seqs):
        rng = np.random.default_rng(ss)
        items = []
        for name, ex, kind in (("Poi", exP, "poisson"), ("Geo", exG, "geom")):
            z = sim_crit(rng, kind)
            p = ex[0]
            items.append((f"{name} P(Z>0)", z.size / RA, p, math.sqrt(p * (1 - p) / RA)))
            for j, th in enumerate((1.0, 3.0)):
                v = np.exp(-th * z / NGEN)
                items.append((f"{name} Lap{th:g}", v.mean(), ex[1 + j], v.std(ddof=1) / math.sqrt(z.size)))
            if kind == "geom":
                p = ex[3]
                items.append((f"{name} tail", np.mean(z / NGEN > 1), p, math.sqrt(p * (1 - p) / z.size)))
        for k, p in zip(KS, exB):
            items.append((f"NB k={k:g}", sim_nb(rng, k, CAP), p, math.sqrt(p * (1 - p) / RB)))
        V = sim_ld(rng)
        for n in range(11):
            p = exC[n]
            items.append((f"LD V={n}", np.mean(V == n), p, math.sqrt(p * (1 - p) / RC)))
        assert len(items) * 3 == K
        for name, est, ex, se in items:
            r = abs(est - ex) / se
            ratios.append(r)
            if r > ZC:
                ok = False
            if r > 3:
                print(f"INVESTIGATE seed{si} {name}: |d|/se={r:.2f} > 3")
            print(f"seed{si} {name:12s} est={est:.5f} exact={ex:.5f} se={se:.5f} |d|/se={r:.2f}")
        d = {n: (e, x, s) for n, e, x, s in items}
        diff = d["NB k=0.1"][0] - d["NB k=10"][0]
        se_d = math.hypot(d["NB k=0.1"][2], d["NB k=10"][2])
        pois = MMUT * math.exp(-MMUT)
        dv = abs(d["LD V=1"][0] - pois) / d["LD V=1"][2]
        print(f"seed{si} fail-check: NB diff/SE={diff/se_d:.1f}, LD V=1 vs Poisson /SE={dv:.1f}")
        if not (diff / se_d > 10 and dv > 10):
            ok = False
        rows.append(d)
        if si == 0:
            print("reference cap=100:", [round(sim_nb(rng, k, 100), 5) for k in KS])
    print("finite-n vs limit: n*P Poi", NGEN * exP[0], "(limit 2)  Geo", NGEN * exG[0], "(limit 1)")
    # 本文の表（シード0の値と、3シードの |d|/se の最大）
    show = [(r"$50\,\Prob(Z_{50}>0)$（ポアソン）", "Poi P(Z>0)", NGEN),
            (r"$50\,\Prob(Z_{50}>0)$（幾何）", "Geo P(Z>0)", NGEN),
            (r"$\E[e^{-Z_{50}/50}\mid Z_{50}>0]$（ポアソン）", "Poi Lap1", 1),
            (r"$\Prob(Z_{50}>50\mid Z_{50}>0)$（幾何）", "Geo tail", 1),
            (r"絶滅確率（$k=0.1$）", "NB k=0.1", 1), (r"絶滅確率（$k=0.5$）", "NB k=0.5", 1),
            (r"絶滅確率（$k=1$）", "NB k=1", 1), (r"絶滅確率（$k=10$）", "NB k=10", 1),
            (r"$\Prob(V=0)$", "LD V=0", 1), (r"$\Prob(V=1)$", "LD V=1", 1), (r"$\Prob(V=10)$", "LD V=10", 1)]
    lines = [r"\begin{center}\begin{minipage}{\linewidth}\centering\small",
             r"\captionof{table}{理論値とシミュレーション（推定値と標準誤差はシード$0$）}\label{tab:03-sim}",
             r"\begin{tabular}{lrrr}", r"\toprule", r"量 & 理論値 & 推定値 & 標準誤差 \\", r"\midrule"]
    for label, key, mul in show:
        est = rows[0][key][0]
        lines.append(f"{label} & ${mul*rows[0][key][1]:.4f}$ & ${mul*est:.4f}$ & ${mul*rows[0][key][2]:.4f}$ \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{minipage}\end{center}", ""]
    verdict = "合格" if ok else "不合格"
    lines.append(
        f"全$66$項目の差は標準誤差の最大${max(ratios):.2f}$倍（基準は$z={ZC:.2f}$）で、失敗条件も起きず、基準に{verdict}した。"
        if ok else
        f"差の最大は標準誤差の${max(ratios):.2f}$倍（基準は$z={ZC:.2f}$）で、事前に決めた基準には合わなかった。")
    lines.append(
        f"極限の値との差は別に残る。有限の$n=50$では$n\\Prob(Z_n>0)$がポアソンで${NGEN*exP[0]:.3f}$（極限$2$）、幾何で${NGEN*exG[0]:.3f}$（極限$1$）である。")
    (FIGS / "ch03_simtable.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("VERDICT", verdict, f"max={max(ratios):.2f}", f"time={time.time()-t0:.1f}s")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
