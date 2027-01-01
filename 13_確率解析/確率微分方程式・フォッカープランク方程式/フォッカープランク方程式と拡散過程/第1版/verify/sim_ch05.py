"""第5章の数値実験（オイラー・丸山法）。表 figs/ch05_sim_table.tex と図 figs/ch05_sim_hist.pdf を作る。

目的と理論値
  (1) 傾いた周期ポテンシャル b = F + sin x, a = 1, F = 0.5。初期値を定常密度 p から引き、
      平均の速度 E[X_T - X_0]/T を ℓJ（定理: 円周の定常分布と平均の速度）と比べる。T = 20。
  (2) b = -x, a = 1 + 4/(1+x^2)。標準正規から出し T = 20 の E X^2 と P(|X|<0.5) を、
      定常密度 (1+x^2)(5+x^2)^3 exp(-x^2) の数値積分と比べる。

実行前に固定した設定
  シード 20261225（SeedSequence.spawn で条件ごとに独立）、経路数 M = 40000、刻み h = 0.005。
  離散化の偏りを見るため h/2 でも走らせる（独立な乱数。合否には使わない）。
  合格: h = 0.005 の 3 量すべてで |推定 - 理論| <= 3 SE かつ SE <= 0.02 |理論|。
  失敗したら非0で終了する。

(2) のヒストグラム（h = 0.005 の X_T）の合格基準（追加。実行前に固定）
  |x| = 0.5, 1, 1.5 と 0 で区切った 8 区間の割合が |推定 - 理論| <= z SE（z は両側 0.005/8）かつ SE <= 0.05 理論。
  山のずれ: P(0.75<|X|<1.25) - P(|X|<0.5) の理論値が正で、推定値が 3 SE より大きい。
  表には 95% 信頼区間（推定 ± 1.96 SE）を載せる。
"""
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import scipy
from scipy import integrate, stats

HERE = pathlib.Path(__file__).resolve().parent
SEED, M, H, T = 20261225, 40000, 0.005, 20.0
F, BETA, ELL = 0.5, 4.0, 2 * np.pi


def wash_density():
    """[0, 2π] の格子上の定常密度と J。"""
    n = 4000
    x = np.linspace(0, 2 * ELL, 2 * n + 1)
    sp = np.exp(-2 * (F * x + (1 - np.cos(x))))  # a = 1: s' = exp(-∫2b)
    S = integrate.cumulative_simpson(sp, x=x, initial=0)
    q = (S[n:] - S[:n + 1]) / sp[:n + 1]
    Z = integrate.simpson(q, x=x[:n + 1])
    Lam = 4 * np.pi * F
    return x[:n + 1], q / Z, (1 - np.exp(-Lam)) / (2 * Z)


def bimodal_theory():
    f = lambda x: (1 + x * x) * (1 + BETA + x * x) ** (BETA - 1) * np.exp(-x * x)
    Z = 2 * integrate.quad(f, 0, np.inf)[0]
    m2 = 2 * integrate.quad(lambda x: x * x * f(x), 0, np.inf)[0] / Z
    pr = 2 * integrate.quad(f, 0, 0.5)[0] / Z
    return m2, pr


def run_wash(args):
    h, ss = args
    rng = np.random.default_rng(ss)
    x, p, _ = wash_density()
    cdf = integrate.cumulative_trapezoid(p, x, initial=0)
    X0 = np.interp(rng.random(M) * cdf[-1], cdf, x)
    X = X0.copy()
    for _ in range(int(round(T / h))):
        X += (F + np.sin(X)) * h + np.sqrt(h) * rng.standard_normal(M)
    v = (X - X0) / T
    return [(v.mean(), v.std(ddof=1) / np.sqrt(M))]


def run_bimodal(args):
    h, ss = args
    rng = np.random.default_rng(ss)
    X = rng.standard_normal(M)
    for _ in range(int(round(T / h))):
        X += -X * h + np.sqrt((1 + BETA / (1 + X * X)) * h) * rng.standard_normal(M)
    y = X * X
    z = (np.abs(X) < 0.5).astype(float)
    return [(y.mean(), y.std(ddof=1) / np.sqrt(M)), (z.mean(), z.std(ddof=1) / np.sqrt(M)), X]


EDGES = np.array([-np.inf, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, np.inf])


def density(x):
    return (1 + x * x) * (1 + BETA + x * x) ** (BETA - 1) * np.exp(-x * x)


def check_hist(X):
    Z = integrate.quad(density, -np.inf, np.inf)[0]
    prob = lambda a, b: integrate.quad(density, a, b)[0] / Z
    z = stats.norm.ppf(1 - 0.005 / (2 * (len(EDGES) - 1)))
    ok = True
    for a, b in zip(EDGES[:-1], EDGES[1:]):
        m = prob(a, b)
        e = np.mean((X >= a) & (X < b))
        se = np.sqrt(e * (1 - e) / M)
        passed = abs(e - m) <= z * se and se <= 0.05 * m
        ok &= bool(passed)
        print(f"bin [{a}, {b}) theory {m:.5f} est {e:.5f} ({se:.5f}) z={(e - m) / se:+.2f} (limit {z:.2f}) {'pass' if passed else 'FAIL'}")
    near = (np.abs(X) > 0.75) & (np.abs(X) < 1.25)
    mid = np.abs(X) < 0.5
    d = near.astype(float) - mid.astype(float)
    dm = 2 * prob(0.75, 1.25) - prob(-0.5, 0.5)
    de, ds = d.mean(), d.std(ddof=1) / np.sqrt(M)
    passed = dm > 0 and de > 3 * ds
    ok &= bool(passed)
    print(f"mode shift theory {dm:.5f} est {de:.5f} ({ds:.5f}) {'pass' if passed else 'FAIL'}")
    return ok


def hist_figure(X):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    matplotlib.rcParams.update({"pdf.fonttype": 42, "font.family": "Yu Gothic"})

    Z = integrate.quad(density, -np.inf, np.inf)[0]
    g = np.linspace(-3, 3, 301)
    fig, ax = plt.subplots(figsize=(6.5, 2.8))
    w = 0.1
    bins = np.linspace(-3, 3, 61)
    count = np.histogram(X, bins=bins)[0]
    ax.bar(bins[:-1], count / (len(X) * w), width=w, align="edge", color="0.8", label="数値実験の度数")
    ax.plot(g, density(g) / Z, "k-", label=r"$p_{\mathrm{ss}}$")
    for v in (-1, 1):
        ax.axvline(v, color="C3", ls=":")
    ax.set_xlabel("$x$")
    ax.set_ylabel("密度")
    ax.set_ylim(0, 0.42)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(HERE.parent / "figs" / "ch05_sim_hist.pdf", metadata={"CreationDate": None})


def main():
    print("python", sys.version.split()[0], "numpy", np.__version__, "scipy", scipy.__version__)
    ss = np.random.SeedSequence(SEED).spawn(4)
    with ProcessPoolExecutor(4) as ex:
        f1 = ex.submit(run_wash, (H, ss[0]))
        f2 = ex.submit(run_wash, (H / 2, ss[1]))
        f3 = ex.submit(run_bimodal, (H, ss[2]))
        f4 = ex.submit(run_bimodal, (H / 2, ss[3]))
        coarse = f1.result() + f3.result()
        fine = f2.result() + f4.result()
    X = coarse.pop()
    fine.pop()
    _, _, J = wash_density()
    theory = [ELL * J, *bimodal_theory()]
    names = [r"(1) 平均の速度", r"(2) $\E X^2$", r"(2) $P(\abs X<0.5)$"]
    ok = True
    rows = []
    for name, m, (e, se), (e2, se2) in zip(names, theory, coarse, fine):
        passed = abs(e - m) <= 3 * se and se <= 0.02 * abs(m)
        ok &= bool(passed)
        print(f"theory {m:.5f}  h: {e:.5f} ({se:.5f}) z={(e - m) / se:+.2f}  h/2: {e2:.5f} ({se2:.5f})  {'pass' if passed else 'FAIL'}")
        for label, est, err in (("$h$", e, se), ("$h/2$", e2, se2)):
            lo, hi = est - 1.96 * err, est + 1.96 * err
            print(f"  {label} 95% CI [{lo:.4f}, {hi:.4f}] contains theory: {lo <= m <= hi}")
            rows.append(f"{name if label == '$h$' else ''} & {label} & {m:.4f} & {est:.4f} & {err:.4f} & [{lo:.4f}, {hi:.4f}] & {(est - m) / err:+.1f} \\\\")
    ok &= check_hist(X)
    hist_figure(X)
    table = "\n".join([
        r"\small\begin{tabular}{llccccc}", r"\toprule",
        r"量 & 刻み & 理論値 $m$ & 推定値 $\hat m$ & $\SE$ & 95\%信頼区間 & $(\hat m-m)/\SE$ \\", r"\midrule",
        *rows, r"\bottomrule", r"\end{tabular}", ""])
    (HERE.parent / "figs" / "ch05_sim_table.tex").write_text(table, encoding="utf-8")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
