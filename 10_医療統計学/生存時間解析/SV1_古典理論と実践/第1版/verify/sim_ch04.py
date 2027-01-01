"""SV1 第4章：生存確率の3種の信頼区間（plain・log・log-log）の被覆確率（乱数を使う実験）。

設定（結果を見る前に固定した）
  生存時間 T：(E) 率1の指数分布、(W) 形状2・尺度1のワイブル分布 S(t)=exp(-t^2)。
  打ち切り C：T と独立な指数分布。率は P(T>C) がちょうど 20%、50% になるように数値計算で決める。
  個体数 n ∈ {30, 50, 100}、確認用に n=1000。真の生存確率 S(t0) ∈ {0.9, 0.5, 0.1}。名目95%（z=1.959964）。
  反復数 R=20000。シード 20261225。条件ごとに SeedSequence.spawn で独立な乱数列を使う。
  反復数から、被覆確率の標準誤差（MCSE）は 0.95 の近くで約 0.0015。

「計算できない」標本の扱い（結果を見る前に固定した）
  時点 t0 の直前に観察中の人がいない（Y(t0)=0）、または推定値が 0 か 1 の標本では、区間を計算しない。
  被覆確率は、計算できた標本の中での割合とし、計算できた割合を別に報告する。

合否の基準（結果を見る前に固定した）
  (i)  n=1000、S(t0)=0.5 の4条件（分布2×打ち切り2）で、3種の被覆確率がすべて 0.94〜0.96 に入る。
  (ii) 打ち切りなし・n=30・S∈{0.9,0.5,0.1} の別の実験で、3種×3時点の9個の被覆確率が、二項分布から
       正確に計算した値と z*SE 以内で合う（z は両側確率 0.005/9 に対応する値）。プログラムの検査である。
  どちらかが破れたら非0で終わる。
予想（合否には使わない）：n=30 では、S=0.9 と S=0.1 で plain の被覆確率が 0.95 を下回る。

出力：標準出力の表、図 ../figs/ch04_coverage.pdf、数値 sim_ch04_result.json（本文の表と照合するのに使う）。
使い方: python sim_ch04.py
"""
import json
import pathlib
import platform
import sys
from concurrent.futures import ProcessPoolExecutor
from math import exp, log, sqrt

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.stats import binom, norm

SEED, R, Z = 20261225, 20000, norm.ppf(0.975)
NS, SURV, CENS = (30, 50, 100, 1000), (0.9, 0.5, 0.1), (0.2, 0.5)
METHODS = ("plain", "log", "log-log")
HERE = pathlib.Path(__file__).resolve().parent
FIG = HERE.parent / "figs" / "ch04_coverage.pdf"


def rate_for(dist, p):
    """P(T>C)=p となる C の率。P(T>C)=∫ρe^{-ρc}S(c)dc"""
    if dist == "E":
        return p / (1 - p)
    f = lambda r: quad(lambda c: r * exp(-r * c - c * c), 0, np.inf)[0] - p
    return brentq(f, 1e-6, 50)


def intervals(s, sig):
    """推定値 s と σ^（log S^ の標準誤差）から3種の区間（下限, 上限）を返す"""
    ls = np.log(s)
    return ((s - Z * s * sig, s + Z * s * sig),
            (s * np.exp(-Z * sig), s * np.exp(Z * sig)),
            (np.exp(ls * np.exp(-Z * sig / ls)), np.exp(ls * np.exp(Z * sig / ls))))


def km(x, d, t0s):
    """各行を1標本とみて、時点 t0 ごとの (S^, σ^2, Y(t0)) を返す（同時刻は確率0）"""
    order = np.argsort(x, axis=1)
    x, d = np.take_along_axis(x, order, 1), np.take_along_axis(d, order, 1)
    n = x.shape[1]
    risk = (n - np.arange(n)).astype(float)
    with np.errstate(divide="ignore"):
        lf = np.where(risk > 1, np.log1p(-1 / risk), -np.inf)
        gw = np.where(risk > 1, 1 / (risk * np.maximum(risk - 1, 1)), np.inf)
    out = []
    for t0 in t0s:
        use = d & (x <= t0)
        out.append((np.exp(np.where(use, lf, 0).sum(1)), np.where(use, gw, 0).sum(1), (x >= t0).sum(1)))
    return out


def run(job):
    dist, p, n, ss, reps = job
    rng = np.random.default_rng(ss)
    q = np.array([-log(s) for s in SURV])
    t0s = q if dist == "E" else np.sqrt(q)
    rho = rate_for(dist, p) if p > 0 else None
    chunk = max(1, min(reps, 2_000_000 // n))
    cover, valid = np.zeros((3, 3)), np.zeros(3)
    done = 0
    while done < reps:
        m = min(chunk, reps - done)
        t = rng.exponential(size=(m, n))
        if dist == "W":
            t = np.sqrt(t)
        c = rng.exponential(1 / rho, size=(m, n)) if rho else np.full((m, n), np.inf)
        for k, (s, v, y) in enumerate(km(np.minimum(t, c), t <= c, t0s)):
            ok = (y > 0) & (s > 1e-12) & (s < 1 - 1e-12)
            valid[k] += ok.sum()
            for j, (lo, hi) in enumerate(intervals(s[ok], np.sqrt(v[ok]))):
                cover[k, j] += ((lo <= SURV[k]) & (SURV[k] <= hi)).sum()
        done += m
    return dist, p, n, (cover / valid[:, None]).tolist(), (valid / reps).tolist()


def exact(n, s0):
    """打ち切りなし：生存者数 ~ Bin(n, s0) から、被覆確率を正確に求める（推定値が0と1の標本を除く）"""
    k = np.arange(1, n)
    s, pr = k / n, binom.pmf(k, n, s0)
    sig = np.sqrt((1 / s - 1) / n)
    return [pr[(lo <= s0) & (s0 <= hi)].sum() / pr.sum() for lo, hi in intervals(s, sig)]


def main():
    print(f"Python {platform.python_version()} / NumPy {np.__version__} / シード {SEED} / 反復 {R}")
    for dist in "EW":
        print("打ち切りの率", dist, [round(rate_for(dist, p), 4) for p in CENS])
    conds = [(d, p, n) for d in "EW" for p in CENS for n in NS] + [("E", 0.0, 30)]
    jobs = [(*c, ss, R) for c, ss in zip(conds, np.random.SeedSequence(SEED).spawn(len(conds)))]
    with ProcessPoolExecutor() as ex:
        res = list(ex.map(run, jobs))
    failed = []
    print("分布 打切 n   S    計算可   " + "  ".join(f"{m:>7s}" for m in METHODS))
    for dist, p, n, cov, val in res[:-1]:
        for k, s0 in enumerate(SURV):
            print(f"{dist}   {p:.1f} {n:5d} {s0:.1f}  {val[k]:.4f}  " + "  ".join(f"{c:.4f}" for c in cov[k]))
            if n == 1000 and s0 == 0.5 and not all(0.94 <= c <= 0.96 for c in cov[k]):
                failed.append(f"(i) {dist} {p}")
    zk = norm.ppf(1 - 0.005 / 9 / 2)
    print(f"打ち切りなし n=30（正確な値との照合、z={zk:.2f}）")
    _, _, n, cov, val = res[-1]
    for k, s0 in enumerate(SURV):
        ex_ = exact(n, s0)
        zs = [(c - e) / sqrt(e * (1 - e) / (val[k] * R)) for c, e in zip(cov[k], ex_)]
        print(f"  S={s0}: 実験 " + " ".join(f"{c:.4f}" for c in cov[k]) + "  正確 " + " ".join(f"{e:.4f}" for e in ex_)
              + "  差/SE " + " ".join(f"{z:+.2f}" for z in zs))
        if max(map(abs, zs)) > zk:
            failed.append(f"(ii) S={s0}")
    (HERE / "sim_ch04_result.json").write_text(json.dumps(
        [{"dist": d, "cens": p, "n": n, "coverage": c, "valid": v} for d, p, n, c, v in res], indent=1), encoding="utf-8")
    draw(res[:-1])
    if failed:
        sys.exit("基準を満たさない：" + "、".join(failed))
    print("基準 (i)(ii) を満たした")


def draw(res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"mathtext.fontset": "cm", "font.family": "serif", "font.size": 8.5, "pdf.fonttype": 42})
    tab = {(d, p, n): c for d, p, n, c, _ in res}
    fig, axes = plt.subplots(2, 3, figsize=(6.3, 3.5), sharex=True, sharey=True)
    ns = NS[:3]
    style = (("#A12A2A", "o", "-"), ("#B35C00", "^", "--"), ("#1F4E79", "s", "-"))
    for r, p in enumerate(CENS):
        for k, s0 in enumerate(SURV):
            ax = axes[r, k]
            ax.axhline(0.95, color="0.55", lw=0.8, ls=":")
            for j, (col, mk, ls) in enumerate(style):
                ax.plot(range(3), [tab["E", p, n][k][j] for n in ns], color=col, marker=mk, ls=ls, ms=4, lw=1.3,
                        label=METHODS[j])
            ax.set_xticks(range(3), ns)
            ax.set_xlim(-0.25, 2.25)
            ax.set_title(rf"$S(t_0)={s0}$, censored {p:.0%}", fontsize=8.5)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
    for ax in axes[1]:
        ax.set_xlabel(r"$n$")
    for ax in axes[:, 0]:
        ax.set_ylabel("coverage")
    axes[0, 1].legend(frameon=False, loc="lower right", fontsize=8)
    fig.tight_layout(pad=0.4)
    FIG.parent.mkdir(exist_ok=True)
    fig.savefig(FIG, metadata={"CreationDate": None})


if __name__ == "__main__":
    main()
