"""MB2 第5章の数値実験。図 figs/ch05_dist.pdf を作る。

目的と比べる理論値
  E1 (乱数なし)：テレグラフモデルを n<=130 で打ち切った生成行列の定常分布と、定理の式 pi(n) を比べる。
     合否：各状態の差の最大が 1e-12 以下。
  E2：直接法（ギレスピー）で、独立な細胞 100,000 個を t=20（delta=1）まで追う。3組の母数で、
     平均、分散、P(N=0) を式の値と比べる（比較は9個）。
  E3：2段階モデル (k_m,delta_m,k_p,delta_p)=(2,1,10,0.2) を独立な細胞 20,000 個、t=60 まで追う。
     タンパク質の平均 100 とファノ因子 28/3 を比べる（比較は2個）。
合否の基準（実行前に固定）
  k=11 個の比較で、ずれが z*SE 以内（z は両側確率 0.005/11 に対応）かつ SE <= 0.02*|理論値|。
  平均の SE は s/sqrt(N)、分散の SE は sqrt((m4-s^4)/N)、割合は sqrt(p(1-p)/N)。
  ファノ因子の SE は、200 個のかたまりに分けた値の標準偏差/sqrt(200)。
  t=20、t=60 で打ち切る誤差は e^{-12} 程度で、統計誤差より小さい。時間の離散化はない。
  不合格なら非0で終了する。
失敗条件の例（合否に含めない）：打ち切り n<=20 では rho=30 の分布は式と合わない。
シード：20270505（SeedSequence で4本に分ける）。
"""
import concurrent.futures as cf
import math
import pathlib
import sys

import matplotlib
import numpy as np
import scipy
from scipy.special import gammaln, hyp1f1
from scipy.stats import nbinom, norm

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEED = 20270505
CELLS = 100_000
SETS = [(0.3, 0.3, 30.0), (0.7, 1.3, 15.0), (1.0, 20.0, 100.0)]
Z = norm.ppf(1 - 0.005 / 11 / 2)
FIGS = pathlib.Path(__file__).resolve().parents[1] / "figs"


def pmf(al, be, rho, n):
    c = al + be
    n = np.asarray(n, dtype=float)
    lg = n * math.log(rho) - gammaln(n + 1) + gammaln(al + n) - gammaln(al) - gammaln(c + n) + gammaln(c)
    return np.exp(lg - rho) * hyp1f1(c - al, c + n, rho)


def generator(al, be, rho, N):
    m = 2 * (N + 1)
    Q = np.zeros((m, m))
    for g in (0, 1):
        for n in range(N + 1):
            i = g * (N + 1) + n
            moves = [((1 - g, n), al if g == 0 else be), ((g, n + 1), rho * g if n < N else 0), ((g, n - 1), n)]
            for (gg, nn), r in moves:
                if r:
                    j = gg * (N + 1) + nn
                    Q[i, j] += r
                    Q[i, i] -= r
    A = Q.T.copy()
    A[-1] = 1
    b = np.zeros(m)
    b[-1] = 1
    p = np.linalg.solve(A, b)
    return p[: N + 1] + p[N + 1:]


def ssa(args):
    """細胞を同時に進める直接法。rates(state) -> (R, cells)、moves は R 個の変化。"""
    kind, par, cells, T, seed = args
    rng = np.random.default_rng(seed)
    x = np.zeros((2, cells), dtype=np.int64)
    if kind == "tele":
        al, be, rho = par
        x[0] = rng.random(cells) < al / (al + be)
        moves = np.array([[1, -1, 0, 0], [0, 0, 1, -1]])
    else:
        km, dm, kp, dp = par
        moves = np.array([[1, -1, 0, 0], [0, 0, 1, -1]])
    t = np.zeros(cells)
    out = np.zeros_like(x)
    idx = np.arange(cells)
    while idx.size:
        if kind == "tele":
            g, n = x
            a = np.stack([al * (1 - g), be * g, rho * g, n.astype(float)])
        else:
            m, n = x
            a = np.stack([np.full(m.shape, km), dm * m, kp * m, dp * n])
        cum = np.cumsum(a, axis=0)
        t = t + rng.standard_exponential(idx.size) / cum[-1]
        done = t > T
        out[:, idx[done]] = x[:, done]
        keep = ~done
        x, t, idx, cum = x[:, keep], t[keep], idx[keep], cum[:, keep]
        if idx.size:
            k = (rng.random(idx.size) * cum[-1] >= cum[:-1]).sum(axis=0)
            x = x + moves[:, k]
    return out[1]


def main():
    print("Python", sys.version.split()[0], "NumPy", np.__version__, "SciPy", scipy.__version__)
    bad = []
    for al, be, rho in SETS:
        N = 220 if rho > 50 else 130
        diff = np.max(np.abs(generator(al, be, rho, N) - pmf(al, be, rho, np.arange(N + 1))))
        print(f"E1 {al},{be},{rho}: max diff {diff:.2e}")
        if diff > 1e-12:
            bad.append("E1")
    short = np.max(np.abs(generator(0.3, 0.3, 30.0, 20) - pmf(0.3, 0.3, 30.0, np.arange(21))))
    print(f"E1 失敗例 n<=20: max diff {short:.3f}")

    seeds = np.random.SeedSequence(SEED).spawn(4)
    jobs = [("tele", s, CELLS, 20.0, sd) for s, sd in zip(SETS, seeds[:3])]
    jobs.append(("two", (2.0, 1.0, 10.0, 0.2), 20_000, 60.0, seeds[3]))
    with cf.ProcessPoolExecutor(4) as ex:
        res = list(ex.map(ssa, jobs))

    def judge(name, est, th, se):
        ok = abs(est - th) <= Z * se and se <= 0.02 * abs(th)
        print(f"{name}: est {est:.5g} theory {th:.5g} SE {se:.2g} ({(est - th) / se:+.2f} SE) {'OK' if ok else 'NG'}")
        if not ok:
            bad.append(name)

    for (al, be, rho), x in zip(SETS, res[:3]):
        c = al + be
        mean = rho * al / c
        var = mean * (1 + rho * be / (c * (c + 1)))
        p0 = float(pmf(al, be, rho, 0))
        m4 = np.mean((x - x.mean()) ** 4)
        tag = f"E2 ({al},{be},{rho})"
        judge(tag + " mean", x.mean(), mean, x.std(ddof=1) / math.sqrt(CELLS))
        judge(tag + " var", x.var(ddof=1), var, math.sqrt((m4 - x.var() ** 2) / CELLS))
        phat = np.mean(x == 0)
        judge(tag + " P0", phat, p0, math.sqrt(p0 * (1 - p0) / CELLS))
    y = res[3]
    judge("E3 mean", y.mean(), 100.0, y.std(ddof=1) / math.sqrt(y.size))
    blocks = y.reshape(200, -1)
    fb = blocks.var(axis=1, ddof=1) / blocks.mean(axis=1)
    judge("E3 fano", y.var(ddof=1) / y.mean(), 28 / 3, fb.std(ddof=1) / math.sqrt(200))

    fig, ax = plt.subplots(1, 3, figsize=(10, 3.0))
    for a, (al, be, rho), x in zip(ax, SETS, res[:3]):
        top = 46 if rho < 20 else (50 if rho < 50 else 30)
        n = np.arange(top)
        a.bar(n, np.bincount(x, minlength=top)[:top] / x.size, color="#b7cbe0", label="simulation")
        a.plot(n, pmf(al, be, rho, n), "o", ms=2.5, color="#a12a2a", label="formula")
        if be > 10:
            a.plot(n, nbinom.pmf(n, al, 1 / (1 + rho / be)), "-", lw=1, color="#2e6b30", label="neg. binomial")
        a.set_title(rf"$\alpha={al:g},\ \beta={be:g},\ \rho={rho:g}$", fontsize=10)
        a.set_xlabel("n")
        a.legend(frameon=False, fontsize=8)
    ax[0].set_ylabel("relative frequency", fontsize=9)
    ax[0].set_ylim(0, 0.08)
    ax[0].annotate(f"P(0)={float(pmf(0.3, 0.3, 30.0, 0)):.3f}", (2.0, 0.071), fontsize=8)
    fig.tight_layout()
    FIGS.mkdir(exist_ok=True)
    fig.savefig(FIGS / "ch05_dist.pdf")
    print(f"z={Z:.3f}; failed: {bad}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
