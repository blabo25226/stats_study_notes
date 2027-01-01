"""PR2 第8章：中心極限定理の数値実験と図 fig:08-sim。

目的：本文の次の主張を乱数で検査する（証明の代わりではない）。W_n = S_n / (sigma sqrt n) とする。
  (A) 歪んだ分布（率1の指数分布）。P(W_n<=x)（x=0,1）を、ガンマ分布の分布関数から求めた正確な値と比べる。
  (B) 離散分布（+1,-1 を確率1/2ずつ）。P(W_n<=0) を、二項分布から求めた正確な値と比べる。
  (C) 反例 cex:pairclt。対ごとに独立な列 eps_i eps_j（i<j<=m、n=m(m-1)/2）の P(S_n/sqrt n<=0) を、
      二項分布から求めた正確な値と比べる（m=40、n=780）。
  (D) 図だけ：指数分布の平均の 95% 近似信頼区間 Xbar +- 1.96 sigmahat/sqrt n が平均を含む割合。
      正確な値がないので、合否の判定に使わない。
  コルモゴロフ距離そのものは、乱数ではなく数値計算（dk_exp, dk_coin, dk_unif）で求める。check_ch08.py でも使う。

設定（結果を見る前に固定した）
  シード 20261228。独立な 40 系列（SeedSequence.spawn）に分け、並列に計算する。反復数は (A)-(D) とも 40万回。
  n=4,16,64,256（A,B）、n=10,40,160（D）。

合否の基準（結果を見る前に固定した）
  比較は (A) 8個、(B) 4個、(C) 1個の計13個。|推定値-正確な値| <= z SE、z は両側確率 0.005/13 の値。かつ SE<=0.001。
  失敗条件の確認：(A) の x=0、n=4 と (C) では、正規分布の値 1/2 との差が z SE を超えること
  （この反復数で、正規近似の誤差を見分けられること）。

出力：標準出力の表と、図 ../figs/ch08_clt.pdf。
使い方: python sim_ch08.py
"""
import pathlib
import platform
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import scipy
from scipy import optimize, special, stats

SEED, STREAMS, K, N = 20261228, 40, 13, 400_000
NS, NCOV, M = (4, 16, 64, 256), (10, 40, 160), 40
Z = stats.norm.isf(0.005 / K / 2)
FIG = pathlib.Path(__file__).resolve().parent.parent / "figs" / "ch08_clt.pdf"
Phi = special.ndtr


# ---- コルモゴロフ距離の数値計算 ----
def f_exp(n, x):
    """P(W_n<=x)、X は率1の指数分布"""
    return special.gammainc(n, np.maximum(n + np.asarray(x) * np.sqrt(n), 0.0))


def sup_abs(h, lo=-6.0, hi=6.0, m=24001):
    x = np.linspace(lo, hi, m)
    i = int(np.argmax(np.abs(h(x))))
    a, b = x[max(i - 1, 0)], x[min(i + 1, m - 1)]
    r = optimize.minimize_scalar(lambda y: -abs(float(h(y))), bounds=(a, b), method="bounded", options={"xatol": 1e-12})
    return max(-r.fun, float(np.abs(h(x)).max())), float(r.x)


def dk_exp(n):
    return sup_abs(lambda x: f_exp(n, x) - Phi(x))


def dk_coin(n):
    """跳びの点の値と左極限の両方を見る。戻り値は (距離, 最大の跳び)"""
    k = np.arange(n + 1)
    x = (2 * k - n) / np.sqrt(n)
    F = stats.binom.cdf(k, n, 0.5)
    p = stats.binom.pmf(k, n, 0.5)
    return float(max(np.abs(F - Phi(x)).max(), np.abs(F - p - Phi(x)).max())), float(p.max())


def dk_unif(n):
    """(-1,1) 上の一様分布（分散 1/3）。F_n-Phi = (1/pi) int_0^inf (phi_n(t)-e^{-t^2/2}) sin(tx)/t dt"""
    T, m = (60.0, 60001) if n > 4 else (400.0, 400001)
    t = np.linspace(0, T, m)[1:]
    g = (np.sinc(np.sqrt(3 / n) * t / np.pi) ** n - np.exp(-t * t / 2)) / t
    dt = t[1] - t[0]
    x = np.linspace(0, 4, 401)
    val = np.array([abs(np.sum(g * np.sin(t * a))) * dt / np.pi for a in x])
    return float(val.max())


def pair_exact(m=M):
    """T_m=eps_1+...+eps_m について P(T_m^2<=m)"""
    k = np.arange(m + 1)
    return float(stats.binom.pmf(k, m, 0.5)[(2 * k - m) ** 2 <= m].sum())


# ---- 乱数 ----
def block(ss):
    rng = np.random.default_rng(ss)
    r = N // STREAMS
    a, b, c = [], [], []
    for n in NS:
        s = rng.standard_exponential((r, n)).sum(axis=1)
        w = (s - n) / np.sqrt(n)
        a.append([np.count_nonzero(w <= 0), np.count_nonzero(w <= 1)])
        h = rng.integers(0, 2, size=(r, n), dtype=np.int8).sum(axis=1, dtype=np.int64)
        b.append(np.count_nonzero(2 * h - n <= 0))
    e = 2 * rng.integers(0, 2, size=(r, M), dtype=np.int8).astype(np.int64) - 1
    s = (np.cumsum(e, axis=1)[:, :-1] * e[:, 1:]).sum(axis=1)      # sum_{i<j} e_i e_j
    pair = np.count_nonzero(s <= 0)
    for n in NCOV:
        x = rng.standard_exponential((r, n))
        c.append(np.count_nonzero(np.abs(x.mean(axis=1) - 1) <= 1.96 * x.std(axis=1, ddof=1) / np.sqrt(n)))
    return np.array(a), np.array(b), pair, np.array(c)


def main():
    print(f"Python {platform.python_version()}, NumPy {np.__version__}, SciPy {scipy.__version__}")
    print(f"seed={SEED}, streams={STREAMS}, N={N}, z={Z:.3f}")
    with ThreadPoolExecutor() as ex:
        out = list(ex.map(block, np.random.SeedSequence(SEED).spawn(STREAMS)))
    a = sum(o[0] for o in out) / N
    b = sum(o[1] for o in out) / N
    pr = sum(o[2] for o in out) / N
    cov = sum(o[3] for o in out) / N
    rows = [(f"exp P(W<={x}) n={n}", a[i, x], float(f_exp(n, x))) for i, n in enumerate(NS) for x in (0, 1)]
    rows += [(f"coin P(W<=0) n={n}", b[i], float(stats.binom.cdf(n // 2, n, 0.5))) for i, n in enumerate(NS)]
    rows += [(f"pairwise P(S<=0) m={M}", pr, pair_exact())]
    assert len(rows) == K
    ok, worst = True, 0.0
    for nm, e, t in rows:
        se = np.sqrt(e * (1 - e) / N)
        d = abs(e - t) / se
        good = d <= Z and se <= 0.001
        ok &= bool(good)
        worst = max(worst, d)
        print(f"{nm:26s} est={e:.5f} exact={t:.5f} SE={se:.5f} |diff|/SE={d:.2f} {'ok' if good else 'NG'}")
    print(f"max |diff|/SE = {worst:.2f}")
    for e in (a[0, 0], pr):
        ok &= bool(abs(e - 0.5) > Z * np.sqrt(e * (1 - e) / N))
    print("coverage (exp):", {n: round(float(v), 4) for n, v in zip(NCOV, cov)})
    draw(cov)
    if not ok:
        sys.exit("FAILED")
    print("sim_ch08: ok")


def draw(cov):
    import matplotlib
    matplotlib.use("pdf")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "Yu Gothic", "mathtext.fontset": "cm", "font.size": 9, "pdf.fonttype": 42})
    blue, orange, green, gray = "#1F4E79", "#B35C00", "#2E6B30", "#777777"
    fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.8), constrained_layout=True)
    x = np.linspace(-3.5, 3.5, 1401)
    n = 16
    ax[0].plot(x, f_exp(n, x) - Phi(x), color=orange, lw=1.3)
    k = np.arange(n + 1)
    jump = (2 * k - n) / np.sqrt(n)
    F = np.concatenate([[0], stats.binom.cdf(k, n, 0.5)])
    edge = np.concatenate([[-3.5], jump[(jump > -3.5) & (jump < 3.5)], [3.5]])
    for l, r in zip(edge[:-1], edge[1:]):
        y = np.linspace(l, r, 40)
        ax[0].plot(y, F[np.searchsorted(jump, (l + r) / 2)] - Phi(y), color=blue, lw=1.0)
    ax[0].axhline(0, color="k", lw=0.5)
    ax[0].text(1.3, 0.042, "指数分布", color=orange, fontsize=8)
    ax[0].text(0.55, 0.088, "硬貨", color=blue, fontsize=8)
    ax[0].set(xlabel="$x$", title="$F_n(x)-\\Phi(x)$（$n=16$）", ylim=(-0.115, 0.115))
    g = np.array([4, 8, 16, 32, 64, 128, 256, 512, 1024])
    de = [dk_exp(int(v))[0] for v in g]
    dc = [dk_coin(int(v))[0] for v in g]
    du = [dk_unif(int(v)) for v in g[:6]]
    ax[1].loglog(g, dc, "o-", color=blue, ms=3.5, lw=1.0)
    ax[1].loglog(g, de, "s-", color=orange, ms=3.5, lw=1.0)
    ax[1].loglog(g[:6], du, "^-", color=green, ms=3.5, lw=1.0)
    ax[1].text(60, 0.075, "硬貨", color=blue, fontsize=8)
    ax[1].text(3.7, 0.017, "指数分布", color=orange, fontsize=8)
    ax[1].text(3.7, 0.0006, "一様分布", color=green, fontsize=8)
    ax[1].set(xlabel="$n$", title="コルモゴロフ距離", ylim=(2e-4, 0.4))
    ax[2].axhline(0.95, color=gray, lw=1.0, ls="--")
    ax[2].plot(NCOV, cov, "s-", color=orange, ms=4.5, lw=1.0)
    ax[2].set(xscale="log", xlabel="$n$", title="95%近似信頼区間が平均を含む割合", ylim=(0.84, 0.96), xticks=list(NCOV))
    ax[2].set_xticklabels([str(v) for v in NCOV])
    ax[2].minorticks_off()
    for v in ax:
        v.title.set_fontsize(9)
    FIG.parent.mkdir(exist_ok=True)
    fig.savefig(FIG, metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
