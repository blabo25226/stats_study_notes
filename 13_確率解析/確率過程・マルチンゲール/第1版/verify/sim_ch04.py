"""PR3 第4章の数値実験と、図 fig:04-sim。

目的：分枝過程の極限 W（thm:gwW4）、角谷の定理（thm:kakutani4）、逐次確率比検定の誤り確率と平均標本サイズ
（cor:sprt4, prop:asn4）を、乱数で確かめる（証明の代わりではない）。

設定（結果を見る前に固定した）
  シード 20270104。SeedSequence を分けて使う。反復数 N=400000（8系列、各 50000、並列）。
  (A) 子孫の数が Po(1.5) の分枝過程。Z_{n+1} は、Z_n を与えると Po(1.5 Z_n)。n=25。W_25=Z_25/1.5^25。
  (B) 独立な X_k~N(0,1)、M_n=exp(sum theta_k X_k - sum theta_k^2/2)、theta_k=1/k と 1/sqrt(k)、n=200。
      sqrt(M_n) の平均と exp(-sum theta_k^2/8) を比べる。
  (C) N(0,1) と N(1,1) の逐次確率比検定、u=19、l=1/19。H0, H1 のそれぞれで N 回。

合否の基準（結果を見る前に固定した。SE は標本から計算する）
  (A1) |mean(W_25) - 1| <= 4 SE
  (A2) |mean((W_25-1)^2) - 2(1-1.5^-25)| <= 4 SE
  (A3) |freq(Z_25=0) - f_25(0)| <= 4 SE
  (B)  theta の2通りで |mean(sqrt(M_200)) - exp(-V/8)| <= 4 SE
  (C1) alpha, beta <= 1/19 + 4 SE、alpha+beta <= 0.1 + 4 SE
  (C2) mean(tau) >= d(alpha, 1-beta)/(1/2) - 4 SE（H1 では alpha と beta を入れ替える）
不合格なら非0で終わる。
使い方: python sim_ch04.py
"""
import pathlib
import platform
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

SEED, NSEQ, PER = 20270104, 8, 50_000
N = NSEQ * PER
M_OFF, GEN, NB = 1.5, 25, 200
LOGU = np.log(19.0)
FIG = pathlib.Path(__file__).resolve().parent.parent / "figs" / "ch04_sim.pdf"


def run(seq):
    sa, sb, sc = [np.random.default_rng(s) for s in seq.spawn(3)]
    z = np.ones(PER, dtype=np.int64)
    for _ in range(GEN):
        z = sa.poisson(M_OFF * z)
    k = np.arange(1, NB + 1)
    roots = []
    for th in (1.0 / k, 1.0 / np.sqrt(k)):
        s = np.zeros(PER)
        for j in range(NB):
            s += th[j] * sb.standard_normal(PER)
        roots.append(np.exp(0.5 * (s - 0.5 * np.sum(th ** 2))))
    out = []
    for mu in (0.0, 1.0):
        llr = np.zeros(PER)
        tau = np.zeros(PER, dtype=np.int64)
        reject = np.zeros(PER, dtype=bool)
        idx = np.arange(PER)
        n = 0
        while idx.size:
            n += 1
            llr[idx] += sc.standard_normal(idx.size) + mu - 0.5
            done = idx[np.abs(llr[idx]) >= LOGU]
            tau[done] = n
            reject[done] = llr[done] >= LOGU
            idx = idx[np.abs(llr[idx]) < LOGU]
        out.append((tau, reject))
    return z, roots, out


def d(a, b):
    return a * np.log(a / b) + (1 - a) * np.log((1 - a) / (1 - b))


def main():
    print(platform.python_version(), np.__version__, "seed", SEED, "N", N)
    with ProcessPoolExecutor(max_workers=8) as ex:
        res = list(ex.map(run, np.random.SeedSequence(SEED).spawn(NSEQ)))
    ok = True

    def check(name, value, target, se, cond):
        nonlocal ok
        ok &= bool(cond)
        print(f"{name}: {value:.5f}  target {target:.5f}  SE {se:.5f}  {'OK' if cond else 'NG'}")

    z = np.concatenate([r[0] for r in res])
    w = z / M_OFF ** GEN
    se = w.std(ddof=1) / np.sqrt(N)
    check("A1 meanW", w.mean(), 1.0, se, abs(w.mean() - 1) <= 4 * se)
    y = (w - 1) ** 2
    tv = 2 * (1 - M_OFF ** -GEN)
    se = y.std(ddof=1) / np.sqrt(N)
    check("A2 varW", y.mean(), tv, se, abs(y.mean() - tv) <= 4 * se)
    f = 0.0
    for _ in range(GEN):
        f = np.exp(M_OFF * (f - 1))
    p = np.mean(z == 0)
    se = np.sqrt(p * (1 - p) / N)
    check("A3 extinct", p, f, se, abs(p - f) <= 4 * se)
    k = np.arange(1, NB + 1)
    for i, th in enumerate((1.0 / k, 1.0 / np.sqrt(k))):
        r = np.concatenate([x[1][i] for x in res])
        t = np.exp(-np.sum(th ** 2) / 8)
        se = r.std(ddof=1) / np.sqrt(N)
        check(f"B{i} root", r.mean(), t, se, abs(r.mean() - t) <= 4 * se)
    tau0 = np.concatenate([x[2][0][0] for x in res])
    tau1 = np.concatenate([x[2][1][0] for x in res])
    al = np.mean(np.concatenate([x[2][0][1] for x in res]))
    be = 1 - np.mean(np.concatenate([x[2][1][1] for x in res]))
    sa = np.sqrt(al * (1 - al) / N)
    sb = np.sqrt(be * (1 - be) / N)
    check("C1 alpha", al, 1 / 19, sa, al <= 1 / 19 + 4 * sa)
    check("C1 beta", be, 1 / 19, sb, be <= 1 / 19 + 4 * sb)
    check("C1 sum", al + be, 0.1, np.hypot(sa, sb), al + be <= 0.1 + 4 * np.hypot(sa, sb))
    for name, tau, a, b in (("C2 tau0", tau0, al, be), ("C2 tau1", tau1, be, al)):
        low = d(a, 1 - b) / 0.5
        se = tau.std(ddof=1) / np.sqrt(N)
        check(name, tau.mean(), low, se, tau.mean() >= low - 4 * se)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.5))
    rng = np.random.default_rng(np.random.SeedSequence(SEED).spawn(NSEQ + 1)[-1])
    k = np.arange(1, 2001)
    x = rng.standard_normal((6, k.size))
    for a, th, title in ((ax[0], 1.0 / k, r"$\theta_k=1/k$"), (ax[1], 1.0 / np.sqrt(k), r"$\theta_k=1/\sqrt{k}$")):
        path = np.cumsum(th * x - th ** 2 / 2, axis=1)
        a.plot(k, path.T, lw=0.7)
        a.plot(k, -np.cumsum(th ** 2) / 2, "k--", lw=1)
        a.set_xscale("log")
        a.set_ylim(-9, 4)
        a.set_title(title)
        a.set_xlabel("$n$")
    ax[0].set_ylabel(r"$\log M_n$")
    pos = w[z > 0]
    ax[2].hist(pos, bins=np.linspace(0, 6, 61), weights=np.full(pos.size, 1 / (N * 0.1)), color="0.6")
    ax[2].set_ylabel(r"density ($W_{25}>0$)")
    right = ax[2].twinx()  # 原点の確率は密度と単位が違うので、右の軸で描く
    right.bar([0], [p], width=0.14, color="C3")
    right.set_ylim(0, 0.5)
    right.set_ylabel(r"$P(W_{25}=0)$", color="C3")
    right.tick_params(axis="y", colors="C3")
    ax[2].set_title(r"$W_{25}$, Poisson(1.5)")
    ax[2].set_xlabel("$w$")
    fig.tight_layout()
    fig.savefig(FIG)
    print("saved", FIG.name, "ALL", "OK" if ok else "NG")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
