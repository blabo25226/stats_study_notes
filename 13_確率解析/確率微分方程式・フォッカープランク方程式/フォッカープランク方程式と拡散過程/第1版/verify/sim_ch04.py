"""第4章の数値実験: [0,1] の反射ブラウン運動を、折り返し(A)と射影(B)で追い、E cos(pi X_T) の偏りを比べる。

実行前に固定した条件と合否の基準（結果を見て変えない）:
  x=0.2, sigma=1, T=0.2
  理論値 E = cos(pi x) exp(-pi^2 sigma^2 T/2)（余弦級数の第1項だけが残る）
  刻み h = T/20, T/80, T/320, T/1280（T/1280 の正規乱数を足し合わせて粗くする。共通乱数）
  シード 20261226、標本数 M = 1,600,000（10000本ずつ160束、束ごとに SeedSequence.spawn）
  (1) A: 4つの h すべてで |推定値 - E| <= z SE（z は両側確率 0.005/4 の値、約3.23）、かつ SE <= 0.02 E
  (2) B: 4つの h すべてで |推定値 - E| > 5 SE
  (3) B: log|偏り| の log h への回帰の傾きが [0.35, 0.65]
  (4) 余弦級数の密度と鏡像の和の差が 1e-10 以下
改定の記録（2026-12-25）: 収束次数は4段階以上の h で求めるという規約に合わせて T/1280 を足し、
(1) の判定の回数を3から4に変えた。改定は T/1280 を含む実行の前に行った。他の基準は変えていない。
出力の要約は sim_ch04_out.txt に残す。
誤差の分け方: Aは定数の係数で厳密な分布なので統計誤差だけ。Bは刻みの離散化誤差と統計誤差。
推定値には正規近似の95%信頼区間（推定値±1.96SE）を付けて表示する。
"""
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import scipy
from scipy import stats

SEED = 20261226
X0, SIG, T = 0.2, 1.0, 0.2
NFINE, LEVELS = 1280, (20, 80, 320, 1280)
BATCH, NBATCH = 10000, 160
NBIN = 40
EXACT = np.cos(np.pi * X0) * np.exp(-np.pi**2 * SIG**2 * T / 2)


def fold(z):
    m = np.mod(z, 2.0)
    return np.where(m <= 1.0, m, 2.0 - m)


def run(ss):
    rng = np.random.default_rng(ss)
    dw = rng.standard_normal((NFINE, BATCH)) * np.sqrt(T / NFINE) * SIG
    out = {}
    for n in LEVELS:
        k = NFINE // n
        inc = dw.reshape(n, k, BATCH).sum(axis=1)
        a = np.full(BATCH, X0)
        b = np.full(BATCH, X0)
        for j in range(n):
            a = fold(a + inc[j])
            b = np.clip(b + inc[j], 0.0, 1.0)
        fa, fb = np.cos(np.pi * a), np.cos(np.pi * b)
        out[n] = (fa.sum(), (fa**2).sum(), fb.sum(), (fb**2).sum(),
                  int(np.sum((b == 0.0) | (b == 1.0))),
                  np.histogram(a, bins=NBIN, range=(0, 1))[0])
    return out


def cos_density(y, kmax=200):
    k = np.arange(1, kmax + 1)[:, None]
    return 1 + 2 * np.sum(np.cos(k * np.pi * X0) * np.cos(k * np.pi * y) * np.exp(-SIG**2 * (k * np.pi)**2 * T / 2), axis=0)


def image_density(y, nmax=20):
    v = SIG**2 * T
    n = np.arange(-nmax, nmax + 1)[:, None]
    return np.sum(stats.norm.pdf(y - X0 + 2 * n, 0, np.sqrt(v)) + stats.norm.pdf(y + X0 + 2 * n, 0, np.sqrt(v)), axis=0)


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    matplotlib.rcParams.update({"pdf.fonttype": 42, "font.family": "Yu Gothic"})

    lines = []

    def log(msg):
        print(msg)
        lines.append(msg)

    log(f"python {sys.version.split()[0]} numpy {np.__version__} scipy {scipy.__version__} seed {SEED} M {BATCH * NBATCH}")
    seeds = np.random.SeedSequence(SEED).spawn(NBATCH)
    with ProcessPoolExecutor() as ex:
        res = list(ex.map(run, seeds, chunksize=2))
    M = BATCH * NBATCH
    z = stats.norm.ppf(1 - 0.005 / len(LEVELS) / 2)
    ok = True
    bias, ses = [], []
    for n in LEVELS:
        sa, sa2, sb, sb2, hit = (sum(r[n][i] for r in res) for i in range(5))
        ma, mb = sa / M, sb / M
        sea = np.sqrt((sa2 / M - ma**2) / M)
        seb = np.sqrt((sb2 / M - mb**2) / M)
        ca = abs(ma - EXACT) <= z * sea and sea <= 0.02 * abs(EXACT)
        cb = abs(mb - EXACT) > 5 * seb
        ok &= ca and cb
        bias.append(mb - EXACT)
        ses.append(seb)
        log(f"n={n:4d} A={ma:.5f}±{1.96*sea:.5f} diff/SE={(ma-EXACT)/sea:+.2f} {ca} | "
              f"B={mb:.5f}±{1.96*seb:.5f} bias={mb-EXACT:+.5f} bias/SE={(mb-EXACT)/seb:+.1f} {cb} | atom={hit/M:.4f}")
    hs = T / np.array(LEVELS)
    slope = np.polyfit(np.log(hs), np.log(np.abs(bias)), 1)[0]
    cs = 0.35 <= slope <= 0.65
    y = np.linspace(0, 1, 201)
    dmax = np.max(np.abs(cos_density(y) - image_density(y)))
    cd = dmax <= 1e-10
    ok &= cs and cd
    log(f"exact={EXACT:.5f} slope={slope:.3f} {cs} series-image={dmax:.1e} {cd}")

    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    hist = sum(r[NFINE][5] for r in res) / M * NBIN
    ax[0].bar((np.arange(NBIN) + 0.5) / NBIN, hist, width=1 / NBIN, color="#9ab8d8", label="A, h=T/1280")
    ax[0].plot(y, cos_density(y), color="#A12A2A", lw=1.6, label="余弦級数の密度")
    ax[0].set_xlabel("y")
    ax[0].legend(fontsize=8)
    ax[1].errorbar(hs, np.abs(bias), yerr=1.96 * np.array(ses), marker="o", color="#1F4E79", label="B の偏りの絶対値")
    ax[1].plot(hs, np.abs(bias[-1]) * np.sqrt(hs / hs[-1]), "--", color="gray", label="傾き 1/2")
    ax[1].set_xscale("log")
    ax[1].set_yscale("log")
    ax[1].set_xlabel("h")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(pathlib.Path(__file__).resolve().parent.parent / "figs" / "ch04_sim.pdf")
    log("PASS" if ok else "FAIL")
    pathlib.Path(__file__).with_name("sim_ch04_out.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
