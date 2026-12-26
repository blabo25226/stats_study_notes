"""第2章の数値実験：dX = -sinh X/(2 cosh^3 X) dt + dW/cosh X, X0=0（厳密解 X = asinh W）。

実行の前に固定した設定と合否の基準（結果を見て変えない）。
  seed = 20261226、道の本数 M = 4*10^6、刻み n = 2,4,8,16,32（h=1/n）。
  W は最も細かい刻み（n=32）の増分を作り、粗い刻みはそれを足して使う（道を共有）。
  量: e_h = E[(X^h_1)^2 - (asinh W_1)^2]（共有した道の差の平均）。
  合格: (1) |e_h| が n について減る  (2) n=4..32 の log|e_h| と log h の傾きが [0.85, 1.15]
        (3) 各 e_h の標準誤差 < |e_h - e_{2h}|/4   (4) 厳密解の標本平均が求積値から 4 SE 以内
出力: figs/ch02_cdf.pdf と figs/ch02_sim_table.tex

演習 D1 の実験（実行の前に固定した設定と合否の基準）。
  dX = min(sqrt|X|,1) dt + eps dW, X0=0, t<=2。eps = 0.3, 0.1, 0.03, 0.01。
  道の本数 40000（eps ごと）、刻み h=1/1000 と h=1/2000（同じ雑音を共有）、seed = (20261226, 1)。
  量: p = P(格子点の上で max |X_t - t^2/4| > 0.2)。区間はウィルソンの 95% 区間。
  合格: (a) h=1/2000 の区間の上端が eps を小さくするごとに下がる（観測数が両方 0 のときは同じ値でよい）
        (b) eps=0.01 の上端が 0.05 未満  (c) どの eps でも |p_h - p_{h/2}| が区間の幅より小さい
  結果: (a)(c) は合格、(b) は不合格。品質基準 7.4 に従い、seed = (20261227, 1)、本数 4 倍を
  先に決めて 1 回だけ再実行した（これも (b) は不合格）。eps=0.003（seed = (20261228, 1)）は
  結果を見た後で足した確認で、合否の判定には使わない。
  D1 の合否は記録だけで、終了コードには入れない（本文の図表の基準 (1)-(4) は終了コードに入る）。
"""
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

SEED = 20261226
M = 4_000_000
CHUNK = 200_000
NS = [2, 4, 8, 16, 32]
FINE = 32
GRID = np.linspace(-2.5, 2.5, 201)
FIGS = pathlib.Path(__file__).resolve().parent.parent / "figs"


def drift(x):
    c = np.cosh(x)
    return -np.sinh(x) / (2 * c**3)


def run_chunk(ss):
    rng = np.random.default_rng(ss)
    dw = rng.standard_normal((FINE, CHUNK)) * np.sqrt(1 / FINE)
    exact = np.arcsinh(dw.sum(axis=0))
    out = {}
    for n in NS:
        step = FINE // n
        x = np.zeros(CHUNK)
        h = 1 / n
        for k in range(n):
            inc = dw[k * step:(k + 1) * step].sum(axis=0)
            x = x + drift(x) * h + inc / np.cosh(x)
        d = x**2 - exact**2
        hist = np.searchsorted(np.sort(x), GRID, side="right")
        out[n] = (d.sum(), (d**2).sum(), hist)
    e2 = exact**2
    return out, e2.sum(), (e2**2).sum()


def exact_value():
    z = np.linspace(-12, 12, 240001)
    f = np.arcsinh(z) ** 2 * np.exp(-z**2 / 2) / np.sqrt(2 * np.pi)
    return float(np.sum(f) * (z[1] - z[0]))


D1_EPS = [0.3, 0.1, 0.03, 0.01]
D1_CHUNK = 5000
D1_NCHUNK = 8


def d1_chunk(args):
    eps, ss = args
    rng = np.random.default_rng(ss)
    h = 1 / 2000
    xf = np.zeros(D1_CHUNK)
    xc = np.zeros(D1_CHUNK)
    mf = np.zeros(D1_CHUNK)
    mc = np.zeros(D1_CHUNK)
    for k in range(2000):  # 粗い刻み 1 歩 = 細かい刻み 2 歩
        total = 0.0
        for j in range(2):
            dw = rng.standard_normal(D1_CHUNK) * np.sqrt(h)
            total = total + dw
            xf = xf + np.minimum(np.sqrt(np.abs(xf)), 1) * h + eps * dw
            t = (2 * k + j + 1) * h
            np.maximum(mf, np.abs(xf - t * t / 4), out=mf)
        xc = xc + np.minimum(np.sqrt(np.abs(xc)), 1) * (2 * h) + eps * total
        np.maximum(mc, np.abs(xc - t * t / 4), out=mc)
    return int((mc > 0.2).sum()), int((mf > 0.2).sum())


def wilson(k, n, z=1.959964):
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    r = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(c - r, 0.0), c + r


def d1(seed, nchunk, eps_list):
    seeds = np.random.SeedSequence([seed, 1]).spawn(len(eps_list) * nchunk)
    jobs = [(e, seeds[i * nchunk + j]) for i, e in enumerate(eps_list) for j in range(nchunk)]
    with ProcessPoolExecutor(max_workers=6) as ex:
        res = list(ex.map(d1_chunk, jobs))
    n = D1_CHUNK * nchunk
    ups, ks, okc = [], [], True
    for i, e in enumerate(eps_list):
        part = res[i * nchunk:(i + 1) * nchunk]
        kc = sum(r[0] for r in part)
        kf = sum(r[1] for r in part)
        lo, up = wilson(kf, n)
        ups.append(up)
        ks.append(kf)
        okc = okc and abs(kc - kf) / n < up - lo
        print(f"D1 eps={e} p_h={kc / n:.5f} p_h/2={kf / n:.5f} CI=({lo:.5f},{up:.5f})")
    a = all(ups[i + 1] < ups[i] or (ks[i] == 0 and ks[i + 1] == 0) for i in range(len(ups) - 1))
    b = ups[-1] < 0.05
    print(f"D1 seed={seed} N={n} criteria(a,b,c)", a, b, okc)


def main():
    from math import erf

    seeds = np.random.SeedSequence(SEED).spawn(M // CHUNK)
    with ProcessPoolExecutor(max_workers=6) as ex:
        res = list(ex.map(run_chunk, seeds))
    N = M
    e, se, cdf = {}, {}, {}
    for n in NS:
        s = sum(r[0][n][0] for r in res)
        s2 = sum(r[0][n][1] for r in res)
        e[n] = s / N
        se[n] = np.sqrt((s2 / N - e[n] ** 2) / N)
        cdf[n] = sum(r[0][n][2] for r in res) / N
    m_ex = sum(r[1] for r in res) / N
    se_ex = np.sqrt((sum(r[2] for r in res) / N - m_ex**2) / N)
    target = exact_value()
    hs = np.log([1 / n for n in NS[1:]])
    slope = np.polyfit(hs, np.log([abs(e[n]) for n in NS[1:]]), 1)[0]
    c1 = all(abs(e[NS[i + 1]]) < abs(e[NS[i]]) for i in range(len(NS) - 1))
    c2 = 0.85 <= slope <= 1.15
    c3 = all(se[NS[i]] < abs(e[NS[i]] - e[NS[i + 1]]) / 4 for i in range(len(NS) - 1))
    c4 = abs(m_ex - target) < 4 * se_ex
    for n in NS:
        print(f"n={n:3d} e={e[n]: .6f} se={se[n]:.6f}")
    print(f"slope={slope:.3f} exact={target:.6f} mc={m_ex:.6f} se={se_ex:.6f}")
    print("criteria", c1, c2, c3, c4)

    FIGS.mkdir(exist_ok=True)
    rows = " \\\\\n".join(f"{n} & ${e[n]:.5f}$ & ${se[n]:.5f}$" for n in NS)
    (FIGS / "ch02_sim_table.tex").write_text(
        "\\begin{center}\\begin{minipage}{\\linewidth}\\centering\\small\n"
        "\\captionof{table}{離散化の誤差 $e_h=E[(X^h_1)^2-X_1^2]$（$h=1/n$、道の本数$4\\times10^6$）}\\label{tab:02-sim}\n"
        "\\begin{tabular}{rrr}\n\\toprule\n$n$ & $e_h$の推定値 & 標準誤差 \\\\\n\\midrule\n"
        + rows + " \\\\\n\\bottomrule\n\\end{tabular}\n\n\\smallskip\n"
        f"$n=4,\\dots,32$の傾きは${slope:.2f}$。厳密解の$E[X_1^2]$は求積で${target:.4f}$、標本平均${m_ex:.4f}$（標準誤差${se_ex:.4f}$）。\n"
        "\\end{minipage}\\end{center}\n", encoding="utf-8")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    F = np.array([0.5 * (1 + erf(np.sinh(x) / np.sqrt(2))) for x in GRID])
    fig, ax = plt.subplots(figsize=(6.2, 3.2))
    for n, st in zip([2, 8, 32], ["-", "--", ":"]):
        ax.plot(GRID, cdf[n] - F, st, label=f"n = {n}")
    ax.axhline(0, color="gray", lw=0.6)
    ax.set_xlabel("x")
    ax.set_ylabel(r"$F_n(x)-\Phi(\sinh x)$")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGS / "ch02_cdf.pdf")
    d1(SEED, D1_NCHUNK, D1_EPS)
    d1(20261227, 4 * D1_NCHUNK, D1_EPS)      # 7.4 の再実行
    d1(20261228, D1_NCHUNK, [0.003])         # 後から足した確認
    if not (c1 and c2 and c3 and c4):
        sys.exit(1)


if __name__ == "__main__":
    main()
