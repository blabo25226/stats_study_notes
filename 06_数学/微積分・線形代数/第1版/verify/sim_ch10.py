"""M1 第10章：行列指数関数 e^A の計算法を比べ、テイラー級数の桁落ちと、固有値分解の失敗を見る。

比べる方法（どれも倍精度。丸めの単位は u=2^-53）
  Taylor  : 級数 sum A^k/k! を 0 次から 250 次まで順に足す（打ち切り誤差は無視できる）
  scaled  : A/2^s の 1 ノルムを 1/2 以下にしてから 18 次まで足し、s 回 2 乗する
  eig     : numpy.linalg.eig で A=V D V^-1 とし、V e^D V^-1 を計算する
  library : scipy.linalg.expm（スケーリングと 2 乗、パデ近似）
誤差は、倍精度の行列 A をそのまま入力とし、mpmath（80 桁）の値に対するフロベニウスノルムの相対誤差とする。

理論値と導出（本文 10.7 節）
  (I) 固有値 -1、-θ と、その間の 2 つをもつ非正規な 4 次行列（V の条件数 10）。最大の項の大きさは e^θ/sqrt(2πθ) の程度で、
      答えの大きさは e^-1 の程度。よって Taylor の相対誤差は u e^θ/sqrt(θ) に比例し、
      log(相対誤差の中央値 × sqrt(θ)) の θ に対する傾きは 1。
  (II) 固有値 -1、-1-δ をもつ非正規な 2 次行列 [[-1,1],[0,-1-δ]] を回転したもの。V の条件数は 2/δ の程度なので、
      eig の相対誤差は u/δ に比例し、両対数の傾きは -1。

設定（結果を見る前に固定した）
  シード 20261210, 20261211, 20261212 の 3 通り。条件ごとに R=200 個。条件ごとの乱数は SeedSequence.spawn で分ける。
  (I) θ=5,10,15,20,25,30（傾きの推定に使う）と 40（失敗条件）。(II) δ=1e-1,1e-2,...,1e-6。

合否の基準（結果を見る前に固定した。3 つのシードのすべてで満たすこと）
  (A) (I) の Taylor の傾きと 1 の差が 0.2 以下。傾きの標準誤差（ブートストラップ 400 回）が 0.02 以下。
  (B) (II) の eig の傾きと -1 の差が 0.2 以下。標準誤差が 0.02 以下。
  (C) scaled と library の相対誤差の中央値が、すべての条件で 1e-12 以下。
失敗条件の確認
  (D) θ=40 で Taylor の相対誤差の中央値が 0.1 以上（正しい桁がほぼ残らない）。

出力：標準出力の表と、図 ../figs/ch10_expm.pdf（シード 20261210）。本文に書いた値との一致も最後に assert で確かめる。
図の中央値の標準誤差は、行列を選び直すブートストラップで求め、印の大きさより小さいことを確かめる（図の説明文に書く）。
使い方: python sim_ch10.py
"""
import pathlib
import platform
import sys
from concurrent.futures import ProcessPoolExecutor
from math import ceil, e, log2, pi

import mpmath as mp
import numpy as np
import scipy
from scipy.linalg import expm

SEEDS, R, BOOT = (20261210, 20261211, 20261212), 200, 400
THETAS, DELTAS = (5, 10, 15, 20, 25, 30, 40), tuple(10.0 ** -k for k in range(1, 7))
METHODS = ("Taylor", "scaled", "eig", "library")
U = 2.0 ** -53
FIG = pathlib.Path(__file__).resolve().parent.parent / "figs" / "ch10_expm.pdf"


def orth(rng, r, n):
    q, t = np.linalg.qr(rng.standard_normal((r, n, n)))
    return q * np.sign(np.diagonal(t, axis1=1, axis2=2))[:, None, :]


def family1(rng, theta):
    lam = np.concatenate([-np.ones((R, 1)), np.full((R, 1), -float(theta)),
                          -1 - (theta - 1) * rng.random((R, 2))], axis=1)
    s = np.array([1, 10 ** (-1 / 3), 10 ** (-2 / 3), 0.1])
    v = (orth(rng, R, 4) * s) @ orth(rng, R, 4)
    return (v * lam[:, None, :]) @ np.linalg.inv(v)


def family2(rng, delta):
    q = orth(rng, R, 2)
    return q @ np.array([[-1.0, 1.0], [0.0, -1.0 - delta]]) @ q.transpose(0, 2, 1)


def taylor(a, terms):
    s = np.broadcast_to(np.eye(a.shape[-1]), a.shape).copy()
    t = s.copy()
    for k in range(1, terms + 1):
        t = t @ a / k
        s += t
    return s


def scaled(a):
    out = []
    for m in a:
        s = max(0, ceil(log2(2 * np.linalg.norm(m, 1))))
        x = taylor(m / 2.0 ** s, 18)
        for _ in range(s):
            x = x @ x
        out.append(x)
    return np.array(out)


def eig(a):
    lam, v = np.linalg.eig(a)
    return ((v * np.exp(lam)[:, None, :]) @ np.linalg.inv(v)).real


def exact(m):
    """80 桁のテイラー級数とスケーリング"""
    mp.mp.dps = 80
    n, s = len(m), max(0, ceil(log2(2 * np.linalg.norm(m, 1)))) + 4
    x = mp.matrix([[mp.mpf(float(v)) / 2 ** s for v in row] for row in m])
    term, tot = mp.eye(n), mp.eye(n)
    for k in range(1, 46):
        term = term * x / k
        tot += term
    for _ in range(s):
        tot = tot * tot
    return [[float(tot[i, j]) for j in range(n)] for i in range(n)], [[float(tot[i, j] - mp.mpf(float(tot[i, j]))) for j in range(n)] for i in range(n)]


def relerr(x, ref):
    hi, lo = ref[:, 0], ref[:, 1]
    d = (x - hi) - lo
    return np.sqrt((d ** 2).sum((1, 2)) / (hi ** 2).sum((1, 2)))


def slope(x, err, weight, rng):
    """中央値の対数の傾きと、行列を条件ごとに選び直すブートストラップの標準誤差"""
    fit = lambda med: np.polyfit(x, np.log(med * weight), 1)[0]
    idx = rng.integers(0, R, (BOOT, len(x), R))
    b = [fit(np.median(np.take_along_axis(err, i, axis=1), axis=1)) for i in idx]
    return fit(np.median(err, axis=1)), np.std(b, ddof=1)


def median_se(err, rng):
    """相対誤差の中央値の常用対数の標準誤差（条件ごと、ブートストラップ）"""
    idx = rng.integers(0, R, (BOOT, len(err), R))
    return np.std([np.log10(np.median(np.take_along_axis(err, i, axis=1), axis=1)) for i in idx], axis=0, ddof=1)


def figure(e1, e2):
    """図を保存し、印の高さが縦軸で何桁ぶんかを返す"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"mathtext.fontset": "cm", "font.family": "serif", "font.size": 9, "pdf.fonttype": 42})
    style = {"Taylor": ("#A12A2A", "o", "-"), "eig": ("#B35C00", "s", "--"), "scaled": ("#1F4E79", "^", "-")}
    fig, axs = plt.subplots(1, 2, figsize=(6.3, 2.7), sharey=True)
    for ax, err, x in ((axs[0], e1, THETAS), (axs[1], e2, DELTAS)):
        for m, (c, mk, ls) in style.items():
            ax.plot(x, np.median(err[m], axis=1), color=c, marker=mk, ls=ls, lw=1.3, ms=4)
        ax.set_yscale("log")
        ax.set_ylim(1e-19, 1e3)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    t = np.linspace(5, 40, 100)
    axs[0].plot(t, U * np.exp(t + 1) / np.sqrt(2 * pi * t), color="#555555", lw=0.8, ls=":")
    axs[0].text(31, 1e-8, r"$u\,e^{\theta+1}/\sqrt{2\pi\theta}$", color="#555555", fontsize=8, ha="left")
    axs[0].text(21, 3e-5, "Taylor", color=style["Taylor"][0], ha="right")
    axs[0].set_xlabel(r"$\theta$")
    axs[0].set_ylabel("relative error (median)")
    axs[1].set_xscale("log")
    axs[1].invert_xaxis()
    d = np.array([DELTAS[0], DELTAS[-1]])
    axs[1].plot(d, U / d, color="#555555", lw=0.8, ls=":")
    axs[1].text(1e-5, 2e-10, r"$u/\delta$", color="#555555", fontsize=8, ha="center", va="bottom")
    axs[1].text(2e-4, 1e-10, "eigendecomposition", color=style["eig"][0], ha="right")
    axs[1].text(1.2e-1, 2e-18, "scaling and squaring, Taylor", color=style["scaled"][0], ha="left")
    axs[1].set_xlabel(r"$\delta$")
    fig.tight_layout(pad=0.3, w_pad=2)
    FIG.parent.mkdir(exist_ok=True)
    fig.savefig(FIG, metadata={"CreationDate": None})
    lo, hi = axs[0].get_ylim()
    return 4 / (axs[0].get_window_extent().height * 72 / fig.dpi) * np.log10(hi / lo)


def main():
    print(f"Python {platform.python_version()}, NumPy {np.__version__}, SciPy {scipy.__version__}, mpmath {mp.__version__}")
    bad, keep = [], {}
    funcs = {"Taylor": lambda a: taylor(a, 250), "scaled": scaled, "eig": eig, "library": expm}
    with ProcessPoolExecutor(max_workers=12) as ex:
        for seed in SEEDS:
            ss = np.random.SeedSequence(seed).spawn(len(THETAS) + len(DELTAS) + 2)
            mats = [family1(np.random.default_rng(s), t) for s, t in zip(ss, THETAS)]
            mats += [family2(np.random.default_rng(s), d) for s, d in zip(ss[len(THETAS):], DELTAS)]
            refs = [np.array(list(ex.map(exact, a, chunksize=20))) for a in mats]
            errs = {m: [relerr(fn(a), r) for a, r in zip(mats, refs)] for m, fn in funcs.items()}
            k = len(THETAS)
            e1 = {m: np.array(v[:k]) for m, v in errs.items()}
            e2 = {m: np.array(v[k:]) for m, v in errs.items()}
            keep[seed] = (e1, e2)
            rng = np.random.default_rng(ss[-2])
            th = np.array(THETAS[:-1], float)
            s1, se1 = slope(th, e1["Taylor"][:-1], np.sqrt(th), rng)
            s2, se2 = slope(np.log(DELTAS), e2["eig"], 1.0, rng)
            worst = max(np.median(x[m], axis=1).max() for x in (e1, e2) for m in ("scaled", "library"))
            lost = np.median(e1["Taylor"][-1])
            print(f"seed {seed}: 傾き(I) {s1:.3f} (SE {se1:.3f})、傾き(II) {s2:.3f} (SE {se2:.3f})、"
                  f"scaled/library の最大の中央値 {worst:.1e}、θ=40 の Taylor {lost:.2f}")
            for name, err, xs in (("θ", e1, THETAS), ("δ", e2, DELTAS)):
                for i, x in enumerate(xs):
                    print(f"   {name}={x:<8g}" + "  ".join(f"{m} {np.median(err[m][i]):.1e}" for m in METHODS))
            if abs(s1 - 1) > 0.2 or se1 > 0.02:
                bad.append((seed, "A"))
            if abs(s2 + 1) > 0.2 or se2 > 0.02:
                bad.append((seed, "B"))
            if worst > 1e-12:
                bad.append((seed, "C"))
            if lost < 0.1:
                bad.append((seed, "D"))
            keep[seed] += (s1, se1, s2, se2, worst, lost)
            if seed == SEEDS[0]:
                rng = np.random.default_rng(ss[-1])
                se_med = max(median_se(x[m], rng).max() for x in (e1, e2) for m in ("Taylor", "eig", "scaled"))
    mark = figure(*keep[SEEDS[0]][:2])
    big = keep[SEEDS[0]][0]["scaled"]
    print(f"シード {SEEDS[0]}: (I) の scaled の相対誤差は中央値の最大 {np.median(big, axis=1).max():.1e}、全体の最大 {big.max():.1e}")
    print(f"図の中央値の標準誤差は最大 {se_med:.3f} 桁、印の高さは {mark:.2f} 桁ぶん")
    if bad:
        sys.exit(f"基準を満たさない: {bad}")
    # 本文に書いた値の転記の確認（合否の基準とは別）
    a, b = keep[SEEDS[0]][:2]
    med = lambda v: f"{np.median(v):.1e}"
    assert [med(a["Taylor"][THETAS.index(t)]) for t in (20, 30, 40)] == ["1.9e-08", "3.8e-04", "9.3e+00"]
    assert np.median(a["scaled"], axis=1).max() <= 3e-14 and f"{np.median(b['eig'][-1]):.0e}" == "6e-11"
    assert [f"{keep[q][2]:.3f}" for q in SEEDS] == ["1.019", "1.022", "1.020"]
    assert [f"{keep[q][4]:.3f}" for q in SEEDS] == ["-0.999", "-0.993", "-0.982"]
    assert max(round(keep[q][3], 3) for q in SEEDS) <= 0.003 and max(round(keep[q][5], 3) for q in SEEDS) <= 0.006
    assert big.max() < 1e-12 and se_med < mark / 2
    print("本文の値と一致")
    print("判定: 合格")


if __name__ == "__main__":
    main()
