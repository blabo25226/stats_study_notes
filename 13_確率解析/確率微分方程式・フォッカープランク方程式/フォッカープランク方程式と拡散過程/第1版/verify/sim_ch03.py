"""第3章の数値実験: 両端吸収の生存確率 S(T) を級数・数値積分・経路の3通りで比べる。

実行前に固定した条件と合否の基準（結果を見て変えない）:
  sigma=1, l=1, x=0.3, c=0.5, T=0.25
  シード 20261225、経路数 M=400000（10000本ずつ40束、束ごとに SeedSequence.spawn）
  分割数 n=4, 16, 64, 256（256分割の道を粗くして使う。共通乱数）
  (1) 橋の補正をした推定値が、級数の値から標準誤差の z 倍以内（4つの n すべて。
      z は両側確率 0.005/4 の値で約3.23）。かつ標準誤差が級数の値の 0.02 倍以下
  (2) 格子点だけの判定の偏り（推定値-級数の値）が正で、標準誤差の5倍を超える（すべての n）
  (3) log(偏り) の log h に対する回帰の傾きが [0.35, 0.65]（4段階）
  (4) 級数を y で数値積分した値との差が 1e-9 以下
定数の係数なので格子点の値は正確で、誤差は格子点の間の到達の見落としと統計誤差だけである。
2つの壁の橋の補正の積は近似。（後で訂正した見積り。基準は変えていない）最も粗い h=1/16 で1区間あたりの誤差の期待値は5e-6以下（check_ch03.py。終点の密度はドリフト込み）。
推定値には正規近似の95%信頼区間（推定値±1.96SE）を付けて表示する。
"""
import math
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import scipy
from scipy import integrate, stats

SEED = 20261225
SIG, L, X, C, T = 1.0, 1.0, 0.3, 0.5, 0.25
BATCH, NBATCH, NFINE = 10000, 40, 256
LEVELS = (4, 16, 64, 256)


def nu(k):
    return C * C / (2 * SIG ** 2) + (SIG * math.pi * k / L) ** 2 / 2


def series_S(t=T):
    tot = 0.0
    for k in range(1, 400):
        kl = k * math.pi / L
        ik = kl * (1 - (-1) ** k * math.exp(C * L / SIG ** 2)) / ((C / SIG ** 2) ** 2 + kl ** 2)
        tot += 2 / L * math.sin(kl * X) * math.exp(-C * X / SIG ** 2) * ik * math.exp(-nu(k) * t)
    return tot


def quad_S(t=T):
    v = SIG ** 2 * t

    def p(y):
        s = sum(math.exp(-(y - X + 2 * n * L) ** 2 / (2 * v)) - math.exp(-(y + X + 2 * n * L) ** 2 / (2 * v))
                for n in range(-10, 11)) / math.sqrt(2 * math.pi * v)
        return math.exp(C * (y - X) / SIG ** 2 - C * C * t / (2 * SIG ** 2)) * s

    return integrate.quad(p, 0, L, epsabs=1e-13)[0]


def batch(seed):
    """1束の経路。n ごとに (格子点判定の和, 2乗和, 補正の和, 2乗和) を返す。"""
    rng = np.random.default_rng(seed)
    h = T / NFINE
    w = np.cumsum(rng.standard_normal((BATCH, NFINE)) * math.sqrt(h), axis=1)
    path = X + C * h * np.arange(1, NFINE + 1) + SIG * w
    out = []
    for n in LEVELS:
        step = NFINE // n
        pts = np.concatenate([np.full((BATCH, 1), X), path[:, step - 1::step]], axis=1)
        inside = ((pts > 0) & (pts < L)).all(axis=1)
        a, b = pts[:, :-1], pts[:, 1:]
        k = 2 / (SIG ** 2 * (T / n))
        with np.errstate(over="ignore"):
            fac = (-np.expm1(-k * a * b)) * (-np.expm1(-k * (L - a) * (L - b)))
        weight = np.where(inside, np.prod(np.clip(fac, 0, 1), axis=1), 0.0)
        ind = inside.astype(float)
        out.append((ind.sum(), (ind ** 2).sum(), weight.sum(), (weight ** 2).sum()))
    return np.array(out)


def figure(results, exact):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    matplotlib.rcParams.update({"pdf.fonttype": 42, "font.family": "Yu Gothic", "font.size": 9})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.8))
    taus = np.logspace(math.log10(0.02), math.log10(3), 120)

    def beig(tau, K):
        return 2 * math.exp(-math.pi ** 2 * tau * (K + 1) ** 2 / 2) / (1 - math.exp(-math.pi ** 2 * tau * (2 * K + 3) / 2))

    def bimg(tau, N):
        return 2 * math.exp(-(2 * N) ** 2 / (2 * tau)) / math.sqrt(2 * math.pi * tau) / (1 - math.exp(-2 * (2 * N + 1) / tau))

    eig = [next(K for K in range(1, 300) if beig(t, K) < 1e-10) for t in taus]
    img = [2 * next(N for N in range(1, 300) if bimg(t, N) < 1e-10) + 1 for t in taus]
    ax1.loglog(taus, eig, label="固有関数の項数 K")
    ax1.loglog(taus, img, "--", label="鏡像の項数 2N+1")
    ax1.axvline(2 / math.pi, color="gray", lw=0.7, ls=":")
    ax1.set_xlabel("無次元の時間 τ")
    ax1.set_ylabel("必要な項数")
    ax1.legend(frameon=False, fontsize=8)
    hs = [T / n for n in LEVELS]
    bias = [results[n][0] - exact for n in LEVELS]
    ax2.loglog(hs, bias, "o-", label="格子点だけの判定")
    ax2.loglog(hs, [bias[0] * math.sqrt(h / hs[0]) for h in hs], ":", color="gray", label="傾き 1/2")
    ax2.set_xlabel("刻み h")
    ax2.set_ylabel("S(T) の偏り")
    ax2.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    out = pathlib.Path(__file__).resolve().parent.parent / "figs" / "ch03_series.pdf"
    fig.savefig(out, metadata={"CreationDate": None})


def main():
    exact, qd = series_S(), quad_S()
    seeds = np.random.SeedSequence(SEED).spawn(NBATCH)
    with ProcessPoolExecutor(max_workers=6) as ex:
        sums = sum(ex.map(batch, seeds))
    M = BATCH * NBATCH
    ok = True
    results = {}
    z = stats.norm.isf(0.005 / len(LEVELS) / 2)
    print(f"Python {sys.version.split()[0]} NumPy {np.__version__} SciPy {scipy.__version__} z={z:.3f}")
    print(f"S series={exact:.6f} quad={qd:.6f} M={M}")
    ok &= abs(exact - qd) <= 1e-9
    for n, (s1, s2, w1, w2) in zip(LEVELS, sums):
        m1, m2 = s1 / M, w1 / M
        se1 = math.sqrt((s2 / M - m1 ** 2) / M)
        se2 = math.sqrt((w2 / M - m2 ** 2) / M)
        results[n] = (m1, se1, m2, se2)
        print(f"n={n:4d} grid={m1:.5f} [{m1 - 1.96 * se1:.5f}, {m1 + 1.96 * se1:.5f}] bias={m1 - exact:.5f} "
              f"se={se1:.5f} | bridge={m2:.5f} [{m2 - 1.96 * se2:.5f}, {m2 + 1.96 * se2:.5f}] "
              f"se={se2:.5f} z={(m2 - exact) / se2:.2f}")
        ok &= abs(m2 - exact) <= z * se2 and se2 <= 0.02 * abs(exact)
        ok &= m1 - exact > 5 * se1
    bias = [results[n][0] - exact for n in LEVELS]
    slope = np.polyfit(np.log([T / n for n in LEVELS]), np.log(bias), 1)[0]
    print(f"slope={slope:.3f}")
    ok &= 0.35 <= slope <= 0.65
    figure(results, exact)
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
