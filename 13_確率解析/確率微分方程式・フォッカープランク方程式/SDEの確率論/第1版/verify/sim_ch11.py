"""第11章の数値実験（まれな高さに着いた道の形）。

実行前に固定した設定と合否の基準（2026-12-26 に記入。結果を見てから変えない）:
  乱数は numpy の default_rng。SeedSequence(20261211) を spawn して実験に順に配る。
  対象は [0,1] の1次元ブラウン運動。事象 A = { max sqrt(eps) W >= 1 }、a = 1/sqrt(eps)。
  95%信頼区間は推定値 ± 1.96 標準誤差（正規近似。条件つきの量は比の推定量の漸近正規性）で示す。
  格子は n = 256 区間。区間内の最大値は、両端の値を与えたブラウン橋の最大値の分布
      M = (x + y + sqrt((y-x)^2 - 2 dt log U)) / 2
  から厳密に発生させるので、事象 A の判定に離散化の誤差はない。
  E1  eps = 1/4, 1/9, 1/16, 1/36。ドリフト a t を加えた道を作り、重み exp(-a B_1 - a^2/2) を掛ける
      （重点サンプリング）。反復数は各 eps で N = 200,000。
      合格(a): P(A) の推定値と 2(1-Phi(a)) の差が 4 標準誤差以内。
      合格(b): 条件つき平均 E[sqrt(eps) W_1 | A] の推定値と厳密値 1 の差が 4 標準誤差以内。
      合格(c): 条件つき確率 P(max |sqrt(eps) W_t - t| >= 0.5 | A) の推定値が eps を小さくするにつれて減り、
               隣り合う差が 4 x（差の標準誤差）より大きい。
               この最大値は格子点だけで取るので、離散化の誤差（少なめに出る）がある。
      参考値: E[sqrt(eps) W_{1/2} | A]（厳密値を用意していないので合否に使わない）。
  E2  図のための実験。eps = 1/9 で、重みを使わず、ドリフトなしの道を N = 200,000 本作り、A に入った道を残す。
      合格: 残った割合と 2(1-Phi(3)) の差が 4 標準誤差以内。
"""
import math
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

N = 200_000
NGRID = 256
CHUNK = 20_000
EPS = [1 / 4, 1 / 9, 1 / 16, 1 / 36]


def phibar(x):
    return 0.5 * math.erfc(x / math.sqrt(2.0))


def paths(rng, m, drift):
    dt = 1.0 / NGRID
    inc = rng.standard_normal((m, NGRID)) * math.sqrt(dt) + drift * dt
    w = np.empty((m, NGRID + 1))
    w[:, 0] = 0.0
    np.cumsum(inc, axis=1, out=w[:, 1:])
    x, y = w[:, :-1], w[:, 1:]
    u = 1.0 - rng.random((m, NGRID))
    mx = 0.5 * (x + y + np.sqrt((y - x) ** 2 - 2 * dt * np.log(u)))
    return w, mx.max(axis=1)


def e1(args):
    seed, eps = args
    rng = np.random.default_rng(seed)
    a = 1 / math.sqrt(eps)
    t = np.linspace(0, 1, NGRID + 1)
    cols = []
    for _ in range(N // CHUNK):
        w, mx = paths(rng, CHUNK, a)
        b1 = w[:, -1] - a
        wt = np.exp(-a * b1 - a * a / 2)
        ind = (mx >= a).astype(float)
        x = math.sqrt(eps) * w
        dev = (np.abs(x - t).max(axis=1) >= 0.5).astype(float)
        u = wt * ind
        cols.append(np.stack([u, u * x[:, -1], u * dev, u * x[:, NGRID // 2]], axis=1))
    c = np.concatenate(cols)
    mean = c.mean(axis=0)
    p = mean[0]
    se_p = c[:, 0].std(ddof=1) / math.sqrt(N)

    def ratio(j):
        r = mean[j] / p
        se = (c[:, j] - r * c[:, 0]).std(ddof=1) / (math.sqrt(N) * p)
        return r, se

    return eps, p, se_p, ratio(1), ratio(2), ratio(3)


def e2(seed):
    rng = np.random.default_rng(seed)
    eps, a = 1 / 9, 3.0
    keep = []
    for _ in range(N // CHUNK):
        w, mx = paths(rng, CHUNK, 0.0)
        keep.append(math.sqrt(eps) * w[mx >= a])
    return np.concatenate(keep)


def figure(kept):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    matplotlib.rcParams["font.family"] = "serif"
    matplotlib.rcParams["mathtext.fontset"] = "cm"
    t = np.linspace(0, 1, NGRID + 1)
    fig, ax = plt.subplots(figsize=(5.6, 2.9))
    for k in range(25):
        ax.plot(t, kept[k], color="0.65", lw=0.5)
    ax.plot(t, kept.mean(axis=0), color="#1F4E79", lw=2.2)
    ax.plot(t, t, color="#A12A2A", lw=1.6, ls="--")
    ax.axhline(1.0, color="0.3", lw=0.8, ls=":")
    ax.set_xlabel(r"$t$")
    ax.set_ylabel(r"$\sqrt{\varepsilon}\,W_t$")
    fig.tight_layout()
    out = pathlib.Path(__file__).resolve().parent.parent / "figs" / "ch11_paths.pdf"
    fig.savefig(out, metadata={"CreationDate": None})


def main():
    print(f"Python {sys.version.split()[0]}, NumPy {np.__version__}")
    seeds = np.random.SeedSequence(20261211).spawn(len(EPS) + 1)
    with ProcessPoolExecutor(max_workers=4) as ex:
        f2 = ex.submit(e2, seeds[-1])
        res = list(ex.map(e1, zip(seeds[:-1], EPS)))
        kept = f2.result()
    ok = True
    for eps, p, se, m1, dev, mh in res:
        exact = 2 * phibar(1 / math.sqrt(eps))
        a_ok = abs(p - exact) <= 4 * se
        b_ok = abs(m1[0] - 1) <= 4 * m1[1]
        ok &= a_ok and b_ok
        print(f"E1 eps=1/{round(1/eps)} P={p:.5e} exact={exact:.5e} se={se:.2e} {a_ok} | "
              f"E[X1|A]={m1[0]:.5f} se={m1[1]:.2e} {b_ok} | dev={dev[0]:.4f} se={dev[1]:.4f} | "
              f"E[Xhalf|A]={mh[0]:.4f} se={mh[1]:.4f}")
    for r0, r1 in zip(res, res[1:]):
        d = r0[4][0] - r1[4][0]
        sd = math.hypot(r0[4][1], r1[4][1])
        c_ok = d > 4 * sd
        ok &= c_ok
        print(f"E1(c) diff={d:.4f} se={sd:.4f} {c_ok}")
    frac = len(kept) / N
    exact = 2 * phibar(3.0)
    se = math.sqrt(exact * (1 - exact) / N)
    e2_ok = abs(frac - exact) <= 4 * se
    ok &= e2_ok
    for eps, _, _, m1, dev, mh in res:
        print(f"table eps=1/{round(1/eps)} (estimate, 95% half-width) "
              + " | ".join(f"{v:.5g} +- {1.96 * e:.2g}" for v, e in (m1, dev, mh)))
    print(f"E2 kept={len(kept)} frac={frac:.5f} exact={exact:.5f} se={se:.5f} {e2_ok}; "
          f"mean at 0.5={kept[:, NGRID//2].mean():.4f} mean at 1={kept[:, -1].mean():.4f}")
    figure(kept)
    print("ALL PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
