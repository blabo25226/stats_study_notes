"""第18章の数値実験（乱数は使わない）。

対象: f(t) = 1_{[0,t]} を L^p(0,1)（p = 1, 2, ∞）の元とみた関数 [0,1] -> L^p(0,1)。
実験1（階段関数近似の誤差）:
  n 等分 t_k = k/n（k=0,...,n）に対し、f_n(t) = f(t_k)（t ∈ [t_k, t_{k+1})）、f_n(1) = f(1) とおく。
  理論値:
    sup_{t in [0,1]} ||f(t) - f_n(t)||_{L^p} = n^{-1/p}  (p = 1, 2),
    sup_{t in [0,1]} ||f(t) - f_n(t)||_{L^∞} = 1         (n >= 1).
  格子: x は (0,1) の中点 M = 4096 点。t は t_grid = {j / 4096 : j = 0, ..., 4096}。
  n = 4, 8, 16, 32, 64（いずれも 4096 の約数）。
  注: 有限格子 t_grid での各小区間の最大 t - t_k は (1/n) - (1/4096) になるため、
  理論上の上限 n^{-1/p} と離散化誤差を含めて照合する。
実験2（L^1 での差分商がコーシー列にならないこと）:
  D_h(t) = (f(t+h) - f(t)) / h = (1/h) 1_{(t, t+h]}。
  理論値:
    ||D_h(t) - D_{h/2}(t)||_{L^1(0,1)} = 1        (t ∈ [0,1), t+h <= 1),
    ||D_h(t) - D_{h/2}(t)||_{L^2(0,1)} = 1/sqrt(h),
    ||D_h(t) - D_{h/2}(t)||_{L^∞(0,1)} = 1/h.
  t = 0.25, 0.5、h = 0.2, 0.1, 0.05, 0.025, 0.0125。
  x は (0,1) の中点 M = 8192 点。

合否の基準（実行の前に固定。結果を見て変えない）:
  (a) 実験1 (p = 1, 2): 各 n ∈ {4, 8, 16, 32, 64} で、格子最大誤差と理論値 n^{-1/p} の相対誤差が 5% 以下。
      さらに log(誤差) vs log(n) の最小二乗傾きが、p=1 で [-1.05, -0.95]、p=2 で [-0.55, -0.45] に入る。
  (b) 実験1 (p = ∞): すべての n ∈ {4, 8, 16, 32, 64} で、格子最大誤差が 1.0（許容誤差 1e-12）。
  (c) 実験2 (p = 1): すべての (t, h) で ||D_h(t) - D_{h/2}(t)||_{L^1} が 1.0 と誤差 0.05 以内。
      比較として p = 2, ∞ もそれぞれ理論値と相対誤差 5% 以内。

失敗条件:
  - 格子 M が粗すぎて h/2 に含まれる格子点が少ないと、L^1 差分商の差が 1 からずれる。
  - t の格子 K が粗いと、n が大きいとき小区間の右端付近を取りこぼして誤差が過小評価される。
  - L^1 で連続（リプシッツ連続）であることから微分可能性を読み取ること。
"""
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

FIG = pathlib.Path(__file__).resolve().parent.parent / "figs" / "ch18_approx.pdf"


def step_approx_errors(ns, K=4096, M=4096):
    """f(t) = 1_{[0,t]} の n 等分階段近似の sup_t ||f(t) - f_n(t)||_{L^p} を格子上で計算。"""
    t_grid = np.arange(K + 1) / K
    x_grid = (np.arange(M) + 0.5) / M
    dx = 1.0 / M
    results = {1: [], 2: [], "inf": []}

    for n in ns:
        tk = np.floor(t_grid * n) / n
        tk = np.minimum(tk, 1.0)
        e1_max = 0.0
        e2_max = 0.0
        einf_max = 0.0
        # t - t_k > 0 となる区間 (t_k, t] 上での指示関数のノルムを直接格子上で評価
        for t, a in zip(t_grid, tk):
            if t <= a:
                continue
            diff = ((x_grid > a) & (x_grid <= t)).astype(float)
            e1 = np.sum(diff) * dx
            e2 = np.sqrt(np.sum(diff ** 2) * dx)
            einf = np.max(diff)
            if e1 > e1_max:
                e1_max = e1
            if e2 > e2_max:
                e2_max = e2
            if einf > einf_max:
                einf_max = einf
        results[1].append(e1_max)
        results[2].append(e2_max)
        results["inf"].append(einf_max)
    return results


def diff_quotient_gaps(ts, hs, M=8192):
    """||D_h(t) - D_{h/2}(t)||_{L^p} を中点格子 M で計算。"""
    x = (np.arange(M) + 0.5) / M
    dx = 1.0 / M
    rows = []
    for t in ts:
        for h in hs:
            Dh = ((x > t) & (x <= t + h)).astype(float) / h
            Dh2 = ((x > t) & (x <= t + h / 2)).astype(float) / (h / 2)
            d = np.abs(Dh - Dh2)
            l1 = float(np.sum(d) * dx)
            l2 = float(np.sqrt(np.sum(d ** 2) * dx))
            linf = float(np.max(d))
            rows.append((t, h, l1, l2, linf))
    return rows


def main():
    print(f"Python {sys.version.split()[0]}, NumPy {np.__version__}, matplotlib {matplotlib.__version__}")
    ns = np.array([4, 8, 16, 32, 64])
    res = step_approx_errors(ns, K=4096, M=4096)

    print("\n[実験1] 階段関数近似の誤差 sup_t ||f(t) - f_n(t)||_{L^p}")
    print(f"{'n':>4} {'L1(num)':>10} {'L1(th)':>10} {'L2(num)':>10} {'L2(th)':>10} {'Linf(num)':>10}")
    for i, n in enumerate(ns):
        th1 = 1.0 / n
        th2 = 1.0 / np.sqrt(n)
        print(f"{n:4d} {res[1][i]:10.6f} {th1:10.6f} {res[2][i]:10.6f} {th2:10.6f} {res['inf'][i]:10.6f}")
        r1 = abs(res[1][i] - th1) / th1
        r2 = abs(res[2][i] - th2) / th2
        assert r1 <= 0.05, f"L1 rel err too large at n={n}: {r1}"
        assert r2 <= 0.05, f"L2 rel err too large at n={n}: {r2}"
        assert abs(res["inf"][i] - 1.0) <= 1e-12, f"Linf mismatch at n={n}: {res['inf'][i]}"

    slope1 = np.polyfit(np.log(ns), np.log(res[1]), 1)[0]
    slope2 = np.polyfit(np.log(ns), np.log(res[2]), 1)[0]
    print(f"log-log slope: L1 = {slope1:.4f} (th -1.00), L2 = {slope2:.4f} (th -0.50)")
    assert -1.05 <= slope1 <= -0.95, f"CRITERION (a) slope1 FAILED: {slope1}"
    assert -0.55 <= slope2 <= -0.45, f"CRITERION (a) slope2 FAILED: {slope2}"

    # 実験2
    ts = [0.25, 0.5]
    hs = [0.2, 0.1, 0.05, 0.025, 0.0125]
    rows = diff_quotient_gaps(ts, hs, M=8192)
    print("\n[実験2] 差分商の差 ||D_h(t) - D_{h/2}(t)||_{L^p}")
    print(f"{'t':>6} {'h':>8} {'L1(num)':>10} {'L2(num)':>10} {'L2(th)':>10} {'Linf(num)':>10} {'Linf(th)':>10}")
    for t, h, l1, l2, linf in rows:
        th2 = 1.0 / np.sqrt(h)
        thinf = 1.0 / h
        print(f"{t:6.2f} {h:8.4f} {l1:10.5f} {l2:10.4f} {th2:10.4f} {linf:10.3f} {thinf:10.3f}")
        assert abs(l1 - 1.0) <= 0.05, f"L1 gap mismatch at t={t}, h={h}: {l1}"
        assert abs(l2 - th2) / th2 <= 0.05, f"L2 gap mismatch at t={t}, h={h}: {l2}"
        assert abs(linf - thinf) / thinf <= 0.05, f"Linf gap mismatch at t={t}, h={h}: {linf}"

    # 図の作成（2パネル）
    FIG.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.2))

    ax = axes[0]
    n_dense = np.linspace(3.5, 70, 200)
    ax.loglog(ns, res["inf"], "s-", color="#A12A2A", markersize=5, label=r"$L^\infty(0,1)$ (num)")
    ax.loglog(n_dense, np.ones_like(n_dense), ":", color="#A12A2A", linewidth=1.0, label=r"theory $1$")
    ax.loglog(ns, res[2], "o-", color="#1F4E79", markersize=5, label=r"$L^2(0,1)$ (num)")
    ax.loglog(n_dense, n_dense ** (-0.5), "--", color="#1F4E79", linewidth=1.0, label=r"theory $n^{-1/2}$")
    ax.loglog(ns, res[1], "^-", color="#2E6B30", markersize=5, label=r"$L^1(0,1)$ (num)")
    ax.loglog(n_dense, n_dense ** (-1.0), "-.", color="#2E6B30", linewidth=1.0, label=r"theory $n^{-1}$")
    ax.set_xlabel(r"subdivisions $n$")
    ax.set_ylabel(r"$\max_j \|f(t_j)-f_n(t_j)\|_{L^p}$")
    ax.set_title("(a) Step-function approximation error")
    ax.set_xticks(ns)
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=7, loc="lower left")

    ax = axes[1]
    hs_arr = np.array(hs)
    sub = [r for r in rows if r[0] == 0.25]
    l1_vals = [r[2] for r in sub]
    l2_vals = [r[3] for r in sub]
    linf_vals = [r[4] for r in sub]
    h_dense = np.linspace(0.011, 0.22, 200)
    ax.loglog(hs_arr, linf_vals, "s-", color="#A12A2A", markersize=5, label=r"$L^\infty(0,1)$ (num)")
    ax.loglog(h_dense, 1.0 / h_dense, ":", color="#A12A2A", linewidth=1.0, label=r"theory $h^{-1}$")
    ax.loglog(hs_arr, l2_vals, "o-", color="#1F4E79", markersize=5, label=r"$L^2(0,1)$ (num)")
    ax.loglog(h_dense, 1.0 / np.sqrt(h_dense), "--", color="#1F4E79", linewidth=1.0, label=r"theory $h^{-1/2}$")
    ax.loglog(hs_arr, l1_vals, "^-", color="#2E6B30", markersize=5, label=r"$L^1(0,1)$ (num)")
    ax.loglog(h_dense, np.ones_like(h_dense), "-.", color="#2E6B30", linewidth=1.0, label=r"theory $1$")
    ax.set_xlabel(r"step size $h$")
    ax.set_ylabel(r"$\|D_h(0.25)-D_{h/2}(0.25)\|_{L^p}$")
    ax.set_title("(b) Difference-quotient Cauchy gap")
    ax.invert_xaxis()
    ax.set_xticks(hs_arr)
    ax.set_xticklabels([f"{v:g}" for v in hs_arr])
    ax.set_ylim(0.7, 130)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=6.8, loc="upper left", ncol=2, framealpha=0.92)

    fig.tight_layout()
    fig.savefig(FIG, bbox_inches="tight")
    print(f"\nSaved figure to {FIG}")
    print("ALL CRITERIA PASSED")


if __name__ == "__main__":
    main()
