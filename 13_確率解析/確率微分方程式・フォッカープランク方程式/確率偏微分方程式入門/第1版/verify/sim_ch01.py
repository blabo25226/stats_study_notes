"""PR8 第1章 数値実験: ワイルの漸近則の比と sum_{k<=K} 1/lambda_k の増え方

【目的】
1. 正方形 D = (0, pi)^2 のディリクレ固有値 lambda_k（m^2 + n^2, m,n >= 1 を昇順に並べたもの）
   に対し、ワイルの漸近比 r(k) = lambda_k / (4k / pi) が 1 に近づく様子を調べる。
2. 区間 (0, pi)、正方形 (0, pi)^2、立方体 (0, pi)^3 のディリクレ固有値について、
   部分和 S_d(K) = sum_{k=1}^K 1/lambda_k の増え方（有限 / log K / K^{1/3}）を表にする。

【比べる理論値とその導出箇所】
- 正方形 (0, pi)^2: 本文 1.3 節で格子点の数え上げ（立方体の上下の評価）から直接
  lambda_k ~ 4k / pi を導いている（滑らかな境界を仮定するワイルの漸近則の引用は使わない）。
  したがって r(k) = lambda_k / (4k / pi) -> 1 (k -> infinity)。
  次の項の目安は本文 1.7 節「補正の目安」による。円の格子点問題の評価（引用）から
  N(lambda) = (pi/4) lambda - sqrt(lambda) + O(lambda^{1/3}) で、
  r(k) = 1 + 2 / sqrt(pi k) + O(k^{-2/3})。k = 50000 の目安は約 1.00505。
- 区間 (0, pi): lambda_k = k^2, lim_{K->inf} S_1(K) = pi^2 / 6 (= 1.644934...)。
- 正方形 (0, pi)^2: lambda_k ~ 4k / pi より S_2(K) / log K -> pi / 4 (= 0.785398...)。
- 立方体 (0, pi)^3: 同じく立方体の評価（omega_3 = 4pi/3）から lambda_k ~ (6/pi)^{2/3} k^{2/3}。
  よって S_3(K) / K^{1/3} -> 3 (pi/6)^{2/3} (= 1.948889...)。

【乱数】
- 使用しない（決定論的な固有値の列挙のみ）。種は不要。

【実行前に固定した合否基準（結果を見て変更しない）】
- (C1) k = 50000 で 0.998 <= r(50000) <= 1.012 であり、かつ |r(50000) - 1.005| <= 0.003。
- (C2) k = 1000 から k = 50000 にかけて |r(k) - 1| が縮小している: |r(50000) - 1| < |r(1000) - 1|。
- (C3) 小さい k の破綻確認: 1 <= k <= 20 の範囲で max |r(k) - 1| > 0.1（漸近式がそのままでは粗いことを記録）。
- (C4) 部分和 S_d(50000):
    - d = 1: 0 < pi^2/6 - S_1(50000) < 1e-4
    - d = 2: 0.70 <= S_2(50000) / log(50000) <= 0.87  （理論主項 pi/4 = 0.7854 のおよそ ±10%）
    - d = 3: 1.65 <= S_3(50000) / 50000**(1/3) <= 2.25 （理論主項 3(pi/6)^{2/3} = 1.950 のおよそ ±15%）

【失敗条件】
- 上記 (C1), (C2), (C4) のいずれかが満たされなければ不合格とし、結果の値をそのまま報告する。
- (C3) は小さい k での漸近式の適用限界を示す負の対照であり、満たされない場合もそのまま記録する。
- ただし終了コードの判定には (C3) も含める（満たされなければ終了コードは 1）。
"""

import pathlib
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def dirichlet_eigenvalues_2d(K: int) -> np.ndarray:
    """正方形 (0, pi)^2 のディリクレ固有値 m^2 + n^2 (m,n >= 1) を小さい順に K 個返す。"""
    # N(lambda) >= (pi/4)(sqrt(lambda) - sqrt(2))^2 を満たす十分大きい上限 R をとる
    R = int(np.ceil(np.sqrt(4.0 * K / np.pi) + 10))
    m = np.arange(1, R + 1, dtype=np.int64)
    grid = (m[:, None] ** 2 + m[None, :] ** 2).ravel()
    vals = grid[grid <= R ** 2]
    vals.sort()
    assert len(vals) >= K, f"upper bound R={R} insufficient: got {len(vals)} < {K}"
    return vals[:K].astype(np.float64)


def dirichlet_eigenvalues_3d(K: int) -> np.ndarray:
    """立方体 (0, pi)^3 のディリクレ固有値 l^2 + m^2 + n^2 (l,m,n >= 1) を小さい順に K 個返す。"""
    R = int(np.ceil((6.0 * K / np.pi) ** (1.0 / 3.0) + 8))
    m = np.arange(1, R + 1, dtype=np.int64)
    # メモリ節約のため l ごとに R^2 以下のものだけ集める
    chunks = []
    mm = m[:, None] ** 2 + m[None, :] ** 2
    R2 = R ** 2
    for l in m:
        s = mm + l * l
        chunks.append(s[s <= R2])
    vals = np.concatenate(chunks)
    vals.sort()
    assert len(vals) >= K, f"upper bound R={R} insufficient: got {len(vals)} < {K}"
    return vals[:K].astype(np.float64)


def make_figure(k_idx: np.ndarray, r2: np.ndarray, K_MAX: int) -> None:
    """図1.4（正方形のワイル比）を描く。判定には関係しない。"""
    plt.rcParams["font.family"] = ["Yu Gothic", "MS Gothic"]
    plt.rcParams["pdf.fonttype"] = 42
    # 凡例が曲線に重ならないように配置
    figs_dir = pathlib.Path(__file__).resolve().parent.parent / "figs"
    figs_dir.mkdir(exist_ok=True)
    out_pdf = figs_dir / "ch01_weyl.pdf"

    # 間引き（k <= 500 は全部、それ以降は対数等間隔でサンプリング + 50000 を必ず含める）
    idx_plot = np.unique(np.concatenate([
        np.arange(1, 501),
        np.geomspace(501, K_MAX, 800).astype(int),
        np.array([K_MAX]),
    ])) - 1
    kp = k_idx[idx_plot]
    rp = r2[idx_plot]
    approx_p = 1.0 + 2.0 / np.sqrt(np.pi * kp)

    fig, ax = plt.subplots(figsize=(5.2, 2.9))
    ax.plot(kp, rp, color="#1F4E79", linewidth=0.9, label=r"$\lambda_k / (4k/\pi)$")
    ax.plot(kp, approx_p, color="#B35C00", linewidth=1.1, linestyle="--",
            label=r"$1 + 2/\sqrt{\pi k}$")
    ax.axhline(1.0, color="#555555", linewidth=0.8, linestyle=":", label="極限 1")
    ax.set_xscale("log")
    ax.set_xlim(1, K_MAX)
    ax.set_ylim(0.95, 2.2)
    ax.set_xlabel(r"$k$（対数目盛）")
    ax.set_ylabel(r"$\lambda_k / (4k/\pi)$")
    ax.grid(True, which="major", alpha=0.3, linewidth=0.5)
    ax.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=9)
    ax.annotate(
        rf"$k=5\times 10^4$: {r2[K_MAX-1]:.4f}",
        xy=(K_MAX, r2[K_MAX - 1]),
        xytext=(2500, 1.25),
        fontsize=8.5,
        color="#1F4E79",
        arrowprops=dict(arrowstyle="->", color="#1F4E79", lw=0.8),
    )
    fig.tight_layout()
    fig.savefig(out_pdf, format="pdf")
    plt.close(fig)
    print(f"\nsaved figure: {out_pdf}")


def main() -> int:
    print(f"Python {sys.version.split()[0]}, NumPy {np.__version__}, Matplotlib {matplotlib.__version__}")

    K_MAX = 50000
    k_idx = np.arange(1, K_MAX + 1, dtype=np.float64)

    lam1 = k_idx ** 2
    lam2 = dirichlet_eigenvalues_2d(K_MAX)
    lam3 = dirichlet_eigenvalues_3d(K_MAX)

    # 1. 正方形のワイル比
    r2 = lam2 / (4.0 * k_idx / np.pi)
    checkpoints_k = [10, 100, 1000, 5000, 10000, 50000]
    print("\n=== 2D square (0, pi)^2: lambda_k / (4k/pi) ===")
    for k in checkpoints_k:
        approx = 1.0 + 2.0 / np.sqrt(np.pi * k)
        print(f"k={k:5d}: lambda_k={lam2[k-1]:8.0f}, r(k)={r2[k-1]:.6f}, approx={approx:.6f}")

    max_err_small = float(np.max(np.abs(r2[:20] - 1.0)))
    print(f"max |r(k)-1| for 1<=k<=20: {max_err_small:.6f}")

    # 2. 部分和 S_d(K)
    S1 = np.cumsum(1.0 / lam1)
    S2 = np.cumsum(1.0 / lam2)
    S3 = np.cumsum(1.0 / lam3)

    Ks = [100, 1000, 10000, 50000]
    print("\n=== Partial sums S_d(K) = sum_{k=1}^K 1/lambda_k ===")
    print(f"{'K':>6s} | {'S_1(K)':>10s} | {'S_2(K)':>10s} | {'S_2/logK':>10s} | {'S_3(K)':>10s} | {'S_3/K^(1/3)':>11s}")
    for K in Ks:
        print(
            f"{K:6d} | {S1[K-1]:10.6f} | {S2[K-1]:10.6f} | {S2[K-1]/np.log(K):10.6f} | "
            f"{S3[K-1]:10.6f} | {S3[K-1]/(K**(1/3)):11.6f}"
        )

    # 3. 事前基準の判定
    c1_range = 0.998 <= r2[K_MAX - 1] <= 1.012
    c1_near = abs(r2[K_MAX - 1] - 1.005) <= 0.003
    c1 = bool(c1_range and c1_near)
    c2 = bool(abs(r2[K_MAX - 1] - 1.0) < abs(r2[999] - 1.0))
    c3 = bool(max_err_small > 0.1)

    gap1 = (np.pi ** 2 / 6.0) - S1[K_MAX - 1]
    ratio2 = S2[K_MAX - 1] / np.log(K_MAX)
    ratio3 = S3[K_MAX - 1] / (K_MAX ** (1.0 / 3.0))
    c4_1 = bool(0.0 < gap1 < 1e-4)
    c4_2 = bool(0.70 <= ratio2 <= 0.87)
    c4_3 = bool(1.65 <= ratio3 <= 2.25)

    print("\n=== Criteria check (pre-registered) ===")
    print(f"(C1) r(50000)={r2[K_MAX-1]:.6f} in [0.998,1.012] & |r-1.005|<=0.003: {'PASS' if c1 else 'FAIL'}")
    print(f"(C2) |r(50000)-1|={abs(r2[K_MAX-1]-1):.6f} < |r(1000)-1|={abs(r2[999]-1):.6f}: {'PASS' if c2 else 'FAIL'}")
    print(f"(C3) small k max|r(k)-1|={max_err_small:.6f} > 0.1: {'PASS' if c3 else 'FAIL'}")
    print(f"(C4-1) pi^2/6 - S_1(50000) = {gap1:.6e} in (0, 1e-4): {'PASS' if c4_1 else 'FAIL'}")
    print(f"(C4-2) S_2(50000)/log(50000) = {ratio2:.6f} in [0.70, 0.87]: {'PASS' if c4_2 else 'FAIL'}")
    print(f"(C4-3) S_3(50000)/50000^(1/3) = {ratio3:.6f} in [1.65, 2.25]: {'PASS' if c4_3 else 'FAIL'}")

    # 4. 図の作成
    make_figure(k_idx, r2, K_MAX)

    all_ok = c1 and c2 and c3 and c4_1 and c4_2 and c4_3
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
