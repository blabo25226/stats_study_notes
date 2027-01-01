"""第3章の数値実験：ヒルベルト空間値の確率積分の2次モーメント。

目的と比べる理論値（導出は本文の定理と演習3）:
  (i)  Φ(s)=S(t-s)（(0,π)、ディリクレ条件の熱半群）、円筒ノイズを N モードで打ち切る。
       刻み h=t/n の左端点の和 I_h = Σ_i S(t-s_i) ΔW_i を標本にする。
       比べる理論値は、離散化した和の期待値
           m_h = Σ_{k≤N} h Σ_{i=0}^{n-1} exp(-2k²(t-ih))
       であり、連続時間の値 m = Σ_{k≤N} (1-exp(-2k²t))/(2k²) との差 m_h-m は
       刻みの偏りとして式で計算して別に表示する（標本と m は直接比べない）。
  (ii) 負の対照：Φ=I。E‖I‖² = N t で、N に比例して増える。
  (iii) Q=diag(k^-2)（k≤200 で打ち切る）の Q-ウィーナー過程の増分（幅 δ）で
       E‖W(t)-W(s)‖^4 = δ²{(Tr Q)² + 2 Tr Q²}。

固定した設定（結果を見る前に決めた）:
  種は SeedSequence([20270102, 3, i])、i=0,1,2 の3個。各種から実験ごとに spawn する。
  (i)  t=0.5、N=32、n=512、標本数 M=20000（種ごと）。
  (ii) t=0.5、N∈{8,32,128}、n=64、M=20000。
  (iii) δ=0.7、K=200、M=100000。
合否の基準（結果を見る前に決めた。種ごとに判定し、すべての種で合格して合格）:
  C1: |平均 - m_h| ≤ 4 SE かつ SE ≤ 0.02 m_h。
  C2: 各 N で |平均 - N t| ≤ 4 SE かつ SE ≤ 0.02 N t。
      平均の比 (N=128)/(N=8) が [14,18] に入る。
  C3: Φ=S(t-s) の N=128 と N=8 の平均の比が 1.2 未満（(ii) と同じ雑音で計算）。
  C4: |平均 - 理論値| ≤ 4 SE かつ SE ≤ 0.02 理論値。
  C5（分解能の確認）: 誤った公式 δ²(Tr Q)² との差は 4 SE を超える。
失敗条件：上のどれかが成り立たない場合は非0で終了し、基準は変えずに本文へそのまま書く。
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import scipy

T, N1, n1, M1 = 0.5, 32, 512, 20000
NS2, n2, M2 = (8, 32, 128), 64, 20000
D3, K3, M3 = 0.7, 200, 100000


def exact_discrete(N, t, n):
    k = np.arange(1, N + 1)
    h = t / n
    lag = t - h * np.arange(n)
    return float(h * np.exp(-2.0 * np.outer(k**2, lag)).sum())


def exact_cont(N, t):
    k = np.arange(1, N + 1, dtype=float)
    return float(((1 - np.exp(-2 * k**2 * t)) / (2 * k**2)).sum())


def euler_conv(rng, N, n, M):
    """左端点の和 I_h と、同じ雑音の Φ=I の積分 β(t) の ‖・‖² を返す。"""
    k = np.arange(1, N + 1, dtype=float)
    h = T / n
    decay = np.exp(-k**2 * h)
    y = np.zeros((M, N))
    b = np.zeros((M, N))
    for _ in range(n):
        dw = rng.standard_normal((M, N)) * np.sqrt(h)
        y += dw
        y *= decay
        b += dw
    return (y**2).sum(1), (b**2).sum(1)


def stats(x):
    return float(x.mean()), float(x.std(ddof=1) / np.sqrt(len(x)))


def run_seed(i):
    r1, r2, r3 = [np.random.default_rng(s)
                  for s in np.random.SeedSequence([20270102, 3, i]).spawn(3)]
    out = {}
    x, _ = euler_conv(r1, N1, n1, M1)
    out["i"] = stats(x)
    for N in NS2:
        conv, ident = euler_conv(r2, N, n2, M2)
        out[("I", N)] = stats(ident)
        out[("S", N)] = stats(conv)
    q = 1.0 / np.arange(1, K3 + 1, dtype=float) ** 2
    vals = []
    for _ in range(10):
        z = r3.standard_normal((M3 // 10, K3))
        vals.append((D3 * (z**2 * q).sum(1)) ** 2)
    out["iii"] = stats(np.concatenate(vals))
    return out


def make_figures(results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figs = Path(__file__).resolve().parent.parent / "figs"
    plt.rcParams.update({"font.size": 10, "mathtext.fontset": "cm"})

    rng = np.random.default_rng(7)
    n, K = 400, 1000
    t = np.linspace(0, 1, n + 1)
    beta = np.vstack([np.zeros(K), np.cumsum(rng.standard_normal((n, K)) / np.sqrt(n), 0)])
    k = np.arange(1, K + 1, dtype=float)
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9))
    for N, c, ls in ((10, "C0", ":"), (100, "C1", "--"), (1000, "C3", "-")):
        ax[0].plot(t, (beta[:, :N] ** 2).sum(1), color=c, ls=ls, label=f"$N={N}$")
        ax[1].plot(t, (beta[:, :N] ** 2 / k[:N] ** 2).sum(1), color=c, ls=ls, lw=1.6,
                   label=f"$N={N}$")
    ax[0].set_yscale("log")
    ax[0].set_ylim(1e-2, 3e4)
    ax[0].set_title(r"$\sum_{k\leq N}\beta_k(t)^2$")
    ax[1].set_title(r"$\sum_{k\leq N}k^{-2}\beta_k(t)^2$")
    for a in ax:
        a.set_xlabel("$t$")
    ax[0].legend(loc="lower right", ncol=3, fontsize=8)
    ax[1].legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(figs / "ch03_intro_norm.pdf", metadata={"CreationDate": None})
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.4, 2.9))
    Ns = np.array(NS2)
    for key, mark, label in (("I", "o", r"$\Phi=I$"), ("S", "s", r"$\Phi(s)=S(t-s)$")):
        mean = [np.mean([r[(key, N)][0] for r in results]) for N in NS2]
        ax.plot(Ns, mean, mark, ms=7, label=label)
    xx = np.arange(8, 129)
    ax.plot(xx, xx * T, "C0-", lw=1, label=r"$Nt$")
    ax.plot(xx, [exact_discrete(N, T, n2) for N in xx], "C1--", lw=1,
            label=r"$m_h$")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(Ns, [str(N) for N in NS2])
    ax.set_xlabel("$N$")
    ax.set_ylabel("2乗ノルムの平均", fontfamily=["Yu Gothic", "Meiryo", "MS Gothic"])
    ax.legend(loc="upper left", fontsize=8, ncol=2)
    ax.set_ylim(0.3, 400)
    fig.tight_layout()
    fig.savefig(figs / "ch03_sim.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def main():
    print("python", sys.version.split()[0], "numpy", np.__version__, "scipy", scipy.__version__)
    with ProcessPoolExecutor(max_workers=3) as ex:
        results = list(ex.map(run_seed, range(3)))
    ok = True

    def check(cond, msg):
        nonlocal ok
        print(("PASS " if cond else "FAIL ") + msg)
        ok &= bool(cond)

    mh, m = exact_discrete(N1, T, n1), exact_cont(N1, T)
    print(f"(i) m_h={mh:.5f} m={m:.5f} bias={mh - m:+.5f}")
    q = 1.0 / np.arange(1, K3 + 1, dtype=float) ** 2
    th3 = D3**2 * (q.sum() ** 2 + 2 * (q**2).sum())
    wrong = D3**2 * q.sum() ** 2
    print(f"(iii) theory={th3:.5f} wrong={wrong:.5f}")
    for i, r in enumerate(results):
        mean, se = r["i"]
        check(abs(mean - mh) <= 4 * se and se <= 0.02 * mh,
              f"C1 seed{i} mean={mean:.5f} se={se:.5f} z={(mean - mh) / se:+.2f}")
        for N in NS2:
            mean, se = r[("I", N)]
            check(abs(mean - N * T) <= 4 * se and se <= 0.02 * N * T,
                  f"C2 seed{i} N={N} mean={mean:.4f} se={se:.4f} z={(mean - N * T) / se:+.2f} "
                  f"(S: {r[('S', N)][0]:.4f})")
        ri = r[("I", 128)][0] / r[("I", 8)][0]
        rs = r[("S", 128)][0] / r[("S", 8)][0]
        check(14 <= ri <= 18, f"C2 seed{i} ratio_I={ri:.3f}")
        check(rs < 1.2, f"C3 seed{i} ratio_S={rs:.4f}")
        mean, se = r["iii"]
        check(abs(mean - th3) <= 4 * se and se <= 0.02 * th3,
              f"C4 seed{i} mean={mean:.5f} se={se:.5f} z={(mean - th3) / se:+.2f}")
        check(abs(mean - wrong) > 4 * se, f"C5 seed{i} dist_wrong={(mean - wrong) / se:.1f}SE")
    make_figures(results)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
