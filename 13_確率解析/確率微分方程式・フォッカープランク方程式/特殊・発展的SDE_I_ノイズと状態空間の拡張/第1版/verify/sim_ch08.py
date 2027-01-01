"""第8章の数値実験。以下の基準は実行前に固定した。結果を見た後で変えない。

目的と理論値（無次元化 m = k = kB T = 1）
 (i)  調和ポテンシャル、kappa = exp(-t/2) + 2 exp(-4t) の補助変数系を 0 から時刻 40 まで
      厳密な推移（行列指数とファン・ローンの方法）で進め、E q^2、E v^2 と
      E[v(40+tau) v(40)]（tau = 0.5, 1, 2, 4）を (e^{A tau} S) の値と比べる。
      S = diag(1, 1, c1, c2)。
 (ii) 負の対照。1項の核 c = 2, gamma = 1 で、揺動力を白色雑音（g^2 = 4）にする。
      E q^2、E v^2 が本文の式 (E q^2 = 2, E v^2 = 4) に合い、ボルツマンの値 1 には合わないこと。
 (iii) 分数核 alpha = 0.75 の X_1 を格子 h = 1/256 の左端の和で近似する。
      分散の期待値 h * sum_{i=1}^{256} K(i h)^2 と比べる。厳密値との差（離散化の偏り）は別に表示する。

乱数: numpy default_rng。SeedSequence(s) を s = 801, 802, 803 の独立な種にし、実験ごとに spawn する。
反復: 鎖（道）20000 本。
合否: (i)(ii)(iii) のすべての比較で、種ごとに |推定値 - 理論値| <= 4 SE。
      SE は独立な20000本の標本から std(ddof=1)/sqrt(N)。
      分散（2次の積率）の比較では、SE <= 0.02 |理論値| も要る。
      (ii) では加えて、6個すべてで |推定値 - 1| > 4 SE（ボルツマンの値を棄却）。
失敗条件: 上のいずれかを満たさない比較が1つでもあれば不合格とし、非0で終了する。
"""
import sys
import time
from pathlib import Path

import matplotlib
import numpy as np
import scipy
from scipy.linalg import expm
from scipy.special import gamma as Gamma

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

FIGS = Path(__file__).resolve().parent.parent / "figs"
SEEDS = [801, 802, 803]
N = 20000
H_STEP = 0.5
LAGS = [0.5, 1.0, 2.0, 4.0]


def system(cs, gs, white_g=None, k=1.0):
    """状態 (q, v, z_1..z_n) のドリフト行列と雑音の共分散（m = kBT = 1）。"""
    n = len(cs)
    A = np.zeros((n + 2, n + 2))
    Q = np.zeros((n + 2, n + 2))
    A[0, 1] = 1.0
    A[1, 0] = -k
    for j, (c, g) in enumerate(zip(cs, gs)):
        A[1, 2 + j] = 1.0
        A[2 + j, 1] = -c
        A[2 + j, 2 + j] = -g
        if white_g is None:
            Q[2 + j, 2 + j] = 2 * g * c
    if white_g is not None:
        Q[1, 1] = white_g**2
    return A, Q


def transition(A, Q, h):
    d = len(A)
    M = np.block([[-A, Q], [np.zeros((d, d)), A.T]]) * h
    F = expm(M)
    Phi = F[d:, d:].T
    Qh = Phi @ F[:d, d:]
    return Phi, (Qh + Qh.T) / 2


def run(A, Q, rng, t_burn, lags):
    Phi, Qh = transition(A, Q, H_STEP)
    w, V = np.linalg.eigh(Qh)
    root = V * np.sqrt(np.clip(w, 0, None))
    d = len(A)
    Y = np.zeros((N, d))
    step = lambda Y: Y @ Phi.T + rng.standard_normal((N, d)) @ root.T
    for _ in range(int(round(t_burn / H_STEP))):
        Y = step(Y)
    Y0 = Y.copy()
    out = {}
    done = 0
    for lag in lags:
        target = int(round(lag / H_STEP))
        while done < target:
            Y = step(Y)
            done += 1
        out[lag] = Y[:, 1] * Y0[:, 1]
    return Y0, out


def judge(name, sample, theory, variance=False, reject=None):
    est = sample.mean()
    se = sample.std(ddof=1) / np.sqrt(len(sample))
    ok = abs(est - theory) <= 4 * se
    if variance:
        ok = ok and se <= 0.02 * abs(theory)
    if reject is not None:
        ok = ok and abs(est - reject) > 4 * se
    print(f"  {name:10s} est {est: .5f} theory {theory: .5f} SE {se:.5f} z {(est-theory)/se: .2f} {'OK' if ok else 'NG'}")
    return ok, est, se


def main():
    t0 = time.time()
    print("python", sys.version.split()[0], "numpy", np.__version__, "scipy", scipy.__version__)
    A, Q = system([1.0, 2.0], [0.5, 4.0])
    S = np.diag([1.0, 1.0, 1.0, 2.0])
    theory = {tau: (expm(A * tau) @ S)[1, 1] for tau in LAGS}
    Aw, Qw = system([2.0], [1.0], white_g=2.0)
    results = []
    est_i, est_ii = [], []
    alpha, n_grid = 0.75, 256
    h = 1.0 / n_grid
    weights = (h * np.arange(n_grid, 0, -1)) ** (alpha - 1) / Gamma(alpha)
    v_disc = h * np.sum(weights**2)
    v_true = 1.0 / ((2 * alpha - 1) * Gamma(alpha) ** 2)
    for seed in SEEDS:
        rngs = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(3)]
        print("seed", seed)
        Y0, acf = run(A, Q, rngs[0], 40.0, LAGS)
        rows = [judge("Eq2", Y0[:, 0] ** 2, 1.0, variance=True), judge("Ev2", Y0[:, 1] ** 2, 1.0, variance=True)]
        rows += [judge(f"C({tau})", acf[tau], theory[tau]) for tau in LAGS]
        est_i.append([(r[1], r[2]) for r in rows])
        results += [r[0] for r in rows]
        Y0w, _ = run(Aw, Qw, rngs[1], 40.0, [])
        rows = [judge("white Eq2", Y0w[:, 0] ** 2, 2.0, variance=True, reject=1.0),
                judge("white Ev2", Y0w[:, 1] ** 2, 4.0, variance=True, reject=1.0)]
        est_ii.append([(r[1], r[2]) for r in rows])
        results += [r[0] for r in rows]
        dW = rngs[2].standard_normal((N, n_grid)) * np.sqrt(h)
        results.append(judge("frac var", (dW @ weights) ** 2, v_disc, variance=True)[0])
    print(f"discretized var {v_disc:.5f}, exact {v_true:.5f}, relative bias {v_disc / v_true - 1:.4%}")
    for ng in (64, 1024):
        hh = 1.0 / ng
        vv = hh * np.sum(((hh * np.arange(1, ng + 1)) ** (alpha - 1) / Gamma(alpha)) ** 2)
        print(f"  h=1/{ng}: discretized {vv:.5f}, relative bias {vv / v_true - 1:.4%}")
    print(f"pass {sum(results)}/{len(results)}; elapsed {time.time() - t0:.1f}s")

    # 図: 自己相関と負の対照
    plt.rcParams.update({"font.size": 10, "font.family": "MS Mincho", "axes.unicode_minus": False,
                         "pdf.fonttype": 42})
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 2.8), gridspec_kw={"width_ratios": [1.5, 1]})
    ts = np.linspace(0, 5, 300)
    a1.plot(ts, [(expm(A * t) @ S)[1, 1] for t in ts], color="#1F4E79", label="理論値")
    for i, (seed, marker) in enumerate(zip(SEEDS, ["o", "s", "^"])):
        vals = [est_i[i][1]] + est_i[i][2:]
        a1.errorbar(np.array([0.0] + LAGS) + 0.06 * (i - 1), [v[0] for v in vals],
                    yerr=[4 * v[1] for v in vals], fmt=marker, ms=4, mfc="none", color="#A12A2A",
                    capsize=2, label=f"種{seed}")
    a1.set_xlabel("時間差")
    a1.set_ylabel("速度の自己相関")
    a1.legend(frameon=False, loc="upper center")
    for i, marker in enumerate(["o", "s", "^"]):
        a2.errorbar(np.array([0, 1]) + 0.08 * (i - 1), [est_ii[i][0][0], est_ii[i][1][0]],
                    yerr=[4 * est_ii[i][0][1], 4 * est_ii[i][1][1]], fmt=marker, ms=4, mfc="none",
                    color="#A12A2A", capsize=2)
    a2.hlines([2, 4], [-0.3, 0.7], [0.3, 1.3], color="#1F4E79", label="本文の式")
    a2.hlines(1, -0.4, 1.4, color="gray", linestyle="--", label="ボルツマン")
    a2.set_xticks([0, 1], ["$E q^2$", "$E v^2$"])
    a2.set_ylim(0, 4.6)
    a2.set_ylabel("2次の積率")
    a2.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIGS / "fig08_sim.pdf")
    plt.close(fig)

    # 図: 分数核の道（格子。表示用で、合否には使わない）
    rng = np.random.default_rng(8)
    n = 1000
    dt = 1.0 / n
    dW = rng.standard_normal(n) * np.sqrt(dt)
    t = dt * np.arange(n + 1)
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.1), sharey=True)
    for ax, al in zip(axes, [0.6, 0.8, 1.0]):
        # 各区間の核の2乗平均を重みにする（分散が格子点で厳密になる）
        j = np.arange(1, n + 1)
        w = np.sqrt(((j * dt) ** (2 * al - 1) - ((j - 1) * dt) ** (2 * al - 1)) / ((2 * al - 1) * dt)) / Gamma(al)
        X = np.concatenate([[0.0], np.convolve(w, dW)[:n]])
        ax.plot(t, X, lw=0.7, color="#1F4E79")
        ax.set_title(rf"$\alpha={al}$", fontsize=10)
        ax.set_xlabel("$t$")
    axes[0].set_ylabel("$X_t$")
    fig.tight_layout()
    fig.savefig(FIGS / "fig08_paths.pdf")
    plt.close(fig)
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
