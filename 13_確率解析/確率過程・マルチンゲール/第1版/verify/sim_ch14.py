"""第14章の数値実験：周期図と平滑化した周期図。

目的
  定常なOU過程を間隔Δで観測した列（AR(1)）で、周波数λ0=π/4における
  周期図 I_n と、前後を含む2ℓ+1個のフーリエ周波数の平均（ℓ = floor(sqrt(n))）を比べる。
理論値
  f(λ) = v(1-a^2)/(1-2a cos λ + a^2)、a = exp(-θΔ)、v = σ^2/(2θ)（例14.9の離散版、定理14.9）。
  有限のnでの E[I_n] = Σ_{|h|<n} (1-|h|/n) v a^{|h|} cos(λh)（定理14.9の証明の式）。
設定
  θ=1、σ^2=2（v=1）、Δ=0.5、n=256, 1024, 4096、反復数 M=4000、シード 20261401
  （条件ごとに SeedSequence.spawn）。初期値は定常分布 N(0,v) から取る。
合否の基準（結果を見る前に固定した）
  C1 すべてのnで |mean(I_n) - E[I_n]| <= 4 SE。
  C2 すべてのnで SD(I_n)/f(λ0) が [0.9, 1.1] に入る（nを大きくしても散らばりが減らない）。
  C3 平滑化した推定量の相対RMSE（RMSE/f）がnについて単調に減り、n=4096で0.2未満。
  C4 分解能：すべてのnで SE(mean I_n)/f <= 0.02。
失敗条件
  上のどれかが成り立たないとき、非0で終了する。
"""
import pathlib
import sys

import matplotlib
import numpy as np
import scipy
from scipy.signal import lfilter

matplotlib.use("Agg")
import matplotlib.pyplot as plt

THETA, SIG2, DELTA = 1.0, 2.0, 0.5
V = SIG2 / (2 * THETA)
A = np.exp(-THETA * DELTA)
LAM = np.pi / 4
NS, M, SEED = [256, 1024, 4096], 4000, 20261401


def f_true(lam):
    return V * (1 - A**2) / (1 - 2 * A * np.cos(lam) + A**2)


def paths(rng, reps, n):
    x0 = rng.normal(0.0, np.sqrt(V), size=(reps, 1))
    e = rng.normal(0.0, np.sqrt(V * (1 - A**2)), size=(reps, n - 1))
    rest, _ = lfilter([1.0], [1.0, -A], e, axis=1, zi=A * x0)
    return np.concatenate([x0, rest], axis=1)


def periodogram(x):
    return np.abs(np.fft.rfft(x, axis=1)) ** 2 / x.shape[1]


def main() -> int:
    print("python", sys.version.split()[0], "numpy", np.__version__, "scipy", scipy.__version__)
    f0 = f_true(LAM)
    ok, rmse = True, []
    streams = np.random.SeedSequence(SEED).spawn(len(NS) + 1)
    for n, ss in zip(NS, streams):
        rng = np.random.default_rng(ss)
        j, ell = n // 8, int(np.floor(np.sqrt(n)))
        raw, smooth = [], []
        for _ in range(8):  # メモリを抑えるため分けて作る
            I = periodogram(paths(rng, M // 8, n))
            raw.append(I[:, j])
            smooth.append(I[:, j - ell : j + ell + 1].mean(axis=1))
        raw, smooth = np.concatenate(raw), np.concatenate(smooth)
        h = np.arange(1, n)
        exact = V * (1 + 2 * np.sum((1 - h / n) * A**h * np.cos(LAM * h)))
        se = raw.std(ddof=1) / np.sqrt(M)
        z = (raw.mean() - exact) / se
        rel_sd = raw.std(ddof=1) / f0
        r = np.sqrt(np.mean((smooth - f0) ** 2)) / f0
        rmse.append(r)
        c1, c2, c4 = abs(z) <= 4, 0.9 <= rel_sd <= 1.1, se / f0 <= 0.02
        ok &= bool(c1 and c2 and c4)
        print(f"n={n:5d} l={ell:3d} f={f0:.4f} E[I]={exact:.4f} mean={raw.mean():.4f} "
              f"SE={se:.4f} z={z:+.2f} SD/f={rel_sd:.3f} smooth_mean={smooth.mean():.4f} "
              f"relRMSE={r:.3f} C1={c1} C2={c2} C4={c4}")
    c3 = all(a > b for a, b in zip(rmse, rmse[1:])) and rmse[-1] < 0.2
    ok &= c3
    print("C3", c3, "all", ok)

    # 図：1本の道（n=1024）
    n, ell = 1024, 32
    rng = np.random.default_rng(streams[-1])
    I = periodogram(paths(rng, 1, n))[0]
    lam = 2 * np.pi * np.arange(len(I)) / n
    sm = np.array([I[k - ell : k + ell + 1].mean() for k in range(ell, len(I) - ell)])
    plt.rcParams.update({"font.size": 9, "mathtext.fontset": "cm"})
    fig, ax = plt.subplots(figsize=(6.0, 2.7))
    ax.plot(lam[1:], I[1:], ".", ms=2.5, color="0.6", label=r"$I_n(\lambda_j)$")
    ax.plot(lam[ell:-ell], sm, "-", lw=1.3, color="#1F4E79", label=r"$\hat f_{n,\ell}$  $(\ell=32)$")
    ax.plot(lam, f_true(lam), "--", lw=1.3, color="#A12A2A", label=r"$f(\lambda)$")
    ax.set_yscale("log")
    ax.set_ylim(1e-3, 40)
    ax.set_xlim(0, np.pi)
    ax.set_xlabel(r"$\lambda$")
    ax.set_ylabel(r"$I_n(\lambda)$, $\hat f_{n,\ell}(\lambda)$, $f(\lambda)$")
    ax.legend(ncol=3, loc="lower left", frameon=False)
    fig.tight_layout()
    out = pathlib.Path(__file__).resolve().parent.parent / "figs" / "ch14_sim.pdf"
    fig.savefig(out, metadata={"CreationDate": None})
    print("saved figs/ch14_sim.pdf")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
