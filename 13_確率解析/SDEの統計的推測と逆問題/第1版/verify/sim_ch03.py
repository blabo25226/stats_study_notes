"""第3章の数値実験（E2 と仮定を外した設定）。

目的: OU過程でオイラー擬似尤度推定量の極限（Δ固定）を確かめる。比較値は本文の定理（Δ固定の極限）。
生成: 定常な初期値から厳密な遷移 X_{i+1}=φX_i+η（離散化誤差なし）。
シード: SeedSequence(20261227)（実行前に固定）。並列の代わりに spawn で条件ごとに独立な流れを作る。

E2 の合否基準（実行前に固定。4つの推定値すべてで）:
  (1) 相対誤差 <= 3%（設計の失敗条件）
  (2) |推定-理論| <= 3.23 SE（4比較、両側 0.005/4）
  (3) SE <= 0.02*理論値
  SE: theta は sqrt((1-φ^2)/n)/Δ、s は s*sqrt(2/n)

追加（仮定を外す・条件を破る設定。実行前に固定）:
  (A) Δの固定を外す: T=5 固定、n=1000 と 10000、反復400。theta_hat の標準偏差が
      n を10倍にしても 0.5倍より小さくならなければ「一致しない」側の記録とする。
  (B) nΔ^2=4: n=10000, Δ=0.02、反復2000。sqrt(n)(s_hat-1) の平均が sqrt(n)(s*-1) から 3 SE 以内。

最後に、本文の表と段落に書いた値（シード固定の再現値）と一致することを assert する。
図の縦棒は点推定の ±2SE。
"""
import pathlib
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from scipy.signal import lfilter

SEED = 20261227
HERE = pathlib.Path(__file__).resolve().parent
FIG = HERE.parent / "figs" / "ch03_bias.pdf"


def path(rng, theta, sigma, dt, n, reps=1):
    phi = np.exp(-theta * dt)
    v = sigma**2 / (2 * theta)
    x0 = rng.normal(0, np.sqrt(v), size=(reps, 1))
    eta = rng.normal(0, np.sqrt(v * (1 - phi**2)), size=(reps, n))
    x, _ = lfilter([1.0], [1.0, -phi], eta, axis=1, zi=phi * x0)
    return np.concatenate([x0, x], axis=1)


def euler(x, dt):
    a, b = x[:, :-1], x[:, 1:]
    n = a.shape[1]
    phi = (a * b).sum(1) / (a * a).sum(1)
    res = ((b - phi[:, None] * a) ** 2).sum(1)
    return (1 - phi) / dt, res / (n * dt)


def main():
    print("numpy", np.__version__, "seed", SEED)
    streams = [np.random.default_rng(s) for s in np.random.SeedSequence(SEED).spawn(5)]
    n = 400_000
    ok = True
    points = []
    for rng, dt in zip(streams[:2], (0.5, 0.1)):
        th, s = euler(path(rng, 1.0, 1.0, dt, n), dt)
        phi = np.exp(-dt)
        tstar, sstar = (1 - phi) / dt, (1 - phi**2) / (2 * dt)
        for name, est, m, se in (("theta", th[0], tstar, np.sqrt((1 - phi**2) / n) / dt),
                                 ("s", s[0], sstar, sstar * np.sqrt(2 / n))):
            c = (abs(est / m - 1) <= 0.03, abs(est - m) <= 3.23 * se, se <= 0.02 * m)
            ok &= all(c)
            print(f"E2 dt={dt} {name}: theory={m:.4f} est={est:.4f} se={se:.5f} z={(est-m)/se:+.2f} pass={c}")
        points.append((dt, th[0], s[0]))
    sds = []
    for rng, m in zip(streams[2:4], (1000, 10000)):
        th, _ = euler(path(rng, 1.0, 1.0, 5.0 / m, m, reps=400), 5.0 / m)
        sds.append(th.std(ddof=1))
        print(f"(A) T=5 n={m}: mean={th.mean():.3f} sd={th.std(ddof=1):.3f}")
    a_ok = sds[1] >= 0.5 * sds[0]
    print("(A) sd does not halve:", a_ok)
    assert np.allclose(sds, [0.86, 0.93], atol=5e-3), sds
    nb, dt = 10000, 0.02
    _, s = euler(path(streams[4], 1.0, 1.0, dt, nb, reps=2000), dt)
    z = np.sqrt(nb) * (s - 1)
    pred = np.sqrt(nb) * ((1 - np.exp(-2 * dt)) / (2 * dt) - 1)
    se = z.std(ddof=1) / np.sqrt(len(z))
    b_ok = abs(z.mean() - pred) <= 3 * se
    print(f"(B) mean={z.mean():.4f} pred={pred:.4f} se={se:.4f} var={z.var(ddof=1):.3f} pass={b_ok}")

    assert abs(z.mean() + 1.976) < 5e-4 and abs(pred + 1.974) < 5e-4 and abs(se - 0.031) < 5e-4
    # 本文の表: (Δ, 量) ごとの 理論値, 推定値, SE, 差/SE
    table = {(0.5, 0): (0.7869, 0.7893, 0.0025, 0.92), (0.5, 1): (0.6321, 0.6320, 0.0014, -0.08),
             (0.1, 0): (0.9516, 0.9381, 0.0067, -2.01), (0.1, 1): (0.9063, 0.9025, 0.0020, -1.92)}
    ses = {}
    for dt_, th_, s_ in points:
        phi = np.exp(-dt_)
        tstar, sstar = (1 - phi) / dt_, (1 - phi**2) / (2 * dt_)
        ses[dt_] = (np.sqrt((1 - phi**2) / n) / dt_, sstar * np.sqrt(2 / n))
        for k, (m, est) in enumerate(((tstar, th_), (sstar, s_))):
            got = (m, est, ses[dt_][k], (est - m) / ses[dt_][k])
            for g, t, tol in zip(got, table[(dt_, k)], (5e-5, 5e-5, 5e-5, 5e-3)):
                assert abs(g - t) <= tol, (dt_, k, got)
    print("text values match")

    font = subprocess.run(["kpsewhich", "ipaexg.ttf"], capture_output=True, text=True, check=True).stdout.strip()
    font_manager.fontManager.addfont(font)
    plt.rcParams["font.family"] = font_manager.FontProperties(fname=font).get_name()
    plt.rcParams["pdf.fonttype"] = 42
    d = np.linspace(1e-3, 0.6, 300)
    phi = np.exp(-d)
    fig, ax = plt.subplots(1, 2, figsize=(9.0, 3.0))
    ax[0].plot(d, (1 - phi) / d, label="オイラー推定量")
    ax[0].plot(d, (1 - np.sqrt(2 * phi - 1)) / d, "--", label="2次の式")
    ax[0].set_ylabel(r"$\hat\theta$ の極限")
    ax[1].plot(d, (1 - phi**2) / (2 * d), label="オイラー推定量")
    zk = 1 - np.sqrt(2 * phi - 1)
    ax[1].plot(d, (1 - phi**2) / (2 * d * (1 - zk)), "--", label="2次の式")
    ax[1].set_ylabel(r"$\hat s$ の極限")
    for dt_, th_, s_ in points:
        lab = "実験E2（±2SE）" if dt_ == points[0][0] else None
        ax[0].errorbar(dt_, th_, yerr=2 * ses[dt_][0], fmt="ko", ms=4, capsize=3, label=lab)
        ax[1].errorbar(dt_, s_, yerr=2 * ses[dt_][1], fmt="ko", ms=4, capsize=3, label=lab)
    for a in ax:
        a.axhline(1.0, color="gray", lw=0.8)
        a.set_xlabel(r"$\Delta$")
        a.legend()
    fig.tight_layout()
    FIG.parent.mkdir(exist_ok=True)
    fig.savefig(FIG)
    print("wrote figure")
    if not (ok and a_ok and b_ok):
        sys.exit(1)


if __name__ == "__main__":
    main()
