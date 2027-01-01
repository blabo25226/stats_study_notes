"""第3章の数値実験：輪の上の D(x) = 1 + 0.8 sin x、U = 0 で、3つの解法の定常分布を比べる。

結果を見る前に固定した条件
- 出発点は全部 x = pi/2、終了時刻 T = 20、刻み h = 0.002、道の本数 N = 20000。
- シードは 20261301, 20261302, 20261303（方法ごとに SeedSequence で分ける）。
- 観測量は E sin X。理論値：(A) D' を入れたオイラー・丸山法は 0、
  (B) D' を忘れたオイラー・丸山法は (sqrt(1-c^2)-1)/c = -0.5、
  (C) ホイン法（ストラトノビッチ型）は D^(-1/2) の密度での値（数値積分）。
- 合否：9個の比較の各々で |平均 - 理論値| <= 3.5 SE + 0.005。
  さらに (B) は 0 から 10 SE 以上離れること。
- 許容の 0.005 は時間刻みの偏りの分。どれかが外れたら不合格（終了コード 1）。
- 失敗条件の試行（合否には含めない）：刻みを粗くした h = 0.5、シード 20261301 で
  3つの方法を1回ずつ実行し、理論値からのずれを表示する。
"""
import multiprocessing as mp
import pathlib
import platform
import sys

import numpy as np

C = 0.8
H = 0.002
T = 20.0
N = 20000
H_COARSE = 0.5
SEEDS = [20261301, 20261302, 20261303]
METHODS = ["A", "B", "C"]


def D(x):
    return 1.0 + C * np.sin(x)


def theory(method):
    if method == "A":
        return 0.0
    if method == "B":
        return (np.sqrt(1 - C**2) - 1) / C
    x = np.linspace(0, 2 * np.pi, 20000, endpoint=False)
    w = D(x) ** -0.5
    return float(np.sum(np.sin(x) * w) / np.sum(w))


def run(job):
    method, seed, h = job
    rng = np.random.default_rng(np.random.SeedSequence([seed, METHODS.index(method)]))
    x = np.full(N, np.pi / 2)
    for _ in range(int(round(T / h))):
        dW = np.sqrt(h) * rng.standard_normal(N)
        if method == "C":
            s0 = np.sqrt(2 * D(x))
            pred = x + s0 * dW
            x = x + 0.5 * (s0 + np.sqrt(2 * D(pred))) * dW
        else:
            drift = C * np.cos(x) * h if method == "A" else 0.0
            x = x + drift + np.sqrt(2 * D(x)) * dW
    s = np.sin(x)
    return method, seed, float(s.mean()), float(s.std(ddof=1) / np.sqrt(N)), np.mod(x, 2 * np.pi)


def main():
    print(f"Python {platform.python_version()}, NumPy {np.__version__}")
    jobs = [(m, s, H) for m in METHODS for s in SEEDS]
    with mp.Pool(min(len(jobs), mp.cpu_count())) as pool:
        out = pool.map(run, jobs)
    ok = True
    for m, seed, mean, se, _ in out:
        th = theory(m)
        passed = abs(mean - th) <= 3.5 * se + 0.005
        if m == "B":
            passed = passed and abs(mean) >= 10 * se
        ok = ok and passed
        print(f"{m} seed={seed} theory={th:+.4f} mean={mean:+.4f} se={se:.4f} {'PASS' if passed else 'FAIL'}")

    for m in METHODS:
        _, _, mean, se, _ = run((m, SEEDS[0], H_COARSE))
        print(f"coarse h={H_COARSE} {m} theory={theory(m):+.4f} mean={mean:+.4f} se={se:.4f} "
              f"diff/se={(mean - theory(m)) / se:+.1f}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    matplotlib.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "sans-serif"]
    fig, axes = plt.subplots(1, 3, figsize=(8.2, 2.5), sharey=True)
    xs = np.linspace(0, 2 * np.pi, 400)
    titles = {"A": "(A) D' を入れる", "B": "(B) D' を忘れる", "C": "(C) ホイン法"}
    power = {"A": 0.0, "B": -1.0, "C": -0.5}
    first = {m: x for m, seed, _, _, x in out if seed == SEEDS[0]}
    for ax, m in zip(axes, METHODS):
        w = D(xs) ** power[m]
        w = w / (np.mean(w[:-1]) * 2 * np.pi)
        ax.hist(first[m], bins=30, range=(0, 2 * np.pi), density=True, color="#9db9d5")
        ax.plot(xs, w, color="#a12a2a", lw=1.6)
        ax.set_title(titles[m], fontsize=10)
        ax.set_xlabel("x")
        ax.set_xticks([0, np.pi, 2 * np.pi], ["0", "π", "2π"])
    axes[0].set_ylabel("密度")
    fig.tight_layout()
    fig.savefig(pathlib.Path(__file__).resolve().parents[1] / "figs" / "fig03_hist.pdf")
    print("ALL PASS" if ok else "SOME FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
