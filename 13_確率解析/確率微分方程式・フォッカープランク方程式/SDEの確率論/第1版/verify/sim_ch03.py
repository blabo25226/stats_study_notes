"""第3章の数値実験：dX = -X^3 dt + dW と OU 過程 dX = -X dt + dW の E g(X_1)。

実行の前に固定した条件（結果を見て変えない）:
  g(y) = 1/(1+y^2)、x = 0, 1, 3, 10, 100, 1000
  刻み h = 1/200 と h/4 = 1/800。同じブラウン運動の道を使う（細かい増分4個の和が粗い増分）
  道の数 M = 200000、乱数の種 20261225（SeedSequence.spawn でまとまりごとに分ける）
  1歩は、ドリフトの厳密な流れ y -> y/sqrt(1+2 h y^2) のあと、雑音の増分を足す
  標準誤差は道ごとの g の標本標準偏差 / sqrt(M)
合格の基準:
  (1) すべての x で |q_h - q_{h/4}| <= 0.01
  (2) |q_{h/4}(1000) - q_{h/4}(100)| <= 0.01
  (3) q_{h/4}(1000) >= 0.049  （理論の下限 0.5 * g(3.03) = 0.0491 の切り下げ）
不合格なら非0で終わる。
"""
import math
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

SEED = 20261225
M = 200_000
CHUNK = 20_000
XS = [0.0, 1.0, 3.0, 10.0, 100.0, 1000.0]
NC, R = 200, 4                      # 粗い歩数、細分の倍率
HERE = pathlib.Path(__file__).resolve().parent
FIGS = HERE.parent / "figs"


def g(y):
    return 1.0 / (1.0 + y * y)


def chunk(ss):
    rng = np.random.default_rng(ss)
    x0 = np.array(XS)[:, None]
    hf, hc = 1.0 / (NC * R), 1.0 / NC
    Xf = np.repeat(x0, CHUNK, axis=1)
    Xc = Xf.copy()
    for _ in range(NC):
        dW = rng.standard_normal((R, CHUNK)) * math.sqrt(hf)
        for j in range(R):
            Xf = Xf / np.sqrt(1.0 + 2.0 * hf * Xf * Xf) + dW[j]
        Xc = Xc / np.sqrt(1.0 + 2.0 * hc * Xc * Xc) + dW.sum(axis=0)
    out = []
    for A in (g(Xc), g(Xf)):
        out.append((A.sum(axis=1), (A * A).sum(axis=1)))
    return out


def ou_value(x):
    """X_1 ~ N(x e^{-1}, (1-e^{-2})/2) の E g（台形則）。"""
    m, s = x * math.exp(-1.0), math.sqrt((1 - math.exp(-2.0)) / 2)
    z = np.linspace(-10, 10, 4001)
    w = np.exp(-z * z / 2) / math.sqrt(2 * math.pi)
    y = g(m + s * z) * w
    return float(np.sum((y[1:] + y[:-1]) * np.diff(z)) / 2)


def main():
    seeds = np.random.SeedSequence(SEED).spawn(M // CHUNK)
    with ProcessPoolExecutor(max_workers=10) as ex:
        res = list(ex.map(chunk, seeds))
    q, se = [], []
    for k in range(2):
        s1 = sum(r[k][0] for r in res)
        s2 = sum(r[k][1] for r in res)
        mean = s1 / M
        var = (s2 - M * mean * mean) / (M - 1)
        q.append(mean)
        se.append(np.sqrt(var / M))
    ou = [ou_value(x) for x in XS]
    ok = True
    for i, x in enumerate(XS):
        d = abs(q[0][i] - q[1][i])
        print(f"x={x:7g} q_h={q[0][i]:.4f} q_h4={q[1][i]:.4f} se={se[1][i]:.5f} ci95={1.96 * se[1][i]:.5f} diff={d:.5f} ou={ou[i]:.6f}")
        ok &= d <= 0.01
    ok &= abs(q[1][5] - q[1][4]) <= 0.01
    ok &= q[1][5] >= 0.049
    FIGS.mkdir(exist_ok=True)
    rows = [f"{int(x)} & {q[0][i]:.4f} & {q[1][i]:.4f} & {1.96 * se[1][i]:.4f} & {ou[i]:.4f} \\\\"
            for i, x in enumerate(XS)]
    BS = chr(92)
    head = [BS + "begin{tabular}{rcccc}", BS + "toprule",
            "$x$ & $q_h$ & $q_{h/4}$ & 95\\%半幅（$q_{h/4}$） & OU過程の値 " + BS * 2, BS + "midrule"]
    tail = [BS + "bottomrule", BS + "end{tabular}"]
    (FIGS / "ch03_table.tex").write_text("\n".join(head + rows + tail) + "\n", encoding="utf-8")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.6, 3.2))
    xp = np.array(XS) + 1
    ax.plot(xp, q[1], "o-", color="#1F4E79", label=r"$dX=-X^3dt+dW$")
    xx = np.concatenate([[0.0], np.logspace(-2, 3, 200)])
    ax.plot(xx + 1, [ou_value(v) for v in xx], "--", color="#B35C00", label=r"$dX=-X\,dt+dW$")
    ax.set_xscale("log")
    ax.set_xlabel(r"$x+1$")
    ax.set_ylabel(r"$E\,g(X_1^x)$")
    ax.set_ylim(0, 0.8)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIGS / "ch03_semigroup.pdf", metadata={"CreationDate": None})
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
