"""第6章の数値実験。二重井戸の陽的オイラー法の発散と、演習 C1 の爆発確率。

実行前に固定した設定と合否の基準（結果を見た後に変えない）:
  乱数: numpy.random.default_rng(SeedSequence(20261225).spawn)
  実験A（図の左）: dX=(X-X^3)dt+0.5dW, X0=1, h=2^-8, T=100 の道3本。合否なし。
  実験B（図の右）: 同じ式で X0=3, T=4, 道 20000 本, h=2^-k (k=1..6)。|X|>1e6 を発散とする。
      合格: h=1/2 で割合>=0.99、h<=1/16 で割合=0。h=1/4 は X0=3 が境目なので基準なし。
  実験C: A=∫0^60 exp(W_s - s/2) ds（台形和, 刻み 0.01, 道 40000 本）で P(A>1/x), x=0.5。
      理論値 1-exp(-2x)（演習 C1）。合格: |推定-理論| <= 3*標準誤差 + 0.01。
"""
import json
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
SIG = 0.5
ss = np.random.SeedSequence(20261225).spawn(3)


def step(x, h, dw):
    return x + (x - x**3) * h + SIG * dw


def exp_a():
    rng = np.random.default_rng(ss[0])
    h, T = 2.0**-8, 100.0
    n = int(T / h)
    x = np.ones(3)
    path = np.empty((n + 1, 3))
    path[0] = x
    dw = rng.standard_normal((n, 3)) * np.sqrt(h)
    for i in range(n):
        x = step(x, h, dw[i])
        path[i + 1] = x
    return np.arange(n + 1) * h, path


def exp_b():
    res = []
    M, T = 20000, 4.0
    children = ss[1].spawn(6)
    for k, child in zip(range(1, 7), children):
        rng = np.random.default_rng(child)
        h = 2.0**-k
        x = np.full(M, 3.0)
        dead = np.zeros(M, bool)
        for _ in range(int(T / h)):
            x = step(x, h, rng.standard_normal(M) * np.sqrt(h))
            dead |= np.abs(x) > 1e6
            x[dead] = 0.0  # 発散した道は以後計算しない
        p = dead.mean()
        res.append({"h": h, "frac": float(p), "se": float(np.sqrt(p * (1 - p) / M))})
    return res


def exp_c(x0=0.5):
    rng = np.random.default_rng(ss[2])
    M, h, T = 40000, 0.01, 60.0
    w = np.zeros(M)
    A = np.zeros(M)
    prev = np.ones(M)
    for i in range(1, int(round(T / h)) + 1):
        w += rng.standard_normal(M) * np.sqrt(h)
        cur = np.exp(w - i * h / 2)
        A += 0.5 * h * (prev + cur)
        prev = cur
    p = float((A > 1 / x0).mean())
    return {"x": x0, "p": p, "se": float(np.sqrt(p * (1 - p) / M)), "theory": float(1 - np.exp(-2 * x0))}


def main():
    # 図の文字は日本語。和文フォントがなければ止める
    names = {f.name for f in font_manager.fontManager.ttflist}
    jp = next(n for n in ("Yu Gothic", "MS Gothic", "Meiryo", "IPAexGothic", "Noto Sans CJK JP") if n in names)
    plt.rcParams.update({"font.family": jp, "pdf.fonttype": 42, "axes.unicode_minus": False})
    t, path = exp_a()
    b = exp_b()
    c = exp_c()
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
    for j in range(3):
        ax[0].plot(t, path[:, j], lw=0.5)
    ax[0].set_xlabel("t")
    ax[0].set_ylabel("X")
    ax[1].plot([r["h"] for r in b], [r["frac"] for r in b], "o-")
    ax[1].set_xscale("log", base=2)
    ax[1].set_xlabel("刻み幅 h")
    ax[1].set_ylabel("発散した道の割合")
    fig.tight_layout()
    fig.savefig(HERE.parent / "figs" / "ch06_sim.pdf")
    checks = {
        "h=1/2 frac>=0.99": b[0]["frac"] >= 0.99,
        "h<=1/16 frac=0": all(r["frac"] == 0 for r in b if r["h"] <= 1 / 16),
        "C": abs(c["p"] - c["theory"]) <= 3 * c["se"] + 0.01,
    }
    out = {"B": b, "C": c, "A_range": [float(path.min()), float(path.max())], "checks": checks}
    (HERE / "sim_ch06_result.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out))
    if not all(checks.values()):
        sys.exit(1)


if __name__ == "__main__":
    main()
