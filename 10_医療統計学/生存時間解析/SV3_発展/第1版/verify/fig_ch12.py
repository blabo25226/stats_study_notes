"""SV3 第12章の図（ひっくり返る点と境界線、人工の値）を作る。

治療群: 観測の原因別の率 a=0.1（イベント）, b=0.15（打ち切り）。
対照群: a=0.13, b=0.05。時点 t=5。
"""
import math
import pathlib

import matplotlib
import numpy as np
from scipy.optimize import brentq

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

T = 5.0


def s_delta(d, a, b, t=T):
    lam = a + b
    if abs(lam - d * a) < 1e-9:
        return math.exp(-lam * t) * (1 + b * t)
    return math.exp(-lam * t) + b * (math.exp(-d * a * t) - math.exp(-lam * t)) / (lam - d * a)


def s1(d):
    return s_delta(d, 0.1, 0.15)


def s0(d):
    return s_delta(d, 0.13, 0.05)


def solve(target):
    return brentq(lambda d: s1(d) - target, 0, 200)


def main():
    plt.rcParams.update({"font.family": ["Yu Gothic", "MS Gothic"], "pdf.fonttype": 42, "font.size": 9})
    star = solve(s0(1.0))
    print("s0(1)=%.4f s1(1)=%.4f diff=%.4f Delta*=%.3f" % (s0(1), s1(1), s1(1) - s0(1), star))
    print("treat bounds", math.exp(-1.25), 1 - 0.4 * (1 - math.exp(-1.25)))
    for d0 in (0.5, 1, 1.5, 2):
        print("Delta0=%s g=%.3f" % (d0, solve(s0(d0))))
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.2, 2.7))
    d = np.linspace(0, 6, 301)
    ax.plot(d, [s1(x) - s0(1.0) for x in d], color="#1F4E79")
    ax.axhline(0, color="#555555", lw=0.8)
    ax.plot([star], [0], "o", color="#A12A2A")
    ax.annotate("Δ*=%.2f" % star, (star, 0), (star + 0.5, 0.04), arrowprops={"arrowstyle": "->"})
    ax.set_xlabel("治療群の Δ（対照群は Δ=1）")
    ax.set_ylabel("時点5の生存確率の差")
    d0 = np.linspace(0.3, 2.2, 100)
    g = [solve(s0(x)) for x in d0]
    bx.plot(d0, g, color="#1F4E79")
    bx.plot([1], [star], "o", color="#A12A2A")
    bx.text(0.35, max(g) * 0.78, "境界線より上：\n対照群が上回る", fontsize=8)
    bx.text(1.35, min(g) + 0.15, "境界線より下：\n治療群が上回る", fontsize=8)
    bx.set_xlabel("対照群の Δ")
    bx.set_ylabel("治療群の Δ")
    fig.tight_layout()
    fig.savefig(pathlib.Path(__file__).resolve().parent.parent / "figs" / "ch12_tip.pdf")


if __name__ == "__main__":
    main()
