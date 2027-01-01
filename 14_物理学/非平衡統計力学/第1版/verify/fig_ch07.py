"""第7章の図。ch07_same.pdf: 平衡の1本の記録、その時間相関、力を切ったあとの応答。ch07_violation.pdf: 駆動した輪の応答と平衡の公式。"""
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from scipy.linalg import expm

from sim_ch07 import A, canon, qmat

FIGS = pathlib.Path(__file__).resolve().parent.parent / "figs"
for name in ("Yu Gothic", "MS Gothic", "Meiryo"):
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42, "axes.unicode_minus": False})


def path(rng, q, x0, t_end):
    rate = -np.diag(q)
    ts, xs = [0.0], [x0]
    while ts[-1] < t_end:
        x = xs[-1]
        p = q[x].copy()
        p[x] = 0
        ts.append(ts[-1] + rng.exponential(1 / rate[x]))
        xs.append(rng.choice(3, p=p / p.sum()))
    return np.array(ts), np.array(xs)


def same():
    rng = np.random.default_rng(7)
    q = qmat(0.0)
    ts, xs = path(rng, q, 0, 60000.0)
    dt = 0.05
    grid = np.arange(0, 60000.0, dt)
    a = A[xs[np.searchsorted(ts, grid, side="right") - 1]]
    d = a - a.mean()
    lags = np.arange(0.0, 5.01, 0.4)
    c = np.array([np.mean(d[int(round(l / dt)):] * d[:len(d) - int(round(l / dt))]) for l in lags])
    f = 0.05
    t = np.linspace(0, 5, 200)
    pf = canon(f)
    resp = np.array([(pf @ expm(s * q) @ A - canon() @ A) / f for s in t])
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.4))
    n = int(40 / dt)
    ax[0].step(grid[:n], a[:n], where="post", lw=0.8, color="0.2")
    ax[0].set_xlabel("時刻 (s)")
    ax[0].set_ylabel("A の値（勝手な揺れ）")
    ax[0].set_yticks([0, 1, 2])
    ax[1].plot(t, resp, color="C3", label="力を切った後の平均 / βf")
    ax[1].plot(lags, c, "o", ms=4, color="C0", label="記録から求めた相関")
    ax[1].set_xlabel("時間差 t (s)")
    ax[1].set_ylabel("相関 C(t)（A は無次元）")
    ax[1].legend(frameon=False)
    ax[1].set_ylim(0, None)
    fig.tight_layout()
    fig.savefig(FIGS / "ch07_same.pdf")


def violation():
    kp, km = 10.0, 1.0
    a, b = 1.5 * (kp + km), np.sqrt(3) / 2 * (kp - km)
    t = np.linspace(0, 0.5, 400)
    true = (kp + km) / 3 * np.exp(-a * t) * np.cos(b * t)
    eq = 2 / 9 * np.exp(-a * t) * (a * np.cos(b * t) + b * np.sin(b * t))
    fig, ax = plt.subplots(figsize=(4.3, 2.4))
    ax.plot(t, true, color="C0", label=r"実際の応答 $\phi_{00}$")
    ax.plot(t, eq, "--", color="C3", label=r"平衡の公式 $-\beta\,dC_{00}/dt$")
    ax.axhline(0, color="0.6", lw=0.5)
    ax.set_xlabel("時間 (s)")
    ax.set_ylabel(r"応答 $\phi_{00}$ (1/s)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIGS / "ch07_violation.pdf")


if __name__ == "__main__":
    same()
    violation()
    print("figs written")
