"""第7章の図：1つの細胞の道とスナップショット、寿命の違うレポーター。乱数の種は固定。"""
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import rcParams
from scipy.linalg import expm

rcParams["font.family"] = "MS Gothic"
rcParams["pdf.fonttype"] = 42
rcParams["axes.unicode_minus"] = False

FIGS = pathlib.Path(__file__).resolve().parent.parent / "figs"


def gillespie(rng, k, d, T):
    t, n, ts, ns = 0.0, 0, [0.0], [0]
    while True:
        rate = k + d * n
        t += rng.exponential(1 / rate)
        if t > T:
            break
        n += 1 if rng.random() < k / rate else -1
        ts.append(t)
        ns.append(n)
    ts.append(T)
    ns.append(n)
    return np.array(ts), np.array(ns)


rng = np.random.default_rng(20261226)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.0, 3.2), sharey=True)
tt = np.linspace(0, 6, 200)
ts, ns = gillespie(rng, 20, 1, 6)
a1.step(ts, ns, where="post", color="#1f4e79", lw=1)
for t in (1, 2, 4, 6):
    vals = [gillespie(rng, 20, 1, t)[1][-1] for _ in range(40)]
    a2.plot(t + rng.uniform(-0.15, 0.15, 40), vals, ".", color="#b35c00", ms=5)
for a in (a1, a2):
    a.plot(tt, 20 * (1 - np.exp(-tt)), color="k", lw=1)
    a.set_xlabel("時刻")
a1.set_title("1つの細胞を追う", fontsize=10)
a2.set_title("時刻ごとに別の細胞を壊して数える", fontsize=10)
a1.set_ylabel("分子の数")
fig.tight_layout()
fig.savefig(FIGS / "ch07_intro.pdf")

# 寿命の違うレポーター
th, mu, sig, kap = 1.0, 10.0, 3.0, 1.0
dt, T = 0.02, 20.0
n = int(T / dt)
fig, ax = plt.subplots(figsize=(9.0, 3.0))
t = np.arange(n + 1) * dt


def path(delta, noise_seed):
    A = np.array([[-th, 0.0], [kap, -delta]])
    b = np.array([th * mu, 0.0])
    Phi = expm(A * dt)
    # c と Q は拡大行列の指数関数で厳密に求める
    M = np.zeros((3, 3))
    M[:2, :2] = A
    M[:2, 2] = b
    c = expm(M * dt)[:2, 2]
    Sig = np.diag([sig**2, 0.0])
    H = np.block([[-A, Sig], [np.zeros((2, 2)), A.T]])
    E = expm(H * dt)
    Q = E[2:, 2:].T @ E[:2, 2:]
    Q = (Q + Q.T) / 2
    w, V = np.linalg.eigh(Q)
    L = V @ np.diag(np.sqrt(np.clip(w, 0, None)))
    r = np.random.default_rng(noise_seed)
    z = np.empty((n + 1, 2))
    z[0] = (mu, kap * mu / delta)
    for i in range(n):
        z[i + 1] = Phi @ z[i] + c + L @ r.standard_normal(2)
    return z


zfast = path(10.0, 7)
zslow = path(0.1, 7)
ax.plot(t, zfast[:, 0], color="0.6", lw=0.9, label="潜在過程 X")
ax.plot(t, 10.0 * zfast[:, 1] / kap, color="#1f4e79", lw=1.1, label="寿命が短い (δ=10)")
ax.plot(t, 0.1 * zslow[:, 1] / kap, color="#a12a2a", lw=1.4, label="寿命が長い (δ=0.1)")
ax.set_xlabel("時刻")
ax.legend(fontsize=8, ncol=3, loc="upper center")
ax.set_ylim(0, 20)
fig.tight_layout()
fig.savefig(FIGS / "ch07_reporter.pdf")
print("saved", FIGS)
