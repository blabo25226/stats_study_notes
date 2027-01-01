"""第2章の数値実験：線形出生死滅過程の平均と分散の確認と、図 figs/ch02_bd.pdf。

実行前に固定した条件（結果を見て変えない）:
  モデル    線形出生死滅過程、n0=10、t=1。母数は (lam, mu) = (1, 0.5) と (2, 1.5)
  方法      ギレスピーの直接法を反復の方向にベクトル化
  反復数    1つの種につき 20000 回。独立な種 3 個: 101, 202, 303
  比較対象  本文の式 E=n0 e^{rt}、Var=n0 (lam+mu) e^{rt}(e^{rt}-1)/r
  合否      各組・各種で |標本平均-E| <= 4 SE_mean かつ |標本分散-Var| <= 4 SE_var
            SE_mean = sqrt(s2/M)、SE_var = sqrt((m4 - s2^2)/M)（M は反復数）
  失敗条件  1つでも基準を超えたら非0で終了する。種や反復数を変えて通し直さない
"""
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

FIG = pathlib.Path(__file__).resolve().parent.parent / "figs" / "ch02_bd.pdf"
M, N0, TEND = 20000, 10, 1.0
SEEDS = (101, 202, 303)
PARAMS = ((1.0, 0.5), (2.0, 1.5))


def simulate(lam, mu, seed):
    rng = np.random.default_rng(seed)
    n = np.full(M, N0, dtype=np.int64)
    t = np.zeros(M)
    idx = np.arange(M)
    while idx.size:
        k = n[idx]
        total = (lam + mu) * k
        dt = rng.exponential(1.0, idx.size) / total
        new_t = t[idx] + dt
        go = new_t <= TEND
        sel = idx[go]
        birth = rng.random(sel.size) < lam / (lam + mu)
        n[sel] += np.where(birth, 1, -1)
        t[sel] = new_t[go]
        idx = sel[n[sel] > 0]
    return n


ok = True
samples = {}
for lam, mu in PARAMS:
    r = lam - mu
    mean_t = N0 * np.exp(r * TEND)
    var_t = N0 * (lam + mu) * np.exp(r * TEND) * (np.exp(r * TEND) - 1) / r
    for seed in SEEDS:
        x = simulate(lam, mu, seed)
        m, s2 = x.mean(), x.var(ddof=1)
        m4 = ((x - m) ** 4).mean()
        se_m, se_v = np.sqrt(s2 / M), np.sqrt((m4 - s2**2) / M)
        zm, zv = (m - mean_t) / se_m, (s2 - var_t) / se_v
        passed = abs(zm) <= 4 and abs(zv) <= 4
        ok &= passed
        print(f"lam={lam} mu={mu} seed={seed}: mean {m:.3f} (theory {mean_t:.3f}, z={zm:+.2f}) "
              f"var {s2:.2f} (theory {var_t:.2f}, z={zv:+.2f}) {'pass' if passed else 'FAIL'}")
        print(f"  SE_mean={se_m:.3f} SE_var={se_v:.3f}")
        if seed == SEEDS[0]:
            samples[(lam, mu)] = x

plt.rcParams.update({"font.family": "Yu Gothic", "pdf.fonttype": 42, "font.size": 9})
fig, ax = plt.subplots(figsize=(5.6, 2.6))
bins = np.arange(-0.5, 61.5, 2)
for (lam, mu), col in zip(PARAMS, ("#1F4E79", "#B35C00")):
    ax.hist(samples[(lam, mu)], bins=bins, histtype="step", lw=1.5, color=col, density=True,
            label=rf"$(\lambda,\mu)=({lam},{mu})$")
ax.set_xlabel("時刻1の個体数")
ax.set_ylabel("相対度数／階級の幅")
ax.legend(fontsize=8)
fig.tight_layout()
FIG.parent.mkdir(exist_ok=True)
fig.savefig(FIG)
sys.exit(0 if ok else 1)
