"""MB2 第1章の数値実験と図 figs/ch01_paths.pdf。

合否の基準（実行前に固定。結果を見て変えない）
  シード: SeedSequence(20261226).spawn(3) の3本。基準は3本それぞれに別々に当てる。
  モデル: mRNA の数（合成 k=2 /分、分解 1分子あたり d=0.2 /分）、3状態の輪（右回り 3,2,1、左回り 1,1,1 /分）。
  比べる量（シードごとに5個、合計 K=15 個）:
    (a) 時刻5分の mRNA の数の平均（細胞 M=100000 個、0個から出発）
    (b) 同じ標本で、数が5以下の細胞の割合
    (c) 長い道（200本、定常分布から出発、長さ400分）で、数が9以下である時間の割合
    (d) 同じ道で、ジャンプの直前の数が9以下である回数の割合
    (e) 輪の正味の流れ（1→2 の回数 − 2→1 の回数）/時間（200本、長さ400分）
  合格: |推定値-理論値| <= z*SE（z は両側確率 0.005/K の正規分位点）かつ SE <= 0.02*|理論値|。
  (c)(d)(e) の SE は、独立な200本の道ごとの値の標準偏差/sqrt(200)（(c)(d) は道ごとの比の平均）。
  失敗条件（誤った公式を退けられること）: (d) の推定値と時間の割合の理論値の差が 10*SE を超える。
"""
import math
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy
from scipy.stats import norm, poisson

SEED = 20261226
K = 15
Z = norm.ppf(1 - 0.005 / K / 2)
k, d = 2.0, 0.2
lam = k / d
RING_A = np.array([3.0, 2.0, 1.0])  # 1->2, 2->3, 3->1
RING_B = np.array([1.0, 1.0, 1.0])  # 2->1, 3->2, 1->3


def snapshot(rng, M, T):
    x = np.zeros(M, dtype=np.int64)
    t = np.zeros(M)
    idx = np.arange(M)
    while idx.size:
        total = k + d * x[idx]
        t[idx] += rng.exponential(size=idx.size) / total
        keep = t[idx] <= T
        idx, total = idx[keep], total[keep]
        up = rng.random(idx.size) * total < k
        x[idx] += np.where(up, 1, -1)
    return x


def long_paths(rng, R, T):
    x = rng.poisson(lam, size=R)
    t = np.zeros(R)
    time_low = np.zeros(R)
    n_low = np.zeros(R)
    n_all = np.zeros(R)
    idx = np.arange(R)
    while idx.size:
        total = k + d * x[idx]
        h = rng.exponential(size=idx.size) / total
        low = x[idx] <= 9
        go = t[idx] + h <= T
        time_low[idx] += low * np.minimum(h, T - t[idx])
        t[idx] += h
        g = idx[go]
        n_all[g] += 1
        n_low[g] += low[go]
        up = rng.random(g.size) * total[go] < k
        x[g] += np.where(up, 1, -1)
        idx = g
    return time_low / T, n_low / n_all


def ring_flux(rng, R, T):
    # 定常分布 (4,7,9)/20 から出発する
    s = rng.choice(3, size=R, p=np.array([4, 7, 9]) / 20)
    t = np.zeros(R)
    net = np.zeros(R)
    idx = np.arange(R)
    while idx.size:
        si = s[idx]
        fwd = RING_A[si]
        bwd = RING_B[(si - 1) % 3]
        total = fwd + bwd
        t[idx] += rng.exponential(size=idx.size) / total
        keep = t[idx] <= T
        idx, si, fwd, total = idx[keep], si[keep], fwd[keep], total[keep]
        right = rng.random(idx.size) * total < fwd
        new = np.where(right, (si + 1) % 3, (si - 1) % 3)
        net[idx] += ((si == 0) & (new == 1)).astype(float) - ((si == 1) & (new == 0)).astype(float)
        s[idx] = new
    return net / T


def main():
    print("Python", sys.version.split()[0], "NumPy", np.__version__, "SciPy", scipy.__version__)
    n = np.arange(200)
    pi = poisson.pmf(n, lam)
    rho = pi * (k + d * n) / (2 * k)
    m5 = lam * (1 - math.exp(-d * 5))
    theory = {"a": m5, "b": poisson.cdf(5, m5), "c": pi[:10].sum(), "d": rho[:10].sum(), "e": 0.25}
    print("theory", {key: round(float(v), 5) for key, v in theory.items()}, "z", round(float(Z), 3))
    ok_all = True
    zmax = 0.0
    for i, ss in enumerate(np.random.SeedSequence(SEED).spawn(3)):
        r1, r2, r3 = (np.random.default_rng(s) for s in ss.spawn(3))
        M = 100_000
        x = snapshot(r1, M, 5.0)
        tf, ef = long_paths(r2, 200, 400.0)
        fl = ring_flux(r3, 200, 400.0)
        est = {
            "a": (x.mean(), x.std(ddof=1) / math.sqrt(M)),
            "b": ((x <= 5).mean(), (x <= 5).std(ddof=1) / math.sqrt(M)),
            "c": (tf.mean(), tf.std(ddof=1) / math.sqrt(tf.size)),
            "d": (ef.mean(), ef.std(ddof=1) / math.sqrt(ef.size)),
            "e": (fl.mean(), fl.std(ddof=1) / math.sqrt(fl.size)),
        }
        for key, (v, se) in est.items():
            zz = (v - theory[key]) / se
            passed = abs(zz) <= Z and se <= 0.02 * abs(theory[key])
            ok_all &= passed
            zmax = max(zmax, abs(zz))
            print(f"seed{i} ({key}) est={v:.5f} se={se:.5f} z={zz:+.2f} {'ok' if passed else 'NG'}")
        v, se = est["d"]
        gap = (v - theory["c"]) / se
        print(f"seed{i} (失敗条件) ジャンプ前の頻度と時間の割合の差 = {gap:.1f} SE")
        ok_all &= abs(gap) > 10
    print(f"max |z| = {zmax:.2f}（3 以下なら、3倍基準でも合格）")
    figure()
    if not ok_all:
        raise SystemExit("不合格の項目がある")
    print("すべて合格")


def figure():
    rng = np.random.default_rng(np.random.SeedSequence(SEED + 1))
    T = 30.0
    t, x, ts, xs = 0.0, 0, [0.0], [0]
    while True:
        total = k + d * x
        t += rng.exponential() / total
        if t > T:
            break
        x += 1 if rng.random() * total < k else -1
        ts.append(t)
        xs.append(x)
    ts.append(T)
    xs.append(xs[-1])
    grid = np.linspace(0, T, 31)
    M = 1000
    # 1000 個の細胞を同時に進め、grid の時刻で数を記録する
    state = np.zeros(M, dtype=np.int64)
    clock = np.zeros(M)
    rec = [state.copy()]
    pending = rng.exponential(size=M) / k
    for g in grid[1:]:
        while True:
            act = np.nonzero(pending <= g)[0]
            if not act.size:
                break
            total = k + d * state[act]
            up = rng.random(act.size) * total < k
            state[act] += np.where(up, 1, -1)
            clock[act] = pending[act]
            pending[act] = clock[act] + rng.exponential(size=act.size) / (k + d * state[act])
        rec.append(state.copy())
    rec = np.array(rec)
    fine = np.linspace(0, T, 200)
    mt = lam * (1 - np.exp(-d * fine))
    plt.rcParams["font.family"] = "Yu Gothic"
    fig, ax = plt.subplots(1, 2, figsize=(7.4, 2.7))
    ax[0].step(ts, xs, where="post", color="#1F4E79", lw=1.2)
    ax[0].set_xlabel("時間（分）")
    ax[0].set_ylabel("1つの細胞のmRNAの数")
    for label, mask, th, col, mk in [
        ("5個以下", rec <= 5, poisson.cdf(5, mt), "#A12A2A", "o"),
        ("11個以上", rec >= 11, poisson.sf(10, mt), "#2E6B30", "s"),
    ]:
        ax[1].plot(grid, mask.mean(axis=1), mk, color=col, ms=3.5, label=label + "（1000細胞）")
        ax[1].plot(fine, th, color=col, lw=1.0)
    ax[1].set_xlabel("時間（分）")
    ax[1].set_ylabel("細胞の割合")
    ax[1].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    out = pathlib.Path(__file__).resolve().parents[1] / "figs" / "ch01_paths.pdf"
    fig.savefig(out)
    print("figure:", out.name)


if __name__ == "__main__":
    main()
