"""第2章の数値実験: dX = X^3 dt + dW (X0 = 0) で質量 S(t) = P(zeta > t) が減る様子。

次の設定と合否の基準は、結果を見る前に書いて固定した。
- 参照値: 後退方程式 u_t = u''/2 + x^3 u' を [-R, R] で u(+-R)=0 として
  クランク・ニコルソン法で解いた u(t,0) = P(tau_R > t)。R=5, dx=0.005, dt=0.001。
- 模擬実験A（適応刻み）: h = h0 / max(1, x^2) のオイラー・丸山法で |x|>R になる時刻を記録する。
  h0 = 0.01, 0.0025 の2段階。反復数 M = 100000。シード 20261226 から SeedSequence で分ける。
  観測時刻 t = 0.5, 1, 2, 4。標準誤差 SE = sqrt(S(1-S)/M)。
- 合否: h0 = 0.0025 の4時刻すべてで |推定値 - 参照値| <= 3.1*SE + 0.01（0.01 は離散化の許容）、
  かつ SE <= 0.002。
- 模擬実験B（固定刻み、合否には使わない）: h = 0.1, 0.025, 0.00625。
  (i) |x|>R になったら止める数え方と、(ii) しきい値を置かず浮動小数点数が有限かで数える数え方を記録する。
失敗条件を満たせば非0で終わる。図は figs/ch02_mass.pdf に保存する。
"""
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import scipy
import scipy.sparse as sp
from scipy.sparse.linalg import splu

SEED = 20261226
R = 5.0
M = 100_000
TIMES = [0.5, 1.0, 2.0, 4.0]
ROOT = pathlib.Path(__file__).resolve().parent.parent


def reference(R=R, dx=0.005, dt=0.001, T=4.0):
    n = int(round(2 * R / dx)) - 1
    x = -R + dx * np.arange(1, n + 1)
    lo = 0.5 / dx**2 - x**3 / (2 * dx)
    di = -1.0 / dx**2 * np.ones(n)
    up = 0.5 / dx**2 + x**3 / (2 * dx)
    A = sp.diags([lo[1:], di, up[:-1]], [-1, 0, 1], format="csc")
    I = sp.identity(n, format="csc")
    B = (I + 0.5 * dt * A).tocsr()
    u = np.ones(n)
    steps = int(round(T / dt))
    i0 = int(np.argmin(np.abs(x)))
    # 最初の数歩は後退オイラー（境界の不連続をならす）
    lu_be = splu((I - 0.5 * dt * A).tocsc())
    for _ in range(4):
        u = lu_be.solve(u)  # 刻み dt/2
    lu = splu((I - 0.5 * dt * A).tocsc())
    ts, vals = [0.0], [1.0]
    t = 2 * dt
    ts.append(t)
    vals.append(u[i0])
    for k in range(2, steps):
        u = lu.solve(B @ u)
        ts.append((k + 1) * dt)
        vals.append(u[i0])
    return np.array(ts), np.array(vals)


def adaptive(args):
    h0, seed = args
    rng = np.random.default_rng(seed)
    n = M // 4
    x = np.zeros(n)
    t = np.zeros(n)
    tau = np.full(n, np.inf)
    idx = np.arange(n)
    T = max(TIMES)
    while idx.size:
        xa = x[idx]
        h = h0 / np.maximum(1.0, xa * xa)
        xa = xa + xa**3 * h + np.sqrt(h) * rng.standard_normal(idx.size)
        ta = t[idx] + h
        x[idx] = xa
        t[idx] = ta
        out = np.abs(xa) > R
        tau[idx[out]] = ta[out]
        idx = idx[(~out) & (ta < T)]
    return tau


def fixed(args):
    h, seed = args
    rng = np.random.default_rng(seed)
    x_stop = np.zeros(M)
    alive = np.ones(M, bool)
    x_free = np.zeros(M)
    res = {}
    steps = int(round(max(TIMES) / h))
    want = {int(round(t / h)): t for t in TIMES}
    with np.errstate(over="ignore", invalid="ignore"):
        for k in range(1, steps + 1):
            z = np.sqrt(h) * rng.standard_normal(M)
            x_stop = np.where(alive, x_stop + x_stop**3 * h + z, x_stop)
            alive &= np.abs(x_stop) <= R
            x_free = x_free + x_free**3 * h + z
            if k in want:
                res[want[k]] = (alive.mean(), np.isfinite(x_free).mean())
    return res


def main():
    print("numpy", np.__version__, "scipy", scipy.__version__)
    ss = np.random.SeedSequence(SEED).spawn(11)
    ts, vals = reference()
    ref = {t: float(np.interp(t, ts, vals)) for t in TIMES}
    h0s = [0.01, 0.0025]
    with ProcessPoolExecutor(8) as ex:
        a_jobs = [list(ex.map(adaptive, [(h0, ss[4 * i + j]) for j in range(4)])) for i, h0 in enumerate(h0s)]
        b_res = list(ex.map(fixed, [(h, ss[8 + i]) for i, h in enumerate([0.1, 0.025, 0.00625])]))
    ok = True
    taus = {}
    for h0, job in zip(h0s, a_jobs):
        tau = np.concatenate(job)
        taus[h0] = tau
        for t in TIMES:
            s = float(np.mean(tau > t))
            se = float(np.sqrt(s * (1 - s) / M))
            d = s - ref[t]
            print(f"A h0={h0} t={t}: S={s:.4f} SE={se:.4f} ref={ref[t]:.4f} diff={d:+.4f}")
            if h0 == 0.0025:
                ok &= abs(d) <= 3.1 * se + 0.01 and se <= 0.002
    for h, res in zip([0.1, 0.025, 0.00625], b_res):
        for t in TIMES:
            a, f = res[t]
            print(f"B h={h} t={t}: stop={a:.4f} finite={f:.4f}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["MS Gothic", "DejaVu Sans"]
    plt.rcParams["pdf.fonttype"] = 42
    fig, ax = plt.subplots(1, 1, figsize=(6.2, 3.1))
    ax.plot(ts, vals, "k-", lw=1.5, label="後退方程式の数値解 P(τ5 > t)")
    grid = np.linspace(0, 4, 81)
    ax.plot(grid[::4], [np.mean(taus[0.0025] > g) for g in grid[::4]], "o", ms=4, label="適応刻みの模擬実験 h0=0.0025")
    for h, res, m in zip([0.1, 0.00625], [b_res[0], b_res[2]], ["s", "^"]):
        ax.plot(TIMES, [res[t][1] for t in TIMES], m + "--", ms=5, mfc="none",
                label=f"固定刻み h={h}（有限な値の割合）")
    ax.set_xlabel("t")
    ax.set_ylabel("残っている割合")
    ax.set_xlim(0, 4.1)
    ax.set_ylim(0, 1.02)
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(ROOT / "figs" / "ch02_mass.pdf")
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
