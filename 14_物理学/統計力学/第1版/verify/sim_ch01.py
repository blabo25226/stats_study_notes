"""第1章の数値実験（図 figs/ch01_sim.pdf）と、演習 D1 の解答の例。

使い方: python verify/sim_ch01.py   （合否の基準を外れたら AssertionError で非0終了。numba を使う）

(I) 球面の一様分布から選んだ1点での、速さの分布
    3N 次元の球面 sum v^2 = 3N s^2（s = 1）の上の一様な点を1つ選び、N 個の分子の速さの経験分布関数 F_N と、
    マクスウェルの速度分布の速さの分布関数 F との差 D_N = sup_c |F_N(c) - F(c)| を求める。
    N = 100, 400, 1600, 6400、反復は各 2000 回。

(II) 2次元の気体の分子動力学
    1辺 L = 40 a の正方形の箱に N = 400 個の分子（質量 m、直径 a）。2分子の距離 r が a より小さいときだけ、
    位置エネルギー (e/2)(1 - r/a)^2 で反発する。壁では、壁に垂直な速度の符号を変える。
    長さを a、質量を m、1分子あたりのエネルギー（2次元なので k_B T に当たる量）を 1 とする。e = 100。
    初め: 全員が左半分の格子の上にいて、速さは全員 sqrt(2)、向きは乱数。
    速度ベレ法、刻み 0.0005、時刻 200 まで。種の違う 8 回。比較のため、反発を消した（e = 0）計算もする。
    測る量: 左半分にいる割合 n_L/N と、kappa = <v^4>/<v^2>^2（<> は N 個の平均）。
    理論: 平衡（エネルギー面の近くで一様）なら、n_L/N の平均は 1/2、kappa の平均は 2N/(N+1)。
          反発がなければ、1分子ずつ速さが変わらないので、kappa = 1 のまま。

(III) 演習 D1: 緩和の速さと密度
    (II) と同じ分子を、箱全体の格子に並べて始める。L = 40, 56.57, 80（密度 0.25, 0.125, 0.0625）。
    8 回の平均の kappa が、1 と平衡値の間を 1 - 1/e だけ進む時刻 tau を測る。
    理論（薄い気体の見積もり）: 1分子が衝突する頻度は密度に比例するので、tau は密度に反比例する。

(V) 演習 D1: 刻みとエネルギーの誤差（合否の基準なし。独立検証の指摘を受けて、後から加えた）
    (II) の8回の計算の、時刻 200 までの相対誤差の最大を、刻み 0.005, 0.002, 0.001, 0.0005 で求め、8回の平均と最大を出す。
    壁の影響を見るため、同じ初期状態を1辺 400 の箱の中央に置いた計算（誰も壁に届かない）と、もとの箱の計算を、時刻 20 まで比べる。

(VI) (II) の時刻 25 の、場所ごとの温度（合否の基準なし。独立検証の指摘を受けて、後から加えた）
    箱を左右に8等分し、8回の計算をまとめて、各部分の速度の成分の分散 T を求める。速度が場所ごとに N(0, T I) なら、
    全体の kappa は 2<T^2>/<T>^2 になる（<> は分子についての平均）。これを、測った kappa と比べる。

(IV) 演習 D1: 速度の反転。(II) の初期状態から時刻 t* まで進め、全員の速度の符号を変えて、さらに t* 進める。

結果を見る前に決めた基準（乱数の種 SEED = 20261225）
  I1  log D_N の平均の、log N に対する傾きが -0.5 から 0.03 以内
  I2  N = 6400 で、D_N の平均が 0.02 未満
  II1 反発ありの8回とも、エネルギーの相対誤差の最大が 1e-3 以下
  II2 時刻 100 から 200 の時間平均を8回で平均した kappa と n_L/N が、理論値から標準誤差の3倍以内
  II3 反発なしでは、kappa が 1 から 1e-9 以内のまま。n_L/N の時刻 100 から 200 の平均は 0.5 から 0.05 以内
  II4 （失敗条件）刻みを 0.2 にすると、エネルギーの相対誤差が 0.1 を超える
  III tau の、密度に対する両対数の傾きが -1 から 0.2 以内
  IV1 t* = 10 なら、全員が初めの位置に 1e-3 以内で戻る
  IV2 t* = 80 なら、左半分にいる割合は 0.6 以下にしかならない
【結果を見た後の変更】初めは刻みを 0.005 と決めていた。エネルギーの誤差の最大が 4.4e-3 で II1 を外れ、
そこで止まった。0.002 で 1.02e-3、0.001 で 1.20e-3 と、まだ外れた。刻みを4通りに変えて調べると、誤差は
乱歩のように積もり、大きさはほぼ刻みに比例していた（8回の平均。反発を受けている最中の分子が壁で折り返すときの誤差と
考えている。(V) で、壁に届かない箱では、ほぼ刻みの2乗になることを確かめた）。
基準は変えずに、刻みを 0.0005 に細かくした。II2 以下の結果は、変更の前には見ていない。
near(...) は、本文に載せた丸めた値の確認で、合否の基準とは別である（計算の後に加えた）。
(II) の、箱全体から始めた計算の kappa の最大も、結果の説明のために、後から加えた。
"""
import math
import pathlib
import time
from concurrent.futures import ThreadPoolExecutor

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from numba import njit

SEED = 20261225
FIGS = pathlib.Path(__file__).resolve().parent.parent / "figs"
BLUE, ORANGE, GREEN, RED, GRAY = "#1F4E79", "#B35C00", "#2E6B30", "#A12A2A", "#555555"
N, EPS, DT, T_END, SEEDS = 400, 100.0, 0.0005, 200.0, 8


def near(a, b, tol, what):
    assert abs(a - b) <= tol, f"{what}: {a} != {b} (許容 {tol})"


# ---------------------------------------------------------------- (I)
def cdf_speed(c):
    from scipy.special import erf
    return erf(c / math.sqrt(2)) - math.sqrt(2 / math.pi) * c * np.exp(-c * c / 2)


def sup_distance(args):
    n, reps, ss = args
    rng = np.random.default_rng(ss)
    out = np.empty(reps)
    grid = np.arange(n + 1) / n
    for r in range(reps):
        g = rng.standard_normal((n, 3))
        g *= math.sqrt(3 * n / np.sum(g * g))       # 球面の上の一様な点
        F = cdf_speed(np.sort(np.sqrt(np.sum(g * g, axis=1))))
        out[r] = max(np.max(grid[1:] - F), np.max(F - grid[:-1]))
    return out


# ---------------------------------------------------------------- (II)
@njit(nogil=True, cache=False)
def forces(x, f, L, eps, head, nxt, nc):
    n = x.shape[0]
    f[:] = 0.0
    if eps == 0.0:
        return 0.0
    head[:] = -1
    w = L / nc
    for i in range(n):
        cx = min(nc - 1, max(0, int(x[i, 0] / w)))
        cy = min(nc - 1, max(0, int(x[i, 1] / w)))
        c = cx * nc + cy
        nxt[i] = head[c]
        head[c] = i
    u = 0.0
    for i in range(n):
        cx = min(nc - 1, max(0, int(x[i, 0] / w)))
        cy = min(nc - 1, max(0, int(x[i, 1] / w)))
        for a in range(max(0, cx - 1), min(nc, cx + 2)):
            for b in range(max(0, cy - 1), min(nc, cy + 2)):
                j = head[a * nc + b]
                while j >= 0:
                    if j < i:
                        dx = x[i, 0] - x[j, 0]
                        dy = x[i, 1] - x[j, 1]
                        r2 = dx * dx + dy * dy
                        if 0.0 < r2 < 1.0:
                            r = math.sqrt(r2)
                            u += 0.5 * eps * (1 - r) ** 2
                            g = eps * (1 - r) / r
                            f[i, 0] += g * dx
                            f[i, 1] += g * dy
                            f[j, 0] -= g * dx
                            f[j, 1] -= g * dy
                    j = nxt[j]
    return u


@njit(nogil=True, cache=False)
def run(x, v, L, eps, dt, steps, every):
    """速度ベレ法。every 歩ごとに、エネルギー、左の割合、kappa を記録する"""
    n = x.shape[0]
    nc = max(1, int(L))
    head = np.empty(nc * nc, np.int64)
    nxt = np.empty(n, np.int64)
    f = np.zeros((n, 2))
    m = steps // every
    rec = np.empty((m + 1, 3))
    speeds = np.empty((m + 1, n))
    u = forces(x, f, L, eps, head, nxt, nc)
    for s in range(steps + 1):
        if s % every == 0:
            k2 = 0.0
            k4 = 0.0
            left = 0
            for i in range(n):
                w2 = v[i, 0] ** 2 + v[i, 1] ** 2
                speeds[s // every, i] = math.sqrt(w2)
                k2 += w2
                k4 += w2 * w2
                left += x[i, 0] < L / 2
            rec[s // every, 0] = k2 / 2 + u
            rec[s // every, 1] = left / n
            rec[s // every, 2] = n * k4 / k2**2
        if s == steps:
            break
        for i in range(n):
            for d in range(2):
                v[i, d] += 0.5 * dt * f[i, d]
                x[i, d] += dt * v[i, d]
                if x[i, d] < 0:
                    x[i, d] = -x[i, d]
                    v[i, d] = -v[i, d]
                elif x[i, d] > L:
                    x[i, d] = 2 * L - x[i, d]
                    v[i, d] = -v[i, d]
        u = forces(x, f, L, eps, head, nxt, nc)
        for i in range(n):
            for d in range(2):
                v[i, d] += 0.5 * dt * f[i, d]
    return rec, speeds


def start(L, seed, half):
    """格子に並べ、速さをそろえ、向きを乱数で決める。half なら左半分だけに置く"""
    rng = np.random.default_rng([SEED, seed])
    nx, ny = (14, 29) if half else (20, 20)
    wx = L / 2 if half else L
    gx, gy = np.meshgrid((np.arange(nx) + 0.5) * wx / nx, (np.arange(ny) + 0.5) * L / ny, indexing="ij")
    pts = np.stack([gx.ravel(), gy.ravel()], axis=1)
    x = pts[rng.choice(len(pts), N, replace=False)].copy()
    th = rng.uniform(0, 2 * math.pi, N)
    return x, math.sqrt(2) * np.stack([np.cos(th), np.sin(th)], axis=1)


def job(a):
    L, seed, half, eps, dt, t = a
    x, v = start(L, seed, half)
    return run(x, v, L, eps, dt, round(t / dt), max(1, round(0.5 / dt)))


def reverse(tstar):
    x0, v0 = start(40.0, 0, True)
    x, v = x0.copy(), v0.copy()
    run(x, v, 40.0, EPS, DT, round(tstar / DT), 100)
    mid = np.mean(x[:, 0] < 20)
    v = -v
    run(x, v, 40.0, EPS, DT, round(tstar / DT), 100)
    return mid, np.mean(x[:, 0] < 20), np.max(np.abs(x - x0))


def drift(a):
    """エネルギーの相対誤差の最大。wide なら、初期状態を1辺 400 の箱の中央に置く"""
    seed, dt, t, wide = a
    x, v = start(40.0, seed, True)
    L = 40.0
    if wide:
        x, L = x + 180.0, 400.0
    e = run(x, v, L, EPS, dt, round(t / dt), max(1, round(0.5 / dt)))[0][:, 0]
    return np.max(np.abs(e / e[0] - 1))


def snapshot(seed, t):
    x, v = start(40.0, seed, True)
    run(x, v, 40.0, EPS, DT, round(t / DT), 1000)
    return x, v


def main():
    t0 = time.time()
    pool = ThreadPoolExecutor(12)
    # (I)
    sizes = [100, 400, 1600, 6400]
    ss = np.random.SeedSequence(SEED).spawn(4 * 10)
    chunks = [(n, 200, ss[10 * k + j]) for k, n in enumerate(sizes) for j in range(10)]
    res = list(pool.map(sup_distance, chunks))
    D = np.array([np.concatenate(res[10 * k:10 * k + 10]) for k in range(4)])
    mean, se = D.mean(1), D.std(1, ddof=1) / math.sqrt(D.shape[1])
    slope = np.polyfit(np.log(sizes), np.log(mean), 1)[0]
    for n, a, b in zip(sizes, mean, se):
        print(f"(I) N={n}: E D_N = {a:.5f} (SE {b:.5f}), sqrt(N) D = {a*math.sqrt(n):.3f}")
    print(f"    傾き {slope:.4f}")
    assert abs(slope + 0.5) <= 0.03, "I1"
    assert mean[-1] < 0.02, "I2"

    # (II)
    on = list(pool.map(job, [(40.0, s, True, EPS, DT, T_END) for s in range(SEEDS)]))
    off = list(pool.map(job, [(40.0, s, True, 0.0, DT, T_END) for s in range(SEEDS)]))
    ron, roff = np.array([r[0] for r in on]), np.array([r[0] for r in off])
    err = np.max(np.abs(ron[:, :, 0] / ron[:, :1, 0] - 1))
    print(f"(II) エネルギーの相対誤差の最大 {err:.2e}")
    assert err <= 1e-3, "II1"
    uni = np.array([r[0] for r in pool.map(job, [(40.0, s, False, EPS, DT, T_END) for s in range(SEEDS)])])
    peak = [ron[:, :, 2].mean(0).max(), uni[:, :, 2].mean(0).max()]
    print(f"     8回の平均の kappa の最大: 左半分から {peak[0]:.2f}、箱全体から {peak[1]:.2f}（基準なし）")
    near(peak[0], 2.74, 0.005, "左半分からの最大"); near(peak[1], 2.12, 0.005, "箱全体からの最大")
    late = ron[:, 200:, :].mean(1)
    target = 2 * N / (N + 1)
    for c, name, th in ((2, "kappa", target), (1, "n_L/N", 0.5)):
        a, b = late[:, c].mean(), late[:, c].std(ddof=1) / math.sqrt(SEEDS)
        print(f"     {name}: {a:.4f} (SE {b:.4f})、理論 {th:.4f}、差は SE の {(a-th)/b:+.2f} 倍")
        assert abs(a - th) <= 3 * b, "II2"
    assert np.max(np.abs(roff[:, :, 2] - 1)) <= 1e-9, "II3 kappa"
    loff = roff[:, 200:, 1].mean()
    print(f"     反発なし: kappa の 1 からのずれ {np.max(np.abs(roff[:,:,2]-1)):.1e}、n_L/N {loff:.4f}")
    assert abs(loff - 0.5) <= 0.05, "II3 left"
    bad = job((40.0, 0, True, EPS, 0.2, T_END))[0]
    ebad = np.max(np.abs(bad[:, 0] / bad[0, 0] - 1))
    print(f"     刻み 0.2 のエネルギーの相対誤差 {ebad:.2g}")
    assert ebad > 0.1, "II4"
    assert ebad > 1e4, "本文の「10^4 倍を超えた」"

    # (V)
    steps, wide_steps = (0.005, 0.002, 0.001, 0.0005), (0.004, 0.0005)
    e5 = np.array([list(pool.map(drift, [(s, h, T_END, False) for s in range(SEEDS)])) for h in steps])
    for h, e in zip(steps, e5):
        print(f"(V) 刻み {h}: 相対誤差の最大の、8回の平均 {e.mean():.2e}、8回の最大 {e.max():.2e}")
    for e, a, b in zip(e5, (2.2e-3, 7.1e-4, 4.3e-4, 1.8e-4), (4.4e-3, 1.02e-3, 1.20e-3, 3.1e-4)):
        near(e.mean(), a, 0.025 * a, "刻みと誤差、平均"); near(e.max(), b, 0.016 * b, "刻みと誤差、最大")
    ew = np.array([list(pool.map(drift, [(s, h, 20.0, True) for s in range(SEEDS)])) for h in wide_steps]).mean(1)
    print(f"    壁に届かない箱: 刻み {wide_steps} で、平均 {ew[0]:.2e}, {ew[1]:.2e}。比 {ew[0]/ew[1]:.0f}（2乗なら 64）")
    near(ew[0], 5.0e-5, 0.05e-5, "壁なし"); near(ew[1], 7.4e-7, 0.05e-7, "壁なし")
    eb = np.array([list(pool.map(drift, [(s, h, 20.0, False) for s in range(SEEDS)])) for h in wide_steps]).mean(1)
    print(f"    もとの箱、時刻 20 まで: 平均 {eb[0]:.2e}, {eb[1]:.2e}。比 {eb[0]/eb[1]:.1f}")
    near(eb[0], 3.8e-4, 0.05e-4, "壁あり"); near(eb[1], 6.2e-5, 0.06e-5, "壁あり")

    # (VI)
    snaps = list(pool.map(lambda s: snapshot(s, 25.0), range(SEEDS)))
    k25 = np.mean([N * np.sum(np.sum(v**2, 1) ** 2) / np.sum(v**2) ** 2 for _, v in snaps])
    X, V = np.concatenate([x[:, 0] for x, _ in snaps]), np.concatenate([v for _, v in snaps])
    cell = np.minimum((X / 5).astype(int), 7)
    w = np.bincount(cell, minlength=8) / len(X)
    T = np.array([V[cell == c].var(0).mean() for c in range(8)])
    k_loc = 2 * (w @ T**2) / (w @ T) ** 2
    print(f"(VI) 時刻 25: 温度 {np.round(T, 2)}、温度のむらから {k_loc:.2f}、測った kappa {k25:.2f}")
    near(T[0], 0.24, 0.005, "左端の温度"); near(T[7], 1.66, 0.005, "右端の温度")
    near(k_loc, 2.67, 0.005, "温度のむらからの kappa"); near(k25, 2.60, 0.005, "時刻25の kappa")

    near(late[:, 2].mean(), 2.003, 5e-4, "kappa"); near(late[:, 1].mean(), 0.507, 5e-4, "n_L/N")
    near(late[:, 2].std(ddof=1) / math.sqrt(SEEDS), 0.005, 5e-4, "SE"); near(ron[:, 200:, 2].std(), 0.10, 5e-3, "kappa の揺れ")

    # (III)
    Ls = [40.0, 40.0 * math.sqrt(2), 80.0]
    taus = []
    for L in Ls:
        r = np.array([a[0] for a in pool.map(lambda s: job_fine(L, s), range(SEEDS))])[:, :, 2].mean(0)
        level = 1 + (target - 1) * (1 - math.exp(-1))
        k = int(np.argmax(r >= level))
        taus.append(0.05 * (k - 1 + (level - r[k - 1]) / (r[k] - r[k - 1])))
    dens = [N / L**2 for L in Ls]
    s3 = np.polyfit(np.log(dens), np.log(taus), 1)[0]
    print("(III) 密度", [f"{d:.4f}" for d in dens], "tau", [f"{t:.2f}" for t in taus], f"傾き {s3:.3f}")
    assert abs(s3 + 1) <= 0.2, "III"
    for a, b, tol in zip(taus, (3.73, 6.98, 15.3), (0.005, 0.005, 0.05)):
        near(a, b, tol, "tau")

    # (IV)
    a10, a80 = reverse(10.0), reverse(80.0)
    print(f"(IV) t*=10: 途中の左の割合 {a10[0]:.3f}、戻った後 {a10[1]:.3f}、位置のずれの最大 {a10[2]:.1e}")
    print(f"     t*=80: 途中の左の割合 {a80[0]:.3f}、戻った後 {a80[1]:.3f}、位置のずれの最大 {a80[2]:.1e}")
    assert a10[2] < 1e-3, "IV1"
    assert a80[1] <= 0.6, "IV2"
    near(a10[0], 0.74, 0.005, "t*=10 の途中"); near(a80[1], 0.525, 5e-4, "t*=80 の後")
    assert a10[2] < 1e-5, "本文の 10^-5 以内"

    # 図
    plt.rcParams.update({"font.family": "Yu Gothic", "mathtext.fontset": "cm", "font.size": 9,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(1, 3, figsize=(6.6, 2.35), constrained_layout=True)
    tt = np.arange(ron.shape[1]) * 0.5
    for k, (c, ylab) in enumerate(((1, "左半分にいる割合"), (2, r"$\kappa=\langle v^4\rangle/\langle v^2\rangle^2$"))):
        ax[k].plot(tt, roff[0, :, c], color=ORANGE, lw=1.0)
        ax[k].plot(tt, ron[0, :, c], color=BLUE, lw=1.0)
        ax[k].axhline((0.5, target)[k], color=GRAY, lw=0.8, ls="--")
        ax[k].set_xlabel("時刻")
        ax[k].set_title(ylab, fontsize=9)
        ax[k].set_xlim(0, 100)
    ax[0].set_ylim(0, 1.05)
    ax[1].set_ylim(0.8, 3.0)
    ax[1].text(35, 1.06, "衝突なし", color=ORANGE)
    ax[1].text(45, 2.45, "衝突あり", color=BLUE)
    ax[0].text(35, 0.76, "衝突なし（橙）\n衝突あり（青）", color=GRAY)
    sp = np.concatenate([o[1][200:].ravel() for o in on])
    ax[2].hist(sp, bins=np.linspace(0, 4.5, 46), density=True, color=BLUE, alpha=0.35)
    c = np.linspace(0, 4.5, 200)
    ax[2].plot(c, c * np.exp(-c * c / 2), color=BLUE, lw=1.4)
    ax[2].axvline(math.sqrt(2), color=ORANGE, lw=1.6)
    ax[2].text(1.52, 0.66, "衝突なし（全員\nこの速さのまま）", color=ORANGE, fontsize=8)
    ax[2].set_ylim(0, 0.8)
    ax[2].set_xlabel("速さ")
    ax[2].set_title("速さの密度", fontsize=9)
    FIGS.mkdir(exist_ok=True)
    fig.savefig(FIGS / "ch01_sim.pdf")
    print(f"図 {FIGS / 'ch01_sim.pdf'}。計算時間 {time.time()-t0:.0f} s")
    return mean, se, late, taus, a10, a80


def job_fine(L, s):
    x, v = start(L, s, False)
    return run(x, v, L, EPS, DT, round(60 / DT), round(0.05 / DT))


if __name__ == "__main__":
    main()
    print("sim_ch01: 基準をすべてみたした")
