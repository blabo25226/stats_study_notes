"""第13章の数値実験。最大のずれ、経験ラデマッハー複雑度、上界を比べる。

以下の合否の基準と失敗条件は、実行の前に書いて固定した。乱数のシードは3個（20261101, 20261102, 20261103）で、
SeedSequence から条件ごとに独立な流れを作る。delta=0.05。

E1（しきい値の有限個の候補。候補どうしは強く関係する）
  データ: X は [0,1] の一様分布、Y は 1{X>0.5} を確率0.1で反転。候補 h_t(x)=1{x>t}、t=k/(K+1)（k=1..K）。
  真の誤り R(t)=0.1+0.8|t-0.5|。最大のずれ D=max_k {R(h_k)-R_n(h_k)}。K=1,10,1000、n=100,1000、各シード2000回。
  経験ラデマッハー複雑度は、最初の200回の標本で符号200組の平均で近似する。
  合格: (a) D>sqrt(log(K/delta)/(2n)) の割合が delta 以下。(b) D>2*hatR+3*sqrt(log(2/delta)/(2n)) の割合
  （最初の200回）が delta 以下。(c) 最初の200回で、mean(D) <= 2*mean(hatR) + 3*(対応のある差の標準誤差)。
  (d) どの標本でも hatR <= sqrt(2*log(K)/n) + 3*(符号についての標準誤差)。
E1b（互いに独立な、でたらめな K 個の規則。真の誤りはどれも 1/2）
  誤りの回数は独立な二項分布(n,1/2)。D=1/2-min_k(回数/n)。K=1,10,10^6、n=1000、各シード20000回。
  最小値は分布関数 1-(1-F(j))^K の逆関数で引く。
  合格: (a) D>sqrt(log(K/delta)/(2n)) の割合が delta 以下。(b) K=10^6 で D の95%点が上界の0.7倍以上。
  (c) D>=D0（D0 は上界の0.8倍）の割合が、二項分布から計算した確率と4標準誤差以内。
E2（線形な族。上限が式で求まる）
  データ: R^5 の単位球面上の一様分布。g_w(x)=(1+w.x)/2、||w||<=1。最大のずれは Phi=||標本平均||/2。
  経験ラデマッハー複雑度 E||sum sigma_i x_i||/(2n) は符号200組の平均。n=100,1000、各シード500回。
  合格: (a) Phi>1/sqrt(n)+sqrt(log(1/delta)/(2n)) の割合が delta 以下。
  (b) mean(Phi) <= 2*mean(hatR)+3*(対応のある差の標準誤差)。(c) どの標本でも hatR <= 1/(2*sqrt(n)) + 3*SE。
失敗条件: どれか1つでも破れる。
結果を見た後の変更（2026-12-31）: 最初の実行では、E1(d) が1つの設定だけで破れた（シード20261103、K=1、n=100。
  200標本のうち1標本で hatR が 3.33SE）。K=1 では条件付きの真の値が0で、右辺も0なので、200標本 x 18設定の
  比較に 3SE を使うのは基準の作り方の誤り（多重比較を考えていない）だった。(d) の係数だけを
  片側確率 0.005/3600 に当たる 4.7 に改めた。シード、反復数、ほかの基準は変えていない。
  扱い: 結果を見た後に変えた基準では合格としない。最初の3シードの E1(d) は、初めの基準（3SE）で
  不合格という結果のまま残す。
確認の実行（2026-12-31。実行の前にここに書いた）: 改めた基準 4.7 を、まだ使っていないシード
  20261111, 20261112, 20261113 の E1 の18設定で1回だけ確かめる。結果が合わなくても、シードと基準は変えない。
モンテカルロの誤差は、反復の間の標準偏差を反復数の平方根で割った標準誤差。
"""
import os
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("OMP_NUM_THREADS", "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binom

FIG = pathlib.Path(__file__).resolve().parent.parent / "figs" / "ch13_sim.pdf"
SEEDS = [20261101, 20261102, 20261103]
DELTA = 0.05
NSIG = 200
FIRST = 200
CONFIRM_SEEDS = [20261111, 20261112, 20261113]
Z_D_FIRST = 3.0  # 実行の前に固定した E1(d) の係数
Z_D_NEW = 4.7    # 最初の結果を見た後に改めた係数。CONFIRM_SEEDS だけで判定する


def bound_finite(K, n):
    return np.sqrt(np.log(K / DELTA) / (2 * n))


def e1(args):
    ss, K, n, reps = args
    rng = np.random.default_rng(ss)
    t = np.arange(1, K + 1) / (K + 1)
    R = 0.1 + 0.8 * np.abs(t - 0.5)
    D = np.empty(reps)
    hat, hat_se = np.empty(FIRST), np.empty(FIRST)
    for r in range(reps):
        x = rng.random(n)
        y = (x > 0.5) ^ (rng.random(n) < 0.1)
        order = np.argsort(x)
        xs, ys = x[order], y[order]
        # 左から m 点を 0、残りを 1 と予測したときの誤りの回数（m=0..n）
        err = np.concatenate([[0], np.cumsum(ys)]) + np.concatenate([np.cumsum((~ys)[::-1])[::-1], [0]])
        m = np.searchsorted(xs, t, side="right")
        D[r] = np.max(R - err[m] / n)
        if r < FIRST:
            loss = (x[None, :] > t[:, None]) != y[None, :]  # K x n
            sig = rng.integers(0, 2, size=(NSIG, n)) * 2.0 - 1.0
            val = (loss.astype(float) @ sig.T).max(axis=0) / n
            hat[r] = val.mean()
            hat_se[r] = val.std(ddof=1) / np.sqrt(NSIG)
    return K, n, D, hat, hat_se


def e1b(args):
    ss, K, n, reps = args
    rng = np.random.default_rng(ss)
    j = np.arange(n + 1)
    Fmin = -np.expm1(K * np.log1p(-binom.cdf(j, n, 0.5).clip(max=1 - 1e-16)))
    Fmin[-1] = 1.0
    u = rng.random(reps)
    mins = np.searchsorted(Fmin, u, side="left")
    D = 0.5 - mins / n
    D0 = 0.8 * bound_finite(K, n)
    jmax = int(np.floor(n * (0.5 - D0) + 1e-9))  # D>=D0 は min回数<=jmax と同じ
    exact = -np.expm1(K * np.log1p(-binom.cdf(jmax, n, 0.5)))
    return K, n, D, D0, exact


def e2(args):
    ss, n, reps = args
    rng = np.random.default_rng(ss)
    d = 5
    Phi, hat, hat_se = np.empty(reps), np.empty(reps), np.empty(reps)
    for r in range(reps):
        x = rng.standard_normal((n, d))
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        Phi[r] = np.linalg.norm(x.mean(axis=0)) / 2
        sig = rng.integers(0, 2, size=(NSIG, n)) * 2.0 - 1.0
        val = np.linalg.norm(sig @ x, axis=1) / (2 * n)
        hat[r], hat_se[r] = val.mean(), val.std(ddof=1) / np.sqrt(NSIG)
    return n, Phi, hat, hat_se


def paired_ok(D, hat):
    diff = D - 2 * hat
    se = diff.std(ddof=1) / np.sqrt(len(diff))
    return diff.mean() <= 3 * se, diff.mean(), se


def main():
    print("numpy", np.__version__, "python", sys.version.split()[0])
    jobs1, jobs1b, jobs2, jobs1c = [], [], [], []
    for seed in CONFIRM_SEEDS:
        it = iter(np.random.SeedSequence(seed).spawn(11))
        jobs1c += [(next(it), K, n, 2000) for K in (1, 10, 1000) for n in (100, 1000)]
    for seed in SEEDS:
        kids = np.random.SeedSequence(seed).spawn(11)
        it = iter(kids)
        jobs1 += [(next(it), K, n, 2000) for K in (1, 10, 1000) for n in (100, 1000)]
        jobs1b += [(next(it), K, 1000, 20000) for K in (1, 10, 10**6)]
        jobs2 += [(next(it), n, 500) for n in (100, 1000)]
    with ProcessPoolExecutor(max_workers=int(os.environ.get("SIM_WORKERS", "2"))) as ex:
        r1 = list(ex.map(e1, jobs1))
        r1c = list(ex.map(e1, jobs1c))
        r1b = list(ex.map(e1b, jobs1b))
        r2 = list(ex.map(e2, jobs2))
    ok = True
    q95 = {}
    d_first_ng = []
    for i, (K, n, D, hat, hse) in enumerate(r1 + r1c):
        first = i < len(r1)
        seed = SEEDS[i // 6] if first else CONFIRM_SEEDS[(i - len(r1)) // 6]
        zd = Z_D_FIRST if first else Z_D_NEW
        b1 = bound_finite(K, n)
        fa = np.mean(D > b1)
        b2 = 2 * hat + 3 * np.sqrt(np.log(2 / DELTA) / (2 * n))
        fb = np.mean(D[:FIRST] > b2)
        cok, mdiff, se = paired_ok(D[:FIRST], hat)
        excess = hat - np.sqrt(2 * np.log(K) / n)
        nbad = int(np.sum(excess > zd * hse))
        worst = np.max(excess / np.maximum(hse, 1e-300))
        good = fa <= DELTA and fb <= DELTA and cok
        if first:
            # 初めの基準での (d) の不合格は、記録として残す（終了コードは変えない）
            if nbad:
                d_first_ng.append((seed, K, n, nbad, round(float(worst), 2)))
        else:
            good &= nbad == 0
        ok &= bool(good)
        if first:
            q95.setdefault(("thr", K, n), []).append(np.quantile(D, 0.95))
        print(f"E1 seed={seed} K={K} n={n}: meanD={D.mean():.4f}({D.std(ddof=1)/np.sqrt(len(D)):.4f}) "
              f"q95={np.quantile(D,0.95):.4f} b1={b1:.4f} exceed={fa:.4f} hatR={hat.mean():.4f}"
              f"({hat.std(ddof=1)/np.sqrt(FIRST):.4f}) rad_bound={b2.mean():.4f} exceed2={fb:.4f} "
              f"D-2hatR={mdiff:.4f}({se:.4f}) (d) z={zd} over={nbad} worst={worst:.2f}SE "
              f"{('OK' if good else 'NG') if not (first and nbad) else 'NG(d)'}")
    for i, (K, n, D, D0, exact) in enumerate(r1b):
        seed = SEEDS[i // 3]
        b1 = bound_finite(K, n)
        fa = np.mean(D > b1)
        p = np.mean(D >= D0 - 1e-12)
        se = max(np.sqrt(exact * (1 - exact) / len(D)), 1 / len(D))
        good = fa <= DELTA and abs(p - exact) <= 4 * se
        if K == 10**6:
            good &= np.quantile(D, 0.95) >= 0.7 * b1
        ok &= bool(good)
        q95.setdefault(("ind", K, n), []).append(np.quantile(D, 0.95))
        print(f"E1b seed={seed} K={K} n={n}: q95={np.quantile(D,0.95):.4f} b1={b1:.4f} exceed={fa:.5f} "
              f"P(D>=0.8b1)={p:.5f} exact={exact:.5f} SE={se:.5f} {'OK' if good else 'NG'}")
    for i, (n, Phi, hat, hse) in enumerate(r2):
        seed = SEEDS[i // 2]
        b = 1 / np.sqrt(n) + np.sqrt(np.log(1 / DELTA) / (2 * n))
        fa = np.mean(Phi > b)
        cok, mdiff, se = paired_ok(Phi, hat)
        cc = np.all(hat <= 1 / (2 * np.sqrt(n)) + 3 * hse)
        good = fa <= DELTA and cok and cc
        ok &= bool(good)
        print(f"E2 seed={seed} n={n}: meanPhi={Phi.mean():.4f}({Phi.std(ddof=1)/np.sqrt(len(Phi)):.4f}) "
              f"q95={np.quantile(Phi,0.95):.4f} bound={b:.4f} exceed={fa:.4f} hatR={hat.mean():.4f}"
              f"({hat.std(ddof=1)/np.sqrt(len(hat)):.5f}) Phi-2hatR={mdiff:.4f}({se:.5f}) {'OK' if good else 'NG'}")

    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    Ks = np.logspace(0, 6, 100)
    ax.plot(Ks, bound_finite(Ks, 1000), color="k", label="finite-class bound")
    for tag, Kl, mk, lab in (("thr", (1, 10, 1000), "o", "thresholds (95% point)"),
                             ("ind", (1, 10, 10**6), "s", "independent rules (95% point)")):
        v = np.array([q95[(tag, K, 1000)] for K in Kl])
        ax.errorbar(Kl, v.mean(axis=1), yerr=2 * v.std(axis=1, ddof=1) / np.sqrt(3), marker=mk, ls="--", label=lab)
    ax.set_xscale("log")
    ax.set_xlabel("number of candidates K")
    ax.set_ylabel("largest gap (n = 1000)")
    ax.set_ylim(0, 0.12)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG)
    print("first run, E1(d) with 3SE: FAILED at (seed, K, n, samples, worst SE) =", d_first_ng)
    print("other criteria and confirmation run (4.7):", "OK" if ok else "FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
