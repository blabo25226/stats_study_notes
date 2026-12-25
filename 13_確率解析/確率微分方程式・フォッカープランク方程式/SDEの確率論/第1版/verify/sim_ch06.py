"""第6章の数値実験（ディリクレ問題の2つの解法と、閾値による消滅）。

実行前に固定した設定と合否の基準（2026-12-26 に記入。結果を見てから変えない）:
  乱数は numpy の default_rng。SeedSequence(20260606) を spawn して各まとまりに配る。
  共通: 単位円板、L = (1/2)Laplacian、境界値 phi = |sin psi|、出発点 r = 0.5, 角度 pi/3。
        真値 u はフーリエ級数、平均脱出時間は E tau = (1 - r^2)/2 = 0.375。
  E1  時間刻みの方法（増分は厳密。脱出は格子点でだけ調べる）。
      刻み D = 0.04, 0.01, 0.0025, 0.000625、各 N = 200,000 本（独立）。
      合格: ずれ B(D) = 平均(tau) - 0.375 が正で、B(D)/B(D/4) が 1.7 以上 2.3 以下（3組すべて）。
      u の推定値の差は図に示すだけで、合否にしない。
  E2  球の上を歩く方法。打ち切り幅 eps = 1e-2, 1e-3, 1e-4、各 N = 400,000 本。
      合格: |u の推定値 - u| <= 4 SE + 2 eps、かつ -eps - 4 SE <= 平均(tau の推定) - 0.375 <= 4 SE。
  E3  消滅率 k(x) = x^2/2 のブラウン運動（x0 = 0, t = 2）。閾値 eta ~ Exp(1)。N = 1,000,000。
      刻み D = 0.1, 0.05, 0.025（同じ細かい道を間引く。共通乱数）。
      A を左端の和と台形の和で近似する。
      合格: (a) 台形, D=0.025 で |P(eta > A) - (cosh 2)^(-1/2)| <= 4 SE + D^2、
            (b) 同じ設定で生き残りの X_t の2乗平均 v が |v - tanh 2| <= 4 SE + D、
            (c) d(D) = 平均(exp(-A_左)) - 平均(exp(-A_台形)) について d(0.1)/d(0.025) が 3 以上 5 以下。

追加（独立検証の指摘を受けた後。上の基準は変えない）: 収束次数を4段階の刻みで見るため D = 0.2 を足し、
      (d) log d(D) を log D に回帰した傾き（D = 0.2, 0.1, 0.05, 0.025）が 0.8 以上 1.2 以下。
      この基準は D = 0.2 の結果を見る前に記入した。
"""
import math
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

R, PHI = 0.5, math.pi / 3
TAU = (1 - R * R) / 2
X0 = (R * math.cos(PHI), R * math.sin(PHI))
DTS = [0.04, 0.01, 0.0025, 0.000625]
EPS = [1e-2, 1e-3, 1e-4]


def u_exact():
    k = np.arange(1, 2000)
    return 2 / math.pi - 4 / math.pi * float(np.sum(R ** (2 * k) * np.cos(2 * k * PHI) / (4 * k * k - 1)))


def e1_chunk(args):
    seed, dt, n = args
    rng = np.random.default_rng(seed)
    x = np.full(n, X0[0]); y = np.full(n, X0[1])
    step = 0
    vals, taus = [], []
    s = math.sqrt(dt)
    while x.size:
        step += 1
        x = x + s * rng.standard_normal(x.size)
        y = y + s * rng.standard_normal(y.size)
        r2 = x * x + y * y
        out = r2 >= 1
        if out.any():
            vals.append(np.abs(y[out]) / np.sqrt(r2[out]))
            taus.append(np.full(int(out.sum()), step * dt))
            x, y = x[~out], y[~out]
    return np.concatenate(vals), np.concatenate(taus)


def e2_chunk(args):
    seed, eps, n = args
    rng = np.random.default_rng(seed)
    x = np.full(n, X0[0]); y = np.full(n, X0[1]); t = np.zeros(n)
    vals, taus = [], []
    while x.size:
        r = np.sqrt(x * x + y * y)
        done = 1 - r < eps
        if done.any():
            vals.append(np.abs(y[done]) / r[done])
            taus.append(t[done])
            keep = ~done
            x, y, t, r = x[keep], y[keep], t[keep], r[keep]
            if not x.size:
                break
        rho = 1 - r
        ang = 2 * math.pi * rng.random(x.size)
        x = x + rho * np.cos(ang); y = y + rho * np.sin(ang)
        t = t + rho * rho / 2
    return np.concatenate(vals), np.concatenate(taus)


def e3_chunk(args):
    seed, n = args
    rng = np.random.default_rng(seed)
    fine, m, t = 0.025, 80, 2.0
    path = np.zeros((n, m + 1))
    path[:, 1:] = np.cumsum(math.sqrt(fine) * rng.standard_normal((n, m)), axis=1)
    eta = rng.exponential(1.0, n)
    out = {}
    for stride in (8, 4, 2, 1):
        d = fine * stride
        k = 0.5 * path[:, ::stride] ** 2
        left = d * k[:, :-1].sum(axis=1)
        trap = left + d * (k[:, -1] - k[:, 0]) / 2
        alive_l, alive_t = eta > left, eta > trap
        x2 = path[:, -1] ** 2
        out[stride] = np.array([alive_l.sum(), alive_t.sum(), x2[alive_t].sum(),
                                np.exp(-left).sum(), np.exp(-trap).sum()], dtype=float)
    return n, out


def split(n, size):
    return [size] * (n // size) + ([n % size] if n % size else [])


def main():
    print("numpy", np.__version__, "python", sys.version.split()[0])
    root = np.random.SeedSequence(20260606)
    s1, s2, s3 = root.spawn(3)
    ok = True
    u = u_exact()
    res1, res2 = {}, {}
    with ProcessPoolExecutor() as ex:
        for dt, ss in zip(DTS, s1.spawn(len(DTS))):
            sizes = split(200_000, 10_000)
            out = list(ex.map(e1_chunk, [(c, dt, n) for c, n in zip(ss.spawn(len(sizes)), sizes)]))
            v = np.concatenate([o[0] for o in out]); tau = np.concatenate([o[1] for o in out])
            res1[dt] = (v.mean() - u, v.std(ddof=1) / math.sqrt(v.size),
                        tau.mean() - TAU, tau.std(ddof=1) / math.sqrt(tau.size))
            print("E1 D=%g u_err=%.5f se=%.5f tau_bias=%.5f se=%.5f" % ((dt,) + res1[dt]))
        for eps, ss in zip(EPS, s2.spawn(len(EPS))):
            sizes = split(400_000, 20_000)
            out = list(ex.map(e2_chunk, [(c, eps, n) for c, n in zip(ss.spawn(len(sizes)), sizes)]))
            v = np.concatenate([o[0] for o in out]); tau = np.concatenate([o[1] for o in out])
            du, seu = v.mean() - u, v.std(ddof=1) / math.sqrt(v.size)
            dtau, setau = tau.mean() - TAU, tau.std(ddof=1) / math.sqrt(tau.size)
            res2[eps] = (du, seu, dtau, setau)
            good = abs(du) <= 4 * seu + 2 * eps and -eps - 4 * setau <= dtau <= 4 * setau
            ok &= bool(good)
            print("E2 eps=%g u_err=%.5f se=%.5f tau_bias=%.6f se=%.5f ok=%s" % (eps, du, seu, dtau, setau, good))
        sizes = split(1_000_000, 25_000)
        out = list(ex.map(e3_chunk, [(c, n) for c, n in zip(s3.spawn(len(sizes)), sizes)]))
    B = [res1[d][2] for d in DTS]
    ratios = [B[i] / B[i + 1] for i in range(3)]
    good = all(b > 0 for b in B) and all(1.7 <= q <= 2.3 for q in ratios)
    ok &= good
    print("E1 ratios", ["%.3f" % q for q in ratios], "ok=%s" % good)
    N = sum(o[0] for o in out)
    tot = {s: sum(o[1][s] for o in out) for s in (8, 4, 2, 1)}
    S = math.cosh(2) ** -0.5
    print("E3 exact S=%.5f v=%.5f" % (S, math.tanh(2)))
    d = {}
    for s in (8, 4, 2, 1):
        nl, nt, x2, el, et = tot[s]
        pl, pt, v = nl / N, nt / N, x2 / nt
        d[s] = (el - et) / N
        print("E3 D=%g S_left=%.5f S_trap=%.5f v_trap=%.5f d=%.6f" % (0.025 * s, pl, pt, v, d[s]))
    nl, nt, x2, el, et = tot[1]
    pt, v = nt / N, x2 / nt
    a = abs(pt - S) <= 4 * math.sqrt(S * (1 - S) / N) + 0.025 ** 2
    b = abs(v - math.tanh(2)) <= 4 * v * math.sqrt(2 / nt) + 0.025
    c = 3 <= d[4] / d[1] <= 5
    print("E3 (a)=%s (b)=%s (c)=%s ratio=%.3f" % (a, b, c, d[4] / d[1]))
    ss = (8, 4, 2, 1)
    slope = float(np.polyfit(np.log([0.025 * s for s in ss]), np.log([d[s] for s in ss]), 1)[0])
    e = 0.8 <= slope <= 1.2
    print("E3 (d)=%s slope=%.3f" % (e, slope))
    ok &= bool(a and b and c and e)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.3))
    ax[0].errorbar(DTS, B, yerr=[1.96 * res1[d_][3] for d_ in DTS], fmt="o", color="C0", label="bias of E[tau]")
    ax[0].plot(DTS, [B[-1] * math.sqrt(d_ / DTS[-1]) for d_ in DTS], "--", color="gray", label="slope 1/2")
    ax[0].set_xscale("log"); ax[0].set_yscale("log"); ax[0].set_xlabel("step size"); ax[0].legend(fontsize=8)
    labels = ["step %g" % d_ for d_ in DTS] + ["WoS %g" % e for e in EPS]
    errs = [res1[d_][0] for d_ in DTS] + [res2[e][0] for e in EPS]
    ci = [1.96 * res1[d_][1] for d_ in DTS] + [1.96 * res2[e][1] for e in EPS]
    ax[1].errorbar(range(len(labels)), errs, yerr=ci, fmt="o", color="C1")
    ax[1].axhline(0, color="gray", lw=0.8)
    ax[1].set_xticks(range(len(labels)), labels, rotation=40, ha="right", fontsize=8)
    ax[1].set_ylabel("estimate of u - series value")
    fig.tight_layout()
    fig.savefig(pathlib.Path(__file__).resolve().parents[1] / "figs" / "ch06_sim.pdf")
    print("ALL OK" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
