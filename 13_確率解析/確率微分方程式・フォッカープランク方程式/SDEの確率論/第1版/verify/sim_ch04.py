"""PR5 第4章の数値実験。

以下の目的・理論値・シード・標本数・刻み・合否の基準は、結果を見る前に書いて固定した。

実験1（0の近くの滞在、CIR過程 kappa=1, m=0.5, sigma=1.5, q=2*kappa*m/sigma^2=4/9<1）
  理論値: 定常分布 Ga(形状 q, 率 2*kappa/sigma^2) の分布関数 F(eps)、eps=0.01（本文の定理。CIR過程の定常分布）。
  (1a) 厳密な推移（非心カイ二乗分布）で X_T を作る。x0=m, T=10, N=400000。
  (1b) 切り詰めたオイラー法 X' = X + kappa(m - X^+)h + sigma sqrt(X^+ h) Z。
       h=0.04, 0.01, 0.0025, T=8, N=100000。X<eps の割合と、X<0 の割合を記録する。
  合否: (1a) は |推定-理論| <= z*SE かつ SE <= 0.02*理論。
        (1b) は偏りを記録する実験で、条件は |偏り(h=0.0025)| < |偏り(h=0.04)| だけ。
実験2（脱出確率と尺度関数の照合、OU過程 dX=-X dt+dW, (alpha,beta)=(-1,1.5), x=0.5）
  理論値: P(上から出る) = (s(x)-s(alpha))/(s(beta)-s(alpha)), s'(y)=exp(y^2)。
          平均脱出時間 = グリーン関数の積分（本文の定理）。どちらも数値積分で出す。
  方法: OU の厳密な推移を刻み h で作る。N=200000。
        (2a) 格子の時刻だけで脱出を判定する（偏りを記録するだけ。h=0.01, 0.0025）。
        (2b) 格子の間の越えをブラウン橋の確率で補う（近似）。h=0.0025。
  合否: (2b) の脱出確率と平均脱出時間が、それぞれ |差| <= z*SE かつ SE <= 0.02*理論。
z は、合否を判定する比較の数 k=3 に対し、両側確率 0.005/k の値。
シード: 20261225（SeedSequence から実験ごとに独立な流れを作る）。
"""
import contextlib
import io
import math
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import scipy
from scipy import integrate, special, stats

SEED = 20261225
K_COMP = 3
Z = stats.norm.ppf(1 - 0.005 / K_COMP / 2)
KAPPA, M, SIG = 1.0, 0.5, 1.5
Q = 2 * KAPPA * M / SIG**2
RATE = 2 * KAPPA / SIG**2
EPS = 0.01
failed = []


def check(name, est, se, theory):
    ok = abs(est - theory) <= Z * se and se <= 0.02 * abs(theory)
    print(f"{name}: est={est:.5f} SE={se:.5f} theory={theory:.5f} "
          f"diff/SE={(est-theory)/se:+.2f} {'PASS' if ok else 'FAIL'}")
    if not ok:
        failed.append(name)


def cir_exact(rng, x, h, size):
    c = SIG**2 * (1 - math.exp(-KAPPA * h)) / (4 * KAPPA)
    df = 4 * KAPPA * M / SIG**2
    nc = x * math.exp(-KAPPA * h) / c
    return c * rng.noncentral_chisquare(df, nc, size)


def exp1(ss):
    r1, r2 = [np.random.default_rng(s) for s in ss.spawn(2)]
    theory = special.gammainc(Q, RATE * EPS)
    n = 400000
    x = cir_exact(r1, np.full(n, M), 10.0, n)
    p = float(np.mean(x < EPS))
    check("exp1a CIR exact P(X<eps)", p, math.sqrt(p * (1 - p) / n), theory)
    n = 100000
    bias = {}
    for h in (0.04, 0.01, 0.0025):
        x = np.full(n, M)
        sh = math.sqrt(h)
        for _ in range(int(round(8 / h))):
            xp = np.maximum(x, 0.0)
            x = x + KAPPA * (M - xp) * h + SIG * np.sqrt(xp) * sh * r2.standard_normal(n)
        p = float(np.mean(x < EPS))
        neg = float(np.mean(x < 0))
        bias[h] = p - theory
        print(f"exp1b Euler h={h}: P(X<eps)={p:.5f} bias={p-theory:+.5f} "
              f"SE={math.sqrt(p*(1-p)/n):.5f} P(X<0)={neg:.5f}")
    ok = abs(bias[0.0025]) < abs(bias[0.04])
    print("exp1b bias decreases:", "PASS" if ok else "FAIL")
    if not ok:
        failed.append("exp1b")


def theory_ou(alpha=-1.0, beta=1.5, x=0.5):
    ds = lambda y: math.exp(y * y)
    s = lambda u: integrate.quad(ds, alpha, u)[0]
    D = s(beta)
    p = s(x) / D
    mprime = lambda y: 2 * math.exp(-y * y)
    g = lambda y: s(min(x, y)) * (D - s(max(x, y))) / D * mprime(y)
    u = integrate.quad(g, alpha, x)[0] + integrate.quad(g, x, beta)[0]
    return p, u


def ou_exit(rng, h, n, bridge, alpha=-1.0, beta=1.5, x0=0.5):
    a = math.exp(-h)
    sd = math.sqrt((1 - a * a) / 2)
    x = np.full(n, x0)
    idx = np.arange(n)
    up = np.zeros(n, bool)
    tau = np.zeros(n)
    k = 0
    while idx.size:
        k += 1
        y = a * x + sd * rng.standard_normal(x.size)
        hit_u = y >= beta
        hit_l = y <= alpha
        if bridge:
            inside = ~(hit_u | hit_l)
            pu = np.where(inside, np.exp(-2 * (beta - x) * np.maximum(beta - y, 0) / h), 0)
            pl = np.where(inside, np.exp(-2 * (x - alpha) * np.maximum(y - alpha, 0) / h), 0)
            u = rng.random(x.size)
            hit_u |= inside & (u < pu)
            hit_l |= inside & (u >= pu) & (u < pu + pl)
        out = hit_u | hit_l
        up[idx[hit_u]] = True
        tau[idx[out]] = (k - 0.5) * h
        x = y[~out]
        idx = idx[~out]
    return up, tau


def exp2(ss):
    rngs = [np.random.default_rng(s) for s in ss.spawn(3)]
    p, u = theory_ou()
    print(f"OU theory: P(up)={p:.6f} E[tau]={u:.6f}")
    n = 200000
    for rng, h in zip(rngs[:2], (0.01, 0.0025)):
        up, tau = ou_exit(rng, h, n, bridge=False)
        print(f"exp2a grid only h={h}: P(up)={up.mean():.5f} E[tau]={tau.mean():.5f}")
    up, tau = ou_exit(rngs[2], 0.0025, n, bridge=True)
    ph = float(up.mean())
    check("exp2b exit probability", ph, math.sqrt(ph * (1 - ph) / n), p)
    check("exp2b mean exit time", float(tau.mean()), float(tau.std(ddof=1)) / math.sqrt(n), u)


def figure(ss):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rng = np.random.default_rng(ss)
    h, T = 0.002, 8.0
    n = int(T / h)
    t = np.arange(n + 1) * h
    fig, axes = plt.subplots(2, 1, figsize=(6.4, 3.6), sharex=True)
    for ax, (sig, color) in zip(axes, [(1.5, "#A12A2A"), (0.7, "#1F4E79")]):
        x = np.empty(n + 1)
        x[0] = M
        c = sig**2 * (1 - math.exp(-KAPPA * h)) / (4 * KAPPA)
        df = 4 * KAPPA * M / sig**2
        for i in range(n):
            x[i + 1] = c * rng.noncentral_chisquare(df, x[i] * math.exp(-KAPPA * h) / c)
        ax.plot(t, x, lw=0.6, color=color)
        ax.axhline(0, color="black", lw=0.8)
        ax.set_ylabel(r"$X_t$")
        ax.set_title(rf"$\sigma={sig}$,  $q=2\kappa m/\sigma^2={2*KAPPA*M/sig**2:.2f}$", fontsize=9)
    axes[1].set_xlabel(r"$t$")
    fig.tight_layout()
    out = pathlib.Path(__file__).resolve().parent.parent / "figs" / "ch04_cir.pdf"
    fig.savefig(out, metadata={"CreationDate": None})
    print("figure written")


def run(task):
    """1つの実験を別プロセスで動かし、(出力, 不合格の一覧) を返す。乱数の流れは直列の場合と同じ。"""
    name, ss = task
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        {"exp1": exp1, "exp2": exp2, "figure": figure}[name](ss)
    return buf.getvalue(), list(failed)


def main():
    print("python", sys.version.split()[0], "numpy", np.__version__, "scipy", scipy.__version__)
    print(f"z={Z:.3f}", flush=True)
    s1, s2, s3 = np.random.SeedSequence(SEED).spawn(3)
    bad = []
    with ProcessPoolExecutor(max_workers=3) as pool:
        for out, f in pool.map(run, [("exp1", s1), ("exp2", s2), ("figure", s3)]):
            print(out, end="")
            bad += f
    if bad:
        print("FAILED:", bad)
        sys.exit(1)
    print("all criteria passed")


if __name__ == "__main__":
    main()
