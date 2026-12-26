"""第17章 数値実験: OU過程の引き戻し係数の最尤推定量(定理17.ouの3つの場合)。

目的: 規格化した誤差の分布を極限と比べる。sigma=1, x0=0。
生成: 正確な遷移分布。int X^2 dt だけ台形公式で近似する。
シード: 20261240 (SeedSequence を条件とブロックごとに spawn)。反復数 R=20000。
合否の基準(実行前に固定。z=3.5 は 7個の比較の両側0.005をおおう値):
  K1  kappa=1, T=100, dt=0.02, Z=sqrt(T/(2 kappa))(kh-kappa)。
      c=-1,0,1 で |P(Z<=c) - Phi(c)| <= 3.5 SE + 0.5/sqrt(T)(有限のTの誤差の許容)。
  K0  kappa=0, T=10(dt=0.005) と T=100(dt=0.025)。|P(T kh>0) - (2 Phi(1)-1)| <= 3.5 SE。
  Km  kappa=-0.5, T=16, dt=0.01, W=exp(aT)(kh-kappa)/(2a)。
      c=1,3 で |P(|W|<=c) - (2/pi)atan(c)| <= 3.5 SE。
不一致があれば非0で終了する。図は figs/ch17_ou.pdf。
"""
import json
import math
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

SEED = 20261240
R = 20000
BLOCK = 2500
CONDS = [("k1", 1.0, 100.0, 5000), ("k0a", 0.0, 10.0, 2000),
         ("k0b", 0.0, 100.0, 4000), ("km", -0.5, 16.0, 1600)]


def run_block(args):
    ss, kappa, T, n = args
    rng = np.random.default_rng(ss)
    dt = T / n
    if kappa == 0:
        phi, sd = 1.0, math.sqrt(dt)
    else:
        phi = math.exp(-kappa * dt)
        sd = math.sqrt((1 - math.exp(-2 * kappa * dt)) / (2 * kappa))
    x = np.zeros(BLOCK)
    area = np.zeros(BLOCK)
    for _ in range(n):
        y = phi * x + sd * rng.standard_normal(BLOCK)
        area += 0.5 * dt * (x * x + y * y)
        x = y
    return (T - x * x) / (2 * area)


def Phi(c):
    return 0.5 * (1 + math.erf(c / math.sqrt(2)))


def main():
    root = np.random.SeedSequence(SEED)
    children = root.spawn(len(CONDS))
    jobs = []
    for (name, k, T, n), ss in zip(CONDS, children):
        for s in ss.spawn(R // BLOCK):
            jobs.append((name, (s, k, T, n)))
    with ProcessPoolExecutor() as ex:
        outs = list(ex.map(run_block, [j[1] for j in jobs]))
    res = {name: np.concatenate([o for j, o in zip(jobs, outs) if j[0] == name])
           for name, *_ in CONDS}

    rows, ok = [], True

    def check(label, p, target, allow=0.0):
        nonlocal ok
        se = math.sqrt(p * (1 - p) / R)
        good = abs(p - target) <= 3.5 * se + allow
        ok &= good
        rows.append(dict(label=label, p=p, target=target, se=se, ok=bool(good)))
        print(f"{label}: p={p:.4f} target={target:.4f} se={se:.4f} ok={good}")

    z = math.sqrt(100 / 2) * (res["k1"] - 1)
    for c in (-1, 0, 1):
        check(f"k1 P(Z<={c})", float(np.mean(z <= c)), Phi(c), 0.05)
    check("k0 T=10", float(np.mean(res["k0a"] > 0)), 2 * Phi(1) - 1)
    check("k0 T=100", float(np.mean(res["k0b"] > 0)), 2 * Phi(1) - 1)
    a, T = 0.5, 16.0
    w = math.exp(a * T) * (res["km"] + a) / (2 * a)
    for c in (1, 3):
        check(f"km P(|W|<={c})", float(np.mean(np.abs(w) <= c)), 2 / math.pi * math.atan(c))
    q = {n: [float(np.quantile(res[n] * t, u)) for u in (0.1, 0.5, 0.9)]
         for n, t in (("k0a", 10), ("k0b", 100))}
    print("k0 quantiles", q, "mean Z", float(z.mean()))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9})
    fig, ax = plt.subplots(1, 3, figsize=(9, 2.7))
    xs = np.linspace(-4, 4, 400)
    ax[0].hist(z, bins=np.linspace(-4, 4, 61), density=True, color="#a9c4e2")
    ax[0].plot(xs, np.exp(-xs ** 2 / 2) / math.sqrt(2 * math.pi), color="#1F4E79")
    ax[0].set_title(r"$\kappa=1,\ \sqrt{T/2}(\hat\kappa-\kappa)$")
    bins = np.linspace(-4, 14, 73)
    ax[1].hist(res["k0a"] * 10, bins=bins, density=True, color="#a9c4e2", label="T=10")
    ax[1].hist(res["k0b"] * 100, bins=bins, density=True, histtype="step", color="#A12A2A", label="T=100")
    ax[1].legend(frameon=False)
    ax[1].set_title(r"$\kappa=0,\ T\hat\kappa$")
    xs2 = np.linspace(-8, 8, 400)
    bins2 = np.linspace(-8, 8, 81)
    h, e = np.histogram(w, bins=bins2)
    ax[2].bar(e[:-1], h / (R * np.diff(e)), width=np.diff(e), align="edge", color="#a9c4e2")
    ax[2].plot(xs2, 1 / (math.pi * (1 + xs2 ** 2)), color="#1F4E79")
    ax[2].set_title(r"$\kappa=-0.5,\ e^{aT}(\hat\kappa-\kappa)/(2a)$")
    fig.tight_layout()
    out = pathlib.Path(__file__).resolve().parent.parent / "figs" / "ch17_ou.pdf"
    fig.savefig(out, metadata={"CreationDate": None})
    pathlib.Path(__file__).with_name("sim_ch17_result.json").write_text(
        json.dumps(dict(seed=SEED, R=R, rows=rows, k0_quantiles=q, mean_z=float(z.mean()),
                        numpy=np.__version__), indent=1), encoding="utf-8")
    print(sys.version.split()[0], np.__version__)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
