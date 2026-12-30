"""第17章 数値実験: OU過程の引き戻し係数の最尤推定量(定理17.ouの3つの場合)。

目的: 規格化した誤差の分布を極限と比べる。sigma=1, x0=0。
生成: 正確な遷移分布。int X^2 dt だけ台形公式で近似する。
シード: 20261240 (= 20261223 + 章番号)。条件ごとに spawn し、さらに反復ごとに子生成器を spawn する。
反復数 R=20000。各割合のモンテカルロ標準誤差 SE = sqrt(p(1-p)/R) を併記する。
合否の基準(設計書の共通規約: 理論値との差が 3 SE を超えたら失敗):
  K1  kappa=1, T=100, dt=0.02, Z=sqrt(T/(2 kappa))(kh-kappa)。
      c=-1,0,1 で、P(Z<=c) を有限の T の正確な値(exact_k1)と比べる。
      極限 Phi(c) は参考として出力する(有限の T では偏りがあるので判定には使わない)。
  K0  kappa=0, T=10(dt=0.005) と T=100(dt=0.025)。P(T kh>0) と 2 Phi(1)-1。
  Km  kappa=-0.5, T=16, dt=0.01, W=exp(aT)(kh-kappa)/(2a)。c=1,3 で P(|W|<=c) と (2/pi)atan(c)。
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
    seeds, kappa, T, n = args
    rngs = [np.random.default_rng(s) for s in seeds]  # 1反復に1つ
    m = len(rngs)
    dt = T / n
    if kappa == 0:
        phi, sd = 1.0, math.sqrt(dt)
    else:
        phi = math.exp(-kappa * dt)
        sd = math.sqrt((1 - math.exp(-2 * kappa * dt)) / (2 * kappa))
    x = np.zeros(m)
    area = np.zeros(m)
    for start in range(0, n, 500):
        size = min(500, n - start)
        noise = np.stack([g.standard_normal(size) for g in rngs], axis=1)
        for e in noise:
            y = phi * x + sd * e
            area += 0.5 * dt * (x * x + y * y)
            x = y
    return (T - x * x) / (2 * area)


def cf_q(u, k, kappa, T):
    """X_0=0, sigma=1 の OU で Q = X_T^2 + 2k int_0^T X^2 の特性関数 E exp(iuQ)。"""
    g = np.sqrt(kappa ** 2 - 4j * k * u)
    w = 1 + (-2j * u + kappa - g) * (1 - np.exp(-2 * g * T)) / (2 * g)
    return np.exp((kappa - g) * T / 2 - 0.5j * np.unwrap(np.angle(w))) / np.sqrt(np.abs(w))


def exact_k1(c, kappa=1.0, T=100.0, umax=6.0, du=1e-5):
    """P(Z<=c) の有限の T の正確な値。{kh<=k} = {X_T^2 + 2k A_T >= T} を Gil-Pelaez で反転する。"""
    k = kappa + c * math.sqrt(2 * kappa / T)
    u = (np.arange(int(umax / du)) + 0.5) * du
    f = np.imag(np.exp(-1j * u * T) * cf_q(u, k, kappa, T)) / u
    return float(0.5 + np.sum(f) * du / math.pi)


def Phi(c):
    return 0.5 * (1 + math.erf(c / math.sqrt(2)))


def main():
    root = np.random.SeedSequence(SEED)
    children = root.spawn(len(CONDS))
    jobs = []
    for (name, k, T, n), ss in zip(CONDS, children):
        reps = ss.spawn(R)
        for i in range(0, R, BLOCK):
            jobs.append((name, (reps[i:i + BLOCK], k, T, n)))
    with ProcessPoolExecutor() as ex:
        outs = list(ex.map(run_block, [j[1] for j in jobs]))
    res = {name: np.concatenate([o for j, o in zip(jobs, outs) if j[0] == name])
           for name, *_ in CONDS}

    rows, ok = [], True

    def check(label, p, target, limit=None):
        nonlocal ok
        se = math.sqrt(p * (1 - p) / R)
        good = abs(p - target) <= 3 * se
        ok &= good
        rows.append(dict(label=label, p=p, target=target, limit=target if limit is None else limit,
                         se=se, ok=bool(good)))
        print(f"{label}: p={p:.4f} target={target:.4f} limit={rows[-1]['limit']:.4f} se={se:.4f} ok={good}")

    z = math.sqrt(100 / 2) * (res["k1"] - 1)
    for c in (-1, 0, 1):
        check(f"k1 P(Z<={c})", float(np.mean(z <= c)), exact_k1(c), Phi(c))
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
    plt.rcParams.update({"font.size": 9, "font.family": ["Yu Gothic", "MS Gothic"],
                         "mathtext.fontset": "cm", "pdf.fonttype": 42,
                         "axes.unicode_minus": False})
    fig, ax = plt.subplots(1, 3, figsize=(9, 2.9))

    def density(v, edges):
        """区間ごとの密度と、その標準誤差(分母は全反復数 R)。"""
        p = np.histogram(v, bins=edges)[0] / R
        width = np.diff(edges)
        return p / width, np.sqrt(p * (1 - p) / R) / width

    def bars(axis, v, edges, **kw):
        h, se = density(v, edges)
        mid = (edges[:-1] + edges[1:]) / 2
        axis.bar(mid, h, width=np.diff(edges), color="#a9c4e2", **kw)
        axis.errorbar(mid, h, yerr=2 * se, fmt="none", ecolor="#444444", elinewidth=0.6)

    xs = np.linspace(-4, 4, 400)
    bars(ax[0], z, np.linspace(-4, 4, 61))
    ax[0].plot(xs, np.exp(-xs ** 2 / 2) / math.sqrt(2 * math.pi), color="#1F4E79")
    ax[0].set_title(r"$\kappa=1,\ \sqrt{T/2}(\hat\kappa-\kappa)$")
    edges = np.linspace(-4, 14, 73)
    mid = (edges[:-1] + edges[1:]) / 2
    bars(ax[1], res["k0a"] * 10, edges, label="T=10")
    h, se = density(res["k0b"] * 100, edges)
    ax[1].errorbar(mid, h, yerr=2 * se, fmt=".", ms=2.5, color="#A12A2A", elinewidth=0.6, label="T=100")
    ax[1].legend(frameon=False)
    ax[1].set_title(r"$\kappa=0,\ T\hat\kappa$")
    xs2 = np.linspace(-8, 8, 400)
    bars(ax[2], w, np.linspace(-8, 8, 81))
    ax[2].plot(xs2, 1 / (math.pi * (1 + xs2 ** 2)), color="#1F4E79")
    ax[2].set_title(r"$\kappa=-0.5,\ e^{aT}(\hat\kappa-\kappa)/(2a)$")
    for axis in ax:
        axis.set_xlabel("規格化した誤差(無次元)")
        axis.set_ylabel("確率密度")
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
