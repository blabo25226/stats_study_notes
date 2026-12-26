"""第12章の数値実験。

以下の目的・シード・標本数・刻み・合格の基準は、最初の実行の前に書いた。実行後に変えない。
独立なシード3個（SeedSequence(20261227).spawn(3)）のそれぞれで判定する。
比較は1シードあたり 6 + 3 + 2 個、全部で33個で、ずれの基準は z=3.6（両側確率 約0.005/33 より少し緩い 3.2e-4）。

実験A  位置の周辺分布は摩擦によらず exp(-U/Theta) か
  U = x^2/2 + 1.5 cos 2x、Theta=1、m=1、gamma=0.5, 2, 8。初期値 (0,0)、T=40、道の数 20000、
  BAOAB 法、刻み h=0.05（離散化の誤差を見るため h=0.1 も実行する。h=0.1 は判定に使わない）。
  統計量 E X^2 と E cos 2X を、数値積分の厳密値と比べる。
  合格：|推定-厳密| <= 3.6 SE + delta（delta は離散化と有限の T の分で、E X^2 は 0.02、E cos2X は 0.01）、
  かつ SE <= 0.02（E cos 2X は値が小さいので絶対値で判定）。
実験B  一定の摩擦の過減衰極限の次数
  F(x) = -2 sin x、gamma=Theta=1、T=1、xi=0、初速は熱平衡。m=0.1, 0.05, 0.025, 0.0125, 0.00625。
  刻み h=1.25e-4、道の数 4000。同じブラウン運動で X^m と Y を作る。
  両対数の最小二乗の傾きについて、合格：E|X_1-Y_1|^2 の傾きが [0.9, 1.1]、
  格子の上の E sup|X-Y|^2 の傾きが [0.6, 0.95] で、前者より 0.05 以上小さい。
  さらに F=0 では E|X_1-Y_1|^2 の厳密値 (m/gamma^2)(1-e^{-1/tau})^2 + D tau (1-e^{-2/tau}) と
  3.6 SE の範囲で一致する（m=0.025 の1個。離散化の誤差はない）。
実験C  位置に依存する摩擦
  gamma(x) = 1/(1+tanh(x)/2)、Theta=1、U=0、X0=0、初速は熱平衡、T=1、m=0.01、
  BAOAB 法（O の段で現在の x の gamma を使う）、刻み h=0.001、道の数 40000。
  合格：|E X_1 - 0.3220| <= 3.6 SE + 0.02（0.3220 は極限の E Y_1。check_ch12.py で格子の解法により求める。
  0.02 は有限の m と刻みの分）、かつ |E X_1| >= 5 SE（素朴な式の 0 と区別できる）。
"""
import concurrent.futures as cf
import pathlib
import sys

import numpy as np
import scipy
from scipy.integrate import quad

SEEDS = np.random.SeedSequence(20261227).spawn(3)
Z = 3.6


def U_A(x):
    return x * x / 2 + 1.5 * np.cos(2 * x)


def exact_A():
    Zc = quad(lambda x: np.exp(-U_A(x)), -12, 12)[0]
    return (quad(lambda x: x * x * np.exp(-U_A(x)), -12, 12)[0] / Zc,
            quad(lambda x: np.cos(2 * x) * np.exp(-U_A(x)), -12, 12)[0] / Zc)


def run_A(rng, gamma, h, n=20000, T=40.0):
    x, v = np.zeros(n), np.zeros(n)
    c = np.exp(-gamma * h)
    s = np.sqrt(1 - c * c)
    F = lambda x: -x + 3 * np.sin(2 * x)
    f = F(x)
    for _ in range(int(round(T / h))):
        v += 0.5 * h * f
        x += 0.5 * h * v
        v = c * v + s * rng.standard_normal(n)
        x += 0.5 * h * v
        f = F(x)
        v += 0.5 * h * f
    return x


def run_B(rng, ms, F_on, n=4000, T=1.0, h=1.25e-4):
    steps = int(round(T / h))
    ms = np.asarray(ms)[:, None]
    tau = ms
    a = np.exp(-h / tau)
    var_I = tau / 2 * (1 - np.exp(-2 * h / tau))
    cov = tau * (1 - a)
    c1 = cov / h
    c2 = np.sqrt(np.maximum(var_I - cov**2 / h, 0))
    F = (lambda x: -2 * np.sin(x)) if F_on else (lambda x: 0 * x)
    X = np.zeros((len(ms), n))
    V = rng.standard_normal((len(ms), n)) / np.sqrt(ms)
    Y = np.zeros(n)
    sup = np.zeros((len(ms), n))
    r2 = np.sqrt(2.0)
    for _ in range(steps):
        dW = np.sqrt(h) * rng.standard_normal(n)
        I = c1 * dW + c2 * rng.standard_normal((len(ms), n))
        f = F(X)
        Vn = a * V + (1 - a) * f + r2 / ms * I
        X = X + f * h + r2 * dW - tau * (Vn - V)
        V = Vn
        Y = Y + F(Y) * h + r2 * dW
        D = X - Y
        np.maximum(sup, D * D, out=sup)
    return (X - Y)**2, sup


def run_C(rng, m=0.01, h=0.001, n=40000, T=1.0):
    x = np.zeros(n)
    v = rng.standard_normal(n) / np.sqrt(m)
    for _ in range(int(round(T / h))):
        x += 0.5 * h * v
        gam = 1 / (1 + np.tanh(x) / 2)
        c = np.exp(-gam * h / m)
        v = c * v + np.sqrt((1 - c * c) / m) * rng.standard_normal(n)
        x += 0.5 * h * v
    return x


def mse(a):
    return a.mean(), a.std(ddof=1) / np.sqrt(a.size)


def one_seed(k):
    ss = SEEDS[k].spawn(4)
    out = {}
    rA = np.random.default_rng(ss[0])
    for gam in [0.5, 2.0, 8.0]:
        for h in [0.05, 0.1]:
            x = run_A(rA, gam, h)
            out["A", gam, h] = (mse(x * x), mse(np.cos(2 * x)))
            if k == 0 and h == 0.05:
                out["hist", gam] = np.histogram(x, bins=60, range=(-4, 4), density=True)[0]
    ms = [0.1, 0.05, 0.025, 0.0125, 0.00625]
    d, sup = run_B(np.random.default_rng(ss[1]), ms, True)
    out["B"] = ([mse(r) for r in d], [mse(r) for r in sup])
    d0, _ = run_B(np.random.default_rng(ss[2]), [0.025], False)
    out["B0"] = mse(d0[0])
    out["C"] = mse(run_C(np.random.default_rng(ss[3])))
    return out


def main():
    print(f"python {sys.version.split()[0]}, numpy {np.__version__}, scipy {scipy.__version__}")
    ex2, exc = exact_A()
    print(f"A exact: E X^2={ex2:.5f}, E cos2X={exc:.5f}")
    with cf.ProcessPoolExecutor(3) as pool:
        res = list(pool.map(one_seed, range(3)))
    passed = []
    ms = np.array([0.1, 0.05, 0.025, 0.0125, 0.00625])
    exact_B0 = 0.025 * (1 - np.exp(-40))**2 + 0.025 * (1 - np.exp(-80))
    for k, r in enumerate(res):
        print(f"--- seed {k}")
        for gam in [0.5, 2.0, 8.0]:
            for h in [0.05, 0.1]:
                (a, sa), (b, sb) = r["A", gam, h]
                line = f"A gamma={gam} h={h}: X2={a:.4f} (SE {sa:.4f}), cos={b:.4f} (SE {sb:.4f})"
                if h == 0.05:
                    o1 = abs(a - ex2) <= Z * sa + 0.02 and sa <= 0.02 * ex2
                    o2 = abs(b - exc) <= Z * sb + 0.01 and sb <= 0.02
                    passed += [o1, o2]
                    line += f"  {'OK' if o1 and o2 else 'NG'}"
                print(line)
        d, sup = r["B"]
        sd = np.polyfit(np.log(ms), np.log([q[0] for q in d]), 1)[0]
        ssup = np.polyfit(np.log(ms), np.log([q[0] for q in sup]), 1)[0]
        print("B E|D_1|^2:", " ".join(f"{q[0]:.5f}({q[1]:.5f})" for q in d), f"slope {sd:.3f}")
        print("B E sup   :", " ".join(f"{q[0]:.5f}({q[1]:.5f})" for q in sup), f"slope {ssup:.3f}")
        b0, sb0 = r["B0"]
        print(f"B0: {b0:.6f} (SE {sb0:.6f}) exact {exact_B0:.6f}")
        c, sc = r["C"]
        print(f"C: E X_1={c:.4f} (SE {sc:.4f})")
        o = [0.9 <= sd <= 1.1, 0.6 <= ssup <= 0.95 and ssup <= sd - 0.05,
             abs(b0 - exact_B0) <= Z * sb0, abs(c - 0.3220) <= Z * sc + 0.02, abs(c) >= 5 * sc]
        passed += o
        print("B/C:", ["OK" if q else "NG" for q in o])
    print(f"合格 {sum(passed)}/{len(passed)}")
    figures(res, ms, ex2)
    sys.exit(0 if all(passed) else 1)


def figures(res, ms, ex2):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figs = pathlib.Path(__file__).resolve().parent.parent / "figs"
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.3))
    edges = np.linspace(-4, 4, 61)
    mid = (edges[:-1] + edges[1:]) / 2
    Zc = quad(lambda x: np.exp(-U_A(x)), -12, 12)[0]
    for gam, st in [(0.5, "o"), (2.0, "s"), (8.0, "^")]:
        ax[0].plot(mid, res[0]["hist", gam], st, ms=3, mfc="none", label=rf"$\gamma={gam}$")
    ax[0].plot(mid, np.exp(-U_A(mid)) / Zc, "k-", lw=1, label=r"$e^{-U/\Theta}/Z$")
    ax[0].set_xlabel("x")
    ax[0].set_ylabel("density of X(40)")
    ax[0].legend(fontsize=8)
    d = [np.mean([r["B"][0][i][0] for r in res]) for i in range(len(ms))]
    s = [np.mean([r["B"][1][i][0] for r in res]) for i in range(len(ms))]
    ax[1].loglog(ms, s, "s-", label=r"$E\,\sup_{t\leq1}|X-Y|^2$")
    ax[1].loglog(ms, d, "o-", label=r"$E\,|X_1-Y_1|^2$")
    ax[1].loglog(ms, d[0] * ms / ms[0], "k--", lw=0.8, label="slope 1")
    ax[1].set_xlabel("m")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(figs / "ch12_sim.pdf")


if __name__ == "__main__":
    main()
