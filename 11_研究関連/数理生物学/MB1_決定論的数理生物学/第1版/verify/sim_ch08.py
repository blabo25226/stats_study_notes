"""MB1 第8章の数値実験と図。合否の基準は、実行の前にここに書いて固定した。乱数は使わない。

共通: ハッチンソン方程式 N'(t) = r N(t) (1 - N(t - tau)/K), r = K = 1, 初期関数 phi = 0.5。
      4次のルンゲ・クッタ法。遅れた値は過去の格子点の値から補間する（3次エルミートか1次）。

(A) tau = 1。[0, 2 tau] は手で解けるので、格子点での差の最大値を測る。m = 20, 40, 80, 160。
    次数 = log(e_i/e_{i+1}) / log(D_i/D_{i+1})（D は刻み）。基準:
      刻み tau/m,       3次エルミート: 3つの次数がすべて [3.7, 4.3]
      刻み tau/(m+1/2), 3次エルミート: すべて [1.7, 2.3]
      刻み tau/m,       1次補間:       すべて [1.7, 2.3]
(B) c = r tau = 1.4, 1.5, 1.65, 1.8。刻み tau/100、3次エルミート、t = 600 まで。
    [500, 600] の振れ幅 A = (max - min)/2。基準: c = 1.4, 1.5 で A < 1e-3、c = 1.65, 1.8 で A > 0.1、
    刻みを半分にした A との差が 1e-3 未満。
(C) tau = 1.2。アーラン分布の鎖 (n = 4, 16, 64, 256, 率 n/tau) と固定した遅れの解の、[0, 10] での差の最大値。
    刻みは両方 1e-3。基準: n とともに狭義に減り、n = 256 で 0.02 未満。
"""
import math
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

FIGS = pathlib.Path(__file__).resolve().parent.parent / "figs"
PHI = 0.5


def solve(tau, step, t_end, interp="hermite"):
    """格子点の値を返す。step は刻み。遅れた値は phi か、格子の値の補間。"""
    nsteps = int(round(t_end / step))
    ys = [PHI]
    ds = []  # 格子点での右側の微分

    def delayed(s):
        if s <= 0:
            return PHI
        i = min(int(s / step + 1e-9), len(ys) - 2)
        th = s / step - i
        y0, y1 = ys[i], ys[i + 1]
        if interp == "linear":
            return y0 + th * (y1 - y0)
        d0, d1 = ds[i], ds[i + 1]
        t2, t3 = th * th, th * th * th
        return ((2 * t3 - 3 * t2 + 1) * y0 + (t3 - 2 * t2 + th) * step * d0
                + (-2 * t3 + 3 * t2) * y1 + (t3 - t2) * step * d1)

    def f(x, y):
        return x * (1 - y)

    for n in range(nsteps):
        t = n * step
        x = ys[n]
        k1 = f(x, delayed(t - tau))
        if len(ds) == n:
            ds.append(k1)
        ymid = delayed(t + step / 2 - tau)
        k2 = f(x + step / 2 * k1, ymid)
        k3 = f(x + step / 2 * k2, ymid)
        # t + step - tau が現在の区間の内側になることはない（step < tau）
        yend = delayed(t + step - tau)
        k4 = f(x + step * k3, yend)
        ys.append(x + step / 6 * (k1 + 2 * k2 + 2 * k3 + k4))
        ds.append(f(ys[-1], delayed(t + step - tau)))
    return np.array(ys)


def exact(t, tau):
    mu = 1 - PHI
    if t <= tau:
        return PHI * math.exp(mu * t)
    ntau = PHI * math.exp(mu * tau)
    u = t - tau
    return ntau * math.exp(u - PHI / mu * (math.exp(mu * u) - 1))


def chain(n, tau, step, t_end):
    a = n / tau
    y = np.full(n + 1, PHI)

    def f(v):
        d = np.empty_like(v)
        d[0] = v[0] * (1 - v[n])
        d[1:] = a * (v[:-1] - v[1:])
        return d

    out = [PHI]
    for _ in range(int(round(t_end / step))):
        k1 = f(y)
        k2 = f(y + step / 2 * k1)
        k3 = f(y + step / 2 * k2)
        k4 = f(y + step * k3)
        y = y + step / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        out.append(y[0])
    return np.array(out)


def main():
    ok = True
    tau = 1.0
    for name, half, interp, lo, hi in [("hermite tau/m", 0.0, "hermite", 3.7, 4.3),
                                       ("hermite tau/(m+1/2)", 0.5, "hermite", 1.7, 2.3),
                                       ("linear tau/m", 0.0, "linear", 1.7, 2.3)]:
        errs, steps = [], []
        for m in [20, 40, 80, 160]:
            step = tau / (m + half)
            t_end = 2 * tau
            y = solve(tau, step, t_end, interp)
            err = max(abs(v - exact(i * step, tau)) for i, v in enumerate(y))
            errs.append(err)
            steps.append(step)
        orders = [math.log(errs[i] / errs[i + 1]) / math.log(steps[i] / steps[i + 1]) for i in range(3)]
        passed = all(lo <= p <= hi for p in orders)
        ok &= passed
        print(f"(A) {name}: errors {['%.3e' % e for e in errs]} orders {['%.3f' % p for p in orders]} "
              f"{'PASS' if passed else 'FAIL'}")

    for c in [1.4, 1.5, 1.65, 1.8]:
        amps = []
        for m in [100, 200]:
            step = c / m
            y = solve(c, step, 600.0)
            t = np.arange(len(y)) * step
            w = y[(t >= 500) & (t <= 600)]
            amps.append((w.max() - w.min()) / 2)
        passed = (amps[0] < 1e-3 if c < math.pi / 2 else amps[0] > 0.1) and abs(amps[0] - amps[1]) < 1e-3
        ok &= passed
        print(f"(B) c={c}: A={amps[0]:.6f} (half step {amps[1]:.6f}) {'PASS' if passed else 'FAIL'}")

    tau, step, t_end = 1.2, 1e-3, 10.0
    ref = solve(tau, step, t_end)
    diffs = []
    for n in [4, 16, 64, 256]:
        diffs.append(float(np.max(np.abs(chain(n, tau, step, t_end) - ref))))
    passed = all(diffs[i + 1] < diffs[i] for i in range(3)) and diffs[-1] < 0.02
    ok &= passed
    print(f"(C) sup differences n=4,16,64,256: {['%.5f' % d for d in diffs]} {'PASS' if passed else 'FAIL'}")

    # 図（本文の冒頭）
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.2), sharey=True)
    for ax, tau in zip(axes, [0.2, 1.0, 1.9]):
        step = tau / 100
        y = solve(tau, step, 30.0)
        ax.plot(np.arange(len(y)) * step, y, lw=1.2, color="#1F4E79")
        ax.axhline(1.0, color="0.6", lw=0.7, ls="--")
        ax.set_title(rf"$\tau={tau}$")
        ax.set_xlabel(r"$t$")
        ax.set_xlim(0, 30)
    axes[0].set_ylabel(r"$N(t)$")
    fig.tight_layout()
    FIGS.mkdir(exist_ok=True)
    fig.savefig(FIGS / "ch08_intro.pdf", metadata={"CreationDate": None})
    print("ALL PASS" if ok else "SOME FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
