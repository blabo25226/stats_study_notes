"""第12章の数値実験：ホップ・ラックスの公式（格子上の最小化）と特性曲線法の比較。

乱数は使わない。目的、基準、失敗条件は実行の前に決めた（結果を見て変えない）。
  模型 : m=1 の無次元の自由な粒子、S0(y)=cos y。特性曲線 x = y - t sin y。
  格子 : 出発点 dy=1e-4、x は [-1,1] を 1e-3 刻み。跳びの検出は [-0.005,0.005] を 1e-5 刻み。
  (a) t=0.5, 0.9 : 格子の最小値と、特性曲線の値（二分法で x=X(t,y) を解く）の差 <= 1e-7
  (b) t=2 : 格子の最小値が、特性曲線の3枝の値の最小と 1e-7 以内で一致し、中央の枝より小さい
  (c) 隣り合う x の最小点の差が 0.1 を超える最初の時刻 th を二分法で求め、|th-1| < 0.005
  (d) 失敗条件 : t=2 で中央の枝 y=0 の近くの特性曲線だけを使うと、格子の最小値と 1e-2 以上ずれる
図は ../figs/ch12_num.pdf に書く。
"""
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

FIG = pathlib.Path(__file__).resolve().parent.parent / "figs" / "ch12_num.pdf"
DY = 1e-4


def phi(x, y, t):
    return np.cos(y) + (x - y) ** 2 / (2 * t)


def grid_min(xs, t, lo=-3.7, hi=3.7, chunk=8):
    y = np.arange(lo, hi + DY / 2, DY)
    cy = np.cos(y)
    vals, args = [], []
    for i in range(0, len(xs), chunk):
        a = xs[i:i + chunk, None] - y[None, :]
        a *= a
        a /= 2 * t
        a += cy
        j = np.argmin(a, axis=1)
        vals.append(a[np.arange(len(j)), j])
        args.append(y[j])
    return np.concatenate(vals), np.concatenate(args)


def bisect(f, a, b, n=70):
    fa = f(a)
    for _ in range(n):
        c = 0.5 * (a + b)
        fc = f(c)
        if (fa <= 0) == (fc <= 0):
            a, fa = c, fc
        else:
            b = c
    return 0.5 * (a + b)


def branches(x, t):
    """x = y - t sin y の解すべて（符号の変化を細かい格子で拾い、二分法で詰める）。"""
    y = np.linspace(x - t - 0.5, x + t + 0.5, 4001) + 1.234e-5
    f = y - t * np.sin(y) - x
    idx = np.nonzero(np.sign(f[:-1]) != np.sign(f[1:]))[0]
    return [bisect(lambda z: z - t * np.sin(z) - x, y[i], y[i + 1]) for i in idx]


def main():
    ok = True
    xs = np.linspace(-1, 1, 2001)
    for t in (0.5, 0.9):
        v, _ = grid_min(xs, t)
        c = []
        for x in xs:
            r = branches(x, t)
            assert len(r) == 1
            c.append(phi(x, r[0], t))
        d = np.max(np.abs(v - np.array(c)))
        print(f"(a) t={t}: max diff {d:.2e}")
        ok &= d <= 1e-7

    t = 2.0
    v, _ = grid_min(xs, t)
    cmin = np.array([min(phi(x, r, t) for r in branches(x, t)) for x in xs])
    d = np.max(np.abs(v - cmin))
    r0 = branches(0.0, t)
    central = min(r0, key=abs)
    gap = phi(0.0, central, t) - v[1000]
    print(f"(b) t=2: max diff {d:.2e}, central - min at x=0: {gap:.4f}, roots at 0: {[round(z, 5) for z in r0]}")
    ok &= d <= 1e-7 and gap > 0
    print(f"(d) central branch error at x=0: {gap:.4f} (must be >= 1e-2)")
    ok &= gap >= 1e-2

    near = (np.arange(-500, 500) + 0.5) * 1e-5

    def jump(t):
        _, ys = grid_min(near, t, -1.5, 1.5, chunk=10)
        return np.max(np.abs(np.diff(ys)))

    a, b = 0.95, 1.05
    assert jump(a) < 0.1 < jump(b)
    for _ in range(16):
        c = 0.5 * (a + b)
        if jump(c) > 0.1:
            b = c
        else:
            a = c
    th = 0.5 * (a + b)
    print(f"(c) detected time {th:.5f} (theory t*=1)")
    ok &= abs(th - 1) < 0.005

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    tt = np.linspace(0, 2.2, 100)
    for y in np.linspace(-2.6, 2.6, 27):
        ax[0].plot(y - tt * np.sin(y), tt, color="tab:blue", lw=0.7)
    ax[0].axhline(1.0, color="gray", ls="--", lw=0.8)
    ax[0].set_xlim(-2, 2)
    ax[0].set_ylim(0, 2.2)
    ax[0].set_xlabel("$x$")
    ax[0].set_ylabel("$t$")
    ax[0].text(1.45, 1.1, "$t^*=1$", color="black",
               bbox=dict(facecolor="white", edgecolor="none", pad=2), zorder=5)
    y = np.linspace(-3.6, 3.6, 4000)
    ax[1].plot(y - 2 * np.sin(y), phi(y - 2 * np.sin(y), y, 2.0), color="tab:orange", lw=0.9, label="停留点の値")
    xx = np.linspace(-1.6, 1.6, 401)
    vv, _ = grid_min(xx, 2.0)
    ax[1].plot(xx, vv, color="black", lw=2.4, label="最小値")
    ax[1].set_xlim(-1.6, 1.6)
    ax[1].set_ylim(-0.6, 1.3)
    ax[1].set_xlabel("$x$")
    ax[1].set_ylabel("$S(x,2)$")
    ax[1].legend(frameon=False, loc="lower center",
                 prop={"family": ["Yu Gothic", "MS Gothic"]})
    fig.tight_layout()
    fig.savefig(FIG)
    print("saved", FIG.name)
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
