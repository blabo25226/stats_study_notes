"""第21章の数値実験：離散ルジャンドル変換を2回行い、凸包が得られることを確かめる（乱数なし）。

実行の前に固定した条件（結果を見た後で変えない）
--------------------------------------------------
対象      f(x) = (x^2-1)^2 を区間 [-2, 2] で扱う。理論の二重共役 f**(x) は |x|<=1 で 0、ほかは f(x)。
x の格子  [-2, 2] の幅 dx の等間隔格子（両端を含む）
傾きの格子 [-S, S] の幅 ds の等間隔格子（両端を含む）。S = 24 = f'(2)
格子の組  (dx, ds) = (0.02, 0.2), (0.01, 0.1), (0.005, 0.05)

誤差の上界（格子の幅から先に導いたもの。g は2回の離散変換の結果、x は x の格子点）
    -2*ds <= g(x) - f**(x) <= M2*dx^2/8,     M2 = max|f''| = 44
    上側：1回目の離散変換は、最大点から dx/2 以内の格子点をとるので、真の共役より高々 M2*dx^2/8 小さい
          （内部の最大点では1次の項が消える。端の最大点は格子点なので損失0）。
    下側：2回目は傾き s* = (f**)'(x) から ds/2 以内の格子点をとる。目的関数の s についての
          傾きは x - x'（x' は [-2,2] の点）で絶対値 4 以下なので、損失は 2*ds 以下。

合格の基準
    (1) 3組すべてで -2*ds - tol <= g - f** <= M2*dx^2/8 + tol（tol = 1e-10）
    (2) 負の対照1：凸な f(x) = x^2（S=4, M2=2）は、2回の変換で元の値に同じ形の上界の中で戻る
        -2*ds - tol <= g - f <= M2*dx^2/8 + tol
    (3) 負の対照2：二重井戸では、|x|<1 での max(f - g) >= 0.5（元の f には戻らない）
"""
import platform
import sys

import numpy as np

TOL = 1e-10
GRIDS = [(0.02, 0.2), (0.01, 0.1), (0.005, 0.05)]


def grid(a: float, h: float) -> np.ndarray:
    n = int(round(2 * a / h))
    return np.linspace(-a, a, n + 1)


def double_transform(f, dx: float, ds: float, S: float):
    x = grid(2.0, dx)
    s = grid(S, ds)
    fx = f(x)
    sx = np.outer(s, x)  # (傾き, x)
    conj = (sx - fx[None, :]).max(axis=1)
    back = (sx - conj[:, None]).max(axis=0)
    return x, fx, back


def main() -> int:
    ok = True
    print("python", sys.version.split()[0], "numpy", np.__version__, platform.system())
    well = lambda x: (x * x - 1) ** 2
    for dx, ds in GRIDS:
        x, fx, g = double_transform(well, dx, ds, 24.0)
        env = np.where(np.abs(x) <= 1, 0.0, fx)
        d = g - env
        lo, hi = -2 * ds, 44 * dx * dx / 8
        p1 = bool(d.min() >= lo - TOL and d.max() <= hi + TOL)
        gap = float((fx - g)[np.abs(x) < 1].max())
        p3 = gap >= 0.5
        print(f"double well dx={dx} ds={ds}: min {d.min():+.3e} max {d.max():+.3e} "
              f"bounds [{lo:+.3e}, {hi:+.3e}] pass={p1} ; max(f-g) on |x|<1 = {gap:.4f} pass={p3}")
        ok &= p1 and p3
        x, fx, g = double_transform(lambda t: t * t, dx, ds, 4.0)
        d = g - fx
        hi = 2 * dx * dx / 8
        p2 = bool(d.min() >= lo - TOL and d.max() <= hi + TOL)
        print(f"convex x^2  dx={dx} ds={ds}: min {d.min():+.3e} max {d.max():+.3e} "
              f"bounds [{lo:+.3e}, {hi:+.3e}] pass={p2}")
        ok &= p2
    print("ALL PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
