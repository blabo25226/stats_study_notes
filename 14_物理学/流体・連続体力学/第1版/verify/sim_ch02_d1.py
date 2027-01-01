"""PH9 第2章 演習2.8の数値実験 (verify/sim_ch02_d1.py).

周期区間 [0, 2π) の非粘性バーガース方程式 u_t + u u_x = 0、u_0 = 1 + 0.8 sin x を
1次精度の3通りの方法で解く（決定論的。乱数は使わない）。
  (i)   保存形 u_t + (u^2/2)_x = 0 の有限体積法（風上流束）
  (ii)  保存形 (u^2)_t + (2u^3/3)_x = 0 の有限体積法（q = u^2、流束 (2/3) q^{3/2}、風上）
  (iii) 非保存形 u_t + u u_x = 0 の風上差分
時間は前進オイラー法。CFL 数は 0.4（特性速度は3つとも u、max u = 1.8）。

【合否基準（結果を見る前に固定）】
C1: t=0.8（滑らかな解）で、特性曲線による解との L^1 誤差の収束次数
    log2(e(1600)/e(3200)) が3方法とも [0.8, 1.2]。
C2: t=2.5 で、(i) の ∫u dx と (ii) の ∫u^2 dx の相対変化が、全ステップを通じて < 1e-13。
C3: t=2.5、N=3200 で、(i) の衝撃波の位置と π+2.5 の差が 0.02 未満。
(ii)(iii) の衝撃波の位置と前後の値は、合否を付けずに記録する。
衝撃波の位置は u の下がりが最大の隣り合う2セルの境目、前後の値は u の最大値と最小値とする。
"""

import math
import sys
import numpy as np

CFL = 0.4
UMAX = 1.8


def u0(x):
    return 1.0 + 0.8 * np.sin(x)


def solve(method, N, t_end):
    dx = 2.0 * np.pi / N
    x = (np.arange(N) + 0.5) * dx
    steps = int(math.ceil(t_end / (CFL * dx / UMAX)))
    lam = (t_end / steps) / dx
    u = u0(x)
    q = u * u
    m1 = np.sum(u)
    m2 = np.sum(q)
    drift = 0.0
    for _ in range(steps):
        if method == "i":
            f = 0.5 * u * u
            u = u - lam * (f - np.roll(f, 1))
            drift = max(drift, abs(np.sum(u) - m1) / m1)
        elif method == "ii":
            f = (2.0 / 3.0) * q * np.sqrt(q)
            q = q - lam * (f - np.roll(f, 1))
            u = np.sqrt(q)
            drift = max(drift, abs(np.sum(q) - m2) / m2)
        else:
            u = u - lam * u * (u - np.roll(u, 1))
        assert u.min() > 0.0
    return x, u, dx, drift


def exact_smooth(x, t):
    X = x - t
    for _ in range(60):
        X = X - (X + u0(X) * t - x) / (1.0 + 0.8 * t * np.cos(X))
    assert np.max(np.abs(X + u0(X) * t - x)) < 1e-12
    return u0(X)


def main():
    print(f"Python {sys.version.split()[0]}, NumPy {np.__version__}")
    for m in ("i", "ii", "iii"):
        err = []
        for N in (1600, 3200):
            x, u, dx, _ = solve(m, N, 0.8)
            err.append(float(np.sum(np.abs(u - exact_smooth(x, 0.8))) * dx))
        order = math.log2(err[0] / err[1])
        print(f"C1 ({m}): L1={err[0]:.3e}, {err[1]:.3e}, order={order:.3f}")
        assert 0.8 <= order <= 1.2

    x_ref = math.pi + 2.5
    for m in ("i", "ii", "iii"):
        for N in (800, 1600, 3200):
            x, u, dx, drift = solve(m, N, 2.5)
            j = int(np.argmax(u - np.roll(u, -1)))
            xs = ((j + 1) * dx) % (2.0 * math.pi)
            print(f"t=2.5 ({m:>3}) N={N:4d}: x_s={xs:.3f}, max u={u.max():.3f}, min u={u.min():.3f}, "
                  f"mean u={u.mean():.3f}, mean u^2={np.mean(u * u):.3f}, drift={drift:.1e}")
            if m in ("i", "ii"):
                assert drift < 1e-13, "C2 failed"
            if m == "i" and N == 3200:
                assert abs(xs - x_ref) < 0.02, "C3 failed"

    # (i) の厳密値: 衝撃波は x = π + t、前後の値は 1 ± 0.8 sin θ、θ = 2 sin θ (θ>0)
    th = 2.0
    for _ in range(50):
        th -= (th - 2.0 * math.sin(th)) / (1.0 - 2.0 * math.cos(th))
    print(f"exact (i): x_s={x_ref:.4f}, theta={th:.4f}, u_l={1 + 0.8 * math.sin(th):.3f}, u_r={1 - 0.8 * math.sin(th):.3f}")
    print("ALL D1 CRITERIA C1-C3 PASSED")


if __name__ == "__main__":
    main()
