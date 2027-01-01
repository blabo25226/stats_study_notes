"""第4章の数値実験：2次元周期境界の渦度方程式を擬スペクトル法（2/3則、RK4）で解く。

合否の基準と失敗の条件（実行の前に固定し、結果を見た後で変えない）
(i)  テイラー・グリーン渦 omega = 2 sin x sin y、nu=0.5、領域 [0,2pi]^2、t=1.6 まで。
     E(t)/E(0) を exp(-4 nu t) と比べる。格子 N=16、刻み dt=0.08, 0.04, 0.02。
     合格：相対誤差が刻みとともに単調に減り、隣り合う誤差の次数が [3.7, 4.3]、dt=0.02 で 1e-7 未満。
     N=32（dt=0.02）の E(t) が N=16 と 1e-10 以内で一致する（この解は1つの波数で、空間誤差は丸めだけ）。
(ii) 力学的相似。流れ関数 psi* = sin x sin y + 0.5 cos 2x sin y + 0.3 sin(x+2y) を初期値にし、
     次元のある方程式を (L,U,nu) で解いて t*=5 の無次元渦度 omega L/U を比べる。
     A: L=1, U=1, nu=0.01 (Re=100)、N=64、無次元刻み 0.02
     B: L=0.1, U=3, nu=0.003 (Re=100)、N=96、無次元刻み 0.025
     C: Aと同じで nu=0.02 (Re=50)
     合格：A と B の L2 相対差 < 1e-5。負の対照：A と C の相対差 > 0.05。
     失敗の条件：上のどれかを外せば非0で終わる。シードを使わない（決定論的）。

実行後の追記（合否の基準は変えていない。格子だけを後から変えた）
     1回目（上の A: N=64、B: N=96）は (ii) が不合格で、A と B の相対差は 1.08e-3 だった。
     A を N=192、刻み 0.01 の計算と比べると差は N=64 で 1.1e-3、N=96 で 8e-7、N=128 で 5e-8 で、
     原因は A の格子の粗さだった。判定は A と C を N=128 にした2回目で行う。1回目の値も表示する。
"""
import sys

import numpy as np
import scipy


def solve(N, L, U, nu, omega0, t_end, dt):
    """領域 [0, 2 pi L]^2。omega0(x*, y*) は無次元の渦度。戻り値は次元つきの渦度（N×N）。"""
    x = np.arange(N) * 2 * np.pi * L / N
    X, Y = np.meshgrid(x, x, indexing="ij")
    k = np.fft.fftfreq(N, 1.0 / N) / L
    KX, KY = np.meshgrid(k, k, indexing="ij")
    K2 = KX**2 + KY**2
    K2i = np.where(K2 == 0, 1.0, K2)
    mask = (np.abs(KX) * L <= N / 3) & (np.abs(KY) * L <= N / 3)
    wh = np.fft.fft2(U / L * omega0(X / L, Y / L)) * mask

    def rhs(wh):
        psi = wh / K2i
        u = np.real(np.fft.ifft2(1j * KY * psi))
        v = np.real(np.fft.ifft2(-1j * KX * psi))
        wx = np.real(np.fft.ifft2(1j * KX * wh))
        wy = np.real(np.fft.ifft2(1j * KY * wh))
        return -np.fft.fft2(u * wx + v * wy) * mask - nu * K2 * wh

    steps = int(round(t_end / dt))
    assert abs(steps * dt - t_end) < 1e-9 * t_end
    for _ in range(steps):
        k1 = rhs(wh)
        k2 = rhs(wh + 0.5 * dt * k1)
        k3 = rhs(wh + 0.5 * dt * k2)
        k4 = rhs(wh + dt * k3)
        wh = wh + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return np.real(np.fft.ifft2(wh))


def energy(w, L=1.0):
    N = w.shape[0]
    k = np.fft.fftfreq(N, 1.0 / N) / L
    KX, KY = np.meshgrid(k, k, indexing="ij")
    K2 = KX**2 + KY**2
    K2[0, 0] = 1
    wh = np.fft.fft2(w) / N**2
    return 0.5 * np.sum(np.abs(wh) ** 2 / K2)


def main():
    print("python", sys.version.split()[0], "numpy", np.__version__, "scipy", scipy.__version__)
    # (i)
    tg = lambda x, y: 2 * np.sin(x) * np.sin(y)
    nu, T = 0.5, 1.6
    g = np.arange(16) * 2 * np.pi / 16
    E0 = energy(tg(*np.meshgrid(g, g, indexing="ij")))
    errs = []
    for dt in (0.08, 0.04, 0.02):
        E = energy(solve(16, 1, 1, nu, tg, T, dt))
        errs.append(abs(E / E0 / np.exp(-4 * nu * T) - 1))
    orders = [np.log2(errs[i] / errs[i + 1]) for i in range(2)]
    E32 = energy(solve(32, 1, 1, nu, tg, T, 0.02))
    E16 = energy(solve(16, 1, 1, nu, tg, T, 0.02))
    print("TG errors", ["%.2e" % e for e in errs], "orders", ["%.2f" % o for o in orders], "N16/32 diff %.1e" % abs(E32 / E16 - 1))
    ok1 = errs[0] > errs[1] > errs[2] and all(3.7 <= o <= 4.3 for o in orders) and errs[2] < 1e-7 and abs(E32 / E16 - 1) < 1e-10

    # (ii)
    def init(x, y):
        # omega = -Laplacian psi
        return (2 * np.sin(x) * np.sin(y) + 0.5 * 5 * np.cos(2 * x) * np.sin(y) + 0.3 * 5 * np.sin(x + 2 * y))

    def run(N, L, U, nu, dts):
        w = solve(N, L, U, nu, init, 5 * L / U, dts * L / U) * L / U
        # 共通の点で比べるためフーリエ係数（|k|<=20）を使う
        wh = np.fft.fft2(w) / N**2
        idx = np.r_[0:21, -20:0]
        return wh[np.ix_(idx, idx)]

    first = run(64, 1.0, 1.0, 0.01, 0.02)
    A = run(128, 1.0, 1.0, 0.01, 0.02)
    B = run(96, 0.1, 3.0, 0.003, 0.025)
    C = run(128, 1.0, 1.0, 0.02, 0.02)
    dAB = np.linalg.norm(A - B) / np.linalg.norm(A)
    dAC = np.linalg.norm(A - C) / np.linalg.norm(A)
    print("1st run (A: N=64) A-B %.2e : FAIL" % (np.linalg.norm(first - B) / np.linalg.norm(first)))
    print("similarity diff A-B %.2e  A-C %.3f" % (dAB, dAC))
    ok2 = dAB < 1e-5 and dAC > 0.05
    print("PASS" if ok1 and ok2 else "FAIL", ok1, ok2)
    sys.exit(0 if ok1 and ok2 else 1)


if __name__ == "__main__":
    main()
