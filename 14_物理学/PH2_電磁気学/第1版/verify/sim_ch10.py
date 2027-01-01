"""第10章の数値実験：ローレンツゲージ条件を格子の上で調べる（乱数は使わない決定論的な計算）。

単位は c = eps0 = mu0 = 1。周期区間 [0,1]、dx = 1/N、dt = dx/2、N = 50,100,200,400。
phi は整数の点と時刻、A は半整数の点と時刻に置く（中心差分）。
源 J = sin^2(pi t) cos(2 pi x)、rho は差分の連続の式を厳密にみたすように J から作る。
解析解 phi = F sin(2 pi x)、A = G cos(2 pi x)、F' = 2 pi G、G'' + 4 pi^2 G = sin^2(pi t)、初期値 0。

合格の基準（実行の前に固定した）:
 (a) 連続の式をみたす設定で max|g| < 1e-10（全N）。
 (b) t=1 の phi, A の最大誤差の次数が 2 +- 0.2。
 (c) A の式の J を 1.1 倍する（rho は変えない）と max|g| > 1e-3（全N）。
 (d) rho に定常な 0.1 sin(2 pi x) を足し、初期のポテンシャルは 0 のままにすると、
     g の理論値は 0.1 sin(2 pi x) sin(2 pi t)/(2 pi)。差の次数が 2 +- 0.2。
不合格なら非0で終了する。出力の表と図は本文の tab:10-num に対応する。
"""
import sys
import numpy as np
from scipy.integrate import solve_ivp

k = 2 * np.pi
Ns = [50, 100, 200, 400]


def src(t):
    return np.sin(np.pi * t) ** 2


def exact(T):
    def f(t, y):
        G, dG, F = y
        return [dG, src(t) - k**2 * G, k * G]

    sol = solve_ivp(f, (0, T), [0, 0, 0], rtol=1e-12, atol=1e-14)
    G, _, F = sol.y[:, -1]
    return F, G


def run(N, jfac=1.0, extra=0.0):
    dx = 1.0 / N
    dt = dx / 2
    nsteps = round(1.0 / dt)
    xi = np.arange(N) * dx
    xh = xi + dx / 2
    lap = lambda u: (np.roll(u, -1) - 2 * u + np.roll(u, 1)) / dx**2
    phi_prev = np.zeros(N)
    phi = np.zeros(N)  # n=0
    Am = np.zeros(N)   # A^{-1/2}
    A = np.zeros(N)    # A^{1/2}
    rho = np.zeros(N)  # n=0 の電荷（連続の式から作る部分）
    gmax = 0.0
    g_dev = 0.0
    # 第1段：phi^1 は phi^{-1}=0 と整合する形で作る
    phi_next = dt**2 / 2 * (lap(phi) + rho + extra * np.sin(k * xi))
    for n in range(nsteps):
        g = (phi_next - phi) / dt + (A - np.roll(A, 1)) / dx  # g^{n+1/2}
        th = (n + 0.5) * dt
        ref = extra * np.sin(k * xi) * np.sin(k * th) / k
        gmax = max(gmax, np.abs(g).max())
        g_dev = max(g_dev, np.abs(g - ref).max())
        J = src(th) * np.cos(k * xh)
        rho_next = rho - dt / dx * (J - np.roll(J, 1))
        A_next = 2 * A - Am + dt**2 * (lap(A) + jfac * J)
        phi_new = 2 * phi_next - phi + dt**2 * (lap(phi_next) + rho_next + extra * np.sin(k * xi))
        Am, A = A, A_next
        phi, phi_next = phi_next, phi_new
        rho = rho_next
    # この時点で phi は t = nsteps*dt = 1、A は 1+dt/2
    F, _ = exact(1.0)
    _, G = exact(1.0 + dt / 2)
    err = max(np.abs(phi - F * np.sin(k * xi)).max(), np.abs(A - G * np.cos(k * xh)).max())
    return gmax, err, g_dev


def orders(v):
    return [np.log2(v[i] / v[i + 1]) for i in range(len(v) - 1)]


base = [run(N) for N in Ns]
bad = [run(N, jfac=1.1) for N in Ns]
gauss = [run(N, extra=0.1) for N in Ns]
print("N  a:max|g|  b:err  c:max|g|  d:|g-theory|")
for N, b, c, d in zip(Ns, base, bad, gauss):
    print(N, f"{b[0]:.2e} {b[1]:.2e} {c[0]:.2e} {d[2]:.2e}")
ob = orders([b[1] for b in base])
od = orders([d[2] for d in gauss])
print("orders b", np.round(ob, 3), "d", np.round(od, 3))
ok = (all(b[0] < 1e-10 for b in base)
      and all(abs(o - 2) <= 0.2 for o in ob)
      and all(c[0] > 1e-3 for c in bad)
      and all(abs(o - 2) <= 0.2 for o in od))
print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
