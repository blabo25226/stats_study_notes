"""第8章の数値実験（乱数は使わない。numpy と scipy だけ）。

合格の基準と失敗の条件（実行の前に固定した。結果を見て変えない）。

(i) 球の解の応力を面積分する。速度勾配は複素ステップ微分で求める。
    合格 S1: 半径 a, 1.5a, 3a, 10a の球面の力が -6 pi mu a U と相対誤差 1e-6 以内。
    合格 S2（負の対照）: 第2項の係数 3 を 3.3 に変えた場では、r=a の力が 1% より大きくずれ、
        半径による力の差も 1% より大きい。

(ii) 半径 a の球 N 個を間隔 2a で直線に並べ、相互作用はストークスレットの主な項。
    N = 10, 30, 100, 300, 1000, 3000。比 = 横の抵抗 / 縦の抵抗。
    合格 R1: 縦・横の移動度行列の最小固有値がすべて正。
    合格 R2: 比が N とともに増える。
    合格 R3: 比がすべて 2 より小さい。
    合格 R4: N=3000 の比が 1.75 より大きい。
    合格 R5: (2-比)*log(N) が N=1000 と N=3000 で 10% 未満の差（対数で近づく）。

(iii) 沈む粒の運動方程式 m dv/dt = W - gamma v（付加質量と履歴の力は無視）。
    合格 T1: v が終端速度の 1-1/e に達する時刻が m/gamma と相対誤差 1e-4 以内。
    合格 T2: t=20 m/gamma の速さが終端速度と相対誤差 1e-6 以内。

どれかが不合格なら非 0 で終わる。
"""
import sys

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import eigh

MU, A = 1.0, 1.0
U = np.array([1.0, 0.0, 0.0])
results = {}


# ---------- (i) ----------
def vel(x, k):
    """x: (..., 3)。複素数でも計算できる形にする。"""
    r2 = np.sum(x * x, axis=-1, keepdims=True)
    r = np.sqrt(r2)
    xu = np.sum(x * U, axis=-1, keepdims=True)
    return 0.75 * A * (U / r + x * xu / r**3) + A**3 / 4 * (U / r**3 - k * x * xu / r**5)


def force(R, k, n_t=40, n_p=40):
    ct, wt = np.polynomial.legendre.leggauss(n_t)
    ph = 2 * np.pi * np.arange(n_p) / n_p
    CT, PH = np.meshgrid(ct, ph, indexing="ij")
    ST = np.sqrt(1 - CT**2)
    n = np.stack([CT, ST * np.cos(PH), ST * np.sin(PH)], axis=-1)
    x = R * n
    h = 1e-30
    grad = np.empty(x.shape + (3,))
    for j in range(3):
        xc = x.astype(complex)
        xc[..., j] += 1j * h
        grad[..., j] = vel(xc, k).imag / h
    p = 1.5 * MU * A * (x @ U) / R**3
    sig = MU * (grad + np.swapaxes(grad, -1, -2)) - p[..., None, None] * np.eye(3)
    t = np.einsum("...ij,...j->...i", sig, n)
    w = wt[:, None] * (2 * np.pi / n_p) * R**2
    return np.sum(t * w[..., None], axis=(0, 1))


exact = -6 * np.pi * MU * A * U
radii = [A, 1.5 * A, 3 * A, 10 * A]
err = [np.linalg.norm(force(R, 3.0) - exact) / np.linalg.norm(exact) for R in radii]
bad = [force(R, 3.3)[0] for R in radii]
results["S1"] = max(err) < 1e-6
results["S2"] = (abs(bad[0] - exact[0]) / abs(exact[0]) > 0.01
                 and (max(bad) - min(bad)) / abs(exact[0]) > 0.01)
print("sphere: max rel err %.1e" % max(err))
print("perturbed F/F_exact:", " ".join("%.5f" % (b / exact[0]) for b in bad))

# ---------- (ii) ----------
ratios, mins, Ns = [], [], [10, 30, 100, 300, 1000, 3000]
for N in Ns:
    x = 2 * A * np.arange(N)
    d = np.abs(x[:, None] - x[None, :])
    np.fill_diagonal(d, np.inf)
    zeta = []
    for c in (1 / (4 * np.pi * MU), 1 / (8 * np.pi * MU)):  # 縦, 横
        M = c / d
        np.fill_diagonal(M, 1 / (6 * np.pi * MU * A))
        # 最小固有値だけを求める（基準は同じ。速さのための実装）
        mins.append(eigh(M, subset_by_index=[0, 0], eigvals_only=True)[0])
        zeta.append(np.linalg.solve(M, np.ones(N)).sum())
    ratios.append(zeta[1] / zeta[0])
    print("rod N=%5d  l/a=%5d  zeta_par=%10.2f  zeta_perp=%10.2f  ratio=%.4f"
          % (N, 2 * N, zeta[0], zeta[1], ratios[-1]))
scaled = [(2 - r) * np.log(N) for r, N in zip(ratios, Ns)]
print("min eig (par, perp per N):", " ".join("%.2e" % v for v in mins))
results["R1"] = min(mins) > 0
results["R2"] = all(np.diff(ratios) > 0)
results["R3"] = max(ratios) < 2
results["R4"] = ratios[-1] > 1.75
results["R5"] = abs(scaled[-1] / scaled[-2] - 1) < 0.10
print("(2-ratio)log N:", " ".join("%.3f" % s for s in scaled))

# ---------- (iii) ----------
a, rs, rf, mu, g = 1e-5, 2650.0, 1000.0, 1e-3, 9.8
vol = 4 * np.pi * a**3 / 3
m, gam, W = rs * vol, 6 * np.pi * mu * a, (rs - rf) * vol * g
tau, vinf = m / gam, W / gam


def reach(t, v):
    return v[0] - (1 - np.exp(-1)) * vinf


sol = solve_ivp(lambda t, v: (W - gam * v) / m, (0, 20 * tau), [0.0],
                events=reach, rtol=1e-10, atol=1e-16)
t1 = sol.t_events[0][0]
results["T1"] = abs(t1 / tau - 1) < 1e-4
results["T2"] = abs(sol.y[0, -1] / vinf - 1) < 1e-6
print("settle: tau=%.3e s, t(1-1/e)/tau=%.6f, vinf=%.3e m/s" % (tau, t1 / tau, vinf))

print(" ".join("%s=%s" % (k, "PASS" if v else "FAIL") for k, v in results.items()))
sys.exit(0 if all(results.values()) else 1)
