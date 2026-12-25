"""第14章の数値実験。乱数は使わない（決定的な計算）。

下の設定と合否の基準は、実行する前に書いて固定した。

実験1（分割法の次数）
  u_t = nu*u_xx + u - u^3, x in (0,1), u(0)=u(1)=0, nu=0.05,
  u0 = sin(pi x) + 0.5 sin(3 pi x), 時刻 t=1。空間は2次中心差分、内点 N=63,127,255。
  拡散の流れは固有値分解で、反応の流れは厳密解で計算する。
  リー分割: 反応(h) の後に拡散(h)。すなわち e^{hA} Phi_h。
  ストラング分割: 拡散(h/2), 反応(h), 拡散(h/2)。
  刻みの数 n=10,20,40,80,160。ノルムは (h_x * sum v^2)^{1/2}。
  参照解: 同じ空間離散の常微分方程式を Radau 法（rtol=1e-12, atol=1e-13）で解く。
  基準:
    (a) 参照解の確認: Radau と、ストラング分割 n=20480 との差が、
        ストラング分割 n=160 の誤差の 1/100 以下。
    (b) 観測次数 log2(E(n)/E(2n)) が、リーでは [0.9, 1.1]、ストラングでは [1.9, 2.1]。
    (c) 同じ n の誤差は、3つの N の間で 10% より大きく違わない。

実験2（離散ラプラシアンの ||A_h e^{tA_h}||）
  対称行列なので ||A_h e^{tA_h}|| = max_k mu_k exp(-t mu_k)、
  mu_k = (4/h^2) sin^2(k pi h/2)。比 r(t) = ||A_h e^{tA_h}|| * e * t。N=19,39,79,159。
  基準:
    (d) N=19 で、固有値の式の値と scipy.linalg.expm で作った行列の2ノルムが相対誤差 1e-8 以内
        （t=0.001,0.01,0.1）。
    (e) 調べるすべての t で r(t) <= 1 + 1e-12。
    (f) t が [1/mu_N, 1/mu_1] にあるとき r(t) >= 0.79。
    (g) t = h^2/40 で r(t) < 0.5。
  r(t) >= 0.99 となる t の範囲は、基準にせず値を表示するだけにする。
"""
import pathlib
import platform
import sys

import numpy as np
import scipy
from scipy.integrate import solve_ivp
from scipy.linalg import eigh_tridiagonal, expm

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

print("python", platform.python_version(), "numpy", np.__version__, "scipy", scipy.__version__)

FIG = pathlib.Path(__file__).resolve().parent.parent / "figs" / "ch14_split.pdf"
NU, T_END = 0.05, 1.0
failures = []


def check(cond, msg):
    if not cond:
        failures.append(msg)
        print("FAIL", msg)


def setup(N):
    hx = 1.0 / (N + 1)
    x = hx * np.arange(1, N + 1)
    d = -2.0 * np.ones(N) / hx**2 * NU
    e = np.ones(N - 1) / hx**2 * NU
    w, V = eigh_tridiagonal(d, e)
    u0 = np.sin(np.pi * x) + 0.5 * np.sin(3 * np.pi * x)
    return hx, x, d, e, w, V, u0


def react(u, h):
    """u' = u - u^3 の厳密な流れ。"""
    return u * np.exp(h) / np.sqrt(1.0 + u * u * np.expm1(2 * h))


def split(u0, w, V, n, kind):
    h = T_END / n
    E_full = (V * np.exp(h * w)) @ V.T
    E_half = (V * np.exp(0.5 * h * w)) @ V.T
    u = u0.copy()
    for _ in range(n):
        if kind == "lie":
            u = E_full @ react(u, h)
        else:
            u = E_half @ react(E_half @ u, h)
    return u


ns = [10, 20, 40, 80, 160]
errs = {}
for N in (63, 127, 255):
    hx, x, d, e, w, V, u0 = setup(N)
    Amat = np.diag(d) + np.diag(e, 1) + np.diag(e, -1)
    sol = solve_ivp(lambda t, u: Amat @ u + u - u**3, (0, T_END), u0, method="Radau",
                    rtol=1e-12, atol=1e-13, jac=lambda t, u: Amat + np.diag(1 - 3 * u**2))
    check(sol.success, f"Radau N={N}")
    ref = sol.y[:, -1]
    norm = lambda v: float(np.sqrt(hx * np.sum(v * v)))
    E = {k: [norm(split(u0, w, V, n, k) - ref) for n in ns] for k in ("lie", "strang")}
    errs[N] = E
    d_ref = norm(split(u0, w, V, 20480, "strang") - ref)
    check(d_ref <= 0.01 * E["strang"][-1], f"(a) N={N}: {d_ref:.2e} vs {E['strang'][-1]:.2e}")
    for k, lo, hi in (("lie", 0.9, 1.1), ("strang", 1.9, 2.1)):
        p = [np.log2(E[k][i] / E[k][i + 1]) for i in range(len(ns) - 1)]
        check(all(lo <= v <= hi for v in p), f"(b) N={N} {k}: {p}")
        print(f"N={N} {k}: E=" + " ".join(f"{v:.3e}" for v in E[k]) + " p=" + " ".join(f"{v:.3f}" for v in p))
    print(f"N={N} |Radau - Strang20480| = {d_ref:.2e}")
for k in ("lie", "strang"):
    for i, n in enumerate(ns):
        vals = [errs[N][k][i] for N in errs]
        check(max(vals) <= 1.1 * min(vals), f"(c) {k} n={n}: {vals}")

# 実験2
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
for k, mark in (("lie", "o"), ("strang", "s")):
    ax[0].loglog(ns, errs[127][k], mark + "-", label={"lie": "Lie", "strang": "Strang"}[k])
ax[0].loglog(ns, [errs[127]["lie"][0] * ns[0] / n for n in ns], "k:", label="slope $-1$")
ax[0].loglog(ns, [errs[127]["strang"][0] * (ns[0] / n) ** 2 for n in ns], "k--", label="slope $-2$")
ax[0].set_xlabel("number of steps $n$")
ax[0].set_ylabel("error at $t=1$ ($N=127$)")
ax[0].legend(fontsize=8)

for N, style in zip((19, 39, 79, 159), ("-", "--", "-.", ":")):
    hx = 1.0 / (N + 1)
    mu = 4 / hx**2 * np.sin(np.arange(1, N + 1) * np.pi * hx / 2) ** 2
    ratio = lambda t: float(np.max(mu * np.exp(-t * mu)) * np.e * t)
    ts = np.logspace(-6, 0, 3000)
    r = np.array([ratio(t) for t in ts])
    check(np.all(r <= 1 + 1e-12), f"(e) N={N}")
    mid = np.logspace(np.log10(1 / mu[-1]), np.log10(1 / mu[0]), 20000)
    rmin = min(ratio(t) for t in mid)
    check(rmin >= 0.79, f"(f) N={N}: {rmin}")
    low = ratio(hx**2 / 40)
    check(low < 0.5, f"(g) N={N}: {low}")
    bad = mid[np.array([ratio(t) < 0.99 for t in mid])]
    good_hi = bad.min() if bad.size else mid[-1]
    print(f"N={N}: 1/mu_N={1/mu[-1]:.3e} h^2/4={hx**2/4:.3e} 1/mu_1={1/mu[0]:.4f} "
          f"min r on range={rmin:.4f} r(h^2/40)={low:.3f} "
          f"r>=0.99 on [1/mu_N, {good_hi:.3e}]")
    ax[1].semilogx(ts, r, style, label=f"$N={N}$")
    if N == 19:
        A = (np.diag(-2 * np.ones(N)) + np.diag(np.ones(N - 1), 1) + np.diag(np.ones(N - 1), -1)) / hx**2
        for t in (0.001, 0.01, 0.1):
            a = np.linalg.norm(A @ expm(t * A), 2)
            b = ratio(t) / (np.e * t)
            check(abs(a - b) <= 1e-8 * b, f"(d) t={t}: {a} {b}")
ax[1].set_xlabel("$t$")
ax[1].set_ylabel(r"$\|A_h e^{tA_h}\|\,/\,(1/(et))$")
ax[1].legend(fontsize=8)
fig.tight_layout()
FIG.parent.mkdir(exist_ok=True)
fig.savefig(FIG)
print("saved figure")

if failures:
    sys.exit(f"{len(failures)} failures")
print("all criteria passed")
