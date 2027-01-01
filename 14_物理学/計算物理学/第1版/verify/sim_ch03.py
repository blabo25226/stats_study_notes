"""第3章の数値実験と図（乱数は使わないので、種はない。決定論的な計算）。

合格の基準と失敗の条件（実行の前に書き、結果を見た後で変えない）
----------------------------------------------------------------------
実験(i-a)（次数）: y'=-lam(y-cos t)-sin t, y(0)=1, 0<=t<=2。厳密解 cos t。
  陰的オイラー法、台形則、2段のBDF（y_1 は台形則の1歩で作る）。lam=1,10,100、
  h=0.02/2^k (k=0..5)。誤差は全格子点の最大。最も細かい2つの刻みから求めた実測次数が、
  9通りすべてで理論値（1,2,2）±0.1。
実験(i-b)（安定の境目）: 同じ方程式で lam=50、陽的オイラー法を2000歩。
  h=0.99*2/lam では最大誤差<=1、h=1.01*2/lam では最大誤差>=1e3。
実験(ii)（角のある初期値）: u_t=u_xx, 0<x<1, 両端0。内点 m=99、初期値は
  30<=j<=70 で1、ほかで0。dt=0.01 を5歩。
  隣どうしの差（境界の0を含む。絶対値1e-12未満の差は除く）の符号の変化の回数が、
  陰的オイラー法で1回以下、台形則で10回以上。
  離散正弦成分の高い波数(k>=50)の二乗和の平方根が、台形則は陰的オイラー法の100倍以上。
実験(iii)（ロバートソン）: 0<=t<=40、rtol=1e-6、atol=1e-10。RK45 の右辺の評価回数が、
  BDF と Radau のそれぞれの20倍以上。t=40 の相対誤差（成分ごとの最大、参照解は
  Radau rtol=1e-11 atol=1e-14）が3つとも1e-3以下。全出力点で |y1+y2+y3-1|<=1e-8。
実験(iv)（負の対照、剛性のない問題）: lam=1 の上の方程式, 0<=t<=10、rtol=1e-6,
  atol=1e-10。RK45 の右辺の評価回数が BDF、Radau のどちらよりも少ない。
失敗の条件: 上のどれか1つでも満たさないとき、非0で終わる。
"""
import pathlib
import platform
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy
from scipy.integrate import solve_ivp

FIGS = pathlib.Path(__file__).resolve().parent.parent / "figs"
plt.rcParams.update({"font.family": "Yu Gothic", "pdf.fonttype": 42, "font.size": 9,
                     "mathtext.fontset": "cm", "axes.unicode_minus": False})
RESULTS = {}


def save(fig, name):
    fig.savefig(FIGS / name, metadata={"CreationDate": None})
    plt.close(fig)


def solve_theta(lam, theta, h, N, y0=1.0):
    """y'=-lam(y-cos t)-sin t を theta 法で解く（線形なので方程式は直接解ける）。"""
    t = h * np.arange(N + 1)
    g = lam * np.cos(t) - np.sin(t)
    y = np.empty(N + 1)
    y[0] = y0
    for n in range(N):
        rhs = y[n] + h * ((1 - theta) * (-lam * y[n] + g[n]) + theta * g[n + 1])
        y[n + 1] = rhs / (1 + theta * h * lam)
    return t, y


def solve_bdf2(lam, h, N):
    t = h * np.arange(N + 1)
    g = lam * np.cos(t) - np.sin(t)
    y = np.empty(N + 1)
    y[0] = 1.0
    y[1] = solve_theta(lam, 0.5, h, 1)[1][1]
    for n in range(1, N):
        y[n + 1] = (2 * y[n] - 0.5 * y[n - 1] + h * g[n + 1]) / (1.5 + h * lam)
    return t, y


def exp_order():
    ok_all = True
    for name, p in [("BE", 1), ("trapezoid", 2), ("BDF2", 2)]:
        for lam in (1, 10, 100):
            E = []
            for k in range(6):
                h = 0.02 / 2**k
                N = round(2 / h)
                if name == "BE":
                    t, y = solve_theta(lam, 1.0, h, N)
                elif name == "trapezoid":
                    t, y = solve_theta(lam, 0.5, h, N)
                else:
                    t, y = solve_bdf2(lam, h, N)
                E.append(np.max(np.abs(y - np.cos(t))))
            orders = np.log2(np.array(E[:-1]) / np.array(E[1:]))
            ok = abs(orders[-1] - p) <= 0.1
            ok_all &= bool(ok)
            print(f"i-a {name:9s} lam={lam:3d} E0={E[0]:.2e} E5={E[-1]:.2e}",
                  "orders", np.round(orders, 3), ok)
    RESULTS["i-a"] = ok_all


def exp_stab():
    ok = True
    for fac in (0.99, 1.01):
        h = fac * 2 / 50
        t, y = solve_theta(50, 0.0, h, 2000)
        m = np.max(np.abs(y - np.cos(t)))
        good = m <= 1 if fac < 1 else m >= 1e3
        ok &= bool(good)
        print(f"i-b h={h:.5f} max error={m:.3e} {good}")
    RESULTS["i-b"] = ok


def fig_blowup():
    fig, axs = plt.subplots(1, 2, figsize=(6.4, 2.3), layout="constrained")
    for ax, h in zip(axs, (0.038, 0.042)):
        N = int(round(4 / h))
        t, y = solve_theta(50, 0.0, h, N)
        s = np.linspace(0, t[-1], 400)
        ax.plot(s, np.cos(s), "k-", lw=1.4, label=r"厳密な解 $\cos t$")
        ax.plot(t, y, "-o", color="#A12A2A", ms=2, lw=0.6, label="陽的オイラー法")
        ax.set_title(f"$h={h}$")
        ax.set_xlabel("$t$")
        e = np.max(np.abs(y - np.cos(t)))
        print(f"fig blowup h={h} steps={N} max error={e:.3e}")
    axs[0].set_ylabel("$y$")
    axs[0].set_ylim(-1.5, 1.9)
    axs[0].legend(loc="upper right", fontsize=7.5, frameon=False)
    save(fig, "ch03_blowup.pdf")


def fig_region():
    fig, axs = plt.subplots(1, 2, figsize=(6.4, 2.7), layout="constrained",
                            gridspec_kw={"width_ratios": [1.1, 1]})
    ax = axs[0]
    x = np.logspace(-2, 3, 500)
    ax.loglog(x, np.abs(1 - x), "--", color="#A12A2A", label="陽的オイラー法")
    ax.loglog(x, 1 / (1 + x), "-", color="#1F4E79", label="陰的オイラー法")
    ax.loglog(x, np.abs((1 - x / 2) / (1 + x / 2)), "-.", color="#B35C00", label="台形則")
    ax.loglog(x, np.maximum(np.exp(-x), 1e-30), ":", color="k", label=r"厳密な倍率 $e^{z}$")
    ax.axhline(1, color="gray", lw=0.5)
    ax.set_ylim(1e-3, 1e2)
    ax.set_xlabel("$-z$（$z$ は負の実数）")
    ax.set_ylabel("$|R(z)|$")
    ax.legend(loc="upper left", fontsize=7, frameon=False)
    ax = axs[1]
    th = np.linspace(0, 2 * np.pi, 600)
    w = np.exp(1j * th)
    bdf = 1.5 - 2 * w + 0.5 * w**2
    ax.plot(-1 + np.cos(th), np.sin(th), "--", color="#A12A2A", label="陽的オイラー\n（円の内側）")
    ax.plot(1 + np.cos(th), np.sin(th), "-", color="#1F4E79", label="陰的オイラー\n（円の外側）")
    ax.plot(bdf.real, bdf.imag, "-", color="#2E6B30", label="2段のBDF\n（閉曲線の外側）")
    ax.axvline(0, color="#B35C00", ls="-.", label="台形則\n（直線の左側）")
    ax.set_aspect("equal")
    ax.set_xlim(-2.6, 4.6)
    ax.set_ylim(-2.6, 2.6)
    ax.set_xlabel(r"$\mathrm{Re}\,z$")
    ax.set_ylabel(r"$\mathrm{Im}\,z$")
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=7, frameon=False)
    save(fig, "ch03_region.pdf")


def exp_diffusion():
    m, dt, steps = 99, 0.01, 5
    dx = 1 / (m + 1)
    A = (np.diag(-2 * np.ones(m)) + np.diag(np.ones(m - 1), 1)
         + np.diag(np.ones(m - 1), -1)) / dx**2
    I = np.eye(m)
    j = np.arange(1, m + 1)
    u0 = ((j >= 30) & (j <= 70)).astype(float)
    V = np.sqrt(2 / (m + 1)) * np.sin(np.outer(j, j) * np.pi / (m + 1))
    ev = -4 / dx**2 * np.sin(j * np.pi / (2 * (m + 1)))**2
    step = {"BE": np.linalg.solve(I - dt * A, I),
            "trapezoid": np.linalg.solve(I - dt / 2 * A, I + dt / 2 * A)}
    snaps = {}
    for name, M in step.items():
        u = u0.copy()
        seq = [u]
        for n in range(steps):
            u = M @ u
            seq.append(u)
        snaps[name] = seq

    def changes(u):
        d = np.diff(np.concatenate([[0], u, [0]]))
        d = d[np.abs(d) >= 1e-12]
        return int(np.sum(np.sign(d[1:]) != np.sign(d[:-1])))

    def high(u):
        return float(np.linalg.norm((V @ u)[49:]))

    exact = V @ (np.exp(ev * dt * steps) * (V @ u0))
    for name in step:
        u = snaps[name][-1]
        print(f"ii {name}: sign changes={changes(u)} high={high(u):.3e} "
              f"min={u.min():.3f} max={u.max():.3f} maxerr={np.max(np.abs(u - exact)):.3f}")
    ratio = high(snaps["trapezoid"][-1]) / high(snaps["BE"][-1])
    ok = (changes(snaps["BE"][-1]) <= 1 and changes(snaps["trapezoid"][-1]) >= 10
          and ratio >= 100)
    print(f"ii ratio={ratio:.3e} exact changes={changes(exact)} {ok}")
    RESULTS["ii"] = bool(ok)
    x = np.concatenate([[0], j * dx, [1]])
    pad = lambda u: np.concatenate([[0], u, [0]])
    fig, axs = plt.subplots(1, 2, figsize=(6.4, 2.3), layout="constrained", sharey=True)
    for ax, n in zip(axs, (1, 5)):
        ex = V @ (np.exp(ev * dt * n) * (V @ u0))
        ax.plot(x, pad(u0), ":", color="gray", label="初期値")
        ax.plot(x, pad(snaps["trapezoid"][n]), "-", color="#B35C00", lw=1, label="台形則")
        ax.plot(x, pad(snaps["BE"][n]), "--", color="#1F4E79", label="陰的オイラー法")
        ax.plot(x, pad(ex), "-", color="k", lw=0.8, label="時間は厳密")
        ax.set_title(f"$t={n * dt:.2f}$（{n}歩）")
        ax.set_xlabel("$x$")
    axs[0].set_ylabel("$u$")
    axs[0].set_ylim(-0.4, 1.9)
    axs[0].legend(loc="upper center", fontsize=7, frameon=False, ncol=2)
    save(fig, "ch03_diffusion.pdf")


def rober(t, y):
    a = 0.04 * y[0]
    b = 1e4 * y[1] * y[2]
    c = 3e7 * y[1]**2
    return [-a + b, a - b - c, c]


def exp_rober():
    kw = dict(t_span=(0, 40), y0=[1.0, 0.0, 0.0])
    ref = solve_ivp(rober, method="Radau", rtol=1e-11, atol=1e-14, **kw).y[:, -1]
    nfev, ok = {}, True
    for name in ("RK45", "BDF", "Radau"):
        t0 = time.time()
        s = solve_ivp(rober, method=name, rtol=1e-6, atol=1e-10, **kw)
        err = np.max(np.abs(s.y[:, -1] / ref - 1))
        cons = np.max(np.abs(s.y.sum(axis=0) - 1))
        nfev[name] = s.nfev
        ok &= bool(s.success and err <= 1e-3 and cons <= 1e-8)
        print(f"iii {name}: nfev={s.nfev} steps={len(s.t) - 1} relerr={err:.2e} "
              f"cons={cons:.2e} sec={time.time() - t0:.1f}")
    ok &= nfev["RK45"] >= 20 * nfev["BDF"] and nfev["RK45"] >= 20 * nfev["Radau"]
    print("iii ref y(40)=", ref, ok)
    RESULTS["iii"] = bool(ok)


def exp_nonstiff():
    f = lambda t, y: -(y - np.cos(t)) - np.sin(t)
    nfev = {}
    for name in ("RK45", "BDF", "Radau"):
        s = solve_ivp(f, (0, 10), [1.0], method=name, rtol=1e-6, atol=1e-10)
        nfev[name] = s.nfev
        print(f"iv {name}: nfev={s.nfev} err={abs(s.y[0, -1] - np.cos(10)):.2e}")
    RESULTS["iv"] = bool(nfev["RK45"] < nfev["BDF"] and nfev["RK45"] < nfev["Radau"])


def posthoc_nonstiff():
    """結果を見た後で加えた比較（合否には含めない）。実験(iv)で、許容誤差が同じでも
    実際の誤差がそろわなかったので、許容誤差を変えて誤差をそろえて比べる。"""
    f = lambda t, y: -(y - np.cos(t)) - np.sin(t)
    for name, tol in (("RK45", 1e-8), ("BDF", 1e-10)):
        s = solve_ivp(f, (0, 10), [1.0], method=name, rtol=tol, atol=tol * 1e-4)
        print(f"post-hoc {name} rtol={tol:.0e}: nfev={s.nfev} "
              f"err={abs(s.y[0, -1] - np.cos(10)):.2e}")


if __name__ == "__main__":
    print("python", platform.python_version(), "numpy", np.__version__,
          "scipy", scipy.__version__, platform.platform())
    t0 = time.time()
    exp_order()
    exp_stab()
    exp_diffusion()
    exp_rober()
    exp_nonstiff()
    posthoc_nonstiff()
    fig_blowup()
    fig_region()
    print("results", RESULTS, f"total {time.time() - t0:.1f}s")
    sys.exit(0 if all(RESULTS.values()) else 1)
