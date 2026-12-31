"""MB1 第2章の数値実験と図。

目的：
  陽的オイラー法 n_{k+1} = n_k + rho n_k (1 - n_k)（rho = r h）の長い時間の振る舞いを
  rho = 0.5, 1.5, 2.2, 2.5 で調べ、時間 h の厳密な写像（ベバートン・ホルト型）と比べる。
  理論値の導出は本文の定理（離散の時間）にある。
乱数は使わないのでシードはない。標本の誤差もない。刻みの比較は rho を変えることで行う。

合否の基準と失敗の条件（実行の前に固定。結果を見て変えない）：
  初期値 n0 = 0.05, 0.5, 0.9 のすべてで、K = 4000 回まで反復する。
  (E1) rho=0.5：全ステップで n_{k+1} >= n_k（丸め 1e-15 は許す）かつ |n_K - 1| < 1e-10。
  (E2) rho=1.5：|n_K - 1| < 1e-10。かつ |n_k - 1| が 0.05 未満で 1e-8 を超える間、
       n_k - 1 の符号が毎回入れ替わる。
  (E3) rho=2.2：最後の 100 回で |n_k - n_{k-2}| < 1e-10、かつ最後の 2 点が
       式 (rho+2 ± sqrt(rho^2-4))/(2 rho) と 1e-8 以内で一致する。
  (E4) rho=2.5：最後の 100 回で max|n_k - n_{k-2}| > 1e-3（2 周期でも 1 への収束でもない）。
       かつ max|n_k - n_{k-4}| < 1e-8（4 周期）。
  (X)  厳密な写像：同じ 4 つの rho と 3 つの初期値で、全ステップ単調非減少で |n_K - 1| < 1e-10。
  どれか 1 つでも外れたら失敗とし、非 0 で終わる。
"""
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

FIGS = pathlib.Path(__file__).resolve().parent.parent / "figs"
RHOS = [0.5, 1.5, 2.2, 2.5]
N0S = [0.05, 0.5, 0.9]
K = 4000


def orbit(f, n0, k=K):
    a = np.empty(k + 1)
    a[0] = n0
    for i in range(k):
        a[i + 1] = f(a[i])
    return a


def euler(rho):
    return lambda n: n + rho * n * (1 - n)


def exact(rho):
    a = np.exp(rho)
    return lambda n: a * n / (1 + (a - 1) * n)


def main() -> int:
    print("numpy", np.__version__, "matplotlib", matplotlib.__version__)
    ok = True
    for rho in RHOS:
        for n0 in N0S:
            a = orbit(euler(rho), n0)
            tail = a[-101:]
            d2 = np.max(np.abs(tail[2:] - tail[:-2]))
            d4 = np.max(np.abs(tail[4:] - tail[:-4]))
            if rho == 0.5:
                res = bool(np.all(np.diff(a) >= -1e-15) and abs(a[-1] - 1) < 1e-10)
            elif rho == 1.5:
                e = a - 1
                idx = np.where((np.abs(e[:-1]) < 0.05) & (np.abs(e[:-1]) > 1e-8))[0]
                res = bool(abs(e[-1]) < 1e-10 and len(idx) > 3 and np.all(e[idx] * e[idx + 1] < 0))
            elif rho == 2.2:
                pq = np.sort((rho + 2 + np.array([-1, 1]) * np.sqrt(rho**2 - 4)) / (2 * rho))
                res = bool(d2 < 1e-10 and np.max(np.abs(np.sort(a[-2:]) - pq)) < 1e-8)
            else:
                res = bool(d2 > 1e-3 and d4 < 1e-8)
            x = orbit(exact(rho), n0)
            res_x = bool(np.all(np.diff(x) >= -1e-15) and abs(x[-1] - 1) < 1e-10)
            ok &= res and res_x
            print(f"rho={rho} n0={n0}: euler {'PASS' if res else 'FAIL'} "
                  f"(last={a[-1]:.6f}, prev={a[-2]:.6f}, d2={d2:.2e}, d4={d4:.2e}); "
                  f"exact {'PASS' if res_x else 'FAIL'}")

    # 図：n0 = 0.05 の 4 通り
    FIGS.mkdir(exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.4), sharex=True, sharey=True)
    for ax, rho in zip(axes.ravel(), RHOS):
        a = orbit(euler(rho), 0.05, 30)
        x = orbit(exact(rho), 0.05, 30)
        ax.plot(a, "o-", ms=3, lw=0.8, color="#A12A2A", label="Euler")
        ax.plot(x, "s--", ms=2.5, lw=0.8, color="#1F4E79", label="exact map")
        ax.axhline(1, color="0.6", lw=0.6)
        ax.set_title(rf"$rh={rho}$", fontsize=10)
    axes[0, 0].legend(fontsize=8, loc="lower right")
    for ax in axes[1]:
        ax.set_xlabel(r"step $k$")
    for ax in axes[:, 0]:
        ax.set_ylabel(r"$n_k$")
    fig.tight_layout()
    fig.savefig(FIGS / "ch02_euler.pdf")

    # 図：一定量の収穫（無次元）。RK4、x が 0 に着いたら 0 に止める
    def run(x0, h_of_t, tmax=40.0, dt=0.005):
        t = np.arange(0, tmax + dt / 2, dt)
        x = np.zeros_like(t)
        x[0] = x0
        for i in range(len(t) - 1):
            if x[i] <= 0:
                break
            h = h_of_t(t[i] + dt / 2)
            f = lambda y: y * (1 - y) - h
            k1 = f(x[i]); k2 = f(x[i] + dt * k1 / 2); k3 = f(x[i] + dt * k2 / 2); k4 = f(x[i] + dt * k3)
            x[i + 1] = max(0.0, x[i] + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6)
        return t, x

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7), sharey=True)
    for h, c, ls in [(0.21, "#1F4E79", "-"), (0.25, "#2E6B30", "--"), (0.27, "#A12A2A", "-.")]:
        t, x = run(1.0, lambda s, h=h: h)
        axes[0].plot(t, x, ls, color=c, label=rf"$\eta={h}$")
    axes[0].legend(fontsize=8)
    axes[0].set_title(r"(a) constant $\eta$", fontsize=10)
    for back, c, ls in [(17.0, "#1F4E79", "-"), (19.0, "#A12A2A", "--")]:
        t, x = run(0.7, lambda s, b=back: 0.27 if 5 <= s < b else 0.21)
        axes[1].plot(t, x, ls, color=c, label=rf"back at $\tau={back:.0f}$")
    axes[1].axhline(0.3, color="0.5", lw=0.6, ls=":")
    axes[1].axvline(5, color="0.7", lw=0.6)
    axes[1].legend(fontsize=8)
    axes[1].set_title(r"(b) $\eta$: $0.21\to0.27\to0.21$", fontsize=10)
    for ax in axes:
        ax.set_xlabel(r"$\tau=rt$")
    axes[0].set_ylabel(r"$x=N/K$")
    fig.tight_layout()
    fig.savefig(FIGS / "ch02_harvest.pdf")

    print("RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
