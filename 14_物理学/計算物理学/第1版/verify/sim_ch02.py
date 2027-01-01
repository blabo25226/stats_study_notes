"""第2章の数値実験と図（乱数は使わない。決定論的な計算）。

合格の基準と失敗の条件（実行の前に書き、結果を見た後で変えない）
----------------------------------------------------------------------
実験A（収束の次数）: y'=-y+sin t, y(0)=1, 0<=t<=5。厳密解 (sin t-cos t)/2+1.5 exp(-t)。
  陽的オイラー法、中点法、古典的4次ルンゲ・クッタ法。h=5/N, N=40,80,160,320,640。
  終点の誤差の実測次数 log2(E(h)/E(h/2)) が、隣り合うすべての組で p±0.1（p=1,2,4）。
  この範囲では丸め誤差（相対 1e-16 程度）は打ち切り誤差より十分小さい。
実験A'（負の対照）: y'=1+|y-1|, y(0)=0, 0<=t<=1（t=ln 2 で右辺の折れ目を通る）。
  4次ルンゲ・クッタ法。帯 k=4..9 ごとに、2^k<=N<2^(k+1) のすべての N で終点の誤差を求め、
  その最大値を E_k とする。log2 E_k を k に回帰した傾きの符号を変えた値が [1.7, 2.3]。
実験B（絶対安定）: y'=-50y, y(0)=1 を 200 歩。オイラー法（限界 h*=2/50）と4次法
  （限界 h*=-x*/50、x* は R4(x)=1 の負の実根）で、h=0.95h* なら |y_200|<1e-3、
  h=1.05h* なら |y_200|>1e3。
失敗の条件: 上のどれか1つでも満たさないとき、非0で終わる。
"""
import pathlib
import platform
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

FIGS = pathlib.Path(__file__).resolve().parent.parent / "figs"
plt.rcParams.update({"font.family": "Yu Gothic", "pdf.fonttype": 42, "font.size": 9,
                     "mathtext.fontset": "cm", "axes.unicode_minus": False})


def euler(f, t, y, h):
    return y + h * f(t, y)


def midpoint(f, t, y, h):
    return y + h * f(t + h / 2, y + h / 2 * f(t, y))


def rk4(f, t, y, h):
    k1 = f(t, y)
    k2 = f(t + h / 2, y + h / 2 * k1)
    k3 = f(t + h / 2, y + h / 2 * k2)
    k4 = f(t + h, y + h * k3)
    return y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


def solve(step, f, y0, T, N):
    h = T / N
    ys = [np.asarray(y0, float)]
    for n in range(N):
        ys.append(step(f, n * h, ys[-1], h))
    return np.array(ys)


def save(fig, name):
    fig.savefig(FIGS / name, metadata={"CreationDate": None})
    plt.close(fig)


def exp_a():
    f = lambda t, y: -y + np.sin(t)
    exact = (np.sin(5) - np.cos(5)) / 2 + 1.5 * np.exp(-5)
    Ns = [40, 80, 160, 320, 640]
    res = {}
    for name, step, p in [("オイラー法", euler, 1), ("中点法", midpoint, 2),
                          ("4次ルンゲ・クッタ法", rk4, 4)]:
        E = np.array([abs(solve(step, f, 1.0, 5.0, N)[-1] - exact) for N in Ns])
        orders = np.log2(E[:-1] / E[1:])
        ok = bool(np.all(np.abs(orders - p) <= 0.1))
        print("A", name, "E=", ["%.3e" % e for e in E], "order=", np.round(orders, 3), ok)
        res[name] = (5 / np.array(Ns), E, p, ok)
    return res


def exp_a_supplement():
    """結果を見た後で加えた切り分け（合否には使わない）。中点法を細かい刻みでも測る。"""
    f = lambda t, y: -y + np.sin(t)
    exact = (np.sin(5) - np.cos(5)) / 2 + 1.5 * np.exp(-5)
    E = np.array([abs(solve(midpoint, f, 1.0, 5.0, N)[-1] - exact) for N in (640, 1280, 2560, 5120)])
    orders = np.log2(E[:-1] / E[1:])
    print("A(追加) 中点法 N=640..5120 order=", np.round(orders, 3))


def exp_a_kink():
    f = lambda t, y: 1 + abs(y - 1)
    exact = np.e / 2
    ks = list(range(4, 10))
    Ek = []
    for k in ks:
        worst = 0.0
        for N in range(2 ** k, 2 ** (k + 1)):
            h, y = 1.0 / N, 0.0
            for n in range(N):
                k1 = f(0, y)
                k2 = f(0, y + h / 2 * k1)
                k3 = f(0, y + h / 2 * k2)
                k4 = f(0, y + h * k3)
                y += h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            worst = max(worst, abs(y - exact))
        Ek.append(worst)
    slope = -np.polyfit(ks, np.log2(Ek), 1)[0]
    ok = bool(1.7 <= slope <= 2.3)
    print("A' band max", ["%.3e" % e for e in Ek], "order=", round(float(slope), 3), ok)
    return 1.0 / (2.0 ** np.array(ks)), np.array(Ek), ok


def exp_b():
    xs = min(r.real for r in np.roots([1 / 24, 1 / 6, 1 / 2, 1]) if abs(r.imag) < 1e-12)
    ok = True
    f = lambda t, y: -50 * y
    for name, step, hs in [("Euler", euler, 2 / 50), ("RK4", rk4, -xs / 50)]:
        for fac in (0.95, 1.05):
            h = fac * hs
            y = abs(solve(step, f, 1.0, 200 * h, 200)[-1])
            good = y < 1e-3 if fac < 1 else y > 1e3
            ok &= bool(good)
            print("B", name, fac, "h=%.5f |y200|=%.3e" % (h, y), good)
    return ok


def fig_euler():
    f = lambda t, u: np.array([u[1], -u[0]])
    h, N = 0.1, 200
    E = solve(euler, f, [1.0, 0.0], h * N, N)
    R = solve(rk4, f, [1.0, 0.0], h * N, N)
    fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.6), constrained_layout=True)
    th = np.linspace(0, 2 * np.pi, 300)
    ax[0].plot(np.cos(th), np.sin(th), "k--", lw=0.8, label="厳密解")
    ax[0].plot(E[:, 0], E[:, 1], color="#A12A2A", lw=0.9, label="オイラー法")
    ax[0].plot(R[::5, 0], R[::5, 1], ".", color="#1F4E79", ms=4, label="4次法")
    for a, b in [(0.35 * np.pi, 0.25 * np.pi), (1.35 * np.pi, 1.25 * np.pi)]:  # 回る向き（時計回り）
        ax[0].annotate("", xy=(np.cos(b), np.sin(b)), xytext=(np.cos(a), np.sin(a)),
                       arrowprops=dict(arrowstyle="->", lw=1.2))
    ax[0].set_aspect("equal")
    ax[0].set_xlabel("位置 $x$")
    ax[0].set_ylabel("速度 $v$")
    ax[0].legend(fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, 1.17), ncol=3,
                 handlelength=1.2, columnspacing=0.8, frameon=False)
    t = h * np.arange(N + 1)
    for d, lab, c in [(E, "オイラー法", "#A12A2A"), (R, "4次法", "#1F4E79")]:
        ax[1].plot(t, (d ** 2).sum(1), color=c, label=lab)
    ax[1].set_xlabel("時刻 $t$")
    ax[1].set_ylabel("エネルギー（初めの値との比）")
    ax[1].legend(fontsize=7)
    save(fig, "ch02_euler.pdf")


def fig_order(res, kink):
    fig, ax = plt.subplots(figsize=(5.2, 2.7), constrained_layout=True)
    for (name, (h, E, p, _)), c, m in zip(res.items(), ["#A12A2A", "#2E6B30", "#1F4E79"], "os^"):
        ax.loglog(h, E, m + "-", color=c, ms=4, label=f"{name}（次数{p}）")
    h, E, _ = kink
    ax.loglog(h, E, "d--", color="#B35C00", ms=4, label="4次法、右辺に折れ目（帯ごとの最大）")
    ax.set_xlabel("刻み $h$")
    ax.set_ylabel("終点の誤差")
    ax.legend(fontsize=6.5, loc="lower right")
    save(fig, "ch02_order.pdf")


def fig_region():
    x, y = np.meshgrid(np.linspace(-3.4, 1.0, 500), np.linspace(-3.3, 3.3, 600))
    z = x + 1j * y
    fig, ax = plt.subplots(figsize=(3.5, 3.5), constrained_layout=True)
    handles = []
    for p, c, ls, lab in [(1, "#A12A2A", "-", "オイラー法"), (2, "#2E6B30", "--", "2次の公式"),
                          (4, "#1F4E79", "-.", "4次の公式")]:
        R, term = np.ones_like(z), np.ones_like(z)
        for k in range(1, p + 1):
            term = term * z / k
            R = R + term
        ax.contour(x, y, np.abs(R), levels=[1.0], colors=c, linestyles=ls)
        handles.append(plt.Line2D([], [], color=c, ls=ls, label=lab))
    ax.axhline(0, color="gray", lw=0.5)
    ax.axvline(0, color="gray", lw=0.5)
    ax.set_aspect("equal")
    ax.set_xlabel(r"実部 $\mathrm{Re}\,z$")
    ax.set_ylabel(r"虚部 $\mathrm{Im}\,z$")
    ax.legend(handles=handles, fontsize=7, loc="upper left")
    save(fig, "ch02_region.pdf")


def kepler(t, u):
    r3 = (u[0] ** 2 + u[1] ** 2) ** 1.5
    return np.array([u[2], u[3], -u[0] / r3, -u[1] / r3])


def adaptive_kepler(tol=1e-4, safety=0.9, ecc=0.6):
    """オイラー法とホイン法の組。受理したらホイン法の値で進む。"""
    u = np.array([1 - ecc, 0.0, 0.0, np.sqrt((1 + ecc) / (1 - ecc))])
    T, t, h = 2 * np.pi, 0.0, 1e-3
    ts, hs, us, rejected = [], [], [u], 0
    while t < T - 1e-12:
        h = min(h, T - t)
        k1 = kepler(t, u)
        k2 = kepler(t + h, u + h * k1)
        err = np.linalg.norm(h * (k2 - k1) / 2)
        if err <= tol:
            u = u + h * (k1 + k2) / 2
            t += h
            ts.append(t)
            hs.append(h)
            us.append(u)
        else:
            rejected += 1
        h = h * safety * np.sqrt(tol / err)
    return np.array(ts), np.array(hs), np.array(us), rejected


def fig_adaptive():
    ts, hs, us, rej = adaptive_kepler()
    print("adaptive: accepted", len(hs), "rejected", rej, "hmin %.4g hmax %.4g" % (hs[:-1].min(), hs.max()),
          "end error %.3g" % np.linalg.norm(us[-1][:2] - us[0][:2]))
    fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.5), constrained_layout=True)
    ax[0].plot(us[:, 0], us[:, 1], "-", color="gray", lw=0.4)
    ax[0].plot(us[::10, 0], us[::10, 1], ".", color="#1F4E79", ms=3)  # 10歩ごと
    ax[0].plot(us[0, 0], us[0, 1], "s", color="#A12A2A", ms=4)  # 始点
    ax[0].annotate("始点", us[0, :2], textcoords="offset points", xytext=(5, -3), fontsize=8)
    i = int(np.argmin(np.abs(ts - np.pi / 4)))  # 回る向き（反時計回り）
    ax[0].annotate("", xy=us[i + 12, :2], xytext=us[i, :2],
                   arrowprops=dict(arrowstyle="-|>", color="black", lw=1))
    ax[0].plot(0, 0, "*", color="#B35C00", ms=10)
    ax[0].annotate("太陽", (0, 0), textcoords="offset points", xytext=(4, 5), fontsize=8)
    ax[0].set_aspect("equal")
    ax[0].set_xlabel("$x$")
    ax[0].set_ylabel("$y$")
    ax[1].semilogy(ts[:-1], hs[:-1], color="#1F4E79")
    ax[1].set_xlabel("時刻 $t$（1周は$2\\pi$）")
    ax[1].set_ylabel("選ばれた刻み $h$")
    save(fig, "ch02_adaptive.pdf")


def main():
    print("python", platform.python_version(), "numpy", np.__version__, platform.platform())
    res = exp_a()
    exp_a_supplement()
    kink = exp_a_kink()
    okb = exp_b()
    fig_euler()
    fig_order(res, kink)
    fig_region()
    fig_adaptive()
    ok = all(v[3] for v in res.values()) and kink[2] and okb
    print("ALL PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
