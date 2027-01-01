"""第4章の数値実験 E1（乱数は使わない）：4つの時間積分法の比較と、二重井戸の相図。
本文の図 figs/ch04_methods.pdf、figs/ch04_phase.pdf を作る。

使い方: python verify/sim_ch04.py   （合否の基準を外れたら AssertionError で非0終了）

方法: 陽的オイラー法(EE)、シンプレクティック オイラー法(SE、v を先に更新)、速度ベレ法(VV)、4次ルンゲ・クッタ法(RK4)
系:
  調和振動子 x''=-x（m=omega=1、theta=omega*h=h）、x(0)=1、v(0)=0
  振り子 q''=-sin q（ell=g=1）、q(0)=90度、静かに放す
  二重井戸 x''=-(x^3-x)-gamma x'（m=a=b=1）

合否の基準:
  C1 調和振動子、theta=0.5、2000ステップ: 1ステップごとのエネルギー比が、EE は 1+theta^2、RK4 は 1-theta^6/72+theta^8/576 と
     相対誤差 1e-10 以内で毎回一致する
  C2 同じ計算で、SE は x^2+v^2-theta*x*v、VV は v^2+(1-theta^2/4)x^2 が 1e-10 以内で一定である。
     エネルギー比は SE が [1/(1+theta/2), 1/(1-theta/2)]、VV が [1-theta^2/4, 1] の中にとどまる（余裕 1e-9）
  C3 振り子、t=10 での (q,v) の誤差（基準は scipy DOP853、許容誤差 1e-13）から求めた次数と、理論値 1,1,2,4 との差が 0.2 以内。
     刻み幅は 0.02、0.01、0.005（RK4 は 0.1、0.05、0.025）
  C4 振り子の周期（速度ベレ法、h=0.002、v の符号が負から正に変わる時刻を2次補間）が楕円積分の値と相対誤差 1e-5 以内で一致する
     （10、45、90、150度）
  C5（失敗条件）VV は theta=1.9 では 1000 ステップで |x|<=1（余裕 1e-9）にとどまり、theta=2.05 では 200 ステップで |x| が 1e38 以上 1e39 未満になる
  C6 減衰 gamma=0.3 と 5 の二重井戸で、格子点の99%以上が t=80 までに (±1,0) のどちらかから 0.05 以内に入る
  C7 gamma->0 で、頂上へ入る軌道が x=0 を横切るときのエネルギー E_n と 4n*gamma/3 の比（n=1,2）が、
     gamma=0.04、0.02、0.01、0.005 の順に 1 へ近づき、gamma=0.005 で 1 との差が 0.1 以下
  C8 gamma=0.01 で、v=1 の近くの帯（n=20 から 22）のエネルギーの幅と gamma*J(E) の比が 1 から 0.01 以内（J は摩擦のない軌道の x>0 の部分での ∮v dx）

C1 から C7 は結果を見る前に決めた。C5 は初め |x|<=5 と |x|>1e30 だったが、本文に書いた値を確かめるために厳しくした。
C4 の「表の5桁との一致」と C8 は、独立検証の指摘を受けて後から加えた。
"""
import math
import pathlib
import platform

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy
from scipy.integrate import quad, solve_ivp
from scipy.special import ellipk

FIGS = pathlib.Path(__file__).resolve().parent.parent / "figs"
BLUE, ORANGE, GREEN, RED, GRAY, PURPLE = "#1F4E79", "#B35C00", "#2E6B30", "#A12A2A", "#555555", "#5B3A8C"


def step_ee(f, x, v, h):
    return x + h * v, v + h * f(x)


def step_se(f, x, v, h):
    v = v + h * f(x)
    return x + h * v, v


def step_vv(f, x, v, h):
    v = v + 0.5 * h * f(x)
    x = x + h * v
    return x, v + 0.5 * h * f(x)


def step_rk(f, x, v, h):
    k1, l1 = v, f(x)
    k2, l2 = v + 0.5 * h * l1, f(x + 0.5 * h * k1)
    k3, l3 = v + 0.5 * h * l2, f(x + 0.5 * h * k2)
    k4, l4 = v + h * l3, f(x + h * k3)
    return x + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6, v + h * (l1 + 2 * l2 + 2 * l3 + l4) / 6


STEPS = {"EE": step_ee, "SE": step_se, "VV": step_vv, "RK4": step_rk}


def run(name, f, x, v, h, n):
    out = np.empty((n + 1, 2))
    out[0] = x, v
    st = STEPS[name]
    for i in range(1, n + 1):
        x, v = st(f, x, v, h)
        out[i] = x, v
    return out


def harmonic():
    th, n = 0.5, 2000
    f = lambda x: -x
    traj = {k: run(k, f, 1.0, 0.0, th, n) for k in STEPS}
    en = {k: (z**2).sum(axis=1) for k, z in traj.items()}
    for k, g in (("EE", 1 + th**2), ("RK4", 1 - th**6 / 72 + th**8 / 576)):
        r = en[k][1:] / en[k][:-1]
        assert np.max(np.abs(r / g - 1)) < 1e-10, k
    x, v = traj["SE"].T
    assert np.ptp(x * x + v * v - th * x * v) < 1e-10
    lo, hi = 1 / (1 + th / 2), 1 / (1 - th / 2)
    assert en["SE"].min() > lo - 1e-9 and en["SE"].max() < hi + 1e-9
    x, v = traj["VV"].T
    assert np.ptp(v * v + (1 - th**2 / 4) * x * x) < 1e-10
    assert en["VV"].min() > 1 - th**2 / 4 - 1e-9 and en["VV"].max() < 1 + 1e-9
    print("C1,C2 ok. E(1000)/E(0): RK4 %.4f (理論 %.4f); SE range %.3f-%.3f (理論 %.3f-%.3f); VV %.4f-%.4f; EE 40 steps %.3e (理論 %.3e)"
          % (en["RK4"][-1], (1 - th**6 / 72 + th**8 / 576) ** n, en["SE"].min(), en["SE"].max(), lo, hi,
             en["VV"].min(), en["VV"].max(), en["EE"][40], (1 + th**2) ** 40))
    # 失敗条件
    a = run("VV", f, 1.0, 0.0, 1.9, 1000)[:, 0]
    b = run("VV", f, 1.0, 0.0, 2.05, 200)[:, 0]
    assert np.max(np.abs(a)) <= 1 + 1e-9 and 1e38 <= np.max(np.abs(b)) < 1e39
    print("C5 ok. max|x|: theta=1.9 -> %.3f, theta=2.05 -> %.2e" % (np.max(np.abs(a)), np.max(np.abs(b))))
    return traj, en, th


def orders():
    f = lambda q: -math.sin(q)
    ref = solve_ivp(lambda t, z: [z[1], -math.sin(z[0])], (0, 10), [math.pi / 2, 0], method="DOP853",
                    rtol=1e-13, atol=1e-13).y[:, -1]
    for k, p in (("EE", 1), ("SE", 1), ("VV", 2), ("RK4", 4)):
        hs = (0.1, 0.05, 0.025) if k == "RK4" else (0.02, 0.01, 0.005)
        er = [np.linalg.norm(run(k, f, math.pi / 2, 0.0, h, round(10 / h))[-1] - ref) for h in hs]
        o = [math.log2(er[i] / er[i + 1]) for i in range(2)]
        print(f"C3 {k}: h={hs} err={['%.2e' % e for e in er]} order={['%.3f' % x for x in o]}")
        assert all(abs(x - p) <= 0.2 for x in o), k
        assert [round(x, 2) for x in o] == {"EE": [1.07, 1.03], "SE": [1.0, 1.0], "VV": [2.0, 2.0], "RK4": [3.87, 3.94]}[k]   # 本文の表


def periods():
    f = lambda q: -math.sin(q)
    for deg in (10, 45, 90, 150):
        q0, h = math.radians(deg), 0.002
        exact = 4 * ellipk(math.sin(q0 / 2) ** 2)
        z = run("VV", f, q0, 0.0, h, int(1.1 * exact / h))
        v = z[:, 1]
        i = next(j for j in range(200, len(v) - 1) if v[j] > 0 >= v[j + 1])   # 左端から戻り右端で v が正から負へ
        c = np.polyfit([-1, 0, 1, 2], v[i - 1:i + 3], 2)
        r = np.roots(c)
        r = float(r[np.argmin(np.abs(r - 0.5))].real)
        T = (i + r) * h
        s2, s4 = 1 + q0**2 / 16, 1 + q0**2 / 16 + 11 * q0**4 / 3072
        print(f"C4 {deg}: VV {T / (2 * math.pi):.5f}  exact {exact / (2 * math.pi):.5f}  2nd {s2:.5f}  4th {s4:.5f}")
        assert abs(T / exact - 1) < 1e-5
        assert round(T / (2 * math.pi), 5) == {10: 1.00191, 45: 1.03997, 90: 1.18034, 150: 1.76220}[deg]   # 本文の表4.2


def double_well():
    f = lambda x: x - x * x * x
    X, V = np.meshgrid(np.linspace(-2, 2, 241), np.linspace(-1.6, 1.6, 193))
    basins = {}
    for g in (0.3, 5.0):
        x, v, h = X.copy(), V.copy(), 0.05
        F = lambda x, v: f(x) - g * v
        for _ in range(1600):
            k1, l1 = v, F(x, v)
            k2, l2 = v + h / 2 * l1, F(x + h / 2 * k1, v + h / 2 * l1)
            k3, l3 = v + h / 2 * l2, F(x + h / 2 * k2, v + h / 2 * l2)
            k4, l4 = v + h * l3, F(x + h * k3, v + h * l3)
            x, v = x + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6, v + h * (l1 + 2 * l2 + 2 * l3 + l4) / 6
        near = np.minimum(np.hypot(x - 1, v), np.hypot(x + 1, v)) < 0.05
        print(f"C6 gamma={g}: 収束した格子点の割合 {near.mean():.4f}")
        assert near.mean() >= 0.99
        basins[g] = np.sign(x)
    return X, V, basins


def separatrix(g, ncross, tmax=400):
    """頂上 (0,0) へ入る軌道（安定多様体、x>0 の側から入る枝）を時間を逆に追い、x=0 を横切る v を返す。"""
    lam = (-g - math.sqrt(g * g + 4)) / 2                     # 安定な固有値
    z0 = [1e-7, lam * 1e-7]
    ev = lambda s, z: z[0]
    s = solve_ivp(lambda s, z: [-z[1], -(z[0] - z[0] ** 3) + g * z[1]], (0, tmax), z0, events=ev,
                  rtol=1e-11, atol=1e-13, max_step=0.05)
    v = [y[1] for t, y in zip(s.t_events[0], s.y_events[0]) if t > 1e-6]
    return v[:ncross], s


def bands():
    prev, table = None, []
    for g in (0.04, 0.02, 0.01, 0.005):
        v, _ = separatrix(g, 2, tmax=80)
        r = [0.5 * v[n - 1] ** 2 / (4 * n * g / 3) for n in (1, 2)]
        print(f"C7 gamma={g}: E_n/(4n*gamma/3) = {r[0]:.4f}, {r[1]:.4f}  (v={v[0]:.4f},{v[1]:.4f})")
        if prev:
            assert all(abs(a - 1) < abs(b - 1) for a, b in zip(r, prev))
        prev = r
        table.append(tuple(round(q, 3) for q in r))
    assert all(abs(a - 1) <= 0.1 for a in prev)
    assert table == [(1.143, 1.290), (1.077, 1.152), (1.041, 1.081), (1.022, 1.043)]      # 演習4.14の解答の表


def wide_bands():
    """v=1 の近くでの帯の幅（演習4.14(c)）。"""
    def J(E):
        xm = math.sqrt(1 + math.sqrt(1 + 4 * E))
        g = lambda p: math.sqrt(max(0.0, 2 * (E + (xm * math.sin(p)) ** 2 / 2 - (xm * math.sin(p)) ** 4 / 4))) * xm * math.cos(p)
        return 2 * quad(g, 0, math.pi / 2)[0]
    g = 0.01
    v, _ = separatrix(g, 22, tmax=200)
    E = [0.5 * u * u for u in v]
    r = [(E[n - 1] - E[n - 2]) / (g * J((E[n - 1] + E[n - 2]) / 2)) for n in (20, 21, 22)]
    print(f"C8 gamma={g}: v_21={abs(v[20]):.4f}, 幅/(gamma*J) = {['%.5f' % q for q in r]}")
    assert all(abs(q - 1) < 0.01 for q in r)


def fig_methods(traj, en, th):
    fig, ax = plt.subplots(1, 2, figsize=(6.5, 2.7), gridspec_kw={"width_ratios": [1, 1.75]})
    c = np.linspace(0, 2 * np.pi, 200)
    ax[0].plot(np.cos(c), np.sin(c), color="black", lw=0.8, ls=":")
    ax[0].plot(*traj["EE"][:7].T, color=RED, marker="o", ms=3, lw=1.1, label="EE")
    ax[0].plot(*traj["SE"][:14].T, color=ORANGE, marker="s", ms=3, lw=0, label="SE")
    ax[0].plot(*traj["VV"][:14].T, color=BLUE, marker="^", ms=3, lw=0, label="VV")
    ax[0].set_xlim(-2, 2); ax[0].set_ylim(-2, 2); ax[0].set_aspect("equal")
    ax[0].set_xlabel(r"$x$"); ax[0].set_ylabel(r"$v$")
    ax[0].legend(loc="upper center", ncol=3, frameon=False, fontsize=8, handlelength=1.2, columnspacing=0.8,
                 handletextpad=0.2, borderaxespad=0.1)
    t = np.arange(len(en["RK4"])) * th
    ax[1].plot(t[:4], en["EE"][:4], color=RED, lw=1.4)
    ax[1].text(14, 1.66, "EE", color=RED, va="center")
    ax[1].fill_between([0, 1000], en["SE"].min(), en["SE"].max(), color=ORANGE, alpha=0.30, lw=0)
    ax[1].text(1010, 1.17, "SE", color=ORANGE, va="center")
    ax[1].fill_between([0, 1000], en["VV"].min(), en["VV"].max(), color=BLUE, alpha=0.75, lw=0)
    ax[1].text(1010, 0.97, "VV", color=BLUE, va="center")
    ax[1].plot(t, en["RK4"], color=GREEN, lw=1.8)
    ax[1].text(1010, en["RK4"][-1], "RK4", color=GREEN, va="center")
    ax[1].set_xlim(0, 1000); ax[1].set_ylim(0.5, 1.75)
    ax[1].set_xlabel(r"$\omega t$"); ax[1].set_ylabel(r"$E/E_0$")
    fig.tight_layout()
    fig.savefig(FIGS / "ch04_methods.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def fig_phase(X, V, basins):
    fig, ax = plt.subplots(1, 3, figsize=(6.6, 2.75), sharey=True)
    U = X**4 / 4 - X**2 / 2
    E = V**2 / 2 + U
    ax[0].contour(X, V, E, levels=[-0.2, -0.1, 0.15, 0.6], colors=BLUE, linewidths=0.9, linestyles="solid")
    ax[0].contour(X, V, E, levels=[0], colors=RED, linewidths=1.5)
    for (x, v) in ((1, math.sqrt(2 * 0.15)), (-1, math.sqrt(2 * 0.15)), (0, math.sqrt(1.2)), (0, math.sqrt(0.3))):
        ax[0].annotate("", (x + 0.13, v), (x - 0.05, v), arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=0.9))
    for a, g in zip(ax[1:], (0.3, 5.0)):
        a.contourf(X, V, basins[g], levels=[-2, 0, 2], colors=["#F3DEC9", "#D3E0EC"])
        starts = ((-0.7, 1.25), (0.7, -1.25)) if g < 1 else ((-0.95 + 0.6, 1.4), (-1.9, 1.4), (0.9, -1.4), (1.9, -1.4), (0.35, 1.4), (-0.6, -1.4))
        for z0 in starts:
            s = solve_ivp(lambda t, z: [z[1], z[0] - z[0] ** 3 - g * z[1]], (0, 60), z0, rtol=1e-9, atol=1e-10, max_step=0.03)
            a.plot(*s.y, color=GRAY if g > 1 else BLUE, lw=1.0)
            k = np.searchsorted(s.t, 0.6 if g < 1 else 0.12)
            a.annotate("", s.y[:, k + 2], s.y[:, k], arrowprops=dict(arrowstyle="-|>", color=GRAY if g > 1 else BLUE, lw=1))
    xs = np.linspace(-1.9, 1.9, 200)
    ax[2].plot(xs, (xs - xs**3) / 5, color=RED, lw=1.8)
    for a in ax:
        a.plot([-1, 1], [0, 0], "o", color="black", ms=4)
        a.plot(0, 0, "o", mfc="white", mec="black", ms=4.5)
        a.set_xlim(-2, 2); a.set_ylim(-1.6, 1.6); a.set_xlabel(r"$x$")
    ax[0].set_ylabel(r"$v$")
    for a, s in zip(ax, (r"$\gamma=0$", r"$\gamma=0.3$", r"$\gamma=5$")):
        a.set_title(s, fontsize=10)
    fig.tight_layout()
    fig.savefig(FIGS / "ch04_phase.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def main():
    print(f"Python {platform.python_version()}, NumPy {np.__version__}, SciPy {scipy.__version__}, Matplotlib {matplotlib.__version__}")
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "mathtext.fontset": "cm", "pdf.fonttype": 42})
    traj, en, th = harmonic()
    orders()
    periods()
    bands()
    wide_bands()
    X, V, basins = double_well()
    fig_methods(traj, en, th)
    fig_phase(X, V, basins)
    print("sim_ch04: OK")


if __name__ == "__main__":
    main()
