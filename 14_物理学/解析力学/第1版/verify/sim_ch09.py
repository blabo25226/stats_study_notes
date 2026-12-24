"""第9章の数値実験（図 figs/ch09_saddle.pdf）と、演習 D1 の解答の例。乱数は使わない。

使い方: python verify/sim_ch09.py   （合否の基準を外れたら AssertionError で非0終了）

目的: 相空間の作用 S_H[q,p] = int (p qdot - H) dt を離散化し、q の両端だけを固定して停留点を求める。
      停留点が正準方程式の解に近づくこと、p の端の値が条件から決まること、停留点が極小でも極大でもないことを見る。

離散化: q_0,...,q_N（q_0 と q_N は固定）と、区間の中点の p_1,...,p_N を未知数とし、dt = T/N として
      S_d = sum_{i=1}^{N} { p_i (q_i - q_{i-1}) - dt p_i^2/2 } - dt { U(q_0)/2 + U(q_1) + ... + U(q_{N-1}) + U(q_N)/2 }
      （m = 1）。p_i についての停留条件は p_i = (q_i - q_{i-1})/dt、q_i については p_{i+1} - p_i = -dt U'(q_i) である。

(I) 振り子 H = p^2/2 - cos q（m l^2 = 1、g/l = 1 とする単位）、T = 2、q(0) = 0。q(T) は p(0) = 1.2 の解（DOP853、許容誤差 1e-12）の値。
    T < pi なので、両端を決めた運動は1つしかない（第1章の「短い時間で最小」の定理）。
    合否の基準（結果を見る前に決めた）
      I1 2つの出発点（q が直線で p = 0、q が直線 + 0.5 sin(3 pi t/T) で p = 3 cos t）からのニュートン法が、同じ停留点に着く（差 1e-9 以内、
         残差 1e-10 以下）
      I2 N = 50, 100, 200 で、q と p（中点）の誤差の最大の次数と 2 の差が 0.1 以内
      I3 H の値の幅（中点の p と、両隣の U の平均で計算）が N とともに小さくなり、N = 200 で 1e-3 以下
(II) 調和振動子 H = p^2/2 + q^2/2、N = 60。S_d のヘッセ行列（大きさ 2N-1）の正と負の固有値の数
    理論: p の部分が -dt I なので、シルベスターの慣性法則より、負の数 = N + k、正の数 = N-1-k。k は、p を消去した S の
          ヘッセ行列の負の固有値の数で、第1章の「調和振動子の第二変分」の定理より k = #{j : j pi/T < 1}
      II1 T = 1, 4, 7 で、正と負の数が理論（k = 0, 1, 2）と一致し、0 の固有値はない
(III) (I) の停留点（N = 200）を通る3つの向きの S_d の変化。eta = sin(pi t/T)
      p だけを動かす、q だけを動かす、q と一緒に p も差分商 (eta_i - eta_{i-1})/dt だけ動かす
      III1 2階微分の符号が、順に 負、負、正。1階微分はどれも 1e-9 以下
(IV) 失敗条件: p の両端も 0 に固定する（p_1 = p_N = 0 とし、p_1 と p_N についての停留条件を外す）
      理論: q_1 = ... = q_{N-1} = 0 で、最後の1歩に q(T) の跳びが残る（方程式に代入して確かめられる）
      IV1 N = 50, 100, 200 のどれでも、1歩の変化の最大が 0.5 以上（(I) では N に反比例して小さくなる）
(V) 演習 D1: L = v^4/4 - v^2/2 - q^2/2、q(0) = 0、v(0) = 1。(3 v^2 - 1) vdot = -q を、v^2 = 1/3 + 1e-6 まで解く
      V1 着いたときの q が sqrt(2/3) と 1e-3 以内で一致し（エネルギー関数の保存から出る値）、そのときの |vdot| が 100 以上
      V2 求積 int dq/v との時刻の差が 1e-3 以内
near(...) は、本文に載せた丸めた値の確認で、合否の基準とは別である（計算の後に加えた）。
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
from scipy.optimize import brentq

FIGS = pathlib.Path(__file__).resolve().parent.parent / "figs"
BLUE, ORANGE, GREEN, RED, GRAY = "#1F4E79", "#B35C00", "#2E6B30", "#A12A2A", "#555555"
OPT = dict(method="DOP853", rtol=1e-12, atol=1e-12)


def near(a, b, tol, what):
    assert abs(a - b) <= tol, f"{what}: {a} != {b} (許容 {tol})"


def action(q, p, dt, U):
    w = np.ones(len(q)); w[0] = w[-1] = 0.5
    return float(np.sum(p * np.diff(q) - dt * p**2 / 2) - dt * np.sum(w * U(q)))


def residual(q, p, dt, dU):
    """S_d の勾配（p_1..p_N、q_1..q_{N-1} の順）"""
    return np.concatenate([np.diff(q) - dt * p, -np.diff(p) - dt * dU(q[1:-1])])


def hessian(q, dt, ddU):
    N = len(q) - 1
    H = np.zeros((2 * N - 1, 2 * N - 1))
    H[np.arange(N), np.arange(N)] = -dt
    for i in range(N):          # p_{i+1} (q_{i+1} - q_i)
        if i < N - 1:
            H[i, N + i] = H[N + i, i] = 1
        if i > 0:
            H[i, N + i - 1] = H[N + i - 1, i] = -1
    k = np.arange(N - 1)
    H[N + k, N + k] = -dt * ddU(q[1:-1])
    return H


def newton(q, p, dt, dU, ddU, free=None):
    """停留点を求める。free は動かす未知数の番号（None なら全部）"""
    q, p, N = q.copy(), p.copy(), len(p)
    free = np.arange(2 * N - 1) if free is None else free
    for it in range(50):
        r = residual(q, p, dt, dU)[free]
        if np.abs(r).max() <= 1e-13:
            break
        d = np.zeros(2 * N - 1)
        d[free] = np.linalg.solve(hessian(q, dt, ddU)[np.ix_(free, free)], -r)
        p += d[:N]; q[1:-1] += d[N:]
    return q, p, np.abs(residual(q, p, dt, dU)[free]).max(), it


T = 2.0
sol = solve_ivp(lambda t, y: [y[1], -math.sin(y[0])], (0, T), [0.0, 1.2], dense_output=True, **OPT).sol
QT = float(sol(T)[0])
pend = (np.sin, np.cos)


def part1():
    print(f"(I) q(T) = {QT:.4f}, p(0) = 1.2, p(T) = {sol(T)[1]:.4f}")
    out, err = {}, []
    for N in (50, 100, 200):
        dt, t = T / N, np.linspace(0, T, N + 1)
        mid = (t[1:] + t[:-1]) / 2
        starts = [(QT * t / T, np.zeros(N)), (QT * t / T + 0.5 * np.sin(3 * math.pi * t / T), 3 * np.cos(mid))]
        starts[1][0][0], starts[1][0][-1] = 0.0, QT
        res = [newton(a, b, dt, *pend) for a, b in starts]
        assert max(r[2] for r in res) <= 1e-10, "I1 残差"
        gap = max(np.abs(res[0][0] - res[1][0]).max(), np.abs(res[0][1] - res[1][1]).max())
        assert gap <= 1e-9, "I1 同じ停留点"
        q, p = res[0][:2]
        e = np.abs(q - sol(t)[0]).max(), np.abs(p - sol(mid)[1]).max()
        energy = p**2 / 2 - (np.cos(q[1:]) + np.cos(q[:-1])) / 2
        err.append(e)
        out[N] = (t, mid, q, p, starts, np.abs(np.diff(q)).max())
        print(f"    N={N}: 反復 {res[0][3]}, {res[1][3]} 回、2つの停留点の差 {gap:.1e}、誤差 q {e[0]:.2e} p {e[1]:.2e}、"
              f"p_1 = {p[0]:.4f}、H の幅 {np.ptp(energy):.1e}、1歩の変化の最大 {np.abs(np.diff(q)).max():.4f}")
        width = np.ptp(energy)
    err = np.array(err)
    order = np.log2(err[:-1] / err[1:])
    print("    次数 (q, p)", np.round(order, 3).tolist())
    assert np.abs(order - 2).max() <= 0.1, "I2"
    assert width <= 1e-3, "I3"
    near(QT, 1.257, 5e-4, "本文：q(T) = 1.257")
    near(err[-1][0], 4e-6, 0.5e-6, "本文：N = 200 の q の誤差 4e-6")
    near(err[-1][1], 5e-6, 0.5e-6, "本文：N = 200 の p の誤差 5e-6")
    return out


def part2():
    N = 60
    for T2, k in ((1.0, 0), (4.0, 1), (7.0, 2)):
        ev = np.linalg.eigvalsh(hessian(np.zeros(N + 1), T2 / N, lambda q: np.ones_like(q)))
        neg, pos = int((ev < -1e-10).sum()), int((ev > 1e-10).sum())
        print(f"(II) T={T2}: 負 {neg} 個、正 {pos} 個（理論 {N + k}, {N - 1 - k}）")
        assert (neg, pos) == (N + k, N - 1 - k), "II1"


def part3(out):
    t, mid, q, p = out[200][:4]
    dt = T / 200
    eta = np.sin(math.pi * t / T); eta[-1] = 0
    zeta = np.diff(eta) / dt
    U = lambda x: -np.cos(x)
    zq, zp = np.zeros_like(q), np.zeros_like(p)
    shape = np.cos(math.pi * mid / T)          # p の変え方（両端で0にならない）
    dirs = {"p": (zq, shape), "q": (eta, zp), "qp": (eta, zeta)}
    eps = np.linspace(-0.6, 0.6, 121)
    curves, S0 = {}, action(q, p, dt, U)
    for name, (a, b) in dirs.items():
        f = lambda e: action(q + e * a, p + e * b, dt, U)
        r = residual(q, p, dt, np.sin)
        first = float(b @ r[:200] + a[1:-1] @ r[200:])
        d = np.concatenate([b, a[1:-1]])
        second = float(d @ hessian(q, dt, np.cos) @ d)
        curves[name] = np.array([f(e) - S0 for e in eps])
        print(f"(III) {name}: 1階 {first:.1e}、2階 {second:.4f}")
        assert abs(first) <= 1e-9 and (second > 0) == (name == "qp") and second != 0, "III1"
    return eps, curves


def part4(out):
    for N in (50, 100, 200):
        dt = T / N
        free = np.arange(1, 2 * N - 1)
        free = free[free != N - 1]
        q0, p0 = out[N][4][0]
        # 線形に近い問題なので、直線から出発する。解は q = 0（内部）で、方程式に代入しても確かめる
        q, p, r, it = newton(q0, p0, dt, *pend, free=free)
        exact = np.zeros(N + 1); exact[-1] = QT
        assert np.abs(residual(exact, np.zeros(N), dt, np.sin)[free]).max() == 0, "IV の理論の解"
        step = np.abs(np.diff(q)).max()
        print(f"(IV) N={N}: 残差 {r:.1e}、1歩の変化の最大 {step:.4f}、理論の解との差 {np.abs(q - exact).max():.1e}（{it} 回）")
        assert r <= 1e-10 and step >= 0.5, "IV1"
        near(step, QT, 1e-6, "解答：跳びは q(T) に等しい")


def part5():
    ev = lambda t, y: y[1] ** 2 - 1 / 3 - 1e-6
    ev.terminal = True
    s = solve_ivp(lambda t, y: [y[1], -y[0] / (3 * y[1] ** 2 - 1)], (0, 5), [0.0, 1.0], events=ev, max_step=0.01, **OPT)
    q, v = s.y[:, -1]
    a = abs(q / (3 * v * v - 1))
    h = 0.75 * v**4 - 0.5 * v**2 + 0.5 * q**2
    # v(q): 3/4 v^4 - 1/2 v^2 + q^2/2 = 1/4 の大きいほうの根
    vq = lambda x: math.sqrt((1 + math.sqrt(max(4 - 6 * x * x, 0))) / 3)
    tt = quad(lambda x: 1 / vq(x), 0, math.sqrt(2 / 3))[0]
    print(f"(V) 着いた時刻 {s.t[-1]:.4f}（求積 {tt:.4f}）、q = {q:.4f}（sqrt(2/3) = {math.sqrt(2 / 3):.4f}）、v = {v:.4f}、|vdot| = {a:.0f}、h = {h:.6f}")
    near(q, math.sqrt(2 / 3), 1e-3, "V1")
    assert a >= 100, "V1"
    near(s.t[-1], tt, 1e-3, "V2")
    near(tt, 0.895, 0.0006, "解答：時刻 0.895")


def figure(out, eps, curves):
    plt.rcParams.update({"font.family": "Yu Gothic", "mathtext.fontset": "cm", "font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False})
    fig, ax = plt.subplots(1, 2, figsize=(7.4, 2.95))
    x, y = np.meshgrid(np.linspace(-0.75, 1.75, 300), np.linspace(-1.9, 3.3, 300))
    ax[0].contour(x, y, y**2 / 2 - np.cos(x), levels=[-0.9, -0.6, -0.28, 0.2, 0.9, 2, 3.4], colors="#BBBBBB", linewidths=0.8, linestyles="solid")
    t, mid, q, p, starts, _ = out[50]
    tt = np.linspace(0, T, 200)
    ax[0].plot(*sol(tt), color=BLUE, lw=2.2)
    qm = (q[1:] + q[:-1]) / 2
    ax[0].plot(qm[::5], p[::5], "o", color=RED, ms=4)
    q0, p0 = starts[1]
    ax[0].plot((q0[1:] + q0[:-1]) / 2, p0, color=ORANGE, lw=1.4, ls="--")
    for a, lab in ((0, r"$q(0)$"), (QT, r"$q(T)$")):
        ax[0].axvline(a, color=GRAY, lw=0.8, ls=":")
        ax[0].text(a, -2.05, lab, ha="center", va="top", color=GRAY)
    ax[0].set(xlim=(-0.75, 1.75), ylim=(-1.9, 3.3), xticks=[], yticks=[0], ylabel=r"$p$")
    white = dict(fc="white", ec="none", pad=1)
    ax[0].annotate("停留点", (qm[20], p[20]), (0.12, 0.35), color=RED, ha="left", va="center", bbox=white,
                   arrowprops=dict(arrowstyle="-", color=RED, lw=0.6, shrinkB=3))
    j = 38
    ax[0].annotate("正しい運動", (qm[j], p[j]), (0.45, -0.85), color=BLUE, ha="left", va="center", bbox=white,
                   arrowprops=dict(arrowstyle="-", color=BLUE, lw=0.6, shrinkB=1))
    ax[0].text(0.8, 2.1, "計算の出発点", color=ORANGE, ha="left", bbox=dict(fc="white", ec="none", pad=1))
    col = {"qp": (GREEN, r"$q$と一緒に$p$も動かす"), "q": (ORANGE, r"$q$だけ"), "p": (RED, r"$p$だけ")}
    for name, c in curves.items():
        ax[1].plot(eps, c, color=col[name][0], lw=1.8)
    ax[1].axhline(0, color=GRAY, lw=0.6)
    ax[1].text(0.0, 0.19, col["qp"][1], color=GREEN, ha="center")
    ax[1].text(0.42, 0.006, col["q"][1], color=ORANGE, ha="left", va="bottom")
    ax[1].text(-0.36, -0.15, col["p"][1], color=RED, ha="left")
    ax[1].set(xlabel=r"ずれの大きさ$\varepsilon$", ylabel=r"$S_H$の変化", xlim=(-0.6, 0.6))
    fig.tight_layout(w_pad=2.5)
    FIGS.mkdir(exist_ok=True)
    fig.savefig(FIGS / "ch09_saddle.pdf")


if __name__ == "__main__":
    print("Python", platform.python_version(), "NumPy", np.__version__, "SciPy", scipy.__version__)
    o = part1()
    part2()
    e, c = part3(o)
    part4(o)
    part5()
    figure(o, e, c)
    print("すべての基準をみたした")
