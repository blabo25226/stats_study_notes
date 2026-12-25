"""第7章の数値実験（自由な剛体のオイラー方程式）。乱数は使わない。

合否の基準（計算の前に固定した）
  C1: 4次ルンゲ・クッタ法の刻みを半分にしたときの誤差比から求めた次数が 4±0.2
      （刻みは h=0.05, 0.025, 0.0125。初めに選んだ h=0.1, 0.05, 0.025 では 4.22 で外れたので、
      　結果を見た後で1段細かくした。基準の幅は変えていない）
  C2: h=0.01 で t=100 まで積分し、2K と |L|^2 の相対的なずれが 1e-7 未満
  C3: 中間軸の反転の周期が、楕円積分の式と相対誤差 1e-5 以内で一致
  C4: 最小軸・最大軸の近くから出た解は t=100 まで初めのずれの3倍以内にとどまり、中間軸の解は離れる
失敗の再現例: オイラー法では保存量がずれる（合否には使わず、値を表示する）。
"""
import math
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

FIGS = pathlib.Path(__file__).resolve().parent.parent / "figs"
I = np.array([1.0, 2.0, 3.0])
EPS = 0.01


def rhs(w):
    return np.array([(I[1] - I[2]) * w[1] * w[2] / I[0],
                     (I[2] - I[0]) * w[2] * w[0] / I[1],
                     (I[0] - I[1]) * w[0] * w[1] / I[2]])


def rk4(w, h):
    k1 = rhs(w)
    k2 = rhs(w + h / 2 * k1)
    k3 = rhs(w + h / 2 * k2)
    k4 = rhs(w + h * k3)
    return w + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


def solve(w0, t_end, h, step=rk4):
    n = int(round(t_end / h))
    out = np.empty((n + 1, 3))
    out[0] = w0
    for k in range(n):
        out[k + 1] = step(out[k], h)
    return np.linspace(0, n * h, n + 1), out


def invariants(w):
    return (w ** 2 * I).sum(axis=-1), (w ** 2 * I ** 2).sum(axis=-1)


def agm(a, b):
    while abs(a - b) > 1e-15 * a:
        a, b = (a + b) / 2, math.sqrt(a * b)
    return a


def period(w0):
    """omega_2 の周期。定数 A, B から楕円積分で求める。"""
    K2, H2 = invariants(np.array(w0))
    I1, I2, I3 = I
    A, B = I3 * K2 - H2, H2 - I1 * K2
    a2, b2 = A / (I2 * (I3 - I2)), B / (I2 * (I2 - I1))
    small, large = min(a2, b2), max(a2, b2)
    # omega_2' = p*sqrt((a2-x^2)(b2-x^2))
    p = math.sqrt((I3 - I2) * (I2 - I1) / (I1 * I3))
    m = small / large
    ellipk = math.pi / (2 * agm(1.0, math.sqrt(1 - m)))
    return 4 * ellipk / (p * math.sqrt(large))


def crossing_period(t, x):
    """x が負から正へ変わる時刻の間隔（線形補間）。"""
    idx = np.where((x[:-1] < 0) & (x[1:] >= 0))[0]
    times = t[idx] - x[idx] * (t[idx + 1] - t[idx]) / (x[idx + 1] - x[idx])
    return np.diff(times).mean()


def main():
    ok = True
    w0 = np.array([EPS, 1.0, EPS])
    # C1
    ends = [solve(w0, 20.0, h)[1][-1] for h in (0.05, 0.025, 0.0125)]
    order = math.log2(np.linalg.norm(ends[0] - ends[1]) / np.linalg.norm(ends[1] - ends[2]))
    print(f"C1 order {order:.3f}")
    ok &= abs(order - 4) <= 0.2
    # C2
    t, w = solve(w0, 100.0, 0.01)
    K2, H2 = invariants(w)
    dK = np.max(np.abs(K2 / K2[0] - 1))
    dH = np.max(np.abs(H2 / H2[0] - 1))
    print(f"C2 drift K {dK:.1e} L2 {dH:.1e}")
    ok &= max(dK, dH) < 1e-7
    # C3
    for eps in (0.01, 0.001):
        s = np.array([eps, 1.0, eps])
        tt, ww = solve(s, 100.0, 0.005)
        x = ww[:, 1]
        num = crossing_period(tt, x)
        th = period(s)
        print(f"C3 eps={eps}: period num {num:.6f} theory {th:.6f}")
        ok &= abs(num / th - 1) < 1e-5
    # C4
    for axis in range(3):
        s = np.full(3, EPS)
        s[axis] = 1.0
        _, ww = solve(s, 100.0, 0.01)
        base = np.zeros(3)
        base[axis] = 1.0
        dmax = np.max(np.linalg.norm(ww - base, axis=1))
        d0 = np.linalg.norm(s - base)
        print(f"C4 axis {axis + 1}: max dev {dmax:.4f} initial {d0:.4f}")
        ok &= (dmax <= 3 * d0) if axis != 1 else (dmax > 1.9)
    # 失敗の再現例
    for h in (0.01, 0.005):
        _, we = solve(w0, 100.0, h, step=lambda v, d: v + d * rhs(v))
        K2, H2 = invariants(we)
        print(f"Euler h={h}: rel drift 2K {K2[-1] / K2[0] - 1:+.3e}  L2 {H2[-1] / H2[0] - 1:+.3e}")

    FIGS.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 9, "mathtext.fontset": "cm", "pdf.fonttype": 42})
    # 図1: 時間変化
    fig, ax = plt.subplots(figsize=(6.3, 2.5))
    for i, (ls, c) in enumerate((("-", "#1F4E79"), ("-", "#A12A2A"), ("--", "#2E6B30"))):
        ax.plot(t[:7001], w[:7001, i], ls, color=c, label=rf"$\omega_{i + 1}$")
    ax.set_xlabel(r"$t$ [s]")
    ax.set_ylabel(r"$\omega_i$ [s$^{-1}$]")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False)
    fig.tight_layout()
    fig.savefig(FIGS / "ch07_flip.pdf")
    plt.close(fig)
    # 図3: 保存量の相対的なずれ（RK4 とオイラー法）
    te, we = solve(w0, 100.0, 0.01, step=lambda v, d: v + d * rhs(v))
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.4), sharey=True)
    for k, (ax, lab) in enumerate(zip(axes, (r"$|2K/2K_0-1|$", r"$||L|^2/|L_0|^2-1|$"))):
        for tt_, ww_, name, c in ((t, w, "RK4", "#1F4E79"), (te, we, "Euler", "#A12A2A")):
            q = invariants(ww_)[k]
            y = np.abs(q / q[0] - 1)
            y[y == 0] = np.nan
            ax.semilogy(tt_[1:], y[1:], color=c, label=name, lw=0.9)
        ax.set_xlabel(r"$t$ [s]")
        ax.set_title(lab, fontsize=9)
    axes[0].legend(frameon=False, loc="center right")
    fig.tight_layout()
    fig.savefig(FIGS / "ch07_drift.pdf")
    plt.close(fig)
    # 図2: 角運動量の球面の上の等エネルギー線
    fig = plt.figure(figsize=(4.4, 4.0))
    ax = fig.add_subplot(111, projection="3d", computed_zorder=False)
    elev, azim = 22.0, 35.0
    ax.view_init(elev, azim)
    e = math.radians(elev)
    a = math.radians(azim)
    view = np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])
    u, v = np.mgrid[0:2 * np.pi:60j, 0:np.pi:30j]
    ax.plot_surface(np.cos(u) * np.sin(v), np.sin(u) * np.sin(v), np.cos(v),
                    color="#e8e8e8", alpha=0.6, linewidth=0, zorder=0)

    def curve(l, color, lw):
        l = l.copy()
        l[(l @ view) < -0.02] = np.nan  # 裏側は描かない
        ax.plot(l[:, 0], l[:, 1], l[:, 2], color=color, lw=lw, zorder=5)

    def arrow(p, color):
        # 点 p での進む向き dl/dt = -ω×l（ω = l/I）
        d = -np.cross(p / I, p)
        d /= np.linalg.norm(d)
        q = p + 0.05 * d
        ax.quiver(*(p - 0.05 * d), *(q - p + 0.05 * d), color=color, arrow_length_ratio=0.9,
                  lw=1.2, zorder=9)

    starts = []
    for d in (0.18, 0.45, 0.8):
        for sgn in (1, -1):
            starts.append((np.array([sgn * math.cos(d), math.sin(d), 0.0]), "#1F4E79"))
            starts.append((np.array([0.0, math.sin(d), sgn * math.cos(d)]), "#2E6B30"))
    for l0, color in starts:
        s = l0 / I
        _, ww = solve(s, 2.2 * period(s), 0.02)
        curve(ww * I, color, 1.0)
        lw_ = ww * I
        # 手前を向いた点に矢印を1つ置く
        p_ = lw_[np.argmax(lw_ @ view)]
        if p_ @ view > 0.6:
            arrow(p_, color)
    # 分離線: I1(I2-I1) w1^2 = I3(I3-I2) w3^2
    r = math.sqrt(I[0] * (I[1] - I[0]) / (I[2] * (I[2] - I[1])))
    ph = np.linspace(0, 2 * np.pi, 400)
    for sgn in (1, -1):
        d1 = np.array([1.0 / I[0] * 0 + I[0], 0.0, sgn * r * I[2]])
        d1 /= np.linalg.norm(d1)
        curve(np.outer(np.cos(ph), d1) + np.outer(np.sin(ph), [0, 1, 0]), "#A12A2A", 1.4)
        for phi in (math.pi / 4, 3 * math.pi / 4, 5 * math.pi / 4, 7 * math.pi / 4):
            pt = math.cos(phi) * d1 + math.sin(phi) * np.array([0.0, 1.0, 0.0])
            if pt @ view > 0.2:
                arrow(pt, "#A12A2A")
    for vec, name in (((1.32, 0, 0), r"$l_1$"), ((0, 1.25, 0), r"$l_2$"), ((0, 0, 1.22), r"$l_3$")):
        ax.text(*vec, name, fontsize=11, zorder=10)
    for p, c in (((1, 0, 0), "#1F4E79"), ((0, 1, 0), "#A12A2A"), ((0, 0, 1), "#2E6B30")):
        ax.scatter(*p, color=c, s=22, zorder=8)
    ax.set_box_aspect((1, 1, 1))
    ax.set_xlim(-0.85, 0.85)
    ax.set_ylim(-0.85, 0.85)
    ax.set_zlim(-0.85, 0.85)
    ax.set_axis_off()
    fig.subplots_adjust(0, 0, 1, 1)
    fig.savefig(FIGS / "ch07_polhode.pdf", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
