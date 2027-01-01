"""第3章の数値実験（図 figs/ch03_drift.pdf、figs/ch03_sled.pdf）。乱数は使わない。

使い方: python verify/sim_ch03.py   （合否の基準を外れたら AssertionError で非0終了）

(A) 振り子を直交座標と乗数で解いたときの、糸の長さの条件のずれ
    単位は m = l = g = 1（時間は sqrt(l/g)）。水平（90度）から静かに放し、t <= 100 まで解く。
    f = (|r|^2 - 1)/2 とし、条件を2回微分した式から乗数を消した常微分方程式を、4次のルンゲ・クッタ法で解く。
    比べる理論値: この常微分方程式では f'' = 0、つまり f(t) = f(0) + f'(0) t（PH1 第2章の演習2.10）
    合否の基準（計算の前に決めた）
    A1 初めの速度に糸の向きの成分 1e-3 を加え、十分細かい計算（DOP853、許容誤差 1e-12）で解くと、f(t) と理論値の差が 1e-8 以下
    A2 条件に合う初期値から刻み h = 0.1, 0.05, 0.025 で解くと、|f| の最大が、h を半分にするごとに 2^3.5 分の1以下になる
    A3 引き戻す項（f'' = -2 beta f' - beta^2 f、beta = 5）を入れると、h = 0.1 での |f| の最大が、入れないときの 1/10 以下になる
    A4 毎歩、位置と速度を条件に合わせて直すと、|f| の最大が 1e-12 以下になる
    失敗条件: 引き戻す項を強くしすぎると計算が壊れる。beta h = 4 では |f| が 1 を超えるか、発散するはずである
(B) 平らな氷の上のそり（m = 2.0 kg, b = 0.50 m, u0 = 1.0 m/s, omega0 = 1.0 /s）
    B1 ダランベール・ラグランジュ方程式を直交座標と乗数で解いた軌道と、半径 u0/omega0 の円の差が 1e-8 m 以下
    B2 乗数を作用に入れてから変分した方程式（mu0 = 0）を、位置・向き・乗数の加速度の形で
       直接に解いたとき、拘束とエネルギーのずれ、保存量を使って解いた軌道との差が、どれも 1e-8 以下
    B3 mu0 を -20 から 20 kg m/s まで変えても、t <= 2 pi/omega0 での円とのずれの最大が 0.5 m を下回らない
       （B3 の値だけは、範囲 -10〜10 の試し計算で 1.56 m と分かった後に決めた。結論の根拠は本文の証明である）
(C) 糸を、ばね定数 k の硬いばねに替えた振り子（60度から放す。k は mg/l を単位として 1e3, 1e4, 1e5、t <= 3）
    C1 初めにつり合う分だけ伸ばして放すと、ばねの力と糸の張力の差の最大が、k を10倍にするごとに 10^0.8 分の1以下になる
    失敗条件: 伸ばさずに放すと、力が振動し、k を大きくしても差は小さくならない（差の最大が 0.4 以上のまま）

(D) 演習3.13(a): 円運動との向きのずれの最大を、撮影時間ごとに mu0（と初めの角速度）を選び直して最も小さくする。合否の基準はない

near(...) は、本文と解答に載せた丸めた値の確認で、合否の基準とは別である（計算の後に加えた）。
"""
import pathlib
import platform

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy
from scipy.integrate import solve_ivp
from scipy.optimize import minimize

FIGS = pathlib.Path(__file__).resolve().parent.parent / "figs"
BLUE, ORANGE, GREEN, RED, GRAY = "#1F4E79", "#B35C00", "#2E6B30", "#A12A2A", "#555555"
OPT = dict(method="DOP853", rtol=1e-12, atol=1e-13)


def near(a, b, tol, what):
    assert abs(a - b) <= tol, f"{what}: {a} != {b} (許容 {tol})"


# ---------- (A) ----------
def within(ratio, what):
    """本文の1桁の値と、計算値の比が 0.8〜1.25 倍に収まるか"""
    assert 0.8 <= ratio <= 1.25, f"{what}: 比 {ratio}"


def f_of(y):
    return (y[0] ** 2 + y[1] ** 2 - 1) / 2


def pend(y, beta=0.0):
    x, z, u, w = y
    fd, f = x * u + z * w, (x * x + z * z - 1) / 2
    s = (u * u + w * w - z + 2 * beta * fd + beta**2 * f) / (x * x + z * z)
    return np.array([u, w, -s * x, -1 - s * z])


def rk4(h, T, beta=0.0, project=False):
    y = np.array([1.0, 0.0, 0.0, 0.0])
    n = round(T / h)
    out = np.empty((n + 1, 4))
    out[0] = y
    for i in range(n):
        k1 = pend(y, beta)
        k2 = pend(y + h / 2 * k1, beta)
        k3 = pend(y + h / 2 * k2, beta)
        k4 = pend(y + h * k3, beta)
        y = y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        if project:
            r = y[:2] / np.hypot(*y[:2])
            y = np.concatenate([r, y[2:] - (y[2:] @ r) * r])
        out[i + 1] = y
        if not np.all(np.isfinite(y)) or abs(f_of(y)) > 1e6:
            out[i + 1:] = np.nan
            break
    return np.arange(n + 1) * h, out.T


def part_a():
    T = 100.0
    t = np.linspace(0, T, 2001)
    s = solve_ivp(lambda t, y: pend(y), (0, T), [1, 0, 1e-3, 0], t_eval=t, **OPT)
    d = np.abs(f_of(s.y) - 1e-3 * t).max()
    print(f"(A1) f(t) と f(0) + f'(0)t の差の最大 {d:.1e}、t = 100 での長さ {np.sqrt(1 + 2 * f_of(s.y)[-1]):.4f}")
    assert d <= 1e-8, "A1"
    within(d / 4e-10, "本文 A1 4e-10")
    near(np.sqrt(1 + 2 * f_of(s.y)[-1]), 1.095, 5e-4, "本文 A1 長さ")
    curves, fmax = {}, []
    for h in (0.1, 0.05, 0.025):
        tt, y = rk4(h, T)
        curves[h] = (tt, np.abs(f_of(y)))
        fmax.append(np.nanmax(np.abs(f_of(y))))
    order = np.log2(np.array(fmax[:-1]) / np.array(fmax[1:]))
    print("(A2) |f| の最大", ["%.3g" % v for v in fmax], "次数", order.round(2))
    assert np.all(order >= 3.5), "A2"
    near(fmax[0], 0.038, 5e-4, "本文 A2 |f| の最大"), near(order[-1], 4.0, 0.05, "本文 A2 次数")
    tt, y = rk4(0.1, T, beta=5.0)
    curves["stab"] = (tt, np.abs(f_of(y)))
    ms = np.abs(f_of(y)).max()
    print(f"(A3) 引き戻す項あり |f| の最大 {ms:.2e}、比 {ms / fmax[0]:.4f}")
    assert ms <= 0.1 * fmax[0], "A3"
    near(ms, 1.0e-4, 5e-6, "本文 A3 |f| の最大")
    tt, yp = rk4(0.1, T, project=True)
    mp = np.abs(f_of(yp)).max()
    print(f"(A4) 毎歩直す |f| の最大 {mp:.1e}")
    assert mp <= 1e-12, "A4"
    assert mp <= 1e-15, "本文 A4 1e-15 以下"
    # 位置そのものの誤差（基準は角度の方程式）
    ref = solve_ivp(lambda t, q: [q[1], -np.sin(q[0])], (0, T), [np.pi / 2, 0], t_eval=tt, **OPT).y
    for name, yy in (("なし", rk4(0.1, T)[1]), ("引き戻す項", y), ("毎歩直す", yp)):
        e = np.hypot(yy[0] - np.sin(ref[0]), yy[1] + np.cos(ref[0])).max()
        en = np.abs((yy[2] ** 2 + yy[3] ** 2) / 2 + yy[1]).max()
        print(f"     位置の誤差の最大（{name}） {e:.2e}、エネルギーのずれの最大 {en:.2e}")
        curves["err " + name] = e
    near(curves["err なし"], 0.32, 0.005, "本文 位置の誤差（なし）")
    near(curves["err 引き戻す項"], 0.03, 0.005, "本文 位置の誤差（引き戻す）")
    near(curves["err 毎歩直す"], 2e-3, 5e-4, "本文 位置の誤差（毎歩直す）")
    _, yb = rk4(0.1, T, beta=40.0)
    mb = np.nanmax(np.abs(f_of(yb)))
    bad = (not np.all(np.isfinite(yb))) or mb > 1
    print(f"(A 失敗条件) beta h = 4: 計算が壊れたか {bad}")
    assert bad, "A 失敗条件"
    return curves, fmax, order, ms


# ---------- (B) ----------
M, B, U0, W0 = 2.0, 0.50, 1.0, 1.0


def dl(t, y):
    x, yy, p, vx, vy, w = y
    n = np.array([-np.sin(p), np.cos(p)])
    # n.v = 0 を微分: n.a = w (v.e)
    lam = M * w * (vx * np.cos(p) + vy * np.sin(p))
    return [vx, vy, w, lam * n[0] / M, lam * n[1] / M, 0.0]


def vak(mu0, t):
    # M v = P + mu (sin p, -cos p) を、方向の条件から解いた形。P = (M U0, mu0)
    Px, Py = M * U0, mu0

    def rhs(t, y):
        p, w = y[2], y[3]
        u = (Px * np.cos(p) + Py * np.sin(p)) / M
        mu = -Px * np.sin(p) + Py * np.cos(p)
        return [u * np.cos(p), u * np.sin(p), w, -mu * u / (M * B**2)]
    return solve_ivp(rhs, (0, t[-1]), [0, 0, 0, W0], t_eval=t, method="DOP853", rtol=1e-11, atol=1e-12).y


def vak_acc(t, y):
    """式(3.11)を微分した形。n 成分から mu' = -m u w。拘束も保存量も使わずに速度を積分する"""
    p, vx, vy, w, mu = y[2:]
    c, s = np.cos(p), np.sin(p)
    u = vx * c + vy * s
    dmu = -M * u * w
    return [vx, vy, w, (dmu * s + mu * w * c) / M, (-dmu * c + mu * w * s) / M, -mu * u / (M * B**2), dmu]


def vak_many(mu0, t, w0=None):
    """多くの mu0（と初めの角速度 w0）について同時に解く。返り値の形は (4, len(mu0), len(t))"""
    n, Px = len(mu0), M * U0

    def rhs(_, y):
        p, w = y[2 * n:3 * n], y[3 * n:]
        c, s = np.cos(p), np.sin(p)
        u = (Px * c + mu0 * s) / M
        return np.concatenate([u * c, u * s, w, (Px * s - mu0 * c) * u / (M * B**2)])
    y0 = np.concatenate([np.zeros(3 * n), np.full(n, W0) if w0 is None else w0])
    return solve_ivp(rhs, (0, t[-1]), y0, t_eval=t, method="DOP853", rtol=1e-10, atol=1e-11).y.reshape(4, n, len(t))


def part_b():
    T = 2 * np.pi / W0
    t = np.linspace(0, T, 1001)
    s = solve_ivp(dl, (0, T), [0, 0, 0, U0, 0, W0], t_eval=t, **OPT).y
    R = U0 / W0
    cx, cy = R * np.sin(W0 * t), R * (1 - np.cos(W0 * t))
    d = np.hypot(s[0] - cx, s[1] - cy).max()
    print(f"(B1) 円との差の最大 {d:.1e} m")
    assert d <= 1e-8, "B1"
    v = vak(0.0, t)
    p, w = v[2], v[3]
    a = solve_ivp(vak_acc, (0, T), [0, 0, 0, U0, 0, W0, 0], t_eval=t, **OPT).y
    E = 0.5 * M * (a[3] ** 2 + a[4] ** 2) + 0.5 * M * B**2 * a[5] ** 2
    c = np.abs(a[4] * np.cos(a[2]) - a[3] * np.sin(a[2])).max()
    gap = np.abs(np.array([a[0] - v[0], a[1] - v[1], a[2] - p, a[5] - w])).max()
    print(f"(B2) 拘束のずれ {c:.1e}、エネルギーのずれ {np.abs(E - E[0]).max():.1e}、2通りの解き方の差 {gap:.1e}")
    assert c <= 1e-8 and np.abs(E - E[0]).max() <= 1e-8 and gap <= 1e-8, "B2"
    end = np.hypot(v[0, -1], v[1, -1])
    print(f"     t = 2 pi での位置 ({v[0, -1]:.3f}, {v[1, -1]:.3f}) m、回った角 {p[-1] / 2 / np.pi:.3f} 周、角速度の最大 {w.max():.3f}")
    near(end, 3.8, 0.05, "本文 終わりの位置")
    near(p[-1] / 2 / np.pi, 1.54, 0.005, "本文 回った角")
    near(w.max(), 2.24, 0.005, "本文 角速度の最大")
    # mu0 = P_y のすべての値で同じ計算をする（まとめて解く）
    def scan(grid):
        q = vak_many(grid, t)
        dist = np.hypot(q[0] - cx[None, :], q[1] - cy[None, :]).max(axis=1)
        return dist, np.abs(q[2] - W0 * t[None, :]).max(axis=1)

    grid = np.linspace(-20, 20, 2001)
    dist, ang = scan(grid)
    i, j = int(np.argmin(dist)), int(np.argmin(ang))
    fine, half = grid[j:j + 1], 0.02
    for _ in range(4):  # 最小の近くで mu0 の刻みを細かくしていく
        fine = np.linspace(fine[len(fine) // 2] - half, fine[len(fine) // 2] + half, 101)
        ang2 = scan(fine)[1]
        fine, half = fine[[ang2.argmin()]], half / 25
    print(f"(B3) 円とのずれの最大が最も小さいのは mu0 = {grid[i]:.2f} kg m/s で {dist[i]:.3f} m")
    print(f"     向きのずれの最大が最も小さいのは mu0 = {fine[0]:.7f} kg m/s で {ang2.min():.3f} rad")
    assert dist[i] >= 0.5, "B3"
    near(dist[i], 1.56, 0.005, "本文 B3"), near(grid[i], 6.5, 0.05, "本文 B3 mu(0)")
    near(fine[0], 0.923, 5e-4, "解答 D1 mu(0)")
    near(scan(np.array([0.92]))[1][0], 0.66, 0.005, "解答 D1 mu(0) = 0.92")
    tb = np.linspace(0, 3, 601)  # mu(0) = 0.923 での角速度と u
    b1 = vak(0.923, tb)
    ub = U0 * np.cos(b1[2]) + 0.923 / M * np.sin(b1[2])
    near(b1[3][100], 0.44, 0.005, "解答 D1(b) 0.5秒"), near(b1[3][300], 1.0, 0.05, "解答 D1(b) 1.5秒")
    near(b1[3].max(), 2.2, 0.05, "解答 D1(b) 最大"), near(ub[100], 1.1, 0.05, "解答 D1(b) u")
    near(ang2.min(), 0.63, 0.005, "解答 D1")
    return t, (cx, cy), v, vak(grid[i], t), grid[i]


# ---------- (C) ----------
def spring(k, stretched, t):
    th0 = np.pi / 3
    r0 = 1 + (np.cos(th0) / k if stretched else 0.0)

    def rhs(t, y):
        r = np.hypot(y[0], y[1])
        S = k * (r - 1)
        return [y[2], y[3], -S * y[0] / r, -1 - S * y[1] / r]
    y = solve_ivp(rhs, (0, t[-1]), [r0 * np.sin(th0), -r0 * np.cos(th0), 0, 0], t_eval=t,
                  method="DOP853", rtol=1e-11, atol=1e-13).y
    return k * (np.hypot(y[0], y[1]) - 1)


def part_c():
    t = np.linspace(0, 3, 3001)
    ref = solve_ivp(lambda t, q: [q[1], -np.sin(q[0])], (0, 3), [np.pi / 3, 0], t_eval=t, **OPT).y
    S = np.cos(ref[0]) + ref[1] ** 2
    ks = (1e3, 1e4, 1e5)
    e1 = np.array([np.abs(spring(k, True, t) - S).max() for k in ks])
    e2 = np.array([np.abs(spring(k, False, t) - S).max() for k in ks])
    print("(C1) 伸ばして放す: 差の最大", e1, " 失敗条件（伸ばさない）:", e2)
    assert np.all(e1[:-1] / e1[1:] >= 10**0.8), "C1"
    assert np.all(e2 >= 0.4), "C 失敗条件"
    for x, y in zip(e1, (6e-3, 6e-4, 6e-5)):
        near(x / y, 1, 0.09, "本文 C1")
    assert np.all(np.abs(e2 - 0.50) < 0.005), "本文 C 幅 0.50 mg"


def part_d():
    """円運動 phi = W0 t との向きのずれの最大。撮影時間 T ごとに、(1) mu0 = 0、(2) mu0 を選ぶ、(3) mu0 と初めの角速度を選ぶ"""
    book = {1.0: (0.55, 0.06, 0.03), 1.5: (1.03, 0.18, 0.10), 2.0: (1.12, 0.34, 0.28), 6.3: (3.38, 0.63, 0.41)}
    for T, want in book.items():
        t = np.linspace(0, 2 * np.pi / W0 if T == 6.3 else T, 301)

        def dev(mu0, w0):
            return np.abs(vak_many(mu0, t, w0)[2] - W0 * t[None, :]).max(axis=1)

        got = [dev(np.zeros(1), np.full(1, W0))[0]]
        for free in (False, True):
            m1 = np.linspace(-20, 20, 4001 if not free else 401)
            w1 = np.linspace(0, 3, 31) if free else np.array([W0])
            A, Bw = (g.ravel() for g in np.meshgrid(m1, w1))
            d = dev(A, Bw)
            best = []
            if free:  # 谷が細長く、折れ目もあるので、離れた候補をいくつもとり、ネルダー・ミード法で詰める
                starts = []
                for k in np.argsort(d):
                    if all(abs(A[k] - x) > 0.35 or abs(Bw[k] - y) > 0.25 for x, y in starts):
                        starts.append((A[k], Bw[k]))
                    if len(starts) == 6:
                        break
                for x, y in starts:
                    r = minimize(lambda q: dev(q[:1], q[1:])[0], [x, y], method="Nelder-Mead",
                                 options=dict(initial_simplex=[[x, y], [x + 0.05, y], [x, y + 0.05]], xatol=1e-4, fatol=1e-6, maxiter=200))
                    best.append((r.fun, *r.x))
            else:
                for k in np.argsort(d)[:2]:  # 良い候補のまわりで刻みを細かくしていく
                    c0, h0 = A[k], m1[1] - m1[0]
                    for _ in range(4):
                        X = np.linspace(c0 - h0, c0 + h0, 21)
                        e = dev(X, np.full(21, W0))
                        c0, h0 = X[e.argmin()], h0 / 3
                    best.append((e.min(), c0, W0))
            got.append(min(best)[0])
            print(f"(D) T = {T}: mu0{'と角速度' if free else ''}を選ぶ {min(best)[0]:.4f} rad（mu0 = {min(best)[1]:.3f}, w0 = {min(best)[2]:.3f}）")
        print(f"(D) T = {T}: mu0 = 0 なら {got[0]:.3f} rad")
        for x, y in zip(got, want):
            near(x, y, 0.0051, f"解答 D1 の表 T = {T}")


def figures(curves, sled):
    plt.rcParams.update({"font.family": "Yu Gothic", "mathtext.fontset": "cm", "font.size": 10.5,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(1, 2, figsize=(7.4, 2.75))
    for h, c in ((0.1, ORANGE), (0.05, GREEN), (0.025, BLUE)):
        tt, f = curves[h]
        ax[0].semilogy(tt[1:], np.maximum(f[1:], 1e-13), color=c, lw=1.1)
        ax[0].text(101, f[-1], f"$h={h}$", color=c, va="center", fontsize=9.5)
    ax[0].set_xlabel(r"時間（$\sqrt{\ell/g}$）")
    ax[0].set_ylabel(r"条件のずれ $|f|/\ell^2$")
    ax[0].set_xlim(0, 100)
    ax[0].set_ylim(1e-10, 1e-1)
    ax[0].set_title("引き戻さない", fontsize=10.5)
    for key, c, lab in ((0.1, ORANGE, "引き戻さない"), ("stab", RED, "引き戻す")):
        tt, f = curves[key]
        ax[1].semilogy(tt[1:], np.maximum(f[1:], 1e-13), color=c, lw=1.0)
        ax[1].text(98, 2.5e-3 if key == 0.1 else 1.2e-7, lab, color=c, ha="right", fontsize=9.5)
    ax[1].set_xlabel(r"時間（$\sqrt{\ell/g}$）")
    ax[1].set_xlim(0, 100)
    ax[1].set_ylim(1e-10, 1e-1)
    ax[1].set_title("どちらも $h=0.1$", fontsize=10.5)
    fig.tight_layout()
    FIGS.mkdir(exist_ok=True)
    fig.savefig(FIGS / "ch03_drift.pdf")

    t, (cx, cy), v, best, mu0 = sled
    fig, ax = plt.subplots(1, 2, figsize=(7.4, 2.9), gridspec_kw={"width_ratios": [1.45, 1]},
                           layout="constrained")
    ax[0].plot(cx, cy, color=BLUE, lw=1.8)
    ax[0].plot(v[0], v[1], color=RED, lw=1.8)
    ax[0].plot(best[0], best[1], color=GRAY, lw=0.8)
    ax[0].plot([0], [0], "o", color="k", ms=4)
    for curve, c in ((v, RED), (best, GRAY)):
        ax[0].plot(curve[0][-1:], curve[1][-1:], "s", color=c, ms=4)
    ax[0].text(-0.75, 2.12, "ダランベール・ラグランジュ", color=BLUE, fontsize=9.5)
    ax[0].text(2.1, 0.42, r"$\mu(0)=0$", color=RED, fontsize=10)
    ax[0].text(1.1, 1.45, rf"$\mu(0)={mu0:.1f}$", color=GRAY, fontsize=10)
    ax[0].set_aspect("equal")
    ax[0].set_xlim(-1.2, 4.6)
    ax[0].set_ylim(-0.6, 2.4)
    ax[0].set_xlabel(r"$x$（$\mathrm{m}$）")
    ax[0].set_ylabel(r"$y$（$\mathrm{m}$）")
    ax[1].plot(t, np.ones_like(t), color=BLUE, lw=1.8)
    ax[1].plot(t, v[3], color=RED, lw=1.8)
    ax[1].plot(t, best[3], color=GRAY, lw=1.2, ls="--")
    ax[1].set_xlabel("時間（秒）")
    ax[1].set_ylabel(r"向きの変わる速さ $\dot\varphi$（$\mathrm{s^{-1}}$）")
    fig.savefig(FIGS / "ch03_sled.pdf")


if __name__ == "__main__":
    print("Python", platform.python_version(), "NumPy", np.__version__, "SciPy", scipy.__version__)
    a = part_a()
    b = part_b()
    part_c()
    part_d()
    figures(a[0], b)
    print("すべての基準をみたした")
