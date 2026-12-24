"""第4章の数値実験（図 figs/ch04_noether.pdf）。乱数は使わない。

使い方: python verify/sim_ch04.py   （合否の基準を外れたら AssertionError で非0終了）

目的: ケプラー問題（m = kappa = 1、U = -1/r）で、作用の対称性から出る量は一定に保たれ、運動方程式だけの
      対称性（スケール変換）から作った量は一定でないことを見る。さらに、速度ベレ法は角運動量を保ち、
      4次のルンゲ・クッタ法は保たないことを見る。どちらの方法も回転と交換する（回転の対称性をもつ）ので、違いは
      対称性の有無ではなく、回転で不変な、離散化した作用の停留条件として書けるかどうかにある。
初期値: r = (0.4, 0)、v = (0, 2)。長いほうの半径 a = 1、離心率 0.6 の楕円で、周期は 2 pi、h = -0.5、J = 0.8。

比べる理論値（導出は本文の反例「ケプラー問題の拡大」と「数値実験」）
    h, J, W = p x J - r/|r| は一定。G = 2 r.v - 3 h t は dG/dt = L（ラグランジアン）に従い、1周で 3 pi 増える。
    作用の1周分は 3 pi sqrt(a)。

合否の基準（II6 のほかは、結果を見る前に決めた）
(I) DOP853（相対・絶対許容誤差 1e-12）、3周期
    I1 h, J, W の各成分の変化が 1e-9 以下
    I2 |G(t) - G(0) - int_0^t L| が 1e-8 以下
    I3 1周での G の変化が 3 pi と 1e-8 以内で一致する
    I4 a = 4 の相似な軌道の1周の作用が、a = 1 の 2 倍と 1e-8 以内で一致する
(II) 速度ベレ法と4次のルンゲ・クッタ法。1周期を 200 等分し、100 周期
    II1 速度ベレ法の J の相対誤差の最大が 1e-11 以下（丸め誤差だけ）
    II2 ルンゲ・クッタ法の J の相対誤差の最大が、速度ベレ法の 1000 倍以上
    II3 速度ベレ法の h の誤差の、最後の10周期の最大が、最初の10周期の最大の 1.5 倍以下
    II4 ルンゲ・クッタ法の h の誤差の、最後の10周期の最大が、最初の10周期の最大の 5 倍以上
    II5 刻みを 1/200, 1/400, 1/800 周期としたとき、速度ベレ法の h の誤差（10周期の最大）の次数と 2 の差が、後の1回で 0.1 以下
    II6 （独立検証の指摘を受けて後から加えた）初期値を 0.7 ラジアン回して 10 周期解いた結果と、解いてから回した結果の差が、
        どちらの方法でも 1e-11 以下。つまり、ルンゲ・クッタ法も回転と交換するのに、J は変わる
(III) 失敗条件：定理の仮定を外す。力に -gamma v（gamma = 0.02）を加え、DOP853 で 3 周期
    III1 J(t) が J(0) exp(-gamma t) と相対 1e-9 以内で一致する（つまり J は一定でない）

(IV) 演習4.14(d)：速度ベレ法の刻みを、出発点の r だけで dt = c r^(3/2) と決める（1周で平均200歩）。100 周期
    予想：J は丸め誤差の範囲で保存する。h の誤差は一方へ積もる。
    IV1 J の相対誤差の最大が 1e-11 以下
    IV2 h の誤差の、最後の10周期の最大が、最初の10周期の最大の 2 倍以上
    結果：IV1 は合格、IV2 は不合格（1.7 倍）。基準は変えずに残す。
    結果を見た後に加えた計算（合否の基準ではない）：1周ごとの h の平均の、周回数に対する傾き。1周の歩数 200 と 400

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
from scipy.integrate import solve_ivp

FIGS = pathlib.Path(__file__).resolve().parent.parent / "figs"
BLUE, ORANGE, GREEN, RED, GRAY = "#1F4E79", "#B35C00", "#2E6B30", "#A12A2A", "#555555"
OPT = dict(method="DOP853", rtol=1e-12, atol=1e-12)
PERIOD = 2 * math.pi


def near(a, b, tol, what):
    assert abs(a - b) <= tol, f"{what}: {a} != {b} (許容 {tol})"


def rhs(gamma=0.0):
    def f(t, y):
        x, z, u, w = y[:4]
        r3 = (x * x + z * z) ** 1.5
        lag = 0.5 * (u * u + w * w) + 1 / math.sqrt(x * x + z * z)
        return [u, w, -x / r3 - gamma * u, -z / r3 - gamma * w, lag]
    return f


def conserved(y):
    x, z, u, w = y[:4]
    r = np.hypot(x, z)
    h = 0.5 * (u**2 + w**2) - 1 / r
    J = x * w - z * u
    return h, J, w * J - x / r, -u * J - z / r


def part1():
    t = np.linspace(0, 3 * PERIOD, 3001)
    y = solve_ivp(rhs(), (0, t[-1]), [0.4, 0, 0, 2, 0], t_eval=t, **OPT).y
    q = conserved(y)
    drift = [np.abs(v - v[0]).max() for v in q]
    print("(I) h, J, Wx, Wy の変化", " ".join(f"{d:.1e}" for d in drift))
    assert max(drift) <= 1e-9, "I1"
    assert max(drift) <= 3e-11, "本文：3e-11 以下"
    G = 2 * (y[0] * y[2] + y[1] * y[3]) - 3 * q[0][0] * t
    gap = np.abs(G - G[0] - y[4]).max()
    print(f"    G と作用の差の最大 {gap:.1e}")
    assert gap <= 1e-8, "I2"
    assert gap <= 1e-10, "本文：1e-10 以下"
    one = G[1000] - G[0]
    print(f"    1周での G の変化 {one:.10f}（3 pi = {3 * math.pi:.10f}）")
    near(one, 3 * math.pi, 1e-8, "I3")
    # 相似な軌道：長さ 4 倍、時間 8 倍、速度 1/2 倍
    big = solve_ivp(rhs(), (0, 8 * PERIOD), [1.6, 0, 0, 1, 0], **OPT).y
    near(np.hypot(big[0, -1] - 1.6, big[1, -1]), 0, 1e-8, "4倍の軌道が8倍の時間で閉じる")
    print(f"    作用の1周分の比 {big[4, -1] / y[4, 1000]:.10f}")
    near(big[4, -1], 2 * y[4, 1000], 1e-8, "I4")
    return t / PERIOD, q, G


def acc(x, z):
    r3 = (x * x + z * z) ** 1.5
    return -x / r3, -z / r3


def integrate(method, per, periods, start=(0.4, 0.0, 0.0, 2.0), final=False):
    """1周期を per 等分して periods 周期分解き、各時刻の h と J の相対誤差を返す（final=True なら終わりの位置と速度）"""
    n, dt = per * periods, PERIOD / per
    x, z, u, w = start
    out = np.empty((n + 1, 2))
    out[0] = 0.5 * (u * u + w * w) - 1 / math.hypot(x, z), x * w - z * u
    ax, az = acc(x, z)
    for i in range(1, n + 1):
        if method == "verlet":
            u += dt / 2 * ax; w += dt / 2 * az
            x += dt * u; z += dt * w
            ax, az = acc(x, z)
            u += dt / 2 * ax; w += dt / 2 * az
        else:
            a1, b1 = acc(x, z)
            u2, w2 = u + dt / 2 * a1, w + dt / 2 * b1
            a2, b2 = acc(x + dt / 2 * u, z + dt / 2 * w)
            u3, w3 = u + dt / 2 * a2, w + dt / 2 * b2
            a3, b3 = acc(x + dt / 2 * u2, z + dt / 2 * w2)
            u4, w4 = u + dt * a3, w + dt * b3
            a4, b4 = acc(x + dt * u3, z + dt * w3)
            x += dt / 6 * (u + 2 * u2 + 2 * u3 + u4); z += dt / 6 * (w + 2 * w2 + 2 * w3 + w4)
            u += dt / 6 * (a1 + 2 * a2 + 2 * a3 + a4); w += dt / 6 * (b1 + 2 * b2 + 2 * b3 + b4)
        out[i] = 0.5 * (u * u + w * w) - 1 / math.hypot(x, z), x * w - z * u
    if final:
        return np.array([x, z, u, w])
    return np.arange(n + 1) / per, np.abs(out / out[0] - 1)


def part2():
    per, periods = 200, 100
    tv, ev = integrate("verlet", per, periods)
    tr, er = integrate("rk4", per, periods)
    k = 10 * per
    first = lambda e: e[: k + 1, 0].max()
    last = lambda e: e[-k:, 0].max()
    print(f"(II) J の相対誤差の最大  ベレ {ev[:, 1].max():.1e}  RK4 {er[:, 1].max():.1e}")
    print(f"     h の相対誤差（最初, 最後の10周期）  ベレ {first(ev):.2e}, {last(ev):.2e}  RK4 {first(er):.2e}, {last(er):.2e}")
    assert ev[:, 1].max() <= 1e-11, "II1"
    assert er[:, 1].max() >= 1000 * ev[:, 1].max(), "II2"
    assert last(ev) <= 1.5 * first(ev), "II3"
    assert last(er) >= 5 * first(er), "II4"
    near(er[:, 1].max(), 7.4e-5, 5e-7, "本文：ルンゲ・クッタ法の J の誤差")
    near(last(ev), 0.007, 5e-4, "本文：ベレ法の h の幅 0.7 %")
    near(last(er) / first(er), 10, 0.5, "本文：ルンゲ・クッタ法の h の誤差が約10倍")
    e = np.array([integrate("verlet", p, 10)[1][:, 0].max() for p in (200, 400, 800)])
    order = np.log2(e[:-1] / e[1:])
    print("     ベレ法の h の誤差の次数", np.round(order, 3))
    assert abs(order[-1] - 2) <= 0.1, "II5"
    c, s = math.cos(0.7), math.sin(0.7)
    turn = lambda y: np.array([c * y[0] - s * y[1], s * y[0] + c * y[1], c * y[2] - s * y[3], s * y[2] + c * y[3]])
    start = np.array([0.4, 0.0, 0.0, 2.0])
    for name in ("verlet", "rk4"):
        end = integrate(name, per, 10, start, final=True)
        gap = np.abs(integrate(name, per, 10, turn(start), final=True) - turn(end)).max()
        dJ = (end[0] * end[3] - end[1] * end[2]) / 0.8 - 1
        print(f"     {name}：回してから10周解いた結果と、解いてから回した結果の差 {gap:.1e}、J の相対変化 {dJ:.1e}")
        assert gap <= 1e-11, "II6"
        if name == "rk4":
            near(dJ, -7.4e-6, 5e-8, "本文：10周での J の相対変化")
    return tv, ev, tr, er


def part3():
    g = 0.02
    t = np.linspace(0, 3 * PERIOD, 301)
    y = solve_ivp(rhs(g), (0, t[-1]), [0.4, 0, 0, 2, 0], t_eval=t, **OPT).y
    J = conserved(y)[1]
    err = np.abs(J / (J[0] * np.exp(-g * t)) - 1).max()
    print(f"(III) 抵抗があるとき  J の終わりの値 / 初めの値 = {J[-1] / J[0]:.4f}、指数関数との相対差 {err:.1e}")
    assert err <= 1e-9, "III1"
    near(J[-1] / J[0], 0.69, 0.005, "本文：J が 0.69 倍")


def part4(per=200):
    t = np.linspace(0, PERIOD, 200001)
    r = np.hypot(*solve_ivp(rhs(), (0, PERIOD), [0.4, 0, 0, 2, 0], t_eval=t, **OPT).y[:2])
    f = r ** -1.5
    c = float((f[1:] + f[:-1]).sum() / 2 * (t[1] - t[0])) / per
    x, z, u, w, s = 0.4, 0.0, 0.0, 2.0, 0.0
    rec = [(0.0, 0.5 * (u * u + w * w) - 1 / math.hypot(x, z), x * w - z * u)]
    while s < 100 * PERIOD:
        dt = c * math.hypot(x, z) ** 1.5
        ax, az = acc(x, z)
        u += dt / 2 * ax; w += dt / 2 * az
        x += dt * u; z += dt * w
        ax, az = acc(x, z)
        u += dt / 2 * ax; w += dt / 2 * az
        s += dt
        rec.append((s, 0.5 * (u * u + w * w) - 1 / math.hypot(x, z), x * w - z * u))
    rec = np.array(rec)
    eh, ej = np.abs(rec[:, 1] / rec[0, 1] - 1), np.abs(rec[:, 2] / rec[0, 2] - 1)
    first, last = eh[rec[:, 0] <= 10 * PERIOD].max(), eh[rec[:, 0] >= 90 * PERIOD].max()
    k = (rec[:, 0] // PERIOD).astype(int)
    slope = np.polyfit(range(100), [rec[k == i, 1].mean() for i in range(100)], 1)[0]
    amp = np.ptp(rec[k == 0, 1])
    print(f"(IV) 1周 {per} 歩、歩数 {len(rec) - 1}、J の相対誤差の最大 {ej.max():.1e}、h の相対誤差 最初 {first:.2e} 最後 {last:.2e}")
    print(f"     事後の計算：1周の中での h の幅 {amp:.1e}、1周ごとの h の平均の傾き {slope:.1e}")
    assert ej.max() <= 1e-11, "IV1"
    if per == 200:
        print(f"     IV2 は{'合格' if last >= 2 * first else '不合格'}（{last / first:.2f} 倍、基準 2 倍以上）")
        near(last / first, 1.7, 0.05, "解答：1.7 倍")
        near(amp, 4.2e-4, 5e-6, "解答：h の幅")
        near(slope, -7.2e-6, 5e-8, "解答：h の傾き")
        d = rec[:, 1] - rec[0, 1]
        up, down = d[rec[:, 0] <= 10 * PERIOD], d[rec[:, 0] >= 90 * PERIOD]
        shift = rec[k == 99, 1].mean() - rec[k == 0, 1].mean()
        print(f"     事後の計算：h - h(0) の範囲 最初の10周 [{up.min():.2e}, {up.max():.2e}]、最後の10周 [{down.min():.2e}, {down.max():.2e}]、平均のずれ {shift:.2e}")
        near(up.max(), 4.2e-4, 1e-5, "解答：1周の中の上への振れ")
        near(shift, -7e-4, 3e-5, "解答：100周で積もった分")
        assert -up.min() < up.max() and -down.min() > abs(down.max()), "解答：最初は上、最後は下で最大になる"
    return slope


def figure(one, two):
    t, q, G = one
    tv, ev, tr, er = two
    plt.rcParams.update({"font.family": "Yu Gothic", "mathtext.fontset": "cm", "font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False})
    fig, ax = plt.subplots(1, 2, figsize=(7.4, 2.75))
    ax[0].plot(t, G, color=RED, lw=1.8)
    ax[0].plot(t, q[1], color=BLUE, lw=1.6)
    ax[0].plot(t, q[2], color=GREEN, lw=1.6, ls="--")
    ax[0].plot(t, q[0], color=ORANGE, lw=1.6)
    ax[0].set(xlabel="時刻（周期）", xlim=(0, 3), xticks=[0, 1, 2, 3], ylabel="値")
    ax[0].text(1.25, 19.5, r"$G=2m\boldsymbol{r}\cdot\dot{\boldsymbol{r}}-3ht$", color=RED, ha="center")
    ax[0].text(3.05, 2.2, r"$J_z$", color=BLUE, clip_on=False)
    ax[0].text(3.05, 0.1, r"$W_x$", color=GREEN, clip_on=False)
    ax[0].text(3.05, -2.0, r"$h$", color=ORANGE, clip_on=False)
    for a, b, c, name, y in ((tr, er, RED, "ルンゲ・クッタ法", 0), (tv, ev, BLUE, "速度ベレ法", 0)):
        ax[1].semilogy(a[1:], np.maximum(np.maximum.accumulate(b[1:, 1]), 1e-17), color=c, lw=1.8)
    ax[1].set(xlabel="時刻（周期）", ylabel=r"$J_z$の相対誤差（それまでの最大）", xlim=(0, 100), ylim=(1e-17, 1))
    ax[1].text(98, er[:, 1].max() * 4, "4次のルンゲ・クッタ法", color=RED, ha="right")
    ax[1].text(98, ev[:, 1].max() * 6, "速度ベレ法", color=BLUE, ha="right")
    fig.tight_layout(w_pad=2.5)
    FIGS.mkdir(exist_ok=True)
    fig.savefig(FIGS / "ch04_noether.pdf")


if __name__ == "__main__":
    print("Python", platform.python_version(), "NumPy", np.__version__, "SciPy", scipy.__version__)
    a, b = part1(), part2()
    part3()
    near(part4(200) / part4(400), 8, 0.5, "解答：刻みを半分にすると傾きは約8分の1")
    figure(a, b)
    print("IV2 を除くすべての基準をみたした（IV2 の不合格は演習の解答に記載）")
