"""第2章の数値実験（図 figs/ch02_double.pdf）と、演習 D1 の解答の例。乱数は使わない。

使い方: python verify/sim_ch02.py   （合否の基準を外れたら AssertionError で非0終了）

目的: 二重振り子のラグランジュ方程式を、棒の力を未知数に残したニュートンの方程式と比べ、
      小さい振動の近似がどこまで使えるかと、初期値の差の広がり方を調べる。
単位は (I)〜(III) では m = l = g = 1（2つのおもりも2本の棒も等しい。時間は sqrt(l/g)）。
積分は DOP853（刻みは自動、相対許容誤差 1e-12、絶対許容誤差 1e-13）。

合否の基準（すべて結果を見る前に決めた）
(I) theta = (100度, -20度) から静かに放し、t <= 10 で比べる
    I1 2つの方法のおもりの位置の差の最大が 1e-6 以下
    I2 力学的エネルギーの変化が 1e-9 以下
(II) theta = (A, 0) から静かに放し、t <= 20 で、小さい振動の解との差の最大を A で割る（A = 0.2, 0.1, 0.05, 0.025）
    II1 A を半分にしたときの次数と 2 の差が、後の2回で 0.1 以下
    失敗条件: A が大きいと近似は使えない。A = 0.8 では、この比が 0.5 を超えるはずである
(III) theta1 だけ 1e-6 違う2つの初期値の差（2つの角の差の大きさ）を t <= 60 で追う
    III1 (120度, 120度) から放すと、差は t = 60 までに 0.1 を超える
    III2 (10度, 10度) から放すと、差は t = 60 まで 1e-4 以下にとどまる
    失敗条件: III1 の軌道は、積分の誤差も同じように広がるので、長い時間の位置は信用できない
(IV) フーコー振り子（l = 67 m, g = 9.8 m/s^2, 北緯 48.85 度）。糸の長さの条件と地球の自転を入れた3次元の方程式を
    1時間積分し、振れる向きの変わる速さを -Omega sin(緯度) と比べる
    IV1 振れ幅 3.0 m で静かに放したとき、相対差が 0.5% 以下
(V) 演習 D1。自転なしの球面振り子の細長い楕円（半径 a, b）の向きの変わる速さを (3/8)(ab/l^2) omega と比べる
    V1 a = 0.10 l, v = 0.02 omega l で、比と 1 の差が 0.02 以下
    b は、軌道から測った短いほうの半径を使う（横向きの初速から出る v/omega は少し大きい）。この測り方は、
    初めの計算の後で、v/omega から改めた。どちらでも基準をみたす
    許容誤差を100倍ゆるめたときの変化と、v = 0 のときの向きの変化も調べる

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

FIGS = pathlib.Path(__file__).resolve().parent.parent / "figs"
BLUE, ORANGE, GREEN, RED, GRAY = "#1F4E79", "#B35C00", "#2E6B30", "#A12A2A", "#555555"
OPT = dict(method="DOP853", rtol=1e-12, atol=1e-13)


def near(a, b, tol, what):
    assert abs(a - b) <= tol, f"{what}: {a} != {b} (許容 {tol})"


def lagrange(t, y):
    """本文の二重振り子の方程式（m1 = m2 = l1 = l2 = g = 1）。y = (th1, th2, w1, w2)"""
    a, b, u, v = y
    c, s = np.cos(a - b), np.sin(a - b)
    M = np.array([[2.0, c], [c, 1.0]])
    r = np.array([-s * v**2 - 2 * np.sin(a), s * u**2 - np.sin(b)])
    du, dv = np.linalg.solve(M, r)
    return [u, v, du, dv]


def energy(y):
    a, b, u, v = y
    return u**2 + v**2 / 2 + u * v * np.cos(a - b) - 2 * np.cos(a) - np.cos(b)


def newton(t, y):
    """直交座標と、棒の力 S1, S2（引く向きを正）を未知数にしたニュートンの方程式"""
    r1, r2, v1, v2 = y[:2], y[2:4], y[4:6], y[6:8]
    d, w = r2 - r1, v2 - v1
    g = np.array([0.0, -1.0])
    # a1 = g - S1 r1 + S2 d, a2 = g - S2 d。条件 r1.a1 = -|v1|^2, d.(a2-a1) = -|w|^2
    A = np.array([[-(r1 @ r1), r1 @ d], [r1 @ d, -2 * (d @ d)]])
    S1, S2 = np.linalg.solve(A, [-(v1 @ v1) - r1 @ g, -(w @ w)])
    return np.concatenate([v1, v2, g - S1 * r1 + S2 * d, g - S2 * d])


def pos(th):
    r1 = np.array([np.sin(th[0]), -np.cos(th[0])])
    return np.concatenate([r1, r1 + [np.sin(th[1]), -np.cos(th[1])]])


def part1():
    th0 = np.deg2rad([100.0, -20.0])
    t = np.linspace(0, 10, 2001)
    L = solve_ivp(lagrange, (0, 10), [*th0, 0, 0], t_eval=t, **OPT).y
    N = solve_ivp(newton, (0, 10), [*pos(th0), 0, 0, 0, 0], t_eval=t, **OPT).y
    diff = np.abs(np.array([pos(L[:2, j]) for j in range(len(t))]).T - N[:4]).max()
    E = energy(L)
    drift = np.abs(E - E[0]).max()
    print(f"(I) 位置の差の最大 {diff:.1e}、エネルギーの変化 {drift:.1e}")
    assert diff <= 1e-6, "I1"
    assert drift <= 1e-9, "I2"
    near(diff, 2e-11, 0.6e-11, "本文 (I)")


def linear(A, t):
    # 形 (1, sqrt2), (1, -sqrt2)、角振動数 sqrt(2 -+ sqrt2)。theta(0) = (A, 0)
    w1, w2 = np.sqrt(2 - np.sqrt(2)), np.sqrt(2 + np.sqrt(2))
    c1, c2 = A / 2 * np.cos(w1 * t), A / 2 * np.cos(w2 * t)
    return np.array([c1 + c2, np.sqrt(2) * (c1 - c2)])


def part2():
    t = np.linspace(0, 20, 4001)
    As = np.array([0.8, 0.4, 0.2, 0.1, 0.05, 0.025])
    err = []
    for A in As:
        y = solve_ivp(lagrange, (0, 20), [A, 0, 0, 0], t_eval=t, **OPT).y
        err.append(np.abs(y[:2] - linear(A, t)).max() / A)
    err = np.array(err)
    order = np.log2(err[:-1] / err[1:])
    for A, e in zip(As, err):
        print(f"(II) A = {A:5.3f}  差の最大/A = {e:.4e}")
    print("     次数", np.round(order, 3))
    assert np.all(np.abs(order[-2:] - 2) <= 0.1), "II1"
    assert err[0] > 0.5, "II 失敗条件"
    near(err[0], 1.40, 0.005, "本文 (II) A = 0.80")
    near(err[3], 0.11, 0.005, "本文 (II) A = 0.10")
    near(order[-2], 1.99, 0.005, "本文 (II) 次数")
    near(order[-1], 2.00, 0.005, "本文 (II) 次数")
    return As, err


def part3():
    t = np.linspace(0, 60, 3001)
    out = {}
    for deg in (120.0, 10.0):
        th = np.deg2rad(deg)
        y = [solve_ivp(lagrange, (0, 60), [th + e, th, 0, 0], t_eval=t, **OPT).y for e in (0, 1e-6)]
        out[deg] = np.hypot(*(y[0][:2] - y[1][:2]))
    big, small = out[120.0], out[10.0]
    print(f"(III) 120度: 差が 0.1 を超える時刻 {t[np.argmax(big > 0.1)]:.1f}、10度: 差の最大 {small.max():.1e}")
    assert big.max() > 0.1, "III1"
    assert small.max() <= 1e-4, "III2"
    near(t[np.argmax(big > 0.1)], 32, 0.5, "本文 (III) 時刻")
    assert 1e-6 <= small.max() < 1e-5, "本文 (III) 10度"
    return t, out


def pendulum3(l, g, Om):
    """x は支点の真下のつり合いの点から測る（z は鉛直上向き、y は北）。a = g + コリオリ力 + 糸の力"""
    P = np.array([0, 0, l])

    def f(t, y):
        r, v = y[:3] - P, y[3:]
        a0 = np.array([0, 0, -g]) - 2 * np.cross(Om, v)
        lam = -(v @ v + r @ a0) / l**2
        return np.concatenate([v, a0 + lam * r])
    return f


def turning_rate(l, g, Om, a, vy, T, tol=1e-11):
    """水平面内の道の長いほうの軸の向きを、区切った時間ごとの2次モーメントの主軸から求め、直線を当てはめる"""
    w = np.sqrt(g / l)
    z0 = l - np.sqrt(l**2 - a**2)
    per = 2 * np.pi / w * (1 + (a / l) ** 2 / 16)
    n = int(T / per)
    m = 64
    t = np.arange(n * m) * per / m
    y = solve_ivp(pendulum3(l, g, Om), (0, t[-1]), [a, 0, z0, 0, vy, 0], t_eval=t,
                  method="DOP853", rtol=tol, atol=tol / 10).y
    x, yy = y[0].reshape(n, m), y[1].reshape(n, m)
    ang = np.unwrap(np.arctan2(2 * (x * yy).mean(1), (x**2 - yy**2).mean(1))) / 2
    return np.polyfit((np.arange(n) + 0.5) * per, ang, 1)[0]


def part4():
    lat = np.deg2rad(48.85)
    Om0 = 2 * np.pi / 86164
    Om = Om0 * np.array([0, np.cos(lat), np.sin(lat)])
    rate = turning_rate(67.0, 9.8, Om, 3.0, 0.0, 3600.0)
    th = -Om0 * np.sin(lat)
    print(f"(IV) 向きの変わる速さ {np.rad2deg(rate)*3600:.3f} 度/時、理論 {np.rad2deg(th)*3600:.3f} 度/時、相対差 {rate/th-1:.1e}")
    assert abs(rate / th - 1) <= 5e-3, "IV1"
    near(np.rad2deg(rate) * 3600, -11.317, 0.0006, "本文 (IV) 速さ")
    near(1 - rate / th, 0.0008, 0.00006, "本文 (IV) 相対差")


def short_axis(a, v):
    """自転なし（l = g = 1）の1周の間の、支点の真下からの水平距離の最小値。糸の長さとエネルギーの変化も返す"""
    z0 = 1 - np.sqrt(1 - a**2)
    sol = solve_ivp(pendulum3(1.0, 1.0, np.zeros(3)), (0, 400), [a, 0, z0, 0, v, 0], dense_output=True,
                    method="DOP853", rtol=1e-11, atol=1e-12)
    y, one = sol.y, sol.sol(np.linspace(0, 2 * np.pi, 40001))
    L = np.linalg.norm(y[:3] - np.array([[0.0], [0.0], [1.0]]), axis=0)
    E = (y[3:] ** 2).sum(0) / 2 + y[2]
    return np.hypot(one[0], one[1]).min(), max(np.ptp(L), np.ptp(E))


def part5():
    printed = {(0.10, 0.01): 1.002, (0.10, 0.02): 1.002, (0.10, 0.05): 1.003, (0.20, 0.02): 1.009, (0.40, 0.02): 1.038}
    zero = np.zeros(3)
    for (a, v), val in printed.items():
        rate = turning_rate(1.0, 1.0, zero, a, v, 400.0)
        loose = turning_rate(1.0, 1.0, zero, a, v, 400.0, tol=1e-9)
        b, drift = short_axis(a, v)
        ratio = rate / (3 / 8 * a * b)
        print(f"(V) a={a:.2f} v={v:.2f} b={b:.5f}  速さ {rate:.4e}  (3/8)ab との比 {ratio:.4f}"
              f"  許容誤差を変えた差 {abs(loose / rate - 1):.1e}  長さとエネルギーの変化 {drift:.1e}")
        if (a, v) == (0.10, 0.02):
            assert abs(ratio - 1) <= 0.02, "V1"
        near(ratio, val, 0.0006, "解答 D1 の比")
        assert abs(loose / rate - 1) <= 3e-8 and drift <= 1e-11 and 0 <= 1 - b / v <= 0.022, "解答 D1 (d)"
    assert abs(turning_rate(1.0, 1.0, zero, 0.10, 0.0, 400.0)) <= 1e-12, "v = 0"
    # 本文のフーコー振り子（a = 3.0 m）で、向きの変化が自転の1%になる b
    lz, w = 2 * np.pi / 86164 * np.sin(np.deg2rad(48.85)), np.sqrt(9.8 / 67)
    print(f"(V) 自転の1%になる b = {0.01 * lz * 8 * 67**2 / (3 * 3.0 * w) * 1e3:.2f} mm")
    lz, w = 2 * np.pi / 86164 * np.sin(np.deg2rad(48.85)), np.sqrt(9.8 / 2)
    print(f"(V) l = 2 m, a = 0.2 m では b = {0.01 * lz * 8 * 2**2 / (3 * 0.2 * w) * 1e3:.4f} mm")


def figure(As, err, t, out):
    plt.rcParams.update({"font.family": "Yu Gothic", "mathtext.fontset": "cm", "font.size": 10.5,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(1, 2, figsize=(7.4, 2.75))
    ax[0].loglog(As, err, "o", color=BLUE, label="計算")
    ax[0].loglog(As, err[-1] * (As / As[-1]) ** 2, "--", color=GRAY, lw=1.2, label="傾き2の直線")
    ax[0].set_xlabel("初めの角 $A$（ラジアン）")
    ax[0].set_ylabel("差の最大 / $A$")
    ax[0].legend(frameon=False, loc="upper left")
    ax[1].semilogy(t, out[120.0], color=ORANGE, lw=1.3)
    ax[1].semilogy(t, out[10.0], color=BLUE, lw=1.3)
    ax[1].text(26, 3e-1, r"$120^\circ$から", color=ORANGE, ha="right")
    ax[1].text(59, 4e-8, r"$10^\circ$から", color=BLUE, ha="right")
    ax[1].set_ylim(1e-8, 1e2)
    ax[1].set_xlabel(r"時間（$\sqrt{\ell/g}$）")
    ax[1].set_ylabel("2つの運動の差")
    fig.tight_layout()
    FIGS.mkdir(exist_ok=True)
    fig.savefig(FIGS / "ch02_double.pdf")


if __name__ == "__main__":
    print("Python", platform.python_version(), "NumPy", np.__version__, "SciPy", scipy.__version__)
    part1()
    As, err = part2()
    t, out = part3()
    part4()
    part5()
    figure(As, err, t, out)
    print("すべての基準をみたした")
