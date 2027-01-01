"""第6章の数値実験F3：一様な磁場の中の荷電粒子を、ボリス法と4次ルンゲ・クッタ法で積分する。

乱数は使わない（決定論的な計算）。単位は q = m = B = 1（ω_c = 1）、垂直な速さ1、初期値は
v(0) = (1, 0)、r(0) = (0, 0)。厳密な解は v = (cos t, -sin t)、r = (sin t, cos t - 1)。

理論値と合格の基準（実行の前に定めた）:
  1. 速さ |v(T)|：ボリス法は 1、RK4 は |R|^N（|R|^2 = 1 - θ^6/72 + θ^8/576、θ = h）。相対差 1e-9 以内。
  2. 位置の誤差（T = 20、h = 0.2, 0.1, 0.05, 0.025）の収束の次数：ボリス法 2、RK4 4。差 0.2 以内。
  3. ボリス法の位置は半径 sqrt(1 + (h/2)^2) の円の上、1段の速度の回転角は 2 arctan(h/2)。差 1e-9 以内。
  4. 一様な E ⊥ B で、ボリス法は v = E×B/B^2 を厳密に保つ。差 1e-12 以内。
失敗の条件（理論が予告する）: h = 3 (> 2√2) では RK4 の速さが T = 200 までに 1e9 を超える。
  ボリス法は速さ1を保つが、1段の角は 2 arctan 1.5 で、真の角 3 と違う。
どれか1つでも外れたら非0で終わる。
"""
import math
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

FIGS = pathlib.Path(__file__).resolve().parent.parent / "figs"
B = np.array([0.0, 0.0, 1.0])


def exact(t):
    return (np.array([math.sin(t), math.cos(t) - 1.0, 0.0]),
            np.array([math.cos(t), -math.sin(t), 0.0]))


def boris(h, n, v0, x0=(0.0, 0.0, 0.0), E=(0.0, 0.0, 0.0)):
    E = np.array(E)
    beta = 0.5 * h * B
    s = 2 * beta / (1 + beta @ beta)
    xs = np.empty((n + 1, 3))
    vs = np.empty((n + 1, 3))
    xs[0], vs[0] = x0, v0
    x, v = xs[0].copy(), vs[0].copy()
    for i in range(1, n + 1):
        vm = v + 0.5 * h * E
        vp = vm + np.cross(vm + np.cross(vm, beta), s)
        v = vp + 0.5 * h * E
        x = x + h * v
        xs[i], vs[i] = x, v
    return xs, vs


def rk4(h, n):
    def f(y):
        return np.concatenate([y[3:], np.cross(y[3:], B)])
    ys = np.empty((n + 1, 6))
    y = np.array([0.0, 0, 0, 1.0, 0, 0])
    ys[0] = y
    for i in range(1, n + 1):
        k1 = f(y)
        k2 = f(y + 0.5 * h * k1)
        k3 = f(y + 0.5 * h * k2)
        k4 = f(y + h * k3)
        y = y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        ys[i] = y
    return ys[:, :3], ys[:, 3:]


def run(method, h, T):
    n = int(round(T / h))
    if method == "boris":
        # 速度は半整数の時刻。出発は厳密な v(-h/2)
        xs, vs = boris(h, n, exact(-h / 2)[1])
    else:
        xs, vs = rk4(h, n)
    return n, xs, vs


failed = []


def check(name, ok):
    print(("ok   " if ok else "NG   ") + name)
    if not ok:
        failed.append(name)


print("numpy", np.__version__)
# 1. 速さと T = 200 の位置の誤差
for h in (0.5, 1.5):
    for m in ("boris", "rk4"):
        n, xs, vs = run(m, h, 200.0)
        speed = np.linalg.norm(vs[-1])
        theory = 1.0 if m == "boris" else (1 - h**6 / 72 + h**8 / 576) ** (n / 2)
        err = np.linalg.norm(xs[-1] - exact(n * h)[0])
        if m == "boris":
            phase = 2 * math.atan(h / 2) - h
        else:
            z = -1j * h
            R = 1 + z + z**2 / 2 + z**3 / 6 + z**4 / 24
            phase = -np.angle(R) - h
        print(f"{m:5s} h={h} N={n} |v|={speed:.4f} pos_err={err:.3g} phase/step={phase:.3g}")
        check(f"speed {m} h={h}", abs(speed / theory - 1) < 1e-9)

# 2. 収束の次数
hs = [0.2, 0.1, 0.05, 0.025]
errs = {}
for m, order in (("boris", 2), ("rk4", 4)):
    e = []
    for h in hs:
        n, xs, vs = run(m, h, 20.0)
        e.append(np.linalg.norm(xs[-1] - exact(n * h)[0]))
    errs[m] = e
    p = np.polyfit(np.log(hs), np.log(e), 1)[0]
    print(f"{m} order = {p:.3f}")
    check(f"order {m}", abs(p - order) < 0.2)

# 3. 半径と角
for h in (0.5, 1.5, 3.0):
    n, xs, vs = run("boris", h, 60.0)
    p0, p1, p2 = xs[0, :2], xs[1, :2], xs[2, :2]
    A = 2 * np.array([p1 - p0, p2 - p0])
    c = np.linalg.solve(A, [p1 @ p1 - p0 @ p0, p2 @ p2 - p0 @ p0])
    rad = np.linalg.norm(xs[:, :2] - c, axis=1)
    check(f"radius h={h}", np.max(np.abs(rad - math.sqrt(1 + h * h / 4))) < 1e-9)
    ang = math.acos(np.clip(vs[0] @ vs[1], -1, 1))
    check(f"angle h={h}", abs(ang - 2 * math.atan(h / 2)) < 1e-9)

# 4. E×B
E = (0.0, 0.3, 0.0)
u = np.cross(E, B)
xs, vs = boris(1.5, 100, u, E=E)
check("drift preserved", np.max(np.abs(vs - u)) < 1e-12)

# 失敗の条件
n, xs, vs = run("rk4", 3.0, 200.0)
sp = np.linalg.norm(vs[-1])
print(f"rk4 h=3 |v|={sp:.3g}")
check("rk4 blows up at h=3", sp > 1e9)
n, xs, vs = run("boris", 3.0, 200.0)
check("boris keeps speed at h=3", abs(np.linalg.norm(vs[-1]) - 1) < 1e-9)

# 図
with matplotlib.rc_context({"font.family": "Yu Gothic", "pdf.fonttype": 42,
                            "axes.unicode_minus": False, "font.size": 9}):
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.6, 2.6))
    for h, ls in ((0.5, "-"), (1.5, "--")):
        for m, col, lab in (("boris", "#1F4E79", "ボリス"), ("rk4", "#A12A2A", "RK4")):
            n, xs, vs = run(m, h, 200.0)
            a.plot(np.arange(n + 1) * h, np.linalg.norm(vs, axis=1), ls, color=col,
                   label=f"{lab} h={h}")
    a.set_xlabel("時間 t")
    a.set_ylabel("速さ |v|")
    a.set_ylim(-0.05, 1.15)
    a.legend(frameon=False, fontsize=7, loc="center right")
    for m, col, lab, order in (("boris", "#1F4E79", "ボリス", 2), ("rk4", "#A12A2A", "RK4", 4)):
        b.loglog(hs, errs[m], "o-", color=col, label=lab)
        # 目安の傾き線はデータと重ならないように3倍上にずらす
        b.loglog(hs, [3 * errs[m][0] * (h / hs[0]) ** order for h in hs], ":", color=col,
                 label=f"傾き {order}")
    b.set_xticks(hs, [str(h) for h in hs])
    b.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    b.set_xlabel("刻み h")
    b.set_ylabel("t = 20 の位置の誤差")
    b.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(FIGS / "ch06_num.pdf")

if failed:
    sys.exit(f"failed: {failed}")
print("all criteria passed")
