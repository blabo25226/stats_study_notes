"""第5章の数値実験と図（乱数は使わないので、種はない。決定論的な計算）。

合格の基準と失敗の条件（実行の前に書き、結果を見た後で変えない）
----------------------------------------------------------------------
格子はすべて周期（輪）。Delta x = L/J。ノルムは離散 L2 ノルム ||U||^2 = Delta x * sum U_j^2。
実験(i-a) 1つの波 U_j=cos(theta j)（J=64、200歩）の増幅。theta は格子の波数 2 pi k/J のうち |G| が最大の
  もの。測った ||U^200||/||U^0|| と |G(theta)|^200 の相対差が 1e-8 以下。
  対象：拡散FTCS r=0.49, 0.51、風上 c=0.99, 1.01、ラックス・ウェンドロフ c=0.99, 1.01、
  移流の中心差分FTCS c=0.5、クランク・ニコルソン r=10。
実験(i-b) 丸め誤差から育つ場合。
  (b1) 拡散FTCS r=0.55、J=50、初期値 sin(2 pi j/J)。theta=pi の倍率は |1-4r|=1.2。
       最大値が10を超える最初の歩数の見積もりは ln(10/1e-16)/ln 1.2 = 215。合格は [170, 270]。
       同じ初期値で r=0.49 を2000歩進めると、最大値は初めの最大値以下（+1e-12）のまま。
  (b2) 移流の中心差分FTCS c=0.5、J=64、初期値 sin(2 pi j/J)。最大の倍率は sqrt(1.25)。
       見積もり ln(1e17)/ln sqrt(1.25) = 351。合格は [260, 450]。
実験(ii) 滑らかな解の収束次数。最後の2つの格子（J=160と320）から測る。
  拡散：u=exp(-4 pi^2 D t) sin 2 pi x、D=1、T=0.1、L=1。FTCS は r=0.4 固定（J=20,40,80,160,320）。
        クランク・ニコルソンは Delta t = Delta x/4（J=20,...,320）。合格は [1.9, 2.1]。
  移流：u=sin 2 pi (x-at)、a=1、T=1、c=0.8（J=40,80,160,320）。風上は [0.85, 1.15]、
        ラックス・ウェンドロフは [1.9, 2.1]。
        （初めは J=50,100,200,400 と書いたが、J=50 では歩数 J/0.8 が整数にならず検査で
        止まったので、(ii) の誤差を1つも出す前に J を直した。合格の範囲は変えていない。）
実験(iii) 負の対照。
  (c1) 段差の初期値（0.25<x<0.75 で 1、ほかは 0）、c=0.8、T=1、J=100,200,400,800。
       風上とラックス・ウェンドロフの L2 誤差の次数（J=400と800）が、どちらも 0.6 未満。
  (c2) 安定な範囲の外：拡散FTCS r=0.6、D=1、T=0.06、J=20,40,80（歩数 J^2/10）。
       誤差 e(J) が e(40) > 10 e(20) かつ e(80) > e(40)。
       移流の風上 c=1.25、T=1、J=50,100,200（歩数 0.8J）。誤差が e(200) > e(100) > e(50)。
失敗の条件：上のどれか1つでも満たさなければ、非0で終わる。基準は変えない。

実行後の記録（基準は変えていない）：(iii-c2) の風上 c=1.25 は不合格だった。e(50)=7.3e-2、
e(100)=3.7e-2、e(200)=5.7e11 で、e(100)>e(50) が成り立たない。倍率 1.5 の波が丸め誤差
（1e-16 の程度）から 1e-2 の大きさになるには約80歩が要り、J=100 はちょうどその境目だった。
基準を書くときに、この歩数を見積もっていなかった。そのためこのスクリプトは非0で終わる。
図（合否に入れない）：ch05_blowup, ch05_gplane, ch05_step, ch05_order。
"""
import math
import pathlib
import platform
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import scipy

T0 = time.time()
FIGS = pathlib.Path(__file__).resolve().parent.parent / "figs"
plt.rcParams.update({"font.family": "Yu Gothic", "pdf.fonttype": 42, "font.size": 9,
                     "mathtext.fontset": "cm", "axes.unicode_minus": False})
results = []


def check(name, ok, detail):
    results.append(ok)
    print(("PASS" if ok else "FAIL"), name, detail)


def save(fig, name):
    fig.savefig(FIGS / name, metadata={"CreationDate": None})
    plt.close(fig)


# ---------- 1歩（周期境界） ----------
def ftcs_diff(u, r):
    return u + r * (np.roll(u, -1) - 2 * u + np.roll(u, 1))


def upwind(u, c):  # a>0
    return u - c * (u - np.roll(u, 1))


def laxw(u, c):
    p, m = np.roll(u, -1), np.roll(u, 1)
    return u - 0.5 * c * (p - m) + 0.5 * c * c * (p - 2 * u + m)


def central(u, c):
    return u - 0.5 * c * (np.roll(u, -1) - np.roll(u, 1))


def cn(u, r):
    J = len(u)
    th = 2 * np.pi * np.arange(J) / J
    s = np.sin(th / 2) ** 2
    return np.real(np.fft.ifft(np.fft.fft(u) * (1 - 2 * r * s) / (1 + 2 * r * s)))


def run(step, u, n, p):
    for _ in range(n):
        u = step(u, p)
    return u


def G(scheme, th, p):
    s = np.sin(th / 2) ** 2
    if scheme == "ftcs":
        return 1 - 4 * p * s + 0j
    if scheme == "up":
        return 1 - p + p * np.exp(-1j * th)
    if scheme == "lw":
        return 1 - 1j * p * np.sin(th) - 2 * p * p * s
    if scheme == "cen":
        return 1 - 1j * p * np.sin(th)
    return (1 - 2 * p * s) / (1 + 2 * p * s) + 0j


# ---------- (i-a) ----------
steps = {"ftcs": ftcs_diff, "up": upwind, "lw": laxw, "cen": central, "cn": cn}
J = 64
th_all = 2 * np.pi * np.arange(J) / J
worst = 0.0
for scheme, p in [("ftcs", 0.49), ("ftcs", 0.51), ("up", 0.99), ("up", 1.01), ("lw", 0.99),
                  ("lw", 1.01), ("cen", 0.5), ("cn", 10.0)]:
    g = np.abs(G(scheme, th_all, p))
    if scheme in ("ftcs", "up", "lw", "cn"):
        # theta=0 は常に |G|=1。|G|が最大の波数を選ぶ
        k = int(np.argmax(g))
    else:
        k = int(np.argmax(g))
    u0 = np.cos(th_all[k] * np.arange(J))
    u = run(steps[scheme], u0, 200, p)
    meas = np.linalg.norm(u) / np.linalg.norm(u0)
    pred = g[k] ** 200
    rel = abs(meas / pred - 1)
    worst = max(worst, rel)
    print(f"   {scheme} p={p}: theta/pi={th_all[k]/np.pi:.3f} |G|={g[k]:.6f} meas={meas:.6g} pred={pred:.6g}")
check("i-a amplification", worst <= 1e-8, f"max rel diff {worst:.2e}")


# ---------- (i-b) ----------
def first_exceed(step, u, p, lim=10.0, nmax=5000):
    for n in range(1, nmax + 1):
        u = step(u, p)
        if np.max(np.abs(u)) > lim:
            return n
    return None


J = 50
u0 = np.sin(2 * np.pi * np.arange(J) / J)
n1 = first_exceed(ftcs_diff, u0.copy(), 0.55)
check("i-b1 rounding growth r=0.55", n1 is not None and 170 <= n1 <= 270, f"n={n1}")
u = run(ftcs_diff, u0.copy(), 2000, 0.49)
check("i-b1 r=0.49 bounded", np.max(np.abs(u)) <= np.max(np.abs(u0)) + 1e-12, f"max={np.max(np.abs(u)):.4f}")
J = 64
u0 = np.sin(2 * np.pi * np.arange(J) / J)
n2 = first_exceed(central, u0.copy(), 0.5)
check("i-b2 central c=0.5", n2 is not None and 260 <= n2 <= 450, f"n={n2}")


# ---------- (ii) ----------
def l2(e, dx):
    return math.sqrt(dx * float(np.sum(e * e)))


def err_diff(J, scheme, T=0.1):
    dx = 1.0 / J
    x = np.arange(J) * dx
    u = np.sin(2 * np.pi * x)
    if scheme == "ftcs":
        dt = 0.4 * dx * dx
        n = round(T / dt)
        assert abs(n * dt - T) < 1e-12
        u = run(ftcs_diff, u, n, 0.4)
    else:
        n = round(T / (dx / 4))
        assert abs(n * dx / 4 - T) < 1e-12
        u = run(cn, u, n, (dx / 4) / dx ** 2)
    return l2(u - math.exp(-4 * math.pi ** 2 * T) * np.sin(2 * np.pi * x), dx)


def err_adv(J, scheme, init, c=0.8, T=1.0):
    dx = 1.0 / J
    x = np.arange(J) * dx
    n = round(T / (c * dx))
    assert abs(n * c * dx - T) < 1e-12
    u = run(steps[scheme], init(x), n, c)
    return l2(u - init((x - T) % 1.0), dx)


def smooth(x):
    return np.sin(2 * np.pi * x)


def box(x):
    return np.where((x > 0.25 + 1e-9) & (x < 0.75 - 1e-9), 1.0, 0.0)


Jd = [20, 40, 80, 160, 320]
Ja = [40, 80, 160, 320]
errs = {"FTCS拡散": (Jd, [err_diff(J, "ftcs") for J in Jd]),
        "クランク・ニコルソン": (Jd, [err_diff(J, "cn") for J in Jd]),
        "風上": (Ja, [err_adv(J, "up", smooth) for J in Ja]),
        "ラックス・ウェンドロフ": (Ja, [err_adv(J, "lw", smooth) for J in Ja])}
band = {"FTCS拡散": (1.9, 2.1), "クランク・ニコルソン": (1.9, 2.1), "風上": (0.85, 1.15),
        "ラックス・ウェンドロフ": (1.9, 2.1)}
for name, (Js, es) in errs.items():
    order = math.log(es[-2] / es[-1]) / math.log(Js[-1] / Js[-2])
    lo, hi = band[name]
    check(f"ii order {name}", lo <= order <= hi, f"order={order:.3f} errs=" + " ".join(f"{e:.3e}" for e in es))

# ---------- (iii) ----------
Jb = [100, 200, 400, 800]
box_err = {}
for name, sc in [("風上", "up"), ("ラックス・ウェンドロフ", "lw")]:
    es = [err_adv(J, sc, box) for J in Jb]
    box_err[name] = es
    order = math.log(es[-2] / es[-1]) / math.log(2)
    check(f"iii-c1 step {name}", order < 0.6, f"order={order:.3f} errs=" + " ".join(f"{e:.3e}" for e in es))


def err_unstable_diff(J, T=0.06):
    dx = 1.0 / J
    x = np.arange(J) * dx
    n = J * J // 10
    assert abs(n * 0.6 * dx * dx - T) < 1e-12
    u = run(ftcs_diff, np.sin(2 * np.pi * x), n, 0.6)
    return l2(u - math.exp(-4 * math.pi ** 2 * T) * np.sin(2 * np.pi * x), dx)


eu = [err_unstable_diff(J) for J in (20, 40, 80)]
check("iii-c2 diffusion r=0.6", eu[1] > 10 * eu[0] and eu[2] > eu[1], " ".join(f"{e:.3e}" for e in eu))


def err_unstable_up(J, c=1.25):
    dx = 1.0 / J
    x = np.arange(J) * dx
    n = round(1.0 / (c * dx))
    assert abs(n * c * dx - 1.0) < 1e-12
    u = run(upwind, smooth(x), n, c)
    return l2(u - smooth(x), dx)


ew = [err_unstable_up(J) for J in (50, 100, 200)]
check("iii-c2 upwind c=1.25", ew[2] > ew[1] > ew[0], " ".join(f"{e:.3e}" for e in ew))

# ---------- 図1：針金の温度 ----------
J, D, dx = 50, 1.0e-4, 0.01
j = np.arange(J)
u0 = np.where((j >= 17) & (j <= 33), 100.0, 0.0)
x_cm = j * dx * 100
fig, axs = plt.subplots(1, 2, figsize=(6.4, 2.35), sharey=True, layout="constrained")
for ax, r, n in [(axs[0], 0.48, 65), (axs[1], 0.52, 60)]:
    u = run(ftcs_diff, u0.copy(), n, r)
    print(f"   fig1 r={r}: t={n*r*dx*dx/D:.2f} s, min={u.min():.1f}, max={u.max():.1f}")
    ax.plot(x_cm, u0, color="0.65", ls="--", lw=1, label="初めの温度")
    ax.plot(x_cm, u, "o-", ms=2.5, lw=0.9, color="#1F4E79", label="31.2 s 後")
    ax.set_title(fr"$r={r}$（$\Delta t={r:.2f}$ s、{n}歩）", fontsize=9)
    ax.set_xlabel("位置 $x$ [cm]")
    ax.set_ylim(-270, 400)
axs[0].set_ylabel("温度 [℃]")
axs[0].legend(loc="upper left", fontsize=7.5, frameon=False)
save(fig, "ch05_blowup.pdf")

# ---------- 図2：増幅率の複素平面 ----------
th = np.linspace(0, 2 * np.pi, 721)
fig, axs = plt.subplots(1, 3, figsize=(6.4, 3.0), sharex=True, sharey=True, layout="constrained")
panels = [("中心差分（移流）", "cen", [0.8]), ("風上差分", "up", [0.8, 1.2]),
          ("ラックス・ウェンドロフ", "lw", [0.8, 1.2])]
for ax, (title, sc, cs) in zip(axs, panels):
    ax.plot(np.cos(th), np.sin(th), color="0.6", ls="--", lw=1, label="単位円")
    for c, col in zip(cs, ["#1F4E79", "#B35C00"]):
        g = G(sc, th, c)
        ax.plot(g.real, g.imag, color=col, lw=1.3, label=f"$c={c}$")
    ax.set_title(title, fontsize=9)
    ax.set_aspect("equal")
    ax.set_xlim(-2.0, 1.5)
    ax.set_ylim(-1.6, 1.6)
    ax.set_xlabel("実部")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.27), ncol=3, fontsize=6.5, frameon=False,
              handlelength=1.0, columnspacing=0.6)
axs[0].set_ylabel("虚部")
save(fig, "ch05_gplane.pdf")

# ---------- 図3：段差の移流 ----------
J = 100
x = np.arange(J) / J
fig, ax = plt.subplots(figsize=(6.2, 2.3), layout="constrained")
ax.plot(x, box(x), color="0.5", ls="--", lw=1, label="厳密な解（1周後）")
for name, sc, col in [("風上差分", "up", "#1F4E79"), ("ラックス・ウェンドロフ", "lw", "#B35C00")]:
    u = run(steps[sc], box(x), 125, 0.8)
    print(f"   fig3 {name}: min={u.min():.3f} max={u.max():.3f}")
    ax.plot(x, u, color=col, lw=1.2, label=name)
ax.set_xlabel("位置 $x$（周の長さ1）")
ax.set_ylabel("$u$")
ax.set_ylim(-0.35, 1.4)
ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=7.5, frameon=False)
save(fig, "ch05_step.pdf")

# ---------- 図4：収束次数 ----------
fig, ax = plt.subplots(figsize=(6.2, 2.8), layout="constrained")
for (name, (Js, es)), mk, col in zip(errs.items(), "os^D", ["#1F4E79", "#2E6B30", "#B35C00", "#5B3A8C"]):
    ax.loglog(Js, es, marker=mk, ms=4, color=col, label=name + "（滑らか）")
for (name, es), mk, col in zip(box_err.items(), "^D", ["#B35C00", "#5B3A8C"]):
    ax.loglog(Jb, es, marker=mk, ms=4, color=col, ls="--", mfc="none", label=name + "（段差）")
ax.set_xlabel("格子の数 $J$")
ax.set_xticks([20, 40, 80, 160, 320, 800], ["20", "40", "80", "160", "320", "800"])
ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax.set_ylabel("$L^2$ 誤差")
ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=7, frameon=False)
save(fig, "ch05_order.pdf")

# ---------- 図5：移流拡散の定常解 ----------
def steady(J, P, up=False):
    A = np.zeros((J - 1, J - 1))
    b = np.zeros(J - 1)
    lo, di, hi = (-(1 + P), 2 + P, -1.0) if up else (-(1 + P / 2), 2.0, -(1 - P / 2))
    for i in range(J - 1):
        A[i, i] = di
        if i > 0:
            A[i, i - 1] = lo
        if i < J - 2:
            A[i, i + 1] = hi
    b[-1] = -hi  # u(0)=0, u(1)=1
    return np.concatenate([[0.0], np.linalg.solve(A, b), [1.0]])


Dv = 0.02
xx = np.linspace(0, 1, 801)
fig, axs = plt.subplots(1, 2, figsize=(6.4, 2.35), sharey=True, layout="constrained")
for ax, J in zip(axs, [10, 40]):
    P = 1.0 / J / Dv
    xj = np.linspace(0, 1, J + 1)
    ax.plot(xx, np.expm1(xx / Dv) / np.expm1(1 / Dv), color="0.5", ls="--", lw=1, label="厳密な解")
    ax.plot(xj, steady(J, P), "o-", ms=2.8, lw=0.9, color="#1F4E79", label="中心差分")
    ax.plot(xj, steady(J, P, up=True), "s-", ms=2.4, lw=0.9, color="#B35C00", label="風上差分")
    ax.set_title(fr"$J={J}$（$P={P:g}$）", fontsize=9)
    ax.set_xlabel("位置 $x$")
axs[0].set_ylabel("$u$")
axs[0].legend(loc="upper left", fontsize=7.5, frameon=False)
save(fig, "ch05_steady.pdf")

print("python", platform.python_version(), "numpy", np.__version__, "scipy", scipy.__version__,
      "time %.1fs" % (time.time() - T0))
print(f"{sum(results)}/{len(results)} passed")
sys.exit(0 if all(results) else 1)
