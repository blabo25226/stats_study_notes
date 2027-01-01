"""第4章の数値実験と図（乱数は使わないので、種はない。決定論的な計算）。

合格の基準と失敗の条件（実行の前に書き、結果を見た後で変えない）
----------------------------------------------------------------------
問題：ケプラー問題 H=|p|^2/2-1/|q|、q(0)=(0.4,0)、p(0)=(0,2)（離心率 0.6、周期 2*pi）。
時間の長さは 3000 周。1周あたりの力の計算回数を 600 にそろえる
（速度ベレ法 600 歩、4次のルンゲ・クッタ法 150 歩、3段の合成法 200 歩）。
1周ごとに、その周の全格子点での |H-H0|/|H0| の最大を記録する。

実験(i-a) 速度ベレ法と合成法：(最後の300周の最大)/(最初の300周の最大) が [0.95, 1.05]。
実験(i-b) ルンゲ・クッタ法：予想は「1周ごとにほぼ同じだけ一方向にずれるので、時間の1乗」。
  k周目までの最大を k の両対数で 100<=k<=1000 に直線を当て、傾きが [0.85, 1.15]。
実験(i-c) 角運動量の相対誤差の全周の最大：速度ベレ法と合成法は <=1e-10、
  ルンゲ・クッタ法は最後の周で >1e-6。
実験(i-d) 軌道の向き（ラプラス・ルンゲ・レンツベクトルの角、各周の終わり、連続につなぐ）：
  速度ベレ法は時間に比例する。|角(3000周)|/|角(300周)|/10 が [0.9, 1.1]。
  刻みを半分にすると（1周 1200 歩、300周）、300周後の角の比が [3.5, 4.5]。
実験(ii-a) 次数：同じケプラー問題を t=3 まで。歩数 800, 1600, 3200。参照解は DOP853
  (rtol=atol=1e-13)。状態の誤差の最大ノルム。最も細かい2つから出した次数が、
  速度ベレ法と位置ベレ法で [1.9, 2.1]、合成法で [3.8, 4.2]。
実験(ii-b) 調和振動子 omega=1、x(0)=1、p(0)=0、速度ベレ法を 10^4 歩。
  h=1.9, 1.99 では max|x|<=1+1e-9、かつ p^2+(1-h^2/4)x^2 の相対変化の最大 <=1e-10。
  h=2.01, 2.1 では |x| が 1e6 を超える。
実験(iii)（負の対照）：刻みを h_n=h0*|q_n|^1.5 と素朴に変えた速度ベレ法。h0 は1周の歩数が
  平均でおよそ 600 になる値。3000周ぶん（時間 6000*pi）。時間 2*pi ごとの区間の
  |H-H0|/|H0| の最大を記録し、(最後の300区間の最大)/(最初の300区間の最大) > 3。
失敗の条件：上のどれか1つでも満たさなければ、非0で終わる。基準は変えない。
図（合否に入れない）：ch04_energy, ch04_area, ch04_osc, ch04_h。
"""
import math
import pathlib
import platform
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy
from scipy.integrate import quad, solve_ivp

FIGS = pathlib.Path(__file__).resolve().parent.parent / "figs"
plt.rcParams.update({"font.family": "Yu Gothic", "pdf.fonttype": 42, "font.size": 9,
                     "mathtext.fontset": "cm", "axes.unicode_minus": False})
RESULTS = {}
T0 = time.time()
Q0 = (0.4, 0.0, 0.0, 2.0)  # x, y, px, py
G1 = 1.0 / (2.0 - 2.0 ** (1.0 / 3.0))
G2 = 1.0 - 2.0 * G1


def check(name, ok, info):
    RESULTS[name] = bool(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {info}", flush=True)


def save(fig, name):
    fig.savefig(FIGS / name, metadata={"CreationDate": None})
    plt.close(fig)


def energy(x, y, u, v):
    return 0.5 * (u * u + v * v) - 1.0 / math.sqrt(x * x + y * y)


def lrl_angle(x, y, u, v):
    r = math.sqrt(x * x + y * y)
    L = x * v - y * u
    return math.atan2(-u * L - y / r, v * L - x / r)


def vv_steps(s, h, n):
    """速度ベレ法を n 歩。最後の力は次の歩で使い回す。"""
    x, y, u, v = s
    r3 = (x * x + y * y) ** -1.5
    fx, fy = -x * r3, -y * r3
    hh = 0.5 * h
    for _ in range(n):
        u += hh * fx
        v += hh * fy
        x += h * u
        y += h * v
        r3 = (x * x + y * y) ** -1.5
        fx, fy = -x * r3, -y * r3
        u += hh * fx
        v += hh * fy
        yield x, y, u, v


def pv_steps(s, h, n):
    """位置ベレ法（半分の移動、力積、半分の移動）。"""
    x, y, u, v = s
    hh = 0.5 * h
    for _ in range(n):
        x += hh * u
        y += hh * v
        r3 = (x * x + y * y) ** -1.5
        u -= h * x * r3
        v -= h * y * r3
        x += hh * u
        y += hh * v
        yield x, y, u, v


def comp_steps(s, h, n):
    """速度ベレ法を歩幅 G1*h, G2*h, G1*h で3回（力の計算は1歩に3回）。"""
    x, y, u, v = s
    r3 = (x * x + y * y) ** -1.5
    fx, fy = -x * r3, -y * r3
    subs = (G1 * h, G2 * h, G1 * h)
    for _ in range(n):
        for d in subs:
            u += 0.5 * d * fx
            v += 0.5 * d * fy
            x += d * u
            y += d * v
            r3 = (x * x + y * y) ** -1.5
            fx, fy = -x * r3, -y * r3
            u += 0.5 * d * fx
            v += 0.5 * d * fy
        yield x, y, u, v


def rk4_steps(s, h, n):
    x, y, u, v = s
    for _ in range(n):
        r3 = (x * x + y * y) ** -1.5
        a1, b1, c1, d1 = u, v, -x * r3, -y * r3
        x2, y2 = x + 0.5 * h * a1, y + 0.5 * h * b1
        r3 = (x2 * x2 + y2 * y2) ** -1.5
        a2, b2, c2, d2 = u + 0.5 * h * c1, v + 0.5 * h * d1, -x2 * r3, -y2 * r3
        x3, y3 = x + 0.5 * h * a2, y + 0.5 * h * b2
        r3 = (x3 * x3 + y3 * y3) ** -1.5
        a3, b3, c3, d3 = u + 0.5 * h * c2, v + 0.5 * h * d2, -x3 * r3, -y3 * r3
        x4, y4 = x + h * a3, y + h * b3
        r3 = (x4 * x4 + y4 * y4) ** -1.5
        a4, b4, c4, d4 = u + h * c3, v + h * d3, -x4 * r3, -y4 * r3
        x += h / 6 * (a1 + 2 * a2 + 2 * a3 + a4)
        y += h / 6 * (b1 + 2 * b2 + 2 * b3 + b4)
        u += h / 6 * (c1 + 2 * c2 + 2 * c3 + c4)
        v += h / 6 * (d1 + 2 * d2 + 2 * d3 + d4)
        yield x, y, u, v


def long_run(gen, per_orbit, orbits):
    E0 = energy(*Q0)
    L0 = Q0[0] * Q0[3] - Q0[1] * Q0[2]
    emax = np.zeros(orbits)
    lmax = np.zeros(orbits)
    ang = np.zeros(orbits)
    eend = 0.0
    it = gen(Q0, 2 * math.pi / per_orbit, per_orbit * orbits)
    for k in range(orbits):
        me = ml = 0.0
        for _ in range(per_orbit):
            x, y, u, v = next(it)
            e = abs(0.5 * (u * u + v * v) - 1.0 / math.sqrt(x * x + y * y) - E0)
            if e > me:
                me = e
            d = abs(x * v - y * u - L0)
            if d > ml:
                ml = d
        emax[k] = me / abs(E0)
        lmax[k] = ml / L0
        ang[k] = lrl_angle(x, y, u, v)
        eend = (energy(x, y, u, v) - E0) / abs(E0)
    return emax, lmax, np.unwrap(ang), eend


N = 3000
vv = long_run(vv_steps, 600, N)
cp = long_run(comp_steps, 200, N)
rk = long_run(rk4_steps, 150, N)
print("long runs done", round(time.time() - T0, 1), "s")

for nm, r in (("vv", vv), ("comp", cp)):
    ratio = r[0][-300:].max() / r[0][:300].max()
    check(f"i-a {nm} envelope", 0.95 <= ratio <= 1.05,
          f"first={r[0][:300].max():.4e} last={r[0][-300:].max():.4e} ratio={ratio:.4f}")
    check(f"i-c {nm} L", r[1].max() <= 1e-10, f"max={r[1].max():.2e}")
k = np.arange(1, N + 1)
cum = np.maximum.accumulate(rk[0])
sel = (k >= 100) & (k <= 1000)
slope = np.polyfit(np.log(k[sel]), np.log(cum[sel]), 1)[0]
check("i-b rk4 slope", 0.85 <= slope <= 1.15,
      f"slope={slope:.3f} err@1={cum[0]:.3e} @100={cum[99]:.3e} @1000={cum[999]:.3e} @3000={cum[-1]:.3e} signed end={rk[3]:.3e}")
check("i-c rk4 L", rk[1][-1] > 1e-6, f"last={rk[1][-1]:.3e}")
for nm, r in (("vv", vv), ("comp", cp), ("rk4", rk)):
    print(f"  angle deg {nm}: @300={math.degrees(r[2][299]):.4f} @3000={math.degrees(r[2][-1]):.4f}; Emax all={r[0].max():.3e}")
lin = abs(vv[2][-1]) / abs(vv[2][299]) / 10
check("i-d linear", 0.9 <= lin <= 1.1, f"{lin:.4f}")
half = long_run(vv_steps, 1200, 300)
hr = abs(vv[2][299]) / abs(half[2][-1])
check("i-d h^2", 3.5 <= hr <= 4.5, f"ratio={hr:.3f}")

# 追加（合否に入れない。独立検証の指摘を受けて後から加えた）：設計の 10^4 周まで延ばす
for nm, gen, per in (("vv", vv_steps, 600), ("comp", comp_steps, 200), ("rk4", rk4_steps, 150)):
    r = long_run(gen, per, 10000)
    print(f"  extra 10^4 {nm}: Emax={r[0].max():.3e} last300={r[0][-300:].max():.3e} Lmax={r[1].max():.2e} "
          f"angle={math.degrees(r[2][-1]):.1f}", flush=True)

# (ii-a) 次数


def rhs(t, s):
    r3 = (s[0] ** 2 + s[1] ** 2) ** -1.5
    return [s[2], s[3], -s[0] * r3, -s[1] * r3]


ref = solve_ivp(rhs, (0, 3), Q0, method="DOP853", rtol=1e-13, atol=1e-13).y[:, -1]
for nm, gen, lo, hi in (("vv", vv_steps, 1.9, 2.1), ("pv", pv_steps, 1.9, 2.1), ("comp", comp_steps, 3.8, 4.2)):
    errs = []
    for n in (800, 1600, 3200):
        for s in gen(Q0, 3 / n, n):
            pass
        errs.append(np.max(np.abs(np.array(s) - ref)))
    p = [math.log2(errs[i] / errs[i + 1]) for i in range(2)]
    check(f"ii-a order {nm}", lo <= p[-1] <= hi, f"errs={['%.3e' % e for e in errs]} p={p[0]:.3f},{p[1]:.3f}")

# (ii-b) 調和振動子の安定の境目
for h in (1.9, 1.99, 2.01, 2.1):
    x, p = 1.0, 0.0
    I0 = p * p + (1 - h * h / 4) * x * x
    mx, drift = 1.0, 0.0
    for n in range(10000):
        p -= 0.5 * h * x
        x += h * p
        p -= 0.5 * h * x
        mx = max(mx, abs(x))
        if abs(x) > 1e6:
            break
        if h < 2:
            drift = max(drift, abs(p * p + (1 - h * h / 4) * x * x - I0) / abs(I0))
    if h < 2:
        check(f"ii-b h={h}", mx <= 1 + 1e-9 and drift <= 1e-10, f"max|x|={mx:.12f} drift={drift:.2e}")
    else:
        check(f"ii-b h={h}", mx > 1e6, f"|x|>1e6 at step {n + 1}")

# (iii) 負の対照：刻みを素朴に変える
S = quad(lambda E: (1 - 0.6 * math.cos(E)) ** -0.5, 0, 2 * math.pi)[0]
h0 = S / 600
E0 = energy(*Q0)
x, y, u, v = Q0
t = 0.0
bins = np.zeros(N)
steps = 0
while True:
    r2 = x * x + y * y
    h = h0 * r2 ** 0.75
    r3 = r2 ** -1.5
    u -= 0.5 * h * x * r3
    v -= 0.5 * h * y * r3
    x += h * u
    y += h * v
    r3 = (x * x + y * y) ** -1.5
    u -= 0.5 * h * x * r3
    v -= 0.5 * h * y * r3
    t += h
    steps += 1
    j = int(t / (2 * math.pi))
    if j >= N:
        break
    e = abs(0.5 * (u * u + v * v) - 1.0 / math.sqrt(x * x + y * y) - E0) / abs(E0)
    if e > bins[j]:
        bins[j] = e
ratio = bins[-300:].max() / bins[:300].max()
# 本文の説明に使う参考値（合否に入れない）：初めのうちの可変刻みと固定刻みの誤差
print("  k-orbit max (variable / fixed vv):",
      [(k_, float(f"{bins[:k_].max():.2e}"), float(f"{vv[0][:k_].max():.2e}")) for k_ in (1, 10, 100, 180)])
check("iii variable step drift", ratio > 3,
      f"h0={h0:.5f} steps/2pi={steps / N:.1f} first={bins[:300].max():.3e} last={bins[-300:].max():.3e} ratio={ratio:.2f}")

# ---------------- 図 ----------------
fig, ax = plt.subplots(figsize=(6.2, 3.1), layout="constrained")
ax.loglog(k, np.maximum.accumulate(rk[0]), color="#A12A2A", lw=1.6, label="4次のルンゲ・クッタ法")
ax.loglog(k, np.maximum.accumulate(vv[0]), color="#1F4E79", lw=1.6, label="速度ベレ法（2次）")
ax.loglog(k, np.maximum.accumulate(cp[0]), color="#2E6B30", lw=1.6, ls="--", label="合成法（4次）")
ax.loglog(k, np.maximum.accumulate(bins), color="#B35C00", lw=1.4, ls="-.", label="刻みを素朴に変えた速度ベレ法")
ax.set_xlabel("周の数 $k$（時間 $/2\\pi$）")
ax.set_ylabel("$k$ 周目までの $|H-H_0|/|H_0|$ の最大")
ax.set_ylim(top=ax.get_ylim()[1] * 30)
ax.legend(frameon=False, ncol=2, loc="upper left", fontsize=8)
save(fig, "ch04_energy.pdf")

# 面積の図：振り子の流れで円板の縁を運ぶ


def pend_map(kind, q, p, h):
    if kind == "ee":
        return q + h * p, p - h * np.sin(q)
    if kind == "se":
        p = p - h * np.sin(q)
        return q + h * p, p
    f = lambda a, b: (b, -np.sin(a))
    a1, b1 = f(q, p)
    a2, b2 = f(q + h / 2 * a1, p + h / 2 * b1)
    a3, b3 = f(q + h / 2 * a2, p + h / 2 * b2)
    a4, b4 = f(q + h * a3, p + h * b3)
    return q + h / 6 * (a1 + 2 * a2 + 2 * a3 + a4), p + h / 6 * (b1 + 2 * b2 + 2 * b3 + b4)


def area(q, p):
    return 0.5 * abs(np.dot(q, np.roll(p, -1)) - np.dot(p, np.roll(q, -1)))


th = np.linspace(0, 2 * np.pi, 2000, endpoint=False)
c0q, c0p = 1.2 + 0.4 * np.cos(th), 0.4 * np.sin(th)
h, nst = 0.4, 9
sol = solve_ivp(lambda t, s: np.concatenate([s[2000:], -np.sin(s[:2000])]), (0, h * nst),
                np.concatenate([c0q, c0p]), method="DOP853", rtol=1e-10, atol=1e-10).y[:, -1]
shapes = [("厳密な流れ", sol[:2000], sol[2000:])]
for kind, nm in (("ee", "陽的オイラー法"), ("se", "シンプレクティック・オイラー法"), ("rk", "ルンゲ・クッタ法")):
    q, p = c0q.copy(), c0p.copy()
    for _ in range(nst):
        q, p = pend_map(kind, q, p, h)
    shapes.append((nm, q, p))
fig, axs = plt.subplots(1, 4, figsize=(6.4, 1.75), layout="constrained", sharex=True, sharey=True)
A0 = area(c0q, c0p)
areas = {}
for ax, (nm, q, p) in zip(axs, shapes):
    ax.fill(c0q, c0p, color="0.8")
    ax.fill(q, p, color="#1F4E79", alpha=0.6)
    areas[nm] = area(q, p) / A0
    ax.set_title(f"{nm}\n面積 {areas[nm]:.4f} 倍", fontsize=7.5)
    ax.set_aspect("equal")
    ax.set_xlabel("$q$")
axs[0].set_ylabel("$p$")
save(fig, "ch04_area.pdf")
print("areas", {a: round(b, 4) for a, b in areas.items()})

# 調和振動子の軌道
fig, axs = plt.subplots(1, 3, figsize=(6.4, 2.35), layout="constrained")
tt = np.linspace(0, 2 * np.pi, 400)
h = 0.9
for ax, kind, nm, nn in ((axs[0], "ee", "陽的オイラー法（5歩）", 5), (axs[1], "rk", "ルンゲ・クッタ法（60歩）", 60),
                         (axs[2], "vv", "速度ベレ法（60歩）", 60)):
    x, p = 1.0, 0.0
    pts = [(x, p)]
    for _ in range(nn):
        if kind == "ee":
            x, p = x + h * p, p - h * x
        elif kind == "rk":
            x, p = ((1 - h ** 2 / 2 + h ** 4 / 24) * x + (h - h ** 3 / 6) * p,
                    -(h - h ** 3 / 6) * x + (1 - h ** 2 / 2 + h ** 4 / 24) * p)
        else:
            p -= 0.5 * h * x
            x += h * p
            p -= 0.5 * h * x
        pts.append((x, p))
    pts = np.array(pts)
    ax.plot(np.cos(tt), np.sin(tt), color="0.6", lw=1)
    if kind == "vv":
        ax.plot(np.cos(tt), math.sqrt(1 - h * h / 4) * np.sin(tt), color="#B35C00", ls="--", lw=1)
    ax.plot(pts[:, 0], pts[:, 1], "o-" if kind == "ee" else "o", ms=3, color="#1F4E79", lw=0.8)
    ax.set_title(nm, fontsize=8)
    ax.set_aspect("equal")
    ax.set_xlabel("$q$")
axs[0].set_ylabel("$p$")
save(fig, "ch04_osc.pdf")

# 刻みとエネルギー誤差（ケプラー、10周）


def se_steps(s, h, n):
    x, y, u, v = s
    for _ in range(n):
        r3 = (x * x + y * y) ** -1.5
        u -= h * x * r3
        v -= h * y * r3
        x += h * u
        y += h * v
        yield x, y, u, v


Ns = [200, 400, 800, 1600, 3200]
fig, ax = plt.subplots(figsize=(4.6, 2.9), layout="constrained")
for gen, nm, mk, col in ((se_steps, "シンプレクティック・オイラー法", "s", "#5B3A8C"), (vv_steps, "速度ベレ法", "o", "#1F4E79"),
                         (rk4_steps, "ルンゲ・クッタ法", "^", "#A12A2A"), (comp_steps, "合成法", "D", "#2E6B30")):
    es = [long_run(gen, n, 10)[0].max() for n in Ns]
    ax.loglog([2 * math.pi / n for n in Ns], es, mk + "-", color=col, ms=4, label=nm)
    print("h-error", nm, ["%.3e" % e for e in es], "slopes", ["%.2f" % math.log2(es[i] / es[i + 1]) for i in range(4)])
ax.set_xlabel("刻み $h$")
ax.set_xticks([2e-3, 5e-3, 1e-2, 2e-2, 3e-2], ["0.002", "0.005", "0.01", "0.02", "0.03"])
ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax.set_ylabel("10周の $|H-H_0|/|H_0|$ の最大")
ax.legend(frameon=False, fontsize=7.5)
save(fig, "ch04_h.pdf")

print("python", platform.python_version(), "numpy", np.__version__, "scipy", scipy.__version__)
print("elapsed", round(time.time() - T0, 1), "s")
print("passed", sum(RESULTS.values()), "/", len(RESULTS))
sys.exit(0 if all(RESULTS.values()) else 1)
