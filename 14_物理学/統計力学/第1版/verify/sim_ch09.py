"""第9章の数値実験：キュリー・ワイス模型の1スピン熱浴法。

この説明は、計算を実行する前に書いた。結果を見てから基準を変えない。

目的
    H = -J̄ M^2/(2N) - h M（M = スピンの和、m = M/N）の模型で、スピンを1個ずつ
    引き直す計算（熱浴法）を行い、
    (1) 平均の m の時間変化が、緩和の式 dm/dθ = -m + tanh(a m + b)（本文の式）に合うか、
    (2) 長く動かした後の N<m^2> が、二項の重みで厳密に求めた値に合うか、を調べる。
    a = J̄/(k_B T)、b = h/(k_B T)。θ は掃引の数（1掃引 = N 回の引き直し）。

方法
    スピンを一様に1個選び、ほかのスピンの和 M' から、確率 (1 + tanh(a M'/N + b))/2 で
    上向きにする（選んだスピンの条件つき分布そのもの）。上向きの数 k だけを持てばよい。
    繰り返し R 本を配列で同時に進める。乱数の種は 20260902, 20260903, 20260904。

合否（実行の前に固定）
    (1) N = 1000、R = 2000。(a, b, 初期の m) = (0.5, 0, 1)、(2, 0, 0.5)、(2, 0.2, -0.3)。
        θ = 0.5, 1, 2, 4 で、|平均 - 緩和の式の解| <= 4 SE + 0.002（0.002 は有限の N のずれの枠）。
        SE は R 本の標準偏差から求め、0.005 以下でなければ不合格とする。
    (2) N = 400、a = 0.5、b = 0、R = 4000、でたらめな配置から 60 掃引。最後の時刻の N m^2 の平均が
        厳密な値と 3.29 SE 以内で、SE が厳密な値の 3 % 以下なら合格。
    3つの種すべてで合格したときに、合格とする。

失敗の条件（わざと外す例。判定には使わない）
    a = 2、b = 0、初期の m = 0（不安定な点）では、緩和の式は m = 0 のままだが、
    有限の N では繰り返しごとに +m* か -m* へ分かれる。このとき緩和の式は個々の道を表さない。
追加の調べ（上の基準で (1) の3番目の条件が θ = 2, 4 で不合格になった後で加えた。合否の基準は変えない）
    品質基準 §7.4 に従い、(a) 新しい種 20260906、繰り返しを4倍（R = 8000）にして不合格の条件を1回だけ
    再実行する。(b) 上向きの数 k はマルコフ連鎖なので、その法則を遷移確率で1歩ずつ進めて、
    有限の N の平均を乱数なしで求め、N = 1000 と 4000 で緩和の式との差を比べる。
    有限の N のずれが原因なら、差は N = 4000 で約 1/4 になり、(a) の平均は N = 1000 の厳密な平均と
    4 SE 以内で合うはずである。
"""
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import integrate, special

HERE = pathlib.Path(__file__).resolve().parent
FIGS = HERE.parent / "figs"
TIMES = [0.5, 1.0, 2.0, 4.0]
CASES = [(0.5, 0.0, 1.0), (2.0, 0.0, 0.5), (2.0, 0.2, -0.3)]


def run(rng, N, a, b, k0, times):
    """k0: 上向きの数の初期値の配列。times（掃引）ごとの m の配列を返す。"""
    k = k0.copy()
    R = k.size
    out, done = [], 0
    for t in times:
        target = int(round(t * N))
        for _ in range(target - done):
            up = rng.random(R) * N < k
            M_other = 2 * k - N - np.where(up, 1, -1)
            new = rng.random(R) < 0.5 * (1 + np.tanh(a * M_other / N + b))
            k += new.astype(np.int64) - up.astype(np.int64)
        done = target
        out.append((2 * k - N) / N)
    return out


def ode(a, b, m0, times):
    sol = integrate.solve_ivp(lambda s, y: -y + np.tanh(a * y + b), (0, max(times)), [m0],
                              t_eval=times, rtol=1e-10, atol=1e-12)
    return sol.y[0]


def cw(N, a, b=0.0):
    k = np.arange(N + 1)
    m = (2 * k - N) / N
    lw = (special.gammaln(N + 1) - special.gammaln(k + 1) - special.gammaln(N - k + 1)
          + N * (a * m * m / 2 + b * m))
    return m, lw - special.logsumexp(lw)


ok = True
traj = []
for seed in [20260902, 20260903, 20260904]:
    rng = np.random.default_rng(seed)
    N, R = 1000, 2000
    for a, b, m0 in CASES:
        k0 = np.full(R, int(round(N * (1 + m0) / 2)))
        ms = run(rng, N, a, b, k0, TIMES)
        ref = ode(a, b, m0, TIMES)
        for t, m, r in zip(TIMES, ms, ref):
            se = m.std(ddof=1) / np.sqrt(R)
            good = abs(m.mean() - r) <= 4 * se + 0.002 and se <= 0.005
            ok &= bool(good)
            print(f"seed {seed} a={a} b={b} m0={m0} theta={t}: sim {m.mean():.4f} ode {r:.4f} SE {se:.4f} {'OK' if good else 'NG'}")
        if seed == 20260902:
            traj.append((a, b, m0, [x.mean() for x in ms]))
    N, R, a = 400, 4000, 0.5
    m_end = run(rng, N, a, 0.0, rng.binomial(N, 0.5, size=R), [60.0])[0]
    x = N * m_end ** 2
    m, lp = cw(N, a)
    exact = N * float(np.exp(lp) @ m ** 2)
    se = x.std(ddof=1) / np.sqrt(R)
    good = abs(x.mean() - exact) <= 3.29 * se and se <= 0.03 * exact
    ok &= bool(good)
    print(f"seed {seed} N<m2>: sim {x.mean():.4f} exact {exact:.4f} SE {se:.4f} {'OK' if good else 'NG'}")

# 失敗の例
rng = np.random.default_rng(20260905)
m_end = run(rng, 1000, 2.0, 0.0, np.full(2000, 500), [20.0])[0]
print("start at m=0, a=2: mean", round(float(m_end.mean()), 3), "mean |m|", round(float(np.abs(m_end).mean()), 3),
      "fraction up", round(float((m_end > 0).mean()), 3))

# 追加の調べ（不合格の後で加えた）
def exact_means(N, a, b, m0, times):
    k = np.arange(N + 1)
    p = np.zeros(N + 1)
    p[int(round(N * (1 + m0) / 2))] = 1.0
    prob_up_down = (N - k) / N * 0.5 * (1 + np.tanh(a * (2 * k - N + 1) / N + b))  # 下向きを選び上向きにする
    prob_down_up = k / N * 0.5 * (1 - np.tanh(a * (2 * k - N - 1) / N + b))
    out, done = [], 0
    for t in times:
        for _ in range(int(round(t * N)) - done):
            up, down = p * prob_up_down, p * prob_down_up
            q = p - up - down
            q[1:] += up[:-1]
            q[:-1] += down[1:]
            p = q
        done = int(round(t * N))
        out.append(float(p @ ((2 * k - N) / N)))
    return np.array(out)


a, b, m0 = CASES[2]
ref = ode(a, b, m0, TIMES)
e1, e4 = exact_means(1000, a, b, m0, TIMES), exact_means(4000, a, b, m0, TIMES)
rng = np.random.default_rng(20260906)
ms = run(rng, 1000, a, b, np.full(8000, int(round(1000 * (1 + m0) / 2))), TIMES)
for t, m, r, x1, x4 in zip(TIMES, ms, ref, e1, e4):
    se = m.std(ddof=1) / np.sqrt(m.size)
    print(f"extra theta={t}: sim {m.mean():.4f} exact1000 {x1:.4f} ode {r:.4f} SE {se:.4f} "
          f"diff1000 {x1 - r:.4f} diff4000 {x4 - r:.4f} ratio {(x4 - r) / (x1 - r):.3f} "
          f"sim-exact/SE {(m.mean() - x1) / se:.2f}")

# 図
FIGS.mkdir(exist_ok=True)
plt.rcParams.update({"font.family": "Yu Gothic", "mathtext.fontset": "cm"})
fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.2))
grid = np.linspace(-0.999, 0.999, 801)


def phi(m, a):
    p = (1 + m) / 2
    return -a * m * m / 2 + special.xlogy(p, p) + special.xlogy(1 - p, 1 - p)


ax[0].plot(grid, phi(grid, 2.0) - phi(grid, 2.0).min(), "k", label=r"$I(m)$")
for N, mk in [(20, "s"), (100, "o"), (1000, ".")]:
    m, lp = cw(N, 2.0)
    step = max(1, N // 50)
    ax[0].plot(m[::step], -lp[::step] / N, mk, ms=4, mfc="none", label=f"$N={N}$")
ax[0].set_xlabel("$m$")
ax[0].set_title(r"$-N^{-1}\log P$  $(a=2)$", fontsize=10)
ax[0].legend(fontsize=8)
x = np.linspace(-3.2, 3.2, 401)
norm = integrate.quad(lambda y: np.exp(-y ** 4 / 12), -20, 20)[0]
ax[1].plot(x, np.exp(-x ** 4 / 12) / norm, "k", label=r"$\propto e^{-x^4/12}$")
for N, mk in [(100, "o"), (10000, ".")]:
    m, lp = cw(N, 1.0)
    xs = N ** 0.25 * m
    dens = np.exp(lp) / (2 * N ** -0.75)
    sel = np.abs(xs) <= 3.2
    step = max(1, int(sel.sum()) // 30)
    ax[1].plot(xs[sel][::step], dens[sel][::step], mk, ms=4, mfc="none", label=f"$N={N}$")
ax[1].set_xlabel(r"$x=N^{1/4}m$")
ax[1].set_title(r"$a=1$ の $N^{1/4}m$ の密度", fontsize=10)
ax[1].legend(fontsize=7, loc="lower center")
th = np.linspace(0, 4, 200)
for (a, b, m0, means), c in zip(traj, ["C0", "C1", "C2"]):
    ax[2].plot(th, ode(a, b, m0, th), c)
    ax[2].plot(TIMES, means, "o", color=c, mfc="none", label=f"$a={a:g},\\ b={b:g}$")
ax[2].set_xlabel(r"$\theta$（時間$/\tau_0$）")
ax[2].set_title(r"$\langle m\rangle$ の緩和 $(N=1000)$", fontsize=10)
ax[2].legend(fontsize=8)
fig.tight_layout()
fig.savefig(FIGS / "ch09_sim.pdf")
print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
