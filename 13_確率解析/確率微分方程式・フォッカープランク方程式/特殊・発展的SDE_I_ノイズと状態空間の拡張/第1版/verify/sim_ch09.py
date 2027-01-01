"""第9章の数値実験。以下の基準は実行前に固定した。結果を見た後で変えない。

目的（無次元化 b = sigma = 1。方程式 dX = -X_{t-tau} dt + dW）
 刻み h = 0.01、遅れ N = tau/h（整数）のオイラー・丸山法
     X_{n+1} = X_n - h X_{n-N} + sqrt(h) xi_n ,  X_n = 0 (n <= 0)
 を調べる。理論値は離散化した連鎖のもの（連立1次方程式と漸化式で厳密に求める）で、
 連続時間の値との差は刻みの偏りとして別に表示し、合否には使わない。

 (i)   tau = 0.5, 1, 1.2。定常の E X_n^2 と E[X_n X_{n-N}] を離散の厳密値と比べる。
       道は400本、時刻200まで捨て、その後の時間500を平均する。
 (ii)  負の対照。(i) の tau = 0.5 の E X^2 の推定値が、小さい遅れの近似の分散 1.0 と、
       遅れを無視した分散 0.5 の両方に合わないこと。
 (iii) tau = 1.7（b tau > pi/2）。0 から始めた道4000本の時刻 20, 40, 60 の E X^2 を、
       離散の厳密値 h * sum_{j<n} r_j^2 と比べ、推定値が時刻とともに増えること。

乱数: numpy default_rng。SeedSequence(s) を s = 901, 902, 903 の独立な種にし、条件ごとに spawn する。
標準誤差: 独立な道ごとの平均（(iii) は道ごとの値）の std(ddof=1)/sqrt(道の数)。
合否: (i)(iii) のすべての比較で、種ごとに |推定値 - 離散の厳密値| <= 4 SE、かつ SE <= 0.02 |厳密値|
      （(iii) は SE <= 0.05 |厳密値|）。
      (ii) は、種ごとに |推定値 - 1.0| > 4 SE かつ |推定値 - 0.5| > 4 SE。
      (iii) はさらに、種ごとに推定値が 20 < 40 < 60 の順に大きいこと。
失敗条件: 上のいずれかを満たさない比較が1つでもあれば不合格とし、非0で終了する。

図（合否の判定はしない例示）: fig09_paths.pdf（同じノイズで tau = 0, 1.2, 1.8）、
 fig09_var.pdf（定常分散と b tau。(i) の種901の推定値を点で入れる）、
 fig09_enso.pdf（dT = (T - T^3 - 0.75 T_{t-tau}) dt + 0.1 dW、tau = 1.4, 2.1）。
"""
import sys
import time
from pathlib import Path

import matplotlib
import numpy as np
import scipy

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

FIGS = Path(__file__).resolve().parent.parent / "figs"
SEEDS = [901, 902, 903]
H = 0.01
TAUS = [0.5, 1.0, 1.2]


def discrete_cov(N, h=H):
    """定常な c_k = E[X_n X_{n-k}] (k=0..N)。c_k = c_{k-1} - h c_{N-k+1}、2 c_N - h c_0 = 1。"""
    M = np.zeros((N + 1, N + 1))
    rhs = np.zeros(N + 1)
    for k in range(1, N + 1):
        M[k - 1, k] += 1.0
        M[k - 1, k - 1] -= 1.0
        M[k - 1, N - k + 1] += h
    M[N, N] += 2.0
    M[N, 0] -= h
    rhs[N] = 1.0
    return np.linalg.solve(M, rhs)


def discrete_second_moment(N, n, h=H):
    r = np.zeros(n)
    r[0] = 1.0
    for j in range(n - 1):
        r[j + 1] = r[j] - (h * r[j - N] if j >= N else 0.0)
    return h * np.cumsum(r**2)


def stationary_run(rng, N, M=400, burn=20000, keep=50000):
    buf = np.zeros((N + 1, M))
    x = np.zeros(M)
    s0 = np.zeros(M)
    s1 = np.zeros(M)
    sh = np.sqrt(H)
    for n in range(burn + keep):
        buf[n % (N + 1)] = x
        xd = buf[(n - N) % (N + 1)]  # X_{n-N}
        if n >= burn:
            s0 += x * x
            s1 += x * xd
        x = x - H * xd + sh * rng.standard_normal(M)
    return s0 / keep, s1 / keep


def growing_run(rng, N, times, M=4000):
    buf = np.zeros((N + 1, M))
    x = np.zeros(M)
    sh = np.sqrt(H)
    out = []
    marks = [int(round(t / H)) for t in times]
    for n in range(marks[-1]):
        buf[n % (N + 1)] = x
        x = x - H * buf[(n - N) % (N + 1)] + sh * rng.standard_normal(M)
        if n + 1 in marks:
            out.append(x * x)
    return out


def mean_se(v):
    return v.mean(), v.std(ddof=1) / np.sqrt(len(v))


def exact_var(c):
    return (1 + np.sin(c)) / (2 * np.cos(c))


def main():
    t0 = time.time()
    print("python", sys.version.split()[0], "numpy", np.__version__, "scipy", scipy.__version__)
    ok = True
    children = {s: np.random.SeedSequence(s).spawn(4) for s in SEEDS}
    points = []
    for i, tau in enumerate(TAUS):
        N = int(round(tau / H))
        c = discrete_cov(N)
        cont0 = exact_var(tau)
        print(f"(i) tau={tau}: 離散 c0={c[0]:.5f} cN={c[N]:.5f} / 連続 {cont0:.5f} 0.5 / 偏り {c[0]-cont0:+.5f} {c[N]-0.5:+.5f}")
        for s in SEEDS:
            v0, v1 = stationary_run(np.random.default_rng(children[s][i]), N)
            for name, v, target in [("EX2", v0, c[0]), ("cov_tau", v1, c[N])]:
                m, se = mean_se(v)
                passed = abs(m - target) <= 4 * se and se <= 0.02 * abs(target)
                ok &= passed
                print(f"   seed {s} {name}: {m:.5f} SE {se:.5f} z={(m-target)/se:+.2f} {'合格' if passed else '不合格'}")
            m, se = mean_se(v0)
            if s == SEEDS[0]:
                points.append((tau, m, se))
            if tau == 0.5:
                passed = abs(m - 1.0) > 4 * se and abs(m - 0.5) > 4 * se
                ok &= passed
                print(f"(ii) seed {s}: 1.0 との差 {(m-1.0)/se:+.0f} SE、0.5 との差 {(m-0.5)/se:+.0f} SE {'合格' if passed else '不合格'}")
    N = 170
    times = [20, 40, 60]
    exact = discrete_second_moment(N, int(round(times[-1] / H)))
    target = [exact[int(round(t / H)) - 1] for t in times]
    print("(iii) tau=1.7 離散の厳密値", " ".join(f"{v:.3f}" for v in target))
    for s in SEEDS:
        res = growing_run(np.random.default_rng(children[s][3]), N, times)
        ms = []
        for t, v, tg in zip(times, res, target):
            m, se = mean_se(v)
            ms.append(m)
            passed = abs(m - tg) <= 4 * se and se <= 0.05 * tg
            ok &= passed
            print(f"   seed {s} t={t}: {m:.3f} SE {se:.3f} z={(m-tg)/se:+.2f} {'合格' if passed else '不合格'}")
        inc = ms[0] < ms[1] < ms[2]
        ok &= inc
        print(f"   seed {s} 増加: {'合格' if inc else '不合格'}")
    figures(points)
    print(f"elapsed {time.time()-t0:.1f}s")
    print("総合:", "合格" if ok else "不合格")
    sys.exit(0 if ok else 1)


def path(xi, tau, f, x0=0.0, h=H):
    N = int(round(tau / h))
    n = len(xi)
    x = np.full(n + 1, x0)
    for k in range(n):
        xd = x[k - N] if k >= N else x0
        x[k + 1] = x[k] + h * f(x[k], xd) + xi[k]
    return x


def figures(points):
    FIGS.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 10, "font.family": "MS Mincho", "axes.unicode_minus": False,
                         "pdf.fonttype": 42})
    rng = np.random.default_rng(900)

    # 図1: 同じノイズで遅れを変えた3本の道
    n = int(40 / H)
    xi = np.sqrt(H) * rng.standard_normal(n)
    t = H * np.arange(n + 1)
    fig, axes = plt.subplots(3, 1, figsize=(6.3, 4.2), sharex=True)
    for ax, tau, label in zip(axes, [0.0, 1.2, 1.8],
                              ["遅れなし τ=0", "中くらいの遅れ τ=1.2", "大きい遅れ τ=1.8（不安定）"]):
        ax.plot(t, path(xi, tau, lambda x, d: -d), lw=0.8, color="#1F4E79")
        ax.set_title(label, fontsize=10, loc="left")
        ax.axhline(0, color="0.7", lw=0.5)
    axes[-1].set_xlabel("時刻 t")
    fig.tight_layout()
    fig.savefig(FIGS / "fig09_paths.pdf")
    plt.close(fig)

    # 図2: 定常分散と b tau
    fig, ax = plt.subplots(figsize=(6.0, 3.0))
    c = np.linspace(0, 1.45, 300)
    ax.plot(c, exact_var(c), color="#1F4E79", label="正しい値")
    c2 = np.linspace(0, 0.85, 200)
    ax.plot(c2, 1 / (2 * (1 - c2)), "--", color="#A12A2A", label="小さい遅れの近似")
    ax.errorbar([p[0] for p in points], [p[1] for p in points], yerr=[4 * p[2] for p in points],
                fmt="o", color="#2E6B30", ms=5, capsize=3, label="模擬実験（±4SE）")
    ax.axvline(np.pi / 2, color="0.5", lw=0.8, ls=":")
    ax.text(np.pi / 2 - 0.03, 3.4, "bτ=π/2", ha="right", fontsize=9)
    ax.set_xlim(0, 1.62)
    ax.set_ylim(0, 4.2)
    ax.set_xlabel("bτ（b=σ=1）")
    ax.set_ylabel("定常分散")
    ax.legend(loc="upper left", frameon=False)
    fig.tight_layout()
    fig.savefig(FIGS / "fig09_var.pdf")
    plt.close(fig)

    # 図3: 遅延振動子
    alpha, sig = 0.75, 0.1
    Ts = np.sqrt(1 - alpha)
    n = int(1100 / H)
    xi = sig * np.sqrt(H) * rng.standard_normal(n)
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.6), gridspec_kw={"width_ratios": [1.6, 1]})
    for tau, col, ls in [(1.4, "#1F4E79", "-"), (2.1, "#A12A2A", "--")]:
        x = path(xi, tau, lambda a, d: a - a**3 - alpha * d, x0=Ts)
        t = H * np.arange(n + 1)
        m = t <= 100
        axes[0].plot(t[m], x[m], lw=0.8, color=col, ls=ls, label=f"τ={tau}")
        y = x[int(100 / H):]
        y = y - y.mean()
        L = int(30 / H)
        F = np.fft.rfft(y, 2 * len(y))
        ac = np.fft.irfft(F * np.conj(F))[:L] / (y @ y)
        axes[1].plot(H * np.arange(L), ac, lw=1.0, color=col, ls=ls)
    axes[0].set_xlabel("時刻 t")
    axes[0].set_ylabel("T")
    axes[0].set_ylim(-1.4, 1.9)
    axes[0].legend(loc="upper right", ncol=2, frameon=False, fontsize=9)
    axes[1].set_xlabel("時間差")
    axes[1].set_title("自己相関", fontsize=10)
    axes[1].axhline(0, color="0.7", lw=0.5)
    fig.tight_layout()
    fig.savefig(FIGS / "fig09_enso.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
