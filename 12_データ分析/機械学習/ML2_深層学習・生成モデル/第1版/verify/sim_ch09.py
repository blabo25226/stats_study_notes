"""第9章の数値実験（正規化フロー）。実行: python sim_ch09.py

実行の前に決めた内容（結果を見て変えない）。乱数は SeedSequence(20270102) から3系列。

(ア) 流れに沿った対数密度。x(0) ~ N(0, I_2)、t=1、4次のルンゲ・クッタ法で 200 分割。
     線形 v(x)=Ax。理論: x(1) ~ N(0, e^A e^{A^T})。
       合否: 各系列 1000 点で |ODE の log p - 正規分布の log p| の最大 <= 1e-8。
     非線形 v(x)=(0.8 tanh x1 + sin x2, 0.5 sin x1 - 0.6 tanh x2)。
       合否: 格子 [-9,9]^2（刻み 0.06）で ODE を逆向きに解いて得た p_1 の和×面積が、1 との差 1e-4 以下。
       失敗するはずの対照: 発散の積分を落とした値は、同じ和が 1 と 0.01 より大きく違う。
     （(ア) は乱数を使うのは線形の検査点だけ。）
(イ) データ: (N(-2, 0.5^2) + N(2, 0.5^2))/2、学習 2000 点、評価 20000 点。系列ごとに別の標本。
     モデル: S(x) = b + c x + sum_{j=1}^{10} w_j sigmoid((x - m_j)/h_j)（w_j >= 0, c > 0）、
             p(x) = phi(S(x)) S'(x)。生成の向き T = S^{-1}。最尤法（L-BFGS-B、数値微分は使わず解析的な勾配）。
     制限: T の傾きの上限 L_max。c = 1/L_max + exp(theta) で実現する（L_max = なし, 10, 4）。
     すき間 (-1, 1)。pi = min(モデルの P(X<=-1), P(X>=1))、q = Phi^{-1}(1-pi)、
     L = [-q, q] での T の傾きの最大値（細かい格子で計算）。下界 Phi(q) - Phi(q - 2/L)。
     合否: (i) 全系列・全設定で、密度を数値積分したすき間の確率 >= 下界 - 1e-6。
           (ii) 数値積分の値と Phi(S(1)) - Phi(S(-1)) の差 <= 1e-6、全積分と 1 の差 <= 1e-4。
           (iii) 3系列すべてで、すき間の確率が L_max=4 > L_max=10 >= なし（10 と「なし」は 0.001 までの逆転を許す）。
     評価用の標本で、平均対数尤度の差（制限なし - 制限あり）と、対応のある差の標準誤差を出す。
(ウ) 負の対照: (イ) の学習データで、log S'(x) の項を落とした sum log phi(S(x_i)) を最大にする（制限なし）。
     合否（落とし穴が再現できたら合格）: 3系列すべてで、[-10,10] での phi(S(x)) の積分が 1 と 0.5 より大きく違い、
     その目的関数の平均値が、(イ) の制限なしモデルの平均対数尤度より大きい。
     失敗条件: 上のどれかが外れること。外れても乱数の種と基準は変えない。

出力は sim_ch09_output.txt と ../figs/ch09_gap.pdf。

1回目の実行の後に直した点（乱数の種、モデル、基準、合否は変えていない）。
  評価の対数密度を exp してから log をとっていたため、値が 0 に丸められて -inf になる点があった。
  対数のまま計算する式に直した。実行が長かったので、3系列を別々のプロセスで並列にした。
"""
import os

os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "1"

import pathlib
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy
from scipy.linalg import expm
from scipy.optimize import minimize
from scipy.special import expit, ndtr, ndtri

HERE = pathlib.Path(__file__).resolve().parent
LINES, FAILS = [], []


def say(s):
    print(s)
    LINES.append(s)


def check(name, ok):
    say(f"  [{'OK' if ok else 'NG'}] {name}")
    if not ok:
        FAILS.append(name)


# ---------- (ア) ----------
A = np.array([[0.3, -1.0], [0.6, -0.5]])


def v_lin(x):
    return x @ A.T, np.full(len(x), np.trace(A))


def v_non(x):
    x1, x2 = x[:, 0], x[:, 1]
    v = np.stack([0.8 * np.tanh(x1) + np.sin(x2), 0.5 * np.sin(x1) - 0.6 * np.tanh(x2)], axis=1)
    div = 0.8 / np.cosh(x1) ** 2 - 0.6 / np.cosh(x2) ** 2
    return v, div


def rk4(field, x, t0, t1, steps=200):
    """x と、発散の積分 int_{t0}^{t1} div v dt を同時に解く。"""
    h = (t1 - t0) / steps
    acc = np.zeros(len(x))
    for _ in range(steps):
        k1, d1 = field(x)
        k2, d2 = field(x + 0.5 * h * k1)
        k3, d3 = field(x + 0.5 * h * k2)
        k4, d4 = field(x + h * k3)
        x = x + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6
        acc += h * (d1 + 2 * d2 + 2 * d3 + d4) / 6
    return x, acc


def logn(z):
    return -0.5 * np.sum(z ** 2, axis=1) - 0.5 * z.shape[1] * np.log(2 * np.pi)


def part_a(rngs):
    say("(ア) 流れに沿った対数密度")
    M = expm(A)
    cov = M @ M.T
    for i, rng in enumerate(rngs):
        x0 = rng.standard_normal((1000, 2))
        x1, acc = rk4(v_lin, x0, 0.0, 1.0)
        lp = logn(x0) - acc
        exact = (-0.5 * np.sum(x1 * np.linalg.solve(cov, x1.T).T, axis=1)
                 - np.log(2 * np.pi) - 0.5 * np.log(np.linalg.det(cov)))
        err = np.max(np.abs(lp - exact))
        say(f"  系列{i}: 線形の場合の最大誤差 {err:.2e}")
        check(f"linear seed{i}", err <= 1e-8)
    g = np.arange(-9, 9 + 1e-9, 0.06)
    X = np.stack(np.meshgrid(g, g), axis=-1).reshape(-1, 2)
    x0, acc = rk4(v_non, X, 1.0, 0.0)   # acc = int_1^0 div = -int_0^1 div
    area = 0.06 ** 2
    total = np.sum(np.exp(logn(x0) + acc)) * area
    nodiv = np.sum(np.exp(logn(x0))) * area
    say(f"  非線形: 全積分 {total:.6f}、発散を落とした場合 {nodiv:.6f}")
    check("nonlinear total mass", abs(total - 1) <= 1e-4)
    check("negative control without divergence", abs(nodiv - 1) > 0.01)


# ---------- (イ)(ウ) ----------
K = 10


def unpack(th, floor):
    b = th[0]
    c = floor + np.exp(th[1])
    w = np.exp(th[2:2 + K])
    m = th[2 + K:2 + 2 * K]
    h = np.exp(th[2 + 2 * K:])
    return b, c, w, m, h


def S_and_dS(x, th, floor):
    b, c, w, m, h = unpack(th, floor)
    u = (x[:, None] - m) / h
    s = expit(u)
    return b + c * x + s @ w, c + (s * (1 - s)) @ (w / h)


def nll(th, x, floor, jac=True):
    """平均の負の対数尤度（jac=False なら log S' の項を落とす）と、その勾配。"""
    b, c, w, m, h = unpack(th, floor)
    n = len(x)
    u = (x[:, None] - m) / h
    s = expit(u)
    ds = s * (1 - s)
    S = b + c * x + s @ w
    dS = c + ds @ (w / h)
    val = np.mean(0.5 * S ** 2) + 0.5 * np.log(2 * np.pi)
    gS = S / n                      # d val / d S_i
    gD = np.zeros(n)                # d val / d S'_i
    if jac:
        val -= np.mean(np.log(dS))
        gD = -1.0 / (n * dS)
    dds = ds * (1 - 2 * s)
    g = np.empty_like(th)
    g[0] = gS.sum()
    g[1] = (gS @ x + gD.sum()) * np.exp(th[1])
    g[2:2 + K] = (gS @ s + gD @ (ds / h)) * w
    g[2 + K:2 + 2 * K] = -(gS @ (ds * (w / h)) + gD @ (dds * (w / h ** 2)))
    g[2 + 2 * K:] = -(gS @ (ds * u * w) + gD @ ((dds * u + ds) * (w / h)))
    return val, g


def fit(x, floor, jac=True):
    m0 = np.quantile(x, (np.arange(K) + 0.5) / K)
    th0 = np.concatenate([[-1.0], [np.log(0.3)], np.full(K, np.log(0.2)), m0, np.full(K, np.log(0.5))])
    bounds = ([(-30, 30), (-12, 5)] + [(-12, 5)] * K + [(-8, 8)] * K + [(-4, 4)] * K)
    r = minimize(nll, th0, args=(x, floor, jac), jac=True, method="L-BFGS-B", bounds=bounds,
                 options={"maxiter": 4000, "maxfun": 20000, "ftol": 1e-12, "gtol": 1e-8})
    return r


def density(x, th, floor):
    S, dS = S_and_dS(x, th, floor)
    return np.exp(-0.5 * S ** 2) / np.sqrt(2 * np.pi) * dS


def log_density(x, th, floor):
    S, dS = S_and_dS(x, th, floor)
    return -0.5 * S ** 2 - 0.5 * np.log(2 * np.pi) + np.log(dS)


def simpson(f, a, b, n):
    x = np.linspace(a, b, 2 * n + 1)
    y = f(x)
    return (b - a) / (6 * n) * (y[0] + y[-1] + 4 * y[1::2].sum() + 2 * y[2:-1:2].sum())


def inv_S(z, th, floor):
    lo, hi = -1e7, 1e7
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if S_and_dS(np.array([mid]), th, floor)[0][0] < z:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def total_mass(th, floor):
    f = lambda x: density(x, th, floor)
    lo, hi = inv_S(-8, th, floor), inv_S(8, th, floor)
    edges = [lo] + [e for e in (-1000, -100, -20, -8, 8, 20, 100, 1000) if lo < e < hi] + [hi]
    return sum(simpson(f, a, b, 4000) for a, b in zip(edges[:-1], edges[1:]))


def mixture(rng, n):
    return rng.choice([-2.0, 2.0], size=n) + 0.5 * rng.standard_normal(n)


def one_series(args):
    i, seedseq = args
    LINES.clear()
    FAILS.clear()
    rng = np.random.default_rng(seedseq)
    # (ア) が先に同じ系列から 2000 個の正規乱数を使うので、同じだけ進める
    rng.standard_normal((1000, 2))
    fig_data = None
    if True:
        x = mixture(rng, 2000)
        xt = mixture(rng, 20000)
        gaps, lls, keep = {}, {}, {}
        for lab, lmax in (("none", None), ("10", 10.0), ("4", 4.0)):
            floor = 0.0 if lmax is None else 1.0 / lmax
            r = fit(x, floor)
            th = r.x
            gap = simpson(lambda t: density(t, th, floor), -1, 1, 4000)
            S1 = S_and_dS(np.array([-1.0, 1.0]), th, floor)[0]
            cdf_gap = ndtr(S1[1]) - ndtr(S1[0])
            pi = min(ndtr(S1[0]), 1 - ndtr(S1[1]))
            q = ndtri(1 - pi)
            xa, xb = inv_S(-q, th, floor), inv_S(q, th, floor)
            grid = np.linspace(xa, xb, 400001)
            L = 1.0 / S_and_dS(grid, th, floor)[1].min()
            bound = ndtr(q) - ndtr(q - 2.0 / L)
            mass = total_mass(th, floor)
            test = log_density(xt, th, floor)
            gaps[lab], lls[lab], keep[lab] = gap, test, (th, floor)
            say(f"  系列{i} L_max={lab}: 反復{r.nit} 学習平均対数尤度 {-r.fun:.4f} 評価 {test.mean():.4f} "
                f"すき間 {gap:.4f} pi {pi:.4f} q {q:.3f} L {L:.2f} 下界 {bound:.5f} 全積分 {mass:.6f}")
            check(f"bound seed{i} {lab}", gap >= bound - 1e-6)
            check(f"integral seed{i} {lab}", abs(gap - cdf_gap) <= 1e-6 and abs(mass - 1) <= 1e-4)
            if lmax is not None:
                check(f"slope limit seed{i} {lab}", L <= lmax + 1e-9)
        for lab in ("10", "4"):
            d = lls["none"] - lls[lab]
            say(f"  系列{i}: 評価の平均対数尤度の差（なし - {lab}） {d.mean():.5f} (SE {d.std(ddof=1) / np.sqrt(len(d)):.5f})")
        check(f"gap order seed{i}", gaps["4"] > gaps["10"] and gaps["10"] >= gaps["none"] - 0.001)

        r = fit(x, 0.0, jac=False)
        S = lambda t: S_and_dS(t, r.x, 0.0)[0]
        bad = simpson(lambda t: np.exp(-0.5 * S(t) ** 2) / np.sqrt(2 * np.pi), -10, 10, 20000)
        proper = -fit(x, 0.0).fun
        say(f"(ウ) 系列{i}: log S' を落とした目的の平均値 {-r.fun:.4f}（正しいモデルの平均対数尤度 {proper:.4f}）、"
            f"[-10,10] の積分 {bad:.4f}")
        check(f"negative control seed{i}", abs(bad - 1) > 0.5 and -r.fun > proper)
        if i == 0:
            fig_data = (x, keep)
    return list(LINES), list(FAILS), fig_data


def figure(fig_data):
    x, keep = fig_data
    t = np.linspace(-4, 4, 1601)
    fig, ax = plt.subplots(1, 2, figsize=(8.0, 2.8))
    ax[0].hist(x, bins=60, range=(-4, 4), density=True, color="0.82")
    styles = {"none": ("#1F4E79", "-", "no limit"), "10": ("#2E6B30", "--", r"$L_{\max}=10$"),
              "4": ("#A12A2A", ":", r"$L_{\max}=4$")}
    for lab, (col, ls, name) in styles.items():
        th, floor = keep[lab]
        ax[0].plot(t, density(t, th, floor), color=col, ls=ls, lw=1.6, label=name)
        z = np.linspace(-2.5, 2.5, 801)
        xs = np.linspace(-6, 6, 24001)
        ax[1].plot(z, np.interp(z, S_and_dS(xs, th, floor)[0], xs), color=col, ls=ls, lw=1.6)
    ax[0].axvspan(-1, 1, color="#B35C00", alpha=0.12)
    ax[0].set_xlabel(r"$x$")
    ax[0].set_ylabel("density")
    ax[0].legend(frameon=False, fontsize=8)
    ax[1].axhspan(-1, 1, color="#B35C00", alpha=0.12)
    ax[1].set_xlabel(r"$z$")
    ax[1].set_ylabel(r"$x=T(z)$")
    ax[1].set_ylim(-4, 4)
    fig.tight_layout()
    out = HERE.parent / "figs" / "ch09_gap.pdf"
    fig.savefig(out, metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    start = time.time()
    say(f"Python {platform.python_version()}, NumPy {np.__version__}, SciPy {scipy.__version__}")
    seeds = np.random.SeedSequence(20270102).spawn(3)
    part_a([np.random.default_rng(s) for s in seeds])
    say("(イ) 単調な関数の最尤法と、すき間の確率")
    with ProcessPoolExecutor(max_workers=3) as ex:
        results = list(ex.map(one_series, list(enumerate(seeds))))
    for lines, fails, _ in results:
        for line in lines:
            print(line)
        LINES.extend(lines)
        FAILS.extend(fails)
    figure(results[0][2])
    say(f"不合格: {len(FAILS)} {FAILS}")
    (HERE / "sim_ch09_output.txt").write_text("\n".join(LINES) + "\n", encoding="utf-8")
    print(f"time {time.time() - start:.1f}s")
    sys.exit(1 if FAILS else 0)
