"""第5章の数値実験と、数値で描く図。

モデル
  N 本の矢印 s_i = ±1 と、長さ L の直線を走る N/2 個の粒子。エネルギーは
    H = (粒子の運動エネルギー K) - J N m^4 / 4,   m = (s_1 + ... + s_N) / N。
  J = 1 とおく。全エネルギー E = N e を止めたミクロカノニカル分布では、粒子の運動量を
  積分すると、上向きの矢印が k 本の配置の重みは K_k^(aN-1)（a = 1/4、
  K_k = E + N m_k^4 / 4 > 0、m_k = 2k/N - 1）に比例する。
  連鎖：矢印を1本、等確率で選んで向きを変える提案をし、重みの比の小さいほうと1の
  最小値の確率で受け入れる（K <= 0 になる提案は棄却）。重みは k だけで決まるので、
  k の連鎖だけを追う。
  量：逆温度 beta_N = d log Omega_N / dE = (aN-1) <1/K>。

計算の前に決めたこと（実行した後で変えない）
  N = 400。e = -0.02, 0.00, 0.01 の3点。乱数の種は 20261501, 20261502, 20261503
  （順に3点に使う）。numpy.random.default_rng。
  各点で独立な連鎖 R = 64 本。出発点は k = N（全部上向き）。
  はじめの 20000 ステップを捨て、続く 200000 ステップで (aN-1)/K の時間平均をとる。
  標準誤差：64 本の連鎖ごとの値の標準偏差 / sqrt(64)。
  合否：3点すべてで、有限の N の厳密な和（k = 0..N）から標準誤差の4倍以内。
  失敗の例（合否に使わない）：e = 0.01 で、出発点を k = N/2（m = 0）にする。
  種は 20261504。

計算の後に加えたこと（上の設定、基準、種は変えていない）
  合否の基準の4倍は、品質基準の3個の比較での約3.1倍より緩い。3倍でも合格することと、
  標準誤差が値の2%以下（分解能の条件）であることを、追加で確かめて表示する。
  種を1つずつ手で割り当てるのは、今の規約（SeedSequence の spawn）と違うが、
  結果を再現できるように変えない。
  失敗の例の平均が、本文の値 4.89 と合うことを確かめる。
"""
import math
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

A = 0.25
N = 400
R = 64
BURN = 20000
STEPS = 200000
ENERGIES = [-0.02, 0.00, 0.01]
SEEDS = [20261501, 20261502, 20261503]
FAIL_SEED = 20261504
FIGDIR = pathlib.Path(__file__).resolve().parent.parent / "figs"


def log_binom(n):
    return np.array([math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)
                     for k in range(n + 1)])


def kinetic(n, e):
    m = 2 * np.arange(n + 1) / n - 1
    return n * e + n * m ** 4 / 4


def exact_beta(n, e):
    K = kinetic(n, e)
    ok = K > 0
    lw = log_binom(n)[ok] + (A * n - 1) * np.log(K[ok])
    w = np.exp(lw - lw.max())
    return (A * n - 1) * np.sum(w / K[ok]) / np.sum(w)


def run(e, seed, k0):
    rng = np.random.default_rng(seed)
    K = kinetic(N, e)
    ok = K > 0
    logw = np.full(N + 1, -np.inf)
    logw[ok] = (A * N - 1) * np.log(K[ok])
    # 受け入れ確率の表（添字は現在の k）
    up = np.zeros(N + 1)
    down = np.zeros(N + 1)
    for k in range(N + 1):
        if not ok[k]:
            continue
        if k < N and ok[k + 1]:
            up[k] = min(1.0, math.exp(logw[k + 1] - logw[k])) * (N - k) / N
        if k > 0 and ok[k - 1]:
            down[k] = min(1.0, math.exp(logw[k - 1] - logw[k])) * k / N
    val = np.where(ok, (A * N - 1) / np.where(ok, K, 1.0), np.nan)
    k = np.full(R, k0, dtype=np.int64)
    total = np.zeros(R)
    for t in range(BURN + STEPS):
        u = rng.random(R)
        pu, pd = up[k], down[k]
        k = k + (u < pu) - ((u >= pu) & (u < pu + pd))
        if t >= BURN:
            total += val[k]
    return total / STEPS


def h(m):
    p = (1 + m) / 2
    q = np.clip((1 - m) / 2, 1e-300, 1)
    return -p * np.log(p) - q * np.log(q)


def sbar(e):
    m = np.linspace(0, 1, 200001)
    k = e + m ** 4 / 4
    v = np.where(k > 0, h(m) + A * np.log(np.where(k > 0, k, 1)), -np.inf)
    i = int(np.argmax(v))
    return v[i], m[i]


def finite_canonical(n, T):
    """温度 T（J/k_B 単位）の有限の N の、1本あたりのエネルギー"""
    m = 2 * np.arange(n + 1) / n - 1
    lw = log_binom(n) + n * m ** 4 / (4 * T)
    w = np.exp(lw - lw.max())
    return A * T - np.sum(w * m ** 4 / 4) / np.sum(w)


def figures():
    FIGDIR.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family": "Yu Gothic", "mathtext.fontset": "cm", "font.size": 9,
                         "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
    # 転移点
    m = np.linspace(1e-4, 1 - 1e-12, 2000001)
    b = 4 * (math.log(2) - h(m)) / m ** 4
    i = int(np.argmin(b))
    bt, mt = b[i], m[i]
    e_hi = A / bt
    e_lo = e_hi - mt ** 4 / 4
    phi_t = -A * math.log(bt) + A * math.log(A) - A + math.log(2)

    es = np.linspace(-0.2, 0.16, 721)
    vals = [sbar(e) for e in es]
    sv = np.array([v[0] for v in vals])
    mv = np.array([v[1] for v in vals])
    rate = phi_t + bt * es - sv

    fig, axes = plt.subplots(1, 2, figsize=(6.7, 2.7))
    ax = axes[0]
    ax.plot(es, rate, color="#1F4E79", lw=1.5)
    ax.plot([e_lo, e_hi], [0, 0], "o-", color="#B35C00", lw=1.2, ms=4)
    ax.set_xlabel("1本あたりのエネルギー $e/J$")
    ax.set_ylabel(r"$I_{\beta_t}(e)$")
    ax.set_ylim(-0.01, 0.12)
    ax.set_title(r"(a) 転移の逆温度でのレート関数", fontsize=9)

    # (b) 温度とエネルギー
    ax = axes[1]
    Tmicro = np.where(mv > 0, 0.0, es / A)
    nz = mv > 0
    Tmicro[nz] = (es[nz] + mv[nz] ** 4 / 4) / A
    jump = int(np.argmax(~nz))
    ax.plot(es[:jump], Tmicro[:jump], color="#1F4E79", lw=1.8, label="ミクロカノニカル")
    ax.plot(es[jump:], Tmicro[jump:], color="#1F4E79", lw=1.8)
    lo = es[es <= e_lo]
    Tlo = np.array([(e + sbar(e)[1] ** 4 / 4) / A for e in lo])
    hi = es[es >= e_hi]
    ax.plot(np.r_[lo, e_lo, e_hi, hi], np.r_[Tlo, 1 / bt, 1 / bt, hi / A], "--",
            color="#B35C00", lw=1.2, label="カノニカル")
    ax.set_xlabel("1本あたりのエネルギー $e/J$")
    ax.set_ylabel("温度 $k_BT/J$")
    ax.set_title("(b) 温度とエネルギーの関係", fontsize=9)
    ax.legend(frameon=False, fontsize=7, loc="upper left")
    ax.set_ylim(0.05, 0.72)
    fig.tight_layout()
    fig.savefig(FIGDIR / "ch05_curves.pdf", metadata={"CreationDate": None})

    # 有限の N
    fig, ax = plt.subplots(figsize=(4.6, 2.7))
    Ts = np.linspace(0.30, 0.43, 521)
    for n, c, ls in [(20, "#9bb7d4", "-"), (100, "#4f7faa", "-"), (1000, "#1F4E79", "-")]:
        ax.plot(Ts, [finite_canonical(n, T) for T in Ts], ls, color=c, lw=1.3, label=f"$N={n}$")
    Tl = Ts[Ts < 1 / bt]
    mm = []
    for T in Tl:
        v = h(m[::20]) + m[::20] ** 4 / (4 * T)
        mm.append(m[::20][int(np.argmax(v))])
    Th = Ts[Ts > 1 / bt]
    ax.plot(Tl, A * Tl - np.array(mm) ** 4 / 4, "--", color="#B35C00", lw=1.3, label=r"$N\to\infty$")
    ax.plot(Th, A * Th, "--", color="#B35C00", lw=1.3)
    ax.plot([1 / bt, 1 / bt], [e_lo, e_hi], ":", color="#B35C00", lw=1)
    ax.set_xlabel("温度 $k_BT/J$")
    ax.set_ylabel(r"$\langle E\rangle/(NJ)$")
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(FIGDIR / "ch05_finite.pdf", metadata={"CreationDate": None})


def main():
    print("python", sys.version.split()[0], "numpy", np.__version__, "matplotlib", matplotlib.__version__)
    figures()
    ok = extra = True
    rows = []
    for e, seed in zip(ENERGIES, SEEDS):
        vals = run(e, seed, N)
        mean = vals.mean()
        se = vals.std(ddof=1) / math.sqrt(R)
        ex = exact_beta(N, e)
        limit = A / (e + sbar(e)[1] ** 4 / 4)
        z = (mean - ex) / se
        ok &= abs(z) <= 4
        extra &= abs(z) <= 3 and se <= 0.02 * abs(ex)
        print(f"e={e:+.2f} seed={seed} MC={mean:.5f} SE={se:.5f} exact={ex:.5f} z={z:+.2f} limit={limit:.4f}")
        rows.append(f"${e:.2f}$ & ${mean:.4f}\\pm{se:.4f}$ & ${ex:.4f}$ & ${limit:.4f}$ \\\\")
    vals = run(0.01, FAIL_SEED, N // 2)
    fmean = vals.mean()
    print(f"failure example e=+0.01 start m=0: MC={fmean:.3f} exact={exact_beta(N, 0.01):.4f}")
    (FIGDIR / "ch05_table.tex").write_text("\n".join(rows) + "\n\\bottomrule\n", encoding="utf-8")
    text_ok = abs(fmean - 4.89) < 0.005
    print("3SE and resolution:", extra, " text value 4.89:", text_ok)
    ok = ok and extra and text_ok
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
