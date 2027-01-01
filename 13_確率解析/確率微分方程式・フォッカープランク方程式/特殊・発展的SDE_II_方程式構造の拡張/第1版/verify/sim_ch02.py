"""第2章の数値実験：反射ブラウン運動の離散化（射影オイラー法とブラウン橋の最小値）。

目的：押し上げの総量の平均 E l_1 と、ドリフト -1 の定常平均を、離散化の厳密な値・連続の値と比べる。
理論値の出所：本文の離散化の節（スピッツァーの恒等式、ブラウン橋の最小値の命題）と定常分布の定理。

次の条件は、実行の前に決めて書いた。実行の後に変えない。
  シード: SeedSequence(20270102).spawn(3) の3個。独立に3回行う。
  記録：設計書 S7 7.1節の規格（SeedSequence(20261223, spawn_key=(分野番号, 実験番号)) と
  12_データ分析/simulation_lab/ への配置）とは違う。simulation_lab はまだないのでコードは冊の verify/ に置き、
  本文の表はこのシードで得た値なので、シードは後から取り替えない。
  反復数: 各量につき 200000 本。
  実験A (b=0, sigma=1, X_0=0, T=1):
    射影オイラー法 h=0.04, 0.01, 0.0025 の E l_1 を、離散の厳密値 sqrt(h/(2 pi)) sum_{k<=1/h} k^(-1/2) と比べる。
    ブラウン橋の最小値を使う方法 (h=0.04) の E l_1 を、連続の値 sqrt(2/pi) と比べる。
  実験B (ドリフト -1, sigma=1):
    射影オイラー法 h=0.01, X_0=0, T=8 の E X_T を、離散の厳密値 sum_{k<=800} E S_k^+/k と比べる。
    ブラウン橋の方法 h=0.1, T=2, X_0 ~ Exp(率2) の E X_T を 1/2 と比べる。
  合格: すべての比較で |推定 - 理論| <= 4 SE、かつ SE <= 0.002。
  負の対照（棄却されなければ不合格）:
    (N1) 「射影オイラー法 h=0.01 の E l_1 は sqrt(2/pi) に合う」
    (N2) 「射影オイラー法 h=0.01 の定常平均は 1/2 に合う」
    それぞれ |推定 - 主張の値| > 4 SE となること。
  出力: 同じフォルダの sim_ch02_out.txt と ../figs/ch02_sim.pdf。
"""
import concurrent.futures
import math
import pathlib
import platform
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
N = 200_000
SEEDS = np.random.SeedSequence(20270102).spawn(3)
HS = [0.04, 0.01, 0.0025]
CONT = math.sqrt(2 / math.pi)


def exact_proj(h):
    n = round(1 / h)
    return math.sqrt(h / (2 * math.pi)) * sum(k ** -0.5 for k in range(1, n + 1))


def exact_drift(h, n, mu=1.0):
    """S_k ~ N(-mu k h, k h) のとき sum_{k<=n} E S_k^+ / k。"""
    s = 0.0
    for k in range(1, n + 1):
        m, sd = -mu * k * h, math.sqrt(k * h)
        z = m / sd
        pdf = math.exp(-z * z / 2) / math.sqrt(2 * math.pi)
        cdf = 0.5 * math.erfc(-z / math.sqrt(2))
        s += (sd * pdf + m * cdf) / k
    return s


def projection(rng, h, n, drift):
    x = np.zeros(N)
    ell = np.zeros(N)
    sh = math.sqrt(h)
    for _ in range(n):
        x += drift * h + sh * rng.standard_normal(N)
        push = np.maximum(-x, 0.0)
        ell += push
        x += push
    return x, ell


def bridge(rng, h, n, drift, x0):
    """y は刻みの点で厳密、刻みの間の最小値はブラウン橋の分布から作る。"""
    y = x0.copy()
    ell = np.zeros(N)
    sh = math.sqrt(h)
    for _ in range(n):
        c = y + drift * h + sh * rng.standard_normal(N)
        u = 1.0 - rng.random(N)  # (0,1]
        m = 0.5 * (y + c - np.sqrt((y - c) ** 2 - 2 * h * np.log(u)))
        np.maximum(ell, -m, out=ell)
        y = c
    return y + ell, ell


def stat(a):
    return float(a.mean()), float(a.std(ddof=1) / math.sqrt(a.size))


def one(i):
    rng = np.random.default_rng(SEEDS[i])
    res = []
    for h in HS:
        _, ell = projection(rng, h, round(1 / h), 0.0)
        res.append((f"A projection h={h}", *stat(ell), exact_proj(h)))
        if h == 0.01:
            neg1 = stat(ell)
    _, ell = bridge(rng, 0.04, 25, 0.0, np.zeros(N))
    res.append(("A bridge h=0.04", *stat(ell), CONT))
    x, _ = projection(rng, 0.01, 800, -1.0)
    res.append(("B projection h=0.01 T=8", *stat(x), exact_drift(0.01, 800)))
    neg2 = stat(x)
    x0 = rng.exponential(0.5, N)
    x, _ = bridge(rng, 0.1, 20, -1.0, x0)
    res.append(("B bridge h=0.1 T=2 from Exp(2)", *stat(x), 0.5))
    return res, neg1, neg2


def main():
    lines = [f"python {platform.python_version()} numpy {np.__version__}",
             f"seed 20270102 spawn 3, N={N} per seed"]
    ok = True
    with concurrent.futures.ProcessPoolExecutor(max_workers=3) as ex:
        out = list(ex.map(one, range(3)))
    for i, (res, neg1, neg2) in enumerate(out):
        lines.append(f"-- seed {i}")
        for name, est, se, th in res:
            z = (est - th) / se
            good = abs(z) <= 4 and se <= 0.002
            ok &= good
            lines.append(f"{name}: est={est:.5f} se={se:.5f} theory={th:.5f} z={z:+.2f} {'OK' if good else 'NG'}")
        for name, (est, se), claim in (("N1", neg1, CONT), ("N2", neg2, 0.5)):
            z = (est - claim) / se
            rej = abs(z) > 4
            ok &= rej
            lines.append(f"negative {name}: est={est:.5f} claim={claim:.5f} z={z:+.1f} {'rejected' if rej else 'NOT rejected'}")
    lines.append("RESULT: " + ("PASS" if ok else "FAIL"))
    text = "\n".join(lines) + "\n"
    (HERE / "sim_ch02_out.txt").write_text(text, encoding="utf-8")
    print(text)
    figure(out)
    return 0 if ok else 1


def figure(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    hs = np.array([0.0025 * 2 ** (j / 4) for j in range(0, 21)])
    hs = np.array([1 / round(1 / h) for h in hs])
    bias = [CONT - exact_proj(h) for h in hs]
    approx = [1.4603545088 / math.sqrt(2 * math.pi) * math.sqrt(h) for h in hs]
    plt.rcParams.update({"font.size": 10, "pdf.fonttype": 42,
                         "font.family": ["Yu Gothic", "MS Gothic"], "axes.unicode_minus": False})
    fig, ax = plt.subplots(figsize=(5.6, 3.2))
    ax.loglog(hs, approx, "--", color="0.5", label=r"主要項 $0.5826\sqrt{h}$")
    ax.loglog(hs, bias, "-", color="#1F4E79", label="離散の厳密な偏り")
    for j, h in enumerate(HS):
        for i, (res, _, _) in enumerate(out):
            _, est, se, _ = res[j]
            ax.errorbar(h * (1 + 0.06 * (i - 1)), CONT - est, yerr=4 * se, fmt="o", ms=3, color="#A12A2A",
                        capsize=2, label="実験（±4 SE）" if (i == 0 and j == 0) else None)
    ax.set_xlabel("刻み幅 $h$")
    ax.set_ylabel(r"$\sqrt{2/\pi}-E\,\ell_1$（射影オイラー法）")
    ax.legend(frameon=False, loc="upper left")
    ax.grid(True, which="both", lw=0.3, alpha=0.5)
    fig.tight_layout()
    figs = HERE.parent / "figs"
    figs.mkdir(exist_ok=True)
    fig.savefig(figs / "ch02_sim.pdf", metadata={"CreationDate": None})


if __name__ == "__main__":
    sys.exit(main())
