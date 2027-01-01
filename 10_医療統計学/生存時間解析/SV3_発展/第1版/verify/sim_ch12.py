"""SV3 第12章の数値実験（SV1 第3章の従属打ち切りの実験の続き）。

実行前に固定した計画（結果を見た後で変えない）
  人数 n=1000、反復 R=2000、シード 20270102 と 20270103 の2つ。時点 t0=5。
  データA（潜在の共変量 L で従属）: L は確率1/2で0か1。T|L は率 0.1/0.4 の指数分布。
      C|L は L=0 なら打ち切りなし、L=1 なら率 0.3 の指数分布。L を与えると T と C は独立。
      推定: KM、L を使う IPCW（L の層ごとの KM を層の割合で平均。SV1 定理4.18 を層内で使う）。
  データB（クレイトン、theta=2）: S(s,t)=(S_T^-2+S_C^-2-1)^(-1/2)、S_T=exp(-0.2s)、S_C=exp(-0.1t)。
      推定: KM、クレイトン theta=2（正しい）、theta=0.5、theta=6（誤り）。
  データC（負の対照、独立打ち切り）: S_T=exp(-0.2s)、S_C=exp(-0.1t)。
      推定: KM、クレイトン theta=2（独立なのに従属を仮定する）。
  理論の行き先 L*: 下の limits() で数値積分する（データに依存しない）。
  合格の基準: 全ての組で |平均 - L*| <= 3*MCSE + 0.002。
  失敗の条件: 行き先が真値と違う組（偏るはずの組）で |平均 - 真値| <= 3*MCSE なら失敗。
      行き先が真値と同じ組で合格基準を外れたら失敗。1つでも失敗なら非0で終わる。
  1回の実行で2シードとも走らせる。不合格なら本文にそのまま書く。
"""
import math
import pathlib
import sys

import numpy as np
from scipy.integrate import quad

N, R, T0 = 1000, 2000, 5.0
SEEDS = (20270102, 20270103)
A_T, A_C = 0.2, 0.1  # データB・Cの周辺の率
HERE = pathlib.Path(__file__).resolve().parent


def gen_a(rng):
    L = rng.integers(0, 2, size=(R, N))
    T = rng.exponential(size=(R, N)) / np.where(L == 1, 0.4, 0.1)
    C = np.where(L == 1, rng.exponential(size=(R, N)) / 0.3, np.inf)
    return T, C, L


def gen_b(rng, theta=2.0):
    # 共通のガンマ因子（分散 theta）から作る（SV3 定理5.15 の構成）
    Z = rng.gamma(1.0 / theta, theta, size=(R, N))
    U = (1 + theta * rng.exponential(size=(R, N)) / Z) ** (-1 / theta)
    V = (1 + theta * rng.exponential(size=(R, N)) / Z) ** (-1 / theta)
    return -np.log(U) / A_T, -np.log(V) / A_C


def gen_c(rng):
    return rng.exponential(size=(R, N)) / A_T, rng.exponential(size=(R, N)) / A_C


def km_and_sums(T, C, theta_list):
    """各反復の KM(T0) と、クレイトンの差し込み推定値を返す。"""
    X = np.minimum(T, C)
    D = T <= C
    order = np.argsort(X, axis=1)
    X = np.take_along_axis(X, order, 1)
    D = np.take_along_axis(D, order, 1)
    at_risk = N - np.arange(N)  # X の i 番目（0始まり）で観察中の人数
    ev = D & (X <= T0)
    km = np.prod(np.where(ev, 1 - 1.0 / at_risk, 1.0), axis=1)
    out = [km]
    for th in theta_list:
        pim = at_risk / N  # pi_hat(X-)
        H = np.sum(np.where(ev, pim ** (-th - 1), 0.0), axis=1) / N
        out.append((1 + th * H) ** (-1 / th))
    return out


def ipcw_strata(T, C, L):
    est = np.zeros(R)
    for lv in (0, 1):
        for r in range(R):
            m = L[r] == lv
            n_l = m.sum()
            x = np.minimum(T[r][m], C[r][m])
            d = T[r][m] <= C[r][m]
            o = np.argsort(x)
            x, d = x[o], d[o]
            risk = n_l - np.arange(n_l)
            ev = d & (x <= T0)
            est[r] += n_l / N * np.prod(1 - 1.0 / risk[ev])
    return est


def limits():
    truth_a = 0.5 * (math.exp(-0.1 * T0) + math.exp(-0.4 * T0))

    def lam_a(u):  # データA の観測ハザード
        p0, p1 = math.exp(-0.1 * u), math.exp(-0.7 * u)
        return (0.1 * p0 + 0.4 * p1) / (p0 + p1)

    km_a = math.exp(-quad(lam_a, 0, T0)[0])
    truth = math.exp(-A_T * T0)

    def pi_b(u, th=2.0):
        return (math.exp(th * A_T * u) + math.exp(th * A_C * u) - 1) ** (-1 / th)

    def f1_b(u, th=2.0):  # -d/ds S(s,t) を s=t=u で
        return A_T * math.exp(th * A_T * u) * pi_b(u, th) ** (th + 1)

    def copula_b(th):
        H = quad(lambda u: pi_b(u) ** (-th - 1) * f1_b(u), 0, T0)[0]
        return (1 + th * H) ** (-1 / th)

    km_b = math.exp(-quad(lambda u: f1_b(u) / pi_b(u), 0, T0)[0])
    lam = A_T + A_C
    indep_th2 = (1 + (A_T / lam) * (math.exp(2 * lam * T0) - 1)) ** -0.5
    return {
        ("A", "KM"): (km_a, truth_a),
        ("A", "IPCW(L)"): (truth_a, truth_a),
        ("B", "KM"): (km_b, truth),
        ("B", "Clayton 2"): (copula_b(2.0), truth),
        ("B", "Clayton 0.5"): (copula_b(0.5), truth),
        ("B", "Clayton 6"): (copula_b(6.0), truth),
        ("C", "KM"): (truth, truth),
        ("C", "Clayton 2"): (indep_th2, truth),
    }


def run(seed):
    ss = np.random.SeedSequence(seed).spawn(3)
    ra, rb, rc = (np.random.default_rng(s) for s in ss)
    res = {}
    T, C, L = gen_a(ra)
    res[("A", "KM")] = km_and_sums(T, C, [])[0]
    res[("A", "IPCW(L)")] = ipcw_strata(T, C, L)
    T, C = gen_b(rb)
    for key, v in zip(("KM", "Clayton 2", "Clayton 0.5", "Clayton 6"), km_and_sums(T, C, [2.0, 0.5, 6.0])):
        res[("B", key)] = v
    T, C = gen_c(rc)
    for key, v in zip(("KM", "Clayton 2"), km_and_sums(T, C, [2.0])):
        res[("C", key)] = v
    return res


def main():
    lim = limits()
    lines = [f"n={N} R={R} t0={T0} seeds={SEEDS}"]
    ok = True
    keep = None
    for seed in SEEDS:
        res = run(seed)
        keep = keep or res
        for key, vals in res.items():
            target, truth = lim[key]
            mean = vals.mean()
            se = vals.std(ddof=1) / math.sqrt(R)
            good = abs(mean - target) <= 3 * se + 0.002
            if abs(target - truth) > 1e-9:
                good = good and abs(mean - truth) > 3 * se
            ok &= bool(good)
            lines.append(f"seed={seed} data={key[0]} est={key[1]:<12} truth={truth:.4f} "
                         f"limit={target:.4f} mean={mean:.4f} bias={mean - truth:+.4f} MCSE={se:.5f} "
                         f"{'pass' if good else 'FAIL'}")
    lines.append("ALL PASS" if ok else "SOME FAIL")
    text = "\n".join(lines) + "\n"
    print(text)
    (HERE / "sim_ch12_result.txt").write_text(text, encoding="utf-8")
    plot(keep, lim)
    return 0 if ok else 1


def plot(res, lim):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": ["Yu Gothic", "MS Gothic"], "pdf.fonttype": 42, "font.size": 9})
    names = {"KM": "KM", "IPCW(L)": "IPCW(L)", "Clayton 2": "クレイトン θ=2",
             "Clayton 0.5": "θ=0.5", "Clayton 6": "θ=6"}
    titles = {"A": "A：共変量Lで従属", "B": "B：クレイトン θ=2", "C": "C：独立（負の対照）"}
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.7), gridspec_kw={"width_ratios": [2, 4, 2]}, sharey=True)
    for ax, d in zip(axes, "ABC"):
        keys = [k for k in res if k[0] == d]
        for i, k in enumerate(keys):
            v = res[k]
            lo, hi = np.quantile(v, [0.025, 0.975])
            ax.plot([i, i], [lo, hi], color="#1F4E79", lw=1.2)
            ax.plot(i, v.mean(), "o", color="#1F4E79", ms=4)
        ax.axhline(lim[keys[0]][1], color="#A12A2A", lw=1, ls="--")
        ax.set_xticks(range(len(keys)), [names[k[1]] for k in keys], rotation=30, ha="right")
        ax.set_xlim(-0.5, len(keys) - 0.5)
        ax.set_title(titles[d], fontsize=9)
    axes[0].set_ylabel("時点5の生存確率の推定値")
    fig.tight_layout()
    fig.savefig(HERE.parent / "figs" / "ch12_sim.pdf")


if __name__ == "__main__":
    sys.exit(main())
