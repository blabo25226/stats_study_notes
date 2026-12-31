"""第8章の数値実験：2次元正方格子イジング模型のメトロポリス法。

この説明は、計算を実行する前に書いた。結果を見てから基準を変えない。

目的
    周期境界の L x L 格子（L=32、N=1024、h=0）で、1個あたりのエネルギー u と
    磁化の絶対値 |m| を測り、無限に大きい格子の厳密な値と比べる。

理論値（本文 8.10 節の引用の式。単位は J、K = J/(k_B T)）
    u = -coth(2K) [1 + (2/pi) (2 tanh^2(2K) - 1) K1(k)],  k = 2 sinh(2K)/cosh^2(2K)
        （K1 は母数 k の第1種完全楕円積分）
    m = (1 - sinh^-4(2K))^(1/8)  (T < T_c),  0 (T > T_c)

設定
    温度 k_B T/J = 1.5, 2.0, 2.269185, 3.0, 4.0。全部 +1 から出発。
    1ステップ：格子の点を一様に1つ選び、反転を提案し、確率 min(1, exp(-beta dE)) で受け入れる。
    1掃引 = N ステップ。捨てる掃引 B = 2000、測る掃引 M = 40000。
    独立な系列は温度ごとに3本。乱数の種 20260831 から SeedSequence で系列ごとに作る。

長さの規準（実行の前に固定）
    u と |m| の積分自己相関時間 tau（自動の窓。窓 W は W >= 6 tau(W) となる最小の値）を
    系列ごとに推定し、大きいほうを tau_max とする。
    M >= 1000 * tau_max でない温度は、結果を捨てる（理論値と比べない）。

合否（捨てなかった温度だけ）
    推定値は3系列の平均。標準誤差は、各系列を20個の区間に分けた区間平均（計60個）から求める。
    (1) |推定値 - 理論値| <= 3.29 * SE
    (2) SE <= 0.02 * |理論値|
    u はすべての温度で、|m| は T < T_c の温度で調べる。T > T_c の |m| は有限の大きさの値なので
    理論値（0）とは比べない。
    有限の大きさのずれ：T = 1.5, 2.0, 3.0, 4.0 は相関長が L よりずっと短いので、ずれは標準誤差より
    小さいと見込む。合わなければ不合格と記録する。

失敗の条件（わざと外す例）
    T = 1.5 で、+1 と -1 を半々にでたらめに並べた配置から出発し、捨てずに 200 掃引だけ測る。
    帯のような領域が残る系列では、|m| の平均が理論値より明らかに小さくなると見込む（判定には使わない）。
"""
import concurrent.futures as cf
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numba
import numpy as np
import scipy
from scipy.special import ellipk

HERE = pathlib.Path(__file__).resolve().parent
FIGS = HERE.parent / "figs"
L = 32
N = L * L
B = 2000
M = 40000
SEED = 20260831
TEMPS = [1.5, 2.0, 2.269185, 3.0, 4.0]
TC = 2 / np.log(1 + np.sqrt(2))


def exact_u(T):
    K = 1.0 / T
    k = 2 * np.sinh(2 * K) / np.cosh(2 * K) ** 2
    kp = 2 * np.tanh(2 * K) ** 2 - 1
    return -(1 / np.tanh(2 * K)) * (1 + 2 / np.pi * kp * ellipk(min(k * k, 1 - 1e-15)))


def exact_m(T):
    if T >= TC:
        return 0.0
    return (1 - np.sinh(2 / T) ** -4) ** 0.125


@numba.njit(nogil=True)
def run(s, K, nsweep, rng, es, ms):
    L_ = s.shape[0]
    n = L_ * L_
    acc = np.array([1.0, 1.0, 1.0, np.exp(-4 * K), np.exp(-8 * K)])
    E = 0
    Mtot = 0
    for i in range(L_):
        for j in range(L_):
            E -= s[i, j] * (s[(i + 1) % L_, j] + s[i, (j + 1) % L_])
            Mtot += s[i, j]
    for t in range(nsweep):
        for _ in range(n):
            r = rng.integers(0, n)
            i = r // L_
            j = r % L_
            nb = s[(i + 1) % L_, j] + s[i - 1, j] + s[i, (j + 1) % L_] + s[i, j - 1]
            d = s[i, j] * nb          # dE = 2 J d, d in {-4,-2,0,2,4}
            if d <= 0 or rng.random() < acc[d // 2 + 2]:
                E += 2 * d
                Mtot -= 2 * s[i, j]
                s[i, j] = -s[i, j]
        es[t] = E / n
        ms[t] = abs(Mtot) / n


def tau_int(x):
    x = x - x.mean()
    n = len(x)
    f = np.fft.rfft(x, 2 * n)
    c = np.fft.irfft(f * np.conj(f))[:n]
    if c[0] <= 0:
        return 0.5
    rho = c / c[0]
    tau = 0.5
    for W in range(1, n // 2):
        tau += rho[W]
        if W >= 6 * tau:
            break
    return max(tau, 0.5)


def one(args):
    T, ss, start, burn, meas = args
    rng = np.random.default_rng(ss)
    if start == "up":
        s = np.ones((L, L), dtype=np.int64)
    else:
        s = 2 * rng.integers(0, 2, size=(L, L)) - 1
    es = np.empty(burn + meas)
    ms = np.empty(burn + meas)
    run(s, 1.0 / T, burn + meas, rng, es, ms)
    return es[burn:], ms[burn:]


def main():
    print("python", sys.version.split()[0], "numpy", np.__version__, "scipy", scipy.__version__, "numba", numba.__version__)
    children = np.random.SeedSequence(SEED).spawn(3 * len(TEMPS) + 3)
    jobs = [(T, children[3 * a + b], "up", B, M) for a, T in enumerate(TEMPS) for b in range(3)]
    jobs += [(1.5, children[3 * len(TEMPS) + b], "random", 0, 200) for b in range(3)]
    with cf.ThreadPoolExecutor() as ex:
        out = list(ex.map(one, jobs))
    rows = []
    failed = 0
    for a, T in enumerate(TEMPS):
        runs = out[3 * a:3 * a + 3]
        tmax = max(max(tau_int(e), tau_int(m)) for e, m in runs)
        res = {}
        for idx, name in enumerate(["u", "m"]):
            batches = np.concatenate([r[idx].reshape(20, -1).mean(axis=1) for r in runs])
            res[name] = (batches.mean(), batches.std(ddof=1) / np.sqrt(len(batches)))
        keep = M >= 1000 * tmax
        th = {"u": exact_u(T), "m": exact_m(T)}
        verdict = []
        if keep:
            for name in ["u", "m"]:
                if name == "m" and T >= TC:
                    continue
                est, se = res[name]
                z = (est - th[name]) / se
                ok = abs(z) <= 3.29 and se <= 0.02 * abs(th[name])
                failed += (not ok)
                verdict.append(f"{name}: z={z:+.2f} {'OK' if ok else 'NG'}")
        print(f"T={T:.6f} tau_max={tmax:.1f} keep={keep} u={res['u'][0]:.5f}({res['u'][1]:.5f}) th={th['u']:.5f} "
              f"|m|={res['m'][0]:.5f}({res['m'][1]:.5f}) th={th['m']:.5f} {verdict}")
        rows.append((T, tmax, keep, res, th))
    fail_m = [float(out[3 * len(TEMPS) + b][1].mean()) for b in range(3)]
    print("random start, 200 sweeps, |m| =", [round(v, 3) for v in fail_m], "theory", round(exact_m(1.5), 4))

    lines = [r"\begin{tabular}{ccccccc}", r"\toprule",
             r"$k_BT/J$ & $\tau$ & $u/J$（実験） & $u/J$（厳密） & $\langle\abs m\rangle$（実験） & $m^*$（厳密） & 扱い \\",
             r"\midrule"]
    for T, tmax, keep, res, th in rows:
        lines.append(
            f"${T:.3f}$ & ${tmax:.0f}$ & ${res['u'][0]:.4f}\\pm{res['u'][1]:.4f}$ & ${th['u']:.4f}$ & "
            f"${res['m'][0]:.4f}\\pm{res['m'][1]:.4f}$ & ${th['m']:.4f}$ & {'比べる' if keep else '捨てる'} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (FIGS / "ch08_table.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    fig, ax = plt.subplots(1, 2, figsize=(7.4, 2.9))
    Ts = np.linspace(1.0, 4.3, 600)
    ax[0].plot(Ts, [exact_u(t) if abs(t - TC) > 1e-6 else -np.sqrt(2) for t in Ts], color="0.3")
    ax[1].plot(Ts, [exact_m(t) for t in Ts], color="0.3")
    for T, tmax, keep, res, th in rows:
        for a, name in zip(ax, ["u", "m"]):
            a.errorbar(T, res[name][0], yerr=3 * res[name][1], fmt="o" if keep else "x", color="C0" if keep else "C3")
    ax[0].set_ylabel("u / J")
    ax[1].set_ylabel("|m|")
    for a in ax:
        a.set_xlabel(r"$k_B T/J$")
        a.axvline(TC, ls=":", color="0.5")
    fig.tight_layout()
    fig.savefig(FIGS / "ch08_sim.pdf")
    print("failed:", failed)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
