"""PR3 第7章：ギレスピーの直接法と爆発時刻の数値実験、図 fig:07-sim。

目的：直接法（thm:ssa）で作った X_t の分布が、有限状態の正確な値 e^{tQ}（thm:finite）に合うことと、
  出生過程 λ_n=n^2（cex:birth）の爆発時刻の平均 π^2/6 と P_1(ζ>t) の級数（enshu:07-C2）を検査する
  （証明の代わりではない）。

設定（結果を見る前に固定した）
  シード 20270101。実験ごとに 8 本の独立な系列（SeedSequence.spawn）、1本 5万、合計 N=40万本の道。並列に計算する。
  実験1：2A <-> B。X は A の個数、X_0=20、a_1(x)=0.05x(x-1)、a_2(x)=(20-x)/2。状態は 0,2,...,20 の 11 個。t=0.2, 1.0。
  実験2：ζ=Σ_n e_n/n^2。n<=200 を足し、残りは平均 Σ_{n>200}1/n^2 で置き換える
         （捨てた揺らぎの分散 Σ_{n>200}1/n^4 は 5e-8 未満）。
  実験3：実験1の系で、各道の 61〜120 回目のジャンプの直後の状態を、同じ重みで平均する。

比べる量
  (i)   実験1の X_t=x の割合と (e^{tQ})_{20,x}。SE は理論値から sqrt(p(1-p)/N)。
        期待度数 Np が 50 未満の状態は、時刻ごとに1つの組にまとめる（まとめた組も 50 未満なら比べない）。
  (ii)  実験1の X_t の平均（t=0.2, 1.0）。
  (iii) 実験2の ζ の平均と π^2/6、(ζ-π^2/6)^2 の平均と π^4/90。
  (iv)  実験2の P(ζ>t)、t=0.5, 1, 1.5, 2, 3, 4 と、2Σ(-1)^{n-1}e^{-n^2 t}。
  (v)   実験3の平均と、ジャンプ連鎖の遷移行列 R の累乗から計算した正確な値。

合否の基準（結果を見る前に固定した）
  上の比較のどれも |推定値-理論値| <= 4 SE。
  分解能：(i) の SE は 0.0008 以下、(iii) の平均の SE は 0.002 以下。
  失敗条件の確認（どれも 4 SE を超えて外れること）：
    (F1) 傾向関数を a_1(x)=0.05x^2 と誤ると、t=0.2 の平均が外れる。
    (F2) U と V に同じ乱数を使うと、t=0.2 の平均が外れる。
    (F3) ジャンプごとの平均（実験3）は、定常分布 π の平均から外れる。

出力：標準出力の表と、図 ../figs/ch07_sim.pdf。
使い方: python sim_ch07.py
"""
import pathlib
import platform
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.linalg import expm

SEED, NSEQ, PER = 20270101, 8, 50_000
N = NSEQ * PER
TS = (0.2, 1.0)
XS = np.arange(0, 21, 2)
NMAX = 200
TZ = np.array([0.5, 1.0, 1.5, 2.0, 3.0, 4.0])
FIG = pathlib.Path(__file__).resolve().parent.parent / "figs" / "ch07_sim.pdf"


def a1(x):
    return 0.05 * x * (x - 1)


def a1_wrong(x):
    return 0.05 * x**2


def a2(x):
    return (20 - x) / 2


def qmat():
    Q = np.zeros((11, 11))
    for i, x in enumerate(XS):
        if i > 0:
            Q[i, i - 1] = a1(x)
        if i < 10:
            Q[i, i + 1] = a2(x)
        Q[i, i] = -Q[i].sum()
    return Q


def ssa(arg):
    """直接法。各道の X_{t}（t=0.2, 1.0）を返す。mode: ok / wrong（誤った傾向関数）/ same（U=V）"""
    ss, mode = arg
    rng = np.random.default_rng(ss)
    prop = a1_wrong if mode == "wrong" else a1
    x, t = np.full(PER, 20.0), np.zeros(PER)
    out = np.full((2, PER), -1.0)
    live = np.arange(PER)
    while len(live):
        xl = x[live]
        p1, p0 = prop(xl), prop(xl) + a2(xl)
        u = 1 - rng.random(len(live))  # (0,1]
        v = u if mode == "same" else 1 - rng.random(len(live))
        tn = t[live] - np.log(u) / p0
        for k, s in enumerate(TS):
            hit = (t[live] <= s) & (s < tn)
            out[k, live[hit]] = xl[hit]
        x[live] = np.where(v * p0 <= p1, xl - 2, xl + 2)
        t[live] = tn
        live = live[tn <= TS[-1]]
    return out.astype(np.int16)


def zeta(ss):
    rng = np.random.default_rng(ss)
    n = np.arange(1, NMAX + 1)
    tail = np.pi**2 / 6 - (1 / n**2).sum()
    z = np.zeros(PER)
    for k in n:
        z += rng.exponential(1.0, PER) / k**2
    return z + tail


def jumps(ss):
    """61〜120 回目のジャンプの直後の状態の平均（道ごと）"""
    rng = np.random.default_rng(ss)
    x, s = np.full(PER, 20.0), np.zeros(PER)
    for m in range(1, 121):
        up = (1 - rng.random(PER)) * (a1(x) + a2(x)) > a1(x)
        x += np.where(up, 2, -2)
        if m > 60:
            s += x
    return s / 60


def surv(t):
    n = np.arange(1, 60)
    return 2 * ((-1.0) ** (n - 1) * np.exp(-n**2 * t)).sum()


def stat(x):
    return x.mean(), x.std(ddof=1) / np.sqrt(len(x))


def main():
    print(f"Python {platform.python_version()}, NumPy {np.__version__}, seed={SEED}, N={N}")
    sd = np.random.SeedSequence(SEED).spawn(5 * NSEQ)
    part = [sd[i * NSEQ:(i + 1) * NSEQ] for i in range(5)]
    with ProcessPoolExecutor() as ex:
        f = [ex.map(ssa, [(s, m) for s in part[i]]) for i, m in enumerate(("ok", "wrong", "same"))]
        fz, fj = ex.map(zeta, part[3]), ex.map(jumps, part[4])
        X, W, S = (np.concatenate(list(r), axis=1) for r in f)
        Z, J = np.concatenate(list(fz)), np.concatenate(list(fj))
    assert X.min() >= 0
    Q, z, smax = qmat(), [], 0.0
    hist = []
    for k, t in enumerate(TS):
        p = expm(t * Q)[10]
        c = np.bincount(X[k] // 2, minlength=11) / N
        hist.append((c, p))
        big = N * p >= 50
        rows = [(str(x), c[i], p[i]) for i, x in enumerate(XS) if big[i]]
        if N * p[~big].sum() >= 50:
            rows.append(("rest", c[~big].sum(), p[~big].sum()))
        for nm, a, b in rows:
            se = np.sqrt(b * (1 - b) / N)
            smax = max(smax, se)
            z.append(abs(a - b) / se)
            print(f"t={t} X={nm:>4} est={a:.5f} exact={b:.5f} SE={se:.5f} z={z[-1]:.2f}")
        m, s = stat(X[k].astype(float))
        z.append(abs(m - p @ XS) / s)
        print(f"t={t} E[X] est={m:.4f} exact={p @ XS:.4f} SE={s:.4f} z={z[-1]:.2f}")
    mz, sz = stat(Z)
    vz, sv = stat((Z - np.pi**2 / 6) ** 2)
    z += [abs(mz - np.pi**2 / 6) / sz, abs(vz - np.pi**4 / 90) / sv]
    print(f"E[zeta]={mz:.4f} theory={np.pi**2 / 6:.4f} SE={sz:.4f} z={z[-2]:.2f} | var={vz:.4f} theory={np.pi**4 / 90:.4f} z={z[-1]:.2f}")
    for t in TZ:
        q, e = surv(t), (Z > t).mean()
        se = np.sqrt(q * (1 - q) / N)
        z.append(abs(e - q) / se)
        print(f"P(zeta>{t})={e:.5f} series={q:.5f} SE={se:.5f} z={z[-1]:.2f}")
    qi = -np.diag(Q)
    R = Q / qi[:, None] + np.eye(11)
    v, acc = np.eye(11)[10], 0.0
    for m in range(1, 121):
        v = v @ R
        if m > 60:
            acc += v @ XS / 60
    pi = expm(200 * Q)[0]
    mj, sj = stat(J)
    z.append(abs(mj - acc) / sj)
    print(f"event average={mj:.4f} exact={acc:.4f} SE={sj:.4f} z={z[-1]:.2f}; stationary mean={pi @ XS:.4f}")
    th = expm(TS[0] * Q)[10] @ XS
    mw, sw = stat(W[0].astype(float))
    ms, ss = stat(S[0].astype(float))
    fs = [abs(mw - th) / sw, abs(ms - th) / ss, abs(mj - pi @ XS) / sj]
    print(f"F1 wrong propensity mean={mw:.4f} z={fs[0]:.1f}; F2 U=V mean={ms:.4f} z={fs[1]:.1f}; F3 z={fs[2]:.1f}")
    print(f"resolution: SE(i)<={smax:.5f}, SE(zeta)={sz:.5f}")
    print(f"max |diff|/SE = {max(z):.2f} ({len(z)} comparisons)")
    draw(hist, Z)
    if not (max(z) <= 4 and smax <= 0.0008 and sz <= 0.002 and min(fs) > 4):
        sys.exit("FAILED")
    print("sim_ch07: ok")


def draw(hist, Z):
    import matplotlib
    matplotlib.use("pdf")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "Yu Gothic", "mathtext.fontset": "cm", "font.size": 9, "pdf.fonttype": 42})
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.6, 2.5), constrained_layout=True)
    for (c, p), t, off, col, edge in zip(hist, TS, (-0.42, 0.42), ("#C9D8E8", "#F2D9BF"), ("#1F4E79", "#B35C00")):
        a.bar(XS + off, c, width=0.8, color=col, edgecolor=edge, lw=0.5, label=f"$t={t}$")
        a.plot(XS + off, p, "o", color=edge, ms=3)
    a.set(xlabel="$A$の個数", ylabel="確率", xticks=XS[::2], title=r"直接法（棒）と $e^{tQ}$（点）")
    a.legend(frameon=False, fontsize=8, loc="upper left")
    g = np.linspace(0.05, 6, 300)
    b.plot(g, [surv(t) for t in g], color="#1F4E79", lw=1.2)
    s = np.arange(0.25, 6.01, 0.25)
    b.plot(s, [(Z > t).mean() for t in s], "o", color="#B35C00", ms=3.5)
    b.axvline(np.pi**2 / 6, color="gray", ls="--", lw=0.8)
    b.set(xlabel="$t$", ylabel="爆発していない確率", xlim=(0, 6), ylim=(0, 1.05), title=r"$\lambda_n=n^2$ の爆発時刻")
    for v in (a, b):
        v.title.set_fontsize(9)
    FIG.parent.mkdir(exist_ok=True)
    fig.savefig(FIG, metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
