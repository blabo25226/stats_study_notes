"""第14章の数値実験。最小ノルム最小二乗と Ridge のリスクを、理論の式と比べる。

以下の設定、反復数、合否の基準、失敗条件は、実行の前に書いて固定した。
乱数のシードは3個（20261401, 20261402, 20261403）で、SeedSequence から条件ごとに独立な流れを作る。n=40（S4 を除く）。

模型: X は n 行 p 列の独立な標準正規乱数、y = X beta + eps、eps は独立な N(0, sigma2)、sigma2=1、||beta||^2=r2。
beta の向きはシードごとに1回だけ一様に引いて固定する。推定誤差は ||hatbeta - beta||^2。

S1（等方な計画、p とともに真の母数の次元も変わる設定）
  r2 = 5 と 0.5。p = 5,10,20,30,34,46,50,60,82,120,200,400。各シード2000回。
  |p-n| <= 3 では推定誤差の分散が無限大なので、標準誤差を使う判定はできない。余裕をみて |p-n| >= 6 だけを使う。
  合格: すべての (r2, p, シード) で |平均 - 理論| <= 4 * 標準誤差。
S2（Ridge、S1 と同じデータ。r2=5）
  lambda* = p*sigma2/r2。p には 38,40,42 も加える。比べる lambda は lambda*/4, 4*lambda*, 0（最小ノルム）。
  合格: (a) err(lambda*) - sigma2*sum_j 1/(d_j+lambda*) （d_j は X^T X の固有値、0 を含む p 個）の平均が
  0 から 4 * 標準誤差以内。(b) 対応のある差 err(lambda*) - err(lambda) の平均が 4 * 標準誤差以下。
S3（真の模型を固定し、先頭の p 個の変数だけを使う設定）
  D=400、r2=5。係数は2通り: 均等 beta_j^2 = r2/D、減衰 beta_j^2 が j^(-2) に比例。
  p = 5,10,20,30,34,46,50,60,82,120,200,400。新しい点の超過リスク ||beta_外||^2 + ||hatbeta - beta_内||^2。各シード1000回。
  合格: すべての条件で |平均 - 理論| <= 4 * 標準誤差。
S4（最小の特異値）n=40、p = 10,20,39,40,41,80,200 で、X の min(n,p) 個の特異値の最小の中央値を各シード2000回で出す。
  合格: p=40 の中央値が p=10 と p=200 の中央値の 0.1 倍より小さい。
S5（p を固定して n を増やす）p=50、r2=5。n = 10,20,27,35,44,56,70,100。各シード2000回。
  合格: すべての条件で |平均 - 理論| <= 4 * 標準誤差。
失敗条件: どれか1つでも破れる。
モンテカルロの誤差は、反復の間の標準偏差を反復数の平方根で割った標準誤差。
"""
import os
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("OMP_NUM_THREADS", "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

FIG = pathlib.Path(__file__).resolve().parent.parent / "figs" / "ch14_sim.pdf"
SEEDS = [20261401, 20261402, 20261403]
N, SIG2 = 40, 1.0
PS = [5, 10, 20, 30, 34, 46, 50, 60, 82, 120, 200, 400]
PS_RIDGE = sorted(PS + [38, 40, 42])
D = 400


def theory_a(n, p, r2, s2=SIG2):
    if p <= n - 2:
        return s2 * p / (n - p - 1)
    if p >= n + 2:
        return r2 * (1 - n / p) + s2 * n / (p - n - 1)
    return np.inf


def beta2_profile(kind, r2=5.0):
    w = np.ones(D) if kind == "equal" else 1.0 / np.arange(1, D + 1) ** 2
    return r2 * w / w.sum()


def theory_b(n, p, b2):
    rho2, tail = b2[:p].sum(), b2[p:].sum()
    return tail + theory_a(n, p, rho2, SIG2 + tail)


def draw(rng, n, p, beta, reps, s2=SIG2):
    X = rng.standard_normal((reps, n, p))
    y = X @ beta + np.sqrt(s2) * rng.standard_normal((reps, n))
    return X, y


def fit(X, y, lam):
    """lam=0 は最小ノルム最小二乗（階数は確率1で min(n,p)）。"""
    n, p = X.shape[1:]
    Xt = X.transpose(0, 2, 1)
    if p <= n:
        A = Xt @ X + lam * np.eye(p)
        return np.linalg.solve(A, Xt @ y[..., None])[..., 0]
    A = X @ Xt + lam * np.eye(n)
    return (Xt @ np.linalg.solve(A, y[..., None]))[..., 0]


def mean_se(v):
    return float(v.mean()), float(v.std(ddof=1) / np.sqrt(len(v)))


def direction(rng, p):
    u = rng.standard_normal(p)
    return u / np.linalg.norm(u)


def job(args):
    kind, seed, key, p = args
    rng = np.random.default_rng(np.random.SeedSequence([seed, key, p]))
    out = []
    if kind == "S1S2":
        u = direction(rng, p)
        for r2 in (5.0, 0.5):
            beta = np.sqrt(r2) * u
            reps = 2000
            X, y = draw(rng, N, p, beta, reps)
            e0 = ((fit(X, y, 0.0) - beta) ** 2).sum(1)
            if p in PS:
                out.append(("S1", r2, p, seed, *mean_se(e0), theory_a(N, p, r2)))
            if r2 == 5.0:
                lam = p * SIG2 / r2
                es = ((fit(X, y, lam) - beta) ** 2).sum(1)
                sv = np.linalg.svd(X, compute_uv=False) ** 2
                cond = (SIG2 / (sv + lam)).sum(1) + max(p - N, 0) * SIG2 / lam
                diffs = {l: mean_se(es - ((fit(X, y, l) - beta) ** 2).sum(1))
                         for l in (lam / 4, 4 * lam)}
                diffs[0.0] = mean_se(es - e0)
                out.append(("S2", p, seed, mean_se(es), mean_se(es - cond), diffs))
    elif kind == "S3":
        for name in ("equal", "decay"):
            b2 = beta2_profile(name)
            beta_in = np.sqrt(b2[:p])
            tail = b2[p:].sum()
            reps = 1000
            # 使わない変数の寄与は、独立な正規の雑音として雑音に足される
            X, y = draw(rng, N, p, beta_in, reps, SIG2 + tail)
            e = tail + ((fit(X, y, 0.0) - beta_in) ** 2).sum(1)
            rho2 = b2[:p].sum()
            er = tail + ((fit(X, y, p * (SIG2 + tail) / rho2) - beta_in) ** 2).sum(1)
            out.append(("S3", name, p, seed, *mean_se(e), theory_b(N, p, b2), mean_se(er)[0]))
    elif kind == "S4":
        X = rng.standard_normal((2000, N, p))
        smin = np.linalg.svd(X, compute_uv=False)[:, -1]
        out.append(("S4", p, seed, float(np.median(smin))))
    elif kind == "S5":
        n = p  # ここでは第4引数は標本の大きさ
        beta = np.sqrt(5.0) * direction(rng, 50)
        X, y = draw(rng, n, 50, beta, 2000)
        e = ((fit(X, y, 0.0) - beta) ** 2).sum(1)
        out.append(("S5", n, seed, *mean_se(e), theory_a(n, 50, 5.0)))
    return out


def main():
    jobs = []
    for s in SEEDS:
        jobs += [("S1S2", s, 1, p) for p in PS_RIDGE]
        jobs += [("S3", s, 3, p) for p in PS]
        jobs += [("S4", s, 4, p) for p in (10, 20, 39, 40, 41, 80, 200)]
        jobs += [("S5", s, 5, n) for n in (10, 20, 27, 35, 44, 56, 70, 100)]
    with ProcessPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as ex:
        res = [r for chunk in ex.map(job, jobs) for r in chunk]
    bad = []
    worst = {}

    def check(tag, z, info):
        worst[tag] = max(worst.get(tag, -np.inf), z)
        if not z <= 4.0:
            bad.append((tag, z, info))

    for r in res:
        if r[0] == "S1":
            _, r2, p, s, m, se, th = r
            check("S1", abs(m - th) / se, (r2, p, s, m, se, th))
        elif r[0] == "S2":
            _, p, s, es, cond, diffs = r
            check("S2a", abs(cond[0]) / cond[1], (p, s, cond))
            for l, (m, se) in diffs.items():
                check("S2b", m / se, (p, s, l, m, se))
        elif r[0] == "S3":
            _, name, p, s, m, se, th, _ = r
            check("S3", abs(m - th) / se, (name, p, s, m, se, th))
        elif r[0] == "S5":
            _, n, s, m, se, th = r
            check("S5", abs(m - th) / se, (n, s, m, se, th))
    s4 = {(r[1], r[2]): r[3] for r in res if r[0] == "S4"}
    for s in SEEDS:
        if not s4[(40, s)] < 0.1 * min(s4[(10, s)], s4[(200, s)]):
            bad.append(("S4", s))

    print("worst z:", {k: round(v, 2) for k, v in worst.items()})
    for r2 in (5.0, 0.5):
        print(f"S1 r2={r2} seed1: p, mean, se, theory")
        for r in res:
            if r[0] == "S1" and r[1] == r2 and r[3] == SEEDS[0]:
                print(f"  {r[2]:4d} {r[4]:.4f} {r[5]:.4f} {r[6]:.4f}")
    print("S2 seed1: p, ridge*, se, minnorm-diff")
    for r in res:
        if r[0] == "S2" and r[2] == SEEDS[0]:
            print(f"  {r[1]:4d} {r[3][0]:.4f} {r[3][1]:.4f} {r[5][0.0][0]:.3f}")
    print("S3 seed1: name, p, mean, se, theory, ridge")
    for r in res:
        if r[0] == "S3" and r[3] == SEEDS[0]:
            print(f"  {r[1]} {r[2]:4d} {r[4]:.4f} {r[5]:.4f} {r[6]:.4f} {r[7]:.4f}")
    print("S4 median smin:", {p: [round(s4[(p, s)], 4) for s in SEEDS] for p in (10, 20, 39, 40, 41, 80, 200)})
    print("S5:", [(r[1], round(r[3], 3), round(r[4], 3), round(r[5], 3)) for r in res if r[0] == "S5" and r[2] == SEEDS[0]])
    make_figure(res)
    if bad:
        print("FAIL", len(bad))
        for b in bad[:10]:
            print("  ", b)
        sys.exit(1)
    print("all criteria passed")


def make_figure(res):
    plt.rcParams.update({"font.family": "MS Gothic", "pdf.fonttype": 42, "font.size": 9,
                         "axes.unicode_minus": False})
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.0))
    lo, hi = np.arange(1, N - 1), np.arange(N + 2, 401)
    a = ax[0]
    for q, lab in ((lo, "最小ノルム（理論）"), (hi, None)):
        a.plot(q, [theory_a(N, p, 5.0) for p in q], "k-", lw=1, label=lab)
    pts = {p: np.mean([r[4] for r in res if r[0] == "S1" and r[1] == 5.0 and r[2] == p]) for p in PS}
    a.plot(list(pts), list(pts.values()), "ko", ms=3.5, label="最小ノルム（実験）")
    rid = {p: np.mean([r[3][0] for r in res if r[0] == "S2" and r[1] == p]) for p in PS_RIDGE}
    a.plot(list(rid), list(rid.values()), "s--", color="#1F4E79", ms=3, lw=1, label="最良の Ridge（実験）")
    a.set_title("(a) 真の次元も p と共に増える")
    b = ax[1]
    for name, col, lab in (("equal", "#A12A2A", "係数が均等"), ("decay", "#2E6B30", "係数が減衰")):
        b2 = beta2_profile(name)
        for q, l in ((lo, lab), (hi, None)):
            b.plot(q, [theory_b(N, p, b2) for p in q], color=col, lw=1, label=l)
        pts = {p: np.mean([r[4] for r in res if r[0] == "S3" and r[1] == name and r[2] == p]) for p in PS}
        b.plot(list(pts), list(pts.values()), "o", color=col, ms=3)
        rp = {p: np.mean([r[7] for r in res if r[0] == "S3" and r[1] == name and r[2] == p]) for p in PS}
        b.plot(list(rp), list(rp.values()), "x:", color=col, ms=4, lw=1)
    b.set_title("(b) 真の模型は固定（400変数）")
    for a in ax:
        a.set_xscale("log")
        a.set_yscale("log")
        a.axvline(N, color="0.6", lw=0.8, ls=":")
        a.set_xlabel("使う変数の数 p（対数目盛り）")
        a.legend(fontsize=7, frameon=False)
    ax[0].set_ylabel("超過リスク（対数目盛り）")
    fig.tight_layout()
    fig.savefig(FIG)


if __name__ == "__main__":
    main()
