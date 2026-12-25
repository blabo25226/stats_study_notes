"""第3章の数値実験。合否の基準は、実行して結果を見る前に下のとおり決めた。

設定: T ~ Ex(1), C ~ Ex(0.5) (率), 独立, n = 400, 反復 R = 20000, シード 20261301。
Z(t) = sqrt(n) (Lambda_hat(t) - Lambda*(t)), t1 = 0.5, t2 = 1。
比較 (6個):
  1 E Z(t1) = 0        2 E Z(t2) = 0
  3 E Z(t1)^2 = v_n(t1)    4 E Z(t2)^2 = v_n(t2)
  5 E[Z(t1) (Z(t2) - Z(t1))] = 0
  6 E [M](t2) = v_n(t2)
  v_n(t) = n * integral_0^t E[J/Y] ds, Y(s) ~ Bin(n, exp(-1.5 s)) (有限の n で厳密な値)。
合格: 各比較で |推定 - 理論| <= z * SE。z は両側確率 0.005/6 の点。
      理論値が 0 でない比較 (3, 4, 6) は、さらに SE <= 0.02 * |理論|。
失敗するはずの条件 (対照): n = 20, t = 2 (n y(t) は約 1) で、E Z(2)^2 を
      極限 V(2) と比べる。不合格になると予想する。
不合格が出たら記録し、4倍の反復で新しいシードを先に決めて1回だけやり直す。
"""
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import binom, norm

HERE = Path(__file__).resolve().parent
SEED, R, N = 20261301, 20000, 400
T1, T2 = 0.5, 1.0


def V(t):
    return (np.exp(1.5 * t) - 1.0) / 1.5


def v_exact(n, t, m=60):
    x, w = np.polynomial.legendre.leggauss(m)
    s = 0.5 * t * (x + 1.0)
    k = np.arange(1, n + 1)
    e = np.array([np.sum(binom.pmf(k, n, np.exp(-1.5 * u)) / k) for u in s])
    return float(n * 0.5 * t * np.sum(w * e))


def draw(ss, reps, n):
    rng = np.random.default_rng(ss)
    T = rng.exponential(1.0, (reps, n))
    C = rng.exponential(2.0, (reps, n))
    X = np.minimum(T, C)
    D = T <= C
    order = np.argsort(X, axis=1)
    X = np.take_along_axis(X, order, axis=1)
    D = np.take_along_axis(D, order, axis=1)
    Y = n - np.arange(n)
    return X, D, Y


def stats(X, D, Y, t):
    n = X.shape[1]
    ind = (X <= t) & D
    na = np.sum(ind / Y, axis=1)
    star = np.minimum(t, X[:, -1])
    Z = np.sqrt(n) * (na - star)
    QV = n * np.sum(ind / Y**2, axis=1)
    return Z, QV


def row(name, sample, theory, z, rel):
    est = float(sample.mean())
    se = float(sample.std(ddof=1) / np.sqrt(sample.size))
    ok = abs(est - theory) <= z * se
    if rel and theory != 0:
        ok = ok and se <= 0.02 * abs(theory)
    return dict(name=name, theory=theory, est=est, se=se, ok=bool(ok))


def main():
    z = float(norm.isf(0.005 / 6 / 2))
    s_main, s_ctrl, s_fig = np.random.SeedSequence(SEED).spawn(3)
    seeds = s_main.spawn(4)
    Z1, Z2, Q2 = [], [], []
    for ss in seeds:
        X, D, Y = draw(ss, R // 4, N)
        a, _ = stats(X, D, Y, T1)
        b, q = stats(X, D, Y, T2)
        Z1.append(a)
        Z2.append(b)
        Q2.append(q)
    Z1, Z2, Q2 = map(np.concatenate, (Z1, Z2, Q2))
    v1, v2 = v_exact(N, T1), v_exact(N, T2)
    rows = [
        row("mean1", Z1, 0.0, z, False),
        row("mean2", Z2, 0.0, z, False),
        row("var1", Z1**2, v1, z, True),
        row("var2", Z2**2, v2, z, True),
        row("cov", Z1 * (Z2 - Z1), 0.0, z, False),
        row("qv2", Q2, v2, z, True),
    ]
    X, D, Y = draw(s_ctrl, R, 20)
    c, _ = stats(X, D, Y, 2.0)
    ctrl = row("control", c**2, float(V(2.0)), z, False)
    ctrl["v_exact"] = v_exact(20, 2.0)

    X, D, Y = draw(s_fig, 20, N)
    tt = np.linspace(0, 2.0, 801)
    fig, ax = plt.subplots(figsize=(6.0, 3.1))
    paths = np.array([stats(X, D, Y, t)[0] for t in tt])
    u = V(tt)
    ax.plot(u, paths, lw=0.6, alpha=0.7)
    ax.plot(u, 1.96 * np.sqrt(u), "k--", lw=1.2)
    ax.plot(u, -1.96 * np.sqrt(u), "k--", lw=1.2)
    ax.set_xlabel(r"$u=V(t)$")
    ax.set_ylabel(r"$Z_n(t)$")
    fig.tight_layout()
    (HERE.parent / "figs").mkdir(exist_ok=True)
    fig.savefig(HERE.parent / "figs" / "ch03_sim.pdf", metadata={"CreationDate": None})

    out = dict(seed=SEED, R=R, n=N, z=z, V1=float(V(T1)), V2=float(V(T2)),
               rows=rows, control=ctrl, numpy=np.__version__, python=sys.version.split()[0])
    (HERE / "sim_ch03_result.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))
    ok = all(r["ok"] for r in rows) and not ctrl["ok"]
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
