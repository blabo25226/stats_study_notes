"""第5章の数値実験（カプラン・マイヤー推定量）と、帯の図。

合否の基準は、実行して結果を見る前に下のとおり決めた。SE はモンテカルロ標準誤差。
実験A（n = 8 の偏りと延長の規約）: T ~ Ex(1)、C ~ Ex(1)（独立）、t = 0.5, 1, 1.5、反復 R = 200000、
  シード 20261501。比較（6個）: 定数延長と 0 延長の E S_hat(t) を、指数分布の閉じた式の厳密値と比べる。
  合格: |推定 - 厳密値| <= 4*SE。
実験B（S の帯と区間の被覆率）: T ~ Ex(1)、C ~ Ex(0.5)、tau = 1.2、反復 R = 10000、シード 20261502。
  分散はグリーンウッドの和。(a) HW（c(q_hat)）、(b) EP（a=0.1, b=0.7）、(c) t=1 の区間（S_hat(1 +- 1.96 sigma)）。
  n = 400 で合格: 3つとも [0.93, 0.97]。n = 30 は合否を決めず記録する。
実験C（跳びがある場合）: T は p = 0.2 の幾何分布、C は q = 0.1 の幾何分布（値 1,2,...、独立）、n = 400、t = 3, 6、
  反復 R = 100000、シード 20261503。比較: n Var(S_hat(t)) / {S(t)^2 V_S(t)} が [0.95, 1.05]、
  グリーンウッドの推定量の平均 E[n S_hat^2 sigma_G^2] / {S^2 V_S} が [0.95, 1.05]。
実験D（中央値と RMST の分散）: T ~ Ex(1)、C ~ Ex(0.5)、反復 R = 40000、シード 20261504。
  n = 2000 の中央値で n Var(t_hat) / 理論値が [0.90, 1.10]、n = 400 の RMST（tau = 1）で n Var / 理論値が [0.95, 1.05]。
  どの反復でも中央値が定まらないときは、その件数を記録して除く。
不合格が出たら記録し、4倍の反復で新しいシードを先に決めて1回だけやり直す。
"""
import json
from concurrent.futures import ProcessPoolExecutor
from math import comb, exp, log
from pathlib import Path

import numpy as np

from sim_ch04 import c_ep, c_hw

HERE = Path(__file__).resolve().parent
EPA, EPB, TAU = 0.1, 0.7, 1.2


def exact_bias(n, t, mu=1.0):
    """T ~ Ex(1), C ~ Ex(mu)。定数延長と 0 延長の E S_hat(t)。"""
    q, p = 1 - exp(-(1 + mu) * t), 1 / (1 + mu)
    const = zero = 0.0
    prod = 1.0
    for k in range(n + 1):
        if k:
            prod *= 1 - p / (n - k + 1)
        w = comb(n, k) * q**k * (1 - q) ** (n - k)
        const += w * prod
        if k < n:
            zero += w * prod
    return const, zero


def km_sorted(rng, R, n, mu):
    """時刻順の観測時刻, 指示, KM の値, グリーンウッドの和（どれも R x n）。"""
    T = rng.exponential(1.0, (R, n))
    C = rng.exponential(1 / mu, (R, n)) if mu > 0 else np.full((R, n), np.inf)
    Tt = np.minimum(T, C)
    D = T <= C
    o = np.argsort(Tt, axis=1)
    Tt = np.take_along_axis(Tt, o, 1)
    D = np.take_along_axis(D, o, 1)
    Y = (n - np.arange(n)).astype(float)
    S = np.cumprod(1 - D / Y, axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        g = np.where(D & (Y > 1), 1 / (Y * (Y - 1)), 0.0)
    return Tt, D, S, np.cumsum(g, axis=1)


def at(Tt, val, t, first):
    """右連続な階段関数の時刻 t の値。"""
    k = (Tt <= t).sum(1)
    full = np.concatenate([np.full((len(val), 1), first), val], axis=1)
    return full[np.arange(len(val)), k]


def sim_A(R=200000, seed=20261501):
    rng = np.random.default_rng(seed)
    n = 8
    Tt, D, S, _ = km_sorted(rng, R, n, 1.0)
    out = []
    for t in (0.5, 1.0, 1.5):
        s = at(Tt, S, t, 1.0)
        z = np.where((Tt <= t).sum(1) < n, s, 0.0)
        for name, v, ex in zip(("const", "zero"), (s, z), exact_bias(n, t)):
            se = v.std() / np.sqrt(R)
            out.append({"t": t, "rule": name, "est": float(v.mean()), "exact": ex, "true": exp(-t),
                        "se": float(se), "ok": bool(abs(v.mean() - ex) <= 4 * se)})
    return out


def batch_B(args):
    n, R, seed, qgrid, cgrid, cep = args
    rng = np.random.default_rng(seed)
    Tt, D, S, G = km_sorted(rng, R, n, 0.5)
    # 区間 [t_i, t_{i+1}) の左端と右端（tau で打ち切る）。値は左端の S_hat, sigma
    z = np.zeros((R, 1))
    left = np.concatenate([z, Tt], axis=1)
    right = np.concatenate([Tt, np.full((R, 1), np.inf)], axis=1)
    Sv = np.concatenate([z + 1, S], axis=1)
    V = n * np.concatenate([z, G], axis=1)
    use = left <= TAU
    right = np.minimum(right, TAU)
    diff = np.maximum(np.abs(Sv - np.exp(-np.minimum(left, TAU))), np.abs(Sv - np.exp(-right)))
    Vtau = n * at(Tt, G, TAU, 0.0)
    q = Vtau / (1 + Vtau)
    c = np.interp(q, qgrid, cgrid)
    ok_hw = np.all(~use | (diff <= (c / np.sqrt(n))[:, None] * (1 + V) * Sv), axis=1)
    K = V / (1 + V)
    in_ep = use & (K >= EPA) & (K <= EPB)
    ok_ep = np.all(~in_ep | (diff <= cep * np.sqrt(V / n) * Sv), axis=1)
    s1 = at(Tt, S, 1.0, 1.0)
    g1 = at(Tt, G, 1.0, 0.0)
    ok_pt = np.abs(s1 - exp(-1)) <= 1.96 * s1 * np.sqrt(g1)
    return np.array([ok_hw.sum(), ok_ep.sum(), ok_pt.sum()]), R


def sim_B(R=10000, seed=20261502):
    qgrid = np.linspace(0.3, 0.95, 27)
    with ProcessPoolExecutor(8) as ex:
        cgrid = np.array(list(ex.map(c_hw, qgrid)))
        cep = c_ep(EPA, EPB)
        out = {}
        for n, ss in zip((400, 30), np.random.SeedSequence(seed).spawn(2)):
            jobs = [(n, R // 10, s, qgrid, cgrid, cep) for s in ss.spawn(10)]
            res = list(ex.map(batch_B, jobs))
            cov = sum(r[0] for r in res) / sum(r[1] for r in res)
            out[str(n)] = dict(zip(("hw", "ep", "point"), map(float, cov)))
    out["ok400"] = bool(all(0.93 <= v <= 0.97 for v in out["400"].values()))
    return out


def sim_C(R=100000, seed=20261503, n=400, p=0.2, q=0.1):
    """幾何分布。リスク集合の人数を順に2項分布で作る。"""
    rng = np.random.default_rng(seed)
    Y = np.full(R, n)
    S = np.ones(R)
    G = np.zeros(R)
    out = []
    V = 0.0
    for j in range(1, 7):
        d = rng.binomial(Y, p)          # T = j
        cens = rng.binomial(Y - d, q)   # C = j かつ T > j
        S *= 1 - d / np.maximum(Y, 1)
        G += d / np.maximum(Y * (Y - d), 1)
        y = ((1 - p) * (1 - q)) ** (j - 1)
        V += p / ((1 - p) * y)
        Y = Y - d - cens
        if j in (3, 6):
            target = (1 - p) ** (2 * j) * V
            r1 = n * S.var() / target
            r2 = n * np.mean(S**2 * G) / target
            out.append({"t": j, "var_ratio": float(r1), "greenwood_ratio": float(r2),
                        "ok": bool(0.95 <= r1 <= 1.05 and 0.95 <= r2 <= 1.05)})
    return out


def batch_D(args):
    R, seed = args
    rng = np.random.default_rng(seed)
    Tt, D, S, _ = km_sorted(rng, R, 2000, 0.5)
    hit = S <= 0.5
    ok = hit.any(1)
    med = Tt[np.arange(R), hit.argmax(1)][ok]
    Tt, D, S, _ = km_sorted(rng, R, 400, 0.5)
    left = np.concatenate([np.zeros((R, 1)), Tt], axis=1)
    right = np.concatenate([Tt, np.full((R, 1), np.inf)], axis=1)
    Sv = np.concatenate([np.ones((R, 1)), S], axis=1)
    rm = (Sv * (np.minimum(right, 1.0) - np.minimum(left, 1.0))).sum(1)
    return med, rm, int((~ok).sum())


def sim_D(R=40000, seed=20261504):
    jobs = [(2000, s) for s in np.random.SeedSequence(seed).spawn(R // 2000)]
    with ProcessPoolExecutor(8) as ex:
        res = list(ex.map(batch_D, jobs))
    med = np.concatenate([r[0] for r in res])
    rm = np.concatenate([r[1] for r in res])
    mu = 0.5
    s2_m = (2 ** (1 + mu) - 1) / (1 + mu)
    # V_mu = int_0^1 (e^{-s}-e^{-1})^2 e^{(2+mu)s} ds / S... lambda/y = e^{(1+mu)s}
    s = np.linspace(0, 1, 200001)
    f = (np.exp(-s) - exp(-1)) ** 2 * np.exp((1 + mu) * s)
    V_mu = float(((f[1:] + f[:-1]) / 2).sum() * (s[1] - s[0]))
    r1 = 2000 * med.var() / s2_m
    r2 = 400 * rm.var() / V_mu
    return {"median_ratio": float(r1), "median_mean": float(med.mean()), "log2": log(2), "sigma2_m": s2_m,
            "n_missing": int(sum(r[2] for r in res)), "rmst_ratio": float(r2), "V_mu": V_mu,
            "rmst_mean": float(rm.mean()), "mu1": 1 - exp(-1),
            "ok": bool(0.90 <= r1 <= 1.10 and 0.95 <= r2 <= 1.05)}


def figure():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "MS Gothic"]
    plt.rcParams["pdf.fonttype"] = 42

    rng = np.random.default_rng(20261505)
    n = 100
    Tt, D, S, G = km_sorted(rng, 1, n, 0.5)
    Tt, D, S, G = Tt[0], D[0], S[0], G[0]
    keep = D & (Tt <= TAU)
    t = np.concatenate([[0], Tt[keep], [TAU]])
    s = np.concatenate([[1], S[keep]])
    v = np.concatenate([[0], G[keep]])
    s, v = np.append(s, s[-1]), np.append(v, v[-1])
    V = n * v
    c = c_hw(V[-1] / (1 + V[-1]))
    cep = c_ep(EPA, EPB)
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.step(t, s, where="post", color="black", lw=1.4, label=r"$\hat S$")
    x = np.linspace(0, TAU, 200)
    ax.plot(x, np.exp(-x), color="#A12A2A", lw=1.2, label=r"$S(t)=e^{-t}$")
    pw = 1.96 * s * np.sqrt(v)
    hw = c / np.sqrt(n) * (1 + V) * s
    for half, col, ls, lab in ((pw, "#555555", ":", "各時点"), (hw, "#1F4E79", "--", "ホール・ウェルナー")):
        ax.step(t, s - half, where="post", color=col, ls=ls, lw=1, label=lab)
        ax.step(t, s + half, where="post", color=col, ls=ls, lw=1)
    K = V / (1 + V)
    m = (K >= EPA) & (K <= EPB)
    ep = cep * s * np.sqrt(v)
    ax.step(t[m], (s - ep)[m], where="post", color="#2E6B30", lw=1, label="等精度")
    ax.step(t[m], (s + ep)[m], where="post", color="#2E6B30", lw=1)
    ax.set_xlabel("t")
    ax.set_xlim(0, TAU)
    ax.legend(fontsize=8, loc="lower left", frameon=False)
    fig.tight_layout()
    fig.savefig(HERE.parent / "figs" / "ch05_band.pdf", metadata={"CreationDate": None})


if __name__ == "__main__":
    import sys

    res = {"A": sim_A(), "C": sim_C(), "D": sim_D(), "B": sim_B()}
    res["all_ok"] = bool(all(r["ok"] for r in res["A"]) and res["B"]["ok400"]
                         and all(r["ok"] for r in res["C"]) and res["D"]["ok"])
    figure()
    (HERE / "sim_ch05_result.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res))
    sys.exit(0 if res["all_ok"] else 1)
