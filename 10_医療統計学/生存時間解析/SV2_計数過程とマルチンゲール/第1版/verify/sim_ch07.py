"""第7章の数値実験（コックス推定量の被覆確率と、標準化スコア過程の道）。

結果を見る前に固定した設定と基準:
  Z ~ U(-1,1)、beta0=0.7、lambda0=1、打ち切り U(0,3)、tau=1.5、反復 R=5000、シード 20270701。
  n=50, 200, 1000。ワルドの95%区間の被覆確率を調べる。
  合格の基準: n=200, 1000 で |被覆確率 - 0.95| <= 3*MCSE（MCSE=sqrt(.95*.05/R)、約0.0092）。
  n=50 は参考として報告するだけ。

実験B（実験Aの結果を見た後、Bの結果を見る前に追加）:
  例7.x の設定（Z は 0,1 を半々、beta0=0、T~Exp(1)、打ち切りなし、tau=1）、n=1000、R=5000、シード 20270702。
  n*Var(Lambda0hat(1)) と a(1)+q(1)^2/Sigma の相対差が 3*sqrt(2/R)（0.06）以内なら合格。
"""
import pathlib
import sys
import json

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEED = 20270701
R = 5000
BETA0 = 0.7
TAU = 1.5
CMAX = 3.0
HERE = pathlib.Path(__file__).resolve().parent


def generate(rng, reps, n):
    z = rng.uniform(-1, 1, (reps, n))
    t = rng.exponential(1.0, (reps, n)) * np.exp(-BETA0 * z)
    c = rng.uniform(0, CMAX, (reps, n))
    obs = np.minimum(t, c)
    d = (t <= c) & (obs <= TAU)
    order = np.argsort(obs, axis=1)
    return (np.take_along_axis(obs, order, 1), np.take_along_axis(d, order, 1),
            np.take_along_axis(z, order, 1))


def score_info(beta, d, z):
    w = np.exp(beta[:, None] * z)
    s0 = np.cumsum(w[:, ::-1], axis=1)[:, ::-1]
    s1 = np.cumsum((w * z)[:, ::-1], axis=1)[:, ::-1]
    s2 = np.cumsum((w * z * z)[:, ::-1], axis=1)[:, ::-1]
    e = s1 / s0
    return ((z - e) * d).sum(1), ((s2 / s0 - e * e) * d).sum(1)


def fit(d, z):
    beta = np.zeros(len(d))
    for _ in range(30):
        u, info = score_info(beta, d, z)
        step = np.clip(u / info, -1, 1)
        beta += step
        if np.max(np.abs(step)) < 1e-9:
            break
    u, info = score_info(beta, d, z)
    assert np.max(np.abs(u / info)) < 1e-6, "Newton did not converge"
    return beta, info


def limit_sigma(tau):
    """Sigma(t) = int_0^t v s0 dLambda0 を数値積分する。戻り値は格子 t と Sigma(t)。"""
    t = np.linspace(0, tau, 1501)
    x, wx = np.polynomial.legendre.leggauss(60)  # z ~ U(-1,1)
    wx = wx / 2
    risk = np.exp(-np.outer(t, np.exp(BETA0 * x)))  # P(T>=t | z)
    base = risk * (1 - t / CMAX)[:, None] * np.exp(BETA0 * x) * wx
    s0 = base.sum(1)
    s1 = (base * x).sum(1)
    s2 = (base * x * x).sum(1)
    f = s2 - s1 ** 2 / s0
    cum = np.concatenate([[0], np.cumsum((f[1:] + f[:-1]) / 2 * np.diff(t))])
    return t, cum


def exp_b():
    rng = np.random.default_rng(20270702)
    n = 1000
    lam = []
    for start in range(0, R, 500):
        z = rng.integers(0, 2, (500, n)).astype(float)
        t = rng.exponential(1.0, (500, n))
        order = np.argsort(t, axis=1)
        t = np.take_along_axis(t, order, 1)
        z = np.take_along_axis(z, order, 1)
        d = t <= 1.0
        beta, _ = fit(d, z)
        s0 = np.cumsum(np.exp(beta[:, None] * z)[:, ::-1], axis=1)[:, ::-1]
        lam.append((d / s0).sum(1))
    lam = np.concatenate(lam)
    theory = (np.e - 1) + 0.25 / (0.25 * (1 - 1 / np.e))
    emp = n * lam.var(ddof=1)
    return {"n": n, "empirical": float(emp), "theory": float(theory),
            "rel_diff": float(emp / theory - 1), "passed": bool(abs(emp / theory - 1) <= 3 * np.sqrt(2 / R))}


def main():
    ss = np.random.SeedSequence(SEED).spawn(4)
    tg, sig = limit_sigma(TAU)
    mcse = np.sqrt(0.95 * 0.05 / R)
    res = {"sigma_tau": float(sig[-1]), "mcse": float(mcse), "rows": []}
    ok = True
    for k, n in enumerate([50, 200, 1000]):
        rng = np.random.default_rng(ss[k])
        betas, ses, us = [], [], []
        for start in range(0, R, 500):
            _, d, z = generate(rng, 500, n)
            b, info = fit(d, z)
            u0, _ = score_info(np.full(500, BETA0), d, z)
            betas.append(b)
            ses.append(1 / np.sqrt(info))
            us.append(u0 / np.sqrt(n))
        b = np.concatenate(betas)
        se = np.concatenate(ses)
        u = np.concatenate(us)
        cover = float(np.mean(np.abs(b - BETA0) <= 1.96 * se))
        row = {"n": n, "cover": cover, "mean_beta": float(b.mean()),
               "sd_root_n": float(b.std(ddof=1) * np.sqrt(n)),
               "var_u": float(u.var(ddof=1))}
        res["rows"].append(row)
        if n >= 200 and abs(cover - 0.95) > 3 * mcse:
            ok = False
    res["exp_b"] = exp_b()
    ok = ok and res["exp_b"]["passed"]
    res["passed"] = ok

    # 道の図（合否には使わない）
    plt.rcParams.update({"font.size": 9})
    fig, axes = plt.subplots(1, 2, figsize=(8, 3), sharey=True)
    rng = np.random.default_rng(ss[3])
    for ax, n in zip(axes, [50, 1000]):
        obs, d, z = generate(rng, 20, n)
        w = np.exp(BETA0 * z)
        s0 = np.cumsum(w[:, ::-1], axis=1)[:, ::-1]
        s1 = np.cumsum((w * z)[:, ::-1], axis=1)[:, ::-1]
        path = np.cumsum((z - s1 / s0) * d, axis=1) / np.sqrt(n)
        for r in range(20):
            keep = obs[r] <= TAU
            ax.step(np.concatenate([[0], obs[r][keep], [TAU]]),
                    np.concatenate([[0], path[r][keep], [path[r][keep][-1]]]),
                    where="post", lw=0.6, alpha=0.7)
        ax.plot(tg, 1.96 * np.sqrt(sig), "k--", lw=1)
        ax.plot(tg, -1.96 * np.sqrt(sig), "k--", lw=1)
        ax.set_title(f"n = {n}")
        ax.set_xlabel("t")
    fig.tight_layout()
    fig.savefig(HERE.parent / "figs" / "ch07_score.pdf", metadata={"CreationDate": None})

    (HERE / "sim_ch07_result.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
