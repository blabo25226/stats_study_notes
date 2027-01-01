"""SV3 第8章（Joint Model II）の数値実験と図の生成。

【実行前に固定する設定・基準・失敗条件】（結果を見た後で変更しない）
目的: 共有変量効果 Joint Model の動的予測と、ランドマーク法（時刻 t_L の直近の測定値を
  共変量にしたコックス回帰＋ブレスロー推定）の予測を、同じ検証データで比べる。

データ（1回の反復ごとに、訓練 n=500 と検証 n_val=4000 を新しく作る）:
  軌跡 m(t) = (beta0+b0) + (beta1+b1) t,  beta0=0, beta1=0.3,
  (b0,b1) ~ N(0, D), D = diag(1.0, 0.09)
  測定 y = m(t_j) + eps, eps ~ N(0, 0.8^2), t_j = 0, 0.5, ..., 4.0（t_j < 観測時刻のみ）
  正しい設定  : lambda(t|b) = 0.1 * exp(0.6 * m(t))            （現在値型）
  誤らせた設定: lambda(t|b) = 0.1 * exp(0.3 * int_0^t m(s) ds)  （累積効果型。当てるのは現在値型）
  訓練の打ち切り C ~ U(2.5, 6.0)（ほかと独立）。検証データは打ち切りなし。
  ランドマーク時点 t_L = 2、予測の終点 u = 4。検証は T > 2 の人だけ（t_j <= 2 の測定を使う）。

方法:
  (i)  Joint Model: 定数基準ハザード、母数 (beta0, beta1, Cholesky(D), log sigma, log lambda0, alpha)。
       積分は、初期値の線形混合モデルの事後分布に節点を合わせた 9x9 点のガウス・エルミート求積、
       BFGS（数値勾配）。収束の判定: success、または勾配の最大成分 < 0.05。
  (ii) ランドマーク・コックス: 訓練データの観測時刻 > 2 の人で、x = y(2)、
       時間は t-2、追跡は min(観測時刻, 4) で打ち切る。ブレスロー推定量で P(T>=4 | T>2, x)。
  オラクル: 真の母数と真の b を知っているときの S(4|b)/S(2|b)。

指標（反復ごと）: ブライアースコア（打ち切りなし）、予測値で5等分した組ごとの
  （実際の生存割合 − 予測の平均）、オラクルとの平均2乗の差。

反復とシード: 各設定でシード3個 x 40反復 = 120反復。
  正しい設定 20270801, 20270802, 20270803 / 誤らせた設定 20270811, 20270812, 20270813。
  モンテカルロ標準誤差 MCSE = 反復間の標準偏差 / sqrt(反復数)。

合格基準（正しい設定）:
  (C1) Joint Model の5組すべてで、|組の差の平均| <= 3 MCSE。
  (C2) オラクルとの平均2乗の差が Joint Model < ランドマーク（対にした差の平均が負で、3 MCSE を超える）。
事前の予想（合否に使わない）:
  (P3) 誤らせた設定では、Joint Model の較正が崩れる
       （5組のうち少なくとも1組で |差の平均| > 3 MCSE）。
失敗条件:
  (F1) 収束した反復の割合が 98% 未満。
  (F2) 各シードの最初の反復で、推定値における対数尤度の 9x9 点と 15x15 点の値の差が 0.5 を超える。

実行: python sim_ch08.py  （verify/sim_ch08_results.json と figs/ch08_*.pdf を作る）
"""
import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import json
import math
import pathlib
import platform
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import scipy
from numpy.polynomial.hermite import hermgauss
from scipy import optimize

BETA = np.array([0.0, 0.3])
DTRUE = np.diag([1.0, 0.09])
SIG = 0.8
LAM0 = 0.1
ALPHA = 0.6
ALPHA_C = 0.3
VISITS = np.arange(9) * 0.5
TL, U_H = 2.0, 4.0
N_TRAIN, N_VAL = 500, 4000
SEEDS = {"correct": [20270801, 20270802, 20270803],
         "cumulative": [20270811, 20270812, 20270813]}
REPS = 40
GRID = np.linspace(0.0, 10.0, 2001)

HERE = pathlib.Path(__file__).resolve().parent
FIGS = HERE.parent / "figs"
OUT_JSON = HERE / "sim_ch08_results.json"
Z = np.column_stack([np.ones_like(VISITS), VISITS])


def grid_rule(q):
    u, w = hermgauss(q)
    U = np.array([(a, b) for a in u for b in u])
    W = np.array([a * b for a in w for b in w])
    return U, W


def cum_haz(t, b0, b1, lam0, alpha):
    """現在値型の累積ハザード。b0, b1 は固定効果を足した切片と傾き。"""
    x = alpha * b1 * t
    small = np.abs(x) < 1e-8
    with np.errstate(over="ignore"):
        ratio = np.where(small, 1.0 + 0.5 * x, np.expm1(x) / np.where(small, 1.0, x))
        return lam0 * np.exp(alpha * b0) * t * ratio


def cum_haz_grid(c0, c1):
    """累積効果型の累積ハザード（格子上の台形則）。形は (人数, 格子点)。"""
    M = c0[:, None] * GRID + 0.5 * c1[:, None] * GRID ** 2
    with np.errstate(over="ignore"):
        h = LAM0 * np.exp(np.minimum(ALPHA_C * M, 50.0))
    H = np.zeros_like(h)
    H[:, 1:] = np.cumsum(0.5 * (h[:, 1:] + h[:, :-1]) * np.diff(GRID), axis=1)
    return H


def simulate(rng, n, kind):
    b = rng.multivariate_normal([0.0, 0.0], DTRUE, size=n)
    c = BETA + b
    E = rng.exponential(size=n)
    if kind == "correct":
        x = ALPHA * c[:, 1]
        base = LAM0 * np.exp(ALPHA * c[:, 0])
        arg = 1.0 + E * x / base
        with np.errstate(divide="ignore", invalid="ignore"):
            T = np.where(np.abs(x) < 1e-10, E / base,
                         np.where(arg > 0, np.log(np.where(arg > 0, arg, 1.0)) / x, np.inf))
        H2 = cum_haz(TL, c[:, 0], c[:, 1], LAM0, ALPHA)
        H4 = cum_haz(U_H, c[:, 0], c[:, 1], LAM0, ALPHA)
    else:
        H = cum_haz_grid(c[:, 0], c[:, 1])
        T = np.full(n, np.inf)
        for i in range(n):
            if E[i] <= H[i, -1]:
                T[i] = np.interp(E[i], H[i], GRID)
        H2 = H[:, int(round(TL / 10.0 * 2000))]
        H4 = H[:, int(round(U_H / 10.0 * 2000))]
    y = c[:, [0]] + c[:, [1]] * VISITS + rng.normal(0.0, SIG, size=(n, len(VISITS)))
    oracle = np.exp(-(H4 - H2))
    return T, y, oracle


def stats_of(y, mask):
    m = mask.astype(float)
    ZtZ = np.einsum("ij,jk,jl->ikl", m, Z, Z)
    Zty = np.einsum("ij,jk->ik", m * y, Z)
    yy = np.sum(m * y * y, axis=1)
    return m.sum(axis=1), ZtZ, Zty, yy


def unpack(th):
    beta = th[:2]
    L = np.array([[math.exp(th[2]), 0.0], [th[3], math.exp(th[4])]])
    return beta, L @ L.T, math.exp(th[5])


def long_post(th, ZtZ, Zty):
    """縦断の部分だけの事後分布 N(mu_i, V_i)。"""
    beta, D, sig = unpack(th)
    V = np.linalg.inv(ZtZ / sig ** 2 + np.linalg.inv(D))
    r = Zty - ZtZ @ beta
    mu = np.einsum("ikl,il->ik", V, r) / sig ** 2
    return mu, V


def lmm_nll(th, ni, ZtZ, Zty, yy):
    beta, D, sig = unpack(th)
    A = ZtZ / sig ** 2 + np.linalg.inv(D)
    Zr = Zty - ZtZ @ beta
    rr = yy - 2 * Zty @ beta + np.einsum("k,ikl,l->i", beta, ZtZ, beta)
    quad = rr / sig ** 2 - np.einsum("ik,ik->i", Zr, np.linalg.solve(A, Zr[..., None])[..., 0]) / sig ** 4
    logdet = 2 * ni * math.log(sig) + np.linalg.slogdet(D)[1] + np.linalg.slogdet(A)[1]
    return 0.5 * float(np.sum(quad + logdet + ni * math.log(2 * math.pi)))


def joint_loglik_factory(ni, ZtZ, Zty, yy, Tobs, delta, mu, V, q):
    U, W = grid_rule(q)
    C = np.linalg.cholesky(V)
    B = mu[:, None, :] + math.sqrt(2.0) * np.einsum("ikl,ql->iqk", C, U)
    logw = np.log(W)[None, :] + np.sum(U * U, axis=1)[None, :]
    logw = logw + math.log(2.0) + np.log(C[:, 0, 0] * C[:, 1, 1])[:, None]
    quadB = np.einsum("iqk,ikl,iql->iq", B, ZtZ, B)

    def nll(th):
        beta, D, sig = unpack(th)
        lam0, alpha = math.exp(th[6]), th[7]
        Zr = Zty - ZtZ @ beta
        rr = yy - 2 * Zty @ beta + np.einsum("k,ikl,l->i", beta, ZtZ, beta)
        ss = rr[:, None] - 2 * np.einsum("iqk,ik->iq", B, Zr) + quadB
        lp_y = -0.5 * ni[:, None] * math.log(2 * math.pi * sig ** 2) - 0.5 * ss / sig ** 2
        Di = np.linalg.inv(D)
        lp_b = -math.log(2 * math.pi) - 0.5 * np.linalg.slogdet(D)[1] - 0.5 * np.einsum("iqk,kl,iql->iq", B, Di, B)
        c0, c1 = beta[0] + B[..., 0], beta[1] + B[..., 1]
        t = Tobs[:, None]
        H = cum_haz(t, c0, c1, lam0, alpha)
        lp_s = delta[:, None] * (th[6] + alpha * (c0 + c1 * t)) - H
        a = logw + lp_y + lp_b + lp_s
        amax = a.max(axis=1, keepdims=True)
        with np.errstate(invalid="ignore"):
            val = -float(np.sum(amax[:, 0] + np.log(np.exp(a - amax).sum(axis=1))))
        return val if np.isfinite(val) else 1e10

    return nll


def fit_joint(Tobs, delta, y, mask, quad_check=False):
    ni, ZtZ, Zty, yy = stats_of(y, mask)
    th0 = np.array([0.0, 0.0, 0.0, 0.0, math.log(0.3), 0.0])
    r = optimize.minimize(lmm_nll, th0, args=(ni, ZtZ, Zty, yy), method="BFGS", options={"gtol": 1e-4})
    lmm = r.x
    mu, V = long_post(lmm, ZtZ, Zty)
    nll = joint_loglik_factory(ni, ZtZ, Zty, yy, Tobs, delta, mu, V, 9)
    init = np.concatenate([lmm, [math.log(delta.sum() / Tobs.sum()), 0.0]])
    res = optimize.minimize(nll, init, method="BFGS", options={"gtol": 1e-3, "maxiter": 200})
    ok = bool(res.success) or float(np.max(np.abs(res.jac))) < 0.05
    diff = None
    if quad_check:
        nll15 = joint_loglik_factory(ni, ZtZ, Zty, yy, Tobs, delta, mu, V, 15)
        diff = abs(nll15(res.x) - res.fun)
    return res.x, ok, diff


def predict_joint(th, y, mask):
    ni, ZtZ, Zty, yy = stats_of(y, mask)
    mu, V = long_post(th[:6], ZtZ, Zty)
    U, W = grid_rule(9)
    C = np.linalg.cholesky(V)
    B = mu[:, None, :] + math.sqrt(2.0) * np.einsum("ikl,ql->iqk", C, U)
    c0, c1 = th[0] + B[..., 0], th[1] + B[..., 1]
    lam0, alpha = math.exp(th[6]), th[7]
    S2 = np.exp(-cum_haz(TL, c0, c1, lam0, alpha))
    S4 = np.exp(-cum_haz(U_H, c0, c1, lam0, alpha))
    return (S4 @ W) / (S2 @ W)


def landmark(Tobs, delta, y, x_new):
    idx = Tobs > TL
    x = y[idx, int(round(TL / 0.5))]
    t = np.minimum(Tobs[idx], U_H) - TL
    d = (delta[idx] > 0) & (Tobs[idx] <= U_H)
    xbar = x.mean()
    x = x - xbar
    order = np.argsort(-t)
    x, t, d = x[order], t[order], d[order].astype(float)
    c = 0.0
    for _ in range(50):
        e = np.exp(c * x)
        s0, s1, s2 = np.cumsum(e), np.cumsum(e * x), np.cumsum(e * x * x)
        m1 = s1 / s0
        score = float(np.sum(d * (x - m1)))
        info = float(np.sum(d * (s2 / s0 - m1 * m1)))
        step = score / info
        c += step
        if abs(step) < 1e-9:
            break
    s0 = np.cumsum(np.exp(c * x))
    Lam = float(np.sum(d / s0))
    return np.exp(-Lam * np.exp(c * (x_new - xbar)))


def metrics(pred, alive, oracle):
    order = np.argsort(pred, kind="stable")
    diffs, preds, obs = [], [], []
    for g in np.array_split(order, 5):
        diffs.append(float(alive[g].mean() - pred[g].mean()))
        preds.append(float(pred[g].mean()))
        obs.append(float(alive[g].mean()))
    return {"brier": float(np.mean((alive - pred) ** 2)),
            "mse_oracle": float(np.mean((pred - oracle) ** 2)),
            "diff": diffs, "pred": preds, "obs": obs}


def one_rep(args):
    kind, seed, r, child = args
    rng = np.random.default_rng(child)
    T, y, _ = simulate(rng, N_TRAIN, kind)
    C = rng.uniform(2.5, 6.0, size=N_TRAIN)
    Tobs = np.minimum(T, C)
    delta = (T <= C).astype(float)
    mask = VISITS[None, :] < Tobs[:, None]
    th, ok, qdiff = fit_joint(Tobs, delta, y, mask, quad_check=(r == 0))
    Tv, yv, orac = simulate(rng, N_VAL, kind)
    keep = Tv > TL
    Tv, yv, orac = Tv[keep], yv[keep], orac[keep]
    maskv = np.broadcast_to(VISITS <= TL, yv.shape)
    alive = (Tv >= U_H).astype(float)
    pj = predict_joint(th, yv, maskv)
    pl = landmark(Tobs, delta, y, yv[:, int(round(TL / 0.5))])
    return {"kind": kind, "seed": seed, "ok": ok, "qdiff": qdiff, "alpha": float(th[7]),
            "n_val": int(keep.sum()), "event_rate": float(delta.mean()),
            "JM": metrics(pj, alive, orac), "LM": metrics(pl, alive, orac)}


def summarise(rows):
    out = {"reps": len(rows), "conv": float(np.mean([r["ok"] for r in rows])),
           "alpha_mean": float(np.mean([r["alpha"] for r in rows])),
           "alpha_mcse": float(np.std([r["alpha"] for r in rows], ddof=1) / math.sqrt(len(rows))),
           "n_val_mean": float(np.mean([r["n_val"] for r in rows])),
           "event_rate": float(np.mean([r["event_rate"] for r in rows])),
           "qdiff_max": max(r["qdiff"] for r in rows if r["qdiff"] is not None)}

    def ms(a):
        a = np.asarray(a)
        return [a.mean(axis=0).tolist(), (a.std(axis=0, ddof=1) / math.sqrt(len(a))).tolist()]

    for m in ("JM", "LM"):
        out[m] = {k: ms([r[m][k] for r in rows]) for k in ("brier", "mse_oracle", "diff", "pred", "obs")}
    for k in ("brier", "mse_oracle"):
        out["paired_" + k] = ms([r["JM"][k] - r["LM"][k] for r in rows])
    return out


def make_figures(res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "MS Gothic"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["pdf.fonttype"] = 42

    # 図1: 動的予測（人工の1人。母数は正しい設定の真の値）
    yt = np.array([0.1, 0.5, 0.2, 1.1, 1.6, 2.4, 2.9])
    times = VISITS[:7]
    U, W = grid_rule(30)
    fig, ax = plt.subplots(1, 2, figsize=(9.0, 3.1))
    ax[0].plot(times, yt, "ko", ms=4)
    for t, col in zip([0.5, 2.0, 3.0], ["#1f6fb4", "#d9822b", "#b03030"]):
        m = (times <= t).astype(float)[None, :]
        Zs = Z[:7]
        ZtZ = np.einsum("ij,jk,jl->ikl", m, Zs, Zs)
        Zty = np.einsum("ij,jk->ik", m * yt[None, :], Zs)
        th = np.array([BETA[0], BETA[1], 0.0, 0.0, math.log(0.3), math.log(SIG)])
        mu, V = long_post(th, ZtZ, Zty)
        C = np.linalg.cholesky(V[0])
        B = mu[0] + math.sqrt(2.0) * U @ C.T
        c0, c1 = BETA[0] + B[:, 0], BETA[1] + B[:, 1]
        u = np.linspace(t, 6.0, 120)
        S = np.exp(-cum_haz(u[:, None], c0[None, :], c1[None, :], LAM0, ALPHA))
        pi = (S @ W) / (S[0] @ W)
        ax[1].plot(u, pi, color=col, lw=1.8, label=f"t = {t:g} までの測定")
        ax[1].plot([t], [1.0], "o", color=col, ms=4)
        ax[0].axvline(t, color=col, ls=":", lw=1.2)
    ax[0].set_xlabel("時刻（年）")
    ax[0].set_ylabel("検査値 y")
    ax[0].set_title("人工のデータ（1人分の測定）", fontsize=10)
    ax[1].set_xlabel("u（年）")
    ax[1].set_ylabel("π(u | t)")
    ax[1].set_ylim(0, 1.05)
    ax[1].legend(fontsize=8, frameon=False)
    ax[1].set_title("動的予測の曲線", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIGS / "ch08_intro.pdf")
    plt.close(fig)

    # 図2: 較正
    fig, ax = plt.subplots(1, 2, figsize=(8.4, 3.4))
    for a, kind, title in zip(ax, ["correct", "cumulative"], ["正しい設定（現在値型）", "誤らせた設定（真は累積型）"]):
        s = res[kind]
        a.plot([0, 1], [0, 1], color="0.6", lw=1)
        for m, mk, lab in [("JM", "o", "Joint Model"), ("LM", "s", "ランドマーク")]:
            p = np.array(s[m]["pred"][0])
            o = np.array(s[m]["obs"][0])
            a.errorbar(p, o, yerr=3 * np.array(s[m]["diff"][1]), fmt=mk + "-", ms=4, lw=1, capsize=2, label=lab)
        a.set_xlabel("予測の平均")
        a.set_ylabel("実際の生存割合")
        a.set_xlim(0, 1)
        a.set_ylim(0, 1)
        a.set_title(title, fontsize=10)
        a.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(FIGS / "ch08_calib.pdf")
    plt.close(fig)

    # 図3: 潜在 OU の道とフィルタ（人工のデータ）
    rng = np.random.default_rng(20270899)
    omega, v, sig = 1.0, 1.0, 0.5
    fine = np.linspace(0, 8, 801)
    path = np.empty_like(fine)
    path[0] = rng.normal(0, math.sqrt(v))
    for k in range(1, len(fine)):
        a_k = math.exp(-omega * (fine[k] - fine[k - 1]))
        path[k] = a_k * path[k - 1] + rng.normal(0, math.sqrt(v * (1 - a_k ** 2)))
    obs_i = np.array([0, 60, 110, 210, 300, 330, 480, 620, 690, 800])
    r_obs = path[obs_i] + rng.normal(0, sig, size=len(obs_i))
    mean, var = np.empty_like(fine), np.empty_like(fine)
    m, P, last, j = 0.0, v, 0.0, 0
    for k, t in enumerate(fine):
        a_k = math.exp(-omega * (t - last))
        m, P, last = a_k * m, a_k ** 2 * P + v * (1 - a_k ** 2), t
        if j < len(obs_i) and k == obs_i[j]:
            K = P / (P + sig ** 2)
            m, P, j = m + K * (r_obs[j] - m), (1 - K) * P, j + 1
        mean[k], var[k] = m, P
    fig, a = plt.subplots(figsize=(8.4, 2.9))
    a.fill_between(fine, mean - 2 * np.sqrt(var), mean + 2 * np.sqrt(var), color="#1f6fb4", alpha=0.18, label="±2 標準偏差")
    a.plot(fine, path, color="0.35", lw=0.9, label="真の道 U")
    a.plot(fine, mean, color="#1f6fb4", lw=1.6, label="フィルタの平均")
    a.plot(fine[obs_i], r_obs, "ko", ms=4, label="測定")
    a.set_xlabel("時刻")
    a.legend(fontsize=8, frameon=False, ncol=4, loc="upper center")
    a.set_ylim(-3.2, 4.2)
    fig.tight_layout()
    fig.savefig(FIGS / "ch08_filter.pdf")
    plt.close(fig)


def main():
    t0 = time.time()
    jobs = []
    for kind, seeds in SEEDS.items():
        for seed in seeds:
            for r, child in enumerate(np.random.SeedSequence(seed).spawn(REPS)):
                jobs.append((kind, seed, r, child))
    with ProcessPoolExecutor(max_workers=max(1, min(16, (os.cpu_count() or 2) - 2))) as ex:
        rows = list(ex.map(one_rep, jobs, chunksize=1))
    res = {k: summarise([r for r in rows if r["kind"] == k]) for k in SEEDS}
    c = res["correct"]
    d, se = np.array(c["JM"]["diff"][0]), np.array(c["JM"]["diff"][1])
    res["C1_pass"] = bool(np.all(np.abs(d) <= 3 * se))
    pm, ps = c["paired_mse_oracle"]
    res["C2_pass"] = bool(pm < 0 and abs(pm) > 3 * ps)
    w = res["cumulative"]
    res["P3_observed"] = bool(np.any(np.abs(w["JM"]["diff"][0]) > 3 * np.array(w["JM"]["diff"][1])))
    res["F1_fail"] = bool(min(c["conv"], w["conv"]) < 0.98)
    res["F2_fail"] = bool(max(c["qdiff_max"], w["qdiff_max"]) > 0.5)
    res["env"] = {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
                  "seconds": round(time.time() - t0, 1)}
    OUT_JSON.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    make_figures(res)
    for k in SEEDS:
        s = res[k]
        print(k, "reps", s["reps"], "conv", s["conv"], "alpha %.3f(%.3f)" % (s["alpha_mean"], s["alpha_mcse"]),
              "nval %.0f ev %.3f qdiff %.4f" % (s["n_val_mean"], s["event_rate"], s["qdiff_max"]))
        for m in ("JM", "LM"):
            print("  ", m, "brier %.5f(%.5f)" % tuple(s[m]["brier"]), "mse %.6f(%.6f)" % tuple(s[m]["mse_oracle"]))
            print("     diff", np.round(s[m]["diff"][0], 4).tolist(), "se", np.round(s[m]["diff"][1], 4).tolist())
            print("     pred", np.round(s[m]["pred"][0], 3).tolist(), "obs", np.round(s[m]["obs"][0], 3).tolist())
        print("   paired brier", s["paired_brier"], "paired mse", s["paired_mse_oracle"])
    print({k: res[k] for k in ("C1_pass", "C2_pass", "P3_observed", "F1_fail", "F2_fail", "env")})


if __name__ == "__main__":
    main()
