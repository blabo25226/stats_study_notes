"""第11章の乱数実験。

実行: python verify/sim_ch11.py   （第1版 フォルダで。図は figs/ch11_sim.pdf、結果は verify/sim_ch11_result.json）

合否の基準とシードは、実行の前にこのファイルに固定した（結果を見た後に変えない）。
シード 20261231。実験ごと・かたまりごとに SeedSequence.spawn で独立な流れを作る。
比べる粗い道は、細かい増分を足し合わせて作る（同じブラウン運動）。
離散化の誤差は理論値（式、または決定論的な数値解）との差、統計誤差は標準誤差で分けて扱う。

E1  dX = 0.5X dt + 0.5X dW, X0=1, T=1。f = max(X-1,0)（リプシッツ）と 1{X>=1}（不連続）。
    h_l=2^-l, l=0..9, 各水準 M=200000。V_l=Var(f(細)-f(粗))。l=3..9 の log2 V_l を l に回帰した傾きを -β とする。
    基準: オイラー・丸山法の f リプシッツ β=1.0±0.15、ミルシュタイン法 β=2.0±0.15、
    オイラー・丸山法の不連続 f β=0.5±0.15、独立な道どうしの差 β=0.0±0.15。
    傾きの標準誤差は、標本を10組に分けて組ごとに回帰した傾きから求める。
E2  E1 の f=max(X-1,0)、オイラー・丸山法。ε=0.008,0.004,0.002,0.001。
    水準 l の偏りの推定 |Σ_{k=l+1}^{9} m_k + m_9|（m_k は E1 の水準差の平均）が ε/√2 以下の最小の l を L とする。
    M_l=ceil(2 ε^-2 sqrt(V_l/C_l) Σ sqrt(V_k C_k))、C_l=N_l+N_{l-1}（刻みの数）。
    通常の方法は同じ L で M=ceil(2 Var f(Y_{N_L})/ε^2)、費用 M N_L。
    マルチレベル推定量を独立に100回作り、厳密値との2乗平均平方根の誤差を測る。
    基準: 4つの ε すべてで、誤差 <= 1.2 ε。
E3  X=0.3t+W、水準 B=1、T=1。P(max>=1) を h=1/4,1/16,1/64、M=10^6 で、
    (a) 格子点だけ (b) ブラウン橋の補正。
    基準: (b) は解析解との差 <= 3.3 SE、(a) は格子点だけの確率の数値積分値との差 <= 3.3 SE。SE <= 1% × 理論値。
E4  P(W_1>=4) をドリフト 4 の重点サンプリング、M=10^5。
    基準: |推定-理論| <= 3.3 SE、SE <= 2% × 理論値。有効標本数は観察（理論の極限と並べる）。
E5  CIR kappa=1, theta=0.2, nu=0.6, x=0.05, t=1 の厳密な抽出、M=10^6。
    基準: 平均と分散が第7章の式と 3.5 SE 以内、SE <= 1% × 理論値。
E6  dY=sin(Y)dt+dW, Y0=1, T=1 の厳密アルゴリズム。提案 10^6 回。
    基準: E Y_T と E Y_T^2 が後退方程式の差分解と 3.5 SE 以内、採択率が式の値と 3.5 SE 以内。SE <= 1% × 理論値。
E7  間引き: X は OU (dX=-X dt+dW, X0=1)、k(x)=min(x^2,4)、T=1、M=2×10^5。
    基準: 生存確率が後退方程式の差分解と 3.3 SE 以内、SE <= 1% × 理論値。
"""
import json
import math
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy import stats
from scipy.linalg import solve_banded

SEED = 20261231
HERE = pathlib.Path(__file__).resolve().parent
MU, NU = 0.5, 0.5
NB = 10
LMAX = 9


def call(x):
    return np.maximum(x - 1.0, 0.0)


def level_pair(rng, l, n):
    """水準 l の細かい道と粗い道（同じ増分）。戻り値: (オイラー細, 粗, ミルシュタイン細, 粗)"""
    N = 2 ** l
    h = 1.0 / N
    ef = np.ones(n)
    mf = np.ones(n)
    ec = np.ones(n)
    mc = np.ones(n)

    def em(y, d, hh):
        return y * (1 + MU * hh + NU * d)

    def mil(y, d, hh):
        return y * (1 + MU * hh + NU * d + 0.5 * NU * NU * (d * d - hh))

    if l == 0:
        d = rng.standard_normal(n)
        return em(ef, d, 1.0), None, mil(mf, d, 1.0), None
    for _ in range(N // 2):
        d1 = rng.standard_normal(n) * math.sqrt(h)
        d2 = rng.standard_normal(n) * math.sqrt(h)
        ef = em(em(ef, d1, h), d2, h)
        mf = mil(mil(mf, d1, h), d2, h)
        ec = em(ec, d1 + d2, 2 * h)
        mc = mil(mc, d1 + d2, 2 * h)
    return ef, ec, mf, mc


def task_e1(args):
    l, block, ss = args
    rng = np.random.default_rng(ss)
    n = 20000
    ef, ec, mf, mc = level_pair(rng, l, n)
    if l == 0:
        d_call = call(ef)
        d_mil = call(mf)
        d_ind = (ef >= 1).astype(float)
        ind_pair = d_call
    else:
        d_call = call(ef) - call(ec)
        d_mil = call(mf) - call(mc)
        d_ind = (ef >= 1).astype(float) - (ec >= 1).astype(float)
        # 独立な道どうし
        ef2 = level_pair(rng, l, n)[0]
        ind_pair = call(ef2) - call(ec)
    out = {}
    for k, v in (("call", d_call), ("mil", d_mil), ("ind", d_ind), ("indep", ind_pair)):
        out[k] = (float(v.mean()), float(v.var(ddof=1)))
    out["fine_var"] = float(call(ef).var(ddof=1))
    return l, block, out


def task_mlmc(args):
    Ms, ss = args
    rng = np.random.default_rng(ss)
    est = 0.0
    for l, M in enumerate(Ms):
        total, done = 0.0, 0
        while done < M:
            n = min(M - done, 50000)
            ef, ec, _, _ = level_pair(rng, l, n)
            total += float((call(ef) - (0 if ec is None else call(ec))).sum())
            done += n
        est += total / M
    return est


def task_e3(args):
    N, ss = args
    rng = np.random.default_rng(ss)
    n = 100000
    h = 1.0 / N
    x = np.zeros(n)
    below = np.ones(n, dtype=bool)
    surv = np.ones(n)
    for _ in range(N):
        y = x + 0.3 * h + math.sqrt(h) * rng.standard_normal(n)
        below &= y < 1
        p = np.where((x < 1) & (y < 1), np.exp(-2 * (1 - x) * (1 - y) / h), 1.0)
        surv *= 1 - p
        x = y
    a = (~below).astype(float)
    b = 1 - surv
    return N, (a.sum(), (a * a).sum(), b.sum(), (b * b).sum(), n)


def sin_exact(args):
    ss, n = args
    rng = np.random.default_rng(ss)
    x, T, lo, M = 1.0, 1.0, -0.5, 9.0 / 8.0
    # 終点 y の密度 h(y) ∝ exp(-cos y - (y-x)^2/(2T)) を、N(x,T) からの棄却で引く
    ys = []
    got = 0
    while got < n:
        z = x + math.sqrt(T) * rng.standard_normal(2 * n)
        keep = z[rng.random(2 * n) < np.exp(-np.cos(z) - 1.0)]
        ys.append(keep)
        got += keep.size
    y = np.concatenate(ys)[:n]
    K = rng.poisson(M * T, n)
    kmax = int(K.max())
    U = rng.random((n, kmax)) * T
    U[np.arange(kmax)[None, :] >= K[:, None]] = np.inf
    U.sort(axis=1)
    ok = np.ones(n, dtype=bool)
    prev_t = np.zeros(n)
    prev_w = np.full(n, x)
    for j in range(kmax):
        idx = np.nonzero(ok & (j < K))[0]
        if idx.size == 0:
            continue
        s, w, t = prev_t[idx], prev_w[idx], U[idx, j]
        mean = w + (t - s) / (T - s) * (y[idx] - w)
        var = (t - s) * (T - t) / (T - s)
        new = mean + np.sqrt(var) * rng.standard_normal(idx.size)
        V = rng.random(idx.size) * M
        phi = 0.5 * (np.sin(new) ** 2 + np.cos(new))
        ok[idx[V < phi - lo]] = False
        prev_t[idx], prev_w[idx] = t, new
    a = y[ok]
    return (a.size, a.sum(), (a ** 2).sum(), (a ** 4).sum(), n)


def task_e7(args):
    ss, n = args
    rng = np.random.default_rng(ss)
    Kbar, T = 4.0, 1.0
    x = np.ones(n)
    t = np.zeros(n)
    alive = np.ones(n, dtype=bool)
    active = np.arange(n)
    while active.size:
        s = t[active] + rng.exponential(1 / Kbar, active.size)
        inside = s <= T
        active, s = active[inside], s[inside]
        dt = s - t[active]
        m = np.exp(-dt)
        xn = x[active] * m + np.sqrt((1 - m * m) / 2) * rng.standard_normal(active.size)
        x[active], t[active] = xn, s
        kill = rng.random(active.size) < np.minimum(xn ** 2, 4) / Kbar
        alive[active[kill]] = False
        active = active[~kill]
    return int(alive.sum()), n


def backward_pde(drift, kill, terminal, x0, T=1.0, L=9.0, dx=0.005, nt=2000):
    """u_s = drift u_x + u_xx/2 - kill u（s は残り時間）をクランク・ニコルソン法で解く。"""
    xs = np.arange(-L, L + dx / 2, dx)
    u = terminal(xs)
    a, k = drift(xs), kill(xs)
    dt = T / nt
    lo = -a / (2 * dx) + 0.5 / dx ** 2
    di = -1.0 / dx ** 2 - k
    up = a / (2 * dx) + 0.5 / dx ** 2
    ab = np.zeros((3, xs.size))
    ab[0, 1:] = -0.5 * dt * up[:-1]
    ab[1, :] = 1 - 0.5 * dt * di
    ab[2, :-1] = -0.5 * dt * lo[1:]
    ab[1, 0], ab[0, 1], ab[1, -1], ab[2, -2] = 1, 0, 1, 0
    for _ in range(nt):
        r = u + 0.5 * dt * di * u
        r[1:] += 0.5 * dt * lo[1:] * u[:-1]
        r[:-1] += 0.5 * dt * up[:-1] * u[1:]
        r[0], r[-1] = u[0], u[-1]
        u = solve_banded((1, 1), ab, r)
    return float(np.interp(x0, xs, u))


def grid_only_prob(N, mu=0.3, B=1.0, T=1.0, L=8.0, q=400):
    """格子点で B 未満にとどまる確率を数値積分（ガウス・ルジャンドル）で求め、1 から引く。"""
    h = T / N
    z, w = np.polynomial.legendre.leggauss(q)
    xs = (z + 1) / 2 * (B + L) - L
    ws = w * (B + L) / 2
    def dens(d):
        return np.exp(-(d - mu * h) ** 2 / (2 * h)) / math.sqrt(2 * math.pi * h)
    p = dens(xs - 0.0)
    K = dens(xs[None, :] - xs[:, None])
    for _ in range(N - 1):
        p = (p * ws) @ K
    return float(1 - (p * ws).sum())


def main():
    print("numpy", np.__version__, "python", sys.version.split()[0])
    root = np.random.SeedSequence(SEED)
    s1, s2, s3, s4, s5, s6, s7 = root.spawn(7)
    res, fails = {}, []

    def judge(name, ok):
        if not ok:
            fails.append(name)

    exact_call = math.exp(MU) * stats.norm.cdf((MU + NU * NU / 2) / NU) - stats.norm.cdf((MU - NU * NU / 2) / NU)
    res["exact_call"] = float(exact_call)
    with ProcessPoolExecutor() as ex:
        # E1
        jobs = [(l, b) for l in range(LMAX + 1) for b in range(NB)]
        seeds = s1.spawn(len(jobs))
        raw = {}
        for l, b, out in ex.map(task_e1, [(l, b, s) for (l, b), s in zip(jobs, seeds)]):
            raw[(l, b)] = out
        means, V, fine_var = {}, {}, []
        for k in ("call", "mil", "ind", "indep"):
            means[k] = [float(np.mean([raw[(l, b)][k][0] for b in range(NB)])) for l in range(LMAX + 1)]
            V[k] = [float(np.mean([raw[(l, b)][k][1] for b in range(NB)])) for l in range(LMAX + 1)]
        fine_var = [float(np.mean([raw[(l, b)]["fine_var"] for b in range(NB)])) for l in range(LMAX + 1)]
        ls = np.arange(3, LMAX + 1)
        target = {"call": 1.0, "mil": 2.0, "ind": 0.5, "indep": 0.0}
        res["beta"] = {}
        for k, tv in target.items():
            beta = -np.polyfit(ls, np.log2([V[k][l] for l in ls]), 1)[0]
            per = [-np.polyfit(ls, np.log2([raw[(l, b)][k][1] for l in ls]), 1)[0] for b in range(NB)]
            se = np.std(per, ddof=1) / math.sqrt(NB)
            res["beta"][k] = [float(beta), float(se)]
            judge("E1 " + k, abs(beta - tv) <= 0.15)
        res["V"] = V
        # 図の誤差の棒に使う V_l の標準誤差（10組のばらつきから）
        res["V_se"] = {k: [float(np.std([raw[(l, b)][k][1] for b in range(NB)], ddof=1) / math.sqrt(NB))
                           for l in range(LMAX + 1)] for k in target}
        res["means"] = means
        # E2
        m = means["call"]
        bias = [abs(sum(m[l + 1:]) + m[LMAX]) for l in range(LMAX)]
        res["bias"] = [float(b) for b in bias]
        C = [1.0] + [2 ** l + 2 ** (l - 1) for l in range(1, LMAX + 1)]
        res["mlmc"] = []
        for eps, se in zip((0.008, 0.004, 0.002, 0.001), s2.spawn(4)):
            L = next(l for l in range(LMAX) if bias[l] <= eps / math.sqrt(2))
            S = sum(math.sqrt(V["call"][l] * C[l]) for l in range(L + 1))
            Ms = [max(2, math.ceil(2 / eps ** 2 * math.sqrt(V["call"][l] / C[l]) * S)) for l in range(L + 1)]
            cost = sum(M * c for M, c in zip(Ms, C))
            Mst = math.ceil(2 * fine_var[L] / eps ** 2)
            cost_st = Mst * 2 ** L
            ests = list(ex.map(task_mlmc, [(Ms, s) for s in se.spawn(100)]))
            rmse = float(np.sqrt(np.mean((np.array(ests) - exact_call) ** 2)))
            res["mlmc"].append(dict(eps=eps, L=L, M=Ms, cost=cost, M_std=Mst, cost_std=cost_st,
                                    rmse=rmse, mean_err=float(np.mean(ests) - exact_call)))
            judge(f"E2 eps={eps}", rmse <= 1.2 * eps)
        # E3
        exact_hit = stats.norm.cdf(-0.7) + math.exp(0.6) * stats.norm.cdf(-1.3)
        res["hit_exact"] = float(exact_hit)
        res["hit"] = []
        for N, se in zip((4, 16, 64), s3.spawn(3)):
            parts = [r[1] for r in ex.map(task_e3, [(N, s) for s in se.spawn(10)])]
            A = np.sum(np.array(parts), axis=0)
            n = A[4]
            row = dict(N=N, grid_theory=grid_only_prob(N))
            for key, i, th in (("grid", 0, row["grid_theory"]), ("bridge", 2, exact_hit)):
                mean = A[i] / n
                sem = math.sqrt((A[i + 1] / n - mean ** 2) / n)
                row[key] = [float(mean), float(sem)]
                judge(f"E3 {key} N={N}", abs(mean - th) <= 3.3 * sem and sem <= 0.01 * th)
            res["hit"].append(row)
        # E4
        rng = np.random.default_rng(s4)
        M, a = 100000, 4.0
        W = rng.standard_normal(M)
        w = np.exp(-a * W - a * a / 2)
        f = (W + a >= 4).astype(float)
        fw = f * w
        p = stats.norm.sf(4)
        est, sem = fw.mean(), fw.std(ddof=1) / math.sqrt(M)
        res["is"] = dict(p=float(p), est=float(est), se=float(sem),
                         ess_w=float(w.sum() ** 2 / (w ** 2).sum()), ess_fw=float(fw.sum() ** 2 / (fw ** 2).sum()),
                         plain_hits=int((W >= 4).sum()))
        judge("E4", abs(est - p) <= 3.3 * sem and sem <= 0.02 * p)
        # E5
        rng = np.random.default_rng(s5)
        kap, th, nu, x, t, n = 1.0, 0.2, 0.6, 0.05, 1.0, 10 ** 6
        c = nu ** 2 * (1 - math.exp(-kap * t)) / (4 * kap)
        d = 4 * kap * th / nu ** 2
        lam = x * math.exp(-kap * t) / c
        Kp = rng.poisson(lam / 2, n)
        X = c * rng.gamma(d / 2 + Kp, 2.0)
        mt = th + (x - th) * math.exp(-kap * t)
        vt = nu ** 2 * th / (2 * kap) * (1 - math.exp(-2 * kap * t)) + nu ** 2 * (x - th) / kap * (math.exp(-kap * t) - math.exp(-2 * kap * t))
        m1, v1 = X.mean(), X.var()
        se_m = math.sqrt(v1 / n)
        se_v = math.sqrt((np.mean((X - m1) ** 4) - v1 ** 2) / n)
        res["cir"] = dict(mean=[float(m1), se_m, mt], var=[float(v1), float(se_v), vt], d=d, c=c, lam=lam)
        judge("E5 mean", abs(m1 - mt) <= 3.5 * se_m and se_m <= 0.01 * mt)
        judge("E5 var", abs(v1 - vt) <= 3.5 * se_v and se_v <= 0.01 * vt)
        # E6
        parts = list(ex.map(sin_exact, [(s, 100000) for s in s6.spawn(10)]))
        A = np.sum(np.array(parts, dtype=float), axis=0)
        na, n = A[0], A[4]
        m1, m2, m4 = A[1] / na, A[2] / na, A[3] / na
        se1 = math.sqrt((m2 - m1 ** 2) / na)
        se2 = math.sqrt((m4 - m2 ** 2) / na)
        zero = lambda z: 0 * z
        r1 = backward_pde(np.sin, zero, lambda z: z.copy(), 1.0)
        r2 = backward_pde(np.sin, zero, lambda z: z ** 2, 1.0)
        ys = np.linspace(-12, 14, 260001)
        ch = np.trapz(np.exp(1 - np.cos(ys) - (ys - 1) ** 2 / 2), ys)
        pacc = math.sqrt(2 * math.pi) * math.exp(1 - math.cos(1.0) - 0.5) / ch
        ar = na / n
        se_a = math.sqrt(ar * (1 - ar) / n)
        res["br"] = dict(m1=[m1, se1, r1], m2=[m2, se2, r2], acc=[ar, se_a, pacc], n=n)
        judge("E6 m1", abs(m1 - r1) <= 3.5 * se1 and se1 <= 0.01 * r1)
        judge("E6 m2", abs(m2 - r2) <= 3.5 * se2 and se2 <= 0.01 * r2)
        judge("E6 acc", abs(ar - pacc) <= 3.5 * se_a and se_a <= 0.01 * pacc)
        # E7
        parts = list(ex.map(task_e7, [(s, 20000) for s in s7.spawn(10)]))
        k, n = np.sum(np.array(parts), axis=0)
        ref = backward_pde(lambda z: -z, lambda z: np.minimum(z ** 2, 4), np.ones_like, 1.0)
        ph = k / n
        se = math.sqrt(ph * (1 - ph) / n)
        res["thin"] = [float(ph), se, ref]
        judge("E7", abs(ph - ref) <= 3.3 * se and se <= 0.01 * ref)

    res["fails"] = fails
    (HERE / "sim_ch11_result.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    figure(res)
    short = {k: v for k, v in res.items() if k not in ("V", "means")}
    print(json.dumps(short, default=float))
    print("fails:", fails)
    sys.exit(1 if fails else 0)


def figure(res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "Yu Gothic", "font.size": 8.5, "pdf.fonttype": 42,
                         "axes.unicode_minus": False})
    fig, ax = plt.subplots(1, 2, figsize=(7.4, 3.2))
    ls = np.arange(1, LMAX + 1)
    for k, lab, mk in (("indep", "独立な道", "x"), ("ind", "オイラー・指示関数", "s"),
                       ("call", "オイラー・コール型", "o"), ("mil", "ミルシュタイン・コール型", "^")):
        ax[0].errorbar(ls, [res["V"][k][l] for l in ls], yerr=[2.262 * res["V_se"][k][l] for l in ls],
                       marker=mk, ms=3.5, lw=1, capsize=2, label=lab)
    # 理論の傾き 2^(-beta l) の参照線（l=3 で実測値の 1.8 倍の高さに置き、重ならないようにする）
    lr = np.arange(3, LMAX + 1)
    for k, beta, sty, lab in (("ind", 0.5, ":", "傾き -1/2"), ("call", 1.0, "--", "傾き -1"),
                              ("mil", 2.0, "-.", "傾き -2")):
        fac = 1.8 if k != "mil" else 0.45
        ax[0].plot(lr, fac * res["V"][k][3] * 2.0 ** (-beta * (lr - 3)), sty, color="0.45", lw=1, label=lab)
    ax[0].set_yscale("log")
    ax[0].set_ylim(2e-7, 8)
    ax[0].set_xlabel("水準 $\\ell$")
    ax[0].set_ylabel("水準差の分散 $V_\\ell$")
    ax[0].legend(fontsize=5.8, ncol=2, loc="lower left")
    e = [r["eps"] for r in res["mlmc"]]
    ax[1].loglog(e, [r["cost_std"] * r["eps"] ** 2 for r in res["mlmc"]], "o-", ms=3.5, lw=1, label="通常の方法")
    ax[1].loglog(e, [r["cost"] * r["eps"] ** 2 for r in res["mlmc"]], "^-", ms=3.5, lw=1, label="マルチレベル法")
    ax[1].set_xticks(e, [f"{v:g}" for v in e])
    ax[1].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax[1].set_xlabel("許容誤差 $\\varepsilon$")
    ax[1].set_ylabel("費用 $\\times\\ \\varepsilon^2$")
    ax[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(HERE.parent / "figs" / "ch11_sim.pdf")


if __name__ == "__main__":
    main()
