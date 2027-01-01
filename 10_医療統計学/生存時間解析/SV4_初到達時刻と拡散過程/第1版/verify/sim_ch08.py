"""SV4 第8章の数値実験。

下の設定・合格の基準・失敗の条件・乱数の種は、実行の前に書いて固定した。結果を見た後で変えない。

共通: 種は 20270201, 20270202, 20270203 の3個。不一致があれば終了コード1。

(i) 定数ドリフトのブラウン運動 X = x0 - mu t + sigma W。x0=2, mu=0.5, sigma=1（x0, sigma は既知、mu を推定）。
    測定は時刻 1,2,3（誤差なし、発症していなければ測る）、打ち切りは c=4。1データ n=400 人、各種で R=400 データ。
    データは厳密に作る（T は逆ガウス分布、T を与えた道は3次元ベッセル橋）。
    推定量: 発症時刻だけ / 測定値だけ（生き残りを無視）/ 両方を使う正しい尤度。
    合格の基準（種ごと）:
      A1 正しい尤度の平均と真値の差が 4 MCSE 以内
      A2 発症時刻だけの平均と真値の差が 4 MCSE 以内
      A3 無視した推定の平均が、先に数値積分で求めた極限から 4 MCSE + 0.005 以内
      A4 無視した推定の平均が、真値より 4 MCSE を超えて小さい
      A5 正しい尤度と発症時刻だけの標準偏差が、情報量から出した (n I)^(-1/2) の 0.85 倍から 1.15 倍の間

(ii) 潜在OU過程 dX = -theta (X - m) dt + sigma dW、0で吸収。x0=2, theta=0.5, m=1, sigma=1（既知）。
    測定は時刻 1..5、Z = X + 誤差（標準偏差 0.3、既知）。打ち切り 6。発症時刻は幅 0.25 の区間で記録。
    1データ n=300 人、各種で R=100 データ。データは刻み 0.002（OU の厳密な推移と橋の通過確率）で作る。
    尤度: y の格子（幅 0.1、(0,7]）と刻み 0.125 の遷移行列（橋の補正つき）の前向き再帰。
    母数の範囲 theta∈[0.05,3], m∈[0.05,5]。
    合格の基準:
      B0 格子の誤差: 真の母数での S(t)（t=1..6）が、幅 0.05・刻み 1/32 の計算と 0.005 以内で合う
      B1（種ごと）theta の推定の標準偏差が、測定を加えた方が小さい
      B2（種ごと）m の推定の標準偏差が、測定を加えた方が小さい

(iii) 負の対照: dY = b_c(Y) dt + dB、b_c は h_c(x)=1+c(exp(2 mu x)-1) の h 変換。mu=0.5, x0=1, 観察の終わり 8。
    c=0.3 と c=2 で各 20000 人、刻み 0.002 のオイラー法（1刻みごとの通過確率の補正つき）。
    合格の基準（種ごと）:
      C1 発症者の T の2標本コルモゴロフ・スミルノフ統計量が 1.95 sqrt((n1+n2)/(n1 n2)) 以下
      C2 各 c の発症割合が P(T<=8)/h_c(x0) と 4 標準誤差 + 0.005 以内
      C3（正の対照）2つの c の発症割合の差が 4 標準誤差を超える
"""
import json
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.integrate import quad
from scipy.optimize import minimize, minimize_scalar
from scipy.stats import ks_2samp, norm

SEEDS = [20270201, 20270202, 20270203]
HERE = pathlib.Path(__file__).resolve().parent

# ---------- (i) ----------
X0, MU, CEN, TMEAS = 2.0, 0.5, 4.0, (1.0, 2.0, 3.0)


def surv(t, x, mu):
    r = np.sqrt(t)
    return norm.cdf((x - mu * t) / r) - np.exp(2 * mu * x + norm.logcdf((-x - mu * t) / r))


def pab(t, x, y, mu):
    return norm.pdf(y, x - mu * t, np.sqrt(t)) * (-np.expm1(-2 * x * y / t))


def theory_i():
    # 無視した推定の極限 E[x0 - X_{t_m}] / E[t_m]
    num, den, t_prev = 0.0, 0.0, 0.0
    for t in TMEAS:
        e_now = quad(lambda y: y * pab(t, X0, y, MU), 0, 30)[0]
        if t_prev == 0.0:
            e_prev = X0 * surv(t, X0, MU)
        else:
            e_prev = quad(lambda x: x * pab(t_prev, X0, x, MU) * surv(t - t_prev, x, MU), 0, 30)[0]
        num += e_prev - e_now
        den += surv(t, X0, MU) * (t - t_prev)
        t_prev = t
    erho = quad(lambda t: surv(t, X0, MU), 0, CEN)[0]

    def var_c(x, u):
        m = [quad(lambda y: y ** k * pab(u, x, y, MU), 0, 30)[0] for k in range(3)]
        return m[2] / m[0] - (m[1] / m[0]) ** 2, m[0]

    v, s = var_c(X0, CEN)
    i_time = erho - s * v

    def inner(x):
        vv, s1 = var_c(x, CEN - TMEAS[-1])
        return pab(TMEAS[-1], X0, x, MU) * s1 * vv

    i_full = erho - quad(inner, 1e-9, 25)[0]
    return {"naive_limit": num / den, "I_time": i_time, "I_full": i_full, "I_path": erho}


def data_i(rng, n):
    T = rng.wald(X0 / MU, X0 ** 2, size=n)
    W = np.zeros((n, 3))
    t_prev = 0.0
    times = TMEAS + (None,)
    # 3次元ブラウン橋を順に作る。終点 T で 0
    B = np.zeros((n, 3))
    X = np.full((n, len(TMEAS)), np.nan)
    tp = np.zeros(n)
    for j, t in enumerate(TMEAS):
        alive = T > t
        k = alive.sum()
        # 橋の条件つき分布: B_T = 0
        a = (T[alive] - t) / (T[alive] - tp[alive])
        mean = B[alive] * a[:, None]
        sd = np.sqrt((t - tp[alive]) * a)
        B[alive] = mean + sd[:, None] * rng.standard_normal((k, 3))
        tp[alive] = t
        Z = B[alive].copy()
        Z[:, 0] += X0 * (1 - t / T[alive])
        X[alive, j] = np.linalg.norm(Z, axis=1)
    return T, X


def one_i(args):
    seed_seq, n = args
    rng = np.random.default_rng(seed_seq)
    T, X = data_i(rng, n)
    d = T <= CEN
    ncen = n - d.sum()

    def nll_time(mu):
        return -(np.sum(mu * X0 - mu ** 2 * T[d] / 2) + ncen * np.log(surv(CEN, X0, mu)))

    m = (~np.isnan(X)).sum(axis=1)
    has = m > 0
    t_last = np.array([0.0, *TMEAS])[m]
    x_last = np.where(has, X[np.arange(n), np.maximum(m - 1, 0)], X0)
    naive = np.sum(X0 - x_last) / np.sum(t_last)
    xc, tc, mc = x_last[~d], t_last[~d], None
    # 打ち切り者は時刻3まで測定されている
    def nll_full(mu):
        val = np.sum(mu * X0 - mu ** 2 * T[d] / 2)
        val += np.sum(mu * (X0 - xc) - mu ** 2 * tc / 2 + np.log(surv(CEN - tc, xc, mu)))
        return -val

    r1 = minimize_scalar(nll_time, bounds=(-1.0, 3.0), method="bounded", options={"xatol": 1e-7})
    r2 = minimize_scalar(nll_full, bounds=(-1.0, 3.0), method="bounded", options={"xatol": 1e-7})
    return r1.x, naive, r2.x


# ---------- (ii) ----------
OU = dict(x0=2.0, theta=0.5, m=1.0, sigma=1.0, tau=0.3)
TMAX, MT = 6.0, (1, 2, 3, 4, 5)


def trans(theta, m, h, dt, ymax=7.0):
    y = (np.arange(int(round(ymax / h))) + 0.5) * h
    e = np.exp(-theta * dt)
    v = (1 - e * e) / (2 * theta)

    def row(x):
        x = np.atleast_1d(x)[:, None]
        return norm.pdf(y, m + (x - m) * e, np.sqrt(v)) * (-np.expm1(-2 * x * y / dt)) * h

    return y, row(y), row(OU["x0"])[0]


def surv_grid(theta, m, h, dt):
    y, K, a0 = trans(theta, m, h, dt)
    per = int(round(1 / dt))
    a, out = a0, []
    for k in range(1, int(TMAX) * per + 1):
        if k > 1:
            a = a @ K
        if k % per == 0:
            out.append(a.sum())
    return np.array(out)


def data_ii(rng, n):
    dt = 0.002
    e = np.exp(-OU["theta"] * dt)
    sd = np.sqrt((1 - e * e) / (2 * OU["theta"]))
    x = np.full(n, OU["x0"])
    T = np.full(n, np.inf)
    alive = np.arange(n)
    Z = np.full((n, len(MT)), np.nan)
    per = int(round(1 / dt))
    for k in range(1, int(TMAX) * per + 1):
        xa = x[alive]
        ya = OU["m"] + (xa - OU["m"]) * e + sd * rng.standard_normal(alive.size)
        dead = (ya <= 0) | (rng.random(alive.size) < np.exp(-2 * xa * np.maximum(ya, 0) / dt))
        T[alive[dead]] = (k - 0.5) * dt
        x[alive] = ya
        alive = alive[~dead]
        if k % per == 0 and k // per in MT:
            Z[alive, k // per - 1] = x[alive] + OU["tau"] * rng.standard_normal(alive.size)
    return T, Z


def fit_ii(T, Z, use_meas):
    n = T.size
    dt, h, w = 0.125, 0.1, 2  # 発症の区間の幅 0.25 = 2刻み
    nstep = int(round(TMAX / dt))
    d = T <= TMAX
    L = np.where(d, np.floor(np.minimum(T, TMAX) / 0.25).astype(int) * w, nstep)
    R = np.where(d, L + w, nstep)

    def nll(p):
        theta, m = p
        y, K, a0 = trans(theta, m, h, dt)
        if not use_meas:
            S = np.empty(nstep + 1)
            S[0] = 1.0
            a = a0
            for k in range(1, nstep + 1):
                if k > 1:
                    a = a @ K
                S[k] = a.sum()
            lik = np.where(d, S[L] - S[np.minimum(R, nstep)], S[nstep])
            return -np.sum(np.log(np.maximum(lik, 1e-300)))
        A = np.tile(a0, (n, 1))
        logc = np.zeros(n)
        atL = np.ones(n)
        atR = np.ones(n)
        for k in range(1, nstep + 1):
            if k > 1:
                A = A @ K
            if k % 8 == 0 and k // 8 in MT:
                z = Z[:, k // 8 - 1]
                has = ~np.isnan(z)
                A[has] *= norm.pdf(z[has][:, None], y, OU["tau"])
                c = A[has].sum(axis=1)
                A[has] /= c[:, None]
                logc[has] += np.log(c)
            s = A.sum(axis=1)
            atL = np.where(L == k, s, atL)
            atR = np.where(R == k, s, atR)
        atL = np.where(L == 0, 1.0, atL)
        lik = np.where(d, atL - atR, atL)
        return -np.sum(logc + np.log(np.maximum(lik, 1e-300)))

    r = minimize(nll, x0=[0.8, 1.5], method="Nelder-Mead", bounds=[(0.05, 3.0), (0.05, 5.0)],
                 options={"xatol": 2e-3, "fatol": 1e-4, "maxiter": 300})
    return r.x


def one_ii(args):
    T, Z = args
    return fit_ii(T, Z, False), fit_ii(T, Z, True)


# ---------- (iii) ----------
MU3, X3, END3, CS = 0.5, 1.0, 8.0, (0.3, 2.0)


def one_iii(args):
    seed_seq, c, n = args
    rng = np.random.default_rng(seed_seq)
    dt = 0.002
    x = np.full(n, X3)
    times = []
    for k in range(1, int(round(END3 / dt)) + 1):
        e = c * np.exp(2 * MU3 * x)
        b = -MU3 + 2 * MU3 * e / (1 - c + e)
        y = x + b * dt + np.sqrt(dt) * rng.standard_normal(x.size)
        dead = (y <= 0) | (rng.random(x.size) < np.exp(-2 * x * np.maximum(y, 0) / dt))
        times.extend([(k - 0.5) * dt] * int(dead.sum()))
        x = y[~dead]
    return np.array(times)


def main():
    out = {"fail": []}
    th = theory_i()
    out["theory_i"] = th
    y_ref = surv_grid(OU["theta"], OU["m"], 0.05, 1 / 32)
    y_use = surv_grid(OU["theta"], OU["m"], 0.1, 0.125)
    gerr = float(np.max(np.abs(y_ref - y_use)))
    out["grid_err"] = gerr
    out["S_grid"] = y_use.tolist()
    if not gerr <= 0.005:
        out["fail"].append("B0")

    with ProcessPoolExecutor(max_workers=6) as ex:
        for seed in SEEDS:
            ss = np.random.SeedSequence(seed)
            s_i, s_ii, s_iii = ss.spawn(3)
            res = {}
            # (i)
            est = np.array(list(ex.map(one_i, [(s, 400) for s in s_i.spawn(400)], chunksize=20)))
            mean, sd = est.mean(0), est.std(0, ddof=1)
            se = sd / np.sqrt(len(est))
            sd_th = {0: (400 * th["I_time"]) ** -0.5, 2: (400 * th["I_full"]) ** -0.5}
            res["i"] = {"mean": mean.tolist(), "sd": sd.tolist(), "mcse": se.tolist(),
                        "sd_theory_time": sd_th[0], "sd_theory_full": sd_th[2]}
            checks = {
                "A1": abs(mean[2] - MU) <= 4 * se[2],
                "A2": abs(mean[0] - MU) <= 4 * se[0],
                "A3": abs(mean[1] - th["naive_limit"]) <= 4 * se[1] + 0.005,
                "A4": MU - mean[1] > 4 * se[1],
                "A5": all(0.85 <= sd[k] / sd_th[k] <= 1.15 for k in (0, 2)),
            }
            # (ii)
            rng = np.random.default_rng(s_ii)
            T, Z = data_ii(rng, 300 * 100)
            parts = [(T[r * 300:(r + 1) * 300], Z[r * 300:(r + 1) * 300]) for r in range(100)]
            est2 = np.array(list(ex.map(one_ii, parts, chunksize=2)))  # (R, 2, 2)
            mean2, sd2 = est2.mean(0), est2.std(0, ddof=1)
            at_bound = [int(np.sum((est2[:, k, 0] > 2.99) | (est2[:, k, 0] < 0.051)
                                   | (est2[:, k, 1] > 4.99) | (est2[:, k, 1] < 0.051))) for k in (0, 1)]
            boot = np.random.default_rng(seed).integers(0, 100, size=(2000, 100))
            ratio_se = [float(np.std(est2[boot, 1, j].std(1, ddof=1) / est2[boot, 0, j].std(1, ddof=1))) for j in (0, 1)]
            res["ii"] = {"mean_time_meas": mean2.tolist(), "sd_time_meas": sd2.tolist(),
                         "mcse_mean": (sd2 / 10).tolist(), "sd_ratio": (sd2[1] / sd2[0]).tolist(),
                         "sd_ratio_se": ratio_se, "at_bound": at_bound,
                         "onset_frac": float(np.mean(T <= TMAX))}
            checks["B1"] = sd2[1, 0] < sd2[0, 0]
            checks["B2"] = sd2[1, 1] < sd2[0, 1]
            # (iii)
            t1, t2 = ex.map(one_iii, [(s, c, 20000) for s, c in zip(s_iii.spawn(2), CS)])
            ks = float(ks_2samp(t1, t2).statistic)
            crit = 1.95 * np.sqrt((t1.size + t2.size) / (t1.size * t2.size))
            p = [t1.size / 20000, t2.size / 20000]
            pse = [np.sqrt(q * (1 - q) / 20000) for q in p]
            base = 1 - surv(END3, X3, MU3)
            pth = [base / (1 + c * np.expm1(2 * MU3 * X3)) for c in CS]
            res["iii"] = {"ks": ks, "crit": float(crit), "p": p, "p_theory": pth,
                          "mean_T": [float(t1.mean()), float(t2.mean())], "count": [t1.size, t2.size]}
            checks["C1"] = ks <= crit
            checks["C2"] = all(abs(p[k] - pth[k]) <= 4 * pse[k] + 0.005 for k in (0, 1))
            checks["C3"] = abs(p[0] - p[1]) > 4 * np.hypot(*pse)
            res["checks"] = {k: bool(v) for k, v in checks.items()}
            out[str(seed)] = res
            out["fail"] += [f"{k}@{seed}" for k, v in checks.items() if not v]

    (HERE / "sim_ch08_results.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))
    return 1 if out["fail"] else 0


if __name__ == "__main__":
    sys.exit(main())
