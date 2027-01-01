"""SV4 第9章の数値実験。

下の設定・合格の基準・失敗の条件・乱数の種は、実行の前に書いて固定した。結果を見た後で変えない。

共通: 種は 20270901, 20270902, 20270903 の3個（SeedSequence で独立な流れに分ける）。
どれかの基準を満たさなければ終了コード1。乱数の推定は、種ごとの標準誤差の4倍以内で判定する。

(i) 状態に依存する打ち切り。dX = -X dt + dW（theta=sigma=1）、X0 ~ N(1.5, 0.2)、
    k_T(x) = k_C(x) = x^2/2。n = 200000 人、刻み 0.005（OU の厳密な推移、積分は台形則、
    イベントと打ち切りの時刻は1刻みの中で線形補間）。時刻 t = 0.5, 1, 2。
    理論値: 真の生存率 S(t) と、打ち切りを無視した極限 S#(t)（平均と分散の方程式を数値で解く）。
    重みの2次モーメントは E exp{int (k_C - k_T)} = 1 で有限。
    合格:  (a) カプラン・マイヤー推定量と S#(t) の差が 4 SE 以内（t=0.5,1,2）
           (b) カプラン・マイヤー推定量 - S(t) が 4 SE を超えて正（t=1,2）
           (c) 重みつきの推定量 mean(1{min(T,C)>t} exp(int_0^t k_C)) と S(t) の差が 4 SE 以内
    失敗:  重みつきが外れる、または重みなしが真の S と区別できない。
(ii) 時間変更の構成。X_t = 1 + W_{A(t)}、A(t) = (1/Phi^{-1}((1+S(t))/2))^2。
    S は (a) exp(-t^1.7)、(b) ハザード 0.2 + 1.5 exp{-(t-1)^2/0.1} + exp{-(t-3)^2/0.2}（二峰）。
    刻み 0.02 の時刻で W を A(t) の時刻に生成し、刻みの間の通過はブラウン橋の確率で判定する
    （ブラウン運動なのでこの判定に離散化の偏りはない）。n = 200000、t = 0.5, 1, 2, 3。
    合格:  経験生存率と S(t) の差が 4 SE 以内。
(iii) 負の対照。(i) と同じ T で、打ち切りを率 0.7 の指数分布（X と独立）にする。
    合格:  カプラン・マイヤー推定量と S(t) の差が 4 SE 以内（t=0.5,1,2）。
"""
import sys
from multiprocessing import Pool

import numpy as np
from scipy.integrate import cumulative_trapezoid, solve_ivp
from scipy.stats import norm

SEEDS = [20270901, 20270902, 20270903]
N = 200_000
DT = 0.005
TIMES = [0.5, 1.0, 2.0]


def theory(kappa):
    """消滅率 kappa x^2/2 を生き残る確率。"""
    sol = solve_ivp(lambda t, y: [-y[0] - kappa * y[1] * y[0], -2 * y[1] + 1 - kappa * y[1] ** 2,
                                  0.5 * kappa * (y[0] ** 2 + y[1])],
                    (0, 2), [1.5, 0.2, 0.0], t_eval=TIMES, rtol=1e-10, atol=1e-12)
    return sol.y


def km(obs, delta, times):
    order = np.argsort(obs)
    obs, delta = obs[order], delta[order]
    at_risk = (len(obs) - np.arange(len(obs))).astype(float)  # 積の桁あふれを避けるため浮動小数点数
    ev = delta.astype(float)
    factor = 1 - ev / at_risk
    surv = np.cumprod(factor)
    gw = np.cumsum(ev / (at_risk * np.maximum(at_risk - 1, 1)))
    idx = np.searchsorted(obs, times, side="right") - 1
    return surv[idx], surv[idx] * np.sqrt(gw[idx])


def run_censor(ss):
    rng = np.random.default_rng(ss)
    x = rng.normal(1.5, np.sqrt(0.2), N)
    e_t, e_c = rng.exponential(size=N), rng.exponential(size=N)
    t_ev = np.full(N, np.inf)
    c_ev = np.full(N, np.inf)
    h = np.zeros(N)  # int X^2/2 （k_T と k_C は同じ関数）
    a = np.exp(-DT)
    sd = np.sqrt((1 - a * a) / 2)
    weighted = {}
    grid = {int(round(t / DT)): t for t in TIMES}
    for j in range(1, int(round(TIMES[-1] / DT)) + 1):
        xn = a * x + sd * rng.standard_normal(N)
        hn = h + DT * (x * x + xn * xn) / 4
        for e, out in ((e_t, t_ev), (e_c, c_ev)):
            hit = (h < e) & (hn >= e)
            out[hit] = (j - 1 + (e[hit] - h[hit]) / (hn[hit] - h[hit])) * DT
        x, h = xn, hn
        if j in grid:
            t = grid[j]
            w = np.where((t_ev > t) & (c_ev > t), np.exp(h), 0.0)
            weighted[t] = (w.mean(), w.std(ddof=1) / np.sqrt(N))
    end = TIMES[-1] + 1.0
    obs = np.minimum(np.minimum(t_ev, c_ev), end)
    delta = (t_ev <= c_ev) & (t_ev <= TIMES[-1])
    est, se = km(obs, delta, TIMES)
    c2 = rng.exponential(1 / 0.7, N)
    obs2 = np.minimum(np.minimum(t_ev, c2), end)
    est2, se2 = km(obs2, (t_ev <= c2) & (t_ev <= TIMES[-1]), TIMES)
    return est, se, weighted, est2, se2


def surv_weibull(t):
    return np.exp(-t ** 1.7)


def surv_bimodal(t):
    fine = np.linspace(0, 4, 400_001)
    haz = 0.2 + 1.5 * np.exp(-(fine - 1) ** 2 / 0.1) + np.exp(-(fine - 3) ** 2 / 0.2)
    cum = cumulative_trapezoid(haz, fine, initial=0)
    return np.exp(-np.interp(t, fine, cum))


def run_construct(args):
    ss, name = args
    surv = {"weibull": surv_weibull, "bimodal": surv_bimodal}[name]
    rng = np.random.default_rng(ss)
    ts = np.linspace(0, 3, 151)
    s = surv(ts[1:])
    a = np.concatenate([[0.0], (1 / norm.isf((1 - s) / 2)) ** 2])
    assert np.all(np.diff(a) >= 0)
    x = np.ones(N)
    alive = np.ones(N, dtype=bool)
    out = []
    for j in range(1, len(ts)):
        da = a[j] - a[j - 1]
        if da > 0:
            xn = x + np.sqrt(da) * rng.standard_normal(N)
            cross = (xn <= 0) | (rng.random(N) < np.exp(-2 * np.maximum(x, 0) * np.maximum(xn, 0) / da))
            alive &= ~cross
            x = xn
        for t in (0.5, 1.0, 2.0, 3.0):
            if abs(ts[j] - t) < 1e-9:
                p = alive.mean()
                out.append((t, p, float(surv(t)), np.sqrt(surv(t) * (1 - surv(t)) / N)))
    return name, out


def main():
    ok = True
    s_true = np.exp(-theory(1.0)[2])
    y2 = theory(2.0)
    # S#: lambda# = k_T の平均（消滅率 k_T+k_C の生存者）なので、積分は全体の半分
    s_sharp = np.exp(-y2[2] / 2)
    print("S  ", np.round(s_true, 4))
    print("S# ", np.round(s_sharp, 4))
    children = [np.random.SeedSequence(s).spawn(3) for s in SEEDS]
    with Pool(3) as pool:
        cens = pool.map(run_censor, [c[0] for c in children])
        cons = pool.map(run_construct, [(c[i], n) for c in children for i, n in ((1, "weibull"), (2, "bimodal"))])

    for seed, (est, se, w, est2, se2) in zip(SEEDS, cens):
        za = (est - s_sharp) / se
        zb = (est - s_true) / se
        zc = np.array([(w[t][0] - s_true[i]) / w[t][1] for i, t in enumerate(TIMES)])
        zn = (est2 - s_true) / se2
        a_ok = np.all(np.abs(za) <= 4)
        b_ok = np.all(zb[1:] > 4)
        c_ok = np.all(np.abs(zc) <= 4)
        n_ok = np.all(np.abs(zn) <= 4)
        ok &= a_ok and b_ok and c_ok and n_ok
        print(seed, "KM", np.round(est, 4), "SE", np.round(se, 4), "weighted", [round(float(w[t][0]), 4) for t in TIMES],
              "SEw", [round(float(w[t][1]), 4) for t in TIMES])
        print("   z(KM-S#)", np.round(za, 2), "z(KM-S)", np.round(zb, 1), "z(w-S)", np.round(zc, 2),
              "indep-censor KM", np.round(est2, 4), "z", np.round(zn, 2), "pass", bool(a_ok), bool(b_ok), bool(c_ok), bool(n_ok))
    worst = {}
    for i, (name, out) in enumerate(cons):
        for t, p, st, se in out:
            z = (p - st) / se
            worst[name] = max(worst.get(name, 0), abs(z))
            ok &= abs(z) <= 4
        print(SEEDS[i // 2], name, [(t, round(float(p), 4), round(st, 4)) for t, p, st, se in out])
    print("max |z| construct", {k: round(float(v), 2) for k, v in worst.items()})
    print("ALL PASS" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
