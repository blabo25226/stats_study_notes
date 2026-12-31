"""SV3 第9章の数値実験（人工データ）。

実行の前に固定したこと
  シード      : 20261231
  反復数      : 200
  合格の基準  : 各量で |反復の平均 - 理論値| <= 3 * MCSE（MCSE = 反復の標準偏差 / sqrt(200)）
  失敗の条件  : どれか1つでも基準を外れたら非0で終了し、本文に結果を載せない
  実験1       : くじ引き、Z は 0.1 と 1.9 が半々、条件つきハザード Z*0.5^a、4年で打ち切り、各群 2000 人
                理論値 = 区間ごとの (S(k-1)-S(k)) / ∫S の群の比、周辺コックスの極限（母集団スコア方程式の解）、
                Z 層別コックスの極限 0.5、S1(4)-S0(4)
  実験2       : X 半々、e(0)=0.2、e(1)=0.8、T は指数分布で率 (0.2, 0.6)*0.7^a、
                打ち切りは x=1 だけ率 0.5 の指数分布、n=4000、S^1(3) を推定
                重みなし KM・処置の重み KM の理論値は母集団のハザードの数値積分、
                両方の重み（真の e, G を使う IPCW 表現 1{T~>3}/(pi*G)）の理論値は S^1(3)
  行列演算は numpy。新しいパッケージは入れない。
"""
import sys
import numpy as np

SEED, R = 20261231, 200
ZS = (0.1, 1.9)


def surv(t, a):
    r = 0.5 ** a
    return 0.5 * (np.exp(-ZS[0] * r * t) + np.exp(-ZS[1] * r * t))


def trap(y, x):
    return float(np.sum((y[1:] + y[:-1]) * np.diff(x)) / 2)


def theory1():
    out = {}
    for k in range(4):
        g = np.linspace(k, k + 1, 20001)
        rate = [(surv(k, a) - surv(k + 1, a)) / trap(surv(g, a), g) for a in (0, 1)]
        out[f"rate_ratio_{k}-{k+1}"] = rate[1] / rate[0]
    g = np.linspace(0, 4, 400001)
    s = [surv(g, a) for a in (0, 1)]
    f = [-np.gradient(s[a], g, edge_order=2) for a in (0, 1)]

    def score(b):
        e = s[1] * np.exp(b) / (s[0] + s[1] * np.exp(b))
        return trap(0.5 * f[1] - e * 0.5 * (f[0] + f[1]), g)

    lo, hi = -2.0, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if score(mid) > 0 else (lo, mid)
    out["cox_marginal"] = float(np.exp(lo))
    out["cox_stratified"] = 0.5
    out["surv_diff_4"] = float(surv(4, 1) - surv(4, 0))
    return out


def cox_binary(time, event, arm, strata):
    """2値共変量の部分尤度を層ごとに足してニュートン法（同順位は連続時間なので無い）。"""
    parts = []
    for s in np.unique(strata):
        m = strata == s
        o = np.argsort(time[m])
        t, d, a = time[m][o], event[m][o], arm[m][o]
        n1 = np.cumsum(a[::-1])[::-1].astype(float)
        n = np.arange(len(t), 0, -1).astype(float)
        parts.append((a[d], n1[d], (n - n1)[d]))
    b = 0.0
    for _ in range(30):
        u = info = 0.0
        for a, n1, n0 in parts:
            p = n1 * np.exp(b) / (n0 + n1 * np.exp(b))
            u += np.sum(a - p)
            info += np.sum(p * (1 - p))
        step = u / info
        b += step
        if abs(step) < 1e-10:
            break
    return float(np.exp(b))


def exp1(rng):
    n = 2000
    res = []
    for _ in range(R):
        arm = np.repeat([0, 1], n)
        z = rng.choice(ZS, size=2 * n)
        t = rng.exponential(size=2 * n) / (z * 0.5 ** arm)
        obs, ev = np.minimum(t, 4.0), t <= 4.0
        row = {}
        for k in range(4):
            rate = []
            for a in (0, 1):
                x = obs[arm == a]
                d = np.sum(ev[arm == a] & (x > k) & (x <= k + 1))
                rate.append(d / np.sum(np.clip(x - k, 0, 1)))
            row[f"rate_ratio_{k}-{k+1}"] = rate[1] / rate[0]
        row["cox_marginal"] = cox_binary(obs, ev, arm, np.zeros(2 * n))
        row["cox_stratified"] = cox_binary(obs, ev, arm, z)
        row["surv_diff_4"] = np.mean(t[arm == 1] > 4) - np.mean(t[arm == 0] > 4)
        res.append(row)
    return res


RATE, E, CR, T0 = np.array([0.2, 0.6]), np.array([0.2, 0.8]), np.array([0.0, 0.5]), 3.0


def theory2():
    g = np.linspace(0, T0, 300001)
    lam = RATE * 0.7
    S = np.exp(-np.outer(g, lam))
    G = np.exp(-np.outer(g, CR))

    def limit(w):
        y = w * S * G
        h = (y * lam).sum(1) / y.sum(1)
        return float(np.exp(-trap(h, g)))

    true = float(0.5 * S[-1].sum())
    # A=1 の人の中の X の割合は e に比例。処置の重み 1/e を掛けると半々に戻る
    return {"naive": limit(E / E.sum()), "iptw": limit(np.array([0.5, 0.5])), "both": true}, true


def km_at(time, event, w, t0):
    o = np.argsort(time)
    t, d, w = time[o], event[o], w[o]
    risk = np.cumsum(w[::-1])[::-1]
    m = d & (t <= t0)
    return float(np.prod(1 - w[m] / risk[m]))


def exp2(rng):
    n = 4000
    res = []
    for _ in range(R):
        x = rng.integers(0, 2, n)
        a = (rng.random(n) < E[x]).astype(int)
        t = rng.exponential(size=n) / (RATE[x] * 0.7 ** a)
        c = np.where(x == 1, rng.exponential(1 / CR[1], n), np.inf)
        obs, ev = np.minimum(t, c), t <= c
        m = a == 1
        res.append({
            "naive": km_at(obs[m], ev[m], np.ones(m.sum()), T0),
            "iptw": km_at(obs[m], ev[m], 1 / E[x[m]], T0),
            "both": np.sum((obs[m] > T0) / (E[x[m]] * np.exp(-CR[x[m]] * T0))) / n,
        })
    return res


def judge(name, res, th):
    ok = True
    for k, v in th.items():
        xs = np.array([r[k] for r in res])
        se = xs.std(ddof=1) / np.sqrt(len(xs))
        good = abs(xs.mean() - v) <= 3 * se + 1e-12
        ok &= bool(good)
        print(f"{name} {k}: theory={v:.4f} mean={xs.mean():.4f} mcse={se:.4f} {'OK' if good else 'NG'}")
    return ok


if __name__ == "__main__":
    ss = np.random.SeedSequence(SEED).spawn(2)
    th1 = theory1()
    th2, true = theory2()
    print(f"true S1(3)={true:.4f}")
    ok1 = judge("exp1", exp1(np.random.default_rng(ss[0])), th1)
    ok2 = judge("exp2", exp2(np.random.default_rng(ss[1])), th2)
    sys.exit(0 if ok1 and ok2 else 1)
