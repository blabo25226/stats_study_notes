"""MB1 第4章の数値実験。

目的と合否の基準（実行の前に書き、結果を見て変えない）
(A) SIR と SEIR（beta=0.5, gamma=0.2, sigma=0.25 /日、i(0)=1e-6）を4次のルンゲ・クッタ法で解き、
    t=400 の s が最終規模の式の解と一致するかを見る。合格: h=0.25 で差が 1e-6 以下。
    刻みの確認: t=60 の s の誤差（基準は h=1/64）を h=4,2,1 で求め、見かけの次数が
    どちらの比でも 3.5 以上 4.5 以下なら合格。
(B) 線形の再生方程式 j(t)=R0 E[j(t-A)] を、世代時間の形ごと（平均5日の一定値、形状4と2のガンマ、指数）
    に刻み da で解き、t=100〜150 の log j の傾きが rho=0.2 /日 と一致するかを見る。
    R0 は式 R0=1/M(-rho) で与える。合格: da=0.01 で傾きの差が 1e-3 以下。da=0.02 の値も表示する。
(C) 有限の集団 N=2000 の確率 SIR（感染期間は指数分布、R0=2.5）で、累計の感染者が 100 人以下で
    終わる割合を、I0=1,3 で数える。理論値は線形近似の (1/R0)^I0。
    シード 3 個（11, 2027, 90001）、各 40000 反復。合格: 6 条件すべてで |推定-理論| <= 3 SE。
    SE=sqrt(q(1-q)/M)。N=8000（累計の境目は 400 人）でも同じ基準で測る。
失敗条件: どれかが基準を満たさなければ、非0で終了し、本文にそのまま書く。

実行後の追記（基準は変えていない）: (A) の SIR は h=4→2 の次数が 3.41 で、次数の基準を
満たさなかった。このためスクリプトは非0で終了する。結果を見た後に、刻み h=1,0.5,0.25 の
次数を参考として表示する部分を足した（合否には使わない）。
"""
import sys
import numpy as np

print("numpy", np.__version__)
ok = True

BETA, GAMMA, SIGMA = 0.5, 0.2, 0.25
R0 = BETA / GAMMA
I0 = 1e-6


def sir(y):
    s, i = y
    return np.array([-BETA * s * i, BETA * s * i - GAMMA * i])


def seir(y):
    s, e, i = y
    return np.array([-BETA * s * i, BETA * s * i - SIGMA * e, SIGMA * e - GAMMA * i])


def rk4(f, y0, h, t_end):
    y = np.array(y0, float)
    for _ in range(int(round(t_end / h))):
        k1 = f(y)
        k2 = f(y + h / 2 * k1)
        k3 = f(y + h / 2 * k2)
        k4 = f(y + h * k3)
        y = y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return y


def s_inf(s0, i0):
    lo, hi = 1e-12, 1 / R0
    for _ in range(100):
        mid = (lo + hi) / 2
        if np.log(s0 / mid) - R0 * (s0 + i0 - mid) > 0:
            lo = mid
        else:
            hi = mid
    return mid


print("(A)")
exact = s_inf(1 - I0, I0)
for name, f, y0 in (("SIR", sir, [1 - I0, I0]), ("SEIR", seir, [1 - I0, 0, I0])):
    s_end = rk4(f, y0, 0.25, 400)[0]
    d = abs(s_end - exact)
    print(f" {name}: s(400)={s_end:.8f} equation={exact:.8f} diff={d:.2e}")
    ok &= d <= 1e-6
    ref = rk4(f, y0, 1 / 64, 60)[0]
    errs = [abs(rk4(f, y0, h, 60)[0] - ref) for h in (4.0, 2.0, 1.0)]
    orders = [np.log2(errs[k] / errs[k + 1]) for k in range(2)]
    print(f" {name}: errors at t=60 (h=4,2,1) {['%.2e' % e for e in errs]} orders {np.round(orders, 2)}")
    ok &= all(3.5 <= o <= 4.5 for o in orders)
    extra = [abs(rk4(f, y0, h, 60)[0] - ref) for h in (1.0, 0.5, 0.25)]
    print(f" {name}: (added after results) h=1,0.5,0.25 orders {np.round([np.log2(extra[0] / extra[1]), np.log2(extra[1] / extra[2])], 2)}")

print("(B)")
RHO, T = 0.2, 5.0


def weights(kind, da):
    """世代時間の分布を格子 a=0,da,2da,... の上の確率に直す（中点で区切る）。"""
    n = int(round(80 / da))
    a = da * np.arange(n + 1)
    if kind == "const":
        w = np.zeros(n + 1)
        w[int(round(T / da))] = 1.0
        return w
    k = {"gamma4": 4, "gamma2": 2, "exp": 1}[kind]
    edges = np.concatenate(([0.0], a + da / 2))

    def cdf(x):
        z = k * x / T
        term, tot = np.ones_like(z), np.ones_like(z)
        for m in range(1, k):
            term = term * z / m
            tot += term
        return 1 - np.exp(-z) * tot

    w = np.diff(cdf(edges))
    return w / w.sum()


def formula(kind):
    if kind == "const":
        return np.exp(RHO * T)
    k = {"gamma4": 4, "gamma2": 2, "exp": 1}[kind]
    return (1 + RHO * T / k) ** k


def renewal_slope(kind, da):
    w = weights(kind, da)
    r0 = formula(kind)
    n = len(w) - 1
    steps = int(round(150 / da))
    j = np.zeros(n + steps + 1)
    j[: n + 1] = 1.0  # 過去の値（t<=0）
    wr = w[1:][::-1]  # a=n*da,...,da
    for t in range(n + 1, n + steps + 1):
        j[t] = r0 * np.dot(wr, j[t - n:t]) / (1 - r0 * w[0])
    t1, t2 = n + int(round(100 / da)), n + steps
    return (np.log(j[t2]) - np.log(j[t1])) / 50.0


for kind in ("const", "gamma4", "gamma2", "exp"):
    s1, s2 = renewal_slope(kind, 0.02), renewal_slope(kind, 0.01)
    print(f" {kind:6s} R0={formula(kind):.4f} slope(da=0.02)={s1:.5f} slope(da=0.01)={s2:.5f}")
    ok &= abs(s2 - RHO) <= 1e-3

print("(C)")
M = 40000


def minor_fraction(N, i0, rng):
    cut = N // 20
    S = np.full(M, N - i0)
    I = np.full(M, i0)
    alive = np.arange(M)
    minor = 0
    while alive.size:
        s, i = S[alive], I[alive]
        p = R0 * s / N / (R0 * s / N + 1)
        inf = rng.random(alive.size) < p
        S[alive] = s - inf
        I[alive] = i + np.where(inf, 1, -1)
        total = N - S[alive]
        ended = (I[alive] == 0) & (total <= cut)
        minor += int(ended.sum())
        alive = alive[(I[alive] > 0) & (total <= cut)]
    return minor / M


for N in (2000, 8000):
    for seed in (11, 2027, 90001):
        children = np.random.SeedSequence([seed, N]).spawn(2)
        for i0, child in zip((1, 3), children):
            q = (1 / R0) ** i0
            se = np.sqrt(q * (1 - q) / M)
            ph = minor_fraction(N, i0, np.random.default_rng(child))
            z = (ph - q) / se
            print(f" N={N} seed={seed} I0={i0}: est={ph:.4f} theory={q:.4f} SE={se:.4f} z={z:+.2f}")
            ok &= abs(z) <= 3

print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
