"""第5章（分子モーター）の乱数の実験。理論値・合格の基準・失敗の条件は、実行の前にここに書いて固定した。

直接法（ギレスピー法）で、経路ごとの率から反応を1つずつ起こす。状態は有限。歩数 J_t を数える。
(1) 空回りのある模型（a+=2, a-=1, s+=1, s- は e^(m-f) から、q+=1, m=3, f=1。q- も局所詳細釣り合いから）。
    歩数の平均、分散、ATP の分解数（結合-離脱の正味）の平均。失速 f=f_s では歩数の平均 0 と ATP の分解。
(2) 不可逆な3段（率 1,2,2）、停止のある歩み（k=2, alpha=0.5, beta=1）、2段階の ATP 模型（w=2, k_-1=1, k2=2）の
    分散/平均（r）。
(3) 格子の隙間の模型（b-=10, b+=b- e^-f, w=2, u=1, f=0.3）の繊維の伸びの速さ (付着-脱離)/t。

時間 t=200、反復 R=8000。理論値は、本文の式（定理5.9の連立方程式、命題5.11、5.13、式 eq:05-pause）。
合格の基準：|推定値-理論値| <= 3 標準誤差 + 有限時間の偏りの許容（平均は理論値の 1 %、分散と r は 2 %。
平均の理論値が 0 の失速では、許容は絶対値 0.01。格子の v は 1 % に絶対値 0.005 を足す）。
分解能の基準：標準誤差 <= 0.02 |理論値|（理論値が 0 の失速の歩数では <= 0.02。ATP の分解の速さの尺度に対する比）。
失敗の条件：どれか1つでも基準を超える。時間が短いと出発の影響（O(1/t)）が残り、反復が少ないと
標準誤差が大きくなって誤りを見逃す。
シード 101, 102, 103。分散の標準誤差は、標本の4次の中心モーメントから sqrt((mu4-var^2)/R) で見積もる。
"""
import math
import sys

import numpy as np

SEEDS = (101, 102, 103)
R = 8000
T = 200.0


def gillespie(rng, n_states, channels, t_end=T, r=R):
    """channels: (from, to, rate, weights)。weights は数える量の組（同じ長さのタプル）。戻り値は J の配列。"""
    n_w = len(channels[0][3])
    k = max(sum(c[0] == s for c in channels) for s in range(n_states))
    rate = np.zeros((n_states, k))
    dst = np.zeros((n_states, k), int)
    W = np.zeros((n_states, k, n_w))
    fill = [0] * n_states
    for a, b, w, c in channels:
        i = fill[a]
        rate[a, i], dst[a, i], W[a, i] = w, b, c
        fill[a] += 1
    total = rate.sum(axis=1)
    cum = np.cumsum(rate, axis=1)
    state = np.zeros(r, int)
    t = np.zeros(r)
    J = np.zeros((r, n_w))
    alive = np.arange(r)
    while alive.size:
        s = state[alive]
        t[alive] += rng.exponential(1.0, alive.size) / total[s]
        keep = t[alive] <= t_end
        alive, s = alive[keep], s[keep]
        u = rng.random(alive.size) * total[s]
        e = (cum[s] <= u[:, None]).sum(axis=1)
        J[alive] += W[s, e]
        state[alive] = dst[s, e]
    return J


def stats(x):
    m = x.mean()
    v = x.var(ddof=1)
    mu4 = ((x - m) ** 4).mean()
    return m, math.sqrt(v / x.size), v, math.sqrt(max(mu4 - v * v, 0) / x.size)


fails = []


def judge(label, est, se, theory, allow):
    scale = abs(theory) if theory != 0 else 1.0
    ok = abs(est - theory) <= 3 * se + allow and se <= 0.02 * scale
    print(f"{label:34s} est={est:10.4f} se={se:.4f} theory={theory:10.4f} {'OK' if ok else 'NG'}")
    if not ok:
        fails.append(label)


def slip_channels(f, m=3.0, ap=2.0, am=1.0, sp=1.0, qp=1.0):
    sm = ap * sp * math.exp(-(m - f)) / am  # a+ s+/(a- s-) = e^(m-f)
    qm = ap * qp * math.exp(-m) / am
    # 重み：(歩数, ATPの正味の結合)
    return [(0, 1, ap, (0, 1)), (1, 0, am, (0, -1)), (1, 0, sp, (1, 0)), (0, 1, sm, (-1, 0)),
            (1, 0, qp, (0, 0)), (0, 1, qm, (0, 0))], (ap, am, sp, sm, qp, qm)


def slip_theory(rates):
    ap, am, sp, sm, qp, qm = rates
    w01, w10 = ap + sm + qm, am + sp + qp
    p0, p1 = w10 / (w01 + w10), w01 / (w01 + w10)
    v = p1 * sp - p0 * sm
    d = (v + sm) / w01  # h1-h0: 状態0の式 ap*d + qm*d + sm*(-1+d) = v
    s2 = p0 * (ap * d**2 + qm * d**2 + sm * (d - 1) ** 2) + p1 * (am * d**2 + qp * d**2 + sp * (1 - d) ** 2)
    jatp = p0 * ap - p1 * am
    return v, s2, jatp


for seed in SEEDS:
    rng = np.random.default_rng(seed)
    print(f"--- seed {seed}")
    ch, rates = slip_channels(1.0)
    J = gillespie(rng, 2, ch)
    v, s2, jatp = slip_theory(rates)
    m, sem, var, sev = stats(J[:, 0])
    judge("slip steps mean/t", m / T, sem / T, v, 0.01 * abs(v))
    judge("slip steps var/t", var / T, sev / T, s2, 0.02 * s2)
    m2, sem2, _, _ = stats(J[:, 1])
    judge("slip ATP/t", m2 / T, sem2 / T, jatp, 0.01 * jatp)

    f_s = math.log((math.exp(3.0) + 1.0) / 2.0)  # u = q+/a- = 1
    ch, rates = slip_channels(f_s)
    J = gillespie(rng, 2, ch)
    v, _, jatp = slip_theory(rates)
    m, sem, _, _ = stats(J[:, 0])
    judge("stall steps mean/t (=0)", m / T, sem / T, 0.0, 0.01)
    m2, sem2, _, _ = stats(J[:, 1])
    judge("stall ATP/t (>0)", m2 / T, sem2 / T, jatp, 0.01 * jatp)

    # 不可逆3段
    ks = (1.0, 2.0, 2.0)
    J = gillespie(rng, 3, [(i, (i + 1) % 3, ks[i], (1.0 if i == 2 else 0.0,)) for i in range(3)])[:, 0]
    tau = [1 / k for k in ks]
    r_th = sum(x * x for x in tau) / sum(tau) ** 2
    m, sem, var, sev = stats(J)
    judge("3-step r", var / m, sev / m, r_th, 0.02 * r_th)

    # 停止のある歩み：状態0が活性（歩みは自己ループ）
    k, a, b = 2.0, 0.5, 1.0
    J = gillespie(rng, 2, [(0, 0, k, (1,)), (0, 1, a, (0,)), (1, 0, b, (0,))])[:, 0]
    r_th = 1 + 2 * k * a / (a + b) ** 2
    m, sem, var, sev = stats(J)
    judge("pause r", var / m, sev / m, r_th, 0.02 * r_th)

    # 2段階
    w, km, k2 = 2.0, 1.0, 2.0
    J = gillespie(rng, 2, [(0, 1, w, (0,)), (1, 0, km, (0,)), (1, 0, k2, (1,))])[:, 0]
    r_th = 1 - 2 * w * k2 / (w + km + k2) ** 2
    m, sem, var, sev = stats(J)
    judge("MM r", var / m, sev / m, r_th, 0.02 * r_th)
    judge("MM mean/t", m / T, sem / T, w * k2 / (w + km + k2), 0.01 * w * k2 / (w + km + k2))

    # 格子の隙間の模型。隙間 j は有限に切る（40）。rho=(b+ + u)/(b- + w) 程度なので打ち切りの影響は無視できる
    f, bm, w, u = 0.3, 10.0, 2.0, 1.0
    bp = bm * math.exp(-f)
    N = 60
    ch = []
    for j in range(N):
        if j + 1 < N:
            ch += [(j, j + 1, bp, (0,)), (j, j + 1, u, (-1,))]
        if j >= 1:
            ch += [(j, j - 1, bm, (0,)), (j, j - 1, w, (1,))]
    J = gillespie(rng, N, ch)[:, 0]
    v_th = (w * math.exp(-f) - u) / (1 + w / bm)
    m, sem, _, _ = stats(J)
    judge("lattice ratchet v", m / T, sem / T, v_th, 0.01 * abs(v_th) + 0.005)

if fails:
    print("FAILED:", fails)
    sys.exit(1)
print("all passed")
