"""PH7 第10章（情報熱力学）の数値・恒等式の確認。不一致なら assert で非0終了。

使い方: python check_ch10.py
方法: 有限状態の定理は、区分的に一定の操作をもつ連続時間マルコフ連鎖を行列指数関数で厳密に和をとって確かめる
      （本文の証明は道の密度の比による。ここは道を使わない別の計算）。
"""
import numpy as np
from scipy.integrate import solve_ivp, quad
from scipy.linalg import expm
from scipy.stats import norm

L2 = np.log(2.0)


def h(p):
    return 0.0 if p in (0.0, 1.0) else -p * np.log(p) - (1 - p) * np.log(1 - p)


def close(a, b, tol=1e-9):
    assert abs(a - b) <= tol, (a, b)


# ---- 1. 定理: 3状態、2回の区分一定の操作、測定は途中の時刻
def rate(E, K):
    """詳細釣り合い w_xy = K_xy exp(-(E_y-E_x)/2)（beta=1、K は対称）。"""
    W = K * np.exp(-(E[None, :] - E[:, None]) / 2)
    np.fill_diagonal(W, 0)
    np.fill_diagonal(W, -W.sum(1))
    return W


def gibbs(E):
    w = np.exp(-E)
    return w / w.sum(), -np.log(w.sum())


def check_theorem(seed, zeros):
    rng = np.random.default_rng(seed)
    n, nm = 3, 2
    A = rng.uniform(0.2, 2.0, (n, n))
    K = (A + A.T) / 2
    E0 = rng.normal(0, 1, n)
    E1 = rng.normal(0, 1, n)               # 測定の前の2段目
    Em = rng.normal(0, 1.5, (nm, 2, n))    # 測定の後（結果ごとに2段）
    d = [0.4, 0.7, 0.5, 0.9]               # 各段の長さ。測定は2段目の終わり
    P = rng.uniform(0.1, 1, (n, nm))
    if zeros:
        P[0, 1] = 0
        P[2, 0] = 0
    P /= P.sum(1, keepdims=True)
    pi0, F0 = gibbs(E0)

    # 順: 列は pi0, 急な切り替え E0->E0 の段, ... を順にたどる
    pre = [E0, E1]
    p_tm = pi0.copy()
    cur = E0
    for E, t in zip(pre, d[:2]):
        p_tm = p_tm @ expm(rate(E, K) * t)
    pm = p_tm @ P
    Is = np.where(P > 0, np.log(np.where(P > 0, P, 1) / pm), 0.0)

    lhs_R = lhs_W = mean_W = mean_dF = 0.0
    chi = G = 0.0
    for m in range(nm):
        seq = [E0, E1, Em[m, 0], Em[m, 1]]
        Fm = gibbs(seq[-1])[1]
        dF = Fm - F0
        # 重み exp(-W) を行列の積で運ぶ。W は切り替えのときの状態のエネルギー差
        v = pi0.copy()
        mom = np.zeros(n)     # E[W; x]
        p = pi0.copy()
        prev = E0
        for k, E in enumerate(seq):
            jump = E - prev
            v = v * np.exp(-jump)
            mom = mom + p * jump
            T = expm(rate(E, K) * d[k])
            v, p, mom = v @ T, p @ T, mom @ T
            prev = E
            if k == 1:
                v_at, p_at, mom_at = v, p, mom
                v, p, mom = v_at * P[:, m], p_at * P[:, m], mom_at * P[:, m]
        lhs_W += v.sum() * np.exp(dF)
        mean_W += mom.sum()
        mean_dF += p.sum() * dF
        # exp(-beta(W-dF) - I): 測定の時刻の状態ごとに exp(-I) を掛ける
        v = pi0.copy()
        prev = E0
        for k, E in enumerate(seq):
            v = v * np.exp(-(E - prev)) @ expm(rate(E, K) * d[k])
            prev = E
            if k == 1:
                v = v * P[:, m] * np.exp(-Is[:, m]) * (P[:, m] > 0)
        lhs_R += v.sum() * np.exp(dF)
        # 逆: 最後のエネルギーの平衡から、同じ段を逆順
        q = gibbs(seq[-1])[0]
        for k in (3, 2):
            q = q @ expm(rate(seq[k], K) * d[k])
        chi += pm[m] * q[P[:, m] == 0].sum()
        G += q @ P[:, m]
    mean_I = float(np.sum(p_tm[:, None] * P * Is))
    close(lhs_R, 1 - chi)
    close(lhs_W, G)
    bound = mean_dF - mean_I - np.log(1 - chi)
    assert mean_W >= bound - 1e-10, (mean_W, bound)
    if zeros:
        assert chi > 0.01
    else:
        close(chi, 0)
    return chi, G


for s in range(5):
    check_theorem(s, False)
    check_theorem(100 + s, True)
print("theorem (a)(b)(c) with 3-state chain: ok")

# ---- 2. シラードのエンジン
def W_ext(v, e):
    a = (1 - e) * np.log(2 * v) if e < 1 else 0
    b = e * np.log(2 * (1 - v)) if e > 0 else 0
    return a + b


for e in (0.05, 0.1, 0.2, 0.3):
    vs = np.linspace(0.5, 0.9999, 200001)
    vals = W_ext(vs, e)
    i = int(np.argmax(vals))
    close(vs[i], 1 - e, 1e-5)
    close(vals[i], L2 - h(e), 1e-8)
close(L2 - h(0.1), 0.368064, 1e-6)
close(np.log(1.8), 0.587787, 1e-6)
close(np.log(0.2), -1.609438, 1e-6)
close(L2 - h(0.2), 0.192745, 1e-6)
# 第2の等式の値
for e, v in ((0.1, 0.9), (0.1, 0.8), (0.2, 0.6)):
    G = (1 - e) * np.exp(np.log(2 * v)) + e * np.exp(np.log(2 * (1 - v)))
    close(G, 2 * ((1 - e) * v + e * (1 - v)))
    # exp(-R) の平均は1
    close((1 - e) * np.exp(np.log(2 * v) - np.log(2 * (1 - e))) + e * np.exp(np.log(2 * (1 - v)) - np.log(2 * e)), 1)
close(2 * (0.9 * 0.9 + 0.1 * 0.1), 1.64)
close(W_ext(0.8, 0.1), 0.3314, 5e-4)
print("B1: W(0.8,0.1) =", round(W_ext(0.8, 0.1), 4), " G =", 2 * (0.9 * 0.8 + 0.1 * 0.2))
kT = 1.380649e-23 * 300
close(kT * L2, 2.871e-21, 2e-24)
close(8e9 * kT * L2, 2.30e-11, 1e-13)
close(8e9 * kT * h(0.1), 1.077e-11, 1e-13)

# ---- 3. 非対称な誤り: 事後確率に合わせると1回ごとに kT I
for a, b in ((0.1, 0.3), (0.2, 0.0)):
    P = np.array([[1 - a, a], [b, 1 - b]])
    joint = 0.5 * P
    pm = joint.sum(0)
    post = joint / pm
    I = np.where(joint > 0, np.log(np.where(joint > 0, P, 1) / pm), 0)
    W = sum(joint[x, m] * np.log(2 * post[x, m]) for x in range(2) for m in range(2) if joint[x, m] > 0)
    close(W, np.sum(joint * I))
close(np.array([0.5 * 0.9 + 0.5 * 0.3])[0], 0.6)

# ---- 4. ガウス測定と罠
s2 = 1.0
for sn2 in (1.0, 1 / 3):
    c = s2 / (s2 + sn2)
    Ibar = 0.5 * np.log(1 + s2 / sn2)
    # I の平均を2次元の求積で
    xs = np.linspace(-9, 9, 1201)
    ms = np.linspace(-14, 14, 1401)
    X, M = np.meshgrid(xs, ms, indexing="ij")
    J = norm.pdf(X) * norm.pdf(M, X, np.sqrt(sn2))
    I = norm.logpdf(M, X, np.sqrt(sn2)) - norm.logpdf(M, 0, np.sqrt(s2 + sn2))
    close(np.sum(J * I) * (xs[1] - xs[0]) * (ms[1] - ms[0]), Ibar, 1e-6)
    # 中心だけ動かす: W = ((X-cM)^2 - X^2)/2
    W = ((X - c * M) ** 2 - X ** 2) / 2
    close(np.sum(J * W) * (xs[1] - xs[0]) * (ms[1] - ms[0]), -c / 2, 1e-6)
    # 中心と強さを変えて準静的に戻す: kT I
    k1 = 1 / (s2 * (1 - c))
    W1 = k1 * (X - c * M) ** 2 / 2 - X ** 2 / 2
    dF_back = 0.0 - (-0.5 * np.log(2 * np.pi / k1) - (-0.5 * np.log(2 * np.pi)))
    # F(k) = -0.5 log(2 pi/k)。k1 -> 1 の準静的な仕事は F(1)-F(k1)
    back = -0.5 * np.log(2 * np.pi) + 0.5 * np.log(2 * np.pi / k1)
    total = np.sum(J * W1) * (xs[1] - xs[0]) * (ms[1] - ms[0]) + back
    close(total, -Ibar, 1e-6)
close(0.5 * np.log(2), 0.34657, 1e-5)
s = np.sqrt(kT / 1e-6)
close(s * 1e9, 64.4, 0.1)

# ---- 5. 消去
def ramp(tf, Dm):
    f = lambda t, y: [1 / (1 + np.exp(Dm * t / tf)) - y[0], Dm / tf * y[0]]
    sol = solve_ivp(f, (0, tf), [0.5, 0.0], rtol=1e-11, atol=1e-13)
    q, w = sol.y[0, -1], sol.y[1, -1]
    return q, w - q * Dm


Dm = np.log(99)
close(1 / (1 + np.exp(Dm)), 0.01)
close(h(0.01), 0.056002, 1e-6)
close(L2 - h(0.01), 0.637146, 1e-6)
qs = L2 - np.log(1 + np.exp(-Dm)) - 0.01 * Dm
close(qs, L2 - h(0.01))
close(quad(lambda D: 1 / (1 + np.exp(D)), 0, Dm)[0] - 0.01 * Dm, qs)
print("erase table (nu*tf, final q, heat, bound, excess)")
tab = []
for tf in (10, 30, 100, 300, 1000):
    q, heat = ramp(tf, Dm)
    bound = L2 - h(q)
    assert heat >= bound - 1e-9
    tab.append((tf, q, heat, bound, heat - bound))
    print(f"  {tf:5d} {q:.4f} {heat:.4f} {bound:.4f} {heat-bound:.4f}  x tf={(heat-bound)*tf:.3f}")
assert abs(tab[-1][2] - qs) < 0.02

# ---- 6. 悪魔の記憶と系の収支
e = 0.1
D = np.log((1 - e) / e)
occ = lambda u: 1 / (1 + np.exp(u))
ramp_int = quad(occ, 0, D)[0]
close(ramp_int, L2 - np.log(1 + np.exp(-D)))
expand = -quad(occ, 0, 60)[0]
W_meas = expand + ramp_int - e * D
W_fb = e * D - ramp_int
W_er = L2
close(W_meas, -h(e), 1e-8)
close(W_fb, -(L2 - h(e)), 1e-8)
close(W_meas + W_fb + W_er, 0, 1e-8)
print(f"cycle: meas {W_meas:.4f} fb {W_fb:.4f} erase {W_er:.4f}")
# 非対称な記憶: 状態1の広さは状態0の g 倍。自由エネルギーを状態を数えて計算する
def Fneq(p):
    p = np.asarray(p, float)
    p = p[p > 0]
    return np.sum(p * np.log(p))


for n0, n1 in ((4, 1), (16, 1), (1, 1)):
    std = [1 / n0] * n0 + [0] * n1
    after = [0.5 / n0] * n0 + [0.5 / n1] * n1
    dFM = Fneq(after) - Fneq(std)
    close(dFM, -(L2 + 0.5 * np.log(n1 / n0)))
    meas, er = dFM + (L2 - h(e)), -dFM
    close(meas + er, L2 - h(e))
    print(f"  n0:n1={n0}:{n1} measure {meas:+.4f} erase {er:+.4f}")
# 井戸の中が平衡でないときの反例
g = 8
p0 = [0.5] + [0] * (g - 1) + [0.5] + [0] * (g - 1)
pt = [1 / g] * g + [0] * g
close(-Fneq(p0) + Fneq(pt), L2 - np.log(g))

# 2つの熱浴の反例
ph, pc = 1 / (1 + np.exp(2 / 4)), 1 / (1 + np.exp(1.0))
close(ph, 0.3775, 1e-4)
close(pc, 0.2689, 1e-4)
close(ph * (1 - 2) + pc * (2 - 1), -0.1086, 1e-4)
# 演習の数値
close(W_ext(0.8, 0.2), L2 - h(0.2))
close(h(0.2), 0.5004, 1e-4)
close(8e9 * kT * L2, 2.30e-11, 1e-13)
close(0.5 * L2, 0.347, 5e-4)
close(-0.5 + 0.5 * L2, -0.153, 5e-4)
close((L2 - h(0.2)) * kT, 7.98e-22, 5e-24)

# ---- 7. 数値実験の理論値（sim_ch10.py と同じ値になること）
from sim_ch10 import theory
th = theory()
close(th["ER"], 1, 1e-12)
assert abs(th["EexpW"] - 1) > 0.1
for k, v in th.items():
    print(f"  theory {k} = {v:.6f}")
# ---- 8. 査読後に足した内容の確認
# 反例10-inwell の操作（L を大きくした準静的な値）
L = 40.0
F_start = -np.log(2 + 14 * np.exp(-L))
F_end = -np.log(8 + 8 * np.exp(-L))
close(F_end - F_start, -np.log(4), 1e-12)
# 演習10-B5
w1, w2, w3 = 0.1 * np.log(9), np.log(1.1), -0.01 * np.log(99)
close(quad(lambda D: 1 / (1 + np.exp(D)), np.log(9), np.log(99))[0], w2)
close(w1 + w2 + w3, h(0.1) - h(0.01))
close(h(0.1) - h(0.01), 0.269, 5e-4)
# 演習10-D1: 直線の操作の終点と、届くための条件
from scipy.optimize import brentq
De = brentq(lambda D: ramp(5.0, D)[0] - 0.01, 4.6, 40)
close(De, 8.97, 0.01)
assert 0.5 * np.exp(-3.9) > 0.01 > 0.5 * np.exp(-3.92)
# 図10-heat の左端: 熱は nu t_f が約4で最大
heats = [ramp(tf, np.log(99))[1] for tf in (0.01, 2, 3, 4, 6)]
assert heats[0] < 0.02 and heats[1] < heats[2] < heats[3] > heats[4], heats
# 10.9節の g の方程式
def g_solve(e, D, TF, with_I, weighted=True):
    m = 0
    jump = np.array([0.0, D])
    p = np.array([1 - e, e])
    start = np.where(p > 0, 0.5, 0.0) if with_I else p
    def f(t, y):
        E = np.array([0.0, D * (1 - t / TF)])
        pi = np.exp(-E) / np.exp(-E).sum()
        dE = np.array([0.0, -D / TF])
        return pi * y.sum() - y - dE * y
    return solve_ivp(f, (0, TF), start * np.exp(-jump), rtol=1e-12, atol=1e-14).y[:, -1].sum()


close(g_solve(0.1, np.log(9), 2.0, True), 1, 1e-9)
close(g_solve(0.1, np.log(9), 2.0, False), th["EexpW"], 1e-9)
close(g_solve(0.0, 2.0, 2.0, True), th["ER0"], 1e-9)
# 演習10-C3: 離散の時間の模型（3状態、3段、測定は1段目の後）
rng = np.random.default_rng(7)
def metro(E, K):
    T = K * np.minimum(1, np.exp(-(E[None, :] - E[:, None])))
    np.fill_diagonal(T, 0)
    np.fill_diagonal(T, 1 - T.sum(1))
    return T


A = rng.uniform(0, 0.5, (3, 3)); K = (A + A.T) / 2
E0, E1 = rng.normal(0, 1, 3), rng.normal(0, 1, 3)
Em = rng.normal(0, 1, (2, 2, 3))
P = np.array([[0.7, 0.3], [0.2, 0.8], [1.0, 0.0]])
pj = gibbs(E0)[0] @ metro(E1, K)
pm = pj @ P
lhs = lhsW = chi = G = 0.0
for m in range(2):
    E = [E0, E1, Em[m, 0], Em[m, 1]]
    dF = gibbs(E[3])[1] - gibbs(E0)[1]
    for x0, x1, x2, x3 in np.ndindex(3, 3, 3, 3):
        x = (x0, x1, x2, x3)
        path = np.prod([metro(E[k], K)[x[k - 1], x[k]] for k in (1, 2, 3)])
        work = sum(E[k][x[k - 1]] - E[k - 1][x[k - 1]] for k in (1, 2, 3))
        PF = gibbs(E0)[0][x0] * path * P[x1, m]
        PR = pm[m] * gibbs(E[3])[0][x3] * np.prod([metro(E[k], K)[x[k], x[k - 1]] for k in (1, 2, 3)])
        if PF > 0:
            lhs += PF * np.exp(-(work - dF) - np.log(P[x1, m] / pm[m]))
            lhsW += PF * np.exp(-(work - dF))
        else:
            chi += PR
        G += PR * P[x1, m] / pm[m]
close(lhs, 1 - chi)
close(lhsW, G)
assert chi > 0
print("ALL OK")
