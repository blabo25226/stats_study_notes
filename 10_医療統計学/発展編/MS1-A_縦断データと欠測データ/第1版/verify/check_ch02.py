"""MS1-A 第2章の本文と解答の数値・反例・恒等式を確かめる。

本文の式を写すだけにせず、GEE を行列で直接解く・全列挙・差分・乱数の行列で同じ値が出ることを確かめる。
不一致なら非0で終わる。
"""
import itertools
import math
import sys

import numpy as np
from scipy import stats

count = 0


def close(a, b, tol=1e-8, msg=""):
    global count
    count += 1
    assert np.allclose(a, b, atol=tol, rtol=tol), f"{msg}: {a} != {b}"


def check(c, msg=""):
    global count
    count += 1
    assert c, msg


def exch(n, a):
    return (1 - a) * np.eye(n) + a * np.ones((n, n))


def expit(t):
    return 1 / (1 + np.exp(-t))


def msqrt(S):
    w, U = np.linalg.eigh(S)
    return U @ np.diag(np.sqrt(w)) @ U.T


def minvsqrt(S):
    w, U = np.linalg.eigh(S)
    return U @ np.diag(1 / np.sqrt(w)) @ U.T


# ---- 交換可能な相関の逆行列 ----
for n in (2, 3, 5):
    for a in (-0.9 / (n - 1), 0.0, 0.5, 0.9):
        close(np.linalg.inv(exch(n, a)), (np.eye(n) - a / (1 + (n - 1) * a) * np.ones((n, n))) / (1 - a), msg="inv")
close(np.linalg.inv(exch(3, .5)), np.where(np.eye(3) > 0, 1.5, -0.5), msg="A1")
close(np.ones(3) @ np.linalg.inv(exch(3, .5)) @ np.ones(3), 1.5, msg="A1 weight")

# ---- 2値の相関の範囲（4確率を直接走査） ----
for p1, p2, lo, hi in ((0.1, 0.5, -1 / 3, 1 / 3), (0.2, 0.5, -0.5, 0.5)):
    p11 = np.linspace(0, 1, 100001)
    ok = (p11 <= min(p1, p2) + 1e-12) & (p11 >= max(0, p1 + p2 - 1) - 1e-12)
    c = (p11[ok] - p1 * p2) / np.sqrt(p1 * (1 - p1) * p2 * (1 - p2))
    close([c.min(), c.max()], [lo, hi], 1e-4, "binary range")


# ---- GEE を直接解く（2群の例） ----
def gee_fit(Xs, Ys, alpha, link="logit", iters=100):
    p = Xs[0].shape[1]
    beta = np.zeros(p)
    for _ in range(iters):
        U = np.zeros(p)
        H = np.zeros((p, p))
        parts = []
        for X, Y in zip(Xs, Ys):
            eta = X @ beta
            mu = expit(eta) if link == "logit" else eta
            v = mu * (1 - mu) if link == "logit" else np.ones(len(Y))
            D = v[:, None] * X
            V = np.diag(np.sqrt(v)) @ exch(len(Y), alpha) @ np.diag(np.sqrt(v))
            Vi = np.linalg.inv(V)
            U += D.T @ Vi @ (Y - mu)
            H += D.T @ Vi @ D
            parts.append((D, Vi, Y - mu, V))
        step = np.linalg.solve(H, U)
        beta = beta + step
        if np.abs(step).max() < 1e-13:
            break
    return beta, H, parts


def sandwich(H, parts, kind="naive", b=0.75):
    p = H.shape[0]
    Hi = np.linalg.inv(H)
    M = np.zeros((p, p))
    for D, Vi, r, V in parts:
        if kind == "naive":
            u = D.T @ Vi @ r
        elif kind in ("kc", "md"):
            Vh, Vmh = msqrt(V), minvsqrt(V)
            G = Vmh @ D @ Hi @ D.T @ Vmh
            G = (G + G.T) / 2
            w, Q = np.linalg.eigh(np.eye(len(r)) - G)
            power = -0.5 if kind == "kc" else -1.0
            F = Vh @ Q @ np.diag(w ** power) @ Q.T @ Vmh
            u = D.T @ Vi @ F @ r
        else:
            Qm = D.T @ Vi @ D @ Hi
            u = (1 - np.minimum(b, np.diag(Qm))) ** -0.5 * (D.T @ Vi @ r)
        M += np.outer(u, u)
    return Hi @ M @ Hi


counts = [[2, 3, 4, 5, 6], [5, 7, 9, 10, 9]]
m = 20
Ys = [np.r_[np.ones(c), np.zeros(m - c)] for a in (0, 1) for c in counts[a]]
Xs_diff = [np.tile([1.0, a], (m, 1)) for a in (0, 1) for _ in range(5)]
Xs_arm = [np.tile(np.eye(2)[a], (m, 1)) for a in (0, 1) for _ in range(5)]
for alpha in (0.0, 0.05, 0.3):
    bd, Hd, pd = gee_fit(Xs_diff, Ys, alpha)
    ba, Ha, pa = gee_fit(Xs_arm, Ys, alpha)
    close(bd[1], math.log(8 / 3), 1e-8, "beta1")
    v = {k: sandwich(Hd, pd, k)[1, 1] for k in ("naive", "kc", "md", "fg")}
    va = {k: sandwich(Ha, pa, k) for k in ("naive", "kc", "md", "fg")}
    vdiff = {k: va[k][0, 0] + va[k][1, 1] for k in va}
    for k in ("naive", "kc", "md"):
        close(v[k], vdiff[k], 1e-8, "invariance " + k)
    s0, s1 = 0.16, 0.24
    naive = 0.025 / (25 * s0 ** 2) + 0.04 / (25 * s1 ** 2)
    close(v["naive"], naive, msg="eq V2")
    close(v["kc"], naive * 5 / 4, msg="KC")
    close(v["md"], naive * (5 / 4) ** 2, msg="MD")
    close(vdiff["fg"], naive * 5 / 4, msg="FG arm = KC")
    f = math.sqrt(1.25)
    fg = 1.25 * 0.025 / (25 * s0 ** 2) + (f + (f - 1) * s1 / s0) ** 2 * 0.04 / (25 * s1 ** 2)
    close(v["fg"], fg, msg="FG diff coding")
close([naive, naive * 1.25, naive * 1.5625, fg], [0.06684, 0.08355, 0.10444, 0.09542], 5e-5, "reidai V")
close(np.sqrt([naive, naive * 1.25, naive * 1.5625, fg]), [0.259, 0.289, 0.323, 0.309], 2e-3, "reidai SE")
close(stats.t.ppf(0.975, 8), 2.306, 1e-3)
close(math.log(8 / 3), 0.981, 1e-3)
close([0.981 - 2.306 * 0.289, 0.981 + 2.306 * 0.289], [0.315, 1.647], 1e-3, "CI")
close([0.981 - 1.96 * 0.2585, 0.981 + 1.96 * 0.2585], [0.474, 1.488], 2e-3, "CI naive")

# ---- 命題（線形モデルの KC の不偏性）を乱数の行列で ----
rng = np.random.default_rng(1)
sizes = [2, 3, 4, 3]
X = [rng.normal(size=(n, 2)) for n in sizes]
V = []
for n in sizes:
    A = rng.normal(size=(n, n))
    V.append(A @ A.T + np.eye(n))
H = sum(x.T @ np.linalg.inv(v) @ x for x, v in zip(X, V))
Hi = np.linalg.inv(H)
Xa = np.vstack(X)
N = len(Xa)
Va = np.zeros((N, N))
off = np.cumsum([0] + sizes)
for i, v in enumerate(V):
    Va[off[i]:off[i + 1], off[i]:off[i + 1]] = v
P = Xa @ Hi @ Xa.T @ np.linalg.inv(Va)
C = (np.eye(N) - P) @ Va @ (np.eye(N) - P).T
means = {}
for kind in ("naive", "kc", "md"):
    M = np.zeros((2, 2))
    for i, (x, v) in enumerate(zip(X, V)):
        sl = slice(off[i], off[i + 1])
        Vh, Vmh, Vi = msqrt(v), minvsqrt(v), np.linalg.inv(v)
        G = Vmh @ x @ Hi @ x.T @ Vmh
        w, Q = np.linalg.eigh(np.eye(len(x)) - (G + G.T) / 2)
        power = {"naive": 0.0, "kc": -0.5, "md": -1.0}[kind]
        F = Vh @ Q @ np.diag(w ** power) @ Q.T @ Vmh
        M += x.T @ Vi @ F @ C[sl, sl] @ F.T @ Vi @ x
    means[kind] = Hi @ M @ Hi
close(means["kc"], Hi, msg="KC unbiased")
check(np.linalg.eigvalsh(Hi - means["naive"]).min() > -1e-10, "naive <= truth")
check(np.linalg.eigvalsh(means["md"] - Hi).min() > -1e-10, "md >= truth")

# 作業共分散が誤りのときの反例（大きさ1と3）
w = np.array([1, 3]) / 4
L = np.array([[1 - w[0], -w[1]], [-w[0], 1 - w[1]]])
Er2 = np.diag(L @ L.T)  # Cov(ybar) = I
kc = sum(n ** 2 * Er2[i] / (1 - w[i]) for i, n in enumerate((1, 3))) / 16
close([kc, (w ** 2).sum(), kc / (w ** 2).sum()], [0.375, 0.625, 0.6], msg="KC biased")

# ---- 定理（最良性）と効率の式 ----
for n, rho in itertools.product((2, 4, 7), (0.2, 0.5, 0.8)):
    Sig = exch(n, rho)
    # 2点分布の設計：クラスタの型を列挙し、情報行列を直接作る
    designs = [(np.r_[np.zeros(n // 2), np.ones(n - n // 2)], 0.5), (np.zeros(n), 0.2), (np.ones(n), 0.3)]
    A = sum(p * np.c_[np.ones(n), x].T @ np.c_[np.ones(n), x] for x, p in designs)
    B = sum(p * np.c_[np.ones(n), x].T @ Sig @ np.c_[np.ones(n), x] for x, p in designs)
    I = sum(p * np.c_[np.ones(n), x].T @ np.linalg.inv(Sig) @ np.c_[np.ones(n), x] for x, p in designs)
    Vind = np.linalg.inv(A) @ B @ np.linalg.inv(A)
    Vg = np.linalg.inv(I)
    check(np.linalg.eigvalsh(Vind - Vg).min() > -1e-10, "optimality")
    Sw = sum(p * ((x - x.mean()) ** 2).sum() for x, p in designs)
    xb = sum(p * x.mean() for x, p in designs)
    Sb = n * sum(p * (x.mean() - xb) ** 2 for x, p in designs)
    f = Sw / (Sw + Sb)
    e = 1 / (1 + f * (1 - f) * n ** 2 * rho ** 2 / ((1 - rho) * (1 + (n - 1) * rho)))
    close(Vg[1, 1] / Vind[1, 1], e, msg="efficiency formula")
    close(Vind[1, 1], ((1 - rho) * Sw + (1 + (n - 1) * rho) * Sb) / (Sw + Sb) ** 2, msg="V_ind")
close(1 / (1 + 0.25 * 4 * 0.25 / (0.5 * 1.5)), 0.75, msg="example e")

# ---- B4 と A3 ----
wi = lambda n: n
wx = lambda n: n / (1 + 0.25 * (n - 1))
tau = lambda n: (1 + 0.25 * (n - 1)) / n
V_of = lambda w: sum(.5 * w(n) ** 2 * tau(n) for n in (2, 6)) / sum(.5 * w(n) for n in (2, 6)) ** 2
close([V_of(wi), V_of(wx), V_of(wx) / V_of(wi)], [0.5, 15 / 32, 15 / 16], msg="B4")
y0, y1 = np.array([.2, .3, .1, .4]), np.array([.5, .4, .7, .4])
ss = ((y0 - y0.mean()) ** 2).sum() + ((y1 - y1.mean()) ** 2).sum()
close(np.sqrt(np.array([1, 4 / 3, 16 / 9]) * ss / 16), [0.0829, 0.0957, 0.1106], 1e-3, "A3")
close(stats.t.ppf(.975, 6), 2.447, 1e-3)
close([.25 - 2.447 * .0957, .25 + 2.447 * .0957], [0.016, 0.484], 2e-3)
close(ss / 12, stats.tvar(y0) / 4 + stats.tvar(y1) / 4, msg="A3 KC = Welch")


# ---- MAR の反例（全列挙して推定方程式の根を解く） ----
def mar_root(q1, q0, o1, o0, alpha):
    atoms = []
    for y1 in (0, 1):
        for y2 in (0, 1):
            for d in (0, 1):
                pr = .5 * ((q1 if y1 else q0) if y2 else 1 - (q1 if y1 else q0))
                po = o1 if y1 else o0
                atoms.append((y1, y2, d, pr * (po if d else 1 - po)))

    def F(mu):
        tot = np.zeros(2)
        for y1, y2, d, pr in atoms:
            r = np.array([y1, y2]) - mu
            if d:
                tot += pr * np.linalg.solve(exch(2, alpha), r)
            else:
                tot += pr * np.array([r[0], 0])
        return tot

    z = F(np.zeros(2))
    J = np.column_stack([F(e) - z for e in np.eye(2)])
    return np.linalg.solve(J, -z)


for a in (0.0, 0.3, 0.6, -0.4):
    close(mar_root(.8, .2, .9, .3, a), [0.5, 0.65 - 0.25 * a], msg="MAR text")
    close(mar_root(.7, .3, .8, .4, a), [0.5, (0.34 - 0.1 * a) / 0.6], msg="B2")

# ---- 時間依存共変量（母集団の根） ----
for a in (0.0, 0.5, -0.3):
    num = den = 0.0
    for x1, x2 in itertools.product((-1, 1), repeat=2):
        Ri = np.linalg.inv(exch(2, a))
        x = np.array([x1, x2], float)
        Ey = 1.0 * x + 1.0 * x[::-1]
        num += .25 * x @ Ri @ Ey
        den += .25 * x @ Ri @ x
    close(num / den, 1.0 - a * 1.0, msg="cex time")
# B3：(x1, e1, delta) の積率から正規方程式
g, s2, t2, a, beta = 1.0, 1.0, 1.0, 0.5, 1.0
L3 = np.array([[1, 0, 0, 0], [0, g, 0, 1]])            # x = L (x1,e1,e2,delta)
E3 = np.array([[0, 1, 0, 0], [0, 0, 1, 0]])            # eps = E (...)
Cz = np.diag([1, s2, s2, t2])
Ri = np.linalg.inv(exch(2, a))
den = np.trace(Ri @ L3 @ Cz @ L3.T)
num = beta * den + np.trace(Ri @ E3 @ Cz @ L3.T)
close(num / den, 5 / 6, msg="B3")
close(num / den, beta - a * g * s2 / (1 + g ** 2 * s2 + t2), msg="B3 formula")

# ---- QIC の罰則の例と C2 ----
for al in (0.0, 0.5):
    x = np.array([[1.0], [0.0]])
    Vi = np.linalg.inv(exch(2, al))
    Hm = x.T @ Vi @ x
    opt = np.trace(np.linalg.inv(Hm) @ x.T @ Vi @ x)
    Vr = np.linalg.inv(Hm) @ x.T @ Vi @ Vi @ x @ np.linalg.inv(Hm)
    close([opt, np.trace(x.T @ x @ Vr)], [1, 1 + al ** 2], msg="QIC")
# C2 の恒等式（一般の乱数行列、2つの一致の場合）
Xc = rng.normal(size=(6, 2))
A = rng.normal(size=(6, 6))
Sig = A @ A.T + np.eye(6)
for Vc, same in ((2 * np.eye(6), True), (3 * Sig, True), (np.diag(np.arange(1.0, 7)), False)):
    Vi = np.linalg.inv(Vc)
    Hm = Xc.T @ Vi @ Xc
    opt = np.trace(np.linalg.inv(Hm) @ Xc.T @ Vi @ Sig @ Xc)
    Vr = np.linalg.inv(Hm) @ Xc.T @ Vi @ Sig @ Vi @ Xc @ np.linalg.inv(Hm)
    pen = np.trace(Xc.T @ Xc @ Vr)
    check(np.isclose(opt, pen) == same, "C2")

# ---- 積率推定量の極限の例 ----
num = .75 * (-1) + .25 * 0
den = 1.0 * (.75 * 1 + .25 * 3)
close(num / den, -0.5, msg="alpha*")
close(np.linalg.eigvalsh(exch(3, -0.5)).min(), 0, 1e-10, "singular R3")

# ---- 大きさが等しいと独立と交換可能が同じ（QIC の限界）。C1 の傾きの確認は上 ----
close(gee_fit(Xs_diff, Ys, 0.0)[0], gee_fit(Xs_diff, Ys, 0.2)[0], msg="same beta")
close(sandwich(*gee_fit(Xs_diff, Ys, 0.0)[1:]), sandwich(*gee_fit(Xs_diff, Ys, 0.2)[1:]), msg="same V")

# ---- AR(1)の逆行列と重み ----
for n, a in itertools.product((2, 3, 6), (-0.7, 0.0, 0.8)):
    R = a ** np.abs(np.subtract.outer(np.arange(n), np.arange(n)))
    M = np.diag([1.0] + [1 + a * a] * (n - 2) + [1.0]) - a * (np.eye(n, k=1) + np.eye(n, k=-1))
    close(np.linalg.inv(R), M / (1 - a * a), msg="AR1 inverse")
    close(np.ones(n) @ np.linalg.inv(R), np.r_[1.0, [1 - a] * (n - 2), 1.0] / (1 + a), msg="AR1 weights")

# ---- 例題：重みとサンドイッチ分散（行列で直接解く） ----
Yw = [np.full(1, 6.0), np.full(1, 10.0), np.full(4, 5.0)]
Xw = [np.ones((len(y), 1)) for y in Yw]
for al, b_, v_ in ((0.0, 6.0, 8 / 9), (0.5, 20 / 3, 168 / 9 / 12.96)):
    b, H_, parts_ = gee_fit(Xw, Yw, al, link="identity")
    close(b[0], b_, msg="weights beta")
    close(sandwich(H_, parts_)[0, 0], v_, msg="weights V")
close(np.sqrt([8 / 9, 168 / 9 / 12.96]), [0.943, 1.200], 1e-3, "weights SE")

# ---- 例題：積率推定量とモデルに基づく分散 ----
phat = [0.2, 0.4]
es = [(y - phat[i // 5]) / math.sqrt(phat[i // 5] * (1 - phat[i // 5])) for i, y in enumerate(Ys)]
phi = sum((e ** 2).sum() for e in es) / (10 * m)
cross = sum(sum(e[j] * e[k] for j in range(m) for k in range(j + 1, m)) for e in es)
alpha_hat = cross / (phi * 10 * m * (m - 1) / 2)
close([phi, alpha_hat], [1.0, -0.0186], 2e-3, "moment")
for al, v_ in ((alpha_hat, 0.0673), (0.0, 0.1042)):
    _, H_, _ = gee_fit(Xs_diff, Ys, al)
    close(phi * np.linalg.inv(H_)[1, 1], v_, 1e-3, "model based")

# ---- 反例：alpha が硬貨で決まる（V0/V0.5） ----
dz = [(np.array([0.0, 1.0]), 0.5), (np.zeros(2), 0.25), (np.ones(2), 0.25)]


def V_slope(al, rho=0.5):
    Wi = np.linalg.inv(exch(2, al))
    Xd = [(np.c_[np.ones(2), x], q) for x, q in dz]
    A_ = sum(q * X_.T @ Wi @ X_ for X_, q in Xd)
    B_ = sum(q * X_.T @ Wi @ exch(2, rho) @ Wi @ X_ for X_, q in Xd)
    return (np.linalg.inv(A_) @ B_ @ np.linalg.inv(A_))[1, 1]


close(V_slope(0.0) / V_slope(0.5), 4 / 3, msg="coin")

# ---- t分布の自由度8で1.960を使う被覆確率 ----
close(2 * stats.t.cdf(1.96, 8) - 1, 0.914, 1e-3, "coverage")
close(np.sqrt([2 / 8, 2 / 38]), [0.5, 0.23], 1e-2, "rel sd")

# ---- MAR の例で積率推定の alpha を使うと偏る ----
num2 = den_phi = n_obs = pairs = 0.0
mu0 = mar_root(.8, .2, .9, .3, 0.0)
for y1, y2 in itertools.product((0, 1), repeat=2):
    pr = .5 * ((.8 if y1 else .2) if y2 else 1 - (.8 if y1 else .2))
    po = .9 if y1 else .3
    r1, r2 = y1 - mu0[0], y2 - mu0[1]
    num2 += pr * po * r1 * r2
    den_phi += pr * (r1 ** 2 + po * r2 ** 2)
    n_obs += pr * (1 + po)
    pairs += pr * po
al_star = num2 / pairs / (den_phi / n_obs)
close(al_star, 0.466, 1e-3, "MAR alpha*")
close(mar_root(.8, .2, .9, .3, al_star)[1], 0.534, 1e-3, "MAR mu2")

# ---- 同じ例で、平均と alpha, phi を交互に更新し続けると alpha=0.6, mu2=0.5 ----
def mar_alpha_step(al):
    mu = mar_root(.8, .2, .9, .3, al)
    num = sq = n_ = pr_pairs = 0.0
    for y1, y2 in itertools.product((0, 1), repeat=2):
        pr = .5 * ((.8 if y1 else .2) if y2 else 1 - (.8 if y1 else .2))
        po = .9 if y1 else .3
        r1, r2 = y1 - mu[0], y2 - mu[1]
        num += pr * po * r1 * r2
        sq += pr * (r1 ** 2 + po * r2 ** 2)
        n_ += pr * (1 + po)
        pr_pairs += pr * po
    return num / pr_pairs / (sq / n_)


path = [0.0]
for _ in range(60):
    path.append(mar_alpha_step(path[-1]))
close(path[1:4], [0.466, 0.574, 0.595], 1e-3, "MAR iteration path")
close([path[-1], mar_root(.8, .2, .9, .3, path[-1])[1]], [0.6, 0.5], msg="MAR iteration limit")
# 不動点は1つだけ：0.0375 a^3 + 0.2865 a - 0.18 = 0（単調増加）
for al in (-0.8, 0.0, 0.3, 0.9):
    close(mar_alpha_step(al), (0.18 + 0.1 * al) / (0.3865 + 0.0375 * al ** 2), msg="MAR map")
close(np.polyval([0.0375, 0, 0.2865, -0.18], 0.6), 0, 1e-12, "MAR fixed point")


# ---- 作業共分散の形が正しくても、反復すると偏る例 ----
def mar_general(al, mu=None):
    """alpha を固定した根 mu と、mu（指定がなければその根）の観測残差から求めた alpha を返す。"""
    atoms = []
    for y1, y2 in itertools.product((0, 1), repeat=2):
        q = .44 if y1 else .14
        pr = (.2 if y1 else .8) * (q if y2 else 1 - q)
        atoms.append((y1, y2, pr, .9 if y1 else .3))
    m1 = sum(p * y1 for y1, y2, p, o in atoms)
    ed = sum(p * o for y1, y2, p, o in atoms)
    root = [m1, sum(p * o * (y2 - al * (y1 - m1)) for y1, y2, p, o in atoms) / ed]
    m = root if mu is None else mu
    num = sum(p * o * (y1 - m[0]) * (y2 - m[1]) for y1, y2, p, o in atoms) / ed
    sq = sum(p * ((y1 - m[0]) ** 2 + o * (y2 - m[1]) ** 2) for y1, y2, p, o in atoms)
    return np.array(root), num / (sq / sum(p * (1 + o) for y1, y2, p, o in atoms))


close(mar_general(0.3)[0], [0.2, 0.2], msg="MAR2 fixed true alpha")
close(mar_general(0.3, [.2, .2])[1], 0.518, 1e-3, "MAR2 moment at truth")
al2 = 0.0
for _ in range(200):
    al2 = mar_general(al2)[1]
close([al2, mar_general(al2)[0][1]], [0.593, 0.133], 1e-3, "MAR2 iteration limit")

# ---- QIC の例題 ----
ally = np.concatenate(Ys)
grp = np.repeat([0, 1], 100)
qic = []
for Xs_ in ([np.ones((m, 1))] * 10, Xs_diff):
    b, H_, parts_ = gee_fit(Xs_, Ys, 0.0)
    mu_ = expit(np.vstack(Xs_) @ b)
    Q = (ally * np.log(mu_) + (1 - ally) * np.log(1 - mu_)).sum()
    pen = np.trace(H_ @ sandwich(H_, parts_))
    qic.append([-2 * Q, pen, -2 * Q + 2 * pen])
close(qic, [[244.35, 1.571, 247.49], [234.68, 1.292, 237.27]], 2e-4, "QIC example")

# ---- 本文の表が実験の出力（sim_ch02_result.json）と合うか ----
import json
import pathlib
import re

here = pathlib.Path(__file__).resolve().parent
res = json.loads((here / "sim_ch02_result.json").read_text(encoding="utf-8"))
tex = (here.parent / "parts" / "ch02.tex").read_text(encoding="utf-8")
table = tex[tex.index("\\label{tab:02-sim}"):]
table = table[:table.index("\\end{table}")]
rows = re.findall(r"& (\d+) & (\.\d{3}) & (\.\d{3}) & (\.\d{3}) & (\.\d{3}) & (\.\d{3}) & (\.\d{3})", table)
check(len(rows) == 12, "table rows")
names = ["naive_z", "naive_t", "kc_z", "kc_t", "md_z", "md_t"]
for idx, row in enumerate(rows):
    key = f"{['A', 'B_ind', 'B_exch'][idx // 4]}_K{row[0]}"
    for name, printed in zip(names, row[1:]):
        check(abs(float(printed) - res[key]["rate"][name]) <= 0.0005 + 1e-9, f"table {key} {name}")

# ---- QIC の例題を4桁の対数で手計算した値 ----
close(2 * (60 * 1.2040 + 140 * 0.3567), 244.4, 2e-4, "-2Q null")
close(2 * (20 * 1.6095 + 80 * 0.2234 + 40 * 0.9164 + 60 * 0.5109), 234.7, 2e-4, "-2Q group")

# ---- 不均等な大きさでの KC の期待値（線形の近似。行列で直接） ----
sz = np.array([100.0, 10.0, 10.0])
vv = (1 + (sz - 1) * 0.05) / sz
for h, ratio in ((sz / sz.sum(), 0.0178 / 0.0433), ((1 / vv) / (1 / vv).sum(), 1.0)):
    Lm = np.eye(3) - np.tile(h, (3, 1))
    er2 = np.diag(Lm @ np.diag(vv) @ Lm.T)
    ekc = (h ** 2 * er2 / (1 - h)).sum()
    close(ekc / (h ** 2 @ vv), ratio, 3e-3, "unbalanced KC")
    if ratio < 1:
        close([h ** 2 @ vv, er2[0], er2[1], ekc], [0.0433, 0.0037, 0.164, 0.0178], 5e-4, "unbalanced numbers")

print(f"check_ch02: {count} 件すべて一致")
sys.exit(0)
