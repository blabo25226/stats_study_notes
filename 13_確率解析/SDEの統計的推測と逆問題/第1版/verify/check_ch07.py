"""第7章の本文と解答の数値・有限の反例・恒等式を assert で確かめる（乱数は使わない。
ただしカルマンと平滑化の照合には、固定した行列を使う）。"""
import itertools
import math
import sys

import numpy as np

print("python", sys.version.split()[0], "numpy", np.__version__)


def close(a, b, tol=1e-9):
    a, b = np.asarray(a, float), np.asarray(b, float)
    assert np.all(np.abs(a - b) <= tol), (a, b)


# ---------- 2状態の隠れマルコフモデル ----------
P = np.array([[0.8, 0.2], [0.4, 0.6]])  # 0=オフ, 1=オン
p0 = np.array([0.5, 0.5])
G = np.array([[0.9, 0.1], [0.3, 0.7]])  # G[x, y]


def forward(y, P=P, p0=p0, G=G):
    a = p0.copy()
    alphas, cs, preds, filt = [], [], [], []
    ah = p0.copy()
    for yt in y:
        a = (a @ P) * G[:, yt]
        alphas.append(a.copy())
        pr = ah @ P
        u = pr * G[:, yt]
        c = u.sum()
        ah = u / c
        preds.append(pr)
        cs.append(c)
        filt.append(ah.copy())
    return np.array(alphas), np.array(cs), np.array(preds), np.array(filt)


def brute(y, P=P, p0=p0, G=G):
    T = len(y)
    tot = 0.0
    marg = np.zeros((T + 1, 2))
    for xs in itertools.product(range(2), repeat=T + 1):
        pr = p0[xs[0]]
        for t in range(1, T + 1):
            pr *= P[xs[t - 1], xs[t]] * G[xs[t], y[t - 1]]
        tot += pr
        for t in range(T + 1):
            marg[t, xs[t]] += pr
    return tot, marg / tot


def smooth(preds, filt):
    T = len(filt)
    s = [None] * T
    s[-1] = filt[-1]
    for t in range(T - 2, -1, -1):
        s[t] = filt[t] * (P @ (s[t + 1] / preds[t + 1]))
    return np.array(s)


# 7.1節の1刻み
_, c, pr, fi = forward([1])
close(pr[0], [0.6, 0.4])
close(c[0], 0.34)
close(fi[0][1], 14 / 17)
# 例題（3時点）
y = [1, 1, 0]
al, cs, preds, filt = forward(y)
close(al, [[0.06, 0.28], [0.016, 0.126], [0.05688, 0.02364]])
L = al[-1].sum()
close(L, 0.08052)
close(np.prod(cs), L)
close(cs, [0.34, 0.142 / 0.34, 0.08052 / 0.142])
close(brute(y)[0], L)
sm = smooth(preds, filt)
close(sm, brute(y)[1][1:], 1e-12)
print("HMM L", L, "filt on", filt[:, 1], "smooth on", sm[:, 1])
print("c", cs)
assert abs(filt[0, 1] - 0.8235) < 5e-5 and abs(filt[1, 1] - 0.8873) < 5e-5
assert abs(filt[2, 1] - 0.2936) < 5e-5
assert abs(sm[0, 1] - 0.8972) < 5e-5 and abs(sm[1, 1] - 0.8450) < 5e-5
# 桁落ち：0.3 の 2000 乗は倍精度で 0
assert 0.3 ** 2000 == 0.0 and np.finfo(float).tiny < 3e-308
close(2000 * math.log10(0.3), -1045.76, 0.01)
# イベント観測（生存している間だけ記録する）
haz = np.array([0.05, 0.4])
pred = np.array([0.5, 0.5])
w = pred * (1 - haz)
close(w / w.sum(), [0.95 / 1.55, 0.6 / 1.55])
w1 = w * G[:, 1]
close(w1 / w1.sum(), [0.095 / 0.515, 0.42 / 0.515])


# ---------- 粒子フィルタの E[L_N] を厳密に数え上げる ----------
def exact_LN(y, N, G=G, resample="weight"):
    """L_N の値と確率の一覧。2状態、粒子は順序つきで数え上げる。"""
    out = []

    def rec(t, parents, pw, prob, z):
        # parents: 前の時刻の粒子の状態, pw: 親を選ぶ確率
        if t == len(y):
            out.append((z, prob))
            return
        trans = sum(pw[j] * (P[parents[j]] if parents is not None else p0 @ P) for j in range(len(pw)))
        for xs in itertools.product(range(2), repeat=N):
            q = prob * math.prod(trans[x] for x in xs)
            wts = np.array([G[x, y[t]] for x in xs])
            mean = wts.mean()
            if mean == 0:
                out.append((0.0, q))
                continue
            nw = wts / wts.sum() if resample == "weight" else np.full(N, 1 / N)
            rec(t + 1, xs, nw, q, z * mean)

    rec(0, None, np.array([1.0]), 1.0, 1.0)
    return out


for N in (1, 2, 3):
    d = exact_LN(y, N)
    close(sum(p for _, p in d), 1)
    close(sum(z * p for z, p in d), L)
    lg = sum(p * math.log(z) for z, p in d)
    assert lg < math.log(L)
    print(f"N={N}: E[L_N]={sum(z*p for z,p in d):.6f} E[log L_N]-log L={lg-math.log(L):.4f}")
# N=1, T=1
close(0.4 * math.log(0.7) + 0.6 * math.log(0.1), -1.5242, 1e-4)
close(math.log(0.34), -1.0788, 1e-4)
# 反例：重みを無視した一様なリサンプリング（y=(1,1), N=2）
L11 = forward([1, 1])[0][-1].sum()
close(L11, 0.142)
py2 = (p0 @ P @ P) @ G[:, 1]
close(py2, 0.316)
d = exact_LN([1, 1], 2, resample="uniform")
close(sum(z * p for z, p in d), 0.5 * 0.142 + 0.5 * 0.34 * 0.316)
close(sum(z * p for z, p in d), 0.12472)
close(sum(z * p for z, p in exact_LN([1, 1], 2)), 0.142)
# リサンプリングをしないで平均の積を使う（N=2, T=2）
tot = 0.0
for a1, b1, a2, b2 in itertools.product(range(2), repeat=4):
    q = (p0 @ P)[a1] * (p0 @ P)[b1] * P[a1, a2] * P[b1, b2]
    tot += q * 0.5 * (G[a1, 1] + G[b1, 1]) * 0.5 * (G[a2, 1] + G[b2, 1])
close(tot, 0.12472)

# ---------- 擬似周辺法：2値の母数、有限の連鎖で不変分布を確かめる ----------
Ga = {0: G, 1: np.array([[0.9, 0.1], [0.1, 0.9]])}
prior = [0.5, 0.5]
states, ext = [], []
Lex = []
for th in (0, 1):
    d = exact_LN([1, 1], 2, G=Ga[th])
    agg = {}
    for z, p in d:
        k = round(z, 12)
        agg[k] = agg.get(k, 0) + p
    for z, p in agg.items():
        states.append((th, z, p))
    Lex.append(forward([1, 1], G=Ga[th])[0][-1].sum())
    close(sum(z * p for z, p in agg.items()), Lex[-1])
n = len(states)
pib = np.array([prior[th] * m * z for th, z, m in states])
pib /= pib.sum()
K = np.zeros((n, n))
for i, (th, z, m) in enumerate(states):
    for j, (th2, z2, m2) in enumerate(states):
        if th2 == th:
            continue  # 提案は常に他方の母数
        a = min(1.0, z2 / z) if z > 0 else 1.0
        K[i, j] += m2 * a
    K[i, i] += 1 - K[i].sum()
close(pib @ K, pib, 1e-12)
post = np.array([Lex[0], Lex[1]]) / sum(Lex)
close([pib[[s[0] == t for s in states]].sum() for t in (0, 1)], post, 1e-12)
print("posterior", post)
# 推定値を毎回作り直す版（反例）：L(1)=L(2)=1
a12 = 0.5 * min(1, 2 / 1) + 0.5 * 0.0  # 1→2
a21 = 0.5 * 1.0 + 0.5 * min(1, 1 / 2)  # 2→1（今の値が0なら受理確率1）
close([a12, a21], [0.5, 0.75])
close(a21 / (a12 + a21), 0.6)


# ---------- カルマンフィルタと平滑化を、多変量正規の直接計算と照合する ----------
def joint(F, c, Q, H, d, R, m0, P0, T):
    """(X_1..X_T, Y_1..Y_T) の平均と共分散。"""
    dx, dy = F.shape[0], H.shape[0]
    mx, V = [], []
    m, S = m0, P0
    for t in range(T):
        m = F @ m + c
        S = F @ S @ F.T + Q
        mx.append(m)
        V.append(S)
    Cxx = np.zeros((T * dx, T * dx))
    for s in range(T):
        C = V[s]
        for t in range(s, T):
            Cxx[t * dx:(t + 1) * dx, s * dx:(s + 1) * dx] = C
            Cxx[s * dx:(s + 1) * dx, t * dx:(t + 1) * dx] = C.T
            C = F @ C
    BH = np.kron(np.eye(T), H)
    mux = np.concatenate(mx)
    muy = BH @ mux + np.tile(d, T)
    Cyy = BH @ Cxx @ BH.T + np.kron(np.eye(T), R)
    Cxy = Cxx @ BH.T
    return mux, muy, Cxx, Cxy, Cyy


def kalman(F, c, Q, H, d, R, m0, P0, ys):
    m, S = m0, P0
    mf, Pf, mp, Pp, ll = [], [], [], [], 0.0
    for y_ in ys:
        a = F @ m + c
        B = F @ S @ F.T + Q
        v = y_ - H @ a - d
        Sv = H @ B @ H.T + R
        K_ = B @ H.T @ np.linalg.inv(Sv)
        m = a + K_ @ v
        S = B - K_ @ Sv @ K_.T
        I_KH = np.eye(len(a)) - K_ @ H
        close(S, I_KH @ B @ I_KH.T + K_ @ R @ K_.T, 1e-10)
        ll += -0.5 * (len(v) * math.log(2 * math.pi) + math.log(np.linalg.det(Sv)) + v @ np.linalg.solve(Sv, v))
        mf.append(m)
        Pf.append(S)
        mp.append(a)
        Pp.append(B)
    return mf, Pf, mp, Pp, ll


def rts(F, mf, Pf, mp, Pp):
    T = len(mf)
    ms, Ps = mf[:], Pf[:]
    for t in range(T - 2, -1, -1):
        J = Pf[t] @ F.T @ np.linalg.inv(Pp[t + 1])
        ms[t] = mf[t] + J @ (ms[t + 1] - mp[t + 1])
        Ps[t] = Pf[t] + J @ (Ps[t + 1] - Pp[t + 1]) @ J.T
    return ms, Ps


F = np.array([[0.7, 0.2], [-0.1, 0.5]])
c = np.array([0.3, -0.2])
Q = np.array([[0.4, 0.1], [0.1, 0.3]])
H = np.array([[1.0, 0.5]])
d = np.array([0.1])
R = np.array([[0.25]])
m0, P0 = np.array([0.5, 0.0]), np.eye(2)
ys = [np.array([v]) for v in (1.0, -0.3, 0.8, 0.2, -1.1)]
T = len(ys)
mf, Pf, mp, Pp, ll = kalman(F, c, Q, H, d, R, m0, P0, ys)
mux, muy, Cxx, Cxy, Cyy = joint(F, c, Q, H, d, R, m0, P0, T)
yv = np.concatenate(ys)
r = yv - muy
ll2 = -0.5 * (T * math.log(2 * math.pi) + np.linalg.slogdet(Cyy)[1] + r @ np.linalg.solve(Cyy, r))
close(ll, ll2, 1e-10)
ms, Ps = rts(F, mf, Pf, mp, Pp)
G_ = Cxy @ np.linalg.inv(Cyy)
close(np.concatenate(ms), mux + G_ @ r, 1e-10)
C_s = Cxx - G_ @ Cxy.T
for t in range(T):
    close(Ps[t], C_s[2 * t:2 * t + 2, 2 * t:2 * t + 2], 1e-10)

# 第6章の命題6.14（(X,J)の2次元の系）との一致
th, sg, D, om, v = 0.8, 1.1, 0.3, 0.5, 1.1 ** 2 / 1.6
phi = math.exp(-th * D)
h = (1 - phi) / th
Qxx = sg ** 2 * (1 - phi ** 2) / (2 * th)
Qxj = sg ** 2 * (1 - phi) ** 2 / (2 * th ** 2)
Qjj = sg ** 2 / th ** 2 * (D - 2 * (1 - phi) / th + (1 - phi ** 2) / (2 * th))
zs = [0.4, -0.2, 0.9, 1.3, 0.1]
F2 = np.array([[phi, 0], [h, 0]])
Q2 = np.array([[Qxx, Qxj], [Qxj, Qjj]])
H2 = np.array([[0, 1 / D]])
mf, Pf, mp, Pp, ll = kalman(F2, np.zeros(2), Q2, H2, np.zeros(1), np.array([[om ** 2]]),
                            np.zeros(2), np.diag([v, 0.0]), [np.array([z]) for z in zs])
m, Pm, ll6 = 0.0, v, 0.0
for t, z in enumerate(zs):
    S = (h * h * Pm + Qjj) / D ** 2 + om ** 2
    K_ = (phi * h * Pm + Qxj) / (D * S)
    e = z - h * m / D
    ll6 += -0.5 * (math.log(2 * math.pi * S) + e * e / S)
    m, Pm = phi * m + K_ * e, phi ** 2 * Pm + Qxx - K_ ** 2 * S
    close(m, mf[t][0])
    close(Pm, Pf[t][0, 0])
close(ll, ll6)

# 例題：1次元の2刻み
one = lambda x: np.array([[x]], float)
mf, Pf, mp, Pp, ll = kalman(one(0.5), np.zeros(1), one(0.75), one(1), np.zeros(1), one(1),
                            np.zeros(1), one(1), [np.array([2.0]), np.array([1.0])])
close([mf[0][0], Pf[0][0, 0], mp[1][0], Pp[1][0, 0], mf[1][0], Pf[1][0, 0]],
      [1, 0.5, 0.5, 0.875, 11 / 15, 7 / 15])
ms, Ps = rts(one(0.5), mf, Pf, mp, Pp)
close([ms[0][0], Ps[0][0, 0]], [16 / 15, 7 / 15])
close(ll, -math.log(2 * math.pi) - 0.5 * math.log(3.75) - 0.5 * (2 + 0.25 / 1.875))

# 反例：正規でない初期値（X0=±1）
for yv_ in (0.5, 1.0, 2.0):
    w = np.exp(-(yv_ - np.array([-1, 1])) ** 2 / 2)
    close((w @ [-1, 1]) / w.sum(), math.tanh(yv_))
assert abs(math.tanh(2) - 0.964) < 5e-4

# 拡散初期値
phi_, Q_, R_, y1 = 0.6, 0.5, 0.8, 1.7
for kap in (1e4, 1e8):
    B = phi_ ** 2 * kap + Q_
    K_ = B / (B + R_)
    assert abs(K_ * y1 - y1) < 3 / kap * 10 and abs((1 - K_) * B - R_) < 30 / kap
    close(math.sqrt(kap) * math.exp(-y1 ** 2 / (2 * (B + R_))) / math.sqrt(2 * math.pi * (B + R_)),
          1 / (abs(phi_) * math.sqrt(2 * math.pi)), 2 / kap * 10)


# ---------- 重みの退化 ----------
def relvar(om, y_):
    return (1 + om ** 2) / (om * math.sqrt(2 + om ** 2)) * math.exp(y_ ** 2 / (1 + om ** 2) - y_ ** 2 / (2 + om ** 2)) - 1


x = np.linspace(-12, 12, 2_000_001)
dx = x[1] - x[0]
phi0 = np.exp(-x ** 2 / 2) / math.sqrt(2 * math.pi)
for om_ in (1.0, 0.1, 0.01):
    g = np.exp(-(1.0 - x) ** 2 / (2 * om_ ** 2)) / math.sqrt(2 * math.pi * om_ ** 2)
    m1, m2 = (phi0 * g).sum() * dx, (phi0 * g * g).sum() * dx
    close(m2 / m1 ** 2 - 1, relvar(om_, 1.0), 1e-6 * relvar(om_, 1.0) + 1e-9)
    close(m1, math.exp(-1 / (2 * (1 + om_ ** 2))) / math.sqrt(2 * math.pi * (1 + om_ ** 2)))
    print(f"omega={om_}: relvar={relvar(om_,1.0):.3f}")
assert abs(relvar(1, 1) - 0.364) < 1e-3 and abs(relvar(0.1, 1) - 10.66) < 0.02 and abs(relvar(0.01, 1) - 115.6) < 0.5

# ---------- オイラー離散化した事後分布 ----------
data = [0.8, 1.1, 0.4, -0.2, -0.9, -0.5, 0.1, 0.7, 0.9, 0.3]
grid = np.linspace(0.1, 1.9, 1801)


def loglik(th, M):
    Dt, s, om_ = 1.0, 1.0, 0.5
    if M is None:
        a = math.exp(-th * Dt)
        q = s ** 2 * (1 - a * a) / (2 * th)
    else:
        hh = Dt / M
        a = (1 - th * hh) ** M
        q = s ** 2 * hh * sum((1 - th * hh) ** (2 * k) for k in range(M))
    m, Pm, l = 0.0, s ** 2 / (2 * th), 0.0
    for z in data:
        m, Pm = a * m, a * a * Pm + q
        S = Pm + om_ ** 2
        e = z - m
        l += -0.5 * (math.log(2 * math.pi * S) + e * e / S)
        K_ = Pm / S
        m, Pm = m + K_ * e, (1 - K_) * Pm
    return l


means = {}
for M in (None, 1, 2, 4, 16):
    l = np.array([loglik(t, M) for t in grid])
    w = np.exp(l - l.max())
    w /= w.sum()
    mu = float(w @ grid)
    means[M] = mu
    print(f"M={M}: posterior mean {mu:.3f} sd {math.sqrt(w @ (grid-mu)**2):.3f} P(theta<0.5) {w[grid<0.5].sum():.3f}")
assert abs(means[None] - 1.198) < 5e-4 and abs(means[1] - 0.744) < 5e-4
assert abs(means[2] - 1.122) < 5e-4 and abs(means[4] - 1.178) < 5e-4 and abs(means[16] - 1.195) < 5e-4

# ---------- ABC と合成尤度 ----------
ys_ = np.array([1, -2, 2, -1.0])
a, b, nn = 1, 1, 4
full = (a + nn / 2, b + (ys_ ** 2).sum() / 2)
summ = (a + 0.5, b + nn * ys_.mean() ** 2 / 2)
close(full, (3, 6))
close(summ, (1.5, 1))
# 合成尤度：E[N(s; muhat, v)] = N(s; mu, v(1+1/M))
u = np.linspace(-10, 10, 400001)
du = u[1] - u[0]
pdf = lambda z, m_, var: np.exp(-(z - m_) ** 2 / (2 * var)) / np.sqrt(2 * math.pi * var)
s_, mu_, v_, M_ = 1.3, 0.2, 0.7, 5
close((pdf(s_, u, v_) * pdf(u, mu_, v_ / M_)).sum() * du, pdf(s_, mu_, v_ * (1 + 1 / M_)), 1e-10)


# ---------- 理想化した受理率 2Phi(-sigma/sqrt2) ----------
def Phi(z):
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


for s in (0.5, 1.0, 1.7):
    w = np.linspace(-60, 60, 1_200_001)
    val = (np.minimum(1, np.exp(np.minimum(w, 0))) * pdf(w, -s * s, 2 * s * s)).sum() * (w[1] - w[0])
    close(val, 2 * Phi(-s / math.sqrt(2)), 1e-7)
    print(f"sigma={s}: acceptance {2*Phi(-s/math.sqrt(2)):.3f}")
assert abs(2 * Phi(-1 / math.sqrt(2)) - 0.480) < 5e-4

# ---------- 演習 ----------
# A1
pr_ = np.array([0.7, 0.3]) @ np.array([[0.9, 0.1], [0.5, 0.5]])
close(pr_, [0.78, 0.22])
u_ = pr_ * np.array([0.2, 0.9])
close(u_.sum(), 0.354)
close(u_[1] / u_.sum(), 0.198 / 0.354)
# A2
B = 0.8 ** 2 * 2 + 0.72
close(B, 2.0)
K_ = B / (B + 0.5)
close([K_, K_ * 3, (1 - K_) * B, B + 0.5], [0.8, 2.4, 0.4, 2.5])
# A3
close(0.5 * math.log(1.5) + 0.5 * math.log(0.5), -0.1438, 1e-4)
# B1 定常な P
phi_, q_, r_ = 0.5, 0.75, 1.0
Pm = 1.0
for _ in range(200):
    B = phi_ ** 2 * Pm + q_
    Pm = B * r_ / (B + r_)
B = phi_ ** 2 * Pm + q_
close(B ** 2 + (r_ * (1 - phi_ ** 2) - q_) * B - q_ * r_, 0, 1e-12)
close(B, math.sqrt(0.75), 1e-12)
# B3
for e in (0.1, 0.01):
    rho = 0.01
    m1 = rho * (1 - e) + (1 - rho) * e
    m2 = rho * (1 - e) ** 2 + (1 - rho) * e ** 2
    print(f"B3 e={e}: relvar N=1 {m2/m1**2-1:.2f}")
    close((m2 - m1 ** 2) / m1 ** 2, rho * (1 - rho) * (1 - 2 * e) ** 2 / m1 ** 2)
# B4（観測は暗、明、明）。前向き計算、平滑化、状態の道の全数え上げを照合する
yb = [0, 1, 1]
_, _, prb, fib = forward(yb)
smb = smooth(prb, fib)
close(smb, brute(yb)[1][1:], 1e-12)
close([prb[0, 1], fib[0, 1], prb[1, 1], fib[1, 1]], [0.4, 2 / 11, 3 / 11, 21 / 29])
close([prb[2, 1], fib[2, 1], smb[1, 1]], [71 / 145, 497 / 571, 483 / 571])
# B3 の事後確率 P(X=1|Y=1)
for e, val in ((0.1, 0.009 / 0.108), (0.01, 0.5)):
    close(0.01 * (1 - e) / (0.01 * (1 - e) + 0.99 * e), val)
# 反例（初期値 ±1）の最良線形予測：E(X-aY-b)^2 = 1-2a+2a^2+b^2
for a_, b_ in ((0.5, 0.0), (0.3, 0.2), (1.0, -0.4)):
    mse = np.mean([(x_ - a_ * x_ - b_) ** 2 + a_ ** 2 for x_ in (-1.0, 1.0)])
    close(mse, 1 - 2 * a_ + 2 * a_ ** 2 + b_ ** 2)
# C1: N=1 で正規化した推定量は偏る／非正規化は不偏
d_on = sum((p0 @ P)[x] * G[x, 1] * x for x in range(2))
close(d_on, 0.28)
close((p0 @ P)[1], 0.4)
# C2: GLS
F = one(0.6)
ys_ = [1.0, 2.0, 0.5, 1.4]
Qm, Rm, P0m = 0.3, 0.5, 0.6


def innov(cc):
    m, Pm, out = 0.0, P0m, []
    for z in ys_:
        a_, B = 0.6 * m + cc, 0.36 * Pm + Qm
        S = B + Rm
        out.append((z - a_, S))
        m, Pm = a_ + B / S * (z - a_), B * Rm / S
    return out


v0, v1 = innov(0.0), innov(1.0)
gv = np.array([a_[0] - b_[0] for a_, b_ in zip(v0, v1)])
vv = np.array([a_[0] for a_ in v0])
S = np.array([a_[1] for a_ in v0])
chat = (gv * vv / S).sum() / (gv ** 2 / S).sum()
for cc in (chat - 0.3, chat, chat + 0.3):
    close([a_[0] for a_ in innov(cc)], vv - cc * gv, 1e-12)
obj = lambda cc: sum(e * e / s for e, s in innov(cc))
assert obj(chat) < obj(chat - 1e-3) and obj(chat) < obj(chat + 1e-3)
close(gv[0], 1.0)
# 定常ゲインと分散の増え方、OU の1点観測
phi_, q_, r_ = 0.5, 0.75, 1.0
p1 = phi_ ** 2 * 1 + q_
p2 = phi_ ** 2 * p1 * r_ / (p1 + r_) + q_
p3 = phi_ ** 2 * p2 * r_ / (p2 + r_) + q_
close([p1, p2], [1.0, 0.875])
assert abs(p3 - 0.867) < 5e-4
Eg, Eg2 = 0.4 * 0.7 + 0.6 * 0.1, 0.4 * 0.49 + 0.6 * 0.01
Vg = Eg2 / Eg ** 2 - 1
assert abs(Vg - 0.747) < 5e-4
assert abs((1 + Vg / 100) ** 50 - 1 - 0.451) < 1e-3
assert 1.2e10 < ((1 + Vg) ** 50 - 1) / 100 < 1.4e10
print("resample", (1 + Vg / 100) ** 50 - 1, ((1 + Vg) ** 50 - 1) / 100)
B2 = (0.4 * 0.9 + 0.6 * 0.3) / cs[2]
close(B2, 0.54 / cs[2])
close(filt[1, 1] * B2, sm[1, 1])
for F_, Q_, want in ((math.exp(-0.5), (1 - math.exp(-1)) / 2, 2 / 3), (0.5, 0.5, 0.625 / 0.875)):
    Pm = F_ ** 2 * 0.5 + Q_
    close(Pm / (Pm + 0.25), want, 1e-9)
# 受理率が厳密な連鎖を超えないこと（有限の連鎖で数え上げる）
for th in (0, 1):
    th2 = 1 - th
    mine = [(z, m) for t, z, m in states if t == th]
    other = [(z, m) for t, z, m in states if t == th2]
    R_ = Lex[th2] / Lex[th]
    avg = sum(m * z / Lex[th] * sum(m2 * min(1.0, z2 / z) for z2, m2 in other) for z, m in mine if z > 0)
    assert avg <= min(1.0, R_) + 1e-12
    print("acceptance", th, avg, "exact", min(1.0, R_))
# (X,J) の係数
for t_, D_ in ((0.8, 0.3), (2.0, 0.5)):
    ph = math.exp(-t_ * D_)
    Qxx_ = (1 - ph ** 2) / (2 * t_)
    Qxj_ = (1 - ph) ** 2 / (2 * t_ ** 2)
    close(Qxj_ / Qxx_, (1 - ph) / (t_ * (1 + ph)))
    hh = (1 - ph) / t_
    close(hh - ph * Qxj_ / Qxx_, hh / (1 + ph))
# ABC の分散の表
for dk, want in ((0, 0.091), (0.1, 0.099), (0.5, 0.259), (1, 0.524)):
    assert abs((0.1 + dk ** 2) / (1.1 + dk ** 2) - want) < 5e-4
# 1刻みの提案の式（正規の条件付け）
mu_, S_, H_, R_, y_ = 0.7, 0.3, 1.0, 0.2, 1.5
Sv = H_ * S_ * H_ + R_
K_ = S_ * H_ / Sv
xg = np.linspace(-8, 8, 160001)
joint_ = pdf(xg, mu_, S_) * pdf(y_, H_ * xg, R_)
Z_ = joint_.sum() * (xg[1] - xg[0])
close(Z_, pdf(y_, H_ * mu_, Sv), 1e-10)
mean_ = (joint_ * xg).sum() / joint_.sum()
close(mean_, mu_ + K_ * (y_ - H_ * mu_), 1e-9)
close((joint_ * (xg - mean_) ** 2).sum() / joint_.sum(), S_ - K_ * Sv * K_, 1e-9)
# 系統的リサンプリングの子の数の期待値、非線形の1刻みの例
wts = np.array([0.5, 0.2, 0.3])
N_ = 4
u_ = (np.arange(200000) + 0.5) / 200000
edges = np.concatenate([[0], np.cumsum(wts)])
cnt = np.zeros(3)
for k in range(N_):
    pos = (u_ + k) / N_
    cnt += np.array([((pos >= edges[j]) & (pos < edges[j + 1])).mean() for j in range(3)])
close(cnt, N_ * wts, 1e-4)
mu_ = 0.5 + (0.5 - 0.125) * 0.5
Sv = 0.54
K_ = 0.5 / Sv
close(mu_, 0.6875)
assert abs(K_ - 0.926) < 5e-4 and abs(mu_ + K_ * (-0.5 - mu_) - (-0.412)) < 1e-3 and abs(0.5 - K_ ** 2 * Sv - 0.037) < 5e-4
# 先の予測と残る親の数
close(0.25 * 11 / 15, 0.1833, 1e-3)
assert abs(0.0625 * 7 / 15 + 0.9375 - 0.97) < 5e-3
assert abs(2 / np.sqrt(2) - 1.41) < 5e-3 and abs(0.5 / np.sqrt(1.875) - 0.37) < 5e-3
import itertools
w3 = np.array([0.6, 0.3, 0.1])
ED = sum(len(set(a)) * np.prod(w3[list(a)]) for a in itertools.product(range(3), repeat=3))
close(ED, np.sum(1 - (1 - w3) ** 3), 1e-10)
assert ED <= 3 * (1 - (2 / 3) ** 3)
print("all checks passed")
