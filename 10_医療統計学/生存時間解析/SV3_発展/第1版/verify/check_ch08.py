"""SV3 第8章の本文・解答の数値と恒等式の検算。不一致があれば非0で終了する。

乱数は使わないか、固定シードの小さい人工データだけに使う。
実行: python check_ch08.py
"""
import itertools
import math
import sys

import numpy as np
from numpy.polynomial.hermite import hermgauss
from scipy import integrate, optimize, stats

FAIL = []


def check(name, cond, info=""):
    print(("ok  " if cond else "NG  ") + name, info)
    if not cond:
        FAIL.append(name)


def close(name, a, b, tol):
    check(name, abs(a - b) <= tol, f"{a:.6g} vs {b:.6g}")


# ---------------------------------------------------------------- (1) EM
def em_data():
    rng = np.random.default_rng(808)
    n = 40
    w = rng.integers(0, 2, n).astype(float)
    b = rng.normal(0, 0.9, n)
    visits = np.array([0.0, 0.5, 1.0, 1.5, 2.0])
    T = rng.exponential(1.0, n) / (0.35 * np.exp(0.3 * w + 0.6 * b))
    C = rng.uniform(1.0, 3.0, n)
    Tt, d = np.minimum(T, C), (T <= C).astype(float)
    y = [0.2 + 0.3 * visits[visits < Tt[i]] + b[i] + rng.normal(0, 0.6, (visits < Tt[i]).sum()) for i in range(n)]
    ts = [visits[visits < Tt[i]] for i in range(n)]
    return n, w, Tt, d, y, ts


N, Wc, TT, DEL, Y, TS = em_data()
CUT = np.array([0.0, 1.0, 3.0])          # 基準ハザードの区切り
BGRID = np.linspace(-8, 8, 801)          # 固定した格子（これは厳密な EM になる）
DB = BGRID[1] - BGRID[0]


def expo(par, i, s, b):
    """exp{gamma w + alpha m(s)} の形。s, b は配列（外積）。"""
    b0, b1, g, a = par
    return np.exp(g * Wc[i] + a * (b0 + b1 * s[:, None] + b[None, :]))


def cumint(par, i, b):
    """区間ごとの int exp{...} ds（閉じた式）。形 (2, len(b))。"""
    b0, b1, g, a = par
    out = np.zeros((2, len(b)))
    for l in range(2):
        lo, hi = CUT[l], min(CUT[l + 1], TT[i])
        if hi <= lo:
            continue
        x = a * b1
        base = np.exp(g * Wc[i] + a * (b0 + b))
        out[l] = base * ((hi - lo) if abs(x) < 1e-12 else (math.exp(x * hi) - math.exp(x * lo)) / x)
    return out


def interval(i):
    return 0 if TT[i] <= CUT[1] else 1


def logjoint(th, i, b, prior=True):
    b0, b1, g, a, s2, D, l1, l2 = th
    par = (b0, b1, g, a)
    r = Y[i] - b0 - b1 * TS[i]
    lp = -0.5 * len(r) * math.log(2 * math.pi * s2) - ((r[:, None] - b[None, :]) ** 2).sum(axis=0) / (2 * s2)
    lam = (l1, l2)
    lp = lp + DEL[i] * (math.log(lam[interval(i)]) + g * Wc[i] + a * (b0 + b1 * TT[i] + b))
    lp = lp - np.array(lam) @ cumint(par, i, b)
    if prior:
        lp = lp - 0.5 * math.log(2 * math.pi * D) - b ** 2 / (2 * D)
    return lp


def loglik(th):
    tot = 0.0
    for i in range(N):
        a = logjoint(th, i, BGRID)
        m = a.max()
        tot += m + math.log(np.exp(a - m).sum() * DB)
    return tot


def posterior_grid(th):
    out = []
    for i in range(N):
        a = logjoint(th, i, BGRID)
        p = np.exp(a - a.max())
        out.append((BGRID, p / p.sum()))
    return out


def qsurv(par, lam, post):
    """Q のうち生存部分（期待値）。"""
    b0, b1, g, a = par
    tot = 0.0
    for i in range(N):
        b, p = post[i]
        tot += DEL[i] * (math.log(lam[interval(i)]) + g * Wc[i] + a * (b0 + b1 * TT[i] + p @ b))
        tot -= float(np.array(lam) @ (cumint(par, i, b) @ p))
    return tot


def qlong(b0, b1, s2, post):
    tot = 0.0
    for i in range(N):
        b, p = post[i]
        r = Y[i] - b0 - b1 * TS[i]
        tot += -0.5 * len(r) * math.log(2 * math.pi * s2) - float(((r[:, None] - b[None, :]) ** 2).sum(axis=0) @ p) / (2 * s2)
    return tot


def em_step(th, post):
    b0, b1, g, a, s2, D, l1, l2 = th
    # (1) lambda
    dl = np.zeros(2)
    El = np.zeros(2)
    for i in range(N):
        dl[interval(i)] += DEL[i]
        b, p = post[i]
        El += cumint((b0, b1, g, a), i, b) @ p
    lam = dl / El
    # (2) beta, gamma, alpha のニュートン 1 回（数値微分のヘッセ行列、下がれば刻みを半分）
    def f(par):
        return qlong(par[0], par[1], s2, post) + qsurv(par, lam, post)

    x = np.array([b0, b1, g, a])
    h = 1e-4
    I = np.eye(4)
    grad = np.array([(f(x + h * e) - f(x - h * e)) / (2 * h) for e in I])
    hess = np.array([[(f(x + h * e + h * k) - f(x + h * e - h * k) - f(x - h * e + h * k) + f(x - h * e - h * k)) / (4 * h * h)
                      for k in I] for e in I])
    step = -np.linalg.solve(hess, grad)
    if grad @ step <= 0:
        step = grad * 1e-3
    f0, s = f(x), 1.0
    while f(x + s * step) < f0 - 1e-10 and s > 1e-8:
        s /= 2
    x = x + s * step
    # (3) sigma^2, D
    num, cnt, S = 0.0, 0, 0.0
    for i in range(N):
        b, p = post[i]
        r = Y[i] - x[0] - x[1] * TS[i]
        num += float(((r[:, None] - b[None, :]) ** 2).sum(axis=0) @ p)
        cnt += len(r)
        S += float((b ** 2) @ p)
    s2n, Dn = num / cnt, S / N
    return (x[0], x[1], x[2], x[3], s2n, Dn, lam[0], lam[1]), grad


th = (0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.3, 0.3)
post = posterior_grid(th)
new, grad = em_step(th, post)
# 閉じた式 vs Q の数値最大化
res = optimize.minimize_scalar(lambda ls: -qlong(new[0], new[1], math.exp(ls), post), bounds=(-4, 3), method="bounded", options={"xatol": 1e-9})
close("M: sigma^2 の閉じた式", new[4], math.exp(res.x), 1e-5)
res = optimize.minimize_scalar(lambda ld: 0.5 * sum(math.log(2 * math.pi * math.exp(ld)) + float((post[i][0] ** 2) @ post[i][1]) / math.exp(ld) for i in range(N)),
                               bounds=(-5, 3), method="bounded", options={"xatol": 1e-9})
close("M: D の閉じた式", new[5], math.exp(res.x), 1e-5)
res = optimize.minimize(lambda ll: -qsurv(th[:4], np.exp(ll), post), np.log([0.3, 0.3]), method="BFGS", options={"gtol": 1e-8})
close("M: lambda_1 = 事象数/期待曝露", new[6], math.exp(res.x[0]), 1e-5)
close("M: lambda_2 = 事象数/期待曝露", new[7], math.exp(res.x[1]), 1e-5)
# 勾配の式（本文の式）と数値微分
post = posterior_grid(th)
b0, b1, g, a, s2, D, l1, l2 = th
a_ = 0.4
th2 = (0.1, 0.2, 0.1, a_, 0.8, 0.9, 0.3, 0.25)
post = posterior_grid(th2)
lam = np.array(th2[6:])
b0, b1, g, a = th2[:4]
gr = np.zeros(4)
for i in range(N):
    b, p = post[i]
    X = np.column_stack([np.ones_like(TS[i]), TS[i]])
    r = Y[i] - b0 - b1 * TS[i] - p @ b
    gr[:2] += X.T @ r / th2[4] + a * DEL[i] * np.array([1.0, TT[i]])
    gr[2] += DEL[i] * Wc[i]
    gr[3] += DEL[i] * (b0 + b1 * TT[i] + p @ b)
    for l in range(2):
        lo, hi = CUT[l], min(CUT[l + 1], TT[i])
        if hi <= lo:
            continue
        x, w = np.polynomial.legendre.leggauss(30)
        s = (hi - lo) / 2 * x + (hi + lo) / 2
        w = w * (hi - lo) / 2
        E = expo((b0, b1, g, a), i, s, b) * p[None, :]        # (s, b)
        ri = E.sum(axis=1)
        mi = b0 + b1 * s[:, None] + b[None, :]
        gr[0] -= lam[l] * a * float(w @ ri)
        gr[1] -= lam[l] * a * float(w @ (s * ri))
        gr[2] -= lam[l] * Wc[i] * float(w @ ri)
        gr[3] -= lam[l] * float(w @ (E * mi).sum(axis=1))
num = np.array([((lambda e: (qlong((np.array(th2[:4]) + e)[0], (np.array(th2[:4]) + e)[1], th2[4], post) + qsurv(np.array(th2[:4]) + e, lam, post)))(1e-5 * e)
                 - (qlong((np.array(th2[:4]) - 1e-5 * e)[0], (np.array(th2[:4]) - 1e-5 * e)[1], th2[4], post) + qsurv(np.array(th2[:4]) - 1e-5 * e, lam, post))) / 2e-5 for e in np.eye(4)])
check("M: beta,gamma,alpha の勾配の式", np.max(np.abs(num - gr)) < 1e-4, np.round(gr, 3).tolist())
# 単調性
th = (0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.3, 0.3)
lls = [loglik(th)]
for k in range(25):
    th, _ = em_step(th, posterior_grid(th))
    lls.append(loglik(th))
check("EM: 対数尤度が減らない（細かい固定格子）", np.all(np.diff(lls) >= -1e-8), f"{lls[0]:.3f} -> {lls[-1]:.3f}")
# 反例: E ステップを 2 点のガウス・エルミート求積にすると、最尤点から出て対数尤度が下がる
mle = optimize.minimize(lambda z: -loglik((z[0], z[1], z[2], z[3], math.exp(z[4]), math.exp(z[5]), math.exp(z[6]), math.exp(z[7]))),
                        np.array([th[0], th[1], th[2], th[3], math.log(th[4]), math.log(th[5]), math.log(th[6]), math.log(th[7])]),
                        method="BFGS", options={"gtol": 1e-6})
z = mle.x
thm = (z[0], z[1], z[2], z[3], *np.exp(z[4:]))
u, w = hermgauss(2)
post2 = []
for i in range(N):
    b = math.sqrt(2 * thm[5]) * u
    lp = logjoint(thm, i, b, prior=False)
    p = w * np.exp(lp - lp.max())
    post2.append((b, p / p.sum()))
th_bad, _ = em_step(thm, post2)
drop = loglik(th_bad) - loglik(thm)
check("EM: 2点求積の E ステップでは下がる", drop < -0.5, f"{drop:.2f}")
close("本文: 下がる量 6.46", -drop, 6.46, 5e-3)
close("本文: 対数尤度の初期値 -205.0", lls[0], -205.0, 0.05)
close("本文: 25回後 -180.0", lls[-1], -180.0, 0.05)

# ---------------------------------------------------------------- (2) 求積
def target(n, ybar=1.5, alpha=1.0, T=3.0, lam=0.2):
    def logf(b):
        return -n * (ybar - b) ** 2 / 2 - lam * T * np.exp(alpha * b) - b * b / 2

    def grad2(b):
        return -n - 1 - lam * T * alpha ** 2 * np.exp(alpha * b)

    mode = optimize.brentq(lambda b: n * (ybar - b) - lam * T * alpha * math.exp(alpha * b) - b, -20, 20)
    m = logf(mode)
    exact = integrate.quad(lambda b: math.exp(logf(b) - m), mode - 12, mode + 12, epsabs=1e-14, epsrel=1e-12)[0]
    return logf, mode, m, exact, 1 / math.sqrt(-grad2(mode))


u5, w5 = hermgauss(5)
table = {}
for n in (1, 5, 20, 50):
    logf, mode, m, exact, sd = target(n)
    fixed = sum(wk * math.exp(uk * uk + logf(math.sqrt(2) * uk) - m) for uk, wk in zip(u5, w5)) * math.sqrt(2)
    adap = sum(wk * math.exp(uk * uk + logf(mode + math.sqrt(2) * sd * uk) - m) for uk, wk in zip(u5, w5)) * math.sqrt(2) * sd
    lap = math.sqrt(2 * math.pi) * sd
    table[n] = (mode, sd, fixed / exact - 1, adap / exact - 1, lap / exact - 1)
    print("    n=%d mode=%.4f sd=%.4f fixed=%.3e adapt=%.3e laplace=%.3e" % (n, *table[n]))
check("固定節点の誤差は n=50 で大きい", abs(table[50][2]) > 0.5 > abs(table[1][2]) and abs(table[50][3]) < 1e-4)
# 表8.2の各値（最頻値, 広がり, 固定, 適応, ラプラス）。有効2桁の丸めを許容
_tab = {1: (0.33, 0.59, -2.2e-2, 1.0e-4, 6.3e-3), 5: (0.98, 0.36, -6.1e-2, 7.8e-6, 2.2e-3),
        20: (1.32, 0.21, 1.6, 1.0e-7, 4.4e-4), 50: (1.42, 0.14, 2.6, 2.2e-9, 1.0e-4)}
for _n, _row in _tab.items():
    close("表8.2 n=%d 最頻値" % _n, table[_n][0], _row[0], 5e-3)
    close("表8.2 n=%d 広がり" % _n, table[_n][1], _row[1], 5e-3)
    for _j, _lab in ((2, "固定"), (3, "適応"), (4, "ラプラス")):
        _unit = 10.0 ** (math.floor(math.log10(abs(_row[_j]))) - 1)
        close("表8.2 n=%d %s" % (_n, _lab), table[_n][_j], _row[_j], 0.51 * _unit)
# 節点1個 = ラプラス近似
u1, w1 = hermgauss(1)
logf, mode, m, exact, sd = target(5)
one = math.sqrt(2) * sd * w1[0] * math.exp(logf(mode) - m)
close("節点1個の適応型 = ラプラス近似", one, math.sqrt(2 * math.pi) * sd, 1e-12)
# 2次元でも確かめる
H = np.array([[3.0, 1.0], [1.0, 2.0]])
C = np.linalg.cholesky(np.linalg.inv(H))
close("2次元の節点1個", 2 * np.linalg.det(C) * w1[0] ** 2, 2 * math.pi / math.sqrt(np.linalg.det(H)), 1e-12)

# ---------------------------------------------------------------- (3) 曲率
x = np.array([1.0, 2.0, 3.0])
J = np.array([[3.0, x.sum()], [x.sum(), (x * x).sum()]])
prof = J[0, 0] - J[0, 1] ** 2 / J[1, 1]
close("プロファイルの曲率 3/7", prof, 3 / 7, 1e-12)
close("プロファイル分散 7/3 = 逆行列の (1,1)", np.linalg.inv(J)[0, 0], 7 / 3, 1e-12)
# 正規分布の平均と分散では交差項が 0
yv = np.array([0.3, 1.1, 2.0, 4.0, -0.5])
mu, s2 = yv.mean(), yv.var()
f = lambda p: -0.5 * len(yv) * math.log(p[1]) - ((yv - p[0]) ** 2).sum() / (2 * p[1])
h = 1e-4
cross = (f((mu + h, s2 + h)) - f((mu + h, s2 - h)) - f((mu - h, s2 + h)) + f((mu - h, s2 - h))) / (4 * h * h)
check("正規の平均と分散は交差項 0", abs(cross) < 1e-5)
# ブレスロー型の式（演習 A1）
d1 = 1 / (2.0 + 1.0 + 1.0)
d2 = 1 / (1.5 + 2.5)
close("A1 Delta1", d1, 0.25, 1e-15)
close("A1 Delta2", d2, 0.25, 1e-15)

# ---------------------------------------------------------------- (4) 動的予測
SB, SE_, B0, B1, L0, AL = 1.0, 0.8, 0.0, 0.3, 0.1, 0.6


def A(t, al=AL):
    return L0 * t if al == 0 else L0 * math.exp(al * B0) * math.expm1(al * B1 * t) / (al * B1)


def post_params(times, ys):
    r = np.array(ys) - B0 - B1 * np.array(times)
    v = 1 / (len(r) / SE_ ** 2 + 1 / SB ** 2)
    return v * r.sum() / SE_ ** 2, v


def integ(fun, mu, v):
    s = math.sqrt(v)
    return integrate.quad(lambda b: stats.norm.pdf(b, mu, s) * fun(b), mu - 12 * s, mu + 12 * s, epsabs=1e-13)[0]


def pi_dyn(u, t, times, ys, al=AL):
    mu, v = post_params(times, ys)
    S = lambda b, s: math.exp(-math.exp(al * b) * A(s, al))
    return integ(lambda b: S(b, u), mu, v) / integ(lambda b: S(b, t), mu, v)


hist = ([0.0, 1.0, 2.0], [0.2, 0.9, 1.5])
p1 = pi_dyn(4, 2, *hist)
p_lo = pi_dyn(4, 2, [0.0, 1.0, 2.0], [-0.8, -0.1, 0.5])
p_hi = pi_dyn(4, 2, [0.0, 1.0, 2.0], [1.2, 1.9, 2.5])
p0 = pi_dyn(4, 2, *hist, al=0)
close("alpha=0 は e^{-0.2}", p0, math.exp(-0.2), 1e-10)
print("    pi(4|2): low %.4f mid %.4f high %.4f" % (p_lo, p1, p_hi))
check("単調性（alpha>0）", p_lo > p1 > p_hi)
# 更新式: 一括と逐次
t, t2, ynew = 2.0, 3.0, 2.6
b = np.linspace(-8, 8, 4001)
S = lambda s: np.exp(-np.exp(AL * b) * A(s))
lik = lambda s, y: stats.norm.pdf(y, B0 + B1 * s + b, SE_)
prior = stats.norm.pdf(b, 0, SB)
post_t = prior * S(t)
for s, y in zip(*hist):
    post_t = post_t * lik(s, y)
post_t /= post_t.sum()
seq = lik(t2, ynew) * S(t2) / S(t) * post_t
seq /= seq.sum()
batch = prior * S(t2)
for s, y in zip([0, 1, 2, 3], hist[1] + [ynew]):
    batch = batch * lik(s, y)
batch /= batch.sum()
check("更新式: 一括と逐次が一致", np.max(np.abs(seq - batch)) < 1e-12)
before = pi_dyn(5, 2, *hist)
between = pi_dyn(5, 3, *hist)
after = pi_dyn(5, 3, [0.0, 1.0, 2.0, 3.0], [0.2, 0.9, 1.5, 2.6])
print("    pi(5|2)=%.4f pi(5|3, no new)=%.4f pi(5|3,y=2.6)=%.4f" % (before, between, after))
# 定理8.12の数値例。quad とは別に、b の格子上で事後分布を直接作って照合する
def pi_grid(u, t, times, ys):
    w_ = stats.norm.pdf(b, 0, SB) * S(t)
    for s_, y_ in zip(times, ys):
        w_ = w_ * lik(s_, y_)
    return float((w_ * S(u) / S(t)).sum() / w_.sum())


_h3 = [0.0, 1.0, 2.0]
for _ys, _val in (([-0.8, -0.1, 0.5], 0.755), ([0.2, 0.9, 1.5], 0.634), ([1.2, 1.9, 2.5], 0.482)):
    close("pi(4|2) %.3f" % _val, pi_grid(4, 2, _h3, _ys), _val, 5e-4)
close("pi(5|2)", pi_grid(5, 2, *hist), 0.475, 5e-4)
close("pi(5|3) 測定なし", pi_grid(5, 3, *hist), 0.585, 5e-4)
close("pi(5|3) y=2.6", pi_grid(5, 3, [0.0, 1.0, 2.0, 3.0], [0.2, 0.9, 1.5, 2.6]), 0.534, 5e-4)
close("付表 e^{-0.2}", p0, 0.8187, 5e-5)
# 反例: 傾きの変量効果があると単調でない
D2 = np.diag([1.0, 0.5])


def pi_slope(y0, y1, u=6.0, t=1.0, sig=0.5, al=1.0, lam=0.1):
    Z = np.array([[1.0, 0.0], [1.0, 1.0]])
    V = np.linalg.inv(Z.T @ Z / sig ** 2 + np.linalg.inv(D2))
    mu = V @ Z.T @ np.array([y0, y1]) / sig ** 2
    uu, ww = hermgauss(40)
    C = np.linalg.cholesky(V)
    num = den = 0.0
    for a_, wa in zip(uu, ww):
        for c_, wc in zip(uu, ww):
            bb = mu + math.sqrt(2) * C @ np.array([a_, c_])
            H = lambda s: lam * math.exp(al * bb[0]) * (s if abs(al * bb[1]) < 1e-12 else math.expm1(al * bb[1] * s) / (al * bb[1]))
            num += wa * wc * math.exp(-min(H(u), 700))
            den += wa * wc * math.exp(-min(H(t), 700))
    return num / den


vals = [pi_slope(y0, 1.0) for y0 in (-1.0, 0.0, 1.0)]
print("    slope counterexample:", [round(v, 4) for v in vals])
check("反例: 時刻0の値が高いほど予測生存が上がる", vals[0] < vals[1] < vals[2])
for _y0, _v_, _val in zip((-1, 0, 1), vals, (0.063, 0.154, 0.288)):
    close("反例8.13 y0=%d" % _y0, _v_, _val, 5e-4)

# ---------------------------------------------------------------- (6) カルマン
def kalman(times, r, om, v, s2):
    m, P, last, ll = 0.0, v, times[0], 0.0
    for t_, y in zip(times, r):
        a = math.exp(-om * (t_ - last))
        m, P, last = a * m, a * a * P + v * (1 - a * a), t_
        S_ = P + s2
        ll += -0.5 * (math.log(2 * math.pi * S_) + (y - m) ** 2 / S_)
        K = P / S_
        m, P = m + K * (y - m), (1 - K) * P
    return ll


def mvn(times, r, om, v, s2):
    t_ = np.array(times)
    C = v * np.exp(-om * np.abs(t_[:, None] - t_[None, :])) + s2 * np.eye(len(t_))
    return stats.multivariate_normal(np.zeros(len(t_)), C).logpdf(r)


for times, r in [([0.0, 0.4, 1.7], [0.5, -0.2, 1.1]), ([0.3, 0.35, 2.0, 2.1], [1.0, 0.8, -0.7, 0.2]),
                 ([0.0, 1.0, 1.1, 4.0, 9.0], [0.1, 2.0, 1.4, -1.0, 0.3])]:
    close("カルマン = 多変量正規 n=%d" % len(times), kalman(times, r, 0.7, 1.3, 0.4), mvn(times, r, 0.7, 1.3, 0.4), 1e-10)
times, r = [0.0, 0.4, 1.7, 2.0], np.array([0.5, -0.2, 1.1, 0.3])
close("omega→∞ は独立（分散 v+sigma^2）", kalman(times, r, 500.0, 1.3, 0.4), stats.norm.logpdf(r, 0, math.sqrt(1.7)).sum(), 1e-10)
ri = stats.multivariate_normal(np.zeros(4), 1.3 * np.ones((4, 4)) + 0.4 * np.eye(4)).logpdf(r)
close("omega→0 はランダム切片", kalman(times, r, 1e-8, 1.3, 0.4), ri, 1e-6)
# ラグ3つで決まる／2つでは決まらない（演習 C4）
sb2, v, a = 1.0, 4.0, 0.5
f = [sb2 + v * a ** k for k in (1, 2, 3)]
check("ラグ1,2,3の共分散 3,2,1.5", np.allclose(f, [3, 2, 1.5]))
for a in (0.5, 0.6, 2 / 3):
    v = 1 / (a * (1 - a))
    s = 3 - v * a
    e5 = 5 - s - v
    check("2つのラグでは決まらない a=%.2f（分散5）" % a, s > -1e-12 and e5 > -1e-12 and abs(e5 - (2 - 1 / a)) < 1e-12
          and abs(s + v * a - 3) < 1e-12 and abs(s + v * a * a - 2) < 1e-12)
for a in (1 / 3, 0.5, 2 / 3):
    v = 1 / (a * (1 - a))
    check("C4(2) 分散6 a=%.2f" % a, 3 - v * a > -1e-12 and 6 - (3 - v * a) - v > -1e-12)
# 積分 OU の共分散（数値積分）
om, v = 0.8, 1.5
for s, t in [(1.0, 2.5), (2.0, 2.0)]:
    num = integrate.dblquad(lambda r2, r1: v * math.exp(-om * abs(r1 - r2)), 0, s, 0, lambda r1: r1)[0] + \
          integrate.dblquad(lambda r2, r1: v * math.exp(-om * abs(r1 - r2)), 0, s, lambda r1: r1, t)[0]
    formula = v / om ** 2 * (2 * om * min(s, t) - 1 + math.exp(-om * s) + math.exp(-om * t) - math.exp(-om * abs(t - s)))
    close("積分OUの共分散 (%g,%g)" % (s, t), num, formula, 1e-6)

# 消滅つき前進方程式: 生き残った人の分布はパス計算と一致し、正規でない
om, tau, c, al = 1.0, 1.0, 0.5, 1.0
x = np.linspace(-7, 7, 1121)
h = x[1] - x[0]
p = stats.norm.pdf(x, 0, tau / math.sqrt(2 * om))
M = len(x)
Lop = np.zeros((M, M))
for i in range(M - 1):
    xm = 0.5 * (x[i] + x[i + 1])
    # 流束 J = -om*x*p - (tau^2/2) dp/dx
    jl = -om * xm / 2 + tau ** 2 / (2 * h)
    jr = -om * xm / 2 - tau ** 2 / (2 * h)
    Lop[i, i] -= jl / h
    Lop[i, i + 1] -= jr / h
    Lop[i + 1, i] += jl / h
    Lop[i + 1, i + 1] += jr / h
Lop -= np.diag(c * np.exp(al * x))
dt, nt = 0.004, 500
Ainv = np.linalg.inv(np.eye(M) - dt / 2 * Lop)
Step = Ainv @ (np.eye(M) + dt / 2 * Lop)
for _ in range(nt):
    p = Step @ p
S_fp = p.sum() * h
q = p / p.sum()
mean = q @ x
var = q @ (x - mean) ** 2
skew = q @ (x - mean) ** 3 / var ** 1.5
rng = np.random.default_rng(88)
npath, nstep = 100000, 400
dt2 = 2.0 / nstep
u = rng.normal(0, tau / math.sqrt(2 * om), npath)
Acum = np.zeros(npath)
aa = math.exp(-om * dt2)
sd = tau * math.sqrt((1 - aa * aa) / (2 * om))
for _ in range(nstep):
    un = aa * u + sd * rng.standard_normal(npath)
    Acum += 0.5 * c * (np.exp(al * u) + np.exp(al * un)) * dt2
    u = un
wgt = np.exp(-Acum)
S_mc = wgt.mean()
se = wgt.std() / math.sqrt(npath)
check("S(2): 前進方程式とパス平均", abs(S_fp - S_mc) < 4 * se + 1e-3, f"{S_fp:.4f} vs {S_mc:.4f} se {se:.4f}")
print("    survivors at t=2: mean %.4f var %.4f skew %.4f (stationary var %.2f)" % (mean, var, skew, tau ** 2 / (2 * om)))
check("生き残った人の分布は正規でない（歪度）", skew < -0.02)
close("生存者の平均 -0.205", mean, -0.205, 5e-4)
close("生存者の分散 0.452", var, 0.452, 5e-4)
close("生存者の歪度 -0.039", skew, -0.039, 5e-4)
close("S(2) 格子解 0.337", S_fp, 0.337, 5e-4)
close("S(2) 経路の平均 0.336", S_mc, 0.336, 5e-4)

# ---------------------------------------------------------------- 演習の数値
# A2
a, v, s2, r1, r2 = 0.5, 1.0, 1.0, 2.0, 1.0
S1 = v + s2
m1, P1 = v / S1 * r1, v * s2 / S1
m2p, P2p = a * m1, a * a * P1 + v * (1 - a * a)
S2 = P2p + s2
m2 = m2p + P2p / S2 * (r2 - m2p)
P2 = P2p * s2 / S2
check("A2", np.allclose([S1, m1, P1, m2p, P2p, S2, m2, P2], [2, 1, .5, .5, .875, 1.875, 11 / 15, 7 / 15]))
cov = np.array([[2, .5], [.5, 2]])
close("A2 尤度", math.exp(-(r1 ** 2 / S1 + (r2 - m2p) ** 2 / S2) / 2) / (2 * math.pi * math.sqrt(S1 * S2)),
      stats.multivariate_normal([0, 0], cov).pdf([r1, r2]), 1e-12)
# B1
mu_, V_ = np.array([0.5, -0.5]), np.array([0.25, 0.25])
ys = [np.array([1.0, 2.0]), np.array([-1.0, 0.0])]
b0hat = 0.5
num = sum(((y - b0hat - m) ** 2).sum() + len(y) * v_ for y, m, v_ in zip(ys, mu_, V_))
close("B1 sigma^2", num / 4, 0.75, 1e-12)
close("B1 D", np.mean(mu_ ** 2 + V_), 0.5, 1e-12)
close("B1 定数項（基準ハザードと同時に最大化）", sum((y - m).sum() for y, m in zip(ys, mu_)) / 4, 0.5, 1e-12)
# B2 スターリング
for n, lap_expect in ((1, 0.9221), (4, 0.02296)):
    lap = math.exp(-n) * math.sqrt(2 * math.pi / n)
    close("B2 n=%d" % n, lap, lap_expect, 1e-4)
close("B2 n=4 の厳密値", math.factorial(3) / 4 ** 4, integrate.quad(lambda b: math.exp(4 * (b - math.exp(b))), -30, 10)[0], 1e-10)
# B3 2値の更新
S = {-1: {1: 0.9, 2: 0.8, 3: 0.7}, 1: {1: 0.8, 2: 0.6, 3: 0.4}}
l1 = {-1: 1.0, 1: 3.0}
l2 = {-1: 3.0, 1: 1.0}
p1_ = {k: 0.5 * l1[k] * S[k][1] for k in S}
z_ = sum(p1_.values())
p1_ = {k: p1_[k] / z_ for k in S}
pi31 = sum(p1_[k] * S[k][3] / S[k][1] for k in S)
p2_ = {k: p1_[k] * l2[k] * S[k][2] / S[k][1] for k in S}
z_ = sum(p2_.values())
p2_ = {k: p2_[k] / z_ for k in S}
pi32 = sum(p2_[k] * S[k][3] / S[k][2] for k in S)
print("    B3:", p1_, pi31, p2_, pi32)
check("B3", abs(p1_[1] - 8 / 11) < 1e-12 and abs(pi31 - (3 / 11 * 7 / 9 + 8 / 11 * 0.5)) < 1e-12 and abs(p2_[1] - 3 / 7) < 1e-12 and abs(pi32 - 11 / 14) < 1e-12)
# C1
lam0 = 1.0
xg = np.array([0.0, 1.0])
mu_g = np.array([4.0, 8.0])
Jc = np.array([[mu_g.sum(), (mu_g * xg).sum()], [(mu_g * xg).sum(), (mu_g * xg ** 2).sum()]])
close("C1 固定した分散 1/8", 1 / Jc[1, 1], 0.125, 1e-12)
close("C1 プロファイルの分散 3/8", np.linalg.inv(Jc)[1, 1], 3 / 8, 1e-12)
# C2
vals = []
for t_ in np.linspace(0, 5, 11):
    num = integ(lambda b: math.exp(-math.exp(AL * b) * L0 * (t_ + 2)), 0, 1.0)
    den = integ(lambda b: math.exp(-math.exp(AL * b) * L0 * t_), 0, 1.0)
    vals.append(num / den)
check("C2 pi(t+h|t) は t で増える", np.all(np.diff(vals) > 0), [round(vals[0], 4), round(vals[-1], 4)])
# C3 直交分解の例
# (過去の値 y0, 直近の値 yL) の4通りと条件つき生存確率
prob = {(0, 0): .4, (1, 0): .1, (0, 1): .1, (1, 1): .4}
pfull = {(0, 0): .9, (1, 0): .7, (0, 1): .6, (1, 1): .4}
g = {yl: sum(prob[k] * pfull[k] for k in prob if k[1] == yl) / sum(prob[k] for k in prob if k[1] == yl) for yl in (0, 1)}
close("C3 g(0)", g[0], 0.86, 1e-12)
close("C3 g(1)", g[1], 0.44, 1e-12)
br = lambda pred: sum(prob[k] * (pfull[k] * (1 - pred(k)) ** 2 + (1 - pfull[k]) * pred(k) ** 2) for k in prob)
bf, bl = br(lambda k: pfull[k]), br(lambda k: g[k[1]])
close("C3 差 = E(pi-g)^2", bl - bf, sum(prob[k] * (pfull[k] - g[k[1]]) ** 2 for k in prob), 1e-12)
print("    C3: brier full %.5f landmark %.5f diff %.5f" % (bf, bl, bl - bf))

# ---------------------------------------------------------------- (追加) 本文の例の数値
# 例題8.1（分散成分の EM）
_D = 3.0
_seq = [_D]
for _ in range(2):
    _k = _D / (_D + 1.0)
    _D = _D + _k * _k * (2.0 - _D - 1.0)
    _seq.append(_D)
close("EM分散成分 D1", _seq[1], 1.875, 1e-12)
close("EM分散成分 D2", _seq[2], 1.503, 5e-4)
check("縮小率0.99で1/10には200回超", np.log(0.1) / np.log(0.99) > 200)
# 例題8.2（EM の1回分）
_wp1, _wm1 = 3 * 2 * np.exp(-2.0), 0.5 * np.exp(-0.5)
_wp2, _wm2 = np.exp(-4.0), 3 * np.exp(-1.0)
_p1, _p2 = _wp1 / (_wp1 + _wm1), _wp2 / (_wp2 + _wm2)
_E = (2 * _p1 + 0.5 * (1 - _p1)) * 1 + (2 * _p2 + 0.5 * (1 - _p2)) * 2
close("EM1回 p1", _p1, 0.728, 5e-4)
close("EM1回 p2", _p2, 0.016, 5e-4)
close("EM1回 E", _E, 2.640, 2e-3)
close("EM1回 lambda", 1 / _E, 0.379, 5e-4)
_lg = lambda l: (np.log(3 * 2 * l * np.exp(-2 * l) + 0.5 * l * np.exp(-0.5 * l))
                 + np.log(np.exp(-4 * l) + 3 * np.exp(-l)))
_dg = _lg(1 / _E) - _lg(1.0)
_dq = np.log(1 / _E) + (1 - 1 / _E) * _E
close("EM1回 log g の増加", _dg, 0.80, 5e-3)
close("EM1回 Q の増加", _dq, 0.67, 5e-3)
check("単調性の不等式", _dg >= _dq)
# ニュートン法の反復
_b = 0.0
_it = [_b]
for _ in range(4):
    _b += (-_b + 5 * (1.5 - _b) - 0.6 * np.exp(_b)) / (6 + 0.6 * np.exp(_b))
    _it.append(_b)
close("Newton 1回目", _it[1], 1.045, 1e-3)
close("Newton 3回目", _it[3], 0.9828, 5e-5)
close("Newton G", 6 + 0.6 * np.exp(_it[-1]), 7.603, 1e-3)
# コックスの止めた曲率とプロファイル曲率
_x = np.array([1.0, 0.0, 1.0])
_fr = sum((_x[k:] ** 2).mean() for k in range(3))
_pr = sum(_x[k:].var() for k in range(3))
close("止めた曲率 13/6", _fr, 13 / 6, 1e-12)
close("プロファイル曲率 17/36", _pr, 17 / 36, 1e-12)
# ガンマ・ポアソンの動的予測、2点求積の代入
for _y, _v in ((0, 0.886), (2, 0.785), (4, 0.695)):
    close("ガンマ例 y=%d" % _y, (16 / 17) ** (2 + _y), _v, 5e-4)
close("ガンマ例 測定なし", (11 / 12) ** 2, 0.840, 5e-4)
close("2点求積の予測", (np.exp(-2) + np.exp(-0.5)) / (np.exp(-1) + np.exp(-0.25)), 0.647, 5e-4)
# 積分OUの1刻みの分散・共分散（数値積分と照合）
_w, _v, _h = 1.3, 0.7, 0.9
_a = np.exp(-_w * _h)
_n = 200000
_xs = (np.arange(_n) + 0.5) * _h / _n
_e, _z = np.exp(-_w * _xs), (1 - np.exp(-_w * _xs)) / _w
_t2 = 2 * _w * _v
close("iOU Var eta", _t2 * np.sum(_e * _e) * _h / _n, _v * (1 - _a ** 2), 1e-8)
close("iOU Cov", _t2 * np.sum(_e * _z) * _h / _n, _v * (1 - _a) ** 2 / _w, 1e-8)
close("iOU Var zeta", _t2 * np.sum(_z * _z) * _h / _n, _v / _w ** 2 * (2 * _w * _h - 3 + 4 * _a - _a ** 2), 1e-8)
# OU の予測の重み
for _a, _val in ((1.0, 2 / 3), (0.5, 0.5), (0.1, 0.3667)):
    close("予測の重み a=%.1f" % _a, (1 + _a) / 3, _val, 5e-5)

print("FAILED:" if FAIL else "ALL OK", FAIL if FAIL else "")
sys.exit(1 if FAIL else 0)
