"""SV4 第9章の決定論的な検算。本文の式とは別の方法（偏微分方程式の差分解、数値積分、
行列の固有値、本文の図の座標の読み取り）で値を確かめる。不一致があれば assert で非0終了する。
"""
import pathlib
import re

import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.linalg import expm, solve_banded
from scipy.stats import norm

TEX = (pathlib.Path(__file__).resolve().parent.parent / "parts" / "ch09.tex").read_text(encoding="utf-8")


def close(a, b, tol, what):
    assert abs(a - b) <= tol, (what, a, b)


def cn(x, drift, diff, kill, u0, t_end, dt, forward=False):
    """u_t = drift u' + diff u'' - kill u（forward なら p_t = -(drift p)' + diff p'' - kill p、
    diff は定数）。両端は 0。クランク・ニコルソン法（初めの4歩は後退オイラー）。"""
    h = x[1] - x[0]
    xi = x[1:-1]
    b = drift(x) * np.ones_like(x)
    main = -2 * diff / h ** 2 - kill(xi)
    if forward:
        low = diff / h ** 2 + b[:-2] / (2 * h)
        up = diff / h ** 2 - b[2:] / (2 * h)
    else:
        low = diff / h ** 2 - b[1:-1] / (2 * h)
        up = diff / h ** 2 + b[1:-1] / (2 * h)
    u = u0[1:-1].copy()
    n = int(round(t_end / dt))

    def step(u, th, k):
        rhs = u * (1 + (1 - th) * k * main)
        rhs[1:] += (1 - th) * k * low[1:] * u[:-1]
        rhs[:-1] += (1 - th) * k * up[:-1] * u[1:]
        ab = np.zeros((3, len(u)))
        ab[0, 1:] = -th * k * up[:-1]
        ab[1] = 1 - th * k * main
        ab[2, :-1] = -th * k * low[1:]
        return solve_banded((1, 1), ab, rhs)

    hist = []
    for j in range(n):
        if j < 2:
            u = step(step(u, 1.0, dt / 2), 1.0, dt / 2)
        else:
            u = step(u, 0.5, dt)
        full = np.concatenate([[0.0], u, [0.0]])
        hist.append(((j + 1) * dt, full))
    return hist


# ---------- 9.1 2つの出口 ----------
L, X0, B = 2.0, 0.7, -0.4
x = np.linspace(0, L, 801)
h = x[1] - x[0]
# 点から出る初期値は、短い時間の推移密度（端の影響が無視できる）で置き換える
t0 = 0.005
u0 = norm.pdf(x, X0 + B * t0, np.sqrt(t0))
u0[0] = u0[-1] = 0
hist = cn(x, lambda z: B, 0.5, lambda z: 0 * z, u0, 2.0 - t0, 0.001, forward=True)
ts = np.array([t0] + [t0 + t for t, _ in hist])
qs = [u0] + [q for _, q in hist]
fm = np.array([0.5 * (4 * q[1] - q[2]) / (2 * h) for q in qs])
fp = np.array([0.5 * (4 * q[-2] - q[-3]) / (2 * h) for q in qs])
Ss = np.array([np.sum(q) * h for q in qs])
Fm, Fp = np.trapz(fm, ts), np.trapz(fp, ts)
close(Fm, 0.759, 1e-3, "F-")
close(Fp, 0.167, 1e-3, "F+")
close(Ss[-1], 0.074, 1e-3, "S(2)")
close(np.exp(-np.trapz(fm / Ss, ts)), 0.139, 1e-3, "exp(-Lambda-)")

beta = B
n = np.arange(1, 200)


def series_flux(t, y_from, upper):
    eta = (B ** 2 + n ** 2 * np.pi ** 2 / L ** 2) / 2
    arg = (L - y_from) if upper else y_from
    pref = np.pi / L ** 2 * np.exp(beta * (L - y_from) if upper else -beta * y_from)
    return pref * np.sum(n * np.sin(n * np.pi * arg / L) * np.exp(-eta * t))


for t in (0.2, 0.7, 2.0):
    i = np.argmin(abs(ts - t))
    close(series_flux(ts[i], X0, False), fm[i], 2e-3 * fm[i] + 1e-4, "series lower")
    close(series_flux(ts[i], X0, True), fp[i], 2e-3 * fp[i] + 1e-4, "series upper")
    close(series_flux(t, 1.0, True) / series_flux(t, 1.0, False), np.exp(B * L), 1e-12, "midpoint")
close(series_flux(20, X0, True) / series_flux(20, X0, False), np.exp(B * L), 1e-9, "ratio limit")
Pp = (1 - np.exp(-2 * B * X0)) / (1 - np.exp(-2 * B * L))
close(quad(series_flux, 1e-3, 60, args=(X0, True), limit=200)[0], Pp, 1e-4, "P(J=+)")
close(Pp, 0.190, 5e-4, "P+")
close(Pp / (1 - Pp), 0.234, 5e-4, "odds")


def fpt(t, x0, mu, s=1.0):
    return x0 / (s * np.sqrt(2 * np.pi * t ** 3)) * np.exp(-(x0 - mu * t) ** 2 / (2 * s * s * t))


def surv(t, x0, mu, s=1.0):
    return 1 - quad(fpt, 0, t, args=(x0, mu, s), limit=200, epsabs=1e-13)[0]


close(surv(2, X0, 0.4), 0.219, 5e-4, "removed world")
# 原因別の尤度（例題）
d1, d2, R = 6, 2, 40
aa = np.linspace(0.01, 0.4, 391)
close(aa[np.argmax(d1 * np.log(aa) - aa * R)], d1 / R, 1e-9, "mle1")
close(aa[np.argmax(d2 * np.log(aa) - aa * R)], d2 / R, 1e-9, "mle2")

# ---------- 9.2 切替 ----------
Q = np.array([[-0.3, 0.3], [0.6, -0.6]])
K = np.diag([0.2, 2.0])
pi0 = np.array([0.6, 0.4])


def nu(rho):
    return -max(np.linalg.eigvals(rho * Q - K).real)


for rho, val in ((0.1, 0.229), (1, 0.418), (10, 0.726)):
    close(nu(rho), val, 5e-4, "nu")
    D = np.sqrt((0.2 + 0.3 * rho - 2 - 0.6 * rho) ** 2 + 4 * rho ** 2 * 0.18)
    close(nu(rho), (2.2 + 0.9 * rho - D) / 2, 1e-12, "nu formula")
rr = np.logspace(-4, 4, 200)
vals = np.array([nu(r) for r in rr])
assert np.all(np.diff(vals) > 0)
close(vals[0], 0.2, 1e-3, "slow")
close(vals[-1], 0.8, 1e-3, "fast")
sol = solve_ivp(lambda t, v: v @ (Q - K), (0, 3), pi0, rtol=1e-11, atol=1e-13, dense_output=True)
for t in (0.5, 1, 3):
    close(sol.sol(t).sum(), 0.778 * np.exp(-0.418 * t) + 0.222 * np.exp(-2.682 * t), 1e-3, "S two")
    close(sol.sol(t).sum(), pi0 @ expm((Q - K) * t) @ np.ones(2), 1e-9, "expm")
    assert np.array([0, 1]) @ expm((Q - K) * 0.05) @ np.ones(2) < np.exp(-0.8 * 0.05)
    assert np.array([2 / 3, 1 / 3]) @ expm((Q - K) * t) @ np.ones(2) >= np.exp(-0.8 * t)

# ---------- 9.3 治療 ----------
def hz(t, x0, mu, s=1.0):
    return fpt(t, x0, mu, s) / surv(t, x0, mu, s)


hrd = lambda t: hz(t, 1, 0.5) / hz(t, 1, 1)
close(hrd(0.02), np.exp(-0.5), 5e-3, "HR0 drift")
grid = np.linspace(0.1, 0.4, 301)
v = [hrd(t) for t in grid]
close(grid[np.argmax(v)], 0.22, 0.01, "argmax")
close(max(v), 0.638, 5e-4, "max")
close(hrd(30), 0.31, 5e-3, "t=30")
import mpmath as mp  # 遠い時刻と t=5 の値は高精度で

mp.mp.dps = 60


def mhz(t, x0, mu, s=1):
    t, x0, mu, s = mp.mpf(t), mp.mpf(x0), mp.mpf(mu), mp.mpf(s)
    S = mp.ncdf((x0 - mu * t) / (s * mp.sqrt(t))) - mp.exp(2 * mu * x0 / s ** 2) * mp.ncdf((-x0 - mu * t) / (s * mp.sqrt(t)))
    return x0 / (s * mp.sqrt(2 * mp.pi * t ** 3)) * mp.exp(-(x0 - mu * t) ** 2 / (2 * s ** 2 * t)) / S, S


def mhr(t, a, b):
    return float(mhz(t, *a)[0] / mhz(t, *b)[0])


with mp.workdps(2500):
    close(mhr(4000, (1, 0.5), (1, 1)), 0.25, 0.002, "HR inf drift")
    close(mhr(4000, (2, 1), (1, 1)), 1.0, 0.002, "HR inf start")
    close(mhr(4000, (2, 1.5), (1, 1)), 2.25, 0.01, "cross limit")
    close(mhr(4000, (1, 1, 0.5), (1, 1, 1)), 4.0, 0.02, "sigma limit")
    close(mhr(200, (2, -1), (1, -1)), 0.648, 0.01, "mu<0")
assert mhr(0.05, (1, 1, 0.5), (1, 1, 1)) < 1e-6 and mhr(0.05, (2, 1.5), (1, 1)) < 1e-6
m = 1.0
close(2 * np.sinh(m) / np.sinh(2 * m), 0.648, 5e-4, "sinh")
close(mhr(5, (2, 1), (1, 1)), 0.943, 5e-4, "t=5 HR")
close(float(mhz(5, 1, 1)[1]), 0.0099, 5e-5, "S0(5)")
close(float(mhz(5, 2, 1)[1]), 0.042, 5e-4, "S1(5)")

# 二次の率：後退方程式の差分解（本文は平均と分散の方程式）
xq = np.linspace(-9, 19, 2801)
w = norm.pdf(xq, 10, 1)
w /= w.sum()
curves = {}
for r in (1, 4):
    hh = cn(xq, lambda z: -z, 0.5, lambda z: r * z ** 2 / 2, np.ones_like(xq), 6.0, 0.002)
    curves[r] = (np.array([t for t, _ in hh]), np.array([w @ u for _, u in hh]))
tq = curves[1][0]
lam = {r: -np.gradient(np.log(curves[r][1]), tq) for r in (1, 4)}
ratio = lam[4] / lam[1]


def at(t):
    return float(np.interp(t, tq, ratio))


mask = (tq > 0.3) & (tq < 2)
close(ratio[mask].min(), 0.658, 3e-3, "quad min")
close(tq[mask][np.argmin(ratio[mask])], 1.01, 0.02, "quad argmin")
close(at(5.9), 2.984, 5e-3, "quad limit")
close((np.sqrt(5) - 1) / (np.sqrt(2) - 1), 2.984, 5e-4, "formula")
# 例の値を固有値（差分行列の最小固有値）から確かめる
from scipy.linalg import eigh_tridiagonal


def ground(k):
    z = np.linspace(-9, 9, 3601)
    hh = z[1] - z[0]
    # h 変換で対称にした作用素 -(1/2)d^2 + z^2/2 - 1/2 + k z^2/2
    d = 1 / hh ** 2 + z ** 2 / 2 - 0.5 + k * z ** 2 / 2
    return eigh_tridiagonal(d, -0.5 / hh ** 2 * np.ones(len(z) - 1), select="i", select_range=(0, 0))[0][0]


close(ground(1), 0.207, 5e-4, "lambda0")
close(ground(0.5), 0.112, 5e-4, "lambda1")
close(ground(0.5) / ground(1), 0.543, 5e-4, "ratio")
close(np.sqrt(2) - 1, 0.414, 5e-4, "gamma0")
close((np.sqrt(1.5) - 1) / 0.5, 0.449, 5e-4, "gamma1")


# 途中で始まる治療：切り替え直後の密度
def q0(y, t, x0, mu):
    return (norm.pdf(y, x0 - mu * t, np.sqrt(t))
            - np.exp(2 * mu * x0) * norm.pdf(y, -x0 - mu * t, np.sqrt(t)))


for mu1 in (0.2, 2.0):
    u = 1e-8  # 誤差は sqrt(u) の大きさ
    val = quad(lambda z: q0(np.sqrt(u) * z, 1.0, 1.0, 1.0) / np.sqrt(u) * z * norm.pdf(z - mu1 * np.sqrt(u)), 0, 12)[0]
    close(val, fpt(1.0, 1.0, 1.0), 2e-3, "onset continuity")

# ---------- 9.4 依存する打ち切り ----------
xc = np.linspace(-8, 9, 1701)
wc = norm.pdf(xc, 1.5, np.sqrt(0.2))
wc /= wc.sum()
res = {}
for k in (1, 2):
    hh = cn(xc, lambda z: -z, 0.5, lambda z: k * z ** 2 / 2, np.ones_like(xc), 4.0, 0.002)
    tc = np.array([t for t, _ in hh])
    res[k] = np.array([wc @ u for _, u in hh])
# 打ち切りを無視した極限: 生存者(率の和)の E[k_T] = -(1/2) d log y / dt
sharp = np.sqrt(res[2])
for t, s1, s2 in ((0.5, 0.675, 0.697), (1, 0.564, 0.603), (2, 0.448, 0.497), (4, 0.295, 0.344)):
    close(float(np.interp(t, tc, res[1])), s1, 6e-4, ("S", t))
    close(float(np.interp(t, tc, sharp)), s2, 6e-4, ("S#", t))
assert np.all(sharp[10:] > res[1][10:])
# 例題（2つの型）
w1 = np.exp(-np.array([1, 3]))
w2 = np.exp(-np.array([2, 6]))
close(w1 @ [1, 3] / w1.sum(), 1.238, 5e-4, "lambda")
close(w2 @ [1, 3] / w2.sum(), 1.036, 5e-4, "lambda#")
# 重みの分散の発散時刻
ev = lambda t, y: 1e4 - y[0]
ev.terminal = True
blow = solve_ivp(lambda t, y: [2 * y[0] ** 2 - 2 * y[0] + 1], (0, 4), [0.2], events=ev, rtol=1e-10, atol=1e-12)
close(blow.t_events[0][0], 2.111, 1e-3, "blowup")

# ---------- 9.5 フィルタ ----------
def filt(events, t_end, steps=200000):
    """p の方程式を刻みで解き、対数尤度を積み上げる（行列指数を使わない）。"""
    p = pi0.copy()
    ll, t = 0.0, 0.0
    for ev_t, is_ev in [(e, True) for e in events] + [(t_end, False)]:
        s = solve_ivp(lambda u, z: np.r_[z[:2] @ Q - z[:2] * (np.diag(K) - z[:2] @ np.diag(K)),
                                          -z[:2] @ np.diag(K)],
                      (t, ev_t), np.r_[p, 0.0], rtol=1e-11, atol=1e-13)
        p, ll, t = s.y[:2, -1], ll + s.y[2, -1], ev_t
        if is_ev:
            kb = p @ np.diag(K)
            ll += np.log(kb)
            p = p * np.diag(K) / kb
    return p, ll


close(filt([0.7, 1.1, 2.9], 4.0)[1], -4.936, 5e-4, "loglik")
sol_p = solve_ivp(lambda u, z: z @ Q - z * (np.diag(K) - z @ np.diag(K)), (0, 0.7), pi0, rtol=1e-11, atol=1e-13)
p07 = sol_p.y[:, -1]
close(p07[1], 0.19, 2e-3, "p(0.7-)")
close(p07 @ np.diag(K), 0.542, 2e-3, "kbar")
close(2 * p07[1] / (p07 @ np.diag(K)), 0.70, 2e-3, "p(0.7)")
e = np.exp
for val, ref in ((1 / (1 + e(-2)), 0.881), (1 / (1 + 3 * e(-2)), 0.711), (0.881 * e(-1) + 0.119 * e(-3), 0.330),
                 (0.711 * e(-1) + 0.289 * e(-3), 0.276), (3 * e(-3) / (e(-1) + 3 * e(-3)), 0.289)):
    close(val, ref, 6e-4, "two types")

# ---------- 9.6 時間変更 ----------
for sv, ref in ((0.9, 0.370), (0.5, 2.20), (0.1, 63.3)):
    A = 1 / norm.ppf((1 + sv) / 2) ** 2
    close(A, ref, 0.005 * ref, "A")
    close(1 - quad(fpt, 0, A, args=(1.0, 0.0), limit=200)[0], sv, 1e-8, "time change")

# 時間変更の右辺が S に一致する（設計書の E9-6 の3種。乱数は使わない）
tg = np.linspace(0.05, 5, 400)
for sv in (np.exp(-tg ** 1.7), 1 / (1 + tg ** 2), 0.3 + 0.7 * np.exp(-tg ** 1.7)):
    A = norm.isf((1 - sv) / 2) ** -2
    assert np.all(np.diff(A) >= 0)
    assert np.max(np.abs(1 - 2 * norm.sf(1 / np.sqrt(A)) - sv)) <= 1e-12
# 付表の丸め値だけで例題と演習の A(t) を再現する
for u, x0, ref in ((1.645, 1, 0.370), (0.674, 1, 2.20), (0.1257, 1, 63.3), (0.6745, 2, 8.79), (0.2533, 2, 62.3)):
    close((x0 / u) ** 2, ref, 5e-3 if ref < 10 else 5e-2, "A table")
close(8 / (np.pi * 0.04), 63.7, 5e-2, "A4 asymptotic")

# ---------- 9.2・9.4・9.5 の追加の記述 ----------
# 打ち切り: 差 S# - S は t=3 付近で最大、比は増加
def surv_k(kappa, ts_):
    so = solve_ivp(lambda t, y: [-y[0] - kappa * y[1] * y[0], -2 * y[1] + 1 - kappa * y[1] ** 2,
                                 0.5 * kappa * (y[0] ** 2 + y[1])], (0, ts_[-1]), [1.5, 0.2, 0.0],
                   t_eval=ts_, rtol=1e-10, atol=1e-13)
    return np.exp(-so.y[2])


tl = np.linspace(0.05, 12, 240)
s1, ss_ = surv_k(1, tl), np.sqrt(surv_k(2, tl))
gap = ss_ - s1
close(tl[np.argmax(gap)], 3.0, 0.3, "gap argmax")
close(gap.max(), 0.05, 1e-3, "gap max")
assert np.all(np.diff(ss_ / s1) > 0) and gap[-1] < 0.03
# フィルタ: 無イベントの平衡点
p_eq = (2.7 - np.sqrt(2.16 + 2.97)) / 3.6
close(0.3 * (1 - p_eq) - 0.6 * p_eq - 1.8 * p_eq * (1 - p_eq), 0.0, 1e-12, "p eq")
close(p_eq, 0.121, 5e-4, "p eq value")

# ---------- 図の座標 ----------
def coords(after):
    i = TEX.index(after)
    blocks = re.findall(r"coordinates \{([^}]*)\}", TEX[i:])
    return [np.array([tuple(map(float, c.split(","))) for c in re.findall(r"\(([^)]*)\)", b)]) for b in blocks]


f1 = coords("ylabel={ハザード比}")
for t, val in f1[0][1:]:
    close(val, hrd(t), 1.5e-3, ("fig drift", t))
for t, val in f1[1][1:]:
    close(val, mhr(t, (2, 1), (1, 1)), 1.5e-3, ("fig start", t))
for t, val in coords(r"ylabel={$\mathrm{HR}(t)$}")[0]:
    if t >= 0.2:
        close(val, at(t), 6e-3, ("fig quad", t))
fs = coords("ylabel={生存確率}")
for t, val in fs[0][1:]:
    close(val, float(np.interp(t, tc, res[1])), 6e-4, ("fig S", t))
for t, val in fs[1][1:]:
    close(val, float(np.interp(t, tc, sharp)), 6e-4, ("fig S#", t))
fp_ = coords(r"ylabel={$p_t(1)$}")[0]
prev = None
for t, val in fp_:
    jumped = t in (0.7, 1.1, 2.9) and prev == t
    events = [ev_t for ev_t in (0.7, 1.1, 2.9) if ev_t < t - 1e-9 or (jumped and abs(ev_t - t) < 1e-9)]
    tt = t if t > 0 else 1e-9
    if jumped:
        p = filt(events, t + 1e-9)[0]
    else:
        p = filt(events, tt)[0]
    close(val, p[1], 2e-3, ("fig p", t))
    prev = t

# ---------- 演習 ----------
close(0.75 * (1 - e(-2)), 0.649, 6e-4, "A1")  # 付表の値で計算すると0.649
close((np.sqrt(1 + 3 * 8) - 1) / (np.sqrt(9) - 1), 2.0, 1e-12, "A2")
M = np.array([[-1, 1], [1, -1]]) - np.diag([1, 3])
close(-max(np.linalg.eigvals(M).real), 3 - np.sqrt(2), 1e-12, "A3")
Pb = 1 / (1 + e(-1))
close(Pb, 0.731, 5e-4, "B1")
close((1 - e(-1)) / (1 - e(-2)), Pb, 1e-12, "B1 scale")
close(2 * np.sinh(0.5) / np.sinh(1), 0.887, 5e-4, "B2")
close(mhr(300, (2, -0.5), (1, -0.5)), 0.887, 0.01, "B2 limit")
close(quad(lambda z: z ** 2 * e(-4 * z) * z * e(-z), 0, np.inf)[0], 6 / 625, 1e-10, "B3")
kb = lambda t: (2 + (t > 1) + (t > 2)) / (1 + t)
close(kb(0.999999) * kb(1.999999) * e(-quad(kb, 0, 4, points=[1, 2])[0]), 6 / 625, 1e-6, "B3 filter")
g = lambda z: norm.pdf(z)
S4 = quad(lambda z: g(z) * e(-4 * z * z / 2), -12, 12)[0]
Y4 = quad(lambda z: g(z) * e(-8 * z * z / 2), -12, 12)[0]
close(S4, 1 / np.sqrt(5), 1e-9, "C1 S")
close(Y4 ** 0.5, 0.577, 5e-4, "C1 S#")
a, r = 0.8, 3.0
S0 = lambda t, c: quad(lambda z: g(z) * e(-c * a * t * z * z / 2), -12, 12)[0]
for t in (0.3, 2.0):
    d = 1e-5
    h0 = -(np.log(S0(t + d, 1)) - np.log(S0(t - d, 1))) / (2 * d)
    h1 = -(np.log(S0(t + d, r)) - np.log(S0(t - d, r))) / (2 * d)
    close(h1 / h0, r * (1 + a * t) / (1 + r * a * t), 1e-5, "C2")

# B4: 定数 0.1 を足した治療
h0 = lambda t: -(np.log(surv_q(t + 1e-5)) - np.log(surv_q(t - 1e-5))) / 2e-5
surv_q = lambda t: np.exp(-solve_ivp(lambda u, y: [-2 * y[0] + 1 - y[0] ** 2, 0.5 * y[0]], (0, t), [1.0, 0.0],
                                     rtol=1e-12, atol=1e-14).y[1, -1])
close(1 + 0.1 / h0(2e-5), 1.2, 1e-4, "B4 zero")
close(1 + 0.1 / h0(15.0), 1.483, 5e-4, "B4 inf")
# B5
M5 = np.array([[-1.0, 1.0], [1.0, -3.0]])
for t in (0.3, 1.0, 4.0):
    val = (2 + np.sqrt(2)) / 4 * e(-(2 - np.sqrt(2)) * t) + (2 - np.sqrt(2)) / 4 * e(-(2 + np.sqrt(2)) * t)
    close(np.array([0.5, 0.5]) @ expm(M5 * t) @ np.ones(2), val, 1e-10, "B5")
    assert val >= e(-t)
# B6
hrA = lambda t: 0.5 * mhr(0.5 * t, (1, 1), (1, 1)) * float(mhz(0.5 * t, 1, 1)[0] / mhz(t, 1, 1)[0])
close(float(mhz(2.0, 1, 0.5, np.sqrt(0.5))[1]), float(mhz(1.0, 1, 1)[1]), 1e-9, "B6 AFT")
with mp.workdps(2500):
    close(mhr(4000, (1, 0.5, np.sqrt(0.5)), (1, 1)), 0.5, 0.002, "B6 inf")
assert mhr(0.02, (1, 0.5, np.sqrt(0.5)), (1, 1)) < 1e-6
# C4
for r_ in (0.3, 3.0):
    ys = np.logspace(-6, 8, 300)
    H = r_ * (np.sqrt(1 + ys) + 1) / (np.sqrt(1 + r_ * ys) + 1)
    assert np.all(np.diff(H) * (1 - r_) > 0)
    close(H[0], r_, 1e-5 * r_, "C4 y0")
    close(H[-1], np.sqrt(r_), 2e-3, "C4 yinf")
# D2: 長時間の量から母数が戻る
Lw, bw = 2.0, -0.4
eta1, R = bw ** 2 / 2 + np.pi ** 2 / (2 * Lw ** 2), np.exp(bw * Lw)
close(np.sqrt((np.log(R) ** 2 + np.pi ** 2) / (2 * eta1)), Lw, 1e-12, "D2")
# D3: 共有する静的な状態の同時生存
for t1, t2 in ((1.0, 3.0), (2.0, 2.0)):
    joint = quad(lambda z: g(z) * e(-(t1 + t2) * z * z / 2), -12, 12)[0]
    close(joint, (1 + t1 + t2) ** -0.5, 1e-9, "D3")
    assert joint > ((1 + t1) * (1 + t2)) ** -0.5

print("check_ch09: all passed")
