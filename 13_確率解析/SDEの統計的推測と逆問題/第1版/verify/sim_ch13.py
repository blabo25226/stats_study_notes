"""第13章のケーススタディ：テレグラフモデルを3つの観測条件で推定する。

目的
  (S) 独立な細胞の mRNA 数の1時点の分布だけ（正確に数える）
  (T) 1つの細胞の、露光中の平均に雑音が加わった時系列だけ
  (B) 別々の細胞の (S) と (T) の両方
で、何がどの精度で推定できるかを合成データで確かめる。合成データは推定の近似と別の方法
（ギレスピー法、跳びの時刻を正確に作る）で作る。

設定（時間の単位は mRNA の寿命 1/delta を 1 とする）
  主設定: k_on=1, k_off=2, k=12, delta=1。
  遅い切替: k_on=0.15, k_off=0.15, k=12, delta=1（定常分布が二峰）。
  観測: Y_i = kappa * (1/w) int_{i*Delta-w}^{i*Delta} N_s ds + eps_i, eps_i ~ N(0, omega^2)
        kappa=2, omega=2（既知）, Delta=0.5, w=0.25（既知）, コマ数 n=200。
  1時点: 細胞 M=500、正確な分子数。
  burn-in 40（時間）。出発点は (g,N)=(0,0)。

シード: default_rng(SeedSequence(20261313))。条件ごとに spawn する。

比べる理論値: 第13章の平均・自己共分散の式、MB2 系5.9 の平均と分散、
  命題13.1（2次の量で決まる組と、もう1つの解）、命題13.2（有限状態射影とフーリエ積分の尤度）。

合格の基準（結果を見る前に固定する）
  G1 生成器: 1時点の平均と分散（主・遅いの2設定）が理論値から 3.3 SE 以内（4個の比較）で、
     SE が理論値の 2% 以下。
  G2 尤度: 有限状態射影の尤度 L と、粒子フィルタ（多項リサンプリング、跳びはギレスピー法）の
     推定量 Lhat の比の平均が、1 から 4 SE 以内（25コマ、反復40）。
  G3 (S) 主設定: 95% ワルド区間（対数母数 alpha, beta, rho）の被覆率が 0.92 以上 0.975 以下
     （反復500。SE は約 0.0097）。
  G4 (T) 厳密尤度・主設定: 5母数の被覆率が 0.88 以上 0.99 以下（反復100、SE 約 0.022）。
  G5 (B) 厳密尤度・主設定: 同じ基準。
  G6 2次の量: 正規の擬似尤度の値が、真値ともう1つの解で相対 1e-8 以内で一致する。
失敗条件（起きたら結果を使わず、原因を調べる）
  F1 箱 K を 10 広げると最適点の対数尤度が 1e-4 より大きく変わる。
  F2 フーリエ積分の刻みと打ち切りを細かくすると対数尤度が 1e-4 より大きく変わる。
  F3 最適化が終わらない（勾配の最大成分が 0.05 を超える）反復が 5% を超える。
遅い切替の設定では、被覆率が基準を外れても失敗とはせず、そのまま記録する
（正規の近似が合わない設定を入れるのが目的）。

使い方: python sim_ch13.py  （結果は sim_ch13_result.json、図は ../figs/）
        python sim_ch13.py posthoc  （結果を見た後に加えた、厳密な尤度の収束しなかった反復の調査）
        python sim_ch13.py posthoc_gauss  （同じく、正規の擬似尤度の収束しなかった反復の調査）
        python sim_ch13.py figs  （保存した結果から図だけを作り直す）
  並列数は SIM13_WORKERS（既定は10以下）。SIM13_CACHE にフォルダを指定すると1件ずつ保存して再開できる。
  厳密尤度の反復推定があるので、通しの計算は数分では終わらない。保存した結果との照合は check_ch13.py で行う。
"""
import json
import math
import os
import pathlib
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
from scipy.linalg import expm, solve_toeplitz, cholesky, solve_triangular, toeplitz
from scipy.optimize import minimize
from scipy.special import gammaln, roots_jacobi

HERE = pathlib.Path(__file__).resolve().parent
RESULT = HERE / "sim_ch13_result.json"
FIGS = HERE.parent / "figs"
SEED = 20261313

MAIN = dict(kon=1.0, koff=2.0, k=12.0, delta=1.0, kappa=2.0)
SLOW = dict(kon=0.15, koff=0.15, k=12.0, delta=1.0, kappa=2.0)
OMEGA, DT, W, NFRAME, MCELL, BURN = 2.0, 0.5, 0.25, 200, 500, 40.0
NAMES = ["kon", "koff", "k", "delta", "kappa"]


def vec(p):
    return np.array([p[n] for n in NAMES], float)


def ratios(th):
    kon, koff, k, delta = th[:4]
    return np.array([kon / delta, koff / delta, k / delta])


# ---------------- 理論値 ----------------
def moments(kon, koff, k, delta):
    """定常の平均、指数の係数 B1(速さ delta), B2(速さ c*delta), c。"""
    p = kon / (kon + koff)
    c = (kon + koff) / delta
    rho = k / delta
    m = rho * p
    b2 = -rho * rho * p * (1 - p) / (c * c - 1)
    b1 = rho * p + rho * rho * p * (1 - p) * c / (c * c - 1)
    return m, b1, b2, c


def gfac(x):
    return (math.exp(x) - 1) * (1 - math.exp(-x)) / (x * x)


def vfac(x):
    return 2 * (x - 1 + math.exp(-x)) / (x * x)


def autocov_y(th, n, dt=DT, w=W, omega=OMEGA):
    kon, koff, k, delta, kappa = th
    m, b1, b2, c = moments(kon, koff, k, delta)
    lam = (delta, c * delta)
    amp = (kappa ** 2 * b1, kappa ** 2 * b2)
    h = np.arange(n)
    r = sum(a * gfac(l * w) * np.exp(-l * dt * h) for a, l in zip(amp, lam))
    r[0] = sum(a * vfac(l * w) for a, l in zip(amp, lam)) + omega ** 2
    return kappa * m, r


def mirror(th):
    """2次の量が同じ、もう1つの解（命題13.1）。存在しなければ None。"""
    kon, koff, k, delta, kappa = th
    m, b1, b2, c = moments(kon, koff, k, delta)
    mY = kappa * m                                     # E Y
    d2, c2 = c * delta, 1 / c
    a_slowc, a_c = kappa ** 2 * b2, kappa ** 2 * b1   # 新しい delta の係数、c*delta の係数
    odds = -a_c * (c2 * c2 - 1) / mY ** 2             # (1-p)/p
    kap2 = (a_slowc + c2 * a_c) / mY
    if not (odds > 0 and kap2 > 0):
        return None
    p2 = 1 / (1 + odds)
    rho2 = mY / (kap2 * p2)
    return np.array([c2 * p2 * d2, c2 * (1 - p2) * d2, rho2 * d2, d2, kap2])


# ---------------- ギレスピー法（ベクトル化） ----------------
def gillespie_snapshot(rng, par, size, t_end=BURN, k_cells=None):
    kon, koff, k, delta = par["kon"], par["koff"], par["k"], par["delta"]
    kk = np.full(size, k) if k_cells is None else np.asarray(k_cells, float)
    g = np.zeros(size, np.int64)
    n = np.zeros(size, np.int64)
    t = np.zeros(size)
    idx = np.arange(size)
    while idx.size:
        gi, ni = g[idx], n[idx]
        a1 = kon * (1 - gi) + koff * gi
        a2 = kk[idx] * gi
        a0 = a1 + a2 + delta * ni
        tn = t[idx] + rng.exponential(size=idx.size) / a0
        live = tn < t_end
        t[idx] = tn
        u = rng.random(idx.size) * a0
        sw = live & (u < a1)
        up = live & (u >= a1) & (u < a1 + a2)
        dn = live & (u >= a1 + a2)
        g[idx[sw]] ^= 1
        n[idx[up]] += 1
        n[idx[dn]] -= 1
        idx = idx[live]
    return n


def gillespie_frames(rng, par, ncell, nframe=NFRAME, dt=DT, w=W, burn=BURN, g0=None, n0=None):
    """露光窓 [burn+i*dt-w, burn+i*dt] の N の平均（i=1..nframe）と、最後の (g,N)。"""
    kon, koff, k, delta = par["kon"], par["koff"], par["k"], par["delta"]
    ends = burn + dt * np.arange(1, nframe + 1)
    bounds = np.empty(2 * nframe)
    bounds[0::2] = ends - w
    bounds[1::2] = ends
    g = np.zeros(ncell, np.int64) if g0 is None else g0.copy()
    n = np.zeros(ncell, np.int64) if n0 is None else n0.copy()
    t = np.zeros(ncell)
    b = np.zeros(ncell, np.int64)        # 次の境界の番号（奇数なら窓の中）
    area = np.zeros((ncell, nframe))
    idx = np.arange(ncell)
    while idx.size:
        gi, ni, bi = g[idx], n[idx], b[idx]
        a1 = kon * (1 - gi) + koff * gi
        a2 = k * gi
        a0 = a1 + a2 + delta * ni
        tn = t[idx] + rng.exponential(size=idx.size) / a0
        nxt = bounds[bi]
        hit = tn >= nxt
        tn = np.where(hit, nxt, tn)
        inwin = (bi & 1) == 1
        area[idx[inwin], bi[inwin] // 2] += ni[inwin] * (tn[inwin] - t[idx[inwin]])
        t[idx] = tn
        u = rng.random(idx.size) * a0
        go = ~hit
        sw = go & (u < a1)
        up = go & (u >= a1) & (u < a1 + a2)
        dn = go & (u >= a1 + a2)
        g[idx[sw]] ^= 1
        n[idx[up]] += 1
        n[idx[dn]] -= 1
        b[idx[hit]] += 1
        idx = idx[b[idx] < 2 * nframe]
    return area / w, g, n


def observe(rng, par, abar, omega=OMEGA):
    return par["kappa"] * abar + omega * rng.standard_normal(abar.shape)


# ---------------- (S) 1時点の分布の厳密な尤度 ----------------
def snapshot_pmf(alpha, beta, rho, nmax, nodes=60):
    x, wt = roots_jacobi(nodes, beta - 1, alpha - 1)
    phi = (1 + x) / 2
    wt = wt / wt.sum()
    mu = rho * phi
    n = np.arange(nmax + 1)
    logp = n[None, :] * np.log(mu)[:, None] - mu[:, None] - gammaln(n + 1)[None, :]
    return wt @ np.exp(logp)


def nll_snapshot(logq, counts):
    a, b, r = np.exp(logq)
    if not (1e-3 < a < 1e3 and 1e-3 < b < 1e3 and 1e-2 < r < 1e3):
        return 1e10
    pm = snapshot_pmf(a, b, r, len(counts) - 1)
    return -float(np.sum(counts * np.log(np.maximum(pm, 1e-300))))


# ---------------- (T) 正規の擬似尤度（平均と共分散は厳密） ----------------
def nll_gauss(logth, y, omega=OMEGA):
    th = np.exp(logth)
    if np.any(th > 1e3) or np.any(th < 1e-3):
        return 1e10
    kon, koff, k, delta, kappa = th
    c = (kon + koff) / delta
    if abs(c - 1) < 1e-4:
        th = th.copy()
        th[0] *= 1.0005
    mean, r = autocov_y(th, len(y), omega=omega)
    try:
        L = cholesky(toeplitz(r), lower=True)
    except np.linalg.LinAlgError:
        return 1e10
    z = solve_triangular(L, y - mean, lower=True)
    return float(0.5 * z @ z + np.log(np.diag(L)).sum() + 0.5 * len(y) * math.log(2 * math.pi))


# ---------------- (T) 有限状態射影＋フーリエ積分の尤度（命題13.2） ----------------
def generator(kon, koff, k, delta, K):
    """状態 (g,n) の番号は g*(K+1)+n。箱の外への率は対角にだけ残る。"""
    m = K + 1
    Q = np.zeros((2 * m, 2 * m))
    for g in (0, 1):
        for n in range(m):
            i = g * m + n
            sw = kon if g == 0 else koff
            Q[i, (1 - g) * m + n] += sw
            out = sw + delta * n + (k if g else 0.0)
            if g and n < K:
                Q[i, i + 1] += k
            if n > 0:
                Q[i, i - 1] += delta * n
            Q[i, i] -= out
    return Q


def stationary(kon, koff, k, delta, K):
    big = K + 60
    Q = generator(kon, koff, k, delta, big)
    m = big + 1
    Q[m + big, m + big] += k           # 定常分布を作るときだけ上端を反射にする
    A = Q.T.copy()
    A[-1, :] = 1.0
    rhs = np.zeros(2 * m)
    rhs[-1] = 1.0
    pi = np.linalg.solve(A, rhs)
    return np.concatenate([pi[: K + 1], pi[m: m + K + 1]])


def box_size(k, delta):
    rho = k / delta
    return int(min(70, max(26, math.ceil(rho + 5.5 * math.sqrt(rho) + 1))))


class Exact:
    def __init__(self, th, K=None, omega=OMEGA, dt=DT, w=W, hfac=1.0, ufac=1.0, ymax=None):
        kon, koff, k, delta, kappa = th
        K = box_size(k, delta) if K is None else K
        self.K, self.omega = K, omega
        Q = generator(kon, koff, k, delta, K)
        num = np.tile(np.arange(K + 1), 2).astype(float)
        top = kappa * K if ymax is None else max(kappa * K, ymax)
        period = top + 11 * omega
        self.h = 2 * math.pi / period * hfac
        U = 5.2 / omega * ufac
        J = int(math.ceil(U / self.h))
        self.u = self.h * np.arange(J + 1)
        d = Q.shape[0]
        M = np.empty((J + 1, d * d), complex)
        base = w * Q.astype(complex)
        diag = 1j * kappa * num
        ii = np.arange(d)
        for j, u in enumerate(self.u):
            A = base.copy()
            A[ii, ii] += u * diag
            M[j] = expm(A).ravel()
        coef = self.h / math.pi * np.exp(-0.5 * (omega * self.u) ** 2)
        coef[0] *= 0.5
        self.M = M * coef[:, None]
        self.P = expm((dt - w) * Q) if dt > w else np.eye(d)
        self.mu = stationary(kon, koff, k, delta, K)
        self.num = num
        self.d = d

    def kernels(self, y):
        ph = np.exp(-1j * np.outer(y, self.u))
        H = (ph.real @ self.M.real - ph.imag @ self.M.imag)
        return H.reshape(len(y), self.d, self.d)

    def contrib(self, y, final_count=None):
        H = self.kernels(y)
        a = self.mu.copy()
        out = np.empty(len(y))
        for i in range(len(y)):
            a = (a @ self.P) @ H[i]
            if final_count is not None and i == len(y) - 1:
                a = np.where(self.num == final_count, a, 0.0)
            c = a.sum()
            if not c > 0:
                return np.full(len(y), -1e10 / len(y))
            out[i] = math.log(c)
            a /= c
        return out

    def loglik(self, y, final_count=None):
        return float(self.contrib(y, final_count).sum())


def contrib_exact(logth, y):
    """時刻ごとの負の対数尤度と重み（1）。範囲外は None。"""
    th = np.exp(logth)
    kon, koff, k, delta, kappa = th
    if not (0.005 < kon < 80 and 0.005 < koff < 80 and 0.5 < k < 200 and 0.02 < delta < 20
            and 0.1 < kappa < 15 and k / delta < 55):
        return None
    return -Exact(th).contrib(y), np.ones(len(y))


def contrib_joint(logth, y, counts):
    r = contrib_exact(logth, y)
    if r is None:
        return None
    pm = snapshot_pmf(*ratios(np.exp(logth)), nmax=len(counts) - 1)
    return (np.concatenate([r[0], -np.log(np.maximum(pm, 1e-300))]),
            np.concatenate([r[1], counts]))


def total(r):
    return 1e10 if r is None else float(r[0] @ r[1])


def nll_exact(logth, y):
    return total(contrib_exact(logth, y))


def nll_joint(logth, y, counts):
    return total(contrib_joint(logth, y, counts))


# ---------------- 最適化と区間 ----------------
def num_grad(f, x, h=1e-4):
    return np.array([(f(x + h * e) - f(x - h * e)) / (2 * h) for e in np.eye(len(x))])


def num_hess(f, x, h=2e-3):
    d = len(x)
    E = np.eye(d) * h
    f0 = f(x)
    H = np.zeros((d, d))
    fp = [f(x + E[i]) for i in range(d)]
    fm = [f(x - E[i]) for i in range(d)]
    for i in range(d):
        H[i, i] = (fp[i] - 2 * f0 + fm[i]) / h ** 2
        for j in range(i):
            v = (f(x + E[i] + E[j]) - fp[i] - fp[j] + f0) / h ** 2
            H[i, j] = H[j, i] = v
    return H


def fit(fc, x0, maxiter=40):
    """BHHH 法：時刻（細胞）ごとのスコアの外積を情報の近似にし、直線探索をする。fc は寄与を返す。"""
    x = np.array(x0, float)
    d = len(x)
    h = 1e-5
    cur = fc(x)
    fx = total(cur)
    lam = 1e-3
    for _ in range(maxiter):
        S = np.empty((len(cur[0]), d))
        for i, e in enumerate(np.eye(d)):
            nxt = fc(x + h * e)
            if nxt is None:                      # 探索範囲の端では後ろ向き差分
                nxt = fc(x - h * e)
                S[:, i] = (cur[0] - nxt[0]) / h
            else:
                S[:, i] = (nxt[0] - cur[0]) / h
        g = S.T @ cur[1]
        if np.max(np.abs(g)) < 0.02:
            break
        B = (S * cur[1][:, None]).T @ S
        while True:
            p = -np.linalg.solve(B + lam * np.diag(np.diag(B) + 1.0), g)
            nrm = np.max(np.abs(p))
            if nrm > 0.5:
                p *= 0.5 / nrm
            new = fc(x + p)
            fn = total(new)
            if fn < fx or lam > 1e4:
                break
            lam *= 10
        if not fn < fx:
            break
        small = fx - fn < 1e-6
        x, fx, cur = x + p, fn, new
        lam = max(lam / 10, 1e-4)
        if small:
            break
    return x, fx


def summarize(f, x, truth):
    """最適点でのヘッセ行列から、対数母数の SE と 95% 区間が真値を含むか。"""
    H = num_hess(f, x)
    g = num_grad(f, x)
    try:
        cov = np.linalg.inv(H)
        pd = bool(np.all(np.linalg.eigvalsh(H) > 0))
    except np.linalg.LinAlgError:
        cov, pd = np.full_like(H, np.nan), False
    se = np.sqrt(np.where(np.diag(cov) > 0, np.diag(cov), np.nan))
    cover = np.abs(x - np.log(truth)) <= 1.959964 * se
    return dict(est=np.exp(x).tolist(), se=se.tolist(), cover=cover.tolist(), pd=pd,
                gmax=float(np.max(np.abs(g))), cov=cov.tolist(), hess=H.tolist())


def fit_snapshot(counts, truth):
    f = lambda q: nll_snapshot(q, counts)
    r = minimize(f, np.log(truth), method="Nelder-Mead",
                 options=dict(xatol=1e-6, fatol=1e-9, maxiter=2000))
    out = summarize(f, r.x, truth)
    out["nll"] = float(r.fun)
    return out


def fit_gauss(y, start, truth):
    f = lambda q: nll_gauss(q, y)
    r = minimize(f, np.log(start), method="BFGS", options=dict(gtol=1e-3, maxiter=200))
    out = summarize(f, r.x, truth)
    out["nll"] = float(r.fun)
    return out


def fit_exact(y, start, truth, counts=None):
    fc = (lambda q: contrib_exact(q, y)) if counts is None else (lambda q: contrib_joint(q, y, counts))
    x, fx = fit(fc, np.log(start))
    out = summarize(lambda q: total(fc(q)), x, truth)
    out["nll"] = float(fx)
    return out


def counts_of(n):
    return np.bincount(n).astype(float)


def job_snapshot(args):
    counts, truth3 = args
    out = fit_snapshot(counts, truth3)
    pm = snapshot_pmf(*out["est"], nmax=200)
    M = counts.sum()
    exp = M * pm
    obs = np.zeros(201)
    obs[: len(counts)] = counts
    # 期待度数が5以上になるようにまとめてピアソン統計量を作る
    bins_o, bins_e, o, e = [], [], 0.0, 0.0
    for i in range(201):
        o += obs[i]
        e += exp[i]
        if e >= 5:
            bins_o.append(o)
            bins_e.append(e)
            o = e = 0.0
    bins_o[-1] += o
    bins_e[-1] += e
    bo, be = np.array(bins_o), np.array(bins_e)
    from scipy.stats import chi2
    stat = float(np.sum((bo - be) ** 2 / be))
    out["pearson_p"] = float(chi2.sf(stat, max(1, len(bo) - 1 - 3)))
    return out


def job_series(args):
    """1組の時系列: 正規の擬似尤度、厳密尤度、(counts があれば) 両方。"""
    y, truth, counts, do_exact = args
    g = fit_gauss(y, truth, truth)
    res = dict(gauss=g)
    if do_exact:
        # 正規の擬似尤度の解は2つあるので、厳密尤度は真値の側（真値に近い出発点）から始める
        ex = fit_exact(y, truth, truth)
        res["exact"] = ex
        if counts is not None:
            res["joint"] = fit_exact(y, ex["est"], truth, counts=counts)
    return res


def pf_loglik(rng, par, y, N):
    """粒子フィルタ（多項リサンプリング）。粒子はギレスピー法で進める。"""
    kon, koff, k, delta = par["kon"], par["koff"], par["k"], par["delta"]
    _, g, n = gillespie_frames(rng, par, N, nframe=1, dt=BURN, w=W, burn=0.0)
    total = 0.0
    for i, yi in enumerate(y):
        ab, g, n = gillespie_frames(rng, par, N, nframe=1, dt=DT, w=W, burn=0.0, g0=g, n0=n)
        lw = -0.5 * ((yi - par["kappa"] * ab[:, 0]) / OMEGA) ** 2 - math.log(OMEGA * math.sqrt(2 * math.pi))
        mx = lw.max()
        wt = np.exp(lw - mx)
        total += mx + math.log(wt.mean())
        anc = rng.choice(N, size=N, p=wt / wt.sum())
        g, n = g[anc], n[anc]
    return total


def job_pf(args):
    seed, y, N = args
    return pf_loglik(np.random.default_rng(seed), MAIN, y, N)


def retry_job(args):
    """メモリが一時的に足りないときは、待って同じ計算をやり直す（入力が同じなら結果も同じ）。"""
    fn, job = args
    for i in range(40):
        try:
            return fn(job)
        except MemoryError:
            if i == 39:
                raise
            time.sleep(20)


def robust(rng, fn):
    """乱数を使う生成で一時的にメモリが足りないときは、乱数の状態を戻してやり直す。"""
    state = rng.bit_generator.state
    for i in range(60):
        try:
            return fn()
        except MemoryError:
            if i == 59:
                raise
            rng.bit_generator.state = state
            time.sleep(20)


class Cache:
    """map の結果を1件ずつ保存する（途中で止まっても続きから計算する）。

    環境変数 SIM13_CACHE にフォルダを指定したときだけ使う。結果は乱数の種で決まるので、値は変わらない。
    コードを変えたときはフォルダを消すこと。
    """

    def __init__(self, ex):
        self.ex = ex
        d = os.environ.get("SIM13_CACHE")
        self.dir = pathlib.Path(d) if d else None
        if self.dir:
            self.dir.mkdir(parents=True, exist_ok=True)

    def map(self, tag, fn, jobs, chunksize=1):
        if self.dir is None:
            return list(self.ex.map(retry_job, [(fn, j) for j in jobs], chunksize=chunksize))
        paths = [self.dir / f"{tag}_{i}.pkl" for i in range(len(jobs))]
        futs = {}
        for i, (p, job) in enumerate(zip(paths, jobs)):
            if not p.exists():
                futs[self.ex.submit(retry_job, (fn, job))] = i
        error = None
        for f in as_completed(futs):
            i = futs[f]
            if f.exception() is not None:
                error = f.exception()
                continue
            tmp = paths[i].with_suffix(".tmp")
            tmp.write_bytes(pickle.dumps(f.result()))
            tmp.replace(paths[i])
        if error is not None:
            raise error
        return [pickle.loads(p.read_bytes()) for p in paths]


def cover_table(results, key, names):
    cov = np.array([r[key]["cover"] for r in results], float)
    est = np.log(np.array([r[key]["est"] for r in results]))
    se = np.array([r[key]["se"] for r in results])
    R = len(results)
    return {nm: dict(mean=float(np.exp(est[:, i].mean())), sd_log=float(est[:, i].std(ddof=1)),
                     se_log_med=float(np.nanmedian(se[:, i])), cover=float(cov[:, i].mean()),
                     cover_se=float(math.sqrt(max(cov[:, i].mean() * (1 - cov[:, i].mean()), 1e-12) / R)),
                     med=float(np.exp(np.median(est[:, i]))))
            for i, nm in enumerate(names)}


def job_profile(args):
    kind, y, counts, delta, x0s = args
    ld = math.log(delta)
    ins = lambda z: np.insert(z, 3, ld)
    best, bz = 1e18, None
    for x0 in x0s:
        start = np.delete(np.array(x0), 3)
        if kind == "gauss":
            f = lambda z: nll_gauss(ins(z), y)
            r = minimize(f, start, method="BFGS", options=dict(gtol=1e-3, maxiter=200))
            z, fz = r.x, r.fun
        else:
            if kind == "exact":
                fc = lambda z: contrib_exact(ins(z), y)
            else:
                fc = lambda z: contrib_joint(ins(z), y, counts)
            if fc(start) is None:
                continue
            z, fz = fit(fc, start, maxiter=30)
        if fz < best:
            best, bz = float(fz), z
    return kind, delta, best, None if bz is None else np.exp(ins(bz)).tolist()


def job_check(args):
    """1組目のデータで、もう1つの解、箱と刻みの確認を行う。"""
    y, tr, gest, eest = args
    mt = mirror(tr)
    mg = mirror(gest)
    out = dict(mirror_truth=None if mt is None else mt.tolist())
    if mt is not None:
        out["G6_rel"] = float(abs(nll_gauss(np.log(mt), y) - nll_gauss(np.log(tr), y)) / abs(nll_gauss(np.log(tr), y)))
    if mg is not None:
        out["mirror_gauss_est"] = mg.tolist()
        out["nll_gauss_est"] = nll_gauss(np.log(gest), y)
        out["nll_gauss_mirror"] = nll_gauss(np.log(mg), y)
        out["nll_exact_at_mirror"] = -Exact(mg, K=min(80, box_size(mg[2], mg[3]) + 10)).loglik(y)
        mf = fit_exact(y, mg, tr)
        out["exact_from_mirror"] = dict(est=mf["est"], nll=mf["nll"])
    out["nll_exact_est"] = -Exact(eest).loglik(y)
    out["box_change"] = float(abs(Exact(eest, K=box_size(eest[2], eest[3]) + 10).loglik(y) - Exact(eest).loglik(y)))
    out["quad_change"] = float(abs(Exact(eest, hfac=0.7, ufac=1.3).loglik(y) - Exact(eest).loglik(y)))
    return out


def main():
    t0 = time.time()
    res = dict(seed=SEED, versions=dict(python=sys.version.split()[0], numpy=np.__version__))
    ss = np.random.SeedSequence(SEED).spawn(10)
    rng = [np.random.default_rng(s) for s in ss]
    R_S, R_G, R_E = 500, 200, 100
    workers = int(os.environ.get("SIM13_WORKERS", "0")) or max(1, min(10, os.cpu_count() - 1))
    ex = ProcessPoolExecutor(max_workers=workers)
    cm = Cache(ex)

    # G1
    g1 = {}
    for name, par, r in (("main", MAIN, rng[0]), ("slow", SLOW, rng[1])):
        n = robust(r, lambda: gillespie_snapshot(r, par, 200000).astype(float))
        m, b1, b2, c = moments(par["kon"], par["koff"], par["k"], par["delta"])
        v = b1 + b2
        mu4 = float(np.mean((n - n.mean()) ** 4))
        g1[name] = dict(mean=float(n.mean()), mean_th=m, mean_se=float(n.std() / math.sqrt(n.size)),
                        var=float(n.var()), var_th=v, var_se=float(math.sqrt((mu4 - n.var() ** 2) / n.size)))
    res["G1"] = g1
    print("G1", time.time() - t0, flush=True)

    data = {}
    for si, (name, par) in enumerate((("main", MAIN), ("slow", SLOW))):
        r = rng[2 + si]
        abar = robust(r, lambda: gillespie_frames(r, par, R_G)[0])
        Y = observe(r, par, abar)
        snaps = robust(r, lambda: gillespie_snapshot(r, par, R_S * MCELL).reshape(R_S, MCELL))
        data[name] = (Y, [counts_of(s) for s in snaps])

    # (S)
    for name, par in (("main", MAIN), ("slow", SLOW)):
        tr = ratios(vec(par))
        out = cm.map(f"S_{name}", job_snapshot, [(c, tr) for c in data[name][1]], chunksize=4)
        res[f"S_{name}"] = cover_table([dict(s=o) for o in out], "s", ["alpha", "beta", "rho"])
        res[f"S_{name}"]["pearson_reject"] = float(np.mean([o["pearson_p"] < 0.05 for o in out]))
        res[f"S_{name}"]["first"] = dict(est=out[0]["est"], se=out[0]["se"])
        data[name + "_S"] = out
        print("S", name, time.time() - t0, flush=True)

    # (T), (B)
    for name, par in (("main", MAIN), ("slow", SLOW)):
        Y, cnt = data[name]
        tr = vec(par)
        jobs = [(Y[i], tr, cnt[i] if i < R_E else None, i < R_E) for i in range(R_G)]
        jobs_e = cm.map(f"E_{name}", job_series, jobs[:R_E])
        print("E", name, time.time() - t0, flush=True)
        jobs_g = cm.map(f"G_{name}", job_series, jobs[R_E:], chunksize=2)
        allg = jobs_e + jobs_g
        res[f"Tg_{name}"] = cover_table(allg, "gauss", NAMES)
        res[f"Tg_{name}_100"] = cover_table(jobs_e, "gauss", NAMES)
        res[f"T_{name}"] = cover_table(jobs_e, "exact", NAMES)
        res[f"B_{name}"] = cover_table(jobs_e, "joint", NAMES)
        for key in ("exact", "joint"):
            res[f"{name}_{key}_unconverged"] = int(sum(o[key]["gmax"] > 0.05 for o in jobs_e))
            res[f"{name}_{key}_notpd"] = int(sum(not o[key]["pd"] for o in jobs_e))
        res[f"{name}_gauss_notpd"] = int(sum(not o["gauss"]["pd"] for o in allg))
        res[f"{name}_gauss_unconverged"] = int(sum(o["gauss"]["gmax"] > 0.05 for o in allg))
        res[f"{name}_gauss_unconverged_100"] = int(sum(o["gauss"]["gmax"] > 0.05 for o in jobs_e))
        res[f"{name}_first"] = {k: dict(est=jobs_e[0][k]["est"], se=jobs_e[0][k]["se"], nll=jobs_e[0][k]["nll"])
                                for k in ("gauss", "exact", "joint")}
        # 比と時間の尺度（alpha,beta,rho）の被覆率：(T) と (B)
        A = np.array([[1, 0, 0, -1, 0], [0, 1, 0, -1, 0], [0, 0, 1, -1, 0]], float)
        for key, lab in (("exact", "T"), ("joint", "B")):
            z = []
            for o in jobs_e:
                v = np.sqrt(np.diag(A @ np.array(o[key]["cov"]) @ A.T))
                d = A @ np.log(o[key]["est"]) - np.log(ratios(tr))
                z.append((np.abs(d) <= 1.959964 * v, v, A @ np.log(o[key]["est"])))
            res[f"{lab}_{name}_ratio"] = {nm: dict(cover=float(np.mean([a[0][i] for a in z])),
                                                   sd_log=float(np.std([a[2][i] for a in z], ddof=1)),
                                                   se_log_med=float(np.nanmedian([a[1][i] for a in z])))
                                          for i, nm in enumerate(["alpha", "beta", "rho"])}
        data[name + "_fits"] = jobs_e
        data[name + "_A"] = A
        print("T/B", name, time.time() - t0, flush=True)

    # 余分なばらつき（細胞ごとに k が違う）で (S)
    r = rng[4]
    kc = r.gamma(10.0, MAIN["k"] / 10.0, size=R_S * MCELL)
    snaps = robust(r, lambda: gillespie_snapshot(r, MAIN, R_S * MCELL, k_cells=kc).reshape(R_S, MCELL))
    cnt = [counts_of(s) for s in snaps]
    tr = ratios(vec(MAIN))
    out = cm.map("X", job_snapshot, [(c, tr) for c in cnt], chunksize=4)
    res["X_S"] = cover_table([dict(s=o) for o in out], "s", ["alpha", "beta", "rho"])
    res["X_S"]["pearson_reject"] = float(np.mean([o["pearson_p"] < 0.05 for o in out]))
    # 別々に推定した (alpha,beta,rho) の食い違い（ワルド統計量、参考の線は自由度3）
    A = data["main_A"]
    from scipy.stats import chi2
    q = chi2.ppf(0.95, 3)
    for lab, snapfits in (("correct", data["main_S"]), ("extra", out)):
        rej = []
        for i, o in enumerate(data["main_fits"]):
            d = A @ np.log(o["exact"]["est"]) - np.log(snapfits[i]["est"])
            V = A @ np.array(o["exact"]["cov"]) @ A.T + np.array(snapfits[i]["cov"])
            rej.append(float(d @ np.linalg.solve(V, d)) > q)
        res[f"disagree_{lab}"] = float(np.mean(rej))
    print("X", time.time() - t0, flush=True)

    # 1組目: もう1つの解、箱と刻みの確認、同じ細胞の場合
    for name, par in (("main", MAIN), ("slow", SLOW)):
        data[name + "_y"] = data[name][0][0]
        args = (data[name][0][0], vec(par), np.array(data[name + "_fits"][0]["gauss"]["est"]),
                np.array(data[name + "_fits"][0]["exact"]["est"]))
        res[f"{name}_check"] = cm.map(f"CHK_{name}", job_check, [args])[0]
    print("check", time.time() - t0, flush=True)

    # G2 粒子フィルタとの比較（25コマ）
    y = data["main_y"][:25]
    exact25 = Exact(vec(MAIN)).loglik(y)
    seeds = ss[5].spawn(40)
    pf = cm.map("PF", job_pf, [(s, y, 4000) for s in seeds])
    ratio = np.exp(np.array(pf) - exact25)
    res["G2"] = dict(exact=exact25, ratio_mean=float(ratio.mean()), ratio_se=float(ratio.std(ddof=1) / math.sqrt(len(ratio))),
                     loglik_sd=float(np.std(pf, ddof=1)))
    print("G2", time.time() - t0, flush=True)

    # プロファイル（delta）
    grid = np.exp(np.linspace(math.log(0.4), math.log(6.0), 25))
    for name, par in (("main", MAIN), ("slow", SLOW)):
        y = data[name + "_y"]
        counts = data[name][1][0]
        tr = vec(par)
        mt = mirror(tr)
        lo = np.log(tr)
        hi = np.log(mt) if mt is not None else lo
        g2 = grid if name == "main" else np.exp(np.linspace(math.log(0.1), math.log(2.5), 25))
        jobs = [(kind, y, counts, float(d), [lo, hi]) for kind in ("gauss", "exact", "joint") for d in g2]
        prof = {}
        for kind, d, v, est in cm.map(f"P_{name}", job_profile, jobs):
            prof.setdefault(kind, []).append((d, v, est))
        res[f"profile_{name}"] = prof
        print("profile", name, time.time() - t0, flush=True)
    ex.shutdown()
    res["seconds"] = time.time() - t0
    res["first_data"] = {name: dict(y=data[name + "_y"].tolist(), counts=data[name][1][0].tolist())
                         for name in ("main", "slow")}
    RESULT.write_text(json.dumps(res), encoding="utf-8")
    figures(res)
    print("done", res["seconds"])


def figures(res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    FIGS.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))
    styles = dict(gauss=("tab:red", "--", "time series, Gaussian"), exact=("tab:blue", "-", "time series, exact"),
                  joint=("black", ":", "both, exact"))
    for ax, name, title in zip(axes, ("main", "slow"), ("main setting", "slow switching")):
        prof = res[f"profile_{name}"]
        for kind, (col, ls, lab) in styles.items():
            pts = sorted(p for p in prof[kind] if p[1] < 1e9)
            d = np.array([p[0] for p in pts])
            v = np.array([p[1] for p in pts])
            ax.plot(d, -(v - v.min()), color=col, ls=ls, label=lab)
        ax.axhline(-1.92, color="gray", lw=0.6)
        ax.set_xscale("log")
        ax.set_ylim(-20, 1)
        ax.set_title(title)
        ax.set_xlabel(r"$\delta$")
        from matplotlib.ticker import FixedLocator, NullLocator, FixedFormatter
        ticks = [0.5, 1, 2, 3, 5] if name == "main" else [0.1, 0.3, 1, 2]
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.xaxis.set_major_formatter(FixedFormatter([str(t) for t in ticks]))
        ax.xaxis.set_minor_locator(NullLocator())
    axes[0].set_ylabel("profile log-likelihood (max = 0)")
    axes[0].legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIGS / "ch13_profile.pdf")
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.2), gridspec_kw=dict(width_ratios=[2, 1]))
    for row, name, par, title in ((0, "main", MAIN, "main setting"), (1, "slow", SLOW, "slow switching")):
        y = np.array(res["first_data"][name]["y"])
        counts = np.array(res["first_data"][name]["counts"])
        t = DT * np.arange(1, len(y) + 1)
        axes[row, 0].plot(t, y, lw=0.7, color="tab:blue")
        axes[row, 0].set_ylabel("Y")
        axes[row, 0].set_title(title + ": movie of one cell")
        n = np.arange(len(counts))
        axes[row, 1].bar(n, counts / counts.sum(), color="0.75", label="cells")
        est = res[f"S_{name}"]["first"]["est"]
        xs = np.arange(0, 32)
        axes[row, 1].plot(xs, snapshot_pmf(*est, nmax=31), "o-", ms=2.5, color="tab:blue", label="telegraph fit")
        m = np.sum(n * counts) / counts.sum()
        v = np.sum((n - m) ** 2 * counts) / counts.sum()
        xf = np.linspace(-4, 31, 200)
        axes[row, 1].plot(xf, np.exp(-(xf - m) ** 2 / (2 * v)) / math.sqrt(2 * math.pi * v), color="tab:red", ls="--", label="normal")
        axes[row, 1].set_title("snapshot of 500 cells")
        axes[row, 1].set_ylabel("fraction of cells")
    axes[1, 0].set_xlabel("time")
    axes[1, 1].set_xlabel("mRNA count")
    axes[0, 1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIGS / "ch13_data.pdf")
    plt.close(fig)


# ---------------- 事後の解析（結果を見た後に加えた） ----------------
# 失敗条件 F3（勾配の最大成分が 0.05 を超える反復が 5% を超える）が (T) の厳密尤度で起きたので、原因を調べる。
# 対象の反復を、同じデータのまま、減衰つきニュートン法でさらに最大化し、被覆率がどう変わるかを見る。
# 事前に決めた合否の判定は変えない。結果は sim_ch13_result.json の "posthoc" に足す。


def at_boundary(est):
    """contrib_exact の探索範囲の端（k/delta=55 など）にあるか。"""
    kon, koff, k, delta, kappa = est
    return bool(k / delta > 54.5 or k > 198 or kappa < 0.101 or kappa > 14.9)


def refine(f, truth, est, maxiter):
    """減衰つきニュートン法で続きを最大化し、最後の点で SE と被覆を作り直す。"""
    x = np.log(est)
    fx = f(x)
    f0 = fx
    for _ in range(maxiter):
        g = num_grad(f, x)
        if np.max(np.abs(g)) < 0.02:
            break
        H = num_hess(f, x)
        w, V = np.linalg.eigh(H)
        step = -(V @ ((V.T @ g) / np.maximum(np.abs(w), 1.0)))
        nrm = np.max(np.abs(step))
        if nrm > 0.5:
            step *= 0.5 / nrm
        for s in (1.0, 0.5, 0.25, 0.1, 0.03):
            fn = f(x + s * step)
            if fn < fx:
                x, fx = x + s * step, fn
                break
        else:
            break
    out = summarize(f, x, truth)
    out["nll"] = float(fx)
    out["gain"] = float(f0 - fx)
    return out


def refine_job(args):
    y, truth, fit0 = args
    return refine(lambda q: nll_exact(q, y), truth, fit0["est"], 12)


def gauss_job(args):
    """正規の擬似尤度の当てはめと、勾配の最大成分が 0.05 を超えたときの追加の最大化。"""
    y, truth = args
    g = fit_gauss(y, truth, truth)
    new = refine(lambda q: nll_gauss(q, y), truth, g["est"], 30) if g["gmax"] > 0.05 else None
    return g, new


def at_gauss_edge(est):
    """nll_gauss の探索範囲の端（母数が 1e3 か 1e-3）にあるか。"""
    return bool(max(est) > 990 or min(est) < 1.01e-3)


def undefined_cover(fits, edge=at_boundary):
    """探索範囲の端に着いた反復と、SE が出ない反復の数え方を3通りにした被覆率。

    端では数値ヘッセ行列が罰則の値をまたぐので、SE が出た母数の値にも意味がない。
    out: 含まないと数える。drop: 除く。within: 含むと数える。
    """
    cov = np.array([f["cover"] for f in fits], bool)
    se = np.array([f["se"] for f in fits], float)
    bnd = np.array([edge(f["est"]) for f in fits])
    table = {}
    for j, nm in enumerate(NAMES):
        und = bnd | np.isnan(se[:, j])
        hit = int(cov[~und, j].sum())
        table[nm] = dict(undefined=int(und.sum()), out=hit / len(fits), drop=hit / int((~und).sum()),
                         within=(hit + int(und.sum())) / len(fits))
    return table


def posthoc_gauss():
    res = json.loads(RESULT.read_text(encoding="utf-8"))
    ss = np.random.SeedSequence(SEED).spawn(10)
    rng = [np.random.default_rng(s) for s in ss]
    ex = ProcessPoolExecutor(max_workers=int(os.environ.get("SIM13_WORKERS", "0")) or max(1, min(10, os.cpu_count() - 1)))
    cm = Cache(ex)
    post = {}
    for si, (name, par) in enumerate((("main", MAIN), ("slow", SLOW))):
        r = rng[2 + si]
        abar = robust(r, lambda: gillespie_frames(r, par, 200)[0])
        Y = observe(r, par, abar)
        assert np.allclose(Y[0], res["first_data"][name]["y"])
        tr = vec(par)
        out = cm.map(f"GP_{name}", gauss_job, [(Y[i], tr) for i in range(200)], chunksize=2)
        fits = [g for g, _ in out]
        merged = [dict(gauss=g if new is None else new) for g, new in out]
        for R, suf in ((200, ""), (100, "_100")):
            table = cover_table([dict(gauss=f) for f in fits[:R]], "gauss", NAMES)
            saved = res[f"Tg_{name}{suf}"]
            assert all(abs(table[n]["cover"] - saved[n]["cover"]) < 1e-12 for n in NAMES)
            res[f"{name}_gauss_unconverged{suf}"] = int(sum(f["gmax"] > 0.05 for f in fits[:R]))
        entry = {}
        for R in (200, 100):
            table = cover_table(merged[:R], "gauss", NAMES)
            entry[str(R)] = dict(
                unconverged_after=int(sum(o["gauss"]["gmax"] > 0.05 for o in merged[:R])),
                cover={n: table[n]["cover"] for n in NAMES},
                med={n: table[n]["med"] for n in NAMES},
                undefined_after=undefined_cover([m["gauss"] for m in merged[:R]], edge=at_gauss_edge),
                cover_change_max=float(max(abs(table[n]["cover"] - res[f"Tg_{name}" + ("" if R == 200 else "_100")][n]["cover"])
                                           for n in NAMES)))
        post[name] = entry
        print(name, res[f"{name}_gauss_unconverged"], res[f"{name}_gauss_unconverged_100"], entry, flush=True)
    ex.shutdown()
    res["posthoc_gauss"] = post
    RESULT.write_text(json.dumps(res), encoding="utf-8")


def posthoc():
    res = json.loads(RESULT.read_text(encoding="utf-8"))
    ss = np.random.SeedSequence(SEED).spawn(10)
    rng = [np.random.default_rng(s) for s in ss]
    ex = ProcessPoolExecutor(max_workers=int(os.environ.get("SIM13_WORKERS", "0")) or max(1, min(8, os.cpu_count() - 1)))
    cm = Cache(ex)
    post = {}
    for si, (name, par) in enumerate((("main", MAIN), ("slow", SLOW))):
        r = rng[2 + si]
        abar = robust(r, lambda: gillespie_frames(r, par, 200)[0])
        Y = observe(r, par, abar)
        assert np.allclose(Y[0], res["first_data"][name]["y"])
        tr = vec(par)
        fits = cm.map(f"E_{name}", job_series, [(Y[i], tr, None, True) for i in range(100)])
        fits = [f["exact"] for f in fits]
        bad = [i for i, f in enumerate(fits) if f["gmax"] > 0.05]
        bnd = [i for i in bad if at_boundary(fits[i]["est"])]
        inner = [i for i in bad if i not in bnd]
        new = cm.map(f"R_{name}", refine_job, [(Y[i], tr, fits[i]) for i in inner])
        refined = dict(zip(inner, new))
        merged = [dict(exact=refined.get(i, f)) for i, f in enumerate(fits)]
        table = cover_table(merged, "exact", NAMES)
        post[name] = dict(
            unconverged=len(bad), boundary=len(bnd), inner=len(inner),
            boundary_kover=[float(fits[i]["est"][2] / fits[i]["est"][3]) for i in bnd],
            inner_gmax_after=float(max([o["gmax"] for o in new], default=0.0)),
            inner_gain_max=float(max([o["gain"] for o in new], default=0.0)),
            inner_move_max=float(max([np.max(np.abs(np.log(refined[i]["est"]) - np.log(fits[i]["est"])))
                                      for i in inner], default=0.0)),
            cover={n: table[n]["cover"] for n in NAMES},
            med={n: table[n]["med"] for n in NAMES},
            undefined_before=undefined_cover(fits),
            undefined_after=undefined_cover([m["exact"] for m in merged]),
        )
        print(name, post[name], flush=True)
    ex.shutdown()
    res["posthoc"] = post
    RESULT.write_text(json.dumps(res), encoding="utf-8")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "posthoc":
        posthoc()
    elif len(sys.argv) > 1 and sys.argv[1] == "posthoc_gauss":
        posthoc_gauss()
    elif len(sys.argv) > 1 and sys.argv[1] == "figs":
        figures(json.loads(RESULT.read_text(encoding="utf-8")))
    else:
        main()
