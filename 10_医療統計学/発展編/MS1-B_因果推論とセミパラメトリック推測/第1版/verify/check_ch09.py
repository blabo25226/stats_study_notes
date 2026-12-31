"""第9章の本文と解答の恒等式・数値を確かめる。不一致なら非0で終わる。乱数は有限分布の確率を作るためだけに使う。

方法：
- 有限の分布で、部分モデル P_t の汎関数を数値微分し、影響関数とスコアの内積と比べる（本文の計算を写さない）。
- 2層の例は、分数で全列挙する。
- 設計書の表の漸近値は、格子上の数値積分で、影響関数の2次の積率から計算する。
"""
import itertools
import json
from fractions import Fraction as F
from math import erf, exp, sqrt
from pathlib import Path

import numpy as np

N_CHECK = 0


def ok(cond, msg):
    global N_CHECK
    N_CHECK += 1
    if not cond:
        raise AssertionError(msg)


def close(a, b, msg, tol=1e-7):
    ok(abs(float(a) - float(b)) <= tol, f"{msg}: {a} vs {b}")


def Phi(z):
    return 0.5 * (1 + erf(z / sqrt(2)))


# ---------- 1. 有限の分布で、微分と内積を比べる ----------
def functionals(p, yv):
    """p[x,a,y] の同時確率から psi1, psi, psi_T を返す"""
    px = p.sum(axis=(1, 2))
    pxa = p.sum(axis=2)
    mu = (p * yv).sum(axis=2) / pxa
    pa = p.sum(axis=(0, 2))[1]
    e = pxa[:, 1] / px
    psi1 = (px * mu[:, 1]).sum()
    psi = (px * (mu[:, 1] - mu[:, 0])).sum()
    psiT = (px * e * (mu[:, 1] - mu[:, 0])).sum() / pa
    return psi1, psi, psiT, mu, e, px, pa


def check_finite():
    rng = np.random.default_rng(9)
    yv = np.array([0.0, 1.0, 3.0])
    for _ in range(20):
        p = rng.uniform(0.2, 1, (3, 2, 3))
        p /= p.sum()
        psi1, psi, psiT, mu, e, px, pa = functionals(p, yv)
        S = rng.uniform(-1, 1, p.shape)
        S -= (p * S).sum()
        h = 1e-6
        plus = functionals(p * (1 + h * S), yv)
        minus = functionals(p * (1 - h * S), yv)
        d1, d, dT = [(plus[i] - minus[i]) / (2 * h) for i in range(3)]
        X = np.arange(3)[:, None, None]
        A = np.arange(2)[None, :, None]
        ex = e[X]
        m1, m0 = mu[:, 1][X], mu[:, 0][X]
        Y = yv[None, None, :]
        phi1 = A / ex * (Y - m1) + m1 - psi1
        phi0 = (1 - A) / (1 - ex) * (Y - m0) + m0 - (psi1 - psi)
        phi = phi1 - phi0
        phiT = A / pa * (Y - m0 - psiT) - (1 - A) / pa * ex / (1 - ex) * (Y - m0)
        phiTk = A / pa * (Y - m1) - (1 - A) / pa * ex / (1 - ex) * (Y - m0) + ex / pa * (m1 - m0 - psiT)
        phi, phi1, phiT, phiTk = [np.broadcast_to(f, p.shape) for f in (phi, phi1, phiT, phiTk)]
        close(d1, (p * phi1 * S).sum(), "psi1 の微分", 1e-6)
        close(d, (p * phi * S).sum(), "psi の微分", 1e-6)
        close(dT, (p * phiT * S).sum(), "psiT の微分", 1e-6)
        for f in (phi, phiT, phiTk):
            close((p * f).sum(), 0, "平均0")
        # 分散の式
        s2 = (p * (Y - mu[np.arange(3)[:, None], np.arange(2)][:, :, None]) ** 2).sum(axis=2) / p.sum(axis=2)
        tau = mu[:, 1] - mu[:, 0]
        V = (px * (s2[:, 1] / e + s2[:, 0] / (1 - e) + (tau - psi) ** 2)).sum()
        close((p * phi ** 2).sum(), V, "効率限界の式")
        VT = (px * (e * (s2[:, 1] + (tau - psiT) ** 2) + e ** 2 * s2[:, 0] / (1 - e))).sum() / pa ** 2
        close((p * phiT ** 2).sum(), VT, "ATT の分散")
        red = (px * e * (1 - e) * (tau - psiT) ** 2).sum() / pa ** 2
        close((p * phiT ** 2).sum() - (p * phiTk ** 2).sum(), red, "既知の e の差")
        # 接空間の分解：phi は割り付けの成分をもたない。phiT の成分は (A-e)(tau-psiT)/p
        def proj_A(f):
            f = np.broadcast_to(f, p.shape)
            gxa = (p * f).sum(axis=2) / p.sum(axis=2)
            gx = (p * f).sum(axis=(1, 2)) / px
            return np.broadcast_to((gxa - gx[:, None])[:, :, None], p.shape)
        ok(np.abs(proj_A(phi)).max() < 1e-10, "phi の割り付け成分")
        ok(np.abs(proj_A(phiT) - (A - ex) * (tau[X] - psiT) / pa).max() < 1e-10, "phiT の割り付け成分")
        ok(np.abs(phiT - proj_A(phiT) - phiTk).max() < 1e-10, "射影 = 既知の e の影響関数")


# ---------- 2. 2層の例（分数で全列挙） ----------
E = {0: F(1, 5), 1: F(4, 5)}
M1 = {0: F(2), 1: F(6)}
M0 = {0: F(1), 1: F(3)}


def av(f):
    return sum(f(x) for x in (0, 1)) / 2


def check_two_strata():
    tau = {x: M1[x] - M0[x] for x in (0, 1)}
    psi = av(lambda x: tau[x])
    ok(psi == 2, "psi")
    ok(av(lambda x: 1 / E[x] + 1 / (1 - E[x])) == F(25, 4), "第1項")
    ok(av(lambda x: (tau[x] - psi) ** 2) == 1, "第2項")
    p = av(lambda x: E[x])
    psiT = av(lambda x: E[x] * tau[x]) / p
    ok(psiT == F(13, 5), "psiT")
    VT = av(lambda x: E[x] * (1 + (tau[x] - psiT) ** 2) + E[x] ** 2 / (1 - E[x])) / p ** 2
    red = av(lambda x: E[x] * (1 - E[x]) * (tau[x] - psiT) ** 2) / p ** 2
    ok(VT == F(489, 50) and red == F(544, 625), f"ATT {VT} {red}")
    close(VT - red, 8.9096, "既知の e の限界", 1e-9)
    # 剰余項：誤った e=1/2 と mu1=3
    R = lambda eb, mb: av(lambda x: (1 - E[x] / eb[x]) * (mb[x] - M1[x]))
    half = {0: F(1, 2), 1: F(1, 2)}
    three = {0: F(3), 1: F(3)}
    ok(R(half, three) == F(6, 5), "剰余 両方誤り")
    ok(R(E, three) == 0 and R(half, M1) == 0, "剰余 片方正しい")
    # AIPW の期待値を全列挙で確かめる
    lhs = av(lambda x: E[x] / half[x] * (M1[x] - three[x]) + three[x]) - av(lambda x: M1[x])
    ok(lhs == F(6, 5), "偏りの直接計算")
    # 反例：e だけ正しい（e は定数 p、mu=0）
    pc, m, s2 = F(1, 2), F(4), F(1)
    naive = (s2 + m ** 2) / pc - m ** 2
    true = s2 / pc
    ok(naive == 18 and true == 2 and naive - true == m ** 2 * (1 - pc) / pc, "e だけ正しい")
    # 反例：mu だけ正しい（e のモデルは定数）
    psi1 = av(lambda x: M1[x])
    var_mu = av(lambda x: (M1[x] - psi1) ** 2)
    true = av(lambda x: 1 / E[x]) + var_mu
    naive = av(lambda x: E[x] / p ** 2) + var_mu
    ok(var_mu == 4 and true == F(57, 8) and naive == 6, f"mu だけ正しい {true} {naive}")
    cov = 2 * Phi(1.96 * sqrt(6 / 7.125)) - 1
    close(cov, 0.928, "被覆率", 2e-3)
    close(1.96 * 0.9177, 1.7987, "本文の手計算", 1e-3)
    close(Phi(1.80), 0.9641, "付表 Phi(1.80)", 5e-5)
    # (C4) を外す：e の推定を 1/2 に固定
    v = av(lambda x: (E[x] + (1 - E[x])) / F(1, 4)) + 1
    ok(v == 5 and av(lambda x: 1 / E[x] + 1 / (1 - E[x])) + 1 == F(29, 4), "C4 の反例")


# ---------- 3. TMLE の例 ----------
def expit(t):
    return 1 / (1 + np.exp(-np.clip(t, -700, 700)))


def check_tmle():
    Y1 = np.array([1] * 7 + [0] * 3)
    Y0 = np.array([1] * 4 + [0] * 6)
    lo, hi = -10.0, 10.0
    for _ in range(200):
        d = (lo + hi) / 2
        U = (2 * (Y1 - expit(2 * d))).sum() + (-2 * (Y0 - expit(-2 * d))).sum()
        lo, hi = (d, hi) if U > 0 else (lo, d)
    close(expit(2 * d), 0.65, "mu1*")
    close(expit(-2 * d), 0.35, "mu0*")
    # 腕ごとに別の delta
    close(Y1.mean() - Y0.mean(), 0.3, "psi*")


# ---------- 4. (C5) と (C2) の反例、標本内の当てはめ ----------
def check_cross_counter():
    for n in (1e8, 1e12):
        eh = 0.5 + 0.2 * n ** -0.25
        close(sqrt(n) * (1 - 0.5 / eh) * 5 * n ** -0.25, 2.0, "C5 の偏り", 0.01)
    close(Phi(0.96) - Phi(-2.96), 0.830, "C5 の被覆率", 1e-3)
    close(Phi(0.96), 0.8315, "付表 Phi(0.96)", 5e-5)
    close(Phi(2.96), 0.9985, "付表 Phi(2.96)", 5e-5)
    # C2：B_n の確率 n^{-1/2}、そこで e の推定が 1/n
    for n in (10 ** 4, 10 ** 6):
        v = n ** -0.5 * 0.5 * (n - 2) ** 2
        ok(v > 0.4 * n ** 1.5, "C2 の分散の発散")
    # 標本内の当てはめ：分散 Var mu + E[s2 (ec+1-c)^2 / e]
    e = np.array([0.2, 0.8])
    for c in (0.0, 0.5, 1.0):
        lhs = (e * (c + (1 - c) / e) ** 2).mean() + (1 - e).mean() * 0
        rhs = ((e * c + 1 - c) ** 2 / e).mean()
        close(lhs, rhs, "標本内の当てはめ")


# ---------- 5. 密度の2乗の積分 ----------
def check_density():
    x = (np.arange(200000) + 0.5) / 200000
    f = 0.5 + x
    fh = 1.2 - 0.4 * x
    w = 1 / len(x)
    psi = (f ** 2).sum() * w
    close(psi, 13 / 12, "psi")
    one = 2 * (fh * f).sum() * w - (fh ** 2).sum() * w
    close(one - psi, -((fh - f) ** 2).sum() * w, "剰余は2乗")
    close(4 * ((f ** 3).sum() * w - psi ** 2), 4 * (1.25 - (13 / 12) ** 2), "分散")
    S = np.cos(7 * x)
    S -= (S * f).sum() * w
    h = 1e-5
    d = ((((1 + h * S) * f) ** 2).sum() - (((1 - h * S) * f) ** 2).sum()) * w / (2 * h)
    close(d, (2 * (f - psi) * S * f).sum() * w, "密度汎関数の微分", 1e-6)


# ---------- 6. 設計書の表の漸近値 ----------
def grid(L=12.0, m=961):
    x = np.linspace(-L, L, m)
    w = np.exp(-x ** 2 / 2)
    w /= w.sum()
    X1, X2 = np.meshgrid(x, x, indexing="ij")
    return X1.ravel(), X2.ravel(), np.outer(w, w).ravel()


def pop_logit(Z, e, w):
    eta = np.zeros(Z.shape[1])
    for _ in range(100):
        ew = expit(Z @ eta)
        g = Z.T @ (w * (e - ew))
        H = (Z * (w * ew * (1 - ew))[:, None]).T @ Z
        step = np.linalg.solve(H, g)
        eta += step
        if np.abs(step).max() < 1e-12:
            return eta, H
    raise RuntimeError("population logit")


def theory(c2):
    """X2^2 の係数 c2 の下の、各推定量の母集団の極限と n×漸近分散、素朴な分散"""
    x1, x2, w = grid()
    e = expit(0.25 + 0.7 * x1 + c2 * x2 ** 2)
    mu = {1: 1 + x1 + x2 ** 2, 0: x1 + x2 ** 2}
    one = np.ones_like(x1)
    Zr = np.column_stack([one, x1, x2 ** 2])
    Zw = np.column_stack([one, x1, x2])
    pa = {1: e, 0: 1 - e}

    def moment(IF):
        """IF(a, eps) は eps の1次式。IF^2 の期待値"""
        tot = 0.0
        for a in (0, 1):
            c0 = IF(a, 0.0)
            c1 = IF(a, 1.0) - c0
            tot += (w * pa[a] * (c0 ** 2 + c1 ** 2)).sum()
        return tot

    out = {}
    eta, I = pop_logit(Zr, e, w)
    ipw = lambda a, eps: (mu[a] + eps) * (a / e - (1 - a) / (1 - e)) - 1
    out["ipw_true"] = dict(limit=1.0, V=moment(ipw))
    s = lambda a: Zr * (a - e)[:, None]
    C = sum(((w * pa[a] * ipw(a, 0.0))[:, None] * s(a)).sum(axis=0) for a in (0, 1))
    g = np.linalg.solve(I, C)
    out["ipw_est"] = dict(limit=1.0, V=moment(lambda a, eps: ipw(a, eps) - s(a) @ g))

    for name, ce, cm in (("both", True, True), ("e_only", True, False),
                         ("mu_only", False, True), ("none", False, False)):
        Z = Zr if ce else Zw
        W = Zr if cm else Zw
        eta, I = pop_logit(Z, e, w)
        eh = expit(Z @ eta)
        beta, M = {}, {}
        for a in (0, 1):
            M[a] = (W * (w * pa[a])[:, None]).T @ W
            beta[a] = np.linalg.solve(M[a], W.T @ (w * pa[a] * mu[a]))
        m = {a: W @ beta[a] for a in (0, 1)}
        lim = (w * (m[1] + e / eh * (mu[1] - m[1]) - m[0] - (1 - e) / (1 - eh) * (mu[0] - m[0]))).sum()
        D = lambda a, eps: (m[1] - m[0] + a / eh * (mu[a] + eps - m[1])
                            - (1 - a) / (1 - eh) * (mu[a] + eps - m[0]))
        G_eta = -((w * (e * (mu[1] - m[1]) * (1 - eh) / eh
                        + (1 - e) * (mu[0] - m[0]) * eh / (1 - eh)))[:, None] * Z).sum(axis=0)
        G = {1: ((w * (1 - e / eh))[:, None] * W).sum(axis=0),
             0: -((w * (1 - (1 - e) / (1 - eh)))[:, None] * W).sum(axis=0)}
        k_eta = np.linalg.solve(I, G_eta)
        k = {a: np.linalg.solve(M[a], G[a]) for a in (0, 1)}

        def IF(a, eps, D=D):
            resid = mu[a] + eps - m[a]
            return D(a, eps) - lim + (Z @ k_eta) * (a - eh) + (W @ k[a]) * resid

        out[name] = dict(limit=lim, V=moment(IF), V_naive=moment(lambda a, eps: D(a, eps) - lim),
                         G_eta=np.abs(G_eta).max(), G_mu=max(np.abs(G[0]).max(), np.abs(G[1]).max()))
    # 正しい結果モデルで標準化する推定量（処置の係数。共通の傾き）
    ex = (w * e).sum()
    Zr_e = Zr.T @ (w * e)
    proj = np.linalg.solve((Zr * w[:, None]).T @ Zr, Zr_e)
    out["std"] = dict(limit=1.0, V=1.0 / (ex - Zr_e @ proj))
    return out


def clipped_oracle(c2, delta, L=40.0, m=1601):
    """e を [delta, 1-delta] に切り詰め、mu は真値の AIPW の n×分散（残差の分散1、tau 一定）"""
    x = np.linspace(-L, L, m)
    w = np.exp(-x ** 2 / 2)
    w /= w.sum()
    tot = 0.0
    for i, x1 in enumerate(x):
        e = expit(0.25 + 0.7 * x1 + c2 * x ** 2)
        ec = np.clip(e, delta, 1 - delta)
        tot += w[i] * (w * (e / ec ** 2 + (1 - e) / (1 - ec) ** 2)).sum()
    return tot


def check_table():
    t = theory(-0.2)
    bound = 2 + exp(-0.25 + 0.245) / sqrt(0.6) + exp(0.25 + 0.245) / sqrt(1.4)
    close(bound, 4.671, "効率限界の閉じた式", 2e-3)
    close(t["both"]["V"], bound, "数値積分と閉じた式", 1e-4)
    ok(t["both"]["G_eta"] < 1e-8 and t["both"]["G_mu"] < 1e-8, "両方正しい：補正0")
    ok(t["e_only"]["G_mu"] < 1e-8 and t["e_only"]["G_eta"] > 1e-2, "e だけ正しい：e の補正だけ")
    ok(t["mu_only"]["G_eta"] < 1e-8 and t["mu_only"]["G_mu"] > 1e-2, "mu だけ正しい：mu の補正だけ")
    for k in ("both", "e_only", "mu_only"):
        close(t[k]["limit"], 1, f"{k} の極限", 1e-8)
    # 付表の手計算（本文）
    close(2 + 0.9950 * 1.2910 + 1.6405 * 0.8452, 4.671, "本文の手計算", 1e-3)
    for k, v in t.items():
        sd = sqrt(v["V"] / 1000)
        cov = ""
        if "V_naive" in v:
            cov = f" coverage_pred={2 * Phi(1.96 * sqrt(v['V_naive'] / v['V'])) - 1:.4f}"
        print(f"  {k:8s} limit={v['limit']:.4f} sd(n=1000)={sd:.4f}{cov}")
    print("  clipped oracle, c2=-0.5 and -0.2 (n x var):")
    prev = 0
    for d in (0.01, 0.005, 0.001, 1e-4, 1e-6):
        a, b = clipped_oracle(-0.5, d), clipped_oracle(-0.2, d)
        print(f"    delta={d:g}: {a:.2f}  {b:.3f}")
        ok(a > prev, "切り詰めを弱めると増える")
        prev = a


# ---------- 7. 本文で足した例：3方向、集計表、ATT の剰余項 ----------
def check_added():
    z = np.linspace(-12, 12, 200001)
    w = np.exp(-z ** 2 / 2)
    w /= w.sum()
    close((w * np.abs(z)).sum(), sqrt(2 / np.pi), "E|Z|", 1e-7)
    close(av(lambda x: (2 * x - 1) * (M1[x] - M0[x])), 1, "S1 の微分")
    # 集計表（群の平均）
    n = {(0, 1): 10, (0, 0): 40, (1, 1): 40, (1, 0): 10}
    m = {(0, 1): 2.2, (0, 0): 1.0, (1, 1): 5.8, (1, 0): 3.2}

    def aipw(eh, mh):
        tot = 0.0
        for (x, a), k in n.items():
            d = mh(x, 1) - mh(x, 0)
            d += (m[x, a] - mh(x, a)) * (1 / eh(x) if a else -1 / (1 - eh(x)))
            tot += k * d
        return tot / 100
    prop = lambda x: n[x, 1] / 50
    close(aipw(lambda x: 0.5, lambda x, a: m[x, a]), 1.9, "(1)")
    close(aipw(prop, lambda x, a: 0.0), 1.9, "(2)")
    close(aipw(lambda x: 0.5, lambda x, a: 3.0), 3.64, "(3)")
    v = sum(k * ((1 / (prop(x) if a else 1 - prop(x))) ** 2
                 + (m[x, 1] - m[x, 0] - 1.9) ** 2) for (x, a), k in n.items()) / 100
    close(v, 6.74, "標本分散")
    close(sqrt(v / 100), 0.260, "標準誤差", 5e-4)
    # ATT の剰余項（有限の分布で全列挙）
    rng = np.random.default_rng(91)
    for _ in range(20):
        px = rng.dirichlet(np.ones(4))
        e, eb = rng.uniform(0.05, 0.95, 4), rng.uniform(0, 0.9, 4)
        m1, m0, mb = rng.normal(size=(3, 4))
        lhs = (px * (e * (m1 - mb) - (1 - e) * eb / (1 - eb) * (m0 - mb))).sum() - (px * e * (m1 - m0)).sum()
        close(lhs, (px * (e - eb) / (1 - eb) * (m0 - mb)).sum(), "ATT の剰余項")


# ---------- 8. 演習の数値 ----------
def check_exercises():
    # 9.2
    px = {0: F(3, 4), 1: F(1, 4)}
    e = {0: F(1, 2), 1: F(1, 10)}
    tau = {0: F(2), 1: F(6)}
    psi = sum(px[x] * tau[x] for x in px)
    V = sum(px[x] * (4 / e[x] + 1 / (1 - e[x]) + (tau[x] - psi) ** 2) for x in px)
    ok(psi == 3 and V == F(187, 9), f"演習9.2 {psi} {V}")
    close(sqrt(V / 1000), 0.144, "演習9.2 の標準誤差", 5e-4)
    # 9.3
    eb = {0: F(2, 5), 1: F(2, 5)}
    mb = {0: F(1), 1: F(7)}
    bias = av(lambda x: (1 - E[x] / eb[x]) * (mb[x] - M1[x]))
    ok(bias == F(-3, 4), "演習9.3 の偏り")
    n1 = sqrt(av(lambda x: (eb[x] - E[x]) ** 2))
    n2 = sqrt(av(lambda x: (mb[x] - M1[x]) ** 2))
    close(n1 * n2 / 0.4, 0.791, "演習9.3 の上界", 5e-4)
    # 9.6
    lim = F(24, 100) / (F(1, 2) * F(16, 100)) + F(16, 100) / (F(1, 2) * F(4, 100))
    ok(lim == 11, "演習9.6 の限界")
    # 9.1：群の平均の差と phi の差の因数分解
    rng = np.random.default_rng(92)
    for _ in range(50):
        pi = rng.uniform(0.1, 0.9)
        y, m1, m0, s1, s0 = rng.normal(size=5)
        for a in (0, 1):
            naive = a / pi * (y - s1) - (1 - a) / (1 - pi) * (y - s0)
            phi = a / pi * (y - m1) - (1 - a) / (1 - pi) * (y - m0) + m1 - m0 - (s1 - s0)
            close(naive - phi, (a - pi) * ((m1 - s1) / pi + (m0 - s0) / (1 - pi)), "演習9.1 の差")


# ---------- 9. ATT：e=0 の層がある剰余項と、演習の交差当てはめの分解 ----------
def check_att_extra():
    rng = np.random.default_rng(93)
    for _ in range(50):
        px = rng.dirichlet(np.ones(4))
        e = rng.uniform(0.05, 0.9, 4)
        e[0] = 0.0
        eb = rng.uniform(0, 0.9, 4)
        m1, m0, mb = rng.normal(size=(3, 4))
        m1[0] = 1e9  # e=0 の層の mu1 は結果に影響しない
        mA = np.where(e > 0, e * m1, 0.0)
        lhs = (px * (mA - e * mb - (1 - e) * eb / (1 - eb) * (m0 - mb))).sum() - (px * (mA - e * m0)).sum()
        close(lhs, (px * (e - eb) / (1 - eb) * (m0 - mb)).sum(), "ATT の剰余項（e=0 の層）")
        y, a = rng.normal(), rng.integers(2)
        w, wh = e[1] / (1 - e[1]), eb[1] / (1 - eb[1])
        delta = (a - (1 - a) * wh) * (y - mb[1]) - (a - (1 - a) * w) * (y - m0[1])
        close(delta, (a - (1 - a) * wh) * (m0[1] - mb[1]) - (1 - a) * (wh - w) * (y - m0[1]), "演習の Delta の分解")


# ---------- 10. 交差当てはめの TMLE（母集団の式） ----------
def tmle_diff(folds, common):
    """e=0.5, mu1=0.5, mu0=0.2。folds = [(ehat, mu1hat, mu0hat), ...]（同じ大きさ）。
    psi_TMLE - psi_cf の母集団版（推定した関数を固定した平均）を返す"""
    mu = {1: 0.5, 0: 0.2}
    logit = lambda q: np.log(q / (1 - q))

    def upd(f, a, d):
        eh, m1, m0 = f
        h = 1 / eh if a else -1 / (1 - eh)
        return expit(logit(m1 if a else m0) + d * h), h

    def score(f, d):
        tot = 0.0
        for a in (0, 1):
            m, h = upd(f, a, d)
            tot += 0.5 * h * (mu[a] - m)
        return tot

    def solve(fs):
        lo, hi = -1.0, 1.0
        for _ in range(100):
            d = (lo + hi) / 2
            lo, hi = (d, hi) if sum(score(f, d) for f in fs) > 0 else (lo, d)
        return (lo + hi) / 2

    tot = 0.0
    ds = [solve(folds)] * len(folds) if common else [solve([f]) for f in folds]
    for f, d in zip(folds, ds):
        eh = f[0]
        dm1 = upd(f, 1, d)[0] - f[1]
        dm0 = upd(f, 0, d)[0] - f[2]
        tot += ((1 - 0.5 / eh) * dm1 - (1 - 0.5 / (1 - eh)) * dm0) / len(folds)
    return tot, ds


def check_cv_tmle():
    for n in (1e8, 1e12, 1e16, 1e20):
        d = 0.2 * n ** -0.125
        folds = [(0.5 + d, 0.5, 0.2), (0.5, 0.5 + d, 0.2)]
        diff, ds = tmle_diff(folds, True)
        lead = -0.18 / 1.64 * d ** 2
        r = diff / lead
        print(f"  common delta n={n:g}: sqrt(n)*diff={sqrt(n) * diff:.3f} delta/d={ds[0] / d:.4f} ratio={r:.3f}")
        if n >= 1e20:
            close(r, 1, "共通の delta の主な項", 0.02)
            close(ds[0] / d, -1 / 1.64, "delta/d", 0.01)
        diff_k, _ = tmle_diff(folds, False)
        ok(abs(sqrt(n) * diff_k) < 1e-6, "折りごとの delta：この反例では差が0")
    close(0.18 / 1.64 * 0.04, 0.0044, "0.0044", 1e-4)
    # 同じ折りに両方の誤差がある場合（積は n^{-0.55}）。誤差の形は折りで違う
    prev = {False: None}
    vals = []
    for n in (1e8, 1e12, 1e16, 1e20):
        a, b = 0.2 * n ** -0.35, 0.2 * n ** -0.2
        folds = [(0.5 + a, 0.5 + b, 0.2), (0.5 - b, 0.5, 0.2 + a)]
        vals.append(abs(sqrt(n) * tmle_diff(folds, False)[0]))
    print("  per-fold delta:", [f"{v:.4f}" for v in vals])
    ok(all(vals[i + 1] < vals[i] for i in range(len(vals) - 1)) and vals[-1] < 0.3 * vals[0],
       "折りごとの delta：差の sqrt(n) 倍が減る")


# ---------- 11. 数値実験の表と本文を json と照合 ----------
def check_sim_text():
    root = Path(__file__).resolve().parent
    res = json.loads((root / "sim_ch09_result.json").read_text(encoding="utf-8"))
    tex = (root.parent / "parts" / "ch09.tex").read_text(encoding="utf-8")
    keys = ("ipw_true", "ipw_est", "both", "e_only", "mu_only", "none")
    heads = (r"IPW（真の$e$）", r"IPW（推定した$e$）", "AIPW：両方正しい", r"AIPW：$e$だけ正しい",
             r"AIPW：$\mu$だけ正しい", "AIPW：両方誤り")

    def f3(v):
        s = f"{v:.3f}"
        return "0.000" if s == "-0.000" else s

    for k, h in zip(keys, heads):
        line = next(x for x in tex.splitlines() if x.startswith(h + " &"))
        cells = [c.strip(" $") for c in line.rstrip("\\ ").split("&")]
        r = res["c2_02"][k]
        ok(cells[1] == f3(r["bias"]) and cells[2] == f3(r["sd"]), f"表の {k}: {cells[1:3]}")
        if "coverage" in r:
            ok(cells[4].startswith(f3(r["coverage"])), f"表の {k} の被覆率")
    par = next(x for x in tex.splitlines() if x.startswith(r"$X_2^2$の係数を$-0.5$に変えた実験"))
    for k in ("both", "e_only", "mu_only"):
        r = res["c2_05"][k]
        seq = "、".join(f"${f3(r[q])}$" for q in ("bias", "sd", "coverage"))
        ok(seq in par, f"c2=-0.5 の {k}: {seq}")
    r = res["c2_05"]["none"]
    ok("、".join(f"${f3(r[q])}$" for q in ("bias", "sd", "coverage")) in par, "c2=-0.5 の none")
    for k in ("ipw_true", "ipw_est"):
        ok(f"${f3(res['c2_05'][k]['sd'])}$" in par, f"c2=-0.5 の {k} の sd")


if __name__ == "__main__":
    check_finite()
    check_two_strata()
    check_tmle()
    check_cross_counter()
    check_density()
    check_table()
    check_added()
    check_exercises()
    check_att_extra()
    check_cv_tmle()
    check_sim_text()
    print(f"check_ch09: {N_CHECK} assertions OK")
