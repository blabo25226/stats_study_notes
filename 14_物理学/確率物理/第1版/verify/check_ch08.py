"""第8章の本文と解答の数値・恒等式の検算。不一致なら非0で終わる。

sim_ch08.py と fig_ch08.py は、ここの fp_reference などを読み込んで使う。
"""
import sys
from math import exp, log, sqrt, pi, tanh, cosh, sinh

import numpy as np
from scipy import sparse
from scipy.integrate import solve_ivp, quad
from scipy.optimize import brentq, minimize_scalar
from scipy.sparse.linalg import spsolve, expm_multiply

K0 = 1 / (sqrt(2) * pi)          # 四次の二重井戸のクラマースの前因子（gamma=1）


def kramers(D):
    return K0 * exp(-1 / (4 * D))


# ---------- フォッカープランク作用素（格子の上の可逆な跳びで近似） ----------
def fp_matrices(D, N=1200, L=2.6):
    x = np.linspace(-L, L, N)
    h = x[1] - x[0]
    U = x ** 4 / 4 - x ** 2 / 2
    up = D / h ** 2 * np.exp(-(U[1:] - U[:-1]) / (2 * D))
    dn = D / h ** 2 * np.exp(-(U[:-1] - U[1:]) / (2 * D))

    def gen(u, d):
        diag = np.zeros(N)
        diag[:-1] -= u
        diag[1:] -= d
        return sparse.diags([d, diag, u], [-1, 0, 1], format="csc")

    Q = gen(up, dn)
    dQ = gen(up * h / (2 * D), -dn * h / (2 * D))   # 力 F についての微分
    w = np.exp(-(U - U.min()) / D)
    return x, Q, dQ, w / w.sum()


def fp_reference(D, Om, T=None, N=1200):
    x, Q, dQ, p0 = fp_matrices(D, N)
    I = sparse.identity(N, format="csc")
    p1 = spsolve((-1j * Om * I - Q.T).tocsc(), dQ.T @ p0)
    Rm = (-Q - 1j * Om * I).tocsc()
    out = {}
    for key, f in (("x", x), ("s", np.sign(x))):
        g = f - p0 @ f
        r1 = spsolve(Rm, g.astype(complex))
        chi = f @ p1
        S = 2 * ((p0 * f) @ r1).real
        out["chi_" + key] = abs(chi)
        out["chic_" + key] = chi
        out["S_" + key] = S
        if T is not None:
            r2 = spsolve(Rm, r1)
            out[f"S_{key}_T"] = S - 2 * ((p0 * f) @ r2).real / T
    return out


# ---------- 2状態模型：周期解と背景を常微分方程式から ----------
def two_state_periodic(k, eps, Om, n=4000):
    """s' = 2k sinh(eps cos) - 2k cosh(eps cos) s の周期解を1周期の格子で返す。"""
    P = 2 * pi / Om
    t = np.arange(n + 1) * P / n

    def rhs(tt, y):
        u = eps * np.cos(Om * tt)
        return 2 * k * (np.sinh(u) - np.cosh(u) * y)

    # 1周期の写像は一次式 y -> m y + c なので、不動点を直接解く
    a = solve_ivp(rhs, (0, P), [0.0], rtol=1e-11, atol=1e-13).y[0, -1]
    b = solve_ivp(rhs, (0, P), [1.0], rtol=1e-11, atol=1e-13).y[0, -1]
    y0 = a / (1 - (b - a))
    s = solve_ivp(rhs, (0, P), [y0], t_eval=t, rtol=1e-11, atol=1e-13).y[0]
    return t[:-1], s[:-1]


def two_state_reference(D, Om, A0, T=None, n=1000):
    k, eps = kramers(D), A0 / D
    t, s = two_state_periodic(k, eps, Om, n)
    A = 2 * abs(np.mean(s * np.exp(1j * Om * t)))
    a = 2 * k * np.cosh(eps * np.cos(Om * t))
    P = 2 * pi / Om
    dt = P / n
    tmax = 30 / (2 * k)
    if T is not None:
        tmax = min(tmax, T)
    m = int(tmax / dt) + 1
    a3 = np.tile(a, m // n + 2)
    cum = np.concatenate([[0], np.cumsum((a3[1:] + a3[:-1]) / 2) * dt])
    var = 1 - s ** 2
    idx = np.arange(n)[:, None]
    tau = np.arange(m) * dt
    acc = np.zeros(m)
    for i0 in range(0, n, 100):
        ii = idx[i0:i0 + 100]
        acc += (var[ii] * np.exp(-(cum[ii + np.arange(m)] - cum[ii]))).sum(axis=0)
    C = acc / n
    g = C * np.cos(Om * tau)
    S = 2 * np.trapz(g, tau)
    res = {"A": A, "S": S}
    if T is not None:
        res["S_T"] = 2 * np.trapz(g * (1 - tau / T), tau)
    return res


# ---------- 変動係数の模型と遺伝の模型（本文の式） ----------
def cv(D, b=1.0, r0tau=10.0, eta=0.5):
    w = exp(b / D) / r0tau
    return sqrt(w * w + eta * D) / (w + 1)


def gene_logp(x, s2, al):
    u = x * (1 - x)
    return -2 * (1 - al) * np.log(u) - 1 / (s2 * u)


def n_peaks(lp):
    return int(np.sum((lp[1:-1] > lp[:-2]) & (lp[1:-1] > lp[2:])))


def check(name, cond, detail=""):
    print(("ok  " if cond else "NG  ") + name + ("  " + detail if detail else ""))
    if not cond:
        check.fail += 1


check.fail = 0


def main():
    # 1. 周期解の誤差の上界（定理の (c)）
    for eps in (0.1, 0.5, 1.0):
        for k, Om in ((0.03, 0.1), (0.2, 0.1), (0.5, 2.0)):
            t, s = two_state_periodic(k, eps, Om, 800)
            lam = 2 * k
            s1 = (eps * lam / (lam - 1j * Om) * np.exp(-1j * Om * t)).real
            err = np.max(np.abs(s - s1))
            bound = (cosh(eps) - 1) * tanh(eps) + sinh(eps) - eps
            check(f"periodic bound eps={eps} k={k}", err <= bound + 1e-9 and np.max(np.abs(s)) <= tanh(eps) + 1e-9,
                  f"err={err:.2e} bound={bound:.2e}")

    # 2. 相関の分解を、2x2 の遷移行列を掛け合わせる別の方法で確かめる
    k, eps, Om = 0.07, 0.8, 0.3
    t, s = two_state_periodic(k, eps, Om, 4000)
    P = 2 * pi / Om
    dt = P / 4000
    i0, lag = 700, 2500
    M = np.eye(2)          # 確率の列ベクトル (右, 左)
    cum = 0.0
    for i in range(i0, i0 + lag):
        tm = (i + 0.5) * dt
        u = eps * np.cos(Om * tm)
        lr, rl = k * exp(u), k * exp(-u)     # 左→右、右→左
        tot = lr + rl
        e = exp(-tot * dt)
        pr = lr / tot
        step = np.array([[pr + (1 - pr) * e, pr * (1 - e)], [(1 - pr) * (1 - e), (1 - pr) + pr * e]])
        M = step @ M
        cum += tot * dt
    p = np.array([(1 + s[i0]) / 2, (1 - s[i0]) / 2])
    sig = np.array([1.0, -1.0])
    direct = sig @ M @ (p * sig)
    j = (i0 + lag) % 4000
    formula = s[j] * s[i0] + (1 - s[i0] ** 2) * exp(-cum)
    check("correlation decomposition", abs(direct - formula) < 1e-5, f"{direct:.6f} {formula:.6f}")

    # 3. 線と背景の和は分散（tau=0）
    A = 2 * abs(np.mean(s * np.exp(1j * Om * t)))
    check("variance split", abs(np.mean(s ** 2) - A ** 2 / 2) < 2e-3, f"{np.mean(s**2):.5f} {A*A/2:.5f}")

    # 4. 信号対雑音比の1次の式 eps^2 k/4 と、有限の eps の値
    for D, Om in ((0.125, 0.1), (0.125, 0.5), (0.2, 0.1)):
        A0 = 0.01
        r = two_state_reference(D, Om, A0, n=1000)
        R = r["A"] ** 2 / (4 * r["S"] / 1.0)
        R1 = (A0 / D) ** 2 * kramers(D) / 4
        check(f"SNR = eps^2 k/4 (D={D}, Om={Om})", abs(R / R1 - 1) < 2e-3, f"{R:.4e} {R1:.4e}")

    # 5. 応答の振幅の極大 q^2 e^{2v}(v-1)=1
    for Om in (0.001, 0.01, 0.1, 0.5, 2.0):
        q = Om / (2 * K0)
        vs = brentq(lambda v: q * q * exp(2 * v) * (v - 1) - 1, 1 + 1e-14, 60)
        g = lambda v: -v / sqrt(1 + q * q * exp(2 * v))
        m = minimize_scalar(g, bounds=(1e-3, 40), method="bounded", options={"xatol": 1e-9})
        check(f"response max Om={Om}", abs(m.x - vs) < 1e-5, f"v*={vs:.3f} D*={1/(4*vs):.4f}")
    v_match = 1 + 4 / pi ** 2
    q = (pi / 2) * exp(-v_match)
    check("matching condition Om = pi k is the max only at v=1+4/pi^2",
          abs(q * q * exp(2 * v_match) * (v_match - 1) - 1) < 1e-12, f"v={v_match:.4f}")
    m = minimize_scalar(lambda v: -v * v * exp(-v), bounds=(0.1, 20), method="bounded", options={"xatol": 1e-9})
    check("SNR max at beta dU = 2", abs(m.x - 2) < 1e-6)

    # 6. 前因子の力依存 d log k / dF = (1/D)(1 - 3D/4)   (d=1, dU=1/4)
    def logk(F, D):
        roots = np.roots([1, 0, -1, -F])          # U'(x) = F
        xl, x0, xr = sorted(roots.real)
        U = lambda x: x ** 4 / 4 - x ** 2 / 2 - F * x
        d2 = lambda x: 3 * x * x - 1
        return 0.5 * log(d2(xl) * abs(d2(x0))) - log(2 * pi) - (U(x0) - U(xl)) / D

    for D in (0.0625, 0.125):
        num = (logk(1e-5, D) - logk(-1e-5, D)) / 2e-5
        v = 1 / (4 * D)
        th = (1 / D) * (1 - 3 / (16 * v))
        check(f"prefactor correction D={D}", abs(num / th - 1) < 1e-6, f"{num:.4f} {th:.4f}")

    # 7. 揺動散逸定理：線形応答と背景は別々に計算して合う
    for D in (0.08, 0.125, 0.4):
        r = fp_reference(D, 0.1)
        for key in ("x", "s"):
            if key == "x":
                lhs = r["S_x"]
                rhs = 2 * D * r["chic_x"].imag / 0.1
                check(f"FDT double well D={D}", abs(lhs / rhs - 1) < 2e-3, f"{lhs:.4f} {rhs:.4f}")
        r2 = fp_reference(D, 0.1, N=2400)
        check(f"grid convergence D={D}", abs(r["chi_x"] / r2["chi_x"] - 1) < 2e-3 and abs(r["S_s"] / r2["S_s"] - 1) < 5e-3)

    # 8. 二重井戸の厳密な線形応答での信号対雑音比（A0=1 として）
    Ds = np.geomspace(0.02, 0.6, 140)
    Rx, Rs = [], []
    for D in Ds:
        r = fp_reference(D, 0.1, N=800)
        Rx.append(r["chi_x"] ** 2 / (4 * r["S_x"]))
        Rs.append(r["chi_s"] ** 2 / (4 * r["S_s"]))
    Rx, Rs = np.array(Rx), np.array(Rs)
    locmax = lambda R: [float(Ds[i]) for i in range(1, len(R) - 1) if R[i] > R[i - 1] and R[i] > R[i + 1]]
    locmin = lambda R: [float(Ds[i]) for i in range(1, len(R) - 1) if R[i] < R[i - 1] and R[i] < R[i + 1]]
    print("    sign: max", locmax(Rs), "min", locmin(Rs))
    print("    x   : max", locmax(Rx), "min", locmin(Rx), "R(0.02)/Rin", Rx[0] / (1 / (8 * 0.02)))
    check("x has min then max", len(locmax(Rx)) == 1 and len(locmin(Rx)) == 1)
    small = [fp_reference(D, 0.1, N=1600) for D in (0.02, 0.01, 0.005)]
    rr = [(r["chi_x"] ** 2 / (4 * r["S_x"])) * 8 * D for r, D in zip(small, (0.02, 0.01, 0.005))]
    print("    R_x/R_in at D=0.02,0.01,0.005:", [round(float(v), 3) for v in rr])
    check("x small noise -> input SNR A0^2/(8D)", abs(rr[-1] - 1) < 0.02 and rr[0] < rr[1] < rr[2])
    check("output <= input (x)", np.all(Rx <= 1 / (8 * Ds) * 1.0001))
    check("sign has one max", len(locmax(Rs)) == 1)
    check("sign <= input", np.all(Rs <= 1 / (8 * Ds)))
    ratio2 = [2 * kramers(D) / D for D in Ds]
    check("two-state out/in = 2k/D < 1", max(ratio2) < 1, f"max={max(ratio2):.3f}")
    check("2k d^2/D = 1.80 v e^-v", abs(2 * kramers(0.125) / 0.125 / (2 * exp(-2)) - 8 * K0) < 1e-12,
          f"coef={8*K0:.3f}")

    # 9. 表の値
    for D in (0.08, 0.10, 0.125, 0.18, 0.25, 0.40):
        r = fp_reference(D, 0.1)
        k = kramers(D)
        lam = 2 * k
        A2 = 0.02 / D * lam / sqrt(lam ** 2 + 0.01)
        R2 = (0.02 / D) ** 2 * k / 4
        Rfp = (0.02 * r["chi_s"]) ** 2 / (4 * r["S_s"])
        print(f"    D={D} v={1/(4*D):.3f} k={k:.4f} A2={A2:.4f} Afp_s={0.02*r['chi_s']:.4f} "
              f"Afp_x={0.02*r['chi_x']:.4f} R2={R2:.3e} Rfp_s={Rfp:.3e}")

    # 10. 例題（光の二重井戸、beta dU = 4）
    kT, gam, d = 1.380649e-23 * 300, 9.42e-9, 200e-9
    Dp = kT / gam
    pref = 4 * sqrt(2) * 4 * kT / (2 * pi * gam * d * d)
    k = pref * exp(-4)
    lam = 2 * k
    Om = 2 * pi * 0.1
    F0 = 0.2 * kT / d
    A = d * 0.2 * lam / sqrt(lam ** 2 + Om ** 2)
    R = 0.2 ** 2 * lam / 8
    print(f"    D={Dp:.3e} pref={pref:.2f} k={k:.4f} lam={lam:.4f} F0={F0:.3e} A={A*1e9:.2f}nm R={R:.5f} "
          f"intra={F0*d*d/(32*kT)*1e9:.3f}nm R*1000={R*1000:.2f} Rin={F0**2/(8*gam*kT):.4f}")
    check("example k", abs(k - 0.726) < 0.003)
    check("example amplitude", abs(A * 1e9 - 36.7) < 0.2)
    check("example SNR", abs(R - 0.00726) < 0.0001)

    # 11. 変動係数の模型：式と乱数（逆ガウス分布の引き抜きと指数分布）
    rng = np.random.default_rng(808)
    for D in (0.25, 0.6, 2.0):
        mw, c = exp(1 / D) / 10, 0.25      # tau=1, eta=2c=0.5
        T = rng.exponential(mw, 400000) + rng.wald(1.0, 1 / (2 * c * D), 400000)
        est = T.std() / T.mean()
        check(f"CV formula D={D}", abs(est / cv(D) - 1) < 0.01, f"{est:.4f} {cv(D):.4f}")
    # 逆ガウス分布そのものを、ずれつきブラウン運動の初到達から（刻みの偏りは小さくなる向き）
    errs = []
    for h in (4e-3, 1e-3):
        n = 20000
        ph, alive, hit = np.zeros(n), np.ones(n, bool), np.zeros(n)
        t = 0.0
        while alive.any():
            z = rng.standard_normal(n)
            new = ph + h + sqrt(2 * 0.15 * h) * z
            # 区間内の通過をブラウン橋の確率で拾う
            pc = np.exp(-np.maximum(1 - ph, 0) * np.maximum(1 - new, 0) / (0.15 * h))
            cr = alive & ((new >= 1) | (rng.random(n) < pc))
            hit[cr] = t + h / 2
            alive &= ~cr
            ph, t = new, t + h
        errs.append((hit.mean(), hit.var()))
    print("    first passage mean, var:", errs, "theory 1, 0.3")
    check("first passage mean/var", abs(errs[-1][0] - 1) < 0.02 and abs(errs[-1][1] - 0.3) < 0.03)
    Dg = np.geomspace(0.05, 20, 2000)
    cvs = np.array([cv(D) for D in Dg])
    i = int(np.argmin(cvs))
    check("CV single min below 1", cvs[i] < 1 and sum((np.diff(np.sign(np.diff(cvs))) > 0)) == 1,
          f"D*={Dg[i]:.3f} CV={cvs[i]:.3f}")
    c0 = [cv(D, eta=0) for D in Dg]
    check("eta=0 monotone", all(np.diff(c0) <= 1e-12))
    for D in (0.25, 0.5, 1, 2, 4):
        print(f"    D={D} w={exp(1/D)/10:.4f} CV={cv(D):.4f}")

    # 12. 遺伝の模型
    xs = np.linspace(1e-4, 1 - 1e-4, 200001)
    for al in (0.0, 0.5, 1.0):
        for s2 in (0.5, 1.9, 2.1, 3.9, 4.1, 30.0):
            want = 2 if (al < 1 and s2 > 2 / (1 - al)) else 1
            got = n_peaks(gene_logp(xs, s2, al))
            check(f"gene peaks alpha={al} s2={s2}", got == want, f"{got}")
    for s2 in (3.0, 6.0):
        u = 1 / (2 * s2)
        xm = (1 - sqrt(1 - 4 * u)) / 2
        got = xs[np.argmax(gene_logp(xs[:100000], s2, 0.0))]
        check(f"gene mode position s2={s2}", abs(got - xm) < 1e-4, f"{xm:.4f}")
    # 流れが 0（別の方法：b_alpha p = (a p)'/2 を差分で）
    for al in (0.0, 0.3, 1.0):
        s2, x = 3.0, np.array([0.2, 0.5, 0.83])
        a = lambda z: s2 * z ** 2 * (1 - z) ** 2
        ap = lambda z: a(z) * np.exp(gene_logp(z, s2, al))
        h = 1e-6
        J = (0.5 - x + al * (a(x + h) - a(x - h)) / (4 * h)) * np.exp(gene_logp(x, s2, al)) - (ap(x + h) - ap(x - h)) / (4 * h)
        check(f"zero flux alpha={al}", np.max(np.abs(J)) < 1e-5)
    # ロジット座標 y
    ys = np.linspace(-12, 12, 200001)
    xx = 1 / (1 + np.exp(-ys))
    for al, s2, want in ((0.0, 3.9, 1), (0.0, 4.5, 2), (0.5, 100.0, 1), (0.25, 7.9, 1), (0.25, 8.5, 2)):
        lp = gene_logp(xx, s2, al) + np.log(xx * (1 - xx))
        check(f"logit peaks alpha={al} s2={s2}", n_peaks(lp) == want)

    # 13. 演習
    lam, Om, eps = 2 * 0.5, 1.0, 0.1
    check("ex A1", abs(eps * lam / sqrt(lam ** 2 + Om ** 2) - 0.0707106781) < 1e-9)
    print(f"    A3 (w,g)=(9,0.25):{sqrt(81.25)/10:.4f} (1,0.5):{sqrt(1.5)/2:.4f} (0.2,2):{sqrt(2.04)/1.2:.4f}")
    check("ex A2", abs((1 - sqrt(1 - 2 / 3)) / 2 - 0.2113) < 1e-4)
    # B2: 非対称な2状態
    k1, k2, eps, Om = 0.3, 0.05, 0.02, 0.2
    def rhs(t, y):
        u = eps * np.cos(Om * t)
        a, b = k1 * np.exp(u), k2 * np.exp(-u)
        return (a - b) - (a + b) * y
    P = 2 * pi / Om
    sol = solve_ivp(rhs, (0, 20 * P), [(k1 - k2) / (k1 + k2)], t_eval=np.linspace(19 * P, 20 * P, 2001),
                    rtol=1e-11, atol=1e-13)
    y = sol.y[0][:-1]
    t = sol.t[:-1]
    A = 2 * abs(np.mean(y * np.exp(1j * Om * t)))
    lam = k1 + k2
    Ath = eps * 4 * k1 * k2 / lam / sqrt(lam ** 2 + Om ** 2)
    S = 4 * k1 * k2 / lam ** 2 * 2 * lam / (lam ** 2 + Om ** 2)
    check("ex B2 amplitude", abs(A / Ath - 1) < 1e-3, f"{A:.6f} {Ath:.6f}")
    check("ex B2 SNR", abs(Ath ** 2 / (4 * S) - eps ** 2 * k1 * k2 / (2 * lam)) < 1e-15)
    # B3: 雑音のあるロジスティック模型の極大
    r, s2 = 1.0, 0.4
    xs2 = np.linspace(1e-3, 8, 400001)
    for al, mode in ((0.0, r - s2), (0.5, r - s2 / 2)):
        lp = (2 * r / s2 - 2 * (1 - al)) * np.log(xs2) - 2 * xs2 / s2
        check(f"ex B3 mode alpha={al}", abs(xs2[np.argmax(lp)] - mode) < 1e-4)
    # B4: 応答の極大と信号対雑音比の極大が同じ温度になる駆動
    q = exp(-2)
    check("ex B4", abs(q * q * exp(4) * (2 - 1) - 1) < 1e-12 and abs(2 * K0 * q - 2 * kramers(0.125)) < 1e-12,
          f"Om={2*K0*q:.4f}")
    # C1: 方形波の駆動
    for k, eps, H in ((0.1, 1.5, 10.0), (0.3, 0.05, 4.0)):
        lp = 2 * k * cosh(eps)
        sinf = tanh(eps)
        tt = np.linspace(0, H, 200001)
        s = sinf * (1 - (1 + tanh(lp * H / 2)) * np.exp(-lp * tt))
        check("ex C1 antiperiodic", abs(s[-1] + s[0]) < 1e-9)
        Om = pi / H
        X1 = abs(2 / H * np.trapz(s * np.exp(1j * Om * tt), tt))
        th = 4 / pi * tanh(eps) * lp / sqrt(lp ** 2 + Om ** 2)
        # 数値積分で周期解を作り直す
        y = 0.0
        for _ in range(60):
            y = sinf + (y - sinf) * exp(-lp * H)
            y = -sinf + (y + sinf) * exp(-lp * H)
        check("ex C1 amplitude", abs(X1 / th - 1) < 1e-6 and abs(y - s[0]) < 1e-9, f"{X1:.5f} {th:.5f}")

    # 14. 共通の環境の揺れ：Y = logit X のドリフト h_alpha と、同じ W を受ける2集団の差
    xg = np.linspace(0.02, 0.98, 97)
    ug, yg = xg * (1 - xg), np.log(xg / (1 - xg))
    for al in (0.5, 0.8, 1.0):
        s2 = 6.0
        ito = (0.5 - xg + al * s2 * ug * (1 - 2 * xg)) / ug + 0.5 * s2 * (2 * xg - 1)
        h = -np.sinh(yg) - (al - 0.5) * s2 * np.tanh(yg / 2)
        check(f"logit drift alpha={al}", np.max(np.abs(ito - h)) < 1e-9)
        rng = np.random.default_rng(14)
        y, dt = np.array([-2.0, 2.0]), 1e-3
        for _ in range(5000):
            y = y + (-np.sinh(y) - (al - 0.5) * s2 * np.tanh(y / 2)) * dt + sqrt(s2 * dt) * rng.standard_normal()
        check(f"common noise contraction alpha={al}", abs(y[1] - y[0]) <= 4 * exp(-5) * 1.01)
    # 15. 演習 B5（停留点の挟み込み）と C3（前因子の補正を入れた極大）
    def num(D):
        w = exp(1 / D) / 10
        return 2 * (-w / D ** 2) * (w - 0.5 * D) + 0.5 * (w + 1)
    check("ex B5 signs", num(0.5) < 0 < num(0.6), f"{num(0.5):.3f} {num(0.6):.3f}")
    c = 3 / 16
    m = minimize_scalar(lambda v: -(v - c) ** 2 * exp(-v), bounds=(c, 30), method="bounded", options={"xatol": 1e-9})
    check("ex C3 SNR max", abs(m.x - 35 / 16) < 1e-6)
    q = 0.1 / (2 * K0)
    vs = brentq(lambda v: q * q * exp(2 * v) * (v - 1 - c) - 1, 1 + c + 1e-12, 40)
    m = minimize_scalar(lambda v: -(v - c) / sqrt(1 + q * q * exp(2 * v)), bounds=(c, 30), method="bounded",
                        options={"xatol": 1e-9})
    v0 = brentq(lambda v: q * q * exp(2 * v) * (v - 1) - 1, 1 + 1e-12, 40)
    check("ex C3 response max", abs(m.x - vs) < 1e-5 and vs > v0, f"v*={vs:.3f} v0={v0:.3f}")

    print("failures:", check.fail)
    return check.fail


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
