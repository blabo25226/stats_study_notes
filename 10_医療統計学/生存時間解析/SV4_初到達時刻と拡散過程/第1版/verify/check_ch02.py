"""SV4 第2章「ブラウン運動の初到達時刻と逆ガウス分布」の検算スクリプト。

次を assert で調べる。不一致があれば非0で終了する。
- ラプラス変換、総質量、モーメント、符号の対応、縮尺不変性（数値積分）
- ハザードの山・恒等式・漸近値、反例と仮定の境界の数値
- 冒頭の表、2つの図の凡例と座標（図2は ch02.tex から読み取る）、例・例題・演習の掲載値
- 後退方程式の残差と閉じた式
- 数値実験の表と判定値（sim_ch02_results.json と照合。乱数の実験は sim_ch02.py）
- 格子時刻だけを見る方法の、乱数を使わない遷移密度の反復積分と傾き
定理の証明そのものは検査しない。
"""
import json
import math
import pathlib
import re
import numpy as np
from scipy import integrate, optimize
from scipy.stats import norm

# ---- 基本関数（符号の約束: X_t = x0 - mu*t + sigma*W_t, mu>0 が壁 0 へ向かう向き）----

def ig_pdf(t, x0, mu, sigma=1.0):
    """不足密度（mu<0 のとき総質量 < 1）または逆ガウス密度（mu>0）。"""
    t = np.asarray(t, dtype=np.float64)
    return (x0 / (sigma * np.sqrt(2.0 * np.pi * t**3))) * np.exp(
        -((x0 - mu * t) ** 2) / (2.0 * sigma**2 * t)
    )


def ig_cdf(t, x0, mu, sigma=1.0):
    """F_mu(t) = P(T <= t)（任意の mu in R）。"""
    t = np.asarray(t, dtype=np.float64)
    s = sigma * np.sqrt(t)
    z1 = (mu * t - x0) / s
    z2 = (-x0 - mu * t) / s
    term2 = np.exp(2.0 * mu * x0 / (sigma**2) + norm.logcdf(z2))
    return norm.cdf(z1) + term2


def ig_surv(t, x0, mu, sigma=1.0):
    """S_mu(t) = P(T > t) = Phi((x0-mu*t)/(sigma*sqrt(t))) - exp(2*mu*x0/sigma^2)*Phi((-x0-mu*t)/(sigma*sqrt(t)))。"""
    t = np.asarray(t, dtype=np.float64)
    s = sigma * np.sqrt(t)
    z1 = (x0 - mu * t) / s
    z2 = (-x0 - mu * t) / s
    term2 = np.exp(2.0 * mu * x0 / (sigma**2) + norm.logcdf(z2))
    return norm.cdf(z1) - term2


def ig_hazard(t, x0, mu, sigma=1.0):
    """log空間で計算して t が大きいときのアンダーフローを避ける。"""
    t = np.asarray(t, dtype=np.float64)
    s = sigma * np.sqrt(t)
    z1 = (x0 - mu * t) / s
    z2 = (-x0 - mu * t) / s
    log_f = (
        math.log(x0) - math.log(sigma) - 0.5 * math.log(2.0 * math.pi)
        - 1.5 * np.log(t) - ((x0 - mu * t) ** 2) / (2.0 * sigma**2 * t)
    )
    if np.ndim(t) == 0 and z1 < -5.0:
        log_t1 = norm.logcdf(z1)
        log_t2 = 2.0 * mu * x0 / (sigma**2) + norm.logcdf(z2)
        # S = exp(log_t1) - exp(log_t2) = exp(log_t1) * (1 - exp(log_t2 - log_t1))
        diff = float(log_t2 - log_t1)
        if diff < 0.0:
            log_s = float(log_t1) + math.log(-math.expm1(diff))
            return float(math.exp(log_f - log_s))
    return ig_pdf(t, x0, mu, sigma) / ig_surv(t, x0, mu, sigma)


def eta_func(t, x0, mu, sigma=1.0):
    return 1.5 / t - (x0**2) / (2.0 * sigma**2 * t**2) + (mu**2) / (2.0 * sigma**2)


def laplace_theoretical(s, x0, mu, sigma=1.0):
    a = (-mu + np.sqrt(mu**2 + 2.0 * s * sigma**2)) / (sigma**2)
    return np.exp(-a * x0)


def rmst_quad(tau, x0, mu, sigma=1.0):
    val, err = integrate.quad(lambda s: float(ig_surv(s, x0, mu, sigma)), 0.0, tau, epsabs=1e-11, epsrel=1e-11)
    assert err < 1e-8
    return val


def rmst_mu0_closed(tau, x0, sigma=1.0):
    """mu=0 のときの v(tau, x) = E_x[T wedge tau] の閉じた形。"""
    u = x0 / (sigma * np.sqrt(tau))
    return (
        tau * (2.0 * norm.cdf(u) - 1.0)
        + (2.0 * x0 * np.sqrt(tau) / sigma) * norm.pdf(u)
        - (2.0 * x0**2 / sigma**2) * norm.cdf(-u)
    )


def main():
    print("=== 1. ラプラス変換と総質量・モーメント ===")
    for mu in [-0.7, -0.5, 0.0, 0.5, 1.2]:
        x0, sigma = 1.5, 0.8
        # 総質量
        mass, _ = integrate.quad(lambda t: float(ig_pdf(t, x0, mu, sigma)), 0.0, np.inf, limit=200)
        expected_mass = 1.0 if mu >= 0 else math.exp(-2.0 * abs(mu) * x0 / sigma**2)
        assert abs(mass - expected_mass) < 1e-7, f"mass mismatch mu={mu}: {mass} vs {expected_mass}"
        # ラプラス変換
        for s in [0.1, 0.5, 2.0]:
            num, _ = integrate.quad(lambda t: math.exp(-s * t) * float(ig_pdf(t, x0, mu, sigma)), 0.0, np.inf, limit=200)
            th = float(laplace_theoretical(s, x0, mu, sigma))
            assert abs(num - th) < 1e-7, f"laplace mismatch mu={mu} s={s}: {num} vs {th}"
        # 1 - F = S
        for t in [0.3, 1.0, 4.0]:
            assert abs((1.0 - ig_cdf(t, x0, mu, sigma)) - ig_surv(t, x0, mu, sigma)) < 1e-12
            # d/dt S = -f
            h = 1e-6
            ds = (ig_surv(t + h, x0, mu, sigma) - ig_surv(t - h, x0, mu, sigma)) / (2 * h)
            assert abs(ds + ig_pdf(t, x0, mu, sigma)) < 1e-7
    # モーメントと3次中心モーメント（歪度）
    x0, mu, sigma = 2.0, 0.8, 1.2
    m = x0 / mu
    kappa = x0**2 / sigma**2
    e1, _ = integrate.quad(lambda t: t * float(ig_pdf(t, x0, mu, sigma)), 0.0, np.inf, limit=200)
    e2, _ = integrate.quad(lambda t: (t - m)**2 * float(ig_pdf(t, x0, mu, sigma)), 0.0, np.inf, limit=200)
    e3, _ = integrate.quad(lambda t: (t - m)**3 * float(ig_pdf(t, x0, mu, sigma)), 0.0, np.inf, limit=200)
    assert abs(e1 - m) < 1e-7
    assert abs(e2 - (x0 * sigma**2 / mu**3)) < 1e-7
    assert abs(e2 - (m**3 / kappa)) < 1e-12
    assert abs(e3 - (3.0 * m**5 / kappa**2)) < 1e-6
    skew_num = e3 / (e2**1.5)
    skew_th = 3.0 * math.sqrt(m / kappa)
    assert abs(skew_num - skew_th) < 1e-6
    print("PASS 1: Laplace, total mass, S+F=1, -S'=f, mean, var, skewness verified.")

    print("\n=== 2. 符号対応と縮尺不変性 ===")
    # PR3 定理9.14(c): a=x0/sigma, mu_PR3=mu/sigma
    # PR6 定理3.12(b)(c): x=x0, c=-mu
    # SV1 命題6.4: m=x0/mu, phi=kappa=x0^2/sigma^2
    for x0, mu, sigma, t in [(3.0, 1.0, 2.0, 2.5), (1.0, -0.5, 1.0, 1.5), (2.0, 0.5, 1.0, 4.0)]:
        f_here = ig_pdf(t, x0, mu, sigma)
        s_here = ig_surv(t, x0, mu, sigma)
        # Scale by c=3.7
        c = 3.7
        assert abs(f_here - ig_pdf(t, c * x0, c * mu, c * sigma)) < 1e-12
        assert abs(s_here - ig_surv(t, c * x0, c * mu, c * sigma)) < 1e-12
        # Normalize to sigma=1
        assert abs(f_here - ig_pdf(t, x0 / sigma, mu / sigma, 1.0)) < 1e-12
        # PR6 mapping (c_pr6 = -mu)
        c_pr6 = -mu
        s_pr6 = norm.cdf((x0 + c_pr6 * t) / (sigma * math.sqrt(t))) - math.exp(-2 * c_pr6 * x0 / sigma**2) * norm.cdf((-x0 + c_pr6 * t) / (sigma * math.sqrt(t)))
        assert abs(s_here - s_pr6) < 1e-12
        # SV1 mapping (mu > 0)
        if mu > 0:
            m_sv1, phi_sv1 = x0 / mu, x0**2 / sigma**2
            s_sv1 = norm.cdf(math.sqrt(phi_sv1 / t) * (1 - t / m_sv1)) - math.exp(2 * phi_sv1 / m_sv1) * norm.cdf(-math.sqrt(phi_sv1 / t) * (1 + t / m_sv1))
            assert abs(s_here - s_sv1) < 1e-12
    print("PASS 2: Sign correspondence (PR3/PR5/PR6/SV1) and scale invariance verified.")

    print("\n=== 3. ハザードの形・山・漸近展開 ===")
    for x0, mu, sigma in [(0.5, 1.0, 1.0), (1.0, 1.0, 1.0), (2.0, 1.0, 1.0), (3.0, 1.0, 1.0), (1.0, 0.0, 1.0)]:
        t_star = 2.0 * x0**2 / (3.0 * sigma**2)
        res = optimize.minimize_scalar(lambda t: -float(ig_hazard(t, x0, mu, sigma)),
                                       bounds=(1e-4, t_star * 1.5), method="bounded",
                                       options={"xatol": 1e-11})
        t_max = res.x
        h_max = -res.fun
        assert 0 < t_max < t_star, f"t_max={t_max} not < t_star={t_star}"
        # At t_max, lambda == eta
        assert abs(ig_hazard(t_max, x0, mu, sigma) - eta_func(t_max, x0, mu, sigma)) < 1e-4, (
            f"x0={x0}, mu={mu}: lam={ig_hazard(t_max, x0, mu, sigma)}, eta={eta_func(t_max, x0, mu, sigma)}"
        )
        # Verify lambda(t) = E[eta(T) | T > t]
        t_check = 0.8 * t_star
        num_e, _ = integrate.quad(lambda u: float(eta_func(u, x0, mu, sigma) * ig_pdf(u, x0, mu, sigma)),
                                  t_check, np.inf, limit=200)
        e_eta = num_e / float(ig_surv(t_check, x0, mu, sigma))
        assert abs(e_eta - float(ig_hazard(t_check, x0, mu, sigma))) < 1e-7
        print(f"  x0={x0}, mu={mu}: t*={t_star:.4f}, t_max={t_max:.4f}, lam_max={h_max:.4f}")

    # Asymptotics: mu>0 -> t*(lam - mu^2/(2*sigma^2)) -> 3/2
    val_pos = 5000.0 * (float(ig_hazard(5000.0, 1.0, 1.0, 1.0)) - 0.5)
    assert abs(val_pos - 1.5) < 0.01, f"asymp pos={val_pos}"
    assert float(ig_hazard(5000.0, 1.0, 1.0, 1.0)) > 0.5  # from above
    # Asymptotics: mu=0 -> t*lam -> 1/2
    val_zero = 10000.0 * float(ig_hazard(10000.0, 1.0, 0.0, 1.0))
    assert abs(val_zero - 0.5) < 0.01, f"asymp zero={val_zero}"
    # mu<0 -> lam -> 0
    assert float(ig_hazard(100.0, 1.0, -0.5, 1.0)) < 1e-6
    print(f"PASS 3: Hazard peak < t*, E[eta|T>t]=lam, asymp pos={val_pos:.4f} (~1.5), zero={val_zero:.4f} (~0.5).")

    print("\n=== 4. 冒頭の表（x0=3, mu=1, sigma=1） ===")
    table = {0.5: (0.0065, 0.9996, 0.0065), 1.0: (0.1620, 0.9645, 0.1679), 2.0: (0.3295, 0.6782, 0.4859),
             3.0: (0.2303, 0.3927, 0.5865), 5.0: (0.0718, 0.1156, 0.6206), 10.0: (0.0033, 0.0055, 0.5959)}
    for t, shown in table.items():
        f = float(ig_pdf(t, 3.0, 1.0, 1.0))
        sv = float(ig_surv(t, 3.0, 1.0, 1.0))
        assert (round(f, 4), round(sv, 4), round(f / sv, 4)) == shown, (t, f, sv, f / sv)
    # 例2.5: a(4)=2, E[e^{-4T}]=e^{-6}
    assert abs((-1.0 + math.sqrt(9.0)) - 2.0) < 1e-15
    assert abs(float(laplace_theoretical(4.0, 3.0, 1.0)) - math.exp(-6.0)) < 1e-15
    # 例2.8: (3,1,2) と (1.5,0.5,1)
    assert (3 / 1, 9 / 4, 3**3 / (9 / 4), 3 * 2**2 / 1**3) == (3.0, 2.25, 12.0, 12.0)
    # 定理2.3 から分布に戻る段: e^{-st} f_mu = e^{-a x0} f_nu
    for mu, sv_, t in [(-0.7, 0.4, 0.8), (0.0, 1.0, 2.0), (1.2, 2.5, 0.3)]:
        x0, sig = 1.5, 0.8
        nu = math.sqrt(mu**2 + 2 * sv_ * sig**2)
        assert abs(math.exp(-sv_ * t) * float(ig_pdf(t, x0, mu, sig))
                   - float(laplace_theoretical(sv_, x0, mu, sig)) * float(ig_pdf(t, x0, nu, sig))) < 1e-13
    # 定理2.10 の仮定の境界（mu<0 では lambda != E[eta(T) | t<T<inf]）
    t = 40.0
    assert float(ig_hazard(t, 2.0, -0.5)) < 0.5**2 / 2
    num, _ = integrate.quad(lambda u: float(eta_func(u, 2.0, -0.5) * ig_pdf(u, 2.0, -0.5)), t, np.inf, epsabs=0.0)
    den, _ = integrate.quad(lambda u: float(ig_pdf(u, 2.0, -0.5)), t, np.inf, epsabs=0.0)
    assert num / den >= 0.5**2 / 2
    print("PASS 4: table, examples, Laplace inversion step, boundary of (H2) verified.")

    print("\n=== 5. 壁から離れる場合 (mu<0) の恒等式 ===")
    x0, mu_neg, sigma = 2.0, -0.5, 1.0
    p_hit = math.exp(-2.0 * abs(mu_neg) * x0 / sigma**2)
    for t in [0.5, 2.0, 6.0]:
        assert abs(ig_pdf(t, x0, mu_neg, sigma) - p_hit * ig_pdf(t, x0, abs(mu_neg), sigma)) < 1e-12
    # Likelihood ratio of +mu vs -mu: with n=4, c=20
    # Case A: m=3 events, 1 survivor -> favors +mu; Case B: m=1 event, 3 survivors -> strongly favors -mu
    mu_abs = 0.5
    c_surv = 20.0
    s_pos = float(ig_surv(c_surv, x0, mu_abs, sigma))
    s_neg = float(ig_surv(c_surv, x0, -mu_abs, sigma))
    lr_case_a = math.exp(2 * 3 * mu_abs * x0 / sigma**2) * (s_pos / s_neg)
    lr_case_b = math.exp(2 * 1 * mu_abs * x0 / sigma**2) * ((s_pos / s_neg) ** 3)
    print(f"  p_hit={p_hit:.4f}, cure={1-p_hit:.4f}, S_pos(20)={s_pos:.6f}, S_neg(20)={s_neg:.4f}")
    print(f"  n=4, m=3, n0=1: L(+)/L(-)={lr_case_a:.4f}; n=4, m=1, n0=3: L(+)/L(-)={lr_case_b:.3e}")
    assert round(p_hit, 4) == 0.1353 and round(1 - p_hit, 4) == 0.8647
    assert round(s_pos, 5) == 0.00988 and round(s_neg, 4) == 0.8660
    assert f"{lr_case_a:.2f}" == "4.60" and f"{lr_case_b:.2e}" == "1.10e-05"

    print("\n=== 6. 境界内平均生存時間 v(tau, x) と後退方程式 ===")
    # mu=0 closed form check
    for tau, x0, sigma in [(1.0, 1.0, 1.0), (4.0, 2.0, 1.0), (2.5, 1.5, 0.8)]:
        vq = rmst_quad(tau, x0, 0.0, sigma)
        vc = rmst_mu0_closed(tau, x0, sigma)
        assert abs(vq - vc) < 1e-9, f"RMST mu=0 mismatch: {vq} vs {vc}"
    # mu=0 PDE check (finite differences on closed form)
    tau, x0, sigma = 2.0, 1.5, 1.0
    ht, hx = 1e-5, 1e-4
    dv_dtau = (rmst_mu0_closed(tau + ht, x0, sigma) - rmst_mu0_closed(tau - ht, x0, sigma)) / (2 * ht)
    d2v_dx2 = (rmst_mu0_closed(tau, x0 + hx, sigma) - 2 * rmst_mu0_closed(tau, x0, sigma) + rmst_mu0_closed(tau, x0 - hx, sigma)) / (hx**2)
    res_pde0 = dv_dtau - (0.5 * sigma**2 * d2v_dx2 + 1.0)
    assert abs(res_pde0) < 1e-5, f"mu=0 PDE residual={res_pde0}"
    # mu>0 PDE check
    tau, x0, mu, sigma = 2.0, 1.5, 0.7, 1.0
    ht, hx = 1e-4, 1e-3
    v0 = rmst_quad(tau, x0, mu, sigma)
    dv_dtau = (rmst_quad(tau + ht, x0, mu, sigma) - rmst_quad(tau - ht, x0, mu, sigma)) / (2 * ht)
    dv_dx = (rmst_quad(tau, x0 + hx, mu, sigma) - rmst_quad(tau, x0 - hx, mu, sigma)) / (2 * hx)
    d2v_dx2 = (rmst_quad(tau, x0 + hx, mu, sigma) - 2 * v0 + rmst_quad(tau, x0 - hx, mu, sigma)) / (hx**2)
    res_pde1 = dv_dtau - (-mu * dv_dx + 0.5 * sigma**2 * d2v_dx2 + 1.0)
    assert abs(res_pde1) < 2e-9, f"mu>0 PDE residual={res_pde1}"  # 本文の 1.3e-9
    assert f"{abs(res_pde1):.1e}" == "1.3e-09", res_pde1
    # Boundary checks
    assert rmst_quad(2.0, 1e-4, 0.7, 1.0) < 1e-3
    assert abs(rmst_quad(50.0, 1.5, 0.7, 1.0) - 1.5 / 0.7) < 1e-4
    print(f"PASS 6: RMST closed form (mu=0), PDE residuals ({res_pde0:.2e}, {res_pde1:.2e}), boundary & tau->inf verified.")

    print("\n=== 7. 最尤推定と例題 ===")
    # Worked example: t = [1, 1, 2, 4]
    ts = np.array([1.0, 1.0, 2.0, 4.0])
    tbar = ts.mean()
    D = float(np.sum(1.0 / ts - 1.0 / tbar))
    khat = len(ts) / D
    assert abs(tbar - 2.0) < 1e-12
    assert abs(D - 0.75) < 1e-12
    assert abs(khat - 16.0 / 3.0) < 1e-12
    # Check global rearrangement identity for arbitrary (m, kappa)
    for m_try in [1.1, 2.0, 3.5]:
        lhs = float(np.sum((ts - m_try) ** 2 / (m_try**2 * ts)))
        rhs = D + len(ts) * tbar * (1.0 / m_try - 1.0 / tbar) ** 2
        assert abs(lhs - rhs) < 1e-12
    # Verify numerical MLE matches (tbar, khat)
    def neg_ll(p):
        m_, k_ = p
        if m_ <= 0 or k_ <= 0:
            return 1e18
        return -float(np.sum(np.log(np.sqrt(k_ / (2 * np.pi * ts**3))) - k_ * (ts - m_)**2 / (2 * m_**2 * ts)))
    opt = optimize.minimize(neg_ll, [1.5, 3.0], method="Nelder-Mead", options={"xatol": 1e-10, "fatol": 1e-12})
    assert abs(opt.x[0] - tbar) < 1e-6 and abs(opt.x[1] - khat) < 1e-6
    assert round(khat, 3) == 5.333 and round(math.sqrt(khat), 3) == 2.309 and round(math.sqrt(khat) / tbar, 3) == 1.155
    print(f"  Worked ex MLE [1,1,2,4]: m_hat={tbar}, D={D}, kappa_hat={khat:.4f}, x0_hat={math.sqrt(khat):.4f}, mu_hat={math.sqrt(khat)/tbar:.4f}")

    # 演習 A4
    ts_a4 = np.array([1.0, 2.0, 3.0, 6.0])
    tbar_a4 = ts_a4.mean()
    D_a4 = float(np.sum(1.0 / ts_a4 - 1.0 / tbar_a4))
    khat_a4 = len(ts_a4) / D_a4
    assert abs(tbar_a4 - 3) < 1e-12 and abs(D_a4 - 2 / 3) < 1e-12 and abs(khat_a4 - 6) < 1e-12
    assert round(math.sqrt(khat_a4), 3) == 2.449 and round(math.sqrt(khat_a4) / tbar_a4, 3) == 0.816
    assert abs(float(np.sum(1.0 / np.full(4, 2.0) - 0.5))) == 0.0

    print("\n=== 8. 演習の数値検算 ===")
    # A1: 付表の値から 0.6681
    p_a1 = float(ig_cdf(4.0, 2.0, 0.5, 1.0))
    p_a1_tab = 0.5 + 7.3891 * 0.02275
    assert round(p_a1, 4) == round(p_a1_tab, 4) == 0.6681
    assert round(float(norm.cdf(-2.0)), 5) == 0.02275 and round(math.exp(2), 4) == 7.3891
    assert round(7.3891 * 0.02275, 4) == 0.1681
    # A2
    assert round(math.exp(-2.0), 4) == 0.1353 and (2 / 0.5, 2 / 0.5**3) == (4.0, 16.0)
    # A3
    assert (3 / 2, 1 / 2, 1**2 / (2 * 2**2)) == (1.5, 0.5, 0.125)
    # B1
    log4 = 2.3026 * 0.6021
    assert round(log4, 4) == 1.3864 and round(math.log(4), 4) == 1.3863
    assert round(1.3864 / 0.04, 2) == 34.66 and round(0.16 * 1.3864 / 0.04**3) == 3466
    # B2
    assert 3 * math.sqrt(4 / 4) == 3.0
    # B3: 和の変換の恒等式と、必要性の因数分解
    def lt(sv_, m_, k_):
        return math.exp(k_ / m_ * (1 - math.sqrt(1 + 2 * m_**2 * sv_ / k_)))
    rng = np.random.default_rng(0)
    for _ in range(20):
        c, m1, m2, sv_, r1, r2 = rng.uniform(0.3, 2.5, 6)
        assert abs(lt(sv_, m1, c * m1**2) * lt(sv_, m2, c * m2**2) - lt(sv_, m1 + m2, c * (m1 + m2) ** 2)) < 1e-12
        lhs = (m1 / r1**2 + m2 / r2**2) * (r1 * m1 + r2 * m2) ** 2 - (m1 + m2) ** 3
        rhs = m1 * m2 / (r1**2 * r2**2) * (r1 - r2) ** 2 * (r1 * (r1 + 2 * r2) * m1 + r2 * (2 * r1 + r2) * m2)
        assert abs(lhs - rhs) < 1e-9 * max(1.0, abs(lhs))
    # B4
    v_b4 = rmst_mu0_closed(1.0, 1.0, 1.0)
    v_b4_tab = 1.0 * (2 * 0.8413 - 1) + 2.0 * 0.2420 - 2.0 * 0.1587
    assert round(v_b4_tab, 4) == 0.8492 and round(v_b4, 4) == 0.8493
    # C1: (1) は t->0 で発散し 1 へ向かう。(2) は傾きが負で、等極限の x でも定数でない
    assert float(ig_hazard(0.02, 1.0, 1.0) / ig_hazard(0.02, 2.0, 1.0)) > 1e10
    assert abs(float(ig_hazard(5000.0, 1.0, 1.0) / ig_hazard(5000.0, 2.0, 1.0)) - 1) < 1e-3

    def hr(t, x, m0=1.0, m1=2.0):
        return float(ig_hazard(t, x, m1) / ig_hazard(t, x, m0))
    x_star = 2 * math.log(2.0)
    for x in (1.0, x_star, 3.0):
        h = 0.02
        slope = (hr(2 * h, x) - hr(h, x)) / h
        assert abs(slope / (-1.5 * math.exp(x)) - 1) < 0.05, (x, slope)
    assert abs(math.exp(x_star) - 4.0) < 1e-12 and hr(1.0, x_star) < 3.9
    assert hr(0.05, 1.0) < math.e and hr(1.0, 1.0) < hr(0.05, 1.0) < 4.0
    assert abs(hr(4000.0, 1.0) - 4.0) < 0.02
    # C2: 分布の1点では母数が決まらない例と、分散を使う復元
    u = optimize.brentq(lambda z: float(ig_cdf(2.0, z, z) - ig_cdf(2.0, 0.5, 0.5)), 0.6, 1.5)
    assert round(u, 4) == 0.8213 and round(float(ig_cdf(2.0, 0.5, 0.5)), 4) == 0.8763
    x_, mu_ = 1.7, 0.6
    m_, v_ = x_ / mu_, x_ / mu_**3
    assert abs(math.sqrt(m_ / v_) - mu_) < 1e-12
    p_, m_ = math.exp(-2 * 0.6 * x_), x_ / 0.6
    assert abs(math.sqrt(-0.5 * m_ * math.log(p_)) - x_) < 1e-12
    print("PASS 8: exercises A1-C2 match the printed values.")

    print("\n=== 9. 図の凡例と座標（ch02.tex から読み取る） ===")
    tex = (pathlib.Path(__file__).resolve().parent.parent / "parts" / "ch02.tex").read_text(encoding="utf-8")
    plots = re.findall(r"\\addplot\[[^\]]*\] coordinates \{([^}]*)\};", tex)
    params = [(0.5, 1.0, 0.11), (1.0, 1.0, 0.46), (2.0, 1.0, 2.07), (3.0, 1.0, 5.05), (1.0, 0.0, None)]
    assert len(plots) == len(params)
    for body, (x0_, mu_, t_peak) in zip(plots, params):
        pts = re.findall(r"\(([\d.]+),([\d.]+)\)", body)
        assert len(pts) == 18
        for a, b in pts:
            assert abs(float(ig_hazard(float(a), x0_, mu_)) - float(b)) <= 0.00051, (x0_, mu_, a, b)
        if t_peak is not None:
            res = optimize.minimize_scalar(lambda t: -float(ig_hazard(t, x0_, mu_)), bounds=(1e-3, 2 * x0_**2 / 3),
                                           method="bounded", options={"xatol": 1e-9})
            assert round(res.x, 2) == t_peak, (x0_, res.x)
    print("PASS 9: plotted coordinates and peak times match.")

    check_simulation()
    check_grid_only()
    print("\nALL CHECKS PASSED!")


def check_simulation():
    print("\n=== 10. 数値実験の掲載値 ===")
    d = json.loads((pathlib.Path(__file__).resolve().parent / "sim_ch02_results.json").read_text(encoding="utf-8"))
    for t, shown in [("1.0", 0.49014), ("2.0", 0.71379), ("4.0", 0.87306)]:
        assert round(float(ig_cdf(float(t), 1.0, 0.5)), 5) == shown == round(d["exact"][t], 5)
    rows = {"1.0": (0.33953, 0.00106, 0.15060, 0.49030, 0.00112, 0.00016),
            "2.0": (0.58861, 0.00110, 0.12519, 0.71402, 0.00101, 0.00022),
            "4.0": (0.80475, 0.00089, 0.06831, 0.87327, 0.00074, 0.00020)}
    for t, row in rows.items():
        r, ex = d["results"]["20261231"]["0.5"][t], d["exact"][t]
        got = (r["p_a"], r["mcse_a"], ex - r["p_a"], r["p_b"], r["mcse_b"], r["p_b"] - ex)
        assert all(abs(g - w) <= 0.51e-5 for g, w in zip(got, row)), (t, got)
    ratio, mcse, slopes = 0.0, 0.0, {}
    for seed, res in d["results"].items():
        for t in ("1.0", "2.0", "4.0"):
            ex = d["exact"][t]
            for dl in res:
                r = res[dl][t]
                ratio = max(ratio, abs(r["p_b"] - ex) / r["mcse_b"])
                mcse = max(mcse, r["mcse_b"])
            r = res["0.5"][t]
            assert ex - r["p_a"] > 5 * r["mcse_a"]
            dls = list(res)
            slopes[(seed, t)] = np.polyfit(np.log([float(x) for x in dls]),
                                           np.log([ex - res[x][t]["p_a"] for x in dls]), 1)[0]
    assert round(ratio, 3) == 2.742 and round(mcse, 5) == 0.00112
    shown = {"1.0": (0.3994, 0.4143, 0.3952), "2.0": (0.459, 0.491, 0.461), "4.0": (0.490, 0.521, 0.461)}
    for t, vals in shown.items():
        for seed, w in zip(("20261231", "20261232", "20261233"), vals):
            digits = 4 if t == "1.0" else 3
            assert round(float(slopes[(seed, t)]), digits) == w, (seed, t, slopes[(seed, t)])
    print("PASS 10: simulation table, (C1)-(C3) values match the saved results.")


def grid_only_cdf(t, delta, nodes, upper=12.0):
    """格子時刻だけを見る方法の P(min_k X_{k delta} <= 0)。x0=1, mu=0.5, sigma=1。
    正の半直線に残る遷移密度を、ガウス・ルジャンドル求積で順に積分する。"""
    z, w = np.polynomial.legendre.leggauss(nodes)
    y, w = (z + 1) * upper / 2, w * upper / 2

    def g(d):
        return np.exp(-d**2 / (2 * delta)) / math.sqrt(2 * math.pi * delta)

    p = g(y - 1.0 + 0.5 * delta)
    kernel = g(y[:, None] - y[None, :] + 0.5 * delta) * w
    for _ in range(round(t / delta) - 1):
        p = kernel @ p
    return 1.0 - float(w @ p)


def check_grid_only():
    print("\n=== 11. 格子時刻だけを見る方法（乱数なし。結果を見た後に追加） ===")
    coarse, fine = [0.5, 0.25, 0.1, 0.025], [0.025, 0.0125, 0.00625]
    shown = {1.0: (0.406, 0.475), 2.0: (0.463, 0.492)}
    for t, (c_slope, f_slope) in shown.items():
        err = {}
        for delta in sorted(set(coarse + fine)):
            nodes = 600 if delta >= 0.025 else 1000
            value = grid_only_cdf(t, delta, nodes)
            if delta in (0.5, min(fine)):  # 求積点を増やしても変わらないことの確認
                assert abs(value - grid_only_cdf(t, delta, nodes + 150)) < 1e-7
            err[delta] = float(ig_cdf(t, 1.0, 0.5)) - value
        got = [float(np.polyfit(np.log(ds), np.log([err[x] for x in ds]), 1)[0]) for ds in (coarse, fine)]
        print(f"  t={t}: slopes coarse={got[0]:.4f}, fine={got[1]:.4f}")
        assert (round(got[0], 3), round(got[1], 3)) == (c_slope, f_slope), got
    print("PASS 11: deterministic grid-only slopes match.")


if __name__ == "__main__":
    main()
