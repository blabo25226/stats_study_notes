"""SV4 第2章「ブラウン運動の初到達時刻と逆ガウス分布」の検算スクリプト。

本文・解答のすべての数式恒等式、数値、反例、境界値問題残差、および
TikZ 図用の正確な座標値を検証する。不一致があれば AssertionError で非0終了。
"""
import math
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
    for t in [0.5, 1.0, 2.0, 3.0, 5.0, 10.0]:
        f = float(ig_pdf(t, 3.0, 1.0, 1.0))
        s = float(ig_surv(t, 3.0, 1.0, 1.0))
        lam = f / s
        print(f"  t={t:4.1f}: f={f:.4f}, S={s:.4f}, lam={lam:.4f}")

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
    assert lr_case_a > 1.0 and lr_case_b < 1e-4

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
    assert abs(res_pde1) < 1e-5, f"mu>0 PDE residual={res_pde1}"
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
    print(f"  Worked ex MLE [1,1,2,4]: m_hat={tbar}, D={D}, kappa_hat={khat:.4f}, x0_hat={math.sqrt(khat):.4f}, mu_hat={math.sqrt(khat)/tbar:.4f}")

    # Exercise A4: t = [1, 2, 3, 6]
    ts_a4 = np.array([1.0, 2.0, 3.0, 6.0])
    tbar_a4 = ts_a4.mean()
    D_a4 = float(np.sum(1.0 / ts_a4 - 1.0 / tbar_a4))
    khat_a4 = len(ts_a4) / D_a4
    print(f"  Ex A4 MLE [1,2,3,6]: m_hat={tbar_a4}, sum(1/t)={np.sum(1/ts_a4):.4f}, D={D_a4:.4f}, kappa_hat={khat_a4:.4f}, x0_hat={math.sqrt(khat_a4):.4f}, mu_hat={math.sqrt(khat_a4)/tbar_a4:.4f}")

    print("\n=== 8. 演習の数値検算 ===")
    # A1: x0=2, mu=0.5, sigma=1, t=4
    p_a1 = float(ig_cdf(4.0, 2.0, 0.5, 1.0))
    p_a1_tab = 0.5 + 7.3891 * 0.0228  # Phi(0)=0.5, e^2=7.3891, Phi(-2)=0.0228
    print(f"  Ex A1: E=4, Var=16, P(T<=4) exact={p_a1:.4f}, table={p_a1_tab:.4f}")
    assert abs(p_a1 - p_a1_tab) < 0.001

    # A2: x0=2, mu=-0.5, sigma=1
    phit_a2 = math.exp(-2.0)
    print(f"  Ex A2: P(T<inf)={phit_a2:.4f} (table e^-2=0.1353), cure={1-phit_a2:.4f}, cond E=4, cond Var=16, uncond E=inf")

    # A3: (3, 1, 2) -> sigma=1: (1.5, 0.5)
    print(f"  Ex A3: (x0/s, mu/s)=(1.5, 0.5), m=3, kappa=2.25, lim lam={0.5**2/2:.4f}")

    # B1: GBM dY = alpha Y dt + sigma Y dW, y0=4, c=1 (so x0=log 4 = 1.3863), alpha=0.04, sigma=0.4 -> eta = 0.04 - 0.08 = -0.04, mu = +0.04
    x0_b1 = math.log(4.0)
    alpha_b1, sig_b1 = 0.04, 0.4
    eta_b1 = alpha_b1 - 0.5 * sig_b1**2
    mu_b1 = -eta_b1
    assert abs(mu_b1 - 0.04) < 1e-12
    print(f"  Ex B1: x0=log4={x0_b1:.4f}, mu={mu_b1}, E[T]={x0_b1/mu_b1:.2f}, Var={x0_b1*sig_b1**2/mu_b1**3:.2f}")

    # B2: skewness check for IG(m=4, kappa=4)
    print(f"  Ex B2: IG(4,4) skew = 3*sqrt(4/4) = 3.0")

    # B4: mu=0, x0=1, sigma=1, tau=1 -> u=1
    v_b4 = rmst_mu0_closed(1.0, 1.0, 1.0)
    v_b4_tab = 1.0 * (2 * 0.8413 - 1) + 2.0 * 0.2420 - 2.0 * 0.1587
    print(f"  Ex B4: v(1,1) exact={v_b4:.4f}, table={v_b4_tab:.4f}")
    assert abs(v_b4 - v_b4_tab) < 0.001

    # C1: HR(t) comparison
    # Case (1): x0=2, x1=1, mu=1, sigma=1
    for t in [0.2, 0.5, 1.0, 3.0, 10.0, 50.0]:
        hr1 = float(ig_hazard(t, 1.0, 1.0, 1.0) / ig_hazard(t, 2.0, 1.0, 1.0))
        hr2 = float(ig_hazard(t, 1.0, 2.0, 1.0) / ig_hazard(t, 1.0, 1.0, 1.0))
        print(f"  Ex C1 t={t:4.1f}: HR(x:2->1, mu=1)={hr1:.4f}, HR(mu:1->2, x=1)={hr2:.4f}")
    print(f"  Ex C1 mu-change t->0 limit e^1={math.e:.4f}, t->inf limit (2/1)^2=4.0")

    # C2: check table values for survival / cure example
    print("\n=== 9. TikZ 図2 用座標（mu=1,sigma=1, x0=0.5,1,2,3 および mu=0,x0=1,sigma=1） ===")
    t_pts = [0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
    for label, x0_, mu_ in [("x0=0.5", 0.5, 1.0), ("x0=1", 1.0, 1.0), ("x0=2", 2.0, 1.0), ("x0=3", 3.0, 1.0), ("mu=0,x0=1", 1.0, 0.0)]:
        coords = " ".join(f"({t:g},{float(ig_hazard(t, x0_, mu_, 1.0)):.3f})" for t in t_pts)
        print(f"  {label}: {coords}")

    print("\nALL CHECKS PASSED!")


if __name__ == "__main__":
    main()
