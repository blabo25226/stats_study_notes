"""SV3 第7章（Joint Model I：共有変量効果モデルと尤度）の検算スクリプト。

本文・反例・例題・演習の数値と恒等式を、本文とは独立の方法（scipy.integrate.quad、
厳密な分数計算など）で検証する。不一致があれば AssertionError で非0終了する。
"""
import math
import sys
import numpy as np
from numpy.polynomial.hermite import hermgauss
from scipy import integrate, optimize, stats

exp, log, sqrt, pi = math.exp, math.log, math.sqrt, math.pi


def near(a, b, tol=1e-9, msg=""):
    assert abs(a - b) <= tol, f"FAIL [{msg}]: {a!r} vs {b!r} (diff={abs(a-b):.3e})"


def check_sec1_visit_counterexample():
    """§7.1 反例: 測定時刻の仕組みが変量効果 b に依存するとき、尤度から落とすと偏る。

    有限モデル: b in {-1, +1} が各確率 1/2。
    測定 y | b ~ N(b, 1)。
    2回目の測定の有無 R in {0, 1} が P(R=1 | b) = p_1 (b=+1), p_0 (b=-1) で決まる。
    生存時刻はここでは見ず、b の確率 theta = P(b=+1) の推定だけを切り出して見る。
    p_1 != p_0 のとき、R=1 を条件にした観測データ (y_1, y_2) の尤度から P(R=1|b) を
    落とすと、真値 theta=1/2 を正しく回収できない（極限で theta* != 1/2）。
    """
    p1, p0 = 0.8, 0.2
    theta_true = 0.5
    # 完全データの周辺確率 P(R=1)
    pR1 = theta_true * p1 + (1 - theta_true) * p0
    # R=1 のときの真の P(b=+1 | R=1)
    theta_cond_R1 = theta_true * p1 / pR1
    # R=0 のときの真の P(b=+1 | R=0)
    theta_cond_R0 = theta_true * (1 - p1) / (1 - pR1)
    near(pR1, 0.5, msg="P(R=1)")
    near(theta_cond_R1, 0.8, msg="P(b=+1|R=1)")
    near(theta_cond_R0, 0.2, msg="P(b=+1|R=0)")

    # もし R=1 の人だけで測定の仕組みを無視して b の事後平均を評価する例:
    # y1=0 が観測されたとき、正しくは p(b=+1 | y1=0, R=1) = 0.8 (対称な正規密度なので)
    # 仕組みを無視した P(b=+1 | y1=0) = 0.5。
    def post_correct(y, r):
        phi_p = stats.norm.pdf(y, loc=1.0, scale=1.0)
        phi_m = stats.norm.pdf(y, loc=-1.0, scale=1.0)
        pr_p = p1 if r == 1 else (1 - p1)
        pr_m = p0 if r == 1 else (1 - p0)
        num = theta_true * pr_p * phi_p
        den = num + (1 - theta_true) * pr_m * phi_m
        return num / den

    def post_ignored(y):
        phi_p = stats.norm.pdf(y, loc=1.0, scale=1.0)
        phi_m = stats.norm.pdf(y, loc=-1.0, scale=1.0)
        return theta_true * phi_p / (theta_true * phi_p + (1 - theta_true) * phi_m)

    near(post_correct(0.0, 1), 0.8, msg="post correct y=0, R=1")
    near(post_ignored(0.0), 0.5, msg="post ignored y=0")
    near(post_correct(0.0, 0), 0.2, msg="post correct y=0, R=0")
    # また、R=1 の人の y1 平均: 正しくは E[y1|R=1] = E[b|R=1] = 0.6 != 0
    ey1_R1 = theta_cond_R1 * 1.0 + (1 - theta_cond_R1) * (-1.0)
    near(ey1_R1, 0.6, msg="E[y1|R=1]")
    # 対照: 生存時間を加えた 2値 b モデルで、p(R=1|b) を落とすと theta の尤度最大値がずれるか
    # ここでは R 自身を観測したまま「p(R|b) を落とした擬似尤度」では P(R=1|b=+1)=0.8 なので
    # 観測された y_1, y_2 だけで theta を推定しても、R の分布に theta の情報が漏れている。
    # 実際、y1 のみ観測で R=1 のとき (y1, y2) 両方、R=0 のとき y1 のみを使うとする。
    # 真の完全期待対数尤度（仕組みを無視した尤度）の theta=0.5 での微分が 0 でないことを示す!
    # 観測 y=(y1) (R=0) と y=(y1,y2) (R=1)。y1, y2 | b iid N(b, 1)。
    # 無視した尤度: L_ign(theta) = prod [ theta f(y_obs|+1) + (1-theta) f(y_obs|-1) ]
    def expected_score_ign(theta):
        # E_{theta_true}[ d/dtheta log L_ign(theta) ]
        def integrand_r1(y1, y2):
            f_p = stats.norm.pdf(y1, 1, 1) * stats.norm.pdf(y2, 1, 1)
            f_m = stats.norm.pdf(y1, -1, 1) * stats.norm.pdf(y2, -1, 1)
            f_true = theta_true * p1 * f_p + (1 - theta_true) * p0 * f_m
            return f_true * (f_p - f_m) / (theta * f_p + (1 - theta) * f_m)

        # 2D 積分をガウス・エルミートで精度よく計算 (x = sqrt(2)*u + b)
        nodes, weights = hermgauss(25)
        def ev_r1(fn):
            s = 0.0
            for b, th, pr in [(1.0, theta_true, p1), (-1.0, 1 - theta_true, p0)]:
                for u1, w1 in zip(nodes, weights):
                    y1 = b + sqrt(2) * u1
                    for u2, w2 in zip(nodes, weights):
                        y2 = b + sqrt(2) * u2
                        s += th * pr * (w1 / sqrt(pi)) * (w2 / sqrt(pi)) * fn(y1, y2)
            return s

        def ev_r0(fn):
            s = 0.0
            for b, th, pr in [(1.0, theta_true, 1 - p1), (-1.0, 1 - theta_true, 1 - p0)]:
                for u1, w1 in zip(nodes, weights):
                    y1 = b + sqrt(2) * u1
                    s += th * pr * (w1 / sqrt(pi)) * fn(y1)
            return s

        def score1(y1, y2):
            f_p = stats.norm.pdf(y1, 1, 1) * stats.norm.pdf(y2, 1, 1)
            f_m = stats.norm.pdf(y1, -1, 1) * stats.norm.pdf(y2, -1, 1)
            return (f_p - f_m) / (theta * f_p + (1 - theta) * f_m)

        def score0(y1):
            f_p = stats.norm.pdf(y1, 1, 1)
            f_m = stats.norm.pdf(y1, -1, 1)
            return (f_p - f_m) / (theta * f_p + (1 - theta) * f_m)

        return ev_r1(score1) + ev_r0(score0)

    s_ign_half = expected_score_ign(0.5)
    assert abs(s_ign_half) > 0.05, f"expected nonzero score at theta=0.5, got {s_ign_half}"
    # 対照: p1=p0=0.5 なら score=0 であることを確認
    print(f"  [cex visit] E[score_ign(0.5)] = {s_ign_half:.6f} (nonzero -> biased)")

    # theta^* を求める（R=1 は情報量が多いので theta=0.5 より上へずれるか確認）
    root = optimize.brentq(expected_score_ign, 0.2, 0.8)
    print(f"  [cex visit] naive MLE limit theta* = {root:.6f} (true=0.5)")
    # 同時に (H1)-(H5) をすべてみたす対照: p1=p0=0.5
    p1_c, p0_c = 0.5, 0.5
    # 対称性から score at 0.5 = 0
    nodes, weights = hermgauss(25)
    sc0 = 0.0
    for b, th, pr in [(1.0, 0.5, p1_c), (-1.0, 0.5, p0_c)]:
        for u1, w1 in zip(nodes, weights):
            y1 = b + sqrt(2) * u1
            for u2, w2 in zip(nodes, weights):
                y2 = b + sqrt(2) * u2
                fp = stats.norm.pdf(y1, 1, 1) * stats.norm.pdf(y2, 1, 1)
                fm = stats.norm.pdf(y1, -1, 1) * stats.norm.pdf(y2, -1, 1)
                sc0 += th * pr * (w1 / sqrt(pi)) * (w2 / sqrt(pi)) * (fp - fm) / (0.5 * fp + 0.5 * fm)
    near(sc0, 0.0, tol=1e-12, msg="control visit indep score=0")
    return s_ign_half, root


def check_sec2_attenuation():
    """§7.2 測定誤差による減衰: 時刻0のハザードの厳密式と t>0 での非比例ハザード性。"""
    cases = [
        (1.0, 1.0, 0.8, 0.5, 1.5),
        (1.2, 0.6, 1.0, 0.2, -1.0),
        (0.7, 1.4, -0.5, 0.3, 2.0),
        (1.0, 0.001, 0.8, 0.2, 1.0),
    ]
    for sb, se, alpha, lam0, W in cases:
        rho = sb**2 / (sb**2 + se**2)
        mu_c = rho * W
        sd_c = sqrt(rho) * se
        exact = lam0 * exp(alpha * rho * W + 0.5 * alpha**2 * rho * se**2)
        num, err = integrate.quad(
            lambda b: lam0 * exp(alpha * b) * stats.norm.pdf(b, mu_c, sd_c),
            mu_c - 12 * sd_c, mu_c + 12 * sd_c,
            epsabs=1e-12, epsrel=1e-12,
        )
        near(num, exact, tol=1e-9, msg=f"hazard0 sb={sb},se={se},a={alpha}")

    # 具体例: sb=1, se=1, alpha=1, lam0=0.2 -> rho=0.5, slope=0.5
    rho_ex = 1.0 / (1.0 + 1.0)
    near(rho_ex, 0.5, msg="example rho")
    near(0.5 * 1.0**2 * rho_ex * 1.0**2, 0.25, msg="example const")

    # t > 0 での非正規性と比例ハザード性の崩壊 (sb=1, se=1, alpha=1, lam0=0.2)
    sb, se, alpha, lam0 = 1.0, 1.0, 1.0, 0.2
    rho = sb**2 / (sb**2 + se**2)
    sd_c = sqrt(rho) * se

    def hazard_given_W(t, W):
        mu_c = rho * W
        num, _ = integrate.quad(
            lambda b: lam0 * exp(alpha * b) * exp(-lam0 * t * exp(alpha * b)) * stats.norm.pdf(b, mu_c, sd_c),
            mu_c - 12 * sd_c, mu_c + 12 * sd_c,
        )
        den, _ = integrate.quad(
            lambda b: exp(-lam0 * t * exp(alpha * b)) * stats.norm.pdf(b, mu_c, sd_c),
            mu_c - 12 * sd_c, mu_c + 12 * sd_c,
        )
        return num / den

    def skewness_b_surv(t, W):
        mu_c = rho * W
        w = lambda b: exp(-lam0 * t * exp(alpha * b)) * stats.norm.pdf(b, mu_c, sd_c)
        Z, _ = integrate.quad(w, mu_c - 12 * sd_c, mu_c + 12 * sd_c)
        m1, _ = integrate.quad(lambda b: b * w(b) / Z, mu_c - 12 * sd_c, mu_c + 12 * sd_c)
        m2, _ = integrate.quad(lambda b: (b - m1)**2 * w(b) / Z, mu_c - 12 * sd_c, mu_c + 12 * sd_c)
        m3, _ = integrate.quad(lambda b: (b - m1)**3 * w(b) / Z, mu_c - 12 * sd_c, mu_c + 12 * sd_c)
        return m1, m2, m3 / (m2**1.5)

    hr0 = hazard_given_W(0.0, 1.0) / hazard_given_W(0.0, 0.0)
    hr1 = hazard_given_W(1.0, 1.0) / hazard_given_W(1.0, 0.0)
    hr3 = hazard_given_W(3.0, 1.0) / hazard_given_W(3.0, 0.0)
    hr5 = hazard_given_W(5.0, 1.0) / hazard_given_W(5.0, 0.0)
    near(hr0, exp(0.5), tol=1e-9, msg="HR(0) for W=1 vs W=0")
    assert hr1 < hr0 and hr3 < hr1 and hr5 < hr3, f"HR not decreasing: {hr0}, {hr1}, {hr3}, {hr5}"
    m1_0, m2_0, sk0 = skewness_b_surv(0.0, 0.0)
    m1_1, m2_1, sk1 = skewness_b_surv(1.0, 0.0)
    m1_3, m2_3, sk3 = skewness_b_surv(3.0, 0.0)
    m1_5, m2_5, sk5 = skewness_b_surv(5.0, 0.0)
    near(sk0, 0.0, tol=1e-10, msg="skew at t=0")
    near(m1_1, -0.1117, tol=1e-4, msg="mean at t=1")
    near(sk1, -0.0634, tol=1e-4, msg="skew at t=1")
    near(m1_3, -0.2759, tol=1e-4, msg="mean at t=3")
    near(sk3, -0.1237, tol=1e-4, msg="skew at t=3")
    near(m1_5, -0.3996, tol=1e-4, msg="mean at t=5")
    near(sk5, -0.1552, tol=1e-4, msg="skew at t=5")
    print(f"  [atten] HR(W=1 vs 0): t=0:{hr0:.4f}, t=1:{hr1:.4f}, t=3:{hr3:.4f}, t=5:{hr5:.4f}")
    print(f"  [atten] log HR slope: t=0:{log(hr0):.4f}, t=1:{log(hr1):.4f}, t=3:{log(hr3):.4f}, t=5:{log(hr5):.4f}")
    print(f"  [atten] b|W=0,T>t: t=1({m1_1:.4f},{sk1:.4f}), t=3({m1_3:.4f},{sk3:.4f}), t=5({m1_5:.4f},{sk5:.4f})")

    # 反例: 誤差 eps が b と相関する（b と eps の独立性を外す）
    # eps = 0.5*b + eta, eta ~ N(0, 0.75) => Var(eps)=1, Cov(b,eps)=0.5, W=1.5*b+eta
    # Var(W) = 2.25 + 0.75 = 3, Cov(b,W) = 1.5 => b|W ~ N(0.5*W, 1 - 2.25/3 = 0.25)
    # 独立だと誤認すると Var(eps)=1, Var(b)=1 なので rho_naive = 0.5 だが
    # 実際にここで Var(b|W) = 0.25 != 0.5 なので定数項が違う!
    # さらに単純な例: b ~ N(0,1), eps = eta + b (Var(eta)=1) -> Var(eps)=2, Cov(b,eps)=1.
    # 真の b|W: W = 2b + eta => E[b|W] = (2/5)W, Var(b|W) = 1 - 4/5 = 0.2.
    # 独立の公式 rho = sb^2/(sb^2+se^2) = 1/(1+2) = 1/3 とは一致しない!
    sb2, s_eta2 = 1.0, 1.0
    se2_corr = s_eta2 + sb2
    rho_wrong = sb2 / (sb2 + se2_corr)
    slope_true = 2 * sb2 / (4 * sb2 + s_eta2)
    var_true = sb2 - (2 * sb2)**2 / (4 * sb2 + s_eta2)
    near(rho_wrong, 1 / 3, msg="corr cex rho_wrong")
    near(slope_true, 2 / 5, msg="corr cex slope_true")
    near(var_true, 0.2, msg="corr cex var_true")
    # 数値検算: alpha=1, lam0=0.2, W=1
    haz_corr_exact = 0.2 * exp(slope_true * 1.0 + 0.5 * var_true)
    haz_corr_wrong = 0.2 * exp(rho_wrong * 1.0 + 0.5 * rho_wrong * se2_corr)
    assert abs(haz_corr_exact - haz_corr_wrong) > 0.05
    # さらに 2次元積分で確かめる
    num_corr, _ = integrate.quad(
        lambda b: 0.2 * exp(b) * stats.norm.pdf(b, slope_true * 1.0, sqrt(var_true)),
        -8, 8,
    )
    near(num_corr, haz_corr_exact, tol=1e-10, msg="corr cex hazard")
    print(f"  [atten cex] corr eps=b+eta: true slope={slope_true:.4f} vs indep formula={rho_wrong:.4f}")

    # 演習・例題用の値も確認:
    # W=1, sb=1, se=1, alpha=1, lam0=0.2 -> log(lam(0|W)/lam0) = 0.5*1 + 0.5*1*0.5 = 0.75
    return (hr0, hr1, hr3, hr5, m1_3, m2_3, sk3)


def check_sec3_twostage():
    """§7.3 二段階法の事後平均の差 E[b|y, T>t] - E[b|y] の符号と数値。"""
    sb, se, lam0 = 1.0, 1.0, 0.2
    rho = sb**2 / (sb**2 + se**2)
    # 1回測定 y=1.0 -> LMM 事後: b|y ~ N(0.5, 0.5)
    y = [1.0]
    n_i = len(y)
    post_mean_lmm = (n_i * sb**2 / (n_i * sb**2 + se**2)) * (sum(y) / n_i)
    post_var_lmm = 1.0 / (n_i / se**2 + 1.0 / sb**2)
    near(post_mean_lmm, 0.5, msg="LMM post mean")
    near(post_var_lmm, 0.5, msg="LMM post var")

    def post_mean_jm(t, alpha):
        w = lambda b: exp(-lam0 * t * exp(alpha * b)) * stats.norm.pdf(b, post_mean_lmm, sqrt(post_var_lmm))
        Z, _ = integrate.quad(w, post_mean_lmm - 12 * sqrt(post_var_lmm), post_mean_lmm + 12 * sqrt(post_var_lmm))
        num, _ = integrate.quad(lambda b: b * w(b), post_mean_lmm - 12 * sqrt(post_var_lmm), post_mean_lmm + 12 * sqrt(post_var_lmm))
        return num / Z

    results = {}
    for alpha in [1.0, 0.5, 0.0, -0.5, -1.0]:
        for t in [1.0, 3.0]:
            jm_m = post_mean_jm(t, alpha)
            diff = jm_m - post_mean_lmm
            if alpha > 0:
                assert diff < -1e-4, f"expected diff < 0 for alpha={alpha}, t={t}, got {diff}"
            elif alpha == 0:
                near(diff, 0.0, tol=1e-12, msg=f"alpha=0, t={t}")
            else:
                assert diff > 1e-4, f"expected diff > 0 for alpha={alpha}, t={t}, got {diff}"
            results[(alpha, t)] = (jm_m, diff)
    print(f"  [twostage] y=1, sb=se=1, lam0=0.2: LMM={post_mean_lmm:.4f}")
    for k in [(1.0, 1.0), (1.0, 3.0), (0.0, 3.0), (-1.0, 3.0)]:
        print(f"    alpha={k[0]:+.1f}, t={k[1]:.1f}: JM={results[k][0]:.4f}, diff={results[k][1]:+.4f}")

    # 2回測定 y=(1.0, 1.0), t=2.0, alpha=1.0
    n_i2 = 2
    pm2 = (n_i2 * sb**2 / (n_i2 * sb**2 + se**2)) * 1.0
    pv2 = 1.0 / (n_i2 / se**2 + 1.0 / sb**2)
    w2 = lambda b: exp(-lam0 * 2.0 * exp(1.0 * b)) * stats.norm.pdf(b, pm2, sqrt(pv2))
    Z2, _ = integrate.quad(w2, pm2 - 12 * sqrt(pv2), pm2 + 12 * sqrt(pv2))
    num2, _ = integrate.quad(lambda b: b * w2(b), pm2 - 12 * sqrt(pv2), pm2 + 12 * sqrt(pv2))
    jm2 = num2 / Z2
    assert jm2 < pm2
    print(f"  [twostage] n=2, y=(1,1), t=2, alpha=1: LMM={pm2:.4f}, JM={jm2:.4f}, diff={jm2-pm2:+.4f}")

    return results


def check_sec4_mnar():
    """§7.4 脱落が MNAR であることと縦断平均の偏り。"""
    sb, se, lam0 = 1.0, 1.0, 0.2
    t2 = 2.0

    def p_obs_r2(y1, y2, alpha):
        # b | y1, y2 ~ N( sb^2/(se^2 + 2*sb^2)*(y1+y2), 1/(1/sb^2 + 2/se^2) )
        mu = (sb**2 / (se**2 + 2 * sb**2)) * (y1 + y2)
        sd = sqrt(1.0 / (1.0 / sb**2 + 2.0 / se**2))
        val, _ = integrate.quad(
            lambda b: exp(-lam0 * t2 * exp(alpha * b)) * stats.norm.pdf(b, mu, sd),
            mu - 12 * sd, mu + 12 * sd,
        )
        return val

    y1 = 0.0
    y2_grid = [-2.0, 0.0, 2.0]
    vals_pos = [p_obs_r2(y1, y2, 1.0) for y2 in y2_grid]
    vals_zero = [p_obs_r2(y1, y2, 0.0) for y2 in y2_grid]
    vals_neg = [p_obs_r2(y1, y2, -1.0) for y2 in y2_grid]
    assert vals_pos[0] > vals_pos[1] > vals_pos[2], f"alpha=1 not decreasing: {vals_pos}"
    near(vals_zero[0], vals_zero[1], tol=1e-12, msg="alpha=0 const 1")
    near(vals_zero[1], vals_zero[2], tol=1e-12, msg="alpha=0 const 2")
    near(vals_zero[0], exp(-lam0 * t2), tol=1e-12, msg="alpha=0 exact exp")
    assert vals_neg[0] < vals_neg[1] < vals_neg[2], f"alpha=-1 not increasing: {vals_neg}"
    print(f"  [mnar] P(T>2|y1=0, y2) for y2={y2_grid}:")
    print(f"    alpha=+1: {[round(v,4) for v in vals_pos]}")
    print(f"    alpha= 0: {[round(v,4) for v in vals_zero]}")
    print(f"    alpha=-1: {[round(v,4) for v in vals_neg]}")

    # 生存者の変量効果平均 E[b | T > t2]
    for alpha in [1.0, 0.0, -1.0]:
        w = lambda b: exp(-lam0 * t2 * exp(alpha * b)) * stats.norm.pdf(b, 0.0, sb)
        Z, _ = integrate.quad(w, -10 * sb, 10 * sb)
        eb, _ = integrate.quad(lambda b: b * w(b) / Z, -10 * sb, 10 * sb)
        if alpha > 0:
            assert eb < -0.1
        elif alpha == 0:
            near(eb, 0.0, tol=1e-12, msg="E[b|T>2] alpha=0")
        else:
            assert eb > 0.1
        print(f"  [mnar] E[b|T>2] (alpha={alpha:+.1f}) = {eb:+.4f}, S(2) = {Z:.4f}")


def check_sec6_quadrature_and_cumhaz():
    """§7.6 ガウス・エルミート求積と区分定数ハザードの累積ハザード閉形式。"""
    # 1. 1D GH quadrature vs scipy.integrate.quad
    sb, se, lam0, alpha = 1.0, 0.8, 0.25, 0.9
    y_obs = np.array([0.5, 1.2])
    T_tilde, delta = 2.0, 1
    beta0, beta1 = 0.1, 0.3
    t_obs = np.array([0.0, 1.0])

    def log_integrand_b(b):
        m_obs = beta0 + beta1 * t_obs + b
        lp_y = np.sum(stats.norm.logpdf(y_obs, m_obs, se))
        m_T = beta0 + beta1 * T_tilde + b
        # closed-form cumhaz for constant lam0
        H = (lam0 / (alpha * beta1)) * exp(alpha * (beta0 + b)) * (exp(alpha * beta1 * T_tilde) - 1.0)
        lp_s = delta * (log(lam0) + alpha * m_T) - H
        return lp_y + lp_s

    exact_L, _ = integrate.quad(
        lambda b: exp(log_integrand_b(b)) * stats.norm.pdf(b, 0.0, sb),
        -10 * sb, 10 * sb, epsabs=1e-13, epsrel=1e-13,
    )
    print(f"  [GH] exact 1-subject L = {exact_L:.10f}")
    errs = {}
    for Q in [5, 9, 15, 21]:
        u, w = hermgauss(Q)
        vals = np.array([exp(log_integrand_b(sqrt(2) * sb * uk)) for uk in u])
        gh_L = np.sum(w * vals) / sqrt(pi)
        rel_err = abs(gh_L - exact_L) / exact_L
        errs[Q] = rel_err
        print(f"    Q={Q:2d}: GH={gh_L:.10f}, rel_err={rel_err:.3e}")
    # 非適応型は二重指数 exp(-c exp(alpha b)) のため収束がやや遅く、Q を増やすと誤差が減る
    assert errs[9] < errs[5] and errs[15] < errs[9] and errs[21] < errs[15]
    assert errs[21] < 1e-3, f"GH Q=21 too inaccurate: {errs[21]}"

    # 比較: 適応型 GH（対数被積分関数の最大点 b_hat と曲率で変数変換）
    def neg_log_joint(b):
        return -(log_integrand_b(b) + stats.norm.logpdf(b, 0.0, sb))
    res_mode = optimize.minimize_scalar(neg_log_joint, bounds=(-6.0, 6.0), method="bounded")
    b_hat = float(res_mode.x)
    h = 1e-4
    curv = (neg_log_joint(b_hat + h) - 2 * neg_log_joint(b_hat) + neg_log_joint(b_hat - h)) / (h * h)
    s_hat = 1.0 / sqrt(curv)
    u5, w5 = hermgauss(5)
    b5 = b_hat + sqrt(2) * s_hat * u5
    vals5 = np.array([
        exp(log_integrand_b(bk) + stats.norm.logpdf(bk, 0.0, sb) + (uk * uk))
        for bk, uk in zip(b5, u5)
    ])
    agh5_L = sqrt(2) * s_hat * np.sum(w5 * vals5)
    agh5_err = abs(agh5_L - exact_L) / exact_L
    print(f"    AGH Q=5 (mode={b_hat:.4f}, s={s_hat:.4f}): L={agh5_L:.10f}, rel_err={agh5_err:.3e}")
    assert agh5_err < errs[15], f"expected AGH Q=5 to beat non-adaptive GH Q=15"

    # 2. 区分定数基準ハザード + 1次式 m(s) = a + c*s の累積ハザード閉形式
    def cumhaz_closed(t, knots, lam_vals, alpha, a, c):
        H = 0.0
        for ell in range(len(lam_vals)):
            lo = knots[ell]
            hi = min(knots[ell + 1], t)
            if hi <= lo:
                break
            lam_l = lam_vals[ell]
            ac = alpha * c
            if abs(ac) == 0.0:
                H += lam_l * exp(alpha * a) * (hi - lo)
            else:
                H += lam_l * (exp(alpha * (a + c * hi)) - exp(alpha * (a + c * lo))) / ac
        return H

    knots = [0.0, 1.0, 2.5, 5.0]
    lam_vals = [0.1, 0.3, 0.2]
    for alpha, a, c, t in [
        (0.8, 0.2, 0.5, 4.0),   # alpha*c != 0
        (0.8, 0.2, 0.0, 4.0),   # c = 0
        (0.0, 0.2, 0.5, 4.0),   # alpha = 0
        (-0.6, -0.3, 0.4, 2.5), # alpha < 0, knot endpoint
        (0.5, 0.1, -0.2, 1.7),  # c < 0
    ]:
        h_closed = cumhaz_closed(t, knots, lam_vals, alpha, a, c)
        h_num = 0.0
        for ell in range(len(lam_vals)):
            lo = knots[ell]
            hi = min(knots[ell + 1], t)
            if hi <= lo:
                break
            val, _ = integrate.quad(lambda s: lam_vals[ell] * exp(alpha * (a + c * s)), lo, hi, epsabs=1e-12, epsrel=1e-12)
            h_num += val
        near(h_closed, h_num, tol=1e-11, msg=f"cumhaz a={alpha},c={c},t={t}")
    print("  [cumhaz] piecewise constant closed-form verified (both alpha*c != 0 and == 0)")


def check_sec5_assoc_identifiability():
    """§7.5 ランダム切片モデルにおける現在値と変量効果共有の同値性。"""
    # m_i(t) = beta0 + beta1*t + beta2*w_i + b_i
    beta0, beta1, beta2 = 0.5, 0.2, -0.4
    lam0_base = 0.15
    gamma, alpha = 0.3, 0.8
    w_i, b_i, t = 1.5, -0.3, 2.0

    m_it = beta0 + beta1 * t + beta2 * w_i + b_i
    haz_cv = lam0_base * exp(gamma * w_i + alpha * m_it)

    # 再パラメータ化: tilde_lam0(t) = lam0_base * exp(alpha*(beta0+beta1*t)), tilde_gamma = gamma + alpha*beta2
    lam0_tilde = lam0_base * exp(alpha * (beta0 + beta1 * t))
    gamma_tilde = gamma + alpha * beta2
    haz_sre = lam0_tilde * exp(gamma_tilde * w_i + alpha * b_i)
    near(haz_cv, haz_sre, tol=1e-13, msg="random intercept CV == SRE")
    print("  [assoc] random-intercept current value == shared random effect verified")


def check_worked_example_and_exercises():
    """例題7.1（手計算）と演習の数値検算。"""
    # 例題7.1: ランダム切片、時刻0に1回測定 y_i、定数ハザード lam0、b_i ~ N(0, sb^2), eps ~ N(0, se^2)
    # 観測: y=0, T_tilde=1, delta=1; beta0=0, sb=1, se=1, lam0=0.2, alpha=1.0
    # 1人分の寄与 p(y, T_tilde, delta) = int p(y|b) [lam0 e^{ab}]^delta exp(-lam0 T e^{ab}) p(b) db
    # 変数変換 p(y|b)p(b) = p(y) p(b|y), y ~ N(0, sb^2+se^2), b|y ~ N(rho*y, rho*se^2)
    # Q=3 のガウス・エルミート (u = {-sqrt(3/2), 0, +sqrt(3/2)}, w = {sqrt(pi)/6, 2sqrt(pi)/3, sqrt(pi)/6})
    sb, se, lam0, alpha = 1.0, 1.0, 0.2, 1.0
    y, T_obs, delta = 0.0, 1.0, 1
    rho = sb**2 / (sb**2 + se**2)
    mu_post = rho * y
    sd_post = sqrt(rho * se**2)
    p_y = stats.norm.pdf(y, 0.0, sqrt(sb**2 + se**2))

    # 3点 GH nodes and weights (exact!)
    u3, w3 = hermgauss(3)
    near(u3[2], sqrt(1.5), tol=1e-12, msg="GH3 node")
    near(w3[1], 2 * sqrt(pi) / 3, tol=1e-12, msg="GH3 w0")
    near(w3[0], sqrt(pi) / 6, tol=1e-12, msg="GH3 w1")

    def surv_factor(b):
        return (lam0 * exp(alpha * b))**delta * exp(-lam0 * T_obs * exp(alpha * b))

    # 事後分布 N(mu_post, sd_post^2) 上で 3点 GH: b_k = mu_post + sqrt(2)*sd_post*u_k
    # ここで sd_post = 1/sqrt(2) なので sqrt(2)*sd_post = 1!
    # つまり b_k = u_k = {-sqrt(3/2), 0, +sqrt(3/2)}! 手計算に超きれい!
    near(sqrt(2) * sd_post, 1.0, msg="sqrt(2)*sd_post = 1")
    b_nodes = mu_post + sqrt(2) * sd_post * u3
    approx_cond = sum((w3[k] / sqrt(pi)) * surv_factor(b_nodes[k]) for k in range(3))
    exact_cond, _ = integrate.quad(
        lambda b: surv_factor(b) * stats.norm.pdf(b, mu_post, sd_post),
        -10, 10, epsabs=1e-13, epsrel=1e-13,
    )
    print(f"  [reidai] p(y=0)={p_y:.6f}, Q=3 cond={approx_cond:.6f}, exact cond={exact_cond:.6f}")
    print(f"  [reidai] Q=3 log L={log(p_y * approx_cond):.6f}, exact log L={log(p_y * exact_cond):.6f}")
    print(f"  [reidai] b_nodes={[round(float(x), 4) for x in b_nodes]}, surv={[round(surv_factor(float(x)), 5) for x in b_nodes]}")
    # Q=3 with b_k = {-1.2247, 0, +1.2247} using exp(+-1.2) approximation? Check:
    approx_12 = (surv_factor(-1.2) + 4 * surv_factor(0.0) + surv_factor(1.2)) / 6.0
    print(f"  [reidai] with b=+-1.2 (table): cond={approx_12:.6f}, log L={log(p_y * approx_12):.6f}")

    # 演習 A1: sb=2, se=1, alpha=0.5, lam0=0.4 -> rho = 4/5 = 0.8, alpha*rho = 0.4, 0.5*alpha^2*rho*se^2 = 0.1
    near(4.0 / (4.0 + 1.0), 0.8, msg="A1 rho")
    near(0.5 * 0.8, 0.4, msg="A1 slope")
    near(0.5 * 0.25 * 0.8 * 1.0, 0.1, msg="A1 const")
    # W=2 -> lam(0|2) = 0.4 * exp(0.4*2 + 0.1) = 0.4 * exp(0.9)
    num_a1, _ = integrate.quad(
        lambda b: 0.4 * exp(0.5 * b) * stats.norm.pdf(b, 0.8 * 2.0, sqrt(0.8)),
        -10, 10, epsabs=1e-13, epsrel=1e-13,
    )
    near(num_a1, 0.4 * exp(0.9), tol=1e-11, msg="A1 hazard(0|2)")
    print(f"  [enshu A1] lam(0|W=2) = {num_a1:.6f} = 0.4*exp(0.9)")

    # 演習 A2: ランダム切片 + 固定傾き m(s) = 0.5 + 0.2*s, 区分定数 lam0=0.1 on [0,2), 0.3 on [2,5], alpha=1.0, t=4
    h_a2_exact = (
        0.1 * (exp(0.5 + 0.4) - exp(0.5)) / 0.2
        + 0.3 * (exp(0.5 + 0.8) - exp(0.5 + 0.4)) / 0.2
    )
    h_a2_quad = (
        integrate.quad(lambda s: 0.1 * exp(0.5 + 0.2 * s), 0, 2)[0]
        + integrate.quad(lambda s: 0.3 * exp(0.5 + 0.2 * s), 2, 4)[0]
    )
    near(h_a2_exact, h_a2_quad, tol=1e-12, msg="A2 cumhaz")
    print(f"  [enshu A2] H(4) = {h_a2_exact:.6f}")
    print(f"    = -0.5*exp(0.5) - 1.0*exp(0.9) + 1.5*exp(1.3)")
    near(-0.5 * exp(0.5) - 1.0 * exp(0.9) + 1.5 * exp(1.3), h_a2_exact, tol=1e-12, msg="A2 simplified")

    # 演習 A3: b~N(0,1), eps~N(0,1), n_i=3 回測定, mean(y)=1.2 -> shrinkage=3/4=0.75, LMM post mean=0.9, post var=1/4=0.25
    near(3.0 / 4.0, 0.75, msg="A3 rho3")
    near(0.75 * 1.2, 0.9, msg="A3 LMM mean")
    near(1.0 / (3.0 + 1.0), 0.25, msg="A3 LMM var")
    # さらに alpha=0 のとき生存時間 T>2 を条件づけても同じ 0.9、alpha=1, lam0=0.2 では 0.9 未満
    w_a3 = lambda b: exp(-0.2 * 2.0 * exp(b)) * stats.norm.pdf(b, 0.9, 0.5)
    Z_a3, _ = integrate.quad(w_a3, -6, 8)
    m_a3, _ = integrate.quad(lambda b: b * w_a3(b) / Z_a3, -6, 8)
    assert m_a3 < 0.9
    print(f"  [enshu A3] LMM=0.9000, JM(t=2,alpha=1)={m_a3:.4f}")

    # 演習 B3: 1次式 m(t)=a+c*t での累積効果 integral_0^t m(s) ds = a*t + (c/2)*t^2
    # ランダム切片・傾き m_i(t)=(b0+u0)+(b1+u1)*t
    # 積分の検算
    a_v, c_v, t_v = 1.2, -0.3, 2.5
    near(integrate.quad(lambda s: a_v + c_v * s, 0, t_v)[0], a_v * t_v + 0.5 * c_v * t_v**2, tol=1e-12, msg="B3 integral")

    # 演習 C1: ランダム切片・傾きの測定誤差減衰（時刻 t における信頼度 rho(t)）
    # b = (b0, b1) ~ N(0, D), D = [[1, 0], [0, 0.5]], eps ~ N(0, 1)
    # 測定が t=0, t=2 の2回あるとき、時刻 t=2 での m(2)=b0+2*b1 の条件付き分布 b_i|y_i の分散
    D = np.array([[1.0, 0.0], [0.0, 0.5]])
    Z = np.array([[1.0, 0.0], [1.0, 2.0]])
    R = np.eye(2)
    V = Z @ D @ Z.T + R
    G_post = D - D @ Z.T @ np.linalg.inv(V) @ Z @ D
    z_2 = np.array([1.0, 2.0])
    var_m2_post = float(z_2 @ G_post @ z_2)
    var_m2_prior = float(z_2 @ D @ z_2)
    # 解析計算: V = [[2, 1], [1, 4]], det(V)=7
    near(np.linalg.det(V), 7.0, msg="C1 det(V)")
    near(var_m2_prior, 3.0, msg="C1 prior var m(2)")
    # V^{-1} = (1/7)[[4,-1],[-1,2]], (Z D Z^T) = [[1,1],[1,3]]
    # G_post = D - D Z^T V^{-1} Z D => z_2^T G_post z_2 = (Z D z_2)^T ... actually direct:
    # Cov(m(2), y) = z_2 D Z^T = [1, 3], var(m(2)|y) = 3 - [1,3] V^{-1} [1,3]^T
    # [1,3] [[4,-1],[-1,2]] [1,3]^T = [1,3] [1, 5]^T = 16 -> 3 - 16/7 = 5/7!
    near(var_m2_post, 5.0 / 7.0, tol=1e-12, msg="C1 post var m(2) = 5/7")
    print(f"  [enshu C1] Var(m(2))=3, Var(m(2)|y)=5/7={var_m2_post:.6f}")

    # 演習 C2: 指数型分布でない場合の減衰（2点分布 b in {-1, +1}、正規誤差 eps ~ N(0, 1)）
    # E[b | W] = tanh(W)! 非線形になる!
    for W_val in [-1.0, 0.0, 0.5, 1.5]:
        p_pos = 0.5 * stats.norm.pdf(W_val, 1.0, 1.0)
        p_neg = 0.5 * stats.norm.pdf(W_val, -1.0, 1.0)
        p_b1 = p_pos / (p_pos + p_neg)
        eb = 2 * p_b1 - 1
        near(eb, math.tanh(W_val), tol=1e-12, msg=f"C2 E[b|W]=tanh(W) at {W_val}")
        # 時刻0のハザード: lam0 * E[exp(alpha*b)|W] = lam0 * (cosh(alpha) + sinh(alpha)*tanh(W))
        alpha_c2, lam0_c2 = 1.0, 0.2
        haz_c2 = lam0_c2 * (p_b1 * exp(alpha_c2) + (1 - p_b1) * exp(-alpha_c2))
        haz_formula = lam0_c2 * (math.cosh(alpha_c2) + math.sinh(alpha_c2) * math.tanh(W_val))
        near(haz_c2, haz_formula, tol=1e-12, msg=f"C2 hazard(0|W) at {W_val}")
    print("  [enshu C2] binary b + normal eps: E[b|W]=tanh(W) and hazard(0|W) verified")

    # 演習 B2: 離散版 MNAR (b in {0, 1} 各1/2, y_k = b + eps_k, eps_k in {0, 1} 独立で P(eps=1)=p)
    # 簡単で分数で厳密に解ける! p = 1/4, P(T>t2 | b=0)=3/4, P(T>t2 | b=1)=1/4
    p_e = 0.25
    q0, q1 = 0.75, 0.25
    # P(T>t2 | y1=1, y2=0) vs P(T>t2 | y1=1, y2=1)
    def p_r2_disc(y1, y2):
        def lik_y(b):
            p1 = p_e if y1 != b else (1 - p_e)
            p2 = p_e if y2 != b else (1 - p_e)
            return p1 * p2
        w0 = 0.5 * lik_y(0)
        w1 = 0.5 * lik_y(1)
        return (w0 * q0 + w1 * q1) / (w0 + w1)

    v10 = p_r2_disc(1, 0)  # b=0 と b=1 が対称 -> 1/2
    v11 = p_r2_disc(1, 1)  # b=1 の事後確率 9/10 -> 0.1*0.75 + 0.9*0.25 = 0.30
    near(v10, 0.5, msg="B2 P(R2=1|1,0)")
    near(v11, 0.3, msg="B2 P(R2=1|1,1)")
    print(f"  [enshu B2] P(R2=1|y1=1,y2=0)={v10:.4f}, P(R2=1|y1=1,y2=1)={v11:.4f} (diff!=0 -> MNAR)")


def check_text_values():
    """本文・解答に書いた数値を、本文の桁で照合する。"""
    N = stats.norm.pdf

    def r(x, v, d, msg):
        near(x, v, tol=0.5 * 10 ** (-d) + 1e-12, msg=msg)

    def mean_w(weight, mu, sd):
        f = lambda b: weight(b) * N(b, mu, sd)
        z = integrate.quad(f, mu - 12 * sd, mu + 12 * sd, epsabs=1e-13)[0]
        return integrate.quad(lambda b: b * f(b), mu - 12 * sd, mu + 12 * sd, epsabs=1e-13)[0] / z

    # 反例7.4
    score, root = check_sec1_visit_counterexample()
    r(score, 0.1311, 4, "cex visit score")
    r(root, 0.5499, 4, "cex visit limit")
    # 離散の約束: dLambda = 0.5 * e^{1}
    r(0.5 * exp(1.0), 1.36, 2, "discrete jump")
    assert 0.5 * exp(1.0) > 1
    # 表7.2
    res = check_sec2_attenuation()
    for x, v, lv in zip(res[:4], [1.6487, 1.5347, 1.4372, 1.3879], [0.5000, 0.4283, 0.3627, 0.3278]):
        r(x, v, 4, "table HR")
        r(log(x), lv, 4, "table log HR")
    # 系7.6(b): phi(u)/u は狭義減少 (alpha=1, rho=0.5, sigma=1)
    u_h, w_h = hermgauss(80)
    X = np.exp(sqrt(0.5) * sqrt(2) * u_h)
    ratio = [-log(float(np.sum(w_h * np.exp(-u * X)) / sqrt(pi))) / u for u in np.geomspace(1e-4, 10, 40)]
    assert all(a > b for a, b in zip(ratio, ratio[1:]))
    near(ratio[0], float(np.sum(w_h * X) / sqrt(pi)), tol=1e-3, msg="phi(u)/u limit")
    # 例7.9
    for (a, t), v, d in zip([(1, 1), (1, 3), (0, 3), (-1, 3)], [0.3286, 0.1034, 0.5000, 0.6859],
                            [-0.1714, -0.3966, 0.0, 0.1859]):
        m = mean_w(lambda b: exp(-0.2 * t * exp(a * b)), 0.5, sqrt(0.5))
        r(m, v, 4, "ex ts mean")
        r(m - 0.5, d, 4, "ex ts diff")
    m2 = mean_w(lambda b: exp(-0.4 * exp(b)), 2 / 3, sqrt(1 / 3))
    r(2 / 3, 0.6667, 4, "LMM n=2")
    r(m2, 0.4320, 4, "JM n=2")
    r(m2 - 2 / 3, -0.2347, 4, "diff n=2")
    # 反例7.10: lambda = lam0 exp(alpha b + kappa eps), alpha=1, kappa=2, y=1, t=1
    m = mean_w(lambda b: exp(-0.2 * exp(2.0 - b)), 0.5, sqrt(0.5))
    r(m, 0.8702, 4, "cex eps-hazard")
    assert m > 0.5
    # 7.4節
    for a, vals, eb in [(1, [0.7929, 0.6469, 0.4505], -0.3855), (-1, [0.4505, 0.6469, 0.7929], 0.3855)]:
        for y2, v in zip([-2, 0, 2], vals):
            mu, sd = y2 / 3, sqrt(1 / 3)
            q = integrate.quad(lambda b: exp(-0.4 * exp(a * b)) * N(b, mu, sd), mu - 9, mu + 9)[0]
            r(q, v, 4, "mnar prob")
        r(mean_w(lambda b: exp(-0.4 * exp(a * b)), 0.0, 1.0), eb, 4, "E[b|T>2]")
    r(exp(-0.4), 0.6703, 4, "mnar alpha=0")
    # 系7.12(b): 最尤推定量の偏りの極限 (1-rho)E[b|T>2]
    eb = mean_w(lambda b: exp(-0.4 * exp(b)), 0.0, 1.0)
    r(0.5 * eb, -0.19, 2, "MLE bias limit")
    rng = np.random.default_rng(1)
    n = 1_000_000
    b = rng.standard_normal(n)
    y1 = b + rng.standard_normal(n)
    y2 = b + rng.standard_normal(n)
    obs = rng.exponential(1.0, n) / (0.2 * np.exp(b)) > 2.0
    mu2_hat = y2[obs].mean() + 0.5 * (y1.mean() - y1[obs].mean())
    near(y2[obs].mean(), eb, tol=0.01, msg="complete-case mean bias (sim)")
    near(mu2_hat, 0.5 * eb, tol=0.01, msg="MLE bias (sim)")
    print(f"  [cor mnar] E[b|T>2]={eb:.4f}, MLE limit={0.5 * eb:.4f}, sim: {y2[obs].mean():.4f}, {mu2_hat:.4f}")
    # 表7.3
    L_exact = 0.0215823296
    bt = np.array([0.0, 1.0])
    yo = np.array([0.5, 1.2])

    def g(x):
        H = 0.25 / (0.9 * 0.3) * exp(0.9 * (0.1 + x)) * (exp(0.9 * 0.3 * 2.0) - 1)
        return exp(float(np.sum(stats.norm.logpdf(yo, 0.1 + 0.3 * bt + x, 0.8)))
                   + log(0.25) + 0.9 * (0.1 + 0.6 + x) - H)

    q = integrate.quad(lambda x: g(x) * N(x), -10, 10, epsabs=1e-14, epsrel=1e-13)[0]
    near(q, L_exact, tol=5e-11, msg="table GH exact")
    for Q, v, e in [(5, 0.0190436, 1.18e-1), (9, 0.0206499, 4.32e-2), (15, 0.0215251, 2.65e-3), (21, 0.0215837, 6.34e-5)]:
        uk, wk = hermgauss(Q)
        val = sum(w * g(sqrt(2) * u) for u, w in zip(uk, wk)) / sqrt(pi)
        r(val, v, 7, f"table GH Q={Q}")
        near(abs(val - q) / q / e, 1.0, tol=0.006, msg=f"table GH err Q={Q}")
    # 適応型: 本文の式 sqrt(2) s sum w e^{u^2} g p
    nl = lambda x: -(log(g(x)) + stats.norm.logpdf(x))
    bh = optimize.minimize_scalar(nl, bounds=(-6, 6), method="bounded", options={"xatol": 1e-10}).x
    h = 1e-4
    sh = 1 / sqrt((nl(bh + h) - 2 * nl(bh) + nl(bh - h)) / h ** 2)
    uk, wk = hermgauss(5)
    val = sqrt(2) * sh * sum(w * exp(u * u) * g(bh + sqrt(2) * sh * u) * N(bh + sqrt(2) * sh * u) for u, w in zip(uk, wk))
    r(val, 0.0215825, 7, "table AGH Q=5")
    near(abs(val - q) / q / 7.80e-6, 1.0, tol=0.01, msg="table AGH err")
    # 例題7.1（付表の値を使う計算と厳密値）
    s_m = 0.06024 * 0.9416
    s_0 = 0.2 * 0.8187
    s_p = 0.66402 * 0.5148
    r(0.9418 * (1 - 0.00024), 0.9416, 4, "exp(-0.06024)")
    r(0.5488 * 0.9418 * (1 - 0.00402), 0.5148, 4, "exp(-0.66402)")
    r(s_m, 0.05672, 5, "s(-1.2)")
    r(s_0, 0.16374, 5, "s(0)")
    r(s_p, 0.34184, 5, "s(+1.2)")
    avg = (0.05672 + 4 * 0.16374 + 0.34184) / 6
    r(avg, 0.17559, 5, "weighted mean")
    r(1 / (2 * sqrt(pi)), 0.28209, 5, "p(0)")
    r(0.28209 * 0.17559, 0.04953, 5, "L_i")
    r((0.6949 - 2) * 2.3026, -3.005, 3, "log L_i (table)")
    sf = lambda x: 0.2 * exp(x) * exp(-0.2 * exp(x))
    ex = integrate.quad(lambda x: sf(x) * N(x, 0, sqrt(0.5)), -10, 10)[0]
    r(log(ex / (2 * sqrt(pi))), -3.0034, 4, "log L exact")
    g3 = (sf(-sqrt(1.5)) + 4 * sf(0) + sf(sqrt(1.5))) / 6
    r(log(g3 / (2 * sqrt(pi))), -3.0037, 4, "log L GH3")
    # 演習7.3
    r(mean_w(lambda x: exp(-0.4 * exp(x)), 0.9, 0.5), 0.681, 3, "A3 JM mean")
    # 演習7.7 (alpha=-1): 傾きの絶対値
    true_s, naive_s = -1 * 2 / 5, -1 * 1 / 3
    assert true_s < naive_s and abs(true_s) > abs(naive_s)
    # 演習7.9: 境目 tanh a/a = sigma^2/(1+sigma^2)
    for se2 in [0.25, 1.0, 4.0]:
        a_star = optimize.brentq(lambda a: math.tanh(a) / a - se2 / (1 + se2), 1e-6, 50)
        for a, bigger in [(0.9 * a_star, True), (1.1 * a_star, False)]:
            for sign in (1, -1):
                assert (abs(math.tanh(sign * a) / se2) > abs(sign * a / (1 + se2))) == bigger
        if se2 == 1.0:
            r(a_star, 1.92, 2, "a*")
    r(math.tanh(1), 0.762, 3, "tanh1")
    r(math.tanh(3), 0.995, 3, "tanh3")
    print("  [text values] all asserted")


def main():
    print("=== SV3 Chapter 7 Verification ===")
    check_sec1_visit_counterexample()
    check_sec2_attenuation()
    check_sec3_twostage()
    check_sec4_mnar()
    check_sec5_assoc_identifiability()
    check_sec6_quadrature_and_cumhaz()
    check_worked_example_and_exercises()
    check_text_values()
    print("=== ALL CHECKS PASSED ===")


if __name__ == "__main__":
    main()
