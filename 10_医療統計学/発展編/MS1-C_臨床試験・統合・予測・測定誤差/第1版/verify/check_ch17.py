"""MS1-C 第17章 検算スクリプト: 本文・解答の数値と恒等式を独立な方法で確認する。"""
import itertools
import numpy as np
from scipy import integrate
from scipy.optimize import brentq
from scipy.special import expit, logit


def auc_discrete(probs_w: np.ndarray, p_y1: np.ndarray, score: np.ndarray) -> float:
    """離散分布上の AUC = P(S1 > S0) + 0.5 P(S1 = S0) を全組の和で計算する。"""
    pi = float(np.sum(probs_w * p_y1))
    assert 0.0 < pi < 1.0
    p1 = probs_w * p_y1 / pi
    p0 = probs_w * (1.0 - p_y1) / (1.0 - pi)
    auc = 0.0
    for i in range(len(score)):
        for j in range(len(score)):
            if score[i] > score[j]:
                auc += p1[i] * p0[j]
            elif score[i] == score[j]:
                auc += 0.5 * p1[i] * p0[j]
    return auc


def fit_logistic_pop(w: np.ndarray, pi_true: np.ndarray, eta: np.ndarray, fix_slope: float | None = None):
    """母集団の期待対数損失を最小化するロジスティック較正母数 (a, b) をニュートン法で求める。"""
    if fix_slope is not None:
        a = 0.0
        for _ in range(50):
            p = expit(a + fix_slope * eta)
            g = float(np.sum(w * (pi_true - p)))
            if abs(g) < 1e-14:
                return np.array([a])
            h = float(np.sum(w * p * (1.0 - p)))
            a += g / h
        raise RuntimeError("did not converge")
    theta = np.array([0.0, 1.0])
    Xd = np.column_stack([np.ones_like(eta), eta])
    for _ in range(50):
        p = expit(Xd @ theta)
        g = Xd.T @ (w * (pi_true - p))
        if np.max(np.abs(g)) < 1e-14:
            return theta
        H = Xd.T @ ((w * p * (1.0 - p))[:, None] * Xd)
        theta += np.linalg.solve(H, g)
    raise RuntimeError("did not converge")


def brier_enum(w: np.ndarray, pi_true: np.ndarray, phat: np.ndarray) -> dict:
    """すべての (y, x) セルを数え上げて BS, CAL, REF, RES, UNC を求める。"""
    bs = 0.0
    for k in range(len(w)):
        bs += w[k] * pi_true[k] * (1.0 - phat[k]) ** 2
        bs += w[k] * (1.0 - pi_true[k]) * (0.0 - phat[k]) ** 2
    # phat の値ごとにグループ化して pi_c(p) = E[Y | phat=p] を計算
    cal = 0.0
    ref = 0.0
    pi_bar = float(np.sum(w * pi_true))
    res = 0.0
    for val in np.unique(phat):
        mask = phat == val
        wv = float(np.sum(w[mask]))
        pi_c = float(np.sum(w[mask] * pi_true[mask]) / wv)
        cal += wv * (val - pi_c) ** 2
        ref += wv * pi_c * (1.0 - pi_c)
        res += wv * (pi_c - pi_bar) ** 2
    unc = pi_bar * (1.0 - pi_bar)
    return {"BS": bs, "CAL": cal, "REF": ref, "RES": res, "UNC": unc}


def nb_pop(w: np.ndarray, pi_true: np.ndarray, d: np.ndarray, pt: float) -> float:
    tp = float(np.sum(w * pi_true * d))
    fp = float(np.sum(w * (1.0 - pi_true) * d))
    return tp - fp * pt / (1.0 - pt)


def check_opening_models() -> None:
    # 説明用の離散集団（4層）
    w = np.array([0.35, 0.25, 0.25, 0.15])
    pi = np.array([0.04, 0.12, 0.30, 0.60])
    p_b = pi.copy()  # モデル B: 較正が完全（中程度・強い）
    p_a1 = np.array([0.10, 0.25, 0.55, 0.85])  # モデル A1: 同じ AUC で過大予測

    auc_b = auc_discrete(w, pi, p_b)
    auc_a1 = auc_discrete(w, pi, p_a1)
    assert np.isclose(auc_b, auc_a1, atol=1e-12)

    dec_b = brier_enum(w, pi, p_b)
    dec_a1 = brier_enum(w, pi, p_a1)
    assert np.isclose(dec_b["CAL"], 0.0, atol=1e-12)
    assert dec_a1["CAL"] > 0.03
    assert np.isclose(dec_b["RES"], dec_a1["RES"], atol=1e-12)

    # 決定曲線: p_t = 0.40 と p_t = 0.70 での比較
    for pt in [0.20, 0.30, 0.40, 0.50, 0.70]:
        nb_b = nb_pop(w, pi, (p_b >= pt).astype(float), pt)
        nb_a1 = nb_pop(w, pi, (p_a1 >= pt).astype(float), pt)
        nb_all = float(np.sum(w * pi) - (1.0 - np.sum(w * pi)) * pt / (1.0 - pt))
        assert nb_b >= max(0.0, nb_all) - 1e-12
        print(f"  pt={pt:.2f}: NB_B={nb_b:+.4f}, NB_A1={nb_a1:+.4f}, NB_all={nb_all:+.4f}")

    # p_t = 0.70 で A1 は負になる（誰も治療しない NB=0 より悪い）
    assert nb_pop(w, pi, (p_a1 >= 0.70).astype(float), 0.70) < 0.0

    # 冒頭の問い用: モデル A2 は B より AUC が高いが、過大予測により p_t=0.40, 0.70 で B に負ける
    # 第4層 (w=0.15, pi=0.60) を2つに割る（w=0.075 ずつ、真のリスク 0.50 と 0.70）
    w2 = np.array([0.35, 0.25, 0.25, 0.075, 0.075])
    pi2 = np.array([0.04, 0.12, 0.30, 0.50, 0.70])
    p_b2 = np.array([0.04, 0.12, 0.30, 0.60, 0.60])  # B は第4層をまとめているが中程度に較正
    p_a2 = np.array([0.10, 0.25, 0.55, 0.78, 0.90])  # A2 は第4層を区別するので AUC が高い
    auc_b2 = auc_discrete(w2, pi2, p_b2)
    auc_a2 = auc_discrete(w2, pi2, p_a2)
    assert auc_a2 > auc_b2
    nb_b2_40 = nb_pop(w2, pi2, (p_b2 >= 0.40).astype(float), 0.40)
    nb_a2_40 = nb_pop(w2, pi2, (p_a2 >= 0.40).astype(float), 0.40)
    assert nb_b2_40 > nb_a2_40
    print(f"Opening models: prev={np.sum(w*pi):.3f}, AUC(B)={auc_b:.4f}, AUC(A1)={auc_a1:.4f}, AUC(A2)={auc_a2:.4f}")
    print(f"  BS(B)={dec_b['BS']:.4f} (CAL={dec_b['CAL']:.4f}, RES={dec_b['RES']:.4f}, UNC={dec_b['UNC']:.4f})")
    print(f"  BS(A1)={dec_a1['BS']:.4f} (CAL={dec_a1['CAL']:.4f})")
    print(f"  A2 vs B at pt=0.40: NB_B={nb_b2_40:+.4f}, NB_A2={nb_a2_40:+.4f}")


def check_calibration_hierarchy() -> None:
    # (1) 弱い較正は成り立つが中程度の較正が成り立たない反例
    w = np.array([0.25, 0.50, 0.25])
    phat = np.array([0.2, 0.5, 0.8])
    pi_true = np.array([0.3, 0.4, 0.9])
    eta = logit(phat)
    a_hat, b_hat = fit_logistic_pop(w, pi_true, eta)
    assert np.isclose(a_hat, 0.0, atol=1e-9)
    assert np.isclose(b_hat, 1.0, atol=1e-9)
    assert not np.allclose(pi_true, phat)
    assert np.isclose(np.sum(w * pi_true), np.sum(w * phat), atol=1e-12)
    print(f"Weak!=Moderate cex: a={a_hat:.2e}, b={b_hat:.6f}")

    # (2) 平均の較正は成り立つが弱い較正（傾き1）が成り立たない反例
    pi_over = np.array([0.4, 0.5, 0.6])
    a2, b2 = fit_logistic_pop(w, pi_over, eta)
    b2_exact = np.log(3.0 / 2.0) / np.log(4.0)
    assert np.isclose(a2, 0.0, atol=1e-9)
    assert np.isclose(b2, b2_exact, atol=1e-9)
    assert b2 < 1.0
    print(f"Mean!=Weak cex: a={a2:.2e}, b={b2:.6f} (exact {b2_exact:.6f})")

    # (3) 中程度の較正は成り立つが強い較正が成り立たない反例
    wx = np.array([0.25, 0.25, 0.25, 0.25])
    pix = np.array([0.1, 0.5, 0.4, 0.8])
    phx = np.array([0.3, 0.3, 0.6, 0.6])
    dec = brier_enum(wx, pix, phx)
    assert np.isclose(dec["CAL"], 0.0, atol=1e-12)
    assert not np.allclose(pix, phx)

    # (4) 平均の較正のみで calibration-in-the-large = 0 だが、自由な切片 a != 0 になりうる例
    # 非対称な例
    wa = np.array([0.5, 0.25, 0.25])
    pa = np.array([0.1, 0.4, 0.8])
    pia = np.array([0.2, 0.2, 0.8])  # E[Y] = 0.1+0.05+0.2=0.35, E[p] = 0.05+0.1+0.2=0.35
    assert np.isclose(np.sum(wa * pa), np.sum(wa * pia), atol=1e-12)
    a_citl = fit_logistic_pop(wa, pia, logit(pa), fix_slope=1.0)[0]
    a_free, b_free = fit_logistic_pop(wa, pia, logit(pa))
    assert np.isclose(a_citl, 0.0, atol=1e-9)
    assert abs(a_free) > 0.01 and abs(b_free - 1.0) > 0.01
    print(f"Mean cal CITL vs free: a_citl={a_citl:.2e}, a_free={a_free:.4f}, b_free={b_free:.4f}")


def check_auc_invariance_and_brier() -> None:
    # (2) 同じ AUC=1 で BS が 1 - pi に近づく例
    for pi in [0.5, 0.1]:
        w = np.array([1.0 - pi, pi])
        y_true = np.array([0.0, 1.0])
        for eps in [0.2, 0.05, 0.001]:
            phat = np.array([1.0 - eps, 1.0 - eps / 2.0])
            auc = auc_discrete(w, y_true, phat)
            bs = brier_enum(w, y_true, phat)["BS"]
            expected = (1.0 - pi) * (1.0 - eps) ** 2 + pi * (eps / 2.0) ** 2
            assert np.isclose(auc, 1.0, atol=1e-12)
            assert np.isclose(bs, expected, atol=1e-12)
    # 較正された Q=(0.2, 0.8) を Q^3 にすると AUC 不変だが BS が悪化
    w = np.array([0.5, 0.5])
    pi_t = np.array([0.2, 0.8])
    q = np.array([0.2, 0.8])
    q3 = q ** 3
    assert np.isclose(auc_discrete(w, pi_t, q), auc_discrete(w, pi_t, q3), atol=1e-12)
    bs_q = brier_enum(w, pi_t, q)
    bs_q3 = brier_enum(w, pi_t, q3)
    assert np.isclose(bs_q["BS"], 0.16, atol=1e-12)
    assert np.isclose(bs_q3["BS"], 0.16 + 0.5 * (0.192 ** 2 + 0.288 ** 2), atol=1e-12)
    print(f"AUC cube check: AUC={auc_discrete(w,pi_t,q):.2f}, BS(q)={bs_q['BS']:.4f}, BS(q^3)={bs_q3['BS']:.4f}")


def check_brier_decomposition_and_propriety() -> None:
    # (3) 離散の小さい例で全列挙
    w = np.array([0.2, 0.2, 0.3, 0.3])
    pi_t = np.array([0.1, 0.3, 0.5, 0.9])
    phat = np.array([0.2, 0.2, 0.6, 0.8])  # 最初の2つは同じ予測値 0.2 にまとまる
    d = brier_enum(w, pi_t, phat)
    assert np.isclose(d["BS"], d["CAL"] + d["REF"], atol=1e-12)
    assert np.isclose(d["BS"], d["CAL"] - d["RES"] + d["UNC"], atol=1e-12)
    # 別計算: 期待値で直接
    bs_direct = float(np.sum(w * (pi_t * (1.0 - phat) ** 2 + (1.0 - pi_t) * phat ** 2)))
    assert np.isclose(d["BS"], bs_direct, atol=1e-12)
    print(f"Brier enum: BS={d['BS']:.5f}, CAL={d['CAL']:.5f}, REF={d['REF']:.5f}, RES={d['RES']:.5f}, UNC={d['UNC']:.5f}")
    # strict propriety: 任意の pi と p について
    for pi_val in [0.0, 0.2, 0.5, 0.73, 1.0]:
        s_opt = pi_val * (1.0 - pi_val) ** 2 + (1.0 - pi_val) * pi_val ** 2
        for p_val in np.linspace(0.0, 1.0, 21):
            s_p = pi_val * (1.0 - p_val) ** 2 + (1.0 - pi_val) * p_val ** 2
            assert np.isclose(s_p - s_opt, (p_val - pi_val) ** 2, atol=1e-12)
            if not np.isclose(p_val, pi_val):
                assert s_p > s_opt


def check_decision_curve_optimality() -> None:
    # (4) 離散の X で全 2^4 = 16 個の決定規則を数え上げて最大を確認
    w = np.array([0.25, 0.25, 0.25, 0.25])
    pi_t = np.array([0.1, 0.2, 0.3, 0.7])
    for pt in [0.15, 0.20, 0.30, 0.50, 0.80]:
        d_star = (pi_t >= pt).astype(float)
        nb_star = nb_pop(w, pi_t, d_star, pt)
        for bits in itertools.product([0.0, 1.0], repeat=4):
            d = np.array(bits)
            nb_d = nb_pop(w, pi_t, d, pt)
            assert nb_star >= nb_d - 1e-12
            if np.isclose(nb_d, nb_star, atol=1e-12):
                # pi_t != pt の点では必ず一致する
                assert np.all(d[pi_t != pt] == d_star[pi_t != pt])
        # Treat none / Treat all より小さくならない
        nb_all = nb_pop(w, pi_t, np.ones(4), pt)
        assert nb_star >= max(0.0, nb_all) - 1e-12
    print("Decision curve optimality verified over all 16 rules for 5 thresholds (including boundary ties).")


def check_linear_optimism_and_shrinkage() -> None:
    # (5) 行列計算で 2 sigma^2 p / n を検証（モデル誤特定 mu != X beta も含む）
    X = np.array([
        [1.0, -1.0, 0.5],
        [1.0, 0.0, -1.0],
        [1.0, 1.0, 0.2],
        [1.0, 2.0, 1.5],
        [1.0, -2.0, -0.3],
        [1.0, 0.5, -0.9],
    ])
    n, p = X.shape
    assert np.linalg.matrix_rank(X) == p
    H = X @ np.linalg.inv(X.T @ X) @ X.T
    assert np.isclose(np.trace(H), p, atol=1e-12)
    assert np.allclose(H @ H, H, atol=1e-12)
    assert np.allclose(H.T, H, atol=1e-12)
    I = np.eye(n)
    mu = np.array([1.0, -0.5, 0.3, 2.0, -1.2, 0.7])  # 列空間外（誤特定）
    sigma2 = 2.25
    e_train = (np.linalg.norm((I - H) @ mu) ** 2 + sigma2 * np.trace((I - H).T @ (I - H))) / n
    e_new = (np.linalg.norm((I - H) @ mu) ** 2 + n * sigma2 + sigma2 * np.trace(H.T @ H)) / n
    assert np.isclose(e_new - e_train, 2.0 * sigma2 * p / n, atol=1e-12)
    print(f"Optimism exact matrix check: E[Err_in]-E[T]={e_new-e_train:.6f} = 2*sigma^2*p/n={2*sigma2*p/n:.6f}")

    # 1変数正規の縮小係数 s* = beta^2 / (beta^2 + sigma^2 / S_xx)
    beta, sigma2_1, sxx = 1.0, 4.0, 4.0  # var(bhat) = 1.0
    v = sigma2_1 / sxx
    sd = np.sqrt(v)
    num, _ = integrate.quad(lambda bh: beta * bh * np.exp(-0.5 * ((bh - beta) / sd) ** 2) / (np.sqrt(2 * np.pi) * sd), -20, 20)
    den, _ = integrate.quad(lambda bh: bh ** 2 * np.exp(-0.5 * ((bh - beta) / sd) ** 2) / (np.sqrt(2 * np.pi) * sd), -20, 20)
    s_star = num / den
    s_exact = beta ** 2 / (beta ** 2 + v)
    assert np.isclose(s_star, s_exact, atol=1e-10)
    assert s_star < 1.0
    print(f"1D shrinkage factor: quad={s_star:.6f}, exact={s_exact:.6f}")


def check_post_selection_optimism() -> None:
    # (6) 独立な M 個の変数から最大 AUC を選ぶ（n1=1, n0=1）
    for M in [1, 2, 5]:
        total = 0.0
        for outcomes in itertools.product([0.0, 1.0], repeat=M):
            total += max(outcomes)
        e_max = total / (2 ** M)
        assert np.isclose(e_max, 1.0 - 2.0 ** (-M), atol=1e-12)
        print(f"Post-selection AUC (n1=n0=1, M={M}): E[max]={e_max:.6f} = 1-2^(-{M})")

    # n1=2, n0=2 の全列挙 (M=1, 2, 3)
    aucs_1 = []
    for pos_idx in itertools.combinations(range(4), 2):
        # 順位 0,1,2,3 のうち pos_idx が陽性
        wins = sum(1 for i in pos_idx for j in range(4) if j not in pos_idx and i > j)
        aucs_1.append(wins / 4.0)
    assert np.isclose(np.mean(aucs_1), 0.5, atol=1e-12)
    for M in [1, 2, 3]:
        e_max2 = float(np.mean([max(comb) for comb in itertools.product(aucs_1, repeat=M)]))
        print(f"Post-selection AUC (n1=n0=2, M={M}): E[max]={e_max2:.6f}")
        if M >= 2:
            assert e_max2 > 0.5
        if M == 2:
            assert np.isclose(e_max2, 49.0 / 72.0, atol=1e-12)

    # 標準正規 Z_1, Z_2 i.i.d. の E[max(|Z_1|, |Z_2|)] = 2 / sqrt(pi)
    def pdf_max_abs(x):
        from scipy.stats import norm
        return 4.0 * (2.0 * norm.cdf(x) - 1.0) * norm.pdf(x)

    val, err = integrate.quad(lambda x: x * pdf_max_abs(x), 0.0, np.inf)
    exact = 2.0 / np.sqrt(np.pi)
    assert abs(val - exact) < 1e-10
    print(f"E[max(|Z1|,|Z2|)]: quad={val:.8f}, 2/sqrt(pi)={exact:.8f}")


def check_prevalence_shift() -> None:
    # (6) ラベルシフト: P(X|Y=y) 不変、有病率のみ 0.5 -> 0.1
    px_y1 = np.array([0.1, 0.3, 0.6])
    px_y0 = np.array([0.5, 0.4, 0.1])
    pi_old, pi_new = 0.5, 0.1
    mx_old = pi_old * px_y1 + (1.0 - pi_old) * px_y0
    mx_new = pi_new * px_y1 + (1.0 - pi_new) * px_y0
    p_old = pi_old * px_y1 / mx_old
    p_new = pi_new * px_y1 / mx_new
    shift = np.log((pi_new / (1.0 - pi_new)) / (pi_old / (1.0 - pi_old)))
    p_new_formula = expit(logit(p_old) + shift)
    assert np.allclose(p_new, p_new_formula, atol=1e-12)
    assert np.isclose(auc_discrete(mx_old, p_old, p_old), auc_discrete(mx_new, p_new, p_new), atol=1e-12)
    print(f"Label shift: delta={shift:.6f}, p_old={np.round(p_old,4)}, p_new={np.round(p_new,4)}")

    # 共変量シフト反例: P(Y=1|X) 不変、P(X) のみ変化 -> 切片のずれは 0
    px_old = np.array([0.7, 0.2, 0.1])
    px_new = np.array([0.1, 0.2, 0.7])
    p_yx = np.array([0.1, 0.4, 0.8])
    prev_o = float(np.sum(px_old * p_yx))
    prev_n = float(np.sum(px_new * p_yx))
    assert prev_o < prev_n
    a_cov = fit_logistic_pop(px_new, p_yx, logit(p_yx), fix_slope=1.0)[0]
    assert np.isclose(a_cov, 0.0, atol=1e-10)
    print(f"Covariate shift cex: prev {prev_o:.2f} -> {prev_n:.2f}, CITL={a_cov:.2e}")


def check_causal_vs_prediction() -> None:
    # (8) 線形交絡の例: U~N(0,1), A=U+eA, Y=0*A+U+eY
    # 共分散行列 (U, A, Y)
    Sigma = np.array([
        [1.0, 1.0, 1.0],
        [1.0, 2.0, 1.0],
        [1.0, 1.0, 2.0],
    ])
    assert np.all(np.linalg.eigvalsh(Sigma) > 0)
    beta_pred = Sigma[2, 1] / Sigma[1, 1]
    assert np.isclose(beta_pred, 0.5, atol=1e-12)
    # U を入れた回帰 (A, U) -> Y の係数
    beta_adj = np.linalg.solve(Sigma[:2, :2], Sigma[:2, 2])
    assert np.allclose(beta_adj, [1.0, 0.0], atol=1e-12)  # [U, A] の係数
    print(f"Causal vs pred: E[Y|A]={beta_pred:.2f}*A, E[Y|A,U]={beta_adj[1]:.2f}*A+{beta_adj[0]:.2f}*U")


def check_exercises() -> None:
    # 演習 A1: 較正の階層確認
    w = np.array([0.4, 0.2, 0.4])
    ph = np.array([0.1, 0.5, 0.9])
    pi_t = np.array([0.2, 0.5, 0.8])
    assert np.isclose(np.sum(w * ph), np.sum(w * pi_t), atol=1e-12)
    eta_a1 = logit(ph)
    score_b = float(np.sum(w * eta_a1 * (pi_t - ph)))
    assert np.isclose(score_b, -0.08 * np.log(9.0), atol=1e-12)
    a_a1, b_a1 = fit_logistic_pop(w, pi_t, eta_a1)
    assert np.isclose(a_a1, 0.0, atol=1e-12)
    assert np.isclose(b_a1, np.log(4.0) / np.log(9.0), atol=1e-12)
    # 演習 A2: 決定曲線
    # n=200, TP=30, FP=20, p_t=0.20 (n_events=40)
    nb_m = 30 / 200 - (20 / 200) * (0.2 / 0.8)
    nb_a = 40 / 200 - (160 / 200) * (0.2 / 0.8)
    assert np.isclose(nb_m, 0.125, atol=1e-12)
    assert np.isclose(nb_a, 0.0, atol=1e-12)
    # 演習 A3: ラベルシフト (0.5 -> 0.2, p_old=0.8)
    delta_a3 = np.log((0.2 / 0.8) / (0.5 / 0.5))
    p_n = expit(logit(0.8) + delta_a3)
    assert np.isclose(p_n, 0.5, atol=1e-12)
    assert np.isclose(expit(logit(0.5) + delta_a3), 0.2, atol=1e-12)
    assert np.isclose(expit(logit(0.5) - delta_a3), 0.8, atol=1e-12)
    print(f"Exercise A3: p_new={p_n:.6f} (exact 1/2!)")
    # 演習 B2: ブライアースコア分解（手計算用）
    wb = np.array([0.5, 0.25, 0.25])
    phb = np.array([0.2, 0.6, 0.6])
    pib = np.array([0.1, 0.4, 0.8])
    db = brier_enum(wb, pib, phb)
    assert np.isclose(db["BS"], 0.1700, atol=1e-12)
    assert np.isclose(db["CAL"], 0.0050, atol=1e-12)
    assert np.isclose(db["REF"], 0.1650, atol=1e-12)
    assert np.isclose(db["RES"], 0.0625, atol=1e-12)
    assert np.isclose(db["UNC"], 0.2275, atol=1e-12)
    print(f"Exercise B2: BS={db['BS']:.4f}, CAL={db['CAL']:.4f}, REF={db['REF']:.4f}, RES={db['RES']:.4f}, UNC={db['UNC']:.4f}")
    # 演習 B3: p=4, n=20, sigma^2=1, T=0.8
    err_hat = 0.8 + 2.0 * 1.0 * 4 / 20
    assert np.isclose(err_hat, 1.2, atol=1e-12)
    # 演習 C1: 較正誤差による純便益損失の上界と等号成立例
    for pt in [0.2, 0.4, 0.6, 0.8]:
        d_p = (phb >= pt).astype(float)
        nb_dp = nb_pop(wb, pib, d_p, pt)
        nb_all = nb_pop(wb, pib, np.ones(3), pt)
        bound = max(0.0, nb_all) - np.sqrt(db["CAL"]) / (1.0 - pt)
        assert nb_dp >= bound - 1e-12
    pt_eq, dlt_eq = 0.4, 0.1
    nb_eq = nb_pop(np.array([1.0]), np.array([pt_eq - dlt_eq]), np.array([1.0]), pt_eq)
    nb_all_eq = nb_pop(np.array([1.0]), np.array([pt_eq - dlt_eq]), np.array([1.0]), pt_eq)
    assert np.isclose(nb_eq, max(0.0, nb_all_eq) - dlt_eq / (1.0 - pt_eq), atol=1e-12)
    # 演習 D1: 4層モデル P, Q, R
    wd = np.array([0.30, 0.30, 0.25, 0.15])
    pid = np.array([0.05, 0.15, 0.35, 0.65])
    pp, pq, pr = pid.copy(), np.array([0.12, 0.30, 0.60, 0.88]), np.array([0.18, 0.22, 0.28, 0.35])
    assert np.isclose(np.sum(wd * pid), 0.245, atol=1e-12)
    assert np.isclose(auc_discrete(wd, pid, pp), auc_discrete(wd, pid, pq), atol=1e-12)
    assert np.isclose(auc_discrete(wd, pid, pp), auc_discrete(wd, pid, pr), atol=1e-12)
    assert np.isclose(nb_pop(wd, pid, (pq >= 0.50).astype(float), 0.50), -0.030, atol=1e-12)
    assert np.isclose(nb_pop(wd, pid, (pr >= 0.50).astype(float), 0.50), 0.0, atol=1e-12)
    # 図2のゼロ交差確認
    assert np.isclose(0.165 - 0.235 * (0.165 / 0.400) / (1.0 - 0.165 / 0.400), 0.0, atol=1e-12)
    assert np.isclose(0.090 - 0.060 * (0.600) / (1.0 - 0.600), 0.0, atol=1e-12)
    print("All exercise checks passed.")


def check_review_points() -> None:
    """独立検証の指摘で直した主張の確認。"""
    from scipy.stats import norm

    # 2段階法: 脱落なし（時刻0の1回測定）でも係数が真値1から偏る
    # b, eps ~ N(0,1), W=b+eps, lambda(t|b)=exp(b), x=E[b|W]=W/2 ~ N(0,1/2), b|x ~ N(x,1/2)
    z, wz = np.polynomial.hermite_e.hermegauss(60)
    wz = wz / wz.sum()
    x = np.sqrt(0.5) * z
    rate = np.exp(x[:, None] + np.sqrt(0.5) * z[None, :])  # (x, b)

    def score(beta: float) -> float:
        # E[x] - int_0^inf f(t) * E[x e^{beta x} S(t|x)] / E[e^{beta x} S(t|x)] dt、t=e^u で積分
        def integrand(u: float) -> float:
            t = np.exp(u)
            surv = np.exp(-t * rate) @ wz
            dens = (rate * np.exp(-t * rate)) @ wz
            risk = wz * np.exp(beta * x) * surv
            total = risk.sum()
            if total <= 0.0:
                return 0.0
            return t * float(wz @ dens) * float(risk @ x) / total

        val, _ = integrate.quad(integrand, -30.0, 12.0, limit=400)
        return float(wz @ x) - val

    beta_ts = brentq(score, 0.3, 1.2)
    assert abs(beta_ts - 0.757) < 0.002
    print(f"Two-stage limit without dropout: beta={beta_ts:.4f} (true 1)")

    # 命題: P(beta/bhat < 1) = 1/2 + Phi(-|beta|/sqrt(v))
    rng = np.random.default_rng(1)
    for beta, v in [(1.0, 1.0), (-0.5, 0.4), (2.0, 0.3)]:
        bh = rng.normal(beta, np.sqrt(v), 2_000_000)
        exact = 0.5 + norm.cdf(-abs(beta) / np.sqrt(v))
        assert abs(np.mean(beta / bh < 1.0) - exact) < 2e-3

    # U1 を外した反例（B を 1 とおく）
    gain = 0.5 * ((0.3 - 0.7 * 1.0) + (0.3 - 0.7 / 9.0))
    assert np.isclose(gain, -4.0 / 45.0)

    # 演習 D1: 治療する層の集合と純便益の符号
    wd = np.array([0.30, 0.30, 0.25, 0.15])
    pid = np.array([0.05, 0.15, 0.35, 0.65])
    models = {"P": pid, "Q": np.array([0.12, 0.30, 0.60, 0.88]), "R": np.array([0.18, 0.22, 0.28, 0.35])}
    same = {"Q": [(0.0, 0.05), (0.12, 0.15), (0.30, 0.35), (0.60, 0.65), (0.88, 1.0)],
            "R": [(0.0, 0.05), (0.22, 0.28), (0.65, 1.0)]}
    neg_q = [(0.185 / 0.40, 0.60), (0.65, 0.88)]
    for pt in np.arange(0.00025, 1.0, 0.0005):
        d = {k: (m >= pt).astype(float) for k, m in models.items()}
        nb = {k: nb_pop(wd, pid, d[k], pt) for k in models}
        nb_all = nb_pop(wd, pid, np.ones(4), pt)
        for k in ("Q", "R"):
            inside = any(lo < pt <= hi for lo, hi in same[k])
            assert np.array_equal(d[k], d["P"]) == inside
            assert nb["P"] >= nb[k] - 1e-12
        assert (nb["Q"] < -1e-12) == any(lo < pt <= hi for lo, hi in neg_q)
        assert nb["R"] >= -1e-12
        assert nb["P"] >= max(0.0, nb_all) - 1e-12
        assert (nb["P"] > max(0.0, nb_all) + 1e-12) == (0.05 < pt < 0.65)

    # モデル R の較正傾きは 1 より大きい
    a_r, b_r = fit_logistic_pop(wd, pid, logit(models["R"]))
    assert b_r > 1.0
    print(f"Model R calibration: a={a_r:.3f}, b={b_r:.3f}")


def check_exercise_c2() -> None:
    from scipy.stats import ncx2, norm
    # (a) 訓練値を1組固定し、新しい観測の2次モーメントから傾きと切片を解く
    alpha, beta, ah, bh, vx = 0.7, 0.5, 1.1, 0.8, 2.0
    gram = np.array([[1.0, ah], [ah, ah ** 2 + bh ** 2 * vx]])
    rhs = np.array([alpha, alpha * ah + beta * bh * vx])
    a, b = np.linalg.solve(gram, rhs)
    assert np.isclose(b, beta / bh) and np.isclose(a, alpha - beta / bh * ah)
    # (b) beta=0.5, v=0.25
    assert np.isclose(norm.cdf(0.0, 0.5, 0.5), 0.1587, atol=5e-5)
    assert np.isclose(norm.cdf(0.625, 0.5, 0.5) - norm.cdf(0.4, 0.5, 0.5), 0.1780, atol=5e-5)
    # (c) P(F <= 1) を非心カイ2乗分布と照合
    prev = 1.0
    for lam, val in [(1.0, 0.4772), (4.0, 0.1574)]:
        p = ncx2.cdf(1.0, 1, lam)
        assert np.isclose(p, norm.cdf(1 - np.sqrt(lam)) - norm.cdf(-1 - np.sqrt(lam)), atol=1e-10)
        assert np.isclose(p, val, atol=1e-4) and p < prev
        prev = p
    print("Exercise C2 (intercept model) verified.")


def check_tie_at_065() -> None:
    """R は p_t=0.35, 0.65 で治療する層が P と違うが、純便益は並ぶ。"""
    wd = np.array([0.30, 0.30, 0.25, 0.15])
    pid = np.array([0.05, 0.15, 0.35, 0.65])
    nb_p = nb_pop(wd, pid, (pid >= 0.65).astype(float), 0.65)
    nb_r = nb_pop(wd, pid, np.zeros(4), 0.65)
    assert np.all(np.array([0.18, 0.22, 0.28, 0.35]) < 0.65)
    assert np.isclose(nb_p, nb_r, atol=1e-12)
    pr = np.array([0.18, 0.22, 0.28, 0.35])
    for pt in (0.35, 0.65):
        dp, dr = (pid >= pt).astype(float), (pr >= pt).astype(float)
        assert not np.array_equal(dp, dr)
        assert np.isclose(nb_pop(wd, pid, dp, pt), nb_pop(wd, pid, dr, pt), atol=1e-12)


def main() -> None:
    check_opening_models()
    check_calibration_hierarchy()
    check_auc_invariance_and_brier()
    check_brier_decomposition_and_propriety()
    check_decision_curve_optimality()
    check_linear_optimism_and_shrinkage()
    check_post_selection_optimism()
    check_prevalence_shift()
    check_causal_vs_prediction()
    check_exercises()
    check_review_points()
    check_exercise_c2()
    check_tie_at_065()
    print("ALL CHECKS PASSED!")


if __name__ == "__main__":
    main()
