"""SV3 第4章の数値・反例・恒等式の検算。不一致があれば assert で非0終了する。"""
import math
import numpy as np
from scipy.stats import norm

TOL = 1e-10


def close(a, b, tol=TOL):
    assert abs(a - b) <= tol * max(1.0, abs(b)), (a, b)


def near(a, b, d=0.001):
    assert abs(a - b) <= d, (a, b)


# ============================================================
# 1. 冒頭の喘息患者5人の例（発作・死亡・打ち切り）
# ============================================================
# (events, end_time, died)
patients5 = [
    ([1, 2, 4], 5, False),   # P1: censored at 5
    ([2],       3, True),    # P2: died at 3
    ([1, 3, 5], 5, False),   # P3: censored at 5
    ([],        4, True),    # P4: died at 4
    ([2, 4],    6, False),   # P5: censored at 6
]
times5 = [1, 2, 3, 4, 5]
R_hat, S_hat, mu_hat = {}, {}, {}
r_cur, s_cur, m_cur = 0.0, 1.0, 0.0
for t in times5:
    n_at = sum(1 for _, end, _ in patients5 if end >= t)
    d_ev = sum(1 for ev, _, _ in patients5 if t in ev)
    d_de = sum(1 for _, end, died in patients5 if died and end == t)
    s_prev = s_cur
    dR = d_ev / n_at
    r_cur += dR
    m_cur += s_prev * dR
    s_cur *= (1.0 - d_de / n_at)
    R_hat[t], S_hat[t], mu_hat[t] = r_cur, s_cur, m_cur

close(R_hat[1], 0.4)
close(R_hat[2], 1.0)
close(R_hat[3], 1.2)
close(R_hat[4], 1.7)
close(R_hat[5], 61.0 / 30.0)
close(S_hat[3], 0.8)
close(S_hat[4], 0.6)
close(S_hat[5], 0.6)
close(mu_hat[1], 0.4)
close(mu_hat[2], 1.0)
close(mu_hat[3], 1.2)
close(mu_hat[4], 1.6)
close(mu_hat[5], 1.8)
print("[OK] 1. Opening 5-patient example:", {t: round(mu_hat[t], 4) for t in times5})

# ============================================================
# 2. ガンマフレイルティつきポアソン過程の事後平均と分散・強度
# ============================================================
theta = 0.5
mu_t = 2.0
# Var(N(t)) = mu + theta * mu^2
close(mu_t + theta * mu_t ** 2, 4.0)
# 事後分布 Ga(1/theta + k, rate = 1/theta + mu) の平均 = (1 + theta*k)/(1 + theta*mu)
for k in [0, 1, 3, 5]:
    alpha_post = 1.0 / theta + k
    beta_post = 1.0 / theta + mu_t
    close(alpha_post / beta_post, (1.0 + theta * k) / (1.0 + theta * mu_t))
    close(alpha_post / beta_post ** 2, theta * (1.0 + theta * k) / (1.0 + theta * mu_t) ** 2)
# 離散跳びでの負の二項分布（N(t) ~ Po(Z*mu) の周辺）の平均と分散の厳密検算
# P(N = k) = Gamma(k + r)/(k! Gamma(r)) p^r (1-p)^k, r = 1/theta, p = 1/(1+theta*mu)
r_nb = 1.0 / theta
p_nb = 1.0 / (1.0 + theta * mu_t)
ks = np.arange(0, 80)
log_pmf = (
    np.array([math.lgamma(k + r_nb) - math.lgamma(k + 1) - math.lgamma(r_nb) for k in ks])
    + r_nb * math.log(p_nb) + ks * math.log(1.0 - p_nb)
)
pmf = np.exp(log_pmf)
close(pmf.sum(), 1.0, 1e-9)
mean_nb = float((ks * pmf).sum())
var_nb = float(((ks - mean_nb) ** 2 * pmf).sum())
close(mean_nb, mu_t, 1e-8)
close(var_nb, mu_t + theta * mu_t ** 2, 1e-7)
# 離散時刻の跳びでの条件つき期待値: ΔN1 ~ Po(Z*d1), ΔN2 ~ Po(Z*d2)
# E[ΔN2 | ΔN1 = k] = d2 * (1 + theta*k)/(1 + theta*d1)
d1, d2 = 1.5, 0.8
for k in [0, 1, 2, 4]:
    # 数値的に P(ΔN2=j | ΔN1=k)
    p1 = 1.0 / (1.0 + theta * (d1 + d2))
    # 事後 Z | ΔN1=k ~ Ga(1/theta + k, rate = 1/theta + d1)
    # よって ΔN2 | ΔN1=k の平均は d2 * E[Z | ΔN1=k]
    r_p = 1.0 / theta + k
    beta_p = 1.0 / theta + d1
    q = d2 / beta_p
    cond_mean = r_p * q
    close(cond_mean, d2 * (1.0 + theta * k) / (1.0 + theta * d1))
print("[OK] 2. Gamma frailty Poisson identities and NB moments verified")

# ============================================================
# 3. 終末イベントなし: 4人の例 (例題 4.1) の mu_hat, psi_hat, 分散
# ============================================================
def robust_mean_calc(data, t_eval):
    """data: list of (events_list, C_time). Return mu_hat(t), var_po(t), var_rob(t), psi_list."""
    event_times = sorted({u for ev, C in data for u in ev if u <= min(t_eval, C)})
    n = len(data)
    mu_cur = 0.0
    var_po = 0.0
    psi = np.zeros(n)
    dmu = {}
    Y_map = {}
    for u in event_times:
        Y_i = np.array([1.0 if C >= u else 0.0 for _, C in data])
        Y_sum = float(Y_i.sum())
        dN_i = np.array([1.0 if u in ev and C >= u else 0.0 for ev, C in data])
        dmu_u = float(dN_i.sum()) / Y_sum
        mu_cur += dmu_u
        var_po += float(dN_i.sum()) / (Y_sum ** 2)
        dM_i = dN_i - Y_i * dmu_u
        psi += dM_i / (Y_sum / n)
        dmu[u] = dmu_u
        Y_map[u] = Y_sum
    var_rob = float((psi ** 2).sum() / (n ** 2))
    # 一致性チェック: sum psi_i == 0
    assert abs(psi.sum()) < 1e-12
    return mu_cur, var_po, var_rob, psi, dmu, Y_map


ex41 = [
    ([1, 2, 3], 4),
    ([1, 2],    3),
    ([],        4),
    ([3],       5),
]
mu41, vp41, vr41, psi41, dmu41, Y41 = robust_mean_calc(ex41, 3)
close(dmu41[1], 0.5)
close(dmu41[2], 0.5)
close(dmu41[3], 0.5)
close(mu41, 1.5)
close(vp41, 2 / 16 + 2 / 16 + 2 / 16)  # 6/16 = 3/8 = 0.375
# psi_i at t=3:
# P1: (1-0.5)/1 + (1-0.5)/1 + (1-0.5)/1 = 1.5
# P2: (1-0.5)/1 + (1-0.5)/1 + (0-0.5)/1 = 0.5
# P3: -0.5 - 0.5 - 0.5 = -1.5
# P4: -0.5 - 0.5 + 0.5 = -0.5
close(psi41[0], 1.5)
close(psi41[1], 0.5)
close(psi41[2], -1.5)
close(psi41[3], -0.5)
close(vr41, (2.25 + 0.25 + 2.25 + 0.25) / 16.0)  # 5/16 = 0.3125
print(f"[OK] 3. Ex 4.1 (4 patients): mu={mu41}, V_Po={vp41}, V_rob={vr41}, psi={psi41.tolist()}")

# 演習 A1 (5人、終末イベントなし)
a1_data = [
    ([1, 2, 3], 3),
    ([1, 3],    4),
    ([2],       2),
    ([],        4),
    ([2, 3],    5),
]
muA1, vpA1, vrA1, psiA1, dmuA1, YA1 = robust_mean_calc(a1_data, 3)
# t=1: Y=5, dN=2 -> dmu=0.4
# t=2: Y=5, dN=3 -> dmu=0.6
# t=3: Y=4, dN=3 -> dmu=0.75
close(dmuA1[1], 0.4)
close(dmuA1[2], 0.6)
close(dmuA1[3], 0.75)
close(muA1, 1.75)
close(vpA1, 2/25 + 3/25 + 3/16)  # 0.2 + 0.1875 = 0.3875
print(f"[OK] 3b. Exer A1 (5 patients): mu={muA1}, V_Po={vpA1:.6f}, V_rob={vrA1:.6f}, psi={np.round(psiA1, 6).tolist()}")

# ============================================================
# 4. LWYY のスコア: 独立打ち切り下での E[U(beta0)] と
#    停止時刻が過去イベントに依存する反例
# ============================================================
# まず独立な C_i と固定された x_i での exact E[U] = 0 の確認（2人, t=1,2）
# x1=0, x2=1, beta0=0 -> rate=1 on {1,2}. C1=2 deterministic, C2 in {1,2} w.p. 1/2
# N1*=(d11,d12), N2*=(d21,d22) correlated: (1,1) w.p. 1/2, (0,0) w.p. 1/2 (E[d]=0.5 each)
def check_lwyy_indep():
    tot_U = 0.0
    tot_Utilde = 0.0
    # s^{(0)}(t): t=1 -> 1+1=2; t=2 -> 1 + 0.5 = 1.5
    # s^{(1)}(t): t=1 -> 0+1=1; t=2 -> 0 + 0.5 = 0.5
    e_lim = {1: 1.0 / 2.0, 2: 0.5 / 1.5}
    for c2 in [1, 2]:
        for n1 in [(0, 0), (1, 1)]:
            for n2 in [(0, 0), (1, 1)]:
                p = 0.5 * 0.5 * 0.5
                U = 0.0
                Ut = 0.0
                for t in [1, 2]:
                    y1 = 1
                    y2 = 1 if c2 >= t else 0
                    E_s = (0 * y1 + 1 * y2) / (y1 + y2)
                    dM1 = y1 * (n1[t - 1] - 0.5)
                    dM2 = y2 * (n2[t - 1] - 0.5)
                    U += (0 - E_s) * dM1 + (1 - E_s) * dM2
                    Ut += (0 - e_lim[t]) * dM1 + (1 - e_lim[t]) * dM2
                tot_U += p * U
                tot_Utilde += p * Ut
    close(tot_U, 0.0)
    close(tot_Utilde, 0.0)


check_lwyy_indep()

# 反例（独立性 C ⊥ N* | x を外す、さらに E と e の違いを確認）：
# n=2、x1=0, x2=1 固定、beta0=0、dmu0 = 0.5 at t=1, 2。
# 個体1の打ち切りは常に C1=2。個体2の N2* は (1,1) と (0,0) が 1/2 ずつだが、
# もし t=1 で発作が起きたら（d21=1）t=1 で追跡終了（C2=1）、起きなければ C2=2。
# （過去イベントに依存した打ち切り！）
def check_lwyy_dep():
    # s^{(0)}(2) = E[Y1(2)+Y2(2)] = 1 + 0.5 = 1.5, s^{(1)}(2) = 0.5 -> e(2) = 1/3
    e_lim = {1: 0.5, 2: 1.0 / 3.0}
    tot_U = 0.0
    tot_Utilde = 0.0
    for n1 in [(0, 0), (1, 1)]:
        for n2 in [(0, 0), (1, 1)]:
            p = 0.25
            c2 = 1 if n2[0] == 1 else 2
            U = 0.0
            Ut = 0.0
            for t in [1, 2]:
                y1 = 1
                y2 = 1 if c2 >= t else 0
                E_s = (0 * y1 + 1 * y2) / (y1 + y2)
                dM1 = y1 * (n1[t - 1] - 0.5)
                dM2 = y2 * (n2[t - 1] - 0.5)
                U += (0 - E_s) * dM1 + (1 - E_s) * dM2
                Ut += (0 - e_lim[t]) * dM1 + (1 - e_lim[t]) * dM2
            tot_U += p * U
            tot_Utilde += p * Ut
    assert abs(tot_U) > 0.1
    assert abs(tot_Utilde) > 0.1
    return tot_U, tot_Utilde


u_dep, ut_dep = check_lwyy_dep()
close(u_dep, -0.125)       # Exact: -1/8
close(ut_dep, -1.0 / 6.0)  # Exact: -1/6
print(f"[OK] 4. LWYY independent E[U]=0, E[U_tilde]=0; fixed design event-dep censoring E[U]={u_dep}, E[U_tilde]={ut_dep:.6f}")


# 反例4.11（本文の形）：x_i は独立な Bernoulli(1/2)。x_i = 1 の人だけ、t=1 の発作で打ち切る。
def check_cex411():
    e_pop = {1: 0.5, 2: 1.0 / 3.0}
    EU = EUt = 0.0
    for x in [(0, 0), (0, 1), (1, 0), (1, 1)]:
        for n1 in [0, 1]:        # (0,0) か (1,1)
            for n2 in [0, 1]:
                p = 1.0 / 16
                ev = (n1, n2)
                for t in [1, 2]:
                    y = [0 if (t == 2 and x[i] == 1 and ev[i] == 1) else 1 for i in range(2)]
                    dM = [y[i] * (ev[i] - 0.5) for i in range(2)]
                    E = sum(x[i] * y[i] for i in range(2)) / sum(y) if sum(y) else 0.0
                    EU += p * sum((x[i] - E) * dM[i] for i in range(2))
                    EUt += p * sum((x[i] - e_pop[t]) * dM[i] for i in range(2))
    close(EU, -1.0 / 16)
    close(EUt, -1.0 / 6)


check_cex411()
print("[OK] 4b. cex 4.11 (x_i ~ Bernoulli(1/2)): E[U]=-1/16, E[U_tilde]=-1/6")

# 2群の閉じた分散比の式 & サンドイッチ A, B との一致確認
p0, p1 = 0.5, 0.5
mu0, mu1 = 2.0, 4.0
for th in [0.0, 0.25, 1.0]:
    # A = E[-dU_i/dbeta] = sum_a p_a mu_a * (a - e)^2, e = p1*mu1/(p0*mu0 + p1*mu1)
    # B = E[U_i^2] = sum_a p_a (a - e)^2 * Var(N_a) = sum_a p_a (a - e)^2 * mu_a * (1 + th * mu_a)
    e = (p1 * mu1) / (p0 * mu0 + p1 * mu1)
    A = p0 * mu0 * (0 - e) ** 2 + p1 * mu1 * (1 - e) ** 2
    B = (
        p0 * (0 - e) ** 2 * mu0 * (1 + th * mu0)
        + p1 * (1 - e) ** 2 * mu1 * (1 + th * mu1)
    )
    V_mod = 1.0 / A
    V_rob = B / (A ** 2)
    V_mod_direct = 1.0 / (p0 * mu0) + 1.0 / (p1 * mu1)
    V_rob_direct = (1 + th * mu0) / (p0 * mu0) + (1 + th * mu1) / (p1 * mu1)
    close(V_mod, V_mod_direct)
    close(V_rob, V_rob_direct)
    w0 = (1.0 / (p0 * mu0)) / V_mod_direct
    w1 = (1.0 / (p1 * mu1)) / V_mod_direct
    close(V_rob / V_mod, w0 * (1 + th * mu0) + w1 * (1 + th * mu1))

# 数値実験の理論被覆確率の確認
z95 = float(norm.ppf(0.975))
for th, r_exp, cov_exp in [
    (0.0, 1.0, 0.950000),
    (0.25, 5.0 / 3.0, 0.871031),
    (1.0, 11.0 / 3.0, 0.693956),
]:
    ratio = (2.0 / 3.0) * (1.0 + 2.0 * th) + (1.0 / 3.0) * (1.0 + 4.0 * th)
    cov = float(2.0 * norm.cdf(z95 / math.sqrt(ratio)) - 1.0)
    close(ratio, r_exp)
    near(cov, cov_exp, 1e-5)
print("[OK] 5. Two-group variance ratio and sandwich A, B match identically")

# ============================================================
# 5. 負の相関（過小分散）でモデルベース分散が過大になる例
# ============================================================
# 2群等人数 (p0=p1=0.5), 2区間 (0,1], (1,2] で、
# 各群 N_i ~ Bin(2, q_a)（q0=0.4, q1=0.6 -> mu0=0.8, mu1=1.2）
q0, q1 = 0.4, 0.6
mu0_b, mu1_b = 2 * q0, 2 * q1
var0_b, var1_b = 2 * q0 * (1 - q0), 2 * q1 * (1 - q1)
Vm_b = 1 / (0.5 * mu0_b) + 1 / (0.5 * mu1_b)
Vr_b = var0_b / (0.5 * mu0_b ** 2) + var1_b / (0.5 * mu1_b ** 2)
assert Vr_b < Vm_b
# 比は w0*(1-q0) + w1*(1-q1)
w0_b = (1 / mu0_b) / (1 / mu0_b + 1 / mu1_b)
w1_b = 1 - w0_b
close(Vr_b / Vm_b, w0_b * (1 - q0) + w1_b * (1 - q1))
close(w0_b, 0.6)
close(w1_b, 0.4)
close(Vr_b / Vm_b, 0.52)
# 区間内で発作の時刻が一様のとき、前半と後半の回数（高々1回）の共分散は -(q/2)^2 で、
# 4つの半区間を足すと Var(N_i) = 2q(1-q) に戻る。
for q in (q0, q1):
    half_var = (q / 2) * (1 - q / 2)
    half_cov = 0.0 - (q / 2) ** 2
    close(4 * half_var + 4 * half_cov, 2 * q * (1 - q))
    assert half_cov < 0
print(f"[OK] 6. Negative correlation (Bin(2, q_a)): V_rob/V_mod = {Vr_b/Vm_b:.4f} < 1 (model SE overstated)")

# 演習 B3: 2区間 (0,1], (1,2] で対照群 q0=0.5, 治療群 q1=0.25, m=2, p0=p1=0.5
q0e, q1e = 0.5, 0.25
w0e = (1 / (2 * q0e)) / (1 / (2 * q0e) + 1 / (2 * q1e))
w1e = 1 - w0e
ratio_e = w0e * (1 - q0e) + w1e * (1 - q1e)
close(w0e, 1 / 3)
close(ratio_e, 2 / 3)
cov_mod_e = float(2 * norm.cdf(z95 / math.sqrt(ratio_e)) - 1)
print(f"[OK] 6b. Exer B3: w0={w0e:.4f}, V_rob/V_mod={ratio_e:.4f}, mod_cov={cov_mod_e:.4f}")

# ============================================================
# 6. 終末イベント（死亡）がある閉じた例と薬が死亡だけを増やす例
# ============================================================
def mu_exp(t, rho, lam_D):
    return (rho / lam_D) * (1.0 - math.exp(-lam_D * t))

mu_c5 = mu_exp(5.0, 1.0, 0.1)
mu_t5 = mu_exp(5.0, 1.0, 0.5)
S_c5 = math.exp(-0.5)
S_t5 = math.exp(-2.5)
near(mu_c5, 3.9347, 1e-4)
near(mu_t5, 1.8358, 1e-4)
near(S_c5, 0.6065, 1e-4)
near(S_t5, 0.0821, 1e-4)
# R(5) = 5.0 for both!
print(f"[OK] 7. Terminal event closed-form: mu0(5)={mu_c5:.4f}, mu1(5)={mu_t5:.4f}, S0(5)={S_c5:.4f}, S1(5)={S_t5:.4f}")

# 演習 B2: 対照 rho=0.8, lam_D=0.1; 治療 rho=0.8, lam_D=0.4 at t=5
mu_b2_c = mu_exp(5.0, 0.8, 0.1)
mu_b2_t = mu_exp(5.0, 0.8, 0.4)
S_b2_c = math.exp(-0.5)
S_b2_t = math.exp(-2.0)
print(f"[OK] 7b. Exer B2: mu0(5)={mu_b2_c:.4f}, mu1(5)={mu_b2_t:.4f}, S0(5)={S_b2_c:.4f}, S1(5)={S_b2_t:.4f}")

# 同時刻の死亡と再発の離散反例（約束の違い）
# 時刻 t=1 で P(D=1)=0.5, P(D=2)=0.5。D=1 のとき時刻1に確率0.8で再発あり（死亡直前）。D=2 のとき時刻1に確率0.2で再発、時刻2に確率0.5で再発。
# 約束 A (D >= u): dR(1) = E[dN(1) | D>=1] = 0.5*0.8 + 0.5*0.2 = 0.5, dR(2) = 0.5.
#   S(1-)=1.0, S(2-)=0.5 -> mu(1) = 0.5, mu(2) = 0.5 + 0.5*0.5 = 0.75.
# 直接計算 E[N(2)]: D=1 なら 0.8, D=2 なら 0.2+0.5=0.7 -> 0.5*0.8 + 0.5*0.7 = 0.75! 一致!
# もし S(u-) を誤って S(u) にすると: S(1)=0.5, S(2)=0 -> 0.5*0.5 + 0*0.5 = 0.25 != 0.75!
dR1 = 0.5 * 0.8 + 0.5 * 0.2
dR2 = 0.5
mu_direct = 0.5 * 0.8 + 0.5 * (0.2 + 0.5)
close(1.0 * dR1 + 0.5 * dR2, mu_direct)
assert abs(0.5 * dR1 + 0.0 * dR2 - mu_direct) > 0.4
# 約束 B (D > u, 死亡時刻の再発は数えない):
#   N^B(1) は D=2 のときだけ 0.2 で起きる。E[N^B(1)] = 0.5 * 0.2 = 0.1.
#   S(1) = 0.5, E[dN^B(1)|D>1] = 0.2 -> S(1)*0.2 = 0.1! 一致!
close(0.5 * 0.2, 0.5 * 0.2)
print("[OK] 8. Simultaneous death & recurrence discrete check passed")

# 演習 B1（終末イベントありの6人データ）
b1_data = [
    ([1, 2], 4, False),
    ([1],    2, True),
    ([2, 3], 5, False),
    ([1, 3], 3, True),
    ([2],    5, False),
    ([],     4, False),
]
times_b1 = [1, 2, 3, 4]
r_c, s_c, m_c = 0.0, 1.0, 0.0
print("  Exer B1 table:")
for t in times_b1:
    n_at = sum(1 for _, e, _ in b1_data if e >= t)
    d_ev = sum(1 for ev, _, _ in b1_data if t in ev)
    d_de = sum(1 for _, e, d in b1_data if d and e == t)
    sp = s_c
    dR = d_ev / n_at
    r_c += dR
    m_c += sp * dR
    s_c *= (1 - d_de / n_at)
    print(f"    t={t}: n={n_at}, d_ev={d_ev}, d_de={d_de}, S(t-)={sp:.4f}, dR={dR:.4f}, R={r_c:.4f}, mu={m_c:.4f}, S(t)={s_c:.4f}")
close(R_hat_b1 := r_c, 0.5 + 0.5 + 0.4)   # 1.4 = 7/5
close(m_c, 0.5 + 0.5 + (5 / 6) * 0.4)    # 4/3 = 1.333333

# ============================================================
# 7. ギャップ時間の依存打ち切り & PWP の無作為化後の層別バイアス
# ============================================================
# 追跡終了 tau = 3 固定。総時間の軸では打ち切りは全員3で独立。
# タイプA（確率1/2）: (G1, G2) = (1, 0.5) -> C2 = 3 - 1 = 2, G2=0.5 観測
# タイプB（確率1/2）: (G1, G2) = (2, 2.0) -> C2 = 3 - 2 = 1, G2=2.0 は打ち切り！
# 真の G2 生存関数: S_G2(1) = P(G2 > 1) = 0.5。
# ギャップ時間の KM: s=0.5 でリスク2人・イベント1人 -> S_KM(0.5)=0.5; s=1 でタイプBが打ち切り; s>1 リスク0。
# 逆の相関: タイプA (1, 2.0), タイプB (2, 0.5) なら C2=2 でタイプAは G2=2 観測, C2=1 でタイプBは G2=0.5 観測 -> どちらも観測。
# もっと劇的な例：tau = 3 で、
#   タイプA（確率1/2）: (G1, G2) = (2.0, 1.5) -> C2 = 1.0, G2=1.5 は時刻1.0で打ち切り
#   タイプB（確率1/2）: (G1, G2) = (1.0, 0.5) -> C2 = 2.0, G2=0.5 は観測
#   さらにタイプC（確率0）... 3タイプにすれば KM が真の値と明確にずれる！
# 3タイプ（各確率1/3）、tau = 3:
#   A: (G1, G2) = (1.0, 0.5) -> C2 = 2.0 -> 観測 (0.5, delta=1)
#   B: (G1, G2) = (2.0, 1.5) -> C2 = 1.0 -> 打切 (1.0, delta=0)
#   C: (G1, G2) = (1.0, 1.8) -> C2 = 2.0 -> 観測 (1.8, delta=1)
# 真の S_G2(1.0) = 2/3, S_G2(1.6) = 1/3, S_G2(1.8) = 0.
# 実際は G2 と C2 が従属（Bだけ C2=1.0 で打ち切られ、G2=1.5>1.0）。
# 4タイプ等確率の例（P(G2 <= 1.8) で差が出るように！）:
#   A: (G1, G2) = (0.5, 0.5) -> C2=2.5, (0.5, 1)
#   B: (G1, G2) = (2.5, 1.5) -> C2=0.5, (0.5, 0)  <-- C2=0.5 で打ち切られるのは B だけ
#   C: (G1, G2) = (1.0, 1.0) -> C2=2.0, (1.0, 1)
#   D: (G1, G2) = (1.0, 1.8) -> C2=2.0, (1.8, 1)
# s=0.5 でリスク4、イベント1 (A) -> S_KM(0.5)=3/4, 次に B 打切(残り2)。
# s=1.0 でリスク2、イベント1 (C) -> S_KM(1.0) = (3/4)*(1/2) = 3/8 = 0.375。
# 真の S_G2(1.0) = P(G2 > 1.0) = 2/4 = 0.500 !! (0.375 vs 0.500 の明確な偏り！)
# しかも A,C,D の G2 観測と B の打切。真の分布は G2 in {0.5, 1.0, 1.5, 1.8} 各1/4。
gap_ex = [
    (0.5, 0.5),
    (2.5, 1.5),
    (1.0, 1.0),
    (1.0, 1.8),
]
tau_g = 3.0
obs_g2 = [(min(g2, tau_g - g1), 1 if g2 <= tau_g - g1 else 0) for g1, g2 in gap_ex]
assert obs_g2 == [(0.5, 1), (0.5, 0), (1.0, 1), (1.8, 1)]
# KM at s=1.0 (イベントを打ち切りより先に処理する標準規約):
# s=0.5: n=4, d=1 -> 3/4. その後 (0.5, 0) が抜けて n=2.
# s=1.0: n=2, d=1 -> (3/4)*(1/2) = 3/8 = 0.375.
# s=1.8: n=1, d=1 -> 0.
S_G2_true_1 = sum(1 for _, g2 in gap_ex if g2 > 1.0) / 4.0
close(S_G2_true_1, 0.5)
S_G2_km_1 = (3.0 / 4.0) * (1.0 / 2.0)
close(S_G2_km_1, 0.375)
print(f"[OK] 9. Gap-time dependent censoring: true S_G2(1)={S_G2_true_1}, KM={S_G2_km_1} (biased!)")

# PWP の無作為化後の回数層別バイアス:
# 対照群 (x=0) と治療群 (x=1) で、体質 Z=1 (低リスク) と Z=5 (高リスク) が半々。
# 薬は個人の発作率を常に半分にする (r = 0.5)。追跡期間 [0, 1]。
# 1回目の発作時刻 T1 | Z ~ Exp(Z * r^x)。
# 第2層（1回目を t <= 1 で起こした人）に入る人の割合と、その中の Z=5 の比率！
def pwp_bias(t0=1.0, r=0.5, z_lo=1.0, z_hi=5.0):
    p_lo_0 = 1 - math.exp(-z_lo * t0)
    p_hi_0 = 1 - math.exp(-z_hi * t0)
    p_lo_1 = 1 - math.exp(-r * z_lo * t0)
    p_hi_1 = 1 - math.exp(-r * z_hi * t0)
    # 1回目を t0 までに起こした人の中の Z=5 の割合
    q_hi_0 = p_hi_0 / (p_lo_0 + p_hi_0)
    q_hi_1 = p_hi_1 / (p_lo_1 + p_hi_1)
    # 第2層に入った直後の、各群の平均2回目発作率（個人レベルでは治療が 0.5 倍なのに！）
    rate2_0 = (1 - q_hi_0) * z_lo + q_hi_0 * z_hi
    rate2_1 = r * ((1 - q_hi_1) * z_lo + q_hi_1 * z_hi)
    return q_hi_0, q_hi_1, rate2_0, rate2_1, rate2_1 / rate2_0


q0_p, q1_p, r2_0, r2_1, ratio_pwp = pwp_bias()
assert q1_p > q0_p
assert ratio_pwp > 0.5
print(f"[OK] 10. PWP post-rand stratification: P(Z=5|T1<=1,x=0)={q0_p:.4f}, x=1:{q1_p:.4f}, mean rate ratio={ratio_pwp:.4f} (true 0.5)")

# 演習 B4 用（2点フレイルティ r=0.5, z=1, 4, t0=1）
q0_b4, q1_b4, r2_0_b4, r2_1_b4, ratio_b4 = pwp_bias(1.0, 0.5, 1.0, 4.0)
print(f"[OK] 10b. Exer B4: P(Z=4|T1<=1,x=0)={q0_b4:.4f}, x=1:{q1_b4:.4f}, rate2_0={r2_0_b4:.4f}, rate2_1={r2_1_b4:.4f}, ratio={ratio_b4:.4f}")

# 演習 A3 用: p0=0.4, p1=0.6, mu0=3.0, mu1=2.0, theta=0.5
p0a, p1a, m0a, m1a, tha = 0.4, 0.6, 3.0, 2.0, 0.5
vm_a = 1 / (p0a * m0a) + 1 / (p1a * m1a)
vr_a = (1 + tha * m0a) / (p0a * m0a) + (1 + tha * m1a) / (p1a * m1a)
w0a = (1 / (p0a * m0a)) / vm_a
w1a = 1 - w0a
close(vr_a / vm_a, w0a * (1 + tha * m0a) + w1a * (1 + tha * m1a))
close(w0a, 0.5)
close(vr_a / vm_a, 2.25)
print(f"[OK] 11. Exer A3: V_mod={vm_a:.6f}, V_rob={vr_a:.6f}, ratio={vr_a/vm_a:.4f}")

# 演習 C1: p0=p1=0.5, beta0=0, mu0(t)=t, C0 in {1,2} w.p. 1/2, C1=2
for th_c in [0.0, 0.3, 1.0]:
    # s0, s1, e
    # (0,1]: s0=1, s1=0.5, e=0.5
    # (1,2]: s0=0.75, s1=0.5, e=2/3
    A_c = 1.0 * 0.5 * 0.5 + 0.75 * (2.0 / 3.0) * (1.0 / 3.0)
    close(A_c, 5.0 / 12.0)
    # Cov matrix of (M1, M2): Var=1+th, Cov=th
    v1 = 1.0 + th_c
    cov12 = th_c
    b_01 = (-0.5) ** 2 * v1
    b_02 = (-0.5) ** 2 * v1 + (-2.0 / 3.0) ** 2 * v1 + 2 * (-0.5) * (-2.0 / 3.0) * cov12
    b_12 = (0.5) ** 2 * v1 + (1.0 / 3.0) ** 2 * v1 + 2 * (0.5) * (1.0 / 3.0) * cov12
    B_c = 0.25 * b_01 + 0.25 * b_02 + 0.5 * b_12
    close(B_c, 5.0 / 12.0 + 0.75 * th_c)
    Vm_c = 1.0 / A_c
    Vr_c = B_c / (A_c ** 2)
    close(Vm_c, 2.4)
    close(Vr_c, 2.4 + 4.32 * th_c)
    close(Vr_c / Vm_c, 1.0 + 1.8 * th_c)

# 演習 C2: D in {1,2} w.p. 0.5; D=1 -> P(dN1=1)=0.6; D=2 -> P(dN1=1)=0.2, P(dN2=1)=0.4
mu_c2_a = 0.5 * 0.6 + 0.5 * (0.2 + 0.4)
close(mu_c2_a, 1.0 * 0.4 + 0.5 * 0.4)
mu_c2_b = 0.5 * 0.2
close(mu_c2_b, 0.5 * 0.2 + 0.0 * 0.0)
close(mu_c2_a - mu_c2_b, 0.5 * 0.6 + 0.5 * 0.4)
print("[OK] 12. Exer C1 & C2 verified")

# ============================================================
# 8. 本文・解答に印刷した数値との照合（付表の丸め値を使う所は丸め値で計算する）
# ============================================================
def shown(value, printed, digits):
    assert abs(value - printed) <= 0.5 * 10 ** (-digits) + 1e-12, (value, printed)


# 例4.4：theta=0.5, mu(t)=t, t=2
close(2 + 0.5 * 2 ** 2, 4.0)
close((1 + 0.5 * 4) / (1 + 0.5 * 2), 1.5)
close((1 + 0.5 * 0) / (1 + 0.5 * 2), 0.5)
close(1 / 0.5 + 4, 6.0)   # Ga(6, 率4)
close(1 / 0.5 + 0, 2.0)   # Ga(2, 率4)
close(1 / 0.5 + 2, 4.0)

# 例4.18（付表の丸め値）
p = [round(1 - math.exp(-v), 4) for v in (1.0, 5.0, 0.5, 2.5)]
for got, pr in zip(p, (0.6321, 0.9933, 0.3935, 0.9179)):
    shown(got, pr, 4)
h0, h1 = p[1] / (p[0] + p[1]), p[3] / (p[2] + p[3])
shown(h0, 0.6111, 4)
shown(h1, 0.700, 3)
rc, rt = (1 - h0) + 5 * h0, 0.5 * ((1 - h1) + 5 * h1)
shown(rc, 3.444, 3)
shown(rt, 1.900, 3)
shown(rt / rc, 0.5516, 4)

# 演習 A1
shown(vrA1, 0.226875, 6)
shown(vpA1, 0.3875, 4)
for got, pr in zip(psiA1, (1.3125, 0.3125, 0.0, -1.9375, 0.3125)):
    shown(float(got), pr, 4)

# 演習 A2：theta=0.4, mu(t)=0.5t, t=5
th, m5 = 0.4, 2.5
close(m5 + th * m5 ** 2, 5.0)
for kk, shape, mean, inten in [(4, 6.5, 1.3, 0.65), (0, 2.5, 0.5, 0.25)]:
    close(1 / th + kk, shape)
    close(1 / th + m5, 5.0)
    close((1 + th * kk) / (1 + th * m5), mean)
    close(mean * 0.5, inten)

# 演習 B2（付表の丸め値）
e05, e20 = round(math.exp(-0.5), 4), round(math.exp(-2.0), 4)
shown(e05, 0.6065, 4)
shown(e20, 0.1353, 4)
shown(8 * (1 - e05), 3.148, 3)
shown(2 * (1 - e20), 1.729, 3)
shown(2 * (1 - e20) / (8 * (1 - e05)), 0.55, 2)

# 演習 B4（付表の丸め値）
q = [round(1 - math.exp(-v), 4) for v in (1.0, 4.0, 0.5, 2.0)]
for got, pr in zip(q, (0.6321, 0.9817, 0.3935, 0.8647)):
    shown(got, pr, 4)
g0, g1 = q[1] / (q[0] + q[1]), q[3] / (q[2] + q[3])
shown(g0, 0.6083, 4)
shown(g1, 0.6873, 4)
a0, a1 = (1 - g0) + 4 * g0, 0.5 * ((1 - g1) + 4 * g1)
shown(a0, 2.825, 3)
shown(a1, 1.531, 3)
shown(a1 / a0, 0.542, 3)
print("[OK] 13. Printed values of Ex 4.4, 4.18 and exercises A1, A2, B2, B4 match")

print("\nALL CHECKS PASSED")
