"""MB2 第2章「出生死滅過程」の数値・恒等式・反例・演習の検算。

不一致があれば assert で非0終了する。乱数は使わない（sim_ch02.py を参照）。
本文の式をそのまま写して比べるだけでなく、連立方程式の直接解、切断行列の
行列指数関数、ODE の数値積分、数値積分、零空間、最適化など別の方法で確認する。
"""
import math
from fractions import Fraction as F

import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.linalg import expm, null_space
from scipy.optimize import minimize_scalar
from scipy.special import gammaln
from scipy.stats import nbinom

n_checks = 0


def ok(cond, msg):
    global n_checks
    n_checks += 1
    assert cond, msg


def close(a, b, tol, msg):
    a_arr, b_arr = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    err = float(np.max(np.abs(a_arr - b_arr)))
    ok(err <= tol, f"{msg}: max err={err:.3e} > tol={tol:.3e}")


def make_Q(N, lam, mu):
    """状態 0..N の Q 行列（上限 N は反射: lam(N)=0）。"""
    Q = np.zeros((N + 1, N + 1))
    for n in range(N + 1):
        if n < N and lam(n) > 0:
            Q[n, n + 1] = lam(n)
        if n > 0 and mu(n) > 0:
            Q[n, n - 1] = mu(n)
        Q[n, n] = -Q[n].sum()
    return Q


# ------------------------------------------------------------------
# 1. 絶滅確率の定理（有限区間 [0,N] と極限）
# ------------------------------------------------------------------
def extinction_formula(lam, mu, m, Nmax):
    rhos = [1.0]
    for j in range(1, Nmax + 1):
        rhos.append(rhos[-1] * mu(j) / lam(j))
    A = sum(rhos[1:])
    return sum(rhos[m:]) / (1.0 + A), A


# (a) 有限区間の吸収確率を連立方程式で直接解く
N = 12
lam_f = lambda n: 1.0 + 0.3 * n
mu_f = lambda n: 0.5 + 0.1 * n * n
Q_abs = make_Q(N, lam_f, mu_f)
# 0 と N を吸収にする
Mat = Q_abs[1:N, 1:N]
rhs = -Q_abs[1:N, 0]
u_lin = np.linalg.solve(Mat, rhs)

rhos = [1.0]
for j in range(1, N):
    rhos.append(rhos[-1] * mu_f(j) / lam_f(j))
den = sum(rhos)
u_thm = np.array([sum(rhos[k:]) / den for k in range(1, N)])
close(u_lin, u_thm, 1e-12, "有限区間 [0,N] の吸収確率（連立方程式 vs 公式）")

# (b) 同じ u_lin が行列累乗 P^k (ジャンプ連鎖) でも一致すること
P_jump = np.eye(N + 1)
for n in range(1, N):
    q = lam_f(n) + mu_f(n)
    P_jump[n, n] = 0.0
    P_jump[n, n + 1] = lam_f(n) / q
    P_jump[n, n - 1] = mu_f(n) / q
Pk = np.linalg.matrix_power(P_jump, 4000)
close(Pk[1:N, 0], u_thm, 1e-10, "有限区間の吸収確率（ジャンプ連鎖の累乗 vs 公式）")

# (c) 線形出生死滅の検証値: lam=1, mu=0.6, m=1,2,3
lam, mu = 1.0, 0.6
for m in (1, 2, 3):
    p_ext, _ = extinction_formula(lambda n: lam * n, lambda n: mu * n, m, 200)
    close(p_ext, (mu / lam) ** m, 1e-12, f"線形出生死滅 絶滅確率 m={m}")
close((0.6) ** 2, 0.36, 1e-15, "設計書検証値 0.36")

# (d) 爆発しないのに A < infty となる非線形例: 演習B1 (lam_n=n, mu_n=1)
p_ext_b1_1, A_b1 = extinction_formula(lambda n: float(n), lambda n: 1.0, 1, 50)
p_ext_b1_2, _ = extinction_formula(lambda n: float(n), lambda n: 1.0, 2, 50)
p_ext_b1_3, _ = extinction_formula(lambda n: float(n), lambda n: 1.0, 3, 50)
close(A_b1, math.e - 1.0, 1e-12, "演習B1 A=e-1")
close(p_ext_b1_1, 1.0 - math.exp(-1), 1e-12, "演習B1 m=1")
close(p_ext_b1_2, 1.0 - 2.0 * math.exp(-1), 1e-12, "演習B1 m=2")
close(p_ext_b1_3, 1.0 - 2.5 * math.exp(-1), 1e-12, "演習B1 m=3")
# 切断行列の長い時刻の 0 への確率でも確認
Q_b1 = make_Q(40, lambda n: 0.0 if n == 0 else float(n), lambda n: 1.0)
Q_b1[40, :] = 0.0  # 40 も吸収
u_b1 = np.linalg.solve(Q_b1[1:40, 1:40], -Q_b1[1:40, 0])
close(u_b1[:3], [1 - math.exp(-1), 1 - 2 * math.exp(-1), 1 - 2.5 * math.exp(-1)], 1e-10, "演習B1 連立方程式")

# (e) 反例 C1: lam_n=2^n, mu_n=2^{n-1} (n>=1) -> rho_i = 2^{-i}, A=1, P_m=2^{-m}
for m in (1, 2, 3):
    p_c1, A_c1 = extinction_formula(lambda n: 2.0 ** n, lambda n: 2.0 ** (n - 1), m, 60)
    close(A_c1, 1.0, 1e-12, "C1 A=1")
    close(p_c1, 2.0 ** (-m), 1e-12, f"C1 最小過程の絶滅確率 m={m}")

# ------------------------------------------------------------------
# 2. 線形出生死滅過程の時刻 t の分布・平均・分散・条件つき分布
# ------------------------------------------------------------------
def lin_p0_q(lam, mu, t):
    if abs(lam - mu) < 1e-14:
        a = lam * t / (1.0 + lam * t)
        return a, a
    e = math.exp((lam - mu) * t)
    denom = lam * e - mu
    return mu * (e - 1.0) / denom, lam * (e - 1.0) / denom


def lin_pmf(lam, mu, t, nmax):
    p0, q = lin_p0_q(lam, mu, t)
    p = np.zeros(nmax + 1)
    p[0] = p0
    ns = np.arange(1, nmax + 1)
    p[1:] = (1.0 - p0) * (1.0 - q) * (q ** (ns - 1))
    return p


def lin_mean_var(lam, mu, t, m=1):
    mean = m * math.exp((lam - mu) * t)
    if abs(lam - mu) < 1e-14:
        var = 2.0 * m * lam * t
    else:
        e = math.exp((lam - mu) * t)
        var = m * (lam + mu) / (lam - mu) * e * (e - 1.0)
    return mean, var


def pgf_lin(s, lam, mu, t):
    p0, q = lin_p0_q(lam, mu, t)
    return p0 + (1.0 - p0) * (1.0 - q) * s / (1.0 - q * s)


for label, l, u, t, Ncut in [
    ("超臨界", 1.0, 0.6, 1.5, 120),
    ("臨界", 1.0, 1.0, 1.5, 120),
    ("亜臨界", 0.6, 1.0, 2.0, 100),
]:
    Q = make_Q(Ncut, lambda n, l=l: l * n, lambda n, u=u: u * n)
    p_expm = expm(t * Q)[1]
    p_form = lin_pmf(l, u, t, Ncut)
    close(p_expm[:40], p_form[:40], 1e-8, f"線形BD 分布 expm vs 公式 ({label})")
    close(p_form.sum(), 1.0, 1e-10, f"線形BD 確率の和 ({label})")
    # 平均・分散を公式・expm・母関数の数値微分で照合
    mean_f, var_f = lin_mean_var(l, u, t, 1)
    idx = np.arange(Ncut + 1)
    mean_e = float(p_expm @ idx)
    var_e = float(p_expm @ (idx ** 2) - mean_e ** 2)
    close(mean_e, mean_f, 1e-6, f"線形BD 平均 ({label})")
    close(var_e, var_f, 1e-4, f"線形BD 分散 ({label})")
    # 前進方程式への代入を ODE ソルバーで確認
    sol = solve_ivp(lambda tt, y: Q.T @ y, (0.0, t), np.eye(Ncut + 1)[1], rtol=1e-9, atol=1e-11)
    close(sol.y[:30, -1], p_form[:30], 1e-7, f"線形BD ODE vs 公式 ({label})")
    # 条件つき平均 = mean / (1 - p0) = 1 / (1 - q)
    p0, q = lin_p0_q(l, u, t)
    close(mean_f / (1.0 - p0), 1.0 / (1.0 - q), 1e-12, f"条件つき平均の恒等式 ({label})")
    # 母関数の PDE 残差 dG/dt - (l s - u)(s - 1) dG/ds = 0
    s_test = 0.4
    dt, ds = 1e-6, 1e-6
    dGdt = (pgf_lin(s_test, l, u, t + dt) - pgf_lin(s_test, l, u, t - dt)) / (2 * dt)
    dGds = (pgf_lin(s_test + ds, l, u, t) - pgf_lin(s_test - ds, l, u, t)) / (2 * ds)
    rhs_pde = (l * s_test - u) * (s_test - 1.0) * dGds
    close(dGdt, rhs_pde, 1e-7, f"母関数 PDE 残差 ({label})")
    # m=3 の場合（独立な和 = 畳み込み）
    p3_expm = expm(t * Q)[3]
    p3_conv = np.convolve(np.convolve(p_form, p_form), p_form)[:Ncut + 1]
    close(p3_expm[:40], p3_conv[:40], 1e-7, f"線形BD m=3 畳み込み ({label})")
    m3, v3 = lin_mean_var(l, u, t, 3)
    close(3 * mean_f, m3, 1e-12, f"m=3 平均 ({label})")
    close(3 * var_f, v3, 1e-12, f"m=3 分散 ({label})")

# 分数形の母関数一致確認
for l, u, t in [(1.0, 0.6, 1.3), (0.6, 1.0, 2.1)]:
    for s in (0.0, 0.3, 0.7, -0.5):
        e = math.exp(-(l - u) * t)
        g_frac = (u * (s - 1) - (l * s - u) * e) / (l * (s - 1) - (l * s - u) * e)
        close(g_frac, pgf_lin(s, l, u, t), 1e-12, "母関数の2つの表現")

# 生存条件つき平均の t=0 での傾き = lam
l, u = 1.0, 0.6
dt = 1e-7
s0_slope = (1.0 / (1.0 - lin_p0_q(l, u, dt)[1]) - 1.0) / dt
close(s0_slope, l, 1e-5, "生存条件つき平均の t=0 傾き = lambda")

# ------------------------------------------------------------------
# 3. 絶滅時刻の平均（p0(t) の積分、定理10.2 の二重和、行列逆）
# ------------------------------------------------------------------
def exact_mean_ext_time_sum(lam, mu, m, jmax=2000):
    """定理10.2(b) の D_k の和（線形モデル）。"""
    total = 0.0
    for k in range(1, m + 1):
        Dk = 0.0
        for j in range(k, jmax + 1):
            term = (1.0 / (mu * j)) * ((lam / mu) ** (j - k))
            Dk += term
        total += Dk
    return total


for l, u in [(0.6, 1.0), (0.5, 1.0), (0.9, 1.0)]:
    t_form = -(1.0 / l) * math.log(1.0 - l / u)
    t_int, _ = quad(lambda s: 1.0 - lin_p0_q(l, u, s)[0], 0.0, np.inf, limit=200)
    t_sum = exact_mean_ext_time_sum(l, u, 1, jmax=2000)
    close(t_int, t_form, 1e-9, f"E1[T0] 積分 vs 公式 (l={l}, u={u})")
    close(t_sum, t_form, 1e-9, f"E1[T0] 定理10.2 二重和 vs 公式 (l={l}, u={u})")
    # 切断行列 (-Q_C)^{-1} 1 でも確認（lam=0.9 は少し大きい N）
    Ncut = 250 if l == 0.9 else 80
    Q = make_Q(Ncut, lambda n, l=l: l * n, lambda n, u=u: u * n)
    h = np.linalg.solve(-Q[1:, 1:], np.ones(Ncut))
    close(h[0], t_form, 1e-4, f"E1[T0] 吸収行列の逆 vs 公式 (l={l}, u={u})")

# m=2 の E_2[T_0] = 1 - (1 - p0(t))^2 の積分と定理10.2
l, u = 0.6, 1.0
t2_int, _ = quad(lambda s: 1.0 - lin_p0_q(l, u, s)[0] ** 2, 0.0, np.inf, limit=200)
t2_sum = exact_mean_ext_time_sum(l, u, 2, jmax=2000)
close(t2_int, t2_sum, 1e-9, "E2[T0] 積分 vs 定理10.2 二重和")

# ------------------------------------------------------------------
# 4. 移入つき線形出生死滅の定常分布（負の二項分布）
# ------------------------------------------------------------------
nu, l, u = 2.0, 0.5, 1.0
r = l / u
alpha = nu / l
Ncut = 60
Q_imm = make_Q(Ncut, lambda n: nu + l * n, lambda n: u * n)
ns = null_space(Q_imm.T)
ok(ns.shape[1] == 1, "移入つき定常分布の零空間は1次元")
pi_ns = ns[:, 0] / ns[:, 0].sum()
xs = np.arange(Ncut + 1)
pi_nb = nbinom.pmf(xs, alpha, 1.0 - r)
close(pi_ns, pi_nb, 1e-10, "移入つき定常分布 零空間 vs NB")
# 負の二項分布の平均・分散・p(0)
close(pi_nb @ xs, nu / (u - l), 1e-10, "NB 平均")
close(pi_nb @ (xs ** 2) - (pi_nb @ xs) ** 2, nu * u / (u - l) ** 2, 1e-8, "NB 分散")
close(pi_nb[0], (1.0 - r) ** alpha, 1e-12, "NB P(0)")
# 詳細釣り合いの直接確認
for n in range(Ncut):
    close(pi_nb[n] * (nu + l * n), pi_nb[n + 1] * u * (n + 1), 1e-12, f"詳細釣り合い n={n}")

# ------------------------------------------------------------------
# 5. 無限状態の準定常分布（線形亜臨界 lam < mu）
# ------------------------------------------------------------------
def qsd_coeffs(r, gamma, K):
    """g(s) = 1 - ((1-s)/(1-rs))^gamma の s^0..s^K の係数を厳密な漸化式で計算。"""
    # h(s) = (1-s)^gamma (1-rs)^(-gamma) の係数:
    # h'(s) = h(s) * (-gamma/(1-s) + r*gamma/(1-rs))
    # => (1-s)(1-rs) h'(s) = gamma(r-1) h(s)
    # => (1 - (1+r)s + rs^2) h'(s) = gamma(r-1) h(s)
    h = np.zeros(K + 1)
    h[0] = 1.0
    for n in range(K):
        # 係数 s^n: (n+1)h[n+1] - (1+r) n h[n] + r (n-1) h[n-1] = gamma(r-1) h[n]
        prev = r * (n - 1) * h[n - 1] if n >= 1 else 0.0
        h[n + 1] = ((gamma * (r - 1.0) + (1.0 + r) * n) * h[n] - prev) / (n + 1)
    a = -h
    a[0] = 0.0
    return a


l, u = 0.5, 1.0
r = l / u
for gamma in (0.2, 0.5, 0.9, 1.0):
    a = qsd_coeffs(r, gamma, 80)
    ok(np.all(a[1:] >= -1e-15), f"QSD 係数が非負 (gamma={gamma})")
    theta = gamma * (u - l)
    # alpha Q_C = -theta alpha の確認（n=1..40）
    for n in range(1, 40):
        lhs = l * (n - 1) * a[n - 1] - (l + u) * n * a[n] + u * (n + 1) * a[n + 1]
        close(lhs, -theta * a[n], 1e-12, f"alpha Q_C = -theta alpha (gamma={gamma}, n={n})")
    # theta = mu * a[1]
    close(u * a[1], theta, 1e-12, f"theta = mu * alpha_1 (gamma={gamma})")
    # 準定常性 P_alpha(X_t=n | T>t) = alpha_n を母関数の合成で数値確認
    for t in (0.5, 2.0):
        s_grid = np.linspace(0.0, 0.8, 5)
        for s in s_grid:
            G1 = pgf_lin(s, l, u, t)
            g_G1 = 1.0 - ((1.0 - G1) / (1.0 - r * G1)) ** gamma
            g_s = 1.0 - ((1.0 - s) / (1.0 - r * s)) ** gamma
            rhs = (1.0 - math.exp(-theta * t)) + math.exp(-theta * t) * g_s
            close(g_G1, rhs, 1e-12, f"準定常性の恒等式 (gamma={gamma}, t={t}, s={s})")

# gamma > 1 では負の係数が出ることを確認（gamma=1.5 は高次で、gamma=4 は s^2 で負）
a_bad_4 = qsd_coeffs(r, 4.0, 20)
ok(a_bad_4[2] < 0, "gamma=4 で alpha_2 < 0")
a_bad_15 = qsd_coeffs(r, 1.5, 50)
ok(np.any(a_bad_15[1:] < 0), "gamma=1.5 でもどこかの alpha_n < 0")

# ------------------------------------------------------------------
# 6. 連続観測の最尤推定（最適化との一致）
# ------------------------------------------------------------------
Np, Nm, I = 7.0, 5.0, 10.0
neg_ll_lam = lambda x: -(Np * math.log(x) - x * I)
res = minimize_scalar(neg_ll_lam, bounds=(1e-4, 10.0), method="bounded", options={"xatol": 1e-10})
close(res.x, Np / I, 1e-6, "MLE lambda 数値最適化")
neg_ll_mu = lambda x: -(Nm * math.log(x) - x * I)
res2 = minimize_scalar(neg_ll_mu, bounds=(1e-4, 10.0), method="bounded", options={"xatol": 1e-10})
close(res2.x, Nm / I, 1e-6, "MLE mu 数値最適化")

# ------------------------------------------------------------------
# 7. SIS モデル（定理10.2, 定理10.15, 定理10.16, 系10.17）
# ------------------------------------------------------------------
def sis_exact_stats(N, R0):
    lam_s = lambda n: R0 * n * (1.0 - n / N)
    mu_s = lambda n: float(n)
    # 定理10.2(b) の D_k
    D = np.zeros(N + 1)
    for k in range(N, 0, -1):
        D[k] = 1.0 / mu_s(k) + (lam_s(k) / mu_s(k)) * (D[k + 1] if k < N else 0.0)
    h = np.cumsum(D)  # h[m] = E_m[T_0]
    Q = make_Q(N, lam_s, mu_s)
    QC = Q[1:, 1:]
    # 別の方法: (-QC)^{-1} 1 = h[1:]
    h_inv = np.linalg.solve(-QC, np.ones(N))
    close(h[1:], h_inv, 1e-8 * max(1.0, float(np.max(h[1:]))), f"SIS N={N} 二重和 vs 行列逆")
    # 準定常分布（定理10.15）
    eigvals, eigvecs = np.linalg.eig(QC.T)
    idx_max = int(np.argmax(eigvals.real))
    theta = float(-eigvals[idx_max].real)
    qsd = eigvecs[:, idx_max].real
    qsd = qsd / qsd.sum()
    ok(np.all(qsd > 0), f"SIS N={N} QSD 正値性")
    close(1.0 / theta, float(qsd @ h[1:]), 1e-9 * max(1.0, 1.0 / theta), f"SIS N={N} 1/theta = E_qsd[T0]")
    ok(h[1] <= 1.0 / theta <= h[N], f"SIS N={N} 定理10.16 h1 <= 1/theta <= hN")
    return h, theta, qsd


S0_sis = math.log(2.0) - 0.5
for N_s in (10, 16, 20, 40):
    h_s, th_s, qsd_s = sis_exact_stats(N_s, 2.0)
    print(f"SIS(R0=2, N={N_s}): h1={h_s[1]:.3f}, h[N/2]={h_s[N_s//2]:.3f}, 1/theta={1/th_s:.3f}, hN={h_s[N_s]:.3f}, log(1/theta)/N={math.log(1/th_s)/N_s:.4f}")
print(f"SIS S0 = {S0_sis:.5f}")

# ------------------------------------------------------------------
# 8. 演習の全問の数値検算
# ------------------------------------------------------------------
# A1: lam=0.8, mu=0.6
r_a1 = F(6, 8)
close(float(r_a1), 0.75, 1e-15, "A1 m=1")
close(float(r_a1 ** 2), 9 / 16, 1e-15, "A1 m=2")
close(float(r_a1 ** 3), 27 / 64, 1e-15, "A1 m=3")
ok(r_a1 ** 4 >= F(1, 4) and r_a1 ** 5 < F(1, 4), "A1 最小の m は 5")

# A2: (1) lam=mu=2, t=1.5; (2) lam=1, mu=2, t=1
p0_a21, _ = lin_p0_q(2.0, 2.0, 1.5)
close(p0_a21, 0.75, 1e-12, "A2(1) p0")
close(lin_mean_var(2.0, 2.0, 1.5)[0], 1.0, 1e-12, "A2(1) mean")
close(lin_mean_var(2.0, 2.0, 1.5)[1], 6.0, 1e-12, "A2(1) var")
close(1.0 / (1.0 - p0_a21), 4.0, 1e-12, "A2(1) cond mean")
p0_a22, _ = lin_p0_q(1.0, 2.0, 1.0)
close(p0_a22, 2.0 * (1.0 - math.exp(-1)) / (2.0 - math.exp(-1)), 1e-12, "A2(2) p0")
close(lin_mean_var(1.0, 2.0, 1.0)[0], math.exp(-1), 1e-12, "A2(2) mean")
# 付表 e^{-1}=0.3679 での丸め値
close(2.0 * (1.0 - 0.3679) / (2.0 - 0.3679), 0.7746, 5e-5, "A2(2) 付表値")

# A3: lam=0.5, mu=1 -> 2 log 2; lam=0.9, mu=1 -> (10/9) log 10
close(-(1 / 0.5) * math.log(1 - 0.5), 2 * math.log(2), 1e-12, "A3 (1)")
close(2 * 0.6931, 1.3862, 1e-4, "A3 (1) 付表値")
close(-(1 / 0.9) * math.log(1 - 0.9), (10 / 9) * math.log(10), 1e-12, "A3 (2)")
close((10 / 9) * 2.3026, 2.5584, 5e-4, "A3 (2) 付表値")

# A4: nu=2, lam=0.5, mu=1 -> NB(4, 1/2), mean=4, var=8, P(0)=1/16
close(2.0 / 0.5, 4.0, 1e-12, "A4 alpha")
close(2.0 / (1.0 - 0.5), 4.0, 1e-12, "A4 mean")
close(2.0 * 1.0 / (1.0 - 0.5) ** 2, 8.0, 1e-12, "A4 var")
close(nbinom.pmf(0, 4, 0.5), 1 / 16, 1e-12, "A4 P(0)")

# B2: 吸収ありランダムウォーク lam_n=lam, mu_n=mu (n>=1)
l_b2, u_b2 = 0.6, 1.0
Q_b2 = make_Q(100, lambda n: 0.0 if n == 0 else l_b2, lambda n: u_b2)
h_b2 = np.linalg.solve(-Q_b2[1:, 1:], np.ones(100))
close(h_b2[:5], np.arange(1, 6) / (u_b2 - l_b2), 1e-8, "B2 E_m[T0]=m/(mu-lam)")

# B3: 線形亜臨界 (lam=0.5, mu=1) の E[X] under alpha^(gamma): gamma=1 で 2、gamma<1 で inf
a_b3 = qsd_coeffs(0.5, 1.0, 60)
close(np.arange(1, 61) @ a_b3[1:], 1.0 / (1.0 - 0.5), 1e-10, "B3 gamma=1 平均=2")
a_b3_half = qsd_coeffs(0.5, 0.5, 200)
# 部分和が発散傾向にある（m=200 でも増え続ける）ことを確認
s100 = float(np.arange(1, 101) @ a_b3_half[1:101])
s200 = float(np.arange(1, 201) @ a_b3_half[1:201])
ok(s200 > s100 + 0.5, f"B3 gamma=0.5 平均が発散傾向 ({s100:.2f} -> {s200:.2f})")

# B4: データ1: N+=4, N-=6, I=8 -> (0.5, 0.75)
close(4 / 8, 0.5, 1e-15, "B4 lam_hat")
close(6 / 8, 0.75, 1e-15, "B4 mu_hat")
# 生存者バイアス: lam=1, mu=0.6 -> 2.5 倍; lam=1.1, mu=1.0 -> 11 倍
close(1.0 / (1.0 - 0.6), 2.5, 1e-12, "生存者バイアス 2.5倍")
close(1.1 / (1.1 - 1.0), 11.0, 1e-12, "生存者バイアス 11倍")
# B4: t=2, lam=1, mu=0.6 の生存者平均 / 無条件平均
close(1.0 / (1.0 - lin_p0_q(1.0, 0.6, 2.0)[0]), (1.0 - 0.6 * math.exp(-0.8)) / (1.0 - 0.6), 1e-12, "B4 バイアス比")

# B5: N=2, lam_1=2, mu_1=1, mu_2=2, lam_0=nu
for nu_b5 in (1e-2, 1e-4, 1e-6):
    Q_b5 = make_Q(2, lambda n, v=nu_b5: v if n == 0 else (2.0 if n == 1 else 0.0), lambda n: float(n))
    ns5 = null_space(Q_b5.T)
    pi5 = ns5[:, 0] / ns5[:, 0].sum()
    cond5 = pi5[1:] / pi5[1:].sum()
    close(cond5, [0.5, 0.5], 1e-12, f"B5 条件つき定常分布 (nu={nu_b5})")
    ok(pi5[0] > 1.0 - 5 * nu_b5, f"B5 nu->0 で delta_0 (nu={nu_b5})")
_, th_b5, qsd_b5 = sis_exact_stats(2, 3.0)  # lam_1 = 3*1*(1/2)=1.5... wait use exact matrix
QC_b5 = np.array([[-3.0, 2.0], [2.0, -2.0]])
ev, evec = np.linalg.eig(QC_b5.T)
ix = int(np.argmax(ev.real))
qsd_b5 = evec[:, ix].real
qsd_b5 = qsd_b5 / qsd_b5.sum()
th_b5_exact = (5.0 - math.sqrt(17.0)) / 2.0
close(-ev[ix].real, th_b5_exact, 1e-12, "B5 QSD 固有値")
close(qsd_b5[1] / qsd_b5[0], (1.0 + math.sqrt(17.0)) / 4.0, 1e-12, "B5 QSD 比")
ok(abs(qsd_b5[0] - 0.5) > 0.05, "B5 QSD と反射定常分布は一致しない")

# C2: 生存者バイアスで初期傾きが lam、E[I(T)] の計算
l_c2, u_c2, m_c2, T_c2 = 1.0, 0.6, 2, 1.5
EI_form = m_c2 * (math.exp((l_c2 - u_c2) * T_c2) - 1.0) / (l_c2 - u_c2)
EI_int, _ = quad(lambda s: m_c2 * math.exp((l_c2 - u_c2) * s), 0.0, T_c2)
close(EI_form, EI_int, 1e-12, "C2 E[I(T)]")

# 例題2.1（付表 e^{-1}=0.3679）と B1（小数第3位まで）
close(1 - 0.3679, 0.6321, 1e-12, "例題2.1 m=1")
close(1 - 2 * 0.3679, 0.2642, 1e-12, "例題2.1 m=2")
for m_b1, ans_b1 in [(1, 0.632), (2, 0.264), (3, 0.080)]:
    c_b1 = sum(1.0 / math.factorial(i) for i in range(m_b1))
    close(round(1 - c_b1 * 0.3679, 3), ans_b1, 1e-12, f"B1 付表値 m={m_b1}")
    close(round(1 - c_b1 * math.exp(-1), 3), ans_b1, 1e-12, f"B1 真値の丸め m={m_b1}")
# A3 は小数第3位まで
close([round(2 * 0.6931, 3), round(10 / 9 * 2.3026, 3)], [round(2 * math.log(2), 3), round(10 / 9 * math.log(10), 3)], 1e-12, "A3 第3位")
# 例題2.2: t=2
p0_r1 = lin_p0_q(1.0, 0.6, 2.0)[0]
close(round(p0_r1, 4), 0.4524, 1e-12, "例題2.2(1) p0")
close(round(math.exp(0.8), 4), 2.2255, 1e-12, "例題2.2(1) 全体の平均")
close(round(math.exp(0.8) / (1 - p0_r1), 3), 4.064, 1e-12, "例題2.2(1) 生存者の平均")
close(round(1 / (1 - p0_r1), 2), 1.83, 1e-12, "例題2.2(1) 倍率")
p0_r2 = lin_p0_q(1.0, 1.0, 2.0)[0]
close([p0_r2, lin_mean_var(1.0, 1.0, 2.0)[0], 1 / (1 - p0_r2)], [2 / 3, 1.0, 3.0], 1e-12, "例題2.2(2)")

# 小流行の確率（閾値 K）: R0=1.001, I0=10, K=20
q_sm = 1 / 1.001
val_sm = (q_sm ** 10 - q_sm ** 20) / (1 - q_sm ** 20)
close([round(val_sm, 2), round(q_sm ** 10, 2)], [0.50, 0.99], 1e-12, "小流行 K=20")
Om = 10 ** 7
rho_sm = [1.0]
for j in range(1, 20):
    rho_sm.append(rho_sm[-1] / (1.001 * (1 - j / Om)))
close(sum(rho_sm[10:]) / sum(rho_sm), val_sm, 1e-4, "小流行 SIS の Omega 大")

# 平均絶滅時間の有限区間の傾き
close(round((math.log(94.35) - math.log(12.85)) / 12, 3), 0.166, 1e-12, "SIS 傾き")


# D1: 確率ロジスティックの切断（r=2, d=1, K=10）
def d1_trunc(N, r=2.0, d=1.0, K=10.0):
    lam_d = [0.0] + [r * n for n in range(1, N)] + [0.0]
    mu_d = [0.0] + [d * n + r / K * n * (n - 1) for n in range(1, N + 1)]
    A_sym = np.zeros((N, N))
    for n in range(1, N + 1):
        A_sym[n - 1, n - 1] = lam_d[n] + mu_d[n]
        if n < N:
            A_sym[n - 1, n] = A_sym[n, n - 1] = -math.sqrt(lam_d[n] * mu_d[n + 1])
    w, v = np.linalg.eigh(A_sym)
    logk = [-math.log(mu_d[1])]
    for n in range(1, N):
        logk.append(logk[-1] + math.log(lam_d[n] / mu_d[n + 1]))
    qsd_d = np.abs(v[:, 0]) * np.exp(0.5 * np.array(logk))
    return float(w[0]), qsd_d / qsd_d.sum(), mu_d[1]


res_d1 = {N: d1_trunc(N) for N in (15, 20, 25, 30, 50)}
ths = [res_d1[N][0] for N in (15, 20, 25, 30, 50)]
ok(all(a >= b - 1e-12 for a, b in zip(ths, ths[1:])) and ths[-1] > 0, f"D1 theta_N は非増加で正 {ths}")
tvs = [0.5 * np.abs(np.pad(res_d1[N][1], (0, 50 - N)) - res_d1[50][1]).sum() for N in (15, 20, 25, 30)]
ok(all(a >= b - 1e-12 for a, b in zip(tvs, tvs[1:])) and tvs[-1] < 1e-6, f"D1 全変動距離の減少 {tvs}")
close(res_d1[50][2] * res_d1[50][1][0], res_d1[50][0], 1e-9, "D1 mu_1 alpha_1 = theta")
print("D1 theta_N:", ths, "TV:", tvs)

# 2.7.2(1): K/Omega が小さくても K が平衡水準を超えると線形近似は成り立たない
_R0, _Om, _K, _I0 = 1.001, 10**6, 10**4, 1000
_logrho = np.concatenate(([0.0], np.cumsum(-math.log(_R0) - np.log1p(-np.arange(1, _K) / _Om))))
_w = np.exp(_logrho - _logrho.max())
ok(_w[_I0:].sum() / _w.sum() > 0.999, "小流行の反例: 有限区間の値はほぼ1")
close(_R0 ** (-_I0), 0.368, 1e-3, "小流行の反例: q^I0")

print(f"OK: {n_checks} checks passed")
