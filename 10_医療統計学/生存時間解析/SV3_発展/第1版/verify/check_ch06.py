"""SV3 第6章の数値・有限の反例・恒等式の検算。失敗すれば非0で終わる。"""
import math
from fractions import Fraction as Q
from itertools import product

import numpy as np

trap = getattr(np, "trapezoid", None) or np.trapz
exp, log, sqrt = math.exp, math.log, math.sqrt


def near(x, y, tol=1e-9, msg=""):
    assert abs(x - y) <= tol, f"{msg}: {x} vs {y} (diff={abs(x-y)})"


# ============================================================
# 1. 冒頭の8人の人工データ（単位：月、タイなし）
#    (id, R (None=∞), T_obs, delta)
# ============================================================
DATA8 = [
    (1, None, 2, 1),
    (2, None, 4, 1),
    (3, None, 5, 0),
    (4, None, 7, 1),
    (5, 1, 6, 1),
    (6, 2, 8, 1),
    (7, 5, 10, 1),
    (8, 2, 11, 0),
]


def km_exact(rows):
    """rows: (t_obs, delta). Returns dict {t_j: (n_j, d_j, S(t_j))}."""
    s = Q(1)
    out = {}
    for u in sorted({t for t, d in rows if d == 1}):
        n = sum(1 for t, _ in rows if t >= u)
        ev = sum(1 for t, d in rows if t == u and d == 1)
        s *= Q(n - ev, n)
        out[u] = (n, ev, s)
    return out


# 誤った固定群分け（一度でも奏効したか: R < inf）
naive_r = km_exact([(t, d) for _, R, t, d in DATA8 if R is not None])
naive_nr = km_exact([(t, d) for _, R, t, d in DATA8 if R is None])
assert naive_r == {6: (4, 1, Q(3, 4)), 8: (3, 1, Q(1, 2)), 10: (2, 1, Q(1, 4))}
assert naive_nr == {2: (4, 1, Q(3, 4)), 4: (3, 1, Q(1, 2)), 7: (1, 1, Q(0, 1))}

# ランドマーク s=3（T_obs > 3、群は R <= 3）
lm3_r = km_exact([(t, d) for _, R, t, d in DATA8 if t > 3 and R is not None and R <= 3])
lm3_nr = km_exact([(t, d) for _, R, t, d in DATA8 if t > 3 and not (R is not None and R <= 3)])
assert lm3_r == {6: (3, 1, Q(2, 3)), 8: (2, 1, Q(1, 3))}
assert lm3_nr == {4: (4, 1, Q(3, 4)), 7: (2, 1, Q(3, 8)), 10: (1, 1, Q(0, 1))}

# ランドマーク s=3 で後の情報 R < inf を誤って使った場合（反例6.5の8人版）
lm3_bad_r = km_exact([(t, d) for _, R, t, d in DATA8 if t > 3 and R is not None])
lm3_bad_nr = km_exact([(t, d) for _, R, t, d in DATA8 if t > 3 and R is None])
assert lm3_bad_r == {6: (4, 1, Q(3, 4)), 8: (3, 1, Q(1, 2)), 10: (2, 1, Q(1, 4))}
assert lm3_bad_nr == {4: (3, 1, Q(2, 3)), 7: (1, 1, Q(0, 1))}


# マンテル・バイアー検定（タイなし・あり両対応）
def mantel_byar_exact(data):
    """data: (id, R or None, T_obs, delta). Predictable Z_i(t-) = 1{R_i < t}."""
    times = sorted({t for _, _, t, d in data if d == 1})
    rows = []
    U, V, V_breslow = Q(0), Q(0), Q(0)
    for u in times:
        risk = [(i, R, t, d) for i, R, t, d in data if t >= u]
        n = len(risk)
        n1 = sum(1 for _, R, _, _ in risk if R is not None and R < u)
        n0 = n - n1
        d = sum(1 for _, _, t, ev in risk if t == u and ev == 1)
        d1 = sum(1 for _, R, t, ev in risk if t == u and ev == 1 and R is not None and R < u)
        uj = Q(d1) - Q(n1 * d, n)
        vj = Q(n1 * n0 * d * (n - d), n * n * (n - 1)) if n > 1 else Q(0)
        vb = Q(n1 * n0 * d, n * n)
        U += uj
        V += vj
        V_breslow += vb
        rows.append((u, n, n1, n0, d, d1, uj, vj, vb))
    return rows, U, V, V_breslow


mb_rows, U_mb, V_mb, V_br = mantel_byar_exact(DATA8)
assert U_mb == Q(-309, 280), U_mb
assert V_mb == Q(55019, 78400), V_mb
assert V_mb == V_br  # タイなしなので完全一致
near(float(U_mb), -1.1035714286, 1e-6)
near(float(V_mb), 0.7017729592, 1e-6)
assert U_mb * U_mb / V_mb == Q(95481, 55019)
Q_mb = float(U_mb * U_mb / V_mb)
near(Q_mb, 1.7354186735, 1e-6)

# タイなし部分尤度スコアとの数値微分一致確認
def cox_td_loglik(beta, data):
    """Z_i(t-) = 1{R_i < t}, ties handled by Breslow."""
    ll = 0.0
    for u in sorted({t for _, _, t, d in data if d == 1}):
        risk = [(R, t, d) for _, R, t, d in data if t >= u]
        n1 = sum(1 for R, _, _ in risk if R is not None and R < u)
        n0 = len(risk) - n1
        d = sum(1 for _, t, ev in risk if t == u and ev == 1)
        d1 = sum(1 for R, t, ev in risk if t == u and ev == 1 and R is not None and R < u)
        ll += beta * d1 - d * log(n1 * exp(beta) + n0)
    return ll


eps = 1e-5
fd_score = (cox_td_loglik(eps, DATA8) - cox_td_loglik(-eps, DATA8)) / (2 * eps)
fd_info = -(cox_td_loglik(eps, DATA8) - 2 * cox_td_loglik(0.0, DATA8) + cox_td_loglik(-eps, DATA8)) / (eps ** 2)
near(fd_score, float(U_mb), 1e-6, "score")
near(fd_info, float(V_mb), 1e-4, "info")

# サイモン・マクッチ推定量（DATA8）
def simon_makuch_exact(data, s=0):
    times = sorted({t for _, _, t, d in data if d == 1})
    s0, s1 = Q(1), Q(1)
    out = []
    for u in times:
        risk = [(R, t, d) for _, R, t, d in data if t >= u]
        n1 = sum(1 for R, _, _ in risk if R is not None and R < u)
        n0 = len(risk) - n1
        d1 = sum(1 for R, t, ev in risk if t == u and ev == 1 and R is not None and R < u)
        d0 = sum(1 for R, t, ev in risk if t == u and ev == 1) - d1
        if d0 > 0:
            s0 *= Q(n0 - d0, n0)
        if u > s and d1 > 0:
            s1 *= Q(n1 - d1, n1)
        out.append((u, n0, d0, s0, n1, d1, s1))
    return out


sm8 = simon_makuch_exact(DATA8, s=0)
assert [(u, s0, s1) for u, _, _, s0, _, _, s1 in sm8] == [
    (2, Q(6, 7), Q(1, 1)),
    (4, Q(9, 14), Q(1, 1)),
    (6, Q(9, 14), Q(3, 4)),
    (7, Q(0, 1), Q(3, 4)),
    (8, Q(0, 1), Q(1, 2)),
    (10, Q(0, 1), Q(1, 4)),
]

# ============================================================
# 2. 定理（ランドマーク解析の薄まり）の閉じた式と性質
# ============================================================
def S1_lm(h, lam, theta):
    return exp(-theta * lam * h)


def S0_lm(h, a, lam, theta):
    d = a + (1.0 - theta) * lam
    if abs(d) < 1e-12:
        return (1.0 + a * h) * exp(-theta * lam * h)
    return (a * exp(-theta * lam * h) + (1.0 - theta) * lam * exp(-(a + lam) * h)) / d


def p1_lm(h, a, lam, theta):
    d = a + (1.0 - theta) * lam
    if abs(d) < 1e-12:
        return (a * h) / (1.0 + a * h)
    return a * (exp(-theta * lam * h) - exp(-(a + lam) * h)) / (
        a * exp(-theta * lam * h) + (1.0 - theta) * lam * exp(-(a + lam) * h)
    )


def hr_lm(h, a, lam, theta):
    p = p1_lm(h, a, lam, theta)
    return theta / (1.0 + (theta - 1.0) * p)


# 数値積分で閉じた式を確かめる（d>0, d=0, d<0, theta=1）
for (a, lam, theta) in [(0.5, 0.3, 1.0), (0.5, 0.3, 0.5), (0.5, 0.3, 2.0), (0.3, 0.3, 2.0), (0.2, 0.3, 3.0)]:
    for h in [0.0, 0.25, 1.0, 2.0, 5.0]:
        grid = np.linspace(0.0, h, 4001)
        integ = trap(a * np.exp(-(a + lam) * grid) * np.exp(-theta * lam * (h - grid)), grid) if h > 0 else 0.0
        s0_num = exp(-(a + lam) * h) + float(integ)
        near(S0_lm(h, a, lam, theta), s0_num, 1e-6, f"S0_lm({a},{lam},{theta},{h})")
        if theta == 1.0:
            near(S0_lm(h, a, lam, theta), S1_lm(h, lam, theta), 1e-12)
        if h > 0:
            # 微分からハザード比を確認
            dh = 1e-6
            haz0 = -(log(S0_lm(h + dh, a, lam, theta)) - log(S0_lm(h - dh, a, lam, theta))) / (2 * dh)
            haz1 = theta * lam
            near(haz1 / haz0, hr_lm(h, a, lam, theta), 1e-5, f"hr_lm({a},{lam},{theta},{h})")
            # 希釈の向き
            if theta < 1.0:
                assert theta < hr_lm(h, a, lam, theta) < 1.0
            elif theta > 1.0:
                assert 1.0 < hr_lm(h, a, lam, theta) < theta
            # p1(h) は h について狭義増加
            assert p1_lm(h + 0.05, a, lam, theta) > p1_lm(h, a, lam, theta)

# h -> inf 極限（C1 の3場合分け）
near(p1_lm(100.0, 0.5, 0.3, 0.5), 1.0, 1e-10)
near(hr_lm(100.0, 0.5, 0.3, 0.5), 1.0, 1e-10)
near(p1_lm(500.0, 0.3, 0.3, 2.0), 150.0 / 151.0, 1e-12)  # d=0: ah/(1+ah)=150/151
near(p1_lm(100.0, 0.2, 0.3, 3.0), 0.2 / (2.0 * 0.3), 1e-10)  # d = -0.4 < 0 -> 1/3
near(hr_lm(100.0, 0.2, 0.3, 3.0), 3.0 * 0.3 / (0.2 + 0.3), 1e-10)  # -> 1.8 < 3.0

# 6.3 本文の例題（a=0.5, lam=0.3, theta=0.5, s=1）
for t in [1.0, 2.0, 3.0, 5.0]:
    h = t - 1.0
    print(f"LM example s=1, t={t:.0f} (h={h:.0f}): S1={S1_lm(h,0.3,0.5):.4f}, "
          f"S0={S0_lm(h,0.5,0.3,0.5):.4f}, p1={p1_lm(h,0.5,0.3,0.5):.4f}, HR={hr_lm(h,0.5,0.3,0.5):.4f}")
near(S1_lm(2.0, 0.3, 0.5), exp(-0.3), 1e-12)
near(S0_lm(2.0, 0.5, 0.3, 0.5), (0.5 * exp(-0.3) + 0.15 * exp(-1.6)) / 0.65, 1e-12)
# 生存時間の条件つき生存確率 P(T>s)（全体人数減少）
def S_total(s, a, lam, theta):
    return S0_lm(s, a, lam, theta)

assert S_total(3.0, 0.5, 0.3, 0.5) < S_total(2.0, 0.5, 0.3, 0.5) < S_total(1.0, 0.5, 0.3, 0.5) < 1.0

# ============================================================
# 3. ランドマーク解析の反例：事後選択（sをデータを見て選ぶ）
#    H0 の下で T ~ Exp(1), R ~ Exp(1) 独立、候補 s in {1, 2} から
#    有意になりやすい s を選ぶと第1種過誤が膨張（有限離散の完全列挙で確認）
# ============================================================
# 離散モデル: 4人の小さな例で「s を結果を見て選ぶ」
# ここでは H0 の下、T = R ではなく独立な2値モデルで完全列挙:
# R in {1, 2, inf} 確率 (1/3, 1/3, 1/3)、T in {2, 3, 4} 確率 (1/3, 1/3, 1/3)、独立 (H0: 完全に無関係)
# ランドマーク s=1 で「Z(1)=1 の生存率 > Z(1)=0 の生存率」、または s=2 で「Z(2)=1 > Z(2)=0」
# 2人だけ抽出してどちらかの s で差が出たら採用する確率が単一の s より大きくなることを完全列挙で確認
vals_R = [1, 2, 99]
vals_T = [2, 3, 4]
p_single_s1 = 0
p_single_s2 = 0
p_pick = 0
total = 0
for r1, t1, r2, t2 in product(vals_R, vals_T, vals_R, vals_T):
    total += 1
    # s=1: 両方 T>1（つねに成立）。Z(1)が異なり、Z(1)=1 の人が長く生きる
    z1_1, z1_2 = (r1 <= 1), (r2 <= 1)
    win1 = (z1_1 != z1_2) and ((z1_1 and t1 > t2) or (z1_2 and t2 > t1))
    # s=2: 両方 T>2。Z(2)が異なり、Z(2)=1 の人が長く生きる
    z2_1, z2_2 = (r1 <= 2), (r2 <= 2)
    win2 = (t1 > 2 and t2 > 2) and (z2_1 != z2_2) and ((z2_1 and t1 > t2) or (z2_2 and t2 > t1))
    p_single_s1 += int(win1)
    p_single_s2 += int(win2)
    p_pick += int(win1 or win2)
assert Q(p_single_s1, total) == Q(4, 27)
assert Q(p_single_s2, total) == Q(4, 81)
assert Q(p_pick, total) == Q(14, 81)
assert Q(p_pick, total) > Q(p_single_s1, total)
print(f"Post-hoc s pick: s=1 {Q(p_single_s1,total)}, s=2 {Q(p_single_s2,total)}, either {Q(p_pick,total)}")

# もう1つの反例：マンテル・バイアーで Z(t-) の代わりに Z(t) を使う（同時跳びがある離散例）
# 2人: H0 の下で時刻1に死亡する確率1/2、時刻2に死亡する確率1/2（両方独立）。
# 同時に、死亡の有無とは別に各人は時刻1に「奏効」が起きうるが、
# 死亡と奏効が同じ時刻1に起きたとき（P(R=1)=1/2, P(T=1)=1/2, 独立）:
# H0: alpha_02 = alpha_12 だが、Z_i(1) = 1{R_i<=1} は時点1のイベント時刻と同時跳びを起こしうる。
# 特に「悪化/応答検査が死亡の瞬間の処理で記録される」場合として
# (R,T) の離散例: 奏効が T と同時に起こる確率があるとき（SV2 の連続仮定違反）ではなく、
# 死亡時刻に「その日に奏効したか」で群分けする例：
# 2人、時刻1の直前では Z_1(1-)=0, Z_2(1-)=0 なので U_MB = 0。
# しかし死亡を見た後に R_i = T_i を許す非可予測な重み Z*_i(t) = 1{T_i = t} を混ぜると
# U* の平均が正になる（SV2 反例6.7 と同じ構造）。
# ここでは H0 の下（R, T 独立）で P(T=1)=P(T=2)=1/2, P(R_i = t | T_i = t) = 0 ではなく、
# 死亡した人のうち時刻1で「奏効した」とみなす Z*_i(1)=1{N_i(1)>0}（可予測性違反）で
# E[U*] = 1/4 != 0 を完全列挙で確認！
eu_bad = Q(0)
eu_good = Q(0)
for t1, t2 in product([1, 2], [1, 2]):
    # 2人の初期状態は同じ (Z(1-)=0)。もし Z*_i(1)=1{N_i(1)>0} を使うと
    # t=1 での死亡者(d=sum(t_i==1))が全員 Z*=1、生存者が Z*=0
    d1 = int(t1 == 1) + int(t2 == 1)
    if d1 > 0:
        n1_bad = d1  # 死亡した人だけが1になる
        eu_bad += Q(d1) - Q(n1_bad * d1, 2)
        # 逆に「生存していれば1」ではなく、時刻1の直前の状態は全員0 -> u=0
    eu_good += Q(0)
assert Q(eu_bad, 4) == Q(1, 4)
assert Q(eu_good, 4) == Q(0)
# 別の非可予測な例：時刻1で2人のうち1人だけが死亡する確率1/2、その人の未来の奏効 Z_i(inf)=1{R_i<inf} を使う
# （未来の情報、H0: T と R が独立ではなく「生存していれば確率 p で奏効」なら明らかに偏る）
# H0: alpha_02 = alpha_12 = lambda, alpha_01 = a（定数）、打ち切りなし。
# Z_future = 1{R < T} を t=0 から使うと、SV1 定理9.14 より率比は lam / (a + 2*lam) < 1！
near(0.3 / (0.5 + 0.3 + 0.3), 3 / 11, 1e-12)

# ============================================================
# 4. サイモン・マクッチの反例（定数強度の数値確認 & セミマルコフ）
# ============================================================
# a=0.5, lam=0.2, theta=1.0, t=2 (B4 も同じ設定！)
a_sm, lam_sm, t_sm = 0.5, 0.2, 2.0
s02_star = exp(-lam_sm * t_sm)                     # SM_0 が推定する量 exp(-0.4)
p_state0 = exp(-(a_sm + lam_sm) * t_sm)            # P(X_2 = 0) = exp(-1.4)
p_surv_given_noresp = exp(-(a_sm + lam_sm) * t_sm) / (
    exp(-(a_sm + lam_sm) * t_sm) + (lam_sm / (a_sm + lam_sm)) * (1.0 - exp(-(a_sm + lam_sm) * t_sm))
)                                                  # P(T > 2 | R > 2 or died before R) (SV1 反例9.13)
# P(T > t | R < T)（将来奏効する人の診断時からの真の生存率）
# P(R < T) = a/(a+lam). P(T > t, R < T) = P(R > t, R < T) + P(R <= t < T)
#   = exp(-(a+lam)t) * a/(a+lam) + int_0^t a exp(-(a+lam)r) exp(-theta*lam*(t-r)) dr
# theta = 1 のとき:
p_r_lt_t = a_sm / (a_sm + lam_sm)
p_t_gt_and_resp = (exp(-(a_sm + lam_sm) * t_sm) * p_r_lt_t
                   + (exp(-lam_sm * t_sm) - exp(-(a_sm + lam_sm) * t_sm)))
p_surv_given_ever_resp = p_t_gt_and_resp / p_r_lt_t
near(s02_star, exp(-0.4), 1e-12)
near(p_state0, exp(-1.4), 1e-12)
print(f"SM comparison (a=0.5,lam=0.2,th=1,t=2): exp(-lam*t)={s02_star:.4f}, "
      f"P(X_t=0)={p_state0:.4f}, P(T>t|no resp obs)={p_surv_given_noresp:.4f}, "
      f"P(T>t|R<T)={p_surv_given_ever_resp:.4f}")
assert s02_star > p_state0
assert s02_star > p_surv_given_noresp
assert p_surv_given_ever_resp > s02_star  # 不死時間のぶんだけ上に出る！

# 恒等式チェック: P(T>t|R<T) を数値積分で確かめる
g = np.linspace(0, t_sm, 4001)
p_t_gt_num = (exp(-(a_sm + lam_sm) * t_sm) * p_r_lt_t
              + float(trap(a_sm * np.exp(-(a_sm + lam_sm) * g) * np.exp(-lam_sm * (t_sm - g)), g)))
near(p_t_gt_and_resp, p_t_gt_num, 1e-6)
# 全確率の恒等式: P(R<T)*P(T>t|R<T) + P(R>=T)*P(T>t|R>=T) = exp(-lam*t)
p_surv_given_never = exp(-(a_sm + lam_sm) * t_sm)
# 注: R>=T かつ T>t は「tまで生存かつt以降でR>=T」= exp(-(a+lam)t) * lam/(a+lam)
near(p_t_gt_and_resp + exp(-(a_sm + lam_sm) * t_sm) * (lam_sm / (a_sm + lam_sm)), exp(-lam_sm * t_sm), 1e-12)

# セミマルコフ（C2）: a=0.5, lam=0.3, mu1=0.6 (0<v<=1), mu2=0.1 (v>1)
def semi_markov_q(t, a, lam, mu1, mu2):
    """t>0 で状態1生存者のうち滞在時間 v=t-R <= 1 である割合 q(t)."""
    if t <= 1.0:
        return 1.0
    # 分子: int_{t-1}^t a exp(-(a+lam)r) exp(-mu1*(t-r)) dr
    g1 = np.linspace(t - 1.0, t, 4001)
    num = float(trap(a * np.exp(-(a + lam) * g1) * np.exp(-mu1 * (t - g1)), g1))
    # 分母第2項: int_0^{t-1} a exp(-(a+lam)r) exp(-mu1*1 - mu2*(t-r-1)) dr
    g2 = np.linspace(0.0, t - 1.0, 4001)
    tail = float(trap(a * np.exp(-(a + lam) * g2) * np.exp(-mu1 - mu2 * (t - g2 - 1.0)), g2))
    # 閉じた式
    d1 = a + lam - mu1
    d2 = a + lam - mu2
    num_c = a * exp(-mu1 * t) * (
        (exp(-d1 * (t - 1.0)) - exp(-d1 * t)) / d1 if abs(d1) > 1e-12 else 1.0
    )
    tail_c = a * exp(-mu1 - mu2 * (t - 1.0)) * (
        (1.0 - exp(-d2 * (t - 1.0))) / d2 if abs(d2) > 1e-12 else (t - 1.0)
    )
    near(num, num_c, 1e-6, "sm_num")
    near(tail, tail_c, 1e-6, "sm_tail")
    return num_c / (num_c + tail_c)


q_sm2 = semi_markov_q(2.0, 0.5, 0.3, 0.6, 0.1)
abar_sm2 = q_sm2 * 0.6 + (1.0 - q_sm2) * 0.1
print(f"Semi-Markov t=2: q(2)={q_sm2:.4f}, abar12(2)={abar_sm2:.4f}")
# 真の生存率 P(T>t | T>1, R=1) = exp(-int_0^{t-1} g(v) dv)
# 積分した SM_1(3|1) と比べる
ts = np.linspace(1.0, 3.0, 1001)
abars = np.array([semi_markov_q(u, 0.5, 0.3, 0.6, 0.1) * 0.6 + (1 - semi_markov_q(u, 0.5, 0.3, 0.6, 0.1)) * 0.1 for u in ts])
sm1_lim_13 = exp(-float(trap(abars, ts)))
true_13 = exp(-(0.6 * 1.0 + 0.1 * 1.0))  # v in (0,1]: 0.6, v in (1,2]: 0.1
print(f"Semi-Markov S1(3|1): SM limit={sm1_lim_13:.4f}, true (entered at R=1)={true_13:.4f}")
assert sm1_lim_13 > true_13  # 昔奏効して安定している人（率0.1）が混ざるので SM の方が高く出る！

# ============================================================
# 5. 演習問題の検算（A1, A2, A3, B2, B3, B4）
# ============================================================
# A1: a=0.4, lam=0.2
near(0.2 / (0.4 + 0.2 + 0.2), 1 / 4, 1e-12)      # theta=1 -> 1/4
near(0.4 / (0.4 + 0.2 + 0.4), 2 / 5, 1e-12)      # theta=2 -> 2/5 < 1

# A2, A3: 6人のデータ
DATA6 = [
    (1, None, 2, 1),
    (2, None, 5, 1),
    (3, None, 6, 0),
    (4, 2, 7, 1),
    (5, 3, 9, 1),
    (6, 5, 10, 0),
]
lm4_r = km_exact([(t, d) for _, R, t, d in DATA6 if t > 4 and R is not None and R <= 4])
lm4_nr = km_exact([(t, d) for _, R, t, d in DATA6 if t > 4 and not (R is not None and R <= 4)])
assert lm4_r == {7: (2, 1, Q(1, 2)), 9: (1, 1, Q(0, 1))}
assert lm4_nr == {5: (3, 1, Q(2, 3))}
mb6_rows, U6, V6, V6_br = mantel_byar_exact(DATA6)
print("A3 (6 patients):", [(u, n, n1, n0, d1, str(uj), str(vj)) for u, n, n1, n0, d, d1, uj, vj, _ in mb6_rows])
print(f"A3 totals: U={U6} ({float(U6):.4f}), V={V6} ({float(V6):.4f}), Q={float(U6*U6/V6):.4f}")
assert V6 == V6_br

# B2: a=0.5, lam=0.3, theta=0.5, s=1, t=3 (h=2)
print(f"B2: S1={S1_lm(2.0,0.3,0.5):.4f}, S0={S0_lm(2.0,0.5,0.3,0.5):.4f}, "
      f"p1={p1_lm(2.0,0.5,0.3,0.5):.4f}, HR={hr_lm(2.0,0.5,0.3,0.5):.4f}")

# B3: タイありの6人データ（t=3 で2人死亡）
DATA6_TIE = [
    (1, 1, 3, 1),
    (2, None, 3, 1),
    (3, 2, 5, 1),
    (4, None, 6, 0),
    (5, 4, 8, 1),
    (6, None, 9, 1),
]
mb_tie_rows, U_tie, V_tie, V_tie_br = mantel_byar_exact(DATA6_TIE)
assert V_tie_br > V_tie
print(f"B3 tie: U={U_tie} ({float(U_tie):.4f}), V_MB={V_tie} ({float(V_tie):.4f}), "
      f"V_Breslow={V_tie_br} ({float(V_tie_br):.4f}), diff={V_tie_br - V_tie}")
# 等号成立条件の数値確認: d_j*(n_j - d_j)/(n_j - 1) <= d_j、等号は d_j=1 or n_j=d_j
for n in range(2, 10):
    for d in range(1, n + 1):
        assert Q(d * (n - d), n - 1) <= Q(d)
        assert (Q(d * (n - d), n - 1) == Q(d)) == (d == 1)

# 6.2 節の離散の反例（H0 成立、B1 の同時刻約束確認）
# P(R=1)=P(R=2)=1/2, 死亡は各時点で確率 1/2（状態によらず独立）
# 約束: 同時刻は死亡が先（Z(u-) を見る）
p_s1_z1 = Q(1, 2)  # T>1, Z(1)=1 -> P(T>2)=1/2
p_s1_z0 = Q(1, 2)  # T>1, Z(1)=0 -> P(T>2)=1/2
assert p_s1_z1 == p_s1_z0

# ============================================================
# 6. 本文の数値を丸め幅つきで確かめる
# ============================================================
def r4(x, v, msg=""):
    near(x, v, 5.1e-5, msg)


# 6.3 の薄まりの表（s=1、t=1,2,3,5）
for t_, s1_, s0_, p_, hr_ in [
    (1, 1.0000, 1.0000, 0.0000, 0.5000),
    (2, 0.8607, 0.7658, 0.4132, 0.6302),
    (3, 0.7408, 0.6165, 0.6725, 0.7533),
    (5, 0.5488, 0.4316, 0.9055, 0.9137),
]:
    h_ = t_ - 1.0
    r4(S1_lm(h_, 0.3, 0.5), s1_, "table S1")
    r4(S0_lm(h_, 0.5, 0.3, 0.5), s0_, "table S0")
    r4(p1_lm(h_, 0.5, 0.3, 0.5), p_, "table p1")
    r4(hr_lm(h_, 0.5, 0.3, 0.5), hr_, "table HR")

# 反例6.11 の4つの量
r4(s02_star, 0.6703)
r4(p_state0, 0.2466)
r4(p_surv_given_noresp, 0.5339)
r4(p_surv_given_ever_resp, 0.8398)

# 反例6.12 と演習6.9
r4(q_sm2, 0.3849)
r4(abar_sm2, 0.2925)
r4(sm1_lim_13, 0.5236)
r4(true_13, 0.4966)
rr = np.linspace(0.0, 1.0, 20001)
w_r = 0.5 * np.exp(-0.8 * rr)
alive1 = w_r * np.exp(-0.6 * (1.0 - rr))
alive3 = w_r * np.exp(-0.6 - 0.1 * (2.0 - rr))
p_r_lt_1 = float(trap(alive3, rr) / trap(alive1, rr))
r4(p_r_lt_1, 0.6496, "P(T>3|T>1,R<1)")
assert sm1_lim_13 < p_r_lt_1
near((math.e ** 0.2) * (math.e ** 0.7 - 1) / 0.7, 1.769, 1e-3)
near((math.e ** 0.2 - 1) / 0.2, 1.107, 1e-3)

# 演習6.3 と 6.6
assert (U6, V6, U6 * U6 / V6) == (Q(-2, 5), Q(6, 25), Q(2, 3))
assert (U_tie, V_tie, V_tie_br) == (Q(4, 3), Q(77, 90), Q(17, 18))
# 演習6.5
r4(S1_lm(2.0, 0.3, 0.5), 0.7408)
r4(S0_lm(2.0, 0.5, 0.3, 0.5), 0.6165)
r4(p1_lm(2.0, 0.5, 0.3, 0.5), 0.6725)
r4(hr_lm(2.0, 0.5, 0.3, 0.5), 0.7533)

# ランドマーク・コックスの極限（本文の beta*_LM）
import importlib.util
import pathlib
_spec = importlib.util.spec_from_file_location("sim_ch06", pathlib.Path(__file__).with_name("sim_ch06.py"))
_sim = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_sim)
r4(_sim.theory_lm_cox_limit(0.5, 0.3, 0.5, 1.0, 3.0, 0.1), -0.4970, "beta*_LM")

# 定理6.2(a)：状態0の2通りの和（alpha01 は定数でない例）
_v = np.linspace(1.0, 2.0, 20001)
_A = lambda v: 0.4 * (v * v - 1.0) / 2.0      # int_1^v alpha01, alpha01(v)=0.4v
_al = 0.3
_sum = exp(-_A(2.0) - _al) + float(trap(np.exp(-_A(_v) - _al * (_v - 1)) * 0.4 * _v * np.exp(-_al * (2 - _v)), _v))
near(_sum, exp(-_al), 1e-8, "state-0 decomposition")

# 打ち切り C=R（s より後の奏効時に打ち切る）：観察されるハザードは alpha のまま
_u = np.linspace(0.0, 2.0, 2001)
_y = np.exp(-(0.5 + 0.3) * _u)                 # P(状態0で観察中)
_dF = _y * 0.3                                  # 観察される死亡の密度
near(exp(-float(trap(_dF / _y, _u))), exp(-0.6), 1e-9, "C=R censoring")

# 反例6.4（母集団、a=0.5, lam=0.3, h=1）
r4(exp(-0.8), 0.4493)
r4(exp(-0.3), 0.7408)
_fut = exp(-0.8) + (0.8 / 0.5) * (exp(-0.3) - exp(-0.8))
_g = np.linspace(0.0, 1.0, 4001)
_num = 0.5 / 0.8 * exp(-0.8) + float(trap(0.5 * np.exp(-0.8 * _g) * np.exp(-0.3 * (1 - _g)), _g))
near(_fut, _num / (0.5 / 0.8), 1e-8, "future responder")
assert _fut > exp(-0.3)


# 反例6.8：U* = sum(1-1/k)
def u_star(n):
    return sum(Q(1) - Q(1, n - j + 1) for j in range(1, n + 1))


assert u_star(2) == Q(1, 2)
assert all(u_star(n) == sum(Q(1) - Q(1, k) for k in range(1, n + 1)) for n in range(2, 8))

# 演習6.4：マルコフ性がないと偽になる例
_pR = {1: Q(1, 3), 2: Q(1, 3), None: Q(1, 3)}
_h3 = {1: Q(1, 5), 2: Q(4, 5), None: Q(1, 2)}
assert (_h3[1] + _h3[2]) / 2 == _h3[None]
_z1 = 1 - _h3[1]
_z0 = ((1 - _h3[2]) + (1 - _h3[None])) / 2
assert (_z1, _z0, 1 - _h3[None]) == (Q(4, 5), Q(7, 20), Q(1, 2))


# 演習6.4：マルコフ性と H0 の下の積の式（alpha(u) を仮定した厳密な全列挙）
def _check_b1():
    al = {1: Q(1, 10), 2: Q(1, 4), 3: Q(1, 3), 4: Q(1, 2)}
    a01 = {1: Q(1, 5), 2: Q(1, 3), 3: Q(1, 4), 4: Q(1, 7)}
    states = {("alive", None): Q(1)}
    hist = [dict(states)]
    for u in range(1, 5):
        nxt = {}
        for (st, r), pr in states.items():
            if st == "dead":
                nxt[(st, r)] = nxt.get((st, r), 0) + pr
                continue
            die = pr * al[u]
            nxt[("dead", r)] = nxt.get(("dead", r), 0) + die
            live = pr - die
            if r is None:
                nxt[("alive", u)] = nxt.get(("alive", u), 0) + live * a01[u]
                live *= 1 - a01[u]
            nxt[("alive", r)] = nxt.get(("alive", r), 0) + live
        states = nxt
        hist.append(dict(states))
    for s in (1, 2):
        for k in (0, 1):
            def mass(t):
                return sum(p for (st, r), p in hist[t].items()
                           if st == "alive" and ((r is not None and r <= s) == bool(k)))
            def mass_all(t):
                # T>t かつ Z(s)=k（奏効が s より後の人は k=0）
                return mass(t)
            prod = Q(1)
            for u in range(s + 1, 5):
                prod *= 1 - al[u]
                assert mass_all(u) == mass_all(s) * prod


_check_b1()

# 演習6.9(3)：lambda=mu1 で E<0、lambda=mu2 で E>0（被積分関数の符号）
for _t in [0.5, 1.0, 2.0, 4.0]:
    _ab = semi_markov_q(_t, 0.5, 0.6, 0.6, 0.1) * 0.5 + 0.1
    assert _ab - 0.6 <= 1e-12
    _ab = semi_markov_q(_t, 0.5, 0.1, 0.6, 0.1) * 0.5 + 0.1
    assert _ab - 0.1 > 0

print("check_ch06.py: ALL ASSERTIONS PASSED")
