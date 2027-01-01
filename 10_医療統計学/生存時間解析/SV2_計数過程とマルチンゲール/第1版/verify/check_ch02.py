"""第2章の本文と解答の数値・恒等式・有限の反例を確かめる。不一致なら非0で終わる。

有限個の値をとる分布は全列挙し Fraction で正確に計算する。指数分布・ガンマ分布の
積分は数値積分（合成シンプソン則）で確かめる。乱数は使わない（乱数実験は sim_ch02.py）。
数値積分で確かめたものは、その母数の値での確認であり、一般の証明ではない。
"""
from fractions import Fraction as F
import math
import sys

count = 0


def check(cond, name):
    global count
    if not cond:
        print("NG:", name)
        sys.exit(1)
    count += 1


def close(a, b, name, tol=1e-7):
    check(abs(a - b) <= tol * max(1.0, abs(b)), f"{name}: {a} vs {b}")


def simpson(f, a, b, n=4000):
    if b <= a:
        return 0.0
    h = (b - a) / n
    s = f(a) + f(b)
    for k in range(1, n):
        s += (4 if k % 2 else 2) * f(a + k * h)
    return s * h / 3


E = math.exp
UP = 45.0  # 指数の裾を打ち切る点


def gamma_mean(g, kappa, theta):
    """Z が形状 kappa（整数）、率 theta のガンマ分布のときの E[g(Z)]。"""
    c = theta ** kappa / math.factorial(kappa - 1)
    return simpson(lambda z: g(z) * c * z ** (kappa - 1) * E(-theta * z), 0.0, 60.0 / theta, 12000)


# ---- 例題2.1（3人の見込みと実際） ----
recs = [(2, 1), (3, 0), (5, 1)]
lam = F(1, 4)
A = lam * sum(t for t, d in recs)
N = sum(d for t, d in recs)
check(A == F(5, 2), "three A(5)")
check(N - A == F(-1, 2), "three M(5)")


# ---- 有限分布の補償過程（定理2.3）を全列挙で確かめる ----
def joint_nonindep(alter=False):
    """例題2.2 の (T,C) の同時分布。"""
    p = {}
    p[(1, 1)] = F(1, 3)
    p[(2, 1)] = F(1, 6)
    p[(2, 2)] = F(1, 6)
    if alter:
        p[(3, 3)] = F(1, 3)
    else:
        p[(3, 1)] = F(1, 6)
        p[(3, 3)] = F(1, 6)
    return p


def obs_jumps(p):
    out = []
    for t in (1, 2, 3):
        y = sum(q for (a, c), q in p.items() if min(a, c) >= t)
        f = sum(q for (a, c), q in p.items() if a == t and c >= t)
        out.append(f / y if y else F(0))
    return out


hz = [F(1, 3), F(1, 2), F(1)]
check(obs_jumps(joint_nonindep()) == hz, "nonindep Lambda# = Lambda")
check(obs_jumps(joint_nonindep(True))[1] == F(1, 3), "altered jump")
p = joint_nonindep()
pT2 = sum(q for (a, c), q in p.items() if a == 2)
pT3 = sum(q for (a, c), q in p.items() if a == 3)
check(p.get((2, 3), 0) / pT2 == 0 and p[(3, 3)] / pT3 == F(1, 2), "not independent")


def martingale_finite(p, jumps):
    """観測の履歴の各原子で E[M(t)-M(s)] = 0 を全列挙で確かめる（s<t は 0..3）。"""
    def path(a, c, s):
        tt, d = min(a, c), int(a <= c)
        return (tt, d) if tt <= s else ("alive",)

    def M(a, c, t):
        tt, d = min(a, c), int(a <= c)
        n = int(tt <= t and d == 1)
        comp = sum(jumps[u - 1] for u in (1, 2, 3) if u <= min(t, tt))
        return n - comp

    for s in range(3):
        for t in range(s + 1, 4):
            atoms = {}
            for (a, c), q in p.items():
                atoms[path(a, c, s)] = atoms.get(path(a, c, s), 0) + q * (M(a, c, t) - M(a, c, s))
            if any(v != 0 for v in atoms.values()):
                return False
    return True


check(martingale_finite(p, hz), "thm own: finite martingale (nonindep)")
check(martingale_finite(joint_nonindep(True), obs_jumps(joint_nonindep(True))), "thm own: altered, with Lambda#")
check(not martingale_finite(joint_nonindep(True), hz), "altered: Lambda is not the compensator")

# 分母を S(s) にする誤り（T は {1,2} を半々）
check(F(1, 2) / F(1, 2) == 1, "S(s) denominator increment")
check(F(1, 2) != 1, "E N(1) differs")

# ---- 例2.5（混合分布） ----
EN = simpson(lambda x: x * E(-x), 0, 1) + E(-1) * 1  # E min(E,1)
close(EN + E(-1), 1.0, "mixed: E A(inf) = 1")

# ---- 反例（独立性のない2人） ----
for s in (0.3, 1.0, 2.5):
    val = (E(-s) - E(-2 * s)) - simpson(lambda u: (u - s) * E(-u), s, 2 * s)
    close(val, s * E(-2 * s), f"pair counterexample s={s}")
    close(simpson(lambda v: v * E(-s - v), 0, s), E(-s) * (1 - E(-s) - s * E(-s)), "integration by parts")

# ---- 定理2.11 の反例（I=1{t<=T/2}） ----
for t in (0.5, 2.0):
    mean_A = simpson(lambda x: min(t, x / 2) * E(-x), 0, UP)
    check(mean_A > 0, "nonpredictable I: E M < 0")

# ---- Type II の例と 例題2.3 ----
W = 1 + 3 + 3
check(2 - F(1, 2) * W == F(-3, 2), "type II M(3)")
check(2 - F(1, 2) * (5 - 1) == 0, "recurrent M(5)")

# ---- フレイルティ ----
for kappa, theta, lam0 in ((2, 2, 1.0), (3, 2, 0.5), (1, 1, 1.0)):
    for t in (0.5, 2.0):
        L0 = lam0 * t
        S = gamma_mean(lambda z: E(-z * L0), kappa, theta)
        close(S, (theta / (theta + L0)) ** kappa, "frailty S")
        close(gamma_mean(lambda z: z * E(-z * L0), kappa, theta) / S, kappa / (theta + L0), "frailty E[Z|T>t]")
close(2 / (2 + 2), 0.5, "mu(2)")
check(F(2, 4) ** 2 == F(1, 4), "P(T>2)")
check(F(1, 4) > F(1353, 10000), "larger than e^-2")

# 二重確率ではない A4: Z~Gamma(3,2), hazard z/2
check(F(3, 1) * F(1, 2) / (2 + 1) == F(1, 2), "A4 mu(2)")
check(F(2, 3) ** 3 == F(8, 27), "A4 P(T>2)")
close(gamma_mean(lambda z: E(-z), 3, 2), 8 / 27, "A4 integral")


# ---- 依存打ち切り（2.6節） ----
def dep_quantities(kappa, theta, lam, gam, t):
    y = gamma_mean(lambda z: E(-z * (lam + gam) * t), kappa, theta)
    f = gamma_mean(lambda z: z * lam * E(-z * (lam + gam) * t), kappa, theta)
    return y, f


for kappa, theta, lam, gam in ((1, 1, 1.0, 1.0), (3, 2, 0.5, 2.0)):
    for t in (0.0, 1.0, 4.0):
        y, f = dep_quantities(kappa, theta, lam, gam, t)
        close(f / y, kappa * lam / (theta + (lam + gam) * t), "observed hazard")
        Ssharp = (theta / (theta + (lam + gam) * t)) ** (kappa * lam / (lam + gam))
        close(E(-simpson(lambda s: kappa * lam / (theta + (lam + gam) * s), 0, t)), Ssharp, "S#")
        check(Ssharp >= (theta / (theta + lam * t)) ** kappa - 1e-12, "S# >= S")
close((1 / 3) ** 0.5, 1 / math.sqrt(3), "S#(1)")
# 表2.4
check([F(1, 1 + t) for t in (0, 1, 4)] == [1, F(1, 2), F(1, 5)], "table population")
check([F(1, 1 + 2 * t) for t in (0, 1, 4)] == [1, F(1, 3), F(1, 9)], "table observed")

# 履歴による違い: E[Z M(t)]
for t in (0.5, 1.0, 3.0):
    zn = gamma_mean(lambda z: z * (1 - E(-z * t)), 1, 1)
    comp = simpson(lambda s: gamma_mean(lambda z: z * E(-z * s), 1, 1) / (1 + s), 0, t, 200)
    close(zn - comp, 0.5 * (1 - (1 + t) ** -2), "E[Z M]", 1e-6)
close(0.5 * (1 - 0.25), 0.375, "E[Z M(1)]")

# 依存打ち切りの数値実験の理論値（t=1）
mean_mu = simpson(lambda s: 2 / (1 + 2 * s) ** 2 / 2, 0, 1)  # F1(1)
check(abs(mean_mu - 1 / 3) < 1e-9, "F1(1)")
comp_mu = simpson(lambda s: 1 / ((1 + 2 * s) * (1 + s)), 0, 1)
close(1 / 3 - comp_mu, 1 / 3 - math.log(3 / 2), "mean with population mu")
check(round(1 / 3 - math.log(1.5), 4) == -0.0721, "table -0.0721")

# 表2.5 の他の理論値
y1 = lambda s: E(-1.5 * s)
close(round(simpson(y1, 0, 1), 4), 0.5179, "indep second moment", 1e-12)
close(round(simpson(lambda s: E(-(s - 0.5)), 0.5, 2), 4), 0.7769, "left truncation second moment", 1e-12)
close(round(1 - E(-2), 4), 0.8647, "E[L N]", 1e-12)


# ---- 尤度比 ----
def lr_check(lam, r, tau):
    total = simpson(lambda t: r * E(-(r - 1) * lam * t) * lam * E(-lam * t), 0, tau) + E(-(r - 1) * lam * tau) * E(-lam * tau)
    withN = simpson(lambda t: r * E(-(r - 1) * lam * t) * lam * E(-lam * t), 0, tau)
    close(total, 1.0, "E[L]=1")
    close(withN, 1 - E(-r * lam * tau), "E[L N]")


for args in ((1.0, 2.0, 1.0), (0.5, 0.4, 3.0), (2.0, 1.0, 1.0)):
    lr_check(*args)
close(2 * E(-0.5), 1.2130613194252668, "ratio example T=1", 1e-12)
check(2 * E(-0.5) > 1 > E(-2), "ratio example direction")

# ---- スコア（n=1） ----
for tau in (0.5, 2.0):
    m1 = 1 - E(-tau)  # E N(tau)
    EU = m1 - (simpson(lambda t: t * E(-t), 0, tau) + tau * E(-tau))
    close(EU, 0.0, "score mean")
    EU2 = simpson(lambda t: (1 - t) ** 2 * E(-t), 0, tau) + tau ** 2 * E(-tau)
    close(EU2, m1, "score variance")

# ---- 例題2.4 ----
data = [(2, 1), (3, 0), (5, 1), (1, 0)]
D = sum(d for _, d in data)
W = sum(t for t, _ in data)
check(D == 2 and W == 11, "D, W")
check(F(D, W) == F(2, 11) and round(2 / 11, 3) == 0.182, "mle")

# ---- 演習 A1 ----
S = {0: F(1), 1: F(2, 3), 2: F(1, 3), 3: F(0)}
dL = [(S[t - 1] - S[t]) / S[t - 1] for t in (1, 2, 3)]
check(dL == hz, "A1 jumps")
Avals = [sum(dL[:T]) for T in (1, 2, 3)]
check(Avals == [F(1, 3), F(5, 6), F(11, 6)], "A1 A(3)")
check(sum(Avals) / 3 == 1, "A1 mean")

# ---- 演習 A2 ----
rows = [(0, 3, 1), (1, 4, 0), (2, 5, 1), (0, 2, 0)]
risk = sum(min(t, 5) - l for l, t, d in rows)
events = sum(d for l, t, d in rows if t <= 5)
check(risk == 11, "A2 risk time")
check(events - F(risk, 5) == F(-1, 5), "A2 sum M")
NA = sum(F(1, sum(1 for l, t, d in rows if l < u <= t)) for l0, u, d0 in rows if d0)
check(NA == F(4, 3), "A2 Nelson-Aalen")

# ---- 演習 B2 ----
for lam_, l in ((1.0, 0.5), (2.0, 1.0)):
    mean_T = simpson(lambda x: (l + x) * lam_ * E(-lam_ * x), 0, UP / lam_)
    close(1 / mean_T, lam_ / (1 + lam_ * l), "B2 limit")

# ---- 演習 B3 は lr_check ---- B4 ----
for lam_, rho in ((1.0, 0.5), (0.7, 2.0)):
    a = 1 + rho
    d1 = simpson(lambda t: lam_ * E(-a * lam_ * t), 0, UP / lam_)
    d0 = simpson(lambda t: rho * lam_ * E(-a * lam_ * t), 0, UP / lam_)
    close(d1 + d0, 1.0, "B4 total mass")
    close(d1, 1 / a, "B4 P(delta=1)")
    close((d1 / lam_ ** 2) * a, 1 / lam_ ** 2, "B4 information ratio")


# ---- 演習 B5 ----
def lhat(t):
    return (E(-t) + 3 * E(-3 * t)) / (E(-t) + E(-3 * t))


close(lhat(0), 2.0, "B5 t=0")
close(lhat(30), 1.0, "B5 t->inf")
for t in (0.5, 2.0):
    cum = simpson(lhat, 0, t)
    close(E(-cum), 0.5 * E(-t) + 0.5 * E(-3 * t), "B5 cumulative hazard gives survival")

# ---- 演習 C1 の不等式（格子で確認） ----
for p_ in (0.1, 0.5, 0.9, 1.0):
    for x in (0.01, 1.0, 10.0):
        check((1 + x) ** p_ <= 1 + p_ * x + 1e-12, "Bernoulli")

# ---- 演習 C2 ----
for pc in (F(0), F(1, 3), F(1)):
    EN_ = 1 + (1 - pc)
    ElW = 1 + (1 - pc)
    check(EN_ == ElW == 2 - pc, "C2 means")
    # E[M(inf)^2] を数値積分で出す。B=0 なら M=1-E1、B=1 なら M=2-(E1+E2) で E1+E2 は Ga(2,1)
    m0 = simpson(lambda x: (1 - x) ** 2 * E(-x), 0, UP)
    m1 = simpson(lambda s: (2 - s) ** 2 * s * E(-s), 0, UP)
    close(float(pc) * m0 + float(1 - pc) * m1, float(2 - pc), "C2 E[M^2]")
close(simpson(lambda x: (1 - x) ** 2 * E(-x), 0, UP), 1.0, "Var Exp(1)")

# ---- 演習 C3（率 lam のポアソン過程を m=2 回で打ち止め、r は定数） ----
for lam_, r, tau in ((1.0, 2.0, 1.5), (2.0, 0.5, 1.0)):
    none = E(-lam_ * tau) * E(-(r - 1) * lam_ * tau)
    one = lam_ * tau * E(-lam_ * tau) * r * E(-(r - 1) * lam_ * tau)
    two = simpson(lambda t: lam_ ** 2 * t * E(-lam_ * t) * r ** 2 * E(-(r - 1) * lam_ * t), 0, tau)
    close(none + one + two, 1.0, "C3 E[L]=1")
    bound = max(1, r) ** 2 * E(lam_ * tau)
    check(r ** 2 * max(1.0, E(-(r - 1) * lam_ * tau)) <= bound + 1e-12, "C3 bound")

# ---- 2.7.2項 硬貨の例で D/W が収束する先 ----
p_event = 0.5
mean_obs = 0.5 * simpson(lambda x: x * E(-x), 0, UP) + 0.5 * simpson(lambda x: x / 2 * E(-x), 0, UP)
close(p_event / mean_obs, 2 / 3, "coin example D/W limit")

# ---- 演習 D1 ----
for t in (0.0, 1.0, 4.0):
    Sp = (1 + 2 * t) ** -0.5
    y, _ = dep_quantities(1, 1, 1.0, 1.0, t)
    close(Sp * Sp, y, "D1 observed survival")
    close(Sp * Sp, 1 / (1 + 2 * t), "D1 y")
    F1 = simpson(lambda s: (1 + 2 * s) ** -2, 0, t)
    close(F1, 0.5 * (1 - 1 / (1 + 2 * t)), "D1 subdistribution")

# ---- 定理2.17 の離散の場合の確認（反復期待値） B5 の条件付き分布 ----
for t in (0.3, 1.0):
    num = 0.5 * 1 * E(-t) + 0.5 * 3 * E(-3 * t)
    den = 0.5 * E(-t) + 0.5 * E(-3 * t)
    close(num / den, lhat(t), "B5 posterior mean")

print(f"OK: {count} checks passed")
