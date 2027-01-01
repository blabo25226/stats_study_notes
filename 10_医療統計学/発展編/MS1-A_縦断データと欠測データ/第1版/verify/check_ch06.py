"""第6章の数値・恒等式の検算。不一致があれば非0で終了する。乱数は使わない（乱数実験は sim_ch06.py）。

方法：2値の応答は全部の場合を列挙して期待値を厳密に計算し、連続の場合はガウス・エルミート求積と
台形則の2通りで計算して突き合わせる。
"""
import itertools
import math
import sys

import numpy as np

FAIL = []


def check(name, got, want, tol=1e-9):
    ok = np.all(np.abs(np.asarray(got, float) - np.asarray(want, float)) <= tol)
    if not ok:
        FAIL.append(name)
    print(("ok  " if ok else "NG  ") + name, np.round(np.asarray(got, float), 6).tolist())


def expit(x):
    return 1 / (1 + np.exp(-x))


# ---------- 1. 3時点の単調な脱落を全列挙（定理：wGEE の不偏性、対称化の偏り） ----------
def enum3(sym=False, alpha=0.4, lam=None, weights="time"):
    """Y_t は2値のマルコフ連鎖。lam(t, history) は時点 t に残る条件つき確率。"""
    if lam is None:
        lam = lambda t, h: 1.0 if t == 0 else (0.9 if h[t - 1] == 1 else 0.3 + 0.1 * t * h[0])
    mu = np.zeros(3)
    paths = []
    for y in itertools.product((0, 1), repeat=3):
        p = 0.5
        for t in (1, 2):
            q = 0.8 if y[t - 1] == 1 else 0.3
            p *= q if y[t] == 1 else 1 - q
        paths.append((y, p))
        mu += p * np.array(y)
    V = np.array([[alpha ** abs(j - k) for k in range(3)] for j in range(3)])
    Vi = np.linalg.inv(V)
    total = np.zeros(3)
    for y, p in paths:
        lams = [lam(t, y) for t in range(3)]
        pis = np.cumprod(lams)
        for last in range(4):  # 観測した時点の数
            pr = np.prod(lams[:last]) * ((1 - lams[last]) if last < 3 else 1.0)
            R = np.array([1.0 if t < last else 0.0 for t in range(3)])
            r = np.array(y) - mu
            W = np.diag(R / pis)
            if weights == "person":
                W = np.eye(3) * (R[2] / pis[2])
            if sym:
                S = np.sqrt(W)
                total += p * pr * (S @ Vi @ S @ r)
            else:
                total += p * pr * (Vi @ (W @ r))
    return total


check("3時点 wGEE は不偏", enum3(), np.zeros(3), 1e-12)
check("3時点 人ごとの重みも不偏", enum3(weights="person"), np.zeros(3), 1e-12)
check("3時点 対称化は独立作業相関なら不偏", enum3(sym=True, alpha=0.0), np.zeros(3), 1e-12)
check("3時点 対称化は脱落が履歴によらなければ不偏",
      enum3(sym=True, lam=lambda t, h: [1.0, 0.7, 0.5][t]), np.zeros(3), 1e-12)
bias3 = enum3(sym=True)
assert np.max(np.abs(bias3)) > 0.01, "対称化の偏りが出ていない"
print("    3時点 対称化の偏り", bias3.round(5).tolist())


# ---------- 2. 2時点の最小の例 ----------
def two_point(m1, m0, l1, l0, alpha):
    """対称化した方程式の (1-alpha^2) 倍を mu の1次式で返し、根を解く。"""
    s = 0.5 * (math.sqrt(l1) + math.sqrt(l0))
    t = 0.5 * (math.sqrt(l1) * m1 + math.sqrt(l0) * m0)
    u = 0.5 * math.sqrt(l1)
    ybar2 = 0.5 * (m1 + m0)
    at_truth = [-alpha * (t - ybar2 * s), -alpha * (u - 0.5 * s)]
    A = np.array([[1, -alpha * s], [-alpha * s, 1]])
    b = np.array([0.5 - alpha * t, ybar2 - alpha * u])
    return at_truth, np.linalg.solve(A, b), (s, t, u)


def two_point_enum(m1, m0, l1, l0, alpha, mu, sym):
    Vi = np.linalg.inv(np.array([[1, alpha], [alpha, 1]])) * (1 - alpha ** 2)
    out = np.zeros(2)
    for y1, y2, r2 in itertools.product((0, 1), repeat=3):
        m, lam = (m1, l1) if y1 else (m0, l0)
        p = 0.5 * (m if y2 else 1 - m) * (lam if r2 else 1 - lam)
        W = np.diag([1.0, r2 / lam])
        r = np.array([y1, y2]) - mu
        S = np.sqrt(W)
        out += p * ((S @ Vi @ S @ r) if sym else (Vi @ (W @ r)))
    return out


at, root, stu = two_point(0.8, 0.2, 0.9, 0.3, 0.5)
check("最小の例 s,t,u", stu, [0.748203, 0.434246, 0.474342], 1e-6)
check("最小の例 真の値での対称化の式", at, two_point_enum(0.8, 0.2, 0.9, 0.3, 0.5, np.array([0.5, 0.5]), True), 1e-12)
check("最小の例 対称化の値", at, [-0.5 * 0.060144, -0.5 * 0.100240], 1e-5)
check("最小の例 根で方程式が0", two_point_enum(0.8, 0.2, 0.9, 0.3, 0.5, root, True), [0, 0], 1e-12)
print("    最小の例 対称化の根", root.round(5).tolist())
check("最小の例 根の値", root, [0.44323, 0.42864], 5e-5)
check("最小の例 正しい重みは0", two_point_enum(0.8, 0.2, 0.9, 0.3, 0.5, np.array([0.5, 0.5]), False), [0, 0], 1e-12)

# 演習B1
at, root, stu = two_point(0.6, 0.4, 0.64, 0.16, 0.5)
check("B1 s,t,u", stu, [0.6, 0.32, 0.4])
check("B1 真の値の式", at, [-0.01, -0.05])
check("B1 根", root, [0.34 + 0.3 * 0.402 / 0.91, 0.402 / 0.91])

# ---------- 3. 仮定を外した反例 ----------
# 正値性だけを外す
check("正値性なし", 0.5 * (0.8 - 0.5), 0.15)
# MAR だけを外す（脱落が Y2 に依存）
pi1 = {1: 0.9 * 0.8 + 0.3 * 0.2, 0: 0.9 * 0.2 + 0.3 * 0.8}
val = sum(0.5 * (m if y2 else 1 - m) * (0.9 if y2 else 0.3) * y2 / pi1[y1]
          for y1, m in ((1, 0.8), (0, 0.2)) for y2 in (0, 1))
check("MARなし pi", [pi1[1], pi1[0]], [0.78, 0.42])
check("MARなし IPW の極限", val, 0.675824, 1e-6)


# ---------- 4. 重みを推定したときの分散 ----------
def vmat(ms, ls):
    VK = sum(0.5 * m * (1 - m) / l for m, l in zip(ms, ls)) + 0  # within
    mbar = sum(ms) / 2
    between = sum(0.5 * (m - mbar) ** 2 for m in ms)
    known = sum(0.5 * (m * (1 - mbar) ** 2 + (1 - m) * mbar ** 2) / l for m, l in zip(ms, ls))
    C = np.array([0.5 * (1 - l) * (m - mbar) for m, l in zip(ms, ls)])
    I = np.array([0.5 * l * (1 - l) for l in ls])
    return known, known - float(np.sum(C ** 2 / I)), VK + between, C, I


known, est, aipw, C, I = vmat([0.8, 0.2], [0.9, 0.3])
check("V_known", known, 5 / 9)
check("C", C, [0.015, -0.105])
check("I", I, [0.045, 0.105])
check("V_est と AIPW の分散", [est, aipw], [5 / 9 - 0.11] * 2)

# ---------- 5. 拡張IPW の偏りの式 ----------
def aipw_bias(pstar, mstar, lam={1: 0.9, 0: 0.3}, m={1: 0.8, 0: 0.2}):
    lhs = sum(0.5 * (lam[h] * (m[h] - mstar[h]) / pstar[h] + mstar[h]) for h in (0, 1)) - 0.5
    rhs = sum(0.5 * (lam[h] / pstar[h] - 1) * (m[h] - mstar[h]) for h in (0, 1))
    assert abs(lhs - rhs) < 1e-12
    return lhs


true_l = {1: 0.9, 0: 0.3}
true_m = {1: 0.8, 0: 0.2}
check("AIPW 重みが正しい", aipw_bias(true_l, {0: 0.5, 1: 0.5}), 0)
check("AIPW 回帰が正しい", aipw_bias({0: 0.6, 1: 0.6}, true_m), 0)
check("AIPW 両方誤り", aipw_bias({0: 0.6, 1: 0.6}, {0: 0.5, 1: 0.5}), 0.15)
check("完全ケースの平均", (0.9 * 0.8 + 0.3 * 0.2) / 1.2, 0.65)
check("演習A1 IPW", (6 * 4 / 3 + 21 * 2) / 100, 0.5)
# 演習B2
check("B2 偏り(a)", aipw_bias({0: 0.5, 1: 0.5}, {0: 0.3, 1: 0.6}), 0.5 * (0.8 * 0.2 + (-0.4) * (-0.1)))

# ---------- 6. MAR・MNAR の3設定（求積2通り） ----------
def grids():
    x, w = np.polynomial.hermite_e.hermegauss(120)
    w = w / w.sum()
    z = np.linspace(-9, 9, 1801)
    wz = np.exp(-z ** 2 / 2)
    wz /= wz.sum()
    return [(x, w), (z, wz)]


def limits(pi0, pi1, x, w):
    y1 = x[:, None]
    e = x[None, :]
    W = w[:, None] * w[None, :]
    st = []
    for a, pi in ((0, pi0), (1, pi1)):
        y2 = 0.5 * a + 0.6 * y1 + 0.8 * e
        Y1 = np.broadcast_to(y1, y2.shape)
        P = pi(Y1, y2)
        p = np.sum(W * P)
        m1 = np.sum(W * P * Y1) / p
        m2 = np.sum(W * P * y2) / p
        v = np.sum(W * P * (Y1 - m1) ** 2) / p
        c = np.sum(W * P * (Y1 - m1) * (y2 - m2)) / p
        # P(R=1 | Y1) で重みづけ（MAR とみなした IPW）
        py1 = np.sum(w[None, :] * P, axis=1, keepdims=True)
        ipw = np.sum(W * P / py1 * y2)
        st.append((p, m1, m2, v, c, ipw))
    beta = sum(s[0] * s[4] for s in st) / sum(s[0] * s[3] for s in st)
    cc = st[1][2] - st[0][2]
    anc = (st[1][2] - beta * st[1][1]) - (st[0][2] - beta * st[0][1])
    return np.array([cc, anc, st[1][5] - st[0][5], st[0][0], st[1][0]])


settings = {
    "a": (lambda y1, y2: expit(1 + y1), lambda y1, y2: expit(1 - y1)),
    "b": (lambda y1, y2: expit(0.5 + y2), lambda y1, y2: expit(0.5 + y2)),
    "c": (lambda y1, y2: expit(0.5 + y1), lambda y1, y2: expit(0.5 + y2)),
}
design = {"a": (0.194, 0.500), "b": (0.425, 0.449), "c": (0.557, 0.658)}
for k, (p0, p1) in settings.items():
    r = [limits(p0, p1, *g) for g in grids()]
    check(f"設定{k} 求積2通り", r[0], r[1], 1e-6)
    print(f"    設定{k} CC={r[0][0]:.4f} ANCOVA={r[0][1]:.4f} IPW={r[0][2]:.4f} 観測割合={r[0][3]:.3f},{r[0][4]:.3f}")
    check(f"設定{k} 設計書の目安", r[0][:2], design[k], 6e-4)
check("設定a IPW は真値", limits(*settings["a"], *grids()[0])[2], 0.5, 1e-8)
check("本文の表の値", np.concatenate([limits(*settings[k], *grids()[0])[:3] for k in "abc"]),
      [0.1935, 0.5000, 0.5000, 0.4249, 0.4492, 0.4478, 0.5571, 0.6577, 0.6726], 6e-5)

# ---------- 7. 選択モデルとパターン混合モデル ----------
z = np.linspace(-12, 12, 240001)
dz = z[1] - z[0]


def phi(y, m=0.0):
    return np.exp(-(y - m) ** 2 / 2) / math.sqrt(2 * math.pi)


def integ(f):
    return float(np.sum(f) * dz)


obs = phi(z) * expit(-z)  # P(R=1) f1
check("p1=1/2", integ(obs), 0.5, 1e-9)
f1 = obs / integ(obs)
e1 = integ(z * f1)
full = {}
for g in (1, 0, -1):
    M = integ(np.exp(g * z) * f1)
    f0 = np.exp(g * z) * f1 / M
    fullf = 0.5 * f1 + 0.5 * f0
    h = math.log(1.0) - math.log(M)
    # 選択モデルとして再現されるか
    pm = expit(h + g * z)
    check(f"gamma={g}: 観測分布が同じ", integ(np.abs(fullf * (1 - pm) - 0.5 * f1)), 0, 1e-9)
    full[g] = (integ(z * fullf), integ(z ** 2 * fullf) - integ(z * fullf) ** 2, h, M)
    print(f"    gamma={g}: 全体の平均 {full[g][0]:.4f} 分散 {full[g][1]:.4f} h={h:.4f} M={M:.4f}")
print(f"    観測者の平均 {e1:.4f}")
check("gamma=1 は標準正規", [full[1][0], full[1][1], full[1][2]], [0, 1, 0], 1e-8)
check("本文の値", [e1, full[0][0], full[-1][0]], [-0.4132, -0.4132, -0.8343], 6e-5)
# 正規でも2通り（h + gamma m = gamma^2 s^2/2 の面）
a = phi(z) * expit(-(0.5 + z))
b = phi(z, -1) * expit(-(-0.5 - z))
check("h=0.5 の面で (m,γ)=(0,1) と (-1,-1) は観測分布が同じ", integ(np.abs(a - b)), 0, 1e-9)
# 正規の観測者は平均が gamma sigma^2 ずれる
mu, s, g = 10.0, 4.0, -0.1
y = np.linspace(mu - 12 * s, mu + 12 * s, 200001)
f = np.exp(-(y - mu) ** 2 / (2 * s * s))
t = f * np.exp(g * (y - mu))
check("A2 脱落者の平均", np.sum(t * y) / np.sum(t), 8.4, 1e-8)
check("A2 全体", 0.8 * 10 + 0.2 * 8.4, 9.68)
M = math.exp(g * mu + g * g * s * s / 2)
check("A2 h", math.log(0.25) - math.log(M), -0.4663, 5e-5)
# 2値：傾けるとオッズが e^gamma 倍
q1 = 0.6
check("B3 q0", (0.5 - 0.7 * q1) / 0.3, 4 / 15)
gam = math.log(8 / 33)
q0 = q1 * math.exp(gam) / (q1 * math.exp(gam) + 1 - q1)
check("B3 gamma", [q0, 0.7 * q1 + 0.3 * q0, gam], [4 / 15, 0.5, -1.4171], 5e-5)

# ---------- 8. デルタ調整と tipping point ----------
def tip(D, q, V0, v, zc=1.96):
    # (D + q d)^2 = zc^2 (V0 + v d^2)
    A = q * q - zc * zc * v
    B = 2 * D * q
    Cc = D * D - zc * zc * V0
    r = math.sqrt(B * B - 4 * A * Cc)
    return (-B + r) / (2 * A), (-B - r) / (2 * A)


V0 = 100 / 75 + 100 / 100
v = 0.25 * 0.75 / 100
r1, r2 = tip(4, 0.25, V0, v)
check("本文 tipping", r1, -3.95, 5e-3)
check("本文 下限が0", 4 + 0.25 * r1 - 1.96 * math.sqrt(V0 + v * r1 ** 2), 0, 1e-9)
check("本文 SE固定", -(4 - 1.96 * math.sqrt(V0)) / 0.25, -4.02, 5e-3)
check("本文 係数", [0.25 ** 2 - 3.8416 * v, 16 - 3.8416 * V0, r2], [0.055297, 7.0363, -32.22], 5e-3)
check("B4 tipping", tip(6, 0.2, 4, 0.2 * 0.8 / 50)[0], -9.679, 5e-3)

# MMRM のデルタ調整（第5章の例）
y1 = np.array([1, 2, 3, 4, 5.0])
for d in (0.0, -5.0):
    obsy = np.array([2, 3, 5.0])
    b1, a0 = np.polyfit(y1[:3], obsy, 1)
    filled = np.concatenate([obsy, a0 + b1 * y1[3:] + d])
    check(f"MMRM デルタ {d}", filled.mean(), 29 / 6 + 0.4 * d)
check("B1型 tipping", -(19 / 24) / 0.25, -19 / 6)
check("A3", [3 - 0.3 * 5 + 0.1 * 5, -3 / 0.3], [2.0, -10])

# ---------- 9. 演習C2：2時点の正規の傾き ----------
al, be, tau2, g = 1.0, 0.5, 2.0, -0.7
for yv in (-1.0, 2.0):
    m = al + be * yv
    y = np.linspace(m - 15, m + 15, 200001)
    f = np.exp(-(y - m) ** 2 / (2 * tau2))
    t = f * np.exp(g * y)
    check("C2 傾けた平均", np.sum(t * y) / np.sum(t), m + g * tau2, 1e-8)

if FAIL:
    print("FAILED:", FAIL)
    sys.exit(1)
print("all passed")

# ---------- 10. 本文の3時点の例と観測部分の逆行列の例 ----------
FAIL.clear()
n3 = np.array([45, 10, 15, 15.0])
pi3 = np.array([0.8 * 0.75, 0.8 * 0.5, 0.5 * 0.75, 0.5 * 0.5])
ym = np.array([8, 5, 6, 3.0])
check("3時点の重みの和", np.sum(n3 / pi3), 200)
check("3時点のIPW", np.sum(n3 * ym / pi3) / 200, 5.725)
check("3時点の単純平均", np.sum(n3 * ym) / 85, 545 / 85)
for al in (0.3, 0.5):
    tot = np.zeros(2)
    Vi = np.linalg.inv(np.array([[1, al], [al, 1]]))
    for y1, y2, r2 in itertools.product((0, 1), repeat=3):
        m, lam = (0.8, 0.9) if y1 else (0.2, 0.3)
        p = 0.5 * (m if y2 else 1 - m) * (lam if r2 else 1 - lam)
        r = np.array([y1 - 0.5, y2 - 0.5])
        tot += p * (Vi @ (np.array([1, r2 / lam]) * r) if r2 else np.array([r[0], 0.0]))
    check(f"観測部分の逆行列 alpha={al}（(1-a^2)倍）", tot * (1 - al ** 2), [0.15 * al ** 2, -0.15 * al], 1e-12)
if FAIL:
    print("FAILED:", FAIL)
    sys.exit(1)
print("all passed (part 10)")

# ---------- 11. 共変量で予測して埋めるデルタ調整の分散（交差項）と演習の対数 ----------
pi_h, m_h = {1: 0.9, 0: 0.3}, {1: 0.8, 0: 0.2}
q = sum(0.5 * (1 - pi_h[h]) for h in (0, 1))
mu_y = 0.5 * (m_h[0] + m_h[1])
cov = sum(0.5 * (m_h[h] - mu_y) * (1 - pi_h[h] - q) for h in (0, 1))
check("交差項の共分散", cov, -0.09, 1e-12)
for d in (0.0, -2.0, 1.5):
    var = 0.0
    for h, y, r in itertools.product((0, 1), repeat=3):
        p = 0.5 * (m_h[h] if y else 1 - m_h[h]) * (pi_h[h] if r else 1 - pi_h[h])
        phi_if = r * (y - m_h[h]) / pi_h[h] + m_h[h] - mu_y + d * (1 - r - q)
        var += p * phi_if ** 2
    formula = (sum(0.5 * m_h[h] * (1 - m_h[h]) / pi_h[h] for h in (0, 1))
               + sum(0.5 * (m_h[h] - mu_y) ** 2 for h in (0, 1)) + d * d * q * (1 - q) + 2 * d * cov)
    check(f"予測で埋めるデルタ調整の分散 delta={d}", var, formula, 1e-12)
check("A2 常用対数", -2 * 0.3010 * 2.3026, -1.386, 5e-4)
check("B3 常用対数", 2.3026 * (3 * 0.3010 - (0.4771 + 1.0414)), -1.417, 5e-4)
if FAIL:
    print("FAILED:", FAIL)
    sys.exit(1)
print("all passed (part 11)")
