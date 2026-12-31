"""MB1 第4章の本文と解答の数値、恒等式、有限の反例の検算。不一致なら非0で終わる。"""
import math
import sys

import numpy as np

fails = []


def chk(name, ok):
    if not ok:
        fails.append(name)
        print("FAIL", name)


def bisect(f, lo, hi):
    flo = f(lo)
    for _ in range(200):
        m = (lo + hi) / 2
        if (f(m) > 0) == (flo > 0):
            lo, flo = m, f(m)
        else:
            hi = m
    return (lo + hi) / 2


def rk4(f, y, h, n, track=None):
    y = np.array(y, float)
    out = [y.copy()]
    for _ in range(n):
        k1 = f(y); k2 = f(y + h / 2 * k1); k3 = f(y + h / 2 * k2); k4 = f(y + h * k3)
        y = y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        out.append(y.copy())
    return np.array(out)


# 100人の世代計算
S, I, rows, tot_S = 99.0, 1.0, [], []
for g in range(12):
    n = 2 * I * S / 100
    S -= n
    I = n
    rows.append(n)
    tot_S.append(S)
chk("table new", np.allclose(np.round(rows[:8], 2), [1.98, 3.84, 7.16, 12.32, 18.16, 20.17, 14.27, 6.02]))
chk("table S", np.allclose(np.round(tot_S[:8], 2), [97.02, 93.18, 86.02, 73.70, 55.54, 35.38, 21.11, 15.08]))
chk("12th", round(rows[11], 2) == 0.03 and round(S) == 13)

# 最終規模: 式の根 と 微分方程式 の一致、i_max、保存量
beta, gam = 0.5, 0.2
R0 = beta / gam
for s0, i0 in [(1 - 1e-6, 1e-6), (0.6, 0.01), (0.99, 0.01), (0.3, 0.05)]:
    r0 = 1 - s0 - i0
    sinf = bisect(lambda x: math.log(s0 / x) - R0 * (s0 + i0 - x), 1e-12, 1 / R0)
    y = rk4(lambda v: np.array([-beta * v[0] * v[1], beta * v[0] * v[1] - gam * v[1]]), [s0, i0], 0.05, 16000)
    chk(f"final size {s0}", abs(y[-1, 0] - sinf) < 1e-6 and sinf < 1 / R0)
    imax = i0 + s0 - (1 + math.log(R0 * s0)) / R0 if R0 * s0 > 1 else i0
    chk(f"imax {s0}", abs(y[:, 1].max() - imax) < 1e-5)
    inv = y[:, 1] + y[:, 0] - np.log(y[:, 0]) / R0
    chk(f"invariant {s0}", np.ptp(inv) < 1e-7)


def zstar(R, i0=0.0, w=None):
    return bisect(lambda z: z - 1 + (1 - i0) * math.exp(-R * z), 1e-9 if i0 == 0 else 0, 1.0)


z = zstar(2.5)
chk("z 0.8926", abs(z - 0.8926447) < 1e-6)
chk("z design i0=1e-6", round(zstar(2.5, 1e-6), 4) == 0.8926)
chk("table interp", round(0.1353 * 0.7985, 4) == 0.1080 and abs(-0.11 + 0.1080 - (-0.0020)) < 1e-12
    and abs(-0.1 + math.exp(-2.25) - 0.0054) < 1e-4 and round(0.89 + 0.01 * 0.0020 / 0.0074, 4) == 0.8927)
chk("imax 0.233", abs(1 - (1 + math.log(2.5 * (1 - 1e-6))) / 2.5 - 0.233) < 1e-3)
chk("peak r", abs(1 - 0.4 - 0.2335 - 0.367) < 1e-3)

# 免疫 r0=0.4
zi = bisect(lambda z: z - 0.6 * (1 - math.exp(-2.5 * z)), 1e-6, 0.6)
chk("immune", abs(zi - 0.35) < 2e-3 and abs(zi / 0.6 - 0.58) < 5e-3)

# SEIR の最終規模
sig = 0.25
for e0, i0 in [(1e-4, 0.0), (0.02, 0.01)]:
    s0, r0 = 0.7, 1 - 0.7 - e0 - i0
    y = rk4(lambda v: np.array([-beta * v[0] * v[2], beta * v[0] * v[2] - sig * v[1], sig * v[1] - gam * v[2]]),
            [s0, e0, i0], 0.05, 30000)
    sinf = bisect(lambda x: math.log(s0 / x) - R0 * (s0 + e0 + i0 - x), 1e-12, 1 / R0)
    chk("seir final", abs(y[-1, 0] - sinf) < 1e-6)

# 出生死亡SIR: 収束、V の微分の式（数値微分との比較）
mu = 0.02
rng = np.random.default_rng(5)
for beta2, gam2 in [(3.0, 0.5), (0.4, 0.5)]:
    R = beta2 / (gam2 + mu)
    f = lambda v: np.array([mu - beta2 * v[0] * v[1] - mu * v[0], beta2 * v[0] * v[1] - (gam2 + mu) * v[1]])
    end = rk4(f, [0.5, 0.2], 0.1, 40000)[-1]
    target = [1 / R, mu * (R - 1) / beta2] if R > 1 else [1.0, 0.0]
    chk(f"demography R={R:.2f}", np.allclose(end, target, atol=1e-5))
    if R > 1:
        ss, ist = target
        V = lambda s, i: s - ss - ss * math.log(s / ss) + i - ist - ist * math.log(i / ist)
        for _ in range(100):
            s, i = rng.uniform(0.01, 0.99), rng.uniform(0.01, 0.9)
            ds, di = f([s, i]); h = 1e-6
            num = (V(s + h * ds, i + h * di) - V(s - h * ds, i - h * di)) / (2 * h)
            chk("Vdot", abs(num - (-mu * R * (s - ss) ** 2 / s)) < 1e-5)

# R0=1 の安定性の上界
beta3, gam3 = 0.52, 0.5
y = rk4(lambda v: np.array([mu - beta3 * v[0] * v[1] - mu * v[0], beta3 * v[0] * v[1] - (gam3 + mu) * v[1]]),
        [0.98, 0.01], 0.1, 5000)
chk("R0=1 bound", np.max(1 - y[:, 0]) <= max(0.02, beta3 * 0.01 / mu) + 1e-9 and np.all(np.diff(y[:, 1]) <= 1e-12))

# 演習 B2: 固有値と周期
ev = np.linalg.eigvals(np.array([[-0.02 * 5, -10.02], [0.02 * 4, 0]]))
chk("B2", abs(abs(ev[0].imag) - 0.894) < 1e-3 and abs(2 * math.pi / abs(ev[0].imag) - 7.03) < 0.01)

# 成長率と R0: 行列の最大固有値
for sg, g, rho in [(0.5, 0.2, 0.1), (0.25, 0.4, 0.3)]:
    R = (1 + rho / sg) * (1 + rho / g)
    J = np.array([[-sg, R * g], [sg, -g]])
    chk("SEIR growth", abs(max(np.linalg.eigvals(J).real) - rho) < 1e-10)
chk("gamma table", (1 + 1 / 2) ** 2 == 2.25 and abs(1.25 ** 4 - 2.441) < 1e-3 and abs((7 / 6) ** 6 - 2.52) < 2e-3)
for R, zz in [(2, 0.797), (math.e, 0.917)]:
    chk(f"z R={R:.3f}", abs(zstar(R) - zz) < 1e-3)

# 次世代行列: ランダムな行列で符号の一致（総当たり）
rng = np.random.default_rng(1)
cnt = 0
for trial in range(20000):
    m = int(rng.integers(1, 6))
    F = rng.uniform(0, 1, (m, m)) * (rng.random((m, m)) < 0.4)
    B = rng.uniform(0, 1, (m, m)) * (rng.random((m, m)) < 0.4)
    np.fill_diagonal(B, 0)
    V = np.diag(rng.uniform(0.05, 3, m)) - B
    if min(np.linalg.eigvals(V).real) <= 1e-6:
        continue
    R = max(abs(np.linalg.eigvals(F @ np.linalg.inv(V))))
    a = max(np.linalg.eigvals(F - V).real)
    if abs(R - 1) < 1e-6:
        continue
    cnt += 1
    chk("ngm sign", (R < 1) == (a < 0))
    chk("Vinv>=0", np.linalg.inv(V).min() > -1e-10)
print("ngm trials", cnt)

# 本文の反例（外した仮定が1つだけであること）
def spr(M):
    return max(abs(np.linalg.eigvals(M)))


def alpha(M):
    return max(np.linalg.eigvals(M).real)


F, V = np.array([[0, 0], [2.0, 0]]), np.array([[1.0, 1], [0, 1]])
chk("cex Z", F.min() >= 0 and min(np.linalg.eigvals(V).real) > 0 and V[0, 1] > 0
    and abs(spr(F @ np.linalg.inv(V)) - 2) < 1e-6 and alpha(F - V) < 0
    and np.allclose(sorted(np.linalg.eigvals(F - V).imag), [-math.sqrt(2), math.sqrt(2)]))
chk("cex F", spr(np.array([[-2.0]])) > 1 and -2 - 1 < 0)
chk("cex V", spr(np.array([[1 / -2.0]])) < 1 and 1 - (-2) > 0)

# ベクター媒介の2通りの分け方
a, b, g, d = 2.5, 2.5, 1.0, 1.0
F1, V1 = np.array([[0, a], [b, 0]]), np.diag([g, d])
F2, V2 = np.array([[0, a], [0, 0]]), np.array([[g, 0], [-b, d]])
chk("vector", abs(spr(F1 @ np.linalg.inv(V1)) - 2.5) < 1e-9 and abs(spr(F2 @ np.linalg.inv(V2)) - 6.25) < 1e-9
    and np.allclose(F1 - V1, F2 - V2))

# 2群の例
F, V = np.array([[3, 1], [1, .5]]), np.diag([2.0, 1])
K = F @ np.linalg.inv(V)
chk("two groups", abs(spr(K) - (1 + math.sqrt(.75))) < 1e-9 and alpha(F - V) > 0)
Kq = np.diag([0.4, 1]) @ K
chk("two vac", np.allclose(sorted(np.linalg.eigvals(Kq).real), [0.1, 1.0]))

# 出生死亡SEIR の R0 (A3) と B3
s_, g_, b_, m_ = 0.3, 0.2, 0.6, 0.05
K = np.array([[0, b_], [0, 0]]) @ np.linalg.inv(np.array([[s_ + m_, 0], [-s_, g_ + m_]]))
chk("A3", abs(spr(K) - b_ * s_ / ((s_ + m_) * (g_ + m_))) < 1e-12)
q, ba, bs, ga, gs = 0.3, 0.4, 0.9, 0.2, 0.3
F = np.array([[0, ba, bs], [0, 0, 0], [0, 0, 0]])
V = np.array([[s_, 0, 0], [-q * s_, ga, 0], [-(1 - q) * s_, 0, gs]])
chk("B3", abs(spr(F @ np.linalg.inv(V)) - (q * ba / ga + (1 - q) * bs / gs)) < 1e-12)

# ワクチン
chk("pc", abs((1 - 1 / 2.5) / 0.75 - 0.8) < 1e-12 and (1 - 1 / 2.5) / 0.5 > 1)
za = bisect(lambda z: z - 0.55 * (1 - math.exp(-2.5 * z)), 1e-6, 1)
zl = bisect(lambda z: z - 0.4 * (1 - math.exp(-2.5 * z)) - 0.6 * (1 - math.exp(-0.625 * z)), 1e-6, 1)
chk("aon leaky", abs(za - 0.27) < 5e-3 and abs(zl - 0.354) < 2e-3 and zl > za)
# 微分方程式でも確かめる
def groups(w, k, beta=0.5, gam=0.2, i0=1e-7):
    f = lambda v: np.concatenate((-beta * k * v[:-1] * v[-1], [beta * v[-1] * (k @ v[:-1]) - gam * v[-1]]))
    y = rk4(f, list(w) + [i0], 0.1, 20000)[-1]
    return float(np.sum(w) - np.sum(y[:-1]))


chk("aon ode", abs(groups(np.array([0.55, 0.45]), np.array([1.0, 0])) - za) < 1e-4)
chk("leaky ode", abs(groups(np.array([0.4, 0.6]), np.array([1.0, 0.25])) - zl) < 1e-4)

# 接触の違う群
w, c = np.array([0.9, 0.1]), np.array([1.0, 6])
m1, m2 = w @ c, w @ c ** 2
K = np.outer(w * c, c) / m1
chk("hetero R0", abs(spr(K) - 3) < 1e-9 and abs(m2 / m1 - 3) < 1e-9)
chk("targeted", abs(spr(np.diag([1, 1 - 5 / 6]) @ K) - 1) < 1e-9)
w, c = np.array([0.8, 0.2]), np.array([1.0, 3])
K = np.outer(w * c, c) / (w @ c)
chk("B5", abs(spr(K) - 2.6 / 1.4) < 1e-9 and abs(spr(np.diag([1, 1 / 3]) @ K) - 1) < 1e-9)
# C1: ランダムな群構成で z <= z_h
rng = np.random.default_rng(3)
for _ in range(500):
    n = int(rng.integers(2, 6))
    w = rng.dirichlet(np.ones(n)); c = rng.uniform(0.1, 5, n); b_ = rng.uniform(0.2, 3)
    m, m2 = w @ c, w @ c ** 2
    R = b_ * m2 / m
    if R <= 1.02:
        continue
    lam = 50.0
    for _ in range(5000):
        lam = b_ / m * np.sum(w * c * (1 - np.exp(-c * lam)))
    zz = np.sum(w * (1 - np.exp(-c * lam)))
    chk("C1", zz < zstar(R) + 1e-9)

# 消滅確率
chk("minor", abs(0.4 ** 5 - 0.01024) < 1e-12)
q = bisect(lambda q: math.exp(-2.5 * (1 - q)) - q, 1e-9, 0.9)
chk("const q", abs(q - (1 - z)) < 1e-9 and abs(q - 0.107) < 1e-3)
q2 = bisect(lambda q: math.exp(-2 * (1 - q)) - q, 1e-9, 0.9)
chk("B4", abs(q2 - 0.203) < 1e-3 and abs(1 - q2 - zstar(2)) < 1e-9)

# 逆算と感度
phi = lambda z: -math.log(1 - z) / z
for zz, s in [(0.8926, 2.72), (0.99, 20.5), (0.8, 1.486)]:
    num = zz * (phi(zz + 1e-6) - phi(zz - 1e-6)) / 2e-6 / phi(zz)
    formula = zz / ((1 - zz) * (-math.log(1 - zz))) - 1
    chk("sens", abs(num - formula) < 1e-5 and abs(formula - s) < 0.05)
chk("B1", abs(phi(0.8) - 2.012) < 1e-3 and abs((phi(0.81) - phi(0.8)) - 0.037) < 2e-3)
chk("A1", abs(1 - (1 + math.log(2.97)) / 3 - 0.304) < 1e-3)

# C3: ガンマ分布の世代時間（畳み込みの乱数と式の比較は同じ式の確認にならないので、方程式を行列で解く）
def erlang_matrix(mn, nn, sigma, gamma, beta):
    k = mn + nn
    J = np.zeros((k, k))
    for i in range(mn):
        J[i, i] -= mn * sigma
        J[i + 1, i] += mn * sigma
    for j in range(mn, k):
        J[j, j] -= nn * gamma
        if j + 1 < k:
            J[j + 1, j] += nn * gamma
        J[0, j] += beta
    return J


for mn, nn in [(1, 1), (2, 3), (4, 2)]:
    sg, g, rho = 0.25, 0.2, 0.15
    R = (1 + rho / (mn * sg)) ** mn * rho / (g * (1 - (1 + rho / (nn * g)) ** (-nn)))
    chk("C3", abs(alpha(erlang_matrix(mn, nn, sg, g, R * g)) - rho) < 1e-9)

# 定理4.4: i0 -> 0 の単調な収束
for R in [2.5, 0.8, 1.0]:
    vals = [bisect(lambda z: z - 1 + (1 - i0) * math.exp(-R * z), 0, 1) for i0 in [1e-2, 1e-4, 1e-8]]
    chk("limit mono", vals[0] > vals[1] > vals[2])
    chk("limit val", abs(vals[2] - (zstar(R) if R > 1 else 0)) < 2e-3)

# 例題4.6: 付表の値で挟む
fa = lambda z: 0.55 * (1 - math.exp(-2.5 * z)) - z
fp = lambda z: 0.4 * (1 - math.exp(-2.5 * z)) + 0.6 * (1 - math.exp(-0.625 * z)) - z
chk("vaccine bracket", fa(0.24) > 0 > fa(0.28) and fp(0.32) > 0 > fp(0.36))
chk("vaccine roots", round(bisect(fa, 0.1, 0.9), 3) == 0.270 and round(bisect(fp, 0.1, 0.9), 3) == 0.354)

# 演習4.A4
sA, iA = rk4(lambda v: np.array([0.02 - 0.5 * v[0] * v[1] - 0.02 * v[0], 0.5 * v[0] * v[1] - 0.2 * v[1]]), [0.9, 0.1], 0.1, 20000)[-1]
chk("A4", abs(sA - 0.4) < 1e-6 and abs(iA - 0.06) < 1e-6)


# 演習4.B4(2) の挟み込み
q = bisect(lambda x: math.exp(-2 * (1 - x)) - x, 0.0, 0.5)
chk("B4 bracket", 0.200 < q < 0.204)


# 演習4.D1: beta(i)=beta0/(1+kappa i)
def d1_curve(s, R, k):
    a = k / R
    if k == 0:
        return 1 - s + math.log(s) / R
    if abs(a - 1) < 1e-12:
        return -s * math.log(s) - (1 - s) / R
    return (1 / (1 - a) + 1 / k) * s ** a - s / (1 - a) - 1 / k


def d1_run(R, k, s0, i0, gam=0.2):
    def f(v):
        inf = R * gam * v[0] * v[1] / (1 + k * v[1])
        return np.array([-inf, inf - gam * v[1]])
    y = rk4(f, [s0, i0], 0.1, 20000)
    return y[-1, 0], y[:, 1].max()


R = 2.5
prev = (1.0, 1.0)
for k, sref in [(0, 0.107209), (2.5, None), (5, 0.249958), (20, 0.350146)]:
    s0, i0 = 0.999, 0.001
    a = k / R
    sinf, peak = d1_run(R, k, s0, i0)
    u = np.linspace(sinf, s0, 200001)
    g = (1 + k - k * u) / (R * u ** (1 + a))
    integ = float(np.sum((g[1:] + g[:-1]) / 2 * np.diff(u)))
    chk(f"D1 final {k}", abs((1 - sinf) * sinf ** (-a) - (1 - s0 - i0) * s0 ** (-a) - integ) < 1e-5 * max(1, integ))
    if sref:
        chk(f"D1 sinf {k}", abs(sinf - sref) < 2e-6)
    z = 1 - bisect(lambda s: d1_curve(s, R, k), 1e-12, 1 / R)
    lim, _ = d1_run(R, k, 1 - 1e-7, 1e-7)
    chk(f"D1 limit curve {k}", abs((1 - lim) - z) < 1e-4 and z > 1 - 1 / R)
    print(" D1 kappa", k, "z=", round(z, 4), "peak", round(peak, 4))
    chk(f"D1 monotone {k}", z < prev[0] + 1e-12 and peak < prev[1])
    prev = (z, peak)
for k in (1e2, 1e4):
    z = 1 - bisect(lambda s: d1_curve(s, R, k), 0.05, 1 / R)
    print(" D1 large kappa", k, z)
chk("D1 kappa inf", abs(z - 0.6) < 2e-3)
for zz in (0.1, 0.5, 0.9, 0.99):
    chk(f"D1 phi {zz}", -math.log(1 - zz) / zz < 1 / (1 - zz))

print("checks done; failures:", len(fails))
sys.exit(1 if fails else 0)
