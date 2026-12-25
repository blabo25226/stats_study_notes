"""第7章の本文と解答の数値、恒等式、反例の確認。合わなければ非0で終わる。乱数は使わない
（任意の値を使う恒等式の確認だけ、固定シードの点を使う）。"""
import math
import sys

import numpy as np

g = 9.8
fails = []


def check(name, cond):
    if not cond:
        fails.append(name)
        print("NG", name)


def near(a, b, tol):
    return abs(a - b) <= tol


# 扉
Id = 20 * 0.9 ** 2 / 3
check("door I", near(Id, 5.4, 1e-9))
t = lambda I: math.sqrt(2 * (math.pi / 2) / (8.5 / I))
check("door t", near(t(Id), 1.41, 0.01))
check("bag near", near(2 * 0.05 ** 2, 0.005, 1e-9))
check("bag far", near(2 * 0.85 ** 2, 1.445, 1e-9) and near(t(Id + 1.445), 1.59, 0.01))


def inertia(ms, xs):
    return sum(m * (x @ x * np.eye(3) - np.outer(x, x)) for m, x in zip(ms, xs))


rng = np.random.default_rng(7)
ms = rng.uniform(0.5, 2, 6)
xs = rng.normal(size=(6, 3))
# ケーニッヒ、L=IΩ、K、n^T I n、平行軸、三角不等式
M = ms.sum()
R = (ms[:, None] * xs).sum(0) / M
s = xs - R
W = rng.normal(size=3)
V = rng.normal(size=3)
v = np.array([V + np.cross(W, si) for si in s])
K = 0.5 * sum(m * vi @ vi for m, vi in zip(ms, v))
Icm = inertia(ms, s)
check("koenig K", near(K, 0.5 * M * V @ V + 0.5 * W @ Icm @ W, 1e-9))
L = sum(m * np.cross(x, vi) for m, x, vi in zip(ms, xs, v))
check("koenig L", np.allclose(L, np.cross(R, M * V) + Icm @ W))
I0 = inertia(ms, xs)
check("parallel", np.allclose(I0, Icm + M * (R @ R * np.eye(3) - np.outer(R, R))))
n = rng.normal(size=3)
n /= np.linalg.norm(n)
check("nIn", near(n @ I0 @ n, sum(m * (x @ x - (x @ n) ** 2) for m, x in zip(ms, xs)), 1e-9))
ev = np.linalg.eigvalsh(I0)
check("triangle", ev[0] + ev[1] >= ev[2] - 1e-9)

# 任意の基準点の式（中心力の内力と任意の外力で、時間差分と比べる）
x = rng.normal(size=(4, 3))
u = rng.normal(size=(4, 3))
m4 = ms[:4]
Fex = rng.normal(size=(4, 3))
acc = Fex.copy()
for i in range(4):
    for j in range(4):
        if i != j:
            acc[i] += (x[j] - x[i]) * 0.7
acc /= m4[:, None]
P0, Pv, Pa = rng.normal(size=(3, 3))


def LP(dt):
    xx = x + u * dt + acc * dt ** 2 / 2
    uu = u + acc * dt
    rp = P0 + Pv * dt + Pa * dt ** 2 / 2
    vp = Pv + Pa * dt
    return sum(m * np.cross(a - rp, b - vp) for m, a, b in zip(m4, xx, uu))


h = 1e-5
lhs = (LP(h) - LP(-h)) / (2 * h)
Rm = (m4[:, None] * x).sum(0) / m4.sum()
rhs = sum(np.cross(a - P0, f) for a, f in zip(x, Fex)) - m4.sum() * np.cross(Rm - P0, Pa)
check("refpoint", np.allclose(lhs, rhs, atol=1e-6))
# 反例：加速する基準点
A, hh, mm = 2.0, 0.7, 1.3
def Lz(tt):
    r_rel = -np.array([A * tt ** 2 / 2, -hh, 0.0])
    v_rel = -np.array([A * tt, 0.0, 0.0])
    return mm * np.cross(r_rel, v_rel)[2]


check("cex accel", near(Lz(3.0), mm * hh * A * 3.0, 1e-12))

# 傾いた亜鈴と車輪
m, d, b, O = 1.1, 0.8, 0.6, 2.0
pts = [d * np.array([math.sin(b), 0, math.cos(b)])]
pts.append(-pts[0])
Lb = inertia([m, m], pts) @ np.array([0, 0, O])
check("dumbbell", np.allclose(Lb, [-2 * m * d * d * math.sin(b) * math.cos(b) * O, 0, 2 * m * d * d * math.sin(b) ** 2 * O]))
Om = 60 / 3.6 / 0.30
check("wheel Omega", near(Om, 56, 0.5))
check("wheel torque", near(2 * 0.01 * 0.20 * 0.05 * 56 ** 2, 0.63, 0.005))

# 転がり
ga = g * math.sin(math.radians(10))
check("g sin10", near(ga, 1.70, 0.005))
for kap, tt in ((0.4, 1.28), (0.5, 1.33), (1.0, 1.53), (0.0, 1.08)):
    check(f"roll {kap}", near(math.sqrt(2 * 1.0 / (ga / (1 + kap))), tt, 0.006))

# 一様な球の慣性モーメント（半径方向の積分を数値で）
rr = np.linspace(0, 1, 20001)
I_ball = 2 / 3 * np.trapz(rr ** 2 * 3 * rr ** 2, rr)
check("sphere", near(I_ball, 0.4, 1e-6))

# 振り子
L_eq = lambda h_: 1 / (12 * h_) + h_
T = lambda L_: 2 * math.pi * math.sqrt(L_ / g)
check("ruler end", near(T(L_eq(0.5)), 1.64, 0.005))
hm = 1 / math.sqrt(12)
check("ruler min", near(hm, 0.289, 5e-4) and near(L_eq(hm), 0.577, 5e-4) and near(T(L_eq(hm)), 1.53, 0.005))
hs = np.linspace(0.05, 0.5, 100001)
check("ruler argmin", near(hs[np.argmin(L_eq(hs))], hm, 1e-4))

# 固有値と不安定の速さ
I1, I2, I3 = 1.0, 2.0, 3.0
lam = math.sqrt((I3 - I2) * (I2 - I1) / (I1 * I3))
check("lambda", near(lam, 0.577, 5e-4))
check("period shift", near(4 * math.log(10) / lam, 55.061681 - 39.105734, 0.01))
for k in range(3):
    I = np.array([I1, I2, I3])
    w = np.zeros(3)
    w[k] = 1.0

    def f(o):
        return np.array([(I[1] - I[2]) * o[1] * o[2] / I[0], (I[2] - I[0]) * o[2] * o[0] / I[1],
                         (I[0] - I[1]) * o[0] * o[1] / I[2]])

    J = np.column_stack([(f(w + 1e-6 * e) - f(w - 1e-6 * e)) / 2e-6 for e in np.eye(3)])
    check(f"lin axis {k + 1}", (max(np.linalg.eigvals(J).real) > 0.5) == (k == 1))
# 退化した場合の解
I, J3, w0, eps = 1.0, 2.0, 1.0, 1e-3
nu = (J3 - I) * eps / I
tt = math.pi / nu
om = np.array([w0 * math.cos(nu * tt), w0 * math.sin(nu * tt), eps])
check("degenerate", np.allclose(om, [-w0, 0, eps], atol=1e-12))

# こま
Ma, a, hh = 0.10, 0.030, 0.030
I3t = Ma * a * a / 2
w3 = 30 * 2 * math.pi
mgh = Ma * g * hh
It = Ma * a * a / 4 + Ma * hh * hh
check("top I3", near(I3t, 4.5e-5, 1e-9))
check("top mgh", near(mgh, 0.029, 5e-4))
p0 = mgh / (I3t * w3)
check("top p", near(p0, 3.47, 0.01) and near(2 * math.pi / p0, 1.8, 0.05))
eps = It * mgh / (I3t * w3) ** 2
check("top eps", near(eps, 0.046, 5e-4) and near(It, 1.1e-4, 5e-6))
c = math.cos(math.radians(30))
p_ex = (I3t * w3 - math.sqrt((I3t * w3) ** 2 - 4 * It * mgh * c)) / (2 * It * c)
check("top exact", near(p_ex, 3.62, 0.005) and near(p0 * (1 + eps * c), 3.60, 0.005))
# 定常な歳差の式が dL/dt=τ と一致すること（成分で）
th, pp = 0.9, p_ex
It3 = np.diag([It, It, I3t])
pc = (I3t * w3 - math.sqrt((I3t * w3) ** 2 - 4 * It * mgh * math.cos(th))) / (2 * It * math.cos(th))
z = np.array([0, 0, 1.0])
e3 = np.array([math.sin(th), 0, math.cos(th)])
Omega = pc * z + (w3 - pc * math.cos(th)) * e3
Iw = It * (np.eye(3) - np.outer(e3, e3)) + I3t * np.outer(e3, e3)
Lv = Iw @ Omega
check("precession torque", np.allclose(np.cross(pc * z, Lv), mgh * np.cross(z, e3)))

# 地球
J2, CMR = 1.08263e-3, 0.3308
ratio = J2 / (CMR - J2)
check("earth", near(1 / ratio, 305, 1.0))
check("earth ex", near(1.08e-3 / 0.330, 3.3e-3, 5e-5))

# はしご
cot = lambda deg: 1 / math.tan(math.radians(deg))
check("ladder70", near(cot(70), 0.364, 5e-4) and near(cot(70) * 65, 23.7, 0.05) and cot(70) * 65 < 28)
dcrit = (28 / cot(60) - 5) / 20
check("ladder60", near(dcrit, 2.17, 0.006))

# 演習
check("yoyo", near(9.8 / 19, 0.516, 5e-4) and near(math.sqrt(2 / (9.8 / 19)), 1.97, 0.005))
check("freefall", near(math.sqrt(2 / 9.8), 0.45, 0.005))
check("ball", near((5 / 7) ** 2 * 1.4, 5 / 7, 1e-12))
check("box", near(math.degrees(math.atan(1 / 3)), 18.4, 0.05) and near(math.degrees(math.atan(0.5)), 26.6, 0.05))
Mw, Rw, hw = 2.0, 0.33, 0.10
I3w = Mw * Rw ** 2
om3 = 6 * math.pi
pw = Mw * g * hw / (I3w * om3)
Iw_ = Mw * Rw ** 2 / 2 + Mw * hw ** 2
check("bike", near(I3w, 0.22, 0.005) and near(pw, 0.48, 0.005) and near(2 * math.pi / pw, 13, 0.3))
check("bike eps", near(Iw_, 0.13, 0.002) and near(Iw_ * Mw * g * hw / (I3w * om3) ** 2, 0.015, 5e-4))
# 立方体の頂点
Ic = np.full((3, 3), -0.25) + np.eye(3) * (2 / 3 + 0.25)
g1 = np.linspace(0, 1, 41)
mid = (g1[1:] + g1[:-1]) / 2
pts = np.array(np.meshgrid(mid, mid, mid)).reshape(3, -1).T
Inum = (np.sum(pts ** 2) * np.eye(3) - pts.T @ pts) / len(pts)
check("cube I", np.allclose(Inum, Ic, atol=3e-4))
check("cube eig", np.allclose(np.linalg.eigvalsh(Ic), [1 / 6, 11 / 12, 11 / 12]))
check("cube L", near((11 / 12) / (math.sqrt(3) / 2), 1.06, 0.005))
# 2質点
I2m = inertia([1, 1], [np.array([1, 1, 0.0]), np.array([-1, -1, 0.0])])
check("two", np.allclose(I2m, 2 * np.array([[1, -1, 0], [-1, 1, 0], [0, 0, 2]])))
check("two eig", np.allclose(np.linalg.eigvalsh(I2m), [0, 4, 4]))
# 楕円積分の周期の展開（C2）：log の係数
def K_(m_):
    a_, b_ = 1.0, math.sqrt(1 - m_)
    while abs(a_ - b_) > 1e-15:
        a_, b_ = (a_ + b_) / 2, math.sqrt(a_ * b_)
    return math.pi / (2 * a_)


check("elliptic log", near(K_(1 - 1e-8), 0.5 * math.log(16 / 1e-8), 1e-6))
for J in (np.array([1.0, 2.0, 3.0]), np.array([0.7, 1.9, 2.3])):
    r31 = math.sqrt(J[0] * (J[1] - J[0]) / (J[2] * (J[2] - J[1])))
    for sg in (1, -1):
        om_ = np.array([0.8, -1.3, sg * r31 * 0.8])
        check("separatrix planes", near(2 * J[1] * 0.5 * (J @ om_ ** 2), np.sum((J * om_) ** 2), 1e-9))

# 一様な重力のモーメント
gv = np.array([0, 0, -g])
check("gravity torque", np.allclose(sum(np.cross(a_ - P0, m_ * gv) for m_, a_ in zip(ms, xs)), np.cross(R - P0, M * gv)))

# 床に触れる質点の速度と加速度（phi'=1.7, 一定でなくてもよい）
ar, f1, f2 = 0.8, 1.7, 0.9
pos = lambda t_: (lambda p: np.array([ar * (p - math.sin(p)), ar * (1 - math.cos(p))]))(f1 * t_ + f2 * t_ ** 2 / 2)
dt = 1e-4
check("contact v", np.allclose((pos(dt) - pos(-dt)) / (2 * dt), 0, atol=1e-6))
check("contact a", np.allclose((pos(dt) - 2 * pos(0) + pos(-dt)) / dt ** 2, [0, ar * f1 ** 2], atol=1e-5))

# C2(3) の b^2-a^2 と、a=b になる例
for J, w_, e_ in (((1.0, 2.0, 3.0), 1.0, 0.1), ((0.9, 1.4, 2.0), 1.3, 0.2), ((1.0, 2.5, 3.0), 1.0, 0.01)):
    J1, J2_, J3_ = J
    o = np.array([e_, w_, e_])
    k2, l2 = np.array(J) @ o ** 2, np.array(J) ** 2 @ o ** 2
    a2 = (J3_ * k2 - l2) / (J2_ * (J3_ - J2_))
    b2 = (l2 - J1 * k2) / (J2_ * (J2_ - J1))
    d_ = (J3_ - J1) * e_ ** 2 / (J2_ * (J2_ - J1) * (J3_ - J2_)) * (J3_ * (J3_ - J2_) - J1 * (J2_ - J1))
    check(f"a b {J}", near(b2 - a2, d_, 1e-10))

# D1: 分離線の近くの1回の反転で、L のまわりに |L|/I2 で回る系から見た e3 は角 2δ だけ移る
J = np.array([1.0, 2.0, 3.0])


def skew(v_):
    return np.array([[0, -v_[2], v_[1]], [v_[2], 0, -v_[0]], [-v_[1], v_[0], 0]])


def deriv(Q_, o):
    return Q_ @ skew(o), -np.cross(o, J * o) / J


e_ = 1e-5
o = np.array([e_, 1.0, e_])
Qm = np.eye(3)
Ls = J * o
A_, B_ = J[2] * (J @ o ** 2) - Ls @ Ls, Ls @ Ls - J[0] * (J @ o ** 2)
a2, b2 = A_ / (J[1] * (J[2] - J[1])), B_ / (J[1] * (J[1] - J[0]))
ps = math.sqrt((J[2] - J[1]) * (J[1] - J[0]) / (J[0] * J[2]))
half = 2 * K_(min(a2, b2) / max(a2, b2)) / (ps * math.sqrt(max(a2, b2)))
ns = 20000
dt = half / ns
for _ in range(ns):
    k1 = deriv(Qm, o)
    k2_ = deriv(Qm + dt / 2 * k1[0], o + dt / 2 * k1[1])
    k3 = deriv(Qm + dt / 2 * k2_[0], o + dt / 2 * k2_[1])
    k4 = deriv(Qm + dt * k3[0], o + dt * k3[1])
    Qm = Qm + dt / 6 * (k1[0] + 2 * k2_[0] + 2 * k3[0] + k4[0])
    o = o + dt / 6 * (k1[1] + 2 * k2_[1] + 2 * k3[1] + k4[1])
u_ = Ls / np.linalg.norm(Ls)
ang = -np.linalg.norm(Ls) / J[1] * half
RL = np.eye(3) + math.sin(ang) * skew(u_) + (1 - math.cos(ang)) * skew(u_) @ skew(u_)
rel = RL @ Qm
delta = math.atan(math.sqrt(J[2] * (J[1] - J[0]) / (J[0] * (J[2] - J[1]))))
check("flip e3", near(rel[2, 2], math.cos(2 * delta), 1e-3))
check("flip e1", near(rel[0, 0], -math.cos(2 * delta), 1e-3))

print("PASS" if not fails else f"FAIL {len(fails)}")
sys.exit(1 if fails else 0)
