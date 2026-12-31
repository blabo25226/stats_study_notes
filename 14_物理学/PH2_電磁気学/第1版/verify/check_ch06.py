"""第6章の本文と解答の数値・恒等式・反例を、式の写しではない方法（数値積分、差分、軌道の積分）で確かめる。

不一致なら非0で終わる。乱数は、恒等式を確かめる点を選ぶためだけに使う（seed 固定）。
"""
import math
import pathlib
import sys

import numpy as np

MU0 = 4e-7 * math.pi
EPS0 = 1 / (MU0 * 299792458.0**2)
rng = np.random.default_rng(6)
failed = []


def check(name, value, target, tol, absolute=False):
    err = np.max(np.abs(np.asarray(value) - np.asarray(target)))
    if not absolute:
        err /= np.max(np.abs(np.asarray(target)))
    if not err <= tol:
        failed.append(name)
    print(("ok " if err <= tol else "NG ") + f"{name}: err={err:.2e}")


def cross(a, b):
    return np.cross(a, b)


def jac(F, x, h=1e-5):
    """J[i, j] = d F_i / d x_j（中心差分）。"""
    return np.array([(F(x + h * e) - F(x - h * e)) / (2 * h) for e in np.eye(3)]).T


def curl(F, x, h=1e-5):
    J = jac(F, x, h)
    return np.array([J[2, 1] - J[1, 2], J[0, 2] - J[2, 0], J[1, 0] - J[0, 1]])


def div(F, x, h=1e-5):
    return np.trace(jac(F, x, h))


GL_X, GL_W = np.polynomial.legendre.leggauss(400)


def gl(a, b):
    return (a + b) / 2 + (b - a) / 2 * GL_X, (b - a) / 2 * GL_W


class Loop:
    """円の導線。中心 c、法線 n、半径 a、電流 I。台形則（周期関数なので速く収束する）。"""

    def __init__(self, a, c=(0, 0, 0), n=(0, 0, 1), I=1.0, M=600):
        n = np.array(n, float) / np.linalg.norm(n)
        e1 = cross(n, [1.0, 0, 0] if abs(n[0]) < 0.9 else [0, 1.0, 0])
        e1 /= np.linalg.norm(e1)
        e2 = cross(n, e1)
        t = 2 * math.pi * np.arange(M) / M
        self.p = np.array(c, float) + a * (np.outer(np.cos(t), e1) + np.outer(np.sin(t), e2))
        self.dl = a * (-np.outer(np.sin(t), e1) + np.outer(np.cos(t), e2)) * 2 * math.pi / M
        self.I = I

    def B(self, x):
        xi = x - self.p
        return MU0 * self.I / (4 * math.pi) * np.sum(
            cross(self.dl, xi) / np.linalg.norm(xi, axis=1)[:, None] ** 3, axis=0)

    def force_in(self, field):
        return self.I * sum(cross(d, field(p)) for p, d in zip(self.p, self.dl))

    def torque_in(self, field):
        return self.I * sum(cross(p, cross(d, field(p))) for p, d in zip(self.p, self.dl))


# ---- ドリフトの式 (6.2)：運動方程式を RK4 で積分して比べる ----
q, m = -2.0, 1.5
E = np.array([0.3, -0.2, 0.5])
B = np.array([0.4, 0.8, -0.6])
v0 = np.array([0.7, 0.1, -0.4])
Bn = np.linalg.norm(B)
b = B / Bn
u = cross(E, B) / Bn**2
Om = q * Bn / m
w0 = (v0 - u) - ((v0 - u) @ b) * b
v, t, h = v0.copy(), 0.0, 1e-3
f = lambda v: q / m * (E + cross(v, B))
for _ in range(5000):
    k1 = f(v); k2 = f(v + h / 2 * k1); k3 = f(v + h / 2 * k2); k4 = f(v + h * k3)
    v = v + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    t += h
formula = u + (v0 @ b + q * (E @ b) * t / m) * b + math.cos(Om * t) * w0 + math.sin(Om * t) * cross(w0, b)
check("drift formula", v, formula, 1e-9)

# 分極ドリフト（反例6.3）：1周の平均の速度
qq, mm, B0, E0, T = 1.0, 1.0, 2.0, 1.0, 3.0
acc = lambda t, v: qq / mm * (np.array([0, E0 * t / T, 0]) + cross(v, [0, 0, B0]))
period = 2 * math.pi / (qq * B0 / mm)
N = 4000
h = period / N
v, t, s = np.array([0.2, 0.1, 0]), 0.0, np.zeros(3)
for i in range(N):
    k1 = acc(t, v); k2 = acc(t + h / 2, v + h / 2 * k1); k3 = acc(t + h / 2, v + h / 2 * k2); k4 = acc(t + h, v + h * k3)
    new = v + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    s += (v + new) / 2 * h
    v, t = new, t + h
check("polarization drift", s[1] / period, mm * E0 / (qq * B0**2 * T), 1e-6)

# ---- 例題6.1 ----
wc = 1.60e-19 * 5.0e-5 / 9.11e-31
check("helix omega", wc, 8.8e6, 0.01)
check("helix radius", 5.0e5 / wc, 0.057, 0.01)
check("helix period", 2 * math.pi / wc, 7.2e-7, 0.01)
check("helix pitch", 1e6 * math.cos(math.pi / 6) * 2 * math.pi / wc, 0.62, 0.01)

# ---- ビオ・サバール（体積の電流）：J = curl(psi z方向) の回転対称な流れ ----
# J = curl(g(r^2) ẑ), g = (1-r^2)^6 は C^5 で台は単位球、div J = 0
def J(p):
    r2 = np.sum(p * p, axis=-1)
    dg = np.where(r2 < 1, -6 * (1 - r2) ** 5, 0.0)
    return np.stack([2 * dg * p[..., 1], -2 * dg * p[..., 0], 0 * dg], axis=-1)


ct, wct = np.polynomial.legendre.leggauss(40)
ph = 2 * math.pi * np.arange(48) / 48
st = np.sqrt(1 - ct**2)
dirs = np.stack([np.outer(st, np.cos(ph)), np.outer(st, np.sin(ph)), np.outer(ct, np.ones_like(ph))], axis=-1)
dw = np.outer(wct, np.full(48, 2 * math.pi / 48))


def B_vol(x):
    """x を中心の球座標で (a) の積分を行う（特異性が消える）。MU0 = 1。"""
    R = np.linalg.norm(x) + 1.0
    rs, wr = np.polynomial.legendre.leggauss(160)
    rs, wr = (rs + 1) * R / 2, wr * R / 2
    out = np.zeros(3)
    for r, w in zip(rs, wr):
        p = x + r * dirs  # x - xi = r'
        xi_hat = -dirs
        out += w * np.sum(cross(J(p), xi_hat) * dw[..., None], axis=(0, 1))
    return out / (4 * math.pi)


x = np.array([0.3, -0.2, 0.4])
check("curl B = J (vol)", curl(B_vol, x, 2e-3), J(x), 2e-2)
check("div B = 0 (vol)", div(B_vol, x, 2e-3), 0, 2e-2, absolute=True)

# ---- 切れ端の余分な項 (6.4), (6.5) ----
ell, I = 0.7, 1.0
zq, zw = gl(-ell, ell)


def B_seg(x):
    xi = x - np.stack([0 * zq, 0 * zq, zq], axis=1)
    return MU0 * I / (4 * math.pi) * np.sum(
        zw[:, None] * cross(np.array([0, 0, 1.0]), xi) / np.linalg.norm(xi, axis=1)[:, None] ** 3, axis=0)


x = np.array([0.5, 0.3, 0.2])
s = math.hypot(x[0], x[1])
formula = MU0 * I / (4 * math.pi * s) * ((ell - x[2]) / math.hypot(s, ell - x[2]) + (ell + x[2]) / math.hypot(s, ell + x[2]))
check("segment field", B_seg(x) @ np.array([-x[1], x[0], 0]) / s, formula, 1e-10)
xp, xm = x - [0, 0, ell], x + [0, 0, ell]
extra = MU0 * I / (4 * math.pi) * (xp / np.linalg.norm(xp) ** 3 - xm / np.linalg.norm(xm) ** 3)
check("segment curl", curl(B_seg, x), extra, 1e-6)
x = np.array([0.5, 0, 0])
check("segment curl z at midplane", curl(B_seg, x)[2], -MU0 * I * ell / (2 * math.pi * (0.25 + ell**2) ** 1.5), 1e-6)

# 閉じた輪では curl B = 0、鏡映の規則
loop = Loop(1.0, n=(0, 0, 1))
x = np.array([0.4, 0.3, 0.5])
check("loop curl", curl(loop.B, x) / MU0, 0, 1e-6, absolute=True)
check("loop div", div(loop.B, x) / MU0, 0, 1e-6, absolute=True)
tilt = Loop(0.8, c=(0.2, 0.1, -0.3), n=(1, 2, 2))
O = np.diag([1.0, -1.0, 1.0])
refl = Loop(0.8)
refl.p, refl.dl = tilt.p @ O, tilt.dl @ O
x = np.array([1.1, 0.4, 0.6])
check("axial vector rule", refl.B(x), np.linalg.det(O) * O @ tilt.B(O.T @ x), 1e-12)

# 円の軸の上、正方形、直線
z = 0.6
check("on-axis (6.7)", loop.B(np.array([0, 0, z]))[2], MU0 / (2 * (1 + z * z) ** 1.5), 1e-12)
corners = [np.array(p, float) for p in ((1, -1, 0), (1, 1, 0), (-1, 1, 0), (-1, -1, 0))]
tq, tw = gl(0, 1)
Bsq = np.zeros(3)
for i in range(4):
    p0, p1 = corners[i], corners[(i + 1) % 4]
    xi = -(p0 + np.outer(tq, p1 - p0))
    Bsq += MU0 / (4 * math.pi) * np.sum(tw[:, None] * cross(p1 - p0, xi) / np.linalg.norm(xi, axis=1)[:, None] ** 3, axis=0)
check("square center", Bsq[2], math.sqrt(2) * MU0 / math.pi, 1e-12)
check("square/circle", Bsq[2] / (MU0 / 2), 0.90, 0.005)
check("10A at 1cm", 2e-7 * 10 / 0.01, 2e-4, 1e-12)
check("A2 current", 2 * math.pi * 0.01 * 5e-5 / MU0, 2.5, 1e-9)
check("A2 line", MU0 * 500 / (2 * math.pi * 20), 5e-6, 1e-9)
check("solenoid helix ratio", 1 / (2 * math.pi * 1000 * 0.02), 0.01, 0.25)

# ---- ヘルムホルツ、勾配コイル ----
pair = lambda z, d, s2=1: Loop(1, c=(0, 0, d / 2)).B(np.array([0, 0, z]))[2] + s2 * Loop(1, c=(0, 0, -d / 2)).B(np.array([0, 0, z]))[2]
B0 = pair(0, 1)
check("helmholtz center", B0, (4 / 5) ** 1.5 * MU0, 1e-12)
check("helmholtz 4th order", (1 - pair(0.05, 1) / B0) / 0.05**4, 144 / 125, 0.02)
check("helmholtz 0.2a", 1 - pair(0.2, 1) / B0, 0.002, 0.15)
check("helmholtz example", (4 / 5) ** 1.5 * MU0 * 130 * 1.0 / 0.15, 7.8e-4, 0.005)
d, h = 1.3, 1e-4
check("B2 gradient", (pair(h, d, -1) - pair(-h, d, -1)) / (2 * h), 3 * MU0 * (d / 2) / (1 + d * d / 4) ** 2.5, 1e-6)
d, h = math.sqrt(3), 0.02
third = (pair(2 * h, d, -1) - 2 * pair(h, d, -1) + 2 * pair(-h, d, -1) - pair(-2 * h, d, -1)) / (2 * h**3)
third1 = (pair(2 * h, 1.0, -1) - 2 * pair(h, 1.0, -1) + 2 * pair(-h, 1.0, -1) - pair(-2 * h, 1.0, -1)) / (2 * h**3)
check("B2 third derivative vanishes at sqrt3", third / third1, 0, 2e-3, absolute=True)

# 同軸線：磁束を差分でない数値積分で、L'C' = mu0 eps0
a, bb = 1.0, 2.7
sq, sw = gl(a, bb)
Lp = np.sum(sw * MU0 / (2 * math.pi * sq))
Cp = 2 * math.pi * EPS0 / np.sum(sw / sq)
check("coax L'C'", Lp * Cp, MU0 * EPS0, 1e-12)

# B1 のベクトルポテンシャル
a, bb = 1.0, 2.0
Az = lambda s: MU0 / (4 * math.pi) * (1 - s * s) + MU0 / (2 * math.pi) * math.log(bb) if s <= a else MU0 / (2 * math.pi) * math.log(bb / s)
for s, Bt in ((0.5, MU0 * 0.5 / (2 * math.pi)), (1.5, MU0 / (2 * math.pi * 1.5))):
    A = lambda p: np.array([0, 0, Az(math.hypot(p[0], p[1]))])
    check(f"B1 curl A at s={s}", curl(A, np.array([s, 0.0, 0.0]))[1], Bt, 1e-7)

# 一様な場の2つのポテンシャル、半径 R の周回積分
A1 = lambda p: 0.5 * cross([0, 0, 1.3], p)
A2 = lambda p: np.array([0, 1.3 * p[0], 0])
x = rng.normal(size=3)
check("uniform gauges", curl(A1, x), curl(A2, x), 1e-8)

# ---- 双極子の遠方と誤差の次数 ----
tilt = Loop(0.3, c=(0.05, -0.02, 0.04), n=(1, 1, 2))
mvec = 0.5 * np.sum(cross(tilt.p, tilt.dl), axis=0)
area = math.pi * 0.09
check("m = I S n", mvec, area * np.array([1, 1, 2]) / math.sqrt(6), 1e-10)
rhat = np.array([0.6, -0.48, 0.64])
errs = []
for r in (4.0, 8.0):
    dip = MU0 / (4 * math.pi) * (3 * (mvec @ rhat) * rhat - mvec) / r**3
    errs.append(np.linalg.norm(tilt.B(r * rhat) - dip))
check("dipole remainder order", math.log2(errs[0] / errs[1]), 4, 0.15, absolute=True)

# ---- 力とモーメント：非一様な場の中の小さな輪 ----
def Bext(p):  # div = 0、curl != 0 の一般の場
    x, y, z = p
    return np.array([0.3 + 0.5 * x + 0.2 * y - 0.1 * z, -0.4 + 0.7 * x - 0.8 * y + 0.3 * z,
                     0.9 - 0.2 * x + 0.6 * y + 0.3 * z])


small = Loop(0.01, n=(1, 2, -1))
mv = 0.5 * np.sum(cross(small.p, small.dl), axis=0)
grad = lambda p: np.array(mv @ Bext(p))
g = np.array([(grad(1e-4 * e) - grad(-1e-4 * e)) / 2e-4 for e in np.eye(3)])
check("F = grad(m.B) with curl B != 0", small.force_in(Bext), g, 1e-8)
check("torque m x B", small.torque_in(Bext), cross(mv, Bext(np.zeros(3))), 1e-8)
yz = Loop(0.01, n=(1, 0, 0))
m1 = 0.5 * np.sum(cross(yz.p, yz.dl), axis=0)
check("cex curl: force is 0", yz.force_in(lambda p: np.array([0, 0, 2.0 * p[0]])) / m1[0], 0, 1e-9, absolute=True)
check("cex div: force is 0", yz.force_in(lambda p: np.array([2.0 * p[0], 0, 0])) / m1[0], 0, 1e-9, absolute=True)

# ---- 2つの閉じた回路の力（傾いた輪どうし）と要素の反例 ----
L1 = Loop(1.0, n=(0, 0.3, 1), M=300)
L2 = Loop(0.6, c=(0.7, -0.5, 1.1), n=(1, 0.2, 0.4), M=300)
F1 = L1.force_in(L2.B)
F2 = L2.force_in(L1.B)
check("action-reaction", F1, -F2, 1e-9)
xi = L1.p[:, None, :] - L2.p[None, :, :]
r3 = np.linalg.norm(xi, axis=2) ** 3
dd = L1.dl @ L2.dl.T
check("F1 formula", -MU0 / (4 * math.pi) * np.einsum("ij,ijk->k", dd / r3, xi), F1, 1e-9)
ex, ey = np.array([1.0, 0, 0]), np.array([0, 1.0, 0])
check("element 1", cross(ex, cross(ey, -ex)), -ey, 1e-12)
check("element 2", cross(ey, cross(ex, ex)), 0, 1e-12, absolute=True)
check("parallel wires 1A 1m", MU0 / (2 * math.pi), 2e-7, 1e-12)

# B4：同軸の2つの輪の力（直接の積分）と双極子の式
N, a, r = 100, 0.01, 0.1
A = Loop(a, I=N, M=400)
Bt = Loop(a, c=(0, 0, r), I=N, M=400)
F = Bt.force_in(A.B)[2]
m = N * math.pi * a * a
dipF = -3 * MU0 * m * m / (2 * math.pi * r**4)
check("B4 value", dipF, -5.9e-6, 0.01)
check("B4 direct integral vs dipole (rel < a/r)", F, dipF, a / r)

# ---- 収支：円の輪を z 方向に動かす（磁束を面積分で計算） ----
src = Loop(1.0, I=5.0)  # 固定した磁石の役
coil = lambda z: Loop(0.4, c=(0, 0, z), M=200)
def flux(z):
    rq, rw = gl(0, 0.4)
    rq, rw = rq[::8], None
    rr, ww = np.polynomial.legendre.leggauss(40)
    rr, ww = (rr + 1) * 0.2, ww * 0.2
    return sum(w * 2 * math.pi * r * src.B(np.array([r, 0, z]))[2] for r, w in zip(rr, ww))


z0, h = 0.7, 1e-4
check("budget F = I dPhi/dz", coil(z0).force_in(src.B)[2], (flux(z0 + h) - flux(z0 - h)) / (2 * h), 1e-7)

# 例題6.4
dPhi = 100 * math.pi * 0.01**2 * 2.0
check("lift dPhi/dz", dPhi, 0.063, 0.01)
check("lift mass", dPhi / 9.8, 6.4e-3, 0.01)
check("lift battery", 2.0 + dPhi * 0.1, 2.006, 1e-3)

# ---- ソレノイド（C1）と同じ値を輪の重ね合わせで ----
a, L, n = 1.0, 6.0, 1.0
zz, zw = np.polynomial.legendre.leggauss(80)
zz, zw = zz * L / 2, zw * L / 2
loops = [Loop(a, c=(0, 0, z), M=200) for z in zz]
Bsol = lambda p: sum(w * n * l.B(p) for l, w in zip(loops, zw))
for z in (0.0, L / 2):
    formula = MU0 * n / 2 * ((z + L / 2) / math.hypot(a, z + L / 2) - (z - L / 2) / math.hypot(a, z - L / 2))
    check(f"finite solenoid z={z}", Bsol(np.array([0, 0, z]))[2], formula, 1e-9)
check("C1 expansion", 1 - 100 / math.sqrt(100**2 + 4), 2 / 100**2, 0.001)
z, s = 2.0, 0.02
dBz = (Bsol(np.array([0, 0, z + 1e-4]))[2] - Bsol(np.array([0, 0, z - 1e-4]))[2]) / 2e-4
check("B_s = -(s/2) dBz/dz", Bsol(np.array([s, 0, z]))[0], -s / 2 * dBz, 1e-3)

# 演習6.6, 6.2, 6.10, 6.11, 6.12
check("Hall", 1 / (8.5e28 * 1.6e-19 * 1e-4), 7.4e-7, 0.01)
Lc, Mc, g1, gg = 0.5, 0.2, 0.3, 9.8
I0 = Mc * gg / g1
z, v, t, h = 0.01, 0.0, 0.0, 1e-4
acc = lambda z: ((I0 - g1 * z / Lc) * g1 - Mc * gg) / Mc
while True:
    vn = v + h * acc(z + h / 2 * v)
    zn = z + h * (v + vn) / 2
    t += h
    if v < 0 <= vn:
        break
    v, z = vn, zn
check("C2 period", 2 * t, 2 * math.pi / (g1 / math.sqrt(Lc * Mc)), 1e-3)
qv, mv_, Bv, X1, Y, rho = 1.0, 2.0, 3.0, 0.4, -0.7, 0.25
om = qv * Bv / mv_
for t in (0.3, 1.9):
    x, y = X1 + rho * math.cos(om * t), Y - rho * math.sin(om * t)
    vx, vy = -rho * om * math.sin(om * t), -rho * om * math.cos(om * t)
    check("C3 Lz", mv_ * (x * vy - y * vx) + qv * Bv / 2 * (x * x + y * y), qv * Bv / 2 * (X1**2 + Y**2 - rho**2), 1e-12)
mirror = lambda p: np.array([-p[0] * p[2], -p[1] * p[2], 1 + p[2] ** 2 - (p[0] ** 2 + p[1] ** 2) / 2])
x = rng.normal(size=3)
check("D1 div", div(mirror, x), 0, 1e-7, absolute=True)
check("D1 curl", curl(mirror, x), 0, 1e-7, absolute=True)

# ---- 図の式 ----
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import fig_ch06  # noqa: E402  （読み込むと図を作り直す）

check("figure wire", fig_ch06.wire(np.array([0.5, 1.0, 2.0])), [0.5, 1.0, 0.5], 1e-12)
check("figure pair", fig_ch06.pair(0.3, 1.0), pair(0.3, 1) / MU0, 1e-12)
tex = (pathlib.Path(__file__).resolve().parent.parent / "parts" / "ch06.tex").read_text(encoding="utf-8")
assert "domain=0:1080,samples=181" in tex and r"({\t*pi/180-sin(\t)},{1-cos(\t)})" in tex  # サイクロイドの式と点の数

# 命題6.boris の角（電荷の符号つき）：×b は -i 倍、v+ = (1-iτ)/(1+iτ) v-
for q in (1.0, -1.0):
    tau = 0.5 * q * 0.8 * 1.3  # q h |B| / (2m)
    bvec = np.array([0.0, 0.0, tau])
    vm = np.array([0.3, -0.7, 0.0])
    vp = vm + cross(vm + cross(vm, bvec), 2 * bvec / (1 + bvec @ bvec))
    zp = (1 - 1j * tau) / (1 + 1j * tau) * complex(vm[0], vm[1])
    check(f"boris complex rotation q={q:+.0f}", [vp[0], vp[1]], [zp.real, zp.imag], 1e-12)

if failed:
    sys.exit(f"failed: {failed}")
print("all checks passed")
