"""第6章「非慣性系」の本文と解答の数値・恒等式・有限の反例を assert で確かめる。

使い方: python verify/check_ch06.py   （不一致があれば AssertionError で非0終了）

乱数は使わない（恒等式の確認点は固定値）。数値解との一致は有限個の条件で確かめるだけで、
証明の代わりにはならない。
"""
import math

import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp

pi = math.pi
g = 9.8
W = 2 * pi / 86164
RE = 6.37e6


def near(value, printed, rel=5e-3):
    assert math.isclose(value, printed, rel_tol=rel), (value, printed)


def ivp(f, t1, y0, **kw):
    kw = {"rtol": 1e-12, "atol": 1e-14, "method": "DOP853", **kw}
    s = solve_ivp(f, (0, t1), y0, **kw)
    assert s.status >= 0
    return s


def skew(w):
    return np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]], dtype=float)


# ---------- 6.1 発車する電車 ----------
near(math.degrees(math.atan(1.0 / g)), 5.8)
near(math.hypot(g, 1.0), 9.85)

# ---------- 角速度ベクトルと運動方程式（記号計算） ----------
t = sp.symbols("t")


def Rz(a):
    return sp.Matrix([[sp.cos(a), -sp.sin(a), 0], [sp.sin(a), sp.cos(a), 0], [0, 0, 1]])


def Rx(a):
    return sp.Matrix([[1, 0, 0], [0, sp.cos(a), -sp.sin(a)], [0, sp.sin(a), sp.cos(a)]])


def vec(A):
    return sp.Matrix([A[2, 1], A[0, 2], A[1, 0]])


R = Rz(t**2) * Rx(sp.sin(t))
A = R.T * R.diff(t)
B = R.diff(t) * R.T
rp = sp.Matrix([t, sp.cos(t), t**3])
X = sp.Matrix([sp.exp(t), t**2, 0])
r = X + R * rp
for tv in [0.3, 1.1, -0.7]:
    f = lambda M: np.array(M.subs(t, tv).evalf(), dtype=float)
    a, b, Rn = f(A), f(B), f(R)
    assert np.allclose(a, -a.T)
    om = np.array([a[2, 1], a[0, 2], a[1, 0]])
    Om = np.array([b[2, 1], b[0, 2], b[1, 0]])
    assert np.allclose(Om, Rn @ om)
    omdot = f(vec(A).diff(t)).ravel()
    q, qd, qdd = f(rp).ravel(), f(rp.diff(t)).ravel(), f(rp.diff(t, 2)).ravel()
    lhs = Rn.T @ (f(r.diff(t, 2)).ravel() - f(X.diff(t, 2)).ravel())
    rhs = qdd + 2 * np.cross(om, qd) + np.cross(om, np.cross(om, q)) + np.cross(omdot, q)
    assert np.allclose(lhs, rhs)

# 鏡映を掛けると符号が逆になる
P = np.diag([1.0, 1.0, -1.0])
th, w0 = 0.7, 1.3
Q0 = np.array(Rz(th).evalf(), dtype=float)
Qd = w0 * skew([0, 0, 1]) @ Q0
Rm, Rmd = P @ Q0, P @ Qd
assert np.allclose(Rm.T @ Rmd, skew([0, 0, w0]))
assert np.allclose(Rmd @ Rm.T, skew(-Rm @ np.array([0, 0, w0])))

# 回る座標系のエネルギーの時間変化（任意の時間変化する角速度）
U = lambda q: 0.5 * q @ np.diag([1.0, 2.0, 3.0]) @ q
dU = lambda q: np.diag([1.0, 2.0, 3.0]) @ q
omf = lambda s: np.array([0.3 * s, 0.2, 0.5 + 0.1 * s * s])
omd = lambda s: np.array([0.3, 0.0, 0.2 * s])


def rot_rhs(s, y):
    q, v = y[:3], y[3:]
    o, od = omf(s), omd(s)
    acc = -dU(q) - 2 * np.cross(o, v) - np.cross(o, np.cross(o, q)) - np.cross(od, q)
    return np.r_[v, acc]


def Ep(s, y):
    q, v = y[:3], y[3:]
    c = np.cross(omf(s), q)
    return 0.5 * v @ v + U(q) - 0.5 * c @ c


s = ivp(rot_rhs, 2.0, [1, 0, 0.5, 0, 0.3, 0], dense_output=True)
for tv in [0.5, 1.2, 1.9]:
    h = 1e-5
    num = (Ep(tv + h, s.sol(tv + h)) - Ep(tv - h, s.sol(tv - h))) / (2 * h)
    y = s.sol(tv)
    ana = -(y[3:] + np.cross(omf(tv), y[:3])) @ np.cross(omd(tv), y[:3])
    near(num, ana, 1e-5)

# ---------- 6.3 地球 ----------
near(W, 7.29e-5)
near(W**2 * RE, 0.034)
f35 = 2 * W * math.sin(math.radians(35))
near(f35, 8.4e-5)
near(2 * pi / f35 / 3600, 21, 1e-2)
near(0.2 / f35 / 1000, 2.4, 1e-2)
near(W * 100, 0.0073)
lt = math.radians(35.7)
near(86164 / math.sin(lt) / 3600, 41)
near(math.degrees(W * math.sin(lt)) * 3600, 8.8)


# 自由落下：地球を球とし、遠心力の場所による変化も残した式と、本文の公式を比べる
def fall(lat, h):
    GM = 3.986e14
    om = np.array([0.0, W * math.cos(lat), W * math.sin(lat)])
    # 鉛直（引力＋遠心力の逆向き）を z とする。地心から観測点へのベクトルは少し南北に傾く
    gr = GM / RE**2
    # 地心の緯度 psi を、合力の向きが緯度 lat になるように解く
    psi = lat
    for _ in range(50):
        ax = W**2 * RE * math.cos(psi)
        down = -gr * np.array([math.cos(psi), math.sin(psi)]) + ax * np.array([1, 0])
        err = lat - math.atan2(-down[1], -down[0])
        psi += err
    # 観測点の位置（地上の座標：東、北、上）
    d = psi - lat
    P0 = RE * np.array([0.0, math.sin(d), math.cos(d)])

    def acc(q):
        R3 = P0 + q
        return -GM * R3 / np.linalg.norm(R3) ** 3 - np.cross(om, np.cross(om, R3))

    g0 = -acc(np.zeros(3))
    assert abs(g0[1]) < 1e-9

    def rhs(s_, y):
        q, v = y[:3], y[3:]
        return np.r_[v, acc(q) - 2 * np.cross(om, v)]

    ev = lambda s_, y: y[2]
    ev.terminal = True
    sol = solve_ivp(rhs, (0, 20), [0, 0, h, 0, 0, 0], method="DOP853", rtol=1e-12, atol=1e-12, events=ev)
    return sol.y_events[0][0][0], sol.t_events[0][0], g0[2]


lat = lt
x, T, ge = fall(lat, 100.0)
d_formula = 2 * math.sqrt(2) / 3 * W * math.cos(lat) * math.sqrt(100.0**3 / ge)
near(x, d_formula, 2e-3)
near(2 * math.sqrt(2) / 3 * W * math.cos(lat) * math.sqrt(1e6 / g), 0.018, 2e-2)
near(math.sqrt(200 / g), 4.5, 5e-3)
near((2 * math.sqrt(2) / 3) / math.sqrt(2), 2 / 3, 1e-12)

# 線形の式の誤差評価
om = np.array([0.0, 0.6, 0.8]) * 0.3
s = ivp(lambda s_, y: np.r_[y[3:], np.array([0, 0, -g]) - 2 * np.cross(om, y[3:])], 3.0, [0, 0, 100, 0, 0, 0],
        dense_output=True)
for tv in np.linspace(0.1, 3, 20):
    q = s.sol(tv)[:3]
    main = np.array([g * om[1] * tv**3 / 3, 0, 100 - g * tv**2 / 2])
    assert np.linalg.norm(q - main) <= (om @ om) * g * tv**4 / 6 * (1 + 1e-9)

# 慣性系（赤道、角運動量の保存）：回転角の差が Ω g T^3 / 3
GM = 3.986e14
h = 100.0
ha = (RE + h) ** 2 * W
s = ivp(lambda s_, y: [y[1], -GM / y[0] ** 2 + ha**2 / y[0] ** 3, ha / y[0] ** 2 - W], math.sqrt(200 / 9.8),
        [RE + h, 0.0, 0.0], rtol=1e-13, atol=[1e-9, 1e-9, 1e-18])
g_eq = GM / RE**2 - W**2 * RE
near(RE * s.y[2, -1], W * g_eq * s.t[-1] ** 3 / 3, 2e-3)

# ロスビー数の表
for U_, L, latd, printed in [(10, 1e6, 35, 0.12), (20, 5e5, 25, 0.65), (40, 5e4, 25, 13), (0.1, 0.3, 35, 4e3)]:
    near(U_ / (2 * W * math.sin(math.radians(latd)) * L), printed, 2e-2)

# 球面振り子：自転がなくても楕円の向きが (3/8)(ab/l^2) w0 で回る
l = 1.0
w00 = math.sqrt(g / l)
a, b = 0.2, 0.05


def sph(s_, y):
    q, v = y[:3], y[3:]
    gv = np.array([0, 0, -g])
    lam = (v @ v + gv @ q) / l**2  # 拘束 |q|=l の力
    return np.r_[v, gv - lam * q]


x0 = np.array([a, 0, -math.sqrt(l * l - a * a)])
v0 = np.array([0, b * w00, 0])
ev = lambda s_, y: y[0] * y[3] + y[1] * y[4]  # 水平距離の極値
ev.direction = -1
sol = solve_ivp(sph, (0, 60), np.r_[x0, v0], method="DOP853", rtol=1e-11, atol=1e-13, events=ev)
pts = sol.y_events[0]
ts = sol.t_events[0]
ang = np.unwrap(2 * np.arctan2(pts[:, 1], pts[:, 0])) / 2  # 長軸の向き（180度の違いは同じ）
rate = np.polyfit(ts, ang, 1)[0]
pred = 3 / 8 * a * b / l**2 * w00
print("spherical pendulum rate / prediction =", rate / pred)
assert abs(rate / pred - 1) < 0.02

# フーコー：静かに放した解
fc, w0f = 0.3, 2.0
wp = math.sqrt(w0f**2 + fc**2 / 4)
s = ivp(lambda s_, y: [y[2], y[3], fc * y[3] - w0f**2 * y[0], -fc * y[2] - w0f**2 * y[1]], 10.0,
        [1, 0, 0, 0], dense_output=True)
for tv in np.linspace(0, 10, 41):
    z = np.exp(-1j * fc * tv / 2) * (math.cos(wp * tv) + 1j * fc / (2 * wp) * math.sin(wp * tv))
    y = s.sol(tv)
    assert abs(z - (y[0] + 1j * y[1])) < 1e-8
    assert abs(abs(z)) >= fc / (2 * wp) - 1e-9
    E = 0.5 * (y[2] ** 2 + y[3] ** 2) + 0.5 * w0f**2 * (y[0] ** 2 + y[1] ** 2)
    la = y[0] * y[3] - y[1] * y[2] + fc / 2 * (y[0] ** 2 + y[1] ** 2)
    near(E, w0f**2 / 2, 1e-8)
    near(la, fc / 2, 1e-8)
for n in [1, 2, 3]:
    y = s.sol(n * pi / wp)
    assert math.hypot(y[2], y[3]) < 1e-7
    assert abs(y[0] + 1j * y[1] - (-1) ** n * np.exp(-1j * fc * pi * n / (2 * wp))) < 1e-7

# ---------- 6.4 ラーモア ----------
near(1.76e11 * 1 / 2, 8.8e10)
near(8.8e10 / 3e15, 3e-5, 3e-2)
m, qe, Bf, w0z = 1.0, 1.0, 0.8, 1.7
OmL = -qe * Bf / (2 * m)
force = lambda q: -m * w0z**2 * q * (1 + 0.1 * (q @ q))  # 中心力
lab = ivp(lambda s_, y: np.r_[y[3:], force(y[:3]) / m + qe / m * np.cross(y[3:], [0, 0, Bf])], 5.0,
          [1, 0.2, 0.3, 0, 0.5, 0.1])
r0, v0 = np.array([1, 0.2, 0.3]), np.array([0, 0.5, 0.1])
Ov = np.array([0, 0, OmL])


def rotf(s_, y):
    q, v = y[:3], y[3:]
    rho = np.array([q[0], q[1], 0])
    return np.r_[v, force(q) / m - OmL**2 * rho]


rf = ivp(rotf, 5.0, np.r_[r0, v0 - np.cross(Ov, r0)])
Rn = np.array(Rz(OmL * 5.0).evalf(), dtype=float)
assert np.allclose(Rn @ rf.y[:3, -1], lab.y[:3, -1], atol=1e-8)


# 近似の誤差は Ω_L^2 の程度（有限の時間）
def err(Bv):
    O = -Bv / 2
    a_ = ivp(lambda s_, y: np.r_[y[3:], force(y[:3]) + np.cross(y[3:], [0, 0, Bv])], 5.0, np.r_[r0, v0])
    b_ = ivp(lambda s_, y: np.r_[y[3:], force(y[:3])], 5.0, np.r_[r0, v0 - np.cross([0, 0, O], r0)])
    Q = np.array(Rz(O * 5.0).evalf(), dtype=float)
    return np.linalg.norm(Q @ b_.y[:3, -1] - a_.y[:3, -1])


near(math.log(err(0.02) / err(0.01)) / math.log(2), 2.0, 2e-2)

# 演習 C2：保存量
for k in range(0, lab.y.shape[1], 5):
    q, v = lab.y[:3, k], lab.y[3:, k]
    rho2 = q[0] ** 2 + q[1] ** 2
    Lz = q[0] * v[1] - q[1] * v[0]
    J = Lz + qe * Bf / 2 * rho2
    E = 0.5 * v @ v + 0.5 * w0z**2 * (q @ q) + 0.025 * w0z**2 * (q @ q) ** 2
    near(J, r0[0] * v0[1] - r0[1] * v0[0] + qe * Bf / 2 * (r0[0] ** 2 + r0[1] ** 2), 1e-7)
    Ev = v - np.cross(Ov, q)
    Ep_ = 0.5 * Ev @ Ev + (E - 0.5 * v @ v) + 0.5 * OmL**2 * rho2
    near(Ep_, E - OmL * J, 1e-9)

# ---------- 演習の数値 ----------
near(math.degrees(math.atan(1.5 / g)), 8.7)
near(math.hypot(g, 1.5), 9.91)
near(2 * pi * math.sqrt(0.5 / math.hypot(g, 1.5)), 1.41)
acc = (2 * pi / 6) ** 2 * 2
near(acc, 2.19)
near(60 * acc, 132)
near(acc / g, 0.22, 2e-2)
fc3 = 2 * 7.29e-5 * 0.57
near(50 / (fc3 * 100), 6e3, 2e-2)
near(1 / (fc3 * 1e5), 0.12, 1e-2)
near(1 / (fc3 * 0.05), 2.4e5, 1e-2)
dx = 4 * 7.29e-5 * 0.82 * 50**3 / (3 * g**2)
near(dx, 0.104)
# B1 を 3 次元の線形の式で確かめる
om = 7.29e-5 * np.array([0, math.cos(math.radians(35)), math.sin(math.radians(35))])
s = ivp(lambda s_, y: np.r_[y[3:], np.array([0, 0, -g]) - 2 * np.cross(om, y[3:])], 2 * 50 / g, [0, 0, 0, 0, 0, 50])
near(s.y[0, -1], -4 * 7.29e-5 * math.cos(math.radians(35)) * 50**3 / (3 * g**2), 2e-3)
near((2 * pi) ** 2 * 0.01 / (2 * g), 0.020, 2e-2)
near(2 * pi / math.sqrt(g / 20), 9.0, 2e-2)
q = 0.3 * g / 0.2
ts_ = (q**2 - 4) ** 0.25 / 2
near(q, 14.7, 1e-6)
near(ts_, 1.91, 5e-3)
near(math.sqrt(2.0**2 * 0.2**2 + (2 * ts_) ** 4 * 0.2**2), 0.3 * g, 1e-9)

# ---------- 本文の反例・条件の追加確認 ----------
td = sp.symbols("td")
Rd = sp.diag(1 + td, 1 / (1 + td), 1)
assert Rd.det() == 1
assert sp.simplify(Rd.T * Rd.diff(td) - sp.diag(1 + td, -(1 + td) ** -3, 0)) == sp.zeros(3)
# (A4) の例：l=67 m, a=3 m, 緯度48.85度
fs = W * math.sin(math.radians(48.85))
wl = math.sqrt(g / 67)
near(3 / 8 * 3 * 0.3 / 67**2 * wl / fs, 0.52, 1e-2)
assert 3 / 8 * 3 * (3 * fs / wl) / 67**2 * wl / fs < 1e-3
# 演習 C1 (4)：u=|zeta|^2 の式
wq = math.sqrt(2.0**2 + 0.3**2 / 4)
c_ = 0.5 * (1 + 0.3**2 / (4 * wq**2))
for tv in np.linspace(0, 10, 11):
    z = math.cos(wq * tv) + 1j * 0.3 / (2 * wq) * math.sin(wq * tv)
    near(abs(z) ** 2, c_ + (1 - c_) * math.cos(2 * wq * tv), 1e-10)

print("check_ch06: OK")
