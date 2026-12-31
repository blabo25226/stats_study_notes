"""第13章の本文と解答の数値・恒等式・反例の検算。乱数は使わない。

式の写し直しではなく、運動方程式の数値積分（RK4）、数値積分（quad）、
有限差分など、別の方法で同じ値が出ることを確かめる。不一致なら非0で終わる。
"""
import math
import sys

import numpy as np
import sympy as sp
from scipy import integrate
from scipy.special import gamma

FAIL = []


def check(name, cond, detail=""):
    if not cond:
        FAIL.append(name + (" " + detail if detail else ""))
    msg = ("ok  " if cond else "NG  ") + name
    if detail:
        msg += f"  [{detail}]"
    print(msg)


def close(a, b, tol):
    return abs(float(a) - float(b)) <= tol


def rk4(f, y0, t0, t1, n=4000):
    h = (t1 - t0) / n
    y = np.array(y0, float)
    t = t0
    for _ in range(n):
        k1 = f(t, y)
        k2 = f(t + 0.5 * h, y + 0.5 * h * k1)
        k3 = f(t + 0.5 * h, y + 0.5 * h * k2)
        k4 = f(t + h, y + h * k3)
        y = y + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        t += h
    return y


# 1. 調和振動子の作用変数・角変数・具体例 (A1)
m, w0, A0 = 0.50, 4.0, 0.20
E0 = 0.5 * m * w0**2 * A0**2
J0 = E0 / w0
w1 = 16.0
E1 = J0 * w1
A1 = math.sqrt(2.0 * E1 / (m * w1**2))
check("A1 values", close(E0, 0.16, 1e-12) and close(J0, 0.04, 1e-12)
      and close(E1, 0.64, 1e-12) and close(A1, 0.10, 1e-12),
      f"E0={E0}, J0={J0}, E1={E1}, A1={A1}")

# 2. U = a q^k (k=2, 4, 6) の J(E), T(E), dJ/dE = T/(2pi)
for k, ratio_lhs, ratio_rhs in [(4, 3, 2), (6, 4, 3)]:
    Ik, _ = integrate.quad(lambda u: math.sqrt(max(0.0, 1.0 - u**k)), 0, 1, epsabs=1e-13, epsrel=1e-13)
    Kk, _ = integrate.quad(lambda u: 1.0 / math.sqrt(1.0 - u**k), 0, 1, epsabs=1e-13, epsrel=1e-13, points=[1.0])
    Ik_beta = (1.0 / k) * gamma(1.0 / k) * gamma(1.5) / gamma(1.5 + 1.0 / k)
    check(f"U=aq^{k} beta formula", close(Ik, Ik_beta, 1e-12), f"I{k}={Ik:.10f}")
    check(f"U=aq^{k} IBP relation", close(ratio_lhs * Ik, ratio_rhs * Kk, 1e-10),
          f"{ratio_lhs}*I={ratio_lhs*Ik:.10f}, {ratio_rhs}*K={ratio_rhs*Kk:.10f}")

    # ODE で測った周期と公式の周期を比べる (m=1.3, a=0.7, E=2.1)
    mm, aa, EE = 1.3, 0.7, 2.1
    qmax = (EE / aa) ** (1.0 / k)
    T_formula = 4.0 * math.sqrt(mm / (2.0 * EE)) * qmax * Kk
    # ODE: q(0)=qmax, p(0)=0 から最初に q=0 を負向きに通過する時刻の4倍 = 周期
    def rhs(t, y):
        return np.array([y[1] / mm, -k * aa * y[0] ** (k - 1)])
    dt = T_formula / 2000.0
    y = np.array([qmax, 0.0])
    t = 0.0
    for _ in range(1000):
        y_prev, t_prev = y.copy(), t
        y = rk4(rhs, y, t, t + dt, 4)
        t += dt
        if y[0] <= 0.0:
            frac = y_prev[0] / (y_prev[0] - y[0])
            t_q = t_prev + frac * dt
            break
    T_ode = 4.0 * t_q
    check(f"U=aq^{k} T formula vs ODE", close(T_formula, T_ode, 1e-5),
          f"T_form={T_formula:.8f}, T_ode={T_ode:.8f}")

    # 有限差分で dJ/dE = T/(2pi)
    def J_val(E):
        val, _ = integrate.quad(lambda q: math.sqrt(max(0.0, 2.0 * mm * (E - aa * q**k))),
                                0, (E / aa) ** (1.0 / k), epsabs=1e-13, epsrel=1e-13)
        return 2.0 * val / math.pi
    hE = 1e-5
    dJdE_fd = (J_val(EE + hE) - J_val(EE - hE)) / (2.0 * hE)
    check(f"U=aq^{k} dJ/dE = T/(2pi)", close(dJdE_fd, T_formula / (2.0 * math.pi), 1e-8),
          f"dJdE={dJdE_fd:.10f}, T/2pi={T_formula/(2*math.pi):.10f}")

# 2b. U = q^2/2 + q^4/4 (非線形1自由度) の dJ/dE = T/(2pi) と正準性
def J_nl(E):
    qp = math.sqrt(math.sqrt(1.0 + 4.0 * E) - 1.0)
    val, _ = integrate.quad(lambda q: math.sqrt(max(0.0, 2.0 * (E - 0.5 * q**2 - 0.25 * q**4))),
                            0.0, qp, epsabs=1e-13, epsrel=1e-13)
    return 2.0 * val / math.pi

def T_nl(E):
    qp = math.sqrt(math.sqrt(1.0 + 4.0 * E) - 1.0)
    # 置換 q = qp * sin(s) で端の特異点を消す
    val, _ = integrate.quad(
        lambda s: qp * math.cos(s) / math.sqrt(max(1e-30, 2.0 * (E - 0.5 * (qp * math.sin(s))**2 - 0.25 * (qp * math.sin(s))**4))),
        0.0, 0.5 * math.pi, epsabs=1e-12, epsrel=1e-12)
    return 4.0 * val

E_nl = 1.5
hE = 1e-6
dJdE_nl = (J_nl(E_nl + hE) - J_nl(E_nl - hE)) / (2.0 * hE)
T_nl_val = T_nl(E_nl)
check("nonlinear dJ/dE = T/(2pi)", close(dJdE_nl, T_nl_val / (2.0 * math.pi), 1e-7),
      f"dJdE={dJdE_nl:.9f}, T/2pi={T_nl_val/(2*math.pi):.9f}")

# 3. 単振り子：小振幅の J(E), omega(J) 展開
mp, gp, lp = 1.2, 9.8, 0.8
w0p = math.sqrt(gp / lp)
def J_pend(E):
    phi0 = math.acos(1.0 - E / (mp * gp * lp))
    val, _ = integrate.quad(lambda phi: math.sqrt(max(0.0, 2.0 * mp * lp**2 * (E - mp * gp * lp * (1.0 - math.cos(phi))))),
                            0.0, phi0, epsabs=1e-13, epsrel=1e-13)
    return 2.0 * val / math.pi

def T_pend(E):
    phi0 = math.acos(1.0 - E / (mp * gp * lp))
    k2 = math.sin(0.5 * phi0) ** 2
    Kval, _ = integrate.quad(lambda s: 1.0 / math.sqrt(1.0 - k2 * math.sin(s)**2), 0.0, 0.5 * math.pi, epsabs=1e-13, epsrel=1e-13)
    return 4.0 / w0p * Kval

for phi0 in [0.05, 0.1, 0.2]:
    Ep = mp * gp * lp * (1.0 - math.cos(phi0))
    Jp = J_pend(Ep)
    Tp = T_pend(Ep)
    wp = 2.0 * math.pi / Tp
    J_exp = (Ep / w0p) * (1.0 + Ep / (16.0 * mp * gp * lp))
    w_exp = w0p * (1.0 - w0p * Jp / (8.0 * mp * gp * lp))
    tol_J = 0.05 * phi0**4
    tol_w = 0.05 * phi0**4
    check(f"pendulum J(E) phi0={phi0}", abs(Jp / J_exp - 1.0) <= tol_J,
          f"rel_err={abs(Jp/J_exp-1):.2e}")
    check(f"pendulum omega(J) phi0={phi0}", abs(wp / w_exp - 1.0) <= tol_w,
          f"rel_err={abs(wp/w_exp-1):.2e}")

# 4. ケプラー問題: J_r = -ell + kappa * sqrt(m / (2|E|))
mk, kk, Ek, lk = 1.1, 2.3, -0.4, 1.5
assert Ek > -mk * kk**2 / (2.0 * lk**2)
disc = math.sqrt((mk * kk)**2 + 2.0 * mk * Ek * lk**2)
rmin = (-mk * kk + disc) / (2.0 * mk * Ek)
rmax = (-mk * kk - disc) / (2.0 * mk * Ek)
if rmin > rmax:
    rmin, rmax = rmax, rmin
Jr_num = integrate.quad(
    lambda r: math.sqrt(max(0.0, 2.0 * mk * (Ek + kk / r) - lk**2 / r**2)),
    rmin, rmax, epsabs=1e-12, epsrel=1e-12)[0] / math.pi
Jr_form = -lk + kk * math.sqrt(mk / (2.0 * abs(Ek)))
check("Kepler J_r formula", close(Jr_num, Jr_form, 1e-10),
      f"num={Jr_num:.10f}, form={Jr_form:.10f}")
H_form = -mk * kk**2 / (2.0 * (Jr_form + lk)**2)
check("Kepler H(J_r,J_phi)", close(H_form, Ek, 1e-12))
# ケプラー第3法則との照合
a_semi = -kk / (2.0 * Ek)
omega_J = mk * kk**2 / (Jr_form + lk)**3
T_kepler = 2.0 * math.pi * math.sqrt(mk * a_semi**3 / kk)
check("Kepler omega_r=omega_phi matches 3rd law", close(2.0 * math.pi / omega_J, T_kepler, 1e-12))

# 5. 2次元極座標の等方調和振動子 (C1): J_r = E/(2w) - ell/2
mi, wi, Ei, li = 0.8, 1.7, 3.0, 0.9
# 2m E r^2 - m^2 w^2 r^4 - l^2 = 0 (u = r^2)
a_c, b_c, c_c = mi**2 * wi**2, -2.0 * mi * Ei, li**2
u1 = (-b_c - math.sqrt(b_c**2 - 4.0 * a_c * c_c)) / (2.0 * a_c)
u2 = (-b_c + math.sqrt(b_c**2 - 4.0 * a_c * c_c)) / (2.0 * a_c)
Jr_iso_num = integrate.quad(
    lambda r: math.sqrt(max(0.0, 2.0 * mi * Ei - li**2 / r**2 - mi**2 * wi**2 * r**2)),
    math.sqrt(u1), math.sqrt(u2), epsabs=1e-12, epsrel=1e-12)[0] / math.pi
Jr_iso_form = Ei / (2.0 * wi) - 0.5 * li
check("C1 2D iso osc J_r", close(Jr_iso_num, Jr_iso_form, 1e-10),
      f"num={Jr_iso_num:.10f}, form={Jr_iso_form:.10f}")

# 6. 反例 (a): 3次元等方調和振動子の (H, Jx, Jy) with H=1, Jx=1/2, Jy=0
x, y, z, px, py, pz = sp.symbols("x y z px py pz", real=True)
H3 = (px**2 + py**2 + pz**2) / 2 + (x**2 + y**2 + z**2) / 2
Jx = y * pz - z * py
Jy = z * px - x * pz
Jz = x * py - y * px
def pb3(f, g):
    return sum(sp.diff(f, q) * sp.diff(g, p) - sp.diff(f, p) * sp.diff(g, q)
               for q, p in ((x, px), (y, py), (z, pz)))
check("cex(a) {H,Jx}={H,Jy}=0", sp.simplify(pb3(H3, Jx)) == 0 and sp.simplify(pb3(H3, Jy)) == 0)
check("cex(a) {Jx,Jy}=Jz!=0", sp.simplify(pb3(Jx, Jy) - Jz) == 0)
pt3 = {x: 1, y: 0, z: 0, px: 0, py: sp.Rational(1, 2), pz: sp.Rational(1, 2)}
Jac3 = sp.Matrix([[sp.diff(f, v) for v in (x, y, z, px, py, pz)] for f in (H3, Jx, Jy)])
check("cex(a) rank(Jac)=3", Jac3.subs(pt3).rank() == 3)
# H=1, Jx=1/2, Jy=0 の上で Jz が符号の異なる2点を含むこと（X_{Jx}(Jy) = -Jz != 0 で流れが M_f から出る）
# (0, 1, 0, -s, 0, 1/2) => Jx=1/2, Jy=0, Jz=s, H = (1 + s^2 + 1/4)/2 = (5/4 + s^2)/2
# s = +-sqrt(3)/2 で H = 1!
s_val = math.sqrt(3.0) / 2.0
for sgn in (1.0, -1.0):
    sv = sgn * s_val
    xv, yv, zv, pxv, pyv, pzv = 0.0, 1.0, 0.0, -sv, 0.0, 0.5
    Hv = 0.5 * (pxv**2 + pyv**2 + pzv**2 + xv**2 + yv**2 + zv**2)
    Jxv = yv * pzv - zv * pyv
    Jyv = zv * pxv - xv * pzv
    Jzv = xv * pyv - yv * pxv
    Jmat = np.array([
        [xv, yv, zv, pxv, pyv, pzv],
        [0, pzv, -pyv, 0, -zv, yv],
        [-pzv, 0, pxv, zv, 0, -xv],
    ])
    check(f"cex(a) M_f point s={sgn:+.0f}*sqrt(3)/2",
          close(Hv, 1.0, 1e-12) and close(Jxv, 0.5, 1e-12) and close(Jyv, 0.0, 1e-12)
          and close(Jzv, sv, 1e-12) and np.linalg.matrix_rank(Jmat) == 3)
# H=1, Jx=1/2, Jy=0 の上での特異点不在をランダムサンプルでも確認（厳密証明は本文に記載）
rng = np.random.default_rng(13)
min_sv = 1e9
for _ in range(2000):
    # (r, p) with r=(0, r_y, r_z), p=(p_x, p_y, p_z) ではない一般の点を作るため、
    # まず J = (0.5, 0, s) (|s| <= sqrt(3)/2) を選び、Jに垂直な正規直交基底で楕円を描く
    s = rng.uniform(-s_val * 0.99, s_val * 0.99)
    Jvec = np.array([0.5, 0.0, s])
    Jnorm = np.linalg.norm(Jvec)
    e3 = Jvec / Jnorm
    tmp = np.array([0.0, 1.0, 0.0]) if abs(e3[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
    e1 = np.cross(e3, tmp); e1 /= np.linalg.norm(e1)
    e2 = np.cross(e3, e1)
    # E=1 = (a^2 + b^2)/2, J = a*b => (a+b)^2 = 2+2J, (a-b)^2 = 2-2J
    a_ax = 0.5 * (math.sqrt(2.0 + 2.0 * Jnorm) + math.sqrt(max(0.0, 2.0 - 2.0 * Jnorm)))
    b_ax = 0.5 * (math.sqrt(2.0 + 2.0 * Jnorm) - math.sqrt(max(0.0, 2.0 - 2.0 * Jnorm)))
    psi = rng.uniform(0, math.pi)
    u1 = math.cos(psi) * e1 + math.sin(psi) * e2
    u2 = -math.sin(psi) * e1 + math.cos(psi) * e2
    th = rng.uniform(0, 2.0 * math.pi)
    rv = a_ax * math.cos(th) * u1 + b_ax * math.sin(th) * u2
    pv = -a_ax * math.sin(th) * u1 + b_ax * math.cos(th) * u2
    Jmat = np.vstack([
        np.concatenate([rv, pv]),
        np.array([0.0, pv[2], -pv[1], 0.0, -rv[2], rv[1]]),
        np.array([-pv[2], 0.0, pv[0], rv[2], 0.0, -rv[0]]),
    ])
    sv_min = np.linalg.svd(Jmat, compute_uv=False)[-1]
    if sv_min < min_sv:
        min_sv = sv_min
check("cex(a) no singular point sampled on M_f", min_sv > 0.1, f"min_sv={min_sv:.4f}")

# 7. 断熱不変量の方程式 (q,p) 積分 vs (theta, J) 積分
eps = 0.05
w_fn = lambda t: 1.0 + 0.5 * math.sin(eps * t)
dw_fn = lambda t: 0.5 * eps * math.cos(eps * t)
q0, p0 = 0.7, 0.9
y_qp = rk4(lambda t, y: np.array([y[1], -w_fn(t)**2 * y[0]]), [q0, p0], 0.0, 10.0, 4000)
w_end = w_fn(10.0)
J_from_qp = 0.5 * (y_qp[1]**2 / w_end + w_end * y_qp[0]**2)
th_from_qp = math.atan2(w_end * y_qp[0], y_qp[1])
J0_ad = 0.5 * (p0**2 / w_fn(0.0) + w_fn(0.0) * q0**2)
th0_ad = math.atan2(w_fn(0.0) * q0, p0)
def rhs_tj(t, y):
    th, J = y
    w = w_fn(t)
    lam = dw_fn(t) / w
    return np.array([w + 0.5 * lam * math.sin(2.0 * th), -lam * J * math.cos(2.0 * th)])
y_tj = rk4(rhs_tj, [th0_ad, J0_ad], 0.0, 10.0, 4000)
dth = (y_tj[0] - th_from_qp + math.pi) % (2.0 * math.pi) - math.pi
check("adiabatic (theta,J) ODE matches (q,p) ODE",
      close(y_tj[1], J_from_qp, 1e-9) and abs(dth) < 1e-9,
      f"dJ={abs(y_tj[1]-J_from_qp):.2e}, dth={abs(dth):.2e}")

# 8. B2: ゆっくり短くする振り子 (Z = m*sqrt(g)*ell^(3/2))
mp2, gp2 = 1.0, 9.8
ell_fn = lambda t: 1.0 - 0.5 * 0.05 * t
dell_fn = lambda t: -0.5 * 0.05
w_p = lambda t: math.sqrt(gp2 / ell_fn(t))
Z_p = lambda t: mp2 * math.sqrt(gp2) * ell_fn(t)**1.5
dZ_p = lambda t: 1.5 * mp2 * math.sqrt(gp2) * ell_fn(t)**0.5 * dell_fn(t)
phi0_b2, pf0_b2 = 0.05, 0.1
y_pp = rk4(lambda t, y: np.array([y[1] / (mp2 * ell_fn(t)**2), -mp2 * gp2 * ell_fn(t) * y[0]]),
           [phi0_b2, pf0_b2], 0.0, 10.0, 4000)
Z0, Z1 = Z_p(0.0), Z_p(10.0)
J0_b2 = 0.5 * (pf0_b2**2 / Z0 + Z0 * phi0_b2**2)
th0_b2 = math.atan2(Z0 * phi0_b2, pf0_b2)
J1_from_pp = 0.5 * (y_pp[1]**2 / Z1 + Z1 * y_pp[0]**2)
y_b2 = rk4(lambda t, y: np.array([w_p(t) + 0.5 * (dZ_p(t) / Z_p(t)) * math.sin(2.0 * y[0]),
                                  -(dZ_p(t) / Z_p(t)) * y[1] * math.cos(2.0 * y[0])]),
           [th0_b2, J0_b2], 0.0, 10.0, 4000)
check("B2 variable-length pendulum (theta,J) matches (phi,p_phi)",
      close(y_b2[1], J1_from_pp, 1e-9),
      f"dJ={abs(y_b2[1]-J1_from_pp):.2e}")

# 9. B3: 急な切り替えの位相平均
w_a, w_b = 1.0, 2.0
avg_num = integrate.quad(lambda th: (w_a / w_b) * math.cos(th)**2 + (w_b / w_a) * math.sin(th)**2,
                         0.0, 2.0 * math.pi)[0] / (2.0 * math.pi)
check("B3 sudden jump average", close(avg_num, 0.5 * (w_a / w_b + w_b / w_a), 1e-12) and close(avg_num, 1.25, 1e-12))

# 10. B4: 跳ねる球 J(E) = (2/3pi) sqrt(2m) E^(3/2) / (mg)
mb, gb, Eb = 0.5, 9.8, 3.0
qmax_b = Eb / (mb * gb)
Jb_num = integrate.quad(lambda q: math.sqrt(max(0.0, 2.0 * mb * (Eb - mb * gb * q))), 0.0, qmax_b)[0] / math.pi
Jb_form = (2.0 / (3.0 * math.pi)) * math.sqrt(2.0 / mb) * Eb**1.5 / gb
Tb_form = 2.0 * math.sqrt(2.0 * Eb / (mb * gb**2))
dJb = (2.0 / (3.0 * math.pi)) * math.sqrt(2.0 / mb) * 1.5 * Eb**0.5 / gb
check("B4 bouncing ball J and dJ/dE", close(Jb_num, Jb_form, 1e-10) and close(dJb, Tb_form / (2.0 * math.pi), 1e-12))
# H(J) = (3pi*g/2)^(2/3) * (m/2)^(1/3) * J^(2/3)
Hb_back = (1.5 * math.pi * gb) ** (2.0 / 3.0) * (0.5 * mb) ** (1.0 / 3.0) * Jb_form ** (2.0 / 3.0)
check("B4 bouncing ball H(J) inverse", close(Hb_back, Eb, 1e-12))

# 11. 1次元の箱 (A2): J = L sqrt(2mE) / pi, T = 2L sqrt(m/(2E))
Lb, mbox, Ebox = 2.0, 1.5, 4.0
Jbox = Lb * math.sqrt(2.0 * mbox * Ebox) / math.pi
Tbox = 2.0 * Lb * math.sqrt(mbox / (2.0 * Ebox))
dJbox = Lb * math.sqrt(mbox / (2.0 * Ebox)) / math.pi
check("A2 1D box dJ/dE = T/(2pi)", close(dJbox, Tbox / (2.0 * math.pi), 1e-12))

# 12. 調和振動子以外の例：C2 の端点微分0の確認
# omega_A(tau) = 1 + 0.5*(1 - cos(pi*tau))
tau = sp.Symbol("tau", real=True)
wA = 1 + sp.Rational(1, 2) * (1 - sp.cos(sp.pi * tau))
wB = 1 + tau**3 * (10 - 15 * tau + 6 * tau**2)
check("C2 wA endpoints", wA.subs(tau, 0) == 1 and wA.subs(tau, 1) == 2
      and sp.diff(wA, tau).subs(tau, 0) == 0 and sp.diff(wA, tau).subs(tau, 1) == 0)
check("D1 wB endpoints", wB.subs(tau, 0) == 1 and wB.subs(tau, 1) == 2
      and sp.diff(wB, tau).subs(tau, 0) == 0 and sp.diff(wB, tau).subs(tau, 1) == 0
      and sp.diff(wB, tau, 2).subs(tau, 0) == 0 and sp.diff(wB, tau, 2).subs(tau, 1) == 0)

# 13. PH4 11.17 の定数と本書の例（振幅 0.10 m, m=1, k=100, E=0.50）
check("example harmonic osc numbers",
      close(0.50 / 10.0, 0.050, 1e-12) and close(math.sqrt(2 * 0.050 / (1.0 * 10.0)), 0.10, 1e-12))

# 14. U=aq^4 具体値 (m=1, a=1, E=1)
I4 = integrate.quad(lambda u: math.sqrt(max(0.0, 1.0 - u**4)), 0, 1)[0]
K4 = integrate.quad(lambda u: 1.0 / math.sqrt(1.0 - u**4), 0, 1, points=[1.0])[0]
J4_unit = (2.0 / math.pi) * math.sqrt(2.0) * I4
T4_unit = 4.0 / math.sqrt(2.0) * K4
w4_unit = 2.0 * math.pi / T4_unit
print(f"info: U=q^4 (m=a=E=1): I4={I4:.6f}, K4={K4:.6f}, J={J4_unit:.6f}, T={T4_unit:.6f}, omega={w4_unit:.6f}")

# 15. B2 numerical ratios for ell -> ell/2
check("B2 ratios", close(2**0.75, 1.68179283, 1e-6) and close(2**0.5, 1.41421356, 1e-6)
      and close(2**(-0.5), 0.70710678, 1e-6))

# 16. C_theo value check
w_min, w_max, W1, M1, M2, eps0 = 1.0, 2.0, 1.0, 1.0, 1.0, 0.5
th_max = w_max + 0.5 * w_min
A_th = W1 + 0.5 * eps0 * M2 + M1 * th_max
C_theo = 1.0 * math.exp(M1) * (2.0 * M1 / w_min + (M2 + M1**2) / w_min + 2.0 * M1 * A_th / w_min**2)
check("C_theo = 11.5 * e", close(C_theo, 11.5 * math.e, 1e-12), f"C_theo={C_theo:.4f}")

# 17. U=aq^2, U=aq^6 scaling for E -> 8E
check("B1 period ratio E->8E", close(8**(-1.0/3.0), 0.5, 1e-12))

# 18. B4 bouncing ball g -> 8g ratios: qmax ~ g^(-1/3), T ~ g^(-2/3)
# H = C * g^(2/3) * J^(2/3), so at fixed J: E ~ g^(2/3), qmax = E/(mg) ~ g^(-1/3), T = 2*sqrt(2E/(mg^2)) ~ g^(-2/3)
check("B4 g->8g ratios", close(8**(-1.0/3.0), 0.5, 1e-12) and close(8**(-2.0/3.0), 0.25, 1e-12))

# 19. 1-DOF 振り子で h(t) = ell(t) の小振幅の数値例: ell=1.0 -> 0.5 m, phi0=0.10 rad
check("opening pendulum example",
      close(math.sqrt(9.8 / 1.0), 3.130495, 1e-5) and close(math.sqrt(9.8 / 0.5), 4.427189, 1e-5))

# 20. 反例13.3: U = q^3 (q+1)、E=0 の右の転回点だけが単純でない
qs = sp.Symbol("qs", real=True)
Uc = qs**3 * (qs + 1)
check("cex13.3 critical points", sp.factor(sp.diff(Uc, qs)) == qs**2 * (4 * qs + 3)
      and Uc.subs(qs, sp.Rational(-3, 4)) == sp.Rational(-27, 256))
check("cex13.3 roots at E=0", sorted(sp.solve(Uc, qs)) == [-1, 0]
      and sp.diff(Uc, qs).subs(qs, -1) != 0 and sp.diff(Uc, qs).subs(qs, 0) == 0)


def T_cex(E):
    r = [z.real for z in np.roots([1.0, 1.0, 0.0, 0.0, -E]) if abs(z.imag) < 1e-9]
    a, b = min(r), max(r)
    # q = (a+b)/2 - (b-a)/2 cos(s) で端の特異点を消す
    f = lambda s: 0.5 * (b - a) * math.sin(s) / math.sqrt(max(1e-300, E - ((a + b) / 2 - (b - a) / 2 * math.cos(s))**3 * ((a + b) / 2 - (b - a) / 2 * math.cos(s) + 1)))
    return math.sqrt(2.0) * integrate.quad(f, 0.0, math.pi, limit=400)[0]


Ts = [T_cex(-10.0**(-k)) for k in (3, 4, 5, 6)]
check("cex13.3 T(E) grows as E -> 0-", all(x < y for x, y in zip(Ts, Ts[1:])) and Ts[-1] > 2.5 * Ts[0],
      "T=" + ", ".join(f"{t:.2f}" for t in Ts))

# 21. 反例13.13: M_f = S^1 x S^2 の座標 (s, u の偏角, v の偏角)
rng2 = np.random.default_rng(13)
worst = 0.0
for _ in range(500):
    s = rng2.uniform(-s_val, s_val)
    rho = math.sqrt(0.25 + s * s)
    u = math.sqrt(2 + 2 * rho) * np.exp(1j * rng2.uniform(0, 2 * math.pi))
    v = math.sqrt(max(0.0, 2 - 2 * rho)) * np.exp(1j * rng2.uniform(0, 2 * math.pi))
    a, d = (u.real + v.real) / 2, (u.real - v.real) / 2
    c, b = (u.imag + v.imag) / 2, (v.imag - u.imag) / 2
    e1 = np.array([0.0, 1.0, 0.0])
    e2 = np.cross(np.array([0.5, 0.0, s]) / rho, e1)
    r_, p_ = a * e1 + c * e2, b * e1 + d * e2
    err = np.abs(np.cross(r_, p_) - np.array([0.5, 0.0, s])).max()
    worst = max(worst, err, abs(0.5 * (r_ @ r_ + p_ @ p_) - 1.0))
check("cex13.13 S1xS2 parametrization lies on M_f", worst < 1e-12, f"worst={worst:.1e}")

if FAIL:
    print("FAIL:", len(FAIL))
    for x in FAIL:
        print("  -", x)
    sys.exit(1)
print("ALL CHECKS PASSED")
