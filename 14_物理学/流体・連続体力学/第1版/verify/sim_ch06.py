"""第6章の数値実験（乱数は使わない。numpy と scipy だけ）。

合格の基準と失敗の条件（実行前に固定し、結果を見て変えない）
(i)  ブラジウスの積分を閉じた道で数値積分する。円柱（a=1, U=1, α=0.3, Γ=-2）と
     平板（b=1, U=1, α=0.2, Γ はクッタ条件の値）。
     合格: どの道でも |F - F_理論| / (ρU|Γ|) < 1e-8。ここで F_理論 は大きさ ρU|Γ|、
     流れに垂直な力（クッタ・ジューコフスキーの定理）。
(ii) 表面に渦を並べる方法（直線のパネル、各パネルの渦の強さは一定）で、
     楕円（長半径 A、短半径 B、B/A=0.2、α=0.1）の揚力係数を求める。後ろの端を
     よどみ点にする条件（γ_1+γ_N=0）を課す。パネル数 N=50,100,200,400。
     合格: 理論値 2π(1+B/A) sin α との相対誤差が N とともに単調に減り、
     N=400 で 1% 未満、N=200→400 の観測次数が 0.8 以上。
(iii) 負の対照: よどみ点の条件の代わりに循環 0 を課すと |C_L| < 1e-8。
     また平板（α=10度、クッタ条件）で、よどみ流線のすぐ上下（ψ=±δ,
     δ=1e-3, 1e-4, 1e-5）の粒を x=-6b から x=+6b まで追い、通過時間の差
     （上 - 下）を求める。合格: δ=1e-5 の差が理論値 -(πc/U) sin α cos 2α の
     1% 以内で、|差| > 0.1 c/U。
不合格が出たら、基準を変えず、そのまま本文に書く。
"""
import time

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

RHO = 1.0


# ---------- 複素速度 f = u_x - i u_y ----------
def f_cyl(z, U=1.0, a=1.0, alpha=0.3, gam=-2.0):
    return (U * (np.exp(-1j * alpha) - a**2 * np.exp(1j * alpha) / z**2)
            - 1j * gam / (2 * np.pi * z))


def zeta_of_z(z, b=1.0):
    """|ζ|>b にある根。切れ目は線分 [-2b, 2b] だけ。"""
    return 0.5 * (z + np.sqrt(z - 2 * b) * np.sqrt(z + 2 * b))


def kutta_gamma(U, b, alpha):
    return -4 * np.pi * U * b * np.sin(alpha)


def W_plate(zeta, U, b, alpha, gam):
    return (U * (np.exp(-1j * alpha) * zeta + b**2 * np.exp(1j * alpha) / zeta)
            - 1j * gam / (2 * np.pi) * np.log(zeta))


def f_plate(z, U=1.0, b=1.0, alpha=0.2, gam=None):
    if gam is None:
        gam = kutta_gamma(U, b, alpha)
    s = zeta_of_z(z, b)
    dW = U * (np.exp(-1j * alpha) - b**2 * np.exp(1j * alpha) / s**2) - 1j * gam / (2 * np.pi * s)
    return dW / (1 - b**2 / s**2)


# ---------- (i) ブラジウスの積分 ----------
def blasius_circle(f, center, radius, n=4000):
    t = 2 * np.pi * np.arange(n) / n
    z = center + radius * np.exp(1j * t)
    dz = 1j * radius * np.exp(1j * t) * (2 * np.pi / n)
    X = 0.5j * RHO * np.sum(f(z) ** 2 * dz)  # F_x - i F_y
    return np.conj(X)  # F_x + i F_y


def blasius_rect(f, x0, x1, y0, y1, n=200):
    g, w = np.polynomial.legendre.leggauss(n)
    corners = [x0 + 1j * y0, x1 + 1j * y0, x1 + 1j * y1, x0 + 1j * y1, x0 + 1j * y0]
    total = 0
    for p, q in zip(corners[:-1], corners[1:]):
        z = 0.5 * (p + q) + 0.5 * (q - p) * g
        total += np.sum(w * f(z) ** 2) * 0.5 * (q - p)
    return np.conj(0.5j * RHO * total)


def kj_theory(U, alpha, gam):
    return -1j * RHO * U * gam * np.exp(1j * alpha)


def experiment_i():
    worst = 0.0
    th = kj_theory(1.0, 0.3, -2.0)
    for c, r in [(0, 1.0), (0, 1.5), (0, 3.0), (0, 10.0), (0.4 - 0.3j, 2.0)]:
        worst = max(worst, abs(blasius_circle(f_cyl, c, r) - th) / 2.0)
    gam = kutta_gamma(1.0, 1.0, 0.2)
    th = kj_theory(1.0, 0.2, gam)
    paths = [blasius_circle(f_plate, 0, 3.0), blasius_circle(f_plate, 0.5 + 0.4j, 4.0),
             blasius_circle(f_plate, 0, 10.0), blasius_rect(f_plate, -3, 3, -1, 1),
             blasius_rect(f_plate, -2.5, 2.6, -0.5, 0.7)]
    for F in paths:
        worst = max(worst, abs(F - th) / abs(gam))
    return worst


# ---------- (ii) 渦パネル法 ----------
def panel_lift(N, ratio=0.2, alpha=0.1, U=1.0, kutta=True):
    """楕円の揚力係数。流れ関数が表面で一定という条件を各パネルの中点で課す。"""
    A, B = 1.0, ratio
    t = 2 * np.pi * np.arange(N + 1) / N  # 後ろの端 (A,0) から反時計回り
    P = A * np.cos(t) + 1j * B * np.sin(t)
    P[-1] = P[0]
    p, q = P[:-1], P[1:]
    L = np.abs(q - p)
    e = (q - p) / L
    mid = 0.5 * (p + q)
    # パネル j 上の ln|x_i - x'| の積分（解析式）
    rel = (mid[:, None] - p[None, :]) * np.conj(e[None, :])
    X, Y = rel.real, rel.imag

    def prim(s):
        r2 = s**2 + Y**2
        safe = np.where(r2 > 0, r2, 1.0)
        ay = np.where(np.abs(Y) > 1e-14, Y, 1.0)
        at = np.where(np.abs(Y) > 1e-14, Y * np.arctan(s / ay), 0.0)
        return 0.5 * s * np.log(safe) - s + at

    I = prim(X) - prim(X - L[None, :])
    M = np.zeros((N + 1, N + 1))
    rhs = np.zeros(N + 1)
    M[:N, :N] = -I / (2 * np.pi)
    M[:N, N] = -1.0  # 未知の定数 ψ_表面
    rhs[:N] = -U * (mid.imag * np.cos(alpha) - mid.real * np.sin(alpha))
    if kutta:
        M[N, 0] = 1.0
        M[N, N - 1] = 1.0
    else:
        M[N, :N] = L
    sol = np.linalg.solve(M, rhs)
    gam = np.sum(sol[:N] * L)  # 反時計回りの循環
    return -RHO * U * gam / (0.5 * RHO * U**2 * 2 * A)


def experiment_ii():
    th = 2 * np.pi * 1.2 * np.sin(0.1)
    Ns = [50, 100, 200, 400]
    vals = [panel_lift(N) for N in Ns]
    errs = [abs(v - th) / th for v in vals]
    return th, Ns, vals, errs


# ---------- (iii) 通過時間 ----------
def transit_time(delta, U=1.0, b=1.0, alpha=np.radians(10), X=6.0):
    gam = kutta_gamma(U, b, alpha)

    def psi(y):
        return W_plate(zeta_of_z(-X * b + 1j * y, b), U, b, alpha, gam).imag

    psi_s = -gam / (2 * np.pi) * np.log(b)  # 平板上の値
    out = []
    for sgn in (+1, -1):
        y0 = brentq(lambda y: psi(y) - (psi_s + sgn * delta), -8, 2, xtol=1e-15)

        def rhs(t, r):
            v = np.conj(f_plate(r[0] + 1j * r[1], U, b, alpha, gam))
            return [v.real, v.imag]

        def hit(t, r):
            return r[0] - X * b

        hit.terminal = True
        sol = solve_ivp(rhs, (0, 200), [-X * b, y0], method="DOP853",
                        rtol=1e-11, atol=1e-13, events=hit)
        out.append(sol.t_events[0][0])
    return out[0], out[1]


def transit_theory(U=1.0, b=1.0, alpha=np.radians(10)):
    return -np.pi * 4 * b / U * np.sin(alpha) * np.cos(2 * alpha)


def main():
    t0 = time.time()
    ok = []
    w = experiment_i()
    ok.append(w < 1e-8)
    print(f"(i) 最大相対誤差 {w:.2e}  合否 {ok[-1]}")
    th, Ns, vals, errs = experiment_ii()
    order = np.log(errs[-2] / errs[-1]) / np.log(2)
    ok.append(all(np.diff(errs) < 0) and errs[-1] < 0.01 and order >= 0.8)
    print(f"(ii) 理論 C_L={th:.6f}")
    for N, v, e in zip(Ns, vals, errs):
        print(f"     N={N:4d}  C_L={v:.6f}  相対誤差 {e:.3e}")
    print(f"     観測次数 {order:.2f}  合否 {ok[-1]}")
    c0 = panel_lift(400, kutta=False)
    ok.append(abs(c0) < 1e-8)
    print(f"(iii) 循環0の C_L={c0:.2e}  合否 {ok[-1]}")
    th_t = transit_theory()
    for d in (1e-3, 1e-4, 1e-5):
        tu, tl = transit_time(d)
        print(f"     δ={d:.0e}  上 {tu:.5f}  下 {tl:.5f}  差 {tu - tl:.5f}（理論 {th_t:.5f}）")
    diff = tu - tl
    ok.append(abs(diff - th_t) < 0.01 * abs(th_t) and abs(diff) > 0.1 * 4)
    print(f"     合否 {ok[-1]}")
    print(f"経過 {time.time() - t0:.1f} s")
    raise SystemExit(0 if all(ok) else 1)


if __name__ == "__main__":
    main()
