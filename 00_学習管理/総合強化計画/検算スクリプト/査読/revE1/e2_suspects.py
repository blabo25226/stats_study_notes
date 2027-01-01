# -*- coding: utf-8 -*-
# 査読E1: 疑わしい主張を狙い撃ちにする検算
import sys
import numpy as np
import sympy as sp
from scipy.linalg import expm
sys.stdout.reconfigure(encoding="utf-8")

print("=== A. 接続§6.5: V=x^2 は dX=-X^3dt+dW で LV<=CV を満たすか ===")
x, C = sp.symbols('x C', real=True)
LV = lambda V: -x**3*V.diff(x) + V.diff(x, 2)/2
print("V=x^2  : LV =", sp.expand(LV(x**2)), " x=0 で LV =", LV(x**2).subs(x, 0), " CV=0 -> LV<=CV は不成立")
print("V=1+x^2: LV =", sp.expand(LV(1 + x**2)), "<= 1 <= V  -> C=1 で成立")

print("=== B. 接続§10.4: J.n=0 と d_n p=0 が一致する条件 ===")
X, Y = sp.symbols('X Y', real=True)
p = sp.Function('p')(X, Y)


def Jx(b1, a):
    q = [sp.diff(a[0, 0]*p, X) + sp.diff(a[0, 1]*p, Y)]
    return sp.expand(b1*p - q[0]/2)


print("(i) a 定数だが非等方 a=[[2,1],[1,2]], b.n=0 (n=e1): J.n =", Jx(0, sp.Matrix([[2, 1], [1, 2]])), " -> d_X p=0 と同値でない")
aX = 1 + X
print("(ii) a=(1+X)I（定数でない）, b1=1/2=(a')/2       : J.n =", sp.simplify(Jx(sp.Rational(1, 2), sp.diag(aX, aX))), " -> a が定数でなくても d_X p=0 と同値")

print("=== C. エルゴード§7.2: d/dt<d_v f, d_x f> の符号（f=P_t f0, 調和 U=x^2/2, kT=1）===")
# 1次関数 f=p x+q v に対し L f = p v + q(-x - gamma v) : d/dt (p,q) = (-q, p-gamma q)
P, Q, g = sp.symbols('p q gamma', real=True)
pd, qd = -Q, P - g*Q
print("P_t 側  : d/dt(pq) =", sp.expand(pd*Q + P*qd), "  （|d_x f|^2=p^2 の係数は +1）")
pd2, qd2 = Q, -P - g*Q
print("密度側(S-A): d/dt(pq) =", sp.expand(pd2*Q + P*qd2), "  （p^2 の係数は -1）")
# 一般 U の点ごとの恒等式: d_v(Af)=A d_v f + d_x f, d_x(Af)=A d_x f - U'' d_v f なので
#  d/dt<f_v,f_x> の A 部分 = |f_x|^2 - U''|f_v|^2（<A.,.> は反対称で消える）
print("一般 U: A 部分の寄与 = +||f_x||^2 - <U'' f_v, f_v>")
g_ = 1.0
for bsgn in (+1, -1):
    # 汎関数 F=|f|^2 + a|f_v|^2 + 2b f_v f_x + c|f_x|^2 を1次関数族 (p,q) の2次形式で評価: |f|^2=p^2+q^2
    best = -np.inf
    B = np.array([[0, -1.0], [1.0, -g_]])
    for aa in np.linspace(0, 2, 21):
        for cc in np.linspace(0, 2, 21):
            for bb in np.linspace(0, 0.99, 34):
                b = bsgn*bb*np.sqrt(aa*cc)
                M = np.array([[1 + cc, b], [b, 1 + aa]])
                dM = B.T @ M + M @ B
                rate = -np.linalg.eigvals(np.linalg.solve(M, dM)).real.max()/1
                best = max(best, rate)
    print(f"  P_t 側, b の符号 {bsgn:+d}: 得られる最良の減衰率（F について）= {best:.4f}")

print("=== D. エルゴード§7.3: Dolbeault-Mouhot-Schmeiser の修正項の符号 ===")
# Pi f = p x, A x = v, A v = -x, (A Pi)* v = x, A=(1+(APi)*(APi))^{-1}(APi)* : v -> x/2 ; <Af,f> = pq/2
e = sp.symbols('epsilon', positive=True)
for name, (dp, dq) in {"P_t 側": (pd, qd), "密度側": (pd2, qd2)}.items():
    for sg in (1, -1):
        H = (P**2 + Q**2)/2 + sg*e*P*Q/2
        dH = sp.expand(H.diff(P)*dp + H.diff(Q)*dq)
        print(f"  {name}, 符号 {sg:+d}: dH/dt = {dH}   p^2 係数 = {dH.coeff(P, 2)}")

print("=== E. エルゴード§6.3: 非可逆でも Gamma2>=rho Gamma から LSI（回転OU, 直接計算）===")
rng = np.random.default_rng(1)
om = 1.7
M = np.eye(2) + om*np.array([[0, -1.0], [1, 0]])
# 局所LSI: P_t(f log f)-P_t f log P_t f <= (1-e^{-2t})/2 * P_t(|grad f|^2/f), 任意の正の f で数値積分
zg, wg = np.polynomial.hermite_e.hermegauss(60)
wg = wg/wg.sum()
Z1, Z2 = np.meshgrid(zg, zg); W2 = np.outer(wg, wg)
worst = 0
for _ in range(200):
    c1, c2 = rng.normal(size=2), rng.normal(size=2)
    A0 = rng.uniform(0.2, 2)
    t = rng.uniform(0.1, 3)
    x0 = rng.normal(size=2)*1.5
    mean = expm(-M*t) @ x0
    sd = np.sqrt(1 - np.exp(-2*t))
    Xa, Xb = mean[0] + sd*Z1, mean[1] + sd*Z2
    s1 = np.exp(c1[0]*Xa + c1[1]*Xb); s2 = np.exp(c2[0]*Xa + c2[1]*Xb)
    f = s1 + A0*s2 + 0.3
    G = (c1[0]*s1 + A0*c2[0]*s2)**2 + (c1[1]*s1 + A0*c2[1]*s2)**2
    Ef = (W2*f).sum()
    lhs = (W2*f*np.log(f)).sum() - Ef*np.log(Ef)
    rhs = (1 - np.exp(-2*t))/2*(W2*G/f).sum()
    worst = max(worst, lhs/rhs)
print(f"  局所LSIの (左辺/右辺) の最大値 = {worst:.4f}（<=1 なら成立）")

print("=== F. エルゴード§7.5: 等方的 D=I の利得 ===")
for d in (0, 1, 3):
    B = -(np.eye(2) + d*np.array([[0, 1.0], [-1, 0]]))
    c = -np.linalg.solve(B.T, np.array([0, 1.0]))
    print(f"  delta={d}: 収束率={-np.linalg.eigvals(B).real.max():.3f}, f=x2 の漸近分散={2*c@c:.4f}")

print("=== G. 臨界減衰の前因子, 低減衰の収束率 ===")
w = 1.5
for t in (1., 5., 10.):
    print(f"  t={t}: {np.linalg.norm(expm(np.array([[0, 1.], [-w*w, -2*w]])*t), 2)*np.exp(w*t):.3f}", end="")
print()
D_ = np.diag([1, .2])
for d in (0, .5, .8**.5, 1, 10):
    B = (np.eye(2) + d*np.array([[0, 1.], [-1, 0]])) @ D_
    print(f"  §7.5 delta={d:.3f}: rate={np.linalg.eigvals(B).real.min():.4f}, avar(x2)={50/(1+d*d):.4f}")
print("=== H. 熱半群 E exp(i(x+sqrt t Z)^2) ===")
from scipy.integrate import quad
for xx, t in ((1.3, .4), (3., .2)):
    fr = lambda z, part: part(np.exp(1j*(xx + np.sqrt(t)*z)**2))*np.exp(-z*z/2)/np.sqrt(2*np.pi)
    num = quad(fr, -9, 9, args=(np.real,), limit=400)[0] + 1j*quad(fr, -9, 9, args=(np.imag,), limit=400)[0]
    print("  ", num, (1 - 2j*t)**-.5*np.exp(1j*xx**2/(1 - 2j*t)))
