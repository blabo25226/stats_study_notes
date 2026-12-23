# -*- coding: utf-8 -*-
# 査読E1: 修正文の裏づけ
import sys
import numpy as np
import sympy as sp
sys.path.insert(0, '.')
sys.stdout.reconfigure(encoding="utf-8")
x, y = X = sp.symbols('x y', real=True)
g = sp.Function('g')(x, y); c = [sp.Function('c1')(x, y), sp.Function('c2')(x, y)]
d = lambda e, i: sp.diff(e, X[i])
L = lambda u: sum(d(d(u, i), i) + c[i]*d(u, i) for i in (0, 1))
G = lambda u, w: sum(d(u, i)*d(w, i) for i in (0, 1))
G2 = lambda u: (L(G(u, u)) - 2*G(u, L(u)))/2
print("=== 1. 非可逆な L=Lap+c.grad での補間（可逆性を使わない）===")
Phi = g*sp.log(g)
print("L(g log g)-(log g+1)Lg - Gamma(g)/g =", sp.simplify(L(Phi) - (sp.log(g) + 1)*L(g) - G(g, g)/g))
F = G(g, g)/g           # = g Gamma(log g)
dF = 2*G(g, L(g))/g - G(g, g)*L(g)/g**2    # g の変化率が Lg のときの F の変化率
print("L F - dF[Lg] - 2 g Gamma2(log g) =", sp.simplify(sp.expand(L(F) - dF - 2*g*G2(sp.log(g)))))
print("=== 2. 一般 U の交差項: <d_v Af,d_x f>+<d_v f,d_x Af> の被積分関数 ===")
v = sp.symbols('v', real=True); f = sp.Function('f')(x, v); U = sp.Function('U')(x)
A = lambda u: v*u.diff(x) - U.diff(x)*u.diff(v)
print(sp.simplify(sp.expand(A(f).diff(v)*f.diff(x) + f.diff(v)*A(f).diff(x) - A(f.diff(v)*f.diff(x)) - (f.diff(x)**2 - U.diff(x, 2)*f.diff(v)**2))), "(0 なら +|f_x|^2 - U''|f_v|^2)")
print("=== 3. 時間反転公式: OU（一般のガウス初期分布）の逆向き条件つき平均 ===")
th, a, m0, v0, t, h, z = sp.symbols('theta a m0 v0 t h z', positive=True)
M = lambda s: m0*sp.exp(-th*s); Vv = lambda s: v0*sp.exp(-2*th*s) + a/(2*th)*(1 - sp.exp(-2*th*s))
cond = M(t - h) + Vv(t - h)*sp.exp(-th*h)/Vv(t)*(z - M(t))     # E[X_{t-h}|X_t=z]
drift = sp.diff(cond, h).subs(h, 0)
print("d/dh E[X_{t-h}|X_t=z] - (theta z + a d_z log p) =", sp.simplify(drift - (th*z - a*(z - M(t))/Vv(t))))
print("=== 4. 漸化式（e5）の指数モーメントを MC と照合 ===")
src = open('e5_exact.py', encoding='utf-8').read().split("for T in (.5, 5.):")[0]
exec(src)
rng = np.random.default_rng(5); om, N = .7, 400000
for T, cc in ((.5, .5), (.1, 2.), (1., .7)):
    n = 50; hh = T/n; B = -(I2 + om*R); Z = rng.standard_normal((N, 2)); Z0 = Z.copy(); I = 0.
    for _ in range(n):
        Y = Z + hh*Z @ B.T + np.sqrt(2*hh)*rng.standard_normal((N, 2)); I = I + (((Z + Y)/2 @ B.T)*(Y - Z)).sum(1); Z = Y
    ds = (Z**2).sum(1)/2 - (Z0**2).sum(1)/2 + I; w = np.exp(-cc*ds)
    print(f"T={T}, c={cc}: MC {w.mean():.4f}±{w.std()/N**.5:.4f}  漸化式 {ft(om, T, n, 'Euler', cc):.4f};  E ds={ds.mean():.4f} 理論 {2*om*om*T:.4f}")
print("二次モーメントが発散し始める T:", next(T for T in np.arange(.5, 5, .05) if not np.isfinite(ft(om, T, int(round(T/2e-3)), 'Euler', 2.))))
