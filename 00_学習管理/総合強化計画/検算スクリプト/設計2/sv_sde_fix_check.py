# 計画書への検証の指摘を裁定したときの検算(決定的な計算だけ。乱数は使わない)。
# 1 加齢と選択の分解の反例(反射端で k' != 0)  2 二次の消滅率のハザード比が途中で1をまたぐ例
# 3 境界から遠ざかるドリフトでのハザード比の極限  4 ディンキンの公式の例(W が1に達する時刻)
# 5 E9-3 のハザード比の最大値  6 E9-5 の対数尤度  7 半直線での条件づけの極限  8 初期分布の裾
import sys
import numpy as np
import mpmath as mp
import sympy as sp
from scipy.integrate import solve_ivp
from scipy.linalg import expm
sys.stdout.reconfigure(encoding='utf-8')
ok = True
def check(name, got, want, tol):
    global ok
    good = abs(float(got) - float(want)) <= tol
    ok &= good
    print(('合' if good else '否'), name, mp.nstr(mp.mpf(got), 8), '期待', mp.nstr(mp.mpf(want), 8))

# 1 [0,1] の反射ブラウン運動、一様分布から出発、k=x^2。Lk=1、反射端の項は (1/2)k'(1)p(1)=p(1)
n = 1600
h = 1 / n
x = (np.arange(n) + .5) * h
L = (np.diag(np.full(n, -2.)) + np.diag(np.ones(n - 1), 1) + np.diag(np.ones(n - 1), -1)) / (2 * h * h)
L[0, 0] = L[-1, -1] = -1 / (2 * h * h)
k = x**2
ev, V = np.linalg.eigh(L - np.diag(k))
for t in (0., .1, 1.):
    q = V @ (np.exp(ev * t) * (V.T @ np.ones(n)))
    S = q.mean()
    lam = (k * q).mean() / S
    dlam = (k * (L @ q - k * q)).mean() / S + lam**2      # lambda' = (int k q_t)/S + lambda^2
    formula = 1 - ((k * k * q).mean() / S - lam**2)
    p1 = (1.5 * q[-1] - .5 * q[-2]) / S
    print(f'  t={t}: 真の値 {dlam:.4f}, 境界の項を忘れた式 {formula:.4f}, 境界の項 {-p1:.4f}')
    check('境界の項を加えると一致', formula - p1, dlam, 2e-3)
    if t == 0: check('t=0 の真の値', dlam, -4 / 45, 1e-5)

# 2 二次の消滅率 r*(kappa/2)x^2、OU過程、正規の初期分布。HR = r(m1^2+g1)/(m0^2+g0)
def hr(th, sg, m0, g0, r, T, kap=1.):
    def f(t, y):
        m, g, M, G = y
        return [-th*m - kap*g*m, -2*th*g + sg**2 - kap*g*g, -th*M - r*kap*G*M, -2*th*G + sg**2 - r*kap*G*G]
    ts = np.linspace(0, T, 40001)
    s = solve_ivp(f, (0, T), [m0, g0, m0, g0], method='DOP853', rtol=1e-12, atol=1e-14, dense_output=True).sol(ts)
    return ts, r * (s[2]**2 + s[3]) / (s[0]**2 + s[1])
for th, sg, m0, r, T, want in ((1, 1, 10, 4, 40, .658), (.1, .1, 3, 2, 400, .83)):
    ts, H = hr(th, sg, m0, 1., r, T)
    y = sg**2 / th**2
    lim = (np.sqrt(1 + r*y) - 1) / (np.sqrt(1 + y) - 1)
    i = H.argmin()
    print(f'  theta=sigma={th}, X0~N({m0},1), r={r}: 最小 {H[i]:.4f} (t={ts[i]:.3f}), 終わりの値 {H[-1]:.4f}')
    check('最小値', H[i], want, 5e-3)
    check('極限', H[-1], lim, 1e-4)

# 3, 5 ドリフトつきブラウン運動(0へ向かう向きを正)。分布関数の打ち消しを避けて高精度で計算する
mp.mp.dps = 60
def haz(t, x0, mu):
    t = mp.mpf(t); x0 = mp.mpf(x0); mu = mp.mpf(mu)
    f = x0 / mp.sqrt(2*mp.pi*t**3) * mp.exp(-(x0 - mu*t)**2 / (2*t))
    S = mp.ncdf((x0 - mu*t)/mp.sqrt(t)) - mp.exp(2*mu*x0) * mp.ncdf((-x0 - mu*t)/mp.sqrt(t))
    return f / S
lim = 2 * mp.sinh(1) / mp.sinh(2)
print('  mu=-1, x0=1→2:', [mp.nstr(haz(t, 2, -1)/haz(t, 1, -1), 6) for t in (1, 10, 100, 1000)], '極限', mp.nstr(lim, 6))
check('mu<0 の極限', haz(5000, 2, -1)/haz(5000, 1, -1), lim, 5e-4)
check('mu>0 では1', haz(5000, 2, 1)/haz(5000, 1, 1), 1, 5e-3)
grid = [mp.mpf(10)**(mp.mpf(i)/200 - 2) for i in range(0, 601)]
v = [haz(t, 1, .5)/haz(t, 1, 1) for t in grid]
i = max(range(len(v)), key=lambda j: v[j])
print('  E9-3 の最大', mp.nstr(v[i], 6), 't=', mp.nstr(grid[i], 4))
check('E9-3 の最大', v[i], .638, 1e-3)

# 4 W が1に達する時刻(E tau=∞)。グリーン関数は y<0 で 2、0<y<1 で 2(1-y)
y = sp.symbols('y', real=True)
f = (y + 3)**4 * (y - 2)**4            # [-3,2] の外で0とすると C^2 級で台が有界
G = lambda a, b, g: sp.integrate(sp.expand(sp.diff(f, y, 2) / 2 * g), (y, a, b))
lhs = G(-3, 0, 2) + G(0, 1, 2*(1 - y))
print('  E∫Lf =', lhs, ', f(1)-f(0) =', f.subs(y, 1) - f.subs(y, 0))
ok &= sp.simplify(lhs - (f.subs(y, 1) - f.subs(y, 0))) == 0

# 6 E9-5。母数は E9-2 の等倍(q01=0.3, q10=0.6, k=(0.2,2))
Q = np.array([[-.3, .3], [.6, -.6]]); K = np.diag([.2, 2.])
v, last = np.array([.6, .4]), 0.
for T in (.7, 1.1, 2.9):
    v, last = v @ expm((Q - K) * (T - last)) @ K, T
check('E9-5 の対数尤度', np.log((v @ expm((Q - K) * (4 - last))).sum()), -4.936248, 1e-6)

# 7 u(t-s,y)/u(t,x) → e^{nu s} phi(y)/phi(x)
mp.mp.dps = 80
def u_bm(t, x0, mu):
    return mp.ncdf((x0 - mu*t)/mp.sqrt(t)) - mp.exp(2*mu*x0)*mp.ncdf((-x0 - mu*t)/mp.sqrt(t))
def u_ou(t, x0): return mp.erf(x0 / mp.sqrt(mp.exp(2*t) - 1))       # theta=sigma=1
s_, x_, y_ = mp.mpf(1)/2, mp.mpf(1), mp.mpf(2)
mu = mp.mpf(1)/2
check('ドリフトつきブラウン運動', u_bm(8000 - s_, y_, mu)/u_bm(8000, x_, mu), mp.exp(mu**2/2*s_)*(y_/x_)*mp.exp(mu*(y_ - x_)), 2e-3)
check('OU過程', u_ou(20 - s_, y_)/u_ou(20, x_), mp.exp(s_)*y_/x_, 1e-10)
C = lambda t, m: mp.quad(lambda z: mp.exp(-m*m*z/2)/mp.sqrt(2*mp.pi*z**3), [t, t+10, t+100, mp.inf])
for t in (1, 5, 50):      # 優収束に使う上界 u(t,x) <= x e^{mu x} C(t)
    ok &= bool(u_bm(t, y_, mu) <= y_*mp.exp(mu*y_)*C(t, mu)*(1 + mp.mpf(10)**-20))

# 8 OU過程、パレートの初期分布(alpha=1/2)。v S'(v)/S(v) → -alpha/2
mp.mp.dps = 30
al = mp.mpf(1)/2
def Sv(v):
    r = mp.sqrt(v)
    return mp.quad(lambda z: (2*mp.ncdf(z) - 1)*al*z**(-al - 1), [1/r, 1, 5, 20, mp.inf]) * r**(-al)
v0 = mp.mpf(10)**12
check('v S\'(v)/S(v)', v0*mp.diff(Sv, v0, h=v0*mp.mpf(10)**-8)/Sv(v0), -al/2, 1e-3)
print('全部合格' if ok else '不合格あり')
sys.exit(0 if ok else 1)
