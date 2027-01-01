# 第三者検証 E10: 査読者のスクリプトとは独立に作成
import numpy as np, sympy as sp
from scipy.linalg import eigh_tridiagonal, expm
from scipy.integrate import solve_ivp, quad

print("== 修正1 SL形")
x, D, b, k = sp.symbols('x D beta k', positive=True)
U = sp.Function('U')(x); f = sp.Function('f')(x)
L = D*sp.diff(f, x, 2) - D*b*sp.diff(U, x)*sp.diff(f, x)
p = D*sp.exp(-b*U); w = sp.exp(-b*U)
print(" (p f')'/w - Lf =", sp.simplify(sp.diff(p*sp.diff(f, x), x)/w - L))
p2 = sp.exp(-b*U)
print(" 旧形 (w f')'/w / Lf =", sp.simplify(sp.diff(p2*sp.diff(f, x), x)/w / L))

print("== 修正2 反例")
Q = np.array([[-4, 1, 3], [1.1, -1.3, .2], [3, .2, -3.2]])
ev, V = np.linalg.eig(Q.T)
pi = np.real(V[:, np.argmin(abs(ev))]); pi /= pi.sum()
print(" eig", np.sort(ev), " pi", pi)
F = pi[:, None]*Q
print(" pi_i q_ij - pi_j q_ji の最大", abs(F-F.T).max(), " cycle", 1*.2*3, 3*.2*1.1)
# 詳細釣り合いが成り立つ <=> pi 内積で対称 ; 固有値が実の割合（乱数の3状態・4状態）
rng = np.random.default_rng(3)
for n in (3, 4, 8):
    c = 0
    for _ in range(4000):
        A = np.exp(rng.normal(size=(n, n))); np.fill_diagonal(A, 0); A -= np.diag(A.sum(1))
        c += np.all(abs(np.linalg.eigvals(A).imag) < 1e-9)
    print(f" n={n} 乱数の生成行列で固有値がすべて実の割合 {c/4000:.3f}")

print("== 修正4 時間")
lo = 10+30+50*.3+60+70+60; hi = 10+40+70*.3+80+90+80
print(" 合計", lo, hi, " PH4を18章中3章とすると", 230+50*3/18, 300+70*3/18)

print("== 修正5 Verlet")
for hw in (1.9, 2.0, 2.1):
    M = np.array([[1-hw**2/2, hw], [-hw*(1-hw**2/4), 1-hw**2/2]])
    z = np.array([1., 0.3]); m = 0
    for _ in range(4000):
        z = M@z; m = max(m, abs(z).max())
        if m > 1e12: break
    print(f" h*omega={hw}: det={np.linalg.det(M):.6f} tr={np.trace(M):.3f} max|z|={m:.3g}")

print("== 二重井戸 lambda1/(2k) （U=x^4/4-x^2/2, Schrodinger 型の偶奇分離で計算）")
# 奇関数の固有関数: 半区間 x>0 に吸収壁。スペクトル量は 1/lambda1 の反復（積分作用素のべき乗法）で求め、差分法の丸め誤差を避ける
def lam_odd(beta, N=20001):
    Lx = 3.0 if beta <= 40 else 2.2
    xs = np.linspace(0, Lx, N); dx = xs[1]-xs[0]
    u = xs**4/4-xs**2/2
    um = u.min(); e_m = np.exp(-beta*(u-um)); e_p = np.exp(beta*(u-um))
    D_ = 1/beta
    f_ = np.tanh(5*xs)
    lam = 0
    for _ in range(60):
        g = e_m*f_
        tail = np.concatenate([np.cumsum(((g[1:]+g[:-1])/2*dx)[::-1])[::-1], [0]])  # 桁落ちを避けて右から積算
        h = e_p*tail/D_
        F_ = np.concatenate([[0], np.cumsum((h[1:]+h[:-1])/2*dx)])
        lam_new = (e_m*f_*f_).sum()/(e_m*f_*F_).sum()
        f_ = F_/F_.max()
        if abs(lam_new-lam) < 1e-13*lam_new: break
        lam = lam_new
    return lam_new
for bd in (2, 4, 8, 10, 15, 20, 30, 40):
    beta = 4*bd
    kK = np.sqrt(2*1)/(2*np.pi)*np.exp(-bd)
    print(f" beta dU={bd}: lambda1/(2k)={lam_odd(beta)/(2*kK):.4f}  (1-ratio)*betaDU={(1-lam_odd(beta)/(2*kK))*bd:.3f}")

print("== Jarzynski E[W] の操作時間依存 (k:1->3, beta=gamma=1)")
for tf in (.25, 1., 4.):
    kt = lambda t: 1+2*t/tf
    s = solve_ivp(lambda t, y: [-2*kt(t)*y[0]+2, (1/tf)*y[0]], (0, tf), [1., 0.], rtol=1e-10, atol=1e-12)
    print(f" tf={tf}: E[W]={s.y[1,-1]:.4f}")

print("== 最大値原理: u_t = u_xx - V u")
N = 200; xs = np.linspace(0, 1, N+2)[1:-1]; h = xs[1]-xs[0]
Lap = (np.diag(-2*np.ones(N))+np.diag(np.ones(N-1), 1)+np.diag(np.ones(N-1), -1))/h**2
Lap[0, 0] = Lap[-1, -1] = -1/h**2  # 無流束
for V0 in (-1., 1.):
    u = expm(Lap-V0*np.eye(N))@np.ones(N)
    print(f" V={V0}: 初期値の最大 1 -> t=1 の最大 {u.max():.4f}")

print("== §1.5 同次ポテンシャルの非識別性: u=x^2/2")
l, U0, c, X = sp.symbols('l U0 c X', positive=True)
print(" U の差", sp.simplify(c**2*U0*(X/(c*l))**2/2 - U0*(X/l)**2/2))
