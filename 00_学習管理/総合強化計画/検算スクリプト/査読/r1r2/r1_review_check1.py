# 査読用: 設計書R1の式と数値の検算（記号計算と求積）
import numpy as np, sympy as sp, mpmath as mp
from scipy.linalg import expm, solve_continuous_lyapunov
from scipy.integrate import solve_ivp, quad
from scipy.special import lambertw

def h(s): print("\n##", s)

h("Laplace 1次補正（Gauss型摂動展開で導出）")
a, b3, b4, lam, u = sp.symbols('a b3 b4 lam u', positive=True)
# phi = a x^2/2 + b3 x^3/6 + b4 x^4/24, x=u/sqrt(lam*a)
m = lambda k: sp.factorial2(k-1) if k % 2 == 0 else 0
corr = sp.Rational(1, 2)*b3**2/36*m(6)/a**3 - b4/24*m(4)/a**2
print(sp.simplify(corr - (5*b3**2/(24*a**3) - b4/(8*a**2))))
print("Stirling:", corr.subs({a: 1, b3: -2, b4: 6}))

h("実積分")
print(mp.quad(lambda x: mp.log(x)/(x**2-1), [0, 1, mp.inf]), mp.pi**2/4)
al = mp.mpf('0.3'); print(mp.quad(lambda x: x**(al-1)/(1+x), [0, 1, 10, mp.inf]), mp.pi/mp.sin(mp.pi*al))
print("1-gamma:", 1-mp.euler, mp.nsum(lambda n: mp.log((n+1)/n)-1/(n+1), [1, mp.inf]))
print("Gibbs", mp.si(mp.pi)/mp.pi-0.5)
for L in (50, 200, 1000):
    print("int exp(-L x(1-x)) * L/2", mp.quad(lambda x: mp.exp(-L*x*(1-x)), [0, .05, .5, .95, 1])*L/2)

h("Kramers比と頂上までの半分")
def kram(kT, xc):
    be = 1/kT; U = lambda x: x**4/4-x**2/2
    xs = np.linspace(-4, 2, 600001); dx = xs[1]-xs[0]
    e = np.exp(-be*(U(xs)+.25)); c = np.concatenate([[0], np.cumsum((e[1:]+e[:-1])/2)*dx])
    f = np.exp(be*(U(xs)+.25))*c
    msk = (xs >= -1-1e-9) & (xs <= xc+1e-9)
    y = f[msk]; return (y.sum()-(y[0]+y[-1])/2)*dx/kT
for kT in (.1, .05, .03, .01):
    asym = 2*np.pi/np.sqrt(2)*np.exp(.25/kT)
    print(kT, "ratio xc=1:", kram(kT, 1.)/asym, " top/other:", kram(kT, 0.)/kram(kT, 1.))

h("遅延方程式 lam + a e^{-lam tau}=0, tau=1: 最右根")
for at in (.2, .36, .37, 1., 1.5, np.pi/2, 1.6, 2.):
    r = max((lambertw(-at, k) for k in range(-3, 4)), key=lambda z: z.real)
    print(at, r)
print("1/e=", np.exp(-1))

h("非可換でも d/dt e^A = A' e^A となる例")
# (e^z-1)/z = 1, z != 0
z = mp.findroot(lambda z: (mp.exp(z)-1)/z-1, mp.mpc(2, 7.4)); print("z", z)
z = complex(z)
A = np.diag([z, 0]).astype(complex); E = np.array([[0, 1], [0, 0]], complex)
eps = 1e-6
dF = (expm(A+eps*E)-expm(A-eps*E))/(2*eps)
print("|dF - E e^A|", abs(dF-E@expm(A)).max(), "|dF - e^A E|", abs(dF-expm(A)@E).max(), "|[A,E]|", abs(A@E-E@A).max())
# 一般の場合に不成立
A2 = np.array([[1., 2], [0, -1]]); E2 = np.array([[0., 0], [1, 0]])
dF2 = (expm(A2+eps*E2)-expm(A2-eps*E2))/(2*eps); print("generic", abs(dF2-E2@expm(A2)).max())
I = sum(expm(s*A2)@E2@expm((1-s)*A2)*w for s, w in zip((np.polynomial.legendre.leggauss(20)[0]+1)/2, np.polynomial.legendre.leggauss(20)[1]/2))
print("Frechet積分", abs(I-dF2).max())

h("x'=A(t)x の解が exp(int A) だが異時刻のAが非可換な例")
# A(t)=0 on [0,1) は自明; ブロック: 周期的に戻る例として e^{B(t)} を直接作る -> B' を A から計算
# B(t)=t*A0 は可換。非可換例: 上のAを使い B(s)=A+s*N, N=E: B' e^{B} = d/ds e^{B} for all s ?
for s in (0., .5, 2.):
    d = (expm(A+(s+eps)*E)-expm(A+(s-eps)*E))/(2*eps); print(s, abs(d-E@expm(A+s*E)).max())

h("Markus-Yamabe")
def M(t):
    c, s = np.cos(t), np.sin(t)
    return np.array([[-1+1.5*c*c, 1-1.5*s*c], [-1-1.5*s*c, -1+1.5*s*s]])
print(np.linalg.eigvals(M(.7)), (-1+1j*np.sqrt(7))/4)
sol = solve_ivp(lambda t, y: (M(t)@y.reshape(2, 2)).ravel(), [0, 2*np.pi], np.eye(2).ravel(), rtol=1e-11, atol=1e-13)
print("Floquet指数", np.log(abs(np.linalg.eigvals(sol.y[:, -1].reshape(2, 2))))/(2*np.pi))

h("過渡増幅 / Lyapunov")
B = np.array([[-1., 10], [0, -2]]); print(max(np.linalg.eigvalsh((B+B.T)/2)), max(np.linalg.norm(expm(B*t), 2) for t in np.linspace(0, 5, 501)))
a_ = np.array([[2., .3], [.3, 1]]); S = solve_continuous_lyapunov(B, -a_)
ts = np.linspace(0, 30, 6001); J = np.array([expm(B*t)@a_@expm(B.T*t) for t in ts]); S2 = np.trapz(J, ts, axis=0); print(abs(S-S2).max())

h("MM系の誤差、Hopf、Duffing、サドルノード通過")
K, l = 1., .5
for ep in (.1, .05, .025):
    sol = solve_ivp(lambda t, y: [-y[0]+(y[0]+K-l)*y[1], (y[0]-(y[0]+K)*y[1])/ep], [0, 5], [1, 0], method='LSODA', rtol=1e-10, atol=1e-12, dense_output=True)
    out = solve_ivp(lambda t, y: [-l*y[0]/(y[0]+K)], [0, 5], [1.], rtol=1e-11, atol=1e-13, dense_output=True)
    t = np.concatenate([np.linspace(0, 20*ep, 4001), np.linspace(20*ep, 5, 4001)]) if 20*ep < 5 else np.linspace(0, 5, 8001)
    s0 = out.sol(t)[0]; co = s0/(s0+K); c = sol.sol(t)[1]
    comp = co - .5*np.exp(-2*t/ep)
    print(ep, abs(c-co).max(), abs(c-comp).max())
mu = .05; sol = solve_ivp(lambda t, y: [mu*y[0]-y[1]-y[0]**3, y[0]], [0, 600], [.2, 0], rtol=1e-9, atol=1e-11, dense_output=True)
t = np.linspace(560, 600, 40001); print("Hopf", sol.sol(t)[0].max(), np.sqrt(4*mu/3))
for A0, ep in ((1., .1), (1., .01)):
    ev = lambda t, y: y[1]; ev.direction = -1; ev.terminal = False
    s_ = solve_ivp(lambda t, y: [y[1], -y[0]-ep*y[0]**3], [0, 20], [A0, 0], events=ev, rtol=1e-11, atol=1e-13)
    T = np.diff([x for x in s_.t_events[0]]).mean(); print("Duffing", 2*np.pi/T, 1+3/8*ep*A0**2)
print("通過時間", quad(lambda x: 1/(x*x+.01), -np.inf, np.inf)[0], np.pi/.1)
