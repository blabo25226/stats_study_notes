"""不可逆な TPT の流れ: 周期2次元格子で q, q^- を解き、流量の保存と、模擬した A->B 遷移の頻度を比べる"""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla
from numba import njit, prange, set_num_threads
set_num_threads(4)
eps = 1.0; c = 1.5
def run(M,Rd=.6):
    h = 2*np.pi/M; g = np.arange(M)*h; X, Y = np.meshgrid(g, g, indexing='ij')
    # U=cos x+cos y ; b=-(I+cJ)grad U + constant drift (nonreversible)
    Ux, Uy = -np.sin(X), -np.sin(Y)
    bx = -(Ux - c*Uy)+.7; by = -(Uy + c*Ux)
    idx = np.arange(M*M).reshape(M, M); D = eps/2
    r, cc, v = [], [], []
    def add(i, j, val): r.append(i.ravel()); cc.append(j.ravel()); v.append(val.ravel())
    for ax, b in ((0, bx), (1, by)):
        up, dn = np.roll(idx, -1, ax), np.roll(idx, 1, ax)
        add(idx, up, D/h**2+b/(2*h)); add(idx, dn, D/h**2-b/(2*h)); add(idx, idx, -2*D/h**2*np.ones_like(b))
    L = sp.csr_matrix((np.concatenate(v), (np.concatenate(r), np.concatenate(cc))), shape=(M*M, M*M))
    A_ = L.T.tolil(); A_[0] = np.ones(M*M); rhs = np.zeros(M*M); rhs[0] = 1/h**2
    p = sla.spsolve(A_.tocsc(), rhs)
    LR = sp.diags(1/p)@L.T@sp.diags(p)
    d = lambda x0, y0: np.hypot(np.angle(np.exp(1j*(X-x0))), np.angle(np.exp(1j*(Y-y0))))
    A = (d(1., 1.) < Rd).ravel(); B = (d(4., 4.) < Rd).ravel(); C = ~(A | B)
    def solve(G, one, zero):
        q = np.zeros(M*M); q[one] = 1
        q[C] = sla.spsolve(G[C][:, C].tocsc(), -G[C][:, one]@np.ones(one.sum())); return q
    q, qm = solve(L, B, A), solve(LR.tocsr(), A, B)
    # discrete reactive rate (exact for the grid chain)
    nu_chain = 0
    P = sp.diags(p*qm)@L@sp.diags(q)
    nu_chain = P[A][:, ~A].sum()*h**2
    # continuum formula: flux of J_R across a closed curve around A
    P2, Q, QM = p.reshape(M, M), q.reshape(M, M), qm.reshape(M, M)
    dx = lambda f, ax: (np.roll(f, -1, ax)-np.roll(f, 1, ax))/(2*h)
    JR = []
    for ax, b in ((0, bx), (1, by)):
        J = b*P2-D*dx(P2, ax)
        JR.append(Q*QM*J+D*P2*(QM*dx(Q, ax)-Q*dx(QM, ax)))
    from scipy.interpolate import RectBivariateSpline as S
    sx, sy = S(g, g, JR[0]), S(g, g, JR[1]); out = []
    for R in (.7, .85, 1.0):
        t = np.arange(2000)*2*np.pi/2000
        out.append((sx.ev(1+R*np.cos(t), 1+R*np.sin(t))*np.cos(t)+sy.ev(1+R*np.cos(t), 1+R*np.sin(t))*np.sin(t)).mean()*2*np.pi*R)
    return nu_chain, out
for M,Rd in ((250,.6),(350,.6),(350,.574),(350,.587)):
    print(M,Rd,run(M,Rd),flush=True)
@njit
def sim(T, dt, seed):
    np.random.seed(seed); x = 1.; y = 1.; last = 0; n = 0; s = np.sqrt(eps*dt)
    for k in range(int(T/dt)):
        ux = -np.sin(x); uy = -np.sin(y)
        x += (-(ux-c*uy)+.7)*dt+s*np.random.randn(); y += (-(uy+c*ux))*dt+s*np.random.randn()
        x %= 2*np.pi; y %= 2*np.pi
        if (x-1)**2+(y-1)**2 < .36: last = 1
        elif (x-4)**2+(y-4)**2 < .36:
            if last == 1: n += 1
            last = 2
    return n
@njit(parallel=True)
def many(T,dt,seeds):
    o=np.zeros(len(seeds))
    for i in prange(len(seeds)): o[i]=sim(T,dt,seeds[i])
    return o
for dt,T in ((2e-3,2.5e5),(5e-4,2.5e5)):
    n=many(T,dt,np.arange(100,108)).sum(); print('sim dt',dt,n/(8*T),'+-',np.sqrt(n)/(8*T),flush=True)
