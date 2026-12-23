"""E2査読B: Kramers 1次元の表（両文書）、固有値、TPT、2次元 Eyring-Kramers の差分解"""
import numpy as np, scipy.sparse as sps, scipy.sparse.linalg as sla
from scipy.linalg import eigh_tridiagonal
U = lambda x: x**4/4-x**2/2

def mfpt(eps, x0, c, n=400001, lo=-4.0):
    x = np.linspace(lo, c, n); h = x[1]-x[0]
    e = np.exp(-2*(U(x)+0.25)/eps); G = np.concatenate([[0], np.cumsum((e[1:]+e[:-1])/2)*h])
    f = 2/eps*np.exp(2*(U(x)+0.25)/eps)*G
    i = np.searchsorted(x, x0-1e-9)
    return np.sum((f[i+1:]+f[i:-1])/2)*h

print('大偏差 6.6: eps, exact, kramers, ratio, (ratio-1)/eps, top/kramers*2, 2/lam1')
for eps in (0.25, 0.2, 0.16, 0.125, 0.1, 0.05, 0.025, 0.0125):
    T = mfpt(eps, -1, 1); Tk = 2*np.pi/np.sqrt(2)*np.exp(0.5/eps); T0 = mfpt(eps, -1, 0)
    lam = np.nan
    if eps >= 0.05:
        n = 6000; g = np.linspace(-2.6, 2.6, n); h = g[1]-g[0]
        # 対称化した有限体積の L
        w = np.exp(-2*U(g)/eps); mid = np.exp(-2*U((g[1:]+g[:-1])/2)/eps)
        off = eps/2/h**2*mid/np.sqrt(w[1:]*w[:-1])
        d = np.zeros(n); d[:-1] += eps/2/h**2*mid/w[:-1]; d[1:] += eps/2/h**2*mid/w[1:]
        ev = eigh_tridiagonal(d, -off, select='i', select_range=(0, 2), eigvals_only=True); lam = ev[1]
    print(f'{eps:7.4f} {T:12.5g} {Tk:12.5g} {T/Tk:7.4f} {(T/Tk-1)/eps:7.3f} {2*T0/Tk:7.4f} {2/lam:12.6g} rel {2/lam/T-1:.2e}')

print('確率物理 6.5: betaDU, ratio, 1+1.5kT, top ratio')
for bd in (1.25, 2.5, 5, 10, 20):
    k = 0.25/bd; Tk = 2*np.pi/np.sqrt(2)*np.exp(bd)
    print(bd, round(mfpt(2*k, -1, 1)/Tk, 4), round(1+1.5*k, 4), round(mfpt(2*k, -1, 0)/Tk, 4), ' tau', round(mfpt(2*k, -1, 1), 3))

print('TPT: nu*(T_AB+T_BA) (1であるべき)')
for eps in (0.25, 0.1):
    x = np.linspace(-1, 1, 200001); h = x[1]-x[0]; xx = np.linspace(-4, 4, 400001)
    Z = np.sum(np.exp(-2*U(xx)/eps))*(xx[1]-xx[0]); r = np.exp(2*U(x)/eps); Iq = np.sum((r[1:]+r[:-1])/2)*h
    qp = r/Iq; f = eps/2*np.exp(-2*U(x)/eps)/Z*qp**2; nu = np.sum((f[1:]+f[:-1])/2)*h
    print(eps, nu*2*mfpt(eps, -1, 1))

print('2次元 EK: eps, T_fd, EK, ratio, (ratio-1)/eps, /1D formula')
def ek2d(eps, h):
    xs = np.arange(-2.4, 1+h/2, h); ys = np.arange(-2.0, 2+h/2, h); nx, ny = len(xs), len(ys)
    UU = lambda x, y: x**4/4-x**2/2+0.5*(1+x**2)*y**2
    X, Y = np.meshgrid(xs, ys, indexing='ij'); idx = np.arange(nx*ny).reshape(nx, ny)
    E = lambda x, y: np.exp(-2*(UU(x, y))/eps)
    rows = []; cols = []; vals = []; dg = np.zeros(nx*ny)
    for (i, j, wm) in ((idx[:-1], idx[1:], E((X[:-1]+X[1:])/2, Y[:-1])), (idx[:, :-1], idx[:, 1:], E(X[:, :-1], (Y[:, :-1]+Y[:, 1:])/2))):
        i = i.ravel(); j = j.ravel(); w = eps/2/h**2*wm.ravel()
        rows += [i, j]; cols += [j, i]; vals += [-w, -w]; np.add.at(dg, i, w); np.add.at(dg, j, w)
    rows.append(np.arange(nx*ny)); cols.append(np.arange(nx*ny)); vals.append(dg)
    M = sps.csc_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))))
    free = idx[:-1].ravel()                      # x=1 で吸収
    keep = E(X, Y).ravel()[free] > 1e-60; free = free[keep]
    S = sps.diags(1/np.sqrt(M.diagonal()[free])); A = S@M[free][:, free]@S
    sol = S@sla.spsolve(A.tocsc(), S@E(X, Y).ravel()[free])
    T = np.full(nx*ny, np.nan); T[free] = sol
    return T[idx[np.argmin(abs(xs+1)), np.argmin(abs(ys))]]
for eps in (0.16, 0.125, 0.1, 0.05, 0.03):
    r = [ek2d(eps, h) for h in (0.04, 0.02)]; T = (4*r[1]-r[0])/3; ek = np.pi*np.exp(0.5/eps)
    print(f'{eps} {T:.5g} {ek:.5g} {T/ek:.4f} {(T/ek-1)/eps:.3f} {T/ek/np.sqrt(2):.4f}  (h差 {r[0]/r[1]-1:.1e})', flush=True)
