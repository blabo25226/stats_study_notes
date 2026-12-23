"""E2査読D: 確率物理ノートのモンテカルロ検算（numba 並列、4スレッド）"""
import numpy as np, numba as nb, time, sys
from scipy.integrate import quad
nb.set_num_threads(4)
which = sys.argv[1:] or ['kr', 'sk', 'jz', 'hs', 'tur']
t0 = time.time()

@nb.njit(parallel=True)
def under(gam, kT, dt, tot, npart, seed):
    """BAOAB。x>=1 到達で井戸の底から再出発。合計時間と脱出回数、m=1"""
    ev = np.zeros(npart); T = np.zeros(npart); T2 = np.zeros(npart)
    c1 = np.exp(-gam*dt); c2 = np.sqrt(kT*(1-c1*c1)); ns = int(tot/dt)
    for i in nb.prange(npart):
        np.random.seed(seed+i); x = -1.0; v = np.sqrt(kT)*np.random.randn(); t = 0.0
        for k in range(ns):
            v += .5*dt*(x-x**3); x += .5*dt*v; v = c1*v+c2*np.random.randn(); x += .5*dt*v; v += .5*dt*(x-x**3); t += dt
            if x >= 1.0:
                ev[i] += 1; T[i] += t; x = -1.0; v = np.sqrt(kT)*np.random.randn(); t = 0.0
        T[i] += t
    return ev, T

def mm(gam, kT):
    I = 4/3; d = gam*I/kT; wb = 1.0; w0 = np.sqrt(2)
    A = np.exp(quad(lambda l: np.log(1-np.exp(-d*(l*l+.25)))/(l*l+.25), -np.inf, np.inf, limit=400)[0]/(2*np.pi))
    lp = np.sqrt(gam**2/4+wb**2)-gam/2; tst = w0/2/np.pi*np.exp(-.25/kT)
    return A*lp/wb*tst, lp/wb*tst, d*tst, tst

if 'kr' in which:
    kT = .05
    print('--- 低減衰Kramers kT=0.05: gamma, tau_sim±, 1/k_MM, 1/k(中〜強), 1/k(弱摩擦), 1/k_TST', flush=True)
    for gam, tot in ((.02, 3e4), (.005, 6e4), (.002, 1e5)):
        ev, T = under(gam, kT, .05, tot, 64, 1); n = ev.sum(); tau = T.sum()/n
        a, b, c, d = mm(gam, kT)
        print(f'{gam:6.3f} {tau:9.1f} ± {tau/np.sqrt(n):6.1f}  MM {1/a:9.1f}  KH {1/b:8.1f}  weak {1/c:9.1f}  TST {1/d:6.1f}  [{time.time()-t0:.0f}s]', flush=True)

@nb.njit(parallel=True)
def sk(m, n, tT, nst, seed):
    x_ = np.zeros(n); dt = tT/nst
    for i in nb.prange(n):
        np.random.seed(seed+i); x = 0.0; v = np.random.randn()/np.sqrt(m)
        for k in range(nst):
            x += .5*dt*v; g = 1+.5*np.tanh(x); c = np.exp(-g*dt/m); v = c*v+np.sqrt((1-c*c)/m)*np.random.randn(); x += .5*dt*v
        x_[i] = x
    return x_

if 'sk' in which:
    print('--- 位置依存摩擦 gamma=1+0.5tanh x, kT=1, t=0.2 の E[X]（PDEで厳密、逆方向方程式）')
    import scipy.sparse as sps, scipy.sparse.linalg as sla
    x = np.linspace(-9, 9, 7201); h = x[1]-x[0]; g = 1+.5*np.tanh(x); D = 1/g; Dp = -.5/np.cosh(x)**2/g**2
    for nm, al in (('Ito', 0), ('Strat', .5), ('antiIto', 1)):
        b = al*Dp; lo = D/h**2-b/2/h; up = D/h**2+b/2/h; lo[-1] = 0; up[0] = 0
        L = sps.diags([lo[1:], -2*D/h**2, up[:-1]], [-1, 0, 1], format='lil'); L[0, :] = 0; L[-1, :] = 0; L = L.tocsc()
        nt = 400; dt = .2/nt; I = sps.identity(len(x), format='csc'); lu = sla.splu((I-dt/2*L).tocsc()); u = x.copy()
        for _ in range(nt): u = lu.solve((I+dt/2*L)@u)
        print('  ', nm, u[len(x)//2])
    for m in (.02, .005):
        r = sk(m, 200000, .2, int(max(100, .2/m*10)), 7); print(f'   m={m}: {r.mean():.4f} ± {r.std()/np.sqrt(len(r)):.4f}', flush=True)

@nb.njit(parallel=True)
def stiff(k0, k1, tau, n, nst, seed):
    """U=k(t)x^2/2, gamma=T=1。仕事W, X0, Xtau, 熱q=∫F∘dX"""
    dt = tau/nst; out = np.zeros((n, 4))
    for i in nb.prange(n):
        np.random.seed(seed+i); x = np.random.randn()/np.sqrt(k0); x0 = x; W = 0.; q = 0.
        for j in range(nst):
            ka = k0+(k1-k0)*j/nst; kb = k0+(k1-k0)*(j+1)/nst; km = .5*(ka+kb)
            W += .5*(kb-ka)*.5*x*x; e = np.exp(-km*dt); xn = e*x+np.sqrt((1-e*e)/km)*np.random.randn()
            q += -km*.5*(x+xn)*(xn-x); x = xn; W += .5*(kb-ka)*.5*x*x
        out[i] = (W, x0, x, q)
    return out

if 'jz' in which:
    print('--- 剛性を変える調和ポテンシャル k:1->3, tau=0.7 （dF=ln3/2=%.4f）' % (np.log(3)/2))
    n = 500000; f = stiff(1., 3., .7, n, 100, 1); r = stiff(3., 1., .7, n, 100, 10**7)
    e = np.exp(-f[:, 0]); print('   <e^-W>=', e.mean(), '±', e.std()/np.sqrt(n), ' 理論', 3**-.5, ' <W>=', f[:, 0].mean())
    h, ed = np.histogram(f[:, 0], np.linspace(.05, 2.05, 21)); hr, _ = np.histogram(-r[:, 0], ed); mid = (ed[1:]+ed[:-1])/2; ok = (h > 500) & (hr > 500)
    y = np.log(h[ok]/hr[ok]); sl = np.polyfit(mid[ok], y, 1, w=np.sqrt(1/(1/h[ok]+1/hr[ok]))); print('   Crooks: log P_F(W)/P_R(-W) の傾き, 切片', sl, ' 期待 1,', -np.log(3)/2)
    # 非定常の全エントロピー生成: 分散 s(t): s'=-2k s+2
    from scipy.integrate import solve_ivp
    st = solve_ivp(lambda t, s: -2*(1+2*t/.7)*s+2, (0, .7), [1.], rtol=1e-10, atol=1e-12).y[0, -1]
    ds = f[:, 3]+(.5*np.log(2*np.pi*st)+f[:, 2]**2/2/st)-(.5*np.log(2*np.pi)+f[:, 1]**2/2)
    e = np.exp(-ds); print('   非定常IFT <e^-ds_tot>=', e.mean(), '±', e.std()/np.sqrt(n), ' <ds_tot>=', ds.mean())
    for z in (.2, .5, 1): print('   P(ds<=-%g)=%.5f <= %.5f' % (z, (ds <= -z).mean(), np.exp(-z)))

# リング: U=lam cos x, 一定力 f, gamma=T=1
def ring_tables(lams, f, M=1024):
    x = np.arange(M)*2*np.pi/M; ph = np.zeros((len(lams), M)); vs = np.zeros((len(lams), M)); K = np.fft.fftfreq(M, 1/M)
    from numpy.fft import fft, ifft
    for a, l in enumerate(lams):
        # J const: p'=F p - J, F=l sin x+f ; フーリエ疎行列で解く
        N = 48; ks = np.arange(-N, N+1); A = np.zeros((2*N+1, 2*N+1), complex)
        for r, k in enumerate(ks):
            A[r, r] += 1j*k-f
            if r > 0: A[r, r-1] -= l/2j
            if r < 2*N: A[r, r+1] += l/2j
        # A c = -J δ_{k0}, 規格化 c0=1/2pi
        rhs = np.zeros(2*N+1, complex); rhs[N] = -1; cc = np.linalg.solve(A, rhs); J = (1/2/np.pi)/cc[N].real; cc = cc*J
        p = np.real(sum(cc[r]*np.exp(1j*k*x) for r, k in enumerate(ks))); ph[a] = -np.log(p); vs[a] = J/p
    return x, ph, vs

@nb.njit
def interp2(tab, a, x, M):
    u = (x % (2*np.pi))/(2*np.pi)*M; i = int(u); w = u-i; i %= M; j = (i+1) % M
    ia = min(int(a), tab.shape[0]-2); wa = a-ia
    return (1-wa)*((1-w)*tab[ia, i]+w*tab[ia, j])+wa*((1-w)*tab[ia+1, i]+w*tab[ia+1, j])

@nb.njit(parallel=True)
def ring(l0, l1, f, tau, n, nst, ph, vs, seed):
    M = ph.shape[1]; NL = ph.shape[0]-1; dt = tau/nst; out = np.zeros((n, 5)); p0 = np.exp(-ph[0]); pm = p0.max(); sq = np.sqrt(2*dt)
    for i in nb.prange(n):
        np.random.seed(seed+i)
        while True:
            x = np.random.random()*2*np.pi
            if np.random.random()*pm < np.exp(-interp2(ph, 0., x, M)): break
        x0 = x; Y = 0.; qhk = 0.; q = 0.
        for j in range(nst):
            la = l0+(l1-l0)*j/nst; lb = l0+(l1-l0)*(j+1)/nst; aa = NL*j/nst; ab = NL*(j+1)/nst; am = .5*(aa+ab); lm = .5*(la+lb)
            Y += .5*(interp2(ph, ab, x, M)-interp2(ph, aa, x, M))
            F = lm*np.sin(x)+f; xi = sq*np.random.randn(); xp = x+F*dt+xi; F2 = lm*np.sin(xp)+f; xn = x+.5*(F+F2)*dt+xi
            mx = .5*(x+xn); qhk += interp2(vs, am, mx, M)*(xn-x); q += (lm*np.sin(mx)+f)*(xn-x); x = xn
            Y += .5*(interp2(ph, ab, x, M)-interp2(ph, aa, x, M))
        out[i] = (Y, qhk, q, interp2(ph, NL*1., x, M)-interp2(ph, 0., x0, M), x-x0)
    return out

if 'hs' in which:
    print('--- リング U=lam cos x + 力 f=1.5, lam:0.5->2.5, tau=1'); f = 1.5; n = 200000
    lams = np.linspace(.5, 2.5, 81); _, ph, vs = ring_tables(lams, f)
    o = ring(.5, 2.5, f, 1., n, 400, ph, vs, 3); mc = lambda a: (a.mean(), a.std()/np.sqrt(len(a)))
    print('   Hatano-Sasa <e^-Y>', mc(np.exp(-o[:, 0]))); print('   <e^-qhk>', mc(np.exp(-o[:, 1])), ' <qhk>', o[:, 1].mean())
    qex = o[:, 2]-o[:, 1]; print('   <e^{-dphi-qex}>', mc(np.exp(-o[:, 3]-qex)), ' <dphi>', o[:, 3].mean(), '>= -<qex>', -qex.mean())
    print('   Y - (dphi+qex) の平均絶対値', np.abs(o[:, 0]-o[:, 3]-qex).mean())
    _, p1, v1 = ring_tables(np.array([1.5, 1.5]), f); x = np.arange(1024)*2*np.pi/1024; sig = (v1[0]**2*np.exp(-p1[0])).mean()*2*np.pi
    for tau in (.5, 2., 8.):
        o = ring(1.5, 1.5, f, tau, 60000, int(tau*200), p1, v1, 5); d = o[:, 4]; print(f'   TURリング tau={tau}: Var/mean^2 *tau*sigma/2 = {d.var()/d.mean()**2*tau*sig/2:.4f} (>=1)  <e^-ds>={np.exp(-o[:, 2]-o[:, 3]).mean():.4f}')

@nb.njit(parallel=True)
def ce(D, c, tau, n, nst, seed, burn):
    dt = tau/nst; out = np.zeros((n, 7)); sq = np.sqrt(2*D*dt); nb_ = int(burn/dt)
    for i in nb.prange(n):
        np.random.seed(seed+i); x = 0.; y = 0.
        if burn == 0: x = np.random.randn(); y = np.random.randn()
        J = 0.; q = 0.; x0 = 0.; y0 = 0.
        for j in range(nst+nb_):
            if j == nb_: x0 = x; y0 = y
            b1 = -D*x-c*x*(1-y*y); b2 = -D*y+c*y*(1-x*x); r1 = sq*np.random.randn(); r2 = sq*np.random.randn(); xp = x+b1*dt+r1; yp = y+b2*dt+r2
            B1 = -D*xp-c*xp*(1-yp*yp); B2 = -D*yp+c*yp*(1-xp*xp); xn = x+.5*(b1+B1)*dt+r1; yn = y+.5*(b2+B2)*dt+r2
            if j >= nb_:
                mx = .5*(x+xn); my = .5*(y+yn); dx = xn-x; dy = yn-y
                J += c*(-mx*(1-my*my)*dx+my*(1-mx*mx)*dy); q += ((-D*mx-c*mx*(1-my*my))*dx+(-D*my+c*my*(1-mx*mx))*dy)/D
            x = xn; y = yn
        out[i] = (x, y, J, q+(x*x+y*y-x0*x0-y0*y0)/2, 0., 0., 0.)
    return out

if 'tur' in which:
    D, c = 1., 2.; sig = 4*c*c/D
    o = ce(D, c, .01, 40000, 5, 11, 5.); x, y = o[:, 0], o[:, 1]
    print('--- 反例1 原点から t=8: Ex2,Ey2,Ex4,Ex2y2,P|x|<1', (x*x).mean(), (y*y).mean(), (x**4).mean(), (x*x*y*y).mean(), (abs(x) < 1).mean())
    for tau in (.05, .2, 1.):
        o = ce(D, c, tau, 60000, int(tau*1000), 21, 0.); J = o[:, 2]
        print(f'   TUR 2D tau={tau}: <J>/tau={J.mean()/tau:.3f}(理論{4*c*c}) Var/mean^2*tau*sig/2={J.var()/J.mean()**2*tau*sig/2:.3f}  <ds>/tau={o[:, 3].mean()/tau:.3f}(理論{sig})  <e^-ds>={np.exp(-o[:, 3]).mean():.3f}', flush=True)
print('time', time.time()-t0)
