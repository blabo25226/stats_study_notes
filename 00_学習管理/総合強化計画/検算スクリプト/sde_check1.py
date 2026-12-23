# -*- coding: utf-8 -*-
# Deterministic checks (SymPy / mpmath / SciPy) for the SDE catalogue.
import sys, traceback
import numpy as np
import sympy as sp
import mpmath as mp
from scipy import stats, integrate, linalg

def hdr(s):
    print("\n== " + s, flush=True)

def run(f):
    try:
        f()
    except Exception:
        print("FAILED:", f.__name__)
        traceback.print_exc(file=sys.stdout)

x = sp.symbols('x', positive=True)
kap, th, sig, r, K, k, g, a0, eps, mu, al, t1, t2 = sp.symbols(
    'kappa theta sigma r K k gamma a0 epsilon mu alpha theta1 theta2', positive=True)

def stat_res(b, a, p, var=x):
    e = (-sp.diff(b * p, var) + sp.Rational(1, 2) * sp.diff(a * p, var, 2)) / p
    return sp.simplify(sp.powsimp(sp.simplify(e), force=True))

def c_stationary():
    hdr("1. stationary FP residual  -(b p)' + (1/2)(a p)''  (should be 0)")
    print("CIR      ", stat_res(kap*(th-x), sig**2*x, x**(2*kap*th/sig**2-1)*sp.exp(-2*kap*x/sig**2)))
    print("WF       ", stat_res(t1/2*(1-x)-t2/2*x+al*x*(1-x), x*(1-x), x**(t1-1)*(1-x)**(t2-1)*sp.exp(2*al*x)))
    print("Jacobi   ", stat_res(kap*(th-x), sig**2*x*(1-x), x**(2*kap*th/sig**2-1)*(1-x)**(2*kap*(1-th)/sig**2-1)))
    print("logistic ", stat_res(r*x*(1-x/K), sig**2*x**2, x**(2*r/sig**2-2)*sp.exp(-2*r*x/(sig**2*K))))
    print("geneCLE  ", stat_res(k-g*x, k+g*x, (x+k/g)**(4*k/g-1)*sp.exp(-2*(x+k/g))))
    print("Student  ", stat_res(-kap*x, 2*kap*a0*(x**2+1), (1+x**2)**(-(1+1/(2*a0)))))
    print("recipGam ", stat_res(kap*(th-x), sig**2*x**2, x**(-2-2*kap/sig**2)*sp.exp(-2*kap*th/(sig**2*x))))
    print("dblwell  ", stat_res(x-x**3, 2*eps, sp.exp(-(x**4/4-x**2/2)/eps)))
    print("SL radial", stat_res(mu*x-x**3+sig**2/(2*x), sig**2, x*sp.exp((mu*x**2-x**4/2)/sig**2)))

def c_ou():
    hdr("2. OU transition density solves FP (should be 0)")
    y, x0 = sp.symbols('y x0', real=True)
    t = sp.symbols('t', positive=True)
    m = th + (x0-th)*sp.exp(-kap*t)
    v = sig**2*(1-sp.exp(-2*kap*t))/(2*kap)
    p = sp.exp(-(y-m)**2/(2*v))/sp.sqrt(2*sp.pi*v)
    res = (sp.diff(p, t) + sp.diff(kap*(th-y)*p, y) - sig**2/2*sp.diff(p, y, 2))/p
    print(sp.simplify(res))
    # spectral density
    tau, w = sp.symbols('tau omega', positive=True)
    Sw = 2*sp.integrate(sig**2/(2*kap)*sp.exp(-kap*tau)*sp.cos(w*tau), (tau, 0, sp.oo))
    print("spectrum:", sp.simplify(Sw), " expected sigma^2/(kappa^2+omega^2)")

def ncx2pdf(z, d, lam):
    return mp.mpf(1)/2*mp.exp(-(z+lam)/2)*(z/lam)**(d/4-mp.mpf(1)/2)*mp.besseli(d/2-1, mp.sqrt(lam*z))

def c_besq_cir():
    hdr("3. BESQ / CIR transition densities")
    mp.mp.dps = 30
    d = mp.mpf('2.6')
    def q(t, xx, yy):
        nu = d/2-1
        return 1/(2*t)*(yy/xx)**(nu/2)*mp.exp(-(xx+yy)/(2*t))*mp.besseli(nu, mp.sqrt(xx*yy)/t)
    tt, xx, yy = mp.mpf('0.7'), mp.mpf('1.3'), mp.mpf('2.1')
    lhs = mp.diff(lambda s: q(s, xx, yy), tt)
    rhs = -d*mp.diff(lambda z: q(tt, xx, z), yy) + 2*mp.diff(lambda z: z*q(tt, xx, z), yy, 2)
    print("BESQ forward residual:", mp.nstr(lhs-rhs, 5), " lhs=", mp.nstr(lhs, 8))
    # backward in x:  d_t q = delta q_x + 2 x q_xx
    rhsb = d*mp.diff(lambda z: q(tt, z, yy), xx) + 2*xx*mp.diff(lambda z: q(tt, z, yy), xx, 2)
    print("BESQ backward residual:", mp.nstr(lhs-rhsb, 5))
    print("BESQ vs scipy ncx2/t:", float(q(tt, xx, yy)), stats.ncx2.pdf(float(yy/tt), float(d), float(xx/tt))/float(tt))
    print("BESQ normalisation:", mp.nstr(mp.quad(lambda z: q(tt, xx, z), [0, 1, 5, 40, mp.inf]), 10))
    for (ka, the, si) in [(1.0, 1.0, 1.0), (1.0, 0.2, 1.0)]:
        ka, the, si = mp.mpf(ka), mp.mpf(the), mp.mpf(si)
        dd = 4*ka*the/si**2
        def p(t, x0, yy):
            c = si**2*(1-mp.exp(-ka*t))/(4*ka)
            lam = x0*mp.exp(-ka*t)/c
            return ncx2pdf(yy/c, dd, lam)/c
        x0 = mp.mpf('0.3'); yy = mp.mpf('0.8'); tt = mp.mpf('0.7')
        lhs = mp.diff(lambda s: p(s, x0, yy), tt)
        rhs = -mp.diff(lambda z: ka*(the-z)*p(tt, x0, z), yy) + si**2/2*mp.diff(lambda z: z*p(tt, x0, z), yy, 2)
        c = si**2*(1-mp.exp(-ka*tt))/(4*ka); lam = x0*mp.exp(-ka*tt)/c
        print("CIR d=%s forward residual:" % mp.nstr(dd, 3), mp.nstr(lhs-rhs, 5), " lhs=", mp.nstr(lhs, 8),
              " scipy:", stats.ncx2.pdf(float(yy/c), float(dd), float(lam))/float(c), float(p(tt, x0, yy)))
        mean = c*(dd+lam); var = c**2*2*(dd+2*lam)
        mean2 = the*(1-mp.exp(-ka*tt))+x0*mp.exp(-ka*tt)
        var2 = x0*si**2/ka*(mp.exp(-ka*tt)-mp.exp(-2*ka*tt))+the*si**2/(2*ka)*(1-mp.exp(-ka*tt))**2
        print("   mean/var two ways:", mp.nstr(mean, 10), mp.nstr(mean2, 10), mp.nstr(var, 10), mp.nstr(var2, 10))

def c_multi_ou():
    hdr("4. multivariate OU: Lyapunov, reversibility, entropy production")
    rng = np.random.default_rng(1)
    n = 3
    A = rng.normal(size=(n, n)) - 3*np.eye(n)
    print("max Re eig(A):", np.linalg.eigvals(A).real.max())
    Sg = rng.normal(size=(n, n)); D = Sg@Sg.T
    S = linalg.solve_continuous_lyapunov(A, -D)
    print("Lyapunov residual:", np.abs(A@S+S@A.T+D).max())
    # integral representation
    ts = np.linspace(0, 30, 30001)
    vals = np.array([linalg.expm(A*s)@D@linalg.expm(A.T*s) for s in ts[::10]])
    Sint = integrate.simpson(vals, x=ts[::10], axis=0)
    print("integral repr error:", np.abs(Sint-S).max())
    print("generic A: asym(AS)=", np.abs(A@S-(A@S).T).max(), " |AD-DA^T|=", np.abs(A@D-D@A.T).max())
    H = rng.normal(size=(n, n)); H = H@H.T+np.eye(n)
    A2 = -0.5*D@H
    S2 = linalg.solve_continuous_lyapunov(A2, -D)
    print("gradient A=-(D/2)H: |S-H^-1|=", np.abs(S2-np.linalg.inv(H)).max(),
          " asym(AS)=", np.abs(A2@S2-(A2@S2).T).max(), " |AD-DA^T|=", np.abs(A2@D-D@A2.T).max())
    Q = -(A@S+D/2)
    print("Q antisym check:", np.abs(Q+Q.T).max())
    Di = np.linalg.inv(D); Si = np.linalg.inv(S)
    ep1 = -2*np.trace(Q@Di@Q@Si)
    ep2 = 2*np.trace(A.T@Di@A@S)+np.trace(A)
    V = A+0.5*D@Si
    ep3 = 2*np.trace(V.T@Di@V@S)
    print("entropy production three ways:", ep1, ep2, ep3)
    Q2 = -(A2@S2+D/2)
    print("gradient case e.p.:", -2*np.trace(Q2@Di@Q2@np.linalg.inv(S2)))
    # Langevin harmonic oscillator
    m, gam, w0, kT = 1.3, 0.7, 2.1, 0.9
    Ah = np.array([[0, 1], [-w0**2, -gam/m]]); Sh = np.array([[0.0], [np.sqrt(2*gam*kT)/m]])
    Dh = Sh@Sh.T
    Sst = linalg.solve_continuous_lyapunov(Ah, -Dh)
    print("oscillator S:", Sst.ravel(), " expected diag:", kT/(m*w0**2), kT/m)
    AS = Ah@Sst
    E = np.diag([1.0, -1.0])
    print("oscillator asym(AS)=", np.abs(AS-AS.T).max(), "  generalized |AS - E(AS)^T E|=", np.abs(AS-E@AS.T@E).max())
    G = gam/m; w1 = np.sqrt(w0**2-G**2/4)
    for tau in [0.3, 1.1, 2.7]:
        num = (linalg.expm(Ah*tau)@Sst)[0, 0]
        form = kT/(m*w0**2)*np.exp(-G*tau/2)*(np.cos(w1*tau)+G/(2*w1)*np.sin(w1*tau))
        print("  Cxx(%.1f): %.10f %.10f" % (tau, num, form))
    f = lambda w: (2*gam*kT/m**2)/((w0**2-w**2)**2+G**2*w**2)
    I = integrate.quad(f, -np.inf, np.inf, limit=400)[0]/(2*np.pi)
    print("  (1/2pi) int Sxx =", I, " expected", kT/(m*w0**2))
    # controllability rank
    print("  rank[Sigma, A Sigma] =", np.linalg.matrix_rank(np.hstack([Sh, Ah@Sh])))

def c_wf():
    hdr("5. Wright-Fisher: fixation probability, mean absorption time, eigenvalues")
    u = (1-sp.exp(-2*al*x))/(1-sp.exp(-2*al))
    print("fixation ODE residual:", sp.simplify(sp.Rational(1, 2)*x*(1-x)*sp.diff(u, x, 2)+al*x*(1-x)*sp.diff(u, x)))
    T = -2*(x*sp.log(x)+(1-x)*sp.log(1-x))
    print("mean absorption time: (1/2)x(1-x)T'' =", sp.simplify(sp.Rational(1, 2)*x*(1-x)*sp.diff(T, x, 2)))
    for n in [1, 2, 3, 4]:
        Lxn = sp.Rational(1, 2)*x*(1-x)*sp.diff(x**n, x, 2)+(t1/2*(1-x)-t2/2*x)*sp.diff(x**n, x)
        lead = sp.Poly(sp.expand(Lxn), x).coeff_monomial(x**n)
        print("  n=%d leading coeff:" % n, sp.factor(lead), "  expected", sp.factor(-sp.Rational(n, 2)*(n-1+t1+t2)))
    # scale / speed consistency: s = x^-t1 (1-x)^-t2 e^{-2 al x}
    s = x**(-t1)*(1-x)**(-t2)*sp.exp(-2*al*x)
    b = t1/2*(1-x)-t2/2*x+al*x*(1-x)
    print("s'/s + 2b/a =", sp.simplify(sp.diff(s, x)/s+2*b/(x*(1-x))))

def c_kramers():
    hdr("6. double well: exact MFPT vs Kramers asymptotics;  EM instability threshold")
    U = lambda z: z**4/4-z**2/2
    for e in [0.08, 0.05, 0.03]:
        inner = lambda yv: integrate.quad(lambda z: np.exp(-(U(z)+0.25)/e), -np.inf, yv, limit=200)[0]
        T0 = integrate.quad(lambda yv: np.exp((U(yv)+0.25)/e)*inner(yv), -1, 0, limit=200)[0]/e
        T1 = integrate.quad(lambda yv: np.exp((U(yv)+0.25)/e)*inner(yv), -1, 1, limit=200)[0]/e
        asym_top = np.pi/np.sqrt(2)*np.exp(0.25/e)
        print("eps=%.2f  T(-1->0)=%.5g  ratio to (pi/sqrt2)e^{1/4eps}: %.4f ;  T(-1->1)=%.5g ratio to sqrt2*pi*e^{1/4eps}: %.4f"
              % (e, T0, T0/asym_top, T1, T1/(2*asym_top)))
    for dt in [0.4, 0.1]:
        thr = np.sqrt(1+2/dt)
        for x0 in [0.98*thr, 1.02*thr]:
            z = x0
            for _ in range(60):
                z = z+dt*(z-z**3)
                if abs(z) > 1e50:
                    break
            print("dt=%.2f thr=%.4f x0=%.4f -> |x| after iteration: %.3g" % (dt, thr, x0, abs(z)))

def c_fpt():
    hdr("7. first passage: OU to its mean (closed form), BM with negative drift")
    ka, si, x0 = 1.3, 0.8, 1.1
    c = x0*np.sqrt(2*ka)/si
    f = lambda t: c/np.sqrt(2*np.pi)*(np.exp(2*ka*t)-1)**(-1.5)*2*ka*np.exp(2*ka*t)*np.exp(-c**2/(2*(np.exp(2*ka*t)-1)))
    print("OU FPT-to-mean density integral:", integrate.quad(f, 0, np.inf, limit=400)[0])
    tt = 0.9
    cdf_num = integrate.quad(f, 0, tt, limit=400)[0]
    print("  cdf(0.9) numeric vs 2(1-Phi(c/sqrt(s))):", cdf_num, 2*(1-stats.norm.cdf(c/np.sqrt(np.exp(2*ka*tt)-1))))
    mu_, s_, a_ = -0.6, 1.2, 0.9
    h = lambda t: a_/(s_*np.sqrt(2*np.pi*t**3))*np.exp(-(a_-mu_*t)**2/(2*s_**2*t))
    print("BM drift<0: P(tau<inf) numeric:", integrate.quad(h, 0, np.inf, limit=400)[0], " exp(2 mu a/s^2)=", np.exp(2*mu_*a_/s_**2))
    mu_ = 0.6
    h = lambda t: a_/(s_*np.sqrt(2*np.pi*t**3))*np.exp(-(a_-mu_*t)**2/(2*s_**2*t))
    m1 = integrate.quad(lambda t: t*h(t), 0, np.inf, limit=400)[0]
    m2 = integrate.quad(lambda t: t*t*h(t), 0, np.inf, limit=400)[0]
    print("BM drift>0: mean, var:", m1, m2-m1**2, " expected", a_/mu_, a_*s_**2/mu_**3)

def c_ito_algebra():
    hdr("8. Ito-formula algebra (all should be 0 or as stated)")
    X = sp.symbols('X', positive=True)
    gam_ = sp.symbols('gamma_c', positive=True)
    # logistic reciprocal
    f = 1/X
    drift = r*X*(1-X/K)*sp.diff(f, X)+sp.Rational(1, 2)*sig**2*X**2*sp.diff(f, X, 2)
    print("logistic Y=1/X drift - [(sig^2-r)Y + r/K]:", sp.simplify(drift-((sig**2-r)/X+r/K)))
    # CIR Lamperti
    f = sp.sqrt(X)
    drift = kap*(th-X)*sp.diff(f, X)+sp.Rational(1, 2)*sig**2*X*sp.diff(f, X, 2)
    print("CIR Y=sqrt X drift diff:", sp.simplify(drift-((kap*th/2-sig**2/8)/sp.sqrt(X)-kap*sp.sqrt(X)/2)))
    # CEV -> BESQ
    Z = X**(2*(1-gam_))/(sig**2*(1-gam_)**2)
    drift = sp.Rational(1, 2)*sig**2*X**(2*gam_)*sp.diff(Z, X, 2)
    d2 = sig**2*X**(2*gam_)*sp.diff(Z, X)**2
    print("CEV: drift of Z =", sp.simplify(drift), " ; diff^2 - 4Z =", sp.simplify(d2-4*Z))
    # Feller branching Laplace exponent
    t = sp.symbols('t', positive=True); lam = sp.symbols('lambda', positive=True)
    u = lam*sp.exp(r*t)/(1+lam*sig**2/(2*r)*(sp.exp(r*t)-1))
    print("Feller branching: u' - (r u - sig^2 u^2/2) =", sp.simplify(sp.diff(u, t)-(r*u-sig**2*u**2/2)))
    # Lotka-Volterra Lyapunov
    xx, yy, a_, b_, c_, d_, s1, s2 = sp.symbols('x y a b c d sigma1 sigma2', positive=True)
    V = d_*xx-c_*sp.log(xx)+b_*yy-a_*sp.log(yy)
    LV = (xx*(a_-b_*yy)*sp.diff(V, xx)+yy*(-c_+d_*xx)*sp.diff(V, yy)
          + sp.Rational(1, 2)*s1**2*xx**2*sp.diff(V, xx, 2)+sp.Rational(1, 2)*s2**2*yy**2*sp.diff(V, yy, 2))
    print("LV: L V =", sp.simplify(LV))
    # Brownian bridge covariance
    s_, t_, T_, u_ = sp.symbols('s t T u', positive=True)
    cov = (T_-s_)*(T_-t_)*sp.integrate(1/(T_-u_)**2, (u_, 0, s_), conds='none')
    print("bridge cov - s(T-t)/T:", sp.simplify(cov-s_*(T_-t_)/T_))
    # GBM moments
    p_ = sp.symbols('p', real=True)
    print("L x^p / x^p for GBM:", sp.simplify((mu*X*sp.diff(X**p_, X)+sp.Rational(1, 2)*sig**2*X**2*sp.diff(X**p_, X, 2))/X**p_))
    # logistic: L log x
    print("logistic L log x:", sp.simplify(r*X*(1-X/K)/X-sp.Rational(1, 2)*sig**2))
    # gene CLE: gamma cumulants vs Poisson
    lamP = sp.symbols('lam', positive=True)
    alpha_, beta_ = 4*lamP, 2
    print("geneCLE cumulants k1..k4 of X=Y-lam:", alpha_/beta_-lamP, alpha_/beta_**2, 2*alpha_/beta_**3, 6*alpha_/beta_**4, " (Poisson: lam,lam,lam,lam)")

def c_demog():
    hdr("9. demographic logistic: mean extinction time formula (r=1,K=2,sigma=1)")
    r_, K_, s_ = 1.0, 2.0, 1.0
    sden = lambda yv: np.exp(-(2*r_/s_**2)*(yv-yv**2/(2*K_)))
    mden = lambda z: 2/(s_**2*z*sden(z))
    def T(x0):
        inner = lambda yv: integrate.quad(mden, yv, np.inf, limit=200)[0]
        return integrate.quad(lambda yv: sden(yv)*inner(yv), 0, x0, limit=200)[0]
    for x0 in [0.5, 2.0, 4.0]:
        print("  T(%.1f) = %.5f" % (x0, T(x0)))

for f in [c_stationary, c_ou, c_besq_cir, c_multi_ou, c_wf, c_kramers, c_fpt, c_ito_algebra, c_demog]:
    run(f)
