"""E2査読C: 出生死滅過程（SIS・双安定）の厳密MFPTとFP近似、バースト"""
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import logsumexp

def chain_down(lam, mu, n0, target, nmax):
    """n0 から target(<n0) への平均初到達時刻の対数。lam,mu: n の配列関数（速度）"""
    n = np.arange(target+1, nmax+1); ll = np.log(lam(n)); lm = np.log(mu(n))
    lp = np.concatenate([[0], np.cumsum(ll[:-1]-lm[1:])])       # log pi 相対
    tail = np.logaddexp.accumulate(lp[::-1])[::-1]
    k = n <= n0
    return logsumexp((tail-lp-lm)[k])

def chain_up(lam, mu, n0, target):
    n = np.arange(0, target); ll = np.log(lam(n)); lm = np.log(np.where(n > 0, mu(n), 1))
    lp = np.concatenate([[0], np.cumsum(ll[:-1]-lm[1:])]); head = np.logaddexp.accumulate(lp)
    return logsumexp((head-lp-ll)[n >= n0])

def fp_mfpt(lam, mu, N, x0, xt, xr, n=400000):
    """FP: drift lam-mu, a=(lam+mu)/N。x0→xt, 反射端 xr。中点則"""
    lo, hi = min(xt, xr), max(xt, xr); h = (hi-lo)/n; x = lo+(np.arange(n)+.5)*h
    f = 2*(lam(x)-mu(x))/(lam(x)+mu(x)); ps = N*(np.cumsum(f)*h-f*h/2)   # log e^{2∫b/a}
    a = (lam(x)+mu(x))/N; sp = np.log(2/a)+ps
    if xt < x0:
        tail = np.logaddexp.accumulate(sp[::-1])[::-1]; k = x < x0
    else:
        tail = np.logaddexp.accumulate(sp); k = x > x0
    return logsumexp((tail-ps)[k])+2*np.log(h)

print('--- SIS 表');
Se = lambda R: np.log(R)-1+1/R
Sc = lambda R: 2*(1-1/R)-4/R*np.log((R+1)/2)
for R in (1.5, 2, 5):
    d = Se(R)-Sc(R); print(R, f'{Se(R):.5f} {Sc(R):.5f} {d:.5f} N100 {np.exp(100*d):.4g} N400 {np.exp(400*d):.4g}')
print('--- SIS 直接比較: R0,N, FPとの比 exact/FP, const, exact/漸近式')
for R, N in ((2, 100), (2, 400), (2, 1600), (5, 100), (5, 400)):
    lam = lambda n: R*n*(1-n/N)+1e-300; mu = lambda n: 1.0*n
    xs = 1-1/R; n0 = int(round(N*xs))
    lt = chain_down(lam, mu, n0, 0, N-1 if R*(1-1/1) == 0 else N)
    lf = fp_mfpt(lambda x: R*x*(1-x), lambda x: x, N, n0/N, 0.0, 1.0)
    d = Se(R)-Sc(R); asy = np.log(R/(R-1)**2*np.sqrt(2*np.pi/N))+N*Se(R)
    print(R, N, f'{np.exp(lt-lf):.5g}  const {np.exp(lt-lf-N*d):.4f}  exact/asym {np.exp(lt-asy):.5f}')
print('--- 双安定')
lam = lambda x: 0.1+2*x**2/(1+x**2); mu = lambda x: x*1.0
rt = [brentq(lambda x: lam(x)-x, *b) for b in ((0.01, .3), (.3, 1), (1, 2))]; print('不動点', rt)
xL, xU, xH = rt
for n, a, b in (('L->U', xL, xU), ('H->U', xH, xU)):
    ve = quad(lambda y: np.log(mu(y)/lam(y)), a, b, epsabs=1e-13)[0]; vc = quad(lambda y: 2*(mu(y)-lam(y))/(mu(y)+lam(y)), a, b, epsabs=1e-13)[0]
    print(n, f'{ve:.6f} {vc:.6f} diff {ve-vc:.3e} rel {(ve-vc)/ve:.2e} e^(800d)={np.exp(800*(ve-vc)):.4f}')
N = 800; L = lambda n: N*lam(n/N); Mm = lambda n: N*mu(n/N)
nL, nU, nH = [int(round(N*r)) for r in rt]
up = chain_up(L, Mm, nL, nH); upf = fp_mfpt(lam, mu, N, nL/N, nH/N, 0.0)
dn = chain_down(L, Mm, nH, nL, 6*N); dnf = fp_mfpt(lam, mu, N, nH/N, nL/N, 6.0)
print('N=800 L->H exact', np.exp(up), 'ratio', np.exp(up-upf), ' H->L', np.exp(dn), 'ratio', np.exp(dn-dnf))
print('--- バースト: 高発現側/低発現側の V_exact, V_CLE （alpha=1,gamma=1）')
for B in (0.1, 1, 5, 20):
    xm = B; pe = lambda x: np.log(x*(1+B)/(B*(1+x))); pc = lambda x: 2*(x-B)/(x+B+2*B*B)
    out = []
    for xf in (0.2*B, 1.2*B, 3*B, 10*B):
        out.append((round(xf, 3), round(quad(pe, xm, xf)[0], 5), round(quad(pc, xm, xf)[0], 5)))
    print('B', B, out)
# 負の二項分布との直接比較
from scipy.stats import nbinom
N = 2000; B = 5.0
f = lambda x: -nbinom.logpmf(int(x*N), N*1.0, 1/(1+B))/N
print('NB: ', f(15)-f(5), quad(lambda x: np.log(x*(1+B)/(B*(1+x))), 5, 15)[0])
