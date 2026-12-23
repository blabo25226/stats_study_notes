import numpy as np, math
from scipy import stats as st, integrate as I, special as sp
p=print
p("Po100 P(X>=116)",st.poisson.sf(115,100),"Q1.55",st.norm.sf(1.55))
p("Q1.82",st.norm.sf(1.82),"z",13/51**.5)
p("E[S]",3*math.sqrt(.2)*sp.gamma(5.5)/sp.gamma(5))
p("CI chi2",36/st.chi2.isf(.025,9),36/st.chi2.isf(.975,9),st.chi2.isf([.025,.975,.05],9))
p("F",st.f.isf(.05,1,3),st.f.isf(.05,3,3),st.t.isf(.025,3)**2)
p("delta Z",-math.log(2)/math.sqrt(1/32+1/48),"unif CI",9.5*math.exp(math.log(20)/20))
p("coverage orderstat",1-(1-math.log(20)/100)**100)
p("bin",16*.625**10,st.binom.cdf(2,10,.5))
p("range P(R<=.5)",st.beta.cdf(.5,3,2))
p("Lomax",I.quad(lambda x:64/(4+x)**3,0,np.inf)[0],I.quad(lambda x:2*x*64/(4+x)**3,0,np.inf)[0])
# mean var of order stat Beta
p("beta(2,3)",st.beta.stats(2,3))
rng=np.random.default_rng(0)
# observed vs expected information under random censoring: exp(lam) , censor exp(mu)
n=50;lam=1.;mu=.7;R=200000
T=rng.exponential(1/lam,(R//10,n));C=rng.exponential(1/mu,(R//10,n))
d=(T<=C).sum(1);tt=np.minimum(T,C).sum(1)
score=d/lam-tt
p("Var(score)",score.var(),"E[d]/lam^2",n*lam/(lam+mu)/lam**2,"d range",d.min(),d.max())
# F(theta+u)=exp(1-1/u), 0<u<1 : f(0+)=0 but min -> Gumbel(min)
# n F(b(1 + ... )): u=1/(1+log n - y... ) ; b=1/(1+log n), a=b^2 => nF(b+a y)->e^y
for n in (1e3,1e6,1e12,1e50,1e200):
    L=1+math.log(n);b=1/L;a=b*b
    vals=[math.exp(math.log(n)+1-1/(b+a*y)) for y in (-2,-1,0,1,2)]
    p("n",n,"nF(b+ay)",np.round(vals,4),"e^y",np.round(np.exp([-2,-1,0,1,2]),4))
# any power rate n^{1/alpha}: check n F(t n^{-1/alpha}) ->0
for al in (2,5):
    p("alpha",al,[math.exp(math.log(n)+1-n**(1/al)/1.) for n in (1e3,1e6,1e12)])
# geometric max: exceedance ratio does not tend to 1 => no limit (p=1/2): P(M_n<=log2 n + k) oscillates
for n in (2**20,int(2**20.5),2**21):
    b=math.log2(n); p("geom",n,[ (1-.5**(math.floor(b+x)))**n for x in (0,1,2)])
# lognormal tail vs exponential
for x in (10,100,1000,1e4):
    p("lognormal -log sf / x",x,-st.norm.logsf(math.log(x))/x, " -logsf/log x",-st.norm.logsf(math.log(x))/math.log(x))
# MVT: g=x+x^2 sin(1/x), g'(xi) does not converge
for k in (10,1000,100000):
    p("g'(1/(k pi))",1-math.cos(k*math.pi),1-math.cos((k+1)*math.pi))
# quantile under non-left-continuous increasing g
u=rng.random(10**6);y=np.where(u<.5,u,u+1)
p("P(g(X)<=0.5)",(y<=.5).mean())
