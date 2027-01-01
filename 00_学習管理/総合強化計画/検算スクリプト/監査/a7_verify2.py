import numpy as np
# semicircle parametrisation identity, and location-only maxima for (-5,0,5)
r=np.random.default_rng(3)
for _ in range(3):
    x,c,s=r.normal(size=3); R=abs(r.normal())+.2
    m=c+R*np.tanh(s); g=R/np.cosh(s)
    A=(x-c-R)**2/2; B=(x-c+R)**2/2
    print(g/((x-m)**2+g*g), R/(A*np.exp(s)+B*np.exp(-s)))
X=np.array([-5.,0,5])
f=lambda m:-np.sum(np.log((X-m)**2+1))
print([ (m,f(m)) for m in (-4.6557,-3.1077,0,3.1077,4.6557)])
# note 105-type mixture: mean, var, limit mass
