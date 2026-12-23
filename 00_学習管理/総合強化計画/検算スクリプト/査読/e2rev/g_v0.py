"""E2査読G: 位置依存摩擦の m=0.02 の平均変位が初速の取り方（V0=0 / Maxwell）で変わるか"""
import numpy as np
rng = np.random.default_rng(3); n = 200000; m = .02; ns = 100; dt = .2/ns
for nm, s0 in (('V0=0', 0.), ('Maxwell', 1.)):
    x = np.zeros(n); v = s0*rng.standard_normal(n)/np.sqrt(m)
    for k in range(ns):
        x += .5*dt*v; c = np.exp(-(1+.5*np.tanh(x))*dt/m); v = c*v+np.sqrt((1-c*c)/m)*rng.standard_normal(n); x += .5*dt*v
    print(nm, x.mean(), '±', x.std()/np.sqrt(n))
