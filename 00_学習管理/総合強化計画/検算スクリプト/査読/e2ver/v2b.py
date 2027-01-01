import numpy as np, time
from numba import njit, prange, set_num_threads
set_num_threads(4)

@njit(parallel=True)
def mfpt(gam, kT, dt, n, seed):
    out = np.zeros(n)
    c1 = np.exp(-gam*dt); c2 = np.sqrt((1-c1*c1)*kT)
    for i in prange(n):
        np.random.seed(seed+i)
        x = -1.0; v = np.sqrt(kT)*np.random.randn(); t = 0.0
        while x < 1.0:
            v += 0.5*dt*(x-x**3)
            x += 0.5*dt*v
            v = c1*v+c2*np.random.randn()
            x += 0.5*dt*v
            v += 0.5*dt*(x-x**3)
            t += dt
        out[i] = t
    return out

mfpt(1.0, 0.5, 0.05, 8, 1)
for gam, n, dt in ((0.02,6000,0.05),(0.02,6000,0.02),(0.005,3000,0.05)):
    t0 = time.time()
    r = mfpt(gam, 0.05, dt, n, 777000)
    print("dt",dt,"gamma=%g mean=%.0f +- %.0f  (%.0fs)" % (gam, r.mean(), r.std()/np.sqrt(n), time.time()-t0), flush=True)
