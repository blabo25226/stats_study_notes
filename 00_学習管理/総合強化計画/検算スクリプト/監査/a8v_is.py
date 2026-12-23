# A8-6: int f^2/g for f=N(0,1), g=N(0,s2), exponent combined to avoid 0/0
import numpy as np
from scipy import integrate
for s2 in (.9, .75, .55, .51):
    c = np.sqrt(2*np.pi*s2)/(2*np.pi); a = 1 - 1/(2*s2)
    v = integrate.quad(lambda y: c*np.exp(-a*y*y), -np.inf, np.inf)[0]
    print(s2, v, s2/np.sqrt(2*s2-1))
for s2 in (.5, .4):
    c = np.sqrt(2*np.pi*s2)/(2*np.pi); a = 1 - 1/(2*s2)
    print(s2, "truncated at 5,10,15:", [integrate.quad(lambda y: c*np.exp(-a*y*y), -L, L)[0] for L in (5, 10, 15)])
