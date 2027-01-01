# -*- coding: utf-8 -*-
"""A8 audit numeric checks (07_計算機統計学, 06_数学)."""
import math
import numpy as np
from scipy import stats, special, integrate

print("=== EM ABO ===")
nA, nB, nAB, nO = 40, 12, 4, 44
n = 100
p = q = r = 1 / 3
for it in range(2000):
    nAA = nA * p / (p + 2 * r)
    nAO = nA - nAA
    nBB = nB * q / (q + 2 * r)
    nBO = nB - nBB
    NA = 2 * nAA + nAO + nAB
    NB = 2 * nBB + nBO + nAB
    NO = nAO + nBO + 2 * nO
    p, q, r = NA / (2 * n), NB / (2 * n), NO / (2 * n)
    if it == 0:
        print("iter1", p, q, r)
print("limit", p, q, r)
# direct maximization
from scipy.optimize import minimize
def nll(v):
    p, q = v
    r = 1 - p - q
    if p <= 0 or q <= 0 or r <= 0:
        return 1e9
    return -(nA * math.log(p * p + 2 * p * r) + nB * math.log(q * q + 2 * q * r)
             + nAB * math.log(2 * p * q) + nO * math.log(r * r))
res = minimize(nll, [0.3, 0.1], method="Nelder-Mead", options={"xatol": 1e-10, "fatol": 1e-12})
print("direct", res.x, 1 - sum(res.x))

print("=== EM zero-truncated binomial n=4 ybar=2 ===")
th = 0.5
for i in range(200):
    th = 0.5 * (1 - (1 - th) ** 4)
    if i < 2:
        print(i + 1, th)
print("limit", th)

print("=== Chernoff table ===")
for nn in (12, 24, 48):
    print(nn, (16 / 27) ** (nn / 4), 4 / nn, stats.binom.cdf(nn // 4, nn, 0.5))

print("=== IS example ===")
theta = stats.norm.cdf(2) - stats.norm.cdf(1)
e2 = integrate.quad(lambda u: stats.norm.pdf(u) ** 2, 1, 2)[0]
print("theta", theta, "E[phi^2]", e2, "var", e2 - theta ** 2, "ratio", theta * (1 - theta) / (e2 - theta ** 2))

print("=== MC example theta3 on [0,2] ===")
theta = stats.norm.cdf(2) - 0.5
e2 = integrate.quad(lambda u: (2 * stats.norm.pdf(u)) ** 2 * 0.5, 0, 2)[0]
print(theta, e2, e2 - theta ** 2)

print("=== variance reduction example theta3 on [0,0.5] ===")
theta = stats.norm.cdf(0.5) - 0.5
e2 = integrate.quad(lambda u: (0.5 * stats.norm.pdf(u)) ** 2 * 2, 0, 0.5)[0]
print(theta, e2 - theta ** 2)
# phi(U) on [0,1]
theta = stats.norm.cdf(1) - 0.5
e2 = integrate.quad(lambda u: stats.norm.pdf(u) ** 2, 0, 1)[0]
print("phi(U) var on [0,1]", e2 - theta ** 2, "theta(1-theta)", theta * (1 - theta))

print("=== antithetic ===")
e = math.e
print((e * e - 1) / 2 - (e - 1) ** 2, e - (e - 1) ** 2)

print("=== Stirling E[S]/sigma n=11 ===")
nn = 11
print(math.sqrt(2 / (nn - 1)) * special.gamma(nn / 2) / special.gamma((nn - 1) / 2), 1 - 1 / (4 * (nn - 1)), 1 - 1 / (4 * nn))

print("=== chi2_5 E[sqrt Y]/sqrt5 ===")
print(math.sqrt(2) * special.gamma(3) / special.gamma(2.5) / math.sqrt(5))

print("=== MH example 3 avg accept ===")
# E[min(1, exp(-(Y-X)/2))], X~Exp(1), Y~Exp(rate 1/2)
f = lambda y, x: math.exp(-x) * 0.5 * math.exp(-y / 2) * min(1.0, math.exp(-(y - x) / 2))
val = integrate.dblquad(f, 0, 60, lambda x: 0, lambda x: 120)[0]
print(val)

print("=== Markov chain example ===")
print(0.64 ** 3, 0.4096 ** 3, [0.4096 ** t for t in (4, 5, 6)], 5 * 0.64 ** 6)

print("=== Rubin df example ===")
m = 3; W = 4; B = 4
print(W + (1 + 1 / m) * B, (m - 1) * (1 + W / ((1 + 1 / m) * B)) ** 2)

print("=== Bisection / Newton ex ===")
print(0.75 ** 8, 0.875 ** 8, 0.8125 ** 8, 1 - 0.25 ** 0.125)
print(0.15 - (0.85 ** 8 - 0.25) / (-8 * 0.85 ** 7))

print("=== digamma checks ===")
print(special.digamma(0.5), -np.euler_gamma - 2 * math.log(2))
print(special.digamma(3) + math.log(2), 1.5 - np.euler_gamma + math.log(2))
print(special.digamma(2) - special.digamma(5), -13 / 12, special.digamma(3) - special.digamma(5), -7 / 12)

print("=== Poisson Chernoff / Markov ex ===")
print(4 * math.exp(-3), stats.poisson.cdf(1, 4))

print("=== chebyshev n ===")
for nn in (106, 107):
    print(nn, (2 * nn + 1) / (nn * (nn + 1)))

print("=== independent MH TV bound check, example 3 ===")
# Discretize? skip. Just report M = sup pi/g = 2.
