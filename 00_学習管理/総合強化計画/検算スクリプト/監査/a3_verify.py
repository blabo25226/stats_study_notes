# Independent verification of A3 candidates (does not reuse a3_check.py)
from fractions import Fraction as F
from itertools import combinations
import math
import numpy as np
from scipy.optimize import linprog
from scipy.stats import norm

print("== A3-1")
f0 = [F(1, 4)] * 4
f1 = [F(4, 10), F(4, 10), F(1, 10), F(1, 10)]
al = F(1, 4)
L = [b / a for a, b in zip(f0, f1)]
sizes = sorted({sum((a for a, l in zip(f0, L) if l > k), F(0)) for k in [F(0)] + L})
print("possible P0(L>k):", sizes)
best = max((sum((f1[i] for i in S), F(0)), S) for r in range(5) for S in combinations(range(4), r)
           if sum((f0[i] for i in S), F(0)) <= al)
print("best nonrandomized:", best)
r = linprog([-float(x) for x in f1], A_ub=[[float(x) for x in f0]], b_ub=[float(al)], bounds=[(0, 1)] * 4)
print("LP max power:", -r.fun)
# power-1 case: f1 vanishes on point 3, alpha larger than P0(f1>0)
g0 = [F(1, 4), F(1, 4), F(1, 2)]
g1 = [F(3, 4), F(1, 4), F(0)]
print("power-1 case: P0(f1>0)=", g0[0] + g0[1], " alpha=0.6 -> {1,2} has power 1, 0.6 not of the form P0(L>k)")
# accumulation: distinct ratios, one point per ratio, infinite support.
# x=0: L=2 ; x=n>=1: L_n = 2 - e_n increasing to 2 ; x=-1: L=l small so that E0[L]=1
# P0(0)=1/8, P0(n)=2^{-n}/4 (sum 1/4), P0(-1)=5/8, L_n = 2-1/(n+1)
s = 2 / 8 + sum(2.0 ** -n / 4 * (2 - 1 / (n + 1)) for n in range(1, 200))
print("accumulation example: E0[L] without x=-1:", s, " L(-1)=", (1 - s) / (5 / 8))
# B={0,1,2,...}= {L>L(-1)}; alpha=P0(L>=2)=1/8 with region {0}; P0(L>k) for k<2 exceeds 1/8 strictly, k>=2 gives 0
vals = [1 / 8 + sum(2.0 ** -n / 4 for n in range(m, 200)) for m in range(1, 12)]
print("P0(L>k), k slightly below L_m:", vals[:3], "...", vals[-1], "> 1/8 always")

print("== A3-2")
n, th0, th1, a = 5, 1.0, 1.5, 0.05
t0 = th0 * (1 - a) ** (1 / n)
r = (th0 / th1) ** n
power = 1 - (t0 / th1) ** n
print("t0", t0, "power {T>t0}", power, "NP upper bound", (1 - r) + a * r)
print("P0(LR>k): k<r ->1, k>=r ->0, r=", r)

print("== A3-3")
d = 2.0
print("two-sided LRT", 1 - norm.cdf(1.959964 - d) + norm.cdf(-1.959964 - d), " one-sided", 1 - norm.cdf(1.644854 - d))

print("== A3-4")
def G(b, c):
    m = (b + c) / 2
    return 2 * (b * math.log(b / m) + c * math.log(c / m))
print("LRT note", G(16, 4), " multinomial note", G(20, 10))
def ll(c, p):
    return sum(ci * math.log(pi) for ci, pi in zip(c, p))
c = [30, 16, 4, 50]
full = ll(c, [.30, .16, .04, .50]); null = ll(c, [.30, .10, .10, .50])
print("log(sup0/sup)=", null - full, " -2log=", -2 * (null - full))

print("== A3-5 uniform, H0:theta<=1, theta=1.5, n=5: P(Lambda=0)=", 1 - (1 / 1.5) ** 5)
print("== A3-6", math.log(1.25) + math.log(0.8), F(5, 4) * F(4, 5))

print("== extra V-1: LR threshold k at boundary x=4 for Bin(5,p1) vs 1/2")
for p1 in (0.6, 2 / 3, 0.75, 0.9):
    print(p1, (2 * (1 - p1)) ** 5 * (p1 / (1 - p1)) ** 4)
# normal mean, one-sided: k = exp(sqrt n d z_a - n d^2/2) (sigma=1)
for dd in (0.5, 1, 2):
    print("normal, delta=", dd, "k=", math.exp(dd * 1.644854 - dd ** 2 / 2))
print("== extra V-2: reading z_{1-a} as upper (1-a) point: P0(Z>z)=", 1 - norm.cdf(norm.isf(1 - 0.05)))
