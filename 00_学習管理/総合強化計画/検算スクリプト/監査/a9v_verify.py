from fractions import Fraction as F
import sympy as sp

# --- A9-1: table of reidai:07-2 (a,b,c,d)
T = [(30, 70, 10, 70), (60, 60, 20, 40), (90, 30, 20, 10)]
a, b, c, d = [sum(t[i] for t in T) for i in range(4)]
print("A9-1 sums a,b,c,d", a, b, c, d, "exposed", a+b, "unexposed", c+d, "total", a+b+c+d)
print("  OR correct", float(F(a*d, b*c)), " OR from printed formula", float(F(180*130, 160*50)))
print("  stratum OR", [float(F(p*s, q*r)) for p, q, r, s in T])
num = sum(F(p*s, p+q+r+s) for p, q, r, s in T)
den = sum(F(q*r, p+q+r+s) for p, q, r, s in T)
print("  MH", float(num), float(den), float(num/den))
print("  N_k", [sum(t) for t in T])

# --- A9-2: RD constant => OR constant?
p, q, dl = sp.symbols("p q delta", real=True)
OR = lambda x: (x+dl)*(1-x)/(x*(1-x-dl))
print("A9-2 OR-1 =", sp.factor(OR(p)-1))
print("  OR(p)-OR(q) numerator:", sp.factor(sp.numer(sp.together(OR(p)-OR(q)))))
for d0, base in [(F(3, 10), (F(1, 2), F(1, 5))), (F(1, 10), (F(6, 10), F(3, 10))),
                 (F(1, 10), (F(1, 10), F(3, 10)))]:
    for x in base:
        y = x+d0
        print("  RD", float(d0), "p0", float(x), "RR", round(float(y/x), 4),
              "OR", round(float(y*(1-x)/(x*(1-y))), 4))
# converse: RR constant r != 1 -> RD=(r-1)p0 always differs
# --- A9-3: exact counterexample; joint law of (X, Y0, Y1)
law = {(1, F(0), F(1)): F(1, 4), (1, F(1), F(2)): F(1, 4), (0, F(1, 2), F(3, 2)): F(1, 2)}
assert sum(law.values()) == 1
E = lambda f, cond=lambda k: True: (sum(f(k)*w for k, w in law.items() if cond(k))
                                   / sum(w for k, w in law.items() if cond(k)))
Y = lambda k: k[2] if k[0] else k[1]
print("A9-3 ex1 diff", E(Y, lambda k: k[0] == 1)-E(Y, lambda k: k[0] == 0),
      "ATE", E(lambda k: k[2]-k[1]),
      "P(Y0=1/2|X=1)", E(lambda k: int(k[1] == F(1, 2)), lambda k: k[0] == 1),
      "P(Y0=1/2|X=0)", E(lambda k: int(k[1] == F(1, 2)), lambda k: k[0] == 0))
# ex2: even mean exchangeability fails, biases cancel. bias = {E1[Y1]-E[Y1]} - {E0[Y0]-E[Y0]}
law = {(1, F(1), F(2)): F(1, 2), (0, F(2), F(1)): F(1, 2)}
print("A9-3 ex2 diff", E(Y, lambda k: k[0] == 1)-E(Y, lambda k: k[0] == 0),
      "ATE", E(lambda k: k[2]-k[1]),
      "E[Y1|X=1],E[Y1|X=0]", E(lambda k: k[2], lambda k: k[0] == 1), E(lambda k: k[2], lambda k: k[0] == 0),
      "E[Y0|X=1],E[Y0|X=0]", E(lambda k: k[1], lambda k: k[0] == 1), E(lambda k: k[1], lambda k: k[0] == 0))
