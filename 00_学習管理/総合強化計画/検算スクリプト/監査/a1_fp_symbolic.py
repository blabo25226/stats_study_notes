# A1 audit: Fokker-Planck note -- symbolic checks
import sympy as sp

x, t = sp.symbols('x t', real=True)
tt = sp.symbols('t', positive=True)
a, b = sp.symbols('a b', positive=True)
k, g = sp.symbols('k gamma', positive=True)
d, kp, km = sp.symbols('d k_plus k_minus', positive=True)

print('=== 1. probability current sign ===')
A = sp.Function('A')(x, t)
B2 = sp.Function('B2')(x, t)
p = sp.Function('p')(x, t)
J_drift = A * p
J_diff = -sp.Rational(1, 2) * sp.diff(B2 * p, x)
rhs_note = -sp.diff(A * p, x) + sp.Rational(1, 2) * sp.diff(B2 * p, x, 2)
print('  -dJ/dx - RHS(note) =', sp.simplify(-sp.diff(J_drift + J_diff, x) - rhs_note))

print('=== 2. constant a,b: N(at, b^2 t) solves FP ===')
pg = sp.exp(-(x - a * tt) ** 2 / (2 * b ** 2 * tt)) / sp.sqrt(2 * sp.pi * b ** 2 * tt)
res = sp.diff(pg, tt) + a * sp.diff(pg, x) - b ** 2 / 2 * sp.diff(pg, x, 2)
print('  residual =', sp.simplify(res))
# wrong alternatives
for name, var in [('variance b^2 t/2', b ** 2 * tt / 2), ('variance 2 b^2 t', 2 * b ** 2 * tt)]:
    q = sp.exp(-(x - a * tt) ** 2 / (2 * var)) / sp.sqrt(2 * sp.pi * var)
    r = sp.simplify((sp.diff(q, tt) + a * sp.diff(q, x) - b ** 2 / 2 * sp.diff(q, x, 2)) / q)
    print('  alt', name, 'residual/q =', r, '(nonzero => not a solution)')

print('=== 3. Example 1: birth-death Kramers-Moyal coefficients ===')
# reactions: +1 at rate k, -1 at rate gamma*x
jumps = [(1, k), (-1, g * x)]
a1 = sum(nu * w for nu, w in jumps)
b21 = sum(nu ** 2 * w for nu, w in jumps)
print('  a(x) =', sp.expand(a1), '   b^2(x) =', sp.expand(b21))

print('=== 4. Example 1: moment ODEs of the FP equation ===')
m = sp.Function('m')(t)
v = sp.Function('v')(t)
# dm/dt = E[a] = k - gamma m ; dv/dt = 2 Cov(X,a(X)) + E[b^2] = -2 gamma v + k + gamma m
sol = sp.solve([k - g * m, -2 * g * v + k + g * m], [m, v], dict=True)
print('  stationary mean, variance =', sol)

print('=== 5. Example 1: stationary density of FP (zero-flux) ===')
xx = sp.symbols('x', real=True)
aa = k - g * xx
bb = k + g * xx
phi = sp.integrate(2 * aa / bb, xx)
ps = sp.exp(phi) / bb
print('  p_s(x) propto', sp.simplify(ps))
# zero flux check: a p - 1/2 d/dx (b^2 p) = 0
print('  flux =', sp.simplify(aa * ps - sp.Rational(1, 2) * sp.diff(bb * ps, xx)))
# gamma in y = x + k/gamma: shape 4k/gamma, rate 2
y = sp.symbols('y', positive=True)
shape = 4 * k / g
dens = y ** (shape - 1) * sp.exp(-2 * y)
ratio = sp.simplify(ps.subs(xx, y - k / g) / dens)
print('  p_s(y-k/gamma) / [y^(4k/gamma-1) e^{-2y}] =', ratio, '(constant in y?)', sp.simplify(sp.diff(ratio, y)) == 0)
print('  gamma mean of x =', sp.simplify(shape / 2 - k / g), ' variance =', sp.simplify(shape / 4))

print('=== 6. Example 2: kinesin random walk (difference of Poisson processes) ===')
# X_t = d (N+ - N-), N+ ~ Poisson(k+ t), N- ~ Poisson(k- t)
mean = d * (kp - km) * tt
var = d ** 2 * (kp + km) * tt
print('  mean =', mean, ' var =', var)
print('  a = mean/t =', sp.simplify(mean / tt), '  b^2 = var/t =', sp.simplify(var / tt))
aS, b2S = sp.symbols('a_hat b2_hat')
print('  inversion:', sp.solve([d * (kp - km) - aS, d ** 2 * (kp + km) - b2S], [kp, km], dict=True))

print('=== 7. literal reading of "a = expected increment over dt" ===')
dt = sp.symbols('Delta_t', positive=True)
print('  E[dX | X=x] = a*dt  (dimension of x), a itself = lim E[dX|X=x]/dt; ratio E[dX]/a =', dt)
