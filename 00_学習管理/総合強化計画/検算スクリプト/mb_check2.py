import numpy as np
from scipy import integrate, optimize

print("=== 1. symmetric toggle: number of steady states ===")
def n_steady(alpha, n):
    u = np.linspace(1e-6, alpha + 1, 2000001)
    v = alpha / (1 + u**n)
    F = alpha / (1 + v**n) - u
    return int(np.sum(np.sign(F[1:]) != np.sign(F[:-1])))
for n, al in [(1, 5.0), (1, 50.0), (2, 1.9), (2, 2.1), (2, 5.0), (3, 1.8), (3, 2.0)]:
    print("n =", n, "alpha =", al, "#steady states =", n_steady(al, n))
# threshold: u*^n = 1/(n-1), alpha_c = u*(1+u*^n)
for n in [2, 3, 4]:
    us = (1 / (n - 1)) ** (1 / n)
    print("n =", n, " alpha_c =", us * (1 + us**n))

print("=== 2. protein-only repressilator (3 genes): Hopf at |g'| = 2 ===")
def maxre(alpha, n):
    us = optimize.brentq(lambda u: u * (1 + u**n) - alpha, 1e-9, alpha + 1)
    gp = -n * us**n / (1 + us**n)
    J = -np.eye(3) + gp * np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], dtype=float)
    return np.linalg.eigvals(J).real.max(), gp
for n in [2, 3, 4]:
    for al in [1.0, 10.0, 1e3, 1e6]:
        mr, gp = maxre(al, n)
        print("n =", n, "alpha =", al, " max Re =", round(mr, 5), " g' =", round(gp, 5))
# n=3: |g'|=2 <=> u^3 = 2 -> alpha_c = 2^(1/3)*3
print("n=3 predicted alpha_c =", 2 ** (1 / 3) * 3, " maxRe there:", maxre(2 ** (1 / 3) * 3, 3))

print("=== 3. Turing conditions (Schnakenberg a=0.1, b=0.9) ===")
fu, fv, gu, gv = 0.8, 1.0, -1.8, -1.0
J = np.array([[fu, fv], [gu, gv]])
print("trace, det:", np.trace(J), np.linalg.det(J))
s = (2 + np.sqrt(4 + 4 * 0.8 * 1)) / (2 * 0.8)
dc = s**2
print("critical d = Dv/Du:", dc)
for d in [dc * 0.98, dc * 1.02]:
    k2 = np.linspace(0, 3, 30001)
    growth = [np.linalg.eigvals(J - kk * np.diag([1.0, d])).real.max() for kk in k2]
    i = int(np.argmax(growth[1:])) + 1
    print("d =", round(d, 4), " max growth over k>0:", max(growth[1:]), " at k^2 =", k2[i], " formula k_c^2 =", (d * fu + gv) / (2 * d))

print("=== 4. SIR final size ===")
R0 = 2.5; gam = 1.0; i0 = 1e-6
sol = integrate.solve_ivp(lambda t, y: [-R0 * gam * y[0] * y[1], R0 * gam * y[0] * y[1] - gam * y[1]], [0, 400], [1 - i0, i0], rtol=1e-11, atol=1e-14)
sinf = sol.y[0, -1]
z = optimize.brentq(lambda z: z - (1 - np.exp(-R0 * z)), 1e-6, 1)
print("numerical 1-s_inf =", 1 - sinf, " root of z=1-exp(-R0 z):", z)

print("=== 5. bistable front exact solution: D U'' + c U' + r U(1-U)(U-a) = 0 ===")
Dd, r, a = 0.7, 1.9, 0.3
kap = np.sqrt(r / (2 * Dd)); c = np.sqrt(r * Dd / 2) * (1 - 2 * a)
zz = np.linspace(-5, 5, 11)
U = 1 / (1 + np.exp(kap * zz))
Up = -kap * U * (1 - U)
Upp = kap**2 * U * (1 - U) * (1 - 2 * U)
print("max residual:", np.abs(Dd * Upp + c * Up + r * U * (1 - U) * (U - a)).max())

print("=== 6. Hutchinson: lambda = -r exp(-lambda tau), root crossing at r tau = pi/2 ===")
for rt in [1.5, np.pi / 2, 1.65]:
    f = lambda v: [v[0] + rt * np.exp(-v[0]) * np.cos(v[1]), v[1] - rt * np.exp(-v[0]) * np.sin(v[1])]
    solv = optimize.fsolve(f, [0.0, 1.5])
    print("r*tau =", round(rt, 4), " leading root (lambda*tau) =", solv)

print("=== 7. von Bertalanffy closed form ===")
aa, bb, V0 = 1.3, 0.4, 0.05
sol = integrate.solve_ivp(lambda t, V: aa * V ** (2 / 3) - bb * V, [0, 20], [V0], rtol=1e-11, atol=1e-13, dense_output=True)
t = 7.0
print("numeric:", sol.sol(t)[0], " closed form:", (aa / bb + (V0 ** (1 / 3) - aa / bb) * np.exp(-bb * t / 3)) ** 3)

print("=== 8. Fisher-KPP: front speed from compact initial data (explicit FD) ===")
Df, rf = 1.0, 1.0
L, nx = 400.0, 8001
x = np.linspace(0, L, nx); dx = x[1] - x[0]; dt = 0.2 * dx * dx / Df
u = (x < 5).astype(float)
def front(u):
    i = np.argmax(u < 0.5)
    return x[i - 1] + (u[i - 1] - 0.5) / (u[i - 1] - u[i]) * dx
tcur = 0.0; rec = {}
for T in [40.0, 80.0, 120.0, 160.0]:
    while tcur < T - 1e-12:
        lap = np.empty_like(u)
        lap[1:-1] = (u[2:] - 2 * u[1:-1] + u[:-2]) / dx**2
        lap[0] = 2 * (u[1] - u[0]) / dx**2; lap[-1] = 2 * (u[-2] - u[-1]) / dx**2
        u = u + dt * (Df * lap + rf * u * (1 - u)); tcur += dt
    rec[T] = front(u)
Ts = sorted(rec)
for t1, t2 in zip(Ts[:-1], Ts[1:]):
    tm = 0.5 * (t1 + t2)
    print("t in [%g,%g]: speed = %.4f ; Bramson 2 - 3/(2 t_mid) = %.4f" % (t1, t2, (rec[t2] - rec[t1]) / (t2 - t1), 2 - 1.5 / tm))
