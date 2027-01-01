"""Independent checks of spatial forms, finite examples, and modal integrals."""
import numpy as np
from scipy.integrate import quad, solve_ivp


def main():
    # Direct spatial quadrature, independent of the diagonal modal formulas.
    for k in range(1, 6):
        for j in range(1, 6):
            mass = quad(lambda x: 2 / np.pi * np.sin(k*x) * np.sin(j*x), 0, np.pi)[0]
            stiffness = quad(
                lambda x: 2 / np.pi * k*j*np.cos(k*x)*np.cos(j*x), 0, np.pi
            )[0]
            assert np.isclose(mass, float(k == j), atol=1e-12)
            assert np.isclose(stiffness, k**2 * float(k == j), atol=1e-12)
    rv = quad(lambda x: (np.pi * np.cos(np.pi*x))**2, 0, 1)[0]
    ji = quad(lambda x: np.sin(np.pi*x)**2, 0, 1)[0]
    assert np.isclose(rv / ji, np.pi**2)
    for n in (1, 3, 8):
        gradient = quad(lambda x: (n*np.cos(n*x))**2, 0, 2*np.pi)[0] * 2
        transport = quad(lambda x: n*np.sin(n*x)*np.cos(n*x), 0, 2*np.pi)[0]
        assert np.isclose(gradient, 2*np.pi*n**2)
        assert abs(transport) < 1e-11
    assert np.exp(8**2 / 4) / 8 > np.exp(4**2 / 4) / 4
    for k in (1, 2, 4):
        rate = k**2
        a = 1 / k
        steady = 1 / rate
        c = lambda t: steady + (a - steady) * np.exp(-rate*t)
        for t in (0.2, 1.0):
            dissipation = quad(lambda r: rate*c(r)**2, 0, t)[0]
            work = quad(c, 0, t)[0]
            assert abs(0.5*c(t)**2 + dissipation - 0.5*a**2 - work) < 3e-13
    # Point force: norm from the tent, evaluated by quadrature.
    mass = 2 * quad(lambda x: (x/2)**2, 0, 0.5)[0]
    stiffness = 2 * quad(lambda x: 0.25, 0, 0.5)[0]
    assert np.isclose(mass, 1/48) and np.isclose(stiffness, 1/4)
    assert np.isclose(2 * quad(lambda x: (1-x)**2, 0, 1)[0], 2/3)
    assert np.isclose(quad(lambda t: t**-0.5 / 4, 0, 1)[0], 1/2)

    # Coordinates are recovered by solving the Gram system.
    basis = np.array([[1, 1], [0, 1]])
    u0 = np.array([0, 1])
    gram = basis.T @ basis
    assert np.array_equal(gram, np.array([[1, 1], [1, 2]]))
    assert np.array_equal(np.linalg.solve(gram, basis.T @ u0), [-1, 1])
    for m in (2, 5, 11):
        direction = np.eye(m)[0] + np.eye(m)[-1]
        projection = np.outer(direction, direction) / (direction @ direction)
        assert np.allclose(projection @ projection, projection)
        assert np.isclose(np.linalg.norm(projection, 2), 1)
        projected = projection @ np.eye(m)[0]
        assert np.isclose(np.linalg.norm(np.arange(1, m + 1) * projected),
                          np.sqrt(1 + m*m) / 2)
    check_rotation_and_point_force()
    check_exercises()
    print("Chapter 19: quadrature, finite projections and energy identities passed.")


def check_rotation_and_point_force():
    # Rotating solution: integrate the system itself on both time intervals.
    rot = np.array([[0.0, -1.0], [1.0, 0.0]])
    state = np.array([1.0, 0.0])
    for gamma, (start, stop) in enumerate(((0.0, 0.5), (0.5, 1.0))):
        sol = solve_ivp(lambda t, u: -(np.eye(2) + gamma*rot) @ u, (start, stop),
                        state, rtol=1e-11, atol=1e-13, dense_output=True)
        for t in np.linspace(start, stop, 6):
            assert np.isclose(np.sum(sol.sol(t)**2), np.exp(-2*t), rtol=1e-8)
        state = sol.y[:, -1]
    # Fourier coefficients d_k of the tent w, by quadrature.
    for k in range(1, 8):
        integrand = lambda x: min(x, 1-x) / 2 * np.sqrt(2) * np.sin(k*np.pi*x)
        coefficient = (quad(integrand, 0, 0.5)[0] + quad(integrand, 0.5, 1)[0])
        d_k = np.sqrt(2) * np.sin(k*np.pi/2) / (k*np.pi)**2
        assert np.isclose(coefficient, d_k, atol=1e-12)


def check_exercises():
    # B2: Galerkin matrices on polynomials, form (2u'v' + 3u'v - uv).
    nodes, weights = np.polynomial.legendre.leggauss(40)
    weights = weights / 2
    polys = [np.polynomial.Legendre.basis(n) for n in range(12)]
    val = np.array([p(nodes) for p in polys])
    der = np.array([2 * p.deriv()(nodes) for p in polys])
    mass = (val * weights) @ val.T
    stiff = (der * weights) @ der.T
    form = 2*stiff + 3*(val * weights) @ der.T - mass  # form[i, j] = a(e_j, e_i)
    gram = mass + stiff
    inv = np.linalg.inv(np.linalg.cholesky(gram))
    assert np.linalg.norm(inv @ form @ inv.T, 2) <= 6
    lower = (form + form.T)/2 + 17/4*mass - gram
    assert np.linalg.eigvalsh(inv @ lower @ inv.T).min() >= -1e-10

    # C5: space-time quadrature of a block of modes, then the limit of the tail.
    x, wx = np.polynomial.legendre.leggauss(80)
    x, wx = np.pi*(x + 1)/2, np.pi*wx/2
    low, high, final = 4, 9, 1.0
    k = np.arange(low + 1, high + 1)

    def gradient_squared(t):
        du = (np.sqrt(2/np.pi) * np.exp(-k**2 * t)) @ np.cos(np.outer(k, x))
        return wx @ du**2

    block = quad(gradient_squared, 0, final, points=[0.01, 0.05], limit=200)[0]
    formula = 0.5*np.sum(-np.expm1(-2*k**2*final) / k**2)
    assert np.isclose(block, formula, rtol=1e-9)
    cutoff = 10**6
    for n in (1000, 4000):
        modes = np.arange(n + 1, cutoff + 1, dtype=float)
        tail = 0.5*(np.sum(-np.expm1(-2*modes**2*final) / modes**2) + 1/(cutoff + 0.5))
        assert abs(n*tail - 0.5) < 1/n

    # D1: smallest quotient (a_eps + lambda*mass)/H^1 on a tensor basis.
    def one_dim(values, derivatives, w):
        return ((values*w) @ values.T, (derivatives*w) @ derivatives.T)

    xq = 2*np.pi*np.arange(128)/128
    wq = np.full(128, 2*np.pi/128)
    modes = np.arange(1, 21)[:, None]
    fx = np.vstack([np.ones_like(xq), np.cos(modes*xq), np.sin(modes*xq)])
    dfx = np.vstack([np.zeros_like(xq), -modes*np.sin(modes*xq),
                     modes*np.cos(modes*xq)])
    v, wv = np.polynomial.legendre.leggauss(100)
    m = np.arange(21)[:, None] * np.pi/2
    fv = np.cos(m*(v + 1))
    dfv = -m*np.sin(m*(v + 1))
    mx, kx = one_dim(fx, dfx, wq)
    mv, kv = one_dim(fv, dfv, wv)
    transport = np.kron((fx*wq) @ dfx.T, (fv*v*wv) @ fv.T)
    mass = np.kron(mx, mv)
    h_one = np.kron(kx, mv) + np.kron(mx, kv) + mass
    inv = np.linalg.inv(np.linalg.cholesky(h_one))
    for eps, lam in ((0.3, 2.0), (2.0, 0.5), (3.0, 5.0), (0.3, 0.0), (0.3, -1.0)):
        a = eps*np.kron(kx, mv) + np.kron(mx, kv) + transport
        sym = (a + a.T)/2 + lam*mass
        best = np.linalg.eigvalsh(inv @ sym @ inv.T).min()
        expected = min(eps, 1.0, lam)
        assert expected - 1e-9 <= best <= expected + 0.01, (eps, lam, best)

    # D2: two negative solutions of the nonlinear example attain the bound.
    mu, lam = 0.7, 1.5
    sol = solve_ivp(lambda t, y: -((mu - lam)*y + np.maximum(y, 0)), (0, 1),
                    [-1.0, -2.0], rtol=1e-11, atol=1e-13)
    assert np.allclose(np.abs(sol.y[0] - sol.y[1]), np.exp((lam - mu)*sol.t),
                       rtol=1e-8)


if __name__ == "__main__":
    main()

