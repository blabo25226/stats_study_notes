"""Independent checks of spatial forms, finite examples, and modal integrals."""
import numpy as np
from scipy.integrate import quad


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
    print("Chapter 19: quadrature, finite projections and energy identities passed.")


if __name__ == "__main__":
    main()

