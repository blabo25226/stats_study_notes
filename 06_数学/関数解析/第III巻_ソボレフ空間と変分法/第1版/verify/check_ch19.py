"""Independent checks of spatial forms, finite examples, and modal integrals."""
from fractions import Fraction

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
    # Example point load and two exact finite identities in the exercises.
    assert 2 * quad(lambda x: (1-x)**2, 0, 1)[0] == 2/3 or np.isclose(
        2 * quad(lambda x: (1-x)**2, 0, 1)[0], 2/3
    )
    assert sum(Fraction(1, 2**k) for k in range(1, 5)) == Fraction(15, 16)
    for n in (1, 2, 3):
        p = np.array([[1.0, float(n)], [0.0, 0.0]]) / (1 + n*n)
        # H-orthogonal projection onto span(1,n), V has diagonal weights.
        p[1] = n * p[0]
        assert np.allclose(p @ p, p) and np.allclose(p, p.T)
        assert np.isclose((p @ np.array([1.0, 0.0]))[1], n/(1+n*n))
    print("Chapter 19: quadrature, finite projections and energy identities passed.")


if __name__ == "__main__":
    main()

