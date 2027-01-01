"""第15章の符号、有限反例、演習、数値表を検算する。"""
from itertools import permutations

import numpy as np
import sympy as sp

from sim_ch15 import (INITIAL, J2, STEPS, area_change, coupled, defect, explicit,
                      jacobian, rk4, symplectic)


def standard_form(n):
    return sp.kronecker_product(sp.eye(n), sp.Matrix(J2.astype(int)))


def alternating_power(n):
    # 正準順の基底上で、反対称化による外積の定義を直接評価する。
    form = standard_form(n)
    grouped = tuple(range(0, 2 * n, 2)) + tuple(range(1, 2 * n, 2))
    total = 0
    for order in permutations(range(2 * n)):
        inversions = sum(x > y for i, x in enumerate(order) for y in order[i + 1:])
        product = sp.prod(form[grouped[order[i]], grouped[order[i + 1]]]
                          for i in range(0, 2 * n, 2))
        total += (-1) ** inversions * product
    return total / 2 ** n


def integrate_oscillator(state, duration, steps):
    # 正確な回転式と別に、速度を傾きとして4次法で各点を追う。
    state = np.array(state, dtype=float)
    dt = duration / steps

    def slope(point):
        return point @ J2.T

    for _ in range(steps):
        a = slope(state)
        b = slope(state + dt * a / 2)
        c = slope(state + dt * b / 2)
        d = slope(state + dt * c)
        state += dt * (a + 2 * b + 2 * c + d) / 6
    return state


def check_linear():
    for n, coefficient in ((1, 1), (2, -2), (3, -6)):
        assert alternating_power(n) == coefficient
    form = standard_form(2)
    a, b = sp.symbols("a b", positive=True)
    shear = sp.Matrix([[1, a, 0, b], [0, 1, 0, 0],
                       [0, b, 1, a], [0, 0, 0, 1]])
    matrix = sp.diag(2, sp.Rational(1, 2), 3, sp.Rational(1, 3)) * shear
    assert matrix.T * form * matrix == form
    assert matrix.det() == 1
    spectrum = matrix.eigenvals()
    assert spectrum == {1 / value: count for value, count in spectrum.items()}
    for values, expected in (
        ([2, 2, sp.Rational(1, 2), sp.Rational(1, 2)], (4, sp.Rational(1, 4))),
        ([3, 1, sp.Rational(1, 3), 1], (3, sp.Rational(1, 3))),
    ):
        scaling = sp.diag(*values)
        pulled = scaling.T * form * scaling
        assert scaling.det() == 1
        assert (pulled[0, 1], pulled[2, 3]) == expected
    no_pair = sp.diag(2, 2, 2, sp.Rational(1, 8))
    assert no_pair.det() == 1 and sp.Rational(1, 2) not in no_pair.eigenvals()

    a = sp.symbols("alpha", real=True)
    c, d = sp.cos(a), sp.sin(a)
    mixing = sp.Matrix([[c, 0, -d, 0], [0, c, 0, -d], [d, 0, c, 0], [0, d, 0, c]])
    first = sp.diag(1, 1, 0, 0) * form
    assert sp.simplify(mixing.T * form * mixing - form) == sp.zeros(4)
    assert (mixing.T * first * mixing)[2, 3] == d**2
    assert (mixing.T * first * mixing).subs(a, 0) == first
    assert (mixing.T * first * mixing).subs(a, sp.pi / 4)[0, 3] == -sp.S.Half


def check_forms():
    q, p, x, y = sp.symbols("q p x y", real=True)
    coords = (q, p, x, y)
    form = standard_form(2)

    def exterior_one(components):
        derivative = sp.Matrix(components).jacobian(coords)
        return derivative.T - derivative

    # d² on a nonconstant 1-form, evaluated as the antisymmetric 3-tensor.
    first = exterior_one([p * x * y, sp.sin(q * x), q * y**2, p * x**2])

    def exterior_two(matrix, i, j, k):
        return sp.diff(matrix[j, k], coords[i]) + sp.diff(
            matrix[k, i], coords[j]) + sp.diff(matrix[i, j], coords[k])

    assert all(exterior_two(first, i, j, k) == 0 for i, j, k in permutations(range(4), 3))
    nonclosed = sp.diag(sp.exp(x), sp.exp(x), 1, 1) * form
    assert nonclosed.det() == sp.exp(2 * x)
    assert exterior_two(nonclosed, 2, 0, 1) == sp.exp(x)
    assert exterior_one([p, 0, y, 0]) == -form

    H = q**2 * x + p**2 / 2 + y**2 / 2 + x**2
    differential = sp.Matrix([sp.diff(H, coordinate) for coordinate in coords])
    hfield = form.T.inv() * differential
    assert hfield == sp.Matrix([p, -2*q*x, y, -q**2-2*x])
    tangent = hfield.jacobian(coords)
    assert tangent.T * form + form * tangent == sp.zeros(4)
    F, G = q**2 / 2, p**2 / 2

    def vector_of(function):
        return form.T.inv() * sp.Matrix([sp.diff(function, c) for c in coords])

    assert vector_of(F) == sp.Matrix([0, -q, 0, 0])
    assert vector_of(G) == sp.Matrix([p, 0, 0, 0])
    assert (vector_of(F).T * form * vector_of(G))[0] == p * q
    assert sp.diff(F, q) * sp.diff(G, p) - sp.diff(F, p) * sp.diff(G, q) == p * q
    r2 = p**2 + q**2
    pulled = sp.Matrix([-p / r2, q / r2, 0, 0])
    assert sp.simplify(exterior_one(pulled)) == sp.zeros(4)
    assert form.T.inv() * pulled == sp.Matrix([q / r2, p / r2, 0, 0])

    h, m, k, t = sp.symbols("h m k t", positive=True)
    physical_energy = p**2 / (2*m) + k*q**2 / 2
    p_next = p - h*k*q
    next_state = sp.Matrix([q + h*p_next/m, p_next])
    actual_energy = physical_energy.subs(dict(zip((q, p), next_state)), simultaneous=True)
    assert next_state.jacobian((q, p)).det() == 1
    assert sp.simplify((actual_energy - physical_energy).subs(q, 0)) == h**2*k*p**2/(2*m**2)
    assert sp.simplify((actual_energy/physical_energy - 1).subs(q, 0)) == h**2*k/m
    assert sp.det(sp.Matrix([q+h*p/m, p_next]).jacobian((q, p))) == 1 + h**2*k/m
    normalized = {m: 1, k: 1}
    modified = (q**2 + p**2 - h*q*p) / 2
    assert sp.expand(modified.subs(dict(zip((q, p), next_state.subs(normalized))),
                                  simultaneous=True) - modified) == 0
    assert sp.Matrix([q, sp.exp(-t)*p]).jacobian((q, p)).det() == sp.exp(-t)


def check_integrals():
    s, t = sp.symbols("s t", real=True)
    # A3：平行移動後も楕円の多角形面積は変わらない。
    angles = np.linspace(0, 2*np.pi, 8192, endpoint=False)
    q, p = 2*np.cos(angles) + 1.3, np.sin(angles)
    np.testing.assert_allclose(-(q @ np.roll(p, -1) - p @ np.roll(q, -1))/2,
                               -2*np.pi, rtol=2e-7)
    q1, p1 = np.cos(angles), np.sin(angles)
    transported = integrate_oscillator(np.stack((q1,p1), axis=-1), 1.3, 256)
    q2, p2 = transported.T

    def integral(q, p):
        return (p + np.roll(p, -1)) @ (np.roll(q, -1) - q) / 2

    np.testing.assert_allclose(integral(q2,p2), integral(q1,p1), rtol=1e-11)
    np.testing.assert_allclose(integrate_oscillator([1, 0], np.pi/2, 512),
                               [0, -1], atol=1e-11)
    assert sp.integrate(sp.sin(s)**2 + sp.cos(s)**2, (s, 0, 2*sp.pi)) == 2*sp.pi
    assert sp.integrate(-1, (s, 0, 2*sp.pi)) == -2*sp.pi
    assert sp.integrate(t, (s, 0, 1)) == t
    assert sp.integrate(t, (s, 0, 2*sp.pi)) == 2*sp.pi*t
    # C1：非零平均と零平均の周期関数の対照。
    for offset in (0, 2):
        shift = sp.sin(s) + offset
        H = -sp.integrate(shift, s)
        assert sp.diff(H, s) == -shift
        assert H.subs(s, 2*sp.pi) - H.subs(s, 0) == -2*sp.pi*offset


def check_table():
    methods = (explicit, symplectic, rk4)
    expected = np.array([
        [3.68e-2, 9.21e-3, 2.30e-3],
        [5.40e-14, 1.73e-14, 6.88e-15],
        [6.99e-7, 1.17e-8, 1.88e-10],
    ])
    measured = np.array([
        [defect(jacobian(lambda z: method(z, h), INITIAL), J2) for h in STEPS]
        for method in methods
    ])
    # 機種で値が変わる丸めの行だけは桁で比較する。
    np.testing.assert_allclose(measured[[0,2]], expected[[0,2]], rtol=0.005)
    np.testing.assert_array_less(measured[1], 1e-12)
    changes = [area_change(method, 8192) for method in methods]
    np.testing.assert_allclose(changes, [0.853, -5.28e-10, -1.12e-5],
                               rtol=0.005, atol=1e-12)


def check_examples():
    # 15.2 の小さい例
    form = sp.Matrix([[0, 1], [-1, 0]])
    u, v = sp.Matrix([1, 0]), sp.Matrix([2, 3])
    assert (u.T * form * v)[0] == 3
    scale = sp.diag(2, 3)
    assert ((scale * u).T * form * (scale * v))[0] == 18
    q, p = sp.symbols("q p", real=True)
    assert sp.diff(q * p, p) == q
    assert form.T * sp.Matrix([p, -q]) == sp.Matrix([q, p])
    # 母関数：p dq - P dQ = dF1 を F1 = q Q + q**3 で確かめる
    Q = p - 3 * q**2
    F1 = q * Q + q**3
    P = -q
    for x, coefficient in ((q, p), (p, 0)):
        assert sp.expand(coefficient - P * sp.diff(Q, x) - sp.diff(F1, x)) == 0
    assert sp.Matrix([Q, P]).jacobian((q, p)).det() == 1


def check_coupled_area():
    # 結んだ台車：組ごとの面積の移り変わり
    omega = np.block([[np.zeros((2, 2)), np.eye(2)], [-np.eye(2), np.zeros((2, 2))]])
    for t in (0.7, 30.0):
        # coupled は時刻0.2の線形写像。t は0.2の整数倍にする
        step = np.array([coupled(e) for e in np.eye(4)]).T
        steps = round(t / 0.2)
        matrix = np.linalg.matrix_power(step, steps)
        time = 0.2 * steps
        nu = np.sqrt(1.2)
        c = (2 * np.cos(time) * np.cos(nu * time)
             + (nu + 1 / nu) * np.sin(time) * np.sin(nu * time))
        u, v = matrix[:, 0], matrix[:, 2]
        areas = [u[i] * v[i + 2] - u[i + 2] * v[i] for i in (0, 1)]
        np.testing.assert_allclose(areas, [(2 + c) / 4, (2 - c) / 4], atol=1e-10)
        np.testing.assert_allclose(matrix.T @ omega @ matrix, omega, atol=1e-10)
    np.testing.assert_allclose(areas, [0.017, 0.983], atol=5e-4)


def check_friction():
    # q と m qdot の面積は exp(-gamma t/m) 倍、q と P は保存
    m, k, gamma, t = 1.3, 0.7, 0.4, 2.1
    values, vectors = np.linalg.eig(np.array([[0, 1], [-k / m, -gamma / m]]))
    flow = (vectors @ np.diag(np.exp(values * t)) @ np.linalg.inv(vectors)).real
    np.testing.assert_allclose(np.linalg.det(flow), np.exp(-gamma * t / m))
    to_P = np.diag([1, m * np.exp(gamma * t / m)]) @ flow @ np.diag([1, 1 / m])
    np.testing.assert_allclose(np.linalg.det(to_P), 1)


def check_rk4_order():
    # H = p^2/2 + U(q) の4次法：det M - 1 は h^6 から始まる
    q, p, h = sp.symbols("q p h")
    d = sp.symbols("d1:9")  # d1 = U', d2 = U'', ...
    order = 7

    def cut(e):
        e = sp.expand(e)
        return sum(e.coeff(h, i) * h**i for i in range(order))

    def field(a, b):
        shift = sp.expand(a - q)
        return b, -cut(sum(d[i] * shift**i / sp.factorial(i) for i in range(6)))

    k1 = field(q, p)
    k2 = field(q + h * k1[0] / 2, p + h * k1[1] / 2)
    k3 = field(cut(q + h * k2[0] / 2), cut(p + h * k2[1] / 2))
    k4 = field(cut(q + h * k3[0]), cut(p + h * k3[1]))
    Q, P = (cut(x + h * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]) / 6)
            for i, x in enumerate((q, p)))

    def dq(e):
        return sp.diff(e, q) + sum(sp.diff(e, d[i]) * d[i + 1] for i in range(7))

    det = cut(dq(Q) * sp.diff(P, p) - sp.diff(Q, p) * dq(P)) - 1
    assert all(sp.expand(det.coeff(h, i)) == 0 for i in range(6))
    assert det.coeff(h, 6) != 0
    s, c = np.sin(INITIAL[0]), np.cos(INITIAL[0])
    values = dict(zip(d, (s, c, -s, -c, s, c, -s, -c)))
    values[p] = INITIAL[1]
    leading = float(det.coeff(h, 6).subs(values))
    measured = defect(jacobian(lambda z: rk4(z, 0.05), INITIAL), J2)
    np.testing.assert_allclose(abs(leading) * 0.05**6, measured, rtol=0.05)


if __name__ == "__main__":
    check_examples()
    check_coupled_area()
    check_friction()
    check_rk4_order()
    check_linear()
    check_forms()
    check_integrals()
    check_table()
    print("第15章の行列・微分形式・積分・演習・数値表の検算に合格")

