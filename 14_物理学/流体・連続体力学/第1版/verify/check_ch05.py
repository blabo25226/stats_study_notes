"""独立な積分・差分・記号計算による第5章の検算。"""
import math

import numpy as np
import sympy as sp
from scipy.integrate import quad, solve_ivp


def integrate(rhs, interval, value):
    result = solve_ivp(rhs, interval, value, rtol=2e-11, atol=2e-13)
    assert result.success
    return result.y[:, -1]


def close(actual, expected, tolerance=1e-8):
    np.testing.assert_allclose(actual, expected, atol=tolerance, rtol=tolerance)


def curl(field, coordinates):
    x, y, z = coordinates
    return sp.Matrix(
        [sp.diff(field[2], y) - sp.diff(field[1], z),
         sp.diff(field[0], z) - sp.diff(field[2], x),
         sp.diff(field[1], x) - sp.diff(field[0], y)]
    )


def symbolic_checks():
    x, y, z, t = sp.symbols("x y z t", real=True)
    coordinates = (x, y, z)
    field = sp.Matrix([y*z+x**2, z*x+y**2, x*y+z**2+x])
    kinetic = field.dot(field) / 2
    gradient = sp.Matrix([sp.diff(kinetic, coordinate) for coordinate in coordinates])
    direct = field.jacobian(coordinates) * field
    assert sp.simplify(direct - gradient - curl(field, coordinates).cross(field)) == sp.zeros(3, 1)

    for u, nu, pressure in (
        (sp.Matrix([-x-sp.exp(2*t)*y, sp.exp(2*t)*x-y, 2*z]), 0,
         -(1-sp.exp(4*t))*(x*x+y*y)/2-2*z*z),
        (sp.Matrix([sp.exp(-t)*sp.sin(y), 0, 0]), 1, 0),
    ):
        acceleration = u.diff(t) + u.jacobian(coordinates)*u
        lap_u = sum((u.diff(axis, 2) for axis in coordinates), sp.zeros(3, 1))
        dp = sp.Matrix([sp.diff(pressure, axis) for axis in coordinates])
        assert sp.simplify(acceleration+dp-nu*lap_u) == sp.zeros(3, 1)
        assert sp.simplify(sp.trace(u.jacobian(coordinates))) == 0
        omega = curl(u, coordinates)
        lap_omega = sum((omega.diff(axis, 2) for axis in coordinates), sp.zeros(3, 1))
        material = omega.diff(t) + omega.jacobian(coordinates)*u
        stretch = u.jacobian(coordinates)*omega
        assert sp.simplify(material-stretch-nu*lap_omega) == sp.zeros(3, 1)
        assert sp.simplify(curl(acceleration, coordinates)-material+stretch) == sp.zeros(3, 1)


def pressure_and_meter_checks():
    # 回転する軌道を追い、加速度の差分から圧力と自由表面を積分。
    rotation = 4.0
    radius = 0.5
    gravity = 10.0
    density = 1000.0
    dt = 1e-4
    initial = np.array([radius, 0.0])

    def rhs(_, xy):
        return rotation*np.array([-xy[1], xy[0]])

    ahead = integrate(rhs, (0, dt), initial)
    behind = integrate(rhs, (0, -dt), initial)
    acceleration = (rhs(0, ahead)-rhs(0, behind))/(2*dt)
    close(acceleration, [-8.0, 0.0], 5e-8)
    radial_acceleration_per_radius = acceleration[0]/radius
    p_change = quad(lambda r: -density*radial_acceleration_per_radius*r, 0, radius)[0]
    close(p_change, 2000, 5e-8)
    close(p_change/(density*gravity), 0.20, 5e-8)
    close(p_change/density + np.dot(rhs(0, initial), rhs(0, initial))/2, 4, 5e-8)
    period = 2*math.pi/rotation
    circ = quad(lambda _: np.dot(rhs(0, initial), rhs(0, initial)), 0, period)[0]
    close(circ, 2*math.pi)
    close(quad(lambda r: 0.0*r, 0, radius)[0], 0)

    # 落下運動の時間積分。噴流の面積は測った速度から体積収支で評価。
    def drop(h, initial_speed):
        def bottom(_, state):
            return state[0] - h
        bottom.terminal = True
        sol = solve_ivp(lambda t, y: [y[1], gravity], (0, 1),
                        (0, initial_speed), events=bottom, rtol=1e-10, atol=1e-12)
        assert sol.success and len(sol.y_events[0]) == 1
        return sol.y_events[0][0, 1]

    close(drop(0.20, 0), 2.0)
    speed = drop(0.15, 1)
    close(speed, 2.0)
    close(1/speed, 0.5)
    close(drop(0.40, 1), 3.0)
    close(drop(0.40, 0), math.sqrt(8))

    # 圧力は単位体積あたりに加速・減速で必要な仕事として別積分。
    for rho, speed, pressure in [(1.2, 10, 60), (1.25, 8, 40)]:
        close(quad(lambda u: rho*u, 0, speed)[0], pressure)
    for rho, large, narrow, area, delta_p, flow in (
        (1000, 1, 2, 1, 1500, 2),
        (1000, 1, 3, 2e-4, 4000, 6e-4),
    ):
        close(quad(lambda u: rho*u, large, narrow)[0], delta_p)
        close(area*narrow, flow)
        close(area*(narrow/large)*large, flow)


def loop_integral(vertices, velocity):
    total = 0.0
    for start, end in zip(vertices, np.roll(vertices, -1, axis=0)):
        dl = end-start
        total += quad(lambda s: np.dot(velocity(start+s*dl), dl), 0, 1)[0]
    return total


def circulation_checks():
    # 伸びた線分を実際に積分して、両端の速度差と線素の時間差分を比較。
    def transported(t):
        return integrate(lambda t, q: [q[0]+q[1], -q[1]], (0, t), [0.3, 0.7])

    t = 0.4
    delta = 1e-5
    ends = transported(t)
    measured = (transported(t+delta)-transported(t-delta))/(2*delta)
    close(measured, [ends[0]+ends[1], -ends[1]])

    square = np.array([[0., 0.], [1., 0.], [1., 1.], [0., 1.]])

    def viscous_at(t, y):
        return np.exp(-0.7*t)*np.sin(y)

    def pressure_driven(t, y):
        return t/(1+0.4*y)

    def externally_driven(t, y):
        return 1.7*t*y

    for field, expected in (
        (viscous_at, lambda: 0.7*loop_integral(square, lambda p: [viscous_at(t, p[1]), 0])*(-1)),
        (pressure_driven, lambda: quad(lambda y: 0.4/(1+0.4*y)**2, 0, 1)[0]),
        (externally_driven, lambda: -1.7),
    ):
        def circulation(time):
            moved = square.copy()
            moved[:, 0] += [quad(lambda s: field(s, y), 0, time)[0] for _, y in square]
            return loop_integral(moved, lambda p: [field(time, p[1]), 0])

        close((circulation(t+delta)-circulation(t-delta))/(2*delta), expected())
        if field is externally_driven:
            close(circulation(0), 0)

    # 圧力一定のせん断を縦に運ぶ。固定枠の循環だけが変わる。
    vertical_speed = 0.6
    def flow(time, point):
        return np.array([(point[1] - vertical_speed*time)**2, vertical_speed])

    advected = np.array([
        integrate(flow, (0, t), vertex) for vertex in square
    ])
    initial_loop = loop_integral(square, lambda q: flow(0, q))
    close(loop_integral(advected, lambda q: flow(t, q)), initial_loop)
    fixed_loop = loop_integral(square, lambda q: flow(t, q))
    close(fixed_loop - initial_loop, 2*vertical_speed*t)

    # 穴のある領域での無渦場の循環。閉曲線に沿う速度を直接積分。
    for radius in (1.25, 1.75):
        def tangent_work(theta):
            a = radius*np.array([math.cos(theta), math.sin(theta)])
            tangent = radius*np.array([-math.sin(theta), math.cos(theta)])
            return (2/np.dot(a, a))*np.dot([-a[1], a[0]], tangent)
        close(quad(tangent_work, 0, 2*math.pi)[0], 4*math.pi)
        close(quad(lambda r: 4/r**3, 1, radius)[0], 2-2/radius**2)


def vorticity_transport_and_flux():
    # u=(sin(y-t),1) を追跡し、別途空間差分で渦度を算出する。
    grid = np.linspace(0, 2*np.pi, 256, endpoint=False)
    delta = 1e-5

    def shear(t, y):
        return np.sin(y-t)

    def omega(t, y):
        return -(shear(t, y+delta)-shear(t, y-delta))/(2*delta)

    tracked = integrate(lambda t, q: np.ones_like(q), (0, 0.21), grid)
    close(omega(0.21, tracked), omega(0, grid))
    for k in (1, 2, 3, 4):
        close(np.mean(omega(0, grid)**k), np.mean(omega(0.21, grid)**k))

    # u=(-(1+z)y,(1+z)x,0) の渦線を追い、その断面の流束を面積分。
    def radial_vortex_line(z, r):
        return -r/(2*(1+z))

    def disk_flux(z, radius):
        uz_curl = (
            (1+z)*delta - (1+z)*(-delta)
            - (-(1+z)*delta - (-(1+z)*(-delta)))
        ) / (2*delta)
        return quad(lambda r: 2*np.pi*r*uz_curl, 0, radius)[0]

    final_radius = integrate(radial_vortex_line, (0, 2), [1])[0]
    close(disk_flux(0, 1), disk_flux(2, final_radius))
    close(disk_flux(0, 1), 2*np.pi)
    # 演習Cの面積を、変形後の平行四辺形の外積で検査。
    for stretch in (0.5, 1.0, 3.0):
        transform = np.diag([1/np.sqrt(stretch), 1/np.sqrt(stretch), stretch])
        area = np.linalg.norm(np.cross(transform[:, 0], transform[:, 1]))
        close(area, 1/stretch)
        close(area*transform[2, 2], 1)
    # 演習Dの静止条件を不等間隔でも点渦の速度から確認。
    for a, b in ((1, 1), (1, 3), (4, 1)):
        points = np.array([-a, 0, b], dtype=float)
        strengths = np.array([2*a/b, -2*a/(a+b), 2])
        for i, point in enumerate(points):
            close(sum(strengths[j]/(point-points[j]) for j in range(3) if j != i), 0)


if __name__ == "__main__":
    symbolic_checks()
    pressure_and_meter_checks()
    circulation_checks()
    vorticity_transport_and_flux()
    print("恒等式、圧力・流量、循環、渦度・渦管、演習の検算を通過")
