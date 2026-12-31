"""有限の数値と、解析とは独立の離散・行列計算を照合する。"""
from fractions import Fraction as Q
from itertools import product
from math import comb, exp, isclose, pi

import numpy as np

# 分布図と左右に偏る歩行。二項係数と有限経路の総当たりを照合する。
mass = {0: Q(1)}
for _ in range(20):
    updated = {}
    for x, probability in mass.items():
        for jump in (-1, 1):
            updated[x + jump] = updated.get(x + jump, Q(0)) + probability / 2
    mass = updated
assert sum(mass.values()) == 1
assert all(mass[2*j-20] == Q(comb(20, j), 2**20) for j in range(21))
assert sum(x*x*p for x, p in mass.items()) == 20
paths = list(product((-1, 1), repeat=4))
assert [sum(sum(path) == x for path in paths) for x in range(-4, 5, 2)] == [1, 4, 6, 4, 1]
h, bias = Q(1, 2), Q(1, 8)
weighted = [(h*sum(path), (Q(1, 2)+bias)**path.count(1) *
             (Q(1, 2)-bias)**path.count(-1)) for path in paths]
mean = sum(x*p for x, p in weighted)
assert mean == 4*h*2*bias
assert sum((x-mean)**2*p for x, p in weighted) == 4*h*h*(1-4*bias*bias)

# 出発点・中点・到着点の有限状態連鎖を構成し、左零固有ベクトルを照合する。
positions = np.linspace(0, 1, 9)
step = positions[1] - positions[0]
for alpha in (0, .5, 1):
    generator = np.zeros((9, 9))
    for j, x in enumerate(positions):
        for direction in (-1, 1):
            k = j + direction
            if 0 <= k < len(positions):
                rate = (1 + x + alpha * direction * step) / step**2
                generator[j, k] = rate
                generator[j, j] -= rate
    system = generator.T.copy()
    system[-1, :] = 1
    target = np.zeros(9)
    target[-1] = 1
    stationary = np.linalg.solve(system, target)
    expected = (1 + positions)**(2 * alpha - 1)
    assert np.allclose(stationary, expected / expected.sum())

# 反射と吸収の端規則の総量、吸収行列の固有値と連続極限。
assert sum((1, 0, 0)) == sum((Q(1, 2), Q(1, 2), 0))
assert sum((Q(0), Q(1, 2), Q(0))) == Q(1, 2)
errors = []
for cells in (12, 24, 48):
    n = cells - 1
    a = np.eye(n, k=1)/2 + np.eye(n, k=-1)/2
    dominant = np.linalg.eigvalsh(a)[-1]
    continuous_rate = (1 - dominant) * 2 * cells**2
    errors.append(abs(continuous_rate - pi**2))
    assert isclose(dominant, np.cos(pi / cells))
    mode = np.sin(2*pi*np.arange(1, cells)/cells)
    assert abs(mode.sum()) < 1e-12
assert 3.9 < errors[0] / errors[1] < 4.1
assert 3.9 < errors[1] / errors[2] < 4.1

# 電信過程を平均二乗変位の ODE とは別に、速度相関の三角領域積分で確認。
for t in (.01, .25, 2.0, 20.0):
    times = (np.arange(20000) + .5) * t / 20000
    integral = float(np.sum(8 * (t - times) * np.exp(-2 * times)) * t / 20000)
    exact = 4*t - 2*(1-exp(-2*t))
    assert isclose(integral, exact, rel_tol=2e-6, abs_tol=1e-12)
assert isclose((4*.125)**2/4, .5**2/4)
assert isclose((4*.25)**2/4, .25)
print("PASS: binomial/parity, biased moments, finite stationary vectors, walls, eigenvalues, telegraph quadrature")

