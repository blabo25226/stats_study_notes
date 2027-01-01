"""振り子の1歩と曲線の輸送。実行前に定めた判定条件（乱数なし）。

初期点 (0.4, 0.7)、1歩の刻み 0.2, 0.1, 0.05。5点中心差分の幅 0.001。
陽的オイラーの欠損を h² cos(0.4) と 2e-10 以内で照合する。
シンプレクティック・オイラーの欠損は 1e-10 未満とする。
古典的4次ルンゲ・クッタは各刻みで欠損が 1e-10 を超え、
各半減で見かけの次数が 4〜7 に入ることを確認する。
中心が初期点、半径 0.15 の円を h=0.2 で20歩運ぶ。4096/8192点で、
面積の相対変化の差は 2e-7 未満、シンプレクティック・オイラーの
相対変化の絶対値は 2e-7 未満、陽的オイラーは 1e-2 を超え、
4次ルンゲ・クッタは 2e-7 を超え陽的オイラー未満とする。
結合係数 0.1 の線形系は時刻 0.2 の解を使い、行列式と形式の
残差を 1e-10 で判定する。比較写像の形式の欠損は 3 と照合する。
差分や曲線の離散化で基準を分解できない場合や、欠損が閾値を
外れる場合は失敗とする。次数の範囲は指定点と刻みでの判定に使う。
"""
import numpy as np

INITIAL = np.array([0.4, 0.7])
STEPS = (0.2, 0.1, 0.05)
J2 = np.array([[0., 1.], [-1., 0.]])


def field(z):
    q, p = z.T
    return np.stack((p, -np.sin(q)), axis=-1)


def explicit(z, h):
    return z + h * field(z)


def symplectic(z, h):
    q, p = z.T
    p_next = p - h * np.sin(q)
    return np.stack((q + h * p_next, p_next), axis=-1)


def rk4(z, h):
    k1 = field(z)
    k2 = field(z + h * k1 / 2)
    k3 = field(z + h * k2 / 2)
    k4 = field(z + h * k3)
    return z + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6


def jacobian(mapping, point):
    delta = 0.001
    offsets = delta * np.eye(point.size)
    return (
        -mapping(point + 2 * offsets) + 8 * mapping(point + offsets)
        - 8 * mapping(point - offsets) + mapping(point - 2 * offsets)
    ).T / (12 * delta)


def defect(matrix, form):
    return np.max(np.abs(matrix.T @ form @ matrix - form))


def area_change(method, vertices):
    angles = 2 * np.pi * np.arange(vertices) / vertices
    points = INITIAL + 0.15 * np.stack((np.cos(angles), np.sin(angles)), axis=-1)

    def polygon_area(curve):
        q, p = curve.T
        return (q @ np.roll(p, -1) - p @ np.roll(q, -1)) / 2

    initial_area = polygon_area(points)
    for _ in range(20):
        points = method(points, 0.2)
    return polygon_area(points) / initial_area - 1


def coupled(z):
    q, p = np.split(z, 2, axis=-1)
    axes = np.array([[1., 1.], [1., -1.]]) / np.sqrt(2)
    frequency = np.sqrt([1., 1.2])
    cosine = np.cos(0.2 * frequency)
    sine = np.sin(0.2 * frequency)
    x, y = q @ axes, p @ axes
    return np.concatenate((
        (cosine * x + sine * y / frequency) @ axes.T,
        (cosine * y - frequency * sine * x) @ axes.T,
    ), axis=-1)


def main():
    defects = np.array([
        [defect(jacobian(lambda z: method(z, h), INITIAL), J2) for h in STEPS]
        for method in (explicit, symplectic, rk4)
    ])
    np.testing.assert_allclose(defects[0], np.square(STEPS) * np.cos(INITIAL[0]),
                               atol=2e-10, rtol=0)
    assert np.max(defects[1]) < 1e-10
    assert np.min(defects[2]) > 1e-10
    orders = np.log2(defects[2, :-1] / defects[2, 1:])
    assert np.all((4 < orders) & (orders < 7))
    changes = np.array([
        [area_change(method, n) for n in (4096, 8192)]
        for method in (explicit, symplectic, rk4)
    ])
    assert np.max(np.abs(changes[:, 0] - changes[:, 1])) < 2e-7
    euler, symp, runge = np.abs(changes[:, 1])
    assert symp < 2e-7 < runge < euler and euler > 1e-2

    identity = np.eye(2)
    zero = np.zeros((2, 2))
    form = np.block([[zero, identity], [-identity, zero]])
    initial = np.array([0.4, -0.3, 0.7, 0.2])
    exact = jacobian(coupled, initial)
    scaled = jacobian(lambda z: z * [2, 0.5, 2, 0.5], initial)
    assert abs(np.linalg.det(exact) - 1) < 1e-10
    assert abs(np.linalg.det(scaled) - 1) < 1e-10
    assert defect(exact, form) < 1e-10
    assert abs(defect(scaled, form) - 3) < 1e-10
    print("NumPy", np.__version__)
    print("defects (columns: h=0.2, 0.1, 0.05):\n", defects)
    print("RK4 observed orders:", orders)
    print("relative area changes (4096 and 8192 points):\n", changes)
    print("coupled, scaled (det, defect):",
          (np.linalg.det(exact), defect(exact, form)),
          (np.linalg.det(scaled), defect(scaled, form)))


if __name__ == "__main__":
    main()
