"""点渦実験（決定論的でシード不要）。

実行前の合格基準。長さ単位は 1 m、時間単位は 1 s、強さ単位は
1 m²/s。時刻 2 まで刻み 1/20、1/40、1/80 で計算する。
二渦の角速度と並進速度は絶対誤差 2e-6 未満、細刻みの並進軌道は
最大位置誤差 1e-12 未満。三渦の重心は最大絶対誤差 1e-12 未満、
H の相対誤差は細刻みで 2e-7 未満。中・細刻みの最終位置の
観測次数は 3.5 以上 4.5 以下。H の誤差も刻み半減で小さくなること。
一次法の H 誤差は細刻みの四次法の 100 倍超かつ 1e-4 超。
非有限値、渦間距離 0.15 未満、基準逸脱を不合格とする。
重心は線形保存量なので、一次法でも保てる。
"""
import numpy as np
from scipy.integrate import solve_ivp


def velocity(pos, strength):
    pair = pos[:, None, :] - pos[None, :, :]
    squared = np.sum(pair**2, axis=2)
    np.fill_diagonal(squared, np.inf)
    assert np.isfinite(pos).all() and np.min(squared) >= 0.15**2
    turned = np.stack((-pair[..., 1], pair[..., 0]), axis=-1)
    return np.sum(strength[None, :, None] * turned / squared[..., None], axis=1) / (2 * np.pi)


def integrate(pos, strength, steps, method):
    dt = 2 / steps
    trajectory = [pos.copy()]
    for _ in range(steps):
        k1 = velocity(pos, strength)
        if method == "euler":
            pos = pos + dt * k1
        else:
            k2 = velocity(pos + dt * k1 / 2, strength)
            k3 = velocity(pos + dt * k2 / 2, strength)
            k4 = velocity(pos + dt * k3, strength)
            pos = pos + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6
        trajectory.append(pos)
    velocity(pos, strength)
    return np.array(trajectory)


def invariants(path, strength):
    i, j = np.triu_indices(len(strength), 1)
    distances = np.linalg.norm(path[:, i] - path[:, j], axis=2)
    hamiltonian = -np.log(distances) @ (strength[i] * strength[j]) / (2 * np.pi)
    center = np.einsum("tij,i->tj", path, strength) / strength.sum()
    return np.max(np.linalg.norm(center - center[0], axis=1)), np.max(
        np.abs(hamiltonian / hamiltonian[0] - 1)
    )


def main():
    pair = np.array([[0.5, 0.0], [-0.5, 0.0]])
    same = integrate(pair, np.array([2.0, 2.0]), 160, "rk4")
    separation = same[:, 0] - same[:, 1]
    angle = np.unwrap(np.arctan2(separation[:, 1], separation[:, 0]))
    measured_angular = (angle[-1] - angle[0]) / 2
    assert abs(measured_angular - 2 / np.pi) < 2e-6
    opposite = integrate(pair, np.array([2.0, -2.0]), 160, "rk4")
    translation = np.column_stack((np.zeros(161), -np.linspace(0, 2, 161) / np.pi))
    assert np.max(np.abs(opposite - pair - translation[:, None])) < 1e-12
    measured_speed = np.linalg.norm(opposite[-1, 0] - pair[0]) / 2
    assert abs(measured_speed - 1 / np.pi) < 2e-6

    pos = np.array([[-0.55, 0.15], [0.55, 0.0], [0.15, 0.8]])
    strength = np.array([2.0, 1.1, -0.8])
    reference = solve_ivp(
        lambda t, flat: velocity(flat.reshape(-1, 2), strength).ravel(),
        (0, 2), pos.ravel(), method="DOP853", rtol=2e-13, atol=2e-15,
    )
    assert reference.success
    paths = [integrate(pos, strength, steps, "rk4") for steps in (40, 80, 160)]
    errors = [np.linalg.norm(path[-1].ravel() - reference.y[:, -1]) for path in paths]
    order = np.log2(errors[-2] / errors[-1])
    drifts = [invariants(path, strength) for path in paths]
    euler_center, euler_h = invariants(integrate(pos, strength, 160, "euler"), strength)
    assert 3.5 <= order <= 4.5
    assert max(center for center, _ in drifts) < 1e-12 and euler_center < 1e-12
    assert 2e-7 > drifts[-1][1] > 0
    assert drifts[0][1] > drifts[1][1] > drifts[2][1]
    assert euler_h > max(100 * drifts[-1][1], 1e-4)
    print(f"angular={measured_angular:.9f}, speed={measured_speed:.9f}")
    print(f"errors={errors}, order={order:.4f}, drifts={drifts}, first_order_H={euler_h:.5g}")


if __name__ == "__main__":
    main()
