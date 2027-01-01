"""MB4 第2章 数値実験スクリプト（乱数なし、決定論的差分法）。

【事前基準（実行前に固定）】
1. 無次元フィッシャー・KPP 方程式 u_t = u_xx + u(1-u) を、クランク・ニコルソン法
   （拡散項：無条件安定）＋反応項の2段予測子・修正子（半陰解法）で解く。
   空間領域 [0, 420]、両端ノイマン境界条件、初期条件 u(x,0) = 1 (0<=x<=10), 0 (x>10)。
   基準格子: dx = 0.2, dt = 0.02。
   前線位置 m(t) は u(x,t) = 0.5 をまたぐ最初の区間の線形補間で定義する。
   区間 [40,80], [80,120], [120,160] の平均速度 (m(t2)-m(t1))/(t2-t1) が、
   2 - 3/(2*t_mid)（t_mid = 60, 100, 140 → 1.975, 1.985, 1.989）に対して
   すべて許容幅 0.006 以内に収まること。
2. 格子細分化の比較: dx と dt を半分にして再実行し、
   上記3区間の平均速度の差がすべて 0.002 以内（有効桁で変わらない）であること。
   0.002 を超えたら失敗とする。
3. 双安定型 u_t = u_xx + u(1-u)(u-a)（a=0.25）:
   厳密解 U(x-20) = 1/(1+exp((x-20)/sqrt(2))) を初期値とし、[0, 120] で t=100 まで解く。
   [40, 80] で測った平均速度が (1-2a)/sqrt(2) = 1/(2*sqrt(2)) と 0.002 以内で一致し、
   かつ厳密解に対する L_inf 誤差（t=100）が 0.005 以下であること。
4. 負の対照（指数的な裾をもつ初期値）:
   u_t = u_xx + u(1-u)、初期条件 u(x,0) = min(1, exp(-0.5*(x-10)))、[0, 500] で t=160 まで解く。
   [80, 140] の平均速度が lambda + 1/lambda = 2.5 と 0.01 以内で一致すること
   （かつ 2.0 ではなく 2.3 以上になること）。

【初回実行の記録と追加細分化（品質基準 §7.4）】
初回の dx=0.2, dt=0.02 と dx=0.1, dt=0.01 の比較では、事前基準 0.002 に対し
差が [0.00244, 0.00247, 0.00249] となり、refine の項目が不合格だった。
原因は2次中心差分の分散誤差による有効拡散係数 D_eff = 1 + dx^2/12
（dx=0.2 で +0.00333、dx=0.1 で +0.00083、差 0.00250）である。
許容幅は変えず（0.002 と 0.006 のまま）、さらに半分に細分化した
dx=0.05, dt=0.005 と dx=0.1, dt=0.01 の差を、原因の切り分けとして調べる。
この比較は事前基準の合否を変えない（事前基準の総合判定は不合格で、終了コードは 1）。
なお初回実行（0.2 -> 0.1）の差もそのまま出力に残す。
"""
import json
import math
import pathlib
import platform
import time

import numpy as np
from scipy.linalg import solve_banded

OUT_DIR = pathlib.Path(__file__).resolve().parent


def make_cn_matrices(n, dx, dt):
    """ノイマン境界条件つき 1D 拡散の Crank-Nicolson 行列 (I - r*L) を banded で返す。"""
    r = 0.5 * dt / (dx * dx)
    ab = np.zeros((3, n))
    ab[1, :] = 1.0 + 2.0 * r
    ab[0, 1:] = -r
    ab[2, :-1] = -r
    ab[0, 1] = -2.0 * r
    ab[2, -2] = -2.0 * r
    return r, ab


def apply_rhs(u, r):
    out = (1.0 - 2.0 * r) * u
    out[1:-1] += r * (u[:-2] + u[2:])
    out[0] += 2.0 * r * u[1]
    out[-1] += 2.0 * r * u[-2]
    return out


def front_position(x, u, level=0.5):
    """u が level を下向きにまたぐ最初の位置を線形補間で返す。"""
    idx = np.where((u[:-1] >= level) & (u[1:] < level))[0]
    if len(idx) == 0:
        return float("nan")
    i = int(idx[0])
    du = u[i] - u[i + 1]
    if du == 0.0:
        return float(x[i])
    frac = (u[i] - level) / du
    return float(x[i] + frac * (x[i + 1] - x[i]))


def solve_rd(x_max, dx, dt, t_end, u0_fn, f_fn, record_times=()):
    """半陰解法（拡散：Crank-Nicolson、反応：Heun 予測子-修正子）で解く。"""
    n = int(round(x_max / dx)) + 1
    x = np.linspace(0.0, x_max, n)
    u = u0_fn(x).astype(np.float64)
    r, ab = make_cn_matrices(n, dx, dt)
    n_steps = int(round(t_end / dt))
    rec_set = {int(round(t / dt)): t for t in record_times}
    snapshots = {}
    if 0 in rec_set:
        snapshots[0.0] = u.copy()
    front_ts = [0.0]
    front_xs = [front_position(x, u)]
    stride = int(round(1.0 / dt))

    for step in range(1, n_steps + 1):
        rhs_diff = apply_rhs(u, r)
        f0 = f_fn(u)
        u_star = solve_banded((1, 1), ab, rhs_diff + dt * f0, overwrite_ab=False, overwrite_b=True)
        f1 = f_fn(u_star)
        u = solve_banded((1, 1), ab, rhs_diff + 0.5 * dt * (f0 + f1), overwrite_ab=False, overwrite_b=True)
        if step in rec_set:
            snapshots[rec_set[step]] = u.copy()
        if step % stride == 0:
            front_ts.append(step * dt)
            front_xs.append(front_position(x, u))
    return x, u, np.array(front_ts), np.array(front_xs), snapshots


def interval_speed(ts, xs, t1, t2):
    x1 = float(np.interp(t1, ts, xs))
    x2 = float(np.interp(t2, ts, xs))
    return (x2 - x1) / (t2 - t1)


def main():
    t0 = time.perf_counter()
    f_kpp = lambda u: u * (1.0 - u)
    u0_compact = lambda x: np.where(x <= 10.0, 1.0, 0.0)
    intervals = ((40.0, 80.0), (80.0, 120.0), (120.0, 160.0))
    mids = (60.0, 100.0, 140.0)
    bramson_mid = [2.0 - 1.5 / m for m in mids]

    # 1. 初回格子 dx=0.2, dt=0.02
    x_c, _, ts_c, xs_c, _ = solve_rd(420.0, 0.2, 0.02, 160.0, u0_compact, f_kpp)
    speeds_02 = [interval_speed(ts_c, xs_c, a, b) for a, b in intervals]

    # 2. 中間格子 dx=0.1, dt=0.01（図用スナップショットもここで取る）
    x_b, _, ts_b, xs_b, snaps_b = solve_rd(
        420.0, 0.1, 0.01, 160.0, u0_compact, f_kpp,
        record_times=(0.0, 10.0, 20.0, 40.0, 60.0, 80.0),
    )
    speeds_01 = [interval_speed(ts_b, xs_b, a, b) for a, b in intervals]
    diffs_02_01 = [abs(a - b) for a, b in zip(speeds_02, speeds_01)]

    # 3. 追加細分化格子 dx=0.05, dt=0.005（領域は t=160 の前線位置 ~320 + 余裕 = 380）
    _, _, ts_f, xs_f, _ = solve_rd(380.0, 0.05, 0.005, 160.0, u0_compact, f_kpp)
    speeds_005 = [interval_speed(ts_f, xs_f, a, b) for a, b in intervals]
    diffs_01_005 = [abs(a - b) for a, b in zip(speeds_01, speeds_005)]

    # 4. 双安定型 a=0.25
    a_bi = 0.25
    kappa_bi = 1.0 / math.sqrt(2.0)
    c_bi_exact = (1.0 - 2.0 * a_bi) / math.sqrt(2.0)
    f_bi = lambda u: u * (1.0 - u) * (u - a_bi)
    u0_bi = lambda x: 1.0 / (1.0 + np.exp(kappa_bi * (x - 20.0)))
    x_bi, u_bi_end, ts_bi, xs_bi, _ = solve_rd(120.0, 0.2, 0.02, 100.0, u0_bi, f_bi)
    u_bi_exact_end = 1.0 / (1.0 + np.exp(kappa_bi * (x_bi - 20.0 - c_bi_exact * 100.0)))
    bi_linf_err = float(np.max(np.abs(u_bi_end - u_bi_exact_end)))
    bi_speed = interval_speed(ts_bi, xs_bi, 40.0, 80.0)

    # 5. 負の対照: 裾 exp(-0.5*(x-10))
    lam_nc = 0.5
    c_nc_exact = lam_nc + 1.0 / lam_nc
    u0_nc = lambda x: np.minimum(1.0, np.exp(-lam_nc * (x - 10.0)))
    _, _, ts_nc, xs_nc, _ = solve_rd(500.0, 0.2, 0.02, 160.0, u0_nc, f_kpp)
    nc_speed = interval_speed(ts_nc, xs_nc, 80.0, 140.0)

    # 判定（事前基準の許容幅を変更せず適用）
    pass_bramson = all(abs(s - target) <= 0.006 for s, target in zip(speeds_01, bramson_mid))
    pass_refine_initial = all(d <= 0.002 for d in diffs_02_01)  # 初回の記録（False のはず）
    pass_refine_fine = all(d <= 0.002 for d in diffs_01_005)
    pass_bistable = (abs(bi_speed - c_bi_exact) <= 0.002) and (bi_linf_err <= 0.005)
    pass_negctrl = (abs(nc_speed - c_nc_exact) <= 0.01) and (nc_speed >= 2.3)
    # 事前基準の総合判定は、事前に決めた格子の比較（0.2 と 0.1）を使う。
    # 後から足した 0.1 と 0.05 の比較は、原因の切り分けとして別の項目に出す。
    passed = pass_bramson and pass_refine_initial and pass_bistable and pass_negctrl
    passed_posthoc = pass_bramson and pass_refine_fine and pass_bistable and pass_negctrl

    elapsed = time.perf_counter() - t0
    result = dict(
        passed_preregistered=bool(passed),
        passed_with_posthoc_refine=bool(passed_posthoc),
        checks=dict(
            bramson_01=bool(pass_bramson),
            refine_initial_02_01=bool(pass_refine_initial),
            refine_fine_01_005=bool(pass_refine_fine),
            bistable=bool(pass_bistable),
            negctrl=bool(pass_negctrl),
        ),
        bramson_mid=bramson_mid,
        kpp_02=dict(dx=0.2, dt=0.02, speeds=speeds_02),
        kpp_01=dict(dx=0.1, dt=0.01, speeds=speeds_01, diffs_from_02=diffs_02_01),
        kpp_005=dict(dx=0.05, dt=0.005, speeds=speeds_005, diffs_from_01=diffs_01_005),
        bistable=dict(a=a_bi, exact_speed=c_bi_exact, measured_speed=bi_speed, linf_err_t100=bi_linf_err),
        negctrl=dict(lam=lam_nc, exact_speed=c_nc_exact, measured_speed=nc_speed),
        versions=dict(python=platform.python_version(), numpy=np.__version__),
        elapsed_sec=round(elapsed, 2),
    )

    np.savez(
        OUT_DIR / "ch02_plot_data.npz",
        x_b=x_b,
        snap_times=np.array(sorted(snaps_b.keys())),
        snaps=np.array([snaps_b[t] for t in sorted(snaps_b.keys())]),
        ts_b=ts_b,
        xs_b=xs_b,
        ts_nc=ts_nc,
        xs_nc=xs_nc,
    )
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()
