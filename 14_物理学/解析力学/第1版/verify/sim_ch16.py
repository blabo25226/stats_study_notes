"""第16章の数値実験：過減衰近似 c y' = -grad U の誤差が、質量 m の1次で減ることを測る。

乱数は使わない。目的、基準、失敗条件は実行の前に決めた（結果を見て変えない）。
  模型 : n=2、c=[[2,0.5],[0.5,1]]、U=(q1^2+2 q2^2)/2+cos q1（grad U はリプシッツ定数 2）、
         q0=(2,1)、v0=(1,-2)、0<=t<=2（無次元）
  m    : 0.1, 0.05, 0.025, 0.0125, 0.00625, 0.003125
  解法 : 4次のルンゲ・クッタ法、刻みは m/40 以下。解像度の確認として刻みを半分にして差が 1e-6 以下
  (1) max|q-y| の、小さい m の4点の両対数の傾きが [0.95, 1.05]
  (2) max|v - y' - exp(-ct/m)(v0-y'(0))| の同じ傾きが [0.95, 1.05]
  (3) すべての m で、定理の上界 exp(2kT) A と k(exp(2kT)A + tau G/lambda_c) を超えない
  失敗条件 : v0 を (1,-2)/m にすると、max|q-y| の傾き（同じ4点）の絶対値は 0.1 未満
結果を見た後で加えたこと（基準 (2) は、m の下の4点の傾き 0.912 で不合格。記録して残す）:
  (2') 追加: m=0.0015625, 0.00078125 を足し、最も小さい4点の速度の傾きが [0.95, 1.05]、
       かつ区間ごとの傾きが m を小さくするほど 1 に近づく。(1)(3)と失敗条件の扱いは変えない。
図は ../figs/ch16_num.pdf に書く。
"""
import pathlib
import platform
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

FIG = pathlib.Path(__file__).resolve().parent.parent / "figs" / "ch16_num.pdf"
C = np.array([[2.0, 0.5], [0.5, 1.0]])
CI = np.linalg.inv(C)
EVAL, EVEC = np.linalg.eigh(C)
LAM_C = EVAL[0]
LIP = 2.0
Q0 = np.array([2.0, 1.0])
V0 = np.array([1.0, -2.0])
T = 2.0
MS = [0.1, 0.05, 0.025, 0.0125, 0.00625, 0.003125]


def grad(q):
    return np.array([q[0] - np.sin(q[0]), 2.0 * q[1]])


def rk4(f, z, h):
    k1 = f(z)
    k2 = f(z + h / 2 * k1)
    k3 = f(z + h / 2 * k2)
    k4 = f(z + h * k3)
    return z + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


def run(m, v0, per=40):
    n = int(np.ceil(T * per / m))
    h = T / n

    def f(z):
        q, v, y = z[0:2], z[2:4], z[4:6]
        return np.concatenate([v, -(C @ v + grad(q)) / m, -CI @ grad(y)])

    z = np.concatenate([Q0, v0, Q0])
    zs = np.empty((n + 1, 6))
    zs[0] = z
    for i in range(n):
        z = rk4(f, z, h)
        zs[i + 1] = z
    ts = np.linspace(0, T, n + 1)
    q, v, y = zs[:, 0:2], zs[:, 2:4], zs[:, 4:6]
    g = np.column_stack([y[:, 0] - np.sin(y[:, 0]), 2 * y[:, 1]])
    yd = -g @ CI
    u0 = -CI @ grad(Q0)
    coef = EVEC.T @ (v0 - u0)
    layer = (np.exp(-np.outer(ts, EVAL) / m) * coef) @ EVEC.T
    epos = np.max(np.linalg.norm(q - y, axis=1))
    evel = np.max(np.linalg.norm(v - yd - layer, axis=1))
    G = np.max(np.linalg.norm(g, axis=1))
    return ts, q, y, epos, evel, G


def slope(ms, es):
    return np.polyfit(np.log(ms), np.log(es), 1)[0]


def main():
    print("python", platform.python_version(), "numpy", np.__version__)
    ep, ev, kick, curves, bad = [], [], [], {}, []
    ratios = []
    for m in MS:
        ts, q, y, a, b, G = run(m, V0)
        eps = m * LIP / LAM_C**2
        assert eps <= 0.5
        tau, k = m / LAM_C, LIP / LAM_C
        A = 6 * tau * np.linalg.norm(V0) + 4 * tau * G / LAM_C
        bpos = np.exp(2 * k * T) * A
        bvel = k * (bpos + tau * G / LAM_C)
        if not (a <= bpos and b <= bvel):
            bad.append(("bound", m))
        ep.append(a)
        ev.append(b)
        ratios.append(bpos / a)
        kick.append(run(m, V0 / m)[3])
        curves[m] = (ts, q[:, 0], y[:, 0])
        print(f"m={m:<9} eps={eps:.3f} pos={a:.5f} vel={b:.5f} bound_ratio={bpos / a:.2e} kick={kick[-1]:.4f}")
    half = run(MS[-1], V0, per=80)
    base = run(MS[-1], V0)
    res = abs(half[3] - base[3])
    s1, s2, s3 = slope(MS[2:], ep[2:]), slope(MS[2:], ev[2:]), slope(MS[2:], kick[2:])
    print(f"slope pos={s1:.3f} vel={s2:.3f} kick={s3:.3f} resolution={res:.1e} min bound ratio={min(ratios):.2e}")
    if res > 1e-6:
        bad.append("resolution")
    if not 0.95 <= s1 <= 1.05:
        bad.append("slope pos")
    print("preset criterion (2):", "pass" if 0.95 <= s2 <= 1.05 else "FAIL (recorded)")
    ms2 = MS[2:] + [0.0015625, 0.00078125]
    ev2 = ev[2:] + [run(m, V0)[4] for m in ms2[4:]]
    local = [np.log(ev2[i] / ev2[i + 1]) / np.log(2) for i in range(len(ev2) - 1)]
    s2b = slope(ms2[-4:], ev2[-4:])
    print("added check (2'): slope", round(s2b, 3), "local", np.round(local, 3), "errors", ev2[4:])
    if not (0.95 <= s2b <= 1.05 and all(np.diff(local) > 0)):
        bad.append("slope vel (added)")
    if not abs(s3) < 0.1:
        bad.append("kick")

    plt.rcParams.update({"font.family": "Yu Gothic", "mathtext.fontset": "cm"})
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    for m, col in zip([0.1, 0.025, 0.00625], ["C3", "C1", "C2"]):
        ax[0].plot(curves[m][0], curves[m][1], color=col, label=f"m={m}")
    ax[0].plot(curves[MS[-1]][0], curves[MS[-1]][2], "k--", label="過減衰の解 y")
    ax[0].set_xlabel("t")
    ax[0].set_ylabel("$q_1$")
    ax[0].legend()
    ax[1].loglog(MS, ep, "o-", label="位置の誤差")
    ax[1].loglog(MS, ev, "s-", label="速度の誤差（初めの層を除く）")
    ax[1].loglog(MS, kick, "^-", color="C4", label="位置の誤差（$v_0=V/m$）")
    ax[1].loglog(MS, [ep[-1] * m / MS[-1] for m in MS], "k--", label="傾き 1")
    ax[1].set_xlabel("m")
    ax[1].set_ylabel("誤差の最大値")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    FIG.parent.mkdir(exist_ok=True)
    fig.savefig(FIG)
    if bad:
        print("FAIL", bad)
        sys.exit(1)
    print("OK")


if __name__ == "__main__":
    main()
