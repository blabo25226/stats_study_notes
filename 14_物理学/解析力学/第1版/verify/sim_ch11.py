"""第11章の数値実験（図 figs/ch11_num.pdf）と、演習 D1 の解答の例。乱数は使わない。

使い方: python verify/sim_ch11.py   （合否の基準を外れたら AssertionError で非0終了）

系: 同じ水平な軸に取り付けた2つの振り子を、ねじればねでつなぐ。m l^2 = 1、g/l = 1 となる単位で
    H = (p1^2 + p2^2)/2 + (1 - cos q1) + (1 - cos q2) + (c/2)(q1 - q2)^2,  c = 0.3
    初めの状態は z0 = (1.5, 0, 0, 0)（1つ目を 1.5 rad = 86 度に傾けて静かに放す。並べ方は (q1, q2, p1, p2)）。
方法: 速度ベレ法 dt = 0.1 と、4次ルンゲ・クッタ法 dt = 0.4。力の計算の回数を、時間 0.4 あたり4回にそろえた。

比べる理論値と、結果を見る前に決めた基準
(I) 1歩の写像のヤコビ行列 M の、M^T J M - J の成分の絶対値の最大（ずれ）。理論: 速度ベレ法は 0。
      ルンゲ・クッタ法は、正しい流れ（ずれ 0）との差が dt^5 なので、dt^5 以上の速さで 0 に近づく
      I1 速度ベレ法のずれが、dt = 0.4, 0.2, 0.1, 0.05 のどれでも 1e-14 以下
      I2 ルンゲ・クッタ法のずれの次数（dt を半分にしたときの log2 の比）が、0.2 -> 0.1 と 0.1 -> 0.05 で 4.7 以上 6.3 以下
(II) t = 200 までの写像のヤコビ行列 M のずれを、M の成分の絶対値の最大の2乗で割った値
      II1 速度ベレ法で 1e-12 以下（丸め誤差だけ）
      II2 ルンゲ・クッタ法で、速度ベレ法の 1e6 倍以上
(III) 閉曲線 C: (q1, p1) = (1.5 + 0.3 cos a, 0.3 sin a), q2 = p2 = 0 を t = 40 まで流す。A_a は、(q_a, p_a) の平面に写した影の、
      向きの付いた面積（右回りを正とする ∮ p_a dq_a）。理論: A_1 + A_2 は一定（演習 11.11 で証明する）
      III1 速度ベレ法で、A_1 + A_2 の相対変化が 1e-6 以下（40000 点の折れ線）
      III2 A_1 だけなら、初めの値の 20 % 以上変わる
(IV) 使えなくなる条件: 正準変換であることは、答えが正しいことを意味しない
      IV1 t = 40 での、高い精度の解（DOP853、許容誤差 1e-12）からのずれが、速度ベレ法で 1e-3 以上ある
(V) t = 4000 まで解き、エネルギーのずれ |H - H(0)| の、初めの 1/10 と終わりの 1/10 での最大を比べる
      V1 速度ベレ法で、終わりの最大が、初めの最大の 1.2 倍以下
      V2 ルンゲ・クッタ法で、終わりの最大が、初めの最大の 5 倍以上
(VI) 演習 D1: 1自由度の振り子 H = p^2/2 + 1 - cos q、(q, p) = (1.5, 0)、t = 200 まで。H と
      H* = H + dt^2 (p^2 U''/12 - U'^2/24) の、速度ベレ法に沿った変動の幅
      VI1 dt = 0.2, 0.1, 0.05 で、H の幅の次数が 2 +- 0.1、H* の幅の次数が 4 +- 0.2
(VII) 演習 D1(d) の実験案の準備（合否の基準ではなく、後から加えた確認）: dt = 1 で (q, p) = (pi - 1e-3, 0) から 1e6 歩進め、
      q = 1 を中心とする幅 1e-3 の区間に入る p > 0 の点を、q を 2 pi で割った余りで見た場合と、そのままの q で見た場合で数える
      （点の数は環境によって少し変わりうるので、およその数だけを確かめる。p の広がりは測らない）
"""
import math
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy
from scipy.integrate import solve_ivp

FIGS = pathlib.Path(__file__).resolve().parent.parent / "figs"
BLUE, ORANGE, GREEN, RED, GRAY = "#1F4E79", "#B35C00", "#2E6B30", "#A12A2A", "#555555"
C = 0.3
Z0 = np.array([1.5, 0.0, 0.0, 0.0])
J = np.block([[np.zeros((2, 2)), np.eye(2)], [-np.eye(2), np.zeros((2, 2))]])


def near(a, b, tol, what):
    assert abs(a - b) <= tol, f"{what}: {a} != {b} (許容 {tol})"


def dU(q):
    d = C * (q[0] - q[1])
    return np.array([np.sin(q[0]) + d, np.sin(q[1]) - d])


def hess(q):
    return np.array([[math.cos(q[0]) + C, -C], [-C, math.cos(q[1]) + C]])


def energy(z):
    return (z[2]**2 + z[3]**2) / 2 + 2 - np.cos(z[0]) - np.cos(z[1]) + C / 2 * (z[0] - z[1])**2


def field(z):
    return np.concatenate([z[2:], -dU(z[:2])])


def dfield(z):
    return np.block([[np.zeros((2, 2)), np.eye(2)], [-hess(z[:2]), np.zeros((2, 2))]])


def verlet(z, h):
    p = z[2:] - h / 2 * dU(z[:2])
    q = z[:2] + h * p
    return np.concatenate([q, p - h / 2 * dU(q)])


def rk4(z, h):
    a = field(z); b = field(z + h / 2 * a); c = field(z + h / 2 * b); d = field(z + h * c)
    return z + h / 6 * (a + 2 * b + 2 * c + d)


def verlet_t(z, h):
    """1歩と、そのヤコビ行列"""
    I, O = np.eye(2), np.zeros((2, 2))
    p = z[2:] - h / 2 * dU(z[:2])
    q = z[:2] + h * p
    k1 = np.block([[I, O], [-h / 2 * hess(z[:2]), I]])
    k2 = np.block([[I, O], [-h / 2 * hess(q), I]])
    drift = np.block([[I, h * I], [O, I]])
    return np.concatenate([q, p - h / 2 * dU(q)]), k2 @ drift @ k1


def rk4_t(z, h):
    I = np.eye(4)
    a = field(z); A = dfield(z)
    b = field(z + h / 2 * a); B = dfield(z + h / 2 * a) @ (I + h / 2 * A)
    c = field(z + h / 2 * b); Cc = dfield(z + h / 2 * b) @ (I + h / 2 * B)
    d = field(z + h * c); D = dfield(z + h * c) @ (I + h * Cc)
    return z + h / 6 * (a + 2 * b + 2 * c + d), I + h / 6 * (A + 2 * B + 2 * Cc + D)


def defect(M):
    return float(np.abs(M.T @ J @ M - J).max())


def part1():
    # ヤコビ行列の式を、中心差分と比べる
    for step, tan in ((verlet, verlet_t), (rk4, rk4_t)):
        z = np.array([1.1, -0.4, 0.3, 0.7])
        num = np.array([(step(z + 1e-6 * e, 0.4) - step(z - 1e-6 * e, 0.4)) / 2e-6 for e in np.eye(4)]).T
        assert np.abs(num - tan(z, 0.4)[1]).max() < 1e-8
    hs = (0.4, 0.2, 0.1, 0.05)
    z = np.array([1.1, -0.4, 0.3, 0.7])
    dv = [defect(verlet_t(z, h)[1]) for h in hs]
    dr = [defect(rk4_t(z, h)[1]) for h in hs]
    order = [math.log2(a / b) for a, b in zip(dr, dr[1:])]
    print("(I) 1歩のずれ 速度ベレ法", ["%.1e" % x for x in dv], " ルンゲ・クッタ法", ["%.2e" % x for x in dr],
          " 次数", ["%.2f" % x for x in order])
    assert max(dv) <= 1e-14, "I1"
    assert all(4.7 <= o <= 6.3 for o in order[1:]), "I2"
    return dr, order


def part2():
    out = {}
    for name, step, h, n in (("VV", verlet_t, 0.1, 2000), ("RK", rk4_t, 0.4, 500)):
        z, M = Z0.copy(), np.eye(4)
        ts, ds, vol = [], [], []
        for i in range(n):
            z, S = step(z, h)
            M = S @ M
            ts.append((i + 1) * h); ds.append(defect(M) / np.abs(M).max()**2); vol.append(np.linalg.det(M))
        out[name] = (np.array(ts), np.array(ds), np.abs(M).max(), defect(M), vol[-1])
    v, r = out["VV"], out["RK"]
    print(f"(II) t=200: 相対のずれ 速度ベレ法 {v[1].max():.1e}（最大）、ルンゲ・クッタ法 {r[1][-1]:.1e}（最後）、"
          f"ずれそのもの {v[3]:.1e} と {r[3]:.2e}、|M| の最大 {v[2]:.1f} と {r[2]:.1f}、det M - 1 = {v[4] - 1:.1e} と {r[4] - 1:.2e}")
    assert v[1].max() <= 1e-12, "II1"
    assert r[1][-1] >= 1e6 * v[1][-1], "II2"
    return out


def area(q, p):
    """∮ p dq（折れ線。右回りが正になるように、曲線を右回りにたどる）"""
    return float(np.sum((p + np.roll(p, -1)) / 2 * (np.roll(q, -1) - q)))


def part3():
    a = -2 * math.pi * np.arange(40000) / 40000
    z = np.array([1.5 + 0.3 * np.cos(a), 0 * a, 0.3 * np.sin(a), 0 * a])
    w = z.copy(); z0 = z.copy()
    t, A1, A2 = [0.0], [area(z[0], z[2])], [area(z[1], z[3])]
    R = [A1[0] + A2[0]]; tr = [0.0]
    for i in range(400):
        z = verlet(z, 0.1)
        if (i + 1) % 2 == 0:
            t.append((i + 1) * 0.1); A1.append(area(z[0], z[2])); A2.append(area(z[1], z[3]))
    for i in range(100):
        w = rk4(w, 0.4)
        tr.append((i + 1) * 0.4); R.append(area(w[0], w[2]) + area(w[1], w[3]))
    A1, A2, R = map(np.array, (A1, A2, R))
    s = A1 + A2
    c = z0[:, ::2].copy(); half = 0.0  # 点を半分にした折れ線。誤差は4倍になるはず（折れ線で表したための誤差は、点の間隔の2乗に比例する）
    for i in range(400):
        c = verlet(c, 0.1)
        if (i + 1) % 2 == 0:
            half = max(half, abs((area(c[0], c[2]) + area(c[1], c[3])) / area(z0[0, ::2], z0[2, ::2]) - 1))
    ratio = half / np.abs(s / s[0] - 1).max()
    print(f"(III) 点を半分にしたときの、和の相対変化の比 {ratio:.2f}")
    near(ratio, 4, 0.1, "III 折れ線の誤差")
    print(f"(III) 初めの面積 {s[0]:.4f}（0.09 pi = {0.09 * math.pi:.4f}）、和の相対変化 {np.abs(s / s[0] - 1).max():.1e}、"
          f"A1 の範囲 {A1.min():.3f}..{A1.max():.3f}、A2 の範囲 {A2.min():.3f}..{A2.max():.3f}、"
          f"ルンゲ・クッタ法の和の相対変化（t=40） {R[-1] / R[0] - 1:.2e}")
    assert np.abs(s / s[0] - 1).max() <= 1e-6, "III1"
    assert np.abs(A1 / A1[0] - 1).max() >= 0.2, "III2"
    return np.array(t), A1, A2, R


def part4():
    ref = solve_ivp(lambda t, z: field(z), (0, 40), Z0, method="DOP853", rtol=1e-12, atol=1e-12).y[:, -1]
    a, b = Z0.copy(), Z0.copy()
    for _ in range(400):
        a = verlet(a, 0.1)
    for _ in range(100):
        b = rk4(b, 0.4)
    ea, eb = np.abs(a - ref).max(), np.abs(b - ref).max()
    print(f"(IV) t=40 の成分の誤差の最大: 速度ベレ法 {ea:.3f}、ルンゲ・クッタ法 {eb:.3f}")
    assert ea >= 1e-3, "IV1"
    return ea, eb


def part5():
    out = {}
    for name, step, h in (("VV", verlet, 0.1), ("RK", rk4, 0.4)):
        n = int(round(4000 / h))
        z, e = Z0.copy(), np.empty(n)
        e0 = energy(z)
        for i in range(n):
            z = step(z, h)
            e[i] = energy(z) - e0
        k = n // 10
        out[name] = (np.abs(e[:k]).max(), np.abs(e[-k:]).max(), e[-1])
        print(f"(V) {name}: |H - H(0)| の最大 初めの1/10 {out[name][0]:.2e}、終わりの1/10 {out[name][1]:.2e}、最後の値 {e[-1]:.2e}（H(0)={e0:.4f}）")
    assert out["VV"][1] <= 1.2 * out["VV"][0], "V1"
    assert out["RK"][1] >= 5 * out["RK"][0], "V2"
    return out


def part6():
    W = []
    for h in (0.2, 0.1, 0.05):
        q, p = 1.5, 0.0
        H, S = [], []
        for _ in range(int(round(200 / h))):
            p -= h / 2 * math.sin(q); q += h * p; p -= h / 2 * math.sin(q)
            e = p * p / 2 + 1 - math.cos(q)
            H.append(e); S.append(e + h * h * (p * p * math.cos(q) / 12 - math.sin(q)**2 / 24))
        W.append((max(H) - min(H), max(S) - min(S)))
    oh = [math.log2(a[0] / b[0]) for a, b in zip(W, W[1:])]
    os_ = [math.log2(a[1] / b[1]) for a, b in zip(W, W[1:])]
    print("(VI) 変動の幅 (H, H*):", ["(%.2e, %.2e)" % w for w in W], " 次数", ["%.2f" % x for x in oh], ["%.2f" % x for x in os_])
    assert all(abs(x - 2) <= 0.1 for x in oh) and all(abs(x - 4) <= 0.2 for x in os_), "VI1"
    return W


def part7():
    q, p, raw, mod = math.pi - 1e-3, 0.0, 0, 0
    for _ in range(10**6):
        p -= 0.5 * math.sin(q); q += p; p -= 0.5 * math.sin(q)
        if p > 0:
            raw += abs(q - 1) < 5e-4
            mod += abs(math.remainder(q - 1, 2 * math.pi)) < 5e-4
    print(f"(VII) 区間に入る点の数: 余りをとると {mod}、そのままの q では {raw}")
    assert 20 <= mod <= 45 and raw == 0, "VII"


def published(r1, r2, r3, r4, r5, r6):
    """本文と解答に載せた数値との照合（合否の基準ではない。載せた桁まで合うことだけを見る）"""
    near(r1[0][0], 1.4e-4, 0.05e-4, "I dt=0.4"); near(r1[0][-1], 1.7e-9, 0.05e-9, "I dt=0.05")
    near(r2["RK"][1][-1], 6e-4, 0.5e-4, "II"); assert r2["VV"][1].max() <= 2e-15
    _, A1, A2, _ = r3
    near(A1[0], 0.283, 5e-4, "III 初めの面積"); assert abs(A1.min()) < 0.01 and A2.max() > 0.28
    assert np.abs((A1 + A2) / A1[0] - 1).max() <= 1.05e-8
    near(r4[0], 0.023, 5e-4, "IV 速度ベレ法"); near(r4[1], 0.022, 5e-4, "IV ルンゲ・クッタ法")
    near(r5["VV"][0], 3.9e-3, 5e-5, "V"); near(r5["VV"][1], 3.9e-3, 5e-5, "V")
    near(r5["RK"][0], 0.13, 5e-3, "V"); near(r5["RK"][1], 0.78, 5e-3, "V"); near(energy(Z0), 1.27, 5e-3, "V H(0)")
    near(-r5["RK"][2] / energy(Z0), 0.6, 0.05, "V 失われた割合")
    for w, a, b in zip(r6, (7.9e-3, 2.0e-3, 4.9e-4), (6.4e-5, 4.0e-6, 2.5e-7)):
        near(w[0], a, 0.02 * a, "VI H"); near(w[1], b, 0.02 * b, "VI H*")


def figure(p2, p3):
    plt.rcParams.update({"font.family": "Yu Gothic", "mathtext.fontset": "cm", "font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False})
    fig, ax = plt.subplots(1, 2, figsize=(7.4, 2.7))
    t, A1, A2, _ = p3
    ax[0].plot(t, A1, color=BLUE, lw=1.4); ax[0].plot(t, A2, color=ORANGE, lw=1.4)
    ax[0].plot(t, A1 + A2, color=GREEN, lw=2)
    ax[0].axhline(0, color=GRAY, lw=0.6)
    ax[0].text(0.6, 0.30, "$A_1+A_2$", color=GREEN); ax[0].text(0.6, 0.20, "$A_1$", color=BLUE); ax[0].text(0.6, 0.05, "$A_2$", color=ORANGE)
    ax[0].set_ylim(-0.02, 0.33)
    ax[0].set(xlabel="$t$", ylabel="向きの付いた面積")
    v, r = p2["VV"], p2["RK"]
    ax[1].semilogy(v[0], np.maximum(v[1], 1e-18), color=BLUE, lw=1)
    ax[1].semilogy(r[0], r[1], color=ORANGE, lw=1.4)
    ax[1].set(xlabel="$t$", ylabel="ずれ（$\\|M\\|^2$ で割った値）", ylim=(1e-18, 1))
    ax[1].text(100, 1.2e-2, "ルンゲ・クッタ法（$\\Delta t=0.4$）", color=ORANGE, ha="center")
    ax[1].text(100, 3e-14, "速度ベレ法（$\\Delta t=0.1$）", color=BLUE, ha="center")
    return fig, ax


if __name__ == "__main__":
    print("numpy", np.__version__, "scipy", scipy.__version__)
    r1 = part1(); r2 = part2(); r3 = part3(); r4 = part4(); r5 = part5(); r6 = part6(); part7()
    published(r1, r2, r3, r4, r5, r6)
    fig, ax = figure(r2, r3)
    fig.tight_layout(w_pad=2)
    FIGS.mkdir(exist_ok=True)
    fig.savefig(FIGS / "ch11_num.pdf")
    print("すべて合格")
