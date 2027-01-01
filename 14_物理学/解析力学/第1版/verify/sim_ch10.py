"""第10章の数値実験（図 figs/ch10_cloud.pdf と figs/ch10_num.pdf）と、演習 D1 の解答の例。

使い方: python verify/sim_ch10.py   （合否の基準を外れたら AssertionError で非0終了）

系: 固くなるばね U = k q^2/2 + k3 q^4/4 を、長さ sqrt(k/k3)、時間 sqrt(m/k)、運動量 m sqrt(k/m) sqrt(k/k3) で測ると
    H = p^2/2 + q^2/2 + q^4/4。解は q = A cn(W t + u0 | mm)、p = -A W sn dn、W^2 = 1 + A^2、mm = A^2 / (2 (1 + A^2)) で、
    「正しい流れ」にはこの式（SciPy の ellipj, ellipkinc）を使う。
    初めの領域は、中心 (1.2, 0)、半径 0.4 の円板 A。初めの密度は、A の中で一様。

比べる理論値と、結果を見る前に決めた基準（乱数を使うのは (III) と (V)。種 SEED = 20261225）
(I) 正しい流れで、A の縁の 40000 点が作る多角形の面積を t = 0, 1, ..., 100 で測る。理論: 変わらない（リウヴィルの定理）
      I1 相対誤差の最大が 1e-5 以下
      I2 式の解と、DOP853（許容誤差 1e-12）で解いた解の差が、t = 30 で 1e-8 以下（200点）
(II) 数値解法の面積。t = 30 まで。速度ベレ法は刻み 0.1、陽的オイラー法は刻み 0.01
      理論: 速度ベレ法の1歩の行列式は 1。オイラー法は 1 + dt^2 U''(q)
      II1 速度ベレ法の面積の相対誤差が 1e-5 以下
      II2 オイラー法の面積の比が、行列式の積を A の上で積分した値（極座標のガウス求積）と、相対誤差 1e-4 以内で一致
      II3 （失敗条件）調和振動子、刻み 2.05 の速度ベレ法でも、多角形の面積は 1e-6 以内で変わらないが、|q| は 1e3 倍を超える（20歩）。
          面積を保つことは、計算が正しいことを意味しない。
          【結果を見た後の変更】初めは 100 歩、1e6 倍と決めていた。100 歩では |q| が 1e19 になり、多角形の面積は大きな数どうしの引き算で
          桁落ちして測れなかった（比 - 1 が 2e24）ので、歩数を 20、倍率を 1e3 に変えた
(III) 粗く見た分布。A から 10^6 点をとり、一辺 0.25 の升目に入る割合 P_c(t) を数える。
      位相について平均した分布 Pbar_c（同じ点の時刻を、それぞれの周期の中で一様にずらした 10 組の平均）との差 D(t) = sum |P_c - Pbar_c|
      III1 D(0) >= 1 で、D(400) <= 0.1
      III2 調和振動子（H = p^2/2 + q^2/2）では、t = 0, 1, ..., 400 のどれでも D >= 1
      III3 升目に分けない差 int |rho - rhobar| = 2 E[1 - f(E)]（f は、エネルギー E の軌道のうち A にある時間の割合）は、時刻によらない。
           その値が、D(t) の最大値以上である（升目の中で平均すると差は減るだけなので）。統計誤差の分 0.01 は許す
(IV) 箱の左半分に全部の粒子がそろう頻度。長さ 1 の箱の中を往復する N 個の粒子（速さ v_i = sqrt(素数) に比例、平均 1）。
      理論: そろう出来事の間隔の平均 = 2^N / (N vbar)（本文の式。L = 1）
      IV1 N = 2, 4, 6, 8, 10 で、時刻 T = 2^N * 4000 / N まで（出来事の数は約 4000 回）の頻度が、理論と 5 % 以内で一致。初めの位置は左半分
(V) 演習 D1: 時刻 t* で運動量を反転し、大きさ d の乱れ（各成分が独立な N(0, d^2)）を加えて、さらに t* 進める。点は 2*10^5 個
      V1 d = 0 なら、もとの点に 1e-6 以内で戻る（t* = 200）
      V2 d = 0.1、t* = 200 なら、A の中に戻る割合が 0.5 未満
      V3 粗いエントロピー S_c = -sum P_c log(P_c / 升目の面積) の、t = 0, 0.5, ..., 60 での増減を数える（基準なし。結果だけ書く）
near(...) は、本文に載せた丸めた値の確認で、合否の基準とは別である（計算の後に加えた）。
"""
import math
import pathlib
import platform
from concurrent.futures import ThreadPoolExecutor

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy
from scipy.integrate import solve_ivp
from scipy.special import ellipj, ellipk, ellipkinc

SEED = 20261225
FIGS = pathlib.Path(__file__).resolve().parent.parent / "figs"
BLUE, ORANGE, GREEN, RED, GRAY = "#1F4E79", "#B35C00", "#2E6B30", "#A12A2A", "#555555"
C0, R0 = 1.2, 0.4
CELL, LIM = 0.25, 4.0
AREA = math.pi * R0**2


def near(a, b, tol, what):
    assert abs(a - b) <= tol, f"{what}: {a} != {b} (許容 {tol})"


def elements(q, p):
    """振幅 A、速さ W、母数 mm、初めの位相 u0"""
    E = p * p / 2 + q * q / 2 + q**4 / 4
    A2 = np.sqrt(1 + 4 * E) - 1
    A, W, mm = np.sqrt(A2), np.sqrt(1 + A2), A2 / (2 * (1 + A2))
    u0 = ellipkinc(np.arccos(np.clip(q / A, -1, 1)), mm)
    return A, W, mm, np.where(p > 0, -u0, u0)


def place(el, t):
    A, W, mm, u0 = el
    sn, cn, dn, _ = ellipj((u0 + W * t) % (4 * ellipk(mm)), mm)
    return A * cn, -A * W * sn * dn


def exact(q, p, t):
    return place(elements(q, p), t)


def harmonic(q, p, t):
    c, s = math.cos(t), math.sin(t)
    return c * q + s * p, c * p - s * q


def shoelace(q, p):
    return -0.5 * float(np.sum(q * np.roll(p, -1) - p * np.roll(q, -1)))


def edge(n):
    a = -2 * math.pi * np.arange(n) / n
    return C0 + R0 * np.cos(a), R0 * np.sin(a)


def dU(q):
    return q + q**3


def verlet(q, p, dt, force):
    p = p - 0.5 * dt * force(q)
    q = q + dt * p
    return q, p - 0.5 * dt * force(q)


def part1():
    q0, p0 = edge(40000)
    el = elements(q0, p0)
    a0 = shoelace(q0, p0)
    err = max(abs(shoelace(*place(el, t)) / a0 - 1) for t in range(101))
    print(f"(I) 面積の相対誤差の最大（t <= 100）{err:.2e}")
    assert err <= 1e-5, "I1"
    assert err <= 5e-6, "本文：正しい流れの面積の変化"
    s = solve_ivp(lambda t, y: np.concatenate([y[200:], -dU(y[:200])]), (0, 30), np.concatenate([q0[::200], p0[::200]]),
                  method="DOP853", rtol=1e-12, atol=1e-12)
    e = np.concatenate(exact(q0[::200], p0[::200], 30.0))
    gap = np.abs(s.y[:, -1] - e).max()
    print(f"    DOP853 との差 {gap:.1e}")
    assert gap <= 1e-8, "I2"


def part2():
    T = 30.0
    n = 40000
    q0, p0 = edge(n)
    a0 = shoelace(q0, p0)
    # 速度ベレ法
    q, p, tv, av = q0, p0, [0], [1.0]
    for i in range(300):
        q, p = verlet(q, p, 0.1, dU)
        if (i + 1) % 10 == 0:
            tv.append((i + 1) * 0.1); av.append(shoelace(q, p) / a0)
    eq, ep = (float(np.abs(a - b).max()) for a, b in zip((q, p), exact(q0, p0, T)))
    print(f"(II) 速度ベレ法 dt=0.1: 面積の比 - 1 の最大 {np.abs(np.array(av) - 1).max():.1e}、q の誤差の最大 {eq:.4f}、p の誤差の最大 {ep:.4f}")
    assert np.abs(np.array(av) - 1).max() <= 1e-5, "II1"
    near(np.abs(np.array(av) - 1).max(), 4e-7, 0.5e-7, "本文：速度ベレ法の面積の変化")
    # オイラー法と、行列式の積の積分
    dt = 0.01
    x, w = np.polynomial.legendre.leggauss(40)
    r, wr = R0 * (x + 1) / 2, w * R0 / 2
    th = 2 * math.pi * np.arange(80) / 80
    rr, tt = np.meshgrid(r, th)
    qi, pi_ = C0 + rr * np.cos(tt), rr * np.sin(tt)
    weight = wr[None, :] * rr * (2 * math.pi / 80)
    J = np.ones_like(qi)
    q, p, te, ae, pe = q0, p0, [0], [1.0], [1.0]
    for i in range(3000):
        q, p = q + dt * p, p - dt * dU(q)
        J *= 1 + dt**2 * (1 + 3 * qi**2)
        qi, pi_ = qi + dt * pi_, pi_ - dt * dU(qi)
        if (i + 1) % 100 == 0:
            te.append((i + 1) * dt); ae.append(shoelace(q, p) / a0); pe.append(float((J * weight).sum()) / AREA)
    gap = np.abs(np.array(ae) / np.array(pe) - 1).max()
    print(f"    オイラー法 dt=0.01: t=30 の面積の比 {ae[-1]:.4f}、行列式からの値 {pe[-1]:.4f}、比の差の最大 {gap:.1e}")
    assert gap <= 1e-4, "II2"
    assert gap <= 1e-6, "本文：オイラー法の面積と、行列式からの値の相対誤差"
    near(ae[-1], 3.46, 0.005, "本文：オイラー法の面積の比")
    near(eq, 0.064, 0.0005, "本文：速度ベレ法の q の誤差"); near(ep, 0.16, 0.005, "本文：速度ベレ法の p の誤差")
    # 失敗条件
    q, p = q0, p0
    for i in range(20):
        q, p = verlet(q, p, 2.05, lambda x: x)
    gap = abs(shoelace(q, p) / a0 - 1)
    print(f"    調和振動子 dt=2.05 の速度ベレ法、20歩: 面積の比 - 1 = {gap:.1e}、|q| の最大の倍率 {np.abs(q).max() / np.abs(q0).max():.1e}")
    assert gap <= 1e-6 and np.abs(q).max() >= 1e3 * np.abs(q0).max(), "II3"
    assert gap <= 2e-7, "本文：面積は 2e-7 以内"
    near(np.abs(q).max() / np.abs(q0).max(), 7e3, 500, "本文：|q| の倍率")
    return (tv, av), (te, ae, pe)


def pmap(f, items):
    """NumPy と SciPy の計算は GIL を放すので、スレッドで並列にする"""
    with ThreadPoolExecutor(8) as ex:
        return list(ex.map(f, items))


def cells(q, p):
    h, _, _ = np.histogram2d(q, p, bins=int(round(2 * LIM / CELL)), range=[[-LIM, LIM]] * 2)
    assert h.sum() == len(q), "升目の外に点がある"
    return h / len(q)


def disc(n, rng):
    a, r = 2 * math.pi * rng.random(n), R0 * np.sqrt(rng.random(n))
    return C0 + r * np.cos(a), r * np.sin(a)


def part3(rng):
    q, p = disc(10**6, rng)
    el = elements(q, p)
    period = 4 * ellipk(el[2]) / el[1]
    shifts = [period * rng.random(len(q)) for _ in range(10)]
    bar = sum(pmap(lambda s: cells(*place(el, s)), shifts)) / 10
    r, th = np.hypot(q, p), np.arctan2(p, q)
    barh = np.zeros_like(bar)
    for _ in range(10):
        a = 2 * math.pi * rng.random(len(q))
        barh += cells(r * np.cos(a), r * np.sin(a)) / 10
    ts = np.unique(np.concatenate([np.arange(0, 40, 1.0), np.geomspace(40, 400, 40)]))
    D = np.array(pmap(lambda t: np.abs(cells(*place(el, t)) - bar).sum(), ts))
    Dh = np.array(pmap(lambda t: np.abs(cells(*harmonic(q, p, t)) - barh).sum(), np.arange(0, 401, 1.0)))
    # 細かい差: f(E) = 軌道のうち A にある時間の割合（位相を128等分して数える）
    sub = tuple(e[:20000] for e in el)
    per = period[:20000]
    f = np.mean([(np.hypot(a - C0, b) <= R0) for a, b in (place(sub, per * (k + 0.5) / 128) for k in range(128))], axis=0)
    fine = 2 * float(np.mean(1 - f))
    # 調和振動子の細かい差: 半径 r の円のうち A にある割合 g(r) は、余弦定理から求まる
    g = np.arccos(np.clip((r**2 + C0**2 - R0**2) / (2 * C0 * r), -1, 1)) / math.pi
    fineh = 2 * float(np.mean(1 - g))
    # 点の数が有限であるための D の大きさ: 各升目の割合の差を、分散 Pbar(1-Pbar)(1/n + 1/(10n)) の正規分布とみたときの平均
    noise = float(np.sqrt(2 / math.pi * bar * (1 - bar) * 1.1 / len(q)).sum())
    print(f"(III) D(0)={D[0]:.3f}, D(10)={D[ts == 10][0]:.3f}, D(100)={np.interp(100, ts, D):.3f}, D(400)={D[-1]:.3f}; "
          f"調和振動子の D の範囲 {Dh.min():.3f}..{Dh.max():.3f}; 細かい差 {fine:.3f}（調和振動子 {fineh:.3f}）; 点の数による誤差 {noise:.4f}")
    assert D[0] >= 1 and D[-1] <= 0.1, "III1"
    assert Dh.min() >= 1, "III2"
    assert D.max() <= fine + 0.01, "III3"
    assert Dh.max() <= fineh + 0.01, "本文：調和振動子でも、粗い差は細かい差以下"
    near(fineh, 1.82, 0.005, "本文 調和振動子の細かい差"); near(noise, 0.01, 0.005, "本文 点の数による誤差")
    near(D[0], 1.83, 0.006, "本文 D(0)"); near(D[-1], 0.018, 0.001, "本文 D(400)"); near(fine, 1.89, 0.005, "本文 細かい差")
    near(np.interp(100, ts, D), 0.13, 0.006, "本文 D(100)")
    near(Dh.min(), 1.73, 0.006, "本文 調和振動子の D の最小"); near(Dh.max(), 1.77, 0.006, "本文 調和振動子の D の最大")
    return ts, D, Dh, fine, cells(*place(el, 100.0)), bar


def part4():
    primes = np.array([2, 3, 5, 7, 11, 13, 17, 19, 23, 29])
    for N in (2, 4, 6, 8, 10):
        v = np.sqrt(primes[:N].astype(float)); v = v / v.mean()
        s = np.linspace(-0.4, 0.4, N)                  # 長さ 2 の輪の上の位置。|s| < 1/2 が箱の左半分
        T = 2**N * 4000 / N
        count, first, stay = 0, math.inf, 0.0
        for i in range(N):
            k = np.arange(1, int((s[i] + 0.5 + v[i] * T) / 2) + 1)
            t = (-0.5 - s[i] + 2 * k) / v[i]           # 粒子 i が左半分に入る時刻
            ok = np.ones(len(t), bool)
            for j in range(N):
                if j != i:
                    u = (s[j] + v[j] * t + 1) % 2 - 1
                    ok &= np.abs(u) < 0.5
            count += int(ok.sum())
            if ok.any():
                first = min(first, float(t[ok][0]))
        mean = T / count
        print(f"(IV) N={N}: 出来事 {count} 回、間隔の平均 {mean:.2f}（理論 {2**N / N:.2f}、比 {mean * N / 2**N:.3f}）、初めてそろい直した時刻 {first:.2f}")
        assert abs(mean * N / 2**N - 1) <= 0.05, "IV1"
        near(mean * N / 2**N, {2: 1.000, 4: 0.996, 6: 1.003, 8: 0.993, 10: 0.996}[N], 0.00051, f"本文：間隔の比 N={N}")


def part5(rng):
    q, p = disc(200000, rng)
    c0 = cells(q, p)
    inside = lambda a, b: float(np.mean(np.hypot(a - C0, b) <= R0))
    el = elements(q, p)
    rows = []
    for ts in (50, 200, 800):
        a, b = place(el, float(ts))
        for d in (0.0, 1e-4, 1e-3, 1e-2, 1e-1):
            x, y = a + d * rng.normal(size=len(a)), -b + d * rng.normal(size=len(a))
            x, y = exact(x, y, float(ts))
            y = -y
            gap = float(np.hypot(x - q, y - p).max())
            rows.append((ts, d, inside(x, y), float(np.abs(cells(x, y) - c0).sum()), gap))
            print(f"(V) t*={ts}, d={d}: A に戻る割合 {rows[-1][2]:.3f}、粗い差 {rows[-1][3]:.3f}、ずれの最大 {gap:.1e}")
    get = {(r[0], r[1]): r for r in rows}
    for key, a, b in (((50, 0.01), 0.53, 0.68), ((200, 0.01), 0.17, 1.54), ((800, 0.01), 0.06, 1.83), ((50, 0.001), 0.94, 0.02),
                      ((200, 0.001), 0.78, 0.22), ((800, 0.001), 0.38, 1.02), ((50, 0.0001), 0.99, 0.001), ((200, 0.0001), 0.98, 0.004),
                      ((800, 0.0001), 0.91, 0.045)):
        near(get[key][2], a, 0.0051, f"解答 D1 の割合 {key}（丸め）"); near(get[key][3], b, 0.0051, f"D1 の粗い差 {key}（本文にはない）")
    table = {50: (0.994, 0.944, 0.532, 0.071), 200: (0.978, 0.782, 0.167, 0.053), 800: (0.909, 0.383, 0.056, 0.053)}
    for ts, row in table.items():
        for d, a in zip((1e-4, 1e-3, 1e-2, 1e-1), row):
            near(get[ts, d][2], a, 0.00051, f"解答 D1 の表 ({ts}, {d})")
    near(max(get[ts, 0.0][4] for ts in table), 7e-9, 0.5e-9, "解答 D1 の乱れのないときのずれ")
    assert get[200, 0.0][4] <= 1e-6, "V1"
    assert get[200, 0.1][2] < 0.5, "V2"

    def coarse_entropy(t):
        h = cells(*place(el, float(t))); h = h[h > 0]
        return -float(np.sum(h * np.log(h / CELL**2)))

    S = np.array(pmap(coarse_entropy, np.arange(0, 60.5, 0.5)))
    d = np.diff(S)
    print(f"    粗いエントロピー: S(0)={S[0]:.3f}, S(60)={S[-1]:.3f}, log|A|={math.log(AREA):.3f}, 増えた歩 {int((d > 0).sum())}、"
          f"減った歩 {int((d < 0).sum())}、減り幅の最大 {-d.min():.3f}（t={0.5 * int(np.argmin(d)):.1f} の後）")
    near(S[0], -0.30, 0.005, "解答 S_c(0)"); near(S[-1], 2.23, 0.005, "解答 S_c(60)"); near(-d.min(), 0.11, 0.005, "解答 減り幅")
    near((d < 0).sum(), 39, 0, "解答 減った回数")
    return get, S


def figures(p2, p3):
    plt.rcParams.update({"font.family": "Yu Gothic", "mathtext.fontset": "cm", "font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False})
    ts, D, Dh, fine, coarse, bar = p3
    q0, p0 = edge(40000)
    fig, ax = plt.subplots(1, 4, figsize=(7.4, 2.7), sharey=True)
    X, Y = np.meshgrid(np.linspace(-2.2, 2.2, 300), np.linspace(-2.75, 2.75, 300))
    H = Y**2 / 2 + X**2 / 2 + X**4 / 4
    e = [a * a / 2 + a**4 / 4 for a in (0.75, 1.65)]
    for k, t in enumerate((0, 10, 100)):
        ax[k].contour(X, Y, H, levels=e, colors="#BBBBBB", linewidths=0.8, linestyles="solid")
        ax[k].fill(*exact(q0, p0, float(t)), color=BLUE, lw=0)
        ax[k].set_title(f"$t={t}$", fontsize=9)
    ax[3].imshow(coarse.T, origin="lower", extent=[-LIM, LIM, -LIM, LIM], cmap="Blues", interpolation="nearest")
    ax[3].set_title("$t=100$、粗く見た図", fontsize=9)
    for a in ax:
        a.set(xlim=(-2.2, 2.2), ylim=(-2.75, 2.75), aspect="equal", xticks=[-2, 0, 2], xlabel="$q$")
    ax[0].set(yticks=[-2, 0, 2], ylabel="$p$")
    fig.tight_layout(w_pad=0.6, rect=(0, 0.03, 1, 0.97))
    FIGS.mkdir(exist_ok=True)
    fig.savefig(FIGS / "ch10_cloud.pdf")

    fig, ax = plt.subplots(1, 2, figsize=(7.4, 2.6))
    (tv, av), (te, ae, pe) = p2
    ax[0].plot(te, pe, color=ORANGE, lw=1.4)
    ax[0].plot(te[::2], ae[::2], "o", color=ORANGE, ms=3.5)
    ax[0].plot(tv, av, "s", color=BLUE, ms=3)
    ax[0].axhline(1, color=GRAY, lw=0.7)
    ax[0].text(12.5, 2.35, "陽的オイラー法\n（刻み$0.01$）", color=ORANGE, ha="center")
    ax[0].text(21, 1.09, "速度ベレ法（刻み$0.1$）", color=BLUE, ha="center")
    ax[0].set(xlabel="$t$", ylabel="面積の、初めの値との比", ylim=(0.8, 3.7))
    ax[1].plot(ts[1:], D[1:], "-o", color=BLUE, ms=2.5, lw=1.2)
    th = np.arange(0, 401, 1.0)
    keep = np.unique(np.geomspace(1, 400, 60).astype(int))
    ax[1].plot(th[keep], Dh[keep], color=ORANGE, lw=1.2)
    ax[1].axhline(fine, color=RED, lw=1.2, ls="--")
    ax[1].set(xscale="log", yscale="log", xlabel="$t$", ylabel="ならした分布との差", ylim=(0.01, 4))
    ax[1].text(1.1, 2.25, "升目に分けない差（時刻によらない）", color=RED)
    ax[1].text(150, 1.02, "ばね（調和）", color=ORANGE, ha="center")
    ax[1].text(9, 0.13, "固くなるばね\n（粗く見た差）", color=BLUE, ha="center")
    fig.tight_layout(w_pad=2)
    fig.savefig(FIGS / "ch10_num.pdf")


if __name__ == "__main__":
    print("Python", platform.python_version(), "NumPy", np.__version__, "SciPy", scipy.__version__, "seed", SEED)
    r3, r5 = (np.random.default_rng(s) for s in np.random.SeedSequence(SEED).spawn(2))
    part1()
    P2 = part2()
    P3 = part3(r3)
    part4()
    part5(r5)
    figures(P2, P3)
    print("すべての基準をみたした")
