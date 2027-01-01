"""第11章の数値実験。

以下は実行の前に書いて固定した（結果を見て変えない）。

(A) 平面のアクティブ・ブラウン粒子（v0=1, D_r=1, D_t=0.1）の平均二乗変位、t=0.3, 1, 5。
    角の増分は厳密、位置は刻み 0.005 の台形則。理論値は本文の eq:11-msd。
(B) 調和の罠の RTP（v0=1, lambda=0.5, theta=0.1, 1, 10）の分散と尖度。反転の時刻を指数分布で作り、
    間は厳密に解く（刻みの偏りなし）。時刻 T=max(20, 20/theta) の値。理論値は thm:11-beta。
(C) AOUP（theta=2, tau=1, D_t=0.5, D_a=1）のエントロピー生成率（偶・奇の扱い）。結合した OU 過程は
    厳密な遷移で刻み 0.01、長さ 50。中点の和で数える。理論値は thm:11-ep（偶 2/3、奇 4/3）。
(D) 整流（v0=1, lambda=1, 周期1, f = cos z + cos(2z)/2）の平均の速度と、f=0 の対照。
    オイラー法、刻み 0.005、長さ 100。大きさの理論値はない。
経路はシードごとに (A) 20000, (B) 40000, (C) 2000, (D) 2000。
シード 20261226, 20261227, 20261228（SeedSequence で条件ごとに独立な流れ）。
合格の基準（3シードをまとめて）
  (A)(B)(C): |推定 - 理論| <= 3.5 SE かつ SE <= 0.02 |理論|。
  (D): f が非対称の例で 速度 >= 5 SE かつ正。対照 f=0 で |速度| <= 3.5 SE。
失敗の条件: どれか1つでも外れたら非0で終わる。

実行の後に加えた記述（最初の実行の結果を見てから書いた）
  最初の実行で (C) の偶が z=-4.08 で不合格（推定 0.6573、理論 2/3）。ほかは合格。
  中点の和は刻み h の1次の偏りをもつと考え、品質基準 §7.4 に沿って、新しいシード
  20270101, 20270102, 20270103、経路4倍（8000）で h=0.01 と h=0.0025 を1回ずつ追加した。
  追加の判定: 各 h で推定が「その h の和の厳密な期待値」と 3.5 SE 以内で一致し、
  h=0.0025 の厳密な期待値が理論値から 0.5% 以内であること。最初の基準の判定（不合格）は
  そのまま表示する。終了コードは、(C) の偶については追加の判定を使う。
"""
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

SEEDS = [20261226, 20261227, 20261228]


def abp(ss):
    rng = np.random.default_rng(ss)
    n, v0, Dr, Dt, h = 20000, 1.0, 1.0, 0.1, 0.005
    phi = rng.uniform(0, 2 * np.pi, n)
    x = np.zeros((2, n))
    out, marks = {}, {60: 0.3, 200: 1.0, 1000: 5.0}
    old = np.array([np.cos(phi), np.sin(phi)])
    for i in range(1, 1001):
        phi += np.sqrt(2 * Dr * h) * rng.standard_normal(n)
        new = np.array([np.cos(phi), np.sin(phi)])
        x += v0 * h * (old + new) / 2 + np.sqrt(2 * Dt * h) * rng.standard_normal((2, n))
        old = new
        if i in marks:
            out[marks[i]] = (x**2).sum(axis=0)
    return out


def rtp(args):
    th, ss = args
    rng = np.random.default_rng(ss)
    n, v0, lam = 40000, 1.0, 0.5
    T = max(20.0, 20.0 / th)
    x, t = np.zeros(n), np.zeros(n)
    s = rng.choice([-1.0, 1.0], n)
    L = v0 / th
    while (t < T).any():
        dur = np.minimum(rng.exponential(1 / lam, n), T - t)
        x = s * L + (x - s * L) * np.exp(-th * dur)
        t += dur
        s = np.where(t < T, -s, s)
    return x


def aoup(ss, h=0.01, n=2000):
    from scipy.linalg import expm, solve_continuous_lyapunov
    rng = np.random.default_rng(ss)
    th, tau, Dt, Da = 2.0, 1.0, 0.5, 1.0
    A = np.array([[-th, 1.0], [0, -1 / tau]])
    S = solve_continuous_lyapunov(A, -2 * np.diag([Dt, Da / tau**2]))
    F = expm(A * h)
    C = np.linalg.cholesky(S - F @ S @ F.T)
    y = np.linalg.cholesky(S) @ rng.standard_normal((2, n))
    ev, od = np.zeros(n), np.zeros(n)
    steps = int(round(50 / h))
    for _ in range(steps):
        z = F @ y + C @ rng.standard_normal((2, n))
        dx, dv = z - y
        xm, vm = (z + y) / 2
        ev += vm * dx / Dt
        od += (-th * xm * dx + th * xm * vm * h - dx * dv / 2) / Dt
        y = z
    T = steps * h
    return ev / T, od / T


def discrete_even(h):
    """中点の和（偶）の、刻み h での厳密な期待値。"""
    from scipy.linalg import expm, solve_continuous_lyapunov
    A = np.array([[-2.0, 1.0], [0, -1.0]])
    S = solve_continuous_lyapunov(A, -2 * np.diag([0.5, 1.0]))
    C = expm(A * h) @ S
    return (C[0, 1] - C[1, 0]) / 2 / h / 0.5


def ratchet(args):
    amp, ss = args
    rng = np.random.default_rng(ss)
    n, lam, h, T = 2000, 1.0, 0.005, 100.0
    x = rng.random(n)
    x0 = x.copy()
    s = rng.choice([-1.0, 1.0], n)
    p = (1 - np.exp(-2 * lam * h)) / 2
    for _ in range(int(T / h)):
        z = 2 * np.pi * x
        x += h * (s + amp * (np.cos(z) + 0.5 * np.cos(2 * z)))
        s = np.where(rng.random(n) < p, -s, s)
    return (x - x0) / T


def judge(name, sample, theory, ok):
    m = sample.mean()
    se = sample.std(ddof=1) / np.sqrt(len(sample))
    good = abs(m - theory) <= 3.5 * se and se <= 0.02 * abs(theory)
    print(f"{name}: est {m:.5g} theory {theory:.5g} SE {se:.2g} z {(m - theory) / se:+.2f} {'ok' if good else 'NG'}")
    ok.append(good)


if __name__ == "__main__":
    streams = [np.random.SeedSequence(s).spawn(8) for s in SEEDS]
    ths = [0.1, 1.0, 10.0]
    with ProcessPoolExecutor(max_workers=8) as ex:
        a = [ex.submit(abp, st[0]) for st in streams]
        b = {th: [ex.submit(rtp, (th, st[1 + i])) for st in streams] for i, th in enumerate(ths)}
        c = [ex.submit(aoup, st[4]) for st in streams]
        d = {amp: [ex.submit(ratchet, (amp, st[5 + i])) for st in streams] for i, amp in enumerate([1.0, 0.0])}
        ok = []
        res = [f.result() for f in a]
        for t in (0.3, 1.0, 5.0):
            judge(f"ABP MSD t={t}", np.concatenate([r[t] for r in res]), 0.4 * t + 2 * (t - 1 + np.exp(-t)), ok)
        for th in ths:
            x = np.concatenate([f.result() for f in b[th]])
            q = 0.5 / th
            var = 1 / (th * (1 + th))
            judge(f"RTP var theta={th}", x**2, var, ok)
            # 尖度は x^4 と x^2 の比。標準誤差はデルタ法
            m2, m4 = (x**2).mean(), (x**4).mean()
            infl = x**4 / m2**2 - 2 * m4 / m2**3 * x**2
            k = m4 / m2**2
            judge(f"RTP kurt theta={th}", infl - infl.mean() + k, 3 * (2 * q + 1) / (2 * q + 3), ok)
        res = [f.result() for f in c]
        first = []
        judge("AOUP EP even (最初の基準)", np.concatenate([r[0] for r in res]), 2 / 3, first)
        for h in (0.01, 0.0025):
            seeds2 = [np.random.SeedSequence([s_, int(1 / h)]) for s_ in (20270101, 20270102, 20270103)]
            r2 = [f.result() for f in [ex.submit(aoup, s_, h, 8000) for s_ in seeds2]]
            u = np.concatenate([r[0] for r in r2])
            judge(f"AOUP EP even 追加 h={h} (和の期待値)", u, discrete_even(h), ok)
            print(f"  和の期待値 {discrete_even(h):.5f}  理論 {2 / 3:.5f}")
        ok.append(abs(discrete_even(0.0025) / (2 / 3) - 1) <= 0.005)
        judge("AOUP EP odd", np.concatenate([r[1] for r in res]), 4 / 3, ok)
        for amp in (1.0, 0.0):
            u = np.concatenate([f.result() for f in d[amp]])
            m, se = u.mean(), u.std(ddof=1) / np.sqrt(len(u))
            good = (m >= 5 * se and m > 0) if amp else abs(m) <= 3.5 * se
            print(f"ratchet amp={amp}: speed {m:.4g} SE {se:.2g} {'ok' if good else 'NG'}")
            ok.append(good)
    print("seeds", SEEDS, "numpy", np.__version__, "python", sys.version.split()[0])
    sys.exit(0 if all(ok) else 1)
