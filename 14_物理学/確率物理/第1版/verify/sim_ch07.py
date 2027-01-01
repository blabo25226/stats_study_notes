"""第7章の乱数実験。

目的：乱数を使わない計算（ratchet_ch07.py）の値を、軌道のシミュレーションで確かめる。
シード：7101, 7102, 7103（独立な流れは SeedSequence.spawn で作る）。
以下の基準は実行の前に決めた。
 S1 傾いた U=2cos x（D=1、F=1,2,3）。確率ホイン法、dt=0.01、粒20000、時間40（初めの5は捨てる）。
    平均の速度と有効拡散係数（前半と全体の分散の差から）。
    合格：|推定-理論| <= 3 SE、SE <= 0.04|理論|。
 S2 点滅型（周期1、D=1、alpha=0.2、U0=20、点0.1、消0.02、dt=1e-4、粒2000、40周期）。
    1周期の平均の歩みを、谷の中の広がりを入れた式 m_corr と比べる。合格：差が m_corr の5%以内。
    広がりを無視した式 m_0 とは 10% 以上ずれると予想する（失敗の条件：U0 が有限）。
    対照 alpha=0.5：|m| <= 3 SE。
 S3 2つの温度（U=2(sin x+0.25 sin 2x)、kappa=1、(T1,T2)=(1,3)）。オイラー・丸山法、dt=0.01、粒8000、
    時間100（初めの5は捨てる）。速度は (X+Y)/2 の変位から加えた雑音を引いて推定する（平均は変わらない）。
    合格：|推定-理論| <= 3 SE、SE <= 0.3|理論|。対照 (1,1)：|v| <= 3 SE。
 S4 時間で変わる力（U=2cos x、F=2cos t+2cos(2t)、D=1）。確率ホイン法、1周期600刻み、粒4000、
    40周期（初めの5は捨てる）。合格：|推定-理論| <= 3 SE、SE <= 0.02|理論|。
 失敗の条件：どれかが合格しなければ非0で終わる。

結果（実行後の記録）：上の基準で S2 の alpha=0.2 だけが3つのシードとも不合格だった
（m=0.103〜0.105、m_corr=0.130）。右の斜面では1刻みの移動 100*dt=0.01 が、谷の中の広がり 0.01 と
同じ大きさで、離散化の誤りが疑われた。そこで次を、実行の前に決めて追加した（元の判定は残す）。
 R1 新しいシード7201、粒を4倍の8000、dt は同じ1回。
 R2 シード7202、dt=5e-5、2.5e-5、1.25e-5（粒2000）。合格：最も細かい dt の値が m_corr の5%以内で、
    dt を細かくするほど m_corr に近づく。
R1、R2 の結果：m=0.103〜0.105 のままで、離散化の誤りではなかった。原因は理論の側で、山の頂上での
行き先も揺れで決まる（左右の斜面の急さが違うので、分かれ目が平均で (1-2 alpha)/U0 だけずれる）ことを
m_corr が落としていた。ずれを2回入れた式 m_2 を結果の後から導き、次を実行の前に決めた。
 R3 新しいシード7203、粒8000、dt=2.5e-5。合格：m_2 との差が 3%以内。

負荷がある場合の追加（独立な検証で、m_2 が負荷による斜面の傾きの変化を落としていたことが分かった。
式を直した後、次を実行の前に決めた）。alpha=0.2、U0=20、s=0.3（消す時間0.045）、負荷 fL=2.43 k_BT、
粒8000、30周期、dt=2e-5。
 S5 シード7301、点ける時間0.1（落ちきる）。合格：負荷を入れた傾きの式 m_2 との差が 5%以内。
 S6 シード7302、点ける時間0.033（例題の0.3 s に当たる）。落ちきらない分の大きさを記録する（合否なし）。
 S7 シード7401、負荷なし、点ける時間0.033、粒4000。記録する（合否なし）。
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ratchet_ch07 import deff_corrector, flash_mean_step, m_once, m_twice, periodic_force, two_temp  # noqa: E402

SEEDS = [7101, 7102, 7103]


def s1(rng, F, N=20000, dt=0.01, burn=5.0, T=40.0):
    x = rng.uniform(0, 2 * np.pi, N)
    sq = np.sqrt(2 * dt)

    def b(y):
        return F + 2 * np.sin(y)

    def step(y):
        xi = sq * rng.standard_normal(N)
        b0 = b(y)
        return y + 0.5 * (b0 + b(y + b0 * dt + xi)) * dt + xi

    for _ in range(int(burn / dt)):
        x = step(x)
    x0 = x.copy()
    n = int(T / dt)
    for i in range(n):
        x = step(x)
        if i == n // 2 - 1:
            d1 = x - x0
    d2 = x - x0
    v = d2.mean() / T
    se_v = d2.std(ddof=1) / np.sqrt(N) / T
    batches = [(np.var(a2, ddof=1) - np.var(a1, ddof=1)) / T
               for a1, a2 in zip(np.split(d1, 40), np.split(d2, 40))]
    return v, se_v, np.mean(batches), np.std(batches, ddof=1) / np.sqrt(40)


def s2(rng, alpha, N=2000, cycles=40, dt=1e-4, U0=20.0, t_on=0.1, t_off=0.02):
    x = np.zeros(N)
    sq = np.sqrt(2 * dt)
    up, down = -U0 / alpha, U0 / (1 - alpha)

    def on(x):
        for _ in range(int(round(t_on / dt))):
            y = x - np.floor(x)
            x = x + np.where(y < alpha, up, down) * dt + sq * rng.standard_normal(N)
        return x

    x = on(x)
    k0 = np.floor(x + 1 - alpha)
    for _ in range(cycles):
        x = x + np.sqrt(2 * t_off) * rng.standard_normal(N)
        x = on(x)
    steps = (np.floor(x + 1 - alpha) - k0) / cycles
    return steps.mean(), steps.std(ddof=1) / np.sqrt(N)


def s5(rng, t_on, load=2.43, N=8000, cycles=30, dt=2e-5, U0=20.0, alpha=0.2, s=0.3):
    x = np.zeros(N)
    sq = np.sqrt(2 * dt)
    up, down = -U0 / alpha - load, U0 / (1 - alpha) - load
    t_off = s * s / 2

    def on(x):
        for _ in range(int(round(t_on / dt))):
            y = x - np.floor(x)
            x = x + np.where(y < alpha, up, down) * dt + sq * rng.standard_normal(N)
        return x

    x = on(x)
    k0 = np.floor(x + 1 - alpha)
    for _ in range(cycles):
        x = x - load * t_off + np.sqrt(2 * t_off) * rng.standard_normal(N)
        x = on(x)
    steps = (np.floor(x + 1 - alpha) - k0) / cycles
    return steps.mean(), steps.std(ddof=1) / np.sqrt(N)


def s3(rng, T1, T2, N=8000, dt=0.01, burn=5.0, T=100.0, kappa=1.0):
    x = rng.uniform(0, 2 * np.pi, N)
    y = x.copy()
    acc = np.zeros(N)
    nb = int(burn / dt)
    for i in range(nb + int(T / dt)):
        dU = 2 * (np.cos(x) + 0.5 * np.cos(2 * x))
        u = x - y
        if i >= nb:
            acc -= 0.5 * dU * dt
        x = x + (-dU - kappa * u) * dt + np.sqrt(2 * T1 * dt) * rng.standard_normal(N)
        y = y + kappa * u * dt + np.sqrt(2 * T2 * dt) * rng.standard_normal(N)
    a = acc / T
    return a.mean(), a.std(ddof=1) / np.sqrt(N)


def s4(rng, N=4000, m=600, periods=40, burn=5):
    dt = 2 * np.pi / m
    sq = np.sqrt(2 * dt)
    x = rng.uniform(0, 2 * np.pi, N)

    def b(y, t):
        return 2 * np.sin(y) + 2 * np.cos(t) + 2 * np.cos(2 * t)

    for i in range((burn + periods) * m):
        if i == burn * m:
            x0 = x.copy()
        t = (i % m) * dt
        xi = sq * rng.standard_normal(N)
        b0 = b(x, t)
        x = x + 0.5 * (b0 + b(x + b0 * dt + xi, t + dt)) * dt + xi
    d = (x - x0) / (periods * 2 * np.pi)
    return d.mean(), d.std(ddof=1) / np.sqrt(N)


def s2_job(job):
    seed, N, dt = job
    return s2(np.random.default_rng(seed), 0.2, N=N, dt=dt)


def run(seed):
    rngs = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(8)]
    out = {}
    for i, F in enumerate([1.0, 2.0, 3.0]):
        out[f"S1 F={F:g}"] = s1(rngs[i], F)
    out["S2 a=0.2"] = s2(rngs[3], 0.2)
    out["S2 a=0.5"] = s2(rngs[4], 0.5)
    out["S3 (1,3)"] = s3(rngs[5], 1.0, 3.0)
    out["S3 (1,1)"] = s3(rngs[6], 1.0, 1.0)
    out["S4"] = s4(rngs[7])
    return out


def main():
    print("python", sys.version.split()[0], "numpy", np.__version__)
    ok = True

    def judge(label, cond, text):
        nonlocal ok
        ok &= bool(cond)
        print(f"  {label}: {text} {'PASS' if cond else 'FAIL'}")

    th1 = {F: deff_corrector(lambda x: 2 * np.cos(x), lambda x: -2 * np.sin(x), F, 1.0) for F in [1.0, 2.0, 3.0]}
    m_c, m_0 = m_once(0.2, 0.2, 20.0), flash_mean_step(0.2, 0.2)
    th3 = two_temp(2.0, 1.0, 1.0, 3.0)[0]
    th4 = periodic_force(2.0, 1.0, 2.0, 2.0, 0.0, 1.0)
    print(f"theory S1 {[tuple(round(float(a), 4) for a in th1[F]) for F in th1]}")
    print(f"theory S2 m_corr={m_c:.4f} m_0={m_0:.4f}  S3 v={th3:.5f}  S4 v={th4:.5f}")
    with ProcessPoolExecutor(3) as ex:
        results = list(ex.map(run, SEEDS))
    for seed, r in zip(SEEDS, results):
        print("seed", seed)
        for F, (v, D) in th1.items():
            a, se, d, sed = r[f"S1 F={F:g}"]
            judge(f"S1 F={F:g} v", abs(a - v) <= 3 * se and se <= 0.04 * abs(v), f"{a:.4f}+-{se:.4f} (th {v:.4f})")
            judge(f"S1 F={F:g} D", abs(d - D) <= 3 * sed and sed <= 0.04 * D, f"{d:.3f}+-{sed:.3f} (th {D:.3f})")
        a, se = r["S2 a=0.2"]
        judge("S2 m", abs(a - m_c) <= 0.05 * m_c, f"{a:.4f}+-{se:.4f} (m_corr {m_c:.4f}, m_0 {m_0:.4f})")
        judge("S2 m0 ずれ", abs(a - m_0) >= 0.1 * m_0, "広がりを無視した式から10%以上離れる")
        a, se = r["S2 a=0.5"]
        judge("S2 対称", abs(a) <= 3 * se, f"{a:.4f}+-{se:.4f}")
        a, se = r["S3 (1,3)"]
        judge("S3", abs(a - th3) <= 3 * se and se <= 0.3 * abs(th3), f"{a:.5f}+-{se:.5f} (th {th3:.5f})")
        a, se = r["S3 (1,1)"]
        judge("S3 等温", abs(a) <= 3 * se, f"{a:.5f}+-{se:.5f}")
        a, se = r["S4"]
        judge("S4", abs(a - th4) <= 3 * se and se <= 0.02 * abs(th4), f"{a:.5f}+-{se:.5f} (th {th4:.5f})")
    print("追加の実行（R1、R2）")
    jobs = [(7201, 8000, 1e-4), (7202, 2000, 5e-5), (7202, 2000, 2.5e-5), (7202, 2000, 1.25e-5)]
    with ProcessPoolExecutor(4) as ex:
        extra = list(ex.map(s2_job, jobs))
    for (seed, N, dt), (a, se) in zip(jobs, extra):
        print(f"  seed {seed} N={N} dt={dt:g}: m={a:.4f}+-{se:.4f}  (m_corr との比 {a / m_c:.3f})")
    gaps = [abs(a - m_c) for a, _ in extra[1:]]
    print("  R2:", "PASS" if gaps[-1] <= 0.05 * m_c and gaps[0] > gaps[1] > gaps[2] else "FAIL")
    m_2 = m_twice(0.2, 0.2, 20.0)
    a, se = s2_job((7203, 8000, 2.5e-5))
    print(f"  R3 seed 7203: m={a:.4f}+-{se:.4f} (m_2 {m_2:.4f}) {'PASS' if abs(a - m_2) <= 0.03 * m_2 else 'FAIL'}")
    m_load = m_twice(0.2, 0.3, 20.0, load=2.43)
    a, se = s5(np.random.default_rng(7301), 0.1)
    print(f"  S5 seed 7301: m={a:.4f}+-{se:.4f} (m_2 {m_load:.4f}) {'PASS' if abs(a - m_load) <= 0.05 * m_load else 'FAIL'}")
    ok &= abs(a - m_load) <= 0.05 * m_load
    a, se = s5(np.random.default_rng(7302), 0.033)
    print(f"  S6 seed 7302（点ける時間0.033）: m={a:.4f}+-{se:.4f}  (m_2 との比 {a / m_load:.3f})")
    a, se = s5(np.random.default_rng(7401), 0.033, load=0.0, N=4000)
    print(f"  S7 seed 7401（負荷なし、点ける時間0.033）: m={a:.4f}+-{se:.4f}")
    print("ALL PASS" if ok else "SOME FAILED（S2 の当初の基準の不合格は記録に残す）")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
