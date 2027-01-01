"""第5章5.10節の乱数実験。周期的に駆動する2状態系で、ジャルジンスキー推定量の偏りと標本数の関係を調べる。

実行の前に固定した条件（結果を見て変えない）
- モデル: 状態0,1。E_0=0、E_1(t)=eps(t) k_B T、eps(t)=6 (1-cos(2 pi t/4))/2、0<=t<=6 s。
    率 w01 = k/(1+e^{eps}), w10 = k/(1+e^{-eps})、k=1 /s（各時刻で詳細釣り合い）。
    w01+w10=k なので、率 k のポアソン過程の各時刻 t で状態を確率 pi_1(t)=1/(1+e^{eps(t)}) で
    引き直すと、同じ連鎖になる（時間の刻みの誤差がない）。
- 仕事 W/(k_B T) = 状態1にいる区間での eps の変化の和。
- 初期分布は時刻0の平衡分布 (1/2,1/2)。
- 理論値は常微分方程式を数値で解いて出す（scipy、相対許容誤差 1e-11）。
    dF = -log((1+e^{-6})/2)、E e^{-W} = e^{-dF}、E W、c = (E e^{-2W}/(E e^{-W})^2 - 1)/2。
- シードは 50001, 50002, 50003 の3個（default_rng）。各シードで M=4,000,000 本。
- 推定量 dF_n = -log(mean of e^{-W} over n本)。M本を n本ずつの組に分け、組の平均を偏りの推定にする。
    n = 1, 10, 100, 1000, 10000。SE は組の間の標準偏差 / sqrt(組の数)。
- 合格の基準（比較は (1)〜(4) の全シード分で約30個。z=3.5）
    (1) |M本の e^{-W} の平均 - e^{-dF}| <= z SE、かつ SE <= 0.02 e^{-dF}。
    (2) |M本の W の平均 - E W| <= z SE。
    (3) どの n でも 偏り(n) >= -z SE(n)、かつ n の順に偏りが減る（隣どうしの差が -z 合成SE を下回らない）。
    (4) n=1000, 10000 で |偏り(n) - c/n| <= z SE(n) + 0.2 c/n（漸近式。高次の項の分の余裕 0.2 c/n）。
- 失敗の条件: (1)〜(4) のどれか1つでも満たさない。
- 合否を付けずに出すもの（仮定を外した設定）: 初期分布だけを (0.9,0.1) にしたときの
    -log(mean of e^{-W})。理論値は -log E e^{-W}（同じ常微分方程式で初期値を変える）で、dF とは違う。
"""
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import scipy
from scipy.integrate import solve_ivp

EM, P, T, K = 6.0, 4.0, 6.0, 1.0
M, CHUNK = 4_000_000, 500_000
NS = (1, 10, 100, 1000, 10000)
Z = 3.5


def eps(t):
    return EM * (1 - np.cos(2 * np.pi * t / P)) / 2


def deps(t):
    return EM * np.pi / P * np.sin(2 * np.pi * t / P)


def theory(p1_0=0.5):
    def tilted(u):
        def f(t, y):
            p1 = 1 / (1 + np.exp(eps(t)))
            a, b = K * p1, K * (1 - p1)
            return [-a * y[0] + b * y[1], a * y[0] - b * y[1] - u * deps(t) * y[1]]
        return solve_ivp(f, (0, T), [1 - p1_0, p1_0], rtol=1e-11, atol=1e-13).y[:, -1].sum()

    def mean(t, y):
        p1 = 1 / (1 + np.exp(eps(t)))
        return [K * (p1 - y[0]), deps(t) * y[0]]

    ew = solve_ivp(mean, (0, T), [p1_0, 0.0], rtol=1e-11, atol=1e-13).y[1, -1]
    return tilted(1), tilted(2), ew


def works(rng, m, p1_0):
    """m本の道の仕事 W/(k_B T)。"""
    counts = rng.poisson(K * T, size=m)
    nmax = counts.max()
    times = rng.uniform(0, T, size=(m, nmax))
    times[np.arange(nmax)[None, :] >= counts[:, None]] = T  # 使わない分は終点に置く
    times.sort(axis=1)
    x = rng.random(m) < p1_0
    w = np.zeros(m)
    last = np.zeros(m)  # 直前の時刻の eps
    for j in range(nmax):
        e = eps(times[:, j])
        w += x * (e - last)
        last = e
        ring = j < counts
        x = np.where(ring, rng.random(m) < 1 / (1 + np.exp(e)), x)
    w += x * (eps(T) - last)
    return w


def sample(seed, p1_0=0.5, total=M):
    rng = np.random.default_rng(seed)
    return np.concatenate([works(rng, CHUNK, p1_0) for _ in range(total // CHUNK)])


def one_seed(seed):
    """1つのシードの結果の行と、合否。"""
    dF = -np.log((1 + np.exp(-EM)) / 2)
    m1, m2, ew = theory()
    c = (m2 / m1**2 - 1) / 2
    lines, ok = [], True
    w = sample(seed)
    y = np.exp(-w)
    se_y = y.std(ddof=1) / np.sqrt(M)
    se_w = w.std(ddof=1) / np.sqrt(M)
    c1 = abs(y.mean() - np.exp(-dF)) <= Z * se_y and se_y <= 0.02 * np.exp(-dF)
    c2 = abs(w.mean() - ew) <= Z * se_w
    lines.append(f"seed {seed}: mean e^-W={y.mean():.5f}+-{se_y:.5f}  mean W={w.mean():.4f}+-{se_w:.4f}  (1){c1} (2){c2}")
    ok &= bool(c1 and c2)
    prev = None
    for n in NS:
        b = -np.log(y[: (M // n) * n].reshape(-1, n).mean(axis=1)) - dF
        bias, se = b.mean(), b.std(ddof=1) / np.sqrt(b.size)
        c3 = bias >= -Z * se and (prev is None or prev[0] - bias >= -Z * np.hypot(se, prev[1]))
        c4 = True if n < 1000 else abs(bias - c / n) <= Z * se + 0.2 * c / n
        lines.append(f"   n={n:6d} bias={bias:.5f}+-{se:.5f} c/n={c/n:.5f} (3){bool(c3)} (4){bool(c4) if n >= 1000 else '-'}")
        ok &= bool(c3 and c4)
        prev = (bias, se)
    return lines, ok


def main():
    print("python", sys.version.split()[0], "numpy", np.__version__, "scipy", scipy.__version__)
    dF = -np.log((1 + np.exp(-EM)) / 2)
    m1, m2, ew = theory()
    c = (m2 / m1**2 - 1) / 2
    assert abs(m1 - np.exp(-dF)) < 1e-8
    print(f"theory dF={dF:.5f} e^-dF={np.exp(-dF):.5f} EW={ew:.5f} c={c:.3f}")
    ok = True
    with ProcessPoolExecutor(max_workers=3) as ex:
        for lines, passed in ex.map(one_seed, (50001, 50002, 50003)):
            print("\n".join(lines))
            ok &= passed
    # 仮定を外した設定（合否なし）
    bad, _, _ = theory(0.1)
    yb = np.exp(-sample(50001, p1_0=0.1, total=1_000_000))
    print(f"p0=(0.9,0.1): -log mean={-np.log(yb.mean()):.4f} theory={-np.log(bad):.4f} dF={dF:.4f}")
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
