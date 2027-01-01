"""第9章の数値実験（引かれる罠、推定量の偏り、最小散逸の操作）。

以下は実行する前に決めて書いた。結果を見てから変えない。
シード: 20261, 20262, 20263（SeedSequence から独立な流れを作る）。
単位: kappa = gamma = kT = 1（時間の単位 tau_kappa = gamma/kappa、エネルギーの単位 kT）。
離散化: 時刻の刻み h ごとに、罠の中心を跳ばせてから（仕事を足す）、粒を厳密な
  OU の推移で h だけ動かす。この離散の操作にも exp(-W) の平均 = 1 は厳密に成り立つ。
  平均と分散は連続の式から O(h) ずれるので、離散の操作の厳密な値（決定論的な漸化式）
  と比べる。連続の式とのずれも表に出す。
実験A（引かれる罠）: v=2, t_f=1.5, h=0.01, 軌道 200000 本/シード。
  理論値: <W>, Var W（離散の厳密値）、<exp(-W)>=1、<Q> = <U(終)>-<U(初)>-<W>、
  平衡の固定した罠で、伊藤積の熱の率 = -(1-exp(-h))/h（離散の厳密値）、中点の熱の率 = 0。
  合否: |推定-理論| <= 3 標準誤差（全部の量、全シード）、かつ標準誤差が |理論値| の 2 % 以下
  （理論値 0 のものは 0.02 以下）。
実験B（推定量の偏り）: 正規の仕事 W ~ N(s, 2s)、s=1。n = 1, 10, 100, 1000 本の推定量を
  M = 40000 回（n=1000 は M = 20000 回）。
  合否: n=1 の偏り = s、n=1000 の偏り = (e^{2s}-1)/(2n) が 3 標準誤差以内。偏りは n とともに減る。
実験C（最小散逸）: t_f=1、距離 l=2、h=0.005、軌道 200000 本/シード。
  一定の速さの操作と、本文の跳びつきの操作。理論値は離散の厳密値。
  合否: 3 標準誤差以内、かつ 跳びつきの平均の仕事 < 一定の速さの平均の仕事。
追記（上の基準を固定して1回実行した後に加えた）: 実験Aの <exp(-W)> は、シード
  20261、20262 で標準誤差が 0.028、0.023 となり、分解能の基準 0.02 に届かず不合格。
  仕事の正規性から Var exp(-W) = exp(2<W>)-1 は約 320 で、基準の選び方が甘かった。
  規約に従い、新しいシード 20264, 20265, 20266 と軌道 800000 本（4倍）を先に決め、
  この量だけを1回だけ再実行する（判定の式は同じ）。元の結果は不合格のまま残す。
失敗条件（調べて表に出す）: 刻み h を 0.5 にすると、離散の平均は連続の式から大きく
  ずれる。推定量は s=5、n=100 で偏りが kT の数倍になる（展開の先頭の項も使えない）。
"""
import contextlib
import io
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np

SEEDS = [20261, 20262, 20263]
FAIL = []


def judge(label, est, se, theory, floor=0.02):
    z = (est - theory) / se
    res = se <= (0.02 * abs(theory) if theory != 0 else floor)
    good = abs(z) <= 3 and res
    if not good:
        FAIL.append(label)
    print(f"  {label:28s} est={est: .5f} se={se:.5f} theory={theory: .5f} z={z: .2f} {'ok' if good else 'NG'}")


def discrete_exact(lam, h, lam0=0.0):
    """中心 lam[k] (k=0..K-1) の操作の、平均の仕事と分散（正規）を漸化式で。"""
    e = np.exp(-h)
    K = len(lam)
    dl = np.diff(np.concatenate([[lam0], lam]))
    m, mean, ms = 0.0, 0.0, np.zeros(K)
    for k in range(K):
        prev = lam[k] - dl[k]
        mean += 0.5 * ((m - lam[k]) ** 2 - (m - prev) ** 2)
        ms[k] = m
        m = lam[k] + (m - lam[k]) * e
    # W = sum_k [-(X_k) dl_k + const]、Cov(X_j, X_k) = e^{|j-k|}
    acc, var = 0.0, 0.0
    for k in range(K):
        var += dl[k] ** 2 + 2 * dl[k] * acc
        acc = (acc + dl[k]) * e
    return mean, var, m


def run(lam, h, n, rng, lam0=0.0, lam_end=None):
    e = np.exp(-h)
    sd = np.sqrt(1 - e * e)
    x = rng.standard_normal(n)
    x0 = x.copy()
    W = np.zeros(n)
    prev = lam0
    for l in lam:
        W += 0.5 * ((x - l) ** 2 - (x - prev) ** 2)
        x = l + (x - l) * e + sd * rng.standard_normal(n)
        prev = l
    if lam_end is not None:
        W += 0.5 * ((x - lam_end) ** 2 - (x - prev) ** 2)
        prev = lam_end
    dU = 0.5 * ((x - prev) ** 2 - (x0 - lam0) ** 2)
    return W, dU


def expA(seed_seq, n=200000):
    h, v, tf = 0.01, 2.0, 1.5
    K = int(round(tf / h))
    lam = v * h * np.arange(1, K + 1)
    mean, var, m_end = discrete_exact(lam, h)
    cont = v * v * (tf - (1 - np.exp(-tf)))
    print(f" A: discrete <W>={mean:.5f}, continuum <W>={cont:.5f}")
    rng = np.random.default_rng(seed_seq)
    W, dU = run(lam, h, n, rng)
    r = np.sqrt(n)
    judge("A <W>", W.mean(), W.std(ddof=1) / r, mean)
    d2 = (W - W.mean()) ** 2
    judge("A Var W", d2.mean(), d2.std(ddof=1) / r, var)
    y = np.exp(-W)
    judge("A <exp(-W)>", y.mean(), y.std(ddof=1) / r, 1.0)
    Q = dU - W
    mQ = 0.5 * (m_end - lam[-1]) ** 2 - mean
    judge("A <Q>", Q.mean(), Q.std(ddof=1) / r, mQ)
    # 固定した罠（平衡）: 伊藤積と中点の積
    e = np.exp(-h)
    x = rng.standard_normal(n)
    ito = np.zeros(n)
    mid = np.zeros(n)
    steps = 100
    for _ in range(steps):
        xn = x * e + np.sqrt(1 - e * e) * rng.standard_normal(n)
        ito += x * (xn - x)
        mid += 0.5 * (x + xn) * (xn - x)
        x = xn
    T = steps * h
    judge("A Ito heat rate", ito.mean() / T, ito.std(ddof=1) / r / T, -(1 - e) / h)
    judge("A midpoint heat rate", mid.mean() / T, mid.std(ddof=1) / r / T, 0.0)


def expB(seed_seq, s=1.0):
    rng = np.random.default_rng(seed_seq)
    prev = np.inf
    for n, M in [(1, 40000), (10, 40000), (100, 40000), (1000, 20000)]:
        est = np.empty(M)
        chunk = 2000
        for i in range(0, M, chunk):
            W = s + np.sqrt(2 * s) * rng.standard_normal((chunk, n))
            est[i:i + chunk] = -np.log(np.exp(-W).mean(axis=1))
        b, se = est.mean(), est.std(ddof=1) / np.sqrt(M)
        print(f"  B n={n:5d}: bias={b:.5f} se={se:.5f} leading={(np.exp(2*s)-1)/(2*n):.5f}")
        if n == 1:
            judge("B bias n=1", b, se, s)
        if n == 1000:
            th = (np.exp(2 * s) - 1) / (2 * n)
            z = (b - th) / se
            print(f"  B bias n=1000 z={z:.2f} {'ok' if abs(z) <= 3 else 'NG'}")
            if abs(z) > 3:
                FAIL.append("B n=1000")
        if not b < prev:
            FAIL.append("B monotone")
        prev = b


def expC(seed_seq, n=200000):
    h, tf, l = 0.005, 1.0, 2.0
    K = int(round(tf / h))
    t_mid = h * (np.arange(K) + 0.5)
    lin = l * t_mid / tf
    opt = l * (t_mid + 1.0) / (tf + 2.0)
    rng = np.random.default_rng(seed_seq)
    res = {}
    for name, lam in [("linear", lin), ("jump", opt)]:
        # 終わりに中心を l へ跳ばせる
        mean, var, m_end = discrete_exact(np.append(lam, l), h)
        W, _ = run(lam, h, n, rng, lam_end=l)
        judge(f"C <W> {name}", W.mean(), W.std(ddof=1) / np.sqrt(n), mean)
        res[name] = W.mean()
    print(f"  C continuum: linear={l*l*np.exp(-1):.4f}, optimal={l*l/3:.4f}")
    if not res["jump"] < res["linear"]:
        FAIL.append("C order")


def failure_region():
    for h in (0.01, 0.5):
        v, tf = 2.0, 1.5
        lam = v * h * np.arange(1, int(round(tf / h)) + 1)
        mean = discrete_exact(lam, h)[0]
        cont = v * v * (tf - (1 - np.exp(-tf)))
        print(f"  h={h}: discrete <W>={mean:.3f}, continuum={cont:.3f}")
    rng = np.random.default_rng(99)
    s, n, M = 5.0, 100, 20000
    est = -np.log(np.exp(-(s + np.sqrt(2 * s) * rng.standard_normal((M, n)))).mean(axis=1))
    print(f"  s=5, n=100: bias={est.mean():.2f} (leading term {(np.exp(2*s)-1)/(2*n):.1f})")


def one_seed(seed):
    """1つのシードの3実験。出力をまとめて返す（プロセスごとに並列に動かす）。"""
    buf = io.StringIO()
    FAIL.clear()
    with contextlib.redirect_stdout(buf):
        print(f"seed {seed}")
        ss = np.random.SeedSequence(seed).spawn(3)
        expA(ss[0])
        expB(ss[1])
        expC(ss[2])
    return buf.getvalue(), list(FAIL)


def rerun_exp(seed, n=800000, block=100000):
    """4倍の本数を、記憶を節約するために block 本ずつ順に作る。"""
    h, v, tf = 0.01, 2.0, 1.5
    lam = v * h * np.arange(1, int(round(tf / h)) + 1)
    rng = np.random.default_rng(np.random.SeedSequence(seed))
    y = np.concatenate([np.exp(-run(lam, h, block, rng)[0]) for _ in range(n // block)])
    buf = io.StringIO()
    FAIL.clear()
    with contextlib.redirect_stdout(buf):
        judge(f"A2 <exp(-W)> seed {seed}", y.mean(), y.std(ddof=1) / np.sqrt(n), 1.0)
    return buf.getvalue(), list(FAIL)


if __name__ == "__main__":
    print("numpy", np.__version__)
    fails = []
    with ProcessPoolExecutor(max_workers=len(SEEDS)) as pool:
        for out, f in pool.map(one_seed, SEEDS):
            print(out, end="")
            fails += f
    print("rerun of <exp(-W)> with 4N and new seeds")
    for seed in [20264, 20265, 20266]:
        out, f = rerun_exp(seed)
        print(out, end="", flush=True)
        fails += f
    print("failure region")
    failure_region()
    print("FAILED:", fails) if fails else print("all criteria passed")
    sys.exit(1 if fails else 0)
