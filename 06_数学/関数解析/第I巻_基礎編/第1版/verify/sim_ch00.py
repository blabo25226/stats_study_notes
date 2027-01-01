"""関数解析I 第0章「破れの地図」の数値実験（乱数を使うもの）。

問い    : 切断したシフト行列 J_N（固有値は 0 だけ）を直交行列 Q で書き直した A = Q J_N Q^T の固有値を
          倍精度で計算すると、最大の絶対値 rho はどれだけになるか。厳密な計算なら rho = 0 である。
方法    : Q はハール分布に従う直交行列（正規乱数の行列の QR 分解で、R の対角の符号をそろえる）。
          A を作るときと固有値を求めるときの丸め誤差が、大きさ 1e-16 程度の摂動として働く。
設定    : N = 50, 100, 200, 400。反復 40 回。seed = 20261200 から SeedSequence で各反復に分ける。
理論値  : 計算された固有値は、J_N + E（norm(E) <= delta）の固有値とみなせる。
          0 でない固有値 mu は norm((J_N - mu)^{-1}) >= 1/delta を満たし、左辺は sum_{k=1}^N |mu|^{-k} 以下なので、
          sum_{k=1}^N R^{-k} = 1/delta を解いた R について |mu| <= R である。
合否    : 結果を見る前に次のとおり決めた（変更しない）。
          (a) すべての反復で rho <= R_N（delta = 10 N 2^{-52} とする）。
          (b) rho の平均 >= (1e-17)^{1/N}。
          (c) rho の平均の標準誤差 <= 0.005。
          (d) N を増やすと rho の平均が増え、差は標準誤差（差の）の 3 倍を超える。
再現性  : 丸め誤差そのものを見る実験なので、同じ seed、同じ計算機でも、実行ごとに N=400 の平均が小数第4〜5位で変わる。
本文    : 最後に、表 0.1 の3列目（平均を小数第3位に丸めた値）と「標準誤差は最大で 0.0006」を parts/ch00.tex から読み、
          今回の結果と比べる。実行ごとの差があるので、食い違いは「注意」と表示するだけで、合否には入れない。
失敗条件: 「計算機が返した固有値は 0 でないから、J_N の固有値は 0 でない」と読むこと。
使い方  : python verify/sim_ch00.py    （不合格なら非0で終了する。15秒ほど）
"""
import os

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")  # 反復のほうを並列にする

import math
import pathlib
import platform
import re
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.optimize import brentq

SEED, REPS, SIZES = 20261200, 40, (50, 100, 200, 400)


def one(args):
    n, seq = args
    rng = np.random.default_rng(seq)
    q, r = np.linalg.qr(rng.normal(size=(n, n)))
    q = q * np.sign(np.diag(r))
    a = q @ np.diag(np.ones(n - 1), -1) @ q.T
    return n, float(np.abs(np.linalg.eigvals(a)).max())


def upper(n):
    delta = 10 * n * 2.0**-52
    # 対数で解く（R^{-N} が大きくなるため）
    f = lambda r: np.logaddexp.reduce(-np.arange(1, n + 1) * math.log(r)) + math.log(delta)
    return brentq(f, 1e-3, 3.0)


def compare_with_text(stats):
    """本文の表の3列目と標準誤差の記述を読み、今回の結果と比べる。食い違いの数を返す"""
    tex = (pathlib.Path(__file__).resolve().parents[1] / "parts" / "ch00.tex").read_text(encoding="utf-8")
    rows = re.findall(r"^\$(\d+)\$ & \$[\d.]+\$ & \$([\d.]+)\$ & \$0\$", tex, re.M)
    se_text = re.search(r"標準誤差は最大で \$([\d.]+)\$", tex)
    if [int(n) for n, _ in rows] != list(SIZES) or not se_text:
        raise SystemExit("本文の表か、標準誤差の記述を読み取れない")
    bad = 0
    for n, val in rows:
        if f"{stats[int(n)][0]:.3f}" != val:
            print(f"   注意: N={n} の平均 {stats[int(n)][0]:.6f} が、本文の {val} と合わない")
            bad += 1
    se = max(s for _, s in stats.values())
    if f"{se:.4f}" != se_text.group(1):
        print(f"   注意: 標準誤差の最大 {se:.6f} が、本文の {se_text.group(1)} と合わない")
        bad += 1
    print("本文との比較:", f"食い違い {bad} 件" if bad else "表の3列目4個と標準誤差の最大が、丸めた値で一致")
    return bad


def main():
    seqs = np.random.SeedSequence(SEED).spawn(REPS * len(SIZES))
    jobs = [(n, seqs[i * REPS + j]) for i, n in enumerate(SIZES) for j in range(REPS)]
    jobs.sort(key=lambda a: -a[0])
    with ProcessPoolExecutor(max_workers=min(8, os.cpu_count() or 1)) as ex:
        res = list(ex.map(one, jobs, chunksize=4))
    good, prev, stats = True, None, {}
    print("   N   平均rho   標準誤差   最小    最大    上界R_N  下限(1e-17)^(1/N)")
    for n in SIZES:
        v = np.array([r for m, r in res if m == n])
        assert len(v) == REPS
        mean, se, up, lo = v.mean(), v.std(ddof=1) / math.sqrt(REPS), upper(n), 1e-17 ** (1 / n)
        print(f"{n:4d}  {mean:.6f} {se:.6f}   {v.min():.4f}  {v.max():.4f}  {up:.4f}   {lo:.4f}")
        checks = {"a": v.max() <= up, "b": mean >= lo, "c": se <= 0.005}
        if prev:
            checks["d"] = mean - prev[0] > 3 * math.hypot(se, prev[1])
        for k, c in checks.items():
            if not c:
                print(f"   不合格: ({k}) N={n}")
                good = False
        prev = stats[n] = (mean, se)
    print(f"seed={SEED}, 反復={REPS}, Python {platform.python_version()}, NumPy {np.__version__}")
    compare_with_text(stats)
    if not good:
        raise SystemExit("不合格")
    print("合格: (a)(b)(c)(d)")


if __name__ == "__main__":
    main()
