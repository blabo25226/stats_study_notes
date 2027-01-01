"""第6章の数値実験：座標を変える前後の確率微分方程式を同じ乱数で解いて比べる（伊藤型の方程式の座標変換）。

元の方程式  dX = -X dt + 0.5 dW, X0 = 1。座標変換 y = sinh x。
変換則の方程式  dY = (-asinh(Y) sqrt(1+Y^2) + Y/8) dt + 0.5 sqrt(1+Y^2) dW。
誤った変換（2階微分の項 Y/8 を落とす）も解いて対照にする。
どちらもオイラー・丸山法。比べる量は RMSE = sqrt(E[(sinh X_h(1) - Y_h(1))^2])。

結果を見る前に固定した条件
  シード 20261226, 20261227, 20261228。各シードで 20000 本。T=1、h = 2^-4, ..., 2^-8
  （ブラウン運動は 2^-8 の増分を作り、粗い刻みはその和を使う）。
合格の基準（3つのシードすべてで）
  (1) 正しい変換の RMSE が h を半分にするたびに減る。
  (2) log RMSE の log h に対する傾きが 0.5 ± 0.2（Y の雑音は状態に依存し、オイラー法の強い次数は 1/2）。
  (3) 最も細かい h で、誤った変換の RMSE が正しい変換の 5 倍以上。
標準誤差は RMSE のデルタ法（二乗誤差の平均の標準誤差 / (2 RMSE)）。
"""
import numpy as np

SEEDS = (20261226, 20261227, 20261228)
N, T, KMAX = 20000, 1.0, 8
all_ok = True
for seed in SEEDS:
    rng = np.random.default_rng(seed)
    fine = rng.standard_normal((2 ** KMAX, N)) * np.sqrt(T / 2 ** KMAX)
    hs, errs, bad = [], [], []
    for k in range(4, KMAX + 1):
        n = 2 ** k
        h = T / n
        dW = fine.reshape(n, 2 ** KMAX // n, N).sum(axis=1)
        X = np.full(N, 1.0)
        Y = np.full(N, np.sinh(1.0))
        Z = Y.copy()
        for i in range(n):
            X = X - X * h + 0.5 * dW[i]
            cy, cz = np.sqrt(1 + Y * Y), np.sqrt(1 + Z * Z)
            Y = Y + (-np.arcsinh(Y) * cy + Y / 8) * h + 0.5 * cy * dW[i]
            Z = Z + (-np.arcsinh(Z) * cz) * h + 0.5 * cz * dW[i]
        for Q, out in ((Y, errs), (Z, bad)):
            e2 = (np.sinh(X) - Q) ** 2
            r = np.sqrt(e2.mean())
            out.append((r, e2.std(ddof=1) / np.sqrt(N) / (2 * r)))
        hs.append(h)
        print(f"seed {seed} h=2^-{k}: RMSE {errs[-1][0]:.5f} (se {errs[-1][1]:.5f}), wrong {bad[-1][0]:.5f} (se {bad[-1][1]:.5f})")
    r = np.array([e[0] for e in errs])
    slope = np.polyfit(np.log(hs), np.log(r), 1)[0]
    c1 = bool(np.all(np.diff(r) < 0))
    c2 = abs(slope - 0.5) <= 0.2
    c3 = bad[-1][0] >= 5 * errs[-1][0]
    print(f"seed {seed}: slope {slope:.3f}; (1) {c1} (2) {c2} (3) {c3}")
    all_ok &= c1 and c2 and c3
print("PASS" if all_ok else "FAIL")
raise SystemExit(0 if all_ok else 1)
