"""第1章の数値実験：等間隔の折れ線を ReLU の網で組んだときの誤差。

このファイルの合否の基準と失敗の条件は、最初の実行の前に書いた。結果を見た後で変えない。

目的と理論値（本文の定理「折れ線の誤差」）
  幅 n の網 g_n(x) = f(a) + sum_{i=0}^{n-1} c_i ReLU(x - x_i)（x_i = a + ih, h = (b-a)/n）は、
  分点で f と一致する折れ線である。
  (A) f(x)=x^2, [0,1]：誤差の最大値は h^2/4 = 1/(4 n^2)。一様乱数 U に対し E[(g_n(U)-U^2)^2] = h^4/30。
  (B) f(x)=sin x, [0,pi]：誤差の最大値は h^2/8 以下で、n を増やすと h^2/8 に近づく。
  (C) 仮定を外す設定 f(x)=sqrt(x), [0,1]（0 で C^2 でない）：誤差の最大値は sqrt(h)/4。
      幅の -1/2 乗でしか減らない。

設定
  n = 4, 8, 16, 32, 64, 128, 256。シードは 3 個（SeedSequence(20261231).spawn(3)）。
  各シードで一様乱数 M = 200000 点。ほかに、各区間を 64 等分した格子点（区間の中点と h/4 を含む）。

合格の基準（すべて満たせば合格）
  1. 網として組んだ値と、np.interp の折れ線の差の最大値が、全点で 1e-10 以下。
  2. (A) 格子上の最大誤差と 1/(4 n^2) の相対差が 1e-9 以下。
     乱数点の最大誤差は、理論値以下（丸め 1e-12 を許す）で、理論値の 0.999 倍以上。
     2乗誤差の平均 m と理論値 h^4/30 の差が z*SE 以下。比較は 7×3=21 個なので、
     z は両側確率 0.005/21 の点。あわせて SE <= 0.02*h^4/30。
  3. (B) 格子上の最大誤差が h^2/8 以下で、n>=16 では 0.99*h^2/8 以上。
  4. (A)(B) の log(最大誤差) の log n への回帰の傾き（n>=16）が -2.02 以上 -1.98 以下。
  5. (C) 格子上の最大誤差と sqrt(h)/4 の相対差が 1e-9 以下で、傾きが -0.52 以上 -0.48 以下。
失敗の条件：上のどれかが1つでも外れれば不合格として、非0で終わる。
"""
import sys

import numpy as np
import scipy
from scipy import stats

NS = [4, 8, 16, 32, 64, 128, 256]
M = 200_000


def relu_net(f, a, b, n):
    """本文の重み。戻り値は (c0, ReLU の位置 x_i, 係数 c_i)。"""
    x = a + (b - a) * np.arange(n + 1) / n
    y = f(x)
    s = np.diff(y) / np.diff(x)
    return y[0], x[:-1], np.concatenate([s[:1], np.diff(s)])


def evaluate(net, t):
    c0, pos, coef = net
    out = np.full_like(t, c0)
    for p, c in zip(pos, coef):  # 素子ごとに足す（網の順伝播そのもの）
        out += c * np.maximum(t - p, 0.0)
    return out


def interp(f, a, b, n, t):
    x = a + (b - a) * np.arange(n + 1) / n
    return np.interp(t, x, f(x))


def main():
    print("python", sys.version.split()[0], "numpy", np.__version__, "scipy", scipy.__version__)
    z = stats.norm.isf(0.005 / 21 / 2)
    seeds = np.random.SeedSequence(20261231).spawn(3)
    uniforms = [np.random.default_rng(s).random(M) for s in seeds]
    cases = {"x^2": (np.square, 0.0, 1.0), "sin": (np.sin, 0.0, np.pi), "sqrt": (np.sqrt, 0.0, 1.0)}
    fails = []
    emax = {k: [] for k in cases}
    for n in NS:
        for name, (f, a, b) in cases.items():
            h = (b - a) / n
            net = relu_net(f, a, b, n)
            grid = a + (b - a) * np.arange(64 * n + 1) / (64 * n)
            g = evaluate(net, grid)
            agree = np.max(np.abs(g - interp(f, a, b, n, grid)))
            e = np.max(np.abs(g - f(grid)))
            emax[name].append(e)
            if agree > 1e-10:
                fails.append((name, n, "agree", agree))
            if name == "x^2":
                th = h**2 / 4
                if abs(e / th - 1) > 1e-9:
                    fails.append((name, n, "max", e / th))
                sq_th = h**4 / 30
                for k, u in enumerate(uniforms):
                    gu = evaluate(net, u)
                    if np.max(np.abs(gu - interp(f, a, b, n, u))) > 1e-10:
                        fails.append((name, n, "agree-random", k))
                    err = gu - u**2
                    top = np.max(np.abs(err))
                    mse = np.mean(err**2)
                    se = np.std(err**2, ddof=1) / np.sqrt(M)
                    if not (0.999 * th <= top <= th + 1e-12):
                        fails.append((name, n, "max-random", k, top / th))
                    if abs(mse - sq_th) > z * se or se > 0.02 * sq_th:
                        fails.append((name, n, "mse", k, (mse - sq_th) / se, se / sq_th))
                    print(f"  x^2 n={n:3d} seed{k}: max/th={top/th:.6f} mse/th={mse/sq_th:.5f} "
                          f"SE/th={se/sq_th:.5f} dev={(mse-sq_th)/se:+.2f}SE")
            elif name == "sin":
                th = h**2 / 8
                if e > th + 1e-12 or (n >= 16 and e < 0.99 * th):
                    fails.append((name, n, "bound", e / th))
                for u in uniforms:
                    t = np.pi * u
                    gt = evaluate(net, t)
                    if np.max(np.abs(gt - interp(f, a, b, n, t))) > 1e-10 or np.max(np.abs(gt - np.sin(t))) > th + 1e-12:
                        fails.append((name, n, "random"))
            else:
                th = np.sqrt(h) / 4
                if abs(e / th - 1) > 1e-9:
                    fails.append((name, n, "max", e / th))
            print(f"{name:5s} n={n:3d} max_err={e:.6e} net-interp={agree:.1e}")
    for name, lo, hi in [("x^2", -2.02, -1.98), ("sin", -2.02, -1.98), ("sqrt", -0.52, -0.48)]:
        slope = np.polyfit(np.log(NS[2:]), np.log(emax[name][2:]), 1)[0]
        print(f"slope {name}: {slope:.5f}")
        if not lo <= slope <= hi:
            fails.append((name, "slope", slope))
    print(f"z = {z:.3f}")
    print("FAIL" if fails else "PASS", fails[:10])
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
