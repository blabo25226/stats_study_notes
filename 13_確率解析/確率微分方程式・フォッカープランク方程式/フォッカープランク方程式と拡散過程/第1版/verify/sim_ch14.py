"""第14章の数値実験: 評価点 alpha の1段核。

方程式: dX = b(X)dt + dW, b(x)=2 sin x, X_0=0.5, T=1。
実験1（離散化の誤差）: 陰的な alpha 法 Y と、オイラー・丸山法 X を同じ正規乱数で動かし、
  e(h) = (E max_k |Y_k-X_k|^2)^{1/2} を h=1/16,1/32,1/64,1/128 で推定する。経路数 20000。
  理論（定理）: e(h) <= C h。
  合格: alpha=0.5, 1 のそれぞれで、log e の log h に対する回帰の傾きが [0.85, 1.15]。
実験2（規格化の因子を落とした場合）: alpha=1, h=1/256。因子 J を落とした核の全質量は
  E_{alpha法}[prod 1/J]。比べる量は E exp(alpha ∫ b'(X_t)dt)（独立な乱数のオイラー・丸山法、同じ h）。
  経路数はそれぞれ 40000。
  合格: 2つの推定値の差が合成標準誤差の3倍以内、合成標準誤差が推定値の2%以下、
        かつ全質量が 1 から標準誤差の10倍より離れている。
シード: 2026123101, 2026123102, 2026123103（独立な流れは SeedSequence.spawn）。
失敗条件: どれか1つのシードでも上の基準を外れたら不合格とし、そのまま記録する。
（基準は実行の前に書いた。）
"""
import sys
import numpy as np

b = lambda x: 2.0 * np.sin(x)
db = lambda x: 2.0 * np.cos(x)
X0, T = 0.5, 1.0


def implicit_step(y, h, al, z):
    """xi = h b(y+al xi) + sqrt(h) z を反復で解く（h*al*2<1 で縮小写像）。"""
    w = np.sqrt(h) * z
    xi = w.copy()
    for _ in range(12):
        xi = h * b(y + al * xi) + w
    return xi


def coupling(rng, n, al, M):
    h = T / n
    x = np.full(M, X0)
    y = x.copy()
    worst = np.zeros(M)
    for _ in range(n):
        z = rng.standard_normal(M)
        x = x + h * b(x) + np.sqrt(h) * z
        y = y + implicit_step(y, h, al, z)
        worst = np.maximum(worst, np.abs(y - x))
    return np.sqrt(np.mean(worst**2))


def mass(rng, n, al, M, scheme):
    h = T / n
    y = np.full(M, X0)
    logw = np.zeros(M)
    for _ in range(n):
        z = rng.standard_normal(M)
        if scheme == "alpha":
            xi = implicit_step(y, h, al, z)
            logw -= np.log(1 - al * h * db(y + al * xi))
            y = y + xi
        else:
            logw += al * h * db(y)
            y = y + h * b(y) + np.sqrt(h) * z
    w = np.exp(logw)
    return w.mean(), w.std(ddof=1) / np.sqrt(M)


def main():
    print("numpy", np.__version__)
    ok = True
    ns = [16, 32, 64, 128]
    for seed in [2026123101, 2026123102, 2026123103]:
        streams = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(4)]
        for al, rng in zip([0.5, 1.0], streams[:2]):
            e = [coupling(rng, n, al, 20000) for n in ns]
            slope = np.polyfit(np.log([T / n for n in ns]), np.log(e), 1)[0]
            good = 0.85 <= slope <= 1.15
            ok &= good
            print(f"seed {seed} alpha={al}: e(h)=" + " ".join(f"{v:.4f}" for v in e) + f" slope={slope:.3f} {'pass' if good else 'FAIL'}")
        m1, s1 = mass(streams[2], 256, 1.0, 40000, "alpha")
        m2, s2 = mass(streams[3], 256, 1.0, 40000, "sde")
        se = np.hypot(s1, s2)
        good = abs(m1 - m2) <= 3 * se and se <= 0.02 * m2 and abs(m1 - 1) > 10 * s1
        ok &= good
        print(f"seed {seed} mass without J={m1:.4f}({s1:.4f})  E exp={m2:.4f}({s2:.4f})  diff/SE={(m1-m2)/se:+.2f} {'pass' if good else 'FAIL'}")
    print("ALL PASS" if ok else "SOME FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
