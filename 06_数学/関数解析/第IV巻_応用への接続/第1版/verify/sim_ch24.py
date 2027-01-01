"""第24章の数値実験: SDE の見本路の自己相関の減衰の速さと、生成作用素の固有値 lambda_1 の比較。

(結果を見る前に固定した設定と基準)
モデル: dX = -U'(X) dt + sqrt(2 kT) dW、U = (x^2-1)^2/4、kT = 0.1、gamma = 1。
理論値: -L の2番目の固有値 lambda_1(差分の対称行列。格子4000)。
        定常な初期値で C(t)=E[sign X_0 sign X_t] は、速いモードが消えた後 const*exp(-lambda_1 t)。
推定量: lam_hat = log(C(t1)/C(t2))/(t2-t1)、t1 = 5、t2 = 25。
離散化: オイラー・丸山、dt = 0.005。初期値は不変分布から逆関数法で作る。
乱数: SeedSequence(20260024).spawn(10)。組ごとに10000本(合計100000本)。
標準誤差: 10組の lam_hat の標準偏差/sqrt(10)。
合否: (1) |lam_hat - lambda_1| <= 2.81*SE、(2) SE <= 0.02*lambda_1。両方を満たせば合格。
合格しなくても、シードや基準は変えない。
失敗条件の対照: t1 = 0、t2 = 0.5(井戸の中の速いモードが混ざる)では、lambda_1 より
大きい値が出る。この対照には合否を付けない。
"""
import platform
from concurrent.futures import ProcessPoolExecutor

import matplotlib
import numpy as np
from scipy import linalg

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from pathlib import Path  # noqa: E402

KT, DT, NPATH = 0.1, 0.005, 10000
TIMES = [0.0, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0, 15.0, 20.0, 25.0]


def U(x):
    return (x * x - 1) ** 2 / 4


def lambda1(n=4000, lo=-2.6, hi=2.6):
    h = (hi - lo) / n
    x = lo + h * (np.arange(n) + 0.5)
    ph, mid = U(x) / KT, U(x[:-1] + h / 2) / KT
    up = KT / h**2 * np.exp(-(mid - ph[:-1]))
    dn = KT / h**2 * np.exp(-(mid - ph[1:]))
    diag = np.zeros(n)
    diag[:-1] += up
    diag[1:] += dn
    return linalg.eigh_tridiagonal(diag, -np.sqrt(up * dn), select="i", select_range=(0, 1))[0][1]


def group(seq):
    rng = np.random.default_rng(seq)
    grid = np.linspace(-2.6, 2.6, 20001)
    cdf = np.cumsum(np.exp(-U(grid) / KT))
    cdf /= cdf[-1]
    x = np.interp(rng.random(NPATH), cdf, grid)
    s0 = np.sign(x)
    want = {int(round(t / DT)): i for i, t in enumerate(TIMES)}
    C = np.zeros(len(TIMES))
    sd = np.sqrt(2 * KT * DT)
    for k in range(int(round(TIMES[-1] / DT)) + 1):
        if k in want:
            C[want[k]] = np.mean(s0 * np.sign(x))
        x = x + DT * (x - x**3) + sd * rng.standard_normal(NPATH)
    return C


def main():
    print("python", platform.python_version(), "numpy", np.__version__)
    lam = lambda1()
    with ProcessPoolExecutor(max_workers=8) as ex:
        C = np.array(list(ex.map(group, np.random.SeedSequence(20260024).spawn(10))))
    i1, i2 = TIMES.index(5.0), TIMES.index(25.0)
    est = np.log(C[:, i1] / C[:, i2]) / 20.0
    m, se = est.mean(), est.std(ddof=1) / np.sqrt(len(est))
    print(f"lambda1={lam:.6f} lam_hat={m:.6f} SE={se:.6f} (lam_hat-lambda1)/SE={(m-lam)/se:.2f} SE/lambda1={se/lam:.4f}")
    j = TIMES.index(0.5)
    short = np.log(C[:, 0] / C[:, j]) / 0.5
    print(f"control t1=0,t2=0.5: {short.mean():.4f} (lambda1 の {short.mean()/lam:.2f} 倍)")
    passed = abs(m - lam) <= 2.81 * se and se <= 0.02 * lam
    print("PASS" if passed else "FAIL")

    mean = C.mean(axis=0)
    fig, ax = plt.subplots(figsize=(5.6, 3.0))
    t = np.linspace(0, 25, 200)
    A = mean[i1] * np.exp(lam * 5.0)
    ax.plot(t, A * np.exp(-lam * t), "k-", lw=1, label=r"$A e^{-\lambda_1 t}$")
    ax.plot(TIMES, mean, "o", ms=4, label="sample paths")
    ax.set_yscale("log")
    ax.set_yticks([0.4, 0.5, 0.6, 0.8, 1.0])
    ax.set_yticklabels(["0.4", "0.5", "0.6", "0.8", "1.0"])
    ax.minorticks_off()
    ax.set_xlabel("$t$")
    ax.set_ylabel("$C(t)$")
    ax.legend(fontsize=8)
    fig.tight_layout()
    out = Path(__file__).resolve().parent.parent / "figs" / "ch24_acf.pdf"
    fig.savefig(out)
    print("fig", out.name, "C:", np.round(mean, 4).tolist())


if __name__ == "__main__":
    main()
