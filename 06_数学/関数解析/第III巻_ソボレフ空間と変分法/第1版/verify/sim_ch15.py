"""第15章の数値実験（乱数は使わない）。周期の箱 [-L, L) で (1 - d^2/dx^2) u = f を N 個のフーリエ係数で解く。

理論（実行の前に導く）:
  (A) f = max(1-|x|, 0)、係数は厳密値。u の係数 ~ |k|^-4 なので u in H^s (s<7/2)、打ち切りの L^2 誤差は N^{-7/2}。
  (B) f = delta（格子点1つに 1/h）。係数は 1/(2L) で厳密。u の係数 ~ |k|^-2、s<3/2、誤差は N^{-3/2}。
  (C) f を格子点の値から FFT。折り返しで係数の誤差が h^2 の大きさになるので、誤差は N^{-2}。
N = 2^7, ..., 2^12。標本数・シード・統計誤差はない。

合否の基準（実行の前に固定）:
  隣り合う N の誤差の比から求めた次数 log2(e_N / e_2N) の最後の3つがすべて
  (A) [3.4, 3.6]、(B) [1.45, 1.55]、(C) [1.9, 2.1] に入ること。
  あわせて (B) の解（N=2^12）と厳密解 cosh(L-|x|)/(2 sinh L) の格子点の差の最大値が 1e-3 以下であること。
失敗条件: 1つの N の誤差だけから次数を判断すること。解の滑らかさだけから (C) に N^{-7/2} を期待すること。
"""
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy

print(f"Python {sys.version.split()[0]}, NumPy {np.__version__}, SciPy {scipy.__version__}")

L = 8.0
K = 2 ** 21                      # 打ち切りの尾を足す上限
FIG = pathlib.Path(__file__).resolve().parent.parent / "figs" / "ch15_fft.pdf"
Ns = [2 ** j for j in range(7, 13)]

k_all = np.arange(-K, K)
xi_all = np.pi * k_all / L


def coef_hat(xi):
    return np.sinc(xi / (2 * np.pi)) ** 2 / (2 * L)      # np.sinc(t) = sin(pi t)/(pi t)


def err_from(u_exact_all, N, u_num_window):
    """窓 [-N/2, N/2) の係数の誤差と、窓の外の厳密な係数の L^2 ノルム。"""
    lo, hi = K - N // 2, K + N // 2
    diff = np.sum(np.abs(u_num_window - u_exact_all[lo:hi]) ** 2)
    tail = np.sum(np.abs(u_exact_all[:lo]) ** 2) + np.sum(np.abs(u_exact_all[hi:]) ** 2)
    return np.sqrt(2 * L * (diff + tail))


u_hat = coef_hat(xi_all) / (1 + xi_all ** 2)
u_delta = 1 / (2 * L) / (1 + xi_all ** 2)

errs = {"A": [], "B": [], "C": []}
for N in Ns:
    h = 2 * L / N
    x = -L + h * np.arange(N)
    k = np.arange(-N // 2, N // 2)
    xi = np.pi * k / L
    lo, hi = K - N // 2, K + N // 2
    errs["A"].append(err_from(u_hat, N, u_hat[lo:hi]))
    errs["B"].append(err_from(u_delta, N, u_delta[lo:hi]))
    f = np.maximum(1 - np.abs(x), 0)
    # c_k = (1/N) sum_j f(x_j) exp(-i xi_k x_j)。x_j = -L + h j なので (-1)^k が付く
    c = np.fft.fftshift(np.fft.fft(f)) / N * (-1.0) ** k
    errs["C"].append(err_from(u_hat, N, c / (1 + xi ** 2)))

bounds = {"A": (3.4, 3.6), "B": (1.45, 1.55), "C": (1.9, 2.1)}
ok = True
for key, e in errs.items():
    orders = np.log2(np.array(e[:-1]) / np.array(e[1:]))
    good = all(bounds[key][0] <= o <= bounds[key][1] for o in orders[-3:])
    ok &= good
    print(key, "errors", " ".join(f"{v:.3e}" for v in e))
    print(key, "orders", " ".join(f"{o:.3f}" for o in orders), "PASS" if good else "FAIL")

# delta の場合を実空間の厳密解と比べる（別の方法）
N = Ns[-1]
h = 2 * L / N
x = -L + h * np.arange(N)
g = np.zeros(N)
g[N // 2] = 1 / h
xi = 2 * np.pi * np.fft.fftfreq(N, d=h)
u_num = np.fft.ifft(np.fft.fft(g) / (1 + xi ** 2)).real
u_ex = np.cosh(L - np.abs(x)) / (2 * np.sinh(L))
sup = np.max(np.abs(u_num - u_ex))
print(f"sup error against exact periodic solution: {sup:.3e}", "PASS" if sup <= 1e-3 else "FAIL")
ok &= sup <= 1e-3

FIG.parent.mkdir(exist_ok=True)
plt.figure(figsize=(5.2, 3.4))
labels = {"A": "hat, exact coefficients", "B": "delta", "C": "hat, sampled + FFT"}
slopes = {"A": 3.5, "B": 1.5, "C": 2.0}
marks = {"A": "o", "B": "s", "C": "^"}
for key, e in errs.items():
    plt.loglog(Ns, e, marks[key] + "-", label=labels[key])
    plt.loglog(Ns, e[0] * (np.array(Ns) / Ns[0]) ** (-slopes[key]), "k:", lw=0.8)
plt.xticks(Ns, [str(n) for n in Ns])
plt.minorticks_off()
plt.xlabel("N")
plt.ylabel(r"$L^2$ error")
plt.legend(fontsize=8)
plt.tight_layout()
plt.savefig(FIG)
print("ALL PASS" if ok else "SOME FAIL")
sys.exit(0 if ok else 1)
