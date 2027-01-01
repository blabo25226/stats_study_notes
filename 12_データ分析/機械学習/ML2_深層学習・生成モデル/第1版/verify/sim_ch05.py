"""ML2 第5章の数値実験。numpy と matplotlib だけを使う。

以下の目的・設定・合格基準・失敗の条件・乱数の種は、最初の実行の前に書いて固定した。

(A) 長さ32の周期的な信号の中に、模様 v=(1,1,-1,1,1) があるかを当てる2値分類。
    x = 雑音 N(0, 0.6^2 I) + (y=1 のとき) S^p v（p は 0..31 の一様）、y は確率1/2ずつ。
    CNN  : 幅5の核8個（巡回）-> ReLU -> 大域最大値プーリング -> 線形
    全結合: 素子8個の1隠れ層（ReLU）-> 線形
    目的関数は訓練標本のロジスティック損失の平均（罰則なし）。全バッチの Adam（刻み0.02、400歩）。
    訓練標本 50, 200, 800、試験標本 4000、種 0..4。両方の網は同じ訓練・試験データを使う。
    合格基準 A1: 訓練標本200で、試験誤り率の差（全結合 - CNN）の種についての平均が、その標準誤差の2倍より大きい。
(C) 負の対照。模様は必ずあり、ラベルは p<16 かどうか。訓練標本800、試験標本4000、種 0..4。
    合格基準 C1: CNN の試験正解率が、どの種でも |正解率 - 0.5| <= 4*sqrt(0.25/4000)。
(B) ||dh_T/dh_t|| (T=40) を k=T-t に対して調べる。種 0,1,2。
    (B1) tanh、||W||=0.9（d=20、入力は N(0,I_3)）: すべての k で norm <= 0.9^k (1+1e-10)。
    (B2) 1次元 h_t=tanh(2 h_{t-1})、h_0=0.1: k=30 で norm <= 0.2^30。
    (B3) 直交行列の線形: すべての k で |norm-1| <= 1e-10。
    (B4) スペクトル半径1.1の線形: すべての k で norm >= 1.1^k (1-1e-8)。
失敗の条件: 上の基準のどれかが成り立たなければ、非0で終了する。基準は結果を見た後で変えない。
"""
import pathlib
import platform
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

N, SIG, WID, M = 32, 0.6, 5, 8
V = np.array([1.0, 1.0, -1.0, 1.0, 1.0])
IDX = (np.arange(N)[:, None] - np.arange(WID)[None, :]) % N  # (a*x)_i = sum_k a_k x_{i-k}


def make_data(rng, n, task):
    x = rng.normal(0.0, SIG, (n, N))
    p = rng.integers(0, N, n)
    has = rng.integers(0, 2, n) if task == "detect" else np.ones(n, dtype=int)
    rows = np.nonzero(has)[0]
    x[rows[:, None], (p[rows][:, None] + np.arange(WID)) % N] += V
    y = has if task == "detect" else (p < N // 2).astype(int)
    return x, y.astype(float)


def init(rng, kind):
    if kind == "cnn":
        return [rng.normal(0, np.sqrt(2 / WID), (M, WID)), np.zeros(M),
                rng.normal(0, 1 / np.sqrt(M), M), np.zeros(1)]
    return [rng.normal(0, np.sqrt(2 / N), (M, N)), np.zeros(M),
            rng.normal(0, 1 / np.sqrt(M), M), np.zeros(1)]


def forward(kind, th, x):
    W, b, v, c = th
    if kind == "cnn":
        win = x[:, IDX]                              # (n, N, WID)
        a = np.einsum("nik,mk->nim", win, W) + b     # (n, N, M)
        h = np.maximum(a, 0)
        arg = h.argmax(axis=1)                       # (n, M)
        z = np.take_along_axis(h, arg[:, None, :], axis=1)[:, 0, :]
        cache = (win, a, arg)
    else:
        a = x @ W.T + b
        z = np.maximum(a, 0)
        cache = (x, a, None)
    return z @ v + c[0], z, cache


def loss_grad(kind, th, x, y):
    W, b, v, c = th
    s, z, cache = forward(kind, th, x)
    n = len(y)
    loss = np.mean(np.logaddexp(0, s) - y * s)
    r = (0.5 * (1 + np.tanh(s / 2)) - y) / n
    dz = r[:, None] * v[None, :]
    if kind == "cnn":
        win, a, arg = cache
        a_max = np.take_along_axis(a, arg[:, None, :], axis=1)[:, 0, :]
        d = dz * (a_max > 0)                                   # (n, M)
        gW = np.einsum("nm,nmk->mk", d, win[np.arange(n)[:, None], arg])
        gb = d.sum(0)
    else:
        xx, a, _ = cache
        d = dz * (a > 0)
        gW = d.T @ xx
        gb = d.sum(0)
    return loss, [gW, gb, z.T @ r, np.array([r.sum()])]


def train(kind, th, x, y, steps=400, lr=0.02):
    m = [np.zeros_like(p) for p in th]
    s = [np.zeros_like(p) for p in th]
    for t in range(1, steps + 1):
        _, g = loss_grad(kind, th, x, y)
        for j, gj in enumerate(g):
            m[j] = 0.9 * m[j] + 0.1 * gj
            s[j] = 0.999 * s[j] + 0.001 * gj * gj
            th[j] = th[j] - lr * (m[j] / (1 - 0.9 ** t)) / (np.sqrt(s[j] / (1 - 0.999 ** t)) + 1e-8)
    return th


def one_run(args):
    task, n, seed = args
    rng = np.random.default_rng([seed, n, 0 if task == "detect" else 1])
    xtr, ytr = make_data(rng, n, task)
    xte, yte = make_data(rng, 4000, task)
    out = {}
    for kind in ("cnn", "fc"):
        th = train(kind, init(rng, kind), xtr, ytr)
        s, _, _ = forward(kind, th, xte)
        out[kind] = float(np.mean((s > 0) != (yte > 0.5)))
    return task, n, seed, out


def grad_norms(W, hs_deriv):
    """hs_deriv[s-1]=phi'(a_s)。k=0..T について ||D_T W ... D_{T-k+1} W||。"""
    T = len(hs_deriv)
    J = np.eye(len(W))
    out = [1.0]
    for s in range(T, 0, -1):
        J = J @ (hs_deriv[s - 1][:, None] * W)
        out.append(float(np.linalg.norm(J, 2)))
    return np.array(out)


def part_b():
    T, d = 40, 20
    k = np.arange(T + 1)
    res, ok = {}, {"B1": True, "B3": True, "B4": True}
    for seed in range(3):
        rng = np.random.default_rng(100 + seed)
        W = rng.normal(size=(d, d))
        W *= 0.9 / np.linalg.norm(W, 2)
        U = rng.normal(size=(d, 3))
        U /= np.linalg.norm(U, 2)
        h, der = np.zeros(d), []
        for _ in range(T):
            h = np.tanh(W @ h + U @ rng.normal(size=3))
            der.append(1 - h * h)
        n1 = grad_norms(W, der)
        ok["B1"] &= bool(np.all(n1 <= 0.9 ** k * (1 + 1e-10)))
        Q, _ = np.linalg.qr(rng.normal(size=(d, d)))
        n3 = grad_norms(Q, [np.ones(d)] * T)
        ok["B3"] &= bool(np.max(np.abs(n3 - 1)) <= 1e-10)
        A = rng.normal(size=(d, d))
        A *= 1.1 / np.max(np.abs(np.linalg.eigvals(A)))
        n4 = grad_norms(A, [np.ones(d)] * T)
        ok["B4"] &= bool(np.all(n4 >= 1.1 ** k * (1 - 1e-8)))
        res[seed] = (n1, n3, n4)
        print(f"B seed {seed}: tanh0.9 k=40 {n1[-1]:.2e}, orth max|n-1| {np.max(np.abs(n3-1)):.1e}, rho1.1 k=40 {n4[-1]:.2e}")
    h, der = 0.1, []
    for _ in range(T):
        h = np.tanh(2 * h)
        der.append(np.array([1 - h * h]))
    n2 = grad_norms(np.array([[2.0]]), der)
    ok["B2"] = bool(n2[30] <= 0.2 ** 30)
    print(f"B2: k=30 {n2[30]:.2e}, k=40 {n2[40]:.2e}, max over k>=30 {n2[30:].max():.2e}")
    return k, res, n2, ok


def plot(k, res, n2):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n1, n3, n4 = res[0]
    plt.rcParams.update({"font.size": 10})
    fig, ax = plt.subplots(figsize=(6.0, 3.2))
    ax.semilogy(k, n4, "-", color="#A12A2A", label=r"(iv) linear, $\rho(W)=1.1$")
    ax.semilogy(k, n3, "-", color="#2E6B30", label=r"(iii) linear, $W$ orthogonal")
    ax.semilogy(k, 0.9 ** k, ":", color="black", label=r"bound $0.9^k$")
    ax.semilogy(k, n1, "-", color="#1F4E79", label=r"(i) tanh, $\|W\|=0.9$")
    ax.semilogy(k, n2, "--", color="#B35C00", label=r"(ii) tanh, $w=2$, $h_0=0.1$")
    ax.set_xlabel(r"$k=T-t$  $(T=40)$")
    ax.set_ylabel(r"$\|\partial h_T/\partial h_t\|$")
    ax.legend(fontsize=8, loc="lower left", frameon=False)
    fig.tight_layout()
    out = pathlib.Path(__file__).resolve().parent.parent / "figs" / "ch05_grad.pdf"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out)


def main():
    print("python", platform.python_version(), "numpy", np.__version__)
    jobs = [("detect", n, s) for n in (50, 200, 800) for s in range(5)] + [("half", 800, s) for s in range(5)]
    with ProcessPoolExecutor(max_workers=6) as ex:
        results = list(ex.map(one_run, jobs))
    ok = {}
    for n in (50, 200, 800):
        r = [o for t, m, _, o in results if t == "detect" and m == n]
        c = np.array([o["cnn"] for o in r])
        f = np.array([o["fc"] for o in r])
        dif = f - c
        se = lambda a: a.std(ddof=1) / np.sqrt(len(a))
        print(f"A n={n}: cnn {c.mean():.4f} (se {se(c):.4f}) fc {f.mean():.4f} (se {se(f):.4f}) diff {dif.mean():.4f} (se {se(dif):.4f})")
        if n == 200:
            ok["A1"] = bool(dif.mean() > 2 * se(dif))
    r = [o for t, _, _, o in results if t == "half"]
    acc = np.array([1 - o["cnn"] for o in r])
    acc_fc = np.array([1 - o["fc"] for o in r])
    print("C cnn acc", np.round(acc, 4), "fc acc", np.round(acc_fc, 4))
    ok["C1"] = bool(np.all(np.abs(acc - 0.5) <= 4 * np.sqrt(0.25 / 4000)))
    k, res, n2, okb = part_b()
    ok.update(okb)
    plot(k, res, n2)
    print("criteria:", ok)
    sys.exit(0 if all(ok.values()) else 1)


if __name__ == "__main__":
    main()
