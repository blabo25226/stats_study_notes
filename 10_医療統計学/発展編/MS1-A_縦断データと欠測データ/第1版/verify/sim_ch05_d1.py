"""MS1-A 第5章 演習 enshu:05-D1 の解答の実験：拡散過程のデータ拡大で、足す点を増やしたときの変化。

実行の前に決めたこと（結果を見て変えない）。シード 20261231（データと各 M の連鎖は SeedSequence で分ける）。
  モデル：dX = -theta X dt + sigma dW。真値 theta=1、sigma=1。観測は間隔 0.5 で 101 点（定常分布から出発し、
  推移分布を使って正確に作る）。事前分布は p(theta, sigma^2) ∝ 1/sigma^2。
  データ拡大：各区間を M 等分し、オイラー近似の下で、間の点（正規の橋を正確に引く）と (theta, sigma^2) を交互に引く。
  M = 1, 5, 20, 50。反復 120000 回、最初の 5000 回を捨てる。
  比べる相手：推移分布を使った尤度の事後分布（格子で数値積分）。
  自己相関時間は 1+2*sum rho_k を、窓 W >= 5*tau となる最初の W で打ち切って推定する。
"""
import json
import pathlib
from concurrent.futures import ProcessPoolExecutor

import numpy as np

THETA, SIGMA, DT, N = 1.0, 1.0, 0.5, 100
ITER, BURN, SEED = 120000, 5000, 20261231
MS = (1, 5, 20, 50)


def make_data(rng):
    a = np.exp(-THETA * DT)
    s = SIGMA * np.sqrt((1 - a * a) / (2 * THETA))
    x = np.empty(N + 1)
    x[0] = rng.standard_normal() * SIGMA / np.sqrt(2 * THETA)
    for i in range(N):
        x[i + 1] = a * x[i] + s * rng.standard_normal()
    return x


def exact_posterior(x):
    th = np.linspace(0.02, 5.0, 1200)
    v = np.linspace(0.2, 3.0, 1200)
    x0, x1 = x[:-1], x[1:]
    a = np.exp(-th * DT)
    rss = (x1 @ x1) - 2 * a * (x0 @ x1) + a * a * (x0 @ x0)
    g = (1 - a * a) / (2 * th)
    var = g[:, None] * v[None, :]
    lp = -0.5 * N * np.log(var) - 0.5 * rss[:, None] / var - np.log(v)[None, :]
    w = np.exp(lp - lp.max())
    w /= w.sum()
    # 格子の端に残る確率（打ち切りの影響の目安）
    edge = w[-1].sum() + w[:, -1].sum() + w[0].sum() + w[:, 0].sum()
    return float(w.sum(1) @ th), float(w.sum(0) @ v), float(edge)


def iat(z):
    z = z - z.mean()
    n = len(z)
    f = np.fft.rfft(z, 2 * n)
    c = np.fft.irfft(f * np.conj(f))[:n]
    tau = 2 * np.cumsum(c / c[0]) - 1
    w = int(np.argmax(np.arange(n) >= 5 * tau))
    return float(tau[w])


def chain(arg):
    M, x, seed = arg
    rng = np.random.default_rng(seed)
    d = DT / M
    x0, x1 = x[:-1], x[1:]
    theta, v = 1.0, 1.0
    k = np.arange(1, M + 1)
    path = np.empty((N, M + 1))
    path[:, 0], path[:, M] = x0, x1
    out = np.empty((ITER, 2))
    neg = 0
    for it in range(ITER):
        if M > 1:
            a = 1 - theta * d
            ak = a ** k
            y = ak * (x0[:, None] + np.cumsum(np.sqrt(v * d) * rng.standard_normal((N, M)) / ak, axis=1))
            V = np.cumsum(a ** (2 * (k - 1)))
            path[:, 1:M] = y[:, :-1] + (a ** (M - k[:-1]) * V[:-1] / V[-1]) * (x1 - y[:, -1])[:, None]
        u = path[:, :-1].ravel()
        du = np.diff(path, axis=1).ravel()
        uu, ud = u @ u, u @ du
        rss = du @ du - ud * ud / uu
        v = rss / d / rng.chisquare(N * M - 1)
        theta = -ud / (d * uu) + np.sqrt(v / (d * uu)) * rng.standard_normal()
        neg += theta <= 0
        out[it] = theta, v
    out = out[BURN:]
    res = {"M": M, "theta_nonpositive": int(neg)}
    for j, name in enumerate(("theta", "v")):
        z = out[:, j]
        t = iat(z)
        res[name] = {"mean": float(z.mean()), "sd": float(z.std()), "iat": t,
                     "mcse": float(z.std() * np.sqrt(t / len(z)))}
    return res


def main():
    ss = np.random.SeedSequence(SEED).spawn(1 + len(MS))
    x = make_data(np.random.default_rng(ss[0]))
    th, v, edge = exact_posterior(x)
    with ProcessPoolExecutor(len(MS)) as ex:
        chains = list(ex.map(chain, [(M, x, s) for M, s in zip(MS, ss[1:])]))
    out = {"seed": SEED, "iter": ITER, "burn": BURN, "exact": {"theta": th, "v": v, "edge": edge},
           "chains": chains}
    pathlib.Path(__file__).with_name("sim_ch05_d1_result.json").write_text(
        json.dumps(out, indent=1), encoding="utf-8")
    print("exact", round(th, 4), round(v, 4), "edge", edge)
    for c in chains:
        print(c["M"], c["theta_nonpositive"], {n: {k: round(c[n][k], 4) for k in c[n]} for n in ("theta", "v")})


if __name__ == "__main__":
    main()
