"""第7章 数値実験：3状態の系で、平衡の揺れから応答を予測し、実際に小さい力を入れた応答と比べる。

【実行前に決めた基準】
- 模型：beta=1、E=(0,0.5,1.2)、w_xy=k_xy exp(-(E_y-E_x)/2)、k01=1、k12=0.5、k02=0.3 (s^-1)、B=A=(0,1,2)、
  力 f を入れた率は w_xy exp(f(B_y-B_x)/2)。f=0.2。観測時刻 t=0.25,0.5,1,2,4 s。
- 直接法。平衡の記録 N=4e5 本で相関 C(t)、+f と -f を時刻0で入れた記録を N 本ずつで応答。
- シードは 71,72,73。合格：すべてのシードと時刻で
  (1) |C^ - C 厳密| <= 3.5 SE、(2) |応答^ - 有限 f の厳密値| <= 3.5 SE、
  (3) |応答^ - beta(C^(0)-C^(t))| <= 3.5 sqrt(SE1^2+SE2^2)。
  （45点を同時に判定するので、1点ずつの3倍ではなく3.5倍にする。）
- 失敗条件：1点でも外れる。または有限の f による偏り |有限fの厳密値 - 線形の厳密値| が応答の SE を超える。
"""
import sys

import numpy as np
from scipy.linalg import expm

E = np.array([0.0, 0.5, 1.2])
K = {(0, 1): 1.0, (1, 2): 0.5, (0, 2): 0.3}
B = np.array([0.0, 1.0, 2.0])
A = B.copy()
F = 0.2
TS = np.array([0.25, 0.5, 1.0, 2.0, 4.0])
N = 400_000
SEEDS = (71, 72, 73)


def qmat(f):
    q = np.zeros((3, 3))
    for (x, y), k in K.items():
        for a, b in ((x, y), (y, x)):
            q[a, b] = k * np.exp(-(E[b] - E[a]) / 2 + f * (B[b] - B[a]) / 2)
    q -= np.diag(q.sum(1))
    return q


def canon(f=0.0):
    p = np.exp(-(E - f * B))
    return p / p.sum()


def c_exact(t):
    pi = canon()
    dA, dB = A - pi @ A, B - pi @ B
    return pi @ (dB * (expm(t * qmat(0)) @ dA))


def on_exact(t, f):
    pi = canon()
    return pi @ expm(t * qmat(f)) @ A


def gillespie(q, x0, ts, rng):
    """x0 から出た多数の記録を同時に進め、時刻 ts の状態を返す（直接法）。"""
    n = len(x0)
    out = np.empty((len(ts), n), dtype=np.int8)
    idx = np.arange(n)
    x = x0.copy()
    t = np.zeros(n)
    rate = -np.diag(q)
    cum = np.cumsum(q - np.diag(np.diag(q)), axis=1) / rate[:, None]
    k = np.zeros(n, dtype=int)  # 次に記録する時刻の番号
    while idx.size:
        xa = x[idx]
        tn = t[idx] + rng.exponential(1.0, idx.size) / rate[xa]
        for j, tj in enumerate(ts):
            m = (k[idx] == j) & (tn > tj)
            out[j, idx[m]] = xa[m]
            k[idx[m]] += 1
        u = rng.random(idx.size)
        x[idx] = (u[:, None] > cum[xa, :-1]).sum(1)
        t[idx] = tn
        idx = idx[k[idx] < len(ts)]
    return out


def run(seed, n=N):
    rng = np.random.default_rng(seed)
    cdf = np.cumsum(canon())
    draw = lambda: np.searchsorted(cdf, rng.random(n), side="right").clip(0, 2)
    x0 = draw()
    xt = gillespie(qmat(0), x0, TS, rng)
    a0 = A[x0]
    b0 = B[x0] - B[x0].mean()
    prod0 = (a0 - a0.mean()) * b0
    c0 = prod0.mean()
    C, Cse, pred, predse = [], [], [], []
    for j in range(len(TS)):
        a = A[xt[j]]
        prod = (a - a.mean()) * b0
        C.append(prod.mean())
        Cse.append(prod.std() / np.sqrt(n))
        d = prod0 - prod
        pred.append(c0 - prod.mean())
        predse.append(d.std() / np.sqrt(n))
    plus = gillespie(qmat(F), draw(), TS, rng)
    minus = gillespie(qmat(-F), draw(), TS, rng)
    resp = np.array([(A[plus[j]].mean() - A[minus[j]].mean()) / (2 * F) for j in range(len(TS))])
    respse = np.array([np.sqrt(A[plus[j]].var() / n + A[minus[j]].var() / n) / (2 * F) for j in range(len(TS))])
    return map(np.array, (C, Cse, resp, respse, pred, predse))


def main():
    C0 = c_exact(0.0)
    lin = np.array([C0 - c_exact(t) for t in TS])
    Cx = np.array([c_exact(t) for t in TS])
    fin = np.array([(on_exact(t, F) - on_exact(t, -F)) / (2 * F) for t in TS])
    res, zmax, respse_min = [], np.zeros(3), np.full(len(TS), np.inf)
    for s in SEEDS:
        C, Cse, resp, respse, pred, predse = run(s)
        z1 = np.abs(C - Cx) / Cse
        z2 = np.abs(resp - fin) / respse
        z3 = np.abs(resp - pred) / np.sqrt(respse**2 + predse**2)
        zmax = np.maximum(zmax, [z1.max(), z2.max(), z3.max()])
        respse_min = np.minimum(respse_min, respse)
        res.append((resp, pred, respse, predse))
        print(f"seed {s}: max z = {z1.max():.2f} {z2.max():.2f} {z3.max():.2f}")
    resp = np.mean([r[0] for r in res], axis=0)
    pred = np.mean([r[1] for r in res], axis=0)
    bias = fin - lin
    print("t, linear, response, prediction, bias, resp SE, pred SE")
    for j, t in enumerate(TS):
        print(f"{t:5.2f} {lin[j]:.4f} {resp[j]:.4f} {pred[j]:.4f} {bias[j]:+.5f} {res[0][2][j]:.4f} {res[0][3][j]:.4f}")
    print("max |z| (C, response, resp-pred):", np.round(zmax, 2))
    ok = zmax.max() <= 3.5 and np.all(np.abs(bias) <= respse_min)
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
