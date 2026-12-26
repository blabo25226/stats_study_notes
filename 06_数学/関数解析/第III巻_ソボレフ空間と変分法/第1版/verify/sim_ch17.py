"""第17章の数値実験（乱数は使わない）。1次の有限要素法の収束の次数。

実験1（1次元）: -((1+x)u')' + u = f, u(0)=u(1)=0, 厳密解 u = sin(πx)。
    理論: H^1 半ノルムの誤差 O(h)、L^2 誤差 O(h^2)（本文の定理「1次元の収束の次数」）。
    刻み h = 1/8, 1/16, 1/32, 1/64, 1/128。
実験2（2次元）: 直角二等辺三角形の一様な分割。境界値は厳密解の節点の値。
    (L) L字領域 (-1,1)^2 \\ [0,1]x[-1,0], u = r^{2/3} sin(2θ/3)（調和, f=0）。予想の次数 2/3。
    (S) 正方形 (0,1)^2, u = sin(πx) sin(πy)（対照）。予想の次数 1。
    刻み h = 1/8, 1/16, 1/32, 1/64。
標本数・シード・統計誤差はない。

合否の基準（実行の前に固定）:
  (a) 1次元: 最後の2段階の観測次数が H^1 で 0.95〜1.05、L^2 で 1.90〜2.10
  (b) 1次元: 剛性・質量・荷重の数値積分を3点と6点のガウス積分に取り替えたとき、
      各 h の H^1・L^2 誤差の相対差が 1% 以下
  (c) 2次元: 最後の2段階の H^1 誤差の観測次数が (L) で 0.60〜0.73、(S) で 0.95〜1.05
失敗条件: 1つの刻みの誤差の値だけから次数を判断すること。
"""
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import scipy
import scipy.sparse as sp
import scipy.sparse.linalg as spl

FIG = pathlib.Path(__file__).resolve().parent.parent / "figs" / "ch17_fem.pdf"


def fem1d(N, nq):
    h = 1.0 / N
    g, w = np.polynomial.legendre.leggauss(nq)
    s = (g + 1) / 2
    w = w / 2
    x0 = np.arange(N) * h
    x = x0[:, None] + h * s[None, :]
    p = 1 + x
    u = np.sin(np.pi * x)
    f = -np.pi * np.cos(np.pi * x) + (1 + x) * np.pi ** 2 * u + u
    phi = np.array([1 - s, s])                      # 2 x nq
    dphi = np.array([-1.0, 1.0]) / h
    K = np.zeros((N, 2, 2))
    F = np.zeros((N, 2))
    for i in range(2):
        F[:, i] = h * (f * phi[i]) @ w
        for j in range(2):
            K[:, i, j] = h * (p * dphi[i] * dphi[j] + phi[i] * phi[j]) @ w
    rows = np.array([[e, e, e + 1, e + 1] for e in range(N)]).ravel()
    cols = np.array([[e, e + 1, e, e + 1] for e in range(N)]).ravel()
    A = sp.csr_matrix((K.reshape(N, 4).ravel(), (rows, cols)), shape=(N + 1, N + 1))
    b = np.zeros(N + 1)
    np.add.at(b, np.arange(N), F[:, 0])
    np.add.at(b, np.arange(1, N + 1), F[:, 1])
    U = np.zeros(N + 1)
    U[1:N] = spl.spsolve(A[1:N, 1:N].tocsc(), b[1:N])
    # 誤差は常に10点のガウス積分で測る
    g, w = np.polynomial.legendre.leggauss(10)
    s = (g + 1) / 2
    w = w / 2
    x = x0[:, None] + h * s[None, :]
    uh = U[:-1, None] * (1 - s) + U[1:, None] * s
    duh = ((U[1:] - U[:-1]) / h)[:, None]
    e0 = np.sqrt(h * np.sum((np.sin(np.pi * x) - uh) ** 2 @ w))
    e1 = np.sqrt(h * np.sum((np.pi * np.cos(np.pi * x) - duh) ** 2 @ w))
    return e1, e0


def mesh(N, lshape):
    """一辺 h の正方形を対角線で2つに切る。lshape なら (-1,1)^2 から右下を除く（h=1/N）。"""
    lo, m = (-1.0, 2 * N) if lshape else (0.0, N)
    h = 1.0 / N
    idx = np.arange((m + 1) ** 2).reshape(m + 1, m + 1)   # idx[i,j]: x=lo+ih, y=lo+jh
    i, j = np.meshgrid(np.arange(m), np.arange(m), indexing="ij")
    keep = ~((i >= N) & (j < N)) if lshape else np.ones_like(i, bool)
    i, j = i[keep], j[keep]
    a, b, c, d = idx[i, j], idx[i + 1, j], idx[i + 1, j + 1], idx[i, j + 1]
    tri = np.vstack([np.c_[a, b, c], np.c_[a, c, d]])
    xs = lo + h * np.arange(m + 1)
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    pts = np.c_[X.ravel(), Y.ravel()]
    used = np.unique(tri)
    new = -np.ones(len(pts), int)
    new[used] = np.arange(len(used))
    return pts[used], new[tri]


def exact_L(x, y):
    r = np.hypot(x, y)
    th = np.mod(np.arctan2(y, x), 2 * np.pi)
    th = np.where((x > 0) & (np.abs(y) < 1e-14), 0.0, th)
    a = 2.0 / 3
    u = r ** a * np.sin(a * th)
    with np.errstate(divide="ignore", invalid="ignore"):
        ur = a * r ** (a - 1) * np.sin(a * th)
        ut = a * r ** (a - 1) * np.cos(a * th)
        ux = ur * np.cos(th) - ut * np.sin(th)
        uy = ur * np.sin(th) + ut * np.cos(th)
    return u, ux, uy


def exact_S(x, y):
    pi = np.pi
    return (np.sin(pi * x) * np.sin(pi * y), pi * np.cos(pi * x) * np.sin(pi * y),
            pi * np.sin(pi * x) * np.cos(pi * y))


# 三角形の上の7点（5次まで厳密）の積分則（重心座標と重み）
_a, _b = (6 - np.sqrt(15)) / 21, (6 + np.sqrt(15)) / 21
BARY = np.array([[1 / 3, 1 / 3, 1 / 3],
                 [_a, _a, 1 - 2 * _a], [_a, 1 - 2 * _a, _a], [1 - 2 * _a, _a, _a],
                 [_b, _b, 1 - 2 * _b], [_b, 1 - 2 * _b, _b], [1 - 2 * _b, _b, _b]])
WT = np.r_[9 / 40, [(155 - np.sqrt(15)) / 1200] * 3, [(155 + np.sqrt(15)) / 1200] * 3]


def refine(T, level):
    """重心座標の小三角形に level 回分割する（原点を含む要素の積分用）。"""
    tris = [np.eye(3)]
    for _ in range(level):
        out = []
        for t in tris:
            m01, m12, m20 = (t[0] + t[1]) / 2, (t[1] + t[2]) / 2, (t[2] + t[0]) / 2
            out += [np.array([t[0], m01, m20]), np.array([m01, t[1], m12]),
                    np.array([m20, m12, t[2]]), np.array([m01, m12, m20])]
        tris = out
    bary = np.vstack([BARY @ t for t in tris])
    wt = np.concatenate([WT / len(tris) for _ in tris])
    return bary, wt


def fem2d(N, lshape):
    pts, tri = mesh(N, lshape)
    P = pts[tri]                                    # ne x 3 x 2
    B = np.stack([P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]], axis=2)
    det = np.linalg.det(B)
    area = np.abs(det) / 2
    Binv = np.linalg.inv(B)
    gref = np.array([[-1, -1], [1, 0], [0, 1]], float)
    G = gref @ Binv                                 # ne x 3 x 2 : 形状関数の勾配
    K = area[:, None, None] * G @ G.transpose(0, 2, 1)
    n = len(pts)
    A = sp.csr_matrix((K.ravel(), (np.repeat(tri, 3, axis=1).ravel(), np.tile(tri, (1, 3)).ravel())),
                      shape=(n, n))
    x, y = pts[:, 0], pts[:, 1]
    if lshape:
        u_ex = exact_L(x, y)[0]
        on_b = ((np.abs(np.abs(x) - 1) < 1e-12) | (np.abs(np.abs(y) - 1) < 1e-12)
                | ((np.abs(y) < 1e-12) & (x >= -1e-12)) | ((np.abs(x) < 1e-12) & (y <= 1e-12)))
        b = np.zeros(n)
        ex = exact_L
    else:
        u_ex = exact_S(x, y)[0]
        on_b = (np.abs(x * (1 - x)) < 1e-12) | (np.abs(y * (1 - y)) < 1e-12)
        Xq = np.einsum("qk,ekd->eqd", BARY, P)
        f = 2 * np.pi ** 2 * exact_S(Xq[..., 0], Xq[..., 1])[0]
        Fe = area[:, None] * np.einsum("eq,q,qk->ek", f, WT, BARY)
        b = np.zeros(n)
        np.add.at(b, tri.ravel(), Fe.ravel())
        ex = exact_S
    U = np.where(on_b, u_ex, 0.0)
    free = ~on_b
    rhs = b[free] - A[free][:, on_b] @ U[on_b]
    U[free] = spl.spsolve(A[free][:, free].tocsc(), rhs)
    grad = np.einsum("ek,ekd->ed", U[tri], G)
    touch = (np.hypot(P[..., 0], P[..., 1]) < 1e-12).any(axis=1) if lshape else np.zeros(len(tri), bool)
    total = 0.0
    for sel, (bary, wt) in ((~touch, (BARY, WT)), (touch, refine(None, 6))):
        if not sel.any():
            continue
        Xq = np.einsum("qk,ekd->eqd", bary, P[sel])
        _, ux, uy = ex(Xq[..., 0], Xq[..., 1])
        d = (ux - grad[sel, 0][:, None]) ** 2 + (uy - grad[sel, 1][:, None]) ** 2
        total += np.sum(area[sel][:, None] * d * wt)
    return np.sqrt(total)


def main():
    print("python", sys.version.split()[0], "numpy", np.__version__, "scipy", scipy.__version__)
    ok = True
    Ns = [8, 16, 32, 64, 128]
    r3 = np.array([fem1d(N, 3) for N in Ns])
    r6 = np.array([fem1d(N, 6) for N in Ns])
    for N, r in zip(Ns, r3):
        print(f"1D N={N:4d} H1={r[0]:.6e} L2={r[1]:.6e}")
    o1 = np.log2(r3[:-1, 0] / r3[1:, 0])
    o0 = np.log2(r3[:-1, 1] / r3[1:, 1])
    diff = np.max(np.abs(r3 - r6) / r6)
    print("orders H1", np.round(o1, 4), "L2", np.round(o0, 4), "quad rel diff", f"{diff:.2e}")
    ca = 0.95 <= o1[-1] <= 1.05 and 1.90 <= o0[-1] <= 2.10
    cb = diff <= 0.01
    Ms = [8, 16, 32, 64]
    eL = np.array([fem2d(N, True) for N in Ms])
    eS = np.array([fem2d(N, False) for N in Ms])
    oL = np.log2(eL[:-1] / eL[1:])
    oS = np.log2(eS[:-1] / eS[1:])
    print("L-shape H1", [f"{v:.4e}" for v in eL], "orders", np.round(oL, 4))
    print("square  H1", [f"{v:.4e}" for v in eS], "orders", np.round(oS, 4))
    cc = 0.60 <= oL[-1] <= 0.73 and 0.95 <= oS[-1] <= 1.05
    for name, c in (("(a)", ca), ("(b)", cb), ("(c)", cc)):
        print(name, "PASS" if c else "FAIL")
        ok &= bool(c)

    FIG.parent.mkdir(exist_ok=True)
    fig, ax = plt.subplots(1, 2, figsize=(8.2, 3.2))
    h = 1 / np.array(Ns)
    ax[0].loglog(h, r3[:, 0], "o-", label="H1 seminorm")
    ax[0].loglog(h, r3[:, 1], "s-", label="L2")
    ax[0].loglog(h, r3[0, 0] * h / h[0], "k--", lw=0.8, label="slope 1")
    ax[0].loglog(h, r3[0, 1] * (h / h[0]) ** 2, "k:", lw=0.8, label="slope 2")
    ax[0].set_title("1D")
    h2 = 1 / np.array(Ms)
    ax[1].loglog(h2, eL, "o-", label="L-shape")
    ax[1].loglog(h2, eS, "s-", label="square")
    ax[1].loglog(h2, eL[0] * (h2 / h2[0]) ** (2 / 3), "k--", lw=0.8, label="slope 2/3")
    ax[1].loglog(h2, eS[0] * h2 / h2[0], "k:", lw=0.8, label="slope 1")
    ax[1].set_title("2D, H1 seminorm")
    for a, hs, names in ((ax[0], h[::2], ['1/8', '1/32', '1/128']), (ax[1], h2, ['1/8', '1/16', '1/32', '1/64'])):
        a.set_xticks(hs, names)
        a.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    for a in ax:
        a.set_xlabel("h")
        a.set_ylabel("error")
        a.legend(fontsize=7)
        a.grid(True, which="both", lw=0.3)
    fig.tight_layout()
    fig.savefig(FIG)
    print("figure", FIG.name)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
