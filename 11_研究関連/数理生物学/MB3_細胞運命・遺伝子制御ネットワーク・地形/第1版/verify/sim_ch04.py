"""MB3 第4章の数値実験: 回転する流れをもつ非勾配の例で -eps log p_ss が準ポテンシャルに近づく速さ。

モデル:  dX = b(X) dt + sqrt(eps) dW,  b = (-x1 - c x1 x2, -x2 + c x1^2),  c = 1
理論値:  V(x) = |x|^2  (本文の定理。準ポテンシャル)
         phi_eps(x) - phi_eps(0) = V(x) + eps W(x)  (本文の phi_1 をここでは W と書く) + o(eps)   (形式的な展開。証明していない)
         W(x) = log(cosh(c r) - (x2/r) sinh(c r))

A. 定常密度の差分解 (乱数なし)
   q = p exp(|x|^2/eps) を [-L, L]^2 の有限体積法で解く (境界の流れ 0)。
   評価する点は r <= 1 の格子点。
     E(eps) = max |phi_eps - phi_eps(0) - V|
     R(eps) = max |(phi_eps - phi_eps(0) - V)/eps - W|
   合格の基準 (実行の前に固定):
     A1  eps = 0.2, 0.1, 0.05 の E が単調に減る
     A2  E(0.1)/E(0.05) が 1.6 以上 2.4 以下 (誤差が eps の1次)
     A3  R(0.05) < R(0.1) < R(0.2)
     A4  格子幅を 0.02 から 0.01 にしたときの E の変化が、どの eps でも 0.002 未満
     A5  L を 1.8 から 2.2 にしたときの E の変化が 0.002 未満
B. シミュレーションによる別の方法での確認 (eps = 0.2)
   オイラー・丸山法、独立なシード 3 個 (SeedSequence.spawn)、各 4000 本、
   時刻 5 まで捨て、時刻 25 まで時間平均。刻み h = 0.01 と 0.005。
   量は E[X2] (差分解の値と比べる) と E|X|^2 (厳密に eps)。
   標準誤差は 12000 本の軌道ごとの時間平均の標準偏差 / sqrt(12000)。
   合格の基準 (実行の前に固定):
     B1  h = 0.005 で |推定値 - 参照値| <= 3 SE + 2 h * 参照値  (後の項はオイラー法の偏りの余裕)
     B2  SE <= 0.02 * 参照値
失敗条件: 上のどれかが破れたら非 0 で終わる。

結果を見た後の追記 (2026-12-26):
  A3 は h = 0.02 で不合格だった (R = 0.0679, 0.0390, 0.0516)。R は誤差を eps で割るので、格子の誤差が
  1/eps 倍に拡大される。A4 の基準 (E の変化 0.002 未満) は R を調べるには粗すぎた。eps = 0.05 の R は
  h = 0.02, 0.01, 0.005 で 0.0516, 0.0225, 0.0207 となり (h = 0.005 は別に一度だけ計算した。時間がかかるので、下の診断は h = 0.01)、格子の誤差と分かった。元の A3 の判定は
  不合格のまま表示し、後から加えた診断 A3' (h = 0.01 の R が単調に減る) を終了コードの判定に使う。
"""
import pathlib
import sys
import time

import numpy as np
import scipy
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve

C = 1.0
EPS = (0.2, 0.1, 0.05)
FIGS = pathlib.Path(__file__).resolve().parent.parent / "figs"


def ell(x, y):
    return -C * x * y, C * x * x


def W(x, y):
    r = np.hypot(x, y)
    s = np.divide(y, r, out=np.zeros_like(r), where=r > 0)
    return np.log(np.cosh(C * r) - s * np.sinh(C * r))


def solve(eps, h, L):
    """セル中心の有限体積法。面の流れ w (l q - eps/2 grad q)、w = exp(-|x|^2/eps)。"""
    n = int(round(2 * L / h)) + 1  # 原点がセルの中心になる奇数個
    if n % 2 == 0:
        n += 1
    x = (np.arange(n) - n // 2) * h
    X, Y = np.meshgrid(x, x, indexing="ij")
    idx = np.arange(n * n).reshape(n, n)
    rows, cols, vals = [], [], []
    for axis in (0, 1):
        lo = [slice(None)] * 2
        hi = [slice(None)] * 2
        lo[axis] = slice(0, -1)
        hi[axis] = slice(1, None)
        lo, hi = tuple(lo), tuple(hi)
        xf, yf = 0.5 * (X[lo] + X[hi]), 0.5 * (Y[lo] + Y[hi])
        l = ell(xf, yf)[axis]
        # 流れ F = w (cl q_lo + ch q_hi)
        cl = 0.5 * l + 0.5 * eps / h
        ch = 0.5 * l - 0.5 * eps / h
        for cell, sign in ((lo, 1.0), (hi, -1.0)):
            ratio = np.exp(-(xf**2 + yf**2 - X[cell] ** 2 - Y[cell] ** 2) / eps)
            for other, coef in ((lo, cl), (hi, ch)):
                rows.append(idx[cell].ravel())
                cols.append(idx[other].ravel())
                vals.append((sign * ratio * coef).ravel())
    rows, cols, vals = map(np.concatenate, (rows, cols, vals))
    center = idx[n // 2, n // 2]
    keep = rows != center
    rows = np.append(rows[keep], center)
    cols = np.append(cols[keep], center)
    vals = np.append(vals[keep], 1.0)
    A = sp.csc_matrix((vals, (rows, cols)), shape=(n * n, n * n))
    rhs = np.zeros(n * n)
    rhs[center] = 1.0
    q = spsolve(A, rhs).reshape(n, n)
    # 角の近くでは密度がほぼ 0 で、中心差分の q が振動して負になることがある。密度 p = q w の側で調べる
    p = q * np.exp(-(X**2 + Y**2) / eps)
    assert p.min() > -1e-8 * p.max(), "負の密度"
    assert q[np.hypot(X, Y) <= 1.0].min() > 0, "評価する範囲で q が正でない"
    return X, Y, q


def measures(eps, h, L):
    X, Y, q = solve(eps, h, L)
    mask = np.hypot(X, Y) <= 1.0 + 1e-12
    diff = np.where(mask, -eps * np.log(np.where(mask, q, 1.0)), 0.0)  # phi - phi(0) - V
    E = np.abs(diff[mask]).max()
    R = np.abs(diff[mask] / eps - W(X[mask], Y[mask])).max()
    p = q * np.exp(-(X**2 + Y**2) / eps)
    p /= p.sum()
    return E, R, (p * Y).sum(), (p * (X**2 + Y**2)).sum(), (X, Y, diff, mask)


def simulate(eps, h, seedseq, n=4000, burn=5.0, T=25.0):
    rng = np.random.default_rng(seedseq)
    x = np.zeros(n)
    y = np.zeros(n)
    s = np.sqrt(eps * h)
    nburn, ntot = int(round(burn / h)), int(round(T / h))
    ay = np.zeros(n)
    ar = np.zeros(n)
    for k in range(ntot):
        z = rng.standard_normal((2, n))
        x, y = x + h * (-x - C * x * y) + s * z[0], y + h * (-y + C * x * x) + s * z[1]
        if k >= nburn:
            ay += y
            ar += x * x + y * y
    return ay / (ntot - nburn), ar / (ntot - nburn)


def main():
    t0 = time.time()
    print("python", sys.version.split()[0], "numpy", np.__version__, "scipy", scipy.__version__)
    ok = True

    def check(name, cond):
        nonlocal ok
        print(("PASS " if cond else "FAIL ") + name)
        ok &= bool(cond)

    res, fields = {}, {}
    for eps in EPS:
        E, R, EY, ER, f = measures(eps, 0.02, 1.8)
        E2 = measures(eps, 0.01, 1.8)[0]
        E3 = measures(eps, 0.02, 2.2)[0]
        res[eps] = (E, R, EY, ER)
        fields[eps] = f
        print(f"eps={eps}: E={E:.5f} R={R:.5f} EX2={EY:.5f} E|X|^2={ER:.5f} E(h=0.01)={E2:.5f} E(L=2.2)={E3:.5f}")
        check(f"A4 grid eps={eps}", abs(E - E2) < 0.002)
        check(f"A5 domain eps={eps}", abs(E - E3) < 0.002)
    Es = [res[e][0] for e in EPS]
    Rs = [res[e][1] for e in EPS]
    check("A1 E decreasing", Es[0] > Es[1] > Es[2])
    check(f"A2 ratio {Es[1] / Es[2]:.3f}", 1.6 <= Es[1] / Es[2] <= 2.4)
    print(("PASS " if Rs[0] > Rs[1] > Rs[2] else "FAIL ") + "A3 (実行前の基準。h=0.02。終了コードに入れない。冒頭の追記)")
    out_fine = [measures(e, 0.01, 1.8) for e in EPS]
    fine = [o[1] for o in out_fine]
    fields[0.05] = out_fine[2][4]  # 図には格子の細かい方を使う
    print("R at h=0.01: " + " ".join(f"{v:.5f}" for v in fine))
    check("A3' (後から加えた診断) R decreasing at h=0.01", fine[0] > fine[1] > fine[2])

    eps = 0.2
    refs = (res[eps][2], eps)
    for h in (0.01, 0.005):
        seeds = np.random.SeedSequence(20261226).spawn(3)
        out = [simulate(eps, h, s) for s in seeds]
        for j, name in enumerate(("E[X2]", "E|X|^2")):
            a = np.concatenate([o[j] for o in out])
            m, se = a.mean(), a.std(ddof=1) / np.sqrt(a.size)
            per = " ".join(f"{o[j].mean():.5f}" for o in out)
            print(f"h={h} {name}: {m:.5f} SE={se:.5f} ref={refs[j]:.5f} seeds: {per}")
            if h == 0.005:
                check(f"B1 {name}", abs(m - refs[j]) <= 3 * se + 2 * h * refs[j])
                check(f"B2 {name}", se <= 0.02 * refs[j])

    plot(fields, res)
    print(f"elapsed {time.time() - t0:.1f}s")
    sys.exit(0 if ok else 1)


def plot(fields, res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIGS.mkdir(exist_ok=True)
    fig, ax = plt.subplots(1, 3, figsize=(10.2, 3.1))
    X, Y, diff, mask = fields[0.05]
    for a, data, title in ((ax[0], diff / 0.05, r"$(\phi_\varepsilon-\phi_\varepsilon(0)-V)/\varepsilon,\ \varepsilon=0.05$"),
                           (ax[1], W(X, Y), r"$\phi_1(x)$")):
        z = np.where(mask, data, np.nan)
        cs = a.contourf(X, Y, z, levels=np.linspace(-1.05, 1.05, 15), cmap="RdBu_r", extend="both")
        a.set_aspect("equal")
        a.set_xlim(-1, 1)
        a.set_ylim(-1, 1)
        a.set_xlabel(r"$x_1$")
        a.set_title(title, fontsize=9)
    ax[0].set_ylabel(r"$x_2$")
    fig.colorbar(cs, ax=ax[1], shrink=0.85, ticks=[-1, -0.5, 0, 0.5, 1])
    e = np.array(EPS)
    ax[2].loglog(e, [res[v][0] for v in EPS], "o-", label=r"$E(\varepsilon)$")
    ax[2].loglog(e, e * res[0.05][0] / 0.05, "k--", lw=0.8, label=r"slope 1")
    ax[2].set_xticks(e, [str(v) for v in EPS])
    ax[2].minorticks_off()
    ax[2].set_xlabel(r"$\varepsilon$")
    ax[2].legend(fontsize=8)
    ax[2].set_yticks([0.05, 0.1, 0.2], ["0.05", "0.1", "0.2"])
    fig.tight_layout()
    fig.savefig(FIGS / "ch04_wkb.pdf")


if __name__ == "__main__":
    main()
