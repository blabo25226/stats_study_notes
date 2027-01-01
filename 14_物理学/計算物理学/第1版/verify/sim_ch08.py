"""第8章の数値実験と図。

合格の基準と失敗の条件（実行の前に書き、結果を見た後で変えない）
----------------------------------------------------------------------
無次元のハミルトニアン H = -(1/2) d^2/dx^2 + V(x) を区間 [-L, L]（両端で波動関数 0）で刻む。
h = 2L/N。差分（3点）は対称な三重対角行列。ヌメロフ法は H = B^{-1}(-D2/2) + V（B = tridiag(1,10,1)/12、
B と D2 は交換するので対称）。乱数の種は SeedSequence(20270102).spawn(3) の3本。

(i)  次数と箱の大きさ。
     調和振動子 V = x^2/2、L = 8、h = 0.4, 0.2, 0.1, 0.05、準位 n = 0..3、厳密値 n + 1/2。
     2重井戸 V = (x^2-4)^2/8、L = 7、同じ h、準位 n = 0, 1。基準値はヌメロフ法 h = 14/3200。
     基準値の誤差は |E(14/3200) - E(14/1600)|/15 で見積もり、1e-8 未満であること。
     (a) h = 0.2, 0.1, 0.05 の両対数の最小2乗の傾き：差分は [1.9, 2.1]、ヌメロフ法は [3.8, 4.2]。
         h = 0.4 は図にだけ使う。
     (b) 調和振動子の差分の固有値は、4つの h と n = 0..3 のすべてで厳密値より小さい。
     (c) 箱の誤差 e(L) = E_h(L) - E_h(10)（h = 0.02 を固定、L = 3, 4, 5, 6）：n = 0..3 のすべてで
         e(L) >= -1e-9、L について増えない、e(6) < 1e-8。
(ii) べき乗法、逆反復、レイリー商反復（自分で実装）。n = 50 の対称行列 Q diag(lam) Q^T。
     lam = 10, 9, 残り48個は [-5, 5] の一様乱数。Q は正規乱数の行列の QR 分解。種は3本。
     角の正弦 s_k は、固有ベクトル v1 = Q の第1列に直交する成分の長さ。
     (a) べき乗法：s_k が [1e-6, 1e-2] にある k について、s_{k+1}/s_k の幾何平均が 0.9 と 1% 以内。
         レイリー商の誤差の比の幾何平均が 0.81 と 2% 以内。
     (b) 逆反復 sigma = 9.8：s_k が [1e-9, 1e-2] にある k で、比の幾何平均が 0.25 と 1% 以内。
     (c) レイリー商反復：s_0 = 0.15 の初期ベクトル（v1 と、直交する乱数の向き）から。
         各歩で s_{k+1} <= 30 * s_k^3 / sqrt(1 - s_k^2) + 1e-13、かつ3歩後に s_3 < 1e-10。
(iii) ランチョス法（自分で実装）。n = 200 の対角行列、
     lam_i = 0.1 + (i-1)/(n-1) * 99.9 * 0.8^(n-i)（i = 1..n）。初期ベクトルは正規乱数（種3本）。m = 100。
     「重複」は、最大固有値から相対 1e-8 以内にあるリッツ値の個数。
     (a) 直交化し直す（グラム・シュミットを2回）：max|Q^T Q - I| < 1e-12、重複の個数が 1、
         |theta_max - lam_max|/lam_max < 1e-10。
     (b) し直さない：max|Q^T Q - I| > 0.5、重複の個数が 2 以上。
     (c) 両方で theta_max は m について減らない（許容 1e-9）。最大固有値を超えない（許容 1e-8）。
(iv) 負の対照。
     (a) 有限の井戸 V = -5（|x| < 1）、0（外）。格子点が段の位置に乗らないように h = 0.04、
         点を x_j = -L + jh（j = 1..N-1）とし、L = 10.02, 15.02, 20.02。
         負の固有値は L = 10.02 と 20.02 で差 < 1e-6。最小の正の固有値は E(10.02)/E(20.02) > 2。
     (b) 3状態の循環する連鎖の生成行列（時計回り 2、反時計回り 1）に対称行列用の解法 eigh を
         使うと、非対称行列用の eig の固有値との差（固有値の順に並べた最大の差）が 0.5 を超える。
失敗の条件：上のどれか1つでも満たさなければ FAIL と表示し、非0で終わる。基準は変えない。
図（合否に入れない）：figs/ch08_first.pdf, ch08_power.pdf, ch08_lanczos.pdf, ch08_order.pdf, ch08_box.pdf。
"""
import pathlib
import platform
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import scipy
from scipy.linalg import eigh, eigh_tridiagonal, lu_factor, lu_solve

T0 = time.time()
FIGS = pathlib.Path(__file__).resolve().parent.parent / "figs"
plt.rcParams.update({"font.family": "Yu Gothic", "pdf.fonttype": 42, "font.size": 9,
                     "mathtext.fontset": "cm", "axes.unicode_minus": False})
results = []


def check(name, ok, value):
    results.append(bool(ok))
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {value}")


def save(fig, name):
    fig.savefig(FIGS / name, metadata={"CreationDate": None})
    plt.close(fig)


def plain(a):
    a.set_xticks([0.05, 0.1, 0.2, 0.4], ["0.05", "0.1", "0.2", "0.4"])
    a.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())


def slope(x, y):
    return np.polyfit(np.log(x), np.log(y), 1)[0]


print(f"Python {platform.python_version()}, numpy {np.__version__}, scipy {scipy.__version__}")
seeds = np.random.SeedSequence(20270102).spawn(3)


# ---------- (i) 差分法とヌメロフ法 ----------
def grid(L, N):
    return -L + (2 * L / N) * np.arange(1, N), 2 * L / N


def fd(V, L, N, k):
    x, h = grid(L, N)
    d = 1 / h**2 + V(x)
    e = np.full(N - 2, -0.5 / h**2)
    return eigh_tridiagonal(d, e, select="i", select_range=(0, k - 1))[0]


def numerov(V, L, N, k):
    x, h = grid(L, N)
    n = N - 1
    D2 = (np.eye(n, k=1) + np.eye(n, k=-1) - 2 * np.eye(n)) / h**2
    B = (np.eye(n, k=1) + np.eye(n, k=-1) + 10 * np.eye(n)) / 12
    H = np.linalg.solve(B, -0.5 * D2)
    H = (H + H.T) / 2 + np.diag(V(x))
    return eigh(H, subset_by_index=(0, k - 1), eigvals_only=True)


osc = lambda x: 0.5 * x**2
dw = lambda x: (x**2 - 4) ** 2 / 8
hs = np.array([0.4, 0.2, 0.1, 0.05])
err = {}
for name, V, L, k in (("osc", osc, 8.0, 4), ("dw", dw, 7.0, 2)):
    if name == "osc":
        ref = np.arange(4) + 0.5
    else:
        ref = numerov(V, L, 3200, k)
        ref2 = numerov(V, L, 1600, k)
        est = np.abs(ref - ref2) / 15
        check("(i) 2重井戸の基準値の誤差の見積もり < 1e-8", est.max() < 1e-8, f"{est.max():.2e}")
        print("     2重井戸の基準値:", ref)
    for meth, f in (("fd", fd), ("num", numerov)):
        vals = np.array([f(V, L, int(round(2 * L / h)), k) for h in hs])
        err[name, meth] = vals - ref
        lo, hi = (1.9, 2.1) if meth == "fd" else (3.8, 4.2)
        s = [slope(hs[1:], np.abs(err[name, meth][1:, j])) for j in range(k)]
        check(f"(i-a) {name} {meth} 次数", all(lo <= v <= hi for v in s), np.round(s, 3))
check("(i-b) 調和振動子の差分は下から", np.all(err["osc", "fd"] < 0), err["osc", "fd"].max())

Ls = [3.0, 4.0, 5.0, 6.0]
full = fd(osc, 10.0, 1000, 4)
box = np.array([fd(osc, L, int(round(100 * L)), 4) - full for L in Ls])
check("(i-c) 箱の誤差は非負", np.all(box >= -1e-9), f"min {box.min():.2e}")
check("(i-c) 箱の誤差は L で増えない", np.all(np.diff(box, axis=0) <= 1e-9), "")
check("(i-c) L=6 で < 1e-8", np.all(box[-1] < 1e-8), f"{box[-1].max():.2e}")
print("     箱の誤差（行 L=3,4,5,6、列 n=0..3）:\n", box)

# 図1：最初の問い（格子の幅と箱の大きさ）
fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.5), constrained_layout=True)
sty = [("o", "-"), ("s", "--"), ("^", "-."), ("D", ":")]
for j, (m, ls) in enumerate(sty):
    ax[0].loglog(hs, np.abs(err["osc", "fd"][:, j]), marker=m, ls=ls, label=f"$n={j}$")
    ax[1].semilogy(Ls, np.maximum(box[:, j], 1e-14), marker=m, ls=ls, label=f"$n={j}$")
ax[0].set_xlabel("格子の幅 $h$（$L=8$）")
ax[0].set_ylabel("固有値の誤差の大きさ")
ax[0].set_ylim(5e-5, 1.5)
plain(ax[0])
ax[0].legend(ncol=2, loc="upper left", frameon=False)
ax[1].set_xlabel("箱の半幅 $L$（$h=0.02$）")
ax[1].set_ylabel("箱を狭くした誤差")
ax[1].set_ylim(1e-15, 1e2)
ax[1].legend(ncol=2, loc="upper right", frameon=False)
save(fig, "ch08_first.pdf")

# 図4：差分法とヌメロフ法の次数
fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.5), constrained_layout=True)
for a, name, title, j in ((ax[0], "osc", "調和振動子 $n=3$", 3), (ax[1], "dw", "2重井戸 $n=1$", 1)):
    a.loglog(hs, np.abs(err[name, "fd"][:, j]), "o-", label="3点差分")
    a.loglog(hs, np.abs(err[name, "num"][:, j]), "s--", label="ヌメロフ法")
    a.set_title(title)
    a.set_xlabel("格子の幅 $h$")
    a.set_ylim(1e-8, 5)
    plain(a)
    a.legend(loc="upper left", frameon=False)
ax[0].set_ylabel("固有値の誤差の大きさ")
save(fig, "ch08_order.pdf")


# ---------- (ii) べき乗法、逆反復、レイリー商反復 ----------
def sine(u, v):
    return float(np.linalg.norm(u - (v @ u) * v))


def gmean(a):
    return float(np.exp(np.mean(np.log(a))))


hist = None
for si, ss in enumerate(seeds):
    rng = np.random.default_rng(ss)
    n = 50
    lam = np.concatenate([[10.0, 9.0], rng.uniform(-5, 5, n - 2)])
    Q = np.linalg.qr(rng.standard_normal((n, n)))[0]
    A = (Q * lam) @ Q.T
    A = (A + A.T) / 2
    v = Q[:, 0]
    u0 = rng.standard_normal(n)
    u0 /= np.linalg.norm(u0)

    u, s, e = u0, [], []
    for k in range(200):
        s.append(sine(u, v))
        e.append(abs(u @ A @ u - 10))
        u = A @ u
        u /= np.linalg.norm(u)
    s, e = np.array(s), np.array(e)
    idx = [k for k in range(199) if 1e-6 <= s[k] <= 1e-2]
    r, re = gmean(s[np.add(idx, 1)] / s[idx]), gmean(e[np.add(idx, 1)] / e[idx])
    check(f"(ii-a) 種{si} べき乗法の比 0.9", abs(r / 0.9 - 1) < 0.01, f"{r:.4f}（{len(idx)}歩）")
    check(f"(ii-a) 種{si} レイリー商の比 0.81", abs(re / 0.81 - 1) < 0.02, f"{re:.4f}")

    lu = lu_factor(A - 9.8 * np.eye(n))
    u, si_ = u0, []
    for k in range(40):
        si_.append(sine(u, v))
        u = lu_solve(lu, u)
        u /= np.linalg.norm(u)
    si_ = np.array(si_)
    idx = [k for k in range(39) if 1e-9 <= si_[k] <= 1e-2]
    r = gmean(si_[np.add(idx, 1)] / si_[idx])
    check(f"(ii-b) 種{si} 逆反復の比 0.25", abs(r / 0.25 - 1) < 0.01, f"{r:.4f}（{len(idx)}歩）")

    w = rng.standard_normal(n)
    w -= (v @ w) * v
    w /= np.linalg.norm(w)
    u = np.sqrt(1 - 0.15**2) * v + 0.15 * w
    sr = [sine(u, v)]
    for k in range(3):
        mu = u @ A @ u
        y = np.linalg.solve(A - mu * np.eye(n), u)
        u = y / np.linalg.norm(y)
        sr.append(sine(u, v))
    ok = all(sr[k + 1] <= 30 * sr[k] ** 3 / np.sqrt(1 - sr[k] ** 2) + 1e-13 for k in range(3))
    check(f"(ii-c) 種{si} レイリー商反復", ok and sr[3] < 1e-10, ["%.1e" % t for t in sr])
    if si == 0:
        hist = (s, si_, sr)

s, si_, sr = hist
fig, ax = plt.subplots(figsize=(5.4, 2.6), constrained_layout=True)
k = np.arange(60)
ax.semilogy(k, s[:60], "o", ms=2.5, label="べき乗法")
ax.semilogy(k, s[0] * 0.9**k, "-", lw=0.8, color="k", label="$0.9^k$")
ax.semilogy(np.arange(16), si_[:16], "s", ms=3, label="逆反復（$\\sigma=9.8$）")
ax.semilogy(k[:16], si_[0] * 0.25 ** k[:16], "--", lw=0.8, color="k", label="$0.25^k$")
ax.semilogy(np.arange(4), np.maximum(sr, 1e-16), "^:", label="レイリー商反復")
ax.set_xlabel("反復の回数 $k$")
ax.set_ylabel("角の正弦 $\\sin\\theta_k$")
ax.set_ylim(1e-16, 10)
ax.legend(loc="center right", frameon=False)
save(fig, "ch08_power.pdf")


# ---------- (iii) ランチョス法 ----------
def lanczos(a, q, m, reorth):
    n = len(a)
    Q = np.zeros((n, m))
    al, be = np.zeros(m), np.zeros(m)
    Q[:, 0] = q / np.linalg.norm(q)
    for j in range(m):
        w = a * Q[:, j]
        if j:
            w -= be[j - 1] * Q[:, j - 1]
        al[j] = Q[:, j] @ w
        w -= al[j] * Q[:, j]
        if reorth:
            for _ in range(2):
                w -= Q[:, : j + 1] @ (Q[:, : j + 1].T @ w)
        be[j] = np.linalg.norm(w)
        if j + 1 < m:
            Q[:, j + 1] = w / be[j]
    return Q, al, be


n, m = 200, 100
i = np.arange(1, n + 1)
lam = 0.1 + (i - 1) / (n - 1) * 99.9 * 0.8 ** (n - i)
keep = None
for si, ss in enumerate(seeds):
    b = np.random.default_rng(ss.spawn(1)[0]).standard_normal(n)
    for reorth in (True, False):
        Q, al, be = lanczos(lam, b, m, reorth)
        off = np.abs(Q.T @ Q - np.eye(m)).max()
        # LAPACK の stemr は重なった固有値で収束しないことがあるので、密行列の eigvalsh を使う
        ritz = [np.linalg.eigvalsh(np.diag(al[:j]) + np.diag(be[: j - 1], 1) + np.diag(be[: j - 1], -1))
                for j in range(1, m + 1)]
        top = np.array([t[-1] for t in ritz])
        dup = int(np.sum(np.abs(ritz[-1] - lam[-1]) / lam[-1] < 1e-8))
        tag = "直交化し直す" if reorth else "し直さない"
        val = f"直交の崩れ {off:.1e}、重複 {dup}、top 誤差 {abs(top[-1]-lam[-1])/lam[-1]:.1e}"
        if reorth:
            check(f"(iii-a) 種{si} {tag}", off < 1e-12 and dup == 1 and abs(top[-1] - lam[-1]) / lam[-1] < 1e-10, val)
        else:
            check(f"(iii-b) 種{si} {tag}", off > 0.5 and dup >= 2, val)
        check(f"(iii-c) 種{si} {tag} 単調と上界", np.all(np.diff(top) >= -1e-9) and top.max() <= lam[-1] + 1e-8,
              f"{np.diff(top).min():.1e}")
        print(f"POSTHOC 下の端: 種{si} {tag} theta_min - lam_min = {ritz[-1][0] - lam[0]:.2e}")
        if si == 0:
            if reorth:
                keep = [ritz]
            else:
                keep.append(ritz)

fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.8), constrained_layout=True, sharey=True)
for a, ritz, title in zip(ax, keep, ("直交化し直す", "し直さない")):
    for j, t in enumerate(ritz, 1):
        t = t[t > 55]
        a.plot(np.full(len(t), j), t, "k.", ms=1.6)
    for v_ in lam[-5:]:
        a.axhline(v_, color="0.6", lw=0.5, ls="--", zorder=0)
    a.set_title(title)
    a.set_xlabel("反復の回数 $m$")
    a.set_ylim(55, 103)
ax[0].set_ylabel("55 より大きいリッツ値")
save(fig, "ch08_lanczos.pdf")

# ---------- (iv) 負の対照 ----------
well = lambda x: np.where(np.abs(x) < 1, -5.0, 0.0)
vals = {}
for L in (10.02, 15.02, 20.02):
    N = int(round(2 * L / 0.04))
    x, h = grid(L, N)
    vals[L] = eigh_tridiagonal(1 / h**2 + well(x), np.full(N - 2, -0.5 / h**2),
                               select="v", select_range=(-10, 1.0))[0]
neg = {L: v[v < 0] for L, v in vals.items()}
pos = {L: v[v > 0] for L, v in vals.items()}
same = len(neg[10.02]) == len(neg[20.02])
dmax = np.abs(neg[10.02] - neg[20.02]).max() if same else np.inf
check("(iv-a) 束縛状態は動かない", same and dmax < 1e-6,
      f"L=10.02 {neg[10.02]}、L=20.02 {neg[20.02]}")
ratio = pos[10.02][0] / pos[20.02][0]
check("(iv-a) 最小の正の値は動く", ratio > 2, f"{pos[10.02][0]:.5f} / {pos[20.02][0]:.5f} = {ratio:.2f}")

Qm = np.array([[-3.0, 2, 1], [1, -3, 2], [2, 1, -3]])
wrong = np.sort(eigh(Qm, eigvals_only=True))
right = np.sort_complex(np.linalg.eigvals(Qm))
diff = np.abs(wrong - np.sort(right.real)).max()
diffc = max(np.min(np.abs(z - right)) for z in wrong)
check("(iv-b) 対称行列用の解法は違う値", diffc > 0.5, f"eigh {wrong}、eig {right}、差 {diffc:.2f}")

fig, ax = plt.subplots(figsize=(5.4, 2.6), constrained_layout=True)
LL = np.array([6.02, 8.02, 10.02, 12.02, 15.02, 20.02])
tab = []
for L in LL:
    N = int(round(2 * L / 0.04))
    x, h = grid(L, N)
    tab.append(eigh_tridiagonal(1 / h**2 + well(x), np.full(N - 2, -0.5 / h**2),
                                select="i", select_range=(0, 7))[0])
tab = np.array(tab)
nneg = int(np.sum(tab[-1] < 0))
for j in range(8):
    if j < nneg:
        ax.plot(LL, tab[:, j], "s-", color="k", ms=3.5, label="下の3つ（束縛状態）" if j == 0 else None)
    else:
        ax.plot(LL, tab[:, j], "o--", color="C0", ms=3, label="4番目以上（箱の値）" if j == nneg else None)
ax.set_xlabel("箱の半幅 $L$")
ax.set_ylabel("固有値")
ax.set_ylim(-5, 3.2)
ax.legend(loc="center right", frameon=False)
save(fig, "ch08_box.pdf")

# ---------- 実行後に加えた確認（不合格の理由を調べる。合否には入れない） ----------
for L in (10.02, 20.02, 100.02, 200.02):
    N = int(round(2 * L / 0.04))
    x, h = grid(L, N)
    v_ = eigh_tridiagonal(1 / h**2 + well(x), np.full(N - 2, -0.5 / h**2), select="i", select_range=(0, 5))[0]
    print(f"POSTHOC L={L}: {np.round(v_, 7)}")

print(f"{sum(results)}/{len(results)} PASS, {time.time()-T0:.1f} s")
sys.exit(0 if all(results) else 1)
