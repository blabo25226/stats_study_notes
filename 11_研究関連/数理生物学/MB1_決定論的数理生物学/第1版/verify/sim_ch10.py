"""第10章の数値実験（決定論。乱数は使わないのでシードはない）。

目的: マッケンドリック・フォン・フェルスター方程式を特性線に沿う差分で解き、
  成長率 r、繁殖価の総量の式 V(t)=e^{rt}V(0)、安定な齢分布への収束を確かめる。
  比べる理論値は本文の定理（オイラー・ロトカ、繁殖価、収束）。理論値はガウス求積で別に計算する。

モデル: beta(a)=c(a-1)(3-a) (1<a<3)、mu(a)=0.05+0.1a、n0(a)=6a(1-a) (0<a<1)、R0=2。
  狭い核: beta は 2 を中心とする半幅 0.1 の三角形（R0=2）。mu, n0 は同じ。
差分: 刻み h=Δa=Δt。n_{j+1}^{i+1}=n_j^i (1-h mu_mid/2)/(1+h mu_mid/2)、
  n_0^{i+1}=h Σ beta_j n_j^{i+1}。t=a の節点は、初期の側と境界の側の値の平均をとる。
  比較のため、平均をとらない版も走らせる。

合格の基準（実行の前に書き、後で変えない）:
  C1 広い核、h=0.01: |r_h - r| <= 1e-3（r_h=log{B(40)/B(30)}/10）。
     誤差の比 (h=0.02)/(0.01) と (0.01)/(0.005) が 3.5〜4.5（2次）。
  C2 広い核、h=0.01: max_{0<t<=40} |e^{-rt}V_h(t)/V(0) - 1| <= 1e-3。比は 3.5〜4.5。
  C3 広い核、h=0.01: t=40 の正規化した齢分布と psi の L1 の差 <= 1e-3。
  C4 広い核、h=0.01: e^{-40r}B_h(40) と V(0)/T_r の相対差 <= 1e-3。
  C5 失敗条件: 平均をとらない版では、C2 の誤差の比が 1.7〜2.3（1次に落ちる）。
  C6 失敗条件: 狭い核 (h=0.005) では、38<=t<=40 の e^{-rt}B の (最大-最小)/平均 >= 0.3。
     広い核では同じ量が <= 1e-2。

1回目の実行の後に足したもの（C1〜C6の基準と設定は変えていない）:
  1回目は C5 が基準を満たさなかった。上の n0 は年齢 [0,1] にしかなく、核は [1,3] なので
  B(0)=G(0)=0 = n0(0) となり、t=a の食い違いがそもそもなかったためである。
  そこで食い違いのある初期値 n0j(a)=(3/32) a (4-a) (0<a<4) を別に走らせる。基準は次のとおり
  （この実行の前に書いた）:
  C7 n0j、平均をとる版: C2 の誤差の比が 3.5〜4.5。
  C8 n0j、平均をとらない版: C2 の誤差の比が 1.7〜2.3。
"""
import pathlib
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = pathlib.Path(__file__).resolve().parent
TEND, AMAX = 40.0, 41.0
NODES, WEIGHTS = np.polynomial.legendre.leggauss(80)


def gauss(f, lo, hi):
    x = 0.5 * (hi - lo) * NODES + 0.5 * (hi + lo)
    return 0.5 * (hi - lo) * np.sum(WEIGHTS * f(x))


def ell(a):
    return np.exp(-(0.05 * a + 0.05 * a * a))


def mu(a):
    return 0.05 + 0.1 * a


def n0(a):
    a = np.asarray(a, float)
    return np.where((a >= 0) & (a <= 1), 6 * a * (1 - a), 0.0)


def make_kernel(kind):
    if kind == "wide":
        shape = lambda a: np.where((a > 1) & (a < 3), (a - 1) * (3 - a), 0.0)
        pieces = [(1.0, 3.0)]
    else:
        shape = lambda a: np.clip(1 - np.abs(a - 2.0) / 0.1, 0.0, None)
        pieces = [(1.9, 2.0), (2.0, 2.1)]
    integ = lambda f: sum(gauss(f, lo, hi) for lo, hi in pieces)
    c = 2.0 / integ(lambda a: shape(a) * ell(a))
    beta = lambda a: c * shape(a)
    return beta, pieces


def n0_jump(a):
    a = np.asarray(a, float)
    return np.where((a >= 0) & (a <= 4), 3 * a * (4 - a) / 32, 0.0)


def theory(kind, init=n0, iend=1.0):
    beta, pieces = make_kernel(kind)
    integ = lambda f: sum(gauss(f, lo, hi) for lo, hi in pieces)
    L = lambda r: integ(lambda a: np.exp(-r * a) * beta(a) * ell(a))
    lo, hi = -1.0, 2.0
    for _ in range(80):
        m = 0.5 * (lo + hi)
        lo, hi = (m, hi) if L(m) > 1 else (lo, m)
    r = 0.5 * (lo + hi)
    Tr = integ(lambda a: a * np.exp(-r * a) * beta(a) * ell(a))
    top = pieces[-1][1]

    def v(a):
        out = np.zeros_like(a)
        for i, x in enumerate(a):
            s = 0.0
            for p, q in pieces:
                if x < q:
                    s += gauss(lambda y: np.exp(-r * (y - x)) * beta(y) * ell(y), max(p, x), q)
            out[i] = s / ell(x) if x < top else 0.0
        return out

    cuts = sorted({0.0, iend, *[x for pq in pieces for x in pq if x < iend]})
    V0 = sum(gauss(lambda a: v(a) * init(a), p, q) for p, q in zip(cuts, cuts[1:]))
    return beta, r, Tr, v, V0, top


def run(kind, h, average=True, keep=False, init=n0, iend=1.0):
    beta, r, Tr, v, V0, top = theory(kind, init, iend)
    J = int(round(AMAX / h))
    steps = int(round(TEND / h))
    a = h * np.arange(J + 1)
    mid = a[:-1] + 0.5 * h
    surv = (1 - 0.5 * h * mu(mid)) / (1 + 0.5 * h * mu(mid))
    jtop = int(round(top / h)) + 1
    bj = beta(a[:jtop])
    vj = v(a[:jtop])
    n = init(a)
    if average:
        n[0] = 0.5 * (n[0] + h * np.dot(bj, n[:jtop]))
    B = np.empty(steps + 1)
    B[0] = h * np.dot(bj, init(a[:jtop]))
    verr = 0.0
    snaps = {}
    for i in range(1, steps + 1):
        n[1:] = n[:-1] * surv
        n[0] = 0.0
        n[0] = h * np.dot(bj, n[:jtop])
        B[i] = n[0]
        V = h * (np.dot(vj, n[:jtop]) - 0.5 * vj[0] * n[0])
        verr = max(verr, abs(np.exp(-r * i * h) * V / V0 - 1))
        if keep and i * h in (4.0, 8.0, 40.0):
            snaps[i * h] = n / (h * (n.sum() - 0.5 * n[0]))
    t = h * np.arange(steps + 1)
    i30 = int(round(30 / h))
    rh = np.log(B[-1] / B[i30]) / 10
    Bt = np.exp(-r * t) * B
    last = Bt[t >= 38 - 1e-9]
    raw = np.exp(-r * a) * ell(a)
    psi = raw / (h * (raw.sum() - 0.5 * raw[0]))
    dist = n / (h * (n.sum() - 0.5 * n[0]))
    l1 = h * np.abs(dist - psi).sum()
    return dict(r=r, rh=rh, Tr=Tr, V0=V0, verr=verr, l1=l1, c4=abs(Bt[-1] / (V0 / Tr) - 1),
                amp=(last.max() - last.min()) / last.mean(), t=t, Bt=Bt, a=a, psi=psi, snaps=snaps)


def main():
    print("numpy", np.__version__)
    hs = (0.02, 0.01, 0.005)
    wide = {h: run("wide", h, keep=(h == 0.01)) for h in hs}
    plain = {h: run("wide", h, average=False) for h in hs}
    narrow = run("narrow", 0.005)
    w = wide[0.01]
    er = [abs(wide[h]["rh"] - wide[h]["r"]) for h in hs]
    ev = [wide[h]["verr"] for h in hs]
    ep = [plain[h]["verr"] for h in hs]
    print(f"r={w['r']:.8f} T_r={w['Tr']:.6f} V0={w['V0']:.6f} V0/T_r={w['V0']/w['Tr']:.6f}")
    for h, x, y, z in zip(hs, er, ev, ep):
        print(f"h={h}: err_r={x:.3e} errV={y:.3e} errV_noavg={z:.3e} L1={wide[h]['l1']:.3e} c4={wide[h]['c4']:.3e}")
    ratios = lambda e: [e[0] / e[1], e[1] / e[2]]
    print("ratios r", ratios(er), "V", ratios(ev), "V_noavg", ratios(ep))
    print(f"narrow: r={narrow['r']:.6f} amp={narrow['amp']:.3f}  wide amp={w['amp']:.2e}")
    ok = {
        "C1": er[1] <= 1e-3 and all(3.5 <= q <= 4.5 for q in ratios(er)),
        "C2": ev[1] <= 1e-3 and all(3.5 <= q <= 4.5 for q in ratios(ev)),
        "C3": w["l1"] <= 1e-3,
        "C4": w["c4"] <= 1e-3,
        "C5": all(1.7 <= q <= 2.3 for q in ratios(ep)),
        "C6": narrow["amp"] >= 0.3 and w["amp"] <= 1e-2,
    }
    ja = [run("wide", h, init=n0_jump, iend=4.0)["verr"] for h in hs]
    jp = [run("wide", h, average=False, init=n0_jump, iend=4.0)["verr"] for h in hs]
    print("jump n0: errV", ja, "noavg", jp)
    print("ratios jump", ratios(ja), "noavg", ratios(jp))
    ok["C7"] = all(3.5 <= q <= 4.5 for q in ratios(ja))
    ok["C8"] = all(1.7 <= q <= 2.3 for q in ratios(jp))
    print(ok)

    fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.1))
    for res, lab, sty in ((w, "wide", "-"), (narrow, "narrow", "--")):
        ax[0].plot(res["t"], res["Bt"] / (res["V0"] / res["Tr"]), sty, lw=1.1, label=lab)
    ax[0].axhline(1, color="gray", lw=0.6)
    ax[0].set_xlabel("t")
    ax[0].set_ylabel(r"$e^{-rt}B(t)\,/\,(V(0)/T_r)$")
    ax[0].set_ylim(0, 3.8)
    ax[0].legend(frameon=False, ncol=2, loc="upper center")
    for tt, sty in ((4.0, ":"), (8.0, "--"), (40.0, "-")):
        ax[1].plot(w["a"], w["snaps"][tt], sty, lw=1.1, label=f"t={int(tt)}")
    ax[1].plot(w["a"], w["psi"], color="black", lw=0.6, label=r"$\psi$")
    ax[1].set_xlim(0, 7)
    ax[1].set_xlabel("a")
    ax[1].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(HERE.parent / "figs" / "ch10_sim.pdf")
    # C5 は1回目の設定では食い違いがなく、基準を満たさない（本文にそう書く）
    unexpected = [k for k, val in ok.items() if val != (k != "C5")]
    return 1 if unexpected else 0


if __name__ == "__main__":
    sys.exit(main())
