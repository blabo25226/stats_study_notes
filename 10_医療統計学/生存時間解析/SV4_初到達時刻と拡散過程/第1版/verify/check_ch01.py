"""第1章の本文・解答の数値と恒等式を、本文の式を写すのとは別の方法で確かめる。

(1) 行列指数・微分方程式・乱数による模擬の3通りで S と E[T] を照らす。
(2) p' と λ' は差分で、(3) 立ち上がりは小さい t で、(4) 極限は固有値の計算で、
(5) 形は増減の切り替わりの数え上げで、(6) 2模型の S の一致は数値で確かめる。
最後に本文の図 (figs/ch01_*.pdf) を作る。不一致があれば非0で終わる。
"""
import math
import pathlib
import sys

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import expm

FIGS = pathlib.Path(__file__).resolve().parent.parent / "figs"


def mats(Q):
    Q = np.array(Q, float)
    return Q, -Q.sum(1)


def S(Q, pi, t):
    Q, _ = mats(Q)
    return float(np.array(pi, float) @ expm(Q * t) @ np.ones(len(Q)))


def p_vec(Q, pi, t):
    Q, _ = mats(Q)
    v = np.array(pi, float) @ expm(Q * t)
    return v / v.sum()


def haz(Q, pi, t):
    _, q = mats(Q)
    return float(p_vec(Q, pi, t) @ q)


def sign_changes(Q, pi, tmax=12.0, n=2401):
    h = np.array([haz(Q, pi, t) for t in np.linspace(0, tmax, n)])
    d = np.diff(h)
    d = np.sign(d[np.abs(d) > 1e-11])
    return int((d[1:] != d[:-1]).sum()), int(d[0])


def simulate(Q, pi, n, rng):
    """ジャンプ連鎖と指数分布の保持時間による T の模擬（定義どおりの作り方）。"""
    Q, q = mats(Q)
    m = len(Q)
    out_rate = -np.diag(Q)
    P = np.zeros((m, m + 1))  # 最後の列は状態0
    for i in range(m):
        row = Q[i].copy()
        row[i] = 0
        P[i, :m] = row / out_rate[i]
        P[i, m] = q[i] / out_rate[i]
    cum = P.cumsum(1)
    state = rng.choice(m, size=n, p=pi)
    T = np.zeros(n)
    alive = np.ones(n, bool)
    while alive.any():
        idx = np.flatnonzero(alive)
        s = state[idx]
        T[idx] += rng.exponential(1.0, len(idx)) / out_rate[s]
        nxt = (rng.random(len(idx))[:, None] > cum[s]).sum(1)
        alive[idx[nxt == m]] = False
        state[idx] = np.minimum(nxt, m - 1)
    return T


def check(cond, msg):
    if not cond:
        print("NG:", msg)
        sys.exit(1)


def mc_check(label, est, theory, se):
    """模擬の推定値と理論値の差が 3 MCSE 以内かを確かめ、値を出力する。"""
    z = (est - theory) / se
    print(f"MC {label}: 推定 {est:.5f} 理論 {theory:.5f} MCSE {se:.5f} 差 {est - theory:+.5f} ({z:+.2f} MCSE)")
    check(abs(z) < 3, f"模擬 {label}")


CHAIN = [[-1, 1, 0], [1, -2, 1], [0, 1, -2]]
HUMP = [[-1, 1, 0], [0, -2, 1], [0, 0, -0.25]]
BATH = [[-1, 1, 0], [0, -2, 0], [0, 0, -5]]


def main() -> None:
    n_ok = 0
    # (1) 行列指数, ODE, 模擬
    rng = np.random.default_rng(20270101)
    for Q, pi in [(CHAIN, [1, 0, 0]), (CHAIN, [0, 1, 0]), (HUMP, [1, 0, 0]), (BATH, [0.8, 0, 0.2])]:
        Qm, q = mats(Q)
        sol = solve_ivp(lambda t, v: Qm @ v, (0, 8), np.ones(len(Qm)), rtol=1e-11, atol=1e-13,
                        t_eval=[0.5, 2, 8])
        for k, t in enumerate(sol.t):
            check(abs(np.array(pi) @ sol.y[:, k] - S(Q, pi, t)) < 1e-8, "ODE と行列指数")
        ET = -np.array(pi) @ np.linalg.solve(Qm, np.ones(len(Qm)))
        T = simulate(Q, np.array(pi, float), 200000, rng)
        se = T.std(ddof=1) / math.sqrt(len(T))
        mc_check(f"E[T] {pi}", T.mean(), ET, se)
        for t in (0.5, 2.0):
            s0 = S(Q, pi, t)
            mc_check(f"S({t}) {pi}", (T > t).mean(), s0, math.sqrt(s0 * (1 - s0) / len(T)))
        n_ok += 1
    # 反例 (R): 1/2 が無限大
    Qr = np.array([[-2.0, 1.0], [0, 0]])
    qr = -Qr.sum(1)
    check(np.allclose(qr, [1, 0]), "反例 q")
    check(abs(S(Qr, [1, 0], 60) - 0.5) < 1e-9, "反例 P(T=inf)=1/2")
    # 直列の平均
    check(abs(-np.array([1.0, 0]) @ np.linalg.solve([[-2.0, 2], [0, -5]], np.ones(2)) - (1 / 2 + 1 / 5)) < 1e-12, "直列の平均")
    # 消滅率の模型: 有限状態の Feynman-Kac を模擬で
    G = np.array([[-1.0, 1, 0], [0.5, -1.0, 0.5], [0, 1, -1]])
    k = np.array([0.1, 0.5, 2.0])
    T = simulate(G - np.diag(k), np.array([1.0, 0, 0]), 200000, rng)
    u = (expm((G - np.diag(k)) * 1.5) @ np.ones(3))[0]
    mc_check("消滅率表示 S(1.5)", (T > 1.5).mean(), u, math.sqrt(u * (1 - u) / 2e5))

    # (2) p' と λ' を差分で
    h = 1e-5
    for Q, pi in [(CHAIN, [1, 0, 0]), (CHAIN, [0.2, 0.3, 0.5]), (HUMP, [1, 0, 0])]:
        Qm, q = mats(Q)
        G = Qm + np.diag(q)
        for t in (0.3, 1.0, 3.0):
            p = p_vec(Q, pi, t)
            dp = (p_vec(Q, pi, t + h) - p_vec(Q, pi, t - h)) / (2 * h)
            check(np.allclose(dp, Qm.T @ p + (p @ q) * p, atol=1e-6), "p'")
            dl = (haz(Q, pi, t + h) - haz(Q, pi, t - h)) / (2 * h)
            var = p @ q**2 - (p @ q) ** 2
            check(abs(dl - (-var + p @ (G @ q))) < 1e-6, "lambda'")
            n_ok += 1
    # 移動なし: lambda' = -Var <= 0, 移動ありの反例は lambda'=p1^2
    for t in (0.0, 0.7, 2.0):
        Qd, pid = [[-2, 0], [0, -0.5]], [0.3, 0.7]
        dl = (haz(Qd, pid, t + h) - haz(Qd, pid, max(t - h, 0))) / (h + min(h, t))
        p = p_vec(Qd, pid, t)
        var = p @ np.array([4, 0.25]) - (p @ [2, 0.5]) ** 2
        check(abs(dl + var) < 1e-4, "frailty")
        Qm2, pi2 = [[-1, 1], [0, -1]], [1, 0]
        d2 = (haz(Qm2, pi2, t + h) - haz(Qm2, pi2, max(t - h, 0))) / (h + min(h, t))
        check(abs(d2 - p_vec(Qm2, pi2, t)[0] ** 2) < 1e-4, "移動ありは増加")

    # (3) 立ち上がりの次数と係数
    def check_start(Q, pi, k, c):
        for t in (1e-2, 3e-3):
            lead = c * t ** (k - 1) / math.factorial(k - 1)
            check(abs(haz(Q, pi, t) / lead - 1) < 10 * t, f"start k={k} {haz(Q, pi, t) / lead}")

    check_start(CHAIN, [1, 0, 0], 3, 1)
    check_start([[-1, 1, 0], [0, -2, 2], [0, 0, -3]], [1, 0, 0], 3, 6)
    check_start(HUMP, [1, 0, 0], 2, 1)
    # 直列: アーランは増加、k=2 の異率も増加
    for k in (2, 3, 4):
        Q = np.diag([-2.0] * k) + np.diag([2.0] * (k - 1), 1)
        pi = np.eye(k)[0]
        hs = [haz(Q, pi, t) for t in np.linspace(0, 8, 401)]
        check(np.all(np.diff(hs) > 0) and hs[-1] < 2, "アーラン増加")
    for a, b in [(1, 3), (3, 1)]:
        hs = [haz([[-a, a], [0, -b]], [1, 0], t) for t in np.linspace(0, 8, 401)]
        check(np.all(np.diff(hs) > 0) and hs[-1] < min(a, b) + 1e-9, "異率2段")

    # (4) 極限: 固有値の計算と照合
    Qm, q = mats(CHAIN)
    w, V = np.linalg.eig(Qm.T)
    i = int(np.argmax(w.real))
    pqs = V[:, i].real / V[:, i].real.sum()
    nu1 = -w[i].real
    roots = np.sort(np.roots([1, -5, 6, -1]).real)
    check(np.allclose(np.sort(np.linalg.eigvals(-Qm).real), roots), "特性方程式")
    check(np.allclose(np.round(roots, 3), [0.198, 1.555, 3.247]), "固有値の表示値")
    check(abs(pqs @ q - nu1) < 1e-12, "nu1 = pi_qs q")
    check(np.allclose(np.round(pqs, 3), [0.445, 0.357, 0.198]), "pi_qs 表示値")
    v = np.array([1, 1 - nu1, nu1**2 - 3 * nu1 + 1])
    check(np.allclose(v / v.sum(), pqs), "固有ベクトルの式")
    for pi in ([1, 0, 0], [0, 1, 0], [0, 0, 1], [0.2, 0.5, 0.3]):
        check(np.allclose(p_vec(CHAIN, pi, 25), pqs, atol=1e-10), "p→pi_qs")
    check(abs(S(CHAIN, pqs, 2.0) - math.exp(-2 * nu1)) < 1e-12, "pi_qs から指数分布")
    # 収束の速さ
    gap = roots[1] - roots[0]
    e1 = np.abs(p_vec(CHAIN, [1, 0, 0], 4) - pqs).max()
    e2 = np.abs(p_vec(CHAIN, [1, 0, 0], 8) - pqs).max()
    check(abs(math.log(e1 / e2) / 4 - gap) < 0.05, "速さは nu2-nu1")
    ts = np.linspace(0, 20, 20001)
    hs = np.array([haz(CHAIN, [1, 0, 0], t) for t in ts[::10]])
    bad = np.flatnonzero(np.abs(hs - nu1) > 0.01 * nu1)
    t1 = ts[::10][bad[-1] + 1]
    check(abs(t1 - 3.73) < 0.02 and abs(S(CHAIN, [1, 0, 0], t1) - 0.58) < 0.01, f"1%以内 {t1}")
    # 既約でない反例
    check(np.allclose(p_vec([[-3, 3], [0, -1]], [1, 0], 40), [0, 1]) and abs(haz([[-3, 3], [0, -1]], [0.5, 0.5], 40) - 1) < 1e-9, "a>b")
    a, b = 1, 3
    Qab = [[-a, a], [0, -b]]
    check(np.allclose(p_vec(Qab, [1, 0], 20), [(b - a) / b, a / b]), "a<b")
    check(abs(haz(Qab, [0, 1], 20) - b) < 1e-9, "a<b pi=e2")

    # (5) 2状態は単調: 多数のランダムな母数で切り替わり0回
    rng2 = np.random.default_rng(7)
    for _ in range(150):
        al, be, q1, q2 = rng2.exponential(1.0, 4)
        Q = [[-(al + q1), al], [be, -(be + q2)]]
        w0 = rng2.random()
        ch, first = sign_changes(Q, [w0, 1 - w0], tmax=6, n=301)
        check(ch == 0, "2状態の単調性")
        nu = np.sort(np.linalg.eigvals(-np.array(Q)).real)
        h0 = w0 * q1 + (1 - w0) * q2
        check(h0 <= nu[1] + 1e-12, "h0<=nu2")
        if abs(h0 - nu[0]) > 1e-3 and abs(h0 - nu[1]) > 1e-3:
            check(first == (1 if h0 < nu[0] else -1), "増減の向き")
    # 3状態の形
    expected = [(CHAIN, [1, 0, 0], (0, 1)), (CHAIN, [0, 1, 0], (1, 1)), (CHAIN, [0, 0, 1], (0, -1)),
                (BATH, [0.8, 0, 0.2], (1, -1)), (HUMP, [1, 0, 0], (1, 1))]
    for Q, pi, e in expected:
        got = sign_changes(Q, pi)
        check(got == e, f"形 {got} {e}")
        n_ok += 1
    # 固有ベクトルの式と c の符号
    signs = {0: (1, -1, 1), 1: (1, 1, -1), 2: (1, 1, 1)}
    vecs = [np.array([1, 1 - x, x * x - 3 * x + 1]) for x in roots]
    check(0.19 < roots[0] < 0.2 and 1.55 < roots[1] < 1.56 and 3.24 < roots[2] < 3.25, "根の区間")
    for s in range(3):
        c = [vv[s] * vv.sum() / (vv @ vv) for vv in vecs]
        check(tuple(np.sign(c).astype(int)) == signs[s], f"c の符号 {s}")
        for vv, x in zip(vecs, roots):
            check(np.allclose(-Qm @ vv, x * vv), "固有ベクトル")
            check(abs(vv.sum() - (x - 1) * (x - 3)) < 1e-12, "成分の和")
    Qq = Qm @ q
    check(np.allclose(Qq + q * q, [0, 1, -1]), "λ'(0)")
    # 浴槽型・山型の表示値
    for t in (0.0, 0.3, 1.0, 2.5):
        check(abs(S(BATH, [0.8, 0, 0.2], t) - (0.8 * (2 * math.exp(-t) - math.exp(-2 * t)) + 0.2 * math.exp(-5 * t))) < 1e-12, "浴槽型 S")
        check(abs(S(HUMP, [1, 0, 0], t) - (16 / 21 * math.exp(-t / 4) + 2 / 3 * math.exp(-t) - 3 / 7 * math.exp(-2 * t))) < 1e-12, "山型 S")
    ts = np.linspace(0, 6, 6001)
    hb = np.array([haz(BATH, [0.8, 0, 0.2], t) for t in ts])
    check(abs(hb.min() - 0.661) < 1e-3 and abs(ts[hb.argmin()] - 0.39) < 0.01 and abs(hb[0] - 1) < 1e-12, "浴槽の谷")
    hh = np.array([haz(HUMP, [1, 0, 0], t) for t in ts])
    check(abs(hh.max() - 0.365) < 1e-3 and abs(ts[hh.argmax()] - 1.35) < 0.02, "山の頂上")
    h2 = np.array([haz(CHAIN, [0, 1, 0], t) for t in ts])
    check(abs(h2.max() - 0.233) < 1e-3 and abs(ts[h2.argmax()] - 0.88) < 0.02, "山型2の頂上")
    check(abs(2.0 * 0.8 - 25 * 0.2 + 1 - (-12 / 5)) < 1e-12, "浴槽 λ'(0)")
    Qa = [[-1.1, 1], [0, -1]]
    ch, first = sign_changes(Qa, [1, 0], tmax=30, n=601)
    check(ch == 0 and first == 1 and abs(haz(Qa, [1, 0], 0) - 0.1) < 1e-12, "近くから増加")

    # (6) 2模型の S が一致
    for a, b, w in [(3, 1, 0.5), (5, 0.2, 0.1), (2, 1, 0.9)]:
        q1 = w * a + (1 - w) * b
        M1 = [[-a, 0], [0, -b]]
        M2 = [[-a, (1 - w) * (a - b)], [0, -b]]
        check(abs(-sum(M2[0]) - q1) < 1e-12, "M2 の q1")
        for t in (0.1, 0.7, 2, 6):
            check(abs(S(M1, [w, 1 - w], t) - S(M2, [1, 0], t)) < 1e-12, "S の一致")
        n_ok += 1

    # 演習
    Q = [[-1, 1, 0], [0, -2, 2], [0, 0, -3]]
    check(abs(-np.array([1, 0, 0]) @ np.linalg.solve(Q, np.ones(3)) - 11 / 6) < 1e-12, "A1 E[T]")
    QA2 = [[-2, 2], [2, -5]]
    check(np.allclose(np.sort(np.linalg.eigvals(-np.array(QA2, float)).real), [1, 6]), "A2 固有値")
    check(abs(S(QA2, [1, 0], 1) - 0.4410) < 5e-4 and abs(haz(QA2, [1, 0], 1) - 0.994) < 1e-3, "A2")
    check(np.allclose(p_vec(QA2, [1, 0], 30), [2 / 3, 1 / 3]), "A2 極限")
    QA3, piA3 = [[-2, 0], [0, -0.5]], [0.3, 0.7]
    check(abs(haz(QA3, piA3, 0) - 0.95) < 1e-12 and abs(p_vec(QA3, piA3, 1)[0] - 0.0873) < 5e-4 and abs(haz(QA3, piA3, 1) - 0.631) < 1e-3, "A3")
    for al, be, c in [(1, 2, 3), (0.5, 4, 0.2), (3, 0.1, 1)]:
        Q = np.array([[-al, al], [be, -(be + c)]])
        nu = np.sort(np.linalg.eigvals(-Q).real)[0]
        check(0 < nu < min(al, c), "B1 不等式")
        check(np.allclose(p_vec(Q, [1, 0], 400), np.array([be, al - nu]) / (al + be - nu), atol=1e-8), "B1 pi_qs")
    big = np.array([[-1e5, 1e5], [2e5, -(2e5 + 3)]])
    check(abs(np.sort(np.linalg.eigvals(-big).real)[0] - 3 * 1 / 3) < 1e-4, "B1 極限")
    # B2: 一様分布の X に対する近似
    x = rng.uniform(0, 2, 200000)
    n = 400
    Y = rng.gamma(np.maximum(np.ceil(n * x), 1)) / n
    check(np.mean((Y - x) ** 2) < 2 * (2 * n + 1) / n**2, "B2")
    make_figs()
    print(f"OK: check_ch01 ({n_ok} 組の確認を含む全項目が一致)")


def make_figs() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIGS.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 10, "mathtext.fontset": "cm", "pdf.fonttype": 42})
    ts = np.linspace(0, 10, 601)
    fig, ax = plt.subplots(figsize=(5.6, 2.9))
    for s, ls, col in zip(range(3), ["-", "--", "-."], ["#1f4e9c", "#2e7d32", "#c0392b"]):
        ax.plot(ts, [haz(CHAIN, np.eye(3)[s], t) for t in ts], ls, color=col, label=rf"$i={s + 1}$")
    ax.axhline(0.198062, color="gray", ls=":")
    ax.set_xlabel(r"$t$")
    ax.set_ylabel(r"$\lambda(t)$")
    ax.set_ylim(0, 1.02)
    ax.set_xlim(0, 10)
    ax.legend(loc="upper right", frameon=False)
    fig.tight_layout()
    fig.savefig(FIGS / "ch01_hazards.pdf")
    plt.close(fig)

    pqs = p_vec(CHAIN, [1, 0, 0], 40)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 2.7))
    ts = np.linspace(0, 8, 401)
    P = np.array([p_vec(CHAIN, [1, 0, 0], t) for t in ts])
    for i, (ls, col) in enumerate(zip(["-", "--", "-."], ["#1f4e9c", "#2e7d32", "#c0392b"])):
        a1.plot(ts, P[:, i], ls, color=col, label=rf"$p_{i + 1}(t)$")
        a1.axhline(pqs[i], color=col, ls=":", lw=0.8)
    a1.set_xlabel(r"$t$")
    a1.set_ylim(0, 1.02)
    a1.legend(loc="upper right", frameon=False)
    a2.plot(ts, [haz(CHAIN, [1, 0, 0], t) for t in ts], color="black")
    a2.axhline(0.198062, color="gray", ls=":")
    a2.set_xlabel(r"$t$")
    a2.set_ylabel(r"$\lambda(t)$")
    a2.set_ylim(0, 0.25)
    fig.tight_layout()
    fig.savefig(FIGS / "ch01_qsd.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
