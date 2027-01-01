"""第3章の数値実験：(A) 初期化の分散と層ごとの2次モーメント、(B) Adam が逆の端へ進む例。

このファイルの合否の基準と失敗の条件は、最初の実行の前に書いた。結果を見た後で変えない。
（後から足した報告項目があれば、末尾の「後から足した項目」に書く。合否には使わない。）

======================================================================
実験 A：ランダムな初期化での前向き・後ろ向きの2次モーメント
======================================================================
設定
  - 全結合網。入力・隠れ層・出力の幅はすべて d=256。隠れ層の数 L=30（重み行列は 31 枚）。
    切片は 0。重みは独立に N(0, c/d)。入力 x=(1,...,1)（|x|^2/d=1）。
    目的関数は J=u・a^{(L+1)}、u=(1,...,1)（したがって delta^{(L+1)}=u）。
  - 活性化と c の組（6通り）：ReLU で c=1,2,3、tanh で c=0.5,1,2。
    ReLU の 0 での微分は 0 と約束する。
  - 乱数：SeedSequence(20260303).spawn(3) の独立な3個。各シードで網を 200 個（計 600 個）。
    6通りの設定は同じ標準正規の行列 Z を使い、W=sqrt(c/d) Z とする（対応のある比較）。
  - 網ごとに記録する量（成分についての平均）：
      A_l=mean_i (a^{(l)}_i)^2 (l=1..31)、H_l=mean_j (h^{(l)}_j)^2 (l=0..30)、
      X_l=mean_j sigma'(a^{(l)}_j)^2 (l=1..30)、D_l=mean_j (delta^{(l)}_j)^2 (l=1..31)。
  - 標準誤差は 600 個の網の間のばらつきから出す（比はデルタ法）。

理論値
  (前向き、定理) E[A_l] = c E[H_{l-1}]（どの幅でも厳密。系統誤差の許容幅 B=0）。
  (前向き、ReLU) E[A_l] = c (c/2)^{l-1}（厳密。B=0）。
  (後ろ向き、独立の仮定の下での式) E[D_l] = c E[X_l] E[D_{l+1}]。
      この式は仮定つきで、有限の幅では厳密とは限らない。有限の幅のずれの許容幅を B=0.05 とする。
  (後ろ向き、ReLU の累積) E[D_1] = (c/2)^{30}（仮定つきの式を30回使った値）。許容幅 B=0.10。
  (tanh、c<=1) E[H_l] は l について狭義に減る（本文の命題）。

合格の基準（すべて満たせば合格）
  A1. 6通りすべて、l=2,11,21,31 で、網ごとの差 F=A_l - c H_{l-1} の平均が |平均| <= 4 SE。
  A2. ReLU の3通り、l=11,21,31 で、|mean(A_l) - c(c/2)^{l-1}| <= 4 SE。
  A3. 6通りすべて、l=1,10,20,30 で、r_l=mean(D_l)/(c mean(X_l) mean(D_{l+1})) が
      |r_l - 1| <= 4 SE + 0.05。
  A4. ReLU の3通りで、|mean(D_1)/(c/2)^{30} - 1| <= 4 SE + 0.10。
  A5. tanh の c=0.5 と c=1 で、網ごとの差 H_30 - H_1 の平均が負で、|平均| > 4 SE。
  A6. ReLU の網で a^{(l)}_i がちょうど 0 になった成分の数が 0（d=256）。
失敗の条件：A1〜A6 のどれかが外れたら失敗とし、非0で終わる。原因を調べ、基準は変えない。

報告だけ（合否に使わない）
  - 幅を小さくした網（d=4、L=5、各シード 20 万個）での r_l と累積の比。
    幅が小さいと独立の仮定がどのくらい外れるかを見る。
  - 6通りの r_l-1 の最大（l=1..30）と、X_l と D_{l+1} の相関係数（l=15）。
  - tanh で、原点の近くで線形とみなした予測 c^{l-1} c と実測の比（l=31）。
  - 図 ../figs/fig03_var.pdf。

======================================================================
実験 B：周期3の勾配の列での Adam・SGD・AMSGrad
======================================================================
設定
  - 区間 [-1,1] の上で f_t(theta)=c_t theta。c_t=C (t=1,4,7,...)、c_t=-1（それ以外）。C=3。
    どの T>=1 でも、和を最小にする固定点は theta=-1。後悔 R_T=sum_t c_t (theta_t+1)。
  - Adam：beta_1=0、beta_2=0.1、eps=0、偏り補正あり。更新のあと [-1,1] へ射影。
    SGD：theta - eta_t c_t を射影。
    AMSGrad：beta_1=0、beta_2=0.1、vhat_t=max(vhat_{t-1}, v_t)（偏り補正なし）、射影。
  - 刻み：(s1) eta_t=0.5/sqrt(t)、(s2) eta_t=0.01（一定）。T=30000。
  - 初期値：SeedSequence(20260304).spawn(3) の3個のシードで、それぞれ U(-1,1) から5点（計15点）。
    この例は初期値のほかに乱数を含まない。

理論値
  Adam（本文の定理）：ある K から先は theta_{3k+1}=1。liminf R_T/T >= 2(C-2)/3=0.6667。
  SGD（演習）：s1 では theta_t -> -1、R_T/T -> 0。s2 では theta_{3k+1}+1 <= 2 eta から先へ出ない。

合格の基準
  B1. Adam：s1・s2 と15個の初期値すべてで、最後の3分の1の周期で theta_{3k+1}=1（厳密に 1.0）。
      R_T/T >= 0.60（下限 2/3 から、1 に着くまでの周期数 K<=300 を見込んだ分 2KC/(3N)=0.06 を引いた）。
  B2. SGD：s1・s2 と15個の初期値すべてで、最後の3分の1の時刻で max(theta_t+1) <= 0.05、R_T/T <= 0.05。
  B3. AMSGrad：B2 と同じ基準。
  B4. beta_2 を 0, 0.1, ..., 0.9, 0.99, 0.999 と動かした Adam（s2、theta_1=0、C=3）で、
      本文の Delta^* > 0 なら theta_{T+1}=1、Delta^* < 0 なら theta_{T+1}+1 <= 0.05。
失敗の条件：B1〜B4 のどれかが外れたら失敗とし、非0で終わる。

報告だけ：図 ../figs/fig03_adam.pdf（theta_1=0、s2 の最初の 1500 歩）。

後から足した項目（合否に使わない）
  独立検証の指摘を受けて、図の軸・凡例を本文の記号と日本語に直し、図 fig03_var.pdf に平均±標準誤差の帯を足した。
  帯の幅の目安として、標準誤差を平均で割った値の最大を [A-report] の行に出す。計算とシード、合否の基準は変えていない。

実行の記録
  最初の実行で、集計のプログラムの誤りが2つ見つかった（A1 で H_{l-1} の添字を1つずらして読んでいた。
  B1 の報告用の行に未定義の変数があった）。どちらも集計の誤りで、直して同じシードで実行し直した。
  合否の基準、シード、設定は変えていない。
"""
import math
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
LOG_PATH = HERE / "sim_ch03.log"
FIG_VAR = HERE.parent / "figs" / "fig03_var.pdf"
FIG_ADAM = HERE.parent / "figs" / "fig03_adam.pdf"

CONFIGS = [("relu", 1.0), ("relu", 2.0), ("relu", 3.0), ("tanh", 0.5), ("tanh", 1.0), ("tanh", 2.0)]
SEED_A = 20260303
SEED_B = 20260304


def act(name, a):
    if name == "relu":
        return np.maximum(a, 0.0), (a > 0.0).astype(a.dtype)
    t = np.tanh(a)
    return t, 1.0 - t * t


def run_nets(seed_seq, d, L, n_total, chunk):
    """n_total 個の網について A, H, X, D を返す（形は (n_total, 設定, 層)）。"""
    rng = np.random.default_rng(seed_seq)
    nc = len(CONFIGS)
    A = np.empty((n_total, nc, L + 1))
    H = np.empty((n_total, nc, L + 1))
    X = np.empty((n_total, nc, L))
    D = np.empty((n_total, nc, L + 1))
    zeros = 0
    done = 0
    while done < n_total:
        n = min(chunk, n_total - done)
        Z = rng.standard_normal((L + 1, n, d, d))
        sl = slice(done, done + n)
        for ci, (name, c) in enumerate(CONFIGS):
            scale = math.sqrt(c / d)
            h = np.ones((n, d, 1))
            H[sl, ci, 0] = 1.0
            ders = []
            for l in range(1, L + 2):
                a = np.matmul(Z[l - 1], h) * scale
                A[sl, ci, l - 1] = np.mean(a * a, axis=(1, 2))
                if l <= L:
                    if name == "relu":
                        zeros += int(np.count_nonzero(a == 0.0))
                    h, der = act(name, a)
                    H[sl, ci, l] = np.mean(h * h, axis=(1, 2))
                    X[sl, ci, l - 1] = np.mean(der * der, axis=(1, 2))
                    ders.append(der)
            delta = np.ones((n, d, 1))
            D[sl, ci, L] = 1.0
            for l in range(L, 0, -1):
                # delta^{(l)} = sigma'(a^{(l)}) * (W^{(l+1)})^T delta^{(l+1)}、W^{(l+1)} は Z[l]
                back = np.matmul(np.transpose(Z[l], (0, 2, 1)), delta) * scale
                delta = ders[l - 1] * back
                D[sl, ci, l - 1] = np.mean(delta * delta, axis=(1, 2))
        done += n
    return A, H, X, D, zeros


def worker(args):
    return run_nets(*args)


def mean_se(v):
    v = np.asarray(v, dtype=float)
    return float(np.mean(v)), float(np.std(v, ddof=1) / math.sqrt(len(v)))


def ratio_r(Dl, Xl, Dn, c):
    """r=mean(Dl)/(c mean(Xl) mean(Dn)) と、デルタ法の標準誤差。"""
    mD, mX, mN = np.mean(Dl), np.mean(Xl), np.mean(Dn)
    r = mD / (c * mX * mN)
    infl = Dl / mD - Xl / mX - Dn / mN
    se = abs(r) * np.std(infl, ddof=1) / math.sqrt(len(Dl))
    return float(r), float(se)


# ---------------------------------------------------------------- 実験 B
C_ADAM = 3.0


def grad_c(t, C=C_ADAM):
    return C if t % 3 == 1 else -1.0


def delta_star(beta, C=C_ADAM):
    S = 1.0 + beta + beta * beta
    A1 = (C * C + beta + beta * beta) / S
    A2 = (1.0 + beta * C * C + beta * beta) / S
    A3 = (1.0 + beta + beta * beta * C * C) / S
    return 1.0 / math.sqrt(A2) + 1.0 / math.sqrt(A3) - C / math.sqrt(A1)


def run_online(method, theta1, T, eta_fn, beta2=0.1, C=C_ADAM, keep=False):
    """theta_1..theta_{T+1} をたどる。戻り値：(theta_{T+1}, 後悔 R_T, theta_{3k+1} の列, 全軌跡)。"""
    theta = np.array(theta1, dtype=float).copy()
    v = np.zeros_like(theta)
    vhat = np.zeros_like(theta)
    regret = np.zeros_like(theta)
    starts = []
    traj = []
    for t in range(1, T + 1):
        if t % 3 == 1:
            starts.append(theta.copy())
        if keep:
            traj.append(theta.copy())
        g = grad_c(t, C)
        regret += g * (theta + 1.0)
        eta = eta_fn(t)
        if method == "sgd":
            step = eta * g
        elif method == "adam":
            v = beta2 * v + (1.0 - beta2) * g * g
            vh = v / (1.0 - beta2 ** t) if beta2 > 0.0 else v
            step = eta * g / np.sqrt(vh)
        elif method == "amsgrad":
            v = beta2 * v + (1.0 - beta2) * g * g
            vhat = np.maximum(vhat, v)
            step = eta * g / np.sqrt(vhat)
        else:
            raise ValueError(method)
        theta = np.clip(theta - step, -1.0, 1.0)
    starts.append(theta.copy())  # theta_{T+1}（T は 3 の倍数なので 3k+1 の形）
    if keep:
        traj.append(theta.copy())
    return theta, regret, np.array(starts), (np.array(traj) if keep else None)


def main():
    lines = []

    def log(msg):
        print(msg)
        lines.append(msg)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fails = []
    log(f"python {sys.version.split()[0]} numpy {np.__version__} matplotlib {matplotlib.__version__}")

    # ------------------------------------------------------------ 実験 A
    d, L, n_per = 256, 30, 200
    seeds = np.random.SeedSequence(SEED_A).spawn(3)
    seeds_narrow = np.random.SeedSequence(SEED_A + 1).spawn(3)
    jobs = [(s, d, L, n_per, 20) for s in seeds] + [(s, 4, 5, 200000, 200000) for s in seeds_narrow]
    with ProcessPoolExecutor(max_workers=6) as ex:
        res = list(ex.map(worker, jobs))
    A = np.concatenate([r[0] for r in res[:3]])
    H = np.concatenate([r[1] for r in res[:3]])
    X = np.concatenate([r[2] for r in res[:3]])
    D = np.concatenate([r[3] for r in res[:3]])
    zeros = sum(r[4] for r in res[:3])
    N = A.shape[0]
    log(f"[A] d={d} L={L} nets={N} (3 seeds x {n_per}), SeedSequence({SEED_A}).spawn(3)")

    for ci, (name, c) in enumerate(CONFIGS):
        tag = f"{name} c={c}"
        # A1
        for l in (2, 11, 21, 31):
            F = A[:, ci, l - 1] - c * H[:, ci, l - 1]  # H[:, ci, k] は H_k（k=0..L）
            m, se = mean_se(F)
            scale = float(np.mean(A[:, ci, l - 1]))
            ok = abs(m) <= 4 * se
            log(f"[A1] {tag} l={l}: mean(A_l - c H_(l-1))={m:.3e} SE={se:.3e} z={m/se:+.2f} (E A_l ~ {scale:.3e}) {'ok' if ok else 'FAIL'}")
            if not ok:
                fails.append(f"A1 {tag} l={l}")
        # A2
        if name == "relu":
            for l in (11, 21, 31):
                th = c * (c / 2.0) ** (l - 1)
                m, se = mean_se(A[:, ci, l - 1])
                ok = abs(m - th) <= 4 * se
                log(f"[A2] {tag} l={l}: mean A_l={m:.4e} theory={th:.4e} ratio={m/th:.4f} SE(ratio)={se/th:.4f} z={(m-th)/se:+.2f} {'ok' if ok else 'FAIL'}")
                if not ok:
                    fails.append(f"A2 {tag} l={l}")
        # A3
        for l in (1, 10, 20, 30):
            r, se = ratio_r(D[:, ci, l - 1], X[:, ci, l - 1], D[:, ci, l], c)
            ok = abs(r - 1.0) <= 4 * se + 0.05
            log(f"[A3] {tag} l={l}: r_l={r:.4f} SE={se:.4f} {'ok' if ok else 'FAIL'}")
            if not ok:
                fails.append(f"A3 {tag} l={l}")
        rs = [ratio_r(D[:, ci, l - 1], X[:, ci, l - 1], D[:, ci, l], c)[0] for l in range(1, L + 1)]
        corr = float(np.corrcoef(X[:, ci, 14], D[:, ci, 15])[0, 1])
        log(f"[A-report] {tag}: max_l |r_l-1|={max(abs(x - 1) for x in rs):.4f}, corr(X_15, D_16)={corr:+.3f}, mean X_15={np.mean(X[:, ci, 14]):.4f}")
        # A4
        if name == "relu":
            th = (c / 2.0) ** L
            m, se = mean_se(D[:, ci, 0])
            ok = abs(m / th - 1.0) <= 4 * se / th + 0.10
            log(f"[A4] {tag}: mean D_1={m:.4e} formula={(th):.4e} ratio={m/th:.4f} SE={se/th:.4f} {'ok' if ok else 'FAIL'}")
            if not ok:
                fails.append(f"A4 {tag}")
        else:
            th = c * c ** 30
            m, se = mean_se(A[:, ci, 30])
            log(f"[A-report] {tag}: mean A_31={m:.4e} (SE {se:.1e}); linearized prediction c^31={th:.4e}; ratio={m/th:.3e}")
            log(f"[A-report] {tag}: mean H_l at l=1,10,20,30: " + ", ".join(f"{np.mean(H[:, ci, l]):.4f}" for l in (1, 10, 20, 30)))
            log(f"[A-report] {tag}: mean D_l at l=1,10,20,30: " + ", ".join(f"{np.mean(D[:, ci, l - 1]):.4e}" for l in (1, 10, 20, 30)))
            if c <= 1.0:
                m, se = mean_se(H[:, ci, 30] - H[:, ci, 1])
                ok = (m < 0) and (abs(m) > 4 * se)
                log(f"[A5] {tag}: mean(H_30 - H_1)={m:.4e} SE={se:.2e} {'ok' if ok else 'FAIL'}")
                if not ok:
                    fails.append(f"A5 {tag}")
    ok = zeros == 0
    log(f"[A6] exact zeros among ReLU pre-activations (d=256): {zeros} {'ok' if ok else 'FAIL'}")
    if not ok:
        fails.append("A6")

    # 幅の小さい網（報告だけ）
    An = np.concatenate([r[0] for r in res[3:]])
    Xn = np.concatenate([r[2] for r in res[3:]])
    Dn = np.concatenate([r[3] for r in res[3:]])
    log(f"[A-narrow] d=4 L=5 nets={An.shape[0]}, SeedSequence({SEED_A + 1}).spawn(3)")
    for ci, (name, c) in enumerate(CONFIGS):
        if (name, c) not in (("relu", 2.0), ("tanh", 1.0), ("tanh", 2.0)):
            continue
        parts = []
        for l in (1, 3, 5):
            r, se = ratio_r(Dn[:, ci, l - 1], Xn[:, ci, l - 1], Dn[:, ci, l], c)
            parts.append(f"r_{l}={r:.4f}({se:.4f})")
        msg = f"[A-narrow] {name} c={c}: " + " ".join(parts) + f" mean X_3={np.mean(Xn[:, ci, 2]):.4f}"
        if name == "relu":
            th = (c / 2.0) ** 5
            m, se = mean_se(Dn[:, ci, 0])
            msg += f" cumulative mean D_1/(c/2)^5={m/th:.4f}({se/th:.4f})"
            th = c * (c / 2.0) ** 5
            m, se = mean_se(An[:, ci, 5])
            msg += f" forward mean A_6/theory={m/th:.4f}({se/th:.4f})"
        log(msg)

    # 図
    plt.rcParams["font.family"] = ["Yu Gothic", "MS Gothic", "Meiryo", "sans-serif"]
    plt.rcParams["mathtext.fontset"] = "cm"
    shown = {"relu": "ReLU", "tanh": "tanh"}
    rel_se = []
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.0))
    cols = {"relu": ["#1f4e9c", "#2a8a3e", "#c0392b"], "tanh": ["#7d5ba6", "#d98c1f", "#555555"]}
    lay_a = np.arange(1, L + 2)
    for ci, (name, c) in enumerate(CONFIGS):
        col = cols[name][ci % 3]
        ls = "-" if name == "relu" else "--"
        mk = "o" if name == "relu" else "s"
        for ax, V in ((axes[0], A), (axes[1], D)):
            mv = V[:, ci, :].mean(axis=0)
            sv = V[:, ci, :].std(axis=0, ddof=1) / math.sqrt(V.shape[0])
            rel_se.append(float(np.max(sv / mv)))
            ax.fill_between(lay_a, mv - sv, mv + sv, color=col, alpha=0.3, lw=0)
            ax.semilogy(lay_a, mv, ls=ls, marker=mk, ms=2.5, lw=1.0, color=col,
                        label=f"{shown[name]}, $\\kappa={c:g}$")
        if name == "relu":
            axes[0].semilogy(lay_a, c * (c / 2.0) ** (lay_a - 1), ls=":", lw=0.9, color="k")
            axes[1].semilogy(lay_a, (c / 2.0) ** (L + 1 - lay_a), ls=":", lw=0.9, color="k")
    axes[0].set_xlabel("層 $l$")
    axes[0].set_ylabel("$(a^{(l)}_i)^2$ の平均")
    axes[0].set_title("前向き", fontsize=9)
    axes[1].set_xlabel("層 $l$")
    axes[1].set_ylabel("$(\\delta^{(l)}_j)^2$ の平均")
    axes[1].set_title("後ろ向き", fontsize=9)
    for ax in axes:
        ax.grid(True, which="major", lw=0.3, alpha=0.6)
        ax.tick_params(labelsize=7.5)
    axes[0].legend(fontsize=6.5, loc="lower left", ncol=2, frameon=True)
    fig.tight_layout()
    FIG_VAR.parent.mkdir(exist_ok=True)
    fig.savefig(FIG_VAR, format="pdf")
    plt.close(fig)
    log(f"[A-report] figure band: max over configs and layers of SE/mean = {max(rel_se):.4f}")
    log(f"saved figure: {FIG_VAR.name}")

    # ------------------------------------------------------------ 実験 B
    T = 30000
    inits = np.concatenate([np.random.default_rng(s).uniform(-1.0, 1.0, 5)
                            for s in np.random.SeedSequence(SEED_B).spawn(3)])
    log(f"[B] C={C_ADAM} T={T} inits={np.array2string(inits, precision=3)} SeedSequence({SEED_B}).spawn(3)")
    scheds = {"s1": lambda t: 0.5 / math.sqrt(t), "s2": lambda t: 0.01}
    third = (T // 3) * 2 // 3
    for sname, fn in scheds.items():
        for method in ("adam", "sgd", "amsgrad"):
            theta, regret, starts, traj = run_online(method, inits, T, fn, keep=True)
            avg = regret / T
            if method == "adam":
                tail = starts[third:]
                all_one = bool(np.all(tail == 1.0))
                Ks = []
                for j in range(len(inits)):
                    col = starts[:, j]
                    k = len(col)
                    while k > 0 and col[k - 1] == 1.0:
                        k -= 1
                    Ks.append(k)
                ok = all_one and bool(np.all(avg >= 0.60))
                log(f"[B1] adam {sname}: tail theta_(3k+1)==1: {all_one}; K (first period from which it stays 1): max={max(Ks)} min={min(Ks)}; "
                    f"R_T/T min={avg.min():.4f} max={avg.max():.4f} {'ok' if ok else 'FAIL'}")
                if not ok:
                    fails.append(f"B1 {sname}")
            else:
                tail_max = float(np.max(traj[2 * T // 3:] + 1.0))
                ok = (tail_max <= 0.05) and bool(np.all(avg <= 0.05))
                key = "B2" if method == "sgd" else "B3"
                log(f"[{key}] {method} {sname}: max over last third of theta_t+1 = {tail_max:.4e}; R_T/T max={avg.max():.4f} min={avg.min():.4f} {'ok' if ok else 'FAIL'}")
                if not ok:
                    fails.append(f"{key} {sname}")
    for beta in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.99, 0.999):
        ds = delta_star(beta)
        theta, regret, _, _ = run_online("adam", np.array([0.0]), T, scheds["s2"], beta2=beta)
        end = float(theta[0])
        ok = (end == 1.0) if ds > 0 else (end + 1.0 <= 0.05)
        log(f"[B4] beta2={beta}: Delta*={ds:+.4f} theta_(T+1)={end:+.4f} R_T/T={float(regret[0]) / T:+.4f} {'ok' if ok else 'FAIL'}")
        if not ok:
            fails.append(f"B4 beta2={beta}")

    fig, ax = plt.subplots(figsize=(5.6, 2.7))
    nshow = 1500
    for method, col, lab in (("adam", "#c0392b", "Adam（$\\beta_1=0$, $\\beta_2=0.1$）"), ("sgd", "#1f4e9c", "SGD"),
                             ("amsgrad", "#2a8a3e", "AMSGrad")):
        _, _, _, traj = run_online(method, np.array([0.0]), nshow, scheds["s2"], keep=True)
        ax.plot(np.arange(1, nshow + 2), traj[:, 0], lw=0.8, color=col, label=lab)
    ax.axhline(-1.0, color="k", lw=0.5, ls=":")
    ax.axhline(1.0, color="k", lw=0.5, ls=":")
    ax.set_xlabel("$t$")
    ax.set_ylabel("$\\theta_t$")
    ax.set_ylim(-1.15, 1.15)
    ax.tick_params(labelsize=7.5)
    ax.legend(fontsize=7, loc="center right", frameon=True)
    fig.tight_layout()
    fig.savefig(FIG_ADAM, format="pdf")
    plt.close(fig)
    log(f"saved figure: {FIG_ADAM.name}")

    status = "PASS" if not fails else "FAIL"
    log(f"{status} {fails}")
    LOG_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    if fails:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
