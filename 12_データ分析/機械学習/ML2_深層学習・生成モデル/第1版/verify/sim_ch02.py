"""第2章の数値実験：逆伝播・自動微分・中心差分の比較。

このファイルの合否の基準と失敗の条件は、最初の実行の前に書いた。結果を見た後で変えない。

目的と理論値
  小さな全結合網（入力2 -> 隠れ層4 -> 隠れ層3 -> 出力1、2乗損失 (1/2)*(f(x)-y)^2）
  について、次の3つを同じデータ・同じ母数で比べる。
  (A) 本文の定理（全結合網の逆伝播）の勾配
  (B) 計算の図の上で1から組んだ逆モード自動微分（および前進モード自動微分）
  (C) 中心差分 (J(theta+h e_k)-J(theta-h e_k)) / (2h)

  滑らかな活性化関数 tanh（C^3 級）では、中心差分の相対誤差は
    e(h) <= C1 * h^2 + C2 * eps_mach / h
  に従う（eps_mach = 2^{-52} = 2.2204e-16）。
  したがって、打ち切りが支配的な側（大きい h）の log-log の傾きは約 2、
  丸めが支配的な側（小さい h）の傾きは約 -1、
  誤差が最小になる刻み h_min は eps_mach^{1/3} = 6.06e-6 の程度になる。

  負の対照として、同じ構造で活性化関数を ReLU にし、
  隠れ層の活性化前の値の1つが 0 に非常に近い（約 1e-5）母数を選ぶ。
  h がこの距離を超えて折れ目をまたぐと、中心差分の誤差は h^2 で減らなくなる。

設定
  - シード：SeedSequence(20260202).spawn(3) で独立な3個の母数初期値を生成。
  - データ：固定の5点（別シード default_rng(20260299) で1回だけ生成）。
  - 刻み：h = 10^{-1}, 10^{-1.5}, ..., 10^{-12}（23点、対数等間隔）。
  - 誤差の定義：勾配ベクトル全体の相対 L2 誤差 ||g_cd - g_bp||_2 / ||g_bp||_2。
  - 図は ../figs/fig02_cdiff.pdf に保存する（スクリプトからの相対パス）。

合格の基準（すべて満たせば合格）
  1. 3シードすべてで、手書きの逆伝播と DAG 逆モード AD の相対 L2 誤差が 1e-12 以下。
  2. 3シードすべてで、手書きの逆伝播と前進モード AD の相対 L2 誤差が 1e-12 以下。
  3. tanh（3シードそれぞれ）：
     (a) h in [1e-4, 1e-1] における log10(err) の log10(h) への回帰傾きが [1.85, 2.15]。
     (b) h in [1e-12, 1e-7] における log10(err) の log10(h) への回帰傾きが [-1.25, -0.75]。
     (c) 最小誤差を与える h_min が [1e-7, 1e-4] に入り、最小誤差が 1e-9 以下。
     (d) 3シードの平均の傾きと、h=1e-6 での相対誤差（およびシード間標準誤差）を報告する。
  4. 負の対照（ReLU、折れ目の近く）：
     (a) すべての活性化前の値が厳密に 0 でないとき、逆伝播と DAG 逆モード AD は 1e-12 以下で一致。
     (b) 折れ目をまたぐ h=1e-2 での相対誤差が 1e-4 を超え、
         h in [1e-4, 1e-1] の傾きが [1.85, 2.15] から外れる（理論どおり崩れる）。

失敗の条件：上のどれか1つでも外れれば不合格として、非0で終了する。
"""
import math
import pathlib
import sys

import numpy as np

# 図の保存先（スクリプトからの相対パス）
HERE = pathlib.Path(__file__).resolve().parent
FIG_PATH = HERE.parent / "figs" / "fig02_cdiff.pdf"
LOG_PATH = HERE / "sim_ch02.log"

DIMS = [2, 4, 3, 1]
HS = np.logspace(-1, -12, 23)


def pack_params(params):
    return np.concatenate([w.ravel() for w in params])


def unpack_params(vec):
    ws = []
    idx = 0
    for l in range(len(DIMS) - 1):
        d_in, d_out = DIMS[l], DIMS[l + 1]
        W = vec[idx:idx + d_out * d_in].reshape(d_out, d_in)
        idx += d_out * d_in
        b = vec[idx:idx + d_out]
        idx += d_out
        ws.append((W, b))
    return ws


def param_count():
    return sum(DIMS[l + 1] * (DIMS[l] + 1) for l in range(len(DIMS) - 1))


def act_fn(z, kind):
    if kind == "tanh":
        return np.tanh(z)
    elif kind == "relu":
        return np.maximum(0.0, z)
    raise ValueError(kind)


def act_deriv(z, kind):
    if kind == "tanh":
        t = np.tanh(z)
        return 1.0 - t * t
    elif kind == "relu":
        return (z > 0.0).astype(float)
    raise ValueError(kind)


def forward_loss(vec, X, y, kind):
    """平均をとった2乗損失 (1/(2n)) sum_i (f(x_i) - y_i)^2。切片に罰則なし。"""
    layers = unpack_params(vec)
    n = X.shape[0]
    total = 0.0
    for i in range(n):
        h = X[i]
        for l, (W, b) in enumerate(layers):
            a = W @ h + b
            h = act_fn(a, kind) if l < len(layers) - 1 else a
        diff = h[0] - y[i]
        total += 0.5 * diff * diff
    return total / n


def backprop_grad(vec, X, y, kind):
    """本文の定理（全結合網の逆伝播）の直接実装。"""
    layers = unpack_params(vec)
    n = X.shape[0]
    L_tot = len(layers)
    grads_W = [np.zeros_like(W) for W, _ in layers]
    grads_b = [np.zeros_like(b) for _, b in layers]

    for i in range(n):
        hs = [X[i]]
        as_ = []
        h = X[i]
        for l, (W, b) in enumerate(layers):
            a = W @ h + b
            as_.append(a)
            h = act_fn(a, kind) if l < L_tot - 1 else a
            hs.append(h)
        # 出力層の delta（2乗損失 (1/2)(a-y)^2、標本平均なので 1/n を掛ける）
        delta = np.array([(as_[-1][0] - y[i]) / n])
        for l in range(L_tot - 1, -1, -1):
            grads_W[l] += np.outer(delta, hs[l])
            grads_b[l] += delta
            if l > 0:
                W_next = layers[l][0]
                delta = act_deriv(as_[l - 1], kind) * (W_next.T @ delta)

    flat = []
    for gW, gb in zip(grads_W, grads_b):
        flat.append(gW.ravel())
        flat.append(gb.ravel())
    return np.concatenate(flat)


class Node:
    """スカラーの計算の図（DAG）の節。逆モード自動微分の最小実装。"""
    __slots__ = ("val", "grad", "parents")

    def __init__(self, val, parents=()):
        self.val = float(val)
        self.grad = 0.0
        self.parents = parents  # ((parent_node, local_partial), ...)


def dag_loss_and_grad(vec, X, y, kind):
    nodes = []

    def make(val, parents=()):
        nd = Node(val, parents)
        nodes.append(nd)
        return nd

    def add(a, b):
        return make(a.val + b.val, ((a, 1.0), (b, 1.0)))

    def sub(a, b):
        return make(a.val - b.val, ((a, 1.0), (b, -1.0)))

    def mul(a, b):
        return make(a.val * b.val, ((a, b.val), (b, a.val)))

    def act(a):
        if kind == "tanh":
            t = math.tanh(a.val)
            return make(t, ((a, 1.0 - t * t),))
        else:
            if a.val > 0.0:
                return make(a.val, ((a, 1.0),))
            return make(0.0, ((a, 0.0),))

    p_nodes = [make(v) for v in vec]
    # Unpack parameter nodes
    layers = []
    idx = 0
    for l in range(len(DIMS) - 1):
        d_in, d_out = DIMS[l], DIMS[l + 1]
        W = [p_nodes[idx + r * d_in:idx + (r + 1) * d_in] for r in range(d_out)]
        idx += d_out * d_in
        b = p_nodes[idx:idx + d_out]
        idx += d_out
        layers.append((W, b))

    n = X.shape[0]
    total = make(0.0)
    for i in range(n):
        h = [make(xij) for xij in X[i]]
        for l, (W, b) in enumerate(layers):
            a_vec = []
            for r in range(len(b)):
                s = b[r]
                for c in range(len(h)):
                    s = add(s, mul(W[r][c], h[c]))
                a_vec.append(s)
            h = [act(u) for u in a_vec] if l < len(layers) - 1 else a_vec
        yi = make(y[i])
        diff = sub(h[0], yi)
        sq = mul(diff, diff)
        coeff = make(0.5 / n)
        total = add(total, mul(coeff, sq))

    # 逆向きにたどる
    total.grad = 1.0
    for nd in reversed(nodes):
        if nd.grad == 0.0:
            continue
        for parent, local in nd.parents:
            parent.grad += local * nd.grad

    return total.val, np.array([p.grad for p in p_nodes])


def forward_ad_grad(vec, X, y, kind):
    """二重数 (val, dot) による前進モード自動微分。"""
    p = len(vec)
    grad = np.zeros(p)
    n = X.shape[0]

    def f_dual(v, d):
        # unpack
        layers = []
        idx = 0
        for l in range(len(DIMS) - 1):
            d_in, d_out = DIMS[l], DIMS[l + 1]
            W = v[idx:idx + d_out * d_in].reshape(d_out, d_in)
            dW = d[idx:idx + d_out * d_in].reshape(d_out, d_in)
            idx += d_out * d_in
            b = v[idx:idx + d_out]
            db = d[idx:idx + d_out]
            idx += d_out
            layers.append((W, b, dW, db))

        total_d = 0.0
        for i in range(n):
            h = X[i]
            dh = np.zeros_like(h)
            for l, (W, b, dW, db) in enumerate(layers):
                a = W @ h + b
                da = dW @ h + W @ dh + db
                if l < len(layers) - 1:
                    h = act_fn(a, kind)
                    dh = act_deriv(a, kind) * da
                else:
                    h = a
                    dh = da
            diff = h[0] - y[i]
            total_d += diff * dh[0]
        return total_d / n

    for k in range(p):
        e = np.zeros(p)
        e[k] = 1.0
        grad[k] = f_dual(vec, e)
    return grad


def central_diff_grad(vec, X, y, kind, h):
    p = len(vec)
    g = np.zeros(p)
    for k in range(p):
        step = np.zeros(p)
        step[k] = h
        fp = forward_loss(vec + step, X, y, kind)
        fm = forward_loss(vec - step, X, y, kind)
        g[k] = (fp - fm) / (2.0 * h)
    return g


def fit_slope(hs, errs, lo, hi):
    mask = (hs >= lo * (1 - 1e-12)) & (hs <= hi * (1 + 1e-12))
    return float(np.polyfit(np.log10(hs[mask]), np.log10(errs[mask]), 1)[0])


def main():
    lines = []

    def log(msg):
        print(msg)
        lines.append(msg)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    log(f"python {sys.version.split()[0]} numpy {np.__version__} matplotlib {matplotlib.__version__}")
    log(f"network dims={DIMS}, params={param_count()}")

    data_rng = np.random.default_rng(20260299)
    X = data_rng.normal(size=(5, DIMS[0]))
    y = data_rng.normal(size=5)

    seeds = np.random.SeedSequence(20260202).spawn(3)
    fails = []

    # ---- tanh: 3 independent parameter seeds ----
    tanh_curves = []
    trunc_slopes = []
    round_slopes = []
    h_mins = []
    e_mins = []
    e_1e6 = []

    for s_idx, ss in enumerate(seeds):
        rng = np.random.default_rng(ss)
        theta = rng.normal(scale=0.7, size=param_count())
        g_bp = backprop_grad(theta, X, y, "tanh")
        loss_dag, g_dag = dag_loss_and_grad(theta, X, y, "tanh")
        loss_ref = forward_loss(theta, X, y, "tanh")
        g_fwd = forward_ad_grad(theta, X, y, "tanh")

        err_dag = np.linalg.norm(g_dag - g_bp) / np.linalg.norm(g_bp)
        err_fwd = np.linalg.norm(g_fwd - g_bp) / np.linalg.norm(g_bp)
        err_loss = abs(loss_dag - loss_ref)
        if err_dag > 1e-12 or err_loss > 1e-13:
            fails.append(("tanh", s_idx, "dag", err_dag, err_loss))
        if err_fwd > 1e-12:
            fails.append(("tanh", s_idx, "fwd", err_fwd))

        errs = np.array([
            np.linalg.norm(central_diff_grad(theta, X, y, "tanh", h) - g_bp) / np.linalg.norm(g_bp)
            for h in HS
        ])
        tanh_curves.append(errs)

        st = fit_slope(HS, errs, 1e-4, 1e-1)
        sr = fit_slope(HS, errs, 1e-12, 1e-7)
        idx_min = int(np.argmin(errs))
        h_min = float(HS[idx_min])
        e_min = float(errs[idx_min])
        idx_1e6 = int(np.argmin(np.abs(HS - 1e-6)))
        trunc_slopes.append(st)
        round_slopes.append(sr)
        h_mins.append(h_min)
        e_mins.append(e_min)
        e_1e6.append(float(errs[idx_1e6]))

        if not (1.85 <= st <= 2.15):
            fails.append(("tanh", s_idx, "trunc_slope", st))
        if not (-1.25 <= sr <= -0.75):
            fails.append(("tanh", s_idx, "round_slope", sr))
        if not (1e-7 <= h_min <= 1e-4) or e_min > 1e-9:
            fails.append(("tanh", s_idx, "valley", h_min, e_min))

        log(f"tanh seed{s_idx}: |g_dag-g_bp|/g={err_dag:.2e} |g_fwd-g_bp|/g={err_fwd:.2e} "
            f"slope_trunc={st:.3f} slope_round={sr:.3f} h_min={h_min:.2e} e_min={e_min:.2e} e(1e-6)={errs[idx_1e6]:.2e}")

    log(f"tanh mean slope_trunc={np.mean(trunc_slopes):.3f} (SE={np.std(trunc_slopes, ddof=1)/np.sqrt(3):.3f}), "
        f"mean slope_round={np.mean(round_slopes):.3f} (SE={np.std(round_slopes, ddof=1)/np.sqrt(3):.3f})")
    log(f"tanh mean e(1e-6)={np.mean(e_1e6):.3e} (SE={np.std(e_1e6, ddof=1)/np.sqrt(3):.3e})")

    # ---- Negative control: ReLU near a kink ----
    relu_rng = np.random.default_rng(20260205)
    theta_r = relu_rng.normal(scale=0.7, size=param_count())
    # Set bias b^(1)_0 so that a^(1)_0(X[0]) = 1e-5 (near a kink!)
    layers_r = unpack_params(theta_r)
    W1, b1 = layers_r[0]
    a10_no_b = float(W1[0] @ X[0])
    b1[0] = -a10_no_b + 1e-5
    layers_r[0] = (W1, b1)
    theta_r = pack_params([arr for pair in layers_r for arr in pair])

    # Confirm no pre-activation is strictly 0
    min_abs_a = float("inf")
    for i in range(X.shape[0]):
        h = X[i]
        for l, (W, b) in enumerate(layers_r):
            a = W @ h + b
            if l < len(layers_r) - 1:
                min_abs_a = min(min_abs_a, float(np.min(np.abs(a))))
                h = act_fn(a, "relu")
    log(f"relu negative control: min |a^(l)_j| = {min_abs_a:.3e}")

    g_bp_r = backprop_grad(theta_r, X, y, "relu")
    _, g_dag_r = dag_loss_and_grad(theta_r, X, y, "relu")
    err_dag_r = np.linalg.norm(g_dag_r - g_bp_r) / np.linalg.norm(g_bp_r)
    if err_dag_r > 1e-12:
        fails.append(("relu", "dag", err_dag_r))
    errs_r = np.array([
        np.linalg.norm(central_diff_grad(theta_r, X, y, "relu", h) - g_bp_r) / np.linalg.norm(g_bp_r)
        for h in HS
    ])
    idx_1e2 = int(np.argmin(np.abs(HS - 1e-2)))
    st_r = fit_slope(HS, errs_r, 1e-4, 1e-1)
    if errs_r[idx_1e2] <= 1e-4:
        fails.append(("relu", "kink_error_too_small", errs_r[idx_1e2]))
    if 1.85 <= st_r <= 2.15:
        fails.append(("relu", "kink_slope_unexpected", st_r))
    log(f"relu: |g_dag-g_bp|/g={err_dag_r:.2e} slope(1e-4..1e-1)={st_r:.3f} e(1e-2)={errs_r[idx_1e2]:.2e} e(1e-6)={errs_r[int(np.argmin(np.abs(HS-1e-6)))]:.2e}")

    # ---- Plot ----
    FIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    colors = ["#1F4E79", "#2E6B30", "#5B3A8C"]
    for s_idx, errs in enumerate(tanh_curves):
        ax.loglog(HS, errs, marker="o", ms=3.0, lw=1.2, color=colors[s_idx],
                  label=f"tanh (seed {s_idx + 1})")
    ax.loglog(HS, errs_r, marker="s", ms=3.0, lw=1.3, ls="--", color="#A12A2A",
              label="ReLU (near kink)")

    # Reference slopes +2 and -1 anchored smoothly
    h_tr = np.array([3e-5, 1e-1])
    ax.loglog(h_tr, 1.5e-1 * (h_tr / 1e-1) ** 2, color="#555555", ls=":", lw=1.0, label="slope 2 / -1")
    h_rd = np.array([1e-12, 1e-6])
    ax.loglog(h_rd, 3e-5 * (h_rd / 1e-12) ** (-1), color="#555555", ls=":", lw=1.0)

    eps = np.finfo(float).eps
    h_th = eps ** (1.0 / 3.0)
    ax.axvline(h_th, color="#B35C00", ls="-.", lw=0.9, label=r"$\varepsilon_{\mathrm{mach}}^{1/3}$")

    ax.set_xlabel(r"step size $h$")
    ax.set_ylabel(r"relative $L^2$ error $\|\hat g_{\mathrm{cd}} - g_{\mathrm{bp}}\|_2 / \|g_{\mathrm{bp}}\|_2$")
    ax.set_xlim(1e-12 * 0.7, 1e-1 * 1.4)
    ax.set_ylim(1e-12, 1.0)
    ax.invert_xaxis()
    ax.grid(True, which="major", alpha=0.25)
    ax.legend(fontsize=7.5, loc="upper right", ncol=2, frameon=True)
    fig.tight_layout()
    fig.savefig(FIG_PATH, format="pdf")
    plt.close(fig)
    log(f"saved figure: {FIG_PATH.name}")

    status = "FAIL" if fails else "PASS"
    log(f"{status} {fails}")
    LOG_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
