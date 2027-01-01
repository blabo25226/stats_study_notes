"""第6章の数値実験：区間 [0, L] の c_t = D c_xx - k c^n を解いて、定常の勾配と閾値の位置を調べる。

乱数は使わない（決定論的な計算）。合否の基準は実行の前に以下のとおり固定した。結果を見て変えない。

模型   c_t = D c_xx - k c^n（n = 1, 2）、x = 0 で流束 -D c_x = J、x = L で流束 0、初期値 c = 0。
       D = 1, k = 1（したがって n = 1 で lambda = 1）。
解法   幅 h = L/N のセルに分ける保存形の差分（セル中心の値）。時間は陰的な BDF 法
       （scipy の solve_ivp、rtol = 1e-9、atol = 1e-13、ヤコビ行列の非零の位置を指定）。
基準条件 n = 1: J = 1,  L = 10, N = 400,  終了時刻 T = 30。閾値 theta = exp(-3)。
         n = 2: J = 12, L = 40, N = 1600, 終了時刻 T = 3000。閾値 theta = 0.375。
       （n = 2 の半直線の定常解は 6/(x+1)^2 で、x0 = 1。theta = 0.375 の位置は x = 3。）
閾値の位置は、セル中心の値を3次スプラインで結んで c = theta となる x を求める。

合格の基準（すべて満たせば合格。1つでも外れたら、その項目は不合格と書く）
 (i)   終了時刻の値と定常解の相対誤差の最大値が 1e-3 以下。
       n = 1: 全区間で有限区間の解 c_L と比べ、さらに x <= 5 で半直線の解 exp(-x) と比べる。
       n = 2: x <= 10 で半直線の解 6/(x+1)^2 と比べる。有限区間の影響は、事前の見積もりで
              0.5 ((x+1)/(L+1))^6 程度（x <= 10 で 2e-4 以下）。
 (ii)  J を 2 倍にしたときの閾値の位置のずれが、予測と 2e-3 以内で一致する。
       n = 1: log 2。n = 2: 1 - 2^(-1/3)。
 (iii) n = 1 で、c(x,t) が定常値 c_L(x) の半分に達する時刻 t_half が、
       x = 3, 4, 5 で漸近式 x/2 + 1/4 と 0.05 以内で一致する。
       また x = 1, 3, 4, 5 で、半直線の厳密な式の根と 0.01 以内で一致する。
       （x = 1 の漸近式との差は、記録するだけで基準にしない。）
 (iv)  N を 2 倍にしたとき、(ii) のずれと x = 3 の濃度（相対値）の変化が、どちらも 5e-4 以下。
 (v)   失敗する範囲（事前の予想）：n = 2 で L = 5, N = 200 にすると、x <= 4 の半直線の解との
       相対誤差が 1% を超える（有限の区間では、(i) の比較は成り立たない）。

使い方: python sim_ch06.py   （不合格があれば終了コード 1）
"""
import json
import math
import pathlib
import platform
import sys

import matplotlib
import numpy as np
import scipy
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq
from scipy.sparse import diags
from scipy.special import erfc, erfcx

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
FIGS = HERE.parent / "figs"
D, K = 1.0, 1.0


def solve(n, J, L, N, T, t_eval=None):
    h = L / N
    x = (np.arange(N) + 0.5) * h

    def rhs(_t, c):
        face = np.empty(N + 1)
        face[0] = J
        face[1:-1] = -D * np.diff(c) / h
        face[-1] = 0.0
        return (face[:-1] - face[1:]) / h - K * np.abs(c) ** (n - 1) * c

    def jac(_t, c):
        off = np.full(N - 1, D / h**2)
        main = np.full(N, -2 * D / h**2)
        main[0] += D / h**2
        main[-1] += D / h**2
        main -= K * n * np.abs(c) ** (n - 1)
        return diags([off, main, off], [-1, 0, 1], format="csc")

    sol = solve_ivp(rhs, (0.0, T), np.zeros(N), method="BDF", jac=jac,
                    rtol=1e-9, atol=1e-13, t_eval=t_eval)
    if not sol.success:
        raise RuntimeError(sol.message)
    return x, sol.t, sol.y


def position(x, c, theta):
    s = CubicSpline(x, c)
    i = int(np.argmax(c < theta))
    return brentq(lambda z: float(s(z)) - theta, x[i - 1], x[i])


def c_finite(x, J, L):
    return J / math.sqrt(D * K) * np.cosh(L - x) / math.sinh(L)


def frac_half_line(x, t):
    """半直線で c(x,t)/c_inf(x)（D = k = 1）。erfcx で桁落ちを避ける。"""
    a = x / (2 * math.sqrt(t)) - math.sqrt(t)
    b = x / (2 * math.sqrt(t)) + math.sqrt(t)
    return 0.5 * (erfc(a) - math.exp(-a * a) * erfcx(b))


def main():
    print("python", platform.python_version(), "numpy", np.__version__,
          "scipy", scipy.__version__, "matplotlib", matplotlib.__version__)
    res = {"versions": {"python": platform.python_version(), "numpy": np.__version__,
                        "scipy": scipy.__version__, "matplotlib": matplotlib.__version__}}
    checks = {}
    cfg = {1: dict(J=1.0, L=10.0, N=400, T=30.0, theta=math.exp(-3), pred=math.log(2)),
           2: dict(J=12.0, L=40.0, N=1600, T=3000.0, theta=0.375, pred=1 - 2 ** (-1 / 3))}
    for n, p in cfg.items():
        out = {}
        for N in (p["N"], 2 * p["N"]):
            x, _, y = solve(n, p["J"], p["L"], N, p["T"])
            x, _, y2 = solve(n, 2 * p["J"], p["L"], N, p["T"])[0], None, solve(
                n, 2 * p["J"], p["L"], N, p["T"])[2]
            c1, c2 = y[:, -1], y2[:, -1]
            shift = position(x, c2, p["theta"]) - position(x, c1, p["theta"])
            r = {"shift": shift, "c3": float(CubicSpline(x, c1)(3.0)),
                 "x_theta": position(x, c1, p["theta"])}
            if n == 1:
                r["err_finite"] = float(np.max(np.abs(c1 / c_finite(x, p["J"], p["L"]) - 1)))
                m = x <= 5
                r["err_half"] = float(np.max(np.abs(c1[m] / np.exp(-x[m]) - 1)))
            else:
                m = x <= 10
                r["err_half"] = float(np.max(np.abs(c1[m] / (6 / (x[m] + 1) ** 2) - 1)))
            out[N] = r
            print(f"n={n} N={N}", {k: float(f"{v:.6g}") for k, v in r.items()}, "pred shift", p["pred"])
        base, fine = out[p["N"]], out[2 * p["N"]]
        res[f"n{n}"] = {str(k): v for k, v in out.items()}
        errs = [base["err_half"]] + ([base["err_finite"]] if n == 1 else [])
        checks[f"(i) n={n}"] = max(errs) <= 1e-3
        checks[f"(ii) n={n}"] = abs(base["shift"] - p["pred"]) <= 2e-3
        checks[f"(iv) n={n}"] = (abs(base["shift"] - fine["shift"]) <= 5e-4
                                 and abs(fine["c3"] / base["c3"] - 1) <= 5e-4)

    # (iii) 半分に達する時刻
    p = cfg[1]
    ts = np.linspace(0, 6, 6001)
    x, t, y = solve(1, p["J"], p["L"], p["N"], 6.0, t_eval=ts)
    spline = CubicSpline(x, y, axis=0)
    halves = {}
    for xx in (1.0, 2.0, 3.0, 4.0, 5.0):
        F = spline(xx) / c_finite(xx, p["J"], p["L"])
        i = int(np.argmax(F >= 0.5))
        th = t[i - 1] + (0.5 - F[i - 1]) / (F[i] - F[i - 1]) * (t[i] - t[i - 1])
        exact = brentq(lambda s: frac_half_line(xx, s) - 0.5, 1e-3, 20.0)
        halves[xx] = {"numeric": float(th), "exact_half_line": float(exact), "asym": xx / 2 + 0.25}
        print(f"x={xx}: t_half numeric {th:.4f}, half-line exact {exact:.4f}, x/2+1/4 = {xx/2+0.25}")
    res["t_half"] = {str(k): v for k, v in halves.items()}
    checks["(iii) asymptotic x=3,4,5"] = all(abs(halves[v]["numeric"] - halves[v]["asym"]) <= 0.05
                                             for v in (3.0, 4.0, 5.0))
    checks["(iii) exact x=1,3,4,5"] = all(abs(halves[v]["numeric"] - halves[v]["exact_half_line"]) <= 0.01
                                          for v in (1.0, 3.0, 4.0, 5.0))

    # (v) 失敗する範囲
    x5, _, y5 = solve(2, 12.0, 5.0, 200, 3000.0)
    m = x5 <= 4
    err5 = float(np.max(np.abs(y5[m, -1] / (6 / (x5[m] + 1) ** 2) - 1)))
    res["L5_error"] = err5
    print(f"n=2 L=5: max relative error on x<=4 = {err5:.4f}")
    checks["(v) expected failure L=5"] = err5 > 1e-2

    res["checks"] = checks
    for k, v in checks.items():
        print(("pass " if v else "FAIL ") + k)
    (HERE / "ch06_sim_summary.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")

    # 図：定常への近づき方
    plt.rcParams.update({"font.family": ["Yu Gothic", "MS Gothic"], "pdf.fonttype": 42,
                         "font.size": 9, "axes.unicode_minus": False})
    FIGS.mkdir(exist_ok=True)
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.6))
    styles = [(0.25, ":"), (1.0, "-."), (2.0, "--")]
    for tt, st in styles:
        a.plot(x, y[:, int(round(tt / 0.001))], st, color="C0", lw=1.3, label=f"$t={tt:g}$")
    a.plot(x, c_finite(x, 1.0, p["L"]), color="k", lw=1.0, label="定常")
    a.set_xlim(0, 5)
    a.set_ylim(0, 1.05)
    a.set_xlabel("$x/\\lambda$")
    a.set_ylabel("$c\\,/\\,c_0$")
    a.set_title("(a) 濃度（$t$ の単位は $1/k$）", fontsize=9)
    a.legend(frameon=False)
    xs = np.linspace(0.05, 5, 100)
    b.plot(xs, [brentq(lambda s: frac_half_line(v, s) - 0.5, 1e-6, 20.0) for v in xs],
           color="k", lw=1.0, label="厳密な式の根")
    b.plot(xs, xs / 2 + 0.25, "--", color="C1", label="$x/2\\lambda+1/4$")
    b.plot(list(halves), [halves[v]["numeric"] for v in halves], "o", color="C0", label="差分法")
    b.set_xlabel("$x/\\lambda$")
    b.set_ylabel("$k\\,t_{1/2}$")
    b.set_title("(b) 定常値の半分に達する時刻", fontsize=9)
    b.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIGS / "ch06_approach.pdf")
    plt.close(fig)
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
