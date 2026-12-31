"""第11章の数値実験（parts/ch11.tex の 11.6 節）。合否の基準は実行の前に下に固定した。

(A) 乱数なし。ローレンツ、デバイ、ドルーデ（導体は正則な部分 chi_r）の chi'' から
    chi' を主値積分で計算し、式の chi' と比べる。
    基準：N=2000 で最大の差 <= 1e-3。N=1000 の誤差 / N=2000 の誤差 >= 2
    （N=1000 の誤差が 1e-10 未満なら比は問わない）。
(B) 磁場 B=1 の中の、ばね k=(1,2) に閉じ込めた荷電粒子（m=q=1、摩擦 0.5、k_B=1）。
    L = x*vy - y*vx の時刻 40 での平均（40000 本）。厳密な遷移（刻み 1）。
    理論値は定常共分散の方程式（リアプノフ方程式）から。雑音の共分散はヴァン・ローンの方法で別に作る。
    基準（独立なシード 3 個すべて）：
      平衡 Tx=Ty=1：|平均| <= 3 SE
      非平衡 Tx=1, Ty=3（失敗条件）：|平均 - 理論| <= 3 SE かつ |理論| > 5 SE
"""
import sys
import numpy as np
from scipy.linalg import expm, solve_continuous_lyapunov

PI = np.pi


# ---------- (A) ----------
def kk_real(V, omega, N, scale):
    """chi'(omega) = (2/pi) int_0^inf (u V(u) - omega V(omega)) / (u^2 - omega^2) du"""
    th = (np.arange(N) + 0.5) * (PI / 2) / N
    u = scale * np.tan(th)
    w = scale / np.cos(th) ** 2 * (PI / 2) / N
    om = np.asarray(omega)[:, None]
    num = u * V(u) - om * V(om)
    return (2 / PI) * np.sum(num / (u ** 2 - om ** 2) * w, axis=1)


def models():
    lor = lambda w: 0.5 / (1 - w ** 2 - 0.1j * w)
    deb = lambda w: 73.0 / 78.0 / (1 - 1j * w)          # Delta/78 に縮めた形
    wp2, g = 1.0, 0.5
    drude_r = lambda w: -wp2 / (g * (g - 1j * w))       # hat chi_r
    return {"Lorentz": lor, "Debye": deb, "Drude(chi_r)": drude_r}


def part_a():
    omega = np.array([0.0137, 0.3, 0.73, 0.9, 1.013, 1.37, 2.9])
    ok = True
    for name, f in models().items():
        err = {}
        for N in (1000, 2000):
            approx = kk_real(lambda u: f(u).imag, omega, N, 1.0)
            err[N] = np.max(np.abs(approx - f(omega).real))
        ratio = err[1000] / max(err[2000], 1e-300)
        good = err[2000] <= 1e-3 and (ratio >= 2 or err[1000] < 1e-10)
        ok &= good
        print(f"(A) {name:13s} err1000={err[1000]:.2e} err2000={err[2000]:.2e} ratio={ratio:.1f} {'OK' if good else 'NG'}")
    return ok


# ---------- (B) ----------
def part_b():
    gam, kx, ky, B = 0.5, 1.0, 2.0, 1.0
    A = np.array([[0, 0, 1, 0], [0, 0, 0, 1], [-kx, 0, -gam, B], [0, -ky, -B, -gam]], float)
    n_path, n_step, h = 40000, 40, 1.0
    ok = True
    for label, (Tx, Ty) in [("eq", (1.0, 1.0)), ("noneq", (1.0, 3.0))]:
        Q = np.diag([0, 0, 2 * gam * Tx, 2 * gam * Ty])
        S = solve_continuous_lyapunov(A, -Q)
        theory = S[0, 3] - S[1, 2]
        # Van Loan: 刻み h の雑音の共分散
        M = expm(np.block([[-A, Q], [np.zeros((4, 4)), A.T]]) * h)
        F = M[4:, 4:].T
        Qh = F @ M[:4, 4:]
        Lc = np.linalg.cholesky((Qh + Qh.T) / 2)
        for seq in np.random.SeedSequence(1101).spawn(3):
            rng = np.random.default_rng(seq)
            x = np.zeros((n_path, 4))
            for _ in range(n_step):
                x = x @ F.T + rng.standard_normal((n_path, 4)) @ Lc.T
            L = x[:, 0] * x[:, 3] - x[:, 1] * x[:, 2]
            m, se = L.mean(), L.std(ddof=1) / np.sqrt(n_path)
            if label == "eq":
                good = abs(m) <= 3 * se
            else:
                good = abs(m - theory) <= 3 * se and abs(theory) > 5 * se
            ok &= good
            print(f"(B) {label:5s} theory={theory:+.4f} mean={m:+.4f} SE={se:.4f} dev={abs(m - theory) / se:.2f}SE {'OK' if good else 'NG'}")
    return ok


if __name__ == "__main__":
    a = part_a()
    b = part_b()
    sys.exit(0 if a and b else 1)
