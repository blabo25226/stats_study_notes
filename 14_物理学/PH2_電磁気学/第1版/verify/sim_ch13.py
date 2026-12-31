"""第13章の数値実験：大きさのある源の放射電力と、電気双極子の式とのずれ（乱数は使わない）。

源：z軸上の長さ d の細い線。複素電流 I(z)=I0（|z|<d/2）、両端に電荷 ±I0/(-iω) がたまる（時間は e^{-iωt}）。
単位は c=μ0=ε0=1、ω=2π（波長 λ=1）。遅延ポテンシャルを線と端の電荷で数値積分し、
大きい球の上でポインティングの流れを積分して平均電力 P_num を出す。
比較する理論値は、同じ双極子モーメント p0=I0 d/(iω) の電気双極子の平均電力
P_dip=μ0 |p0|^2 ω^4/(12π c)。

補正の次数（実行前に導く）：源が原点対称（J(-r')=-J(r') ではなく、この線電流は
I(-z)=I(z)）なので、遅延の展開 e^{ik r'·r̂} の奇数次は打ち消し、放射場の補正は
(d/λ)^2 から始まる。電力は場の2乗なので、相対ずれ δ=|P_num-P_dip|/P_dip も
(d/λ)^2 で始まる。

合否の基準（結果を見る前に固定した）
  P1  d/λ ∈ {0.05, 0.10, 0.20, 0.40} の4段階。観測半径 r=20 λ。
  P2  4点の log δ 対 log(d/λ) の最小二乗の傾きが 2.0±0.35。
  P3  δ(0.05)<0.020 かつ δ(0.40)>0.050。
  P4  線の分割を2倍にしても、各 d で P_num の相対変化が 0.01 未満。
  F   失敗条件：d/λ=1.0 では δ>0.20（双極子近似が使えない）。
  L   ローレンツ条件：d/λ=0.4 の近くの点 (0.3,0,0.4) で |-iωφ+∇・A|/|ωφ|<1e-3。
  刻み：線の分割 N=80（P4 では 160）、球面の角度分割 nθ=48、nφ=24。
"""
import sys
import numpy as np

OK = []
C = 1.0
MU0 = 1.0
OMEGA = 2.0 * np.pi
LAM = C * 2.0 * np.pi / OMEGA
K = OMEGA / C
I0 = 1.0
RATIOS = np.array([0.05, 0.10, 0.20, 0.40])
R_OBS = 20.0 * LAM
N_LINE = 80
N_TH, N_PH = 48, 24


def judge(name, cond, info):
    OK.append(bool(cond))
    print(f"[{'合格' if cond else '不合格'}] {name}: {info}")


def p_dipole(d):
    p0 = I0 * d / (-1j * OMEGA)
    return MU0 * (np.abs(p0) ** 2) * OMEGA ** 4 / (12.0 * np.pi * C)


def fields_from_line(rvec, d, n_line):
    """遅延ポテンシャルの周波数表示から E, B を差分で作る。"""
    z = np.linspace(-0.5 * d, 0.5 * d, n_line + 1)
    dz = d / n_line
    # 台形則
    w = np.ones(n_line + 1)
    w[0] = w[-1] = 0.5
    src = np.stack([np.zeros_like(z), np.zeros_like(z), z], axis=1)

    def A_phi(x):
        R = np.linalg.norm(x - src, axis=1)
        green = np.exp(1j * K * R) / (4.0 * np.pi * R)
        Az = MU0 * I0 * np.sum(w * green) * dz
        # 端の電荷 Q± = ± I0/(iω)（連続の式）
        Q = I0 / (-1j * OMEGA)
        Rp = np.linalg.norm(x - np.array([0.0, 0.0, 0.5 * d]))
        Rm = np.linalg.norm(x - np.array([0.0, 0.0, -0.5 * d]))
        phi = (Q * np.exp(1j * K * Rp) / Rp - Q * np.exp(1j * K * Rm) / Rm) / (
            4.0 * np.pi
        )
        return np.array([0.0, 0.0, Az]), phi

    h = 1.0e-4 * LAM
    A0, phi0 = A_phi(rvec)
    # 勾配と回転は中心差分
    dphi = np.zeros(3, complex)
    dA = np.zeros((3, 3), complex)
    for j in range(3):
        e = np.zeros(3)
        e[j] = h
        Ap, phip = A_phi(rvec + e)
        Am, phim = A_phi(rvec - e)
        dphi[j] = (phip - phim) / (2 * h)
        dA[:, j] = (Ap - Am) / (2 * h)
    B = np.array(
        [dA[2, 1] - dA[1, 2], dA[0, 2] - dA[2, 0], dA[1, 0] - dA[0, 1]]
    )
    E = -dphi + 1j * OMEGA * A0
    div_A = dA[0, 0] + dA[1, 1] + dA[2, 2]
    lorenz = abs(-1j * OMEGA * phi0 + div_A) / max(abs(OMEGA * phi0), 1e-30)
    return E, B, lorenz


def power_num(d, n_line, r=R_OBS):
    th = (np.arange(N_TH) + 0.5) * np.pi / N_TH
    ph = np.arange(N_PH) * 2.0 * np.pi / N_PH
    dth = np.pi / N_TH
    dph = 2.0 * np.pi / N_PH
    acc = 0.0
    for t in th:
        st, ct = np.sin(t), np.cos(t)
        for p in ph:
            x = r * np.array([st * np.cos(p), st * np.sin(p), ct])
            E, B, _ = fields_from_line(x, d, n_line)
            S = 0.5 * np.real(np.cross(E, np.conjugate(B))) / MU0
            acc += np.dot(S, x / r) * (r ** 2) * st * dth * dph
    return acc


def slope(xs, ys):
    lx, ly = np.log(xs), np.log(ys)
    xm, ym = lx.mean(), ly.mean()
    return np.sum((lx - xm) * (ly - ym)) / np.sum((lx - xm) ** 2)


def main():
    print("python", sys.version.split()[0], "numpy", np.__version__)
    print("合否の基準はスクリプト冒頭。実行前に固定済み。")
    lor = fields_from_line(np.array([0.3, 0.0, 0.4]), 0.4 * LAM, N_LINE)[2]
    judge("L ローレンツ条件", lor < 1e-3, f"相対残差 {lor:.3e}")
    deltas = []
    pnums = []
    for ratio in RATIOS:
        d = ratio * LAM
        P = power_num(d, N_LINE)
        Pd = p_dipole(d)
        delta = abs(P - Pd) / Pd
        deltas.append(delta)
        pnums.append(P)
        print(f"d/λ={ratio:.2f}  P_num={P:.6e}  P_dip={Pd:.6e}  δ={delta:.4e}")
    deltas = np.array(deltas)
    sl = slope(RATIOS, deltas)
    judge("P2 ずれの次数", abs(sl - 2.0) <= 0.35, f"傾き {sl:.3f}")
    judge("P3 小さい源と大きい源", deltas[0] < 0.020 and deltas[-1] > 0.050,
          f"δ(0.05)={deltas[0]:.4e}, δ(0.40)={deltas[-1]:.4e}")
    rels = []
    for ratio, P in zip(RATIOS, pnums):
        P2 = power_num(ratio * LAM, 2 * N_LINE)
        rels.append(abs(P2 - P) / max(abs(P), 1e-30))
        print(f"P4 d/λ={ratio:.2f}  分割2倍の相対変化 {rels[-1]:.3e}")
    judge("P4 分割の安定", max(rels) < 0.01, f"最大相対変化 {max(rels):.3e}")
    dF = 1.0 * LAM
    PF = power_num(dF, N_LINE)
    PdF = p_dipole(dF)
    dltF = abs(PF - PdF) / PdF
    judge("F 失敗条件 d/λ=1", dltF > 0.20, f"δ={dltF:.4e}")
    print("deltas", " ".join(f"{x:.6e}" for x in deltas), "slope", f"{sl:.4f}")
    if not all(OK):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
