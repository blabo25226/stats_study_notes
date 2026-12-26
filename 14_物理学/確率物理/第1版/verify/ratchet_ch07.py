"""第7章の計算の共通部分（乱数を使わない解法）。無次元（gamma=1 と置く所は各関数の説明を参照）。"""
import numpy as np
from scipy.integrate import quad

# ---------- 傾いた周期ポテンシャル（長さの周期 2π） ----------


def flux_formula(U, F, D, L=2 * np.pi, n=4000):
    """定理の定常流の公式を求積で計算する。gamma=1、k_BT=D。戻り値は (J, x, p)。"""
    x = np.arange(n) * L / n
    h = L / n
    xx = np.arange(2 * n + 1) * h
    V = U(xx) - F * xx
    V0 = V.min()
    g = np.exp((V - V0) / D)
    cum = np.concatenate([[0.0], np.cumsum((g[1:] + g[:-1]) * h / 2)])
    inner = cum[n:2 * n] - cum[:n]          # ∫_x^{x+L} e^{βV}
    w = np.exp(-(V[:n] - V0) / D) * inner
    Z = w.sum() * h
    J = D * (-np.expm1(-F * L / D)) / Z
    return J, x, w / Z


def deff_corrector(U, dU, F, D, K=48):
    """有効拡散係数。補正関数 chi（L chi = b - v、周期）をフーリエ級数で解く。戻り値 (v, D_eff)。"""
    n = np.arange(-K, K + 1)
    M = 8 * K
    x = 2 * np.pi * np.arange(M) / M
    b = F - dU(x)
    bh = np.fft.fft(b) / M
    conv = bh[(n[:, None] - n[None, :]) % M]
    # 前進作用素 L* p = -(b p)' + D p''
    Ls = -(1j * n)[:, None] * conv - D * np.diag(n.astype(float) ** 2)
    A = Ls.copy()
    A[K] = 0
    A[K, K] = 2 * np.pi
    rhs = np.zeros(len(n), complex)
    rhs[K] = 1
    ph = np.linalg.solve(A, rhs)
    E = np.exp(1j * np.outer(x, n))
    p = (E @ ph).real
    v = np.sum(b * p) * 2 * np.pi / M
    # 後退作用素 L = b d/dx + D d2/dx2
    Lb = conv * (1j * n)[None, :] - D * np.diag(n.astype(float) ** 2)
    rh = bh[n % M].copy()
    rh[K] -= v
    Lb[K] = 0
    Lb[K, K] = 1                              # chi の平均を0にする
    rh[K] = 0
    ch = np.linalg.solve(Lb, rh)
    dchi = (E @ (1j * n * ch)).real
    Deff = D * np.sum((1 - dchi) ** 2 * p) * 2 * np.pi / M
    return v, Deff


def deff_hitting(U, F, D):
    """別の方法。1周期先への初到達時刻 tau の平均と分散から D_eff = L^2 Var(tau)/(2 E tau^3)。
    E tau = ∫_0^L I+(y) dy / D, Var tau = 2 ∫_0^L e^{βV(y)} ∫_{-∞}^y e^{-βV(z)} I+(z)^2 dz dy / D^2
    （I+(y) = e^{βV(y)} ∫_{-∞}^y e^{-βV}）。"""
    L = 2 * np.pi
    n = 3000
    h = L / n
    m = int(np.ceil(45 * D / (F * L))) + 2          # 左へ打ち切る周期の数
    z = np.arange(-m * n, n + 1) * h
    V = U(z) - F * z
    e_m = np.exp(-V / D)
    cum = np.concatenate([[0.0], np.cumsum((e_m[1:] + e_m[:-1]) * h / 2)])
    I = np.exp(V / D) * cum
    # 周期性を使い、打ち切りの影響が小さい最後の1周期を使う
    ET = np.trapz(I[-n - 1:], z[-n - 1:]) / D
    g = e_m * I ** 2
    cg = np.concatenate([[0.0], np.cumsum((g[1:] + g[:-1]) * h / 2)])
    J2 = np.exp(V / D) * cg
    VT = 2 * np.trapz(J2[-n - 1:], z[-n - 1:]) / D ** 2
    return L / ET, L ** 2 * VT / (2 * ET ** 3)


# ---------- 点滅型の極限 ----------


def _Phi(z):
    from math import erf, sqrt
    return 0.5 * (1 + erf(z / sqrt(2)))


def flash_probs(alpha, s, shift=0.0, kmax=60):
    """点いた谷 kL へ戻る確率（L=1）。消えている間の変位は shift + s Z。
    谷 k の引き込み域は (k-(1-alpha), k+alpha)。戻り値 (k, P)。"""
    k = np.arange(-kmax, kmax + 1)
    P = np.array([_Phi((j + alpha - shift) / s) - _Phi((j - 1 + alpha - shift) / s) for j in k])
    return k, P


def flash_mean_step(alpha, s, shift=0.0, kmax=60):
    k, P = flash_probs(alpha, s, shift, kmax)
    return float(np.sum(k * P))


def saw(x, alpha, U0):
    """のこぎり形（L=1）。0 で最低、alpha で最高 U0。"""
    y = np.mod(x, 1.0)
    return np.where(y < alpha, U0 * y / alpha, U0 * (1 - y) / (1 - alpha))


def saw(x, alpha, U0):
    """のこぎり形（L=1）。0 で最低、alpha で最高 U0。"""
    y = np.mod(x, 1.0)
    return np.where(y < alpha, U0 * y / alpha, U0 * (1 - y) / (1 - alpha))


def flash_input(alpha, s, U0, shift=0.0, kT=1.0):
    """1周期の入力仕事 E[U(点ける位置)] - k_BT（L=1、点ける直前の位置は shift + sZ）。"""
    f = lambda z: float(saw(shift + s * z, alpha, U0)) * np.exp(-z * z / 2) / np.sqrt(2 * np.pi)
    kinks = sorted({(j + a - shift) / s for j in range(-12, 13) for a in (0.0, alpha)
                    if abs((j + a - shift) / s) < 9})
    pts = [-9] + kinks + [9]
    return sum(quad(f, a, b)[0] for a, b in zip(pts[:-1], pts[1:])) - kT


def _spread(alpha, U0, load=0.0, m=40):
    """点いている谷で釣り合った位置の広がりの求積点（L=1、k_BT=1）。負荷 load=fL/k_BT があると、点いている間の
    傾きは上りが U0/alpha+load、下りが U0/(1-alpha)-load になり、正の側の長さ r と負の側の長さ l はその逆数。
    load < U0/(1-alpha) で使う。"""
    r, l = 1 / (U0 / alpha + load), 1 / (U0 / (1 - alpha) - load)
    z, w = np.polynomial.laguerre.laggauss(m)
    keep = w > 1e-13
    z, w = z[keep], w[keep]
    return np.concatenate([r * z, -l * z]), np.concatenate([r * w, l * w]) / (r + l)


def m_once(alpha, s, U0, load=0.0):
    """出発位置の広がりだけを入れた平均の歩み。消している間のずれは -load s^2/2。"""
    x, w = _spread(alpha, U0, load)
    shift = -load * s * s / 2
    return float(sum(wi * flash_mean_step(alpha, s, shift + xi, 12) for xi, wi in zip(x, w)))


def m_twice(alpha, s, U0, load=0.0):
    """出発位置の広がりと、山の頂上での行き先の揺れ（同じ分布の独立な写し）を入れた平均の歩み。"""
    x, w = _spread(alpha, U0, load, 24)
    shift = -load * s * s / 2
    return float(sum(wi * wj * flash_mean_step(alpha, s, shift + xi + xj, 6)
                     for xi, wi in zip(x, w) for xj, wj in zip(x, w)))


def flash_input(alpha, s, U0, load=0.0):
    """1周期の入力仕事 E[U(点ける位置)] - E[U(消す位置)]（L=1、k_BT=1）。消す位置 X0 は点いている谷の
    釣り合いの分布、点ける位置は X0 - load s^2/2 + sZ。"""
    x, w = _spread(alpha, U0, load, 24)
    shift = -load * s * s / 2

    def on(x0):
        f = lambda z: float(saw(x0 + shift + s * z, alpha, U0)) * np.exp(-z * z / 2) / np.sqrt(2 * np.pi)
        kinks = sorted({(j + a - shift - x0) / s for j in range(-12, 13) for a in (0.0, alpha)
                        if abs((j + a - shift - x0) / s) < 9})
        pts = [-9] + kinks + [9]
        return sum(quad(f, a, b)[0] for a, b in zip(pts[:-1], pts[1:]))

    return float(sum(wi * (on(xi) - float(saw(xi, alpha, U0))) for xi, wi in zip(x, w)))


# ---------- 2状態（点いている・消えている） ----------


def two_state(U0, D, kon, koff, f=0.0, K=40):
    """x は周期 2π、gamma=1、k_BT=D。U = U0 (sin x + 0.25 sin 2x)。state1 が点いた状態。
    戻り値 v（平均の速度）, Pin（ポテンシャルの切り替えがする平均の仕事率）, p の最小値。"""
    n = np.arange(-K, K + 1)
    N = len(n)
    M = 8 * K
    x = 2 * np.pi * np.arange(M) / M
    U = U0 * (np.sin(x) + 0.25 * np.sin(2 * x))
    dU = U0 * (np.cos(x) + 0.5 * np.cos(2 * x))

    def gen(b):
        bh = np.fft.fft(b) / M
        return -(1j * n)[:, None] * bh[(n[:, None] - n[None, :]) % M] - D * np.diag(n.astype(float) ** 2)

    I = np.eye(N)
    b0 = -f * np.ones(M)
    b1 = -f - dU
    A = np.block([[gen(b0) - kon * I, koff * I], [kon * I, gen(b1) - koff * I]]).astype(complex)
    rhs = np.zeros(2 * N, complex)
    A[K] = 0
    A[K, K] = 2 * np.pi
    A[K, N + K] = 2 * np.pi
    rhs[K] = 1
    ph = np.linalg.solve(A, rhs)
    E = np.exp(1j * np.outer(x, n))
    p0 = (E @ ph[:N]).real
    p1 = (E @ ph[N:]).real
    dx = 2 * np.pi / M
    v = np.sum(b0 * p0 + b1 * p1) * dx
    Pin = np.sum(U * (kon * p0 - koff * p1)) * dx
    return v, Pin, min(p0.min(), p1.min())


# ---------- 時間で周期的に変わる力 ----------


def periodic_force(U0, D, A1, A2, phi, omega, K=20, M=24):
    """x の周期 2π、U = U0 cos x、力 A1 cos(wt) + A2 cos(2wt+phi)。時空のフーリエ級数で周期解を解き、
    1周期平均の速度を返す。"""
    n = np.arange(-K, K + 1)
    N = len(n)
    T = 2 * M + 1
    B = np.zeros((T * N, T * N), complex)
    # b(x,t) = U0 sin x + F(t)
    def Ls_static():
        S = np.zeros((N, N), complex)
        for i, ni in enumerate(n):
            S[i, i] = -D * ni ** 2
            if i - 1 >= 0:
                S[i, i - 1] += -1j * ni * U0 / (2j)
            if i + 1 < N:
                S[i, i + 1] += -1j * ni * (-U0 / (2j))
        return S

    S = Ls_static()
    Fh = {1: A1 / 2, -1: A1 / 2, 2: A2 / 2 * np.exp(1j * phi), -2: A2 / 2 * np.exp(-1j * phi)}
    D1 = np.diag(-1j * n)
    for m in range(-M, M + 1):
        r = (m + M) * N
        B[r:r + N, r:r + N] += S - 1j * m * omega * np.eye(N)
        for k, c in Fh.items():
            if -M <= m - k <= M:
                q = (m - k + M) * N
                B[r:r + N, q:q + N] += c * D1
    rhs = np.zeros(T * N, complex)
    row = M * N + K
    B[row] = 0
    B[row, row] = 2 * np.pi
    rhs[row] = 1
    c = np.linalg.solve(B, rhs).reshape(T, N)
    # <-U'> = U0 <sin x>、時間平均は m=0 の成分。<e^{ix}> = 2π c_{-1}
    mean_sin = (2 * np.pi * (c[M, K - 1] - c[M, K + 1]) / (2j)).real
    return U0 * mean_sin


# ---------- 2つの温度 ----------


def two_temp(a, kappa, T1, T2, f=0.0, K=20, H=24):
    """x（歯車）は温度 T1、y（羽根）は温度 T2、gamma=1、ばね kappa。U = a (sin x + 0.25 sin 2x)。
    u=x-y をエルミート関数で展開。戻り値 (v, Q1, Q2, 最後の係数の大きさ)。"""
    n = np.arange(-K, K + 1)
    N = len(n)
    s = np.sqrt((T1 + T2) / (2 * kappa))
    W = np.zeros(N * 2 + 1, complex)  # U'+f の係数（-2K..2K）
    mid = N
    W[mid] = f
    W[mid + 1] = W[mid - 1] = a / 2
    W[mid + 2] = W[mid - 2] = a / 4
    C = np.array([[W[mid + ni - nj] if abs(ni - nj) <= 2 else 0 for nj in n] for ni in n])
    d = np.diag(1j * n)
    I = np.eye(N)
    A = np.zeros((H * N, H * N), complex)
    for k in range(H):
        r = slice(k * N, (k + 1) * N)
        A[r, r] = T1 * d @ d + d @ C - 2 * kappa * k * I
        if k >= 1:
            A[r, slice((k - 1) * N, k * N)] = kappa * s * d - C / s - (2 * T1 / s) * d
        if k + 1 < H:
            A[r, slice((k + 1) * N, (k + 2) * N)] = kappa * s * (k + 1) * d
    rhs = np.zeros(H * N, complex)
    A[K] = 0
    A[K, K] = 2 * np.pi
    rhs[K] = 1
    c = np.linalg.solve(A, rhs).reshape(H, N)
    M = 8 * K
    x = 2 * np.pi * np.arange(M) / M
    E = np.exp(1j * np.outer(x, n))
    dx = 2 * np.pi / M
    dU = a * (np.cos(x) + 0.5 * np.cos(2 * x))
    c0 = (E @ c[0]).real
    c1 = (E @ c[1]).real
    c2 = (E @ c[2]).real
    v = -np.sum((dU + f) * c0) * dx - kappa * s * np.sum(c1) * dx
    Eu2 = s ** 2 * np.sum(c0 + 2 * c2) * dx
    Q2 = kappa * T2 - kappa ** 2 * Eu2
    d2U = -a * (np.sin(x) + np.sin(2 * x))
    Eg2 = np.sum(((dU + f) ** 2) * c0) * dx + 2 * kappa * s * np.sum((dU + f) * c1) * dx + kappa ** 2 * Eu2
    Q1 = T1 * (np.sum(d2U * c0) * dx + kappa) - Eg2
    return v, Q1, Q2, float(np.abs(c[-1]).max())


# ---------- 中心の違う3つのポテンシャルを順に切り替える ----------


def three_phase(U0, D, kp, km=0.0, K=24):
    """V_j = U0 cos(x - 2 pi j/3) を率 kp で j -> j+1、率 km で j -> j-1 と切り替える。定常の平均の速度を返す。"""
    n = np.arange(-K, K + 1)
    N = len(n)
    M = 8 * K
    x = 2 * np.pi * np.arange(M) / M
    I = np.eye(N)
    A = np.zeros((3 * N, 3 * N), complex)
    bs = [U0 * np.sin(x - 2 * np.pi * j / 3) for j in range(3)]
    for j in range(3):
        bh = np.fft.fft(bs[j]) / M
        G = -(1j * n)[:, None] * bh[(n[:, None] - n[None, :]) % M] - D * np.diag(n.astype(float) ** 2)
        A[j * N:(j + 1) * N, j * N:(j + 1) * N] = G - (kp + km) * I
        for src, k in (((j - 1) % 3, kp), ((j + 1) % 3, km)):
            A[j * N:(j + 1) * N, src * N:(src + 1) * N] += k * I
    rhs = np.zeros(3 * N, complex)
    A[K] = 0
    for j in range(3):
        A[K, j * N + K] = 2 * np.pi
    rhs[K] = 1
    ph = np.linalg.solve(A, rhs)
    E = np.exp(1j * np.outer(x, n))
    return float(sum(np.sum(bs[j] * (E @ ph[j * N:(j + 1) * N]).real) for j in range(3)) * 2 * np.pi / M)
