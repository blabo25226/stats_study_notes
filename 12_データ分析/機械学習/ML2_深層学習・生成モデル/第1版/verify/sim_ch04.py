"""第4章の数値実験：(A) 最小ノルム補間の超過リスクと二重降下、(B) 分離できるデータでの勾配降下の向き。

このファイルの合否の基準と失敗の条件は、最初の実行の前に書いた。結果を見た後で変えない。
（後から足した報告項目があれば、末尾の「後から足した項目」に書く。合否には使わない。）

======================================================================
実験 A：等方な正規の説明変数での最小二乗・最小ノルム補間の超過リスク
======================================================================
設定
  - n=40 を固定。説明変数 x_i ~ N_p(0, I_p)（独立）、雑音 eps_i ~ N(0, s^2)、s^2=1、
    真の母数 theta*=(2/sqrt(p))(1,...,1)（|theta*|^2=4）。y=X theta*+eps。
  - 推定量は theta_hat=X^+ y（p<n なら最小二乗、p>n なら最小ノルム補間、p=n なら X^{-1}y）。
  - 記録する量：超過リスク |theta_hat-theta*|^2（新しい1点 x_0 ~ N(0,I) についての平均は式で済ませてある。
    試験誤差は s^2 を足したもの）。
  - 乱数：SeedSequence(20270104).spawn(3) の独立な3個。各シード・各 p で 2000 回（計 6000 回）。
  - 判定に使う p：5, 10, 20, 30, 50, 60, 80, 120, 200。
    表示だけの p（n の近く。分散が大きいか無限大なので、平均の判定から除く）：36, 38, 39, 40, 41, 42, 44。
理論値（ML1 定理14.6。厳密なので系統誤差の許容幅 B=0）
  p<=n-2: s^2 p/(n-p-1)。p>=n+2: |theta*|^2 (1-n/p)+s^2 n/(p-n-1)。p=n-1,n,n+1: 無限大。
合格の基準（すべて満たせば合格）
  A1. 判定に使う p のすべてで、6000 回の平均と理論値の差が 4 SE 以下。
  A2. 判定に使う p のすべて、3個のシードのそれぞれで、2000 回の平均と理論値の差が 4 SE 以下。
  A3. p=40 での 6000 回の中央値が 10.5（p=30 と p=50 の理論値の大きいほうの 2 倍）より大きく、
      p=36 と p=44 での中央値より大きい（山が n の所にある）。
失敗の条件：A1〜A3 のどれかが外れたら失敗とし、非0で終わる。基準は変えない。

======================================================================
実験 B：分離できるデータでのロジスティック損失の勾配降下
======================================================================
設定
  - z_i=y_i x_i として z_1=(2,0)、z_2=(0,1)、z_3=(2,2)。目的関数 J(w)=sum_i log(1+exp(-z_i・w))（和）。
  - 手で求めた値：|w|^2 を z_i・w>=1 の下で最小にする点は w_hat=(1/2,1)。向きは (1,2)/sqrt(5)、|w_hat|=sqrt(5)/2。
  - 勾配降下 w_{t+1}=w_t-eta grad J(w_t)、eta=0.5（Z^T Z の最大固有値は約 10.77、2/((1/4)*10.77)=0.74 より小さい）。
  - 初期値：SeedSequence(20270105).spawn(4) の独立な4個で、それぞれ w_0 ~ N(0, I_2) を1つ。T=10^6 歩。
  - 記録：t=10^2,10^3,10^4,10^5,10^6 での e_t=| w_t/|w_t| - w_hat/|w_hat| |、|w_t|、J(w_t)。
  - 乱数は初期値だけ。初期値を決めれば結果は決まるので、モンテカルロの誤差はなく、4個の初期値の範囲を報告する。
理論（スードリーほかの定理。引用）：w_t=w_hat log t+rho_t、ほとんどすべてのデータで rho_t は有界、e_t=O(1/log t)。
合格の基準（4個の初期値のすべてで満たせば合格）
  B1. e(10^6) <= 0.08。
  B2. e(10^6) < e(10^4)。
  B3. {e(10^6) log(10^6)}/{e(10^5) log(10^5)} が 0.8 以上 1.25 以下（1/log t の速さ）。
  B4. 傾き (|w_{10^6}|-|w_{10^3}|)/(log 10^6-log 10^3) と sqrt(5)/2 の差が 0.1 以下。
  B5. 負の対照（同じ初期値）：J(w)+(lam/2)|w|^2、lam=0.1 の勾配降下（eta=0.5、20000 歩）で、
      最後の点の勾配のノルムが 1e-8 以下、|w_20000-w_10000|<=1e-8、
      4個の初期値の行き先の差の最大が 1e-6 以下、行き先のノルムが 10 以下。
  B6. 罰則なしでは |w_{10^6}| > |w_{10^3}|+5（止まらずに伸びる）。
失敗の条件：B1〜B6 のどれかが外れたら失敗とし、非0で終わる。基準は変えない。

報告だけ（合否に使わない）：各 p の中央値、表示だけの p の平均、J(w_t) t の値、|w_t|-|w_hat| log t。
実行時間の目安：全体で1分ほど（numpy だけ）。
"""
import sys
import time

import numpy as np

N = 40
S2 = 1.0
R2 = 4.0
P_TEST = [5, 10, 20, 30, 50, 60, 80, 120, 200]
P_SHOW = [36, 38, 39, 40, 41, 42, 44]
REPS = 2000
CHUNK = 500


def theory(p: int) -> float:
    if p <= N - 2:
        return S2 * p / (N - p - 1)
    if p >= N + 2:
        return R2 * (1 - N / p) + S2 * N / (p - N - 1)
    return float("inf")


def excess(rng: np.random.Generator, p: int, reps: int) -> np.ndarray:
    out = []
    th = np.full(p, np.sqrt(R2 / p))
    for _ in range(reps // CHUNK):
        X = rng.standard_normal((CHUNK, N, p))
        eps = np.sqrt(S2) * rng.standard_normal((CHUNK, N))
        y = X @ th + eps
        Xt = np.swapaxes(X, 1, 2)
        if p < N:
            hat = np.linalg.solve(Xt @ X, (Xt @ y[:, :, None]))[:, :, 0]
        elif p > N:
            hat = (Xt @ np.linalg.solve(X @ Xt, y[:, :, None]))[:, :, 0]
        else:
            hat = np.linalg.solve(X, y[:, :, None])[:, :, 0]
        out.append(((hat - th) ** 2).sum(axis=1))
    return np.concatenate(out)


def run_a() -> bool:
    print("=== 実験 A ===")
    seeds = np.random.SeedSequence(20270104).spawn(3)
    rngs = [np.random.default_rng(s) for s in seeds]
    ok = True
    med = {}
    for p in sorted(P_TEST + P_SHOW):
        vals = [excess(r, p, REPS) for r in rngs]
        allv = np.concatenate(vals)
        m, se = allv.mean(), allv.std(ddof=1) / np.sqrt(allv.size)
        med[p] = float(np.median(allv))
        th = theory(p)
        per = [(v.mean(), v.std(ddof=1) / np.sqrt(v.size)) for v in vals]
        line = f"p={p:4d} 理論 {th:8.4f} 平均 {m:10.4f} (SE {se:8.4f}) 中央値 {med[p]:8.3f} | " + \
            " ".join(f"{a:9.4f}({b:.4f})" for a, b in per)
        if p in P_TEST:
            a1 = abs(m - th) <= 4 * se
            a2 = all(abs(a - th) <= 4 * b for a, b in per)
            ok &= a1 and a2
            line += f" | A1 {'合' if a1 else '否'} z={(m - th) / se:+.2f} A2 {'合' if a2 else '否'}"
        print(line)
    a3 = med[40] > 10.5 and med[40] > med[36] and med[40] > med[44]
    print(f"A3: 中央値 p=36 {med[36]:.3f}, p=40 {med[40]:.3f}, p=44 {med[44]:.3f} -> {'合' if a3 else '否'}")
    return ok and a3


def run_b() -> bool:
    print("=== 実験 B ===")
    Z = np.array([[2.0, 0.0], [0.0, 1.0], [2.0, 2.0]])
    w_hat = np.array([0.5, 1.0])
    u_hat = w_hat / np.linalg.norm(w_hat)
    eta = 0.5
    seeds = np.random.SeedSequence(20270105).spawn(4)
    W0 = np.stack([np.random.default_rng(s).standard_normal(2) for s in seeds])
    print("初期値:", np.round(W0, 4).tolist())
    marks = [10**2, 10**3, 10**4, 10**5, 10**6]
    rec = {}
    W = W0.copy()
    for t in range(1, marks[-1] + 1):
        M = W @ Z.T
        W = W + eta * ((1.0 / (1.0 + np.exp(M))) @ Z)
        if t in marks:
            nrm = np.linalg.norm(W, axis=1)
            e = np.linalg.norm(W / nrm[:, None] - u_hat, axis=1)
            J = np.log1p(np.exp(-(W @ Z.T))).sum(axis=1)
            rec[t] = (e, nrm, J)
            print(f"t=1e{int(np.log10(t))}: e={np.round(e, 5).tolist()} |w|={np.round(nrm, 4).tolist()} "
                  f"J*t={np.round(J * t, 4).tolist()} |w|-|w_hat|log t={np.round(nrm - np.sqrt(5) / 2 * np.log(t), 4).tolist()}")
    e6, e5, e4 = rec[10**6][0], rec[10**5][0], rec[10**4][0]
    b1 = bool(np.all(e6 <= 0.08))
    b2 = bool(np.all(e6 < e4))
    ratio = e6 * np.log(1e6) / (e5 * np.log(1e5))
    b3 = bool(np.all((ratio >= 0.8) & (ratio <= 1.25)))
    slope = (rec[10**6][1] - rec[10**3][1]) / (np.log(1e6) - np.log(1e3))
    b4 = bool(np.all(np.abs(slope - np.sqrt(5) / 2) <= 0.1))
    b6 = bool(np.all(rec[10**6][1] > rec[10**3][1] + 5))
    print(f"B1 {b1} B2 {b2} B3 {b3} 比={np.round(ratio, 4).tolist()} B4 {b4} 傾き={np.round(slope, 4).tolist()} B6 {b6}")
    # 負の対照
    lam = 0.1
    V = W0.copy()
    half = None
    for t in range(1, 20001):
        g = -((1.0 / (1.0 + np.exp(V @ Z.T))) @ Z) + lam * V
        V = V - eta * g
        if t == 10000:
            half = V.copy()
    g = -((1.0 / (1.0 + np.exp(V @ Z.T))) @ Z) + lam * V
    gn = np.linalg.norm(g, axis=1).max()
    mv = np.linalg.norm(V - half, axis=1).max()
    sp = np.abs(V - V[0]).max()
    b5 = bool(gn <= 1e-8 and mv <= 1e-8 and sp <= 1e-6 and np.linalg.norm(V, axis=1).max() <= 10)
    print(f"B5 {b5}: 行き先 {np.round(V[0], 6).tolist()} ノルム {np.linalg.norm(V[0]):.6f} "
          f"向きの差 {np.linalg.norm(V[0] / np.linalg.norm(V[0]) - u_hat):.5f} 勾配 {gn:.2e} 動き {mv:.2e} 初期値間の差 {sp:.2e}")
    return b1 and b2 and b3 and b4 and b5 and b6


if __name__ == "__main__":
    t0 = time.time()
    print(f"numpy {np.__version__}")
    ok_a = run_a()
    print(f"A: {'合格' if ok_a else '失敗'}  ({time.time() - t0:.1f} s)")
    ok_b = run_b()
    print(f"B: {'合格' if ok_b else '失敗'}  ({time.time() - t0:.1f} s)")
    if not (ok_a and ok_b):
        sys.exit(1)
    print("すべて合格")
