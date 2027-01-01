"""第4章4.9節の乱数実験。3状態の輪の道から、輪の流れ、親和力、エントロピー生成率を推定する。

実行の前に固定した条件（結果を見て変えない）
- モデル: 状態0,1,2の輪。右回り(x -> x+1 mod 3)の率 a、左回りの率 b (1/s)。
    回る系     a=2.5, b=0.5
    平衡の系   a=1.5, b=1.5
- 初期状態は一様（定常分布）。記録の長さ T = 10, 40, 160, 640 s。条件ごとに M=4000 本。
- シードは 40001, 40002, 40003 の3個（独立な流れを SeedSequence で T と系ごとに分ける）。
- 出ていく率の合計はどの状態でも a+b なので、直接法は「跳びの回数はポアソン、向きは独立」になる。
- 推定量（辺 e = 0-1, 1-2, 2-0 の右回りの跳びの数 n+_e、左回りの跳びの数 n-_e、c=0.5）
    輪の流れ   J^ = sum_e (n+_e - n-_e) / (3T)                         理論 (a-b)/3
    親和力     A^ = sum_e log((n+_e + c)/(n-_e + c))                    理論 3 log(a/b)
    生成率/kB  S^ = sum_e ((n+_e - n-_e)/T) log((n+_e + c)/(n-_e + c))  理論 (a-b) log(a/b)
- 予想と合格の基準（標準誤差 SE は M 本の標本から）
    (1) すべての T, シード, 系で |J^の平均 - 理論| <= 3 SE。
    (2) T=10 では S^ の平均が理論より 3 SE を超えて大きい（短い記録では上に偏るという予想）。両方の系。
    (3) T=640 では |S^の平均 - 理論| <= 0.02 (1/s)。両方の系。
    (4) 偏り（平均 - 理論）は T=10, 40, 160 の順に小さくなる。両方の系、シードごと。
- 失敗の条件: (1)〜(4) のどれか1つでも満たさない。
- 合否を付けずに出すもの: 親和力の平均、ある辺の n- が 0 である記録の割合。
"""
import sys
import numpy as np

M, C = 4000, 0.5
TS = (10, 40, 160, 640)
MODELS = {"cycle": (2.5, 0.5), "equilibrium": (1.5, 1.5)}


def run(a, b, T, rng):
    x = rng.integers(0, 3, M)
    K = rng.poisson((a + b) * T, M)
    npl = np.zeros((M, 3))
    nmi = np.zeros((M, 3))
    rows = np.arange(M)
    for k in range(K.max()):
        live = k < K
        fw = rng.random(M) < a / (a + b)
        e = np.where(fw, x, (x - 1) % 3)
        npl[rows, e] += live & fw
        nmi[rows, e] += live & ~fw
        x = np.where(live, (x + np.where(fw, 1, -1)) % 3, x)
    return npl, nmi


fail = []
for seed in (40001, 40002, 40003):
    streams = iter(np.random.SeedSequence(seed).spawn(len(TS) * len(MODELS)))
    for name, (a, b) in MODELS.items():
        J, A, S = (a - b) / 3, 3 * np.log(a / b), (a - b) * np.log(a / b)
        bias = []
        for T in TS:
            npl, nmi = run(a, b, T, np.random.default_rng(next(streams)))
            lr = np.log((npl + C) / (nmi + C))
            est = {"J": (npl - nmi).sum(1) / (3 * T), "A": lr.sum(1), "S": ((npl - nmi) * lr).sum(1) / T}
            m = {k: v.mean() for k, v in est.items()}
            se = {k: v.std(ddof=1) / np.sqrt(M) for k, v in est.items()}
            zero = (nmi == 0).any(1).mean()
            bias.append(m["S"] - S)
            print(f"{seed} {name:11s} T={T:4d} J={m['J']:+.5f}({se['J']:.5f}) th={J:.5f} "
                  f"A={m['A']:+.4f}({se['A']:.4f}) th={A:.4f} S={m['S']:.4f}({se['S']:.4f}) th={S:.4f} zero={zero:.4f}")
            if abs(m["J"] - J) > 3 * se["J"]:
                fail.append((seed, name, T, "J"))
            if T == 10 and not m["S"] - S > 3 * se["S"]:
                fail.append((seed, name, T, "bias>0"))
            if T == 640 and abs(m["S"] - S) > 0.02:
                fail.append((seed, name, T, "S640"))
        if not bias[0] > bias[1] > bias[2]:
            fail.append((seed, name, "monotone"))
print("PASS" if not fail else f"FAIL {fail}")
sys.exit(1 if fail else 0)
