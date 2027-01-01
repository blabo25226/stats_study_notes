"""第2章の数値実験：文字単位と BPE（併合回数を数通り）の上の次数1の表を、perplexity で比べる。

目的
  人工の文法から作った文字列（空白なし）で、
  (ア) トークンあたりの perplexity、(イ) 文字あたりの perplexity、
  (ウ) 標準の分割だけの確率と、全部の分割にわたる和の差、を測る。
モデル  直前の1トークンで次が決まる表。加算平滑化（alpha=0.1、第1章の定理）。
分割    併合の規則は訓練データだけから学ぶ（同数なら (左, 右) の辞書順で最初の組）。
データ  訓練 4000 文、評価 4000 文。乱数の種は 101, 202, 303（反復ごとに独立）。
併合回数 m = 0, 2, 5, 10, 20。
単位    文字あたりは「文字数+文の数（終端記号を1文字と数える）」で割る。
誤差    文を単位とする比の推定量の標準誤差（デルタ法）。m どうしの差は同じ評価文で対応をとる。

合否の基準（実行の前に固定。結果を見て変えない）
  C1（恒等式。破れたら非0で終了）: どの評価文でも 全部の分割の和の対数 >= 標準の分割の対数 - 1e-9。
      m=0 では両者の差の絶対値が 1e-9 以下。
  C2（予想。外れたら「外れた」と記録するだけで、終了コードは変えない）:
      3反復すべてで、PPL_tok(m=20) > PPL_tok(m=0) かつ PPL_char(m=20) < PPL_char(m=0)、
      どちらの差も 3 標準誤差より大きい。
  C3（実装の検査。破れたら非0で終了）: 長さ8以下の評価文で、前向きの漸化式の値と総当たりの値が
      相対誤差 1e-10 以内で一致する。
失敗条件  C1・C3 の不一致、または例外。
"""
import math
import pathlib
import platform
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
SEEDS = [101, 202, 303]
MS = [0, 2, 5, 10, 20]
ALPHA = 0.1
NTRAIN = NTEST = 4000

# 文法：語の1次のマルコフ連鎖。語は空白を入れずにつなぐ。
WORDS = ["ame", "kasa", "ga", "furu", "sora", "ni", "kumo", "wa"]
START = [0.35, 0.2, 0.0, 0.0, 0.25, 0.0, 0.2, 0.0]
NEXT = {  # 語 -> (次の語の確率, 終わる確率)
    "ame": ({"ga": 0.6, "wa": 0.2, "ni": 0.1}, 0.1),
    "kasa": ({"ga": 0.2, "wa": 0.4, "ni": 0.3}, 0.1),
    "sora": ({"ni": 0.5, "wa": 0.3, "ga": 0.1}, 0.1),
    "kumo": ({"ga": 0.5, "wa": 0.3, "ni": 0.1}, 0.1),
    "ga": ({"furu": 0.8, "sora": 0.1}, 0.1),
    "wa": ({"ame": 0.2, "sora": 0.3, "furu": 0.3}, 0.2),
    "ni": ({"kumo": 0.5, "ame": 0.2, "kasa": 0.2}, 0.1),
    "furu": ({"sora": 0.1, "kasa": 0.2}, 0.7),
}


def generate(rng, n):
    out = []
    for _ in range(n):
        w = WORDS[rng.choice(len(WORDS), p=START)]
        s = [w]
        while True:
            nxt, stop = NEXT[w]
            keys = list(nxt)
            p = np.array([nxt[k] for k in keys] + [stop])
            i = rng.choice(len(p), p=p / p.sum())
            if i == len(keys):
                break
            w = keys[i]
            s.append(w)
        out.append("".join(s))
    return out


def merge(seq, a, b):
    out, i = [], 0
    while i < len(seq):
        if i + 1 < len(seq) and seq[i] == a and seq[i + 1] == b:
            out.append(a + b)
            i += 2
        else:
            out.append(seq[i])
            i += 1
    return out


def learn(words, m):
    corpus = [[list(w), f] for w, f in Counter(words).items()]
    rules = []
    for _ in range(m):
        cnt = Counter()
        for seq, f in corpus:
            for pair in zip(seq, seq[1:]):
                cnt[pair] += f
        if not cnt:
            break
        best = min(cnt, key=lambda p: (-cnt[p], p))
        rules.append(best)
        for c in corpus:
            c[0] = merge(c[0], *best)
    return rules


def encode(w, rules):
    seq = list(w)
    for a, b in rules:
        seq = merge(seq, a, b)
    return seq


def fit(train_tok, vocab):
    idx = {u: i for i, u in enumerate(vocab)}
    n = len(vocab)
    N = np.zeros((n + 1, n + 1))  # 行：文頭(n)か直前のトークン、列：次のトークンか終端(n)
    for seq in train_tok:
        prev = n
        for u in seq:
            N[prev, idx[u]] += 1
            prev = idx[u]
        N[prev, n] += 1
    P = (N + ALPHA) / (N.sum(1, keepdims=True) + ALPHA * (n + 1))
    return idx, P


def log_std(seq, idx, P):
    n = len(idx)
    prev, lp = n, 0.0
    for u in seq:
        lp += math.log(P[prev, idx[u]])
        prev = idx[u]
    return lp + math.log(P[prev, n])


def log_all(w, idx, P, L):
    """前向きの漸化式。state[i] = {最後のトークン: 先頭 i 文字を作る確率の和}（各 i で尺度を調整）"""
    n = len(idx)
    C = len(w)
    alpha = [dict() for _ in range(C + 1)]
    alpha[0][n] = 1.0
    scale = [0.0] * (C + 1)
    for i in range(1, C + 1):
        terms = []
        for ell in range(1, min(L, i) + 1):
            v = idx.get(w[i - ell:i])
            if v is None:
                continue
            j = i - ell
            s = sum(a * P[u, v] for u, a in alpha[j].items())
            if s > 0:
                terms.append((v, s, scale[j]))
        top = max(t[2] for t in terms)
        tot = 0.0
        for v, s, sc in terms:
            val = s * math.exp(sc - top)
            alpha[i][v] = alpha[i].get(v, 0.0) + val
            tot += val
        for v in alpha[i]:
            alpha[i][v] /= tot
        scale[i] = top + math.log(tot)
    return scale[C] + math.log(sum(a * P[u, n] for u, a in alpha[C].items()))


def brute(w, idx, P):
    total = 0.0
    stack = [(0, [])]
    while stack:
        i, seq = stack.pop()
        if i == len(w):
            total += math.exp(log_std(seq, idx, P))
            continue
        for j in range(i + 1, len(w) + 1):
            if w[i:j] in idx:
                stack.append((j, seq + [w[i:j]]))
    return total


def ratio_se(x, y):
    """sum x / sum y と、その標準誤差（文が独立）。"""
    r = x.sum() / y.sum()
    z = x - r * y
    return r, z.std(ddof=1) / (math.sqrt(len(x)) * y.mean())


def run(seed):
    rng_tr, rng_te = (np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2))
    train, test = generate(rng_tr, NTRAIN), generate(rng_te, NTEST)
    alphabet = sorted(set("".join(WORDS)))
    rules_all = learn(train, max(MS))
    chars = np.array([len(w) + 1 for w in test], float)
    res, viol, brute_err = {}, 0, 0.0
    for m in MS:
        rules = rules_all[:m]
        vocab = sorted(set(alphabet) | {a + b for a, b in rules})
        L = max(map(len, vocab))
        idx, P = fit([encode(w, rules) for w in train], vocab)
        enc = [encode(w, rules) for w in test]
        assert all("".join(s) == w for s, w in zip(enc, test))
        ls = np.array([log_std(s, idx, P) for s in enc])
        la = np.array([log_all(w, idx, P, L) for w in test])
        viol += int(np.sum(la < ls - 1e-9))
        if m == 0:
            viol += int(np.sum(np.abs(la - ls) > 1e-9))
        for w, v in zip(test, la):
            if len(w) <= 8:
                brute_err = max(brute_err, abs(brute(w, idx, P) / math.exp(v) - 1))
        res[m] = dict(ntok=np.array([len(s) + 1 for s in enc], float), ls=ls, la=la, K=len(vocab) + 1)
    return seed, rules_all, chars, res, viol, brute_err


def main():
    lines = [f"python {platform.python_version()}, numpy {np.__version__}",
             f"seeds {SEEDS}, train {NTRAIN}, test {NTEST}, alpha {ALPHA}, merges {MS}"]
    with ProcessPoolExecutor(3) as ex:
        results = list(ex.map(run, SEEDS))
    ok_c1c3, c2 = True, True
    fig = {}
    for seed, rules, chars, res, viol, brute_err in results:
        lines.append(f"[seed {seed}] rules: " + " ".join(f"{a}+{b}" for a, b in rules))
        lines.append("  m  K  tok/char  PPL_tok (SE)    PPL_char_std (SE)   PPL_char_all (SE)   gap[nat/char] (SE)")
        base = {}
        for m in MS:
            r = res[m]
            lt, se_t = ratio_se(-r["ls"], r["ntok"])
            lc, se_c = ratio_se(-r["ls"], chars)
            la, se_a = ratio_se(-r["la"], chars)
            gap, se_g = ratio_se(r["la"] - r["ls"], chars)
            lines.append(f" {m:2d} {r['K']:2d}  {r['ntok'].sum()/chars.sum():.4f}  "
                         f"{math.exp(lt):.4f} ({math.exp(lt)*se_t:.4f})  {math.exp(lc):.4f} ({math.exp(lc)*se_c:.4f})  "
                         f"{math.exp(la):.4f} ({math.exp(la)*se_a:.4f})  {gap:.2e} ({se_g:.1e})")
            fig.setdefault(m, []).append((math.exp(lt), math.exp(lc), math.exp(la)))
            base[m] = (lt, -r["ls"], r["ntok"], lc)
        # 差（m=20 - m=0）。対応のある差の標準誤差はデルタ法
        def infl(m, den):
            x = -res[m]["ls"]
            y = res[m]["ntok"] if den == "tok" else chars
            q = x.sum() / y.sum()
            return q, (x - q * y) / y.mean()
        for den in ("tok", "char"):
            q1, i1 = infl(20, den)
            q0, i0 = infl(0, den)
            d = q1 - q0
            se = (i1 - i0).std(ddof=1) / math.sqrt(NTEST)
            lines.append(f"  diff mean NLL per {den} (m=20 - m=0) = {d:.5f}, SE {se:.5f}, ratio {d/se:.1f}")
            c2 &= (d > 3 * se) if den == "tok" else (d < -3 * se)
        lines.append(f"  C1 violations {viol}, C3 max relative error {brute_err:.2e}")
        ok_c1c3 &= viol == 0 and brute_err <= 1e-10
    lines.append(f"C1/C3: {'pass' if ok_c1c3 else 'FAIL'}   C2 (prediction): {'as predicted' if c2 else 'NOT as predicted'}")
    text = "\n".join(lines) + "\n"
    (HERE / "sim_ch02_output.txt").write_text(text, encoding="utf-8")
    print(text)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fg, ax = plt.subplots(1, 2, figsize=(6.4, 2.3))
    x = range(len(MS))
    a = np.array([np.mean(fig[m], axis=0) for m in MS])
    ax[0].plot(x, a[:, 0], "o-", color="#A12A2A")
    ax[0].set_ylabel("perplexity per token")
    ax[1].plot(x, a[:, 1], "s-", color="#1F4E79", label="standard segmentation")
    ax[1].plot(x, a[:, 2], "^--", color="#2E6B30", label="sum over segmentations")
    ax[1].set_ylabel("perplexity per character")
    ax[1].legend(frameon=False, fontsize=7)
    for b in ax:
        b.set_xticks(list(x), [str(m) for m in MS])
        b.set_xlabel("number of merges m")
    fg.tight_layout()
    fg.savefig(HERE.parent / "figs" / "ch02_exp.pdf", metadata={"CreationDate": None})
    sys.exit(0 if ok_c1c3 else 1)


if __name__ == "__main__":
    main()
