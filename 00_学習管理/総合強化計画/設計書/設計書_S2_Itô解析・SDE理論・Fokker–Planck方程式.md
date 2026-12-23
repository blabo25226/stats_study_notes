---
tags:
  - 確率微分方程式
  - Itô解析
  - Fokker–Planck方程式
  - 拡散過程
  - 教材設計
source: AI作成（Claude Fable 5.2）
created: 2026-12-23
updated: 2026-12-24
---

# 設計書 S2: Itô解析・SDE理論・Fokker–Planck方程式（PR4・PR5・PR6）

> [!note] 執筆状況
> 全9節と付録を書き終えた（2026-12-23）。査読 E7 と横断レビューの裁定を反映した（2026-12-24。変更の一覧は `レビュー/反映記録_設計書への裁定反映.md`）。検算した公式と未検証の主張は付録に分けて記録してある。数値の出典が「検算」とある箇所は、付録の検算スクリプトの出力である。

## 1. 位置づけと設計思想

### 1.1 3冊を「3つの言語」で分ける

拡散過程という1つの対象には、互いに翻訳可能な3つの記述がある。PR4〜PR6はこの3つに1冊ずつ対応させる。

| 冊 | 言語 | 対象 | 主な道具 | 問いの型 |
|---|---|---|---|---|
| PR4 | 道（pathwise） | 確率空間上の過程 $X_t(\omega)$ | Itô積分、Itôの公式、逐次近似、離散化 | 解を作る・計算する・シミュレートする |
| PR5 | 法則（道空間上の測度） | $C([0,\infty);\mathbb{R}^d)$ 上の確率測度 | マルチンゲール問題、測度変換、Markov性、大偏差 | 一意性・長時間挙動・稀な事象 |
| PR6 | 密度・作用素 | $p(t,x)$ と $L$, $L^*$ | 放物型PDE、スペクトル、変分構造、数値PDE | 分布の時間発展・定常状態・到達時刻 |

定番の教科書はこの3つを1冊に混ぜるか、どれかを欠く。Øksendal型の入門書はFokker–Planck（以下FP）方程式と数値解法が薄く、Karatzas–Shreve型は確率論が厚いがFPと数値解法がなく、Risken・Gardiner型はFPが厚いが測度論的な基礎を省く。この学習者は「確率解析は未習だが、微積分・ODE・PDE・Fourier/Laplace変換は既習」という、通常の確率論専攻の学生とは逆の背景をもつ。したがって次の方針をとる。

1. **PR4は厳密さを落とさずに最短で道具を渡す。** Itô積分は「稠密な部分空間で定義して等長性で拡張する」という、Fourier変換のPlancherel拡張と同じ型で導入する。積分子はBrown運動から始め、同じ等長拡張で**連続局所マルチンゲール**と連続セミマルチンゲールまで広げる（この拡張の正本はPR4第2・3章。Lévyの特徴づけ、Stratonovich積分、Girsanovの定理、BDG不等式の証明がこれを使う）。二次変分 $[M]$ の存在はPR3第12章を引用する。ジャンプのあるセミマルチンゲールに対する積分はPR7（[[設計書_S7_特殊・発展的SDE]]）に置く。
2. **数値解法をPR4に入れる。** 理由は3つある。(i) 各定理をその場で数値検証できる。(ii) 研究で使う推定法（PR9）の多くはEuler–Maruyama離散化の擬似尤度であり、強収束と弱収束の区別を知らないと文献が読めない。(iii) 「陽的Euler法は超線形係数でモーメントが発散する」という事実は、多項式型の反応項をもつ生物モデルで実際に問題になる。
3. **PR4第8章に「生成作用素への橋」を置く。** これにより、PR5を全部読まなくてもPR6の前半に進める（高速ルート）。
4. **PR5は1次元拡散の章を独立させ厚くする。** 遺伝子発現の拡散近似（CIR型、Wright–Fisher型、化学Langevin方程式）は境界で拡散係数が0になる。境界に到達するか、FP方程式にどの境界条件が必要かは、尺度関数と速度測度による境界分類で決まる。入門書はここを省くが、研究対象のモデルでは省けない。
5. **PR6は「定常解はBoltzmann形」を仮定しない。** 定常解を「ゼロ流束（ポテンシャル条件が成り立つ）」と「非ゼロ流束（非平衡定常状態）」に分けて構成する。GRNのモデルは一般に非勾配系であり、$-\log p_s$、準ポテンシャル、決定論的ポテンシャルの3つが一致しないことが細胞運命の地形（MB3）の理解の前提になる。
6. **証明の深さを3段階で明示する。** 各定理に [証明]（本文で完全に示す）、[方針]（鍵となるアイデアと手順を示し、細部は文献に委ねる）、[引用]（主張と仮定のみ）を付ける。後続モデルが無理に証明を「完成」させて誤りを入れることを防ぐためである。

### 1.2 高速ルートと完全ルート

章には次の印を付ける。◎: 高速ルート（研究に最短で必要）、○: 完全ルート、★: 発展（M7の該当章が前提）。

- **高速ルート（約485頁、全体の約半分）**: PR4 第1〜3章・第5〜9章 → PR6 第1・3章 → PR5 第4章 → PR6 第4〜7・10・15章 → PR5 第5・6章、および第1・3・8・12章の主張部分 → PR9。主張だけを引用して読む順であり、証明まで書く順は §8 に従う（PR5第5章の証明は、PR4第4章のLévyの特徴づけを使う）。PR6の第1・3〜7・10・15章を**計算編**（約180頁）と呼ぶ。PR5第4章（境界分類）はPR6第4章の前提なので、その前に置く。到達点は「SDEを立て、FP方程式・定常分布・初到達時刻を計算し、シミュレーションで検証し、Girsanovの定理による尤度比を書ける」ことである。
- **完全ルート（約920頁）**: PR4 → PR5 → PR6 を章順に読む。PR5第9章（Malliavin解析）とPR6第13〜14章は★で、M7の非有界作用素・Sobolev空間の章を先に読む。

## 2. 冊子一覧

| ID | 書名 | 想定頁数 | 章数 | 難易度 | 前提 | 到達目標 | 保存先 |
|---|---|---|---|---|---|---|---|
| PR4 | Itô解析とSDE基礎（数値解法を含む） | 約266 | 11 | 学部上級〜修士1年 | PR2、PR3（Brown運動、連続時間マルチンゲール、停止時刻、局所化）、M5 | Itô積分とItôの公式を証明つきで使える。強解の存在一意性を示せる。離散化法の収束次数を理論と実験で確認できる | `13_確率解析/確率微分方程式・フォッカープランク方程式/` |
| PR5 | SDEの確率論 | 約316 | 12 | 修士〜博士前期 | PR4、PR2（弱収束・正則条件付き確率）、M7の一部（第3章・第9章） | 解の概念と一意性を区別できる。測度変換・PDE表現・エルゴード性・大偏差を、仮定を明示して使える | 同上 |
| PR6 | Fokker–Planck方程式と拡散過程の解析 | 約340 | 15 | 修士（前半は学部上級） | PR4（第8章まで）、M6、後半はM7とPR5第4・8・12章 | FP方程式を導出し、境界条件・定常解・スペクトル・初到達時刻を解析し、保存的な数値解法で検証できる | 同上 |

頁数の根拠: 各章の頁数（第3節に記載）の合計である。1章は「定理と証明6〜10頁、例と反例4〜6頁、演習と略解4〜6頁、数値実験2〜4頁」を基準にし、[引用] が中心の章は短くした。分量が近い既刊書（Øksendal 約380頁、Pavliotis 約340頁、Risken 約470頁）と比べても過大ではない。保存先フォルダは既存の `13_確率解析/確率微分方程式・フォッカープランク方程式/` とし、冊ごとのサブフォルダを作るかどうかは未決事項（第9節）とする。

## 3. 各冊の詳細目次

### 3.0 全章に共通する規約

- **数値実験の規約**: 乱数は `numpy.random.default_rng(seed)` で生成し、シード・経路数 $M$・刻み幅 $h$ をノートに記録する。独立な系列は `SeedSequence.spawn` で作る。期待値の推定には必ず95%信頼区間を付ける。強誤差は同一のBrown運動の道を粗視化して比較する（独立な道どうしを比べない）。収束次数は4段階以上の $h$ での両対数回帰で求め、統計誤差がバイアスの差より小さいことを確認する。「理論値が信頼区間に入らない」「回帰の傾きが理論値から $\pm 0.15$ 以上ずれる」のいずれかを失敗条件とし、失敗したら原因（$h$ が粗い、$M$ が不足、理論の仮定を満たさない）を記録する。
- **演習の難易度**: A 確認、B 標準、C 院試・発展、D 研究への入口。各章の問数は目安である。
- **反例の扱い**: 反例は「どの仮定を外すと何が壊れるか」を1文で述べてから計算を示す。

### 3.1 PR4 Itô解析とSDE基礎（数値解法を含む）

**第1章 Brown運動の道とRiemann–Stieltjes積分の破綻（◎、12頁）**
- (a)(b) Brown運動の道は確率1で有界変動でない。分割 $\pi$ の幅 $\vert\pi\vert\to 0$ のとき $\sum_i (\Delta W_i)^2 \to T$（$L^2$ 収束）。[証明] 鍵は $E[(\sum_i (\Delta W_i)^2 - T)^2] = 2\sum_i (\Delta t_i)^2$。
- (c)(d) 左端点和 $\to \frac12(W_T^2 - T)$、端点平均 $\to \frac12 W_T^2$、右端点和 $\to \frac12(W_T^2+T)$。評価点で極限が変わることが確率積分の定義を必要にする。
- (e) 二次変分の収束は $L^2$（確率）収束であり、概収束は分割列が入れ子か $\sum_n \vert\pi_n\vert < \infty$ のときに限る。全分割にわたる上限は確率1で無限大である。
- (f) 6問（A3・B3）。(g) 3種の和を $h=2^{-4},\dots,2^{-12}$ で計算し、差が $T/2$ と $T$ に収束することを見る。
- (h) 新概念は「非先読み（適合）な被積分過程」と、「$(dW)^2 = dt$ は各点の等式ではなく二次変分についての主張である」こと。

**第2章 Itô積分の構成（◎、27頁）**
- (a) 単純過程に対する定義、Itô等長 $E[(\int_0^T H\,dW)^2] = E\int_0^T H_s^2\,ds$、$\mathcal{L}^2$（発展的可測で $E\int_0^T H^2 ds<\infty$）への拡張、連続な $L^2$ マルチンゲールとしての修正、$\mathcal{L}^2_{\mathrm{loc}}$（$\int_0^T H^2 ds<\infty$ a.s.）への局所化による拡張と局所マルチンゲール性、$[\int H\,dW]_t = \int_0^t H_s^2 ds$。
- (b) 等長性 [証明]、単純過程の稠密性 [方針: 有界連続 → 有界 → 一般の順に時間方向の平滑化で近似]、道の連続性 [証明: Doobの最大不等式とBorel–Cantelli]、局所化の整合性 [証明]。
- 節「連続局所マルチンゲールに対する積分」（約3頁。正本）: まず $M$ を $M_0=0$ の $L^2$ 有界な連続マルチンゲールとする。可予測で $E\int_0^\infty H_s^2\,d[M]_s<\infty$ を満たす $H$ に対し、Brown運動の場合の $dt$ を $d[M]_t$ に替えた等長性
$$
E\Big[\Big(\int_0^\infty H\,dM\Big)^2\Big]=E\int_0^\infty H_s^2\,d[M]_s
$$
により積分を拡張する。局所化により、連続局所マルチンゲール $M$ と、すべての $t$ で $\int_0^tH_s^2\,d[M]_s<\infty$ a.s. となる可予測過程 $H$ に対して定義でき、結果は連続局所マルチンゲールになる。特徴づけ: $\int H\,dM$ は、すべての連続局所マルチンゲール $N$ について $[I,N]=\int H\,d[M,N]$ を満たす、$I_0=0$ の唯一の連続局所マルチンゲール $I$ である。結合則 $\int K\,d(\int H\,dM)=\int KH\,dM$。連続セミマルチンゲール $X=X_0+M+A$（$A$ は連続適合な有界変動過程）では $\int H\,dX=\int H\,dM+\int H\,dA$（第2項は道ごとのLebesgue–Stieltjes積分で、$\int_0^t\vert H\vert\,\vert dA\vert<\infty$ を仮定）。[証明: 単純可予測過程の稠密性は単調族、特徴づけは停止とKunita–Watanabeの不等式]。積分子が連続なら、可予測性を発展的可測性に緩められる [引用]。積分子にジャンプがあると緩められない（PR3第6章の $\int N\,dM$ の例）。
- (d) Wiener積分 $\int_0^T f\,dW \sim N(0, \int_0^T f^2 dt)$。$E[(\int_0^T W^2 dW)^2] = T^3$。
- (e) $H \in \mathcal{L}^2_{\mathrm{loc}}\setminus\mathcal{L}^2$ では積分はマルチンゲールとは限らない。3次元Brown運動 $B$（$\vert B_0\vert = 1$）に対し $X = 1/\vert B\vert$ は $dX = -X^2\,dW$ を満たすが、$E[X_t] = \operatorname{erf}(1/\sqrt{2t})$ は狭義単調減少である（狭義局所マルチンゲール）。先読みする被積分過程 $\int_0^T W_T\,dW$ はItô積分として定義されない。
- (f) 10問（A3・B4・C3）。(g) 等長性のMonte Carlo検証、上の $E[X_t]$ の検証。
- (h) 短縮: 等長拡張はPlancherelの定理と同じ型。新概念: 適合性、局所化、マルチンゲールと局所マルチンゲールの区別。

**第3章 Itôの公式（◎、25頁）**
- (a) Itô過程 $dX = \mu\,dt + \sigma\,dW$（$\mu \in L^1_{\mathrm{loc}}$、$\sigma \in L^2_{\mathrm{loc}}$ a.s.）と $f \in C^{1,2}$ に対し
$$
df(t,X_t) = \left(\partial_t f + \mu\,\partial_x f + \tfrac12 \sigma^2 \partial_x^2 f\right)dt + \sigma\,\partial_x f\,dW_t .
$$
多次元形 $df(X) = \sum_i \partial_i f\,dX^i + \frac12\sum_{i,j}\partial_i\partial_j f\,d[X^i,X^j]$、積の公式 $d(XY) = X\,dY + Y\,dX + d[X,Y]$。
- (b) [証明] 停止時刻で有界な場合に帰着し、2次のTaylor展開を分割上で足す。鍵は $\sum_i g(t_i)\{(\Delta W_i)^2 - \Delta t_i\} \to 0$（$L^2$）で、マルチンゲール差分の直交性から従う。連続セミマルチンゲール $X$ と $f\in C^2$ に対する公式（上の多次元形で $X^i$ をセミマルチンゲールとしたもの）も同じ証明で、$\Delta t_i$ を $[M]$ の増分に替える [証明]。
- 決定論的な核の確率Fubini: $g\in L^1[0,T]$ が確定的なら、$G(s)=\int_s^Tg(t)\,dt$ と $W$ の積の公式から $\int_0^Tg(t)W_t\,dt=\int_0^TG(s)\,dW_s$ [証明]。例: $\int_0^1W_t\,dt=\int_0^1(1-s)\,dW_s\sim N(0,\frac13)$。被積分関数がランダムな一般の確率Fubiniの定理は [引用]。
- (c)(d) 幾何Brown運動、積分因子によるOrnstein–Uhlenbeck（OU）過程、指数マルチンゲール $\exp(\int\theta\,dW - \frac12\int\theta^2 ds)$、$d$ 次元Bessel過程 $dR = \frac{d-1}{2R}dt + dW$。
- (e) $f(x)=\vert x\vert$ は $C^2$ でなく、形式的に公式を使うと誤る。正しくは局所時間 $L^0$ を含むTanakaの公式 $\vert W_t\vert = \int_0^t \operatorname{sgn}(W_s)dW_s + L^0_t$（正本はPR5第4章）。
- (f) 12問（A4・B5・C3）。(g) $E[W_t^4]=3t^2$、$E[\log S_T] = \log S_0 + (\mu - \sigma^2/2)T$ の確認。
- (h) 短縮: Taylor展開は既習。新概念: 2次の項が残る連鎖律。

**第4章 Itô解析の基本定理群（○、28頁）**
- (a)(b) Lévyの特徴づけ（連続局所マルチンゲール $M$、$M_0 = 0$、$[M^i,M^j]_t = \delta_{ij}t$ ならBrown運動）[証明: $\exp(iu\cdot M_t + \vert u\vert^2 t/2)$ がマルチンゲール]。Dambis–Dubins–Schwarz（$[M]_\infty = \infty$ a.s. なら $M_t = B_{[M]_t}$）[方針: $T_s = \inf\{t: [M]_t > s\}$ で時間変更しLévyの特徴づけを適用]。マルチンゲール表現定理（Brown運動の生成する完備化フィルトレーションに関する局所マルチンゲールは $M_0 + \int H\,dW$）[方針: 指数汎関数の稠密性]。BDG不等式 $c_p E[M]_\tau^{p/2} \le E\sup_{t\le\tau}\vert M_t\vert^p \le C_p E[M]_\tau^{p/2}$（$M_0 = 0$ の連続局所マルチンゲール、$p>0$、$\tau$ は停止時刻）[$p\ge 2$ は証明、一般の $p$ は引用]。
- 節「連続版マルチンゲール中心極限定理の証明」（約2頁。主張と定義の正本はPR3第12章）: $M^n$ を $M^n_0=0$ の連続局所マルチンゲールとし、$[M^n]_1\to v$（定数）が確率収束するなら $M^n_1\Rightarrow N(0,v)$ [証明: 必要なら時刻1以後に独立なBrown運動を継ぎ足して $[M^n]_\infty=\infty$ とし、$M^n_1=B^n_{[M^n]_1}$ と書く。$\{\vert[M^n]_1-v\vert\le\delta\}$ の上で $\vert M^n_1-B^n_v\vert\le\sup_{\vert s-v\vert\le\delta}\vert B^n_s-B^n_v\vert$ となり、右辺の分布は $n$ によらず、$\delta\downarrow0$ で0に確率収束する]。$[M^n]_1$ と $B^n$ の独立性は使わない。極限 $v$ がランダムだとこの議論は使えない（反例はPR3第12章）。多次元と過程としての収束は [方針: 線形結合をとり、有限次元分布と緊密性に分ける]。
- (e) Lévyの特徴づけで連続性は外せない。補償Poisson過程 $N_t - t$ は $M_t^2 - t$ がマルチンゲールになるがBrown運動でない。表現定理はフィルトレーションが $W$ の生成するものより大きいと壊れる（独立なPoisson過程を加えた場合）。多次元では成分が共通の時計で時間変更できるとは限らない（Knightの定理は直交性 $[M^i,M^j]=0$ を仮定し、成分ごとに別の時計を使う）。
- (f) 10問（B5・C5）。(g) $M_t = \int_0^t W\,dW$ を $[M]$ が $s$ に達する時刻で止めた値が $N(0,s)$ に従うことの確認。
- (h) 新概念のみ。高速ルートではLévyの特徴づけとBDG不等式の主張だけを読む。

**第5章 Stratonovich積分と変換公式（◎、16頁）**
- (a) 連続セミマルチンゲールに対し $\int Y\circ dX = \int Y\,dX + \frac12[Y,X]$。連鎖律 $df(X) = f'(X)\circ dX$（$f \in C^3$）。Stratonovich型 $dX = \tilde b\,dt + \sigma\circ dW$ のItô型ドリフトは
$$
b_i = \tilde b_i + \frac12\sum_{j,k}\sigma_{kj}\,\partial_k\sigma_{ij}, \qquad \text{1次元では } b = \tilde b + \tfrac12\sigma\sigma' .
$$
- (b) [証明] $[\sigma_{ij}(X), W^j]_t = \int_0^t \sum_k \partial_k\sigma_{ij}\,\sigma_{kj}\,ds$ を計算する。Wong–Zakaiの定理は主張のみ（正本はPR5第10章）。
- (d) $dX = \mu X dt + \sigma X\circ dW$ の解は $X_0 e^{\mu t + \sigma W_t}$、$E[X_t] = X_0 e^{(\mu + \sigma^2/2)t}$。
- (e) Stratonovich積分はマルチンゲールでなく等長性もない（$E\int_0^T W\circ dW = T/2$）。加法的ノイズでは両者は一致する。$\sigma(x)=\sqrt{x}$ のように境界で微分できない係数では変換公式が境界で使えない（$\frac12\sigma\sigma'=\frac14$ は $x>0$ で成り立つだけである。$dX=\sqrt X\circ dW$、$X_0=0$ は $X\equiv0$ を解にもつが、形式的に変換した $dX=\frac14dt+\sqrt X\,dW$ では $X\equiv0$ は解でない）。
- モデル化の節: 解釈はモデルの一部であり、数学では決まらない。有色ノイズの白色極限は1次元ではStratonovich型、離散事象の拡散近似（化学Langevin方程式）はItô型、熱平衡で移動度が位置に依存する系は反Itô型（PR6第12章）になる。物理的な議論の正本はPH7。
- (f) 8問。(g) $dX = \sigma X\,dW$ にEuler–Maruyama法とHeun法を適用し、平均が $1$ と $e^{\sigma^2 T/2}$ に分かれることを確認する。(h) 短縮: Stratonovich型では通常の微積分の公式が使える。

**第6章 強解の存在と一意性・爆発（◎、28頁）**
- (a) 定理1: $b,\sigma$ が大域Lipschitzかつ線形増大、$E\vert X_0\vert^2 < \infty$、$X_0$ と $W$ が独立なら、強解が一意に存在し $E\sup_{t\le T}\vert X_t\vert^2 \le C(1+E\vert X_0\vert^2)$。定理2: 局所Lipschitzなら爆発時刻 $\zeta$ まで一意。定理3（Khasminskii）: 局所Lipschitzで、$V \in C^2$、$V\ge 0$、$V(x)\to\infty$（$\vert x\vert\to\infty$）、$LV \le cV$ を満たす $V$ があれば $\zeta = \infty$ a.s.。定理4（単調条件）: $b,\sigma$ が連続で、$\langle x-y, b(x)-b(y)\rangle + \frac12\vert\sigma(x)-\sigma(y)\vert^2 \le K\vert x-y\vert^2$ と $\langle x,b(x)\rangle + \frac12\vert\sigma(x)\vert^2 \le K(1+\vert x\vert^2)$ で大域解 [引用]。
- (b) 定理1 [証明: Picard逐次近似、Itô等長、Doobの不等式、Gronwall、Borel–Cantelli]。定理3 [証明: $e^{-ct}V(X_{t\wedge\tau_n})$ が優マルチンゲールで、$P(\tau_n \le t) \le e^{ct}V(x)/\inf_{\vert y\vert\ge n}V(y)$]。モーメント評価 $E\vert X_t - X_s\vert^p \le C\vert t-s\vert^{p/2}$。
- (d) $dX = (X - X^3)dt + \sigma\,dW$ は $V = 1+x^2$ で非爆発。
- (e) 一意性の破れ: $dX = 3X^{1/3}dt + 3X^{2/3}dW$、$X_0=0$ は $X\equiv 0$ と $X = W^3$ の2つの解をもつ。爆発: $dX = X^3 dt + dW$ は確率1で有限時間爆発する（判定はPR5第4章）。Lipschitz条件は十分条件であり、$\sqrt{x}$ 型はPR5第1章で扱う。
- (f) 12問（B6・C5・D1）。(g) 二重井戸の道の観察と、刻み幅を粗くしたときの陽的Euler法の不安定（第10章への伏線）。
- (h) 短縮: Picard近似とGronwallはODEで既習。新概念: 期待値の中で時間の上限を制御すること。

**第7章 解けるSDEと変換法（◎、24頁）**
- (a)(c) スカラー線形SDE $dX = (A X + \alpha)dt + (B X + \beta)dW$ の解 $X_t = \Phi_t\{X_0 + \int_0^t \Phi_s^{-1}(\alpha - B\beta)ds + \int_0^t \Phi_s^{-1}\beta\,dW_s\}$、$\Phi_t = \exp((A - B^2/2)t + B W_t)$。加法的ノイズの行列形 $X_t = e^{At}X_0 + \int_0^t e^{A(t-s)}\sigma\,dW_s$、共分散の方程式 $\dot\Sigma = A\Sigma + \Sigma A^\top + \sigma\sigma^\top$。OU過程の遷移分布・自己共分散 $\frac{\sigma^2}{2\theta}e^{-\theta\vert t-s\vert}$。Brown橋。Lamperti変換 $Y = \int^X dx/\sigma(x)$（ドリフトは $b/\sigma - \sigma'/2$）。CIR過程のモーメント、ロジスティックSDEの明示解。
- (e) 乗法的ノイズの行列形では、係数行列が可換でない限り $\Phi_t$ は指数関数で書けない。$A$ の固有値の実部がすべて負なら定常Gauss分布が存在し、$\sigma\sigma^\top$ が正則（より一般に $(A,\sigma)$ が可制御）ならこの条件は必要でもある（退化ノイズでは必要でない。例: $A=\operatorname{diag}(1,-1)$、$\sigma=(0,1)^\top$ は定常分布 $N(0,\operatorname{diag}(0,\frac12))$ をもつ）。
- (f) 14問。D問題: OU過程 $X$ と積分観測 $\int_0^t X_s ds$ の同時分布（Gauss分布）の共分散行列を求める（積分観測からの推定の基礎、PR9へ）。
- (g) OU過程の厳密サンプリングとEuler–Maruyama法の比較、Lyapunov方程式の数値解との照合。(h) 短縮: 積分因子、定数変化法、行列指数関数はすべて既習。

**第8章 生成作用素への橋（◎、10頁）**
- (a) 生成作用素 $L$、$f(X_t) - f(X_0) - \int_0^t Lf(X_s)ds$ の局所マルチンゲール性、Dynkinの公式 $E_x f(X_\tau) = f(x) + E_x\int_0^\tau Lf(X_s)ds$（$f \in C_c^2$、$E_x\tau<\infty$）、後退方程式とFP方程式の予告。厳密な扱いの正本はPR5第3章とPR6第1章。
- (d) 区間 $(l,r)$ からのBrown運動の平均脱出時間 $(x-l)(r-x)$。(e) $\tau$ の可積分性を外すと壊れる: $\tau$ を $1$ への到達時刻とすると $E[W_\tau] = 1 \ne 0$。
- (f) 6問。(g) 脱出時間のMonte Carlo推定。離散監視によるバイアスが $O(\sqrt{h})$ であることを観察する。(h) 短縮: 熱方程式の知識がそのまま使える。

**第9章 Euler–Maruyama法と強収束・弱収束（◎、26頁）**
- (a) 強収束 $(E\sup_n\vert X_{t_n} - Y_n\vert^2)^{1/2} \le C h^{1/2}$（大域Lipschitz）[証明]。加法的ノイズでは、$b$ が $C^2$ 級で1階・2階の導関数が有界なら強1次（大域Lipschitzだけでは保証されない）。弱収束 $\vert E f(X_T) - E f(Y_N)\vert \le C h$（係数と $f$ が十分滑らかで導関数が多項式増大）[方針: $u(t,x) = E[f(X_T)\mid X_t = x]$ が後退方程式を満たすことを使い、局所誤差 $O(h^2)$ を足し上げる]。Talay–Tubaro展開とRichardson外挿 [引用]。
- (c) 平均二乗誤差 $=$ バイアス$^2$ $+$ 分散$/M$。精度 $\varepsilon$ に必要な計算量は $O(\varepsilon^{-3})$。Euler–Maruyama法の1ステップ遷移密度 $N(x + b(x)h,\, a(x)h)$（擬似尤度、PR9へ）。
- (e) 強1/2次は係数が滑らかでも改善しない。弱収束は道の近さを意味しない。弱収束の次数には $f$ の滑らかさが必要（楕円性があれば緩められる [引用]）。
- (f) 10問。(g) 幾何Brown運動で強次数と弱次数を推定する（検算では強 0.48、弱 0.98）。(h) 短縮: ODEのEuler法。新概念: $\Delta W \sim \sqrt{h}$ のため次数が半分になること、2種類の誤差。

**第10章 高次法・安定性・非Lipschitz係数（○、34頁）**
- (a) Itô–Taylor展開。Milstein法 $Y_{n+1} = Y_n + bh + \sigma\Delta W + \frac12\sigma\sigma'\{(\Delta W)^2 - h\}$（強1次）。多次元では反復積分 $\int\!\!\int dW^j dW^k$ が必要で、可換ノイズ条件 $\sum_k \sigma_{kj_1}\partial_k\sigma_{ij_2} = \sum_k \sigma_{kj_2}\partial_k\sigma_{ij_1}$ が成り立つときだけ $\Delta W$ だけで実装できる。増分 $\Delta W$ のみを使う方法の強次数は一般に1/2を超えない（Clark–Cameron）[引用]。確率Runge–Kutta法 [引用]。ドリフト陰的Euler法。平均二乗安定性: 試験方程式 $dX = \lambda X dt + \mu X dW$ は $2\operatorname{Re}\lambda + \vert\mu\vert^2 < 0$ のとき平均二乗安定、Euler–Maruyama法は $\vert 1+\lambda h\vert^2 + \vert\mu\vert^2 h < 1$ のとき安定。
- 超線形係数: 係数が超線形に増大するSDE（例 $dX = -X^3 dt + dW$）では、真の解のモーメントが有限でも陽的Euler–Maruyama近似の $p$ 次モーメントは $h\to 0$ で発散する（Hutzenthaler–Jentzen–Kloeden）[引用]。機構 [方針]: 指数的に小さい確率の事象の上で近似値が二重指数的に増大する。対策: tamed Euler法 $Y_{n+1} = Y_n + \frac{b(Y_n)h}{1 + h\vert b(Y_n)\vert} + \sigma(Y_n)\Delta W_n$、切断Euler法、陰解法。CIR過程の正値性を保つ離散化。
- (e) Heun法（予測子修正子）をノイズ項に適用するとStratonovich型の解に収束する。拡散項を陰的にすると $1/(1-\mu\Delta W)$ が現れモーメントが発散する。超線形係数でもEuler–Maruyama法は確率収束はする [引用] ので、「発散する」はモーメントについての主張である。
- (f) 12問。(g) Milstein法の強次数（検算では0.94）。非可換な例 $dX^1 = dW^1$、$dX^2 = X^1 dW^2$ でLévy面積を省くと強1/2次に落ちること。$\lambda=-3$、$\mu=2$ で $h=0.1$ は安定（係数0.89）、$h=0.25$ は不安定（係数1.06）。tamed Euler法と陽的Euler法の比較。
- (h) 短縮: ODEの剛性・A安定性（未習ならSIMを参照）。新概念: 安定性がどのモーメントで測るかに依存すること。

**第11章 Monte Carloの効率化と厳密シミュレーション（○、24頁）**
- (a) マルチレベルMonte Carlo法の計算量定理（Giles）: 弱誤差 $O(h_\ell^\alpha)$、レベル差の分散 $O(h_\ell^\beta)$、1標本の計算量 $O(h_\ell^{-\gamma})$、$\alpha \ge \frac12\min(\beta,\gamma)$ のとき、平均二乗誤差 $\varepsilon^2$ に必要な計算量は $\beta>\gamma$ で $O(\varepsilon^{-2})$、$\beta=\gamma$ で $O(\varepsilon^{-2}(\log\varepsilon)^2)$、$\beta<\gamma$ で $O(\varepsilon^{-2-(\gamma-\beta)/\alpha})$ [方針: 望遠鏡和と標本数の最適配分]。分散減少法（対照変量、制御変量、Girsanovの定理による重点サンプリング）。厳密サンプリング（OU過程、幾何Brown運動、CIR過程の非心 $\chi^2$ 分布）。Beskos–Robertsの厳密アルゴリズム [方針: Lamperti変換で単位拡散にし、Girsanov密度を受理確率とする棄却法。$\frac12(\alpha^2+\alpha')$ の下からの有界性などの条件を明記する]。
- (c) 到達判定のBrown橋補正: 両端 $x_n, x_{n+1} < B$ のとき区間内で水準 $B$ を超える確率は $\exp\{-2(B-x_n)(B-x_{n+1})/(\sigma^2 h)\}$。
- (e) マルチレベル法は粗い道と細かい道を同じBrown運動で結合しないと分散が減らない。不連続な汎関数では $\beta$ が下がる。
- (f) 8問。(g) レベルごとの分散減衰と計算量の $\varepsilon$ 依存の測定。(h) 新概念のみ。

付録（12頁）: PR2・PR3から使う事項の一覧、Gronwallの不等式、記号表。

### 3.2 PR5 SDEの確率論

**第1章 強解・弱解と一意性（◎は主張部分、26頁）**
- (a) 弱解（確率空間・フィルトレーション・$W$・$X$ の組）、強解（$X$ が $W$ と初期値の生成するフィルトレーションに適合）、道ごとの一意性、法則の一意性。Yamada–Watanabeの定理: 弱解の存在 $+$ 道ごとの一意性 $\Rightarrow$ 強解の存在と法則の一意性 [方針: 正則条件付き確率で2つの解を同じ $W$ の上に載せる]。逆向き（法則の一意性 $+$ 強解の存在 $\Rightarrow$ 道ごとの一意性、Cherny）[引用]。1次元のYamada–Watanabe条件: $\vert\sigma(x)-\sigma(y)\vert \le h(\vert x-y\vert)$、$\int_{0+} h(u)^{-2}du = \infty$（例: Hölder 1/2）、$b$ がLipschitzなら道ごとの一意性 [証明: $\vert x\vert$ を近似する $C^2$ 関数列]。
- (d) CIR過程の $\sqrt{x}$、Wright–Fisher拡散の $\sqrt{x(1-x)}$ はHölder 1/2で、道ごとの一意性が成り立つ（遺伝子発現の拡散近似に直結）。
- (e) Tanakaの例 $dX = \operatorname{sgn}(X)dW$: 弱解は存在し法則は一意（Lévyの特徴づけによりBrown運動）だが、$X$ と $-X$ がともに解なので道ごとの一意性は成り立たず、強解は存在しない（$\mathcal{F}^W = \mathcal{F}^{\vert X\vert}$）[証明]。$dX = \vert X\vert^\alpha dW$、$0<\alpha<1/2$、$X_0=0$ では法則の一意性も壊れる [引用]。逆に、ノイズが一意性を回復する例: $dX = b(X)dt + dW$ は $b$ が有界可測なら強解が一意に存在する（Zvonkin、Veretennikov）[引用]。
- (f) 10問。(g) Tanakaの例で $X$ と $-X$ が同じ $W$ を与えることを数値的に見る。(h) 新概念: 解は $(X,W)$ の組であり、係数が不連続・退化するときに区別が効く。

**第2章 マルチンゲール問題（○、26頁）**
- (a) $C([0,\infty);\mathbb{R}^d)$ 上の確率測度 $P$ が $(L,\mu)$ のマルチンゲール問題の解であるとは、すべての $f \in C_c^\infty$ で $f(X_t) - \int_0^t Lf(X_s)ds$ が $P$-マルチンゲールで $X_0 \sim \mu$ であること。弱解との同値 [方針: $f = x_i, x_i x_j$ の局所化から $[M^i,M^j] = \int a_{ij}ds$ を得て確率積分で表現する。$a$ が退化するときは確率空間の拡大が必要]。存在: $b,\sigma$ が有界連続 [方針: Euler近似の緊密性と極限の同定]。一意性（Stroock–Varadhan）: $a$ が有界連続で各点で正定値、$b$ が有界可測なら適切 [引用]。1次元周辺分布の一意性から法則の一意性 [方針]。適切性 $\Rightarrow$ 強Markov性。
- (e) 多次元で $a$ の連続性を外すと一意性が壊れうる [引用・要確認]。
- (f) 8問。(g) Euler近似の法則の収束を経験分布で観察する。
- (h) 短縮: PDEの弱解（試験関数との積分で定式化する）と同じ発想。極限操作に強く、Markov連鎖の拡散近似（MB2）の証明の型になる。

**第3章 Markov性・半群・生成作用素（◎は主張部分、24頁）**
- (a) 遷移半群 $P_t f(x) = E_x f(X_t)$、Chapman–Kolmogorov、Feller性（Lipschitz係数）[証明]、強Markov性 [方針]、生成作用素と定義域・芯（抽象論の正本はM7）、後退方程式 $\partial_t u = Lu$ の古典解（係数と $f$ が $C_b^2$ 級）[方針: 初期値に関する解の微分可能性]、強Feller性（一様楕円）[引用]。
- (e) Feller性はあるが強Feller性がない例: $\sigma = 0$。$C_0$ を保たない例: $dX = -X^3 dt + dW$ は無限遠から有限時間で戻るので、$f \in C_0$ でも $P_t f(x) \not\to 0$（$\vert x\vert\to\infty$）。一意性がないとMarkov性は自動ではない。
- (f) 8問。(h) 短縮: 行列指数関数・熱半群の類推。新概念: 定義域の問題。

**第4章 1次元拡散: 尺度関数・速度測度・境界分類（◎、32頁）**
- (a)(c) 区間 $(l,r)$ 上で $a>0$。尺度関数 $s'(x) = \exp(-\int^x 2b/a\,dy)$、速度測度 $\mathfrak m(dx) = \frac{2}{a(x)s'(x)}dx$、$L = \frac{d}{d\mathfrak m}\frac{d}{ds}$。脱出確率 $P_x(\tau_\alpha < \tau_\beta) = \frac{s(\beta)-s(x)}{s(\beta)-s(\alpha)}$ [証明]。Fellerの爆発判定: $v(x) = \int_c^x s'(y)\int_c^y \mathfrak m(dz)\,dy$ として、非爆発 $\Leftrightarrow$ $v(l+) = v(r-) = \infty$ [方針]。境界 $r$ に対し $\Sigma = \int_c^r (\int_c^y \mathfrak m(dz))\,s(dy)$、$N = \int_c^r (\int_c^y s(dz))\,\mathfrak m(dy)$ とおくと、regular（$\Sigma,N<\infty$）、exit（$\Sigma<\infty$、$N=\infty$）、entrance（$\Sigma=\infty$、$N<\infty$）、natural（ともに $\infty$）。両端点に有限時間で到達しない場合、再帰性 $\Leftrightarrow$ $s(l+)=-\infty$ かつ $s(r-)=+\infty$。さらに $\mathfrak m((l,r))<\infty$ なら定常分布は $\mathfrak m/\mathfrak m((l,r))$。regular端点で瞬間反射させる場合は、その端点での $s$ の発散は要らない（例: CIR過程の $2\kappa m<\sigma^2$（$m$ は水準）。$s(0+)>-\infty$ だが再帰的で、$\mathfrak m$ を正規化したGamma分布が定常分布になる）。比較定理（同じ $\sigma$、$b_1 \le b_2$）[証明]。局所時間とTanakaの公式 [方針]。
- (d) Bessel過程（次元 $d$。実数でもよい）: $0$ は $d\ge 2$ でentrance、$0<d<2$ でregular。CIR過程 $dX = \kappa(m - X)dt + \sigma\sqrt{X}dW$: $2\kappa m \ge \sigma^2$ で $0$ に到達せず（entrance）、$2\kappa m < \sigma^2$ でregular。変異つきWright–Fisher拡散、ロジスティックSDE。
- (b) 比較定理（1次元）は本章で証明する [証明]。仮定: 2つの方程式 $dX^i=b_i(t,X^i)\,dt+\sigma(t,X^i)\,dW$（$i=1,2$）が同じ Brown 運動 $W$ と同じ拡散係数 $\sigma$ をもち、$\sigma$ は $x$ について一様に $1/2$-Hölder 連続、係数は連続、$b_1\le b_2$ で、$b_1$ と $b_2$ の少なくとも一方が $x$ について一様に Lipschitz 連続、$X^1_0\le X^2_0$、両方の解が考える時間区間で存在する。結論: 確率1ですべての $t$ について $X^1_t\le X^2_t$。鍵は $(X^1-X^2)^+$ を Yamada–Watanabe の関数列で近似して Itô の公式を使い、最後に Gronwall の不等式を使うこと（可積分性は停止時刻で局所化する）。
- (e) $dX = X^3dt + dW$ は $v(\pm\infty)<\infty$ で確率1で爆発する。比較定理は拡散係数が異なると成り立たない。速度測度の係数2の有無は文献で異なる（本シリーズは上の定義で統一）。
- (f) 14問。D問題: 化学Langevin方程式 $b = k - \delta x$、$a = k + \delta x$（$\delta$ は分解速度）の境界 $x = -k/\delta$ を分類する。(g) CIR過程で $2\kappa m<\sigma^2$ のときの $0$ 近傍の滞在、脱出確率と尺度関数の照合。
- (h) 短縮: $L = \frac{1}{\mathfrak m'}\frac{d}{dx}(\frac{1}{s'}\frac{d}{dx})$ は重み $\mathfrak m'$ のSturm–Liouville形であり、既習の理論がそのまま使える。

**第5章 Girsanovの定理とCameron–Martinの定理（◎、28頁）**
- (a) $Z_t = \exp(\int_0^t\theta\cdot dW - \frac12\int_0^t\vert\theta\vert^2 ds)$ が $[0,T]$ でマルチンゲールなら、$dQ = Z_T dP$ のもとで $W_t - \int_0^t\theta_s ds$ はBrown運動 [証明: Lévyの特徴づけと条件付き期待値のBayes公式]。Novikov条件 $E\exp(\frac12\int_0^T\vert\theta\vert^2 ds)<\infty$ [方針]、Kazamaki条件 [引用]、線形増大ドリフトの場合 [方針]。拡散過程の尤度比
$$
\log\frac{dP_b}{dP_0}\Big\vert_{\mathcal{F}_T} = \int_0^T b^\top a^{-1}(X_t)\,dX_t - \frac12\int_0^T b^\top a^{-1} b\,(X_t)\,dt
$$
（$P_0$ はドリフト0の法則、$a$ は正則）。Cameron–Martinの定理: Wiener測度の平行移動が同値であるのは移動量が $H^1_0=\{h: h(0)=0,\ h\text{ は絶対連続},\ \int_0^T\vert\dot h\vert^2dt<\infty\}$（終点 $h(T)$ には条件を課さない）に属するときに限る。
- (e) $Z$ がマルチンゲールでない例: PR4第2章(e)の $X = 1/\vert B\vert$ は $X = X_0\,\mathcal{E}(-\int X\,dW)$ で、$E[Z_T]<1$。拡散係数が異なる2つの拡散の法則は有限区間でも互いに特異である（二次変分が道から確定するため）。各 $T$ での同値性は $\mathcal{F}_\infty$ 上の同値性を意味しない（ドリフトつきBrown運動）。
- (f) 12問。(g) ドリフト移動による $P(W_T>4)$ の重点サンプリング、OU過程のドリフト母数の最尤推定量 $\hat\theta = -\int X\,dX/\int X^2 dt$。
- (h) 短縮: 統計学の尤度比と指数型分布族（既習）の無限次元版として読める。PR9の出発点。

**第6章 Feynman–Kacの公式・Dirichlet問題・Doobのh変換（◎、26頁）**
- (a) 検証型Feynman–Kac: $u \in C^{1,2}$ が $\partial_t u = Lu - Vu$、$u(0,\cdot) = f$ を満たし多項式増大、$V$ が下に有界、係数がLipschitzなら $u(t,x) = E_x[f(X_t)\exp(-\int_0^t V(X_s)ds)]$ [証明]。古典解の存在は一様放物性とHölder係数 [引用]。Dirichlet問題 $u(x) = E_x[g(X_{\tau_D})]$、Poisson方程式 $Lu = -f$ の解 $E_x\int_0^{\tau_D}f(X_s)ds$（有界領域、一様楕円、正則境界）[方針]。h変換: $h>0$、$Lh = 0$ のとき $L^h f = h^{-1}L(hf) = Lf + a\nabla\log h\cdot\nabla f$ [証明]。
- (d) 正に条件づけたBrown運動は3次元Bessel過程、Brown橋のドリフト $(y-x)/(T-t)$、「特定の境界から出る」ことで条件づけた拡散（$h$ は脱出確率。細胞運命の確定経路の記述としてMB3へ）。
- (e) 増大条件を外すと表現は一意でない（熱方程式のTychonoffの例）。$V$ が下に非有界な例: $E\exp(\lambda\int_0^T W_s^2 ds) = (\cos\sqrt{2\lambda}\,T)^{-1/2}$ は $\sqrt{2\lambda}\,T<\pi/2$ でのみ有限。非正則な境界点: 2次元の穴あき円板の中心。
- (f) 12問。(g) Dirichlet問題のMonte Carlo解と級数解の比較。(h) 短縮: Green関数は期待滞在密度、調和測度は脱出位置の分布として読み替える。

**第7章 確率的安定性（○、18頁）**
- (a) 確率安定、$p$ 次モーメント指数安定、概指数安定の定義。Lyapunov関数による判定（$\dot V$ を $LV$ に置き換える）[証明]。線形SDE $dX = \mu X dt + \sigma X dW$ のLyapunov指数 $\mu - \sigma^2/2$、モーメントLyapunov指数 $p\mu + \frac12 p(p-1)\sigma^2$。
- (e) $0<\mu<\sigma^2/2$ では道は確率1で0に収束するが平均は発散する。Stratonovich型 $dX = \mu X dt + \sigma X\circ dW$ の指数は $\mu$ で、1次元ではノイズによる安定化は起きない。
- (f) 8問。(g) 上の例で標本平均が $E[X_t] = e^{\mu t}$ を再現できないこと（稀な巨大な道が期待値を支配する）を観察する。

**第8章 不変測度とエルゴード性（◎は主張部分、32頁）**
- (a) 不変測度の定義。Krylov–Bogoliubovの定理（Feller性 $+$ 時間平均の緊密性）[証明]。Lyapunov条件 $LV \le C - cV$（$V$ の下位集合がコンパクト）による存在。一意性: 強Feller性 $+$ 既約性 [方針]。Harrisの定理（Lyapunov条件 $+$ 下位集合上の小集合条件 $\Rightarrow$ 重みつき全変動ノルムで指数収束）[方針: Hairer–Mattinglyの重みつき距離での縮小]。劣指数的収束 [引用]。大数の法則、Poisson方程式 $-L\phi = f - \pi(f)$ による中心極限定理（漸近分散 $\int\nabla\phi^\top a\nabla\phi\,d\pi$）[方針]。
- (e) Brown運動には不変確率測度がない。$dX = (X - X^3)dt + (1-X^2)dW$ は $\delta_{\pm1}$ がともに不変で一意性が壊れる（退化による既約性の欠如）。定常分布の裾が重いと収束は指数的でない。「エルゴード的」は指数収束を意味しない。
- (f) 12問。(g) 二重井戸で時間平均と集団平均を比べ、遷移回数が少ないと時間平均が信頼できないことを確認する。
- (h) 短縮: 有限Markov連鎖のPerron–Frobenius。関数不等式による収束の正本はPR6第9章。

**第9章 Malliavin解析入門とHörmanderの定理（★、28頁）**
- (a) Malliavin微分 $D$、発散作用素 $\delta$、部分積分 $E\langle DF,u\rangle = E[F\delta(u)]$、Clark–Oconeの公式、Malliavin行列による密度の滑らかさの判定 [方針]。Hörmanderの定理: Stratonovich型 $dX = V_0\,dt + \sum_k V_k\circ dW^k$ で、$V_1,\dots,V_m$ と、$V_0,\dots,V_m$ との反復交換子（$V_0$ 自身は除く）が各点で全空間を張れば、遷移確率は滑らかな密度をもつ [引用と証明の骨子]。
- (d) 低減衰Langevin方程式、Kolmogorovの例（$dV = dW$、$dX = V dt$ の共分散行列は成分 $t^3/3$、$t^2/2$、$t$）。(e) $V_0$ にItô型ドリフトを使うと条件の判定を誤る。準楕円性は既約性を含まない。
- (f) 8問。(g) $(\int_0^t W ds, W_t)$ の経験分布と上のGauss分布の照合。

**第10章 台定理とWong–Zakaiの定理（○、16頁）**
- (a) Stroock–Varadhanの台定理: 法則の台は制御系 $\dot x = V_0(x) + \sum_k V_k(x)\dot h^k$（$h \in H^1$）の解の閉包 [引用]。Wong–Zakai: 区分線形近似のODE解はStratonovich型の解に収束する [1次元は証明: Doss–Sussmannの表現]。
- (e) 多次元では近似の仕方によりLévy面積に由来する追加ドリフトが現れうる（可換な場合は現れない）[引用]。慣性と有色ノイズの両方がある系では、極限の取り方でItô型にもStratonovich型にもなる [引用]。
- (f) 6問。(g) 区分線形化したノイズのODE解とStratonovich解の比較。

**第11章 大偏差I: 一般論とSchilderの定理（○、21頁）**
- (a) 大偏差原理（良いレート関数、開集合の下界・閉集合の上界）、縮約原理 [証明]、Varadhanの補題 [方針]。Gärtner–Ellisの定理（正本。統計力学の集団の同値性 PH5 第5章が引用する）[引用]: $\mathbb R^d$ 値の $Z_\varepsilon$ について $\Lambda(\lambda)=\lim_{\varepsilon\to0}\varepsilon\log E[e^{\lambda\cdot Z_\varepsilon/\varepsilon}]$ が $(-\infty,\infty]$ の値として存在し、$0$ が $\{\Lambda<\infty\}$ の内点なら、閉集合の上界が $\Lambda^*(x)=\sup_\lambda\{\lambda\cdot x-\Lambda(\lambda)\}$ で成り立つ。さらに $\Lambda$ が下半連続で本質的に滑らか（有効域の内部で微分可能、境界に近づくと $\vert\nabla\Lambda\vert\to\infty$）なら、$\Lambda^*$ をレート関数とする大偏差原理が成り立つ。独立同分布の和の場合（Cramérの定理）の正本はPR2第11章。Schilderの定理: $\sqrt{\varepsilon}W$ はレート関数 $I(\phi) = \frac12\int_0^T\vert\dot\phi\vert^2 dt$（$\phi \in H^1_0$、それ以外は $\infty$）で大偏差原理を満たす [方針: 下界はCameron–Martinの平行移動、上界は折れ線近似]。
- (e) 大偏差原理は対数漸近しか与えず、前因子は見えない。Gärtner–Ellisの定理で微分可能性を外すと下界が壊れる: $Z_\varepsilon=\pm1$（確率 $\frac12$ ずつ）では $\Lambda(\lambda)=\vert\lambda\vert$ で、$\Lambda^*$ は $[-1,1]$ 上で0だが、$P(\vert Z_\varepsilon\vert<\frac12)=0$ である。(g) $P(\sup_{t\le 1}\sqrt{\varepsilon}W_t \ge 1) = 2(1-\Phi(1/\sqrt{\varepsilon}))$ で $\varepsilon\log P \to -1/2$ の収束が遅いことを確認する。
- (f) 8問。(h) 短縮: Laplaceの方法と変分法（M6）。

**第12章 大偏差II: Freidlin–Wentzell理論と脱出問題（◎は主張部分、28頁）**
- (a) $dX^\varepsilon = b(X^\varepsilon)dt + \sqrt{\varepsilon}\sigma(X^\varepsilon)dW$（係数は有界Lipschitz、$a$ は一様正定値）の大偏差原理、作用汎関数 $I_T(\phi) = \frac12\int_0^T(\dot\phi - b)^\top a^{-1}(\dot\phi - b)\,dt$ [方針: 加法的ノイズは縮約原理、一般は引用]。準ポテンシャル $V(x_0,x) = \inf_{T,\phi}I_T(\phi)$。脱出問題: 安定平衡点 $x_0$ の吸引域内の有界領域 $D$ に対し $\lim\varepsilon\log E\tau^\varepsilon = \min_{\partial D}V(x_0,\cdot)$、脱出位置は最小点に集中 [引用と方針]。勾配系 $b = -\nabla U$、$a = I$ では、$x_0$ の吸引域の閉包に属する $x$（境界上の鞍点を含む）に対し $V(x_0,x) = 2\{U(x)-U(x_0)\}$（閉包の外では一般に $V(x_0,x) \ge 2\{U(x)-U(x_0)\}$ しか言えない。下り坂の費用が0なので、二重井戸 $U=x^4/4-x^2/2$ では $V(-1,1)=2\{U(0)-U(-1)\}=\frac12$ だが、右辺の式は0を与える）[証明: 平方完成 $\vert\dot\phi+\nabla U\vert^2 = \vert\dot\phi-\nabla U\vert^2 + 4\dot\phi\cdot\nabla U$]。非勾配系: Hamilton–Jacobi方程式 $b\cdot\nabla V + \frac12\nabla V^\top a\nabla V = 0$ と分解 $b = -\frac12 a\nabla V + \ell$、$\ell\cdot\nabla V = 0$。決定論的な流れに沿って $\frac{d}{dt}V = -\frac12\nabla V^\top a\nabla V \le 0$。複数のアトラクターがある場合の構成 [引用]。
- (e) 規約: 本章は $\sqrt{\varepsilon}\,\sigma\,dW$ で書き、$V=2\{U(x)-U(x_0)\}$ となる。物理側の $\sqrt{2D}\,dW$ とは $\varepsilon=2D$ で対応し、指数は $V/\varepsilon=\{U(x)-U(x_0)\}/D$ と一致する。$\sqrt{2\varepsilon}\,dW$ と書く文献では係数2の置き場所が変わるので、必ず換算する。非勾配系では最適脱出経路は緩和経路の時間反転でなく、$V$ は滑らかとは限らない。
- (f) 10問。(g) 二重井戸の脱出時間を複数の $\varepsilon$ で測り、$\log E\tau$ の $1/\varepsilon$ に対する傾きを障壁の高さと比べる。小さい $\varepsilon$ では直接法が破綻することも記録する。
- (h) 短縮: 変分法とHamilton–Jacobi方程式。ハミルトニアン $H(x,p) = b\cdot p + \frac12 p^\top a p$ のゼロエネルギー軌道として読めるので、PH4と並行して学ぶと速い。

付録（10頁）: 弱収束と緊密性の要約、正則条件付き確率、記号表。

### 3.3 PR6 Fokker–Planck方程式と拡散過程の解析

**第1章 FP方程式の導出・解の概念・確率流（◎、22頁）**
- (a) 弱形式: 係数が局所有界なら、$X_t$ の法則 $\mu_t$ はすべての $f \in C_c^\infty$ に対し $\frac{d}{dt}\int f\,d\mu_t = \int Lf\,d\mu_t$ を満たす [証明: Itôの公式。$f$ の台がコンパクトなので確率積分は真のマルチンゲール]。$\mu_t$ が $C^{1,2}$ 級の密度 $p$ をもち $a \in C^2$、$b \in C^1$ なら $\partial_t p = L^* p$。保存形 $\partial_t p + \nabla\cdot J = 0$、$J = bp - \frac12\nabla\cdot(ap)$。遷移密度は終点変数についてFP方程式、始点変数について後退方程式を満たす。Kramers–Moyal展開とPawulaの定理 [引用]。
- (c) 1次元の3つの解釈のFP方程式（$\tilde b$ は各解釈でのドリフト）:
$$
\begin{align*}
\text{Itô:}&\quad \partial_t p = -\partial_x(\tilde b p) + \tfrac12\partial_x^2(\sigma^2 p),\\
\text{Stratonovich:}&\quad \partial_t p = -\partial_x(\tilde b p) + \tfrac12\partial_x\{\sigma\,\partial_x(\sigma p)\},\\
\text{反Itô:}&\quad \partial_t p = -\partial_x(\tilde b p) + \tfrac12\partial_x(\sigma^2\partial_x p).
\end{align*}
$$
- (e) 密度が存在しない例（$dX^1 = dW$、$dX^2 = 0$）。$L^* p \ne -b\cdot\nabla p + \frac12 a{:}\nabla^2 p$（係数の微分が入る）。
- (f) 8問。(g) Euler–Maruyama法のヒストグラムと熱核・OU過程のGauss密度の比較。(h) 短縮: 連続の式と発散定理（ベクトル解析）、部分積分による随伴。新概念: 前進方程式は測度に、後退方程式は観測量に作用する。

**第2章 適切性: 古典解・基本解・測度値解（○、24頁）**
- (a) $a$ が有界で一様正定値、係数が有界Hölder連続（$L^*$ を非発散形に書くため $a \in C_b^{2,\alpha}$、$b \in C_b^{1,\alpha}$）なら正の基本解が存在しGauss型評価をもつ [引用。parametrix法の方針]。最大値原理 [証明]。増大度 $\vert u\vert \le Ce^{c\vert x\vert^2}$ の類での一意性 [引用]。質量保存と非爆発の同値 $\int p(t,x)dx = P(\zeta>t)$。測度値解の一意性とマルチンゲール問題の適切性の対応 [引用]。半群論・エネルギー評価による弱解（正本はM7、M6）。
- (e) Tychonoffの非一意解。$dX = X^3dt + dW$ では質量が失われる。regular境界で境界条件を課さないと解は一意でない。
- (f) 8問。(h) 短縮: 熱方程式の理論からの摂動として読む。

**第3章 明示解と変換法（◎、20頁）**
- (a)(c) 熱核、OU過程のMehler核、多次元線形SDEのGauss解（Fourier変換すると1階PDEになり特性曲線法で解ける）[証明]、対数正規分布、Bessel過程・CIR過程の遷移密度 [引用]、鏡像法、ドリフトつきBrown運動の吸収問題、Lamperti変換による拡散係数の定数化。
- (e) 鏡像法は特殊なドリフトでしか使えない。(f) 12問（B中心。既習のFourier/Laplace変換をそのまま使う）。(g) 第15章の数値解法のベンチマーク集として使う。(h) この章は既習数学で最も短縮できる。

**第4章 境界条件とFellerの境界分類（◎、22頁）**
- (a) 吸収 $p = 0$、反射 $J\cdot n = 0$、周期、弾性 $J\cdot n = \kappa p$。随伴関係
$$
\int_\Omega (f L^* p - p L f)\,dx = -\oint_{\partial\Omega} f\,J\cdot n\,dS - \frac12\oint_{\partial\Omega} p\,(a\nabla f)\cdot n\,dS
$$
[証明] より、前進側の $J\cdot n = 0$ には後退側の $(a\nabla f)\cdot n = 0$ が、$p=0$ には $f=0$ が対応する。1次元ではPR5第4章の分類により、境界条件を選ぶ必要があるのはregular境界だけである。exitでは吸収が自動的に起き、entranceとnaturalには内部から到達しない [引用]。
- (d) CIR過程: $2\kappa m<\sigma^2$ のときSDEの解は $0$ で瞬間反射（ゼロ流束）に対応する。変異のないWright–Fisher拡散の両端はexit（固定）。
- (e) 反射境界は一般に $\partial_n p = 0$ ではない（1次元で一致するのは境界で $b = \frac12a'$ のとき。多次元では境界で $b\cdot n = \frac12(\nabla\cdot a)\cdot n$ かつ $n$ が $a$ の固有ベクトルなら一致し、$b\cdot n = 0$ で $a$ が単位行列の定数倍の場合がその典型である）。entrance境界に $p=0$ を課すのは誤り。数値計算で領域を打ち切った人工境界は別問題である。
- (f) 10問。(g) $[0,1]$ 上の反射Brown運動のシミュレーションと余弦級数解の比較。(h) 短縮: Dirichlet・Neumann・Robin条件は既習。新概念: 確率的な意味と随伴性。

**第5章 定常解: ゼロ流束とポテンシャル条件（◎、22頁）**
- (a)(c) 1次元で流束 $J$ が一定の一般解は、$\psi(x) = \exp(\int^x 2b/a\,dy)$ として
$$
p(x) = \frac{\psi(x)}{a(x)}\left\{C - 2J\int^x\frac{dy}{\psi(y)}\right\}, \qquad J=0 \text{ のとき } p_s(x) = \frac{N}{a(x)}\exp\left(\int^x\frac{2b(y)}{a(y)}dy\right).
$$
正規化できなければ定常分布は存在しない（Brown運動、幾何Brown運動）。周期境界では $J \ne 0$ の定常解がある（傾いた周期ポテンシャル、分子モーター）。多次元: $p_s = e^{-\Phi}$ がゼロ流束であるための条件は $\partial_j\Phi = -\{a^{-1}(2b - \nabla\cdot a)\}_j$ が勾配場であること（ポテンシャル条件）。$b = -D\nabla\Phi$、$a = 2DI$（$D$ 定数）でBoltzmann形。
- (d) 乗法的ノイズでの最頻値の条件は $b = \frac12 a'$ であり、決定論的な不動点 $b=0$ とずれる（単峰の $U$ で二峰の $p_s$ が起こりうる）。化学Langevin方程式 $b = k-\delta x$、$a = k+\delta x$ の定常密度は $(k+\delta x)^{4k/\delta-1}e^{-2x}$ に比例し（$x>-k/\delta$、境界は反射）、平均と分散は $k/\delta$ だがPoisson分布ではない。
- (e) 「$p_s \propto e^{-2U/\sigma^2}$」は $\sigma$ が定数のときだけである。$a$ が位置に依存すると $b = -\nabla U$ でもBoltzmann形にならない。
- (f) 12問。(g) 長時間シミュレーションのヒストグラムと公式の照合、最頻値のずれの確認。(h) 短縮: 1階線形ODEの積分因子。

**第6章 可逆性・詳細釣り合い・時間反転（◎、22頁）**
- (a) 定常過程の可逆性 $\Leftrightarrow$ $P_t$ が $L^2(\pi)$ で対称 $\Leftrightarrow$（偶変数のみ、滑らかで一様楕円のとき）$J_s \equiv 0$ $\Leftrightarrow$ $b = \frac12\nabla\cdot a + \frac12 a\nabla\log p_s$ [証明]。このとき $Lf = \frac{1}{2p_s}\nabla\cdot(p_s a\nabla f)$、Dirichlet形式 $\mathcal{E}(f,g) = \frac12\int\nabla f^\top a\nabla g\,d\pi$。偶奇変数（$\epsilon_i = \pm 1$）の一般化詳細釣り合い: $p_s(\epsilon x) = p_s(x)$、$\epsilon_i\epsilon_j a_{ij}(\epsilon x) = a_{ij}(x)$、$\epsilon_i b_i(\epsilon x)p_s(x) = -b_i(x)p_s(x) + \sum_j\partial_j\{a_{ij}(x)p_s(x)\}$。時間反転: $\bar X_t = X_{T-t}$ のドリフトは $\bar b_i = -b_i + p^{-1}\sum_j\partial_j(a_{ij}p)$（$p$ は時刻 $T-t$ の密度）[方針]。エントロピー生成率 $2\int J^\top a^{-1}J/p\,dx \ge 0$（偶変数）。物理的意味の正本はPH7。
- (d) Kramers方程式は上の一般化条件を満たす（検算済み）が、$J_s \ne 0$ である。時間反転の公式はスコアに基づく生成モデル（ML2）の基礎。
- (e) 「平衡 $\Leftrightarrow$ $J_s = 0$」は偶変数のみの場合に限る。
- (f) 10問。(g) 回転つきOU過程で $E[X^1_t X^2_{t+\tau} - X^2_t X^1_{t+\tau}]$ が0でないことを確認する。(h) 短縮: 対称作用素とSturm–Liouville理論。

**第7章 非平衡定常状態と確率流の分解（◎、18頁）**
- (a) $L^* p_s = 0$、$J_s \ne 0$、$\nabla\cdot J_s = 0$。分解 $b = \frac12\nabla\cdot a - \frac12 a\nabla\Phi + u$、$\Phi = -\log p_s$、$u = J_s/p_s$、$\nabla\cdot(u\,p_s) = 0$。$L^2(\pi)$ での分解 $L = L_S + L_A$、$L_S f = \frac{1}{2p_s}\nabla\cdot(p_s a\nabla f)$（対称）、$L_A f = u\cdot\nabla f$（反対称）[証明]。線形系 $dX = AX\,dt + \sigma\,dW$（$A$ の固有値の実部はすべて負、$a$ は正則）は $Aa = aA^\top$ のとき、かつそのときに限り可逆 [証明: $J_s = 0 \Leftrightarrow A\Sigma = -\frac12 a$ とLyapunov方程式]。
- (d) $dX = (-X + \omega RX)dt + \sqrt{2}\,dW$（$R$ は90度回転）: $p_s \propto e^{-\vert x\vert^2/2}$、$J_s = \omega Rx\,p_s$。
- (e) Helmholtz分解 $b = -\nabla U + c$、$\nabla\cdot c = 0$ だけでは $p_s \propto e^{-U/D}$ にならない。必要なのは $\nabla\cdot(c\,e^{-U/D}) = 0$、つまり $\nabla\cdot c = 0$ なら $c\cdot\nabla U = 0$ である。反例: $b = -x + c_0$（定ベクトル）は $p_s$ の中心が $c_0$ にずれる。有限ノイズの $\Phi = -\log p_s$ は準ポテンシャルと一致しない（小ノイズ極限で $-\varepsilon\log p_s^\varepsilon$ が準ポテンシャルに収束するのは条件つき [引用]）。
- (f) 10問。(g) 2次元回転OU過程の流束場の推定、Lyapunov方程式との照合。(h) 短縮: ベクトル解析の分解定理。新概念: 直交性は $p_s$ の重みつきで測る。生物学的解釈の正本はMB3（準ポテンシャルの定義と性質はPR5第12章）。

**第8章 スペクトル理論（○、26頁）**
- (a) 可逆な場合 $-L$ は $L^2(\pi)$ 上の非負自己共役作用素（定義域と自己共役性の議論、対称化の一般論の正本はM7第24章。本章は固有値と固有関数の計算を正本とする）。$L = \Delta - \nabla\Phi\cdot\nabla$ に対し $-e^{-\Phi/2}Le^{\Phi/2} = -\Delta + \frac14\vert\nabla\Phi\vert^2 - \frac12\Delta\Phi$（Schrödinger作用素）[証明]。離散スペクトルのとき $p(t,x\mid x_0) = p_s(x)\sum_n e^{-\lambda_n t}\phi_n(x)\phi_n(x_0)$。スペクトルギャップとPoincaré不等式の同値。
- (d) OU過程（Hermite多項式、$\lambda_n = n\theta$）、CIR過程（Laguerre多項式、$\lambda_n = n\kappa$）、Jacobi拡散、反射Brown運動。二重井戸では最小の正の固有値が遷移率の和に漸近する [引用]。
- (e) スペクトルギャップがない例: Brown運動、$\Phi \sim \vert x\vert^\alpha$（$\alpha<1$）。非可逆な場合は固有値が複素数になり、固有関数展開の完全性は保証されない。
- (f) 12問。(g) 差分化した行列の固有値とHermiteスペクトルの照合。(h) 短縮: 変数分離、調和振動子（PH8と相互参照）。

**第9章 平衡への収束: H定理と関数不等式（○、22頁）**
- (a) 一般のFP方程式（非可逆を含む）で、定常解 $p_s>0$ に対し
$$
\frac{d}{dt}\int p\log\frac{p}{p_s}\,dx = -\frac12\int p\,\Big(\nabla\log\frac{p}{p_s}\Big)^{\!\top} a\,\Big(\nabla\log\frac{p}{p_s}\Big)dx \le 0
$$
[証明: 十分な正則性と遠方での減衰を仮定]。Poincaré不等式 $\Leftrightarrow$ $L^2(\pi)$ での指数収束、対数Sobolev不等式 $\Rightarrow$ 相対エントロピーの指数減衰、Bakry–Émeryの判定（$\nabla^2\Phi \ge \rho I$）[方針]、Pinskerの不等式、有界摂動（Holley–Stroock）[引用]。hypocoercivityによる低減衰系の収束 [引用]。Poincaré不等式の一般論（スペクトルギャップとの同値）の正本はM7第24章で、本章はFP方程式への適用と対数Sobolev不等式を正本とする。
- (e) $L^2(\pi)$ 収束・全変動収束・$W_2$ 収束は別の主張で、定数の規約も文献により異なる。二重井戸（$b=-U'$、$a=2D$）では不等式の定数が $e^{\Delta U/D}$ の程度に悪化する。
- (f) 8問。(g) OU過程でGauss初期分布からの相対エントロピーの減衰を解析解と比べる。確率論的手法（Harris）の正本はPR5第8章。

**第10章 初到達時刻問題（◎、26頁）**
- (a)(c) 生存確率 $S(t,x) = P_x(\tau>t)$ は $\partial_t S = LS$、吸収境界で $S=0$、$S(0,\cdot)=1$。モーメント $LT_1 = -1$、$LT_n = -nT_{n-1}$、分岐確率 $L\pi = 0$。1次元（$l$ で反射、$r$ で吸収）:
$$
T(x) = \int_x^r\frac{dy}{\psi(y)}\int_l^y\frac{2\psi(z)}{a(z)}dz, \qquad \psi(y) = \exp\left(\int^y\frac{2b}{a}\right)
$$
[証明]。$dX = -U'(X)dt + \sqrt{2D}\,dW$（物理側の規約。小ノイズの規約 $\sqrt\varepsilon\,dW$ とは $\varepsilon=2D$ で対応する）で井戸の底 $x_a$ から障壁 $x_b$ を越えた先までの平均時間は、Laplaceの方法で
$$
T \simeq \frac{2\pi}{\sqrt{U''(x_a)\vert U''(x_b)\vert}}\exp\left(\frac{U(x_b)-U(x_a)}{D}\right)
$$
[証明]。多次元のEyring–Kramers公式 [引用]。ドリフトつきBrown運動の到達時刻は逆Gauss分布。指数だけの評価（Freidlin–Wentzell）の正本はPR5第12章、反応速度論としての物理はPH7第6章。生存時間解析との接続（ハザード $-\partial_t\log S$）と拡散過程の準定常分布・主固有値の正本はSV4第5章（有限状態の準定常分布はMB2第2章）。
- (e) 障壁の頂上 $x_b$ ちょうどまでの平均時間は上の半分である。$P(\tau<\infty)=1$ でも $E\tau = \infty$ がありうる（ドリフトなしのBrown運動）。「遷移率 $= 1/T$」は時間スケールの分離があるときの近似である。
- (f) 14問。(g) $U = x^4/4 - x^2/2$ で厳密な二重積分と漸近公式の比（検算では $D = 0.05, 0.03, 0.02$、つまり $\varepsilon=0.1,0.06,0.04$ で 1.107, 1.054, 1.034）、Brown橋補正つきの到達時刻シミュレーション。(h) 短縮: ODEの境界値問題、Green関数、Laplaceの方法。

**第11章 モーメント方程式・閉包・小ノイズ近似（○、18頁）**
- (a) $\frac{d}{dt}E f(X_t) = E\,Lf(X_t)$。ドリフトが2次以上の多項式だとモーメントの階層は閉じない。閉じる場合（線形SDE、多項式拡散）。小ノイズ展開 $X = x(t) + \sqrt{\varepsilon}Y + \cdots$、$Y$ は $\nabla b(x(t))$ を係数とする線形SDE。WKB形 $p \sim K(x)e^{-V(x)/\varepsilon}$ とHamilton–Jacobi方程式。系サイズ展開の正本はMB2。
- (e) Gauss閉包は誤差評価をもたず、負の分散や偽の分岐を生みうる。線形ノイズ近似は双安定系で単峰のGauss分布を返す。
- (f) 8問。(g) $dX = (X - X^3)dt + \sigma\,dW$ でGauss閉包とMonte Carloを比較し、二峰になる $\sigma$ で閉包が破綻することを示す。

**第12章 Kramers方程式・準楕円性・過減衰極限（○、24頁）**
- (a) $\partial_t p = -v\,\partial_x p + \partial_v\{(\gamma v/m + U'(x)/m)p\} + \frac{\gamma k_B T}{m^2}\partial_v^2 p$、定常解 $\propto \exp\{-\beta(mv^2/2 + U)\}$。拡散行列は退化するがHörmander条件により密度は滑らか（PR5第9章）。過減衰極限 [方針: $1/\gamma$ の多重スケール展開と可解条件]、道の意味でのSmoluchowski–Kramers近似 [引用]。摩擦が位置に依存する場合の極限は
$$
dX = \left(-\frac{D(X)}{k_B T}U'(X) + D'(X)\right)dt + \sqrt{2D(X)}\,dW, \qquad D = \frac{k_B T}{\gamma(x)},
$$
で、FP方程式は $\partial_t p = \partial_x\{D(\partial_x p + \beta U' p)\}$、定常解はBoltzmann形（検算済み）。
- (e) 「過減衰極限は $m=0$ とおくだけ」は摩擦が位置に依存すると誤りで、$D'$ の項が落ちる。温度も位置に依存する場合はさらに別の扱いが必要 [要確認]。
- (f) 10問。(g) $\gamma$ を変えた低減衰Langevin方程式で位置の周辺分布がBoltzmann形になることの確認。(h) 短縮: Hamilton力学と相空間（PH4）。物理の正本はPH7。

**第13章 非線形FP方程式とWasserstein勾配流（★、24頁）**
- (a) McKean–Vlasov型 $\partial_t p = \nabla\cdot\{p\nabla(U + W*p)\} + \beta^{-1}\Delta p$（相互作用 $W$ は偶関数）、自由エネルギー $F[p] = \int Up + \frac12\iint W(x-y)p(x)p(y) + \beta^{-1}\int p\log p$ と散逸 $\frac{d}{dt}F = -\int p\,\vert\nabla\frac{\delta F}{\delta p}\vert^2 dx$。$W_2$ 距離、Benamou–Brenierの公式 [引用]、JKOスキーム $p^{k+1} = \operatorname{argmin}_p\{\frac{1}{2\tau}W_2^2(p,p^k) + F[p]\}$ の収束 [引用]、変位凸性と縮小 [方針]。適切性と混沌の伝播の正本はPR7（[[設計書_S7_特殊・発展的SDE]]）。
- (e) 非線形FP方程式は定常解が複数ありうる（Desai–Zwanzigモデルの相転移）ので、線形の場合のエルゴード定理は使えない。$W_2$ 勾配流になるのは勾配型ドリフトかつ定数拡散の場合で、非平衡定常状態をもつ系は該当しない。
- (f) 8問。(g) 粒子系（$N = 10$〜$1000$）での平均の分岐、1次元JKO（分位点関数の $L^2$ 距離）とOU過程の厳密解の比較。(h) 短縮: 有限次元の勾配流と陰的Euler法。

**第14章 経路積分とOnsager–Machlup汎関数（★、14頁）**
- (a) 加法的ノイズ $dX = b\,dt + \sqrt{\varepsilon}\,dW$ の管確率の漸近を与える汎関数は $\frac{1}{2\varepsilon}\int\vert\dot\phi - b(\phi)\vert^2 dt + \frac12\int\nabla\cdot b(\phi)\,dt$ [引用]。Girsanov密度のItô積分をStratonovich積分に直すと $-\frac12\int\nabla\cdot b\,dt$ が現れることとの整合 [証明]。離散化の評価点 $\alpha$ により形式的な作用は $\alpha\int\nabla\cdot b\,dt$ だけ変わるが、表す測度は同じである。
- (e) 道空間にLebesgue測度はなく「道の密度」は存在しない。最確経路は有限ノイズ（Onsager–Machlup）と小ノイズ極限（Freidlin–Wentzell）で異なる。乗法的ノイズでは追加項が生じ、文献間の規約の違いが大きい [要確認] ので、厳密な主張はGirsanovの定理と大偏差原理に基づいて書く。
- (f) 6問。(h) 短縮: Lagrange形式（PH4）と量子力学の経路積分（PH8）。

**第15章 数値解法（◎、28頁）**
- (a) 流束形の有限体積法（質量保存は構成から従う）。陽解法の安定条件は、ドリフトがない場合 $\Delta t \le h^2/a_{\max}$（1次元）で、ドリフトが強いとさらに厳しくなる（下のScharfetter–Gummel流束では $\frac{D\Delta t}{h^2}\max_i\{B(\Delta\Phi_i)+B(-\Delta\Phi_{i-1})\} \le 1$ なら非負性と安定性が保たれる）。中心差分はセルPéclet数 $\vert b\vert h/(a/2) > 2$ で非負性を失う。Scharfetter–Gummel流束
$$
J_{i+1/2} = \frac{D}{h}\{B(\Delta\Phi_i)\,p_i - B(-\Delta\Phi_i)\,p_{i+1}\}, \qquad B(z) = \frac{z}{e^z - 1},\ \ \Delta\Phi_i = \Phi_{i+1}-\Phi_i,
$$
（流束の規約は $J = -D(\partial_x p + p\,\partial_x\Phi)$、つまり $b = -D\,\partial_x\Phi$）は $p_i \propto e^{-\Phi_i}$ で厳密に0になる（$B(z)/B(-z) = e^{-z}$）。Chang–Cooper法は同じ指数適合の差分表現である。陰解法とM行列による無条件の非負性、Crank–Nicolson法の非負性の喪失、スペクトル法（Hermite、Fourier）、有限要素法（移流優位では安定化が必要）、粒子法（Euler–Maruyama法 $+$ 密度推定）。
- 検証項目: 質量保存、非負性、離散定常解と第5章の公式の一致、第3章の明示解に対する収束次数、第10章の平均初到達時刻、第8章の固有値。境界処理（反射は境界面の流束を0に、吸収はセル値を0に）。
- (e) 検算では、粗い格子（$\max\vert\Delta\Phi\vert \approx 23$）でもScharfetter–Gummel流束はBoltzmann分布で $10^{-15}$ まで0、中心差分の流束は0にならず、陽解法の時間発展で最小値 $-0.19$ の負の密度が生じた（$x=1.5$ の1セルに質量1を置いた初期値、$h=0.1$、初期の密度の最大値は10。時間刻みを1/10にしても値は変わらず、空間離散化に由来する）。
- (f) 10問（実装）。(g) 上の検証項目一式。高次元（$d \ge 4$ 程度）では格子法が使えないので粒子法・低ランク近似・ニューラルネットによる近似に委ねる（ML2）。尤度計算への応用はPR9。

付録（8頁）: 特殊関数の公式、記号対応表（既存ノートの $a, b^2$ と本書の $b, a$）。

## 4. 執筆時の数学的落とし穴

各項目は「誤りやすい主張 → 正しい主張 → 理由・反例」の順に書く。章を書く前に該当項目を確認し、書いた後にもう一度照合すること。

**PR4に関するもの**

1. 誤: 確率積分 $\int H\,dW$ はマルチンゲールである。正: $E\int_0^T H^2 ds<\infty$ ならマルチンゲール、$\int_0^T H^2 ds<\infty$ a.s. だけなら局所マルチンゲール。理由: $dX = -X^2 dW$（$X = 1/\vert B\vert$、3次元）はドリフトがないが $E[X_t] = \operatorname{erf}(1/\sqrt{2t})$ は減少する。「ドリフト項がないから期待値は一定」と書かない。
2. 誤: $\sum(\Delta W_i)^2 \to T$ は概収束する。正: 一般の分割列では $L^2$ 収束（確率収束）。概収束には分割列の条件が要る。
3. 誤: Stratonovich型からItô型への補正は $\frac12\sum_j\sigma_{ij}\partial_i\sigma_{ij}$。正: $b_i = \tilde b_i + \frac12\sum_{j,k}\sigma_{kj}\partial_k\sigma_{ij}$。理由: 微分する変数の添字 $k$ は $\sigma$ の行の添字と縮約する。逆向きの変換は符号が負になる。$L = V_0 + \frac12\sum_k V_k^2$ の展開で検算できる（検算済み）。
4. 誤: $M_t^2 - t$ がマルチンゲールなら $M$ はBrown運動。正: 連続性が必要。反例は補償Poisson過程 $N_t - t$。同様に、マルチンゲール表現定理は「$W$ の生成するフィルトレーション」に限る。
5. 誤: 行列係数の線形SDE $dX = AX\,dt + BX\,dW$ の解は $\exp\{(A - \frac12 B^2)t + BW_t\}X_0$。正: $AB = BA$ のときに限る。
6. 誤: Euler–Maruyama法は1次精度。正: 強1/2次・弱1次（加法的ノイズで $b$ が十分滑らかなら強1次）。Milstein法は強1次だが、多次元の非可換ノイズではLévy面積の近似が必要。
7. 誤: 高次化のためHeun法（修正Euler法）を使えばItô型SDEの精度が上がる。正: ノイズ項にHeun法を使うとStratonovich型の解に収束する。検算: $dX = XdW$、$T=1$ でHeun法の平均は $1.643 \pm 0.007$（$e^{1/2} = 1.649$）、Itô解の平均は1。
8. 誤: $h \to 0$ でEuler–Maruyama法のモーメントは真の値に収束する。正: 係数が超線形に増大すると $E\vert Y^N_N\vert^p \to \infty$ となりうる。確率収束はする。多項式型の反応項をもつモデルの数値実験ではtamed Euler法か陰解法を使い、この点を本文に明記する。
9. 誤: 概収束で0に向かうなら平均も0に向かう。正: $dX = \mu X dt + \sigma X dW$ は $0<\mu<\sigma^2/2$ で $X_t \to 0$ a.s. だが $E[X_t] = X_0e^{\mu t} \to \infty$。

**PR5に関するもの**

10. 誤: 一意性は1種類である／Lipschitz条件がないと解は一意でない。正: 道ごとの一意性と法則の一意性を区別する（Tanakaの例）。Lipschitz条件は十分条件で、1次元ではHölder 1/2の拡散係数でも道ごとの一意性が成り立つ。
11. 誤: Girsanovの定理は任意の $\theta$ で使える／拡散係数も変えられる。正: $Z$ が真のマルチンゲールであることが必要（Novikov条件などで確認）。変えられるのはドリフトだけで、$\sigma$ が異なる法則は互いに特異。符号: $Z = \mathcal{E}(\int\theta\,dW)$ のとき新しいBrown運動は $W_t - \int_0^t\theta_s ds$。
12. 誤: PDEの解は常にFeynman–Kacの期待値で表される。正: 増大条件のもとでの検証定理である。$E\exp(\lambda\int_0^T W^2 ds)$ は $\sqrt{2\lambda}\,T \ge \pi/2$ で発散する。
13. 誤: Hörmander条件はItô型のドリフト $b$ で判定する／準楕円なら一意エルゴード的。正: Stratonovich型の $V_0 = b - \frac12\sum_k(V_k\cdot\nabla)V_k$ を使う。密度の滑らかさ、既約性、不変測度の存在は別々に示す。
14. 誤: 不変測度があれば指数収束する。正: 存在（緊密性）、一意性（既約性）、収束率（Lyapunov条件と小集合条件、またはPoincaré不等式）は別の主張。裾の重い定常分布では劣指数的収束になる。
15. 誤: 準ポテンシャルは $U(x) - U(x_0)$。正: 勾配系で $x$ が $x_0$ の吸引域の閉包（境界上の鞍点を含む）にあるとき、ノイズが $\sqrt{\varepsilon}\,dW$、$a = I$ なら $V=2\{U(x)-U(x_0)\}$。$\sqrt{2D}\,dW$ と書く章では $\varepsilon=2D$ と換算し、$e^{V/\varepsilon}=e^{\{U(x)-U(x_0)\}/D}$ となる。どちらの規約かを章の冒頭で宣言する。大偏差原理は対数漸近のみを与え、前因子は別の議論による。
16. 誤: 速度測度の密度は $1/(a s')$。正: 本シリーズでは $2/(a s')$ とし $L = \frac{d}{d\mathfrak m}\frac{d}{ds}$。文献を引用するときは規約を確認する。CIR過程の境界は $2\kappa m \ge \sigma^2$（等号を含む）で到達不能。

**PR6に関するもの**

17. 誤: 定常解は $p_s \propto e^{-2U/\sigma^2}$。正: 1次元ゼロ流束で $p_s \propto \frac{1}{a}\exp(\int 2b/a)$。$a$ が定数のときだけ前者に一致する。正規化できない場合は定常分布が存在しない。最頻値は $b = a'/2$ の解であり $b=0$ の解ではない。
18. 誤: $b = -\nabla U + c$、$\nabla\cdot c = 0$ なら $p_s \propto e^{-U/D}$。正: $\nabla\cdot(c\,e^{-U/D}) = 0$ が必要。これを満たさない非勾配系では $-\log p_s$、準ポテンシャル、$U$ は互いに異なる3つの関数である。
19. 誤: 平衡状態では確率流が0。正: 偶変数だけの系に限る。Kramers方程式の平衡分布では $J_x = v\,p_s \ne 0$ で、一般化詳細釣り合いが成り立つ。
20. 誤: 反射境界は $\partial_n p = 0$。正: $J\cdot n = 0$。後退方程式側は $(a\nabla u)\cdot n = 0$。また、境界条件を課すのはregular境界だけである。
21. 誤: $L^* p = -b\cdot\nabla p + \frac12 a{:}\nabla^2 p$。正: $L^* p = -\nabla\cdot(bp) + \frac12\sum_{i,j}\partial_i\partial_j(a_{ij}p)$。遷移密度 $p(t,x\mid x_0)$ は $x$ について前進方程式、$x_0$ について後退方程式を満たす。
22. 誤: FP方程式の解は常に固有関数展開できる。正: 可逆（$L^2(\pi)$ で自己共役）かつ離散スペクトルの場合。非可逆系では固有値は複素数で完全性は保証されない。スペクトルギャップはポテンシャルの増大度に依存する。
23. 誤: 障壁越えの平均時間は $\frac{\pi}{\sqrt{U''(x_a)\vert U''(x_b)\vert}}e^{\Delta U/D}$（$\sqrt{2D}\,dW$ の規約）。正: これは頂上ちょうどまでの時間で、越えた先までは2倍（第10章の式）。検算で比が1と1/2に近づくことを確認済み。
24. 誤: 位置依存の摩擦をもつ系の過減衰極限は $dX = -(D/k_BT)U'dt + \sqrt{2D}\,dW$（Itô型）。正: ドリフトに $D'(X)$ が加わる。加えないと定常解がBoltzmann形にならない（検算済み: 流束に $-D'p$ が残る）。
25. 誤: 経路の確率密度は $\exp(-\frac{1}{2\varepsilon}\int\vert\dot x - b\vert^2 dt)$。正: 道空間に基準となるLebesgue測度はなく、形式的な作用は離散化の規約に依存する。厳密な主張はGirsanov密度（Wiener測度に対する密度）、管確率の漸近、大偏差原理のいずれかとして書く。
26. 誤: モーメント閉包や線形ノイズ近似は小ノイズなら常に良い。正: 有限時間・単一の吸引域・分岐点から離れた場合に限る。双安定系の定常分布には使えない。
27. 誤: FP方程式は中心差分とCrank–Nicolson法で解けばよい。正: 移流優位（セルPéclet数 $>2$）で負の密度が出る。流束形で質量を保存し、指数適合（Scharfetter–Gummel、Chang–Cooper）で非負性と離散定常解を保つ。到達時刻のシミュレーションは離散監視のバイアス $O(\sqrt{h})$ を補正する。
28. 誤: 既存ノートの記号をそのまま使う。正: 既存ノート「フォッカープランク方程式調査_1021」はドリフトを $a$、拡散を $b^2$ と書くが、本シリーズはドリフト $b$、拡散行列 $a = \sigma\sigma^\top$ で、文字が入れ替わっている。対応表を各冊の冒頭に置く。

## 5. 参考文献

書誌は記憶に基づく。版・年は執筆時に現物または出版社の情報で確認すること。「要確認」は書誌の細部に確信がないもの。

**全体・PR4**
- B. Øksendal, *Stochastic Differential Equations*, 6th ed., Springer, 2003.（PR4第2〜8章の水準の目安）
- I. Karatzas, S. E. Shreve, *Brownian Motion and Stochastic Calculus*, 2nd ed., Springer, 1991.（PR4第2〜6章、PR5第1・4・5章）
- D. Revuz, M. Yor, *Continuous Martingales and Brownian Motion*, 3rd ed., Springer, 1999.（PR4第4章、PR5第1・4章）
- J.-F. Le Gall, *Brownian Motion, Martingales, and Stochastic Calculus*, Springer, 2016.（PR4第2〜4章、PR5第5章）
- 舟木直久『確率微分方程式』岩波書店（PR4全般）。長井英生『確率微分方程式』共立出版（PR4、PR5第6章）。渡辺信三『確率微分方程式』産業図書（PR5第1章）。いずれも刊行年は要確認。
- P. E. Kloeden, E. Platen, *Numerical Solution of Stochastic Differential Equations*, Springer, 1992.（PR4第9〜10章）
- D. J. Higham, "An algorithmic introduction to numerical simulation of stochastic differential equations", *SIAM Review* 43, 2001.（PR4第9章）
- M. Hutzenthaler, A. Jentzen, P. E. Kloeden, "Strong and weak divergence in finite time of Euler's method for stochastic differential equations with non-globally Lipschitz continuous coefficients", *Proc. R. Soc. A* 467, 2011.／同著者, "Strong convergence of an explicit numerical method for SDEs with nonglobally Lipschitz continuous coefficients", *Ann. Appl. Probab.* 22, 2012.（PR4第10章）
- M. B. Giles, "Multilevel Monte Carlo path simulation", *Operations Research* 56, 2008.（PR4第11章）
- A. Beskos, G. O. Roberts, "Exact simulation of diffusions", *Ann. Appl. Probab.* 15, 2005.（PR4第11章）

**PR5**
- N. Ikeda, S. Watanabe, *Stochastic Differential Equations and Diffusion Processes*, 2nd ed., North-Holland/Kodansha, 1989.（第1・4・6・9・10章）
- D. W. Stroock, S. R. S. Varadhan, *Multidimensional Diffusion Processes*, Springer, 1979.（第2章）
- L. C. G. Rogers, D. Williams, *Diffusions, Markov Processes and Martingales*, Vol. 2, Cambridge University Press, 2000.（第1・3・4章）
- T. Yamada, S. Watanabe, "On the uniqueness of solutions of stochastic differential equations", *J. Math. Kyoto Univ.* 11, 1971.（第1章）
- S. Karlin, H. M. Taylor, *A Second Course in Stochastic Processes*, Academic Press, 1981.（第4章、PR6第4・10章）
- R. Khasminskii, *Stochastic Stability of Differential Equations*, 2nd ed., Springer, 2012.（第7・8章、PR4第6章）
- M. Hairer, J. C. Mattingly, "Yet another look at Harris' ergodic theorem for Markov chains", in *Seminar on Stochastic Analysis, Random Fields and Applications VI*, Birkhäuser, 2011.（第8章）
- D. Nualart, *The Malliavin Calculus and Related Topics*, 2nd ed., Springer, 2006.／M. Hairer, "On Malliavin's proof of Hörmander's theorem", *Bull. Sci. Math.* 135, 2011.（第9章）
- A. Dembo, O. Zeitouni, *Large Deviations Techniques and Applications*, 2nd ed., Springer, 1998.（第11・12章）
- M. I. Freidlin, A. D. Wentzell, *Random Perturbations of Dynamical Systems*, 3rd ed., Springer, 2012.（第12章）
- A. S. Cherny の法則の一意性と道ごとの一意性に関する論文（*Theory Probab. Appl.*、2001年頃、要確認）。A. K. Zvonkin（1974）、A. Yu. Veretennikov（1981頃）の強解に関する論文（要確認）。（第1章）

**PR6**
- H. Risken, *The Fokker–Planck Equation*, 2nd ed., Springer, 1989.（第1・3・5・6・8・10・12章）
- C. W. Gardiner, *Stochastic Methods*, 4th ed., Springer, 2009.（第1・4〜7・10・11章）
- G. A. Pavliotis, *Stochastic Processes and Applications: Diffusion Processes, the Fokker–Planck and Langevin Equations*, Springer, 2014.（第1・5〜9・12章。全体の水準の目安）
- A. Friedman, *Partial Differential Equations of Parabolic Type*, Prentice-Hall, 1964.（第2章）
- V. I. Bogachev, N. V. Krylov, M. Röckner, S. V. Shaposhnikov, *Fokker–Planck–Kolmogorov Equations*, AMS, 2015.（第2章）
- D. Bakry, I. Gentil, M. Ledoux, *Analysis and Geometry of Markov Diffusion Operators*, Springer, 2014.（第8・9章）
- C. Villani, *Hypocoercivity*, Mem. Amer. Math. Soc., 2009.（第9・12章）
- U. G. Haussmann, E. Pardoux, "Time reversal of diffusions", *Ann. Probab.* 14, 1986.（第6章）
- A. Bovier, F. den Hollander, *Metastability: A Potential-Theoretic Approach*, Springer, 2015.／N. Berglund, "Kramers' law: validity, derivations and generalisations", *Markov Process. Related Fields* 19, 2013.／P. Hänggi, P. Talkner, M. Borkovec, "Reaction-rate theory: fifty years after Kramers", *Rev. Mod. Phys.* 62, 1990.（第10章）
- S. Hottovy, A. McDaniel, G. Volpe, J. Wehr, "The Smoluchowski–Kramers limit of stochastic differential equations with arbitrary state-dependent friction", *Comm. Math. Phys.* 336, 2015.（第12章）
- R. Jordan, D. Kinderlehrer, F. Otto, "The variational formulation of the Fokker–Planck equation", *SIAM J. Math. Anal.* 29, 1998.／F. Santambrogio, *Optimal Transport for Applied Mathematicians*, Birkhäuser, 2015.（第13章）
- D. Dürr, A. Bach, "The Onsager–Machlup function as Lagrangian for the most probable path of a diffusion process", *Comm. Math. Phys.* 60, 1978.（第14章）
- J. S. Chang, G. Cooper, "A practical difference scheme for Fokker–Planck equations", *J. Comput. Phys.* 6, 1970.／D. L. Scharfetter, H. K. Gummel, "Large-signal analysis of a silicon Read diode oscillator", *IEEE Trans. Electron Devices* 16, 1969.（第15章）
- R. Kupferman, G. A. Pavliotis, A. M. Stuart, "Itô versus Stratonovich white-noise limits for systems with inertia and colored multiplicative noise", *Phys. Rev. E* 70, 2004.（PR5第10章、PR6第12章）

## 6. 依存関係と正本割当

**前提と後続**: PR1 → PR2 → PR3 → PR4 → PR5、PR4（第8章まで）$+$ M6 → PR6前半（第4章からはPR5第4章も前提）、PR5第4・8・12章 $+$ M7 → PR6後半。後続はPR7（特殊なSDE。[[設計書_S7_特殊・発展的SDE]]）、PR8（SPDE。[[設計書_S8_SPDE]]）、PR9（統計的推測）、MB2、MB3、SV4、ML2（拡散モデル）。PH7前半（第1〜4・6章）とPR6の計算編は並行して読み、どちらも相手の必須の前提にしない。

**正本の所在**（同じ証明を2か所に書かない。正本以外では主張とリンクだけを書く）

| 概念 | 正本 | 他の冊での扱い |
|---|---|---|
| Brown運動、連続時間マルチンゲール、停止時刻、局所マルチンゲール、二次変分 | PR3 | PR4は付録に使用事項の一覧のみ |
| Itô積分、連続局所マルチンゲール（連続セミマルチンゲール）に対する確率積分、Itôの公式 | PR4第2・3章 | 他はすべて参照。ジャンプのあるセミマルチンゲールに対する積分はPR7 |
| Lévyの特徴づけ、時間変更、BDG不等式、表現定理 | PR4第4章 | 他はすべて参照 |
| 連続版マルチンゲール中心極限定理、安定収束 | PR3第12章（主張と定義） | PR4第4章は時間変更による証明、PR5第8章はエルゴード的な加法的汎関数への適用、PR9第3章はStudentize |
| Wong–Zakaiの定理 | PR5第10章 | PR4第5章は主張のみ、PH7は物理的な意味 |
| 過減衰極限（Smoluchowski–Kramers近似） | PR6第12章 | PH7は物理的導出、平均化・均質化の一般論はPR7 |
| Gärtner–Ellisの定理 | PR5第11章 | PH5は集団の同値性への適用、Cramérの定理はPR2第11章 |
| Doobのh変換 | PR5第6章 | PR7はSchrödinger橋への適用 |
| Itô型とStratonovich型の変換（数学） | PR4第5章 | PR6第1章はFP方程式の形だけ、PH7は解釈の物理的な選び方 |
| 強解の存在一意性、非爆発 | PR4第6章 | PR5第1章は弱解・一意性の概念、PR5第4章は爆発判定 |
| 半群・生成作用素（拡散過程に固有の部分）、後退方程式 | PR5第3章 | 抽象論（Hille–Yosida、自己共役性、Sobolev空間）はM7 |
| マルチンゲール問題 | PR5第2章 | PR6第2章は一意性との対応を引用 |
| 境界分類（尺度関数・速度測度） | PR5第4章 | PR6第4章は境界条件への翻訳 |
| Girsanovの定理、尤度比 | PR5第5章 | PR9は統計的利用 |
| FP方程式の導出、確率流、定常解、詳細釣り合い、時間反転 | PR6第1・5〜7章 | PR4第8章は予告、PH7は熱力学的解釈 |
| エルゴード性（確率論的手法） | PR5第8章 | 関数不等式による収束はPR6第9章。離散時間のMCMCの収束はPR3第5章 |
| FP作用素の対称化、Poincaré不等式の一般論 | M7第24章 | 固有値・固有関数の計算はPR6第8章、FP方程式の平衡への収束と対数Sobolev不等式はPR6第9章、PH8は対応表のみ |
| 大偏差（拡散過程の道）、準ポテンシャル | PR5第11〜12章 | ジャンプ過程の大偏差はMB2第10章、平均初到達時刻と前因子はPR6第10章、反応速度論の物理はPH7、地形の生物学的解釈はMB3 |
| Langevin方程式、揺動散逸関係、Einsteinの関係式、確率熱力学 | PH7 | PR6第12章は方程式の解析のみ |
| SDEの数値解法／FP方程式の数値解法 | PR4第9〜11章／PR6第15章 | SIMは実装の雛形と再現性の規約 |
| 反射SDE（Skorokhod問題）、McKean–Vlasov方程式の適切性、ジャンプSDE | PR7 | PR6第4・13章は解析側のみ |
| 化学マスター方程式、系サイズ展開 | MB2 | PR6第11章は一般の小ノイズ展開 |
| 初到達時刻と生存時間解析 | SV4 | PR6第10章は確率論・PDE側 |

**先行執筆ノートの吸収先**（各冊の章が書かれるまでは先行ノートが正本。章の執筆時に証明を章へ移し、ノートには主張と章へのリンクを残して概観ノートとして存続させる）

| 先行ノート | 吸収先 |
|---|---|
| SDE・生成作用素・半群・Fokker–Planck方程式・マルチンゲールの接続 | §2 → PR4第8章・PR6第1章、§3 → PR5第2章、§4 → PR5第3章（抽象論はM7）、§5・§10 → PR5第6章・PR6第4章、§6 → PR6第1〜2章、§7・§11 → PR6第6〜7章、§8 → PR6第9章、§9 → PR6第8章、§12 → PR7、§13の反例集 → TPC |
| エルゴード性・定常分布への収束・関数不等式 | §2〜5・§8 → PR5第8章、§6 → PR6第9章、§7 → PR6第12章、§9 → 9.1はPR9、9.2（MCMC）はPR3第5章、9.3はPH7、9.4（準定常分布）はSV4、§10 → TPC |
| 大偏差原理・Freidlin–Wentzell理論・準ポテンシャルと遷移率 | §1〜2 → PR5第11章、§3〜5 → PR5第12章、§6 → PR6第10章（物理はPH7）、§7 → SIM、§8 → MB2、§9 → MB3 |
| 代表的SDEカタログ | 独立の参照ノートとして存続（比較表の正本）。§2 → PR4第7章・PR6第3章、§3〜4 → PR5第4章・PR6第5・8章、§5 → MB1・MB2、§6 → PH7・PR6第12章 |

## 7. 既存教材との重複・補完関係

2026-12-23時点で `13_確率解析/確率微分方程式・フォッカープランク方程式/` を確認した結果を記す。

- **フォッカープランク方程式調査_1021.md（本文を確認）**: 1次元FP方程式を、ドリフト $a(x,t)$、拡散 $b^2(x,t)$ の記号で、力学側と確率論側の2つの視点から項ごとに説明し、遺伝子発現（$a = k-\gamma x$、$b^2 = k+\gamma x$）とキネシン（定数係数）の2例を挙げている。導出・境界条件・定常解・多次元は扱っていない。PR6第1章（導出）、第3章（例2は定数ドリフトのBrown運動で、ノートの「平均 $at$、分散 $b^2t$ の正規分布」は正しい）、第5章（例1の定常密度）がこれを補完する。気づいた点（報告のみ。修正はしていない）: (i) 記号が本シリーズと入れ替わっている。(ii) 例1（$\gamma$ はノートの記号で、本シリーズの分解速度 $\delta$ にあたる）は出生死滅過程の拡散近似であり、厳密な定常分布はPoisson分布、拡散近似の定常密度は台が $x>-k/\gamma$ に及ぶ別の分布である（平均と分散は $k/\gamma$ で一致）。この区別がノートには書かれていない。(iii) 「$a\,p$ が確率流」は移流部分のみを指し、全確率流はノートの記号で $a\,p - \frac12\partial_x(b^2 p)$ である。(iv) frontmatterがなく、H1が2つある。
- **確率微分方程式_勉強ノート.md**: 94バイトで、実質的に空である（サイズのみ確認）。PR4〜PR6と競合する内容はない。
- **先行執筆の4ノート**: いずれも本文まで書かれている。第6節の表の節番号は、現在の4ノートの見出しと一致する（2026-12-24に照合）。
- **同フォルダの他のノート**（SDEの応用索引、特殊な確率微分方程式の体系1・2、SPDE入門_核心導出）と、`確率論・確率過程論/`、`測度論・ルベーグ積分/` のノートは、担当範囲外のため内容を読んでいない。PR3との接続は設計書S1と照合した（第9節の2）。

## 8. 作成順序・優先順位と章別執筆指示

**優先順位の根拠**: 研究直結度（潜在確率過程の推定、FP方程式、細胞運命の地形）を第一、前提関係を第二とする。入試での出題の事実は設計書 R6 を正本とし、本3冊の順序には使わない。

| 段階 | 執筆対象 | 目的 |
|---|---|---|
| 1 | PR4 第1〜3章、第5〜9章 | Itô解析の道具とシミュレーションの基礎 |
| 2 | PR6 第1・3章 → PR5 第4章 → PR6 第4〜7・10・15章（第6章の前に PR3 第13章） | FP方程式・定常解・境界・初到達・数値解法（高速ルートの核） |
| 3 | PR4 第4章 → PR5 第1・3・5・6・11・12・8章 | Lévyの特徴づけ、測度変換とPDE表現、一意性・Markov性・エルゴード性・大偏差 |
| 4 | PR4 第10・11章、PR5 第2章、PR6 第2・8・9・11章 | 完全ルートの補完 |
| 5 | PR5 第7・9・10章、PR6 第12〜14章 | 発展（M7の該当章の後） |

段階3で PR4 第4章を先に置くのは、PR5 第1章（Tanakaの例）と第5章（Girsanovの定理）の証明がLévyの特徴づけを使うためである。PR5 第12章は第11章（Schilderの定理）を、PR6 第12章は PR5 第9章（Hörmanderの定理の主張）を使う。全体の波では、段階1・2が波2、段階3・4が波3、段階5が波4にあたる（[[全体カリキュラム統合設計]] §5.2、D26）。

**全章共通の受入基準**
1. すべての定理に仮定と [証明]・[方針]・[引用] の区別がある。[方針]・[引用] の定理を独自に「完全証明」しようとしていない。
2. 反例が2つ以上あり、外した仮定と壊れる結論が明記され、計算が追える。
3. 数値実験が第3.0節の規約（シード、信頼区間、失敗条件）に従い、スクリプトと出力の要約が残っている。
4. 第4節の該当項目と照合した記録がある。
5. 記号が共通記法に従い、他の冊を正本とする内容を重複して証明していない。
6. 文献は実在を確認したものだけで、教科書本文の転載がない。

**章別の追加基準（主なもの）**

| 章 | 追加の受入基準 |
|---|---|
| PR4第2章 | $\mathcal{L}^2$ と $\mathcal{L}^2_{\mathrm{loc}}$ を区別し、狭義局所マルチンゲールの例を数値で示す。連続局所マルチンゲールに対する積分の節があり、第4・5章の証明がその節を引用している |
| PR4第5章 | 多次元の変換公式を生成作用素の展開で検算する |
| PR4第6章 | 定理1の証明で $\sup$ と期待値の順序を正しく扱う。Khasminskiiの判定を二重井戸に適用する |
| PR4第9〜10章 | 強・弱の次数を実験で再現する。Heun法と超線形係数の注意を本文に書く |
| PR5第1章 | Tanakaの例の3つの主張（弱解の存在、法則の一意性、強解の非存在）を分けて証明する |
| PR5第4章 | CIR過程・Wright–Fisher拡散・Bessel過程の境界を $\Sigma$、$N$ の計算で分類した表を載せる |
| PR5第5章 | $Z$ がマルチンゲールでない例と、$\sigma$ が異なる場合の特異性を書く |
| PR5第12章 | ノイズの規約を冒頭で宣言し、勾配系の準ポテンシャルを証明つきで導く |
| PR6第5章 | Boltzmann形にならない例を2つ以上（乗法的ノイズ、非勾配系）示す |
| PR6第6〜7章 | Kramers方程式で一般化詳細釣り合いを検算し、$J_s \ne 0$ を明記する |
| PR6第10章 | 二重積分の数値計算と漸近公式の比を複数の $D$ で示し、頂上までの時間との係数2を区別する |
| PR6第15章 | 質量保存・非負性・離散定常解の3点を、指数適合と中心差分の両方で比較する |

## 9. 未決事項・ユーザー確認事項

1. **保存形式**: 3冊を `13_確率解析/確率微分方程式・フォッカープランク方程式/` の下に冊ごとのサブフォルダ（例: `PR4_Itô解析とSDE基礎/第01章_….md`）で1章1ファイルとする案でよいか。
2. **PR3との接続**（解消済み）: 連続局所マルチンゲールの二次変分 $[M]$ はPR3第12章、$C[0,1]$ 上の弱収束・緊密性はPR3第10章、Polish空間でのProkhorovの定理はPR2第7章が扱う。PR5第2章で使う $C([0,\infty);\mathbb{R}^d)$ への拡張（各 $[0,T]$ への制限の緊密性に帰着する）だけを、PR5付録に1〜2頁で補う。
3. **PR6の分冊**: 約340頁・15章と大きい。IDはPR6のまま「計算編（第1・3〜7・10・15章、約180頁）」と「発展編」の2部構成にする（計算編の範囲は横断レビュー O-6 で確定）。別IDへの分冊が必要か。
4. **★の章の要否**: Malliavin解析（PR5第9章）とWasserstein勾配流・経路積分（PR6第13〜14章）は、研究で使う見込みがなければ後回しにできる。
5. **数値実験の言語**: Python（NumPy・SciPy）を前提にしたが、RやJuliaを使う希望があるか。
6. **ノイズ強度の規約**（決定済み。D18）: 小ノイズの理論は $dX=b\,dt+\sqrt{\varepsilon}\,\sigma\,dW$、物理側は $\sqrt{2D}$ と $\sqrt{2\gamma k_BT}$ で書き、$\varepsilon=2D$ で換算する。$\sqrt{2\varepsilon}$ は使わない。PR6第10章は $D$ で書く。
7. **既存ノートの扱い**: 「フォッカープランク方程式調査_1021」は記号を変えずに残し、対応表への注記だけを加える方針でよいか（第7節の気づいた点を修正するかどうかも含む）。
8. **時間依存係数**: 既存ノートは $a(x,t)$ と書いている。本設計は時間に依存しない係数を既定とした。時間依存（細胞周期や外部刺激による速度定数の変化）を独立の節として扱う必要があるか。

## 付録: 検算記録と未検証事項

**検算したもの**（スクリプト2本。`検算スクリプト/s2_check_sym.py` と `検算スクリプト/s2_check_num.py`）

- 記号計算（SymPy）: 多次元のItô–Stratonovich変換公式、$L = \frac{d}{d\mathfrak m}\frac{d}{ds}$、基底状態変換によるSchrödinger作用素、Kramers方程式の定常性と一般化詳細釣り合い、位置依存拡散でのBoltzmann定常解（$D'$ の項が必要なこと）、h変換の生成作用素、化学Langevin方程式の定常密度とその平均・分散、Stratonovich型・反Itô型のFP方程式、$1/\vert B\vert$ のドリフトが0であること。すべて一致した。
- 数値計算（シード 20261223）: Kramersの漸近公式と厳密な二重積分の比（1.107、1.054、1.034。頂上までは0.549、0.527、0.517）、Scharfetter–Gummel流束の離散定常解と非負性・質量保存（中心差分では負の密度が発生）、幾何Brown運動でのEuler–Maruyama法の強次数0.48・弱次数0.98とMilstein法の強次数0.94、Heun法の平均 $1.643 \pm 0.007$、$E[1/\vert B_t\vert]$ と誤差関数の公式の一致、平均二乗安定性の係数。

**未検証・要確認のもの**

- Hutzenthaler–Jentzen–Kloedenの発散定理とtamed Euler法の収束定理の正確な仮定。
- Stroock–Varadhanの一意性定理で連続性を外した場合の反例（次元と出典）。
- Cherny、Zvonkin、Veretennikovの結果の正確な主張と書誌。和書3点の刊行年。
- exit境界で境界条件が不要であることの、FP方程式側での正確な定式化。
- $-\varepsilon\log p_s^\varepsilon$ が準ポテンシャルに収束するための条件。
- 温度も位置に依存する場合の過減衰極限。乗法的ノイズのOnsager–Machlup汎関数。
- Chang–Cooper法とScharfetter–Gummel法の同値性（後者のみ検算した）。
- Clark–Cameronの限界、楕円性のもとでの弱収束次数、Kazamaki条件の正確な主張。
- 二重井戸の最小固有値と遷移率の関係、Jacobi拡散の固有値、多次元Eyring–Kramers公式（本設計書では式を書いていない）。
- 各章の頁数は見積もりであり、執筆後に見直す。
