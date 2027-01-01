---
tags:
  - 確率微分方程式
  - 統計的推測
  - 逆問題
  - 識別可能性
  - 状態空間モデル
  - 高頻度データ
source: AI作成（Claude Fable 5.2）
created: 2026-12-23
updated: 2026-12-24
---

# 設計書 S6：PR9「SDEの統計的推測と逆問題」

> [!note] この文書の状態
> 全節執筆済み。査読 E6・E7 と横断レビューの裁定を反映済み（2026-12-24。変更の一覧は `レビュー/反映記録_設計書への裁定反映.md`）。付録Aに数理的核心の導出、付録Bに数値検算の記録と未検証の主張の一覧がある。文献から記憶で引いた定理（「引用」と記したもの）は原論文との照合をしていないので、本文化の前に B.3 の一覧を確認すること。

## 1. 位置づけと設計思想

### 1.1 この冊が答える問い

PR4〜PR6 は「係数 $(b,\sigma)$ が与えられたとき、解 $X$ とその分布 $p_t$ がどう振る舞うか」という順問題を扱う。PR9 はその逆、すなわち「得られたデータから $(b,\sigma)$ の何が、どの精度で、どの仮定のもとで分かるのか」を扱う。学習者の研究（潜在確率過程と積分観測からのパラメータ推定、遺伝子発現モデルの逆問題）の直接の土台であり、シリーズ中で研究直結度が最も高い。

### 1.2 定番の構成と、何をなぜ変えるか

拡散過程の統計の定番書（Kutoyants 2004、Prakasa Rao 1999、Iacus 2008）は「連続観測 → 離散観測（高頻度）→ 部分観測は補遺」という順に進む。数理ファイナンス由来の文献は「$X$ そのものを高頻度で直接観測できる」ことを暗黙に前提する。ところが学習者が扱うデータは次のとおりで、この前提がほぼ成り立たない。

| データの型 | 例 | 数学的な観測モデル | 主担当章 |
|---|---|---|---|
| 破壊的スナップショット | scRNA-seq、smFISH、フローサイトメトリー | 時刻 $t_k$ ごとに独立な標本。周辺分布 $p_{t_k}$ しか見えない | 第9章 |
| 時間平均・蓄積量 | 蛍光タイムラプスの露光、レポーター蛋白の蓄積 | $Y_i=\frac{1}{\delta}\int X_s\,ds$、または状態拡大 | 第6章 |
| ノイズつき低頻度時系列 | 1細胞追跡 | $Y_i=h(X_{t_i})+\varepsilon_i$ | 第6・7章 |
| 低コピー数のカウント | mRNA 分子数 | ジャンプ過程（CME）と二項サンプリング | 第11章 |
| 事象時刻のみ | 分裂・細胞死・発症の時刻 | 初到達時刻、消滅の時刻（率 $k(X_t)$ で起こるイベント） | 第1・8・12章、SV4 |
| 多数個体の短い軌道 | 多細胞の同時追跡 | 個体差つき（混合効果）SDE | 第3・8章 |

そこで次の5点を変える。

1. **構成の軸を「推定法」ではなく「観測の型」に置く。** 推定法（MLE、擬似尤度、推定関数、MCMC）は観測の型が決まれば選択肢が絞られる。逆に観測の型を取り違えると、どの推定法も系統的に誤る（第6章の $2/3$ 因子が典型）。
2. **識別可能性を推定法より先に問う。** 定番書では一節で済まされるが、本冊では第8・9章を独立に立てる。スナップショットからは時間スケールも非勾配成分も原理的に決まらない、という事実を知らずに推定アルゴリズムを回すのが、この分野で最も高くつく誤りだからである。
3. **漸近枠組みを定理ごとに宣言する。** 同じ推定量が、$\Delta$ 固定では不一致、$\Delta_n\to0$ では一致になる。枠組みを書かない定理は受け入れない（序章の整理表を正本とする）。
4. **三つの非対称性を全冊の背骨にする。** (i) ドリフトと拡散係数の情報量の非対称性、(ii) 軌道データと周辺分布データの非対称性、(iii) エルゴード的な場合と非エルゴード的な場合の非対称性。各章の冒頭で、その章がどの非対称性のどちら側にいるかを明示する。
5. **「OU過程で完全に証明し、一般の場合は仮定と方針を述べる」二段構えにする。** LAN の一般論は ST1、連続版マルチンゲール中心極限定理と安定収束の主張・定義は PR3 第12章（証明は PR4 第4章）が正本であり、PR9 は OU 過程で全計算を手で追える形にして構造を見せる。一般論の証明を水増しで再掲しない。

### 1.3 既習知識で短縮できる箇所と、新しく身につける考え方

学習者は『現代数理統計学の基礎』で独立同分布の最尤法（スコア、フィッシャー情報量、漸近正規性）を学習済みである。次の対応表を第1章冒頭に置き、連続時間の議論を既知の議論の言い換えとして導入する。

| 独立同分布 | エルゴード的拡散（連続観測） |
|---|---|
| 対数尤度 $\sum_i \log f_\theta(X_i)$ | $\ell_T(\theta)=\int_0^T \frac{b_\theta}{\sigma^2}\,dX-\frac12\int_0^T\frac{b_\theta^2}{\sigma^2}\,dt$ |
| スコアは独立和 | スコアは確率積分（マルチンゲール） |
| 大数の法則 | エルゴード定理 $\frac1T\int_0^T f(X_t)\,dt\to\int f\,d\mu_\theta$ |
| 中心極限定理 | マルチンゲール中心極限定理 |
| フィッシャー情報量 $n\,I(\theta)$ | $T\,I(\theta)$、$I(\theta)=\int(\partial_\theta b_\theta/\sigma)^2\,d\mu_\theta$ |

フーリエ解析・固有関数展開（既習）は第4章の固有関数推定関数と第12章の非適切性の定量化に、線形代数は第7章のカルマンフィルタにそのまま使える。一方、次の考え方は既習数学からは出てこないので、紙幅を割いて導入する。

- 経路空間上の測度の**同値と特異**（データが無限次元であるために、有限区間の観測でパラメータが誤差なしに決まることがある）。
- **安定収束と混合正規極限**（極限の分散が確率変数になる）。
- **識別可能性**（推定以前の、写像 $\theta\mapsto P_\theta$ の単射性）。
- **非適切性と正則化**（解が存在しても、データの摂動に連続に依存しない）。

### 1.4 位置づけと他分野への副産物

本冊は研究の基礎として位置づける。第1・2章（最尤法の漸近論の連続時間版）と第7章（状態空間モデル、カルマンフィルタ）は、時系列・最尤法の理解を深める副産物がある。この2点だけは ST1 から参照できるように独立して読める形にする。

## 2. 冊子一覧

シリーズ ID は PR9 のまま、2部構成とする。分冊（PR9a・PR9b）にするかは未決事項（9節）に挙げる。ページ数は「定義・定理 4〜6、証明 4〜8、例・反例 3〜4、演習 2〜3（解答は別ファイル）、数値実験 2〜3」を章あたりの積み上げとして見積もった。一般論の証明を他冊の正本に委ねているため、定番書より薄い。

| ID | 書名 | 想定ページ（A4・LaTeX 換算） | 難易度 | 前提 | 到達目標 | 保存先（案） |
|---|---|---|---|---|---|---|
| PR9 第I部 | SDEの統計的推測 I：完全観測の理論（序章〜第5章） | 約120 | 修士1年 | PR4、PR5 のギルサノフの定理とエルゴード性、ST1 の最尤法の漸近論 | 連続・離散観測での尤度と擬似尤度を書き下し、漸近枠組みごとに何が一致推定できるかを判定できる | `13_確率解析/SDEの統計的推測と逆問題/` |
| PR9 第II部 | SDEの統計的推測 II：部分観測・識別可能性・逆問題（第6〜13章） | 約190 | 修士〜研究への入口 | 第I部の第1・3章、PR6（FP方程式、固有関数展開）、MB2（CME の基礎） | 積分観測・ノイズつき観測・スナップショットのそれぞれについて、識別できる量を先に特定し、状態空間モデルとして推定を実装し、結果を理論値で検証できる | 同上 |

保存先フォルダ名は `.agents/references/canonical-paths.md` の更新を伴うため、ユーザー確認事項とする。

## 3. 各冊の詳細目次

各章は (a) 定義・定理、(b) 証明の扱い、(c) 重要公式、(d) 例、(e) 反例、(f) 演習、(g) 数値実験、(h) 短縮と新概念、の順に記す。演習の難易度は A:確認、B:標準、C:院試・発展、D:研究への入口。導出の本体は付録A、数値実験の共通仕様は 3.15 にまとめる。

### 3.0 序章　推測問題の地図（8ページ）

未知量（ドリフト・拡散係数・関数そのもの）、観測の型（1.2 の表）、漸近枠組みの3軸で問題を分類する。次の表を**漸近枠組みの正本**とし、以後の全定理はこの表の行を引用して枠組みを宣言する。モデルは $dX_t=b(X_t,\alpha)\,dt+\sigma(X_t,\beta)\,dW_t$ とする。

| 枠組み | 条件 | ドリフト母数 $\alpha$ の収束率 | 拡散母数 $\beta$ の収束率 | 極限の型 | 代表文献 |
|---|---|---|---|---|---|
| 連続観測・長時間 | $[0,T]$ を連続観測、$T\to\infty$、エルゴード的 | $\sqrt{T}$ | 誤差なしに既知 | LAN | Kutoyants 2004 |
| 低頻度 | $\Delta$ 固定、$n\to\infty$、エルゴード的 | $\sqrt{n}$ | $\sqrt{n}$ | LAN。ただし遷移密度が必要 | Dacunha-Castelle–Florens-Zmirou 1986（要確認） |
| 高頻度・長時間 | $\Delta_n\to0$、$n\Delta_n\to\infty$、加えて $n\Delta_n^p\to0$ | $\sqrt{n\Delta_n}$ | $\sqrt{n}$ | LAN | Yoshida 1992、Kessler 1997、Gobet 2002 |
| 充填（infill） | $T=n\Delta_n$ 固定、$n\to\infty$ | 一致推定不能 | $\sqrt{n}$ | 混合正規（LAMN） | Dohnal 1987、Genon-Catalot–Jacod 1993、Gobet 2001 |
| 小拡散 | $dX=b\,dt+\sqrt\varepsilon\,\sigma\,dW$、$\varepsilon\to0$、$T$ 固定。離散観測では $n\to\infty$ と、$\varepsilon$ と $n$ の釣り合いの条件も要る（$(\varepsilon n)^{-1/2}=O(1)$。Sørensen–Uchida についての後続論文の要約を本シリーズの規約に換算したもの。原論文で要確認） | $\varepsilon^{-1/2}$ | 離散観測なら $\sqrt{n}$ | LAN | Kutoyants 1994、Sørensen–Uchida 2003 |
| 多数軌道 | 独立な $N$ 本、$N\to\infty$、$T$ 固定 | $\sqrt{N}$ | $\sqrt{N}$（個体差の母数） | LAN | Ditlevsen–De Gaetano 2005（要確認） |

小拡散の行の換算: 統計の文献（Kutoyants、Sørensen–Uchida など）は $dX=b\,dt+\epsilon_0\sigma\,dW$ と書く。本シリーズの規約（D18）とは $\varepsilon=\epsilon_0^2$ で対応し、文献のドリフト母数の収束率 $\epsilon_0^{-1}$ が $\varepsilon^{-1/2}$ に、条件 $(\epsilon_0\sqrt n)^{-1}=O(1)$ が $(\varepsilon n)^{-1/2}=O(1)$ になる。物理側の $\sqrt{2D}\,dW$ とは $\varepsilon=2D$。

$\sqrt{n\Delta_n}=\sqrt{T_n}$ であるから、ドリフトの情報量は観測点数ではなく観測期間の長さで決まる。これが全冊を通じて最も重要な一行である。証明なし、演習は A を5問（与えられた実験設定がどの行に当たるかの判定）。

### 3.1 第1章　連続観測の尤度（20ページ）

- (a) 経路空間上の測度の同値・特異。**定理1.1（ギルサノフ尤度）**: 1次元で $dX=b_\theta(X)dt+\sigma(X)dW$ と $dX=\sigma(X)dW$ が、同じ初期分布のもとで、ともに爆発しない法則の意味で一意な弱解をもち、$\int_0^T (b_\theta/\sigma)^2(X_t)\,dt<\infty$ が両方の測度のもとで a.s. に成り立つなら、$\mathcal F_T$ 上で $P_\theta\sim P_0$ であり密度は付録 A.1 の式で与えられる（Liptser–Shiryaev 型の条件。ノビコフ条件は十分条件の一つにすぎない）。**定理1.2（拡散係数の特異性）**: $\int_0^T\sigma_1^2(X_t)dt\neq\int_0^T\sigma_2^2(X_t)dt$ が a.s. に成り立つなら、任意の $T>0$ で2つの法則は互いに特異。**定理1.3**: OU 過程の MLE の閉形式。
- (b) 1.1 は有界な $b/\sigma$ でノビコフ条件から証明し、一般は局所化の方針のみ（ギルサノフの定理自体は PR5 が正本）。1.2 と 1.3 は証明を載せる。1.2 の鍵は二次変分が経路の汎関数であること。
- (c) スコア $\partial_\theta\ell_T=\int_0^T\frac{\partial_\theta b_\theta}{\sigma^2}(dX-b_\theta dt)$、観測情報量 $\int_0^T(\partial_\theta b_\theta/\sigma)^2dt$。OU: $\hat\theta_T=-\int X\,dX/\int X^2dt=(\sigma^2T+X_0^2-X_T^2)/(2\int_0^TX_t^2dt)$。
- (d) ドリフトつきブラウン運動（$\hat\mu=(X_T-X_0)/T$、分散 $\sigma^2/T$。端点が十分統計量）、OU、CIR、双安定 $b=\theta_1x-\theta_2x^3$（母数について線形なので正規方程式で解ける）。
- (e) $T$ 固定で観測を細かくしても $\hat\mu$ の分散は $\sigma^2/T$ から減らない。CIR（$dX=\kappa(m-X)dt+\sigma\sqrt X\,dW$）でフェラー条件 $2\kappa m\ge\sigma^2$ が破れると $\int_0^TX_t^{-1}dt$ の有限性が保証されず定理1.1 の仮定を確認できない。伊藤和を中点和に替えると OU では $\sigma^2T/2$ だけずれる。
- (f) 8問。A: ブラウン運動のドリフトの MLE。B: OU の MLE 導出、母数線形ドリフトの正規方程式。C: 平均 $\mu$ も未知の OU のフィッシャー情報行列。D: ドリフトを基底展開したときの尤度と正則化の必要性（第10章への伏線）。
- (g) 実験 E1（3.15）。
- (h) 1.3 の対応表で短縮。新概念は測度の同値・特異。

### 3.2 第2章　エルゴード的拡散の漸近理論（22ページ）

- (a) 1次元拡散の正再帰条件（尺度関数と速度測度。正本は PR5）と不変密度 $p_\theta(x)\propto\sigma^{-2}(x)\exp\bigl(\int^x 2b_\theta/\sigma^2\bigr)$。**定理2.1（LAN）**: 正再帰、$\partial_\theta b_\theta/\sigma\in L^2(\mu_\theta)$、母数についての滑らかさのもとで、$\log\frac{dP_{\theta+u/\sqrt T}}{dP_\theta}=u\,\Delta_T-\frac12u^2I(\theta)+o_P(1)$、$\Delta_T\to N(0,I(\theta))$ in law。**定理2.2**: MLE の一致性・漸近正規性・漸近有効性（ハイエク・ルカムの意味）。**定理2.3（非エルゴード的 OU）**: 付録 A.1 の3つの領域。
- (b) OU で 2.1〜2.3 を完全に証明する。一般の場合は方針（スコアがマルチンゲール、エルゴード定理、マルチンゲール中心極限定理、一様性）。畳み込み定理は ST1 から引用。
- (c) $I(\theta)=\int(\partial_\theta b_\theta/\sigma)^2p_\theta\,dx$。OU では $I=1/(2\theta)$、漸近分散 $2\theta$（$\sigma$ に依存しない）。
- (d) OU、双安定ポテンシャル（$I(\theta)$ は数値積分）、CIR。
- (e) 零再帰（$\theta_0=0$）では収束率 $T$ で極限は非正規、過渡的（$\theta_0<0$）では収束率 $e^{|\theta_0|T}$ で極限はコーシー型。不変分布が存在しないドリフトで $I(\theta)$ を定常平均として計算してしまう誤り。
- (f) 8問。B: OU の $I(\theta)$。C: $\theta_0<0$ の極限分布の導出。D: 双安定系で定数項を推定するとき、障壁が高いと、有限 $T$ では漸近分散が実現しない理由を遷移時間スケール（クラマース）で説明する（ドリフトも基底も奇関数なら、井戸の中の情報行列が全体と同じなので当てはまらない。本文の命題2.21）。
- (g) 3領域の推定量のヒストグラム比較（E1 の拡張）。
- (h) 独立同分布の漸近論の言い換え。新概念は LAN と LAMN の違い。

### 3.3 第3章　離散観測 I：漸近枠組みと擬似尤度（26ページ）

- (a) オイラー対比関数 $U_n(\alpha,\beta)=\sum_i\bigl[\frac{(X_{t_{i+1}}-X_{t_i}-\Delta b(X_{t_i},\alpha))^2}{\Delta\sigma^2(X_{t_i},\beta)}+\log\sigma^2(X_{t_i},\beta)\bigr]$。**定理3.1**（$\Delta$ 固定でのオイラー推定量の極限。OU で明示）。**定理3.2**（高頻度・長時間。エルゴード性、係数の滑らかさと多項式増大、モーメント条件、識別条件、$n\Delta_n^p\to0$ のもとで $\sqrt{n\Delta_n}(\hat\alpha-\alpha_0)\to N(0,I_b^{-1})$、$\sqrt n(\hat\beta-\beta_0)\to N(0,I_\sigma^{-1})$、両者は漸近独立。Kessler 1997）。**定理3.3**（充填漸近での混合正規極限。安定収束）。
- (b) 3.1 は完全証明。3.2 は方針（対比関数をドリフト部分 $O(n\Delta)$ と拡散部分 $O(n)$ にスケール分離する。鍵は $E[(\Delta X)^2\mid\mathcal F_{t_i}]=\sigma^2\Delta+O(\Delta^2)$）。3.3 は $\sigma$ が定数母数の場合のみ証明し、一般は引用。安定収束の定義と「安定収束から、$\mathcal G$-可測な量との同時収束が従う」補題は PR3 第12章から引用し、それを使ったスチューデント化（$\sqrt n(\hat\beta-\beta_0)$ を観測情報量の平方根で正規化すると $N(0,1)$ に分布収束すること）は本章で証明を載せる。
- (c) $I_b=\int(\partial_\alpha b)^2\sigma^{-2}d\mu$、$I_\sigma=\frac12\int(\partial_\beta\sigma^2/\sigma^2)^2d\mu$。ケスラーの2次近似: 条件付き平均 $x+\Delta b+\frac{\Delta^2}{2}(bb'+\frac12\sigma^2b'')$、条件付き分散 $\Delta\sigma^2+\Delta^2\bigl[\frac12b(\sigma^2)'+\sigma^2b'+\frac14\sigma^2(\sigma^2)''\bigr]$（生成作用素の冪 $L^kf$ による展開。OU で $\sigma^2\Delta(1-\theta\Delta)$ と一致することを確認済み）。
- (d) OU（厳密な AR(1) 表現があるので基準になる）、CIR、双安定。
- (e) OU のオイラー推定量は $\hat\theta\to(1-e^{-\theta\Delta})/\Delta$、$\hat\sigma^2\to\sigma^2(1-e^{-2\theta\Delta})/(2\theta\Delta)$ でどちらも過小。偏りは $O(\Delta)$ なので、$\sqrt{n\Delta_n}$ 倍して消えるには $n\Delta_n^3\to0$、$\sqrt n$ 倍して消えるには $n\Delta_n^2\to0$ が要る。これが $n\Delta_n^p\to0$ 型条件の由来である（各論文への条件の割当は要確認）。
- (f) 10問。B: オイラー推定量の極限、ケスラー展開の2次項の導出。C: 充填漸近で $\sigma^2$ 推定量が $\sqrt n$ で漸近正規になることの証明（定数 $\sigma$）。D: 個体差つき OU の周辺尤度。
- (g) 実験 E2。
- (h) 生成作用素による条件付きモーメントの展開はテイラー展開の類推で入る。新概念は安定収束。

### 3.4 第4章　離散観測 II：遷移密度の近似と推定関数（24ページ）

- (a) ランペルティ変換 $Y=\int^X du/\sigma(u)$ による単位拡散化。Aït-Sahalia のエルミート展開（構成手順）。不偏推定関数、ゴダンベ情報量、サンドイッチ分散（一般論は ST1 が正本）。マルチンゲール推定関数（Bibby–Sørensen）。**命題4.1**: $\varphi\in C^2$、$L_\theta\varphi=-\lambda\varphi$ かつ $\int(\varphi')^2\sigma^2d\mu_\theta<\infty$ なら、$\mu_\theta$ についてほとんどすべての $x$ で $E_\theta[\varphi(X_\Delta)\mid X_0=x]=e^{-\lambda\Delta}\varphi(x)$（可積分性の仮定は定常な初期分布 $X_0\sim\mu_\theta$ のもとで効くので、結論はほとんどすべての $x$ に限られる。すべての $x$ で言うには両辺の $x$ についての連続性などが別に要る）。これにより $\Delta$ 固定でも不偏な推定関数 $\sum_i\sum_jw_j(X_{t_i})[\varphi_j(X_{t_{i+1}})-e^{-\lambda_j\Delta}\varphi_j(X_{t_i})]$ が得られる（Kessler–Sørensen）。
- (b) 命題4.1 は証明を載せる（伊藤の公式と、$e^{\lambda t}\varphi(X_t)$ が真のマルチンゲールになるための可積分性）。ピアソン拡散の多項式固有関数は証明。エルミート展開の収束定理は引用のみ。
- (d) OU とエルミート多項式、CIR とラゲール多項式、ヤコビ拡散。
- (e) 多次元ではランペルティ変換は一般に不可能（$\sigma^{-1}$ の可積分条件が要る）。可積分性条件を外すと固有関数恒等式は壊れる: $dX=(1+X^2)dW$ と $\varphi(x)=x$ をとる。$L\varphi=0$ なので $\lambda=0$ である。この過程は爆発せず、定常分布 $\mu(dx)=\frac{2}{\pi}(1+x^2)^{-2}dx$ をもち（尺度関数は $x$、$\pm\infty$ は流入境界）、$\varphi\in L^2(\mu)$ だが、$\int(\varphi')^2\sigma^2d\mu=\frac2\pi\int dx=\infty$ である。もし $\mu$-a.e. の $x$ で $E_x[X_\Delta]=x$ なら、繰り返して $E_x[X_{n\Delta}]=x$ となるが、エルゴード性から $E_x[X_{n\Delta}]\to\int y\,\mu(dy)=0$（$L^1(\mu)$）なので矛盾する。$X$ は真のマルチンゲールでない局所マルチンゲールである。
- (f) 8問。(g) CIR で厳密 MLE・オイラー・固有関数推定関数を $\Delta$ 固定で比較。
- (h) スツルム・リウヴィル理論（既習）がそのまま使える。PR6 の固有関数展開を正本として参照する。

### 3.5 第5章　離散観測 III：シミュレーションに基づく方法（22ページ）

- (a) シミュレーション尤度（Pedersen、Durham–Gallant の橋サンプラー）、厳密シミュレーション（Beskos–Roberts の EA1: ランペルティ変換後のドリフト $\alpha$ について $(\alpha^2+\alpha')/2$ が下に有界で振幅が有界な場合）、データ拡張 MCMC。**命題5.1（Roberts–Stramer の問題）**: 観測間に $m$ 点を補完するギブス法では、$m\to\infty$ で補完経路の二次変分が $\sigma$ を確定させるため、「経路 $\mid\sigma$」「$\sigma\mid$ 経路」の交互更新は可約になる。ランペルティ変換と橋の標準化で支配測度を $\sigma$ に依存させない再パラメータ化が解決策。
- (b) 5.1 は定数 $\sigma$ のブラウン運動で証明（条件付き事後分布の分散が $O(1/m)$）。EA1 の正当性（棄却法とポアソン間引き）は証明を載せる。
- (e) 補完点数を増やすほど $\sigma$ の連鎖の自己相関が悪化する。
- (f) 6問。(g) 補完点数 $m$ と自己相関時間の関係（理論は $m$ に比例）。
- (h) 新概念は「離散化を細かくすると悪化するアルゴリズムがある」こと。第1章の特異性の直接の帰結である。

### 3.6 第6章　積分観測と観測ノイズ【最重要】（28ページ）

- (a) **定理6.1**: $X=\sigma W$、$Y_i=\frac1\Delta\int_{(i-1)\Delta}^{i\Delta}X_sds$ のとき、増分 $D_i=Y_{i+1}-Y_i$ は平均0の定常ガウス列で $\mathrm{Var}(D_i)=\frac23\sigma^2\Delta$、$\mathrm{Cov}(D_i,D_{i+1})=\frac16\sigma^2\Delta$、ラグ2以上は0。すなわち自己相関 $1/4$ の MA(1)。**系6.2**: 露光幅 $\delta\le\Delta$ なら分散は $\sigma^2(\Delta-\delta/3)$、ラグ1共分散は $\sigma^2\delta/6$。**定理6.3**: 定常 OU の積分観測列は ARMA(1,1) であり、点観測とみなした AR(1) 当てはめは $\theta$ と $\sigma^2$ をともに約 $2/3$ 倍に過小評価する。**定理6.4**（Gloter: 補正した対比関数の一致性と漸近正規性。引用）。**定理6.5**: 独立な観測ノイズ（分散 $\omega^2$）のもとで 増分 $n$ 個の実現分散は $E[\mathrm{RV}_n]=E\bigl[\sum_i(\Delta_iX)^2\bigr]+2n\omega^2$ となり $n\to\infty$ で発散する。**定理6.6**（二重スケール推定量の収束率 $n^{1/6}$、pre-averaging と flat-top 型の実現カーネルの $n^{1/4}$、最適率 $n^{1/4}$。非負値を保証する型の実現カーネル（パルツェン核など）は $n^{1/5}$ に落ちる。引用）。**命題6.7**: 状態拡大 $(X_t,\int_0^tX_sds)$ によるマルコフ化とカルマンフィルタによる厳密尤度。
- (b) 6.1、6.2、6.3、6.5、6.7 は証明を載せる（付録 A.4、A.5 に先行導出済み）。鍵は確率フビニによる $\int_0^\Delta W_sds=\int_0^\Delta(\Delta-u)dW_u$。6.4 と 6.6 は方針と引用。
- (d) 蛍光タイムラプスの露光、安定なレポーター蛋白の蓄積（プロモーター活性の時間積分）、積分ボラティリティ。
- (e) 積分観測に点観測用のオイラー擬似尤度を使うと系統的に $2/3$ 倍。ノイズ下で観測頻度を上げると実現分散は発散。増分のラグ1自己相関の符号（積分観測は $+1/4$、加法的ノイズは $-1/2$ に向かう）で両者を診断できる。
- (f) 12問。A: $\mathrm{Var}(D_i)$ の計算。B: 露光幅 $\delta$ の場合、長期分散 $\gamma_0+2\gamma_1=\sigma^2\Delta$ の確認。C: 積分 OU の自己共分散と ARMA(1,1) 表現、積分観測とノイズが同時にある場合の自己共分散。D: 非線形ドリフトの積分観測に対する対比関数の構成（Gloter の再現）、蓄積型観測 $dZ=(\kappa X-\gamma_ZZ)dt$ の識別可能性。
- (g) 実験 E3、E4、E5、E6。
- (h) 確率フビニは重積分の順序交換として入る。新概念は「観測列がマルコフでない」ことと、その状態拡大による回復。

### 3.7 第7章　状態空間モデルとフィルタリング（30ページ）

- (a) 潜在マルコフ過程と条件付き独立な観測、予測・フィルタ・平滑化の再帰式。離散状態（$K$ 状態の隠れマルコフモデル）では予測の積分が和になり、前向き計算 $\alpha_{t+1}(j)=g(y_{t+1}\mid j)\sum_i\alpha_t(i)P_{ij}$（$\alpha_t(i)=p(y_{1:t},X_t=i)$、1系列で $O(TK^2)$）と尤度 $\sum_i\alpha_T(i)$ が得られる。この前向き計算はここを正本とする（和の順序を入れ替える動的計画法で、桁落ちを防ぐ正規化の扱いも書く）。**定理7.1**（カルマンフィルタ。線形ガウスでは厳密で、尤度は予測誤差分解で得られる）。線形 SDE の厳密離散化。**定理7.2**（ブートストラップ粒子フィルタの尤度推定量 $\hat L_N$ は $E[\hat L_N]=L$）。**定理7.3**（PMMH は任意の粒子数 $N\ge1$ で厳密な事後分布を不変分布にもつ。Andrieu–Doucet–Holenstein 2010）。近似ベイズ計算（ABC）と合成尤度。
- (b) 7.1 はガウス分布の条件付けで完全証明。7.2 は多項リサンプリングの場合に帰納法で証明。7.3 は擬似周辺法（拡大空間上の目標分布）として証明。
- (e) $\log\hat L_N$ は不偏でない（イェンセンの不等式で下向き）。観測ノイズ $\to0$ でブートストラップ粒子フィルタは退化し、橋型提案が必要。オイラー離散化を挟んだ PMMH が狙うのは離散化モデルの事後分布。ABC は要約統計量が十分でなければ事後分布が変わる。
- (f) 10問。B: 1次元カルマン再帰の導出。C: 尤度推定量の不偏性の証明。D: 粒子数と受容率の関係（$\mathrm{Var}(\log\hat L_N)$ を1前後に保つ指針の再現）。
- (g) 実験 E8。
- (h) 線形代数でカルマンは短縮。新概念は「不偏な尤度推定量があれば厳密な MCMC ができる」こと。連続時間の非線形フィルタ（ザカイ方程式、クシュナー・ストラトノビッチ方程式）は扱わない（正本は PR7 第II部第6章。[[設計書_S7_特殊・発展的SDE]]）。

### 3.8 第8章　識別可能性（20ページ）

- (a) 大域・局所識別可能性、構造的・実用的識別可能性。**定理8.1**（Rothenberg 1971: フィッシャー情報行列の階数が $\theta_0$ の近傍で一定という正則性のもとで、局所識別可能 $\iff$ $I(\theta_0)$ が正則）。プロファイル尤度による診断（Raue ら 2009）。**命題8.2**（エイリアシング: $\Delta$ 固定の離散観測で決まるのは $e^{-A\Delta}$ と遷移の共分散だけで、行列対数の非一意性により連続時間モデルが不定になり得る。付録 A.6 の回転 OU で $\omega$ と $\omega+2\pi/\Delta$）。個体差（外因性ノイズ）と内因性ノイズの交絡。
- (b) 8.1 は方針と引用。8.2 は証明。
- (d) 観測スケール $Y=\kappa X+\varepsilon$ と合成速度の交絡、初到達時刻の $(S,\mu,\sigma)\mapsto(cS,c\mu,c\sigma)$ 不変性、テレグラフモデルのバースト極限（スナップショットからは $k_{\rm on}/\delta_m$ と $k_{\rm syn}/k_{\rm off}$ しか決まらない）。
- (e) $N(\theta^3,1)$ は $\theta=0$ でフィッシャー情報量が0だが識別可能（正則性が破れている）。平坦なプロファイルは構造的非識別、片側だけ開いたプロファイルは実用的非識別。
- (f) 8問。(g) OU＋スケール＋ノイズのモデルでプロファイル尤度を描く（E9）。
- (h) 線形代数の階数の議論。新概念は「推定以前に写像 $\theta\mapsto P_\theta$ の単射性を問う」習慣。

### 3.9 第9章　周辺分布からの推測（26ページ）

- (a) **定理9.1**（1次元、定常、流束0: $b=(ap_s)'/(2p_s)$。$p_s$ からは $b$ と $a$ の一方しか決まらない）。**命題9.2**（$(b,a)\mapsto(cb,ca)$ で $p_s$ 不変。時間スケールの非識別）。**命題9.3**（多次元: $\nabla\cdot\tilde J=0$ なる $\tilde J$ について $b\mapsto b+\tilde J/p_s$ で $p_s$ 不変）。**定理9.4**（拡散係数が既知のとき、周辺分布の時系列 $p_t$ が決めるのは、ドリフトの $L^2(p_t)$ における勾配場への射影だけ）。**定理9.5**（勾配型ドリフトと既知の等方拡散のもとでの識別。経路測度の相対エントロピー最小化による特徴づけ。Lavenant ら）。JKO スキーム。**命題9.6**（増殖・死滅項 $g$ とドリフトの交絡）。
- (b) 9.1〜9.4 と 9.6 は証明を載せる（付録 A.6、A.7）。9.5 は「勾配型なら経路密度が端点の関数と加法的汎関数の積になる」ことだけ証明し、シュレーディンガー問題の一意性は引用。
- (d) 既存ノートの出生死滅モデル（ドリフト $k-\delta_mx$、拡散 $k+\delta_mx$。分解速度 $\delta_m$ は既存ノートの $\gamma$。$\delta$ は第6章の露光幅に使うので添字を付ける）: 定常分布からは $k/\delta_m$ しか決まらない。OU の過渡分布 $N(m_t,v_t)$ からは $\theta$ と $D$ がともに決まる。
- (e) 回転 OU（定常分布が $\omega$ に依存しない）。乗法的ノイズでは $-\log p_s=\log a-\int 2b/a$ となりポテンシャルと一致しない。
- (f) 10問。C: 回転 OU の定常共分散と時差相互共分散。D: エントロピー正則化最適輸送（シンクホーン）で回転成分が再構成されないことの数値確認と説明。
- (g) 実験 E7。
- (h) ベクトル解析のヘルムホルツ分解（既習）の重みつき版として入る。新概念は「軌道情報と周辺情報の差が発散なし成分である」こと。

### 3.10 第10章　ノンパラメトリック推定・モデル選択・適合度（24ページ）

- (a) 核型推定量 $\hat b(x)=\frac{\sum_iK_h(X_{t_i}-x)(X_{t_{i+1}}-X_{t_i})/\Delta}{\sum_iK_h(X_{t_i}-x)}$、$\hat\sigma^2(x)$ は増分の2乗で同様（Florens-Zmirou 1993、Bandi–Phillips 2003）。一致性には $h\to0$ と「$x$ 近傍での滞在量（局所時間）$\times h\to\infty$」が要る。連続観測・1次元・ヘルダー滑らかさ $\beta$ のドリフトの最小最大率 $T^{-\beta/(2\beta+1)}$、1次元では不変密度が $\sqrt T$ で推定できること（Kutoyants）。低頻度観測（$\Delta$ 固定）では非適切な逆問題になること（Gobet–Hoffmann–Reiß 2004、定理2.4・2.5。区間 $[0,1]$ 上の反射壁つき定常拡散で、$\sigma\in H^s$、$b\in H^{s-1}$、$s>1$ のとき、内部の区間での $L^2$ 誤差の最小最大率は $\sigma^2$ が $n^{-s/(2s+3)}$、$b$ が $n^{-(s-1)/(2s+3)}$。それぞれ非適切性の次数1と2に当たる）。対比関数に基づく情報量規準（Uchida 2010）。確率積分変換による適合度診断（Hong–Li 2005）。不確実性評価（サンドイッチ分散、パラメトリックブートストラップ、プロファイル尤度、事後分布）。
- (b) 核型推定量の偏りと分散の主要項のみ導出。率の定理は引用。
- (e) 経路が訪れない領域では推定不能。推定値を代入した残差にコルモゴロフ・スミルノフ検定をそのまま使うと帰無分布が変わる。
- (f) 8問。(g) 双安定系で障壁付近のドリフト推定の分散が滞在量に反比例することの確認。
- (h) 核密度推定（既習の数理統計）の延長。新概念は局所時間が有効標本サイズの役を担うこと。

### 3.11 第11章　ジャンプ過程・化学マスター方程式の推測（24ページ）

- (a) **定理11.1**（完全観測の尤度）: 反応 $k$ の傾向関数が $a_k(x)=c_kg_k(x)$ のとき（添字つきの $a_k$ は傾向関数で、拡散行列 $a=\sigma\sigma^\top$ とは別のもの。文献では hazard $h_k$ とも書く） $L(c)=\prod_k c_k^{r_k}\exp\bigl(-c_k\int_0^Tg_k(X_t)dt\bigr)\times(c\text{ に依らない因子})$、$\hat c_k=r_k/\int_0^Tg_k(X_t)dt$（$r_k$ は反応 $k$ の発火回数）。有限状態射影（FSP）と誤差評価。モーメント方程式は傾向関数が状態について高々1次なら必ず閉じ、2次以上では一般に閉じないこと。線形ノイズ近似（LNA）とカルマンフィルタによる尤度。化学ランジュバン方程式と PMCMC（Golightly–Wilkinson）。
- (b) 11.1 は証明（計数過程の尤度の一般形は SV2 が正本）。FSP の誤差評価は証明。LNA の導出は MB2 が正本で、ここでは結果を引用してカルマンに接続する。ジャンプ過程の経路の大偏差も MB2 第10章が正本で、本章では扱わない。
- (d) 出生死滅過程（厳密な定常分布はポアソン$(k/\delta_m)$。既存ノートの FP 近似と比較）、テレグラフモデル。
- (e) 低コピー数や二峰分布では LNA が破綻。モーメント閉包は負の分散を与え得る。化学ランジュバン方程式の解は非負とは限らない。
- (f) 8問。(g) ギレスピー法で生成した完全観測データの MLE、離散観測での FSP 尤度と LNA–Kalman 尤度の比較（E10）。
- (h) 新概念は「完全観測なら共役で解ける問題が、離散観測で一気に難しくなる」こと。

### 3.12 第12章　逆問題としての一般論（24ページ）

- (a) 順写像 $G:\theta\mapsto$（観測の法則）とアダマールの適切性。コンパクト作用素の特異値分解とピカール条件（関数解析は M7 が正本）。チホノフ正則化と相違原理。ベイズ逆問題（事後分布のデータに対する安定性。Stuart 2010）。FP 方程式を順問題とする推定（PDE 制約つき最適化）。**命題12.1**: 目的関数の勾配は随伴方程式で計算でき、FP 方程式の随伴はコルモゴロフ後退方程式である。初到達時刻データからの推定（分布の導出は PR6、生存モデルとしての扱いは SV4 が正本）。
- (b) 12.1 は証明を載せる。後退熱方程式の非適切性は固有関数展開で証明（特異値 $e^{-\lambda_kT}$）。チホノフの収束は方針。
- (e) 順問題と同じ離散化で合成データを作ると誤差が過小に見える（inverse crime）。正則化なしで密度推定量を微分してドリフトを求めると発散する。
- (f) 8問。(g) チャン・クーパー型の保存的差分で FP を解きドリフト母数を推定、正則化パラメータの選択（E11）。
- (h) PDE と固有関数展開（既習）で非適切性を定量化できる。新概念は正則化と事前分布の対応。

### 3.13 第13章　ケーススタディ（16ページ）

双安定な遺伝子スイッチ（またはテレグラフモデル）を1つ選び、(1) スナップショットのみ、(2) ノイズつき積分観測の時系列、(3) 両方、の3条件で「何が識別でき、どの手法で、どの精度で推定できるか」を端から端まで実行する。MB6 への橋渡しであり、生物学的モデルの詳細と実データの前処理は MB6 が正本。

### 3.14 章別ページ数と演習数の一覧

| 章 | 序 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ページ | 8 | 20 | 22 | 26 | 24 | 22 | 28 | 30 | 20 | 26 | 24 | 24 | 24 | 16 |
| 演習数 | 5 | 8 | 8 | 10 | 8 | 6 | 12 | 10 | 8 | 10 | 8 | 8 | 8 | 3 |

合計は第I部 122ページ、第II部 192ページ、演習 112問。D32 で足した節（3.16。4ページ、演習4問）は、この表に含めない。含めると第I部 123ページ、第II部 195ページ、演習 116問になる。

### 3.15 数値実験の共通仕様と一覧

共通仕様: 乱数は `numpy.random.default_rng(seed)` で生成し、seed を本文と図の注に書く。OU 過程はオイラー法ではなく厳密な遷移分布で生成する（離散化誤差と統計誤差を混ぜないため）。各実験は「理論値、推定値、モンテカルロ標準誤差」の表を出力し、失敗条件に当たったら実装か理論のどちらかを疑って止まる。E1〜E7 は実行済み（付録B。E1 の $T=500$ は査読後の検証で追加）。E8 は査読後の検証で下表の設定を試行済み（付録 B.2）、E9〜E11 は設計のみ。

| ID | 章 | 目的 | 設定 | 比較する理論値 | 失敗条件 |
|---|---|---|---|---|---|
| E1 | 1・2 | OU の MLE の漸近正規性と有限標本の偏り | $\theta=1,\sigma=0.7$、刻み $0.002$、$T\in\{20,100,500\}$、反復3000 | $T\,\mathrm{Var}\to2\theta$、偏り $\approx2/T$ | $T=500$ で $T\,\mathrm{Var}/(2\theta)$ が $[0.9,1.15]$ の外 |
| E2 | 3 | オイラー擬似尤度の $\Delta$ 固定での偏り | $\theta=\sigma=1$、$\Delta\in\{0.5,0.1\}$、$n=4\times10^5$ | $(1-e^{-\theta\Delta})/\Delta$、$\sigma^2(1-e^{-2\theta\Delta})/(2\theta\Delta)$ | 相対誤差 3% 超 |
| E3 | 6 | 積分観測の $2/3$ 因子と MA(1) 構造 | $\sigma=1.3$、$\Delta=0.1$、$T=6000$、露光比 $\delta/\Delta\in\{1,0.5,0.2\}$ | 分散比 $1-\delta/(3\Delta)$、$\rho_1=\delta/(6\Delta-2\delta)$、$\rho_2=0$、$(\gamma_0+2\gamma_1)/(\sigma^2\Delta)=1$ | 分散比の誤差 0.01 超、$\rho_1$ の誤差 0.015 超 |
| E4 | 6 | 積分 OU に AR(1) を当てたときの偏りと操作変数型推定量 | $\theta=\sigma=1$、$\Delta\in\{0.05,0.2\}$、$T=4000$ | $\phi=\frac{(1-e^{-x})^2}{2(x-1+e^{-x})}$、$x=\theta\Delta$。$\gamma_2/\gamma_1=e^{-x}$ | $\phi$ の誤差 0.005 超 |
| E5 | 6 | 観測ノイズ下の実現分散の発散 | $\sigma=1,\omega=0.05,T=1$、$n=10^2,\dots,10^5$（ここでの $n$ は観測点の数で、間隔は $T/n$、増分は $n-1$ 個。増分の数を $n$ とする定理6.5・付録 A.5 と異なる） | $\sigma^2T\frac{n-1}{n}+2(n-1)\omega^2$、$\rho_1=-\frac{\omega^2}{\sigma^2T/n+2\omega^2}$ | 相対誤差 2% 超 |
| E6 | 6・7 | 積分 OU のカルマン厳密尤度の検証 | $\theta=0.8,\sigma=1.1,\Delta=0.3,n=40$ | ARMA(1,1) の自己共分散から作った多変量正規の対数尤度 | 差が $10^{-8}$ 超 |
| E7 | 8・9 | 識別不能性の可視化 | 回転 OU、$D=0.5$、$\omega\in\{0,2,7\}$ | 定常共分散 $DI$、時差相互共分散 $De^{-\tau}\sin\omega\tau$、$\omega$ と $\omega+2\pi/\Delta$ の遷移行列の一致 | 定常共分散が $\omega$ に依存したら実装誤り |
| E8 | 7 | 粒子フィルタの不偏性と分散 | 積分 OU＋ノイズ、$\theta=0.8,\sigma=1.1,\Delta=0.3,\omega=0.5$、系列長 $n=25$、$N\in\{100,400,1600\}$、データを固定して反復300以上（$\mathrm{Var}(\log\hat L_N)$ が1を超える設定では $\hat L_N/L$ の裾が重く、平均の比較が信頼できない） | カルマンの厳密値 $L$ に対し $E[\hat L_N/L]=1$、$E[\log\hat L_N]<\log L$、$\mathrm{Var}(\log\hat L_N)$ が1程度以下の範囲でおよそ $n/N$ に比例 | $\hat L_N/L$ の平均が1から標準誤差の4倍を超えて離れる |
| E9 | 8 | プロファイル尤度による診断 | $Y=\kappa X+\varepsilon$、$X$ は OU | $\kappa^2\sigma^2$ は識別可能、$\kappa$ と $\sigma$ の個別は不可 | 平坦な方向が現れない |
| E10 | 11 | CME の推測手法の比較 | 出生死滅、テレグラフ | 完全観測の MLE の漸近分散 $c_k^2/E[r_k]$ | — |
| E11 | 12 | FP 順問題の逆問題 | 双安定ポテンシャル、保存的差分 | 正則化なしで解が不安定になること | 総確率が保存されない差分は不採用 |

### 3.16 生存時間解析への応用として足すもの（4ページ、演習4問）

D32 で足した節である。生存モデルの定義と解釈はSV4、到達時刻の確率論とPDEはPR6第10・16章が正本で、PR9 は推測の一般論だけを書く。**SV4 の章は前提にしない**（前方参照のリンクだけを置く）。第1の到達点を読むときは飛ばしてよい。

| 章 | 足すもの | 頁 | 演習 |
|---|---|---|---|
| 第1章 | 例: 到達時刻で止めた連続観測の尤度。$dX=-\mu\,dt+\sigma\,dW$ が $x_0>0$ から $0$ に達する時刻を $T$、独立な打ち切りを $C$ とし、$x_0,\sigma$ は既知とする。$\mu$ のフィッシャー情報量は、経路全体を見ると $E[T\wedge C]/\sigma^2$。打ち切りがなく $\mu>0$ なら、到達時刻だけの情報量と等しい（$T$ が $\mu$ の十分統計量になる）。打ち切りがあると、経路のほうが多い | 1 | B1問 |
| 第7章 | 「イベントが起きた・起きなかった」という観測の重み $k(X)e^{-\int k}$、$e^{-\int k}$ を粒子フィルタに入れる。$\int k$ を時間で離散化すると、尤度推定量が不偏なのは、離散化したモデルの尤度に対してである。生存時間と縦断データを合わせたモデルでの使い方はSV4第8章へ送る | 1 | C1問 |
| 第8章 | 例: 到達時刻・消滅（killing）の時刻だけからの識別可能性。$(x_0,\mu,\sigma)$ の尺度、CIR過程の強度の尺度、2状態の切替（母数4つに対し、定常状態から出発した生存関数が決めるのは高々3つ）。消滅率に時刻の任意の関数を許すと、連続なハザードをもつどんな分布でも、潜在過程なしに再現できる | 0.5 | — |
| 第9章 | 生存者だけのスナップショットに、流束0の公式（定理9.1）を当てはめるとドリフトを誤る。区間 $(0,1)$ で両端吸収のブラウン運動（真のドリフトは0）では、見かけのドリフトが $\frac{\pi}{2}\cot\pi x$（$\sigma=1$）になる | 0.5 | C1問 |
| 第12章 | 例: 到達時刻の分布から初期分布を求める問題は線形の逆問題で、固有値 $\nu_n$ のモードの寄与は $e^{-\nu_nt}$ の速さで減る。両端吸収のブラウン運動では、$x_0$ と $1-x_0$ を到達時刻だけでは区別できず、どちらの端に達したかも観測すれば区別できる。境界を求める逆初到達問題はPR6第16章を参照する | 1 | C1問 |

## 4. 執筆時の数学的落とし穴

後続モデルが誤りやすい主張を「誤 → 正 → 理由・反例」の形で列挙する。各章の受入時に該当項目を必ず照合する。

1. **誤**: 連続観測なら有限区間 $[0,T]$ でもドリフトは正確に分かる。**正**: 分かるのは拡散係数だけで、ドリフトは $T\to\infty$（または小拡散、多数軌道）でなければ一致推定できない。**理由**: $\mathcal F_T$ 上で $P_\theta\sim P_{\theta'}$（定理1.1）。ドリフトつきブラウン運動では $\hat\mu=(X_T-X_0)/T$、$\mathrm{Var}(\hat\mu)=\sigma^2/T$ で、観測を細かくしても変わらない。
2. **誤**: 高頻度（$\Delta\to0$、$T$ 固定）にすればすべての母数が $\sqrt n$ で推定できる。**正**: 拡散母数だけが $\sqrt n$。ドリフト母数の収束率は $\sqrt{n\Delta_n}=\sqrt{T}$ である。
3. **誤**: オイラー擬似尤度推定量は一致推定量である。**正**: $\Delta$ 固定では不一致。OU で $\hat\theta\to(1-e^{-\theta\Delta})/\Delta<\theta$、$\hat\sigma^2\to\sigma^2(1-e^{-2\theta\Delta})/(2\theta\Delta)<\sigma^2$。一致性には $\Delta_n\to0$ と $n\Delta_n^p\to0$ 型の条件が要る。
4. **誤**: 充填漸近での拡散母数の推定量は漸近正規である。**正**: 一般には混合正規で、$\sqrt n(\hat\beta-\beta_0)\to\mathcal I^{-1/2}Z$（$\mathcal I=\frac{1}{2T}\int_0^T(\partial_\beta\sigma^2/\sigma^2)^2(X_t)dt$ は確率変数、$Z$ はそれと独立な標準正規）。信頼区間を作るには安定収束が必要で、分布収束だけではスチューデント化できない。$\partial_\beta\log\sigma^2(x,\beta_0)$ が $x$ によらなければ $\mathcal I$ は定数になる（$\sigma$ が定数母数の場合のほか、$\sigma^2=\beta(1+x^2)$ など）。$x$ によるときは、一般に道に依存する確率変数である。
5. **誤**: 尤度の確率積分 $\int(b_\theta/\sigma^2)(X)\,dX$ はどのリーマン和で近似してもよい。**正**: 左端点で評価する伊藤和でなければならない。中点・台形で評価すると $\frac12\int(b_\theta/\sigma^2)'\sigma^2dt$ だけずれる。OU では $\sum X_{t_i}(X_{t_{i+1}}-X_{t_i})$ と台形和の差が $\sigma^2T/2$ に収束する。
6. **誤**: 物理系をストラトノビッチ型でモデル化したなら、データから推定されるドリフトもストラトノビッチ型のドリフトである。**正**: 条件付き平均 $E[\Delta X\mid X]/\Delta$ に基づく推定量が推定するのは常に伊藤型のドリフト $b_{\rm Itô}=b_{\rm Strat}+\frac12\sigma\sigma'$（1次元）である。解釈の段階で変換する。
7. **誤**: 時間平均 $Y_i=\frac1\Delta\int X$ のデータは、ノイズの少ない点観測として扱ってよい。**正**: 増分の2乗和は二次変分の $2/3$ 倍にしかならず、増分はラグ1自己相関 $1/4$ をもち、観測列はマルコフでない。積分 OU に AR(1) を当てると $\theta$ も $\sigma^2$ も約 $2/3$ 倍になる（付録 A.4）。
8. **誤**: $2/3$ は積分観測に普遍的な定数である。**正**: 露光幅 $\delta$ が観測間隔 $\Delta$ に等しいときの値。一般には $1-\delta/(3\Delta)$。また $\Delta\to0$ の主要項であり、有限の $\Delta$ ではドリフトによる $O(\Delta)$ の補正が付く。
9. **誤**: 観測ノイズがあっても、頻度を上げれば実現分散は二次変分に収束する。**正**: $E[\mathrm{RV}_n]\approx[X]_T+2n\omega^2\to\infty$。$\mathrm{RV}_n/(2n)$ はノイズ分散 $\omega^2$ の一致推定量になる。ノイズ下での拡散係数推定の最適収束率は $n^{1/4}$ であり $\sqrt n$ ではない。
10. **誤**: 粒子フィルタの対数尤度推定量は不偏である。**正**: 不偏なのは尤度 $\hat L_N$ であり、$E[\log\hat L_N]\le\log L$（イェンセンの不等式）。PMMH の厳密性は $\hat L_N$ の不偏性に依る。粒子数を変えて対数尤度の値そのものを比較してはならない。
11. **誤**: PMMH は厳密な事後分布を与えるので、SDE の離散化誤差も消える。**正**: 潜在過程をオイラー法で進めているなら、狙っているのはオイラー離散化モデルの事後分布である。離散化幅を変えて感度を確認する。
12. **誤**: データ拡張 MCMC は補完点を増やすほど正確になる。**正**: 離散化誤差は減るが、拡散母数の連鎖の混合は補完点数に比例して悪化し、極限では動かなくなる（Roberts–Stramer）。再パラメータ化が必須。
13. **誤**: 定常分布から $U=-\log p_s$ としてポテンシャルが求まる。**正**: 勾配型ドリフト $b=-\nabla U$ かつ加法的等方ノイズ $a=2DI$ のときに限り $-\log p_s=U/D+$ 定数で、決まるのは $U/D$ である。乗法的ノイズの1次元では $-\log p_s=\log a-\int2b/a$ となる。非勾配系では定常確率流 $J_s\ne0$ が残り、$D\nabla\log p_s$ はドリフトと一致しない。
14. **誤**: 詳細釣り合いの破れ（定常確率流）はスナップショットから検出できる。**正**: できない。回転 OU $dX=(-X+\omega\Omega X)dt+\sqrt{2D}\,dW$ の定常分布は任意の $\omega$ で $N(0,DI)$。検出には時差相関 $E[X_1(t)X_2(t+\tau)]=De^{-\tau}\sin\omega\tau$ などの軌道情報が要る。
15. **誤**: 周辺分布の時系列 $p_t$ が分かればドリフトが決まる。**正**: 拡散係数が既知でも、決まるのは $L^2(p_t)$ での勾配場への射影だけで、$\nabla\cdot w_t=0$ なる $w_t$ について $b+w_t/p_t$ は同じ $p_t$ を与える。さらに増殖・死滅があると、密度の変化を流れと増殖のどちらにも帰せられる。
16. **誤**: フィッシャー情報行列が正則なら大域的に識別可能、特異なら識別不能。**正**: 正則性から言えるのは局所識別可能性だけ。特異でも識別可能な例がある（$N(\theta^3,1)$ の $\theta=0$）。同値になるのは階数が近傍で一定という正則性のもとである。
17. **誤**: $\Delta$ 固定の離散観測から連続時間の線形モデルが一意に決まる。**正**: 決まるのは $e^{-A\Delta}$ と遷移の共分散で、$A$ の固有値の虚部は $2\pi/\Delta$ の整数倍だけ不定になり得る（エイリアシング）。別解の拡散行列は $A_kS+SA_k^\top$（$S$ は定常共分散）に固定されるので、これが半正定値にならない別解は排除される。等方拡散の回転 OU ではすべての別解が残り、拡散行列が強く非等方なら1つも残らないことがある。振動的な系（負のフィードバックをもつ遺伝子回路）で実害がある。
18. **誤**: ランペルティ変換でいつでも拡散係数を1にできる。**正**: 1次元では $\sigma>0$ が滑らかなら可能だが、多次元では $\sigma^{-1}$ に可積分条件が要り、一般には不可能。
19. **誤**: モーメント方程式は閉じているので厳密に解ける。**正**: 閉じることが保証されるのは傾向関数が状態について高々1次の場合。2分子反応があると一般に $k$ 次モーメントの方程式に $k+1$ 次が現れ、閉じるのは一方向カスケードなど特別な構造の場合に限る。打ち切り（モーメント閉包）は近似で、負の分散を与え得る。
20. **誤**: LNA や化学ランジュバン方程式は CME の近似として常に使える。**正**: 系のサイズが大きく単峰のときの近似。低コピー数、二峰性、分岐点近傍では破綻する。LNA の周辺分布はガウスなので双安定を表現できない。化学ランジュバン方程式の解は負になり得て、その先では傾向関数の平方根 $\sqrt{a_k(X)}$ が定義できない。
21. **誤**: 多数の細胞の時系列をつないで1本の長い軌道とみなせば $T$ を稼げる。**正**: 細胞間で母数が異なる（外因性ノイズ）と、集団平均と時間平均が一致しない。個体差を無視すると、個体差由来のばらつきが拡散係数や遅い時間スケールに吸収される。混合効果モデルにする。
22. **誤**: 初到達時刻データから閾値 $S$、ドリフト $\mu$、拡散 $\sigma$ がすべて推定できる。**正**: 逆ガウス分布の密度は $(S/\sigma,\mu/\sigma)$ のみに依存し、$(S,\mu,\sigma)\mapsto(cS,c\mu,c\sigma)$ で不変。1つを固定して正規化する。$\mu<0$ では $P(\tau<\infty)=e^{2\mu S/\sigma^2}<1$ で、分布は欠損をもつ。
23. **誤**: プロファイル尤度の信頼区間はいつでも $\chi^2_1$ の閾値で作れる。**正**: 母数が境界にある場合（速度定数 $=0$、ノイズ分散 $=0$）や非識別の場合は $\chi^2$ 近似が成り立たない。
24. **誤**: 二次変分への収束は任意の分割列で概収束する。**正**: 一般には確率収束である。概収束には入れ子の分割や刻み幅の総和可能性などの追加条件が要る。
25. **誤**: OU の MLE は有限標本でも不偏に近い。**正**: 平均回帰の強さは系統的に過大評価される。連続観測・平均既知・定常初期分布では偏りはおよそ $2/T$（数値検算で $T=20$ のとき $+0.102$、$T=100$ のとき $+0.022$）。遅い系ほど相対的な偏りが大きい。
26. **誤**: イベント時刻をたくさん集めれば、潜在過程の母数はすべて決まる。**正**: 決まるのは、尺度を除いた組などに限られる。写像「母数→イベント時刻の分布」が単射でないからである（3.16節の第8章の例）。
27. **誤**: 生存している個体だけの軌道やスナップショットから、ドリフトをそのまま推定できる。**正**: 生存という条件がつくので、軌道では $b+a\,\partial_x\log u$（$u$ は残り時間の生存確率）、スナップショットでは流束0の仮定が破れた値が得られる。イベントを含めた尤度を使う。

## 5. 参考文献

著者・題名・出版社または誌名・年は記憶に基づいて記した。巻号・ページは確認できていないので書いていない。後続モデルは本文で引用する前に一次情報で書誌を確認すること。特に自信が弱いものに「要確認」を付した。角括弧は対応する章。

### 5.1 書籍

- Kutoyants, Yu. A. *Statistical Inference for Ergodic Diffusion Processes*. Springer, 2004. [1, 2, 10]
- Kutoyants, Yu. A. *Identification of Dynamical Systems with Small Noise*. Kluwer, 1994. [序]
- Liptser, R. S., Shiryaev, A. N. *Statistics of Random Processes I, II* (2nd ed.). Springer, 2001. [1, 7]
- Prakasa Rao, B. L. S. *Statistical Inference for Diffusion Type Processes*. Arnold, 1999. [1〜3]
- Iacus, S. M. *Simulation and Inference for Stochastic Differential Equations: With R Examples*. Springer, 2008. [3〜5]
- Kessler, M., Lindner, A., Sørensen, M. (eds.) *Statistical Methods for Stochastic Differential Equations*. CRC Press, 2012. [3, 4, 6]
- Fuchs, C. *Inference for Diffusion Processes: With Applications in Life Sciences*. Springer, 2013. [3, 5, 11]
- Jacod, J., Protter, P. *Discretization of Processes*. Springer, 2012. [3, 6]
- Aït-Sahalia, Y., Jacod, J. *High-Frequency Financial Econometrics*. Princeton University Press, 2014. [3, 6]
- Särkkä, S. *Bayesian Filtering and Smoothing*. Cambridge University Press, 2013. [7]
- Särkkä, S., Solin, A. *Applied Stochastic Differential Equations*. Cambridge University Press, 2019. [7]
- Chopin, N., Papaspiliopoulos, O. *An Introduction to Sequential Monte Carlo*. Springer, 2020. [7]
- Wilkinson, D. J. *Stochastic Modelling for Systems Biology* (3rd ed.). CRC Press, 2018. [11]
- Engl, H. W., Hanke, M., Neubauer, A. *Regularization of Inverse Problems*. Kluwer, 1996. [12]
- Kaipio, J., Somersalo, E. *Statistical and Computational Inverse Problems*. Springer, 2005. [12]
- Nickl, R. *Bayesian Non-linear Statistical Inverse Problems*. EMS Press, 2023. [10, 12]
- Santambrogio, F. *Optimal Transport for Applied Mathematicians*. Birkhäuser, 2015. [9]
- Pavliotis, G. A. *Stochastic Processes and Applications*. Springer, 2014. [1, 9]
- 吉田朋広『数理統計学』朝倉書店、2006（シリーズ名は要確認）。[2]

### 5.2 論文

- 離散観測の漸近論 [3]: Florens-Zmirou (1989) "Approximate discrete-time schemes for statistics of diffusion processes", *Statistics*。Yoshida (1992) "Estimation for diffusion processes from discrete observation", *J. Multivariate Anal.*。Kessler (1997) "Estimation of an ergodic diffusion from discrete observations", *Scand. J. Statist.*。Dohnal (1987) "On estimating the diffusion coefficient", *J. Appl. Probab.*。Genon-Catalot, Jacod (1993) "On the estimation of the diffusion coefficient for multi-dimensional diffusion processes", *Ann. Inst. H. Poincaré Probab. Statist.*。Gobet (2001) "Local asymptotic mixed normality property for elliptic diffusion: a Malliavin calculus approach", *Bernoulli*。Gobet (2002) "LAN property for ergodic diffusions with discrete observations", *Ann. Inst. H. Poincaré Probab. Statist.*。Sørensen, Uchida (2003) "Small-diffusion asymptotics for discretely sampled stochastic differential equations", *Bernoulli*。Dacunha-Castelle, Florens-Zmirou (1986) "Estimation of the coefficients of a diffusion from discrete observations", *Stochastics*（要確認）。
- 有限標本の偏り [1]: Tang, Chen (2009) "Parameter estimation and bias correction for diffusion processes", *J. Econometrics*（要確認）。Yu (2012) "Bias in the estimation of the mean reversion parameter in continuous time models", *J. Econometrics*（要確認）。
- 遷移密度の近似と推定関数 [4]: Aït-Sahalia (2002) "Maximum likelihood estimation of discretely sampled diffusions: a closed-form approximation approach", *Econometrica*。Bibby, Sørensen (1995) "Martingale estimation functions for discretely observed diffusion processes", *Bernoulli*。Kessler, Sørensen (1999) "Estimating equations based on eigenfunctions for a discretely observed diffusion process", *Bernoulli*。Forman, Sørensen (2008) "The Pearson diffusions: a class of statistically tractable diffusion processes", *Scand. J. Statist.*。
- シミュレーションに基づく方法 [5]: Pedersen (1995) "A new approach to maximum likelihood estimation for stochastic differential equations based on discrete observations", *Scand. J. Statist.*。Durham, Gallant (2002) "Numerical techniques for maximum likelihood estimation of continuous-time diffusion processes", *J. Bus. Econom. Statist.*。Beskos, Roberts (2005) "Exact simulation of diffusions", *Ann. Appl. Probab.*。Beskos, Papaspiliopoulos, Roberts, Fearnhead (2006) "Exact and computationally efficient likelihood-based estimation for discretely observed diffusion processes", *J. R. Stat. Soc. B*。Roberts, Stramer (2001) "On inference for partially observed nonlinear diffusion models using the Metropolis–Hastings algorithm", *Biometrika*。
- 積分観測と観測ノイズ [6]: Gloter (2000) "Discrete sampling of an integrated diffusion process and parameter estimation of the diffusion coefficient", *ESAIM Probab. Statist.*。Gloter (2006) "Parameter estimation for a discretely observed integrated diffusion process", *Scand. J. Statist.*。Ditlevsen, Sørensen (2004) "Inference for observations of integrated diffusion processes", *Scand. J. Statist.*。Gloter, Jacod (2001) "Diffusions with measurement errors I, II", *ESAIM Probab. Statist.*。Zhang, Mykland, Aït-Sahalia (2005) "A tale of two time scales: determining integrated volatility with noisy high-frequency data", *J. Amer. Statist. Assoc.*。Jacod, Li, Mykland, Podolskij, Vetter (2009) "Microstructure noise in the continuous case: the pre-averaging approach", *Stochastic Process. Appl.*。Barndorff-Nielsen, Hansen, Lunde, Shephard (2008) "Designing realized kernels to measure the ex post variation of equity prices in the presence of noise", *Econometrica*（flat-top 型）。同 (2009) "Realized kernels in practice: trades and quotes", *Econometrics J.*（非負値を保証する型）。
- フィルタリングと PMCMC [7]: Andrieu, Doucet, Holenstein (2010) "Particle Markov chain Monte Carlo methods", *J. R. Stat. Soc. B*。Andrieu, Roberts (2009) "The pseudo-marginal approach for efficient Monte Carlo computations", *Ann. Statist.*。Doucet, Pitt, Deligiannidis, Kohn (2015) "Efficient implementation of Markov chain Monte Carlo when using an unbiased likelihood estimator", *Biometrika*。Toni ら (2009) "Approximate Bayesian computation scheme for parameter inference and model selection in dynamical systems", *J. R. Soc. Interface*。
- 識別可能性 [8]: Rothenberg (1971) "Identification in parametric models", *Econometrica*。Raue ら (2009) "Structural and practical identifiability analysis of partially observed dynamical models by exploiting the profile likelihood", *Bioinformatics*。Phillips (1973) "The problem of identification in finite parameter continuous time models", *J. Econometrics*。Peccoud, Ycart (1995) "Markovian modeling of gene-product synthesis", *Theor. Popul. Biol.*。Hansen, Sargent (1983) "The dimensionality of the aliasing problem in models with rational spectral densities", *Econometrica*（エイリアシングの別解の個数。定理の仮定は要確認）。Ditlevsen, De Gaetano (2005) "Mixed effects in stochastic differential equation models", *REVSTAT*（個体差つき SDE）。
- 周辺分布からの推測 [9]: Weinreb, Wolock, Tusi, Socolovsky, Klein (2018) "Fundamental limits on dynamic inference from single-cell snapshots", *PNAS*。Jordan, Kinderlehrer, Otto (1998) "The variational formulation of the Fokker–Planck equation", *SIAM J. Math. Anal.*。Schiebinger ら (2019) "Optimal-transport analysis of single-cell gene expression identifies developmental trajectories in reprogramming", *Cell*。Hashimoto, Gifford, Jaakkola (2016) "Learning population-level diffusions with generative RNNs", ICML（要確認）。Lavenant, Zhang, Kim, Schiebinger (2024) "Toward a mathematical theory of trajectory inference", *Ann. Appl. Probab.*。
- ノンパラメトリック・モデル選択・適合度 [10]: Florens-Zmirou (1993) "On estimating the diffusion coefficient from discrete observations", *J. Appl. Probab.*。Bandi, Phillips (2003) "Fully nonparametric estimation of scalar diffusion models", *Econometrica*。Gobet, Hoffmann, Reiß (2004) "Nonparametric estimation of scalar diffusions based on low frequency data", *Ann. Statist.*。Dalalyan (2005) "Sharp adaptive estimation of the drift function for ergodic diffusions", *Ann. Statist.*。Uchida (2010) "Contrast-based information criterion for ergodic diffusion processes from discrete observations", *Ann. Inst. Statist. Math.*。Hong, Li (2005) "Nonparametric specification testing for continuous-time models with applications to term structure of interest rates", *Rev. Financ. Stud.*。
- ジャンプ過程 [11]: Munsky, Khammash (2006) "The finite state projection algorithm for the solution of the chemical master equation", *J. Chem. Phys.*。Golightly, Wilkinson (2005) "Bayesian inference for stochastic kinetic models using a diffusion approximation", *Biometrics*。Golightly, Wilkinson (2011) "Bayesian parameter inference for stochastic biochemical network models using particle Markov chain Monte Carlo", *Interface Focus*。Komorowski, Finkenstädt, Harper, Rand (2009) "Bayesian inference of biochemical kinetic parameters using the linear noise approximation", *BMC Bioinformatics*。Fearnhead, Giagos, Sherlock (2014) "Inference for reaction networks using the linear noise approximation", *Biometrics*。
- 逆問題と初到達時刻 [12]: Stuart (2010) "Inverse problems: a Bayesian perspective", *Acta Numerica*。Lee, Whitmore (2006) "Threshold regression for survival analysis: modeling event times by a stochastic process reaching a boundary", *Statist. Sci.*。

## 6. 依存関係と正本の割当

### 6.1 前提と後続

- 前提: PR4（伊藤の公式、オイラー・丸山法）、PR5（ギルサノフの定理、エルゴード性、弱解）、PR3 第12章（連続版マルチンゲール中心極限定理、安定収束）、PR6（FP 方程式、境界条件、固有関数展開）、ST1（LAN、推定関数の一般論）、M7（コンパクト作用素。第12章のみ）、MB2（CME。第11章のみ）。
- 後続: MB6（数理生物学の逆問題。PR9 の後に書く）、SV4 第8章（PR9 第7章の状態空間モデルを使う）、SV4 第3・8・9章（PR9 第8章の識別可能性を引用する。第9章は第7章のフィルタの主張も引用する）、SIM（実装テンプレート）。PR9 は SV4 と MB6 を前提にしない。第12章で触れる閾値回帰と、第13章で触れる生物学的モデルの詳細は、SV4・MB6 への前方参照だけにする。
- 3.16節に足した内容は、PR5 第6章（消滅つき拡散）、PR6 第8・10章（固有関数展開、初到達時刻）、PR3 第6章（計数過程の強度）を引用する。PR6 第16章と SV4 は前方参照だけにする。
- PR5 が未完成でも第1章は書ける。ギルサノフの定理を仮定つきの定理として引用し、PR5 完成後にリンクを張る。

### 6.2 正本の所在

| 概念 | 正本 | PR9 での扱い |
|---|---|---|
| ギルサノフの定理、ノビコフ条件 | PR5 | 引用して尤度に使う。再証明しない |
| 連続版マルチンゲール中心極限定理、安定収束の定義と基本性質 | PR3 第12章（証明は PR4 第4章） | 引用。混合正規極限のスチューデント化は PR9 第3章が正本 |
| エルゴード定理、不変分布の存在 | PR5（確率論）、PR6（解析） | 引用 |
| LAN・LAMN の定義、畳み込み定理、推定関数とゴダンベ情報量の一般論 | ST1 | 拡散過程への適用を書く |
| 拡散過程の漸近枠組みの表、ギルサノフ尤度、擬似尤度、積分観測、観測ノイズ | **PR9** | 正本 |
| カルマンフィルタ、隠れマルコフモデルの前向き計算、粒子フィルタ、PMCMC、ABC | **PR9 第7章** | 正本。コードの雛形は SIM。EM アルゴリズムの正本は既存教材 |
| 識別可能性の定義と拡散過程の識別可能性、周辺分布からの推測の数学 | **PR9 第8・9章** | 正本。ODE モデルの構造的・実用的識別可能性の判定手順は MB6 第2・3章が正本 |
| 初到達時刻分布の導出（逆ガウス、吸収境界つき FP） | PR6 第10章（2つの出口・逆初到達問題は第16章） | 第12章ではスケール不変性と逆問題としての側面のみ |
| イベントの有無を観測に入れたフィルタ | 離散時間は **PR9 第7章**。連続時間は PR7 第II部第6章 | 生存モデルとしての使い方は SV4 第8・9章 |
| 閾値回帰、共変量、打ち切りの扱い、ハザードの形状 | SV4 | リンクのみ |
| 計数過程の尤度の一般形 | SV2 | 第11章で反応ネットワークに特化して使う |
| CME、ギレスピー法、LNA の導出 | MB2 | 引用。LNA とカルマンによる**推測**は PR9 第11章が正本 |
| 遺伝子発現モデル固有の推定（テレグラフモデル、scRNA-seq の技術ノイズ、GRN 推定、RNA velocity） | MB6 | 第13章で接続するのみ |
| JKO スキーム、勾配流としての FP | PR6 | 第9章で推測の文脈から再訪 |
| 準ポテンシャル | PR5 第12章 | 第9章で $-\log p_s$ との違いのみ |
| 連続時間の非線形フィルタ | PR7 第II部第6章 | 扱わない（離散時間のカルマン・粒子フィルタだけを扱う）。ザカイ方程式を SPDE として扱う適切性は PR8 |
| 確率過程の統計的推測の概観（時系列・点過程を含む） | ST1 | ST1 は一般論と短い例にとどめ、拡散過程の詳細は PR9 に送る |

リンク方針: 正本以外の冊では、定理の主張を2〜3行で要約して `[[正本ノート名#見出し]]` でリンクし、証明は再掲しない。記法が異なる場合はその場で対応を1行注記する。SV4・MB6・ST1 と PR9 のあいだで同じ導出を2回書かないよう、付録Aの導出は PR9 に置き、他冊からは結果だけを引く。

## 7. 既存教材との重複・補完関係

- `13_確率解析/確率微分方程式・フォッカープランク方程式/フォッカープランク方程式調査_1021.md`（開いて確認した）。1次元 FP 方程式をドリフト $a(x,t)$、拡散 $b^2(x,t)$ の記法で書き、力学側・確率論側の2つの読み方と、遺伝子発現（$a=k-\gamma x$、$b^2=k+\gamma x$）と分子モーターの2例を扱う。推測・逆問題の内容は含まないので重複はない。新教材の記法との対応は「旧 $a$ ＝ 新 $b$、旧 $b^2$ ＝ 新 $a=\sigma^2$、旧 $\gamma$ ＝ 新 $\delta_m$（分解速度）」で、記号が入れ替わるため参照時に必ず注記する。この遺伝子発現の例は出生死滅過程の化学ランジュバン近似にあたり、PR9 第9章（定常分布からは $k/\delta_m$ しか決まらない）と第11章（厳密な定常分布ポアソン$(k/\delta_m)$ との比較）で再利用する。
- 同じフォルダに「SDE・生成作用素・半群・フォッカープランク方程式・マルチンゲールの接続」「エルゴード性・定常分布への収束・関数不等式」「大偏差原理、フレイドリン・ヴェンツェル理論、準ポテンシャルと遷移率」「代表的SDEカタログ」などのノートが存在することをファイル名で確認した。本作業の指示の範囲外なので内容は読んでいない。PR9 第1・2・9章の前提と重なる可能性が高く、執筆時に後続モデルが開いて正本の所在を確定すること。
- 学習者の自作参考書（数理統計学、医療統計学）は本作業では開いていない。1.3 の対応表を書く際に、独立同分布の最尤法の漸近論が自作参考書のどこにあるかを確認してリンクする。

## 8. 作成順序・優先順位と章別執筆指示

### 8.1 順序

研究直結度と前提関係から、章番号順ではなく次の順で書く。

1. **第1段（研究の最短経路）**: 序章 → 第1章 → 第3章の (a)(e) → 第6章 → 第7章 → 第8章 → 第9章。付録Aの導出がそのまま第1・6・9章の核になる。
2. **第2段**: 第11章 → 第12章 → 第13章。第11章は MB2 の CME の章の後に書く。MB6 は第II部の後に書くので、第13章は MB6 を待たない。
3. **第3段**: 第2章 → 第3章の残り → 第4章 → 第5章 → 第10章。理論の完全性のための章で、急がない。

### 8.2 全章共通の受入基準

- すべての定理・命題に仮定と漸近枠組み（3.0 の表の行）が書かれている。
- 収束の種類（概収束、確率収束、分布収束、安定収束）が区別されている。
- 4節の該当項目に反する記述がない。
- 数値実験は seed を明記し、理論値・推定値・モンテカルロ標準誤差の表があり、失敗条件に当たっていない。
- 共通記法 $(b,\sigma,a=\sigma\sigma^\top)$ に従い、他冊の正本を再証明していない。

### 8.3 章別の執筆指示と受入基準

| 章 | 執筆指示 | 章固有の受入基準 |
|---|---|---|
| 序 | 3.0 の表を載せ、各行に1段落の説明と生物学での対応例を付ける | 表の6行すべてに「何が推定できないか」が書かれている |
| 1 | 付録 A.1、A.2 を本文化。1.3 の対応表から入る | OU の MLE が確率積分を使わない形でも書かれている。E1 が合格 |
| 2 | OU で3領域を完全に証明し、一般論は仮定と方針 | $\theta_0<0$ の極限を導出している。ヒストグラムが理論と整合 |
| 3 | 付録 A.3 を本文化。ケスラー展開は2次まで導出 | 定理3.2 に $n\Delta_n^p\to0$ の由来の説明がある。E2 が合格 |
| 4 | 命題4.1 の証明と OU・CIR の固有関数 | 可積分性の仮定を明記し、$dX=(1+X^2)dW$ の反例を載せる。CIR の数値比較がある |
| 5 | 命題5.1 をブラウン運動で証明 | 補完点数と自己相関時間の図がある |
| 6 | 付録 A.4、A.5 を本文化し、露光幅 $\delta$ の一般化まで載せる | $2/3$、$1/4$、$1-\delta/(3\Delta)$ の導出が付録Aと一致。E3〜E6 が合格 |
| 7 | カルマンは完全証明、粒子フィルタの不偏性は帰納法で証明 | 対数尤度が不偏でないことを明記。E8 が合格 |
| 8 | 定義を先に確定し、例を5つ以上 | $N(\theta^3,1)$ の反例とエイリアシングの例がある。E9 が合格 |
| 9 | 付録 A.6、A.7 を本文化 | 定理9.4 の証明に境界項が消える条件が書かれている。E7 が合格 |
| 10 | 率の定理は引用にとどめ、偏りと分散の主要項を導出 | 引用した率に出典がある。未確認の率は「要確認」のまま残す |
| 11 | 完全観測の尤度と FSP の誤差評価を証明 | LNA の破綻例がある |
| 12 | 随伴法の勾配公式を証明 | 順問題と逆問題で離散化を変えている |
| 13 | 1モデルで3条件を比較 | 条件ごとに識別できる母数の一覧表がある |

## 9. 未決事項・ユーザー確認事項

1. **分冊**: PR9 を1冊2部構成（本設計）とするか、PR9a（完全観測の理論）と PR9b（部分観測・識別可能性・逆問題）に分けるか。研究優先なら PR9b を先に独立して読める形にする利点がある。
2. **保存先フォルダ名**: `13_確率解析/SDEの統計的推測と逆問題/` でよいか（canonical-paths の更新が必要）。
3. **想定する実データの型**: 蛍光タイムラプス（積分観測とノイズ）、scRNA-seq などのスナップショット、その両方のうち、研究で主に扱うのはどれか。第6章と第9章の配分に影響する。
4. **「積分観測」の具体形**: 露光時間内の時間平均（$Y_i=\frac1\delta\int X$）か、安定なレポーターの蓄積（$dZ=(\kappa X-\gamma_ZZ)dt$）か。数学的には後者が線形フィルタを通した観測で、前者の一般化として扱える。どちらを主例にするか。
5. **ベイズ推測の比重**: PMCMC・ABC をどこまで実装まで扱うか。頻度論的な漸近理論との配分。
6. **実装言語**: Python（NumPy/SciPy）を既定とする想定。R の YUIMA や Stan、Julia を併用するか。
7. **連続時間の非線形フィルタ**（決定済み。ザカイ方程式、クシュナー・ストラトノビッチ方程式）の正本は PR7 第II部第6章に置く。
8. **CME の推測の正本**（決定済み）は PR9 第11章（手法）と MB6（モデル固有の適用）に分ける。

## 付録A 数理的核心の先行導出

後続モデルが第1・3・6・9章を書く際の核となる導出を先に書いておく。ここに書いた式は本文で再導出してよいが、結果が食い違った場合はどちらかが誤りなので必ず原因を特定する。

### A.1 連続観測の尤度と OU 過程の MLE

1次元で $dX_t=b_\theta(X_t)dt+\sigma(X_t)dW_t$（$\sigma>0$ は既知）とし、$P_0$ をドリフトなしの $dX_t=\sigma(X_t)dW_t$ の法則とする。定理1.1 の仮定のもとで

$$
\ell_T(\theta)=\log\frac{dP_\theta}{dP_0}\bigg|_{\mathcal F_T}
=\int_0^T\frac{b_\theta(X_t)}{\sigma^2(X_t)}\,dX_t-\frac12\int_0^T\frac{b_\theta^2(X_t)}{\sigma^2(X_t)}\,dt
$$

である。オイラー近似で見ると、1ステップの密度比は $N(x+b\Delta,\sigma^2\Delta)$ と $N(x,\sigma^2\Delta)$ の比 $\exp\{b\,\Delta X/\sigma^2-b^2\Delta/(2\sigma^2)\}$ で、正規化定数が打ち消し合うので積が収束する。$\sigma$ が異なる2つのモデルでは正規化定数の比 $(\sigma_1/\sigma_2)^n$ が残って発散または0に収束する。これが「ドリフトの違いは同値、拡散係数の違いは特異」の初等的な説明である。

OU 過程 $dX=-\theta X\,dt+\sigma\,dW$ では $\ell_T(\theta)=-\frac{\theta}{\sigma^2}\int_0^TX\,dX-\frac{\theta^2}{2\sigma^2}\int_0^TX^2dt$ より

$$
\hat\theta_T=-\frac{\int_0^TX_t\,dX_t}{\int_0^TX_t^2\,dt}
=\frac{\sigma^2T+X_0^2-X_T^2}{2\int_0^TX_t^2\,dt},
\qquad
\hat\theta_T-\theta_0=-\sigma\,\frac{\int_0^TX_t\,dW_t}{\int_0^TX_t^2\,dt}
$$

となる（2番目の等号は伊藤の公式 $\int_0^TX\,dX=\frac12(X_T^2-X_0^2-\sigma^2T)$）。$M_T=\int_0^TX\,dW$ は二次変分 $\langle M\rangle_T=\int_0^TX^2dt$ のマルチンゲールである。

- $\theta_0>0$（エルゴード的）: エルゴード定理により $\langle M\rangle_T/T\to\sigma^2/(2\theta_0)$ a.s.、マルチンゲール中心極限定理により $M_T/\sqrt T\to N(0,\sigma^2/(2\theta_0))$ in law。スラツキーの補題から

$$
\sqrt T(\hat\theta_T-\theta_0)\to N(0,\,2\theta_0)\quad\text{in law}.
$$

フィッシャー情報量は単位時間あたり $I(\theta)=E_{\mu_\theta}[X^2]/\sigma^2=1/(2\theta)$ で、漸近分散は $\sigma$ に依存しない。

- $\theta_0=0$（零再帰）: $X_0=0$ のときブラウン運動のスケーリングにより、任意の $T$ で法則として厳密に $T\hat\theta_T=(1-B_1^2)/(2\int_0^1B_s^2ds)$（$B$ は標準ブラウン運動）。収束率は $T$、極限は非正規。
- $\theta_0<0$（過渡的）: $a=|\theta_0|$ とおく。$e^{-aT}X_T\to Z\sim N(X_0,\sigma^2/(2a))$ a.s.、$e^{-2aT}\int_0^TX^2dt\to Z^2/(2a)$、$e^{-aT}M_T$ は $Z$ と独立な標準正規 $N$ を用いて $ZN/\sqrt{2a}$ に安定収束する。よって $e^{aT}(\hat\theta_T-\theta_0)\to-\sigma\sqrt{2a}\,N/Z$ in law で、$X_0=0$ なら $2a$ 倍の標準コーシー分布である。フィッシャー情報量が確率変数 $Z^2$ に比例する LAMN の典型例。

有限標本では $\hat\theta_T$ は上向きに偏る。$\theta_0=1$ の数値検算で偏りは $T=20$ のとき $+0.102$、$T=100$ のとき $+0.022$ であり、$2/T$ とよく合う（付録B）。

### A.2 識別の非対称性

(i) 二次変分 $[X]_t=\int_0^t\sigma^2(X_s)ds$ は経路の汎関数であり、1本の経路から全ての $t\le T$ について（細分割の極限として）得られる。$\sigma$ が連続なら $t$ で微分して、経路が訪れた範囲の $\sigma^2(x)$ が決まる。したがって拡散係数が異なる2つのモデルは、どれだけ短い区間でも経路を見れば区別できる（互いに特異）。

(ii) ドリフトつきブラウン運動 $X_t=X_0+\mu t+\sigma W_t$ では $\ell_T(\mu)=\frac{\mu}{\sigma^2}(X_T-X_0)-\frac{\mu^2T}{2\sigma^2}$ で、経路は端点を通じてしか尤度に入らない。$\hat\mu=(X_T-X_0)/T\sim N(\mu,\sigma^2/T)$、フィッシャー情報量は $T/\sigma^2$ である。観測をいくら細かくしても情報は増えない。

(iii) 等間隔 $n$ 個の増分 $N(b\Delta,\sigma^2\Delta)$ で数えると、$\sigma^2$ の情報量は $n/(2\sigma^4)$、$b$ の情報量は $n\Delta/\sigma^2=T/\sigma^2$。前者は観測点数、後者は観測期間で決まる。序章の表の収束率 $\sqrt n$ と $\sqrt{n\Delta_n}$ はここから来る。

### A.3 オイラー擬似尤度の極限（$\Delta$ 固定）

OU 過程の厳密な離散時間表現は $X_{t_{i+1}}=e^{-\theta\Delta}X_{t_i}+\eta_i$、$\eta_i\sim N\bigl(0,\sigma^2(1-e^{-2\theta\Delta})/(2\theta)\bigr)$ である。オイラー対比関数の最小化は最小二乗法 $1-\hat\theta\Delta=\sum X_{t_i}X_{t_{i+1}}/\sum X_{t_i}^2$ に一致し、エルゴード定理により右辺は $e^{-\theta\Delta}$ に概収束する。したがって $n\to\infty$（$\Delta$ 固定）で

$$
\hat\theta\to\frac{1-e^{-\theta\Delta}}{\Delta}=\theta-\frac{\theta^2\Delta}{2}+O(\Delta^2),
\qquad
\hat\sigma^2\to\sigma^2\,\frac{1-e^{-2\theta\Delta}}{2\theta\Delta}=\sigma^2\bigl(1-\theta\Delta+O(\Delta^2)\bigr)
$$

となり、どちらも過小である。偏りの次数 $O(\Delta)$ が、高頻度漸近での $n\Delta_n^3\to0$（ドリフト）、$n\Delta_n^2\to0$（拡散）という条件を生む。

### A.4 積分観測：$2/3$ 因子、MA(1) 構造、ARMA(1,1)

**設定。** $X_t=X_0+\sigma W_t$、$Y_i=\frac1\Delta\int_{(i-1)\Delta}^{i\Delta}X_s\,ds$ とする。

**手順1（区間内の分解）。** 区間 $[s,s+\Delta]$ について確率フビニにより

$$
\frac1\Delta\int_s^{s+\Delta}(X_u-X_s)\,du=\frac\sigma\Delta\int_s^{s+\Delta}(s+\Delta-u)\,dW_u,
\qquad
X_{s+\Delta}-\frac1\Delta\int_s^{s+\Delta}X_u\,du=\frac\sigma\Delta\int_s^{s+\Delta}(u-s)\,dW_u .
$$

第 $i$ 区間について前者を $V_i=Y_i-X_{(i-1)\Delta}$、後者を $U_i=X_{i\Delta}-Y_i$ と書く。伊藤の等長性から

$$
\mathrm{Var}(U_i)=\mathrm{Var}(V_i)=\frac{\sigma^2}{\Delta^2}\int_0^\Delta v^2\,dv=\frac{\sigma^2\Delta}{3},
\qquad
\mathrm{Cov}(U_i,V_i)=\frac{\sigma^2}{\Delta^2}\int_0^\Delta v(\Delta-v)\,dv=\frac{\sigma^2\Delta}{6}.
$$

検算: $U_i+V_i=X_{i\Delta}-X_{(i-1)\Delta}$ の分散は $\frac13+\frac13+\frac26=1$ 倍の $\sigma^2\Delta$ で正しい。

**手順2（増分）。** $D_i=Y_{i+1}-Y_i=U_i+V_{i+1}$ で、$U_i$ と $V_{i+1}$ は異なる区間のブラウン増分で作られるので独立である。ゆえに

$$
\mathrm{Var}(D_i)=\frac23\sigma^2\Delta,\qquad
\mathrm{Cov}(D_i,D_{i+1})=\mathrm{Cov}(V_{i+1},U_{i+1})=\frac16\sigma^2\Delta,\qquad
\mathrm{Cov}(D_i,D_{i+k})=0\ (k\ge2).
$$

増分列は自己相関 $\rho_1=1/4$ の MA(1) であり、$T=n\Delta$ を固定して $n\to\infty$ とすると $\sum_iD_i^2\to\frac23\sigma^2T$（$L^2$ 収束）。長期分散は $\gamma_0+2\gamma_1=\sigma^2\Delta$ となるので、$\frac32\sum D_i^2$ と $\sum(D_i^2+2D_iD_{i+1})$ はともに $\sigma^2T$ の一致推定量である。

**露光幅 $\delta\le\Delta$ への一般化。** $Y_i=\frac1\delta\int_{i\Delta-\delta}^{i\Delta}X_s\,ds$ なら、$D_i$ は「窓 $i$ の後半部分（分散 $\sigma^2\delta/3$）」「窓の間のブラウン増分（分散 $\sigma^2(\Delta-\delta)$）」「窓 $i+1$ の前半部分（分散 $\sigma^2\delta/3$）」の独立和で、

$$
\mathrm{Var}(D_i)=\sigma^2\Bigl(\Delta-\frac\delta3\Bigr),\qquad
\mathrm{Cov}(D_i,D_{i+1})=\frac{\sigma^2\delta}{6},\qquad
\rho_1=\frac{\delta}{6\Delta-2\delta}.
$$

$\delta=\Delta$ で $2/3$ と $1/4$、$\delta\to0$ で点観測に戻る。長期分散は $\delta$ によらず $\sigma^2\Delta$ である。一般の拡散過程では $\sigma^2$ を $\sigma^2(X_{i\Delta})$ に置き換えた式が $\Delta\to0$ の主要項として成り立つ（Gloter 2000。剰余項の次数は要確認）。

**積分 OU 過程。** 定常 OU 過程（自己共分散 $\frac{\sigma^2}{2\theta}e^{-\theta|h|}$）の積分観測について、$x=\theta\Delta$ とおくと

$$
\gamma_Y(0)=\frac{\sigma^2}{2\theta}\cdot\frac{2(x-1+e^{-x})}{x^2},\qquad
\gamma_Y(k)=\frac{\sigma^2}{2\theta}\cdot\frac{(1-e^{-x})^2}{x^2}\,e^{-(k-1)x}\quad(k\ge1).
$$

$k\ge1$ では $\gamma_Y(k+1)=e^{-x}\gamma_Y(k)$ だが $k=0$ では成り立たないので、$Y$ は AR 係数 $e^{-\theta\Delta}$ の ARMA(1,1) である。これを点観測とみなして AR(1) を当てはめると、係数は

$$
\phi=\frac{\gamma_Y(1)}{\gamma_Y(0)}=\frac{(1-e^{-x})^2}{2(x-1+e^{-x})}=1-\frac23x+\frac5{18}x^2+O(x^3)
$$

に収束し、$-\log\phi/\Delta\to\frac23\theta$、残差分散$/\Delta\to\frac23\sigma^2$（$\Delta\to0$）となる。時間スケールが $3/2$ 倍遅く見え、定常分散 $\sigma^2/(2\theta)$ だけは正しく出るので、当てはまりの良さからは誤りに気づけない。正しい推定は $e^{-\theta\Delta}=\gamma_Y(2)/\gamma_Y(1)$（1期前の $Y$ を操作変数に使うことに相当）か、次の厳密尤度による。

**状態拡大とカルマンフィルタ。** $J_i=\int_{(i-1)\Delta}^{i\Delta}X_s\,ds$、状態を $(X_{i\Delta},J_i)$ とすると、$Y_i=J_i/\Delta$ は線形ガウス状態空間モデルの観測になる。

$$
\begin{align*}
X_{(i+1)\Delta}&=e^{-x}X_{i\Delta}+\eta_i, &
J_{i+1}&=\frac{1-e^{-x}}{\theta}X_{i\Delta}+\zeta_i,\\
\mathrm{Var}(\eta_i)&=\frac{\sigma^2(1-e^{-2x})}{2\theta}, &
\mathrm{Var}(\zeta_i)&=\frac{\sigma^2}{\theta^2}\Bigl[\Delta-\frac{2(1-e^{-x})}{\theta}+\frac{1-e^{-2x}}{2\theta}\Bigr],\\
\mathrm{Cov}(\eta_i,\zeta_i)&=\frac{\sigma^2}{2\theta^2}(1-e^{-x})^2. &&
\end{align*}
$$

導出は $\zeta_i=\frac\sigma\theta\int_0^\Delta(1-e^{-\theta(\Delta-s)})dW_s$、$\eta_i=\sigma\int_0^\Delta e^{-\theta(\Delta-s)}dW_s$ と伊藤の等長性による。この状態空間モデルのカルマン尤度と、上の $\gamma_Y$ から作った多変量正規尤度が $10^{-13}$ の精度で一致することを確認した（付録B）。積分観測は「拡大状態の一部だけを見る部分観測」であり、拡大した系は雑音が $X$ 成分にしか入らない退化した拡散である。

### A.5 観測ノイズ

$Z_i=X_{t_i}+\varepsilon_i$（$i=0,\dots,n$）、$\varepsilon_i$ は $X$ と独立な独立同分布で平均0、分散 $\omega^2$、4次モーメント有限とする。$\Delta_iZ=\Delta_iX+\varepsilon_{i+1}-\varepsilon_i$ より

$$
E\Bigl[\sum_{i}(\Delta_iZ)^2\Bigr]=E\Bigl[\sum_i(\Delta_iX)^2\Bigr]+2n\omega^2,
\qquad
\mathrm{Cov}(\Delta_iZ,\Delta_{i+1}Z)=\mathrm{Cov}(\Delta_iX,\Delta_{i+1}X)-\omega^2 .
$$

実現分散は $n$ に比例して発散し、増分のラグ1自己相関は $-1/2$ に近づく。積分観測（露光幅 $\delta$）とノイズが同時にあるブラウン運動モデルでは $\gamma_0=\sigma^2(\Delta-\delta/3)+2\omega^2$、$\gamma_1=\sigma^2\delta/6-\omega^2$ となり、$\gamma_1$ の符号でどちらが支配的かが分かる。$\gamma_0+2\gamma_1=\sigma^2\Delta$ はノイズがあっても成り立つので $\sum(D_i^2+2D_iD_{i+1})$ の期待値は $\sigma^2T$ に近いが、ノイズ項 $2\sum(\varepsilon_{i+1}\varepsilon_{i+2}-\varepsilon_i\varepsilon_{i+2})$ の分散が $n\omega^4$ の次数で残るため、$T$ 固定・$n\to\infty$ では一致推定量にならない。二重スケールや pre-averaging が必要になる理由である。

### A.6 定常分布のスナップショットから決まるもの

**1次元。** 定常 FP 方程式は $J'=0$、$J=bp_s-\frac12(ap_s)'$。反射壁または自然境界で流束が0なら $J\equiv0$ で、

$$
b=\frac{(a\,p_s)'}{2p_s}=\frac{a'}{2}+\frac a2(\log p_s)',\qquad
p_s(x)=\frac{C}{a(x)}\exp\Bigl(\int^x\frac{2b}{a}\Bigr).
$$

$p_s$ が与えるのは $b$ と $a$ のあいだの1本の関係式だけである。特に $(b,a)\mapsto(cb,ca)$ で $p_s$ は不変で、時間スケールは決まらない。既存ノートの出生死滅モデル（$b=k-\delta_mx$、$a=k+\delta_mx$）では $2b/a$ が $k/\delta_m$ と $x$ だけの関数なので、定常分布から決まるのは $k/\delta_m$ だけである。

**多次元。** $a=2DI$ とすると定常条件は $\nabla\cdot J_s=0$、$J_s=bp_s-D\nabla p_s$、すなわち $b=D\nabla\log p_s+J_s/p_s$。$\nabla\cdot\tilde J=0$ を満たす任意の $\tilde J$ について $b+\tilde J/p_s$ は同じ定常方程式を満たす。

**回転 OU 過程。** $\Omega=\begin{pmatrix}0&-1\\1&0\end{pmatrix}$、$dX=(-X+\omega\Omega X)dt+\sqrt{2D}\,dW$ とする。$p_s=N(0,DI)$ とおくと $\nabla\cdot(\omega\Omega x\,p_s)=\omega(\mathrm{tr}\,\Omega)p_s+\omega(\Omega x)\cdot\nabla p_s=0$（$\Omega x\perp x$）なので、定常分布は $\omega$ によらず $N(0,DI)$、定常確率流は $J_s=\omega\Omega x\,p_s$ である。一方、

$$
E[X_1(t)X_2(t+\tau)]=De^{-\tau}\sin\omega\tau,\qquad
X_{t+\Delta}\mid X_t=x\ \sim\ N\bigl(e^{-\Delta}R(\omega\Delta)x,\ D(1-e^{-2\Delta})I\bigr)
$$

（$R(\varphi)$ は角 $\varphi$ の回転行列）であり、軌道データなら $\omega$ が見える。ただし遷移分布は $\omega\mapsto\omega+2\pi/\Delta$ で不変なので、$\Delta$ 固定の離散観測では $\omega$ は $2\pi/\Delta$ を法としてしか決まらない。

### A.7 周辺分布の時系列から決まるもの

$\partial_tp=-\nabla\cdot(bp)+D\Delta p$（$D$ は既知、$p_t>0$ は滑らか）とする。流速 $v_t=b-D\nabla\log p_t$ を使うと連続の式 $\partial_tp+\nabla\cdot(pv)=0$ になり、周辺分布の時系列が与えるのは $\nabla\cdot(p_tv_t)$ だけである。

**命題（勾配成分の一意性）。** $\nabla\cdot(p\nabla\Phi_1)=\nabla\cdot(p\nabla\Phi_2)$ で、$\Phi=\Phi_1-\Phi_2$ が $\nabla\Phi\in L^2(p)$ と無限遠（または境界）で $\Phi\,p\,\nabla\Phi$ の流束が消える条件を満たすなら、部分積分により

$$
\int p\,|\nabla\Phi|^2\,dx=-\int\Phi\,\nabla\cdot(p\nabla\Phi)\,dx=0
$$

となり $\nabla\Phi_1=\nabla\Phi_2$（$p$-a.e.）。

**帰結。**

1. $v_t=-\nabla\Phi_t+w_t/p_t$（$\nabla\cdot w_t=0$）という $L^2(p_t)$ での直交分解のうち、周辺分布が決めるのは勾配成分だけである。$b$ を $b+w_t/p_t$ に替えても $p_t$ は変わらない。
2. ドリフトが勾配型 $b=-\nabla\Psi$ で $D$ が既知なら、$v_t=-\nabla(\Psi+D\log p_t)$ は勾配場なので $(p_t,\partial_tp_t)$ から一意に決まり、$\nabla\Psi$ が $\{p_t>0\}$ 上で識別できる。定常状態でも $\nabla\Psi=-D\nabla\log p_s$ として決まる。
3. $D$ が未知なら定常分布からは $\Psi/D$ しか決まらないが、過渡的な分布は時間スケールを運ぶ。OU 過程 $dX=-\theta X\,dt+\sqrt{2D}\,dW$ では $p_t=N(m_t,v_t)$、$\dot m=-\theta m$、$\dot v=-2\theta v+2D$ なので、初期分布が定常分布でなければ $\theta$ と $D$ がともに決まる。
4. 自律的なドリフトでも不定性は残る。ポテンシャルと初期分布が回転対称なら $p_t$ は動径関数で、$\nabla\cdot(\Omega x\,p_t)=\Omega x\cdot\nabla p_t=0$ より、$b=-\nabla U(|x|)+\omega\Omega x$ はすべての $\omega$ で同じ $p_t$ を与える。

**経路測度から見た勾配型の特別さ。** $R$ を $X_0+\sqrt{2D}\,W$ の法則とする。$b=-\nabla\Psi$ のときギルサノフの定理と伊藤の公式 $\int_0^T\nabla\Psi\cdot dX=\Psi(X_T)-\Psi(X_0)-D\int_0^T\Delta\Psi\,dt$ から

$$
\frac{dP}{dR}\bigg|_{\mathcal F_T}=\exp\Bigl(-\frac{\Psi(X_T)-\Psi(X_0)}{2D}+\int_0^TV(X_t)\,dt\Bigr),\qquad
V=\frac12\Delta\Psi-\frac{|\nabla\Psi|^2}{4D}
$$

となり、密度が「端点の関数」と「各時刻の位置だけの関数の時間積分」で書ける。非勾配のドリフトでは $\int b\cdot dX$ がこの形に還元できず、周辺分布に現れない確率積分が残る。周辺分布を拘束条件として $R$ に対する相対エントロピーを最小化する経路測度（シュレーディンガー問題の解）はこの形の密度をもち、勾配型ドリフトの SDE の法則がその最小化解として特徴づけられる、というのが Lavenant らの理論の骨格である（定理の正確な仮定は要確認）。JKO スキームや Waddington-OT は、この構造を時間離散の最適輸送として実装したものと位置づけられる。

**増殖・死滅との交絡。** $\partial_t\rho=-\nabla\cdot(b\rho)+D\Delta\rho+g\rho$ では、任意の候補 $\tilde b$ に対して $\tilde g_t=(\partial_t\rho+\nabla\cdot(\tilde b\rho)-D\Delta\rho)/\rho$ とおけば同じ $\rho_t$ が再現される。定常状態で $g$ を時間によらない関数に限っても、$b=-\nabla\Psi$ のもとで $\nabla\cdot(\rho\nabla\Psi)=-D\Delta\rho-g\rho$ は「$g$ を決めれば $\Psi$ が決まる」関係でしかない（Weinreb らの議論）。増殖率についての外部情報（細胞周期の指標、系譜追跡）なしには識別できない。

### A.8 初到達時刻データ

ドリフト $\mu>0$、拡散 $\sigma$ のブラウン運動が $0$ から出発して閾値 $S>0$ に初めて達する時刻 $\tau$ の密度は

$$
f(t)=\frac{S}{\sigma\sqrt{2\pi t^3}}\exp\Bigl(-\frac{(S-\mu t)^2}{2\sigma^2t}\Bigr)
$$

（逆ガウス分布。平均 $m=S/\mu$、形状母数 $\lambda=S^2/\sigma^2$）で、$(S/\sigma,\mu/\sigma)$ だけに依存する。打ち切りのない標本での MLE は $\hat m=\bar t$、$1/\hat\lambda=\frac1n\sum_i(1/t_i-1/\bar t)$。事象時刻だけからは経路の空間スケールが決まらないので、$S=1$ または $\sigma=1$ と正規化する。共変量と打ち切りを入れた回帰モデルは SV4 が正本である。符号の規約は文書ごとに違う。設計書 B3（SV4）は $X_t=x_0-\mu t+\sigma W_t$ が $0$ に達する時刻（$\mu>0$ で必ず到達）、「SDEの応用索引」§10 は $X_t=x_0+\mu t+\sigma W_t$ が $0$ に達する時刻（$\mu<0$ で必ず到達）を使う。$S=x_0$ とし、索引の $\mu$ だけ符号を変えればここの式に一致する。

## 付録B 数値検算の記録

検算スクリプトはリポジトリ外の作業領域で実行した（B.2 の末尾の1件だけは `s6_prop41_counterexample.py` として置いた）。再現に必要な設定を記す。乱数は `numpy.random.default_rng` を使用。

### B.1 積分観測と観測ノイズ（seed 20261223）

ブラウン運動、$\sigma=1.3$、$\Delta=0.1$、$T=6000$、$\Delta$ あたり40ステップの厳密な増分から台形則で窓平均を計算。

| $\delta/\Delta$ | 分散比（理論） | $\rho_1$（理論） | $\rho_2$（理論 0） | $(\gamma_0+2\gamma_1)/(\sigma^2\Delta)$（理論 1） |
|---|---|---|---|---|
| 1.0 | 0.6697（0.6667） | 0.2437（0.2500） | −0.0018 | 0.9962 |
| 0.5 | 0.8355（0.8333） | 0.0962（0.1000） | −0.0013 | 0.9963 |
| 0.2 | 0.9343（0.9333） | 0.0325（0.0357） | −0.0015 | 0.9951 |

自己相関の標準誤差は約 $0.004$。3つの $\delta$ は同じ経路を使っているので誤差は独立でない。

積分 OU 過程（$\theta=\sigma=1$、$T=4000$）に AR(1) を当てはめた結果: $\Delta=0.05$ で $\hat\phi=0.9682$（理論 0.9674）、残差分散$/\Delta=0.628$（理論 0.632）、$\gamma_2/\gamma_1$ による $\hat\theta=0.97$。$\Delta=0.2$ で $\hat\phi=0.8749$（理論 0.8771）、残差分散$/\Delta=0.544$（理論 0.540）、$\hat\theta=1.03$。$\Delta=0.2$ では残差分散の比が $2/3$ ではなく $0.54$ になり、$2/3$ が $\Delta\to0$ の極限値であることが分かる。

観測ノイズ（$\sigma=1$、$\omega=0.05$、$T=1$、反復200）: $n=10^2,10^3,10^4,10^5$ で実現分散の平均は $1.49,\ 6.00,\ 50.9,\ 500.8$（理論 $1.485,\ 5.994,\ 50.99,\ 501.0$）、ラグ1自己相関は $-0.177,\ -0.419,\ -0.490,\ -0.499$（理論 $-0.167,\ -0.417,\ -0.490,\ -0.499$）。

### B.2 OU 過程の推定量、カルマン尤度、回転 OU 過程（seed 20261224）

- 連続観測の MLE（$\theta=1$、$\sigma=0.7$、刻み $0.002$、定常初期分布、反復3000）: $T=20$ で偏り $+0.102$（$2/T=0.100$）、$T\,\mathrm{Var}=2.45$。$T=100$ で偏り $+0.022$（$2/T=0.020$）、$T\,\mathrm{Var}=2.15$。理論値 $2\theta=2$ へ上から近づく。査読後の検証（seed 7、厳密な遷移、刻み $0.02$ の台形則、反復3000）では $T=500$ で偏り $+0.0038\pm0.0012$（$2/T=0.004$）、$T\,\mathrm{Var}/(2\theta)=1.05$ で合格範囲内。モンテカルロを使わない1次元積分による厳密値は、$T=20,100,500$ で偏り $0.0975,\ 0.0199,\ 0.0040$、$T\,\mathrm{Var}/(2\theta)=1.193,\ 1.040,\ 1.008$。
- オイラー擬似尤度（$\theta=\sigma=1$、$n=4\times10^5$）: $\Delta=0.5$ で $\hat\theta=0.789$（理論 0.787）、$\hat\sigma^2=0.632$（理論 0.632）。$\Delta=0.1$ で $\hat\theta=0.963$（理論 0.952）、$\hat\sigma^2=0.907$（理論 0.906）。
- 過渡的 OU 過程（$a=1$、$\sigma=1$、$X_0=0$、$T=8$、反復4000）: $e^{aT}(\hat a-a)/(2a)$ の 25・50・75・90% 点は $-1.18,\ -0.10,\ 0.91,\ 2.96$（標準コーシー分布は $-1,\ 0,\ 1,\ 3.08$）。裾と尺度は合うが、中央値と下側四分位が標準誤差の約4倍だけ負側にずれている。有限 $T$ の補正（$-Te^{-aT}/Z^2$ 型の項が負側にずらす）と整合する向きで、残りは標本誤差と見られる。査読後の検証（$T=12$、反復2万、seed 9）では 10・25・50・75・90% 点が $-3.10,\ -1.02,\ 0.00,\ 1.02,\ 3.13$（標準コーシー分布は $-3.08,\ -1,\ 0,\ 1,\ 3.08$）となり、極限と一致した。
- 積分 OU 過程のカルマン尤度（$\theta=0.8$、$\sigma=1.1$、$\Delta=0.3$、$n=40$）: 対数尤度 $-27.97574587$、自己共分散から作った多変量正規の対数尤度との差 $1.1\times10^{-13}$。
- 回転 OU 過程（$D=0.5$）: $\omega\in\{0,2,7\}$ のすべてで定常共分散は $0.5I$（リヤプノフ方程式の数値解）。時差 $\tau=0.4$ の相互共分散の非対称成分は大きさが $2De^{-\tau}\sin\omega\tau$ と一致（スクリプトは回転の向きが逆の規約 $-(I+\omega\Omega)x$ で実行したため符号は反転している）。$\Delta=0.5$ で $\omega=1$ と $\omega=1+2\pi/\Delta$ の遷移行列の差は $3\times10^{-16}$。
- 実験 E8 の試行（3.15 の設定、データ4組、反復は $N=100,400,1600$ で 2000・1000・300）: $\hat L_N/L$ の平均はすべて1から標準誤差の1.5倍以内。$\mathrm{Var}(\log\hat L_N)$ は $N=100$ で $0.46$〜$0.86$、$N=1600$ で $0.03$〜$0.04$、$N\,\mathrm{Var}/n$ は $1.7$〜$3.4$（主にデータの組によって変わる）。$\omega=0.2$、$N=50$ では分散が $3$〜$12$ になり、平均の比較に使えない。
- 命題4.1 の反例（3.4 節 (e)。$dX=(1+X^2)dW$、$X_0=1$）: $y=\arctan x$ の座標で後退方程式を解くと、$E_1[X_t]$ は $t=0.25,0.5,1,2$ で $0.821,\ 0.567,\ 0.268,\ 0.060$ と減り、固有値0の恒等式が与える $1$ にならない（初期値を $\vert x\vert\le K$ で切った値で、$K=100$ と $1000$ の差は $10^{-4}$ 以下）。有界な汎関数 $E_1[\sin(\arctan X_1)]$ は差分解 $0.158$、モンテカルロ（seed 20261224、2万本）$0.159\pm0.003$ で一致した。

### B.3 未検証の主張

- 有限標本の偏り $2/T$ の漸近展開としての導出と文献の帰属（値そのものは B.2 の厳密計算と一致する）。
- 高頻度漸近の条件 $n\Delta_n^2\to0$、$n\Delta_n^3\to0$、$n\Delta_n^p\to0$ の各論文への割当。
- 充填漸近の混合正規極限、Gloter の定理、二重スケール・pre-averaging・実現カーネルの収束率、連続観測の最小最大率（いずれも文献からの記憶で、原論文との照合をしていない）。
- 小拡散の漸近論で $\varepsilon$ と $n$ に課す条件の正確な形（3.0 の表）。
- 定理9.5（相対エントロピー最小化による特徴づけ）の正確な仮定。
- 命題4.1 の反例（3.4 節 (e)）の数値での裏付けは B.2 の末尾。区間 $[0,\Delta]$ の1つの $\Delta$ だけで恒等式が成り立つ可能性も、3.4 節の議論（繰り返しとエルゴード性）で除かれる。
- 実験 E9〜E11 は設計のみで未実行。
- 5節の参考文献の書誌（巻号・ページは未記載。「要確認」を付したものは年・誌名も未確認）。
