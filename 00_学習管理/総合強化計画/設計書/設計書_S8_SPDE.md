---
tags:
  - 確率偏微分方程式
  - 時空ホワイトノイズ
  - 確率熱方程式
  - mild解
  - 教材設計
source: AI作成（Claude Opus 5.6）
created: 2026-12-24
updated: 2026-12-24
---

# 設計書 S8: 確率偏微分方程式（PR8）

> [!note] この設計書の範囲
> PR8『確率偏微分方程式入門：無限次元の確率解析と確率場』の正式な設計書。[[SPDE入門_核心導出]]（以下「核心ノート」）の §11〜§13 にある章構成案を置き換える。核心ノートの証明済みの部分は本文の骨格として使う。
> 「検算」と書いた数値は、付録A の3本のスクリプトで計算し直したものである。

> [!warning] ユーザー確認事項（DPDE）
> Issue #7 §10.1 の「DPDE等との関係」の DPDE は意味が確定していない。この設計書では**決定論的PDEと解釈**する（[[決定事項と根拠]] D11）。別の意味であれば、第0章と第10章に節を足す。

## 1. 位置づけと設計思想

### 1.1 1つの方程式を解き切ってから広げる

この冊の問いは「SDEの状態が関数になると、何が変わるか」である。答えの大半は、次の1本の方程式で計算できる。

$$
dX = \Delta X\,dt + dW,\qquad X(0)=x_0\in L^2(D)
$$

固有関数で展開すると、各モードは独立なOrnstein–Uhlenbeck（OU）過程になる。学習者が知っている対象だけで、存在条件、次元の制約、道の滑らかさ、不変測度、数値解法の次数、パラメータの識別可能性が全部決まる。そこで次の方針をとる。

1. **線形の確率熱方程式を第0〜5・12章で完結させる。** ここまでが先に書く部分で、空間モデルを使わなくても単独で読む価値がある。
2. **残りの章は、必要になってから書く。** 着手条件は §2.2 に章ごとに定める。
3. **半群の方法を主軸にする。** 変分法と確率場の方法は「何が新しく扱えるか」という問いから導入する。3流儀を同じ重さで並べない。
4. **解の概念は2軸で書く。** 「解析的に弱、確率論的に強」のように必ず2語で書く。
5. **特異SPDEは、なぜ繰り込みが要るかまでを計算で示し、解の構成は引用にとどめる。** 境界は §3.14 に定める。
6. **証明の深さを明示する。** ラベルは [[品質基準・執筆規約]] §2.3 の【証明】【証明の方針】【形式的導出】【引用】【数値確認のみ】を使う。

### 1.2 1本の級数が全体を貫く

Dirichlet Laplacian の固有値を $\lambda_k$ とすると、級数 $\sum_k1/\lambda_k$ は $d=1$ のときだけ収束する。この1つの事実が、別々の章に別の顔で現れる。本文では章が変わるたびに、この表へ戻る。

| 章 | 問い | $\sum_k1/\lambda_k<\infty$（$d=1$） | $=\infty$（$d\ge2$） |
|---|---|---|---|
| 4 | 時空ホワイトノイズで解は関数か | $L^2(D)$ 値の解がある | $L^2(D)$ 値の解はない |
| 4 | $N(0,(-2A)^{-1})$ は $L^2(D)$ 上の測度か | Brown橋の $1/\sqrt2$ 倍 | 負の指数のSobolev空間の上の測度 |
| 11 | $u^3$ は定義できるか | できる | 繰り込みが要る |
| 13 | 反応率 $\rho$（$\Delta u+\rho u$）は $T$ 固定で識別できるか | できない（法則が同値） | できる |
| 13 | RDMEで格子を細かくしたときの平均反応時間 | 有限の極限がある | 発散する（反応が消える） |

最後の2行は、確率熱方程式の本ではあまり並べて書かれない。どちらも第4章の級数がそのまま使えるので、章をまたぐ伏線にする（証明は §3.13）。

### 1.3 既習知識で短縮できる箇所と、新しく身につける考え方

| 既習・先行冊の内容 | 使い方 |
|---|---|
| 変数分離、固有関数展開、Green関数 | モード分解、補題4.3（Green関数の展開）の計算に直接使う |
| 定数変化法（Duhamelの公式） | mild解の定義そのもの |
| OU過程（PR4-7） | 各モードの解、定常分散、遷移 |
| Gauss級数、Karhunen–Loève展開（M7-26） | 引用して使う。証明し直さない |
| 陰的Euler法・安定性（PR4-9,10） | 第12章。ノイズの係数だけが新しい |

新しい考え方は次の5つである。(i) ノイズは状態空間の元でなくてよい（円筒Wiener過程）。(ii) 解が関数になるかどうかが空間次元で決まる。(iii) 確率畳み込みはマルチンゲールではない。(iv) 分散が2倍違うだけのGauss測度が互いに特異になる。(v) 格子を細かくしても収束しないことが、誤差ではなくモデルの性質でありうる。

## 2. 冊子の概要

### 2.1 諸元と章の一覧

| 項目 | 内容 |
|---|---|
| ID・書名 | PR8『確率偏微分方程式入門：無限次元の確率解析と確率場』 |
| 分量 | 340頁（序章＋13章＋付録）。先に書く部分152頁、保留180頁、付録8頁 |
| 難易度 | 修士〜研究の入口 |
| 保存先 | `13_確率解析/` 配下。冊ごとのフォルダ名は PR4〜PR6 の決定に合わせる |
| 到達目標（先に書く部分） | 線形SPDEの解の存在・正則性・不変測度を、次元と境界条件を指定して計算できる。解の概念を2軸で区別できる。離散化の係数と収束次数を、理論値つきの実験で確かめられる |
| 到達目標（全体） | 非線形方程式がどの理論で扱えるかを判断し、扱えない理由を説明できる |

印は、◎ 先に書く、△ 着手条件つきで保留、である。

| 章 | 題 | 印 | 頁 | 演習 A/B/C/D | 核心ノート |
|---|---|---|---|---|---|
| 0 | 序論：SPDEの3つの由来と全体の地図 | ◎ | 8 | 3/2/0/0 | §1.1、§8.1 |
| 1 | 関数解析の準備（引用と、Laplacianの固有値） | ◎ | 14 | 4/4/1/0 | §0、§4.3 |
| 2 | Gauss測度の二分法と時空ホワイトノイズ | ◎ | 20 | 4/5/2/0 | §1.3、§2.1、§4.6 |
| 3 | Hilbert空間値Wiener過程と確率積分 | ◎ | 26 | 4/5/3/0 | §2 |
| 4 | 線形方程式：確率畳み込みと確率熱方程式 | ◎ | 38 | 5/7/4/1 | §4、§6.5 |
| 5 | 解の概念 | ◎ | 14 | 3/4/1/0 | §5 |
| 12 | 数値解法 | ◎ | 32 | 4/6/3/1 | §9 |
| 6 | 半線形方程式 | △ | 30 | 4/6/3/1 | §6.1〜6.3 |
| 7 | 確率場の方法と乗法的ノイズ | △ | 28 | 4/5/3/1 | §3.3、§7.1 |
| 8 | 変分法 | △ | 26 | 4/5/3/0 | §3.2、§8.3 |
| 9 | 長時間挙動と準安定性 | △ | 28 | 4/5/3/1 | §4.5、§6.3 |
| 10 | 粒子系・フィルタリングとSPDE | △ | 22 | 3/5/2/1 | §8.2〜8.4 |
| 11 | 特異SPDEへの展望 | △ | 18 | 3/4/2/0 | §6.4、§7.2、§7.3 |
| 13 | 空間モデルと統計的推測 | △ | 28 | 4/6/3/2 | §10 |
| 付録 | 非等方型の連続性定理、換算表、記号表 | ◎ | 8 | — | §4.4、§4.6 |

演習は先に書く部分が76問、保留が87問、合計163問である。

核心ノート §11 の案から変えた点とその理由は次のとおり。

- **第1章を28頁から14頁に減らした。** トレース級・Hilbert–Schmidt作用素、半群、Sobolev空間、Karhunen–Loève展開の正本は M7 第8・13・14・16・26章である。PR8 では引用し、M7 が書かない「領域の固有値とmin-max」だけを証明する。
- **第4章と第12章をそれぞれ2頁増やした。** この2章が冊の中心で、数値実験の理論値もここから出る。
- **章の合計を340頁に合わせた。** 旧案は表題340頁、章の合計346頁、付録込み358頁で食い違っていた。

### 2.2 保留する章の着手条件

| 章 | 書き始める条件（すべて満たすこと） | それまでの代わり |
|---|---|---|
| 6 | 第4・5章が検証に合格。空間的な反応拡散モデル（MB4-8）か第9・13章を書く予定がある | 核心ノート §6 |
| 7 | 第6章の合格。乗法的ノイズ（分枝・集団遺伝・KPZ）を扱う必要がある | 核心ノート §3.3、§6.2 |
| 8 | M7-19（Gelfandの三つ組）と PR8-5 の合格。準線形方程式か、第10章のZakai方程式を扱う | 核心ノート §3.2 |
| 9 | 第6章と PR5-8・PR5-12 の合格 | 核心ノート §4.5、§6.3 |
| 10 | PR7 の平均場SDEの章とフィルタリングの章（PR7-II-6）の合格。第8章の合格 | 核心ノート §8 |
| 11 | 第6章の合格。文献を読むための準備として必要になったとき | 核心ノート §6.4、§7 |
| 13 | 第12章と PR9-1、MB2-8 の合格。推測の節だけなら第4章と PR9-1 で書ける | 核心ノート §10 |

> [!note] 保留は「作らない」ではない
> SPDEは Issue #7 が範囲に挙げている。要件から外すかどうかはユーザーが決める（[[全体カリキュラム統合設計]] §1.4）。

### 2.3 共通規約

- **方程式の基準形**は $dX=\Delta X\,dt+dW$、$D=(0,\pi)$、Dirichlet条件とする。$e_k(x)=\sqrt{2/\pi}\sin kx$、$\lambda_k=k^2$。$\tfrac12\Delta$ の文献から引くときは付録の換算表を通す。
- 一般係数は $du=\theta\,\partial_x^2u\,dt+\sigma\,dW$。$\theta$ はこの冊では拡散係数である。物理の拡散係数 $D$ と同じものだが、領域 $D$ との衝突を避けるため、領域は第13章では $\Lambda$ と書く。
- 小ノイズは $dX=(\cdots)dt+\sqrt\varepsilon\,dW$、準ポテンシャルは $V=2\Delta\mathcal E$（D18）。$\sqrt{2\varepsilon}\,dW$ と書く文献とは $\varepsilon_{\text{本書}}=2\varepsilon_{\text{文献}}$ で換算する。
- Fourier変換は $\hat f(\xi)=\int f(x)e^{-i\xi\cdot x}dx$。
- 用語は用語辞書（`.agents/terminology/`）に従う。ホワイトノイズ、ゆらぎ、強圧的、繰り込み、傾向関数 $a_r$（添字つき）とする。regularity structures と paracontrolled distributions は訳さない。
- 乱数は `numpy.random.default_rng`、系列は `SeedSequence.spawn`。合否は [[品質基準・執筆規約]] §7.3 の2条件（ずれと分解能）で決める。

## 3. 各章の詳細

各章の項目は、(a) 定理と仮定、(b) 証明の扱い、(c) 例、(d) 反例、(e) 演習の核、(f) 数値実験、の順に書く。

### 3.0 第0章　序論：SPDEの3つの由来と全体の地図（◎、8頁）

- **内容**：SPDEが現れる3つの道。(i) 決定論的PDEに空間的なノイズが加わる。(ii) 粒子系の経験測度のゆらぎ。(iii) 観測で条件付けた分布の時間発展。
- **決定論的PDEとの区別（DPDEの節）**：Fokker–Planck方程式は「法則」の決定論的PDEで、SPDEは「確率場そのもの」の方程式である。SDEの法則、平均場SDEの法則、有限粒子の経験測度、共通ノイズつきの条件付き法則、フィルタリング、SPDEの法則を、未知量・方程式の種類・ノイズの入り方で比べる表を置く（核心ノート §8.1）。
- **反例**：「確率が関係するPDEはSPDE」は偽。$\partial_tp=L^*p$ には $\omega$ が入らない。
- **演習の核**：与えられた6本の方程式を、SDE・決定論的PDE・SPDEに分類する。
- **数値実験**：なし。確率熱方程式の1本の道と、その各点の分散（決定論的な量）を並べた図を1枚置く。

### 3.1 第1章　関数解析の準備（◎、14頁）

- **引用してよいもの**（主張・仮定・リンクだけ）：コンパクト自己共役作用素のスペクトル定理とmin-max原理（M7-8）、Hilbert–Schmidt作用素と $L^2$ 核（M7-8）、$C_0$ 半群と生成作用素（M7-13）、解析半群の平滑化 $\Vert(-A)^\alpha e^{tA}\Vert\le C_\alpha t^{-\alpha}$（M7-14）、$H_0^1$ と Rellich の定理（M7-16）、Bochner積分と閉作用素の交換（M7-18）。
- (a)(b)
  - **定理1.1（領域単調性）**：$D'\subset D$ が空でない有界開集合なら、Dirichlet固有値は $\lambda_k(D)\le\lambda_k(D')$。【証明】ゼロ拡張で $H_0^1(D')\subset H_0^1(D)$ とみなし、min-max原理を使う。
  - **定理1.2**：有界開集合 $D\subset\mathbb R^d$ で $\sum_k\lambda_k^{-s}<\infty\iff s>d/2$。【証明】立方体の内外から挟む。Weylの漸近式は【引用】で、証明には使わない。
  - **定義1.3**：$\Vert u\Vert_{H^s}^2:=\sum_k\lambda_k^s\langle u,e_k\rangle^2$。この冊では $H^s$ を常にこの意味で使う。境界が滑らかなら、$0\le s<1/2$ では通常のSobolev空間と一致し、$s=1$ では $H_0^1$ に一致する【引用】。$s\ge1/2$ では境界条件が入る。
- (c) 区間、正方形、立方体の固有値の数え上げ。
- (d) Neumann条件では $\lambda_0=0$ が現れ、$\sum1/\lambda_k$ の形の議論がそのままでは使えない。Neumann固有値では領域単調性は一般に成り立たない（正方形 $(0,1)^2$ の最小の正の固有値は $\pi^2$。その中に入る長さ $1.2$ の細い長方形では $\pi^2/1.44$ と小さくなる。min-maxの向きから期待される「小さい領域ほど大きい」に反する）。
- (e) 正方形の対角線の方向に置いた細い長方形で、最後の反例を確かめる（B）。
- (f) 正方形 $(0,\pi)^2$ で $\lambda_k/(4k/\pi)$ が $1$ に近づくこと。$k=5\times10^4$ で $1.005$。

### 3.2 第2章　Gauss測度の二分法と時空ホワイトノイズ（◎、20頁）

- **引用**：共分散作用素がトレース級であること、Karhunen–Loève展開、Cameron–Martin空間（M7-26）。
- (a)(b)
  - **補題2.1（Gauss級数の二分法）**：独立な $x_k\sim N(0,v_k)$ に対し、$\sum v_k<\infty$ なら $\sum x_k^2<\infty$ a.s.、$\sum v_k=\infty$ なら $\sum x_k^2=\infty$ a.s.【証明】$E e^{-x^2}=(1+2v)^{-1/2}$ の積を評価する（核心ノート補題2.2）。
  - **定理2.2（同時対角な場合の同値・特異の二分法）**：$q_k,r_k>0$ とし、$N(0,\mathrm{diag}(q_k))$ と $N(0,\mathrm{diag}(r_k))$ を比べる。$\sum_k(r_k/q_k-1)^2<\infty$ なら同値、そうでなければ互いに特異。【証明の方針】Kakutaniの積測度の定理（【引用】）に、1次元のHellinger積分 $\{4q_kr_k/(q_k+r_k)^2\}^{1/4}$ を代入する。一般の共分散（Feldman–Hájekの定理）は【引用】。
  - **定義2.3（時空ホワイトノイズ）**：$E=[0,\infty)\times D$、$D\subset\mathbb R^d$ とする。$L^2(E)$ を添字にもつ平均0の同時Gauss族 $\{W(h)\}$ で、$E[W(h)W(g)]=\langle h,g\rangle_{L^2(E)}$ を満たすもの。
  - **命題2.4（存在）**【証明】正規直交基底と独立な標準正規列で作る。
  - **命題2.5（正則性）**：有界な $D$ 上の空間ホワイトノイズ $\sum_k\xi_ke_k$ は、$s>d/2$ のとき $H^{-s}$ に入り、$s\le d/2$ のときは a.s. に入らない。【証明】補題2.1と定理1.2。
  - 放物型の尺度で数えた時空ホワイトノイズの正則性は $-\tfrac{d+2}2$ より僅かに小さい【形式的導出】。熱作用素で2上がるので、解は $1-\tfrac d2$ より僅かに小さい。
- **次元の表**（本文に必ず載せる）

| 空間次元 $d$ | 空間ホワイトノイズ | 時空ホワイトノイズ（放物型） | 確率熱方程式の解 | 解は関数か |
|---|---|---|---|---|
| 1 | $-\tfrac12^-$ | $-\tfrac32^-$ | $\tfrac12^-$ | 連続関数 |
| 2 | $-1^-$ | $-2^-$ | $0^-$ | わずかに関数でない |
| 3 | $-\tfrac32^-$ | $-\tfrac52^-$ | $-\tfrac12^-$ | 超関数 |

  上付きの $-$ は「より小さい任意の指数」を表す。
- (c) $d=1$ のBrownian sheet。格子ノイズの係数 $\Delta x^{-d/2}$ の発見的な導出。
- (d) $B\mapsto W(B)(\omega)$ は符号つき測度でない（全変動が無限大）。$N(0,I)$ は無限次元の $H$ 上にない。$N(0,Q)$ と $N(0,cQ)$（$c\ne1$）は特異である。
- (e) $\sum\xi_k^2=\infty$ を大数の法則で示す（A）。定理2.2を使い、定常法則 $N(0,\mathrm{diag}\frac1{2\lambda_k})$ と $N(0,\mathrm{diag}\frac1{2(\lambda_k-\rho)})$ が同値になる次元を求める（C。答えは $\sum\lambda_k^{-2}<\infty$、すなわち $d\le3$。§4 の落とし穴17 につながる）。
- (f) $N(0,Q)$ と $N(0,2Q)$ の標本を $\frac1N\sum_{k\le N}x_k^2/q_k$ で見分ける。理論の標準誤差は $\sqrt{2/N}$ とその2倍。負の対照は $N=1$（見分けられない）。

### 3.3 第3章　Hilbert空間値Wiener過程と確率積分（◎、26頁）

- (a)(b)
  - **定義**：$Q$-Wiener過程（$Q$ はトレース級）と円筒Wiener過程。円筒Wiener過程は確率変数の族 $\{W_t(u)\}$ であって、$U$ 値過程ではない。
  - **命題3.1**：$W(t)=\sum\sqrt{q_k}\beta_k(t)e_k$ は $L^2(\Omega;C([0,T];U))$ で収束する。【証明】Doobの不等式。M7-26（26.6節）は級数の収束までを扱う。時間について一様な収束と、確率過程としての性質の証明はここが正本。
  - **命題3.2**：$L^2(D)$ 上の円筒Wiener過程と、$[0,\infty)\times D$ 上の時空ホワイトノイズは同じもの。【証明】$W_t(\varphi)=W(1_{[0,t]}\otimes\varphi)$。
  - **定理3.3（Itô等長）**：$E\Vert\int_0^T\Phi\,dW\Vert^2=E\int_0^T\Vert\Phi(s)Q^{1/2}\Vert_{HS}^2ds$。仮定は、$\Phi$ が可予測で右辺が有限。【証明】単純過程の場合。拡張は、単純過程の稠密性を【引用】として等長性で行う。
  - **定理3.4**：積分は連続な2乗可積分マルチンゲール。BDG型の不等式は【引用】。
  - **定理3.5（確率Fubini）**：$\int_X\big(E\int_0^T\Vert\Phi(s,x)Q^{1/2}\Vert_{HS}^2ds\big)^{1/2}\mu(dx)<\infty$ と可測性のもとで、確率積分とBochner積分を交換できる。【引用】。可測性の正確な条件は原典で確認する。決定論的な核の場合だけは部分積分で【証明】する。
  - **Itôの公式**：$F(t,X_t)$ の公式は、$F$ とその微分が有界集合上で一様連続な場合を【引用】。
- (c) 円筒ノイズを $H^{-s}$（$s>d/2$）に埋め込んで $Q$-Wiener過程にする。埋め込み方によらず積分は同じ。
- (d) $\sum_{k\le N}\beta_k(t)e_k$ のノルムは $N\to\infty$ で発散する。確率畳み込みは被積分関数が $t$ に依存するのでマルチンゲールでなく、Doobの不等式をそのまま使えない。被積分作用素が有界なだけでは円筒ノイズの積分は定義できない（$\Phi=I$）。
- (e) $E\langle W(t),u\rangle\langle W(s),v\rangle=(t\wedge s)\langle Qu,v\rangle$（A）。$E\Vert W(t)-W(s)\Vert^4$ を $Q$ で表す（B。答えは $(t-s)^2\{(\mathrm{Tr}Q)^2+2\mathrm{Tr}Q^2\}$）。
- (f) 等長性の確認。$\Phi(s)=S(t-s)$、$Q=I$、$N$ モードで $E\Vert\cdot\Vert^2=\sum_{k\le N}\frac{1-e^{-2k^2t}}{2k^2}$。負の対照は $\Phi=I$ で、値が $Nt$ となり $N$ に比例して増える。

### 3.4 第4章　線形方程式：確率畳み込みと確率熱方程式（◎、38頁）

この章がこの冊の中心である。全定理の骨格は核心ノート §4 にある。

**4.1 可解性**

- **定理4.1**：$A$ と $Q$ が同時対角のとき、$W_A(t)=\int_0^tS(t-s)Q^{1/2}dW(s)$ が $L^2(\Omega;H)$ で定まることと $\sum_kq_k\frac{1-e^{-2\lambda_kt}}{2\lambda_k}<\infty$ は同値。成り立たなければ $H$ 値の解はない。【証明】。一般の $A,B,Q$ では $\int_0^T\Vert S(s)BQ^{1/2}\Vert_{HS}^2ds<\infty$ が存在の必要十分条件【引用】。この条件の正本はここで、M7-26 は主張と条件だけを書く（D25）。
- **定理4.2（次元の二分法）**：有界開集合 $D\subset\mathbb R^d$、$Q=I$ で、$L^2(D)$ 値の解があるのは $d=1$ のときに限る。【証明】定理1.2。
- **定理4.3（有色ノイズ）**：$Q=(-A)^{-\gamma}$、$\gamma\ge0$ とする。$W_A(t)\in H^s$ a.s. となるのは $s<1+\gamma-\tfrac d2$ のとき、かつそのときに限る。とくに関数値になるのは $\gamma>\tfrac d2-1$ で、ノイズがトレース級になる条件 $\gamma>\tfrac d2$ より弱い。【証明】補題2.1と定理1.2。
- **定理4.4（Dalang型の条件、線形の場合）**：$\mathbb R^d$ 上で、時間について白色、空間について一様でスペクトル測度 $\mu$ をもつGaussノイズ $\dot F$ を考える（$\mu$ は $(2\pi)^{-d}$ を含めて正規化する）。零初期値の線形熱方程式 $\partial_tu=\Delta u+\dot F$ と線形波動方程式 $\partial_t^2u=\Delta u+\dot F$ が、2乗可積分な確率場解をもつ必要十分条件は

$$
\int_{\mathbb R^d}\frac{\mu(d\xi)}{1+\vert\xi\vert^2}<\infty
$$

  である。【証明】熱方程式では分散が $\int\frac{1-e^{-2t\vert\xi\vert^2}}{2\vert\xi\vert^2}\mu(d\xi)$、波動方程式では $\int\int_0^t\frac{\sin^2(s\vert\xi\vert)}{\vert\xi\vert^2}ds\,\mu(d\xi)$ になる。どちらの被積分関数も、$t>0$ を固定すると $(1+\vert\xi\vert^2)^{-1}$ の定数倍で上下から挟める。超関数の基本解に対する積分の定義はDalang（1999）を【引用】。非線形方程式では十分条件として使う（第7章）。
  - 系：ホワイトノイズ（$\mu$ がLebesgue測度の定数倍）では $d=1$ と同値。Riesz核 $\vert x\vert^{-\beta}$（$0<\beta<d$）では $\beta<2$ と同値。

**4.2 正則性**

- **定理4.5（増分の2次モーメント）**：$d=1$、$x_0=0$ で

$$
\begin{align*}
E\vert u(t,x)-u(t,y)\vert^2&\le\tfrac12\vert x-y\vert,\\
E\vert u(t+h,x)-u(t,x)\vert^2&\le2\sqrt{h/\pi}.
\end{align*}
$$

  【証明】。
- **定理4.6（Hölder連続性）**：時間について $1/4$ 未満、空間について $1/2$ 未満のHölder連続な変形がある。【証明】定理4.5、Gauss変数のモーメント、付録の非等方型の連続性定理（PR3-8 の連鎖論法を2変数に書き直して証明する）。
- **定理4.7（因数分解法）**：$0<\alpha<1/2$ に対し $\int_0^T s^{-2\alpha}\Vert S(s)Q^{1/2}\Vert_{HS}^2ds<\infty$ なら、$W_A$ は $H$ で連続な変形をもつ。【証明】$\int_s^t(t-r)^{\alpha-1}(r-s)^{-\alpha}dr=\pi/\sin(\pi\alpha)$、確率Fubini、$p>1/\alpha$ でのHölderの不等式。$d=1$、$Q=I$ では $\Vert S(s)\Vert_{HS}^2\approx Cs^{-1/2}$ なので $\alpha<1/4$ が条件になり、時間のHölder指数 $1/4$ と合う。
- **正則性の一覧**（$d=1$、$Q=I$）

| 量 | 指数・値 |
|---|---|
| $W_A(t)\in H^s$ | $s<\tfrac12$ |
| $x$ について | $\tfrac12$ 未満のHölder連続 |
| $t$ について（$x$ を固定） | $\tfrac14$ 未満のHölder連続 |
| 空間の二次変分 | $\frac{\sigma^2}{2\theta}\times$ 区間長 |
| 時間の二次変分 | 無限大（刻み $h$ で $\sigma^2T/\sqrt{\pi\theta h}$ 程度） |
| 時間の4次変分 | $3\sigma^4T/(\pi\theta)$ |

**4.3 不変測度**

- **定理4.8**：$D=(0,\pi)$、$Q=I$ のとき、不変確率測度は $N(0,(-2A)^{-1})$ ただ1つで、Brown橋の $1/\sqrt2$ 倍の法則に等しい。任意の初期値からの法則は弱収束する。【証明】。
- 一般の区間 $(0,L)$ と係数：共分散は $\frac{\sigma^2}{2\theta}\cdot\frac{\min(x,y)(L-\max(x,y))}L$、中点の分散は $\frac{\sigma^2L}{8\theta}$。

**4.4 波動方程式との対比**

- $\partial_t^2u=\partial_x^2u+\dot W$、零初期値。モードの分散は $\frac t{2\lambda_k}-\frac{\sin(2\sqrt{\lambda_k}t)}{4\lambda_k^{3/2}}$。境界の影響が届くまでは $\mathrm{Var}\,u(t,x)=t^2/4$（光円錐の面積 $t^2$ の $\frac14$ 倍）。【証明】と検算（$t=0.5,1,1.5$ で相対差 $10^{-6}$ 以下）。
- 時間・空間とも $1/2$ 未満のHölder連続。平滑化も散逸もなく、不変測度はない。

**例・反例**

- (c) 有色ノイズ、減衰項つき、Neumann条件で質量項を加えた場合。
- (d) 全直線では $E u(t,x)^2=\sqrt{t/(2\pi)}\to\infty$ で、関数値の不変確率測度はない。Neumann・周期境界条件では、零モードがBrown運動になり不変確率測度がない。$d\ge2$ では $L^2(D)$ 値の解がない。「ノイズがトレース級でないなら解は関数でない」は偽（$d=1$、$Q=I$ が反例）。

**演習の核**　$Q=(-A)^{-\gamma}$ の範囲（B）、増分の式をBrown橋から導く（B）、Neumann＋質量項の不変測度（B）、波動方程式のHölder指数（C）、定理4.4のRiesz核の系（C）、積分観測 $\int_0^T u(t,x)\,dt$ の分散を求める（C。各モードの積分OU過程の和）、最小作用の計算（D）。

**数値実験**

| ID | 設定 | 理論値 | 許容誤差 | 負の対照 | 失敗条件 |
|---|---|---|---|---|---|
| 4-A | OUモードの厳密サンプリング、$N\ge1024$、定常分布から開始 | 中点の分散 $\pi/8$、空間の増分 $\frac\delta2-\frac{\delta^2}{2\pi}$、時間の増分 $\sqrt{h/\pi}$ | 切断込みの理論和と $3\,\mathrm{SE}$、$\mathrm{SE}$ は2%以下 | $\tfrac12\Delta$ の公式（2倍ずれる） | $N^2h\gg1$ を満たさないと増分が小さく出る |
| 4-B | 2次元・3次元の格子、質量項1、一辺 $2\pi$ | 格子を半分にしたときの点分散の増分 $\frac{\log2}{4\pi}=0.05516$（$d=2$）。$d=3$ は $\frac{0.25273}{2h}$ で発散 | 決定論的計算。相対 $1\%$ | $d=1$（収束する） | 増分の法則が格子の形で変わったら実装の誤り |

検算値は、$d=2$ の増分 $0.055165$、$d=3$ の64→128格子の増分 $1.28741$（理論 $1.28715$）。

### 3.5 第5章　解の概念（◎、14頁）

- **比較表**（本文の中心。解析的な軸）。方程式は $dX=(AX+F(X))\,dt+G(X)\,dW$。

| | 解析的強解 | 解析的弱解 | mild解 | 変分解 |
|---|---|---|---|---|
| 満たす式 | $H$ での積分等式 | $\zeta\in D(A^*)$ と対にした等式 | $X=S(t)X_0+\int S(t-s)F\,ds+\int S(t-s)G\,dW$ | $V^*$ での積分等式 |
| 要求 | $X\in D(A)$ a.e.、$AX\in L^1(0,T;H)$ | $X$ の軌道が $H$ でBochner可積分 | 確率畳み込みが定まる | $X\in L^\alpha(\Omega\times[0,T];V)$ |
| $A$ | 線形・生成作用素 | 線形・稠密に定義 | 線形・$C_0$ 半群を生成 | 非線形でもよい（単調・強圧的） |
| ノイズ | $\int G\,dW$ が $H$ 値 | 円筒ノイズも可 | 円筒ノイズも可（$S$ が平滑化） | $G(X)\in L_2(U,H)$ |
| 主な道具 | Itôの公式を直接使う | 試験関数 | 不動点定理、因数分解法 | エネルギー等式、Galerkin近似 |
| $d=1$ の時空ホワイトノイズ | 解なし | あり | あり | $V=H_0^1$ では解なし |

- (a)(b)
  - **定理5.1**：適切な可積分性のもとで、強 ⟹ 弱 ⟺ mild。【引用】（Da Prato–Zabczyk）。線形・同時対角の場合の 弱 ⟺ mild は【証明】。
  - **命題5.2**：$d=1$ の時空ホワイトノイズで駆動した熱方程式に、解析的強解はない。【証明】$\Vert X(t)\Vert_{H^s}=\infty$ a.s.（$s\ge\frac12$）。
  - **命題5.3**：線形で強圧的な $A$ と $L_2(U,H)$ 値のノイズでは、変分解は解析的弱解であり、mild解と一致する。【引用】。
- **確率論的な軸**：確率論的強解（$W$ を先に与える）と確率論的弱解（マルチンゲール解）。道ごとの一意性と法則の一意性。Yamada–Watanabeの定理の無限次元版は【引用】。SDEでの正本は PR4-6 と PR5-1。
- **組合せの例の表**：Lipschitz係数の半線形方程式（強・mild）、変分解（強・弱）、3次元確率Navier–Stokes方程式のマルチンゲール解（弱・弱）、super-Brown運動の密度（存在と法則の一意性は知られているが、道ごとの一意性は「この教材では未解決として扱う。着手時に最新の文献を確認」）。
- (d) 有限次元の「弱解なら法則だけの話」という直観を、解析的弱解に使うと誤る。解析的弱解は確率空間を先に固定してよい。
- (e) 論文の題名「strong solutions to …」を3件読み、どちらの軸の意味かを要旨から判定する（B）。
- (f) なし。

### 3.6 第12章　数値解法（◎、32頁）

第5章の直後に読める。非線形方程式の節（12.5）だけは第6章の主張を引用する。

**12.1 空間離散化とノイズの係数**

- **命題12.1**：格子幅 $\Delta x$ の差分法では、ノイズの係数は $\sqrt{\Delta t/\Delta x^d}$ である。
- **定理12.2**：3点差分の半離散系の定常共分散は、格子点上で連続系と一致する。【証明】Lyapunov方程式と離散Green関数。
- 検算：$(0,\pi)$、$\Delta t=0.2\Delta x^2$ の陽的Euler法で、中点の定常分散は $M=16,32,64,128$ のとき $0.4054,0.3990,0.3959,0.3943$（極限 $\pi/8=0.3927$）。誤って $\sqrt{\Delta t}$ だけを付けると $0.0796,0.0392,0.0194,0.0097$ と、格子を細かくするほど消える。

**12.2 時間離散化：定常分散と強誤差**

- **定理12.3**：モード $dx=-\lambda x\,dt+d\beta$ に $x_{n+1}=mx_n+g\Delta\beta_n$、$z=\lambda\Delta t$ を適用する。$\vert m\vert<1$ のとき、定常分散は $\frac{g^2\Delta t}{1-m^2}$、厳密解との定常共分散は $\frac{g(1-e^{-z})}{\lambda(1-me^{-z})}$。【証明】。
- 系：$d=1$、$Q=I$ のとき、全モードの2乗平均誤差は $C\sqrt{\Delta t}$、すなわち**強1/4次**。分散の欠損は $C'\sqrt{\Delta t}$、すなわち2次モーメントで見た誤差は**1/2次**。

| スキーム | $m$ | $g$ | 定常分散 | $C$（2乗平均誤差） | $C'$（分散の欠損） |
|---|---|---|---|---|---|
| 陽的Euler | $1-z$ | $1$ | $\frac1{\lambda(2-z)}$ | $z<2$ が全モードで必要 | 負（過大） |
| 線形陰的Euler | $\frac1{1+z}$ | $\frac1{1+z}$ | $\frac1{\lambda(2+z)}$ | $0.3049$ | $\frac\pi{4\sqrt2}=0.5554$ |
| Crank–Nicolson | $\frac{1-z/2}{1+z/2}$ | $\frac1{1+z/2}$ | $\frac1{2\lambda}$ | $0.4540$ | $0$ |
| 半群Euler（素朴） | $e^{-z}$ | $e^{-z}$ | $\frac{\Delta t}{e^{2z}-1}$ | $0.4323$ | $0.915$ |
| 指数Euler（厳密な遷移） | $e^{-z}$ | — | $\frac1{2\lambda}$ | $0$（線形のとき） | $0$ |

  Crank–Nicolson法は定常分散が厳密なのに、強誤差は陰的Euler法より大きい。高波数で $m\to-1$ となり、モードが減衰せずに符号を変えるからである。「不変測度が正しい」と「道が正しい」は別の性質だと、この表で示す。

- 有色ノイズ $Q=(-A)^{-\gamma}$ では、線形陰的Euler法の強次数は $\frac12(1+\gamma-\frac d2)$（$0<1+\gamma-\frac d2<2$）。モード和の尺度変換による【証明】。$d=1$ で $\gamma=0,\frac12,1$ のとき $0.250,0.500,0.749$（検算）。

**12.3 収束次数の壁**

- 【引用】$d=1$、時空ホワイトノイズの半線形方程式で、Brown増分だけを使うスキームの次数は、時間 $1/4$、空間 $1/2$ が限界（Davie–Gaines）。これは定理4.6のHölder指数と同じ数である。
- 確率畳み込みを厳密にサンプルする指数Euler法では、時間の次数はほぼ $1$、空間はほぼ $1/2$ になる【引用】（Jentzen–Kloeden 2009。超線形の非線形項を含む証明は Djurdjevac–Gerencsér–Kremp、arXiv:2406.03058）。検算では、確率Allen–Cahn方程式（$N=128$）で指数Euler法の傾き $0.99$、線形陰的Euler法の傾き $0.28$ だった。
- 計算量：時間 $M$ 歩、空間 $N$ モード、計算量 $NM$ とする。誤差 $N^{-1/2}+M^{-1/4}$ なら計算量の $-1/6$ 乗、$N^{-1/2}+M^{-1}$ なら $-1/3$ 乗。【証明】（釣り合いの計算）。

**12.4 乗法的ノイズ**

- 前進型の離散化 $\sigma(u^n)\Delta W^n$ は、Itô–Walsh解に対応する。
- Stratonovich型の補正は格子上で $\frac{\kappa^2}{2\Delta x}u$（$\sigma(u)=\kappa u$、$d=1$）となり、$\Delta x\to0$ で発散する。Heun法を使うと格子ごとに違う方程式を解くことになる。
- **検証用の厳密値**：全直線、$dZ=\partial_x^2Z\,dt+\kappa Z\,dW$、$Z_0=1$ に対し

$$
E[Z(t,x)^2]=2e^{\kappa^4t/8}\,\Phi\!\left(\frac{\kappa^2\sqrt t}2\right).
$$

  【証明】2次モーメントのVolterra方程式 $m(t)=1+\kappa^2\int_0^t\frac{m(s)}{\sqrt{8\pi(t-s)}}ds$ をLaplace変換で解く。$\Phi$ は標準正規分布関数。格子の2点関数の漸化式を使えば、乱数なしで離散系の値が出る。$\kappa=1.5$、$t=1$ の厳密値 $3.2751$ に対し、$\Delta x=0.1,0.05,0.025$ で $3.387,3.333,3.305$、Richardson外挿で $3.276$。

**12.5 非線形項と検証法**

- $F=-V'$ を求積で計算すれば、離散化した系も勾配系のままで、不変測度 $e^{-2\mathcal E_N}$ と比べられる。
- 検証の順序：線形方程式の定常共分散 → 厳密値のある乗法的ノイズ → 不変測度 → 自己収束。自己収束だけで合格にしない（ノイズの係数が誤っていても、同じ誤りの細かい解へは収束する）。

**反例**　$d=2$ の時空ホワイトノイズで格子を細かくすると点分散が増え続ける。これは数値誤差でなく、連続極限が関数でないことの現れである。

**演習の核**　$\vartheta$ 法の定常分散（B）、命題12.1（A）、$M=4$ で定理12.2を手で確かめる（B）、$C'$ の積分を求める（C）、計算量の釣り合い（B）、Heun法の補正項（C）、非一様格子でのノイズの係数（D）。

**数値実験**

| ID | 設定 | 理論値 | 許容誤差 | 負の対照 | 失敗条件 |
|---|---|---|---|---|---|
| 12-A | 陽的差分、$\Delta t=0.2\Delta x^2$ | 上の4つの分散（離散系の厳密値） | $3\,\mathrm{SE}$、$\mathrm{SE}\le1\%$ | 係数 $\sqrt{\Delta t}$ | $\Delta t>\Delta x^2/2$ で発散 |
| 12-B | 時間スキームの強誤差、共通のBrown運動 | 傾き $1/4$ と定数 $C$ | モード和は相対 $1\%$、道の比較は傾き $\pm0.06$ | 独立な道どうしの比較（誤差が減らない） | $N^2\Delta t\gg1$ でないと、有限次元の次数（$1$ に近い値）が見える |
| 12-C | 確率Allen–Cahn方程式、指数Euler法 | 傾きほぼ $1$ | $0.75$ 以上 | 線形陰的Euler法（$1/4$） | 参照解の刻みが粗いと、最も細かい水準で傾きが大きく出る |
| 12-D | 乗法的ノイズの2次モーメント | $3.2751$（$\kappa=1.5$、$t=1$） | 外挿後 $0.5\%$ | Stratonovich型の補正を加えた場合 | 周期長が短いと2点関数が回り込む |

### 3.7 第6章　半線形方程式（△、30頁）

- (a)(b)
  - **定理6.1**：$A$ が $C_0$ 半群を生成し、$F:H\to H$ と $G:H\to L_2(Q^{1/2}U,H)$ が大域的Lipschitz、$E\Vert X_0\Vert^2<\infty$ なら、$\sup_{t\le T}E\Vert X(t)\Vert^2<\infty$ を満たすmild解がただ1つある。【証明】重みつきノルムでの縮小写像（原理は M7-1）。道の連続性は因数分解法で【証明の方針】。
  - **定理6.2（$d=1$、乗法的な時空ホワイトノイズ）**：$f,\sigma$ が大域的Lipschitzなら、$\partial_tu=\partial_x^2u+f(u)+\sigma(u)\dot W$ のmild解がただ1つある。【証明】$\Vert S(t)M_g\Vert_{HS}^2\le(8\pi t)^{-1/2}\Vert g\Vert^2$ が $t=0$ で可積分であることを使う。
  - **定理6.3（片側Lipschitz、加法的ノイズ、$d=1$）**：$f(u)=u-u^3$ のとき大域解がただ1つある。【証明】$Y=X-W_A$ と置き、道ごとのPDEのエネルギー評価を使う。局所存在は M7-14 の半線形方程式の定理を使う。
  - **定理6.4（加法的ノイズによる確率1の爆発）**：$(0,\pi)$ のDirichlet条件で $du=(\partial_x^2u+u^2)dt+dW$ を考える。どの連続な初期値からも、解は確率1で有限時間に爆発する。【証明】$\varphi=\frac12\sin x$（$\int\varphi=1$）として $y=\langle u,\varphi\rangle$ と置くと、Jensenの不等式から $dy\ge(y^2-y)dt+c\,d\beta$、$c^2=\pi/8$。同じ $\beta$ で駆動した $dz=(z^2-z)dt+c\,d\beta$、$z_0=y_0$ に対して $y\ge z$ が道ごとに成り立つ。$z$ はFellerの判定（PR5-4）により確率1で $+\infty$ へ爆発する。
- (c) 確率Allen–Cahn方程式、確率ロジスティック方程式。
- (d) $\dot u=\partial_x^2u+u^2$ は $u\equiv0$ を安定な平衡点にもち、小さい初期値の解は $0$ に収束する。ノイズを足すと、どんなに小さい強度でも爆発する。「小さいノイズは解の存在に影響しない」は偽である。$G(u)=M_{\sigma(u)}$ はHilbert–Schmidtでないので、定理6.1 では定理6.2 を導けない。
- (e) 縮小定数の計算（B）、$f(y+w)y\le-\frac12y^4+C(1+w^4)$（B）、定理6.4の $c$ と比較の証明（C）、超線形の乗法的ノイズで何が分かっているか（D）。
- (f) **6-A 爆発時刻**：初期値 $0$。比較SDEの平均爆発時間は二重積分で $15.79$（別法の常微分方程式と一致）。同じノイズの差分法（格子24、400本）で、比較SDEは $16.56\pm0.72$、SPDEは $8.91\pm0.37$ となり、400本すべてで $T_{\mathrm{SPDE}}\le T_{\mathrm{SDE}}$ だった。許容誤差は比較SDEで $3\,\mathrm{SE}$。負の対照は $f(u)=-u^3$（爆発しない）。失敗条件は、爆発の判定値を変えて平均が $1\,\mathrm{SE}$ 以上動くこと。

### 3.8 第7章　確率場の方法と乗法的ノイズ（△、28頁）

- (a)(b)
  - マルチンゲール測度とWalshの確率積分。等長性は【証明】（単純過程）、拡張は【引用】。
  - **命題7.1**：半群の方法とWalshの方法の等長性が与える量は同じ。【証明】積分作用素のHilbert–Schmidtノルムは核の $L^2$ ノルム。2つの積分が一致する一般の範囲は【引用】（Dalang–Quer-Sardanyons）。
  - **定理7.2**：$\mathbb R$ 上でLipschitz係数の確率場解がただ1つある。【証明】特異核のGronwall不等式。
  - Dalangの条件のもとでの $\mathbb R^d$ の非線形方程式の適切性は【引用】。
  - 正値性（Mueller）、比較定理は【引用】。
  - **命題7.3（間欠性の入口）**：$dZ=\partial_x^2Z\,dt+\kappa Z\,dW$、$Z_0=1$ では $E Z=1$、$E Z^2$ は率 $\kappa^4/8$ で増える。【証明】第12章の厳密式。$Z(t,x)\to0$ a.s.（指数的）は【引用】。
- (c) 確率波動方程式（$d=1$）、分枝粒子系 $\sigma(u)=\sqrt u$、集団遺伝 $\sigma(u)=\sqrt{u(1-u)}$。
- (d) Stratonovich型の補正は $\delta(0)$ を含み発散する。$\sqrt u$ は $u=0$ でLipschitzでないので定理7.2の外にある。$d\ge2$ の乗法的な時空ホワイトノイズでは確率場解がない。「2次モーメントが増えるなら典型的な道も増える」は偽（命題7.3）。
- (e) $\kappa^2\int_0^\infty e^{-ps}(8\pi s)^{-1/2}ds=1$ から $p=\kappa^4/8$（B）、$p$ 次モーメントの増大率（D）。
- (f) 実験 12-D を使う。標本平均で $E Z^2$ を推定すると、稀な道が寄与するため過小になりやすいことを負の対照にする。

### 3.9 第8章　変分法（△、26頁）

- (a)(b)
  - **定理8.1（Krylov–Rozovskii）**：三つ組 $V\subset H\subset V^*$、半連続性、弱単調性、強圧性、増大度の条件（$\alpha>1$）のもとで、$X\in L^\alpha(\Omega\times[0,T];V)\cap L^2(\Omega;C([0,T];H))$ の解がただ1つある。【証明の方針】Galerkin近似、エネルギー評価、弱極限、単調性による極限の同定（Mintyの方法）の4段階。条件の正確な形は核心ノート §3.2 にある。
  - **定理8.2（$\Vert X\Vert_H^2$ のItôの公式）**：【引用】。
  - **命題8.3（確率的放物性）**：周期境界条件で $du=\partial_x^2u\,dt+g\,\partial_xu\,d\beta$ を考える。強圧性が成り立つのは $g^2<2$ のとき。各Fourierモードは $\vert\hat u_k(t)\vert^2=\vert\hat u_k(0)\vert^2e^{(g^2-2)k^2t}$ を**確率1で**満たすので、$g^2>2$ では $L^2$ で不適切になる。【証明】$\hat u_k=\hat u_k(0)\exp\{(-1+\frac{g^2}2)k^2t+igk\beta_t\}$。
- (c) $p$-Laplacian、多孔質媒質方程式、Zakai方程式（$a$ が一様楕円、$b,h$ が有界、$a$ の1階導関数が有界）。
- (d) 時空ホワイトノイズ（$B=I$）は $V=H_0^1$ の三つ組では扱えない。Stratonovich型の $du=\partial_x^2u\,dt+g\,\partial_xu\circ d\beta$ はどの $g$ でも適切（空間の平行移動になる）で、Itô型と結論が違う。
- (e) 熱方程式で4条件を確かめる（A）、$p$-Laplacianの単調性（B）、$g^2=2$ の境界の場合（C）。
- (f) **8-A**：$k=3$、$t=0.2$ で $g=1$ は $0.1653$、$g=1.8$ は $9.32$（検算はEuler–Maruyama法で $0.1652\pm0.0002$、$9.338\pm0.033$）。負の対照はStratonovich型（$g$ によらず減衰）。失敗条件は、陽的Euler法の刻みが $k^2\Delta t\ll1$ を満たさず、数値不安定を不適切性と取り違えること。

### 3.10 第9章　長時間挙動と準安定性（△、28頁）

- (a)(b)
  - **定理9.1（Krylov–Bogoliubov）**：Feller性と緊密性から不変確率測度がある。【証明】。
  - **定理9.2（勾配系のGibbs測度）**：$du=-\frac{\delta\mathcal E}{\delta u}dt+dW$（$d=1$、$\mathcal E=\int\frac12\vert\partial_xu\vert^2+V(u)$、$V$ は下に有界な4次式）の不変測度は $\nu(du)=Z^{-1}\exp(-2\int V(u)dx)\,\mu(du)$、$\mu=N(0,(-2A)^{-1})$。【証明】はGalerkin近似の段階まで、極限移行は【引用】。
  - **命題9.3（$(0,\pi)$ での初等的な一意性）**：Dirichlet条件の確率Allen–Cahn方程式で、同じノイズで駆動した2つの解は、初期値によらず

$$
\Vert X(t)-Y(t)\Vert^2\le\frac{2\pi}t
$$

  を満たす。よって不変確率測度はただ1つ。【証明】$\delta=X-Y$ とすると $\frac{d}{dt}\Vert\delta\Vert^2=-2\Vert\partial_x\delta\Vert^2+2\Vert\delta\Vert^2-2\int(X^3-Y^3)\delta\,dx$。Poincaréの不等式（最小固有値 $1$）、$(a^3-b^3)(a-b)\ge\frac14(a-b)^4$、Cauchy–Schwarzの不等式から $\frac{d}{dt}\Vert\delta\Vert^2\le-\frac1{2\pi}\Vert\delta\Vert^4$。
  - 一般の区間での一意性は、強Feller性と既約性による【引用】。
  - **準安定性**：Neumann条件、$(0,L)$、$du=(\partial_x^2u+u-u^3)dt+\sqrt\varepsilon\,dW$。井戸は $u\equiv\pm1$。遷移状態は、$L\le\pi$ では $u\equiv0$（$\Delta\mathcal E=L/4$）、$L>\pi$ では空間的に一様でない定常解で、$L\to\infty$ で $\Delta\mathcal E\to\frac{2\sqrt2}3$。【証明】は1次元の求積。準ポテンシャルは $V=2\Delta\mathcal E$。
  - **無限次元のKramers公式**（$L<\pi$）【引用】（Berglund–Gentz、Barret）。D18の規約に直すと

$$
E\tau\simeq2\pi\left(\frac{\sin L}{\sqrt2\,\sinh(\sqrt2L)}\right)^{1/2}e^{L/(2\varepsilon)} .
$$

  前因子は $\{\frac12\prod_{k\ge1}\frac{\lambda_k-1}{\lambda_k+2}\}^{1/2}$ の無限積から出る。この積が $0$ でない値に収束する条件が、ここでも $\sum1/\lambda_k<\infty$ である。$L\to\pi$ では前因子が $0$ になり、公式は分岐の補正を要する。
- (c) 活性化エネルギーの検算値：$L=4,6,10$ で $0.9005,0.9405,0.9428$（$L/4$ は $1,1.5,2.5$）。
- (d)
  - **$(0,\pi)$ のDirichlet条件では二重井戸にならない。** Poincaréの不等式から $\mathcal E(u)\ge\frac14\int u^4\ge0$ で、最小点は $u\equiv0$ だけである。$V(u)=\frac{u^4}4-\frac{u^2}2$ が二重井戸でも、$\mathcal E$ が二重井戸とは限らない。Dirichlet条件で2つの安定状態が現れるのは $L>\pi$ のとき。
  - 双安定でも不変確率測度は1つである（$\varepsilon>0$）。
  - 同じノイズでの距離が縮むことは、法則の収束より強い性質である。双安定系の法則の収束を、この方法だけで一般に示せるとは書かない。
- (e) 命題9.3の証明（C）、$\frac{2\sqrt2}3$ の計算（B）、前因子の無限積（C）、$L=\pi$ の近くの分岐（D）。
- (f)
  - **9-A 距離の縮小**：$X_0=4e_1,Y_0=-4e_1$、32本。$t=1,5,10$ で最大値 $3.24,\ 0.037,\ 1.4\times10^{-4}$、上界 $1/(\frac1{64}+\frac t{2\pi})$ は $5.72,1.23,0.62$。上界は緩く、実際は指数的に縮む。負の対照は独立なノイズ（縮まない）。
  - **9-B Gibbs測度**：$N=32$ モードでの $E\Vert u\Vert^2$ は、係数2で $0.878$、係数1で $0.833$（査読E3の重点抽出の値。標準誤差は約 $0.002$。核心ノート §12.2 の値は $0.879$ と $0.835$）。
  - **9-C 準安定遷移**：$L=1$、$N=8$、$\varepsilon=0.25$ で平均到達時間 $33.96\pm0.71$。漸近公式は $26.27$（前因子の積を実験と同じ $N=8$ で打ち切った値。上の閉じた式、すなわち $N=\infty$ では $25.74$）で、比 $1.29\pm0.03$。速いモードを消去した有効1次元拡散の求積では $33.73$ で、比 $1.007\pm0.021$。求積と漸近公式の比は $\varepsilon=0.25,0.125,0.06,0.03,0.015$ で $1.284,1.180,1.073,1.033,1.016$ と $1$ に近づく。**漸近公式と有限の $\varepsilon$ のシミュレーションを直接比べて合否を決めない。** 失敗条件は時間刻みで、$N=1$ のとき刻み $0.01$ では比が $1.064\pm0.027$、$0.0025$ では $1.015\pm0.024$ になる。

### 3.11 第10章　粒子系・フィルタリングとSPDE（△、22頁）

- (a)(b)
  - **命題10.1**：$N$ 粒子系の経験測度は $d\langle\mu^N,\varphi\rangle=\langle\mu^N,\cdots\rangle dt+dM^\varphi$、$[M^\varphi]_t=\frac{\sigma^2}N\int_0^t\langle\mu_s^N,\vert\nabla\varphi\vert^2\rangle ds$ を満たす。【証明】Itôの公式。McKean–Vlasov極限の証明は PR7。
  - **Dean–Kawasaki方程式**：【形式的導出】。相互作用のない場合、マルチンゲール解は粒子数に対応する係数と原子的な初期測度のときだけ存在し、経験測度そのものに限られる【引用】（Konarovskyi–Lehmann–von Renesse）。意味をもつのは、極限の周りの線形なゆらぎの方程式、または正則化した方程式である。
  - **共通ノイズつきの確率FP方程式**：定数 $\sigma^0$ の場合を平行移動で【証明】。適切性は命題8.3の確率的放物性に帰着する。
  - **Zakai方程式の適切性**：$dq=L^*q\,dt+q\,h^\top dY$ を定理8.1で解く。【証明】条件の確認。方程式の導出は PR7-II-6 が正本で、ここでは引用する。
- (c) 線形Gaussの場合にKalman–Bucyフィルタへ帰着。
- (d) 「Dean–Kawasaki方程式は連続体のSPDEとして解ける」は偽。Fokker–Planck方程式にノイズを足せば確率FP方程式になる、も偽（ノイズは発散形か、観測による乗法型で入る）。
- (e) $[M^\varphi]$ とDean–Kawasakiのノイズの二次変分が一致すること（B）、Zakai方程式から尤度の公式 $\log\int q_T=\int\bar h\,dY-\frac12\int\bar h^2dt$ を導く（C）。
- (f) 独立なBrown粒子 $N=20,80,320$ で $\langle\mu_t^N,\varphi\rangle$ の分散が $1/N$ で減ること。理論値は厳密に計算できる。負の対照は共通ノイズ（$N$ を増やしても分散が残る）。

### 3.12 第11章　特異SPDEへの展望（△、18頁）

- (a)(b)
  - **命題11.1（劣臨界性の数え上げ）**【形式的導出】：$\partial_tu=\Delta u-u^3+\dot W$ では $3(1-\frac d2)>-\frac{d+2}2\iff d<4$。KPZ方程式では $2(1-\frac d2-1)>-\frac{d+2}2\iff d<2$。
  - **命題11.2（点分散の発散）**：$d=2$、一辺 $2\pi$ のトーラス、質量項つきの定常解で $C_N\sim\frac1{4\pi}\log N$。【証明】格子和と積分の比較。
  - **命題11.3（Wickべき）**：$W_N^3-3C_NW_N$ は $W_N$ と直交し、定数関数との対の分散は $6\,\vert\mathbb T^d\vert\int C(x)^3dx$（$C$ は定常共分散）。$d=2$ では $C(x)\sim\frac1{4\pi}\log\frac1{\vert x\vert}$ なので有限、$d=3$ では $C(x)\sim\frac1{8\pi\vert x\vert}$ なので対数発散する。【証明】。$d=3$ のWick3乗は、時刻を固定すると超関数としても定まらない。
  - **Da Prato–Debusscheの分解**：$u=W_A+v$ （$\partial_tW_A=\Delta W_A+\dot W$）と置くと、繰り込んだ方程式 $\partial_tu=\Delta u+u-(u^3-3C_Nu)+\dot W$ の残差 $v$ は $\partial_tv=\Delta v+v+W_A-(v^3+3v^2W_A+3v{:}W_A^2{:}+{:}W_A^3{:})$ を満たす（$W_A$ の線形部に質量項 $-m$ を入れる流儀では、右辺の $W_A$ の係数が $1+m$ になる。どちらを使うかを明記する）。局所解の存在はBesov空間の積の評価を【引用】し、方針だけを書く。
  - **Cole–Hopf変換**：$h=\frac{2\nu}\lambda\log Z$。平滑化したノイズでのItô補正の定数は $\frac{\lambda D}{4\nu}\delta(0)$ で、定常なBrown運動の傾きの2乗の平均 $\frac\lambda2\cdot\frac D{2\nu}\delta(0)$ と一致する。【形式的導出】。
- (d) $d=2$ で繰り込みをせずにノイズの切断を外すと、解は $0$ に弱収束する【引用】（Hairer–Ryser–Weber）。「平滑化して極限をとれば、意味のある解が自動的に得られる」は偽。
- (e) 命題11.3の $E[(W^3-3CW)^2]=6C^3$（B）、数え上げ（A）、Itô補正の定数（C）。
- (f) **11-A**：格子で $6\int C^3$ を計算する。質量項1、一辺 $2\pi$ で、$d=2$ は格子 $128,\dots,1024$ で $0.01143,0.01132,0.01129,0.01127$ と収束する。$d=3$ は格子を64から128に細かくした増分が $0.00342$（理論 $\frac{6\log2}{128\pi^2}=0.00329$、差 $4\%$）で、増え続ける。

### 3.13 第13章　空間モデルと統計的推測（△、28頁）

**13.1 空間モデル**

- **命題13.1（空間的な線形ノイズ近似）**：1種類の分子が、単位体積あたり頻度 $k$ で1回に $b$ 個生成され、率 $\delta$ で分解し、拡散係数 $\theta$ で動く。平均濃度は $\bar c=kb/\delta$、定常のゆらぎの構造因子は

$$
S(q)=\bar c\left\{1+\frac{b-1}2\cdot\frac{\delta}{\theta\vert q\vert^2+\delta}\right\}.
$$

  【証明】線形なので、格子模型の2次モーメントの方程式から厳密に出る（検算は格子のLyapunov方程式で相対差 $10^{-14}$）。$b=1$ では $S=\bar c$（空間相関のないPoisson分布）、$b>1$ では相関長 $\sqrt{\theta/\delta}$ が現れる。
- **反例**：拡散に伴う保存型のノイズ $\nabla\cdot(\sqrt{2\theta c}\,\boldsymbol\xi)$ を省くと、$b=1$ でも $S(q)=\bar c\,\delta/(\theta\vert q\vert^2+\delta)$ となり、存在しない相関長が現れる。
- **命題13.2（RDMEの格子極限）**：一辺 $L$ の周期格子（ボクセル幅 $h$）で、相対拡散係数 $\theta$ の2分子が、同じボクセルにいるとき率 $k_{\mathrm a}/h^d$ で反応する（$k_{\mathrm a}$ は会合の率定数）。一様な初期配置からの平均反応時間は

$$
E\tau=\frac{L^d}{k_{\mathrm a}}+\sum_{j\ne0}\frac1{\mu_j}
$$

  である。$\mu_j$ は格子Laplacian $-\theta\Delta_h$ の固有値。【証明】$\theta\Delta_hv-\frac{k_{\mathrm a}}{h^d}1_{\{0\}}v=-1$ の和とFourier変換をとる。右辺の級数は第4章の級数と同じなので、$h\to0$ で有限なのは $d=1$（極限 $\frac L{k_{\mathrm a}}+\frac{L^2}{12\theta}$）だけで、$d=2$ では $h$ を半分にするごとに $\frac{L^2\log2}{2\pi\theta}$ 増え、$d=3$ では $1/h$ に比例して発散する。
- 実際のモデルで $h$ をどう選ぶかは、反応半径の情報を要する。RDMEの収束と補正の研究は【引用】（Isaacson、Hellander–Hellander–Petzold）。

**13.2 統計的推測**

- **命題13.3（スペクトルMLE）**：$dx_k=-\theta\lambda_kx_kdt+\sigma d\beta_k$ の最初の $N$ モードを $[0,T]$ で連続観測すると、定常のときFisher情報量は $I_N(\theta)=\frac T{2\theta}\sum_{k\le N}\lambda_k$。$d=1$、$(0,\pi)$ では $\frac{TN^3}{6\theta}$ 程度で、$T$ を固定しても標準偏差が $N^{-3/2}$ で減る。【証明】。漸近正規性は【引用】（Huebner–Rozovskii）。
- **命題13.4（識別できない例）**：$du=(\Delta u+\rho u)dt+dW$ の反応率 $\rho$ のFisher情報量は $T\sum_{k\le N}\frac1{2(\lambda_k-\rho)}$（$\rho<\lambda_1$、定常）。$d=1$ では $N\to\infty$ でも有限で、$T$ を固定すると一致推定できない。$d\ge2$ では発散する。【証明】有限・発散の判定。法則の同値・特異は【引用】。一般には、未知の項の階数を $m_1$、主要部の階数を $m$ とすると、一致推定できる条件は $m_1\ge\frac12(m-d)$ である（Huebner–Rozovskii）。
- **命題13.5（高頻度観測）**：$(0,L)$、定常、空間の刻み $\Delta x=L/M$ の二次変分の期待値は、ちょうど $\frac{\sigma^2}{2\theta}(L-\Delta x)$。観測誤差（分散 $\tau^2$、独立）があると $2M\tau^2$ が加わり、刻みを細かくすると発散する。【証明】。時間の4次変分は $\frac{3\sigma^4T}{\pi\theta}$ に近づく【形式的導出】。2つを組み合わせると $\sigma^2$ と $\theta$ を分離できる。
- **局所平均の観測**：核 $K_h$（幅 $h$）との対 $\langle u,K_h\rangle$ と $\langle u,\Delta K_h\rangle$ を連続観測すると、$\Vert K\Vert_{L^2}=1$ のとき情報量は $\frac{T\Vert\nabla K\Vert^2}{2\theta h^2}$ で、推定量の誤差は $h$ の1乗で減る。計算は【形式的導出】、定理は【引用】（Altmeyer–Reiß）。点の値でなく積分量を観測する状況で、PR9-6（時間方向の積分観測）の空間版に当たる。
- **接続**：PR9-1（連続観測の尤度）、PR9-6（積分観測）、PR9-8（識別可能性）、MB6（逆問題）。
- (d) 有限次元のSDEでは $T$ 固定でドリフトを一致推定できない。SPDEでは $\theta$ はできるが、$d=1$ の $\rho$ はできない。「SPDEならドリフトは必ず推定できる」は偽。
- (e) 命題13.2（C）、命題13.4の次元条件（B）、二次変分から $\sigma^2/\theta$ を推定するときの観測誤差の影響（C）、共分散 $q_k$ が未知のときに何が残るか（D）、空間相関のあるノイズでの情報量（$q_k$ は消える）（B）。
- (f)

| ID | 設定 | 理論値 | 許容誤差 | 負の対照 | 失敗条件 |
|---|---|---|---|---|---|
| 13-A | スペクトルMLE、$T=1$、$\theta=1$、2000反復 | $\mathrm{sd}(\hat\theta)$ は $N=8,16$ で $0.0990,0.0366$（検算 $0.1000,0.0359$） | $5\%$ | 反応率 $\rho$：$\mathrm{sd}$ は $1.32\to1.26$ で減らない | $N\le4$ では漸近値から $6$〜$25\%$ ずれる。時間刻みは $N^2\Delta t\ll1$ |
| 13-B | RDME の線形方程式 | 命題13.2（$d=1,2,3$ で直接解と一致） | $10^{-8}$ | 率を $k_{\mathrm a}$ のまま固定した誤り（$h^{-d}$ の付け忘れ） | — |
| 13-C | バースト生成の格子模型 | $S(q)$ の公式 | Gillespie法で $3\,\mathrm{SE}$ | 保存型ノイズを省いた公式 | ボクセルあたりの分子数が少ないと、化学Langevin方程式とは合わない（公式とは合う） |

### 3.14 特異SPDEをどこまで書くか

| 対象 | 本文で証明する | 引用だけする | 書かない |
|---|---|---|---|
| 確率Allen–Cahn（$d=1$） | 大域解、$(0,\pi)$ での不変測度の一意性、遷移状態のエネルギー | Gibbs測度の極限移行、Kramers公式、強Feller性 | 界面運動の極限 |
| $\Phi^4_2$（$d=2$ のAllen–Cahn） | 点分散の対数発散、Wickべきの分散が有限なこと | 局所解・大域解（Da Prato–Debussche）、繰り込みなしの極限の自明性、スペクトルギャップ（Tsatsoulis–Weber） | Besov空間の積の評価の証明 |
| $\Phi^4_3$ | 固定時刻のWick3乗の分散が発散すること、分解1回では足りない理由の数え上げ | 解の構成（regularity structures、paracontrolled distributions）、大域性（Mourrat–Weber） | 構成の技術、第2の（対数的な）繰り込み定数の計算 |
| $\Phi^4_d$、$d\ge4$ | 劣臨界でないことの数え上げ | — | 場の理論の自明性の議論（必要なら別に文献を確認する） |
| KPZ（$d=1$） | 数え上げ、Cole–Hopf変換の形式的な計算と定数 | Cole–Hopf解、Hairerの解、$t^{1/3}$ のゆらぎとTracy–Widom分布 | 可積分系の計算 |
| 確率Navier–Stokes | なし | 2次元の適切性とエルゴード性、3次元のマルチンゲール解と、一意性に関する結果 | 乱流の理論 |

書き方の規則：引用だけの行には「この教材では証明していない」と明記する。「未解決」と書くのは、着手時に文献を確認できたものだけとし、確認日を添える。

## 4. 執筆時の数学的落とし穴

「誤 → 正 → 理由」の順に書く。

1. 誤：SPDEの解は、時刻ごとに空間の関数である。正：時空ホワイトノイズでは $d=1$ に限る。理由：定理4.2。
2. 誤：ノイズがトレース級でなければ、解は関数にならない。正：$\gamma>\frac d2-1$ なら関数になる。理由：熱半群が正則性を1だけ上げる（定理4.3）。
3. 誤：円筒Wiener過程は $L^2(D)$ に値をとるBrown運動である。正：$L^2(D)$ には入らず、試験関数との対だけが意味をもつ。理由：$\sum\beta_k(t)^2=\infty$ a.s.
4. 誤：確率畳み込みはマルチンゲールなので、Doobの不等式が使える。正：使えない。因数分解法を使う。理由：被積分関数が終端の時刻 $t$ に依存する。
5. 誤：熱方程式の解は、SDEと同じく時間について $1/2$ 未満のHölder連続である。正：点を固定すると $1/4$ 未満。理由：定理4.5。各モードは $1/2$ 未満だが、和は粗くなる。
6. 誤：格子の各点に $\sqrt{\Delta t}\,\eta$ を足せばよい。正：$\sqrt{\Delta t/\Delta x^d}\,\eta$。理由：誤った係数では分散が $\Delta x^d$ に比例して消える（実験12-A）。
7. 誤：$\partial_t-\Delta$ と $\partial_t-\frac12\Delta$ の文献の公式は、そのまま混ぜてよい。正：定常分散が2倍、時間増分の係数が $\sqrt2$ 倍ずれる。換算表を通す。
8. 誤：不変測度は $e^{-2\mathcal E(u)}$ を密度にもつ。正：Gauss測度 $\mu$ に対する密度 $\exp(-2\int V)$ と書く。理由：無限次元にLebesgue測度はない。勾配系に限る。
9. 誤：$V(u)=\frac{u^4}4-\frac{u^2}2$ なら、確率Allen–Cahn方程式は双安定である。正：領域と境界条件による。$(0,\pi)$ のDirichlet条件では $u\equiv0$ だけが安定。理由：§3.10 の反例。
10. 誤：2つの安定状態があれば、不変確率測度も2つある。正：$\varepsilon>0$ なら1つ。理由：ノイズが井戸の間をつなぐ。収束が指数的に遅くなるだけである。
11. 誤：全直線やNeumann条件でも、同じ公式の定常分布がある。正：ない。理由：全直線では分散が $\sqrt{t/(2\pi)}$ で増え、Neumann条件では零モードがBrown運動になる。
12. 誤：乗法的ノイズは、Stratonovich型で解釈しても有限の補正で直せる。正：時空ホワイトノイズでは補正が $\frac{\kappa^2}{2\Delta x}u$ で発散する。理由：$\delta(0)$ が現れる。
13. 誤：強解・弱解はSDEと同じ意味である。正：解析的な軸と確率論的な軸の2つがある。理由：表 §3.5。mild解は確率論的には強解になりうる。
14. 誤：変分法は半群の方法より一般的なので、時空ホワイトノイズも扱える。正：$V=H_0^1$ では $B=I$ を扱えない。理由：$I\notin L_2(L^2,L^2)$。
15. 誤：輸送ノイズ $g\,\partial_xu\,d\beta$ は、どの $g$ でも加えてよい。正：Itô型では $g^2\le2$（拡散係数1のとき）が要る。理由：命題8.3。Stratonovich型ならどの $g$ でもよい。
16. 誤：小さい加法的ノイズは、解の大域存在に影響しない。正：$u^2$ の非線形項では、確率1で爆発する。理由：定理6.4。
17. 誤：ある時刻の法則が2つのパラメータで同値なら、道の法則も同値である。正：違う。反応率 $\rho$ では、定常法則は $d\le3$ で同値だが、道の法則が同値なのは $d=1$ だけである。理由：前者の条件は $\sum\lambda_k^{-2}<\infty$、後者は $\sum\lambda_k^{-1}<\infty$。
18. 誤：$T$ を固定するとドリフトは推定できない（SDEの常識）。正：SPDEの拡散係数 $\theta$ は、空間分解能を上げれば一致推定できる。反応率は $d=1$ ではできない。理由：命題13.3、13.4。
19. 誤：格子を細かくするほど、RDMEは正確になる。正：$d\ge2$ の2分子反応では、反応が起こらなくなる。理由：命題13.2。
20. 誤：空間のモデルでは、反応のノイズだけ入れればよい。正：拡散に伴う保存型のノイズが要る。理由：省くと、Poisson分布のはずの系に偽の相関長が現れる（命題13.1）。
21. 誤：Dean–Kawasaki方程式を差分法で解けば、連続体のSPDEの解に近づく。正：方程式は粒子系の書き直しで、連続な密度の解をもたない。理由：§3.11。格子の計算は、格子幅を含めた1つのモデルとして扱う。
22. 誤：$d=2$ で格子を細かくすると結果が変わるのは、数値誤差である。正：連続極限が関数でないことの現れである。理由：点分散が $\frac{\log2}{4\pi}$ ずつ増える。
23. 誤：Wick3乗は $d=3$ でも、各時刻の超関数として定まる。正：時刻を固定した分散が対数発散する。理由：命題11.3。
24. 誤：定常分散が正しいスキームは、道の近似もよい。正：Crank–Nicolson法は定常分散が厳密だが、強誤差の定数は陰的Euler法の約1.5倍（2乗平均）である。理由：高波数で $m\to-1$。
25. 誤：$N$ を固定して時間刻みを細かくし、傾きが $1$ なら、強1次と結論してよい。正：$N^2\Delta t\gg1$ の範囲で測る。理由：$N$ を固定すれば有限次元のSDEで、加法的ノイズのEuler法は強1次になる。
26. 誤：Kramers公式の値と、有限の $\varepsilon$ のシミュレーションが29%ずれたので、実装が誤っている。正：漸近公式の補正で説明できる大きさである。理由：実験9-C。
27. 誤：DPDEという語の意味は自明である。正：この教材では決定論的PDEと解釈したことを、最初に書く。

## 5. 参考文献

確認の段階は次のとおり。**照合**：この設計で、論文の要旨か本文、または出版社・書誌データベースのページを開いて確かめた。無印：核心ノートの文献表から引き継いだもので、使う章の着手時に定理番号と仮定を確かめる。検索と自動要約を通した確認を含むので、[[品質基準・執筆規約]] §5.1 の R1（原文確認）には当たらない。

**教科書**

- G. Da Prato, J. Zabczyk, *Stochastic Equations in Infinite Dimensions*, 2nd ed., Cambridge University Press, 2014.（第3〜6章）
- G. Da Prato, J. Zabczyk, *Ergodicity for Infinite Dimensional Systems*, Cambridge University Press, 1996.（第9章）
- J. B. Walsh, "An introduction to stochastic partial differential equations", LNM 1180, Springer, 1986.（第7章）
- W. Liu, M. Röckner, *Stochastic Partial Differential Equations: An Introduction*, Springer, 2015.（第5・8章）
- R. C. Dalang, M. Sanz-Solé, *Stochastic Partial Differential Equations, Space-time White Noise and Random Fields*, Springer。arXiv:2402.02119 で読める。【照合】出版年は着手時に確認する。（第4・7章）
- 舟木直久、乙部厳己、謝賓『確率偏微分方程式』岩波数学叢書、岩波書店、2019年。【照合】（全般。訳語の基準にもする）
- N. Berglund, *An Introduction to Singular Stochastic PDEs*, EMS Press, 2022.【照合】（第9・11章）
- G. J. Lord, C. E. Powell, T. Shardlow, *An Introduction to Computational Stochastic PDEs*, Cambridge University Press, 2014.（第12章）
- A. Bain, D. Crisan, *Fundamentals of Stochastic Filtering*, Springer, 2009.（第10章）

**論文**

- R. C. Dalang, "Extending the martingale measure stochastic integral with applications to spatially homogeneous s.p.d.e.'s", *Electron. J. Probab.* 4, 1999.【書誌だけ照合】（定理4.4）
- R. C. Dalang, L. Quer-Sardanyons, "Stochastic integrals for spde's: a comparison", *Expo. Math.* 29, 2011.（第7章）
- N. V. Krylov, B. L. Rozovskii, "Stochastic evolution equations", 1979（英訳 *J. Soviet Math.* 16, 1981）.（定理8.1）
- J. Fernández Bonder, P. Groisman, "Time–space white noise eliminates global solutions in reaction–diffusion equations", *Physica D* 238, 2009, 209–215.【照合】非線形項は $(u^+)^p$ で、定理6.4 の $u^2$ とは少し違う。（第6章）
- N. Berglund, B. Gentz, "Sharp estimates for metastable lifetimes in parabolic SPDEs: Kramers' law and beyond", *Electron. J. Probab.* 18, 2013。【照合】ノイズの規約は $\sqrt{2\varepsilon}$。（第9章）
- F. Barret, "Sharp asymptotics of metastable transition times for one dimensional SPDEs", arXiv:1201.4440.【題名だけ照合】（第9章）
- V. Konarovskyi, T. Lehmann, M.-K. von Renesse, "Dean–Kawasaki dynamics: ill-posedness vs. triviality", *Electron. Commun. Probab.* 24, 2019.（第10章。査読 E3 で定理1と照合済み）
- G. Da Prato, A. Debussche, "Strong solutions to the stochastic quantization equations", *Ann. Probab.* 31, 2003.（第11章）
- M. Hairer, M. D. Ryser, H. Weber, "Triviality of the 2D stochastic Allen–Cahn equation", *Electron. J. Probab.* 17, 2012.【照合】（第11章）
- P. Tsatsoulis, H. Weber, "Spectral gap for the stochastic quantization equation on the 2-dimensional torus", arXiv:1609.08447.【照合】（第11章）
- J.-C. Mourrat, H. Weber, "The dynamic $\Phi^4_3$ model comes down from infinity", *Comm. Math. Phys.* 356, 2017.【照合】（第11章）
- M. Hairer, "A theory of regularity structures", *Invent. Math.* 198, 2014；"Solving the KPZ equation", *Ann. of Math.* 178, 2013.（第11章）
- M. Gubinelli, P. Imkeller, N. Perkowski, "Paracontrolled distributions and singular PDEs", *Forum Math. Pi* 3, 2015.（第11章）
- A. M. Davie, J. G. Gaines, "Convergence of numerical schemes for the solution of parabolic stochastic partial differential equations", *Math. Comp.* 70, 2001.（第12章）
- A. Jentzen, P. E. Kloeden, "Overcoming the order barrier in the numerical approximation of stochastic partial differential equations with additive space–time noise", *Proc. R. Soc. A* 465, 2009.（第12章）
- A. Djurdjevac, M. Gerencsér, H. Kremp, "Higher order approximation of nonlinear SPDEs with additive space-time white noise", arXiv:2406.03058.【照合】時間ほぼ1次、空間ほぼ1/2次。（第12章）
- M. Huebner, B. L. Rozovskii, "On asymptotic properties of maximum likelihood estimators for parabolic stochastic PDE's", *Probab. Theory Related Fields* 103, 1995, 143–163.【照合】（第13章）
- I. Cialenco, "Statistical inference for SPDEs: an overview", *Stat. Inference Stoch. Process.* 21, 2018。arXiv:1712.05445.【照合】一致性の条件と $d=1$ の反応率の例。（第13章）
- R. Altmeyer, M. Reiß, "Nonparametric estimation for linear SPDEs from local measurements", *Ann. Appl. Probab.* 31, 2021。arXiv:1903.06984.【照合】（第13章）
- M. Bibinger, M. Trabs, "Volatility estimation for stochastic PDEs using high-frequency observations", *Stochastic Process. Appl.* 130, 2020.（第13章）
- S. A. Isaacson, "The reaction-diffusion master equation as an asymptotic approximation of diffusion to a small target", *SIAM J. Appl. Math.* 70, 2009；S. Hellander, A. Hellander, L. Petzold, "Reaction-diffusion master equation in the microscopic limit", *Phys. Rev. E* 85, 2012.（第13章）

残りの原論文（確率Navier–Stokes、KPZのゆらぎ、フィルタリング）は核心ノート §14 にある。

## 6. 依存関係と正本の割当

### 6.1 章の依存

```mermaid
graph LR
  M7A[M7-8,13,14,16,18] --> C1[第1章]
  M7B[M7-26] --> C2[第2章]
  PR3[PR3-8,11] --> C3[第3章]
  C1 --> C2 --> C3 --> C4[第4章]
  PR4[PR4-7,9] --> C4
  C4 --> C5[第5章] --> C12[第12章]
  C5 -.-> C6[第6章]
  C6 -.-> C7[第7章]
  C5 -.-> C8[第8章]
  M719[M7-19] -.-> C8
  C6 -.-> C9[第9章]
  PR5[PR5-8,12] -.-> C9
  C8 -.-> C10[第10章]
  PR7[PR7 平均場・フィルタリング] -.-> C10
  C6 -.-> C11[第11章]
  C4 -.-> C13[第13章]
  C12 -.-> C13
  PR9[PR9-1,8、MB2-8] -.-> C13
```

実線は先に書く部分、点線は保留する部分の依存である。循環はない。

| 前提 | 使う章 | 使う内容 |
|---|---|---|
| M7-8 | 1、2、3 | スペクトル定理、min-max原理、Hilbert–Schmidt作用素 |
| M7-13、14 | 1、4、6 | $C_0$ 半群、解析半群の平滑化、半線形方程式の局所解 |
| M7-18 | 3、4 | Bochner積分、閉作用素との交換 |
| M7-19 | 8 | Gelfandの三つ組、Lions–Magenesの補題 |
| M7-26 | 2、3 | 共分散作用素、Karhunen–Loève展開、Cameron–Martin空間 |
| PR3-8、11 | 3、4、付録 | 連続性定理の証明、Doobの不等式 |
| PR4-7、9、10 | 4、12 | OU過程、強収束・弱収束、安定性 |
| PR5-1、4、8、12 | 5、6、9 | 2種類の一意性、爆発判定、エルゴード性、準ポテンシャル |
| PR9-1、8、MB2-8 | 13 | 連続観測の尤度、識別可能性、線形ノイズ近似 |

**後続**：MB4-8（空間確率モデル）は PR8 の第4・12・13章を引用する。MB6 は第13章の識別可能性を例に使う。

### 6.2 正本の割当

| 概念 | 正本 | 他の冊での扱い |
|---|---|---|
| トレース級・Hilbert–Schmidt作用素、Karhunen–Loève展開、Cameron–Martin空間 | M7-8、26 | PR8 は引用 |
| 時空ホワイトノイズ、Gauss測度の同値・特異（対角の場合） | PR8-2 | M7-26 は主張だけ |
| Hilbert空間値の確率積分、確率Fubini | PR8-3 | M7-26 は主張だけ。PR9-6 が使う決定論的な核の確率Fubiniは PR4-3 |
| 確率畳み込みが $H$ 値で定まる条件（定理4.1）、確率熱方程式の可解性・正則性・不変測度 | PR8-4 | M7-26 は主張と条件、級数の計算例だけ |
| 解の概念の2軸 | PR8-5 | SDEの強解・弱解は PR4-6、PR5-1 |
| 空間ノイズの離散化係数、SPDEの収束次数 | PR8-12 | SDEの数値解法は PR4-9,10。SIM-D15 は実装 |
| 有限次元のKramers公式、準ポテンシャル | PR6-10、PR5-12 | PR8-9 は無限次元版だけ |
| 平均場極限、フィルタリング方程式の導出 | PR7 | PR8-10 はSPDEとしての適切性だけ |
| 系サイズ展開、線形ノイズ近似 | MB2-8 | PR8-13 は空間版だけ |
| RDMEの格子極限（命題13.2） | PR8-13 | MB4-8 は引用。モデルの使い方は MB4-8 |
| SPDEのパラメータ推定 | PR8-13 | PR9 は扱わない |

## 7. 既存教材との関係

- **核心ノート**：先に書く部分の証明は、各章へ移す。移した後、ノートには主張と章へのリンクを残し、概観ノートとして存続させる。
- **SIM-D15**（確率熱方程式のモード分散、[[設計書_R7_数値シミュレーション教材]]）：領域が $(0,1)$ なので、中点の分散は $\frac18$。この冊の $(0,\pi)$ での値 $\frac\pi8$ と、公式 $\frac{\sigma^2L}{8\theta}$ で結ばれる。SIM-D15 を実験4-Aと12-Aの実装の出発点にする。

この設計の途中で見つけた、他の文書の食い違い（この設計書では直していない）：

| 場所 | 内容 | 直し方の案 |
|---|---|---|
| 核心ノート §13.3 の表 | 確率Allen–Cahn方程式の実験で「2つの井戸の間の遷移」を見るとあるが、ノートの基準の領域 $(0,\pi)$ とDirichlet条件では井戸は1つしかない | 「Neumann条件、または $L>\pi$」と書き添える。§3.10 の実験9-C に置き換える |
| 核心ノート §6.3 | （解消済み）$\sqrt{2\varepsilon}\,dW$ を使っていたが、$\sqrt{2D}\,dW$、$\nu\propto e^{-\mathcal E/D}$ に改められ、$\varepsilon=2D$ の換算も書かれた | 対応は不要。この冊では $\sqrt\varepsilon\,dW$、$\nu\propto e^{-2\mathcal E/\varepsilon}$ と書く |
| 核心ノート §11 末尾 | フィルタリングの一般論を PR9 に置くとある | 裁定13により PR7-II-6 |
| [[全体カリキュラム統合設計]] §1.4 | 保留する PR8 の章を169頁とする。核心ノートの案の頁を足すと178頁 | （反映済み）この設計書の180頁に置き換えた（先に書く部分は152頁、付録8頁） |
| 核心ノート §12.3 の5 | 指数Euler法の時間誤差 $M^{-1}$ が要確認 | arXiv:2406.03058 の要旨と、実験12-C（傾き $0.99$）で裏づけが取れた |

## 8. 作業指示と受入基準

### 8.1 作業の順序

1. 前提の章（§6.1 の実線）が検証に合格していることを確かめる。
2. 第1章 → 第2章 → 第3章 → 第4章 → 第5章 → 第12章の順に書く。第0章は最後に、図と表を本文に合わせて書く。
3. 第4章と第12章は、実験を先に作り、理論値と合ってから本文を書く。
4. 先に書く部分がすべて合格したら、保留する章の着手条件（§2.2）を見直し、書く章をユーザーに確認する。
5. 保留する章を書くときは、第11章と第13章の引用文献を先に開き、定理の番号と仮定を確かめる。

### 8.2 全章共通の受入基準

1. すべての定理に、仮定（番号つき）とラベルがある。【引用】の行には、確認の段階と文献がある。
2. 空間次元、領域、境界条件、ノイズの共分散の4つを、方程式ごとに書いている。1つでも欠けた定理は不合格とする。
3. 解の概念を「解析的に○○、確率論的に○○」と書いている。
4. $\Delta$ と $\frac12\Delta$、$\sqrt\varepsilon$ と $\sqrt{2\varepsilon}$ の規約を、引用した式ごとに換算している。
5. 仮定を外した反例が2つ以上ある（第0・5章は1つ以上）。
6. 数値実験に、理論値、許容誤差、負の対照、失敗条件がそろい、乱数の種を固定したスクリプトが合否を返す。
7. §4 の該当項目と照合した記録がある。
8. 他の冊が正本の証明を書き直していない（§6.2）。

### 8.3 章別の受入基準

| 章 | 追加の基準 |
|---|---|
| 1 | min-max原理の向きを、Dirichlet条件とNeumann条件の両方の例で確かめている |
| 2 | 次元の表があり、各行が命題2.5か形式的導出のどちらによるかを書いている |
| 3 | 円筒Wiener過程を $U$ 値過程として書いた文が1つもない。確率Fubiniの仮定を原典で確かめている |
| 4 | 定理4.2 の証明が、Weylの漸近式を使わずに完結している。定理4.4 の上下の評価を、熱と波動の両方で書いている |
| 5 | 比較表の各欄に、当てはまる例と当てはまらない例が1つずつある |
| 12 | §3.6 のスキームの表を、実装した値で再現している。12-B で $N^2\Delta t\gg1$ を確かめている |
| 6 | 定理6.4 の比較を道ごとの不等式として証明している |
| 7 | Itô型とStratonovich型の区別を、格子幅つきの補正項で示している |
| 8 | 4条件を、少なくとも3つの方程式で1つずつ確かめた表がある |
| 9 | 井戸の数を、領域の長さと境界条件から判定している。漸近公式とシミュレーションの差を、有限の $\varepsilon$ の補正と時間刻みに分けている |
| 10 | Dean–Kawasaki方程式に「解く」という語を使っていない |
| 11 | §3.14 の「書かない」の列に踏み込んでいない。引用だけの結果にその旨の表示がある |
| 13 | 識別可能性の主張に、次元、$T$、$N$ のどれを動かすかが書いてある |

### 8.4 検証者への指示

- 定理4.2、4.4、6.4、命題9.3、13.2、13.4 は、本文を見ずに主張だけから証明し直す。
- 定数（$\frac\pi8$、$\sqrt{h/\pi}$、$\frac{\log2}{4\pi}$、$\frac\pi{4\sqrt2}$、$\frac{2\sqrt2}3$、$\kappa^4/8$）は、別の方法で計算する。
- 引用した定理は、文献の規約（Laplacianの係数、ノイズの係数、領域）を写し取ってから換算を確かめる。

## 9. 未決事項

1. **DPDEの意味**（ユーザー確認事項、D11）。
2. **保留する180頁を書くかどうか**（ユーザー確認事項）。先に書く152頁だけで区切っても、第0〜5・12章は単独で完結する。
3. 定理3.5（確率Fubini）の正確な仮定、付録の非等方型の連続性定理の指数条件は、執筆時に原典で確かめるか、証明を書く。
4. super-Brown運動の密度の道ごとの一意性、3次元確率Navier–Stokes方程式の一意性の現状は、着手時の文献で確認する。
5. $1$ 次元 $L>\pi$ でのKramers公式の前因子は、この設計書では計算していない。
6. 局所平均の観測で、情報量の計算は定常・一定係数の場合の形式的なもの。変数係数の定理は引用だけである。
7. 頁数と演習数は見積もりである。第4章を書いた時点で実績と比べて見直す。

## 付録A　検算の記録

スクリプトは `検算スクリプト/設計2/` にある。乱数の種は固定し、`s8_check1.py` と `s8_check2.py` は不一致なら非0で終了する。`s8_check3.py` は比と標準誤差を表示する。

| ファイル | 内容 | 所要時間（目安） |
|---|---|---|
| `s8_check1.py` | 乱数を使わない計算13項目 | 約30秒 |
| `s8_check2.py A`〜`E` | モンテカルロ計算5項目（引数で1項目ずつ） | 各10秒〜1分 |
| `s8_check3.py D R dt N` | 準安定遷移。$R=0$ なら求積だけ。引数 $D$ は $\varepsilon/2$ | $D=0.125$、$R=2000$ で1〜2分 |

| 主張 | 方法 | 結果 |
|---|---|---|
| §3.6 の表の $C$ と $C'$ | $2\times10^6$ モードの和 | $\Delta t=10^{-3}$〜$10^{-5}$ で4桁一定。$C'$ は積分値と相対 $10^{-3}$ |
| ノイズの係数 | 離散系の定常分散の厳密値 | §3.6 の4値 |
| 有色ノイズの強次数 | モード和 | $0.250,0.500,0.749$ |
| 点分散の増分（$d=2,3$） | 格子和 | 相対 $2\times10^{-4}$ 以下 |
| Wick3乗の分散 | 離散Fourier変換 | $d=2$ は収束、$d=3$ は増分が理論と $4\%$ |
| 波動方程式の $t^2/4$ | 級数 | 相対 $10^{-6}$ |
| 乗法的ノイズの2次モーメント | 2点関数の漸化式と外挿 | $3.2763$ 対 $3.2751$ |
| 命題13.2 | 線形方程式の直接解 | 相対 $10^{-14}$。$d=2$ の増分も一致 |
| 遷移状態のエネルギー、前因子の積 | 求積、$4\times10^5$ 項の積 | $\frac{2\sqrt2}3$ と $10^{-5}$、積は $3\times10^{-6}$ |
| 比較SDEの平均爆発時間 | 二重積分と常微分方程式 | $15.7856$ で一致 |
| 命題13.1 | 格子のLyapunov方程式 | 相対 $10^{-14}$ |
| 強誤差の次数、距離の縮小、爆発、確率的放物性、スペクトルMLE | モンテカルロ | §3 の各実験の値 |
| 準安定遷移 | モンテカルロと有効1次元の求積 | 比 $1.007\pm0.021$ |

**検算していないもの**：定理4.6・4.7の道の連続性、定理6.1〜6.3の存在証明、定理8.1、Gibbs測度の極限移行、第11章で引用だけとした結果、局所平均の観測の定理。実験4-A と9-B は、核心ノートと査読 E3 の計算を引用したもので、ここでは再計算していない。実験2・3・7・10章の設定と、13-C のGillespie法は、まだ走らせていない。

**検算の途中で直したもの**：比較SDEの平均爆発時間は、最初の求積では $15.69$ となった。内側の積分の鋭いピークを求積が拾い損ねていたためで、対数格子に変え、常微分方程式の別法と一致することを確かめた。このような特異な積分は、2つの方法で計算すること。
