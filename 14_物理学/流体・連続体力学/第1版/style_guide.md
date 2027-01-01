# 執筆スタイルガイド（流体・連続体力学、PH9）

正本は `parts/*.tex`。`流体・連続体力学.tex` と PDF は `python build.py compile` で作る生成物なので、手で直さない。

- 共通の基準：`00_学習管理/総合強化計画/品質基準・執筆規約.md`。文体は「だ・である」調、句読点は「、。」。
- 環境：`teigi` 定義、`teiri` 定理、`meidai` 命題、`hodai` 補題、`kei` 系、`rei` 例、`hanrei` 反例（ここまで通し番号）、`reidai` 例題、`enshu` 演習、`proof` 証明、`kaitou{ラベル}` 解答。`tcolorbox` に包まれるのは定義・定理・命題・例題だけである。
- 箱：`goalbox` 到達目標、`pointbox[題]`、`warnbox[題]`、`linkbox[題]`、`supbox[題]`、`summarybox` 章末まとめ。
- 厳密さのラベル：`\Shoumei` `\Houshin` `\Keishiki` `\Inyou` `\Suuchi`。定理・命題・補題・系の一つ一つに付ける。
- 演習の難易度：`\Nan{A}`〜`\Nan{D}`。
- 解答：各章の演習の解答は `chNN_ans.tex` に書き、その章の直後に読み込む。演習のラベルは `enshu:01-A1` のように章番号を入れる。
- ラベル：`ch:NN`、`sec:NN-x`、`def:`、`thm:`、`prop:`、`lem:`、`cor:`、`ex:`、`cex:`、`reidai:`、`enshu:`、`eq:`、`fig:`、`tab:`。参照は `\cref`。
- 人名は漢字・カタカナで書く（対応表は `.agents/terminology/names.yaml`）。文献一覧の著者名だけ原綴とする。
- 仮定は (H1), (H2) と番号を付け、証明と反例の両方から参照する。
- 別行立ての数式に文を入れるときは、文全体を1つの `\text{...}` に入れ、中の数式を `$...$` で書く（和文と数式の間に空きが入る）。
- 読者：大学の数学（解析、線形代数、常微分・偏微分方程式、ベクトル解析 M4、フーリエ解析、複素解析）は高い水準で知っているが、物理は PH1「力学・振動・波動」、PH2「電磁気学」、PH3「熱力学」、PH4「解析力学」（第1〜4・8〜12章）、PH5「統計力学」で初めて学んだ人。流体力学は初めてとみなし、物理の語・現象・単位・数の大きさは初めから説明する。
- 法則（実験で確かめられた主張）、定義、仮定、モデル（近似）、定理（数学的な帰結）のどれかを、式を出すたびに言葉で区別する。
- 近似には「無次元量が1より十分小さい」という形の条件を書く。
- 単位系は SI。単位は `\mathrm{m/s}` のように立体で書き、数値と単位の間を `\,` で空ける。時間因子は $e^{-i\omega t}$。
- 記号（`.agents/terminology/notation.yaml` に従う）：
  - 空間ベクトルは太字 $\bm x, \bm X, \bm u, \bm\omega$、成分は細字 $x_i, X_i, u_i, \omega_i$（$i=1,2,3$、または $(x,y,z)$）。
  - 速度 $\bm u$、密度 $\rho$、圧力 $p$、粘性率 $\mu$、動粘性率 $\nu=\mu/\rho$、応力テンソル $\sigma_{ij}$。
  - 物質座標（初期位置） $\bm X$、空間座標 $\bm x$、流れの写像 $\bm x=\bm\chi(\bm X,t)$、物質微分 $\frac{D}{Dt}=\partial_t+\bm u\cdot\nabla$。
  - 速度勾配 $(\nabla\bm u)_{ij}=\partial_j u_i$（行が成分、列が微分変数）、歪み速度テンソル $e_{ij}=\frac12(\partial_j u_i+\partial_i u_j)$、回転テンソル $w_{ij}=\frac12(\partial_j u_i-\partial_i u_j)$、渦度 $\bm\omega=\nabla\times\bm u$。この規約では $w\,\dd\bm x=\frac12\bm\omega\times\dd\bm x$、$\nabla\bm u=e+w$ となる。
  - 変形勾配 $F_{ij}=\partial\chi_i/\partial X_j$、ヤコビアン $J=\det F$。
  - 流れ関数 $\psi$、速度ポテンシャル $\phi$、拡散係数 $D$、クヌーセン数 $\mathrm{Kn}=\lambda/L$、レイノルズ数 $\mathrm{Re}=UL/\nu$、ペクレ数 $\mathrm{Pe}=UL/D$。
  - 衝突の宣言：代表長さ $L$ は確率解析の生成作用素 $L$ と同じ文字なので、両方が現れる節では生成作用素を $L_{\mathrm{gen}}$ のように添字で区別するか章頭で断る。渦度 $\bm\omega$ と角周波数 $\omega$、歪み速度テンソル $e$ と自然対数の底 $\mathrm{e}$（または $\exp$）も章頭で区別する。第3章の粘性係数 $\lambda,\mu$ と第14章（予定）のラメ定数 $\lambda,\mu$ が衝突する予定である。
- 章の終わりに、設計書 P3 §3.0 の5点（数学で短縮できる点、物理として新しい点、次元・単位、実験的背景、極限・近似）を1つの箱にまとめる。
- 改頁の調整には `\needroom{長さ}` を使う（プリアンブルで定義済み）。
- 書けた章だけを収める。先に書かれていない章があるときは、`chNN.tex` の先頭で `\setcounter{chapter}{NN-1}` とし、章番号が設計書と合うようにする。
