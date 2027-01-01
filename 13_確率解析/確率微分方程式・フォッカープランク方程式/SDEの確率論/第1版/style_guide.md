# 執筆スタイルガイド（SDEの確率論、PR5）

正本は `parts/*.tex`。`SDEの確率論.tex` と PDF は `python build.py compile` で作る生成物なので、手で直さない。

- 共通の基準：`00_学習管理/総合強化計画/品質基準・執筆規約.md`。文体は「だ・である」調、句読点は「、。」。
- 体裁は PR4（伊藤解析とSDE基礎）の style_guide にそろえる。環境は `teigi` 定義、`teiri` 定理、`meidai` 命題、`hodai` 補題、`kei` 系、`rei` 例、`hanrei` 反例（通し番号）、`reidai` 例題、`enshu` 演習、`proof` 証明、`kaitou{ラベル}` 解答。
- 箱：`goalbox`、`pointbox[題]`、`warnbox[題]`、`linkbox[題]`、`summarybox`。
- 厳密さのラベル：`\Shoumei` `\Houshin` `\Inyou`。定理・命題・補題・系の一つ一つに付ける。
- 演習の難易度：`\Nan{A}`〜`\Nan{D}`。解答は `chNN_ans.tex` に書き、章の直後に読み込む。
- ラベル：章番号を入れる（`ch:04`、`sec:04-scale`、`thm:04-exit`、`enshu:04-A1`）。参照は `\cref`。
- 章の並び：到達目標、前提、位置、証明なしに使う定理の表、記号の表、節、数値実験、まとめの箱、演習。
- 人名は漢字・カタカナで書く。文献一覧の著者名だけ原綴とする。
- 仮定は (H1), (H2) と番号を付ける。
- 他の冊の結果は「PR4 定理3.4」のように引用し、番号と仮定は原稿で確かめる。
- 記号：確率 $P$、期待値 $E$。速度測度は `\mm`（$\mathfrak m$）、密度 $\mathfrak m'$。速度測度の規約は $\mathfrak m'=2/(as')$（生成作用素 $L=\frac{d}{d\mathfrak m}\frac{d}{ds}$）。$\operatorname{sgn}0=0$ の対称な局所時間を使う。CIR過程は $\kappa$（速さ）、$m$（水準）、$q=2\kappa m/\sigma^2$。
- 数値実験の図は `figs/` に PDF で置き、`第1版/figs/…` の形で読み込む。
- 書けた章だけを `build.py` の `CHAPTERS` に入れる。先の章がないときは `chNN.tex` の先頭で `\setcounter{chapter}{NN-1}` とする。
