# 執筆スタイルガイド（ベクトル解析・テンソル解析入門、M4）

正本は `parts/*.tex`。`ベクトル解析・テンソル解析入門.tex` と PDF は `python build.py compile` で作る生成物なので、手で直さない。

- 共通の基準：`00_学習管理/総合強化計画/品質基準・執筆規約.md`。文体は「だ・である」調、句読点は「、。」。
- 環境：`teigi` 定義、`teiri` 定理、`meidai` 命題、`hodai` 補題、`kei` 系、`rei` 例、`hanrei` 反例（ここまで通し番号）、`reidai` 例題、`enshu` 演習、`proof` 証明、`kaitou{ラベル}` 解答。
- 箱：`goalbox` 到達目標、`pointbox[題]`、`warnbox[題]`、`linkbox[題]`、`supbox[題]`、`summarybox` 章末まとめ。
- 厳密さのラベル：`\Shoumei` `\Houshin` `\Keishiki` `\Inyou` `\Suuchi`。定理・命題・補題・系の一つ一つに付ける。
- 演習の難易度：`\Nan{A}`〜`\Nan{D}`。解答は `chNN_ans.tex` に書き、その章の直後に読み込む。
- ラベル：`ch:NN`、`sec:NN-x`、`def:`、`thm:`、`prop:`、`lem:`、`kei:`、`ex:`、`cex:`、`reidai:`、`enshu:`、`eq:`、`fig:`、`tab:`。章番号を含める（`thm:03-green`）。参照は `\cref`。
- 人名は漢字・カタカナで書く。文献一覧の著者名だけ原綴とする。
- 仮定は (H1), (H2) と番号を付け、証明と反例の両方から参照する。
- ベクトル場は太字にしないで $F=(F_1,F_2,F_3)$、点は $x$ と書く。平面の座標は $(x,y)$ か $(x_1,x_2)$。
- 偏微分は $\partial_i=\partial/\partial x_i$。1つの項で2回現れる添字は和をとる（和の記号を書くときもある）。
- 内積は $a\cdot b$、外積は $a\times b$。回転は $\nabla\times F$、発散は $\nabla\cdot F$、ラプラシアンは $\Delta$。
- 線積分は $\int_\gamma F\cdot\dd r$、面を貫く量（流束）は $\int_S F\cdot n\,\dd S$。閉曲線と境界は $\oint$。
- 確率の収支の流れは $J=bp-\frac12\nabla\cdot(ap)$（PR6 と同じ）。
- 書けた章だけを収める。`chNN.tex` の先頭で `\setcounter{chapter}{NN-1}` とし、章番号を設計書に合わせる。`build.py` の `CHAPTERS` に番号を足す。
