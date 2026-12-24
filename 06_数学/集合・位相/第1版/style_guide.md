# 執筆スタイルガイド（集合・位相——反例で学ぶ、M2）

正本は `parts/*.tex`。`集合・位相.tex` と PDF は `python build.py compile` で作る生成物なので、手で直さない。

- 共通の基準：`00_学習管理/総合強化計画/品質基準・執筆規約.md`。文体は「だ・である」調、句読点は「、。」。
- 環境：`teigi` 定義、`teiri` 定理、`meidai` 命題、`hodai` 補題、`kei` 系、`rei` 例、`hanrei` 反例（ここまで通し番号）、`reidai` 例題、`enshu` 演習、`proof` 証明、`kaitou{ラベル}` 解答。`tcolorbox` に包まれるのは定義・定理・命題・例題だけである。
- 箱：`goalbox` 到達目標、`pointbox[題]`、`warnbox[題]`、`linkbox[題]`、`supbox[題]`、`summarybox` 章末まとめ。
- 厳密さのラベル：`\Shoumei` `\Houshin` `\Keishiki` `\Inyou` `\Suuchi`。定理・命題・補題・系の一つ一つに付ける。
- 演習の難易度：`\Nan{A}`〜`\Nan{D}`。
- ラベル：`ch:NN`、`sec:NN-x`、`def:`、`thm:`、`prop:`、`lem:`、`cor:`、`ex:`、`cex:`、`reidai:`、`enshu:`、`eq:`、`fig:`、`tab:`。参照は `\cref`。
- 人名は漢字・カタカナで書く。文献一覧の著者名だけ原綴とする。
- 仮定は (H1), (H2) と番号を付け、証明と反例の両方から参照する。
