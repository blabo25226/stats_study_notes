# 執筆スタイルガイド（計算物理学、PH11）

正本は `parts/*.tex`。`計算物理学.tex` と PDF は `python build.py compile` で作る生成物なので、手で直さない。

- 共通の基準：`00_学習管理/総合強化計画/品質基準・執筆規約.md`。文体は「だ・である」調、句読点は「、。」。
- 環境：`teigi` 定義、`teiri` 定理、`meidai` 命題、`hodai` 補題、`kei` 系、`rei` 例、`hanrei` 反例（ここまで通し番号）、`reidai` 例題、`enshu` 演習、`proof` 証明、`kaitou{ラベル}` 解答。
- 箱：`goalbox`、`pointbox[題]`、`warnbox[題]`、`linkbox[題]`、`supbox[題]`、`summarybox`。
- 厳密さのラベル：`\Shoumei` `\Houshin` `\Keishiki` `\Inyou` `\Suuchi`。
- 演習の難易度：`\Nan{A}`〜`\Nan{D}`。解答は `chNN_ans.tex` に書く。
- ラベル：`ch:NN`、`sec:NN-x`、`def:`、`thm:`、`prop:`、`lem:`、`cor:`、`ex:`、`cex:`、`reidai:`、`enshu:`、`eq:`、`fig:`、`tab:`。参照は `\cref`。
- 人名は漢字・カタカナで書く。文献一覧の著者名だけ原綴とする。
- 仮定は (H1), (H2) と番号を付ける。反例は外した仮定を1つに絞る。
- 読者：大学の数学（M5、M6 を含む）と PH1 は知っている。数値計算は初めて。物理の語は初出で説明する。
- 身分の区別：定理（証明する）、経験則、手順（約束）、モデル。
- 記号：刻み $h$（時間 $\Delta t$、空間 $\Delta x$）、機械イプシロン $\varepsilon_{\mathrm{mach}}=2^{-52}$、丸めの単位 $\mathrm u=2^{-53}$（立体）、誤差 $E$、相対条件数 $\kappa$。

## verify/ の約束

1. 冒頭に目的、合格の基準と失敗の条件を、実行の前に書く。結果を見て変えない。
2. 乱数は `numpy.random.default_rng(seed)`。種と反復数を書く。
3. Python と numpy の版と環境を表示する。
4. 数値は `assert` で確かめ、不一致なら非0で終わる。許容誤差を書く。
5. 本文の式を写して微分するだけにせず、別の方法でも同じ値を確かめる。
