---
name: study-validate
description: "教材の機械的検証、用語辞書・TeX・リンク・計算のチェック。"
---

# 検証
- 対象ファイル/章と受入基準を決める。既存 .agents/tools/ を優先し検査を重複作成しない。
- 本文: python .agents/tools/check_text_terminology.py <対象>（引数なしはGit差分）。T1は修正、T2〜T8は文脈判断。辞書変更: python .agents/tools/check_terminology.py と python -m pytest .agents/tools。
- Markdown/YAML/リンク/数式の形式、TeXコンパイル、図/参照、seed/実行記録を確認。python .claude/tools/study_context.py check-notes <明示ファイル> は軽量補助で規約の完全検査ではない。
- SymPy/NumPy/SciPy/Rで特殊値・退化・反例・次元、解析解/数値結果の比較。数学的検証は別。失敗したら原因を修正して再実行。
- コマンド、対象、終了コード、成功/失敗/skip/未実施と理由を記録。未導入・未取得は未確認。長いログは保存し関連行を読む。
