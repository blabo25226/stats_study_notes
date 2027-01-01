---
name: study-retrieve
description: "既存教材・設計・依存定理を低コンテキストで検索する。"
---

# 既存資産の検索
- 既知のファイル名・MOC、日本語/英語/略語を rg --files / rg -n の対象範囲つきで確認。検索一覧は件数と少数の候補。
- ローカル補助: python .claude/tools/study_context.py search --query "伊藤の公式" --scope "13_確率解析" --limit 10
  readサブコマンドで必要行を正確に確認。新規ファイルは --include-untracked。
- QMDが承認済み導入済みなら .claude/references/optional-tools.md の範囲設定を使い、候補のdocid/パス/行を取得。古い/未登録インデックスや数式の検索漏れが疑われるならgit/rgと原ファイルを使用。
- 検索は候補発見であり、正確性や網羅性の証拠ではない。定義・定理・証明の連続性を読む。未ヒットから存在しないと結論しない。
