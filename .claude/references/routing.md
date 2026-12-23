# 正本とClaude向けルーティング
この表は二重管理を防ぐための索引。実パス・ルールは .agents が正本。

| 作業 | 正本 | 補助 |
|---|---|---|
| 基本・安全・Git | .agents/rules/core.md, git.md, safe-editing.md, copyright.md | rules/01-repo-safety.md |
| 数学 | .agents/rules/math.md | study-math-proof, study-statistics |
| 用語 | .agents/rules/terminology.md, .agents/terminology/README.md, 分野YAML/notation.yaml | study-validate |
| パス | .agents/references/canonical-paths.md, repository-map.md; .agents/rules/files-and-paths.md, note-routing.md | rules/12-vault-format.md |
| 分類 | .agents/references/taxonomy.md, .agents/rules/frontmatter.md | study-create-concept-note |
| 問題・採点 | .agents/rules/problem-note.md, .agents/references/grading-rubric.md | study-answer-photo-to-markdown, study-exam-prep |
| Obsidian | .agents/rules/obsidian.md, markdown-obsidian.md, internal-links.md, properties.md, bases.md, daily-notes.md | 既存10Skill入口 |
| ローカル環境 | .agents/references/environment.md | 現在の実行環境優先 |

用語ファイルは probability.yaml, mathematics.yaml, statistics.yaml, medical-statistics.yaml, machine-learning.yaml, physics.yaml, mathematical-biology.yaml, abbreviations.yaml, notation.yaml。執筆分野を選び、該当項目を意味と根拠込みで確認する。辞書検査は既存 .agents/tools を使用。

## Issue #7
実ツリー優先。00管理、01教科書、02統計数理、03医薬生物、04理工、05院試、06数学、07計算機統計、08数理統計、09予約枠、10医療統計、11研究、12データ分析、13確率解析、14物理。06/07内のサブフォルダは新計画に従う。13の3サブフォルダは維持。旧15以上の案内は古い。
現行の設計書、README、引継ぎ、用語/品質基準を実際のツリーで探す。Issue #7は https://github.com/blabo25226/stats_study_notes/issues/7 。
レビューや学習資料の更新は最新のユーザー指示に従う。ここにあるパス参照はファイルの全件再読を要求しないが、AGENTS.mdの必須ルールは省略しない。
