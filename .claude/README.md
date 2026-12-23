# stats_study_notes 用 Claude Code 拡張

作成日: 2026-12-24 (JST)
対象: blabo25226/stats_study_notes の feat/comprehensive-study-expansion。
既存指示・辞書の確認時commitは references/source-lock.json に記録。

## インストール
1. ZIPをリポジトリのルート（AGENTS.md と .agents/ がある場所）で展開する。ZIPには .claude/ だけが含まれる。隠しフォルダ表示を有効にする。
2. .claude/ が既に存在する場合は、先に内容とdiffを確認し、特に settings.json はユーザー設定を尊重して手動でマージする。上書きしない。
3. リポジトリルートでClaude Codeを新規起動。 /memory または /context all で .claude/CLAUDE.md と AGENTS.md の読込を確認。対応クライアントのバージョンによって表示・コマンドが異なる。必要な場合はAGENTS.mdを明示的に読むよう指示。
4. /study-resume で作業ブランチの進捗を確認。長期案件の新規計画なら /study-plan。途中で /study-checkpoint を使い引継ぎを記録。
5. 任意で python .claude/tools/validate_pack.py（PyYAMLが必要）と python -m unittest discover -s .claude/tools -p "test_*.py" を実行。新規の依存を自動導入しない。

## 設計方針
- 正本は既存AGENTS.md、.agents/rules、.agents/skills、.agents/terminology、.agents/tools。複製・移動・書換えなし。
- 常時ルールは短くする。CLAUDE.mdからAGENTS.mdのみを明示importする。分野別Ruleはpathsで限定し、Skill詳細は必要時に読む。ユーザー答案と原本、既存Git除外を保持。
- 新規Skillsは公開リポジトリの手順・品質チェックを参考にした短い自作ワークフロー。**公開Skill一式を転載/インストールするパックではない**。外部ツールを自動で呼ばず、参照時点のcommit/blobをsource-lock.jsonに記録。
- 既存10種のSkillは study- プレフィックスの手動入口として提供。内容は常に .agents から読む。元の作業に該当する自然言語依頼にもAGENTSの規則を適用。
- 重い一括処理・環境変更・計画/引継ぎ/形式化/AutoSDA全件棚卸しは手動呼出専用。分野のガイドは必要時に自動発動可能。
- サブエージェントは棚卸し用Sonnetと独立数学レビュー用inherit（親モデル）の2体の定義のみ。読み取り専用ツール。自動並列化やモデル固定なし。メインAgentが必要な計算や修正を担当。
- settings.json は破壊的なGitの典型的コマンドを拒否する補助。権限の追加・hook・MCP・ネットワーク・自動インストールは設定しない。コマンド拒否は包括的なセキュリティ境界ではない。

## 日常の使い方
| タスク | Skillまたは入口 |
|---|---|
| Fable後の継続 | /study-resume |
| 章単位の計画 | /study-plan |
| 学習教材の執筆 | study-textbook、study-math-proof、対応分野Skill |
| SDE・FP・SPDE | study-stochastic-analysis |
| 数理統計・生存解析 | study-statistics、study-survival |
| 物理・数理生物 | study-physics-mathbio |
| 機械学習・LLM・DM | study-ml-decision |
| AutoSDA採用手法全件 | /study-autosda-coverage |
| 院試 | study-exam-prep |
| 文献・図・再現実験 | study-literature、study-figures-and-simulation |
| PDF・TeX | study-pdf-tex |
| 形式検証が必要な命題 | /study-lean-proof |
| 章の検証・レビュー | study-validate、study-independent-review |
| 既存ノートの絞込み | study-retrieve |
| 使用量比較 | /study-benchmark |
| 既存ルール・Skill改訂 | /study-skill-maintenance |

/study-xxx はClaude CodeのSkill呼び出し。通常の依頼文でも自動発動可能なSkillは利用できる。手動専用Skillはユーザーが明示して起動するか、必要な既存 .agents 手順を依頼範囲で直接読む。

## 推奨運用
教材の難解な数学的証明はFable/Opus等の高いEffortを維持。通常執筆はOpus Highを基準に、実測と品質で判断。Ultracodeは互いに独立した作業・独立レビューで有効な場合のみ、最初はOFF。単純な棚卸しはSonnet。利用量やモデルへの自動変更は行わない。
同じ章の作業は連続してキャッシュを活用し、別分野に移る前に引継ぎ。/usage と /context を確認。Max消費とAPIトークン/推定費用は異なる。節約率の保証はない。

## ローカル検索ツール（任意・追加依存不要）
Gitルートで:
    python .claude/tools/study_context.py search --query "伊藤" --scope "13_確率解析" --limit 10
    python .claude/tools/study_context.py read "AGENTS.md" --start 1 --end 60
複数 --query と --scope を指定できる。--include-untracked はGit除外でない新規ファイルを含める。searchは部分文字列候補を最大50件・readは最大200行。Git除外ファイル、symlink、バイナリ、大きなファイルは読まない。日本語の完全な形態素検索は行わない。必ず原文と前後を確認。
check-notes は軽量な未閉鎖フェンス/数式/冒頭frontmatterの候補検出用で、正式なfrontmatter・リンク・数学チェックの代替ではない。既存 .agents/tools/check_terminology.py、check_text_terminology.py 等を使う。

## 外部の選択肢
references/optional-tools.md と references/upstream-notes.md を参照。QMD、Context Mode、Lean等は未導入。導入する場合はユーザーが明示許可し、ローカル環境/ライセンス/権限/版を再確認すること。公開資料以外を外部サービスに送らない。
