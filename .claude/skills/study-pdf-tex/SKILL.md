---
name: study-pdf-tex
description: "PDFのページ範囲確認・抽出・数式OCR、独自教材のTeX/PDF出力。"
---

# PDF/TeX
- 原本とページ範囲、物理/印刷ページを区別。対象ページのテキスト抽出、数式崩れは画像で照合。判読不能は明記。
- 公式解答/教科書は既存 .agents/skills/official-answer-to-tex または textbook-screenshot-to-tex に従い、91_docsローカル保存限定。
- 独自教材はTeXエンジン/日本語フォント/ビルド手順を既存環境で確認。コンパイル、未解決参照・図・数式・ページ溢れを検査、最終PDF確認。
- PDF全文を会話に出さない。原本は外部APIへ送らず、pdftotext/pypdf/PyMuPDF等で最小範囲。入手不可/未導入を報告。
