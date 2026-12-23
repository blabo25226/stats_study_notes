#!/usr/bin/env python3
"""Local, read-only search and bounded extraction for this Git study vault.
No external calls, no dependencies, no content edits."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import re
import subprocess
import sys

EXTS = {".md", ".tex", ".bib", ".yml", ".yaml", ".base"}
EXCLUDED = {"90_data", "91_docs", "92_src", "93_scratch", "94_presentation",
            ".git", ".obsidian", ".claude", "daily_report.md", "他者分析",
            "統計検定1級出題表"}
MAX_BYTES = 8 * 1024 * 1024
def git(root: Path, *args: str) -> bytes:
    return subprocess.check_output(["git", "-C", str(root), *args], stderr=subprocess.PIPE)
def repo_root() -> Path:
    root = Path(git(Path.cwd(), "rev-parse", "--show-toplevel").decode("utf-8").strip())
    if not (root / "AGENTS.md").is_file() or not (root / ".agents").is_dir():
        raise ValueError("AGENTS.md/.agents がある対象VaultのGitルートで実行してください")
    return root
def allowed(root: Path, name: str) -> Path:
    p = Path(name)
    if p.is_absolute() or ".." in p.parts or not p.parts:
        raise ValueError("相対パスを指定してください")
    if any(part in EXCLUDED for part in p.parts) or p.suffix.lower() not in EXTS:
        raise ValueError(f"公開対象のテキストではありません: {name}")
    raw = root / p
    if raw.is_symlink() or any((root.joinpath(*p.parts[:i])).is_symlink() for i in range(1,len(p.parts))):
        raise ValueError(f"symlinkを読みません: {name}")
    target = raw.resolve()
    if not target.is_relative_to(root.resolve()) or not target.is_file():
        raise ValueError(f"対象が存在しません: {name}")
    if target.stat().st_size > MAX_BYTES:
        raise ValueError(f"大きなファイルは別途対象範囲を指定して読んでください: {name}")
    if subprocess.run(["git","-C",str(root),"check-ignore","--no-index","--",name],
                      capture_output=True).returncode == 0:
        raise ValueError(f"Git除外ファイルは読みません: {name}")
    return target
def lines(path: Path) -> list[str]:
    return path.read_text(encoding="utf-8-sig").splitlines()
def candidate_names(root: Path, include_untracked: bool=False) -> list[str]:
    args = ["ls-files","-z","--cached"]
    if include_untracked: args += ["--others","--exclude-standard"]
    return sorted({s.decode("utf-8") for s in git(root,*args).split(b"\0") if s})
def within(name: str, scope: str) -> bool:
    s=scope.strip().replace("\\","/").strip("/")
    return not s or s=="." or name==s or name.startswith(s+"/")
def search(root: Path, query: list[str], scopes: list[str], limit: int, include_untracked: bool):
    if not query or not all(q.strip() for q in query):
        raise ValueError("空でない検索文字列が必要です")
    if not scopes:
        raise ValueError("--scope を1つ以上指定してください（全体は --scope . ）")
    result=[]; matches=0; scanned=0; skipped=0
    needles=[q.casefold() for q in query]
    for name in candidate_names(root,include_untracked):
        if not any(within(name,s) for s in scopes) or Path(name).suffix.lower() not in EXTS:
            continue
        # Default: study files only; .agents allowed only if explicitly scoped.
        if name.startswith(".agents/") and not any(s.startswith(".agents") for s in scopes):
            continue
        try:
            ls=lines(allowed(root,name))
        except (OSError,UnicodeError,ValueError):
            skipped += 1; continue
        scanned += 1
        heading=""
        for i,line in enumerate(ls,1):
            if line.startswith("#"): heading=line[:140]
            folded=line.casefold()
            hit=[q for q in needles if q in folded]
            if hit:
                matches+=1
                ix=folded.find(hit[0]); start=max(0,ix-75); end=min(len(line),ix+len(hit[0])+100)
                preview=("…" if start else "")+line[start:end]+("…" if end<len(line) else "")
                score=len(hit)*10+5*int(line.startswith("#"))+3*int(any(q in name.casefold() for q in hit))
                item={"path":name,"line":i,"heading":heading,"preview":preview,"score":score}
                result.append(item)
                # keep memory bounded; no unbounded result list
                if len(result)>limit*3:
                    result=sorted(result,key=lambda x:(-x["score"],x["path"],x["line"]))[:limit]
    return {"scanned":scanned,"skipped":skipped,"matched_lines":matches,
            "results":sorted(result,key=lambda x:(-x["score"],x["path"],x["line"]))[:limit],
            "note":"候補行のみ。原文の前後・依存定理を必ず確認。未ヒットは不存在の証拠ではない。"}
def lint_notes(root: Path, names: list[str]) -> list[str]:
    findings=[]
    for name in names:
        p=allowed(root,name)
        if p.suffix.lower() not in {".md",".tex"}:
            raise ValueError("check-notes は .md/.tex のみ")
        if p.suffix.lower()==".tex":
            findings.append(f"{name}: TeXはこの補助検査の対象外。既存ビルドを利用"); continue
        ls=lines(p)
        if ls and ls[0].strip()=="---" and not any(x.strip()=="---" for x in ls[1:]):
            findings.append(f"{name}:1: frontmatter終了区切り未確認")
        # Heuristic only, skip simple fenced blocks; display math uses standalone $$.
        fence=None; math_open=None
        for i,line in enumerate(ls,1):
            m=re.match(r"^\s*([\x60~]{3,})(.*)$",line)
            if m and len(set(m[1]))==1:
                marker=m[1]
                if fence is None:
                    fence=(marker[0],len(marker),i); continue
                if marker[0]==fence[0] and len(marker)>=fence[1] and not m[2].strip():
                    fence=None; continue
            if fence is not None: continue
            if line.strip()=="$$":
                math_open=i if math_open is None else None
        if fence: findings.append(f"{name}:{fence[2]}: コードフェンス未閉鎖の可能性")
        if math_open: findings.append(f"{name}:{math_open}: 独立行ディスプレイ数式未閉鎖の可能性")
    return findings
def main() -> int:
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="command",required=True)
    p=sub.add_parser("search"); p.add_argument("--query",action="append",required=True)
    p.add_argument("--scope",action="append",required=True); p.add_argument("--limit",type=int,default=10)
    p.add_argument("--include-untracked",action="store_true")
    p=sub.add_parser("read"); p.add_argument("path"); p.add_argument("--start",type=int,required=True); p.add_argument("--end",type=int,required=True)
    p=sub.add_parser("check-notes"); p.add_argument("paths",nargs="+")
    a=parser.parse_args()
    try:
        root=repo_root()
        if a.command=="search":
            if not 1<=a.limit<=50: raise ValueError("--limit は1〜50")
            print(json.dumps(search(root,a.query,a.scope,a.limit,a.include_untracked),ensure_ascii=False,indent=2))
        elif a.command=="read":
            if not (1<=a.start<=a.end and a.end-a.start<200):
                raise ValueError("一回のreadは1-basedで最大200行")
            ls=lines(allowed(root,a.path))
            if a.start>len(ls): raise ValueError(f"開始行は全{len(ls)}行の範囲外")
            for i,line in enumerate(ls[a.start-1:a.end],a.start):
                print(f"{i}: {line}")
        else:
            warnings=lint_notes(root,a.paths)
            print(f"対象: {len(a.paths)}、要確認: {len(warnings)}（ヒューリスティック。数学/諸規約の保証なし）")
            for w in warnings: print(w)
            return 1 if warnings else 0
        return 0
    except (OSError,UnicodeError,ValueError,subprocess.CalledProcessError) as e:
        print(f"error: {e}",file=sys.stderr); return 2
if __name__=="__main__":
    sys.exit(main())
