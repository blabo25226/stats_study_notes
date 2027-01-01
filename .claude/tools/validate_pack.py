#!/usr/bin/env python3
"""Check packaging consistency, not correctness of Claude's future behavior."""
from pathlib import Path
import json
import re
import sys
try:
    import yaml
except ImportError:
    sys.exit("PyYAML required for validation (optional install only with user approval)")
root=Path(__file__).resolve().parents[1]
errors=[]
def fm(p):
    try:
        t=p.read_text(encoding="utf-8")
        assert t.startswith("---\n"), "missing frontmatter"
        _,head,body=t.split("---\n",2)
        v=yaml.safe_load(head)
        assert isinstance(v,dict) and body.strip(), "missing data/body"
        return v
    except Exception as e:
        errors.append(f"{p.relative_to(root)}: {e}"); return {}
names=set()
for p in sorted((root/"skills").glob("*/SKILL.md")):
    v=fm(p); n=v.get("name","")
    if n!=p.parent.name or not re.fullmatch("[a-z0-9-]{1,64}",n) or n in names:
        errors.append(f"{p}: invalid/duplicate name")
    names.add(n)
    if not isinstance(v.get("description"),str) or not v["description"].strip():
        errors.append(f"{p}: missing description")
    if "disable-model-invocation" in v and v["disable-model-invocation"] is not True:
        errors.append(f"{p}: invalid disable-model-invocation")
for p in sorted((root/"rules").glob("*.md")):
    if p.read_text(encoding="utf-8").startswith("---\n"):
        v=fm(p)
        if not isinstance(v.get("paths"),list) or not all(isinstance(x,str) for x in v["paths"]):
            errors.append(f"{p}: invalid paths")
for p in sorted((root/"agents").glob("*.md")):
    v=fm(p)
    if v.get("name")!=p.stem or v.get("model") not in {"sonnet","inherit","opus","fable","haiku"}:
        errors.append(f"{p}: invalid agent name/model")
for p in sorted((root/"templates").glob("*.yml")):
    try: yaml.safe_load(p.read_text(encoding="utf-8"))
    except yaml.YAMLError as e: errors.append(f"{p}: {e}")
try:
    lock=json.loads((root/"references/source-lock.json").read_text(encoding="utf-8"))
    for row in lock["upstreams"]:
        assert re.fullmatch("[0-9a-f]{40}",row["commit"]) and re.fullmatch("[0-9a-f]{40}",row["blob"])
    for row in lock["repo"]["files"]:
        assert re.fullmatch("[0-9a-f]{40}",row["blob"])
    settings=json.loads((root/"settings.json").read_text(encoding="utf-8"))
    assert not settings.get("hooks") and not settings.get("permissions",{}).get("allow")
    assert (root/"CLAUDE.md").is_file()
except Exception as e: errors.append(f"settings/source-lock: {e}")
print(f"Skills={len(names)}, rules={len(list((root/'rules').glob('*.md')))}, agents={len(list((root/'agents').glob('*.md')))}, errors={len(errors)}")
for e in errors: print(e)
sys.exit(1 if errors else 0)
