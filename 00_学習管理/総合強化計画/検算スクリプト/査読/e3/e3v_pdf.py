# -*- coding: utf-8 -*-
import sys, re, glob
try:
    import pypdf
except ImportError:
    import PyPDF2 as pypdf
for f in sys.argv[1:]:
    r = pypdf.PdfReader(f)
    print("####", f[-30:], len(r.pages))
    hits = 0
    for i, p in enumerate(r.pages):
        t = p.extract_text() or ""
        for m in re.finditer(r"(?i)weak coercivity|weakly coercive|overall|order barrier", t):
            print("--- p", i+1, ":", t[max(0, m.start()-900):m.end()+500].replace("\n", " "))
            hits += 1
            break
        if hits >= 4:
            break
