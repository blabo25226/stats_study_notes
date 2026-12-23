import tempfile
import unittest
from pathlib import Path
import subprocess
import sys
import importlib.util
p=Path(__file__).with_name("study_context.py")
spec=importlib.util.spec_from_file_location("study_context",p)
m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)

class SearchTest(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.r=Path(self.tmp.name)
        subprocess.run(["git","init","-q",str(self.r)],check=True)
        (self.r/".agents").mkdir()
        (self.r/"13_確率解析").mkdir()
        (self.r/"91_docs").mkdir()
        (self.r/"AGENTS.md").write_text("root\n",encoding="utf-8")
        (self.r/".gitignore").write_text("91_docs/\n",encoding="utf-8")
        (self.r/"13_確率解析/例.md").write_text("# 伊藤の公式\n定理の成立条件\n$$\nx=1\n$$\n",encoding="utf-8")
        (self.r/"91_docs/原本.md").write_text("伊藤の公式 未公開\n",encoding="utf-8")
        subprocess.run(["git","-C",str(self.r),"add","."],check=True)
    def tearDown(self):
        self.tmp.cleanup()
    def test_search_japanese_and_limit(self):
        x=m.search(self.r,["伊藤"],["13_確率解析"],1,False)
        self.assertEqual(x["matched_lines"],1)
        self.assertEqual(x["results"][0]["path"],"13_確率解析/例.md")
    def test_ignored_and_parent_rejected(self):
        for name in ["91_docs/原本.md","../secret.md"]:
            with self.assertRaises(ValueError): m.allowed(self.r,name)
        x=m.search(self.r,["伊藤"],["."],10,True)
        self.assertEqual(x["matched_lines"],1)
    def test_untracked_opt_in(self):
        (self.r/"13_確率解析/新.md").write_text("伊藤\n",encoding="utf-8")
        self.assertEqual(m.search(self.r,["伊藤"],["13_確率解析"],10,False)["matched_lines"],1)
        self.assertEqual(m.search(self.r,["伊藤"],["13_確率解析"],10,True)["matched_lines"],2)
    def test_note_check(self):
        self.assertEqual(m.lint_notes(self.r,["13_確率解析/例.md"]),[])
        (self.r/"13_確率解析/例.md").write_text("# x\n$$\nx=1\n",encoding="utf-8")
        self.assertEqual(len(m.lint_notes(self.r,["13_確率解析/例.md"])),1)
    def test_symlink(self):
        try: (self.r/"13_確率解析/link.md").symlink_to(self.r/"AGENTS.md")
        except OSError: self.skipTest("symlink unavailable")
        with self.assertRaises(ValueError): m.allowed(self.r,"13_確率解析/link.md")
if __name__=="__main__":
    unittest.main()
