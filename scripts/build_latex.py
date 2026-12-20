"""Inline the generated table rows into the LaTeX manuscript and compile it.

  python scripts/build_latex.py
"""
import os, re, subprocess
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEX = os.path.join(ROOT, "manuscript", "latex")
src = open(os.path.join(TEX, "main_src.tex")).read()
out = re.sub(r"\\input\{(tables/[^}]+)\}", lambda m: open(os.path.join(TEX, m.group(1))).read().rstrip("\n"), src)
open(os.path.join(TEX, "main.tex"), "w").write(out)
subprocess.run(["latexmk", "-pdf", "-interaction=nonstopmode", "main.tex"], cwd=TEX, check=False,
               stdout=subprocess.DEVNULL)
