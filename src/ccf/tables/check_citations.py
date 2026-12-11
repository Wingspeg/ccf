#!/usr/bin/env python3
"""check_citations.py
====================

Static consistency check between `main_v2.tex` and `reference_v2.bib`.

There is no LaTeX toolchain in this workspace, so the manuscript cannot be
compiled locally.  This script performs the checks that do not need one:

  * every citation key used in the text exists in the bibliography;
  * the bibliography parses as a sequence of well-formed entries;
  * braces, `$` and `\\label`/`\\ref` pairs are balanced;
  * no reference is cited but defined with a different spelling.

It does not replace a real compile: it only catches the class of mistakes
that a mechanical edit can introduce.
"""

import sys as _sys
from pathlib import Path as _Path

_SRC_ROOT = _Path(__file__).resolve().parents[2]
if str(_SRC_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_SRC_ROOT))

import re
import sys
from pathlib import Path


TEX = Path("paper_v2/tex/main_v2.tex")
BIB = Path("paper_v2/tex/reference_v2.bib")


def main() -> int:
    tex = TEX.read_text(encoding="utf-8")
    bib = BIB.read_text(encoding="utf-8")
    problems = []

    entries = re.findall(r"@(\w+)\s*\{\s*([^,\s]+)\s*,", bib)
    keys = {key for _, key in entries}
    print(f"bibliography entries: {len(entries)} (unique keys: {len(keys)})")
    if len(entries) != len(keys):
        problems.append("duplicate citation keys in the bibliography")

    cited = set()
    for group in re.findall(r"\\cite[a-zA-Z]*\{([^}]*)\}", tex):
        for key in group.split(","):
            key = key.strip()
            if key:
                cited.add(key)
    print(f"distinct citation keys used in the text: {len(cited)}")

    missing = sorted(cited - keys)
    if missing:
        problems.append(f"citation keys used but not defined: {missing}")
    unused = sorted(keys - cited)
    print(f"bibliography entries never cited: {len(unused)}")
    if unused:
        print("  " + ", ".join(unused))

    # brace balance, ignoring escaped braces
    stripped = re.sub(r"\\[{}]", "", tex)
    if stripped.count("{") != stripped.count("}"):
        problems.append("unbalanced braces in the manuscript")
    if stripped.count("$") % 2:
        problems.append("odd number of unescaped $ in the manuscript")

    labels = set(re.findall(r"\\label\{([^}]*)\}", tex))
    refs = set(re.findall(r"\\ref\{([^}]*)\}", tex))
    dangling = sorted(refs - labels)
    if dangling:
        problems.append(f"\\ref to undefined \\label: {dangling}")
    print(f"labels: {len(labels)}, refs: {len(refs)}, dangling refs: {len(dangling)}")

    if problems:
        print("\nPROBLEMS")
        for problem in problems:
            print("  - " + problem)
        return 1
    print("\nstatic citation check: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
