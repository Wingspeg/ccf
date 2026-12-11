#!/usr/bin/env python3
"""check_latex_inputs.py
=======================

Validate the manuscript draft without a LaTeX toolchain.

There is no `pdflatex` in this workspace, so the new Section 6 draft cannot
be compiled here.  This script performs the structural checks that do not
need one:

  * every `\\input{...}` target exists;
  * braces and `$` are balanced in the draft and in every included file;
  * `\\label` names are unique across the draft and its inputs;
  * each included file is a complete `table` float (the draft must not wrap
    an included table in another `table` environment);
  * every `\\ref` in the draft resolves to a label that exists.

It is not a substitute for a compile.  It catches the mistakes that a
mechanical edit of a manuscript actually makes.
"""

import sys as _sys
from pathlib import Path as _Path

_SRC_ROOT = _Path(__file__).resolve().parents[2]
if str(_SRC_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_SRC_ROOT))

import re
import sys
from pathlib import Path


TEX_DIR = Path("paper_v2/tex")
DEFAULT_DRAFTS = (
    TEX_DIR / "sections" / "sec6_trace_v3.tex",
    TEX_DIR / "sections" / "sec3_5_aligned_draft.tex",
    TEX_DIR / "sections" / "frontmatter_conclusion_draft.tex",
)
MAIN = TEX_DIR / "main_v2.tex"


def balance(text):
    stripped = re.sub(r"\\[{}]", "", text)
    return stripped.count("{") - stripped.count("}"), stripped.count("$") % 2


def check_draft(draft_path, main_labels, problems):
    unresolved = []
    pending = []
    commented_claims = []
    draft = draft_path.read_text(encoding="utf-8")
    targets = re.findall(r"\\input\{([^}]*)\}", draft)
    print(f"\ndraft: {draft_path}")
    print(f"included files: {len(targets)}")
    bodies = {"draft": draft}
    for target in targets:
        path = TEX_DIR / target
        if not path.exists():
            problems.append(f"missing input target: {target}")
            continue
        body = path.read_text(encoding="utf-8")
        bodies[target] = body
        print(f"  {target}: {len(body.splitlines())} lines")

    for name, body in bodies.items():
        braces, dollars = balance(body)
        if braces:
            problems.append(f"unbalanced braces in {draft_path.name}/{name} ({braces:+d})")
        if dollars:
            problems.append(f"odd number of $ in {draft_path.name}/{name}")
        # A marker marks a claim that the finished evidence has to support.
        # While it is still commented out the claim is absent, but the marker
        # itself must not be forgotten.  The comment block that follows the
        # marker is the text that is waiting to be enabled.
        for match in re.finditer(r"%<<([^>]*)>>", body):
            marker = match.group(1).strip()
            pending.append((draft_path.name, marker))
            tail = body[match.end():].split("\n\n", 1)[0]
            claim = " ".join(line.strip().lstrip("%").strip()
                             for line in tail.splitlines()
                             if line.strip().startswith("%"))
            if claim:
                commented_claims.append((draft_path.name, claim))

    labels = []
    for body in bodies.values():
        labels += re.findall(r"\\label\{([^}]*)\}", body)
    duplicates = sorted({label for label in labels if labels.count(label) > 1})
    if duplicates:
        problems.append(f"duplicate labels in {draft_path.name}: {duplicates}")
    print(f"labels: {len(labels)}, duplicates: {duplicates or 'none'}")

    # An included table must already be a float; wrapping it again breaks.
    for target, body in bodies.items():
        if target == "draft":
            continue
        if "\\begin{table}" in body:
            inner = body.split("\\begin{table}", 1)[1]
            if "\\begin{table}" in inner:
                problems.append(f"{target} nests a table environment")
    if "\\centering" in draft and "\\input{tables/" in draft:
        # the draft must not open a table around an \input of a full float
        for block in re.findall(r"\\begin\{table\}.*?\\end\{table\}", draft, re.S):
            if "\\input{tables/" in block:
                problems.append(
                    f"{draft_path.name} wraps an included table in a table environment")

    draft_labels = set(labels)
    for ref in re.findall(r"\\ref\{([^}]*)\}", draft):
        if ref not in main_labels and ref not in draft_labels:
            unresolved.append((draft_path.name, ref))
    print(f"refs checked against {len(main_labels)} labels of the main file "
          f"and {len(draft_labels)} of the draft")
    if pending:
        print(f"  PENDING claims to resolve before splicing: "
              f"{[marker for _, marker in pending]}")
    return draft_labels, unresolved, pending, commented_claims


def main() -> int:
    args = sys.argv[1:]
    if args:
        drafts = [Path(a) for a in args]
    else:
        drafts = [d for d in DEFAULT_DRAFTS if d.exists()]
    problems = []
    unresolved = []
    main_text = MAIN.read_text(encoding="utf-8")
    main_labels = set(re.findall(r"\\label\{([^}]*)\}", main_text))

    all_draft_labels = set()
    per_draft = []
    for draft_path in drafts:
        if not draft_path.exists():
            problems.append(f"missing draft: {draft_path}")
            continue
        used, bad, pending, commented = check_draft(draft_path, main_labels, problems)
        all_draft_labels |= used
        per_draft.append((draft_path, used, bad, pending, commented))

    # A label defined in one draft may be referenced from another draft: the
    # drafts are spliced into one manuscript, so resolve against the union.
    for draft_path, used, bad, _, _ in per_draft:
        for name, ref in bad:
            if ref in all_draft_labels:
                print(f"  cross-draft ref {name} -> {ref}: resolved in another draft")
            else:
                problems.append(f"{name} references an unknown label: {ref}")

    # A draft may not reuse a label that the main file already defines; it is
    # a splice conflict that the author has to resolve when replacing a range.
    for draft_path, used, _, _, _ in per_draft:
        clash = sorted(used & main_labels)
        if clash:
            print(f"  NOTE {draft_path.name} redefines {len(clash)} main labels "
                  f"(expected for a section replacement): {clash}")

    # A PENDING marker is a claim that the finished evidence still has to
    # support.  While it is commented out the claim is absent from the text,
    # so the marker is a reminder, not an error; but it must never be left
    # silently.
    pending_total = 0
    for draft_path, _, _, pending, commented in per_draft:
        for name, marker in pending:
            pending_total += 1
            print(f"  PENDING [{draft_path.name}] {marker}")
        for name, marker in commented:
            print(f"  commented-out claim [{draft_path.name}] {marker[:88]}")
    if pending_total:
        print(f"  {pending_total} pending claim(s) to resolve before splicing")

    if problems:
        print("\nPROBLEMS")
        for problem in problems:
            print("  - " + problem)
        return 1
    print("\nlatex structure check: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
