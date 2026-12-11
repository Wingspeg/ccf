#!/usr/bin/env python3
"""merge_proposed_refs.py
========================

Merge the entries of a proposal file into the manuscript bibliography.

The behaviour route in the manuscript estimates the residual load of a node
from historical service times and the visible occupancy.  The bibliography of
the manuscript contains no work on cluster load or resource-efficiency
management, which is the closest prior art for that route; the four entries
in `docs/proposed_refs_behavior_route.bib` fill that gap.  They were
verified against Crossref and Semantic Scholar before the proposal was
written (see the notes in that file).

The merge is idempotent: an entry whose key is already present is skipped
and reported, so the script can be run repeatedly.

Usage
-----
    python3 merge_proposed_refs.py \
        --bib paper_v2/tex/reference_v2.bib \
        --proposal paper_v2/docs/proposed_refs_behavior_route.bib \
        --dry-run
"""

import sys as _sys
from pathlib import Path as _Path

_SRC_ROOT = _Path(__file__).resolve().parents[2]
if str(_SRC_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_SRC_ROOT))

import argparse
import re
from pathlib import Path


ENTRY_RE = re.compile(r"@(\w+)\s*\{\s*([^,]+),", re.M)


def keys(text):
    return {match.group(2).strip() for match in ENTRY_RE.finditer(text)}


def split_entries(text):
    """Split a .bib file into (head, [entry, ...])."""
    entries = []
    index = 0
    while True:
        match = ENTRY_RE.search(text, index)
        if not match:
            break
        start = match.start()
        depth = 0
        position = start
        while position < len(text):
            if text[position] == "{":
                depth += 1
            elif text[position] == "}":
                depth -= 1
                if depth == 0:
                    break
            position += 1
        entries.append(text[start:position+1])
        index = position + 1
    head = text[:ENTRY_RE.search(text).start()] if entries else text
    return head, entries


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bib", required=True)
    parser.add_argument("--proposal", required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    bib_path = Path(args.bib)
    proposal_path = Path(args.proposal)
    bib_text = bib_path.read_text(encoding="utf-8")
    proposal_text = proposal_path.read_text(encoding="utf-8")

    existing = keys(bib_text)
    _, entries = split_entries(proposal_text)
    new_entries = []
    skipped = []
    for entry in entries:
        key = ENTRY_RE.match(entry).group(2).strip()
        if key in existing:
            skipped.append(key)
            continue
        new_entries.append(entry)
        existing.add(key)

    print(f"bibliography: {bib_path} ({len(existing)} keys after merge)")
    print(f"proposal:     {proposal_path} ({len(entries)} entries)")
    for key in skipped:
        print(f"  skip (already present): {key}")
    for entry in new_entries:
        key = ENTRY_RE.match(entry).group(2).strip()
        print(f"  add: {key}")
    if not new_entries:
        print("nothing to do")
        return 0

    if args.dry_run:
        print("dry run: bibliography not modified")
        return 0

    head, current = split_entries(bib_text)
    merged = head.rstrip() + "\n\n" + "\n\n".join(current + new_entries) + "\n"
    bib_path.write_text(merged, encoding="utf-8")
    print(f"wrote {bib_path}: {len(current)} + {len(new_entries)} entries")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
