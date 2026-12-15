"""Label prompts with the built-in rules judge. A free stand-in for the teacher, for smoke tests and as a baseline.

    python training/label_rules.py data/prompts.jsonl data/labeled-rules.jsonl
"""

from __future__ import annotations

import sys
from collections import Counter

from common import read_jsonl, to_request, write_jsonl
from autoshift_judge.heuristic import judge


def main():
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    rows = []
    for r in read_jsonl(sys.argv[1]):
        v = judge(to_request(r))
        r.update(effort=v["effort"], effort_probs=v.get("effort_probs"), label_source="rules")
        rows.append(r)
    write_jsonl(sys.argv[2], rows)
    print(f"labeled {len(rows)}: {dict(Counter(r['effort'] for r in rows))}")


if __name__ == "__main__":
    main()
