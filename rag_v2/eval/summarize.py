"""Summarise trace files (baseline or v2) into one comparison table.

  uv run python eval/summarize.py runs/baseline_retrieval.jsonl runs/v2_*.jsonl
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


def load(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def rate(vals):
    vals = [v for v in vals if v is not None]
    return f"{sum(vals)}/{len(vals)}" if vals else "-"


def main(paths: list[str]):
    rows = []
    for p in paths:
        tr = load(Path(p))
        m = [t["metrics"] for t in tr]
        rows.append({
            "run": Path(p).stem,
            "n": len(tr),
            "gold_page_hit": rate([x.get("gold_page_hit") for x in m]),
            "answer_values_in_context": rate([x.get("answer_values_in_context") for x in m]),
            "answer_has_values": rate([x.get("answer_has_values") for x in m]),
            "abstained_on_unanswerable": rate([x.get("abstained") for x in m if x.get("abstained") is not None]),
            "avg_context_chars": round(sum(x.get("context_chars", 0) for x in m) / max(1, len(m))),
        })
    cols = list(rows[0].keys())
    print("| " + " | ".join(cols) + " |")
    print("|" + "---|" * len(cols))
    for r in rows:
        print("| " + " | ".join(str(r[c]) for c in cols) + " |")
    # per-question matrix
    print()
    allq = {}
    for p in paths:
        for t in load(Path(p)):
            allq.setdefault(t["id"], {})[Path(p).stem] = t["metrics"]
    print("| id | " + " | ".join(Path(p).stem for p in paths) + " |")
    print("|---|" + "---|" * len(paths))
    for qid, d in sorted(allq.items()):
        cells = []
        for p in paths:
            x = d.get(Path(p).stem, {})
            s = ("P" if x.get("gold_page_hit") else "-") + ("V" if x.get("answer_values_in_context") else "-") + \
                ("A" if x.get("answer_has_values") else ("-" if x.get("answer_has_values") is not None else "."))
            cells.append(s)
        print(f"| {qid} | " + " | ".join(cells) + " |")
    print("\nP = gold page retrieved, V = exact answer values present in LLM context, A = answer contains the values")


if __name__ == "__main__":
    main(sys.argv[1:])
