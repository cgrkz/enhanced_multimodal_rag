"""Re-score `answer_values_in_context` in saved traces with evalutil.evidence_present
(gold values + anchor phrase for questions whose values are too short to be distinctive).

The context is rebuilt from what each trace stored: v2 traces keep the exact evidence
string; original-system traces keep the retrieved chunk texts, joined exactly as
baseline/run_original.py joins them. Nothing is re-retrieved. Prints every flip.

  uv run python eval/rescore.py runs/*_retrieval.jsonl runs/*_answers.jsonl runs/baseline_*.jsonl
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rag import evalutil  # noqa: E402


def context_of(t: dict) -> str | None:
    if "evidence" in t:
        return t["evidence"]
    if "retrieved_texts" in t:
        ctx = "Retrieved context:\n\n"
        for n, x in enumerate(t["retrieved_texts"], 1):
            ctx += f"Text {n}:\n{x['text']}\n\n"
        return ctx
    return None


def main():
    qsets = {name: {q["id"]: q for q in evalutil.load_questions(name)} for name in ("colpali", "faa")}
    for path in map(Path, sys.argv[1:]):
        lines = path.read_text().splitlines()
        rows = [json.loads(l) for l in lines if l.strip()]
        if not rows or "metrics" not in rows[0]:
            continue
        qs = qsets["faa" if rows[0]["id"].startswith("f") else "colpali"]
        flips = []
        for t in rows:
            q = qs[t["id"]]
            ctx = context_of(t)
            if ctx is None or not q.get("must_contain"):
                continue
            new = evalutil.evidence_present(q, ctx)
            old = t["metrics"].get("answer_values_in_context")
            if new != old:
                flips.append(f"{t['id']} {old}->{new}")
                t["metrics"]["answer_values_in_context"] = new
        if flips:
            path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        print(f"{path.name}: {', '.join(flips) if flips else 'no change'}")


if __name__ == "__main__":
    main()
