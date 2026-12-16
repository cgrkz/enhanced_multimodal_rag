"""Side-by-side answers from several runs, with the gold answer and exact-value checks.

  uv run python eval/compare_answers.py colpali runs/baseline_enh.jsonl runs/baseline_noenh.jsonl runs/colpali_v2-full_answers.jsonl
Writes a Markdown table to stdout.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rag import evalutil  # noqa: E402


def answer_text(t: dict) -> str:
    a = t.get("answer")
    if isinstance(a, dict):
        return a.get("text") or ""
    return a or ""


def main():
    corpus, runs = sys.argv[1], sys.argv[2:]
    qs = {q["id"]: q for q in evalutil.load_questions(corpus)}
    data = {}
    for r in runs:
        for line in Path(r).read_text().splitlines():
            t = json.loads(line)
            data.setdefault(t["id"], {})[Path(r).stem] = t
    names = [Path(r).stem for r in runs]
    print("| id | question | gold | " + " | ".join(names) + " |")
    print("|---|---|---|" + "---|" * len(names))
    for qid, q in qs.items():
        cells = []
        for n in names:
            t = data.get(qid, {}).get(n)
            if not t:
                cells.append("–")
                continue
            a = " ".join(answer_text(t).split())
            ok = (evalutil.all_values_present(q["must_contain"], a) if q["must_contain"]
                  else ("not found" in a.lower()))
            cells.append(("✅ " if ok else "❌ ") + a.replace("|", "\\|")[:260])
        print(f"| {qid} | {q['question']} | {q['answer']} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
