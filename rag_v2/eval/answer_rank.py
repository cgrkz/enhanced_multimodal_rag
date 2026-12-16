"""Rank of the first answer-bearing chunk (contains all gold values) in each
run's final ordering; reports MRR and hit@1/@3 (v2 runs only)."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rag import evalutil, ingest

print("| run | MRR | hit@1 | hit@3 | hit@6 |\n|---|---|---|---|---|")
for p in sys.argv[1:]:
    corpus = Path(p).stem.split("_")[0]
    cfile = "chunks_v0.jsonl" if "chunks0" in Path(p).stem else "chunks.jsonl"   # runs on the first chunker
    chunks = {c.id: c for c in ingest.load_chunks(evalutil.ROOT / f"rag_v2/index/{corpus}/{cfile}")}
    qs = {q["id"]: q for q in evalutil.load_questions(corpus)}
    rr, h1, h3, h6, n = 0.0, 0, 0, 0, 0
    for line in Path(p).read_text().splitlines():
        t = json.loads(line); q = qs[t["id"]]
        if not q["must_contain"]:
            continue
        order = [x["id"] for x in t.get("reranked") or t.get("fused")]
        rank = next((i + 1 for i, cid in enumerate(order)
                     if evalutil.evidence_present(q, chunks[cid].text)), None)
        n += 1
        if rank:
            rr += 1 / rank; h1 += rank <= 1; h3 += rank <= 3; h6 += rank <= 6
    print(f"| {Path(p).stem} | {rr/n:.3f} | {h1}/{n} | {h3}/{n} | {h6}/{n} |")
