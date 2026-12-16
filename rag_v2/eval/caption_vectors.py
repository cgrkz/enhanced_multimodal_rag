"""Experiment: give every captioned table a second dense vector (header + caption
only) and score the table by the better of its two vectors.

Motivation: on the original index, the Recall@1 table chunk ranked 23rd as
stored but 1st when only its heading + caption were embedded
(baseline/c04_probe.py). The v2 dense channel shows the same weakness
(Table 6 ranked 7th for c04). Dense-only answer-chunk ranks, both corpora.

  uv run python eval/caption_vectors.py
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rag import evalutil, ingest  # noqa: E402
from rag.dense import DenseIndex  # noqa: E402


def answer_rank(order, chunks, q):
    return next((n + 1 for n, i in enumerate(order)
                 if evalutil.evidence_present(q, chunks[i].text)), None)


def main():
    di = None
    out = {}
    for corpus in ("colpali", "faa"):
        d = evalutil.ROOT / "rag_v2/index" / corpus
        chunks = ingest.load_chunks(d / "chunks.jsonl")
        full = np.load(d / "dense.npy")
        if di is None:
            di = DenseIndex(json.loads((d / "dense_meta.json").read_text())["model"])
        cap_ids = [i for i, c in enumerate(chunks) if c.kind == "table" and c.caption]
        cap_texts = [c.index_text.split("\n", 1)[0] + "\n" + c.caption for c in (chunks[i] for i in cap_ids)]
        cap = di.build(cap_texts)
        qs = [q for q in evalutil.load_questions(corpus) if q["must_contain"]]
        rows = []
        for q in qs:
            qv = np.asarray(di.model.encode_query([q["question"]], normalize_embeddings=True), dtype=np.float32)[0]
            s_full = full @ qv
            s_both = s_full.copy()
            s_both[cap_ids] = np.maximum(s_full[cap_ids], cap @ qv)
            rows.append((q["id"], answer_rank(list(np.argsort(-s_full)), chunks, q),
                         answer_rank(list(np.argsort(-s_both)), chunks, q)))
        n = len(rows)
        mrr = lambda k: sum(1 / r[k] for r in rows if r[k]) / n
        hit = lambda k, t: sum(1 for r in rows if r[k] and r[k] <= t)
        out[corpus] = {"tables_with_caption": len(cap_ids), "questions": n,
                       "MRR_dense": round(mrr(1), 3), "MRR_dense+caption": round(mrr(2), 3),
                       "hit@1_dense": hit(1, 1), "hit@1_dense+caption": hit(2, 1),
                       "changed": [r for r in rows if r[1] != r[2]]}
        print(corpus, json.dumps(out[corpus]))
    (evalutil.ROOT / "rag_v2/runs/caption_vectors.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
