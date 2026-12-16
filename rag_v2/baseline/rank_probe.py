"""Where does the answer-bearing chunk rank in the ORIGINAL text index?

For every gold question: rank (out of 46) of the best original chunk that contains
all gold answer strings, under (a) the stored Oct 2025 vectors (documents embedded
with Jina's default 'query' prompt) and (b) the same chunks re-embedded with the
'passage' prompt (cache from run_original.py --passage-docs). Also logs the chunk's
length, to test whether long chunks are what buries the answer.

  uv run --project baseline python baseline/rank_probe.py
"""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import torch  # noqa: F401  (import before faiss on macOS)
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_original import ROOT, encode_queries, load_indexes, load_jina  # noqa: E402
from rag import evalutil  # noqa: E402


def ranks(xq, xb):
    d = ((xq[:, None, :] - xb[None, :, :]) ** 2).sum(-1)
    return np.argsort(np.argsort(d, axis=1), axis=1) + 1   # rank of every chunk, per query


def main():
    qs = [q for q in evalutil.load_questions("colpali") if q["must_contain"]]
    text_index, _, qmeta, _ = load_indexes()
    texts = qmeta["texts"]
    stored = text_index.xb
    passage = np.load(ROOT / "rag_v2/runs/cache/orig_text_passage.npy")
    model = load_jina()
    xq = encode_queries(model, [q["question"] for q in qs])
    r_q, r_p = ranks(xq, stored), ranks(xq, passage)
    out = []
    for i, q in enumerate(qs):
        holders = [j for j, t in enumerate(texts) if evalutil.evidence_present(q, t)]
        row = {"id": q["id"], "answer_chunks": holders,
               "chars": [len(texts[j]) for j in holders],
               "rank_query_prompt": min((int(r_q[i, j]) for j in holders), default=None),
               "rank_passage_prompt": min((int(r_p[i, j]) for j in holders), default=None)}
        out.append(row)
        print(json.dumps(row), flush=True)
    path = ROOT / "rag_v2/runs/baseline_rank_probe.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in out))
    for key in ("rank_query_prompt", "rank_passage_prompt"):
        rs = [r[key] for r in out if r[key]]
        print(key, "found:", len(rs), "MRR:", round(sum(1 / x for x in rs) / len(out), 3),
              "top-5:", sum(x <= 5 for x in rs))


if __name__ == "__main__":
    main()
