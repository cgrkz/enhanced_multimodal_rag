"""Experiment for c04 ("What is ColPali's average Recall@1 on ViDoRe?") on the ORIGINAL index.

Only chunk 33 (C.1 OTHER METRICS: Table 6, the Recall@1 table) is rewritten and
re-embedded, exactly as the original did it (Jina v4 @ 737fa5c, default prompt).
The other 45 stored vectors are untouched. Reports chunk 33's rank out of 46 for
c04 (and for c01, an nDCG@5 question that should NOT pull this chunk up).

  uv run --project baseline python baseline/c04_probe.py
"""
import json
import os
import re
import sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import torch
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_original import ROOT, encode_queries, load_indexes, load_jina  # noqa: E402
from rag import evalutil  # noqa: E402

CID = 33


def variants(text: str) -> dict[str, str]:
    lines = text.splitlines()
    head = lines[0]
    cap = next(l for l in lines if l.startswith("Table 6:"))
    rows = [l for l in lines if l.strip().startswith("|")]
    rest = [l for l in lines[1:] if l != cap]
    squeeze = lambda s: re.sub(r"[ \t]{2,}", " ", s)
    return {
        "as stored (original)": text,
        "caption moved to the top": "\n".join([head, cap] + rest),
        "padding spaces collapsed": squeeze(text),
        "caption first + padding collapsed": squeeze("\n".join([head, cap] + rest)),
        "heading + caption only (no table)": f"{head}\n{cap}",
        "table rows only (no caption)": "\n".join([head] + rows),
    }


def main():
    qs = {q["id"]: q for q in evalutil.load_questions("colpali")}
    text_index, _, qmeta, _ = load_indexes()
    xb = text_index.xb.copy()
    model = load_jina()
    probe_q = ["c04", "c01"]
    xq = encode_queries(model, [qs[k]["question"] for k in probe_q])
    out = []
    for name, txt in variants(qmeta["texts"][CID]).items():
        with torch.no_grad():
            v = model.encode_text(texts=[txt], task="retrieval")[0].float().cpu().numpy()  # same call as the original
        xb[CID] = v
        d = ((xq[:, None, :] - xb[None, :, :]) ** 2).sum(-1)
        rank = (np.argsort(np.argsort(d, axis=1), axis=1) + 1)[:, CID]
        row = {"variant": name, "chars": len(txt), "rank_for_c04_recall@1": int(rank[0]),
               "rank_for_c01_ndcg@5": int(rank[1])}
        out.append(row)
        print(json.dumps(row), flush=True)
    (ROOT / "rag_v2/runs/baseline_c04_probe.jsonl").write_text("".join(json.dumps(r) + "\n" for r in out))


if __name__ == "__main__":
    main()
