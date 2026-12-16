"""Render one trace as Markdown (question / retrieved evidence / answer).

  uv run python eval/render_trace.py runs/baseline_noenh.jsonl c02
"""
from __future__ import annotations

import json
import sys
import textwrap
from pathlib import Path


def excerpt(text: str, n: int = 600) -> str:
    t = text.strip()
    return t if len(t) <= n else t[:n].rstrip() + " …"


def render(tr: dict, max_items: int = 6) -> str:
    out = [f"### {tr['id']} — {tr['system']}", "", f"**Question:** {tr['question']}", ""]
    if tr.get("enhanced_queries"):
        out.append("**Rewritten sub-queries:** " + " · ".join(f"`{q}`" for q in tr["enhanced_queries"]))
        out.append("")
    out.append("**Retrieved evidence:**")
    out.append("")
    if "retrieved_texts" in tr:  # original pipeline
        for t in tr["retrieved_texts"][:max_items]:
            out.append(f"- chunk {t['chunk_id']} `{t['heading'][:60]}` · pages {t['pages']} · L2 {t['l2']:.3f}")
        for im in tr.get("retrieved_images", [])[:max_items]:
            out.append(f"- image `{Path(im['path'].replace(chr(92), '/')).name}` · page {im['page']} · L2 {im['l2']:.3f}")
    else:  # v2
        for cid in tr.get("context_chunk_ids", []):
            item = next((x for x in tr.get("reranked", tr.get("fused", [])) if x["id"] == cid), {"id": cid})
            out.append(f"- `{cid}` ({item.get('kind', '')}) · pages {item.get('pages')} · {item.get('section', '')[:50]}"
                       + (f" · rerank {item['score']}" if 'score' in item else ""))
        for p in tr.get("expanded_pages", []):
            out.append(f"- full text of page {p} (top visual page not covered by chunks)")
    out.append("")
    if "answer" in tr:
        out.append("**Answer:**")
        out.append("")
        out.append(textwrap.indent(tr["answer"].strip(), "> "))
        out.append("")
    out.append(f"**Gold:** {tr.get('gold_answer')} (pages {tr.get('gold_pages')})")
    out.append(f"**Metrics:** `{json.dumps(tr['metrics'])}`")
    return "\n".join(out)


if __name__ == "__main__":
    path, qid = sys.argv[1], sys.argv[2]
    for line in Path(path).read_text().splitlines():
        tr = json.loads(line)
        if tr["id"] == qid:
            print(render(tr))
