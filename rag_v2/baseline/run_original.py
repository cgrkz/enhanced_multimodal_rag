"""Re-run the ORIGINAL (Oct 2025) pipeline and record a full trace per question.

Faithful to the original repo (commit 7c4f373, files legacy/*.py):
  * jinaai/jina-embeddings-v4 pinned to revision 737fa5c (2 Sep 2025, the
    version live when the index was built on 2 Oct 2025), task="retrieval",
    default prompt_name (which the model code silently sets to "query").
  * the stored FAISS IndexFlatL2 text/image indexes from that commit
    (byte-identical to storage/legacy/ in HEAD), k=5 text + k=5 images
    per (sub-)query, dedup by text / path, no fusion or reranking.
  * the original query-enhancer system prompt and the original answer
    prompt ("Retrieved context: ... User query: ...").

Deliberate deviations, recorded in each trace:
  * The LLM is swapped: the original used gemini-2.5-flash (enhancer) and
    gemini-2.5-pro (answers); no Gemini access here, so both steps use the
    model in rag.llm (DeepSeek V4.1 Flash via OpenCode Go by default).
  * Images are only attached if the answer model accepts image input.

Usage:
  uv run python baseline/run_original.py --retrieval-only     # no LLM needed
  uv run python baseline/run_original.py                      # full run
  uv run python baseline/run_original.py --ids c01,c02 --no-enhance
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")  # torch + faiss each ship libomp on macOS
import torch  # noqa: F401  # must load before faiss on macOS (otherwise segfault on model load)
import faiss
import numpy as np


class FlatL2:
    """Exact re-implementation of faiss.IndexFlatL2.search over the stored vectors
    (avoids running faiss's OpenMP kernels next to torch's on macOS)."""

    def __init__(self, index):
        self.xb = index.reconstruct_n(0, index.ntotal).astype(np.float32)
        self.ntotal = index.ntotal

    def search(self, xq, k):
        d = ((xq[:, None, :] - self.xb[None, :, :]) ** 2).sum(-1)  # squared L2, as faiss reports
        idx = np.argsort(d, axis=1)[:, :k]
        return np.take_along_axis(d, idx, axis=1), idx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rag import evalutil  # noqa: E402

ROOT = evalutil.ROOT
# original code: ./original_repo in the working layout, or the repo root in the fork
REPO = ROOT / "original_repo" if (ROOT / "original_repo").is_dir() else ROOT
JINA_REV = "737fa5c46f0262ceba4a462ffa1c5bcf01da416f"
K = 5
ANSWER_MAX_TOKENS = 8192   # reasoning model: thinking tokens count against this

ENHANCER_SYSTEM_PROMPT = """You are a specialized assistant whose job is to take a raw user query and transform it into multiple enhanced queries optimized for retrieval.

Split the query into sub-queries if it contains multiple intents, conditions, or entities.
Expand and enhance the query by adding synonyms, related terms, and contextually relevant variations that a user might mean.
Preserve factual accuracy—do not hallucinate or add irrelevant entities.
Balance granularity—produce queries that range from highly precise (with key terms preserved) to broader, recall-oriented versions.
Maintain neutrality—do not answer the query, only rewrite/enhance it.
Return a JSON object with a queries array that lists the rewritten sub-queries."""


def load_jina():
    import torch
    from transformers import AutoModel

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = AutoModel.from_pretrained(
        "jinaai/jina-embeddings-v4", revision=JINA_REV, trust_remote_code=True,
        dtype=torch.float16 if device == "mps" else torch.float32,
    )
    model.to(device).eval()
    return model


def load_indexes():
    text_index = FlatL2(faiss.read_index(str(REPO / "storage/legacy/query_embeddings.index")))
    image_index = FlatL2(faiss.read_index(str(REPO / "storage/legacy/image_embeddings.index")))
    qmeta = evalutil.safe_pickle_load(REPO / "storage/legacy/query_metadata.pkl")
    imeta = evalutil.safe_pickle_load(REPO / "storage/legacy/image_metadata.pkl")
    return text_index, image_index, qmeta, imeta


def encode_queries(model, queries: list[str]) -> np.ndarray:
    import torch
    with torch.no_grad():
        embs = model.encode_text(texts=queries, task="retrieval")  # prompt_name defaults to "query"
    return np.array([e.float().cpu().numpy() for e in embs], dtype=np.float32)


def passage_doc_vectors(model, texts: list[str]) -> np.ndarray:
    """Original chunk texts re-embedded as passages (cached)."""
    import torch
    cache = ROOT / "rag_v2" / "runs" / "cache" / "orig_text_passage.npy"
    if cache.exists():
        return np.load(cache)
    vecs = []
    with torch.no_grad():
        for n, t in enumerate(texts):   # one at a time: some chunks are ~22k characters
            e = model.encode_text(texts=[t], task="retrieval", prompt_name="passage")[0]
            vecs.append(e.float().cpu().numpy())
            print(f"  passage-encoded chunk {n + 1}/{len(texts)}", flush=True)
    xb = np.stack(vecs).astype(np.float32)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache, xb)
    return xb


def enhance(query: str) -> tuple[list[str], dict]:
    from rag import llm
    out = llm.chat(
        [{"role": "system", "content": ENHANCER_SYSTEM_PROMPT},
         {"role": "user", "content": query}],
        json_mode=True, temperature=0.0, max_tokens=8192, tag="baseline-enhance",
    )
    try:
        qs = json.loads(out["text"]).get("queries", [])
        qs = [q if isinstance(q, str) else json.dumps(q) for q in qs]
    except json.JSONDecodeError:
        qs = []
    return (qs or [query]), out


def image_page(path: str) -> int:
    # images\colpali_{page0}_{k}.png  -> 1-indexed PDF page
    stem = Path(path.replace("\\", "/")).stem
    return int(stem.split("_")[1]) + 1


def run_one(q: dict, model, idx, page_texts, use_enhance: bool, retrieval_only: bool, accepts_images: bool):
    text_index, image_index, qmeta, imeta = idx
    trace = {"id": q["id"], "question": q["question"], "system": "original-oct2025",
             "deviations": ["answer/enhancer LLM swapped from gemini-2.5-pro/flash"],
             "gold_pages": q["gold_pages"], "gold_answer": q["answer"]}
    t0 = time.time()
    if use_enhance and not retrieval_only:
        queries, enh = enhance(q["question"])
        trace["enhanced_queries"] = queries
        trace["enhancer_usage"] = enh["usage"]
    else:
        queries = [q["question"]]
        trace["enhanced_queries"] = None

    qe = encode_queries(model, queries)
    td, ti = text_index.search(qe, K)
    idist, ii = image_index.search(qe, K)

    texts, seen_t, images, seen_i = [], set(), [], set()
    for qi, sub in enumerate(queries):
        for rank, (d, i) in enumerate(zip(td[qi], ti[qi])):
            t = qmeta["texts"][i]
            if t in seen_t:
                continue
            seen_t.add(t)
            texts.append({"sub_query": qi, "rank": rank + 1, "chunk_id": int(i),
                          "heading": qmeta["chunks"][i]["heading"], "l2": float(d),
                          "pages": evalutil.chunk_pages(t, page_texts), "text": t})
        for rank, (d, i) in enumerate(zip(idist[qi], ii[qi])):
            p = imeta["paths"][i]
            if p in seen_i:
                continue
            seen_i.add(p)
            images.append({"sub_query": qi, "rank": rank + 1, "path": p, "l2": float(d),
                           "page": image_page(p)})
    trace["retrieved_texts"] = texts
    trace["retrieved_images"] = images
    trace["retrieval_s"] = round(time.time() - t0, 2)

    context_text = "Retrieved context:\n\n"
    for n, t in enumerate(texts, 1):
        context_text += f"Text {n}:\n{t['text']}\n\n"
    retrieved_pages = sorted({p for t in texts for p in t["pages"]} | {im["page"] for im in images})
    trace["metrics"] = {
        "n_text_chunks": len(texts), "n_images": len(images),
        "context_chars": len(context_text),
        "gold_page_hit": bool(set(q["gold_pages"]) & set(retrieved_pages)) if q["gold_pages"] else None,
        "answer_values_in_context": evalutil.evidence_present(q, context_text) if q["must_contain"] else None,
        "retrieved_pages": retrieved_pages,
    }
    if retrieval_only:
        return trace

    from PIL import Image
    from rag import llm
    prompt = f"{context_text}\nUser query: {q['question']}"
    content = [{"type": "text", "text": prompt}]
    if accepts_images:
        for im in images:
            try:
                content.insert(0, llm.image_part(Image.open(REPO / im["path"].replace("\\", "/"))))
            except Exception as e:  # noqa: BLE001
                trace.setdefault("image_errors", []).append(str(e))
    else:
        trace["deviations"].append("retrieved images not attached (answer model is text-only)")
    out = llm.chat([{"role": "user", "content": content}], temperature=0.0, max_tokens=ANSWER_MAX_TOKENS, tag="baseline-answer")
    trace["answer"] = out["text"]
    trace["answer_reasoning"] = out.get("reasoning", "")
    trace["answer_model"] = out["model"]
    trace["answer_usage"] = out["usage"]
    trace["answer_latency_s"] = out["latency_s"]
    trace["metrics"]["answer_has_values"] = (
        evalutil.all_values_present(q["must_contain"], out["text"]) if q["must_contain"] else None)
    return trace


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", default="")
    ap.add_argument("--retrieval-only", action="store_true")
    ap.add_argument("--no-enhance", action="store_true")
    ap.add_argument("--images", action="store_true", help="attach retrieved images (needs a vision model)")
    ap.add_argument("--out", default="")
    ap.add_argument("--passage-docs", action="store_true",
                    help="experiment: re-embed the original 46 chunks with Jina's 'passage' prompt "
                         "(the Oct 2025 index used the default 'query' prompt); nothing else changes")
    ap.add_argument("--answer-max-tokens", type=int, default=8192)
    args = ap.parse_args()
    global ANSWER_MAX_TOKENS
    ANSWER_MAX_TOKENS = args.answer_max_tokens

    qs = evalutil.load_questions("colpali")
    if args.ids:
        keep = set(args.ids.split(","))
        qs = [q for q in qs if q["id"] in keep]
    page_texts = evalutil.load_page_texts("colpali")
    print("loading jina-embeddings-v4 @", JINA_REV[:7], flush=True)
    model = load_jina()
    idx = load_indexes()
    tag = "retrieval" if args.retrieval_only else ("noenh" if args.no_enhance else "enh")
    if args.passage_docs:
        idx[0].xb = passage_doc_vectors(model, idx[2]["texts"])
        tag += "-passage"
    out_path = Path(args.out) if args.out else ROOT / "rag_v2" / "runs" / f"baseline_{tag}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        for q in qs:
            tr = run_one(q, model, idx, page_texts, use_enhance=not args.no_enhance,
                         retrieval_only=args.retrieval_only, accepts_images=args.images)
            f.write(json.dumps(tr, ensure_ascii=False) + "\n")
            m = tr["metrics"]
            print(f"{q['id']} gold_hit={m['gold_page_hit']} values_in_ctx={m['answer_values_in_context']} "
                  f"answer_ok={m.get('answer_has_values')} chunks={m['n_text_chunks']} "
                  f"pages={m['retrieved_pages']}", flush=True)
    print("wrote", out_path)


if __name__ == "__main__":
    main()
