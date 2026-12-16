"""v2 pipeline: hybrid (BM25 + dense) chunk retrieval + visual page retrieval,
fused with RRF, reranked with a cross-encoder, answered with page citations.

Every query produces a JSON trace with each channel's ranking, the fused
list, rerank scores, the exact evidence given to the LLM, and the answer.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from . import evalutil, fusion, ingest
from .sparse import BM25Index

ROOT = evalutil.ROOT
INDEX_ROOT = ROOT / "rag_v2" / "index"


@dataclass
class Config:
    bm25: bool = True
    dense: bool = True
    visual: bool = True
    rerank: bool = True
    k_channel: int = 30        # candidates per text channel
    k_visual: int = 10         # pages from the visual channel
    k_rerank: int = 20         # fused candidates sent to the reranker
    k_context: int = 6         # chunks given to the LLM
    expand_visual_pages: int = 1  # add full text of top-N visual pages not already covered
    attach_page_images: int = 0   # attach top-N page images (needs a vision LLM)
    name: str = "v2-full"
    extra: dict = field(default_factory=dict)


class Corpus:
    def __init__(self, corpus: str, need_dense=True, need_visual=True, need_rerank=True):
        self.name = corpus
        self.dir = INDEX_ROOT / corpus
        self.chunks = ingest.load_chunks(self.dir / "chunks.jsonl")
        self.page_md: dict[int, str] = {int(k): v for k, v in
                                        json.loads((self.dir / "page_md.json").read_text()).items()}
        self.page_png = {int(p.stem[1:]): p for p in sorted((self.dir / "pages").glob("p*.png"))}
        self.bm25 = BM25Index([c.index_text for c in self.chunks])
        self.dense = self.visual = self.reranker = None
        if need_dense:
            from .dense import DenseIndex
            meta = json.loads((self.dir / "dense_meta.json").read_text())
            self.dense = DenseIndex(meta["model"])
            self.dense.load(np.load(self.dir / "dense.npy"))
        if need_visual and (self.dir / "visual.npz").exists():
            from .visual import VisualIndex
            meta = json.loads((self.dir / "visual_meta.json").read_text())
            self.visual = VisualIndex(meta["model"]).load(self.dir / "visual.npz")
        if need_rerank:
            from .rerank import Reranker
            self.reranker = Reranker()


def build_index(pdf: Path, corpus: str, title: str, dense=True, visual=True):
    d = INDEX_ROOT / corpus
    d.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    chunks = ingest.parse_pdf(pdf, corpus, title)
    ingest.save_chunks(chunks, d / "chunks.jsonl")
    import pymupdf4llm
    pages = pymupdf4llm.to_markdown(str(pdf), page_chunks=True, show_progress=False)
    page_md = {}
    for pg in pages:
        md = pg["metadata"]
        page_md[md.get("page_number", md.get("page"))] = ingest.normalize_md(pg["text"])
    (d / "page_md.json").write_text(json.dumps(page_md, ensure_ascii=False))
    pngs = ingest.render_pages(pdf, d / "pages")
    timings = {"parse_s": round(time.time() - t0, 1), "n_chunks": len(chunks), "n_pages": len(pngs)}
    if dense:
        from .dense import DenseIndex
        t1 = time.time()
        di = DenseIndex()
        np.save(d / "dense.npy", di.build([c.index_text for c in chunks]))
        (d / "dense_meta.json").write_text(json.dumps({"model": di.model_name}))
        timings["dense_s"] = round(time.time() - t1, 1)
        del di
    if visual:
        from .visual import VisualIndex
        t1 = time.time()
        vi = VisualIndex().build(pngs, list(range(1, len(pngs) + 1)))
        vi.save(d / "visual.npz")
        (d / "visual_meta.json").write_text(json.dumps({"model": vi.model_name}))
        timings["visual_s"] = round(time.time() - t1, 1)
    meta_path = d / "build_meta.json"
    prev = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    prev.update(timings)            # a chunk-only rebuild keeps the visual timing
    meta_path.write_text(json.dumps(prev, indent=2))
    return prev


def _chunk_view(c, score=None, extra=None):
    v = {"id": c.id, "kind": c.kind, "pages": c.pages, "section": c.section,
         "preview": c.text[:160].replace("\n", " ")}
    if score is not None:
        v["score"] = round(float(score), 4)
    if extra:
        v.update(extra)
    return v


def retrieve(corpus: Corpus, question: str, cfg: Config) -> dict:
    tr: dict = {"config": asdict(cfg), "channels": {}}
    t0 = time.time()
    rankings: dict[str, list] = {}
    if cfg.bm25:
        res = corpus.bm25.search(question, k=cfg.k_channel)
        rankings["bm25"] = [i for i, _ in res]
        tr["channels"]["bm25"] = [_chunk_view(corpus.chunks[i], s) for i, s in res[:10]]
    if cfg.dense and corpus.dense is not None:
        res = corpus.dense.search(question, k=cfg.k_channel)
        rankings["dense"] = [i for i, _ in res]
        tr["channels"]["dense"] = [_chunk_view(corpus.chunks[i], s) for i, s in res[:10]]
    visual_pages: list[int] = []
    if cfg.visual and corpus.visual is not None:
        res = corpus.visual.search(question, k=cfg.k_visual)
        visual_pages = [p for p, _ in res]
        tr["channels"]["visual"] = [{"page": p, "score": round(s, 3)} for p, s in res]
        # Let the visual channel vote for chunks on its pages: each chunk inherits
        # the rank of the best visual page it sits on.
        page_rank = {p: r for r, p in enumerate(visual_pages)}
        vis_chunks = sorted(
            (i for i, c in enumerate(corpus.chunks) if any(p in page_rank for p in c.pages)),
            key=lambda i: min(page_rank.get(p, 99) for p in corpus.chunks[i].pages))
        rankings["visual"] = vis_chunks[:cfg.k_channel]
    fused = fusion.rrf(rankings)
    tr["fused"] = [_chunk_view(corpus.chunks[i], s, {"ranks": r}) for i, s, r in fused[:cfg.k_rerank]]
    cand = [i for i, _, _ in fused[:cfg.k_rerank]]
    tr["retrieval_s"] = round(time.time() - t0, 2)

    if cfg.rerank and corpus.reranker is not None and cand:
        t1 = time.time()
        scores = corpus.reranker.score(question, [corpus.chunks[i].index_text for i in cand])
        order = sorted(zip(cand, scores), key=lambda x: -x[1])
        tr["reranked"] = [_chunk_view(corpus.chunks[i], s) for i, s in order]
        tr["rerank_s"] = round(time.time() - t1, 2)
        final = [i for i, _ in order[:cfg.k_context]]
    else:
        final = cand[:cfg.k_context]

    ctx_chunks = [corpus.chunks[i] for i in final]
    covered = {p for c in ctx_chunks for p in c.pages}
    expand = [p for p in visual_pages[:max(cfg.expand_visual_pages, 0) + 2]
              if p not in covered][:cfg.expand_visual_pages]
    tr["context_chunk_ids"] = [c.id for c in ctx_chunks]
    tr["expanded_pages"] = expand
    tr["image_pages"] = visual_pages[:cfg.attach_page_images]
    # page ranking actually offered to the LLM (chunks first, then expanded pages)
    ranked_pages = []
    for c in ctx_chunks:
        for p in c.pages:
            if p not in ranked_pages:
                ranked_pages.append(p)
    ranked_pages += [p for p in expand if p not in ranked_pages]
    tr["context_pages"] = ranked_pages
    tr["_ctx_chunks"] = ctx_chunks
    return tr


def run(corpus: Corpus, q: dict, cfg: Config, answer: bool = True) -> dict:
    from . import answer as answer_mod
    tr = {"id": q["id"], "question": q["question"], "system": cfg.name,
          "gold_pages": q.get("gold_pages", []), "gold_answer": q.get("answer")}
    r = retrieve(corpus, q["question"], cfg)
    ctx_chunks = r.pop("_ctx_chunks")
    tr.update(r)
    chunk_dicts = []
    for c in ctx_chunks:
        pages, text = ingest.cite_view(c)
        chunk_dicts.append({"pages": pages, "section": c.section, "text": text})
    page_texts = {p: corpus.page_md[p] for p in tr["expanded_pages"]}
    evidence = answer_mod.build_evidence(chunk_dicts, page_texts)
    tr["evidence"] = evidence
    gold = set(q.get("gold_pages", []))
    tr["metrics"] = {
        "context_chars": len(evidence),
        "gold_page_hit": bool(gold & set(tr["context_pages"])) if gold else None,
        "answer_values_in_context": evalutil.evidence_present(q, evidence) if q.get("must_contain") else None,
        "first_gold_rank": next((n + 1 for n, p in enumerate(tr["context_pages"]) if p in gold), None) if gold else None,
    }
    for ch, items in tr["channels"].items():
        pages = []
        for it in items:
            for p in (it["pages"] if "pages" in it else [it["page"]]):
                if p not in pages:
                    pages.append(p)
        tr["metrics"][f"{ch}_gold_rank"] = next((n + 1 for n, p in enumerate(pages) if p in gold), None) if gold else None
    if not answer:
        return tr
    from PIL import Image
    images = [Image.open(corpus.page_png[p]) for p in tr["image_pages"]]
    out = answer_mod.answer(q["question"], chunk_dicts, images=images or None, page_texts=page_texts)
    tr["answer"] = out["text"]
    tr["answer_reasoning"] = out.get("reasoning", "")
    tr["answer_model"] = out["model"]
    tr["answer_usage"] = out["usage"]
    tr["answer_latency_s"] = out["latency_s"]
    tr["metrics"]["answer_has_values"] = (
        evalutil.all_values_present(q["must_contain"], out["text"]) if q.get("must_contain") else None)
    if not q.get("gold_pages"):
        tr["metrics"]["abstained"] = "not found in the retrieved evidence" in out["text"].lower()
    return tr
