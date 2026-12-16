# rag_v2: rebuilt multimodal RAG (Dec 2026)

This is a rebuild of [enhanced_multimodal_rag](https://github.com/AbhiramJayasankar/enhanced_multimodal_rag) (Oct 2025). It comes with a gold-question harness that runs the original system and the new one on the same questions.

```
rag/        the v2 pipeline
  ingest.py     PDF -> structure-aware chunks (pymupdf4llm text layer; tables kept whole with captions)
  sparse.py     BM25 (bm25s)
  dense.py      Qwen3-Embedding-0.6B, asymmetric query/document prompts
  visual.py     pplx-embed-v2-late-0.6b late-interaction page retrieval (MaxSim)
  fusion.py     reciprocal rank fusion
  rerank.py     mxbai-rerank-base-v2 cross-encoder
  answer.py     cited, abstaining answer prompt
  llm.py        OpenCode Go chat client (key in ../.env (repo root, git-ignored) as OPENCODE_API_KEY)
  pipeline.py   index build, retrieve, run (+ per-question metrics)
  evalutil.py   gold-set loading and exact-value matching
eval/
  colpali_questions.jsonl   22 questions on the ColPali paper (gold pages + exact answer strings)
  faa_questions.jsonl       18 questions on FAA-H-8083-1B Weight & Balance Handbook
  run_v2.py                 run a config (full, no-rerank, no-visual, bm25-only, dense-only, visual-only, full-images)
  summarize.py              comparison table + per-question matrix
  answer_rank.py            MRR / hit@k of the first answer-bearing chunk
  render_trace.py           one trace -> Markdown (question, evidence, answer, metrics)
baseline/   the ORIGINAL system, reproduced faithfully (own env: transformers 4.56, peft 0.17.1)
  run_original.py           original prompts, Oct 2025 FAISS index, Jina v4 @ 737fa5c
  verify_repro.py           re-encodes chunks to prove the stored vectors are reproduced
index/      built indexes (per corpus)
runs/       JSONL traces of every run
```

## Run

```bash
uv sync                                   # v2 env (Python 3.12)
uv run python -c "from pathlib import Path; from rag import pipeline; print(pipeline.build_index(Path('../corpus/colpali/colpali_2407.01449.pdf'), 'colpali', 'ColPali: Efficient Document Retrieval with Vision Language Models (ICLR 2025)'))"
uv run python eval/run_v2.py --corpus colpali --retrieval-only          # retrieval metrics only
uv run python eval/run_v2.py --corpus colpali                           # with answers (needs LLM key)
uv run python eval/summarize.py runs/colpali_v2-*_retrieval.jsonl
uv run python eval/answer_rank.py runs/colpali_v2-*_retrieval.jsonl

# original system
uv run --project baseline python baseline/run_original.py --retrieval-only
uv run --project baseline python baseline/run_original.py --retrieval-only --passage-docs   # experiment: fix the query-prompt bug only
```

Run files whose names contain `chunks0` were made with the first chunker (kept in `index/<corpus>/chunks_v0.jsonl`) and are kept for the before/after comparison.

Licences: pymupdf4llm is AGPL-3.0. Docling (MIT) is the drop-in alternative if that matters for deployment.
