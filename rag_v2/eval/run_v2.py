"""Run the v2 pipeline (or an ablation of it) over a gold question set.

  uv run python eval/run_v2.py --corpus colpali --retrieval-only
  uv run python eval/run_v2.py --corpus colpali --config no-visual --retrieval-only
  uv run python eval/run_v2.py --corpus colpali                     # with answers
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rag import evalutil, pipeline  # noqa: E402

CONFIGS = {
    "full": pipeline.Config(name="v2-full"),
    "no-rerank": pipeline.Config(name="v2-no-rerank", rerank=False),
    "no-visual": pipeline.Config(name="v2-no-visual", visual=False, expand_visual_pages=0),
    "bm25-only": pipeline.Config(name="v2-bm25-only", dense=False, visual=False, rerank=False, expand_visual_pages=0),
    "dense-only": pipeline.Config(name="v2-dense-only", bm25=False, visual=False, rerank=False, expand_visual_pages=0),
    "visual-only": pipeline.Config(name="v2-visual-only", bm25=False, dense=False, rerank=False),
    "full-images": pipeline.Config(name="v2-full-images", attach_page_images=2),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="colpali")
    ap.add_argument("--config", default="full", choices=list(CONFIGS))
    ap.add_argument("--ids", default="")
    ap.add_argument("--retrieval-only", action="store_true")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    cfg = CONFIGS[args.config]
    qs = evalutil.load_questions(args.corpus)
    if args.ids:
        keep = set(args.ids.split(","))
        qs = [q for q in qs if q["id"] in keep]
    corpus = pipeline.Corpus(args.corpus, need_dense=cfg.dense, need_visual=cfg.visual, need_rerank=cfg.rerank)
    suffix = "retrieval" if args.retrieval_only else "answers"
    out = Path(args.out) if args.out else pipeline.ROOT / "rag_v2" / "runs" / f"{args.corpus}_{cfg.name}_{suffix}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        for q in qs:
            tr = pipeline.run(corpus, q, cfg, answer=not args.retrieval_only)
            f.write(json.dumps(tr, ensure_ascii=False) + "\n")
            m = tr["metrics"]
            print(f"{q['id']} hit={m['gold_page_hit']} vals={m['answer_values_in_context']} "
                  f"first_gold={m['first_gold_rank']} pages={tr['context_pages'][:8]} "
                  f"ans_ok={m.get('answer_has_values')}", flush=True)
    print("wrote", out)


if __name__ == "__main__":
    main()
