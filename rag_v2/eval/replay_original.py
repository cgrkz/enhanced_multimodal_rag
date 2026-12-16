"""Replay the ORIGINAL system's answer step from a saved trace, changing one thing.

The prompt is rebuilt exactly as baseline/run_original.py builds it (same texts in
the same order, images inserted the same way), so retrieval is held fixed.

  uv run python eval/replay_original.py runs/baseline_enh.jsonl c02,c03,c22 --no-images
  uv run python eval/replay_original.py runs/baseline_enh.jsonl c04 --max-tokens 32768
"""
import argparse
import json
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rag import evalutil, llm  # noqa: E402

# original code: ./original_repo in the working layout, or the repo root in the fork
REPO = evalutil.ROOT / "original_repo" if (evalutil.ROOT / "original_repo").is_dir() else evalutil.ROOT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trace_file")
    ap.add_argument("ids")
    ap.add_argument("--no-images", action="store_true")
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    qs = {q["id"]: q for q in evalutil.load_questions("colpali")}
    want = set(a.ids.split(","))
    tag = ("noimg" if a.no_images else "img") + f"-{a.max_tokens // 1024}k"
    out_path = Path(a.out) if a.out else Path(a.trace_file).with_name(Path(a.trace_file).stem + f"_replay-{tag}.jsonl")
    rows = []
    for line in Path(a.trace_file).read_text().splitlines():
        t = json.loads(line)
        if t["id"] not in want:
            continue
        q = qs[t["id"]]
        context_text = "Retrieved context:\n\n"
        for n, x in enumerate(t["retrieved_texts"], 1):
            context_text += f"Text {n}:\n{x['text']}\n\n"
        content = [{"type": "text", "text": f"{context_text}\nUser query: {q['question']}"}]
        if not a.no_images:
            for im in t["retrieved_images"]:
                content.insert(0, llm.image_part(Image.open(REPO / im["path"].replace("\\", "/"))))
        out = llm.chat([{"role": "user", "content": content}], temperature=0.0,
                       max_tokens=a.max_tokens, tag=f"replay-{tag}")
        ok = evalutil.all_values_present(q["must_contain"], out["text"]) if q["must_contain"] else None
        row = {"id": t["id"], "variant": tag, "answer": out["text"], "answer_reasoning": out["reasoning"],
               "usage": out["usage"], "latency_s": out["latency_s"], "answer_has_values": ok}
        rows.append(row)
        u = out["usage"]
        print(f"{t['id']} [{tag}] ok={ok} completion={u.get('completion_tokens')} "
              f"reasoning={(u.get('completion_tokens_details') or {}).get('reasoning_tokens')} | "
              + " ".join(out["text"].split())[:300], flush=True)
    out_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    print("wrote", out_path)


if __name__ == "__main__":
    main()
