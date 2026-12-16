"""Do the pages an answer cites actually contain the gold answer values?

  uv run python eval/citation_check.py runs/colpali_v2-full_answers.jsonl runs/faa_v2-full_answers.jsonl
"""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rag import evalutil  # noqa: E402

def cited_pages(answer: str) -> list[int]:
    """Pages cited in any bracket that mentions pN: [p7], [p7, p9], [p17-18], [p28; also p26]."""
    out = set()
    for grp in re.findall(r"\[([^\]]*\bp\d+[^\]]*)\]", answer):
        for a, b in re.findall(r"\bp(\d+)(?:\s*[-–]\s*p?(\d+))?", grp):
            out.update(range(int(a), int(b or a) + 1))
    return sorted(out)


for path in sys.argv[1:]:
    corpus = Path(path).stem.split("_")[0]
    qs = {q["id"]: q for q in evalutil.load_questions(corpus)}
    pages = evalutil.load_page_texts(corpus)
    norm = lambda s: " ".join(s.replace("−", "-").split())
    n = supported = 0
    bad = []
    for line in Path(path).read_text().splitlines():
        t = json.loads(line)
        q = qs[t["id"]]
        if not q["must_contain"]:
            continue
        cited = cited_pages(t["answer"])
        n += 1
        ok = any(evalutil.evidence_present(q, norm(pages[p - 1]))
                 for p in cited if 0 < p <= len(pages))
        supported += ok
        if not ok:
            bad.append((t["id"], cited, q["gold_pages"]))
    print(f"{Path(path).stem}: {supported}/{n} answers cite a page that contains the answer; not: {bad}")
