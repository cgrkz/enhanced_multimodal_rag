"""Shared helpers for scoring retrieval and answers against the gold set."""
from __future__ import annotations

import json
import pickle
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def load_questions(name: str = "colpali") -> list[dict]:
    path = ROOT / "rag_v2" / "eval" / f"{name}_questions.jsonl"
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def value_present(value: str, text: str) -> bool:
    """True if `value` occurs in `text` as a whole token.

    "28.4" matches "28.4 ↓5.7" or "28.4↓5.7" but NOT the garbled "28.445.7",
    so a corrupted table cell does not count as containing the answer.
    """
    v = re.escape(value.replace(",", "")).replace(r"\ ", r"\s+")  # phrases may wrap lines
    t = text.replace(",", "")
    return re.search(rf"(?<![\d.]){v}(?![\d])", t) is not None


def all_values_present(values: list[str], text: str) -> bool:
    return all(value_present(v, text) for v in values)


_MARKS = re.compile(r"[*_`$\\]")


def _plain(text: str) -> str:
    return re.sub(r"\s+", " ", _MARKS.sub("", text)).lower()


def evidence_present(q: dict, text: str) -> bool:
    """Does `text` hold the passage that answers q? The gold values must be present and,
    where a value is too short to be distinctive ("32", "5"), one of the question's
    anchor phrases too (Markdown/LaTeX marks and spacing ignored)."""
    if not all_values_present(q["must_contain"], text):
        return False
    anchors = q.get("anchor_any")
    return not anchors or any(_plain(a) in _plain(text) for a in anchors)


class _SafeUnpickler(pickle.Unpickler):
    def find_class(self, module, name):  # refuse any code object in old metadata
        raise pickle.UnpicklingError(f"blocked global {module}.{name}")


def safe_pickle_load(path: Path):
    with open(path, "rb") as f:
        return _SafeUnpickler(f).load()


_WS = re.compile(r"\s+")


def _norm(s: str) -> str:
    s = re.sub(r"<[^>]+>", " ", s)          # html tags from the markdown converter
    s = re.sub(r"[*_`#|\[\]()\\$]", " ", s)  # markdown punctuation
    s = s.replace("ﬁ", "fi").replace("ﬂ", "fl")
    return _WS.sub(" ", s).strip().lower()


def chunk_pages(chunk_text: str, page_texts: list[str], shingle: int = 7) -> list[int]:
    """Map a text chunk to the 1-indexed PDF pages it came from, by matching
    word 7-grams of the chunk against each page's extracted text."""
    words = _norm(chunk_text).split()
    norm_pages = [_norm(p) for p in page_texts]
    hits: dict[int, int] = {}
    step = max(1, shingle)
    for i in range(0, max(1, len(words) - shingle + 1), step):
        gram = " ".join(words[i:i + shingle])
        if len(gram) < 25:
            continue
        for pno, pt in enumerate(norm_pages, start=1):
            if gram in pt:
                hits[pno] = hits.get(pno, 0) + 1
    if not hits:
        return []
    top = max(hits.values())
    # Table row labels repeat across tables on different pages; require a
    # page to hold a real share of the chunk's n-grams, not one stray match.
    return sorted(p for p, c in hits.items() if c >= max(1, 0.25 * top) and (c >= 2 or top == 1))


def load_page_texts(corpus: str = "colpali") -> list[str]:
    d = ROOT / "corpus" / corpus / "pages_text"
    return [p.read_text() for p in sorted(d.glob("p*.txt"))]
