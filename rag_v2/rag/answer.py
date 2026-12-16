"""Grounded answer generation with page citations and explicit abstention."""
from __future__ import annotations

from . import llm

SYSTEM = """You answer questions about a document using ONLY the evidence provided.

Rules:
- Every factual claim must cite the page it comes from, like [p7]. Page markers such as [p7] appear in the evidence at the start of each page's text; cite the marker that precedes the sentence you use. Cite pages only, never block numbers.
- Copy numbers exactly as they appear in the evidence. If a table cell looks corrupted or ambiguous, say so instead of guessing.
- If several values could match (e.g. different metrics, model variants or settings), name which one you are reporting and why.
- If the evidence does not contain the answer, reply exactly: "Not found in the retrieved evidence." and then one sentence on what was missing.
- Keep the answer short: one to four sentences."""


def build_evidence(chunks: list[dict], page_texts: dict[int, str] | None = None) -> str:
    """Evidence blocks, each headed with page and section so the model can cite."""
    parts = []
    for c in chunks:
        head = f"Section: {c.get('section', '') or 'n/a'}"
        parts.append(f"{head}\n{c['text']}")
    if page_texts:
        for p, t in page_texts.items():
            parts.append(f"Full text of page {p}:\n[p{p}] {t}")
    return "\n\n---\n\n".join(parts)


def answer(question: str, chunks: list[dict], images: list | None = None,
           page_texts: dict[int, str] | None = None, model: str | None = None) -> dict:
    evidence = build_evidence(chunks, page_texts)
    user_content: list[dict] | str
    text = f"Evidence:\n\n{evidence}\n\nQuestion: {question}"
    if images:
        user_content = [llm.image_part(im) for im in images] + [{"type": "text", "text": text}]
    else:
        user_content = text
    out = llm.chat(
        [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_content}],
        model=model, temperature=0.0, max_tokens=8192, tag="v2-answer",
    )
    out["evidence_chars"] = len(evidence)
    return out
