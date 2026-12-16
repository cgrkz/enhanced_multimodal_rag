"""PDF -> page images + structure-aware chunks.

Design choices (vs. the Oct 2025 pipeline):
  * Parse straight from the PDF text layer with layout-aware table
    detection (pymupdf4llm), instead of a lossy PDF->markdown conversion
    done once by hand. Numbers are copied, not re-recognised, so the
    tiny delta subscripts in result tables survive ("28.4 ↓5.7").
  * Every chunk keeps its page number(s) and section path, so answers can
    cite pages and retrieval can be scored at page level.
  * Tables are never split and always carry their caption; captions say
    which metric a table reports (nDCG@5 vs Recall@1), which is exactly
    the context a bare table chunk loses.
  * Text chunks are bounded (~350 words) instead of "everything under a
    heading" (the old chunks ranged from 0 to 22k characters).
  * A short contextual header (doc title > section > caption) is
    prepended to the text that gets embedded / BM25-indexed.
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

import pymupdf
import pymupdf4llm

MAX_WORDS = 350
MIN_WORDS = 40

HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")
CAPTION_RE = re.compile(r"^\s*(?:\*\*)?\s*(Table|Figure|Fig\.)\s*([A-Z]?\d+[\-\.\d]*)\s*[:.]", re.I)
SKIP_LINE_RE = re.compile(r"^(Published as a conference paper at ICLR 2025|\d{1,3})\s*$")


@dataclass
class Chunk:
    id: str
    doc: str
    kind: str                     # text | table | caption
    pages: list[int]
    section: str
    text: str                     # what the LLM sees
    index_text: str = ""          # what gets embedded / BM25'd (header + text)
    caption: str = ""
    meta: dict = field(default_factory=dict)


_MATH_PUNCT = re.compile(r"\s*_([.,:])_\s*")          # "66 _._ 7%"  -> "66.7%"
_MATH_SIGN = re.compile(r"\s?_([−\-+±×])_\s*")        # "( _−_ 0.7"  -> "( −0.7"
_DELTA = re.compile(r"_([↓↑])_")                       # "28.4_↓_5.7" -> "28.4 ↓5.7"


def normalize_md(s: str) -> str:
    """Undo emphasis markers the PDF->markdown step wraps around math-mode
    symbols. Without this, LaTeX-typeset numbers like 66.7 are split into
    "66 _._ 7", which breaks BM25 tokens and exact-number matching."""
    s = _MATH_PUNCT.sub(r"\1", s)
    s = _MATH_SIGN.sub(r" \1", s)
    s = _DELTA.sub(r" \1", s)
    return s


def _clean(s: str) -> str:
    s = normalize_md(s)
    s = s.replace("<br>", " ")
    s = re.sub(r"\s+\n", "\n", s)
    return s.strip()


def _blocks(page_md: str):
    """Yield (kind, text) blocks from one page of markdown."""
    lines = page_md.splitlines()
    i = 0
    para: list[str] = []

    def flush():
        nonlocal para
        if para:
            txt = " ".join(l.strip() for l in para).strip()
            if txt:
                yield ("caption" if CAPTION_RE.match(txt) else "para", txt)
        para = []

    while i < len(lines):
        line = lines[i]
        if SKIP_LINE_RE.match(line.strip()) or line.strip().startswith("=== Document parser"):
            i += 1
            continue
        m = HEADING_RE.match(line)
        if m:
            yield from flush()
            yield ("heading", re.sub(r"[*_]", "", m.group(2)).strip())
            i += 1
            continue
        if line.lstrip().startswith("|"):
            yield from flush()
            tbl = []
            while i < len(lines) and lines[i].lstrip().startswith("|"):
                tbl.append(lines[i].rstrip())
                i += 1
            yield ("table", "\n".join(tbl))
            continue
        if not line.strip():
            yield from flush()
            i += 1
            continue
        para.append(line)
        i += 1
    yield from flush()


LEADER_RE = re.compile(r"\.{5,}|(?:\. ){4,}")


def _is_navigation_page(page_md: str) -> bool:
    """Table-of-contents and index pages ("Ballast ........ 7-8") are not content.
    Judged per page: worked examples also use dot leaders ("Cruise weight ....
    171,000 lb"), but on the FAA handbook those pages have <=37% leader lines
    while TOC/index pages have >=63%."""
    lines = [l for l in page_md.splitlines() if l.strip()]
    return bool(lines) and sum(bool(LEADER_RE.search(l)) for l in lines) / len(lines) > 0.5


def _caption_for(blocks, bi):
    """Caption adjacent to a table: prefer a "Table ..." caption, else a
    "Figure ..." one (handbooks number tables as figures); next block first."""
    near = [b for b in (blocks[bi + 1] if bi + 1 < len(blocks) else None,
                        blocks[bi - 1] if bi > 0 else None) if b and b[0] == "caption"]
    for b in near:
        if b[1].lower().startswith("table"):
            return b[1]
    return near[0][1] if near else ""


def parse_pdf(pdf_path: Path, doc_id: str, doc_title: str) -> list[Chunk]:
    pages = pymupdf4llm.to_markdown(str(pdf_path), page_chunks=True, show_progress=False)
    chunks: list[Chunk] = []
    section_stack: list[str] = []
    buf: list[str] = []
    buf_pages: set[int] = set()
    buf_section = ""
    buf_segs: list[tuple[int, str]] = []   # (page, paragraph) so evidence can mark page breaks
    attached: set[str] = set()     # captions already stored on a table

    def section() -> str:
        return " > ".join(section_stack[-2:])

    def add(txt: str, pno: int):
        nonlocal buf_section
        if not buf:
            buf_section = section()
        buf.append(txt)
        buf_pages.add(pno)
        buf_segs.append((pno, txt))

    def emit_text():
        nonlocal buf, buf_pages, buf_segs
        if buf:
            txt = _clean("\n".join(buf))
            if len(txt.split()) >= 5:
                chunks.append(Chunk(id="", doc=doc_id, kind="text", pages=sorted(buf_pages),
                                    section=buf_section, text=txt,
                                    meta={"segments": [[p, _clean(t)] for p, t in buf_segs]}))
        buf, buf_pages, buf_segs = [], set(), []

    def buf_words() -> int:
        return len(" ".join(buf).split())

    pending_tables: list[Chunk] = []

    for pg in pages:
        pno = pg["metadata"]["page_number"] if "page_number" in pg["metadata"] else pg["metadata"]["page"]
        if _is_navigation_page(pg["text"]):
            continue
        blocks = list(_blocks(pg["text"]))
        for bi, (kind, txt) in enumerate(blocks):
            if kind == "heading":
                # A short subsection is merged with the next one rather than
                # becoming a fragment; its heading stays in the text.
                if buf_words() >= MIN_WORDS:
                    emit_text()
                elif buf:
                    add(f"**{txt}**", pno)
                level_name = txt
                # keep a shallow stack: numbered sections replace siblings
                if re.match(r"^[A-Z]?\d+(\.\d+)*\s", level_name) or re.match(r"^[A-F]\s", level_name):
                    depth = level_name.split()[0].count(".")
                    section_stack = section_stack[:depth] + [level_name]
                else:
                    section_stack = section_stack[:1] + [level_name] if section_stack else [level_name]
                continue
            if kind == "table":
                emit_text()
                t = Chunk(id="", doc=doc_id, kind="table", pages=[pno], section=section(), text=_clean(txt))
                t.caption = _caption_for(blocks, bi)
                if t.caption:
                    attached.add(t.caption)
                chunks.append(t)
                continue
            if kind == "caption" and txt in attached:
                continue  # already stored with its table
            # paragraph, or a figure caption: kept in the running text so the
            # caption sits next to the prose that discusses the figure
            if buf_words() + len(txt.split()) > MAX_WORDS and buf_words() >= MIN_WORDS:
                emit_text()
            add(txt, pno)
    emit_text()

    for n, c in enumerate(chunks):
        c.id = f"{doc_id}-{n:04d}"
        header = f"{doc_title} | section: {c.section or 'front matter'} | page {','.join(map(str, c.pages))}"
        body = c.text if not c.caption or c.kind != "table" else f"{c.caption}\n{c.text}"
        c.index_text = f"{header}\n{body}"
        if c.kind == "table" and c.caption:
            c.text = f"{c.caption}\n{c.text}"
    return chunks


# A paragraph that is only a running page label: "7-7", "3-3" (FAA), "12" (paper).
FOOTER_RE = re.compile(r"^(?:\d{1,3}|[A-Z]?\d{1,2}-\d{1,3})$")


def cite_view(c: "Chunk") -> tuple[list[int], str]:
    """Text for the LLM with an inline [pN] marker wherever the page changes, so a
    chunk that spans a page break can be cited to the right page. Running page
    labels are dropped (a stray "7-7" footer made one chunk look like p67-68)."""
    segs = [(p, t) for p, t in c.meta.get("segments", []) if not FOOTER_RE.match(t.strip())]
    if not segs:
        return c.pages, (f"[p{c.pages[0]}] {c.text}" if c.pages else c.text)
    out, last = [], None
    for p, t in segs:
        out.append(f"[p{p}] {t}" if p != last else t)
        last = p
    return sorted({p for p, _ in segs}), "\n".join(out)


def render_pages(pdf_path: Path, out_dir: Path, dpi: int = 144) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open(str(pdf_path))
    paths = []
    for i, p in enumerate(doc):
        path = out_dir / f"p{i + 1:03d}.png"
        if not path.exists():
            p.get_pixmap(dpi=dpi).save(str(path))
        paths.append(path)
    return paths


def save_chunks(chunks: list[Chunk], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for c in chunks:
            f.write(json.dumps(asdict(c), ensure_ascii=False) + "\n")


def load_chunks(path: Path) -> list[Chunk]:
    return [Chunk(**json.loads(l)) for l in path.read_text().splitlines() if l.strip()]
