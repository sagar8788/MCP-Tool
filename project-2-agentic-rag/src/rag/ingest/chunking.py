"""Load Sphinx plain-text docs, split by heading, and pack paragraphs into chunks.

Every chunk is an exact slice of the document (``doc.text[char_start:char_end] == text``), so
character offsets can be used to match evaluation gold spans.
"""

from __future__ import annotations

import hashlib
import re
import uuid
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

UNDERLINE = re.compile(r"^([*=\-^\"~#+])\1{2,}\s*$")
PARAGRAPH = re.compile(r"(?:[^\n]*\S[^\n]*(?:\n|\Z))+")  # consecutive non-blank lines
NAMESPACE = uuid.UUID("6f1c2a52-3a52-4d4f-8f56-0a7f7a5b6d11")


@dataclass(frozen=True)
class Document:
    doc_id: str  # for example "library/json"
    title: str
    text: str
    path: str


@dataclass(frozen=True)
class Chunk:
    chunk_id: str  # UUID string, stable for the same document, offset and text
    doc_id: str
    title: str
    section: str
    text: str
    chunk_index: int
    char_start: int
    char_end: int

    @property
    def embed_text(self) -> str:
        """Text sent to the embedding models: the heading path helps short chunks."""
        head = self.title if self.section in ("", self.title) else f"{self.title} - {self.section}"
        return f"{head}\n{self.text}"

    @property
    def content_hash(self) -> str:
        return hashlib.sha256(self.text.encode()).hexdigest()[:16]


def load_documents(corpus_dir: Path, sections: tuple[str, ...]) -> Iterator[Document]:
    for section in sections:
        for path in sorted((corpus_dir / section).rglob("*.txt")):
            text = path.read_text(encoding="utf-8", errors="replace").replace("\r\n", "\n")
            if not text.strip():
                continue
            doc_id = path.relative_to(corpus_dir).with_suffix("").as_posix()
            title = text.strip().splitlines()[0].strip() or doc_id
            yield Document(doc_id=doc_id, title=title, text=text, path=str(path))


def split_sections(text: str) -> list[tuple[str, int, int]]:
    """Return (heading, body_start, body_end) as absolute character offsets.

    A heading is a line followed by an underline of the same length (Sphinx text style).
    Text before the first heading is a section with an empty heading.
    """
    lines = text.split("\n")
    offsets, pos = [], 0
    for ln in lines:
        offsets.append(pos)
        pos += len(ln) + 1

    heads: list[tuple[int, str]] = []
    for i in range(len(lines) - 1):
        title, under = lines[i].strip(), lines[i + 1].strip()
        if (
            title
            and not UNDERLINE.match(title)
            and UNDERLINE.match(under)
            and abs(len(under) - len(title)) <= 2
            and len(title) < 120
        ):
            heads.append((i, title))

    out: list[tuple[str, int, int]] = []
    if not heads:
        return [("", 0, len(text))]
    if offsets[heads[0][0]] > 0:
        out.append(("", 0, offsets[heads[0][0]]))
    for n, (i, title) in enumerate(heads):
        start = offsets[i + 2] if i + 2 < len(lines) else len(text)
        end = offsets[heads[n + 1][0]] if n + 1 < len(heads) else len(text)
        out.append((title, start, max(start, end)))
    return out


def _units(text: str, start: int, end: int, target: int, max_chars: int) -> list[tuple[int, int]]:
    """Paragraph spans inside [start, end). Paragraphs over ``max_chars`` are cut on lines."""
    units: list[tuple[int, int]] = []
    for m in PARAGRAPH.finditer(text, start, end):
        s, e = m.start(), m.end()
        if e - s <= max_chars:
            units.append((s, e))
            continue
        cur_s, pos = s, s
        for line in text[s:e].splitlines(keepends=True):
            if pos > cur_s and pos + len(line) - cur_s > target:
                units.append((cur_s, pos))
                cur_s = pos
            pos += len(line)
        if pos > cur_s:
            units.append((cur_s, pos))
    return units


def chunk_document(
    doc: Document, target_chars: int = 1200, max_chars: int = 1700, overlap_chars: int = 200
) -> list[Chunk]:
    """Pack paragraphs into chunks of about ``target_chars``, never across headings.

    Consecutive chunks of a section share trailing whole paragraphs that fit in
    ``overlap_chars``. Stub chunks under 40 characters are dropped.
    """
    chunks: list[Chunk] = []

    def emit(section: str, s: int, e: int) -> None:
        raw = doc.text[s:e]
        text = raw.strip()
        if len(text) < 40:
            return
        start = s + (len(raw) - len(raw.lstrip()))
        key = f"{doc.doc_id}:{start}:{hashlib.sha256(text.encode()).hexdigest()[:12]}"
        chunks.append(
            Chunk(
                chunk_id=str(uuid.uuid5(NAMESPACE, key)),
                doc_id=doc.doc_id,
                title=doc.title,
                section=section,
                text=text,
                chunk_index=len(chunks),
                char_start=start,
                char_end=start + len(text),
            )
        )

    for heading, b_start, b_end in split_sections(doc.text):
        units = _units(doc.text, b_start, b_end, target_chars, max_chars)
        i = 0
        while i < len(units):
            j = i + 1
            while j < len(units) and units[j][1] - units[i][0] <= target_chars:
                j += 1
            emit(heading, units[i][0], units[j - 1][1])
            if j >= len(units):
                break
            nxt = j  # start of next chunk: step back over whole paragraphs that fit the overlap
            while nxt - 1 > i and units[j - 1][1] - units[nxt - 1][0] <= overlap_chars:
                nxt -= 1
            i = nxt
    return chunks
