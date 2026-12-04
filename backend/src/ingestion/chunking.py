"""Recursive character chunking per page (1,000 chars, 150 overlap)."""

from __future__ import annotations

from dataclasses import dataclass

from ingestion.extract import PageText

DEFAULT_CHUNK_SIZE = 1000
DEFAULT_CHUNK_OVERLAP = 150
_SEPARATORS = ["\n\n", "\n", ". ", " ", ""]


@dataclass(frozen=True)
class TextChunk:
    chunkId: str
    page: int
    text: str


def _recursive_split(text: str, chunk_size: int, separators: list[str]) -> list[str]:
    if len(text) <= chunk_size:
        return [text] if text.strip() else []

    sep = separators[0] if separators else ""
    rest_seps = separators[1:] if len(separators) > 1 else [""]

    if sep == "":
        return [text[i : i + chunk_size] for i in range(0, len(text), chunk_size)]

    parts = text.split(sep)
    segments: list[str] = []
    current = ""

    for part in parts:
        candidate = part if not current else f"{current}{sep}{part}"
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            if current:
                segments.append(current)
            if len(part) > chunk_size:
                segments.extend(_recursive_split(part, chunk_size, rest_seps))
                current = ""
            else:
                current = part

    if current:
        segments.append(current)

    return [s.strip() for s in segments if s.strip()]


def chunk_pages(
    pages: list[PageText],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[TextChunk]:
    """Split extracted pages into overlapping chunks without crossing page boundaries."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and < chunk_size")

    chunks: list[TextChunk] = []
    seq = 0

    for page_item in pages:
        raw_segments = _recursive_split(page_item.text, chunk_size, _SEPARATORS)
        if not raw_segments:
            continue

        for idx, seg in enumerate(raw_segments):
            if idx > 0 and overlap > 0:
                prev = raw_segments[idx - 1]
                tail = prev[-overlap:].lstrip()
                combined = f"{tail} {seg}".strip() if tail else seg
                # Keep combined length bounded reasonably if tail + seg slightly exceeds chunk_size
                text_val = combined[: chunk_size + overlap]
            else:
                text_val = seg

            seq += 1
            chunks.append(
                TextChunk(
                    chunkId=f"p{page_item.page}_c{seq}",
                    page=page_item.page,
                    text=text_val,
                )
            )

    return chunks
