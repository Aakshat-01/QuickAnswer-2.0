"""Universal text extraction for PDF, DOCX, XLSX, CSV, HTML, code, and text files."""

from __future__ import annotations

import csv
import io
import zipfile
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
from xml.etree import ElementTree as ET

from pypdf import PdfReader


class NoExtractableTextError(Exception):
    """Raised when a file has no extractable text (e.g. scanned PDF or binary blob)."""


@dataclass(frozen=True)
class PageText:
    page: int
    text: str
    section: str = ""


MIN_PDF_CHARS = 200


class _HTMLTextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self._skip = False
        self._parts: list[str] = []

    def handle_starttag(self, tag: str, attrs) -> None:
        if tag.lower() in ("script", "style", "noscript"):
            self._skip = True

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() in ("script", "style", "noscript"):
            self._skip = False
        elif tag.lower() in ("p", "div", "br", "li", "h1", "h2", "h3", "h4", "tr"):
            self._parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self._skip and data.strip():
            self._parts.append(data.strip() + " ")

    def get_text(self) -> str:
        return "".join(self._parts)


def _extract_pdf(file_bytes: bytes) -> list[PageText]:
    reader = PdfReader(io.BytesIO(file_bytes))
    pages: list[PageText] = []
    total_chars = 0
    for idx, page_obj in enumerate(reader.pages, start=1):
        raw = page_obj.extract_text() or ""
        cleaned = " ".join(raw.split())
        if cleaned:
            total_chars += len(cleaned)
            pages.append(PageText(page=idx, text=cleaned, section=f"Page {idx}"))

    if total_chars < MIN_PDF_CHARS:
        raise NoExtractableTextError(
            "No extractable text found — scanned/image-only PDFs are not supported."
        )
    return pages


def _extract_docx(file_bytes: bytes) -> list[PageText]:
    try:
        with zipfile.ZipFile(io.BytesIO(file_bytes)) as zf:
            if "word/document.xml" not in zf.namelist():
                raise NoExtractableTextError("Invalid DOCX file: missing document.xml")
            xml_bytes = zf.read("word/document.xml")
    except zipfile.BadZipFile as exc:
        raise NoExtractableTextError("Corrupted or invalid DOCX archive.") from exc

    root = ET.fromstring(xml_bytes)
    paragraphs: list[str] = []
    for p in root.iter():
        if p.tag.endswith("}p") or p.tag == "p":
            texts = [t.text for t in p.iter() if (t.tag.endswith("}t") or t.tag == "t") and t.text]
            line = "".join(texts).strip()
            if line:
                paragraphs.append(line)

    if not paragraphs:
        raise NoExtractableTextError("DOCX file contains no extractable text.")

    return _group_lines_into_sections(paragraphs, lines_per_section=25, prefix="Section")


def _extract_xlsx(file_bytes: bytes) -> list[PageText]:
    try:
        with zipfile.ZipFile(io.BytesIO(file_bytes)) as zf:
            shared: list[str] = []
            if "xl/sharedStrings.xml" in zf.namelist():
                ss_root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
                for si in ss_root.iter():
                    if si.tag.endswith("}si") or si.tag == "si":
                        txt = "".join(
                            t.text or "" for t in si.iter() if t.tag.endswith("}t") or t.tag == "t"
                        )
                        shared.append(txt)

            sheet_names = sorted(
                n for n in zf.namelist() if n.startswith("xl/worksheets/sheet") and n.endswith(".xml")
            )
            if not sheet_names:
                raise NoExtractableTextError("XLSX workbook contains no readable worksheets.")

            pages: list[PageText] = []
            for idx, sheet_path in enumerate(sheet_names, start=1):
                s_root = ET.fromstring(zf.read(sheet_path))
                rows_text: list[str] = []
                for row in s_root.iter():
                    if row.tag.endswith("}row") or row.tag == "row":
                        cells: list[str] = []
                        for c in row:
                            ctype = c.attrib.get("t", "")
                            val = ""
                            for child in c:
                                if child.tag.endswith("}v") or child.tag == "v":
                                    raw_v = child.text or ""
                                    if ctype == "s" and raw_v.isdigit() and int(raw_v) < len(shared):
                                        val = shared[int(raw_v)]
                                    else:
                                        val = raw_v
                                elif child.tag.endswith("}is") or child.tag == "is":
                                    val = "".join(t.text or "" for t in child.iter() if t.text)
                            if val:
                                cells.append(val)
                        if cells:
                            rows_text.append(" | ".join(cells))
                if rows_text:
                    pages.append(
                        PageText(
                            page=idx,
                            text="\n".join(rows_text),
                            section=f"Sheet {idx}",
                        )
                    )
    except zipfile.BadZipFile as exc:
        raise NoExtractableTextError("Corrupted or invalid XLSX archive.") from exc

    if not pages:
        raise NoExtractableTextError("XLSX workbook contains no cell text.")
    return pages


def _extract_csv(file_bytes: bytes, delimiter: str = ",") -> list[PageText]:
    text = _decode_text_bytes(file_bytes)
    reader = csv.reader(io.StringIO(text), delimiter=delimiter)
    rows = [row for row in reader if any(cell.strip() for cell in row)]
    if not rows:
        raise NoExtractableTextError("CSV/TSV file is empty.")

    header = rows[0]
    lines: list[str] = []
    for row_idx, row in enumerate(rows[1:], start=2):
        pairs = [
            f"{header[i] if i < len(header) else f'col{i+1}'}: {val}"
            for i, val in enumerate(row)
            if val.strip()
        ]
        if pairs:
            lines.append(f"Row {row_idx}: " + "; ".join(pairs))

    if not lines:
        lines = [", ".join(header)]
    return _group_lines_into_sections(lines, lines_per_section=30, prefix="Rows")


def _extract_html(file_bytes: bytes) -> list[PageText]:
    raw = _decode_text_bytes(file_bytes)
    parser = _HTMLTextExtractor()
    parser.feed(raw)
    lines = [line.strip() for line in parser.get_text().splitlines() if line.strip()]
    if not lines:
        raise NoExtractableTextError("HTML file contains no extractable text.")
    return _group_lines_into_sections(lines, lines_per_section=30, prefix="Section")


def _decode_text_bytes(file_bytes: bytes) -> str:
    if b"\x00" in file_bytes[:4096]:
        raise NoExtractableTextError("Binary files cannot be indexed as text.")
    for enc in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            return file_bytes.decode(enc)
        except UnicodeDecodeError:
            continue
    raise NoExtractableTextError("Unable to decode file as readable text.")


def _group_lines_into_sections(
    lines: list[str], lines_per_section: int = 40, prefix: str = "Lines"
) -> list[PageText]:
    pages: list[PageText] = []
    for idx, start in enumerate(range(0, len(lines), lines_per_section), start=1):
        end = min(start + lines_per_section, len(lines))
        block = "\n".join(lines[start:end]).strip()
        if block:
            label = f"{prefix} {start + 1}-{end}" if prefix == "Lines" else f"{prefix} {idx}"
            pages.append(PageText(page=idx, text=block, section=label))
    return pages


def detect_file_type(filename: str) -> str:
    ext = Path(filename).suffix.lower().lstrip(".")
    return ext or "txt"


def extract_pages_from_bytes(file_bytes: bytes, filename: str = "document.pdf") -> list[PageText]:
    """Extract numbered sections/pages from PDF, DOCX, XLSX, CSV, HTML, code, or text files."""
    if not file_bytes:
        raise NoExtractableTextError("Uploaded file is empty.")

    ext = detect_file_type(filename)
    if ext == "pdf" or file_bytes[:5] == b"%PDF-":
        return _extract_pdf(file_bytes)
    if ext == "docx":
        return _extract_docx(file_bytes)
    if ext == "xlsx":
        return _extract_xlsx(file_bytes)
    if ext == "csv":
        return _extract_csv(file_bytes, delimiter=",")
    if ext == "tsv":
        return _extract_csv(file_bytes, delimiter="\t")
    if ext in ("html", "htm"):
        return _extract_html(file_bytes)

    text = _decode_text_bytes(file_bytes)
    lines = [line.rstrip() for line in text.splitlines() if line.strip()]
    if not lines:
        raise NoExtractableTextError("File contains no readable text.")
    return _group_lines_into_sections(lines, lines_per_section=40, prefix="Lines")
