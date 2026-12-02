"""Load the corpus into page-level records.

Each record is one PDF page: {"doc": <pdf filename>, "page": <1-based>, "text": <clean text>}.
We prefer corpus/text/*.txt (they carry '--- page N ---' markers) and fall back
to parsing the PDF with pypdf if a text file is missing.
"""
import re
import sys
import unicodedata
from pathlib import Path

PAGE_MARKER = re.compile(r"^--- page (\d+) ---\s*$", re.MULTILINE)


def clean_text(raw: str) -> str:
    """Normalise text so search works: NFKC fixes ligatures (ﬁ -> fi), fullwidth forms, etc."""
    text = unicodedata.normalize("NFKC", raw)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u00a0", " ")
    text = re.sub(r"[ \t]+", " ", text)          # collapse spaces/tabs
    text = re.sub(r"\n{3,}", "\n\n", text)       # collapse blank lines
    return text.strip()


def split_pages(raw: str) -> list[tuple[int, str]]:
    """Split one text file into (page_number, text) using the '--- page N ---' lines."""
    raw = raw.replace("\r\n", "\n").replace("\r", "\n")
    parts = PAGE_MARKER.split(raw)
    # parts = [preamble, "1", text1, "2", text2, ...]
    pages = []
    for i in range(1, len(parts) - 1, 2):
        pages.append((int(parts[i]), clean_text(parts[i + 1])))
    return pages


def _pages_from_pdf(pdf_path: Path) -> list[tuple[int, str]]:
    from pypdf import PdfReader  # imported lazily: only needed for the fallback

    reader = PdfReader(str(pdf_path))
    return [(n, clean_text(p.extract_text() or "")) for n, p in enumerate(reader.pages, start=1)]


def load_corpus(corpus_dir: str) -> list[dict]:
    """Return page records for every PDF in corpus_dir/pdf, in a stable (sorted) order."""
    corpus = Path(corpus_dir)
    pdf_dir, text_dir = corpus / "pdf", corpus / "text"
    pdfs = sorted(pdf_dir.glob("*.pdf"))
    if not pdfs:
        raise FileNotFoundError(f"No PDFs found in {pdf_dir}")

    records = []
    for pdf in pdfs:
        txt = text_dir / (pdf.stem + ".txt")
        pages = None
        if txt.exists():
            pages = split_pages(txt.read_text(encoding="utf-8"))
        if not pages:  # text file missing or had no page markers
            try:
                pages = _pages_from_pdf(pdf)
            except Exception as e:  # unreadable PDF: say so, keep the other documents usable
                print(f"WARNING: could not read {pdf.name}: {e}", file=sys.stderr)
                continue
        for number, text in pages:
            records.append({"doc": pdf.name, "page": number, "text": text})
    if not records:
        raise RuntimeError(f"No readable documents in {corpus}")
    return records