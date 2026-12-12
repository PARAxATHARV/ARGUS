"""Local document parsing and stable source anchors for Phase 1."""

import csv
import hashlib
import io
import json
import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Literal

import pdfplumber
from bs4 import BeautifulSoup
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, HttpUrl, ValidationError

MAX_BYTES = 32 * 1024 * 1024
WORD = re.compile(r"[^\W_]+(?:[-.'’][^\W_]+)*", re.UNICODE)
HEADING = re.compile(r"^h[1-6]$")
BLOCK_TAGS = ["h1", "h2", "h3", "h4", "h5", "h6", "p", "li", "tr", "blockquote", "pre"]
PdfRegion = tuple[FiniteFloat, FiniteFloat, FiniteFloat, FiniteFloat]


class DocumentInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    document_id: str = Field(pattern=r"^[a-z0-9][a-z0-9_-]{0,79}$")
    path: Path
    format: Literal["pdf", "html", "csv"]
    title: str = Field(min_length=1)
    issuer: str = Field(min_length=1)
    source_url: HttpUrl
    publication_date: date
    retrieved_date: date
    license: str = Field(min_length=1)
    access: Literal["public", "local_only"]
    split: Literal["development", "training", "held_out", "fixture"] = "development"
    language: Literal["en"] = "en"
    source_family: str = Field(min_length=1)
    topic: str | None = Field(default=None, min_length=1)
    limitations: str = ""
    expected_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    pdf_regions: dict[int, PdfRegion] | None = Field(default=None, min_length=1)
    html_selector: str | None = None
    html_exclude_selector: str | None = None
    csv_key: str | None = None


@dataclass(frozen=True)
class Span:
    anchor: str
    text: str


def manifest_entries(path: Path) -> list[DocumentInput]:
    records: list[DocumentInput] = []
    with path.open(encoding="utf-8-sig") as file:
        for number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                entry = DocumentInput.model_validate_json(line)
            except ValidationError as exc:
                raise ValueError(f"{path}:{number}: {exc}") from exc
            records.append(entry.model_copy(update={"path": path.parent / entry.path}))
    if not records:
        raise ValueError(f"{path}: manifest has no records")
    return records


def read_document(entry: DocumentInput) -> tuple[bytes, str]:
    with entry.path.open("rb") as source:
        data = source.read(MAX_BYTES + 1)
    if not data or len(data) > MAX_BYTES:
        raise ValueError(f"{entry.document_id}: file must be between 1 byte and 32 MiB")
    digest = hashlib.sha256(data).hexdigest()
    if entry.expected_sha256 and entry.expected_sha256 != digest:
        raise ValueError(f"{entry.document_id}: SHA-256 does not match the manifest")
    return data, digest


def pdf_spans(data: bytes, regions: dict[int, PdfRegion] | None = None) -> list[Span]:
    spans = []
    with pdfplumber.open(io.BytesIO(data)) as pdf:
        pages = range(1, len(pdf.pages) + 1)
        if regions is not None and not regions.keys() <= set(pages):
            raise ValueError(f"PDF crop pages must be within 1–{len(pdf.pages)}")
        for number in pages if regions is None else sorted(regions):
            page = pdf.pages[number - 1]
            anchor = f"page:{number}"
            if regions is not None:
                box = regions[number]
                page = page.crop(box)
                anchor += ":crop:" + ",".join(f"{coordinate:g}" for coordinate in box)
            text = (page.extract_text() or "").strip()
            if text:
                spans.append(Span(anchor, text))
            elif regions is not None:
                raise ValueError(f"PDF selection {anchor} contains no text")
            elif page.images:
                raise ValueError(f"PDF page {number} is image-only; OCR is not implemented")
    return spans


def html_spans(data: bytes, selector: str | None, exclude_selector: str | None = None) -> list[Span]:
    soup = BeautifulSoup(data, "html.parser")
    root = soup.select_one(selector) if selector else soup.find("main") or soup.find("article") or soup.body or soup
    if root is None:
        raise ValueError(f"HTML selector matched no source content: {selector}")
    if exclude_selector:
        for tag in reversed(root.select(exclude_selector)):
            tag.decompose()
    for tag in root.find_all(["script", "style", "noscript", "nav", "footer", "aside"]):
        tag.decompose()
    sections: list[Span] = []
    paragraphs: list[str] = []
    heading = "Opening"
    for tag in root.find_all(BLOCK_TAGS):
        if tag.find_parent(BLOCK_TAGS):
            continue
        text = tag.get_text(" ", strip=True)
        if not text:
            continue
        if HEADING.fullmatch(tag.name):
            if paragraphs:
                sections.append(Span(f"section:{len(sections) + 1}:{heading}", "\n".join(paragraphs)))
            heading, paragraphs = text, [text]
        else:
            paragraphs.append(text)
    if paragraphs:
        sections.append(Span(f"section:{len(sections) + 1}:{heading}", "\n".join(paragraphs)))
    if not sections and (text := root.get_text(" ", strip=True)):
        sections.append(Span("section:1:Opening", text))
    return sections


def csv_spans(data: bytes, key: str | None) -> list[Span]:
    reader = csv.reader(io.StringIO(data.decode("utf-8-sig"), newline=""), strict=True)
    headers = next(reader, [])
    if not headers or any(not item.strip() for item in headers) or len(set(headers)) != len(headers):
        raise ValueError("CSV needs unique, nonempty column labels")
    if key is not None and key not in headers:
        raise ValueError(f"CSV key column is missing: {key}")
    spans: list[Span] = []
    seen_keys: set[str] = set()
    line = reader.line_num + 1
    for values in reader:
        current_line, line = line, reader.line_num + 1
        if not values or all(not value.strip() for value in values):
            continue
        if len(values) != len(headers):
            raise ValueError(f"CSV row at line {current_line} has the wrong number of columns")
        row = dict(zip(headers, values, strict=True))
        anchor = f"row:{current_line}"
        if key is not None:
            value = row[key].strip()
            if not value or value in seen_keys:
                raise ValueError(f"CSV key must be nonempty and unique at line {current_line}")
            seen_keys.add(value)
            anchor = f"{anchor}:{key}={value}"
        text = "\n".join(f"{name}: {value}" for name, value in row.items())
        spans.append(Span(anchor, text))
    return spans


def parse_document(entry: DocumentInput, data: bytes) -> list[Span]:
    try:
        if entry.format == "pdf":
            result = pdf_spans(data, entry.pdf_regions)
        elif entry.format == "html":
            result = html_spans(data, entry.html_selector, entry.html_exclude_selector)
        else:
            result = csv_spans(data, entry.csv_key)
    except (OSError, UnicodeError, csv.Error, ValueError, pdfplumber.utils.exceptions.PdfminerException) as exc:
        raise ValueError(f"{entry.document_id}: {exc}") from exc
    if not result:
        hint = " (likely a scanned PDF; OCR is not implemented)" if entry.format == "pdf" else ""
        raise ValueError(f"{entry.document_id}: no extractable text{hint}")
    return result


def words(text: str) -> list[str]:
    return WORD.findall(text.casefold())


def shingle_set(spans: list[Span]) -> set[str]:
    tokens = words("\n".join(span.text for span in spans))
    if len(tokens) < 5:
        return {" ".join(tokens)} if tokens else set()
    return {" ".join(tokens[index : index + 5]) for index in range(len(tokens) - 4)}


def stable_id(*fields: object) -> str:
    encoded = json.dumps(fields, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()
