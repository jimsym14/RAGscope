"""Local text extraction shared by permanent indexing and temporary chat files."""
from __future__ import annotations

import html
import json
import math
import os
import re
import threading
from io import BytesIO
from typing import Any, Dict, List, Sequence, Tuple

import streamlit as st
from llama_index.core import Document


IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp", ".bmp"}
TEXT_SUFFIXES = {
    ".txt", ".md", ".markdown", ".csv", ".tsv", ".json", ".jsonl",
    ".xml", ".html", ".htm", ".yaml", ".yml", ".log", ".py", ".sql",
    ".js", ".ts", ".css", ".ini", ".cfg", ".toml", ".rtf",
}
OFFICE_SUFFIXES = {".docx", ".xlsx", ".xlsm", ".pptx"}
SUPPORTED_SUFFIXES = IMAGE_SUFFIXES | TEXT_SUFFIXES | OFFICE_SUFFIXES | {".pdf"}
OCR_LOCK = threading.Lock()


@st.cache_resource(show_spinner=False)
def _get_rapidocr() -> Any:
    try:
        from rapidocr import EngineType, ModelType, OCRVersion, RapidOCR
    except ImportError as exc:
        raise RuntimeError(
            "Image text extraction needs RapidOCR and ONNX Runtime. Install requirements-image-ocr.txt."
        ) from exc
    return RapidOCR(params={
        "Det.engine_type": EngineType.ONNXRUNTIME,
        "Det.model_type": ModelType.SMALL,
        "Det.ocr_version": OCRVersion.PPOCRV6,
        "Det.lang_type": "en",
        "Rec.engine_type": EngineType.ONNXRUNTIME,
        "Rec.model_type": ModelType.SMALL,
        "Rec.ocr_version": OCRVersion.PPOCRV6,
        "Rec.lang_type": "en",
    })


def ocr_image(image: Any) -> Tuple[str, float]:
    """Transcribe visible text from an image using local PP-OCRv6 small."""
    import numpy as np
    from PIL import Image

    if isinstance(image, (bytes, bytearray)):
        image = Image.open(BytesIO(image))
    if isinstance(image, Image.Image):
        image = image.convert("RGB")
        image.thumbnail((2200, 2200), Image.Resampling.LANCZOS)
    with OCR_LOCK:
        result = _get_rapidocr()(np.asarray(image))
    texts = list(getattr(result, "txts", None) or [])
    scores = list(getattr(result, "scores", None) or [])
    text = "\n".join(str(value).strip() for value in texts if str(value).strip())
    numeric_scores = [float(value) for value in scores if isinstance(value, (int, float))]
    confidence = sum(numeric_scores) / len(numeric_scores) if numeric_scores else 0.0
    return text, confidence


def _file_bytes(file_obj: Any) -> bytes:
    return file_obj.getvalue() if hasattr(file_obj, "getvalue") else file_obj.read()


def _read_text_file(data: bytes, suffix: str) -> str:
    text = data.decode("utf-8-sig", errors="replace")
    if suffix in {".html", ".htm"}:
        text = re.sub(r"(?is)<(script|style).*?>.*?</\1>", " ", text)
        text = re.sub(r"(?s)<[^>]+>", " ", text)
        text = html.unescape(text)
    elif suffix == ".rtf":
        text = re.sub(r"\\'[0-9a-fA-F]{2}", " ", text)
        text = re.sub(r"\\[a-zA-Z]+-?\d* ?|[{}]", " ", text)
    elif suffix == ".json":
        try:
            text = json.dumps(json.loads(text), ensure_ascii=False, indent=2)
        except (ValueError, TypeError):
            pass
    return text.strip()


def _extract_office(data: bytes, suffix: str) -> List[Document]:
    if suffix == ".docx":
        from docx import Document as WordDocument
        source = WordDocument(BytesIO(data))
        blocks = [p.text.strip() for p in source.paragraphs if p.text.strip()]
        for table_index, table in enumerate(source.tables, start=1):
            rows = [" | ".join(cell.text.strip() for cell in row.cells) for row in table.rows]
            if rows:
                blocks.append(f"Table {table_index}\n" + "\n".join(rows))
        return [Document(text="\n\n".join(blocks), metadata={"content_type": "text"})] if blocks else []

    if suffix in {".xlsx", ".xlsm"}:
        from openpyxl import load_workbook
        workbook = load_workbook(BytesIO(data), read_only=True, data_only=True)
        records = []
        for sheet in workbook.worksheets:
            rows = []
            for row in sheet.iter_rows(values_only=True):
                values = ["" if value is None else str(value) for value in row]
                if any(value.strip() for value in values):
                    rows.append(" | ".join(values))
            if rows:
                records.append(Document(
                    text=f"Sheet: {sheet.title}\n" + "\n".join(rows),
                    metadata={"content_type": "text", "section_label": sheet.title},
                ))
        workbook.close()
        return records

    if suffix == ".pptx":
        from pptx import Presentation
        presentation = Presentation(BytesIO(data))
        records = []
        for slide_number, slide in enumerate(presentation.slides, start=1):
            lines = []
            for shape in slide.shapes:
                if getattr(shape, "has_text_frame", False) and shape.text.strip():
                    lines.append(shape.text.strip())
                if getattr(shape, "has_table", False):
                    lines.extend(
                        " | ".join(cell.text.strip() for cell in row.cells)
                        for row in shape.table.rows
                    )
            if lines:
                records.append(Document(
                    text="\n".join(lines),
                    metadata={"content_type": "text", "page_number": slide_number, "section_label": f"slide {slide_number}"},
                ))
        return records
    return []


def extract_image_documents(file_obj: Any) -> List[Document]:
    data = _file_bytes(file_obj)
    try:
        text, confidence = ocr_image(data)
    except Exception as exc:
        raise RuntimeError(f"Could not OCR image {getattr(file_obj, 'name', '')}: {exc}") from exc
    if not text.strip():
        return []
    return [Document(text=text, metadata={
        "content_type": "image_ocr",
        "image_number": 1,
        "ocr_confidence": round(confidence, 3),
        "extraction_method": "rapidocr_ppocrv6",
    })]


def extract_non_pdf_documents(file_obj: Any) -> List[Document]:
    """Extract text from supported text, office, and image files for indexing."""
    name = os.path.basename(str(getattr(file_obj, "name", "upload.txt")))
    suffix = os.path.splitext(name)[1].lower()
    if suffix in IMAGE_SUFFIXES:
        return extract_image_documents(file_obj)
    data = _file_bytes(file_obj)
    if suffix in TEXT_SUFFIXES:
        text = _read_text_file(data, suffix)
        return [Document(text=text, metadata={"content_type": "text"})] if text else []
    if suffix in OFFICE_SUFFIXES:
        try:
            return _extract_office(data, suffix)
        except ImportError as exc:
            raise RuntimeError(
                f"Reading {suffix} files needs the optional Office extraction dependencies."
            ) from exc
    return []


def _split_text_record(text: str, limit: int = 1800, overlap: int = 120) -> List[str]:
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    if len(text) <= limit:
        return [text] if text else []
    output = []
    start = 0
    while start < len(text):
        end = min(start + limit, len(text))
        if end < len(text):
            boundary = text.rfind("\n", start + limit // 2, end)
            if boundary > start:
                end = boundary
        output.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(start + 1, end - overlap)
    return [part for part in output if part]


def _extract_chat_pdf(
    data: bytes, filename: str, warnings: List[str] | None = None
) -> List[Dict[str, Any]]:
    """Fast, request-only PDF extraction with OCR for placed images/scans."""
    try:
        import fitz
    except ImportError:
        from pypdf import PdfReader
        if warnings is not None:
            warnings.append(
                f"{filename}: PyMuPDF is unavailable; using PDF text layer only, so scanned pages and embedded images were skipped."
            )
        reader = PdfReader(BytesIO(data))
        return [
            {"file_name": filename, "page_number": page_no, "content_type": "text", "text": text.strip()}
            for page_no, page in enumerate(reader.pages, start=1)
            if (text := (page.extract_text() or "").strip())
        ]

    pdf = fitz.open(stream=data, filetype="pdf")
    records: List[Dict[str, Any]] = []
    for page_number, page in enumerate(pdf, start=1):
        native_text = page.get_text("text").strip()
        if native_text:
            for part in _split_text_record(native_text):
                records.append({"file_name": filename, "page_number": page_number, "content_type": "text", "text": part})

        seen_xrefs = set()
        page_ocr_text: List[str] = []
        image_number = 0
        for image_info in page.get_images(full=True):
            xref = image_info[0]
            width, height = int(image_info[2]), int(image_info[3])
            if not xref or xref in seen_xrefs or width * height < 2500:
                continue
            seen_xrefs.add(xref)
            try:
                image_data = pdf.extract_image(xref).get("image")
                if not image_data:
                    continue
                text, confidence = ocr_image(image_data)
                if text.strip() and not _is_duplicate_text(text, native_text + "\n" + "\n".join(page_ocr_text)):
                    image_number += 1
                    page_ocr_text.append(text)
                    for part in _split_text_record(text):
                        records.append({
                            "file_name": filename,
                            "page_number": page_number,
                            "content_type": "image_ocr",
                            "image_number": image_number,
                            "extraction_method": "rapidocr_ppocrv6",
                            "ocr_confidence": round(confidence, 3),
                            "text": part,
                        })
            except Exception as exc:
                if warnings is not None:
                    warning = f"{filename}, page {page_number}: embedded-image OCR skipped ({exc})"
                    if warning not in warnings:
                        warnings.append(warning)



        if len(re.sub(r"\s", "", native_text)) < 40:
            pix = page.get_pixmap(matrix=fitz.Matrix(1.35, 1.35), alpha=False)
            try:
                text, confidence = ocr_image(pix.tobytes("png"))
                if text.strip() and not _is_duplicate_text(text, native_text + "\n" + "\n".join(page_ocr_text)):
                    for part in _split_text_record(text):
                        records.append({
                            "file_name": filename,
                            "page_number": page_number,
                            "content_type": "image_ocr",
                            "extraction_method": "rapidocr_ppocrv6",
                            "ocr_confidence": round(confidence, 3),
                            "text": part,
                        })
            except Exception as exc:
                if warnings is not None:
                    warning = f"{filename}, page {page_number}: scanned-page OCR skipped ({exc})"
                    if warning not in warnings:
                        warnings.append(warning)
    pdf.close()
    return records


def _is_duplicate_text(candidate: str, existing: str) -> bool:
    normalize = lambda value: re.sub(r"[^\w]+", " ", value.casefold()).strip()
    left, right = normalize(candidate), normalize(existing)
    if not left or not right:
        return False
    if left in right or right in left:
        return True
    words = set(left.split())
    return bool(words) and len(words & set(right.split())) / len(words) >= 0.82


_STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "how",
    "in", "is", "it", "of", "on", "or", "that", "the", "this", "to", "was",
    "were", "what", "when", "where", "which", "who", "why", "with", "you",
}


def _tokens(text: str) -> List[str]:
    return re.findall(r"[\w$%.-]+", text.casefold())


def _bm25_scores(records: Sequence[Dict[str, Any]], query: str) -> List[float]:
    """Small in-memory BM25 ranker; it never creates or changes the system index."""
    query_terms = [term for term in _tokens(query) if term not in _STOP_WORDS]
    if not query_terms:
        return [0.0] * len(records)
    document_terms = [_tokens(str(record.get("text", ""))) for record in records]
    average_length = sum(map(len, document_terms)) / max(len(document_terms), 1)
    document_frequency: Dict[str, int] = {}
    for terms in document_terms:
        for term in set(terms):
            document_frequency[term] = document_frequency.get(term, 0) + 1
    query_phrase = " ".join(query_terms)
    scores = []
    for record, terms in zip(records, document_terms):
        frequencies: Dict[str, int] = {}
        for term in terms:
            frequencies[term] = frequencies.get(term, 0) + 1
        length_norm = 1.2 * (1 - 0.75 + 0.75 * len(terms) / max(average_length, 1))
        score = 0.0
        for term in set(query_terms):
            frequency = frequencies.get(term, 0)
            if not frequency:
                continue
            df = document_frequency.get(term, 0)
            inverse_frequency = math.log(1 + (len(records) - df + 0.5) / (df + 0.5))
            score += inverse_frequency * frequency * 2.2 / (frequency + length_norm)
        text = " ".join(_tokens(str(record.get("text", ""))))
        if query_phrase and len(query_terms) > 1 and query_phrase in text:
            score += 1.5

        for term in set(query_terms):
            if re.search(r"\d|[$%]", term) and frequencies.get(term, 0):
                score += 0.35
        scores.append(score)
    return scores


def select_temporary_context(
    chunks: Sequence[Dict[str, Any]], token_budget: int, *, chars_per_token: int = 4
) -> List[Dict[str, Any]]:
    """Fit the strongest request-only chunks into an estimated prompt budget."""
    if token_budget <= 0 or not chunks:
        return []
    budget = int(token_budget * chars_per_token)
    ranked = sorted(
        enumerate(chunks),
        key=lambda pair: (float(pair[1].get("_bm25_score", 0.0)), -pair[0]),
        reverse=True,
    )
    chosen: List[Tuple[int, Dict[str, Any]]] = []
    chosen_indices = set()
    files = set()


    for index, chunk in ranked:
        filename = str(chunk.get("file_name", ""))
        if filename not in files:
            files.add(filename)
            chosen.append((index, chunk))
            chosen_indices.add(index)
    for index, chunk in ranked:
        if index not in chosen_indices:
            chosen.append((index, chunk))
    output = []
    for _index, chunk in chosen:
        text = str(chunk.get("text", "")).strip()
        if not text or budget <= 0:
            continue
        if len(text) > budget:
            clipped = text[:budget].rsplit(" ", 1)[0].strip()
            if len(clipped) < 120:
                continue
            chunk = {**chunk, "text": clipped}
            text = clipped


        output.append({key: value for key, value in chunk.items() if not key.startswith("_")})
        budget -= len(text)
    output.sort(key=lambda chunk: (
        str(chunk.get("file_name", "")),
        int(chunk.get("page_number") or 0),
        int(chunk.get("_source_order", 0)),
    ))
    return output


def extract_chat_attachment_chunks(
    files: Sequence[Any], query: str, *, max_chars: int = 48000, max_chunks: int = 32
) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Extract and select temporary attachment context; never writes files/index data."""
    records: List[Dict[str, Any]] = []
    filenames: List[str] = []
    errors: List[str] = []
    for file_obj in files:
        filename = os.path.basename(str(getattr(file_obj, "name", "attachment")))
        suffix = os.path.splitext(filename)[1].lower()
        if suffix not in SUPPORTED_SUFFIXES:
            errors.append(f"{filename}: unsupported file type")
            continue
        filenames.append(filename)
        try:
            data = _file_bytes(file_obj)
            if suffix == ".pdf":
                pdf_warnings: List[str] = []
                extracted = _extract_chat_pdf(data, filename, pdf_warnings)
                errors.extend(pdf_warnings)
            elif suffix in IMAGE_SUFFIXES:
                text, confidence = ocr_image(data)
                extracted = [{
                    "file_name": filename, "content_type": "image_ocr", "image_number": 1,
                    "extraction_method": "rapidocr_ppocrv6", "ocr_confidence": round(confidence, 3), "text": text,
                }] if text.strip() else []
            else:
                holder = BytesIO(data)
                holder.name = filename
                docs = extract_non_pdf_documents(holder)
                extracted = []
                for doc in docs:
                    for part in _split_text_record(doc.text):
                        extracted.append({
                            "file_name": filename,
                            "content_type": (doc.metadata or {}).get("content_type", "text"),
                            "page_number": (doc.metadata or {}).get("page_number"),
                            "section_label": (doc.metadata or {}).get("section_label"),
                            "text": part,
                        })
            records.extend(extracted)
            if not extracted:
                errors.append(f"{filename}: no readable text found")
        except Exception as exc:
            errors.append(f"{filename}: {exc}")

    scores = _bm25_scores(records, query)
    for index, record in enumerate(records):
        record["_bm25_score"] = scores[index]
        record["_source_order"] = index
    ranked = sorted(enumerate(records), key=lambda pair: (scores[pair[0]], -pair[0]), reverse=True)


    selected_indices = []
    selected_files = set()
    for index, record in ranked:
        filename = record.get("file_name")
        if filename not in selected_files:
            selected_indices.append(index)
            selected_files.add(filename)
            if len(selected_indices) >= max_chunks:
                break
    for index, _record in ranked:
        if index not in selected_indices and len(selected_indices) < max_chunks:
            selected_indices.append(index)
    chosen = sorted(((index, records[index]) for index in selected_indices), key=lambda pair: pair[0])
    bounded: List[Dict[str, Any]] = []
    remaining = max_chars
    for _record_index, record in chosen:
        text = str(record.get("text", ""))
        if remaining <= 0:
            break
        if len(text) > remaining:
            text = text[:remaining].rsplit(" ", 1)[0]
            record = {**record, "text": text}
        if text.strip():
            bounded.append(record)
            remaining -= len(text)
    if len(records) > len(bounded) and bounded:
        errors.append(f"Using {len(bounded)} relevant passages from {len(records)} extracted passages.")
    return bounded, errors
