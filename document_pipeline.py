import base64
import hashlib
import json
import os
import re
import sqlite3
import threading
import time
import unicodedata
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import chromadb
import streamlit as st
from llama_index.core import Document, PromptTemplate, Settings, VectorStoreIndex
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.ollama import Ollama
from llama_index.vector_stores.chroma import ChromaVectorStore

import financial_retrieval

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
if os.path.exists(os.path.expanduser("~/.cache/huggingface/hub/models--BAAI--bge-small-en-v1.5")):
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

from config import (
    BASE_DIR,
    CHROMA_CANDIDATE_PATHS,
    CHROMA_PATH,
    DATA_DIR,
    DB_PATH,
    FILINGS_DIR,
    get_chroma_path,
)
from file_extractors import (
    IMAGE_SUFFIXES as SUPPORTED_IMAGE_SUFFIXES,
    OFFICE_SUFFIXES,
    SUPPORTED_SUFFIXES as SUPPORTED_DOCUMENT_SUFFIXES,
    extract_image_documents,
    extract_non_pdf_documents,
    ocr_image,
)
from prompts import (
    FINANCIAL_AUDITOR_TEMPLATE,
    STREAMING_SYSTEM_PROMPT_TEMPLATE,
)


CHATBOT_COLLECTION_NAME = "apple_financials_chat_clean"
INDEX_LOCK = threading.Lock()
SOURCE_ARCHIVE_DIR = os.path.join(DATA_DIR, "indexed_sources")
PENDING_FILES_TABLE = "pending_knowledge_files"
INDEX_METADATA_VERSION = 3  # 3: layout extraction, table-year binding, sections, clean embed metadata


def _ensure_pending_files_table() -> None:
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            f"CREATE TABLE IF NOT EXISTS {PENDING_FILES_TABLE} ("
            "file_name TEXT PRIMARY KEY, file_sha256 TEXT NOT NULL, "
            "archive_path TEXT NOT NULL, uploaded_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)"
        )


def get_pending_knowledge_files() -> Dict[str, Dict[str, str]]:
    """List durable uploaded copies waiting for a manual index operation."""
    _ensure_pending_files_table()
    with sqlite3.connect(DB_PATH) as conn:
        rows = conn.execute(
            f"SELECT file_name, file_sha256, archive_path FROM {PENDING_FILES_TABLE} ORDER BY uploaded_at, file_name"
        ).fetchall()
    return {name: {"sha256": digest, "archive_path": path} for name, digest, path in rows}


def _register_pending_file(filename: str, digest: str, archive_path: str) -> None:
    _ensure_pending_files_table()
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            f"INSERT OR REPLACE INTO {PENDING_FILES_TABLE} (file_name, file_sha256, archive_path) VALUES (?, ?, ?)",
            (filename, digest, archive_path),
        )


def _remove_pending_file(filename: str) -> None:
    _ensure_pending_files_table()
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(f"DELETE FROM {PENDING_FILES_TABLE} WHERE file_name = ?", (filename,))


def _store_source_bytes(data: bytes, digest: str) -> str:
    """Keep one immutable, content-addressed copy of each indexed source."""
    if not data or not digest:
        raise ValueError("Cannot archive an empty source file.")
    os.makedirs(SOURCE_ARCHIVE_DIR, exist_ok=True)
    target = os.path.join(SOURCE_ARCHIVE_DIR, digest[:2], f"{digest}.blob")
    os.makedirs(os.path.dirname(target), exist_ok=True)
    if os.path.isfile(target):
        with open(target, "rb") as existing:
            if hashlib.sha256(existing.read()).hexdigest() == digest:
                return os.path.relpath(target, BASE_DIR)
    temporary = f"{target}.{threading.get_ident()}.tmp"
    with open(temporary, "wb") as archive_file:
        archive_file.write(data)
        archive_file.flush()
        os.fsync(archive_file.fileno())
    os.replace(temporary, target)
    return os.path.relpath(target, BASE_DIR)


def _resolve_archived_source(relative_path: str) -> Optional[str]:
    if not relative_path:
        return None
    target = os.path.abspath(os.path.join(BASE_DIR, relative_path))
    archive_root = os.path.abspath(SOURCE_ARCHIVE_DIR)
    try:
        if os.path.commonpath([target, archive_root]) != archive_root:
            return None
    except ValueError:
        return None
    return target if os.path.isfile(target) else None


def _archive_paths_from_metadata(metadata: Dict[str, Any]) -> Dict[str, str]:
    try:
        paths = json.loads(metadata.get("source_archive_paths_json", "{}"))
    except (TypeError, ValueError):
        paths = {}
    return paths if isinstance(paths, dict) else {}


def _cleanup_unreferenced_archives(collection: Any, paths: Set[str]) -> None:
    if not paths:
        return
    referenced = set()
    for _record_id, metadata in _iter_index_metadata(collection):
        if metadata:
            referenced.update(_archive_paths_from_metadata(metadata).values())
    try:
        referenced.update(
            item.get("archive_path", "")
            for item in get_pending_knowledge_files().values()
            if item.get("archive_path")
        )
    except Exception:


        return
    for relative_path in paths - referenced:
        path = _resolve_archived_source(relative_path)
        if path:
            try:
                os.remove(path)
            except OSError:
                pass


@st.cache_resource(show_spinner=False)
def get_chroma_client(path: Optional[str] = None) -> chromadb.PersistentClient:

    target_path = path or get_chroma_path()
    return chromadb.PersistentClient(path=target_path)


@st.cache_resource(show_spinner=False)
def get_chroma_collection(collection_name: str = "apple_financials", path: Optional[str] = None) -> Any:

    client = get_chroma_client(path)
    return client.get_or_create_collection(collection_name)


@st.cache_resource(show_spinner=False)
def get_chatbot_collection(path: Optional[str] = None) -> Any:
    'The original collection stays available to evaluation. Exact duplicates are collapsed only when text, source file, and source offsets all match.'
    client = get_chroma_client(path)
    source = client.get_or_create_collection("apple_financials")
    try:
        target = client.get_collection(CHATBOT_COLLECTION_NAME)
    except Exception:
        kwargs = {"name": CHATBOT_COLLECTION_NAME}
        if source.metadata is not None:
            kwargs["metadata"] = source.metadata
        target = client.create_collection(**kwargs)

    if target.count() == 0 and source.count() > 0:
        data = source.get(include=["documents", "metadatas", "embeddings"])
        seen = set()
        records = []
        source_embeddings = data.get("embeddings")
        if source_embeddings is None:
            source_embeddings = []
        for record_id, document, metadata, embedding in zip(
            data.get("ids") or [],
            data.get("documents") or [],
            data.get("metadatas") or [],
            source_embeddings,
        ):
            meta = metadata or {}
            try:
                node_payload = json.loads(meta.get("_node_content", "{}"))
            except (TypeError, ValueError):
                node_payload = {}
            normalized = re.sub(r"\s+", " ", unicodedata.normalize("NFKC", document or "")).casefold().strip()


            identity = (
                hashlib.sha256(normalized.encode("utf-8")).hexdigest(),
                str(meta.get("file_name") or meta.get("filename") or ""),
                str(meta.get("start_char_idx", node_payload.get("start_char_idx", ""))),
                str(meta.get("end_char_idx", node_payload.get("end_char_idx", ""))),
            )
            if not normalized or identity in seen:
                continue
            seen.add(identity)
            records.append((record_id, document, meta, embedding))

        for offset in range(0, len(records), 400):
            batch = records[offset:offset + 400]
            target.add(
                ids=[row[0] for row in batch],
                documents=[row[1] for row in batch],
                metadatas=[row[2] for row in batch],
                embeddings=[row[3].tolist() if hasattr(row[3], "tolist") else list(row[3]) for row in batch],
            )
        print(
            f"Chatbot index initialized from apple_financials: {source.count()} source records, "
            f"{len(records)} retained records, {source.count() - len(records)} exact duplicate ingestions removed."
        )
    return target


@st.cache_data(ttl=60, show_spinner=False)
def _get_cached_default_files_summary() -> Dict[str, int]:
    try:
        coll = get_chroma_collection()
        file_counts: Dict[str, int] = {}
        for _record_id, m in _iter_index_metadata(coll):
            if m:
                for fn in _metadata_source_aliases(m):
                    file_counts[fn] = file_counts.get(fn, 0) + 1
        return dict(sorted(file_counts.items()))
    except Exception as e:
        print(f"Error fetching cached files summary: {e}")
        return {}


def invalidate_indexed_files_summary_cache() -> None:
    try:
        _get_cached_default_files_summary.clear()
    except Exception:
        pass


def get_indexed_files_summary(collection: Optional[Any] = None) -> Dict[str, int]:
    if collection is None:
        return _get_cached_default_files_summary()
    try:
        file_counts: Dict[str, int] = {}
        for _record_id, m in _iter_index_metadata(collection):
            if m:
                aliases = _metadata_source_aliases(m)
                for fn in aliases:
                    file_counts[fn] = file_counts.get(fn, 0) + 1
        return dict(sorted(file_counts.items()))
    except Exception as e:
        print(f"Error fetching indexed files summary: {e}")
        return {}


def delete_document_from_index(filename: str, collection: Optional[Any] = None) -> bool:
    try:
        coll = collection or get_chatbot_collection()
        pending = get_pending_knowledge_files().get(filename)
        if pending:
            _remove_pending_file(filename)
            _cleanup_unreferenced_archives(coll, {pending.get("archive_path", "")})
        _remove_file_alias(coll, filename)
        invalidate_indexed_files_summary_cache()
        return True
    except Exception as e:
        print(f"Error deleting document '{filename}': {e}")
        return False


def _metadata_source_aliases(metadata: Dict[str, Any]) -> List[str]:
    """Read indexed filenames, including records created before alias support."""
    raw = metadata.get("source_aliases_json")
    if raw:
        try:
            aliases = json.loads(raw) if isinstance(raw, str) else raw
            if not isinstance(aliases, (list, tuple, set)):
                aliases = []
            cleaned = list(dict.fromkeys(str(value) for value in aliases if value))
            if cleaned:
                return cleaned
        except (TypeError, ValueError):
            pass
    name = metadata.get("file_name") or metadata.get("filename")
    return [str(name)] if name else []


def _iter_index_metadata(collection: Any, batch_size: int = 1000):
    """Stream Chroma metadata in bounded pages for large collections."""
    offset = 0
    while True:
        batch = collection.get(limit=batch_size, offset=offset, include=["metadatas"])
        ids = batch.get("ids") or []
        metadatas = batch.get("metadatas") or []
        if not ids:
            break
        yield from zip(ids, metadatas)
        offset += len(ids)
        if len(ids) < batch_size:
            break


def get_indexed_file_alias_map(collection: Optional[Any] = None) -> Dict[str, str]:
    """Map every visible filename to the canonical Chroma filename."""
    coll = collection or get_chatbot_collection()
    aliases: Dict[str, str] = {}
    for _record_id, metadata in _iter_index_metadata(coll):
        if not metadata:
            continue
        canonical = str(metadata.get("file_name") or metadata.get("filename") or "")
        if canonical:
            for alias in _metadata_source_aliases(metadata):
                aliases[alias] = canonical
    return aliases


def _document_fingerprint(pages: List[Document], chunk_size: int, mode: str) -> str:
    """Stable identity for equivalent extracted content and index settings."""
    digest = hashlib.sha256()
    digest.update(f"{mode}|chunk={int(chunk_size)}|overlap=50|metadata={INDEX_METADATA_VERSION}\n".encode("utf-8"))
    for page in pages:
        text = re.sub(r"\s+", " ", unicodedata.normalize("NFKC", page.text or "")).strip().casefold()
        if not text:
            continue
        metadata = page.metadata or {}
        digest.update(
            f"{metadata.get('page_number', 0)}|{metadata.get('content_type', 'text')}|{text}\n".encode("utf-8")
        )
    return digest.hexdigest()


def _index_config_fingerprint(chunk_size: int, mode: str) -> str:
    return hashlib.sha256(
        f"{mode}|chunk={int(chunk_size)}|overlap=50|metadata={INDEX_METADATA_VERSION}".encode("utf-8")
    ).hexdigest()


def _infer_document_metadata(pages: List[Document]) -> Dict[str, str]:
    """Infer stable issuer and fiscal-period metadata from the full extracted text.

    This deliberately ignores filenames. A period is saved only when the body
    explicitly identifies a fiscal year or reporting year-end, avoiding guesses
    from incidental years in comparative tables or dates elsewhere in a filing.
    """
    text = "\n".join(str(page.text or "") for page in pages)
    text = unicodedata.normalize("NFKC", text)
    if not text.strip():
        return {}

    year_scores: Dict[str, float] = {}
    fiscal_patterns = (
        (re.compile(r"\bfiscal\s+year(?:\s+ended|\s+ending)?\b.{0,100}?\b((?:19|20)\d{2})\b", re.I | re.S), 12.0),
        (re.compile(r"\bFY\s*[-:]?\s*((?:19|20)\d{2})\b", re.I), 10.0),
        (re.compile(r"\b(?:for\s+the\s+)?year\s+ended\b.{0,100}?\b((?:19|20)\d{2})\b", re.I | re.S), 9.0),
        (re.compile(r"\breporting\s+period\b.{0,80}?\b((?:19|20)\d{2})\b", re.I | re.S), 8.0),
    )
    for pattern, base_score in fiscal_patterns:
        for match in pattern.finditer(text):
            year = match.group(1)


            year_scores[year] = year_scores.get(year, 0.0) + base_score

    inferred_year = ""
    if year_scores:
        ranked_years = sorted(year_scores.items(), key=lambda pair: (-pair[1], pair[0]))
        best_year, best_score = ranked_years[0]
        runner_up = ranked_years[1][1] if len(ranked_years) > 1 else 0.0
        if best_score >= 8.0 and best_score - runner_up >= 2.0:
            inferred_year = best_year



    legal_entity = re.compile(
        r"\b((?:The\s+)?[A-Z][A-Za-z0-9&.'’,-]*(?:\s+[A-Z][A-Za-z0-9&.'’,-]*){0,5}\s+"
        r"(?:Inc\.?|Incorporated|Corporation|Corp\.?|Company|Co\.?|Limited|Ltd\.?|PLC|LLC|L\.P\.?|N\.V\.?|S\.A\.?))\b"
    )
    company_counts: Dict[str, int] = {}
    for match in legal_entity.finditer(text):
        name = re.sub(r"\s+", " ", match.group(1)).strip(" ,.;")
        if name.casefold() in {"the company", "company"}:
            continue
        key = name.casefold()
        company_counts[key] = company_counts.get(key, 0) + 1
    company_name = ""
    if company_counts:
        company_name = min(
            company_counts,
            key=lambda name: (-company_counts[name], name),
        )
        company_name = next(
            match.group(1).strip(" ,.;")
            for match in legal_entity.finditer(text)
            if match.group(1).casefold() == company_name
        )

    result = {}
    if inferred_year:
        result["fiscal_year"] = inferred_year
    if company_name:
        result["company_name"] = company_name
    return result


def _add_file_alias(
    collection: Any,
    fingerprint: str,
    filename: str,
    *,
    file_hash: str = "",
    archive_path: str = "",
) -> bool:
    """Attach a duplicate filename to existing chunks without re-embedding."""
    data = collection.get(where={"document_fingerprint": fingerprint}, include=["metadatas"])
    ids = data.get("ids") or []
    metadatas = data.get("metadatas") or []
    if not ids:
        return False
    old_metadata = [dict(metadata or {}) for metadata in metadatas]
    updated_metadata: List[Dict[str, Any]] = []
    try:
        for record_id, original_metadata in zip(ids, old_metadata):
            metadata = dict(original_metadata)
            aliases = _metadata_source_aliases(metadata)
            if filename not in aliases:
                aliases.append(filename)
            metadata["source_aliases_json"] = json.dumps(aliases, ensure_ascii=False)
            try:
                file_hashes = json.loads(metadata.get("source_file_hashes_json", "{}"))
            except (TypeError, ValueError):
                file_hashes = {}
            if not isinstance(file_hashes, dict):
                file_hashes = {}
            if not file_hashes and metadata.get("file_sha256") and metadata.get("file_name"):
                file_hashes[str(metadata["file_name"])] = str(metadata["file_sha256"])
            if file_hash:
                file_hashes[filename] = file_hash
            metadata["source_file_hashes_json"] = json.dumps(file_hashes, ensure_ascii=False)
            archive_paths = _archive_paths_from_metadata(metadata)
            if archive_path:
                for alias in aliases:
                    archive_paths.setdefault(alias, archive_path)
            metadata["source_archive_paths_json"] = json.dumps(archive_paths, ensure_ascii=False)
            updated_metadata.append(metadata)
        collection.update(ids=ids, metadatas=updated_metadata)
    except Exception:
        try:
            collection.update(ids=ids, metadatas=old_metadata)
        except Exception:
            pass
        raise
    return True


def _remove_file_alias(
    collection: Any,
    filename: str,
    *,
    keep_fingerprint: Optional[str] = None,
    known_canonical: bool = False,
) -> None:
    """Detach a filename, deleting chunks only when no source alias remains.

    The affected records are backed up and restored if a Chroma mutation fails,
    so removing one duplicate cannot strand the other aliases.
    """
    direct = collection.get(where={"file_name": filename}, include=["metadatas"])
    direct_ids = direct.get("ids") or []
    direct_meta = direct.get("metadatas") or []


    simple_owner = (not keep_fingerprint or known_canonical) and bool(direct_ids) and all(
        _metadata_source_aliases(metadata or {}) == [filename]
        for metadata in direct_meta
    )
    if simple_owner:
        candidate_ids = direct_ids
    else:
        candidate_ids = [
            record_id for record_id, metadata in _iter_index_metadata(collection)
            if metadata and filename in _metadata_source_aliases(metadata)
        ]
    if not candidate_ids:
        return
    data = collection.get(ids=candidate_ids, include=["documents", "metadatas", "embeddings"])
    ids = data.get("ids") or []
    documents = data.get("documents") or []
    metadatas = data.get("metadatas") or []
    embeddings = data.get("embeddings")
    updates: List[Tuple[str, str, Dict[str, Any], Optional[Any]]] = []
    deletes: List[str] = []
    archive_paths_to_cleanup: Set[str] = set()
    for index, metadata in enumerate(metadatas):
        metadata = dict(metadata or {})
        if filename not in _metadata_source_aliases(metadata):
            continue
        fingerprint = str(metadata.get("document_fingerprint") or "")
        if keep_fingerprint and fingerprint == keep_fingerprint:
            continue
        remaining = [alias for alias in _metadata_source_aliases(metadata) if alias != filename]
        archive_paths_to_cleanup.update(_archive_paths_from_metadata(metadata).values())
        embedding = embeddings[index] if embeddings is not None else None
        row = (ids[index], documents[index] if index < len(documents) else "", metadata, embedding)
        updates.append(row)
        if not remaining:
            deletes.append(ids[index])
            continue
    try:
        metadata_updates = []
        metadata_update_ids = []
        for row in updates:
            row_metadata = dict(row[2])
            remaining = [alias for alias in _metadata_source_aliases(row_metadata) if alias != filename]
            if remaining:
                row_metadata["source_aliases_json"] = json.dumps(remaining, ensure_ascii=False)
                try:
                    file_hashes = json.loads(row_metadata.get("source_file_hashes_json", "{}"))
                except (TypeError, ValueError):
                    file_hashes = {}
                if not isinstance(file_hashes, dict):
                    file_hashes = {}
                file_hashes.pop(filename, None)
                row_metadata["source_file_hashes_json"] = json.dumps(file_hashes, ensure_ascii=False)
                if str(row_metadata.get("file_name") or "") == filename:
                    replacement = remaining[0]
                    row_metadata["file_name"] = replacement
                    if "filename" in row_metadata:
                        row_metadata["filename"] = replacement
                    replacement_hash = file_hashes.get(replacement)
                    if replacement_hash:
                        row_metadata["file_sha256"] = replacement_hash
                archive_paths = _archive_paths_from_metadata(row_metadata)
                archive_paths.pop(filename, None)
                row_metadata["source_archive_paths_json"] = json.dumps(archive_paths, ensure_ascii=False)
                metadata_update_ids.append(row[0])
                metadata_updates.append(row_metadata)
        if metadata_update_ids:
            collection.update(ids=metadata_update_ids, metadatas=metadata_updates)
        if deletes:
            collection.delete(ids=deletes)
        _cleanup_unreferenced_archives(collection, archive_paths_to_cleanup)
    except Exception:

        if updates:
            restore = [row for row in updates if row[3] is not None]
            if restore:
                collection.upsert(
                    ids=[row[0] for row in restore],
                    documents=[row[1] for row in restore],
                    metadatas=[row[2] for row in restore],
                    embeddings=[row[3].tolist() if hasattr(row[3], "tolist") else list(row[3]) for row in restore],
                )
        raise


@st.cache_resource(show_spinner=False)
def get_shared_embedding_model(model_name: str = "BAAI/bge-small-en-v1.5") -> HuggingFaceEmbedding:

    # CPU on purpose (thesis, ch. 7): on Apple Silicon the GPU backend competes with the
    # Ollama model for the same GPU and memory, which made a 20 ms query embedding take
    # seconds while an answer was being generated.
    return HuggingFaceEmbedding(model_name=model_name, device="cpu")


def patch_ollama_for_thinking() -> None:

    orig_stream_chat = Ollama.stream_chat
    if not hasattr(Ollama, "_patched_for_thinking"):
        def patched_stream_chat(self, messages, **kwargs):
            chat_gen = orig_stream_chat.__get__(self, Ollama)(messages, **kwargs)

            def thinking_generator():
                in_think = False
                for resp in chat_gen:
                    thinking_delta = resp.additional_kwargs.get("thinking_delta") if resp.additional_kwargs else None
                    if thinking_delta:
                        if not in_think:
                            resp.delta = "<think>\n" + thinking_delta
                            in_think = True
                        else:
                            resp.delta = thinking_delta
                    else:
                        if in_think:
                            resp.delta = "\n</think>\n\n" + (resp.delta or "")
                            in_think = False
                    yield resp
            return thinking_generator()

        setattr(Ollama, "stream_chat", patched_stream_chat)
        setattr(Ollama, "_patched_for_thinking", True)


@st.cache_resource(show_spinner=False)
def load_vector_index(
    collection_name: str = CHATBOT_COLLECTION_NAME,
    path: Optional[str] = None,
) -> Tuple[VectorStoreIndex, PromptTemplate]:
    embed = get_shared_embedding_model()
    Settings.embed_model = embed
    coll = get_chroma_collection(collection_name=collection_name, path=path)
    vs = ChromaVectorStore(chroma_collection=coll)
    idx = VectorStoreIndex.from_vector_store(vs, embed_model=embed)
    tmpl = PromptTemplate(
        "You are a strict Expert Financial Auditor.\n"
        "---------------------\n{context_str}\n---------------------\n"
        "Given the context information, answer the query.\n"
        "Query: {query_str}\nAnswer: "
    )
    return idx, tmpl


@st.cache_resource(show_spinner=False)
def load_engine(
    model_name: str,
    context_window: int,
    request_timeout: float,
    enable_timeout: bool = False,
    collection_name: str = CHATBOT_COLLECTION_NAME,
    path: Optional[str] = None,
    num_predict: Optional[int] = None,
) -> Tuple[VectorStoreIndex, PromptTemplate]:
    idx, tmpl = load_vector_index(collection_name=collection_name, path=path)
    actual_timeout = float(request_timeout) if (enable_timeout and request_timeout > 0) else 86400.0
    patch_ollama_for_thinking()
    from config import MODEL_REGISTRY
    m_meta = MODEL_REGISTRY.get(model_name, {})
    predict = int(num_predict) if num_predict is not None else int(m_meta.get("num_predict", 1024))
    Settings.llm = Ollama(
        model=model_name,
        request_timeout=actual_timeout,
        temperature=0.0,
        context_window=context_window,
        additional_kwargs={"num_predict": predict},
    )
    return idx, tmpl


def show_custom_toast(placeholder: Any, message: str, status: str = "indexing", delay: float = 0.0) -> None:

    styles = {
        "indexing": {
            "border": "#3b82f6",
            "bg": "rgba(30, 58, 138, 0.45)",
            "text": "#93c5fd",
            "badge_bg": "#1d4ed8",
            "badge_color": "#eff6ff",
            "badge_text": "INDEXING"
        },
        "success": {
            "border": "#10b981",
            "bg": "rgba(6, 78, 59, 0.45)",
            "text": "#6ee7b7",
            "badge_bg": "#047857",
            "badge_color": "#ecfdf5",
            "badge_text": "DONE"
        },
        "skip": {
            "border": "#f59e0b",
            "bg": "rgba(120, 53, 15, 0.45)",
            "text": "#fcd34d",
            "badge_bg": "#b45309",
            "badge_color": "#fffbeb",
            "badge_text": "EXISTS"
        },
        "error": {
            "border": "#ef4444",
            "bg": "rgba(127, 29, 29, 0.45)",
            "text": "#fca5a5",
            "badge_bg": "#b91c1c",
            "badge_color": "#fef2f2",
            "badge_text": "ERROR"
        }
    }
    st_style = styles.get(status, styles["indexing"])

    html = f"""
    <div style="
        display: flex;
        align-items: center;
        gap: 8px;
        background: {st_style['bg']};
        border-left: 3px solid {st_style['border']};
        color: {st_style['text']};
        padding: 6px 10px;
        border-radius: 4px;
        font-family: 'AHG', 'Segoe UI', sans-serif;
        font-size: 11.5px;
        margin-bottom: 8px;
        box-shadow: 0 4px 12px rgba(0,0,0,0.25);
    ">
        <span style="
            background: {st_style['badge_bg']};
            color: {st_style['badge_color']};
            font-size: 9px;
            font-weight: 700;
            padding: 2px 7px;
            border-radius: 6px;
            flex-shrink: 0;
        ">{st_style['badge_text']}</span>
        <div style="flex-grow: 1; line-height: 1.35; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;">
            {message}
        </div>
    </div>
    """
    placeholder.markdown(html, unsafe_allow_html=True)
    if delay > 0:
        time.sleep(delay)


def _extract_pdf_pages(file_obj: Any) -> List[Document]:
    """Extract native PDF text page-by-page, keeping page provenance."""
    pdf_bytes = file_obj.getvalue() if hasattr(file_obj, "getvalue") else file_obj.read()
    pages = []
    for page_number, text in enumerate(financial_retrieval.extract_pdf_page_texts(pdf_bytes), start=1):
        if text:
            pages.append(Document(text=text, metadata={
                "page_number": page_number,
                "content_type": "text",
                "extraction_method": "pypdf_layout",
            }))
    return pages


def process_and_index_files(
    files: List[Any],
    idx: Optional[VectorStoreIndex] = None,
    collection: Optional[Any] = None,
    chunk_size: int = 512,
    reindex_existing: bool = False,
    progress_callback: Optional[Callable[[int, int, str, str], None]] = None,
) -> Tuple[List[str], List[str], List[str]]:

    if not files:
        return [], [], []

    toast_placeholder = st.empty() if progress_callback is None else None

    def notify(message: str, status: str = "indexing", delay: float = 0.0) -> None:


        if toast_placeholder is not None:
            show_custom_toast(toast_placeholder, message, status, delay=delay)

    supported_files = [
        f for f in files
        if os.path.splitext(getattr(f, "name", ""))[1].lower() in SUPPORTED_DOCUMENT_SUFFIXES
    ]
    supported_ids = {id(file_obj) for file_obj in supported_files}
    unsupported_files = [getattr(f, "name", "unknown") for f in files if id(f) not in supported_ids]

    if unsupported_files:
        notify(f"Ignored unsupported files: {', '.join(unsupported_files)}", "error", delay=1.0)

    if not supported_files:
        if toast_placeholder is not None:
            toast_placeholder.empty()
        return [], [], unsupported_files

    existing_files: Set[str] = set()
    known_file_fingerprints: Dict[str, str] = {}
    known_archive_paths: Dict[str, str] = {}
    known_config_by_hash: Dict[str, str] = {}
    known_aliases_by_hash: Dict[str, Set[str]] = {}
    try:
        coll = collection or (
            idx.vector_store.client if idx is not None else get_chatbot_collection()
        )
        alias_map: Dict[str, str] = {}
        for _record_id, m in _iter_index_metadata(coll):
            if m:
                canonical = str(m.get("file_name") or m.get("filename") or "")
                for alias in _metadata_source_aliases(m):
                    alias_map[alias] = canonical or alias
                file_hash = str(m.get("file_sha256") or "")
                doc_fingerprint = str(m.get("document_fingerprint") or "")
                config_fingerprint = str(m.get("index_config_fingerprint") or "")
                if file_hash and doc_fingerprint:
                    known_file_fingerprints.setdefault(file_hash, doc_fingerprint)
                if file_hash and config_fingerprint:
                    known_config_by_hash.setdefault(file_hash, config_fingerprint)
                if file_hash and canonical:
                    known_aliases_by_hash.setdefault(file_hash, set()).add(canonical)
                try:
                    alias_hashes = json.loads(m.get("source_file_hashes_json", "{}"))
                except (TypeError, ValueError):
                    alias_hashes = {}
                if not isinstance(alias_hashes, dict):
                    alias_hashes = {}
                for alias_hash in alias_hashes.values():
                    if alias_hash and doc_fingerprint:
                        known_file_fingerprints.setdefault(str(alias_hash), doc_fingerprint)
                    if alias_hash and config_fingerprint:
                        known_config_by_hash.setdefault(str(alias_hash), config_fingerprint)
                for alias, alias_hash in alias_hashes.items():
                    if alias_hash:
                        known_aliases_by_hash.setdefault(str(alias_hash), set()).add(str(alias))
                for alias, archive_path in _archive_paths_from_metadata(m).items():
                    try:
                        hashes = json.loads(m.get("source_file_hashes_json", "{}"))
                    except (TypeError, ValueError):
                        hashes = {}
                    if archive_path and isinstance(hashes, dict) and hashes.get(alias):
                        known_archive_paths.setdefault(str(hashes[alias]), str(archive_path))
        existing_files.update(alias_map)
    except Exception as e:
        print(f"Error checking ChromaDB files: {e}")
        notify(
            "Could not verify the current index; no files were changed.",
            "error",
        )
        if toast_placeholder is not None:
            toast_placeholder.empty()
        return [], [], [getattr(f, "name", "unknown") for f in supported_files]

    target_idx = idx

    newly_indexed: List[str] = []
    already_indexed: List[str] = []
    failed: List[str] = []

    seen_in_batch: Set[str] = set()
    files_to_index: List[Any] = []

    for f in supported_files:
        fname = getattr(f, "name", "")
        if fname in existing_files and not reindex_existing:
            already_indexed.append(fname)
            notify(f"{fname} (already in database)", "skip")
        elif fname in seen_in_batch:
            already_indexed.append(fname)
            notify(f"{fname} (duplicate in batch)", "skip")
        else:
            seen_in_batch.add(fname)
            files_to_index.append(f)

    if files_to_index:
        for i, f in enumerate(files_to_index, start=1):
            fname = getattr(f, "name", "")
            if progress_callback:
                progress_callback(i, len(files_to_index), fname, "processing")
            notify(f"{fname} ({i}/{len(files_to_index)})...", "indexing")
            archive_path = ""
            try:
                file_bytes = f.getvalue() if hasattr(f, "getvalue") else b""
                file_hash = hashlib.sha256(file_bytes).hexdigest() if file_bytes else ""
                suffix = os.path.splitext(fname)[1].lower()
                file_mode = "text"
                file_config_fingerprint = _index_config_fingerprint(chunk_size, file_mode)
                if (
                    reindex_existing
                    and file_hash
                    and known_config_by_hash.get(file_hash) == file_config_fingerprint
                ):
                    known_fingerprint = known_file_fingerprints.get(file_hash)
                    if fname in known_aliases_by_hash.get(file_hash, set()):
                        already_indexed.append(fname)
                        if progress_callback:
                            progress_callback(i, len(files_to_index), fname, "unchanged")
                        notify(f"{fname} already uses these settings", "skip")
                        continue
                    if known_fingerprint:
                        archive_path = known_archive_paths.get(file_hash, "") or _store_source_bytes(file_bytes, file_hash)
                        with INDEX_LOCK:
                            linked = _add_file_alias(
                                coll,
                                known_fingerprint,
                                fname,
                                file_hash=file_hash,
                                archive_path=archive_path,
                            )
                            if linked:
                                _remove_file_alias(
                                    coll,
                                    fname,
                                    keep_fingerprint=known_fingerprint,
                                    known_canonical=alias_map.get(fname, fname) == fname,
                                )
                        if linked:
                            known_aliases_by_hash.setdefault(file_hash, set()).add(fname)
                            existing_files.add(fname)
                            newly_indexed.append(fname)
                            if progress_callback:
                                progress_callback(i, len(files_to_index), fname, "complete")
                            notify(f"{fname} linked to reindexed content", "success")
                            continue
                archive_path = known_archive_paths.get(file_hash, "") if file_hash else ""
                archive_path = archive_path or _store_source_bytes(file_bytes, file_hash)
                known_fingerprint = known_file_fingerprints.get(file_hash) if file_hash else None
                same_config = bool(file_hash and known_config_by_hash.get(file_hash) == file_config_fingerprint)
                if reindex_existing and not same_config:
                    known_fingerprint = None
                with INDEX_LOCK:
                    linked_existing = bool(
                        known_fingerprint and _add_file_alias(
                            coll, known_fingerprint, fname,
                            file_hash=file_hash, archive_path=archive_path,
                        )
                    )
                if linked_existing:
                    newly_indexed.append(fname)
                    existing_files.add(fname)
                    if progress_callback:
                        progress_callback(i, len(files_to_index), fname, "complete")
                    notify(f"{fname} linked to identical indexed content", "success")
                    continue

                if suffix == ".pdf":
                    pages = _extract_pdf_pages(f)
                elif suffix in SUPPORTED_IMAGE_SUFFIXES:
                    pages = extract_image_documents(f)
                else:
                    pages = extract_non_pdf_documents(f)
                if pages:
                    inferred_metadata = _infer_document_metadata(pages)
                    doc_fingerprint = _document_fingerprint(pages, chunk_size, file_mode)

                    for page_doc in pages:
                        if page_doc.metadata is None:
                            page_doc.metadata = {}
                        page_doc.metadata.update(inferred_metadata)
                        page_doc.metadata["file_name"] = fname
                        page_doc.metadata["document_fingerprint"] = doc_fingerprint
                        page_doc.metadata["index_config_fingerprint"] = file_config_fingerprint
                        page_doc.metadata["source_aliases_json"] = json.dumps([fname], ensure_ascii=False)
                        page_doc.metadata["source_file_hashes_json"] = json.dumps({fname: file_hash} if file_hash else {}, ensure_ascii=False)
                        page_doc.metadata["source_archive_paths_json"] = json.dumps({fname: archive_path} if archive_path else {}, ensure_ascii=False)
                        if file_hash:
                            page_doc.metadata["file_sha256"] = file_hash
                        page_doc.metadata["chunk_size"] = int(chunk_size)
                    financial_retrieval.detect_sections(pages)
                    # Size chunks by real text: hashes and paths stay out of embeddings and prompts.
                    financial_retrieval.prepare_nodes(pages)
                    splitter = SentenceSplitter(chunk_size=max(128, int(chunk_size)), chunk_overlap=50)
                    nodes = splitter.get_nodes_from_documents(pages)
                    financial_retrieval.prepare_nodes(nodes)
                    with INDEX_LOCK:
                        new_ids = [node.node_id for node in nodes]
                        try:
                            if target_idx is None:
                                embed = get_shared_embedding_model()
                                vs = ChromaVectorStore(chroma_collection=coll)
                                target_idx = VectorStoreIndex.from_vector_store(vs, embed_model=embed)
                            target_idx.insert_nodes(nodes)
                        except Exception:
                            coll.delete(ids=new_ids)
                            raise
                        if fname in existing_files and reindex_existing:
                            try:
                                _remove_file_alias(
                                    coll,
                                    fname,
                                    keep_fingerprint=doc_fingerprint,
                                    known_canonical=alias_map.get(fname, fname) == fname,
                                )
                            except Exception:
                                coll.delete(ids=new_ids)
                                raise
                    newly_indexed.append(fname)
                    existing_files.add(fname)
                    if file_hash:
                        known_file_fingerprints[file_hash] = doc_fingerprint
                        known_config_by_hash[file_hash] = file_config_fingerprint
                        known_aliases_by_hash[file_hash] = {fname}
                    notify(f"{fname} indexed & vectorized!", "success")
                    if progress_callback:
                        progress_callback(i, len(files_to_index), fname, "complete")
                else:
                    failed.append(fname)
                    _cleanup_unreferenced_archives(coll, {archive_path} if archive_path else set())
                    notify(f"No text found in {fname}", "error")
                    if progress_callback:
                        progress_callback(i, len(files_to_index), fname, "failed")
            except Exception as e:
                failed.append(fname)
                _cleanup_unreferenced_archives(coll, {archive_path} if archive_path else set())
                notify(f"Error: {fname} ({e})", "error")
                if progress_callback:
                    progress_callback(i, len(files_to_index), fname, "failed")

    if newly_indexed:
        invalidate_indexed_files_summary_cache()
    if toast_placeholder is not None:
        toast_placeholder.empty()
    return newly_indexed, already_indexed, failed


class _NamedFileBytes:
    """Small in-memory upload wrapper that avoids copying large file payloads."""

    def __init__(self, name: str, content: bytes):
        self.name = name
        self._content = content

    def getvalue(self) -> bytes:
        return self._content

    def read(self) -> bytes:
        return self._content


def prepare_document_uploads(
    files: List[Any], collection: Optional[Any] = None
) -> List[Any]:
    """Resolve permanent-upload names and alias byte-identical indexed files."""
    coll = collection or get_chatbot_collection()
    pending_files = get_pending_knowledge_files()
    used_names: Set[str] = set()
    indexed_name_hashes: Dict[str, str] = {}
    indexed_hash_to_name: Dict[str, str] = {}
    legacy_archive_by_name: Dict[str, str] = {}
    legacy_names: Set[str] = set()
    for pending_name, details in pending_files.items():
        used_names.add(pending_name)
        if details.get("sha256"):
            indexed_name_hashes[pending_name] = details["sha256"]
            indexed_hash_to_name.setdefault(details["sha256"], pending_name)

    try:
        for _record_id, metadata in _iter_index_metadata(coll):
            metadata = metadata or {}
            aliases = _metadata_source_aliases(metadata)
            used_names.update(aliases)
            canonical = str(metadata.get("file_name") or metadata.get("filename") or "")
            try:
                hashes = json.loads(metadata.get("source_file_hashes_json", "{}"))
            except (TypeError, ValueError):
                hashes = {}
            if not isinstance(hashes, dict):
                hashes = {}
            if metadata.get("file_sha256") and canonical:
                hashes.setdefault(canonical, metadata["file_sha256"])
            for alias, digest in hashes.items():
                if digest:
                    indexed_hash_to_name.setdefault(str(digest), str(alias))
                    indexed_name_hashes[str(alias)] = str(digest)
            for alias, archive_path in _archive_paths_from_metadata(metadata).items():
                if archive_path and alias in hashes:
                    legacy_archive_by_name.setdefault(str(alias), str(archive_path))
            for alias in aliases:
                if alias not in hashes:
                    legacy_names.add(alias)
    except Exception as exc:


        print(f"Could not inspect indexed files before upload: {exc}")
        return files



    for name in sorted(legacy_names):
        path = _resolve_archived_source(legacy_archive_by_name.get(name, ""))
        if not path:
            path = os.path.join(FILINGS_DIR, os.path.basename(name))
        if os.path.isfile(path):
            try:
                with open(path, "rb") as source_file:
                    digest = hashlib.sha256(source_file.read()).hexdigest()
                indexed_hash_to_name.setdefault(digest, name)
            except OSError:
                continue

    upload_rows: List[Tuple[Any, str, bytes, str]] = []
    distinct_hashes_by_name: Dict[str, Set[str]] = {}
    for file_obj in files:
        original_name = os.path.basename(str(getattr(file_obj, "name", "upload.pdf")))
        suffix = os.path.splitext(original_name)[1].lower()
        if suffix not in SUPPORTED_DOCUMENT_SUFFIXES:
            upload_rows.append((file_obj, original_name, b"", ""))
            continue
        data = file_obj.getvalue() if hasattr(file_obj, "getvalue") else b""
        if not data:
            upload_rows.append((file_obj, original_name, b"", ""))
            continue
        digest = hashlib.sha256(data).hexdigest()
        upload_rows.append((file_obj, original_name, data, digest))
        if digest not in indexed_hash_to_name:
            distinct_hashes_by_name.setdefault(original_name, set()).add(digest)

    batch_hash_to_name: Dict[str, str] = {}
    prepared: List[Any] = []
    for file_obj, original_name, data, digest in upload_rows:
        suffix = os.path.splitext(original_name)[1].lower()
        if suffix not in SUPPORTED_DOCUMENT_SUFFIXES or not data:
            prepared.append(file_obj)
            continue
        if original_name in indexed_name_hashes and indexed_name_hashes[original_name] == digest:
            prepared.append(_NamedFileBytes(original_name, data))
            continue
        if batch_hash_to_name.get(digest) == original_name:
            prepared.append(_NamedFileBytes(original_name, data))
            continue

        duplicate_name_in_batch = len(distinct_hashes_by_name.get(original_name, ())) > 1
        candidate = original_name
        stem, extension = os.path.splitext(original_name)
        suffix_number = 1 if duplicate_name_in_batch or candidate in used_names else 0
        if suffix_number:
            candidate = f"{stem} ({suffix_number}){extension}"
        while candidate in used_names:
            suffix_number = max(suffix_number, 0) + 1
            candidate = f"{stem} ({suffix_number}){extension}"
        used_names.add(candidate)
        batch_hash_to_name.setdefault(digest, candidate)
        prepared.append(_NamedFileBytes(candidate, data))

    return prepared


def save_document_uploads_for_manual_index(
    files: List[Any], collection: Optional[Any] = None
) -> Tuple[List[str], List[str], List[str]]:
    """Archive uploaded sources without adding them to the searchable index."""
    coll = collection or get_chatbot_collection()
    prepared = prepare_document_uploads(files, coll)
    indexed_hashes: Set[str] = set()
    for _record_id, metadata in _iter_index_metadata(coll):
        if not metadata:
            continue
        if metadata.get("file_sha256"):
            indexed_hashes.add(str(metadata["file_sha256"]))
        try:
            hashes = json.loads(metadata.get("source_file_hashes_json", "{}"))
        except (TypeError, ValueError):
            hashes = {}
        if isinstance(hashes, dict):
            indexed_hashes.update(str(value) for value in hashes.values() if value)

    pending = get_pending_knowledge_files()
    copied: List[str] = []
    already_available: List[str] = []
    failed: List[str] = []
    for file_obj in prepared:
        filename = os.path.basename(str(getattr(file_obj, "name", "upload")))
        try:
            data = file_obj.getvalue() if hasattr(file_obj, "getvalue") else b""
            if not data or os.path.splitext(filename)[1].lower() not in SUPPORTED_DOCUMENT_SUFFIXES:
                failed.append(filename)
                continue
            digest = hashlib.sha256(data).hexdigest()
            if digest in indexed_hashes:
                already_available.append(filename)
                continue
            if filename in pending and pending[filename].get("sha256") == digest:
                already_available.append(filename)
                continue
            archive_path = _store_source_bytes(data, digest)
            _register_pending_file(filename, digest, archive_path)
            pending[filename] = {"sha256": digest, "archive_path": archive_path}
            copied.append(filename)
        except Exception as exc:
            print(f"Could not save uploaded source {filename}: {exc}")
            failed.append(filename)
    return copied, already_available, failed


def reindex_indexed_files(
    collection: Optional[Any] = None,
    chunk_size: int = 512,
    progress_callback: Optional[Callable[[int, int, str, str], None]] = None,
) -> Tuple[List[str], List[str], List[str]]:
    """Reindex from immutable source copies, falling back to legacy filing files."""
    coll = collection or get_chatbot_collection()
    pending_files = get_pending_knowledge_files()
    archive_by_name: Dict[str, str] = {}
    hash_by_name: Dict[str, str] = {}
    indexed_names_set: Set[str] = set()
    for _record_id, metadata in _iter_index_metadata(coll):
        if not metadata:
            continue
        indexed_names_set.update(_metadata_source_aliases(metadata))
        try:
            source_hashes = json.loads(metadata.get("source_file_hashes_json", "{}"))
        except (TypeError, ValueError):
            source_hashes = {}
        for alias, archive_path in _archive_paths_from_metadata(metadata).items():
            archive_by_name.setdefault(alias, archive_path)
        if isinstance(source_hashes, dict):
            for alias, digest in source_hashes.items():
                if digest:
                    hash_by_name.setdefault(str(alias), str(digest))
    indexed_names = sorted(indexed_names_set | set(pending_files))
    for alias, details in pending_files.items():
        archive_by_name.setdefault(alias, details.get("archive_path", ""))
        hash_by_name.setdefault(alias, details.get("sha256", ""))
    available: List[Any] = []
    missing: List[str] = []
    payload_by_path: Dict[str, bytes] = {}
    for name in indexed_names:
        archive_path = _resolve_archived_source(archive_by_name.get(name, ""))
        fallback_path = os.path.join(FILINGS_DIR, os.path.basename(name))
        expected_hash = hash_by_name.get(name, "")
        path = archive_path or fallback_path
        if not os.path.isfile(path):
            missing.append(name)
            continue
        if expected_hash:
            with open(path, "rb") as source_file:
                actual_hash = hashlib.sha256(source_file.read()).hexdigest()
            if actual_hash != expected_hash:
                if path != fallback_path and os.path.isfile(fallback_path):
                    with open(fallback_path, "rb") as source_file:
                        fallback_hash = hashlib.sha256(source_file.read()).hexdigest()
                    path = fallback_path if fallback_hash == expected_hash else ""
                else:
                    path = ""
            if not path:
                missing.append(name)
                continue
        if path not in payload_by_path:
            with open(path, "rb") as source_file:
                payload_by_path[path] = source_file.read()
        available.append(_NamedFileBytes(name, payload_by_path[path]))

    newly_indexed, already_indexed, failed = process_and_index_files(
        available,
        None,
        collection=coll,
        chunk_size=chunk_size,
        reindex_existing=True,
        progress_callback=progress_callback,
    )
    successful = set(newly_indexed) | set(already_indexed)
    for name in set(pending_files) & successful:
        if name not in failed and name not in missing:
            _remove_pending_file(name)
    return newly_indexed, missing, failed


@st.cache_resource(show_spinner=False)
def _get_shared_reranker_model():
    from llama_index.core.postprocessor import SentenceTransformerRerank
    return SentenceTransformerRerank(model="BAAI/bge-reranker-base", top_n=5, device="cpu")


def load_reranker(top_k: int = 5):
    reranker = _get_shared_reranker_model()
    reranker.top_n = top_k
    return reranker


class StreamingResult:

    def __init__(self, gen, source_nodes, memory, user_msg, cancel_event=None):
        self.source_nodes = source_nodes
        self._gen = gen
        self._memory = memory
        self._user_msg = user_msg
        self._cancel_event = cancel_event

    @property
    def response_gen(self):
        full_text = ""
        cancelled = False
        for chunk in self._gen:
            if self._cancel_event is not None and self._cancel_event.is_set():
                cancelled = True
                break
            delta = chunk.delta or ""
            full_text += delta
            yield delta
        if self._memory is not None and not cancelled:
            import re
            from llama_index.core.llms import ChatMessage, MessageRole
            clean_text = re.sub(r'<think>.*?</think>', '', full_text, flags=re.DOTALL).strip()
            self._memory.put(ChatMessage(role=MessageRole.USER, content=self._user_msg))
            self._memory.put(ChatMessage(role=MessageRole.ASSISTANT, content=clean_text))


class DirectStreamChatEngine:

    def __init__(
        self,
        retriever,
        memory,
        system_prompt_template: Optional[str] = None,
        node_postprocessors=None,
        llm: Optional[Any] = None
    ):
        self._retriever = retriever
        self._memory = memory
        self._system_prompt_template = system_prompt_template or STREAMING_SYSTEM_PROMPT_TEMPLATE
        self._node_postprocessors = node_postprocessors or []
        self._llm = llm

    @property
    def has_reranker(self) -> bool:

        return bool(self._node_postprocessors)

    def retrieve_nodes(self, message: str) -> List[Any]:

        return self._retriever.retrieve(message)

    def rerank_nodes(self, nodes: List[Any], message: str) -> List[Any]:

        from llama_index.core.schema import QueryBundle
        for postprocessor in self._node_postprocessors:
            nodes = postprocessor.postprocess_nodes(nodes, query_bundle=QueryBundle(message))
        return nodes

    def assemble_context(self, nodes: List[Any], message: str) -> List[Any]:

        from llama_index.core.schema import MetadataMode
        from llama_index.core.llms import ChatMessage, MessageRole

        context_str = "\n\n".join([
            n.node.get_content(metadata_mode=MetadataMode.LLM) if hasattr(n, "node") else str(n.text)
            for n in nodes
        ])

        if "{context_str}" in self._system_prompt_template:
            formatted_system = self._system_prompt_template.replace("{context_str}", context_str)
        else:
            formatted_system = (
                f"You are a strict Expert Financial Auditor.\n"
                f"---------------------\n{context_str}\n---------------------\n"
                f"Given the context information, answer the query accurately.\n"
                f"Formatting guidelines:\n"
                f"- For mathematical calculations, write standard clean equations (e.g., (136,700 - 155,041) / 155,041 = -11.83%) rather than raw unrendered bracketed LaTeX codes.\n"
                f"- State both the exact calculated figure and any reported/rounded figure mentioned in the 10-K filings.\n"
            )

        chat_history = self._memory.get_all() if hasattr(self._memory, "get_all") else []
        if chat_history:
            formatted_system += (
                "\nThe prior conversation supplied below is only for resolving follow-up wording. "
                "It is not evidence. Ground factual claims in the retrieved filing context above, "
                "and say when that context does not support an answer."
            )
        llm_messages = [ChatMessage(role=MessageRole.SYSTEM, content=formatted_system)]
        llm_messages.extend(chat_history)
        llm_messages.append(ChatMessage(role=MessageRole.USER, content=message))
        return llm_messages

    def stream_from_messages(
        self,
        llm_messages: List[Any],
        nodes: List[Any],
        message: str,
        cancel_event: Optional[Any] = None,
    ) -> StreamingResult:
        if self._llm is None:
            raise RuntimeError("DirectStreamChatEngine requires an explicit LLM for request isolation.")
        stream_generator = self._llm.stream_chat(llm_messages)
        return StreamingResult(stream_generator, nodes, self._memory, message, cancel_event=cancel_event)

    def stream_chat(self, message: str) -> StreamingResult:

        nodes = self.retrieve_nodes(message)
        nodes = self.rerank_nodes(nodes, message)
        llm_messages = self.assemble_context(nodes, message)
        return self.stream_from_messages(llm_messages, nodes, message)
