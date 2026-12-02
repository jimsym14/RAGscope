"""Focused knowledge-base workspace for uploads, indexing, and vector browsing."""

from __future__ import annotations

import html
import threading
import time
from typing import Any, Dict

import streamlit as st


_INDEX_LOCK = threading.Lock()
_INDEX_STATE: Dict[str, Any] = {"status": "idle"}
_KNOWLEDGE_LOCK = threading.Lock()
_KNOWLEDGE_STATE: Dict[str, Any] = {"status": "idle"}


def _request_reindex() -> None:
    """Set state before the next script run so sidebar navigation is disabled."""
    st.session_state["indexing_active"] = True
    st.session_state["_start_reindex_requested"] = True


def _start_reindex_worker(chunk_size: int) -> None:
    with _INDEX_LOCK:
        if _INDEX_STATE.get("status") == "running":
            return
        _INDEX_STATE.clear()
        _INDEX_STATE.update(status="running", current=0, total=0, filename="")

    def run() -> None:
        started = time.monotonic()
        try:
            # Import indexing dependencies only when the user starts indexing.
            from document_pipeline import reindex_indexed_files

            def report(current: int, total: int, filename: str, status: str) -> None:
                with _INDEX_LOCK:
                    _INDEX_STATE.update(
                        current=current,
                        total=total,
                        filename=filename,
                        item_status=status,
                    )

            updated, missing, failed = reindex_indexed_files(
                chunk_size=chunk_size,
                progress_callback=report,
            )
            result = {
                "updated": updated,
                "missing": missing,
                "failed": failed,
                "duration_seconds": time.monotonic() - started,
            }
            with _INDEX_LOCK:
                _INDEX_STATE.update(status="done", result=result)
        except Exception as exc:
            with _INDEX_LOCK:
                _INDEX_STATE.update(status="failed", error=str(exc))

    threading.Thread(target=run, name="ragscope-reindex", daemon=True).start()


def _snapshot_index_state() -> Dict[str, Any]:
    with _INDEX_LOCK:
        return dict(_INDEX_STATE)


def _snapshot_knowledge_state() -> Dict[str, Any]:
    with _KNOWLEDGE_LOCK:
        return dict(_KNOWLEDGE_STATE)


def _invalidate_knowledge_data() -> None:
    with _KNOWLEDGE_LOCK:
        _KNOWLEDGE_STATE.clear()
        _KNOWLEDGE_STATE["status"] = "idle"


def _ensure_knowledge_data() -> None:
    """Load the indexing package and file summary away from the page's first render."""
    with _KNOWLEDGE_LOCK:
        if _KNOWLEDGE_STATE.get("status") != "idle":
            return
        _KNOWLEDGE_STATE.clear()
        _KNOWLEDGE_STATE["status"] = "loading"

    def load() -> None:
        try:
            from document_pipeline import (
                delete_document_from_index,
                get_chatbot_collection,
                get_indexed_files_summary,
                get_pending_knowledge_files,
                save_document_uploads_for_manual_index,
            )

            collection = get_chatbot_collection()
            file_counts = get_indexed_files_summary(collection)
            pending_files = get_pending_knowledge_files()
            with _KNOWLEDGE_LOCK:
                _KNOWLEDGE_STATE.update(
                    status="ready",
                    pipeline={
                        "delete_document_from_index": delete_document_from_index,
                        "get_chatbot_collection": get_chatbot_collection,
                        "get_indexed_files_summary": get_indexed_files_summary,
                        "get_pending_knowledge_files": get_pending_knowledge_files,
                        "save_document_uploads_for_manual_index": save_document_uploads_for_manual_index,
                    },
                    collection=collection,
                    file_counts=file_counts,
                    pending_files=pending_files,
                )
        except Exception as exc:
            with _KNOWLEDGE_LOCK:
                _KNOWLEDGE_STATE.update(status="failed", error=str(exc))

    threading.Thread(target=load, name="ragscope-knowledge-load", daemon=True).start()


@st.fragment(run_every="1s")
def _render_knowledge_loading() -> None:
    state = _snapshot_knowledge_state()
    if state.get("status") == "ready":
        st.rerun()
        return
    if state.get("status") == "failed":
        st.info(
            "The knowledge base needs the project dependencies and database to be available. "
            "Install dependencies with `pip install -r requirements.txt`, then retry."
        )
        with st.expander("Details"):
            st.code(state.get("error", "Unknown error"))
        if st.button("Retry loading", icon=":material/refresh:", key="retry_knowledge_load"):
            _invalidate_knowledge_data()
            st.rerun()
        return
    st.markdown(
        """<div class="kb-loading-inline"><span class="material-symbols-rounded">progress_activity</span>
        <span>Loading document list…</span></div>
        <style>
        @keyframes kb-inline-spin { to { transform:rotate(360deg); } }
        .kb-loading-inline { display:flex; align-items:center; gap:10px; min-height:48px;
            color:#aaa5a1; font:500 14px/1.3 'AG', Georgia, serif; }
        .kb-loading-inline .material-symbols-rounded { color:#ed4763; animation:kb-inline-spin 1s linear infinite; }
        </style>""",
        unsafe_allow_html=True,
    )


def _progress_banner(title: str, percent: int, file_label: str, step_label: str, note: str) -> str:
    return (
        '<div class="kb-progress" role="status" aria-live="polite">'
        '<div class="kb-progress-head">'
        f'<span class="kb-progress-title"><span class="kb-progress-spin" aria-hidden="true"></span>{html.escape(title)}</span>'
        f'<span class="kb-progress-pct">{percent}%</span></div>'
        f'<div class="kb-progress-track"><div class="kb-progress-fill" style="width:{percent}%"></div></div>'
        '<div class="kb-progress-meta">'
        f'<span class="kb-progress-file">{file_label}</span><span>{step_label}</span></div>'
        f'<p class="kb-progress-note">{html.escape(note)}</p></div>'
    )


@st.fragment(run_every="1s")
def _render_index_progress() -> None:
    state = _snapshot_index_state()
    status = state.get("status")

    if status == "running":
        total = max(0, int(state.get("total", 0) or 0))
        current = max(0, int(state.get("current", 0) or 0))
        filename = html.escape(str(state.get("filename") or "Preparing documents"), quote=True)
        completed = current - 1 if state.get("item_status") == "processing" else current
        percent = min(100, max(0, round(100 * completed / max(total, 1))))
        step = f"File {current} of {total}" if total else "Starting"
        st.markdown(
            _progress_banner("Rebuilding the index", percent, filename, step,
                             "Keep this page open while the index is being rebuilt. Navigation is paused until it finishes."),
            unsafe_allow_html=True,
        )
        return

    if status in {"done", "failed"}:
        if status == "done":
            st.session_state["_last_reindex_notice"] = state.get("result", {})
            _invalidate_knowledge_data()
            try:
                from views.visualizer_view import _get_visualizer_data

                _get_visualizer_data.clear()
            except Exception:
                pass
        else:
            st.session_state["_last_reindex_error"] = state.get("error", "Indexing failed.")
        st.session_state["indexing_active"] = False
        with _INDEX_LOCK:
            _INDEX_STATE.clear()
            _INDEX_STATE["status"] = "idle"
        st.rerun()
        return

    if st.session_state.get("indexing_active"):
        # Recover cleanly if a server restart interrupted an in-progress job.
        st.session_state["indexing_active"] = False
        st.warning("The indexing task stopped before it could finish. You can start it again.")


def _render_outcome_notices() -> None:
    """Result of the last rebuild, shown at the top of the page."""
    notice = st.session_state.pop("_last_reindex_notice", None)
    if notice:
        updated = notice.get("updated", [])
        missing = notice.get("missing", [])
        failed = notice.get("failed", [])
        duration = float(notice.get("duration_seconds", 0) or 0)
        if updated:
            text = f"Index rebuilt: {len(updated)} file{'s' if len(updated) != 1 else ''} in {duration:.0f} seconds."
        else:
            text = f"Everything was already up to date ({duration:.0f} seconds)."
        st.markdown(f'<div class="kb-notice is-ok" role="status">{html.escape(text)}</div>', unsafe_allow_html=True)
        if missing:
            st.markdown('<div class="kb-notice is-warn">Source files not found, left unchanged: '
                        f'{html.escape(", ".join(missing))}</div>', unsafe_allow_html=True)
        if failed:
            st.markdown('<div class="kb-notice is-error">Could not update, previous passages were kept: '
                        f'{html.escape(", ".join(failed))}</div>', unsafe_allow_html=True)
    error = st.session_state.pop("_last_reindex_error", None)
    if error:
        st.markdown('<div class="kb-notice is-error">The rebuild could not finish. Your previous index is still available.</div>',
                    unsafe_allow_html=True)
        with st.expander("Details"):
            st.code(error)


def _card_head(title: str, text: str) -> None:
    st.markdown(f'<div class="kb-card-head"><h3>{html.escape(title)}</h3><p>{html.escape(text)}</p></div>',
                unsafe_allow_html=True)


_FILE_ICONS = (
    ({"pdf"}, "picture_as_pdf", "#ed7180"),
    ({"png", "jpg", "jpeg", "tif", "tiff", "webp", "bmp", "gif"}, "image", "#a78bfa"),
    ({"py", "js", "ts", "tsx", "jsx", "sql", "sh", "java", "go", "rs", "cpp", "c", "h"}, "code", "#70b7ee"),
    ({"csv", "tsv", "xls", "xlsx", "json", "jsonl"}, "table_chart", "#75d6a0"),
)


def _file_icon(filename: str) -> tuple:
    extension = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    for extensions, icon, color in _FILE_ICONS:
        if extension in extensions:
            return icon, color
    return "description", "#c1bab4"


def _render_index_tab() -> None:
    _ensure_knowledge_data()
    knowledge_state = _snapshot_knowledge_state()
    knowledge_loading = knowledge_state.get("status") != "ready"
    pipeline = knowledge_state.get("pipeline", {})
    coll = knowledge_state.get("collection")
    file_counts = knowledge_state.get("file_counts", {})
    pending_files = knowledge_state.get("pending_files", {})
    indexing_active = bool(st.session_state.get("indexing_active", False))
    locked = indexing_active or knowledge_loading

    # Row 1: the two actions. Row 2: how search uses the index. Cards in a row share a height.
    with st.container(key="kb_grid_actions"):
        upload_col, index_col = st.columns(2, gap="medium")
        with upload_col:
            with st.container(border=True, key="kb_card_upload"):
                _card_head("Add documents", "PDF, Office, images and text files. Exact duplicates are skipped.")
                uploader_key = f"knowledge_files_uploader_{st.session_state.get('sidebar_uploader_key', 0)}"
                uploads = st.file_uploader(
                    "Upload files", accept_multiple_files=True, key=uploader_key,
                    disabled=locked, label_visibility="collapsed",
                )
                if uploads and st.button(
                    f"Add {len(uploads)} file{'s' if len(uploads) != 1 else ''}", type="primary",
                    icon=":material/upload_file:", key="btn_knowledge_upload", disabled=locked, width="stretch",
                ):
                    copied, already_saved, failed = pipeline["save_document_uploads_for_manual_index"](uploads, coll)
                    if copied:
                        st.session_state["_kb_flash"] = f"Added {len(copied)} file(s). Rebuild the index to make them searchable."
                    if already_saved:
                        st.session_state["_kb_flash_info"] = "Already in the knowledge base: " + ", ".join(already_saved)
                    if failed:
                        st.session_state["_kb_flash_error"] = "Could not add: " + ", ".join(failed)
                    _invalidate_knowledge_data()
                    st.session_state.sidebar_uploader_key = st.session_state.get("sidebar_uploader_key", 0) + 1
                    st.rerun()
        with index_col:
            with st.container(border=True, key="kb_card_index"):
                _card_head("Rebuild index", "Reads every document again with the current settings.")
                st.slider(
                    "Passage size (tokens)", min_value=128, max_value=1024, step=64, key="chunk_size",
                    disabled=locked,
                    help="Smaller passages are more focused; larger ones keep more context. The thesis found no "
                         "significant difference between 256, 512 and 1024.",
                )
                indexable = bool(file_counts or pending_files)
                st.button(
                    "Rebuild index", icon=":material/refresh:", type="primary", key="btn_reindex_knowledge",
                    width="stretch", disabled=not indexable or locked, on_click=_request_reindex,
                )

    with st.container(key="kb_grid_scope"):
        priority_col, filters_col = st.columns(2, gap="medium")
        with priority_col:
            with st.container(border=True, key="kb_card_priority"):
                _card_head("Search priority", "How questions find the right filing.")
                # Mirrored key: the sidebar's Search section (Manual) owns "auto_entity_year_scope".
                if "auto_entity_year_scope" in st.session_state:
                    st.session_state["kb_auto_entity_year_scope"] = st.session_state["auto_entity_year_scope"]
                st.toggle(
                    "Prioritize company and year", key="kb_auto_entity_year_scope", disabled=locked,
                    on_change=lambda: st.session_state.__setitem__(
                        "auto_entity_year_scope", st.session_state["kb_auto_entity_year_scope"]),
                    help="Reads the company and fiscal years in a question (FY21–FY23, last three years) and keeps "
                         "evidence for each year. Other files stay searchable.",
                )
                st.caption(
                    "A question that names a company or fiscal year searches those filings first and keeps "
                    "a passage for each year it asks about. Adaptive search always does this; "
                    "this switch applies to Manual search."
                )
        all_docs = list(file_counts.keys())
        with filters_col:
            with st.container(border=True, key="kb_card_filters"):
                _card_head("Limit search to files", "Leave both empty to search everything.")
                st.multiselect("Only these files", all_docs, key="ui_file_includes", disabled=locked,
                               placeholder="All files")
                st.multiselect("Never these files", all_docs, key="ui_file_excludes", disabled=locked,
                               placeholder="None")

    for flash_key, css in (("_kb_flash", "is-ok"), ("_kb_flash_info", "is-info"), ("_kb_flash_error", "is-error")):
        message = st.session_state.pop(flash_key, None)
        if message:
            st.markdown(f'<div class="kb-notice {css}">{html.escape(message)}</div>', unsafe_allow_html=True)

    rows = [(name, count, True) for name, count in file_counts.items()]
    rows.extend((name, 0, False) for name in pending_files if name not in file_counts)
    indexed_count = len(file_counts)
    pending_count = sum(1 for _, _, indexed in rows if not indexed)
    passages = sum(int(c or 0) for c in file_counts.values())
    with st.container(border=True, key="kb_card_documents"):
        st.markdown(
            '<div class="kb-docs-head"><div class="kb-card-head"><h3>Documents</h3>'
            '<p>Everything the assistant can search.</p></div>'
            f'<div class="kb-docs-stats"><span><b>{indexed_count}</b> indexed</span>'
            f'<span><b>{passages:,}</b> passages</span>'
            + (f'<span class="is-pending"><b>{pending_count}</b> waiting</span>' if pending_count else "")
            + '</div></div>',
            unsafe_allow_html=True,
        )
        with st.container(key="kb_file_list", height=420 if len(rows) > 6 else "content", gap=None):
            if knowledge_loading:
                _render_knowledge_loading()
            elif not rows:
                st.markdown('<p class="kb-empty">No documents yet. Add files above, then rebuild the index.</p>',
                            unsafe_allow_html=True)
            else:
                for row_index, (filename, count, indexed) in enumerate(sorted(rows)):
                    icon, color = _file_icon(filename)
                    status = (f'<span class="kb-chip is-indexed">Indexed</span>'
                              f'<span class="kb-chip is-count">{count:,} passages</span>') if indexed else \
                        '<span class="kb-chip is-pending">Waiting for rebuild</span>'
                    with st.container(horizontal=True, vertical_alignment="center",
                                      key=f"kb_document_row_{row_index}", gap="small"):
                        st.markdown(
                            f'<div class="kb-file"><span class="kb-file-icon" style="color:{color}">'
                            f'<span class="material-symbols-rounded">{icon}</span></span>'
                            f'<span class="kb-file-name" title="{html.escape(filename, quote=True)}">{html.escape(filename)}</span>'
                            f'<span class="kb-file-status">{status}</span></div>',
                            unsafe_allow_html=True,
                        )
                        if st.button("", key=f"knowledge_delete_{filename}", icon=":material/delete_outline:",
                                     help=f"Remove {filename} from the knowledge base", disabled=indexing_active,
                                     type="tertiary"):
                            pipeline["delete_document_from_index"](filename, coll)
                            _invalidate_knowledge_data()
                            st.rerun()


def _render_vector_tab() -> None:
    try:
        from views.visualizer_view import render_visualizer_view

        render_visualizer_view()
    except Exception as exc:
        st.info(
            "3D vector exploration needs the visualization packages in "
            "`requirements.txt`. Install project dependencies, then restart the app."
        )
        with st.expander("Dependency details"):
            st.code(str(exc))


def render_knowledge_view() -> None:
    st.markdown(
        '<header class="kb-page-head"><h1>Knowledge base</h1>'
        '<p>The documents the assistant answers from, and how they are searched.</p></header>',
        unsafe_allow_html=True,
    )
    _render_outcome_notices()
    if st.session_state.get("indexing_active"):
        if st.session_state.pop("_start_reindex_requested", False):
            _start_reindex_worker(int(st.session_state.get("chunk_size", 512)))
        with st.container(key="kb_progress_slot"):
            _render_index_progress()

    index_tab, vector_tab = st.tabs(
        [":material/library_add:  Documents", ":material/view_in_ar:  Explore vectors"],
        on_change="rerun",
    )
    with index_tab:
        if index_tab.open:
            _render_index_tab()
    with vector_tab:
        if vector_tab.open:
            _render_vector_tab()
