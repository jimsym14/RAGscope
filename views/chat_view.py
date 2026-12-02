import base64
import functools
import hashlib
import html
import json
import os
import re
import time
import uuid
from collections import OrderedDict
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import streamlit as st
import streamlit.components.v2 as st_components_v2

from config import MODEL_REGISTRY
from db import (
    create_chat,
    get_active_chat,
    get_chat_by_id,
    log_analytics_to_db,
    save_chat_to_db,
)
from file_extractors import extract_chat_attachment_chunks
from request_models import (
    STATUS_DONE,
    STATUS_FAILED,
    STATUS_QUEUED,
    STATUS_RUNNING,
    STATUS_SKIPPED,
    STATUS_STOPPED,
    STATUS_STOPPING,
    RequestResult,
    RequestRuntime,
    RequestSnapshot,
    history_from_messages,
    resolve_hyde_mode,
)
from request_manager import get_request_manager
from views import answer_settings
from ui.assets import (
    export_chat_to_markdown,
    format_rag_response,
    render_assistant_message,
    render_live_process,
    sanitize_llm_markup,
    title_svg_b64,
)
from ui.chat_scripts import (
    AGENT_RESPONSE_SUFFIX_STREAM as _AGENT_SUFFIX_STREAM,
    render_agent_response_prefix,
    GLOBAL_NAV_ARROWS_HTML as _GLOBAL_UI_HTML,
    USER_CARD_HTML as _USER_CARD_HTML,
    USER_CARD_JS as _USER_CARD_JS,
)

user_card_component = st_components_v2.component(
    "user_card_component",
    html=_USER_CARD_HTML,
    js=_USER_CARD_JS,
)


def _sources_for_chat_storage(sources):
    """Keep temporary attachment evidence in session memory, never in chat DB."""
    stored = []
    transient = {}
    for index, source in enumerate(sources or []):
        source_copy = dict(source)
        if source_copy.get("source_scope") == "chat_upload":
            transient[str(index)] = dict(source_copy)
            source_copy.pop("text", None)
            source_copy.pop("text_snippet", None)
        stored.append(source_copy)
    return stored, transient


def _remember_temporary_sources(request_id, sources):
    if not sources:
        return
    recent = st.session_state.setdefault("_ephemeral_attachment_sources", {})
    recent[request_id] = sources
    while len(recent) > 8:
        recent.pop(next(iter(recent)))


def _sources_for_message_render(message):
    sources = [dict(source) for source in message.get("sources", [])]
    generation_id = message.get("generation_id")
    by_index = st.session_state.get("_ephemeral_attachment_sources", {}).get(generation_id, {})
    for index, source in enumerate(sources):
        transient = by_index.get(str(index))
        if transient and source.get("source_scope") == "chat_upload":
            sources[index] = dict(transient)
    return sources


def _split_partial_response(response_text: str) -> Tuple[str, Optional[str]]:
    partial_answer = response_text.strip()
    partial_thinking = None
    if "<think>" in response_text and "</think>" in response_text:
        answer_parts = response_text.split("</think>", 1)
        partial_thinking = answer_parts[0].replace("<think>", "").strip()
        partial_answer = answer_parts[1].strip()
    elif "<think>" in response_text:
        partial_thinking = response_text.split("<think>", 1)[1].strip()
        partial_answer = ""
    return partial_answer, partial_thinking


def _record_stopped_generation(generation_id: str, response_text: str = "") -> None:
    chat = get_active_chat()
    if chat and chat.get("title"):
        first_user_message = next(
            (
                str(message.get("content", ""))
                for message in chat.get("messages", [])
                if message.get("role") == "user"
            ),
            "",
        )
        legacy_auto_title = first_user_message[:45] + "…"
        if len(first_user_message) > 45 and chat["title"] == legacy_auto_title:
            chat["title"] = first_user_message
            save_chat_to_db(chat)
    if not chat:
        return

    partial_answer, partial_thinking = _split_partial_response(response_text)
    stopped_message = {
        "role": "assistant",
        "content": sanitize_llm_markup(partial_answer),
        "thinking": partial_thinking,
        "sources": [],
        "sig": "",
        "rag_trace": None,
        "stopped": True,
        "generation_id": generation_id,
    }
    messages = chat["messages"]
    existing = next(
        (m for m in messages if m.get("generation_id") == generation_id),
        None,
    )
    if existing is None:
        messages.append(stopped_message)
    else:
        existing.update(stopped_message)
    save_chat_to_db(chat)


_RENDER_CACHE: "OrderedDict[str, str]" = OrderedDict()


def _render_saved_answer(content, thinking, sources, sig, rag_trace) -> str:
    """Finished answers don't change, but the page reruns often (queue, navigation).
    Formatting an answer (references, figure checks against every source) is cached by
    its inputs so a long chat redraws quickly."""
    key = hashlib.sha1(json.dumps([content, thinking, sources, sig, rag_trace], sort_keys=True, default=str).encode()).hexdigest()
    cached = _RENDER_CACHE.get(key)
    if cached is None:
        cached = render_assistant_message(
            content=content, thinking=thinking, sources=sources, sig=sig, rag_trace=rag_trace, is_live_streaming=False,
        )
        _RENDER_CACHE[key] = cached
        if len(_RENDER_CACHE) > 400:
            _RENDER_CACHE.popitem(last=False)
    else:
        _RENDER_CACHE.move_to_end(key)
    return cached


@functools.lru_cache(maxsize=8)
def _format_live_partial(partial_text: str) -> str:
    """Formatting a long answer (citations, figures) is expensive; each streamed text is
    formatted once, not on every refresh tick."""
    return format_rag_response(partial_text, is_live_streaming=True) if partial_text else ""


# 4 refreshes a second keep streamed text smooth. Faster refreshes compete with the
# request worker for the Python interpreter and slow the answer itself down.
@st.fragment(run_every="0.25s")
def _render_live_active_slot(chat_id: str, active_req_id: str) -> None:
    mgr = get_request_manager()
    state = mgr.get_state(active_req_id)
    if state is None or state.status in {STATUS_DONE, STATUS_STOPPED, STATUS_FAILED, STATUS_SKIPPED}:
        st.rerun(scope="app")
        return

    with st.chat_message("assistant"):
        snap = mgr.get_snapshot(active_req_id)
        start_ms = round(snap.created_at * 1000) if snap else None
        live_prefix = render_agent_response_prefix(started_at_ms=start_ms)

        live_stages = state.live_process_steps
        active_stage = state.rag_stage or "Preparing query"
        partial_text = state.partial_text or ""

        rendered_partial = _format_live_partial(partial_text)
        live_trace = render_live_process(live_stages, active_stage, streaming=True)
        st.markdown(live_prefix + live_trace + rendered_partial + _AGENT_SUFFIX_STREAM, unsafe_allow_html=True)

        if st.button(
            "Stop generating",
            type="secondary",
            help="Stop generating",
            key="stop_generating_btn",
        ):
            mgr.cancel_active(active_req_id)
            st.rerun(scope="app")


@st.fragment(run_every="0.5s")
def _render_queue_watcher(chat_id: str) -> None:
    mgr = get_request_manager()
    if mgr.has_finished() or mgr.active_state(chat_id) is not None:
        st.rerun(scope="app")


def _stop_active_generation() -> None:
    mgr = get_request_manager()
    mgr.cancel_active()


@st.fragment
def _render_memory_bridge(target_chat_id: Optional[str]) -> None:
    curr = get_chat_by_id(target_chat_id) if target_chat_id else get_active_chat()
    mem_enabled = bool(curr.get("memory_enabled", False)) if curr else bool(st.session_state.get("default_memory_enabled", False))
    is_initiated = bool(curr and len(curr.get("messages", [])) > 0)

    def _toggle_memory():
        c = get_chat_by_id(target_chat_id) if target_chat_id else get_active_chat()
        if c:
            c["memory_enabled"] = not c.get("memory_enabled", False)
            save_chat_to_db(c)
            st.session_state["default_memory_enabled"] = c["memory_enabled"]
        else:
            st.session_state["default_memory_enabled"] = not st.session_state.get("default_memory_enabled", False)

    st.button("toggle_mem", key="composer_mem_toggle_btn", on_click=_toggle_memory)
    # Answer settings tab on the composer (drawn by chat_scripts.js, like the Memory tab).
    st.button("open_settings", key="composer_settings_btn",
              on_click=lambda: st.session_state.__setitem__("_open_answer_settings", True))
    profile_text, mode_text = answer_settings.current_summary()
    st.markdown(
        f'<div id="rag-settings-data" data-profile="{html.escape(profile_text, quote=True)}" '
        f'data-mode="{html.escape(mode_text, quote=True)}" style="display:none;"></div>',
        unsafe_allow_html=True,
    )
    if st.session_state.pop("_open_answer_settings", False):
        st.session_state["_show_answer_settings"] = True
        # Open it from the full page run (render_chat_view), not from this fragment, so that
        # closing it reruns the whole app and the sidebar shows the new settings.
        st.rerun(scope="app")
    st.markdown(
        f'<div id="rag-memory-data" data-enabled="{str(mem_enabled).lower()}" data-initiated="{str(is_initiated).lower()}" style="display:none;"></div>',
        unsafe_allow_html=True,
    )


def render_chat_view(idx=None, tmpl=None):
    mgr = get_request_manager()
    chat = get_active_chat()
    chat_id = chat["id"] if chat else None
    mem_enabled = bool(chat.get("memory_enabled", False)) if chat else bool(st.session_state.get("default_memory_enabled", False))


    finished_results = mgr.pop_finished()
    for res in finished_results:
        res_chat = get_chat_by_id(res.chat_id)
        if not res_chat:
            continue

        if res.status == STATUS_SKIPPED:
            continue


        user_msg_exists = any(
            m.get("role") == "user" and m.get("request_id") == res.request_id
            for m in res_chat.get("messages", [])
        )
        if not user_msg_exists and res.snapshot:
            res_chat.setdefault("messages", []).append({
                "role": "user",
                "content": res.snapshot.prompt,
                "files": list(res.snapshot.uploaded_file_names),
                "request_id": res.request_id,
            })


        if res_chat.get("title"):
            first_user_message = next(
                (
                    str(message.get("content", ""))
                    for message in res_chat.get("messages", [])
                    if message.get("role") == "user"
                ),
                "",
            )
            legacy_auto_title = first_user_message[:45] + "…"
            if len(first_user_message) > 45 and res_chat["title"] == legacy_auto_title:
                res_chat["title"] = first_user_message

        if res.status == STATUS_STOPPED or res.stopped:
            partial_ans, partial_think = _split_partial_response(res.full_response_text or res.final_answer)
            stored_sources, transient_sources = _sources_for_chat_storage(res.sources or [])
            _remember_temporary_sources(res.request_id, transient_sources)
            stopped_message = {
                "role": "assistant",
                "content": sanitize_llm_markup(partial_ans),
                "thinking": partial_think,
                "sources": stored_sources,
                "sig": res.sig or "",
                "rag_trace": None,
                "stopped": True,
                "generation_id": res.request_id,
                "work_duration_sec": res.work_duration_sec,
            }
            messages = res_chat["messages"]
            existing = next((m for m in messages if m.get("generation_id") == res.request_id), None)
            if existing is None:
                messages.append(stopped_message)
            else:
                existing.update(stopped_message)
            save_chat_to_db(res_chat)

        elif res.status == STATUS_FAILED or res.error:
            failed_duration = res.work_duration_sec or 0.1
            err_msg = res.error or "Error generating response"
            err_html = f"\n\n*Error generating response: {err_msg}*"
            failed_message = {
                "role": "assistant",
                "content": err_html,
                "thinking": None,
                "sources": [],
                "sig": "",
                "rag_trace": res.rag_trace,
                "stopped": False,
                "generation_id": res.request_id,
                "work_duration_sec": failed_duration,
            }
            messages = res_chat["messages"]
            existing = next((m for m in messages if m.get("generation_id") == res.request_id), None)
            if existing is None:
                messages.append(failed_message)
            else:
                existing.update(failed_message)
            save_chat_to_db(res_chat)

        elif res.status == STATUS_DONE:
            stored_sources, transient_sources = _sources_for_chat_storage(res.sources or [])
            _remember_temporary_sources(res.request_id, transient_sources)
            done_message = {
                "role": "assistant",
                "content": sanitize_llm_markup(res.final_answer),
                "thinking": res.thinking_text,
                "sources": stored_sources,
                "sig": res.sig or "",
                "rag_trace": res.rag_trace,
                "stopped": False,
                "generation_id": res.request_id,
                "work_duration_sec": res.work_duration_sec,
            }
            messages = res_chat["messages"]
            existing = next((m for m in messages if m.get("generation_id") == res.request_id), None)
            if existing is None:
                messages.append(done_message)
            else:
                existing.update(done_message)
            save_chat_to_db(res_chat)

            if res.analytics:
                log_analytics_to_db(res.analytics)


    chat = get_active_chat()
    chat_id = chat["id"] if chat else None


    active_for_this_chat = mgr.active_state(chat_id) if chat_id else None
    if active_for_this_chat and chat is not None:
        user_msg_exists = any(
            m.get("role") == "user" and m.get("request_id") == active_for_this_chat.request_id
            for m in chat.get("messages", [])
        )
        if not user_msg_exists:
            snap = mgr.get_snapshot(active_for_this_chat.request_id)
            if snap:
                chat["messages"].append({
                    "role": "user",
                    "content": snap.prompt,
                    "files": list(snap.uploaded_file_names),
                    "request_id": active_for_this_chat.request_id,
                })
                save_chat_to_db(chat)


    def _delete_queue_item(req_id: str):
        mgr.delete_queued(req_id)
        c = get_active_chat()
        if c:
            c["messages"] = [m for m in c.get("messages", []) if m.get("request_id") != req_id]
            save_chat_to_db(c)
        st.rerun(scope="app")

    def _delete_all_queued():
        if chat_id:
            removed = mgr.clear_queue_for_chat(chat_id)
            c = get_active_chat()
            if c:
                c["messages"] = [m for m in c.get("messages", []) if m.get("request_id") not in removed]
                save_chat_to_db(c)
        st.rerun(scope="app")

    def _stop_generation():
        mgr.cancel_active()

    with st.container():
        st.markdown(
            """
            <style>
            div[data-testid="stElementContainer"]:has(.st-key-composer_mem_toggle_btn),
            div[data-testid="stElementContainer"]:has(.st-key-composer_settings_btn),
            .st-key-composer_settings_btn,
            div[data-testid="stElementContainer"]:has(.st-key-del_queue_all_btn),
            div[data-testid="stElementContainer"]:has([class*="st-key-del_queue_"]),
            .st-key-composer_mem_toggle_btn,
            .st-key-del_queue_all_btn,
            [class*="st-key-del_queue_"] {
                position: fixed !important;
                top: -99999px !important;
                left: -99999px !important;
                width: 1px !important;
                height: 1px !important;
                opacity: 0 !important;
                pointer-events: auto !important;
                overflow: hidden !important;
                clip: rect(0, 0, 0, 0) !important;
                margin: 0 !important;
                padding: 0 !important;
                border: none !important;
            }
            </style>
            """,
            unsafe_allow_html=True,
        )
        _render_memory_bridge(chat_id)
        if st.session_state.pop("_show_answer_settings", False):
            answer_settings.settings_dialog()
        st.button("del_all_queue", key="del_queue_all_btn", on_click=_delete_all_queued)
        if chat_id:
            for q_st in mgr.queued_for_chat(chat_id):
                st.button(
                    f"del_{q_st.request_id}",
                    key=f"del_queue_{q_st.request_id}",
                    on_click=_delete_queue_item,
                    args=(q_st.request_id,),
                )


    queue_items = []
    if chat_id:
        for q_st in mgr.queued_for_chat(chat_id):
            snap = mgr.get_snapshot(q_st.request_id)
            prompt_preview = snap.prompt if snap else "Queued prompt"
            if len(prompt_preview) > 42:
                prompt_preview = prompt_preview[:40] + "…"

            if snap:
                model_str = snap.model
                if model_str.endswith(":latest"):
                    model_str = model_str[:-7]
                k_str = str(snap.top_k)
                ctx_val = snap.context_window
                ctx_str = f"{round(ctx_val / 1024)}k" if ctx_val >= 1024 else str(ctx_val)
                rag_parts = []
                if snap.use_bm25:
                    rag_parts.append("BM25")
                if snap.use_reranker:
                    rag_parts.append("Rerank")
                if snap.hyde_mode and snap.hyde_mode != "off":
                    rag_parts.append("HyDE")
                rag_str = "+".join(rag_parts) if rag_parts else "Dense"
                if snap.retrieval_mode == "adaptive":
                    rag_str, k_str = "Adaptive", "auto"
                elif snap.retrieval_mode == "thesis":
                    rag_str = f"Thesis {snap.thesis_preset}"
            else:
                model_str = "N/A"
                k_str = "N/A"
                ctx_str = "N/A"
                rag_str = "Dense"

            queue_items.append({
                "id": q_st.request_id,
                "prompt": prompt_preview,
                "model": model_str,
                "k": k_str,
                "context": ctx_str,
                "rag": rag_str,
            })

    queue_json_escaped = html.escape(json.dumps(queue_items), quote=True)
    active_request_id = active_for_this_chat.request_id if active_for_this_chat else ""
    accepted_request_ids = [
        str(message.get("request_id"))
        for message in (chat.get("messages", []) if chat else [])
        if message.get("role") == "user" and message.get("request_id")
    ]
    st.markdown(
        f'<div id="rag-queue-data" data-items="{queue_json_escaped}" '
        f'data-active-id="{html.escape(active_request_id, quote=True)}" '
        f'data-accepted-ids="{html.escape(json.dumps(accepted_request_ids), quote=True)}" '
        'style="display:none;"></div>',
        unsafe_allow_html=True,
    )


    st.iframe(_GLOBAL_UI_HTML, height="content")


    trigger = st.session_state.trigger_prompt
    if trigger:
        st.session_state.trigger_prompt = None

    user_input = st.chat_input(
        "Ask about your filings",
        accept_file="multiple",
    )

    user_input_text = ""
    uploaded_files = []

    if user_input:
        if isinstance(user_input, dict):
            user_input_text = str(user_input.get("text", ""))
            uploaded_files = user_input.get("files", [])
        elif hasattr(user_input, "text") and hasattr(user_input, "files"):
            user_input_text = str(getattr(user_input, "text", ""))
            uploaded_files = getattr(user_input, "files", [])
        else:
            user_input_text = str(user_input)

    prompt: str = str(trigger or user_input_text)

    uploaded_context_chunks = []
    if uploaded_files:
        if prompt and prompt.strip():
            with st.spinner("Reading temporary attachments…"):
                uploaded_context_chunks, attachment_notices = extract_chat_attachment_chunks(
                    uploaded_files, prompt
                )
            for notice in attachment_notices:
                st.caption(notice)
        else:
            st.info("Add a question to use these files for this request. Chat uploads are temporary.")


    if prompt and prompt.strip():
        uploaded_file_names = [os.path.basename(str(f.name)) for f in uploaded_files] if uploaded_files else []
        if chat is None:
            chat = create_chat(prompt)
            chat["memory_enabled"] = mem_enabled
            save_chat_to_db(chat)
            chat_id = chat["id"]
            st.query_params["chat"] = chat_id
        elif not chat.get("messages") and chat.get("title") == "New chat":
            chat["title"] = prompt.strip()
            save_chat_to_db(chat)

        req_id = uuid.uuid4().hex

        prompt_str = str(prompt or "")
        inline_includes = re.findall(r'@file:([^\s]+)', prompt_str)
        inline_excludes = re.findall(r'@without:([^\s]+)', prompt_str)
        combined_includes = tuple(set(inline_includes + st.session_state.get("ui_file_includes", [])))
        combined_excludes = tuple(set(inline_excludes + st.session_state.get("ui_file_excludes", [])))
        clean_prompt = re.sub(r'@file:[^\s]+', '', prompt_str)
        clean_prompt = re.sub(r'@without:[^\s]+', '', clean_prompt)
        clean_prompt = clean_prompt.strip() or prompt_str

        selected_model_name = st.session_state.get("selected_model", "llama3.2:3b")
        c_win = int(st.session_state.get("context_window", 8192))
        enable_timeout = bool(st.session_state.get("enable_timeout", False))
        timeout = float(st.session_state.get("request_timeout", 0))
        m_meta = MODEL_REGISTRY.get(selected_model_name, {})
        model_has_thinking = bool(m_meta.get("has_thinking", False))
        max_thinking = int(st.session_state.get("max_thinking", 768))
        num_predict = max_thinking if model_has_thinking else int(m_meta.get("num_predict", 1024))

        use_rerank = bool(st.session_state.get("use_reranker", False))
        use_hybrid = bool(st.session_state.get("use_bm25", False))
        use_hypo = bool(st.session_state.get("use_hyde", False))
        hyde_model = st.session_state.get("hyde_model", selected_model_name)
        hyde_mode, resolved_hyde_model = resolve_hyde_mode(use_hypo, selected_model_name, hyde_model)
        top_k = int(st.session_state.get("top_k", 5))
        retrieval_k = int(st.session_state.get("retrieval_k", 15))
        chunk_size = int(st.session_state.get("chunk_size", 512))
        mem_enabled = bool(chat.get("memory_enabled", False))


        history = history_from_messages(chat["messages"], mem_enabled)
        sys_prompt = getattr(tmpl, "template", str(tmpl)) if tmpl is not None else ""

        snapshot = RequestSnapshot(
            request_id=req_id,
            chat_id=chat_id,
            prompt=prompt_str,
            clean_prompt=clean_prompt,
            model=selected_model_name,
            context_window=c_win,
            max_thinking=max_thinking,
            num_predict=num_predict,
            has_thinking=model_has_thinking,
            use_bm25=use_hybrid,
            use_reranker=use_rerank,
            hyde_mode=hyde_mode,
            hyde_model=resolved_hyde_model,
            top_k=top_k,
            retrieval_k=retrieval_k,
            memory_enabled=mem_enabled,
            chat_history=history,
            file_includes=combined_includes,
            file_excludes=combined_excludes,
            request_timeout=timeout,
            enable_timeout=enable_timeout,
            system_prompt=sys_prompt,
            uploaded_file_names=tuple(uploaded_file_names),
            chunk_size=chunk_size,
            hyde_num_predict=int(st.session_state.get("hyde_num_predict", 160)),
            auto_entity_year_scope=bool(st.session_state.get("auto_entity_year_scope", True)),
            uploaded_context_chunks=tuple(uploaded_context_chunks),
            retrieval_mode=str(st.session_state.get("retrieval_mode", "adaptive")),
            profile=str(st.session_state.get("user_profile", "analyst")),
            thesis_preset=str(st.session_state.get("thesis_preset", "CFG-3")),
            custom_sections=tuple(st.session_state.get("custom_sections") or ()),
            custom_style=str(st.session_state.get("custom_style") or ""),
            created_at=time.time(),
        )



        starts_now = not mgr.has_pending_work()
        if starts_now:
            chat["messages"].append({
                "role": "user",
                "content": prompt,
                "files": uploaded_file_names,
                "request_id": req_id,
            })
            save_chat_to_db(chat)


        runtime = RequestRuntime(index=idx, template=tmpl, reranker=None)
        mgr.submit(snapshot, runtime)
        st.rerun()


    messages = chat["messages"] if chat else []

    if not messages and not prompt and chat is None:
        st.markdown(
            f'<div class="welcome-container">'
            f'<img src="data:image/svg+xml;base64,{title_svg_b64}" class="welcome-logo" alt="RAGscope"/>'
            f'<div class="welcome-subtitle">Financial Audit &amp; Intelligence Suite for Corporate 10-K Filings</div>'
            f'</div>',
            unsafe_allow_html=True
        )
    else:
        if chat is not None:
            active_chat = chat
            def update_chat_title():
                active_chat["title"] = st.session_state.get(f"chat_title_input_{active_chat['id']}", active_chat["title"])
                save_chat_to_db(active_chat)

            st.markdown(
                """
                <style>
                body:has([data-testid="stChatInput"]) header[data-testid="stHeader"] {
                    background: #0e0f11 !important;
                    background-color: #0e0f11 !important;
                    border-bottom: 1px solid rgba(143, 138, 130, 0.18) !important;
                    height: 60px !important;
                    min-height: 60px !important;
                    max-height: 60px !important;
                    box-sizing: border-box !important;
                    z-index: 999990 !important;
                }
                body:has([data-testid="stChatInput"]) .main .block-container,
                body:has([data-testid="stChatInput"]) [data-testid="stMainBlockContainer"] {
                    padding-top: 80px !important;
                }
                .stDeployButton,
                [data-testid="stDeployButton"] {
                    display: none !important;
                    visibility: hidden !important;
                }
                [data-testid="stToolbar"] {
                    position: fixed !important;
                    top: 12px !important;
                    right: 18px !important;
                    z-index: 999995 !important;
                    height: 36px !important;
                    display: flex !important;
                    align-items: center !important;
                    gap: 8px !important;
                }
                div[data-testid="stElementContainer"]:has(input[aria-label="Chat Title"]) {
                    position: fixed !important;
                    top: 10px !important;
                    left: 64px !important;
                    right: auto !important;
                    transform: none !important;
                    z-index: 999996 !important;
                    height: 40px !important;
                    max-width: none !important;
                    width: calc(100vw - 204px) !important;
                    box-sizing: border-box !important;
                    display: inline-flex !important;
                    flex-direction: row !important;
                    align-items: center !important;
                    justify-content: flex-start !important;
                    gap: 8px !important;
                    pointer-events: none !important;
                }
                body:has([data-testid="stSidebar"][aria-expanded="true"]) div[data-testid="stElementContainer"]:has(input[aria-label="Chat Title"]) {
                    left: calc(21rem + 16px) !important;
                    width: calc(100vw - 21rem - 156px) !important;
                }

                div[data-testid="stElementContainer"]:has(input[aria-label="Chat Title"]) div[data-testid="stTextInput"] {
                    background: transparent !important;
                    background-color: transparent !important;
                    border: none !important;
                    box-shadow: none !important;
                    height: 38px !important;
                    min-height: 38px !important;
                    max-width: min(620px, calc(100% - 120px)) !important;
                    width: min(620px, calc(100% - 120px)) !important;
                    flex: 1 1 620px !important;
                    min-width: 0 !important;
                    display: flex !important;
                    align-items: center !important;
                    justify-content: flex-start !important;
                    pointer-events: auto !important;
                }
                div[data-testid="stElementContainer"]:has(input[aria-label="Chat Title"]) div[data-testid="stTextInput"] > div {
                    background: transparent !important;
                    border: none !important;
                    box-shadow: none !important;
                    width: 100% !important;
                }
                div[data-testid="stElementContainer"]:has(input[aria-label="Chat Title"]) input[aria-label="Chat Title"] {
                    font-size: 21px !important;
                    font-weight: 700 !important;
                    font-family: 'AG', Georgia, serif !important;
                    color: var(--st-text-color, #f8fafc) !important;
                    background: transparent !important;
                    background-color: transparent !important;
                    border: none !important;
                    border: 1px solid transparent !important;
                    padding: 0 10px !important;
                    margin: 0 !important;
                    box-shadow: none !important;
                    border-radius: 8px !important;
                    text-align: left !important;
                    text-overflow: ellipsis !important;
                    white-space: nowrap !important;
                    overflow: hidden !important;
                    line-height: 38px !important;
                    height: 38px !important;
                    min-height: 38px !important;
                    letter-spacing: 0 !important;
                    transition: border-color 0.15s ease, background-color 0.15s ease !important;
                    width: 100% !important;
                    max-width: 620px !important;
                    min-width: 100px !important;
                    box-sizing: border-box !important;
                    cursor: text !important;
                    pointer-events: auto !important;
                }
                div[data-testid="stElementContainer"]:has(input[aria-label="Chat Title"]) input[aria-label="Chat Title"]:hover {
                    background-color: rgba(255, 255, 255, 0.04) !important;
                }
                div[data-testid="stElementContainer"]:has(input[aria-label="Chat Title"]) input[aria-label="Chat Title"]:focus {
                    border-color: rgba(240, 68, 98, 0.55) !important;
                    background-color: rgba(255, 255, 255, 0.04) !important;
                }
                div[data-testid="stElementContainer"]:has(input[aria-label="Chat Title"]) input[aria-label="Chat Title"]:focus {
                    border-bottom: 2px solid rgba(143, 138, 130, 0.8) !important;
                    background-color: rgba(255, 255, 255, 0.05) !important;
                    outline: none !important;
                }

                @media (max-width: 700px) {
                    div[data-testid="stElementContainer"]:has(input[aria-label="Chat Title"]) {
                        left: 56px !important;
                        right: auto !important;
                        width: calc(100vw - 118px) !important;
                        gap: 4px !important;
                    }
                    body:has([data-testid="stSidebar"][aria-expanded="true"]) div[data-testid="stElementContainer"]:has(input[aria-label="Chat Title"]) {
                        left: 56px !important;
                        width: calc(100vw - 118px) !important;
                    }
                    .rag-copy-all-chat-btn { padding: 0 8px !important; }
                    .rag-copy-all-chat-btn .btn-text { display: none !important; }
                }
                #rag-copy-all-chat-wrapper,
                .rag-copy-all-chat-wrapper {
                    flex: 0 0 auto !important;
                    min-width: 0 !important;
                    display: inline-flex !important;
                    align-items: center !important;
                    pointer-events: auto !important;
                }
                .rag-copy-all-chat-btn {
                    pointer-events: auto !important;
                    display: inline-flex !important;
                    align-items: center !important;
                    justify-content: center !important;
                    gap: 6px !important;
                    padding: 0 11px !important;
                    height: 30px !important;
                    background: rgba(255, 255, 255, 0.05) !important;
                    border: 1px solid rgba(143, 138, 130, 0.28) !important;
                    border-radius: 8px !important;
                    color: #c4c4cc !important;
                    font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", sans-serif !important;
                    font-size: 12px !important;
                    font-weight: 500 !important;
                    letter-spacing: 0.01em !important;
                    cursor: pointer !important;
                    transition: all 0.18s cubic-bezier(0.16, 1, 0.3, 1) !important;
                    user-select: none !important;
                    line-height: 1 !important;
                    white-space: nowrap !important;
                    box-shadow: 0 2px 8px rgba(0, 0, 0, 0.2) !important;
                }
                .rag-copy-all-chat-btn:hover {
                    background: rgba(255, 255, 255, 0.1) !important;
                    border-color: rgba(143, 138, 130, 0.5) !important;
                    color: #ffffff !important;
                    transform: translateY(-0.5px) !important;
                }
                .rag-copy-all-chat-btn:active {
                    transform: translateY(0.5px) !important;
                    background: rgba(255, 255, 255, 0.07) !important;
                }
                div[data-testid="stElementContainer"]:has(#rag-copy-all-chat-wrapper:not([data-docked="true"])) {
                    position: fixed !important;
                    top: 17px !important;
                    right: 80px !important;
                    z-index: 999996 !important;
                    height: 0 !important;
                    margin: 0 !important;
                    padding: 0 !important;
                    border: none !important;
                }
                [data-testid="stChatMessageAvatarUser"],
                [data-testid="stChatMessageAvatarAssistant"],
                [data-testid="stChatMessageAvatar"] {
                    display: none !important;
                    visibility: hidden !important;
                }
                </style>
                """,
                unsafe_allow_html=True
            )
            st.text_input(
                "Chat Title",
                value=chat["title"],
                key=f"chat_title_input_{chat['id']}",
                on_change=update_chat_title,
                label_visibility="collapsed"
            )

            chat_export_markdown = export_chat_to_markdown(chat)
            chat_export_b64 = base64.b64encode(chat_export_markdown.encode("utf-8")).decode("ascii")
            st.markdown(
                f"""
                <div class="rag-copy-all-chat-wrapper" id="rag-copy-all-chat-wrapper" data-export-b64="{chat_export_b64}">
                    <button class="rag-copy-all-chat-btn" id="rag-copy-all-chat-btn" title="Copy entire chat to clipboard" aria-label="Copy entire chat" onclick="if(window.copyAllChat){{window.copyAllChat(this);}}else if(parent.copyAllChat){{parent.copyAllChat(this);}}">
                        <svg class="copy-icon" width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                            <rect x="9" y="9" width="13" height="13" rx="2" ry="2"></rect>
                            <path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"></path>
                        </svg>
                        <span class="btn-text">Copy chat</span>
                    </button>
                </div>
                """,
                unsafe_allow_html=True,
            )

        for m_idx, msg in enumerate(messages):
            if msg["role"] == "user":
                st.markdown(
                    f'<div class="user-request-anchor" id="user-req-{chat_id or "new"}-{m_idx}"></div>',
                    unsafe_allow_html=True,
                )
                user_card_component(data={"text": msg["content"], "files": msg.get("files", [])}, key=f"user_msg_{m_idx}_{msg.get('content', '')[:10]}")
            else:
                with st.chat_message("assistant"):
                    stopped = bool(msg.get("stopped"))
                    has_stopped_output = bool(
                        (msg.get("content") or "").strip()
                        or (msg.get("thinking") or "").strip()
                    )
                    if stopped and not has_stopped_output:
                        st.markdown(
                            '<div class="stopped-query-notice" role="status">'
                            '<span class="stopped-query-icon" aria-hidden="true"></span>'
                            '<span>Stopped by user</span></div>',
                            unsafe_allow_html=True,
                        )
                        continue

                    rendered_msg = _render_saved_answer(
                        msg.get("content", ""),
                        msg.get("thinking", None),
                        _sources_for_message_render(msg),
                        msg.get("sig", ""),
                        None if stopped else msg.get("rag_trace"),
                    )
                    if stopped:
                        rendered_msg += (
                            '<div class="stopped-inline-status" role="status">'
                            '<span class="stopped-query-icon" aria-hidden="true"></span>'
                            '<span>Stopped by user</span></div>'
                        )
                    st.markdown(
                        render_agent_response_prefix(
                            worked_for_seconds=None if stopped else msg.get("work_duration_sec")
                        )
                        + rendered_msg + _AGENT_SUFFIX_STREAM,
                        unsafe_allow_html=True,
                    )


    active_state = mgr.active_state(chat_id) if chat_id else None
    if active_state is not None:
        _render_live_active_slot(chat_id, active_state.request_id)
    elif chat_id and (mgr.queued_for_chat(chat_id) or mgr.has_active() or mgr.has_finished()):
        _render_queue_watcher(chat_id)
