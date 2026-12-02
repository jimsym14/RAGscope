import os
import time
from typing import Any, Callable, Dict, List
import streamlit as st

from views import answer_settings
from db import delete_chat_from_db
from request_manager import get_request_manager
from config import MODEL_REGISTRY
from ui.assets import logo_b64

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _style_sidebar_slider_fill(key: str, value: int, minimum: int, maximum: int) -> None:
    """Color the selected part of the current React Aria slider track."""
    percent = max(0.0, min(100.0, 100 * (value - minimum) / (maximum - minimum)))
    st.html(f"""
    <style>
      [data-testid="stSidebar"] .st-key-{key} [data-testid="stSlider"]
      div[data-orientation="horizontal"][style*="position: relative"] > div:first-child {{
        background: linear-gradient(90deg, #ed4763 0%, #ed4763 {percent:.2f}%, #68615e {percent:.2f}%, #68615e 100%) !important;
      }}
    </style>
    """)


def _activate_quick_prompt(prompt: str) -> None:
    """Queue the prompt and move to chat before the next full app run."""
    st.session_state.trigger_prompt = prompt
    st.session_state.current_page = "chat"
    st.query_params["page"] = "chat"


SIDEBAR_SLIDER_DESIGN_HTML = """
<div data-ragscope-hidden="true" style="display:none;height:0;width:0;overflow:hidden;margin:0;padding:0;">
<script>
(function() {
    const doc = (window.parent && window.parent.document) ? window.parent.document : document;
    if (doc._ragscope_slider_design_v3_attached) return;
    doc._ragscope_slider_design_v3_attached = true;

    function decorate() {
        doc.querySelectorAll('[data-testid="stSidebar"] [data-testid="stSlider"]').forEach(function(root) {
            const input = root.querySelector('input[type="range"]');
            const track = root.querySelector('div[data-orientation="horizontal"][style*="position: relative"] > div:first-child');
            if (!input || !track) return;
            const min = Number(input.min), max = Number(input.max), value = Number(input.value);
            if (!Number.isFinite(min) || !Number.isFinite(max) || max <= min || !Number.isFinite(value)) return;

            const rootRect = root.getBoundingClientRect();
            const trackRect = track.getBoundingClientRect();
            root.querySelectorAll('.rag-slider-limit').forEach(function(el) { el.remove(); });
            let readout = root.querySelector('.rag-slider-readout');
            if (!readout) {
                readout = doc.createElement('span');
                readout.className = 'rag-slider-readout';
                readout.setAttribute('aria-hidden', 'true');
                root.appendChild(readout);
            }
            readout.textContent = input.value;

            const step = Number(input.step);
            const divisions = Number.isFinite(step) && step > 0 ? Math.round((max - min) / step) : 0;
            const tickCount = Math.min(32, Math.max(2, divisions + 1));
            let ticks = root.querySelector('.rag-slider-ticks');
            if (!ticks) {
                ticks = doc.createElement('div');
                ticks.className = 'rag-slider-ticks';
                ticks.setAttribute('aria-hidden', 'true');
                root.appendChild(ticks);
            }
            if (ticks.childElementCount !== tickCount) {
                ticks.replaceChildren(...Array.from({length: tickCount}, function() {
                    const tick = doc.createElement('span');
                    tick.className = 'rag-slider-tick';
                    return tick;
                }));
            }
            ticks.style.left = (trackRect.left - rootRect.left) + 'px';
            ticks.style.top = (trackRect.bottom - rootRect.top - 1) + 'px';
            ticks.style.width = trackRect.width + 'px';

            function endcap(name, x) {
                let mark = root.querySelector('.rag-slider-endcap--' + name);
                if (!mark) {
                    mark = doc.createElement('span');
                    mark.className = 'rag-slider-endcap rag-slider-endcap--' + name;
                    mark.setAttribute('aria-hidden', 'true');
                    root.appendChild(mark);
                }
                mark.style.left = (x - rootRect.left) + 'px';
                mark.style.top = (trackRect.top - rootRect.top + trackRect.height / 2 - 3.5) + 'px';
            }
            endcap('min', trackRect.left);
            endcap('max', trackRect.right);

            const percent = Math.max(0, Math.min(100, 100 * (value - min) / (max - min)));
            track.style.setProperty('background', 'linear-gradient(90deg, #ed4763 0%, #ed4763 ' + percent + '%, #68615e ' + percent + '%, #68615e 100%)', 'important');
        });
    }

    let pending = false;
    function schedule() {
        if (pending) return;
        pending = true;
        window.requestAnimationFrame(function() {
            pending = false;
            decorate();
        });
    }
    schedule();
    doc.addEventListener('input', schedule, true);
    doc.addEventListener('change', schedule, true);
    doc.addEventListener('pointermove', schedule, {capture: true, passive: true});
    doc.addEventListener('pointerup', schedule, true);
    window.addEventListener('resize', schedule, {passive: true});
    new MutationObserver(schedule).observe(doc.body, {childList: true, subtree: true});
})();
</script>
</div>
"""


@st.dialog("Environment Configuration (.env)", width="large")
def edit_env_dialog() -> None:

    st.caption("Επεξεργασία κλειδιών API (Azure OpenAI, DeepSeek) και μεταβλητών περιβάλλοντος.")
    env_path = os.path.join(BASE_DIR, ".env")

    current_content = ""
    if os.path.exists(env_path):
        with open(env_path, "r", encoding="utf-8") as f:
            current_content = f.read()

    new_content = st.text_area(
        ".env File Content",
        value=current_content,
        height=240,
        help="Μπορείτε να επεξεργαστείτε άμεσα τις γραμμές του αρχείου .env (KEY=VALUE)."
    )

    col_s1, col_s2 = st.columns([1, 1])
    with col_s1:
        if st.button("Save & Reload", type="primary", width="stretch", icon=":material/save:"):
            with open(env_path, "w", encoding="utf-8") as f:
                f.write(new_content.strip() + "\n")
            try:
                from dotenv import load_dotenv
                load_dotenv(env_path, override=True)
            except Exception:
                pass
            st.success("Το αρχείο .env αποθηκεύτηκε και φορτώθηκε επιτυχώς!")
            time.sleep(0.5)
            st.rerun()
    with col_s2:
        if st.button("Close", type="secondary", width="stretch", icon=":material/close:"):
            st.rerun()


SIDEBAR_DELETE_ANIMATION_HTML = """
<div data-ragscope-hidden="true" style="display:none;height:0;width:0;overflow:hidden;margin:0;padding:0;">
<script>
(function() {
    function setupDeleteAnimation() {
        const doc = (window.parent && window.parent.document) ? window.parent.document : document;
        if (doc._ragscope_del_attached) return;
        doc._ragscope_del_attached = true;

        function markDeleting(el) {
            if (!el) return;
            const btn = el.closest('button');
            if (!btn) return;
            const delContainer = btn.closest('div[class*="st-key-chat_del_"]');
            const hasDelKey = (btn.getAttribute('key') || '').startsWith('chat_del_') || (btn.id || '').includes('chat_del_');
            if (!delContainer && !hasDelKey) return;

            const row = btn.closest('div[data-testid="stHorizontalBlock"]');
            if (row) {
                row.classList.add('chat-item-deleting');
                btn.style.pointerEvents = 'none';
            }
        }

        doc.addEventListener('click', function(e) {
            const target = e.target;
            window.setTimeout(function() { markDeleting(target); }, 0);
        }, true);
    }
    setupDeleteAnimation();
})();
</script>
</div>
"""

def render_sidebar(
    models: List[str],
    test_prompts: List[Dict[str, Any]],
    on_model_change: Callable[[], None],
    current_page: str
) -> None:

    with st.sidebar:
        st.html(SIDEBAR_SLIDER_DESIGN_HTML, unsafe_allow_javascript=True)
        if logo_b64:
            st.markdown(
                f'<div class="sidebar-logo-container">'
                f'<img src="data:image/svg+xml;base64,{logo_b64}" class="sidebar-logo-img" alt="RAGscope"/>'
                f'</div>',
                unsafe_allow_html=True
            )

        st.markdown('<div class="sidebar-section-title">Navigation</div>', unsafe_allow_html=True)
        col_nav1, col_nav2 = st.columns(2)
        with col_nav1:
            indexing_active = bool(st.session_state.get("indexing_active", False))
            chat_label = "Indexing…" if indexing_active else "Chat"
            chat_icon = ":material/progress_activity:" if indexing_active else ":material/chat:"
            if st.button(chat_label, icon=chat_icon, key="nav_btn_chat", width="stretch", disabled=indexing_active, type="primary" if current_page == "chat" else "secondary"):
                if st.session_state.current_page != "chat":
                    st.session_state.current_page = "chat"
                    st.query_params["page"] = "chat"
                    st.rerun()
        with col_nav2:
            if st.button("Evaluation", icon=":material/leaderboard:", key="nav_btn_eval", width="stretch", disabled=indexing_active, type="primary" if current_page == "evaluation" else "secondary"):
                if st.session_state.current_page != "evaluation":
                    st.session_state.current_page = "evaluation"
                    st.query_params["page"] = "evaluation"
                    st.rerun()

        if st.button(
            "Knowledge base",
            icon=":material/database:",
            key="nav_btn_knowledge",
            width="stretch",
            type="primary" if current_page == "knowledge" else "secondary",
        ):
            if current_page != "knowledge":
                st.session_state.current_page = "knowledge"
                st.query_params["page"] = "knowledge"
                st.rerun()

        if current_page == "knowledge" and indexing_active:
            st.caption("Indexing is running in the main workspace.")
            st.markdown(
                """<style>
                @keyframes ragscope-busy-spin { to { transform: rotate(360deg); } }
                [data-testid="stSidebar"] .st-key-nav_btn_chat .material-symbols-rounded,
                [data-testid="stSidebar"] [class*="st-key-prompt_btn_"] .material-symbols-rounded {
                    animation: ragscope-busy-spin 1s linear infinite !important;
                }
                </style>""",
                unsafe_allow_html=True,
            )
            with st.expander("Quick prompts", expanded=True, icon=":material/bolt:"):
                for tp in test_prompts:
                    st.button(
                        f"{tp['label']}",
                        key=f"prompt_btn_{tp['id']}",
                        width="stretch",
                        icon=":material/progress_activity:",
                        disabled=True,
                    )
            return

        if current_page != "knowledge":
            if st.button("New Conversation", icon=":material/add:", type="primary", width="stretch"):
                st.session_state.active_id = None
                if st.query_params.get("chat"):
                    del st.query_params["chat"]
                if st.session_state.current_page != "chat":
                    st.session_state.current_page = "chat"
                    st.query_params["page"] = "chat"
                st.rerun()

            st.markdown('<div class="sidebar-section-title">Conversations</div>', unsafe_allow_html=True)
            chats_list = st.session_state.get("chats", [])
            if chats_list:
                st.html(SIDEBAR_DELETE_ANIMATION_HTML, unsafe_allow_javascript=True)
                chat_container = st.container(height=220) if len(chats_list) > 5 else st.container()
                with chat_container:
                    for c in reversed(chats_list):
                        col1, col2 = st.columns([0.82, 0.18], gap="small", vertical_alignment="center")
                        is_active = c["id"] == st.session_state.get("active_id") and current_page == "chat"
                        display_title = c.get("title", "Conversation")

                        with col1:
                            if st.button(
                                display_title,
                                key=f"chat_nav_{c['id']}",
                                icon=":material/chat_bubble:",
                                width="stretch",
                                type="primary" if is_active else "secondary"
                            ):
                                st.session_state.active_id = c["id"]
                                st.query_params["chat"] = c["id"]
                                if st.session_state.current_page != "chat":
                                    st.session_state.current_page = "chat"
                                    st.query_params["page"] = "chat"
                                st.rerun()
                        with col2:
                            if st.button("", key=f"chat_del_{c['id']}", icon=":material/delete:", width="stretch"):
                                active_chat_id = st.session_state.get("active_id")
                                url_chat_id = st.query_params.get("chat")
                                was_viewing_deleted_chat = (
                                    current_page == "chat"
                                    and (
                                        active_chat_id == c["id"]
                                        or url_chat_id == c["id"]
                                    )
                                )



                                get_request_manager().cancel_chat(c["id"])
                                delete_chat_from_db(c["id"])
                                st.session_state.chats = [chat for chat in chats_list if chat["id"] != c["id"]]
                                if active_chat_id == c["id"]:
                                    st.session_state.active_id = None
                                if url_chat_id == c["id"]:
                                    del st.query_params["chat"]
                                if was_viewing_deleted_chat:
                                    st.session_state.active_id = None
                                    st.query_params["page"] = "chat"
                                    st.session_state.current_page = "chat"
                                    st.session_state.chat_flash_message = "Chat deleted. You’re on a fresh conversation."
                                st.rerun()
            else:
                st.caption("No past conversations.")

        st.markdown('<div class="sidebar-section-title">RAG Configuration</div>', unsafe_allow_html=True)
        with st.expander("Model & generation", expanded=True):
            col_m1, col_m2 = st.columns([0.84, 0.16], gap="small", vertical_alignment="bottom")
            with col_m1:
                _model_key = answer_settings.mirror_key("sb_", "selected_model")

                def _on_sidebar_model():
                    st.session_state["selected_model"] = st.session_state[_model_key]
                    on_model_change()
                    answer_settings.bump_version()

                st.selectbox("LLM Model", models, key=_model_key, on_change=_on_sidebar_model)
            with col_m2:
                from config import get_available_ollama_models
                if st.button("", icon=":material/refresh:", key="btn_refresh_ollama_models", help="Refresh local Ollama models"):
                    refreshed = get_available_ollama_models(force_refresh=True)
                    if refreshed:
                        st.session_state["ollama_models"] = refreshed
                        cur_m = st.session_state.get("selected_model")
                        if cur_m not in refreshed:
                            st.session_state["selected_model"] = "llama3.1:8b" if "llama3.1:8b" in refreshed else refreshed[0]
                    answer_settings.bump_version()
                    st.rerun()

            cur_model = st.session_state.get("selected_model", models[0] if models else "")
            m_meta = MODEL_REGISTRY.get(cur_model, {})
            has_thinking = m_meta.get("has_thinking", False)

            if has_thinking:
                THINKING_BUDGET_OPTIONS = [512, 768, 1024]
                THINKING_BUDGET_LABELS = {
                    512: "Short (512)",
                    768: "Balanced (768)",
                    1024: "Extended (1024)"
                }
                st.radio(
                    "Maximum thinking",
                    options=THINKING_BUDGET_OPTIONS,
                    format_func=lambda x: THINKING_BUDGET_LABELS.get(x, str(x)),
                    horizontal=True,
                    key=answer_settings.mirror_key("sb_", "max_thinking"),
                    on_change=lambda: st.session_state.__setitem__(
                        "max_thinking", st.session_state[answer_settings.mirror_key("sb_", "max_thinking")]),
                    help="Safety token budget for reasoning & generation."
                )

            st.slider(
                "Context window (tokens)",
                min_value=2048,
                max_value=32768,
                step=1024,
                key=answer_settings.mirror_key("sb_", "context_window"),
                on_change=lambda: st.session_state.__setitem__(
                    "context_window", st.session_state[answer_settings.mirror_key("sb_", "context_window")]),
                help="More context can improve long-document answers, but uses more memory. Model defaults are selected automatically.",
            )
            _style_sidebar_slider_fill(answer_settings.mirror_key("sb_", "context_window"), int(st.session_state.get("context_window", 8192)), 2048, 32768)

            def _on_timeout_toggle():
                if not st.session_state.get("enable_timeout"):
                    st.session_state["request_timeout"] = 0
                elif int(st.session_state.get("request_timeout", 0) or 0) < 30:
                    st.session_state["request_timeout"] = 120

            enable_to = st.toggle("Enable Request Timeout", key="enable_timeout", on_change=_on_timeout_toggle)
            if enable_to:
                st.slider(
                    "Timeout limit (seconds)",
                    min_value=30,
                    max_value=600,
                    value=120,
                    step=30,
                    key="request_timeout",
                    help="How long to wait before stopping a slow model response. Turn the timeout off to wait without a limit.",
                )
                _style_sidebar_slider_fill("request_timeout", int(st.session_state.get("request_timeout", 120)), 30, 600)

        answer_settings.ensure_defaults()
        with st.expander("Profile", expanded=True):
            answer_settings.render_profile("sb_")
        with st.expander("Search", expanded=False):
            answer_settings.render_search("sb_", models)

        with st.expander("Quick prompts", expanded=False, icon=":material/bolt:"):
            st.caption("Choose a prompt to try with the active model:")
            for tp in test_prompts:
                st.button(
                    f"{tp['label']}",
                    key=f"prompt_btn_{tp['id']}",
                    width="stretch",
                    disabled=indexing_active,
                    on_click=_activate_quick_prompt,
                    args=(tp["prompt"],),
                )

        st.markdown("<div style='margin-top: 14px;'></div>", unsafe_allow_html=True)
        if st.button("Edit .env Keys", icon=":material/key:", width="stretch", key="sidebar_edit_env_btn", help="Επεξεργασία API keys και μεταβλητών περιβάλλοντος (.env)"):
            edit_env_dialog()
