import os
import streamlit as st

from config import (
    CHROMA_PATH,
    DB_PATH,
    MODEL_BENCHMARK_PRESETS,
    get_available_ollama_models,
)
from db import (
    get_chat_by_id,
    init_db,
    load_chats_from_db,
)
from prompts import load_test_prompts
from ui.assets import (
    favicon_path,
    load_css,
    render_loading_screen,
)
from views.sidebar_view import render_sidebar
import warmup

PAGE_SWITCH_SCRIPT = "<script>" + open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "ui", "page_switch.js"), encoding="utf-8").read() + "</script>"

warmup.start()  # load models and heavy pages in the background, once per server

init_db()

st.set_page_config(
    page_title="RAGscope · Financial filings",
    page_icon=favicon_path if os.path.exists(favicon_path) else "🍏",
    layout="wide",
    initial_sidebar_state="expanded",
)

load_css()

test_prompts = load_test_prompts()
MODELS = get_available_ollama_models()
st.session_state["_available_models"] = MODELS
DEFAULT_MODEL = "llama3.1:8b" if "llama3.1:8b" in MODELS else (MODELS[0] if MODELS else "llama3.1:8b")

if "chats" not in st.session_state:
    st.session_state.chats = load_chats_from_db()
if "active_id" not in st.session_state:
    st.session_state.active_id = None
if "trigger_prompt" not in st.session_state:
    st.session_state.trigger_prompt = None
if "rag_mode" not in st.session_state:
    st.session_state.rag_mode = "Advanced RAG"
if "sidebar_uploader_key" not in st.session_state:
    st.session_state.sidebar_uploader_key = 0

# Settings that live in widgets. Streamlit drops a widget's value from session state on
# any run where that widget isn't drawn (another page, a collapsed section), and the
# preset loop below would then silently refill it with the model's defaults. Re-assigning
# each value at the top of every run keeps the user's choices across pages.
PERSISTENT_SETTING_KEYS = (
    "selected_model", "context_window", "enable_timeout", "request_timeout", "max_thinking",
    "use_bm25", "use_reranker", "top_k", "use_hyde", "hyde_model", "hyde_num_predict",
    "auto_entity_year_scope", "ui_file_includes", "ui_file_excludes", "user_profile",
    "retrieval_mode", "thesis_preset", "evaluation_tabs",
)
st.session_state.setdefault("auto_entity_year_scope", True)
st.session_state.setdefault("retrieval_mode", "adaptive")
st.session_state.setdefault("user_profile", "analyst")
st.session_state.setdefault("thesis_preset", "CFG-3")
# A segmented control can be cleared by clicking the selected option; fall back to defaults.
for _key, _default in (("retrieval_mode", "adaptive"), ("user_profile", "analyst")):
    if not st.session_state.get(_key):
        st.session_state[_key] = _default
for _key in PERSISTENT_SETTING_KEYS:
    if _key in st.session_state:
        st.session_state[_key] = st.session_state[_key]

if "selected_model" not in st.session_state or st.session_state.selected_model not in MODELS:
    st.session_state.selected_model = DEFAULT_MODEL
    st.session_state._last_configured_model = DEFAULT_MODEL
    preset = MODEL_BENCHMARK_PRESETS.get(DEFAULT_MODEL, {})
    for k, v in preset.items():
        st.session_state[k] = v

if "_last_configured_model" not in st.session_state:
    st.session_state._last_configured_model = st.session_state.selected_model

for k, v in MODEL_BENCHMARK_PRESETS.get(st.session_state.selected_model, {}).items():
    if k not in st.session_state:
        st.session_state[k] = v


def on_model_change():

    new_model = st.session_state.get("selected_model")
    if new_model and new_model != st.session_state.get("_last_configured_model"):
        preset = MODEL_BENCHMARK_PRESETS.get(new_model, {})
        for k, v in preset.items():
            st.session_state[k] = v
        st.session_state._last_configured_model = new_model
        st.session_state["_answer_settings_version"] = int(st.session_state.get("_answer_settings_version", 0)) + 1


if st.session_state.get("selected_model") != st.session_state.get("_last_configured_model"):
    on_model_change()


init_page = st.query_params.get("page", None)
if init_page == "visualizer":
    # Keep old bookmarks working after vector exploration moved into Knowledge base.
    init_page = "knowledge"
if st.session_state.get("indexing_active"):
    # Prevent a direct URL change from exposing chat during an active index job.
    init_page = "knowledge"
if st.session_state.get("current_page") == "visualizer":
    st.session_state.current_page = "knowledge"
if "current_page" not in st.session_state:
    if init_page in ["chat", "evaluation", "knowledge"]:
        st.session_state.current_page = init_page
    else:
        st.session_state.current_page = "chat"

if init_page in ["chat", "evaluation", "knowledge"]:
    st.session_state.current_page = init_page




url_chat_id = st.query_params.get("chat")
if url_chat_id:
    if get_chat_by_id(url_chat_id):
        st.session_state.active_id = url_chat_id
    elif st.session_state.current_page == "chat":
        st.session_state.active_id = None
        del st.query_params["chat"]

current_page = st.session_state.current_page

if st.query_params.get("page") != current_page:
    st.query_params["page"] = current_page

if current_page != "chat":
    suppress_chat_css = (
        "<style>"
        '#nav-arrows, .nav-arrows-container, '
        '[data-testid="stChatMessage"], .stChatMessage, .user-card-root, .thought-accordion, .agent-msg-container, .user-request-anchor, '
        '[data-testid="stChatInput"], .stChatInput, [data-testid="stBottom"], [data-testid="stBottomBlockContainer"], .stBottom, div:has(> [data-testid="stBottomBlockContainer"]) {'
        " display: none !important; visibility: hidden !important; height: 0 !important; min-height: 0 !important; padding: 0 !important; margin: 0 !important; pointer-events: none !important; "
        "}"
        '.stMainBlockContainer, [data-testid="stAppViewBlockContainer"] { padding-bottom: 2.5rem !important; }'
        "</style>"
        "<script>"
        "(function() {"
        "  try {"
        "    if (window.parent && window.parent.document) {"
        "      const el = window.parent.document.getElementById('nav-arrows');"
        "      if (el) el.remove();"
        "    }"
        "  } catch(e) {}"
        "})();"
        "</script>"
    )
    st.markdown(suppress_chat_css, unsafe_allow_html=True)

# Page switches: hide the previous page's faded elements, reset scroll and show a thin
# progress line until the new page has drawn (ui/page_switch.js, installed once).
st.markdown(f'<div class="rag-page-marker" data-page="{current_page}"></div>', unsafe_allow_html=True)
st.iframe(PAGE_SWITCH_SCRIPT, height=1)

render_sidebar(MODELS, test_prompts, on_model_change, current_page)

if st.session_state.get("chat_flash_message"):
    st.toast(st.session_state.pop("chat_flash_message"), icon="🗑️")

if current_page == "evaluation":
    try:
        from views.evaluation_view import render_evaluation_view

        render_evaluation_view(None)
    except Exception as exc:
        st.info(
            "The evaluation workspace needs the project dependencies. "
            "Install them with `pip install -r requirements.txt`, then restart the app."
        )
        with st.expander("Dependency details"):
            st.code(str(exc))

elif current_page == "knowledge":
    from views.knowledge_view import render_knowledge_view

    render_knowledge_view()

else:
    try:
        from views.chat_view import render_chat_view

        render_chat_view()
    except Exception as exc:
        st.info(
            "The chat workspace needs the project dependencies. "
            "Install them with `pip install -r requirements.txt`, then restart the app."
        )
        with st.expander("Dependency details"):
            st.code(str(exc))
