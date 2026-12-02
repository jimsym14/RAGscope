"""Answer settings: reader profile, search setup and (in the chat dialog) the model.

The same controls appear in the sidebar and in the chat's settings dialog. Both use
their own widget keys and write every change back to the canonical session keys, which the
pipeline reads. See _Binder for how the two copies stay in step.
"""
from __future__ import annotations

from typing import Any, Callable, Optional

import streamlit as st

import retrieval_policy as rp

PROFILE_OPTIONS = list(rp.PROFILES) + [rp.CUSTOM_PROFILE]
MODE_LABELS = {"adaptive": "Adaptive", "manual": "Manual", "thesis": "Thesis"}
CONTEXT_OPTIONS = [3, 4, 5, 6, 8, 10, 15]
CANDIDATE_OPTIONS = [10, 15, 20, 30, 40]


def profile_label(pid: str) -> str:
    return "Custom" if pid == rp.CUSTOM_PROFILE else rp.PROFILES[pid].label


def current_summary() -> tuple[str, str]:
    """('Analyst', 'Adaptive search') for chips and headers."""
    pid = st.session_state.get("user_profile") or rp.DEFAULT_PROFILE
    mode = st.session_state.get("retrieval_mode") or "adaptive"
    if mode == "thesis":
        mode_text = f"Thesis {st.session_state.get('thesis_preset') or 'CFG-3'}"
    else:
        mode_text = f"{MODE_LABELS.get(mode, 'Adaptive')} search"
    return profile_label(pid if pid in PROFILE_OPTIONS else rp.DEFAULT_PROFILE), mode_text


VERSION_KEY = "_answer_settings_version"


def bump_version() -> None:
    """Rebuild every mirrored widget on the next run so it shows the saved values."""
    st.session_state[VERSION_KEY] = int(st.session_state.get(VERSION_KEY, 0)) + 1


def mirror_key(prefix: str, name: str) -> str:
    """Key for a copy of a canonical setting. The key changes with the settings version, so
    after a change made elsewhere (the dialog, a model preset) the copy is created fresh
    from the canonical value instead of keeping what the browser last held."""
    key = f"{prefix}{name}__v{int(st.session_state.get(VERSION_KEY, 0))}"
    if key not in st.session_state and name in st.session_state:
        st.session_state[key] = st.session_state[name]
    return key


class _Binder:
    """Creates widgets bound to mirrored keys that write back to the canonical key.

    The sidebar uses prefix "sb_", the chat dialog "dlg_". A change in the dialog bumps the
    version so the sidebar copies are rebuilt; a change in the sidebar needs no bump, since
    the dialog copies its values in each time it opens."""

    def __init__(self, prefix: str, after_change: Optional[Callable[[str], None]] = None):
        self.prefix = prefix
        self.after_change = after_change

    def key(self, name: str) -> str:
        if self.prefix == "dlg_":
            # Fresh copy every run while the dialog is open.
            key = f"{self.prefix}{name}"
            if name in st.session_state:
                st.session_state[key] = st.session_state[name]
            return key
        return mirror_key(self.prefix, name)

    def current(self, name: str):
        return st.session_state.get(name)

    def callback(self, name: str):
        def sync():
            key = f"{self.prefix}{name}" if self.prefix == "dlg_" else mirror_key(self.prefix, name)
            st.session_state[name] = st.session_state.get(key)
            if self.after_change:
                self.after_change(name)
            if self.prefix == "dlg_":
                bump_version()

        return {"on_change": sync}


def render_profile(prefix: str = "sb_") -> None:
    b = _Binder(prefix)
    if (st.session_state.get("user_profile") or "") not in PROFILE_OPTIONS:
        st.session_state["user_profile"] = rp.DEFAULT_PROFILE
    st.selectbox(
        "Profile", PROFILE_OPTIONS, format_func=profile_label, key=b.key("user_profile"), label_visibility="collapsed",
        help="Ready-made readers set which filing sections are preferred and how answers are written. "
             "Custom lets you set both yourself.",
        **b.callback("user_profile"),
    )
    pid = st.session_state.get("user_profile")
    if pid == rp.CUSTOM_PROFILE:
        st.multiselect(
            "Prefer sections", list(rp.SECTION_CHOICES), format_func=rp.SECTION_CHOICES.get,
            key=b.key("custom_sections"), placeholder="No preference", **b.callback("custom_sections"),
        )
        st.text_area(
            "Answer instructions", key=b.key("custom_style"), height=90,
            placeholder="For example: state figures in $ millions with the fiscal year, then one line on the driver.",
            **b.callback("custom_style"),
        )
    else:
        st.caption(rp.PROFILES[pid].focus + ".")


def render_search(prefix: str = "sb_", models: Optional[list] = None) -> None:
    b = _Binder(prefix)
    st.segmented_control(
        "Search setup", list(MODE_LABELS), format_func=MODE_LABELS.get, key=b.key("retrieval_mode"),
        label_visibility="collapsed",
        selection_mode="single", required=True, width="stretch",
        help="Adaptive picks the setup for each question. Manual uses your settings. "
             "Thesis runs a configuration exactly as evaluated in the thesis.",
        **b.callback("retrieval_mode"),
    )
    mode = st.session_state.get("retrieval_mode") or "adaptive"

    if mode == "thesis":
        st.selectbox(
            "Configuration", list(rp.THESIS_PRESETS),
            format_func=lambda cid: rp.THESIS_PRESETS[cid]["label"], key=b.key("thesis_preset"),
            **b.callback("thesis_preset"),
        )
        return

    if mode == "adaptive":
        st.caption("3 passages for one figure, one per year for comparisons, 5 for why/how questions.")
    else:
        col_a, col_b = st.columns(2, gap="small")
        with col_a:
            st.selectbox("Candidates", CANDIDATE_OPTIONS, key=b.key("retrieval_k"),
                         help="Passages retrieved before reranking.", **b.callback("retrieval_k"))
        with col_b:
            st.selectbox("Passages used", CONTEXT_OPTIONS, key=b.key("top_k"),
                         help="Passages given to the model.", **b.callback("top_k"))
        st.toggle("Keyword search (BM25)", key=b.key("use_bm25"), **b.callback("use_bm25"))
        st.toggle("Reranker", key=b.key("use_reranker"), **b.callback("use_reranker"))
        st.toggle("Prioritize company and year", key=b.key("auto_entity_year_scope"),
                  **b.callback("auto_entity_year_scope"))

    st.toggle(
        "HyDE", key=b.key("use_hyde"),
        help="Drafts a hypothetical passage before searching. Slower; in Adaptive it runs only for why/how questions.",
        **b.callback("use_hyde"),
    )
    if st.session_state.get("use_hyde") and models:
        if st.session_state.get("hyde_model") not in models:
            st.session_state["hyde_model"] = st.session_state.get("selected_model", models[0])
        st.selectbox("HyDE model", models, key=b.key("hyde_model"),
                     help="A smaller model than the answer model gives the faster CFG-4-LITE setup.",
                     **b.callback("hyde_model"))


def render_model(prefix: str, models: list, on_model_change: Callable[[], None]) -> None:
    """Model choice for the chat dialog (the sidebar keeps its own model section)."""
    def after(name: str) -> None:
        if name == "selected_model":
            on_model_change()

    b = _Binder(prefix, after_change=after)
    if models:
        st.selectbox("Model", models, key=b.key("selected_model"), label_visibility="collapsed",
                     **b.callback("selected_model"))
    st.slider("Context window (tokens)", min_value=2048, max_value=32768, step=1024,
              key=b.key("context_window"), **b.callback("context_window"))


def ensure_defaults() -> None:
    defaults: dict[str, Any] = {
        "user_profile": rp.DEFAULT_PROFILE, "retrieval_mode": "adaptive", "thesis_preset": "CFG-3",
        "custom_sections": [], "custom_style": "", "retrieval_k": 15, "top_k": 3,
        "use_bm25": False, "use_reranker": False, "use_hyde": False, "auto_entity_year_scope": True,
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)
    if st.session_state.get("top_k") not in CONTEXT_OPTIONS:
        st.session_state["top_k"] = min(CONTEXT_OPTIONS, key=lambda v: abs(v - int(st.session_state.get("top_k") or 3)))
    if st.session_state.get("retrieval_k") not in CANDIDATE_OPTIONS:
        st.session_state["retrieval_k"] = 15


def apply_model_change() -> None:
    """Same as app.on_model_change: load the chosen model's benchmark presets."""
    from config import MODEL_BENCHMARK_PRESETS

    new_model = st.session_state.get("selected_model")
    if new_model and new_model != st.session_state.get("_last_configured_model"):
        for key, value in MODEL_BENCHMARK_PRESETS.get(new_model, {}).items():
            st.session_state[key] = value
        st.session_state["_last_configured_model"] = new_model
        bump_version()


@st.dialog("Answer settings", width="medium", on_dismiss="rerun")
def settings_dialog() -> None:
    """Everything that shapes an answer, reachable from the chat."""
    models = st.session_state.get("_available_models") or []
    ensure_defaults()
    st.markdown('<p class="as-dialog-section">Profile</p>', unsafe_allow_html=True)
    render_profile("dlg_")
    st.markdown('<p class="as-dialog-section">Search</p>', unsafe_allow_html=True)
    render_search("dlg_", models)
    st.markdown('<p class="as-dialog-section">Model</p>', unsafe_allow_html=True)
    render_model("dlg_", models, apply_model_change)
    st.caption("Changes apply to the next question. The sidebar shows the same settings.")
