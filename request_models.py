from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Dict, List, Optional, Tuple

STATUS_QUEUED = "queued"
STATUS_RUNNING = "running"
STATUS_STOPPING = "stopping"
STATUS_DONE = "done"
STATUS_STOPPED = "stopped"
STATUS_FAILED = "failed"
STATUS_SKIPPED = "skipped"

HYDE_OFF = "off"
HYDE_MONOLITHIC = "monolithic"
HYDE_DECOUPLED = "decoupled"

HistoryTurn = Tuple[str, str]


def resolve_hyde_mode(
    use_hyde: bool,
    selected_model: str,
    hyde_model: Optional[str] = None,
    use_hyde_lite: bool = False,
) -> Tuple[str, Optional[str]]:

    if isinstance(selected_model, bool) and isinstance(hyde_model, str):
        legacy_use_lite = selected_model
        actual_selected = hyde_model
        actual_hyde = use_hyde_lite if isinstance(use_hyde_lite, str) else None
        if not use_hyde and not legacy_use_lite:
            return HYDE_OFF, None
        target = actual_hyde or actual_selected
        return (HYDE_MONOLITHIC if target == actual_selected else HYDE_DECOUPLED), target

    if not use_hyde and not use_hyde_lite:
        return HYDE_OFF, None

    target_model = hyde_model or selected_model
    if target_model == selected_model:
        return HYDE_MONOLITHIC, target_model
    return HYDE_DECOUPLED, target_model


def history_from_messages(messages: List[Dict[str, Any]], memory_enabled: bool) -> Tuple[HistoryTurn, ...]:
    if not memory_enabled:
        return tuple()
    history: List[HistoryTurn] = []
    for message in messages:
        role = str(message.get("role") or "")
        content = str(message.get("content") or "")
        if role == "user":
            history.append(("user", content))
        elif role == "assistant":
            history.append(("assistant", content))


    exchanges: List[List[HistoryTurn]] = []
    pending_user: Optional[HistoryTurn] = None
    for turn in history:
        if turn[0] == "user":
            if pending_user is not None:
                exchanges.append([pending_user])
            pending_user = turn
        elif pending_user is not None:
            exchanges.append([pending_user, turn])
            pending_user = None
    if pending_user is not None:
        exchanges.append([pending_user])

    # Limit the history sent to the model.
    token_budget = 1200
    remaining = token_budget
    selected: List[List[HistoryTurn]] = []
    for exchange in reversed(exchanges[-4:]):
        trimmed_exchange: List[HistoryTurn] = []
        exchange_cost = 0
        for role, content in exchange:
            char_limit = 800 if role == "user" else 2200
            if len(content) > char_limit:
                keep_start = int(char_limit * 0.75)
                keep_end = char_limit - keep_start
                content = content[:keep_start] + "\n[…middle trimmed…]\n" + content[-keep_end:]
            exchange_cost += (len(content) + 3) // 4
            trimmed_exchange.append((role, content))
        if exchange_cost > remaining:
            break
        selected.append(trimmed_exchange)
        remaining -= exchange_cost

    return tuple(turn for exchange in reversed(selected) for turn in exchange)


@dataclass(frozen=True)
class RequestSnapshot:
    request_id: str
    chat_id: str
    prompt: str
    clean_prompt: str
    model: str
    context_window: int
    max_thinking: int
    num_predict: int
    has_thinking: bool
    use_bm25: bool
    use_reranker: bool
    hyde_mode: str
    hyde_model: Optional[str]
    top_k: int
    retrieval_k: int
    memory_enabled: bool
    chat_history: Tuple[HistoryTurn, ...]
    file_includes: Tuple[str, ...]
    file_excludes: Tuple[str, ...]
    request_timeout: float
    enable_timeout: bool
    system_prompt: str
    uploaded_file_names: Tuple[str, ...]
    chunk_size: int
    created_at: float
    hyde_num_predict: int = 160
    auto_entity_year_scope: bool = False

    uploaded_context_chunks: Tuple[Dict[str, Any], ...] = ()
    # Retrieval mode ("adaptive" | "manual" | "thesis"), reader profile and thesis preset.
    retrieval_mode: str = "adaptive"
    profile: str = "analyst"
    thesis_preset: str = "CFG-3"
    custom_sections: Tuple[str, ...] = ()
    custom_style: str = ""

    @property
    def use_hyde(self) -> bool:
        return self.hyde_mode == HYDE_MONOLITHIC

    @property
    def use_hyde_lite(self) -> bool:
        return self.hyde_mode == HYDE_DECOUPLED


@dataclass
class RequestState:
    request_id: str
    chat_id: str
    status: str = STATUS_QUEUED
    partial_text: str = ""
    rag_stage: str = ""
    live_process_steps: List[str] = field(default_factory=list)
    rag_trace: Optional[Dict[str, Any]] = None
    error: str = ""
    result: Optional["RequestResult"] = None


@dataclass
class RequestResult:
    request_id: str
    chat_id: str
    status: str
    snapshot: RequestSnapshot
    final_answer: str = ""
    thinking_text: Optional[str] = None
    has_thinking: bool = False
    full_response_text: str = ""
    sources: List[Dict[str, Any]] = field(default_factory=list)
    retrieved_files: List[str] = field(default_factory=list)
    retrieved_chunks: List[Dict[str, Any]] = field(default_factory=list)
    sig: str = ""
    rag_trace: Optional[Dict[str, Any]] = None
    work_duration_sec: float = 0.0
    analytics: Optional[Dict[str, Any]] = None
    error: str = ""
    stopped: bool = False


@dataclass
class RequestRuntime:
    index: Any
    template: Any
    reranker: Any = None


def copy_snapshot(snapshot: RequestSnapshot, **changes: Any) -> RequestSnapshot:
    return replace(snapshot, **changes)
