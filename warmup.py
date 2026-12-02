"""Load the heavy parts of the app in the background as soon as the server starts.

Importing the RAG stack (torch, sentence-transformers, chromadb, LlamaIndex) and loading
the embedding and reranker models takes tens of seconds, more when the environment sits
on an external drive. Without this, that cost lands on the first question or the first
visit to Knowledge base / Evaluation, while the UI is busy refreshing.

``start()`` is safe to call on every Streamlit rerun: the work runs once per process.
``status()`` tells the UI whether everything is ready.
"""
from __future__ import annotations

import threading
import time
import warnings
from typing import Dict

_lock = threading.Lock()
_state: Dict[str, object] = {"status": "idle", "step": "", "seconds": 0.0, "error": ""}


def _run() -> None:
    started = time.time()
    steps = (
        ("Loading search engine", lambda: __import__("document_pipeline")),
        ("Loading chat pipeline", lambda: __import__("chat_pipeline")),
        ("Loading embedding model", lambda: __import__("document_pipeline").get_shared_embedding_model()),
        ("Loading reranker", lambda: __import__("document_pipeline").load_reranker()),
        ("Opening knowledge base", lambda: __import__("document_pipeline").get_chatbot_collection()),
        ("Preparing pages", lambda: (__import__("views.evaluation_view"), __import__("views.knowledge_view"))),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for label, fn in steps:
            with _lock:
                _state["step"] = label
            try:
                fn()
            except Exception as exc:  # a failed step must not stop the others
                with _lock:
                    _state["error"] = f"{label}: {type(exc).__name__}: {exc}"
    with _lock:
        _state.update(status="ready", step="", seconds=round(time.time() - started, 1))


def start() -> None:
    with _lock:
        if _state["status"] != "idle":
            return
        _state["status"] = "warming"
    threading.Thread(target=_run, name="ragscope-warmup", daemon=True).start()


def status() -> Dict[str, object]:
    with _lock:
        return dict(_state)
