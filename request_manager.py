from __future__ import annotations

import threading
import time
from collections import deque
from typing import Any, Callable, Deque, Dict, List, Optional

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
    RequestState,
)

Executor = Callable[..., RequestResult]

_DEFAULT_MANAGER: Optional["RequestManager"] = None
_DEFAULT_MANAGER_GUARD = threading.Lock()


class RequestManager:
    def __init__(self, executor: Optional[Executor] = None) -> None:
        self._executor = executor
        self._lock = threading.RLock()
        self._cv = threading.Condition(self._lock)
        self._queue: Deque[str] = deque()
        self._requests: Dict[str, _ManagedRequest] = {}
        self._active_id: Optional[str] = None
        self._finished: Deque[str] = deque()
        self._completed: Dict[str, RequestResult] = {}
        self._thread: Optional[threading.Thread] = None
        self._shutdown = False

    def start(self) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._shutdown = False
            self._thread = threading.Thread(target=self._loop, name="ragscope-request-worker", daemon=True)
            self._thread.start()

    def shutdown(self, wait: bool = False) -> None:
        with self._cv:
            self._shutdown = True
            if self._active_id and self._active_id in self._requests:
                self._requests[self._active_id].cancel_event.set()
                self._requests[self._active_id].state.status = STATUS_STOPPING
            self._cv.notify_all()
        if wait and self._thread is not None:
            self._thread.join(timeout=5.0)

    def submit(self, snapshot: RequestSnapshot, runtime: RequestRuntime) -> str:
        managed = _ManagedRequest(snapshot=snapshot, runtime=runtime)
        with self._cv:
            self._requests[snapshot.request_id] = managed
            self._queue.append(snapshot.request_id)
            self._cv.notify()
        return snapshot.request_id

    def cancel_active(self, request_id: Optional[str] = None) -> bool:
        with self._lock:
            active_id = self._active_id
            if not active_id:
                return False
            if request_id is not None and request_id != active_id:
                return False
            managed = self._requests.get(active_id)
            if managed is None:
                return False
            managed.state.status = STATUS_STOPPING
            managed.cancel_event.set()
            return True

    def delete_queued(self, request_id: str) -> bool:
        with self._lock:
            if request_id not in self._queue:
                return False
            queued = [item for item in self._queue if item != request_id]
            self._queue.clear()
            self._queue.extend(queued)
            managed = self._requests.pop(request_id, None)
            if managed is not None:
                managed.state.status = STATUS_SKIPPED
            return True

    def skip_queued(self, request_id: str) -> bool:
        with self._lock:
            if request_id not in self._queue:
                return False
            queued = [item for item in self._queue if item != request_id]
            self._queue.clear()
            self._queue.extend(queued)
            managed = self._requests.get(request_id)
            if managed is None:
                return False
            managed.state.status = STATUS_SKIPPED
            managed.result = RequestResult(
                request_id=request_id,
                chat_id=managed.snapshot.chat_id,
                status=STATUS_SKIPPED,
                snapshot=managed.snapshot,
            )
            self._finished.append(request_id)
            return True

    def cancel_chat(self, chat_id: str) -> None:
        with self._lock:
            queued = []
            for request_id in list(self._queue):
                managed = self._requests.get(request_id)
                if managed and managed.snapshot.chat_id == chat_id:
                    managed.state.status = STATUS_SKIPPED
                    self._requests.pop(request_id, None)
                else:
                    queued.append(request_id)
            self._queue.clear()
            self._queue.extend(queued)
            if self._active_id:
                managed = self._requests.get(self._active_id)
                if managed and managed.snapshot.chat_id == chat_id:
                    managed.state.status = STATUS_STOPPING
                    managed.cancel_event.set()

    def clear_queue_for_chat(self, chat_id: str) -> List[str]:
        with self._lock:
            removed_ids = []
            queued = []
            for request_id in list(self._queue):
                managed = self._requests.get(request_id)
                if managed and managed.snapshot.chat_id == chat_id:
                    managed.state.status = STATUS_SKIPPED
                    self._requests.pop(request_id, None)
                    removed_ids.append(request_id)
                else:
                    queued.append(request_id)
            self._queue.clear()
            self._queue.extend(queued)
            return removed_ids

    def has_active(self) -> bool:
        with self._lock:
            return self._active_id is not None

    def has_pending_work(self) -> bool:
        """Return whether a request is active or waiting, under one lock."""
        with self._lock:
            return self._active_id is not None or bool(self._queue)

    def queued_ids(self) -> List[str]:
        with self._lock:
            return list(self._queue)

    def get_snapshot(self, request_id: str) -> Optional[RequestSnapshot]:
        with self._lock:
            managed = self._requests.get(request_id)
            return None if managed is None else managed.snapshot

    def get_state(self, request_id: str) -> Optional[RequestState]:
        with self._lock:
            managed = self._requests.get(request_id)
            if managed is not None:
                return managed.public_state()
            completed = self._completed.get(request_id)
            if completed is not None:
                return RequestState(
                    request_id=completed.request_id,
                    chat_id=completed.chat_id,
                    status=completed.status,
                    partial_text=completed.full_response_text or completed.final_answer,
                    rag_trace=completed.rag_trace,
                    error=completed.error,
                    result=completed,
                )
            return None

    def get_result(self, request_id: str) -> Optional[RequestResult]:
        with self._lock:
            managed = self._requests.get(request_id)
            if managed is not None and managed.result is not None:
                return managed.result
            return self._completed.get(request_id)

    def active_state(self, chat_id: Optional[str] = None) -> Optional[RequestState]:
        with self._lock:
            if not self._active_id:
                return None
            managed = self._requests.get(self._active_id)
            if managed is None:
                return None
            if chat_id is not None and managed.snapshot.chat_id != chat_id:
                return None
            return managed.public_state()

    def queued_for_chat(self, chat_id: str) -> List[RequestState]:
        with self._lock:
            states = []
            for request_id in self._queue:
                managed = self._requests.get(request_id)
                if managed and managed.snapshot.chat_id == chat_id:
                    states.append(managed.public_state())
            return states

    def has_finished(self) -> bool:
        with self._lock:
            return bool(self._finished)

    def pop_finished(self) -> List[RequestResult]:
        with self._lock:
            results: List[RequestResult] = []
            while self._finished:
                request_id = self._finished.popleft()
                managed = self._requests.get(request_id)
                if managed is None or managed.result is None:
                    continue
                results.append(managed.result)
                self._completed[request_id] = managed.result
                if len(self._completed) > 100:
                    oldest_key = next(iter(self._completed))
                    del self._completed[oldest_key]
                if managed.state.status in {STATUS_DONE, STATUS_STOPPED, STATUS_FAILED, STATUS_SKIPPED}:
                    self._requests.pop(request_id, None)
            return results

    def _loop(self) -> None:
        while True:
            with self._cv:
                while not self._shutdown and (self._active_id or not self._queue):
                    self._cv.wait(timeout=0.25)
                if self._shutdown and not self._queue:
                    return
                if self._active_id or not self._queue:
                    continue
                request_id = self._queue.popleft()
                managed = self._requests.get(request_id)
                if managed is None or managed.state.status == STATUS_SKIPPED:
                    continue
                self._active_id = request_id
                managed.state.status = STATUS_RUNNING
                managed.state.rag_stage = "Preparing query"

            try:
                result = self._run(managed)
            except Exception as exc:
                result = RequestResult(
                    request_id=managed.snapshot.request_id,
                    chat_id=managed.snapshot.chat_id,
                    status=STATUS_FAILED,
                    snapshot=managed.snapshot,
                    error=str(exc).strip() or type(exc).__name__,
                )

            with self._cv:
                managed.result = result
                managed.state.result = result
                managed.state.partial_text = result.full_response_text or result.final_answer
                managed.state.rag_trace = result.rag_trace
                if result.status == STATUS_STOPPED or result.stopped:
                    managed.state.status = STATUS_STOPPED
                elif result.status == STATUS_FAILED or result.error:
                    managed.state.status = STATUS_FAILED
                    managed.state.error = result.error
                else:
                    managed.state.status = STATUS_DONE
                self._finished.append(managed.snapshot.request_id)
                self._active_id = None
                self._cv.notify_all()

    def _history_messages_for(self, snapshot: RequestSnapshot, db_messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Messages a request may remember: everything before its own question.

        The database can lag behind the queue: the worker starts the next request as soon
        as the previous one ends, before the UI has saved that answer. Answers this manager
        already holds for the same chat are filled in so a follow-up question sees them.
        """
        own_id = snapshot.request_id
        cut = next((i for i, m in enumerate(db_messages)
                    if m.get("role") == "user" and m.get("request_id") == own_id), None)
        messages = db_messages[:cut] if cut is not None else [
            m for m in db_messages if m.get("request_id") != own_id
        ]
        answered = {m.get("generation_id") or m.get("request_id")
                    for m in messages if m.get("role") == "assistant"}
        with self._lock:
            earlier = [
                r for r in list(self._completed.values()) + [
                    m.result for m in self._requests.values() if m.result is not None
                ]
                if r.chat_id == snapshot.chat_id and r.status == STATUS_DONE
                and r.request_id != own_id and r.request_id not in answered
                and r.snapshot is not None and r.snapshot.created_at <= snapshot.created_at
            ]
        for res in sorted({r.request_id: r for r in earlier}.values(), key=lambda r: r.snapshot.created_at):
            answer = {"role": "assistant", "content": res.final_answer, "generation_id": res.request_id}
            pos = next((i for i, m in enumerate(messages)
                        if m.get("role") == "user" and m.get("request_id") == res.request_id), None)
            if pos is None:
                messages.append({"role": "user", "content": res.snapshot.prompt, "request_id": res.request_id})
                messages.append(answer)
            else:
                messages.insert(pos + 1, answer)
        return messages

    def _run(self, managed: "_ManagedRequest") -> RequestResult:





        # Custom executors handle runtime setup.
        if self._executor is None and (managed.runtime.index is None or managed.runtime.template is None):
            from document_pipeline import load_engine, load_reranker

            snapshot = managed.snapshot
            index, template = load_engine(
                snapshot.model,
                snapshot.context_window,
                snapshot.request_timeout,
                snapshot.enable_timeout,
                num_predict=snapshot.num_predict,
            )
            managed.runtime.index = index
            managed.runtime.template = template
        needs_reranker = managed.snapshot.use_reranker or managed.snapshot.retrieval_mode != "manual"
        if self._executor is None and needs_reranker and managed.runtime.reranker is None:
            from document_pipeline import load_reranker

            managed.runtime.reranker = load_reranker()

        if not managed.snapshot.system_prompt:
            from request_models import copy_snapshot

            managed.snapshot = copy_snapshot(
                managed.snapshot,
                system_prompt=getattr(managed.runtime.template, "template", str(managed.runtime.template)),
            )

        if managed.snapshot.memory_enabled and managed.snapshot.chat_id:
            try:
                from db import get_chat_by_id
                from request_models import copy_snapshot, history_from_messages

                db_chat = get_chat_by_id(managed.snapshot.chat_id) or {}
                prior_msgs = self._history_messages_for(managed.snapshot, list(db_chat.get("messages") or []))
                latest_history = history_from_messages(prior_msgs, True)
                if latest_history != managed.snapshot.chat_history and (
                    len(latest_history) >= len(managed.snapshot.chat_history)
                ):
                    managed.snapshot = copy_snapshot(managed.snapshot, chat_history=latest_history)
            except Exception:
                pass

        executor = self._executor or _default_executor

        def on_progress(
            stage: str,
            partial_text: str = "",
            rag_trace: Optional[Dict[str, Any]] = None,
            completed_steps: Optional[List[str]] = None,
        ) -> None:
            with self._lock:
                managed.state.rag_stage = stage
                if partial_text:
                    managed.state.partial_text = partial_text
                if rag_trace is not None:
                    managed.state.rag_trace = rag_trace
                if completed_steps is not None:
                    managed.state.live_process_steps = list(completed_steps)

        return executor(
            managed.snapshot,
            index=managed.runtime.index,
            template=managed.runtime.template,
            reranker=managed.runtime.reranker,
            cancel_event=managed.cancel_event,
            on_progress=on_progress,
        )


class _ManagedRequest:
    def __init__(self, snapshot: RequestSnapshot, runtime: RequestRuntime) -> None:
        self.snapshot = snapshot
        self.runtime = runtime
        self.cancel_event = threading.Event()
        self.state = RequestState(request_id=snapshot.request_id, chat_id=snapshot.chat_id)
        self.result: Optional[RequestResult] = None

    def public_state(self) -> RequestState:
        return RequestState(
            request_id=self.state.request_id,
            chat_id=self.state.chat_id,
            status=self.state.status,
            partial_text=self.state.partial_text,
            rag_stage=self.state.rag_stage,
            live_process_steps=list(self.state.live_process_steps),
            rag_trace=self.state.rag_trace,
            error=self.state.error,
            result=self.state.result,
        )


def _default_executor(snapshot: RequestSnapshot, **kwargs: Any) -> RequestResult:
    from chat_pipeline import execute_rag_request

    return execute_rag_request(snapshot, **kwargs)


def get_request_manager() -> RequestManager:
    global _DEFAULT_MANAGER
    with _DEFAULT_MANAGER_GUARD:
        if _DEFAULT_MANAGER is None:
            _DEFAULT_MANAGER = RequestManager()
            _DEFAULT_MANAGER.start()
        return _DEFAULT_MANAGER


def reset_request_manager_for_tests() -> None:
    global _DEFAULT_MANAGER
    with _DEFAULT_MANAGER_GUARD:
        if _DEFAULT_MANAGER is not None:
            _DEFAULT_MANAGER.shutdown(wait=True)
        _DEFAULT_MANAGER = None
