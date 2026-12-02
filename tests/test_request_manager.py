import os
import sys
import threading
import time
import unittest
from typing import Any, Dict, List, Optional

WORKSPACE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if WORKSPACE_ROOT not in sys.path:
    sys.path.insert(0, WORKSPACE_ROOT)

from request_models import (
    HYDE_DECOUPLED,
    HYDE_MONOLITHIC,
    HYDE_OFF,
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
    history_from_messages,
    resolve_hyde_mode,
)
from request_manager import RequestManager, reset_request_manager_for_tests


def _make_dummy_snapshot(
    request_id: str = "req-1",
    chat_id: str = "chat-1",
    prompt: str = "What is Apple revenue?",
    model: str = "llama3.1:8b",
    memory_enabled: bool = True,
    chat_history: tuple = (),
    **kwargs: Any,
) -> RequestSnapshot:
    defaults = {
        "request_id": request_id,
        "chat_id": chat_id,
        "prompt": prompt,
        "clean_prompt": prompt,
        "model": model,
        "context_window": 8192,
        "max_thinking": 768,
        "num_predict": 1024,
        "has_thinking": False,
        "use_bm25": False,
        "use_reranker": False,
        "hyde_mode": HYDE_OFF,
        "hyde_model": None,
        "top_k": 3,
        "retrieval_k": 15,
        "memory_enabled": memory_enabled,
        "chat_history": chat_history,
        "file_includes": (),
        "file_excludes": (),
        "request_timeout": 60.0,
        "enable_timeout": False,
        "system_prompt": "System prompt",
        "uploaded_file_names": (),
        "chunk_size": 512,
        "created_at": time.time(),
    }
    defaults.update(kwargs)
    return RequestSnapshot(**defaults)


class TestRequestModels(unittest.TestCase):
    def test_snapshot_frozen_immutability(self):
        snapshot = _make_dummy_snapshot(request_id="imm-1", model="llama3.1:8b")
        with self.assertRaises((AttributeError, TypeError)):
            snapshot.model = "deepseek-r1:8b"  # type: ignore

    def test_resolve_hyde_mode(self):
        # HyDE off
        mode, model = resolve_hyde_mode(use_hyde=False, selected_model="llama3.1:8b")
        self.assertEqual(mode, HYDE_OFF)
        self.assertIsNone(model)

        # Same model -> Monolithic
        mode, model = resolve_hyde_mode(use_hyde=True, selected_model="llama3.2:3b", hyde_model="llama3.2:3b")
        self.assertEqual(mode, HYDE_MONOLITHIC)
        self.assertEqual(model, "llama3.2:3b")

        # Different model -> Decoupled
        mode, model = resolve_hyde_mode(use_hyde=True, selected_model="llama3.1:8b", hyde_model="llama3.2:3b")
        self.assertEqual(mode, HYDE_DECOUPLED)
        self.assertEqual(model, "llama3.2:3b")

        # No explicit hyde_model defaults to selected_model -> Monolithic
        mode, model = resolve_hyde_mode(use_hyde=True, selected_model="qwen2.5:7b")
        self.assertEqual(mode, HYDE_MONOLITHIC)
        self.assertEqual(model, "qwen2.5:7b")

    def test_history_from_messages_memory_off(self):
        messages = [
            {"role": "user", "content": "Question 1"},
            {"role": "assistant", "content": "Answer 1"},
        ]
        history = history_from_messages(messages, memory_enabled=False)
        self.assertEqual(history, ())

    def test_history_from_messages_memory_on(self):
        messages = [
            {"role": "user", "content": "Question 1"},
            {"role": "assistant", "content": "Answer 1"},
        ]
        history = history_from_messages(messages, memory_enabled=True)
        self.assertEqual(len(history), 2)
        self.assertEqual(history[0], ("user", "Question 1"))
        self.assertEqual(history[1], ("assistant", "Answer 1"))


class TestRequestManagerQueueAndLifecycle(unittest.TestCase):
    def setUp(self):
        reset_request_manager_for_tests()

    def tearDown(self):
        reset_request_manager_for_tests()

    def test_fifo_execution_order(self):
        executed_order: List[str] = []
        barrier = threading.Barrier(2)

        def mock_executor(snapshot: RequestSnapshot, **kwargs: Any) -> RequestResult:
            executed_order.append(snapshot.request_id)
            time.sleep(0.05)
            return RequestResult(
                request_id=snapshot.request_id,
                chat_id=snapshot.chat_id,
                status=STATUS_DONE,
                snapshot=snapshot,
                final_answer=f"Answer for {snapshot.prompt}",
            )

        mgr = RequestManager(executor=mock_executor)
        mgr.start()

        runtime = RequestRuntime(index=None, template=None)
        s1 = _make_dummy_snapshot(request_id="req-A", prompt="Question A")
        s2 = _make_dummy_snapshot(request_id="req-B", prompt="Question B")
        s3 = _make_dummy_snapshot(request_id="req-C", prompt="Question C")

        mgr.submit(s1, runtime)
        mgr.submit(s2, runtime)
        mgr.submit(s3, runtime)

        # Wait for all to finish
        deadline = time.time() + 4.0
        while time.time() < deadline:
            results = mgr.pop_finished()
            if len(executed_order) == 3:
                break
            time.sleep(0.05)

        mgr.shutdown(wait=True)
        self.assertEqual(executed_order, ["req-A", "req-B", "req-C"])

    def test_cancellation_of_active_request(self):
        started_event = threading.Event()

        def slow_executor(snapshot: RequestSnapshot, cancel_event=None, **kwargs: Any) -> RequestResult:
            started_event.set()
            for _ in range(50):
                if cancel_event and cancel_event.is_set():
                    return RequestResult(
                        request_id=snapshot.request_id,
                        chat_id=snapshot.chat_id,
                        status=STATUS_STOPPED,
                        snapshot=snapshot,
                        final_answer="Stopped partial answer",
                        stopped=True,
                    )
                time.sleep(0.02)
            return RequestResult(
                request_id=snapshot.request_id,
                chat_id=snapshot.chat_id,
                status=STATUS_DONE,
                snapshot=snapshot,
                final_answer="Full answer",
            )

        mgr = RequestManager(executor=slow_executor)
        mgr.start()

        runtime = RequestRuntime(index=None, template=None)
        s1 = _make_dummy_snapshot(request_id="req-cancel", prompt="Slow Question")
        mgr.submit(s1, runtime)

        self.assertTrue(started_event.wait(timeout=2.0))
        # Trigger cancellation
        success = mgr.cancel_active("req-cancel")
        self.assertTrue(success)

        # Wait for completion
        deadline = time.time() + 2.0
        stopped_result: Optional[RequestResult] = None
        while time.time() < deadline:
            results = mgr.pop_finished()
            for r in results:
                if r.request_id == "req-cancel":
                    stopped_result = r
                    break
            if stopped_result:
                break
            time.sleep(0.05)

        mgr.shutdown(wait=True)
        self.assertIsNotNone(stopped_result)
        self.assertEqual(stopped_result.status, STATUS_STOPPED)
        self.assertTrue(stopped_result.stopped)

    def test_delete_and_skip_queued_requests(self):
        started_event = threading.Event()
        finish_event = threading.Event()

        def blocking_executor(snapshot: RequestSnapshot, **kwargs: Any) -> RequestResult:
            started_event.set()
            finish_event.wait(timeout=2.0)
            return RequestResult(
                request_id=snapshot.request_id,
                chat_id=snapshot.chat_id,
                status=STATUS_DONE,
                snapshot=snapshot,
            )

        mgr = RequestManager(executor=blocking_executor)
        mgr.start()

        runtime = RequestRuntime(index=None, template=None)
        s1 = _make_dummy_snapshot(request_id="req-1")
        s2 = _make_dummy_snapshot(request_id="req-2")
        s3 = _make_dummy_snapshot(request_id="req-3")

        mgr.submit(s1, runtime)
        self.assertTrue(started_event.wait(timeout=2.0))

        # While req-1 is running, queue req-2 and req-3
        mgr.submit(s2, runtime)
        mgr.submit(s3, runtime)
        self.assertEqual(mgr.queued_ids(), ["req-2", "req-3"])

        # Delete req-2 from queue
        deleted = mgr.delete_queued("req-2")
        self.assertTrue(deleted)
        self.assertEqual(mgr.queued_ids(), ["req-3"])

        # Let req-1 finish
        finish_event.set()

        # Wait for req-3 to finish
        deadline = time.time() + 3.0
        finished_ids = []
        while time.time() < deadline:
            results = mgr.pop_finished()
            for r in results:
                finished_ids.append(r.request_id)
            if "req-3" in finished_ids:
                break
            time.sleep(0.05)

        self.assertIn("req-1", finished_ids)
        self.assertNotIn("req-2", finished_ids)
        self.assertIn("req-3", finished_ids)

    def test_queue_three_delete_second_cancel_first_third_completes(self):
        started_req1 = threading.Event()

        def cooperative_executor(snapshot: RequestSnapshot, **kwargs: Any) -> RequestResult:
            cancel_ev = kwargs.get("cancel_event")
            if snapshot.request_id == "req-1":
                started_req1.set()
                # wait until cancelled
                while cancel_ev and not cancel_ev.is_set():
                    time.sleep(0.02)
                return RequestResult(
                    request_id=snapshot.request_id,
                    chat_id=snapshot.chat_id,
                    status=STATUS_STOPPED,
                    snapshot=snapshot,
                    final_answer="Partial req-1",
                    stopped=True,
                )
            elif snapshot.request_id == "req-3":
                return RequestResult(
                    request_id=snapshot.request_id,
                    chat_id=snapshot.chat_id,
                    status=STATUS_DONE,
                    snapshot=snapshot,
                    final_answer="Complete answer for req-3",
                )
            return RequestResult(
                request_id=snapshot.request_id,
                chat_id=snapshot.chat_id,
                status=STATUS_DONE,
                snapshot=snapshot,
            )

        mgr = RequestManager(executor=cooperative_executor)
        mgr.start()

        runtime = RequestRuntime(index=None, template=None)
        s1 = _make_dummy_snapshot(request_id="req-1", prompt="Prompt 1")
        s2 = _make_dummy_snapshot(request_id="req-2", prompt="Prompt 2")
        s3 = _make_dummy_snapshot(request_id="req-3", prompt="Prompt 3")

        # 1. Submit req-1
        mgr.submit(s1, runtime)
        self.assertTrue(started_req1.wait(timeout=2.0))

        # 2. Queue req-2 and req-3
        mgr.submit(s2, runtime)
        mgr.submit(s3, runtime)
        self.assertEqual(mgr.queued_ids(), ["req-2", "req-3"])

        # 3. Delete req-2 from queue
        self.assertTrue(mgr.delete_queued("req-2"))
        self.assertEqual(mgr.queued_ids(), ["req-3"])

        # 4. Stop req-1
        self.assertTrue(mgr.cancel_active("req-1"))

        # 5. Collect finished results
        deadline = time.time() + 3.0
        results_by_id = {}
        while time.time() < deadline:
            for r in mgr.pop_finished():
                results_by_id[r.request_id] = r
            if "req-1" in results_by_id and "req-3" in results_by_id:
                break
            time.sleep(0.05)

        mgr.shutdown(wait=True)

        self.assertIn("req-1", results_by_id)
        self.assertEqual(results_by_id["req-1"].status, STATUS_STOPPED)
        self.assertTrue(results_by_id["req-1"].stopped)

        self.assertNotIn("req-2", results_by_id)

        self.assertIn("req-3", results_by_id)
        self.assertEqual(results_by_id["req-3"].status, STATUS_DONE)
        self.assertEqual(results_by_id["req-3"].final_answer, "Complete answer for req-3")


    def test_worker_exception_recovery(self):
        call_count = 0

        def failing_first_executor(snapshot: RequestSnapshot, **kwargs: Any) -> RequestResult:
            nonlocal call_count
            call_count += 1
            if snapshot.request_id == "req-fail":
                raise RuntimeError("Simulated network drop")
            return RequestResult(
                request_id=snapshot.request_id,
                chat_id=snapshot.chat_id,
                status=STATUS_DONE,
                snapshot=snapshot,
                final_answer="Recovered answer",
            )

        mgr = RequestManager(executor=failing_first_executor)
        mgr.start()

        runtime = RequestRuntime(index=None, template=None)
        s1 = _make_dummy_snapshot(request_id="req-fail")
        s2 = _make_dummy_snapshot(request_id="req-ok")

        mgr.submit(s1, runtime)
        mgr.submit(s2, runtime)

        deadline = time.time() + 3.0
        results_by_id = {}
        while time.time() < deadline:
            for r in mgr.pop_finished():
                results_by_id[r.request_id] = r
            if len(results_by_id) == 2:
                break
            time.sleep(0.05)

        mgr.shutdown(wait=True)
        self.assertEqual(results_by_id["req-fail"].status, STATUS_FAILED)
        self.assertIn("Simulated network drop", results_by_id["req-fail"].error)
        self.assertEqual(results_by_id["req-ok"].status, STATUS_DONE)
        self.assertEqual(results_by_id["req-ok"].final_answer, "Recovered answer")

    def test_chat_isolation_queued_and_results(self):
        mgr = RequestManager(executor=lambda s, **kw: RequestResult(request_id=s.request_id, chat_id=s.chat_id, status=STATUS_DONE, snapshot=s))

        runtime = RequestRuntime(index=None, template=None)
        s_chat1 = _make_dummy_snapshot(request_id="q1-c1", chat_id="chat-alpha")
        s_chat2 = _make_dummy_snapshot(request_id="q2-c2", chat_id="chat-beta")

        # Before starting worker, inspect queued_for_chat
        mgr.submit(s_chat1, runtime)
        mgr.submit(s_chat2, runtime)

        chat1_queue = mgr.queued_for_chat("chat-alpha")
        chat2_queue = mgr.queued_for_chat("chat-beta")

        self.assertEqual(len(chat1_queue), 1)
        self.assertEqual(chat1_queue[0].request_id, "q1-c1")
        self.assertEqual(len(chat2_queue), 1)
        self.assertEqual(chat2_queue[0].request_id, "q2-c2")

        mgr.start()
        deadline = time.time() + 2.0
        results = []
        while time.time() < deadline:
            results.extend(mgr.pop_finished())
            if len(results) == 2:
                break
            time.sleep(0.05)

        mgr.shutdown(wait=True)
        self.assertEqual({r.chat_id for r in results}, {"chat-alpha", "chat-beta"})

    def test_clear_queue_for_chat(self):
        mgr = RequestManager(executor=lambda s, **kw: RequestResult(request_id=s.request_id, chat_id=s.chat_id, status=STATUS_DONE, snapshot=s))
        runtime = RequestRuntime(index=None, template=None)
        
        s1 = _make_dummy_snapshot(request_id="c1-req1", chat_id="chat-x")
        s2 = _make_dummy_snapshot(request_id="c1-req2", chat_id="chat-x")
        s3 = _make_dummy_snapshot(request_id="c2-req1", chat_id="chat-y")
        
        mgr.submit(s1, runtime)
        mgr.submit(s2, runtime)
        mgr.submit(s3, runtime)
        
        self.assertEqual(len(mgr.queued_for_chat("chat-x")), 2)
        self.assertEqual(len(mgr.queued_for_chat("chat-y")), 1)
        
        cancelled = mgr.clear_queue_for_chat("chat-x")
        self.assertEqual(len(cancelled), 2)
        self.assertEqual(len(mgr.queued_for_chat("chat-x")), 0)
        self.assertEqual(len(mgr.queued_for_chat("chat-y")), 1)
        
        st1 = mgr.get_state("c1-req1")
        st2 = mgr.get_state("c1-req2")
        self.assertIsNone(st1)
        self.assertIsNone(st2)

    def test_snapshot_settings_formatting(self):
        s_dense = _make_dummy_snapshot(
            model="llama3.2:latest",
            top_k=5,
            context_window=8192,
            use_bm25=False,
            use_reranker=False,
            hyde_mode=HYDE_OFF,
        )
        s_hybrid = _make_dummy_snapshot(
            model="qwen2.5:7b",
            top_k=10,
            context_window=16384,
            use_bm25=True,
            use_reranker=True,
            hyde_mode=HYDE_MONOLITHIC,
        )

        def format_settings(snap):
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
            return model_str, k_str, ctx_str, rag_str

        m1, k1, c1, r1 = format_settings(s_dense)
        self.assertEqual(m1, "llama3.2")
        self.assertEqual(k1, "5")
        self.assertEqual(c1, "8k")
        self.assertEqual(r1, "Dense")

        m2, k2, c2, r2 = format_settings(s_hybrid)
        self.assertEqual(m2, "qwen2.5:7b")
        self.assertEqual(k2, "10")
        self.assertEqual(c2, "16k")
        self.assertEqual(r2, "BM25+Rerank+HyDE")

    def test_queued_request_refreshes_chat_history_from_db(self):
        # When request 2 was enqueued with empty chat_history,
        # but the chat in DB already had completed turn 1 when request 2 executes,
        # request 2 must dynamically pick up turn 1's history.
        captured_snapshots = []

        def recording_executor(snapshot: RequestSnapshot, **kwargs: Any) -> RequestResult:
            captured_snapshots.append(snapshot)
            return RequestResult(
                request_id=snapshot.request_id,
                chat_id=snapshot.chat_id,
                status=STATUS_DONE,
                snapshot=snapshot,
                final_answer="Answer to " + snapshot.prompt,
            )

        mgr = RequestManager(executor=recording_executor)
        mgr.start()
        try:
            from unittest.mock import patch
            mock_chat = {
                "id": "chat-multi",
                "messages": [
                    {"role": "user", "content": "Turn 1 Q", "request_id": "req-1"},
                    {"role": "assistant", "content": "Turn 1 A", "request_id": "req-1"},
                ],
            }
            with patch("db.get_chat_by_id", return_value=mock_chat):
                snap_queued = _make_dummy_snapshot(
                    request_id="req-2",
                    chat_id="chat-multi",
                    prompt="Turn 2 Q",
                    memory_enabled=True,
                    chat_history=(),  # Enqueued initially with empty history
                )
                runtime = RequestRuntime(index=None, template=None)
                mgr.submit(snap_queued, runtime)

                # Wait for execution
                for _ in range(20):
                    if mgr.has_finished():
                        break
                    time.sleep(0.05)

                self.assertTrue(mgr.has_finished())
                self.assertEqual(len(captured_snapshots), 1)
                # Captured snapshot should have refreshed history with Turn 1!
                executed_snap = captured_snapshots[0]
                self.assertEqual(len(executed_snap.chat_history), 2)
                self.assertEqual(executed_snap.chat_history[0], ("user", "Turn 1 Q"))
                self.assertEqual(executed_snap.chat_history[1], ("assistant", "Turn 1 A"))
        finally:
            mgr.shutdown(wait=True)

    def test_back_to_back_queue_sees_previous_answer_before_ui_saves_it(self):
        # Q1 and Q2 are queued together. The worker starts Q2 the moment Q1 ends, before
        # the UI has written Q1's answer to the database. Q2 must still see Q1's answer.
        from unittest.mock import patch

        release_q1 = threading.Event()
        captured = {}

        def executor(snapshot: RequestSnapshot, **kwargs: Any) -> RequestResult:
            if snapshot.request_id == "q1":
                release_q1.wait(2)
            captured[snapshot.request_id] = snapshot
            return RequestResult(request_id=snapshot.request_id, chat_id=snapshot.chat_id, status=STATUS_DONE,
                                 snapshot=snapshot, final_answer="Answer " + snapshot.prompt)

        # What the database holds while Q2 starts: Q1's question only (the UI saves answers later).
        db_chat = {"id": "chat-q", "messages": [{"role": "user", "content": "Q1", "request_id": "q1"}]}
        mgr = RequestManager(executor=executor)
        mgr.start()
        try:
            with patch("db.get_chat_by_id", return_value=db_chat):
                now = time.time()
                mgr.submit(_make_dummy_snapshot(request_id="q1", chat_id="chat-q", prompt="Q1", created_at=now), RequestRuntime(None, None))
                mgr.submit(_make_dummy_snapshot(request_id="q2", chat_id="chat-q", prompt="Q2", created_at=now + 1), RequestRuntime(None, None))
                release_q1.set()
                for _ in range(60):
                    if "q2" in captured:
                        break
                    time.sleep(0.05)
            self.assertIn("q2", captured)
            self.assertEqual(captured["q2"].chat_history, (("user", "Q1"), ("assistant", "Answer Q1")))
        finally:
            mgr.shutdown(wait=True)

    def test_history_never_includes_later_questions(self):
        from unittest.mock import patch

        captured = {}

        def executor(snapshot: RequestSnapshot, **kwargs: Any) -> RequestResult:
            captured[snapshot.request_id] = snapshot
            return RequestResult(request_id=snapshot.request_id, chat_id=snapshot.chat_id, status=STATUS_DONE,
                                 snapshot=snapshot, final_answer="A")

        db_chat = {"id": "c", "messages": [
            {"role": "user", "content": "Q1", "request_id": "q1"},
            {"role": "assistant", "content": "A1", "generation_id": "q1"},
            {"role": "user", "content": "Q2", "request_id": "q2"},
            {"role": "user", "content": "Q3 asked later", "request_id": "q3"},
        ]}
        mgr = RequestManager(executor=executor)
        mgr.start()
        try:
            with patch("db.get_chat_by_id", return_value=db_chat):
                mgr.submit(_make_dummy_snapshot(request_id="q2", chat_id="c", prompt="Q2"), RequestRuntime(None, None))
                for _ in range(40):
                    if "q2" in captured:
                        break
                    time.sleep(0.05)
            self.assertEqual(captured["q2"].chat_history, (("user", "Q1"), ("assistant", "A1")))
        finally:
            mgr.shutdown(wait=True)


if __name__ == "__main__":
    unittest.main()
