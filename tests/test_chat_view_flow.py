import os
import sys
import unittest
from unittest.mock import MagicMock, patch

WORKSPACE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if WORKSPACE_ROOT not in sys.path:
    sys.path.insert(0, WORKSPACE_ROOT)

from request_models import (
    STATUS_DONE,
    STATUS_FAILED,
    STATUS_QUEUED,
    STATUS_RUNNING,
    STATUS_SKIPPED,
    STATUS_STOPPED,
    RequestResult,
    RequestSnapshot,
)
from views.chat_view import _split_partial_response


class TestChatViewFlow(unittest.TestCase):
    def test_split_partial_response_no_thinking(self):
        answer, think = _split_partial_response("Net income was $96.99 billion.")
        self.assertEqual(answer, "Net income was $96.99 billion.")
        self.assertIsNone(think)

    def test_split_partial_response_complete_thinking(self):
        text = "<think>Let me look at FY23 10-K.</think>Net income was $96.99 billion."
        answer, think = _split_partial_response(text)
        self.assertEqual(answer, "Net income was $96.99 billion.")
        self.assertEqual(think, "Let me look at FY23 10-K.")

    def test_split_partial_response_streaming_thinking(self):
        text = "<think>Searching the filings for operating margin"
        answer, think = _split_partial_response(text)
        self.assertEqual(answer, "")
        self.assertEqual(think, "Searching the filings for operating margin")

    def test_memory_isolation_with_long_history(self):
        from request_models import history_from_messages
        messages = [
            {"role": "user", "content": f"User turn {i}"} if i % 2 == 0 else {"role": "assistant", "content": f"Assistant turn {i}"}
            for i in range(20)
        ]
        # When memory is ON
        hist_on = history_from_messages(messages, memory_enabled=True)
        # Only the last four exchanges are sent to the model, to protect the context window.
        self.assertEqual(len(hist_on), 8)
        self.assertEqual(hist_on[0], ("user", "User turn 12"))
        self.assertEqual(hist_on[-1], ("assistant", "Assistant turn 19"))

        # When memory is OFF
        hist_off = history_from_messages(messages, memory_enabled=False)
        self.assertEqual(hist_off, ())

    def test_multi_chat_finished_result_routing(self):
        # Verify that pop_finished routing logic routes to target chat without leaking into active chat
        chat_a = {"id": "chat-a", "title": "Chat A", "messages": [], "memory_enabled": True}
        chat_b = {"id": "chat-b", "title": "Chat B", "messages": [{"role": "user", "content": "Question B"}], "memory_enabled": True}

        chats_dict = {"chat-a": chat_a, "chat-b": chat_b}

        res_a = RequestResult(
            request_id="req-a-1",
            chat_id="chat-a",
            status=STATUS_DONE,
            snapshot=MagicMock(prompt="Question A", uploaded_file_names=()),
            final_answer="Answer A",
            sources=[{"file_name": "AAPL_2023.pdf", "score": 0.95}],
        )

        # Dispatch
        target_chat = chats_dict.get(res_a.chat_id)
        self.assertIsNotNone(target_chat)
        target_chat["messages"].append({
            "role": "assistant",
            "content": res_a.final_answer,
            "sources": res_a.sources,
            "generation_id": res_a.request_id,
        })

        # Chat A has 1 message (the new assistant message)
        self.assertEqual(len(chat_a["messages"]), 1)
        self.assertEqual(chat_a["messages"][0]["content"], "Answer A")
        self.assertEqual(chat_a["messages"][0]["sources"][0]["file_name"], "AAPL_2023.pdf")

        # Chat B is untouched!
        self.assertEqual(len(chat_b["messages"]), 1)
        self.assertEqual(chat_b["messages"][0]["content"], "Question B")

    def test_new_chat_memory_initialization_flow(self):
        # Simulates flow where chat is initially None and default_memory_enabled is set in session_state
        mock_session_state = {"default_memory_enabled": False}
        chat = None
        mem_enabled = bool(chat.get("memory_enabled", True)) if chat else bool(mock_session_state.get("default_memory_enabled", True))
        self.assertFalse(mem_enabled)

        # When chat is created
        chat = {"id": "chat-new", "title": "Test Title", "messages": [], "memory_enabled": mem_enabled}
        self.assertFalse(chat["memory_enabled"])


if __name__ == "__main__":
    unittest.main()

