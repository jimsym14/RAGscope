import os
import sys
import unittest
from unittest.mock import MagicMock, patch

WORKSPACE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if WORKSPACE_ROOT not in sys.path:
    sys.path.insert(0, WORKSPACE_ROOT)

import config
import db
from request_manager import RequestManager
from request_models import RequestResult, RequestSnapshot, STATUS_DONE
import ui.assets as assets
import document_pipeline


class TestPerformanceAndCaching(unittest.TestCase):
    def test_ollama_models_caching_and_force_refresh(self):
        # Reset cache
        config._OLLAMA_MODELS_CACHE["models"] = None
        config._OLLAMA_MODELS_CACHE["ts"] = 0.0

        with patch("urllib.request.urlopen") as mock_urlopen:
            mock_resp = MagicMock()
            mock_resp.status = 200
            mock_resp.read.return_value = b'{"models": [{"name": "mock-model:1"}]}'
            mock_urlopen.return_value.__enter__.return_value = mock_resp

            # First call fetches from mock
            models1 = config.get_available_ollama_models(force_refresh=False)
            self.assertEqual(models1, ["mock-model:1"])
            self.assertEqual(mock_urlopen.call_count, 1)

            # Second call within TTL hits cache (no urlopen call)
            models2 = config.get_available_ollama_models(force_refresh=False)
            self.assertEqual(models2, ["mock-model:1"])
            self.assertEqual(mock_urlopen.call_count, 1)

            # Third call with force_refresh=True forces network fetch
            models3 = config.get_available_ollama_models(force_refresh=True)
            self.assertEqual(models3, ["mock-model:1"])
            self.assertEqual(mock_urlopen.call_count, 2)

    def test_init_db_guard(self):
        db._DB_INITIALIZED = True
        with patch("sqlite3.connect") as mock_connect:
            db.init_db(force=False)
            # Should NOT connect because _DB_INITIALIZED is True
            mock_connect.assert_not_called()

        with patch("sqlite3.connect") as mock_connect:
            mock_conn = MagicMock()
            mock_connect.return_value.__enter__.return_value = mock_conn
            with patch("db.init_experiments_db"):
                db.init_db(force=True)
                # When force=True, connects to DB
                mock_connect.assert_called()

    def test_combined_css_memoization(self):
        assets._CACHED_COMBINED_CSS = None
        css1 = assets.get_combined_css()
        self.assertIn("@font-face", css1)
        self.assertIsNotNone(assets._CACHED_COMBINED_CSS)

        # Subsequent call returns cached object
        css2 = assets.get_combined_css()
        self.assertIs(css1, css2)

    def test_request_manager_has_finished(self):
        mgr = RequestManager()
        self.assertFalse(mgr.has_finished())
        # Simulate pushing a finished request id
        with mgr._lock:
            mgr._finished.append("req-test")
        self.assertTrue(mgr.has_finished())
        with mgr._lock:
            mgr._finished.clear()
        self.assertFalse(mgr.has_finished())

    def test_reranker_instance_reuse(self):
        mock_rerank_cls = MagicMock()
        mock_instance = MagicMock()
        mock_rerank_cls.return_value = mock_instance

        with patch("llama_index.core.postprocessor.SentenceTransformerRerank", mock_rerank_cls):
            with patch("document_pipeline._get_shared_reranker_model", return_value=mock_instance):
                r1 = document_pipeline.load_reranker(top_k=3)
                self.assertEqual(r1.top_n, 3)
                r2 = document_pipeline.load_reranker(top_k=7)
                self.assertEqual(r2.top_n, 7)
    def test_request_manager_clear_queue_for_chat(self):
        from request_models import RequestRuntime
        mgr = RequestManager()
        s1 = RequestSnapshot(
            request_id="q1", chat_id="chat-1", prompt="p1", clean_prompt="p1",
            model="m", context_window=1000, max_thinking=100, num_predict=100,
            has_thinking=False, use_bm25=False, use_reranker=False,
            hyde_mode="off", hyde_model=None, top_k=3, retrieval_k=10,
            memory_enabled=True, chat_history=(), file_includes=(), file_excludes=(),
            request_timeout=0, enable_timeout=False, system_prompt="",
            uploaded_file_names=(), chunk_size=512, created_at=1.0,
        )
        s2 = RequestSnapshot(
            request_id="q2", chat_id="chat-1", prompt="p2", clean_prompt="p2",
            model="m", context_window=1000, max_thinking=100, num_predict=100,
            has_thinking=False, use_bm25=False, use_reranker=False,
            hyde_mode="off", hyde_model=None, top_k=3, retrieval_k=10,
            memory_enabled=True, chat_history=(), file_includes=(), file_excludes=(),
            request_timeout=0, enable_timeout=False, system_prompt="",
            uploaded_file_names=(), chunk_size=512, created_at=2.0,
        )
        s3 = RequestSnapshot(
            request_id="q3", chat_id="chat-2", prompt="p3", clean_prompt="p3",
            model="m", context_window=1000, max_thinking=100, num_predict=100,
            has_thinking=False, use_bm25=False, use_reranker=False,
            hyde_mode="off", hyde_model=None, top_k=3, retrieval_k=10,
            memory_enabled=True, chat_history=(), file_includes=(), file_excludes=(),
            request_timeout=0, enable_timeout=False, system_prompt="",
            uploaded_file_names=(), chunk_size=512, created_at=3.0,
        )
        runtime = RequestRuntime(index=None, template=None)
        mgr.submit(s1, runtime)
        mgr.submit(s2, runtime)
        mgr.submit(s3, runtime)

        self.assertEqual(len(mgr.queued_for_chat("chat-1")), 2)
        self.assertEqual(len(mgr.queued_for_chat("chat-2")), 1)

        removed = mgr.clear_queue_for_chat("chat-1")
        self.assertEqual(set(removed), {"q1", "q2"})
        self.assertEqual(len(mgr.queued_for_chat("chat-1")), 0)
        self.assertEqual(len(mgr.queued_for_chat("chat-2")), 1)


if __name__ == "__main__":
    unittest.main()
