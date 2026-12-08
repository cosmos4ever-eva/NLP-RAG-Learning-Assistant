import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from demo_guard import (  # noqa: E402
    DemoLimitExceeded,
    begin_demo_request,
    end_demo_request,
    get_demo_status,
    reset_current_visitor,
    run_guarded_model_call,
    set_current_visitor,
)


class DemoGuardTest(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = str(Path(self.temp_dir.name) / "demo-guard.sqlite3")
        self.environment = {
            "DEMO_GUARD_ENABLED": "true",
            "DEMO_DAILY_LIMITS_ENABLED": "true",
            "DEMO_LIVE_ENABLED": "true",
            "DEMO_VISITOR_DAILY_LIMIT": "2",
            "DEMO_GLOBAL_DAILY_LIMIT": "3",
            "DEMO_GUARD_DB_PATH": self.db_path,
        }

    def test_daily_quotas_disabled_by_default_even_with_old_limits(self):
        environment = {**self.environment}
        del environment["DEMO_DAILY_LIMITS_ENABLED"]
        with patch.dict(os.environ, environment, clear=True):
            for index in range(8):
                self.assertEqual("answer", run_guarded_model_call(str(index), "test", lambda: "answer"))
            status = get_demo_status()
        self.assertFalse(status["daily_limits_enabled"])
        self.assertEqual(8, status["global_used"])
        self.assertEqual(8, status["visitor_used"])
        self.assertIsNone(status["global_remaining"])
        self.assertIsNone(status["visitor_remaining"])

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_repeated_prompt_uses_cache_without_spending_another_call(self):
        calls = []
        token = set_current_visitor("visitor-a")
        try:
            with patch.dict(os.environ, self.environment, clear=False):
                first = run_guarded_model_call(
                    "explain embeddings", "deepseek:chat", lambda: calls.append(1) or "answer"
                )
                second = run_guarded_model_call(
                    "explain embeddings", "deepseek:chat", lambda: calls.append(2) or "other"
                )
                status = get_demo_status()
        finally:
            reset_current_visitor(token)

        self.assertEqual("answer", first)
        self.assertEqual("answer", second)
        self.assertEqual([1], calls)
        self.assertEqual(1, status["visitor_used"])
        self.assertEqual(1, status["global_used"])

    def test_visitor_limit_blocks_new_prompts(self):
        token = set_current_visitor("visitor-a")
        try:
            with patch.dict(os.environ, self.environment, clear=False):
                run_guarded_model_call("one", "deepseek:chat", lambda: "1")
                run_guarded_model_call("two", "deepseek:chat", lambda: "2")
                with self.assertRaisesRegex(DemoLimitExceeded, "个人体验额度"):
                    run_guarded_model_call("three", "deepseek:chat", lambda: "3")
        finally:
            reset_current_visitor(token)

    def test_cache_is_not_shared_between_visitors(self):
        calls = []
        with patch.dict(os.environ, self.environment, clear=False):
            for visitor in ("visitor-a", "visitor-b"):
                token = set_current_visitor(visitor)
                try:
                    run_guarded_model_call(
                        "same personalized prompt",
                        "agent",
                        lambda visitor=visitor: calls.append(visitor) or visitor,
                    )
                finally:
                    reset_current_visitor(token)

        self.assertEqual(["visitor-a", "visitor-b"], calls)

    def test_multiple_model_calls_in_one_request_spend_one_visitor_task(self):
        token = set_current_visitor("visitor-a")
        request_token = begin_demo_request()
        try:
            with patch.dict(os.environ, self.environment, clear=False):
                run_guarded_model_call("plan", "agent", lambda: "p")
                run_guarded_model_call("review", "agent", lambda: "r")
                status = get_demo_status()
        finally:
            end_demo_request(request_token)
            reset_current_visitor(token)

        self.assertEqual(1, status["visitor_used"])
        self.assertEqual(2, status["global_used"])

    def test_global_limit_is_shared_between_visitors(self):
        with patch.dict(os.environ, self.environment, clear=False):
            for visitor, prompt in (("a", "one"), ("a", "two"), ("b", "three")):
                token = set_current_visitor(visitor)
                try:
                    run_guarded_model_call(prompt, "deepseek:chat", lambda: prompt)
                finally:
                    reset_current_visitor(token)

            token = set_current_visitor("c")
            try:
                with self.assertRaisesRegex(DemoLimitExceeded, "全站体验额度"):
                    run_guarded_model_call("four", "deepseek:chat", lambda: "4")
            finally:
                reset_current_visitor(token)

    def test_failed_provider_call_does_not_consume_quota(self):
        token = set_current_visitor("visitor-a")
        try:
            with patch.dict(os.environ, self.environment, clear=False):
                with self.assertRaisesRegex(RuntimeError, "provider failed"):
                    run_guarded_model_call(
                        "broken", "deepseek:chat", lambda: (_ for _ in ()).throw(RuntimeError("provider failed"))
                    )
                status = get_demo_status()
        finally:
            reset_current_visitor(token)

        self.assertEqual(0, status["visitor_used"])
        self.assertEqual(0, status["global_used"])

    def test_kill_switch_blocks_live_calls(self):
        environment = {**self.environment, "DEMO_LIVE_ENABLED": "false"}
        token = set_current_visitor("visitor-a")
        try:
            with patch.dict(os.environ, environment, clear=False):
                with self.assertRaisesRegex(DemoLimitExceeded, "暂停"):
                    run_guarded_model_call("one", "deepseek:chat", lambda: "1")
        finally:
            reset_current_visitor(token)


if __name__ == "__main__":
    unittest.main()
