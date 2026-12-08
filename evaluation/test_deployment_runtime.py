import sys
import unittest
from pathlib import Path
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from deployment_runtime import (
    backend_process_spec,
    build_backend_environment,
    build_local_api_session,
    get_local_api_client,
    install_local_api_client,
)
from frontend_runtime import resolve_frontend_renderer


class DeploymentRuntimeTest(unittest.TestCase):
    def test_backend_starts_from_backend_directory(self):
        command, cwd = backend_process_spec(ROOT, 8123)

        self.assertEqual(ROOT / "backend", cwd)
        self.assertEqual("main:app", command[3])
        self.assertEqual("8123", command[-1])

    def test_model_secrets_are_forwarded_to_backend(self):
        values = {
            "DEEPSEEK_API_KEY": "deepseek-secret",
            "DEEPSEEK_MODEL": "deepseek-chat",
            "LEARNING_MODEL_PROVIDER": "deepseek",
            "AGENT_MODEL_PROVIDER": "deepseek",
            "ECNUGPT_API_KEY": "ecnu-secret",
            "ECNUGPT_MODEL": "ecnu-plus",
            "DEMO_GUARD_ENABLED": "true",
            "DEMO_VISITOR_DAILY_LIMIT": "3",
            "DEMO_GLOBAL_DAILY_LIMIT": "30",
        }

        environment = build_backend_environment(
            {"EXISTING": "kept"},
            lambda name: values.get(name, ""),
        )

        self.assertEqual("kept", environment["EXISTING"])
        for name, value in values.items():
            self.assertEqual(value, environment[name])

    def test_empty_optional_secrets_do_not_overwrite_existing_environment(self):
        environment = build_backend_environment(
            {"DEEPSEEK_MODEL": "existing-model"},
            lambda _name: "",
        )

        self.assertEqual("existing-model", environment["DEEPSEEK_MODEL"])

    def test_local_backend_bypasses_cloud_proxy(self):
        environment = build_backend_environment(
            {"NO_PROXY": "metadata.internal", "no_proxy": "metadata.internal"},
            lambda _name: "",
        )

        for name in ("NO_PROXY", "no_proxy"):
            hosts = environment[name].split(",")
            self.assertIn("127.0.0.1", hosts)
            self.assertIn("localhost", hosts)
            self.assertIn("metadata.internal", hosts)

    def test_local_api_session_ignores_proxy_environment(self):
        session = build_local_api_session()

        self.assertFalse(session.trust_env)

    def test_in_process_client_can_replace_http_session(self):
        client = object()
        install_local_api_client(client)
        try:
            self.assertIs(client, get_local_api_client())
        finally:
            install_local_api_client(None)

    def test_stale_frontend_module_is_reloaded_after_cloud_hot_update(self):
        rendered = []
        stale_module = SimpleNamespace(render_app=lambda: rendered.append("stale"))
        fresh_module = SimpleNamespace(render_app=lambda: rendered.append("rendered"))
        reloaded = []

        renderer = resolve_frontend_renderer(
            stale_module,
            reload_module=lambda module: reloaded.append(module) or fresh_module,
        )
        renderer()

        self.assertEqual([stale_module], reloaded)
        self.assertEqual(["rendered"], rendered)


if __name__ == "__main__":
    unittest.main()
