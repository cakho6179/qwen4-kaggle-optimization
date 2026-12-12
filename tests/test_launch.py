import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("qwen4_launch", REPO_ROOT / "launch.py")
launch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launch)


class LaunchStateTests(unittest.TestCase):
    def test_new_events_filters_seen(self):
        events = [(10, {"phase": "a"}), (20, {"phase": "b"}), (30, {"phase": "c"})]
        self.assertEqual([ev["phase"] for _, ev in launch._new_events(events, 20)], ["c"])
        self.assertEqual(launch._new_events(events, 30), [])

    def test_remember_endpoint_persists_to_state_file(self):
        with tempfile.TemporaryDirectory() as td:
            state = Path(td) / "state.json"
            state.write_text(json.dumps({"kernel": "u/k", "api_key": "sk-x"}))
            old = launch.STATE_FILE
            launch.STATE_FILE = state
            try:
                launch._remember_endpoint("https://example.com/v1", "qwen4-35b-a3b")
            finally:
                launch.STATE_FILE = old
            saved = json.loads(state.read_text())
            self.assertEqual(saved["endpoint"], "https://example.com/v1")
            self.assertEqual(saved["model"], "qwen4-35b-a3b")
            self.assertEqual(saved["api_key"], "sk-x")  # existing fields preserved

    def test_uncensored_alias_resolves_to_sc117_iq4xs(self):
        resolved = launch.resolve_profile("uncensored")
        self.assertEqual(resolved["label"], "sc117-abliterated-iq4xs")
        self.assertIn("abliterated", resolved["repo"])


class StopKernelTests(unittest.TestCase):
    def test_stop_kernel_deletes_with_yes(self):
        calls = {}

        class FakeResult:
            returncode = 0
            stdout = "deleted"
            stderr = ""

        def fake_kaggle(*args, **kwargs):
            calls["args"] = args
            calls["input_data"] = kwargs.get("input_data")
            return FakeResult()

        old = launch.kaggle
        launch.kaggle = fake_kaggle
        try:
            self.assertTrue(launch.stop_kernel("someuser/qwen4-t4x2-serve"))
        finally:
            launch.kaggle = old
        self.assertEqual(calls["args"], ("kernels", "delete", "someuser/qwen4-t4x2-serve"))
        self.assertEqual(calls["input_data"], "yes\n")


class KernelLogCleanupTests(unittest.TestCase):
    def test_decode_kernel_log_json_and_raw(self):
        raw = json.dumps([
            {"stream_name": "stdout", "time": 2, "data": "world"},
            {"stream_name": "stdout", "time": 1, "data": "hello "},
        ])
        self.assertEqual(launch.decode_kernel_log(raw), "hello world")
        self.assertEqual(launch.decode_kernel_log("plain text"), "plain text")
        self.assertEqual(launch.decode_kernel_log(""), "")

    def test_cleanup_fetches_log_before_delete(self):
        calls = []

        class FakeResult:
            def __init__(self, rc, out):
                self.returncode = rc
                self.stdout = out
                self.stderr = ""

        def fake_kaggle(*args, **kwargs):
            calls.append(args[1])
            if args[1] == "logs":
                return FakeResult(0, json.dumps([{"stream_name": "stdout", "time": 1, "data": "log-body"}]))
            return FakeResult(0, "deleted")

        old = launch.kaggle
        launch.kaggle = fake_kaggle
        try:
            with tempfile.TemporaryDirectory() as td:
                saved = launch.cleanup_kernel("someuser/qwen4-t4x2-serve", Path(td), delete=True)
                self.assertIsNotNone(saved)
                self.assertEqual(saved.read_text(encoding="utf-8"), "log-body")
                self.assertEqual(calls, ["logs", "delete"])
        finally:
            launch.kaggle = old


class KaggleJsonTests(unittest.TestCase):
    def test_reads_username_only(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "kaggle.json"
            p.write_text(json.dumps({"username": "someuser", "key": "secret-not-printed"}))
            self.assertEqual(launch._read_kaggle_username(p), "someuser")

    def test_missing_file_returns_empty(self):
        self.assertEqual(launch._read_kaggle_username(Path("/nonexistent/kaggle.json")), "")


class KaggleJsonResolutionTests(unittest.TestCase):
    def test_project_local_takes_precedence_over_home(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "kaggle").mkdir()
            (root / "kaggle" / "kaggle.json").write_text("{}")
            old_here = launch.HERE
            launch.HERE = root
            try:
                with unittest.mock.patch.dict("os.environ", {}, clear=True):
                    self.assertEqual(launch._resolve_kaggle_json(), root / "kaggle" / "kaggle.json")
            finally:
                launch.HERE = old_here

    def test_env_config_dir_wins_over_project_local(self):
        with tempfile.TemporaryDirectory() as td:
            env_dir = Path(td) / "cfg"
            env_dir.mkdir()
            (env_dir / "kaggle.json").write_text("{}")
            with unittest.mock.patch.dict("os.environ", {"KAGGLE_CONFIG_DIR": str(env_dir)}):
                self.assertEqual(launch._resolve_kaggle_json(), env_dir / "kaggle.json")


class IdleExpiryTests(unittest.TestCase):
    def test_idle_expired(self):
        spec = importlib.util.spec_from_file_location(
            "qwen4_serve_kernel", REPO_ROOT / "kernel" / "serve_qwen4.py")
        kernel = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(kernel)
        self.assertFalse(kernel._idle_expired(1000.0, 1000.0 + 14 * 60, 15))
        self.assertTrue(kernel._idle_expired(1000.0, 1000.0 + 15 * 60, 15))
        self.assertFalse(kernel._idle_expired(1000.0, 1000.0 + 9999, 0))


if __name__ == "__main__":
    unittest.main()
