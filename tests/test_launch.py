import importlib.util
import json
import tempfile
import time
import unittest
import unittest.mock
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


class PerAccountStateTests(unittest.TestCase):
    def _patched_state(self, td):
        old = launch.STATE_FILE
        launch.STATE_FILE = Path(td) / ".qwen4-kaggle.json"
        return old

    def test_state_file_for_paths(self):
        with tempfile.TemporaryDirectory() as td:
            old = self._patched_state(td)
            try:
                self.assertEqual(launch._state_file_for(None), Path(td) / ".qwen4-kaggle.json")
                self.assertEqual(launch._state_file_for("acc3"), Path(td) / ".qwen4-kaggle-acc3.json")
            finally:
                launch.STATE_FILE = old

    def test_resolve_prefers_per_account_file(self):
        with tempfile.TemporaryDirectory() as td:
            old = self._patched_state(td)
            try:
                (Path(td) / ".qwen4-kaggle.json").write_text(json.dumps({"acc": "acc1", "kernel": "a/k"}))
                (Path(td) / ".qwen4-kaggle-acc3.json").write_text(json.dumps({"acc": "acc3", "kernel": "b/k"}))
                st, path = launch._load_state_and_path("acc3")
                self.assertEqual(st["kernel"], "b/k")
                self.assertEqual(path.name, ".qwen4-kaggle-acc3.json")
                # Legacy fallback: default file written for acc1 serves acc1 when no per-acc file exists.
                st, path = launch._load_state_and_path("acc1")
                self.assertEqual(st["kernel"], "a/k")
                self.assertEqual(path.name, ".qwen4-kaggle.json")
            finally:
                launch.STATE_FILE = old

    def test_resolve_newest_per_account_when_default_missing(self):
        with tempfile.TemporaryDirectory() as td:
            old = self._patched_state(td)
            try:
                older = Path(td) / ".qwen4-kaggle-acc3.json"
                newer = Path(td) / ".qwen4-kaggle-acc4.json"
                older.write_text(json.dumps({"acc": "acc3", "kernel": "a/k"}))
                time.sleep(0.02)
                newer.write_text(json.dumps({"acc": "acc4", "kernel": "b/k"}))
                st, path = launch._load_state_and_path()
                self.assertEqual(st["acc"], "acc4")
                self.assertEqual(path, newer)
            finally:
                launch.STATE_FILE = old


class FakeProc:
    def __init__(self, alive=True):
        self._alive = alive
        self.terminated = False
        self.killed = False

    def poll(self):
        return None if self._alive else 1

    def terminate(self):
        self.terminated = True
        self._alive = False

    def kill(self):
        self.killed = True
        self._alive = False

    def wait(self, timeout=None):
        self._alive = False
        return 0


class ChatbotSpawnTests(unittest.TestCase):
    def test_spawn_guards(self):
        self.assertIsNone(launch._spawn_chatbot("", "sk-x", 7860, "logs"))
        self.assertIsNone(launch._spawn_chatbot("https://e.example.com/v1", "sk-x", None, "logs"))
        self.assertIsNone(launch._spawn_chatbot("https://e.example.com/v1", "sk-x", 0, "logs"))

    def test_spawn_command_line(self):
        calls = {}

        def fake_popen(cmd, **kwargs):
            calls["cmd"] = cmd
            calls["kwargs"] = kwargs
            return FakeProc()

        with tempfile.TemporaryDirectory() as td:
            with unittest.mock.patch.object(launch.subprocess, "Popen", fake_popen):
                proc = launch._spawn_chatbot("https://e.example.com/v1", "sk-secret", 7861, td)
            self.assertIsNotNone(proc)
            cmd = calls["cmd"]
            self.assertTrue(cmd[1].endswith("chatbot/server.py") or cmd[1].endswith("chatbot\\server.py"), cmd)
            self.assertEqual(cmd[cmd.index("--upstream") + 1], "https://e.example.com/v1")
            self.assertEqual(cmd[cmd.index("--key") + 1], "sk-secret")
            self.assertEqual(cmd[cmd.index("--port") + 1], "7861")
            self.assertTrue(list(Path(td).glob("chatbot-*.out")))

    def test_ensure_reuses_running_and_respawns_dead(self):
        running = FakeProc(alive=True)
        self.assertIs(launch._ensure_chatbot(running, "https://e/v1", "k", 7860, "logs"), running)
        dead = FakeProc(alive=False)
        with unittest.mock.patch.object(launch, "_spawn_chatbot", return_value=FakeProc()) as spawn:
            proc = launch._ensure_chatbot(dead, "https://e/v1", "k", 7860, "logs")
            self.assertIsNotNone(proc)
            spawn.assert_called_once()

    def test_terminate_running_proc(self):
        proc = FakeProc(alive=True)
        launch._terminate_proc(proc)
        self.assertTrue(proc.terminated)
        self.assertFalse(proc.killed)
        launch._terminate_proc(FakeProc(alive=False))  # no-op, must not raise
        launch._terminate_proc(None)


class StableLocalConfigTests(unittest.TestCase):
    def _patched_here(self, td):
        old = launch.HERE
        launch.HERE = Path(td)
        return old

    def test_stable_api_key_from_project_file(self):
        with tempfile.TemporaryDirectory() as td:
            old = self._patched_here(td)
            try:
                self.assertEqual(launch._load_stable_api_key(), "")
                (Path(td) / "kaggle").mkdir()
                (Path(td) / "kaggle" / "api-key.txt").write_text("  sk-stable123\n")
                self.assertEqual(launch._load_stable_api_key(), "sk-stable123")
            finally:
                launch.HERE = old

    def test_tunnel_config_from_project_file(self):
        with tempfile.TemporaryDirectory() as td:
            old = self._patched_here(td)
            try:
                self.assertEqual(launch._load_tunnel_config(), {})
                (Path(td) / "kaggle").mkdir()
                (Path(td) / "kaggle" / "tunnel.json").write_text(
                    json.dumps({"domain": "qwen4.example.com", "token": "tok"}))
                cfg = launch._load_tunnel_config()
                self.assertEqual(cfg["domain"], "qwen4.example.com")
                self.assertEqual(cfg["token"], "tok")
                (Path(td) / "kaggle" / "tunnel.json").write_text("not json")
                self.assertEqual(launch._load_tunnel_config(), {})
            finally:
                launch.HERE = old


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
