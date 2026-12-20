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


class OpenCodeSetupTests(unittest.TestCase):
    def test_setup_merges_preserves_and_enables_max_thinking(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "opencode.json"
            original = json.dumps({
                "$schema": "https://opencode.ai/config.json",
                "model": "9router/gemini/gemini-3.8-flash",
                "provider": {"9router": {"npm": "@ai-sdk/openai-compatible",
                                         "options": {"baseURL": "https://router.example.com/v1",
                                                     "apiKey": "sk-router"}}},
                "providers": {"other": {"name": "Other"}},
            })
            p.write_text(original)
            res = launch._setup_opencode(
                "https://tunnel.example.com/v1", "sk-test", "qwen4-35b-a3b-abliterated",
                context=204800, config_path=p)
            cfg = json.loads(p.read_text())
            # Existing configuration preserved; ours merged alongside.
            self.assertEqual(cfg["provider"]["9router"]["options"]["baseURL"],
                             "https://router.example.com/v1")
            self.assertEqual(cfg["providers"]["other"], {"name": "Other"})
            entry = cfg["providers"]["qwen4"]
            self.assertEqual(entry["package"], "@opencode/ai/providers/openai-compatible")
            self.assertEqual(entry["settings"]["baseURL"], "https://tunnel.example.com/v1")
            self.assertEqual(entry["settings"]["apiKey"], "sk-test")
            model_cfg = entry["models"]["qwen4-35b-a3b-abliterated"]
            self.assertEqual(cfg["model"], "qwen4/qwen4-35b-a3b-abliterated")
            # Thinking on at max effort: template levels are low/high/xhigh
            # ("max" is rejected by llama.cpp), so max maps to xhigh.
            self.assertEqual(model_cfg["body"]["reasoning_effort"], "xhigh")
            self.assertTrue(model_cfg["body"]["chat_template_kwargs"]["enable_thinking"])
            self.assertEqual(model_cfg["compatibility"]["reasoningField"], "reasoning_content")
            self.assertEqual(model_cfg["capabilities"]["reasoning"]["effort"],
                             ["low", "high", "xhigh"])
            max_variant = [v for v in model_cfg["variants"] if v.get("id") == "max"]
            self.assertEqual(len(max_variant), 1)
            self.assertEqual(max_variant[0]["body"]["reasoning_effort"], "xhigh")
            self.assertEqual(model_cfg["limit"]["context"], 204800)
            self.assertIsNotNone(res["backup"])
            self.assertEqual(res["backup"].read_text(), original)

    def test_setup_updates_endpoint_and_keeps_both_weight_models(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "opencode.json"
            launch._setup_opencode("https://old.example.com", "sk-1", "qwen4-35b-a3b",
                                   config_path=p)  # no /v1 suffix -> normalized
            cfg = json.loads(p.read_text())
            self.assertEqual(cfg["providers"]["qwen4"]["settings"]["baseURL"],
                             "https://old.example.com/v1")
            launch._setup_opencode("https://new.example.com/v1", "sk-2",
                                   "qwen4-35b-a3b-abliterated", config_path=p)
            cfg = json.loads(p.read_text())
            self.assertEqual(cfg["providers"]["qwen4"]["settings"]["baseURL"],
                             "https://new.example.com/v1")
            models = cfg["providers"]["qwen4"]["models"]
            self.assertIn("qwen4-35b-a3b", models)
            self.assertIn("qwen4-35b-a3b-abliterated", models)

    def test_setup_handles_jsonc_comments_and_trailing_commas(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "opencode.jsonc"
            p.write_text('{\n  // my config\n  "model": "x/y",\n}\n')
            launch._setup_opencode("https://t.example.com/v1", "sk-t", "qwen4-35b-a3b",
                                   config_path=p)
            cfg = json.loads(p.read_text())
            self.assertIn("qwen4", cfg["providers"])
            backups = list(Path(td).glob("opencode.jsonc.bak-*"))
            self.assertEqual(len(backups), 1)
            self.assertIn("// my config", backups[0].read_text())

    def test_config_path_env_override(self):
        with unittest.mock.patch.dict("os.environ", {"OPENCODE_CONFIG": "/tmp/custom-oc.json"}):
            self.assertEqual(launch._opencode_config_path(), Path("/tmp/custom-oc.json"))


class NgramSpecTypeKernelTests(unittest.TestCase):
    def _command(self, spec_type, depth, draft_file=None):
        spec = importlib.util.spec_from_file_location(
            "qwen4_serve_kernel_ngram", REPO_ROOT / "kernel" / "serve_qwen4.py")
        kernel = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(kernel)
        old = dict(kernel.CFG)
        kernel.CFG.update({"spec_type": spec_type, "mtp_depth": depth, "api_key": "sk-test"})
        try:
            help_text = ("--ple --threads --threads-batch --flash-attn --cache-type-k "
                         "--cache-type-v --spec-type --spec-draft-n-max --api-key")
            return kernel.server_command("llama-server", "main.gguf", "ple.gguf",
                                         help_text, draft_file=draft_file)
        finally:
            kernel.CFG.clear()
            kernel.CFG.update(old)

    def test_ngram_mod_needs_no_draft_file_or_depth(self):
        cmd = self._command("ngram-mod", 0)
        self.assertIn("--spec-type", cmd)
        self.assertEqual(cmd[cmd.index("--spec-type") + 1], "ngram-mod")
        self.assertNotIn("-md", cmd)
        self.assertNotIn("--spec-draft-n-max", cmd)

    def test_draft_mtp_unchanged(self):
        cmd = self._command("draft-mtp", 2, draft_file="draft.gguf")
        self.assertIn("-md", cmd)
        self.assertEqual(cmd[cmd.index("--spec-type") + 1], "draft-mtp")
        self.assertEqual(cmd[cmd.index("--spec-draft-n-max") + 1], "2")


class IdleExpiryTests(unittest.TestCase):
    def test_idle_expired(self):
        spec = importlib.util.spec_from_file_location(
            "qwen4_serve_kernel", REPO_ROOT / "kernel" / "serve_qwen4.py")
        kernel = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(kernel)
        self.assertFalse(kernel._idle_expired(1000.0, 1000.0 + 14 * 60, 15))
        self.assertTrue(kernel._idle_expired(1000.0, 1000.0 + 15 * 60, 15))
        self.assertFalse(kernel._idle_expired(1000.0, 1000.0 + 9999, 0))


class UxConsistencyTests(unittest.TestCase):
    def test_ready_banner_matches_ctrl_c_mode(self):
        import io
        from contextlib import redirect_stdout

        ev = {"phase": "ready", "endpoint": "https://x.example.com/v1", "model": "m",
              "max_model_len": 204800, "keepalive_min": 480, "self_test_ok": True, "self_test_secs": 12}
        buf_stop = io.StringIO()
        with redirect_stdout(buf_stop):
            launch.render_event(ev, "sk-test", stop_on_interrupt=True)
        self.assertIn("stops the kernel", buf_stop.getvalue())
        self.assertIn("warm-up  : ok (12s)", buf_stop.getvalue())

        buf_detach = io.StringIO()
        with redirect_stdout(buf_detach):
            launch.render_event(ev, "sk-test", stop_on_interrupt=False)
        self.assertIn("detaches only", buf_detach.getvalue())

    def test_find_kaggle_acc_prefers_env(self):
        with unittest.mock.patch.dict("os.environ", {"KAGGLE_ACC_SCRIPT": "/custom/kaggle_acc.py"}):
            self.assertEqual(launch._find_kaggle_acc(), Path("/custom/kaggle_acc.py"))

    def test_watch_waits_for_ready_before_spawning_chatbot(self):
        batches = [
            [(1, {"phase": "tunnel-url", "endpoint": "https://x.example.com/v1"})],
            [(2, {"phase": "ready", "endpoint": "https://x.example.com/v1", "model": "m",
                  "max_model_len": 204800}),
             (3, {"phase": "auto-shutdown"})],
        ]
        spawned = []
        with unittest.mock.patch.object(launch, "read_events", side_effect=batches), \
             unittest.mock.patch.object(launch, "kaggle", return_value=unittest.mock.MagicMock(stdout="", stderr="")), \
             unittest.mock.patch.object(launch, "_remember_endpoint"), \
             unittest.mock.patch.object(launch, "_ensure_chatbot", side_effect=lambda *a, **kw: spawned.append(a[1]) or None), \
             unittest.mock.patch.object(launch.time, "sleep"):
            launch.watch("u/k", "topic", "sk-test", chatbot_port=7860, cleanup=False)
        self.assertEqual(spawned, ["https://x.example.com/v1"])  # once on ready, NOT on tunnel-url


class AutoFailoverTests(unittest.TestCase):
    def test_resolve_auto_accounts_dedupes_and_prefers_cache(self):
        from qwen4kaggle.backends import AccountEntry

        entries = [
            AccountEntry("main", "same_user"),
            AccountEntry("dup", "same_user"),
            AccountEntry("skip", "u_skip", skip_auto=True),
            AccountEntry("cold", "u_cold"),
            AccountEntry("warm", "u_warm", cached_profiles=("unsloth-iq4xs",)),
        ]
        with unittest.mock.patch("qwen4kaggle.backends.load_accounts_config", return_value=entries):
            ordered = launch._resolve_auto_accounts(preferred_profile="unsloth-iq4xs")
        self.assertEqual(ordered, ["warm", "cold", "main"])

    def test_cmd_serve_auto_fails_over_on_quota_error(self):
        import types

        pushed_accs = []

        def fake_kaggle(*args, **kwargs):
            if args[:2] == ("kernels", "list"):
                return unittest.mock.MagicMock(returncode=0, stdout="ok", stderr="")
            if args[:2] == ("config", "view"):
                user = "u_first" if launch.ACC == "acc1" else "u_second"
                return unittest.mock.MagicMock(returncode=0, stdout=f"username: {user}\n", stderr="")
            if args[:2] == ("kernels", "push"):
                pushed_accs.append(launch.ACC)
                if launch.ACC == "acc1":
                    return unittest.mock.MagicMock(
                        returncode=1,
                        stdout="",
                        stderr="Kernel push error: Maximum weekly GPU quota of 30.00 hours reached.",
                    )
                return unittest.mock.MagicMock(
                    returncode=0,
                    stdout="Kernel version 1 successfully pushed.",
                    stderr="",
                )
            return unittest.mock.MagicMock(returncode=0, stdout="", stderr="")

        with tempfile.TemporaryDirectory() as td:
            old_state = launch.STATE_FILE
            old_acc = launch.ACC
            launch.STATE_FILE = Path(td) / ".qwen4-kaggle.json"
            args = types.SimpleNamespace(
                acc="auto",
                user=None,
                slug="qwen4-test",
                context=204800,
                mtp=2,
                spec_type="draft-mtp",
                p2p=False,
                nccl=False,
                env=None,
                mtp_file="MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf",
                mtp_repo="unsloth/Qwen4-35B-A3B-GGUF",
                batch=512,
                ubatch=128,
                kv="f16",
                split="tensor",
                parallel=1,
                threads=4,
                ple_on_gpu=False,
                extra_args="",
                keepalive_min=60,
                idle_stop_min=30,
                weights="unsloth-iq4xs",
                weights_repo=None,
                weights_main=None,
                weights_ple=None,
                weights_ple_repo=None,
                model_name=None,
                llama_tag="b13146",
                api_key="sk-test",
                tunnel_token="",
                tunnel_domain="",
                cache_kernel=None,
                log_dir=td,
                detach=False,
                keep_on_exit=False,
                with_chatbot=False,
                chatbot_port=7860,
                chatbot_host="127.0.0.1",
                opencode_setup=False,
            )
            try:
                with unittest.mock.patch.object(launch, "_resolve_auto_accounts", return_value=["acc1", "acc2"]), \
                     unittest.mock.patch.object(launch, "kaggle", side_effect=fake_kaggle), \
                     unittest.mock.patch.object(launch, "watch") as mock_watch:
                    launch.cmd_serve(args)
                self.assertEqual(pushed_accs, ["acc1", "acc2"])
                mock_watch.assert_called_once()
                self.assertEqual(mock_watch.call_args[0][0], "u_second/qwen4-test")
                saved = json.loads((Path(td) / ".qwen4-kaggle-acc2.json").read_text())
                self.assertEqual(saved["kernel"], "u_second/qwen4-test")
                self.assertEqual(saved["acc"], "acc2")
            finally:
                if launch._RUN_LOG_FH is not None:
                    launch._RUN_LOG_FH.close()
                    launch._RUN_LOG_FH = None
                launch.STATE_FILE = old_state
                launch.ACC = old_acc


if __name__ == "__main__":
    unittest.main()
