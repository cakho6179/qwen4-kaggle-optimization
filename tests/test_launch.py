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


if __name__ == "__main__":
    unittest.main()
