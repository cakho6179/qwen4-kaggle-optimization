import importlib.util
import json
import tempfile
import threading
import time
import unittest
import urllib.request
from datetime import datetime
from http.server import ThreadingHTTPServer
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("qwen4_chatbot_server", REPO_ROOT / "chatbot" / "server.py")
chatbot = importlib.util.module_from_spec(spec)
spec.loader.exec_module(chatbot)


class CalculatorTests(unittest.TestCase):
    def test_arithmetic(self):
        self.assertEqual(chatbot.eval_calculator("123*456"), "56088")
        self.assertEqual(chatbot.eval_calculator("(1+2)*(3-4)/2"), "-1.5")
        self.assertEqual(chatbot.eval_calculator("2**10"), "1024")
        self.assertEqual(chatbot.eval_calculator("-5 + +3"), "-2")

    def test_rejects_non_arithmetic(self):
        for expr in ("__import__('os')", "open('x')", "x + 1", "1; 2", "[1,2][0]"):
            self.assertTrue(chatbot.eval_calculator(expr).startswith("error:"), expr)

    def test_rejects_huge_exponent_and_div_zero(self):
        self.assertTrue(chatbot.eval_calculator("2**1000").startswith("error:"))
        self.assertTrue(chatbot.eval_calculator("1/0").startswith("error:"))


class ToolDispatchTests(unittest.TestCase):
    def test_calculator_tool(self):
        self.assertEqual(chatbot.run_tool("calculator", {"expression": "6*7"}), "42")

    def test_current_time_tool(self):
        out = chatbot.run_tool("current_time", {})
        datetime.fromisoformat(out)  # must parse as ISO timestamp

    def test_fetch_url_rejects_non_http(self):
        self.assertTrue(chatbot.run_tool("fetch_url", {"url": "file:///etc/passwd"}).startswith("error:"))
        self.assertTrue(chatbot.run_tool("fetch_url", {"url": "ftp://x"}).startswith("error:"))

    def test_unknown_tool(self):
        self.assertIn("unknown tool", chatbot.run_tool("nope", {}))


class AgenticLoopTests(unittest.TestCase):
    def test_tool_round_then_final_answer(self):
        calls = {"n": 0}

        class FakeUpstream:
            def chat_once(self, messages, use_tools, temperature, max_tokens):
                calls["n"] += 1
                if calls["n"] == 1:
                    return {"choices": [{"message": {"content": "", "tool_calls": [
                        {"id": "c1", "function": {"name": "calculator",
                                                  "arguments": '{"expression": "6*7"}'}}]}}],
                            "usage": {"prompt_tokens": 10, "completion_tokens": 5}}
                return {"choices": [{"message": {"content": "42"}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 12, "completion_tokens": 3}}

        events = []
        chatbot.agentic_loop(FakeUpstream(), [{"role": "user", "content": "what is 6*7?"}], emit=events.append)
        kinds = [e["type"] for e in events]
        self.assertEqual(kinds, ["tool", "delta", "done"])
        self.assertEqual(events[0]["result"], "42")
        self.assertEqual(events[1]["text"], "42")
        self.assertEqual(events[2]["usage"], {"prompt_tokens": 22, "completion_tokens": 8})


class LengthContinuationTests(unittest.TestCase):
    def test_length_is_auto_continued(self):
        replies = [("<html>part1", "length"), ("part2", "length"), ("part3</html>", "stop")]
        seen_histories = []

        class FakeUpstream:
            def chat_once(self, messages, use_tools, temperature, max_tokens):
                seen_histories.append([m.get("content") for m in messages])
                text, finish = replies.pop(0)
                return {"choices": [{"message": {"content": text}, "finish_reason": finish}],
                        "usage": {"prompt_tokens": 5, "completion_tokens": 5}}

        events = []
        chatbot.agentic_loop(FakeUpstream(), [{"role": "user", "content": "write code"}],
                             emit=events.append)
        deltas = "".join(e["text"] for e in events if e["type"] == "delta")
        self.assertEqual(deltas, "<html>part1part2part3</html>")
        self.assertEqual(events[-1]["type"], "done")
        self.assertEqual(events[-1]["finish_reason"], "stop")
        # The continuation round must carry the partial answer + continue instruction.
        self.assertIn(chatbot.CONTINUE_PROMPT, seen_histories[1])

    def test_length_cap_notes_truncation_instead_of_error(self):
        class FakeUpstream:
            def chat_once(self, messages, use_tools, temperature, max_tokens):
                return {"choices": [{"message": {"content": "chunk"}, "finish_reason": "length"}],
                        "usage": {}}

        events = []
        chatbot.agentic_loop(FakeUpstream(), [{"role": "user", "content": "write code"}],
                             max_continuations=2, emit=events.append)
        deltas = "".join(e["text"] for e in events if e["type"] == "delta")
        self.assertIn("chunkchunkchunk", deltas)  # initial + 2 continuations
        self.assertIn("truncated", deltas)
        self.assertEqual(events[-1]["type"], "done")
        self.assertEqual(events[-1]["finish_reason"], "length")


class StateDiscoveryTests(unittest.TestCase):
    def test_fallback_to_newest_per_account_state(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / ".qwen4-kaggle-acc3.json").write_text(json.dumps({
                "endpoint": "https://old.example.com/v1", "api_key": "sk-old", "model": "m1"}))
            time.sleep(0.02)
            (root / ".qwen4-kaggle-acc4.json").write_text(json.dumps({
                "endpoint": "https://new.example.com/v1", "api_key": "sk-new", "model": "m2"}))
            cfg, path = chatbot.find_state_config(root / ".qwen4-kaggle.json")
            self.assertEqual(cfg["endpoint"], "https://new.example.com/v1")
            self.assertEqual(path.name, ".qwen4-kaggle-acc4.json")

    def test_primary_state_with_endpoint_wins(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            primary = root / ".qwen4-kaggle.json"
            primary.write_text(json.dumps({
                "endpoint": "https://main.example.com/v1", "api_key": "sk-main"}))
            (root / ".qwen4-kaggle-acc4.json").write_text(json.dumps({
                "endpoint": "https://new.example.com/v1", "api_key": "sk-new"}))
            cfg, path = chatbot.find_state_config(primary)
            self.assertEqual(cfg["api_key"], "sk-main")
            self.assertEqual(path, primary)


class ChatbotLogTests(unittest.TestCase):
    def test_conversation_is_logged_per_run(self):
        class FakeUpstream:
            def __init__(self):
                self.calls = 0

            def chat_once(self, messages, use_tools, temperature, max_tokens):
                self.calls += 1
                if self.calls == 1:
                    return {"choices": [{"message": {"content": "", "tool_calls": [
                        {"id": "c1", "function": {"name": "calculator",
                                                  "arguments": '{"expression": "6*7"}'}}]}}],
                            "usage": {"prompt_tokens": 5, "completion_tokens": 2}}
                return {"choices": [{"message": {"content": "42"}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 7, "completion_tokens": 1}}

        with tempfile.TemporaryDirectory() as td:
            handler = chatbot.make_handler(FakeUpstream(), True, log_dir=Path(td))
            server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                body = {"messages": [{"role": "user", "content": "what is 6*7?"}], "tools_enabled": True}
                req = urllib.request.Request(
                    f"http://127.0.0.1:{server.server_port}/api/chat",
                    data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=30) as resp:
                    text = resp.read().decode()
            finally:
                server.shutdown()
                if handler.log_fh is not None:
                    handler.log_fh.close()
            self.assertIn('"result": "42"', text)
            files = list(Path(td).glob("chatbot-*.jsonl"))
            self.assertEqual(len(files), 1)
            records = [json.loads(ln) for ln in files[0].read_text(encoding="utf-8").splitlines() if ln.strip()]
            kinds = [r["type"] for r in records]
            self.assertEqual(kinds[0], "user")
            self.assertEqual([r["event"]["type"] for r in records[1:]], ["tool", "delta", "done"])


if __name__ == "__main__":
    unittest.main()
