import importlib.util
import unittest
from datetime import datetime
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


if __name__ == "__main__":
    unittest.main()
