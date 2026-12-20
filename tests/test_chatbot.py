import importlib.util
import json
import tempfile
import threading
import time
import unittest
import unittest.mock
import urllib.error
import urllib.request
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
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


class FetchUrlSsrfTests(unittest.TestCase):
    def test_blocks_private_loopback_metadata_and_creds(self):
        for bad in (
            "http://127.0.0.1:8080/health",
            "http://localhost/admin",
            "http://169.254.169.254/latest/meta-data/",
            "http://10.0.0.1/secret",
            "http://192.168.1.1/",
            "http://[::1]/",
            "http://[::ffff:127.0.0.1]/",
            "https://user:pass@example.com/",
            "file:///etc/passwd",
        ):
            ok, reason = chatbot.validate_fetch_url(bad, allow_private=False)
            self.assertFalse(ok, f"should block {bad}")
            self.assertTrue(reason)
            self.assertTrue(chatbot.run_tool("fetch_url", {"url": bad}).startswith("error:"))

    def test_blocks_hostname_resolving_to_private_ip(self):
        fake_info = [(0, 0, 0, "", ("10.20.30.40", 80))]
        with unittest.mock.patch.object(chatbot.socket, "getaddrinfo", return_value=fake_info):
            ok, reason = chatbot.validate_fetch_url("https://rebind.example.com/", allow_private=False)
        self.assertFalse(ok)
        self.assertIn("10.20.30.40", reason)

    def test_allows_public_ip_and_opt_in_override(self):
        fake_pub = [(0, 0, 0, "", ("93.184.216.34", 443))]
        with unittest.mock.patch.object(chatbot.socket, "getaddrinfo", return_value=fake_pub):
            ok, _ = chatbot.validate_fetch_url("https://example.com/", allow_private=False)
        self.assertTrue(ok)
        ok_priv, _ = chatbot.validate_fetch_url("http://127.0.0.1:8080/v1/models", allow_private=True)
        self.assertTrue(ok_priv)

    def test_redirect_handler_blocks_redirect_to_metadata(self):
        handler = chatbot._SafeRedirectHandler()
        req = urllib.request.Request("https://example.com/")
        with self.assertRaises(urllib.error.URLError):
            handler.redirect_request(req, None, 302, "Found", {}, "http://169.254.169.254/latest/")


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

    def test_length_continues_unbounded_until_finished(self):
        calls = {"n": 0}

        class FakeUpstream:
            def chat_once(self, messages, use_tools, temperature, max_tokens):
                calls["n"] += 1
                finish = "stop" if calls["n"] == 12 else "length"
                return {"choices": [{"message": {"content": f"[{calls['n']}]"}, "finish_reason": finish}],
                        "usage": {}}

        events = []
        chatbot.agentic_loop(FakeUpstream(), [{"role": "user", "content": "long"}],
                             emit=events.append)
        deltas = "".join(e["text"] for e in events if e["type"] == "delta")
        self.assertEqual(calls["n"], 12)
        self.assertTrue(deltas.endswith("[12]"))
        self.assertEqual(events[-1]["finish_reason"], "stop")

    def test_repeated_empty_length_replies_stop(self):
        calls = {"n": 0}

        class FakeUpstream:
            def chat_once(self, messages, use_tools, temperature, max_tokens):
                calls["n"] += 1
                return {"choices": [{"message": {"content": ""}, "finish_reason": "length"}],
                        "usage": {}}

        events = []
        chatbot.agentic_loop(FakeUpstream(), [{"role": "user", "content": "long"}],
                             emit=events.append)
        self.assertEqual(calls["n"], 3)
        self.assertEqual(events[-1]["type"], "done")
        self.assertIn("truncated", "".join(e.get("text", "") for e in events))

    def test_upstream_error_after_partial_keeps_emitted_text(self):
        calls = {"n": 0}

        class FakeUpstream:
            def chat_once(self, messages, use_tools, temperature, max_tokens):
                calls["n"] += 1
                if calls["n"] == 1:
                    return {"choices": [{"message": {"content": "partial-code"}, "finish_reason": "length"}],
                            "usage": {}}
                raise RuntimeError("context exploded")

        events = []
        chatbot.agentic_loop(FakeUpstream(), [{"role": "user", "content": "long"}],
                             emit=events.append)
        deltas = "".join(e.get("text", "") for e in events if e["type"] == "delta")
        self.assertIn("partial-code", deltas)
        self.assertEqual(events[-1]["type"], "done")  # not error: UI keeps the partial text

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


class UpstreamStreamTests(unittest.TestCase):
    def test_chat_stream_assembles_deltas_and_tool_calls(self):
        def sse(obj):
            return ("data: " + json.dumps(obj) + "\n\n").encode()

        lines = [
            sse({"choices": [{"delta": {"content": "Hel"}, "finish_reason": None}]}),
            sse({"choices": [{"delta": {"content": "lo"}, "finish_reason": None}]}),
            sse({"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "c1",
                      "function": {"name": "calculator", "arguments": "{\"expression\": \"6*"}}]},
                      "finish_reason": None}]}),
            sse({"choices": [{"delta": {"tool_calls": [{"index": 0,
                      "function": {"arguments": "7\"}"}}]}, "finish_reason": None}]}),
            sse({"choices": [{"delta": {}, "finish_reason": "tool_calls"}],
                 "usage": {"prompt_tokens": 3, "completion_tokens": 9}}),
            b"data: [DONE]\n\n",
        ]

        class FakeResp:
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def __iter__(self):
                return iter(lines)

        upstream = chatbot.Upstream("https://up.example.com/v1", "k", model="m")
        with unittest.mock.patch.object(chatbot.urllib.request, "urlopen",
                                        lambda req, timeout=None: FakeResp()):
            events = list(upstream.chat_stream(
                [{"role": "user", "content": "x"}], True, 0.7, 16384))
        deltas = [e["text"] for e in events if e["type"] == "delta"]
        self.assertEqual(deltas, ["Hel", "lo"])
        final = events[-1]
        self.assertEqual(final["type"], "final")
        self.assertEqual(final["content"], "Hello")
        self.assertEqual(final["finish_reason"], "tool_calls")
        self.assertEqual(final["usage"]["completion_tokens"], 9)
        calls = final["tool_calls"]
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["function"]["name"], "calculator")
        self.assertEqual(json.loads(calls[0]["function"]["arguments"]), {"expression": "6*7"})

    def test_streaming_loop_continues_on_length(self):
        rounds = [[("part1", "length")], [("part2", "stop")]]

        class FakeUpstream:
            def chat_stream(self, messages, use_tools, temperature, max_tokens):
                for text, finish in rounds.pop(0):
                    yield {"type": "delta", "text": text}
                    yield {"type": "final", "content": text, "tool_calls": [],
                           "finish_reason": finish, "usage": {}}

        events = []
        chatbot.agentic_loop(FakeUpstream(), [{"role": "user", "content": "long"}],
                             emit=events.append)
        deltas = "".join(e["text"] for e in events if e["type"] == "delta")
        self.assertEqual(deltas, "part1part2")
        self.assertEqual(events[-1]["finish_reason"], "stop")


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


class _FakeUpstreamHandler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _reply(self, obj):
        data = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self._reply({"data": [{"id": "m1"}], "auth": self.headers.get("Authorization", "")})

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(length).decode() or "{}")
        self._reply({"echo": body, "path": self.path})


class ProxyTests(unittest.TestCase):
    def _start_pair(self):
        upstream_http = ThreadingHTTPServer(("127.0.0.1", 0), _FakeUpstreamHandler)
        threading.Thread(target=upstream_http.serve_forever, daemon=True).start()
        upstream = chatbot.Upstream(
            f"http://127.0.0.1:{upstream_http.server_port}/v1", "sk-upstream", model="m1")
        handler = chatbot.make_handler(upstream, True, log_dir=None)
        proxy_http = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        threading.Thread(target=proxy_http.serve_forever, daemon=True).start()
        self.addCleanup(upstream_http.shutdown)
        self.addCleanup(proxy_http.shutdown)
        return proxy_http.server_port

    def test_proxy_requires_pinned_key(self):
        port = self._start_pair()
        req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/models")
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            urllib.request.urlopen(req, timeout=30)
        self.assertEqual(ctx.exception.code, 401)

    def test_proxy_forwards_get_and_post_with_upstream_key(self):
        port = self._start_pair()
        headers = {"Authorization": "Bearer sk-upstream"}
        with urllib.request.urlopen(
                urllib.request.Request(f"http://127.0.0.1:{port}/v1/models", headers=headers),
                timeout=30) as resp:
            data = json.loads(resp.read().decode())
        self.assertEqual(data["data"][0]["id"], "m1")
        self.assertEqual(data["auth"], "Bearer sk-upstream")  # key seen by upstream

        body = {"model": "m1", "messages": [{"role": "user", "content": "hi"}]}
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=json.dumps(body).encode(),
            headers={**headers, "Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            echoed = json.loads(resp.read().decode())
        self.assertEqual(echoed["echo"], body)
        self.assertEqual(echoed["path"], "/v1/chat/completions")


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
