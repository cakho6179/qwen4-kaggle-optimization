import unittest
from unittest import mock

from qwen4kaggle import api as api_mod
from qwen4kaggle.api import (
    auth_headers,
    banner_text,
    cloudflared_release_url,
    endpoint_record,
    format_event_log,
    generate_api_key,
    make_ntfy_topic,
    parse_ntfy_lines,
    parse_tunnel_url,
    tunnel_command,
)
from qwen4kaggle.runtime import make_server_command

HELP_WITH_KEY = "--ple -ot --split-mode --tensor-split --api-key KEY --flash-attn on"


class ApiHelperTests(unittest.TestCase):
    def test_generate_api_key(self):
        k1, k2 = generate_api_key(), generate_api_key()
        self.assertTrue(k1.startswith("sk-"))
        self.assertGreaterEqual(len(k1), 20)
        self.assertNotEqual(k1, k2)

    def test_make_ntfy_topic(self):
        t = make_ntfy_topic()
        self.assertTrue(t.startswith("q4k-"))
        self.assertGreaterEqual(len(t), 20)

    def test_parse_tunnel_url(self):
        self.assertEqual(
            parse_tunnel_url("INF |  https://abc-def.trycloudflare.com | ready"),
            "https://abc-def.trycloudflare.com")
        self.assertIsNone(parse_tunnel_url("waiting for connection"))
        self.assertIsNone(parse_tunnel_url("http://127.0.0.1:8080"))

    def test_cloudflared_release_url_and_command(self):
        self.assertIn("cloudflare/cloudflared/releases", cloudflared_release_url())
        self.assertTrue(cloudflared_release_url().endswith("cloudflared-linux-amd64"))
        cmd = tunnel_command("cloudflared", 8080)
        self.assertIn("tunnel", cmd)
        self.assertIn("http://127.0.0.1:8080", cmd)
        self.assertIn("--protocol", cmd)

    def test_format_event_log_and_publish_noop_without_topic(self):
        line = format_event_log("ready", {"endpoint": "https://x/v1"})
        self.assertIn("PHASE ready", line)
        self.assertIn("https://x/v1", line)
        self.assertFalse(api_mod.publish_event("", "ready", endpoint="https://x/v1"))

    def test_parse_ntfy_lines(self):
        lines = [
            '{"event":"message","time":111,"message":"{\\"phase\\": \\"ready\\", \\"endpoint\\": \\"https://x/v1\\"}"}',
            '{"event":"keepalive","time":112}',
            'not json',
            '{"event":"message","time":113,"message":"not-json-message"}',
        ]
        events = parse_ntfy_lines(lines)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0], (111, {"phase": "ready", "endpoint": "https://x/v1"}))

    def test_endpoint_record_and_banner(self):
        rec = endpoint_record("https://abc.trycloudflare.com/", "sk-secret", "qwen4-35b-a3b", 204800)
        self.assertEqual(rec["base_url"], "https://abc.trycloudflare.com")
        self.assertEqual(rec["api_base"], "https://abc.trycloudflare.com/v1")
        text = banner_text(rec)
        self.assertIn("ENDPOINT", text)
        self.assertIn("sk-secret", text)
        self.assertIn("/chat/completions", text)

    def test_auth_headers(self):
        self.assertEqual(auth_headers("sk-x"), {"Authorization": "Bearer sk-x"})
        self.assertEqual(auth_headers(""), {})
        self.assertEqual(auth_headers(None), {})


class ServerApiKeyTests(unittest.TestCase):
    def test_api_key_flag_added_when_supported(self):
        cmd = make_server_command("llama-server", "m", "p", help_text=HELP_WITH_KEY, api_key="sk-abc")
        self.assertEqual(cmd[cmd.index("--api-key") + 1], "sk-abc")

    def test_api_key_requested_but_unsupported_build_rejected(self):
        with self.assertRaises(RuntimeError):
            make_server_command("llama-server", "m", "p", help_text="--ple -ot", api_key="sk-abc")


class CheckEndpointTests(unittest.TestCase):
    def test_check_endpoint_uses_bearer_key(self):
        class FakeResp:
            def __init__(self, payload):
                self._payload = payload
            def raise_for_status(self):
                pass
            def json(self):
                return self._payload

        seen = {}

        def fake_get(url, headers=None, timeout=None):
            seen["url"] = url
            seen["headers"] = headers
            return FakeResp({"data": [{"id": "qwen4-35b-a3b"}]})

        def fake_post(url, json=None, headers=None, timeout=None):
            return FakeResp({"choices": [{"message": {"content": "OK"}}]})

        with mock.patch.object(api_mod.requests, "get", side_effect=fake_get), \
             mock.patch.object(api_mod.requests, "post", side_effect=fake_post):
            result = api_mod.check_endpoint("https://abc.trycloudflare.com/v1", "sk-k", "qwen4-35b-a3b")
        self.assertTrue(result["ok"])
        self.assertEqual(result["sample_text"], "OK")
        self.assertEqual(seen["headers"]["Authorization"], "Bearer sk-k")
        self.assertIn("/v1/models", seen["url"])


if __name__ == "__main__":
    unittest.main()
