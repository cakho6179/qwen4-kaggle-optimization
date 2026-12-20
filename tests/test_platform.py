"""Tests for profiles, telemetry, backends, gateway, CLI, and NIAH helpers."""
from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from qwen4kaggle import __version__, cli, profiles
from qwen4kaggle.backends import (
    AccountEntry,
    ColabT4Backend,
    KaggleT4x2Backend,
    LocalLlamaBackend,
    get_backend,
    load_accounts_config,
    select_account,
)
from qwen4kaggle.gateway import (
    GatewayRouter,
    UpstreamTarget,
    create_gateway_server,
    parse_upstream_spec,
)
from qwen4kaggle.telemetry import InferenceMetrics, percentiles

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_script(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class ProfileParityTests(unittest.TestCase):
    def test_launch_and_kernel_match_canonical_profiles(self):
        launch = _load_script("qwen4_launch_parity", "launch.py")
        kernel = _load_script("qwen4_kernel_parity", "kernel/serve_qwen4.py")
        self.assertEqual(launch.MODEL_PROFILES, profiles.MODEL_PROFILES)
        self.assertEqual(launch.PROFILE_ALIASES, profiles.PROFILE_ALIASES)
        for key, prof in profiles.MODEL_PROFILES.items():
            expected = (prof["repo"], prof["main"], prof["ple_repo"], prof["ple"], prof["model_name"])
            self.assertEqual(kernel.MODEL_PROFILES[key], expected)

    def test_resolve_errors_and_custom(self):
        with self.assertRaises(ValueError):
            profiles.resolve_profile("does-not-exist")
        with self.assertRaises(ValueError):
            profiles.resolve_profile("custom", custom_repo="a/b")
        with self.assertRaises(ValueError):
            profiles.resolve_profile("custom", custom_repo="a/b", custom_main="m.gguf")
        res = profiles.resolve_profile("custom", custom_repo="a/b", custom_main="m.gguf", custom_ple="p.gguf")
        self.assertEqual(res["ple_repo"], "a/b")
        self.assertEqual(res["label"], "custom")


class TelemetryTests(unittest.TestCase):
    def test_percentiles_empty_single_and_interpolated(self):
        self.assertEqual(percentiles([])["p50"], None)
        self.assertEqual(percentiles([2.5])["p95"], 2.5)
        res = percentiles([1, 2, 3, 4, 5], (0.5, 0.95, 0.99))
        self.assertEqual(res["p50"], 3.0)
        self.assertAlmostEqual(res["p95"], 4.8, places=4)
        self.assertAlmostEqual(res["p99"], 4.96, places=4)

    def test_metrics_prometheus_and_jsonl(self):
        with tempfile.TemporaryDirectory() as td:
            log_path = Path(td) / "metrics.jsonl"
            m = InferenceMetrics(log_path=log_path)
            m.set_backend_up("kaggle-a", True)
            m.enter_request()
            m.record_request(
                backend="kaggle-a",
                status=200,
                duration_s=2.0,
                ttft_s=0.4,
                prompt_tokens=100,
                completion_tokens=80,
            )
            m.leave_request()
            m.record_request(backend="kaggle-a", status=503, duration_s=0.1, error_kind="http_503")
            snap = m.snapshot()
            self.assertEqual(snap["requests_total"], 2)
            self.assertEqual(snap["errors_total"], 1)
            self.assertEqual(snap["completion_tokens_total"], 80)
            self.assertAlmostEqual(snap["tpot_s"]["p50"], (2.0 - 0.4) / 80, places=5)
            prom = m.render_prometheus()
            self.assertIn('qwen4_requests_total{backend="kaggle-a",status="200"} 1', prom)
            self.assertIn('qwen4_errors_total{backend="kaggle-a",kind="http_503"} 1', prom)
            self.assertIn("qwen4_ttft_seconds_count 1", prom)
            rows = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(rows), 2)
            self.assertNotIn("prompt", rows[0])


class BackendAndSelectionTests(unittest.TestCase):
    def test_backend_specs(self):
        kaggle_be = get_backend("kaggle-t4x2")
        self.assertIsInstance(kaggle_be, KaggleT4x2Backend)
        spec = kaggle_be.build_launch_spec()
        self.assertEqual(spec["context_size"], 204800)
        self.assertEqual(spec["idle_stop_min"], 30)

        colab_be = get_backend("colab-t4")
        self.assertIsInstance(colab_be, ColabT4Backend)
        cspec = colab_be.build_launch_spec(context_size=204800)
        self.assertEqual(cspec["context_size"], 32768)  # clamped to single T4 ceiling
        self.assertEqual(cspec["spec_type"], "ngram-mod")

        local_be = get_backend("local-llama")
        self.assertIsInstance(local_be, LocalLlamaBackend)
        self.assertEqual(local_be.describe()["kind"], "local")

    def test_load_accounts_toml_and_json(self):
        with tempfile.TemporaryDirectory() as td:
            jpath = Path(td) / "accounts.json"
            jpath.write_text(json.dumps({
                "main": {"user": "u1", "home": None},
                "acc1": {"user": "u2", "home": "home1", "skip_auto": True},
            }), encoding="utf-8")
            loaded = load_accounts_config(jpath)
            self.assertEqual([a.alias for a in loaded], ["main", "acc1"])
            self.assertTrue(loaded[1].skip_auto)

            if sys.version_info >= (3, 11):
                tpath = Path(td) / "accounts.toml"
                tpath.write_text(
                    '[accounts.a1]\nuser = "alice"\ncached_profiles = ["unsloth-iq4xs"]\n',
                    encoding="utf-8",
                )
                tloaded = load_accounts_config(tpath)
                self.assertEqual(tloaded[0].username, "alice")
                self.assertEqual(tloaded[0].cached_profiles, ("unsloth-iq4xs",))

    def test_select_account_dedupes_and_prefers_cache(self):
        accounts = [
            AccountEntry("main", "same_user"),
            AccountEntry("dup", "same_user", cached_profiles=("unsloth-iq4xs",)),
            AccountEntry("skipme", "u_skip", skip_auto=True),
            AccountEntry("quota_out", "u_q"),
            AccountEntry("busy", "u_b"),
            AccountEntry("no_net", "u_net", internet=False),
            AccountEntry("cold", "u_cold"),
            AccountEntry("warm", "u_warm", cached_profiles=("unsloth-iq4xs",)),
        ]
        res = select_account(
            accounts,
            preferred_profile="unsloth-iq4xs",
            busy_users={"u_b"},
            exhausted_users={"u_q"},
        )
        self.assertIsNotNone(res.selected)
        self.assertEqual(res.selected.alias, "warm")
        self.assertIn("dup", res.skipped)
        self.assertIn("quota_out", res.skipped)
        self.assertIn("busy", res.skipped)
        self.assertIn("no_net", res.skipped)


class _StubUpstream(BaseHTTPRequestHandler):
    fail_mode = None
    seen_auth = ""

    def log_message(self, *args):
        return

    def _reply(self, code: int, body: bytes, ctype: str = "application/json"):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        type(self).seen_auth = self.headers.get("Authorization", "")
        if type(self).fail_mode == "503":
            self._reply(503, b'{"error":"overloaded"}')
            return
        self._reply(200, json.dumps({"data": [{"id": "qwen4-35b-a3b"}]}).encode())

    def do_POST(self):
        if type(self).fail_mode == "503":
            self._reply(503, b'{"error":"overloaded"}')
            return
        length = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(length).decode() or "{}")
        if body.get("stream"):
            events = [
                'data: {"choices":[{"delta":{"content":"Hi"}}]}\n\n',
                'data: {"choices":[{"delta":{"content":"!"}}],"usage":{"prompt_tokens":10,"completion_tokens":2}}\n\n',
                "data: [DONE]\n\n",
            ]
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for ev in events:
                self.wfile.write(ev.encode())
                self.wfile.flush()
            return
        self._reply(200, json.dumps({
            "choices": [{"message": {"content": "ok"}}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 3},
        }).encode())


class GatewayTests(unittest.TestCase):
    def test_circuit_breaker_transitions(self):
        up = UpstreamTarget("u1", "http://127.0.0.1:9", failure_threshold=2, recovery_timeout_s=10.0)
        self.assertEqual(up.state(0.0), "closed")
        up.record_failure(1.0)
        self.assertEqual(up.state(1.0), "closed")
        up.record_failure(2.0)
        self.assertEqual(up.state(3.0), "open")
        self.assertFalse(up.allow_request(3.0))
        self.assertEqual(up.state(13.0), "half_open")
        self.assertTrue(up.allow_request(13.0))
        up.record_success()
        self.assertEqual(up.state(14.0), "closed")

    def test_parse_upstream_spec(self):
        u = parse_upstream_spec("primary=https://a.example.com", default_key="sk-x")
        self.assertEqual(u.name, "primary")
        self.assertEqual(u.normalized_base, "https://a.example.com/v1")
        with self.assertRaises(ValueError):
            parse_upstream_spec("ftp://bad")

    def test_failover_auth_streaming_and_prometheus(self):
        bad_cls = type("BadUpstream", (_StubUpstream,), {"fail_mode": "503"})
        good_cls = type("GoodUpstream", (_StubUpstream,), {"fail_mode": None})
        s_bad = ThreadingHTTPServer(("127.0.0.1", 0), bad_cls)
        s_good = ThreadingHTTPServer(("127.0.0.1", 0), good_cls)
        threading.Thread(target=s_bad.serve_forever, daemon=True).start()
        threading.Thread(target=s_good.serve_forever, daemon=True).start()
        self.addCleanup(s_bad.server_close)
        self.addCleanup(s_good.server_close)
        self.addCleanup(s_bad.shutdown)
        self.addCleanup(s_good.shutdown)

        upstreams = [
            UpstreamTarget("bad", f"http://127.0.0.1:{s_bad.server_port}/v1", api_key="sk-up"),
            UpstreamTarget("good", f"http://127.0.0.1:{s_good.server_port}/v1", api_key="sk-up"),
        ]
        gw, _ = create_gateway_server(upstreams, api_key="sk-gw")
        threading.Thread(target=gw.serve_forever, daemon=True).start()
        self.addCleanup(gw.server_close)
        self.addCleanup(gw.shutdown)
        base = f"http://127.0.0.1:{gw.server_port}"

        # Unauthorized request blocked
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            urllib.request.urlopen(f"{base}/v1/models", timeout=10)
        self.assertEqual(ctx.exception.code, 401)

        # Prefix-collision paths outside /v1/ return 404 instead of forwarding
        bad_prefix_req = urllib.request.Request(
            f"{base}/v10/models", headers={"Authorization": "Bearer sk-gw"}
        )
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            urllib.request.urlopen(bad_prefix_req, timeout=10)
        self.assertEqual(ctx.exception.code, 404)

        # GET fails over from bad (503) to good (200) with upstream key injected
        req = urllib.request.Request(f"{base}/v1/models", headers={"Authorization": "Bearer sk-gw"})
        with urllib.request.urlopen(req, timeout=10) as resp:
            self.assertEqual(resp.headers.get("X-Qwen4-Backend"), "good")
            models = json.loads(resp.read().decode())
        self.assertEqual(models["data"][0]["id"], "qwen4-35b-a3b")
        self.assertEqual(good_cls.seen_auth, "Bearer sk-up")

        # Streaming POST records TTFT + completion tokens
        sreq = urllib.request.Request(
            f"{base}/v1/chat/completions",
            data=json.dumps({"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "hi"}], "stream": True}).encode(),
            headers={"Authorization": "Bearer sk-gw", "Content-Type": "application/json"},
        )
        with urllib.request.urlopen(sreq, timeout=10) as resp:
            sse_text = resp.read().decode()
        self.assertIn("data: [DONE]", sse_text)

        # /healthz and /metrics expose structured observability without leaking keys
        with urllib.request.urlopen(f"{base}/healthz", timeout=10) as resp:
            health = json.loads(resp.read().decode())
        self.assertEqual(health["status"], "ok")
        self.assertNotIn("sk-up", json.dumps(health))
        self.assertNotIn("sk-gw", json.dumps(health))

        with urllib.request.urlopen(f"{base}/metrics", timeout=10) as resp:
            prom = resp.read().decode()
        self.assertIn('qwen4_requests_total{backend="bad",status="503"} 2', prom)
        self.assertIn('qwen4_requests_total{backend="good",status="200"} 2', prom)
        self.assertIn("qwen4_ttft_seconds_count 1", prom)
        self.assertIn('qwen4_tokens_generated_total{backend="good"} 2', prom)

    def test_router_candidates_fall_back_when_all_open(self):
        u1 = UpstreamTarget("u1", "http://127.0.0.1:1", failure_threshold=1, recovery_timeout_s=60)
        u1.record_failure()
        router = GatewayRouter([u1])
        self.assertEqual(router.candidates(), [u1])
        self.assertEqual(router.health_payload()["status"], "degraded")


class CliAndNiahTests(unittest.TestCase):
    def test_cli_version_and_backends(self):
        import io
        from contextlib import redirect_stdout

        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli.main(["version"])
        self.assertEqual(rc, 0)
        self.assertEqual(buf.getvalue().strip(), __version__)

        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli.main(["backends", "--json"])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        names = [b["name"] for b in data["backends"]]
        self.assertEqual(names, ["kaggle-t4x2", "colab-t4", "local-llama"])

    def test_niah_prompt_and_recall(self):
        niah = _load_script("qwen4_niah", "scripts/eval_niah.py")
        prompt, sentinel = niah.build_needle_prompt(target_tokens=2000, depth=0.5, seed=7)
        self.assertIn(sentinel, prompt)
        self.assertGreater(len(prompt), 6000)
        # Check deterministic generation
        prompt2, sentinel2 = niah.build_needle_prompt(target_tokens=2000, depth=0.5, seed=7)
        self.assertEqual(sentinel, sentinel2)
        self.assertEqual(prompt, prompt2)
        self.assertTrue(niah.check_recall(f"The code is {sentinel}.", sentinel))
        self.assertFalse(niah.check_recall("I could not find the code.", sentinel))
        summary = niah.summarize_niah([
            {"target_tokens": 2000, "depth": 0.1, "passed": True, "prompt_tps": 500.0, "decode_tps": 40.0},
            {"target_tokens": 2000, "depth": 0.9, "passed": False, "prompt_tps": 450.0, "decode_tps": 35.0},
        ])
        self.assertEqual(summary["total"], 2)
        self.assertEqual(summary["passed"], 1)
        self.assertAlmostEqual(summary["pass_rate"], 0.5)

    def test_discover_upstreams_from_state_dedupes_and_preserves_keys(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            primary = root / ".qwen4-kaggle.json"
            primary.write_text(json.dumps({
                "endpoint": "https://a.example.com",
                "api_key": "sk-a",
                "model": "qwen4-35b-a3b",
                "acc": "acc1",
            }), encoding="utf-8")
            (root / ".qwen4-kaggle-acc2.json").write_text(json.dumps({
                "endpoint": "https://a.example.com/v1/",  # duplicate after normalization
                "api_key": "sk-dup",
                "acc": "acc2",
            }), encoding="utf-8")
            (root / ".qwen4-kaggle-acc3.json").write_text(json.dumps({
                "endpoint": "https://b.example.com/v1",
                "api_key": "sk-b",
                "model": "qwen4-35b-a3b-abliterated",
                "acc": "acc3",
            }), encoding="utf-8")
            (root / ".qwen4-kaggle-empty.json").write_text(json.dumps({
                "kernel": "u/k",
            }), encoding="utf-8")

            targets = cli.discover_upstreams_from_state(primary)
            self.assertEqual([t.name for t in targets], ["acc1", "acc3"])
            self.assertEqual([t.normalized_base for t in targets], ["https://a.example.com/v1", "https://b.example.com/v1"])
            self.assertEqual(targets[0].api_key, "sk-a")
            self.assertEqual(targets[1].model, "qwen4-35b-a3b-abliterated")

    def test_cli_delegates_check_bench_niah_and_help(self):
        import io
        import unittest.mock
        from contextlib import redirect_stdout

        buf = io.StringIO()
        with redirect_stdout(buf):
            with self.assertRaises(SystemExit) as ctx:
                cli.main(["--help"])
        self.assertEqual(ctx.exception.code, 0)
        help_text = buf.getvalue()
        for sub in ("check", "bench", "niah", "gateway", "backends", "serve"):
            self.assertIn(sub, help_text)

        with unittest.mock.patch.object(cli, "_delegate_script", return_value=0) as mock_del:
            self.assertEqual(cli.main(["check", "--prompt", "hi"]), 0)
            mock_del.assert_called_with("scripts/check_endpoint.py", ["--prompt", "hi"])
            self.assertEqual(cli.main(["bench", "--runs", "2"]), 0)
            mock_del.assert_called_with("scripts/measure_endpoint.py", ["--runs", "2"])
            self.assertEqual(cli.main(["niah", "--lengths", "4096"]), 0)
            mock_del.assert_called_with("scripts/eval_niah.py", ["--lengths", "4096"])

    def test_benchmark_json_schema_and_plot_outputs(self):
        plot_mod = _load_script("qwen4_plot_benchmarks", "scripts/plot_benchmarks.py")
        data_path = REPO_ROOT / "benchmarks" / "t4x2_baseline.json"
        self.assertTrue(data_path.is_file())
        data = plot_mod.load_benchmark_data(data_path)
        self.assertGreaterEqual(len(data["throughput_configs"]), 1)
        self.assertGreaterEqual(len(data["cold_start_run"]["stages"]), 1)
        self.assertGreaterEqual(len(data["roofline"]["points"]), 1)
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            plot_mod.plot_throughput_and_cold_start(data, out_dir)
            plot_mod.plot_roofline(data, out_dir)
            for stem in ("benchmarks_t4x2", "roofline_t4x2"):
                for ext in ("svg", "pdf", "png"):
                    fp = out_dir / f"{stem}.{ext}"
                    self.assertTrue(fp.is_file(), f"missing {fp}")
                    self.assertGreater(fp.stat().st_size, 0, f"empty {fp}")


if __name__ == "__main__":
    unittest.main()
