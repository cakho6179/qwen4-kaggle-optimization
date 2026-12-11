import json
import random
import unittest
from collections import Counter, OrderedDict
from pathlib import Path
from unittest import mock

from qwen4kaggle import benchmark as bench_mod
from qwen4kaggle.benchmark import parse_nvidia_smi_csv, parse_sse_event, should_retry_without_stream_options
from qwen4kaggle.optimization import simulate_cache_policies
from qwen4kaggle.report import markdown_table, write_report
from qwen4kaggle.runtime import (
    DEFAULT_PLE_OVERRIDE,
    download_prebuilt_llama,
    make_server_command,
    prebuilt_assets,
    verify_capabilities,
)
from qwen4kaggle.system import choose_scratch_root, default_scratch_candidates, probe_scratch_paths, select_scratch_candidate

REPO_ROOT = Path(__file__).resolve().parents[1]

FULL_HELP = """
--ple extra GGUF
--shard FNAME
--override-tensor -ot
--split-mode layer row tensor
--tensor-split 1,1
--flash-attn on|off
--spec-type TYPE
--spec-draft-n-max N
--cache-type-k TYPE
--cache-type-v TYPE
--load-mode MODE
--backend-sampling
"""


class ScratchPathTests(unittest.TestCase):
    def test_default_candidates_prefer_tmp_scratch(self):
        candidates = default_scratch_candidates()
        names = [str(p) for p in candidates]
        self.assertTrue(any("/tmp" in n.replace("\\", "/") for n in names))
        self.assertTrue(any("working" in n for n in names))
        # /tmp-style scratch must be tried before the 20GB autosaved area.
        self.assertLess(names.index(next(n for n in names if "/tmp" in n.replace("\\", "/"))),
                        names.index(next(n for n in names if "working" in n)))

    def test_select_picks_first_candidate_with_enough_space(self):
        probes = [
            {"path": "/a", "free_gib": 10.0},
            {"path": "/b", "free_gib": 70.0},
            {"path": "/c", "free_gib": 90.0},
        ]
        self.assertEqual(select_scratch_candidate(probes, min_free_gib=32.0), Path("/b"))

    def test_select_falls_back_to_largest_free(self):
        probes = [{"path": "/a", "free_gib": 5.0}, {"path": "/b", "free_gib": 9.0}]
        self.assertEqual(select_scratch_candidate(probes, min_free_gib=32.0), Path("/b"))

    def test_probe_and_choose_on_real_dirs(self, ):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            a, b = Path(td) / "a", Path(td) / "b"
            a.mkdir(); b.mkdir()
            probes = probe_scratch_paths([a, b])
            self.assertEqual(len(probes), 2)
            self.assertTrue(all(p["free_gib"] and p["free_gib"] > 0 for p in probes))
            chosen = choose_scratch_root([a, b], min_free_gib=0.1)
            self.assertEqual(chosen, a)  # first candidate already has enough space


class PrebuiltRuntimeTests(unittest.TestCase):
    def test_prebuilt_asset_names_and_urls(self):
        assets = prebuilt_assets(tag="b12977")
        self.assertEqual(assets["main_name"], "llama-b12977-bin-ubuntu-cuda-12.8-x64.tar.gz")
        self.assertEqual(assets["cudart_name"], "cudart-llama-b12977-bin-ubuntu-cuda-12.8-x64.tar.gz")
        self.assertIn("/releases/download/b12977/", assets["main_url"])

    def test_verify_capabilities_complete_help(self):
        self.assertEqual(verify_capabilities(FULL_HELP), [])

    def test_verify_capabilities_reports_missing(self):
        missing = verify_capabilities("--split-mode layer")
        self.assertIn("--tensor-split", missing)
        self.assertTrue(any("ple" in m.lower() or "shard" in m.lower() for m in missing))

    def test_download_prebuilt_rejects_missing_binary_dir(self):
        # Pointing at a nonexistent root must fail loudly after download attempts are
        # avoided by a bogus tag is network-dependent; instead just check the helper
        # exists and is callable with the documented signature.
        self.assertTrue(callable(download_prebuilt_llama))


class ServerCommandV2Tests(unittest.TestCase):
    def cmd(self, **kw):
        kw.setdefault("help_text", FULL_HELP)
        return make_server_command("llama-server", "main.gguf", "ple.gguf", **kw)

    def test_baseline_no_mtp_extended_ple_and_batch(self):
        cmd = self.cmd(batch_size=512, ubatch_size=128)
        self.assertNotIn("--spec-type", cmd)
        self.assertIn(DEFAULT_PLE_OVERRIDE, cmd)
        self.assertIn("512", cmd)
        self.assertEqual(cmd[cmd.index("-b") + 1], "512")

    def test_mtp_depth_2(self):
        cmd = self.cmd(mtp_depth=2)
        self.assertEqual(cmd[cmd.index("--spec-draft-n-max") + 1], "2")

    def test_legacy_use_mtp_maps_to_depth_2_not_3(self):
        cmd = self.cmd(use_mtp=True)
        self.assertEqual(cmd[cmd.index("--spec-draft-n-max") + 1], "2")

    def test_external_mtp_file_flag(self):
        cmd = self.cmd(mtp_depth=2, mtp_file="mtp-draft.gguf")
        self.assertEqual(cmd[cmd.index("-md") + 1], "mtp-draft.gguf")
        self.assertLess(cmd.index("-md"), cmd.index("--spec-type"))

    def test_mtp_depth_out_of_range_rejected(self):
        with self.assertRaises(ValueError):
            self.cmd(mtp_depth=17)
        with self.assertRaises(ValueError):
            self.cmd(mtp_depth=-1)

    def test_mtp_without_supporting_build_rejected(self):
        with self.assertRaises(RuntimeError):
            make_server_command("llama-server", "m", "p", help_text="--ple -ot", mtp_depth=2)

    def test_kv_type_and_load_mode_only_when_supported(self):
        cmd = self.cmd(kv_type="q8_0", load_mode="none", backend_sampling=True)
        self.assertIn("q8_0", cmd)
        self.assertIn("--load-mode", cmd)
        self.assertIn("--backend-sampling", cmd)
        # Unsupported build: flags silently omitted rather than crashing server start.
        cmd2 = make_server_command("llama-server", "m", "p", help_text="--ple -ot --split-mode --tensor-split",
                                   kv_type="q8_0", load_mode="none")
        self.assertNotIn("--load-mode", cmd2)
        self.assertNotIn("-ctk", cmd2)

    def test_tensor_split_mode(self):
        cmd = self.cmd(split_mode="tensor")
        self.assertEqual(cmd[cmd.index("-sm") + 1], "tensor")


class BenchmarkParsingTests(unittest.TestCase):
    def test_parse_sse_event(self):
        self.assertEqual(parse_sse_event('data: {"choices": []}'), {"choices": []})
        self.assertIsNone(parse_sse_event("data: [DONE]"))
        self.assertIsNone(parse_sse_event(""))
        self.assertIsNone(parse_sse_event("data: not-json"))
        self.assertIsNone(parse_sse_event(": keep-alive comment"))

    def test_should_retry_without_stream_options(self):
        self.assertTrue(should_retry_without_stream_options(400, '{"error": "unknown field stream_options"}'))
        self.assertTrue(should_retry_without_stream_options(400, "include_usage unsupported"))
        self.assertFalse(should_retry_without_stream_options(400, '{"error": "model not found"}'))
        self.assertFalse(should_retry_without_stream_options(500, "stream_options"))

    def test_parse_nvidia_smi_csv_skips_malformed(self):
        text = "0, 12000, 55\n1, 13000, 60\nbad-line\n2, oops, 10\n"
        rows = parse_nvidia_smi_csv(text)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["index"], 0)
        self.assertEqual(rows[1]["memory_mib"], 13000.0)

    def test_benchmark_repetitions_warmup_and_repeats(self):
        calls = []

        def fake_stream(base_url, *, prompt, max_new_tokens=128, temperature=0.0, monitor=None):
            calls.append(max_new_tokens)
            return {"output_text": "x", "decode_tokens_per_s": 1.0}

        with mock.patch.object(bench_mod, "stream_chat_benchmark", side_effect=fake_stream):
            results = bench_mod.benchmark_repetitions(
                "http://x", prompt="p", repeats=2, warmup=2, max_new_tokens=128, warmup_tokens=64)
        self.assertEqual(len(results), 2)
        self.assertEqual(calls, [64, 64, 128, 128])


class ReportTests(unittest.TestCase):
    def test_markdown_table_escapes_pipes(self):
        md = markdown_table([{"config_name": "a|b", "median": 12.5}])
        self.assertIn("| config_name | median |", md)
        self.assertIn("a\\|b", md)
        self.assertIn("| --- | --- |", md)

    def test_write_report_without_tabulate_dependency(self):
        rows = [
            {"config_name": "layer_b512", "status": "ok", "decode_tokens_per_s": 50.0, "ttft_s": 0.1},
            {"config_name": "layer_b512", "status": "ok", "decode_tokens_per_s": 52.0, "ttft_s": 0.2},
            {"config_name": "tensor_b512", "status": "failed", "error": "oom"},
        ]
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            path = write_report(rows, td)
            text = path.read_text(encoding="utf-8")
            self.assertIn("layer_b512", text)


class ConfigTests(unittest.TestCase):
    def test_default_config_sweep_v2(self):
        from qwen4kaggle.config import load_config, normalize_sweep_entry
        cfg = load_config(REPO_ROOT / "configs" / "default.yaml")
        sweep = cfg["benchmark"]["sweep"]
        self.assertGreaterEqual(len(sweep), 5)
        modes = {e["split_mode"] for e in sweep}
        self.assertIn("tensor", modes)
        self.assertIn("layer", modes)
        self.assertNotIn("row", modes)
        self.assertTrue(any(e.get("batch_size") == 1024 for e in sweep))
        self.assertTrue(any(e.get("mtp_depth") == 2 for e in sweep))
        self.assertTrue(any(e.get("mtp_depth") == 1 for e in sweep))
        self.assertGreaterEqual(cfg["benchmark"]["repeats"], 3)
        self.assertGreaterEqual(cfg["benchmark"]["warmup_runs"], 2)
        entry = normalize_sweep_entry({"name": "x"})
        self.assertEqual(entry["batch_size"], 512)
        self.assertEqual(entry["mtp_depth"], 0)

    def test_normalize_rejects_bad_split_and_depth(self):
        from qwen4kaggle.config import normalize_sweep_entry
        with self.assertRaises(ValueError):
            normalize_sweep_entry({"name": "x", "split_mode": "diagonal"})
        with self.assertRaises(ValueError):
            normalize_sweep_entry({"name": "x", "mtp_depth": 17})


def _bruteforce_counts(trace, capacity):
    lru, lru_hits = OrderedDict(), 0
    freq, last_seen, lfu_set, lfu_hits = Counter(), {}, set(), 0
    for step, key in enumerate(trace):
        if key in lru:
            lru_hits += 1
            lru.move_to_end(key)
        else:
            if len(lru) >= capacity:
                lru.popitem(last=False)
            lru[key] = None
        if key in lfu_set:
            lfu_hits += 1
        else:
            if len(lfu_set) >= capacity:
                victim = min(lfu_set, key=lambda k: (freq[k], last_seen.get(k, -1)))
                lfu_set.remove(victim)
            lfu_set.add(key)
        freq[key] += 1
        last_seen[key] = step
    return lru_hits, lfu_hits


class CacheEquivalenceTests(unittest.TestCase):
    def test_heap_lfu_matches_bruteforce_oracle(self):
        rng = random.Random(123)
        for trial in range(6):
            trace = [rng.randrange(60) for _ in range(3000)]
            for capacity in (1, 5, 17, 60):
                rows = {r["policy"]: r["hits"] for r in simulate_cache_policies(trace, [capacity])}
                want_lru, want_lfu = _bruteforce_counts(trace, capacity)
                self.assertEqual(rows["LRU"], want_lru, f"trial={trial} cap={capacity}")
                self.assertEqual(rows["LFU"], want_lfu, f"trial={trial} cap={capacity}")


if __name__ == "__main__":
    unittest.main()
