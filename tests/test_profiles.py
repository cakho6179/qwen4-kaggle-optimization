import importlib.util
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_launch():
    spec = importlib.util.spec_from_file_location("qwen4_launch", REPO_ROOT / "launch.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class ModelProfileTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.launch = _load_launch()

    def test_profiles_cover_official_and_uncensored_variants(self):
        profiles = self.launch.MODEL_PROFILES
        for key in ("unsloth-iq4xs", "unsloth-iq3s", "dymoo-iq3s",
                    "sc117-abliterated-iq4xs", "sc117-abliterated-iq2xs",
                    "atomicchat-uncensored-iq3s", "atomicchat-uncensored-iq2xs"):
            self.assertIn(key, profiles)
            p = profiles[key]
            for field in ("repo", "main", "ple_repo", "ple", "model_name"):
                self.assertTrue(p.get(field), f"{key} missing {field}")

    def test_resolve_aliases_and_default(self):
        self.assertEqual(self.launch.resolve_profile("unsloth")["repo"], "unsloth/Qwen4-35B-A3B-GGUF")
        self.assertEqual(self.launch.resolve_profile("dymoo")["main"], "Qwen4-35B-A3B-SG-IQ3_S.gguf")
        self.assertTrue(self.launch.resolve_profile()["main"].endswith("00001-of-00002.gguf"))
        abi = self.launch.resolve_profile("sc117-abliterated-iq4xs")
        self.assertIn("abliterated", abi["model_name"])
        self.assertEqual(abi["ple_repo"], abi["repo"])

    def test_resolve_custom_override(self):
        resolved = self.launch.resolve_profile(
            "custom", custom_repo="someone/Qwen4-GGUF", custom_main="model.gguf",
            custom_ple="engram.gguf_file", model_name="my-model")
        self.assertEqual(resolved["repo"], "someone/Qwen4-GGUF")
        self.assertEqual(resolved["ple_repo"], "someone/Qwen4-GGUF")
        self.assertEqual(resolved["model_name"], "my-model")

    def test_kernel_knows_every_profile_repo_and_speed_knobs(self):
        kernel_path = REPO_ROOT / "kernel" / "serve_qwen4.py"
        kernel_text = kernel_path.read_text(encoding="utf-8")
        spec = importlib.util.spec_from_file_location("qwen4_serve_kernel_profiles", kernel_path)
        kernel_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(kernel_mod)

        # Strict drift check: every profile key and all 5 fields must match identically.
        self.assertEqual(set(kernel_mod.MODEL_PROFILES.keys()), set(self.launch.MODEL_PROFILES.keys()))
        for key, prof in self.launch.MODEL_PROFILES.items():
            expected = (prof["repo"], prof["main"], prof["ple_repo"], prof["ple"], prof["model_name"])
            self.assertEqual(kernel_mod.MODEL_PROFILES[key], expected, f"profile drift for {key!r}")

        # Verify default serve config in qwen4kaggle.config mirrors launch.py's default profile.
        from qwen4kaggle.config import load_config
        default_prof = self.launch.resolve_profile("unsloth-iq4xs")
        serve_cfg = load_config()["serve"]
        self.assertEqual(serve_cfg["weights_repo"], default_prof["repo"])
        self.assertEqual(serve_cfg["weights_main"], default_prof["main"])
        self.assertEqual(serve_cfg["weights_ple_repo"], default_prof["ple_repo"])
        self.assertEqual(serve_cfg["weights_ple"], default_prof["ple"])
        self.assertEqual(serve_cfg["context_size"], kernel_mod.DEFAULT_CFG["context_size"])

        # Speed knobs: split-mode selectable, extra args escape hatch, JIT cache persisted.
        self.assertIn("split_mode", kernel_text)
        self.assertIn("extra_args", kernel_text)
        self.assertIn("CUDA_CACHE_PATH", kernel_text)
        self.assertIn("draft-dflash", kernel_text)
        self.assertIn('"--fit", "off"', kernel_text)


if __name__ == "__main__":
    unittest.main()
