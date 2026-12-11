import unittest

from qwen4kaggle.optimization import simulate_cache_policies, synthetic_zipf_trace


class CacheSimulationTests(unittest.TestCase):
    def test_synthetic_trace_is_deterministic(self):
        a = synthetic_zipf_trace(n_requests=500, vocabulary=100, seed=7)
        b = synthetic_zipf_trace(n_requests=500, vocabulary=100, seed=7)
        self.assertEqual(a, b)

    def test_cache_rates_are_bounded(self):
        trace = synthetic_zipf_trace(n_requests=1000, vocabulary=200, seed=5)
        rows = simulate_cache_policies(trace, [10, 50])
        self.assertEqual(len(rows), 4)
        for row in rows:
            self.assertGreaterEqual(row["hit_rate"], 0.0)
            self.assertLessEqual(row["hit_rate"], 1.0)


if __name__ == "__main__":
    unittest.main()
