import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from check_trend_threshold import build_series, load_records


def _write(d, date, workload, case, obj):
    p = os.path.join(d, date, workload)
    os.makedirs(p, exist_ok=True)
    with open(os.path.join(p, f"{case}.json"), "w") as f:
        json.dump(obj, f)


class TestLoadRecords(unittest.TestCase):
    def test_perf_decode_and_accuracy(self):
        with tempfile.TemporaryDirectory() as d:
            _write(
                d,
                "2026-06-10",
                "single-host-perf-111",
                "qwen3-32b-c32-i4096-o1024",
                {
                    "type": "perf",
                    "profile": "qwen3_32b-perf-tp4",
                    "target": "v6e-4",
                    "max_concurrency": 32,
                    "random_input_len": 4096,
                    "random_output_len": 1024,
                    "input_throughput": 3958.6,
                    "output_throughput": 989.6,
                    "median_ttft_ms": 4366.8,
                    "median_itl_ms": 24.29,
                    "completed": 256,
                },
            )
            _write(
                d,
                "2026-06-10",
                "single-host-accuracy-111",
                "qwen3-32b-fa",
                {
                    "type": "accuracy",
                    "case": "qwen3-32b-fa",
                    "dataset": "gsm8k",
                    "score": 0.96,
                    "passed": True,
                    "metrics": {"score": 0.96},
                },
            )
            recs = load_records(d)
            perf = [r for r in recs if r["kind"] == "perf"][0]
            acc = [r for r in recs if r["kind"] == "accuracy"][0]
            self.assertEqual(perf["config"], "qwen3_32b-perf-tp4")
            self.assertEqual(perf["point"], (32, 4096, 1024))
            self.assertEqual(
                set(perf["metrics"]),
                {"input_throughput", "output_throughput", "median_ttft_ms", "median_itl_ms"},
            )
            self.assertEqual(perf["run_id"], "111")
            self.assertEqual(acc["config"], "qwen3-32b-fa")
            self.assertEqual(acc["metrics"]["score"], 0.96)

    def test_prefill_excludes_decode_metrics(self):
        with tempfile.TemporaryDirectory() as d:
            _write(
                d,
                "2026-06-10",
                "single-host-perf-111",
                "p",
                {
                    "type": "perf",
                    "profile": "qwen3_32b-perf-tp4",
                    "target": "v6e-4",
                    "max_concurrency": 8,
                    "random_input_len": 4096,
                    "random_output_len": 1,
                    "input_throughput": 18365.0,
                    "output_throughput": 4.48,
                    "median_ttft_ms": 1781.4,
                    "median_itl_ms": 0.0,
                    "completed": 64,
                },
            )
            perf = load_records(d)[0]
            self.assertEqual(set(perf["metrics"]), {"input_throughput", "median_ttft_ms"})


class TestBuildSeries(unittest.TestCase):
    def _rec(self, date, run, val, valid=True):
        return {
            "kind": "accuracy",
            "config": "m",
            "date": date,
            "run_id": run,
            "point": None,
            "metrics": {"score": val} if valid else {},
            "valid": valid,
        }

    def test_invalid_dropped_and_dedup_latest_run(self):
        recs = [
            self._rec("2026-06-01", "1", 0.9),
            self._rec("2026-06-01", "2", 0.95),
            self._rec("2026-06-02", "3", 0.0, valid=False),
        ]
        series = build_series(recs)
        pts = series[("m", None, "score")]
        self.assertEqual([p["value"] for p in pts], [0.95])


if __name__ == "__main__":
    unittest.main()
