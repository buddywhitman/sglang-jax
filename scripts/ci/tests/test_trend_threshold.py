import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from check_trend_threshold import (
    aggregate_by_config,
    build_series,
    detect_drift,
    format_slack,
    issue_title_prefix,
    load_records,
    main,
    upsert_issue,
)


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

    def test_failed_or_missing_points_marked_invalid(self):
        with tempfile.TemporaryDirectory() as d:
            # (a) perf with completed=0 (all other perf fields present)
            _write(
                d,
                "2026-06-10",
                "single-host-perf-111",
                "perf-completed-zero",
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
                    "completed": 0,
                },
            )
            # (b) accuracy with score = JSON null
            _write(
                d,
                "2026-06-10",
                "single-host-accuracy-111",
                "acc-score-null",
                {
                    "type": "accuracy",
                    "case": "acc-score-null",
                    "dataset": "gsm8k",
                    "score": None,
                    "passed": True,
                },
            )
            # (c) accuracy with passed=false but a numeric score
            _write(
                d,
                "2026-06-10",
                "single-host-accuracy-112",
                "acc-passed-false",
                {
                    "type": "accuracy",
                    "case": "acc-passed-false",
                    "dataset": "gsm8k",
                    "score": 0.5,
                    "passed": False,
                },
            )
            recs = load_records(d)
            by_config = {r["config"]: r for r in recs}
            self.assertFalse(by_config["qwen3_32b-perf-tp4"]["valid"])
            self.assertFalse(by_config["acc-score-null"]["valid"])
            self.assertFalse(by_config["acc-passed-false"]["valid"])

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

    def test_dedup_uses_int_run_id_across_digit_widths(self):
        # Same (config, point, date); run_id "10" must win over "9".
        # A string compare would pick "9" (since "9" > "10") and yield 0.9.
        recs = [
            self._rec("2026-06-01", "9", 0.9),
            self._rec("2026-06-01", "10", 0.95),
        ]
        series = build_series(recs)
        pts = series[("m", None, "score")]
        self.assertEqual(len(pts), 1)
        self.assertEqual(pts[0]["value"], 0.95)

    def test_non_numeric_run_id_loads_but_dropped_from_series(self):
        # A workload whose run_id segment is non-numeric (e.g. naming anomaly)
        # must load fine but be dropped from the series — never crash int().
        with tempfile.TemporaryDirectory() as d:
            _write(
                d,
                "2026-06-10",
                "single-host-perf-abc",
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
            recs = load_records(d)
            self.assertEqual(len(recs), 1)
            self.assertEqual(recs[0]["run_id"], "abc")
            self.assertTrue(recs[0]["valid"])
            # build_series must not raise on the non-numeric run_id.
            series = build_series(recs)
            # The record is dropped: no series for its key.
            self.assertEqual(
                series.get(("qwen3_32b-perf-tp4", (32, 4096, 1024), "input_throughput")), None
            )


def _pts(vals):
    return [{"date": f"d{i:03d}", "run_id": str(i), "value": v} for i, v in enumerate(vals)]


class TestDetectDrift(unittest.TestCase):
    def test_higher_metric_drop_alerts(self):
        pts = _pts([1.0] * 10 + [0.90] * 5)
        d = detect_drift(
            pts, "score", recent=5, baseline=10, min_recent=3, min_baseline=5, threshold_pct=2
        )
        self.assertTrue(d["is_drift"])
        self.assertLess(d["pct_change"], 0)

    def test_improvement_not_alerted(self):
        self.assertIsNone(detect_drift(_pts([1.0] * 10 + [1.10] * 5), "score", 5, 10, 3, 5, 2))

    def test_insufficient_points_skipped(self):
        self.assertIsNone(detect_drift(_pts([1.0] * 4), "score", 5, 10, 3, 5, 2))

    def test_lower_metric_rise_alerts(self):
        d = detect_drift(_pts([100.0] * 10 + [120.0] * 5), "median_ttft_ms", 5, 10, 3, 5, 10)
        self.assertTrue(d["is_drift"])


class TestAggregate(unittest.TestCase):
    def test_groups_by_config(self):
        drifts = [
            (
                ("cfgA", (32, 4096, 1024), "output_throughput"),
                {"metric": "output_throughput", "pct_change": -12.0},
            ),
            (
                ("cfgA", (32, 4096, 1024), "median_itl_ms"),
                {"metric": "median_itl_ms", "pct_change": 15.0},
            ),
            (("cfgB", None, "score"), {"metric": "score", "pct_change": -5.0}),
        ]
        agg = aggregate_by_config(drifts)
        self.assertEqual(set(agg), {"cfgA", "cfgB"})
        self.assertEqual(len(agg["cfgA"]), 2)


class TestIssue(unittest.TestCase):
    def test_title_prefix(self):
        self.assertEqual(issue_title_prefix("qwen3-32b-fa"), "[Trend Alert] qwen3-32b-fa:")

    def test_dedup_hits_comment(self):
        prefix = issue_title_prefix("qwen3-32b-fa")
        calls = []

        def fake(cmd):
            calls.append(cmd)
            if "list" in cmd:
                return '[{"number":7,"title":"%s 1 metric(s) drifting"}]' % prefix
            return ""

        upsert_issue(
            "o/r",
            "qwen3-32b-fa",
            [
                {
                    "metric": "score",
                    "pct_change": -5.0,
                    "point": None,
                    "baseline_avg": 0.95,
                    "recent_avg": 0.90,
                    "threshold_pct": 2,
                    "n_recent": 5,
                    "n_baseline": 10,
                    "direction": "higher",
                    "recent_dates": ["d"],
                }
            ],
            run=fake,
        )
        self.assertTrue(any("comment" in c for c in calls))

    def test_create_path_parses_url_and_number(self):
        # No existing issue -> list returns "[]" -> create path runs and the
        # returned url's trailing segment is parsed as the issue number.
        def fake(cmd):
            if "list" in cmd:
                return "[]"
            if "create" in cmd:
                return "https://github.com/o/r/issues/42\n"
            return ""

        number, url = upsert_issue(
            "o/r",
            "qwen3-32b-fa",
            [
                {
                    "metric": "score",
                    "pct_change": -5.0,
                    "point": None,
                    "baseline_avg": 0.95,
                    "recent_avg": 0.90,
                    "threshold_pct": 2,
                    "n_recent": 5,
                    "n_baseline": 10,
                    "direction": "higher",
                    "recent_dates": ["d"],
                }
            ],
            run=fake,
        )
        self.assertEqual(url, "https://github.com/o/r/issues/42")
        self.assertEqual(number, "42")


class TestFormatSlack(unittest.TestCase):
    def test_empty_returns_empty(self):
        self.assertEqual(format_slack({}, {}), "")

    def test_non_empty_has_header_config_pct_url(self):
        agg = {
            "qwen3-32b-fa": [
                {"metric": "score", "pct_change": -5.0, "direction": "higher", "point": None}
            ]
        }
        links = {"qwen3-32b-fa": "https://github.com/o/r/issues/7"}
        text = format_slack(agg, links)
        self.assertIn(":chart_with_downwards_trend:", text)
        self.assertIn("qwen3-32b-fa", text)
        self.assertIn("-5.0%", text)
        self.assertIn("https://github.com/o/r/issues/7", text)


class TestMain(unittest.TestCase):
    def test_drift_detected_returns_1_and_writes_slack(self):
        with tempfile.TemporaryDirectory() as d:
            scores = [0.95] * 10 + [0.90] * 5
            for i, s in enumerate(scores):
                date = f"2026-06-{i + 1:02d}"
                _write(
                    d,
                    date,
                    f"single-host-accuracy-{i + 1}",
                    "qwen3-32b-fa",
                    {
                        "type": "accuracy",
                        "case": "qwen3-32b-fa",
                        "dataset": "gsm8k",
                        "score": s,
                        "passed": True,
                        "metrics": {"score": s},
                    },
                )
            slack_file = os.path.join(d, "slack.txt")
            rc = main(["--data-dir", d, "--dry-run", "--slack-output", slack_file])
            self.assertEqual(rc, 1)
            with open(slack_file) as f:
                content = f.read()
            self.assertTrue(content)
            self.assertIn("qwen3-32b-fa", content)


if __name__ == "__main__":
    unittest.main()
