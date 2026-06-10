#!/usr/bin/env python3
"""Trend threshold alerting from dashboard (GCS observability) nightly results.

Reads JSON results already downloaded to a local dir, computes recent-window vs
baseline-window averages over *valid* points, and alerts (GitHub issue + Slack)
on adverse drift. Window is by point count, not calendar days. Missing/failed
points are dropped, never treated as 0.
"""
import argparse
import json
import math
import os
import subprocess
import sys

DIRECTION = {
    "input_throughput": "higher",
    "output_throughput": "higher",
    "median_ttft_ms": "lower",
    "median_itl_ms": "lower",
    "score": "higher",
}


def _perf_metric_names(random_output_len):
    base = ["input_throughput", "median_ttft_ms"]
    if random_output_len > 1:
        base += ["output_throughput", "median_itl_ms"]
    return base


def _finite(x):
    return isinstance(x, (int, float)) and math.isfinite(x)


def _run_id_from_workload(workload):
    return workload.rsplit("-", 1)[-1] if "-" in workload else workload


def _load_one(obj, date, workload):
    kind = obj.get("type")
    if kind == "perf":
        rol = obj.get("random_output_len")
        names = _perf_metric_names(rol) if isinstance(rol, int) else []
        metrics = {n: obj[n] for n in names if _finite(obj.get(n))}
        valid = obj.get("completed") not in (None, 0) and bool(metrics)
        return {
            "kind": "perf",
            "config": obj.get("profile"),
            "date": date,
            "run_id": _run_id_from_workload(workload),
            "point": (obj.get("max_concurrency"), obj.get("random_input_len"), rol),
            "metrics": metrics,
            "valid": valid,
        }
    if kind == "accuracy":
        score = obj.get("score")
        metrics = {"score": score} if _finite(score) else {}
        valid = _finite(score) and obj.get("passed") is not False
        return {
            "kind": "accuracy",
            "config": obj.get("case"),
            "date": date,
            "run_id": _run_id_from_workload(workload),
            "point": None,
            "metrics": metrics,
            "valid": valid,
        }
    return None


def load_records(data_dir):
    records = []
    for date in sorted(os.listdir(data_dir)):
        date_path = os.path.join(data_dir, date)
        if not os.path.isdir(date_path):
            continue
        for workload in sorted(os.listdir(date_path)):
            wpath = os.path.join(date_path, workload)
            if not os.path.isdir(wpath):
                continue
            for fn in sorted(os.listdir(wpath)):
                if not fn.endswith(".json"):
                    continue
                try:
                    with open(os.path.join(wpath, fn)) as f:
                        obj = json.load(f)
                except (json.JSONDecodeError, OSError):
                    continue
                rec = _load_one(obj, date, workload)
                if rec and rec["config"]:
                    records.append(rec)
    return records


def build_series(records):
    """dict[key]->list[{date,run_id,value}] sorted by (date,run_id).
    key=(config,point,metric_name). Drops invalid; same (key,date) keeps largest run_id."""
    by_key_date = {}
    for r in records:
        if not r["valid"]:
            continue
        for name, value in r["metrics"].items():
            if not _finite(value):
                continue
            key = (r["config"], r["point"], name)
            kd = (key, r["date"])
            prev = by_key_date.get(kd)
            if prev is None or int(r["run_id"]) > int(prev[0]):
                by_key_date[kd] = (r["run_id"], value)
    series = {}
    for (key, date), (run_id, value) in by_key_date.items():
        series.setdefault(key, []).append({"date": date, "run_id": run_id, "value": value})
    for key in series:
        series[key].sort(key=lambda p: (p["date"], int(p["run_id"])))
    return series


if __name__ == "__main__":
    sys.exit(main())
