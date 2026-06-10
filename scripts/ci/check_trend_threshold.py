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


def _positive_finite(x):
    # A usable metric/score: a real positive number. Rejects None / NaN / Inf,
    # bool (a JSON `true` would otherwise count as 1.0), and <= 0. A 0 score is a
    # failed eval (not real accuracy); 0 or negative throughput/latency is a
    # broken perf point. None of these enter the trend — but a low *positive*
    # score below the gate is genuine drift and IS kept.
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and x > 0


def _run_id_from_workload(workload):
    return workload.rsplit("-", 1)[-1] if "-" in workload else workload


def _load_one(obj, date, workload):
    kind = obj.get("type")
    if kind == "perf":
        rol = obj.get("random_output_len")
        names = _perf_metric_names(rol) if isinstance(rol, int) else []
        metrics = {n: obj[n] for n in names if _positive_finite(obj.get(n))}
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
        # Keep a low *positive* score (below the gate) — that is genuine drift.
        # Drop null / non-finite / <= 0 (a 0 score is a failed eval, not real
        # accuracy). `passed` is a float 1.0/0.0 here, so it is not used.
        metrics = {"score": score} if _positive_finite(score) else {}
        valid = _positive_finite(score)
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
        if not str(r["run_id"]).isdigit():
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


def detect_drift(points, metric, recent, baseline, min_recent, min_baseline, threshold_pct):
    if len(points) < recent + min_baseline:
        return None
    recent_pts = points[-recent:]
    baseline_pts = points[-(recent + baseline) : -recent]
    if len(recent_pts) < min_recent or len(baseline_pts) < min_baseline:
        return None
    r_avg = sum(p["value"] for p in recent_pts) / len(recent_pts)
    b_avg = sum(p["value"] for p in baseline_pts) / len(baseline_pts)
    if abs(b_avg) < 1e-9:
        return None
    pct = (r_avg - b_avg) / abs(b_avg) * 100
    direction = DIRECTION[metric]
    is_drift = pct < -threshold_pct if direction == "higher" else pct > threshold_pct
    if not is_drift:
        return None
    return {
        "metric": metric,
        "direction": direction,
        "baseline_avg": round(b_avg, 4),
        "recent_avg": round(r_avg, 4),
        "pct_change": round(pct, 2),
        "threshold_pct": threshold_pct,
        "n_recent": len(recent_pts),
        "n_baseline": len(baseline_pts),
        "recent_dates": [p["date"] for p in recent_pts],
        "is_drift": True,
    }


def aggregate_by_config(drifts):
    agg = {}
    for (config, point, _metric), detail in drifts:
        agg.setdefault(config, []).append({**detail, "point": point})
    return agg


def issue_title_prefix(config):
    return f"[Trend Alert] {config}:"


def build_issue_title(config, n):
    return f"[Trend Alert] {config}: {n} metric(s) drifting"


def _point_str(point):
    if not point:
        return "-"
    c, i, o = point
    return f"c{c}-i{i}-o{o}"


def build_issue_body(config, items):
    lines = [
        f"## Trend Alert: `{config}`",
        "",
        "| metric | point | recent_avg | baseline_avg | pct_change% | direction | points |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for it in items:
        lines.append(
            "| {metric} | {point} | {recent} | {baseline} | {pct:+.2f} | {direction} | "
            "{nr}+{nb} |".format(
                metric=it["metric"],
                point=_point_str(it.get("point")),
                recent=it["recent_avg"],
                baseline=it["baseline_avg"],
                pct=it["pct_change"],
                direction=it["direction"],
                nr=it["n_recent"],
                nb=it["n_baseline"],
            )
        )
    lines += ["", "*Auto-generated by CI trend threshold check.*"]
    return "\n".join(lines)


def _gh(cmd):
    """Run a real `gh` command, passing the environment through, return stdout."""
    result = subprocess.run(cmd, capture_output=True, text=True, env=os.environ.copy(), timeout=60)
    if result.returncode != 0:
        raise RuntimeError(f"gh failed: {' '.join(cmd)}\n{result.stderr.strip()}")
    return result.stdout


def upsert_issue(repo, config, items, run=_gh):
    """Create or comment on the per-config trend-alert issue. Returns (number, url)."""
    prefix = issue_title_prefix(config)
    body = build_issue_body(config, items)
    out = run(
        [
            "gh",
            "issue",
            "list",
            "--repo",
            repo,
            "--state",
            "open",
            "--label",
            "trend-alert",
            "--search",
            prefix,
            "--json",
            "number,title",
        ]
    )
    existing = None
    try:
        for entry in json.loads(out or "[]"):
            if entry.get("title", "").startswith(prefix):
                existing = entry
                break
    except json.JSONDecodeError:
        existing = None
    if existing:
        number = existing["number"]
        run(["gh", "issue", "comment", str(number), "--repo", repo, "--body", body])
        return number, f"https://github.com/{repo}/issues/{number}"
    out = run(
        [
            "gh",
            "issue",
            "create",
            "--repo",
            repo,
            "--title",
            build_issue_title(config, len(items)),
            "--body",
            body,
            "--label",
            "trend-alert",
        ]
    )
    url = out.strip().splitlines()[-1].strip() if out.strip() else ""
    number = url.rstrip("/").rsplit("/", 1)[-1] if url else ""
    return number, url


def _escape_mrkdwn(text):
    """Escape Slack mrkdwn special characters."""
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def format_slack(agg, issue_links):
    if not agg:
        return ""
    n = len(agg)
    lines = [
        f":chart_with_downwards_trend: *Nightly Trend Alert* — {n} config(s) drifting",
    ]
    for config in sorted(agg):
        url = issue_links.get(config)
        label = _escape_mrkdwn(config)
        header = f"*{label}* <{url}|issue>" if url else f"*{label}*"
        lines.append("")
        lines.append(header)
        for it in agg[config]:
            lines.append(
                "• {metric} {pct:+.1f}% ({direction})".format(
                    metric=_escape_mrkdwn(str(it["metric"])),
                    pct=it["pct_change"],
                    direction=it["direction"],
                )
            )
    text = "\n".join(lines)
    if len(text) > 2900:
        text = text[:2900].rsplit("\n", 1)[0] + "\n… (truncated)"
    return text


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--recent-points", type=int, default=5)
    parser.add_argument("--baseline-points", type=int, default=10)
    parser.add_argument("--min-recent", type=int, default=3)
    parser.add_argument("--min-baseline", type=int, default=5)
    parser.add_argument("--accuracy-threshold-pct", type=float, default=2.0)
    parser.add_argument("--perf-threshold-pct", type=float, default=10.0)
    parser.add_argument("--repo", default="sgl-project/sglang-jax")
    parser.add_argument("--slack-output", default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    records = load_records(args.data_dir)
    series = build_series(records)

    drifts = []
    for key, points in series.items():
        config, point, metric = key
        threshold = args.accuracy_threshold_pct if metric == "score" else args.perf_threshold_pct
        detail = detect_drift(
            points,
            metric,
            recent=args.recent_points,
            baseline=args.baseline_points,
            min_recent=args.min_recent,
            min_baseline=args.min_baseline,
            threshold_pct=threshold,
        )
        if detail is not None:
            drifts.append((key, detail))

    agg = aggregate_by_config(drifts)

    issue_links = {}
    if agg and not args.dry_run:
        for config, items in agg.items():
            try:
                _number, url = upsert_issue(args.repo, config, items)
                if url:
                    issue_links[config] = url
            except (RuntimeError, subprocess.SubprocessError, OSError) as e:
                print(f"Warning: failed to upsert issue for {config}: {e}", file=sys.stderr)

    slack_text = format_slack(agg, issue_links)
    if args.slack_output is not None:
        with open(args.slack_output, "w") as f:
            f.write(slack_text)

    summary_file = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary_file:
        with open(summary_file, "a") as f:
            if agg:
                f.write(f"\n### Trend Alert: {len(agg)} config(s) drifting\n\n")
                for config in sorted(agg):
                    f.write(build_issue_body(config, agg[config]))
                    f.write("\n\n")
            else:
                f.write("\n### Trend check: no drift detected\n")

    return 1 if agg else 0


if __name__ == "__main__":
    sys.exit(main())
