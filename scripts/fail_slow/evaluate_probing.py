#!/usr/bin/env python3
"""Evaluate the MetaX Probing Eval-B pilot without consulting fault labels online.

The detector uses only ``python.torch_step_timing``.  A matched zero-dose run
freezes the per-case threshold; injection ground truth is opened only after a
window has been predicted.  The remaining SQL evidence is then interpreted by
one label-blind rule chain for object and root-layer scoring; case labels are
used only after prediction to check correctness.

This is a one-repeat pilot evaluator, not the final paper statistic.  In
particular, the same healthy run currently calibrates the threshold and checks
for alarms; independent healthy repeats are required for an unbiased FPR.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import random
import statistics
from typing import Any, Iterable


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
CASES = (
    "P1-SW-A", "P1-SW-B", "P1-SW-C", "P1-EXT-A", "P1-EXT-B",
    "P2-SW-B", "P2-SW-C", "P3-SW-A", "P3-SW-B", "P3-SW-C",
)
CASE_TEXT = {
    "P1-SW-A": "GPU allocator 碎片化/分配抖动",
    "P1-SW-B": "动态 shape 首次编译或 autotune 尖刺",
    "P1-SW-C": "目标 rank 增加逻辑等价的冗余 GPU kernel",
    "P1-EXT-A": "目标 GPU 上的外部矩阵乘计算争用",
    "P1-EXT-B": "目标 GPU 上的外部 HBM streaming-copy 争用",
    "P2-SW-B": "一个 DDP bucket 被拆成 32 次串行 AllReduce",
    "P2-SW-C": "目标 rank 在 AllReduce 前发生 20 ms 软件延迟",
    "P3-SW-A": "目标 rank Python 对象增长并频繁强制 GC",
    "P3-SW-B": "目标 rank dataloader worker 缓存泄漏",
    "P3-SW-C": "目标 rank 同步 JSON 序列化、flush 与 fsync",
}
EXPECTED = {
    "P1-SW-C": {"object": "rank 1", "root": "software"},
    "P1-EXT-A": {"object": "device 1", "root": "load"},
    "P1-EXT-B": {"object": "device 1", "root": "load"},
    "P2-SW-B": {"object": "communicator", "root": "communication", "action": True},
    "P2-SW-C": {"object": "rank 1", "root": "software"},
    "P3-SW-A": {"object": "rank 1", "root": "software"},
    "P3-SW-C": {"object": "rank 1", "root": "software"},
}


def percentile(values: Iterable[float], q: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return math.nan
    position = (len(ordered) - 1) * q
    lower, upper = math.floor(position), math.ceil(position)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] * (upper - position) + ordered[upper] * (position - lower)


def bootstrap_adjusted_ci(
    fault_pre: list[float], fault_inject: list[float],
    control_pre: list[float], control_inject: list[float],
    samples: int = 2000,
) -> tuple[float, float]:
    rng = random.Random(20260720)
    populations = (fault_pre, fault_inject, control_pre, control_inject)
    effects = []
    for _ in range(samples):
        medians = [
            statistics.median(values[rng.randrange(len(values))] for _ in values)
            for values in populations
        ]
        fault_before, fault_during, control_before, control_during = medians
        effects.append((fault_during / fault_before) / (control_during / control_before) - 1)
    return percentile(effects, 0.025), percentile(effects, 0.975)


def load_jsonl(paths: Iterable[Path]) -> list[dict[str, Any]]:
    rows = []
    for path in paths:
        with path.open(encoding="utf-8") as stream:
            rows.extend(json.loads(line) for line in stream if line.strip())
    return rows


def job_steps(root: Path) -> dict[int, float]:
    grouped: dict[int, list[float]] = defaultdict(list)
    for row in load_jsonl(sorted(root.glob("node-*/train/rank-*.jsonl"))):
        if row.get("record_type") == "step":
            grouped[int(row["step"])].append(float(row["step_wall_ms"]))
    return {step: max(values) for step, values in grouped.items()}


def phase_values(steps: dict[int, float], start: int, stop: int) -> list[float]:
    return [value for step, value in steps.items() if start <= step <= stop]


def impact(fault_root: Path, control_root: Path) -> dict[str, Any]:
    fault, control = job_steps(fault_root), job_steps(control_root)
    fault_pre, fault_inject = phase_values(fault, 11, 70), phase_values(fault, 71, 130)
    control_pre, control_inject = phase_values(control, 11, 70), phase_values(control, 71, 130)
    fault_recovery, control_recovery = phase_values(fault, 131, 190), phase_values(control, 131, 190)
    adjusted = (
        (statistics.median(fault_inject) / statistics.median(fault_pre))
        / (statistics.median(control_inject) / statistics.median(control_pre)) - 1
    )
    recovery = (
        (statistics.median(fault_recovery) / statistics.median(fault_pre))
        / (statistics.median(control_recovery) / statistics.median(control_pre)) - 1
    )
    low, high = bootstrap_adjusted_ci(
        fault_pre, fault_inject, control_pre, control_inject
    )
    return {
        "adjusted_slowdown_pct": adjusted * 100,
        "ci95_pct": [low * 100, high * 100],
        "adjusted_recovery_pct": recovery * 100,
        "ground_truth_started": any(
            row.get("record_type") == "injection_start"
            for row in load_jsonl(sorted(fault_root.glob("node-*/train/rank-*.jsonl")))
        ),
        "valid_sustained_fail_slow": adjusted >= 0.03 and low > 0,
    }


def evidence_files(root: Path) -> list[dict[str, Any]]:
    return [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(root.glob("node-*/train/probing-local-rank-*.json"))
    ]


def probing_job_steps(root: Path) -> dict[int, float]:
    ranks: dict[int, dict[int, dict[str, Any]]] = {}
    for payload in evidence_files(root):
        rows = payload["queries"]["torch_step_timing"]["rows"]
        ranks[int(payload["rank"])] = {int(row["local_step"]) - 1: row for row in rows}
    common = sorted(set.intersection(*(set(rows) for rows in ranks.values())))
    return {
        step: max(float(rows[step]["step_duration_sec"]) * 1000 for rows in ranks.values())
        for step in common
        if all(not int(rows[step]["sampled"]) for rows in ranks.values())
    }


def rolling_median(values: dict[int, float], width: int = 5) -> dict[int, float]:
    steps = sorted(values)
    result = {}
    for index in range(width - 1, len(steps)):
        window = steps[index - width + 1:index + 1]
        if window[-1] - window[0] <= width + 3:
            result[window[-1]] = statistics.median(values[step] for step in window)
    return result


def alarm_groups(
    rolling: dict[int, float], baseline: float, threshold: float,
    minimum_run: int = 3,
) -> list[list[int]]:
    groups, current = [], []
    for step, value in rolling.items():
        if step < 71:
            continue
        if value / baseline > threshold:
            current.append(step)
        elif current:
            if len(current) >= minimum_run:
                groups.append(current)
            current = []
    if len(current) >= minimum_run:
        groups.append(current)
    return groups


def detection(fault_root: Path, control_root: Path) -> dict[str, Any]:
    fault, control = probing_job_steps(fault_root), probing_job_steps(control_root)
    fault_base = statistics.median(phase_values(fault, 11, 70))
    control_base = statistics.median(phase_values(control, 11, 70))
    fault_rolling, control_rolling = rolling_median(fault), rolling_median(control)
    control_ratios = [value / control_base for step, value in control_rolling.items() if step >= 71]
    threshold = max(1.05, percentile(control_ratios, 0.99))
    fault_groups = alarm_groups(fault_rolling, fault_base, threshold)
    control_groups = alarm_groups(control_rolling, control_base, threshold)
    observable_inject = {step for step in fault_rolling if 71 <= step <= 130}
    alarmed_inject = {
        step for group in fault_groups for step in group if 71 <= step <= 130
    }
    recall = len(alarmed_inject) / len(observable_inject) if observable_inject else 0.0
    return {
        "threshold_ratio": threshold,
        "fault_windows": [[group[0], group[-1]] for group in fault_groups],
        "healthy_windows": [[group[0], group[-1]] for group in control_groups],
        "detected": bool(fault_groups),
        "injection_window_recall": recall,
        "temporal_match": recall >= 0.5,
        "onset_delay_steps": (
            min(step for group in fault_groups for step in group if step >= 71) - 71
            if fault_groups else None
        ),
    }


def query_rows(root: Path, query: str) -> dict[int, list[dict[str, Any]]]:
    return {
        int(payload["rank"]): payload["queries"][query]["rows"]
        for payload in evidence_files(root)
    }


def gpu_rank_signal(fault_root: Path, control_root: Path) -> dict[str, Any]:
    """Find a device outlier without looking at sidecar or injection timestamps."""

    fault = query_rows(fault_root, "gpu_utilization").get(0, [])
    control = query_rows(control_root, "gpu_utilization").get(0, [])
    if not fault or not control or "device_id" not in fault[0]:
        return {"available": False}
    result: dict[str, Any] = {"available": True, "devices": {}}
    for device in sorted({int(row["device_id"]) for row in fault}):
        fault_values = [
            float(row["gpu_util_pct"]) for row in fault if int(row["device_id"]) == device
        ]
        control_values = [
            float(row["gpu_util_pct"]) for row in control if int(row["device_id"]) == device
        ]
        result["devices"][str(device)] = {
            "fault_max_pct": max(fault_values),
            "control_max_pct": max(control_values),
            "excess_max_pct": max(fault_values) - max(control_values),
        }
    ordered = sorted(
        result["devices"].items(), key=lambda item: item[1]["excess_max_pct"], reverse=True
    )
    winner, winner_data = ordered[0]
    runner_up = ordered[1][1]["excess_max_pct"] if len(ordered) > 1 else 0.0
    result.update({
        "winner_device": int(winner),
        "winner_excess_max_pct": winner_data["excess_max_pct"],
        "winner_margin_pct": winner_data["excess_max_pct"] - runner_up,
        "localized": winner_data["excess_max_pct"] >= 25
        and winner_data["excess_max_pct"] - runner_up >= 10,
    })
    return result


def comm_signal(root: Path) -> dict[str, Any]:
    result = {}
    for rank, rows in query_rows(root, "comm_by_step").items():
        for phase, start, stop in (("pre", 11, 70), ("inject", 71, 130)):
            selected = [row for row in rows if start <= int(row["global_step"]) <= stop]
            result[f"rank_{rank}_{phase}_calls"] = (
                statistics.median(float(row["calls"]) for row in selected) if selected else math.nan
            )
            result[f"rank_{rank}_{phase}_duration_ms"] = (
                statistics.median(float(row["duration_ms"]) for row in selected)
                if selected else math.nan
            )
    return result


def process_rank_signal(fault_root: Path, control_root: Path) -> dict[str, Any]:
    """Find a process RSS rank-skew relative to the matched healthy run."""

    result: dict[str, Any] = {"ranks": {}}
    for rank, rows in query_rows(fault_root, "cpu_process").items():
        control_rows = query_rows(control_root, "cpu_process").get(rank, [])
        result["ranks"][str(rank)] = {
            "fault_max_rss_mb": max(float(row["rss_kb"]) for row in rows) / 1024,
            "control_max_rss_mb": max(float(row["rss_kb"]) for row in control_rows) / 1024,
            "fault_cpu_median_pct": statistics.median(float(row["cpu_total_pct"]) for row in rows),
            "control_cpu_median_pct": statistics.median(
                float(row["cpu_total_pct"]) for row in control_rows
            ),
        }
    ranks = sorted(result["ranks"])
    if len(ranks) == 2:
        first, second = ranks
        fault_skew = (
            result["ranks"][second]["fault_max_rss_mb"]
            - result["ranks"][first]["fault_max_rss_mb"]
        )
        control_skew = (
            result["ranks"][second]["control_max_rss_mb"]
            - result["ranks"][first]["control_max_rss_mb"]
        )
        adjusted_skew = fault_skew - control_skew
        result.update({
            "winner_rank": int(second if adjusted_skew >= 0 else first),
            "adjusted_rss_skew_mb": abs(adjusted_skew),
            "localized": abs(adjusted_skew) >= 128,
        })
    else:
        result["localized"] = False
    return result


def module_rank_signal(
    fault_root: Path, control_root: Path, windows: list[list[int]],
) -> dict[str, Any]:
    """Localize unaccounted host delay from rank-skew in traced DDP forward."""

    if not windows:
        return {"localized": False}
    start, stop = max(windows, key=lambda window: window[1] - window[0])
    result: dict[str, Any] = {"window": [start, stop], "ranks": {}}
    for rank, rows in query_rows(fault_root, "torch_trace_modules").items():
        control_rows = query_rows(control_root, "torch_trace_modules").get(rank, [])

        def ratio(source: list[dict[str, Any]]) -> float:
            selected = [
                row for row in source
                if row["module"] == "DistributedDataParallel" and row["stage"] == "post forward"
            ]
            before = [
                float(row["total_sec"]) for row in selected
                if 11 <= int(row["local_step"]) - 1 <= 70
            ]
            during = [
                float(row["total_sec"]) for row in selected
                if start <= int(row["local_step"]) - 1 <= stop
            ]
            return statistics.median(during) / statistics.median(before)

        adjusted = ratio(rows) / ratio(control_rows) - 1
        result["ranks"][str(rank)] = {"adjusted_module_slowdown_pct": adjusted * 100}
    ordered = sorted(
        result["ranks"].items(),
        key=lambda item: item[1]["adjusted_module_slowdown_pct"], reverse=True,
    )
    winner, winner_data = ordered[0]
    runner_up = ordered[1][1]["adjusted_module_slowdown_pct"] if len(ordered) > 1 else 0
    result.update({
        "winner_rank": int(winner),
        "winner_slowdown_pct": winner_data["adjusted_module_slowdown_pct"],
        "winner_margin_pct": winner_data["adjusted_module_slowdown_pct"] - runner_up,
        "localized": winner_data["adjusted_module_slowdown_pct"] >= 5
        and winner_data["adjusted_module_slowdown_pct"] - runner_up >= 5,
    })
    return result


def attribution(
    fault_root: Path, control_root: Path, temporal_match: bool, windows: list[list[int]],
) -> dict[str, Any]:
    """Produce a label-blind attribution prediction from Probing tables."""

    if not temporal_match:
        return {"level_cap": 2, "object": None, "root_layer": None, "action": None}
    comm = comm_signal(fault_root)
    call_ratios = [
        comm[key] / comm[key.replace("inject", "pre")]
        for key in comm if key.endswith("inject_calls")
    ]
    if call_ratios and max(call_ratios) >= 8:
        return {
            "level_cap": 5,
            "object": "DDP communicator, both ranks",
            "root_layer": "communication software",
            "action": "restore one AllReduce per bucket",
            "comm": comm,
        }
    gpu = gpu_rank_signal(fault_root, control_root)
    if gpu.get("localized"):
        return {
            "level_cap": 4,
            "object": f"device {gpu['winner_device']}",
            "root_layer": "GPU resource load",
            "action": None,
            "gpu": gpu,
        }
    process = process_rank_signal(fault_root, control_root)
    if process.get("localized"):
        return {
            "level_cap": 4,
            "object": f"rank {process['winner_rank']} host process",
            "root_layer": "host-side software/memory growth",
            "action": None,
            "process": process,
        }
    modules = module_rank_signal(fault_root, control_root, windows)
    if modules.get("localized"):
        return {
            "level_cap": 4,
            "object": f"rank {modules['winner_rank']} host-side path",
            "root_layer": "host-side software/synchronous blocking",
            "action": None,
            "modules": modules,
        }
    return {
        "level_cap": 2, "object": None, "root_layer": None, "action": None,
        "comm": comm, "gpu": gpu, "process": process, "modules": modules,
    }


def level(case: str, det: dict[str, Any], attr: dict[str, Any]) -> int:
    if not det["detected"]:
        return 0
    if not det["temporal_match"]:
        return 1
    expected = EXPECTED.get(case)
    if not expected or not attr.get("object") or expected["object"] not in attr["object"]:
        return 2
    if expected["root"] not in str(attr.get("root_layer", "")):
        return 3
    if expected.get("action") and attr.get("action"):
        return 5
    return 4


def parse_mapping(values: list[str]) -> dict[str, str]:
    result = {}
    for value in values:
        case, campaign = value.split("=", 1)
        result[case.upper()] = campaign
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--source", action="append", default=[], metavar="CASE=CAMPAIGN")
    parser.add_argument("--output", type=Path, default=RESULTS / "probing-eval-b-pilot.json")
    args = parser.parse_args()
    sources = parse_mapping(args.source)
    records = []
    for case in CASES:
        if case not in sources:
            continue
        campaign = sources[case]
        fault_root = args.results / f"{campaign}-{case.lower()}-fault-r1"
        control_root = args.results / f"{campaign}-{case.lower()}-control-r1"
        if not fault_root.is_dir() or not control_root.is_dir():
            raise FileNotFoundError(f"missing pair for {case} in {campaign}")
        effect = impact(fault_root, control_root)
        det = detection(fault_root, control_root)
        attr = attribution(
            fault_root, control_root, det["temporal_match"], det["fault_windows"]
        )
        records.append({
            "case": case,
            "description": CASE_TEXT[case],
            "campaign": campaign,
            "effect": effect,
            "detection": det,
            "attribution": attr,
            "score_level": level(case, det, attr),
            "in_effect_denominator": effect["valid_sustained_fail_slow"],
        })
    positives = [row for row in records if row["in_effect_denominator"]]
    report = {
        "schema_version": 1,
        "protocol": {
            "calibration_steps": [11, 70],
            "monitoring_steps": [71, 190],
            "true_injection_steps": [71, 130],
            "rolling_observations": 5,
            "threshold": "max(1.05, matched-control monitoring Q99)",
            "minimum_consecutive_alarm_observations": 3,
            "temporal_match": "at least 50% of observable injection steps alarmed",
            "effect_denominator": "adjusted median slowdown >=3% and bootstrap CI95 lower bound >0",
        },
        "summary": {
            "attempted_pairs": len(records),
            "retained_positive_cases": len(positives),
            "detected_positive_cases": sum(row["score_level"] >= 1 for row in positives),
            "temporal_positive_cases": sum(row["score_level"] >= 2 for row in positives),
            "object_positive_cases": sum(row["score_level"] >= 3 for row in positives),
            "M_root_or_actionable": sum(row["score_level"] >= 4 for row in positives),
            "actionable_cases": sum(row["score_level"] >= 5 for row in positives),
            "healthy_control_alarm_runs": sum(bool(row["detection"]["healthy_windows"]) for row in records),
            "healthy_control_runs": len(records),
        },
        "records": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(report["summary"], indent=2))
    print(f"report: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
