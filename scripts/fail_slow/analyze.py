#!/usr/bin/env python3
"""Summarize fail-slow training JSONL into pre/inject/recovery effects."""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return math.nan
    ordered = sorted(values)
    index = min(len(ordered) - 1, round((len(ordered) - 1) * pct / 100.0))
    return ordered[index]


def median(values: Iterable[float]) -> float:
    materialized = list(values)
    return statistics.median(materialized) if materialized else math.nan


def load_jsonl(paths: list[Path]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in paths:
        with path.open(encoding="utf-8") as stream:
            for lineno, line in enumerate(stream, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{path}:{lineno}: {exc}") from exc
                row["_source"] = str(path)
                rows.append(row)
    return rows


def bootstrap_slowdown_ci(pre: list[float], inject: list[float], samples: int = 2000) -> tuple[float, float]:
    if not pre or not inject:
        return math.nan, math.nan
    rng = random.Random(20260720)
    effects: list[float] = []
    for _ in range(samples):
        pre_sample = [pre[rng.randrange(len(pre))] for _ in pre]
        inject_sample = [inject[rng.randrange(len(inject))] for _ in inject]
        reference = statistics.median(pre_sample)
        if reference > 0:
            effects.append(statistics.median(inject_sample) / reference - 1.0)
    return percentile(effects, 2.5), percentile(effects, 97.5)


def bootstrap_adjusted_ci(
    pre: list[float],
    inject: list[float],
    control_pre: list[float],
    control_inject: list[float],
    samples: int = 2000,
) -> tuple[float, float]:
    if not pre or not inject or not control_pre or not control_inject:
        return math.nan, math.nan
    rng = random.Random(20260720)
    effects: list[float] = []
    populations = (pre, inject, control_pre, control_inject)
    for _ in range(samples):
        medians = [
            statistics.median([values[rng.randrange(len(values))] for _ in values])
            for values in populations
        ]
        pre_median, inject_median, control_pre_median, control_inject_median = medians
        if pre_median > 0 and control_pre_median > 0 and control_inject_median > 0:
            effects.append(
                (inject_median / pre_median)
                / (control_inject_median / control_pre_median)
                - 1.0
            )
    return percentile(effects, 2.5), percentile(effects, 97.5)


def job_steps(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Collapse per-rank DDP rows to one job-level observation per step.

    A synchronous job advances at the pace of its slowest rank. Pooling all rank
    rows would both double-count samples and make the confidence interval look
    artificially narrow, so the job wall time is the maximum rank wall time.
    """
    grouped: dict[tuple[int, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if "step" in row and "step_wall_ms" in row and row.get("phase"):
            grouped[(int(row["step"]), str(row["phase"]))].append(row)

    result: list[dict[str, Any]] = []
    for (step, phase), rank_rows in sorted(grouped.items()):
        slowest = max(rank_rows, key=lambda row: float(row["step_wall_ms"]))
        result.append(
            {
                "step": step,
                "phase": phase,
                "step_wall_ms": float(slowest["step_wall_ms"]),
                "throughput_samples_s": slowest.get("throughput_samples_s"),
            }
        )
    return result


def phase_summary(rows: list[dict[str, Any]], phase: str) -> dict[str, float | int]:
    selected = [row for row in rows if row.get("phase") == phase and "step_wall_ms" in row]
    wall = [float(row["step_wall_ms"]) for row in selected]
    throughput = [
        float(row["throughput_samples_s"])
        for row in selected
        if row.get("throughput_samples_s") is not None
    ]
    return {
        "samples": len(selected),
        "step_ms_median": median(wall),
        "step_ms_p95": percentile(wall, 95),
        "step_ms_p99": percentile(wall, 99),
        "throughput_median": median(throughput),
    }


def finite(value: float) -> bool:
    return not math.isnan(value) and not math.isinf(value)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metrics", type=Path, nargs="+")
    parser.add_argument("--ground-truth", type=Path, nargs="*", default=[])
    parser.add_argument(
        "--control",
        type=Path,
        nargs="+",
        default=[],
        help="matched healthy JSONL files for difference-in-differences",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--min-effect-pct", type=float, default=3.0)
    args = parser.parse_args()

    rows = load_jsonl(args.metrics)
    gt_rows = load_jsonl(args.ground_truth) if args.ground_truth else []
    control_rows = load_jsonl(args.control) if args.control else []
    by_rank: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if "rank" in row and "step_wall_ms" in row:
            by_rank[int(row["rank"])].append(row)

    steps = job_steps(rows)
    summaries = {phase: phase_summary(steps, phase) for phase in ("pre", "inject", "recovery")}
    pre_wall = [float(row["step_wall_ms"]) for row in steps if row.get("phase") == "pre"]
    inject_wall = [float(row["step_wall_ms"]) for row in steps if row.get("phase") == "inject"]
    pre_median = median(pre_wall)
    inject_median = median(inject_wall)
    slowdown = inject_median / pre_median - 1.0 if finite(pre_median) and pre_median > 0 else math.nan
    ci_low, ci_high = bootstrap_slowdown_ci(pre_wall, inject_wall)

    recovery_median = float(summaries["recovery"]["step_ms_median"])
    recovery_delta = recovery_median / pre_median - 1.0 if finite(recovery_median) and pre_median > 0 else math.nan
    adjusted_slowdown = slowdown
    adjusted_recovery = recovery_delta
    control_summaries: dict[str, dict[str, float | int]] | None = None
    if control_rows:
        control_steps = job_steps(control_rows)
        control_summaries = {
            phase: phase_summary(control_steps, phase)
            for phase in ("pre", "inject", "recovery")
        }
        control_pre = [
            float(row["step_wall_ms"])
            for row in control_steps
            if row.get("phase") == "pre"
        ]
        control_inject = [
            float(row["step_wall_ms"])
            for row in control_steps
            if row.get("phase") == "inject"
        ]
        control_recovery = [
            float(row["step_wall_ms"])
            for row in control_steps
            if row.get("phase") == "recovery"
        ]
        control_pre_median = median(control_pre)
        control_inject_median = median(control_inject)
        control_recovery_median = median(control_recovery)
        if (
            finite(inject_median)
            and finite(control_inject_median)
            and pre_median > 0
            and control_pre_median > 0
            and control_inject_median > 0
        ):
            adjusted_slowdown = (
                (inject_median / pre_median)
                / (control_inject_median / control_pre_median)
                - 1.0
            )
            ci_low, ci_high = bootstrap_adjusted_ci(
                pre_wall, inject_wall, control_pre, control_inject
            )
        if (
            finite(recovery_median)
            and finite(control_recovery_median)
            and pre_median > 0
            and control_pre_median > 0
            and control_recovery_median > 0
        ):
            adjusted_recovery = (
                (recovery_median / pre_median)
                / (control_recovery_median / control_pre_median)
                - 1.0
            )
    inline_started = any(
        row.get("record_type") == "injection_start" or row.get("injection_active") is True
        for row in rows
    )
    inline_stopped = any(row.get("record_type") == "injection_stop" for row in rows) or (
        inline_started and any(row.get("phase") == "recovery" for row in steps)
    )
    if gt_rows:
        gt_source = "sidecar"
        # ``ready`` means the requested resource has actually been acquired;
        # ``starting`` alone is not sufficient evidence that injection began.
        gt_started = any(row.get("event") in {"start", "ready"} for row in gt_rows)
        gt_ok = any(
            row.get("event") in {"stop", "stopped"} and row.get("status") == "ok"
            for row in gt_rows
        )
    else:
        gt_source = "inline_workload" if inline_started else "none"
        gt_started = inline_started
        gt_ok = inline_stopped
    statistically_positive = finite(ci_low) and ci_low > 0
    material = finite(adjusted_slowdown) and adjusted_slowdown * 100 >= args.min_effect_pct
    recovered = finite(adjusted_recovery) and abs(adjusted_recovery) <= max(
        0.05, abs(adjusted_slowdown) / 2
    )

    cases = {str(row.get("case")) for row in rows if row.get("case") is not None}
    is_baseline = cases <= {"none", "NONE"}
    if is_baseline:
        verdict = "healthy_baseline"
    elif not (gt_started and gt_ok):
        verdict = "injector_failed"
    elif statistically_positive and material and recovered:
        verdict = "fail_slow_injected_and_recovered"
    elif statistically_positive and material:
        verdict = "fail_slow_injected_not_recovered"
    elif gt_started:
        verdict = "injector_active_no_material_training_effect"
    else:
        verdict = "no_ground_truth_or_no_effect"

    rank_effects: dict[str, Any] = {}
    for rank, rank_rows in sorted(by_rank.items()):
        pre = median(float(row["step_wall_ms"]) for row in rank_rows if row.get("phase") == "pre")
        active = median(float(row["step_wall_ms"]) for row in rank_rows if row.get("phase") == "inject")
        rank_effects[str(rank)] = {
            "pre_step_ms_median": pre,
            "inject_step_ms_median": active,
            "slowdown_pct": (active / pre - 1.0) * 100 if finite(pre) and finite(active) and pre > 0 else math.nan,
        }

    report = {
        "verdict": verdict,
        "phase": summaries,
        "effect": {
            "step_slowdown_pct": slowdown * 100 if finite(slowdown) else math.nan,
            "control_adjusted_slowdown_pct": (
                adjusted_slowdown * 100 if finite(adjusted_slowdown) else math.nan
            ),
            "bootstrap_ci95_pct": [ci_low * 100, ci_high * 100],
            "recovery_delta_pct": recovery_delta * 100 if finite(recovery_delta) else math.nan,
            "control_adjusted_recovery_delta_pct": (
                adjusted_recovery * 100 if finite(adjusted_recovery) else math.nan
            ),
            "minimum_material_effect_pct": args.min_effect_pct,
        },
        "control_phase": control_summaries,
        "ground_truth": {
            "source": gt_source,
            "rows": len(gt_rows),
            "started": gt_started,
            "completed_ok": gt_ok,
        },
        "rank_effects": rank_effects,
    }
    encoded = json.dumps(report, indent=2, sort_keys=True, allow_nan=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded, encoding="utf-8")
    print(encoded, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
