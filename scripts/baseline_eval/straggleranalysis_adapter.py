#!/usr/bin/env python3
"""Convert native fail-slow JSONL timing logs to StragglerAnalysis input.

The native workload records forward, backward, and optimizer durations but does
not split DDP communication out of autograd.  Consequently the converted trace
can test slowdown/rank/phase detection, but a communication slowdown may be
reported as ``backward-compute``.  The companion manifest makes this loss of
fidelity explicit instead of silently claiming operator-level ground truth.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd


PHASES = (
    ("forward-compute", "forward_ms", 0, 0, 0),
    ("backward-compute", "backward_ms", 0, 0, 0),
    ("gc", None, -1, 0, -1),
    ("layernorm-grads-all-reduce", None, -1, -1, -1),
    ("embedding-grads-all-reduce", None, -1, -1, -1),
    ("grads-reduce-scatter", None, 0, -1, -1),
    ("optimizer-clip-main-grad", None, -1, -1, -1),
    ("optimizer", "optimizer_ms", -1, -1, -1),
)


def load_steps(paths: list[Path]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in paths:
        with path.open(encoding="utf-8") as source:
            for line in source:
                record = json.loads(line)
                if record.get("record_type") == "step":
                    rows.append(record)
    if not rows:
        raise ValueError("no step records found")
    return rows


def convert(steps: list[dict[str, Any]]) -> tuple[pd.DataFrame, dict[str, Any]]:
    ranks = sorted({int(row["rank"]) for row in steps})
    world_sizes = {int(row["world_size"]) for row in steps}
    if world_sizes != {len(ranks)} or ranks != list(range(len(ranks))):
        raise ValueError(
            f"expected dense ranks and matching world_size, got ranks={ranks}, "
            f"world_sizes={sorted(world_sizes)}"
        )

    by_step: dict[int, dict[int, dict[str, Any]]] = {}
    for row in steps:
        by_step.setdefault(int(row["step"]), {})[int(row["rank"])] = row
    incomplete = {
        step: sorted(set(ranks) - set(per_rank))
        for step, per_rank in by_step.items()
        if set(per_rank) != set(ranks)
    }
    if incomplete:
        raise ValueError(f"incomplete rank records: {incomplete}")

    output: list[dict[str, Any]] = []
    timeline_cursor = 0.0
    for step, per_rank in sorted(by_step.items()):
        # Align the end of a synchronous DDP step across ranks.  This avoids
        # treating CLOCK_MONOTONIC offsets from different hosts as latency.
        step_wall_s = max(float(row["step_wall_ms"]) for row in per_rank.values()) / 1000.0
        step_end = timeline_cursor + step_wall_s
        for rank, row in sorted(per_rank.items()):
            durations = [
                float(row[column]) / 1000.0 if column is not None else 1e-9
                for _, column, *_ in PHASES
            ]
            phase_start = step_end - sum(durations)
            for seq_id, ((optype, _, mc, mb_id, gmc), duration) in enumerate(
                zip(PHASES, durations)
            ):
                output.append(
                    {
                        "dp_rank": rank,
                        "stage": 0,
                        "rank": rank,
                        "step": step,
                        "optype": optype,
                        "start_ts": phase_start,
                        "duration": duration,
                        "seq_id": 0,
                        "mc": mc,
                        "mb_id": mb_id,
                        "gmc": gmc,
                    }
                )
                phase_start += duration
        timeline_cursor = step_end

    frame = pd.DataFrame(output)
    # The reference artifact relies on pandas' categorical Parquet metadata and
    # asserts this dtype before it performs its own compression pass.
    frame["optype"] = frame["optype"].astype("category")
    manifest = {
        "schema_version": 1,
        "source": "experiments/fail_slow/workload.py JSONL step records",
        "ranks": ranks,
        "steps": [min(by_step), max(by_step)],
        "step_count": len(by_step),
        "time_unit": "seconds",
        "alignment": "per-step rank ends aligned at max rank step_wall_ms",
        "fidelity": {
            "forward-compute": "native forward_ms",
            "backward-compute": "native backward_ms; includes DDP communication/wait",
            "optimizer": "native optimizer_ms",
            "communication": "not independently observable in native workload log",
            "required_dependency_ops": "1 ns placeholders; timing remains embedded in backward_ms",
        },
    }
    return frame, manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jsonl", nargs="+", type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--trial-name", required=True)
    args = parser.parse_args()

    frame, manifest = convert(load_steps(args.jsonl))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    trace = args.output_dir / f"trace-{args.trial_name}.parquet"
    metadata = args.output_dir / f"meta-{args.trial_name}.yaml"
    frame.to_parquet(trace, index=False)
    metadata.write_text(
        "\n".join(
            [
                f"trial_name: {args.trial_name}",
                "run_id: 0",
                f"dp_size: {len(manifest['ranks'])}",
                "dsp_size: 1",
                "pp_size: 1",
                "tp_size: 1",
                "vpp_size: 1",
                f"world_size: {len(manifest['ranks'])}",
                "",
            ]
        ),
        encoding="utf-8",
    )
    (args.output_dir / "adapter-manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps({"trace": str(trace), "metadata": str(metadata), **manifest}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
