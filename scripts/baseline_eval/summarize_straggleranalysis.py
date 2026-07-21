#!/usr/bin/env python3
"""Summarize paired StragglerAnalysis outputs with a frozen S > 1.03 rule."""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path


CASES = {
    "p1-sw-c": {"target": "rank 1", "expected_root": "redundant GPU kernels"},
    "p1-ext-a": {"target": "device/rank 1", "expected_root": "external GPU compute contention"},
    "p1-ext-b": {"target": "device/rank 1", "expected_root": "external HBM contention"},
    "p2-sw-b": {"target": "both ranks/DDP communicator", "expected_root": "32 serialized AllReduce calls"},
    "p2-sw-c": {"target": "rank 1", "expected_root": "pre-AllReduce software delay"},
    "p3-sw-a": {"target": "rank 1", "expected_root": "Python growth and forced GC"},
    "p3-sw-c": {"target": "rank 1", "expected_root": "synchronous JSON flush/fsync"},
}


def load_one(root: Path, case: str, mode: str) -> dict:
    matches = glob.glob(str(root / case / mode / "output" / "*.json"))
    if len(matches) != 1:
        raise ValueError(f"expected one result for {case}/{mode}, got {matches}")
    with open(matches[0], encoding="utf-8") as source:
        return json.load(source)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--threshold", type=float, default=1.03)
    args = parser.parse_args()

    records = []
    for case, truth in CASES.items():
        control = load_one(args.root, case, "control")
        fault = load_one(args.root, case, "fault")
        rank_scores = fault.get("blocking_decompose_by_dp_rank") or {}
        op_scores = fault.get("blocking_decompose_by_optype") or {}
        top_rank = max(rank_scores, key=rank_scores.get) if rank_scores else None
        top_op = max(op_scores, key=op_scores.get) if op_scores else None
        detected = (
            float(fault["blocking_slowdown"]) > args.threshold
            and float(control["blocking_slowdown"]) <= args.threshold
        )
        records.append(
            {
                "case": case.upper(),
                "ground_truth": truth,
                "control_S": float(control["blocking_slowdown"]),
                "fault_S": float(fault["blocking_slowdown"]),
                "threshold": args.threshold,
                "detected": detected,
                "reported_rank": int(top_rank) if top_rank is not None else None,
                "reported_optype": top_op,
                "object_correct": detected and top_rank == "1" and case != "p2-sw-b",
                "root_correct": False,
                "adapter_limit": "DDP communication and wait are folded into backward_ms",
            }
        )
    summary = {
        "schema_version": 1,
        "rule": "fault S > 1.03 and paired healthy-control S <= 1.03",
        "detected": sum(record["detected"] for record in records),
        "total": len(records),
        "object_correct": sum(record["object_correct"] for record in records),
        "root_correct": sum(record["root_correct"] for record in records),
        "records": records,
    }
    rendered = json.dumps(summary, indent=2, ensure_ascii=False) + "\n"
    if args.output:
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
