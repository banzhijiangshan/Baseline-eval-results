#!/usr/bin/env python3
"""Render or execute one case from the 27-case fail-slow matrix.

The default is a dry-run.  Cases that cannot be represented faithfully on the
current MetaX Volcano allocation are refused with the reason from cases.json;
the runner never silently substitutes a software proxy for a hardware case.
"""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence


ROOT = Path(__file__).resolve().parent
COMMON = (
    "--warmup-steps", "10",
    "--pre-steps", "25",
    "--duration-steps", "25",
    "--recovery-steps", "25",
    "--model", "resnet18",
    "--base-channels", "32",
    "--image-size", "128",
    "--batch-size", "16",
    "--output-dir", "results",
    "--run-id", "train",
    "--print-every", "25",
)
ROCE_ENV = (
    "MCCL_SOCKET_IFNAME=net1",
    "GLOO_SOCKET_IFNAME=net1",
    "MCCL_IB_HCA=xscale_0",
    "MCCL_IB_GID_INDEX=5",
    "MCCL_NET_GDR_LEVEL=SYS",
)


@dataclass(frozen=True)
class CaseCommand:
    nodes: int
    nproc_per_node: int = 1
    devices: str = "0"
    environment: tuple[str, ...] = ()
    extra: tuple[str, ...] = ("--workers", "0")


SUPPORTED: dict[str, CaseCommand] = {
    "P1-SW-A": CaseCommand(1),
    "P1-SW-B": CaseCommand(1),
    "P1-SW-C": CaseCommand(1),
    "P1-EXT-A": CaseCommand(1),
    "P1-EXT-B": CaseCommand(1),
    "P1-EXT-C": CaseCommand(1),
    "P2-SW-B": CaseCommand(
        2,
        environment=ROCE_ENV,
        extra=(
            "--target-rank", "1", "--workers", "0", "--image-size", "64",
            "--batch-size", "8",
        ),
    ),
    "P2-SW-C": CaseCommand(
        2,
        environment=ROCE_ENV,
        extra=(
            "--target-rank", "1", "--workers", "0", "--image-size", "64",
            "--batch-size", "8",
        ),
    ),
    "P3-SW-A": CaseCommand(1),
    "P3-SW-B": CaseCommand(
        1,
        extra=(
            "--input-mode", "file", "--generate-file-data", "--file-samples", "512",
            "--data-dir", "/tmp/fail_slow_data/p3_sw_b", "--workers", "4",
        ),
    ),
    "P3-SW-C": CaseCommand(1),
    "P3-EXT-A": CaseCommand(
        1,
        extra=(
            "--input-mode", "file", "--generate-file-data", "--file-samples", "512",
            "--data-dir", "/tmp/fail_slow_data/p3_ext_a", "--workers", "8",
        ),
    ),
    "P3-EXT-B": CaseCommand(1),
    "P3-EXT-C": CaseCommand(
        1,
        extra=(
            "--input-mode", "file", "--generate-file-data", "--file-samples", "512",
            "--data-dir", "/tmp/fail_slow_disk_case", "--workers", "8",
            "--sidecar-scratch-dir", "/tmp/fail_slow_disk_case",
        ),
    ),
}


def load_cases() -> dict[str, dict[str, object]]:
    document = json.loads((ROOT / "cases.json").read_text(encoding="utf-8"))
    return {case["id"]: case for case in document["cases"]}


def parse_workers(value: str, expected: int) -> str:
    try:
        workers = [int(item.strip()) for item in value.split(",") if item.strip()]
    except ValueError as exc:
        raise ValueError("--workers must be a comma-separated list of integers") from exc
    if len(workers) != expected or len(set(workers)) != expected:
        raise ValueError(f"case requires {expected} distinct worker index(es)")
    if any(worker < 0 or worker > 126 for worker in workers):
        raise ValueError("worker indices must be in 0..126")
    return ",".join(str(worker) for worker in workers)


def build_command(args: argparse.Namespace, spec: CaseCommand) -> list[str]:
    run_id = args.run_id or f"{args.case}-{time.strftime('%Y%m%dT%H%M%S')}"
    workers = parse_workers(args.workers, spec.nodes)
    command = [
        sys.executable,
        str(ROOT / "remote_orchestrator.py"),
        "--case-id", args.case,
        "--run-id", run_id,
        "--workers", workers,
        "--bundle", str(ROOT),
        "--entrypoint", "workload.py",
        "--nproc-per-node", str(spec.nproc_per_node),
        "--devices", spec.devices,
        "--timeout", str(args.timeout),
    ]
    for value in spec.environment:
        command.extend(("--env", value))
    if args.execute:
        command.append("--execute")
    command.extend(("--", "--case", args.case, "--intensity", args.intensity))
    command.extend(COMMON)
    command.extend(spec.extra)
    return command


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True)
    parser.add_argument("--workers", required=True, help="one index or comma-separated indices")
    parser.add_argument("--run-id")
    parser.add_argument("--intensity", choices=("quiet", "moderate", "loud"), default="loud")
    parser.add_argument("--timeout", type=int, default=1500)
    parser.add_argument("--execute", action="store_true", help="execute; default only prints plan")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    args.case = args.case.upper().replace("_", "-")
    cases = load_cases()
    if args.case not in cases:
        print(f"unknown case: {args.case}", file=sys.stderr)
        return 2
    if args.case not in SUPPORTED:
        state = cases[args.case]["expected_on_metax_volcano"]
        print(
            f"REFUSED {args.case}: {state['status']}: {state['reason']}",
            file=sys.stderr,
        )
        return 3
    command = build_command(args, SUPPORTED[args.case])
    print(shlex.join(command), flush=True)
    return subprocess.run(command, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
