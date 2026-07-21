#!/usr/bin/env python3
"""Run the Eval-B Probing pilot on the fail-slow cases with verified impact.

Each case is paired with an equal-length zero-dose control.  Pairs run on
disjoint worker Pods and may execute concurrently; the two members of a pair
remain sequential on the same hardware to preserve matching.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
from pathlib import Path
import random
import subprocess
import sys
import time
from typing import Sequence


ROOT = Path(__file__).resolve().parent
PILOT_CASES = (
    "P1-SW-A",
    "P1-SW-B",
    "P1-SW-C",
    "P1-EXT-A",
    "P1-EXT-B",
    "P2-SW-B",
    "P2-SW-C",
    "P3-SW-A",
    "P3-SW-B",
    "P3-SW-C",
)

PROBING_ENV = (
    "PROBING=2",
    "PROBING_GPU_BACKEND=metax",
    "PROBING_TORCH_PROFILING=on,rate=0.1,shadow=4:1",
    "PROBING_TORCHRUN_CLUSTER=1",
    "PROBING_TORCH_COLLECTIVE_ENABLE=1",
    "PROBING_TORCH_COLLECTIVE_MODE=lite",
    "PROBING_TORCH_DEFER_ASYNC=1",
    "PROBING_TABLE_DEFAULT_MB=64",
    "PROBING_LOGLEVEL=info",
)

ROCE_ENV = (
    "MCCL_SOCKET_IFNAME=net1",
    "GLOO_SOCKET_IFNAME=net1",
    "MCCL_IB_HCA=xscale_0",
    "MCCL_IB_GID_INDEX=5",
    "MCCL_NET_GDR_LEVEL=SYS",
)

COMMON_TRAINING_ARGS = (
    "--warmup-steps", "10",
    "--pre-steps", "60",
    "--duration-steps", "60",
    "--recovery-steps", "60",
    "--model", "resnet18",
    "--base-channels", "32",
    "--image-size", "128",
    "--batch-size", "16",
    "--output-dir", "results",
    "--run-id", "train",
    "--print-every", "60",
    "--target-rank", "1",
    "--intensity", "loud",
    "--ddp-python-comm-hook",
)


def _case_shape(case_id: str) -> tuple[int, int, str, tuple[str, ...], tuple[str, ...]]:
    """Return nodes, ranks/node, devices, env, and case-specific args."""

    if case_id.startswith("P2-"):
        return (
            2,
            1,
            "0",
            ROCE_ENV,
            ("--workers", "0", "--image-size", "64", "--batch-size", "8"),
        )
    if case_id == "P3-SW-B":
        return (
            1,
            2,
            "0,1",
            (),
            (
                "--input-mode", "file",
                "--generate-file-data",
                "--file-samples", "2048",
                "--data-dir", "/tmp/fail_slow_data/eval_b_p3_sw_b",
                "--workers", "4",
            ),
        )
    return 1, 2, "0,1", (), ("--workers", "0")


def _run_id(campaign: str, case_id: str, kind: str, repeat: int) -> str:
    return f"{campaign}-{case_id.lower()}-{kind}-r{repeat}"


def _command(
    args: argparse.Namespace,
    *,
    case_id: str,
    workload_case: str,
    kind: str,
    repeat: int,
    workers: Sequence[int],
) -> list[str]:
    nodes, nproc, devices, case_env, extra = _case_shape(case_id)
    if nodes != len(workers):
        raise ValueError(f"{case_id} needs {nodes} workers, got {workers}")
    command = [
        sys.executable,
        str(ROOT / "remote_orchestrator.py"),
        "--case-id", case_id,
        "--run-id", _run_id(args.campaign, case_id, kind, repeat),
        "--workers", ",".join(map(str, workers)),
        "--bundle", str(ROOT),
        "--probing-wheel", str(args.probing_wheel),
        "--entrypoint", "workload.py",
        "--nproc-per-node", str(nproc),
        "--devices", devices,
        "--timeout", str(args.timeout),
        "--local-results", str(args.local_results),
    ]
    for value in (*PROBING_ENV, *case_env):
        command.extend(("--env", value))
    if args.execute:
        command.append("--execute")
    command.extend(("--", "--case", workload_case, *COMMON_TRAINING_ARGS, *extra))
    return command


def _case_seed(campaign: str, case_id: str, repeat: int) -> int:
    digest = hashlib.blake2s(
        f"{campaign}:{case_id}:{repeat}".encode(), digest_size=8
    ).digest()
    return int.from_bytes(digest, "big")


def _run_pair(
    args: argparse.Namespace,
    case_id: str,
    repeat: int,
    workers: Sequence[int],
) -> dict[str, object]:
    order = [("control", "none"), ("fault", case_id)]
    random.Random(_case_seed(args.campaign, case_id, repeat)).shuffle(order)
    records: list[dict[str, object]] = []
    for kind, workload_case in order:
        command = _command(
            args,
            case_id=case_id,
            workload_case=workload_case,
            kind=kind,
            repeat=repeat,
            workers=workers,
        )
        started_ns = time.time_ns()
        result = subprocess.run(command, check=False)
        records.append(
            {
                "kind": kind,
                "workload_case": workload_case,
                "run_id": _run_id(args.campaign, case_id, kind, repeat),
                "command": command,
                "started_ns": started_ns,
                "finished_ns": time.time_ns(),
                "exit_code": result.returncode,
            }
        )
        if result.returncode:
            break
    return {
        "case_id": case_id,
        "repeat": repeat,
        "workers": list(workers),
        "randomized_order": [kind for kind, _ in order],
        "runs": records,
        "ok": len(records) == 2 and all(record["exit_code"] == 0 for record in records),
    }


def _parse_cases(value: str) -> list[str]:
    if value.strip().lower() == "all":
        return list(PILOT_CASES)
    cases = [item.strip().upper().replace("_", "-") for item in value.split(",")]
    unknown = sorted(set(cases) - set(PILOT_CASES))
    if unknown:
        raise argparse.ArgumentTypeError(
            f"not in the verified-impact pilot denominator: {', '.join(unknown)}"
        )
    return cases


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probing-wheel", required=True, type=Path)
    parser.add_argument("--campaign", default=time.strftime("evalb-%Y%m%dT%H%M%S"))
    parser.add_argument("--cases", type=_parse_cases, default=list(PILOT_CASES))
    parser.add_argument("--worker-start", type=int, default=40)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--max-parallel", type=int, default=4)
    parser.add_argument("--timeout", type=int, default=1800)
    parser.add_argument("--local-results", type=Path, default=ROOT / "results")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    args.probing_wheel = args.probing_wheel.expanduser().resolve()
    args.local_results = args.local_results.expanduser().resolve()
    if not args.probing_wheel.is_file() or args.probing_wheel.suffix != ".whl":
        parser.error("--probing-wheel must name an existing .whl")
    if args.repeats < 1 or args.max_parallel < 1:
        parser.error("--repeats and --max-parallel must be positive")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    allocations: dict[str, list[int]] = {}
    cursor = args.worker_start
    for case_id in args.cases:
        nodes, _, _, _, _ = _case_shape(case_id)
        allocations[case_id] = list(range(cursor, cursor + nodes))
        cursor += nodes
    if cursor > 127:
        print("worker allocation exceeds known range 0..126", file=sys.stderr)
        return 2

    jobs = [
        (case_id, repeat, allocations[case_id])
        for repeat in range(1, args.repeats + 1)
        for case_id in args.cases
    ]
    manifest: dict[str, object] = {
        "schema_version": 1,
        "campaign": args.campaign,
        "created_ns": time.time_ns(),
        "execute": args.execute,
        "probing_wheel": str(args.probing_wheel),
        "probing_wheel_sha256": hashlib.sha256(args.probing_wheel.read_bytes()).hexdigest(),
        "cases": args.cases,
        "repeats": args.repeats,
        "allocations": allocations,
        "probing_environment": list(PROBING_ENV),
        "jobs": [],
    }
    campaign_dir = args.local_results / args.campaign
    campaign_dir.mkdir(parents=True, exist_ok=False)
    manifest_path = campaign_dir / "campaign.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    results: list[dict[str, object]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.max_parallel) as pool:
        future_map = {
            pool.submit(_run_pair, args, case_id, repeat, workers): (case_id, repeat)
            for case_id, repeat, workers in jobs
        }
        for future in concurrent.futures.as_completed(future_map):
            case_id, repeat = future_map[future]
            try:
                result = future.result()
            except Exception as exc:
                result = {
                    "case_id": case_id,
                    "repeat": repeat,
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            results.append(result)
            manifest["jobs"] = sorted(
                results, key=lambda item: (str(item["case_id"]), int(item["repeat"]))
            )
            manifest_path.write_text(
                json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
            )

    failures = [result for result in results if not result.get("ok")]
    print(f"campaign manifest: {manifest_path}")
    print(f"pairs complete: {len(results) - len(failures)}/{len(results)}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
