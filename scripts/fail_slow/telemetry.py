#!/usr/bin/env python3
"""Poll MetaX and host telemetry into JSONL without Probing dependencies."""

from __future__ import annotations

import argparse
import json
import os
import re
import signal
import socket
import subprocess
import threading
import time
from pathlib import Path
from typing import Any


STOP = threading.Event()
GPU_HEADER = re.compile(r"GPU#(\d+)\s+")
NUMBER = re.compile(r"(-?\d+(?:\.\d+)?)")


def run_mx_smi(binary: str, option: str) -> str:
    completed = subprocess.run(
        [binary, option],
        check=False,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=10,
    )
    if completed.returncode != 0:
        raise RuntimeError(f"mx-smi {option} failed ({completed.returncode}): {completed.stdout[-500:]}")
    return completed.stdout


def parse_per_gpu(text: str, keys: dict[str, str]) -> dict[str, dict[str, float]]:
    result: dict[str, dict[str, float]] = {}
    current: str | None = None
    for line in text.splitlines():
        match = GPU_HEADER.search(line)
        if match:
            current = match.group(1)
            result.setdefault(current, {})
            continue
        if current is None:
            continue
        stripped = line.strip()
        for prefix, field in keys.items():
            if stripped.startswith(prefix):
                value = NUMBER.search(stripped.split(":", 1)[-1])
                if value:
                    result[current][field] = float(value.group(1))
                break
    return result


def merge(target: dict[str, dict[str, float]], source: dict[str, dict[str, float]]) -> None:
    for gpu, values in source.items():
        target.setdefault(gpu, {}).update(values)


def read_meminfo() -> dict[str, int]:
    wanted = {"MemTotal", "MemAvailable", "SwapTotal", "SwapFree"}
    result: dict[str, int] = {}
    with open("/proc/meminfo", encoding="utf-8") as stream:
        for line in stream:
            key, value = line.split(":", 1)
            if key in wanted:
                result[f"{key.lower()}_kib"] = int(value.strip().split()[0])
    return result


def sample(args: argparse.Namespace) -> dict[str, Any]:
    gpu: dict[str, dict[str, float]] = {}
    errors: list[str] = []
    commands = [
        ("--show-usage", {"GPU": "gpu_util_pct"}),
        ("--show-memory", {"vis_vram used": "vram_used_kib", "vis_vram usage": "vram_used_pct"}),
        ("--show-hbm-bandwidth", {"throughput": "hbm_mbytes_per_sec"}),
        ("--show-temperature", {"Temperature": "temperature_c", "GPU": "temperature_c"}),
        ("--show-board-power", {"Power": "board_power_w", "Board Power": "board_power_w"}),
    ]
    for option, keys in commands:
        try:
            merge(gpu, parse_per_gpu(run_mx_smi(args.mx_smi, option), keys))
        except Exception as exc:  # noqa: BLE001 - retain partial telemetry
            errors.append(f"{option}: {exc!r}")
    load1, load5, load15 = os.getloadavg()
    return {
        "event": "telemetry",
        "host": socket.gethostname(),
        "realtime_ns": time.time_ns(),
        "monotonic_ns": time.monotonic_ns(),
        "loadavg": [load1, load5, load15],
        "memory": read_meminfo(),
        "gpu": gpu,
        "errors": errors,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--interval-sec", type=float, default=1.0)
    parser.add_argument("--duration-sec", type=float, default=0.0, help="0 means until signalled")
    parser.add_argument("--mx-smi", default="/opt/mxdriver/bin/mx-smi")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    signal.signal(signal.SIGINT, lambda *_: STOP.set())
    signal.signal(signal.SIGTERM, lambda *_: STOP.set())
    deadline = time.monotonic() + args.duration_sec if args.duration_sec > 0 else float("inf")
    with args.output.open("a", encoding="utf-8", buffering=1) as stream:
        while not STOP.is_set() and time.monotonic() < deadline:
            started = time.monotonic()
            try:
                record = sample(args)
            except Exception as exc:  # noqa: BLE001
                record = {
                    "event": "telemetry_error",
                    "host": socket.gethostname(),
                    "realtime_ns": time.time_ns(),
                    "monotonic_ns": time.monotonic_ns(),
                    "error": repr(exc),
                }
            stream.write(json.dumps(record, sort_keys=True) + "\n")
            STOP.wait(max(0.0, args.interval_sec - (time.monotonic() - started)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
