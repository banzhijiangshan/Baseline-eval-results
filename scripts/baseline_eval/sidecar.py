#!/usr/bin/env python3
"""Independent resource-contention sidecars for the fail-slow workload.

This helper is launched and stopped by ``workload.py``.  GPU sidecars always use
``cuda:0``; the parent narrows ``CUDA_VISIBLE_DEVICES`` to the target rank's
physical device before spawning this process.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import signal
import socket
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Sequence

import torch


MIB = 1024 * 1024
CASES = {
    "P1-EXT-A",
    "P1-EXT-B",
    "P1-EXT-C",
    "P3-EXT-A",
    "P3-EXT-B",
    "P3-EXT-C",
}
INTENSITIES = {"quiet", "moderate", "loud"}


class GroundTruth:
    def __init__(self, path: Path, *, case: str, intensity: str, rank: int) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.case = case
        self.intensity = intensity
        self.rank = rank
        self.file = path.open("w", encoding="utf-8", buffering=1)

    def event(self, name: str, **fields: Any) -> None:
        record = {
            "event": name,
            "realtime_ns": time.time_ns(),
            "monotonic_ns": time.monotonic_ns(),
            "host": socket.gethostname(),
            "pid": os.getpid(),
            "rank": self.rank,
            "case": self.case,
            "intensity": self.intensity,
            **fields,
        }
        self.file.write(json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n")
        self.file.flush()

    def close(self) -> None:
        self.file.flush()
        self.file.close()


def publish_ready(path: Path, details: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as file:
        json.dump(
            {
                "ready": True,
                "pid": os.getpid(),
                "realtime_ns": time.time_ns(),
                "monotonic_ns": time.monotonic_ns(),
                **details,
            },
            file,
            sort_keys=True,
        )
        file.write("\n")
    os.replace(temporary, path)


def wait_or_stop(stop: threading.Event, seconds: float) -> bool:
    return stop.wait(max(0.0, seconds))


def gpu_compute_contention(
    intensity: str,
    stop: threading.Event,
    ready: Callable[[dict[str, Any]], None],
    truth: GroundTruth,
) -> dict[str, Any]:
    if not torch.cuda.is_available():
        raise RuntimeError("P1 EXT sidecars require a CUDA-compatible device")
    device = torch.device("cuda:0")
    dimensions = {"quiet": 2048, "moderate": 4096, "loud": 6144}
    sleeps = {"quiet": 0.010, "moderate": 0.002, "loud": 0.0}
    dimension = dimensions[intensity]
    a = torch.randn((dimension, dimension), device=device, dtype=torch.float16)
    b = torch.randn((dimension, dimension), device=device, dtype=torch.float16)
    result = torch.mm(a, b)
    torch.cuda.synchronize(device)
    details = {
        "resource": "gpu_compute",
        "device": "cuda:0",
        "matrix_dimension": dimension,
        "duty_sleep_sec": sleeps[intensity],
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
    }
    ready(details)
    iterations = 0
    last_report = time.monotonic()
    while not stop.is_set():
        result = torch.mm(a, b, out=result)
        iterations += 1
        if iterations % 8 == 0:
            torch.cuda.synchronize(device)
        if sleeps[intensity] and wait_or_stop(stop, sleeps[intensity]):
            break
        if time.monotonic() - last_report >= 1.0:
            truth.event("sample", iterations=iterations)
            last_report = time.monotonic()
    torch.cuda.synchronize(device)
    del result, a, b
    torch.cuda.empty_cache()
    return {"iterations": iterations}


def gpu_memory_bandwidth_contention(
    intensity: str,
    stop: threading.Event,
    ready: Callable[[dict[str, Any]], None],
    truth: GroundTruth,
) -> dict[str, Any]:
    if not torch.cuda.is_available():
        raise RuntimeError("P1 EXT sidecars require a CUDA-compatible device")
    device = torch.device("cuda:0")
    total_mb = {"quiet": 128, "moderate": 384, "loud": 768}[intensity]
    elements = total_mb * MIB // 2 // 4
    source = torch.rand(elements, device=device, dtype=torch.float32)
    destination = torch.empty_like(source)
    destination.copy_(source)
    torch.cuda.synchronize(device)
    details = {
        "resource": "gpu_memory_bandwidth",
        "device": "cuda:0",
        "working_set_mb": total_mb,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
    }
    ready(details)
    iterations = 0
    last_report = time.monotonic()
    while not stop.is_set():
        destination.copy_(source)
        source, destination = destination, source
        iterations += 1
        if iterations % 32 == 0:
            torch.cuda.synchronize(device)
        if intensity == "quiet" and wait_or_stop(stop, 0.002):
            break
        if time.monotonic() - last_report >= 1.0:
            truth.event(
                "sample",
                iterations=iterations,
                bytes_copied=iterations * elements * 4,
            )
            last_report = time.monotonic()
    torch.cuda.synchronize(device)
    del source, destination
    torch.cuda.empty_cache()
    return {"iterations": iterations, "bytes_copied": iterations * elements * 4}


def gpu_capacity_pressure(
    intensity: str,
    stop: threading.Event,
    ready: Callable[[dict[str, Any]], None],
    truth: GroundTruth,
) -> dict[str, Any]:
    if not torch.cuda.is_available():
        raise RuntimeError("P1 EXT sidecars require a CUDA-compatible device")
    device = torch.device("cuda:0")
    free_bytes, total_bytes = torch.cuda.mem_get_info(device)
    fractions = {"quiet": 0.10, "moderate": 0.25, "loud": 0.45}
    caps_mb = {"quiet": 1024, "moderate": 2048, "loud": 4096}
    safety_bytes = min(1024 * MIB, free_bytes // 4)
    desired = min(int(free_bytes * fractions[intensity]), caps_mb[intensity] * MIB)
    desired = max(0, min(desired, free_bytes - safety_bytes))
    if desired < 64 * MIB:
        raise RuntimeError(
            f"insufficient free device memory for safe pressure: free={free_bytes / MIB:.1f} MiB"
        )
    blocks: list[torch.Tensor] = []
    allocated = 0
    chunk_bytes = 64 * MIB
    while allocated < desired:
        size = min(chunk_bytes, desired - allocated)
        block = torch.empty(size, dtype=torch.uint8, device=device)
        block.zero_()
        blocks.append(block)
        allocated += size
    torch.cuda.synchronize(device)
    details = {
        "resource": "gpu_memory_capacity",
        "device": "cuda:0",
        "allocated_mb": allocated / MIB,
        "free_before_mb": free_bytes / MIB,
        "total_mb": total_bytes / MIB,
        "conditional": True,
        "condition": "training must be sensitive to reduced allocator/workspace headroom",
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
    }
    ready(details)
    while not stop.wait(1.0):
        current_free, _ = torch.cuda.mem_get_info(device)
        truth.event("sample", allocated_mb=allocated / MIB, free_mb=current_free / MIB)
    blocks.clear()
    torch.cuda.empty_cache()
    return {"allocated_mb": allocated / MIB}


def cpu_busy_worker(stop: Any) -> None:
    value = 1
    while not stop.is_set():
        for _ in range(100_000):
            value = (value * 1_664_525 + 1_013_904_223) & 0xFFFFFFFF


def host_cpu_contention(
    intensity: str,
    stop: threading.Event,
    ready: Callable[[dict[str, Any]], None],
    truth: GroundTruth,
) -> dict[str, Any]:
    cpu_count = os.cpu_count() or 1
    # This Pod has a large CPU allocation (roughly 224 cores). A handful of
    # busy loops is valid ground truth but leaves enough idle capacity that it
    # cannot exercise scheduler contention. Keep the loud level bounded while
    # occupying most, but never all, visible CPUs.
    workers = {
        "quiet": min(8, max(1, cpu_count // 16)),
        "moderate": min(64, max(4, cpu_count // 4)),
        "loud": min(192, max(8, cpu_count - 16)),
    }[intensity]
    child_stop = mp.Event()
    children = [
        mp.Process(target=cpu_busy_worker, args=(child_stop,), daemon=True)
        for _ in range(workers)
    ]
    for child in children:
        child.start()
    details = {
        "resource": "host_cpu",
        "worker_processes": workers,
        "cpu_count": cpu_count,
        "conditional": True,
        "condition": "workers must share CPU cores or scheduling capacity with training",
    }
    ready(details)
    while not stop.wait(1.0):
        truth.event("sample", live_workers=sum(child.is_alive() for child in children))
    child_stop.set()
    for child in children:
        child.join(timeout=2.0)
        if child.is_alive():
            child.terminate()
            child.join(timeout=1.0)
    return {"worker_processes": workers}


def host_memory_pressure(
    intensity: str,
    stop: threading.Event,
    ready: Callable[[dict[str, Any]], None],
    truth: GroundTruth,
) -> dict[str, Any]:
    requested_mb = {"quiet": 128, "moderate": 512, "loud": 1024}[intensity]
    chunks: list[bytearray] = []
    allocated_mb = 0
    while allocated_mb < requested_mb:
        size_mb = min(64, requested_mb - allocated_mb)
        chunk = bytearray(size_mb * MIB)
        for offset in range(0, len(chunk), 4096):
            chunk[offset] = 1
        chunks.append(chunk)
        allocated_mb += size_mb
    details = {
        "resource": "host_memory",
        "allocated_mb": allocated_mb,
        "conditional": True,
        "condition": "node memory pressure must be high enough to induce reclaim or swap",
    }
    ready(details)
    while not stop.wait(1.0):
        truth.event("sample", allocated_mb=allocated_mb)
    chunks.clear()
    return {"allocated_mb": allocated_mb}


def host_disk_contention(
    intensity: str,
    stop: threading.Event,
    ready: Callable[[dict[str, Any]], None],
    truth: GroundTruth,
    *,
    scratch_dir: Path,
) -> dict[str, Any]:
    scratch_dir.mkdir(parents=True, exist_ok=True)
    target_mb = {"quiet": 64, "moderate": 256, "loud": 1024}[intensity]
    target_bytes = target_mb * MIB
    path = scratch_dir / f"fail-slow-disk-sidecar-{os.getpid()}.bin"
    block = os.urandom(4 * MIB)
    written_total = 0
    offset = 0
    file = path.open("w+b", buffering=0)
    try:
        file.write(block)
        file.flush()
        os.fsync(file.fileno())
        offset = len(block)
        written_total = len(block)
        details = {
            "resource": "host_disk",
            "path": str(path),
            "working_set_mb": target_mb,
            "conditional": True,
            "condition": "scratch path must share the training data/checkpoint block device",
        }
        ready(details)
        last_report = time.monotonic()
        writes_since_sync = 0
        while not stop.is_set():
            if offset + len(block) > target_bytes:
                offset = 0
                file.seek(0)
            file.write(block)
            offset += len(block)
            written_total += len(block)
            writes_since_sync += 1
            sync_every = {"quiet": 16, "moderate": 4, "loud": 1}[intensity]
            if writes_since_sync >= sync_every:
                file.flush()
                os.fsync(file.fileno())
                writes_since_sync = 0
            if intensity == "quiet" and wait_or_stop(stop, 0.01):
                break
            if time.monotonic() - last_report >= 1.0:
                truth.event("sample", bytes_written=written_total)
                last_report = time.monotonic()
    finally:
        file.close()
        try:
            path.unlink()
        except FileNotFoundError:
            pass
    return {"bytes_written": written_total, "scratch_path": str(path)}


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=sorted(CASES), required=True)
    parser.add_argument("--intensity", choices=sorted(INTENSITIES), required=True)
    parser.add_argument("--rank", type=int, required=True)
    parser.add_argument("--ground-truth", type=Path, required=True)
    parser.add_argument("--ready-file", type=Path, required=True)
    parser.add_argument("--scratch-dir", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    truth = GroundTruth(
        args.ground_truth,
        case=args.case,
        intensity=args.intensity,
        rank=args.rank,
    )
    stop = threading.Event()

    def handle_signal(signum: int, _frame: Any) -> None:
        truth.event("signal", signal=signum)
        stop.set()

    signal.signal(signal.SIGTERM, handle_signal)
    signal.signal(signal.SIGINT, handle_signal)
    args.ready_file.unlink(missing_ok=True)
    truth.event(
        "starting",
        parent_pid=os.getppid(),
        cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES", ""),
    )

    ready_published = False

    def ready(details: dict[str, Any]) -> None:
        nonlocal ready_published
        truth.event("ready", **details)
        publish_ready(args.ready_file, details)
        ready_published = True

    try:
        if args.case == "P1-EXT-A":
            summary = gpu_compute_contention(args.intensity, stop, ready, truth)
        elif args.case == "P1-EXT-B":
            summary = gpu_memory_bandwidth_contention(args.intensity, stop, ready, truth)
        elif args.case == "P1-EXT-C":
            summary = gpu_capacity_pressure(args.intensity, stop, ready, truth)
        elif args.case == "P3-EXT-A":
            summary = host_cpu_contention(args.intensity, stop, ready, truth)
        elif args.case == "P3-EXT-B":
            summary = host_memory_pressure(args.intensity, stop, ready, truth)
        elif args.case == "P3-EXT-C":
            scratch_dir = args.scratch_dir or args.ground_truth.parent
            summary = host_disk_contention(
                args.intensity,
                stop,
                ready,
                truth,
                scratch_dir=scratch_dir,
            )
        else:  # argparse protects this branch
            raise RuntimeError(f"unsupported sidecar case: {args.case}")
        truth.event("stopped", status="ok", **summary)
        return 0
    except Exception as exc:
        truth.event(
            "error",
            status="error",
            ready_published=ready_published,
            error_type=type(exc).__name__,
            error=str(exc),
        )
        print(f"sidecar error: {exc}", file=sys.stderr, flush=True)
        return 2
    finally:
        truth.close()


if __name__ == "__main__":
    raise SystemExit(main())
