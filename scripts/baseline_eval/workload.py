#!/usr/bin/env python3
"""A self-contained DDP training workload for fail-slow injection experiments.

The workload does not import ``probing`` when ``PROBING`` is disabled, so it can
still serve as the native baseline.  An instrumented run explicitly imports the
deployed wheel and captures a frozen set of SQL views before process exit.

Examples
--------

Single GPU (or CPU when CUDA is unavailable)::

    python experiments/fail_slow/workload.py --model resnet18 --input-mode synthetic

Single-node DDP::

    torchrun --standalone --nproc-per-node=8 \
      experiments/fail_slow/workload.py --model resnet50 --amp \
      --case P1-SW-C --target-rank 3 --intensity loud

Multi-node DDP (run once per node with a different ``--node-rank``)::

    torchrun --nnodes=2 --node-rank=0 --nproc-per-node=8 \
      --master-addr=<node0> --master-port=29500 \
      experiments/fail_slow/workload.py --case P2-SW-C --target-rank 9

The step numbering used by ``--trigger-step`` and JSONL output is one-based.
"""

import argparse
import gc
import json
import multiprocessing as mp
import os
import signal
import socket
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterator, Sequence

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler


MIB = 1024 * 1024
SUPPORTED_CASES = {
    "none",
    "P1-SW-A",
    "P1-SW-B",
    "P1-SW-C",
    "P1-EXT-A",
    "P1-EXT-B",
    "P1-EXT-C",
    "P2-SW-B",
    "P2-SW-C",
    "P3-SW-A",
    "P3-SW-B",
    "P3-SW-C",
    "P3-EXT-A",
    "P3-EXT-B",
    "P3-EXT-C",
}


def conv3x3(in_channels: int, out_channels: int, stride: int = 1) -> nn.Conv2d:
    return nn.Conv2d(
        in_channels,
        out_channels,
        kernel_size=3,
        stride=stride,
        padding=1,
        bias=False,
    )


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_channels: int, channels: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = conv3x3(in_channels, channels, stride)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = conv3x3(channels, channels)
        self.bn2 = nn.BatchNorm2d(channels)
        self.relu = nn.ReLU(inplace=True)
        self.downsample: nn.Module | None = None
        if stride != 1 or in_channels != channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(channels),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample is not None:
            identity = self.downsample(identity)
        return self.relu(out + identity)


class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, in_channels: int, channels: int, stride: int = 1) -> None:
        super().__init__()
        width = channels
        self.conv1 = nn.Conv2d(in_channels, width, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(width)
        self.conv2 = conv3x3(width, width, stride)
        self.bn2 = nn.BatchNorm2d(width)
        self.conv3 = nn.Conv2d(
            width, channels * self.expansion, kernel_size=1, bias=False
        )
        self.bn3 = nn.BatchNorm2d(channels * self.expansion)
        self.relu = nn.ReLU(inplace=True)
        self.downsample: nn.Module | None = None
        if stride != 1 or in_channels != channels * self.expansion:
            self.downsample = nn.Sequential(
                nn.Conv2d(
                    in_channels,
                    channels * self.expansion,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                nn.BatchNorm2d(channels * self.expansion),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        if self.downsample is not None:
            identity = self.downsample(identity)
        return self.relu(out + identity)


class ResNet(nn.Module):
    """Minimal torchvision-compatible ResNet implementation using only torch."""

    def __init__(
        self,
        block: type[BasicBlock] | type[Bottleneck],
        layers: Sequence[int],
        *,
        base_channels: int,
        num_classes: int,
    ) -> None:
        super().__init__()
        self.in_channels = base_channels
        self.conv1 = nn.Conv2d(
            3,
            base_channels,
            kernel_size=7,
            stride=2,
            padding=3,
            bias=False,
        )
        self.bn1 = nn.BatchNorm2d(base_channels)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.layer1 = self._make_layer(block, base_channels, layers[0], stride=1)
        self.layer2 = self._make_layer(block, base_channels * 2, layers[1], stride=2)
        self.layer3 = self._make_layer(block, base_channels * 4, layers[2], stride=2)
        self.layer4 = self._make_layer(block, base_channels * 8, layers[3], stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(base_channels * 8 * block.expansion, num_classes)
        self._initialize_weights()

    def _make_layer(
        self,
        block: type[BasicBlock] | type[Bottleneck],
        channels: int,
        count: int,
        *,
        stride: int,
    ) -> nn.Sequential:
        modules: list[nn.Module] = [block(self.in_channels, channels, stride)]
        self.in_channels = channels * block.expansion
        modules.extend(block(self.in_channels, channels) for _ in range(1, count))
        return nn.Sequential(*modules)

    def _initialize_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(module, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(module.weight, 1)
                nn.init.constant_(module.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        return self.fc(torch.flatten(x, 1))


def make_model(name: str, *, base_channels: int, num_classes: int) -> ResNet:
    if name == "resnet18":
        return ResNet(
            BasicBlock,
            (2, 2, 2, 2),
            base_channels=base_channels,
            num_classes=num_classes,
        )
    if name == "resnet50":
        return ResNet(
            Bottleneck,
            (3, 4, 6, 3),
            base_channels=base_channels,
            num_classes=num_classes,
        )
    raise ValueError(f"unsupported model: {name}")


def _safe_torch_load(path: Path) -> Any:
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:  # PyTorch < 2.0
        return torch.load(path, map_location="cpu")


class TensorFileDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """One torch-serialized uint8 image per file, intentionally exercising I/O."""

    def __init__(
        self,
        data_dir: Path,
        *,
        shared_step: Any,
        cache_case_enabled: bool,
        trigger_step: int,
        duration_steps: int,
        cache_copies: int,
    ) -> None:
        self.paths = sorted(data_dir.glob("sample-*.pt"))
        if not self.paths:
            raise RuntimeError(f"no sample-*.pt files found under {data_dir}")
        self.shared_step = shared_step
        self.cache_case_enabled = cache_case_enabled
        self.trigger_step = trigger_step
        self.duration_steps = duration_steps
        self.cache_copies = cache_copies
        # Under worker processes this cache is private to each worker, matching a
        # real worker-local decode/prefetch cache leak.
        self._worker_cache: list[torch.Tensor] = []

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        record = _safe_torch_load(self.paths[index])
        if isinstance(record, dict):
            image = record["image"]
            label = record["label"]
        else:
            image, label = record
        if not isinstance(image, torch.Tensor):
            raise TypeError(f"image in {self.paths[index]} is not a Tensor")
        label_tensor = torch.as_tensor(label, dtype=torch.long)

        step = int(self.shared_step.value)
        active = self.cache_case_enabled and (
            self.trigger_step <= step < self.trigger_step + self.duration_steps
        )
        if active:
            for _ in range(self.cache_copies):
                self._worker_cache.append(image.clone())
        elif self._worker_cache:
            self._worker_cache.clear()
            gc.collect()

        if image.dtype == torch.uint8:
            image = image.float().div_(255.0)
        else:
            image = image.float()
        return image, label_tensor


@dataclass(frozen=True)
class IntensityProfile:
    frag_total_mb: int
    frag_churn_mb: int
    dynamic_period: int
    slow_kernel_repeats: int
    comm_chunks: int
    comm_delay_ms: float
    leak_mb_per_step: int
    garbage_cycles: int
    gc_period: int
    worker_cache_copies: int
    log_payload_kb: int
    log_repeats: int
    log_period: int


INTENSITIES = {
    "quiet": IntensityProfile(64, 8, 0, 2, 2, 1.0, 1, 2_000, 8, 1, 64, 1, 8),
    "moderate": IntensityProfile(
        1024, 256, 4, 8, 8, 5.0, 4, 10_000, 4, 2, 256, 2, 4
    ),
    "loud": IntensityProfile(
        4096, 1024, 1, 24, 32, 20.0, 8, 50_000, 1, 4, 1024, 4, 1
    ),
}
INTENSITY_ALIASES = {
    "low": "quiet",
    "medium": "moderate",
    "high": "loud",
    "masked": "quiet",
}


def normalize_case(value: str) -> str:
    normalized = value.strip().upper().replace("_", "-")
    if normalized == "NONE":
        return "none"
    if normalized not in SUPPORTED_CASES:
        choices = ", ".join(sorted(SUPPORTED_CASES))
        raise argparse.ArgumentTypeError(f"unknown case {value!r}; choose one of: {choices}")
    return normalized


def normalize_intensity(value: str) -> str:
    normalized = value.strip().lower()
    normalized = INTENSITY_ALIASES.get(normalized, normalized)
    if normalized not in INTENSITIES:
        raise argparse.ArgumentTypeError(
            f"unknown intensity {value!r}; choose quiet|moderate|loud"
        )
    return normalized


class JsonlWriter:
    def __init__(self, path: Path, *, flush_steps: int) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._file = path.open("w", encoding="utf-8", buffering=1)
        self.flush_steps = max(1, flush_steps)
        self._records = 0

    def write(self, record: dict[str, Any]) -> None:
        self._file.write(json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n")
        self._records += 1
        if self._records % self.flush_steps == 0:
            self._file.flush()

    def close(self) -> None:
        self._file.flush()
        self._file.close()


class CommHookState:
    """Mutable state read by DDP's gradient bucket communication hook."""

    def __init__(self, injector: "FaultInjector", world_size: int) -> None:
        self.injector = injector
        self.world_size = world_size


def fail_slow_comm_hook(
    state: CommHookState, bucket: dist.GradBucket
) -> torch.futures.Future[torch.Tensor]:
    """AllReduce a DDP bucket, optionally fragmented or delayed.

    P2-SW-B turns one logically equivalent bucket AllReduce into sequential
    smaller AllReduces.  Every rank must make the same choice, so the target rank
    identifies the affected communicator rather than the sole participant.

    P2-SW-C delays only the selected rank before the normal AllReduce, modelling
    a progress-thread/locking delay while preserving collective ordering.
    """

    injector = state.injector
    probing_token = os.environ.get("PROBING", "0").strip().lower()
    if probing_token not in {"", "0", "false", "no", "off"}:
        # DDP invokes Python comm hooks from an autograd-engine thread. Probing
        # step coordinates are thread-local, so publish the already-known
        # ordinary iteration number in that thread before the wrapped API call.
        import probing

        probing.step(injector.current_step)
    buffer = bucket.buffer()
    if injector.case == "P2-SW-C" and injector.current_active and injector.is_target:
        time.sleep(injector.profile.comm_delay_ms / 1000.0)

    if injector.case == "P2-SW-B" and injector.current_active:
        chunks = min(injector.profile.comm_chunks, max(1, buffer.numel()))
        for part in buffer.chunk(chunks):
            dist.all_reduce(part, op=dist.ReduceOp.SUM)
    else:
        dist.all_reduce(buffer, op=dist.ReduceOp.SUM)
    buffer.div_(state.world_size)

    future: torch.futures.Future = torch.futures.Future()
    future.set_result(buffer)
    return future


class FaultInjector:
    def __init__(
        self,
        *,
        case: str,
        trigger_step: int,
        duration_steps: int,
        target_rank: int,
        rank: int,
        intensity: str,
        device: torch.device,
        num_classes: int,
        output_dir: Path,
        worker_step: Any,
        local_rank: int,
        sidecar_ready_timeout_sec: float,
        sidecar_scratch_dir: Path | None,
    ) -> None:
        self.case = case
        self.trigger_step = trigger_step
        self.duration_steps = duration_steps
        self.target_rank = target_rank
        self.rank = rank
        self.intensity_name = intensity
        self.profile = INTENSITIES[intensity]
        self.device = device
        self.num_classes = num_classes
        self.output_dir = output_dir
        self.worker_step = worker_step
        self.local_rank = local_rank
        self.sidecar_ready_timeout_sec = sidecar_ready_timeout_sec
        self.sidecar_scratch_dir = sidecar_scratch_dir
        self.is_target = target_rank == -1 or rank == target_rank
        self.current_step = 0
        self.current_active = False
        self._was_active = False
        self._fragment_blocks: list[torch.Tensor] = []
        self._python_leak: list[Any] = []
        self._slow_weight: torch.Tensor | None = None
        self._blocking_log: Any | None = None
        self._sidecar: subprocess.Popen[str] | None = None
        self._sidecar_stdout: Any | None = None
        self._sidecar_stderr: Any | None = None
        self._sidecar_ready_file: Path | None = None
        self.sidecar_pid: int | None = None

    def phase(self, step: int, warmup_steps: int) -> str:
        if step <= warmup_steps:
            return "warmup"
        if step < self.trigger_step:
            return "pre"
        if step < self.trigger_step + self.duration_steps:
            return "inject"
        return "recovery"

    def active(self, step: int) -> bool:
        return self.case != "none" and (
            self.trigger_step <= step < self.trigger_step + self.duration_steps
        )

    def begin_step(self, step: int) -> None:
        self.current_step = step
        self.worker_step.value = step
        self.current_active = self.active(step)
        just_started = self.current_active and not self._was_active

        if not self.current_active or not self.is_target:
            self._was_active = self.current_active
            return
        if self.case in {
            "P1-EXT-A",
            "P1-EXT-B",
            "P1-EXT-C",
            "P3-EXT-A",
            "P3-EXT-B",
            "P3-EXT-C",
        }:
            if just_started:
                self._start_sidecar()
        elif self.case == "P1-SW-A":
            self._allocator_fragmentation(just_started)
        elif self.case == "P3-SW-A":
            self._object_leak_and_gc(step)
        elif self.case == "P3-SW-C":
            self._gil_and_log_block(step)
        self._was_active = self.current_active

    def input_shape(self, base_size: int) -> tuple[int, int]:
        if self.case != "P1-SW-B" or not self.current_active or not self.is_target:
            return base_size, base_size
        offset = self.current_step - self.trigger_step
        period = self.profile.dynamic_period
        if offset != 0 and (period == 0 or offset % period != 0):
            return base_size, base_size
        # Preserve approximately the same number of pixels while changing the
        # convolution shape.  The first occurrence can trigger cuDNN autotune.
        if self.intensity_name == "quiet":
            return max(16, base_size * 3 // 4), max(16, base_size * 4 // 3)
        if self.intensity_name == "moderate":
            return max(16, base_size // 2), base_size * 2
        return max(16, base_size // 4), base_size * 4

    def after_forward(self, output: torch.Tensor) -> torch.Tensor:
        if self.case != "P1-SW-C" or not self.current_active or not self.is_target:
            return output
        if self._slow_weight is None or self._slow_weight.device != output.device:
            generator = torch.Generator(device=output.device)
            generator.manual_seed(17)
            weight = torch.randn(
                self.num_classes,
                self.num_classes,
                generator=generator,
                device=output.device,
                dtype=torch.float32,
            )
            self._slow_weight = weight.mul_(1.0 / max(1, self.num_classes))
        junk = output.float()
        for _ in range(self.profile.slow_kernel_repeats):
            junk = torch.tanh(junk @ self._slow_weight)
        # Exact logical output is retained.  Keeping a zero-weight dependency in
        # the graph also exercises the slower backward path.
        return output + junk.to(output.dtype) * 0.0

    def finish_step(self, step: int) -> None:
        is_last = self.case != "none" and step == (
            self.trigger_step + self.duration_steps - 1
        )
        if is_last:
            self.cleanup()
            self.current_active = False
            self._was_active = False

    def _allocator_fragmentation(self, just_started: bool) -> None:
        if just_started:
            total_bytes = self.profile.frag_total_mb * MIB
            sizes_mb = (1, 7, 2, 13, 3, 19)
            allocated = 0
            blocks: list[torch.Tensor] = []
            index = 0
            while allocated < total_bytes:
                size = min(sizes_mb[index % len(sizes_mb)] * MIB, total_bytes - allocated)
                blocks.append(torch.empty(size, dtype=torch.uint8, device=self.device))
                allocated += size
                index += 1
            # Free alternating holes and retain the others.
            self._fragment_blocks = [block for i, block in enumerate(blocks) if i % 2]
            del blocks

        churn_bytes = self.profile.frag_churn_mb * MIB
        churn: list[torch.Tensor] = []
        allocated = 0
        sizes_mb = (5, 11, 3, 17)
        index = 0
        while allocated < churn_bytes:
            size = min(sizes_mb[index % len(sizes_mb)] * MIB, churn_bytes - allocated)
            churn.append(torch.empty(size, dtype=torch.uint8, device=self.device))
            allocated += size
            index += 1
        del churn

    def _object_leak_and_gc(self, step: int) -> None:
        self._python_leak.append(bytearray(self.profile.leak_mb_per_step * MIB))
        for _ in range(self.profile.garbage_cycles):
            cycle: list[Any] = []
            cycle.append(cycle)
        offset = step - self.trigger_step
        if offset % self.profile.gc_period == 0:
            gc.collect()

    def _gil_and_log_block(self, step: int) -> None:
        offset = step - self.trigger_step
        if offset % self.profile.log_period != 0:
            return
        payload = "x" * (self.profile.log_payload_kb * 1024)
        encoded = ""
        for repeat in range(self.profile.log_repeats):
            encoded = json.dumps(
                {"step": step, "repeat": repeat, "payload": payload},
                separators=(",", ":"),
            )
        if self._blocking_log is None:
            path = self.output_dir / f"blocking-log-rank-{self.rank:05d}.jsonl"
            self._blocking_log = path.open("w", encoding="utf-8")
        self._blocking_log.write(encoded + "\n")
        self._blocking_log.flush()
        os.fsync(self._blocking_log.fileno())

    def cleanup(self) -> None:
        self._stop_sidecar()
        self._fragment_blocks.clear()
        self._python_leak.clear()
        self._slow_weight = None
        gc.collect()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        if self._blocking_log is not None:
            self._blocking_log.flush()
            self._blocking_log.close()
            self._blocking_log = None

    def _start_sidecar(self) -> None:
        if self._sidecar is not None:
            return
        sidecar_path = Path(__file__).resolve().with_name("sidecar.py")
        if not sidecar_path.is_file():
            raise RuntimeError(f"sidecar helper not found: {sidecar_path}")

        stem = f"sidecar-{self.case}-rank-{self.rank:05d}"
        ground_truth = self.output_dir / f"{stem}.jsonl"
        ready_file = self.output_dir / f"{stem}.ready.json"
        stdout_path = self.output_dir / f"{stem}.stdout.log"
        stderr_path = self.output_dir / f"{stem}.stderr.log"
        ready_file.unlink(missing_ok=True)
        env = os.environ.copy()
        if self.case.startswith("P1-"):
            visible = env.get("CUDA_VISIBLE_DEVICES", "").strip()
            if visible:
                devices = [part.strip() for part in visible.split(",") if part.strip()]
                if len(devices) == 1:
                    selected_device = devices[0]
                elif self.local_rank < len(devices):
                    selected_device = devices[self.local_rank]
                else:
                    raise RuntimeError(
                        f"LOCAL_RANK={self.local_rank} is outside CUDA_VISIBLE_DEVICES={visible!r}"
                    )
                env["CUDA_VISIBLE_DEVICES"] = selected_device
            else:
                env["CUDA_VISIBLE_DEVICES"] = str(self.local_rank)
            # The child sees exactly one selected device and therefore always
            # uses cuda:0, including on CUDA-compatible MetaX runtimes.
            env["LOCAL_RANK"] = "0"

        command = [
            sys.executable,
            str(sidecar_path),
            "--case",
            self.case,
            "--intensity",
            self.intensity_name,
            "--rank",
            str(self.rank),
            "--ground-truth",
            str(ground_truth),
            "--ready-file",
            str(ready_file),
        ]
        if self.sidecar_scratch_dir is not None:
            command.extend(["--scratch-dir", str(self.sidecar_scratch_dir)])

        self._sidecar_stdout = stdout_path.open("w", encoding="utf-8")
        self._sidecar_stderr = stderr_path.open("w", encoding="utf-8")
        self._sidecar = subprocess.Popen(
            command,
            env=env,
            stdout=self._sidecar_stdout,
            stderr=self._sidecar_stderr,
            text=True,
            start_new_session=True,
        )
        self.sidecar_pid = self._sidecar.pid
        self._sidecar_ready_file = ready_file

        deadline = time.monotonic() + self.sidecar_ready_timeout_sec
        while time.monotonic() < deadline:
            return_code = self._sidecar.poll()
            if return_code is not None:
                self._stop_sidecar()
                raise RuntimeError(
                    f"{self.case} sidecar exited before ready with code {return_code}; "
                    f"see {stderr_path}"
                )
            if ready_file.is_file():
                return
            time.sleep(0.05)
        self._stop_sidecar()
        raise RuntimeError(
            f"{self.case} sidecar did not become ready within "
            f"{self.sidecar_ready_timeout_sec:.1f}s"
        )

    def _stop_sidecar(self) -> None:
        process = self._sidecar
        if process is not None:
            if process.poll() is None:
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    process.wait(timeout=10.0)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    process.wait(timeout=5.0)
            self._sidecar = None
        for stream_name in ("_sidecar_stdout", "_sidecar_stderr"):
            stream = getattr(self, stream_name)
            if stream is not None:
                stream.flush()
                stream.close()
                setattr(self, stream_name, None)
        self.sidecar_pid = None


class BatchProvider:
    def __init__(
        self,
        args: argparse.Namespace,
        *,
        rank: int,
        world_size: int,
        device: torch.device,
        injector: FaultInjector,
        dataset: TensorFileDataset | None,
    ) -> None:
        self.args = args
        self.rank = rank
        self.world_size = world_size
        self.device = device
        self.injector = injector
        self.dataset = dataset
        self._synthetic: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}
        self._epoch = 0
        self.sampler: DistributedSampler[Any] | None = None
        self.loader: DataLoader[Any] | None = None
        self.iterator: Iterator[Any] | None = None

        if args.input_mode == "file":
            if dataset is None:
                raise RuntimeError("file input mode requires a dataset")
            if world_size > 1:
                self.sampler = DistributedSampler(
                    dataset,
                    num_replicas=world_size,
                    rank=rank,
                    shuffle=True,
                    seed=args.seed,
                    drop_last=True,
                )
            loader_kwargs: dict[str, Any] = {}
            if args.workers > 0:
                loader_kwargs["prefetch_factor"] = args.prefetch_factor
                loader_kwargs["persistent_workers"] = True
            self.loader = DataLoader(
                dataset,
                batch_size=args.batch_size,
                sampler=self.sampler,
                shuffle=self.sampler is None,
                num_workers=args.workers,
                pin_memory=device.type == "cuda",
                drop_last=True,
                **loader_kwargs,
            )
            self.iterator = iter(self.loader)

    def _synthetic_batch(self, shape: tuple[int, int]) -> tuple[torch.Tensor, torch.Tensor]:
        if shape not in self._synthetic:
            height, width = shape
            generator = torch.Generator(device=self.device)
            generator.manual_seed(self.args.seed + self.rank * 1009 + height * 17 + width)
            images = torch.randn(
                self.args.batch_size,
                3,
                height,
                width,
                generator=generator,
                device=self.device,
            )
            labels = torch.randint(
                0,
                self.args.num_classes,
                (self.args.batch_size,),
                generator=generator,
                device=self.device,
            )
            self._synthetic[shape] = images, labels
        return self._synthetic[shape]

    def next(self, shape: tuple[int, int]) -> tuple[torch.Tensor, torch.Tensor, float, float]:
        data_started = time.perf_counter_ns()
        if self.args.input_mode == "synthetic":
            images, labels = self._synthetic_batch(shape)
            data_ms = (time.perf_counter_ns() - data_started) / 1e6
            return images, labels, data_ms, 0.0

        assert self.loader is not None and self.iterator is not None
        try:
            images, labels = next(self.iterator)
        except StopIteration:
            self._epoch += 1
            if self.sampler is not None:
                self.sampler.set_epoch(self._epoch)
            self.iterator = iter(self.loader)
            images, labels = next(self.iterator)
        data_ms = (time.perf_counter_ns() - data_started) / 1e6

        h2d_started = time.perf_counter_ns()
        images = images.to(self.device, non_blocking=self.device.type == "cuda")
        labels = labels.to(self.device, non_blocking=self.device.type == "cuda")
        h2d_ms = (time.perf_counter_ns() - h2d_started) / 1e6
        if tuple(images.shape[-2:]) != shape:
            images = F.interpolate(images, size=shape, mode="bilinear", align_corners=False)
        return images, labels, data_ms, h2d_ms


@dataclass
class DistributedContext:
    rank: int
    local_rank: int
    world_size: int
    device: torch.device
    backend: str
    initialized_here: bool


def initialize_distributed(args: argparse.Namespace) -> DistributedContext:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    cuda = torch.cuda.is_available() and not args.cpu
    device = torch.device(f"cuda:{local_rank}" if cuda else "cpu")
    if cuda:
        torch.cuda.set_device(device)

    backend = args.backend
    if backend == "auto":
        backend = "nccl" if cuda else "gloo"
    initialized_here = False
    if world_size > 1 and not dist.is_initialized():
        dist.init_process_group(backend=backend, init_method="env://")
        initialized_here = True
    return DistributedContext(
        rank=rank,
        local_rank=local_rank,
        world_size=world_size,
        device=device,
        backend=backend,
        initialized_here=initialized_here,
    )


def generate_file_dataset(
    data_dir: Path,
    *,
    samples: int,
    image_size: int,
    num_classes: int,
    seed: int,
) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    existing = list(data_dir.glob("sample-*.pt"))
    if len(existing) >= samples:
        return
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    for index in range(samples):
        path = data_dir / f"sample-{index:06d}.pt"
        if path.exists():
            continue
        image = torch.randint(
            0,
            256,
            (3, image_size, image_size),
            generator=generator,
            dtype=torch.uint8,
        )
        label = int(torch.randint(0, num_classes, (), generator=generator).item())
        torch.save({"image": image, "label": label}, path)


def make_grad_scaler(enabled: bool) -> Any:
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        try:
            return torch.amp.GradScaler("cuda", enabled=enabled)
        except TypeError:
            pass
    return torch.cuda.amp.GradScaler(enabled=enabled)


def memory_metrics(device: torch.device) -> dict[str, float]:
    if device.type != "cuda":
        return {
            "memory_allocated_mb": 0.0,
            "memory_reserved_mb": 0.0,
            "memory_max_allocated_mb": 0.0,
        }
    return {
        "memory_allocated_mb": torch.cuda.memory_allocated(device) / MIB,
        "memory_reserved_mb": torch.cuda.memory_reserved(device) / MIB,
        "memory_max_allocated_mb": torch.cuda.max_memory_allocated(device) / MIB,
    }


def cuda_phase_events() -> tuple[torch.cuda.Event, ...]:
    return tuple(torch.cuda.Event(enable_timing=True) for _ in range(6))


def run(args: argparse.Namespace) -> int:
    ctx = initialize_distributed(args)
    rank, world_size, device = ctx.rank, ctx.world_size, ctx.device
    probing_module: Any | None = None
    probing_token = os.environ.get("PROBING", "0").strip().lower()
    if probing_token not in {"", "0", "false", "no", "off"}:
        import probing

        probing_module = probing
    torch.manual_seed(args.seed + rank)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed + rank)
        torch.backends.cudnn.benchmark = args.cudnn_benchmark

    if args.target_rank >= world_size and args.target_rank != -1:
        raise ValueError(
            f"target rank {args.target_rank} is outside world_size={world_size}"
        )
    if args.case.startswith("P2-") and world_size < 2:
        raise ValueError(f"{args.case} requires torchrun with WORLD_SIZE >= 2")
    if args.case == "P3-SW-B" and args.input_mode != "file":
        raise ValueError("P3-SW-B requires --input-mode file")

    trigger_step = args.trigger_step
    if trigger_step <= 0:
        trigger_step = args.warmup_steps + args.pre_steps + 1
    if trigger_step <= args.warmup_steps:
        raise ValueError("trigger step must be after the warmup interval")
    default_total = trigger_step + args.duration_steps + args.recovery_steps - 1
    total_steps = args.steps if args.steps > 0 else default_total
    if total_steps < trigger_step + args.duration_steps - 1:
        raise ValueError("--steps ends before the requested injection duration")

    run_id = args.run_id or time.strftime("%Y%m%d-%H%M%S")
    if world_size > 1:
        # All ranks must agree even when startup straddles a wall-clock second.
        # Object broadcast is setup-only and is outside the measured interval.
        run_id_holder = [run_id if rank == 0 else ""]
        dist.broadcast_object_list(run_id_holder, src=0)
        run_id = str(run_id_holder[0])
    output_dir = Path(args.output_dir).expanduser().resolve() / run_id
    output_dir.mkdir(parents=True, exist_ok=True)
    writer = JsonlWriter(
        output_dir / f"rank-{rank:05d}.jsonl", flush_steps=args.log_flush_steps
    )
    worker_step = mp.Value("q", 0, lock=False)
    injector = FaultInjector(
        case=args.case,
        trigger_step=trigger_step,
        duration_steps=args.duration_steps,
        target_rank=args.target_rank,
        rank=rank,
        intensity=args.intensity,
        device=device,
        num_classes=args.num_classes,
        output_dir=output_dir,
        worker_step=worker_step,
        local_rank=ctx.local_rank,
        sidecar_ready_timeout_sec=args.sidecar_ready_timeout_sec,
        sidecar_scratch_dir=(
            Path(args.sidecar_scratch_dir).expanduser().resolve()
            if args.sidecar_scratch_dir
            else None
        ),
    )

    dataset: TensorFileDataset | None = None
    if args.input_mode == "file":
        data_dir = Path(args.data_dir).expanduser().resolve()
        if args.generate_file_data and rank == 0:
            generate_file_dataset(
                data_dir,
                samples=args.file_samples,
                image_size=args.image_size,
                num_classes=args.num_classes,
                seed=args.seed,
            )
        if world_size > 1:
            dist.barrier()
        dataset = TensorFileDataset(
            data_dir,
            shared_step=worker_step,
            cache_case_enabled=args.case == "P3-SW-B" and injector.is_target,
            trigger_step=trigger_step,
            duration_steps=args.duration_steps,
            cache_copies=injector.profile.worker_cache_copies,
        )

    model = make_model(
        args.model,
        base_channels=args.base_channels,
        num_classes=args.num_classes,
    ).to(device)
    if world_size > 1:
        ddp_kwargs: dict[str, Any] = {"bucket_cap_mb": args.bucket_cap_mb}
        if device.type == "cuda":
            ddp_kwargs.update(device_ids=[ctx.local_rank], output_device=ctx.local_rank)
        model = DDP(model, **ddp_kwargs)
        if args.ddp_python_comm_hook or args.case in {"P2-SW-B", "P2-SW-C"}:
            model.register_comm_hook(
                CommHookState(injector, world_size), fail_slow_comm_hook
            )

    criterion = nn.CrossEntropyLoss().to(device)
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=args.lr,
        momentum=args.momentum,
        weight_decay=args.weight_decay,
    )
    amp_enabled = args.amp and device.type == "cuda"
    scaler = make_grad_scaler(amp_enabled)
    provider = BatchProvider(
        args,
        rank=rank,
        world_size=world_size,
        device=device,
        injector=injector,
        dataset=dataset,
    )

    config = {
        **vars(args),
        "case": args.case,
        "intensity": args.intensity,
        "trigger_step": trigger_step,
        "total_steps": total_steps,
        "run_id": run_id,
        "host": socket.gethostname(),
        "world_size": world_size,
        "backend": ctx.backend,
        "device": str(device),
        "torch_version": torch.__version__,
        "intensity_profile": asdict(injector.profile),
    }
    if rank == 0:
        with (output_dir / "config.json").open("w", encoding="utf-8") as file:
            json.dump(config, file, indent=2, sort_keys=True, default=str)
            file.write("\n")
        print(
            f"run_id={run_id} world={world_size} backend={ctx.backend} device={device} "
            f"case={args.case} target={args.target_rank} intensity={args.intensity} "
            f"steps={total_steps} output={output_dir}",
            flush=True,
        )

    writer.write(
        {
            "record_type": "run_start",
            "realtime_ns": time.time_ns(),
            "monotonic_ns": time.monotonic_ns(),
            "host": socket.gethostname(),
            "rank": rank,
            "local_rank": ctx.local_rank,
            "world_size": world_size,
            "case": args.case,
            "target_rank": args.target_rank,
            "is_target": injector.is_target,
        }
    )

    previous_active = False
    model.train()
    try:
        for step in range(1, total_steps + 1):
            wall_started = time.perf_counter_ns()
            if probing_module is not None:
                # Generic DDP has no framework-specific global-iteration hook
                # (unlike Megatron). Publish the ordinary training coordinate
                # before forward/backward so collective rows remain queryable by
                # step; this carries no fault label or injection-window knowledge.
                probing_module.step(step)
            injector.begin_step(step)
            phase = injector.phase(step, args.warmup_steps)
            active = injector.active(step)
            if active != previous_active:
                writer.write(
                    {
                        "record_type": "injection_start" if active else "injection_stop",
                        "realtime_ns": time.time_ns(),
                        "monotonic_ns": time.monotonic_ns(),
                        "host": socket.gethostname(),
                        "rank": rank,
                        "step": step,
                        "case": args.case,
                        "target_rank": args.target_rank,
                        "is_target": injector.is_target,
                    }
                )
            previous_active = active

            shape = injector.input_shape(args.image_size)
            images, labels, data_ms, h2d_ms = provider.next(shape)
            optimizer.zero_grad(set_to_none=True)

            if device.type == "cuda":
                fwd_start, fwd_end, bwd_start, bwd_end, opt_start, opt_end = (
                    cuda_phase_events()
                )
                fwd_start.record()
                with torch.autocast(
                    device_type="cuda", dtype=torch.float16, enabled=amp_enabled
                ):
                    output = model(images)
                    output = injector.after_forward(output)
                    loss = criterion(output, labels)
                fwd_end.record()
                bwd_start.record()
                scaler.scale(loss).backward()
                bwd_end.record()
                opt_start.record()
                scaler.step(optimizer)
                scaler.update()
                opt_end.record()
                opt_end.synchronize()
                fwd_ms = fwd_start.elapsed_time(fwd_end)
                bwd_ms = bwd_start.elapsed_time(bwd_end)
                optim_ms = opt_start.elapsed_time(opt_end)
            else:
                phase_started = time.perf_counter_ns()
                output = model(images)
                output = injector.after_forward(output)
                loss = criterion(output, labels)
                fwd_ms = (time.perf_counter_ns() - phase_started) / 1e6
                phase_started = time.perf_counter_ns()
                loss.backward()
                bwd_ms = (time.perf_counter_ns() - phase_started) / 1e6
                phase_started = time.perf_counter_ns()
                optimizer.step()
                optim_ms = (time.perf_counter_ns() - phase_started) / 1e6

            loss_value = float(loss.detach().item())
            wall_ms = (time.perf_counter_ns() - wall_started) / 1e6
            throughput = (
                args.batch_size * world_size / (wall_ms / 1000.0) if wall_ms > 0 else 0.0
            )
            record: dict[str, Any] = {
                "record_type": "step",
                "realtime_ns": time.time_ns(),
                "monotonic_ns": time.monotonic_ns(),
                "host": socket.gethostname(),
                "rank": rank,
                "local_rank": ctx.local_rank,
                "world_size": world_size,
                "step": step,
                "phase": phase,
                "case": args.case,
                "intensity": args.intensity,
                "target_rank": args.target_rank,
                "is_target": injector.is_target,
                "injection_active": active,
                "sidecar_pid": injector.sidecar_pid,
                "input_height": shape[0],
                "input_width": shape[1],
                "batch_size_per_rank": args.batch_size,
                "data_ms": data_ms,
                "h2d_enqueue_ms": h2d_ms,
                "forward_ms": fwd_ms,
                "backward_ms": bwd_ms,
                "optimizer_ms": optim_ms,
                "step_wall_ms": wall_ms,
                "throughput_samples_s": throughput,
                "loss": loss_value,
                **memory_metrics(device),
            }
            writer.write(record)
            if rank == 0 and (step == 1 or step % args.print_every == 0):
                print(
                    f"step={step}/{total_steps} phase={phase} wall={wall_ms:.2f}ms "
                    f"fwd={fwd_ms:.2f}ms bwd={bwd_ms:.2f}ms "
                    f"throughput={throughput:.1f} samples/s loss={loss_value:.4f}",
                    flush=True,
                )
            injector.finish_step(step)

        if world_size > 1:
            dist.barrier()
        if probing_module is not None:
            # Give the default deferred TorchProbe drain a short opportunity to
            # publish the final sampled step before querying the mmap tables.
            time.sleep(args.probing_drain_wait_sec)
            from probing_capture import capture

            capture(
                probing_module,
                output_dir / f"probing-local-rank-{rank:05d}.json",
                rank=rank,
                world_size=world_size,
            )
            if world_size > 1:
                dist.barrier()
            if rank == 0:
                capture(
                    probing_module,
                    output_dir / "probing-global-rank-00000.json",
                    rank=rank,
                    world_size=world_size,
                    global_queries=True,
                )
            if world_size > 1:
                dist.barrier()
        writer.write(
            {
                "record_type": "run_end",
                "realtime_ns": time.time_ns(),
                "monotonic_ns": time.monotonic_ns(),
                "host": socket.gethostname(),
                "rank": rank,
                "step": total_steps,
                "status": "ok",
            }
        )
    finally:
        injector.cleanup()
        writer.close()
        if ctx.initialized_here and dist.is_initialized():
            dist.destroy_process_group()
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=normalize_case, default="none")
    parser.add_argument("--trigger-step", type=int, default=0, help="one-based; 0=after pre")
    parser.add_argument("--duration-steps", type=int, default=30)
    parser.add_argument("--target-rank", type=int, default=0, help="-1 targets all ranks")
    parser.add_argument("--intensity", type=normalize_intensity, default="moderate")
    parser.add_argument("--warmup-steps", type=int, default=10)
    parser.add_argument("--pre-steps", type=int, default=30)
    parser.add_argument("--recovery-steps", type=int, default=30)
    parser.add_argument("--steps", type=int, default=0, help="0=derive from phase lengths")

    parser.add_argument("--model", choices=("resnet18", "resnet50"), default="resnet50")
    parser.add_argument("--base-channels", type=int, default=64)
    parser.add_argument("--num-classes", type=int, default=1000)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=32, help="per-rank batch size")
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--cudnn-benchmark", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--bucket-cap-mb", type=float, default=25.0)
    parser.add_argument(
        "--ddp-python-comm-hook",
        action="store_true",
        help="route DDP buckets through torch.distributed so Probing can observe them",
    )
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--cpu", action="store_true", help="force CPU even if CUDA exists")
    parser.add_argument(
        "--backend",
        default="auto",
        help="torch.distributed backend; auto selects nccl on CUDA and gloo on CPU",
    )

    parser.add_argument("--input-mode", choices=("synthetic", "file"), default="synthetic")
    parser.add_argument("--data-dir", default="/tmp/fail_slow_tensor_data")
    parser.add_argument("--generate-file-data", action="store_true")
    parser.add_argument("--file-samples", type=int, default=2048)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--prefetch-factor", type=int, default=1)

    parser.add_argument(
        "--sidecar-ready-timeout-sec",
        type=float,
        default=30.0,
        help="maximum startup wait for EXT sidecars",
    )
    parser.add_argument(
        "--sidecar-scratch-dir",
        default="",
        help="local block-device directory for P3-EXT-C (default: output run directory)",
    )

    parser.add_argument("--output-dir", default="/tmp/fail_slow_results")
    parser.add_argument("--run-id", default="")
    parser.add_argument("--log-flush-steps", type=int, default=10)
    parser.add_argument("--print-every", type=int, default=10)
    parser.add_argument(
        "--probing-drain-wait-sec",
        type=float,
        default=1.0,
        help="wait before the end-of-run Probing SQL snapshot",
    )
    return parser


def validate_args(args: argparse.Namespace) -> None:
    positive = {
        "duration_steps": args.duration_steps,
        "recovery_steps": args.recovery_steps,
        "batch_size": args.batch_size,
        "base_channels": args.base_channels,
        "num_classes": args.num_classes,
        "image_size": args.image_size,
        "file_samples": args.file_samples,
        "print_every": args.print_every,
    }
    for name, value in positive.items():
        if value <= 0:
            raise ValueError(f"--{name.replace('_', '-')} must be positive")
    if args.warmup_steps < 0 or args.pre_steps < 0 or args.workers < 0:
        raise ValueError("warmup/pre/workers must be non-negative")
    if args.sidecar_ready_timeout_sec <= 0:
        raise ValueError("--sidecar-ready-timeout-sec must be positive")
    if args.probing_drain_wait_sec < 0:
        raise ValueError("--probing-drain-wait-sec must be non-negative")
    if args.image_size < 32:
        raise ValueError("--image-size must be >= 32 for the ResNet downsampling path")


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        validate_args(args)
        return run(args)
    except (RuntimeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
