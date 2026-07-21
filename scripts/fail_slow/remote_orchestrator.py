#!/usr/bin/env python3
"""Run a small fail-slow experiment across pre-provisioned MetaX worker Pods.

This is deliberately not a scheduler client.  It reaches the already-created
worker Pods through ``ssh -J PJlab-muxi``, deploys an identical bundle to each
Pod-local filesystem, starts one torchrun agent per node, polls Pod-local status
files, and copies the results back to the workstation.

Safety is biased toward experiments on a shared cluster:

* dry-run is the default; no SSH command is executed without ``--execute``;
* preflight rejects a Pod if mx-smi reports any GPU process;
* one to three distinct worker Pods are accepted;
* every invocation gets a UUID-derived rendezvous port and remote directory;
* no Slurm, kubectl, or shared filesystem is assumed.

Example (prints the plan only)::

    python experiments/fail_slow/remote_orchestrator.py \
      --case-id sw-loud-delay --nodes 2 \
      --bundle experiments/fail_slow/bundle \
      --entrypoint train_case.py -- --inject-rank 1

Add ``--execute`` only after inspecting the printed plan.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import dataclasses
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shlex
import subprocess
import sys
import time
import uuid
from typing import Callable, Iterable, Sequence, TypeVar


JUMP_HOST = "PJlab-muxi"
WORKER_DOMAIN = "muxi-test-1"
REMOTE_PYTHON = "/opt/conda/bin/python"
REMOTE_TORCHRUN = "/opt/conda/bin/torchrun"
REMOTE_MX_SMI = "/opt/mxdriver/bin/mx-smi"
DEFAULT_REMOTE_BASE = "/tmp/probing-fail-slow"
DEFAULT_LOCAL_RESULTS = Path("experiments/fail_slow/results")

SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
ENV_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


class OrchestratorError(RuntimeError):
    """Expected orchestration failure with a user-actionable message."""


@dataclasses.dataclass(frozen=True)
class Node:
    rank: int
    worker_index: int

    @property
    def host(self) -> str:
        return f"muxi-test-1-worker-{self.worker_index}.{WORKER_DOMAIN}"


@dataclasses.dataclass(frozen=True)
class Status:
    state: str
    exit_code: int | None = None

    @property
    def terminal(self) -> bool:
        return self.state in {"DONE", "LOST"}


def _shell_display(argv: Sequence[str]) -> str:
    return shlex.join(str(arg) for arg in argv)


class Remote:
    """Thin SSH transport. Mutating methods refuse to run in dry-run mode."""

    def __init__(self, execute: bool, connect_timeout: int) -> None:
        self.execute = execute
        self.connect_timeout = connect_timeout

    def ssh_base(self, host: str) -> list[str]:
        return [
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            f"ConnectTimeout={self.connect_timeout}",
            "-o",
            "StrictHostKeyChecking=no",
            "-o",
            "UserKnownHostsFile=/dev/null",
            "-J",
            JUMP_HOST,
            f"root@{host}",
        ]

    def script(
        self,
        host: str,
        script: str,
        args: Sequence[str] = (),
        *,
        capture: bool = False,
    ) -> subprocess.CompletedProcess[str]:
        # OpenSSH concatenates command argv into one remote shell command. Quote
        # it ourselves so case arguments and environment values remain atomic.
        remote_command = shlex.join(["bash", "-s", "--", *map(str, args)])
        argv = self.ssh_base(host) + [remote_command]
        if not self.execute:
            print(f"$ {_shell_display(argv)}")
            for line in script.rstrip().splitlines():
                print(f"    {line}")
            return subprocess.CompletedProcess(argv, 0, "", "")
        result = subprocess.run(
            argv,
            input=script,
            text=True,
            capture_output=capture,
            check=False,
        )
        if result.returncode:
            detail = (result.stderr or result.stdout or "no output").strip()
            raise OrchestratorError(
                f"remote command failed on {host} (rc={result.returncode}): {detail}"
            )
        return result

    def deploy(self, host: str, bundle: Path, remote_dir: str) -> None:
        prepare = r'''set -eu
target=$1
if [ -e "$target" ]; then
    echo "refusing to overwrite existing run directory: $target" >&2
    exit 73
fi
mkdir -p -- "$target"
'''
        self.script(host, prepare, [remote_dir])
        tar_argv = [
            "tar",
            "-C",
            str(bundle),
            "--exclude=./results",
            "--exclude=./__pycache__",
            "--exclude=*.pyc",
            "-czf",
            "-",
            ".",
        ]
        remote_argv = self.ssh_base(host) + [
            shlex.join(["tar", "-C", remote_dir, "-xzf", "-"])
        ]
        if not self.execute:
            print(f"$ {_shell_display(tar_argv)} | {_shell_display(remote_argv)}")
            return

        producer = subprocess.Popen(tar_argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        assert producer.stdout is not None
        consumer = subprocess.run(
            remote_argv,
            stdin=producer.stdout,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
        producer.stdout.close()
        producer_stderr = producer.stderr.read() if producer.stderr else b""
        producer_rc = producer.wait()
        if producer_rc or consumer.returncode:
            detail = (producer_stderr + consumer.stderr).decode(errors="replace").strip()
            raise OrchestratorError(
                f"bundle deployment failed on {host} "
                f"(tar={producer_rc}, ssh={consumer.returncode}): {detail}"
            )

    def deploy_wheel(self, host: str, wheel: Path, remote_dir: str) -> None:
        argv = [
            "scp",
            "-o",
            "BatchMode=yes",
            "-o",
            f"ConnectTimeout={self.connect_timeout}",
            "-o",
            "StrictHostKeyChecking=no",
            "-o",
            "UserKnownHostsFile=/dev/null",
            "-o",
            f"ProxyJump={JUMP_HOST}",
            str(wheel),
            f"root@{host}:{remote_dir}/{wheel.name}",
        ]
        if not self.execute:
            print(f"$ {_shell_display(argv)}")
            return
        result = subprocess.run(argv, capture_output=True, check=False)
        if result.returncode:
            detail = (result.stderr or result.stdout).decode(errors="replace").strip()
            raise OrchestratorError(
                f"wheel deployment failed on {host} (rc={result.returncode}): {detail}"
            )

    def pull_results(self, host: str, remote_dir: str, destination: Path) -> None:
        remote_results = str(PurePosixPath(remote_dir) / "results")
        remote_argv = self.ssh_base(host) + [
            shlex.join(["tar", "-C", remote_results, "-czf", "-", "."])
        ]
        local_argv = ["tar", "-C", str(destination), "-xzf", "-"]
        if not self.execute:
            print(f"$ {_shell_display(remote_argv)} | {_shell_display(local_argv)}")
            return

        destination.mkdir(parents=True, exist_ok=True)
        producer = subprocess.Popen(remote_argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        assert producer.stdout is not None
        consumer = subprocess.run(
            local_argv,
            stdin=producer.stdout,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
        producer.stdout.close()
        producer_stderr = producer.stderr.read() if producer.stderr else b""
        producer_rc = producer.wait()
        if producer_rc or consumer.returncode:
            detail = (producer_stderr + consumer.stderr).decode(errors="replace").strip()
            raise OrchestratorError(
                f"result collection failed on {host} "
                f"(ssh={producer_rc}, tar={consumer.returncode}): {detail}"
            )


PREFLIGHT_SCRIPT = rf'''set -eu
test -x {REMOTE_MX_SMI}
test -x {REMOTE_PYTHON}
test -x {REMOTE_TORCHRUN}
command -v tar >/dev/null
command -v setsid >/dev/null
{REMOTE_MX_SMI} -L
process_output=$({REMOTE_MX_SMI} --show-process 2>&1)
printf '%s\n' "$process_output"
if printf '%s\n' "$process_output" | grep -qi 'no process found'; then
    printf '%s\n' 'PREFLIGHT_GPU_BUSY=0'
else
    printf '%s\n' 'PREFLIGHT_GPU_BUSY=1'
fi
'''


LAUNCH_SCRIPT = r'''set -eu
target=$1
node_rank=$2
nnodes=$3
nproc=$4
master_addr=$5
master_port=$6
devices=$7
entrypoint=$8
env_count=$9
shift 9

results="$target/results"
mkdir -p -- "$results"
if [ -e "$results/node-${node_rank}.pid" ]; then
    echo "node rank $node_rank was already launched" >&2
    exit 74
fi

payload='set -eu
target=$1; node_rank=$2; nnodes=$3; nproc=$4
master_addr=$5; master_port=$6; devices=$7; entrypoint=$8; env_count=$9
shift 9
i=0
while [ "$i" -lt "$env_count" ]; do
    export "$1"
    shift
    i=$((i + 1))
done
test "$1" = "--"
shift
results="$target/results"
cd "$target"
export PATH=/opt/conda/bin:/opt/maca-3.3.0/bin:/opt/maca-3.3.0/ompi/bin:$PATH
export LD_LIBRARY_PATH=/opt/maca-3.3.0/lib:/opt/maca-3.3.0/mxgpu_llvm/lib:${LD_LIBRARY_PATH:-}
export MACA_PATH=/opt/maca
export CUDA_VISIBLE_DEVICES="$devices"
export PYTHONPATH="$target${PYTHONPATH:+:$PYTHONPATH}"
export FAIL_SLOW_RUN_DIR="$target"
export FAIL_SLOW_RESULTS_DIR="$results"
export FAIL_SLOW_NODE_RANK="$node_rank"
probing_wheel=''
for candidate in "$target"/probing-*.whl; do
    if [ -f "$candidate" ]; then
        probing_wheel=$candidate
        break
    fi
done
if [ -n "$probing_wheel" ]; then
    /opt/conda/bin/python -m pip install \
        --disable-pip-version-check --no-deps --no-compile \
        --target "$target/probing-site" "$probing_wheel" \
        >"$results/probing-install-node-${node_rank}.log" 2>&1
    export PYTHONPATH="$target/probing-site:$PYTHONPATH"
fi
telemetry_pid=''
cleanup_telemetry() {
    if [ -n "$telemetry_pid" ] && kill -0 "$telemetry_pid" 2>/dev/null; then
        kill -TERM "$telemetry_pid" 2>/dev/null || true
        wait "$telemetry_pid" 2>/dev/null || true
    fi
}
trap cleanup_telemetry EXIT INT TERM
if [ -f telemetry.py ]; then
    /opt/conda/bin/python telemetry.py \
        --output "$results/telemetry-node-${node_rank}.jsonl" \
        --interval-sec 2 \
        >"$results/telemetry-node-${node_rank}.log" 2>&1 &
    telemetry_pid=$!
fi
set +e
/opt/conda/bin/torchrun \
    --nnodes "$nnodes" \
    --node-rank "$node_rank" \
    --nproc-per-node "$nproc" \
    --master-addr "$master_addr" \
    --master-port "$master_port" \
    "$entrypoint" "$@" >"$results/node-${node_rank}.log" 2>&1
rc=$?
cleanup_telemetry
telemetry_pid=''
printf "%s\n" "$rc" >"$results/node-${node_rank}.exitcode.tmp"
mv "$results/node-${node_rank}.exitcode.tmp" "$results/node-${node_rank}.exitcode"
exit "$rc"'

nohup setsid bash -c "$payload" -- \
    "$target" "$node_rank" "$nnodes" "$nproc" "$master_addr" \
    "$master_port" "$devices" "$entrypoint" "$env_count" "$@" \
    </dev/null >/dev/null 2>&1 &
pid=$!
printf '%s\n' "$pid" >"$results/node-${node_rank}.pid.tmp"
mv "$results/node-${node_rank}.pid.tmp" "$results/node-${node_rank}.pid"
printf 'STARTED node_rank=%s pid=%s\n' "$node_rank" "$pid"
'''


STATUS_SCRIPT = r'''set -eu
results="$1/results"
node_rank=$2
exit_file="$results/node-${node_rank}.exitcode"
pid_file="$results/node-${node_rank}.pid"
if [ -f "$exit_file" ]; then
    rc=$(cat "$exit_file")
    printf 'STATE=DONE RC=%s\n' "$rc"
elif [ ! -f "$pid_file" ]; then
    printf '%s\n' 'STATE=NOT_STARTED'
elif kill -0 "$(cat "$pid_file")" 2>/dev/null; then
    printf '%s\n' 'STATE=RUNNING'
else
    printf '%s\n' 'STATE=LOST'
fi
'''


T = TypeVar("T")
R = TypeVar("R")


def _parallel(items: Iterable[T], operation: Callable[[T], R]) -> list[R]:
    item_list = list(items)
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(item_list)) as pool:
        futures = [pool.submit(operation, item) for item in item_list]
        results: list[R] = []
        errors: list[BaseException] = []
        for future in futures:
            try:
                results.append(future.result())
            except BaseException as exc:  # collect all node failures before returning
                errors.append(exc)
        if errors:
            raise OrchestratorError("; ".join(str(error) for error in errors))
        return results


def _for_nodes(remote: Remote, nodes: Sequence[Node], operation: Callable[[Node], R]) -> list[R]:
    """Run concurrently for real executions and deterministically for dry-runs."""
    if remote.execute:
        return _parallel(nodes, operation)
    return [operation(node) for node in nodes]


def _preflight(
    remote: Remote, node: Node, device_indices: Sequence[int], allow_busy: bool
) -> None:
    result = remote.script(node.host, PREFLIGHT_SCRIPT, capture=True)
    if not remote.execute:
        return
    output = result.stdout
    visible_devices = {
        int(match.group(1))
        for line in output.splitlines()
        if (match := re.match(r"GPU#(\d+)\b", line))
    }
    missing_devices = sorted(set(device_indices) - visible_devices)
    if missing_devices:
        raise OrchestratorError(
            f"{node.host} does not expose requested GPU index(es): {missing_devices}; "
            f"visible={sorted(visible_devices)}"
        )
    idle = "PREFLIGHT_GPU_BUSY=0" in output
    if not idle:
        if allow_busy:
            print(f"WARNING: {node.host} has an existing GPU process; override accepted")
        else:
            raise OrchestratorError(
                f"{node.host} has an existing GPU process; choose another worker "
                "or explicitly pass --allow-busy"
            )
    occupancy = "idle" if idle else "busy override"
    print(f"preflight ok: {node.host} ({len(visible_devices)} GPUs, {occupancy})")


def _launch(
    remote: Remote,
    node: Node,
    *,
    remote_dir: str,
    nnodes: int,
    nproc: int,
    master_addr: str,
    master_port: int,
    devices: str,
    entrypoint: str,
    environment: Sequence[str],
    training_args: Sequence[str],
) -> None:
    args = [
        remote_dir,
        str(node.rank),
        str(nnodes),
        str(nproc),
        master_addr,
        str(master_port),
        devices,
        entrypoint,
        str(len(environment)),
        *environment,
        "--",
        *training_args,
    ]
    result = remote.script(node.host, LAUNCH_SCRIPT, args, capture=remote.execute)
    if remote.execute:
        print(result.stdout.strip())


def _status(remote: Remote, node: Node, remote_dir: str) -> Status:
    result = remote.script(
        node.host, STATUS_SCRIPT, [remote_dir, str(node.rank)], capture=True
    )
    if not remote.execute:
        return Status("DRY_RUN")
    match = re.search(r"STATE=([A-Z_]+)(?: RC=(-?\d+))?", result.stdout)
    if not match:
        raise OrchestratorError(f"unrecognized status from {node.host}: {result.stdout!r}")
    return Status(match.group(1), int(match.group(2)) if match.group(2) else None)


def _poll(
    remote: Remote,
    nodes: Sequence[Node],
    remote_dir: str,
    interval: float,
    timeout: float,
) -> dict[int, Status]:
    deadline = time.monotonic() + timeout
    previous: dict[int, Status] = {}
    while True:
        statuses = _parallel(nodes, lambda node: (node.rank, _status(remote, node, remote_dir)))
        current = dict(statuses)
        for node in nodes:
            if current[node.rank] != previous.get(node.rank):
                status = current[node.rank]
                suffix = f" rc={status.exit_code}" if status.exit_code is not None else ""
                print(f"node_rank={node.rank} host={node.host} state={status.state}{suffix}")
        if all(status.terminal for status in current.values()):
            return current
        if time.monotonic() >= deadline:
            running = [rank for rank, status in current.items() if not status.terminal]
            raise OrchestratorError(
                f"timeout after {timeout:.0f}s; node ranks still active: {running}. "
                "Processes were left running; inspect their Pod-local logs before cleanup."
            )
        previous = current
        time.sleep(interval)


def _parse_workers(value: str | None, nodes: int | None, start: int) -> list[int]:
    if value:
        try:
            workers = [int(item.strip()) for item in value.split(",") if item.strip()]
        except ValueError as exc:
            raise OrchestratorError("--workers must be a comma-separated integer list") from exc
        if nodes is not None and nodes != len(workers):
            raise OrchestratorError("--nodes must match the number of explicit --workers")
    else:
        count = nodes if nodes is not None else 1
        workers = list(range(start, start + count))
    if not 1 <= len(workers) <= 3:
        raise OrchestratorError("exactly 1 to 3 worker Pods are supported")
    if len(set(workers)) != len(workers):
        raise OrchestratorError("worker indices must be distinct")
    if any(index < 0 or index > 126 for index in workers):
        raise OrchestratorError("worker indices must be in the known range 0..126")
    return workers


def _parse_environment(values: Sequence[str]) -> list[str]:
    parsed: list[str] = []
    for value in values:
        name, separator, _ = value.partition("=")
        if not separator or not ENV_NAME.fullmatch(name):
            raise OrchestratorError(f"invalid --env value {value!r}; expected NAME=VALUE")
        parsed.append(value)
    return parsed


def _default_run_id(case_id: str) -> str:
    stamp = time.strftime("%Y%m%dT%H%M%S", time.localtime())
    return f"{case_id}-{stamp}-{uuid.uuid4().hex[:8]}"


def _derived_port(run_id: str) -> int:
    digest = hashlib.blake2s(run_id.encode(), digest_size=4).digest()
    return 20000 + int.from_bytes(digest, "big") % 40000


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case-id", required=True, help="safe case label for artifacts")
    parser.add_argument("--run-id", help="safe unique run label; UUID-derived by default")
    parser.add_argument("--bundle", required=True, type=Path, help="local directory to deploy")
    parser.add_argument(
        "--probing-wheel",
        type=Path,
        help="optional Linux wheel installed into the isolated remote run directory",
    )
    parser.add_argument("--entrypoint", required=True, help="Python file relative to bundle")
    parser.add_argument("--nodes", type=int, choices=(1, 2, 3))
    parser.add_argument("--workers", help="explicit worker indices, e.g. 10,11,12")
    parser.add_argument("--worker-start", type=int, default=0)
    parser.add_argument("--nproc-per-node", type=int, default=1)
    parser.add_argument("--devices", default="0", help="CUDA-visible physical GPU list")
    parser.add_argument("--env", action="append", default=[], metavar="NAME=VALUE")
    parser.add_argument("--master-port", type=int, help="override UUID-derived port")
    parser.add_argument("--remote-base", default=DEFAULT_REMOTE_BASE)
    parser.add_argument("--local-results", type=Path, default=DEFAULT_LOCAL_RESULTS)
    parser.add_argument("--poll-interval", type=float, default=5.0)
    parser.add_argument("--timeout", type=float, default=1800.0)
    parser.add_argument("--connect-timeout", type=int, default=10)
    parser.add_argument(
        "--allow-busy",
        action="store_true",
        help="explicitly override the default refusal of Pods with GPU processes",
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="perform remote writes and run the experiment (default: dry-run)",
    )
    parser.add_argument(
        "training_args",
        nargs=argparse.REMAINDER,
        help="entrypoint arguments; place them after --",
    )
    return parser


def _validate(
    args: argparse.Namespace,
) -> tuple[list[Node], list[str], str, int, Path, Path | None, str]:
    if not SAFE_ID.fullmatch(args.case_id):
        raise OrchestratorError("--case-id may contain only letters, digits, dot, dash, underscore")
    run_id = args.run_id or _default_run_id(args.case_id)
    if not SAFE_ID.fullmatch(run_id):
        raise OrchestratorError("--run-id may contain only letters, digits, dot, dash, underscore")

    bundle = args.bundle.expanduser().resolve()
    if not bundle.is_dir():
        raise OrchestratorError(f"bundle directory does not exist: {bundle}")
    entrypoint = PurePosixPath(args.entrypoint)
    if entrypoint.is_absolute() or ".." in entrypoint.parts:
        raise OrchestratorError("--entrypoint must be a relative path inside the bundle")
    if not (bundle / Path(*entrypoint.parts)).is_file():
        raise OrchestratorError(f"entrypoint is not a file in the bundle: {entrypoint}")
    wheel = args.probing_wheel.expanduser().resolve() if args.probing_wheel else None
    if wheel is not None and (not wheel.is_file() or wheel.suffix != ".whl"):
        raise OrchestratorError(f"--probing-wheel is not a wheel file: {wheel}")

    workers = _parse_workers(args.workers, args.nodes, args.worker_start)
    nodes = [Node(rank=rank, worker_index=index) for rank, index in enumerate(workers)]
    devices = [item.strip() for item in args.devices.split(",") if item.strip()]
    if not devices or any(not item.isdigit() for item in devices):
        raise OrchestratorError("--devices must be a comma-separated GPU index list")
    if len(set(devices)) != len(devices):
        raise OrchestratorError("--devices contains a duplicate GPU index")
    if args.nproc_per_node < 1 or args.nproc_per_node > len(devices):
        raise OrchestratorError("--nproc-per-node must be between 1 and the device count")
    args.device_indices = [int(item) for item in devices]
    if args.poll_interval <= 0 or args.poll_interval > 60:
        raise OrchestratorError("--poll-interval must be in (0, 60]")
    if args.timeout <= 0 or args.connect_timeout <= 0:
        raise OrchestratorError("timeouts must be positive")

    master_port = (
        args.master_port if args.master_port is not None else _derived_port(run_id)
    )
    if not 1024 <= master_port <= 65535:
        raise OrchestratorError("--master-port must be in 1024..65535")
    remote_base = PurePosixPath(args.remote_base)
    if not remote_base.is_absolute() or ".." in remote_base.parts:
        raise OrchestratorError("--remote-base must be an absolute normalized path")
    remote_dir = str(remote_base / run_id)
    environment = _parse_environment(args.env)
    training_args = list(args.training_args)
    if training_args and training_args[0] == "--":
        training_args.pop(0)
    args.training_args = training_args
    return nodes, environment, run_id, master_port, bundle, wheel, remote_dir


def orchestrate(args: argparse.Namespace) -> int:
    nodes, environment, run_id, master_port, bundle, wheel, remote_dir = _validate(args)
    remote = Remote(args.execute, args.connect_timeout)
    master_addr = nodes[0].host
    output_dir = args.local_results.expanduser().resolve() / run_id
    if args.execute and output_dir.exists():
        raise OrchestratorError(f"local result directory already exists: {output_dir}")

    manifest = {
        "case_id": args.case_id,
        "run_id": run_id,
        "dry_run": not args.execute,
        "workers": [dataclasses.asdict(node) | {"host": node.host} for node in nodes],
        "bundle": str(bundle),
        "probing_wheel": str(wheel) if wheel else None,
        "remote_dir": remote_dir,
        "local_results": str(output_dir),
        "entrypoint": args.entrypoint,
        "training_args": args.training_args,
        "environment_names": [value.partition("=")[0] for value in environment],
        "nproc_per_node": args.nproc_per_node,
        "devices": args.devices,
        "master_addr": master_addr,
        "master_port": master_port,
    }
    print(json.dumps(manifest, indent=2, sort_keys=True))
    print("mode:", "EXECUTE" if args.execute else "DRY-RUN (no remote command is executed)")

    # Establish a writable local audit/result destination before any remote
    # deployment. A local filesystem error must never leave an untracked
    # training process running remotely.
    if args.execute:
        output_dir.mkdir(parents=True, exist_ok=False)
        (output_dir / "orchestration.json").write_text(
            json.dumps(manifest | {"dry_run": False}, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    _for_nodes(
        remote,
        nodes,
        lambda node: _preflight(
            remote, node, args.device_indices, args.allow_busy
        ),
    )
    _for_nodes(
        remote, nodes, lambda node: remote.deploy(node.host, bundle, remote_dir)
    )
    if wheel is not None:
        _for_nodes(
            remote,
            nodes,
            lambda node: remote.deploy_wheel(node.host, wheel, remote_dir),
        )
    _for_nodes(
        remote,
        nodes,
        lambda node: _launch(
            remote,
            node,
            remote_dir=remote_dir,
            nnodes=len(nodes),
            nproc=args.nproc_per_node,
            master_addr=master_addr,
            master_port=master_port,
            devices=args.devices,
            entrypoint=args.entrypoint,
            environment=environment,
            training_args=args.training_args,
        ),
    )

    if not args.execute:
        for node in nodes:
            _status(remote, node, remote_dir)
            remote.pull_results(node.host, remote_dir, output_dir / f"node-{node.rank}")
        return 0

    statuses: dict[int, Status] = {}
    poll_error: OrchestratorError | None = None
    try:
        statuses = _poll(
            remote, nodes, remote_dir, args.poll_interval, args.timeout
        )
    except OrchestratorError as exc:
        poll_error = exc

    collection_errors: list[str] = []
    for node in nodes:
        try:
            remote.pull_results(node.host, remote_dir, output_dir / f"node-{node.rank}")
        except OrchestratorError as exc:
            collection_errors.append(str(exc))

    if poll_error:
        raise poll_error
    if collection_errors:
        raise OrchestratorError("; ".join(collection_errors))
    failed = {
        rank: {"state": status.state, "exit_code": status.exit_code}
        for rank, status in statuses.items()
        if status.state != "DONE" or status.exit_code != 0
    }
    if failed:
        raise OrchestratorError(f"torchrun failed on node rank(s): {failed}")
    print(f"results collected in {output_dir}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return orchestrate(args)
    except (OrchestratorError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
