#!/usr/bin/env python3
"""Capture a frozen set of Probing SQL views from inside each training rank.

The fail-slow workload imports this module only when ``PROBING`` is enabled.
Every query is retained next to its result so the Eval-B evidence is auditable
and can be re-evaluated without changing the collection protocol.
"""

from __future__ import annotations

import json
import socket
import time
import traceback
from pathlib import Path
from typing import Any


LOCAL_QUERIES = {
    "available_tables": """
        SELECT table_schema, table_name, table_type
        FROM information_schema.tables
        WHERE table_schema <> 'information_schema'
        ORDER BY table_schema, table_name
    """,
    "relevant_columns": """
        SELECT table_schema, table_name, column_name, data_type
        FROM information_schema.columns
        WHERE table_schema IN ('python', 'cpu', 'gpu', 'cluster')
          AND table_name IN (
            'torch_step_timing', 'torch_trace', 'comm_collective',
            'trace_event', 'utilization', 'nodes'
          )
        ORDER BY table_schema, table_name, ordinal_position
    """,
    "torch_step_timing": """
        SELECT local_step, step_duration_sec, sampled, is_shadow, shadow_baseline
        FROM python.torch_step_timing
        ORDER BY CAST(local_step AS BIGINT)
    """,
    "torch_trace_by_step": """
        SELECT
          local_step,
          sum(CASE WHEN stage = 'post forward' THEN duration ELSE 0 END) AS forward_sec,
          sum(CASE WHEN stage = 'post step' THEN duration ELSE 0 END) AS optimizer_sec,
          max(allocated) AS peak_allocated_mb,
          max(max_allocated) AS peak_max_allocated_mb,
          max(allocated_delta) AS max_allocated_delta_mb,
          count(*) AS trace_rows
        FROM python.torch_trace
        GROUP BY local_step
        ORDER BY CAST(local_step AS BIGINT)
    """,
    "torch_trace_modules": """
        SELECT
          local_step, module, stage,
          count(*) AS executions,
          sum(duration) AS total_sec,
          avg(duration) AS avg_sec,
          max(allocated_delta) AS max_allocated_delta_mb
        FROM python.torch_trace
        GROUP BY local_step, module, stage
        ORDER BY CAST(local_step AS BIGINT), total_sec DESC
    """,
    "comm_by_step": """
        SELECT
          global_step, rank, op,
          count(*) AS calls,
          sum(duration_ms) AS duration_ms,
          max(duration_ms) AS max_call_ms,
          sum(bytes) AS bytes
        FROM python.comm_collective
        GROUP BY global_step, rank, op
        ORDER BY CAST(global_step AS BIGINT), rank, op
    """,
    "cpu_process": """
        SELECT ts, comm, rss_kb, cpu_total_pct, thread_count, state
        FROM cpu.utilization
        WHERE scope = 'process'
        ORDER BY ts
    """,
    "gpu_utilization": """
        SELECT
          ts, backend, device_id, name,
          free_bytes, used_bytes, total_bytes,
          mem_used_pct, gpu_util_pct, mem_controller_util_pct
        FROM gpu.utilization
        ORDER BY ts, device_id
    """,
}


GLOBAL_QUERIES = {
    "cluster_nodes": """
        SELECT rank, host, addr, status
        FROM cluster.nodes
        ORDER BY rank
    """,
    "global_comm_by_rank_step": """
        SELECT
          _host, _rank,
          global_step, op, count(*) AS calls,
          sum(duration_ms) AS duration_ms,
          max(duration_ms) AS max_call_ms,
          sum(bytes) AS bytes
        FROM global.python.comm_collective
        GROUP BY _host, _rank, global_step, op
        ORDER BY CAST(global_step AS BIGINT), _rank, op
    """,
}


def _json_value(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if hasattr(value, "item"):
        try:
            return value.item()
        except (TypeError, ValueError):
            pass
    if hasattr(value, "isoformat"):
        try:
            return value.isoformat()
        except (TypeError, ValueError):
            pass
    return str(value)


def _run_query(probing_module: Any, sql: str) -> dict[str, Any]:
    started_ns = time.time_ns()
    try:
        frame = probing_module.query(sql)
        if frame is None:
            rows: list[dict[str, Any]] = []
            columns: list[str] = []
        else:
            columns = [str(column) for column in frame.columns]
            rows = [
                {str(key): _json_value(value) for key, value in row.items()}
                for row in frame.to_dict(orient="records")
            ]
        return {
            "status": "ok",
            "started_ns": started_ns,
            "finished_ns": time.time_ns(),
            "columns": columns,
            "rows": rows,
        }
    except Exception as exc:  # a missing optional table must not kill training
        return {
            "status": "error",
            "started_ns": started_ns,
            "finished_ns": time.time_ns(),
            "error_type": type(exc).__name__,
            "error": str(exc),
            "traceback": traceback.format_exc(),
            "columns": [],
            "rows": [],
        }


def capture(
    probing_module: Any,
    output_path: Path,
    *,
    rank: int,
    world_size: int,
    global_queries: bool = False,
) -> None:
    """Run the predeclared evidence queries and atomically write one JSON file."""

    queries = dict(LOCAL_QUERIES)
    if global_queries:
        queries.update(GLOBAL_QUERIES)
    payload = {
        "schema_version": 1,
        "captured_ns": time.time_ns(),
        "host": socket.gethostname(),
        "rank": rank,
        "world_size": world_size,
        "probing_version": getattr(probing_module, "VERSION", "unknown"),
        "probing_enabled": bool(probing_module.is_enabled()),
        "scope": "local+global" if global_queries else "local",
        "queries": {
            name: {"sql": sql.strip(), **_run_query(probing_module, sql)}
            for name, sql in queries.items()
        },
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(output_path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, sort_keys=True, allow_nan=False)
        file.write("\n")
    temporary.replace(output_path)
