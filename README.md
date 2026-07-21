# Baseline evaluation results

This repository contains the scripts, reports, and machine-readable artifacts from the
2026-07-20 fail-slow baseline campaign on the PJlab-muxi MetaX C550-PL cluster.

The comparison uses the seven injected cases that had already passed an independent
ground-truth check. It does not count injection attempts that failed to produce a
statistically meaningful training slowdown.

## Headline results

| Tool | Evaluation status | Result in this campaign |
|---|---|---|
| Probing | `RAN` | 7/7 runtime detections |
| StragglerAnalysis | `RAN` | 4/7 offline job-level detections |
| SuperBench | `CORE-ONLY` | Diagnosis core reproduced; mid-run-only faults are outside its observation stage |
| TrainCheck | `BOUNDARY` | P1-SW-C produced no fault-specific invariant violation |
| Greyhound | `ENV-BLOCKED` | Original CUDA/NCCL/Redis path could not run on MetaX/MCCL |
| XPUTimer | `ENV-BLOCKED` | Original NVIDIA CUDA/NCCL/Bazel build path could not run |

`ENV-BLOCKED` is not a false negative and must not be reported as a 0% detection rate.
See [REPORT.md](REPORT.md) for the exact methodology, per-case table, caveats, and
paper-safe claims.

## Repository layout

```text
REPORT.md                         Main baseline comparison report
docs/                             Setup playbook and prior injection/Probing reports
scripts/baseline_eval/            Baseline adapters, preflight, TrainCheck workloads
scripts/fail_slow/                Fault injection and Probing evaluation harness
results/remote-20260720a/         Raw and summarized baseline artifacts
results/probing-eval-b-pilot.json Probing comparator summary
```

The full baseline result tree is included. The approximately 177 MB of repetitive raw
Probing training logs from the source workspace is intentionally omitted; its
machine-readable evaluation summary and methodology report are included.

## Quick validation

```bash
python3 -m py_compile scripts/baseline_eval/*.py scripts/fail_slow/*.py
bash -n scripts/baseline_eval/*.sh
python3 -m json.tool scripts/baseline_eval/versions.json >/dev/null
python3 -m json.tool results/remote-20260720a/traincheck/summary.json >/dev/null

python3 scripts/baseline_eval/summarize_straggleranalysis.py \
  results/remote-20260720a/straggleranalysis \
  --output /tmp/straggleranalysis-summary.json
diff -u results/remote-20260720a/straggleranalysis-summary.json \
  /tmp/straggleranalysis-summary.json
```

The StragglerAnalysis adapter additionally requires the packages in
`requirements-analysis.txt`. Running each external baseline requires the pinned upstream
revision and environment documented in `docs/BASELINE-SETUP-PLAYBOOK.md` and
`scripts/baseline_eval/versions.json`; upstream source trees are not vendored here.

## Data interpretation

- `RAN`: the baseline's native analysis processed the fault/control pair.
- `CORE-ONLY`: its decision core ran, but the collection stage or lifecycle does not cover
  these mid-run cases.
- `BOUNDARY`: the tool studies a different correctness axis and is not placed in the
  throughput-coverage denominator.
- `ENV-BLOCKED`: the original detector never executed because its required accelerator ABI
  or runtime was absent.

Raw logs preserve campaign-local paths and host labels for provenance. No credentials,
tokens, private keys, or private network addresses are included.
