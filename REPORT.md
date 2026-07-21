# 五个 baseline 在 MetaX fail-slow Case 上的部署与检测结果

日期：2026-07-20。集群：`PJlab-muxi`，MetaX C550-PL，PyTorch
`2.6.0+metax3.3.0.2`。本轮只使用上一轮经配对 control 和 bootstrap CI
确认的 7 个持续 fail-slow；没有把注入器启动但训练未显著变慢的 3 个候选算作
阳性。

## 结论

- **Probing：7/7 检出**；时间窗吻合 6/7，对象定位 5/7，根因或可执行动作
  5/7。
- **StragglerAnalysis：4/7 检出**（冻结判据 `S > 1.03` 且配对健康
  `S <= 1.03`），但当前 coarse adapter 下对象定位 0/7、根因定位 0/7。
  它是事后工具，且原生日志把 DDP 通信/等待折在 `backward_ms` 中，因此四个阳性
  都只报成 `backward-compute`，并把 victim rank 0 排在 target rank 1 前面。
- **SuperBench：判定核可运行，但对“训练中途才发作”的 7 个 Case 均不能在线
  发现**。这是阶段错位（preflight vs in-training），不是算法执行后的 7 次漏报。
- **TrainCheck：环境和配对 checker 已跑通；对 P1-SW-C 未产生故障特异
  告警。** fault 和新的 healthy target 均违反完全相同的 8/240 条 API
  不变量，且都发生在 step 0–1；它们不是对中段性能注入的检出。TrainCheck
  检查训练正确性不变量，不读取 wall time，因此不进入吞吐 fail-slow
  覆盖率分母。
- **Greyhound、XPUTimer：原版在线路径在本集群环境不成立**。节点只有 MCCL，
  没有 CUDA/NCCL ABI；Greyhound 还缺 Docker/Redis，XPUTimer 还缺 Bazel/Bazelisk。
  这两项记为 `ENV-BLOCKED`，不能偷换成 0/7，也不能据此声称 Probing 胜过它们。

## 状态口径

| 状态 | 含义 | 是否进入检测率分母 |
|---|---|---:|
| `RAN` | baseline 的原生检测逻辑实际处理了故障/配对 control | 是 |
| `CORE-ONLY` | 判定核能跑，但平台采集端或运行阶段不覆盖该 Case | 否；单列结构性覆盖 |
| `BOUNDARY` | baseline 的研究目标与吞吐 fail-slow 正交 | 否 |
| `ENV-BLOCKED` | 原版要求的硬件 ABI/运行时不存在，检测逻辑未执行 | 否 |

“没检出”只用于 `RAN`。`ENV-BLOCKED` 不能写成 false negative；否则会把
MetaX 平台不兼容错误包装成 Probing 的检测优势。

## 环境建立结果

| Baseline | 节点 | 状态 | 实际结果 |
|---|---:|---|---|
| StragglerAnalysis | worker-82 | `RAN` | 官方 ST sample 完整复现，约 1.12 s；随后完成 7 fault + 7 control |
| SuperBench v0.12.0 | worker-82 | `CORE-ONLY` | 官方 diagnosis fixture 成功：1 个 KernelLaunch 异常、1 个健康、1 个 FailedTest |
| TrainCheck 0.1.2 | worker-83 | `BOUNDARY` | 通过 Numba CUDA simulator + `stats` dump 绕过硬编码 CUDA hash；完成健康参考、fault target、新 healthy target 和两次 240-invariant checker |
| Greyhound AE | worker-84 | `ENV-BLOCKED` | `docker/podman/redis/nvidia-smi/libnccl` 均不存在；只有 `libmccl.so` 和 `/dev/mxcd` |
| XPUTimer | worker-85 | `ENV-BLOCKED` | 原版仅开放 nvidia 子解析器；构建查找 CUDA SDK、`libcudart`/`libnccl`，且 Bazelisk 不存在 |

Greyhound 镜像锁定为
`tianyuanwu/greyhound:ae@sha256:658b93c519f9d46ddf20996820d291489acd7ced08b5da951508e3f00f849cf6`
（amd64，约 12.38 GB）。版本和 commit 见 `versions.json`。

## 逐 Case 结果

| Case | 已验证注入影响 | Probing | StragglerAnalysis `fault S / control S` | SA 检出 | SA 对象/根因 | SuperBench | TrainCheck | Greyhound | XPUTimer |
|---|---:|---|---:|---|---|---|---|---|---|
| P1-SW-C 冗余 GPU kernel | +7.76% | 检出 | 1.005 / 1.008 | 否 | 无分解 | 中途故障不可见 | 未检出；fault/healthy 均 8/240 同告警 | 环境阻断 | 环境阻断 |
| P1-EXT-A 外部 GPU 计算争用 | +24.59% | 检出+device 1 | 1.271 / 1.003 | 是 | 错报 rank 0 / backward | 中途故障不可见 | 不进分母 | 环境阻断 | 环境阻断 |
| P1-EXT-B 外部 HBM 争用 | +29.73% | 检出+device 1 | 1.231 / 1.003 | 是 | 错报 rank 0 / backward | 中途故障不可见 | 不进分母 | 环境阻断 | 环境阻断 |
| P2-SW-B 32 次串行 AllReduce | +60.10% | 检出+动作 | 1.003 / 1.004 | 否 | 无分解 | 中途故障不可见 | 不进分母 | 环境阻断 | 环境阻断 |
| P2-SW-C AllReduce 前 20 ms 延迟 | +100.89% | 检出 | 1.005 / 1.002 | 否 | 无分解 | 中途故障不可见 | 不进分母 | 环境阻断 | 环境阻断 |
| P3-SW-A Python 增长 + 强制 GC | +354.76% | 检出+rank 1+根因 | 1.162 / 1.008 | 是 | 错报 rank 0 / backward | 中途故障不可见 | 不进分母 | 环境阻断 | 环境阻断 |
| P3-SW-C 同步 JSON/flush/fsync | +90.62% | 检出+rank 1+根因 | 1.052 / 1.004 | 是 | 错报 rank 0 / backward | 中途故障不可见 | 不进分母 | 环境阻断 | 环境阻断 |

StragglerAnalysis 的“错报 rank 0”不应过度归咎于其算法：adapter 为避免跨主机
`CLOCK_MONOTONIC` 偏移，把同步 step 的 rank 结束时间对齐；而 native workload
只给出包含通信等待的 backward 总时长。这个输入足以比较“能否看出一次显著的
what-if slowdown”，不足以公平评价它的通信根因能力。

## TrainCheck 边界实验

健康 reference 先采集 trace，再仅启用 `APIContainRelation` 和
`ConsistencyRelation` 推断不变量；一共保留 240 条。完整默认推断在这个
MetaX/Python 3.12 环境中成本过高，所以这是明确标注的**关系子集边界实验**，
不代表 TrainCheck 的完整 bug 覆盖率。fault target 使用同一训练程序和
P1-SW-C 的逻辑等价冗余 GPU kernel；另外重新跑了一份独立 healthy target
作配对对照。

| 指标 | P1-SW-C fault target | healthy target |
|---|---:|---:|
| `inject` 阶段 step wall-time 中位数 | 547.650 ms | 523.655 ms |
| 相对 healthy 的性能影响 | **+4.582%** | — |
| checker | 8 failed / 232 passed / 0 untriggered | 8 failed / 232 passed / 0 untriggered |
| 违反集合 | 8 条，都是 `APIContainRelation` | 完全相同的 8 条 |
| 首次违反 | step 0–1 | step 0–1 |

两份 `violations_summary.json` 的 SHA-256 完全相同：
`76dc19fb410b7cad697045c28363842c283edfd8af2e8ecfbacc6a987e874d0b`。违反包括
`Conv2d.forward()` 未包含 `_conv_forward()`、`Sequential.forward()` 的包含关系等，
与 step 6–8 的性能注入时窗无关。因此：

- 真值成功：是（配对 healthy 下 +4.582%）。
- TrainCheck 性能故障检出：**否**。
- 那 8 条告警：记为健康组也出现的固定告警，不记 true positive。

TrainCheck 的判定看 API、参数和数值状态，不读取 `step_wall_ms`。这个结果
说明本 Case 没有改变它所检查的程序语义；并不是 TrainCheck 在其本来的
“silent correctness bug”目标上失败。

## 与 Probing 的本质差异

| 维度 | Probing | StragglerAnalysis | SuperBench | TrainCheck | Greyhound | XPUTimer |
|---|---|---|---|---|---|---|
| 阶段 | 训练中动态接入 | 事后 | 上岗前 | 训练中/事后正确性 | 训练中 | 训练中 |
| 主要信号 | Python/框架/通信/设备表，可跨 rank SQL | coarse op timeline + what-if | 主动硬件 benchmark | API/变量不变量 | NCCL hook + 变点 + 微基准 | CUDA/NCCL hook 指标 |
| 本轮 MetaX 可用性 | 原生适配 | CPU 分析可用 | 判定核可用，GPU 采集不可用 | 需兼容环境 | 原版不可用 | 原版不可用 |
| 本轮可支持的强结论 | 7 个阳性上的运行时覆盖 | 4/7 事后 job-level 检出 | 中途故障阶段性盲区 | P1-SW-C 未产生故障特异告警；正确性轴正交 | 不能比较 | 不能比较 |

## 论文中可以写和不能写的结论

可以写：

1. 在同一批 7 个已验证阳性上，Probing 的运行时检出为 7/7；
   StragglerAnalysis coarse-trace 适配为 4/7，且是事后结果。
2. SuperBench 的 preflight 不能观察 job 启动后才出现的 transient fail-slow。
3. MetaX 上直接部署 NVIDIA NCCL-hook baseline 存在真实且可复现的 ABI/工具链障碍。

不能写：

1. “Greyhound/XPUTimer 检出率 0%”——它们没有执行到检测逻辑。
2. “Probing 已经在同平台公平击败 Greyhound/XPUTimer”——需要 NVIDIA 子集，或
   独立完成 MCCL 端口后再比较。
3. “StragglerAnalysis 不能定位通信问题”——当前 adapter 没有独立通信时间，
   只能说本轮输入契约下不能定位。

## 复现入口和原始证据

- `straggleranalysis_adapter.py`：native JSONL → 官方 parquet/yaml schema。
- `summarize_straggleranalysis.py`：冻结 `S > 1.03` 判据并汇总配对结果。
- `traincheck_healthy.sh`、`traincheck_p1_sw_c.sh`：TrainCheck 边界实验。
- `remote_preflight.sh`：节点工具链、CUDA/NCCL/MCCL、设备文件检查。
- `results/remote-20260720a/straggleranalysis-summary.json`：机器可读的 4/7 结果。
- `results/remote-20260720a/traincheck/summary.json`：TrainCheck 配对实验的机器可读结果。
- `results/remote-20260720a/traincheck/*violations-summary.json`：fault/healthy 的原始告警摘要。
- `results/remote-20260720a/preflight/`：四台 worker 的原始 preflight。
- `results/remote-20260720a/greyhound/`、`xputimer/`：原始环境/构建失败证据。

复现 StragglerAnalysis 汇总：

```bash
python scripts/baseline_eval/summarize_straggleranalysis.py \
  results/remote-20260720a/straggleranalysis
```

## 下一步

1. 在 NVIDIA + NCCL 节点跑 Greyhound/XPUTimer 原版，这是论文完整 online baseline
   对照的必要条件。
2. 为 StragglerAnalysis 独立采集 collective 起止时间（不能借用 Probing 结果，
   否则循环论证），再重做对象/根因定位。
3. SuperBench 另做“故障在上岗前已存在”的静态子集；不要用本轮中途发作 Case
   评价它本来就不负责的阶段。
