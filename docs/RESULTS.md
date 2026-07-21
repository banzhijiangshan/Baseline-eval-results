# Fail-slow 故障注入 Pilot 结果（不运行 Probing）

日期：2026-07-20。环境：PJlab-muxi 预创建 Volcano 集群，MetaX C550-PL，
每个 worker 8 卡；本轮每个 Case 使用 1–3 个独立 worker、每节点 1 张训练卡。
本轮目标仅是验证故障注入能否真实影响训练，不评价 Probing 的检测效果。

## 结论摘要

27 个 Case 的首轮结果分为：

- 7 个得到**持续、显著、可恢复**的 step-time 影响；
- 2 个得到显著影响，但在 25-step 恢复窗内**未恢复**，只能作为 unsafe pilot；
- 1 个只影响 p99、没有影响中位数，适合作为瞬态 tail Case；
- 4 个注入器确实生效，但相对 matched healthy control **没有可归因的持续训练影响**；
- 13 个因权限、厂商接口、隔离条件或硬件 ground truth 不足而拒绝执行。

所有 14 个用户态实验都跑完训练，没有 OOM、掉卡、watchdog timeout 或进程崩溃。
表中 `Δ` 是 difference-in-differences：

```text
Δ = (fault_inject / fault_pre) / (control_inject / control_pre) - 1
```

因此它已经扣除了 matched healthy run 在相同时间窗内的自然漂移。当前数值是单次
pilot 的 25-step 窗口，不应直接作为论文最终置信区间；主实验应至少做 3 次独立重复。

### 判定术语说明

- **真值成功**：独立于训练性能指标的 ground truth 证明注入动作确实发生了。例如
  sidecar 已进入 `ready` 状态、显存或主存已经实际分配并触碰、目标文件正在写入，且
  sidecar 最终正常停止和清理。它只回答“注入器有没有真正工作”，不等于训练一定变慢。
- **fail-slow 失败**：注入器确实工作且训练没有崩溃，但注入窗口相对 matched healthy
  control 没有达到预注册的性能影响阈值。本 pilot 对持续型 Case 默认要求控制校正后的
  step-time median 至少增加 3%，且 bootstrap 区间下界大于 0。例如占用 4 GiB 显存是
  真实的容量压力，但训练仍有充足显存，因此不能称为成功构造了 fail-slow。
- **归因失败**：观测到了表面上的训练变慢，但现有证据不能证明它由注入造成。典型情况是
  matched control 在同一时间窗也发生类似或更大的自然漂移，或者无法证明 sidecar 和训练
  共享同一块磁盘、HCA 或交换路径。这比“fail-slow 失败”更强调**因果证据不足**：异常可能
  存在，但不能作为该 Case 的有效实验样本，更不能写成注入效果。

## 27-Case 结果

| Case | Case 是什么 | 注入实现或拒绝原因 | Pilot 结果 |
|---|---|---|---|
| P1-HW-A | GPU 热墙或功耗墙导致渐进降频 | 需要安全、可恢复的 DPM/power-cap 管理权限；当前 `mx-smi set-dpm` 未验证 | **拒绝**，不能把管理面限频冒充真实散热/硅故障 |
| P1-HW-B | GPU 间歇性时钟节流 | 需要周期性 DPM/时钟控制及独立频率真值 | **拒绝**，同 P1-HW-A |
| P1-HW-C | HBM 带宽或能力下降 | 需要厂商 HBM 通道/时钟故障注入 | **拒绝**，当前无安全 C550-PL HBM FI 接口 |
| P1-SW-A | GPU allocator 碎片化 | 训练进程交替分配、保留、释放不规则 GPU tensor；loud 上限 4 GiB，step 内 1 GiB churn | **显著但未恢复**：13.235→17.717 ms，控制校正 `Δ=+33.68%`；恢复仍 `+27.65%`。过程重启前不适合作为可逆主实验 |
| P1-SW-B | 罕见动态 shape 触发重编译或 autotune | 注入异常长宽比 shape，持续窗口复用同一异常 shape | **tail-only**：median `Δ=-0.31%`；注入 p99 19.194 ms、pre p99 12.841 ms，经 control p99 漂移校正约 `+25.14%`。适合作为一次性 autotune/cache miss，不适合作持续慢 Case |
| P1-SW-C | 运行时切换到次优或非融合 kernel | forward 中增加带零权重依赖的冗余 matmul+tanh 路径，保持逻辑输出不变 | **成功**：13.578→16.925 ms，`Δ=+24.47%`，恢复 `-3.05%` |
| P1-EXT-A | 同卡外部进程争抢 GPU 算力 | 同卡独立进程持续 FP16 matmul，sidecar `ready→stopped` 为独立真值 | **成功**：17.108→25.991 ms，`Δ=+51.72%`，恢复 `-0.01%` |
| P1-EXT-B | 同卡外部进程争抢 HBM 带宽 | 同卡独立进程循环 GPU streaming copy，工作集 768 MiB | **成功**：13.329→15.806 ms，`Δ=+18.43%`，恢复 `-1.19%` |
| P1-EXT-C | 同卡外部进程制造显存容量压力但不 OOM | 同卡独立进程申请、触碰并持有 4 GiB 显存，保留安全余量 | **真值成功、fail-slow 失败**：`Δ=+0.10%`。模型显存余量过大；不能只凭 used-memory 上升认定训练变慢 |
| P2-HW-A | 训练中网络链路带宽下降 | 需要网络管理员在专用 RDMA 路径限速，并验证真实数据面 | **拒绝**：无 `CAP_NET_ADMIN`，`tc` 也未必覆盖 RDMA |
| P2-HW-B | 网络丢包、重传或排队抖动 | 需要 netem 或厂商 NIC/交换机 loss/jitter FI 以及重传/ECN/PFC 真值 | **拒绝**：无网络管理权限，不能改共享 fabric |
| P2-HW-C | 节点内 PCIe 或设备互联能力下降 | 需要厂商支持的 PCIe/设备互联安全降级 | **拒绝**：当前无 MetaX link FI；直接 retrain/reset 有 fail-stop 风险 |
| P2-SW-A | 通信库错误切换到 fallback transport | 设计为 collective sequence 中途切换 MCCL fallback transport | **拒绝**：没有经该 MCCL 版本验证、可中途切换且无需重建进程组的 shim。启动前 `MCCL_IB_DISABLE=1` 不是“中途发作” |
| P2-SW-B | collective 算法阈值选择错误 | DDP comm hook 将一个 bucket all-reduce 分解为 32 个顺序小 all-reduce，结果仍除以 world size | **成功**：19.763→24.467 ms，`Δ=+23.01%`，恢复 `+1.79%` |
| P2-SW-C | 特定 collective/sequence 遭遇软件延迟 | target rank 在匹配的 DDP bucket all-reduce 前增加 20 ms 有界软件延迟 | **成功**：24.000→40.342 ms，`Δ=+67.02%`，恢复 `-0.26%`；两个 rank 同步受拖慢 |
| P2-EXT-A | 邻居 Job 持续 AllReduce 或 RDMA 争用 | 设计为独立 RDMA/MCCL sidecar 持续占用训练 HCA | **拒绝执行**：`ib_write_bw/ib_send_bw/ucx_perftest/all_reduce_perf` 均缺失，HCA 端口 counter 不可读，无法证明 sidecar 与训练共享瓶颈 |
| P2-EXT-B | 邻居 checkpoint 或对象存储突发上传 | 设计为同训练路径的大块 TCP checkpoint/upload burst | **拒绝执行**：`iperf3` 缺失；虽可写 Python socket 发流，但当前无法证明共享有效 HCA/队列，且没有专用网络窗口 |
| P2-EXT-C | 多源 incast 引发 ECN/PFC 或队列压力 | 设计为 3 节点同步 incast，并以 ECN/CNP/PFC/队列计数为真值 | **拒绝执行**：无交换机与 HCA ECN/PFC counter 权限，在共享 fabric 上盲目 incast 不安全也不可归因 |
| P3-HW-A | Host CPU 温度墙或频率墙 | 需要 CPU cpufreq/powercap 管理权限及频率/温度真值 | **拒绝**：无 `SYS_ADMIN/SYS_NICE`，sysfs 只读 |
| P3-HW-B | Host 内存带宽下降或访问延迟上升 | 需要 resctrl/MBA 或厂商内存能力控制及 STREAM 验证 | **拒绝**：cgroup/sysfs 只读，没有委派的 RDT/MBA |
| P3-HW-C | Correctable ECC 或内存控制器异常 | 需要厂商/内核 ECC 或内存控制器 error injection | **拒绝**：无正式、安全、可恢复 FI；内存压力不能冒充 ECC |
| P3-SW-A | Python 对象或张量泄漏导致 GC 骤停 | 每 step 保留有上限 Python 对象并制造 cyclic garbage，loud 每 step 强制 GC | **成功**：12.585→101.800 ms，`Δ=+707.82%`，恢复 `-0.01%` |
| P3-SW-B | dataloader worker 缓存泄漏 | persistent dataloader worker 在触发后缓存已解码样本副本 | **显著但未恢复**：13.224→15.179 ms，`Δ=+14.69%`；恢复仍 `+14.75%`。需延长恢复或重启 workers 后才能作为可逆 Case |
| P3-SW-C | 训练内 GIL、锁或同步日志阻塞 | 主训练线程执行 1 MiB JSON 序列化并 flush+fsync，loud 每 step 触发 | **成功**：18.003→31.585 ms，`Δ=+75.20%`，恢复 `-0.45%` |
| P3-EXT-A | 同机外部进程抢占 CPU 核心 | 独立 sidecar 在 Pod cpuset 内启动最多 192 个 CPU busy worker；训练使用 8-worker file loader | **真值成功、fail-slow 失败**：控制校正 `Δ=-32.49%`，没有可归因的持续减速；启动 sidecar 的首 step 暂停不计作资源争用效果 |
| P3-EXT-B | 同机外部进程制造主存压力 | 独立 sidecar 触碰并持有 1 GiB host memory | **真值成功、fail-slow 失败**：`Δ=+0.20%`。节点约 640 GiB、无 swap；提高到足以 reclaim 的规模风险过高 |
| P3-EXT-C | 同机外部进程制造磁盘 I/O 争用 | sidecar 与 file dataset 使用同一 `/tmp/fail_slow_disk_case`，循环写 1 GiB 并 fsync | **真值成功、归因失败**：raw `+11.89%`，但 matched 8-worker control 同窗口自然变慢 `+23.77%`，校正后 `Δ=-9.60%`；不能宣称磁盘争用有效 |

## 保留的实现与数据

- `workload.py`：ResNet18/50 合成或文件输入训练负载、DDP、四阶段触发器和 14 个用户态 Case；每 rank 输出逐 step JSONL。
- `sidecar.py`：同卡 GPU、CPU、内存、磁盘独立进程注入；每次输出 `starting/ready/sample/signal/stopped/error` ground-truth JSONL。
- `remote_orchestrator.py`：默认 dry-run，通过 `ssh -J PJlab-muxi` 部署到 1–3 个 worker，拒绝已有 GPU 进程的节点，并行启动 torchrun、采集结果。
- `run_case.py`：27-Case 入口。14 个已实现 Case 可 dry-run/执行；其余 13 个根据 `cases.json` 明确拒绝，不会偷偷替换成低保真代理。
- `telemetry.py`：每 2 秒采集 `mx-smi` GPU 使用率、显存、HBM 指标以及 host load/memory。
- `analyze.py`：按最慢 rank 聚合作业级 step，输出 median/p95/p99、bootstrap CI、恢复度和 matched-control 校正结果。
- `cases.json`：27 个 Case 的位置、来源、权限、保真度、影响指标及集群可执行性单一事实源。
- `results/`：每次运行的 `orchestration.json`、训练日志、exit code、逐 step 指标、sidecar 真值、遥测和 `analysis.json`。

复现示例（默认只打印远端计划）：

```bash
python scripts/fail_slow/run_case.py \
  --case P2-SW-C --workers 40,41 --run-id reproduce-p2-sw-c
```

确认计划和节点空闲后才执行：

```bash
python scripts/fail_slow/run_case.py \
  --case P2-SW-C --workers 40,41 --run-id reproduce-p2-sw-c --execute
```

分析示例：

```bash
python scripts/fail_slow/analyze.py \
  results/pilot-P2-SW-C-20260720a/node-0/train/rank-00000.jsonl \
  results/pilot-P2-SW-C-20260720a/node-1/train/rank-00001.jsonl \
  --control \
  results/control-ddp-20260720a/node-0/train/rank-00000.jsonl \
  results/control-ddp-20260720a/node-1/train/rank-00001.jsonl
```

## 工程过程中的失败尝试

这些失败不算 Case 的 fail-stop 结果，但保留日志用于复现工程问题：

1. 第一轮双机基线的 torch rendezvous 成功、MCCL proxy connect 失败。原因是自动选到宿主 RoCE GID；固定 `net1 / xscale_0 / GID 5` 后双机 DDP 成功。
2. P2-SW-B 前两次在注册 DDP hook 时被 PyTorch 2.6 类型检查拒绝，尚未进入训练。移除 postponed annotation 并使用真实 `dist.GradBucket` 注解后，单机双卡 smoke 和双机正式 pilot 都成功。

## 论文主实验前仍需完成

1. 每个成功或部分成功 Case 至少 3 次独立重复，并随机化 fault/control 顺序。
2. 为 P1-SW-B 预注册 p99/tail 指标，不能用 median 判据；其他持续 Case 继续以 median 为主。
3. P1-SW-A、P3-SW-B 增加更长恢复窗并验证进程/worker 重启边界。
4. 文件加载 control 出现明显 epoch/phase 漂移；主实验应增大数据集、避免窗口跨 epoch，或按 epoch 分层比较。
5. 若要执行 P2-EXT，需平台方提供独占 fabric 窗口、RDMA traffic tool 以及可读的 HCA/交换机计数器。
6. HW 九项只有拿到厂商 FI 或管理员专用节点后才进入实验；软件代理不能进入 HW 根因分类准确率分母。
