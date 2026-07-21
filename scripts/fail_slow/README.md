# Fail-slow injection campaign

本目录定义 3×3“位置 × 来源”中的 27 个注入 Case。`cases.json` 是 Case 元数据的单一来源。纯注入阶段先建立独立 ground truth；`run_probing_eval.py` 和 `evaluate_probing.py` 再对其中实际形成 fail-slow 的 Case 做 Probing Eval-B pilot，不能用 Probing 自身的信号反过来证明注入成功。

## 当前环境边界

- MetaX C550-PL，每个 Volcano worker 8 卡，`torch 2.6.0+metax`，MCCL 提供 NCCL-compatible 接口。
- 容器没有 `CAP_NET_ADMIN`、`CAP_SYS_ADMIN` 或 `CAP_SYS_NICE`；sysfs 和 cgroup 控制文件只读；节点无 swap。
- `mx-smi set-dpm` 虽然存在，但尚未验证权限、作用域和恢复安全性，首轮实验禁止调用。
- RDMA 包括 xscale 4×200G 和 mlx5 2×100G。用户态发流不等于一定与训练流量共享瓶颈，必须由路由和端口计数证明。
- 同卡多进程策略尚未实测，因此 P1-EXT 三项为 `conditional`，preflight 失败即记为 skip。

`expected_on_metax_volcano.status` 有三种值：

- `runnable`：普通作业权限预计可以运行，但不保证一定产生显著 fail-slow。
- `conditional`：必须先满足 Case 中的 preflight；未满足时按 skip 处理。
- `skip`：首轮不运行，通常因为需要管理员、网络控制或厂商驱动/固件能力。

## 纯注入阶段

每个 Case 先只运行注入验证，流程固定为：

```text
matched healthy run
  → healthy warm-up
  → sham injection
  → healthy window
  → real injection window
  → recovery window
  → cleanup and artifact validation
```

这一阶段不启动自动诊断策略，也不能用 Probing 的判定结果充当注入 ground truth。注入器需要独立写出目标、参数、开始/结束时间、实际生效证据、撤销状态和退出码。训练负载至少记录 step time、吞吐、各 Rank 差异以及与 Case 对应的资源指标。

所有 sidecar 和系统控制脚本都必须：

1. 设置时间、内存、显存、流量或文件大小上限；
2. 在 `EXIT`、`INT`、`TERM` 时执行幂等 cleanup；
3. 保存修改前状态，结束后验证恢复；
4. 避免 OOM、watchdog timeout、进程退出、设备 reset 等 fail-stop；
5. 只使用作业已分配的 GPU、CPU、内存、磁盘和网络范围。

## 成功判据

“脚本执行成功”和“成功构造 fail-slow”是两件事。一次 Case 只有同时满足以下条件才记为成功：

1. **注入生效**：独立 ground truth 证明目标资源或软件路径确实发生了预期变化。例如 sidecar PID 存活、目标实现已切换、显存占用上升或指定 collective sequence 被命中。
2. **训练继续**：训练没有退出、OOM、设备丢失或 collective watchdog fail-stop，并完成完整注入和恢复窗口。
3. **性能受影响**：预注册的主要训练指标在注入窗口超过 matched healthy 的自然波动。pilot 阶段可暂用“效应超过健康 p95 或 bootstrap 置信区间不跨 0”；冻结主实验参数前再确定统一阈值。不能因为注入参数很大就默认有效。
4. **时间与目标一致**：影响发生在注入窗口，并命中指定 Rank、设备、模块、通信组或 Host 范围。
5. **可恢复**：撤销后主要训练指标回到健康置信区间；若不可恢复，标记为 unsafe/failed，而不是更强的 fail-slow。

典型反例：

- GPU sidecar 已启动，但 step time 没有超出健康波动：注入器成功，Case 构造失败。
- `tc` 返回成功，但 MCCL 走绕过 qdisc 的 RDMA 数据面：链路注入失败。
- 邻居申请了大量显存，但只改变 used bytes、没有影响训练：容量压力生效，但没有形成 fail-slow。
- 内存 sidecar 在无 swap 节点触发 OOM：这是 fail-stop，不能算 swap/reclaim fail-slow。

建议至少报告注入前、注入中、恢复期的 step-time median/p95、吞吐变化百分比和 target-vs-peer Rank skew；再附加 `cases.json` 中列出的类别指标。

## 批次策略

为减少 Case 之间互相污染，按以下批次运行：

1. **Batch 0：preflight**。只检查 PyTorch/MetaX 能力、GPU 可见性、同卡第二上下文、通信工具、路由、计数器和 scratch，不修改系统状态。
2. **Batch 1：确定性用户态 smoke**。优先运行 P1-SW-C、P2-SW-C、P3-SW-A、P3-SW-C、P3-EXT-A。它们不依赖特权，最适合验证 workload、触发器和 verifier。
3. **Batch 2：用户态工程 Case**。运行 P1-SW-A/B、P2-SW-B、P3-SW-B、P3-EXT-B；每个 Case 使用独立 worker，允许并行，但不得共享节点。
4. **Batch 3：同卡 Case**。仅在同卡多进程 preflight 成功后，串行运行 P1-EXT-A/B/C，避免显存和设备上下文残留影响下一项。
5. **Batch 4：互联争用**。P2-EXT-A/B/C 必须使用隔离节点和独立时段，彼此不并发，也不与其他网络 Case 并发；否则无法判断外部流量来自哪个注入器。
6. **Batch 5：存储 Case**。P3-EXT-C 在确认安全 scratch 和共享 block device 后单独运行，不与 checkpoint 或网络上传 Case 并发。
7. **Privileged/HW batch**。所有 `skip` 的 HW Case 只有在管理员提供专用节点、明确操作窗口、恢复方案和独立硬件 ground truth 后才能转为 conditional/runnable。

普通用户态 Case 可以跨不同 worker 并行；同一节点、同一 GPU、同一 NIC/HCA、同一 ToR 或同一 block device 上的 Case 不并行。每批先做 Loud 单次 smoke，再做至少 3 次 Loud 可重复性筛查，最后才校准 Quiet/Masked。

## 代理故障与论文口径

软件可以容易地制造“像硬件变慢”的结果，但这不等于注入了真实硬件故障：

- 降 power cap/DPM 是管理软件施加的能力限制，不是散热器、供电或芯片物理故障。
- `tc` 限速或 netem 是网络软件策略，不是光模块、lane 或交换端口硬件退化，而且可能完全绕不过 RDMA 数据面。
- `numactl`、CPU quota 或内存压力是软件配置/外部争用，不是 CPU、DIMM 或内存控制器故障。
- 后台 HBM kernel 是 P1-EXT，同卡显存争用不是 P1-HW 的 HBM 通道退化。
- 通信 shim 制造的设备间延迟属于 P2-SW，不能标成 PCIe/设备互联硬件故障。

因此，代理 Case 可以用于验证异常检出、位置定位、强度响应和训练影响曲线，但不得进入 HW/SW/EXT 根因分类准确率的 HW ground-truth 分母。只有厂商支持的安全 fault injection、独立硬件错误状态，或经过维修/替换闭环确认的自然故障，才能作为真实 HW Case。

## Probing Eval-B pilot

MetaX Probing wheel 通过 `--probing-wheel` 分发到远端，每个 Case 与等长零剂量对照成对运行：

```bash
python scripts/fail_slow/run_probing_eval.py \
  --probing-wheel /path/to/probing-0.2.5-...whl \
  --campaign evalb-probing-pilot \
  --cases all --worker-start 40 --max-parallel 4 --execute
```

训练 rank 在进程退出前把预声明 SQL 及结果写到 `probing-local-rank-*.json`；rank 0 另写 federation 查询。判分脚本只用 Probing 表产生检测和归因预测，之后才用注入日志核验效果、时间窗和对象：

```bash
python scripts/fail_slow/evaluate_probing.py \
  --source P1-SW-C=evalb-probing-pilot \
  --source P2-SW-B=evalb-probing-pilot
```

检测器先用 step 11–70 建立基线，阈值由 matched control 的监测段 Q99 冻结；5 个未采样 step observation 做 rolling median，至少 3 个连续异常 observation 才报警。当前是“训练过程中采集、进程退出前 SQL 固化、事后统一判分”，尚不是周期性在线 skill 告警；独立健康 FPR、实时告警时延以及每 Case 至少 3 次重复属于下一轮门禁。结果见 `PROBING-EVAL-B-RESULTS.md`。
