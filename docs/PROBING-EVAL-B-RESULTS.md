# MetaX Probing × fail-slow Eval-B pilot 结果

日期：2026-07-20。环境：PJlab-muxi，MetaX MXC550-PL，PyTorch
`2.6.0+metax3.3.0.2`。Probing 使用
[`GongHening/probing`](https://github.com/GongHening/probing) 提交 `d76adb3`、版本
0.2.5；实验 wheel SHA-256 为
`f63fdea314f7f6e81558d0b68cff9a65a444ac1b57b0de2f08ad6432533f3631`。

## 结论

本轮共执行 10 个候选 Case 的 fault/control 配对。用独立训练 step 指标重新验证后，7 个主运行仍满足“控制校正 median 至少慢 3%，且 bootstrap 95% CI 下界大于 0”，因此进入本 pilot 的真实正例分母；另外 3 个不再有显著 fail-slow 效应，不能算作 Probing 漏检。

在这 7 个真实正例上，五级累计结果为：

| 层级 | 含义 | 达到该级的 Case |
|---|---|---:|
| ① | 检出异常 | 7/7 |
| ② | 预测异常窗覆盖至少 50% 可观测注入 step | 6/7 |
| ③ | 对象正确：rank/device/通信组 | 5/7 |
| ④ | 根因层正确：通信/软件/负载等 | **5/7** |
| ⑤ | 给出对象和最小干预，且撤销后恢复 | **1/7** |

所以本 pilot 的 `M=5/7`，而不是论文最终的 `M/27`。27 类中的硬件退化、互联外部争用等 20 类尚没有可用的真实注入正例，不能把“没跑”写成 Probing 不覆盖。

10 个 matched healthy control 在当前判据下均没有形成连续报警窗（0/10）。但同一个 control 同时用于阈值校准与这一检查，因此 0/10 **不是无偏的健康假阳性率**；正式实验必须增加独立 control repeats。

## 主结果

`Δ` 是 fault/control difference-in-differences。最高等级按 ①→⑤ 严格逐级累计，不能跳级。

| Case | 注入内容 | `Δ median`（95% CI） | Probing 预测窗 / 注入窗召回 | 最高等级 | 标签盲 Probing 证据与判断 |
|---|---|---:|---|---:|---|
| P1-SW-C | rank 1 增加逻辑等价的冗余 GPU kernel | +7.76%（+3.50%, +13.28%） | 87–90、130–132 / 9% | ① | 检出短异常，但没有覆盖大部分 71–130；因此即使知道真实根因也不能继续判对象/根因 |
| P1-EXT-A | device 1 上外部矩阵乘争抢算力 | +24.59%（+19.02%, +47.54%） | 74–134 / 96% | ④ | 不读取 sidecar 时间窗，整段 GPU 表中 device 1 相对 control 的最大利用率增量为 85 pct-pt，领先次高设备 62 pct-pt；预测为 device 1 的 GPU resource load。不能给竞争 PID |
| P1-EXT-B | device 1 上外部 streaming-copy 争抢 HBM | +29.73%（+21.00%, +37.81%） | 87–134 等 / 74% | ④ | device 1 最大利用率增量 34 pct-pt，领先次高设备 13 pct-pt；正确定位 device 1 / load 层。`mx-smi` 不提供 memory-controller util，无法进一步区分算力与 HBM 压力 |
| P2-SW-B | 每个 bucket 的 1 次 AllReduce 拆成 32 次 | +60.10%（+51.32%, +66.15%） | 73–135 / 96% | ⑤ | 两 rank 的每 step collective 次数均从 1→32，通信耗时中位数约从 0.164 ms→3.24/3.60 ms；定位 DDP communicator 和通信软件层。最小干预为恢复每 bucket 一次 AllReduce，恢复段回到基线附近 |
| P2-SW-C | rank 1 在 AllReduce 前 sleep 20 ms | +100.89%（+95.15%, +110.43%） | 71–146 / 100% | ② | step 明显变慢，但两 rank 都仍为 1 次 collective，wrapper 内耗时保持约 0.16–0.17 ms；延迟发生在被包装调用之前，MCCL 又无 peer-wait 分解，无法从现有表区分 culprit rank 1 和同步受害 rank 0 |
| P3-SW-A | rank 1 Python 对象增长并强制 GC | +354.76%（+340.01%, +364.99%） | 74–134 / 96% | ④ | fault/control 校正后的跨 rank 最大 RSS 偏斜为 406 MiB，自动选择 rank 1 host process；判断为 host-side software/memory growth。缺少安全 Python 栈/GC 表，不能给出精确对象类型和可操作调用点 |
| P3-SW-C | rank 1 同步 JSON、flush、fsync | +90.62%（+81.72%, +106.12%） | 74–137 等 / 96% | ④ | 最大异常窗中 rank 1 的 DDP module slowdown 经 control 校正为 +7.43%，rank 0 为 -2.39%；collective 次数无异常，定位 rank 1 host-side path，并归到 software/synchronous blocking。没有栈或 I/O syscall 表，不能确定是哪个日志调用 |

这里的归因预测不是按 Case ID 选择答案。判分脚本按固定顺序检查：collective 调用数异常 → GPU 设备离群 → fault/control 的进程 RSS rank-skew → module rank-skew 与正常 collective 的残差。Case 标签只在预测完成后用于核对对象和根因层。

## 没有进入正例分母的 3 个候选

| Case | 当前配对结果 | Probing 结果 | 处理方式 |
|---|---:|---|---|
| P1-SW-A | +2.85%，CI [-1.31%, +6.89%] | 只在恢复段 135–137 报警，与注入窗不重合 | 注入真值存在，但当前无显著持续 fail-slow；不计漏检，也不计覆盖成功 |
| P1-SW-B | -2.22%，CI [-5.38%, +3.15%] | 无连续报警 | 动态 shape tail 效应未复现；排除正例分母 |
| P3-SW-B | +0.31%，CI [-2.58%, +4.55%] | 无连续报警 | worker cache 泄漏没有形成当前训练负载的显著减速；排除正例分母 |

P1-SW-C 另做了一次补采 `device_id` 的独立配对：点估计 +11.83%，但 CI
[-8.14%, +16.38%] 跨 0，异常窗召回 42.6%。因此 P1-SW-C 当前是 **1/2 次显著**，重复性不足；主表保留首次预定运行用于展示 pilot 判分，但正式论文不能据此宣称稳定覆盖。

## 判据和防止标签泄漏

1. 每次训练 190 step：10 warmup、60 pre、60 inject、60 recovery。P1/P3 使用单机 2 rank；P2 使用双机、每机 1 rank。
2. Probing 在进程启动时以 `PROBING=2` 激活；TorchProbe 为 10% sampling、shadow 4:1。没有使用尚未完整验证的 runtime attach。
3. `python.torch_step_timing.local_step - 1` 与 workload step 对齐。sampled profiler step 不进入 detector，避免把采样开销当故障。
4. 每个 rank 先用 step 11–70 的中位数归一化；matched control 的监测段 Q99 冻结阈值，并设置至少 1.05 的下限。
5. 对 5 个未采样 observation 做 rolling median；至少 3 个连续 observation 超阈值才产生窗口。预测完成后才打开真实注入窗 71–130 计算召回。
6. fault 是否进入分母只看独立 workload JSONL：`Δ≥3%` 且 bootstrap CI 下界大于 0；不能用 Probing 报警充当注入 ground truth。

## MetaX 适配实际可用范围

本轮真实验证了：MetaX GPU discovery/利用率、CPU process、Torch step timing、module trace、`python.comm_collective`、单机与两节点 federation。双机 P2 Case 的 rank 0 global 查询能汇总两个 rank。

平台限制直接影响本轮覆盖上限：

- MCCL 没有 NCCL 2.26 profiler ABI，因此不存在 `nccl.proxy_ops`、network wait 和 peer wait 分解。P2-SW-C 正是由此只能到②。
- `mx-smi` 的 memory-controller util 为 sentinel `-1`，所以 P1-EXT-A/B 能判 GPU load，却不能仅凭设备表可靠地区分 compute 与 HBM contention。
- MetaX 默认禁用与 MACA 冲突的 SIGUSR2 handler；本轮没有安全的非主线程 Python 栈证据，P3 软件 Case 无法到⑤。
- 使用的是启动时激活，不是 `probing -t PID inject`；runtime attach 仍需单独门禁。

## 运行产物与复现

- `run_probing_eval.py`：分配互斥 worker、成对运行 fault/control、分发固定 wheel。
- `probing_capture.py`：保存 SQL 文本、schema 和每 rank/local+global 查询结果。
- `evaluate_probing.py`：重新验证注入效应，做标签盲检测/归因和五级判分。
- `results/probing-eval-b-pilot.json`：机器可读的阈值、窗口、效应、证据和总计。
- 主 campaign：`evalb-probing-pilot-20260720a`；SSH 瞬态失败的两对由 `evalb-probing-pilot-retry-20260720a` 补齐；设备编号补采为 `evalb-probing-pilot-gpu-20260720a`；P1-SW-C 重复为 `evalb-probing-pilot-gpu2-20260720a`。

当前结果应写成 **functional pilot**，不应直接放进论文摘要。升级成 Eval-B 主实验至少还要：每 Case 三档剂量 × ≥3 repeats、独立 healthy controls、冻结的跨重复阈值、实时轮询告警时延、竞争方法同预算对比，以及得到管理员/厂商支持后扩展剩余 20 个 Case。
