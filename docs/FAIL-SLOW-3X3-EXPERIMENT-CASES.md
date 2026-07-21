# Fail-slow 3×3 实验 Case 设计与软件注入可行性

> 状态：实验设计稿，尚未实测。
>
> 输入材料：`OUTLINE-v3.md`、`7.18-fail-slow分类.pdf`、`7.18-论点以及实验设计方式.pdf`。
>
> 目的：把“位置 × 来源”的 9 类 fail-slow 落成可执行案例，并区分“能制造相似症状”与“能忠实模拟真实根因”。本文中的强度、时长和重复次数均为试跑建议，不能在实测前写成论文结果。

## 1. 实验究竟要证明什么

论文的核心不是证明 Probing 能采到若干指标，而是验证：面对训练中途、随机位置、不同时间形态和不同掩蔽程度的 fail-slow，运行时开放查询是否比预置统计量更容易发现并正确定位问题，同时保持可接受的开销。

每个 Case 至少需要回答以下问题：

1. **存在性覆盖**：提前知道答案时，是否能写出一条查询链正确判断异常，并定位到正确的“位置 × 来源”类别？
2. **可达性覆盖**：只给通用诊断策略、不提供 Case 答案时，策略能否自行沿时间轴、机器/拓扑轴和栈层轴收窄到等价结论？
3. **透明性**：Probing 是否能在不修改训练代码、不重启训练进程的情况下接入或提升观测粒度？注入器修改训练代码不影响此定义，但必须与 Probing 的接入代价分开记账。
4. **回溯性**：异常被怀疑后才写判据，是否仍能查到异常前后的常驻历史信号？
5. **可前瞻性**：低成本历史信号不足时，能否不重启训练，在嫌疑 Rank 或未来窗口提升采集精度并得到完整证据？
6. **代价**：检测与定位成功率、FPR、`time-to-trigger`、`trigger-to-insight`、总 `time-to-insight`、数据量和训练扰动分别是多少？

## 2. 3×3 分类与辅助标签

### 2.1 位置轴

| 位置 | 定义 | 典型对象 |
|---|---|---|
| P1 芯片 | GPU/NPU 芯片内部能力 | compute、HBM、热、功耗、设备运行时 |
| P2 互联 | 芯片与主机、主机与主机之间的数据路径 | NVLink/PCIe、NIC/RDMA、交换机；额外记录 `intra-node`/`inter-node` |
| P3 主机 | Host 侧执行与资源 | CPU、内存、NUMA、OS 调度、磁盘、dataloader |

### 2.2 来源轴

| 来源 | 定义 | 判定重点 |
|---|---|---|
| HW | 该位置自身的硬件能力退化或故障 | 有设备/链路/主机硬件状态证据，而非只有“变慢” |
| SW | 该位置的软件实现、配置或算法缺陷 | 能追到训练/运行时/通信库/主机软件路径 |
| EXT | 该位置被别的 Job、容器、租户或非本训练组件占用 | 训练负载未增加，但共享资源被第三方消耗 |

在 9 类之上叠加以下标签，不再把它们当成新的位置类别：

- 时间形态：`gradual`、`burst`、`periodic`、`one-shot`、`step-change`。
- 可见性：`loud`、`quiet`、`masked`。
- 伪装：`misattributed-as-compute`、`misattributed-as-network`、`misattributed-as-host`。
- 合法负载：`legit-load`，只用于健康 FPR，不计入故障覆盖率。

## 3. “可模拟性”的分级规则

软件注入的难易程度和根因保真度必须分开报告。

### 3.1 注入难度

| 等级 | 定义 |
|---|---|
| 易 | 普通用户态脚本或训练钩子即可稳定触发；容易定时、定点、撤销和重复 |
| 中 | 需要 root、容器特权、MPS/共享卡、通信 shim、特定拓扑或平台工具 |
| 难 | 依赖固件/驱动/交换机能力，可能需要重启或存在稳定性风险，不适合批量自动化 |

### 3.2 根因保真度

| 等级 | 定义 | 能否计入 HW/SW/EXT 根因混淆矩阵 |
|---|---|---|
| 高 | 注入器直接制造该类根因，且能得到独立 ground truth | 可以 |
| 中 | 忠实复现主要性能路径，但缺少真实故障状态或部分硬件计数器 | 需单列“代理注入” |
| 低 | 只制造相似的延迟/带宽症状，真实来源实际上属于另一列 | 不可以，只能评估检出和位置定位 |

### 3.3 必须遵守的口径

例如，训练中途用 `nvidia-smi` 下调功耗墙，可以很好地模拟“芯片能力下降”，但真正的触发源是管理软件，不是风扇积灰或硅器件故障。因此它可以用于 P1 位置检出、强度扫描和查询时延评测，却不能直接声称系统识别出了真实 P1×HW 根因。P2×HW 的 `tc` 限速和 P3×HW 的 CPU 限频同理。

若论文要报告“真实根因层（HW/SW/EXT）× 判定根因层”的混淆矩阵，HW 三格至少需要以下之一：

- 已知自然故障，并通过替换/维修/厂商诊断闭环确认；
- 厂商支持的硬件/固件 fault injection，并能产生对应硬件状态或错误计数器；
- 把结论明确降级为“硬件能力退化的代理注入”，不计入来源分类准确率。

## 4. 统一实验协议

### 4.1 一次试验的时间线

```text
健康 warm-up
  → 随机选择注入时刻、目标 rank/节点/链路和强度
  → 注入并记录独立 ground truth
  → baseline/Probing 各自触发
  → 查询历史窗口并收窄位置
  → 必要时无重启提升未来窗口精度
  → 撤销注入
  → 验证性能恢复
```

注入必须在训练稳定后发生，不能从 `t=0` 就带病启动。注入器与检测器使用独立时钟日志，检测器不得读取注入配置。

### 4.2 强度不要只按注入器参数定义

不同平台上相同的功耗、限速或负载参数影响不同。先用 pilot 把强度校准成可观察效果，再冻结参数：

| 档位 | 操作定义 |
|---|---|
| Loud | 短窗口全局指标明显越过预注册阈值，所有合理方法都应发现 |
| Quiet | 单个短窗口不显著，但数分钟聚合后可稳定区分健康基线 |
| Masked | 全局/同侪 step 指标未越阈值，只有按 stage、rank、链路或资源层切片后显著 |

Masked 不应简单等价于“把注入调得非常弱”。优先用真实同步机制、PP 气泡、DP 等待传播或短暂 one-shot 来构造结构性掩蔽。

### 4.3 Ground truth 最小字段

每次运行保存一条机器可读记录：

```yaml
case_id: P2-EXT-B
seed: 42
target_rank: 17
target_host: node-03
target_resource: mlx5_0/port1
scope: inter-node
t_on_ns: ...
t_off_ns: ...
intensity: quiet
injector_command_or_commit: ...
injector_observation: ...
recovery_observation: ...
```

硬件代理还要保存注入前/中/后的独立设备读数，例如时钟、功耗、链路速率、端口错误、CPU 频率或内存带宽。不能用 Probing 自己的判定结果反过来充当 ground truth。

### 4.4 统一成功标准

- 检出成功：在规定超时内判断“存在异常”，且健康对照不触发。
- 时间定位成功：返回窗口覆盖真实注入区间，或起点误差低于预注册容差。
- 位置定位成功：Top-1/Top-k 命中目标 rank、节点、stage 或链路；必须预先固定 k。
- 来源定位成功：只对高保真 Case 计分，必须判到 HW/SW/EXT 正确列。
- 完整证据捕获：同时包含异常前 baseline、异常期证据和足以区分主要混淆来源的信号。
- 恢复成功：撤销注入或执行处置后，step time/MFU/拖尾回到健康置信区间。

### 4.5 分阶段控制实验预算

1. **可行性筛查**：27 个 Case 各做 Loud 档 3 次，先淘汰不稳定或无法撤销的注入。
2. **九格覆盖主矩阵**：每格选 1 个主 Case，做 Loud/Quiet/Masked、多随机时刻与位置；这是结构化覆盖率的主要分母。
3. **格内变体鲁棒性**：其余 Case 用较少重复验证结论不依赖单一注入配方。
4. **正文主场景**：从证据最完整的 3 个场景做更多重复、强度曲线和完整 Case Study；建议优先 P1×EXT、P3×SW、PP/collective 掩蔽相关场景。
5. **健康与合法负载**：使用相同运行时长做无故障基线和合法负载不均，报告 FPR。

最终重复次数应由 pilot 方差和统计功效决定，不应先在文档中写死。

## 5. 九格概览与主 Case 建议

| 类别 | 推荐主 Case | 软件注入 | 根因保真度 | 是否适合九格主矩阵 |
|---|---|---:|---:|---|
| P1×HW | P1-HW-A 功耗/频率墙渐进退化 | 中 | 中 | 可做位置与检出；来源准确率需单列代理 |
| P1×SW | P1-SW-A GPU allocator 碎片化 | 中 | 高 | 是 |
| P1×EXT | P1-EXT-A 同卡算力抢占 | 易/中 | 高 | 是；已有 NPU Block E 经验 |
| P2×HW | P2-HW-A 运行中链路带宽下降 | 易/中 | 中 | 可做互联位置；来源准确率需单列代理 |
| P2×SW | P2-SW-A 通信库 fallback transport | 中/难 | 高 | shim 稳定后可做 |
| P2×EXT | P2-EXT-A 邻居 AllReduce 持续争用 | 中 | 高 | 需要确保共享真实瓶颈 |
| P3×HW | P3-HW-A Host CPU 频率墙 | 中 | 中 | 可做主机位置；来源准确率需单列代理 |
| P3×SW | P3-SW-A Python 对象/张量泄漏→GC | 易 | 高 | 是，且适合回溯+前瞻 |
| P3×EXT | P3-EXT-A 同机 CPU 核心抢占 | 易 | 高 | 是 |

结论：SW 与 EXT 六格通常可以通过软件直接构造高保真根因；HW 三格容易模拟性能结果，却难以忠实模拟物理根因。论文必须把这两种覆盖率分开。

## 6. P1 芯片类 Case

### 6.1 P1×HW：芯片硬件退化

#### P1-HW-A：热墙/功耗墙导致渐进降频（主 Case）

- 真实场景：训练数小时后温度升高、散热退化或共享供电约束触发芯片降频。
- 注入：训练稳定后，通过 NVIDIA/Ascend 平台管理工具分阶段降低目标卡 power cap 或锁定较低频率；每次只改一个目标 Rank 对应设备，并在结束后恢复原配置。
- 时间形态：`gradual`；通过多级阶梯逼近连续下降。Masked 档放在 PP 的一个 stage，使额外计算时间部分被气泡或同步等待吸收。
- Ground truth：独立记录目标设备、命令生效时刻、实际时钟、功耗和温度；验证训练仍持续出 step。
- 预期证据：目标 Rank 的计算阶段变长；NCCL `send_gpu_wait_ns` 可能上升并把其他 Rank 表现成 victim；设备侧时钟/功耗变化用于区分网络问题。
- 可模拟性：**中等难度 / 中保真**。需要设备管理权限，注入稳定、可撤销，但模拟的是硬件能力受限，不是真实热故障。
- 用途限制：可进入 P1 检出和定位曲线；不应直接计入 HW 来源分类准确率。

#### P1-HW-B：间歇性时钟节流

- 真实场景：电源或散热条件周期性越界，设备短暂降频后恢复。
- 注入：在随机窗口内短时降低 power cap/频率，持续数十秒后恢复，周期与训练 step 不对齐。
- 时间形态：`periodic` 或 `burst`；适合测试时间平均和固定 profiler 挂窗的漏检。
- Ground truth：每次节流窗口及实际频率曲线。
- 预期证据：step p99 上升而长期均值变化较小；短时 stack/profiler 可能错过。
- 可模拟性：**中等难度 / 中保真**。易重复，但需要确认控制指令的生效延迟和平台最小时间粒度。

#### P1-HW-C：HBM 能力下降代理

- 真实场景：HBM 通道/控制器退化，使 memory-bound kernel 带宽下降。
- 注入优先级：①平台支持时锁低显存时钟；②使用厂商故障注入；③最后才用同卡高频访存 kernel 抢带宽。
- 时间形态：`gradual` 或 `step-change`；选择 memory-bound 模型层作为放大器。
- Ground truth：独立微基准测得的 HBM 带宽、显存时钟和注入窗口。
- 预期证据：memory-bound 模块变慢、compute-heavy 模块相对稳定；显存控制器利用率/带宽变化。
- 可模拟性：显存时钟控制为**中/难 + 中保真**；后台访存 kernel 为**易/中 + 低保真**，因为真实来源属于 P1×EXT。
- 用途限制：若采用后台 kernel，只能用于症状/位置定位，不能标为 HW ground truth。

### 6.2 P1×SW：芯片软件实现、配置或算法缺陷

#### P1-SW-A：GPU allocator 碎片化（主 Case）

- 真实场景：分配/释放顺序不当，碎片逐 step 累积，最终触发昂贵的整理、同步或重试，但尚未 OOM。
- 注入：在指定 step 后启用可控大小序列，交替持有和释放不同尺寸 tensor；固定总 live bytes，主要改变碎片率而不是有效工作量。
- 时间形态：`gradual → burst`。
- Ground truth：注入开关、分配序列、reserved/allocated 差值、碎片代理指标和整理暂停时刻。
- 预期证据：`python.torch_trace` 中 `allocated/cached` 趋势、模块级增量，`gpu.utilization` 设备显存趋势；现场高精度 profiler 验证同步/分配热点。
- 可模拟性：**中等难度 / 高保真**。训练进程注入逻辑容易写，但要避免直接 OOM，并确认暂停确由 allocator 而非新增计算引起。

#### P1-SW-B：罕见动态 shape 触发重编译/autotune

- 真实场景：训练中途第一次出现罕见 shape，触发 JIT、cuDNN/cuBLAS autotune 或缓存失配；缺陷版本还可能选择持续次优 kernel。
- 注入：绝大多数 step 使用固定 shape，随机时刻插入极少数新 padding 长度；分别构造 one-shot 编译和持续次优 kernel 两个子模式。
- 时间形态：`one-shot` 或 `step-change`。
- Ground truth：输入 shape、编译/autotune 日志、kernel 选择及缓存命中信息。
- 预期证据：单步异常可能被均值抹平；栈/未来高精度窗口可看到编译或算法选择路径。
- 可模拟性：**中等难度 / 高保真**。框架和版本差异较大，需要先确认缓存行为可重复。
- 负例：同样的罕见 shape 如果属于真实业务分布，应作为 `legit-load` FPR 对照，而不是自动判故障。

#### P1-SW-C：运行时切换到次优/非融合 kernel

- 真实场景：配置热更新、缓存污染或算子选择 bug 使某层在训练中途改用慢 kernel。
- 注入：在指定 step 后通过算子包装器、dispatcher 或框架配置把一个高频模块切换到功能等价但更慢的实现；确保输出数值一致。
- 时间形态：`step-change → persistent`，也可只对稀疏 step 开启形成 Quiet。
- Ground truth：切换事件、算子名、实现版本和数值一致性检查。
- 预期证据：特定 module/phase 持续变慢，而设备总体利用率和网络指标可能仍正常。
- 可模拟性：**中等难度 / 高保真**。需要模型/框架级注入点，但根因属于 P1 软件路径，标签清晰。

### 6.3 P1×EXT：芯片被第三方占用

#### P1-EXT-A：同卡算力抢占（主 Case）

- 真实场景：调度器或运维在训练稳定后把推理/评测任务放到同一设备。
- 注入：训练跑稳后启动独立 busy-loop/矩阵乘进程，持续固定时间；NPU 可复用文档中的 `npu_busy_preempt.py` 思路，GPU 需 MPS 或允许共享设备。
- 时间形态：`burst → persistent`。
- Ground truth：邻居 PID/容器、启动窗口、设备占用率和目标卡。
- 预期证据：目标 Rank step 排名恶化，同时设备总体算力利用率升高；训练进程自身工作量未增加。
- 可模拟性：**易到中等 / 高保真**。关键前提是平台允许同卡多进程并发。

#### P1-EXT-B：同卡 HBM 带宽争用

- 真实场景：邻居任务主要运行访存 kernel，算力占用不高但抢占 HBM 通道。
- 注入：启动独立的高频 copy/streaming kernel，控制 working set 和发射占空比；尽量不大量占用计算单元。
- 时间形态：`burst` 或 `periodic`。
- Ground truth：邻居进程、实测带宽、显存控制器利用率和注入窗口。
- 预期证据：memory-bound 训练层变慢，compute-heavy 层相对稳定；仅看 GPU compute utilization 可能误判。
- 可模拟性：**中等难度 / 高保真**。需要微基准校准“带宽占用”与“算力占用”的分离程度。

#### P1-EXT-C：显存容量压力但不 OOM

- 真实场景：同卡邻居临时申请大量显存，导致训练 allocator cache 回收、碎片整理或可用 workspace 下降。
- 注入：邻居进程在中途分阶段申请并持有显存，保留安全余量，结束后释放。
- 时间形态：`step-change` 或 `sawtooth`。
- Ground truth：邻居分配量、设备总显存占用和释放时刻。
- 预期证据：设备 used bytes 上升但训练 `allocated` 未同步增加；训练侧可能出现 allocator 延迟或算法 workspace 降级。
- 可模拟性：**中等难度 / 高保真**。需要严格防止 OOM/fail-stop，并固定框架 allocator 配置。

## 7. P2 互联类 Case

### 7.1 P2×HW：互联硬件退化

#### P2-HW-A：运行中链路带宽下降（主 Case）

- 真实场景：光模块温升、lane 退化或重协商使链路从高带宽降到低带宽。
- 注入：对目标 inter-node 路径在训练中途用 `tc` rate limit/qdisc 下调带宽；分阶段从健康带宽降到不同档位。
- 时间形态：`gradual` 或 `step-change`。
- Ground truth：qdisc 配置与生效时间、独立带宽探测、目标 NIC/路径。
- 预期证据：目标通信组 collective 执行时间/算法带宽下降；拓扑切片比全局 step 更明显。
- 可模拟性：**易到中等 / 中保真**。以 TCP/RoCE 路径为主；原生 IB/RDMA 是否经过 `tc` 取决于平台。不会自然产生真实光模块错误或降速计数。
- 用途限制：可验证 P2 位置和强度响应，HW 来源结论必须标“链路能力代理”。

#### P2-HW-B：丢包、重传或排队抖动代理

- 真实场景：误码率升高、连接器不稳定或交换端口异常导致重传与尾延迟。
- 注入：在支持的网络路径上用 `tc netem` 注入低比例 loss、delay 和 jitter，并扫描持续/间歇模式。
- 时间形态：`periodic`、`burst` 或 `quiet`。
- Ground truth：注入参数、NIC/交换端口计数器、端到端 RTT/带宽探针。
- 预期证据：collective p99 和网络 wait 增长；若只在部分路径发生，全局均值可能被掩蔽。
- 可模拟性：**中等难度 / 中保真**。对 TCP 较容易；RoCE/IB 数据面可能绕过 qdisc，需要真实交换机或 NIC 支持。

#### P2-HW-C：intra-node PCIe/NVLink 能力下降

- 真实场景：PCIe link retrain、lane 降级或 NVLink 接触不良导致 P2P 带宽下降。
- 注入优先级：①厂商支持的链路降级/错误注入；②受控 PCIe link speed/retrain；③通信 shim 人为限制 intra-node P2P。
- 时间形态：`step-change` 或 `intermittent`。
- Ground truth：链路宽度/速率、P2P 微基准、目标设备对。
- 预期证据：只影响同机特定设备对，inter-node HCA 指标正常。
- 可模拟性：**难 / 中或低保真**。PCIe 操作可能有稳定性风险；shim 限速的真实来源是 P2×SW，不能计入 HW 来源混淆矩阵。
- 建议：除非测试平台有安全的厂商能力，否则放附录或只做现象代理。

### 7.2 P2×SW：互联软件缺陷

#### P2-SW-A：通信库触发 fallback transport（主 Case）

- 真实场景：一次健康检查异常后，NCCL/HCCL 静默从高速路径切换到低速备用路径并持续运行。
- 注入：在通信 shim/plugin 中于指定 collective sequence 触发一次 health-check failure，强制后续操作选择备用 transport。
- 时间形态：`step-change → persistent`。
- Ground truth：触发 sequence、切换前后 transport/algo/proto 和插件日志。
- 预期证据：消息大小不变但 `nccl.coll_perf` 的 algo/proto/带宽改变；硬件端口健康指标未出现对应故障。
- 可模拟性：**中到难 / 高保真**。需要稳定的 NCCL/HCCL 扩展点和版本适配，但根因分类准确。

#### P2-SW-B：collective 算法阈值选择错误

- 真实场景：message size 跨越 Ring/Tree 或协议切换阈值后选择次优算法。
- 注入：在中途切换固定的消息大小档位，或由 shim 对指定 communicator 强制选择已知次优算法；用离线微基准确认该算法在当前拓扑上更慢。
- 时间形态：`step-change → persistent`。
- Ground truth：消息大小、algo/proto、communicator、微基准最优算法。
- 预期证据：特定大小/通信组退化，链路总负载和硬件健康正常。
- 可模拟性：**中等难度 / 高保真**。如果只改变真实业务 tensor shape，可能属于合法工作量变化；主实验应强制错误选择并保持通信字节可比。

#### P2-SW-C：特定 collective/sequence 的软件延迟

- 真实场景：通信运行时锁竞争、buffer resize、progress thread bug 或一次性初始化使少数 collective 异常慢。
- 注入：在 wrapper/shim 中只对指定 op、communicator、rank 和 sequence 增加可控延迟，或触发一次 buffer 重分配。
- 时间形态：`one-shot`、`periodic` 或 `quiet`。
- Ground truth：匹配规则、延迟、命中的 sequence 和调用栈。
- 预期证据：硬件带宽/错误计数正常，异常集中在固定软件路径；one-shot 测试固定窗口 profiler 的捕获率。
- 可模拟性：**易到中等 / 高保真**。纯 sleep 过于人工，优先使用锁竞争或真实 buffer resize；否则只用于检测机制单元测试。

### 7.3 P2×EXT：互联被第三方占用

#### P2-EXT-A：邻居 Job 持续 AllReduce 压力（主 Case）

- 真实场景：共享交换机/NIC 上另一训练任务中途进入通信密集阶段。
- 注入：在共享真实瓶颈的节点/端口启动独立 all-reduce 或网络带宽 sidecar，逐级提高占空比和流量。
- 时间形态：`burst → persistent`。
- Ground truth：邻居 Job 流量、路径、端口利用率、启动/停止窗口。
- 预期证据：训练 collective 变慢、端口总流量上升，但目标训练 bytes/调用模式不变。
- 可模拟性：**中等难度 / 高保真**。必须验证两个 Job 确实共享目标 bottleneck；只共享交换机名称不够。

#### P2-EXT-B：邻居 checkpoint/对象存储突发上传

- 真实场景：同节点或同 ToR 的租户突然上传 checkpoint，占满 NIC 数十秒。
- 注入：训练中途单次或周期性启动大文件上传/下载，限制磁盘侧不成为主瓶颈。
- 时间形态：`one-shot burst` 或 `periodic`。
- Ground truth：传输字节、吞吐、目标接口和时间窗口。
- 预期证据：短时 collective 尾延迟上升；长窗口平均可能无明显变化。
- 可模拟性：**容易 / 高保真**，前提是存储流量与训练通信共用目标 NIC/交换路径。

#### P2-EXT-C：多源 incast/ECN/PFC 压力

- 真实场景：多租户流量在同一接收端或交换端口形成 incast，引发 ECN/CNP/PFC 和队列放大。
- 注入：多个 sidecar 在随机同步窗口向共享目标发流，控制 fan-in 数量与发送节奏。
- 时间形态：`burst`、`periodic`，天然适合 Masked。
- Ground truth：发送者集合、端口队列/ECN/CNP 计数、时间窗口。
- 预期证据：部分路径/通信组 p99 恶化，`rdma.mlx_hca` 中 ECN/CNP 类计数变化。
- 可模拟性：**中到难 / 高保真**。需要多节点和可观测交换/NIC，普通单机环境难以复现。

## 8. P3 主机类 Case

### 8.1 P3×HW：主机硬件退化

#### P3-HW-A：Host CPU 温度/频率墙（主 Case）

- 真实场景：主机散热退化导致 CPU 频率下降，dataloader、通信 progress 或 Python 主线程变慢。
- 注入：训练稳定后逐级限制目标主机 CPU 频率或功耗；只作用于承载目标 Rank 的 NUMA/socket，尽量保持 CPU affinity 不变。
- 时间形态：`gradual`。
- Ground truth：实际 CPU 频率、温度/功耗、受影响 socket 和注入窗口。
- 预期证据：主机侧 phase/wchan/CPU 时间变化，GPU 可能出现空闲，网络成为受害者而非根因。
- 可模拟性：**中等难度 / 中保真**。需要 root/cpufreq 支持；模拟能力下降而非真实散热故障。

#### P3-HW-B：Host 内存带宽/延迟能力下降

- 真实场景：内存控制器、DIMM 或 NUMA 路径退化，使 dataloader/pinned-memory copy 变慢。
- 注入优先级：①平台支持的内存频率/带宽控制；②Intel RDT/MBA 等资源控制；③受控远端 NUMA 分配作为低保真代理。
- 时间形态：`step-change` 或 `gradual`。
- Ground truth：STREAM 类微基准、NUMA 位置、内存带宽/延迟和配置变更。
- 预期证据：主机内存路径变慢、GPU 等待输入，训练计算 kernel 本身正常。
- 可模拟性：**中到难 / 中或低保真**。资源控制属于软件管理，NUMA 迁移更接近配置问题；来源结论需单列代理。

#### P3-HW-C：Correctable ECC/内存控制器异常

- 真实场景：correctable error 累积导致额外延迟或保护动作，但系统仍继续运行。
- 注入：仅在厂商/内核提供安全、可恢复的 error injection 时执行；否则寻找已知自然故障节点并用更换硬件闭环验证。
- 时间形态：`gradual → step-change`。
- Ground truth：EDAC/MCE/厂商错误计数和维修/替换结果。
- 预期证据：`process.kmsg` 或外部硬件日志与主机性能下降对齐。
- 可模拟性：**困难 / 高保真时才有论文价值**。用大内存分配和 `mlock` 只能模拟 swap/内存压力，真实分类属于 P3×EXT 或 P3×SW，不能标为 HW。
- 建议：不作为默认自动化 Case，除非平台已有正式 fault-injection 支持。

### 8.2 P3×SW：主机软件缺陷

#### P3-SW-A：Python 对象/张量泄漏→GC 骤停（主 Case）

- 真实场景：每 step 多保留少量引用，前期正常，跨过 GC/cgroup/allocator 阈值后出现明显暂停。
- 注入：在训练中途开启速率可控的引用累积器；CPU 版本累积 Python 对象，GPU 版本保留未 `detach()` 的小 tensor。Loud/Quiet 通过泄漏速率和对象图复杂度调节。
- 时间形态：`gradual → burst`；单 Rank 注入可形成 Masked。
- Ground truth：开启时刻、每 step 泄漏量、对象类型、RSS/allocated、GC callback 和暂停时长。
- 预期证据：`cpu.utilization.rss_kb` 或 `python.torch_trace.allocated` 在暂停前单调增长；暂停时栈位于 GC/allocator；跨 Rank 等待传播用于验证误归因风险。
- 可模拟性：**容易 / 高保真**。最需要控制的是避免 OOM/fail-stop，并把真实工作量增加与内存管理开销分离。
- 支柱价值：历史趋势支持回溯；触发后再开对象扫描/完整栈支持可前瞻升级；无需重启支持 Transparent。

#### P3-SW-B：dataloader worker 缓存泄漏

- 真实场景：某 worker 每个 epoch 不释放 decode/prefetch 缓存，最终 GC、swap 或 IPC 阻塞。
- 注入：只给指定 worker 在指定 epoch 后开启缓存不释放逻辑，保持样本内容和 batch 数不变。
- 时间形态：`gradual → burst`。
- Ground truth：worker PID、缓存大小、RSS、队列深度和阻塞时刻。
- 预期证据：目标 worker/主机 RSS 上升，训练主线程栈等待 dataloader/IPC，GPU 出现输入饥饿。
- 可模拟性：**中等难度 / 高保真**。多进程指标关联和 worker 生命周期要固定，否则重复性较差。

#### P3-SW-C：训练内后台线程的周期性 GIL/日志阻塞

- 真实场景：日志、checkpoint 元数据、监控或 Python callback 在累计到阈值后周期性持有 GIL 或做同步 IO。
- 注入：在训练进程内部按记录数阈值触发一次大批量序列化/日志 flush；保持写入目标可控，分别构造 CPU/GIL 和 IO 子模式。
- 时间形态：`periodic` 或 `one-shot`。
- Ground truth：线程名、触发计数、GIL/IO 区间和调用栈。
- 预期证据：主线程/worker wchan 和 Python 栈指向日志/序列化路径，设备利用率短时下降，网络等待是传播症状。
- 可模拟性：**容易 / 高保真**。要明确该 agent/线程属于训练软件栈；若是独立第三方容器，应归 P3×EXT。

### 8.3 P3×EXT：主机被第三方占用

#### P3-EXT-A：同机 CPU 核心抢占（主 Case）

- 真实场景：另一容器中途启动 CPU 密集任务，抢占 dataloader 或通信 progress 线程所在核心。
- 注入：定时启动 `stress-ng --cpu N` 或 `taskset` 绑定的 busy 进程；分别构造共享核心和不同 NUMA 核心对照。
- 时间形态：`burst → persistent`。
- Ground truth：邻居 PID/cgroup、CPU affinity、利用率和启动窗口。
- 预期证据：训练线程 involuntary context switch/CPU 供给恶化，GPU 空闲增加；按 host 聚合比全局吞吐更清楚。
- 可模拟性：**容易 / 高保真**。无需改训练代码，撤销简单，适合作为处置闭环候选。

#### P3-EXT-B：同机内存压力与 swap

- 真实场景：邻居容器突然分配大量内存，触发 reclaim/swap，训练进程 page fault 和 host-to-device 准备变慢。
- 注入：在受 cgroup 限制的邻居进程中逐级申请并触碰内存，保留安全余量；必要时用 `mlock` 模拟不可回收内存，但避免 OOM killer。
- 时间形态：`gradual → step-change`。
- Ground truth：邻居 RSS、cgroup memory events、swap/reclaim/page-fault 计数和窗口。
- 预期证据：训练 RSS 未明显增加但系统内存压力上升，wchan/page fault/step time 对齐；可与 P3-SW-A 自身泄漏区分。
- 可模拟性：**容易到中等 / 高保真**。系统级内存指标是定位 EXT 来源的必要前提。

#### P3-EXT-C：同机磁盘 IO 争用

- 真实场景：邻居容器持续写盘或 checkpoint，与训练数据预读/本作业 checkpoint 共用设备。
- 注入：训练稳定后用 `fio` 或受控文件写入制造读写压力；分别绑定共享磁盘和独立磁盘做因果对照。
- 时间形态：`burst → persistent` 或 `periodic`。
- Ground truth：邻居 IO 吞吐/IOPS、设备队列、目标 block device 和窗口。
- 预期证据：dataloader/checkpoint 栈和 IO wait 增长，GPU 出现输入饥饿；独立磁盘对照不应触发。
- 可模拟性：**容易 / 高保真**。必须避免页缓存把压力变成纯内存案例，并确认训练确实访问同一存储路径。

## 9. 每类案例的 Probing 证据计划与当前信号缺口

动态查询不能恢复未采集的字段。下表区分当前仓库已有的主要信号和论文若要做“来源级定位”仍需补齐的证据。

| 类别 | 可用的主要 Probing 信号 | 关键补充/独立证据 | 当前能稳妥声称什么 |
|---|---|---|---|
| P1×HW | `python.torch_trace`、`gpu.utilization`、`nccl.proxy_ops.send_gpu_wait_ns` | 温度、频率、功耗、ECC、HBM 实测带宽 | 能定位计算侧退化；没有硬件状态时不能稳妥判 HW |
| P1×SW | `python.torch_trace`、`python.backtrace`、`gpu.utilization`、按需 profiler | allocator/JIT/算法选择日志 | 可定位 module/运行时软件路径；backtrace 是瞬时而非历史 |
| P1×EXT | 训练 step/module + 设备总利用率/显存 | 邻居进程/容器的设备归属与利用率 | 双信号可提示外部争用；精确指认邻居需系统侧证据 |
| P2×HW | `python.comm_collective`、`nccl.coll_perf`、`nccl.proxy_ops`、`rdma.mlx_hca` | 光模块、链路速率、CRC/FEC/重传、交换端口状态 | 能定位通信路径；无硬件错误状态时只能称链路能力退化 |
| P2×SW | `nccl.coll_perf.algo/proto`、proxy wait、backtrace | 通信库/shim 事件日志 | 可以把硬件健康与算法/transport 切换区分开 |
| P2×EXT | collective/NCCL + HCA 端口流量、ECN/CNP | 邻居 Job 流量归属、交换机队列 | 能看到共享 fabric 压力；精确归属租户需外部证据 |
| P3×HW | `cpu.utilization`、`cpu.tasks`、`process.kmsg` | CPU 频率/温度、EDAC/MCE、内存带宽 | 能定位 host 侧；无硬件计数时不能稳妥判 HW |
| P3×SW | CPU/RSS、wchan、`python.backtrace`、`python.torch_trace` | GC callback、对象分类、worker/线程关联 | 泄漏趋势可回溯；对象/栈深查主要是前瞻或瞬时证据 |
| P3×EXT | 训练进程 CPU/RSS/wchan | 系统级/cgroup CPU、内存、IO 与邻居 PID | 仅看训练进程不足以证明 EXT，需节点级资源归属 |

特别注意：`python.backtrace` 是查询时现场抓取，不是历史全量栈。因此它属于触发后的即时/前瞻证据；回溯论证应依赖异常前已经常驻产生的 step、module、collective、CPU/RSS、GPU、NCCL/RDMA 等历史数据。

## 10. 各 Case 如何服务论文三支柱

### 10.1 Coverage Breadth

- 以 9 个主 Case 为一级分母，以 27 个变体为二级分母。
- 报告存在性覆盖率、自动策略可达性覆盖率及两者差值。
- 只对高保真 Case 报告 HW/SW/EXT 来源混淆矩阵；硬件代理另列。
- 用 `P1-SW-B one-shot`、`P2-EXT-C path-local`、PP stage Masked 等结构性 Case 展示固定聚合的盲区。

### 10.2 Transparent

- 训练在没有 Probing 的情况下先运行，再 attach；记录 attach 时间和训练扰动。
- 异常后通过热配置提升 TorchProbe/NCCL/profiler 粒度，不重启训练；记录配置生效时延。
- 将常驻、轻量栈、完整 profiling 的开销与各自捕获率放在联合图中。
- 在 P3-SW/EXT 中额外验证观测系统自身不会成为主机 fail-slow 根源。

### 10.3 Retroactive + Prospective

- 渐进 Case（P1-HW-A、P1-SW-A、P3-SW-A、P3-EXT-B）用于证明异常后写判据仍能查询异常前趋势。
- one-shot Case（P1-SW-B、P2-SW-C、P2-EXT-B）用于测固定 schedule profiler 的捕获率边界。
- 触发后只对嫌疑 Rank/时间窗升级，比较发现耗时、数据量和训练扰动。
- 分别报告 `time-to-trigger` 和 `trigger-to-insight`；触发信号在 Masked 档消失时必须承认触发悖论，不把 oracle/人工触发写成自动检出。

## 11. Baseline 与对照设计

所有 Case 使用相同底层信号和预注册观测预算，至少比较：

1. 全局吞吐/step time + 固定阈值；
2. 时间平均/Rank 同侪统计；
3. 可复现时使用 Greyhound BOCD+V 或等价变点检测；
4. 固定 schedule profiler/Nsight 短窗，分别报告 oracle 窗口和未知窗口；
5. Probing 研究者手写查询链；
6. Probing 通用自动收窄/升级策略。

每个故障 Case 配两个对照：

- matched healthy：相同训练、时长、随机种子，不启动注入器；
- sham injection：执行相同控制链路但不改变资源，用于排除注入脚本自身的控制面扰动。

另外加入合法负载负例，例如 MoE 路由不均、真实动态 shape 或 PP 分区不等长，专门测 FPR。不能把所有局部变慢都当作故障。

## 12. 论文呈现建议

### 12.1 主表

使用“系统 × 27 Case”的能力矩阵，格子含义统一为：

- ✓：在未知窗口条件下检出并正确定位到预注册层级；
- △：只能检出、需要 oracle 窗口、只能定位位置不能定位来源，或仅在 Loud 档成功；
- ✗：在规定预算和超时内失败。

表旁单列 Case 的根因保真度，避免代理硬件故障造成虚假覆盖。

### 12.2 主曲线

- 检测成功率 vs Loud/Quiet/Masked 或连续注入强度；
- 时间/Rank/来源三级定位成功率；
- 研究者手写查询 vs 自动策略的可达性差距；
- FPR 与检测率并列；
- 捕获率 vs 数据量/训练开销；
- `time-to-trigger`、`trigger-to-insight` 分解。

### 12.3 建议的三个正文 Case Study

1. **P1×EXT 同卡算力或 HBM 争用**：高保真、已有 Block E 经验，适合做“定位—杀邻居进程—恢复”闭环。
2. **P3×SW 对象/张量泄漏→GC**：天然具备渐进历史、骤停和跨 Rank 掩蔽，能同时支撑 Coverage、Retroactive/Prospective 和 Transparent。
3. **PP stage + P2/P1 局部退化的 Masked Case**：PP≥4、多 micro-batch，复现固定 iteration/变点检测沉默，突出拓扑查询的增量价值。

P2×HW 链路限速和 P1/P3×HW 代理适合作为强度曲线或附录覆盖；只有在硬件 ground truth 完整时再升级为正文根因案例。

## 13. 实施优先级

### P0：先做，风险低且论文价值高

- P1-EXT-A 同卡算力抢占；
- P3-SW-A Python 对象/张量泄漏→GC；
- P3-EXT-A CPU 核心抢占；
- P2-EXT-B checkpoint 突发上传；
- P1-SW-B rare-shape one-shot；
- 合法负载 FPR 对照。

### P1：需要 shim、共享拓扑或较多工程工作

- P1-SW-A allocator 碎片化；
- P1-EXT-B HBM 带宽争用；
- P2-SW-A/B/C；
- P2-EXT-A/C；
- P3-SW-B；
- PP≥4 Masked 组合场景。

### P2：硬件代理或高风险平台能力

- P1-HW-A/B/C；
- P2-HW-A/B/C；
- P3-HW-A/B/C。

P2 不代表这些场景不重要，而是软件注入通常只能提供中/低保真代理。应先确认权限、可撤销性、独立硬件 ground truth 和分类口径，再投入大规模重复实验。

## 14. 执行前检查清单

- [ ] Case 的位置和来源是正交定义的，没有把注入器本身的来源误标为 HW。
- [ ] 训练先有健康 baseline，注入时刻和目标对检测器保密。
- [ ] 注入不会直接造成 OOM、进程退出、watchdog timeout 等 fail-stop。
- [ ] 有独立 ground truth，且包含开始、结束、强度、目标和恢复。
- [ ] Loud/Quiet/Masked 是按观测效果校准，不只是随意选三个命令参数。
- [ ] baseline 可见信号、窗口信息、调参预算、暂停/重启权限一致。
- [ ] 同时跑 matched healthy、sham injection 和 legit-load FPR 对照。
- [ ] 区分检测、时间定位、位置定位和来源定位，不用一个“成功”掩盖差异。
- [ ] 区分 `time-to-trigger` 与 `trigger-to-insight`。
- [ ] 回溯证据确实在判据写下前已经生成；瞬时 backtrace 不冒充历史栈。
- [ ] 报告常驻、查询和升级阶段的 p50/p95/p99 开销与数据量。
- [ ] 代理 HW Case 不进入高保真来源混淆矩阵。
