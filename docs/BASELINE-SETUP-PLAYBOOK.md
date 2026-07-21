# Baseline 实操准备手册：5 个开源系统怎么 setup、喂什么、比什么

> **这份文档干什么**：不是综述，是**上手前的实操准备**。我们很快要在集群上跑对照实验，这份手册让每个 baseline"怎么装起来、喂什么输入、调什么参、输出什么、和我们哪个实验比哪个指标"都有数，拿着就能干。
>
> **配套**：指标与实验安排见 `CLAIM-PILLARS-METRICS-AND-EXPERIMENTS.md`（下称**实验方案**，其 Eval-A 透明 / Eval-B 覆盖广度 / Eval-C 回溯 / 实验 A1–E1）。本手册负责把那些实验里"和谁比"的对手，落到"怎么把对手跑起来 + 两边指标怎么对齐"。
>
> **范围**：只写**能拿到开源代码、能真 setup 跑**的 5 个：Greyhound、StragglerAnalysis、SuperBench、XPUTimer、TrainCheck。无完整开源的（Guard/ARGUS/EROICA/NDTimeline 采集侧）不在本手册——要用它们得另走"按论文重实现判据"的路，届时单独立文档。
>
> **代码位置**：都已作为 submodule 拉到 `~/Codespace/fail-slow-opensource-study/vendors/`（已 init，代码实体在）。
>
> **两条铁律**（跑之前先立）：
> 1. **公平**：所有对手和我们喂**同一批注入 trace + 同一份健康基线**；对手只用它公开实现里**真有**的判据，不按论文宣传给它加分；每个对手的阈值先在健康集上调好然后**冻结**，再上注入集。
> 2. **忠实**：开源实现和论文有出入时（下面每个都标了），**以代码为准**，因为我们比的是能真跑起来的东西。
>
> **日期**：2026-07-20　**状态**：setup 准备手册主稿；未实测数值 `待测`。

---

## 0. 先看这张：谁今天能跑、卡在哪、比什么

| Baseline | 能 CPU 先跑? | 主要依赖 | 对齐我们哪个实验 | 它在对照里扮演的角色 |
|---|---|---|---|---|
| **StragglerAnalysis** | ✅ 完全可 | Python + 钉版本 pandas/numpy | Eval-B 覆盖（事后归因类对手） | "事后 what-if 能不能解释慢"——离线派代表 |
| **SuperBench**（判定核） | ✅ 判定核可 | Python，判定纯 CPU | Eval-B 覆盖（上岗前类对手） | "上岗前基准能不能拦住"——preflight 派代表 |
| **TrainCheck** | ✅ 可 | PyTorch | 仅作 SDC 边界，**不进吞吐覆盖率** | 正确性轴，划清"它不管吞吐 fail-slow" |
| **Greyhound** | ❌ 需 GPU | CUDA+NCCL+Redis+Docker | Eval-B 覆盖 + Eval-C 捕获（训中变点派主对手） | "训中变点+主动验证"——最强的在线对手 |
| **XPUTimer** | ❌ 构建需 CUDA | Bazel+CUDA+NCCL≤2.21.5 | Eval-A 开销 + Eval-B 覆盖 | "训中常驻信号采集"——开销对照 |

**建议 setup 顺序**（先出能出的，不占大机时）：
1. **StragglerAnalysis**（CPU，先跑通它的 sample 验证分析管线）→
2. **SuperBench 判定核**（CPU，用 fixture 验证判定流程）→
3. **TrainCheck**（CPU 教程跑通，确认它只管正确性）→
4. **Greyhound**（申请 GPU + Docker 镜像，跑 AE）→
5. **XPUTimer**（构建最重，放最后）。

---

## 1. StragglerAnalysis（事后 what-if 派，先跑这个）

### 1.1 它怎么检测（一句话）
采完的 coarse timeline（parquet）→ 依赖图仿真出"无 straggler 的理想 timeline" → 实际比理想慢多少 = slowdown `S`，再按 optype/worker/stage 分解归因。**它是事后分析，不是在线检测器。**

### 1.2 怎么 setup
```bash
cd ~/Codespace/fail-slow-opensource-study/vendors/StragglerAnalysis
python3 -m venv .venv && source .venv/bin/activate
# ⚠️ 版本坑:最新 pandas 3.x/numpy 2.x 会报 read-only 崩溃,必须钉版本
pip install 'numpy==1.26.4' 'pandas==2.1.4' pyarrow pyyaml scipy tqdm ujson seaborn matplotlib
export PYTHONPATH="`pwd`:$PYTHONPATH"
# 先跑 sample 验证环境(单 trace):
python analyzer/wia.py --metadata data/meta-ST.yaml --trace data/trace-ST.parquet --dump-dir logs/repro --root logs/repro
diff logs/repro/ST.json data/result-ST.json   # 应为空
```
- **CPU-only**,不需 GPU/CUDA/NCCL。Python 3.11。
- 一键复现三条 sample:`./run_all.sh`(SE/ST/AR)。PNG 因平台可能不一致,JSON 应一致。

### 1.3 喂什么输入（我们要把注入 trace 转成这个）
两个文件:
- `meta-<name>.yaml`:`dp_size/pp_size/tp_size/world_size`(world 必须 = dp×pp×tp)
- `trace-<name>.parquet`,必填列:`dp_rank, stage, rank, step, optype, start_ts, duration, seq_id, mc, gmc, mb_id`
- `optype` 取值:forward/backward-compute、P2P send/recv、grads-reduce-scatter、params-all-gather、各种 all-reduce、optimizer、**gc**
- **这意味着**:我们的注入实验要能导出这个 schema 的 coarse timeline,才能喂给它。这是接入成本,得提前把我们的 trace → 它的 parquet 的转换器写好。

### 1.4 关键规则/阈值（代码实测,冻结用）
- slowdown `S = mean(step_t_nodelay)/mean(step_t_noblk)`
- `--decompose-thres` 默认 **1.03**(S≥1.03 才做分解,否则 null)
- `M_W` 取 top **3%** worker(`RATIO=3`);`M_S` 取 last stage
- 论文的"straggler 作业判定 S≥1.1"**代码里没有**,是统计口径
- sample 期望值:AR 的 S≈1.973 / M_W≈1.0;ST 的 S≈1.179 / M_S≈1.219;SE 的 S≈1.537

### 1.5 它输出什么 vs 我们算什么（对齐 Eval-B）
- 它输出:每个注入 case 的 `S` + 归因到 worker/stage/optype
- **对齐**:在 Eval-B 的覆盖率里,它作为"事后归因类"对手。它能对 PP 不均(T 我们的互联/主机类)、负载不均给出 D2 级归因,但**无 PID/温度/编译事件**,所以对外部争用、JIT、设备物理层是 `?` 或测不到。
- **比什么**:同一批注入 case,它达到"定位到对象/根因层"的 case 数 vs 我们的 `M/27`。注意它是**离线**,我们是在线——报告时必须标阶段,不能直接并列成"在线检出率"。

### 1.6 盲区（写进"为什么我们赢"）
无变点检测→不做未知窗发现;无 PID/cgroup→测不到谁在抢;TP 内部不展开→细粒度 D4;渐进漂移只能事后量化不能在线报警。

---

## 2. SuperBench（上岗前主动派,判定核 CPU 可跑）

### 2.1 它怎么检测（一句话）
训练**前/隔离时**跑微基准+端到端基准 suite → 输出比历史 baseline → YAML 规则判缺陷机。**非训练中在线检测。**

### 2.2 怎么 setup
```bash
cd ~/Codespace/fail-slow-opensource-study/vendors/superbenchmark
python3 -m venv .venv && source .venv/bin/activate
pip install -e .
# 判定核纯 CPU:用已有 summary + baseline + rule 跑诊断
sb result diagnosis -d <results-summary.jsonl> -b <baseline.json> -r <rule.yaml> -o /tmp/sb-diag
```
- **完整采集需 GPU**(`sb deploy` / `sb run -c superbench/config/default.yaml`);但**判定核(DataDiagnosis+RuleOp)纯 CPU**,可用 fixture/已有 jsonl 先验证判定流程。
- 判定核跑通不需要真跑基准,只需喂一份 summary。

### 2.3 喂什么输入
- `results-summary.jsonl`:基准结果(我们要么真跑它的 suite 采,要么造 fixture)
- `baseline.json`:健康机的基准分布
- `rule.yaml`:判定规则(见 docs/user-tutorial/data-diagnosis.md)

### 2.4 关键规则/阈值
- 判定核公式:`(metric − baseline)/baseline` + YAML lambda;规则类型 `variance`/`value`/`multi_rules`/`failure_check`
- **注意**:开源的判定核是 **RuleOp**;论文里的 Validator(CDF 聚类学判据)和 Selector(knapsack 选子集)**未开源**——所以我们对照时只能用 RuleOp+baseline,不能假设 CDF Validator 可复现。

### 2.5 输出什么 vs 我们算什么（对齐 Eval-B）
- 它输出:哪些节点被判为缺陷机(布尔)
- **对齐**:Eval-B 里作"上岗前"对手。关键论点:它是**部署前**的,训练中途发作的故障(我们 27-case 里绝大多数"训练稳定后才注入"的)它**结构上测不到**——因为它不在训练中在线跑。这是很干净的"覆盖广度"差异。
- **比什么**:它能在上岗前拦住的 case 数(预期只有硬件类、且能在基准负载下复现的)vs 我们在训练中在线拿下的 `M/27`。

### 2.6 盲区
只覆盖测试负载能复现的;训练中随机事件、负载相关、同步掩蔽全测不到。

---

## 3. TrainCheck（正确性不变量派,划边界用）

### 3.1 它怎么检测（一句话）
从参考 run 学"正常训练该满足的不变量"→ 目标 run 查违反 → 报静默正确性错误(SDC 类)。

### 3.2 怎么 setup
```bash
pip install traincheck
# 五分钟教程:collect(参考run) → infer(不变量) → collect/check(目标run)
# 见 vendors/TrainCheck/docs
```
CPU 可跑通教程。

### 3.3 它在对照里的角色（重要:划边界,不进覆盖率）
- **TrainCheck 只管数值/正确性静默错误,不测吞吐类 fail-slow。**
- **对齐**:它**不进** Eval-B 的吞吐覆盖率分母。它的作用是在论文里**划清一条边界**:"fail-slow 有正确性轴和吞吐轴两类,TrainCheck 管正确性轴,我们管吞吐轴,两者正交"——避免审稿人问"你为什么不和 TrainCheck 比覆盖率"。
- **比什么**:不比覆盖率。只在 related work / 边界讨论里引用它,说明 SDC 类由专门工具管、召回也就 ~70%,不是我们的战场。

---

## 4. Greyhound（训中变点派,最强在线对手,需 GPU）

### 4.1 它怎么检测（一句话）
LD_PRELOAD 挂 NCCL 采集合通信时间戳 → ACF 估迭代周期 → Rbeast 变点检测 → 跨并行组 profiling → GEMM/P2P 微基准**主动验证**定位慢卡/慢链。

### 4.2 怎么 setup
```bash
# 推荐 Docker(最省事,需 GPU)
docker pull tianyuanwu/greyhound:ae
cd ~/Codespace/fail-slow-opensource-study/vendors/Greyhound
bash ./start_container.sh    # --gpus all --privileged --network host
# 容器内:
python run_training.py       # 纯检测 AE
# python run_training_dp.py  # 检测+缓解演示(我们只要检测,可不跑)
```
- **本地编译**(不用 Docker):`detector/` cmake + `control_plane` wheel;需 redis、CUDA、NCCL、Boost、cpp_redis、Python(含 **Rbeast**)。
- **无 GPU**:只能读代码、单测 Python 的 `find_period`+`find_performance_drop`(喂伪造 call 序列);端到端跑不了。
- **AE 默认 MAX_DEVS=4**(4 卡),要上规模得改配置。

### 4.3 喂什么输入
- 它是**在线**挂在训练上的,不吃离线 trace——要它检测,得让它 LD_PRELOAD 到我们的**真实训练进程**,且训练每步发一个 magic broadcast(`count=503` int8)触发控制面检查。
- **这意味着**:Greyhound 的对照要在**我们真实注入训练**上跑(它 attach 上去),不是喂 trace。它和我们同场竞技同一个注入 run。

### 4.4 关键规则/阈值（代码实测,冻结用;⚠️ 多处与论文不符,以代码为准）
| 参数 | 代码值 | 备注 |
|---|---|---|
| 变点前后均值差 | **<10% 不算 fail-slow** | 直接定义排除渐进/亚阈值 |
| 慢组判定 | **≥1.2×中位数** | 论文写 1.1×,代码 1.2× |
| 计算根因 | **>2×中位数** | validation 后 |
| 通信根因 | **>1.1×中位数** | |
| z-score 去离群 | **>3** | |
| 本地检测周期 | **5s** | |
| profiling 等待 | **20s** | |
| GEMM 微基准 | **N=4096,10次** | 单一 FP32 naive |
| P2P 微基准 | **~80MB,warmup3+repeat10** | |
| 小消息不记 | **<1024** | |
| 变点算法 | **Rbeast**(不是论文的 BOCD) | |
| hang 判据 | 相邻两轮 event_id 不变 | |

### 4.5 输出什么 vs 我们算什么（对齐 Eval-B + Eval-C）
- 它输出:检出的 fail-slow rank/link/DP group,标 comp/comm 粗根因
- **对齐 Eval-B**:它是覆盖率里**最强的在线对手**。预期它在"明显"档不输我们,但在被掩蔽(全局变点看不见)、一次性(变点检测漏)、外部争用(它**无 PID/CPU 根因标签**)这些格系统性掉分。
- **对齐 Eval-C**:它的反应延迟(论文约 10.56s,代码无硬编码)、profiling 20s 窗——可用来对比我们的回溯"异常前证据"能力(它是变点触发后才 profiling,异常前的没有)。
- **比什么**:同一注入 run,它检出+定位的 case 数 vs `M/27`;以及它"从变慢到给结论"的延迟 vs 我们的 time-to-trigger/trigger-to-insight。

### 4.6 盲区
<10% 定义排除渐进;变点检测漏一次性/无拐点;全局聚合被同步掩蔽;无 CPU/PID→外部争用只能到"慢"不能到"谁抢";开源无 CPU 根因标签(论文有,代码没有——不能给它加分)。

---

## 5. XPUTimer（训中常驻信号派,开销对照,构建最重）

### 5.1 它怎么检测（一句话）
LD_PRELOAD 采关键算子/通信事件 → Prometheus 分桶 → 五指标(吞吐/FLOPS/带宽/发射延迟/利用率空洞)+ hang 检测。是**信号采集工具箱**,不是自动诊断闭环。

### 5.2 怎么 setup
```bash
cd ~/Codespace/fail-slow-opensource-study/vendors/dlrover/xpu_timer
# 需 Bazelisk + CUDA + OpenSSL;⚠️ NCCL ≤ 2.21.5
bash build.sh nvidia --ssl-path <openssl> --sdk-path <cuda> --build-type release
# 生成 dist_bin/*.whl 后:
xpu_timer_launch python demo/train_fsdp/...
```
- **构建最重**:Bazel + CUDA + 特定 NCCL 版本。无 GPU 只能读 `hook.cc`/`manager.cc`。
- 放 setup 顺序最后。

### 5.3 喂什么输入
在线挂训练(LD_PRELOAD + `xpu_timer_launch`),同 Greyhound,是 attach 到我们真实训练,不吃 trace。

### 5.4 关键规则/阈值
- 常驻开销自报 **0.43%**;约 **1.5MB/GPU/step**
- hang 超时默认 **300s**;跳过前 **1000** 个 event 预热
- **注意**:开源是信号采集工具箱,论文的"五指标自动诊断引擎"**未开源**——对照时只能用它的信号面,不能假设它有自动 RCA。

### 5.5 输出什么 vs 我们算什么（对齐 Eval-A + Eval-B）
- **对齐 Eval-A(开销)**:它自报 0.43% 常驻,是我们"分层开销菜单/开销-规模曲线"最直接的开销对照点。
- **对齐 Eval-B(覆盖)**:它有信号(FLOPS/带宽/空洞)但**无自动诊断**,所以多数 case 停在"有信号"而非"自动定位到根因层"——覆盖率上它是"信号具备但要人工"的对照。
- **比什么**:开销% 并排;以及"有信号 vs 能自动定位"的区分。

### 5.6 盲区
未注册的算子看不见;信号采集≠自动诊断(要人工读 Prometheus/Perfetto);同步掩蔽需额外语义。

---

## 6. 汇总:每个 baseline 接到实验方案的哪里

| Baseline | 派系 | 接实验方案的 | 比的坐标 | 预期结论 |
|---|---|---|---|---|
| StragglerAnalysis | 事后 what-if | Eval-B | 离线归因的 case 数 vs `M/27`(标离线) | 能归因负载/PP,测不到外部/JIT/物理层 |
| SuperBench | 上岗前主动 | Eval-B | 上岗前能拦的 case vs `M/27` | 训练中途发作的结构上测不到 |
| TrainCheck | 正确性 | 边界(不进覆盖率) | 不比 | 划清正确性轴 vs 吞吐轴 |
| Greyhound | 训中变点+验证 | Eval-B + Eval-C | 检出定位 case vs `M/27`;反应延迟 vs 我们 | 明显档不输,掩蔽/一次性/外部争用掉分 |
| XPUTimer | 训中常驻信号 | Eval-A + Eval-B | 开销% 并排;有信号 vs 自动定位 | 开销对照;信号具备但要人工 |

## 7. 跑之前还欠的准备（接入成本,别到时候卡住）

1. **trace 转换器**:StragglerAnalysis 要我们把注入 run 的 timeline 导成它的 parquet schema(§1.3);这个转换器得提前写。
2. **Greyhound/XPUTimer 的 attach 路径**:它们是 LD_PRELOAD 挂真实训练,要确认能挂到我们的训练框架 + 每步 magic broadcast(Greyhound)能加上。
3. **健康基线共用**:所有对手和我们必须用同一份健康 run 调阈值再冻结——健康 run 要先跑出来。
4. **阶段标注**:StragglerAnalysis/SuperBench 是离线/上岗前,Greyhound/XPUTimer 是在线;报告时必须标阶段,不能把离线的和在线的直接并成一条检出率曲线。
5. **版本坑清单**:StragglerAnalysis 钉 `numpy==1.26.4 pandas==2.1.4`;XPUTimer 要 `NCCL≤2.21.5`;Greyhound 要 Rbeast。这些提前装好。
