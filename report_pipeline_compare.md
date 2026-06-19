# AgenticData Pipeline 报告

## 一、Pipeline 设计

这套 pipeline 的核心目标是把 `AgenticData` 的源文档切成任务，送入 OpenHands 的 Docker sandbox 运行，再把轨迹和结果统一回收。整体链路是：

1. `sampling.py` 生成任务组合
2. `sandbox.py` 为每个 task 建独立 staging workspace
3. `openhands_client.py` 通过 `workspace_mount_path` 启动 OpenHands conversation
4. `runner.py` 串起 vLLM、sandbox、任务并发、轨迹回收和 checkpoint
5. `trajectory.py` 保存 ZIP、解压 events、写 metadata

### 1) 采样逻辑

当前版本的采样不是固定 `total21`，而是按 `5 / 10 / 15` 三种 sample size，覆盖 6 个域的 per-domain 和 mixed-domain 组合，总共 21 个组合。代码里还做了 `min(sample_size, len(all_files))`，因此每个域会把可用书目尽量随机采完，但不会超过该域实际文件数。

关键实现见：

- [pipeline/sampling.py](/Users/zhouqm/Downloads/intern/repo/AgenticData/pipeline/sampling.py#L23)
- [pipeline/sampling.py](/Users/zhouqm/Downloads/intern/repo/AgenticData/pipeline/sampling.py#L43)
- [pipeline/sampling.py](/Users/zhouqm/Downloads/intern/repo/AgenticData/pipeline/sampling.py#L87)
- [pipeline/sampling.py](/Users/zhouqm/Downloads/intern/repo/AgenticData/pipeline/sampling.py#L100)

这里的设计点有两个：

- `combo_id` 由域和 sample size 组成，便于 checkpoint 和轨迹目录稳定复现
- `hashlib.sha256(combo_id)` 生成 deterministic seed，保证 resume 时采样不漂移

### 2) 安全 Docker sandbox

我们没有直接沿用 OpenHands 的默认全局 sandbox，而是改成“每个任务一个 staging 目录，只挂载这一次任务需要的文件”。对应实现有三层：

- `SandboxManager` 在宿主机创建 `<staging_dir>/<task_id>/source` 和 `project`
- 只复制 `task.sampled_files` 进去
- 返回容器内路径 `/workspace/source`，让 OpenHands 只看到这一个任务的数据

关键代码见：

- [pipeline/sandbox.py](/Users/zhouqm/Downloads/intern/repo/AgenticData/pipeline/sandbox.py#L49)
- [pipeline/sandbox.py](/Users/zhouqm/Downloads/intern/repo/AgenticData/pipeline/sandbox.py#L65)
- [pipeline/sandbox.py](/Users/zhouqm/Downloads/intern/repo/AgenticData/pipeline/sandbox.py#L98)
- [pipeline/sandbox.py](/Users/zhouqm/Downloads/intern/repo/AgenticData/pipeline/sandbox.py#L117)

安全性主要体现在：

- 只允许路径落在 staging root 下，防止越界挂载
- `chmod 777/666` 让容器内任意 UID 都可写
- 每个 task 独立 workspace，任务结束就删目录

启动 OpenHands 时，wrapper 强制：

- `RUNTIME=docker`
- `OH_WORKSPACE_MOUNT_ROOT=<staging_dir>`
- `OH_ENFORCE_WORKSPACE_MOUNTS_ONLY=true`
- 禁止 `SANDBOX_VOLUMES`
- 禁止 host network 和 KVM passthrough
- 设置 `no-new-privileges:true`、`NET_RAW` drop、PID/memory limit

见：

- [pipeline/scripts/start_openhands_sandbox.sh](/Users/zhouqm/Downloads/intern/repo/AgenticData/pipeline/scripts/start_openhands_sandbox.sh#L15)
- [pipeline/scripts/start_openhands_sandbox.sh](/Users/zhouqm/Downloads/intern/repo/AgenticData/pipeline/scripts/start_openhands_sandbox.sh#L65)
- [pipeline/scripts/start_openhands_sandbox.sh](/Users/zhouqm/Downloads/intern/repo/AgenticData/pipeline/scripts/start_openhands_sandbox.sh#L70)
- [README.md](/Users/zhouqm/Downloads/intern/repo/AgenticData/README.md#L334)
- [README.md](/Users/zhouqm/Downloads/intern/repo/AgenticData/README.md#L368)

### 3) 为什么原版 OpenHands 不够

原版 OpenHands 的默认 app 镜像和运行模型更偏向“通用 conversation workspace”，不是“批量任务的最小权限隔离挂载”。

从仓库里能看到默认镜像层面仍然以固定 `WORKSPACE_BASE=/opt/workspace_base`、`USE_HOST_NETWORK=false`、`SANDBOX_LOCAL_RUNTIME_URL` 等通用约定为中心，而不是强制每个任务只能挂载自己的 staging root。

见：

- [OpenHands/containers/app/Dockerfile](/Users/zhouqm/Downloads/intern/repo/AgenticData/OpenHands/containers/app/Dockerfile#L40)
- [OpenHands/containers/app/Dockerfile](/Users/zhouqm/Downloads/intern/repo/AgenticData/OpenHands/containers/app/Dockerfile#L45)

我们的 pipeline 之所以要加 wrapper 和路径检查，是因为批处理任务有三个额外要求：

- 任务间不能看到彼此的数据
- sandbox 不能看到原始 source root
- batch 场景要避免全局 volume、host 网络、KVM 等扩大攻击面的配置

因此，OpenHands 不是不能用，而是必须被“收缩”为一个只接受 per-task mount 的受限执行器。

### 4) 轨迹回收

轨迹回收由 `TrajectoryCollector` 完成：

- 保存原始 `trajectory.zip`
- 安全解压 `events/`
- 记录 `metadata.json`

关键代码见：

- [pipeline/trajectory.py](/Users/zhouqm/Downloads/intern/repo/AgenticData/pipeline/trajectory.py#L42)
- [pipeline/trajectory.py](/Users/zhouqm/Downloads/intern/repo/AgenticData/pipeline/trajectory.py#L91)
- [pipeline/trajectory.py](/Users/zhouqm/Downloads/intern/repo/AgenticData/pipeline/trajectory.py#L113)

### 5) runner 的编排

`PipelineRunner` 是整个流程的编排层，负责：

- 启动/停止 vLLM
- 生成任务
- 维护 checkpoint
- `sandbox.prepare → openhands.run_task → trajectory.save → checkpoint.mark`
- 并发控制和 vLLM URL lock

见：

- [pipeline/runner.py](/Users/zhouqm/Downloads/intern/repo/AgenticData/pipeline/runner.py#L149)
- [pipeline/runner.py](/Users/zhouqm/Downloads/intern/repo/AgenticData/pipeline/runner.py#L225)
- [pipeline/runner.py](/Users/zhouqm/Downloads/intern/repo/AgenticData/pipeline/runner.py#L245)
- [pipeline/runner.py](/Users/zhouqm/Downloads/intern/repo/AgenticData/pipeline/runner.py#L305)

## 二、Qwen3.5-9B vs deepseek-v4 对比

### 总体结论

从事件轨迹看，`Qwen3.5-9B` 更像是在“尝试搭建 pipeline”，但最终卡在结构性 bug 和执行超时上；`deepseek-v4-flash` 则能把 pipeline 跑通到 smoke test、dry-run 和 checkpoint 闭环，完成度明显更高。

### 0) 这次对比到底看了多少数据

为了避免只看单个样本得出偏差，我补查了两边更多轨迹：

- `Qwen3.5-9B`：共 39 个任务元数据，状态分布为 `completed=37`、`failed=2`
- `Qwen3.5-9B`：采样覆盖 `sample_size=5/10` 两档，主要集中在 `Law_md`
- `deepseek-v4-flash`：共 19 个轨迹，`execution_status=finished` 占满全部 19 个
- `deepseek-v4-flash`：覆盖 `Law_md / Business_md / Science_md / Medicine_md / Math_md / text_md` 六个域

所以这不是“挑一个坏例子”和“挑一个好例子”的对比，而是先看整体分布，再抽典型轨迹验证。

### 1) Qwen3.5-9B 的问题

Qwen 轨迹里最明显的问题有两类。

第一类是抽象接错：它把 `context['template']` 当成了实例来用，但实际传的是 class，导致 `instructions` 属性错误，pipeline 直接崩掉。

证据：

- [Qwen event 177](/Users/zhouqm/Downloads/intern/repo/AgenticData/Qwen3.5-9B/strict/per_domain_Law_md_5_batch_0005/event_000177_a8ebb0a1-1b6d-49a4-9b5a-fce976ddc4e9.json#L12)
- [Qwen event 79](/Users/zhouqm/Downloads/intern/repo/AgenticData/Qwen3.5-9B/strict/per_domain_Law_md_5_batch_0005/event_000079_78b88d1e-3d9f-4204-9902-4dcbf8593a71.json#L19)

对应错误是：

- `AttributeError: type object 'QAPromptTemplate' has no attribute 'instructions'`

这说明它的设计虽然看起来完整，但抽象层没有打通，属于“代码结构看起来像 pipeline，实际不能跑”的问题。

第二类是实现漂移和局部修补。Qwen 轨迹中能看到它对 `chunker.py` 的 section 结构反复修改，把
`sections.append(current_section)`
改成显式拼接 `title` 和 `text`，说明它在修 bug，但最后没有收束到稳定实现。

证据：

- [Qwen event 171](/Users/zhouqm/Downloads/intern/repo/AgenticData/Qwen3.5-9B/strict/per_domain_Law_md_5_batch_0005/event_000171_c69ee554-dc79-4ca3-bcca-46c81c2a0911.json#L1)

第三类是生成到后面直接超时。另一个 `sample_size=10` 任务在写大文件阶段被 `Kill timeout`，最后只能 `C-c` 中断，这说明它不是偶发 bug，而是大任务下的稳定性也不够。

证据：

- [Qwen event 391](/Users/zhouqm/Downloads/intern/repo/AgenticData/Qwen3.5-9B/strict/per_domain_Law_md_10_batch_0000/event_000391_9918f9f2-ccdb-4b1b-a2dd-b40d7b2d46a6.json#L1)
- [Qwen event 392](/Users/zhouqm/Downloads/intern/repo/AgenticData/Qwen3.5-9B/strict/per_domain_Law_md_10_batch_0000/event_000392_aef4b851-a1b2-48a5-ad48-11c8a3ebc8fe.json#L1)

### 2) deepseek-v4 的表现

deepseek-v4 的轨迹更稳定，重点体现在四件事：

1. 先做了 source 分析，并明确任务结构
2. 写出了可运行的 checkpoint / pipeline / run.py
3. 真的跑过 smoke test，并且通过了 `21 passed`
4. 还做了 dry-run 和 coverage 汇报，能看到 chunk 规模和样例输出

证据：

- [deepseek event 24](/Users/zhouqm/Downloads/intern/repo/AgenticData/experiment_results/OpenHands_trajectories/Law_md/strict/20260525_191252_Law_md_strict_t1/events/event-00024-906ce022-5411-4b10-8c58-f1974d709ef5.json#L1)
- [deepseek event 56](/Users/zhouqm/Downloads/intern/repo/AgenticData/experiment_results/OpenHands_trajectories/Law_md/strict/20260525_191252_Law_md_strict_t1/events/event-00056-b83d4271-12ba-4862-9bb4-14edb0812015.json#L1)
- [deepseek event 123](/Users/zhouqm/Downloads/intern/repo/AgenticData/experiment_results/OpenHands_trajectories/Law_md/strict/20260525_191252_Law_md_strict_t1/events/event-00123-e1340db7-c7ab-4075-8f4c-60f91812ece3.json#L1)
- [deepseek event 80](/Users/zhouqm/Downloads/intern/repo/AgenticData/experiment_results/OpenHands_trajectories/Law_md/strict/20260525_191252_Law_md_strict_t1/events/event-00080-65807973-8a49-407d-ac10-4817df80aac4.json#L1)
- [deepseek event 147](/Users/zhouqm/Downloads/intern/repo/AgenticData/experiment_results/OpenHands_trajectories/Law_md/strict/20260525_191252_Law_md_strict_t1/events/event-00147-276c8d33-4654-4211-af1b-f81c24727cb1.json#L1)
- [deepseek event 144](/Users/zhouqm/Downloads/intern/repo/AgenticData/experiment_results/OpenHands_trajectories/Law_md/strict/20260525_191252_Law_md_strict_t1/events/event-00144-24bc2f17-0be2-4dbb-8e51-4a192afccef2.json#L1)

它的实现重点是：

- `CheckpointManager` 管 chunk 完成和结果落盘
- `run_pipeline` 负责 coverage、dedup、validate、write outputs
- dry-run 能正确打印 chunk 总数和示例
- smoke test 直接覆盖了 chunker、validator、checkpoint、generator 和 bad-input case

也就是说，deepseek-v4 不只是“写出更多代码”，而是把 pipeline 的可执行闭环做出来了。

### 3) 直接对比

| 维度 | Qwen3.5-9B | deepseek-v4-flash |
| --- | --- | --- |
| 任务理解 | 有设计，但抽象层混乱 | 先分析，再收敛到可执行方案 |
| 代码可运行性 | 关键属性错误，运行失败；部分任务直接 `Kill timeout` | smoke test 通过，dry-run 正常 |
| checkpoint / coverage | 有雏形，但实现不稳 | 明确记录完成 chunk 和 coverage |
| 测试意识 | 主要停留在写代码和修补 | 明确写了 smoke tests，并用 `21 passed` 验证 |
| 输出形态 | 更像“修补中的半成品” | 更像“可交付的 pipeline” |
| 结果 | `AttributeError` 崩溃，且存在超时中断 | `21 passed`，`execution_status=finished` |

### 4) 不是简单的“代码多少”差异

Qwen 的问题不只是“代码多”，而是“写得更散但闭环没有打通”。它能产生较长的 pipeline 代码片段，但从轨迹看，模板对象、chunker 结构和主流程之间没有稳定接口。

deepseek-v4 的特点也不只是“代码少”，而是“少而完整”。它把核心模块压在 `pipeline.py`、`checkpoint.py` 和 smoke test 上，先保证闭环，再扩展输出和覆盖率。

另外，两个任务的 dry-run chunk 数量不能直接横比，因为 chunking 逻辑不同，但可以看出 deepseek-v4 的结果更适合做后续维护和回归测试。

## 三、结论

这套 AgenticData pipeline 的设计核心是“按任务隔离、按任务挂载、按任务回收”。真正的关键不是把 OpenHands 直接跑起来，而是把它收缩成一个受控的 batch 执行器。

从轨迹对比看，deepseek-v4 更适合做这种工程化 pipeline 交付：它更快收敛到可执行闭环，并能通过 smoke test；Qwen3.5-9B 则在最终集成阶段暴露出结构性错误，导致 pipeline 不能闭环。
