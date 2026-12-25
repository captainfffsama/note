---
title: "民主化机器人使用智能体：面向开源模型的统一脚手架"
title_en: "Democratizing Robot-Use Agents: A Unified Harness with Open Models"
authors: "Jiarui Yuan, Yuxin Zuo, Xiaoyu Huang, Wenbo Zhang, Kwanyoung Park, Junlin Yang, Tianxiang Zhang, Ruoqu Chen, Yutao Ouyang, Bingxiang He, Xingtai Lv, Hongjin Wu, Jiajun Liu, Jiahao Zhao, Tianwei Luo, Haozhan Li, Cheng Qian, Jiaxin Ge, Huan-ang Gao, Kaisen Yang, Jiaqi Deng, Qixin Xu, Siqiao Huang, Bowen Zhou, Mengdi Xu, Zhiyuan Liu, Pieter Abbeel, Ning Ding"
arxiv: https://arxiv.org/abs/2611.01560
version: v1
code: https://github.com/Open-RUA/uni-robot-agent
project: https://uni-robot-agent.com
tags:
  - AI
  - paper-translation
  - robotics
  - embodied-ai
  - robot-use-agent
  - open-weight-models
---

# 民主化机器人使用智能体：面向开源模型的统一脚手架

**Jiarui Yuan\* · Yuxin Zuo\*† · Xiaoyu Huang\*† · Wenbo Zhang\* · Kwanyoung Park\* · Junlin Yang\* · Tianxiang Zhang\* · Ruoqu Chen\* · Yutao Ouyang\* · Bingxiang He\* · Xingtai Lv\* · Hongjin Wu\* · Jiajun Liu · Jiahao Zhao · Tianwei Luo · Haozhan Li · Cheng Qian · Jiaxin Ge · Huan-ang Gao · Kaisen Yang · Jiaqi Deng · Qixin Xu · Siqiao Huang · Bowen Zhou · Mengdi Xu · Zhiyuan Liu · Pieter Abbeel · Ning Ding**

清华大学（Tsinghua University） · 加州大学伯克利分校（UC, Berkeley）  
\* 核心贡献者 · † 项目负责人 · 2026-11-02

**相关链接：** [arXiv:2611.01560](https://arxiv.org/abs/2611.01560) · [博客](https://openrua.ai/uni-robot-agent) · [代码仓库](https://github.com/Open-RUA/uni-robot-agent) · [项目主页](https://uni-robot-agent.com) · [文档](https://uni-robot-agent.com/docs) · [LaTeX 源码](https://arxiv.org/src/2611.01560) · [PDF](https://arxiv.org/pdf/2611.01560)

## 摘要

机器人使用智能体（Robot-use agents, RUAs）已展现出令人瞩目的零样本操作能力，但对前沿专有模型的依赖限制了进一步训练的研究。为了民主化 RUA 研究，我们推出了 `uni-robot-agent`，这是一个面向具有竞争力的开源权重机器人使用的统一框架（harness），并支持进一步训练。在不使用特权输入的情况下，开箱即用的 Qwen3.8-Flash-Next 取得了 31.39 的 RoboDojo 得分，超越了已公布的 GPT-6 Astra–RoboProbe 结果（28.97）以及众多 VLA/WAM 基线，并在 19 项真实世界任务中表现出色。我们跨模型代际、家族和规模的分析将有效的机器人使用与四项通用能力联系起来，表明未来的 RUA 训练应当协同发展这四项能力。

![uni-robot-agent 结果与系统概览](images/uni-robot-agent_fig_1.png)

**图 1.** `uni-robot-agent`：结果与系统概览。上：共享工具、执行与反馈将模型连接到环境适配器，支持跨环境的通用智能体训练。下：仿真与真实世界得分。

## 1 引言

前沿基础模型（如 GPT-6 Astra (OpenAI, 2026c)、Opus 5.5 (Anthropic, 2026)）的最新突破在机器人操作中展现出令人惊讶的零样本性能，凸显了机器人使用智能体（RUAs）(Isola, 2026) 作为机器人学一条极具前景的路径 (Chen et al., 2026b; Zhang et al., 2026b; Qu et al., 2026)。该方法有效地迁移了模型的通用问题求解能力（如任务分解和失败恢复），这些能力仅靠有限的机器人数据很难习得，但在机器人任务中却极为有用 (Isola, 2026; Chu et al., 2026; Jia et al., 2026)。

然而，由于这些前沿基础模型是专有的，关于 RUA 的研究一直局限于按原样使用模型，例如框架（harness）设计 (Li et al., 2026; Zhang et al., 2026b; Si et al., 2026)。由于无法获取模型权重，研究人员无法直接探索对这些模型的进一步训练如何提升 RUA 能力。此外，尽管推理速度是 RUA 的主要瓶颈 (Isola, 2026)，但对 API 的依赖使得大规模交互成本高昂 (OpenAI, 2026c)，并限制了模型层面的优化（例如高效缓存）。

将开源权重模型适配到机器人使用的主要挑战在于开源权重与闭源权重基础模型之间的能力差距。机器人使用需要强大的空间理解能力和智能体能力，而现有开源权重模型往往缺乏这些能力。因此，此前的工作多集中于临时性的改进，包括利用特权信息（如真实仿真器状态或神谕任务成功反馈）(Fu et al., 2026; Zhang et al., 2026c)，或引入特定任务的技能 (Lu et al., 2026)。在将这些局限性归咎于模型本身并追求临时性改进之前，我们认为必须首先建立一个通用且有效的机器人使用框架，以系统地理解并最大化其现有能力，为未来的 RUA 训练奠定基础。

在本文中，我们迈出了民主化机器人使用智能体研究的第一步，为具有竞争力的开源权重智能体和未来的机器人专用训练奠定了这一基础。我们推出了通用的 RUA 框架 `uni-robot-agent`。它跨模型、本体、任务和环境提供**统一（Unified）**的工具接口与反馈格式，支持在仿真和真实世界交互数据上进行联合训练。面向未来的大规模训练，我们强调**高效（Efficiency）**——通过使模型推理与工具执行重叠来加速交互，以及**模块化（Modularity）**——通过可互换的智能体运行时、工具和机器人后端。这些设计共同为 RUA 研究提供了一个可扩展、可延伸的基础。

所提出的 `uni-robot-agent` 使开源权重模型（包括 Qwen 和 DeepSeek）在仿真和物理环境中都能实现具有竞争力的操作性能。一个关键发现是：结构良好的信息（如相机标定和机器人描述）配合提供丰富反馈的可靠工具接口，**足以**实现有效的机器人使用。因此，**在不使用特权输入的情况下**，搭载 `uni-robot-agent` 的 Qwen3.8-Flash-Next 取得了 **31.39** 的得分，超越了 RoboDojo 团队 (Zhang et al., 2026a) 公布的 GPT-6 Astra 在 RoboDojo (Chen et al., 2026a) 上的结果（**28.97**）。据我们所知，这是首个使用开源权重模型、在不使用特权信息或从闭源模型蒸馏的情况下在 RoboDojo 上超越闭源权重基础模型的系统。在 19 项桌面操作任务的真实世界实验中，搭载 `uni-robot-agent` 的 Qwen3.8-Flash-Next 取得了 **53.50** 的得分，超越了 Dream-1（**43.50**; Dream Labs, 2026），并与微调后的 $\pi_{0.5}$（**47.75**; Physical Intelligence et al., 2025）相当。

在确立了开源权重 RUA 的竞争力之后，我们进一步跨代际、家族和规模比较了不同模型，以探究支撑机器人使用的核心能力。轨迹分析揭示了四种常见的失败模式，分别涉及视觉理解、空间接地（spatial grounding）、几何编程和具身推理。基于这些发现，我们认为当前的机器人使用能力源于这些通用能力的组合，并将它们确定为未来 RUA 训练中需要重点改进的方向。最后，我们对特权信息的影响、成本以及执行效率进行了分析。

![uni-robot-agent 的五层逻辑架构](images/uni-robot-agent_fig_2.png)

**图 2.** `uni-robot-agent` 的五个逻辑层。请求从智能体运行时流经编排层和共享工具，到达领域服务和原生后端。上下文策略和具体后端均为可替换组件；箭头总结的是逻辑交互，而非单个网络连接。

## 2 `uni-robot-agent`：统一且模块化的框架

在本节中，我们介绍 `uni-robot-agent` 的关键机制。我们描述该框架如何通过共享工具连接不同的智能体、机器人环境和本体，并支持仅基于真实世界部署中可用信息的交互。

### 2.1 系统概览

`uni-robot-agent` 将不同的智能体运行时连接到用于仿真和物理机器人的共享工具包。智能体根据任务指令和观测选择操作，而框架负责执行这些操作并返回反馈。我们围绕四项原则组织这种交互：

- **统一性（Unified）。** 共享工具赋予操作和反馈跨环境的共同语义，由适配器处理原生 API（第 2.2 节）。由此产生的交互记录也可以合并用于后续训练。
- **高效性（Efficient）。** 推理应与物理执行重叠，同时共享同一资源的操作保持其所需的执行顺序（第 2.3 节）。
- **真实性（Realistic）。** 智能体和工具应依赖物理部署中可用的信息，而不依赖仿真器提供的深度或任务验证器反馈（第 2.4 节）。
- **模块化（Modular）。** 显式接口应允许研究人员独立替换运行时、工具和感知模型。我们在下文介绍这一架构。

这些原则指导着系统的组织方式，但可靠的交互还需要在如何处理观测、动作和反馈方面做出细致设计。我们首先描述系统架构，然后在第 2.5 节探讨这些实际设计选择。

##### 模块化架构。

一次工具调用通过带有显式接口的五个层级传递（图 2）。**智能体层（agent layer）**管理模型交互与上下文，并将工具请求传递给**编排层（orchestration layer）**进行调度和分发。**工具层（tool layer）**实现共享的机器人操作，并通过**服务层（service layer）**访问环境、感知和动作模型能力，服务层负责管理它们的运行时资源。**后端层（backend layer）**提供这些服务所使用的具体仿真器、机器人和模型实现。结果通过这些接口返回给智能体，从而完成一次交互。

### 2.2 统一交互接口

即使底层控制 API 不同，将夹爪移动到目标位姿在仿真中和物理机器人上也应当具有相同的含义。我们为智能体提供了一套用于运动、感知、技能和回合控制的共享工具，具有统一的参数、单位和反馈格式。环境描述指明了可用的机械臂、相机和可选能力。这使得智能体能够使用熟悉的操作，同时兼顾每个环境中可用的机器人和传感器。

![跨环境的工具复用](images/uni-robot-agent_fig_3.png)

**图 3.** 跨环境的工具复用。共享工具避免了 $N\times M$ 的实现。$T$：工具；$A$：适配器；$E$：环境。

为了使这些操作跨环境工作，共享工具通过环境适配器实现的通用接口来访问观测、机器人状态和基元动作。例如，共享的 `move` 工具生成中间目标并监控进度；适配器将这些目标转换为原生指令并返回结果状态。因此，添加一个新环境只需要编写一个适配器及其配置，而无需为每个工具单独编写实现。如图 3 所示，$N$ 个工具可以在 $M$ 个适配器之间共享逻辑，避免了 $N\times M$ 种工具–环境实现。统一的请求和反馈格式也使跨环境收集的经验更容易合并用于后续训练。

### 2.3 高效执行

编排层决定了当工具正在运行时智能体交互如何进行。等待每个动作完成会延迟本可独立进行的推理，但连续的动作仍可能需要按顺序执行。我们将后台工具调用与资源感知调度结合起来，同时满足这两项需求，在智能体推理与工具执行之间形成流水线。

##### 两个层级的并发。

智能体不必等待每个工具，但其下一次调用仍可能需要等待某个资源：

- **智能体与工具之间。** 后台调用返回一个任务句柄，允许智能体继续独立推理并在之后获取结果；立即调用则会等待完成。依赖于该结果的决策仍必须等待。
- **工具调用之间。** 共享同一独占资源的调用按提交顺序执行；并行调用则在该队列之外运行。因此，同一资源上的两次 `move` 调用会顺序执行，而读取现有快照可以与运动重叠。

**两阶段流水线。** 这些机制实现了由智能体推理和工具执行组成的两阶段流水线（图 4）。当先前提交的调用按资源顺序执行时，智能体可以继续提交后续调用。即使工具本身顺序执行，推理与执行也能实现重叠。当观测或执行反馈需要改变计划时，智能体可以使用 `flush_queue` 取消指定资源上尚未开始的调用。在支持的情况下，单次模型响应可以提交多个工具请求，而批量等待可以获取多个结果。

![串行交互与流水线执行](images/uni-robot-agent_fig_4.png)

**图 4.** 串行交互与流水线执行。推理（$R$）与顺序工具（$T$）重叠；当 $T_{1}$ 运行时 $T_{2}$ 排队。实线/虚线箭头表示提交/结果；阴影标记重叠部分。时序为示意图。

### 2.4 无特权输入的交互

仅靠高效执行并不足以确保仿真性能能够迁移到物理机器人上：支撑每次动作的信息同样重要。现有系统提供基于深度的几何信息与完成度检查 (Li et al., 2026)，或者构建物体模型以维护虚拟场景 (Wang et al., 2026)。在物理环境中，即使在静态场景下深度测量也可能存在波动或缺失，且仿真器的任务验证器反馈是不可用的。这些差异促使我们测试智能体是否能够从更有限的观测中推断空间关系并评估进度。

### 2.5 关键设计选择

有效的机器人使用需要仔细设计观测如何到达智能体、指令如何执行以及结果如何指导后续决策。我们引入了六项实际设计选择，涵盖观测与执行一致性、协调运动控制、进度监控、可诊断反馈以及视觉上下文管理。

| ![（a）快照一致性](images/uni-robot-agent_fig_5a.png) | ![（c）协同运动与夹爪控制](images/uni-robot-agent_fig_5c.png) | ![（e）可诊断的数值与视觉反馈](images/uni-robot-agent_fig_5e.png) |
| :---: | :---: | :---: |
| *（a）观测与状态快照一致* | *（c）机械臂与夹爪协同控制* | *（e）可诊断的动作反馈* |
| ![（b）防止通信故障后重复动作](images/uni-robot-agent_fig_5b.png) | ![（d）受监控运动停止判定](images/uni-robot-agent_fig_5d.png) | ![（f）视觉历史滑动窗口](images/uni-robot-agent_fig_5f.png) |
| *（b）不确定执行处理* | *（d）运动停止检测* | *（f）视觉上下文管理* |

**图 5.** 关键设计选择。每一列配对展示了针对物理一致性、动作精度或上下文管理的两项设计。

##### 保持观测与状态一致。

当机器人在图像采集后发生移动时，使用更新后的相机位姿来解释先前选定的像素会混杂两个不同的物理状态。我们将图像、相机标定和机器人状态绑定到一个不可变快照（immutable snapshot）中，并使用该快照进行定位（图 5）。从而使智能体和工具基于同一份记录状态工作。

##### 防止通信失败后的重复动作。

智能体还必须知道哪些动作已经发生：缺失的回复可能意味着反馈丢失，因此重试可能会重复执行一次物理动作。我们记录请求标识和执行状态以拒绝重复请求（图 5）。如果完成状态不确定，在会话尝试恢复执行记录期间会阻塞后续动作；未解决的请求会明确标记为不确定。

##### 协调运动与夹爪控制。

分离的移动指令和夹爪指令会妨碍智能体在移动过程中调整夹爪开合度。我们的 `move` 工具同时接受目标位姿和可选的夹爪开合度，使机械臂和夹爪能够协同动作（图 5）。

##### 检测何时应当停止运动。

在执行过程中，固定的步数可能会过早停止运动，或者在不可达的目标上浪费步数。我们的 `move` 工具根据测量位姿生成中间目标，并在每一步后检查进度（图 5）。这使得工具能够局部调整运动、在到达时停止，并在运动停滞或达到执行上限时交回控制权。附录 D 给出了具体算法和停止条件。

##### 使动作结果可诊断。

到达目标位姿并不意味着物体已被成功抓取或放置。我们在返回结果图像的同时，一并返回数值化的运动反馈，包括位姿误差和停止原因（图 5）。数值区分了微小的残余误差与被拒绝或停滞的运动；图像则展示了对物体的影响。两者结合帮助智能体决定是微调运动还是改变操作策略。

##### 管理不断增长的视觉历史。

这些反馈会不断累积，但旧图像可能会失去相关性，而任务指令和动作记录仍然有用。我们的滑动窗口用文本占位符替换旧图像，同时保留最近的图像及周围文本（图 5）。我们按批次驱逐图像，以在驱逐之间保持提示前缀稳定并支持缓存复用。如果上下文仍然超出预算，我们使用与策略相同的模型并采用 codex CLI (OpenAI, 2026a) 的压缩提示来压缩历史。

## 3 开源模型能否在仿真和真实世界中使用机器人？

有效的机器人使用在很大程度上一直是前沿闭源模型的专利。然而，在本工作中我们表明，开源权重模型在仿真和物理机器人上同样能够取得具有竞争力的性能。特别是，在 RoboDojo 上，Qwen3.8-Flash-Next 在零样本且不使用特权信息的设置下超越了大多数微调后的 VLA 和 WAM 基线，也超越了 RoboDojo 团队公布的 GPT-6 Astra 结果。在先前研究探索较少的真实机器人场景中，开源权重模型也取得了具有竞争力的性能，展现出其真实世界适用性。这些结果凸显了开源机器人使用智能体的可行性，以及合理设计的框架对支持这些模型的重要性。

### 3.1 仿真评估

#### 3.1.1 实验设置

我们在 RoboDojo (Chen et al., 2026a) 的 42 项任务上进行评估，涵盖泛化（generalization）、记忆（memory）、精度（precision）、长时程执行（long-horizon execution）和开放词汇指令遵循（open-vocabulary instruction following）。我们遵循 RoboDojo 的评估协议，报告成功率（SR）和得分（Score，包含部分成功，缩放至 0–100）。结果在三个随机种子和两种布局上取平均（每项任务 6 个回合，共 252 个回合）。附录 G 考察了得分在不同 rollout 次数下的稳定性。12 项泛化任务在每个种子下均配对等权重的标准布局和随机化布局，以测试对物体和场景变化的鲁棒性。按照官方协议，我们先对每个维度内的每项任务结果取平均，再对五个维度的结果取平均。由于在四小时运行中整体性能大致在第三小时趋于平稳，我们为每个回合设定最多 **3 小时**的挂钟时间。

**表 1.** RoboDojo 上的实验结果。每项报告 SR/Score，其中成功率（SR）为百分比，Score 为 0–100 分制。我们的 `uni-robot-agent` 配置不包含任务验证器反馈。启用深度的结果以灰色显示作为参考；我们的主要结果不使用深度。Avg. 为五个能力维度上各项指标的非加权均值。†GAP (Hybrid) 集成了 $\pi_{0.5}$。

| 模型 | 框架 | 泛化 | 精度 | 长时程 | 记忆 | 开放词汇 | 均值$\uparrow$ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| VLA 与 WAM |  |  |  |  |  |  |  |
| $\pi_{0.5}$ | – | 8.17/13.38 | 5.50/12.40 | 14.67/23.54 | 4.67/5.89 | 1.67/1.98 | 6.93/11.44 |
| Hy-Embodied-0.5-VLA | – | 8.39/11.78 | 8.00/13.81 | 14.92/25.74 | 12.11/13.37 | 0.58/0.65 | 8.80/13.07 |
| OpenWAM-$\alpha$ | – | 14.83/20.71 | 9.25/18.45 | 25.33/34.93 | 9.11/10.41 | 1.08/1.41 | 11.92/17.18 |
| Xiaomi-Robotics-1 | – | 17.00/23.54 | 18.83/26.69 | 23.67/38.39 | 6.56/7.81 | 3.58/3.94 | 13.93/20.07 |
| **智能体** |  |  |  |  |  |  |  |
| GPT-6 Astra | RoboProbe | 30.50/33.36 | 4.00/12.65 | 8.25/21.45 | 38.67/43.04 | 31.00/34.36 | 22.48/28.97 |
| GPT-6 Astra | uni-robot-agent | 31.94/37.15 | 20.83/28.75 | 39.58/50.31 | 80.56/80.56 | 60.42/62.71 | 46.67/51.90 |
| GPT-6 Astra | uni-robot-agent + depth | 43.06/47.85 | 29.17/36.04 | 52.08/60.31 | 75.00/75.42 | 62.50/64.17 | 52.36/56.76 |
| Qwen3.8-Flash-Next | RoboProbe | 0.00/0.35 | 0.00/0.83 | 0.00/3.75 | 0.00/0.00 | 4.17/4.58 | 0.83/1.90 |
| Qwen3.8-Flash-Next | RPent | 5.56/9.24 | 4.17/8.02 | 4.17/12.40 | 5.56/5.56 | 2.08/3.54 | 4.31/7.75 |
| Qwen3.8-Flash-Next | GAP (Hybrid)† | 13.89/19.31 | 8.33/16.46 | 18.75/28.85 | 16.67/16.67 | 22.92/23.75 | 16.11/21.01 |
| DeepSeek-V4.1-Flash | uni-robot-agent | 16.67/20.35 | 6.25/16.25 | 4.17/14.79 | 36.11/38.33 | 43.75/45.83 | 21.39/27.11 |
| DeepSeek-V4.1-Flash | uni-robot-agent + depth | 18.06/21.88 | 12.50/19.79 | 10.42/25.31 | 41.67/45.56 | 37.50/38.54 | 24.03/30.22 |
| Qwen3.8-Flash-Next | uni-robot-agent | 18.06/21.60 | 2.08/10.21 | 6.25/23.75 | 52.78/54.72 | 45.83/46.67 | 25.00/31.39 |
| Qwen3.8-Flash-Next | uni-robot-agent + depth | 22.22/25.28 | 18.75/26.35 | 14.58/29.69 | 52.78/56.25 | 39.58/41.88 | 29.58/35.89 |

**无特权输入。** 我们的仿真采用了真实世界机器人应用的输入条件，仅提供 RGB 图像和相机标定、机器人本体感知与描述以及任务指令。我们不允许访问仿真器提供的真实深度、物体的 CAD 资产、隐藏的场景标注、任务验证器反馈以及外部网络访问。我们还在整个实验过程中人工检查，确保模型没有对禁止信息进行任何无效访问。在这些输入约束下，智能体仍然需要清晰的任务描述。部分 RoboDojo 指令遗漏或含糊地描述了任务要求：按键任务指令没有明确说明何时应使用蓝色按钮确认每个红色按钮的按压次数，而搭塔任务指令没有明确木块和木板的排列方式。因此，我们对这些任务规则添加了简短的澄清，而不提供评分标准或验证器逻辑。

为了对比开源权重模型的性能，我们将结果与官方 Astra–RoboProbe (Zhang et al., 2026a) 结果以及 RoboDojo 排行榜 (RoboDojo Team, 2026) 中代表性的 VLA 和 WAM 基线进行比较。为了比较框架的贡献，我们在 `uni-robot-agent`、GAP (Hybrid) (Su et al., 2026)、RoboProbe 和 RPent (Zhang et al., 2026c) 之间对比了 Qwen3.8-Flash-Next 的表现。基线配置详见附录 A。

#### 3.1.2 结果与分析

如表 1 所示，尽管 Qwen3.8-Flash-Next 是开源权重模型，但搭配 `uni-robot-agent` 仍取得了 **25.00%** 的成功率和 **31.39** 的得分，超越了所列的 VLA/WAM 基线以及搭配 RoboProbe 的 GPT-6 Astra（22.48% SR，28.97 Score）。DeepSeek-V4.1-Flash 也超越了 VLA/WAM 基线（**21.39%** SR，**27.11** Score）。此外，切换到其他框架会导致性能大幅下降（在最强基线 GAP 上损失 \$8.89\%$ SR 和 \$10.38$ Score）。综合来看，这些结果证明了两个开源权重模型家族在机器人使用上的竞争力，以及我们的框架对这一性能的重要作用。

无论是开源权重还是闭源 RUA，在记忆和开放词汇任务上往往都比 VLA 和 WAM 基线取得更高的得分。然而，在长时程任务上，Qwen 和 DeepSeek 的表现不如 Xiaomi-Robotics-1 和 OpenWAM-$\alpha$。我们注意到配备 `uni-robot-agent` 的 GPT-6 Astra 表现最佳，这表明 `uni-robot-agent` 的设计选择同样能够使闭源权重模型受益。

### 3.2 真实世界评估

#### 3.2.1 实验设置

我们设计了一个包含 19 项任务的内部基准，涵盖五个等权重的维度：空间理解、物体泛化、指令遵循、组合泛化和未见任务。我们在 `uni-robot-agent` 上评估了 Qwen3.8-Flash-Next 和 GPT-6 Astra，同时在零样本设置下评估了 Dream-1 (Dream Labs, 2026)，而 $\pi_{0.5}$ (Physical Intelligence et al., 2025) 则在每项任务 10 小时的演示数据上进行了微调。所有方法均使用相同的双臂平台。我们注意到我们的智能体额外接收来自 Intel RealSense D405 相机的深度信息，而 $\pi_{0.5}$ 和 Dream-1 仅使用 RGB。图 6 展示了代表性真实世界任务的细节。附录 B 提供了任务目录、评分协议、硬件和基线详情。

![五个维度上的代表性真实世界任务](images/uni-robot-agent_fig_6.png)

**图 6.** 跨五个维度的代表性真实世界任务。场景照片和特写展示了任务细节，并附有示例指令和示意性工具调用。

#### 3.2.2 结果与分析

如表 2 所示，在真实世界实验中，搭配 `uni-robot-agent` 的 Qwen3.8-Flash-Next 与微调后的 $\pi_{0.5}$ 性能相当，并超越了零样本的 Dream-1。当应用于 GPT-6 Astra 时，它以较大优势超越了其他基线。总体而言，RUA 在组合任务和未见任务上表现更好，而 VLA/WAM 在物体泛化任务上表现良好。这些结果表明 `uni-robot-agent` 同样可以应用于真实世界场景。详细分任务结果请参见表 4。

**表 2.** 真实世界评估结果。每项能力满分为 20 分，总分满分为 100 分。分任务结果和评分细节见附录 B。

| 能力维度 | $\pi_{0.5}$ (VLA) | Dream-1 (WAM) | GPT-6 Astra (uni-robot-agent) | Qwen3.8-Flash-Next (uni-robot-agent) |
| --- | --- | --- | --- | --- |
| 空间理解 | 11.25 | 6.50 | 17.00 | 9.00 |
| 物体泛化 | 12.50 | 13.50 | 17.50 | 10.00 |
| 指令遵循 | 14.00 | 9.50 | 18.00 | 13.50 |
| 组合泛化 | 6.00 | 10.00 | 20.00 | 13.00 |
| 未见任务 | 4.00 | 4.00 | 8.00 | 8.00 |
| 总分$\uparrow$ | 47.75 | 43.50 | 80.50 | 53.50 |

## 4 哪些能力赋能机器人使用智能体？

第 3 节的结果确立了开源权重模型进行机器人使用的可行性，但留下了一个重要问题：是什么使这些模型能够胜任这项工作？为了探究这一点，我们进行了三组对比。首先，我们回溯了更早的模型代际，包括 Qwen3.5–3.7 和 GPT-5.6。其次，我们比较了来自不同家族的近期模型，包括 Qwen、DeepSeek、GLM 和 GPT。第三，我们考察了同一代际内不同规模的 Qwen 模型。

我们在 RoboDojo 的 42 项任务上评估了这些额外模型，并采用与第 3 节相同的聚合方式报告 SR 和 Score。对于 Qwen3.8-Flash-Next、DeepSeek-V4.1-Flash 和 GPT-6 Astra，我们复用了第 3 节的结果。其余额外评估使用一个随机种子和一种布局。

### 4.1 跨代际、家族和模型规模的性能表现

![跨模型代际、家族与规模的机器人使用性能](images/uni-robot-agent_fig_7.png)

**图 7.** 跨模型代际、家族和规模的机器人使用性能。搭载 `uni-robot-agent` 在 RoboDojo 上的成功率（上）与得分（下）。机器人使用既非前沿模型专属，也非最新一代独有：GPT-5.6 Sol 已取得不可忽视的性能，而 Qwen3.8-27B 在更大、更早的 Qwen 模型失败的任务上取得了成功。阴影表示闭源模型。

##### 机器人使用早于最新一代模型出现。

图 7 显示，GPT-5.6 Sol 已取得不可忽视的 **19.17%** SR 和 **24.04** Score，而 GPT-6.1 Sol 达到了 **37.50%** SR 和 **45.63** Score。因此，最新一代模型显著提升了机器人使用性能，但这些能力在更早的模型中已经存在。

##### 不同模型家族的模式存在差异。

然而，在所评估的模型中，只有 GPT 系列在最新一代之前的代际中展现出成功的机器人使用。对于 Qwen，仅在 3.8 代中观察到经验证的任务成功：Qwen3.5–3.7 Flash、Qwen3.6–3.7 Plus 和 Qwen3.5-122B 的 SR 均为零，而 Qwen3.8-27B 和 Qwen3.8-Flash-Next 分别取得了 **8.06%** 和 **25.00%**。更重要的是，较新的模型代际本身并不保证任务成功：GLM-5.3 Flash 与较早的 Qwen 模型一样显示出 $0\%$ 的成功率。

##### 模型规模的重要性低于训练分布。

在 Qwen3.8 内部，Flash-Next（125B）取得了比 27B 模型更高的 SR 和 Score。然而，跨代际来看，Qwen3.8-27B 能够完成任务，而所有评估的更早 Qwen 模型——包括 Qwen3.5-122B、Qwen3.7 Plus（$>150$B 参数）和 Qwen3.6 Plus（$>150$B 参数）——的 SR 均为零。我们认为，不同代际之间的训练分布存在显著差异，而这些差异对机器人使用的影响比单纯的模型规模更大。

综上所述，这些结果表明机器人使用既非前沿模型专属，也非在最新一代中统一涌现的能力。较早的 GPT 模型已经取得了不可忽视的性能，而 Qwen3.8-27B 在更大、更早的 Qwen 模型失败的任务上取得了成功。这些截然不同的发展轨迹并非单纯由模型规模或新近程度决定，而是指向不同模型家族和代际所培养的底层能力（即训练分布）的差异。接下来，我们考察失败模式，以识别哪些能力区分了成功的机器人使用与失败。

![与有效机器人使用相关的四项能力](images/uni-robot-agent_fig_8.png)

**图 8.** 与有效机器人使用相关的四项能力。每个模型的 RoboDojo 得分与其在（a）通用视觉理解、（b）空间接地、（c）几何编程和（d）具身推理中错误率的相关性。这些维度上较低的错误率与较高的任务性能相关，表明有效的机器人使用依赖于这些能力的组合。

### 4.2 四大主要失败模式

我们的轨迹分析识别出四种主要的失败类型：*通用视觉理解*，例如误判物体或动作结果；*细粒度指代与空间接地*，例如跨视图选择不一致的对应点；*定位与位姿计算代码*，涉及几何计算、坐标变换或朝向构造中的错误；以及*具身推理*，例如提出物理上不合理的抓取位姿。图 8 总结了十三个模型上的这四种失败类型。

##### 通用视觉理解。

早期 Qwen Flash 和 Plus 模型失败的最直接原因或许是基本的视觉误解。此类错误（包括将 0 误认为 9，或将倒扣的杯子误认为正放的杯子）在 **12.2–23.8%** 的试验中出现。相比之下，此类错误仅出现在 **3.2%** 的 Qwen3.8-27B 试验中，而在性能更强的模型（如 Qwen3.8-Flash 或 GPT-5.6 Sol）中从未出现。这些观察表明，通用视觉理解与其性能密切相关。

##### 空间接地。

除了粗粒度的场景理解外，我们发现模型难以跨相机视图精确定位同一物理特征。为同一特征选择不一致的像素会导致较大的重投影误差，从而使三角测量工具拒绝该结果。因此，我们用因此原因被拒绝的调用比例来衡量定位对应特征的难度。任务性能往往与该失败率呈负相关：Qwen3.8-Flash 和 DeepSeek V4.1 Flash 的失败率低于任务成功率为零的模型。GPT-6.1 Sol 在所有评估模型中取得了最低的空间接地失败率（31.5%），但这一依然可观的剩余错误率凸显出精确空间接地仍是需要进一步改进的共同挑战（图 8b）。

![机器人使用性能与通用模型能力基准的相关性](images/uni-robot-agent_fig_9.png)

**图 9.** 机器人使用性能与通用模型能力。每个点代表一个模型，横轴为基准测试性能，纵轴为 RoboDojo 得分。模型颜色和符号与图 8 一致。虚线表示线性拟合；皮尔逊相关系数基于六个模型计算。

##### 几何编程。

编程技能也与任务性能密切相关，这体现在涉及坐标变换和朝向的几何计算中。早期 Qwen 模型经常颠倒坐标变换或混淆四元数约定，此类错误影响了早期 Flash 和 Plus 组别中 **47.3–81.8%** 的已执行计算。相比之下，Qwen3.8-Flash 的错误率为 **8.2%**，DeepSeek 为 **1.5%**，GPT-5.6 Sol 为 **0.7%**，而 GPT-6.1 Sol 的计算中没有出现错误（图 8c）。

##### 具身推理。

除了感知和计算目标位姿之外，机器人使用还需要具身推理来提出合适的交互方式，包括抓取位姿。由于这种广泛的能力难以直接度量，我们将分析限制在抓取-放置（pick-and-place）任务上，并使用 GPT-6 Astra 来评估所提出的抓取位姿在物理上是否合理。我们报告了在这些任务中模型提出不自然或不可行的抓取位姿且未能纠正的比率（图 8d）。令我们惊讶的是，即使是近期模型也可能缺乏这种能力：GLM 反复未能重新调整手腕朝向以进行抓取，导致许多试验失败，错误率高达 **26.2%**。此类错误在较新的 Qwen 和 GPT 模型中较少见，它们更常选择恰当的抓取朝向。然而，抓取位姿提议只是具身推理的一个实例。GPT-6 Astra 在其他技能上仍然存在困难，包括双臂协调，其中不恰当的交互规划限制了性能。因此，具身推理似乎随着模型代际有所提升，但在这一狭义的抓取分析之外仍然是一个重大瓶颈。

总之，这些失败模式表明，有效的机器人使用依赖于视觉理解、空间接地、几何编程和具身推理的组合，而非单一的机器人专用能力。这说明通用模型能力为机器人使用提供了坚实的基础。因此，我们主张未来的 RUA 训练应当协同发展这些能力——例如，利用机器人数据构建针对每项能力的训练任务——而不是仅仅专注于拟合动作输出。

### 4.3 与通用模型能力的关系

在识别出支撑有效机器人使用的四项关键能力后，我们接下来要问：现有基础模型基准测试在多大程度上能够刻画这些能力？

为了探究这一点，我们将 RoboDojo 性能与四个对应基准上的得分进行比较：用于通用视觉理解的 MMMU-Pro (Yue et al., 2024)、用于具身推理的 ERQA (Gemini Robotics Team et al., 2025)、用于空间接地的 ScreenSpot-Pro (Li et al., 2025) 以及用于代码生成的 LiveCodeBench v6 (Jain et al., 2024)（图 9）。我们在所有四个基准上都观察到了正相关性，其中具身推理和通用视觉理解的相关性尤为强烈，而空间接地表现出较弱的相关性，这可能是因为 ScreenSpot-Pro 评估的是基于 2D 屏幕的接地，而非机器人操作所需的 3D 空间接地。这些发现进一步支持了通用模型能力在机器人使用中的作用，表明这些能力的进步有望转化为机器人性能的提升。

## 5 特权信息分析

如第 2.4 节所述，诸如仿真器提供的精确深度和神谕任务成功反馈等特权输入可以辅助机器人交互。尽管 `uni-robot-agent` 在没有这些输入的情况下运行，但理解它们对机器人使用性能的影响程度仍然十分重要。首先，我们质疑深度这一常用的几何信息来源是否为取得更好性能所必需（RQ1）。其次，由于技能库可能编码了特权信息或特定任务的解决方案，我们对技能库进行了消融实验，以检验性能是否依赖于此类特权信息的泄漏（RQ2）。

### 5.1 RQ1：深度信息如何影响机器人使用？

我们比较了关于深度的三个几何信息层级：带有深度和相机参数的 RGB 图像、带有相机参数的 RGB 图像，以及仅 RGB 图像。在拥有深度和相机参数时，智能体可以直接从像素推断 3D 坐标。仅拥有相机参数时，智能体需要在多个相机中找到对应点的像素。两者都没有时，智能体必须通过图像中物体的空间关系来推断坐标。我们在相同的 42 项基准任务上评估了 GPT-6 Astra 和 Qwen3.8-Flash-Next。由于评估成本限制，Qwen 在每项任务上使用三个种子和两种布局，而 Astra 在每项任务上使用一个种子和一种布局。

在没有深度的情况下，智能体仍然可以利用相机参数通过跨视图三角测量对应点来恢复物体位置。显然，Astra 的得分从 **55.83** 变为 **55.04**，Qwen 的得分从 **35.89** 变为 **31.39**，分别保留了启用深度时得分的 98.6% 和 87.5%（图 10 和图 11），反映出性能损失极小，尤其是在模型能力更强时。附录 E 中的案例进一步表明，Qwen 会自己编写并执行几何代码来推断 3D 坐标，例如跨视图三角测量物体位置以及结合图像测试候选桌面高度。

在没有相机参数（仅 RGB 图像）的情况下，智能体必须从抽象的空间关系中推断 3D 位置，此时 Qwen 的性能急剧下降至 **9.13**，而 Astra 的性能则适度下降至 **31.29**（图 10）。

总而言之，我们发现只要相机参数可用，特权深度信息对于取得强劲的机器人使用性能而言**并非**必需。事实上，随着模型能力的提升，模型能够更有效地从视觉观测中推断 3D 空间关系，从而减少对此类特权输入的依赖。

![几何信息消融实验图例](images/uni-robot-agent_fig_10_legend.png)

| ![（a）GPT-6 Astra 进度](images/uni-robot-agent_fig_10a.png) | ![（b）Qwen3.8-Flash-Next 进度](images/uni-robot-agent_fig_10b.png) | ![（c）最终得分趋势](images/uni-robot-agent_fig_10c.png) |
| :---: | :---: | :---: |
| *（a）GPT-6 Astra* | *（b）Qwen3.8-Flash-Next* | *（c）最终得分随几何信息变化* |

**图 10.** 在更少几何信息下的机器人使用。在启用技能的情况下，跨越 42 项任务的 771 次工具调用所记录的进度与最终得分。

![技能引导对任务性能的影响](images/uni-robot-agent_fig_11.png)

**图 11.** 技能指导对任务性能的影响。搭载 `uni-robot-agent` 的 Qwen3.8-Flash-Next 在启用与禁用技能下的评估结果。误差棒表示近似 95% 自助法（bootstrap）置信区间。

![模型层面的资源–性能权衡](images/uni-robot-agent_fig_12.png)

**图 12.** 模型层面的资源–性能权衡。Astra、Qwen 和 DeepSeek 各自使用 252 个回合。柱状图展示了得分以及每回合的平均资源消耗。

![随 token 用量与时间推进的任务进度](images/uni-robot-agent_fig_13.png)

**图 13.** 任务进度随 token 用量和时间的变化。得分由与图 12 相同模型组别所记录的中间结果聚合而成。曲线保留每个回合最新观测到的得分。

### 5.2 RQ2：技能库对 `uni-robot-agent` 重要吗？

特定任务的技能库可能会编码特权信息或预定义的解决方案，从而简化机器人任务。因此，我们检验 `uni-robot-agent` 的性能是否依赖于其技能库提供的知识。

我们使用 Qwen3.8-Flash-Next，禁用了对机器人技能库和技能编写的访问（保留了任务指令、环境描述和标准机器人工具）。图 11 显示，启用与禁用机器人技能的配置之间仅有很小的整体性能差距。无技能配置取得了 **30.31** 的得分和 **24.58%** 的 SR，保留了启用技能得分（31.39）的 **96.6%**，SR 差距仅为 0.42 个百分点。结果表明，`uni-robot-agent` 在没有技能库的情况下仍能保持相当的性能。该框架支持可复用技能，但其性能并不依赖于特定任务的知识。

## 6 成本与速度分析

在本节中，我们聚焦于 `uni-robot-agent` 在不同模型下所需的时间和资源，并展示 `uni-robot-agent` 的流水线机制显著改善了执行时间。

### 6.1 Token 用量与 API 成本

机器人使用智能体可能会花费大量模型调用和推理来定位物体、尝试抓取或从失败的动作中恢复。我们分析了第 3.1 节的结果，考察了不同模型在执行过程中的任务性能与 token 用量、API 成本及进度之间的关系。参考 API 定价见附录 C。

图 12 显示，Qwen 在性能与成本之间提供了良好的权衡，以每回合 \$1.09 的成本达到了 **31.39** 的得分。Astra 取得了最高得分（**51.90**），但成本高出近 20 倍（每回合 \$21.29）。各模型成本之间的这种巨大差异凸显了推进开源权重模型对于实现经济实惠的机器人使用智能体的价值。

图 13 显示，不同模型取得进展所需的 token 数量存在显著差异。要达到 25 分，Astra 每回合需要 7.4M tokens，少于 Qwen 的 23.5M 和 DeepSeek 的 49.9M。这一趋势在挂钟时间上也同样存在：Astra 在 42.6 分钟后达到 25 分，而 Qwen 和 DeepSeek 分别需要 95.5 分钟和 99.2 分钟。

### 6.2 执行效率

![流水线执行中的模型–动作重叠](images/uni-robot-agent_fig_14.png)

**图 14.** 流水线执行中的模型–动作重叠。蓝色和绿色条分别表示模型请求和物理动作；阴影标记重叠部分。百分比表示与模型请求重叠的动作时间占比。每个子图均从首次动作开始，并使用各自的时间范围。

![五个选定任务上的回合时长对比](images/uni-robot-agent_fig_15.png)

**图 15.** 五项选定任务的回合耗时。在每项配置和任务使用一个回合的条件下比较流水线执行与串行执行（不含仿真器初始化时间）。

第 2.3 节引入的流水线允许模型交互在物理动作执行的同时继续进行。我们选择了五项任务，使用中等推理强度（medium reasoning effort）的 GPT-6 Astra 比较了 `uni-robot-agent` 的流水线执行与串行执行。每项任务在相同种子和布局下对每种配置评估一次。我们测量了不含仿真器初始化的回合耗时，以及模型请求与物理工具执行之间的重叠度。

##### 执行重叠度。

我们测量了物理执行时间中与模型请求重叠的比例。如图 14 所示，在流水线回合中该比例范围为 **84.5% 至 93.8%**，而在所有五个串行回合中均为零，表明大部分物理执行时间都与模型推理实现了流水线化。附录 F 展示了额外的定性案例研究。

##### 回合耗时。

如图 15 所示，流水线运行在所有五项任务上均具有更短的回合耗时，相对于串行执行观察到的耗时缩减范围为 **4.8% 至 73.7%**。例如，`swap_T` 在流水线模式下耗时 12.5 分钟，而串行执行耗时 34.7 分钟；`press_by_number` 则为 13.7 分钟对比 25.0 分钟。

## 7 相关工作

##### 视觉-语言-动作模型与世界-动作模型。

视觉-语言-动作（VLA）模型通过迁移预训练的视觉-语言表征并从多样化的机器人数据中学习，将机器人策略扩展到特定任务演示之外 (Brohan et al., 2023; Kim et al., 2024)。在异构数据源上的训练进一步提升了泛化能力：$\pi_{0.5}$ 通过将机器人经验与语义监督及网络数据相结合，在先前未见过的环境中执行操作 (Physical Intelligence et al., 2025)。世界-动作模型（WAMs）则通过预测建模探索了一条互补的路径。联合视频和动作生成使 DreamZero 能够泛化到未见任务和环境 (Ye et al., 2026)，而 Cosmos Policy 利用预测的未来状态和价值来支持测试时规划 (Kim et al., 2026)。这些进展拓宽了所学策略能够运作的场景及其能够执行的行为。尽管如此，在长时程交互中可靠地利用历史观测以及从失败中恢复，仍然是值得进一步研究的重要方向。

##### 用于机器人控制的工具使用智能体。

工具使用使语言模型能够围绕观测和反馈组织决策。在计算机环境中，智能体通过重复的观测和动作来操作图形界面，将视觉接地与规划和上下文管理相结合 (Anthropic, 2024; Wang et al., 2025; Agashe et al., 2025)。机器人学研究通过技能选择以及感知与控制 API 的程序化组合探索了相关思想 (Ahn et al., 2022; Liang et al., 2022)。环境反馈支持重规划 (Huang et al., 2022)，而空间表征将语言指令连接到物理运动 (Huang et al., 2023)。这些研究共同确立了通用模型通过工具指导交互的方法。在机器人学中，这种交互还必须考虑在动作运行期间不断变化的世界，使得观测、推理和执行的协调成为核心关切。

##### 机器人使用智能体与框架。

近期研究表明，通用多模态模型无需特定任务的机器人训练即可通过工具操作机器人 (Isola, 2026; Zhang et al., 2026a)。这促使人们致力于设计框架（harness），使模型能够通过它观测场景、发出动作并接收反馈。RoboDawn 和 Robo-Harness K1 提供了运动和几何感知工具 (Guo et al., 2026; Li et al., 2026)，而 OpenRUA 则通过终端让编程智能体访问原生 ROS 2 接口 (Chu et al., 2026)。在这些接口之外，Harness VLA 和 GAP 研究了智能体如何通过基于记忆的规划以及对策略生成动作的修正来引导已学习的策略 (Zhang et al., 2026c; Su et al., 2026)。ORA 也展示了开源权重模型的机器人使用，将机器人工具与环境信息及上下文管理相结合 (Yang et al., 2026)。随着机器人使用扩展到更多模型和环境，复用这些组件成为一个重要的系统设计问题。我们围绕这一需求开发了 `uni-robot-agent`，将共享机器人工具与模型运行时及环境适配器分离，从而在更换其中之一时无需重建其他部分。我们还协调工具执行与反馈，使智能体能够在物理动作进行期间继续推理。

## 8 结论

我们提出了 `uni-robot-agent`，这是一个面向机器人使用智能体的统一、模块化框架，具备高效执行与可靠工具。评估结果表明，GPT-6 Astra 在仿真和真实世界操作中均表现出色。更重要的是，我们的结果表明开源权重模型同样能够取得强劲的机器人使用性能：Qwen3.8-Flash-Next 取得了 31.39 的 RoboDojo 得分，超越了已公布的 Astra–RoboProbe 结果（28.97）。这些发现支持对开源权重模型进行进一步研究，使其能够本地部署并通过机器人经验训练进行适配。精确操作和可靠的长时程执行在我们的评估中仍然是挑战。通过提供共享交互接口、可替换组件以及结构化执行反馈，`uni-robot-agent` 为收集机器人交互数据、开发训练方法以及评估其对智能体行为和任务性能的影响提供了一个统一的基础。

## 参考文献

- Saaket Agashe, Kyle Wong, Vincent Tu, Jiachen Yang, Ang Li, Xin Eric Wang (2025). Agent S2: A Compositional Generalist-Specialist Framework for Computer Use Agents. *arXiv preprint arXiv:2504.00906*. [https://arxiv.org/abs/2504.00906](https://arxiv.org/abs/2504.00906)
- Michael Ahn, Anthony Brohan, Noah Brown, Yevgen Chebotar, Omar Cortes, Byron David, Chelsea Finn, Chuyuan Fu, et al. (2022). Do As I Can, Not As I Say: Grounding Language in Robotic Affordances. *arXiv preprint arXiv:2204.01691*. [https://arxiv.org/abs/2204.01691](https://arxiv.org/abs/2204.01691)
- Anthropic (2024). Developing a Computer Use Model. [https://www.anthropic.com/news/developing-computer-use](https://www.anthropic.com/news/developing-computer-use)
- Anthropic (2026). Introducing Claude Opus 5.5. [https://www.anthropic.com/claude-opus-5-5](https://www.anthropic.com/claude-opus-5-5)
- Anthony Brohan, Noah Brown, Justice Carbajal, Yevgen Chebotar, Xi Chen, Krzysztof Choromanski, Tianli Ding, Danny Driess, et al. (2023). RT-2: Vision-Language-Action Models Transfer Web Knowledge to Robotic Control. *arXiv preprint arXiv:2307.15818*. [https://arxiv.org/abs/2307.15818](https://arxiv.org/abs/2307.15818)
- Tianxing Chen, Yue Chen, Zixuan Li, Junyuan Tang, Kailun Su, Haoran Lu, Weijie Wan, Baijun Chen, Songling Liu, Haowen Yan, Honghao Su, Zhiyang Dou, Kaixuan Wang, Dandan Zhang, Yunze Liu, Yan Qin, Qiwei Liang, Qiwei Wu, Zijian Lin, Wenwei Lin, Yuran Wang, Minghua He, Tianshu Wu, Ruihai Wu, Jingquan Zhou, Kai-Chong Lei, Haibao Yu, Yuanfeng Ji, Weiyang Jin, Guanyu Lin, Xiaofan Li, Qi Xiong, Renjing Xu, Zhongyu Li, Wenhao Chai, Enze Xie, Ziwei Wang, Yao Mu, Hao Dong, Wojciech Matusik, Mingyu Ding, Wenbo Ding, Ping Luo, Masayoshi Tomizuka (2026). RoboDojo: A Unified Sim-and-Real Benchmark for Comprehensive Evaluation of Generalist Robot Manipulation Policies. *arXiv preprint arXiv:2607.04434*. [https://arxiv.org/abs/2607.04434](https://arxiv.org/abs/2607.04434)
- Yanzhe Chen, Zechen Bai, Zhijun Cao, Wenzheng Zeng, Kevin Qinghong Lin, Yiqi Lin, Guoqiang Liang, Kevin Yuchen Ma, Qiming Huang, Mike Zheng Shou (2026). Show-Harness: Just a VLM Agent Can Play Robots. *arXiv preprint arXiv:2609.10522*. [https://arxiv.org/abs/2609.10522](https://arxiv.org/abs/2609.10522)
- Zhaoyang Chu, Earl T. Barr, Claire Le Goues, Peter O'Hearn, Mark Harman, Federica Sarro, He Ye (2026). OpenRUA: Robot-Use Agents Are Zero-Shot Visuomotor Policies. *arXiv preprint arXiv:2610.02459*. [https://arxiv.org/abs/2610.02459](https://arxiv.org/abs/2610.02459)
- Alibaba Cloud (2026). Qwen3.8-Flash: Model Information and Pricing. [https://help.aliyun.com/zh/model-studio/qwen3-8-flash](https://help.aliyun.com/zh/model-studio/qwen3-8-flash)
- DeepSeek (2026). Models and Pricing. *DeepSeek API Documentation*. [https://api-docs.deepseek.com/zh-cn/quick_start/pricing/](https://api-docs.deepseek.com/zh-cn/quick_start/pricing/)
- DeepSeek-AI (2026). DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression. *arXiv preprint arXiv:2609.19969*. [https://arxiv.org/abs/2609.19969](https://arxiv.org/abs/2609.19969)
- Letian Fu, Justin Yu, Karim El-Refai, Ethan Kou, Haoru Xue, Huang Huang, Wenli Xiao, Guanzhi Wang, Dantong Niu, Fei-Fei Li, et al. (2026). CaP-X: A framework for benchmarking and improving coding agents for robot manipulation. *arXiv preprint arXiv:2603.22435*.
- Meng-Hao Guo, Zhe-Han Mo, Jia-Jun Wang, Yi Zhang, Kejin Wang, Yi-Xuan Deng, Jia-Peng Zhang, Yongming Rao, Shi-Min Hu (2026). Transferring the Intelligence of VLMs to Robotic Control. *arXiv preprint arXiv:2609.22966*. [https://arxiv.org/abs/2609.22966](https://arxiv.org/abs/2609.22966)
- Wenlong Huang, Fei Xia, Ted Xiao, Harris Chan, Jacky Liang, Pete Florence, Andy Zeng, Jonathan Tompson, Igor Mordatch, Yevgen Chebotar, Pierre Sermanet, Noah Brown, Tomas Jackson, Linda Luu, Sergey Levine, Karol Hausman, Brian Ichter (2022). Inner Monologue: Embodied Reasoning through Planning with Language Models. *arXiv preprint arXiv:2207.05608*. [https://arxiv.org/abs/2207.05608](https://arxiv.org/abs/2207.05608)
- Wenlong Huang, Chen Wang, Ruohan Zhang, Yunzhu Li, Jiajun Wu, Li Fei-Fei (2023). VoxPoser: Composable 3D Value Maps for Robotic Manipulation with Language Models. *arXiv preprint arXiv:2307.05973*. [https://arxiv.org/abs/2307.05973](https://arxiv.org/abs/2307.05973)
- Physical Intelligence, Kevin Black, Noah Brown, James Darpinian, Karan Dhabalia, Danny Driess, Adnan Esmail, Michael Equi, Chelsea Finn, et al. (2025). $\pi_{0.5}$: A Vision-Language-Action Model with Open-World Generalization. *arXiv preprint arXiv:2504.16054*. [https://arxiv.org/abs/2504.16054](https://arxiv.org/abs/2504.16054)
- Phillip Isola (2026). Robot-Use Agents. [https://web.mit.edu/phillipi/www/writing/robot-use-agents.html](https://web.mit.edu/phillipi/www/writing/robot-use-agents.html)
- Naman Jain, King Han, Alex Gu, Wen-Ding Li, Fanjia Yan, Tianjun Zhang, Sida Wang, Armando Solar-Lezama, Koushik Sen, Ion Stoica (2024). LiveCodeBench: Holistic and Contamination Free Evaluation of Large Language Models for Code. *arXiv preprint arXiv:2403.07974*. [https://arxiv.org/abs/2403.07974](https://arxiv.org/abs/2403.07974)
- Mengzhao Jia, Yang Lin, Xixin Zhang, Zhihan Zhang, Xiaobai Liu, Meng Jiang (2026). Agent as policy for robotic manipulation. *arXiv preprint arXiv:2609.12541*.
- Moo Jin Kim, Karl Pertsch, Siddharth Karamcheti, Ted Xiao, Ashwin Balakrishna, Suraj Nair, Rafael Rafailov, Ethan Foster, Grace Lam, Pannag Sanketi, Quan Vuong, Thomas Kollar, Benjamin Burchfiel, Russ Tedrake, Dorsa Sadigh, Sergey Levine, Percy Liang, Chelsea Finn (2024). OpenVLA: An Open-Source Vision-Language-Action Model. *arXiv preprint arXiv:2406.09246*. [https://arxiv.org/abs/2406.09246](https://arxiv.org/abs/2406.09246)
- Moo Jin Kim, Yihuai Gao, Tsung-Yi Lin, Yen-Chen Lin, Yunhao Ge, Grace Lam, Percy Liang, Shuran Song, Ming-Yu Liu, Chelsea Finn, Jinwei Gu (2026). Cosmos Policy: Fine-Tuning Video Models for Visuomotor Control and Planning. *arXiv preprint arXiv:2601.16163*. [https://arxiv.org/abs/2601.16163](https://arxiv.org/abs/2601.16163)
- Dream Labs (2026). Zero-Shot to New Robots: Introducing Dream-1. [https://dreamlabs.ai/research/dream-1](https://dreamlabs.ai/research/dream-1)
- Kaixin Li, Ziyang Meng, Hongzhan Lin, Ziyang Luo, Yuchen Tian, Jing Ma, Zhiyong Huang, Tat-Seng Chua (2025). ScreenSpot-Pro: GUI Grounding for Professional High-Resolution Computer Use. *arXiv preprint arXiv:2504.07981*. [https://arxiv.org/abs/2504.07981](https://arxiv.org/abs/2504.07981)
- Zexi Li, Yehang Zhang, Wenqian Li, Haojian Huang, Chenxu Wang, Shiyuan Deng, Yangkai Wei, Tianyi Zhang, Binghui Xie, Bohan Zhou, Yifan Chang, Kaiwen Zhou, Ying-Cong Chen, James Cheng, Yinchuan Li (2026). Robo-Harness K1: Harnessing Robot-Use Agents via Perception Augmentation. *arXiv preprint arXiv:2609.29389*. [https://arxiv.org/abs/2609.29389](https://arxiv.org/abs/2609.29389)
- Jacky Liang, Wenlong Huang, Fei Xia, Peng Xu, Karol Hausman, Brian Ichter, Pete Florence, Andy Zeng (2022). Code as Policies: Language Model Programs for Embodied Control. *arXiv preprint arXiv:2209.07753*. [https://arxiv.org/abs/2209.07753](https://arxiv.org/abs/2209.07753)
- Runyu Lu, Yubo Wu, Ethan Kou, Letian Fu, Wenli Xiao, Ajay Mandlekar, Yinzhen Xu, Guanya Shi, Ken Goldberg, Ang Chen, et al. (2026). ASPIRE: Agentic/Skills Discovery for Robotics. *arXiv preprint arXiv:2607.00272*.
- OpenAI (2026). GPT-6 Astra: A New Generation of Intelligence. [https://openai.com/index/gpt-6-astra/](https://openai.com/index/gpt-6-astra/)
- OpenAI (2026). GPT-6 Astra Model: API Pricing. [https://developers.openai.com/api/docs/models/gpt-6-astra](https://developers.openai.com/api/docs/models/gpt-6-astra)
- OpenAI (2026). Codex CLI: Lightweight coding agent that runs in the terminal. *GitHub repository*.
- Bince Qu, Wei Chen, Bo Zhang (2026). RoboHarness: A Simple Harness Outperforms VLA and World Action Models. *arXiv preprint arXiv:2610.14018*. [https://arxiv.org/abs/2610.14018](https://arxiv.org/abs/2610.14018)
- Ruiyang Si, Jianxin Bi, Shunyu Yang, Rui Ni, Wenbo Huang, Qiang Wang, Shulong Jiang, Yintianrun Zhang, Feixiang Ruan, Kewei Zhang, Duomin Wang, Xiuyu Li, Haiwen Feng, Zhen Dong, Daquan Zhou (2026). Fewer tokens, better action: GPT-6 Astra robot agents with 14% higher success rate but 65% fewer tokens. *arXiv preprint arXiv:2610.01939*.
- Jiayi Su, Yixin Zheng, Mi Yan, Li Yi, Zhizheng Zhang, He Wang (2026). GPT 6 Astra as an Embodied Policy. *Technical report and code*. [https://github.com/anonymous-report-421/GPT-as-Policy](https://github.com/anonymous-report-421/GPT-as-Policy)
- Gemini Robotics Team, Saminda Abeyruwan, Joshua Ainslie, Jean-Baptiste Alayrac, et al. (2025). Gemini Robotics: Bringing AI into the Physical World. *arXiv preprint arXiv:2503.20020*. [https://arxiv.org/abs/2503.20020](https://arxiv.org/abs/2503.20020)
- RoboDojo Team (2026). RoboDojo Simulation Leaderboard. [https://robodojo-benchmark.com/leaderboard](https://robodojo-benchmark.com/leaderboard)
- Qwen Team (2026). Qwen3.8-Flash-Next: A New Architecture, Towards Ultimate Cost-Efficiency. [https://qwen.ai/blog?id=qwen3.8-flash-next](https://qwen.ai/blog?id=qwen3.8-flash-next)
- Haoming Wang, Haoyang Zou, Huatong Song, Jiazhan Feng, Junjie Fang, Junting Lu, Longxiang Liu, Qinyu Luo, et al. (2025). UI-TARS-2 Technical Report: Advancing GUI Agent with Multi-Turn Reinforcement Learning. *arXiv preprint arXiv:2509.02544*. [https://arxiv.org/abs/2509.02544](https://arxiv.org/abs/2509.02544)
- Jiayu Wang, Yue Yu, Bin Zhu, Zhiyao Yang, Jingjing Chen (2026). SpatialHarness: Test-Time Spatial Scaffolding for Fine Robotic Manipulation. *arXiv preprint arXiv:2610.12457*. [https://arxiv.org/abs/2610.12457](https://arxiv.org/abs/2610.12457)
- Jiayu Wang, Yue Yu, Bin Zhu, Zhiyao Yang, Jingjing Chen (2026). SpatialHarness: Test-Time Spatial Scaffolding for Fine Robotic Manipulation. *arXiv preprint arXiv:2610.12457*. [https://arxiv.org/abs/2610.12457](https://arxiv.org/abs/2610.12457)
- Xinyi Wang, Bangzheng Li, Hanyu Wang, Lin Zhang, Andrea Yaoyun Cui, Zhenggang Tang, Shyamal Buch, Dejia Xu (2026). SEAR: Self-Evolving Agentic Robotics. *arXiv preprint arXiv:2610.18792*. [https://arxiv.org/abs/2610.18792](https://arxiv.org/abs/2610.18792)
- Yuanbo Yang, Siyi Chen, Jun Gao, Hao Zhang (2026). ORA: Open Robot-Use Agents. *Software release*. [https://github.com/hao-ai-lab/ORA](https://github.com/hao-ai-lab/ORA)
- Seonghyeon Ye, Yunhao Ge, Kaiyuan Zheng, Shenyuan Gao, Sihyun Yu, George Kurian, Suneel Indupuru, You Liang Tan, et al. (2026). World Action Models are Zero-shot Policies. *arXiv preprint arXiv:2602.15922*. [https://arxiv.org/abs/2602.15922](https://arxiv.org/abs/2602.15922)
- Xiang Yue, Tianyu Zheng, Yuansheng Ni, Yubo Wang, Kai Zhang, Shengbang Tong, Yuxuan Sun, Botao Yu, Ge Zhang, Huan Sun, Yu Su, Wenhu Chen, Graham Neubig (2024). MMMU-Pro: A More Robust Multi-discipline Multimodal Understanding Benchmark. *arXiv preprint arXiv:2409.02813*. [https://arxiv.org/abs/2409.02813](https://arxiv.org/abs/2409.02813)
- Wenbo Zhang, Kaixuan Wang, Yutao Ouyang, Xiaoyu Huang, Liyang Li, Kailun Su, Weiyang Jin, Wenhao Chai, Haotian Liang, Zhiyang Dou, Yue Chen, Tianxing Chen (2026). An Unexpected Robot Policy: Early Evaluations of GPT-6 Astra on RoboDojo and Beyond. *arXiv preprint arXiv:2609.24170*. [https://arxiv.org/abs/2609.24170](https://arxiv.org/abs/2609.24170)
- Yixian Zhang, Huanming Zhang, Feng Gao, Xiao Li, Zhihao Liu, Yi Nie, Chunyang Zhu, Jiaxing Qiu, Yuchen Yan, Jiyuan Liu, Wenhao Tang, Jiaji Rao, Zhengru Fang, Changxu Wei, Yu Wang, Wenbo Ding, Chao Yu (2026). Harness VLA: Steering Frozen VLAs into Reliable Manipulation Primitives via Memory-Guided Agents. *arXiv preprint arXiv:2607.08448*. [https://arxiv.org/abs/2607.08448](https://arxiv.org/abs/2607.08448)
- Yehang Zhang, Haojian Huang, Yifan Chang, Jianchong Su, Bohan Zhou, Yingjie Xu, Wosong Chen, Tianhao Zhou, Chenxu Wang, Tianyi Zhang, Yangkai Wei, Wenqian Li, Shiyuan Deng, Yinchuan Li, Ying-Cong Chen, Zexi Li (2026). World Action Agent: Harnessing VLMs for Robot Manipulation via World Action Rehearsal. *arXiv preprint arXiv:2609.29964*. [https://arxiv.org/abs/2609.29964](https://arxiv.org/abs/2609.29964)

---

## 附录 A 实验设置与可复现性配置

##### 仿真基准与基线。

RoboDojo 在 Isaac Sim 中提供了 42 项任务 (Chen et al., 2026a)。我们使用 Qwen3.8-Flash-Next 作为规划器来比较各智能体框架。GPT-as-Policy (GAP) (Su et al., 2026) 采用其与 $\pi_{0.5}$ 结合的混合配置；RoboProbe (Zhang et al., 2026a) 和 RPent (Zhang et al., 2026c) 采用其默认配置。表 1 还包含了已公布的 Astra–RoboProbe 结果以及 RoboDojo 排行榜 (RoboDojo Team, 2026) 中代表性的视觉-语言-动作（VLA）和世界-动作模型（WAM）。

##### 推理强度。

我们对 GPT-6 Astra 使用 medium 推理强度，对 GPT-5.6 Sol 和 GPT-6.1 Sol 均使用 high，对所有 Qwen 系列模型使用 xhigh，对 DeepSeek-V4.1-Flash 使用 max。

## 附录 B Real Eval 基准详情

Real Eval 在双臂夹爪平台上通过五个能力维度评估桌面操作：*空间理解*、*物体泛化*、*指令遵循*、*组合泛化*和*未见任务*。其测试目录包含 19 个评估条目，每个维度分配 20 分，总分 100 分。每个评估条目指定了一项操作以及所测试的变化：例如，叠碗同时作为物体泛化测试和方向遵循测试出现。因此，即使共享同一操作基元，该目录也能区分物体、语言和任务结构上的变化。表 3 给出了完整的测试目录及其评分标准。

### B.1 硬件与基线

所有方法均在配备两台 X5 机械臂和三台 Intel RealSense D405 相机的 ARX AC one 双臂平台上运行，包含一个头部视角和每条机械臂上的腕部视角。我们评估了分别以 GPT-6 Astra 和 Qwen3.8-Flash-Next 作为规划器的 `uni-robot-agent`，并将这两种配置与在同一平台上采集的演示数据微调后的 $\pi_{0.5}$ (Physical Intelligence et al., 2025) 进行比较。我们还纳入了 Dream-1 (Dream Labs, 2026)，这是一个通过其公开 API（`dreamlabs/dream-1-beta`）进行零样本评估的世界-动作模型。在真实世界评估中，`uni-robot-agent` 额外使用了 D405 深度流，而 $\pi_{0.5}$ 和 Dream-1 原生仅接收 RGB 图像。

### B.2 训练任务目录与采集协议

配套的训练目录列出了 30 个任务模板和 1,550 条轨迹：其中 27 个模板各包含 50 条轨迹，而拉袋子拉链、投硬币和抽纸巾分别包含 100、80 和 20 条轨迹。这些模板涵盖堆叠与分类、物体传递与交接、容器装载、布料操作、表面擦拭以及按钮、开关、抽屉和微波炉门的操作。采集协议按特定任务的间隔变化物体摆放位置、材质、颜色、容器排列以及桌面外观。例如，叠纸杯使用 4 到 6 个不同位置的倒扣纸杯，每 5 条轨迹更换一次纸杯材质，每 10 条轨迹更换一次桌垫。试管转移使用 3 到 4 个不同尺寸的试管，每 5 条轨迹反转一次转移方向。叠布包含每条轨迹两次折叠，每 3 条轨迹改变一次布料朝向，每 6 条轨迹更换一次布料。这些采集设置确立了参考操作及其变化，测试目录据此定义新的物体、指令和动作组合。该目录用于微调端到端具身策略（如 $\pi_{0.5}$），而 `uni-robot-agent` 未使用任何此类演示数据；因此，对于 `uni-robot-agent`，每个条目均以零样本方式评估，五个维度刻画了每个条目所引入的变化类型。

### B.3 评估维度

##### 空间理解。

该维度包含一个简单条目（水果转移）、两个中等条目（叠布和抽盘子）以及两个复杂条目（试管转移和挂马克杯）。水果转移将樱桃、香蕉、苹果、橙子和甜瓜从碗或盘子移入篮中。叠布变化尺寸和朝向。抽盘子要求一只手臂抬起瓶子，另一只手臂取出并叠放其下方的盘子。试管转移和挂马克杯进一步区分了获取物体与完成后续放置。

##### 物体泛化。

操作保持为递瓶子或叠碗，而操作物体发生变化。交接引入了茶饮瓶、椰子水瓶和矿泉水瓶，以及带手柄的不锈钢杯和塑料杯。叠碗引入了不锈钢碗、大小纸碗、陶瓷碗和大沙拉碗。这些变化考察了形状、尺寸、材质以及可用抓取几何构型的差异。

##### 指令遵循。

三项测试分别考察颜色、物体和空间语言接地。按颜色条件叠杯在桌面上放置两个或三个不同颜色的杯子，并指定将哪种颜色叠放到另一种颜色上。按物体条件抓取-放置使用玩具车、五种水果、积木和三种餐具，并以碗、盘子和篮子作为目标容器。按方向条件叠碗要求从左到右或从右到左排列。这些测试评估物理上可行的操作是否能准确指向所请求的物体、目的地和空间关系。

##### 组合泛化。

四个条目重新组合了熟悉的操作、物体和语义约束。抽纸巾并丢弃将两个动作串联为一个目标。叠正放的杯子相对于倒扣纸杯的训练模板改变了物体构型。用抹布擦白板将擦拭操作与任务目录中别处使用的物体结合起来，替代了训练中指定的白板擦。按颜色排列方块将准则从训练目录中指定的按大小排序改为按颜色排序。这些案例共同测试了动作序列组合、物体替换和语义重组。

##### 未见任务。

最后一个维度按与训练目录的关系组织迁移评估。关微波炉门孤立了微波炉装载流程中的一个子动作。从微波炉取出碗和展开抹布反转了相应的装载和折叠操作。叠书被列为组合动作，而搭建三层汉诺塔被列为全新动作。

图 6 展示了跨五个维度的代表性任务。

**表 3：完整的 Real Eval 测试目录。每个维度预算为 20 分，得分上限遵循源规范。编号与表 4 一致。**

| ID | 任务 | 任务变化与评分标准 | 满分 |
| --- | --- | --- | --- |
| **空间理解** | | | **20** |
| 1 | 抓取-放置（水果） | 将樱桃、香蕉、苹果、橙子和甜瓜从碗或盘子移入篮中。每次试验中每种水果成功放置得 1 分。 | 5 |
| 2 | 叠抹布 | 折叠大号、小号及斜放的抹布。每种条件成功折叠得 1 分。 | 3 |
| 3 | 双臂抽盘子 | 一只手臂抬起瓶子，另一只手臂取出并叠放盘子。每条手臂的指定动作每次试验得 0.5 分。 | 4 |
| 4 | 将试管插入架中 | 将试管从一个架子转移并插入另一个架子。每次抓取得 0.5 分，每次插入得 0.5 分。 | 4 |
| 5 | 挂马克杯 | 将马克杯挂在架子上。每次抓取得 0.5 分，每次成功挂起得 0.5 分。 | 4 |
| **物体泛化** | | | **20** |
| 6 | 双臂递瓶子 | 新的饮料瓶和带手柄的不锈钢/塑料杯。每次成功交接得 1 分，上限 10 分。 | 10 |
| 7 | 叠碗（新物体） | 新的不锈钢碗、大小纸碗、陶瓷碗和大沙拉碗。每次成功叠放得 1 分，上限 10 分。 | 10 |
| **指令遵循** | | | **20** |
| 8 | 叠杯（颜色顺序） | 双色和三色设置；每正确区分一种颜色配置得 1 分，每种设置上限 5 分。 | 10 |
| 9 | 抓取-放置（多样物体） | 在玩具车、五种水果、积木和三种餐具中选择；放入碗、盘子或篮子中。每正确区分一个物体和一种容器类别各得 0.5 分。 | 6.5 |
| 10 | 叠碗（指定方向） | 遵循左/右和上/下关系。左/右区分得 2 分；上/下区分得 1.5 分。 | 3.5 |
| **组合泛化** | | | **20** |
| 11 | 抽纸巾并丢弃 | 从纸巾盒中抽出纸巾并扔进垃圾桶。每次抽出和每次丢弃各得 0.5 分，各自上限 2 分。 | 4 |
| 12 | 叠正放的杯子 | 开口朝上叠放纸杯。每次成功叠放得 1 分。 | 4 |
| 13 | 擦白板 | 用抹布擦拭白板。每次成功擦拭得 1 分。 | 4 |
| 14 | 排列方块（颜色顺序） | 在双色和三色设置中按颜色排列方块；每正确区分一种配置得 1 分，每种设置上限 4 分。 | 8 |
| **未见任务** | | | **20** |
| 15 | 关微波炉门 | 子动作迁移：关闭微波炉门。每次成功得 1 分。 | 4 |
| 16 | 从微波炉取出碗 | 逆向动作：从微波炉中取出碗。每次成功得 1 分。 | 4 |
| 17 | 展开抹布 | 逆向动作：展开抹布。每次成功得 1 分。 | 4 |
| 18 | 叠书 | 组合动作：叠放笔记本。每次成功得 1 分。 | 4 |
| 19 | 汉诺塔 | 全新动作：搭建三层汉诺塔。每次成功得 1 分。 | 4 |

**表 3：Real Eval 测试目录（续）。**

### B.4 分任务结果

表 4 报告了支撑表 2 的各项单独任务得分，使用上述任务 ID 和评分标准。

### B.5 评分协议

在每次试验前，评估员重置场景并随机化物体摆放位置与目标区域。每项任务提供一组释义指令池；评估员每次试验从中选取一条作为唯一任务规范传递给被测方法。包括 $\pi_{0.5}$ 和 `uni-robot-agent` 在内的所有方法均接收相同的任务级指令，不提供特定任务的演示、子任务规划或提示。每次试验后，评估员记录每项评分标准是否满足，所有方法均采用相同的评分细则进行评分。

令 $\mathcal{T}_{d}$ 表示维度 $d$ 中的评估条目集合，令 $p_{t}$ 和 $m_{t}$ 分别为条目 $t$ 的实得分数和规定满分。该基准的分数分配为

$$
S_{d}=\sum_{t\in\mathcal{T}_{d}}p_{t},\qquad\sum_{t\in\mathcal{T}_{d}}m_{t}=20,\qquad\mathrm{Score}_{\mathrm{Real\,Eval}}=\sum_{d=1}^{5}S_{d},
$$

其中 $0\leq p_{t}\leq m_{t}$，总分采用 0–100 分制。等额的维度预算使五项能力均得到充分体现，而单个任务的权重遵循源评分细则。指令测试还对正确区分的颜色、物体、容器或方向给予分数。因此，总分是一种基于评分细则的能力得分，而非完全达成目标的回合比例。特别是，成功抓取但随后插入失败可以获得部分分数，而不构成完整的任务成功。

**表 4.** Real Eval 上的分任务结果。每项能力小计满分为 20 分，总分满分为 100 分。任务 ID 对应表 3；评分细节见附录 B.5。

| ID | 任务 | 满分 | $\pi_{0.5}$ (VLA) | Dream-1 (WAM) | GPT-6 Astra (uni-robot-agent) | Qwen3.8-Flash-Next (uni-robot-agent) |
| --- | --- | --- | --- | --- | --- | --- |
| **空间理解** |  |  |  |  |  |  |
| 1 | 抓取-放置（水果） | 5 | 2 | 3 | 5 | 3 |
| 2 | 叠抹布 | 3 | 1.75 | 1.5 | 3 | 1 |
| 3 | 双臂抽盘子 | 4 | 3 | 0 | 2 | 1 |
| 4 | 将试管插入架中 | 4 | 2 | 1 | 3 | 2 |
| 5 | 挂马克杯 | 4 | 2.5 | 1 | 4 | 2 |
|  | 小计 | 20 | 11.25 | 6.50 | 17.00 | 9.00 |
| **物体泛化** |  |  |  |  |  |  |
| 6 | 双臂递瓶子 | 10 | 2.5 | 5.5 | 10 | 4 |
| 7 | 叠碗（新物体） | 10 | 10 | 8 | 7.5 | 6 |
|  | 小计 | 20 | 12.50 | 13.50 | 17.50 | 10.00 |
| **指令遵循** |  |  |  |  |  |  |
| 8 | 叠杯（颜色顺序） | 10 | 6 | 1 | 8 | 5 |
| 9 | 抓取-放置（多样物体） | 6.5 | 6 | 6.5 | 6.5 | 6.5 |
| 10 | 叠碗（指定方向） | 3.5 | 2 | 2 | 3.5 | 2 |
|  | 小计 | 20 | 14.00 | 9.50 | 18.00 | 13.50 |
| **组合泛化** |  |  |  |  |  |  |
| 11 | 抽纸巾并丢弃 | 4 | 0 | 4 | 4 | 1 |
| 12 | 叠正放的杯子 | 4 | 4 | 0 | 4 | 0 |
| 13 | 擦白板 | 4 | 2 | 4 | 4 | 4 |
| 14 | 排列方块（颜色顺序） | 8 | 0 | 2 | 8 | 8 |
|  | 小计 | 20 | 6.00 | 10.00 | 20.00 | 13.00 |
| **未见任务** |  |  |  |  |  |  |
| 15 | 关微波炉门 | 4 | 4 | 4 | 4 | 4 |
| 16 | 从微波炉取出碗 | 4 | 0 | 0 | 0 | 0 |
| 17 | 展开抹布 | 4 | 0 | 0 | 0 | 0 |
| 18 | 叠书 | 4 | 0 | 0 | 2 | 4 |
| 19 | 汉诺塔 | 4 | 0 | 0 | 2 | 0 |
|  | 小计 | 20 | 4.00 | 4.00 | 8.00 | 8.00 |
|  | 总分$\uparrow$ | 100 | 47.75 | 43.50 | 80.50 | 53.50 |

## 附录 C API 成本估算

更少的 token 并不一定意味着更低的成本：不同模型在输入、缓存输入和输出上的定价各不相同。对于第 6.1 节中的比较，我们通过将表 5 中的公开费率应用于每次请求记录的用量，并对整个回合的费用求和来估算 API 成本。未缓存输入和缓存输入分开计费。推理 token 已包含在输出用量中，仅计算一次。记录的重试包含在内；无法恢复用量的请求则不予估算。

**表 5.** 用于成本分析的参考 API 费率。费率按所列货币每百万 token 计价。

| 模型 / 定价条件 | 货币 | 输入 | 缓存输入 | 输出 |
| --- | --- | --- | --- | --- |
| GPT-6 Astra (OpenAI, 2026b) | USD | 10.00 | 1.00 | 50.00 |
| Qwen3.8-Flash (Alibaba Cloud, 2026) | CNY | 0.80 | 0.10 | 2.70 |
| DeepSeek-V4.1-Flash (峰时) (DeepSeek, 2026) | CNY | 2.00 | 0.04 | 8.00 |
| DeepSeek-V4.1-Flash (谷时) | CNY | 1.00 | 0.02 | 4.00 |

费率于 2026 年 10 月 22–23 日存档。Qwen 采用北京地域的 `qwen3.8-flash` 费率。所有成本均以美元（USD）报告，人民币价格按 1 美元兑 6.6729 人民币换算。

**Astra。** 长上下文请求和缓存写入适用额外的定价规则。超过 272K 输入 token 的请求按输入和缓存费率的两倍以及输出费率的 1.5 倍计费。对于记录的缓存写入，我们采用 30 分钟保留期的费率 12.50 美元/百万 token，并在未指定保留时长时同样适用该费率。

**DeepSeek。** 适用费率取决于请求处理的时间。我们使用记录的响应时间，若不可用则回退到请求开始时间。峰时费率适用于亚洲/上海时区工作日的 09:00–12:00 和 14:00–18:00；其余所有时间均采用谷时费率。所评估的请求均未落在法定节假日。

## 附录 D 受监控的运动执行

第 2.5 节描述的执行监控解决了机器人控制中的一个基本难题：发出运动指令并不能保证机器人已经到达目标。规划可能会拒绝一条指令，或者执行可能会停止取得进展。因此，`move` 工具通过有界路点（bounded waypoints）推进，在每一步之后检查返回的状态，并报告执行结束的原因，以便智能体决定下一步操作。

算法 1 给出了不含夹爪开合度目标的单条活动机械臂的这一循环。我们将请求的位姿记为 $g=(p_{g},q_{g})$，将执行目标记为 $\tilde{g}$，初始时等于 $g$。两者分开维护是因为在支持的情况下，规划拒绝可能会在原始容差范围内导向一个替代执行目标。其他机械臂保持其初始位姿和夹爪指令。对于多臂请求，每条活动机械臂都有自己的位姿追踪器，且所有目标位姿都必须到达；伪代码中省略了可选的夹爪开合度检查。

**算法 1.** 仅位姿 `move` 请求的受监控执行。

> **输入（Require）：** 目标 $g$，容差 $(\epsilon_p,\epsilon_q)$，路点上限 $\delta$，旋转半径 $r$，已接受步数预算 $B$  
> **输出（Ensure）：** 实际位姿、目标误差、到达标志、步数、停止原因及诊断证据

| # | 流程 | 注释 |
| ---: | --- | --- |
| 1 | $s \gets \textsc{ReadState}()$; $\tilde{g} \gets g$; $k \gets 0$; $a \gets \mathrm{false}$ | |
| 2 | 用 $s$ 与 $\tilde{g}$ 初始化进度历史 $H$；$z \gets \texttt{max\_steps}$ | |
| 3 | **while** $k < B$ **do** | |
| 4 | $\quad$ **if** $s$ 已结束 **then** $z \gets \texttt{native\_end}$; **break** | |
| 5 | $\quad$ $w \gets \textsc{Waypoint}(s, \tilde{g}, \delta, r)$ | |
| 6 | $\quad$ $(s', b, d) \gets \textsc{Step}(w)$ | 新状态、接受标志、诊断信息 |
| 7 | $\quad$ $u \gets \textsc{AbnormalMotion}(s, s')$; $s \gets s'$ | |
| 8 | $\quad$ **if** $b$ **then** $k \gets k + 1$ | |
| 9 | $\quad$ **if** $s$ 已结束 **then** $z \gets \texttt{native\_end}$; **break** | |
| 10 | $\quad$ **if** $u$ **then** $z \gets \texttt{unsafe\_motion}$；保留运动证据；**break** | |
| 11 | $\quad$ **if not** $b$ **then** | |
| 12 | $\qquad$ **if not** $a$ **and** $\textsc{EligibleGoalSearch}(d)$ **then** | |
| 13 | $\qquad\quad$ $a \gets \mathrm{true}$ | |
| 14 | $\qquad\quad$ $g' \gets \textsc{SolveGoalRegion}(s, g, \epsilon_p, \epsilon_q)$ | |
| 15 | $\qquad\quad$ **if** 找到有效的替代目标 $g'$ **then** | |
| 16 | $\qquad\qquad$ $\tilde{g} \gets g'$；使用 $s$ 与 $\tilde{g}$ 重置 $H$ | |
| 17 | $\qquad\qquad$ **continue** | |
| 18 | $\qquad\quad$ **end if** | |
| 19 | $\qquad$ **end if** | |
| 20 | $\qquad$ $z \gets \texttt{planning\_rejected}$；保留拒绝证据；**break** | |
| 21 | $\quad$ **end if** | |
| 22 | $\quad$ 使用相对于 $\tilde{g}$ 的位置与朝向误差更新 $H$ | |
| 23 | $\quad$ **if** $\textsc{Reached}(s, g, \epsilon_p, \epsilon_q)$ **then** | |
| 24 | $\qquad$ $z \gets \texttt{pose\_reached}$; **break** | |
| 25 | $\quad$ **else if** $\textsc{Diverging}(H)$ **then** | |
| 26 | $\qquad$ $z \gets \texttt{diverging}$；保留进度证据；**break** | |
| 27 | $\quad$ **else if** $\textsc{Stalled}(H, \epsilon_p, \epsilon_q)$ **then** | |
| 28 | $\qquad$ $z \gets \texttt{stalled}$；保留进度证据；**break** | |
| 29 | $\quad$ **end if** | |
| 30 | **end while** | |
| 31 | **return** $\textsc{Feedback}(s, g, \tilde{g}, k, z)$ 及其诊断证据 | |

##### 路点生成。

每个路点均根据最新测量的位姿计算，因此下一条指令会考虑机器人实际移动到的位置。平移和旋转共享一个位移预算 $\delta$，并使用机械臂声明的旋转半径 $r$ 来计入旋转引起的位移。角度步长上限为

$$
\theta_{\max}=\begin{cases}\min\{0.6,\,2\arcsin(\min\{1,\delta/(4r)\})\},&r>0,\\ 0.6,&r=0,\end{cases}
$$

单位为弧度。朝向在此限制内向 $\tilde{g}$ 插值。对于由此产生的旋转 $\Delta\theta$，剩余的平移允许量为

$$
\delta_{p}=\max\{0,\,\delta-2r\sin(\Delta\theta/2)\}.
$$

位置向 $\tilde{g}$ 推进不超过 $\delta_{p}$。

##### 停止条件。

该工具同时检查请求的位姿是否已到达，以及继续执行是否仍在取得进展。到达要求相对于 $g$ 的位置和朝向误差落在 $\epsilon_{p}$ 和 $\epsilon_{q}$ 之内。位置误差为欧氏距离；朝向误差为单位四元数之间的最短角距离，

$$
d_{q}(q_{1},q_{2})=2\arccos(\min\{1,|q_{1}^{\top}q_{2}|\}).
$$

进度是相对于执行目标 $\tilde{g}$ 度量的。令 $e^{p}_{t}$ 和 $e^{q}_{t}$ 为第 $t$ 个已接受步之后的对应误差。为检测远离目标的运动，`Diverging` 追踪 $v_{t}=e^{p}_{t}+0.1e^{q}_{t}$（其中位置单位为米，朝向单位为弧度），并在连续两次增加且满足 $v_{t}>v_{t-1}+0.01$ 时停止。为检测缺乏进展，`Stalled` 检查连续四次已接受步的测量值，并在两个误差均未充分改善时停止：

$$
e^{p}_{t-3}-\min_{j=t-2}^{t}e^{p}_{j}\leq 0.1\epsilon_{p},\qquad e^{q}_{t-3}-\min_{j=t-2}^{t}e^{q}_{j}\leq 0.1\epsilon_{q}.
$$

测量位姿的大幅变化由 `AbnormalMotion` 单独检查。活动臂的阈值为 \$0.2$ m 或 \$0.8$ rad，非活动臂的阈值为 \$0.05$ m 或 \$0.25$ rad。这些检查同样适用于被拒绝的指令：拒绝并不保证返回的状态未发生变化。当环境结束或步数预算 $B$ 耗尽时，执行也会停止。只有已接受的步数才计入 $B$ 或更新进度历史。

##### 规划拒绝与反馈。

规划拒绝可能允许工具在不放宽智能体原始请求的情况下尝试附近的执行目标。在支持目标区域搜索的后端上，`EligibleGoalSearch` 允许在活动臂发生类型为 `ik_failed`、`joint_jump_rejected` 或 `ik_candidate_rejected` 的拒绝后，在每次 `move` 调用中执行一次搜索。仅当替代目标引用当前状态版本且位于原始位置和朝向容差之内时，才会被接受。它将替换 $\tilde{g}$ 并重置进度历史，而到达判定仍继续对照 $g$ 进行检查。

返回的反馈告知智能体机器人最终停在何处、距离请求位姿还有多远以及执行为何停止。它包括实际位姿与目标位姿、位置与朝向误差、到达状态、已接受步数以及可用的拒绝或恢复诊断信息。到达某个位姿本身并不代表抓取、放置或其他任务目标已经成功。

## 附录 E 通过智能体编写代码实现空间接地

![insert_tubes 中智能体编写的三角测量](images/uni-robot-agent_fig_16.png)

**图 16.** `insert_tubes` 中智能体编写的三角测量。标有 A 的匹配像素定义了观测射线，如所执行代码片段上方示意图所示。记录的坐标和重投影误差将计算与其输出联系起来；最后一帧展示了随后的抓取与插入。

第 5.1 节中的深度消融实验引出了一个实际问题：当观测中不包含深度时，智能体如何获得可用的空间坐标？我们考察了无深度、无技能配置下 Qwen3.8-Flash-Next 的两个成功回合。在这两个回合中，智能体都使用 RGB 观测以及提供的相机内参和外参编写并执行了几何代码，而不是调用内置的三角测量操作。这两个案例展示了构造定位估计的不同方式：跨视图匹配特征，以及对照图像证据检验几何假设。

### E.1 跨视图恢复试管位置

在 `insert_tubes` 中，智能体必须将三支试管放入架子中。在获取图像空间分割框后，它采集了额外的相机视图，并编写了一个 Python 函数以最小二乘意义求取观测射线的交点。随后，它选择对应的试管帽像素并计算其世界坐标。图 16 追踪了其中一个试管帽：计算出的位置在两个视图中分别以 0.46 和 1.94 像素的误差重投影回所选点附近。这为智能体提供了一种方法，用于检验其选择的对应点在几何上是否一致。

试管帽位置只是操作序列的起点。智能体随后估计试管轴线、选择抓取位姿，并利用观测和动作反馈来指导提起和插入。该回合最终将三支试管全部放入架中。在这里，代码执行将图像对应点转化为智能体可以检查并用于动作规划的坐标。

![cover_blocks 中的几何假设检验](images/uni-robot-agent_fig_17.png)

**图 17.** `cover_blocks` 中的几何假设检验。智能体变化候选桌面高度，并根据选定像素计算杯子尺寸。示意图展示了代码片段中 `hit()` 计算的射线–平面交点；右侧帧展示了随后将杯子盖在红色方块上的放置动作。

### E.2 在移动杯子前探索几何关系

在 `cover_blocks` 中，智能体必须从左到右盖住三个彩色方块，然后按指定的颜色顺序揭开它们。定位杯子不仅需要推理其图像中心，还需要推理其空间范围。智能体提取彩色图像区域并编写代码来测试候选桌面高度，计算像素射线与每个候选平面的交点，并比较所得的杯子尺寸（图 17）。高度扫描揭示了假设的场景参数如何改变推断出的几何形状，而不是将单次图像估计视为固定不变。

智能体继续将候选物体形状投影到图像中并细化其场景估计。随后，它利用估计的杯子位置进行接近、抓取和放置杯子，并在任务进行过程中不断检查场景。记录的回合完成了所需的覆盖和揭开序列。这一案例展示了代码更具探索性的用法：智能体在做出物理动作承诺之前先构造并检验几何假设。综合来看，这两个案例说明了基于 RGB 的定位如何支持成功执行，同时也表明其需要对应点选择、几何假设以及深度访问本可以简化的验证过程。

## 附录 F 物理执行期间的规划

第 6.2 节中的重叠度测量展示了模型请求与物理动作何时并发运行，但并未展示智能体在此期间准备了什么或如何使用结果。我们追踪两条记录轨迹中更长的片段，将这种准备与后续的动作和反馈联系起来。每幅图都将关键观测与记录的执行时间线配对，并放大一个模型在物理工具运行期间生成具体计算的区间。标注总结了记录的输出；条形表示模型请求，而非内部推理时间的度量。

![align_blocks 中的抓取调整与支撑滑动](images/uni-robot-agent_fig_18.png)

**图 18.** `align_blocks` 中的抓取调整与支撑滑动。上行总结了四个阶段，每个阶段由一个代表性观测展示；一个阶段可能包含多次工具调用。绿色和蓝色条分别表示物理工具和模型请求；阴影标记重叠部分。标记的区间在下方放大，其中模型在释放期间准备了一项间隙检查。图像时间戳和主轴均相对于首次显示的观测。

### F.1 从重新抓取到支撑滑动

在 `align_blocks` 中，智能体必须在保持方块位于桌面上的同时，用三角尺对齐三个方块。图 18 追踪了从不确定的抓取到接触调整、再到最终对齐成一排的轨迹。当后台释放动作打开夹爪时，模型生成了一个针对更低抓取位姿的 Python 检查程序。利用手指几何形状和桌面高度，它检查所提出的位姿在留出 2 mm 不确定性余量后是否仍有间隙。该程序在释放完成后运行，随后智能体移动到经过检查的位姿、进行抓取，并通过短暂提起测试保持情况。

提起并未稳住三角尺。智能体明确改变了方法：它改为保持三角尺受桌面支撑，并使用滑动接触。它降低手部、闭合夹爪，并发出一系列小幅旋转和平移，然后检查场景并再次调整接触。最终观测显示方块排成一排且机械臂已撤离。这一较长序列既展示了在后台执行期间进行准备的效用，也展示了当后续物理证据与该准备相矛盾时进行修正的必要性。

![数字搬运期间的朝向准备](images/uni-robot-agent_fig_19.png)

**图 19.** 数字搬运期间的朝向准备。上行总结了四个阶段而非单个工具调用；下方的泳道展示了记录的执行过程。放大区间显示了在搬运继续的同时，模型请求正在准备旋转候选。保留了随后的发散（divergence）情况，以展示执行反馈如何影响预先准备的计划。颜色和时间约定与图 18 一致。

### F.2 在搬运期间准备重定向

在 `arrange_largest_number` 中，智能体必须将数字形状的物体放置到垫片上以组成最大的数字。图 19 中的片段追踪了一个数字从定位、抓取到搬运和重定向的过程。当机械臂向抬高目标移动时，模型生成了一个程序，将候选的 $90^{\circ}$ 和 $180^{\circ}$ 世界轴旋转与当前朝向复合，并将其转换为欧拉角。这无需等待搬运结果即可提前准备好后续的朝向指令。

搬运首先耗尽了其步数预算，因此智能体在尝试准备好的旋转之前先继续向同一目标移动。第一个朝向目标顺利到达，但下一次旋转因发散而停止。随后智能体在保持测量朝向的同时抬高手部，并采集新的观测。该序列说明了为什么提前准备与执行监控是互补的：候选动作可以在较早的运动期间准备好，而其实际应用仍取决于机器人返回的状态。

## 附录 G 对 Rollout 次数的敏感性分析

需要多少次 rollout 才能获得稳定的聚合得分？我们使用启用深度的 Qwen3.8-Flash-Next 评估来检验这一问题，在保持模型、框架和输入条件不变的情况下，将较小样本与完整评估进行比较。

样本池包含 54 个任务变体各 50 次 rollout（共 2,700 个回合）：12 项泛化任务的标准版本和随机化版本，加上其余 30 项任务。本附录中的所有结果均来自这一启用深度的配置；第 3.1 节中的主要仿真结果不使用深度。

对于每个样本量 $n=1,\ldots,50$，我们从每个变体中独立地无放回抽取 $n$ 个回合并重新计算得分，先在五个能力维度内取平均，再跨维度等权平均。我们将该过程重复 10,000 次。图 20 展示了所得的中心 95% 区间以及完整样本池的参考值 **34.59**。

当每个变体使用 6 次 rollout 时，采样得分的均值为 **34.59**，而中心 95% 区间为 **30.65–38.51**。若改取按 pass 和布局标识符排序的前 6 次记录的 rollout，则得到 **36.55**，比完整样本池参考值高出 **1.96** 分。因此，较小规模的评估平均而言可以恢复相似的聚合得分，但单个子集仍可能存在数分的波动。增加 rollout 次数可以减小这种波动。阴影区间描述的是从已观测样本池中的子采样情况，并在 $n=50$ 时按构造收敛为零；它并不直接验证主评估中使用的三随机种子、双布局设计。

![较少 rollout 次数下的得分变异性](images/uni-robot-agent_fig_20.png)

**图 20.** 较少 rollout 次数下的得分变异性。阴影表示启用深度的 Qwen 评估的 10,000 次子采样中的中心 95% 区间。虚线标出 50 次 rollout 的参考值；标记和误差棒表示每个任务变体 6 次 rollout 的均值与区间。
