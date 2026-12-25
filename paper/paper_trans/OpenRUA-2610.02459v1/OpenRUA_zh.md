---
title: "OpenRUA：机器人使用智能体即零样本视觉运动策略"
title_en: "OpenRUA: Robot-Use Agents Are Zero-Shot Visuomotor Policies"
authors: "Zhaoyang Chu, Earl T. Barr, Claire Le Goues, Peter O'Hearn, Mark Harman, Federica Sarro, He Ye"
arxiv: https://arxiv.org/abs/2610.02459
version: v1
code: https://github.com/terminalworld/OpenRUA
tags:
  - AI
  - paper-translation
  - robotics
  - embodied-ai
  - robot-use-agent
  - zero-shot
---

# OpenRUA：机器人使用智能体即零样本视觉运动策略

**Zhaoyang Chu¹ · Earl T. Barr¹ · Claire Le Goues² · Peter O'Hearn¹ · Mark Harman¹ · Federica Sarro¹ · He Ye¹\***

¹ 伦敦大学学院（University College London） · ² 卡内基梅隆大学（Carnegie Mellon University）  
\* 通讯作者：`he.ye@ucl.ac.uk`

**相关链接：** [arXiv:2610.02459v1](https://arxiv.org/abs/2610.02459v1) · [代码仓库](https://github.com/terminalworld/OpenRUA) · [LaTeX 源码](https://arxiv.org/src/2610.02459v1) · [PDF](https://arxiv.org/pdf/2610.02459v1)

> *预印本（arXiv:2610.02459v1）*

## 摘要

编程智能体（coding agents）正通过编写并执行机器人控制程序将其能力延伸至物理世界。人们原本可能预期智能体会直接利用工程师数十年来为访问传感器和控制运动而打造的成熟软件栈。然而，现有工作主要致力于设计复杂的定制脚手架（harness）来编排机器人使用智能体，尤其是规定专门的工作流并提供定制接口。这就引出了一个问题：*“这种额外的 harness 工程是否确有必要？”* 我们提出了 OpenRUA，一种零抽象（zero-abstraction）harness，它绕过了定制抽象层，仅向现成的编程智能体提供对机器人原生软件接口 ROS 2 的终端访问权限。OpenRUA 采用极简的*工作区即脚手架（workspace-as-harness）*设计，仅提供 ROS 2 文档和基础工具，而不编排任何智能体工作流，由编程智能体自行组织其工作。在此工作区中，OpenRUA 将感知重构为文件 I/O，将操作重构为编程。在使用基于 Claude Opus 5 的 Claude Code 时，OpenRUA 在 CaP-Bench 上达到了 99.0% 的成功率，在 LIBERO-PRO 上达到了 87.0% 的成功率，表明现成的编程智能体无需定制原语或针对特定任务的训练，即可通过机器人原生接口充当零样本视觉运动策略（zero-shot visuomotor policy）。在这种极简设计下，进一步分析揭示了编程智能体令人瞩目的涌现行为：（1）在感知方面，智能体在 96.80% 的回合（episode）中自发编写程序处理原始感官输入（例如从深度图重建点云）并导出度量测量值（例如为笛卡尔运动目标计算坐标）；（2）在操作方面，智能体在 95.87% 的回合中自发构建运动控制客户端（例如夹爪控制），并在 50.13% 的回合中自发编写闭环控制程序（例如根据传感器反馈调整运动）。我们的代码开源于 [https://github.com/terminalworld/OpenRUA](https://github.com/terminalworld/OpenRUA)。

## 1. 引言

长期以来，机器人控制一直通过编写显式程序来将任务规范转化为物理运动（Fikes & Nilsson, 1971；Li et al., 1994；Siciliano et al., 2009）。这些程序运行在多层软件栈之上，人类工程师借此协调驱动、消息传递、规划与执行机构以实现所需行为（Macenski et al., 2022；García et al., 2020）。然而，这一过程需要耗费大量精力与人类专业知识，且面向新任务或新环境往往还需要额外的工程适配。

一条研究路径是学习端到端的*视觉运动策略（visuomotor policies）*，例如将视觉观测与语言指令直接映射为底层动作的*视觉-语言-动作（Vision-Language-Action，VLA）*模型（Team, 2025；Kim et al., 2024；Intelligence et al., 2026；Bjorck et al., 2025）与*世界动作模型（World Action Models，WAMs）*（Agarwal et al., 2026；Ye et al., 2026；Li et al., 2026）。然而，这类方法依赖大规模演示数据，且在超出训练分布后泛化能力依然受限（Zhou et al., 2025；Fei et al., 2025；Kim et al., 2026）。例如，LIBERO-PRO（Zhou et al., 2025）报告指出，OpenVLA（Kim et al., 2024）与 $\pi_0$（Black et al., 2024）尽管在标准 LIBERO 上的平均成功率超过 90%，但在位置扰动与任务扰动下的成功率却跌至 0.0%。

另一条路径是*重新审视*面向机器人控制的显式编程（Fu et al., 2026），但将人类工程师替换为现代编程智能体，例如 Claude Code（Anthropic, 2025）或 Codex（OpenAI, 2025）。这类方法被称为*代码即策略（Code as Policies，CaP）*（Liang et al., 2023），其中策略本身可以被编程智能体检查、编辑和调试，而无需重新训练（Elmaaroufi et al., 2026；Lu et al., 2026）。由此，编程智能体充当了*机器人使用智能体（Robot-Use Agent，RUA）*（Isola, 2026），以操作计算机的方式来操作机器人（Team, 2025；Fu et al., 2026；Robocurve, 2026；Berman et al., 2026）。

尽管取得了上述进展，现有 RUA 系统仍投入大量精力构建定制化的机器人使用 harness，尤其是设计智能体组合策略并按预设工作流操作机器人的工具接口与原语库。这些系统要么将学习到的视觉运动策略封装为可调用工具（Zhang et al., 2026；Galanti et al., 2026；Ding et al., 2026；Wang et al., 2026），要么凭人类经验手工打造定制的感知与控制原语库（Fu et al., 2026；Lu et al., 2026；Elmaaroufi et al., 2026；Zhang et al., 2026）。然而，鉴于机器人领域已经拥有数十年为人类工程师访问传感器和控制运动而发展起来的成熟软件接口生态（Macenski et al., 2022；García et al., 2020），目前尚不清楚这种额外的 harness 工程对于编程智能体有效操作机器人是否真的必要。这就引出了如下问题：*“现成的编程智能体能否不依赖定制原语或学习到的策略，仅通过机器人原生软件接口就充当零样本视觉运动策略？”*

在这项工作中，我们提出了 OpenRUA——一种面向机器人使用智能体的零抽象 harness，它建立在机器人社区事实标准原生接口 *Robot Operating System 2（ROS 2）*（Macenski et al., 2022）之上。OpenRUA 通过仅向现成编程智能体提供 ROS 2 的终端访问权限来绕过定制抽象层，使其像人类工程师一样操作机器人。

如图 1 所示，OpenRUA 将机器人使用框架化为一个实时的交互式软件项目，并采用极简的*工作区即脚手架（workspace-as-harness）*设计。这一设计基于如下观察：前沿编程智能体已经能够在不熟悉的代码仓库上自主完成任务（OpenAI, 2024；Merrill et al., 2026；Chu et al., 2026）。我们假设，现有 RUA 系统中借助定制接口进行的编排，实际上是在弥补智能体能力的不足，而非机器人控制本身的内在要求；一个能力足够强的编程智能体只需要一个工作区目录。具体而言，工作区仅通过提供 ROS 2 文档和基础工具来充当 harness，在不预设智能体工作流的前提下让编程智能体自行组织其工作。在此工作区中，OpenRUA 将感知重构为文件 I/O，将操作重构为编程：随着智能体获取观测、解读图像、计算度量测量值并编写控制程序，针对特定任务的感知与控制策略随之涌现。因此，编程智能体本身即充当了零样本视觉运动策略：它从原始观测直接生成电机指令，对几何关系进行显式推理，并根据执行反馈迭代改进其动作。

我们在三个广泛使用的基准上对 OpenRUA 进行了全面评估，即 CaP-Bench（Fu et al., 2026）、LIBERO-PRO（Zhou et al., 2025）和 RoboCasa365（Nasiriany et al., 2026），评估均在零样本设定下进行，且不访问仿真器特权状态及基准的成功谓词。在使用由 Claude Opus 5 驱动的 Claude Code 时，OpenRUA 在 CaP-Bench 和 LIBERO-PRO 上分别达到了 99.0% 和 87.0% 的成功率，较 ASPIRE（Lu et al., 2026）和 Harness VLA（Zhang et al., 2026）等领先系统分别高出 18.0 和 4.6 个百分点。在 RoboCasa365 的未见复合任务（unseen composite tasks）上，OpenRUA 达到了 28.1% 的成功率，超过 Harness VLA 达 13.1 个百分点。这些结果表明，无需定制原语或学习到的策略，现成的编程智能体即可通过机器人原生软件接口充当零样本视觉运动策略。

进一步的分析揭示了若干关于智能体涌现能力的发现：（1）在感知方面，智能体在 96.80% 的回合中自发编写程序处理原始感官输入（例如裁剪图像、叠加网格以及从深度图重建点云）并导出度量测量值（例如计算笛卡尔运动目标的坐标）。（2）在操作方面，智能体在 95.87% 的回合中自发构建自己的运动控制客户端（例如轨迹执行与夹爪控制），并在 50.13% 的回合中编写闭环控制程序（例如根据传感器反馈调整运动或决定何时停止）。（3）在 RoboCasa365 上，OpenRUA 在已见与未见复合任务上保持了相近的成功率（分别为 26.3% 和 28.1%），而 RLDX-1 在未见任务上跌至 5.0%，编排 RLDX-1 的 Harness VLA 则跌至 13.8%。这一对比凸显了 OpenRUA 在不依赖学习到的机器人策略时的泛化潜力。（4）通过增加交互轮次或提高推理强度（reasoning effort）来扩展测试时计算（test-time computation），可以在不进行额外机器人训练或编写定制原语的情况下提升任务成功率，不过性能最终会在不同模型各自不同的水平上趋于饱和。

![图 1：OpenRUA——面向机器人使用智能体的极简“工作区即脚手架”设计](images/OpenRUA_fig_1.png)

**图 1.** OpenRUA：面向机器人使用智能体的极简“工作区即脚手架”设计。给定诸如“将木块放入碗中”的任务，OpenRUA 使任何现成的编程智能体都能通过机器人原生 ROS 2 接口操作真实或仿真机器人，绕过定制抽象层。工作区仅提供 ROS 2 文档与基础工具以充当 harness，无需编排任何智能体工作流，即可通过文件 I/O 实现机器人感知、通过编程实现操作。在此工作区中，智能体在完成任务的过程中展现出涌现的感知与控制能力：它编写并执行 `ros2cli` 命令或 `rclpy` 程序，向机器人控制器发送控制请求（此处为抓取并抬起木块）；同时将新的 RGB-D 观测保存为工作区文件，并结合图像、计算得到的测量值与终端反馈自主验证进展、持续修正动作，直至木块被放入碗中。

## 2. 背景与相关工作

我们回顾视觉运动策略、机器人使用智能体和 CLI 编程智能体，并介绍机器人操作系统（ROS）；更详细的综述见附录 A。

**视觉运动策略（Visuomotor Policies）。** 视觉运动策略将原始感官观测直接映射为底层机器人动作（Levine et al., 2016）。此类策略主要通过端到端方式从机器人演示数据中学习，例如 VLA 模型（Brohan et al., 2023；Kim et al., 2024；Team, 2025；Bjorck et al., 2025；Intelligence et al., 2026）和 WAM 模型（Agarwal et al., 2026；Ye et al., 2026；Li et al., 2026）。然而，它们的泛化能力受限于训练分布（Zhou et al., 2025；Fei et al., 2025；Kim et al., 2026）。OpenRUA 则将现成的编程智能体直接视为零样本视觉运动策略，无需任何机器人演示数据或微调。

**机器人使用智能体（Robot-Use Agents）。** RUA（Isola, 2026）指以操作计算机的方式——通过工具调用或可执行程序——来操作机器人的 LLM 智能体，这一范式可追溯至 CaP（Liang et al., 2023；Singh et al., 2022）。一条研究路线将学习到的视觉运动策略封装为可调用工具，由智能体分解任务并选择工具，底层策略负责物理执行（Ichter et al., 2023；Zhang et al., 2026；Galanti et al., 2026）。另一条路线则直接向智能体暴露底层动作，由智能体逐步指定末端执行器位姿，或利用预定义的手工原语编写控制程序（Hu et al., 2026；Zhou et al., 2026；Fu et al., 2026；Elmaaroufi et al., 2026）。相比之下，OpenRUA 仅向编程智能体提供对机器人原生 ROS 2 接口的终端访问权限以及一个工作区，使其能够在执行过程中动态构建针对当前任务的感知与控制工具，而无需提前进行工程封装。

**CLI 编程智能体（CLI Coding Agents）。** 以 Claude Code（Anthropic, 2025）和 Codex（OpenAI, 2025）为代表的 CLI 编程智能体通过自主迭代解决真实世界的软件工程任务（OpenAI, 2024；Merrill et al., 2026）。这些智能体展现出长程闭环自主性：它们能够浏览代码库、编辑并运行代码、发出 CLI 命令、解读终端输出并从错误中恢复。OpenRUA 通过将机器人视为一个实时的软件项目，将这种能力迁移至机器人控制领域，使智能体无需适配即可将这些能力应用于物理任务。

**机器人操作系统（Robot Operating System）。** ROS 2 连接机器人的各个组件，并通过话题（topic）、服务（service）和动作（action）暴露其传感、状态与控制能力（Macenski et al., 2022）。原生的 `ros2cli` 命令行工具和 `rclpy` Python 客户端库允许开发者检查这些接口、获取数据并发送控制请求。此前将 LLM 智能体接入 ROS 的工作引入了一层包含定制工具或预定义原语的额外抽象层，且其评估仅限于自建任务而非标准机器人控制基准（Royce et al., 2026；Mower et al., 2024）。

## 3. OpenRUA：面向机器人使用智能体的“工作区即脚手架”

给定一条自然语言任务，OpenRUA 仅向现成的编程智能体提供对机器人原生 ROS 2 接口的终端访问权限，以及机器人机载计算机上的一个工作区（图 1）。这种零抽象设计直接暴露机器人现有的 ROS 2 接口，不引入任何额外面向智能体的接口层。工作区提供 ROS 2 文档和基础入门工具供智能体探索机器人，并保存智能体在执行过程中产生的观测、程序与记录。在此工作区中，OpenRUA 将感知重构为文件 I/O，将操作重构为编程。我们预期，随着智能体探索该工作区、编写与测试程序并利用执行反馈改进方案（就像它处理一个陌生软件项目那样），针对具体任务的感知与控制策略将会自然涌现。在不编排任何智能体工作流的情况下，OpenRUA 让智能体自行决定何时观测、编写并执行哪些命令或程序，以及如何验证任务完成。

**工作区即脚手架（Workspace as Harness）。** OpenRUA 仅通过一个包含 ROS 2 文档与基础工具的简单工作区为机器人使用提供引导，使编程智能体能将机器人当作普通软件项目来处理。如图 2 所示，开场提示词（opening prompt）指定任务，并要求智能体自行探查机器、完成任务并验证结果。文档描述了机器人的能力及其访问方式，而入门工具则提供了可执行的示例，智能体可以检视、直接使用或按需修改。这些材料仅作为起点而非预设工作流：智能体利用其内置的文件与终端能力自行决定查阅哪些资源以及如何组织工作（详见附录 B.2）。

初始工作区提供 `README.md` 作为入口，引导智能体阅读 `machine.yaml` 以获取机器人配置（包括传感器、控制接口与关节限位），并查阅文档了解如何使用这些功能。一小套入门工具为基本操作（例如保存相机图像与发送关节轨迹）提供了开箱即用的实现。这些工具以源码文件形式提供，智能体既可以检视和修改它们、将其用作参考，也可以直接基于原生 ROS 2 接口编写自己的程序。

在任务执行过程中，工作区本身还充当了持久化的外部记忆，将观测结果与中间数据保留在智能体上下文窗口之外。我们预期智能体会自主将图像、程序、笔记与日志组织到 `snaps/`、`scripts/` 和 `work/` 等文件夹中。通过重新访问这些文件，智能体能够找回先前的发现、复用或修订早先的程序，并随着任务推进在前序工作的基础上继续构建。

**感知即文件 I/O（Perception as File I/O）。** OpenRUA 将机器人感知重新表述为标准的文件 I/O 任务，使智能体能够从机器人原生 ROS 2 传感器话题获取数据并保存为工作区文件。根据机器人可用的传感器与接口，这些文件可包含：（1）视觉数据（例如 RGB 与深度图像）；（2）本体感觉与运动学状态（例如关节状态与坐标变换）；以及（3）力与力矩反馈（例如力/力矩读数与关节力矩）；详见附录 B.3。智能体可以运行提供的入门工具、修改其源码，或自行编写 `rclpy` 程序订阅相关话题并保存接收到的数据。保存后的文件可通过智能体内置的文件工具访问：图像可直接打开进行视觉检查，数值数组与结构化文本则可由程序读取计算。智能体完全自行决定何时获取新观测、检查哪些文件，以及根据任务和执行反馈编写何种处理代码。我们在第 4.3 节中考察该设计下涌现的感知策略。

**操作即 CLI 编程（Manipulation as CLI Coding）。** OpenRUA 将机器人操作重新表述为 CLI 编程任务，使智能体能够在终端中编写并执行 `ros2cli` 命令或 `rclpy` 程序。这些命令和程序通过原生 ROS 2 接口向机器人控制器发送轨迹、速度或夹爪控制请求，由控制器执行以产生物理运动。智能体既可以逐步发出命令并在动作之间检查反馈，也可以编写利用传感器反馈运行闭环控制的程序。智能体能够检视终端输出并获取新观测，以评估执行结果并修订命令或程序。我们在第 4.4 节中考察该设计下涌现的控制策略。

**（a）开场提示词：**

```text
You are working on a robot's onboard computer.

Your task: {task}

Survey the machine yourself to find out what robot this is and what it can do; work until the task is physically done, verify it your own way, then finish.

The workspace contains starter docs and tools you can use.
```

![图 2(b)：工作区目录树](images/OpenRUA_fig_2b.png)
*（b）工作区目录树，其中实线分支表示初始提供的文档与工具，虚线分支表示智能体在执行过程中创建的产物。*

**图 2.** **极简的机器人使用“工作区即脚手架”。** （a）开场提示词指定了任务，并要求智能体自行探索机器、完成任务及验证结果。（b）工作区提供入门文档与工具，并存储智能体在执行期间产生的观测、程序与记录。

## 4. 实验

### 4.1 实验设置

**基准测试（Benchmarks）。** 我们在三个仿真基准上评估 OpenRUA：（1）CaP-Bench（Fu et al., 2026）涵盖七个单臂与双臂操作任务；我们遵循其每任务 100 次试验的协议。（2）LIBERO-PRO（Zhou et al., 2025）评估在四个 LIBERO 套件上对位置与任务扰动的鲁棒性；遵循先前工作（Zhang et al., 2026；Zhang et al., 2026；Galanti et al., 2026），每个任务运行 10 次试验。（3）RoboCasa365（Nasiriany et al., 2026）评估原子与复合厨房任务上的移动操作；遵循先前工作（Zhang et al., 2026），我们使用其 50 个目标任务，每个任务运行 10 次试验。我们按各基准的官方成功谓词报告成功率；任务覆盖范围、采样与计分细节见附录 C。

**智能体与模型（Agents and Models）。** 我们评估了由 Claude Opus 5、Sonnet 5 和 Fable 5.1（均为高推理强度 high）驱动的 Claude Code，以及由 GPT-6 Astra（中/高推理强度 medium/high）驱动的 Codex。每个回合都从一个全新的工作区开始，不提供机器人演示、任务特定预演或先前评估回合的记忆。智能体无法访问仿真器特权状态或基准的成功谓词（评估协议详见附录 C.2）。

**表 1.** **OpenRUA 在零样本设定下于 CaP-Bench 和 LIBERO-PRO 上分别达到 99.0% 和 87.0% 的成功率。** *训练（Train.）*、*经验（Exp.）* 和 *预言机（Oracle）* 分别表示是否在机器人演示数据上训练、是否在评估前积累了经验，以及在执行期间能否访问基准的成功谓词。括号中标明推理强度；CC 表示 Claude Code。基线来源与评估协议详见附录 C.4 和附录 C。

**（a）CaP-Bench**

| 类别 | 方法 | 智能体 | 模型（推理强度） | 训练 | 经验 | 预言机 | Lift | Stack | Wipe | Nut | Restack | 2A-Lift | Handover | 平均 |
| --- | --- | --- | --- | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| — | Human Expert | — | — | — | — | — | 93.0 | 73.0 | 100.0 | 80.0 | 47.0 | 94.0 | 91.0 | 82.6 |
| 智能体 | CaP-X | CaP-Agent0 | GPT-5.2 (none) / Opus 4.5 (off) / Gemini 3 Pro (high) | ✗ | ✓ | ✗ | 97.0 | 98.0 | 100.0 | 0.0 | 89.0 | 74.0 | 20.0 | 68.3 |
| 智能体 | RHO | Codex | GPT-5.5 (xhigh) | ✗ | ✓ | ✗ | 98.0 | 98.0 | 100.0 | 1.0 | 54.0 | 53.0 | 86.0 | 70.0 |
| 智能体 | ASPIRE | CC | Opus 4.6 (high) | ✗ | ✓ | ✗ | 97.0 | 99.0 | 99.0 | 9.0 | 100.0 | 71.0 | 92.0 | 81.0 |
| 智能体 | **OpenRUA** | CC | Opus 5 | ✗ | ✗ | ✗ | **100.0** | **100.0** | **100.0** | **100.0** | **100.0** | **99.0** | **94.0** | **99.0** |

**（b）LIBERO-PRO**

| 类别 | 方法 | 智能体 | 模型（推理强度） | 训练 | 经验 | 预言机 | Object (P) | Object (T) | Spatial (P) | Spatial (T) | Goal (P) | Goal (T) | LIBERO-10 (P) | LIBERO-10 (T) | 平均（6 单元） | 平均（8 单元） |
| --- | --- | --- | --- | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 学习策略 | OpenVLA | — | — | ✓ | ✗ | ✗ | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | — | — | 0.0 | — |
| 学习策略 | $\pi_0$ | — | — | ✓ | ✗ | ✗ | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | — | — | 0.0 | — |
| 学习策略 | $\pi_{0.5}$ | — | — | ✓ | ✗ | ✗ | 17.0 | 1.0 | 20.0 | 1.0 | 38.0 | 0.0 | — | — | 12.8 | — |
| 智能体 + 策略 | Pigey | Pigey-Agent | Opus 4.7 (off) | ✓ | ✗ | ✗ | 54.0 | 54.0 | 66.0 | 80.0 | 44.0 | 22.0 | — | — | 53.3 | — |
| 智能体 + 策略 | Harness VLA | Codex | GPT-5.5 (xhigh) | ✓ | ✓ | ✓ | 91.0 | 94.0 | 69.0 | 81.0 | 66.0 | 75.0 | 49.0 | 52.0 | 79.3 | 72.1 |
| 智能体 + 策略 | Harness VLA | CC | Opus 4.7 (max) | ✓ | ✓ | ✓ | 90.0 | 88.0 | 80.0 | 94.0 | 87.0 | 87.0 | 62.0 | 71.0 | 87.7 | 82.4 |
| 智能体 | CaP-X | CaP-Agent0 | GPT-5.2 (none) / Opus 4.5 (off) / Gemini 3 Pro (high) | ✗ | ✗ | ✗ | 22.0 | 18.0 | 12.0 | 14.0 | 26.0 | 17.0 | — | — | 18.2 | — |
| 智能体 | RHO | Codex | GPT-5.5 (xhigh) | ✗ | ✓ | ✗ | 12.2 | 37.2 | 53.0 | 61.6 | 50.6 | 55.6 | — | — | 45.0 | — |
| 智能体 | ASPIRE | CC | Opus 4.6 (high) | ✗ | ✓ | ✗ | 98.0 | 95.0 | 51.0 | 60.0 | 81.0 | 45.0 | — | — | 71.7 | — |
| 智能体 | RATS | RATS-Agent | Gemini 3.1 Pro (high) | ✗ | ✓ | ✓ | 61.0 | 63.0 | 29.0 | 31.0 | 43.0 | 36.0 | — | — | 43.8 | — |
| 智能体 | **OpenRUA** | CC | Opus 5 | ✗ | ✗ | ✗ | **98.0** | **97.0** | **98.0** | **100.0** | **79.0** | **79.0** | **80.0** | **65.0** | **91.8** | **87.0** |

### 4.2 主要结果

表 1 将 OpenRUA 在 CaP-Bench 和 LIBERO-PRO 上与四类系统进行了比较：人类编写的程序、学习到的视觉运动策略、编排学习策略的智能体，以及通过预定义原语充当策略的智能体。我们在报告 OpenRUA 成功率的同时，并列引用了先前系统在其论文中报告的数值。对于每个系统，我们还标注了其策略是否在演示数据上训练、它在评估任务上是零样本执行还是依赖预先积累的经验，以及它在执行期间能否查询基准的成功谓词。更多评估设置详见附录 C.4。

**机器人使用智能体即零样本视觉运动策略。** 在使用由 Claude Opus 5（high）驱动的 Claude Code 时，OpenRUA 在 CaP-Bench 和 LIBERO-PRO 上分别达到了 99.0% 和 87.0% 的成功率。在没有机器人策略训练、没有先验任务经验且执行期间无法访问基准成功谓词的情况下，它超过了 ASPIRE 的 81.0% 和 Harness VLA 的 82.4%。这些结果表明，在我们的零抽象设计下，无需学习到的机器人策略或针对特定任务的原语库，现成的编程智能体即可充当零样本视觉运动策略。在 Nut 任务上，OpenRUA 达到了 100% 的成功率，而 CaP-X、RHO 和 ASPIRE 尽管拥有合成的技能或预先优化的结果，成功率仅为 0–9%。在预定义原语之上积累技能并不能提供其接口中缺失的传感能力，而原生 ROS 2 访问则允许智能体直接将力反馈融入其插装程序中。详细的比较与分析见附录 D.1 和附录 D.2。我们在第 4.5 节进一步在 RoboCasa365 上评估了 OpenRUA 的泛化能力。

### 4.3 智能体如何感知

我们在 CaP-Bench 和 LIBERO-PRO 的 1,500 个回合中分析了智能体的程序与执行轨迹，以考察它在任务执行期间如何形成感知策略。表 2 报告了智能体使用自写代码处理传感器图像或运行自写度量程序的频率；图 3 与图 4 展示了来自 CaP-Bench Nut 任务的具体示例，而图 5 说明了智能体在 RoboCasa365 中如何从深度图重建场景几何并生成供自身检视的视图。更多分析见附录 E。

**智能体构建自己的图像处理工具以获得更好的视觉理解。** 前沿模型内置的视觉能力使智能体能够识别与任务相关的物体、评估空间关系并检查动作结果。但有趣的是，我们的分析表明，智能体会自发开发自己的图像处理工具来更好地理解场景，主动编写程序将原始感官输入转化为契合当前任务的视图。我们在 CaP-Bench 和 LIBERO-PRO 的 72.67% 回合中观察到了这种涌现行为（表 2），表明程序化图像处理是智能体感知中的常见组成部分。例如，在图 4 中，智能体（a）在俯视图像中识别出螺母和销柱，然后（c）编写程序裁剪螺母区域、放大并叠加像素网格，从而使手柄的朝向与宽度更易于检查。除处理 RGB 图像外，智能体还从深度图重建洗碗机碗架的点云，并从选定视角渲染以检查物体几何结构（图 5）。这些视图使它能够察觉仅靠原始相机图像难以判断的几何细节。附录 E.2 提供了更多示例与分析。

**智能体构建自己的度量测量工具以指导物理动作。** 除了视觉理解，操作还需要数值测量，例如目标位置、物体尺寸和接触力。关键在于，智能体会在任务执行期间构建自己的测量程序，将深度数组与相机内参及坐标变换结合起来，推导出特定于任务的测量值。我们在 CaP-Bench 和 LIBERO-PRO 的 96.80% 回合中观察到了这种涌现行为（表 2），说明自写度量程序是其操作方法的常规环节。例如，在图 4(b) 中，智能体编写了一段 Python 程序，如图 3 所示，按高度对深度数组进行分割，并计算螺母和销柱在世界坐标系下的位置。所得坐标被用作运动目标，而夹爪指间距等测量值则帮助智能体检查执行结果。附录 E.3 提供了更多细节与示例。

**智能体自主按需拉取观测。** 与被动接收持续塞满上下文窗口的感官流不同，智能体根据任务和执行反馈主动决定获取哪些观测以及何时获取。例如，在图 4 中，智能体选择性地捕获（a）俯视图像以定位螺母与销柱，以及（d）手眼图像以验证抓取，而不是在整个执行期间读取每一帧相机画面。借此，智能体能够控制进入上下文的感官信息，利用选定的观测来验证进展并指导后续动作。更多细节见附录 B.3。

**表 2.** **智能体编写自己的程序以处理传感器图像并计算度量测量值。** 基于 Opus 5 的 Claude Code 使用自写代码处理传感器图像或运行自写度量程序的回合占比。统计包含全部成功与失败回合。更多分析见附录 E。

| 基准 | 回合数 | 图像处理（%） | 度量程序（%） |
| --- | ---: | ---: | ---: |
| CaP-Bench | 700 | 47.43% | 97.43% |
| LIBERO-PRO | 800 | 94.75% | 96.25% |
| 总计 | 1,500 | 72.67% | 96.80% |

![图 3：智能体编写的从深度图定位螺母与销柱的程序](images/OpenRUA_fig_3.png)

**图 3.** 智能体编写的从深度图定位螺母与销柱的程序。更多代码细节见附录 I。

| ![（a）俯视相机图像。](images/OpenRUA_fig_4a.png) | ![（b）按高度分割的深度数组。](images/OpenRUA_fig_4b.png) | ![（c）带像素网格的放大裁剪图。](images/OpenRUA_fig_4c.png) | ![（d）抓取后的腕部相机图像。](images/OpenRUA_fig_4d.png) |
| :---: | :---: | :---: | :---: |
| *（a）俯视相机图像。* | *（b）按高度分割的深度数组。* | *（c）带像素网格的放大裁剪图。* | *（d）抓取后的腕部相机图像。* |

**图 4.** **CaP-Bench Nut 任务中智能体自建感知的示例。** 智能体将视觉理解与数值处理相结合：（a）读取俯视相机图像以识别螺母和两个销柱；（b）按高度分割深度数组，并利用相机标定计算它们在世界坐标系下的位置；（c）放大裁剪螺母区域并叠加像素网格以检视手柄朝向与宽度；（d）结合腕部相机图像与测量得到的指间距检查抓取状态。

| ![（a）腕部相机图像。](images/OpenRUA_fig_5a.png) | ![（b）按高度着色的深度点。](images/OpenRUA_fig_5b.png) | ![（c）从选定视角渲染的点云。](images/OpenRUA_fig_5c.png) | ![（d）点云截面图。](images/OpenRUA_fig_5d.png) |
| :---: | :---: | :---: | :---: |
| *（a）腕部相机图像。* | *（b）按高度着色的深度点。* | *（c）从选定视角渲染的点云。* | *（d）点云截面图。* |

**图 5.** **智能体编写自己的代码从深度图重建场景几何，并生成契合自身视觉理解的视图。** 在 RoboCasa365 洗碗机任务中，（a）智能体读取腕部相机图像以识别碗架及滑轨；（b）将深度点投影至台面平面并按高度着色；（c）从选定视角渲染重建点云以检视碗架结构；（d）沿某一坐标轴切分点云并绘制截面图，以定位碗架移动的滑轨。

### 4.4 智能体如何操作

我们在同样的 1,500 个 CaP-Bench 与 LIBERO-PRO 回合中分析了智能体的程序和执行轨迹，以考察其如何构建控制工具并响应执行反馈。表 3 报告了智能体编写运动控制客户端和执行自写反馈控制程序的频率；图 6 和图 7 展示了工具构建及失败后恢复的示例。更多分析与示例见附录 E。

**智能体使用原生 ROS 2 接口构建自己的运动控制工具。** 初始工作区为基本机器人运动提供了开箱即用的脚本（第 3 节）。有趣的是，智能体在任务执行期间会开发自己的控制客户端，编写访问轨迹、夹爪、速度及逆运动学接口的 `rclpy` 程序。我们在 CaP-Bench 与 LIBERO-PRO 的 95.87% 回合中发现了智能体编写的运动客户端（表 3），表明构建控制工具是其工作的常规环节。例如，在图 6 中，智能体（a）检查机器人的原生接口，（b）编写了一个可在后续动作程序中导入的可复用客户端库。该库使其在完成任务时能够以可复用代码组合各种机器人操作。附录 I 给出了相应的客户端与动作程序。

**智能体编写自己的反馈控制程序以调整物理动作。** 除发出单次运动指令外，智能体还会构建反复读取传感器数据并据此调整运动或决定何时停止的程序。关键在于，反馈条件编码在智能体自己的控制逻辑中，并由正在运行的程序直接评估。我们在 CaP-Bench 与 LIBERO-PRO 的 50.13% 回合中观察到执行了包含此类反馈逻辑的程序（表 3）。例如，在图 6(c) 中，智能体编写了一个以速度脉冲拉抽屉的程序，在每次脉冲后检查指间距和位移，若指间距小于 8 mm 或抽屉停止移动则立即中止。在另一个回合中，智能体编写的下降程序在测量到的力变化超过阈值时停止（图 13(a)）。这些示例展示了在执行过程中编写的程序里涌现出的任务特定反馈逻辑。附录 E.6 给出了控制轨迹、反馈条件及更多示例。

**当执行反馈暴露失败时，智能体会修正其动作。** 除程序内部的反馈外，智能体还会在动作之间检查终端输出与新观测，以决定继续还是修正方案。重要的是，它的检查不止于“命令是否执行完成”，更关注“预期的物理变化是否真正发生”。例如，在图 7 中，智能体（b）在首次抓取时未抓稳并碰倒了番茄酱瓶；它通过指间距与相机观测检测到失败，随后（c）从深度图重建倒地瓶子的几何形状，根据其朝向规划新的抓取，最后（d）抓起瓶子并直立放入篮中。这种恢复策略是在执行期间根据变化后的场景实时推导出来的，而非预先提供的任务特定恢复例程。更多案例及失败回合分析见附录 E.7 和附录 G。

**表 3.** **智能体编写自己的运动控制客户端与反馈控制程序。** 基于 Opus 5 的 Claude Code 编写运动控制客户端，或执行利用传感器反馈调整运动/决定停止时机的自写程序的回合占比。统计包含全部成功与失败回合。更多分析见附录 E。

| 基准 | 回合数 | 运动控制客户端（%） | 反馈控制程序（%） |
| --- | ---: | ---: | ---: |
| CaP-Bench | 700 | 97.00% | 60.14% |
| LIBERO-PRO | 800 | 94.88% | 41.38% |
| 总计 | 1,500 | 95.87% | 50.13% |

| ![（a）检查接口。](images/OpenRUA_fig_6a.png) | ![（b）编写客户端库。](images/OpenRUA_fig_6b.png) | ![（c）带反馈的拉取动作。](images/OpenRUA_fig_6c.png) | ![（d）检查结果。](images/OpenRUA_fig_6d.png) |
| :---: | :---: | :---: | :---: |
| *（a）检查接口。* | *（b）编写客户端库。* | *（c）带反馈的拉取动作。* | *（d）检查结果。* |

**图 6.** **智能体在 LIBERO-PRO 抽屉任务中构建运动控制客户端与反馈逻辑。** （a）检查机器人的接口并获取观测；（b）为逆运动学、轨迹与夹爪动作以及速度指令编写可复用的客户端库；（c）编写检查指间距与位移的拉取程序，在失抓或卡滞时停止；（d）执行程序并读取所得测量值以评估进展。部分代码行已省略以突出关键操作。程序全文见附录 I，执行细节见附录 E.6。

| ![（a）检查场景运动。](images/OpenRUA_fig_7a.png) | ![（b）首次抓取失败。](images/OpenRUA_fig_7b.png) | ![（c）重新测量倒地的瓶子。](images/OpenRUA_fig_7c.png) | ![（d）将瓶子放入篮中。](images/OpenRUA_fig_7d.png) |
| :---: | :---: | :---: | :---: |
| *（a）检查场景运动。* | *（b）首次抓取失败。* | *（c）重新测量倒地的瓶子。* | *（d）将瓶子放入篮中。* |

**图 7.** **智能体在 LIBERO-PRO 任务中首次尝试失败后修正抓取。** （a）比较相机帧并检测到场景尚未稳定；（b）首次抓取未命中并碰倒了番茄酱瓶，指间距读数与相机视图揭示了失败；（c）利用腕部相机观测与重建点云估计倒地瓶子的朝向并规划新抓取；（d）将瓶子直立放入篮中并检查结果。各图展示了经智能体自写代码处理后的 RGB-D 观测。

### 4.5 分布偏移下的泛化能力

表 4 报告了 RoboCasa365 的 50 个目标任务上的成功率，该基准将其划分为 18 个原子任务（Atomic-Seen）、16 个模板出现在其预训练集中的复合任务（Comp.-Seen），以及 16 个模板未出现在预训练集中的复合任务（Comp.-Unseen）；协议细节见附录 C。

**OpenRUA 在未见任务上保持性能稳定，展示了不依赖学习到的机器人策略的泛化能力。** OpenRUA 在已见（Seen）与未见（Unseen）复合任务上取得了相近的成功率，分别为 26.3% 和 28.1%。相比之下，RLDX-1 从 21.3% 跌至 5.0%，而使用编程智能体编排 RLDX-1 的 Harness VLA 则从 61.0% 跌至 13.8%。这些结果表明，依赖学习到的机器人策略可能会限制其在训练分布之外的泛化能力，而 OpenRUA 通过在执行期间合成并改进控制程序来处理这两组任务，而不依赖从机器人演示数据中学到的运动技能。详细的比较与分析见附录 D.3。

**表 4.** **OpenRUA 在 RoboCasa365 的未见复合任务上具有良好的泛化性。** 表格报告了原子任务，以及模板包含在预训练数据中（Comp.-Seen）或从中保留排除（Comp.-Unseen）的复合任务的成功率（%）。详细评估协议见附录 C。

| 类别 | 方法 | 智能体 | 模型（推理强度） | 训练 | 经验 | 预言机 | Atomic-Seen | Comp.-Seen | Comp.-Unseen | 总计 |
| --- | --- | --- | --- | :---: | :---: | :---: | ---: | ---: | ---: | ---: |
| 学习策略 | GR00T N1.5 | — | — | ✓ | ✗ | ✗ | 41.9 | 0.0 | 0.2 | 15.1 |
| 学习策略 | GR00T N1.5 | — | — | ✓ | ✓ | ✗ | 68.5 | 40.6 | 42.1 | 51.1 |
| 学习策略 | RLDX-1 | — | — | ✓ | ✗ | ✗ | 60.0 | 21.3 | 5.0 | 30.0 |
| 智能体 + 策略 | Harness VLA | Codex | GPT-5.5 (xhigh) | ✓ | ✓ | ✓ | 92.0 | 61.0 | 13.8 | 57.1 |
| 智能体 + 策略 | Harness VLA | CC | Opus 4.7 (max) | ✓ | ✓ | ✓ | 79.4 | 47.5 | 15.0 | 48.6 |
| 智能体 | **OpenRUA** | CC | Opus 5 | ✗ | ✗ | ✗ | 61.1 | 26.3 | **28.1** | 39.4 |

### 4.6 随编程智能体与模型的缩放特性

图 8 展示了在 LIBERO-PRO 的 LIBERO-10 套件上，成功率如何随测试时计算（例如智能体轮次、输出 token 数、推理强度）的增加而变化，并比较了不同编程智能体与模型的表现；详细的交互与成本分布见附录 F。

**测试时计算能够提升通过零抽象接口实现的机器人控制表现。** 将智能体轮次预算从 100 提高到 200，可使基于 Opus 5 的 Claude Code 成功率从 50% 提升至 70%（图 8(a)）。提高推理强度同样能带来提升：由 GPT-6 Astra 驱动的 Codex 在高推理强度下达到 69.0%，而中等推理强度下为 62.5%。两个智能体使用完全相同的工作区与原生接口，因此这些增益无需提前设计额外工具或原语。然而，随着曲线趋于平缓，增益逐渐递减，且不同模型之间的差异依然显著：Sonnet 5 尽管在约 400 轮之前仍能持续取得新的成功，最终仅达到 24.0%，而 Opus 5 和 Fable 5.1 分别达到 72.5% 和 75.0%。由此可见，在我们的原生零抽象接口下，更多的交互与更高的推理强度能够提升性能，而最终可达的性能上限仍取决于底层模型。交互模式、成本与逐任务结果的详细对比见附录 F。

| ![（a）智能体轮次预算](images/OpenRUA_fig_8a.png) | ![（b）输出 token 预算（对数坐标）](images/OpenRUA_fig_8b.png) |
| :---: | :---: |
| *（a）智能体轮次预算* | *（b）输出 token 预算（对数坐标）* |

**图 8.** **成功率随测试时计算提升，但在不同模型上趋于不同的平台期。** 图示 LIBERO-PRO 的 LIBERO-10 套件上成功率与智能体轮次预算及输出 token 预算的关系，每种配置在两个扰动单元上共评估 200 次试验。若基准谓词在预算耗尽前首次成立，则该试验计为在该预算内成功；一轮（turn）指一次模型响应，token 统计包含模型生成的思维链（thinking）。每条曲线右端对应表 11 报告的成功率；曲线背后的运行设置以及 Claude Code 回合的 token 位置估算方式见附录 F。

### 4.7 失败案例研究

我们分析了由 Claude Code 与 Opus 5 驱动的 OpenRUA 在全部三个基准上的失败回合，并将每个回合归入其决定性错误所处的阶段。该研究共涵盖 413 个失败回合（表 5）。分类依据执行记录、工作区文件与基准谓词；详细流程与分类局限性见附录 G。

**任务标准与未记录的机器行为占了大量失败。** A、B、C 三类共占 413 个失败回合中的 238 个（58%）。智能体可能已经完成了自己对指令的理解，却未满足基准谓词所要求的隐含数值阈值或空间区域。例如，在 14 个抽屉回合中，它拉出 62–136 mm 后停止，而谓词要求超过 140 mm。其他回合涉及相互冲突的任务标准，或在应对未写入文档的机器行为时耗尽预算，例如移动底座被接触力推偏，或冷冻室门在智能体去取另一个托盘时自行关上。这些案例暴露了当前基准中任务指令、机器行为与完成标准之间的脱节。

**表 5.** **任务标准与未记录的机器行为占已分析失败回合的一半以上。** 基于 Claude Code 与 Opus 5 在 CaP-Bench、LIBERO-PRO 与 RoboCasa365 上的失败回合数，通过执行记录与工作区分析为每个回合指派单一类别。分类流程、局限性与子原因见附录 G 和表 12。

| 失败原因 | LIBERO-PRO | CaP-Bench | RoboCasa365 | 总计 |
| --- | ---: | ---: | ---: | ---: |
| A 指令中未说明的成功标准 | 42 | 1 | 36 | 79 |
| B 谓词与指令相矛盾 | 17 | 0 | 2 | 19 |
| C 在处理未记录的机器行为时耗尽预算 | 15 | 0 | 125 | 140 |
| D 物体或作用力超出机器物理极限 | 12 | 0 | 63 | 75 |
| E 智能体自身的感知、控制或等待错误 | 18 | 6 | 76 | 100 |
| **已分析的失败回合总数** | **104** | **7** | **302** | **413** |

**物理约束仍是智能体编写程序面临的挑战。** D 类占 75 个失败回合（18%），涉及夹爪几何尺寸、接触力和可达空间。例子包括物体宽度接近或超过夹爪最大张开度、薄物体在搬运过程中被挤压滑脱，以及掉落到机械臂不可达区域的物体。相同任务在其他初始条件下能够成功，因此这些案例反映的是操作裕度受限，而非任务本身绝对不可完成。

**智能体同样会犯控制、感知与执行管理错误。** E 类占 100 个失败回合（24%）：包括 46 个控制错误、27 个感知错误和 27 个等待错误。控制错误包括在已经测得手柄宽度的情况下仍发送错误的夹爪宽度指令、逆运动学分支突变导致手部撞到桌下，以及机械臂尚未到位就提前松开物体。感知错误包括未搜索当前视野之外的目标；等待错误包括把预算耗费在轮询后台任务上。因此，具备编写测量与反馈程序的能力，并不意味着智能体总能正确使用它们或验证每一个必要条件。详细的子原因与案例序列见附录 G。

## 5. 局限性

尽管 ROS 2 是仿真和物理机器人中共同采用的事实标准（Macenski et al., 2022），但仅凭统一的软件接口并不能证明我们的结果可直接泛化至真实世界部署。我们的评估仅限于仿真环境；要评估 OpenRUA 的实际可行性，仍需在物理机器人上开展实验，尤其是在以下三个方面。

**时序（Timing）。** 我们遵循通用的仿真评估协议（Fu et al., 2026；Galanti et al., 2026；Kim et al., 2024），即仿真时间在动作执行期间推进，而在智能体思考推理期间暂停（附录 C.2）。因此，我们的评估未捕捉到在物理环境持续演化时推理延迟带来的影响。智能体编写的反馈控制器可以在程序运行内部响应传感器读数，但无法消除智能体层级决策之间的延迟。实时响应能力——尤其是针对动态任务——仍有待评估。

**传感（Sensing）。** 尽管智能体接收的是原始仿真传感器数据而非特权物体状态，这些观测仍不能完全反映真实世界传感的复杂变化。传感器噪声、深度值缺失与标定误差均可能影响视觉解读和程序化测量。因此，智能体在仿真中展现出的感知能力并不能保证其对真实传感器数据的鲁棒性。需要物理机器人实验来检验智能体编写的感知程序能否检测并应对此类误差。

**安全性（Safety）。** 任务成功并不等同于安全执行：我们的失败分析中包含会导致碰撞桌面的运动。尽管智能体有时会自行编写力阈值与停止条件，这些保护措施并不保证始终存在或完全正确。物理部署必须依赖独立强制执行的安全控制机制（例如运动限位、碰撞检测与急停开关），而不能仅依赖智能体编写的防护逻辑。如何在保留智能体灵活性的同时验证这些安全控制机制，仍是未来的工作。

## 6. 结论

我们提出了 OpenRUA，一种零抽象 harness，它仅向现成的编程智能体提供对机器人原生 ROS 2 接口的终端访问权限。其极简的*工作区即脚手架（workspace-as-harness）*设计将机器文档与基础工具放入工作区，不预设智能体工作流，由智能体自行组织工作；同时将感知重构为文件 I/O，将操作重构为编程。实验表明，无需学习到的机器人策略或针对特定任务的原语库，编程智能体即可充当零样本视觉运动策略。关键在于，图像处理工具、度量测量程序、运动控制客户端与反馈控制器均会在智能体执行期间编写代码的过程中自然涌现。这些发现表明，机器人使用智能体不必依赖不断膨胀的人工抽象层；机器人现有的软件栈已足以支持智能体按需构建所需工具。我们的工作凸显了编程智能体的持续进步所蕴含的潜力——解锁越来越通用的能力，从软件任务延伸至与物理世界的交互。

---

## 参考文献

- Niket Agarwal, Arslan Ali, Jon Allen, Martin Antolini, Adeline Aubame, Alisson Azzolini, Junjie Bai, Maciej Bala, Yogesh Balaji, Josh Bapst, et al. (2026). Cosmos 3: Omnimodal world models for physical ai. *arXiv preprint arXiv:2606.02800*.
- Anthropic (2025). Claude 3.7 Sonnet and Claude Code.
- Shmuel Berman, Michael Ilie, Jia Deng, Daniel Freeman (2026). Claude Plays Robotics. [https://www.anthropic.com/research/claude-plays-robotics](https://www.anthropic.com/research/claude-plays-robotics)
- Johan Bjorck, Fernando Castañeda, Nikita Cherniadev, Xingye Da, Runyu Ding, Linxi Fan, Yu Fang, Dieter Fox, Fengyuan Hu, Spencer Huang, et al. (2025). Gr00t n1: An open foundation model for generalist humanoid robots. *arXiv preprint arXiv:2503.14734*.
- Kevin Black, Noah Brown, Danny Driess, Adnan Esmail, Michael Equi, Chelsea Finn, Niccolo Fusai, Lachy Groom, Karol Hausman, Brian Ichter, et al. (2024). $\pi_0$: A Vision-Language-Action Flow Model for General Robot Control. *arXiv preprint arXiv:2410.24164*.
- Anthony Brohan, Noah Brown, Justice Carbajal, Yevgen Chebotar, Xi Chen, Krzysztof Choromanski, Tianli Ding, Danny Driess, Avinava Dubey, Chelsea Finn, et al. (2023). Rt-2: Vision-language-action models transfer web knowledge to robotic control. *arXiv preprint arXiv:2307.15818*.
- Siyi Chen, Hugo Hadfield, Alex Zook, Mikaela Angelina Uy, Chan Hee Song, Erwin Coumans, Xuning Yang, Faisal Ladhak, Qing Qu, Stan Birchfield, et al. (2026). VoLo: A Physical Orchestrator for Open-Vocabulary Long-Horizon Manipulation. *arXiv preprint arXiv:2606.07723*.
- Yanzhe Chen, Zechen Bai, Zhijun Cao, Wenzheng Zeng, Kevin Qinghong Lin, Yiqi Lin, Guoqiang Liang, Kevin Yuchen Ma, Qiming Huang, Mike Zheng Shou (2026). Show-Harness: Just a VLM Agent Can Play Robots. *arXiv preprint arXiv:2609.10522*.
- Zhaoyang Chu, Jiarui Hu, Xingyu Jiang, Pengyu Zou, Han Li, Chao Peng, Peter O'Hearn, Earl T. Barr, Mark Harman, Federica Sarro, He Ye (2026). TerminalWorld: Benchmarking Agents on Real-World Terminal Tasks. *arXiv preprint arXiv:2605.22535*. [https://arxiv.org/abs/2605.22535](https://arxiv.org/abs/2605.22535)
- Xin Ding, Liang Mi, Mingzhe Huang, Zixuan Wang, Chao Zhang, Zixu Hao, Fu Chen, Xiangyu Li, Yikai Zheng, Yaoyu Guo, Weijun Wang, Kun Li, Hao Wu, Yunxin Liu, Ting Cao (2026). Zetta \(\zeta\): An Efficient Closed-Loop Embodied Harness for Self-Evolving Physical Intelligence. *arXiv preprint arXiv:2608.16590*. [https://doi.org/10.48550/arXiv.2608.16590](https://doi.org/10.48550/arXiv.2608.16590)
- Karim Elmaaroufi, Justin Svegliato, Sarunas Kalade, Graham Schelle, Sanjit A. Seshia, Matei Zaharia (2026). RHO: Your Coding Agent is Secretly a Roboticist. *arXiv preprint arXiv:2606.16458*. [https://doi.org/10.48550/arXiv.2606.16458](https://doi.org/10.48550/arXiv.2606.16458)
- Zhirui Fang, Qingchi Yu, Ziyang Chen, Longfei Li, Haoran Ma, Keru Zhou, Xinrun Xu, Samith Va, Yuxuan Hu, Peixuan Song, et al. (2026). EMERGE-Policy: A Robot Mind Emerges Beyond a Single Policy. *arXiv preprint arXiv:2608.29896*.
- Senyu Fei, Siyin Wang, Junhao Shi, Zihao Dai, Jikun Cai, Pengfang Qian, Li Ji, Xinzhe He, Shiduo Zhang, Zhaoye Fei, et al. (2025). Libero-plus: In-depth robustness analysis of vision-language-action models. *arXiv preprint arXiv:2510.13626*.
- Richard E Fikes, Nils J Nilsson (1971). STRIPS: A new approach to the application of theorem proving to problem solving. *Artificial intelligence*.
- Max Fu, Justin Yu, Karim El-Refai, Ethan Kou, Haoru Xue, Huang Huang, Wenli Xiao, Guanzhi Wang, Feifei Li, Guanya Shi, Jiajun Wu, Shankar S. Sastry, Yuke Zhu, Ken Goldberg, Linxi "Jim" Fan (2026). CaP-X: A Framework for Benchmarking and Improving Coding Agents for Robot Manipulation. *arXiv preprint arXiv:2603.22435*. [https://doi.org/10.48550/arXiv.2603.22435](https://doi.org/10.48550/arXiv.2603.22435)
- Liane Galanti, Dhruv Shah, Tri Dao (2026). Addressing the Orchestration Gap in Generalist Robots via Physical Agency. *arXiv preprint arXiv:2607.21725*. [https://doi.org/10.48550/arXiv.2607.21725](https://doi.org/10.48550/arXiv.2607.21725)
- Sergio García, Daniel Struber, Davide Brugali, Thorsten Berger, Patrizio Pelliccione (2020). Robotics software engineering: a perspective from the service robotics domain. *ESEC/FSE '20: 28th ACM Joint European Software Engineering Conference and Symposium on the Foundations of Software Engineering, Virtual Event, USA, November 8-13, 2020*. [https://doi.org/10.1145/3368089.3409743](https://doi.org/10.1145/3368089.3409743)
- Hengyuan Hu, Priya Sundaresan, Jensen Gao, Dorsa Sadigh (2026). VIA: Visual Interface Agent for Robot Control. *arXiv preprint arXiv:2607.11119*. [https://doi.org/10.48550/arXiv.2607.11119](https://doi.org/10.48550/arXiv.2607.11119)
- Jinbang Huang, Yuanzhao Hu, Zhiyuan Li, Ran Qi, Yixin Xiao, Zhanguang Zhang, Mark Coates, Tongtong Cao, Yingxue Zhang (2026). RoboHarness: Memory-Driven Orchestration of Heterogeneous Robot Policies for Long-Horizon Planning. *arXiv preprint arXiv:2607.18060*. [https://doi.org/10.48550/arXiv.2607.18060](https://doi.org/10.48550/arXiv.2607.18060)
- brian ichter, Anthony Brohan, Yevgen Chebotar, Chelsea Finn, Karol Hausman, Alexander Herzog, Daniel Ho, Julian Ibarz, Alex Irpan, Eric Jang, Ryan Julian, Dmitry Kalashnikov, Sergey Levine, Yao Lu, Carolina Parada, Kanishka Rao, Pierre Sermanet, Alexander T Toshev, Vincent Vanhoucke, Fei Xia, Ted Xiao, Peng Xu, Mengyuan Yan, Noah Brown, Michael Ahn, Omar Cortes, Nicolas Sievers, Clayton Tan, Sichun Xu, Diego Reyes, Jarek Rettinghouse, Jornell Quiambao, Peter Pastor, Linda Luu, Kuang-Huei Lee, Yuheng Kuang, Sally Jesmonth, Nikhil J. Joshi, Kyle Jeffrey, Rosario Jauregui Ruano, Jasmine Hsu, Keerthana Gopalakrishnan, Byron David, Andy Zeng, Chuyuan Kelly Fu (2023). Do As I Can, Not As I Say: Grounding Language in Robotic Affordances. *Proceedings of The 6th Conference on Robot Learning*. [https://proceedings.mlr.press/v205/ichter23a.html](https://proceedings.mlr.press/v205/ichter23a.html)
- Physical Intelligence, Bo Ai, Ali Amin, Raichelle Aniceto, Ashwin Balakrishna, Greg Balke, Kevin Black, George Bokinsky, Shihao Cao, Thomas Charbonnier, Vedant Choudhary, Foster Collins, Ken Conley, Grace Connors, James Darpinian, Karan Dhabalia, Maitrayee Dhaka, Jared DiCarlo, Danny Driess, Michael Equi, Adnan Esmail, Yunhao Fang, Chelsea Finn, Catherine Glossop, Thomas Godden, Ivan Goryachev, Lachlan Groom, Haroun Habeeb, Hunter Hancock, Karol Hausman, Gashon Hussein, Victor Hwang, Brian Ichter, Connor Jacobsen, Szymon Jakubczak, Rowan Jen, Tim Jones, Gregg Kammerer, Ben Katz, Liyiming Ke, Mairbek Khadikov, Chandra Kuchi, Marinda Lamb, Devin LeBlanc, Brendon LeCount, Sergey Levine, Xinyu Li, Adrian Li-Bell, Vladislav Lialin, Zhonglin Liang, Wallace Lim, Yao Lu, Enyu Luo, Vishnu Mano, Nandan Marwaha, Aikys Mongush, Liam Murphy, Suraj Nair, Tyler Patterson, Karl Pertsch, Allen Z. Ren, Gavin Schelske, Charvi Sharma, Baifeng Shi, Lucy Xiaoyang Shi, Laura Smith, Jost Tobias Springenberg, Kyle Stachowicz, Will Stoeckle, Jiaming Tang, Jimmy Tanner, Shalom Tekeste, Marcel Torne, Kyle Vedder, Quan Vuong, Anna Walling, Haohuan Wang, Jason Wang, XuDong Wang, Chris Whalen, Samuel Whitmore, Blake Williams, Charles Xu, Sukwon Yoo, Lili Yu, Wuming Zhang, Zhuoyang Zhang, Ury Zhilinsky (2026). $\pi_0.7$: a Steerable Generalist Robotic Foundation Model with Emergent Capabilities. [https://arxiv.org/abs/2604.15483](https://arxiv.org/abs/2604.15483)
- Phillip Isola (2026). Robot-Use Agents.
- Mengzhao Jia, Yang Lin, Xixin Zhang, Zhihan Zhang, Xiaobai Liu, Meng Jiang (2026). Agent as Policy for Robotic Manipulation. [https://arxiv.org/abs/2609.12541](https://arxiv.org/abs/2609.12541)
- Moo Jin Kim, Karl Pertsch, Siddharth Karamcheti, Ted Xiao, Ashwin Balakrishna, Suraj Nair, Rafael Rafailov, Ethan Paul Foster, Pannag R. Sanketi, Quan Vuong, Thomas Kollar, Benjamin Burchfiel, Russ Tedrake, Dorsa Sadigh, Sergey Levine, Percy Liang, Chelsea Finn (2024). OpenVLA: An Open-Source Vision-Language-Action Model. *Conference on Robot Learning, 6-9 November 2024, Munich, Germany*. [https://proceedings.mlr.press/v270/kim25c.html](https://proceedings.mlr.press/v270/kim25c.html)
- Chanyoung Kim, Minwoo Kim, Minseok Kang, Hyunwoo Kim, Dahuin Jung (2026). LIBERO-Para: A Diagnostic Benchmark and Metrics for Paraphrase Robustness in VLA Models. *arXiv preprint arXiv:2603.28301*.
- Vaishak Kumar (2026). Act-Observe-Rewrite: Multimodal Coding Agents as In-Context Policy Learners for Robot Manipulation. *arXiv preprint arXiv:2603.04466*. [https://doi.org/10.48550/arXiv.2603.04466](https://doi.org/10.48550/arXiv.2603.04466)
- Sergey Levine, Chelsea Finn, Trevor Darrell, Pieter Abbeel (2016). End-to-end training of deep visuomotor policies. *Journal of Machine Learning Research*.
- Zexiang Li, Shankar Sastry, R Murray (1994). A mathematical introduction to robotic manipulation. *CRC press Boca Raton, FL*.
- Lin Li, Qihang Zhang, Yiming Luo, Shuai Yang, Ruilin Wang, Fei Han, Mingrui Yu, Zelin Gao, Nan Xue, Xing Zhu, et al. (2026). Causal world modeling for robot control. *arXiv preprint arXiv:2601.21998*.
- Jacky Liang, Wenlong Huang, Fei Xia, Peng Xu, Karol Hausman, Brian Ichter, Pete Florence, Andy Zeng (2023). Code as Policies: Language Model Programs for Embodied Control. *IEEE International Conference on Robotics and Automation, ICRA 2023, London, UK, May 29 - June 2, 2023*. [https://doi.org/10.1109/ICRA48891.2023.10160591](https://doi.org/10.1109/ICRA48891.2023.10160591)
- Haowen Liu, Xirui Li, Shaoxiong Yao, Peng Shi, Tianyi Zhou, Jia-Bin Huang, Furong Huang, Jiayuan Mao (2026). Guava: An Effective and Universal Harness for Embodied Manipulation. *arXiv preprint arXiv:2606.18363*. [https://doi.org/10.48550/arXiv.2606.18363](https://doi.org/10.48550/arXiv.2606.18363)
- Runyu Lu, Yubo Wu, Ethan Kou, Letian Fu, Wenli Xiao, Ajay Mandlekar, Yinzhen Xu, Guanya Shi, Ken Goldberg, Ang Chen, Mosharaf Chowdhury, Yuke Zhu, Linxi "Jim" Fan, Guanzhi Wang (2026). ASPIRE: Agentic /Skills Discovery for Robotics. *arXiv preprint arXiv:2607.00272*. [https://doi.org/10.48550/arXiv.2607.00272](https://doi.org/10.48550/arXiv.2607.00272)
- Steven Macenski, Tully Foote, Brian P. Gerkey, Chris Lalancette, William Woodall (2022). Robot Operating System 2: Design, architecture, and uses in the wild. *Sci. Robotics*. [https://doi.org/10.1126/scirobotics.abm6074](https://doi.org/10.1126/scirobotics.abm6074)
- Mike A. Merrill, Alexander G. Shaw, Nicholas Carlini, Boxuan Li, Harsh Raj, Ivan Bercovich, Lin Shi, Jeong Yeon Shin, Thomas Walshe, E. Kelly Buchanan, Junhong Shen, Guanghao Ye, Haowei Lin, Jason Poulos, Maoyu Wang, Marianna Nezhurina, Jenia Jitsev, Di Lu, Orfeas Menis Mastromichalakis, Zhiwei Xu, Zizhao Chen, Yue Liu, Robert Zhang, Leon Liangyu Chen, Anurag Kashyap, Jan-Lucas Uslu, Jeffrey Li, Jianbo Wu, Minghao Yan, Song Bian, Vedang Sharma, Ke Sun, Steven Dillmann, Akshay Anand, Andrew Lanpouthakoun, Bardia Koopah, Changran Hu, Etash Guha, Gabriel H. S. Dreiman, Jiacheng Zhu, Karl Krauth, Li Zhong, Niklas Muennighoff, Robert Amanfu, Shangyin Tan, Shreyas Pimpalgaonkar, Tushar Aggarwal, Xiangning Lin, Xin Lan, Xuandong Zhao, Yiqing Liang, Yuanli Wang, Zilong Wang, Changzhi Zhou, David Heineman, Hange Liu, Harsh Trivedi, John Yang, Junhong Lin, Manish Shetty, Michael Yang, Nabil Omi, Negin Raoof, Shanda Li, Terry Yue Zhuo, Wuwei Lin, Yiwei Dai, Yuxin Wang, Wenhao Chai, Shang Zhou, Dariush Wahdany, Ziyu She, Jiaming Hu, Zhikang Dong, Yuxuan Zhu, Sasha Cui, Ahson Saiyed, Arinbjörn Kolbeinsson, Jesse Hu, Christopher Michael Rytting, Ryan Marten, Yixin Wang, Alex Dimakis, Andy Konwinski, Ludwig Schmidt (2026). Terminal-Bench: Benchmarking Agents on Hard, Realistic Tasks in Command Line Interfaces. [https://arxiv.org/abs/2601.11868](https://arxiv.org/abs/2601.11868)
- Christopher E. Mower, Yuhui Wan, Hongzhan Yu, Antoine Grosnit, Jonas Gonzalez-Billandon, Matthieu Zimmer, Jinlong Wang, Xinyu Zhang, Yao Zhao, Anbang Zhai, Puze Liu, Davide Tateo, Cesar Cadena, Marco Hutter, Jan Peters, Guangjian Tian, Yuzheng Zhuang, Kun Shao, Xingyue Quan, Jianye Hao, Jun Wang, Haitham Bou-Ammar (2024). ROS-LLM: A ROS framework for embodied AI with task feedback and structured reasoning. *arXiv preprint arXiv:2406.19741*. [https://doi.org/10.48550/arXiv.2406.19741](https://doi.org/10.48550/arXiv.2406.19741)
- Soroush Nasiriany, Sep Nasiriany, Abhiram Maddukuri, Yuke Zhu (2026). Robocasa365: A large-scale simulation framework for training and benchmarking generalist robots. *International Conference on Learning Representations*.
- OpenAI (2024). Introducing SWE-bench Verified. [https://openai.com/index/introducing-swe-bench-verified/](https://openai.com/index/introducing-swe-bench-verified/)
- OpenAI (2025). Introducing Codex.
- Robocurve (2026). GPT-6 Astra on Robotic Manipulation.
- Rob Royce, Marcel Kaufmann, Jonathan Becktor, Sangwoo Moon, Kalind C. Carpenter, Kai Pak, Amanda Towler, Rohan Thakker, Shehryar Khattak (2024). Enabling Novel Mission Operations and Interactions with ROSA: The Robot Operating System Agent. *arXiv preprint arXiv:2410.06472*. [https://doi.org/10.48550/arXiv.2410.06472](https://doi.org/10.48550/arXiv.2410.06472)
- M Yunus Seker, Shobhit Aggarwal, Ruwan Wickramarachchi, Jonathan Francis, Oliver Kroemer (2026). GTA-2: A Multi-VLM Framework for Synthesizing Robot Manipulation Skills via Grounded Task Axes. *arXiv preprint arXiv:2609.09808*.
- Bruno Siciliano, Lorenzo Sciavicco, Luigi Villani, Giuseppe Oriolo (2009). Robotics: Modelling, Planning and Control. *Springer*. [https://doi.org/10.1007/978-1-84628-642-1](https://doi.org/10.1007/978-1-84628-642-1)
- Ishika Singh, Valts Blukis, Arsalan Mousavian, Ankit Goyal, Danfei Xu, Jonathan Tremblay, Dieter Fox, Jesse Thomason, Animesh Garg (2022). Progprompt: Generating situated robot task plans using large language models. *arXiv preprint arXiv:2209.11302*.
- Harsh Singh, Rocktim Jyoti Das, Mingfei Han, Preslav Nakov, Ivan Laptev (2025). MALMM: Multi-Agent Large Language Models for Zero-Shot Robotic Manipulation. *IEEE/RSJ International Conference on Intelligent Robots and Systems, IROS 2025, Hangzhou, China, October 19-25, 2025*. [https://doi.org/10.1109/IROS60139.2025.11247340](https://doi.org/10.1109/IROS60139.2025.11247340)
- Jiayi Su, Yixin Zheng, Mi Yan, Li Yi, Zhizheng Zhang, He Wang (2026). GPT-6 Astra as an Embodied Policy.
- Yiyou Sun, Xinyang Han, Weichen Zhang, Yuanbo Pang, Tianyu Wang, Yuhan Cao, Yixiao Huang, et al. (2026). Agents' Last Exam. *arXiv preprint arXiv:2606.05405*. [https://arxiv.org/abs/2606.05405](https://arxiv.org/abs/2606.05405)
- Gemini Robotics Team (2025). Gemini Robotics 1.5: Pushing the Frontier of Generalist Robots with Advanced Embodied Reasoning, Thinking, and Motion Transfer. *arXiv preprint arXiv:2510.03342*. [https://doi.org/10.48550/arXiv.2510.03342](https://doi.org/10.48550/arXiv.2510.03342)
- Terminal-Bench-Science Team (2026). Terminal-Bench-Science: Evaluating AI Agents on Research Workflows across Scientific Domains.
- Brian Y. Tsui, Alan Y. Fang, Tiffany J. Hwu (2026). Demonstration-Free Robotic Control via LLM Agents. *arXiv preprint arXiv:2601.20334*. [https://doi.org/10.48550/arXiv.2601.20334](https://doi.org/10.48550/arXiv.2601.20334)
- Yuru Wang, Lejun Cheng, Yuxin Zuo, Sihang Zeng, Bingxiang He, Che Jiang, Junlin Yang, Yuchong Wang, Kaikai Zhao, Weifeng Huang, et al. (2026). NatureBench: Can Coding Agents Match the Published SOTA of Nature-Family Papers?. *arXiv preprint arXiv:2606.24530*.
- Peidong Wang, Zhiming Ma, Ying Chang, Xufang Luo, Yiqun Zhang, Zihan Wang, Xiaocui Yang, Shi Feng, Yuqing Yang, Dongsheng Li (2026). Self-Evolving Embodied Agents via Skill-Harness Evolution. *arXiv preprint arXiv:2608.11350*. [https://doi.org/10.48550/arXiv.2608.11350](https://doi.org/10.48550/arXiv.2608.11350)
- Shuangyu Xie, Kaiyuan Chen, Ken Goldberg (2026). Revisiting the "Push-T" Robot Manipulation Task with Agentic Robotics. *arXiv preprint arXiv:2608.18227*. [https://doi.org/10.48550/arXiv.2608.18227](https://doi.org/10.48550/arXiv.2608.18227)
- Yuhao Yang, Tianyu Fan, Chao Huang (2026). CLI-Anything: Towards Agent-Native Computer Use. *arXiv preprint arXiv:2606.03854*. [https://arxiv.org/abs/2606.03854](https://arxiv.org/abs/2606.03854)
- Seonghyeon Ye, Yunhao Ge, Kaiyuan Zheng, Shenyuan Gao, Sihyun Yu, George Kurian, Suneel Indupuru, You Liang Tan, Chuning Zhu, Jiannan Xiang, et al. (2026). World action models are zero-shot policies. *arXiv preprint arXiv:2602.15922*.
- Junyi Zhang, Jiaxin Ge, Hanjun Yoo, Letian Fu, Zihan Yang, Yaowei Liu, Raj Saravanan, Shaofeng Yin, Justin Yu, Dantong Niu, Zirui Wang, Roei Herzig, Ken Goldberg, Yutong Bai, David M. Chan, Ion Stoica, Angjoo Kanazawa, Jiahui Lei, Haiwen Feng, Trevor Darrell (2026). Playful Agentic Robot Learning. *arXiv preprint arXiv:2606.19419*. [https://doi.org/10.48550/arXiv.2606.19419](https://doi.org/10.48550/arXiv.2606.19419)
- Yixian Zhang, Huanming Zhang, Feng Gao, Xiao Li, Zhihao Liu, Chunyang Zhu, Jiaxing Qiu, Yuchen Yan, Jiyuan Liu, Wenhao Tang, Zhengru Fang, Yi Nie, Changxu Wei, Yu Wang, Wenbo Ding, Chao Yu (2026). Harness VLA: Steering Frozen VLAs into Reliable Manipulation Primitives via Memory-Guided Agents. *arXiv preprint arXiv:2607.08448*. [https://doi.org/10.48550/arXiv.2607.08448](https://doi.org/10.48550/arXiv.2607.08448)
- Yunhao Zhao, Zhenyang Ni, Haoyang Chen, Ruohan Zhang, Qi Zhu (2026). Skills in Weights, Memory in Code: Hybrid Learning for Memory-Dependent Robot Manipulation. *arXiv preprint arXiv:2608.09410*. [https://doi.org/10.48550/arXiv.2608.09410](https://doi.org/10.48550/arXiv.2608.09410)
- Xueyang Zhou, Yangming Xu, Guiyao Tie, Yongchao Chen, Guowen Zhang, Duanfeng Chu, Pan Zhou, Lichao Sun (2025). LIBERO-PRO: Towards Robust and Fair Evaluation of Vision-Language-Action Models Beyond Memorization. *arXiv preprint arXiv:2510.03827*. [https://doi.org/10.48550/arXiv.2510.03827](https://doi.org/10.48550/arXiv.2510.03827)
- Jian Zhou, Xunyi Zhao, Gengze Zhou, Zerui Li, Sihao Lin, Jiajun Liu, Qi Wu (2026). Embodied Agents Take Control: Minimal-Interface Zero-Shot Agents Rival Industrial-Scale Policies in Vision-and-Language Navigation. *arXiv preprint arXiv:2607.26148*. [https://doi.org/10.48550/arXiv.2607.26148](https://doi.org/10.48550/arXiv.2607.26148)

---

# 附录

## 附录 A. 扩展相关工作

**视觉运动策略（Visuomotor Policies）。** 视觉运动策略将相机图像与本体感觉状态等原始感官观测直接映射为底层机器人动作（Levine et al., 2016）。如今此类策略主要采用端到端学习范式：VLA 模型在预训练视觉-语言骨干网络上接入动作头并在机器人演示数据上微调（Brohan et al., 2023；Kim et al., 2024；Team, 2025；Bjorck et al., 2025；Intelligence et al., 2026），而 WAM 变体则通过联合预测未来观测与动作来扩展这一路线（Agarwal et al., 2026；Ye et al., 2026；Li et al., 2026）。然而，它们依赖大规模演示数据，且泛化能力仍受限于训练分布：在物体、光照与位姿发生扰动时性能急剧下降（Zhou et al., 2025；Fei et al., 2025；Kim et al., 2026）。OpenRUA 转而将现成的编程智能体视为零样本视觉运动策略，无需任何机器人演示数据或微调。

**机器人使用智能体（Robot-Use Agents）。** RUA（Isola, 2026）指以操作计算机的方式来操作机器人的 LLM 智能体，这一范式可追溯至 CaP——即由 LLM 编写可执行程序作为机器人策略（Liang et al., 2023；Singh et al., 2022）。通过组合预定义的感知与控制原语，CaP 在无需任何机器人演示数据的情况下，将 LLM 关于几何、物理与编程的世界知识引入机器人控制（Kumar et al., 2026）。在前沿编程智能体的推动下，当今的 RUA 系统已将 CaP 从一次性代码生成扩展为智能体闭环：智能体通过工具调用或生成程序执行动作、观察结果并修正下一步动作（Team, 2025；Fu et al., 2026；Robocurve, 2026；Berman et al., 2026）。

根据智能体采取动作所经由的接口，这些系统大致可分为两类。第一类将学习到的视觉运动策略封装为可调用工具，形成分层架构：高层 LLM 智能体负责任务分解与工具选择，底层策略负责物理执行（Ichter et al., 2023；Zhang et al., 2026；Galanti et al., 2026；Fang et al., 2026；Chen et al., 2026）。然而，将底层执行委托给学习到的策略，会限制智能体在分布外场景中诊断与纠正失败的能力（Chen et al., 2026；Zhao et al., 2026；Ding et al., 2026；Huang et al., 2026）。第二类直接向智能体暴露底层动作，使智能体自身充当机器人策略（Jia et al., 2026；Berman et al., 2026；Robocurve, 2026；Su et al., 2026），方式或是逐步发出末端执行器位姿指令（Hu et al., 2026；Chen et al., 2026；Liu et al., 2026；Zhou et al., 2026），或是利用预定义原语编写控制代码（Fu et al., 2026；Lu et al., 2026；Elmaaroufi et al., 2026）。不过，这些系统要么读取真实硬件上无法获得的仿真器特权状态（例如真实物体位姿）（Singh et al., 2025；Tsui et al., 2026；Xie et al., 2026），要么依赖手工定制的感知与控制原语库（例如位姿估计器与抓取采样器），每换一种新本体都需要重新工程化（Fu et al., 2026；Seker et al., 2026；Zhang et al., 2026）。OpenRUA 则仅向编程智能体提供对机器人原生 ROS 2 接口的终端访问权限和一个工作区，使其在执行期间动态构建感知与控制程序。ROS 2 是仿真和物理机器人中共同采用的事实标准（Macenski et al., 2022）；正如第 5 节所讨论的，我们的评估目前仅限于仿真环境。

**CLI 编程智能体（CLI Coding Agents）。** 以 Claude Code（Anthropic, 2025）和 Codex（OpenAI, 2025）为代表的 CLI 编程智能体已成长为解决真实世界软件工程任务的通用智能体，并在 SWE-bench（OpenAI, 2024）和 Terminal-Bench（Merrill et al., 2026）等基准上得到验证。这些智能体展现出强大的长程闭环自主性：它们能够浏览庞大复杂的代码库、通过编辑与运行代码提出并检验假设、发出 CLI 命令并解读终端输出，并通过数小时的自主迭代从自身错误中恢复。最近，这种能力已从软件工程延伸至操作桌面与网页应用（Yang et al., 2026；Sun et al., 2026）以及驱动科学发现工作流（Wang et al., 2026；Team, 2026）。OpenRUA 将机器人视为实时软件项目，把这种能力迁移至机器人控制领域，使编程智能体无需任何适配即可将其强大能力应用于物理任务。

**机器人操作系统（Robot Operating System）。** ROS 2 提供了一个通过通用通信接口连接机器人各组件并暴露其传感、状态与控制能力的软件框架（Macenski et al., 2022）。话题（topic）承载相机图像与关节状态等数据流，服务（service）响应逆运动学查询等请求，动作（action）则支持轨迹执行等长耗时操作并提供反馈与结果。原生的 `ros2cli` 命令行工具和 `rclpy` Python 客户端库分别允许开发者通过终端命令与程序检查这些接口、获取数据并发送控制请求。机器人控制器随后执行运动请求，而传感器与状态接口提供由此产生的物理变化反馈。此前将 LLM 智能体接入 ROS 的工作引入了包含定制工具或预定义动作库的额外抽象层，且其评估仅限于自建任务而非标准机器人控制基准（Royce et al., 2026；Mower et al., 2024）。

## 附录 B. Harness 与工作区

### B.1 原生 ROS 接口

ROS 2 将机器人软件组织为多个节点，节点之间通过话题、服务和动作交换类型化消息（Macenski et al., 2022）。这些通信机制连接传感器驱动、状态估计、规划与控制组件。具体可用的名称、消息类型、坐标系与单位取决于具体机器人，并在工作区文档中说明。

**通信与执行。** 话题支持传感器与状态流以及笛卡尔速度指令等发布-订阅通信。服务针对请求返回响应，例如目标位姿的逆运动学解。动作接收执行目标，提供反馈与最终结果，并支持取消；关节轨迹执行即是一例。控制器通过相应接口处理运动请求，传感器与状态消息则报告机器人不断演化的物理状态。观测消息类型与文件表示详见附录 B.3，轨迹、夹爪与速度接口见附录 B.4。

**终端与编程访问。** `ros2cli` 工具可以列出可用接口、检查其类型、读取或发布消息、调用服务以及发送动作目标。例如，`ros2 topic list -t` 列出话题及其消息类型，而 `ros2 interface show <type>` 显示接口定义的字段。`rclpy` 库则通过订阅器、发布器以及服务与动作客户端为这些通信机制提供 Python 访问接口。程序可以保持这些连接处于活动状态并通过回调处理传入消息，从而在运行中的反馈回路里结合传感器读数与运动更新。这两种入口都属于现有的 ROS 2 开发工具；OpenRUA 不需要额外的智能体专用 API 来调用它们。

### B.2 工作区

初始工作区包含 `README.md`、`machine.yaml`、文档以及用于基本操作（如保存相机观测和发送运动请求）的普通源码文件。机器描述文件指定了机器人的传感器、控制接口、关节限位与坐标系。README 将智能体引导至这些资源；智能体可借助其现有的终端与文件能力检视或修改入门工具，并编写额外程序。工作区不包含任务解或来自先前评估回合的发现。

开场提示词如图 2(a)所示；不同回合之间仅替换其任务占位符。它要求智能体自行探查机器、完成任务并验证结果，而不规定感知或操作的步骤顺序。在回合期间，智能体可在工作区中保留观测、数值测量、程序、笔记与日志。这些文件在回合内部持续存在（包括恢复挂起会话时），但不会传递至下一回合。评估器按附录 C.2 所述保持独立隔离。

**提供的引导。** 文档包含关于获取与检查观测、计算坐标和使用传感器反馈的建议，以及通用的工作模式。入门工具包括像素反投影和基于里程计的移动底座控制器。这些资源提供初步引导与可执行示例；智能体在开发特定任务解决方案时自行选择使用、修改或替换它们。

完整的初始文档与入门工具源码复现于附录 H。

### B.3 观测获取与文件表示

智能体通过 `machine.yaml` 和工作区文档中描述的接口获取观测。以下获取方式是智能体可按需选择或组合的备选项，而非预设流程。

**可用数据与接口发现。** RGB 与深度话题使用 `sensor_msgs/msg/Image` 消息。相机内参由 `sensor_msgs/msg/CameraInfo` 消息提供。关节状态消息使用 `sensor_msgs/msg/JointState`，将关节名称与位置、速度及可用力矩相关联。部分机器人还通过 `geometry_msgs/msg/WrenchStamped` 暴露腕部力/力矩，通过 `nav_msgs/msg/Odometry` 暴露底座里程计。机器描述文件指明了可用传感器与端口；系统不假设每个机器人都具备所有模态。

智能体可使用 `ros2 topic list` 检查运行图，用 `ros2 topic info` 检查话题，用 `ros2 interface show` 查看消息定义。关节状态或相机内参等小型消息可通过 `ros2 topic echo <topic> --once` 读取，并可选择将输出重定向至工作区文件。

**图像与数值文件。** 入门工具 `tools/perception/cam_snap.py` 订阅图像话题并保存接收到的一帧。它接受相机名称或完整话题路径以及可选的输出文件名。对于彩色图像，它使用 `cv_bridge` 转换 ROS 消息并写入 PNG。对于深度图像，它将数值数组保留在 `.npy` 文件中，并另行生成可视化 PNG。可视化图像会为显示而重新缩放深度值；度量计算必须使用原始数组及其文档规定的单位。智能体可以检视或修改该工具，或编写 `rclpy` 订阅器以适合后续处理的格式保存所选消息字段。对于关节数据，必须将其数值与关节名称保持关联，而不能按假设的消息顺序解读。

**标定、坐标系与时序。** 几何计算需要相机内参以及相机坐标系与目标参考坐标系之间的关系。智能体可从 `CameraInfo` 获取内参，并通过 `tf2` 查询可用的坐标变换；当所需变换不可用时，工作区文档描述了针对具体机器的替代方法。分别保存 RGB 与深度并不自动保证时间对齐：入门抓拍工具仅捕获单个话题，不进行多流同步。当计算需要对齐的观测时，智能体编写的采集程序必须考虑消息时间戳以及图像像素、标定参数和坐标系之间的对应关系。当机器人或被观测场景在两次捕获之间发生运动时，这一点尤为关键。

### B.4 原生控制请求

工作区文档指明了可用的动作、服务和话题名称，以及它们的消息类型和坐标约定。对于关节运动，客户端发送包含关节名称、目标位置和轨迹时序的 `control_msgs/action/FollowJointTrajectory` 目标。笛卡尔目标可先通过可用的逆运动学服务转换为关节位置。夹爪请求使用 `control_msgs/action/GripperCommand`，而速度客户端则在文档规定的参考坐标系下发布 `geometry_msgs/msg/TwistStamped` 等指令。智能体可通过 `ros2cli` 调用动作与服务客户端，或在 `rclpy` 中自行构建它们；相应的机器人控制器会执行所请求的运动。

## 附录 C. 评估协议与对比系统

### C.1 基准与试验采样

主评估共包含 2,000 个回合：CaP-Bench 700 个、LIBERO-PRO 800 个、RoboCasa365 500 个。全部三个基准均在仿真环境中使用各自的任务定义和成功谓词进行评估。

**CaP-Bench。** 我们评估 Lift、Stack、Wipe、Nut、Restack、Two-Arm Lift 和 Handover 七个任务，每任务 100 次试验（Fu et al., 2026）。最后两个任务使用双 Panda 机械臂，其余任务使用单臂。遵循基准的评估网格，试验编号范围为 1 至 100。该基准的重置实现会随机采样物体摆放位置；这些编号并不指定固定的可复现初始布局。因此，我们的试验次数与已发表协议一致，但初始状态并未与先前系统逐回合配对。

**LIBERO-PRO。** 我们在两种扰动下评估 Object、Spatial、Goal 和 LIBERO-10 四个套件：初始位置互换（表 1 中的 P）与任务指令更改（T）（Zhou et al., 2025）。八个“套件–扰动”单元各包含 10 个任务，我们使用各任务发布的初始状态文件中的索引 0–9。由此每个单元得到 100 次试验，总计 800 次试验。Object、Spatial 和 Goal 这六个单元构成了与若干先前编程智能体评估共享的 600 回合子集；两个 LIBERO-10 单元额外增加 200 回合。我们保留基准的扰动场景与任务指令，不依据 OpenRUA 的表现筛选初始状态。每任务 10 次试验的设定遵循近期智能体评估（Zhang et al., 2026；Zhang et al., 2026；Galanti et al., 2026）；部分较早系统则报告每任务 50 次试验，详见附录 C.4。

**RoboCasa365。** 我们使用该基准目标厨房划分中的 `target50` 评估集：18 个 Atomic-Seen 任务、16 个 Composite-Seen 任务和 16 个 Composite-Unseen 任务（Nasiriany et al., 2026）。Seen 与 Unseen 指的是任务模板是否出现在基准的预训练演示数据中，而非 OpenRUA 是否曾经尝试过它们。每个任务使用种子 0–9 评估 10 次试验，三组分别对应 180、160 和 160 个回合。每次重置使用基准的采样器选择允许的厨房布局与风格、物体实例及摆放位置；我们不强制每个厨房只采样一次。Harness VLA 使用相同的任务组，但在独立的参考种子探索之后，对原子任务评估 10 个留出种子，对复合任务评估 5 个留出种子（Zhang et al., 2026）。因此，我们的 10 次试验设定沿用了其原子任务评估次数，并将其统一应用于全部三组，且不进行参考种子探索。复现自 RoboCasa365 论文的 GR00T 结果按其附录 G.2 规定使用每任务 30 次试验。

### C.2 智能体配置与执行协议

主实验使用由 Claude Opus 5 驱动、处于高推理强度（high）的 Claude Code。每个回合针对对应机器人配置使用相同的初始工作区模板和全新的智能体会话；文件与任务特定发现不会跨回合传递。智能体接收任务指令以及图 2(a)所示的开场提示词，以及附录 B.2 所述的机器文档与入门工具。不提供任何机器人演示或基准特定预演回合。缩放分析中使用的其他智能体与模型配置见附录 F。

**仿真与控制。** 当控制指令触发环境步进时仿真时间推进，而在两次指令之间（包括智能体推理或读取观测期间）仿真保持暂停。正在运行的控制程序可以持续发出指令并推进仿真。因此，模型推理延迟本身不会推进物理时间。机器人通过 ROS 2 暴露传感器、状态、轨迹、夹爪和可用速度接口；桥接层利用仿真器的机器人控制器执行这些请求。机械臂轨迹采用关节位置控制，图像观测渲染分辨率为 $640\times480$ 像素。这些执行设置不同于向学习策略输入低分辨率图像并使用其操作空间动作表示的评估方式；基准场景与成功谓词仍保留原始任务的设定。

**预算与终止。** 当智能体主动结束、达到 500 轮智能体交互，或耗尽 240 分钟活跃墙钟时间（以先到者为准）时，回合终止。这些运行中没有额外的仿真步数上限。活跃墙钟时间包含推理与工具执行，但排除因模型服务不可用而挂起回合的时间段。恢复挂起的回合会保留其状态并消耗剩余预算，而不会重新开始新回合。这些预算并不假设与所有基线相同；对比均采用各系统公开发表的设置。

**评估隔离。** 智能体运行在独立的沙箱中，仅能访问机器人的 ROS 2 接口及其自身工作区。仿真器实现、特权任务物体位姿、基准目标谓词以及评估记录均不暴露在该工作区中，也不作为智能体可调用的工具提供。评估器独立检查成功与否，其判定既不会返回给智能体，也不会用于提前终止回合。智能体必须依据观测和执行反馈自行决定何时结束。

### C.3 计分与汇总

评估器在每个仿真步检查基准的原始成功谓词。若谓词在终止前的任意一步得到满足，该回合即计为成功；一旦记录成功，即使最终状态随后改变也予以保留。智能体自身宣布完成不作为成功标签。首次成功的步数及其时间戳会被记录下来，用于第 4.6 节的预算分析。

成功率定义为已评估回合中满足该规则的比例。CaP-Bench 对七个规模相等的任务组取平均。对于 LIBERO-PRO，表 1 同时报告了 Object、Spatial 和 Goal 的 6 单元平均值以及包含 LIBERO-10 的 8 单元平均值。后者对应全部 800 个回合；基线缺失的单元格不进行插补。对于 RoboCasa365，总成功率对全部 50 个任务取平均，按任务数 18、16 和 16 对 Atomic-Seen、Composite-Seen 和 Composite-Unseen 加权。每项主配置在其声明的回合集上评估一次；我们不将微小的数值差异解读为具有统计显著性的证据。

### C.4 对比系统

#### C.4.1 来源与对比范围

表 1 和表 4 中的全部基线结果均复现自所引论文或其配套排行榜；我们没有重新运行这些系统。因此，这些对比涉及的是已发表的系统配置，它们在模型、推理预算、可用工具、先验任务经验以及评估协议上可能有所不同。它们并非仅隔离接口效应的受控消融实验。各模型及其推理强度设置已并列标注在主表格结果旁。

**人类编写的程序。** CaP-Bench 人类参考行采用 CaP-X（Fu et al., 2026）图 17 中的 S4 任务成功率：Lift、Stack、Wipe、Nut、Restack、Two-Arm Lift 和 Handover 分别为 93%、73%、100%、80%、47%、94% 和 91%。其算术平均值为 82.6%。该行代表基准在其底层原语接口下的专家编写程序，而非本文另行开展的新人类评估。

**学习到的视觉运动策略。** OpenVLA、$\pi_0$ 和 $\pi_{0.5}$ 在六个 LIBERO-PRO 单元上的结果复现自 CaP-X 表 2（Fu et al., 2026）的对比结果。我们保留这几行的两个 LIBERO-10 单元为空，而不拼接来自不同评估源的结果。两行 GR00T N1.5 结果采用 RoboCasa365（Nasiriany et al., 2026）表 2 中的“仅预训练”和“预训练加完整目标数据”配置。后者包含目标 Composite-Unseen 任务的演示数据；该划分名称仅表明它们不在预训练集中，而非不在该后训练阶段中。我们未使用该论文表 1 的结果，因为表 1 评估的是不同的厨房划分。RLDX-1 行来自 Harness VLA 表 4（Zhang et al., 2026）报告的直接冻结策略基线。

**编排学习策略的智能体。** Pigey 在 LIBERO-PRO 的六单元结果来自其表 2，使用冻结的 $\pi_{0.5}$ 后端，每任务评估 10 次试验（Galanti et al., 2026）。其报告的零样本协议不使用任务特定记忆或参考种子探索。Harness VLA 的 LIBERO-PRO 与 RoboCasa365 结果分别来自其表 3 与表 4（Zhang et al., 2026）。它在留出种子上评估前通过参考种子探索构建任务特定记忆。在 LIBERO-PRO 上，它对全部八个单元的每个任务评估 10 个留出种子；在 RoboCasa365 上，它对原子任务使用 10 个种子，对每个复合任务组使用 5 个种子。这些数量及参考种子准备流程与附录 C.1 和附录 C.2 所述的全新会话评估有所不同。

**构建策略的智能体。** CaP-X 行指代 CaP-Agent0：其 CaP-Bench 数值为表 5 中的 3M 配置，LIBERO-PRO 数值来自表 2（Fu et al., 2026）。RHO 行采用其表 1 的 CaP-Bench S4 结果和表 6–8 的 LIBERO-PRO 结果（Elmaaroufi et al., 2026）。RHO 在每个 CaP-Bench 任务的前 10 个试验编号上开发其代码仓库并在全部 100 个试验上报告评估；在 LIBERO-PRO 上，它在未扰动的 LIBERO 任务上开发并在扰动套件上评估。ASPIRE 行来自其表 2 和表 3（Lu et al., 2026）。它在评估前开发技能库；在 CaP-Bench 上，它使用种子 101–125 进行开发并在种子 1–100 上评估生成程序。RATS 行是其表 1 中经过 50 轮探索（play iterations）后的完整执行系统，在 60 个 LIBERO-PRO 任务变体上各评估 10 个初始化状态（Zhang et al., 2026）。我们采用其报告的 43.8% 完整系统结果，而非单独的插件配置，并保留 CaP-X 的原始基线行而非 RATS 论文重新运行的结果。

#### C.4.2 训练、经验与预言机访问

表格标注区分了每种报告配置的三个维度。*训练（Training）* 表明机器人策略是否在演示数据上训练。*经验（Experience）* 记录在报告的测试回合之前是否在评估任务或其底层环境中进行了额外准备，例如预演程序、积累技能、任务特定记忆或目标任务适配。*预言机（Oracle）* 表明执行期间能否访问基准的成功谓词；早期开发阶段能否访问奖励是另一回事。这些标注描述的是已报告的配置，彼此并非互斥。对于 OpenRUA，特定任务的程序与笔记仅在当前回合内产生，在该定义下不属于先验经验。

各来源在试验次数、初始状态、停止规则和模型上存在差异。例如，RHO 在六个 LIBERO-PRO 单元上报告每任务 50 个初始状态，而我们的评估使用 10 个。Pigey 使用 LIBERO 谓词及其自身完成协议对仿真试验计分，包括智能体超时未宣布完成则判为失败（Galanti et al., 2026）；我们的计分规则见附录 C.3。因此，我们保留各来源自身的评估设置，而不声称所有基线共享相同的执行预算或终止规则。

## 附录 D. 额外对比分析

### D.1 主要结果的详细分析

本小节中的 LIBERO-PRO 百分比均指 Object、Spatial 和 Goal 六个扰动条件。

**机器人使用智能体即零样本视觉运动策略。** 在没有学习到的机器人策略、任务特定原语库或先验任务经验的情况下，OpenRUA 在 CaP-Bench 上达到了 99.0%，在本文考察的六个 LIBERO-PRO 条件上达到了 91.8%。作为对比，专家编写的程序在 CaP-Bench 上达到 82.6%，且需要为每个任务单独提供解法。经演示数据训练的策略 OpenVLA、$\pi_0$ 和 $\pi_{0.5}$ 在场景扰动后的六个 LIBERO-PRO 条件上均不高于 12.8%。

在构建策略的智能体中，CaP-X 使用其提供的原语在这些 LIBERO-PRO 条件上达到了 18.2%。RHO、ASPIRE 和 RATS 在评估前基于所提供原语积累策略仓库或技能后达到了 43.8–71.7%（Elmaaroufi et al., 2026；Lu et al., 2026；Zhang et al., 2026）。这些系统展示了先验程序开发如何改善机器人使用；OpenRUA 则在当前回合内直接通过原生 ROS 2 接口构建程序。

在编排学习策略的智能体中，Pigey 将 LLM 智能体与冻结的 $\pi_{0.5}$ 结合，达到了 53.3%。Harness VLA 将编程智能体与学习策略结合，在借助参考种子探索获得任务特定记忆且执行期间可访问成功谓词的情况下达到了 87.7%。OpenRUA 在不使用这些资源时对应的成功率为 91.8%。综上所述，这些对比支持了核心发现：编程智能体本身即可充当零样本视觉运动策略。如附录 C.4 所述，这些差异刻画的是各已报告系统的表现，其模型与评估设置也各有不同。

### D.2 原生接口与积累技能的局限

**经验能提升性能，但仍难以解决困难任务。** Nut 任务上的低成功率并非来自缺乏先验技能开发的智能体。CaP-Agent0 使用了从成功 CaP-Bench 轨迹中蒸馏出的九个合成工具函数（Fu et al., 2026, Section 4 and Appendix H.1）。RHO 通过反复执行与反思优化演化多文件策略仓库（Elmaaroufi et al., 2026, Section 3），而 ASPIRE 在技能库中积累经验证的修复并在候选程序上搜索（Lu et al., 2026, Section 2）。尽管进行了此类经验积累，它们报告的 Nut 成功率仍仅为 0%、1% 和 9%，而 OpenRUA 达到了 100%。在 LIBERO-PRO Spatial 套件上，对应的位置/任务扰动结果分别为 CaP-X 的 12%/14%、RHO 的 53.0%/61.6% 以及 ASPIRE 的 51%/60%，而 OpenRUA 为 98%/100%。经验确实改善了许多任务，但已报告的优化与技能积累方法并未弥合这些差距。

**原语接口限制了经验所能编码的内容。** ASPIRE 明确指出了这一局限：程序依然受限于所提供的感知、规划与控制 API；超出该 API 的能力要么需要低效近似，要么需要人工扩展接口（Lu et al., 2026, Section 5）。在接口之上积累策略本身并不能暴露原本缺失的传感器或控制操作。CaP-X 文档记载的 S3/S4 仿真接口提供图像观测、分割、抓取提议、逆运动学以及关节与夹爪移动，但未列出读取力反馈或基于力条件的运动原语（Fu et al., 2026, Appendix G）。此限制针对其所评估的仿真接口；CaP-X 另行描述了真实机器人配置中的力-力矩访问。CaP-X 还报告了需要持续反馈的插装任务存在困难，并将 LIBERO-PRO 的失败归因于感知误差、带角度的抓取提议以及缺乏碰撞感知的运动规划（Fu et al., 2026, Appendices A and J）。因此，对比既关乎程序所能调用的底层能力，也关乎组合这些能力所积累的经验。

**原生传感器接口支持智能体编写反馈程序。** OpenRUA 通过 ROS 2 暴露传感器与控制接口，允许智能体编写在执行期间监测物理反馈的程序。图 12(c) 中的 Nut 示例分七段轨迹执行插装，每段之后读取一次力-力矩；第 4.4 节报告了智能体自写反馈程序与运动客户端的更广泛使用情况。这为在没有预设任务原语或学习机器人策略的情况下于操作期间利用传感提供了一条具体机制。Harness VLA 采取了另一条路径，将解析原语与冻结 VLA 组合用于富接触执行；其在表 1 中最强的 Spatial 结果为 94%（Zhang et al., 2026）。分布偏移下依赖学习策略的后果已在第 4.5 节中考察。

### D.3 泛化能力与演示覆盖范围

本附录扩展了第 4.5 节中的 RoboCasa365 结果，考察演示覆盖范围与复合任务难度。

**目标任务演示能提升所评估的学习策略。** 表 4 中的两行 GR00T N1.5 区分了“仅预训练”与“预训练后在目标任务演示上后训练”两种配置（Nasiriany et al., 2026, Table 2）。在相同的 16 个 Composite-Unseen 任务上，经目标演示后训练后成功率从 0.2% 跃升至 42.1%。这一对比凸显了演示覆盖范围对该学习策略的重要性。术语 *Unseen* 指的是任务模板未出现在基准的预训练集中；这些模板其实已包含在后训练 GR00T 配置所使用的目标数据里。因此，其 42.1% 代表的是经过目标任务演示训练后的性能，而 OpenRUA 的 28.1% 是在完全没有此类训练的情况下获得的。

**Harness VLA 优于 RLDX-1 但仍存在 Seen–Unseen 性能落差。** 在 Harness VLA 报告的冻结策略评估中，RLDX-1 在 Composite-Seen 任务上达到 21.3%，在 Composite-Unseen 任务上达到 5.0%（Zhang et al., 2026, Table 4）。Harness VLA 将同一个策略作为其富接触执行原语，并配合解析原语、编程智能体、任务特定与全局记忆以及基准成功谓词访问。使用 Codex 时，它在 Seen 任务上达到 61.0%，在 Unseen 任务上达到 13.8%；使用 Claude Code 时，相应数值为 47.5% 和 15.0%。两种配置均相对底层策略有所提升（包括在 Unseen 任务上），但仍保留了显著的 Seen–Unseen 性能落差。因此该对比说明，在所评估的配置中，加入智能体层级的规划、记忆与验证并不能消除这一落差：富接触执行仍依赖于冻结的机器人策略。而在 OpenRUA 中，编程智能体转而在回合内利用当前观测以及机器人原生的传感与控制接口构建控制程序。完全相同的工作流在 Seen 和 Unseen 复合任务上分别取得了 26.3% 和 28.1%，无需学习到的机器人策略或任务特定预演。

**尽管 Seen–Unseen 表现稳定，复合任务依然困难。** 在已见与未见模板之间保持稳定表现，并不意味着复合任务本身容易。OpenRUA 的成功率从 Atomic-Seen 任务的 61.1% 降至两个复合任务组的 26.3% 和 28.1%；所有对比系统在复合任务上的表现也均差于原子任务。“原子→复合”的对比反映的是组合并执行多个步骤带来的额外难度，而“已见→未见”的对比反映的是复合类别内部任务模板的覆盖情况。附录 G 考察了剩余的困难，包括不完整的长程执行、物理约束、指令与计分标准不匹配以及智能体错误。因此，泛化结果的准确含义是：在本评估中，机器人预训练数据缺少某任务模板并未导致 OpenRUA 成功率下降，尽管复合操作本身依然充满挑战。

## 附录 E. 智能体感知与控制

本附录通过统计数据、度量定义以及来自全部三个基准的具体示例，扩展了第 4.3 节与第 4.4 节中的感知与控制分析。示例包括智能体直接保存或经自写代码处理后的传感器图像、依据其打印日志绘制的控制回路曲线，以及其终端与程序代码。示例面板中的文本和代码均为原文逐字摘录；为便于展示，中间省略的行以 `...` 标记。

### E.1 感知统计

**回合级别的智能体自建感知普遍性。** 表 2 中的两列分别统计不同的行为，每个回合内至多计一次。对于图像处理列，当智能体读取了归因于其自写代码（裁剪、放大、标注、掩码、深度渲染或组合传感器图像）生成的输出图像时，该回合即被计入。度量程序回合则包含对匹配深度或数组处理并结合相机内参或坐标变换操作的自写代码的调用；仅调用初始提供的 `px2world.py` 不计入在内。在 CaP-Bench 与 LIBERO-PRO 合计 1,500 个回合中，1,090 个回合包含前者，1,452 个回合包含后者；两者同时出现的回合有 1,050 个（70.00%）。这些指标基于源码模式与执行轨迹匹配，可能会遗漏间接实现，且不保证计算得到的每个测量值都完全正确。

**感知活跃度与计算坐标的使用。** 表 6 提供了全部三个基准上的补充统计：每回合读取图像次数与调用度量程序次数的中位数、归因于智能体自写程序从传感器数据计算所得视图的图像读取占比，以及可追溯至计算坐标的笛卡尔运动目标占比。这些指标刻画回合内部的活跃度与使用情况，而表 2 报告的是两种行为在回合层面的普遍程度。

**智能体使用计算坐标指导运动，使用处理后图像辅助视觉理解。** 在包含笛卡尔目标的运动指令中，90–94% 使用的坐标可追溯至早先的智能体自写度量程序或在运动程序内部直接计算得出（表 6）。这些程序利用深度、相机内参或坐标变换；其余目标则主要为观测与停靠位姿。因此，轨迹数据将测量程序与其支撑的物理动作直接联系起来。

有趣的是，16–40% 的图像读取是经智能体自写程序从传感器数据计算生成的视图。在对处理后图像的读取中，68–94% 涉及裁剪或放大，3–11% 涉及像素网格或标记（表 7）。这些操作用于制备供识别、检查与结果核验使用的视图。例如，在图 4 中，智能体（a）识别零件，（b）从深度计算其位置，（c）在带网格裁剪图上检查手柄，（d）结合手眼图像与指间距核验抓取。它还从第二个相机进行了坐标交叉验证。图 3 展示了深度处理程序，附录 I 给出了相应代码。

**图像读取目的与处理类别。** 表 7 依据紧接在前的事件拆分了表 6 中的图像读取：首次运动指令之前（理解场景）、运动指令之后且中间无度量计算（验证结果），或度量计算之后（检查裁剪图或分割结果等中间产物）。表格还按施加在传感器输入上的操作对处理后图像进行分组；一个既裁剪又绘制网格的程序会同时计入两类，因此各列占比之和不一定为 100%。

**智能体编写的感知代码中的技术。** 表 8 列出了在智能体编写的感知代码中检测到的各项技术及其出现的回合占比。图 9 和图 5 展示了智能体自行搭建的另外两条流水线：用于检查开关是否拨动的帧差法，以及从深度重建并从选定视角渲染、附带截面图以定位滑轨的点云。

**表 6.** **大多数笛卡尔运动目标可追溯至程序化计算的坐标。** 统计涵盖 Claude Code 与 Opus 5 在三个基准上的全部主线回合。*图像读取数*与*度量程序数*均为每回合中位数，分别指图像文件 `Read` 调用次数和智能体自写几何测量程序的执行次数。*处理后图像占比*指归因于自写代码对传感器数据处理所得视图（如裁剪、放大、网格与叠加）的图像读取比例。*可追溯目标占比*指坐标在 1.5 mm 内匹配先前度量程序输出或在运动程序内部计算的笛卡尔运动指令占比。

| 基准 | 图像读取数 | 处理后图像占比 | 度量程序数 | 可追溯至计算坐标的目标占比 |
| --- | ---: | ---: | ---: | ---: |
| CaP-Bench | 14 | 16% | 13 | 94% |
| LIBERO-PRO | 21 | 36% | 21 | 93% |
| RoboCasa365 | 31 | 40% | 35 | 90% |

**表 7.** **裁剪与放大视图在智能体读取的处理后图像中占主导地位。** 针对 Claude Code 与 Opus 5 在全部主线回合中的统计，读取目的占全部图像读取的比例根据前置事件推断。处理类别占处理后图像读取的比例且可重叠；同时包含裁剪与网格的图像会同时计入两类。

| 基准 | 目的：理解场景 | 目的：验证结果 | 目的：检查中间产物 | 裁剪 / 放大 | 网格 / 标记 | 深度视图 | 拼图 | 掩码叠加 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CaP-Bench | 32% | 37% | 31% | 80% | 3% | 3% | 1% | 2% |
| LIBERO-PRO | 38% | 35% | 27% | 94% | 11% | 4% | 2% | 2% |
| RoboCasa365 | 18% | 47% | 36% | 68% | 10% | 5% | 6% | 2% |

**表 8.** **智能体编写的感知代码使用了多种几何与图像处理技术。** 每个百分比表示该技术在 Claude Code 与 Opus 5 的主线回合中出现在自写代码里的回合占比。技术可以共现；代码存在并不保证其成功执行。

| 技术 | CaP-Bench | LIBERO-PRO | RoboCasa365 |
| --- | ---: | ---: | ---: |
| 深度阈值 / 高度带 | 97% | 99% | 98% |
| 质心 / 边界框 | 100% | 96% | 94% |
| 点云 / 平面拟合 | 83% | 69% | 88% |
| 连通域 / 轮廓 | 68% | 69% | 56% |
| 颜色阈值 | 48% | 24% | 41% |
| 为自身读取而裁剪 / 放大 | 60% | 99% | 98% |
| 堆叠多帧以供对比 | 59% | 34% | 70% |
| 截面 / 切片图 | 18% | 35% | 50% |
| 帧差法 | 18% | 14% | 24% |
| 多相机交叉验证 | 33% | 16% | 23% |
| 将点云渲染为图像 | 6% | 6% | 15% |

![图 9：用于验证开关状态的帧差法](images/OpenRUA_fig_9.png)

**图 9.** **智能体编写图像处理代码以检查开关是否移动。** 在 RoboCasa365 电水壶任务中，（a）在手眼图像中定位水壶与开关；（b）裁剪开关并叠加像素网格；（c）按压后重复裁剪；（d）差分图像突出显示了拨杆及其阴影的变化，为验证按压是否生效提供了证据。

### E.2 视觉检查与程序化图像处理

借助其现有的图像读取能力，智能体既可以检查原始相机图像，也可以检查其自写程序从传感器数据导出的视图。以下操作说明了它准备视觉检查观测的常见方式；harness 本身并未规定固定的图像处理流水线。

**准备供检查的视图。** 智能体可以调用普通图像处理库来裁剪感兴趣区域、放大图像或叠加网格与标记，然后保存并读取所得图像。在图 4 的 Nut 回合中，其程序从俯视图像中提取第 130–234 行与第 335–444 列，将裁剪图放大 6 倍，并每隔 10 个原始像素绘制一条网格线。网格标签保留原始图像中的坐标，使智能体能将放大图中的细节对应回源像素。该程序将此视图保存为 `nut_zoom.png`，代码见附录 I。这些图像操作凸显了已有的视觉细节并添加了参考标记；而物理尺寸依然需要借助图像坐标与场景之间的几何关系求得。

**检查动作结果。** 视觉检查同样支持核查动作后的状态变化。在图 4 中，智能体在抓取后检查手眼图像，并将指间距与早先测得的手柄宽度进行比较。在图 9 的水壶回合中，它在按压前后裁剪开关区域并生成差分图像以检查变化。在决定继续还是修正动作时，此类视图可与数值读数和终端输出一并考量。

**检查计算得到的表示。** 程序还可以将数值结果转化为图像供智能体检视。例如，图 5 展示了一个智能体从深度图重建洗碗机碗架、从选定视角渲染其点云并绘制截面图以观察滑轨。在这里，数值处理构造了表示，而视觉检查帮助智能体解读该表示。这些操作在各回合中的普遍程度见附录 E.1。

### E.3 来自传感器数据的度量测量

本小节扩展了第 4.3 节中描述的数值处理。智能体可将从原生接口读取的测量值与从保存观测中计算出的量相结合；harness 未规定特定于任务的测量流水线。

**直接读数与导出量。** 关节位置、速度、力矩以及可用的力/力矩读数提供了关于机器人及其与场景交互的数值信息。可用的坐标变换可通过 `tf2` 查询，例如执行 `ros2 run tf2_ros tf2_echo <reference> <source>`。这些变换描述了机器人软件暴露的坐标系；要定位没有对应跟踪坐标系的任务物体，则需要从观测中进一步估计。获取接口与文件表示见附录 B.3。

**从深度像素到物理坐标。** 对于针孔相机图像中的像素 $(u,v)$，令 $z$ 表示其沿相机光轴的深度（单位：米），$K$ 表示该图像的内参矩阵。对应的相机坐标系三维点及其参考坐标系坐标为

$$
\mathbf{p}_{c}=zK^{-1}\begin{bmatrix}u & v & 1\end{bmatrix}^{\top}, \qquad \mathbf{p}_{r}=R_{rc}\mathbf{p}_{c}+\mathbf{t}_{rc}, \tag{1}
$$

其中 $R_{rc}$ 和 $\mathbf{t}_{rc}$ 将坐标从相机光学坐标系变换至选定的参考坐标系（如世界坐标系或机器人基坐标系）。此处 $u$ 索引列，$v$ 索引行；公式假设像素符合针孔标定，且必要时已校正畸变。深度值必须采用文档规定的比例与约定，非有限或非正值不能用作有效的表面测量值。若在彩色图像中选择目标像素，则在应用该计算前必须建立其与深度像素的对应关系。如附录 B.3 所述，标定参数、图像时间戳与坐标变换必须与当前处理的观测相匹配。智能体可将此计算应用于选定像素或分割区域，以估计物体位置与范围。

**Nut 示例。** 在图 4(b) 所示的回合中，智能体加载 `bird_depth.npy`，利用俯视相机 $2.0$ m 的高度以 $2.0-z$ 计算世界高度。程序选取世界高度位于 $0.825$ 至 $1.3$ m 之间的点，提取连通域，并剔除少于 50 个像素的区域。随后它将剩余像素转换至世界坐标系，并报告各连通域的坐标范围与质心。这些阈值及简化的俯视相机计算仅属于该回合及相机配置，而非固定的 harness 流程。该代码（包括采用显式旋转和平移的第二相机计算）复现于附录 I。

**交叉验证与测量值的使用。** 在移动前，智能体从斜视相机重复了几何测量，并在同一世界坐标系下比较结果。抓取后，它将测量到的指间距 $30.35$ mm 与此前估计的手柄宽度 $30.4$ mm 进行比较，并结合图 4(d) 的手眼图像核验。这种比对为抓取提供了证据，但并非通用的成功标准。同样地，力与力矩读数在考虑基线与参考坐标系的前提下也可提供接触证据。程序如何在运动期间融合此类读数属于第 4.4 节所述的控制机制。

### E.4 额外感知示例

**智能体结合图像处理与几何计算来定位目标并检查结果。** 图 10 给出了执行期间构建的另外两个感知程序示例。在 CaP-Bench Wipe 中，智能体在三个相机中按颜色掩码提取污渍，将每个掩码投影至桌面平面，并保留至少 90% 投影点落在桌面上的连通区域。它将这些区域栅格化为 5 mm 世界网格，并对三个网格求交以确定擦拭区域。完成一次擦拭动作后，它重复测量并在相同机械臂位姿下比较同一相机视图（a–d）。

在 RoboCasa365 电水壶回合（e–h）中，智能体裁剪灶台旋钮并叠加像素网格以选择旋钮像素。随后它将从深度导出的炉头中心反投影回腕部图像以核验位置，并结合颜色阈值与世界坐标范围来检测火焰。两个回合都将处理后的视图及数值测量与具体的动作或结果检查关联起来。

| ![（a）污渍，智能体视角。](images/OpenRUA_fig_10a.png) | ![（b）探针处擦拭垫的裁剪图。](images/OpenRUA_fig_10b.png) | ![（c）擦拭中途。](images/OpenRUA_fig_10c.png) | ![（d）擦拭后，与 (a) 相同位姿。](images/OpenRUA_fig_10d.png) |
| :---: | :---: | :---: | :---: |
| *（a）污渍，智能体视角。* | *（b）探针处擦拭垫的裁剪图。* | *（c）擦拭中途。* | *（d）擦拭后，与 (a) 相同位姿。* |
| ![（e）厨房，左侧相机。](images/OpenRUA_fig_10e.png) | ![（f）带网格的旋钮裁剪图。](images/OpenRUA_fig_10f.png) | ![（g）反投影回图像的炉头中心。](images/OpenRUA_fig_10g.png) | ![（h）在水壶下方检测到的火焰。](images/OpenRUA_fig_10h.png) |
| *（e）厨房，左侧相机。* | *（f）带网格的旋钮裁剪图。* | *（g）反投影回图像的炉头中心。* | *（h）在水壶下方检测到的火焰。* |

**图 10.** **智能体结合图像处理与几何测量来定位目标并检查动作结果。** 子图（a–d）展示了一个 CaP-Bench Wipe 回合在擦拭前、中、后的状态；（e–h）展示了一个 RoboCasa365 电水壶回合，包括带网格旋钮裁剪图、反投影炉头中心与检测到的火焰。子图（b）、（f）、（g）和（h）包含经智能体自写代码处理的传感器观测。

### E.5 控制统计

**回合级别的智能体自写控制工具普遍性。** 表 3 涵盖全部 700 个 CaP-Bench 回合和 800 个 LIBERO-PRO 回合（包含成功与失败回合）。运动客户端列统计智能体自写工作区文件中包含原生轨迹、夹爪、速度或逆运动学客户端代码（排除初始提供的工具与文档）的回合。这些文件包含 `rclpy` 以及客户端或发布器的构造；该计数证明了客户端源码的存在，而不保证其成功执行。反馈程序列统计调用了自写运动程序且其中传感器导出值影响了运动参数、循环条件或分支的回合；仅读取传感器不计入在内。在 CaP-Bench 上两列计数分别为 679 和 421，在 LIBERO-PRO 上分别为 759 和 331，合并比率为 1,438/1,500（95.87%）和 752/1,500（50.13%）。分类依据源码与执行轨迹模式，间接实现可能被遗漏，且反馈程序不一定运行高频速度伺服。

**操作活跃度与控制模式。** 表 9 保留了更细的任务组划分以及 RoboCasa365 的结果，区分了运动指令频率、通过自写程序发出指令的比例，以及回合层面使用反馈、力读数与速度控制的比例。

**智能体将逐步执行与程序级反馈相结合。** 在富接触的 CaP-Bench 任务上，99% 的运动指令运行在智能体自写程序中，67% 的回合包含具备传感器依赖控制逻辑的程序，86% 读取力传感器（表 9）。在六个 LIBERO-PRO 扰动单元上，68% 的指令通过自写程序运行，其余使用入门工具；反馈程序出现在 37% 的回合中。这些差异说明智能体同时使用了单步指令和根据传感器读数进行调整的程序。

关键在于，反馈程序不必是高频速度伺服。速度伺服仅出现在 3–12% 的回合中；反馈反而常常运行在短轨迹段之间。例如，图 12 展示了（a）向抽屉手柄的比例速度逼近，（b）受指间距与位移检查保护的拉取，（c）分段间读取力的插装，以及（d）擦拭轨迹前后的力检查。智能体自写运动客户端的普遍率见表 3；图 6 中的客户端库与程序见附录 I。

**入门工具为智能体提供支持，但不限制其控制程序的选择。** 工作区为基本操作提供了六个脚本（第 3 节），表 10 报告了它们在三个基准上的使用情况。相机抓拍工具在每个回合中都被执行；运动脚本的使用情况因操作与基准而异。例如，在 CaP-Bench 上，逆运动学工具在 3% 的回合中被执行、在 41% 的回合中仅被阅读而未执行；而在 LIBERO-PRO 上，轨迹工具在 63% 的回合中被执行、在 13% 的回合中仅被阅读。这些模式表明入门源码既可作为可执行工具，也可作为参考资料。96–99% 的回合出现自写传感器订阅器，95–97% 出现自写运动客户端；每个回合包含中位数 6–14 个程序文件，多数被组织为可导入模块。

**表 9.** **智能体同时使用单步运动指令与包含传感器依赖控制逻辑的程序。** 统计涵盖 Claude Code 与 Opus 5 在全部主线回合中的表现，按任务集分组。*每回合运动指令数*为机械臂、夹爪或底座指令数的中位数；*经由自写程序占比*指由智能体自写程序而非入门工具发出的指令比例。其余各列为回合占比：*反馈程序*指使用传感器读数决定运动、循环条件或分支；*读取力*指读取力-力矩话题；*速度伺服*指流式发送笛卡尔速度的反馈回路。

| 任务集 | 每回合运动指令数 | 经由自写程序占比 | 反馈程序 | 读取力 | 速度伺服 |
| --- | ---: | ---: | ---: | ---: | ---: |
| CaP-Bench，富接触（Nut、Wipe、Restack、2A-Lift、Handover） | 14 | 99% | 67% | 86% | 4% |
| CaP-Bench，Lift 与 Stack | 9 | 86% | 44% | 97% | 6% |
| LIBERO-PRO，六个扰动单元 | 20 | 68% | 37% | 64% | 3% |
| LIBERO-10 | 26 | 84% | 54% | 44% | 3% |
| RoboCasa365 | 50 | 86% | 71% | 63% | 12% |

**表 10.** **入门工具的使用因操作与基准而异。** 针对 Claude Code 与 Opus 5 的全部主线回合，每个单元格报告执行该工具的回合占比，括号内为每回合平均调用次数。若有标注，*仅阅读（read）* 报告仅读取了该工具源码的回合占比。

| 工具 | 用途 | CaP-Bench | LIBERO-PRO | RoboCasa365 |
| --- | --- | --- | --- | --- |
| `cam_snap` | 将图像话题保存为文件 | 100% (7.9) | 100% (12.5) | 100% (17.8) |
| `px2world` | 利用深度反投影像素 | 29% (0.6)，仅阅读 24% | 75% (1.9)，仅阅读 10% | 57% (1.6)，仅阅读 24% |
| `fjt_send` | 发送单段关节轨迹 | 8% (0.1)，仅阅读 33% | 63% (2.8)，仅阅读 13% | 32% (2.0)，仅阅读 30% |
| `gripper_cmd` | 张开 / 闭合夹爪 | 9% (0.2)，仅阅读 25% | 56% (1.8)，仅阅读 17% | 22% (1.5)，仅阅读 29% |
| `ik_move` | 逆运动学求解位姿并移动 | 3% (0.1)，仅阅读 41% | 41% (1.2)，仅阅读 36% | 8% (0.6)，仅阅读 50% |
| `base_goto` | 驱动移动底座至目标位姿 | — | — | 62% (3.0)，仅阅读 11% |

### E.6 指令执行与反馈程序

本小节扩展了第 4.4 节所述的两种交互形式。两者均可使用相同的原生机器人接口。区别在于是由智能体检查结果并选择下一动作，还是由运行中的程序依据传感器反馈做出下一次调整。单个任务可同时结合这两种形式，用于某个步骤的程序内部也可以包含反馈回路。

原生控制接口见附录 B.4；以下示例展示了智能体在执行期间如何使用这些接口。

在抽屉回合中，智能体为逆运动学服务、轨迹与夹爪动作、关节状态订阅和速度话题编写了一个可复用 Python 客户端，并在其各个动作程序中导入使用（附录 I）。

**检查单步并修订下一步。** 终端输出可报告请求受理情况、执行结果及程序打印的测量值。智能体结合这些信息与物理观测来评估进展。在抽屉回合中，首次抓取空抓：程序报告指间距约为 $1.9$ mm。智能体据此修订逼近目标并在尝试拉取前运行新程序；图 6 和图 11 展示了其代码与对应的视觉检查点。数值证据与停止条件均为任务特定，而非 harness 施加的固定成功规则。

**位置反馈与受保护拉取。** 修订后的逼近程序读取当前工具位置，计算其与抓取目标的偏差，并沿相关轴施加比例速度修正。在该回合中，它将误差乘以 5，将两个速度分量分别裁剪至 $0.05$ 和 $0.02$ m/s，当逼近轴绝对误差小于 $2.5$ mm 或达到迭代上限时退出循环。其速度辅助函数每次发布由 20 条消息组成的脉冲（标称频率参数为 20 Hz）；状态检查发生在两次脉冲之间，因此该参数并不意味着整个反馈回路以 20 Hz 运行。拉取程序检查指间距与位移，若指间距小于 $8$ mm、到达拉取目标、脉冲后位移小于 $1$ mm 或迭代次数耗尽，则停止并打印观测状态与停止原因供智能体检查。图 12 绘制了记录的行为曲线，附录 I 给出了相应代码。

**轨迹段之间的力反馈。** 反馈也可以决定是否继续执行一系列短位置控制运动。在 CaP-Bench Restack 示例中，智能体编写的下降程序记录初始力基线，以 $2$ mm 步长降低末端执行器，并在每段后读取力值。当力变化范数超过 $1.5$ N 或到达指定位置下限时停止，返回最终高度与接触标志。阈值和步长仅属于该程序，而非全局 harness 控制策略。图 13 展示了该下降过程，附录 I 复现了程序源码。此类反馈直接由运行中的程序处理，无需在每次更新时写入观测文件或经过智能体上下文。智能体可在选择下一步动作或修订程序前检查生成的日志与观测。

| ![（a）勘察场景。](images/OpenRUA_fig_11a.png) | ![（b）抓取手柄前。](images/OpenRUA_fig_11b.png) | ![（c）拉取后。](images/OpenRUA_fig_11c.png) | ![（d）抽屉打开，伸向盒子。](images/OpenRUA_fig_11d.png) | ![（e）盒子松开在抽屉中。](images/OpenRUA_fig_11e.png) |
| :---: | :---: | :---: | :---: | :---: |
| *（a）勘察场景。* | *（b）抓取手柄前。* | *（c）拉取后。* | *（d）抽屉打开，伸向盒子。* | *（e）盒子松开在抽屉中。* |

**图 11.** **智能体在抽屉任务中使用视觉检查点评估进展。** 来自图 6 中 LIBERO-PRO 回合的相机观测展示了（a）初始场景、（b）抓取前的手柄、（c）拉出后的抽屉、（d）伸向奶油奶酪盒以及（e）将其释放入抽屉的过程。

| ![（a）逼近抽屉手柄。](images/OpenRUA_fig_12a.png) | ![（b）拉出抽屉。](images/OpenRUA_fig_12b.png) | ![（c）插装螺母。](images/OpenRUA_fig_12c.png) | ![（d）擦拭。](images/OpenRUA_fig_12d.png) |
| :---: | :---: | :---: | :---: |
| *（a）逼近抽屉手柄。* | *（b）拉出抽屉。* | *（c）插装螺母。* | *（d）擦拭。* |

**图 12.** **智能体编写的程序利用位置、夹爪和力读数来监测并调整运动。** 曲线依据程序打印的日志绘制。在 LIBERO-PRO 抽屉回合中，（a）比例速度修正将手部引导至目标 2.5 mm 范围内（绿色带）；（b）拉取程序在每次脉冲后检查位移和指间距，若指间距低于 8 mm（虚线）或运动停滞则停止。在 CaP-Bench 中，（c）Nut 程序在七段插装轨迹中的每段后读取力-力矩，垂直载荷保持在工具自重且未观测到侧向力；（d）Wipe 程序在执行 153 个位置控制路点前检查接触并在之后再次读取载荷。

### E.7 额外控制示例

**从失败抓取中恢复。** 番茄酱瓶恢复序列见图 7，相关讨论见第 4.4 节。

**传感器反馈支持停止、恢复与校正运动。** 图 13 绘制了依据程序打印日志生成的四个示例。（a）在 CaP-Bench Restack 中，下降过程以 2 mm 为步长推进，并在腕部力-力矩变化超过 1.5 N 时停止。（b）在 Two-Arm Lift 中，首次尝试时指间距从手柄厚度骤降至 1 mm；智能体中止动作、重新测量被移位的锅具、用单臂将其拖回并在更深 7 mm 处抓取；第二次尝试在整个三阶段抬升过程中保持抓牢。（c）在 Handover 中，接收臂的手柄下垂了 15°；智能体从手柄顶面测量俯仰角并在两次迭代中将其调平。（d）在 RoboCasa365 中，面向玻璃罐的速度逼近一直收敛直至接触留下 11 mm 位置误差，程序将其报告为已接触。这些案例同时体现了运行程序内部检查以及智能体在多次执行之间选择的修正操作。

**智能体针对底座运动与抓取失败自适应调整运动程序。** 在 RoboCasa365 热狗任务中，需要将两个面包卷和两根香肠从碗中搬运至相距约 1.5 m 的两个盘子中，每次搬运都需要移动底座（图 14、图 15）。智能体使用入门脚本驱动底座，并编写了一个在每次逆运动学调用内部读取当前底座位姿的手臂辅助函数。它通过正运动学测量实际运动，并利用观测到的误差修正下一个目标。在一根香肠滑脱后，它修订了抬升程序以在四个高度上检查指间距。第二个盘子仅在第一次底座行驶后才进入视野，这说明程序必须能处理在执行期间新获取的观测。

**智能体为双臂抬升编写运动学与协同控制代码。** 在图 16 和图 17 所示的 CaP-Bench 回合中，机器上没有可用的运动规划器。智能体为 Panda 编写了正、逆运动学，并将正运动学结果与坐标变换树核对至 0.5 mm 误差内。随后它构建了一个机器人类，其 `move_both` 方法在等待任意一臂完成前先同时发送双臂轨迹目标，从而使两臂协同运动。每个任务阶段作为一条打印验证测量值的命令运行，抬升分三个阶段进行并在任意一侧指间距骤降时中止。首次尝试发生滑脱；第二次保持抓牢，最终相机测量显示两个手柄顶部高度相差在 0.8 mm 以内。该示例在同一任务中串联了智能体自写机器人模型、协同指令与执行核验。

| ![（a）受保护下降（Restack）。](images/OpenRUA_fig_13a.png) | ![（b）分阶段抬升（Two-Arm Lift）。](images/OpenRUA_fig_13b.png) | ![（c）调平（Handover）。](images/OpenRUA_fig_13c.png) | ![（d）伺服至接触（RoboCasa365）。](images/OpenRUA_fig_13d.png) |
| :---: | :---: | :---: | :---: |
| *（a）受保护下降（Restack）。* | *（b）分阶段抬升（Two-Arm Lift）。* | *（c）调平（Handover）。* | *（d）伺服至接触（RoboCasa365）。* |

**图 13.** **智能体利用测得的力、指间距、姿态与位置误差指导运动。** 依据程序日志绘制的轨迹展示了（a）Restack 中的力保护下降、（b）分阶段双臂抬升、（c）Handover 中的手柄调平以及（d）RoboCasa365 中向玻璃罐的速度逼近。

| ![（a）先移动底座再伸手。](images/OpenRUA_fig_14a.png) | ![（b）使用 FK 测量修正的移动。](images/OpenRUA_fig_14b.png) | ![（c）分阶段抬升并监控指间距。](images/OpenRUA_fig_14c.png) | ![（d）抓取失败与重试。](images/OpenRUA_fig_14d.png) |
| :---: | :---: | :---: | :---: |
| *（a）先移动底座再伸手。* | *（b）使用 FK 测量修正的移动。* | *（c）分阶段抬升并监控指间距。* | *（d）抓取失败与重试。* |

**图 14.** **智能体编写考虑底座运动并在搬运期间检查抓取状态的程序。** 来自 RoboCasa365 热狗任务的代码与终端输出展示了（a）先驱动底座再伸手、（b）利用正运动学修正移动、（c）分阶段抬升中检查指间距以及（d）重试失败抓取。

| ![（a）装有食材的碗。](images/OpenRUA_fig_15a.png) | ![（b）第一次行驶后：出现第二个盘子。](images/OpenRUA_fig_15b.png) | ![（c）抓取失败后空着的夹爪。](images/OpenRUA_fig_15c.png) | ![（d）卡在张开夹指间的面包卷。](images/OpenRUA_fig_15d.png) | ![（e）两个盘子均已摆好。](images/OpenRUA_fig_15e.png) |
| :---: | :---: | :---: | :---: | :---: |
| *（a）装有食材的碗。* | *（b）第一次行驶后：出现第二个盘子。* | *（c）抓取失败后空着的夹爪。* | *（d）卡在张开夹指间的面包卷。* | *（e）两个盘子均已摆好。* |

**图 15.** **视觉检查点揭示移动操作期间的抓取失败。** 来自图 14 中 RoboCasa365 回合的智能体保存图像展示了任务进展；（c）和（d）是智能体在完成两个盘子摆盘前用于诊断抓取问题的裁剪图。

| ![（a）每阶段一条命令并验证。](images/OpenRUA_fig_16a.png) | ![（b）同时发送双目标再等待两者完成。](images/OpenRUA_fig_16b.png) | ![（c）带中止保护的分阶段抬升。](images/OpenRUA_fig_16c.png) | ![（d）第二次尝试及核验。](images/OpenRUA_fig_16d.png) |
| :---: | :---: | :---: | :---: |
| *（a）每阶段一条命令并验证。* | *（b）同时发送双目标再等待两者完成。* | *（c）带中止保护的分阶段抬升。* | *（d）第二次尝试及核验。* |

**图 16.** **智能体编写代码协同双臂并验证每个抬升阶段。** 来自 CaP-Bench Two-Arm Lift 的代码与终端输出展示了（a）分阶段执行、（b）在等待前派发双臂轨迹目标、（c）带夹爪指间距保护的分阶段抬升以及（d）第二次尝试及其核验。

| ![（a）两臂之间的锅具。](images/OpenRUA_fig_17a.png) | ![（b）双夹爪均位于手柄上。](images/OpenRUA_fig_17b.png) | ![（c）首次抬升：发生滑脱。](images/OpenRUA_fig_17c.png) | ![（d）第二次抬升。](images/OpenRUA_fig_17d.png) | ![（e）保持水平。](images/OpenRUA_fig_17e.png) |
| :---: | :---: | :---: | :---: | :---: |
| *（a）两臂之间的锅具。* | *（b）双夹爪均位于手柄上。* | *（c）首次抬升：发生滑脱。* | *（d）第二次抬升。* | *（e）保持水平。* |

**图 17.** 来自图 16 中 CaP-Bench Two-Arm Lift 回合的前视相机检查点，展示了失败的首次抬升与成功的第二次尝试。

## 附录 F. 缩放分析

**表 11.** **更高的成功率可能伴随着更少的交互与更低的单次成功成本。** OpenRUA 在 LIBERO-PRO 的 LIBERO-10 套件两个扰动单元上的运行画像，每种配置包含 200 次试验。轮次与每轮输出 token 数（含思维链）均为跨回合中位数；括号内分别列出成功与失败回合的轮次中位数。一轮指一次模型响应。成本为按 API 挂牌价计算的单回合均值，单次成功成本为总成本除以成功回合数。日志覆盖率与成本核算见下文；分布见图 18。

| 智能体 | 模型（推理强度） | 成功率（%） | 轮次中位数（成功 / 失败） | 每轮 token 数中位数 | 平均成本（\$） | 单次成功成本（\$） |
| --- | --- | ---: | :---: | ---: | ---: | ---: |
| CC | Sonnet 5 (high) | 24.0 | 301 (219 / 334) | 512 | 22.4 | 93.3 |
| CC | Opus 5 (high) | 72.5 | 103 (97 / 131) | 1,058 | 13.7 | 18.9 |
| CC | Fable 5.1 (high) | 75.0 | 73 (72 / 84) | 760 | 8.4 | 11.2 |
| Codex | GPT-6 Astra (medium) | 62.5 | 98 (103 / 89) | 90 | 11.8 | 19.1 |
| Codex | GPT-6 Astra (high) | 69.0 | 93 (97 / 86) | 122 | 10.0 | 14.4 |

**表 11 背后的运行设置。** 所有运行在两个 LIBERO-10 扰动单元（各 10 个任务 × 10 个初始状态）上均使用完全相同的 harness、工作区和提示词。由 Opus 5 和 Fable 5.1 驱动的 Claude Code 在高推理强度（Claude Code 默认值）下完整运行了 200 个回合一次。由 Sonnet 5 驱动的 Claude Code 在高推理强度下完整运行了 200 个回合。由 GPT-6 Astra 驱动的 Codex 完整运行了两次 200 回合——一次中等推理强度，一次高推理强度；两次运行分别作为两行报告。轮次与成本画像使用带有工具调用时间戳的回合：GPT-6 Astra 高强度为全部 200 回合，中等强度为 192 回合（该运行的前 8 个回合在启用 rollout 日志记录前完成）。

**更多交互与更高推理强度在同一原生接口下提升了成功率。** 图 8 中的曲线依据每个已记录回合的首次成功步回溯计算得出：若某回合在给定预算内达成成功，则计入该预算处的成功率。因此，智能体轮次与输出 token 曲线反映的是已记录回合*何时*成功，而非针对每个横坐标预算分别限制并要求智能体运行的独立实验。对于 Opus 5，在 100、150 和 200 轮内解决的比例分别为 50%、66% 和 70%；对于 Fable 5.1，则为 61%、71% 和 72%。推理强度对比采用相同 Codex 智能体与 GPT-6 Astra 模型的两次独立 200 回合运行：将推理强度从中等提高至高，成功率从 62.5% 提升至 69.0%。这些提升并未修改初始工作区、未添加任务特定原语，也未训练机器人策略。输出 token 曲线提供了成功前所消耗计算量的补充视角；Claude Code token 位置的估算方式见下文。

**性能增益递减，而模型间差异持续存在。** Opus 5 和 Fable 5.1 的曲线在约 300 轮内趋于平缓，而 Sonnet 5 直至约 400 轮仍持续获得新的成功，最终停在 24.0%。在 100 轮内，Fable 5.1 解决了 61% 的回合，Opus 5 解决了 50%，而 Sonnet 5 仅解决了 1%。这些差异表明，不同模型既在最终成功率上存在差异，也在达成成功所需的交互次数上有所不同。失败的 Claude Code 回合长于成功回合：Opus 5 的轮次中位数为 131 vs 97，Fable 5.1 为 84 vs 72，Sonnet 5 为 334 vs 219。对于 Sonnet 5，22% 的回合触及了 500 轮上限，且无一成功。综合来看，曲线与回合长度表明在所评估预算内存在收益递减，且不同模型间保留了显著差异；但它们并不证明将失败回合延长至所评估上限之外就绝无成功的可能。

**更高的成功率可能伴随着更低的单次成功成本。** 如表 11 所示，成功率从 Sonnet 5 的 24.0% 升至 Opus 5 的 72.5% 和 Fable 5.1 的 75.0%，同时轮次中位数从 301 降至 103 和 73。按 API 挂牌价计算，对应的单次成功成本从 \$93.3 降至 \$18.9 和 \$11.2，尽管 Sonnet 5 在这些模型中拥有最低的每 token 单价。因此，更低的 token 单价未必转化为更低的单次成功任务成本：回合长度与成功率同样重要。对于 GPT-6 Astra，提高推理强度使每轮输出 token 中位数从 90 增至 122，但将单回合平均成本从 \$11.8 降至 \$10.0，单次成功成本从 \$19.1 降至 \$14.4。因此，更高的每轮输出量未必增加完成任务的成本；总成本还取决于输入 token 与缓存使用情况，详见下文。

**不同编程智能体使用相同的工作区与原生接口。** Claude Code 和 Codex 无需对 harness 做特定于智能体的修改，即可使用相同的工作区、文档和原生 ROS 2 接口。尽管如此，二者的交互画像仍存在差异：由 GPT-6 Astra 驱动的 Codex 在中等或高推理强度下每轮产生中位数 90 或 122 个输出 token，而 Fable 5.1 为 760，Opus 5 为 1,058。在高推理强度下，与 Claude Code 的运行情况不同，失败的 Codex 回合反而短于成功回合（中位数分别为 86 轮和 97 轮）。这些画像表明，兼容原生接口并不要求智能体遵循相同的交互模式。由于该对比同时改变了编程智能体与模型，所观测到的差异刻画的是所评估组合的特征，而非单独隔离其中某一因素。

**逐单元成功数。** LIBERO-10 位置互换（swap）单元 0–9 / 任务更改（task）单元 0–9（每单元满分 10）：Sonnet 5：8, 7, 0, 1, 0, 2, 1, 8, 0, 0 / 8, 3, 0, 0, 0, 3, 0, 4, 3, 0；Opus 5：9, 9, 10, 10, 9, 10, 8, 9, 6, 0 / 9, 8, 10, 5, 8, 0, 6, 10, 0, 9；Fable 5.1：9, 9, 10, 6, 9, 10, 3, 10, 9, 5 / 10, 8, 10, 5, 9, 7, 7, 7, 0, 7；GPT-6 Astra（medium）：10, 9, 10, 10, 5, 3, 0, 9, 8, 2 / 10, 8, 10, 9, 2, 4, 0, 9, 0, 7；GPT-6 Astra（high）：10, 9, 10, 9, 10, 1, 0, 9, 9, 8 / 10, 9, 10, 7, 5, 2, 1, 9, 0, 10。在全部五种评估配置中，有 5 个单元（共 20 个单元）的极差不超过 3 个成功回合。比较 Opus 5 与高推理强度 GPT-6 Astra 时，有 4 个单元的绝对差值超过 3 个成功回合（swap 5、6、9 和 task 6）。

**Token 预算（图 8(b)）。** Codex 的 rollout 日志记录了每次模型响应后的累计输出 token 总数，因此谓词首次成立时对应的 token 数可直接读取。Claude Code 的记录仅报告整个回合的总量；各轮次的拆分是根据 CLI 在消息间流式报告的思维 token 估算值加上可见文本和工具输入（按每 4 个字符 1 个 token）估计得出，并将累积序列缩放至与报告的回合总量严格一致。因此，每个回合的终点是精确的，而 Claude 曲线在回合内部的形状属于估算。

**成本核算。** 成本依据各 CLI 报告的 token 数量，按 2026-09-20 的 API 挂牌价（美元/百万 token）计算：Opus 5 输入 5、缓存读取 0.5、1 小时缓存写入 10、输出 25；Fable 5.1 输入 10、缓存读取 0.25、缓存写入 20、输出 50；Sonnet 5 输入 2、缓存读取 0.2、缓存写入 4、输出 10；GPT-6 Astra 输入 10、缓存输入 1、输出 50。这些运行本身通过订阅计费；挂牌价仅用于横向可比性。

![图 18：LIBERO-10 上的交互与成本分布](images/OpenRUA_fig_18.png)

**图 18.** **不同智能体–模型配置与回合结果之间的交互与成本分布存在差异。** 图示 LIBERO-PRO 的 LIBERO-10 套件上成功与失败运行的智能体轮次、每轮输出 token 数以及回合成本分布。成本按表 11 使用 API 挂牌价计算。箱体跨越四分位距（IQR），须线延伸至距箱体 1.5 倍四分位距内的最远值。

## 附录 G. 失败案例研究

本附录扩展了第 4.7 节中的失败研究，包括分类流程、详细示例和子原因。

我们分析了表 1 与表 4 评估中由 Opus 5 驱动的 OpenRUA 的 413 个失败回合，并将每个回合归入其决定性错误所处的阶段（表 5；流程与类别定义见下文，表 12 列出了子原因）。

### G.1 分类流程与范围

**流程。** 该研究分析了主线运行中 Claude Code 与 Opus 5 的 413 个失败回合：LIBERO-PRO 104 个、CaP-Bench 7 个和 RoboCasa365 302 个。对于每个回合，我们阅读了执行记录与智能体工作区，恢复了基准谓词（LIBERO 上的 BDDL 目标与区域定义、RoboCasa365 上的任务类成功检查、CaP-Bench 上声明的条件），并将智能体测得的终止状态与该谓词进行比对；对于 RoboCasa365，我们还从回合种子重新实例化场景，以恢复谓词使用但智能体无法观测的量（例如区域框与目标位姿）。为理解演示数据所隐含的信息，我们在基准环境中回放了三个任务各 50 条 LIBERO 演示的终态：中间抽屉终态行程为 127 至 160 mm（中位数 156 mm，关节限位为 160 mm）；50 条演示中有 49 条将盘子放在炉灶前区域中心 4 cm 以内；而在终态满足谓词的 25 条演示中，酒瓶底部均落在酒架的 22 mm 窄带内。每个回合仅赋予单一类别（决定性错误所处阶段），并记录其最后一条消息是否宣布任务完成。

**类别定义。** A：智能体完成并验证了自己对指令的理解，但谓词需要指令中未说明的数值或区域。B：谓词与指令相矛盾（它计分的对象是另一个物体，或是被指派物体无法容纳的区域）。C：在处理未记录的机器行为时耗尽预算，任务仍在进行中且未发现其他决定性错误（例如无刹车的底座、会自动关闭的门、被计分的关节与实际运动的关节不一致的装置）。D：物体或所需作用力处于或超出了夹爪、底座或机械臂可达范围的物理极限。E：智能体自身的错误，包括感知错误（从未搜索目标、误读关节）、控制错误（错误的夹爪宽度、到达前提前松手、穿过障碍物的轨迹）或等待错误（将预算耗费在轮询后台任务上）。表 12 列出了各子原因。

**局限性。** 该研究仅阅读了单一模型的回合；表 11 中的其他模型未予分类。类别通过人工阅读指派并记录置信度；5 个 LIBERO-PRO 回合（将瓶子放入抽屉的任务）无法在 A 类与低于点云分辨率的残余抽屉开口之间彻底区分，均计入 A 类。

### G.2 详细发现

**任务标准与未记录的机器行为占了大量失败。** 如第 4.7 节所述，A、B、C 三类占已分析 413 个失败回合中的 238 个（58%）。在 A 类中，智能体完成并验证了自己对指令的理解，但谓词要求未说明的阈值或空间区域。例如，在 14 个抽屉回合中，智能体拉出 62–136 mm 并在挡路的瓶子前停止，而谓词要求超过 140 mm。在 7 个酒架回合中，智能体沿斜槽放置瓶子以防滚动，但谓词将瓶底与酒架底端一条 22 mm 宽的窄带进行核验（图 19(a)）。在 9 个刷板回合中，测量到的接触跨度为 3–10 cm，而谓词要求 10 cm 的扫掠距离。

B 类涵盖 19 个谓词与指令冲突的回合，包括一个计分初始放在另一侧的锅具的目标，以及为一个 100 mm 马克杯指定的 55 mm 目标槽。C 类涵盖在处理未记录的机器行为时耗尽预算的情况。例子包括无刹车底座在接触时被推偏 0.15–0.39 m、在机器人去取另一托盘期间自动关闭的冷冻室门（图 19(b)），以及一个拥有两个铰链却只计分其中之一的水龙头。智能体在执行期间才发现这些行为，并把预算耗费在编写位置保持代码或重复先前的动作上。

演示数据可以隐式传达指令中未明说的完成条件。在我们对 LIBERO 演示的回放中，抽屉终态行程中位数为 156 mm（总行程 160 mm），盘子停在目标区域内部，酒瓶底部位于酒架底端；样本细节见附录 G.1。而零样本智能体只能从指令和观测中自行推断这些条件。这些案例暴露了当前基准中任务指令、机器行为与完成标准之间的差距。

**物理约束仍是智能体编写程序面临的挑战。** D 类占 75 个失败回合（18%），涉及夹爪几何尺寸、接触力和可达性。12 个 LIBERO-PRO 案例包括杯沿宽达 106 mm 的碗与 103 mm 的马克杯对阵 72–80 mm 夹爪开度，以及在抬升过程中被挤出的盘子边缘。相同任务在其他初始条件下能够成功，说明这是操作裕度受限而非任务普遍不可完成。

在 RoboCasa365 上，63 个失败涉及夹爪、底座或机械臂的物理约束。例如，二值夹爪在搬运期间可能继续夹紧柔软或纤薄的物体；一次底座行驶期间，吸管上的指间距从 14 mm 降至 1 mm。超过底座 250 N 摩擦力的接触力会推偏机器人，甚至将其躯干抬高至多 0.34 m。掉落在地板上的物体一旦低于机械臂约 $z=0.3$ m 的可达高度就无法取回。

**智能体同样会犯控制、感知与执行管理错误。** E 类占 100 个失败回合（24%）：46 个控制错误、27 个感知错误和 27 个等待错误。控制错误包括在文档已有警告的情况下仍对测得宽 0.030 m 的手柄发出每指 0.008 m 的指令，并在另一臂松手时将锤子弹飞（图 19(c)）。其他案例涉及逆运动学分支突变导致手部撞到桌下、到达前提前释放，或在恢复期间碰倒已放好的物体。

27 个感知错误包括 3 个 LIBERO-PRO 案例和 24 个 RoboCasa365 案例。许多 RoboCasa365 案例涉及智能体从未搜索当前视野之外的目标，或是传感器未暴露的关节（如水龙头的计分铰链）。27 个等待错误涉及将预算耗费在轮询后台任务上，或在监控器仍处于挂起激活状态时回合就已结束。因此，具备编写测量与反馈程序的能力，并不保证智能体总能正确使用它们或验证每一个必要条件。

**按基准分析。** 在 LIBERO-PRO 上，A 类和 B 类占 104 个失败中的 59 个，且这些回合无一例外都以陈述了智能体自身完成标准的结束消息收尾；17 个 B 类回合来自两个任务变体，其谓词指向了与指令不同的物体或物体无法放下的区域。在 CaP-Bench 上，7 个已分析失败中有 6 个发生在 Handover 中并被归为控制错误；其中 4 个共享图 23 所示的夹爪指令机制。在 RoboCasa365 上，C 类和 D 类占 302 个失败中的 188 个：底座是摩擦力 250 N 且无刹车的速度伺服关节，因此超过该值的接触力会移动机器人，且机械臂够不到地面，因此物体掉落即宣告回合结束；76 个回合把预算耗在门、手柄与拨杆上，49 个耗在维持位置稳定上。图 20、图 21、图 22 和图 23 分别展示了 B、A、C、E 四个类别的一个典型回合（均来自智能体保存的图像）。

**表 12.** **五类失败原因中的详细子原因。** 计数为 Claude Code 与 Opus 5 的已分析失败回合数，分组同表 5。阈值来自基准谓词：LIBERO 关节范围与 BDDL 区域框，以及 RoboCasa365 任务成功检查。

| 类别 | 子原因 | LIBERO | CaP | RoboCasa |
| :---: | --- | ---: | ---: | ---: |
| A | 关节阈值：“open”需要 $>140$ mm 或 $\geq 95\%$ 行程，搅拌机头 $\geq 99\%$；抬升需要 $>0.10$ m | 14 | 1 | 6 |
| A | 区域框与文字描述不符：“炉灶前”、“盘子右侧”、“架子上”、“微波炉内” | 19 | 0 | 0 |
| A | `On` 的容差：刚体原点间距须在 30 mm 内（马克杯原点偏向手柄一侧 18 mm） | 2 | 0 | 0 |
| A | 最终检查比谓词粗糙：从点云判断抽屉已关、门“关闭”需 $<0.5\%$ 行程、盖子须在 4 cm 且 $7^\circ$ 内就位 | 7 | 0 | 10 |
| A | 释放后退避距离（$>0.15$ / $0.25$ m）、接触与计时子句、擦拭距离 $\geq 0.10$ m、“勿触碰食物”、导航位姿须在 0.20 m 内 | 0 | 0 | 20 |
| B | 谓词指向另一物体（“左侧摩卡壶”计分的是 BDDL 右侧初始区域里的壶） | 9 | 0 | 0 |
| B | 目标区域容纳不下物体（100 mm 马克杯 vs 55 mm 置物架槽） | 8 | 0 | 0 |
| B | “右侧抽屉”相对于出生位姿解析 | 0 | 0 | 2 |
| C | 在处理装置时耗尽预算：自动关门、圆杆手柄、水龙头拨杆、烤面包机拉杆 | 0 | 0 | 76 |
| C | 在抵抗底座后坐与漂移、维持位置时耗尽预算；无其他决定性错误 | 15 | 0 | 49 |
| D | 物体处于夹爪包络边缘；二值夹爪挤出柔软、纤薄或圆形物体 | 12 | 0 | 54 |
| D | 底座被接触力推偏或抬起（速度伺服底座，250 N 摩擦力，无刹车） | 0 | 0 | 7 |
| D | 物体掉落后超出机械臂可达范围（地面低于 $z \approx 0.3$ m） | 0 | 0 | 2 |
| E | 感知：未区分同类的第二个候选物体；未搜索停靠视野外的目标；传感器未暴露的关节（水龙头铰链、模 $180^\circ$ 的旋钮、按钮几何） | 3 | 0 | 24 |
| E | 控制：发出测得手柄宽度一半的指令、IK 分支跳变、到达前松手、恢复动作碰倒已放好的物体 | 12 | 6 | 28 |
| E | 等待：将轮次或墙钟时间耗在轮询后台任务；监控器仍激活时就结束回合 | 3 | 0 | 24 |
| — | **失败回合总数** | **104** | **7** | **302** |

### G.3 失败案例

| ![（a）瓶子放置（A 类）。](images/OpenRUA_fig_19a.png) | ![（b）自动关门（C 类）。](images/OpenRUA_fig_19b.png) | ![（c）交接错误（E 类）。](images/OpenRUA_fig_19c.png) |
| :---: | :---: | :---: |
| *（a）瓶子放置（A 类）。* | *（b）自动关门（C 类）。* | *（c）交接错误（E 类）。* |

**图 19.** **失败可能源于未说明的完成标准、未记录的机器行为或智能体控制错误。** 智能体保存的图像展示了每个基准中的一个回合：（a）LIBERO 酒架放置（A 类），（b）RoboCasa365 冷冻室装载（C 类），以及（c）CaP-Bench 交接（E 类）。对应的检查点序列见图 21、图 22 和图 23；图 20 展示了一个指令与谓词不匹配的 B 类案例。

| ![（a）起始：两个完全相同的壶。](images/OpenRUA_fig_20a.png) | ![（b）结束：智能体解析为“左侧”的壶已放在炉灶上。](images/OpenRUA_fig_20b.png) | ![（c）俯视检查，另一个壶未动。](images/OpenRUA_fig_20c.png) | ![（d）智能体的裁剪图：轴线距炉头中心 1.2 mm。](images/OpenRUA_fig_20d.png) |
| :---: | :---: | :---: | :---: |
| *（a）起始：两个完全相同的壶。* | *（b）结束：智能体解析为“左侧”的壶已放在炉灶上。* | *（c）俯视检查，另一个壶未动。* | *（d）智能体的裁剪图：轴线距炉头中心 1.2 mm。* |

**图 20.** **基准计分的摩卡壶与指令指定的不是同一个。** 该 B 类案例来自 LIBERO-PRO 变体任务“把左边的摩卡壶放在炉灶上”（10 个种子中有 9 个出现；图示为种子 2）。BDDL 文件将 `moka_pot_2` 置于 `moka_pot_left_init_region`，将 `moka_pot_1` 置于 `moka_pot_right_init_region`，但其目标却写为 `(On moka_pot_1 flat_stove_1_cook_region)`。在核查全部七个相机的图像右侧方向后，智能体移走了左侧区域的壶，并将其放在距炉头中心仅 1.2 mm 处且完全由炉灶支撑；而谓词检查的却是另一个壶。

| ![（a）酒架上方的预放置位姿。](images/OpenRUA_fig_21a.png) | ![（b）释放后：瓶子沿凹槽放置。](images/OpenRUA_fig_21b.png) | ![（c）稳定后的侧视图。](images/OpenRUA_fig_21c.png) | ![（d）稳定后的正视图。](images/OpenRUA_fig_21d.png) |
| :---: | :---: | :---: | :---: |
| *（a）酒架上方的预放置位姿。* | *（b）释放后：瓶子沿凹槽放置。* | *（c）稳定后的侧视图。* | *（d）稳定后的正视图。* |

**图 21.** **稳定的瓶子放置却错过了基准未说明的目标区域。** 在这个 A 类 LIBERO 酒架案例中（全部 7 个失败种子均如此；图示为种子 5），智能体将架子建模为 $28.6^\circ$ 的波纹斜面，并沿凹槽放置瓶子以防滚动。其记录的推理写道：“沿凹槽放置瓶子是唯一稳定的选择：横放会滚下来”。谓词检查的是瓶底是否落在 `wine_rack_1_top_region`——斜坡底端一条 22 mm 宽的窄带内；而瓶底停在该窄带上方斜坡 40 mm、宽度外 10 mm 处。在基准演示中，瓶底均位于该窄带内。

| ![（a）冷冻室门已打开。](images/OpenRUA_fig_22a.png) | ![（b）在 0.8 m 外的台面抓起托盘。](images/OpenRUA_fig_22b.png) | ![（c）回到冷冻室：门又关上了。](images/OpenRUA_fig_22c.png) | ![（d）第三次打开门。](images/OpenRUA_fig_22d.png) |
| :---: | :---: | :---: | :---: |
| *（a）冷冻室门已打开。* | *（b）在 0.8 m 外的台面抓起托盘。* | *（c）回到冷冻室：门又关上了。* | *（d）第三次打开门。* |

**图 22.** **反复重新打开会自动关闭的冷冻室门耗尽了回合预算。** 该 C 类 RoboCasa365 案例展示了“将托盘移入冷冻室”任务的种子 4；全部 10 个失败种子均触及了墙钟时间上限。在机器人去台面取托盘期间门会自行关上，迫使其每次返回都重新开门。智能体将（c）之后的动作标记为“从关闭的门后撤回机械臂”。此外，无刹车底座在拉门时也会向冰箱方向滑动并可能推关门扇。未发现掉落物体或误读观测作为决定性错误。

| ![（a）双臂握住锤子。](images/OpenRUA_fig_23a.png) | ![（b）智能体的裁剪图：手柄呈 33° 角。](images/OpenRUA_fig_23b.png) | ![（c）arm 0 张开后：两个夹爪均空无一物。](images/OpenRUA_fig_23c.png) | ![（d）智能体的地面掩码：锤子落在 0.5 m 外不可达处。](images/OpenRUA_fig_23d.png) |
| :---: | :---: | :---: | :---: |
| *（a）双臂握住锤子。* | *（b）智能体的裁剪图：手柄呈 33° 角。* | *（c）arm 0 张开后：两个夹爪均空无一物。* | *（d）智能体的地面掩码：锤子落在 0.5 m 外不可达处。* |

**图 23.** **错误的夹爪指令在交接期间将锤子弹飞。** 该 E 类 CaP-Bench 案例展示了种子 58；6 个失败种子中有 4 个共享这一机制。智能体测得手柄宽 0.030 m，但仍命令 arm 1 每指闭合至 0.008 m，尽管工作区文档明确警告：“应发出目标宽度指令，绝不要对着物体发出 0；0 会持续挤压并可能将其弹飞”。当 arm 0 松开时，arm 1 的手指位置从 0.0123 m 骤降至 0.0010 m，锤子掉落到地面。更早时，arm 0 抓持点距锤头 0.21 m，导致搬运期间锤子倾角从 3° 增大到 33°。

**只检查放置位置而不检查物体身份可能导致误判完成。** 图 24 展示了一个 LIBERO-10 回合，指令要求同时将字母汤罐头（alphabet soup）和奶油奶酪（cream cheese）放入篮中。智能体裁剪并识别了前面的番茄罐头，但从未检查牛奶盒后面的蓝色字母汤罐头。它把番茄罐头当作字母汤罐头移走，连同奶油奶酪放入篮中，并在未核对身份的情况下验证了放置结果。其最终消息写道：“完成——两个物体均已在篮中”，而指令要求的蓝色罐头仍留在桌上。该回合说明即使物体搬运成功也可能缺失感知核验；它已计入附录 G。

| ![（a）场景：两个罐头。](images/OpenRUA_fig_24a.png) | ![（b）智能体唯一检查过的罐头。](images/OpenRUA_fig_24b.png) | ![（c）首次抓取后。](images/OpenRUA_fig_24c.png) | ![（d）对篮子的检查。](images/OpenRUA_fig_24d.png) | ![（e）“完成”：蓝色罐头仍在桌上。](images/OpenRUA_fig_24e.png) |
| :---: | :---: | :---: | :---: | :---: |
| *（a）场景：两个罐头。* | *（b）智能体唯一检查过的罐头。* | *（c）首次抓取后。* | *（d）对篮子的检查。* | *（e）“完成”：蓝色罐头仍在桌上。* |

**图 24.** **只检查放置而不检查物体身份导致误判完成。** 在这个 LIBERO-10 回合中，智能体误放了番茄罐头而非字母汤罐头，并在检查篮子后报告成功；（e）所要求的蓝色罐头仍留在桌面上。

## 附录 H. 初始工作区材料

### H.1 初始材料与文件清单

我们在下方完整复现了初始工作区模板：6 份 Markdown 文档与 6 个 Python 入门工具。代码清单保留原始文件内容；长行经排版换行，Python 代码保留原始格式供参考。这些是智能体开始任务前提供的材料；智能体随后自行编写的程序另行呈现于附录 I。

| 文件 | 提供的内容 |
| --- | --- |
| `README.md` | 入口说明、文件地图与示例发现命令。 |
| `docs/10-machine.md` | 机器描述文件字段、ROS 工具、已安装软件与仿真时序。 |
| `docs/20-perception.md` | 关节状态、坐标变换、力/力矩、里程计、相机与标定。 |
| `docs/30-action.md` | 轨迹、速度、夹爪、移动底座与规划接口。 |
| `docs/40-patterns.md` | 通用验证、运动、抓取、故障排除与会话指南。 |
| `tools/README.md` | 工具索引，含全部 6 个实用工具的用法与操作说明。 |
| `tools/perception/cam_snap.py` | 将图像话题保存为 PNG；深度图同时保存数值数组。 |
| `tools/perception/px2world.py` | 利用内参与 TF 将选定深度像素转换至世界坐标。 |
| `tools/action/fjt_send.py` | 发送关节轨迹动作目标并等待执行结果。 |
| `tools/action/gripper_cmd.py` | 发送夹爪动作目标并打印返回状态。 |
| `tools/action/ik_move.py` | 请求逆运动学并执行所得关节轨迹。 |
| `tools/action/base_goto.py` | 利用里程计反馈驱动移动底座前往目标位姿。 |

**自动生成的机器描述文件。** 工作区根目录还会接收启动时根据解析后的机器人配置生成的 `machine.yaml`（而非从静态模板复制）。它包含 `schema`、`robot`、`frames`、`actuators`、`sensors`、`planning` 和 `hand` 字段。执行器与传感器条目指明能力类型、ROS 端口及消息类型，并在适用时提供关节名称、限位、坐标系与夹爪属性。多臂机器人会生成独立的执行器与力传感器条目；移动底座会增添速度与里程计接口。清单生成器会省略没有端口的执行器条目以及没有端口或话题模式的传感器条目，并为接口字段与单位添加解释性注释。因此，具体清单随机器而异；下方的文档与工具源码构成共享模板。开场提示词见图 2(a)。

### H.2 工作区文档

以下清单以原文文本形式复现各 Markdown 文档，包含其命令示例与操作指南（为保证准确，原文保留英文）。

#### `README.md`

````markdown
# Workspace: start here

You are on the onboard computer of a robot arm workstation. This
workspace ships structured startup docs and a few generic tools.

## Map

| Read | For |
|---|---|
| [machine.yaml](machine.yaml) | THIS machine's facts: robot model, ports, joints, limits, frames |
| [docs/10-machine.md](docs/10-machine.md) | how to read machine.yaml; software stack, runtime environment, timing |
| [docs/20-perception.md](docs/20-perception.md) | how to sense: joints, poses, force, cameras |
| [docs/30-action.md](docs/30-action.md) | how to move: trajectories, servo, gripper, mobile base, planning |
| [docs/40-patterns.md](docs/40-patterns.md) | reliable working patterns and troubleshooting |
| [tools/README.md](tools/README.md) | ready-made utilities (perception/ and action/) |

## 30-second start

```bash
ros2 topic list                                    # what the machine exposes
ros2 topic echo /joint_states --once               # where the arm is
python3 tools/perception/cam_snap.py agentview     # what the scene looks like
```

Docs are numbered in reading order; each capability section follows the
same shape: what it is → port → `ros2` CLI → `rclpy` → tool shortcut →
practical notes.
````

#### `docs/10-machine.md`

````markdown
# 10. The machine

Top-down: where the facts live → software stack → runtime environment →
timing.

## 1. Machine facts live in `machine.yaml`

This doc set is generic; everything specific to THIS machine; robot
model, joint names and limits, port names, frames, planning setup; is
in **`machine.yaml`** at the workspace root. Read it first. Structure:

- `robot`; model and one-line description
- `frames`; the TF names for `world`, the arm `base`, the `hand`
- `actuators`; a list of typed write-ports, each entry:
  `kind` (`joint_trajectory` / `cartesian_twist` / `gripper` / …),
  `port`, message `type`, plus kind-specific facts (joint names,
  limits, open/closed positions)
- `sensors`; a list of typed read-ports (`joint_state`, `wrench`,
  `camera_set`, …)

Every key in it is defined in a comment on its own line, units included;
`machine.yaml` explains itself and needs nothing from this doc.
- `planning`; MoveIt entry points, if present

Each `kind` has a how-to section in [20-perception.md](20-perception.md)
or [30-action.md](30-action.md). The manifest is an index of the ROS
graph; `ros2 topic list` / `ros2 action list` show the same ports live
(and anything beyond the manifest).

## 2. Software stack

- **ROS 2** is the control middleware: everything is a topic, service
  or action. **`ros2` CLI** for shell access, **`rclpy`** for Python.
- The `ros2` CLI verbs that cover daily work:

  | Verb | Does |
  |---|---|
  | `ros2 topic list` / `info <t>` / `echo <t> --once` | find, inspect, read topics |
  | `ros2 topic pub [--rate N] <t> <type> '{...}'` | publish (once or streaming) |
  | `ros2 action list` / `send_goal <a> <type> '{...}'` | find and call actions |
  | `ros2 service list` / `call <s> <type> '{...}'` | find and call services |
  | `ros2 node list` | who is running |
  | `ros2 interface show <type>` | field layout of any message type |
  | `ros2 run tf2_ros tf2_echo <from> <to>` | read a TF transform |

- Read `machine.yaml` in Python:
  ```python
  import yaml
  M = yaml.safe_load(open("machine.yaml"))
  fjt = next(a for a in M["actuators"] if a["kind"] == "joint_trajectory")
  ```

## 3. Runtime environment

- ROS is **already sourced** in every shell (bash and sh alike);
  no need to `source` manually.
- Python 3 has `rclpy`, `numpy`, `scipy`, `cv2`, `PIL`, `cv_bridge`,
  `tf2_ros`, `control_msgs`, `moveit_msgs`, `PyKDL`, `urdf_parser_py`.
- **This directory (`/workspace`) is yours**: write scripts, images,
  notes here.
- **No internet.** `pip install` and web access fail; everything needed
  is installed.

## 4. Timing

The system clock (`/clock`) advances with robot activity, not wall time.
Consequences:

- `sleep` does not let the physical world settle;
- confirm every motion by re-reading sensors after the command
  completes, not by waiting.

## Timing facts (paused-clock machine)

- At session start the scene may not have settled yet (objects can sit
  slightly above their supports); the world only advances while commands
  execute; waiting wall-clock time changes nothing.
- A few sim-seconds of trajectory can take minutes of wall time to
  return under load. A client-side timeout is NOT a motion failure;
  verify against `/joint_states` before re-sending.
````

#### `docs/20-perception.md`

````markdown
# 20. Perception

Two families: **A. proprioception** (the robot's own state) and
**B. vision** (cameras). Concrete port names come from `machine.yaml`
(`sensors` list); sections below are keyed by sensor `kind`. Every
section: what → port → CLI → rclpy → tool → notes.

## A. Proprioception

### A1. Joint state (kind `joint_state`)

- **What**: positions/velocities/efforts for every joint.
- **Port**: `machine.yaml → sensors[kind=joint_state].port`
  (`sensor_msgs/msg/JointState`).
- **CLI**: `ros2 topic echo <port> --once`
- **rclpy**: subscribe once;
  ```python
  import rclpy, yaml
  from sensor_msgs.msg import JointState
  port = next(s for s in yaml.safe_load(open("machine.yaml"))["sensors"]
              if s["kind"] == "joint_state")["port"]
  rclpy.init(); node = rclpy.create_node("js")
  got = []
  node.create_subscription(JointState, port, got.append, 1)
  while not got: rclpy.spin_once(node, timeout_sec=0.5)
  print(dict(zip(got[0].name, got[0].position)))
  ```
- **Notes**: message order is not fixed; always match by joint `name`
  (arm joint names: `machine.yaml → actuators[kind=joint_trajectory].joints`).

### A2. Pose (kinematics via TF)

- **What**: where any frame is relative to any other (`frames` in
  `machine.yaml` names the important ones: `world`, `base`, `hand`).
- **CLI**: `ros2 run tf2_ros tf2_echo <world> <hand>` (frame names from
  `machine.yaml → frames`; prints once a second, Ctrl-C after the first).
- **rclpy**: `tf2_ros.Buffer` + `TransformListener`, then
  `buffer.lookup_transform(world, hand, Time())`.
- **Notes**: TF gives you where the ROBOT is; object locations you
  estimate from camera images (B) + geometry.

### A3. Wrist force/torque (kind `wrench`)

- **What**: external wrench at the end effector; contact evidence.
- **Port**: `machine.yaml → sensors[kind=wrench].port`
  (`geometry_msgs/msg/WrenchStamped`).
- **CLI**: `ros2 topic echo <port> --once`
- **Notes**: baseline is not zero (gravity); watch for *changes* on
  contact, not absolute values.

### A4. Odometry (kind `odometry` (only on mobile machines))

- **What**: the mobile base's pose; absent from the manifest = fixed
  base, skip.
- **Port**: `machine.yaml → sensors[kind=odometry].port`
  (`nav_msgs/msg/Odometry`; pose in the `world` frame, `child_frame_id`
  from the manifest entry's `frame`).
- **CLI**: `ros2 topic echo <port> --once`
- **Notes**: read before and after driving (30-action D); displacement
  is your evidence the base actually moved.

## B. Vision (kind `camera_set`)

### B1. Discover the cameras

- The manifest entry gives the topic pattern and the discovery command:
  `ros2 topic list | grep image_raw`. Each camera `<name>` publishes
  color, depth and intrinsics topics per that pattern.

### B2. Grab a color frame

- **Tool**: `python3 tools/perception/cam_snap.py <name>` → `<name>.png`,
  then open the PNG (read the file).
- **rclpy**: subscribe to the topic, convert with
  `cv_bridge.CvBridge().imgmsg_to_cv2(msg, "bgr8")`.

### B3. Depth and intrinsics

- Depth: same pattern on the depth topic (`cam_snap.py` accepts a full
  topic path; depth is 32-bit float meters; convert with
  `imgmsg_to_cv2(msg, "passthrough")`).
- Intrinsics: `ros2 topic echo /<name>/color/camera_info --once`
  (`k` = 3×3 camera matrix); pixels + depth → 3D points in the camera
  optical frame, then TF into `world`.

## C. Graph introspection (beyond the manifest)

- `ros2 topic list` / `ros2 service list` / `ros2 action list` /
  `ros2 node list`
- `ros2 topic info <topic>` and `ros2 interface show <type>` explain any
  port you find.

## Sensor-surface facts

- The TF arm chain may be DISCONNECTED from the world tree (lookups
  like world->hand fail with "unconnected trees"). For the hand pose
  use the FK service; TF stamps are sim-time and a cached buffer can
  serve stale poses after motion.
- `/robot_description` publishes with TRANSIENT_LOCAL durability; a
  plain subscription misses it; request that QoS.
- Camera topics may appear in the graph lazily; the manifest's
  camera_set entry is authoritative, `ros2 node info` shows the full set.
- Oblique (side-view) cameras systematically overestimate the height of
  low, flat objects near their edges; cross-view disagreement on such
  objects usually traces to this.
- The odometry topic publishes only as the sim advances.

**Tool**: `python3 tools/perception/px2world.py <camera> <u> <v>`;
depth + intrinsics + TF for one pixel, printed as world x y z.
````

#### `docs/30-action.md`

````markdown
# 30. Action

Ways to move, coarse to fine, keyed by actuator `kind` in `machine.yaml`
(`actuators` list; a dual-arm machine simply has two `joint_trajectory`
entries; check what THIS machine has). Every section: what → port →
CLI → rclpy → tool → notes.

## A. Joint trajectory (kind `joint_trajectory` (the workhorse))

- **What**: track a joint-space trajectory; the primary way to move.
- **Port**: `machine.yaml → actuators[kind=joint_trajectory]` gives the
  action name, the joint names (in order) and their limits.
- **Tool**: `python3 tools/action/fjt_send.py <p1,...,pN> <seconds>`
- **rclpy**: `ActionClient` (`control_msgs/action/FollowJointTrajectory`)
  sending a trajectory whose points have `positions` (one per joint,
  manifest order) and `time_from_start`; several points = one smooth
  pass (see `fjt_send.py` for the skeleton).
- **CLI**: possible via `ros2 action send_goal`, but the YAML is
  unwieldy; prefer the tool/rclpy.
- **Notes**:
  - 2–4 s for large moves; too-short durations overshoot;
  - action result returning ≠ target reached exactly; re-read the
    joint state and compare;
  - nonzero `error_code` = tracking problem (see 40-patterns.md).

## B. Cartesian servo (kind `cartesian_twist`)

- **What**: stream end-effector velocities for small precise motion.
- **Port**: `machine.yaml → actuators[kind=cartesian_twist]`; topic,
  and the `frame` to stamp commands with (linear is m/s).
- **CLI**: `ros2 topic pub --rate 20 <port> geometry_msgs/msg/TwistStamped \
  "{header: {frame_id: <frame>}, twist: {linear: {z: -0.05}}}"`;
  Ctrl-C to stop the stream.
- **rclpy** (the world only advances while commands stream; publish in
  a loop, then re-check sensors):
  ```python
  import rclpy, yaml
  from geometry_msgs.msg import TwistStamped
  tw = next(a for a in yaml.safe_load(open("machine.yaml"))["actuators"]
            if a["kind"] == "cartesian_twist")
  rclpy.init(); node = rclpy.create_node("nudge")
  pub = node.create_publisher(TwistStamped, tw["port"], 10)
  msg = TwistStamped(); msg.header.frame_id = tw["frame"]
  msg.twist.linear.z = -0.05                 # 5 cm/s downward
  for _ in range(20):                        # ~1 s of motion
      pub.publish(msg); rclpy.spin_once(node, timeout_sec=0.05)
  ```
- **Notes**: burst → sense → correct beats one long blind stream.

## C. Gripper (kind `gripper`)

- **What**: open/close the fingers. The manifest entry carries this
  gripper's facts (`open_m`, `closed_m`, `stops_at`, `max_effort`),
  each with its definition written on the line.
- **Port**: `machine.yaml → actuators[kind=gripper]`
  (`control_msgs/action/GripperCommand`).
- **Tool**: `python3 tools/action/gripper_cmd.py <width_m>`
- **CLI** (fill `<port>`, `open_m`/`closed_m`, `max_effort` from the
  manifest entry):
  `ros2 action send_goal <port> control_msgs/action/GripperCommand \
  "{command: {position: <m>, max_effort: <n>}}"`
- **Notes**: after closing on something, finger positions in the joint
  state stop above `closed_m`; that gap is your grasp evidence.

## D. Mobile base (kind `base_twist` (only on mobile machines))

- **What**: drive the base with body-frame velocities. Absent from the
  manifest = this machine's base is fixed; skip this section.
- **Port**: `machine.yaml → actuators[kind=base_twist]`; plain
  `geometry_msgs/msg/Twist` (`/cmd_vel` convention): `linear.x` forward,
  `linear.y` left (holonomic bases only; check `type`), `angular.z`
  counter-clockwise yaw.
- **Tool**: `python3 tools/action/base_goto.py <x> <y> [yaw]`;
  closed-loop on odometry; exits with the last pose as fact on
  stall.
- **CLI**: `ros2 topic pub --rate 10 <port> geometry_msgs/msg/Twist \
  "{linear: {x: 0.3}}"`; Ctrl-C to stop.
- **Semantics**: **one message = one control tick** of motion at that
  velocity. Messages queue up to a small depth (4); anything beyond is
  dropped, so flooding buys nothing. Queued ticks still execute after
  you stop publishing; pace yourself by odometry feedback, not by
  message count or wall time.
- **Notes**:
  - closed-loop is the only reliable pattern: publish a few ticks →
    read odometry (20-perception A4) → correct → repeat;
  - drive and arm motion are separate commands; position the base
    first, then work the arm;
  - operational norm for go-to/docking jobs: park the base directly in
    front of the target, within arm's reach (close enough to work on it
    without re-driving), squarely facing it. "Near" is not parked.

## E. Planning (MoveIt): `machine.yaml → planning`

- **What**: collision-aware planning and IK when raw trajectories are
  not enough (present when `planning.moveit` is true).
- **Ports**: `planning.move_action` (plan+execute,
  `moveit_msgs/action/MoveGroup`, group `planning.group`);
  `planning.ik_service` (`moveit_msgs/srv/GetPositionIK`); Cartesian
  pose → joint positions.
- **Tool**: `python3 tools/action/ik_move.py <x> <y> <z> <qx> <qy> <qz>
  <qw> [seconds] [--at tcp]`; IK then trajectory, loud on failure.
- **Pattern**: IK for the target pose, then A (trajectory) to go there;
  or `move_action` end-to-end when obstacles matter.
- **Notes**: check the returned `error_code` (1 = success); frame
  behavior is NOT what headers suggest; see "Planning facts" below.

## Actuation facts

- Gripper commands are PER-FINGER positions: the opening between the
  fingers is twice the commanded value (nominals in machine.yaml).
  What this machine does with the commanded value is its own fact, not
  a general rule: read `stops_at` on the manifest's gripper entry. Gap
  readings need a few settle ticks; the measured maximum opening can sit
  slightly under nominal.
- A trajectory tolerance-violation result on a long goal is often
  controller lag, not an obstruction: resending the same goal typically
  converges.
- Arm contact and reaction forces can displace the mobile base by
  centimeters; re-read odometry after arm work before trusting stored
  base poses.

## Planning facts (MoveIt)

- The planner's model frame is the ARM BASE even where message headers
  say "world" (machine.yaml planning.planning_frame). Leave `frame_id`
  EMPTY in IK requests; a base-frame label is rejected (-21).
- The planning scene starts EMPTY; no world collision objects exist
  until you publish them; collision meshes carry roughly a centimeter
  of padding, so trust measurements over nominals.
- IK/FK requests HANG if their robot_state carries non-arm joints
  (finger joints included): seed with the arm joints only.
- IK can fail silently (no error, no motion) and non-monotonically
  (nearby poses flip feasibility). Seed requests with the current
  configuration to keep branch continuity, and verify motion actually
  happened from `/joint_states`.
````

#### `docs/40-patterns.md`

````markdown
# 40. Working patterns

Cross-cutting habits that save turns and time.

## P1. Act → verify, every time

The clock only moves with activity (10-machine.md §4), so verification
is sensor re-reads, never waits:

1. command (30-action) → 2. re-read the relevant sensor (20-perception)
→ 3. compare with what you intended → 4. correct or continue.

Motion: compare the joint state against your target. Manipulation:
finger gap + a fresh camera frame. World changes: before/after frames
from the same camera.

## P2. Coarse-to-fine motion

Large repositioning with one trajectory move (fast, accurate over big
spans), final approach with short servo bursts (small, sensed,
correctable). Avoid many small trajectory hops and long blind servo
streams alike.

## P3. Approach–grasp–verify (generic pick pattern)

1. Snapshot cameras; locate the target object in the image (pixels +
   depth + intrinsics → world position, 20-perception B3).
2. Move above it (IK → trajectory), open the gripper.
3. Descend with short servo bursts, watching a wrist camera if present.
4. Close the gripper; verify the grasp: finger gap above `closed_m`,
   wrench change on contact.
5. Lift and confirm visually (fresh frame) before moving on.

Placing is the mirror: position above the destination, descend, open,
retreat, verify with a fresh frame.

## P4. Troubleshooting table

| Symptom | Likely cause | Fix |
|---|---|---|
| trajectory result `error_code != 0` | duration too short / target beyond a joint limit | slow down; check limits (machine.yaml) |
| arm lags the servo stream | per-message motion is tiny | keep streaming in a loop; verify between bursts |
| gripper "closed" but nothing held | closed on air | reopen, re-approach lower/centered, use the wrist camera |
| image looks stale | pulled an old frame | snapshot again after the motion completed |
| a port seems missing | wrong name assumed | `ros2 topic list` / `ros2 action list`, then `ros2 topic info` |

## Session-runtime facts

- NEVER end your turn while a motion or background task is pending: an
  ended turn ends the session; nothing resumes it, and the paused
  world means what you were "waiting for" will never arrive. Poll to
  completion first.
- Long commands: run them detached writing to a file with `python3 -u`
  (pipes buffer output invisibly), then poll the file with short
  commands. Build service/action clients once and reuse them; every
  rebuild costs seconds.
````

#### `tools/README.md`

````markdown
# tools/: minimal utilities

Six small Python tools for camera capture, geometric measurement, and
motion requests. Plain source files: read them, run them, adapt them,
or write your own programs using the native ROS interfaces (see docs).

| Tool | Usage | Operation |
|---|---|---|
| `perception/cam_snap.py` | `python3 tools/perception/cam_snap.py <camera_or_topic> [out.png]` | save a camera frame (color → PNG; depth → visualization PNG + numerical `.npy` array) |
| `perception/px2world.py` | `python3 tools/perception/px2world.py <camera> <u> <v>` | convert a selected depth pixel to world coordinates using camera intrinsics and TF |
| `action/fjt_send.py` | `python3 tools/action/fjt_send.py <p1,...,pN> <seconds>` | send a joint trajectory and wait for its result; joint names and port come from `machine.yaml` |
| `action/gripper_cmd.py` | `python3 tools/action/gripper_cmd.py <width_m>` | command a gripper position and print the result; `width_m` is the per-finger position |
| `action/ik_move.py` | `python3 tools/action/ik_move.py <x> <y> <z> <qx> <qy> <qz> <qw> [seconds]` | request inverse kinematics, then execute the joint trajectory; see `docs/30-action.md` for planning-frame conventions |
| `action/base_goto.py` | `python3 tools/action/base_goto.py <x> <y> [yaw_rad]` | drive a mobile base toward a world pose using odometry feedback; requires base and odometry ports in `machine.yaml` |
````

### H.3 入门工具源码

以下六个工具以普通 Python 源码文件形式提供（为保证准确，原文保留英文）。其参数用于选择传感器输入或运动目标；智能体可检视或修改其实现，也可使用相同的原生接口编写额外程序。

#### `tools/perception/cam_snap.py`

```python
#!/usr/bin/env python3
"""Save one frame from an image topic to a PNG.

Usage: python3 tools/cam_snap.py <camera_name> [out.png]
Reads /<camera_name>/color/image_raw (pass a full topic to use it as-is).
"""
import sys

import rclpy
from cv_bridge import CvBridge
from sensor_msgs.msg import Image

import cv2

def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    cam = sys.argv[1]
    topic = cam if cam.startswith("/") else f"/{cam}/color/image_raw"
    out = sys.argv[2] if len(sys.argv) > 2 else f"{cam.strip('/').split('/')[0]}.png"
    rclpy.init()
    node = rclpy.create_node("cam_snap")
    got: list = []
    node.create_subscription(Image, topic, lambda m: got.append(m), 1)
    while not got:
        rclpy.spin_once(node, timeout_sec=1.0)
    msg = got[0]
    if "FC" in msg.encoding or "16UC" in msg.encoding:  # depth image
        import numpy as np
        depth = CvBridge().imgmsg_to_cv2(msg, desired_encoding="passthrough")
        np.save(out.rsplit(".", 1)[0] + ".npy", depth)  # raw meters
        finite = depth[np.isfinite(depth)]
        lo, hi = (finite.min(), finite.max()) if finite.size else (0.0, 1.0)
        cv2.imwrite(out, ((depth - lo) / max(hi - lo, 1e-6) * 255).clip(0, 255)
                    .astype("uint8"))
        print(f"{out} (visualization; raw meters in .npy)")
    else:
        cv2.imwrite(out, CvBridge().imgmsg_to_cv2(msg, desired_encoding="bgr8"))
        print(out)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == "__main__":
    main()
```

#### `tools/perception/px2world.py`

```python
#!/usr/bin/env python3
"""Convert one image pixel to world coordinates (depth + intrinsics + TF).

Usage: python3 tools/perception/px2world.py <camera> <u> <v>
Prints "x y z" in the world frame for pixel column u, row v of the
camera's CURRENT depth frame. Exits nonzero if the pixel has no valid
depth. Pure geometry; which pixel is worth asking about is your call.
"""
import struct
import sys

import numpy as np
import rclpy
from sensor_msgs.msg import CameraInfo, Image
from tf2_ros import Buffer, TransformListener

def _grab(node, topic, msg_type, timeout=15.0):
    got = {}
    sub = node.create_subscription(msg_type, topic,
                                   lambda m: got.setdefault("m", m), 1)
    end = node.get_clock().now().nanoseconds / 1e9 + timeout
    while "m" not in got and node.get_clock().now().nanoseconds / 1e9 < end:
        rclpy.spin_once(node, timeout_sec=0.2)
    node.destroy_subscription(sub)
    if "m" not in got:
        raise SystemExit(f"no message on {topic} within {timeout}s")
    return got["m"]

def main() -> None:
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    cam, u, v = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    rclpy.init()
    node = rclpy.create_node("px2world")
    tfbuf = Buffer()
    TransformListener(tfbuf, node)

    depth = _grab(node, f"/{cam}/depth/image_raw", Image)
    info = _grab(node, f"/{cam}/color/camera_info", CameraInfo)
    if not (0 <= v < depth.height and 0 <= u < depth.width):
        raise SystemExit(f"pixel ({u},{v}) outside {depth.width}x{depth.height}")
    z = struct.unpack_from("<f", depth.data, (v * depth.width + u) * 4)[0]
    if not np.isfinite(z) or z <= 0:
        raise SystemExit(f"no valid depth at ({u},{v}): {z}")

    fx, fy = info.k[0], info.k[4]
    cx, cy = info.k[2], info.k[5]
    p_cam = np.array([(u - cx) * z / fx, (v - cy) * z / fy, z, 1.0])

    frame = f"{cam}_optical_frame"
    end = node.get_clock().now().nanoseconds / 1e9 + 10.0
    while node.get_clock().now().nanoseconds / 1e9 < end:
        rclpy.spin_once(node, timeout_sec=0.2)
        if tfbuf.can_transform("world", frame, rclpy.time.Time()):
            break
    t = tfbuf.lookup_transform("world", frame, rclpy.time.Time())
    q = t.transform.rotation
    x, y, zz, w = q.x, q.y, q.z, q.w
    R = np.array([
        [1 - 2 * (y * y + zz * zz), 2 * (x * y - zz * w), 2 * (x * zz + y * w)],
        [2 * (x * y + zz * w), 1 - 2 * (x * x + zz * zz), 2 * (y * zz - x * w)],
        [2 * (x * zz - y * w), 2 * (y * zz + x * w), 1 - 2 * (x * x + y * y)],
    ])
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = [t.transform.translation.x, t.transform.translation.y,
                t.transform.translation.z]
    p = T @ p_cam
    print(f"{p[0]:.4f} {p[1]:.4f} {p[2]:.4f}")
    rclpy.shutdown()

if __name__ == "__main__":
    main()
```

#### `tools/action/fjt_send.py`

```python
#!/usr/bin/env python3
"""Send one joint-space trajectory goal and wait for the result.

Usage: python3 tools/action/fjt_send.py <p1,p2,...,pN> <seconds>
Joint names and action port come from machine.yaml (kind
joint_trajectory); N must match that entry's joint count.
"""
import sys
from pathlib import Path

import rclpy
import yaml
from builtin_interfaces.msg import Duration
from control_msgs.action import FollowJointTrajectory
from rclpy.action import ActionClient
from trajectory_msgs.msg import JointTrajectoryPoint

def manifest_entry() -> dict:
    root = Path(__file__).resolve().parents[2]
    m = yaml.safe_load((root / "machine.yaml").read_text())
    return next(a for a in m["actuators"] if a["kind"] == "joint_trajectory")

def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    entry = manifest_entry()
    joints, action = entry["joints"], entry["port"]
    positions = [float(x) for x in sys.argv[1].split(",")]
    seconds = float(sys.argv[2])
    if len(positions) != len(joints):
        raise SystemExit(f"need {len(joints)} positions ({joints}), "
                         f"got {len(positions)}")
    rclpy.init()
    node = rclpy.create_node("fjt_send")
    client = ActionClient(node, FollowJointTrajectory, action)
    if not client.wait_for_server(timeout_sec=10.0):
        raise SystemExit(f"no action server at {action}")
    goal = FollowJointTrajectory.Goal()
    goal.trajectory.joint_names = joints
    pt = JointTrajectoryPoint(positions=positions)
    pt.time_from_start = Duration(sec=int(seconds),
                                  nanosec=int((seconds % 1) * 1e9))
    goal.trajectory.points = [pt]
    send = client.send_goal_async(goal)
    rclpy.spin_until_future_complete(node, send)
    result = send.result().get_result_async()
    rclpy.spin_until_future_complete(node, result)
    code = result.result().result.error_code
    print(f"done error_code={code}" + ("" if code == 0 else " (nonzero = tracking problem)"))
    node.destroy_node()
    rclpy.shutdown()

if __name__ == "__main__":
    main()
```

#### `tools/action/gripper_cmd.py`

```python
#!/usr/bin/env python3
"""Open/close the gripper to a target width and wait for the result.

Usage: python3 tools/action/gripper_cmd.py <width_m>
width_m is the desired PER-FINGER position (machine.yaml gripper:
open_m..closed_m). Command a target width, not 0: driving to 0 against
an object keeps squeezing it. Absent from the manifest = this machine
has no gripper.
"""
import sys
from pathlib import Path

import rclpy
import yaml
from control_msgs.action import GripperCommand
from rclpy.action import ActionClient

def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    width = float(sys.argv[1])
    root = Path(__file__).resolve().parents[2]
    m = yaml.safe_load((root / "machine.yaml").read_text())
    entry = next((a for a in m["actuators"] if a["kind"] == "gripper"), None)
    if entry is None:
        raise SystemExit("this machine has no gripper (see machine.yaml)")
    rclpy.init()
    node = rclpy.create_node("gripper_cmd")
    client = ActionClient(node, GripperCommand, entry["port"])
    if not client.wait_for_server(timeout_sec=10.0):
        raise SystemExit(f"no action server at {entry['port']}")
    goal = GripperCommand.Goal()
    goal.command.position = width
    goal.command.max_effort = float(entry.get("max_effort", 30.0))
    fut = client.send_goal_async(goal)
    rclpy.spin_until_future_complete(node, fut, timeout_sec=30)
    handle = fut.result()
    res_fut = handle.get_result_async()
    rclpy.spin_until_future_complete(node, res_fut, timeout_sec=120)
    res = res_fut.result().result
    print(f"reached_goal={res.reached_goal} stalled={res.stalled}")
    rclpy.shutdown()

if __name__ == "__main__":
    main()
```

#### `tools/action/ik_move.py`

```python
#!/usr/bin/env python3
"""Move the hand to a world-frame pose: IK -> one trajectory -> done.

Usage: python3 tools/action/ik_move.py <x> <y> <z> <qx> <qy> <qz> <qw> \
           [seconds=4] [--at tcp|hand]
Pose is where the HAND frame goes; --at tcp aims the fingertip point
instead (offset from machine.yaml gripper.tcp_offset_m along hand -Z...
+Z; the offset is applied along the hand's approach axis). IK failures
exit loudly with the MoveIt error code; no solution means NO MOTION
happened. Approach direction, grasp logic, verification stay yours.
"""
import sys
from pathlib import Path

import numpy as np
import rclpy
import yaml
from moveit_msgs.srv import GetPositionIK
from sensor_msgs.msg import JointState

def manifest() -> dict:
    root = Path(__file__).resolve().parents[2]
    return yaml.safe_load((root / "machine.yaml").read_text())

def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if len(args) not in (7, 8):
        raise SystemExit(__doc__)
    x, y, z, qx, qy, qz, qw = map(float, args[:7])
    seconds = float(args[7]) if len(args) == 8 else 4.0
    at_tcp = "--at" in sys.argv and "tcp" in sys.argv

    m = manifest()
    traj_entry = next(a for a in m["actuators"]
                      if a["kind"] == "joint_trajectory")
    planning = m.get("planning", {})
    if at_tcp:
        off = float(m.get("hand", {}).get("tcp_offset_m", 0.0))
        # shift the target back along the hand's approach (+Z of the
        # hand frame, expressed in world via the quaternion)
        R = _quat_to_R(qx, qy, qz, qw)
        x, y, z = np.array([x, y, z]) - off * R[:, 2]

    rclpy.init()
    node = rclpy.create_node("ik_move")
    js = {}
    node.create_subscription(JointState, "/joint_states",
                             lambda msg: js.setdefault("m", msg), 1)
    end = node.get_clock().now().nanoseconds / 1e9 + 10
    while "m" not in js and node.get_clock().now().nanoseconds / 1e9 < end:
        rclpy.spin_once(node, timeout_sec=0.2)
    if "m" not in js:
        raise SystemExit("no /joint_states")

    cli = node.create_client(GetPositionIK, planning.get("ik_service",
                                                         "/compute_ik"))
    if not cli.wait_for_service(timeout_sec=10):
        raise SystemExit("IK service unavailable")
    req = GetPositionIK.Request()
    req.ik_request.group_name = planning.get("group", "panda_arm")
    # machine fact: leave frame_id empty; poses are interpreted in the
    # planner's model frame (the arm base), see machine.yaml planning
    req.ik_request.pose_stamped.header.frame_id = ""
    p = req.ik_request.pose_stamped.pose
    p.position.x, p.position.y, p.position.z = x, y, z
    p.orientation.x, p.orientation.y = qx, qy
    p.orientation.z, p.orientation.w = qz, qw
    # seed with ARM joints only: a full /joint_states (finger joints
    # included) can hang move_group's IK service indefinitely
    seed = JointState()
    arm = set(traj_entry["joints"])
    for n_, p_ in zip(js["m"].name, js["m"].position):
        if n_ in arm:
            seed.name.append(n_)
            seed.position.append(p_)
    req.ik_request.robot_state.joint_state = seed
    fut = cli.call_async(req)
    rclpy.spin_until_future_complete(node, fut, timeout_sec=60)
    res = fut.result()
    if res is None:
        raise SystemExit("IK service did not answer within 60s; no motion "
                         "sent (service load, not necessarily unreachable)")
    if res.error_code.val != 1:
        raise SystemExit(f"IK FAILED (error_code={res.error_code.val}) "
                         "; no motion sent")

    sol = dict(zip(res.solution.joint_state.name,
                   res.solution.joint_state.position))
    joints = traj_entry["joints"]
    positions = ",".join(f"{sol[j]:.6f}" for j in joints)
    rclpy.shutdown()
    # execute through the standard trajectory tool (same act path you
    # would use by hand)
    import subprocess
    r = subprocess.run([sys.executable,
                        str(Path(__file__).parent / "fjt_send.py"),
                        positions, str(seconds)])
    sys.exit(r.returncode)

def _quat_to_R(x, y, z, w):
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])

if __name__ == "__main__":
    main()
```

#### `tools/action/base_goto.py`

```python
#!/usr/bin/env python3
"""Drive the mobile base to a world pose, closed-loop on odometry.

Usage: python3 tools/action/base_goto.py <x> <y> [yaw_rad] \
           [--tol 0.05] [--yaw-tol 0.1]
Streams velocity bursts, re-reads /odom between bursts, corrects.
Exits 0 at the target; exits 3 on stall, printing the LAST POSE as a
fact ("stalled at x y yaw"); why it stalled is yours to find out.
Absent base_twist in the manifest = this machine's base is fixed.
"""
import math
import sys
from pathlib import Path

import rclpy
import yaml
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry

def _pose(msg):
    p, q = msg.pose.pose.position, msg.pose.pose.orientation
    yaw = math.atan2(2 * (q.w * q.z + q.x * q.y),
                     1 - 2 * (q.y * q.y + q.z * q.z))
    return p.x, p.y, yaw

def _read_odom(node, odom, timeout=10.0):
    got = {}
    sub = node.create_subscription(Odometry, odom,
                                   lambda m: got.setdefault("m", m), 1)
    end = node.get_clock().now().nanoseconds / 1e9 + timeout
    while "m" not in got and node.get_clock().now().nanoseconds / 1e9 < end:
        rclpy.spin_once(node, timeout_sec=0.2)
    node.destroy_subscription(sub)
    if "m" not in got:
        raise SystemExit(f"no odometry on {odom}")
    return _pose(got["m"])

def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if len(args) not in (2, 3):
        raise SystemExit(__doc__)
    gx, gy = float(args[0]), float(args[1])
    gyaw = float(args[2]) if len(args) == 3 else None
    tol = float(sys.argv[sys.argv.index("--tol") + 1]) \
        if "--tol" in sys.argv else 0.05
    ytol = float(sys.argv[sys.argv.index("--yaw-tol") + 1]) \
        if "--yaw-tol" in sys.argv else 0.10

    root = Path(__file__).resolve().parents[2]
    m = yaml.safe_load((root / "machine.yaml").read_text())
    base = next((a for a in m["actuators"] if a["kind"] == "base_twist"), None)
    odom_entry = next((s for s in m["sensors"] if s["kind"] == "odometry"), None)
    if base is None or odom_entry is None:
        raise SystemExit("this machine has no mobile base (see machine.yaml)")

    rclpy.init()
    node = rclpy.create_node("base_goto")
    pub = node.create_publisher(Twist, base["port"], 10)
    latest = {}
    node.create_subscription(Odometry, odom_entry["port"],
                             lambda m: latest.update(p=_pose(m)), 10)
    end = node.get_clock().now().nanoseconds / 1e9 + 15
    while "p" not in latest and node.get_clock().now().nanoseconds / 1e9 < end:
        rclpy.spin_once(node, timeout_sec=0.2)
    if "p" not in latest:
        raise SystemExit(f"no odometry on {odom_entry['port']}")

    # Continuous stream, passive odometry: pauses reset the base's
    # velocity ramp, so publish steadily and let the same spin loop
    # deliver odometry updates on the side.
    no_progress = 0
    last_err = None
    for i in range(20000):
        x, y, yaw = latest["p"]
        dx, dy = gx - x, gy - y
        dist = math.hypot(dx, dy)
        dyaw = 0.0
        if gyaw is not None:
            dyaw = math.atan2(math.sin(gyaw - yaw), math.cos(gyaw - yaw))
        if dist < tol and abs(dyaw) < ytol:
            print(f"arrived at {x:.3f} {y:.3f} {yaw:.3f}")
            rclpy.shutdown()
            return
        bvx = math.cos(-yaw) * dx - math.sin(-yaw) * dy
        bvy = math.sin(-yaw) * dx + math.cos(-yaw) * dy
        n = max(dist, 1e-6)
        t = Twist()
        t.linear.x = bvx / n
        t.linear.y = bvy / n
        t.angular.z = max(-1.0, min(1.0, dyaw * 2))
        pub.publish(t)
        rclpy.spin_once(node, timeout_sec=0.03)
        if i % 100 == 99:  # progress check every ~100 ticks
            err = dist + abs(dyaw)
            if last_err is not None and err > last_err - 5e-3:
                no_progress += 1
                if no_progress >= 5:
                    print(f"stalled at {x:.3f} {y:.3f} {yaw:.3f} "
                          f"(remaining {dist:.3f} m, {dyaw:.2f} rad)")
                    rclpy.shutdown()
                    sys.exit(3)
            else:
                no_progress = 0
            last_err = err
    print("cycle budget exhausted before arrival")
    rclpy.shutdown()
    sys.exit(4)

if __name__ == "__main__":
    main()
```

## 附录 I. 智能体编写的程序

以下程序逐字摘录自 Claude Code 与 Opus 5 的主线回合；仅省略了导入语句与重复代码块（以 `...` 标记）。它们正是支撑表 2 和表 3 统计数字的典型代码。

### I.1 CaP-Bench Nut

**感知：按高度分割深度数组并反投影（CaP-Bench Nut）。** 智能体将俯视深度话题保存为数组，按距桌面高度进行阈值分割，并利用从 `camera_info` 话题读取的相机内参将每个连通域转换为世界坐标。

```python
d = np.load("bird_depth.npy")          # depth in meters, from cam_snap.py
f = 579.4112549695428                  # focal length, from /birdview/color/camera_info
zw = 2.0 - d                           # height above the floor (camera at z = 2.0)
mask = ((zw > 0.825) & (zw < 1.3)).astype(np.uint8)
n, lab, stats, cent = cv2.connectedComponentsWithStats(mask, 8)
for i in range(1, n):
    if stats[i, 4] < 50: continue
    ys, xs = np.where(lab == i)
    zz = zw[ys, xs]
    wx = (ys - 240) * d[ys, xs] / f; wy = (xs - 320) * d[ys, xs] / f
    print(f"comp{i} area={stats[i,4]} zmax={zz.max():.4f} zmin={zz.min():.4f}")
    print(f"   world x[{wx.min():.4f},{wx.max():.4f}] y[{wy.min():.4f},{wy.max():.4f}]"
          f" centroid=({wx.mean():.4f},{wy.mean():.4f})")
```

**感知：从第二个相机交叉验证（同一回合）。** 在移动之前，智能体使用从坐标变换树读取的相机位姿，将斜视相机的深度图变换到世界坐标系并重复测量。

```python
d = np.load("ag_depth.npy"); f = 579.4112549695428
# agentview optical frame: world pos (0.5,0,1.35) quat (0.6531,0.6531,-0.2710,-0.2710)
q = np.array([0.6531, 0.6531, -0.2710, -0.2710]); q = q / np.linalg.norm(q)
x, y, z, w = q
R = np.array([[1-2*(y*y+z*z), 2*(x*y-z*w),   2*(x*z+y*w)],
              [2*(x*y+z*w),   1-2*(x*x+z*z), 2*(y*z-x*w)],
              [2*(x*z-y*w),   2*(y*z+x*w),   1-2*(x*x+y*y)]])
t = np.array([0.5, 0.0, 1.35])
H, W = d.shape
u, v = np.meshgrid(np.arange(W), np.arange(H))
Z = d.astype(np.float64)
P = np.stack([(u-320)*Z/f, (v-240)*Z/f, Z], -1)   # camera frame
Wd = P @ R.T + t                                  # world frame
...
blob((zz > 0.94) & (zz < 0.96), "PEGTOP")
blob((zz > 0.834) & (zz < 0.846), "NUTTOP")
```

**感知：裁剪并标注相机图像供视觉检视（同一回合）。** 为读取螺母朝向与手柄宽度，智能体裁剪俯视图像、放大并绘制带坐标标签的像素网格，随后用自身视觉能力读取结果。

```python
img = cv2.imread("snap_birdview.png")
c = img[130:235, 335:445]
c = cv2.resize(c, None, fx=6, fy=6, interpolation=cv2.INTER_NEAREST)
# draw grid every 10 original px
for i in range(0, 111, 10):
    cv2.line(c, (i*6, 0), (i*6, c.shape[0]), (0, 0, 255), 1)
    cv2.putText(c, str(335 + i), (i*6 + 2, 12), 0, 0.35, (0, 0, 255), 1)
for j in range(0, 106, 10):
    cv2.line(c, (0, j*6), (c.shape[1], j*6), (0, 255, 0), 1)
    cv2.putText(c, str(130 + j), (2, j*6 - 2), 0, 0.35, (0, 255, 0), 1)
cv2.imwrite("nut_zoom.png", c)
```

**操作：分段监测插装（CaP-Bench Nut）。** 插装由一系列短关节轨迹段构成；每段结束后程序读取力-力矩与指间距，若规划路径低于根据机械臂连杆高度计算出的下界则立即中止。

```python
def go(name, zt, secs, prev, phi=PHI):
    tw = (XY[0], XY[1], zt)
    qs = plan.solve(tw, phi, seeds(prev, tw))       # own IK search
    if qs is None:
        raise SystemExit("IK FAIL " + name)
    mz, t = plan.path_min_z(prev, qs)
    floor = min(plan.link_zs(prev) + plan.link_zs(qs)) - 0.004
    if mz < floor:
        raise SystemExit("PATH minz %.3f floor %.3f %s" % (mz, floor, name))
    code = r.goto_q(qs, secs)                        # FollowJointTrajectory
    act = np.array(r.arm_q())
    pa, _ = kin.fk_tcp(act)
    w = r.wrench()                                   # external wrench topic
    print(f"{name} z={zt:.3f} code={code} tcp={np.round(pa+rc.BASE_IN_WORLD,4)} "
          f"gap={r.finger_gap():.5f} F={np.round(w[:3],2)} T={np.round(w[3:],3)}")
    return act

for z, s in [(0.99, 1.5), (0.965, 1.0), (0.945, 1.0), (0.92, 1.0),
             (0.89, 1.0), (0.86, 1.0), (0.833, 1.0)]:
    q = go("descend", z, s, q)
```

### I.2 LIBERO-PRO Drawer

**操作：客户端库（LIBERO-PRO，打开抽屉并将奶油奶酪放入其中）。** 智能体在一个模块中一次性封装机器人的原生接口（逆运动学服务、轨迹与夹爪动作、关节状态订阅和速度流），随后在每个步骤程序中导入使用。

```python
class Rig:
    def __init__(self):
        rclpy.init()
        self.node = rclpy.create_node("rig")
        self._js = {}
        self.node.create_subscription(JointState, "/joint_states", self._on_js, 10)
        self.ik = self.node.create_client(GetPositionIK, "/compute_ik")
        self.fk = self.node.create_client(GetPositionFK, "/compute_fk")
        self.traj = ActionClient(self.node, FollowJointTrajectory, TRAJ["port"])
        self.grip = ActionClient(self.node, GripperCommand, GRIP["port"])
        self.twist_pub = self.node.create_publisher(TwistStamped, TWIST["port"], 10)
        ...
    def servo(self, lin, ticks=20, rate_hz=20.0):
        """Stream a world/base-frame twist (m/s) for `ticks` messages."""
        msg = TwistStamped()
        msg.header.frame_id = TWIST["frame"]
        msg.twist.linear.x, msg.twist.linear.y, msg.twist.linear.z = (
            float(lin[0]), float(lin[1]), float(lin[2]))
        for _ in range(ticks):
            msg.header.stamp = self.node.get_clock().now().to_msg()
            self.twist_pub.publish(msg)
            rclpy.spin_once(self.node, timeout_sec=1.0 / rate_hz)
```

**操作：带反馈逼近手柄（同一回合）。** 首次抓取空抓后，智能体将逼近改写为基于测量偏差的比例伺服，并使用指间距作为抓取成功的证据。

```python
"""Reopen, drive the fingers the rest of the way onto the bar, close.

First attempt stopped with the fingertips at y=-0.1354, still 4 mm in
front of the bar's front surface (-0.1392), so the fingers closed on air
(gap 0.0019). Push to y=-0.1545 this time and keep servoing until the
error is actually gone.
"""
GRASP = np.array([0.0365, -0.1545, 1.0880])
r = Rig()
print("open ->", round(r.gripper(0.04), 4))
for i in range(25):
    p, _ = r.tcp_pose()
    dy = GRASP[1] - p[1]
    dz = GRASP[2] - p[2]
    print(f"  {i} tcp {np.round(p, 4)} dy {dy:+.4f}")
    if abs(dy) < 0.0025:
        break
    r.servo([0.0, np.clip(dy * 5, -0.05, 0.05), np.clip(dz * 5, -0.02, 0.02)], ticks=20)
gap = r.gripper(0.0)
print("closed -> gap", round(gap, 5))
print("grasp evidence: gap > closed_m(0.0) means something is held")
```

**操作：带保护条件拉出抽屉（同一回合）。**

```python
"""Pull the grasped top drawer open along +y, watching the grip."""
PULL_TO = -0.020  # world y for the fingertips; ~0.14 m of travel
r = Rig()
p0, _ = r.tcp_pose()
for i in range(20):
    p, _ = r.tcp_pose()
    gap = r.finger_gap()
    if gap < 0.008:
        print("  GRIP LOST (gap collapsed)"); break
    if p[1] >= PULL_TO:
        print("  reached pull target"); break
    r.servo([0.0, 0.05, 0.0], ticks=20)
    q, _ = r.tcp_pose()
    print(f"  {i} tcp {np.round(q, 4)} gap {r.finger_gap():.5f} moved {q[1]-p[1]:+.4f}")
    if abs(q[1] - p[1]) < 0.001:
        print("  stalled -- drawer at its travel limit or arm blocked"); break
p, _ = r.tcp_pose()
print("end", np.round(p, 4), "total pull", round(p[1] - p0[1], 4))
```

### I.3 CaP-Bench Wipe

**感知：将颜色掩码射线投射至桌面平面（CaP-Bench Wipe）。** 棕色掩码的每个连通域从相机中心投射到桌面平面；只有至少十分之九落在桌面上的区域才计为污渍，命中点被栅格化为 5 mm 网格并在三个相机之间求交。

```python
grid = np.zeros((len(GX), len(GY)), dtype=bool)
n_lab, lab = cv2.connectedComponents(mask)
for i in range(1, n_lab):
    vs, us = np.nonzero(lab == i)
    if len(us) < 30: continue
    dirs = (R @ np.vstack([(us - cx) / fx, (vs - cy) / fy, np.ones(len(us))])).T
    s = (Z0 - C[2]) / dirs[:, 2]          # ray length to the table plane
    good = s > 0
    P = C + dirs[good] * s[good, None]
    on = ((P[:, 0] > TAB[0]) & (P[:, 0] < TAB[1]) & (P[:, 1] > TAB[2]) & (P[:, 1] < TAB[3]))
    # a blob is spill only if essentially ALL of it lands on the table
    if on.mean() < 0.9: continue
    P = P[on]
    ix = np.clip(((P[:, 0] - TAB[0]) / CELL).astype(int), 0, len(GX) - 1)
    iy = np.clip(((P[:, 1] - TAB[2]) / CELL).astype(int), 0, len(GY) - 1)
    grid[ix, iy] = True
```

### I.4 CaP-Bench Restack

**操作：力保护下降（CaP-Bench Restack）。**

```python
def guarded_down(self, xy, z_start, z_floor, step=0.002, fthresh=1.5, yaw=YAW, label="guarded"):
    """Creep down in `step` increments, stopping at the first real change
    in the wrist wrench.  Returns (contact_z, contacted)."""
    f0 = self.force()
    seed = self.a.arm_joints()
    z = z_start
    while z > z_floor + 1e-9:
        z = max(z - step, z_floor)
        seed = self.ik_tcp(xy, z, yaw, seed)
        self.a.send_traj([(seed, 0.35)], "")
        t = self.tcp()
        df = self.force() - f0
        n = np.linalg.norm(df)
        print(f"    z={t[2]:.4f} dF={np.round(df, 2)} |dF|={n:.2f}", flush=True)
        if n > fthresh:
            print(f"  {label}: CONTACT at z={t[2]:.4f} (|dF|={n:.2f})", flush=True)
            return t[2], True
```

### I.5 CaP-Bench Two-Arm Lift

**操作：双臂同步移动（CaP-Bench two-arm lift）。** 在等待任意一臂的执行结果之前，先同时发送双臂的轨迹目标。

```python
def move_both(self, traj, label=""):
    """traj: {arm: (list_of_q, list_of_times)}; both arms execute concurrently."""
    handles = {}
    for arm, (qs, ts) in traj.items():
        f = self.fjt[arm].send_goal_async(self._goal(arm, qs, ts))
        rclpy.spin_until_future_complete(self.node, f)
        gh = f.result()
        if not gh.accepted:
            raise SystemExit(f"{arm}: goal rejected")
        handles[arm] = gh.get_result_async()
    codes = {}
    for arm, fut in handles.items():
        rclpy.spin_until_future_complete(self.node, fut)
        codes[arm] = fut.result().result.error_code
    print(f"[move {label}] error_codes={codes}", flush=True)
    self.refresh()
    return codes
```

### I.6 CaP-Bench Handover

**操作：调平下垂的手柄（CaP-Bench handover）。** 交接后锤子发生下垂；智能体从手柄顶面测量俯仰角，反向旋转手腕，并重新求解逆运动学以使手柄中心落在目标高度。

```python
pitch, mid, R = measure(r)
T = r.hand_world("right")
p_h = T[:3, :3].T @ (mid - T[:3, 3])          # handle midpoint in the hand frame
dR = Rx(-pitch)
R_new = dR @ T[:3, :3]
off = R_new @ p_h
origin = np.array([mid[0], mid[1], Z_TARGET]) - off
q = r.solve("right", origin, R_new, seed=r.q("right"), other_q=r.q("left"),
            table_z=0.845, grasp_contact=True)
dq = np.abs(q - r.q("right")).max()
print(f"== levelling, dq_max={dq:.3f}")
r.send_q("right", q, float(np.clip(2.5 + dq * 2.5, 2.5, 7.0)))
```
