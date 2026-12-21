# $\pi_1$：面向长程推理与灵巧控制的动作原生预训练

**Physical Intelligence**

> **摘要：** 我们提出了 $\pi_1$，这是一种将感知、具身推理以及连续动作与视频生成融为一体的动作原生（action-native）多模态模型。我们并非从预训练的视觉 - 语言模型出发，而是将预训练的纯语言模型与我们自研的视觉编码器配对，并对视觉与动作进行联合训练，以获得更优的动作表征。这使得 $\pi_1$ 能够在多个抽象层级上进行推理——从解析详尽的提示词、规划子任务，到对底层运动进行推理。作为视觉 - 语言模型，$\pi_1$ 展现出卓越的视觉理解与推理能力，尤其在视觉定位（grounding）与空间任务方面表现突出。作为机器人策略，$\pi_1$ 能够执行涵盖不同时间跨度的广泛任务，包括制作整道菜肴、根据用户偏好收纳衣物、拆袋整理杂货、组装线束以及校准意式浓缩咖啡萃取。定量实验表明，在基于详尽复杂提示词的此类复杂长程任务中，$\pi_1$ 维持自主执行的时长远超以往模型。

**日期：** 2026 年 12 月 · **博客：** <https://pi.website/pi1>

---

## 1 引言

![图 1](images/figure_01.png)

**图 1：** 我们测量了 $\pi_1$ 与先前模型的吞吐率及物理任务时程（physical task horizon），以评估各模型能够自主完成的任务时长。$\pi_1$ 显著拓展了物理自主性可达到的时间跨度。关于 $\pi_1$ 能够执行的长程任务示例，请参见图 2 和图 10。

机器人模型在执行具有挑战性的单项技能方面正变得愈发强大，例如叠衬衫、削蔬菜皮、划火柴，甚至操控挖掘机。然而，若要让机器人基础模型具备广泛的实用价值，它们必须能够组合各项独立技能以解决跨度不断增长的长程任务，例如打扫整套公寓、准备晚餐，或按照精密技术规范制造电子产品。此类任务要求模型超越单纯的灵巧操作能力，还必须能够遵循复杂的提示词、进行常识推理、开展长程规划，并能从错误中智能地恢复。推理不仅对于决定“下一步做什么”至关重要，对于决定“具体怎么做”也同样关键：例如在哪里抓取大件物体、如何解开卡住的衣褶，或者何时在伸手够取前先调整自身位置。常识知识可以从图像、文本和视频等多种数据源中学习，但要将这些知识落地到灵巧的机器人控制中，则需要理解物理交互。大多数机器人模型在结合常识知识与机器人交互数据时，要么使用机器人动作对现有的视觉 - 语言模型进行微调，要么将模型完全拆分为“高层”与“底层”模块。然而，这种将视觉 - 语言模型事后适配（post-hoc adaptation）到机器人控制的做法，是否足以实现常识推理与灵巧操作的紧密融合，目前仍不明确。在本文中，我们提出了 $\pi_1$——一种采用动作原生预训练的多模态模型。该模型以纯文本语言模型为起点，在单次预训练过程中联合学习视觉与动作，并将其锚定在语言之上。机器人动作数据被作为一等公民模态（first-class modality）对待，从而使 $\pi_1$ 能够将常识知识与灵巧控制紧密结合，进而胜任复杂的长程任务。

![图 2](images/figure_02.png)

**图 2：** $\pi_1$ 将常识推理与高灵巧度的机器人控制相结合，以解决诸如组装电子元件或按未见过的食谱烹饪等复杂的长程任务。$\pi_1$ 将语言推理与机器人控制交织在一起，以处理复杂的任务提示词、将长程任务分解为子任务，并在执行过程中对突发失败做出智能反应。

动作原生预训练旨在将语义理解与物理锚定（physical grounding）融为一体。$\pi_1$ 没有将理解、高层规划和底层动作生成视为彼此独立的模块，而是将这些能力整合进单一模型之中。它可以作为一个通用能力出色的视觉 - 语言模型使用，并具备尤为强大的物理锚定与空间感知能力。在这方面，即便与参数量高出数个数量级的最先进多模态大语言模型（LLM）相比，它也极具竞争力。在预训练期间，$\pi_1$ 在统一的生成专家（generation expert）中对连续动作与未来视频预测进行联合建模，在不增加推理阶段计算开销的前提下，为接触与场景动力学提供了密集的监督信号。同时，它还通过附加的价值专家（value expert）估计动作优势（action advantages），从而将强化学习直接整合进预训练流程中。这些改进使 $\pi_1$ 能够解析复杂详尽的提示词、对子任务制定高层规划、持续追踪世界状态、对底层运动进行推理，并有效地从次优示范数据与自主执行轨迹（autonomous rollouts）中学习。

尽管先前的机器人基础模型也曾引入推理机制，但它们通常仅生成子任务层级的指令，而将物理运动与动作生成完全交由底层策略处理 [1–3]。在 $\pi_1$ 中，推理一直延伸至运动本身，因此模型的常识知识不仅能决定执行哪个子任务，还能塑造执行该子任务的具体动作方式——例如以箱子边缘为支点将其翻转立起，而不是直接强行抓取。从任务级规划到运动级推理，直到底层动作块（action chunks），$\pi_1$ 将动作生成分解为多个抽象层级；这种多层级抽象还使 $\pi_1$ 能够更好地从多种数据源中汲取知识，例如与来自第一视角人类数据的运动级推理轨迹进行联合训练（co-training）[4]。在推理阶段，$\pi_1$ 同时在多个层级上进行推理：越底层的思考过程运行频率越高，同时各思考过程之间尽可能共享计算。

因此，$\pi_1$ 在理解世界与作用于世界两方面均表现出色。它能够根据详尽的用户指令执行种类繁多的复杂长程任务，将精准灵巧的运动与精细的推理规划融为一体。我们在图 2 中展示了 $\pi_1$ 能够完成的复杂任务示例：在未见过的厨房中烹饪一道完整的全新食谱、经过多轮研磨度微调来校准意式浓缩咖啡萃取、组装复杂的电子元件，以及按规格要求将零件清点打包成套。

为了定量评估各代模型在长程物理自主性上的提升，我们在未见过的环境中，基于一套广泛且由程序化生成的开放世界任务对模型进行了评估——从拾取与放置物体等简单的短程任务，一直到打扫整个房间等复杂任务。我们借鉴了评估编程智能体任务跨度的 METR 时间跨度研究（METR Time Horizon study）[5]，采用任务进度的 50% 阈值 [6] 来衡量给定机器人策略的物理任务时程。在评估中，我们发现近几代模型的物理自主性时程呈现出快速增长（图 1），其中 $\pi_1$ 显著拓展了其所能应对的任务长度。

## 2 相关工作

**通用机器人策略。** 在多样化任务轨迹上训练的策略能够执行广泛的操作任务 [7–14]，泛化至陌生的任务与环境 [3, 15–19]，并仅需极少微调即可适配新的具身形态 [14, 17, 20–23]。这些模型已被证明能够胜任制作意式浓缩咖啡和叠衣服等灵巧任务 [6, 9, 18, 19, 24]，部分模型还展示了向此前未见过的具身形态进行零样本迁移的能力 [25–27]。将大语言模型或视觉 - 语言模型引入机器人控制的现有工作大致可分为三类。最常见的是视觉 - 语言 - 动作（VLA）模型，即将接收视觉输入的语言模型骨干网络训练为输出机器人动作。动作既可以离散化为词元（token）由骨干网络直接预测 [15–17, 28, 29]，也可以通过附加连续扩散或流匹配（flow matching）动作专家来生成 [3, 9, 24, 30–34]。第二类模型以视频扩散骨干网络为起点，将动作视为与未来视频帧一同去噪的附加模态，其中语言通常通过继承自视频模型 [37–46] 的冻结文本编码器 [35, 36] 输入。第三类方法利用大型预训练视觉 - 语言模型通过显式接口控制机器人。早期系统生成用于组合感知与控制原语的程序 [47–49]；近期系统 [50–54] 则可以根据物理反馈修改可执行程序 [55, 56]，指定关键点或价值图等空间目标并由规划器转化为运动 [57–59]，或者直接指挥学习得到的操作策略 [60–62]。与我们工作最为相关的是直接输出末端执行器目标位姿的 VLM [55, 63]，这表明单一模型即可编码对高层规划与底层控制均大有裨益的知识。

**动作原生预训练。** 大多数 VLA 构建在现成的 VLM 之上，通过引入动作数据进行特定任务微调 [9, 17, 31]，或在机器人数据、网络视频及其他数据源上进行联合训练 [3, 15, 32, 64–66]。我们将另一种范式称为动作原生预训练（action-native pre-training）：从零开始或从纯文本大语言模型出发，在单次预训练运行中联合学习视觉与动作。FAR-1 [67] 从零训练了一个以离散动作为辅助模态的 62B 全模态（any-to-any）模型，但将其作为机器人策略基座模型的实际效用留作了未来工作。在本文中，我们从纯语言基座模型出发，原生预训练视觉感知、视频预测与动作预测，并在多样化的真实机器人任务上对所得模型进行了全面深入的评估。

**长程机器人控制。** 语言模型中思维链（chain-of-thought）推理 [68, 69] 与测试时计算（test-time computation）[70–73] 的进展，启发了研究者开发在行动前先对场景、子任务或预期运动进行推理的机器人策略 [1, 3, 61, 62, 74–76]。Embodied CoT [1] 发现训练策略在行动前进行推理能够提升泛化能力；而 EgoLAP [4] 则在单个运动层级上使用具身锚定推理来描述如何移动以及该运动为何能产生预期的物理效果。$\pi_1$ 被训练为直接生成任务级与运动级推理，从而实现更加可控的动作生成。

在长时间尺度上，相对于当前观测而言，机器人操作往往具有高度的非马尔可夫性（non-Markovian）[77–81]，需要随着回合推进不断累积上下文。多尺度记忆机制能够在长序列中保留与任务相关的信息 [82]，而闭环规划则能分析动作产生的影响以修正或规划子任务 [83, 84]。==🟠我们在 MEM [82] 的基础上进行了扩展，新增了一份基于文本的子任务与相关物体档案（dossier）。我们发现，这一设计大幅拓展了 $\pi_1$ 能够处理的任务时间跨度。==

**预训练中的强化学习。** 在 VLA 兴起之前，离线强化学习（offline RL）已被证明是从多样化、次优的多任务数据集中预训练通用机器人策略与价值函数的有效机制 [85–89]。在 VLA 领域，大多数强化学习研究集中于对模仿预训练策略进行后训练或在线微调，采用的方法包括策略梯度 [90–93]、残差或潜空间强化学习 [94–96]，或离线强化学习微调 [97, 98]；而将强化学习直接融入 VLA 预训练则是近期才涌现的方向。基于奖励条件化与优势条件化的离线强化学习 [99–102]，RECAP [24] 通过将策略条件化于由学习得到的 VLM 价值函数所给出的二值化优势估计，预训练了通用 VLA（$\pi_{0.6}^*$），使其能够从异构示范数据与自主执行轨迹中学习；$\pi_{0.7}$ [6] 同样在预训练中引入了质量、速度与错误元数据作为条件，而 AXIS-Bench [103] 则系统比较了 VLA 预训练期间对质量信号进行加权、过滤与条件化的效果。其他近期方法将强化学习引入预训练的方式还包括：将强化学习作为可扩展的数据引擎以生成多样化的预训练轨迹 [104]、在联合 VLM 训练之前先用强化学习预训练流匹配动作专家 [105]，或者将针对策略与分布评论家（distributional critic）的离线强化学习预训练阶段同大规模在线后训练相耦合 [106]。本文中，我们在这一研究脉络的基础上，将强化学习直接整合进动作原生预训练流水线中，使基座模型能够大规模地从次优数据与自主交互经验中学习。

## 3 $\pi_1$ 模型

![图 3](images/figure_03.png)

**图 3：** $\pi_1$ 模型架构概览。$\pi_1$ 是一种统一了感知、具身推理与连续动作生成的动作原生多模态模型。它接收短时图像观测历史、任务提示词，以及可选的详细元数据与优势条件作为输入；以文本形式对任务和接下来的运动进行推理，并通过生成专家利用流匹配预测连续动作。在训练期间，我们还额外训练 $\pi_1$ 预测离散化动作词元和==🟠未来视频潜变量==，并利用价值专家在线计算训练时的优势值。

$\pi_1$ 是一个多模态基础模型，它读入长度为 $N$ 的交错序列——由语言 $l$、图像/视频 $I$ 以及机器人本体感知状态 $s$ 组成，并预测语言 $l'$、动作 $a'$ 和视频 $I'$：

$$(l', a', I') = \pi((l, s, I)_{1:N}). \tag{1}$$

生成的语言 $l'$ 对应于中间推理过程（详见第 3.5 节），而动作 $a' \in \mathbb{R}^{T \times d}$ 则对应于关节空间或末端执行器空间中的一段 $d$ 维机器人动作块（action chunk）。图 3 展示了 $\pi_1$ 的整体架构概览。

$\pi_1$ 被训练为一个通用能力出色的视觉 - 语言模型，特别强调真实世界的物理锚定与感知能力，同时在训练早期便深度融合了机器人动作数据。因此，我们称之为动作原生视觉 - 语言模型（action-native vision-language model）。由此，与许多先前的 VLA 不同，$\pi_1$ 并非基于现有的 VLM 微调而来。相反，我们以纯语言模型为起点，混合使用互联网数据、第一视角人类视频和机器人数据，在动作预测以及通用视觉 - 语言和纯语言任务上对模型进行联合训练。其视觉编码器完全从零开始训练。我们使用 8B 参数量的 Qwen3 纯语言模型（非多模态版本）作为语言模型的初始化权重 [107]。

$\pi_1$ 的架构由 VLM 骨干网络、生成专家（generation expert）和价值专家（value expert）组成。生成专家与价值专家拥有各自独立的权重，并可以像混合 Transformer（Mixture-of-Transformers）架构 [108] 那样注意力访问 VLM 骨干网络的 KV 缓存。生成专家通过流匹配同时生成动作和未来视频帧：对于动作，流匹配直接在动作空间中进行（与 $\pi_{0.5}$ [3] 方式相同）；==🟠对于视频预测，则在变分自编码器（VAE）的潜空间中进行==。价值专家学习一个分布价值函数（distributional value function），用于计算调节策略的优势值（与 $\pi_{0.6}^*$ [24] 类似），从而使 $\pi_1$ 能够从次优数据中学习并超越纯粹的行为克隆（behavior cloning）。价值、动作和视频生成的训练方案遵循知识隔离（Knowledge Insulation）[30] 机制。

为了将预训练阶段习得的多模态知识应用于实际的机器人操作，$\pi_1$ 在推理阶段采用了多层级推理过程。模型在语义和几何层面对当前场景进行推理，创建并更新规划，融合视觉与文本记忆，随后生成运动级规划。底层动作 $a \in \mathbb{R}^{T \times d}$ 继而基于这一推理过程生成。在运行时，不同层级的推理以不同频率异步执行。

以下各小节将详细介绍 $\pi_1$ 的模型架构与多层级推理过程。

### 3.1 视觉编码器

我们从零开始训练了一个视觉 Transformer（ViT），以同时捕捉语义内容和与机器人相关的特征。该编码器采用 ViT-g/16 架构 [109]，并使用 [NaViT 风格的序列打包（packing）机制](../../../DL_knowlege/LLM相关/NaViT图像序列打包.md) 来处理可变分辨率图像 [110]。大多数 ViT 主要采用图文对比学习与图像描述生成（image captioning）目标进行训练 [111]。我们在使用这两种目标的同时，还引入了以下能够更显式地激发机器人相关视觉特征的训练目标：

- **动作监督：** 同时引入 $\ell_1$ 动作预测损失与动作对比学习目标 [112]。
- **物体定位：** 将物体边界框（bounding box）和关键点预测作为图像描述预测目标的一部分。
- **密集预测：** 训练特定任务预测头，以预测深度、表面法向量和分割掩码。

### 3.2 视觉记忆

$\pi_1$ 在其视觉记忆系统中采用了滑动窗口注意力（sliding-window attention）[113, 114]。在每个时间步，模型关注当前的多视角图像观测以及此前按 1 Hz 采样的 5 帧历史观测，而任务提示词、元数据以及优势条件则在整个回合（episode）中始终保持可见。在推理阶段，每个新观测被追加到滚动缓存中，最旧的观测则被淘汰，因此无论历史长度如何增长，每一步的计算开销都保持恒定。

### 3.3 动作与视频生成专家

与先前工作 [3, 6] 仅在机器人动作上训练生成专家不同，我们从零开始训练生成专家，使其在单个序列内同时预测连续动作块和未来视频潜变量。预测未来视频能够为接触、物体动力学以及任务进度提供密集的监督信号，从而塑造生成专家的内部表征。

在训练期间，动作块 $a$ 与未来视频潜变量 $v_{\text{future}}$（由冻结的视频 VAE [115] 编码）在单次前向传播中通过条件流匹配（conditional flow matching）[116] 进行建模。我们施加了非对称注意力掩码（asymmetric attention mask）：其中 $v_{\text{future}}$ 的带噪视频特征可以关注动作 $a$ 的嵌入表示，但反之则不可。这种顺序保证了动作预测绝不依赖于未来视频词元，因此在推理阶段无需进行视频生成 [42, 64, 65, 117]。我们还应用了知识隔离（Knowledge Insulation）[30]，即训练专家模块关注 VLM 骨干网络的 KV 缓存，但不让专家模块的梯度回传影响骨干网络。

我们发现，为两个预测目标采用解耦的噪声调度（decoupled noise schedules）能够取得最佳性能：动作块使用 $\pi_0$ [9] 定义的 $\beta$ 分布调度，而未来视频预测则采用高度偏向高噪声的调度方案，迫使生成专家根据当前观测与动作去预测场景动力学，而非仅仅润色接近清晰的视频帧，从而提供更优质的联合训练信号。

为了在不引入逐层投影参数开销的前提下对具有不同噪声水平的词元进行条件化，我们在每个 RMSNorm 层应用了一个共享的时间投影以及零初始化的逐层偏置 [115, 118]。我们还使用了以共享时间原点为索引、带有可学习视角嵌入的多视角旋转位置编码（mRoPE）[119]，确保在丢弃某个相机视角或改变动作块长度时，其他词元的位置编码保持不变。最后，为了鼓励带噪视频表征保留丰富的语义结构，我们引入了视频自流（video self-flow）[120] 作为辅助损失。

### 3.4 优势条件化

遵循 $\pi_{0.6}^*$ [24] 的思路，我们将策略条件化于一个由优势函数导出的量，用以表征给定状态下某个动作块的优劣程度。但我们的方法在以下几个方面与 $\pi_{0.6}^*$ 有所不同。首先，我们没有采用二值指示符，而是将优势表示为连续分位数 $q \in [0, 1]$，用于指示在给定情境下某个动作（与其他动作相比）的最优程度。这使得我们能够在 $q \to 1$ 时提取近似最优的行为，而在 $q = 0$ 时退化为标准的行为克隆。其次，我们使用分布时序差分（TD）学习损失同时学习价值函数与 Q 函数，即 $V^{\pi_{\text{ref}}}$ 和 $Q^{\pi_{\text{ref}}}$；其中 Q 函数对于计算动作的分位数值是必不可少的。最后，我们通过附加在同一 VLM 骨干网络上的价值专家，与策略同步学习价值函数。由于分摊了骨干网络的计算成本，这种做法比在独立训练阶段中单独学习价值函数具有更高的计算效率。因此，价值函数也自然地继承了与策略相同的上下文与训练数据配比。

### 3.5 多层级具身推理

为了解决复杂的长程任务，$\pi_1$ 并非直接输出底层动作，而是生成多个层级的中间推理，以追踪任务进度、维护内部状态并规划未来动作。通过仔细审视当前观测、过往任务进度以及任务提示词，推理机制使 $\pi_1$ 能够将复杂任务分解为中间子目标、与陌生物体交互，并运用常识应对未预见的突发事件。这种推理运行在不同的时间尺度上：从规划下一个子任务（例如先把哪件物品放进冰箱），到斟酌接下来几秒钟的操作细节（例如先将扁平物体滑到桌边以便更容易抓取）。先前的机器人策略往往局限于简短的子任务预测推理 [3, 82]，而 $\pi_1$ 的推理与视觉定位预训练使我们能够在推理阶段运用更加深入精密的推理机制。我们将 $\pi_1$ 的推理构建为三个核心要素：记忆、任务级推理和运动级推理（见图 4）。

![图 4](images/figure_04.png)

**图 4：** $\pi_1$ 在推理阶段利用具身锚定推理（grounded reasoning）。推理被组织为任务级推理与运动级推理两个层级，且 $\pi_1$ 在推理阶段能够自适应地选择推理强度，以平衡任务性能与响应速度。

**记忆。** 我们遵循 MEM 的多模态记忆设计 [82]，将短程视觉记忆（见第 3.2 节）与长程文本记忆相结合。我们在 MEM 文本记忆的基础上进行了扩展，引入了：（1）规划部分（plan section），供模型追踪待完成与已完成的子任务；以及（2）文本物体记忆（textual object memory），用于列出任务相关物体及其任务相关状态的摘要（例如 `fridge: both doors closed`）。与 MEM 一样，我们将上一次推理生成的记忆输出作为 $\pi_1$ 的条件输入，并训练模型预测更新后的记忆与规划，同时丢弃任何不再与任务相关的信息。

**任务级推理。** 任务级推理负责追踪机器人在长程任务中所处的阶段，并决定下一步做什么。它首先从任务视角描述当前场景：每个相关物体的位置、所处状态以及每个夹爪所持有的物品。随后，它检查最近一次子任务是否已执行完毕、当前激活的规划步骤是否已完成，并为每项判断援引视觉证据。只要记忆和规划与当前观测不符，它还会对其进行修正。最后，在检查先决条件（例如目标物体是否在可及范围内、是否有空闲夹爪）之后，它选定下一个子任务，并将其确立为一条简短的语言指令。

**运动级推理。** 运动级推理将当前子任务与接下来几秒钟的底层动作衔接起来。遵循 EgoLAP [4] 的设计，它首先描述被操作物体的任务相关状态及其与机器人之间的空间与接触关系；接着将接下来几秒钟的目标表述为该状态的期望变化；最后描述为实现这一目标所需的每只手、移动底盘与躯干的具体运动方式。动作专家以最新的运动级推理为条件，以更高的频率生成细粒度动作。

**实时推理。** 在机器人策略中运用高阶测试时推理的核心挑战在于严苛的延迟要求：从接收观测到决定下一步动作之间的延迟过大，会降低机器人策略的响应敏捷性，进而损害其性能，在灵巧操作任务中尤为如此。为此，我们依靠三项技术来实现 $\pi_1$ 推理机制的实时运行。首先，对推理的需求具有突发性（bursty）：大多数时间步只是延续正在进行的操作，只有少数时刻（例如发生意外事件之后）才需要更深入的思考。因此，$\pi_1$ 会预测一个推理强度词元（reasoning-effort token），在快速低推理步骤与较慢高推理步骤之间动态切换（允许模型在部署时自行决定所需的推理量）。其次，由于两个推理层级运行在不同的时间尺度上，我们以不同频率运行它们，例如每 1–2 秒执行一次任务级推理，每 250 毫秒执行一次运动级推理。最后，我们采用带有 DFlash 草稿头（draft head）[121] 的投机解码（speculative decoding），并按各自对应的频率异步提供任务级推理、运动级推理与动作预测服务。

## 4 评估长程机器人任务性能

随着机器人模型从完成单项技能迈向通过推理解答开放式长程任务，我们需要以全新的方式对其进行评估。恰当的评估必须在涵盖不同时间跨度的广泛任务上测试模型。我们将评估重点放在衡量机器人能够有效执行的任务长度上，特别是那些新颖、灵巧且在语义或物理层面高度复杂的任务。

受 METR 时间跨度研究 [5]（该研究展示了人工智能智能体所能完成的软件工程任务时长如何随模型代际呈指数级增长）的启发，我们在 8 个杂乱且贴近现实的不同环境中设计了包含 300 多个多样化提示词的评估基准。所有这些环境在训练期间均未见过，涵盖了多种家庭与商业场景。具体而言，我们设置了家庭厨房、小学教室、咖啡馆、仓库打包工作站、车库工作台、家庭办公桌、餐厅餐桌以及家庭浴室台面，如图 5 所示。这些环境均布置了真实的杂物，以高度还原实际部署场景。杂乱环境给机器人模型带来了显著更高的推理负担，因为模型必须精准理解环境中的哪些要素与当前任务相关。此外，杂乱的环境还会大幅增加简单任务的执行难度——例如在我们的部分评估中，即便是拿起盘子这样简单的任务，也需要先将挡在前面的其他餐具移开。每个环境中的物品均为全新采购，且仅用于测试评估。

![图 5](images/figure_05.png)

**图 5：** 我们在 8 个未见过的不同家庭与商业环境中开展了多样化评估，这些环境的布置反映了机器人在实际部署场景中可能面临的真实约束。其中包括以真实杂乱方式摆放的大量多样化物品，这极大地增加了策略精准推理所需执行任务并仅聚焦于环境必要要素的负担。

我们评估任务集中的提示词采用合成方式生成，旨在对任务类型与持续时长提供多样化覆盖。任务的持续时长由人类专家遥操作速度定义，且不允许简单重复——这意味着要求折叠 100 件 T 恤的任务在计时定义中仅算作折叠一件 T 恤。这确保了随着任务变长，其复杂度也同步提升。在此基础上，我们将模型的物理任务时程（physical task horizon）定义为：模型取得有意义任务进度的估计概率达到 50% 时所对应的任务长度。此处，我们将“有意义的任务进度”定义为完成该任务所涉步骤的 50% 以上。

由于我们的训练数据集规模庞大且高度多样化，要确保所有评估提示词完全新颖是不可能的。但事后分析表明，随着任务变长，绝大多数提示词确实从未在训练中出现过。我们将这 300 多个评估任务按时长划分为四个四分位区间（8–30 秒、30–60 秒、1.0–2.5 分钟以及 2.5–32 分钟），并在训练集中检索语义相似的提示词。在最短的四分位区间中，有 49% 的任务匹配到了语义相似的训练样本；在第二四分位区间中，有 21% 匹配；在第三四分位区间中，仅有 3%（75 个中的 2 个）匹配；而在最长的四分位区间中，75 个任务无一匹配。

![图 6](images/figure_06.png)

**图 6：** 我们展示了来自 300 多个任务评估套件中的 6 个示例任务，按跨度从 12 秒的单步操作一直排列到由机器人为两位客人上菜并清理餐桌的 21 分钟、103 步任务。每张卡片展示了所处环境、人类遥操作员完成该任务所需的时间、所需的操作步数（不含底盘移动），以及任务摘要（粗体）和对应的语言指令。遥操作时间取该任务所有成功遥操作回合的几何平均值。

图 6 直观展示了针对多种不同任务时长输入给策略的指令示例。这些任务跨度极广，既包括几秒钟即可完成的极短任务（如关上桌面收纳盒抽屉），也包括耗时超过 20 分钟、包含上百个独立步骤的任务（如上菜并清理餐桌）。我们在全部 300 个任务上对所有方法进行了评估，因此每个机器人模型都在真实物理实验中接受了超过 300 次试验评估。

## 5 实验

我们实验评估的目标是沿着泛化能力与吞吐率等机器人模型的关键性能维度来衡量 $\pi_1$ 的表现。同时，我们还对 $\pi_1$ 训练方案中的各项核心要素进行了消融实验。

### 5.1 $\pi_1$ 能够泛化至复杂度更高的未见长程操作任务

![图 7](images/figure_07.png)

**图 7：** 通过超过 600 小时的评估实验，我们将任务进度拟合为任务时长的函数（上图），借此以所达到的任务时程来衡量 $\pi_1$ 向未见长程操作任务的泛化能力。注：在左上图中，为简洁直观起见，我们将分桶均值显示为小圆点，但拟合曲线是由所有回合数据得出的。我们同时展示了任务进度得分（左下）与成功吞吐率（右下），以刻画整体完成度与执行速度。我们连续迭代的各代模型能够在呈指数级增长的更长任务上达到 50% 任务进度，所能解决的任务长度显著超越 GPT-6.2 Astra 或 Fable 5.2 等模型。注意左上图的横轴与右上图的纵轴均采用对数刻度。同样地，我们的模型取得了显著高于先前模型的成功吞吐率，接近 $\pi_{0.7}$ 的 3.1 倍，或 GPT-6.2 Astra 的 6.7 倍。

为了使用第 4 节所述的多样化评估协议衡量各模型在未见环境中完成未见复杂任务的能力，我们运行了超过一万个回合、累计逾 600 小时的评估实验。我们在图 7 中可视化了各模型的有效物理任务时程与吞吐率。实验发现，$\pi_1$ 能够达到 6 分 53 秒的物理任务时程，这意味着在人类专家遥操作员需要约 7 分钟才能完成的任务上，它能够取得 50% 的任务进度。与 $\pi_1$ 的早期原型（分别达到 1 分 11 秒和 2 分 10 秒时程的 $\pi_1$-dev1 和 $\pi_1$-dev2）相比可以看出，我们对动作原生多模态预训练方案的持续改进，转化为了呈指数级增长的物理任务时程。

作为对比，我们 8 个月前发布的模型 $\pi_{0.7}$ [6] 物理任务时程为 39 秒，而 $\pi_{0.5}$ [3] 的任务时程为 8 秒。这意味着平均而言，$\pi_1$ 所能完成的任务包含的人类工作量约为我们此前最佳模型的 $10.6\times$（尽管它偶尔仍会在某些具有挑战性的较短任务上失败，但同时也能在部分长得多的任务上取得成功）。虽然在机器人能够响应任意用户请求之前仍存在诸多重大挑战，但这一结果代表了迈向通用机器人能力的重要一步。

在图 8 中，我们跨环境与任务时长两个维度，更详尽地展示了评估任务的广度。每个单元格给出了对应环境与时长区间内的一个代表性任务示例，以及 $\pi_1$ 在该环境与给定任务时长区间内所有任务上取得的平均任务进度。我们发现，$\pi_1$ 能够在持续数分钟的未见开放式任务上稳定取得显著的任务进度，且随着任务时长增加，性能呈现出平滑优雅的衰减（degrading gracefully）。

![图 8](images/figure_08.png)

**图 8：** 任务时程评估中的任务示例。各列代表 8 个评估环境，各行按人类遥操作员完成任务所需的时长分组：30 秒以内、30 秒至 1 分钟、1 分钟至 3 分钟，以及 3 分钟至 32 分钟。每个单元格展示了该环境与时程下的一个代表性任务，包含摘要（粗体）、语言指令、操作步数（不含底盘移动）及其遥操作耗时。百分比衡量了 $\pi_1$ 在该单元格所含全部任务上的平均任务进度，其中单个任务的进度定义为成功完成的子任务比例。结果表明，$\pi_1$ 能够在多样化环境中完成涵盖广泛时间跨度的任务，且其性能随任务时长的增加仅发生平缓下降。

我们还在评估中使用开源的 `inspect-robots` [122] 控制框架测试了 GPT-6.2 Astra [52] 与 Fable 5.2 [53] 的物理任务时程。该控制框架提供了一个工具调用接口，可输出末端执行器空间中的设定点（setpoints），经线性插值后通过逆运动学转化为关节空间运动。此外，该框架将包含推理内容在内的整个回合保留在上下文中，并将图像观测裁剪保留为最近三步。我们对该框架做了少量扩展以支持移动机器人控制。实验发现，GPT-6.2 Astra 与 Fable 5.2 仅分别取得了 32 秒和 20 秒的任务时程，比 $\pi_1$ 短了一个数量级（$\pi_1$ 分别为其 $12.9\times$ 和 $20.6\times$）。定性观察表明，GPT-6.2 Astra 和 Fable 5.2 在任务涉及灵巧操作的环节最为吃力，在杂乱环境中尤为明显。

机器人策略的另一项关键素质是完成给定任务的速度。单靠任务进度并不能刻画机器人模型完成任务的快慢。因此，我们还额外报告了评估中各模型的成功吞吐率（success throughput），即每小时实际挂钟时间（walltime）内成功完成任务的次数（图 7 右下）。若要获得高成功吞吐率，模型既要能成功完成任务，又必须以极少的失误快速推进。$\pi_1$ 达到了 30.6 次成功/小时的吞吐率，而 $\pi_{0.5}$ 和 $\pi_{0.7}$ 则分别为 3.3 次成功/小时和 9.9 次成功/小时。这表明我们模型代际的演进不仅延长了所能成功完成的任务跨度，同时也提升了执行任务的速度。GPT-6.2 Astra 和 Fable 5.2 等模型的成功吞吐率分别为 4.6 次成功/小时和 2.3 次成功/小时。这仅有一部分归因于它们较高的推理延迟——即便在所提供的最快推理服务层级下运行，如图 7（左下）所示，无论推理速度如何，GPT-6.2 Astra 和 Fable 5.2 的整体任务性能本身也要低得多。

![图 9](images/figure_09.png)

**图 9：** 真实机器人执行过程中的 $\pi_1$ 推理示例。每个面板展示了 $\pi_1$ 生成推理时的相机画面（轨迹起点，trace start）以及该推理带来的执行结果（轨迹终点，trace end）。上排为任务级推理：$\pi_1$ 利用对视野外物体的记忆规划下一步去向、在物体从夹爪滑落时进行恢复，并在某个步骤会阻碍后续步骤时调整执行顺序。下排为运动级推理：$\pi_1$ 基于物体状态、几何形状和任务约束对灵巧运动进行推理，并选择有效的运动策略加以执行。

最后，我们在图 9 中可视化展示了评估执行过程中 $\pi_1$ 所开展的任务级与运动级推理。在任务层级上，这些示例展示了 $\pi_1$ 如何记住此前见过的视野外物体的位置、调整规划以从失败中恢复，以及智能地重排规划顺序。在运动层级上，$\pi_1$ 能够对达成当前短期目标所需的精细操作进行推理，例如将扁平的量角器滑至桌沿以便更容易拾取，或者在用一只手合上文件夹的同时用另一只手按住固定以防其滑走。这凸显了推理机制如何在标准任务规划的范畴之外支撑高效的机器人任务执行，并帮助泛化更底层的灵巧操作能力。

### 5.2 $\pi_1$ 能够根据复杂提示词执行真实的长程任务

第 5.1 节的物理任务时程研究定量评估了模型在未见环境的广泛任务分布上的通用能力。在本节中，我们测试 $\pi_1$ 能否赋能机器人完成更具挑战性、反映现实实际应用需求的长程任务——涵盖从组装线束、零件成套打包等工业应用，到烹饪菜肴、整理卧室等日常家务活动（如图 10 所示）。我们在两种互补的设定下评估 $\pi_1$：一是在更广泛的任务族内向未见环境泛化与个性化定制（拆袋整理杂货、烹饪菜肴、收纳衣物）；二是针对极具挑战性的专门任务进行特化（校准意式浓缩咖啡萃取、制造业零件成套打包、制作线束）。在第一种设定下，我们在针对相关任务族定制的数据集上微调 $\pi_1$，同时留出特定的测试任务、环境和物品以评估泛化能力。在第二种设定下，我们在特定任务数据上微调 $\pi_1$，并在已见过的环境与任务要求下进行测试。下面我们详细描述各项任务：

![图 10](images/figure_10.png)

**图 10：** $\pi_1$ 在高难度长程任务上的实际执行序列。$\pi_1$ 将推理与灵巧操作相结合，能够将组装线束等复杂任务拆解为所需步骤并逐一执行（第一行），遵循关于不同种类衣物收纳位置（第四行）或特定成套打包任务所需零件组合（第二行）等复杂提示词，并运用常识从失误中恢复，例如丢弃掉落的食物碎块或在打包过程中移走多余零件（中间两行）。每一行包含对应任务在一次 $\pi_1$ 示例试验中的提示词与采样帧，每行右上角标出了该次试验的实际挂钟持续时长。

- **拆袋整理杂货（Unpacking groceries）：** 机器人拿到一个装满 12 件日常杂货、塞得严严实实的购物袋，并被告知每类物品在厨房中应当放置的位置。该任务在未见过的厨房中使用训练时未见过的提示词进行评估。机器人需要开关抽屉、橱柜和冰箱门，拿取种类繁多的物品，并准确理解与落地指令中的空间指代。策略性能以正确归位物品的百分比来衡量。
- **烹饪菜肴（Preparing a dish）：** 机器人接收准备一道烤蔬菜菜肴的指令，这需要备齐食材、对指定蔬菜进行切片或拆包装、在碗中调味搅拌，最后放入烤箱烘烤。该任务必须在全新的厨房中按未见过的食谱完成，既需要高超的灵巧度，也需要运用常识从失误中恢复。策略性能由基于特定任务条件计算的任务进度衡量，包括是否正确切好并放置每种蔬菜、添加所需调料、正确使用刀具、刮刀和碗具，以及将烤盘送入烤箱。
- **收纳衣物（Putting away the laundry）：** 机器人拿到一篮干净衣物，以及关于每类衣物应存放在何处的详细指令。它必须正确折叠并收纳每件干净衣物，随后将卧室里找到的所有脏衣服收集到洗衣篮中。这不仅要求机器人能够折叠每件衣物，还要求其严格按照指令归位、区分干净与脏污衣物、纠正失误、在必要时重新折叠，并泛化至全新的卧室环境。策略性能由基于特定任务条件计算的任务进度衡量，包括每件衣物是否叠好并放入正确的抽屉，以及脏衣物是否被放入洗衣篮。
- **校准意式浓缩咖啡萃取（Dialing in an espresso shot）：** 机器人需要达到用户指定的浓缩咖啡萃取时间（pull time），即萃取特定体积浓缩咖啡液所需的时间。萃取时间取决于咖啡豆研磨粗细、布粉制备方式、压粉质量等诸多外部变量。机器人必须读取磨豆机屏幕，并使用模拟旋钮和按钮调整参数；端起装好粉的手柄、压粉并萃取浓缩咖啡；随后根据咖啡机显示的萃取时间推理应如何调整研磨粗细。在此过程中，机器人还必须顺带清理咖啡吧台，察觉诸如未敲出咖啡粉饼等问题。评估时的目标萃取时间处于微调数据的分布范围内，策略性能以实际萃取时间与目标萃取时间的误差来衡量（即便策略未能成功萃取出任何一杯，误差上限也截断为 12 秒）。
- **制造业零件成套打包（Kitting for manufacturing）：** 机器人必须组装一套包含特定数量螺丝、垫圈和工具的物料包，将所有零件装入塑料袋并封口。最后，作为质量检验步骤，机器人还必须检查最终物料包的重量是否正确。这要求机器人读取电子秤读数、抓取细小零件，并全程追踪任务的所有步骤。策略性能由基于特定任务条件计算的任务进度衡量，包括袋中是否装入了正确数量的各类零件，以及塑料袋是否被妥善拿取并密封。
- **制作线束（Making a wire harness）：** 机器人的任务是从零开始组装一整套线束。根据指定了连接器型号及导线长度、颜色和线规（gauge）的提示词，机器人必须使用专业工具测量并剪断导线、剥线，并将其焊接到连接器上。线束组装即便对人类而言也颇具挑战性，因为某些步骤必须快速完成且要求极高的精度。策略性能由基于特定任务条件计算的任务进度衡量，包括是否剪取了正确的导线并拿取了正确的连接器、是否正确使用了各项工具（直尺、剪线钳、剥线钳、电烙铁和辅助夹具），以及导线是否完成了剥皮、镀锡与焊接。

这些任务的一个关键特性是高度定制化（customization）：任务提示词具体规定了任务的完成方式，模拟了用户对物品摆放位置的个性化偏好以及必须满足特定约束的工业应用场景。例如，用户可能会指定某项任务所需的物料精确数量，或规定哪几件特定衣物必须放入哪个特定抽屉，如图 10（第一行和最后一行）所示。这些规范要求策略不仅能将精确指令准确解析为冗长的多步流程，还能理解任务的当前进展以便在途中出现失误时及时恢复。如图 10（中间两行）所示，$\pi_1$ 展现出了强大的纠错恢复行为，例如从秤盘楔形托架上取走多余的钻头，或将掉落的蔬菜块丢入堆肥桶中。

在定量评估中，$\pi_1$ 在全部六项任务的评估指标上均优于 $\pi_{0.7}$ 和 GPT-6.2 Astra（图 11）。尤为突出的是，在烹饪菜肴任务上，$\pi_1$ 取得了超过 $\pi_{0.7}$ $3\times$ 的任务进度，而 GPT-6.2 Astra 在该任务上未能取得任何进度。在既需要复杂推理又需要精细操作的咖啡馆任务上，$\pi_1$ 的平均萃取时间误差不到基线模型的 20%。为了照顾其推理延迟，我们在除杂货整理任务（设定了 40 分钟超时）以外的所有任务上均为 GPT-6.2 Astra 提供了正常标准四倍的超时时间，但发现它在面对这些任务时依然困难重重，无法取得实质性进展。

![图 11](images/figure_11.png)

**图 11：** 在高难度长程任务上的性能表现。在收纳衣物、零件成套打包、线束制作、烹饪菜肴以及杂货整理任务上，$\pi_1$ 的平均任务进度或正确归位物品数均高于 $\pi_{0.7}$ 和 GPT-6.2 Astra；在意式浓缩咖啡校准任务上，其萃取时间误差显著更低。在烹饪菜肴等部分任务上，$\pi_1$ 的表现超出基线达 $3\times$ 之多。括号中的时间（$\sim n$ 分钟）是基于这些评估中成功或接近成功的 $\pi_1$ 试验的实际挂钟时长中位数得出的任务时长粗略估计。

### 5.3 $\pi_1$ 提升了面向新具身形态的零样本迁移能力

受上述泛化能力提升的启发，我们在本节探究 $\pi_1$ 是否不仅能泛化至新任务和新环境，还能泛化至完全未见过的机器人具身形态（embodiments）。尽管并未针对此类泛化进行专门优化，$\pi_1$ 在向训练中从未见过的机器人平台进行零样本泛化时，依然展现出了相较于 $\pi_{0.7}$ 的显著提升。

我们在照片级真实感仿真环境（图 12 左）与真实物理世界（图 12 右）的多种未见机器人平台上研究了这一特性。在仿真中，我们在三个不同难度的任务（将物体放入盒中、将铅笔插入杯中、堆叠四个积木块）上评估了 8 种新具身形态。在真实世界中，我们在未见环境中评估了两种新具身形态：在 Dexmate Vega-1P 移动操作机器人上测试了两项办公桌整理任务（合上笔记本电脑、将耳机放到笔记本上）；在 FANUC CRX-30iA 工业机械臂上测试了一项厨房整理任务（将茶叶盒放入托盘）和一项工作台任务（按颜色堆叠胶带卷）。针对每种方法 / 机器人 / 任务组合，我们在仿真中运行 100 次试验，在真实世界中运行 10 次试验。两种真实世界机器人形态均构成了严峻的泛化挑战：Vega-1P 的构型与 $\pi_1$ 在训练中见过的任何平台都截然不同，而 CRX-30iA 的尺寸则远大于训练中的任何机械臂。在所有跨具身形态迁移实验中，我们测量开启与关闭思考（thinking）的 $\pi_1$ 相较于 $\pi_{0.7}$ 的平均任务进度，其中各模型均输出相对末端执行器动作。

![图 12](images/figure_12.png)

**图 12：** 面向 $\pi_1$ 的未见具身形态。我们在多种仿真机器人（左）与真实机器人（右）上测试了 $\pi_1$ 向未见具身形态泛化的能力。在仿真中，我们测试了 FANUC CRX-5iA（单臂与双臂）、Flexiv Rizon 4（单臂与双臂）、Kinova Gen3、Rethink Sawyer、UFactory Lite 6 以及 Dexmate Vega-1P；在真实世界中，我们测试了 Dexmate Vega-1P 与 FANUC CRX-30iA。

无论是在仿真还是真实世界实验中，$\pi_1$ 在向新具身形态迁移时的表现都远优于 $\pi_{0.7}$。在仿真中，所有方法在训练见过的分布内平台上均表现良好；然而在未见平台上，$\pi_{0.7}$ 的性能骤降至接近于零，而 $\pi_1$（尤其是开启思考的 $\pi_1$）从已见具身形态迁移到未见具身形态时的相对性能下降要小得多：开启思考的 $\pi_1$ 仅下降 25%，而 $\pi_{0.7}$ 的降幅超过 90%（图 13 左）。在全新的真实世界具身形态上，$\pi_1$ 同样显著超越了 $\pi_{0.7}$（图 13 右），在两种机器人本体上均取得了超过 90% 的平均任务进度。这些结果表明，$\pi_1$ 不仅在底层灵巧度上较上一代有所提升，而且在训练与推理中引入推理机制，为“理解任务需要做什么”的常识认知与“具体应当如何实现”的执行控制之间架起了一座具备泛化能力的桥梁。当然，尽管 $\pi_1$ 在这些相对简单的操作任务中表现出色，但在第 5.1 节所研究的那类长程灵巧任务上实现稳定的零样本跨具身形态迁移，目前仍是一个开放性挑战。

![图 13](images/figure_13.png)

**图 13：** 使用 $\pi_1$ 向未见具身形态泛化的结果。在仿真（左）和真实世界（右）机器人平台上，$\pi_1$ 均能零样本泛化至训练数据中完全不存在的具身形态，较 $\pi_{0.7}$ 实现了大幅提升。当从分布内的 ARX 机器人切换到未见平台时，$\pi_{0.7}$ 损失了超过 90% 的性能，而 $\pi_1$（尤其是开启思考时）的性能降幅则小得多。

### 5.4 $\pi_1$ 是一个通用能力出色的 VLM

**评估设置。** 我们在 38 个公开基准和 18 个内部（in-house）VLM 基准上对 $\pi_1$ 进行了全面评估（表 1）。公开基准涵盖七个类别，包括任务规划、空间理解、指点与视觉定位（pointing and grounding）、多视角推理、具身问答和综合机器人基准，以及涵盖知识、OCR、视频理解与幻觉检测的通用视觉 - 语言基准。内部基准由留出的（held-out）机器人回合数据构建而成，覆盖四项核心机器人能力：估计物体与夹爪状态、识别物体、空间关系推理，以及任务推理（从跨多相机视频追踪任务进度到决定下一步行动）。作为对比，我们通过调用 API 评测了多款前沿模型：Gemini 4 Carbon、GPT-6.2 Astra 和 Fable 5.2，以及它们的上一代版本 Gemini 3.6 Flash、GPT-6 Astra、Fable 5.1 和 GPT-5.6 Sol；同时我们自行部署评测了开源模型 Qwen3.6-27B [123] 与 Qwen3.5-9B [124]。

**表 1：** 用于测试 $\pi_1$ 通用 VLM 能力的评估基准。

| | 类别 | 评估基准 |
| :--- | :--- | :--- |
| **公开基准 (38)** | 任务规划 (5) | RoboProcessBench [125], RoboInter-VQA [126], RoboFAC [127], EgoPlan-2 [128], FineBench [129] |
| | 空间理解 (5) | VSI-Bench [130], RoboSpatial [131], CV-Bench [132], EmbSpatial [133], SAT [134] |
| | 指点与视觉定位 (9) | VABench-Point [135], Where2Place [136], PartAfford [137], PIO [138], RefSpatial [139], RoboRefIt [140], PointBench [141], CrossPoint, CrossPoint-Grounding [142] |
| | 多视角推理 (5) | MindCube [143], ViewSpatial [144], BLINK [145], 3DSR [146], MMSI [147] |
| | 具身问答 (4) | ERQA+ [148], EgoTaskQA [149], ERQA [150], PAI-Bench-U [151] |
| | 综合基准 (4) | RoboFine [152], ERIQ [153], RoboBench [154], PCA-Bench [155] |
| | 通用 VLM (6) | POPE [156], TimeBlind [157], HallusionBench [158], OCRBench [159], Video-MME [160], MMMU-Pro [161] |
| **内部基准 (18)** | 状态估计 (8) | 本体状态 (2), 事件状态 (2), 环境状态 (4) |
| | 物体识别 (4) | 感知 (2), 检测 (2) |
| | 空间推理 (3) | 可供性 (1), 空间关系 (2) |
| | 任务推理 (3) | 进度追踪 (1), 规划 (2) |

#### 5.4.1 VLM 基准评测结果

![图 14](images/figure_14.png)

**图 14：** 我们在通用 VLM 基准上评估了 $\pi_1$，并与前沿 API 模型及开源模型进行了对比。从左至右依次为：全部 56 个基准的平均得分、18 个内部基准的平均得分、38 个公开基准的平均得分（均按各基准得分的无权平均值计算）；$\pi_1$ 与直接控制机器人的 GPT-6.2 Astra 和 Fable 5.2 的 VLA 性能（以每小时成功次数计）；以及对数刻度下的单题中位延迟（越低越好）。

**整体表现。** 尽管参数规模较小，$\pi_1$ 在内部基准与公开基准上均表现优异（图 14）。仅凭 8B 参数量，它在内部基准上位列第三，在公开基准上位列第五。它还超越了 Qwen 系列模型（我们的骨干网络正是使用 Qwen3 纯语言模型作为初始化权重）：在整体性能上平均领先 Qwen3.5-9B 达 17.7 分，并领先参数量超过 $\pi_1$ 三倍的 Qwen3.6-27B 达 12.0 分。

**内部与公开基准细分表现。** 在内部基准上，$\pi_1$ 在四项机器人核心能力上均逼近表现最佳的前沿模型（图 15）。在各类别中，$\pi_1$ 在感知方面实力最强，尤其是在从多相机视角估计状态这一项上，与最佳模型的差距在 3.3 分以内。在公开基准上，$\pi_1$ 在机器人策略最直接依赖的几项能力上表现最为突出（图 15）：它在任务规划上位列第二，仅落后 Gemini 4 Carbon 0.7 分；在空间理解以及指点与视觉定位两项上均位列第三，在这三个类别中全面领先 Fable 5.2 和 GPT-6 Astra；此外，它在所有具身类别中均优于两款 Qwen 模型。

![图 15](images/figure_15.png)

**图 15：** 按机器人能力与基准类别划分的评测结果。前四个面板展示了内部基准的各个类别，其余六个面板展示了公开基准中的具身相关类别。每个面板报告其所含基准得分的无权平均值。

我们进一步将 $\pi_1$ 与 15 款公开可用的具身 VLM（参数量从 4B 到 122B 不等，采用各论文作者原始报告的结果）进行了对比（表 2）。$\pi_1$ 在与它们的较量中表现稳健出色：在所有 API 模型与开源 VLM 中，它在全部 10 个基准上均跻身前五，并在其中 4 个基准上夺得第一（包括空间推理基准 RoboSpatial、VSI-Bench 和 MindCube）。$\pi_1$ 超越了其他同等规模的模型，在 10 个基准中的 9 个上击败了所有参数量小于 10B 的模型。即便参数规模最高达其 15 倍的大型具身模型，也仅在 10 个基准中的 2 个上超过 $\pi_1$。$\pi_1$ 主要在 PartAfford [137]、PIO [138] 和 RefSpatial [139] 等视觉定位基准上落后于前沿的 Gemini 与 GPT 模型——这类基准要求定位以开放式语言描述的物体部件或局部区域，而超大模型所具备的更广博世界知识在这方面可能占据优势。

**表 2：** $\pi_1$ 与前沿 API 模型及其他实验室的具身 VLM 在十个公开基准上的对比。**粗体**表示在我们自行评测的模型中取得的最高分。其他实验室的结果引自相应文献，可能使用了不同的评估划分或指标。

| 模型 | RoboSpatial [131] | MindCube-Tiny [143] | VSI-Bench [130] | VABench-Point [135] | Where2Place [136] | RefSpatial [139] | PartAfford [170] | PIO (S1+S2) [138] | RoboRefIt [140] | PointBench [141] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **$\pi_1$ (8B)** | **83.6** | **93.0** | **75.8** | **75.9** | 81.0 | 76.2 | 90.5 | 78.5 | 89.6 | 78.7 |
| *API 模型（由我们评测）* | | | | | | | | | | |
| Gemini 4 Carbon | 81.7 | 84.9 | 72.4 | 69.8 | **86.6** | **92.9** | 91.4 | 86.7 | 90.4 | **84.8** |
| GPT-6.2 Astra | 76.2 | 87.7 | 73.6 | 67.6 | 73.8 | 80.1 | **92.2** | **88.7** | 90.0 | 83.1 |
| Fable 5.2 | 74.5 | 92.1 | 37.5 | 67.3 | 57.4 | 71.6 | 68.1 | 76.3 | 83.2 | 70.3 |
| GPT-6 Astra | 70.4 | 81.7 | 62.9 | 65.5 | 64.8 | 67.1 | 81.3 | 66.8 | 68.5 | 72.2 |
| Fable 5.1 | 68.9 | 67.9 | 38.6 | 50.9 | 37.0 | 30.0 | 73.8 | 49.3 | 81.5 | 62.2 |
| Gemini 3.6 Flash | 59.7 | 51.6 | 42.0 | 54.6 | 65.8 | 53.8 | 84.4 | 71.0 | **91.0** | 79.5 |
| GPT-5.6 Sol | 59.5 | 56.6 | 47.0 | 1.3 | 51.1 | 46.6 | 59.6 | 2.5 | 0.4 | 68.3 |
| *其他实验室，$\le$10B（文献报告）* | | | | | | | | | | |
| PhysBrain-1.5 8B [175] | 73.9 | 86.2 | 61.9 | 65.2 | 72.1 | 50.9 | 84.0 | 68.3 | 89.6 | 64.3 |
| Embodied-R1.5 8B [176] | 69.7 | – | 56.1 | 73.7 | 74.0 | 54.2 | 82.9 | 62.6 | 88.4 | 74.6 |
| MiMo-Embodied 7B [177] | 61.8 | – | 48.5 | 46.9 | 63.6 | 48.0 | 65.5 | – | 82.3 | – |
| Vesta 8B [178] | 57.8 | 80.9 | 64.5 | – | 68.3 | 59.9 | – | – | – | 63.2 |
| Molmo2-ER 4B [2] | – | 57.0 | 74.5 | – | 54.0 | 52.5 | – | – | – | 77.3 |
| RynnBrain-1.1 9B [179] | 69.1 | 86.9 | 74.9 | – | – | 67.2 | – | – | – | – |
| ACE-Brain-0.5 8B [180] | 60.1 | 86.3 | 62.2 | – | – | 55.6 | – | – | – | – |
| RoboBrain-2.5 8B-NV [181] | 73.0 | – | – | – | – | 60.5 | – | – | – | – |
| SenseNova-SI-1.5 8B [182, 183] | – | 92.1 | 67.3 | – | – | – | – | – | – | – |
| RoboSpatialBrain 8B [184] | 80.9 | – | – | – | – | – | – | – | – | – |
| *其他实验室，$>$10B（文献报告）* | | | | | | | | | | |
| HY-Embodied-1.0 30B-A3B [185] | 69.4 | 70.0 | 58.9 | 59.7 | 65.0 | 53.4 | 63.7 | 65.3 | 88.2 | 71.7 |
| Capek-0.5 35B-A3B [186] | 72.8 | 69.9 | 70.7 | 59.3 | 73.5 | – | – | 71.6 | 86.0 | 81.2 |
| ME-VLM 35B-A3B [187] | 74.0 | 91.1 | 71.2 | 75.4 | – | 63.4 | – | – | – | – |
| Isaac-0.5 36B-A2.5B [66] | 72.3 | – | 65.0 | – | 65.1 | 65.0 | – | – | – | – |
| RynnBrain-1.1 122B-A10B [179] | 70.3 | 89.6 | 75.0 | – | – | 79.1 | – | – | – | – |

#### 5.4.2 视觉编码器线性探针结果

我们在 7 项通用视觉理解探针（probes）[162–168] 和 6 项机器人专用探针 [169–172] 上评估了我们内部自研训练的 $\pi_1$ 视觉编码器。这些探针测试涵盖图像分类、视频理解、朝向估计、语义分割、深度估计、视觉问答（VQA）、视觉对应（visual correspondence）、点追踪、物体可供性（affordances）、腕部相机理解以及动作预测等方面的性能。针对每项探针任务，我们冻结视觉编码器，并在其输出的视觉特征之上训练一个特定任务预测头。所有探针数据集在视觉编码器的训练阶段均被严格留出（held out）。

在图 16 中，我们将 $\pi_1$ ViT 的性能与 Qwen3-VL ViT [173] 及 SigLIPv2 [174] 进行了对比。我们的 $\pi_1$ ViT 在 7 项通用语义探针中的 5 项上超越了 Qwen3-VL，并取得了与 SigLIP2 相当的性能。在机器人专用探针上，$\pi_1$ ViT 取得了最强的整体表现，包括在留出的机器人测试数据上实现了最低的 $\ell_1$ 动作预测误差。

![图 16](images/figure_16.png)

**图 16：** SigLIPv2、Qwen3-VL 与 $\pi_1$ ViT 的视觉编码器探针评测结果。各探针均在留出数据集上基于冻结的视觉特征训练而成。

### 5.5 消融实验

在本节中，我们对 $\pi_1$ 的多项关键设计决策进行了消融分析。具体而言，我们对比了模型的以下几个变体版本：

- **“无视频联合训练”（"no video co-training"）：** 在训练阶段移除生成专家中的视频预测损失，但保留 VAE 潜变量作为输入，以评估视频联合训练的贡献。
- **“无推理”（"no reasoning"）：** 移除高阶推理阶段的推理机制，直接从指令映射到子任务再到动作（与 $\pi_{0.5}$ [3] 类似）。
- **“无优势条件”（"no advantage"）：** 将推理阶段的优势分位数设为 $q = 0$，模拟不带优势条件化的标准行为克隆策略，以评估强化学习的贡献。
- **“Qwen3-VL 基座”（"Qwen3-VL base"）：** 微调与 $\pi_1$ 参数规模相同的现成 Qwen3-VL 视觉 - 语言模型 [173]，而非采用我们自己的动作原生 VLM 训练方案，同时保持 $\pi_1$ 的所有其他组件不变。就“从已训练好的 VLM 出发”这一点而言，该变体对应于一种更为传统的 VLA 训练范式，但为了保证公平对比，它同样包含了视频联合训练、强化学习以及多层级推理等 $\pi_1$ 的全部其他组件。该消融实验旨在衡量动作原生多模态预训练阶段对最终策略性能的影响。

在所有实验设置下，我们均保持训练期间所见过的机器人训练数据样本数量一致。为了降低评估方差，我们首先在取自任务时程评估中长程任务的一组较短跨度子任务上对所有模型进行评估；随后在第二轮更长跨度的任务评估中，对影响最为显著的消融变体进行测试。图 17 中的消融实验结果表明，所有关键设计决策均对 $\pi_1$ 最终的任务进度与吞吐率做出了显著贡献。值得注意的是，吞吐率同时衡量了策略的执行速度及其避免犯错的倾向：由于较强的策略往往能够以牺牲执行时间为代价从抓取落空等失误中恢复，因此犯错更少、能力更强的策略最终会获得更高的吞吐率。

![图 17](images/figure_17.png)

**图 17：** 关键设计决策的消融实验。我们在短程任务与长程任务上，通过移除预训练阶段（视频联合训练、基座 VLM）和推理阶段（推理机制、优势条件化）的关键算法组件，对 $\pi_1$ 的性能进行了消融评估。实验结果表明，随着每项组件的加入，模型性能均得到了稳步提升。

## 6 讨论

我们提出了 $\pi_1$，这是一种能够执行显著更长跨度任务并在多个抽象层级上进行推理的动作原生多模态模型。通过从多模态预训练伊始便将机器人动作作为一等公民模态对待，$\pi_1$ 提供了一种在能力上实现质变的通用策略。通过将面向机器人锚定的视觉编码器、动作 - 视频联合流匹配以及异步的任务级与运动级推理紧密整合在一起，$\pi_1$ 在高层语义理解与实时灵巧控制之间架起了桥梁。实验结果表明，$\pi_1$ 不仅具备强大的 VLM 空间推理能力和面向未见机器人具身形态的零样本迁移能力，还在众多复杂的真实世界任务上实现了物理任务时程的数量级飞跃。

若要将这些能力进一步推向数小时级别的自主运行以及日常真实世界部署，未来仍有赖于从实际部署经验中进行持续学习（continual learning）、更丰富的长程记忆机制，以及在复杂多变环境中的稳健纠错恢复能力。通过将动作原生预训练、多样化多模态数据与多层级推理统一于单一模型之中，$\pi_1$ 展示了一条迈向这一目标的可扩展路径——让机器人能够在开放而复杂的物理环境中可靠地感知、推理并行动。

## 贡献者

按姓氏字母顺序排列：

Ali Amin, Jon Anderson, Raichelle Aniceto, Gregory Arruiza, Felix Bailey, Ashwin Balakrishna, Greg Balke, Allan Bishop, Kevin Black, George Bokinsky, Jackie Brosamer, Jack Brown, Sam Butera, Shihao Cao, Chris Cashman, Cecilia Casquino, Thomas Charbonnier, Will Chen, Sung Cheong, Yoon Choi, Vedant Choudhary, Ryan Co, Foster Collins, Ken Conley, Grace Connors, Julian Cross, Yeira De Ita, Joshua Del Rosario, Karan Dhabalia, Maitrayee Dhaka, Jared Di Carlo, Katie Douglass, Danny Driess, Michael Equi, Adnan Esmail, Yunhao Fang, Alex Finch, Chelsea Finn, Adán Flores-Ramírez, Kevin Fu, Nick Gallery, Thomas Godden, Camille Gomez, Ivan Goryachev, Nico Grande, John Gratson, Lachy Groom, Kevin Guenthner, Shiven Gupta, Haroun Habeeb, Xiaochuang Han, Hunter Hancock, Comus Hardman, Karol Hausman, Patrick Hermann, Michael Hicks, Ricky Hoang, Gashon Hussein, Victor Hwang, Brian Ichter, Charwin Idolyantes, Connor Jacobsen, Szymon Jakubczak, Sourish Jasti, Rowan Jen, Donald Jewkes, Tim Jones, Gregg Kammerer, Tim Kanarsky, Ben Katz, Kay Ke, Mairbek Khadikov, Shahan Khan, Wilhelm Klopp, Anirudh Kotamraju, Chandra Kuchi, Jesse La Salle, Marinda Lamb, Devin LeBlanc, Brendon LeCount, Kobe Lee, Sergey Levine, Xinyu Li, Zhihao Li, Adrian Li-Bell, Vladislav Lialin, Zhonglin Liang, Michael Lim, Wallace Lim, Katherine Liu, Alex Lopez, Shawn Lorenzo, Yao Lu, Spencer Lund, Enyu Luo, Peter Malolepszy, Vishnu Mano, Luisa Mao, Nandan Marwaha, Thaddeus McCracken, Steve McLaughlin, Mario Melo, Suvir Mirchandani, Ashin Modak, Aikys Mongush, Jenny Morin, Riis Motta, Philip Mullins, Kyle Munoz, Liam Murphy, Cameron Myers, Suraj Nair, Raya North, Aditya Oberai, Harnoor Oberoi, Corrie O'Brien, Theo Ogbebor, Andrew Origel, Juan Ortega, Jenny Pan, Sundar Pandian, Seohong Park, Tyler Patterson, Jeremy Pavlakovich, Gerald Peralta, Mark Peralta, Nathan Perez, Karl Pertsch, Shiedo Pidlaoan, Ian Rackow, Roshan Rajan, Adhitya Narayan Rajkumar, Daniel Ratner, Ben Ray, Nick Reiser, Allen Ren, Seth Robles, Alexander Rodriguez, Owen Salamunovich, Garima Sangwan, Gavin Schelske, Charvi Sharma, Bodhi Shartner, Steve Shepard, Baifeng Shi, Lucy Shi, Souvik Sil, Charles Sim, Axel Simon, Luke Simonson, Cassandra Sin, Liam Sky, Jeffrey Smith, Laura Smith, Jost Tobias Springenberg, Kyle Stachowicz, Kevin Sullivan, Sim Sun, Benjamin Swanson, Ninette Tan, Jimmy Tanner, Stone Tao, Shalom Tekeste, Anthony Theis, Dan Ton, Siam Tonmoy, Anna Tsoi, Brian Tuan, Arun Vinayak, Quan Vuong, Andrew Wagenmaker, Anna Walling, Haohuan Wang, Jason Wang, Renhao Wang, XuDong Wang, Yang Wang, Yue Wang, Adam Wei, Nathan Wenger, Chris Whalen, Sam Whitmore, Blake Williams, Keith Williams, Max Williams, Megan Winagle, Jonathan Wong, Qing Xu, Jingyun Yang, Sha Yi, Kiv Yildiz, Xi Yin, Sukwon Yoo, Kayla Young, Jeffrey Yu, Mayra Zamudio, Lihan Zha, Andy Zhang, Daniel Zhang, Junyi Zhang, Wuming Zhang, Zilin Zhang, JiaBao Zhen, Yushen Zheng, Sergio Zurita

## 致谢

我们感谢机器人操作员团队在数据采集、实验评估、后勤保障与视频录制方面付出的辛勤努力，并感谢技术工程师团队对机器人的日常维护与检修工作。

## 参考文献

- **[1]** Michał Zawalski, William Chen, Karl Pertsch, Oier Mees, Chelsea Finn, and Sergey Levine. Robotic control via embodied chain-of-thought reasoning. arXiv preprint arXiv:2407.08693, 2024.
- **[2]** Haoquan Fang, Jiafei Duan, Donovan Clay, Sam Wang, Shuo Liu, Weikai Huang, Xiang Fan, Wei-Chuan Tsai, Shirui Chen, Yi Ru Wang, et al. Molmoact2: Action reasoning models for real-world deployment. arXiv preprint arXiv:2605.02881, 2026.
- **[3]** Kevin Black, Noah Brown, James Darpinian, Karan Dhabalia, Danny Driess, Adnan Esmail, Michael Robert Equi, Chelsea Finn, Niccolo Fusai, Manuel Y Galliker, et al. $\pi_{0.5}$: a vision-language-action model with open-world generalization. In 9th Annual Conference on Robot Learning, 2025.
- **[4]** Lihan Zha, Shresth Grover, Tenny Yin, Samuel M. Bateman, Hengkai Pan, Mengchao Zhang, Aykut Onol, Allen Z. Ren, Dhruv Shah, and Anirudha Majumdar. Egolap: Learning from egocentric human data through language-action reasoning. arXiv preprint arXiv:2610.08726, 2026.
- **[5]** METR. Measuring ai ability to complete long software tasks. 2025-03-19-measuring-ai-ability-to-complete-long-tasks/, 03 2025. <https://metr.org/blog/>
- **[6]** Physical Intelligence, Bo Ai, Ali Amin, Raichelle Aniceto, Ashwin Balakrishna, Greg Balke, Kevin Black, George Bokinsky, Shihao Cao, Thomas Charbonnier, et al. $\pi_{0.7}$: a steerable generalist robotic foundation model with emergent capabilities. CoRL, 2026.
- **[7]** Anthony Brohan, Noah Brown, Justice Carbajal, Yevgen Chebotar, Joseph Dabis, Chelsea Finn, Keerthana Gopalakrishnan, Karol Hausman, Alex Herzog, Jasmine Hsu, et al. Rt-1: Robotics transformer for real-world control at scale. arXiv preprint arXiv:2212.06817, 2022.
- **[8]** Scott Reed, Konrad Zolna, Emilio Parisotto, Sergio Gómez Colmenarejo, Alexander Novikov, Gabriel Barth-maron, Mai Giménez, Yury Sulsky, Jackie Kay, Jost Tobias Springenberg, et al. A generalist agent. Transactions on Machine Learning Research, 2022.
- **[9]** Kevin Black, Noah Brown, Danny Driess, Adnan Esmail, Michael Equi, Chelsea Finn, Niccolo Fusai, Lachy Groom, Karol Hausman, Brian Ichter, et al. $\pi_0$: A vision-language-action flow model for general robot control. arXiv preprint arXiv:2410.24164, 2024.
- **[10]** Songming Liu, Lingxuan Wu, Bangguo Li, Hengkai Tan, Huayu Chen, Zhengyi Wang, Ke Xu, Hang Su, and Jun Zhu. Rdt-1b: a diffusion foundation model for bimanual manipulation. In International Conference on Learning Representations, volume 2025, pages 29982–30009, 2025.
- **[11]** Johan Bjorck, Fernando Castañeda, Nikita Cherniadev, Xingye Da, Runyu Ding, Linxi Fan, Yu Fang, Dieter Fox, Fengyuan Hu, Spencer Huang, et al. Gr00t n1: An open foundation model for generalist humanoid robots. arXiv preprint arXiv:2503.14734, 2025.
- **[12]** Gemini Robotics Team, Saminda Abeyruwan, Joshua Ainslie, Jean-Baptiste Alayrac, Montserrat Gonzalez Arenas, Travis Armstrong, Ashwin Balakrishna, Robert Baruch, Maria Bauza, Michiel Blokzijl, et al. Gemini robotics: Bringing ai into the physical world. arXiv preprint arXiv:2503.20020, 2025.
- **[13]** Generalist AI. GEN-0: Embodied foundation models that scale with physical interaction. https: //generalistai.com/blog/nov-04-2025-GEN-0, November 2025. Blog post.
- **[14]** Generalist AI. GEN-1: Scaling embodied foundation models to mastery. <https://generalistai.com/blog/gen-1>, April 2026. Blog post.
- **[15]** Brianna Zitkovich, Tianhe Yu, Sichun Xu, Peng Xu, Ted Xiao, Fei Xia, Jialin Wu, Paul Wohlhart, Stefan Welker, Ayzaan Wahid, et al. Rt-2: Vision-language-action models transfer web knowledge to robotic control. In Conference on Robot Learning, pages 2165–2183. PMLR, 2023.
- **[16]** Abby O’Neill, Abdul Rehman, Abhiram Maddukuri, Abhishek Gupta, Abhishek Padalkar, Abraham Lee, Acorn Pooley, Agrim Gupta, Ajay Mandlekar, Ajinkya Jain, et al. Open x-embodiment: Robotic learning datasets and rt-x models: Open x-embodiment collaboration 0. In 2024 IEEE International Conference on Robotics and Automation (ICRA), pages 6892–6903. IEEE, 2024.
- **[17]** Moo Jin Kim, Karl Pertsch, Siddharth Karamcheti, Ted Xiao, Ashwin Balakrishna, Suraj Nair, Rafael Rafailov, Ethan Foster, Grace Lam, Pannag Sanketi, et al. Openvla: An open-source vision-language-action model. arXiv preprint arXiv:2406.09246, 2024.
- **[18]** Sunday Robotics. ACT-1: A robot foundation model trained on zero robot data. <https://www.sunday.ai/journal/no-robot-data>, November 2025. Blog post.
- **[19]** Sunday Robotics. ACT-2 preview: Generalizing reliability. <https://www.sunday.ai/blog/act-2-preview>, 2026. Blog post.
- **[20]** Octo Model Team, Dibya Ghosh, Homer Walke, Karl Pertsch, Kevin Black, Oier Mees, Sudeep Dasari, Joey Hejna, Tobias Kreiman, Charles Xu, et al. Octo: An open-source generalist robot policy. arXiv preprint arXiv:2405.12213, 2024.
- **[21]** Lirui Wang, Xinlei Chen, Jialiang Zhao, and Kaiming He. Scaling proprioceptive-visual learning with heterogeneous pre-trained transformers. In Neurips, 2024.
- **[22]** Ria Doshi, Homer Walke, Oier Mees, Sudeep Dasari, and Sergey Levine. Scaling cross-embodied learning: One policy for manipulation, navigation, locomotion and aviation. In Conference on Robot Learning, 2024.
- **[23]** Generalist AI. GEN-1.5: Embodied foundation models are one-shot learners. <https://generalistai.com/blog/gen-1.5>, 2026. Blog post.
- **[24]** Physical Intelligence. $\pi_{0.6}^*$: a vla that learns from experience. arXiv preprint arXiv:2511.14759, 2025.
- **[25]** Lihan Zha, Asher J Hancock, Mingtong Zhang, Tenny Yin, Yixuan Huang, Dhruv Shah, Allen Z Ren, and Anirudha Majumdar. Lap: Language-action pre-training enables zero-shot cross-embodiment transfer. arXiv preprint arXiv:2602.10556, 2026.
- **[26]** Michael Piseno, Guy Tevet, and C. Karen Liu. Cloak: Zero-shot cross-embodiment manipulation by masking the end-effector from the vla. arXiv preprint arXiv:2606.22836, 2026.
- **[27]** Dream Labs. Zero-shot to new robots: Introducing dream-1, 2026. URL <https://dreamlabs.ai/research/dream-1>.
- **[28]** Karl Pertsch, Kyle Stachowicz, Brian Ichter, Danny Driess, Suraj Nair, Quan Vuong, Oier Mees, Chelsea Finn, and Sergey Levine. FAST: Efficient action tokenization for vision-language-action models. Robotics: Science and Systems, 2025.
- **[29]** Yicheng Liu, Zibin Dong, Baijun Ye, Tianyuan Yuan, Tao Jiang, Anqi Yang, Shicheng Cao, Haonan Liu, Yue Sun, Zihan Guo, Xiao Liu, Dong Ke, Changxun Pan, Chenru Wu, Tailai Cheng, Xiaoshu Ren, Xinlei Zhang, Jianning Cui, Zijie Zhao, Haoyu Zhang, Kaiming Xu, Haodong Yang, Bowen Zhang, Jiahui Niu, Shaoting Zhu, Shiduo Zhang, and Hang Zhao. G0.5: One autoregressive stream for robot reasoning and action. arXiv preprint arXiv:2608.11739, 2026. URL <https://arxiv.org/abs/2608.11739>.
- **[30]** Danny Driess, Jost Tobias Springenberg, Brian Ichter, Lili Yu, Adrian Li-Bell, Karl Pertsch, Allen Z Ren, Homer Walke, Quan Vuong, Lucy Xiaoyang Shi, et al. Knowledge insulating vision-language-action models: Train fast, run fast, generalize better. In Proceedings of the 37th Conference on Neural Information Processing Systems (NeurIPS), 2025.
- **[31]** Wei Wu, Fan Lu, Yunnan Wang, Shuai Yang, Shi Liu, Fangjing Wang, Qian Zhu, He Sun, Yong Wang, Shuailei Ma, et al. A pragmatic vla foundation model. arXiv preprint arXiv:2601.18692, 2026.
- **[32]** Rui Cai, Jun Guo, Xinze He, Piaopiao Jin, Jie Li, Bingxuan Lin, Futeng Liu, Wei Liu, Fei Ma, Kun Ma, et al. Xiaomi-robotics-0: An open-sourced vision-language-action model with real-time execution. arXiv preprint arXiv:2602.12684, 2026.
- **[33]** Jinliang Zheng, Jianxiong Li, Zhihao Wang, Dongxiu Liu, Xirui Kang, Yuchun Feng, Yinan Zheng, Jiayin Zou, Yilun Chen, Jia Zeng, et al. X-vla: Soft-prompted transformer as scalable cross-embodiment vision-language-action model. arXiv preprint arXiv:2510.10274, 2025.
- **[34]** Johan Bjorck et al. Gr00t n1: An open foundation model for generalist humanoid robots. arXiv preprint arXiv:2503.14734, 2025.
- **[35]** Colin Raffel, Noam Shazeer, Adam Roberts, Katherine Lee, Sharan Narang, Michael Matena, Yanqi Zhou, Wei Li, and Peter J. Liu. Exploring the limits of transfer learning with a unified text-to-text transformer. Journal of Machine Learning Research, 21(140):1–67, 2020. URL <http://jmlr.org/papers/v21/20-074.html>.
- **[36]** Alec Radford, Jong Wook Kim, Chris Hallacy, Aditya Ramesh, Gabriel Goh, Sandhini Agarwal, Girish Sastry, Amanda Askell, Pamela Mishkin, Jack Clark, Gretchen Krueger, and Ilya Sutskever. Learning transferable visual models from natural language supervision. In International Conference on Machine Learning (ICML), volume 139, pages 8748–8763, 2021.
- **[37]** Yilun Du, Mengjiao Yang, Bo Dai, Hanjun Dai, Ofir Nachum, Joshua B. Tenenbaum, Dale Schuurmans, and Pieter Abbeel. Learning universal policies via text-guided video generation. Advances in Neural Information Processing Systems (NeurIPS), 2023.
- **[38]** Hongtao Wu, Ya Jing, Chilam Cheang, Guangzeng Chen, Jiafeng Xu, Xinghang Li, Minghuan Liu, Hang Li, and Tao Kong. Unleashing large-scale video generative pre-training for visual robot manipulation. International Conference on Learning Representations (ICLR), 2024.
- **[39]** Chi-Lam Cheang, Guangzeng Chen, Ya Jing, Tao Kong, Hang Li, Yifeng Li, Yuxiao Liu, Hongtao Wu, Jiafeng Xu, Yichu Yang, Hanbo Zhang, and Minzhao Zhu. Gr-2: A generative video-language-action model with web-scale knowledge for robot manipulation. arXiv preprint arXiv:2410.06158, 2024.
- **[40]** Yuqi Wang, Xinghang Li, Wenxuan Wang, Junbo Zhang, Yingyan Li, Yuntao Chen, Xinlong Wang, and Zhaoxiang Zhang. Unified vision-language-action model. In International Conference on Learning Representations, volume 2026, pages 80929–80944, 2026.
- **[41]** Chuning Zhu, Raymond Yu, Siyuan Feng, Benjamin Burchfiel, Paarth Shah, and Abhishek Gupta. Unified world models: Coupling video and action diffusion for pretraining on large robotic datasets. arXiv preprint arXiv:2504.02792, 2025.
- **[42]** Yanjiang Guo, Haodong Yan, Zhide Zhong, Zhongru Zhang, Qingyuan Yang, Qingzhou Lu, Xiaoyu Chen, Yen-Jen Wang, Shuying Deng, Chenghan Yang, et al. Video prediction policy 2: Predict better, act better. arXiv preprint arXiv:2610.10270, 2026.
- **[43]** Yue Liao, Pengfei Zhou, Siyuan Huang, Donglin Yang, Shengcong Chen, Yuxin Jiang, Yue Hu, Si Liu, Jianlan Luo, Liliang Chen, et al. Genie envisioner: A unified world foundation platform for robotic manipulation. In International Conference on Learning Representations, volume 2026, pages 88446– 88463, 2026.
- **[44]** Seonghyeon Ye, Yunhao Ge, Kaiyuan Zheng, Shenyuan Gao, Sihyun Yu, George Kurian, Suneel Indupuru, You Liang Tan, Chuning Zhu, Jiannan Xiang, et al. World action models are zero-shot policies. arXiv preprint arXiv:2602.15922, 2026.
- **[45]** Zhaochong An, Fei Zhang, Menglin Jia, Duncan Frost, Zijian Zhou, Yikai Wang, Xudong Wang, Aditya Patel, Belinda Zeng, Tao Xiang, et al. Native action-prior learning from videos for world action models. arXiv preprint arXiv:2610.03391, 2026.
- **[46]** Qihang Zhang, Lin Li, Luyao Zhang, Shuai Yang, Yiming Luo, Shuaiting Li, Ruilin Wang, Junke Wang, Jiahao Shao, Gangwei Xu, et al. Native video-action pretraining for generalizable robot control. arXiv preprint arXiv:2607.08639, 2026.
- **[47]** Jacky Liang, Wenlong Huang, Fei Xia, Peng Xu, Karol Hausman, Brian Ichter, Pete Florence, and Andy Zeng. Code as policies: Language model programs for embodied control. In 2023 IEEE International Conference on Robotics and Automation (ICRA), pages 9493–9500. IEEE, 2023.
- **[48]** Ishika Singh, Valts Blukis, Arsalan Mousavian, Ankit Goyal, Danfei Xu, Jonathan Tremblay, Dieter Fox, Jesse Thomason, and Animesh Garg. Progprompt: Generating situated robot task plans using large language models. In 2023 IEEE International Conference on Robotics and Automation (ICRA), pages 11523–11530. IEEE, 2023.
- **[49]** Sai Vemprala, Rogerio Bonatti, Arthur Bucker, and Ashish Kapoor. Chatgpt for robotics: Design principles and model abilities. IEEE Access, 2024.
- **[50]** OpenAI. GPT-6 Astra system card. Technical report, OpenAI, September 2026. URL <https://deploymentsafety.openai.com/gpt-6-astra>.
- **[51]** Anthropic. Claude Fable 5.1 & Claude Mythos 5.1 system card. Technical report, Anthropic, September 2026. URL <https://www.anthropic.com/claude-fable-5-1-mythos-5-1-system-card>.
- **[52]** OpenAI. Introducing GPT-6.2 Astra and Sol, 2026. introducing-gpt-6-2-astra-sol/. URL <https://openai.com/index/>
- **[53]** Anthropic. Claude Fable 5.2 and Mythos 5.2, November 2026. URL <https://www.anthropic.com/claude-fable-and-mythos-5-2>.
- **[54]** Koray Kavukcuoglu. Introducing Gemini 4 Neon. Google Blog, November 2026. URL <https://blog.google/innovation-and-ai/models-and-research/gemini-models/introducing-gemini-4-neon/>.
- **[55]** Teyun Kwon, Norman Di Palo, and Edward Johns. Language models as zero-shot trajectory generators. arXiv preprint arXiv:2310.11604, 2023.
- **[56]** Letian Fu, Justin Yu, Karim El-Refai, Ethan Kou, Haoru Xue, Huang Huang, Wenli Xiao, Li Fei-Fei, Guanya Shi, Jiajun Wu, S. Shankar Sastry, Yuke Zhu, Ken Goldberg, and Linxi Fan. CaP-X: A framework for benchmarking and improving coding agents for robot manipulation. In International Conference on Machine Learning (ICML), 2026.
- **[57]** Wenlong Huang, Chen Wang, Ruohan Zhang, Yunzhu Li, Jiajun Wu, and Li Fei-Fei. Voxposer: Composable 3d value maps for robotic manipulation with language models. arXiv preprint arXiv:2307.05973, 2023.
- **[58]** Wenlong Huang, Chen Wang, Yunzhu Li, Ruohan Zhang, and Li Fei-Fei. Rekep: Spatio-temporal reasoning of relational keypoint constraints for robotic manipulation. arXiv preprint arXiv:2409.01652, 2024.
- **[59]** Fangchen Liu, Kuan Fang, Pieter Abbeel, and Sergey Levine. Moka: Open-vocabulary robotic manipulation through mark-based visual prompting. In First Workshop on Vision-Language Models for Navigation and Manipulation at ICRA 2024, 2024.
- **[60]** Michael Ahn, Anthony Brohan, Noah Brown, Yevgen Chebotar, Omar Cortes, Byron David, Chelsea Finn, Chuyuan Fu, Keerthana Gopalakrishnan, Karol Hausman, et al. Do as I can, not as I say: Grounding language in robotic affordances. arXiv preprint arXiv:2204.01691, 2022.
- **[61]** Lucy Xiaoyang Shi, Brian Ichter, Michael Equi, Liyiming Ke, Karl Pertsch, Quan Vuong, James Tanner, Anna Walling, Haohuan Wang, Niccolo Fusai, et al. Hi robot: Open-ended instruction following with hierarchical vision-language-action models. arXiv preprint arXiv:2502.19417, 2025.
- **[62]** Gemini Robotics Team. Gemini robotics 1.5: Pushing the frontier of generalist robots with advanced embodied reasoning, thinking, and motion transfer. arXiv preprint arXiv:2510.03342, 2025.
- **[63]** Wenbo Zhang, Kaixuan Wang, Yutao Ouyang, Xiaoyu Huang, Liyang Li, Kailun Su, Weiyang Jin, Wenhao Chai, Haotian Liang, Zhiyang Dou, et al. An unexpected robot policy: Early evaluations of gpt-6 astra on robodojo and beyond. arXiv preprint arXiv:2609.24170, 2026.
- **[64]** Tianyuan Yuan, Zibin Dong, Yicheng Liu, and Hang Zhao. Fast-wam: Do world action models need test-time future imagination? arXiv preprint arXiv:2603.16666, 2026.
- **[65]** Niket Agarwal, Arslan Ali, Jon Allen, Martin Antolini, Adeline Aubame, Alisson Azzolini, Junjie Bai, Maciej Bala, Yogesh Balaji, Josh Bapst, et al. Cosmos 3: Omnimodal world models for physical ai. arXiv preprint arXiv:2606.02800, 2026.
- **[66]** Perceptron. Isaac 0.5: Percepts Scale Control, 2026. pub-d90b81cad7254a1aa6b148ac18153c0c.r2.dev/isaac-0.5.pdf. Technical report. URL https://
- **[67]** FAR Technical Staff. Far-1: A robotics-native omni-model. arXiv preprint arXiv:2612.06623, 2026. URL <https://arxiv.org/abs/2612.06623>.
- **[68]** Jason Wei, Xuezhi Wang, Dale Schuurmans, Maarten Bosma, Fei Xia, Ed Chi, Quoc V Le, Denny Zhou, et al. Chain-of-thought prompting elicits reasoning in large language models. Advances in neural information processing systems, 35:24824–24837, 2022.
- **[69]** Takeshi Kojima, Shixiang Shane Gu, Machel Reid, Yutaka Matsuo, and Yusuke Iwasawa. Large language models are zero-shot reasoners. In Advances in Neural Information Processing Systems (NeurIPS), 2022.
- **[70]** Charlie Snell, Jaehoon Lee, Kelvin Xu, and Aviral Kumar. Scaling LLM test-time compute optimally can be more effective than scaling parameters for reasoning. In International Conference on Learning Representations (ICLR), 2025.
- **[71]** Niklas Muennighoff, Zitong Yang, Weijia Shi, Xiang Lisa Li, Li Fei-Fei, Hannaneh Hajishirzi, Luke Zettlemoyer, Percy Liang, Emmanuel Candès, and Tatsunori Hashimoto. s1: Simple test-time scaling. arXiv preprint arXiv:2501.19393, 2025.
- **[72]** Aaron Jaech, Adam Kalai, Adam Lerer, Adam Richardson, Ahmed El-Kishky, Aiden Low, Alec Helyar, Aleksander Madry, Alex Beutel, Alex Carney, et al. Openai o1 system card. arXiv preprint arXiv:2412.16720, 2024.
- **[73]** Daya Guo, Dejian Yang, Haowei Zhang, et al. DeepSeek-R1 incentivizes reasoning in LLMs through reinforcement learning. Nature, 645:633–638, 2025. doi: 10.1038/s41586-025-09422-z.
- **[74]** Suneel Belkhale, Tianli Ding, Ted Xiao, Pierre Sermanet, Quan Vuong, Jonathan Tompson, Yevgen Chebotar, Debidatta Dwibedi, and Dorsa Sadigh. Rt-h: Action hierarchies using language. arXiv preprint arXiv:2403.01823, 2024.
- **[75]** Qingqing Zhao, Yao Lu, Moo Jin Kim, Zipeng Fu, Zhuoyang Zhang, Yecheng Wu, Zhaoshuo Li, Qianli Ma, Song Han, Chelsea Finn, et al. Cot-vla: Visual chain-of-thought reasoning for vision-language-action models. Computer Vision and Pattern Recognition (CVPR), 2025.
- **[76]** Chi-Pin Huang, Yueh-Hua Wu, Min-Hung Chen, Yu-Chiang Frank Wang, and Fu-En Yang. ThinkAct: Vision-language-action reasoning via reinforced visual latent planning. In Advances in Neural Information Processing Systems (NeurIPS), 2025.
- **[77]** Marcel Torne, Andy Tang, Yuejiang Liu, and Chelsea Finn. Learning long-context diffusion policies via past-token prediction. arXiv preprint arXiv:2505.09561, 2025.
- **[78]** Hao Shi, Bin Xie, Yingfei Liu, Lin Sun, Fengrong Liu, Tiancai Wang, Erjin Zhou, Haoqiang Fan, Xiangyu Zhang, and Gao Huang. Memoryvla: Perceptual-cognitive memory in vision-language-action models for robotic manipulation. arXiv preprint arXiv:2508.19236, 2025.
- **[79]** Max Sobol Mark, Jacky Liang, Maria Attarian, Chuyuan Fu, Debidatta Dwibedi, Aviral Kumar, and Dhruv Shah. BPP: Long-context robot imitation learning by focusing on key history frames. arXiv preprint arXiv:2602.15010, 2026.
- **[80]** Abhinav Agarwal, Adam Wei, Taylan Kargin, Michael Zeng, Cole Becker, Arif Kerem Dayi, Pablo Parrilo, Asuman Ozdaglar, and Russ Tedrake. Training and evaluating diffusion policies with long context lengths, 2026. URL <https://arxiv.org/abs/2606.16447>.
- **[81]** Michael Zeng, Abhinav Agarwal, Ajay Bati, Brian Lee, Siddharth Ancha, and Russ Tedrake. Revisiting open-loop execution in robotics: Toward reactive, higher-performing policies. arXiv preprint arXiv:2608.15938, 2026.
- **[82]** Marcel Torne, Karl Pertsch, Homer Walke, Kyle Vedder, Suraj Nair, Brian Ichter, Allen Z Ren, Haohuan Wang, Jiaming Tang, Kyle Stachowicz, et al. Mem: Multi-scale embodied memory for vision language action models. arXiv preprint arXiv:2603.03596, 2026.
- **[83]** Yunhai Feng, Jiaming Han, Zhuoran Yang, Xiangyu Yue, Sergey Levine, and Jianlan Luo. Reflective planning: Vision-language models for multi-stage long-horizon robotic manipulation. In Conference on Robot Learning (CoRL), volume 305 of PMLR, 2025.
- **[84]** Wenlong Huang, Fei Xia, Ted Xiao, Harris Chan, Jacky Liang, Pete Florence, Andy Zeng, Jonathan Tompson, Igor Mordatch, Yevgen Chebotar, et al. Inner monologue: Embodied reasoning through planning with language models. In Conference on Robot Learning (CoRL), 2022.
- **[85]** Aviral Kumar, Anikait Singh, Frederik Ebert, Mitsuhiko Nakamoto, Yanlai Yang, Chelsea Finn, and Sergey Levine. Pre-training for robots: Offline reinforcement learning enables learning new tasks from a handful of trials. In Proceedings of Robotics: Science and Systems (RSS), 2023. doi: 10.15607/RSS.2023.XIX.019.
- **[86]** Yevgen Chebotar, Quan Vuong, Alex Irpan, Karol Hausman, Fei Xia, Yao Lu, Aviral Kumar, Tianhe Yu, Alexander Herzog, Karl Pertsch, Keerthana Gopalakrishnan, Julian Ibarz, Ofir Nachum, Sumedh Sontakke, Grecia Salazar, Huong T Tran, Jodilyn Peralta, Clayton Tan, Deeksha Manjunath, Jaspiar Singh, Brianna Zitkovich, Tomas Jackson, Kanishka Rao, Chelsea Finn, and Sergey Levine. Q-transformer: Scalable offline reinforcement learning via autoregressive q-functions. In Proceedings of the 7th Conference on Robot Learning (CoRL), 2023.
- **[87]** Mitsuhiko Nakamoto, Yuexiang Zhai, Anikait Singh, Max Sobol Mark, Yi Ma, Chelsea Finn, Aviral Kumar, and Sergey Levine. Cal-ql: Calibrated offline rl pre-training for efficient online fine-tuning. In Advances in Neural Information Processing Systems (NeurIPS), volume 36, 2023. doi: 10.52202/ 075280-2719.
- **[88]** Jingyun Yang, Max Sobol Mark, Brandon Vu, Archit Sharma, Jeannette Bohg, and Chelsea Finn. Robot fine-tuning made easy: Pre-training rewards and policies for autonomous real-world reinforcement learning. In Proceedings of the 2024 IEEE International Conference on Robotics and Automation (ICRA), 2024. doi: 10.1109/ICRA57147.2024.10610421.
- **[89]** Konstantinos Bousmalis, Giulia Vezzani, Dushyant Rao, Coline Devin, Alex X Lee, Maria Bauza, Todor Davchev, Yuxiang Zhou, Agrim Gupta, Akhil Raju, et al. Robocat: A self-improving foundation agent for robotic manipulation. arXiv preprint arXiv:2306.11706, 2023.
- **[90]** Guanxing Lu, Wenkai Guo, Chubin Zhang, Yuheng Zhou, Haonan Jiang, Zifeng Gao, Yansong Tang, and Ziwei Wang. Vla-rl: Towards masterful and general robotic manipulation with scalable reinforcement learning. arXiv preprint, arXiv:2505.18719, 2025.
- **[91]** Haozhan Li, Yuxin Zuo, Jiale Yu, Yuhao Zhang, Zhaohui Yang, Kaiyan Zhang, Xuekai Zhu, Yuchen Zhang, Tianxing Chen, Ganqu Cui, Dehui Wang, Dingxiang Luo, Yuchen Fan, Youbang Sun, Jia Zeng, Jiangmiao Pang, Shanghang Zhang, Yu Wang, Yao Mu, Bowen Zhou, and Ning Ding. Simplevla-rl: Scaling vla training via reinforcement learning. arXiv preprint arXiv:2509.09674, 2025.
- **[92]** Kang Chen, Zhihao Liu, Tonghe Zhang, Zhen Guo, Si Xu, Hao Lin, Hongzhi Zang, Quanlu Zhang, Zhaofei Yu, Guoliang Fan, Tiejun Huang, Yu Wang, and Chao Yu. $\pi_{\text{rl}}$: Online rl fine-tuning for flow-based vision-language-action models. arXiv preprint, arXiv:2510.25889, 2025.
- **[93]** Seyed Kamyar Ghasemipour, Ayzaan Wahid, Jonathan Tompson, Pannag Sanketi, and Igor Mordatch. Self-improving embodied foundation models. arXiv preprint arXiv:2509.15155, 2025.
- **[94]** Andrew Wagenmaker, Mitsuhiko Nakamoto, Yunchu Zhang, Seohong Park, Waleed Yagoub, Anusha Nagabandi, Abhishek Gupta, and Sergey Levine. Steering your diffusion policy with latent space reinforcement learning. In Proceedings of the 9th Conference on Robot Learning (CoRL), 2025.
- **[95]** Max Sobol Mark, Tian Gao, Georgia Gabriela Sampaio, Mohan Kumar Srirama, Archit Sharma, Chelsea Finn, and Aviral Kumar. Policy-agnostic rl: Offline rl and online rl fine-tuning of any class and backbone. arXiv preprint arXiv:2412.06685, 2024.
- **[96]** Mitsuhiko Nakamoto, Oier Mees, Aviral Kumar, and Sergey Levine. Steering your generalists: Improving robotic foundation models via value guidance. In Conference on Robot Learning, pages 4996–5013. PMLR, 2025.
- **[97]** Dongchi Huang, Zhirui Fang, Tianle Zhang, Yihang Li, Lin Zhao, and Chunhe Xia. Co-rft: Efficient fine-tuning of vision-language-action models through chunked offline reinforcement learning. arXiv preprint, arXiv:2508.02219, 2025.
- **[98]** Michal Korniak, Marco Bagatella, Ralf Römer, Michal Nauman, Yarden As, Pranav Vignesh, Manan Agarwal, Leander Diaz-Bone, Piotr Zalewski, Mikołaj Czarnecki, Lenart Treven, Shashwat Saxena, Sreyas Venkataraman, Sarvesh Patil, Zhiyuan Zhou, Daniel Marta, Oier Mees, Nur Muhammad Mahi Shafiullah, Carmelo Sferrazza, Bhavya Sukhija, Angela P. Schoellig, Andreas Krause, Max Simchowitz, and Andrew Wagenmaker. Reinforcement learning enables scaling generalist robot policy improvement, 2026. URL <https://arxiv.org/abs/2611.06905>.
- **[99]** Aviral Kumar, Xue Bin Peng, and Sergey Levine. Reward-conditioned policies. CoRR, abs/1912.13465, 2019.
- **[100]** Lili Chen, Kevin Lu, Aravind Rajeswaran, Kimin Lee, Aditya Grover, Michael Laskin, Pieter Abbeel, Aravind Srinivas, and Igor Mordatch. Decision transformer: Reinforcement learning via sequence modeling. In Advances in Neural Information Processing Systems (NeurIPS), volume 34, 2021.
- **[101]** Jakub Grudzien Kuba, Pieter Abbeel, and Sergey Levine. Advantage-conditioned diffusion: Offline rl via generalization, 2023.
- **[102]** Kevin Frans, Seohong Park, Pieter Abbeel, and Sergey Levine. Diffusion guidance is a controllable policy improvement operator. arXiv preprint arXiv:2505.23458, 2025.
- **[103]** Mingxuan Yan, Litian Gong, Dihong Huang, Zhixu Li, Tianyu Zhang, Wenqian Zhang, Hefeifei Jiang, Peihao Li, Jian Zhang, Mengfei Zhao, et al. What matters in quality-aware vla pretraining: A benchmark and empirical study. arXiv preprint arXiv:2610.18869, 2026.
- **[104]** Rushuai Yang, Zhiyuan Feng, Tianxiang Zhang, Kaixin Wang, Chuheng Zhang, Li Zhao, Xiu Su, Yi Chen, and Jiang Bian. Discover, learn, and reinforce: Scaling vision-language-action pretraining with diverse rl-generated trajectories, 2025. URL <https://arxiv.org/abs/2511.19528>.
- **[105]** Tinghao Yi, Quantao Yang, and Enhong Chen. Actionx: pre-training action experts with reinforcement learning for vision-language action models. Frontiers in Neurorobotics, 2026.
- **[106]** Yi Wang, Xinchen Li, Pengwei Xie, Pu Yang, Buqing Nie, Yunuo Cai, Qinglin Zhang, Chendi Qu, Jeffrey Wu, Jianheng Song, Xinlin Ren, Jingshun Huang, Mingjie Pan, Siyuan Feng, Zhi Chen, and Jianlan Luo. Learning while deploying: Fleet-scale reinforcement learning for generalist robot policies, 2026. URL <https://arxiv.org/abs/2605.00416>.
- **[107]** An Yang, Anfeng Li, Baosong Yang, Beichen Zhang, Binyuan Hui, Bo Zheng, Bowen Yu, Chang Gao, Chengen Huang, Chenxu Lv, et al. Qwen3 technical report. arXiv preprint arXiv:2505.09388, 2025.
- **[108]** Weixin Liang, Lili Yu, Liang Luo, Srinivasan Iyer, Ning Dong, Chunting Zhou, Gargi Ghosh, Mike Lewis, Wen-tau Yih, Luke Zettlemoyer, et al. Mixture-of-transformers: A sparse and scalable architecture for multi-modal foundation models. arXiv preprint arXiv:2411.04996, 2024.
- **[109]** Xiaohua Zhai, Alexander Kolesnikov, Neil Houlsby, and Lucas Beyer. Scaling vision transformers. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 12104–12113, 2022.
- **[110]** Mostafa Dehghani, Basil Mustafa, Josip Djolonga, Jonathan Heek, Matthias Minderer, Mathilde Caron, Andreas Steiner, Joan Puigcerver, Robert Geirhos, Ibrahim Alabdulmohsin, Avital Oliver, Piotr Padlewski, Alexey Gritsenko, Mario Lučić, and Neil Houlsby. Patch n’ pack: Navit, a vision transformer for any aspect ratio and resolution, 2023. URL <https://arxiv.org/abs/2307.06304>.
- **[111]** Jiahui Yu, Zirui Wang, Vijay Vasudevan, Legg Yeung, Mojtaba Seyedhosseini, and Yonghui Wu. Coca: Contrastive captioners are image-text foundation models, 2022. URL <https://arxiv.org/abs/2205.01917>.
- **[112]** Yuvan Sharma, Dantong Niu, Anirudh Pai, Zekai Wang, Zhuoyang Liu, Baifeng Shi, Stefano Saravalle, Boning Shao, Ruijie Zheng, Jing Wang, Konstantinos Kallidromitis, Yusuke Kato, Fabio Galasso, Yuke Zhu, Danfei Xu, Linxi Jim Fan, Jitendra Malik, Trevor Darrell, and Roei Herzig. Contrastive action-image pre-training for visuomotor control. arXiv preprint arXiv:2606.17256, 2026. URL <https://arxiv.org/abs/2606.17256>.
- **[113]** Guangxuan Xiao, Yuandong Tian, Beidi Chen, Song Han, and Mike Lewis. Efficient streaming language models with attention sinks, 2024. URL <https://arxiv.org/abs/2309.17453>.
- **[114]** Zichuan Fu, Wentao Song, Yejing Wang, Xian Wu, Yefeng Zheng, Yingying Zhang, Derong Xu, Xuetao Wei, Tong Xu, and Xiangyu Zhao. Sliding window attention training for efficient large language models, 2025. URL <https://arxiv.org/abs/2502.18845>.
- **[115]** Team Wan, Ang Wang, Baole Ai, Bin Wen, Chaojie Mao, Chen-Wei Xie, Di Chen, Feiwu Yu, Haiming Zhao, Jianxiao Yang, et al. Wan: Open and advanced large-scale video generative models. arXiv preprint arXiv:2503.20314, 2025.
- **[116]** Yaron Lipman, Ricky T. Q. Chen, Heli Ben-Hamu, Maximilian Nickel, and Matthew Le. Flow matching for generative modeling. In The Eleventh International Conference on Learning Representations, 2023. URL <https://openreview.net/forum?id=PqvMRDCJT9t>.
- **[117]** Moo Jin Kim, Yihuai Gao, Tsung-Yi Lin, Yen-Chen Lin, Yunhao Ge, Grace Lam, Percy Liang, Shuran Song, Ming-Yu Liu, Chelsea Finn, et al. Cosmos policy: Fine-tuning video models for visuomotor control and planning. arXiv preprint arXiv:2601.16163, 2026.
- **[118]** Junsong Chen, Jincheng Yu, Chongjian Ge, Lewei Yao, Enze Xie, Zhongdao Wang, James Kwok, Ping Luo, Huchuan Lu, and Zhenguo Li. PixArt-$\alpha$: Fast training of diffusion transformer for photorealistic text-to-image synthesis. In International conference on learning representations, volume 2024, pages 57611–57640, 2024.
- **[119]** J Su, Y Lu, S Pan, A Murtadha, B Wen, and Y Liu Roformer. Enhanced transformer with rotary position embedding., 2021. DOI: <https://doi>. org/10.1016/j. neucom, 2023.
- **[120]** Hila Chefer, Patrick Esser, Dominik Lorenz, Dustin Podell, Vikash Raja, Vinh Tong, Antonio Torralba, and Robin Rombach. Self-supervised flow matching for scalable multi-modal synthesis. arXiv preprint arXiv:2603.06507, 2026.
- **[121]** Jian Chen, Yesheng Liang, and Zhijian Liu. Dflash: Block diffusion for flash speculative decoding. arXiv preprint arXiv:2602.06036, 2026.
- **[122]** Robocurve. Inspect robots: The open-source evaluation framework for physical ai, 2026. URL <https://github.com/robocurve/inspect-robots>.
- **[123]** Qwen Team. Qwen3.6-27B: Flagship-level coding in a 27B dense model, April 2026. URL https: //qwen.ai/blog?id=qwen3.6-27b.
- **[124]** Qwen Team. Qwen3.5: Towards native multimodal agents, February 2026. URL <https://qwen.ai/blog?id=qwen3.5>.
- **[125]** Dayu Xia, Yue Shi, Yao Mu, Huiting Ji, Chaofan Ma, Yingjie Zhou, Jiezhang Cao, Hua Chen, Yang Liu, and Guangtao Zhai. Robo2Process: Benchmarking and Learning Process-Aware Understanding in Vision-Language Robotic Manipulation. arXiv preprint arXiv:2606.13040, 2026.
- **[126]** Hao Li, Zi-han Ding, Shuai Yang, Yilun Chen, Yang Tian, Xiaolin Hu, Tai Wang, Dahua Lin, Feng Zhao, Si Liu, et al. Robointer: A holistic intermediate representation suite towards robotic manipulation. In International Conference on Learning Representations, volume 2026, pages 113314–113381, 2026.
- **[127]** Zewei Ye, Weifeng Lu, Minghao Ye, Tao Lin, Shuo Yang, Junchi Yan, and Bo Zhao. RoboFAC: A Comprehensive Framework for Robotic Failure Analysis and Correction. arXiv preprint arXiv:2505.12224, 2025.
- **[128]** Lu Qiu, Yi Chen, Yuying Ge, Yixiao Ge, Ying Shan, and Xihui Liu. EgoPlan-Bench2: A Benchmark for Multimodal Large Language Model Planning in Real-World Scenarios. arXiv preprint arXiv:2412.04447, 2024.
- **[129]** Gueter Josmy Faure, Min-Hung Chen, Jia-Fong Yeh, Hung-Ting Su, and Winston H. Hsu. FineBench: Benchmarking and Enhancing Vision-Language Models for Fine-grained Human Activity Understanding. arXiv preprint arXiv:2605.19846, 2026.
- **[130]** Jihan Yang, Shusheng Yang, Anjali W Gupta, Rilyn Han, Li Fei-Fei, and Saining Xie. Thinking in space: How multimodal large language models see, remember, and recall spaces. In 2025 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), pages 10632–10643. IEEE, 2025.
- **[131]** Chan Hee Song, Valts Blukis, Jonathan Tremblay, Stephen Tyree, Yu Su, and Stan Birchfield. Robospatial: Teaching spatial understanding to 2d and 3d vision-language models for robotics. In 2025 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), pages 15768–15780. IEEE, 2025.
- **[132]** Shengbang Tong, Ellis Brown, Penghao Wu, Sanghyun Woo, Manoj Middepogu, Sai Charitha Akula, Jihan Yang, Shusheng Yang, Adithya Iyer, Xichen Pan, Ziteng Wang, Rob Fergus, Yann LeCun, and Saining Xie. Cambrian-1: A Fully Open, Vision-Centric Exploration of Multimodal LLMs. arXiv preprint arXiv:2406.16860, 2024.
- **[133]** Mengfei Du, Binhao Wu, Zejun Li, Xuanjing Huang, and Zhongyu Wei. EmbSpatial-Bench: Benchmarking Spatial Understanding for Embodied Tasks with Large Vision-Language Models. arXiv preprint arXiv:2406.05756, 2024.
- **[134]** Arijit Ray, Jiafei Duan, Ellis Brown, Reuben Tan, Dina Bashkirova, Rose Hendrix, Kiana Ehsani, Aniruddha Kembhavi, Bryan A. Plummer, Ranjay Krishna, Kuo-Hao Zeng, and Kate Saenko. SAT: Dynamic Spatial Aptitude Training for Multimodal Language Models. arXiv preprint arXiv:2412.07755, 2024.
- **[135]** Yifu Yuan, Haiqin Cui, Yibin Chen, Zibin Dong, Fei Ni, Longxin Kou, Jinyi Liu, Pengyi Li, Yan Zheng, and Jianye Hao. From seeing to doing: Bridging reasoning and decision for robotic manipulation. In International Conference on Learning Representations, volume 2026, pages 129927–129960, 2026.
- **[136]** Wentao Yuan, Jiafei Duan, Valts Blukis, Wilbert Pumacay, Ranjay Krishna, Adithyavairavan Murali, Arsalan Mousavian, and Dieter Fox. RoboPoint: A Vision-Language Model for Spatial Affordance Prediction for Robotics. arXiv preprint arXiv:2406.10721, 2024.
- **[137]** Chao Xu, Yixin Chen, He Wang, Song-Chun Zhu, Yixin Zhu, and Siyuan Huang. PartAfford: Part-level Affordance Discovery from 3D Objects. arXiv preprint arXiv:2202.13519, 2022.
- **[138]** Haotian Xue, Yunhao Ge, Yu Zeng, Zhaoshuo Li, Ming-Yu Liu, Yongxin Chen, and Jiaojiao Fan. Point-It-Out: Benchmarking Embodied Reasoning for Vision Language Models in Multi-Stage Visual Grounding. arXiv preprint arXiv:2509.25794, 2025.
- **[139]** Enshen Zhou, Jingkun An, Cheng Chi, Yi Han, Shanyu Rong, Chi Zhang, Pengwei Wang, Zhongyuan Wang, Tiejun Huang, Lu Sheng, and Shanghang Zhang. RoboRefer: Towards Spatial Referring with Reasoning in Vision-Language Models for Robotics. arXiv preprint arXiv:2506.04308, 2025.
- **[140]** Yuhao Lu, Yixuan Fan, Beixing Deng, Fangfu Liu, Yali Li, and Shengjin Wang. VL-Grasp: a 6-Dof Interactive Grasp Policy for Language-Oriented Objects in Cluttered Indoor Scenes. arXiv preprint arXiv:2308.00640, 2023.
- **[141]** Long Cheng, Jiafei Duan, Yi Ru Wang, Haoquan Fang, Boyang Li, Yushan Huang, Elvis Wang, Ainaz Eftekhar, Jason Lee, Wentao Yuan, Rose Hendrix, Noah A. Smith, Fei Xia, Dieter Fox, and Ranjay Krishna. PointArena: Probing Multimodal Grounding Through Language-Guided Pointing. arXiv preprint arXiv:2505.09990, 2025.
- **[142]** Yipu Wang, Yuheng Ji, Yuyang Liu, Enshen Zhou, Ziqiang Yang, Yuxuan Tian, Ziheng Qin, Yue Liu, Huajie Tan, Cheng Chi, Zhiyuan Ma, Daniel Dajun Zeng, and Xiaolong Zheng. Towards Cross-View Point Correspondence in Vision-Language Models. arXiv preprint arXiv:2512.04686, 2025.
- **[143]** Qineng Wang, Baiqiao Yin, Pingyue Zhang, Jianshu Zhang, Kangrui Wang, Zihan Wang, Jieyu Zhang, Keshigeyan Chandrasegaran, Han Liu, Ranjay Krishna, Saining Xie, Jiajun Wu, Li Fei-Fei, and Manling Li. MindCube: Spatial Mental Modeling from Limited Views. arXiv preprint arXiv:2506.21458, 2025.
- **[144]** Dingming Li, Hongxing Li, Zixuan Wang, Yuchen Yan, Hang Zhang, Siqi Chen, Guiyang Hou, Shengpei Jiang, Wenqi Zhang, Yongliang Shen, Weiming Lu, and Yueting Zhuang. ViewSpatial-Bench: Evaluating Multi-perspective Spatial Localization in Vision-Language Models. arXiv preprint arXiv:2505.21500, 2025.
- **[145]** Xingyu Fu, Yushi Hu, Bangzheng Li, Yu Feng, Haoyu Wang, Xudong Lin, Dan Roth, Noah A. Smith, Wei-Chiu Ma, and Ranjay Krishna. BLINK: Multimodal Large Language Models Can See but Not Perceive. arXiv preprint arXiv:2404.12390, 2024.
- **[146]** Wufei Ma, Haoyu Chen, Guofeng Zhang, Yu-Cheng Chou, Jieneng Chen, Celso M de Melo, and Alan Yuille. 3DSRBench: A Comprehensive 3D Spatial Reasoning Benchmark. arXiv preprint arXiv:2412.07825, 2024.
- **[147]** Sihan Yang, Runsen Xu, Yiman Xie, Sizhe Yang, Mo Li, Jingli Lin, Chenming Zhu, Xiaochen Chen, Haodong Duan, Xiangyu Yue, Dahua Lin, Tai Wang, and Jiangmiao Pang. MMSI-Bench: A Benchmark for Multi-Image Spatial Intelligence. arXiv preprint arXiv:2505.23764, 2025.
- **[148]** Hong Yang and Basura Fernando. ERQA-Plus: A Diagnostic Benchmark for Reasoning in Embodied AI. arXiv preprint arXiv:2606.17639, 2026.
- **[149]** Baoxiong Jia, Ting Lei, Song-Chun Zhu, and Siyuan Huang. EgoTaskQA: Understanding Human Tasks in Egocentric Videos. arXiv preprint arXiv:2210.03929, 2022.
- **[150]** Gemini Robotics Team. Gemini Robotics: Bringing AI into the Physical World. arXiv preprint arXiv:2503.20020, 2025.
- **[151]** Fengzhe Zhou, Jiannan Huang, Jialuo Li, Deva Ramanan, and Humphrey Shi. PAI-Bench: A Comprehensive Benchmark For Physical AI. arXiv preprint arXiv:2512.01989, 2025.
- **[152]** Xintong Hu, Xuhong Huang, Jinyu Zhang, Yutong Yao, Yuchong Sun, Qiuyue Wang, Mingsheng Li, Sicheng Xie, Yitao Liu, Junhao Chen, Yixuan Chen, Yingming Zheng, Shuai Bai, and Tao Yu. FineVLA: Fine-Grained Instruction Alignment for Steerable Vision-Language-Action Policies. arXiv preprint arXiv:2605.27284, 2026.
- **[153]** Yi Liu, Sukai Wang, Dafeng Wei, Xiaowei Cai, Linqing Zhong, Jiange Yang, Guanghui Ren, Jinyu Zhang, Maoqing Yao, Chuankang Li, Xindong He, Liliang Chen, and Jianlan Luo. Unified Embodied VLM Reasoning with Robotic Action via Autoregressive Discretized Pre-training. arXiv preprint arXiv:2512.24125, 2025.
- **[154]** Yulin Luo, Chun-Kai Fan, Menghang Dong, Jiayu Shi, Xiangju Mi, Mengdi Zhao, Bo-Wen Zhang, Cheng Chi, Jiaming Liu, Gaole Dai, Rongyu Zhang, Ruichuan An, Kun Wu, Zhengping Che, Shaoxuan Xie, Guocai Yao, Zhongxia Zhao, Pengwei Wang, Guang Liu, Zhongyuan Wang, Tiejun Huang, and Shanghang Zhang. Robobench: A Comprehensive Evaluation Benchmark for Multimodal Large Language Models as Embodied Brain. arXiv preprint arXiv:2510.17801, 2025.
- **[155]** Liang Chen, Yichi Zhang, Shuhuai Ren, Haozhe Zhao, Zefan Cai, Yuchi Wang, Peiyi Wang, Xiangdi Meng, Tianyu Liu, and Baobao Chang. PCA-Bench: Evaluating Multimodal Large Language Models in Perception-Cognition-Action Chain. arXiv preprint arXiv:2402.15527, 2024.
- **[156]** Yifan Li, Yifan Du, Kun Zhou, Jinpeng Wang, Wayne Xin Zhao, and Ji-Rong Wen. Evaluating Object Hallucination in Large Vision-Language Models. arXiv preprint arXiv:2305.10355, 2023.
- **[157]** Baiqi Li, Kangyi Zhao, Ce Zhang, Chancharik Mitra, Jean de Dieu Nyandwi, and Gedas Bertasius. TimeBlind: A Spatio-Temporal Compositionality Benchmark for Video LLMs. arXiv preprint arXiv:2602.00288, 2026.
- **[158]** Tianrui Guan, Fuxiao Liu, Xiyang Wu, Ruiqi Xian, Zongxia Li, Xiaoyu Liu, Xijun Wang, Lichang Chen, Furong Huang, Yaser Yacoob, Dinesh Manocha, and Tianyi Zhou. HallusionBench: An Advanced Diagnostic Suite for Entangled Language Hallucination and Visual Illusion in Large Vision-Language Models. arXiv preprint arXiv:2310.14566, 2023.
- **[159]** Ling Fu, Zhebin Kuang, Jiajun Song, Mingxin Huang, Biao Yang, Yuzhe Li, Linghao Zhu, Qidi Luo, Xinyu Wang, Hao Lu, et al. Ocrbench v2: An improved benchmark for evaluating large multimodal models on visual text localization and reasoning. Advances in Neural Information Processing Systems, 38, 2026.
- **[160]** Chaoyou Fu, Yuhan Dai, Yongdong Luo, Lei Li, Shuhuai Ren, Renrui Zhang, Zihan Wang, Chenyu Zhou, Yunhang Shen, Mengdan Zhang, Peixian Chen, Yanwei Li, Shaohui Lin, Sirui Zhao, Ke Li, Tong Xu, Xiawu Zheng, Enhong Chen, Caifeng Shan, Ran He, and Xing Sun. Video-MME: The First-Ever Comprehensive Evaluation Benchmark of Multi-modal LLMs in Video Analysis. arXiv preprint arXiv:2405.21075, 2024.
- **[161]** Xiang Yue, Tianyu Zheng, Yuansheng Ni, Yubo Wang, Kai Zhang, Shengbang Tong, Yuxuan Sun, Botao Yu, Ge Zhang, Huan Sun, Yu Su, Wenhu Chen, and Graham Neubig. MMMU-Pro: A More Robust Multi-discipline Multimodal Understanding Benchmark. arXiv preprint arXiv:2409.02813, 2024.
- **[162]** Olga Russakovsky, Jia Deng, Hao Su, Jonathan Krause, Sanjeev Satheesh, Sean Ma, Zhiheng Huang, Andrej Karpathy, Aditya Khosla, Michael Bernstein, Alexander C. Berg, and Li Fei-Fei. ImageNet Large Scale Visual Recognition Challenge. International Journal of Computer Vision, 115(3):211–252, 2015. doi: 10.1007/s11263-015-0816-y. URL <https://doi.org/10.1007/s11263-015-0816-y>.
- **[163]** Raghav Goyal, Samira Ebrahimi Kahou, Vincent Michalski, Joanna Materzyńska, Susanne Westphal, Heuna Kim, Valentin Haenel, Ingo Freund, Peter Yianilos, Moritz Mueller-Freitag, Florian Hoppe, Christian Thurau, Ingo Bax, and Roland Memisevic. The “something something” video database for learning and evaluating visual common sense. In Proceedings of the IEEE International Conference on Computer Vision (ICCV), pages 5843–5851, 2017. doi: 10.1109/ICCV.2017.622. URL https: //doi.org/10.1109/ICCV.2017.622.
- **[164]** Wufei Ma, Guofeng Zhang, Qihao Liu, Guanning Zeng, Adam Kortylewski, Yaoyao Liu, and Alan Yuille. ImageNet3D: Towards general-purpose object-level 3D understanding. In Advances in Neural Information Processing Systems, volume 37, pages 96127–96149, 2024. doi: 10.52202/079017-3046. URL <https://doi.org/10.52202/079017-3046>.
- **[165]** Bolei Zhou, Hang Zhao, Xavier Puig, Sanja Fidler, Adela Barriuso, and Antonio Torralba. Scene parsing through ADE20K dataset. In Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR), pages 5122–5130, 2017. doi: 10.1109/CVPR.2017.544. URL https: //doi.org/10.1109/CVPR.2017.544.
- **[166]** Nathan Silberman, Derek Hoiem, Pushmeet Kohli, and Rob Fergus. Indoor segmentation and support inference from RGBD images. In Computer Vision – ECCV 2012, volume 7576 of Lecture Notes in Computer Science, pages 746–760. Springer, 2012. doi: 10.1007/978-3-642-33715-4_54. URL <https://doi.org/10.1007/978-3-642-33715-4_54>.
- **[167]** Yash Goyal, Tejas Khot, Douglas Summers-Stay, Dhruv Batra, and Devi Parikh. Making the V in VQA matter: Elevating the role of image understanding in visual question answering. In Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR), pages 6325–6334, 2017. doi: 10.1109/CVPR.2017.670. URL <https://doi.org/10.1109/CVPR.2017.670>.
- **[168]** Juhong Min, Jongmin Lee, Jean Ponce, and Minsu Cho. Hyperpixel flow: Semantic correspondence with multi-layer neural features. In Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV), pages 3394–3403, 2019. doi: 10.1109/ICCV.2019.00349. URL <https://doi.org/10.1109/ICCV.2019.00349>.
- **[169]** Anh Nguyen, Dimitrios Kanoulas, Darwin G. Caldwell, and Nikos G. Tsagarakis. Object-based affordances detection with convolutional neural networks and dense conditional random fields. In Proceedings of the IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS), pages 5908–5915, 2017. doi: 10.1109/IROS.2017.8206484. URL <https://doi.org/10.1109/IROS.2017.8206484>.
- **[170]** Austin Myers, Ching L Teo, Cornelia Fermüller, and Yiannis Aloimonos. Affordance detection of tool parts from geometric features. In 2015 IEEE international conference on robotics and automation (ICRA), pages 1374–1381. IEEE, 2015.
- **[171]** Bin Tan, Changjiang Sun, Xiage Qin, Hanat Adai, Zelin Fu, Tianxiang Zhou, Han Zhang, Yinghao Xu, Xing Zhu, Yujun Shen, and Nan Xue. Masked depth modeling for spatial perception. In Computer Vision – ECCV 2026, volume 17009 of Lecture Notes in Computer Science, pages 453–470. Springer, 2026. doi: 10.1007/978-3-032-37035-8_25. URL <https://doi.org/10.1007/978-3-032-37035-8_25>.
- **[172]** Mel Vecerik, Carl Doersch, Yi Yang, Todor Davchev, Yusuf Aytar, Guangyao Zhou, Raia Hadsell, Lourdes Agapito, and Jon Scholz. Robotap: Tracking arbitrary points for few-shot visual imitation. In 2024 IEEE International Conference on Robotics and Automation (ICRA), pages 5397–5403. IEEE, 2024.
- **[173]** Shuai Bai, Yuxuan Cai, Ruizhe Chen, Keqin Chen, Xionghui Chen, Zesen Cheng, Lianghao Deng, Wei Ding, Chang Gao, Chunjiang Ge, et al. Qwen3-vl technical report. arXiv preprint arXiv:2511.21631, 2025.
- **[174]** Michael Tschannen, Alexey Gritsenko, Xiao Wang, Muhammad Ferjad Naeem, Ibrahim Alabdulmohsin, Nikhil Parthasarathy, Talfan Evans, Lucas Beyer, Ye Xia, Basil Mustafa, Olivier Hénaff, Jeremiah Harmsen, Andreas Steiner, and Xiaohua Zhai. SigLIP 2: Multilingual vision-language encoders with improved semantic understanding, localization, and dense features. arXiv preprint arXiv:2502.14786, 2025. URL <https://arxiv.org/abs/2502.14786>.
- **[175]** DeepCybo Team, Yu Bin, Haipeng Cao, Zheng Chang, Kai Chen, Youning Chen, Kailin Deng, Yichao Du, Xiaotong Fu, Haoyang Ge, Yunlong Guo, Chenliu Hao, Jiyan He, Xuguo He, Yakun Hou, Kai Hu, Cong Huang, Tuopusen Huang, Yu Huang, Hong Li, Peize Li, Shijie Lian, Xiaopeng Lin, Yun Lin, Haibao Liu, Haochen Liu, Qiuzhi Liu, Shengcai Liu, Zhiqiang Liu, Tao Luo, Peng Ren, Shuo Ren, Chaoyi Ruan, Zhaolong Shen, Yukun Shi, Qiyuan Su, Yuxuan Tian, Yining Wang, Changti Wu, Hao Wu, Xueyin Xu, Ruoqi Yang, Zhaoyang Yang, Hang Yuan, Zhaoyang Zeng, Hanwen Zhang, Ruimeng Zhang, Yao Zhang, Yibo Zhang, Yuxiang Zhang, Zhirui Zhang, Ziyi Zhang, Zubin Zheng, and Zishen Zhuang. PhysBrain 1.5: From Vision-Language Models to Physical Foundation Models, 2026. URL <https://arxiv.org/abs/2609.14973>.
- **[176]** Yifu Yuan, Yaoting Huang, Xianze Yao, Yutong Li, Shuoheng Zhang, Linqi Han, Pengyi Li, Jiangeng Sun, Wenting Jia, Zhao Zhang, Yuhao Liu, Ruihao Liao, Yucheng Hu, Qiyu Wu, Yuxiao Li, Zibin Dong, Fei Ni, Yan Zheng, Shuyang Gu, Yi Ma, Hongyao Tang, Han Hu, and Jianye Hao. Embodied-R1.5: Evolving Physical Intelligence via Embodied Foundation Models, 2026. URL <https://arxiv.org/abs/2606.11324>.
- **[177]** Xiaoshuai Hao, Lei Zhou, Zhijian Huang, Zhiwen Hou, Yingbo Tang, Lingfeng Zhang, Guang Li, Zheng Lu, Shuhuai Ren, Xianhui Meng, et al. Mimo-embodied: X-embodied foundation model technical report. arXiv preprint arXiv:2511.16518, 2025.
- **[178]** Johan Bjorck, Zhiqi Li, Yunze Man, Jing Wang, An-Chieh Cheng, Sifei Liu, Shihao Wang, Zhiding Yu, Abhishek Badki, Stan Birchfield, Valts Blukis, Yevgen Chebotar, Siyi Chen, Sicong Leng, Yu-Cheng Chou, Tianli Ding, Boyi Li, Zhengyi Luo, Hang Su, Jonathan Tremblay, Tingwu Wang, Bowen Wen, Jimmy Wu, Xianghui Xie, Hanrong Ye, Hongxu Yin, K. R. Zentner, Liangyan Gui, Yu-Xiong Wang, Yuke Zhu, Linxi "Jim" Fan, and Jan Kautz. Vesta: A Generalist Embodied Reasoning Model, 2026. URL <https://arxiv.org/abs/2606.20905>.
- **[179]** Kehan Li, Bohan Hou, Minghao Zhu, Tianyi Zhang, Zesen Cheng, Zhikai Wang, Sicong Leng, Xin Li, Xiao Lin, Biying Yao, Minghua Zeng, Jiangpin Liu, Ronghao Dang, Jiayan Guo, Siteng Huang, Haoyu Zhao, Heng Ping, Yaxi Zhao, Tong Zhao, Kexiang Wang, Tong Lu, Shengke Xue, Jiahao Tang, Yulei Wang, Zejing Wang, Jianwei Gao, Shijian Lu, Chengju Liu, Jianfei Yang, Mingxiu Chen, and Deli Zhao. RynnBrain 1.1: Towards More Capable and Generalizable Embodied Foundation Model, 2026. URL <https://arxiv.org/abs/2607.17977>.
- **[180]** Brain Team, Ziyang Gong, Haoming Gu, Zehang Luo, Tianyi Zhang, Tao Tao, Yixiao Chi, Zhe Liu, Lingsi Zhu, Jingyuan Liu, Anke Tang, Songze Li, Yilun Kong, Ningjing Liu, Tianyu Zhu, Yunpeng Qing, Shuang Luo, Xiang Liu, Shi Fu, Dawei Nie, Sixiang Liu, Zhexi Wen, Feng Pan, Xiaofeng Wang, Zhi Hou, Chunxiao Liu, Xue Yang, Junchi Yan, Hengshuang Zhao, Dacheng Tao, and Xiaogang Wang. ACE-Brain-0.5: A Unified Embodied Foundational Model for Physical Agentic AI, 2026. URL <https://arxiv.org/abs/2607.04426>.
- **[181]** Huajie Tan, Enshen Zhou, Zhiyu Li, Yijie Xu, Yuheng Ji, Xiansheng Chen, Cheng Chi, Pengwei Wang, Huizhu Jia, Yulong Ao, Mingyu Cao, Sixiang Chen, Zhe Li, Mengzhen Liu, Zixiao Wang, Shanyu Rong, Yaoxu Lyu, Zhongxia Zhao, Peterson Co, Yibo Li, Yi Han, Shaoxuan Xie, Guocai Yao, Songjing Wang, Leiduo Zhang, Xi Yang, Yance Jiao, Donghai Shi, Kunchang Xie, Shaokai Nie, Chunlei Men, Yonghua Lin, Zhongyuan Wang, Tiejun Huang, and Shanghang Zhang. RoboBrain 2.5: Depth in Sight, Time in Mind, 2026. URL <https://arxiv.org/abs/2601.14352>.
- **[182]** Zhongang Cai, Ruisi Wang, Chenyang Gu, Fanyi Pu, Junxiang Xu, Yubo Wang, Wanqi Yin, Zhitao Yang, Chen Wei, Tongxi Zhou, et al. Scaling spatial intelligence with multimodal foundation models. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 7879–7890, 2026.
- **[183]** SenseTime. SenseNova-SI-1.5-InternVL3-8B. Hugging Face model card, 2026. URL <https://huggingface.co/sensenova/SenseNova-SI-1.5-InternVL3-8B>.
- **[184]** Yuxiang Xie, Qi Lv, Jianming Xing, Zijian Hong, Xiang Deng, Weili Guan, and Liqiang Nie. Technical Report of RoboSpatial Challenge at CVPR 2026: Selective Reasoning Activation and Reference-Frame Disambiguation for Embodied Spatial Reasoning, 2026. URL <https://arxiv.org/abs/2606.31645>.
- **[185]** Ziyi Wang, Xumin Yu, Yongming Rao, Yonggen Ling, Yunheng Li, Oran Wang, Mingqi Gao, Yuchen Zhou, Yves Liang, Zuyan Liu, Yani Zhang, Rui Huang, Xiaoran Xu, Bowen Yuan, Yifu Yuan, Xu Tan, He Zhang, Yufei Huang, Shenghao Zhang, Hongsheng Wu, Han Hu, and Zhengyou Zhang. Hy-Embodied-VLM-1.0: Efficient Physical-World Agents, 2026. URL <https://arxiv.org/abs/2607.12894>.
- **[186]** Ying Chen, Weizhen Li, Zhe Hu, Zhenjiang Li, Rui Jiang, Zhifeng Gu, Lihuang Fang, Jiangping Liu, Lei Yi, and Jie Chen. Capek 0.5: An Execution-Centric Vision-Language Model for Embodied Intelligence, 2026. URL <https://arxiv.org/abs/2608.06756>.
- **[187]** Foundation Model Team, Li Auto Inc. ME-VLM: A Unified VLM for Embodied Cognition and Agent Coordination, 2026. URL <https://arxiv.org/abs/2609.24526>.
