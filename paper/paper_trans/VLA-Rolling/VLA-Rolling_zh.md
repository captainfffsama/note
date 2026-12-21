# VLA-Rolling：通过自适应动作复用实现更少去噪步数与更优控制

**原标题：** VLA-Rolling: Fewer Denoising Steps, Better Control via Adaptive Action Reuse  
**作者：** Sicheng He, Yi Pan, Qiuting Yu, Jiaming Huang, Qi Lu, Shuyan Wu, Hongyan Feng, Xuanyu Liu, Jun Zhang, Jie Zhang, Wenqi Zhang, Xuhong Zhang, Jianwei Yin  
**机构：** 浙江大学（Zhejiang University / OmniAI Group of ZJU ACES Lab）  
**邮箱：** Sicheng He (`chen123ww@outlook.com`)；Jie Zhang (`carlzhang4@zju.edu.cn`)；Wenqi Zhang (`zhangwenqi@zju.edu.cn`)；Xuhong Zhang (`zhangxuhong@zju.edu.cn`)  
**日期：** 2026 年 10 月  
**arXiv：** [2610.25043v3](https://arxiv.org/abs/2610.25043v3)  
**项目主页：** [https://chenbao123ww.github.io/VLA-Rolling/](https://chenbao123ww.github.io/VLA-Rolling/)

---

## 摘要

基于流匹配（flow-matching）的视觉-语言-动作（VLA）模型通过对高斯噪声进行迭代去噪来生成动作块（action chunk），但通常仅执行其中较短的前缀便会根据更新后的观测重新规划。在这种滚动时域（receding-horizon）范式下，未执行的剩余部分——即**动作尾部（action tail）**——会被直接丢弃，下一个动作块则从全新噪声重新生成。我们发现，这些被丢弃的动作尾部保留了**可迁移的去噪进度**：使用动作尾部初始化，可以在更少的去噪步数下达到甚至超越原生 10 步高斯基线的表现。然而，不同样本的最优去噪步数预算存在显著差异，这表明动作尾部的复用应当根据更新后的环境状态进行自适应调整。基于这一观察，我们提出了 **VLA-Rolling**，一种轻量级推理框架。它在保持底层 VLA 参数冻结的前提下，通过三个阶段复用动作尾部：**动作尾部继承**、**逐动作置信度估计**以及通过重加噪（renoising）与去噪预算分配实现的**置信度引导细化**。在 LIBERO、MetaWorld、LIBERO-Plus 和 RoboTwin 2.0 四个基准上针对 $\pi_{0.5}$、SmolVLA、X-VLA 和 MolmoAct2 的实验表明，VLA-Rolling 在全部 16 组“模型—基准”组合中均降低了单动作块推理开销，最高实现 $1.48\times$ 的加速，并在其中 14 组组合中将成功率最高提升了 $15.08$ 个百分点。这些结果表明，动作尾部并非单纯被丢弃的预测结果，而是可复用的中间状态，能够支持以更少的去噪步数生成更优质的动作，从而实现更高效、更精准的 VLA 推理。项目主页见 [https://chenbao123ww.github.io/VLA-Rolling/](https://chenbao123ww.github.io/VLA-Rolling/)。

---

## 1. 引言

基于流匹配的视觉-语言-动作（VLA）模型能够根据视觉观测和语言指令生成未来机器人动作（Black 等，2024；Physical Intelligence 等，2025；Shukor 等，2025；Zheng 等，2026；Lee 等，2025；Bjorck 等，2025；Cai 等，2026）。尽管不同模型的具体架构各异，但它们都共享一个基于流匹配的动作生成器，能够将高斯噪声迭代转换为一系列未来动作，称为**动作块（action chunk）**（Jing 等，2025；Liang 等，2026；Xu 等，2026；Wang 等，2026；Lu 等，2026）。在 $\pi_{0.5}$（Physical Intelligence 等，2025）和 SmolVLA（Shukor 等，2025）等模型中，该生成器被实现为一个以视觉-语言模型（VLM）特征为条件的专用 Transformer 模块，称为**动作专家（action expert）**。得益于此，机器人可以一次规划并连续执行多个连贯动作，而无需在每个动作之后都重新调用模型。然而，整个动作块是基于单次观测预测得到的，环境变化会导致后续动作逐渐失去准确性。为抑制这种误差累积，**滚动时域执行（receding-horizon execution）**每次仅执行较短的前缀动作，随后获取新观测并重新规划（Zhao 等，2023；Jing 等，2025；Liang 等，2026）。这种闭环反馈的代价是每次都要“从头开始”：未执行的剩余部分——即**动作尾部（action tail）**（Huang 等，2026）——被直接丢弃，下一轮动作块又重新从高斯噪声出发。

每次都从头开始可能会浪费已经完成的计算。动作尾部不仅已经经历过一轮去噪过程，而且在时间上与下一轮推理所需的动作存在重叠，因此它有潜力成为比全新高斯噪声更好的起点。然而，动作尾部毕竟是基于较早时刻的观测生成的，可能已经过时。它既不是可以直接执行的现成规划，也不是完全无信息的随机噪声：其作为起点的价值取决于环境在此期间发生了多大变化。这一矛盾引出了一个核心问题：

> *我们能否利用动作尾部，在不牺牲动作**准确性**的前提下**更快**地生成新动作？*

我们在 $\pi_{0.5}$ 和 SmolVLA 上对这一可能性进行了探究（第 2 节）。在 LIBERO 和 MetaWorld 上，采用动作尾部初始化时，$\pi_{0.5}$ 仅需 4 步去噪、SmolVLA 仅需 6 步去噪，即可达到或优于 10 步高斯噪声基线的动作误差水平（图 2）。但没有任何一个固定的短步数预算适用于所有样本：两个模型上逐样本的最优步数均覆盖了从 1 到 10 的完整范围（图 3）。因此，问题的关键不在于简单地决定是否复用动作尾部，而在于每次获得新观测后应当在多大程度上信任它。

> **图 1：** *VLA-Rolling 复用而非丢弃动作尾部。* 置信度同时控制对继承动作进行重加噪的强度，以及细化下一动作块所需的去噪步数。（原文件：`figures/Intro.pdf`）

为了根据每次新观测自适应地复用动作尾部，我们提出了 **VLA-Rolling**，一个三阶段推理框架（图 1）。首先，**动作尾部继承（action-tail inheritance）**将未执行的动作与下一规划窗口进行时间对齐，把此前已完成的去噪成果作为新预测的起点；其次，一个轻量级的**动作置信度估计器（action confidence estimator）**根据新的观测及状态变化，预测每个继承动作的复用价值。我们在时间相邻的示教轨迹上对其进行离线训练：继承动作与对齐的示教动作之间的误差越小，对应的置信度目标越高，同时损失函数对高估置信度的行为施加更严厉的惩罚；最后，**置信度引导细化（confidence-guided refinement）**对低置信度动作注入更多噪声，并在动作块包含不可靠动作时分配更多的去噪步数。整个过程中底层 VLA 模型保持冻结。

总而言之，我们的主要贡献如下：

1. **揭示动作尾部的复用潜力（第 2 节）：** 我们发现被丢弃的动作尾部保留了可迁移的去噪进度：$\pi_{0.5}$ 只需 4 步、SmolVLA 只需 6 步即可匹配 10 步高斯基线。同时，逐样本的最优步数预算跨越 1–10 步，这既展示了复用机会，也揭示了依据每次新观测进行自适应调整的必要性。
2. **提出置信度引导的滚动复用框架（第 3 节）：** 我们提出了 VLA-Rolling，一个轻量级推理框架，能够从时间相邻的示教数据中学习逐动作的复用置信度。该置信度同时控制每个继承动作的保留比例以及分配的去噪步数，在不重新训练基础 VLA 的情况下保留有效运动信息并修正过时预测。
3. **全面的实验与分析验证（第 4 节）：** 在 LIBERO、MetaWorld、LIBERO-Plus 和 RoboTwin 2.0 上对 $\pi_{0.5}$、SmolVLA、X-VLA 和 MolmoAct2 进行评估，VLA-Rolling 在全部 16 组配对中均降低了动作块推理时间，最高实现 **$1.48\times$** 的加速（开销降低 32.52%），并在 14 组配对中提升了任务成功率，最高提升达 15.08 个百分点。消融实验揭示了朴素复用的风险，而真实世界中的目标突变实验也验证了该机制能够按需触发额外细化。

---

## 2. 探究动作尾部复用的可行性

基于流匹配的 VLA 会根据单一环境状态 $\mathbf{s}_t$ 联合预测一个长度为 $H$ 步的动作块。然而，在执行该动作块的过程中，环境最新产生的观测并未被用于更新动作，导致后续所有动作都只能依赖执行开始前观测到的旧状态。早期动作中的微小误差会使机器人与环境的实际状态逐渐偏离剩余预测动作所假设的状态，这种状态失配会向后传播，并在整个执行周期内不断累积。

滚动时域执行通过周期性地闭合“感知—动作”环路来缓解此类误差累积。机器人不再执行全部 $H$ 步预测动作，而是仅执行前 $K$ 个动作（其中 $K < H$），随后获取更新后的观测并生成新的动作块。这种执行范式以消耗更多次模型推理为代价，换取了更频繁地利用新观测更新动作的能力。

与此同时，这种执行策略也会使每次生成的动作块中有一部分未被使用。在执行前 $K$ 个动作后，剩余的 $L = H - K$ 个动作构成：

$$
\mathbf{A}^{\mathrm{tail}}_t = \mathbf{A}_t^{K:H}, \tag{1}
$$

我们称之为**动作尾部（action tail）**。在传统的滚动时域执行中，一旦观测刷新，该尾部就会被丢弃。然而我们的统计数据显示，在常见 VLA 模型的执行时域内，环境并不会发生剧烈变化：在近 98% 的相邻环境步中，图像观测与本体感知状态都保持着高度相似性。详细统计数据见附录 D.5。

> **图 2：** *动作尾部能够以更少步数恢复 10 步高斯预测的精度。* 在两个基准测试上，尾部初始化分别在 4 步（$\pi_{0.5}$）和 6 步（SmolVLA）处超越了高斯噪声基线。浅色阴影带标出了这些最早的共同达标工作点。（原文件：`figures/chunk_tail_selected_steps.pdf`）

**诊断评估设置。** 我们在 $\pi_{0.5}$ 和 SmolVLA 上开展了诊断实验，以分析观测更新后动作尾部的特性。对于同一条示教轨迹中相隔 $K$ 个控制步的两个时间步 $t - K$ 与 $t$，我们首先在旧状态 $\mathbf{s}_{t-K}$ 下使用冻结的 VLA 生成长度为 $H$ 的动作块。假设前 $K$ 个动作已被执行，则剩余的 $L = H - K$ 个动作构成动作尾部，该尾部在时间上与从时刻 $t$ 开始的示教动作精确对齐。随后，在更新后的状态 $\mathbf{s}_t$ 下，我们分别使用该动作尾部和全新的高斯噪声作为初始化，并以相同的目标动作 $\mathbf{A}_{t}^{*}$ 作为参照进行比较。

**诊断评估结果。** 我们首先研究从采样得到的动作尾部出发，是否能以更少的去噪步数生成目标动作。具体而言，我们对每个继承的动作尾部执行 $N \in \{2, 4, 6, 8\}$ 步去噪，并将最终误差 $E_{\mathrm{tail}}^{N}$ 与完整高斯噪声去噪结果的误差 $E_{\mathrm{noise}}^{N_{\mathrm{full}}}$ 进行对比。

图 2 显示，继承的动作尾部确实能在更少去噪步数下超越 10 步高斯基线：在两个基准上，$\pi_{0.5}$ 仅需 4 步、SmolVLA 仅需 6 步即可超越基线。然而，更多的去噪步数并不总是带来更好的预测结果。例如在 LIBERO 上，对于 $\pi_{0.5}$，误差比（基线误差与尾部误差之比）从 6 步时的 1.073 下降到 8 步时的 1.037，说明进一步细化反而增大了动作误差。这引出了一个样本级的问题：*每一个继承的动作尾部究竟需要多少步去噪？*

我们将逐样本的最优去噪步数定义为：

$$
N^* = \arg\min_{N} E_{\mathrm{tail}}^{N} \tag{2}
$$

其中 $N \in \{1, \ldots, N_{\mathrm{full}}\}$。随后我们对两个模型的 $N^*$ 分布进行了统计分析。

> **图 3：** *动作尾部需要因样本而异的细化步数。* 每个柱状条表示具有对应最优去噪步数 $N^*$ 的样本比例。绿色表示 $N^*$ 不高于模型各自的中位数（$\pi_{0.5}$ 为 8，SmolVLA 为 9），红色表示高于中位数。虚线标出中位数边界；括号内报告了各区域的样本占比，面板内部给出了均值与标准差。（原文件：`figures/tail_optimal_step_distribution.pdf`）

如图 3 所示，$N^*$ 覆盖了从 1 到 10 的每一个步数，$\pi_{0.5}$ 与 SmolVLA 的标准差分别为 2.28 和 2.88。即便在各自 8 步和 9 步的中位数之上，仍有 33.2% 和 42.6% 的样本需要进一步细化。这种显著差异促使我们为每个样本单独选择去噪预算。

综上所述，这些诊断结果指向一种样本自适应的预算策略：当较少去噪步数已足够时充分复用动作尾部，而在必要时仍允许更充分的去噪细化。

---

## 3. VLA-Rolling：自适应动作尾部复用

> **图 4：** *VLA-Rolling 框架总览。* VLA-Rolling 在保持原始 VLA 冻结的同时，通过估计上一轮未执行动作尾部的置信度来复用该尾部，该置信度共同决定尾部的保留程度与自适应去噪预算。**(a) VLA-Rolling 推理阶段：** 动作置信度估计器预测逐动作置信度，用于控制尾部与高斯噪声的插值比例；所得初始状态经过 $N_{\mathrm{adapt}}$ 步去噪细化后，可执行前缀发送给机器人执行，而剩余尾部则滚动传递至下一轮。**(b) VLA-Rolling 训练阶段：** 根据继承动作的质量构建置信度标签，并使用基于 EMA 的分位数统计量进行归一化。（原文件：`figures/Overview.pdf`）

**VLA-Rolling** 旨在挖掘并利用一种广泛存在却长期被忽视的信息：**动作尾部**。如 图 4 所示，VLA-Rolling 是一种推理范式，将每一轮推理产生的动作尾部作为下一轮推理的先验知识。VLA-Rolling 包含三个阶段：**（1）动作尾部继承阶段**（第 3.1 节），用于保留上一轮模型去噪后得到的动作与环境状态，以此作为构建本轮去噪起点的基础；**（2）动作尾部置信度估计阶段**（第 3.2 节），利用训练好的动作置信度估计器，结合当前环境状态及其变化来评估各动作的保留价值；**（3）置信度引导细化阶段**（第 3.3 节），依据获得的动作尾部与置信度进行加噪以生成去噪起点，并为其分配相应的去噪步数开销。

### 3.1 动作尾部继承

在动作继承阶段，我们获取上一轮保存的动作尾部，并在时间上将其与时刻 $t$ 的动作对齐：

$$
\mathbf{A}_{t-K} = \pi_{\theta}(\mathbf{o}_{t-K}, \mathbf{q}_{t-K}, \ell), \qquad \mathbf{A}_{t-K}^{\mathrm{tail}} = \mathbf{A}_{t-K}^{K:H} \in \mathbb{R}^{L \times d_a}, \qquad L = H - K, \tag{3}
$$

同时，为了支持后续阶段的计算，我们需要利用上一轮保存的环境状态，并在获得本轮环境状态后计算相应的环境变化量：

$$
\Delta \mathbf{o}_{t} = \mathbf{o}_{t} - \mathbf{o}_{t-K}, \qquad \Delta \mathbf{q}_{t} = \mathbf{q}_{t} - \mathbf{q}_{t-K}, \tag{4}
$$

其中观测 $\mathbf{o}_{t}$ 与本体感知状态 $\mathbf{q}_{t}$ 表示当前环境状态，$\Delta\mathbf{o}_{t}$ 与 $\Delta\mathbf{q}_{t}$ 表示环境变化。

### 3.2 动作置信度估计

为了估计当前动作所需的去噪步数，我们提出了**动作置信度估计器（Action Confidence Estimator）**——一个轻量级插件，根据当前环境变化与状态来预测动作尾部的置信度。我们将该动作置信度估计器形式化为 $f_{\phi}$：

$$
c_{\phi} = f_{\phi}\left(\mathbf{A}_{t-K}^{\mathrm{tail}} \,\middle|\, \mathbf{o}_t, \Delta\mathbf{o}_t, \mathbf{q}_t, \Delta\mathbf{q}_t\right), \tag{5}
$$

输出 $c \in \mathbb{R}^{L \times 1}$ 表示在对应位置上保留继承动作的估计可靠度。

为了监督动作置信度估计器学习在动态变化环境中表达动作的可复用性，我们选取动作尾部与目标动作之间的误差 $E_{t}$ 作为新环境下行为偏差的表征。这是因为在上一轮去噪过程中动作尾部越接近目标动作，在本轮中就越容易被细化修正，从而理应获得更高的置信度。随后我们对 $E_{t}$ 进行对数变换以得到风险值 $r_{t}$。由于动作尾部通常已经非常接近目标动作，这一对数变换能够使动作间的细微差异更具区分度：

$$
E_{t} = \left\| \mathbf{A}_{t-K}^{\mathrm{tail}} - \mathbf{A}^{*}_{t} \right\|_{2}^{2}, \qquad r_{t} = \log(E_{t}), \tag{6}
$$

鉴于动作误差的分布跨度较大，我们利用对数变换压缩较大误差区间，同时保留较小误差区域内的判别能力。$r_{t}$ 度量了继承动作相对于对齐示教动作的绝对偏差。

同时，考虑到动作置信度估计器需要适配不同的模型与环境，我们对风险值执行分位数归一化以统一误差尺度：

$$
c^{*}_{t} = 1 - \operatorname{clip}\left(\frac{r_{t} - q_{0.1}}{q_{0.9} - q_{0.1}}, 0, 1\right). \tag{7}
$$

动作置信度估计器通过拟合预测置信度与风险置信度目标之间的差异进行训练。我们的训练目标函数定义为：

$$
\mathcal{L}_{\mathrm{conf}} = \mathbb{E}_{\mathbf{A}_{t}^{\mathrm{tail}}, \mathbf{o}_{t-K}, \mathbf{o}_{t}, \mathbf{q}_{t-K}, \mathbf{q}_{t}} \left[ \left\| w_i \left(c_{\phi} - c^{*}\right) \right\|_1 \right], \qquad w_i = \begin{cases} w_{+}, & c_{\phi,i} > c^{*}_{t,i}, \\ w_{-}, & c_{\phi,i} \leq c^{*}_{t,i}, \end{cases} \tag{8}
$$

其中 $w_{+} > w_{-}$，用以对高估动作尾部置信度的情况施加更大的惩罚。

### 3.3 置信度引导细化

为了充分利用动作尾部中可保留的先验信息来优化推理过程，我们提出了**滚动动作复用（Rolling Action Reuse）**推理范式。在每次后续动作生成之前，训练好的动作置信度估计器会执行一次前向传播，得到当前继承动作尾部的置信度。随后，该置信度从两个方面指导动作生成：（1）**重加噪（Renoising）**决定了动作生成前需要注入多少高斯噪声作为退火，以降低动作偏离分布的风险；（2）**自适应步数去噪（Adaptive-Step Denoising）**决定了分配给本次动作生成的去噪步数预算。

动作起点的前缀部分由重加噪决定。我们将预测的置信度作为不同位置上动作尾部与噪声的线性插值系数：

$$
\mathbf{A}^{\mathrm{init}}_{t,i} = \begin{cases} c_{\phi,i}\mathbf{A}_{t-K,i}^{\mathrm{tail}} + (1 - c_{\phi,i})\boldsymbol{\epsilon}, & 0 \leq i < L, \\ \boldsymbol{\epsilon}_i, & L \leq i < H. \end{cases} \tag{9}
$$

尽管对继承的动作尾部进行了置信度相关的退火，没有继承对应项的后续位置（$L \leq i < H$）仍使用高斯初始化。高置信度位置保留了更多时间信息并接收较少的噪声；而当继承动作不可靠时，低置信度位置会接收更强的重加噪，趋近于原生 VLA 的高斯初始化，从而在当前上下文下实现更充分的重新生成。

在自适应步数去噪阶段，置信度水平将作为确定整个动作块去噪步数的依据：

$$
c_{\min} = \min_{0 \leq i < L} c_{\phi,i}, \qquad N_{\mathrm{adapt}} = \operatorname{clip}\left(\left\lceil (1 - c_{\min}) N_{\mathrm{full}} \right\rceil, N_{\min}, N_{\mathrm{full}}\right), \tag{10}
$$

其中 $N_{\min} \geq 1$ 与 $N_{\mathrm{full}}$ 界定了预算范围，$N_{\mathrm{full}}$ 等于冻结 VLA 的默认去噪步数。

在这一范式下，每一轮推理产生的动作尾部不再被丢弃，而是随时间不断向前滚动传递。当某一动作最终真正被执行时，它实际上已经在多轮滚动中经历了持续不断的细化修正。

---

## 4. 实验

我们在 LIBERO（Liu 等，2023）、MetaWorld（Yu 等，2020）、LIBERO-Plus（Fei 等，2025）和 RoboTwin 2.0（Chen 等，2025）四个基准上进行了测试，以 $\pi_{0.5}$ 作为主要 VLA 骨干模型，并以 SmolVLA、X-VLA 和 MolmoAct2 作为跨模型对比对象。实验分为四个部分：**（1）整体性能**对比，展示模型在各基准上的基线性能及部署 VLA-Rolling 后的性能；**（2）消融实验**，验证 VLA-Rolling 各组件对推理结果的影响；**（3）分析实验**；**（4）真实世界实验**，验证 VLA-Rolling 在真实机器人 VLA 模型上的部署效果。

### 4.1 整体性能

**表 1：** VLA-Rolling 的性能与推理效率对比。**SR** 表示跨任务的平均成功率，**Cost** 表示每个动作块的平均推理时间。**加粗**数据表示相比基线有所改善。

| 模型 | LIBERO SR (%) $\uparrow$ | LIBERO Cost (ms) $\downarrow$ | MetaWorld SR (%) $\uparrow$ | MetaWorld Cost (ms) $\downarrow$ | LIBERO-Plus SR (%) $\uparrow$ | LIBERO-Plus Cost (ms) $\downarrow$ | RoboTwin SR (%) $\uparrow$ | RoboTwin Cost (ms) $\downarrow$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| $\pi_{0.5}$ | 96.38 | 168.09 | 67.22 | 222.69 | 84.73 | 167.65 | 66.54 | 172.92 |
| **+VLA-Rolling** | **97.83** | **129.60** | **67.88** | **184.21** | **85.42** | **147.40** | **67.26** | **164.27** |
| $\Delta$ (pp / %) | **+1.45** | **-22.90%** | **+0.66** | **-17.28%** | **+0.69** | **-12.08%** | **+0.72** | **-5.00%** |
| X-VLA | 96.03 | 135.24 | 57.08 | 123.31 | **66.04** | 136.80 | **60.68** | 131.09 |
| **+VLA-Rolling** | **96.65** | **112.79** | **61.46** | **90.05** | 65.91 | **121.93** | 60.40 | **96.99** |
| $\Delta$ (pp / %) | **+0.62** | **-16.60%** | **+4.38** | **-26.97%** | -0.13 | **-10.87%** | -0.28 | **-26.01%** |
| SmolVLA | 73.85 | 127.80 | 65.84 | 122.88 | 20.74 | 130.90 | 25.36 | 148.68 |
| **+VLA-Rolling** | **79.78** | **89.57** | **70.74** | **102.57** | **35.82** | **120.97** | **31.32** | **137.34** |
| $\Delta$ (pp / %) | **+5.93** | **-29.91%** | **+4.90** | **-16.53%** | **+15.08** | **-7.59%** | **+5.96** | **-7.63%** |
| MolmoACT2 | 95.50 | 291.34 | 28.56 | 278.53 | 78.96 | 303.18 | 20.18 | 387.06 |
| **+VLA-Rolling** | **95.70** | **196.61** | **30.56** | **236.45** | **79.07** | **207.27** | **22.34** | **273.95** |
| $\Delta$ (pp / %) | **+0.20** | **-32.52%** | **+2.00** | **-15.11%** | **+0.11** | **-31.63%** | **+2.16** | **-29.22%** |

**评估设置。** 主实验在仿真基准上进行，包括 LIBERO、MetaWorld、LIBERO-Plus 和 RoboTwin 2.0。LIBERO 包含 40 个任务，划分为 spatial、object、goal 和 long 四个套件；每个任务上我们让模型执行 100 次测试回合（rollout）。MetaWorld 包含横跨 4 个难度等级的 50 个任务，每个任务同样评估 100 个回合。LIBERO-Plus 是 LIBERO 数据集的扰动版本，引入了光照与背景变化等常见扰动，共包含 10,030 个任务，我们在每个任务上测试 1 个回合。RoboTwin 2.0 包含 50 个双臂操作任务，并配有相应的随机扰动变体以检验模型鲁棒性，我们在每个任务上运行 100 个回合。

**评估结果。** 表 1 表明，VLA-Rolling 带来了显著的帕累托改进（Pareto improvement），在降低推理开销的同时保持甚至提升了任务成功率。从结果中可以得出两点观察：首先，模型的推理开销显著下降。在不同模型与基准上，推理单个动作块的耗时降低了 5.00%–32.52%，相当于动作块吞吐量最高提升了 1.48 倍。这一收益源于 VLA-Rolling 的自适应去噪步数估计，为 VLA 模型提供了使用更少去噪步数的有效指引。其次，各基准上的任务成功率基本保持不变甚至略有提升。这是因为每一步动作生成中的动作误差更低，从而减少了累积误差并提高了任务完成率。这些结果证明 VLA-Rolling 实现了显著的帕累托改进：在降低推理开销的同时维持或提高了任务成功率。

### 4.2 消融实验

表 2 展示了各组件的消融结果。可以观察到，仅简单继承动作尾部（$+A$）会使成功率最多下降 4.89 个百分点，而仅调整去噪步数（$+A+C$）也会导致成功率最多下降 4.29 个百分点。所有带来成功率提升的方案均出现在包含重加噪（renoising）的变体中。

由此可以得出两条结论：第一，即使继承的动作尾部相比高斯噪声更接近目标分布，我们也必须考虑“对动作尾部执行高步数去噪会损害动作质量”这一特性（如第 2 节所述）。因此，直接继承动作尾部并执行全步数去噪只会降低成功率。第二，重加噪过程能够显著提升模型性能。这是因为继承的动作本身有时会落在训练分布之外，仅依靠 VLA 自身能力难以将其正确细化；而加入适度噪声可以降低动作落入分布外的可能性。

**表 2：** 基于 $\pi_{0.5}$ 在 LIBERO、MetaWorld 和 LIBERO-Plus 上对 VLA-Rolling 推理组件的消融实验。A、B、C 表示模型的不同组件：**A**：动作尾部继承；**B**：置信度引导重加噪；**C**：自适应步数去噪。**$B_{\mathrm{fixed}}$**：固定 50% 比例的重加噪。完整 VLA-Rolling 模型对应 A+B+C。

| 方法 | LIBERO SR (%) / $\Delta$SR (pp) $\uparrow$ | LIBERO Cost (ms) / $\Delta$Cost (%) $\downarrow$ | MetaWorld SR (%) / $\Delta$SR (pp) $\uparrow$ | MetaWorld Cost (ms) / $\Delta$Cost (%) $\downarrow$ | LIBERO-Plus SR (%) / $\Delta$SR (pp) $\uparrow$ | LIBERO-Plus Cost (ms) / $\Delta$Cost (%) $\downarrow$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| $\pi_{0.5}$（基线） | 96.38 | 166.04 | 67.22 | 217.28 | 84.73 | 161.92 |
| $+A$ | -2.13 | +0.02% | +0.63 | +0.01% | -4.89 | +0.02% |
| $+A + B_{\mathrm{fixed}}$ | +0.20 | +0.02% | +0.61 | +0.02% | -0.16 | +0.02% |
| $+A + B$ | +0.37 | +0.55% | +0.40 | +0.42% | -0.22 | +0.84% |
| $+A + C$ | -1.48 | **-22.19%** | -0.62 | **-15.93%** | -4.29 | **-11.91%** |
| **完整模型（Full Model）** | **+1.45** | **-23.03%** | **+0.66** | **-16.74%** | **+0.69** | **-12.07%** |

### 4.3 分析实验

**环境偏移研究（Environment Shift Study）。** 我们基于 $\pi_{0.5}$ 测试了在默认配置下训练的动作置信度估计器，向其输入不同执行时间跨度 $K$ 下的环境状态以模拟时间偏移。$K$ 越大，环境变化越剧烈，也越偏离模型训练时所见的环境变化幅度。表 3 在 LIBERO 上的结果表明，环境变化的剧烈程度与动作置信度之间呈现负相关关系，这与我们在第 3.2 节中对动作置信度的假设相吻合。

随着 $K$ 的增大，置信度与环境变化之间的相关性并未显著下降，直到环境变化远远超出默认设定（$K=10$）所能涵盖的范围。这说明动作置信度估计器具有一定的鲁棒性，但也仍存在一定局限。

**表 3：** 不同执行时域 $K$ 下的观测偏移与置信度统计数据。相关系数 $\rho$ 为各 $K$ 组内计算的皮尔逊相关系数；$c_{\min}$ 为预测置信度最小值的均值。

| 执行时域 $K$ | $\Delta o_t$ | $\Delta q_t$ | $c_{\min}$ | $\rho(\Delta o_t, c_{\min})$ | $\rho(\Delta q_t, c_{\min})$ |
| :---: | :---: | :---: | :---: | :---: | :---: |
| $K = 10$（默认） | 10.544 | 0.895 | 0.359 | $-0.257$ | $-0.237$ |
| $K = 20$ | 16.071 | 1.610 | 0.175 | $-0.318$ | $-0.207$ |
| $K = 30$ | 19.249 | 2.151 | 0.146 | $-0.272$ | $-0.200$ |
| $K = 40$ | 20.658 | 2.551 | 0.140 | $-0.100$ | $-0.155$ |

> **图 5：** *左图：MetaWorld 不同任务难度等级下的平均去噪步数。* 成功轨迹始终需要比失败轨迹更多的去噪步数。*右表：不同难度等级下的测试回合分布。*（原文件：`figures/metaworld_denoise_by_difficulty.pdf`）

| 难度等级 | 成功 / 失败回合数 |
| :--- | :---: |
| Easy（简单） | 350 / 70 |
| Medium（中等） | 87 / 78 |
| Hard（困难） | 48 / 42 |
| Very hard（极难） | 24 / 51 |

**置信度判别能力测试（Confidence Discrimination Test）。** 我们在 MetaWorld 上对比了成功任务与失败任务的平均去噪步数。图 5 展示了对比结果，揭示出去噪步数存在明显差异：在所有任务难度等级中，成功任务始终需要比失败任务更多的去噪步数，差值最高可达 2.33 步。这一结果表明置信度预测能够显著区分成功轨迹与失败轨迹，且去噪预算的分配与动作生成的难度保持一致。

### 4.4 真实世界实验

![真实世界上下文突变实验置信度与去噪步数变化曲线](./figures/curve.png)

> **图 6：** *真实世界上下文突变实验* 表明，在发生环境突变的位置置信度显著下降，从而触发去噪步数的增加。（原文件：`figures/curve.png`）

**表 4：** 真实世界实验中的模型性能。

| 模型 | SR (%) $\uparrow$ | Cost (ms) $\downarrow$ |
| :--- | :---: | :---: |
| $\pi_{0.5}$ | 70% (14/20) | 227.28 |
| +VLA-Rolling | 75% (15/20) | 176.50 |

在真实世界实验中，我们在 AgileX PiPER 六自由度机械臂上部署了 $\pi_{0.5}$，以完成我们设计的目标突变任务。在该任务中，机械臂需要将土豆放入盘子中。在执行过程中，当机械臂接近目标放置位置时，我们会改变目标盘子的颜色，随后机械臂必须继续完成任务，以此测试部署 VLA-Rolling 后模型对突发环境变化的响应能力。详细设置见附录 E.1。

图 6 的结果表明，模型起初正常执行*“将土豆放入蓝色盘子”*的任务；但当遭遇突发环境变化时，动作置信度估计器预测的置信度发生骤降（突变），表明置信度本身对环境变化十分敏感。由于置信度的下降会暂时使模型退回到原生推理范式，加之变化后的环境仍属于训练期间见过的同一类任务，模型能够自动切换为将物品放入棕色盘子的动作，充分体现了 VLA-Rolling 的重加噪过程在实际任务执行中的实用价值。

---

## 5. 结论

本文探讨了传统 VLA 范式下相邻推理轮次之间被浪费的动作尾部所蕴含的复用价值。我们提出了 VLA-Rolling，利用轻量级插件估计动作尾部的置信度，从而找到最优去噪步数以指导动作尾部的复用过程。实验结果表明，VLA-Rolling 能够有效预测动作尾部所需的去噪步数，高效地生成高质量动作，并在每一轮推理中以滚动方式持续复用动作尾部中的运动信息。

---

## 附录

### A. 相关工作

#### A.1 连续动作生成
在具身机器人控制领域，VLA 范式当前占据主导地位（Brohan 等，2023；O'Neill 等，2024；Kim 等，2024；Lu 等，2026；Pertsch 等，2025；Black 等，2024；Zhao 等，2025；Physical Intelligence 等，2025；Bjorck 等，2025；Cai 等，2026；Wang 等，2026b；Octo Model Team 等，2024），该范式利用丰富的视觉-语言及机器人运动信息来生成动作。现有范式采用流匹配（Black 等，2024；Bjorck 等，2025；Physical Intelligence 等，2025；Wu 等，2026；Lee 等，2025；Shukor 等，2025；Zheng 等，2026）将视觉-语言模型的先验作为条件，引导连续未来动作的生成。然而，生成的动作中只有一部分会被执行，其余部分则被丢弃以防止误差累积。如何避免这种计算浪费已成为 VLA 模型亟需优化的问题。

#### A.2 动作块复用
先前研究表明，可以利用模型生成动作中的信息来维持时间一致性（Black 等，2026；Black 等，2025；Li 等，2026；Liu 等，2026a；Sendai 等，2025；Huang 等，2026；Oi 等，2026；Zhan 等，2026），从而提高任务成功率。然而，这些方法存在明显缺陷：它们过度依赖动作块本身的质量，低质量的动作块依然会被当作动作生成的基础，进而导致错误动作的产生。因此，为了有效利用动作块，必须进行选择性利用，并在每个动作块内部引入动作级的评估机制（Jia 等，2026a；Jia 等，2026b），以释放动作块中被丢弃动作的潜力。

#### A.3 高效 VLA 推理
面向视觉-语言-动作模型的推理效率优化范式各不相同。部分工作尝试从模型规模的角度切入（Yang 等，2026；Chen 等，2025a；Wen 等，2025；Shukor 等，2025；Wang 等，2026a），但这通常需要从头训练模型。近年来，越来越多研究聚焦于优化动作解码器的推理范式，但往往伴随性能损失（Wang 等，2025；Pei 等，2026；Liu 等，2025；Zhong 等，2026；Luan 等，2026；Liu 等，2026b；Tang 等，2025；Lu 等，2026）。这些方法通常以牺牲生成动作的准确性为代价换取更高的生成效率，难以避免二者之间的权衡。鲜有工作能够普遍适用于现有模型并带来帕累托改进。

---

### B. 方法细节

#### B.1 模型架构细节
我们将 VLA-Rolling 动作置信度预测器实现为一个约 30M 参数的、以动作为中心的 Transformer（action-centric Transformer），同时保持骨干 VLA 冻结。

该预测器接收以下输入：当前视觉表征及其时间差分、当前本体感知状态及其时间差分、继承的动作尾部，以及上一次执行的动作。视觉 token 序列经过均值池化（mean-pooling），当前表征与差分表征分别经过独立的层归一化（LayerNorm）后拼接，并投影至一个 576 维的上下文向量。最后，采用 Sigmoid 层作为最终的置信度输出层。

所得置信度随后由 VLA-Rolling 推理规则用于决定置信度引导的噪声注入与动作尾部保留行为。

#### B.2 动作置信度估计器细节
对于仿真器环境，我们可以直接设定每个动作块的执行长度，从而得到固定长度的动作尾部。对于动作置信度估计器，我们严格使其模型的输入输出长度与所部署的 VLA 模型对齐。在我们使用的模型中，除 X-VLA 采用 $H = 30$、$K = 10$、$L = 20$ 外，其余所有模型（$\pi_{0.5}$、SmolVLA、MolmoAct2）均采用 $H = 50$、$K = 10$、$L = 40$。

动作置信度估计器的实际输入长度与动作块大小 $H$ 相同。每个长度为 $L = H - K$ 的动作尾部在送入模型前，都会在末尾填充长度为 $K$ 的高斯噪声。在前向传播过程中，采用注意力掩码（attention masking）机制将模型的注意力限制在动作尾部本身，防止填充的高斯噪声干扰模型对动作质量的判断。输出结果随后被截断为长度为 $L$ 的置信度块以供下游使用。

为避免让目标 VLA 模型在整个示教数据集上进行推理以获取风险分位数，我们采用了一项工程折衷方案：在离线训练期间，统计量 $q_{0.1,i}$ 和 $q_{0.9,i}$ 作为各个有效位置风险的指数移动分位数（EMA）进行更新。具体来说，对于 $p \in \{0.1, 0.9\}$，令 $\widehat{q}_{p,i}^{(s)}$ 为第 $s$ 次更新时从当前训练批次估计得到的第 $p$ 分位数，我们按如下方式更新：

$$
q_{p,i}^{(s)} = (1 - \eta) \cdot q_{p,i}^{(s-1)} + \eta \cdot \widehat{q}_{p,i}^{(s)}, \qquad p \in \{0.1, 0.9\}. \tag{11}
$$

#### B.3 自适应步数去噪细节
我们将继承的动作尾部视为流匹配去噪轨迹中的一个潜在中间状态，而非从流时间 $\tau = 0$ 处的全新高斯终点重新启动去噪。假设默认 VLA 去噪过程使用 $N_{\max}$ 步，步长为 $\delta = 1 / N_{\max}$。对于最优剩余细化预算为 $N^*$ 的动作尾部，我们将其看作位于对应剩余流时间上的中间状态。具体而言，令 $k = 0, \dots, N^* - 1$，我们初始化：

$$
\mathbf{A}_t^{(0)} = \mathbf{A}_t^{\mathrm{tail}}, \qquad \tau_k = 1 - \frac{N^* - k}{N_{\max}}, \tag{12}
$$

并采用与原生 VLA 相同的欧拉（Euler）更新规则执行后续细化：

$$
\mathbf{A}_t^{(k+1)} = \mathbf{A}_t^{(k)} + \delta v_{\theta}\left(\mathbf{A}_t^{(k)}, \tau_k \mid \mathbf{s}_t\right), \qquad \delta = \frac{1}{N_{\max}}. \tag{13}
$$

在该公式化表述中，$\mathbf{A}_t^{\mathrm{tail}}$ 不再被视作 $\tau = 0$ 处的状态，而是被视作一个已部分去噪的中间状态，其起始流时间由其剩余细化预算 $N^*$ 决定。这保持了与原始 VLA 去噪过程中时间步嵌入（timestep embedding）和离散化方式的一致性，从而使动作尾部能够沿着已学习的流轨迹的剩余部分继续细化。

---

### C. 训练与推理细节

#### C.1 训练协议
关于训练中的 EMA 速率，我们将 $\eta$ 设为 $0.99$。优化器采用 AdamW，学习率为 $10^{-4}$，权重衰减为 $10^{-4}$。在用于置信度预测的 L1 损失中，我们采用 $w_{+} = 2, w_{-} = 1$ 以实现非对称惩罚。

我们测试的所有模型均采用批大小（batch size）64，训练 4,000 步。时域参数（horizon）采用目标 VLA 模型的默认设置。训练在一块显存约 96 GiB 的 NVIDIA RTX PRO 6000 Blackwell Server Edition GPU 上完成。

这种在线统计量在不保留庞大离线样本缓冲区、也不重复遍历全数据集重新计算分位数的前提下，为特定策略与特定时域的风险范围提供了紧凑的估计。因此，它是用于高效部署相对风险归一化的工程机制，而非额外学习的新预测目标。

#### C.2 推理协议
我们的基准测试涵盖了 LIBERO、MetaWorld、LIBERO-Plus 和 RoboTwin 2.0。LIBERO 将任务划分为四类，涵盖长程与短程任务；LIBERO-Plus 作为其扰动扩展版本，包含相机视角扰动等共计 10,030 个任务，用于验证 VLA-Rolling 的鲁棒性。在整个测试过程中，我们使用的 VLA 模型与 VLA-Rolling 插件均仅在原始 LIBERO 示教数据集上训练得到。MetaWorld 提供四个难度等级：Easy、Medium、Hard 和 Very Hard。RoboTwin 作为这些基准中唯一的双臂多任务基准，具有最高的学习难度。

测试期间我们主要关注两项指标：平均成功率（衡量模型基础性能）以及推理开销 Cost（衡量推理效率，表示每个动作块的推理时间，单位为毫秒）。Cost 仅包含模型推理时间，由三部分组成：（1）冻结的 VLM 骨干网络为下游动作生成计算 KV cache 的时间；（2）动作专家执行去噪的时间；（3）VLA-Rolling 置信度预测的前向传播时间。自适应去噪步数的减少降低了第（2）部分的开销。

在主实验中，我们在 LIBERO 和 MetaWorld 上为每个任务测试 100 个回合，在 LIBERO-Plus 上为每个任务测试 1 个回合，在 RoboTwin clean 子集的 50 个任务上为每个任务测试 100 个回合。所有仿真器测试均在四张 RTX 4090 32GB GPU 上完成。

---

### D. 额外实验结果

#### D.1 校准参数敏感性消融
我们在 LIBERO 数据集上评估了 VLA-Rolling 对置信度校准参数 $\alpha$ 的敏感性。参数 $\alpha$ 控制置信度校准函数的斜率，从而影响预测置信度如何转化为动作尾部保留比例以及自适应去噪预算。我们在保持其他参数不变的前提下，评估了 $\alpha \in \{0.0, 1.0, 1.5, 2.0\}$。遵循相同的评估流程，我们在 LIBERO 数据集的全部 40 个任务上各测试 10 个回合，并报告平均成功率、平均预测去噪步数以及每个动作块的模型推理延迟。

表 5 的结果显示，校准强度会影响任务性能与计算资源分配。在没有有效校准（$\alpha = 0$）时，VLA-Rolling 平均使用 6.861 个去噪步，导致最高 206.7 ms/chunk 的推理延迟，成功率仅为 97.25%。将 $\alpha$ 提高至 1.0 时，平均去噪预算降至 6.155 步，推理延迟降至 187.6 ms/chunk，但成功率略微下降至 97.00%。这说明单纯大幅压缩去噪预算未必能保证动作质量。在 $\alpha = 1.5$ 时，置信度校准实现了更均衡的分布：平均去噪预算保持在适中的 6.332 步，同时成功率提升至 98.50%。进一步将校准强度增至 $\alpha = 2.0$ 并未显著提高效率，反而使成功率降至 97.25%。但总体而言，VLA-Rolling 在测试的校准范围内保持相对稳定，成功率始终高于 97%。

在所有配置中，$\alpha = 1.5$ 以平均仅 6.332 个去噪步达到了最高的 98.50% 成功率，在动作质量与推理效率之间取得了最佳平衡。因此，我们在所有主要实验中均采用 $\alpha = 1.5$ 作为默认校准参数。

**表 5：** LIBERO 上 VLA-Rolling 性能对校准参数 $\alpha$ 的敏感性分析（测试 40 个任务，每个任务 10 个回合）。

| $\alpha$ | 成功率 (%) | 平均去噪步数 | 模型推理耗时 (ms/chunk) |
| :---: | :---: | :---: | :---: |
| 0.0 | 97.25 | 6.861 | 206.7 |
| 1.0 | 97.00 | 6.155 | 187.6 |
| 1.5（默认） | **98.50** | 6.332 | 195.7 |
| 2.0 | 97.25 | 6.349 | 190.9 |

#### D.2 去噪步数转换策略消融
我们测试了将置信度转换为去噪步数的不同聚合方式，并计算了它们的轨迹级累积误差。表 6 的结果表明，总体而言，取最小置信度作为决定去噪步数的依据更符合我们“避免牺牲精度”的需求，因此我们将其选为默认设置。

**表 6：** 不同去噪步数转换策略下的离线轨迹级动作误差。

| 基准 | 变体 | 平均轨迹误差 | 标准差 | 平均去噪步数 |
| :--- | :--- | :---: | :---: | :---: |
| LIBERO | min | 53.739 | 17.311 | 6.33 |
| LIBERO | mean | 54.420 | 17.964 | 4.36 |
| LIBERO | max | 55.989 | 15.979 | 2.77 |
| MetaWorld | min | 6.046 | 2.772 | 7.23 |
| MetaWorld | mean | 6.165 | 2.909 | 5.63 |
| MetaWorld | max | 6.585 | 2.953 | 4.12 |

#### D.3 动作置信度估计器参数量消融
我们在保持 VLA 骨干及所有其他推理配置不变的前提下，通过改变置信度估计器的参数规模来探究 VLA-Rolling 模型容量的影响。我们在 LIBERO 数据集上分别评估了约 10M、30M 和 100M 参数量的三个变体。遵循相同的评估协议，测试全部 40 个任务，每个任务运行 10 个回合，并报告平均成功率、跨任务波动以及 VLA-Rolling 自身引入的推理开销。

如表 7 所示，将估计器规模从 10M 增至 30M 可将平均成功率从 97.25% 提升至 98.00%，而推理开销仅略微增加（从 1.267 ms 增至 1.579 ms）。相比之下，将模型扩展至 100M 参数并未带来额外的性能提升，反而使推理开销增至 1.731 ms。这表明适中的模型规模已足以捕捉继承动作尾部与更新后执行上下文之间的关系，继续扩大模型规模收益有限；同时也证明 VLA-Rolling 的有效性主要源自其动作尾部复用机制，而非单纯堆叠模型参数量。因此，我们在所有主要实验中均采用 30M 参数配置作为默认 VLA-Rolling 模型。

**表 7：** LIBERO 上不同规模 VLA-Rolling 模型的性能与推理开销（跨 40 个任务、每任务 10 个回合统计）。

| VLA-Rolling 模型规模 | 成功率 (%) | VLA-Rolling 自身开销 (ms) |
| :---: | :---: | :---: |
| 10M | $97.25 \pm 5.47$ | $1.267 \pm 0.105$ |
| 30M | $98.00 \pm 5.10$ | $1.579 \pm 0.335$ |
| 100M | $97.25 \pm 7.41$ | $1.731 \pm 0.047$ |

#### D.4 $N^*$ 邻近步数扰动消融
**表 8：** $N^*$ 局部最优性检验。

| 基准 | $N - 1$ $\uparrow$ | **$N$** $\uparrow$ | $N + 1$ $\uparrow$ |
| :--- | :---: | :---: | :---: |
| LIBERO | 97.00 (-0.83) | **97.83** | 96.75 (-1.08) |
| MetaWorld | 66.67 (-1.21) | **67.88** | 67.27 (-0.61) |

为进一步检验由 VLA-Rolling 置信度线性映射得到的自适应去噪预算是否真实反映了继承动作尾部的实际细化需求，我们对预测步长施加了 $\pm 1$ 的扰动。如表 8 所示，正向和负向扰动均会稳定地降低任务性能。在 LIBERO 上，将预测预算改为 $N-1$ 和 $N+1$ 分别使成功率下降 0.83 和 1.08 个百分点；在 MetaWorld 上也观察到类似趋势，成功率分别下降 1.21 和 0.61 个百分点。这种局部敏感性表明，VLA-Rolling 预测的预算与单个动作尾部的实际细化需求高度契合，而非随意的步数削减。

#### D.5 环境相似性统计
**表 9：** 10 步执行时域内的观测与本体感知状态相似性。我们对比时刻 $t$ 的源上下文与时刻 $t + 10$ 的更新后上下文。**Image Cosine** 表示两帧视觉表征之间的余弦相似度；**Image $(1 - \mathrm{MAE})$** 表示 1 减去归一化视觉表征之间的平均绝对误差；**State Cosine** 度量对应本体感知状态之间的余弦相似度。

| 基准 | Image Cosine | Image $(1 - \mathrm{MAE})$ | State Cosine | Standardized State Distance |
| :--- | :---: | :---: | :---: | :---: |
| LIBERO | $0.953 \pm 0.028$ | $0.951 \pm 0.019$ | $0.998 \pm 0.003$ | $0.309 \pm 0.222$ |
| MetaWorld | $0.992 \pm 0.007$ | $0.986 \pm 0.009$ | $0.991 \pm 0.012$ | $0.506 \pm 0.307$ |

这些统计数据表明，在执行 $K = 10$ 步后刷新观测通常并不对应完全不同的环境状态。尽管为了融入新观测到的偏差并防止误差累积，在时间域上进行滚动更新依然十分必要，但相邻上下文之间的高度相似性意味着先前生成的动作尾部在重规划后并不会完全失效。这为 VLA-Rolling 提供了经验基础，使其能够选择性地复用动作尾部所包含的信息，而非无条件将其丢弃并从全新高斯噪声重新生成整个动作块。

---

### E. 真实世界实验细节

#### E.1 真实世界实验设置
在真实世界实验中，我们选用 LeRobot 开源的 `pi05-base` 作为基础模型、AgileX PiPER 六自由度机械臂作为末端执行器，并设计了一项“目标放置突变”任务，以检验置信度对环境变化的依赖性。

该任务分为两个阶段：机械臂抓取土豆并尝试将其放入蓝色盘子中；当土豆接近盘子上方时，人为引入扰动——撤走蓝色盘子并替换为棕色盘子。机械臂必须继续执行动作并将土豆放入棕色盘子中以完成任务。

我们刻意将该任务的语言指令设计得较为模糊，仅表述为 *“place the potato into the plate”（把土豆放进盘子里）*，而不指明颜色，从而使两种目标模式共享相同的语言先验。随后，我们遥操作机械臂分别为蓝色盘子和棕色盘子各采集了 20 条轨迹作为目标放置点。我们首先在目标数据上微调 `pi05-base` 模型，再将微调后的 $\pi_{0.5}$ 模型作为冻结的 VLA 骨干网络来训练动作置信度估计器。

#### E.2 真实世界训练协议
在真实世界部署中，需要考虑异步执行与 VLA-Rolling 的适配问题：异步执行的执行时域同时取决于推理延迟与控制频率。然而，在自适应去噪步数的控制下，我们的推理延迟并非恒定值。由于流匹配在去噪过程中消耗的时间占比相对固定，且基本与去噪步数呈线性关系，因此可以根据各组件的推理耗时来估算整体推理延迟。

根据表 1 中的定义，我们可以形式化地将推理延迟 $C$ 计算为：

$$
C_{\max} = C_{\mathrm{FM}} + C_{\mathrm{VLARP}} + C_{\mathrm{non-FM}} \tag{14}
$$

$$
C_{\min} = \frac{1}{N_{\mathrm{full}}} \cdot C_{\mathrm{FM}} + C_{\mathrm{VLARP}} + C_{\mathrm{non-FM}} \tag{15}
$$

其中 $C_{\mathrm{FM}}$ 与 $C_{\mathrm{VLARP}}$ 分别表示动作专家（Action Expert）和动作置信度估计器的前向计算开销，$C_{\mathrm{non-FM}}$ 表示其余部分的开销。

随后，我们可以估算执行时域的近似分布范围：

$$
K_{\min} = \lfloor C_{\min} \cdot f_{\mathrm{control}} \rfloor, \qquad K_{\max} = \lceil C_{\max} \cdot f_{\mathrm{control}} \rceil, \tag{16}
$$

其中 $f_{\mathrm{control}}$ 表示控制频率。

对于一般模型而言，该分布上下界之间的物理时间差不会超过 100 ms，难以产生过大的环境变化。因此，我们选择在这些执行时域上构建用于训练的数据对，最终训练一个 epoch 后即可投入实际使用。

---

### F. 局限性与未来工作

本工作对跨环境泛化的探索尚有限度。未来可将真实机器人实验扩展至更复杂的任务场景，探究除环境突发变化之外还有哪些因素会影响置信度估计，从而为解释置信度预测机制提供更多证据。在更多机器人本体与交互场景中拓展真实世界评估也是自然的下一步方向。此外，将我们的推理范式与其他推理加速机制相结合同样值得探索——由于本方法无需对原始模型进行任何修改，它具备与其他机制协同加速模型推理的潜力。

---

## 参考文献

1. **Bjorck et al. (2025).** *GR00T N1: An open foundation model for generalist humanoid robots.* arXiv preprint arXiv:2503.14734.
2. **Black et al. (2024).** *$\pi_0$: A Vision-Language-Action Flow Model for General Robot Control.* arXiv preprint arXiv:2410.24164.
3. **Black et al. (2025).** *Training-time action conditioning for efficient real-time chunking.* arXiv preprint arXiv:2512.05964.
4. **Black et al. (2026).** *Real-time execution of action chunking flow policies.* Advances in Neural Information Processing Systems, 38:33383–33407.
5. **Brohan et al. (2023).** *RT-2: Vision-language-action models transfer web knowledge to robotic control.* arXiv preprint arXiv:2307.15818.
6. **Cai et al. (2026).** *Xiaomi-robotics-0: An open-sourced vision-language-action model with real-time execution.* arXiv preprint arXiv:2602.12684.
7. **Chen et al. (2025a).** *NanoVLA: Routing decoupled vision-language understanding for nano-sized generalist robotic policies.* arXiv preprint arXiv:2510.25122.
8. **Chen et al. (2025b).** *RoboTwin 2.0: A scalable data generator and benchmark with strong domain randomization for robust bimanual robotic manipulation.* arXiv preprint arXiv:2506.18088.
9. **Fei et al. (2025).** *LIBERO-Plus: In-depth robustness analysis of vision-language-action models.* arXiv preprint arXiv:2510.13626.
10. **Huang et al. (2026).** *ChainVLA: Chaining Vision-Language-Action Queries through a Unified Execution State for Long-Horizon Manipulation.* arXiv preprint arXiv:2608.02326.
11. **Jia et al. (2026a).** *Action-to-action flow matching.* arXiv preprint arXiv:2602.07322.
12. **Jia et al. (2026b).** *MARS Policy: Multimodality Only When It Matters.* arXiv preprint arXiv:2605.29766.
13. **Jing et al. (2025).** *Mixture of horizons in action chunking.* arXiv preprint arXiv:2511.19433.
14. **Kim et al. (2024).** *OpenVLA: An open-source vision-language-action model.* arXiv preprint arXiv:2406.09246.
15. **Lee et al. (2025).** *MolmoAct: Action reasoning models that can reason in space.* arXiv preprint arXiv:2508.07917.
16. **Li et al. (2026).** *STEP: Warm-started visuomotor policies with spatiotemporal consistency prediction.* arXiv preprint arXiv:2602.08245.
17. **Liang et al. (2026).** *Adaptive action chunking at inference-time for vision-language-action models.* arXiv preprint arXiv:2604.04161.
18. **Liu et al. (2023).** *LIBERO: Benchmarking knowledge transfer for lifelong robot learning.* Advances in Neural Information Processing Systems, 36:44776–44791.
19. **Liu et al. (2025).** *Shifting AI efficiency from model-centric to data-centric compression.* arXiv preprint arXiv:2505.19147.
20. **Liu et al. (2026a).** *Learning native continuation for action chunking flow policies.* arXiv preprint arXiv:2602.12978.
21. **Liu et al. (2026b).** *RDT2: Exploring the scaling limit of UMI data towards zero-shot cross-embodiment generalization.* arXiv preprint arXiv:2602.03310.
22. **Lu et al. (2026).** *Faster: Rethinking real-time flow VLAs.* arXiv preprint arXiv:2603.19199.
23. **Luan et al. (2026).** *SnapFlow: One-step action generation for flow-matching VLAs via progressive self-distillation.* arXiv preprint arXiv:2604.05656.
24. **O'Neill et al. (2024).** *Open X-Embodiment: Robotic learning datasets and RT-X models.* ICRA 2024, pp. 6892–6903.
25. **Octo Model Team et al. (2024).** *Octo: An open-source generalist robot policy.* arXiv preprint arXiv:2405.12213.
26. **Oi et al. (2026).** *Training-Free Acceleration for Vision-Language-Action Models with Action Caching and Refinement.* arXiv preprint arXiv:2607.06370.
27. **Pei et al. (2026).** *Action-aware dynamic pruning for efficient vision-language-action manipulation.* ICLR 2026, pp. 10832–10851.
28. **Pertsch et al. (2025).** *FAST: Efficient action tokenization for vision-language-action models.* arXiv preprint arXiv:2501.09747.
29. **Physical Intelligence et al. (2025).** *$\pi_{0.5}$: A Vision-Language-Action Model with Open-World Generalization.* arXiv preprint arXiv:2504.16054.
30. **Sendai et al. (2025).** *Leave no observation behind: Real-time correction for VLA action chunks.* arXiv preprint arXiv:2509.23224.
31. **Shukor et al. (2025).** *SmolVLA: A vision-language-action model for affordable and efficient robotics.* arXiv preprint arXiv:2506.01844.
32. **Tang et al. (2025).** *VLASH: Real-time VLAs via future-state-aware asynchronous inference.* arXiv preprint arXiv:2512.01031.
33. **Wang et al. (2025).** *SpecPrune-VLA: Accelerating vision-language-action models via action-aware self-speculative pruning.* arXiv preprint arXiv:2509.05614.
34. **Wang et al. (2026a).** *VLA Knows Its Limits: Adaptive Execution Horizons for Robot Policies.* ECCV 2026, pp. 607–623.
35. **Wang et al. (2026b).** *Qwen-VLA: Unifying vision-language-action modeling across tasks, environments, and robot embodiments.* arXiv preprint arXiv:2605.30280.
36. **Wen et al. (2025).** *TinyVLA: Toward fast, data-efficient vision-language-action models for robotic manipulation.* IEEE Robotics and Automation Letters, 10(4):3988–3995.
37. **Wu et al. (2026).** *A pragmatic VLA foundation model.* arXiv preprint arXiv:2601.18692.
38. **Xu et al. (2026).** *Knowing When to Stop: Adaptive Action Chunking via Internal Cross-Attention Dynamics in VLAs.* arXiv preprint arXiv:2609.00908.
39. **Yang et al. (2026).** *EfficientVLA: Training-free acceleration and compression for vision-language-action models.* NeurIPS, 38:40891–40914.
40. **Yu et al. (2020).** *Meta-World: A benchmark and evaluation for multi-task and meta reinforcement learning.* CoRL 2020, pp. 1094–1100.
41. **Zhan et al. (2026).** *SEAM: Smooth Execution of Action-Chunked Motion for Vision-Language-Action Policies.* arXiv preprint arXiv:2607.04609.
42. **Zhao et al. (2023).** *Learning fine-grained bimanual manipulation with low-cost hardware.* arXiv preprint arXiv:2304.13705.
43. **Zhao et al. (2025).** *CoT-VLA: Visual chain-of-thought reasoning for vision-language-action models.* CVPR 2025, pp. 1702–1713.
44. **Zheng et al. (2026).** *X-VLA: Soft-prompted transformer as scalable cross-embodiment vision-language-action model.* ICLR 2026, pp. 60580–60606.
45. **Zhong et al. (2026).** *VLA-OPD: Bridging offline SFT and online RL for vision-language-action models via on-policy distillation.* arXiv preprint arXiv:2603.26666.

