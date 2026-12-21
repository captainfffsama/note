---
tags:
  - "#VLA"
  - "#具身智能"
  - "#预训练"
  - "#数据质量"
---

[toc]

# What Matters in Quality-Aware VLA Pretraining: A Benchmark and Empirical Study (AXIS-Bench)

- **论文**：<https://arxiv.org/abs/2610.18869>
- **主页**：<https://axis-bench.github.io/>
- **作者**：Mingxuan Yan, Litian Gong, Dihong Huang, Zhixu Li, Tianyu Zhang, Wenqian Zhang, Hefeifei Jiang, Peihao Li, Jian Zhang, Mengfei Zhao, ..., Masayoshi Tomizuka, Jianfei Yang, Jiachen Li 等（Georgia Tech, Axis Robotics, UC Riverside, CMU, UC Berkeley, NUS, NTU 等）

---

## 1. 核心问题与动机

大规模人类遥操作演示（crowdsourced / human demonstrations）天然包含大量**次优行为（suboptimal behaviors）**，例如犹豫停顿、绕远路、抓取试错、动作抖动甚至局部失败。

在用这类混合质量数据进行 **VLA 预训练（Pretraining） $\rightarrow$ 下游目标任务微调（Target-Task Fine-Tuning, FT）** 的两阶段范式中，核心争议在于：**预训练阶段究竟该如何利用“演示质量（Demonstration Quality）”信号，才能最大化下游微调后的任务成功率？**

以往工作（如 $\pi_{0.6}^*$ / RECAP 的二值优势条件化、AWR 加权、启发式数据过滤等）各自在私有数据集和不同训练预算下验证，缺乏受控对比。为此，作者提出了 **AXIS-Bench**，在严格对齐**模型初始化、预训练数据池、更新步数预算与评测场景**的前提下，对 **3 种质量利用机制 $\times$ 2 种奖励定义 $\times$ 2 种标签粒度 $\times$ 3 种主流 VLA 架构** 进行了系统性实证研究。

---

## 2. AXIS-Bench 基准与方法体系

### 2.1 AXIS-Bench 核心设计
1. **数据规模与可重放状态（Replayable States）**：
   - 包含 **5,000 条**自然次优的人类众包仿真演示用于预训练，下游评测覆盖 **24 个目标仿真任务**（共 **354 条**下游微调演示）。
   - 动作空间采用兼容 DROID 的接口：**7 维关节速度 + 1 维夹爪指令（15 Hz）**。
   - 不仅记录图像、指令与本体感知，还完整保存了底层**物体几何位姿与手指-物体接触状态（contact states）**，支持在同一批轨迹上离线重算任意奖励函数与质量标签。
2. **工作空间对齐重渲染（Workspace-Aligned Rendering）**：
   - 为了弥合 Sim-to-Real 视觉域差距，保持底层录制的机器人动作与物理接触轨迹严格不变，将仿真相机视角（内外参）、桌面布局和背景资产对齐到真实物理工作空间进行重渲染，直接服务于真机目标任务预训练。

### 2.2 两种基于状态的进度奖励（State-Derived Progress Rewards）
如何定义“好数据”？论文在 Section 4.1 中对比了两种无需人工逐帧标注、由物理状态导出的进度信号 $z_t \in \{r_t, R_t\}$：

1. **以物体为中心的奖励（Object-Centric Reward, $r_t$）**：
   - 仿真环境原始内置奖励在每一帧把“物体任务进度 $p_t \in [0, 1]$”和“末端靠近物体的距离塑形项 $c_t = 1 - \tanh(5 d_t)$”（$d_t$ 为末端到目标物体的距离）线性耦合在一起：
     $$r_t = 0.8 \, p_t + 0.2 \, c_t$$
   - 不显式区分任务所处的时间阶段，全程混杂着末端位置与物体状态。

2. **接近感知的分阶段奖励（Approach-Aware Reward, $R_t$）**：
   - **第一步：从耦合奖励 $r_t$ 中代数反解出纯粹的“物体自身任务进度” $p_t$**（消去 $0.2 c_t$ 末端靠近加分项，并用 $\operatorname{clip}$ 消除数值误差）：
     $$p_t = \operatorname{clip}\left(\frac{r_t - 0.2 \, c_t}{0.8}, 0, 1\right)$$
   - **第二步：以首次持续接触时刻 $t_c$ 切分两阶段并做相对基线归一化**（$t_c$ 定义为**首次连续至少 3 帧手指-物体接触**的第一帧）：
     $$R_t = \begin{cases} \lambda \operatorname{clip}\left(\dfrac{d_0 - d_t}{d_0 - d_{t_c}}, 0, 1\right), & t < t_c \quad \text{（接触前：Approach 阶段）} \\[10pt] \lambda + b + (1 - \lambda - b) \operatorname{clip}\left(\dfrac{p_t - p_{t_c}}{1 - p_{t_c}}, 0, 1\right), & t \ge t_c \quad \text{（接触后：Manipulation 阶段）} \end{cases}$$
     其中超参取 $\lambda = 0.5, \; b = 0.1$（即接触前取值 $[0, 0.5]$，接触瞬间给予 $b=0.1$ 的接触跃迁偏置跳到 $0.6$，接触后操作区间为 $[0.6, 1.0]$）。
   - **第三步：跨接触边界窗口截断（Phase-Boundary Truncation）**：在计算长度为 $H=10$ 帧的片段增量 $\Delta_t^{\text{raw}} = z_{\min(t+H-1, T-1)} - z_t$ 时，若窗口跨越了 $t_c$，必须在 $t_c$ 处截断并按有效帧重缩放，防止把 $b=0.1$ 的接触阶跃偏置误算作局部平滑动作进度。
   - **设计直觉**：纯 Object-Centric 指标 $r_t$ 混杂了 $0.2 c_t$，导致“抓空后在物体旁徘徊”或“推着物体乱晃但手没离开物体”产生虚假高分/噪声；而 Approach-Aware 先剥离出纯物体进度 $p_t$，再以接触时刻的状态 $p_{t_c}$ 为新起点，通过 $\frac{p_t - p_{t_c}}{1 - p_{t_c}}$ 严格考核接触后是否完成了剩余的物体操作。

### 2.3 两种质量标签粒度（Label Granularities）
基于固定时间窗口（如 $H = 10$ 帧）内的原始进度变化 $\Delta_t^{\text{raw}} = z_{\min(t+H-1, T-1)} - z_t$，导出两个尺度的质量分数：
1. **片段级标签（Chunk-level Label, $\Delta_t$）**：衡量当前动作块（Action Chunk）在局部短窗口内的即时进度增量，捕捉“这一小步走得好不好”。
2. **轨迹级标签（Episode-level Label, $P_e$）**：统计整条轨迹所有保留时间步中产生正向进度的帧占比，捕捉“整条演示的全局执行风格与效率”。

### 2.4 三种质量利用范式（Learning Methods）
在对齐训练更新步数（matched training budget）的前提下，对比以下方法与 **Plain BC（均匀采样的标准行为克隆）**：
1. **损失加权（Loss Weighting）**：
   - 借鉴 AWR（Advantage-Weighted Regression）思想，保留全部数据，按质量分数缩放每个时间步的流匹配损失 $\ell_t$：
     $$w_t = \min(\exp(10 \Delta_t), 2), \quad \mathcal{L}_{\text{weight}} = \frac{\sum_t w_t \ell_t}{\sum_t w_t}$$
   - Episode 级加权则将 $P_e$ 映射为整条轨迹共享的权重，并对齐 Chunk 级权重的经验分布。
2. **样本过滤（Sample Filtering）**：
   - 如 **Top-50% Filtering**，按 $\Delta_t$（Chunk 级）或 $P_e$（Episode 级）排序，直接丢弃后 50% 的低质量片段或轨迹，仅在高质量子集上训练相同步数，并设置 **Random-Selection（随机保留相同时间步）** 作为严格对照基线。
3. **质量标签条件化（Quality-Label Conditioning）**：
   - **保留全部数据且均匀采样**，将整个预训练数据集的有效质量分数按**五等分位（Quintiles）**离散化为 $q \in \{1, 2, 3, 4, 5\}$（从低质到高质；无法打分的轨迹赋予中性标签 `3`）。
   - 直接在语言指令后拼接文本标签（如 `Quality: 5`）作为条件输入训练 VLA。

### 2.5 评测的三种异构 VLA 模型
- **$\pi_{0.5}$**：从公开的 $\pi_{0.5}\text{-DROID}$ 强基座权重初始化（代表强先验大容量流匹配 VLA）；
- **X-VLA**：从公开的 X-VLA base 权重初始化（代表带 Soft-Prompt 机制的跨机体 Transformer VLA）；
- **SmolVLA**：冻结预训练 VLM（SmolVLM-2）+ 随机初始化的轻量化 Flow-Matching Action Expert（代表从零训练动作专家的轻量级 VLA）。

---

## 3. 论文六大核心实验结论

### 结论 1：Approach-Aware Episode Conditioning 是跨架构最稳健的“全能赢家”
- 在全部三种 VLA 架构上，**接近感知的轨迹级条件化（Approach-Aware Episode Conditioning）** 配合下游带标签微调与高质推理，**一致超越了 Plain BC 基线**：
  - **$\pi_{0.5}$**：从 Plain BC 的 **57.42%** 提升至 **58.00%**（强基座在高位仍有净增益）；
  - **SmolVLA**：从 Plain BC 的 **5.08%** 提升至 **8.83%**（相对提升约 **+73.8%**，对从头训练 Action Expert 的小模型提升极其显著）；
  - **X-VLA**：在 25.75% 的 Plain BC 基线上同样取得稳定正向提升。
- **核心原因**：既没有像 Filtering 那样损失视觉/状态覆盖度（状态多样性对 VLA 泛化至关重要），又通过语言质量标签将次优行为（犹豫、绕路）与高效行为在表征空间中解耦，同时 Approach-Aware 奖励准确区分了“靠近”与“接触操作”两个物理阶段。

### 结论 2：学习方法与标签粒度存在强耦合——“条件化偏爱 Episode 级，过滤偏爱 Chunk 级”（但存在模型依赖的反转）
- **平均趋势**：
  - **Conditioning 普遍偏爱粗粒度的 Episode 标签（$P_e$）**：语言条件输入天然适合编码整条轨迹的全局执行风格与流畅度；若每 10 帧频繁跳变一次文本 `Quality: q` 标签（Chunk 级），容易引入高频条件噪声，干扰策略连贯性。
  - **Filtering 普遍偏爱细粒度的 Chunk 标签（$\Delta_t$）**：次优人类轨迹往往“局部有瑕疵（如某几秒停顿或抓偏），但其余片段仍有高价值”。整条轨迹一刀切丢弃（Episode Filtering）会误杀大量有效交互帧；而 Chunk Filtering 能精准剔除停顿/回退片段、保留局部有效动作起点。
- **模型与奖励依赖的反转（Reversals）**：
  - 这一规律并非绝对教条！当切换为 Object-Centric 奖励时，$\pi_{0.5}$ 的 Conditioning 反而偏向 Chunk 标签，而 X-VLA 的 Filtering 在 Approach-Aware 下 Episode 级增益（+5.75 pp over random）高于 Chunk 级（+2.58 pp），在 Object-Centric Chunk Filtering 下甚至比随机采样低 -3.00 pp。说明**奖励定义错误时，盲目细粒度过滤反而有害**。

### 结论 3：Loss Weighting（AWR 风格加权）表现最不稳定，性价比低于 Conditioning
- 损失加权高度敏感于“奖励定义 $\times$ 标签粒度 $\times$ 模型架构”的组合（例如 Object-Centric 加权偏向 Episode 标签，而 Approach-Aware 加权在 $\pi_{0.5}$/X-VLA 上偏向 Chunk 标签，在 SmolVLA 上却反转偏向 Episode 标签）。
- 相比之下，流匹配损失被指数权重放大后容易改变有效步长与梯度方差，收益不如直接用离散分位数做语言条件化稳定。

### 结论 4：下游微调必须保留“常数高质量标签（Constant-Tag FT）”，切忌裸指令微调
- 下游目标任务的少量微调数据（354 条）通常没有相对质量排序。论文对比了微调时去掉标签（**Plain FT**）与统一打上最高质量标签 `Quality: 5`（**Constant-Tag / Tagged FT**）：
  - **无论推理时带不带标签（Tagged vs. Untagged Inference），Constant-Tag FT 的平均成功率均显著高于 Plain FT**。
  - **核心机理**：在预训练阶段，VLM 已经建立了 `Quality: 5` 与“果断、高效动作分布”的条件映射；微调时保留该常数标签能维持输入格式一致、避免提示词分布偏移（Prompt Distribution Shift），直接激活预训练学到的高质量行为模态。
  - **推理阶段细微差异**：SmolVLA 在 Tagged FT 后使用 `tag-5` 推理有显著额外增益（如 +5.00 pp）；而 X-VLA 等架构在完成 Tagged FT 后已将高质量行为内化，Untagged 推理有时也能取得极佳甚至略优的表现。

### 结论 5：数据规模缩放效应（Scaling with Dataset Size: 1K / 2.5K / 5K）因基座先验强弱而异
- 在 1,000、2,500、5,000 条演示的缩放实验中：
  - **弱动作先验模型（SmolVLA）**：在 **1K、2.5K、5K 全尺度**下，Episode Conditioning 均大幅碾压 Plain BC——动作专家从零学习时，越早区分好坏数据越不容易被次优噪声带偏。
  - **强动作先验模型（$\pi_{0.5}$）**：在 1K 和 2.5K 小数据预算下，Conditioning 略低于 Plain BC，直到 **5K 规模**才反超（58.00% vs. 57.42%）。原因在于强基座需要足够多的数据样本和更新步数，才能将新引入的质量文本 Token 与原有动作流空间充分对齐。
  - **中等模型（X-VLA）**：在 1K 和 5K 优于 Plain BC，2.5K 处存在轻微波动（20.75% vs. 21.50%）。

### 结论 6：真机实验验证——“工作空间对齐仿真预训练”带来跨越式提升，质量条件化锦上添花
- 在 **Franka FR3** 真机平台的 **10 个富接触操作任务**（嵌套 Nesting、堆叠 Stacking、对齐 Alignment、旋转 Rotation、按压 Pressing、关闭 Closing、插入 Insertion、拔出 Extraction 等，每任务 12 种布局 $\times$ 2 次试验）上基于 $\pi_{0.5}$-base 评测：
  - **无 AXIS 仿真预训练（仅真机微调 FT-only）**：成功率仅为 **9.6%**；
  - **加入工作空间对齐仿真预训练（Plain BC）**：成功率暴涨至 **31.7%**（**+22.1 pp**，超 3 倍提升！）；
  - **进一步采用 Quality-Aware Episode Conditioning（五分位标签，无法打分轨迹标 `3`，下游 Tagged FT + Tag-5 推理）**：成功率进一步提升至 **32.5%**（在强基座高位再增 **+0.83 pp**）。

---

## 4. 延伸提炼：VLA 预训练与后训练的实战工程经验总结

结合本论文（AXIS-Bench）的实证结论以及近期前沿 VLA 工作（如 $\pi_{0.6}^*$ / RECAP、LingBot-VLA 2.0、X-VLA、SmolVLA、VLA-Precision 等），可以归纳出一套高价值的 **VLA 数据治理与训练 Recipe**：

### 经验 1：处理众包/次优遥操数据时，“保留全量 + 质量条件化”优于“一刀切过滤”
- **误区**：拿到混杂了新手遥操、犹豫、慢速或纠偏的预训练数据时，直接按轨迹总时长或成功率把后 50% 的 Episode 全部删掉。
- **最佳实践**：
  1. **底层物理清洗（Chunk 级剔除极端废帧）**：先做基础预处理——剔除长时间完全静止帧（如 >95% 不动或遥操发呆段）、剔除三阶差分 Jerk/加速度爆表的硬件异常抖动帧（参考 LingBot-VLA 2.0 与 AXIS-Bench Chunk Filtering 经验）。
  2. **剩余次优轨迹全部保留，改用分位数标签条件化（Quintile Conditioning）**：次优轨迹依然提供了宝贵的**边缘状态视觉覆盖（OOD State Coverage）和恢复路径**。按质量分数排五等分位（`Quality: 1` ~ `Quality: 5`），拼入语言 Prompt 训练。遇到没有状态奖励或无法自动打分的异构无标数据，**赋中性标签 `Quality: 3` 即可无缝混训**，无需丢弃！

### 经验 2：设计自动质量打分器/奖励时，必须做“接触阶段解耦（Contact / Phase Awareness）”
- 机械臂操作天然具有非平滑的接触动力学切换。如果用单一的“末端到目标距离 + 物体到终点距离”线性加权打分，抓空后在物体附近徘徊的轨迹也会拿高分，用来做 Filtering 甚至会跑输随机采样（论文中 X-VLA Object-Centric Chunk Filtering 掉点 -3.00 pp 即是血泪教训）。
- **实操建议**：在仿真或带力控/夹爪状态反馈的真机数据中，**以夹爪闭合或接触力突变作为阶段锚点**，接触前考核“接近效率（无绕路、无停顿）”，接触后考核“任务状态推进”。

### 经验 3：预训练加了元数据 Condition，下游 SFT 微调一定要做“Format & Positive-Tag 对齐”
- 无论预训练用的是 `Quality: 1~5`（AXIS-Bench）还是 `Advantage: positive/negative`（$\pi_{0.6}^*$），在下游小样本 SFT 微调时：
  - **绝对不要裸输原始指令（Plain FT）**！这会造成条件分布断层，白白浪费预训练学到的条件控制能力。
  - **标准动作**：给所有人工精选的下游 SFT 演示统一硬编码挂上最高档标签（如 `Quality: 5` 或 `Advantage: positive`）。
  - 如果希望推理时同时支持无标签调用或做 Classifier-Free Guidance（CFG），可在预训练阶段像 $\pi_{0.6}^*$ 那样以 10%~30% 概率随机 Dropout 质量标签，并在微调后对每个特定架构做一次 `Tagged Inference` vs `Untagged Inference` 的小规模 A/B 验证。

### 经验 4：Flow-Matching / Diffusion VLA 慎用指数级 Loss Weighting（AWR）
- 连续动作流匹配（Flow Matching）的损失本身随时间步噪声尺度 $\eta \in [0, 1]$ 剧烈变化。再乘上 $\exp(\beta \Delta_t)$ 形式的样本质量权重，极易引发有效 Batch Size 缩水与梯度方差变大，且超参跨架构极其脆弱。
- **替代方案**：在预训练阶段优先用 **离散文本/Token 条件化（Conditioning）**；若到了真机在线 RL 后训练阶段需要结合优势函数更新 Action Expert，应采用截断/Softplus 相对优势损失 + 冻结参考策略正则化（$\mathcal{L}_{\text{ref}}$，如 VLA-Precision），防止策略漂移。

### 经验 5：不同规模与初始化状态的 VLA，数据质量策略的“起效阈值”不同
- **从零训练 Action Expert 或小参数模型（如 SmolVLA 级别）**：抗噪能力弱，极易对次优多峰动作分布产生平均化拟合（Mode Averaging）。哪怕只有 **1K 条**预训练数据，也必须立刻上质量条件化或 Chunk 级清洗，收益立竿见影（+70% 以上相对提升）。
- **已在大规模跨机体数据上充分预训练的强基座（如 $\pi_{0.5}$-DROID 级别）**：在小规模数据（<2.5K）上改 Prompt 格式加新质量 Token，初期可能因适应新条件格式而轻微掉点；**必须保证足够的数据规模（$\ge 5\text{K}$ trajectories）和训练步数**，让新条件 Token 充分收敛，才能释放正向增益。

### 经验 6：低成本提升真机复杂接触任务的杀手锏——“Workspace-Aligned Sim-to-Real Pretraining”
- 真机只采几十条微调数据直接训富接触任务（插拔、嵌套、对齐），哪怕用 $\pi_{0.5}$ 强基座也只有 **9.6%** 成功率。
- **高性价比落地路径**：不需要仿真物理动力学与真机 100% 一致，只要把现成的大规模仿真轨迹（保留动作与接触逻辑）按照**真机工作空间的相机内外参、桌面高度与背景**做一次**工作空间对齐重渲染（Workspace-Aligned Rendering）**，先做一轮仿真预训练再接真机少量数据 SFT，就能把真机成功率从 **9.6% 直接拉升到 31.7%~32.5%**——这是在实际业务落地中远比调微调超参回报率高得多的工程杠杆。
