# $\pi_1$ 参考文献 [104, 105, 106] 深度通俗解读：VLA 预训练与部署中的强化学习三大范式

> **背景导读：** 在 [paper_zh.md](./paper_zh.md) 第 2 节“相关工作 — 预训练中的强化学习”（第 41 行）中，$\pi_1$ 作者指出：早期 VLA 的强化学习（RL）大多只停留在模仿学习之后的“小规模后训练微调”，而**近期前沿工作开始探索如何将强化学习直接引入 VLA 的预训练与大规模闭环进化中**，并重点点名了三条极具代表性的技术路线：
> - **[104] DLR** (*Discover, Learn, and Reinforce*, arXiv:2511.19528)：**把强化学习当作可扩展的“多样化预训练数据生成引擎”**。
> - **[105] ActionX** (*Pre-training Action Experts with RL*, Frontiers in Neurorobotics 2026)：**在联合 VLM 微调前，先用强化学习独立“预训练流匹配动作专家”**。
> - **[106] LWD** (*Learning While Deploying*, arXiv:2605.00416)：**将策略与分布评论家的离线 RL 预训练，与 16 台双臂真机机群的大规模在线部署后训练无缝耦合**。

为了方便可视化查看每个模块的输入输出、张量形状流转和损失计算，同目录下已生成 4 份原生可编辑的 `.drawio` 架构图（在 VS Code 安装 `Draw.io Integration` 插件或拖入 `https://app.diagrams.net` 即可交互查看与编辑）：
1. 全景对比图：[refs_104_105_106_comparison.drawio](./refs_104_105_106_comparison.drawio)
2. 文献 [104] DLR 架构与张量流转图：[ref104_dlr_architecture.drawio](./ref104_dlr_architecture.drawio)
3. 文献 [105] ActionX 架构与张量流转图：[ref105_actionx_architecture.drawio](./ref105_actionx_architecture.drawio)
4. 文献 [106] LWD 架构与张量流转图：[ref106_lwd_architecture.drawio](./ref106_lwd_architecture.drawio)

---

## 一、 三篇论文全景速览表

| 维度 | 参考文献 [104] **DLR** | 参考文献 [105] **ActionX** | 参考文献 [106] **LWD** |
| :--- | :--- | :--- | :--- |
| **论文标题** | *Discover, Learn, and Reinforce: Scaling VLA Pretraining with Diverse RL-Generated Trajectories* | *ActionX: Pre-training Action Experts with Reinforcement Learning for VLA Models* | *Learning While Deploying: Fleet-Scale Reinforcement Learning for Generalist Robot Policies* |
| **核心机构** | 港科大、清华、武大、微软研究院 | 中国科大 (USTC)、瑞典皇家理工 (KTH) | 上海创智学院、智元机器人 (AgiBot)、哥伦比亚大学 |
| **一句话通俗比喻** | 请一群不同流派的“武术替身”(轻量多模式 RL) 在影棚穷举各种过关招式拍成海量录像，再喂给 VLA 大模型看录像自学 | 冻住博学的“大脑”(VLM)，先把“小脑和四肢”(动作专家) 扔进模拟场靠 RL 练出肌肉记忆，上真机只需师傅教几十遍就能学会 | 16 台双臂真机同时上岗干活，遇挫有老员工顺手扶一把 (人工接管)；云端导师用“概率分布打分表”和“无损向量场微调术”让全员越干越强 |
| **要解决的核心痛点** | 人类遥操作数据太贵；但普通 RL 只会坍缩到**单一死板套路**，生成的数据缺乏行为多样性，喂给 VLA 预训练泛化极差 | 传统 VLA 的流匹配动作头随机初始化，**冷启动需要海量人类示范**，且早期大梯度容易冲坏预训练好的 VLM 语义表征 | 静态离线数据集无法覆盖真实世界的**长尾分布偏移**；且对多步去噪的流匹配 VLA 直接做在线 Q 学习反向传播（BPTT）会**梯度爆炸** |
| **RL 介入的阶段** | **上游数据引擎层**（训练多模式小策略生成预训练轨迹库） | **模块先验预训练层**（Stage 1 冻结 VLM，用块级 PPO 预训练流匹配动作专家） | **离线预训练 + 真机机群在线闭环层**（DIVL 分布评论家 + QAM 伴随匹配策略提取） |
| **基础骨干与动作头** | 上游 RL：`ResNet-18` + 条件 MLP；下游 VLA：`OpenVLA` (7B) / $\pi_0$ (3B) | VLM：`InternVL3-1B` (`InternViT-300M` + `Qwen2.5-0.5B`)；动作头：8 层自注意力流匹配 Transformer | VLM：`SigLIP-So400M` + `Gemma 3-270M-IT` (或 PaliGemma 体系)；动作头：~300M 流匹配专家；评论家：C51 分布 $V_\psi$ + 双头 $Q_\phi$ |
| **核心损失函数** | ① 互信息变分损失 $\mathcal{L}_{\text{Discover}}$<br>② 条件行为克隆 $\mathcal{L}_{\text{Learn}}$<br>③ PPO + 成功门控多样性势能塑形 $\mathcal{L}_{\text{Reinforce}}$ | ① Stage 1：动作块级 PPO 裁剪损失 $\mathcal{L}_\rho$ + 价值回归 $\mathcal{L}_V$<br>② Stage 2：条件流匹配速度回归损失 $\mathcal{L}_{\text{FM}}$ | ① DIVL 分布交叉熵损失 $\mathcal{L}_V$ + 自适应 $\tau$-分位数 TD 损失 $\mathcal{L}_Q$<br>② QAM 伴随匹配损失 $\mathcal{L}_{\text{QAM}}$ + 接管帧 BC 流匹配损失 $\mathcal{L}_{\text{FM-BC}}$ |

---

## 二、 参考文献 [104]：DLR — 把强化学习变成“不偏科”的多样化数据工厂

- **论文信息：** Rushuai Yang et al., *"Discover, Learn, and Reinforce: Scaling Vision-Language-Action Pretraining with Diverse RL-Generated Trajectories"*, arXiv:2511.19528 (2025).
- **配套架构图：** [ref104_dlr_architecture.drawio](./ref104_dlr_architecture.drawio)

### 1. 它要解决什么问题？（通俗理解）
训练像 OpenVLA 或 $\pi_0$ 这样的通用机器人大模型，最缺的是**海量且多样化的操作轨迹数据**。
- **找人采集（人类遥操作）：** 动作虽然自然多样（比如把杯子推过去，有人从左边绕，有人从右边推，有人先抓把手再放），但人工成本极高，难以扩展到百万条规模。
- **让普通 RL 自己跑数据：** 仿真器里跑 RL 虽然便宜，但标准 RL 有一个致命毛病——**模式坍缩（Mode Collapse）**。一旦 RL 偶然发现“从左边直推”能拿满分，它就会把这招练成肌肉记忆，成千上万次全走同一条窄路。用这种“死板单一”的轨迹去预训练 VLA，模型一遇到障碍物挡住左边就彻底傻眼。
- **为什么不能直接把“任务奖励 + 多样性奖励”加在一起跑 RL？** 作者指出这会引发**探索冲突（Exploration Conflict）**：在策略还没学会怎么做完任务时，多样性奖励会诱惑机器人为了“标新立异”而在原地乱甩胳膊，反而拿不到任务成功奖励；反过来任务奖励又会压制多样性探索。

**DLR 的破局思路：** 把“找不同套路”和“把套路练精”**彻底拆成三个解耦阶段（Discover $\to$ Learn $\to$ Reinforce）**，既保留人类的多流派多样性，又享受 RL 的高成功率和无限造数据能力。

### 2. 数据是如何进行预处理的？
DLR 涉及**上游 RL 数据引擎预处理**与**下游 VLA 语料打包预处理**两套流水线（主要在 LIBERO 四大基准套件 `Spatial` / `Object` / `Goal` / `Long` 上评测）：
1. **上游 RL 输入预处理（少量人类种子示范 $\mathcal{D}_{\text{human}}$ 与仿真交互帧）：**
   - **视觉图像：** 采集第三人称相机 RGB 画面（原始渲染分辨率通常为 `128×128×3` 或 `256×256×3`），缩放对齐后将 `uint8` 像素值 `[0, 255]` 除以 `255.0` 转为 `[0, 1]` 浮点数，并按 ImageNet 均值/标准差做通道标准化，转为通道优先张量 `[B, 3, 128, 128]`。
   - **本体感知状态（Proprioception）：** 提取 Franka 机械臂的底层状态（末端执行器 3D 位置 `3` + 四元数姿态 `4` / 或关节位置 + 左右夹爪指间距 `2`，共 `8` 维连续向量），做零均值单位方差标准化得到 `[B, 8]`。
   - **动作空间：** 7 自由度连续控制量（末端 3D 位移增量 $\Delta x, \Delta y, \Delta z$ + 3D 旋转增量 $\Delta r_x, \Delta r_y, \Delta r_z$ + 1D 夹爪开合指令），归一化裁剪到 `[-1, 1]`，形状为 `[B, 7]`。
2. **下游 VLA 预训练语料清洗与转换（Trajectory Curation）：**
   - **成功过滤与均衡采样：** 在 Stage 3 训练达标后，对全部 $K$ 个潜模式均匀采样大量交互轨迹，**严格过滤掉失败回合（仅保留成功指示器 $y_i = 1$ 的轨迹）**，确保各种不同解法在数据集中比例均衡。
   - **适配不同 VLA 的格式预处理：**
     - 若喂给 **OpenVLA**：图像统一缩放至 `[B, 3, 224, 224]`；7 维连续动作按数据集第 1% ~ 99% 分位数归一化到 `[-1, 1]`，随后均匀离散化进 **256 个分箱（Bins）**，映射为词表末尾的 7 个离散动作 Token `[B, 7]`。
     - 若喂给 **$\pi_0$**：图像缩放填充至 `[B, 3, 224, 224]`；连续动作与本体状态按均值方差（或分位数）归一化，切分为长度为 $H$（如 $H=50$）的连续动作块张量 `[B, H, 7]`。

### 3. 模型设计、各模块输入输出与张量形状变化
DLR 的上游模型由**共享状态特征编码器**、**模式发现编码器（Stage 1）**、**模式条件化策略 Actor（Stage 2 & 3）** 以及 **价值网络 Critic（Stage 3）** 组成：

```mermaid
flowchart LR
    IMG["RGB图像<br/>[B, 3, 128, 128]"] --> RES["ResNet-18 视觉主干<br/>输出 [B, 512]"]
    PROP["本体状态<br/>[B, 8]"] --> PMLP["本体 MLP<br/>输出 [B, 64]"]
    RES --> CAT1["状态拼接 h_t<br/>[B, 576]"]
    PMLP --> CAT1
    CAT1 --> QPHI["Stage 1: 模式编码器 q_phi(z|s)<br/>输出 Logits [B, K]"]
    QPHI --> ZLAT["离散潜模式 z (One-Hot/Gumbel)<br/>[B, K] -> 嵌入 [B, 64]"]
    CAT1 --> CAT2["条件特征拼接 c_t<br/>[B, 640]"]
    ZLAT --> CAT2
    CAT2 --> ACTOR["Stage 2&3: Actor MLP pi_theta(a|s,z)<br/>输出均值/方差 [B, 7], [B, 7] -> 动作 [B, 7]"]
    CAT2 --> CRITIC["Stage 3: Critic MLP V_psi(s,z)<br/>输出状态价值 [B, 1]"]
```

各模块张量流转明细表（设批大小为 `B`，在线 RL 并行环境数为 `N`，回合时间步长为 `T`，离散行为模式总数为 `K`，如 `K=4` 或 `8`）：

| 阶段 / 模块 | 输入张量及形状 | 内部运算操作 | 输出张量及形状 |
| :--- | :--- | :--- | :--- |
| **1. 视觉编码器 (`ResNet-18`)** | 预处理后图像 $I_t$: `[B, 3, 128, 128]` | 4 个残差阶段卷积降采样（空间尺寸 `128 -> 64 -> 32 -> 16 -> 8 -> 4`）+ 全局平均池化 GAP `[B, 512, 1, 1]` + Flatten | 视觉特征向量 $v_t$: `[B, 512]` |
| **2. 本体编码与状态融合** | 本体状态 $s_{\text{prop}}$: `[B, 8]`<br>视觉特征 $v_t$: `[B, 512]` | 本体状态经线性层+ReLU 映射为 `[B, 64]`，与 $v_t$ 沿特征维拼接 | 紧凑多模态状态表征 $h_t$: `[B, 576]` |
| **3. 模式编码器 $q_\phi(z \mid s)$ (Stage 1 Discover)** | 示范状态表征 $h_t$: `[B, 576]` | MLP 分类/变分编码器（`576 -> 256 -> K`）+ Softmax / Gumbel-Softmax 重参数化（训练时可微采样，打标签时取 `argmax` 或采样 One-Hot） | 模式后验概率: `[B, K]`<br>离散潜模式编码 $z$: `[B, K]`（在 VAE 辅助训练中配套解码器 $p_\omega(\hat{h}_t \mid z)$ 重构 `[B, 576]`） |
| **4. 模式嵌入与条件拼接 (Stage 2 & 3)** | 状态表征 $h_t$: `[B, 576]`<br>潜模式编码 $z$: `[B, K]` | 潜模式经嵌入层 `Linear(K, 64)` 得到 $e_z$ `[B, 64]`，与 $h_t$ 拼接 | 模式条件化上下文 $c_t$: `[B, 640]` |
| **5. 模式条件化策略 $\pi_\theta(a \mid s, z)$ (Actor)** | 条件上下文 $c_t$: `[B, 640]`（在线收集时为 `[N, T, 640]`） | 3 层 MLP（`640 -> 256 -> 256 -> 14`），拆分为对角高斯分布的均值 $\mu_\theta$ 和对数标准差 $\log \sigma_\theta$，经 `tanh` 挤压采样 | 动作均值/标准差: 各 `[B, 7]`<br>连续控制动作 $a_t$: `[B, 7]`（在线轨迹 `[N, T, 7]`） |
| **6. 模式条件化价值头 $V_\psi(s, z)$ (Critic, Stage 3)** | 在线交互上下文 $c_t$: `[N, T, 640]` | 3 层独立 MLP（`640 -> 256 -> 256 -> 1`） | 状态价值估计 $V_t$: `[N, T, 1]` |

### 4. 损失函数是如何计算的？
DLR 的三个阶段各有专职损失函数，层层递进：

1. **Stage 1（Discover — 信息论互信息最大化损失）：**
   完全在离线人类示范数据 $\mathcal{D}_{\text{human}}$ 上运行，目标是最大化潜模式变量 $Z$ 与状态 $S$ 之间的互信息 $I(Z; S) = H(Z) - H(Z \mid S)$（让同一个 $z$ 对应的状态轨迹高度一致，不同 $z$ 对应的轨迹截然不同）。固定均匀分类先验 $p(z) = \text{Uniform}(1, \dots, K)$，其变分目标（结合 VAE 重构正则）等价于最小化：
   $$\mathcal{L}_{\text{Discover}}(\phi, \omega) = \mathbb{E}_{s \sim \mathcal{D}_{\text{human}}, z \sim q_\phi(z \mid s)} \left[ -\log p_\omega(s \mid z) - \lambda_{\text{MI}} \log q_\phi(z \mid s) \right] + \beta \, D_{\text{KL}}\left( q_\phi(z \mid s) \parallel p(z) \right)$$
   > **直觉解释：** 就像一位教练先看人类高手录像，自动把录像归类贴上“流派 1（左绕抓取）”、“流派 2（右推抓取）”等 $K$ 张标签，完全不需要机器人在环境里瞎撞。

2. **Stage 2（Learn — 模式条件化行为克隆损失）：**
   用训练好的编码器 $q_\phi(z \mid s)$ 为每条人类示范打上模式标签 $z$，通过最大似然监督学习初始化策略网络 $\pi_\theta(a \mid s, z)$：
   $$\mathcal{L}_{\text{Learn}}(\theta) = \mathbb{E}_{(s, a) \sim \mathcal{D}_{\text{human}}, \, z \sim q_\phi(z \mid s)} \left[ -\log \pi_\theta(a \mid s, z) \right]$$
   对于高斯策略，这就等价于带方差加权的均方误差（MSE）损失。这一步把每个流派 $z$ 的策略都精准放到成功轨迹的“起跑线”上。

3. **Stage 3（Reinforce — 模式条件化在线 PPO + 成功门控多样性势能塑形）：**
   在仿真环境中每回合先均匀采样一个固定流派 $z \sim p(z)$，跑完一整条轨迹 $\tau_i$。环境仅给稀疏任务成功奖励 $r^{\text{task}}$（成功完成任务得 `1`，否则 `0`）。
   - **成功门控的势能多样性奖励（防止探索冲突的关键技巧）：** 若额外叠加内在多样性奖励，作者严格用二值成功指示器 $y_i \in \{0, 1\}$ 做门控定义势函数 $\Phi_g(s_{i,t}) = y_i \cdot \hat{d}(s_{i,t})$（其中 $\hat{d}$ 衡量该状态在一组轨迹中的差异度），并利用**基于势函数的奖励塑形（Potential-Based Shaping，理论上不改变最优任务目标）**计算步级多样性奖励：
     $$r^{\text{div}}_{i,t} = \gamma \Phi_g(s_{i, t+1}) - \Phi_g(s_{i,t}), \qquad r_{i,t} = r^{\text{task}}_{i,t} + \alpha \, r^{\text{div}}_{i,t}$$
     只有**真正成功完成任务**（$y_i=1$）的轨迹才会获得多样性加分，失败轨迹（$y_i=0$）拿不到任何多样性奖励，彻底杜绝了“为了刷多样性分而故意不完成任务”的刷分漏洞！
   - **PPO Actor-Critic 更新损失：** 利用广义优势估计（GAE）算出优势 $\hat{A}_t$ 与折扣回报目标 $\hat{R}_t$，令新旧策略概率比为 $\rho_t(\theta) = \frac{\pi_\theta(a_t \mid s_t, z)}{\pi_{\theta_{\text{old}}}(a_t \mid s_t, z)}$：
     $$\mathcal{L}_{\text{PPO}}(\theta, \psi) = -\hat{\mathbb{E}}_{t} \left[ \min\left( \rho_t(\theta)\hat{A}_t, \, \text{clip}(\rho_t(\theta), 1-\epsilon, 1+\epsilon)\hat{A}_t \right) \right] + c_1 \hat{\mathbb{E}}_t \left[ \left( V_\psi(s_t, z) - \hat{R}_t \right)^2 \right] - c_2 \hat{\mathbb{E}}_t \left[ \mathcal{H}(\pi_\theta(\cdot \mid s_t, z)) \right]$$

---

## 三、 参考文献 [105]：ActionX — 先用强化学习给 VLA 练出一颗强健的“运动小脑”

- **论文信息：** Tinghao Yi, Quantao Yang, and Enhong Chen, *"ActionX: pre-training action experts with reinforcement learning for vision-language action models"*, Frontiers in Neurorobotics, Vol. 20, Article 1806605 (April 2026).
- **配套架构图：** [ref105_actionx_architecture.drawio](./ref105_actionx_architecture.drawio)

### 1. 它要解决什么问题？（通俗理解）
主流连续动作 VLA（如 $\pi_0$ 类架构）通常由两部分拼接而成：**预训练好的视觉-语言主干（VLM 大脑）** + **流匹配动作专家（Action Expert 小脑）**。
- **传统做法的软肋：** VLM 大脑虽然读过万卷书（见过海量图文），但后面接的流匹配动作专家却是**随机初始化的“初生婴儿”**。为了教会这颗随机初始化的动作头怎么控制机械臂，传统方法不得不收集成千上万条昂贵的人类遥操作示范做联合监督训练；而且在训练初期，随机动作头回传的剧烈噪声梯度还会破坏 VLM 原本优秀的视觉语义特征。
- **ActionX 的破局思路：** 既然 VLM 已经懂视觉和语言了，为什么要浪费人类示范去教动作头最基础的“怎么平滑伸手、怎么闭合夹爪”？ActionX 提出**倒置两阶段范式**：
  1. **Stage 1（RL 预训练小脑）：** 把预训练 VLM **完全冻住**当特征提取器，把流匹配动作专家放进仿真交互环境（如 Meta-World / LIBERO），用强化学习（动作块级 PPO）在**零人类示范**的情况下自己摸爬滚打，把连续动作空间分布和物理控制先验练熟。
  2. **Stage 2（极少示范对齐大小脑）：** 把练好的动作专家拼回 VLM，只需**不到 100 条**真实人类专家示范做端到端微调，就能迅速把“语言指令-视觉感知-运动控制”打通，成功率比传统大海量数据微调的 VLA 高出 **+16%**！

### 2. 数据是如何进行预处理的？
1. **视觉输入预处理（基于 `InternVL3-1B` 规范）：**
   - 采集固定视角相机或手眼（腕部）相机 RGB 图像（如真机原始画面 `640×360×3`，或仿真环境 `256×256×3`）。
   - 统一双线性插值缩放到 `448×448×3`（`InternViT-300M-448px` 的原生瓦片分辨率），像素归一化至 `[0, 1]` 后使用 ImageNet 均值 `(0.485, 0.456, 0.406)` 和标准差 `(0.229, 0.224, 0.225)` 标准化，输出张量 `[B, 3, 448, 448]`。
   - **空间 Token 压缩（Pixel Unshuffle）：** `448×448` 图像按 `14×14` 切块本会产生 `32×32 = 1024` 个 Patch Token；通过 `0.5×` 比例的 Pixel Unshuffle 将相邻 `2×2` 个空间 Patch 在通道维合并，把视觉 Token 数量压缩为原来的 $1/4$（即 **256 个视觉 Token**），大幅降低推理延迟。
2. **语言指令与本体状态预处理：**
   - 自然语言任务指令（如 `"pick up the red block and place it on the plate"`）通过 `Qwen2.5` 分词器转为 Token ID 序列 `[B, L_txt]`。
   - 机器人本体状态 $s_{\text{robot}}$（关节角/角速度或末端 6D 位姿 + 夹爪开合度，维度 $d_s$ 如 `8` 或 `9`）按物理限位最小-最大归一化（或 Z-score 归一化）至 `[-1, 1]`，形状为 `[B, d_s]`。
3. **连续动作块（Action Chunk）预处理：**
   - 每次模型推理不是只预测单步动作，而是预测未来连续 $H$ 步的动作序列 $\mathcal{A}_t = (a_{t,0}, a_{t,1}, \dots, a_{t,H-1})$（典型块长 $H=8$ 或 $16$，单步动作维度 $d_a=7$ 或 $4$）。在 Stage 2 微调时，人类专家轨迹按滑动窗口切分为 `[B, H, d_a]` 的动作块并归一化到 `[-1, 1]`。

### 3. 模型设计、各模块输入输出与张量形状变化
ActionX 由三大核心组件构成：**VLM 主干（`InternVL3-1B`）**、**机器人状态编码器（State Encoder）** 和 **8 层自注意力流匹配动作专家（及对称的 Critic 网络）**。

```mermaid
flowchart LR
    IMG["相机图像<br/>[B, 3, 448, 448]"] --> VIT["InternViT-300M + PixelUnshuffle<br/>[B, 1024, 1024] -> [B, 256, 896]"]
    TXT["语言指令 Token<br/>[B, L_txt]"] --> EMB["词嵌入层<br/>[B, L_txt, 896]"]
    VIT --> LLM["Qwen2.5-0.5B 主干 (Stage 1 冻结)<br/>输出隐藏特征 h_VLM [B, L_vlm, 896]"]
    EMB --> LLM
    ROBOT["本体状态 s_robot<br/>[B, d_s]"] --> SENC["State Encoder MLP<br/>[B, 1, D]"]
    LLM --> ZCAT["联合潜条件表征 z_t<br/>Concat(Proj(h_VLM), e_s) -> [B, L_c, D]"]
    SENC --> ZCAT
    NOISE["插值带噪动作块 A_t^tau<br/>[B, H, d_a] -> [B, H, D]"] --> EXPERT["8层自注意力 Transformer 动作专家<br/>(+ 正弦时间步编码 e_tau [B, 1, D])"]
    ZCAT --> EXPERT
    EXPERT --> VEL["预测速度向量场 v_theta<br/>[B, H, d_a] -> ODE 积分生成 A_t [B, H, d_a]"]
```

各模块张量形状逐步变换表（设 `InternVL3-1B` 语言隐藏维为 `896`，动作专家隐藏维为 `D`（如 `512` 或对齐主干 `896`），动作块步长为 `H`，动作自由度为 `d_a`）：

| 模块名称 | 输入张量及形状 | 内部结构与处理逻辑 | 输出张量及形状 |
| :--- | :--- | :--- | :--- |
| **1. 视觉编码器 (`InternViT-300M` + Projector)** | 标准化 RGB 图像: `[B, 3, 448, 448]` | `14×14` Patch Embedding + 24 层 ViT（`hidden=1024`）输出 `[B, 1024, 1024]` $\to$ `0.5×` Pixel Unshuffle 变为 `[B, 256, 4096]` $\to$ 2 层 MLP 投影器映射到 LLM 维度 | 视觉 Token 嵌入 $E_{\text{img}}$: `[B, 256, 896]` |
| **2. 语言主干 (`Qwen2.5-0.5B`)** | 视觉+文本拼接序列: `[B, 256 + L_txt, 896]` | 24 层因果/多模态自注意力 Transformer 提取跨模态语义特征（Stage 1 全程 `requires_grad=False`） | VLM 隐藏状态 $h_{\text{VLM}}$: `[B, L_vlm, 896]`（取关键上下文/池化 token） |
| **3. 本体状态编码与条件拼接 ($z_t$)** | VLM 隐藏状态 $h_{\text{VLM}}$<br>本体状态 $s_{\text{robot}}$: `[B, d_s]` | 本体状态经 MLP 编码为 $e_s$ `[B, 1, D]`；$h_{\text{VLM}}$ 经线性对齐到维度 `D` 后与 $e_s$ 拼接构造联合条件 $z_t$ | 联合潜条件表征 $z_t$: `[B, L_c, D]` |
| **4. 正弦时间步编码器与带噪动作投影** | 流时间步 $\tau \in [0, 1]$: `[B, 1]`<br>带噪动作块 $\mathcal{A}_t^\tau$: `[B, H, d_a]` | $\tau$ 经 Sinusoidal 位置编码 + MLP 映射为时间 Token $e_\tau$ `[B, 1, D]`；带噪动作块经线性层 `Linear(d_a, D)` 映射为动作序列 Token | 时间嵌入 $e_\tau$: `[B, 1, D]`<br>动作输入嵌入: `[B, H, D]` |
| **5. 8 层自注意力动作专家 (Actor)** | 条件 $z_t$ `[B, L_c, D]`<br>时间 $e_\tau$ `[B, 1, D]`<br>动作嵌入 `[B, H, D]` | 沿序列维拼成 `[B, L_c + 1 + H, D]`，送入 **8 层 Self-Attention Transformer** 深度融合；取末尾 `H` 个动作 Token `[B, H, D]` 过输出线性层 `Linear(D, d_a)` | 预测速度场 $v_\theta(\mathcal{A}_t^\tau, \tau, z_t)$: `[B, H, d_a]` |
| **6. 欧拉 ODE 积分采样器 (推理/环境交互)** | 初始高斯白噪声 $\mathcal{A}_t^0 = \epsilon \sim \mathcal{N}(0, I)$: `[B, H, d_a]` | 从 $\tau=0$ 到 $\tau=1$ 分 $K$ 步（步长 $d\tau = 1/K$）迭代执行：<br>$\mathcal{A}_t^{\tau + d\tau} = \mathcal{A}_t^\tau + d\tau \cdot v_\theta(\mathcal{A}_t^\tau, \tau, z_t)$ | 最终执行动作块 $\mathcal{A}_t^1$: `[B, H, d_a]` |
| **7. 动作块级价值网络 (Critic, 仅 Stage 1)** | 联合潜条件表征 $z_t$: `[B, L_c, D]` | 与 Actor 对称的特征融合编码层 + 池化回归头，评估当前状态下执行一个动作块的期望累积回报 | 标量状态价值 $V_\phi(z_t)$: `[B, 1]` |

### 4. 损失函数是如何计算的？
ActionX 的损失函数随两个训练阶段切换：

1. **Stage 1：动作块级 PPO 强化学习预训练损失（Chunk-Level PPO）**
   - **为什么要用“块级”更新？** 因为动作专家一次推理吐出包含 $H$ 步的动作块 $\mathcal{A}_t$，机器人在环境中连续执行这 $H$ 个微观控制步才进行下一次大模型推理。因此，ActionX 将整段动作块视为强化学习 MDP 中的一个“宏动作（Macro-Action）”：
   - **块级累积奖励与 GAE 优势计算：** 收集该动作块执行期间 $H$ 个环境步的奖励之和（很多稀疏奖励任务仅在块末尾或成功时非零）：
     $$R_t = \sum_{j=0}^{H-1} r_{t, j}$$
     随后在块时间步尺度（$t \to t+1$ 对应物理环境推进了 $H$ 步）上计算 TD 残差与广义优势估计 $\hat{A}_t$：
     $$\delta_t = R_t + \gamma V_\phi(z_{t+1}) - V_\phi(z_t), \qquad \hat{A}_t = \sum_{k=0}^{T_{\text{chunk}}-t} (\gamma \lambda)^k \delta_{t+k}$$
   - **Actor 裁剪策略梯度损失 $\mathcal{L}_\rho$：** 通过引入可控探索噪声/SDE 离散化路径似然（或动作块条件高斯分布似然）计算新旧流策略生成该动作块 $\mathcal{A}_t$ 的概率比 $\rho_t(\theta) = \frac{\pi_\theta(\mathcal{A}_t \mid z_t)}{\pi_{\theta_{\text{old}}}(\mathcal{A}_t \mid z_t)}$：
     $$\mathcal{L}_\rho(\theta) = -\mathbb{E}_t \left[ \min\left( \rho_t(\theta) \hat{A}_t, \, \text{clip}\big(\rho_t(\theta), 1-\epsilon, 1+\epsilon\big) \hat{A}_t \right) \right]$$
   - **Critic 价值均方误差损失 $\mathcal{L}_V$：** 拟合经验回报目标 $\hat{R}_t = \hat{A}_t + V_{\phi_{\text{old}}}(z_t)$：
     $$\mathcal{L}_V(\phi) = \mathbb{E}_t \left[ \left( V_\phi(z_t) - \hat{R}_t \right)^2 \right]$$

2. **Stage 2：端到端条件流匹配微调损失（Conditional Flow Matching SFT）**
   在少量专家示范数据集 $\mathcal{D}_{\text{exp}}$ 上，丢弃 Critic 网络，将预训练好的动作专家与 VLM 主干联合解冻。采样专家真实动作块 $\mathcal{A}_t \sim \mathcal{D}_{\text{exp}}$、标准高斯噪声 $\epsilon \sim \mathcal{N}(0, I)$ 以及均匀流时间步 $\tau \sim \mathcal{U}(0, 1)$，构造最优传输直线插值轨迹：
   $$\mathcal{A}_t^\tau = \tau \mathcal{A}_t + (1 - \tau)\epsilon$$
   这条直线轨迹关于 $\tau$ 的真实导数（目标速度向量场）就是 $\mathcal{A}_t - \epsilon$。端到端最小化速度场均方回归误差：
   $$\mathcal{L}_{\text{FM}}(\theta, \omega_{\text{VLM}}) = \mathbb{E}_{\tau \sim \mathcal{U}(0,1), \, \mathcal{A}_t \sim \mathcal{D}_{\text{exp}}, \, \epsilon \sim \mathcal{N}(0, I)} \left[ \left\| v_\theta\big(\mathcal{A}_t^\tau, \tau, z_t(\omega_{\text{VLM}})\big) - (\mathcal{A}_t - \epsilon) \right\|_2^2 \right]$$

---

## 四、 参考文献 [106]：LWD — 16 台双臂真机“边上班边进化”的机群强化学习框架

- **论文信息：** Yi Wang, ..., Jianlan Luo, *"Learning While Deploying: Fleet-Scale Reinforcement Learning for Generalist Robot Policies"*, arXiv:2605.00416 (2026).
- **配套架构图：** [ref106_lwd_architecture.drawio](./ref106_lwd_architecture.drawio)

### 1. 它要解决什么问题？（通俗理解）
哪怕一个通用 VLA 模型在离线阶段吃下了几千小时的数据，一旦真正部署到超市补货、长达 3~5 分钟的复杂流水线等真实物理场景中，依然会遭遇**分布偏移（光照变化、新物品摆放、微小误差累积）和长尾卡壳故障**。
理想方案是**“边部署边学习（Learning While Deploying, LWD）”**：让一整个机群（16 台 AgiBot G1 双臂机器人）同时在现场干活，机器人能自己干就自己干（自主 Rollout），卡住了人类安全员就远程接管扶一把（Human-in-the-Loop Intervention），把这些成功、失败、人工纠错的数据全部汇总到云端，用离线到在线强化学习（Offline-to-Online RL）持续升级同一个通用 VLA 大模型。

但要把这件事在真实机群和流匹配 VLA 上跑通，横亘着**两座数学大山**：
1. **数据太杂 + 奖励太稀疏，普通价值函数会“算崩”：** 真实机群回传的数据里混杂着不同版本策略的自主尝试、半途失败轨迹、人类随时切入的高手操作；而且为了不给每个任务手工写复杂的奖励函数，环境只给**极简二值稀疏奖励**（整个 5 分钟任务全做对最后一步才给 `r=1`，其余几千步全是 `r=0`）。传统的标量隐式 Q 学习（如 IQL 的期望分位数回归）面对这种多峰、重尾分布的数据会把好坏平均化，或者产生灾难性的价值高估（OOD Overestimation）。
   $\implies$ **LWD 的解法一：分布隐式价值学习（DIVL）**，不再预测单一分数，而是预测整个回报的**离散概率分布直方图**，并根据当前状态的数据确定性动态提取 $\tau$-分位数！
2. **流匹配动作专家没法直接拿 $Q$ 函数的梯度来更新：** 流匹配 VLA 生成一段动作块需要从噪声出发连续跑多步 ODE 积分（$s: 0 \to 1$）。如果直接对终端动作 $a^1$ 算评论家梯度 $\nabla_a Q(s, a^1)$，然后沿着几十步去噪网络反向传播（BPTT），就像穿过几十层深度循环网络求导一样，会瞬间**梯度爆炸或数值病态**！
   $\implies$ **LWD 的解法二：基于伴随匹配的 Q 学习（QAM）**，借用随机最优控制理论中的**精简伴随状态（Lean Adjoint State）**，不用跨步反向传播，直接把终端的 $\nabla_a Q$ 翻译成每一个中间流时刻 $s \in [0, 1]$ 干净稳定的**单步局部速度场回归目标**！

### 2. 数据是如何进行预处理的？
LWD 在 **16 台双臂 AgiBot G1 机器人**上以 **30 Hz 关节位置控制**频率运行：
1. **多视角图像与文本预处理：**
   - 每台机器人配备 **3 路同步 RGB 相机**（1 个头部主视角 + 左、右腕部各 1 个近景相机）。
   - 三路画面同步采集后缩放对齐至 `SigLIP-So400M` 标准输入尺寸（如 `224×224×3`），像素归一化至 `[-1, 1]`，堆叠为多视角张量 `[B, 3, 3, 224, 224]`。
   - 多任务自然语言指令 $g$（涵盖语义杂货补货等 8 项长程任务）经 Gemma 分词器转为 `[B, L_txt]`。
2. **双臂本体与动作块（Action Chunk）预处理：**
   - 机器人本体关节位置状态 $q_t \in \mathbb{R}^{d_a}$（双 7 自由度机械臂 + 2 个夹爪，典型控制维数 $d_a = 16$ 或 $14$）按关节限位归一化至 `[-1, 1]`。
   - 策略每次输出时间跨度为 **$H = 30$ 步**的连续动作块 $\mathbf{a}_t \equiv a_{t:t+30} \in \mathbb{R}^{30 \times d_a}$（在 30Hz 控制频率下恰好对应未来 **1 秒钟**的平滑关节位置轨迹）。
3. **机群遥测流、人工接管（HIL）与离线/在线差异化打包预处理：**
   - **人工接管替换与标记：** 部署现场安全员看到机器人即将犯错时切入遥操作。预处理管线将接管时间段内的执行动作替换为**人类真实纠错动作 $a_{\text{human}}$**，并打上接管掩码标记 $I_{\text{int}} = 1$（该帧既作为 RL 状态转移存入在线回放池 $\mathcal{B}_{\text{on}}$，又直接作为高质量行为克隆监督样本）。
   - **奖励标注：** 无需人工设计稠密奖励，回合成功结束标记终止奖励 $r = 1$，其余所有中间步及失败终止步均标记 $r = 0$。
   - **离线 vs 在线 TD 步长切换预处理（极关键的工程细节）：**
     - **离线预训练阶段（$\mathcal{D}_{\text{off}}$）：** 针对长程稀疏奖励（3~5 分钟才有一个 `1`），预处理构造 **$n$-step 动作块转移元组** $(s_t, \mathbf{a}_t, R_{t:t+nH}, s_{t+nH})$，让远处的成功信号以 $n \times 30$ 步的大跨度快速往前传。
     - **在线机群部署阶段（$\mathcal{B}_{\text{on}}$）：** 切换为 **1-step 动作块转移元组** $(s_t, \mathbf{a}_t, R_{t:t+H}, s_{t+H})$，防止一段轨迹里前半截是机器人笨拙动作、后半截是人类高手接管时，$n$-step 把人类的功劳错误归因给机器人的坏动作！

### 3. 模型设计、各模块输入输出与张量形状变化
LWD 采用**云-边解耦的共享骨干模块化架构**：
- **机器人端（Edge Actor）：** 仅部署轻量高效的 **VLM 骨干 + 流匹配动作专家 $\pi_\theta$**，保证 30Hz 实时闭环控制。
- **云端训练集群（Cloud Learner）：** 驻留完整模型，在共享 VLM 骨干上通过**可学习读出词元（Readout Token）**提取全局状态表征 $z_t$，额外挂载 **DIVL 分布状态价值头 $V_\psi$** 和 **双标量动作块评论家 $Q_{\phi_1, \phi_2}$**，两者与动作生成头完全隔离，互不干扰。

```mermaid
flowchart TB
    subgraph EDGE["真机端与共享多模态主干 (Edge & Shared Backbone)"]
        CAM["3路相机 RGB<br/>[B, 3, 3, 224, 224]"] --> SIG["SigLIP-So400M + 视觉投影<br/>[B, 3*N_p, D]"]
        TXT["语言指令 g + 本体状态 q_t<br/>+ Readout Token [B, 1, D]"] --> GEM["Gemma 3-270M-IT 语言主干"]
        SIG --> GEM
        GEM --> KV["多模态 KV 缓存"]
        GEM --> ZT["状态读出向量 z_t<br/>[B, D]"]
        KV --> FLOW["流匹配动作专家 f_theta (~300M)<br/>输入带噪动作块 a^s [B, 30, d_a]"]
        FLOW --> ACT["ODE 积分输出动作块 a^1<br/>[B, 30, d_a] (30Hz 下发双臂)"]
    end

    subgraph CLOUD["云端强化学习器 (Cloud Learner: DIVL + QAM)"]
        ZT --> VHEAD["DIVL 分布价值头 V_psi<br/>输出 C=201 原子概率 [B, 201]"]
        VHEAD --> QUANT["不确定性自适应 tau-分位数提取<br/>输出 V_target [B, 1]"]
        ACT2["回放池动作块 a_t<br/>[B, 30, d_a]"] --> APOOL["时序注意力池化层<br/>输出动作嵌入 e_a [B, D_a]"]
        ZT --> QHEAD["Clipped Double-Q 评论家 Q_{phi1,phi2}<br/>输入 Concat(z_t, e_a) -> 输出 Q1, Q2 [B, 1]"]
        APOOL --> QHEAD
        QUANT -.->|"构造 TD 目标 y_t"| QHEAD
        QHEAD ==>|"终端动作梯度 grad_a Q_phi<br/>初始化伴随状态 g_tilde_1 [B, 30, d_a]"| QAM["QAM 反向精简伴随方程求解 g_tilde(s)<br/>指导 f_theta 单步速度场回归"]
        QAM -.->|"异步推送新权重"| FLOW
    end
```

各模块张量形状变化明细表（设批大小为 `B`，每块步长 `H=30`，双臂控制维数 `d_a=16`，主干隐藏维为 `D`，离散分布支撑原子数 `C=201`）：

| 模块名称 | 输入张量及形状 | 内部结构与运算 | 输出张量及形状 |
| :--- | :--- | :--- | :--- |
| **1. 视觉编码器 (`SigLIP-So400M` + Proj)** | 3 视角 RGB 图像: `[B, 3, 3, 224, 224]` | 逐视角 Patch 切分（`14×14` 得 `256` patch）过 SigLIP ViT 输出 `[B, 3, 256, 1152]`，展平视角并经线性投影器对齐到语言主干维度 `D` | 多视角视觉特征: `[B, 768, D]` |
| **2. 共享语言主干 (`Gemma 3-270M-IT`)** | 视觉 `[B, 768, D]` + 文本 `[B, L_txt, D]` + 本体 `[B, 1, D]` + Readout Token `[B, 1, D]` | 多层 Transformer 融合多模态上下文；提取各层 KV 缓存供动作专家交叉注意，并取出末尾 Readout Token 的隐藏向量作为紧凑状态摘要 | 多模态 KV 缓存<br>全局状态表征 $z_t$: `[B, D]` |
| **3. 流匹配动作专家 ($f_\theta$ 及冻结参考场 $f_\beta$)** | 带噪动作块 $\mathbf{a}^s$: `[B, 30, 16]`<br>流时间 $s \in [0, 1]$: `[B, 1]`<br>+ 主干 KV 缓存 | 动作块线性投影为 `[B, 30, D_act]`，注入流时间步特征，经 Gemma 风格动作 Transformer 层（关注主干 KV 缓存）预测瞬时速度向量场 | 速度向量场 $f_\theta(s_t, \mathbf{a}^s, s)$: `[B, 30, 16]`<br>积分终端动作块 $\mathbf{a}^1$: `[B, 30, 16]` |
| **4. 分布状态价值头 $V_\psi(s_t)$ (DIVL)** | 全局状态表征 $z_t$: `[B, D]` | 残差 MLP 价值头，将 `[v_min, v_max]`（如 `[0, 1]` 折扣回报区间）均匀离散化为 $C=201$ 个支撑原子（Atoms），输出 Logits 并过 Softmax | 离散价值分布概率 $p_\psi(c \mid s_t)$: `[B, 201]` |
| **5. 自适应 $\tau$-分位数提取器** | 价值分布 $p_\psi(\cdot \mid s_{t+nH})$: `[B, 201]` | 计算分布的归一化香农熵衡量不确定性，动态算出每个样本的乐观分位数水平 $\tau(s) \in [0.5, \tau_{\max}]$，在累积分布函数（CDF）上插值查出对应分位值 | 乐观自举价值目标 $V_{\text{target}}$: `[B, 1]` |
| **6. 动作块时序池化与 Double-Q 评论家 $Q_{\phi_1, \phi_2}$** | 状态表征 $z_t$: `[B, D]`<br>动作块 $\mathbf{a}_t$: `[B, 30, 16]` | 动作块 `[B, 30, 16]` 先经**可学习时序注意力池化层（Temporal Attention Pooling）**聚合为定长向量 $e_a$ `[B, D_a]`；与 $z_t$ 拼接为 `[B, D + D_a]` 后送入两个独立的残差 MLP 头 | 两个标量动作价值估计 $Q_{\phi_1}, Q_{\phi_2}$: 各 `[B, 1]` |
| **7. QAM 精简伴随求解器** | 终端参考动作 $\mathbf{a}^1$: `[B, 30, 16]`<br>参考轨迹点 $\{\mathbf{a}^s\}_{s \in [0,1]}$ | 对 Critic 求关于 $\mathbf{a}^1$ 的梯度得终端伴随状态 $\tilde{g}_1$ `[B, 30, 16]`，沿 $s: 1 \to 0$ 反向数值积分精简伴随常微分方程 | 任意中间流时刻 $s$ 的伴随引导张量 $\tilde{g}(s)$: `[B, 30, 16]` |

### 4. 损失函数是如何计算的？
LWD 的损失体系由 **DIVL 评论家学习** 与 **QAM 策略提取** 两大精密齿轮咬合而成：

#### （1）DIVL（分布隐式价值学习）损失函数
1. **分布状态价值交叉熵损失 $\mathcal{L}_V(\psi)$：**
   取 EMA 目标双评论家的较小值 $\bar{Q}(s_t, \mathbf{a}_t) = \min\big(Q_{\bar{\phi}_1}(s_t, \mathbf{a}_t), Q_{\bar{\phi}_2}(s_t, \mathbf{a}_t)\big)$，按照 C51 算法将其线性投影到相邻的两个离散支撑原子上，得到目标概率向量 $m(s_t, \mathbf{a}_t) \in \mathbb{R}^{201}$，用交叉熵（负对数似然）训练分布价值网络 $V_\psi$：
   $$\mathcal{L}_V(\psi) = -\mathbb{E}_{(s_t, \mathbf{a}_t) \sim \mathcal{D}} \left[ \sum_{c=1}^{C} m_c\big(\bar{Q}(s_t, \mathbf{a}_t)\big) \log p_\psi(c \mid s_t) \right]$$
   > **通俗理解：** 如果在某个状态下，数据池里既有机器人失败得 `0` 分的轨迹，也有人类接管成功得 `0.9` 分的轨迹，普通回归会算出一个四不像的 `0.45` 分；而 $V_\psi$ 会如实画出一个**双峰直方图**（`0` 分处一个峰，`0.9` 分处一个峰）！

2. **动作块评论家时序差分损失 $\mathcal{L}_Q(\phi)$：**
   从下一状态 $s_{t+nH}$ 的价值直方图 $p_\psi(\cdot \mid s_{t+nH})$ 中提取不确定性自适应的 **$\tau$-分位数** $V_\psi^\tau(s_{t+nH}) = F_{p_\psi}^{-1}(\tau)$（直方图越集中、证据越确凿，$\tau$ 越偏向高分峰如 `0.8` 以提取高手动作；直方图越平坦混乱，$\tau$ 越退回中位数以防盲目乐观）：
   $$y_t = \sum_{k=0}^{n-1} \gamma^{kH} R_{t+kH} + \gamma^{nH} V_\psi^\tau(s_{t+nH}) \quad (\text{离线预训练 } n>1, \text{ 在线部署 } n=1)$$
   双 Q 头通过均方误差拟合该自举目标：
   $$\mathcal{L}_Q(\phi_1, \phi_2) = \mathbb{E}_{\mathcal{D}} \left[ \big(Q_{\phi_1}(s_t, \mathbf{a}_t) - y_t\big)^2 + \big(Q_{\phi_2}(s_t, \mathbf{a}_t) - y_t\big)^2 \right]$$

#### （2）QAM（基于伴随匹配的 Q 学习）策略提取损失函数
我们的理想目标是让新流策略 $\pi_\theta$ 逼近经过 $Q$ 值指数加权的最优行为约束分布：$\pi^*(\mathbf{a} \mid s_t) \propto \pi_\beta(\mathbf{a} \mid s_t) \exp\big(Q_\phi(s_t, \mathbf{a}) / \lambda\big)$，其中 $\pi_\beta$ 是冻结的参考行为克隆流策略（速度场为 $f_\beta$），$\lambda$ 是温度系数。
1. **前向跑一次冻结参考流：** 采样噪声 $\mathbf{a}^0 \sim \mathcal{N}(0, I)$，用**冻结**的参考速度场 $f_\beta$ 积分到 $s=1$ 得到参考轨迹 $\{\mathbf{a}^s\}_{s \in [0,1]}$ 和终端动作块 $\mathbf{a}^1$。
2. **在终端 $s=1$ 计算 Critic 动作梯度（初始化伴随状态 $\tilde{g}_1$）：**
   $$\tilde{g}_1 = -\nabla_{\mathbf{a}^1} \left( \frac{Q_\phi(s_t, \mathbf{a}^1)}{\lambda} \right) \in \mathbb{R}^{30 \times 16}$$
3. **反向积分“精简伴随方程（Lean Adjoint ODE）”到 $s \in (0, 1)$：**
   沿着刚才保存的参考轨迹从 $s=1$ 往 $s=0$ 倒推伴随向量 $\tilde{g}(s)$：
   $$\mathrm{d}\tilde{g}(s) = -\nabla_{\mathbf{a}^s} \left[ 2 f_\beta(s_t, \mathbf{a}^s, s) - \frac{\mathbf{a}^s}{s} \right]^\top \tilde{g}(s) \, \mathrm{d}s$$
   > **神来之笔：** 注意上面这个反向方程里**只有冻结不变的参考网络 $f_\beta$，完全没有正在训练的 $f_\theta$**！这意味着 $\tilde{g}(s)$ 可以当作常数监督信号提前算好，彻底斩断了引发梯度爆炸的跨时间步参数依赖链！
4. **单步局部伴随匹配回归损失 + 人工接管帧 BC 损失：**
   当前策略速度场 $f_\theta$ 只需要在每个流时间步 $s$ 上做最简单的单步 L2 向量回归（对于人工接管帧 $\mathcal{D}_{\text{int}}$ 则直接叠加标准条件流匹配行为克隆损失 $\mathcal{L}_{\text{FM-BC}}$）：
   $$\mathcal{L}_{\text{QAM}}(\theta) = \mathbb{E}_{s_t, \, s \sim \mathcal{U}(0,1)} \left[ \left\| \big(f_\theta(s_t, \mathbf{a}^s, s) - f_\beta(s_t, \mathbf{a}^s, s)\big) + \sigma(s)\tilde{g}(s) \right\|_2^2 \right]$$
   $$\mathcal{L}_{\text{Policy}}(\theta) = \mathcal{L}_{\text{QAM}}(\theta) + w_{\text{BC}} \, \mathbb{E}_{(s_t, \mathbf{a}_{\text{human}}) \sim \mathcal{D}_{\text{int}}, \, \epsilon, \, s} \left[ \left\| f_\theta(s_t, \mathbf{a}^s, s) - (\mathbf{a}_{\text{human}} - \epsilon) \right\|_2^2 \right]$$
   > **直觉解释：** $f_\beta$ 告诉机器人“原本人类大概怎么动”，$-\sigma(s)\tilde{g}(s)$ 告诉机器人“往哪个方向微调速度场能让最终的 $Q$ 分数更高”。两者一加，就变成了一道和普通流匹配一模一样的**单步均方误差填空题**，既保留了流模型表达多峰复杂轨迹的能力，又稳如磐石！在 16 台真机实测中，8 项高难任务平均成功率一路攀升至 **~95%**。

---

## 五、 融会贯通：这三篇论文如何启发并指向了 $\pi_1$？

把 [104]、[105]、[106] 放在一起看，就能清晰读懂 $\pi_1$ 论文第 2.4 节与第 3.4 节的设计脉络：

1. **它们共同证明了一件事：** 纯靠模仿人类遥操作（Behavior Cloning）已经摸到了通用机器人的天花板——人类数据贵、且混杂大量犹豫和次优动作。**强化学习绝不能只留到最后微调才用，必须前置到预训练与主干表征形成的过程中。**
2. **三篇参考文献各自攻克了一块拼图，但也各有局限：**
   - **[104] DLR** 在**数据侧**发力，用多模式 RL 造出覆盖更广状态空间的预训练轨迹，但仍高度依赖高保真仿真器，且数据生成与 VLA 训练是割裂的两步。
   - **[105] ActionX** 在**模块初始化侧**发力，先冻住 VLM 用块级 PPO 把流匹配动作头练熟，大幅节省真机示范，但预训练阶段依然局限于仿真在线 PPO 交互。
   - **[106] LWD** 直接杀入**真实物理机群闭环**，用 **DIVL（分布价值函数）+ QAM（伴随匹配）** 漂亮地解决了真实混杂稀疏奖励数据下的流策略强化学习难题，但仍需维护冻结参考网络 $f_\beta$ 与伴随反向积分的复杂度。
3. **$\pi_1$ 的极简大一统吸收（见 [paper_zh.md](./paper_zh.md#L85-L88) 第 3.4 节）：**
   - $\pi_1$ 吸收了 **[106] 的分布时序差分价值学习思想**：在同一个动作原生 VLM 骨干上挂载独立权重的 **Value Expert（价值专家，带知识隔离）**，直接用分布 TD 同步学习 $V^{\pi_{\text{ref}}}$ 和 $Q^{\pi_{\text{ref}}}$。
   - 同时，$\pi_1$ 巧妙绕开了 [105] 的 PPO 轨迹似然估计和 [106] 的伴随微分方程求解：它利用学到的 $Q$ 和 $V$ 算出当前动作在所有可能动作中的**连续优势分位数 $q \in [0, 1]$**，直接把 $q$ 作为一个输入条件词元喂给模型做预训练！
   - 这样一来，在预训练时无论是次优示范还是自主探索的失败轨迹都能统统吃进去（烂动作标低 $q$，好动作标高 $q$）；到了真机推理时，**只需要把输入条件设为 $q \to 1$**，流匹配生成专家就会自动提取出超越平均示范水平的近似最优动作！
