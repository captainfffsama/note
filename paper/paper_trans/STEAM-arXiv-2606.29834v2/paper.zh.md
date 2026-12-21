# STEAM：面向真实世界机器人学习的自监督时序集成优势建模

[arXiv:2606.29834v2](https://arxiv.org/abs/2606.29834v2)

**Zhihao Liu<sup>1,4,5,*</sup>**, **Qiuyi Gu<sup>2,3,6,*</sup>**, **Yitao Wang<sup>2</sup>**, **Dongming Qiao<sup>2</sup>**, **Yixian Zhang<sup>2</sup>**, **Shuaihang Chen<sup>7,5</sup>**, **Liangzhi Shi<sup>2</sup>**, **Tianxing Zhou<sup>8,5</sup>**, **Zefang Huang<sup>9,5</sup>**, **Kang Chen<sup>10,5</sup>**, **Zhen Guo<sup>11</sup>**, **Quanlu Zhang<sup>11</sup>**, **Jincheng Yu<sup>2</sup>**, **Xiaodan Liang<sup>6</sup>**, **Guoliang Fan<sup>1</sup>**, **Yu Wang<sup>2</sup>**, **Feng Gao<sup>2,3</sup>**, **Xinlei Chen<sup>2,†</sup>**, **Chao Yu<sup>2,†</sup>**

<sup>1</sup>中国科学院自动化研究所, <sup>2</sup>清华大学, <sup>3</sup>Striding AI,

<sup>4</sup>中国科学院大学人工智能学院,

<sup>5</sup>中关村学院, <sup>6</sup>鹏城实验室, <sup>7</sup>哈尔滨工业大学, <sup>8</sup>北京理工大学, <sup>9</sup>浙江大学, <sup>10</sup>北京大学, <sup>11</sup>Infinigence AI

<sup>*</sup>共同第一作者, <sup>†</sup>通讯作者

<a id="abstract1"></a>

## 摘要

真实世界机器人学习越来越依赖异构数据，但示范和策略试运行中，确实推进任务的动作往往与停滞、纠正和次优行为混在一起。因此，有效的策略学习需要估计帧级优势，以区分可靠的局部进展、失败和倒退。我们提出自监督时序集成优势建模（Self-supervised Temporal Ensemble Advantage Modeling，STEAM），这是一种从专家示范中学习此类优势的免标注方法。STEAM 使用专家轨迹中的帧对训练一组时间偏移预测器，以两帧间的归一化时间偏移作为自监督信号。每个预测器都将帧对映射为时间偏移分布，再将其转换为标量优势。STEAM 随后取集成中预测优势的最小值，对质量参差的试运行数据进行保守评分。在真实世界的双臂毛巾折叠、薯片结账、餐桌清理和可乐补货任务中，STEAM 能够识别停滞、失败和恢复。结合 CFGRL 时，STEAM 在四项任务上均取得最高的策略成功率，平均达到 $83.5\%$，最佳基线则为 $58.8\%$。项目主页为 [https://rlinf.github.io/steam/](https://rlinf.github.io/steam/)。

<a id="S0.F1"></a>

**图 1：** **总览。** STEAM 是面向真实世界机器人学习的自监督优势建模框架。它根据专家示范离线学习优势预测，无需人工标注或手工设计奖励。它可应用于专家数据、人工纠正和策略试运行，以获得稳健的优势估计。与 CFGRL ([Frans et al., 2025](#bib.bib12)) 结合时，STEAM 显著提高了多个真实世界任务上的策略表现。

![图 1](images/figure-01.png)

<a id="S1"></a>

## 1 引言

机器人基础模型的快速发展高度依赖大规模专家示范。然而，采集专家轨迹的成本很高，真实机器人数据集中常常混有不同质量的行为，在复杂的长时程任务中尤其如此 ([Belkhale et al., 2023](#bib.bib22); [Chen et al., 2026](#bib.bib3); [Mao et al., 2026](#bib.bib2))。为扩大状态—动作覆盖范围并增强稳健性，近期方法 ([Amin et al., 2025](#bib.bib1); [Yang et al., 2026](#bib.bib21)) 纳入了非专家轨迹，包括策略试运行、人工干预和失败试验。这些轨迹可以提供有用信息，但同一回合内的行为质量往往会变化。策略试运行可能先取得进展，随后失败。包含人工干预的轨迹也可能在恢复前积累质量较差的自主行为。因此，按整条轨迹筛选可能丢弃有用的状态转移，也可能保留有害的状态转移。这引出了策略改进中的核心问题：*如何进行细粒度的信用分配，以区分推动任务进展的动作与导致停滞或倒退的动作？*

我们将这个问题表述为帧级优势估计。缺乏稠密奖励时，此类优势仍然难以估计。近期机器人学习方法通常分两个阶段，首先学习中间奖励或价值信号 ([Chen et al., 2026](#bib.bib3); [Amin et al., 2025](#bib.bib1); [Yang et al., 2026](#bib.bib21); [Lee et al., 2026](#bib.bib18); [Liu et al., 2026](#bib.bib25); [Zhai et al., 2025](#bib.bib16))，然后将其转换为优势或样本权重，用于加权行为克隆 ([Chen et al., 2026](#bib.bib3); [Mao et al., 2026](#bib.bib2); [Xu et al., 2022](#bib.bib24)) 或离线强化学习 ([Frans et al., 2025](#bib.bib12); [Kostrikov et al., 2022](#bib.bib8))。可靠信号之所以仍难获得，有三个原因。第一，手工设计奖励、人工标注和跨轨迹校准需要大量外部监督，限制了可扩展性。第二，基于视觉语言模型（VLM）的奖励或价值模型需要大规模预训练。当视觉语言先验缺乏物理依据时，它们仍可能生成噪声较大的帧级信号。第三，许多进展估计器假定进展可以用绝对尺度衡量或具有单调性，难以适应实际试运行中暂时倒退、犯错后恢复或偏离专家分布的情况。当学习到的奖励或价值模型应用于这些分布外状态时，可能给不可靠的状态转移赋予较高优势，产生假阳性训练信号，使策略优化偏向误导性的行为。

我们利用同一条专家轨迹中各帧的相对顺序，无需为每帧指定绝对进展值。这个相对信号取自单次示范，因此无需跨轨迹校准或手工指定全局进展曲线。任意两帧之间的归一化时间偏移都可直接根据轨迹算出。这样便能在无需手工奖励、人工标签或外部价值估计的情况下，获得稠密的成对进展监督信号。

基于这些考虑，我们提出 **STEAM**（自监督时序集成优势建模），一个用于帧级优势估计的免标注框架。STEAM 在专家帧对上训练一组时间偏移预测器。每个预测器输出时间偏移分箱上的概率分布，并将其转换为反映局部时间效率的标量优势。STEAM 将成功轨迹中的帧对逆序排列，让模型在无需失败示范的情况下接触倒退动作。为对质量参差的轨迹进行稳健评分，STEAM 取集成中预测优势的最小值，抑制对分布外样本的优势高估。随后，可以用得到的 STEAM 优势筛选高优势帧，并通过无分类器引导强化学习（CFGRL）等离线强化学习方法改进策略 ([Frans et al., 2025](#bib.bib12))。本文的贡献有三项。

- 我们提出根据专家示范的时序结构进行免标注的帧级优势估计，以帧对之间的归一化时间偏移作为稠密的自监督目标。
- 我们提出 STEAM，将时间偏移的分布预测转换为标量优势，并通过保守的集成聚合抑制对混合质量数据的优势高估。
- 我们在真实世界的双臂毛巾折叠、薯片结账、餐桌清理和可乐补货任务上验证 STEAM。STEAM 可定位示范和试运行中的停滞、失败与恢复。在结合 CFGRL 后，它在四项任务上均取得最高的策略成功率，平均达到 $83.5\%$，最佳基线为 $58.8\%$。

<a id="S2"></a>

## 2 相关工作

<a id="S2.SS0.SSS0.Px1"></a>

### 机器人操作的奖励模型

要利用混合质量数据改进策略，需要奖励等细粒度信号，据此估计价值和优势，区分有效行为与次优行为 ([Peng et al., 2019](#bib.bib17); [Kostrikov et al., 2022](#bib.bib8))。真实机器人操作很少提供显式奖励，近期工作使用辅助监督学习奖励或价值估计，包括人工标注 ([Chen et al., 2026](#bib.bib3); [Mao et al., 2026](#bib.bib2))、手工设计的奖励或进展目标 ([Amin et al., 2025](#bib.bib1); [Yang et al., 2026](#bib.bib21))，以及基础模型先验 ([Lee et al., 2026](#bib.bib18); [Tan et al., 2026](#bib.bib20); [Ma et al., 2025](#bib.bib7); [Liang et al., 2026](#bib.bib19))。STEAM 直接预测优势，省去了根据学习到的奖励或价值推导优势的步骤 ([Amin et al., 2025](#bib.bib1); [Yang et al., 2026](#bib.bib21))。这与估计帧对相对进展的 ARM ([Mao et al., 2026](#bib.bib2)) 类似。两者的区别在于监督方式：ARM 依赖使用人工标注数据训练的分类器，STEAM 则以专家示范的时序结构进行自监督，无需人工标注。

<a id="S2.SS0.SSS0.Px2"></a>

### 以时序结构作为监督信号

帧在轨迹中的位置反映任务进展，因此时序本身就能提供监督信号。自监督视频表征学习长期以来都在利用这一思路 ([Dwibedi et al., 2019](#bib.bib13); [Zakka et al., 2022](#bib.bib14); [Nair et al., 2022](#bib.bib15); [Ma et al., 2023b](#bib.bib5); [Ma et al., 2023a](#bib.bib6))。在机器人学习中，通常会把时序转换为稠密奖励信号，以引导策略学习。TimeRewarder ([Liu et al., 2026](#bib.bib25)) 通过回归逐帧时间偏移来生成稠密奖励。ReWiND ([Zhang et al., 2025](#bib.bib4)) 将成功视频倒放，构造类似失败过程的奖励序列。VLAC ([Zhai et al., 2025](#bib.bib16)) 使用大型视觉语言评价器估计带符号的进展增量。现有工作中，TimeRewarder 与 STEAM 最为接近，两者均利用带符号的帧对时间偏移。TimeRewarder 用它生成在线强化学习的稠密奖励，STEAM 用它生成离线数据质量评估的逐帧优势。

<a id="S2.F2"></a>

**图 2：** **STEAM 框架。** **(a)** 专家示范提供用于计算归一化时间偏移的帧对。正序和逆序帧对均用于构造自监督目标。**(b)** 在专家数据上训练包含 $M$ 个预测器的集成模型，将帧对和语言指令映射为时间偏移分箱上的类别分布，再将分布转换为标量优势分数。**(c)** 训练后的集成模型对混合质量数据进行评分，所得 $A_{\mathrm{STEAM}}$ 优势经由 CFGRL 引导视觉—语言—动作（VLA）策略，从而改进机器人策略。

![图 2](images/figure-02.png)

<a id="S3"></a>

## 3 方法

STEAM 使用专家示范训练一组时间偏移预测器。训练后的预测器可在异构、质量参差的数据中识别优质帧，从而提高策略表现（图 [2](#S2.F2)）。第 [3.1](#S3.SS1) 节详述自监督时间偏移的学习目标。第 [3.2](#S3.SS2) 节说明如何利用带符号分箱的预测器将偏移转换为稳健的标量优势，再转换为策略训练所用的二元最优性标签。第 [3.3](#S3.SS3) 节说明所得分数是以专家策略为参考的 $H$ 步优势，因而 STEAM 可以直接建模优势，无需经由奖励模型或价值模型。

<a id="S3.SS1"></a>

### 3.1 以归一化时间偏移作为学习目标

<a id="S3.SS1.SSS0.Px1"></a>

#### 自监督时序目标

训练数据全部来自专家示范。尽管偶尔会短暂停滞，专家轨迹本身的时序推进仍可可靠地指示任务进展，无需手工设计奖励。对专家回合 $\tau_{k}=(f_{k,1},f_{k,2},\ldots,f_{k,L_{\tau_{k}}})$，我们将帧 $f_{k,i}$ 与 $f_{k,j}$ 间的时间偏移定义为

<a id="S3.E1"></a>

$$
\Delta_{\tau_{k}}(i,j)=\Delta(f_{k,i},\,f_{k,j})=j-i. \tag{1}
$$

将某帧与其后的观测配对会得到正偏移，用于监督向前推进。反转专家轨迹则得到负偏移，由此构造的伪失败序列使模型仅凭成功示范就能学习识别倒退行为。

<a id="S3.SS1.SSS0.Px2"></a>

#### 按轨迹长度归一化

由于执行时长不同，原始时间偏移不能直接跨轨迹比较。给定偏移 $\Delta_{\tau_{k}}(i,j)$ 在长回合中可能只代表少量进展，在短回合中却可能意味着显著推进。为此，我们按轨迹长度归一化时间偏移。

<a id="S3.E2"></a>

$$
\tilde{\Delta}_{\tau_{k}}(i,j)=\Delta(f_{k,i},\,f_{k,j})\cdot\frac{L_{\max}}{L_{\tau_{k}}}=(j-i)\cdot\frac{L_{\max}}{L_{\tau_{k}}}, \tag{2}
$$

其中，$L_{\max}$ 为专家回合的最大长度。也可取回合长度的高分位数，以降低对异常值的敏感性。这一步将不同轨迹的时间偏移目标统一到同一数学尺度，从而在训练时提供稳定的监督信号。

<a id="S3.SS2"></a>

### 3.2 从偏移预测到最优性标签

<a id="S3.SS2.SSS0.Px1"></a>

#### 类别预测与分箱

我们将时间偏移预测器建模为一个分布预测模型。专家回合较长，采样频率较高，直接预测连续偏移会导致输出空间过大。为此，我们将连续时间偏移 $\tilde{\Delta}_{\tau_{k}}(i,j)$ 限制在 $[-\tilde{\Delta}_{\max},\tilde{\Delta}_{\max}]$ 内，并将该区间均匀划分为 $N$ 个箱。用 $\tilde{\Delta}^{\mathcal{B}}_{\tau_{k}}(i,j)$ 表示偏移所在箱的索引，以该索引长度为 $N$ 的独热编码作为训练目标。参数为 $\theta$ 的预测器 $p_{\theta}(\Delta\mid f_{k,i},f_{k,j},\ell)$ 将专家帧对 $(f_{k,i},f_{k,j})$ 及其自然语言指令 $\ell$ 映射为这 $N$ 个时间偏移箱上的类别分布。我们通过最小化以下交叉熵损失来训练预测器。

<a id="S3.E3"></a>

$$
\mathcal{L}(\theta)\;=\;\mathbb{E}_{\tau_{k},\,i,\,j}\!\left[\mathcal{H}\!\bigl(\,\tilde{\Delta}^{\mathcal{B}}_{\tau_{k}}(i,j),\;p_{\theta}(\Delta\mid f_{k,i},f_{k,j},\ell)\bigr)\right], \tag{3}
$$

其中，$\mathcal{H}$ 表示独热目标与预测类别分布之间的交叉熵。

<a id="S3.SS2.SSS0.Px2"></a>

#### 优势建模

为了量化某帧对任务进展的贡献，我们根据训练得到的分布预测器推导标量优势。与标准强化学习优势相比，本度量只关注时间效率。对于帧 $f_{k,i}$，我们将它与未来帧 $f_{k,i+H}$ 配对来获取模型预测，前瞻步长 $H$ 固定。然后根据预测类别分布求取分箱索引的期望。将期望分箱索引减去真实时间偏移量化后的分箱索引，再对差值进行归一化，即得优势分数。

<a id="S3.E4"></a>

$$
A(f_{k,i};\,\theta)\;=\;\frac{2}{N}\left[\mathbb{E}_{b\sim p_{\theta}(\cdot\mid f_{k,i},f_{k,i+H},\ell)}[b]-\tilde{\Delta}^{\mathcal{B}}_{\tau_{\max}}(i,i+H)\right]. \tag{4}
$$

由于 $H$ 为常数，且 $\tau_{\max}$ 是最长的专家回合，$\tilde{\Delta}^{\mathcal{B}}_{\tau_{\max}}(i,i+H)$ 是固定的分箱索引。轨迹长度归一化（式 [2](#S3.E2)）使这一公式天然偏向执行效率更高的行为。较短且效率更高的专家示范会按大于 1 的系数缩放，得到较高优势。较慢的次优执行则受到惩罚。

<a id="S3.SS2.SSS0.Px3"></a>

#### 用集成抑制高估

单个在专家数据上训练的预测器可能对分布外的试运行样本过于自信，从而严重高估优势分数 ([Lakshminarayanan et al., 2017](#bib.bib10))。这类高估会产生假阳性信号，损害策略改进。为缓解这个问题，我们采用保守的集成策略。利用式 [3](#S3.E3)，从不同的随机初始值出发训练 $M$ 个独立的时间偏移预测器 $\Theta=\{\theta_{1},\ldots,\theta_{M}\}$。最终的 STEAM 优势取整个集成中预测优势的最小值。

<a id="S3.E5"></a>

$$
A_{\mathrm{STEAM}}(f_{k,i};\,\Theta)\;=\;\min_{m=1,\ldots,M}\;A(f_{k,i};\,\theta_{m}). \tag{5}
$$

最小值聚合利用了这样一个特点：集成成员在训练分布内往往意见一致，在陌生的状态空间中则容易产生分歧 ([Lakshminarayanan et al., 2017](#bib.bib10))。它通过惩罚高方差，对人类反馈强化学习（RLHF）中常见的奖励过度优化起到稳健的正则化作用 ([Coste et al., 2024](#bib.bib11))。这种保守偏差可能略微降低召回率，但能抑制假阳性。第 [4.3](#S4.SS3) 节的实证验证表明，抑制假阳性对稳定、有效的策略优化至关重要。

<a id="S3.SS2.SSS0.Px4"></a>

#### 从优势到最优性标签

策略训练通过二元最优性标签使用 $A_{\mathrm{STEAM}}$。由于专家示范和非专家数据（人工纠正和自主试运行）的优势取值范围不同，我们分别对两组数据设定阈值。

<a id="S3.E6"></a>

$$
o_{k,i}=\mathbf{1}\left[A_{\mathrm{STEAM}}(f_{k,i};\Theta)\geq\delta_{q}\right], \tag{6}
$$

其中，$\delta_{q}$ 在每组数据中将排名前 $q$ 的样本标记为最优。我们将 $o_{k,i}$ 用作 CFGRL ([Frans et al., 2025](#bib.bib12)) 的最优性条件，引导策略生成与局部进展较高的帧相符的动作。附录 [A.5](#A1.SS5) 给出了完整的训练和推理流程。

<a id="S3.SS3"></a>

### 3.3 理论依据：直接建模优势

STEAM 无需拟合奖励模型或价值函数。在只以耗时为代价的情况下，其分数就是 $H$ 步优势。下面给出推导。

<a id="S3.SS3.SSS0.Px1"></a>

#### 参考价值

设任务完成前每一步的奖励为 $r(s)=-1$，参考专家 $\pi_{\mathrm{ref}}$ 用 $L_{\max}$ 步完成任务。不进行折扣（$\gamma=1$）时，价值 $V_{\mathrm{ref}}(s)$ 等于 $\pi_{\mathrm{ref}}$ 从状态 $s$ 完成任务所需期望步数的相反数。

<a id="S3.SS3.SSS0.Px2"></a>

#### $H$ 步优势

考虑从帧 $f_{k,i}$ 开始、底层状态记为 $s_{k,i}$ 的 $H$ 步片段。相对于参考专家 $\pi_{\mathrm{ref}}$，不折扣的 $H$ 步优势 ([Schulman et al., 2016](#bib.bib27); [Amin et al., 2025](#bib.bib1)) 为

<a id="S3.E7"></a>

$$
A^{(H)}(s_{k,i})\;=\;\underbrace{\sum\nolimits_{h=0}^{H-1}r(s_{k,i+h})}_{=\,-H}\;+\;\underbrace{V_{\mathrm{ref}}(s_{k,i+H})-V_{\mathrm{ref}}(s_{k,i})}_{=\,\Delta V_{\mathrm{ref}}}\;=\;\Delta V_{\mathrm{ref}}-H. \tag{7}
$$

奖励项为常数 $-H$，所以优势估计可归结为估计价值差 $\Delta V_{\mathrm{ref}}$，即 $\pi_{\mathrm{ref}}$ 从 $s_{k,i}$ 移动到 $s_{k,i+H}$ 所需的期望步数。

<a id="S3.SS3.SSS0.Px3"></a>

#### 用时间偏移估计价值差

STEAM 直接估计这一价值差，无需拟合 $V_{\mathrm{ref}}$。专家从 $s_{k,i}$ 移动到 $s_{k,j}$ 历经自身的 $j-i$ 步。按式 [2](#S3.E2) 中的 $L_{\max}/L_{\tau_{k}}$ 缩放后，可将其换算为 $\pi_{\mathrm{ref}}$ 的步数，因此归一化偏移就是价值差的一个样本估计。

<a id="S3.E8"></a>

$$
\tilde{\Delta}_{\tau_{k}}(i,j)\;=\;(j-i)\,\frac{L_{\max}}{L_{\tau_{k}}}\;\approx\;V_{\mathrm{ref}}(s_{k,j})-V_{\mathrm{ref}}(s_{k,i}). \tag{8}
$$

各回合相对平均节奏的偏差在多条示范中相互抵消，因此通过式 [3](#S3.E3) 训练的预测器能够估计价值差本身。这类似于 RECAP ([Amin et al., 2025](#bib.bib1)) 以采样回报作为价值函数的训练目标，但省去了拟合价值函数后再求差的步骤。

<a id="S3.SS3.SSS0.Px4"></a>

#### 与 STEAM 优势的对应关系

在式 [4](#S3.E4) 中，$\mathbb{E}[b]$ 估计 $\Delta V_{\mathrm{ref}}$ 所在的分箱。由于最长回合满足 $\tilde{\Delta}_{\tau_{\max}}(i,i+H)=H$，被减去的项是 $H$ 所在的分箱。又因为各分箱等宽，宽度为 $2\tilde{\Delta}_{\max}/N$，所以

<a id="S3.Ex1"></a>

$$
A(f_{k,i};\theta)\;=\;\frac{2}{N}\Big[\mathbb{E}[b]-\tilde{\Delta}^{\mathcal{B}}_{\tau_{\max}}(i,i+H)\Big]\;\approx\;\frac{2}{N}\cdot\frac{N}{2\tilde{\Delta}_{\max}}\big(\Delta V_{\mathrm{ref}}-H\big)\;=\;\frac{A^{(H)}(s_{k,i})}{\tilde{\Delta}_{\max}},
$$

也就是说，STEAM 优势等于 $H$ 步优势乘以正的常数 $1/\tilde{\Delta}_{\max}$。实际使用时，我们省略常数项 $\tilde{\Delta}^{\mathcal{B}}_{\tau_{\max}}(i,i+H)$，因为它不改变式 [6](#S3.E6) 得出的标签。

<a id="S4"></a>

## 4 实验

<a id="S4.SS0.SSS0.Px1"></a>

### 任务

我们在 ARX 双臂机器人上评估四项长时程双臂任务：毛巾折叠、薯片结账、餐桌清理和可乐补货。这些任务涉及可变形物体、双臂交接和在狭小空间内放置物体。附录 [A.1](#A1.SS1) 和 [A.2](#A1.SS2) 给出了机器人配置、各任务的分阶段流程及其数据集构成。

<a id="S4.SS0.SSS0.Px2"></a>

### 基线

我们将 STEAM 与四种奖励模型基线进行比较。ReWiND ([Zhang et al., 2025](#bib.bib4)) 倒放成功示范以合成失败，因此当机器人倒退时，其奖励会下降。TimeRewarder ([Liu et al., 2026](#bib.bib25)) 通过回归视频帧间的时间偏移来学习稠密奖励。RoboMeter ([Liang et al., 2026](#bib.bib19)) 使用 VLM 作为通用机器人奖励模型，我们采用已发布的 RoboMeter-4B 检查点。RECAP ([Amin et al., 2025](#bib.bib1)) 用任务成功与否和耗时作为奖励。ReWiND 和 TimeRewarder 的奖励模型仅在专家示范上训练。随后，每个奖励模型都为专家示范和试运行的所有帧生成标签，并像 RECAP 一样，使用这些标签训练价值模型、计算优势。STEAM 也仅在专家示范上训练，但直接预测优势，无需拟合价值模型。在策略学习阶段，所有方法都对同一份数据生成标签，并在相同设置下使用 CFGRL 训练策略。

<a id="S4.SS0.SSS0.Px3"></a>

### 实现

STEAM 的每个优势预测器都以 SigLIP-SO400M 为视觉编码器，以 Gemma-3-270M 为语言骨干，之后接任务专用的预测头。超参数见附录 [A.5](#A1.SS5.SSS0.Px4)。

我们回答三个问题。

- 问题 1：在真实世界的长时程操作数据上，STEAM 的优势估计是否比现有奖励模型和价值模型更稳健？
- 问题 2：STEAM 能否提高真实世界中的策略表现？
- 问题 3：STEAM 的设计选择和数据构成如何影响最终表现？

<a id="S4.SS1"></a>

### 4.1 问题 1：优势估计质量

<a id="S4.SS1.SSS0.Px1"></a>

#### 实验流程与指标

评估分为两部分。首先，**聚类准确率**检验优势能否从统计上区分成功回合与失败回合。直观上，成功回合应累积比失败回合更高的优势。我们选取 30 个成功回合和 30 个失败回合，依据优势总和拟合双分量高斯混合模型，将这些回合分为两簇。均值较高的簇中，回合标记为 $\hat{y}(\tau)=1$，其余标记为 $\hat{y}(\tau)=0$。聚类准确率为正确分类的回合比例。

<a id="S4.E9"></a>

$$
\text{Clustering accuracy}=\frac{1}{|\mathcal{T}|}\sum_{\tau\in\mathcal{T}}\mathbf{1}\big[\hat{y}(\tau)=y(\tau)\big], \tag{9}
$$

其中，$y(\tau)$ 是实际的成功标签，$\mathcal{T}$ 是包含 60 个回合的集合。其次，**干预 AUROC（I-AUROC）**检验模型能否检测即将发生的失败。我们使用 20 个人工纠正回合，操作者在策略即将失败时接管。围绕每个接管帧 $t_{\mathrm{int}}$，比较接管前的帧 $\mathcal{F}^{-}$ 和接管后的帧 $\mathcal{F}^{+}$。

<a id="S4.E10"></a>

$$
\mathcal{F}^{-}=[\,t_{\mathrm{int}}-H-W,\;t_{\mathrm{int}}-H\,),\qquad\mathcal{F}^{+}=[\,t_{\mathrm{int}}+5W,\;t_{\mathrm{int}}+6W\,), \tag{10}
$$

其中，$W=40$（在 20 Hz 下对应 2 秒）。I-AUROC 是接管后的帧获得比接管前的帧更高优势的概率。

<a id="S4.E11"></a>

$$
\text{I-AUROC}=\Pr\big[A(f_{i})>A(f_{j})\big],\quad f_{i}\in\mathcal{F}^{+},\;f_{j}\in\mathcal{F}^{-}. \tag{11}
$$

<a id="S4.SS1.SSS0.Px2"></a>

#### 结果

表 [1](#S4.T1) 比较五个模型的表现。STEAM 在两项指标上均表现最佳，聚类准确率为 93.3%，I-AUROC 为 78.8%，分别比最强基线高 5.0 和 13.7 个百分点。策略刚开始失败时，STEAM 的优势就会下降，任务恢复推进时也会回升。各基线对失败的反应较弱。例如，ReWiND 的 I-AUROC 为 53.3%，接近随机水平，几乎无法区分接管前后的帧。

<a id="S4.T1"></a>

**表 1：** **优势估计质量。** 聚类准确率（%）是用无监督双分量高斯混合模型对各回合的优势总和进行聚类所得的准确率。I-AUROC（%）是接管后的帧获得比接管前的帧更高优势的概率。

| 方法 | 聚类准确率 $\uparrow$ | I-AUROC $\uparrow$ |
| --- | --- | --- |
| ReWiND ([Zhang et al., 2025](#bib.bib4)) | 63.3 | 53.3 |
| TimeRewarder ([Liu et al., 2026](#bib.bib25)) | 88.3 | 65.1 |
| RoboMeter ([Liang et al., 2026](#bib.bib19)) | 75.0 | 45.5 |
| RECAP ([Amin et al., 2025](#bib.bib1)) | 60.0 | 48.3 |
| STEAM（本文方法） | **93.3** | **78.8** |

<a id="S4.F3"></a>

**图 3：** **毛巾折叠任务中一个成功回合和一个失败回合的帧级优势。** 每列展示同一个模型给这两个回合分配的优势。成功回合（上）中，机器人第一次抖开毛巾失败，重试后成功，阴影区域标出恢复过程。失败回合（下）中，机器人始终未能抓住毛巾角，阴影区域标出失败开始的位置。请注意各图纵轴尺度不同。

![图 3](images/figure-03.png)

我们进一步在图 [3](#S4.F3) 中可视化各模型对一个成功毛巾折叠回合和一个失败回合的优势估计。正常执行时，STEAM 的优势稳定为正。在成功回合中，优势在重试时下降，随后恢复。在失败回合中，机器人停止推进任务后，优势降为零。而各基线在正常执行时也会波动。我们将这种差异归因于 STEAM 直接对优势建模，从而减少了估计误差。附录 [A.3](#A1.SS3) 和 [A.4](#A1.SS4) 展示了更多回合以及相应的优势分布。

<a id="S4.SS2"></a>

### 4.2 问题 2：STEAM 提高策略表现

接下来，我们考察更准确的优势估计能否带来更好的策略。所有方法都对同一批由专家示范、人工纠正和自主试运行组成的数据生成标签，并通过 CFGRL 对 $\pi_{0}$ ([Black et al., 2025](#bib.bib23)) 策略进行一轮训练。

<a id="S4.T2"></a>

**表 2：** **策略表现对比。** 成功率表示平均成功率（%），得分表示完成的子阶段数的平均值，吞吐量表示每小时成功的回合数，平均一列为四项任务成功率的平均值。

| 方法 | 毛巾折叠 / 成功率（%） | 毛巾折叠 / 得分 | 毛巾折叠 / 吞吐量 | 薯片结账 / 成功率（%） | 薯片结账 / 得分 | 薯片结账 / 吞吐量 | 餐桌清理 / 成功率（%） | 餐桌清理 / 得分 | 餐桌清理 / 吞吐量 | 可乐补货 / 成功率（%） | 可乐补货 / 得分 | 可乐补货 / 吞吐量 | 平均 / 成功率（%） |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| TimeRewarder | 53.3 | 3.9 | 27 | 70.6 | 5.7 | 30 | 46.7 | 14.5 | 20 | 64.7 | 2.6 | 64 | 58.8 |
| RoboMeter | 60.0 | 4.1 | 30 | 58.8 | 4.8 | 24 | 33.3 | 12.3 | 13 | 60.0 | 2.7 | 57 | 53.0 |
| RECAP | 55.6 | 2.9 | 39 | 53.3 | 5.3 | 24 | 36.4 | 12.5 | 15 | 52.9 | 2.1 | 46 | 49.6 |
| STEAM | **92.3** | **4.9** | **58** | **93.8** | **7.5** | **48** | **72.7** | **17.7** | **37.5** | **75.0** | **3.0** | **90** | **83.5** |

如表 [2](#S4.T2) 所示，STEAM 在每项任务上都取得最高成功率，平均成功率达到 83.5%，最佳基线为 58.8%。在更复杂的任务上，STEAM 领先幅度最大：在涉及可变形物体的毛巾折叠任务上比最佳基线高 32.3 个百分点，在涉及多步骤流程的餐桌清理任务上高 26.0 个百分点。较简单的可乐补货任务上，领先幅度收窄为 10.3 个百分点。我们将这些差距归因于 STEAM 更稳定的优势估计。各基线需训练价值模型来得到优势，STEAM 则直接从两帧预测 $H$ 步优势。在频繁重试和停滞的复杂任务中，价值模型难以拟合，其误差（图 [3](#S4.F3)）会让策略模仿无助于任务推进的片段。在由简单步骤组成的任务中，STEAM 的提升幅度较小。附录 [A.7](#A1.SS7) 在一项短时程、两阶段的任务上做了补充实验，结果表明，在加入试运行数据之前，接近最优的专家数据所留下的改进空间很小。

STEAM 在提高成功率的同时也取得了最高吞吐量，因为它对执行速度慢于专家的片段赋予较低优势（式 [7](#S3.E7)）。附录 [A.3](#A1.SS3) 给出了更多可视化结果。

<a id="S4.SS3"></a>

### 4.3 问题 3：设计选择与数据构成的消融实验

我们首先在包含全部专家示范、人工纠正和试运行回合的毛巾折叠任务上，对分箱数 $N$ 和集成规模 $M$ 做消融实验，随后改变训练数据的构成。表 [3](#S4.T3) 和表 [4](#S4.T4) 分别报告分箱数和集成规模的影响。

<a id="S4.T3"></a>

**表 3：** 分箱数 $N$ 的影响。

| 分箱数 | 成功率 | 得分 | 吞吐量 |
| --- | --- | --- | --- |
| $N=2$ | 27.3 | 2.8 | 41 |
| $N=8$ | 54.6 | 3.8 | 51 |
| $N=32$（默认） | **92.3** | **4.9** | **58** |

<a id="S4.T4"></a>

**表 4：** 集成规模 $M$ 的影响。

| 集成规模 | 成功率 | 得分 | 吞吐量 |
| --- | --- | --- | --- |
| $M=1$ | 72.7 | 3.9 | 53 |
| $M=3$（默认） | **92.3** | **4.9** | **58** |
| $M=5$ | 90.9 | 4.6 | 55 |

<a id="S4.SS3.SSS0.Px1"></a>

#### 分箱数的影响

分箱数 $N$ 决定时间偏移目标的分辨率。当 $N=2$ 时，目标只保留偏移的正负号，任何向前推进的片段都得到几乎相同的优势，执行速度的差别无法体现。这种粗粒度信号在毛巾折叠任务上的表现甚至低于行为克隆（图 [5](#S4.F5) 中的 27.3% 对 33.3%），因为标签会舍弃一些帧，却无法按照质量排列它们。更细的分箱使 STEAM 能够区分快速和缓慢的进展，成功率在 $N=8$ 时上升到 54.6%，在 $N=32$ 时上升到 92.3%，吞吐量则从每小时 41 个成功回合提高到 58 个。这与更细粒度的目标能够区分执行速度相一致。

<a id="S4.SS3.SSS0.Px2"></a>

#### 集成规模的影响

集成规模 $M$ 决定从 $M$ 个估计中取最小值的保守程度。单个预测器（$M=1$）无法识别自己在分布外试运行帧上的错误。优势高估会使质量差的片段进入最优集合，成功率因此降至 72.7%。当 $M=3$ 时，成员间的分歧会压低这些帧的优势，成功率升至 92.3%。加入第五个预测器未带来进一步改善（90.9%），因此我们采用 $M=3$，以节省额外训练成本。图 [4](#S4.F4) 展示了单个预测器的假阳性：预测器 3 在一次重试中给出较高优势，预测器 1 和 2 则将其识别为倒退，取集成最小值可抑制这一高估。

<a id="S4.F4"></a>

**图 4：** **保守的集成最小值聚合的效果。** 毛巾折叠试运行中，三个集成成员各自的优势及其聚合结果 $A_{\mathrm{STEAM}}$（黑色）。在最后一次折叠的重试中（阴影，帧 1200–1350），预测器 3（绿色）仍接近 $+1$，最小值则降到 $-0.5$ 以下。

![图 4](images/figure-04.png)

<a id="S4.F5"></a>

**图 5：** **STEAM 在不同训练数据组合下的表现。** 我们比较行为克隆、HG-DAgger 和采用不同数据来源训练的 STEAM 的成功率。STEAM (Exp) 仅使用专家示范，STEAM (Exp+Dagg) 在专家数据上加入人工纠正回合，STEAM (Full) 使用专家示范、人工纠正和自主试运行构成的完整数据集。

![图 5](images/figure-05.png)

<a id="S4.SS3.SSS0.Px3"></a>

#### 训练数据构成的影响

为验证 STEAM 在不同来源数据上的效果，我们进一步对训练数据构成做消融实验，比较仅用专家示范的 STEAM (Exp)、加入人工纠正的 STEAM (Exp+Dagg)、进一步加入自主试运行的 STEAM (Full)，并在图 [5](#S4.F5) 中将各设置与行为克隆（BC）和 HG-DAgger ([Kelly et al., 2019](#bib.bib9)) 进行比较。STEAM 能有效地从人工纠正和自主试运行中筛选优质帧，这些数据覆盖专家示范很少访问的状态。因此，加入这些数据后，四项任务的成功率均高于 STEAM (Exp)。即使仅使用专家示范，STEAM (Exp) 也在四项任务中均优于 BC 和 HG-DAgger，后者还使用了人工纠正数据进行训练。这说明 STEAM 能从专家示范中分离出推动任务进展的片段，并在训练中侧重这些片段。唯一的例外是附录 [A.7](#A1.SS7) 分析的一个短时程任务，其专家数据质量较高但数量有限。仅筛选专家数据时，STEAM 略逊于 BC，加入试运行和纠正数据后才实现提升。

<a id="S5"></a>

## 5 局限性

STEAM 利用时间偏移学习优势，给具有相同偏移的帧对分配相同的目标值。这忽略了任务的不同阶段对进展的贡献可能并不相同。SPARS ([He et al., 2026](#bib.bib26)) 等考虑任务结构的方法为不同阶段分配不同的奖励信号，为在细粒度评估中纳入阶段感知的进展提供了一个可能的方向。此外，STEAM 主要依赖视觉观测，可能无法捕捉细微但关键的状态差别。将机器人状态作为学习目标，有望使 STEAM 进一步识别仅靠视觉无法观察到的低质量帧。

<a id="S6"></a>

## 6 结论

我们提出了 STEAM，一个仅从专家示范学习帧级优势的自监督框架，无需手工设计奖励、人工标注或拟合价值模型。通过在按长度归一化的时间偏移上训练集成模型，STEAM 直接估计 $H$ 步优势，从而区分专家示范、人工纠正和试运行数据中的高、低质量片段。STEAM 优势区分成功与失败回合的聚类准确率为 93.3%，检测即将发生的失败时的 I-AUROC 为 78.8%，分别比最强基线高 5.0 和 13.7 个百分点。在四项真实世界双臂任务上结合 CFGRL 使用时，STEAM 在每项任务上都获得最高成功率和吞吐量，且在最复杂的任务上提升最大。这些结果表明，相比依次拟合奖励模型和价值函数，直接从时序进展估计优势是利用混合质量机器人数据学习的更可靠途径。消融实验显示，细粒度分箱与集成模型均不可或缺，每增加一种数据来源，即使其质量较低，也能进一步改善策略。未来工作包括引入阶段感知的进展以及机器人状态，以捕捉仅靠视觉无法观测到的错误。

<a id="Sx1"></a>

## 人工智能使用声明

本研究使用生成式人工智能工具清理和重新格式化数据集、辅助翻译、编写和编辑软件代码，以及起草和编辑论文的部分内容以提高可读性。我们没有使用生成式人工智能工具生成合成数据集、设计研究方法或实验或为其提供反馈、实现所提出的方法，也没有使用它们分析或解释实验结果。第 [3.3](#S3.SS3) 节的概念框架、数学主张及其推导的关键要素均由作者完成。

我们审查了所有借助人工智能完成的工作。作者阅读、测试并验证了大语言模型生成的全部代码。论文报告的每项实验数值均来自作者用自己的流程在真实机器人上的运行结果。作者逐句核对了借助人工智能起草或编辑的所有文字，以保证技术表述准确反映实际工作。所有参考文献均经过人工核验，确认真实存在且引用恰当。我们对论文的最终内容负责，包括借助生成式人工智能产生的文本、主张或产物。

<a id="bib"></a>

## 参考文献

<a id="bib.bib1"></a>

**Amin et al. (2025)**. A. Amin, R. Aniceto, A. Balakrishna, K. Black, K. Conley, G. Connors, J. Darpinian, K. Dhabalia, J. DiCarlo, D. Driess, et al. $\pi^{*}_{0.6}$: A VLA that learns from experience. arXiv preprint arXiv:2511.14759.

<a id="bib.bib22"></a>

**Belkhale et al. (2023)**. S. Belkhale, Y. Cui, and D. Sadigh Data quality in imitation learning. Advances in neural information processing systems 36, pp. 80375–80395.

<a id="bib.bib23"></a>

**Black et al. (2025)**. K. Black, N. Brown, D. Driess, A. Esmail, M. Equi, C. Finn, N. Fusai, L. Groom, K. Hausman, B. Ichter, et al. $\pi_{0}$: A vision-language-action flow model for general robot control. In Robotics: Science and Systems,

<a id="bib.bib3"></a>

**Chen et al. (2026)**. Q. Chen, J. Yu, M. Schwager, P. Abbeel, Y. Shentu, and P. Wu SARM: stage-aware reward modeling for long horizon robot manipulation. In International Conference on Learning Representations, External Links: [Link](https://openreview.net/forum?id=aemqAxScl9)

<a id="bib.bib11"></a>

**Coste et al. (2024)**. T. Coste, U. Anwar, R. Kirk, and D. Krueger Reward model ensembles help mitigate overoptimization. In International Conference on Learning Representations, External Links: [Link](https://arxiv.org/abs/2310.02743)

<a id="bib.bib13"></a>

**Dwibedi et al. (2019)**. D. Dwibedi, Y. Aytar, J. Tompson, P. Sermanet, and A. Zisserman Temporal cycle-consistency learning. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pp. 1801–1810. External Links: [Link](https://openaccess.thecvf.com/content_CVPR_2019/html/Dwibedi_Temporal_Cycle-Consistency_Learning_CVPR_2019_paper.html)

<a id="bib.bib12"></a>

**Frans et al. (2025)**. K. Frans, S. Park, P. Abbeel, and S. Levine Diffusion guidance is a controllable policy improvement operator. arXiv preprint arXiv:2505.23458. External Links: [Link](https://arxiv.org/abs/2505.23458)

<a id="bib.bib26"></a>

**He et al. (2026)**. R. He, Y. Wei, L. Yu, and X. Zeng SPARS: structure-informed progress-aware reward shaping for fabric manipulation learning from demonstration. Robotics and Autonomous Systems 203, pp. 105499.

<a id="bib.bib9"></a>

**Kelly et al. (2019)**. M. Kelly, C. Sidrane, K. Driggs-Campbell, and M. J. Kochenderfer HG-DAgger: interactive imitation learning with human experts. In 2019 International Conference on Robotics and Automation (ICRA), pp. 8077–8083.

<a id="bib.bib8"></a>

**Kostrikov et al. (2022)**. I. Kostrikov, A. Nair, and S. Levine Offline reinforcement learning with implicit q-learning. In International Conference on Learning Representations,

<a id="bib.bib10"></a>

**Lakshminarayanan et al. (2017)**. B. Lakshminarayanan, A. Pritzel, and C. Blundell Simple and scalable predictive uncertainty estimation using deep ensembles. In Advances in Neural Information Processing Systems, Vol. 30.

<a id="bib.bib18"></a>

**Lee et al. (2026)**. T. Lee, A. Wagenmaker, K. Pertsch, P. Liang, S. Levine, and C. Finn RoboReward: general-purpose vision-language reward models for robotics. arXiv preprint arXiv:2601.00675. External Links: [Link](https://arxiv.org/abs/2601.00675)

<a id="bib.bib19"></a>

**Liang et al. (2026)**. A. Liang, Y. Korkmaz, J. Zhang, M. Hwang, A. Anwar, S. Kaushik, A. Shah, A. S. Huang, L. Zettlemoyer, D. Fox, Y. Xiang, A. Li, A. Bobu, A. Gupta, S. Tu, E. Biyik, and J. Zhang Robometer: scaling general-purpose robotic reward models via trajectory comparisons. In Robotics: Science and Systems, External Links: [Link](https://arxiv.org/abs/2603.02115)

<a id="bib.bib25"></a>

**Liu et al. (2026)**. Y. Liu, C. Wen, Y. Hu, D. Jayaraman, and Y. Gao TimeRewarder: learning dense reward from passive videos via frame-wise temporal distance. In International Conference on Machine Learning,

<a id="bib.bib7"></a>

**Ma et al. (2025)**. Y. J. Ma, J. Hejna, A. Wahid, C. Fu, D. Shah, J. Liang, Z. Xu, S. Kirmani, P. Xu, D. Driess, T. Xiao, J. Tompson, O. Bastani, D. Jayaraman, W. Yu, T. Zhang, D. Sadigh, and F. Xia Vision language models are in-context value learners. In International Conference on Learning Representations, External Links: [Link](https://openreview.net/forum?id=friHAl5ofG)

<a id="bib.bib6"></a>

**Ma et al. (2023a)**. Y. J. Ma, V. Kumar, A. Zhang, O. Bastani, and D. Jayaraman LIV: language-image representations and rewards for robotic control. In Proceedings of the 40th International Conference on Machine Learning, Proceedings of Machine Learning Research, Vol. 202, pp. 23301–23320.

<a id="bib.bib5"></a>

**Ma et al. (2023b)**. Y. J. Ma, S. Sodhani, D. Jayaraman, O. Bastani, V. Kumar, and A. Zhang VIP: towards universal visual reward and representation via value-implicit pre-training. In International Conference on Learning Representations, External Links: [Link](https://openreview.net/forum?id=YJ7o2wetJ2)

<a id="bib.bib2"></a>

**Mao et al. (2026)**. Y. Mao, Z. Yu, W. Mao, Y. Li, Q. Hu, Z. Lan, M. Zhu, and H. Chen ARM: advantage reward modeling for long-horizon manipulation. arXiv preprint arXiv:2604.03037.

<a id="bib.bib15"></a>

**Nair et al. (2022)**. S. Nair, A. Rajeswaran, V. Kumar, C. Finn, and A. Gupta R3M: a universal visual representation for robot manipulation. In 6th Conference on Robot Learning, External Links: [Link](https://arxiv.org/abs/2203.12601)

<a id="bib.bib17"></a>

**Peng et al. (2019)**. X. B. Peng, A. Kumar, G. Zhang, and S. Levine Advantage-weighted regression: simple and scalable off-policy reinforcement learning. arXiv preprint arXiv:1910.00177. External Links: [Link](https://arxiv.org/abs/1910.00177)

<a id="bib.bib27"></a>

**Schulman et al. (2016)**. J. Schulman, P. Moritz, S. Levine, M. Jordan, and P. Abbeel High-dimensional continuous control using generalized advantage estimation. In International Conference on Learning Representations, External Links: [Link](https://arxiv.org/abs/1506.02438)

<a id="bib.bib20"></a>

**Tan et al. (2026)**. H. Tan, S. Chen, Y. Xu, Z. Wang, C. Chi, Y. Ji, Y. Lyu, Z. Zhao, X. Chen, P. Co, S. Xie, G. Yao, P. Wang, Z. Wang, and S. Zhang General process reward modeling for robotic reinforcement learning. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pp. 22412–22422. External Links: [Link](https://arxiv.org/abs/2512.23703)

<a id="bib.bib24"></a>

**Xu et al. (2022)**. H. Xu, X. Zhan, H. Yin, and H. Qin Discriminator-weighted offline imitation learning from suboptimal demonstrations. In International Conference on Machine Learning, pp. 24725–24742.

<a id="bib.bib21"></a>

**Yang et al. (2026)**. J. Yang, K. Lin, J. Li, W. Zhang, T. Lin, L. Wu, Z. Su, H. Zhao, Y. Zhang, L. Chen, P. Luo, X. Yue, and H. Li RISE: self-improving robot policy with compositional world model. In Robotics: Science and Systems, External Links: [Link](https://arxiv.org/abs/2602.11075)

<a id="bib.bib14"></a>

**Zakka et al. (2022)**. K. Zakka, A. Zeng, P. Florence, J. Tompson, J. Bohg, and D. Dwibedi XIRL: cross-embodiment inverse reinforcement learning. In 5th Conference on Robot Learning, External Links: [Link](https://openreview.net/forum?id=RO4DM85Z4P7)

<a id="bib.bib16"></a>

**Zhai et al. (2025)**. S. Zhai, Q. Zhang, T. Zhang, F. Huang, H. Zhang, M. Zhou, S. Zhang, L. Liu, S. Lin, and J. Pang A vision-language-action-critic model for robotic real-world reinforcement learning. arXiv preprint arXiv:2509.15937. External Links: [Link](https://arxiv.org/abs/2509.15937)

<a id="bib.bib4"></a>

**Zhang et al. (2025)**. J. Zhang, Y. Luo, A. Anwar, S. A. Sontakke, J. J. Lim, J. Thomason, E. Bıyık, and J. Zhang ReWiND: language-guided rewards teach robot policies without new demonstrations. In 9th Conference on Robot Learning,

<a id="A1"></a>

## 附录 A

<a id="A1.SS1"></a>

### A.1 硬件配置

所有真实机器人实验都在图 [6](#A1.F6) 所示的桌面双臂平台上进行。系统包括以下部件。

- 两条由 ARX Robotics 制造的 ARX 机械臂，并排安装成双臂配置。
- 三台 Orbbec Astra Pro RGB 相机，分别安装在左右手腕和平台头部。头部相机用于俯视整个工作空间。

<a id="A1.F6"></a>

**图 6：** **用于数据采集和策略评估的双臂平台。** 两条 ARX 机械臂安装在朝向工作台的固定躯干上，每条机械臂配有一台腕部相机。第三台相机安装在头部，向下观察工作空间。图中为毛巾折叠任务。

![图 6](images/figure-06.png)

专家示范和人工纠正回合均通过主从遥操作系统采集。操作者控制一对运动学匹配的主臂，平台上的从臂复现其动作。自主执行时使用同一界面，操作者可以随时接管，并在机器人恢复后交还控制权。全文所用的人工纠正数据就是操作者控制期间记录的帧。

回合以 $20$ 帧/秒记录，包括三路同步视频（头部、左腕、右腕）及机器人的本体感知数据。我们使用末端执行器的绝对位姿同时表示状态和动作，即用机器人基座坐标系下每个夹爪的笛卡尔位置与姿态来表示。这使优势模型和策略在所有任务上都使用同一套任务空间坐标，无需使用关节角或相对位移。

附录 [A.7](#A1.SS7) 分析的抓取放置任务是唯一例外。它在一条 Franka 机械臂上运行，作为短时程对照条件。

<a id="A1.SS2"></a>

### A.2 任务描述与训练数据构成

为评估 STEAM 在不同操作时程、接触模式和协调要求下的表现，我们设计了一组真实世界任务，见图 [7](#A1.F7)。毛巾折叠（5 个阶段）、薯片结账（8 个阶段）、餐桌清理（21 个阶段）和可乐补货（4 个阶段）均在 ARX 双臂机器人上运行。每项任务的数据集均以不同比例混合专家示范、自主试运行和人工纠正回合。表 [5](#A1.T5) 汇总了各数据集的构成，下文逐步描述各项任务。

<a id="A1.T5"></a>

**表 5：** **训练数据构成。** 列出各任务中每种数据来源的回合数。专家示范通过遥操作采集，自主试运行由在专家数据上训练的行为克隆策略生成。人工纠正回合来自操作者接管并恢复任务的自主试运行。

| 任务 | 阶段数 | 专家示范 | 自主试运行 | 人工纠正 | 总计 |
| --- | --- | --- | --- | --- | --- |
| 毛巾折叠 | 5 | 240 | 125 | 20 | 385 |
| 薯片结账 | 8 | 200 | 63 | 20 | 283 |
| 餐桌清理 | 21 | 203 | 94 | 42 | 339 |
| 可乐补货 | 4 | 89 | 49 | 27 | 165 |

<a id="A1.F7"></a>

**图 7：** **机器人配置与任务。** 图中展示全文使用的四项双臂任务，即毛巾折叠、薯片结账、餐桌清理和可乐补货，并标出各任务的阶段及各分图涵盖的子步骤编号。

![图 7](images/figure-07.png)

<a id="A1.SS2.SSS0.Px1"></a>

#### 毛巾折叠

这项长时程任务使用 ARX 双臂机器人折叠毛巾。成功执行要求连续完成全部五个阶段，且布料没有明显折错。该任务的数据集包含 240 条专家示范、125 个自主试运行回合和 20 个人工纠正回合。折叠过程分为五个阶段。

- 第 1 阶段（拿起）：机械臂向下伸，抓住桌上毛巾的角。
- 第 2 阶段（铺平）：双臂提起并拉展毛巾，使布料平整，为折叠做准备。
- 第 3 阶段（第一次折叠）：机器人完成第一次纵向折叠。
- 第 4 阶段（第二次折叠）：机器人再次折叠，减小毛巾的宽度。
- 第 5 阶段（第三次折叠）：机器人完成最后一次折叠，结束任务。

<a id="A1.SS2.SSS0.Px2"></a>

#### 薯片结账

这项双臂协作任务模拟零售结账过程，要求依次扫描两袋薯片并装袋。训练数据集包含 200 条专家示范、63 个自主试运行回合和 20 个人工纠正回合。任务分为 8 个阶段。

- 第 1 阶段（拿起第一袋）：左臂伸向柜台，抓起第一袋薯片。
- 第 2 阶段（扫描第一袋）：左臂将薯片移到条形码扫描器前并完成扫描。
- 第 3 阶段（交接第一袋）：左臂与右臂协作，将第一袋薯片交给右臂。
- 第 4 阶段（将第一袋装袋）：右臂接过薯片并放进购物袋。
- 第 5 阶段（拿起第二袋）：左臂伸出并抓住第二袋薯片。
- 第 6 阶段（扫描第二袋）：左臂将第二袋薯片移到扫描器前，识别条形码。
- 第 7 阶段（交接第二袋）：左臂将第二袋薯片交给右臂。
- 第 8 阶段（将第二袋装袋）：右臂接过第二袋薯片并完成装袋。

<a id="A1.SS2.SSS0.Px3"></a>

#### 餐桌清理

这是整组任务中时程最长的一项。双臂机器人需要从餐桌上清走七件物品，包括丢弃一次性用品、倒掉每个容器中的剩菜，以及将容器叠放在一旁。这项任务对协调的要求也最高，因为每个盘子和碗都要先从右臂交接给左臂再放下。训练数据集包含 203 条专家示范、94 个自主试运行回合和 42 个人工纠正回合。任务分为 21 个阶段。

- 第 1 阶段（拿起纸巾）：右臂从桌上抓起用过的纸巾。
- 第 2 阶段（丢弃纸巾）：右臂将纸巾丢进垃圾桶。
- 第 3 阶段（拿起纸杯）：右臂抓起纸杯。
- 第 4 阶段（丢弃纸杯）：右臂将纸杯丢进垃圾桶。
- 第 5 阶段（拿起粉色盘子）：右臂抓起粉色盘子。
- 第 6 阶段（交接粉色盘子）：右臂将粉色盘子交给左臂。
- 第 7 阶段（放下粉色盘子）：左臂将粉色盘子放到叠放区。
- 第 8 阶段（拿起绿色盘子）：右臂抓起绿色盘子。
- 第 9 阶段（清空绿色盘子）：右臂将绿色盘子里的剩菜倒进垃圾桶。
- 第 10 阶段（交接绿色盘子）：右臂将绿色盘子交给左臂。
- 第 11 阶段（放下绿色盘子）：左臂将绿色盘子放到叠好的餐具上。
- 第 12 阶段（调整并拿起蓝色盘子）：右臂将蓝色盘子推到便于抓取的姿势，然后将其拿起。
- 第 13 阶段（清空蓝色盘子）：右臂将蓝色盘子里的剩菜倒进垃圾桶。
- 第 14 阶段（交接蓝色盘子）：右臂将蓝色盘子交给左臂。
- 第 15 阶段（放下蓝色盘子）：左臂将蓝色盘子放到叠好的餐具上。
- 第 16 阶段（拿起灰色碗）：右臂抓起灰色碗。
- 第 17 阶段（清空灰色碗）：右臂将灰色碗里的剩菜倒进垃圾桶。
- 第 18 阶段（交接灰色碗）：右臂将灰色碗交给左臂。
- 第 19 阶段（放下灰色碗）：左臂将灰色碗放到叠好的餐具上。
- 第 20 阶段（拿起黄色勺子）：右臂抓起黄色勺子。
- 第 21 阶段（放下黄色勺子）：右臂将黄色勺子放到目标位置，完成任务。

<a id="A1.SS2.SSS0.Px4"></a>

#### 可乐补货

这项任务要求双臂机器人将可乐瓶从货箱转移到货架上，需要主动避碰。训练数据集包含 89 条专家示范、27 个人工纠正回合和 49 个自主试运行回合。任务分为 4 个阶段。

- 第 1 阶段（拿起）：左臂从货箱中抓起一瓶可乐。
- 第 2 阶段（调整相机）：左臂转动手腕，调整腕部相机的视角，以避免两臂的硬件和相机发生碰撞。
- 第 3 阶段（交接）：左臂将可乐瓶交给右臂。
- 第 4 阶段（放置）：右臂移动可乐瓶并将其稳稳放在目标货架上。

<a id="A1.SS3"></a>

### A.3 各任务的优势可视化

第 [4.1](#S4.SS1) 节在两个毛巾折叠回合上比较了 STEAM 与各基线。本节展示四项任务上所采集的全部四类回合的帧级 $A_{\mathrm{STEAM}}$ 曲线，包括专家示范、成功试运行、失败试运行和人工纠正回合，以说明这一信号在 STEAM 所处理的各类数据中的表现。

有效的优势信号必须反映任务执行中的细微变化。在动作娴熟的片段应保持高位，在犹豫或失败时下降，并在任务重新有效推进后回升。

<a id="A1.SS3.SSS0.Px1"></a>

#### 毛巾折叠

图 [8](#A1.F8) 可视化了毛巾折叠任务的四种代表性回合。专家示范在大部分回合中保持稳定的高优势，只在必须重试或略作调整的帧附近出现短暂小幅下降。成功试运行的优势比专家示范低，且波动更大，反映出执行速度较慢，但仍能推进任务。失败试运行在进入失败状态后，优势迅速降至接近零，策略陷入停滞而未恢复。人工纠正回合起初出现与失败类似的下降，人类干预后优势明显回升。因此，STEAM 能在单个回合内进行细粒度的帧级评估，区分熟练执行、犹豫、失败和恢复。

<a id="A1.F8"></a>

**图 8：** **毛巾折叠的优势曲线。** 四类代表性回合的帧级 $A_{\mathrm{STEAM}}$，分别为专家示范、成功试运行、失败试运行和人工纠正回合。上方图像为各回合的对应帧，阴影标出了重试、进展缓慢、失败或人工接管的片段。

![图 8](images/figure-08.png)

<a id="A1.SS3.SSS0.Px2"></a>

#### 薯片结账

在薯片结账任务中（图 [9](#A1.F9)），优势曲线准确反映了复杂的双臂协作与时序。专家示范中，右臂在交接阶段短暂抓取失败（约第 200–300 帧），导致优势暂时下降，重试成功后又恢复到较高水平。成功试运行的整体速度明显较慢，在交接阶段尤其如此（深蓝色区域），因此优势曲线波动较大。失败试运行的优势持续下降，在第 400 帧后一直处于极低水平。人工纠正回合中，策略在约第 800 帧处停滞，未能抓到第二袋薯片，导致优势明显跌至负值。人类接管并执行纠正动作后，任务恢复推进，优势回升。

<a id="A1.F9"></a>

**图 9：** **薯片结账的优势曲线。** 展示专家示范、成功试运行、失败试运行和人工纠正回合。

![图 9](images/figure-09.png)

<a id="A1.SS3.SSS0.Px3"></a>

#### 餐桌清理

在餐桌清理任务（图 [10](#A1.F10)）中，优势曲线反映了 21 个阶段中的暂停和停滞。专家示范中，放下绿色盘子后，右臂在画面外停顿约 7 秒（第 2185–2325 帧），随后在第 12 阶段伸手抓蓝色盘子。暂停时优势降至约 $-0.9$，伸手并提起盘子后恢复至 $0.7$–$0.9$。成功试运行中，策略以约为专家一半的速度清走蓝色盘子、灰色碗和勺子。除短暂下跌外，优势保持在中等正值（$0.2$–$0.6$）。失败试运行中，灰色碗被清空并交给左臂，但左臂将其举在空中，始终未放下（第 19 阶段）。优势在第 4950 帧后从 $0.3$–$0.7$ 跌至零以下，直到回合结束都处于低位。人工纠正回合中，机器人在第 20 阶段开始时未能移动，优势保持在 $-1$。操作者接管并抓住勺子后，优势回升到较高水平。

<a id="A1.F10"></a>

**图 10：** **餐桌清理的优势曲线。** 展示专家示范、成功试运行、失败试运行和人工纠正回合。

![图 10](images/figure-10.png)

<a id="A1.SS3.SSS0.Px4"></a>

#### 可乐补货

在可乐补货任务中（图 [11](#A1.F11)），优势对协作和放置错误也表现出类似的时序敏感性。专家示范中，机器人在第 400 至 600 帧之间因初始对位不准，没能将可乐瓶放上狭窄的货架，优势暂时下降。在第 600 帧后重新对准并重试成功后，优势回到高位。成功试运行中，右臂在交接阶段连续多次尝试抓取可乐瓶，任务推进较慢，优势曲线随之下降。失败试运行中，优势下降，并在第 200 帧后持续处于低位，反映了策略无法恢复的错误。

<a id="A1.F11"></a>

**图 11：** **可乐补货的优势曲线。** 展示专家示范、成功试运行和失败试运行回合。

![图 11](images/figure-11.png)

<a id="A1.SS4"></a>

### A.4 不同数据来源的优势分布

第 [4.1](#S4.SS1) 节使用累积优势为每个回合评分。本节报告这一数值背后的两种分布：各数据来源内部的帧级优势分布，以及不同回合的优势总和如何分离。

图 [12](#A1.F12) 展示各数据来源的帧级 $A_{\mathrm{STEAM}}$ 概率密度。所有任务均呈现一致的趋势。专家示范的优势高度集中在 $+1$ 附近，表明大多数帧对应直接推进任务完成的高质量动作。成功试运行整体偏向较低的正值，反映了较慢或较谨慎的执行过程。失败试运行在零附近或零以下出现明显的密度峰，对应失败后的停滞和进展中断。人工纠正回合的分布较宽，同时涵盖自主阶段缓慢推进时的较低正优势，以及人类接管后立即恢复的较高优势。

图 [13](#A1.F13) 报告各回合的帧级优势总和，也就是表 [1](#S4.T1) 用于聚类的量。成功回合的累积优势相近，失败试运行的优势总和显著偏低，因而清楚地分离出来。值得注意的是，毛巾折叠和薯片结账的累积优势高于可乐补货，在失败回合中尤其明显。原因是失败模式不同。毛巾折叠和薯片结账通常在中、后期阶段失败，能够在早期累积正优势。可乐补货则在初次抓取时就失败，来不及累积优势。因此，优势总和的绝对尺度包含特定任务的信息，不能直接跨任务比较。这就是表 [1](#S4.T1) 只在单个任务内对回合进行聚类的原因。

<a id="A1.F12"></a>

**图 12：** 不同类型数据的帧级 $A_{\mathrm{STEAM}}$ 概率密度。

<a id="A1.F12.sf1"></a>

![图 12a](images/figure-12a.png)

**(a)** 毛巾折叠

<a id="A1.F12.sf2"></a>

![图 12b](images/figure-12b.png)

**(b)** 薯片结账

<a id="A1.F12.sf3"></a>

![图 12c](images/figure-12c.png)

**(c)** 可乐补货

<a id="A1.F12.sf4"></a>

![图 12d](images/figure-12d.png)

**(d)** 餐桌清理

<a id="A1.F13"></a>

**图 13：** 不同类型数据中，每个回合的帧级 $A_{\mathrm{STEAM}}$ 总和。

<a id="A1.F13.sf1"></a>

![图 13a](images/figure-13a.png)

**(a)** 毛巾折叠

<a id="A1.F13.sf2"></a>

![图 13b](images/figure-13b.png)

**(b)** 薯片结账

<a id="A1.F13.sf3"></a>

![图 13c](images/figure-13c.png)

**(c)** 可乐补货

<a id="A1.F13.sf4"></a>

![图 13d](images/figure-13d.png)

**(d)** 餐桌清理

<a id="A1.SS5"></a>

### A.5 实现细节：优势建模与 CFGRL 策略提取

本节展开说明式 [6](#S3.E6) 概述的策略训练步骤，包括 STEAM 学到的帧级优势如何用于无分类器引导强化学习，以及相应的训练和推理过程。

<a id="A1.SS5.SSS0.Px1"></a>

#### CFGRL 训练

在专家数据集上训练完 STEAM 优势预测器后，我们使用固定的前瞻步长 $H$，计算每帧 $f_{k,i}\in\mathcal{D}_{\mathrm{exp}}\cup\mathcal{D}_{\mathrm{nexp}}$ 的优势分数 $A_{\mathrm{STEAM}}(f_{k,i};\Theta)$。这里，$\mathcal{D}_{\mathrm{exp}}$ 表示专家示范数据集，$\mathcal{D}_{\mathrm{nexp}}$ 表示非专家数据集，后者包含自主试运行和人工纠正。然后分别对两组数据设定阈值，将这些连续优势映射为二元最优性标签 $o\in\{0,1\}$。

<a id="A1.E12"></a>

$$
o=\begin{cases}\mathbf{1}\!\left[A_{\mathrm{STEAM}}(f_{k,i};\Theta)\geq\delta^{\mathrm{exp}}\right],&f_{k,i}\in\mathcal{D}_{\mathrm{exp}},\\[2.0pt] \mathbf{1}\!\left[A_{\mathrm{STEAM}}(f_{k,i};\Theta)\geq\delta^{\mathrm{non\text{-}exp}}\right],&f_{k,i}\in\mathcal{D}_{\mathrm{nexp}},\end{cases} \tag{12}
$$

其中，阈值 $\delta^{\mathrm{exp}}$ 和 $\delta^{\mathrm{non\text{-}exp}}$ 分别将 $\mathcal{D}_{\mathrm{exp}}$ 中排名前 $q^{\mathrm{exp}}$ 和 $\mathcal{D}_{\mathrm{nexp}}$ 中排名前 $q^{\mathrm{non\text{-}exp}}$ 的样本标记为最优。

这些二元最优性标签作为流匹配策略 $v_{\phi}(a_{t},t,s,o)$ 的条件，该策略参数化了一个速度场。训练时，我们在时间步 $t$ 上构造含噪动作插值 $a_{t}$。

<a id="A1.E13"></a>

$$
a_{t}=(1-t)a_{0}+ta, \tag{13}
$$

其中，$a$ 是数据集中的目标动作块，$a_{0}\sim\mathcal{N}(0,I)$ 是标准高斯噪声。$t$ 从 $[0,1]$ 上的均匀分布中采样，记为 $t\sim\mathcal{U}[0,1]$。

为实现无分类器引导，我们以概率 $p_{\mathrm{drop}}$ 随机丢弃条件标签 $o$。具体而言，输入的条件标签 $\tilde{o}$ 以概率 $p_{\mathrm{drop}}$ 取 $\tilde{o}=\varnothing$（表示无条件状态），否则取 $\tilde{o}=o$。由此得到以下流匹配目标。

<a id="A1.E14"></a>

$$
\mathcal{L}_{\pi}(\phi)=\mathbb{E}_{(s,a,o)\sim\mathcal{D}_{\mathrm{exp}}\cup\mathcal{D}_{\mathrm{nexp}},\;t\sim\mathcal{U}[0,1],\;a_{0}\sim\mathcal{N}(0,I)}\left[\left\|v_{\phi}(a_{t},t,s,\tilde{o})-(a-a_{0})\right\|^{2}\right], \tag{14}
$$

其中，$s$ 表示策略在当前帧 $f_{k,i}$ 的观测输入。

<a id="A1.SS5.SSS0.Px2"></a>

#### CFGRL 推理

部署时，我们对速度场定义的常微分方程（ODE）积分，生成受引导的动作。在 $t=0$ 从纯高斯噪声 $a_{0}\sim\mathcal{N}(0,I)$ 出发，以固定步长 $\Delta t=1/T$ 进行 $T$ 步欧拉积分。

<a id="A1.E15"></a>

$$
a_{t+\Delta t}=a_{t}+\Delta t\cdot v_{\mathrm{cfg}}(a_{t},t,s), \tag{15}
$$

其中，受引导的速度场 $v_{\mathrm{cfg}}(a_{t},t,s)$ 通过朝高最优性标签（$o=1$）的方向外推得到。

<a id="A1.E16"></a>

$$
v_{\mathrm{cfg}}(a_{t},t,s)=v_{\phi}(a_{t},t,s,\varnothing)+w\Bigl[v_{\phi}(a_{t},t,s,o\!=\!1)-v_{\phi}(a_{t},t,s,\varnothing)\Bigr]. \tag{16}
$$

这里，$w\geq 1$ 是控制最优性偏置强度的引导系数。设定 $w>1$ 会主动引导所生成的动作，使其更接近被 STEAM 判定为能显著推进任务的轨迹。经过 $T$ 个积分步后，得到的终点 $a_{1}$ 会作为目标动作块发送给机器人控制器。

<a id="A1.SS5.SSS0.Px3"></a>

#### 伪代码

下面给出框架的形式化算法流程。具体来说，算法 [1](#alg1) 详述 STEAM 优势预测器集成的自监督训练过程。算法 [2](#alg2) 描述策略学习流程，展示如何将学习到的优势转换为二元最优性标签，以引导无分类器流匹配策略。

<a id="alg1"></a>

**算法 1：** 训练 STEAM

| 行 | 步骤 |
| --- | --- |
|  | **输入：** 专家数据集 $\mathcal{D}_{\mathrm{exp}}$、集成规模 $M$、分箱数 $N$、最大偏移 $k_{\max}$、参考长度 $L_{\max}$、偏移界限 $\tilde{\Delta}_{\max}$ |
|  | **输出：** 训练后的集成 $\Theta=\{\theta_{m}\}_{m=1}^{M}$ |
| 1 | **对** $m=1$ **到** $M$ **执行** |
| 2 | &emsp;使用独立的随机种子初始化 $\theta_{m}$ |
| 3 | &emsp;**重复** |
| 4 | &emsp;&emsp;从 $\mathcal{D}_{\mathrm{exp}}$ 中采样带指令 $\ell$ 的专家回合 $\tau_{k}=(f_{k,1},\ldots,f_{k,L_{\tau_{k}}})$ |
| 5 | &emsp;&emsp;采样偏移 $\Delta\sim\mathrm{Uniform}\{\pm 1,\ldots,\pm k_{\max}\}$ |
| 6 | &emsp;&emsp;采样帧索引 $i\sim\mathrm{Uniform}\{\,i^{\prime}:1\leq i^{\prime}\leq L_{\tau_{k}},\;1\leq i^{\prime}+\Delta\leq L_{\tau_{k}}\,\}$，设定 $j\leftarrow i+\Delta$ |
| 7 | &emsp;&emsp;$\tilde{\Delta}_{\tau_{k}}(i,j)\leftarrow(j-i)\cdot L_{\max}/L_{\tau_{k}}$ $\triangleright$ 式 [2](#S3.E2) |
| 8 | &emsp;&emsp;$y\leftarrow\tilde{\Delta}^{\mathcal{B}}_{\tau_{k}}(i,j)$ $\triangleright$ 对 $\mathrm{clip}(\tilde{\Delta}_{\tau_{k}}(i,j),\,\pm\tilde{\Delta}_{\max})$ 所在的分箱进行独热编码 |
| 9 | &emsp;&emsp;$\mathcal{L}\leftarrow H\!\bigl(y,\;p_{\theta_{m}}(\Delta\mid f_{k,i},f_{k,j},\ell)\bigr)$ $\triangleright$ 式 [3](#S3.E3) |
| 10 | &emsp;&emsp;使用 $\mathcal{L}$ 的梯度更新 $\theta_{m}$ 一步 |
| 11 | &emsp;**直至**收敛 |
| 12 | **结束循环** |
| 13 | **返回** $\Theta=\{\theta_{m}\}_{m=1}^{M}$ |

<a id="alg2"></a>

**算法 2：** 结合 STEAM 的 CFGRL 策略学习

| 行 | 步骤 |
| --- | --- |
|  | **输入：** 训练后的 STEAM 集成 $\Theta=\{\theta_{m}\}_{m=1}^{M}$、专家数据集 $\mathcal{D}_{\mathrm{exp}}$、非专家数据集 $\mathcal{D}_{\mathrm{nexp}}$、策略前瞻步长 $H$、最高优势样本比例 $q^{\mathrm{exp}}$ 和 $q^{\mathrm{non\text{-}exp}}$、条件丢弃概率 $p_{\mathrm{drop}}$ |
|  | **输出：** 训练后的流匹配策略 $v_{\phi}$ |
|  | **阶段 1：使用 STEAM 标注数据** |
| 1 | **对每个** $(s_{t},a_{t},s_{t+H})\in\mathcal{D}_{\mathrm{exp}}\cup\mathcal{D}_{\mathrm{nexp}}$ **执行** |
| 2 | &emsp;$A_{\mathrm{STEAM}}(s_{t},s_{t+H})\leftarrow\displaystyle\min_{m=1,\ldots,M}A(s_{t},s_{t+H};\,\theta_{m})$ $\triangleright$ 式 [4](#S3.E4) 和式 [5](#S3.E5) |
| 3 | **结束循环** |
| 4 | $\delta^{\mathrm{exp}}\leftarrow\text{top-}q^{\mathrm{exp}}\text{ threshold of }\{A_{\mathrm{STEAM}}(s_{t},s_{t+H})\}\text{ over }\mathcal{D}_{\mathrm{exp}}$ |
| 5 | $\delta^{\mathrm{non\text{-}exp}}\leftarrow\text{top-}q^{\mathrm{non\text{-}exp}}\text{ threshold of }\{A_{\mathrm{STEAM}}(s_{t},s_{t+H})\}\text{ over }\mathcal{D}_{\mathrm{nexp}}$ |
| 6 | **对每个** $(s_{t},a_{t},s_{t+H})\in\mathcal{D}_{\mathrm{exp}}\cup\mathcal{D}_{\mathrm{nexp}}$ **执行** |
| 7 | &emsp;**若** $(s_{t},a_{t},s_{t+H})\in\mathcal{D}_{\mathrm{exp}}$ **成立** |
| 8 | &emsp;&emsp;$o_{t}\leftarrow\mathbf{1}\!\left[A_{\mathrm{STEAM}}(s_{t},s_{t+H})\geq\delta^{\mathrm{exp}}\right]$ |
| 9 | &emsp;**否则** |
| 10 | &emsp;&emsp;$o_{t}\leftarrow\mathbf{1}\!\left[A_{\mathrm{STEAM}}(s_{t},s_{t+H})\geq\delta^{\mathrm{non\text{-}exp}}\right]$ |
| 11 | &emsp;**结束条件分支** |
| 12 | **结束循环** |
| 13 | $\mathcal{D}_{o}\leftarrow\{(s_{t},a_{t},o_{t})\}$ $\triangleright$ 式 [12](#A1.E12) |
|  | **阶段 2：训练无分类器引导策略** |
| 14 | 初始化流匹配策略的参数 $\phi$ |
| 15 | **重复** |
| 16 | &emsp;采样 $(s,a,o)\sim\mathcal{D}_{o}$ |
| 17 | &emsp;采样流时间 $t\sim\mathcal{U}[0,1]$ 和噪声 $a_{0}\sim\mathcal{N}(0,I)$ |
| 18 | &emsp;$a_{t}\leftarrow(1-t)\,a_{0}+t\,a$ |
| 19 | &emsp;以概率 $p_{\mathrm{drop}}$ 执行 $\tilde{o}\leftarrow\varnothing$，否则执行 $\tilde{o}\leftarrow o$ |
| 20 | &emsp;$\mathcal{L}_{\pi}\leftarrow\bigl\Vert v_{\phi}(a_{t},t,s,\tilde{o})-(a-a_{0})\bigr\Vert ^{2}$ $\triangleright$ 式 [14](#A1.E14) |
| 21 | &emsp;使用 $\mathcal{L}_{\pi}$ 的梯度更新 $\phi$ 一步 |
| 22 | **直至**收敛 |
| 23 | **返回** $v_{\phi}$ |

<a id="A1.SS5.SSS0.Px4"></a>

#### 超参数

表 [6](#A1.T6) 列出了 STEAM 优势预测器和 CFGRL 策略训练所用的超参数，四项任务共享这些设置。其中值得注意的是前瞻步长 $H$。它规定了衡量进展的时间跨度，需要足够长，才能让场景发生可见的变化。数据以每秒 $20$ 帧记录，默认设置 $H=32$ 对应 $1.6$ 秒。将其减半到 $H=16$（$0.8$ 秒）后，毛巾折叠的成功率从 $92.3\%$ 降至 $80.0\%$，因为在如此短的间隔内，两帧之间的视觉变化太细微，难以反映进展。

<a id="A1.T6"></a>

**表 6：** 四项任务共用的 STEAM 优势预测与 CFGRL 策略优化超参数。

| 超参数 | 取值 |
| --- | --- |
| 最大偏移 | 32 |
| 分箱数 $N$ | 32 |
| 集成规模 $M$ | 3 |
| 优势前瞻步长 $H$ | 32 |
| $\mathcal{D}_{\mathrm{exp}}$ 中排名靠前的比例 $q^{\mathrm{exp}}$ | 0.8（前 80%） |
| $\mathcal{D}_{\mathrm{nexp}}$ 中排名靠前的比例 $q^{\mathrm{non\text{-}exp}}$ | 0.3（前 30%） |
| 条件丢弃概率 $p_{\mathrm{drop}}$ | 0.1 |
| 引导系数 $w$ | 2.5 |
| 学习率 | $5\times 10^{-5}$ |
| 训练步数 | 30,000 |
| 批大小 | 512 |

<a id="A1.SS6"></a>

### A.6 用连续优势加权替代 CFGRL

CFGRL 将 $A_{\mathrm{STEAM}}$ 转换成二元最优性标签，并以此作为策略的条件（式 [12](#A1.E12)）。一种自然的替代方案是保留连续优势，让它直接对模仿损失重新加权。例如，优势加权回归（AWR）([Peng et al., 2019](#bib.bib17)) 给每个状态转移赋予权重 $\exp(A/\beta)$。这种做法以更细的粒度使用同一信号，因此值得检验 CFGRL 的二值化是否丢失了信息。

表 [7](#A1.T7) 在毛巾折叠任务上回答了这个问题。在优势模型、数据集和策略骨干保持固定的条件下，只改变策略提取规则。相比行为克隆，AWR 弥补了很大一部分差距，使成功率从 $33.3\%$ 提高到 $73.3\%$，说明两种提取规则都能利用 STEAM 优势所提供的信息。不过，AWR 仍比 CFGRL 低 $19$ 个百分点。

我们将这一差距归因于优势取值有界。由于按定义 $A_{\mathrm{STEAM}}\in[-1,1]$，$\exp(A/\beta)$ 所覆盖的权重区间较窄，连续加权不足以筛除失败的状态转移。停滞或倒退的帧虽然权重较低，仍会贡献不可忽略的梯度。当这些帧占非专家数据很大比例时，累积影响会很显著。使用分位数阈值可以将这些帧完全排除在最优模式之外。推理时，引导系数 $w$ 决定策略偏向该模式的强度，从而将最优性偏置的强度与优势尺度解耦。这与 RECAP ([Amin et al., 2025](#bib.bib1)) 的发现一致，即以优势为条件的策略提取优于优势加权回归。

<a id="A1.T7"></a>

**表 7：** **毛巾折叠任务上的策略提取规则。** 在 STEAM 优势固定、只改变提取规则时的成功率（%）。

|  | **BC** | **STEAM (AWR)** | STEAM（CFGRL，本文方法） |
| --- | --- | --- | --- |
| 成功率（%） | 33.3 | 73.3 | **92.3** |

<a id="A1.SS7"></a>

### A.7 仅筛选专家数据何时无益：抓取放置案例

STEAM 通过筛除低质量、未推进任务的帧，并侧重最能推进任务的片段来提高策略表现。收益大小取决于数据中有哪些内容可筛除。可用数据既少、质量又高时，筛选会移除监督学习策略原本还能利用的样本，使本已很小的训练集进一步缩小。我们在抓取放置任务上研究这种情况。这是一项在单条 Franka 机械臂上执行的短时程任务，由夹爪在两个盘子之间移动物体。该任务的专家轨迹高度一致，数据集包含 50 条专家示范和 594 个自主试运行回合。任务分为 2 个阶段。

- 第 1 阶段（抓取）：夹爪下降，从左盘抓取目标物体。
- 第 2 阶段（放置）：机械臂转移物体，将其放到右盘的指定位置。

由于回合短得多，我们在该任务中将最大偏移、分箱数 $N$ 和前瞻步长 $H$ 均减半至 16；其他超参数沿用表 [6](#A1.T6)。

图 [14](#A1.F14) 报告了策略表现。四组对比揭示了两种作用。第一，仅用专家示范训练的 STEAM (Exp) 略低于本身已很强的 BC 基线（$63.8\%$）。专家数据集较小（50 条轨迹）且质量已很高，筛选会移除有用的监督信号，导致表现下降。图 [16](#A1.F16) 可直接看出轨迹已接近最优：专家示范的帧级 $A_{\mathrm{STEAM}}$ 高度集中在 $+1$ 附近，几乎没有可筛除的低质量数据。第二，加入自主试运行（STEAM (Full)）后，STEAM 从试运行数据中筛选优质帧，将成功率提升至 $80\%$，超过 BC 和 RECAP。

这一局限适用的情形比小节标题看起来更窄。在本任务中，无法带来收益的是筛选规模小且已很干净的专家数据。采用本文其他实验使用的完整数据构成，即将专家示范与自主试运行和人工纠正结合使用，STEAM 在抓取放置任务上仍比 BC 高 $16$ 个百分点。应特别留意的是几乎没有劣质样本可筛除的数据集。

<a id="A1.F14"></a>

**图 14：** **抓取放置任务上的策略表现。** STEAM (Exp) 仅筛选专家示范，STEAM (Full) 还使用自主试运行。BC 与 STEAM (Exp) 的对比表明，只筛选已很干净的专家数据无法带来收益。RECAP 与 STEAM (Full) 的对比表明，STEAM 能更有效地提取试运行数据中的有用信号。

![图 14](images/figure-14.png)

作为补充，图 [15](#A1.F15) 展示该任务的帧级优势曲线。即使时程大幅缩短，信号仍提供有用信息。专家示范执行流畅、娴熟，优势始终接近 $+1$。成功试运行中，机器人在第 40 至 100 帧多次尝试抓取目标物体（玩具鸭）未果，优势跌至零以下。第 100 帧后抓取成功，优势回升到接近 $+1$。失败试运行中，夹爪接近玩具鸭时（第 0–50 帧）的优势起初较高，但多次抓取失败后便骤降至零以下。

<a id="A1.F15"></a>

**图 15：** **抓取放置的优势曲线。** 展示专家示范、成功试运行和失败试运行回合。

![图 15](images/figure-15.png)

<a id="A1.F16"></a>

**图 16：** **抓取放置任务及其帧级优势密度。** **(a)** 抓取放置是一项较短的两阶段任务（抓住物体并将其放下），因此专家轨迹高度一致。**(b)** 专家示范的帧级 $A_{\mathrm{STEAM}}$ 高度集中在 $+1$ 附近，表明轨迹已接近最优，可筛除的低质量数据很少。这解释了为何在数据量小、质量已很高的情形下，STEAM (Exp) 的表现略低于 BC。

<a id="A1.F16.2"></a>

![图 16a](images/figure-16a.png)

(a) 任务布置

<a id="A1.F16.3"></a>

![图 16b](images/figure-16b.png)

(b) 优势密度
