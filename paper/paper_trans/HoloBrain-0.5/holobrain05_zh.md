# HoloBrain-0.5 技术报告

**Xuewu Lin, Jiahao Wang, Jiawei Li, Mengdi Li, Zhengmao Sun, Yiwei Jin, Hongyu Xie, Zhengyang Feng, Kun Wu, Zihao Chen, Lianzhou Zhang, Lichao Huang, Zhizhong Su<sup>*</sup>**

地平线 HoloBrain 团队

<sup>*</sup> 通讯作者。

我们提出 HoloBrain-0.5，这是一系列面向异构具身操作的视觉-语言-动作（VLA）模型。我们的目标是以机器人状态、运动学结构和经标定的相机观测为输入，在不同具身共享的动作空间中规划运动。在 HoloBrain-0 的基础上，我们引入三项改进。第一，我们标准化每种机器人描述（URDF）中的关节轴、坐标系与工具中心点，并在策略中编码其运动学图。第二，我们发布扩散策略 HoloBrain-0.5-Continuous，以及 HoloBrain-0.5-Discrete。后者使用残差有限标量量化（FSQ）将动作离散化，并以延迟自回归生成所得编码。两者使用同一种三维具身表示，可适配任意运动学配置。第三，我们将预训练规模扩大到超过 10,000 小时，涵盖 15 类具身的真机、仿真和人类操作数据，数据具备经标定的相机几何与规范化的具身表示。

在预训练过程中，离散策略比连续策略收敛更快，在六种闭环仿真设置中的最终平均成功率也更高（56.77% 对比 49.71%）。在七项真机任务中，离散策略无需针对任务进行后训练即可取得 87.76% 的平均进度得分。经过后训练，连续策略在七任务基准（94.52% 对比 86.25%）和包含 11 项任务的双臂基准（79.07% 对比 69.41%）上的平均表现均优于 $\pi_{0.5}$。由离散模型初始化的连续策略还将五项任务从 Piper 零样本迁移至 Piper-X，在没有这些任务的 Piper-X 示范的条件下取得 63.28% 的平均得分。使用目标机器人的示范后，连续策略在单臂 Franka Panda 和移动双臂平台上的平均进度得分分别达到 89.2% 和 92.94%。虽然预训练未包含宇树 Unitree G1 的数据，但利用少量 G1 示范进行后训练后，模型在三项人形机器人任务上的平均进度得分达到 70.24%，而 $\pi_{0.5}$ 为 11.00%。

**代码** [HoloBrain](https://github.com/HorizonRobotics/HoloBrain) | [UniURDF](https://github.com/HorizonRobotics/UniURDF)

**模型** [Hugging Face 上的模型权重](https://huggingface.co/HorizonRobotics/HoloBrain_v0.5)

**项目网页** [horizonrobotics.github.io/robot_lab/holobrain_0_5](https://horizonrobotics.github.io/robot_lab/holobrain_0_5)

**通讯** Zhizhong Su，[zhizhong.su@horizon.auto](mailto:zhizhong.su@horizon.auto)

<a id="sec-1"></a>

## 1 引言

视觉-语言-动作（VLA）模型将视觉观测和语言指令落实为可执行的机器人动作，为通用操作提供了一条可扩展的途径。早期的大规模系统确立了视觉-语言预训练和异构机器人数据的价值 \[[1](#ref-1), [2](#ref-2), [3](#ref-3)\]。近期的模型则改进了动作生成、开放世界泛化和跨具身学习 \[[4](#ref-4), [5](#ref-5), [6](#ref-6), [7](#ref-7), [8](#ref-8), [9](#ref-9)\]。

一个核心难题是，机器人数据集在视觉外观、任务分布、关节数量、运动学结构、相机配置和动作约定上都存在差异。机器人描述中任意选取的坐标系进一步模糊了动作数值与其物理效果之间的关系。HoloBrain-0 通过以关节为中心的架构和显式正向运动学特征解决了其中部分问题 \[[10](#ref-10)\]。HoloBrain-0.5 在这一设计上引入规范化具身表示和两种互补的动作建模方式。整体框架见[图 1](#fig-1)。

<a id="fig-1"></a>

![图 1 — HoloBrain-0.5 概览](images/figure-01.png)

**图 1.** HoloBrain-0.5 概览。共享多模态特征和标准化机器人状态作为条件，可输入连续扩散策略，也可输入带残差 FSQ 分词器解码的离散延迟自回归策略。两者均生成动作轨迹。标准化机器人状态包含具身几何。示意图中的关节坐标系以 $+x$ 沿子连杆方向，以朝外的 $+z$ 为转轴。圆圈中的点表示轴指向纸面外。右侧展示预训练所用的真机、仿真与人类操作数据。机器人几何、噪声、轨迹和编码网格均为示意。

我们引入 URDF 标准化，在策略学习之前消除各具身特有的坐标约定。转动关节重新参数化为绕其局部 $z$ 轴转动，移动关节沿局部 $z$ 轴正向平移，工具中心点（TCP）坐标系沿 $z$ 轴方向朝外。

HoloBrain-0.5 的两种模型变体共用大部分架构。HoloBrain-0.5-Continuous 用扩散对连续动作块建模，HoloBrain-0.5-Discrete 则逐级应用残差有限标量量化（FSQ）\[[11](#ref-11)\]，并使用多维延迟自回归生成。离散形式给出了显式的词元分布，在我们的预训练实验中收敛更快。两种变体均使用覆盖 15 类具身的超过 10,000 小时数据进行预训练。

我们在预训练的中间检查点上使用来自三个仿真器的六种设置跟踪闭环性能。每个模型检查点在六种设置中合计评估 21,430 个回合。我们还评估开箱即用表现、真机后训练、已见过具身之间的零样本任务迁移，以及对形态显著不同的机器人的适应能力。前两个真机基准合计包含 18 项任务，额外的形态适应评估覆盖另外三类具身上的 11 项任务。

我们的主要贡献如下。

- 我们基于标准化 URDF 引入规范化的三维具身表示和共享动作空间。二者都定义在运动学图上，适用于不同的关节集合。
- 我们发布基于这一表示的两种策略。离散策略在预训练中收敛更快，连续策略在后训练后表现更好。
- 在真机试验中，HoloBrain-0.5 的闭环表现超越 HoloBrain-0，并能执行复杂的灵巧操作任务。零样本迁移到目标机器人后，模型取得 63.28% 的平均进度得分。给定目标机器人示范时，模型可适应单臂、人形和移动平台。

<a id="sec-2"></a>

## 2 相关工作

<a id="sec-2-1"></a>

### 2.1 视觉-语言-动作模型

RT-1 和 RT-2 实现了可扩展的视觉-语言条件机器人控制，以及网络规模表示的迁移 \[[1](#ref-1), [2](#ref-2)\]。随后，Open X-Embodiment \[[3](#ref-3)\]、Octo \[[12](#ref-12)\] 和 OpenVLA \[[13](#ref-13)\] 展示了异构多机器人预训练的价值。近期系统将大型视觉-语言骨干与专用动作模块结合。RDT-1B \[[14](#ref-14)\]、$\pi_0$ \[[4](#ref-4)\]、CogACT \[[15](#ref-15)\] 和 GR00T N1 \[[16](#ref-16)\] 采用基于扩散或流的生成方式，$\pi_{0.5}$ \[[5](#ref-5)\] 和 $\pi_{0.7}$ \[[6](#ref-6)\] 则侧重异构数据联合训练与上下文条件。

X-VLA \[[17](#ref-17)\]、LingBot-VLA \[[9](#ref-9)\]、Wall-OSS-0.5 \[[7](#ref-7)\] 和 G0.5 \[[8](#ref-8)\] 探索通过具身提示或学习得到的动作表示实现跨具身扩展。与此同时，RoboMamba \[[18](#ref-18)\]、TinyVLA \[[19](#ref-19)\]、NORA \[[20](#ref-20)\]、SmolVLA \[[21](#ref-21)\] 和 VLA-Adapter \[[22](#ref-22)\] 研究了更高效的 VLA 架构。CEI \[[23](#ref-23)\] 通过在三维空间对齐功能相近的末端执行器的轨迹来迁移示范。HoloBrain-0.5 标准化关节轴、坐标系和末端执行器约定，使不同机器人的示范可以共享动作表示。

<a id="sec-2-2"></a>

### 2.2 动作空间建模

动作空间的设计决定策略如何表示时间结构和多模态性。连续策略使用直接预测的动作块 \[[24](#ref-24)\]，或使用扩散、流匹配等生成目标 \[[25](#ref-25), [14](#ref-14), [4](#ref-4), [15](#ref-15), [16](#ref-16)\]。离散策略对动作进行量化并预测词元序列。OpenVLA \[[13](#ref-13)\] 使用离散化动作词元，FAST \[[26](#ref-26)\] 在频域压缩动作块，SpatialVLA \[[27](#ref-27)\] 和 G0.5 \[[8](#ref-8)\] 则引入感知空间或具身的分词方法。FSQ \[[11](#ref-11)\] 提供了一种无需码本即可构建紧凑离散表示的方法。VQ-BeT \[[28](#ref-28)\] 通过残差向量量化学习分层离散动作编码。

HoloBrain-0.5 的两种变体都用同一种规范化三维关节图表示具身，并将动作表示为关节图的时序序列。该图对机器人状态和动作提供完整的运动学表示，使二者与经标定的视觉观测处在同一个三维坐标系中。连续变体使用扩散对这些序列建模。离散变体使用残差 FSQ 从轨迹中学习动作先验的离散表示，再通过延迟自回归预测所得编码。

<a id="sec-3"></a>

## 3 方法

HoloBrain-0.5 保留 HoloBrain-0 以关节为中心的策略接口，同时改进具身表示和动作解码器。在控制步 $h$，策略接收语言指令 $\boldsymbol\tau$、同步相机观测 $\mathcal I_h=\{I_h^{(m)}\}_{m=1}^M$、数值形式的机器人状态 $\mathbf{s}_h$、标准化 URDF $\mathcal U$ 以及相机标定参数 $\mathcal C=\{K_m,T_{BC_m}\}_{m=1}^M$，其中 $K_m$ 和 $T_{BC_m}$ 分别表示第 $m$ 台相机的内参矩阵与相对于机器人基座的外参变换。策略按下式预测未来动作块 $\mathbf{A}_{h:h+H}$。

<a id="eq-1"></a>

$$
\mathbf{A}_{h:h+H} \sim \pi_\theta(\cdot \mid\mathcal I_h,\boldsymbol\tau,\mathbf{s}_h,\mathcal U,\mathcal C).
\tag{1}
$$

HoloBrain 在常规 VLA 接口上显式加入具身描述与经标定的相机几何。URDF 被转换为用于动作建模的规范化关节图，相机标定则将视觉观测与机器人基座坐标系对齐。[第 3.1](#sec-3-1) 节介绍这一标准化过程，[第 3.2–3.4 节](#sec-3-2)依次介绍连续解码器、离散解码器以及预训练与标定流程。

<a id="sec-3-1"></a>

### 3.1 URDF 标准化

HoloBrain 从裁剪后的 URDF 构建具身表示。模型在保留的运动学树上计算正向运动学（FK）损失，使用所选连杆的 6 自由度位姿构建以关节为中心的动作空间，并对这些连杆之间的图跳距进行嵌入 \[[10](#ref-10)\]。因此，URDF 的坐标系约定直接进入学习所得表示。源 URDF 可能为物理上等价的关节指定不同的局部轴，而手动选定的代表性连杆可能偏离对应的关节原点。我们以关节为中心，采用统一约定来标准化每种具身，如[图 2](#fig-2) 所示。

<a id="fig-2"></a>

![图 2 — 关节与 TCP 坐标系标准化](images/figure-02.png)

**图 2.** 关节和 TCP 坐标系的标准化。(a) 关节的源右手坐标系经过重新定向，运动轴从局部 $x$ 轴变为局部 $z$ 轴。补偿附接变换可保留物理几何与关节轨迹。虚线几何表示第二种构型。(b) 示意数据集的左手 TCP 坐标系转换为右手坐标系，$+z$ 朝外。手性转换与 (a) 中的正旋转是两个独立的操作。TCP 原点是标出的两个指尖中心的中点。红、绿、蓝分别表示 $x$、$y$、$z$ 轴。源约定与几何仅供示意，腕部滚转角按具身设定。

我们规范化每个受驱动关节，并以每个所选关节的直接子连杆作为其位姿锚点。对关节 $j$，令 $P_j$ 和 $C_j$ 分别为其父连杆和直接子连杆，$q_j$ 为关节值，$\mathbf{a}_j$ 为原始单位运动轴。记 $T_{AB}$ 为从坐标系 $B$ 到坐标系 $A$ 的变换，$T_{o,j}=T_{P_j C_j}(0)\in SE(3)$ 表示关节原点。我们选择满足 $S_j\hat{\mathbf z}=\mathbf a_j$ 的正旋转 $S_j\in SO(3)$，其中 $\hat{\mathbf z}=[0,0,1]^\top$。然后在关节原点变换后复合旋转 $S_j$，并用 $\hat{\mathbf z}$ 替换原轴。这样可以保留原点的平移分量，并将转动关节和连续关节的运动表示为绕局部 $z$ 轴正向的转动，将移动关节的运动表示为沿该轴正向的平移。轴对齐并不约束绕 $z$ 轴的滚转角，因此我们用手动指定的 `rot_z` 统一腕部坐标系的滚转角。

[图 3](#fig-3) 展示同一种动作表示如何应用于一台单臂机器人、两台双臂机器人和一台人形机器人。每个面板都将相机投影与机器人基座坐标系中的同一个图配对显示。尽管节点数量和相机布局各异，关节位姿在不同视图和具身中有相同的几何含义。[附录 C](#sec-c) 给出了更多实例，包括带移动底座的接口与仅使用 TCP 的接口。

<a id="fig-3"></a>

![图 3 — 四种机器人的规范化关节图](images/figure-03.png)

**图 3.** 四种机器人的规范化关节图。各面板左侧显示物理节点到可用相机视图的投影，右侧显示以机器人基座坐标系表达的节点。

上述坐标系改写改变了模型所见的 $C_j$ 朝向，同时保留机器人的物理行为。令 $\widetilde S_j\in SE(3)$ 为 $S_j$ 的齐次扩展，$\mathcal M(\mathbf u,q)$ 表示绕轴 $\mathbf u$ 的转动或沿该轴的平移。改写与补偿如下。

<a id="eq-2"></a>

$$
\begin{aligned}
\mathcal{M}(\mathbf{a}_j,q_j) &= \widetilde{S}_j\mathcal{M}(\hat{\mathbf{z}},q_j)\widetilde{S}_j^{-1},\\
T'_{o,j} &= T_{o,j}\widetilde{S}_j,\qquad T'_{C_jX} = \widetilde{S}_j^{-1}T_{C_jX},
\end{aligned}
\tag{2}
$$

其中，$X$ 表示子连杆局部的视觉、碰撞、惯性或后续关节坐标系。由此得到 $T'_{P_jC_j}(q_j)=T_{P_jC_j}(q_j)\widetilde S_j$，并且

<a id="eq-3"></a>

$$
T'_{P_jX}(q_j)=T'_{P_jC_j}(q_j)T'_{C_jX}=T_{P_jC_j}(q_j)T_{C_jX}=T_{P_jX}(q_j).
\tag{3}
$$

这样，子连杆坐标系获得所需的规范朝向，而对任意 $q_j$，附接几何、惯性坐标系和下游运动学仍保持各自的原始位姿。已有的关节轨迹因此仍然有效。如果某相机的外参以重新定向过的连杆为参考，我们就加入一个固定的兼容坐标系，以恢复原先的参考坐标系。

最后，我们对末端执行器坐标系进行标准化，并将图裁剪至模型相关部分。每种具身只需定义一次朝外的 TCP $+z$ 轴和腕部滚转角 `rot_z`，之后适用于全部轨迹。我们保留所选关节的子连杆、声明的 TCP、夹爪和相机参考连杆，以及它们至根节点的路径。删除其他分支时，保留的变换不受影响。HoloBrain 基于裁剪后的 URDF 计算 FK，以所选子连杆的位姿作为 6 自由度动作表示，并嵌入它们之间的跳距。

我们对全部 15 类具身应用这一过程。对于每份标准化 URDF，我们分别在零位构型和两种确定的非零构型下，对照原始描述比较共有连杆的位置及视觉几何的位姿，确保检查覆盖关节运动与静止位姿。这个过程消除了任意的坐标系约定，同时保留原始轨迹的物理语义。

<a id="sec-3-2"></a>

### 3.2 HoloBrain-0.5 连续变体

连续变体沿用 HoloBrain-0 \[[10](#ref-10)\] 以关节为中心的编码器-解码器设计和扩散目标。除非另有说明，输入表示、正向运动学条件、动作参数化、扩散训练目标和推理流程均保持不变。本节介绍 HoloBrain-0.5 的架构改动。

**骨干与模型容量。** 我们用 Qwen3.5-2B \[[30](#ref-30)\] 替换 Qwen2.5-VL-3B 骨干 \[[29](#ref-29)\]，并增加动作解码器的容量。具体而言，解码器从 6 层增至 10 层，嵌入维度从 256 增至 384。

**并行多模态注意力。** HoloBrain-0 依次计算图像交叉注意力、文本交叉注意力、时间-关节自注意力。我们发现，这个顺序可能使解码器偏向最后处理的模态。具体来说，把时间-关节自注意力放到最后，会促使策略过度依赖本体感知，对视觉观测的响应变弱。因此，HoloBrain-0.5 并行计算三个注意力分支，再通过依赖查询的路由机制组合它们，如[图 4](#fig-4) 所示。

这种并行设计让各分支保有各自模态特有的位置结构。

令 $\mathbf{x}$ 表示动作查询特征，$\mathbf{C}_v$ 和 $\mathbf{C}_t$ 分别表示图像与语言特征。我们使用三个独立参数化的注意力模块，其输出可写为

<a id="eq-4"></a>

$$
\begin{aligned}
\mathbf{x}_v &= \operatorname{Attn}_v(\mathbf{x},\mathbf{C}_v^{\mathrm{3D}}),\\
\mathbf{x}_t &= \operatorname{Attn}_t\bigl(\mathbf{x},\operatorname{RoPE}_{\mathrm{1D}}(\mathbf{C}_t)\bigr),\\
\mathbf{x}_s &= \operatorname{Attn}_s\bigl(\operatorname{JointRelative}(\operatorname{RoPE}(\mathbf{x}))\bigr),
\end{aligned}
\tag{4}
$$

其中，$\mathbf{C}_v^{\mathrm{3D}}$ 表示带有三维绝对位置编码的图像特征，$\operatorname{RoPE}_{\mathrm{1D}}$ 表示用于语言特征的一维旋转位置编码 \[[31](#ref-31)\]，$\operatorname{JointRelative}(\operatorname{RoPE}(\mathbf{x}))$ 表示时间-关节分支中结合关节相对位置编码的时序旋转位置编码。为简洁起见，此处省略各注意力模块内部的查询、键、值投影和残差连接。

三个分支的输出由依赖查询的路由器组合。路由器预测各模态的权重，最终输出是分支输出的加权和。

<a id="eq-5"></a>

$$
\boldsymbol{\alpha}=\operatorname{softmax}\!\left(\frac{\operatorname{Router}(\mathbf{x})}{\tau}\right),\qquad
\mathbf{x}_{\mathrm{out}}=\alpha_v\mathbf{x}_v+\alpha_t\mathbf{x}_t+\alpha_s\mathbf{x}_s,
\tag{5}
$$

其中 $\boldsymbol{\alpha}=(\alpha_v,\alpha_t,\alpha_s)$，$\tau$ 是路由温度。实现中，各注意力头的路由权重独立预测。此处省略注意力头索引，以便阅读。

<a id="fig-4"></a>

![图 4 — 并行多模态注意力](images/figure-04.png)

**图 4.** HoloBrain-0.5 动作解码器中的并行多模态注意力。图像、文本和时间-关节特征分别由独立参数化的注意力分支处理，再由依赖查询和注意力头的路由器进行加权求和。

**从任务级关键帧选取参考图像。** 预训练时，我们随机为部分训练样本提供参考图像。许多任务仅凭文本指令无法完整说明任务目标、相关场景配置或期望的执行过程。因此，模型获得的条件信息可能不足以学习预期的视觉到动作映射。为提供信息更丰富的任务条件并支持上下文学习，我们对部分任务标注任务级关键帧。预训练时随机采样一组关键帧，将对应的图像作为参考图像。示例见[图 5](#fig-5)。

<a id="fig-5"></a>

![图 5 — 任务级参考图像](images/figure-05.png)

**图 5.** 从任务级关键帧采样的参考图像。(a，上方) 制作咖啡：将杯子放到指定位置，取出奶泡胶囊，按下按钮并等待完成。(b，左下) 将所有物体放到各自的指定位置，任务结束。(c，右下) 泡茶：倒水，拿起茶包并放进杯中。

**改进的关节相对位置编码。** 关节自注意力依赖一个关节相对位置矩阵，其各项衡量关节对之间的运动学距离。HoloBrain-0 中，各项为运动学图上的跳数。同一机械臂内相邻关节相距一跳，双臂机器人的两条臂在各自基座处由一条长度为一跳的边相连。因此，即使两个末端执行器的动作可能高度相关，它们之间的距离仍接近两条运动链长度之和。HoloBrain-0.5 用一条长度为一跳的边连接两条臂的末端，使任意跨臂距离变为从一个关节到本臂末端、穿过这条边、再到另一关节的最短路径，同时保留臂内运动学拓扑。原始矩阵与修改后矩阵的对比见[图 6](#fig-6)。

<a id="fig-6"></a>

![图 6 — 关节相对距离矩阵](images/figure-06.png)

**图 6.** 以双臂具身为例说明关节相对位置编码。矩阵各项表示两条各含三个关节的运动链上的最短路径跳数，臂内边长度为一跳。(a) 虚线表示 HoloBrain-0.5 中连接 $j_2$ 和 $j_5$ 的边。HoloBrain-0 (b) 以一跳连接 $j_0$ 和 $j_3$，HoloBrain-0.5 (c) 用一跳的 $j_2$–$j_5$ 边替换该边。远端关节之间的距离由五跳变为一跳，臂内距离保持不变。

<a id="sec-3-3"></a>

### 3.3 HoloBrain-0.5 离散变体

HoloBrain-0.5-Discrete 沿用连续变体的规范化关节中心表示和多模态条件接口，以类别预测取代直接动作生成。训练分为两个阶段。首先，学习一个感知具身形态的动作分词器，将连续轨迹压缩为离散编码，并在没有图像或语言输入的情况下进行重建。然后，冻结分词器，训练 VLA 策略根据视觉观测、语言指令和本体感知状态来预测这些编码。由于分词器参数共享、编码索引来自固定的符号表，即使各具身中建模的关节或连杆数量不同，它们的轨迹也能映射到同一个类别输出空间。

**虚拟关节。** 令 $\mathbf A\in\mathbb R^{H\times J\times d}$ 为未来动作轨迹，其中 $H$ 为预测时域，$J$ 为所表示的节点数，取决于具体具身。每个节点提供 $d$ 个通道，对应一个关节或夹爪标量及其连杆位姿。轨迹被划分为 $T$ 个互不重叠的时间片段。为利用轨迹的图结构进行汇总，我们引入称为虚拟关节的隐式聚合节点，并将其放在运动学图上（[图 7](#fig-7)）。对于包含 $n_c$ 个已声明连杆和指部条目的运动链 $c$，我们分配的虚拟关节数为

<a id="eq-6"></a>

$$
V_c=\lfloor n_c/\rho\rfloor+1,\qquad V=\sum_c V_c,
\tag{6}
$$

其中 $\rho$ 控制压缩程度。各具身分配的节点数可不同，所有分词器参数均共享。虚拟关节的位置以最小化真实关节到其最近虚拟关节的最大距离为目标（[附录 A.1](#sec-a-1)）。每个虚拟关节在图中的位置决定它到真实节点和其他虚拟关节的距离。将这些距离加入真实节点之间的跳距矩阵（[图 6](#fig-6)），得到增广矩阵 $\Delta\in\mathbb R^{(J+V)\times(J+V)}$，作为分词器注意力的条件。

**图聚合与离散化。** 将真实节点轨迹的每个时间片段嵌入为一个特征。我们追加 $V$ 个虚拟节点，所有虚拟节点均用同一个可学习向量初始化，并使用基于增广距离 $\Delta$ 的图注意力处理 $J+V$ 条节点流。注意力机制沿用 HoloBrain-0 \[[10](#ref-10)\]。正弦嵌入和多层感知机（MLP）将每个距离 $\Delta_{ij}$ 映射为逐通道门控，调节查询与键之间的交互，时间旋转编码则引入时间依赖。我们保留虚拟节点特征 $\mathbf H\in\mathbb R^{V\times T\times C}$ 作为压缩瓶颈，其中 $C$ 为特征宽度。

<a id="fig-7"></a>

![图 7 — 虚拟关节与动作分词器](images/figure-07.png)

**图 7.** 虚拟关节设计与动作分词。(a) 虚拟节点共享一个学习得到的初始表示，并根据各自在运动学图中的位置获得相对于图的身份标识。(b) 编码器联合处理真实节点和虚拟节点，并保留虚拟节点特征。残差 FSQ 生成由虚拟关节 $v$、时间片段 $t$ 和残差阶段 $q$ 索引的编码网格。以状态为条件进行解码和还原，从而重建动作轨迹。不同具身的节点数可以不同，网络参数共享。轨迹与网格尺寸仅供示意，实现设置见[附录 A.4](#sec-a-4)。

对每个瓶颈特征 $\mathbf H_{vt}$，我们分 $Q$ 个残差阶段应用有限标量量化 \[[11](#ref-11)\]。第一级量化特征本身，后续各级以逐级减小的尺度量化剩余残差。$Q$ 个阶段输出的索引构成编码网格 $\mathbf Z\in\{0,\ldots,K-1\}^{V\times T\times Q}$，其索引分别是虚拟关节 $v$、时间片段 $t$ 和残差阶段 $q=0,\ldots,Q-1$，其中 $K$ 为每个阶段的索引数。[附录 A.2](#sec-a-2) 详述量化配置和实现。

**重建。** 用当前本体感知状态初始化真实节点查询，再由这些查询对量化后的虚拟节点特征执行注意力。解码器将 $T$ 个片段上采样至 $H$ 帧，并预测关节值和连杆位姿相对于当前状态的变化。将这些变化施加于当前状态，即可恢复绝对关节轨迹和绝对连杆位姿轨迹。夹爪开度直接预测为绝对值。对每一个残差前缀进行训练，有助于前几级形成粗略重建、后续各级逐步细化。设 $\widehat{\mathbf A}^{(r)}$ 为使用前 $r$ 级重建的轨迹。分词器训练最小化

<a id="eq-7"></a>

$$
\mathcal{L}_{\mathrm{tok}}=\sum_{r=1}^{Q}\lambda_r\,\mathcal{L}_{\mathrm{rec}}\bigl(\widehat{\mathbf{A}}^{(r)},\mathbf{A}\bigr),
\tag{7}
$$

其中 $\lambda_r$ 为 $r$ 级前缀重建损失的权重，$\mathcal L_{\mathrm{rec}}$ 比较关节标量、位置和旋转。在运动学信息可用时，还包括正向运动学监督与位姿一致性项（[附录 A.3](#sec-a-3)）。[图 7](#fig-7)(b) 概述了分词器的结构。

**编码／提示延迟自回归。** 分词器用多个虚拟关节、时间片段和残差阶段的编码表示每个动作块。逐个生成全部编码可以保留所有依赖关系，但需要依次执行 $VTQ$ 次策略计算。一次性预测所有编码可以省去这项顺序开销，却无法以同一动作块内其他位置已采样的编码值为条件。我们遵循文献 \[[32](#ref-32)\] 的延迟码本原理，按组同时预测编码，并以允许使用的较早预测为上下文（[图 8](#fig-8)）。

每个单元 $i=(v,t,q)$ 在 Transformer 序列中占据两个位置：携带其数值 $Z_i$ 的编码位置，以及用于预测该值的提示位置。初始特征为 $\mathbf h_i^{\mathrm{code},0}=e(Z_i)+e_q^{\mathrm{code}}$ 和 $\mathbf h_i^{\mathrm{cue},0}=e_q^{\mathrm{cue}}$。其中 $e$ 是对编码值进行查表的可学习嵌入，$e_q^{\mathrm{code}},e_q^{\mathrm{cue}}$ 是残差阶段 $q$ 对应的可学习嵌入。时间旋转编码标识片段，图距离标识虚拟关节与其他节点的关系。每个提示的输出特征给出 $p_{\theta,i}=\operatorname{softmax}(f_q(\mathbf h_i^{\mathrm{cue}}))$，其中 $f_q$ 是残差阶段 $q$ 的分类头，由所有虚拟关节和片段共享。

<a id="fig-8"></a>

![图 8 — 编码／提示延迟生成与掩码](images/figure-08.png)

**图 8.** 编码／提示延迟生成。(a) 维度满足 $V,T,Q\geq 3$ 且 $\delta=t+v+q$ 的网格在第 2 轮的快照。四个已知编码用圆形表示（第 0–1 轮），六个预测提示用三角形表示（第 2 轮）。各提示使用其残差阶段对应的分类头 $f_q$，该分类头在虚拟关节与时间片段间共享。(b) 这些位置之间的可见性。行是发起查询的位置，列是作为键的位置。青绿色允许注意，蓝色表示对自身的注意，灰色表示禁止。位置 1–4 携带编码，5–10 是目标值尚不可用的提示。[图 9](#fig-9) 将该掩码分解。

我们沿编码网格的对角线推进。虚拟关节、时间片段和残差阶段的索引之和相同的单元一起预测，每条这样的对角线定义一个延迟步。采用从零开始的索引，为每个单元分配延迟 $\delta_i$，将在第 $\ell$ 步预测的单元归入 $\mathcal G_\ell$。单向掩码 $B$ 进一步禁止使用更晚时间或更细残差阶段的位置作为条件，即使这些位置的延迟更小。

<a id="eq-8"></a>

$$
\delta_i=t+v+q,\qquad \mathcal G_\ell=\{i:\delta_i=\ell\},\qquad B(i,j)=\mathbf{1}[t'\le t]\,\mathbf{1}[q'\le q],
\tag{8}
$$

其中 $j=(v',t',q')$ 为键单元。令 $\mathcal P(i)=\{j:\delta_j<\delta_i,\ B(i,j)=1\}$ 表示允许读取的较早编码位置。给定多模态上下文 $\mathbf c=(o_h,i_h,s_h)$，其中包含控制步 $h$ 的观测、指令和当前本体感知状态，策略可分解为

<a id="eq-9"></a>

$$
p_\theta(\mathbf{Z}\mid\mathbf{c})=\prod_\ell\prod_{i\in \mathcal G_\ell}p_\theta\bigl(Z_i\mid \mathbf Z_{\mathcal P(i)},\mathbf{c}\bigr).
\tag{9}
$$

位置 $i$ 上的每个编码或提示可以读取 $\mathcal P(i)$ 和自身。提示还可以在 $B$ 允许时读取同一步的其他提示。

[图 9](#fig-9) 将[图 8](#fig-8)(b) 中第 2 轮的可见性分解为角色与延迟、时间、残差阶段三个部分。因此，此调度可在 $T+V+Q-2$ 轮内生成 $VTQ$ 个编码，同时保留时间片段、虚拟关节摘要和残差量化阶段之间的因果依赖。

<a id="fig-9"></a>

![图 9 — 可见性掩码分解](images/figure-09.png)

**图 9.** [图 8](#fig-8)(b) 中可见性掩码的分解。行对应查询、列对应键，位置次序相同。$R$ 应用编码／提示的角色及延迟规则，包含对自身的注意。$T$ 允许时间满足 $t'\le t$ 的键，$S$ 允许残差阶段满足 $q'\le q$ 的键。三者取交集，得到最终可见性 $M$。

冻结分词器后，在真实编码网格上使用交叉熵训练动作专家模块（[附录 A.3](#sec-a-3)）。

<a id="eq-10"></a>

$$
\mathcal{L}_{\mathrm{AR}}=-\sum_i\log p_\theta\bigl(Z_i\mid \mathbf Z_{\mathcal P(i)},\mathbf{c}\bigr).
\tag{10}
$$

推理时，提示根据此前各轮采样得到的编码来预测本轮编码。完整编码网格通过残差 FSQ 映射回量化特征，然后由以当前状态为条件的分词器解码器重建连续动作块。

<a id="sec-3-4"></a>

### 3.4 数据构成与标定

与 HoloBrain-0 相比，我们将预训练语料从约 3,500 小时扩大到 10,006.5 小时，并将具身覆盖从 7 类增加到 15 类。语料包括 5,704.3 小时真机数据、3,470.3 小时仿真数据和 831.9 小时人类操作数据。[图 10](#fig-10) 和[表 1](#tab-1) 总结了其构成。

<a id="fig-10"></a>

![图 10 — 预训练语料构成](images/figure-10.png)

**图 10.** HoloBrain-0.5 预训练语料的构成。左图显示真机、仿真和人类操作数据各自贡献的时长，右图按具身类别细分同一语料。

<a id="tab-1"></a>

**表 1.** 按数据集系列统计的 HoloBrain-0.5 预训练数据。FPS 为有效帧率，四舍五入至整数。各系列时长和总时长分别四舍五入至整小时。

| 数据类型 | 数据集名称 | 具身类型 | FPS | 时长（小时） |
| --- | --- | --- | --- | --- |
| 真实机器人 | 地平线数据集 | 双臂 Piper / 双臂 Piper X | 30 | 1,653 |
| 真实机器人 | ABC-130K [34](#ref-34) | YAM | 30 | 2,801 |
| 真实机器人 | AgiBot [35](#ref-35) | AgiBot G1&G2 | 30 | 564 |
| 真实机器人 | DROID [36](#ref-36) | Franka Panda | 14 | 265 |
| 真实机器人 | RH20T [37](#ref-37) | Flexiv / Franka Panda / KUKA iiwa / UR5 | 10 | 89 |
| 真实机器人 | Table30 [38](#ref-38) | 双臂 Piper / ARX5 / DOS-W1 / UR5 | 28 | 331 |
| 仿真 | Genie Sim 3.0 [39](#ref-39) | AgiBot G1&G2 | 30 | 26 |
| 仿真 | BEHAVIOR-1K [40](#ref-40) | R1 Pro | 30 | 594 |
| 仿真 | Isaac Pick-Place | Franka Panda / 双臂 Piper X | 30 | 1 |
| 仿真 | LIBERO [41](#ref-41) | Franka Panda | 20 | 4 |
| 仿真 | RoboCasa [42](#ref-42) | Franka Panda | 20 | 1,495 |
| 仿真 | RoboDojo [43](#ref-43) | 双臂 ARX5 | 25 | 21 |
| 仿真 | RoboTwin [44](#ref-44), [45](#ref-45) | 双臂 ARX5 / 双臂 Franka Panda / 双臂 Piper / 双臂 UR5 | 17 | 170 |
| 仿真 | InternData-A1 [46](#ref-46) | 双臂 Piper / 双臂 ARX5 | 30 | 1,159 |
| 人类 | EgoDex [47](#ref-47) | 人手 | 30 | 832 |
| 总计 |  |  | – | 10,007 |

语料的一个关键特点是具有一致的三维几何元数据。机器人轨迹包含机器人与所有相机之间的变换，以及标准化的 URDF 描述。对于人类操作轨迹，我们利用跟踪到的三维手部关节构建抽象夹爪，并按机器人夹爪所用的同一约定定义其位姿方向。这个过程将机器人数据和人手数据纳入一致的三维动作表示。对于缺少可靠相机标定的开源数据集，我们先人工标注对应点，再通过光束法平差恢复缺失的参数 \[[33](#ref-33)\]。

标注人员在不同帧及相机视图中标记同一物理地标。给定人工初始化的相机参数，通过多视图三角化初始化相应的三维地标。随后，通过最小化重投影误差，联合优化相机内参、相机位姿和地标位置。

<a id="eq-11"></a>

$$
\min_{\{\boldsymbol{\theta}_c,\mathbf{T}_c,\mathbf{X}_k\}}\sum_{c,k}\left\|\mathbf{u}_{c,k}-\pi(\boldsymbol{\theta}_c,\mathbf{T}_c,\mathbf{X}_k)\right\|_2^2,
\tag{11}
$$

其中 $\mathbf u_{c,k}$ 是地标 $k$ 在相机 $c$ 图像上的标注位置，$\mathbf X_k$ 是该地标的三维位置，$\boldsymbol\theta_c$ 和 $\mathbf T_c$ 分别表示相机内参和外参，$\pi(\cdot)$ 是投影函数。固定一台已标定相机的坐标系或机器人坐标系，以消除规范自由度的不确定性。然后根据已知几何约束，将优化后的相机系统与机器人坐标系对齐。所有结果在纳入训练语料前，均人工检查其多视图重投影。

<a id="sec-4"></a>

## 4 实验

我们跟踪整个预训练过程中的闭环表现，并分别在针对任务进行后训练之前和之后评估所得策略。真机评估覆盖五类具身：Piper、Piper-X、单臂 Franka Panda、移动双臂平台和宇树 Unitree G1 人形机器人。我们考察两种跨具身评估情形，一种是在没有目标机器人执行目标任务的示范时进行迁移，另一种是利用目标具身提供的少量示范进行适应。

<a id="sec-4-1"></a>

### 4.1 预训练模型的闭环表现

我们在六种仿真设置下用 21,430 个回合评估每个预训练检查点。设置包括 RoboTwin 的三个 50 任务设置（干净场景、随机化场景和 UR5-WSG）\[[45](#ref-45)\]，以及 LIBERO \[[41](#ref-41)\]、LIBERO-Plus \[[48](#ref-48)\] 和 RoboCasa \[[42](#ref-42)\]。[图 11](#fig-11) 报告六种设置各自成功率的无权平均值。

预训练结束后，HoloBrain-0.5-Continuous 的平均仿真成功率为 49.71%，HoloBrain-0.5-Discrete 达到 56.77%。离散变体在训练 50,000 步时达到 47.34%，且在图示各检查点均高于连续变体曲线。

我们还训练了另一种连续变体，其共享组件使用 HoloBrain-0.5-Discrete 的参数初始化，并以扩散头替换后者的离散动作头。记该模型为 HoloBrain-0.5-Continuous（D-Init.）。这一变体在图示各检查点的成功率均高于连续基线，表明离散动作预训练可以为连续动作生成提供有效的初始化。

除基于仿真的评估外，我们还对三个预训练模型进行了开箱即用的真机实验。相应结果见[表 2](#tab-2)。

<a id="fig-11"></a>

![图 11 — 闭环仿真结果](images/figure-11.png)

**图 11.** 整个预训练过程中的闭环仿真表现。每个模型检查点在三个仿真器的六种设置下评估，总计 21,430 个回合。图中指标为六种设置各自成功率的无权平均值。

<a id="tab-2"></a>

**表 2.** 真机开箱即用与后训练表现，以进度得分（%）衡量。上方各行是未经任务专属后训练的预训练模型。带 ✓ 的行是经过任务专属后训练的模型。粗体表示各训练设置中的最佳结果，含并列。H-0.5-Cont. 和 H-0.5-Disc. 分别指 HoloBrain-0.5-Continuous 与 HoloBrain-0.5-Discrete，D-Init. 表示由 HoloBrain-0.5-Discrete 初始化。

| 后训练 | 模型 | 摆放鞋子 | 折叠毛巾 | 堆叠三个积木块 | 将瓶子放入垃圾桶 |
| --- | --- | --- | --- | --- | --- |
|  | H-0.5-Cont. | 91.00 | 63.20 | 64.44 | **91.67** |
|  | H-0.5-Disc. | **96.50** | **81.60** | **82.22** | 84.76 |
|  | H-0.5-Cont. (D-Init.) | 91.60 | 76.30 | 72.22 | 86.90 |
| ✓ | $\pi_0$ | 75.48 | 61.58 | 70.00 | 55.24 |
| ✓ | $\pi_{0.5}$ | 84.19 | 61.58 | 80.00 | 94.29 |
| ✓ | HoloBrain-0 | 93.23 | 84.74 | 83.33 | 95.24 |
| ✓ | H-0.5-Cont. | **98.40** | **97.40** | **100.00** | **100.00** |
| ✓ | H-0.5-Disc. | 95.50 | 71.10 | 57.78 | 97.62 |
| ✓ | H-0.5-Cont. (D-Init.) | **98.40** | 89.50 | **100.00** | **100.00** |

| 后训练 | 模型 | 摆放空杯 | 放入槽内 | 堆叠三个碗 | 平均 |
| --- | --- | --- | --- | --- | --- |
|  | H-0.5-Cont. | 73.50 | 77.33 | 96.44 | 79.65 |
|  | H-0.5-Disc. | **91.00** | 80.89 | **97.33** | **87.76** |
|  | H-0.5-Cont. (D-Init.) | 77.00 | **85.78** | 95.56 | 83.62 |
| ✓ | $\pi_0$ | 48.50 | 68.00 | 97.78 | 68.08 |
| ✓ | $\pi_{0.5}$ | **99.50** | 84.22 | **100.00** | 86.25 |
| ✓ | HoloBrain-0 | 78.50 | 62.22 | **100.00** | 85.32 |
| ✓ | H-0.5-Cont. | 90.50 | 78.44 | 96.89 | **94.52** |
| ✓ | H-0.5-Disc. | 37.50 | 30.44 | 98.22 | 69.74 |
| ✓ | H-0.5-Cont. (D-Init.) | 60.50 | **85.78** | 99.56 | 90.53 |

<a id="sec-4-2"></a>

### 4.2 后训练表现

我们在数据规模和任务多样性各不相同的两种设置下评估 HoloBrain-0.5 的后训练表现。

第一种设置中，我们在同一具身上对七项真机任务进行后训练，每项任务提供 200 条示范轨迹。这一受控设置评估数据预算有限时的适应能力。如[表 2](#tab-2) 所示，后训练后 HoloBrain-0.5-Continuous 的平均进度得分为 94.52%，分别高出 $\pi_{0.5}$ 和 HoloBrain-0 8.27 和 9.20 个百分点。

在相同的少样本微调设置下，HoloBrain-0.5-Discrete 的平均进度得分从 87.76% 下降至 69.74%。因此，当前离散模型不适合少样本后训练。我们将在后续工作中研究这一性能下降。

第二种设置及下文的迁移和适应实验采用由离散模型初始化的连续策略（D-Init.）。我们使用 Piper 和 Piper-X 两类双臂机器人采集的约 300 小时数据，进行大规模多任务后训练。完整数据集覆盖 38 项任务，我们从中选取 11 项代表性任务进行评估。各项任务按复杂程度分配 2 至 40 小时训练数据，较难的任务通常分配更多数据。该设置用于评估 HoloBrain-0.5 利用大规模异构数据及适应更复杂真实世界操作任务的能力。结果见[表 3](#tab-3)。

<a id="tab-3"></a>

**表 3.** 大规模多任务后训练后的真机表现，以进度得分（%）衡量。H-0.5-Cont. (D-Init.) 指由 HoloBrain-0.5-Discrete 初始化的 HoloBrain-0.5-Continuous。[表 3 至表 7](#tab-3) 中，带 + 号的数字表示平均分领先第二名的百分点数。

| 模型 | 抓取任意物体 | 折叠纸盒 | 将物体放入柜子 | 将物体放入抽屉 | 将物体放入袋子 | 清扫垃圾 |
| --- | --- | --- | --- | --- | --- | --- |
| $\pi_0$ | 88.00 | 65.50 | 73.00 | 70.50 | 84.40 | 57.50 |
| $\pi_{0.5}$ | **99.00** | 68.00 | 74.80 | 68.30 | **91.60** | 42.50 |
| H-0.5-Cont. (D-Init.) | 97.50 | **81.00** | **84.50** | **96.00** | 86.70 | **72.00** |

| 模型 | 合上笔记本电脑 | 将笔放入笔筒 | 高难度插槽 | 将手机放到支架上 | 束口袋 | 平均 |
| --- | --- | --- | --- | --- | --- | --- |
| $\pi_0$ | 46.70 | 16.70 | 56.67 | **73.10** | 56.50 | 62.60 |
| $\pi_{0.5}$ | 46.70 | 66.70 | 78.00 | 64.40 | **63.50** | 69.41 |
| H-0.5-Cont. (D-Init.) | **66.70** | **88.00** | **82.00** | 66.90 | 48.50 | **79.07** (+9.66) |

<a id="sec-4-3"></a>

### 4.3 跨具身泛化

我们在五项真机任务上评估从 Piper 到 Piper-X 的零样本任务迁移。模型在其他任务中见过 Piper-X，但这五项受评任务与 Piper-X 的组合均未出现在预训练或后训练数据中。这五项任务的训练示范全部来自 Piper。该设置检验模型能否在已见过的具身上泛化到未见过的任务与具身组合。

Piper 和 Piper-X 采用相同的传感器配置，其图像和关节状态的维度也完全相同，因此仅凭输入维度无法识别具身。本文使用的标准 $\pi$ 系列配置等模型无显式具身条件，因而不会收到直接表明目标机器人运动学结构的信号。HoloBrain-0.5 以标准化 URDF 和关节级运动学信息作为动作生成的条件，能够显式地将习得的技能适配到目标具身。

[表 4](#tab-4) 汇总结果。我们报告每项任务的进度得分和五项任务的平均值。该评估考察的是，在运动学结构有差异且没有受评任务与 Piper-X 组合的示范时，从 Piper 示范学习的技能能否迁移至 Piper-X。

<a id="tab-4"></a>

**表 4.** 从 Piper 到 Piper-X 的零样本任务迁移，以进度得分（%）衡量。Piper-X 在其他任务中出现过，而受评的任务与 Piper-X 组合均未出现在预训练或后训练数据中。所有模型均仅使用 Piper 示范进行后训练，并直接在 Piper-X 上评估。

| 模型 | 将物体放入袋子 | 将物体放入抽屉 | 合上笔记本电脑 | 将物体放入篮子 | 将手机放到支架上 | 平均 |
| --- | --- | --- | --- | --- | --- | --- |
| $\pi_0$ | 9.40 | 72.00 | 26.70 | 2.00 | 28.10 | 27.64 |
| $\pi_{0.5}$ | 1.90 | 47.00 | 13.30 | 2.50 | 22.50 | 17.44 |
| H-0.5-Cont. (D-Init.) | **38.10** | **91.00** | **53.30** | **91.50** | **42.50** | **63.28** (+35.64) |

<a id="sec-4-4"></a>

### 4.4 适应不同机器人形态

[第 4.3](#sec-4-3) 节的 Piper 到 Piper-X 实验考察策略能否在未见目标机器人执行某任务示范的情况下迁移该任务。这里考察的是在有少量目标具身数据时策略的适应程度。我们考虑三种不同配置：单臂 Franka Panda、装有两条机械臂的移动底座以及宇树 Unitree G1 人形机器人。对每种配置，比较双方以同一组目标具身示范对 HoloBrain-0.5-Continuous 和 $\pi_{0.5}$ 进行后训练。我们在各具身内部以任务进度得分比较所得策略。

对于单臂 Franka，两个模型均只使用同一个 DROID \[[36](#ref-36)\] 示范子集进行后训练。用于微调的数据均未采自我们的评估环境，也未专门针对五项桌面评估任务采集。在这五项任务上（[表 5](#tab-5)），HoloBrain-0.5-Continuous 的平均进度得分为 89.2%，$\pi_{0.5}$ 为 85.0%。前者在五项任务中的四项得分更高，差距最大的是将记号笔放入杯中（85.0% 对比 77.5%）。摆放杯子一项中，$\pi_{0.5}$ 得分略高（95.8% 对比 95.0%）。

移动双臂任务（[表 6](#tab-6)）包括按电梯按钮、摆放篮子和把衣物挂到衣架上。HoloBrain-0.5-Continuous 在这三项任务上的平均进度得分为 92.94%，$\pi_{0.5}$ 为 73.83%。宇树 Unitree G1 的任务（[表 7](#tab-7)）包括从冰箱取出饮料并放到桌上、把一袋脏衣服放到桌上后返回，以及把一袋衣服递给人。在宇树 Unitree G1 的实验中，我们使用 HoloMotion-1 \[[49](#ref-49)\] 作为全身运动跟踪器。HoloBrain-0.5-Continuous 在三项 G1 任务上的平均进度得分为 70.24%，$\pi_{0.5}$ 为 11.00%。

<a id="tab-5"></a>

**表 5.** 在相同 DROID 子集上后训练后的单臂 Franka Panda 进度得分（%）。两个模型均未使用评估环境中采集的示范，也未使用专门为这五项任务采集的示范进行微调。五项任务等权平均。

| 模型 | 摆放杯子 | 转移毛巾 | 将碗向左移动 | 将物体放到盘上 | 将记号笔放入杯中 | 平均 |
| --- | --- | --- | --- | --- | --- | --- |
| $\pi_{0.5}$ | **95.8** | 77.5 | 92.5 | 81.7 | 77.5 | 85.0 |
| H-0.5-Cont. (D-Init.) | 95.0 | **82.5** | **97.5** | **85.8** | **85.0** | **89.2** (+4.20) |

<a id="tab-6"></a>

**表 6.** 使用相同的目标具身数据后训练后，在移动双臂机器人上的任务进度得分（%）。三项任务等权平均。

| 模型 | 按电梯按钮 | 摆放篮子 | 将衣物挂到衣架上 | 平均 |
| --- | --- | --- | --- | --- |
| $\pi_{0.5}$ | 80.00 | 62.50 | 79.00 | 73.83 |
| H-0.5-Cont. (D-Init.) | **97.62** | **89.69** | **91.50** | **92.94** (+19.11) |

<a id="tab-7"></a>

**表 7.** 使用相同的目标具身数据后训练后，在宇树 Unitree G1 人形机器人上的任务进度得分（%）。三项任务等权平均。

| 模型 | 从冰箱取饮料 | 将袋子放到桌上后返回 | 将袋子递给人 | 平均 |
| --- | --- | --- | --- | --- |
| $\pi_{0.5}$ | 23.00 | 10.00 | 0.00 | 11.00 |
| H-0.5-Cont. (D-Init.) | **83.00** | **100.00** | **27.73** | **70.24** (+59.24) |

<a id="sec-5"></a>

## 5 结论

我们提出 HoloBrain-0.5，这是一系列在模型架构、预训练规模和评估方法上扩展了 HoloBrain-0 的 VLA 模型。第一，我们通过 URDF 标准化进一步统一异构动作空间，以支持跨不同关节配置和运动学结构的具身学习。第二，我们开发了离散动作变体，它在预训练期间收敛更快，开箱即用的表现也更强。最后，我们用超过 10,000 小时的异构操作数据对 HoloBrain-0.5 进行预训练，并在整个预训练过程中系统评估其表现。HoloBrain-0.5 朝可扩展且感知具身形态的通用操作策略迈出了一步。实验结果支持使用显式运动学规范化和互补的动作空间形式，从多样的机器人数据中学习。

<a id="sec-6"></a>

## 6 后续工作

HoloBrain-0.5 目前是一个以动作为监督信号的 VLA 模型，主要面向反应式视觉运动控制。我们计划从四个方向扩展其能力。

- **更广泛的多任务监督。** 我们将把更多种类的任务纳入联合训练，包括以文本作答的视觉问答和三维定位。这类监督可能改善语义理解、空间推理，以及高层指令与物理动作之间的联系。
- **扩大训练数据规模。** 我们将进一步扩大训练数据规模。HoloBrain 目前对第一视角人类数据的使用仍处于探索阶段。我们计划显著提高其在混合训练数据中的占比，构建更均衡的数据金字塔。
- **时序建模与记忆。** HoloBrain-0.5 目前根据当前时间步的视觉观测做出决策。未来的版本将引入记忆机制和时序预训练，使模型能够保留并利用历史观测。
- **更丰富的物理模态。** 单凭视觉、语言和动作，无法充分表征物理交互。我们计划加入更多传感信号，包括触觉观测与关节级力／力矩反馈。

<a id="sec-a"></a>

## A HoloBrain-0.5 离散变体详述

本附录补充[第 3.3](#sec-3-3) 节，介绍虚拟关节的布置过程、残差量化配置、损失与正则化细节，以及实现设置。

<a id="sec-a-1"></a>

### A.1 虚拟关节的布置

布置算法在运动学图上初始化 $V$ 个虚拟关节的位置，然后进行局部优化。两个阶段都使用字典序目标：首先最小化真实关节到其最近虚拟关节的最大距离，然后最小化这些距离的均值，最后最大化虚拟关节间的最小成对距离。该目标有利于覆盖真实关节，同时让虚拟关节沿各条运动链分散布置。物理边上的分数位置把关节相对关系扩展到真实节点与虚拟节点之间、虚拟节点彼此之间。距离以物理边的跳数为单位，[图 12](#fig-12) 展示一条运动链上的增广距离。真实节点之间的子矩阵采用[图 6](#fig-6) 所示的修改后跨臂关系，同时保留臂内距离。

<a id="fig-12"></a>

![图 12 — 增广距离矩阵](images/figure-12.png)

**图 12.** 单条运动链上的距离增广示意。(a) 四个真实节点与两个位于边中点的虚拟节点，突出显示从 $v_0$ 到 $j_2$ 的 1.5 跳路径。连接真实节点的每条边长度为一跳。(b) 增广距离矩阵包含真实–真实、真实–虚拟与虚拟–虚拟三类元素，高亮的 $(v_0,j_2)$ 与 (a) 的 1.5 跳路径对应。这个单链示例呈现分数偏移。双臂具身的跨臂关系遵循[图 6](#fig-6)。

<a id="sec-a-2"></a>

### A.2 残差量化配置

量化器遵循 `vector-quantize-pytorch`[^1] 中的开源残差 FSQ 实现，以残差方式依次串联各级有限标量量化 \[[11](#ref-11)\]。对于每个潜在表示 $\mathbf h=\mathbf H_{vt}$，共享仿射投影生成四个量化坐标 $u\in\mathbb R^4$，用 $r_0=b\odot\tanh(u\oslash b)$ 施加软边界。其中 $b=1+(L-1)^{-1}$、$L=(8,5,5,5)$，运算均逐元素进行。第 $q$ 级将残差除以 $s_q=L^{-q}$，使用带直通取整的标量 FSQ 对各坐标量化，再将量化贡献恢复至原尺度，得到 $\widetilde c_q=s_q\odot c_q$。随后传递残差 $r_{q+1}=r_q-\operatorname{sg}(\widetilde c_q)$，减去的贡献停止梯度传播。每一级的四个级别索引使用混合进制基 $(1,8,40,200)$ 打包为一个索引 $z_{vtq}\in\{0,\ldots,999\}$，所以 $K=1000$。对 $r$ 级前缀解码时，将各级贡献求和，并应用一次共享输出投影，得到 $\overline{\mathbf h}^{(r)}=W_{\mathrm{out}}\sum_{q<r}\widetilde c_q+b_{\mathrm{out}}$。

[^1]: <https://github.com/lucidrains/vector-quantize-pytorch>

<a id="sec-a-3"></a>

### A.3 损失与正则化

令 $\ell_w(\mathbf B,\mathbf A)$ 为节点标量、位置及旋转矩阵元素的加权平滑 $L_1$ 误差之和，其中 $\beta=10^{-4}$，通道权重取决于所用数据集。误差在节点与通道元素上求和，并在有效帧上取平均。一个时间片段仅在其全部帧都有效时计为有效。重建的绝对轨迹与目标在同一空间比较，使用归一化标量和机器人度量坐标系下的连杆位置。旋转项则先将四元数输出转为 $3\times3$ 的旋转矩阵。

在提供运动学信息时，定义 $F(\mathbf B)$ 保留 $\mathbf B$ 的标量通道，并将其位姿通道替换为预测关节标量的正向运动学结果，且在相同的损失计算空间中表达。[式 7](#eq-7) 的重建目标为

<a id="eq-12"></a>

$$
\mathcal{L}_{\mathrm{rec}}(\mathbf{B},\mathbf{A})=\ell_w(\mathbf{B},\mathbf{A})+\mathbf{1}_{\mathrm{FK}}\bigl[\ell_w(F(\mathbf{B}),\mathbf{A})+\ell_w\bigl(\mathbf{B},\operatorname{sg}(F(\mathbf{B}))\bigr)\bigr],
\tag{12}
$$

其中，正向运动学项通过运动学模型对预测标量求导，一致性项则将预测位姿拉向已停止梯度传播的正向运动学位姿。缺少运动学信息时，仅使用直接误差项。

策略使用真实编码作为训练目标，并对输入施加扰动，同时采用标签平滑和残差阶段掩码。

<a id="eq-13"></a>

$$
\mathcal{L}_{\mathrm{policy}}=\mathbb{E}_{\widetilde{Z}\mid Z}\left[\sum_{q=0}^{Q-1}\alpha_q\frac{\sum_{v,t}M_{v,t,q}\,\operatorname{CE}_{\epsilon}\bigl(z_{v,t,q},p_{\theta,v,t,q}(\widetilde{Z};\mathbf{c})\bigr)}{\max\!\left(1,\sum_{v,t}M_{v,t,q}\right)}\right]+\mathcal{L}_{\mathrm{depth}},
\tag{13}
$$

其中 $M$ 结合有效片段掩码与级联扰动掩码，$\epsilon=0.1$，$\alpha=(1,0.8,0.6)$。输入编码独立地以各级概率 $(0.2,0.5,0.7)$ 替换成均匀采样的索引，目标保持不变。对给定的 $(v,t)$，第 $q$ 级发生扰动时，通过下式去除后续残差阶段的损失项。

<a id="eq-14"></a>

$$
M_{v,t,q}=m_{v,t}\prod_{k=0}^{q-1}(1-U_{v,t,k}),
\tag{14}
$$

其中 $m_{v,t}$ 标记有效时间片段，$U_{v,t,k}$ 标记输入编码是否被替换。策略在训练期间还以概率 0.05 丢弃状态条件，并沿用 HoloBrain-0 的辅助视觉深度监督。

<a id="sec-a-4"></a>

### A.4 实现设置

[第 3.3](#sec-3-3) 节的[图 7](#fig-7)(b) 概述动作分词与重建流程。编码器和解码器使用预归一化、残差连接和末尾的 RMSNorm \[[50](#ref-50)\]。默认设置见[表 8](#tab-8)。

<a id="tab-8"></a>

**表 8.** 动作分词器的默认设置。一个动作块包含完整的未来轨迹，时间片段是更短的输入单元。

| 设置 | 取值 |
| --- | --- |
| 动作块长度 $H$／当前状态长度 | 64／1 帧 |
| 每个时间片段的帧数／片段数量 $T$ | 4／16 |
| 隐藏维度 $C$／注意力头数 | 384／8 |
| 分词器编码器／解码器块数 | 4／4 |
| 虚拟关节分配比 $\rho$ | 6 |
| 残差级数 $Q$／每级索引数 $K$ | 3／1000 |
| FSQ 标量量化级数 | (8,5,5,5) |
| 残差前缀损失权重 $\lambda$ | (0.25,0.5,1) |

距离编码采用 256 维正弦特征，最大周期为 10,000，输入尺度为 1。时间旋转编码的基数为 10,000。策略采用与连续变体相同的 Qwen3.5 骨干。其机器人状态编码器由分词器初始化，随后独立训练，分词器保持冻结。$Q$ 个分类头中的每一个均由所有虚拟关节与时间片段共享。当 $V=4$ 时，默认设置产生 192 个编码目标和 384 个编码／提示位置，在 21 轮内生成。

<a id="sec-b"></a>

## B 真机评估规程

所有真机结果均报告为归一化到 $[0,100]\%$ 的进度得分。每项任务被分解为可观测的里程碑，得分为达成里程碑的权重之和经归一化后的结果。[表 9](#tab-9) 汇总所报告真机任务的评估规程，并在时间限制和重试次数限制会影响评分时列出这些限制。

<a id="tab-9"></a>

**表 9.** 真机进度评分规程简表。得分归一化至 100%，所列里程碑为各任务得分的主要组成部分。

| 任务 | 评分里程碑 | 限制 |
| --- | --- | --- |
| 摆放鞋子 | 抓鞋（.4）、部分放置（.2）、完全放置（.2）、朝向正确（.2）。 | – |
| 折叠毛巾 | 抓住一角（.1）、第一次折叠（.3）、抓住另一侧（.1）、第二次折叠（.2）、最终质量（.2）。 | – |
| 堆叠三个积木块 | 每块计抓取（.25）和成功放置（.25）。 | – |
| 将瓶子放入垃圾桶 | 每瓶计抓取（.3）和成功放置（.2）。 | – |
| 摆放空杯 | 抓取（.5）、部分放置（.2）、完全放置（.3）。 | – |
| 放入槽内 | 每块计抓取（.25）、距目标 2 厘米以内（.15）、完全放置（.1）。 | 每块最多尝试 3 次。 |
| 堆叠三个碗 | 每碗计抓取（.25）、部分叠放（.15）、完全叠放（.1）。 | 每碗最多尝试 3 次。 |
| 抓取任意物体 | 每件物体抓取并放置得 .1 分，仅抓取得 .05 分。 | 每件最多尝试 3 次。 |
| 折叠纸盒 | 左侧抓取（.2）、右侧抓取（.1）、第一次折叠（.3）、第二次折叠（.3）、放置（.1）。 | – |
| 将物体放入柜子 | 解锁（.2）、开门（.15）、放入每件物体（.1）、关门（.15）、重新上锁（.2）。 | 3 分钟。 |
| 将物体放入抽屉 | 够到／抓住把手（.15／.2）、打开抽屉（.1）、放入每件物体（.1）、关闭抽屉（.25）。 | 有时间限制。 |
| 将物体放入袋子 | 拉开拉链（.3）、张开袋口（.05）、放入每件物体（.15）、拉上拉链（.35，部分拉上为 .2）。 | – |
| 清扫垃圾 | 抓取扫帚（.3）和簸箕（.2）、清扫（.2）、倒空（.2）、归还工具（.1）。 | 3 分钟。 |
| 合上笔记本电脑 | 完全合上笔记本电脑上盖（1.0）。 | 按是否成功计分。 |
| 将笔放入笔筒 | 从 1.0 分起，每失败一次扣 .1 分。 | 3 分钟。 |
| 高难度插槽 | 每件计抓取（.1）和放置（.4），重叠达到 80% 时给部分分数。 | 每件 25 秒。 |
| 将手机放到支架上 | 摆好支架（.2）、抓取手机（.4）、放置手机（.4，放置不理想时为 .2）。 | – |
| 束口袋 | 张开袋口（.3）、放入每件物体（.1）、抓住两根抽绳（.2）、拉紧袋口（.3）。 | – |
| 从冰箱取饮料 | 打开冰箱（.3）、抓取饮料（.3）、关闭冰箱（.2）、放下饮料（.1）、放稳饮料（.1）。 | 每项子任务限时 30 秒。 |
| 将袋子放到桌上后返回 | 抓起衣物袋（.2）、放到桌上（.6）、回到起始位置（.2）。 | 每项子任务限时 30 秒。 |
| 将袋子递给人 | 走到桌前（.1）、抓起衣物袋（.7）、返回并将袋子递给对方（.2）。 | 每项子任务限时 30 秒。 |

<a id="sec-c"></a>

## C 关节图示例

<a id="fig-13"></a>

![图 13 — 更多关节图](images/figure-13.png)

**图 13.** 更多关节图。每个面板的相机视图（左）和三维图（右）展示同一构型。仅使用 TCP 的接口由一个节点表示，移动平台还表示底座的运动。

<a id="references"></a>

## 参考文献

<a id="ref-1"></a>

**[1]** Anthony Brohan, Noah Brown, Justice Carbey, Yevgen Chebotar, Krzysztof Choromanski, et al. Rt-1: Robotics transformer for real-world control at scale. arXiv preprint arXiv:2212.06817, 2022.

<a id="ref-2"></a>

**[2]** Anthony Brohan, Noah Brown, Justice Carbajal, Yevgen Chebotar, Chelsea Finn, Chuyuan Fu, et al. Rt-2: Vision-language-action models transfer web knowledge to robotic control. arXiv preprint arXiv:2307.15818, 2023.

<a id="ref-3"></a>

**[3]** Open X-Embodiment Collaboration, Abhishek Padalkar, Adam Pooley, Ajay Jain, et al. Open x-embodiment: Robotic learning datasets and rt-x models. arXiv preprint arXiv:2310.08864, 2023.

<a id="ref-4"></a>

**[4]** Kevin Black, Noah Brown, Danny Driess, Adnan Esmail, Michael Equi, Chelsea Finn, Niccolo Fusai, Lachy Groom, Karol Hausman, Brian Ichter, et al. pi0: A vision-language-action flow model for general robot control. arXiv preprint arXiv:2410.24164, 2024.

<a id="ref-5"></a>

**[5]** Physical Intelligence, Kevin Black, Noah Brown, James Darpinian, Karan Dhabalia, Danny Driess, Adnan Esmail, Michael Equi, Chelsea Finn, et al. $\pi_{0.5}$: A vision-language-action model with open-world generalization. arXiv preprint arXiv:2504.16054, 2025.

<a id="ref-6"></a>

**[6]** Physical Intelligence, Bo Ai, Ali Amin, Raichelle Aniceto, Ashwin Balakrishna, Greg Balke, Kevin Black, et al. pi0.7: A steerable generalist robotic foundation model with emergent capabilities. arXiv preprint arXiv:2604.15483, 2026.

<a id="ref-7"></a>

**[7]** X Square Robot et al. Wall-oss-0.5 technical report: Pretrain once, act anywhere. arXiv preprint arXiv:2605.30877, 2026.

<a id="ref-8"></a>

**[8]** Yicheng Liu, Zibin Dong, Baijun Ye, Tianyuan Yuan, Tao Jiang, Anqi Yang, Shicheng Cao, Haonan Liu, Yue Sun, Zihan Guo, Xiao Liu, Dong Ke, Changxun Pan, Chenru Wu, Tailai Cheng, Xiaoshu Ren, Xinlei Zhang, Jianning Cui, Zijie Zhao, Haoyu Zhang, Kaiming Xu, Haodong Yang, Bowen Zhang, Jiahui Niu, Shaoting Zhu, Shiduo Zhang, and Hang Zhao. G0.5: One autoregressive stream for robot reasoning and action. arXiv preprint arXiv:2608.11739, 2026.

<a id="ref-9"></a>

**[9]** Wei Wu, Fan Lu, Yunnan Wang, Shuai Yang, Shi Liu, Fangjing Wang, Qian Zhu, He Sun, Yong Wang, Shuailei Ma, Yiyu Ren, Kejia Zhang, Hui Yu, Jingmei Zhao, Shuai Zhou, Zhenqi Qiu, Houlong Xiong, Ziyu Wang, Zechen Wang, Ran Cheng, Yong-Lu Li, Yongtao Huang, Xing Zhu, Yujun Shen, and Kecheng Zheng. A pragmatic vla foundation model. arXiv preprint arXiv:2601.18692, 2026.

<a id="ref-10"></a>

**[10]** Xuewu Lin, Tianwei Lin, Yun Du, Hongyu Xie, Yiwei Jin, Jiawei Li, Shijie Wu, Qingze Wang, Mengdi Li, Mengao Zhao, et al. Holobrain-0 technical report. arXiv preprint arXiv:2602.12062, 2026.

<a id="ref-11"></a>

**[11]** Fabian Mentzer, David Minnen, Eirikur Agustsson, and Michael Tschannen. Finite scalar quantization: Vq-vae made simple. arXiv preprint arXiv:2309.15505, 2023.

<a id="ref-12"></a>

**[12]** Octo Model Team, Dibya Ghosh, Homer Walke, Karl Pertsch, et al. Octo: An open-source generalist robot policy. arXiv preprint arXiv:2405.12213, 2024.

<a id="ref-13"></a>

**[13]** Moo Jin Kim, Karl Pertsch, Siddharth Karamcheti, Ted Xiao, et al. Openvla: An open-source vision-language-action model. arXiv preprint arXiv:2406.09246, 2024.

<a id="ref-14"></a>

**[14]** Songming Liu, Lingxuan Wu, Bangguo Li, Hengkai Tan, et al. Rdt-1b: A diffusion foundation model for bimanual manipulation. arXiv preprint arXiv:2410.07864, 2024.

<a id="ref-15"></a>

**[15]** Qixiu Li, Yaobo Liang, Zeyu Wang, Lin Luo, et al. Cogact: A foundational vision-language-action model for synergizing cognition and action in robotic manipulation. arXiv preprint arXiv:2411.19650, 2024.

<a id="ref-16"></a>

**[16]** NVIDIA, Johan Bjorck, Fernando Castaneda, Nikita Cherniadev, et al. Gr00t n1: An open foundation model for generalist humanoid robots. arXiv preprint arXiv:2503.14734, 2025.

<a id="ref-17"></a>

**[17]** Jinliang Zheng, Jianxiong Li, Zhihao Wang, Dongxiu Liu, et al. X-vla: Soft-prompted transformer as scalable cross-embodiment vision-language-action model. arXiv preprint arXiv:2510.10274, 2025.

<a id="ref-18"></a>

**[18]** Jiaming Liu, Mengzhen Liu, Zhenyu Wang, Pengju An, et al. Robomamba: Efficient vision-language-action model for robotic reasoning and manipulation. arXiv preprint arXiv:2406.04339, 2024.

<a id="ref-19"></a>

**[19]** Junjie Wen, Yichen Zhu, Jinming Li, Minjie Zhu, et al. Tinyvla: Towards fast, data-efficient vision-language-action models for robotic manipulation. arXiv preprint arXiv:2409.12514, 2024.

<a id="ref-20"></a>

**[20]** Chia-Yu Hung, Qi Sun, Pengfei Hong, Amir Zadeh, et al. Nora: A small open-sourced generalist vision language action model for embodied tasks. arXiv preprint arXiv:2504.19854, 2025.

<a id="ref-21"></a>

**[21]** Mustafa Shukor, Dana Aubakirova, Francesco Capuano, Pepijn Kooijmans, et al. Smolvla: A vision-language-action model for affordable and efficient robotics. arXiv preprint arXiv:2506.01844, 2025.

<a id="ref-22"></a>

**[22]** Yihao Wang, Pengxiang Ding, Lingxiao Li, Can Cui, et al. Vla-adapter: An effective paradigm for tiny-scale vision-language-action model. arXiv preprint arXiv:2509.09372, 2025.

<a id="ref-23"></a>

**[23]** Tong Wu, Shoujie Li, Junhao Gong, Changqing Guo, et al. CEI: A unified interface for cross-embodiment visuomotor policy learning in 3D space. arXiv preprint arXiv:2601.09163, 2026.

<a id="ref-24"></a>

**[24]** Tony Z. Zhao, Vikash Kumar, Sergey Levine, and Chelsea Finn. Learning fine-grained bimanual manipulation with low-cost hardware. arXiv preprint arXiv:2304.13705, 2023.

<a id="ref-25"></a>

**[25]** Cheng Chi, Siyuan Feng, Yilun Du, Zhenjia Xu, Eric Cousineau, Benjamin Burchfiel, and Shuran Song. Diffusion policy: Visuomotor policy learning via action diffusion. arXiv preprint arXiv:2303.04137, 2023.

<a id="ref-26"></a>

**[26]** Karl Pertsch, Kyle Stachowicz, Brian Ichter, Danny Driess, et al. Fast: Efficient action tokenization for vision-language-action models. arXiv preprint arXiv:2501.09747, 2025.

<a id="ref-27"></a>

**[27]** Delin Qu, Haoming Song, Qizhi Chen, Yuanqi Yao, et al. Spatialvla: Exploring spatial representations for visual-language-action model. arXiv preprint arXiv:2501.15830, 2025.

<a id="ref-28"></a>

**[28]** Seungjae Lee, Yibin Wang, Haritheja Etukuru, H. Jin Kim, Nur Muhammad Mahi Shafiullah, and Lerrel Pinto. Behavior generation with latent actions. In Proceedings of the 41st International Conference on Machine Learning, 2024.

<a id="ref-29"></a>

**[29]** Shuai Bai, Keqin Chen, Xuejing Liu, Jialin Wang, et al. Qwen2.5-VL technical report. arXiv preprint arXiv:2502.13923, 2025.

<a id="ref-30"></a>

**[30]** Qwen Team. Qwen3.5-2B model card. <https://huggingface.co/Qwen/Qwen3.5-2B>, 2026.

<a id="ref-31"></a>

**[31]** Jianlin Su, Yu Lu, Shengfeng Pan, Ahmed Murtadha, Bo Wen, and Yunfeng Liu. RoFormer: Enhanced transformer with rotary position embedding. arXiv preprint arXiv:2104.09864, 2021.

<a id="ref-32"></a>

**[32]** Jade Copet, Felix Kreuk, Itai Gat, Tal Remez, David Kant, Gabriel Synnaeve, Yossi Adi, and Alexandre Défossez. Simple and controllable music generation. In Advances in Neural Information Processing Systems, 2023.

<a id="ref-33"></a>

**[33]** Bill Triggs, Philip F. McLauchlan, Richard I. Hartley, and Andrew W. Fitzgibbon. Bundle adjustment—a modern synthesis. In Vision Algorithms: Theory and Practice, pages 298–372. Springer, 2000.

<a id="ref-34"></a>

**[34]** Arthur Allshire, Himanshu Gaurav Singh, Ritvik Singh, Adam Rashid, et al. Scalable behavior cloning with open data, training, and evaluation. arXiv preprint arXiv:2606.27375, 2026.

<a id="ref-35"></a>

**[35]** AgiBot World Team et al. Agibot world colosseo: A large-scale manipulation platform for scalable and intelligent embodied systems. arXiv preprint arXiv:2503.06669, 2025.

<a id="ref-36"></a>

**[36]** Alexander Khazatsky et al. Droid: A large-scale in-the-wild robot manipulation dataset. arXiv preprint arXiv:2403.12945, 2024.

<a id="ref-37"></a>

**[37]** Hao-Shu Fang, Hongjie Fang, Zhenyu Tang, Jirong Liu, et al. Rh20t: A comprehensive robotic dataset for learning diverse skills in one-shot. arXiv preprint arXiv:2307.00595, 2023.

<a id="ref-38"></a>

**[38]** Adina Yakefu, Bin Xie, Chongyang Xu, Enwen Zhang, et al. RoboChallenge: Large-scale real-robot evaluation of embodied policies. arXiv preprint arXiv:2510.17950, 2025.

<a id="ref-39"></a>

**[39]** Chenghao Yin, Da Huang, Di Yang, Jichao Wang, et al. Genie Sim 3.0: A high-fidelity comprehensive simulation platform for humanoid robot. arXiv preprint arXiv:2601.02078, 2026.

<a id="ref-40"></a>

**[40]** Chengshu Li, Ruohan Zhang, Josiah Wong, Cem Gokmen, et al. Behavior-1k: A human-centered, embodied ai benchmark with 1,000 everyday activities and realistic simulation. arXiv preprint arXiv:2403.09227, 2024.

<a id="ref-41"></a>

**[41]** Bo Liu, Yifeng Zhu, Chongkai Gao, Yihao Feng, Qiang Liu, and Yuke Zhu. Libero: Benchmarking knowledge transfer for lifelong robot learning. arXiv preprint arXiv:2306.03310, 2023.

<a id="ref-42"></a>

**[42]** Soroush Nasiriany et al. Robocasa: Large-scale simulation of everyday tasks for generalist robots. arXiv preprint arXiv:2406.02523, 2024.

<a id="ref-43"></a>

**[43]** Tianxing Chen, Yue Chen, Zixuan Li, Junyuan Tang, et al. RoboDojo: A unified sim-and-real benchmark for comprehensive evaluation of generalist robot manipulation policies. arXiv preprint arXiv:2607.04434, 2026.

<a id="ref-44"></a>

**[44]** Yao Mu et al. Robotwin: Dual-arm robot benchmark with generative digital twins. arXiv preprint arXiv:2409.02920, 2024.

<a id="ref-45"></a>

**[45]** Tianxing Chen, Zanxin Chen, Baijun Chen, Zijian Cai, et al. RoboTwin 2.0: A scalable data generator and benchmark with strong domain randomization for robust bimanual robotic manipulation. arXiv preprint arXiv:2506.18088, 2025.

<a id="ref-46"></a>

**[46]** Yang Tian, Yuyin Yang, Yiman Xie, Zetao Cai, et al. InternData-A1: Pioneering high-fidelity synthetic data for pre-training generalist policy. arXiv preprint arXiv:2511.16651, 2025.

<a id="ref-47"></a>

**[47]** Ryan Hoque, Peide Huang, David J. Yoon, Mouli Sivapurapu, and Jian Zhang. Egodex: Learning dexterous manipulation from large-scale egocentric video. arXiv preprint arXiv:2505.11709, 2025.

<a id="ref-48"></a>

**[48]** Senyu Fei, Siyin Wang, Junhao Shi, Zihao Dai, et al. LIBERO-Plus: A progressive robustness benchmark for visual-language-action models. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 38574–38583, 2026.

<a id="ref-49"></a>

**[49]** Maiyue Chen, Kaihui Wang, Bo Zhang, Xihan Ma, Zhiyuan Yang, Yi Ren, Qijun Huang, Zihao Zhu, Yucheng Wang, and Zhizhong Su. Holomotion-1 technical report. arXiv preprint arXiv:2605.15336, 2026.

<a id="ref-50"></a>

**[50]** Biao Zhang and Rico Sennrich. Root mean square layer normalization. In Advances in Neural Information Processing Systems, 2019.
