---
tags:
  - 具身智能
  - VLA
---
# HoloBrain-0.5 Technical Report
- 翻译： [holobrain05_zh](../../paper_trans/HoloBrain-0.5/holobrain05_zh.md)
- 代码：<https://github.com/HorizonRobotics/HoloBrain>
- 主页：<https://horizonrobotics.github.io/holobrain-0.5-homepage/>

## 方法
### 坐标系统

原始 holobrain-0 中使用每个关节在 EGO 空间中的位姿来表示机器人结构，训练时会监督每个关节在 EGO 中未来 64 步空间轨迹 `[关节角, x, y, z, qw, qx, qy, qz]`

holobrain-0.5 在机器人基座坐标系下表示机器人结构，然后转换 urdf，规定所有关节都是绕 z 转，转向一致，末端都用 z 轴朝外，右手系。这样避免之前 holobrain 0 中，同一机器人因为 urdf 定义不同，导致同样的 label 中关节角预测不一样（转向不一样）。

### 多模态注意力

holobrain-0 的多模态注意力是串行的，依次计算图像交叉注意力、文本交叉注意力、时间 - 关节自注意力，参见：

![holobrain-0_action_decoder](../../../Attachments/holobrain-0_action_decoder.png)

而 HoloBrain-0.5 发现是的解码器偏向最后处理模态。**论文说顺序是图像交叉注意力、文本交叉注意力、时间 - 关节自注意力，导致模型过去依赖本体感知而对视觉相应变弱，但是实际代码中是上图中**。故而采用并行的方式。如下：

![figure-04](../../paper_trans/HoloBrain-0.5/images/figure-04.png)

### Instruction 处理

本文标注了一些任务关键帧，也加入到 Instruction 中。

![figure-05](../../paper_trans/HoloBrain-0.5/images/figure-05.png)

### 关节相对位置编码调整

HoloBrain 在计算时间关节注意力时会添加关节图距离。holobrain 中为了好做双臂协同的任务，将关节相对位置编码修改成了如下：

![figure-06](../../paper_trans/HoloBrain-0.5/images/figure-06.png)即将末端连起来计算距离。