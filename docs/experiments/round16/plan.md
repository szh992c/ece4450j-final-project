# 第十六轮：SURE 单模型的分类风险

批准并固定于 2026-11-25。新增主要候选仅为 SURE 训练的 CIFAR ResNet-18，十类输出，不使用外部预训练数据；每种方法使用自己的最终答案计算错误。

## 固定配方

作者代码固定到 [5ce0193bc93e73b1c7f1f53aeda8854e997011e2](https://github.com/Intellindust-AI-Lab/SURE/tree/5ce0193bc93e73b1c7f1f53aeda8854e997011e2)。采用 CIFAR-10 ResNet-18 脚本的完整配方：`CE + 0.5*RegMixup + 0.5*CRL`，Mixup Beta(10,10)，余弦分类头固定乘数 8；SGD lr 0.1、momentum 0.9、weight decay 0.0005；SAM rho 0.05、非自适应；CosineAnnealingLR T_max=200；epoch 121–200 每轮更新 SWA，SWALR lr 0.05、cosine anneal 10 epoch。

保留项目 ResNet-18 主干、Train 38,992／Validation 3,901 的第十四轮近重复完整组隔离清单、batch 128、float32、padding4/crop32/flip0.5 和 mean=std=0.5，包含最后不足一批的数据。主干与普通同 seed 模型随机初始化一致，余弦头使用同一初始 fc 权重，不使用预训练权重。只按干净 Validation accuracy 选最早最佳 checkpoint；epoch≤120 评价在线模型，之后评价 SWA；保存被选模型类型。SWA BatchNorm 每轮只在增强后的 Train 上重算；Validation 不更新统计。

CRL 使用累计的训练正确次数及作者的全局最小值／epoch 归一化，同批循环配对；正确历史只在完整 SAM 两步结束后，按第一步原图预测更新。SAM 两步分别重新抽样 Mixup，四次前向均保留作者的 BN 更新行为。删除作者未使用的额外 Mixup 抽样，使用直接等价的 ranking hinge（保留作者 1e-7 约定）；同值历史没有排序方向。按计划实跑 200 epoch，修正作者 `range(1, epochs+2)` 的额外一轮。这是项目适配，不能称为逐位复现作者论文。

## 数据与筛选

历史开发数据固定为第十五轮 CINIC selection 的 33,710 张原图，完整组与 calibration 隔离，复用固定配对受扰视图 seed 20261155。它已经参与历史选择，只称历史开发比较。干净与受扰视图分别按分数接受 `ceil(coverage*N)`；同分使用 `round10-v1` 原图 SHA-256，不读取标签。

先从保存的逐图 logits／概率复核普通单模型、C25-A 和三成员 Deep Ensemble；集成采用三个 softmax 概率的平均及自己的类别。开发训练 seed 142、242；主要指标 `M=(clean risk@90 + augmented risk@90)/2`。两 seed 平均 `SURE−MSP M≤−0.002` 且干净 accuracy 平均差 `≥−0.001`，才训练 seed 342、442、542。原始比例单位分别对应 −0.20／−0.10 个百分点。该门槛是扩展规则，不是显著性检验；未达到时保留负结果，以 FMFP 为下一候选，不继续 SURE 搜参。

如扩展，全部模型配置固定后比较五组 CIFAR-10、历史 CINIC valid、历史 STL test 及原 CIFAR-10-C 十二条件。CINIC／STL 均不是新独立确认。报告五 seed 差值、均值、样本 SD、t95(df4)，以及 10,000 次 seed＋类别内近重复组配对 bootstrap（seed 20261192），同一抽样用于所有方法与两个视图，重新计算每次抽样的接受整数预算。前两 seed 与后三 seed 分列，区间条件于已选择的固定配方。CIFAR-10-C 单个条件不重复计为两份独立视图。

## 核验与产物

正式训练前运行真实 CIFAR 输入的三轮短训练，触发 SWA／BN，并比较连续运行与 epoch 边界恢复的权重、完整 RNG、历史及 SGD momentum。复核训练 ID、标签、归一化范围、SAM 扰动恢复、四次 BN 更新和 Train-only SWA BN。

保存配置、执行源码、训练 ID／标签、训练曲线、在线／SWA／最佳权重、Validation logits、配对预测、接受集合、风险曲线及失败记录。恢复保存 SGD、两 scheduler、SWA 参数与 BN、正确性历史、Python／NumPy／CPU／CUDA／增强 RNG，只允许相同来源与配置。独立入口从 logits、标签和原始缓存重新生成答案、错误、排序与风险，复算筛选门槛。高置信错误按每种方法自己的分类 MSP≥0.99 定义，同时报告计数、全样本分母和接受数；跨 seed／视图计数为预测事件。

实测训练秒数与 CPU 输入到 CPU 预测／风险的推理成本（batch1／128），保留原始请求。延迟不参与本轮筛选。产物仅新增到 `outputs/experiments/round16/{runs,audits,analysis,history}`；旧权重、缓存、失败与 junction 保持原字节。
