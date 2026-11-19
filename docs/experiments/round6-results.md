# 第六轮：ConfidNet 原实现核验与基线适配结果

2026-11-15。已完成作者源码／发布权重核验、ResNet-18 的 500 轮头训练＋20 轮独立编码器微调，以及六条件完整比较。**ConfidNet-R18 可作为带明确适配说明的学习型 baseline；本次单种子结果不支持替换 C-LR。** 部分受扰条件的排序改善，没有转化为稳定的 risk@90 改善，CIFAR-10.2 干净条件反而较差。

[预先记录方案](plan.md) · [当前进度](../../project-status.md) · [作者源码快照](../../../third_party/confidnet/README.md) · [完整 11 方法结果](../../../outputs/experiments/round06/runs/confidnet-r18-evaluation-20261115-204509-932949/comparison.csv)

## 1. 原方法核验到了什么程度

源码固定为 [valeoai/ConfidNet@57d4a056](https://github.com/valeoai/ConfidNet/tree/57d4a056adab1eb75f4a54c73422e60751ea3709)，保留未修改源码、Apache-2.0 许可、SHA-256 和 Git blob SHA-1。执行作者 VGG 类与原始头计算语句；没有用 torchvision VGG 替代。原指标代码的旧 `np.reshape(newshape=...)` 仅通过兼容层转成位置参数，源码保持不变。

- 头为 `512→400→400→400→400→1`，4 次 ReLU、末端 sigmoid，共 686,801 个参数。没有 StandardScaler、头部 dropout 或先验 bias。
- TCP 是冻结原分类器在**实际输入视图**上给真实类别的概率，使用 MSE，weighting=1。与作者实现逐元素核对，前向、loss、梯度、一步 Adam 更新一致；教师梯度明确切断。
- 完整方法复制独立置信度编码器。原代码按名称识别 BN；项目按模块类型冻结全部 BN 运行统计，覆盖 ResNet 的 downsample BN，置信度分支 BN affine 可训练。两分支不共享参数存储。
- 作者的发布 clone checkpoint 以 `weights_only=True`、`strict=True` 加载，包含预测与置信度分支。核验了 10,000 张官方 CIFAR-10 test 的完整原 VGG 前向、分支对应和指标实现。

发布权重结果如下。模型准确率 92.19%，781 个错误。数值来自[最终 GPU 核验产物](../../../outputs/experiments/round06/audits/confidnet-original-audit-20261115-204041-758282/summary.json)，使用作者归一化参数。

| 指标 | MSP | ConfidNet | 与论文的关系 |
| --- | ---: | ---: | --- |
| AUROC | 0.915351 | 0.921161 | 接近正文 0.9153／0.9212；MSP 相差约 0.000051，ConfidNet 四舍五入一致 |
| AP-Error | 45.3586% | 49.9416% | 与正文 45.36%／49.94% 一致 |
| risk@90 | 3.6333% | 3.5333% | 未复现补充表的 2.58%／2.38% |
| 90% 保留率接受错误 | 327 | 318 | 统一保留 9,000 张后的实际计数 |

已查看[官方补充材料](https://papers.nips.cc/paper_files/paper/2019/file/757f843a169cc678064d9530d12a1881-Supplemental.zip) PDF 第 8 页 Table 6，原表确实标注 coverage=0.90；差异原因尚未确认。项目采用按分数排序、同分随机期望的离散覆盖率定义，另有独立秩和及前缀风险复算。**原文 risk@90 仅作为文献报告值，不能当作本次复现值。** 本次也没有从头重训作者 VGG，不能宣称完成原论文全部实验复现。

## 2. 项目适配与数据边界

| 项目 | 本轮设置 |
| --- | --- |
| 预测分类器 | 既有 CIFAR ResNet-18，第 194 轮；权重和预测类别固定 |
| 训练／选模 | 原 6,000 张 Reliability Train／4,000 张干净 Validation；训练原图与分类器训练原图分离 |
| 头训练 | seed=42；500 epochs；batch128；Adam lr=1e-4，无 weight decay／scheduler；原始池化表示 |
| 在线增强 | 每轮重新采样水平翻转及 ±15°旋转，nearest、黑色填充；教师重新计算该增强视图的 TCP |
| 微调 | 复制 ResNet 编码器与最佳头，Adam lr=1e-7，执行完整 20 epochs；固定 BN 统计，允许 affine 更新 |
| 选模规则 | 干净 Validation AP-Error 严格增大才替换；平局取更早 epoch；微调包含 epoch0 候选 |
| 分数／阈值 | 错误分数为负 float32 sigmoid；选模后从干净 Validation 冻结 90% 目标阈值，同分全接受 |
| 后续比较 | Validation 的配对轻中度扰动，以及已使用的 CIFAR-10.1／10.2 干净和配对扰动；共 16,000 条预测 |

与原文的适配差异：作者为 VGG／约 45k+5k 且默认复用分类器训练集；本项目使用 ResNet／独立 6k+4k。ResNet 没有原 VGG 的 dropout，归一化保持主分类器的 mean/std=0.5。原代码验证复用训练增强，本轮使用固定干净验证。微调 20 轮是明确规定的适配轮数：论文仅说很少 epochs、lr=1e-7 或 1e-8，而发布 clone 配置为 500 epochs、lr=1e-5；本轮按论文配方适配，并非复制发布权重的训练配置。

增强采用 torchvision Tensor 语义的 GPU 批处理。随机 128 张的审计中，采样后的 uint8 像素与 torchvision Tensor 后端一致，float32 归一化差异不超过 5.96e-8；与 PIL 后端有 **18/131,072（约 0.0137%）空间像素位置不同，涉及 15 张图**。PIL 逐像素完全一致的检查没有通过，此差异保留为适配边界，不宣称与作者 PIL 增强逐位相同。

本轮关闭 TF32，旧缓存使用原数值设置；六条件的新旧 logits 最大差为 0.009192 以内，**16,000 个预测类别／正确性标签完全一致**。旧方法沿用既有缓存分数并逐字节核对；ConfidNet 使用本轮重算表示。所有使用的数据此前已用于实验，不称为独立新测试。训练不访问官方 test 或两个外部域。

## 3. 训练与选模结果

- 头阶段选中 **epoch102**，Validation AP-Error=0.4440984425；完成全部 500 轮。
- 微调阶段完成全部 20 轮，最后 epoch20 的 Validation AP-Error=0.4354650638，选优回退至 **epoch0**。最后编码器权重确实发生更新，BN 统计及教师权重保持不变。
- `ConfidNet-FT20` 表示执行 20 轮再按预定规则选优；其最终选中权重等价于未微调状态，六条件分数与 `ConfidNet-Head` 完全一致。两列不是独立训练重复。
- 正式训练约 617 秒，保存逐轮轨迹、最佳／末轮模型、完整划分和输入／源码摘要。早期小头实验使用不同结构、优化器和训练预算，不能把第五轮的 `MLP-TCP` 混称为这里的 ConfidNet。

## 4. 对照结果

“受扰”是各原图配对的预定轻中度噪声／模糊／亮度扰动，不是 CIFAR-10-C 全部条件。下表 AUROC 越大越好，90% 保留率的接受错误越少越好；Validation 每域保留 3,600 张，CIFAR-10.1／10.2 每域保留 1,800 张。

| 条件 | C-LR AUROC | ConfidNet AUROC | C-LR 接受错误 | ConfidNet 接受错误 | ConfidNet risk@90 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Validation 干净 | 0.942209 | 0.934177 | 35 | 43 | 1.1944% |
| Validation 受扰 | 0.902884 | 0.908952 | 374 | 370 | 10.2778% |
| CIFAR-10.1 干净 | 0.896651 | 0.883204 | 112 | 120 | 6.6667% |
| CIFAR-10.1 受扰 | 0.851650 | 0.864667 | 372 | 363 | 20.1667% |
| CIFAR-10.2 干净 | 0.851677 | 0.804611 | 222 | 240 | 13.3333% |
| CIFAR-10.2 受扰 | 0.821087 | 0.819583 | 440 | 440 | 24.4444% |

ConfidNet 两种选优版本结果相同。完整比较包含 Constant、MSP、Margin、Entropy、DOCTOR、Prototype-only、C-LR、D-LR、C-HGB 和两个 ConfidNet 版本，共 11 项；见[完整表格](../../../outputs/experiments/round06/runs/confidnet-r18-evaluation-20261115-204509-932949/comparison.csv)。表中 `Margin` 沿用项目定义的原始 logit 差。

![六条件排序与接受风险](../../../outputs/experiments/round06/analysis/confidnet-r18-analysis-20261115-204711-132640/comparison.png)

以 ConfidNet−C-LR 计算差值，按真实类别分层、原图配对 bootstrap 2,000 次，seed=20261119；干净／受扰域共享每个原图的采样计数。

| 条件 | AUROC 差值 [95% 区间] | risk@90 差值，百分点 [95% 区间] |
| --- | --- | --- |
| Validation 干净 | −0.00803 [−0.01918, 0.00372] | +0.222 [0.028, 0.500] |
| Validation 受扰 | +0.00607 [0.00063, 0.01194] | −0.111 [−0.611, 0.417] |
| CIFAR-10.1 干净 | −0.01345 [−0.02351, −0.00300] | +0.444 [−0.167, 1.111] |
| CIFAR-10.1 受扰 | +0.01302 [0.00404, 0.02263] | −0.500 [−1.444, 0.222] |
| CIFAR-10.2 干净 | −0.04707 [−0.05994, −0.03507] | +1.000 [0.278, 1.724] |
| CIFAR-10.2 受扰 | −0.00150 [−0.01130, 0.00849] | 0.000 [−0.889, 0.722] |

区间支持两种受扰条件的排序收益，以及 CIFAR-10.2 干净条件的明显退化。受扰条件中较少的接受错误尚无稳定改善证据。区间只反映固定模型下的数据抽样，不包含训练随机性、验证选模偏差或多重比较校正；Validation 参与选模，其结果尤其不能当作无偏新验证。

固定阈值迁移同样不保持 90% 覆盖。ConfidNet 在 Validation 受扰、CIFAR-10.1 干净／受扰、CIFAR-10.2 干净／受扰上的覆盖率为 74.6%、79.3%／63.0%、76.95%／62.65%。它们的固定阈值风险不与上表强制 90% 覆盖风险混用。AP、AURC、TCP MSE、高 MSP 错误捕获以及对 MSP／Margin 的区间均保存在逐条件产物中；TCP 输出未作为正确概率计算 ECE／NLL。

## 5. 验证、产物与复现

82 项测试与 `pip check` 通过；作者前向／loss／梯度／Adam 一步一致、教师无梯度、独立参数存储和 20 个 BN 层冻结通过。六条件的两个模型重载分数逐字节一致，旧基线分数不变，独立 NumPy 头前向最大差约 2.02e-7。独立秩和 AUROC／前缀风险、全部 bootstrap 回放、每条件每方法 3 次显式重采样、选优规则和阈值检查通过。PIL 像素差异与发布权重 risk@90 差异按上文保留。

| 产物 | 入口 |
| --- | --- |
| 原发布模型核验 | [summary.json](../../../outputs/experiments/round06/audits/confidnet-original-audit-20261115-204041-758282/summary.json) |
| 训练轨迹、最佳／末轮权重 | [训练目录](../../../outputs/experiments/round06/runs/confidnet-r18-train-20261115-203353-588203) |
| 比较、逐图分数、阈值与区间 | [评估目录](../../../outputs/experiments/round06/runs/confidnet-r18-evaluation-20261115-204509-932949) |
| 独立审计及增强后端差异 | [审计目录](../../../outputs/experiments/round06/audits/confidnet-r18-audit-20261115-205111-007901) |
| PNG／SVG 图表 | [图表目录](../../../outputs/experiments/round06/analysis/confidnet-r18-analysis-20261115-204711-132640) |

```powershell
conda activate ece4450j
python -m unittest discover -s tests -v
python -m scripts.verify_confidnet_original
python -m scripts.train_confidnet
# 用新生成的训练目录替换下面 --training-run；原目录用于复算本次结果。
python -m scripts.evaluate_confidnet --training-run outputs/confidnet-r18-train-20261115-203353-588203
python -m scripts.audit_confidnet --evaluation-run outputs/confidnet-r18-evaluation-20261115-204509-932949 --original-run outputs/confidnet-original-audit-20261115-204041-758282
python -m scripts.analyze_confidnet --evaluation-run outputs/confidnet-r18-evaluation-20261115-204509-932949
```

本轮没有重训主分类器、替换正式 RM-Clean／Demo 或重生成课程 ZIP。后续报告应将 ConfidNet 作为已核验的适配 baseline，保留排序与拒答指标的区别，以及原版配方、实现后端、独立 RM 划分和单 seed 的限制。
