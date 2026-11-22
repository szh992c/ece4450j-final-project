# 方法盘点、重复实验与数据泄露审计

2026-11-21。本轮重新读取原图、保存模型及逐图分数，核对训练范围、近重复、路由和来源冻结顺序；未训练新模型、未重新做模型图片推理、计时或 bootstrap。旧模型、划分和冻结报告保持原字节。本页补充当前解释，不能用旧报告中的“索引不重叠／精确排重”概括为完全没有泄露。

**当前 C25-43 在 CINIC 确认集上仍有经复算的收益；旧开发与测试数据存在近重复和比较模型训练重叠，训练随机性的稳定性尚未得到完整重复实验支持。**

## 当前效果与成本

第十三轮 confirm 为 CINIC valid 的 ImageNet 来源，排重后 65,904 张原图，每域按分数保留 59,314 张。M 是 clean／配对模拟受扰两个域的 risk@90 等权平均，不是分类准确率，也不是 CIFAR-10-C 的十二条件宏平均。

| 方法 | clean 接受错误 | 受扰接受错误 | M，% |
| --- | ---: | ---: | ---: |
| MSP | 15,709 | 20,767 | 30.748221 |
| C25-43 | 15,306 | 20,460 | 30.149712 |

本轮从保存分数和整数错误数重新计算，主版差值 −0.598510 pp，相对风险降低 1.946485%；净少接受 403／307 个错误。旧保存的 95% 配对差值区间为［−0.684452，−0.519539］pp，本轮未重新抽取 bootstrap，不能把它记为新一轮统计确认。

同轮 dev／historical／valid 三池的单图均值，C25-43 为 MSP 的 1.394645／1.472019／1.582739 倍，即慢 39.46%／47.20%／58.27%。29.65%–38.04% 的节省是相对完整 R1；这是已有计时产物，本轮没有重新计时。[冻结结果与成本范围](../round13/results.md)

## 已试的方法与 baseline 选择

| 方法组 | 已运行范围与实际状态 |
| --- | --- |
| 无训练分数 | MSP、Logit Margin、Entropy、DOCTOR-α；从相同主分类器的输出计算 |
| 学习型 RM | RM-Clean／Augmented／NoNorm，原型、kNN，距离／稳定性 A–D LR，HGB 融合；均有历史实验 |
| 辅助模型与置信度头 | 独立 ResNet-20；512 维 Linear-BCE、MLP-BCE、MLP-TCP 各三个头 seed；ConfidNet 的 ResNet-18 适配完成 500 轮头训练和 20 轮复制编码器微调 |
| 多模型 | 三成员 Deep Ensemble（42／43／44），只有一套成员组合；它会改变预测类别和错误集合 |
| 提前退出／拒答 | SDN 出口、门控、早拒、跨层融合；多个预定质量／成本门槛未通过 |
| 当前按需辅助 | R0、R1-43／44、R2；C10／C25／C40，当前候选 C25-43，44 为辅助 seed 复验；Demo 仍用原 RM-Clean |

ConfidNet 微调选回 epoch0，Head 与 FT20 的最终分数相同，不能算作两个独立成功结果。MC dropout、温度缩放、SelectiveNet 等仍是未执行建议，不能写成已经试过。[完整各轮索引](../README.md)

建议保留以下有论文及课程依据的对照：

- **MSP、Margin、DOCTOR-α**：同分类器的低成本强对照，Entropy 可在附表。[原文、公式与实现口径](../../research/reliability-baselines.md)
- **三成员 Deep Ensemble**：对应 B3 推荐的小型 ensemble；已有历史实验，但需要在当前 confirm 相同样本上统一评价后才能进入同一表。[固定实施方案](../b3-ensemble/plan.md)、[原论文](https://arxiv.org/abs/1612.01474)
- **ConfidNet**：学习置信度的直接文献对照，注明 ResNet-18 适配及复制编码器成本；旧 CIFAR-10.2 数字不能直接与当前 CINIC 数字排榜。[论文与适配核查](../../research/confidence-heads-and-related-work.md)
- **RM-Clean、完整 R1、R0**：用于解释学习、辅助信息和按需调用各自的贡献；它们属于项目对照／消融，不能替代文献 baseline。

B3 推荐 MSP 与 MC dropout **或**小型 ensemble，温度缩放为可选校准项，没有要求把每项都做一遍；课程还要求受扰 accuracy、calibration、error AUROC 与 risk-coverage 分析。[课程原 PDF 核查](../../course/b3-requirements-and-progress.md)

## 原始数据、近重复与训练边界

核对 CIFAR-10 的 60,000 张、CIFAR-10.1 的 2,000 张及 CIFAR-10.2 train／test 的 10,000／2,000 张，共 **74,000 张 RGB 原图**：

- 重建 seed42 原图索引，精确匹配 40,000／6,000／4,000 划分；索引交集均为 0，每类分别 4,000／600／400。
- 全部 74,000 张的 RGB 像素 SHA-256 没有完全重复；CIFAR 六个 batch 与 meta 的官方 MD5 核对一致。精确像素不同仍可能来自同一图片。
- 采用当前 CINIC 的 pHash64 口径、Hamming 距离 ≤4，发现 **491 对候选近邻，227 对跨原始数据角色**。另用独立三段 21／21／22 位、段内半径 1 检索重建一致；对全 64 位距离再核对，因此没有漏掉该规则内的候选。

| 来源组合 | pHash≤4 候选对 | 解释 |
| --- | ---: | --- |
| Classifier Train—官方 Test | 86 | 涉及 76 张 Test 原图，约 0.76%；其中抽看示例可确认同图不同处理版本 |
| Classifier Train—Reliability Train | 42 | 38 张 reliability 原图有训练集近邻，可能污染识错模型的训练目标 |
| Classifier Train—Validation | 28 | 23 张 validation 原图受影响，选模集的像素独立性不能保证 |
| CIFAR-10.2 train—test | 39 | 涉及 37／36 张图；tiny-image 来源 ID 的交集为 0，仍不足以排除近重复 |

全部候选没有逐对人工确认，不能把 491 对全部称为已证实同源图片。已视觉查看 12 对跨集合示例，[图像对照](data-leakage-20261121/near-duplicate-examples.png)展示明显相同的内容与构图，色彩、裁剪或像素处理不同。

第十一轮 Fit 内另有 **3 对近重复跨外层 CV 折**，本轮逐对视觉核查：`12427↔37112`（fold1／2）、`38856↔48206`（1／0）、`68↔49592`（3／0）。Reliability 的另一对 `8919↔31131` 都在 Policy。Fit／Policy／Check 之间在该 pHash 连通分组规则下没有发现直接或传递交叉；Classifier Train 与三部分仍分别有 23／1／18 对近邻。[CV 图片](data-leakage-20261121/cv-neighbors.png)

加载实际保存模型并重算训练统计，结果为：

| 模型 | 原图训练数 | 与 Fit／Policy／Check 的训练 ID 交集 |
| --- | ---: | --- |
| 当前 R0、R1-43、R1-44 | 各 3,000 | 各 3,000／0／0 |
| 正式 RM-Clean | 6,000 | 3,000／1,500／1,500 |

当前三个模型的 Scaler 仅在 Fit 的配对视图上拟合，LR 目标梯度残差最大 `9.87475408297672e-7`，模型字节匹配第十一轮 Fit 重拟结果。缓存 ID、标签、主 logits 与错误标签对齐。**旧 Policy／Check 对正式 RM 不是独立留出**；“当前候选没在 Check 训练”不能自动证明所有比较方法都未见 Check 标签。正式 RM 相对当前候选的内部表格应作为存在训练范围差异的历史比较。

## 当前 CINIC 来源与阈值检查

本轮完整重读官方 CINIC 包、保存图片及旧排除范围，分别重新运行 develop／confirm 来源审计；排除理由、内部近重复组与保存清单一致。完整图片审计约 25.8 分钟，已经完成。[两阶段原始摘要](data-leakage-20261121/cinic-full-sources.json)

| 阶段 | ImageNet 候选 | 排除 | 保留原图／组 | 与旧来源比较的原图数 |
| --- | ---: | ---: | ---: | ---: |
| develop，train | 70,000 | 2,542 | 67,458／66,646 | 144,000 |
| confirm，valid | 70,000 | 4,096 | 65,904／65,201 | 214,000 |

两分区各 20,000 张 CIFAR 来源全部排除。confirm 的旧范围包含全部 70,000 个 train 候选，包含 develop 被排除的图。另用独立三段索引重算，保留图片对旧范围的精确像素／pHash≤4 邻居数均为 0。结论限于该既定规则，不覆盖所有语义近重复。

从 raw logits／pooled 表示重算 R0、三档调用阈值、实际调用掩码、按分数保留 90% 的集合及固定接受阈值，并核对阶段文件摘要与时间顺序：来源先冻结，再评分；develop 凭证在 confirm 开始前已封存。confirm 调用与接受阈值均来自 develop，真实标签用于训练目标及事后评价，运行门控不读取真实标签。[阈值与时间顺序证据](data-leakage-20261121/routing.json)

## 旧结果的敏感性复算

对旧正式主实验／B3 的保存分数统一移除上述 76 张 Classifier Train 近邻 Test 图，其配对受扰视图同步移除，剩 9,924 张；每条件按 `ceil(0.9n)` 接受 8,932 张。同分沿用原协议的随机排序期望，不用真实标签破同分。13 条件的 ID、标签及过滤前指标核对一致。

| 方法 | clean risk@90：原→过滤，% | 十二受扰条件宏平均：原→过滤，% |
| --- | ---: | ---: |
| MSP | 1.677778→1.701747 | 23.861111→23.930811 |
| RM-Clean | 1.666667→1.690551 | 23.794444→23.862703 |
| Ensemble | 1.188889→1.197940 | 22.822222→22.880281 |

这是**已用数据上的事后敏感性分析**，没有重新训练、推理或计算 CI，也只过滤了主训练集的直接 pHash 邻居。它没有消除训练／选模阶段的近重复影响，不能升级为新的独立确认。原历史结果不覆盖，详见[全条件复算](data-leakage-20261121/historical-sensitivity.json)。

## 接下来最有价值的工作

1. **先修复实验隔离，再重复训练。** 在后续开发前冻结近重复连通分组，训练／开发／CV 按组隔离；所有比较模型使用声明的训练范围，参与 Policy／Check 独立比较的 RM 也要只在 Fit 重拟合。旧模型与成绩保留作历史证据，新设置单独运行。
2. **做 3–5 组完整 pipeline seed。** 同一近重复分组划分下，分别改变主模型、辅助模型和可靠性训练的随机性，记录每 seed 的方法差值、均值／标准差和区间。当前主模型一直为 seed42，43／44 仅改变辅助模型；13 轮探索不是 13 次独立重复，2,000 次固定模型 bootstrap 也不能度量训练随机性。已有完整 ensemble 仅一套，不能算三套重复。
3. **改善高置信盲区及调用归因。** confirm clean／受扰分别有 4,359／4,708 个 `MSP≥0.99` 的错误，全部未调用辅助且被 C25-43 接受；develop 相应 4,345／4,729。优先在开发集检验高置信区探查预算，再比较同调用预算的随机门控／MSP 门控／当前 R0 门控，确认收益来自信息与分配策略。[逐域计数](data-leakage-20261121/blindspots.json)
4. **统一 baseline 数据和成本。** 补当前样本上的 Margin／DOCTOR／Ensemble／ConfidNet，比相同接受预算、AUROC／AURC 和完整时延；增加模型前应先证明其能减少漏错。已查看的 CINIC valid 现为历史确认数据，改变方法后需要未参与新调参的数据确认，不能重命名为“未见 test”。

以上是后续建议，本轮没有启动新训练或新方法实验。

## 证据与复现

[只读审计脚本](../../../scripts/audit_data_leakage.py)默认重新检查 74,000 张原图、冻结训练范围和 CINIC 清单近邻；`--verify-cinic` 才会完整重读官方 CINIC 图片及排除来源。输出必须是新目录，不覆盖旧结果。此次完整来源检查是另一次已完成的调用，不能从默认脚本的摘要推断它也执行了完整图片审计。

```powershell
conda activate ece4450j
$env:TEMP = Join-Path (Get-Location) 'tmp'
$env:TMP = $env:TEMP
python -m scripts.audit_data_leakage --output outputs/experiments/shared/audits/data-leakage-new --verify-cinic
```

公开小型证据和 SHA-256 绑定见[证据清单](data-leakage-20261121/evidence-manifest.json)，本机完整产物见[最终审计摘要](../../../outputs/experiments/shared/audits/data-leakage-20261121-final/summary.json)。本轮复用了 41 项相关已有测试，纠正首次模块选择错误后通过，最终再次核对的输出见[相关测试记录](data-leakage-20261121/related-tests.txt)；没有编写新的单元测试，也没有重跑历史 243 项完整测试。近重复临时 JSON 输出曾因 `numpy.int64` 序列化失败，转换后重新计算成功；[失败说明](data-leakage-20261121/failed-attempts.json)与原始审计输出一并保存。
