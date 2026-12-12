# ECE4450J Final Project

[English course submission README](docs/course/README.md)

[Round 29：Animal-10N／CIFAR-10N 标签噪声测评](docs/experiments/round29/README.md) 的 CIFAR 六组训练与官方测试已完成，[结果](docs/experiments/round29/cifar10n-results.md)经逐图独立复算；Animal 尚未完成，当前范围与数据阻塞见[状态记录](docs/experiments/round29/verification.md)。

> **Track B3 — 图像受扰下的错误识别与低延迟拒答（CIFAR-10 → CIFAR-10-C）**
>
> 本项目从课程 B3 三成员 Deep Ensemble 基线出发，针对其 **3× 推理成本** 与“一致选错无法拦截（仅 `0.37%`）”的局限，引入单模型文献基线 **SURE**；定位出原版 SURE 在高频噪声准确率退化（`gaussian_noise-3` 仅 `36.63%`）及 `CosineClassifier` 丢弃特征范数两大瓶颈后，在严格 **100% 干净训练、Validation-only 标定、推理 1× 前向** 约束下提出 **SURE-APR + SIRC-Norm** 主改进，以 **`~1/3` 推理成本全面反超 3 成员集成**。

## 核心主结果（5 种子对齐，seed `142, 242, 342, 442, 542`）

### 1. 历史开发与诊断基准（Clean + 12 历史 CIFAR-10-C 条件）与 GPU 推理效率

| 方法 | 前向 | Clean Acc ↑ | 12 历史条件 Acc ↑ | 12 历史条件 AUROC ↑ | 12 历史条件 ECE15 ↓ | 12 历史条件 `risk@90` ↓ | `gaussian_noise-3` Acc ↑ | GPU `batch 1` 延迟 ↓ | `batch 128` 吞吐 ↑ |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Round 16 `MSP` | 1× | 94.728% | 72.625% | 0.82174 | 18.767% | 23.589% | 38.422% | 2.737 ms | 7,142.7 img/s |
| Round 16 `Deep Ensemble` | **3×** | 95.548% | 74.165% | 0.83328 | 12.518% | 22.023% | 39.336% | 7.058 ms | 2,256.0 img/s |
| Round 16 原版 `SURE` | 1× | **95.800%** | 75.813% | 0.86205 | 8.128% | 20.169% | 36.630% | 2.935 ms | 6,989.0 img/s |
| 原版 `SURE + SIRC-Norm` | 1× | **95.800%** | 75.813% | 0.86491 | 8.128% | 20.101% | 36.630% | — (`1×`) | — |
| `sure_apr` (Clean-APR) | 1× | 95.634% | **79.344%** | 0.87671 | **6.725%** | 16.475% | **50.128%** | **2.825 ms** | 7,050.8 img/s |
| **`sure_apr + SIRC-Norm`** | **1×** | 95.634% | **79.344%** | **0.87881** | **6.725%** | **16.460%** | **50.128%** | 2.912 ms | **7,091.4 img/s** |

- **历史基准配对检验**（2,000 次分层近重复组 Paired Bootstrap）：相对原版 SURE `risk@90` 降低 **`−3.7094 pp`**（95% CI `[−3.8377, −3.5920] pp`），相对 3 成员 Deep Ensemble 降低 **`−5.5628 pp`**（95% CI `[−5.7343, −5.3931] pp`）。
- **推理效率**（同合同 CPU-to-CPU GPU 实测，196,575 条请求）：`sure_apr + SIRC-Norm` 单图 `batch 1` 延迟比 3 成员集成快 **`2.42×`（`−4.1460 ms`）**，`batch 128` 吞吐达集成的 **`3.14×`**，独立全量复算审计（195 行评测与 196,575 条计时）最大差 **`0.0`**。

### 2. 严格一次性独立盲测（12 未曝光 CIFAR-10-C 条件，零重训 · 5 种子均值）

> 为满足 *"evaluate once on unseen corrupted test sets"* 合规要求，直接复用上述完全冻结的 25 份 5 种子权重与 Clean Validation 标定 `SIRC-Norm` 门控，在 4 类零历史曝光腐败（`shot_noise`、`defocus_blur`、`frost`、`elastic_transform` × severity `1, 3, 5`）上执行严格单次前向推理（600,000 次预测事件，无任何调参）：

| 方法 | 前向 | 12 盲测 Acc ↑ | 12 盲测 AUROC ↑ | 12 盲测 ECE15 ↓ | 12 盲测 AURC ↓ | 12 盲测 `risk@90` ↓ | `MSP ≥ 0.95` 错误率 ↓ |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Round 16 `MSP` | 1× | 74.736% | 0.83607 | 16.581% | 0.12258 | 21.307% | 11.176% (`46,998/420,513`) |
| Round 16 `Deep Ensemble` | **3×** | 76.275% | 0.84757 | 10.398% | 0.11069 | 19.820% | 5.805% (`20,797/358,254`) |
| Round 16 原版 `SURE` | 1× | 78.388% | 0.87898 | 6.333% | 0.08856 | 17.328% | 1.670% (`5,261/315,025`) |
| 原版 `SURE + SIRC-Norm` | 1× | 78.388% | 0.88124 | 6.333% | 0.08752 | 17.279% | 1.670% (`5,261/315,025`) |
| `sure_apr` (Clean-APR) | 1× | **80.511%** | 0.88766 | **5.713%** | 0.06913 | 15.119% | **1.550%** (`5,193/334,953`) |
| **`sure_apr + SIRC-Norm`** | **1×** | **80.511%** | **0.88937** | **5.713%** | **0.06836** | **15.097%** | **1.550%** (`5,193/334,953`) |

- **盲测配对检验与独立审计**：`sure_apr + SIRC-Norm` 相对原版 SURE `risk@90` 降低 **`−2.2311 pp`**（95% CI `[−2.3451, −2.1083] pp`），相对 3 成员 Deep Ensemble 降低 **`−4.7230 pp`**（95% CI `[−4.8759, −4.5653] pp`）；`SIRC-Norm` 贡献 `+0.00170` Error AUROC（`[+0.00125, +0.00212]`）。独立零信任复算审计（360 行明细与 25 份权重哈希）最大差 **`0.0`**。
- **详细文档**：[Round 27 协议](docs/experiments/round27/plan.md) · [Phase 0 零训练 SIRC](docs/experiments/round27/phase0-sirc-results.md) · [Phase 1 消融](docs/experiments/round27/phase1-results.md) · [Phase 2 历史基准与计时审计](docs/experiments/round27/phase2-results.md) · [Confirmatory 单次盲测验证](docs/experiments/round27/blind-evaluation-results.md) · [研究与交付状态](docs/project-status.md)

![质量—推理效率帕累托前沿](docs/experiments/round27/latency-vs-risk-pareto.png)
![未曝光盲测 CIFAR-10-C 各扰动对比](docs/experiments/round27/blind-corruption-comparison.png)
![历史诊断基准 CIFAR-10-C 各扰动对比](docs/experiments/round27/corruption-comparison.png)

### 课程 B3 基线对照（seed `42, 43, 44`，早期 40,000 / 6,000 / 4,000 原图划分）

| B3 基准方法 | 受扰准确率 ↑ | 错误检测 AUROC ↑ | ECE15 ↓ | risk@90 ↓ |
| --- | ---: | ---: | ---: | ---: |
| seed 42，单模型 MSP | 72.3792% | 0.82395 | 18.6442% | 23.8611% |
| 固定 seed 42 答案，三成员评分 | 72.3792% | 0.84774 | 11.9290% | 23.1435% |
| 三成员集成分类与评分 | 73.4475% | 0.83328 | 13.0374% | 22.8222% |

固定答案后，集成评分在 12 个历史条件上新拦住 583 个单模型 `MSP ≥ 0.95` 错误事件（仅新放行 7 个），但至少一名成员分歧时拦住 `14.12%`，三成员一致选错时仅拦住 `0.37%`。[固定答案对照](docs/experiments/b3-ensemble/fixed-answer.md) · [成员数扩展](docs/experiments/b3-ensemble/member-scaling.md) · [Round 25/26 探索](docs/experiments/README.md#历史探索与基线归档round-0126)

## 实验是怎么做的

### 数据与评价方式

- **早期 B3 基线（seed `42, 43, 44`）**：使用 CIFAR-10 官方 50,000 张训练原图按 `40,000 / 6,000 / 4,000` 切分的分类器训练集、可靠性模型训练集和验证集，作为固定答案与三成员集成机制的课程起点对照。
- **Round 16–27 五种子主线（seed `142, 242, 342, 442, 542`）**：在 [2026-11-21 近重复审计](docs/experiments/shared/data-leakage-audit-20261121.md) 之后，先按 64 位感知哈希（pHash，Hamming 距离 ≤ 4）聚出近重复连通组并剔除与官方测试集相邻的组，再整组切分为 **`38,992` 张 Clean Train** 与 **`3,901` 张 Clean Val**，确保相似图片不跨划分泄露；所有 5 种子基线（`r16_msp`、`r16_ensemble`、`r16_sure`）与 `sure_apr` 均在此同口径划分下重新对齐训练与选模，`SIRC-Norm` 门控仅在 3,901 张 Clean Val 上标定冻结。
- **两套受扰测试集**：在 10,000 张 Clean 测试图之外，① `Gaussian Noise`、`Motion Blur`、`Fog`、`JPEG Compression`（强度 1, 3, 5，共 12 条件）作为**历史开发与诊断基准**；② `Shot Noise`、`Defocus Blur`、`Frost`、`Elastic Transform`（强度 1, 3, 5，共 12 条件）作为**零重训严格一次性独立盲测集**。先分别计算各条件的指标，再做等权宏平均。

### 核心指标与关键图表（按重要性排序）

- **第一主指标 — `risk@90` ↓（90% 覆盖率下的选择性风险）**：直接衡量“只保留 90% 最有把握的预测时，已接受样本中仍有多大比例出错”，是 Track B3 拒答任务的首要决策指标；配对显著性以 2,000 次分层近重复组 Bootstrap 95% 置信区间判定。
- **全局排序与校准指标 — `Error AUROC` ↑ / `AURC` ↓ / `ECE15` ↓**：不依赖单一覆盖率阈值，检验风险分数把错例排到拒答队列前端的能力（用于隔离 `SIRC-Norm` 等纯重排信号的净增益）以及概率校准质量。
- **基础能力与安全边界 — `Accuracy` ↑ 与 `MSP ≥ 0.95` 高置信错误率 ↓**：区分模型究竟是把受扰样本改对了，还是仅靠拒答掩盖错误；同时监控 Clean 域指标避免以干净精度换取受扰收益。
- **推理成本合同 — GPU `batch 1` 延迟 (ms) ↓ 与 `batch 128` 吞吐 (img/s) ↑**：验证单模型 `1×` 前向是否真正兑现相对 `3×` Deep Ensemble 的部署优势。
- **三张核心图**：① **帕累托前沿图**（`latency-vs-risk-pareto.png`，一图同时展示质量与延迟/吞吐双优势）；② **未曝光盲测对比图**（`blind-corruption-comparison.png`，零调参一次性验证的泛化证据）；③ **历史诊断对比图**（`corruption-comparison.png`，揭示并修复 `gaussian_noise-3` 瓶颈）。各指标计算口径与示例见：[评价指标解释与计算口径](docs/guides/metrics.md)。

### 早期实验：学习可靠性分数与模拟增强

在最初的两项正式实验中，seed 42 的分类器保持冻结。可靠性模型用 6,000 张独立训练图上的 MSP、预测熵、前两类 logit 的差距和内部特征范数，拟合逻辑回归预测分类是否正确。我们把它与 MSP 和 Margin 等无需训练的分数比较。之后又比较只用干净图拟合的模型与加入模拟增强图拟合的模型；两组每张原图的总权重和正则设置相同。

干净测试中，RM-Clean 的错误检测 AUROC 为 0.924725，高于 MSP 的 0.919435，但与 Margin 的 0.924648 很接近。加入模拟增强后，12 个受扰条件的 AUROC 相对 RM-Clean 平均变化 −0.000361，区间跨零；受扰 ECE 从 10.5539% 降到 8.5389%。这些结果说明，预测概率更接近实际正确率，不一定意味着错误能更准确地排到拒答队列前面。[早期正式实验](docs/experiments/main/results.md)

### B3 主实验：单模型与三成员集成

我们训练三个 CIFAR 适配的 ResNet-18，随机种子分别为 42、43、44，沿用相同数据划分。每个成员训练 200 轮，再用干净验证集选择 checkpoint。单模型基线取 seed 42 的最大 softmax 概率，也就是 MSP，作为信心；完整 Deep Ensemble 先平均三个成员对每个类别的概率，再选择平均概率最高的类别。

原问题是：受扰图片出现时，多个独立模型一起判断是否能提高分类质量和识错能力？12 个历史条件的平均结果见上表。完整集成的 accuracy 从 72.3792% 提高到 73.4475%，risk@90 从 23.8611% 降到 22.8222%。干净测试 accuracy 从 94.97% 提高到 95.67%。集成同时可能改变分类答案和错误排序，因此还需要下面的固定答案对照，才能看清评分本身的作用。[主实验结果](docs/experiments/b3-ensemble/results.md)

代价是每张图要经过三个主干。在 RTX 5070 Ti Laptop 的一次测量中，从已归一化 CPU 输入到 CPU 输出分数，batch 1 平均耗时由 2.7509 ms 增至 7.9575 ms；这组计时没有置信区间，也不包含图片解码。

### 固定答案：其他模型能否发现主模型的错误？

这组对照继续使用 seed 42 给出的类别，分类答案和错误标签逐图保持一致。区别在于评分：单模型使用自己对该类别的概率；三成员评分则平均三个模型对 seed 42 所选类别的概率。如果另外两个模型对这个答案不赞同，平均概率可能降低，该图更有可能被拒答。分析直接复用三个模型保存的逐图概率，没有新增训练。

固定答案后，受扰 risk@90 从 23.8611% 降到 23.1435%，差值为 −0.7225 个百分点，95% 配对区间为 [−0.8241, −0.6203]。在 12 个条件中，seed 42 原有 10,702 个置信度至少为 0.95 的错误事件；相同 90% 接受预算下，集成评分新拦住 583 个，也新放行了 7 个。完整集成还能修改答案：它把 seed 42 的 4,091 个受扰错误改对，同时把 2,809 个原本正确的预测改错。

我们还让 seed 42、43、44 轮流当主模型。两成员结果是分别搭配另外两个模型后，对指标取平均。三个主模型平均后，加入第二成员使受扰 risk@90 下降 0.6605 个百分点，第三成员再降低 0.2001 个百分点。对主模型高置信错误，至少一名成员给出不同类别时，三成员评分拦住 14.12%；三个成员都选错同一类别时，只拦住 0.37%。成员之间的分歧能提供识错线索，共同犯错仍然难发现。[成员数扩展](docs/experiments/b3-ensemble/member-scaling.md)

### SURE 改进：指标与开销

SURE 是文献基线。下面汇总针对它的几类改法。各轮使用的扰动集和测试子集不同，指标不能直接横向相加；risk@90 越低越好，AUROC 越高越好。这里的开销包括训练、推理、显存，以及用干净准确率换受扰风险的代价。

| 改法 | 主要指标变化 | 开销与代价 |
| --- | --- | --- |
| [Round 18：冻结特征加线性头](docs/experiments/round18/results.md) | 12 个历史 CIFAR-10-C 条件上，AUROC 从 0.85979 到 0.85995，risk@90 从 20.218% 到 20.220%；差值区间跨零。 | 每个 seed 提取 31,847 个视图用时 5.45–5.52 秒，CUDA 峰值 251.4 MiB；CPU 拟合 0.15–0.19 秒。部署时多一个轻量逻辑回归头。 |
| [Round 19：正确性排序与选择头](docs/experiments/round19/results.md) | 受扰验证 risk@90 相对 SURE 分别变化：去 CRL +0.028 pp，覆盖率排序 +1.908 pp，可微选择风险 +0.214 pp（区间跨零），选择头 +2.862 pp。去 CRL 的 MSP≥0.95 错误从 116 升到 168。 | 8 次新训练累计 1.98 GPU 小时；所有预设门槛未通过。 |
| [Round 20：蒸馏出口与门控早退](docs/experiments/round20/results.md) | 蒸馏早退 risk@90 从 20.218% 到 20.215%，AUROC 从 0.85979 降到 0.85223；门控版本 risk@90 反而升高 0.116 pp。 | 蒸馏出口 batch 1 从 2.836 ms 增至 3.470 ms，慢 22.35%，实际早退率 7.01%；门控版本 3.671 ms，慢 29.44%。 |
| [Round 21：提高早退率](docs/experiments/round21/results.md) | C40 相对完整 SURE，两个 seed 的受扰 risk@90 分别上升 0.023 和 0.032 pp，AUROC 分别下降 0.01671 和 0.01855。 | 实际早退率约 13.04% 和 13.35%；batch 1 从 2.739/2.693 ms 变为 3.000/3.056 ms，没有实测加速。 |
| [Round 22：双向同图排序 pair](docs/experiments/round22/results.md) | 历史 CIFAR-10-C 上，risk@90 从 27.4861% 降到 24.0926%，accuracy 提高 3.0292 pp，AUROC 提高 0.01576；MSP≥0.95 错误从 116 降到 60。 | 推理仍是一次前向；训练增加同图排序项，但该报告未单独给出训练耗时。单向排序 pair_asymmetric 相对 pair 平均差 1.595 pp，未通过门槛。 |
| [Round 23：新增扰动上的 SURE 改法](docs/experiments/round23/results.md) | 受扰 CE 和 pair 的 risk@90 分别比 SURE 低 7.118 和 1.023 pp；pair_asymmetric 差 0.056 pp 且区间跨零。CE 与 pair 的干净 accuracy 分别下降 0.550 和 0.700 pp。 | 三个改法仍是一次主干前向；CE 需要受扰样本监督，pair 需要排序目标。CE 和 pair 的 MSP≥0.95 错误数从 1,985 分别降到 1428 和 1151。 |
| [Round 24：固定 SURE 答案加外部评分](docs/experiments/round24/cost-results.md) | CE 评分把 risk@90 从 29.5463% 降到 27.9630%，AUROC 从 0.79657 升到 0.88032；固定 SURE 高置信错例中，CE 评分新拦 66 个（两候选合计新拦 71 个）、新放 0 个。 | 需要第二次主干前向：batch 1 平均增加 2.664 ms，约 1.837 倍；batch 128 吞吐从 6,523.8 降到 3,278.2 images/s。pair 评分收益较小，增加 2.492 ms。 |
| [Round 27：Clean-APR + SIRC-Norm（主线 5 种子）+ LookSAM（2 种子消融）](docs/experiments/round27/phase2-results.md) | 严格干净训练下，`sure_apr + SIRC-Norm`（5 种子 200 轮）12 条件受扰 `risk@90` 从 `20.169%` 降至 **`16.460%`**（相对 3 成员集成 `−5.563 pp`），AUROC 升至 **`0.87881`**，`gaussian_noise-3` 准确率 **`+13.50 pp`**。 | 推理保持 **1× 前向**（GPU `batch 1` **`2.912 ms`** vs 集成 `7.058 ms`，`batch 128` 吞吐达集成 **3.14×**）；另含 `sure_apr_fast` 2 种子训练提速 **`37.80%`**（`1.79 h`）权衡消融。 |
| [Round 28：正交三信号 + 温度缩放后处理消融（与 `SURE+` 对标，5 种子零重训）](docs/experiments/round28/results.md) | 历史/盲测诊断 `AURC` 进一步降至 **`0.08047 / 0.06807`**，高频噪声 `gaussian_noise-3` / `shot_noise-3` AUROC 升至 `0.801 / 0.844`；但 $T^*<1$ 推高受扰 `ECE15`，高覆盖 `risk@90` 仍由 `SIRC-Norm` 保持最优（`16.460% / 15.097%`）。 | 推理仍保持 **1× 前向**（GPU 仅增加 `< 0.1 ms` PCA 投影），零重训、不改 top-1 预测；独立复算审计 750 行最大差 `0.0`。 |

#### 与最新预印本 `SURE+` (2026) 的区别及 Round 28 正交后处理消融

- **与 `SURE+`（arXiv:2603.03903, 2026-03）的差异**：`SURE+` 在 `RegMixup` 基础上叠加外部纹理集 `RegPixMix`（每步 3 次前向、训练计算量 +50%）、移除 `Cosine` 头与 `CRL`、改用全步 `F-SAM + EMA + ReBN`，并评测了 `SIRC` / `ViM` 等双评分框架。我们在不引入任何外部图集且保持 2 次前向的 B3 纯净约束下，在 Round 28 对冻结 5 种子 `sure_apr` 补充了 Clean-Val 温度缩放 $T^* \approx 0.89$、L2 归一化 PCA 正交残差（$k=22\text{–}24/512$，`ViM`/`CANARY` 思路）与 `SIRC(-H)` 消融，证实了**固定 `Cosine(scale=8.0)` + `1 - MSP` + 径向 `SIRC-Norm`** 仍是受扰 `risk@90`、`AUROC` 与校准的最优组合（详见证据 [Round 28 结果](docs/experiments/round28/results.md)）。

简单说，Round 22 的 pair 在原四类 CIFAR-10-C 上带来了最大且方向一致的风险下降；Round 23 的新扰动检查中，受扰 CE 的风险收益更大，但两种方法都牺牲干净准确率。Round 24 固定 SURE 答案后用 CE 评分，不需要改分类答案，识错指标明显改善，代价是约 1.8 倍 batch 1 延迟。Round 18 到 Round 21 的轻量特征头、选择损失和早退都没有通过预设门槛。

### Looped CNN：重复使用卷积模块

Round 25 训练三种小型残差 CNN：A 每个阶段执行一个模块一次；B 将同一个模块连续执行两次；C 执行两个独立模块。A 和 B 参数量相同，B 和 C 的前向 MACs 相同。每种结构训练 seed 142、242，使用 12,000 张训练图、60 轮交叉熵训练；随后冻结主干，在训练特征上单独拟合分类头。主结果使用独立头，测试为 2,000 张原图及其 12 个历史受扰条件。

B 的受扰 accuracy 比 A 平均高 0.0396 个百分点，95% 区间为 [−0.7188, +0.8376]，跨零；两个 seed 一个提高、一个下降。独立头的 batch 1 平均耗时从 1.345 ms 增至 2.161 ms。这次小规模对照没有证明重复利用参数能带来稳定的准确率收益。[Round 25 结果](docs/experiments/round25/results.md)

## 仓库结构与实验导航

| 目录 | 内容 |
| --- | --- |
| [scripts/rounds/](scripts/rounds/README.md) | Round 01–26 子目录，每轮提供命令入口和相关代码、测试及报告链接；Round 27 入口位于 `scripts/train_round27.py`、`scripts/eval_round27.py` 与 `scripts/eval_blind_round27.py` |
| [docs/experiments/](docs/experiments/README.md) | 按实验分组的协议、结果、分析和运行登记；B3 主实验单独列出 |
| [src/](src/README.md) · [scripts/](scripts/README.md) · `tests/` | 原始实现、命令和自动化测试；共享模块也在这里 |
| [docs/course/](docs/course/README.md) | 课程报告、演示、AI 使用声明和复现清单 |
| `data/` · `outputs/` | 本地数据、模型权重及实验产物；大文件不随 Git 仓库分发 |

例如，从仓库根目录查看 Round 25 入口参数：

```powershell
python -m scripts.rounds.round25.run_loop_cnn_round25 --help
```

各轮的新入口调用 `scripts/` 中的原模块；原命令、导入路径及历史产物的源码摘要保持兼容。轮次索引主要按文件名整理，共享模块或名称中没有轮次的文件请参照对应实验文档。完整训练和评估还需要对应的数据、权重及环境。

## 开始使用

先按[环境指南](docs/guides/environment.md)安装依赖。下列命令从仓库根目录运行。

```powershell
python -m scripts.repository list
python -m scripts.repository check --metadata-only
python -m unittest discover -s tests -p "test*.py"
```

拿到本地实验产物后，可以用 `python -m scripts.repository check --experiment round24 --verify-artifacts` 核验该轮登记和文件摘要。完整数据、权重、预测与计时保存在本地，复现依赖见[运行指南](docs/guides/running.md)。

| 需要什么 | 入口 |
| --- | --- |
| 课程材料与演示 | [课程交付](docs/course/README.md) · [演示材料](docs/presentations/current-method-20261120/README.md) |
| 训练、评估与回放命令 | [脚本导航](scripts/README.md) · [源码导航](src/README.md) |
| 实验协议、结果和本地运行 | [实验索引](docs/experiments/README.md) · [运行登记](docs/experiments/runs.json) |
| 目录、归档和发布 | [维护指南](docs/guides/maintenance.md) · [归档记录](docs/experiments/shared/history/maintenance-20261202/README.md) |
| 研究、文献与审计 | [文档索引](docs/README.md) |
