# ECE4450J Final Project

简体中文 | [English](README.en.md)

**Track B3 · 图像受扰时，单个模型能否用一次前向识别不可靠的预测？**
**Track B3 · 保持 SURE 的单次前向和评分方式，改变训练样本能否减少图像受扰时的错误？**

**可以。在模型冻结后首次评测的 12 个 CIFAR-10-C 条件上，APR 将 SURE 的 risk@90 从 17.33% 降至 15.12%。** 两者都按最大类别概率（MSP）保留置信度最高的 90% 预测。在同一组条件下，全部预测的准确率从 78.39% 升至 80.51%，校准误差从 6.33% 降至 5.71%。

## 主结果

原版 SURE 在三级高斯噪声下的准确率只有 36.630%。我们尝试让模型在图像频谱发生变化时仍能识别原类别。我们把 SURE 辅助批次的一半从 RegMixup 换成幅度与相位重组（APR），混合两张图的傅里叶幅度，保留源图相位和类别标签。另一半仍用 RegMixup 的混合标签。主实验只用干净 CIFAR-10 原图训练，保留原有分类损失和正确性排序损失，用最大类别概率（MSP）排序。三级高斯噪声准确率提高至 **50.128%**。

**方法来源与项目贡献**　[Li 等的 SURE（CVPR 2024）](https://openaccess.thecvf.com/content/CVPR2024/papers/Li_SURE_SUrvey_REcipes_for_building_reliable_and_robust_deep_networks_CVPR_2024_paper.pdf)、[Chen 等的 APR（ICCV 2021）](https://openaccess.thecvf.com/content/ICCV2021/papers/Chen_Amplitude-Phase_Recombination_Rethinking_Robustness_of_Convolutional_Neural_Networks_in_Frequency_ICCV_2021_paper.pdf)、[Xu 等的 FACT（CVPR 2021）](https://openaccess.thecvf.com/content/CVPR2021/papers/Xu_A_Fourier-Based_Framework_for_Domain_Generalization_CVPR_2021_paper.pdf)。项目[实验方案](docs/experiments/round27/plan.md)引用 APR 的幅度与相位重组思路。[本项目实现](src/round27_mechanisms.py)在逆变换前保留源图相位，对两幅图的幅度做随机线性插值，这一步与 FACT 的频域增强相近。下文用 APR 简称采用该增强的 SURE 变体。我们研究的是在 SURE 固定辅助批次和损失权重下，部分替换 RegMixup 对分类、校准和选择性风险的影响。

### 五个配对种子的主方法对照

历史组用于开发诊断，确认组的四种扰动在模型冻结后首次评测。两组各有 12 个条件，共用同一批 10,000 张测试原图。每个种子、每个条件分别计算指标，再等权平均。准确率和 ECE15 使用全部预测，risk@90 只统计每个条件下保留的 90% 预测。表中三项指标均以百分比表示。

| 测试组 | 方法 | 前向次数 | 准确率 ↑ | ECE15 ↓ | risk@90 ↓ |
| --- | --- | ---: | ---: | ---: | ---: |
| 历史 | SURE | 1 | 75.813 | 8.128 | 20.169 |
| 历史 | **APR + MSP** | **1** | **79.344** | **6.725** | **16.475** |
| 确认 | SURE | 1 | 78.388 | 6.333 | 17.328 |
| 确认 | **APR + MSP** | **1** | **80.511** | **5.713** | **15.119** |

- **配对比较**按 APR 减 SURE 计算。历史组 risk@90 下降 3.69 个百分点，95% bootstrap 区间为 [−3.82, −3.57] 个百分点。确认组下降 2.21 个百分点，区间为 [−2.32, −2.09]。确认组 12 个条件中有 10 个风险下降，一级散焦模糊和五级霜冻下略升。
- **相对 SURE**，APR 在两组扰动下都提高了准确率、降低了校准误差和选择性风险。干净集准确率从 95.800% 降至 95.634%，risk@90 从 1.013% 升至 1.040%。按条件设定覆盖率的结果不能直接说明固定部署阈值的表现。
- **推理效率**在 RTX 5070 Ti Laptop GPU 上测量，从 CPU 输入到 CPU 收到预测和分数。SURE 和 APR 都只需一次前向，单图平均延迟分别为 2.935 和 2.825 ms。这是同一设备上的观测值。[计时摘要](docs/experiments/round27/evidence/phase2-timing-summary.json)

### 消融：可选的轻量风险重排序（SIRC-Norm）

SIRC-Norm 结合模型置信度和分类头前的特征范数重新排序。同一组 APR 权重下，预测类别、类别概率和 ECE 保持不变，单图平均延迟增加 0.087 ms。下表按 APR + SIRC-Norm 减 APR + MSP 计算，差值基于未舍入的均值。

| 测试组 | Δ错误检测 AUROC ↑ | ΔAURC ↓ | Δrisk@90（百分点） | Δrisk@90 的 95% 区间（百分点） |
| --- | ---: | ---: | ---: | ---: |
| 历史 | +0.00210 | −0.00099 | −0.015 | [−0.045, +0.009] |
| 确认 | +0.00170 | −0.00077 | −0.022 | [−0.052, +0.002] |

两组 AUROC 的配对区间均高于零，AURC 也有小幅改善。但 risk@90 的两个区间均跨零，且干净集 risk@90 从 1.040% 升至 1.089%。因此主结果采用 APR + MSP，SIRC-Norm 用于分析风险排序的增量价值。

### 补充实验与证据

- [APR 比例和辅助权重](docs/experiments/round27/apr-ablation-results.md)的六组短程实验中，50% APR、辅助权重 0.5 的 Gaussian 验证 risk@90 最低（48.334%）。仅使用种子 142、每组 40 轮，不能据此确定五种子完整训练的最优配置。
- [APR 机制诊断](docs/experiments/round27/evidence/apr-mechanism-diagnostic.json)在五个配对种子的冻结权重与 Clean Validation 上比较幅度交换、幅度混合和相位交换：幅度交换的准确率缺口从 SURE 的 55.16 个百分点缩小到 SURE + APR 的 32.84 个百分点（5/5 种子一致），相位交换下 SURE + APR 反而更差。这是支持幅度／相位机制的事后诊断，不是因果证明或新测试集。
- [APR alpha 分布短程消融](docs/experiments/round27/apr-alpha-distribution-results.md)在种子 142、40 轮固定配方下比较 Uniform、截断正态和 Beta(0.5, 0.5)。Uniform 的 Gaussian Validation risk@90 最低（48.334%）；截断正态为 66.989%，Beta 为 55.995%。两种替代分布均未改善主要开发指标，结论仅限该短程设置。
- [主实验校准复测](docs/experiments/round27/main-remeasurement-results.md)使用冻结权重核对 ECE 等指标。确认组已在首次评测后曝光，复测不能作为第二次独立盲测。
- [CIFAR-10N 标签噪声扩展](docs/experiments/round29/cifar10n-results.md)单独重训，两个种子的准确率增益区间跨零。[Animal-10N 尚未完成](docs/experiments/round29/verification.md)，跨数据集效果仍待验证。

[历史组原始摘要](docs/experiments/round27/evidence/phase2-summary.json) · [确认组原始摘要](docs/experiments/round27/evidence/phase2-blind-summary.json)

- **详细文档**：[Round 27 协议](docs/experiments/round27/plan.md) · [Phase 0 零训练 SIRC](docs/experiments/round27/phase0-sirc-results.md) · [Phase 1 消融](docs/experiments/round27/phase1-results.md) · [Phase 2 历史基准与计时审计](docs/experiments/round27/phase2-results.md) · [Confirmatory 单次盲测验证](docs/experiments/round27/blind-evaluation-results.md) · [研究与交付状态](docs/project-status.md)

## 实验是怎么做的

### 数据与评价方式

- **Round 16–27 五种子主线（seed `142, 242, 342, 442, 542`）**：在 [2026-11-21 近重复审计](docs/experiments/shared/data-leakage-audit-20261121.md) 之后，先按 64 位感知哈希（pHash，Hamming 距离 ≤ 4）聚出近重复连通组并剔除与官方测试集相邻的组，再整组切分为 **`38,992` 张 Clean Train** 与 **`3,901` 张 Clean Val**，确保相似图片不跨划分泄露；SURE（`r16_sure`）与 `sure_apr` 均在此同口径划分下重新对齐训练与选模，`SIRC-Norm` 门控仅在 3,901 张 Clean Val 上标定冻结。
- **两套受扰测试集**：在 10,000 张 Clean 测试图之外，① `Gaussian Noise`、`Motion Blur`、`Fog`、`JPEG Compression`（强度 1, 3, 5，共 12 条件）作为**历史开发与诊断基准**；② `Shot Noise`、`Defocus Blur`、`Frost`、`Elastic Transform`（强度 1, 3, 5，共 12 条件）作为**模型冻结后首次评测的确认组**。先分别计算各条件的指标，再做等权宏平均。

### 核心指标与关键图表（按重要性排序）

- **第一主指标 — `risk@90` ↓（90% 覆盖率下的选择性风险）**：直接衡量“只保留 90% 最有把握的预测时，已接受样本中仍有多大比例出错”，是 Track B3 拒答任务的首要决策指标；配对显著性以 2,000 次分层近重复组 Bootstrap 95% 置信区间判定。
- **全局排序与校准指标 — `Error AUROC` ↑ / `AURC` ↓ / `ECE15` ↓**：不依赖单一覆盖率阈值，检验风险分数把错例排到拒答队列前端的能力（用于隔离 `SIRC-Norm` 等纯重排信号的净增益）以及概率校准质量。
- **基础能力与安全边界 — `Accuracy` ↑ 与 `MSP ≥ 0.95` 高置信错误率 ↓**：区分模型究竟是把受扰样本改对了，还是仅靠拒答掩盖错误；同时监控 Clean 域指标避免以干净精度换取受扰收益。
- **推理成本**：报告同一设备、相同计时边界下的 GPU 单图延迟，并核对两种方法推理时的前向次数。
- [指标定义与计算示例](docs/guides/metrics.md)。主对照为 `r16_sure` 和 `sure_apr_msp`，`sure_apr_sirc_norm` 仅用于消融。

### 早期实验：学习可靠性分数与模拟增强

在最初的两项正式实验中，seed 42 的分类器保持冻结。可靠性模型用 6,000 张独立训练图上的 MSP、预测熵、前两类 logit 的差距和内部特征范数，拟合逻辑回归预测分类是否正确。我们把它与 MSP 和 Margin 等无需训练的分数比较。之后又比较只用干净图拟合的模型与加入模拟增强图拟合的模型；两组每张原图的总权重和正则设置相同。

干净测试中，RM-Clean 的错误检测 AUROC 为 0.924725，高于 MSP 的 0.919435，但与 Margin 的 0.924648 很接近。加入模拟增强后，12 个受扰条件的 AUROC 相对 RM-Clean 平均变化 −0.000361，区间跨零；受扰 ECE 从 10.5539% 降到 8.5389%。这些结果说明，预测概率更接近实际正确率，不一定意味着错误能更准确地排到拒答队列前面。[早期正式实验](docs/experiments/main/results.md)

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
| [Round 27：APR](docs/experiments/round27/phase2-results.md) | APR + MSP 的历史组和确认组 risk@90 分别为 16.475% 和 15.119%。SIRC-Norm 略微改善排序，两组 risk@90 差值区间均跨零。 | APR 单图 2.825 ms，加 SIRC-Norm 后 2.912 ms。 |
| [Round 28：正交三信号 + 温度缩放后处理消融（与 `SURE+` 对标，5 种子零重训）](docs/experiments/round28/results.md) | 历史/盲测诊断 `AURC` 进一步降至 **`0.08047 / 0.06807`**，高频噪声 `gaussian_noise-3` / `shot_noise-3` AUROC 升至 `0.801 / 0.844`；但 $T^*<1$ 推高受扰 `ECE15`，高覆盖 `risk@90` 仍由 `SIRC-Norm` 保持最优（`16.460% / 15.097%`）。 | 推理仍保持 **1× 前向**（GPU 仅增加 `< 0.1 ms` PCA 投影），零重训、不改 top-1 预测；独立复算审计 750 行最大差 `0.0`。 |

#### Round 28 后处理消融

[Round 28](docs/experiments/round28/results.md) 在冻结的 APR 权重上比较温度缩放、PCA 正交残差与 SIRC 等评分方式。不同覆盖率下的排序表现和概率校准可能朝不同方向变化。该轮使用已曝光的扰动条件，只作后处理诊断。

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
