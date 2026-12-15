# 源码导航

Round 29 标签噪声测评：[round29_data.py](round29_data.py) 提供官方数据与标签／稳定 ID／分组隔离，[round29_training.py](round29_training.py) 提供配对训练、显存试运行与完整恢复，[round29_evaluation.py](round29_evaluation.py) 提供 12 模型冻结、逐图复算与两种子统计；[round29_dataset_evaluation.py](round29_dataset_evaluation.py) 按用户修订提供独立六模型数据集冻结与评测。[固定协议](../docs/experiments/round29/plan.md) · [实际状态](../docs/experiments/round29/verification.md)。

## Round 27 核心改进（主线：Clean-APR + SIRC-Norm + FriendlyLookSAM 消融）

| 职责 | 模块 |
| --- | --- |
| Clean-APR 2D FFT 重组、SIRC 双评分标定与 FriendlyLookSAM | [round27_mechanisms.py](round27_mechanisms.py) |
| APR 比例／辅助权重六组短程消融与 alpha 分布消融（配对随机流、恢复与审计） | [round27_ablation.py](round27_ablation.py) · [round27_alpha_ablation.py](round27_alpha_ablation.py) |
| Round 27 训练、SWA 选模与断点恢复 | [round27_training.py](round27_training.py) |
| SIRC 评估与类分层近重复组 Paired Bootstrap | [round27_sirc_eval.py](round27_sirc_eval.py) |
| 统一 CPU-to-CPU GPU `batch 1 / 128` 计时契约 | [round27_timing.py](round27_timing.py) |

对应入口见 [scripts/README.md](../scripts/README.md) 与 [Phase 2 结果](../docs/experiments/round27/phase2-results.md)。

## 历史轮次与基准实现（Round 01–26 归档索引）

[loop_cnn_round25.py](loop_cnn_round25.py)定义 A/B/C 三结构、解析 MACs、共享梯度审计和近重复组 bootstrap；[round25_pipeline.py](round25_pipeline.py)串接真实训练、冻结 LR 头、评价审计、门槛、CPU 计时和报告。[当前结果](../docs/experiments/round25/results.md) · [运行入口](../scripts/run_loop_cnn_round25.py)

[b3_metrics.py](b3_metrics.py)复用既有分类答案专属风险排序与 ECE15 定义，提供 B3 的 Accuracy、calibration、error-detection AUROC 和高置信错误指标。完整曲线、独立复算和干扰强度展示由[报告入口](../scripts/report_b3_metrics.py)导出。[当前 B3 指标结果](../docs/experiments/round17/b3/README.md)

模型、数据、风险指标和运行状态实现位于 `src/`，命令入口位于 `scripts/`，核心验证位于 `tests/`。按实验和职责查看下表，实际配置见对应计划和完成产物。[脚本导航](../scripts/README.md) · [实验索引](../docs/experiments/README.md) · [维护指南](../docs/guides/maintenance.md)

## 第十七轮配对受扰消融

[sure_extensions.py](sure_extensions.py) 固定八组损失、SAM 正确性标记、独立 RNG 和 SWA BN。[round17_training.py](round17_training.py) 管理完整组子集、Validation 选模与恢复，[round17_evaluation.py](round17_evaluation.py) 保存自有答案风险，[round17_statistics.py](round17_statistics.py) 提供固定两种子的类别内近重复组 bootstrap，[round17_execution.py](round17_execution.py) 管理独立产物及源码快照。[固定计划与状态](../docs/experiments/round17/README.md)。

## 第十六轮 SURE

两种子筛选通过，五种子历史比较和逐图审计已完成。[结果与证据](../docs/experiments/round16/README.md) · [固定计划](../docs/experiments/round16/plan.md)

| 职责 | 模块 |
| --- | --- |
| RegMixup、正确性排序、余弦头、SAM 与 SWA BatchNorm | [sure_training.py](sure_training.py) |
| 训练配置、Validation 选模与完整恢复状态 | [round16_training.py](round16_training.py) |
| 最终分类、错误标签、风险与接受集合 | [round16_evaluation.py](round16_evaluation.py) |
| 扩展门槛、五种子差值与配对图片组 bootstrap | [round16_statistics.py](round16_statistics.py) |
| 路径、执行源码快照、完成收据和恢复 | [round16_execution.py](round16_execution.py) |

## 按需辅助与基础实现

第十五轮：[Train 三折／校准筛选与困难权重](round15_data.py)、[教师和辅助训练](round15_training.py)、[答案专属 LR 与主模型门控](round15_reliability.py)、[真实按需辅助及概率平均](round15_runtime.py)、[最终答案指标与接受集合迁移](round15_metrics.py)、[共享五组层次统计](round15_statistics.py)、[真实请求成本](round15_timing.py)及[阶段恢复](round15_execution.py)组成独立实验；[证据导出与登记](round15_delivery.py)用于完成态交付。[固定计划](../docs/experiments/round15/plan.md) · [执行与恢复](../docs/experiments/round15/execution.md) · [实现边界](../docs/experiments/round15/implementation.md)。

本轮全部正式阶段与独立审计已结束：新加权／轻量辅助未通过两组开发筛选；原辅助参与概率平均的分类纠错与单图成本通过，但主要保留质量未稳定改善，继续保留现行方案。[前后指标及证据范围](../docs/experiments/round15/comparison.md)。

第十四轮：[完整连通组与共同划分](round14_data.py)、[阶段封存／恢复](round14_execution.py)、[成员绑定和真实条件推理](round14_pipeline.py)、[拟合／阈值与可靠性特征](round14_reliability.py)、[五seed及类别内组统计](round14_statistics.py)提供新协议的五组完整pipeline。122份正式执行源码按摘要保留，原模块导入路径继续使用。[结果与证据](../docs/experiments/round14/README.md) · [脚本入口](../scripts/README.md) · [维护约定](../docs/guides/maintenance.md)。

第十三轮：[conditional_auxiliary.py](conditional_auxiliary.py)定义固定三档调用、整数风险门槛与分组配对bootstrap；[conditional_auxiliary_runtime.py](conditional_auxiliary_runtime.py)让辅助只处理实际被调用行，最终类别仍来自seed42；[cinic_partitions.py](cinic_partitions.py)提取官方train／valid ImageNet来源并排除旧图与近重复；[conditional_auxiliary_evidence.py](conditional_auxiliary_evidence.py)核验冻结摘要、阶段、独立审计和工程修订。见[实验索引](../docs/experiments/round13/README.md)。

Python 模块保留原文件名和导入路径。[当前进度](../docs/project-status.md) · [运行指南](../docs/guides/running.md)

第十二轮：[固定指标与门槛](independent_confirmation.py)复用冻结模型；[证据核验](confirmation_evidence.py)绑定外部审计实体、原协议／轨迹、独立源码修订与全部导入依赖，完成／失败目录拒绝写入。来源确认及成本均通过，原类别仍由seed42提供。[报告](../docs/experiments/round12/results.md)

第十一轮新增[独立辅助特征与固定LR](independent_model_reliability.py)、[两至三次完整前向运行时](independent_model_runtime.py)，原seed42预测类别不变。[统一路径解析](asset_paths.py)保留原逻辑键＋预期摘要，历史快照和当前明确执行修订独立核验。[CINIC输入](cinic_confirmation.py)已补原生灰度无损三通道转换，此修正未用于重跑本轮失败确认。

| 功能 | 主要模块 |
| --- | --- |
| 数据划分与主分类器 | [data.py](data.py)、[models.py](models.py)、[train_classifier.py](train_classifier.py) |
| 基线与缓存完整性 | [baselines.py](baselines.py)、[evaluate_baselines.py](evaluate_baselines.py)、[validation_cache.py](validation_cache.py) |
| RM 特征与原 LR | [prepare_reliability_data.py](prepare_reliability_data.py)、[reliability_features.py](reliability_features.py)、[reliability_model.py](reliability_model.py)、[train_reliability.py](train_reliability.py) |
| 原增强训练 | [augmentation.py](augmentation.py)、[augmented_model.py](augmented_model.py)、[train_augmented.py](train_augmented.py) |
| 指标与产物工具 | [rm_evaluation.py](rm_evaluation.py)、[experiment_utils.py](experiment_utils.py) |
| 正式实验与 Demo | [final_data.py](final_data.py)、[final_protocol.py](final_protocol.py)、[evaluate_final.py](evaluate_final.py)、[analyze_final.py](analyze_final.py)、[demo.py](demo.py) |
| 第一轮：原型／kNN | [geometry_reliability.py](geometry_reliability.py) |
| 第二轮：距离／稳定性 | [round2_reliability.py](round2_reliability.py) |
| 第三轮：增强／阈值迁移 | [round3_reliability.py](round3_reliability.py) |
| 第四轮：嵌套 CV／辅助信号 | [round4_reliability.py](round4_reliability.py)、[auxiliary_classifier.py](auxiliary_classifier.py) |
| 第五轮：完整表示置信度头 | [confidence_heads.py](confidence_heads.py) |
| 第六轮：ConfidNet 原法核验与适配 | [confidnet_baseline.py](confidnet_baseline.py)、[confidnet_upstream.py](confidnet_upstream.py)；[固定作者源码](../third_party/confidnet/README.md) |

完整 512 维置信度头已完成[第五轮对照](../docs/experiments/round05/results.md)。`auxiliary_classifier.py` 是独立 ResNet-20 分类器，与第五轮的轻量置信度头不同。

第七轮：early_exit.py 实现 SDN 单出口和真实条件推理；early_exit_reliability.py 实现 Fit 门控／存活 RM、不可撤回的提前接受与配对 risk@90。见[方法适配](../docs/experiments/round07/round7-method-adaptation.md)。

第八轮：[early_exit_runtime.py](early_exit_runtime.py)提供固定权重／阈值的两版等价完整及早退推理；[early_exit_timing.py](early_exit_timing.py)按运行块与原图配对重采样时延，并以相同评分的优化完整路径验收。GPU uint8预处理的数值不一致优化已放弃，数值边界保留原CPU参考决定。见[结果](../docs/experiments/round08/results.md)。

第九轮：[early_error.py](early_error.py)提供最终错误概率的训练内 LR／有界 MLP、早拒阈值与保护早拒的预算；[early_error_runtime.py](early_error_runtime.py)提供真实 eager 早拒／完整RM参照，提前拒答没有最终类别。实际实验停在Policy，Graph与性能没有执行；见[结果](../docs/experiments/round09/results.md)。

第十轮：[cross_layer_reliability.py](cross_layer_reliability.py)提供16维跨层特征、配对原图LR/MLP、三seed内层选轮和同分预算；[cross_layer_runtime.py](cross_layer_runtime.py)一次主干前向与两个冻结出口；[cinic_confirmation.py](cinic_confirmation.py)核验官方ImageNet来源并排除旧图/近重复。实际停于Fit，确认与计时未触发；见[结果](../docs/experiments/round10/results.md)。
