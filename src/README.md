# 源码导航

Python 模块保留原文件名和导入路径。[当前进度](../docs/project-status.md) · [运行指南](../docs/guides/running.md)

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

完整 512 维置信度头已完成[第五轮对照](../docs/experiments/round5-results.md)。`auxiliary_classifier.py` 是独立 ResNet-20 分类器，与第五轮的轻量置信度头不同。

第七轮：early_exit.py 实现 SDN 单出口和真实条件推理；early_exit_reliability.py 实现 Fit 门控／存活 RM、不可撤回的提前接受与配对 risk@90。见[方法适配](../docs/experiments/round7-method-adaptation.md)。

第八轮：[early_exit_runtime.py](early_exit_runtime.py)提供固定权重／阈值的两版等价完整及早退推理；[early_exit_timing.py](early_exit_timing.py)按运行块与原图配对重采样时延，并以相同评分的优化完整路径验收。GPU uint8预处理的数值不一致优化已放弃，数值边界保留原CPU参考决定。见[结果](../docs/experiments/round8-results.md)。

第九轮：[early_error.py](early_error.py)提供最终错误概率的训练内 LR／有界 MLP、早拒阈值与保护早拒的预算；[early_error_runtime.py](early_error_runtime.py)提供真实 eager 早拒／完整RM参照，提前拒答没有最终类别。实际实验停在Policy，Graph与性能没有执行；见[结果](../docs/experiments/round9-results.md)。
