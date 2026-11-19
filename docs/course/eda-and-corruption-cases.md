# 数据探索与受扰案例

2026-11-17。训练数据探索与事后案例分析分开解释：EDA只使用Classifier Train划分、Reliability Train和Validation；案例来自已完成正式测试，仅作描述，不反向选择模型或阈值。

## 样本量与错误标签

| 划分 | 原图数 | 每类原图数 | 原分类器错误数 |
| --- | ---: | ---: | ---: |
| Classifier Train | 40,000 | 4,000 | 本分析未评估 |
| Reliability Train | 6,000 | 600 | 296，4.9333% |
| Validation | 4,000 | 400 | 180，4.5000% |

固定分层划分对十类保持均衡，但“是否分类错误”的可靠性标签不均衡。普通Accuracy容易被多数正确样本主导，因此主实验评价错误排序AUROC，配合校准与接受风险。错误标签由真实类别与冻结分类器预测比较，不由AI猜测。

![划分与错误比例](assets/eda-splits.png)

图1. 类别与划分数量来自固定原图索引。右图的错误比例分别以6,000／4,000为分母。

## 特征分布与重复信息

![正确与错误的特征分布](assets/eda-features.png)

图2. 每组使用同一训练数据分箱边界并分别归一化为概率密度；橙色错误组样本少，密度高度不代表错误样本数量更多。高MSP处仍存在错误。

![特征相关](assets/eda-correlation.png)

图3. Reliability Train的MSP与Entropy Spearman约−0.9998，MSP与Margin约0.9578。这提示输出摘要有重复信息，但相关性不证明信息上限或因果机制。Norm变化还需结合原增强／消融结果解释。

## 三类受扰案例

案例规则先定义谓词，再按Noise3、MotionBlur3、Fog3、JPEG3及原图ID升序，选高MSP错误仍接受、错误被拒、正确被拒三类；同原图不重复，不根据改善幅度挑图。每个案例显示Clean及所选干扰severity1／3／5。原生32×32像素另存，不通过生成图像替代数据。

![三张原图与十二视图](assets/corruption-cases.png)

图4. 官方标签与逐图分数均来自保存产物。选取结果全落在Noise族，因此这些案例不能代表所有corruption。

- ID12，真类dog：Clean正确并接受；Noise1正确却拒；Noise3、5分类错误且MSP分别约0.997、0.999，RM仍接受，表现为高置信漏错。
- ID0，真类cat：Clean正确；Noise3错误且RM拒答，说明拒答有成功案例。
- ID6，真类automobile：Noise3、5仍分类正确，但RM拒答，说明更保守的拒答同时可能增加正确图接管。

案例只能解释已观察到的行为；总体收益须由全部样本、同一接受预算和统计区间支持。Noise3中原RM冻结阈值只接受38.20%图片，接受内错误率仍44.3194%，不能把减少覆盖自动解释为可靠性足够。

原始表：[cases.csv](data/cases.csv)、[eda.json](data/eda.json)。核验：[分析审计](data/analysis-audit.json)独立检查训练秩相关及12个视图的源像素、标签、分数；未新增模型推理。生成入口：[build_b3_analysis.py](../../scripts/build_b3_analysis.py)。
