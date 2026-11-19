# 第十一轮结果：内部识错改善，独立确认因输入模式失败停止

2026-11-19。按[固定计划](plan.md)完成实体目录迁移、兼容回放，以及Fit／Policy／Check。R1的seed43主版本和seed44复验均通过内部点门槛；Policy选择两次完整前向的R1-43。CINIC官方包下载核验通过，但冻结提取器遇到灰度L图而中止，按阶段失败停止，不重开确认。因此本轮结论为：**已有独立ResNet-18提供了内部跨模型识错增量；尚未获得独立数据确认，不升级正式RM、Demo或课程包。**

[完成运行](../../../outputs/experiments/round11/history/independent-model-round11-20261119/summary.json) · [独立复算](../../../outputs/experiments/round11/audits/completed-run-20261119/audit.json) · [官方来源失败核验](../../../outputs/experiments/round11/audits/cinic-source-failure-20261119/source-failure-audit.json) · [图表与完整案例](../../../outputs/experiments/round11/analysis/final-20261119/analysis.json) · [实施评审](review.md)

## 固定预测与Fit筛查

三模型及BN全冻结，seed42／epoch194始终提供最终类别和错误标签，seed43／epoch179及seed44／epoch182只产生辅助信号。两辅助训练均沿用split42的40,000张classifier_train，与6,000张Reliability原图交集为0，训练配置／split／checkpoint／summary及原始训练源码摘要核验通过。没有主干训练。

Fit为3,000原图，两视图同折，复用第十轮固定五折。各折每域留出600张、接受540张；下表风险为五折等权均值，单位%，差值单位百分点。Scaler仅拟合当前2,400训练原图的两视图，各权重0.5；LR固定L2、C=0.1，无seed或超参数择优。

| 方法 | 维数 | 干净risk@90 | 受扰risk@90 | M | 相对R0的M差值 | 改善折数 | 筛查 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| R0 | 4 | 1.333333 | 10.296296 | 5.814815 | 0 | — | 参照 |
| R1-43 | 8 | 1.222222 | 9.777778 | 5.500000 | −0.314815 | 5/5 | 通过 |
| R1-44 | 8 | 1.185185 | 9.333333 | 5.259259 | −0.555556 | 4/5 | 通过 |
| R2 | 8 | 1.148148 | 9.407407 | 5.277778 | −0.537037 | 5/5 | 通过 |
| 正式RM | 4 | 1.296296 | 10.592593 | 5.944444 | +0.129630 | — | 历史训练内参照 |

R1两个辅助版本均达到M至少下降0.20pp、至少4/5折改善、干净增加≤0.10pp，R2也通过。R1-44第2折M退化0.092593pp，完整保留；没有择优辅助seed。正式RM在全部6,000张训练过，内部公平输入对照是当前折重拟R0。

![Fit完整对照与逐折差值](../../../outputs/experiments/round11/analysis/final-20261119/fit-quality.png)

## 一次性Policy选择与Check

Policy和Check各1,500原图，每域恰好接受1,350张。Policy完整Fit重拟4个LR，总训练预算为20次外层LR＋4次完整Fit重拟，无其他重拟或主干训练。

| 方法 | Policy干净／受扰接受错误 | Policy M（%） | Check干净／受扰接受错误 | Check M（%） |
| --- | ---: | ---: | ---: | ---: |
| R0 | 18／149 | 6.185185 | 20／150 | 6.296296 |
| R1-43 | 14／144 | 5.851852 | 14／143 | 5.814815 |
| R1-44 | 13／132 | 5.370370 | 14／131 | 5.370370 |
| R2 | 13／135 | 5.481481 | 未选中，不访问Check评分 | 未执行 |
| 正式RM | 18／153 | 6.333333 | 21／151 | 6.370370 |

Policy中R1两版和R2均相对R0／正式RM达点门槛。R2相对两版R1平均M仅额外改善0.129630pp，低于预定0.20pp，因此默认选择R1，主版本始终为43、44复验保留。阈值只用干净Policy校准并冻结，没有按Check调整。

Check的R1-43相对R0／正式RM的M分别下降0.481481／0.555556pp，干净风险分别下降0.444444／0.518519pp；R1-44也相对两参照达点门槛。下表为固定模型、按真实类别原图分层的2,000次配对bootstrap，seed20261153，两视图共享计数；差值单位百分点。

| Check差值 | 干净点差值［95%区间］ | 受扰点差值［95%区间］ | M点差值［95%区间］ |
| --- | --- | --- | --- |
| R1-43−正式RM | −0.518519［−0.962963，−0.074074］ | −0.592593［−1.333333，+0.074074］ | −0.555556［−0.962963，−0.111111］ |

全部主版／复验相对R0和正式RM的区间保存在[comparisons.json](../../../outputs/experiments/round11/runs/independent-model-round11-20261119/check/comparisons.json)。旧Check、Policy及Fit均有历史使用，以上不能称新的独立泛化证据。

![Policy与Check同预算结果](../../../outputs/experiments/round11/analysis/final-20261119/stage-quality.png)

离线固定90%预算与实际冻结阈值分开。Check冻结阈值下，R1-43干净／受扰覆盖88.20%／68.60%，接受风险1.058201%／3.304179%；正式RM使用本轮干净Policy校准的诊断阈值，覆盖88.533333%／71.266667%，风险1.280120%／4.396632%。本轮诊断阈值没有写回正式协议，覆盖差异不能混作相同预算收益。

## 收益来自哪些集合

Check同90%预算，R1-43相对正式RM在干净域新拒7个错误、补回0个错误，净少接受7个；受扰域新拒31个错误、补回23个错误，净少接受8个。对应误拒／补回正确图分别为20／27和17／25。完整ID集合、全部对照、每个外层折和Policy集合均保存，未据此追加调参。

分析目录导出Fit／Policy／Check各1,544／766／647条案例记录，类别为高置信错误、三模型共同错误及各对照误拒正确图。同一原图可属于多个解释集合，不能把这些记录数当作独立原图数。受扰展示PNG由固定缓存float32视图舍入为uint8，展示文件／像素摘要单独保存；正式计算仍使用原缓存数值。

高置信错误仍是限制：Fit干净24个MSP≥0.99错误中，R0全接受，R1-43接受20个；受扰62个中两者都接受62个。Check干净15个中R0接受15、R1-43接受14；受扰37个两者全接受。独立模型在受扰高置信错误上出现分歧（Check中43／44各6／5个），但固定LR没有把它转为这些样本的拒答，不能声称高置信漏错已解决。

## CINIC输入失败与完成边界

Check通过后首次下载[官方包](https://datashare.ed.ac.uk/server/api/core/bitstreams/e8e186cc-2688-48f1-aa5a-3fda1a43f8b6/content)，687,544,992字节，MD5 `6ee4d0c996905fe93221de577967a372`、SHA-256 `31b095acf6d75e25a9e028bae82a07a0f94ff6b00671be2802d34ac4efa81a9e`。只读来源核验确认test有70,000张ImageNet来源和20,000张CIFAR来源，每类7,000张ImageNet，全部32×32。其中69,890张原生RGB、110张灰度L。

原第十轮共享提取器要求原生RGB，处理到`test/airplane/n04308273_4242.png`时抛出`Unexpected CINIC test image size/mode.`。已解出841张文件（840 RGB＋1 L），原失败、部分文件与实际命令退出码1保留。**没有执行旧图精确／pHash排重、内部近重复分组、独立预测或独立bootstrap；没有计时。**这是输入契约失败，不是CINIC统计质量门槛失败。

后续修正允许32×32灰度图无损重复为RGB三通道，官方原包不改字节，并用小型打包测试验证像素与包摘要；该修正未用于重跑本轮确认。失败后没有换数据、特征、辅助seed、划分或阈值。本轮独立质量仍为unconfirmed。

## 复核与源码版本

独立审计重算336,000个特征值、93,000个保存分数、24个LR的训练专用Scaler／设置／L2梯度、接受集合、阈值、选择门槛、3,845个指标字段与Check的2,000次完整配对bootstrap。特征最大差1.2212453270876722e−15，指标最大差2.220446049250313e−16，最大LR梯度残差9.894971950226883e−7；R2辅助顺序不变性核验通过。审计未重新拟合LR、训练主干或重复整网推理。

原执行Fit／Policy／Check没有逐阶段摘要收据；本次审计明确保留该限制，完整原始预测重算门槛，不回填为起跑时已有保护。原运行使用完整冻结源码，后补的阶段收据／seed契约／当前执行源码校验／跨根重绑定和灰度修正另记源码版本，未用于改变本次结果。旧failure中`later_data_accessed=false`是原代码无条件写入，不能作为未访问CINIC的证据；实际已下载并部分解包，未计算确认分数，解释在来源失败审计中纠正。

最终203项完整测试与pip check通过，保留第一次完整测试的单项错误文案回归及修正后的重跑日志。最终回放和当前源码快照以[最终验证清单](../../../outputs/experiments/shared/audits/round11-verification-20261119/delivery-verification.json)为准。主实验／B3各130,000条缓存回放、第九轮Policy、第十轮Fit及Demo六图18次预测再次核验；原模型、协议、预测和ZIP保持字节不变。

仅重算现有产物的命令：

```powershell
python -m scripts.audit_independent_model_round11 --run outputs/experiments/round11/runs/independent-model-round11-20261119 --output outputs/experiments/round11/audits/YOUR_NEW_AUDIT
python -m scripts.analyze_independent_model_round11 --run outputs/experiments/round11/runs/independent-model-round11-20261119 --audit outputs/experiments/round11/audits/YOUR_NEW_AUDIT --output outputs/experiments/round11/analysis/YOUR_NEW_ANALYSIS
```

原已结束目录拒绝覆盖或继续确认。当前CLI实现六阶段门槛，但未执行的去重／独立质量／成本不能据小型行为测试称实测通过。
