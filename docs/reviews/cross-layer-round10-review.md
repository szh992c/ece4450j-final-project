# 第十轮实现与证据复核

2026-11-19。按code-review技能对未提交的第十轮新增源码分别执行Standards与Spec独立评审。基线HEAD为b11503de4ba1069346dec746446518b4c44698b3；此前课程说明改动不计入本次评审或新增实验。

## Standards

已修复CPU训练初始化影响CUDA RNG、每次推理重复载入MLP、计时池未预先绑定、审计允许NaN、下游审计缺少原始输入与模型关联。增加持久eval评分器、共享schema/target/特征顺序校验、CUDA RNG测试和严格有限数检查；当前新运行的source与计时池在prepare绑定，两个计时进程合并核对IDs/targets/methods。

首次MLP重载审计的线程差异保留并复核：训练使用torch/BLAS单线程，初审不同线程导致4.8e-7分数差，匹配线程后精确一致。没有修改训练checkpoint或保存预测。最后两项P2（部署契约、官方tar像素关联）已修正，Standards只读复查未发现新的阻断项。

## Spec

已修复手动Check在验证通过的Policy前收集留出数据、手动计时worker跳过独立确认门槛、模型构造/计时来源缺少摘要绑定，以及审计未重建固定划分和后续门槛。Check当前先验证frozen Policy再创建阶段；外层/内层固定种子逐ID重建，MLP seed和选轮对应核验。

下游审计补充冻结模型分数、逐视图错误标签、原始跨层特征、全部seed、点/区间门槛、补回集合，以及CINIC官方压缩包成员→源ID/类别/像素和近重复组排除的核对。Policy候选摘要、差值与家族均值逐项关联到预测指标，并强制全部预定seed覆盖。四个基线从原始logits/pooled与冻结RM系数重算；正式RM另作生产函数精确重载比较。Spec只读复查未发现尚未关闭的阻断项。实际运行停于Fit，未执行这些下游验证，不把代码检查当作外部实验已通过。

## 实际证据与限制

最新代码24项相关测试、186项完整测试、依赖检查通过；实际五折与内层数据隔离、15次LR及18个保存MLP、145,784指标字段和24,000原始基线分数独立复算通过。评审仅检查代码，执行证据由主线程独立运行并保留[验证清单及日志](../../../outputs/experiments/round10/audits/cross-layer-round10-verification-20261119/verification.json)。正式运行Fit未过线，停止符合批准门槛。现有数据全部有历史使用，不宣称新独立泛化结论。

执行时核心源码快照与当前后续修正版本分别记录，原模型与产物没有覆写。本次原prepare对src/models.py和计时池缺少独立摘要，已在当前代码补齐；旧manifest漏嵌套summary由本次独立复算及最终附加摘要记录补充，不追溯改写旧manifest。首次失败工具输出由会话记录提取保存，原失败目录无完成manifest。详见[实验报告](results.md)和[独立审计](../../../outputs/experiments/round10/audits/cross-layer-round10-audit-20261119-delivery/audit.json)。
