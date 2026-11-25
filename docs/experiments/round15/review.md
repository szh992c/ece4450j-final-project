# 第十五轮独立复核

报告只采用完成且绑定实际产物的独立审计。

- [training-screening](evidence/training-screening-audit.json)
- [fit-screening](evidence/fit-screening-audit.json)
- [screening](evidence/screening-audit.json)
- [replay-screening](evidence/replay-screening-audit.json)
- [training-final](evidence/training-final-audit.json)
- [fit-final](evidence/fit-final-audit.json)
- [confirmation](evidence/confirmation-audit.json)
- [statistics](evidence/statistics-audit.json)
- [cost](evidence/cost-audit.json)
- [real-replay](evidence/real-replay-audit.json)

开发报告与显著性结论分开；来源不合格时不进行新样本评分。少量真实输入重载重放、核心测试及源码摘要见本地audits／history。

实际复核覆盖35,279,590分数字段、1,360个方法组与2,720个接受错误恒等式；三域各10,000次seed＋类别内完整组的层次统计独立复算一致。正式真实权重重放500次请求，最大分数差2.96e−5。成本审计覆盖1,032,000请求、20个新worker、全部统计抽样和190次真实决定重放；100块均有效，系统事件查询完整，无休眠或CUDA故障重测。

[267项完整测试凭证](evidence/complete-verification-with-delivery-entry-20261124.json)绑定243份Python源码。后续指标比较的数值、图表与来源由[比较绑定](comparison-binding.json)记录；[补充证据绑定](supplemental-evidence-binding.json)核对原始复算、训练耗时和本地代码审查副本。[两份后处理工具的最新本地审查](evidence/postprocessing-final-local-review-20261125.json)另核对84行均值、6,384个字段及775,270次预测事件的实际分类／接受整数。隔离子agent调用创建前失败，没有完成隔离评审，不将其称为通过。

最终文件核验须在正式写入进程退出后执行，检查报告与实际答案／接受整数、原登记／映射、第十四轮原字节和两遍全文件SHA-256。命令及本地凭证路径见[执行与恢复](execution.md)；Git发布再核对实际暂存源码、小型副本和公开链接。训练重复、图片抽样和已选择配方的区间范围在[指标比较](comparison.md)中分别说明。

[最终交付核验](evidence/delivery-verification.json)已通过：238份完成manifest、1,827行／157,122字段及实际接受整数一致，6,899个本地实验文件共19,714,739,506字节完成两遍逐文件SHA-256，原217登记与279映射保留。旧发布工具按11月22日维护摘要拒绝了本轮仓库核验脚本更新；失败与旧工具保留。[发布版本兼容的后续本地审查](evidence/publication-compatibility-local-review-20261125.json)绑定最终发布工具；该工具另外检查旧Git字节、明确更新、当前测试／兼容证据及所有公开链接，不改写第十四轮原凭证。

[全部结果](results.md) · [恢复映射](recovery-map.json)
