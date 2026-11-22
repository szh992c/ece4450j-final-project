# 第十四轮发布前仓库整理

正式实验、报告复核与公开导出结束后，整理仓库导航、运行登记与临时材料。根入口、文档／源码／脚本索引已更新到实际完成状态，[维护指南](../../../guides/maintenance.md)说明今后的封存、归档和发布流程。长期复用的[仓库核验](../../../../scripts/verify_round14_repository.py)与[Git对象核验](../../../../scripts/verify_round14_publication.py)已经进入`scripts/`。

早期支持的2个目录／144个文件经[支持归档](../archives-support.md)移入history。临时材料另有61个文件：第十四轮41个、旧泄露审计及第十三轮导出18个、归档工具模拟核验2个；另保留新核验入口修复前的一份失败记录，共206个文件移动后逐一核对数量、大小和SHA-256，删除0个文件。

| 本页逐文件凭证 | 文件数 | 范围 |
| --- | ---: | --- |
| [模拟核验移动](movement-receipt-01.json) | 2 | 单文件与目录两种路径，排除于正式实验 |
| [第十四轮临时材料](movement-receipt-02.json) | 41 | 诊断、试跑／恢复／复核源码、模拟图与缓存，完整保留 |
| [跨实验临时材料](movement-receipt-03.json) | 18 | 旧泄露审计JSON／图片／日志与第十三轮导出辅助源码，正式来源不改 |

[原始维护核验](maintenance-audit.json)绑定移动凭证与登记保护。[维护恢复映射](../recovery-map-maintenance.json)单独保存新移动；[正式恢复映射](../recovery-map.json)与[支持恢复映射](../recovery-map-support.json)保留原字节。原161项登记和279条历史恢复映射逐项保留，当前项数以[登记表](../../runs.json)为准。

首次仓库核验发现旧泄露审计公开凭证仍绑定`tmp`来源，新入口遗漏了维护映射解析。[原失败](first-verification-failure.json)、[原入口字节](first-verifier-source.py)与[失败移动凭证](failure-recovery-move.json)保留；原入口按失败时SHA-256精确恢复。修正后21份公开副本与实际保留来源一致，[首次完整通过记录](initial-archive-navigation-verification.json)核对122份正式源码、144个支持与61个临时文件、216项登记、1949个项目链接，并验证完成态接续和9个CLI帮助入口。

本次整理不产生新训练、质量评分、计时或bootstrap。正式15个成员权重、五组Scaler／阈值、完整预测、抽样与计时继续留本地；122份正式执行源码与自动报告摘要保持一致。原失败、负结果和睡眠／慢请求均有来源凭证。[成本异常](../cost-events/README.md)与[补充精度审计](../cost-precision/README.md)分别解释计时来源和算术一致性。

[本轮完整结果](../README.md) · [实际测试与原始复算](../delivery/README.md) · [执行与恢复](../execution.md) · [维护指南](../../../guides/maintenance.md)
